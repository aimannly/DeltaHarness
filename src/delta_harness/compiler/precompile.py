"""Tier 0 deterministic pre-compiler (FR-04).

Post-tool pipeline order is strict and enforced by :func:`precompile`:

1. strip ANSI escape codes,
2. scrub secrets through the :class:`LocalTokenVault` -> :class:`ScrubbedText`,
3. persist the full scrubbed artifact (before Tier 0) when a connection is
   supplied,
4. run Tier 0 deterministic compression (dedup, stack-trace pruning,
   JSON-list-to-TSV, whitespace cleanup).

The final compiled output is always a :class:`ScrubbedText` as well.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText, strip_ansi
from delta_harness.ledger import db

__all__ = [
    "PrecompileResult",
    "collect_precompile_metrics",
    "compile_artifact",
    "dedup_identical_lines",
    "json_list_to_tsv",
    "precompile",
    "prune_stack_traces",
    "tier0_compress",
]

_IDENTICAL_MARKER_RE = re.compile(r"\[x(\d+) identical lines\]")
_TIMESTAMP_CORE = (
    r"(?:\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
    r"|\d{2}:\d{2}:\d{2}(?:[.,]\d+)?"
    r"|[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})"
)
_TIMESTAMP_PREFIX_RE = re.compile(
    rf"^\s*(?:\[(?P<bracket>{_TIMESTAMP_CORE})\]|\((?P<paren>{_TIMESTAMP_CORE})\)|(?P<plain>{_TIMESTAMP_CORE}))(?=\s|$)"
)
_PY_FRAME_RE = re.compile(r'^\s*File "([^"]+)", line (\d+)(?:, in (.+))?$')
_JS_FRAME_RE = re.compile(r"^\s+at\s+(.+)$")
_LOG_LEVEL_RE = re.compile(
    r"^(?:\[(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)\]"
    r"|(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)\b)"
    r"[\s:|\-]*"
)
_LOG_LEVEL_TOKEN_RE = re.compile(
    r"^(?:\[(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)\]"
    r"|(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)\b)"
)
_PYTEST_ERROR_PREFIX_RE = re.compile(r"^E\s+")
_EXCEPTION_CANDIDATE_RE = re.compile(
    r"^(?P<name>(?:[A-Za-z_$]\w*\.)*[A-Za-z_$]\w*)"
    r"(?:\s*\[[^\]]+\])?"
    r"(?P<colon>:(?:\s.*)?)?$"
)
_EXCEPTION_SUFFIX_RE = re.compile(
    r"(?:Error|Exception|Warning|Interrupt|Exit|Failure|Failed|Iteration)$"
)
_SPECIAL_EXCEPTION_RE = re.compile(
    r"^(?:panic:|fatal(?:\s+error)?:|Exception in thread |Caused by:\s*|"
    r"Uncaught\s+|thread '[^']*' panicked)"
)
_SINGLE_EXCEPTION_TOKEN_RE = re.compile(r"^(?:[A-Za-z_$]\w*\.)*[A-Za-z_$]\w*$")
_TRACEBACK_HEADER = "Traceback (most recent call last):"
_TRACEBACK_CHAIN_MARKERS = (
    "During handling of the above exception",
    "The above exception was",
)
_JS_STACK_HINT_RE = re.compile(r"(?m)^[ \t]+at\s+")
_EXCEPTION_RE = re.compile(
    r"^(?:[A-Za-z_][\w.]*)?(?:Error|Exception|Warning|Interrupt|Exit|Failure|Failed)"
    r"(?::|\b)"
)
_LIBRARY_MARKERS = ("node_modules", "site-packages", "dist-packages")
_STDLIB_RE = re.compile(r"(?:[\\/]lib[\\/]python\d+(?:\.\d+)?[\\/]|[\\/]Lib[\\/])")
_PRECOMPILE_METRICS: ContextVar[dict[str, int] | None] = ContextVar(
    "delta_harness_precompile_metrics", default=None
)


@contextmanager
def collect_precompile_metrics() -> Iterator[dict[str, int]]:
    """Collect Tier 0 savings for precompile calls in the current context."""
    metrics = {"tier0_saved_tokens_est": 0}
    token = _PRECOMPILE_METRICS.set(metrics)
    try:
        yield metrics
    finally:
        _PRECOMPILE_METRICS.reset(token)


@dataclass(frozen=True)
class PrecompileResult:
    artifact: ScrubbedText
    compiled: ScrubbedText
    raw_bytes: int
    artifact_bytes: int
    compiled_bytes: int
    latency_ms: float
    saved_tokens_est: int
    transformations: tuple[str, ...] = ()
    artifact_sha256: str | None = None

    @property
    def reduction_pct(self) -> float:
        if self.raw_bytes <= 0:
            return 0.0
        return (1.0 - self.compiled_bytes / self.raw_bytes) * 100.0


def _is_library_frame(location: str) -> bool:
    normalized = location.replace("\\", "/").lower()
    if any(marker in normalized for marker in _LIBRARY_MARKERS):
        return True
    if "<frozen" in normalized or normalized.startswith("frozen "):
        return True
    return bool(_STDLIB_RE.search(location))


def _library_kind(location: str) -> str:
    normalized = location.replace("\\", "/").lower()
    if "node_modules" in normalized:
        return "node_modules"
    if "site-packages" in normalized:
        return "site-packages"
    if "dist-packages" in normalized:
        return "dist-packages"
    return "stdlib"


def prune_stack_traces(text: str) -> tuple[str, bool]:
    """Keep root exceptions and repo frames; collapse library frames to 1 line."""
    lines = text.split("\n")
    output: list[str] = []
    changed = False
    library_counts: Counter[str] = Counter()
    # A library frame's source-code line (indented, not a frame) is collapsed
    # together with the frame so no orphaned library snippet remains.
    skip_next_source = False

    def flush_library_frames() -> None:
        nonlocal changed
        if not library_counts:
            return
        total = sum(library_counts.values())
        detail = ", ".join(
            f"{name}={count}" for name, count in sorted(library_counts.items())
        )
        output.append(f"  ... [{total} library frames collapsed: {detail}]")
        library_counts.clear()
        changed = True

    for line in lines:
        python_frame = _PY_FRAME_RE.match(line)
        if python_frame:
            location = python_frame.group(1)
            if _is_library_frame(location):
                library_counts[_library_kind(location)] += 1
                changed = True
                skip_next_source = True
                continue
            skip_next_source = False
            flush_library_frames()
            output.append(line)
            continue

        js_frame = _JS_FRAME_RE.match(line)
        if js_frame:
            location = js_frame.group(1)
            if _is_library_frame(location):
                library_counts[_library_kind(location)] += 1
                changed = True
                skip_next_source = True
                continue
            skip_next_source = False
            flush_library_frames()
            output.append(line)
            continue

        if line.lstrip().startswith(("File \"", "at ")) and _is_library_frame(line):
            library_counts[_library_kind(line)] += 1
            changed = True
            skip_next_source = True
            continue

        if skip_next_source:
            skip_next_source = False
            # Indented source context belonging to the collapsed frame.
            if line.startswith(("    ", "\t")):
                changed = True
                continue

        skip_next_source = False
        flush_library_frames()
        output.append(line)

    flush_library_frames()
    return "\n".join(output), changed


def _split_timestamp_prefix(line: str) -> tuple[str | None, str]:
    """Return ``(timestamp, body_without_timestamp)`` or ``(None, line)``."""
    match = _TIMESTAMP_PREFIX_RE.match(line)
    if match is None:
        return None, line
    timestamp = (
        match.group("bracket") or match.group("paren") or match.group("plain")
    )
    if timestamp is None:
        return None, line
    return timestamp, line[match.end() :].lstrip()


def _strip_log_level_prefix(text: str) -> str:
    """Remove a leading log level token (``ERROR``, ``[WARN]``, ...)."""
    match = _LOG_LEVEL_RE.match(text)
    if match is None:
        return text
    rest = text[match.end() :].lstrip()
    return rest if rest else text


def _clean_line_content(line: str) -> str:
    """Strip timestamp, pytest ``E`` marker and log level for detection."""
    _, body = _split_timestamp_prefix(line)
    return _strip_log_level_prefix(
        _PYTEST_ERROR_PREFIX_RE.sub("", body.strip()).strip()
    )


def _line_indent_width(line: str) -> int:
    """Return content indentation after timestamp/log-level prefixes.

    A log level token and its single separator space are prefix syntax, not
    indentation, so traceback frames logged on every line still report their
    original indentation.
    """
    match = _TIMESTAMP_PREFIX_RE.match(line)
    rest = line[match.end() :] if match is not None else line
    if match is not None and rest.startswith((" ", "\t")):
        rest = rest[1:]
    leading = len(rest) - len(rest.lstrip(" \t"))
    candidate = rest[leading:]
    level_match = _LOG_LEVEL_TOKEN_RE.match(candidate)
    if level_match is not None:
        after = candidate[level_match.end() :]
        if after[:1] in (":", "|", "-"):
            after = after[1:]
        whitespace = len(after) - len(after.lstrip(" \t"))
        return leading + (max(0, whitespace - 1) if whitespace else 0)
    return leading


def _clean_exception_candidate(line: str) -> str | None:
    """Return the cleaned exception text if *line* is an exception line.

    Detection is generic: camel-case exception class names (including custom
    names without an ``Error`` suffix when followed by ``: message``), dotted
    module-qualified exceptions, pytest ``E   ...`` lines and common runtime
    panic/exception headers are accepted.
    """
    body = _clean_line_content(line)
    if not body:
        return None
    if _SPECIAL_EXCEPTION_RE.match(body):
        return body
    match = _EXCEPTION_CANDIDATE_RE.match(body)
    if match is None:
        return None
    name = match.group("name")
    colon = match.group("colon")
    last = name.rsplit(".", 1)[-1]
    if not any(ch.isupper() for ch in last) or not any(
        ch.islower() for ch in last
    ):
        return None
    if colon is None and not _EXCEPTION_SUFFIX_RE.search(last):
        return None
    return body


def _clean_exception_text(line: str) -> str | None:
    """Return a cleaned exception line, including single-token custom names."""
    candidate = _clean_exception_candidate(line)
    if candidate is not None:
        return candidate
    clean = _clean_line_content(line)
    if _SINGLE_EXCEPTION_TOKEN_RE.match(clean):
        last = clean.rsplit(".", 1)[-1]
        if any(ch.isupper() for ch in last) and any(
            ch.islower() for ch in last
        ):
            return clean
    return None


def _is_traceback_header(clean_line: str) -> bool:
    return _TRACEBACK_HEADER in clean_line


def _is_chain_marker(clean_line: str) -> bool:
    return clean_line.startswith(_TRACEBACK_CHAIN_MARKERS)


def _is_traceback_body_line(line: str, clean_line: str) -> bool:
    if _line_indent_width(line) > 0:
        return True
    return clean_line.startswith(
        ('File "', "File '", "at ", "...", "^", "~")
    )


def _traceback_regions(
    lines: list[str],
) -> list[tuple[int, int, int | None]]:
    """Return ``(start, end, exception_index)`` for each Python traceback.

    ``end`` is exclusive and ``exception_index`` points at the final exception
    line (or ``None`` when the traceback was truncated).  Indented continuation
    lines of the exception message are part of the region.
    """
    regions: list[tuple[int, int, int | None]] = []
    total = len(lines)
    index = 0
    while index < total:
        if _TRACEBACK_HEADER not in lines[index]:
            index += 1
            continue
        clean = _clean_line_content(lines[index])
        if not _is_traceback_header(clean):
            index += 1
            continue
        start = index
        exception_index: int | None = None
        probe = index + 1
        while probe < total:
            raw = lines[probe]
            clean = _clean_line_content(raw)
            if not clean:
                # A blank line before the exception means the traceback was
                # truncated; do not swallow the next log line as its error.
                break
            if _is_chain_marker(clean):
                break
            if _is_traceback_header(clean):
                # Leave the next traceback header for the outer scan.
                break
            if _is_traceback_body_line(raw, clean):
                probe += 1
                continue
            exception_text = _clean_exception_text(raw)
            if exception_text is None:
                # Log lines (with/without timestamps), pytest summaries and
                # other non-exception output end the traceback region.
                break
            exception_index = probe
            probe += 1
            # Absorb indented exception notes / multi-line message details.
            while probe < total:
                next_raw = lines[probe]
                next_clean = _clean_line_content(next_raw)
                if not next_clean or _is_chain_marker(next_clean):
                    break
                if _is_traceback_header(next_clean):
                    break
                if _is_traceback_body_line(next_raw, next_clean):
                    probe += 1
                    continue
                break
            break
        regions.append((start, probe, exception_index))
        index = max(probe, start + 1)
    return regions


def _traceback_line_indices(lines: list[str]) -> set[int]:
    """Indices belonging to traceback blocks that must stay verbatim."""
    masked: set[int] = set()
    for start, end, _ in _traceback_regions(lines):
        masked.update(range(start, end))
    for index, line in enumerate(lines):
        if any(marker in line for marker in _TRACEBACK_CHAIN_MARKERS):
            if _is_chain_marker(_clean_line_content(line)):
                masked.add(index)
    # JS/Node stack traces without a Python traceback header: exception line
    # followed by contiguous ``at ...`` frames.
    js_frames = [
        index
        for index, line in enumerate(lines)
        if _JS_FRAME_RE.match(line) is not None
    ]
    if js_frames:
        index = 0
        while index < len(js_frames):
            block_start = js_frames[index]
            block_end = block_start
            while (
                index + 1 < len(js_frames)
                and js_frames[index + 1] == block_end + 1
            ):
                index += 1
                block_end = js_frames[index]
            candidate_index = block_start - 1
            if (
                candidate_index >= 0
                and _clean_exception_candidate(lines[candidate_index])
                is not None
            ):
                masked.add(candidate_index)
                masked.update(range(block_start, block_end + 1))
            index += 1
    return masked


def dedup_identical_lines(text: str) -> tuple[str, bool]:
    """Collapse identical lines into ``[xN identical lines]`` markers.

    Only timestamp-prefixed lines are grouped when they are not consecutive
    (the total count plus first/last timestamps are kept after dropping the
    timestamp for comparison).  All other non-blank lines are collapsed only
    when they are consecutive, so source code and structured data keep their
    repeated non-adjacent lines untouched.  Traceback blocks are left verbatim
    so stack traces keep every frame and line in order.
    """
    lines = text.split("\n")
    masked: set[int] = set()
    if _TRACEBACK_HEADER in text or _JS_STACK_HINT_RE.search(text):
        masked = _traceback_line_indices(lines)

    parsed: list[tuple[str, str] | None] = [None] * len(lines)
    timestamp_stats: dict[str, dict[str, Any]] = {}
    for index, line in enumerate(lines):
        if index in masked or not line.strip():
            continue
        timestamp, body = _split_timestamp_prefix(line)
        if timestamp is None:
            continue
        parsed[index] = (timestamp, body)
        entry = timestamp_stats.get(body)
        if entry is None:
            timestamp_stats[body] = {
                "count": 1,
                "first_ts": timestamp,
                "last_ts": timestamp,
            }
        else:
            entry["count"] += 1
            entry["last_ts"] = timestamp
            if entry["first_ts"] is None:
                entry["first_ts"] = timestamp

    output: list[str] = []
    changed = False
    seen_timestamps: set[str] = set()
    total = len(lines)
    index = 0
    while index < total:
        line = lines[index]
        if index in masked:
            output.append(line)
            index += 1
            continue
        record = parsed[index]
        if record is not None:
            timestamp, body = record
            if body in seen_timestamps:
                changed = True
                index += 1
                continue
            seen_timestamps.add(body)
            entry = timestamp_stats[body]
            count = int(entry["count"])
            if count > 1:
                output.append(
                    f"{line} [x{count} identical lines] "
                    f"(first_ts={entry['first_ts']}, last_ts={entry['last_ts']})"
                )
                changed = True
            else:
                output.append(line)
            index += 1
            continue
        if not line.strip():
            # Collapse consecutive blank lines to a single blank line.
            run_end = index + 1
            while (
                run_end < total
                and run_end not in masked
                and not lines[run_end].strip()
            ):
                run_end += 1
            if run_end - index > 1:
                changed = True
            output.append(line)
            index = run_end
            continue
        # Non-timestamped lines are only merged when adjacent and identical.
        run_end = index + 1
        while (
            run_end < total
            and run_end not in masked
            and parsed[run_end] is None
            and lines[run_end].strip()
            and lines[run_end] == line
        ):
            run_end += 1
        count = run_end - index
        if count > 1:
            output.append(f"{line} [x{count} identical lines]")
            changed = True
        else:
            output.append(line)
        index = run_end
    return "\n".join(output), changed


def _tsv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        rendered = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    elif isinstance(value, bool):
        rendered = "true" if value else "false"
    else:
        rendered = str(value)
    return rendered.replace("\t", "\\t").replace("\n", "\\n").replace("\r", "\\r")


def _try_homogeneous_json_list(text: str) -> tuple[str, list[dict[str, Any]], list[str]] | None:
    stripped = text.strip()
    if not stripped or stripped[0] != "[":
        return None
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return None
    if not isinstance(parsed, list) or len(parsed) < 2:
        return None
    if not all(isinstance(item, dict) for item in parsed):
        return None
    columns = list(parsed[0].keys())
    if not columns:
        return None
    column_set = set(columns)
    for item in parsed:
        if set(item.keys()) != column_set:
            return None
    return stripped, parsed, columns


def json_list_to_tsv(text: str) -> tuple[str, bool]:
    """Compress a homogeneous JSON list of objects into schema + TSV rows."""
    candidate = _try_homogeneous_json_list(text)
    if candidate is None:
        return text, False
    _stripped, rows, columns = candidate
    schema_line = "# schema: " + "\t".join(columns)
    row_lines = [
        "\t".join(_tsv_cell(row.get(column)) for column in columns) for row in rows
    ]
    compiled = "\n".join([schema_line, *row_lines])
    if len(compiled) >= len(text.strip()):
        return text, False
    return compiled, True


def _compress_json_blocks(text: str) -> tuple[str, bool]:
    """Find JSON array blocks embedded in a log and convert each to TSV."""
    lines = text.split("\n")
    output: list[str] = []
    changed = False
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped == "[":
            depth = 0
            end_index: int | None = None
            for probe in range(index, len(lines)):
                depth += lines[probe].count("[") - lines[probe].count("]")
                if depth == 0:
                    end_index = probe
                    break
            if end_index is not None:
                block = "\n".join(lines[index : end_index + 1])
                compiled, converted = json_list_to_tsv(block)
                if converted:
                    output.append(compiled)
                    changed = True
                    index = end_index + 1
                    continue
        output.append(lines[index])
        index += 1
    return "\n".join(output), changed


def _cleanup_whitespace(text: str) -> tuple[str, bool]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    # Collapse runs of 2+ spaces inside a line to one (keeps indentation at col 0
    # intact only when the whole line is leading whitespace).
    cleaned: list[str] = []
    for line in lines:
        if line.strip():
            stripped = line.lstrip()
            leading = line[: len(line) - len(stripped)]
            cleaned.append(leading + re.sub(r"[ \t]{2,}", " ", stripped))
        else:
            cleaned.append("")
    # Trim leading/trailing blank lines and collapse repeated blanks.
    while cleaned and not cleaned[0]:
        cleaned.pop(0)
    while cleaned and not cleaned[-1]:
        cleaned.pop()
    result: list[str] = []
    for line in cleaned:
        if not line and result and not result[-1]:
            continue
        result.append(line)
    output = "\n".join(result)
    if output and not text.endswith("\n"):
        pass
    return output, output != text


def tier0_compress(text: str) -> tuple[str, tuple[str, ...]]:
    """Apply all Tier 0 transformations deterministically (no LLM)."""
    transformations: list[str] = []
    compiled, changed = json_list_to_tsv(text)
    if not changed:
        compiled, changed = _compress_json_blocks(text)
    if changed:
        transformations.append("json_to_tsv")
    compiled, changed = prune_stack_traces(compiled)
    if changed:
        transformations.append("stack_trace_prune")
    compiled, changed = dedup_identical_lines(compiled)
    if changed:
        transformations.append("dedup_lines")
    compiled, changed = _cleanup_whitespace(compiled)
    if changed:
        transformations.append("whitespace_cleanup")
    return compiled, tuple(transformations)


def _store_artifact(
    conn: sqlite3.Connection,
    artifact: ScrubbedText,
    digest: str,
    session_id: str,
) -> None:
    """Persist the full pre-Tier-0 artifact (ScrubbedText) in SQLite."""
    db.insert_file_blob(
        conn, session_id=session_id, content_sha256=digest, content_scrubbed=artifact
    )
    conn.commit()


def compile_artifact(
    artifact: ScrubbedText,
    vault: LocalTokenVault,
    *,
    raw_bytes: int | None = None,
) -> tuple[ScrubbedText, str, float, tuple[str, ...]]:
    """Run Tier 0 on an already-scrubbed artifact; returns compiled + stats."""
    started = time.perf_counter()
    compiled_text, transformations = tier0_compress(artifact.text)
    compiled = vault.scrub(compiled_text)
    latency_ms = (time.perf_counter() - started) * 1000.0
    return compiled, compiled_text, latency_ms, transformations


def precompile(
    text: str,
    vault: LocalTokenVault,
    *,
    conn: sqlite3.Connection | None = None,
    origin_path: str | None = None,
    session_id: str | None = None,
) -> PrecompileResult:
    """Run the strict post-tool pipeline and return artifact + Tier 0 output.

    Order: strip ANSI -> vault.scrub -> (optionally persist full artifact) ->
    Tier 0 compression -> final ScrubbedText.
    """
    raw_bytes = len(text.encode("utf-8"))
    stripped = strip_ansi(text)
    artifact = vault.scrub(stripped, origin_path=origin_path)
    artifact_bytes = len(artifact.text.encode("utf-8"))
    digest = hashlib.sha256(artifact.text.encode("utf-8")).hexdigest()
    if conn is not None:
        # Persisted before Tier 0 so inspect_receipt/rehydrate_ref can always
        # retrieve full (scrubbed) detail.
        if session_id is None:
            raise ValueError("session_id is required when persisting an artifact")
        _store_artifact(conn, artifact, digest, session_id)

    compiled, compiled_text, latency_ms, transformations = compile_artifact(
        artifact, vault
    )
    compiled_bytes = len(compiled.text.encode("utf-8"))
    saved_tokens = max(0, (len(artifact.text) - len(compiled_text) + 3) // 4)
    metrics = _PRECOMPILE_METRICS.get()
    if metrics is not None:
        metrics["tier0_saved_tokens_est"] = (
            metrics.get("tier0_saved_tokens_est", 0) + saved_tokens
        )
    return PrecompileResult(
        artifact=artifact,
        compiled=compiled,
        raw_bytes=raw_bytes,
        artifact_bytes=artifact_bytes,
        compiled_bytes=compiled_bytes,
        latency_ms=latency_ms,
        saved_tokens_est=saved_tokens,
        transformations=transformations,
        artifact_sha256=digest,
    )
