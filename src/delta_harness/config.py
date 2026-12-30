"""Configuration loader with JSON/JSONC support and a single config source.

Resolution order when no explicit path is given:

1. The nearest project config (``harness.config.jsonc`` or
   ``harness.config.json``) walking up from the start directory.
2. ``~/.delta_harness/config.jsonc`` when no project config exists.
3. The packaged default config.

Sources are never merged: a project config with a missing required field is an
error instead of silently inheriting values from a global/default config.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from delta_harness.reasoning import CONFIG_EFFORT_VALUES

HARNESS_CONFIG_FILENAME = "harness.config.json"
HARNESS_CONFIG_FILENAMES = ("harness.config.jsonc", "harness.config.json")
GLOBAL_CONFIG_FILENAMES = ("config.jsonc", "config.json")
PACKAGE_DEFAULT_CONFIG = Path(__file__).with_name("default_config.json")

_REQUIRED_TOP_LEVEL_BINDINGS = ("planner", "executor")
_REASONING_EFFORTS = CONFIG_EFFORT_VALUES


class ConfigError(ValueError):
    """Raised for an invalid or ambiguous harness configuration."""


@dataclass(frozen=True)
class ResolvedConfig:
    path: Path
    data: dict[str, Any]
    source: str  # "project" | "global" | "package" | "explicit"
    workspace: Path

    @property
    def source_label(self) -> str:
        if self.source == "package":
            return "package-default"
        if self.source == "global":
            return "global (~/.delta_harness/config.jsonc)"
        return self.source


def harness_home() -> Path:
    """Return the global DeltaHarness home directory (``~/.delta_harness``)."""
    override = os.environ.get("DELTA_HARNESS_HOME")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".delta_harness"


def auth_store_path() -> Path:
    return harness_home() / "auth.json"


def _strip_jsonc(text: str, *, source: str) -> str:
    """Replace comments with whitespace while preserving string contents."""
    out: list[str] = []
    i = 0
    length = len(text)
    in_string = False
    quote = ""
    while i < length:
        char = text[i]
        if in_string:
            out.append(char)
            if char == "\\" and i + 1 < length:
                out.append(text[i + 1])
                i += 2
                continue
            if char == quote:
                in_string = False
                quote = ""
            i += 1
            continue
        if char in ('"', "'"):
            # JSON only allows double quotes; still track single quotes so a
            # misplaced apostrophe does not swallow a whole // comment.
            in_string = True
            quote = char
            out.append(char)
            i += 1
            continue
        if char == "/" and i + 1 < length and text[i + 1] == "/":
            while i < length and text[i] not in "\r\n":
                out.append(" ")
                i += 1
            continue
        if char == "/" and i + 1 < length and text[i + 1] == "*":
            out.append("  ")
            i += 2
            closed = False
            while i < length:
                if text[i] == "*" and i + 1 < length and text[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    closed = True
                    break
                out.append("\n" if text[i] in "\r\n" else " ")
                i += 1
            if not closed:
                raise ConfigError(f"{source}: unterminated block comment")
            continue
        out.append(char)
        i += 1
    return "".join(out)


def _strip_trailing_commas(text: str, *, source: str) -> str:
    out: list[str] = []
    i = 0
    length = len(text)
    in_string = False
    quote = ""
    while i < length:
        char = text[i]
        if in_string:
            out.append(char)
            if char == "\\" and i + 1 < length:
                out.append(text[i + 1])
                i += 2
                continue
            if char == quote:
                in_string = False
                quote = ""
            i += 1
            continue
        if char in ('"', "'"):
            in_string = True
            quote = char
            out.append(char)
            i += 1
            continue
        if char == ",":
            j = i + 1
            while j < length and text[j] in " \t\r\n":
                j += 1
            if j < length and text[j] in "}]":
                i += 1
                continue
        out.append(char)
        i += 1
    return "".join(out)


def parse_jsonc(text: str, *, source: str = "<config>") -> dict[str, Any]:
    """Parse JSONC (comments + trailing commas) and return a JSON object.

    Error messages include the source path/line but never echo the file body,
    which could contain literal API keys.
    """
    if not isinstance(text, str):
        raise ConfigError(f"{source}: config content must be text")
    cleaned = text.lstrip("\ufeff")
    without_comments = _strip_jsonc(cleaned, source=source)
    without_commas = _strip_trailing_commas(without_comments, source=source)
    try:
        data = json.loads(without_commas)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"{source}: invalid JSON/JSONC: {exc.msg} at line {exc.lineno} "
            f"column {exc.colno}"
        ) from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{source}: top-level value must be a JSON object")
    return data


# --- Comment-preserving JSONC span editor -----------------------------------


@dataclass
class _JsonProp:
    key: str
    key_start: int
    key_end: int
    value: "_JsonNode"
    comma_start: int | None = None
    comma_end: int | None = None

    @property
    def start(self) -> int:
        return self.key_start

    @property
    def end(self) -> int:
        return self.comma_end if self.comma_end is not None else self.value.end


@dataclass
class _JsonNode:
    kind: str
    start: int
    end: int
    value: Any = None
    props: list[_JsonProp] = field(default_factory=list)
    items: list["_JsonNode"] = field(default_factory=list)


class _JsoncTreeParser:
    """Minimal JSONC recursive-descent parser recording source spans."""

    def __init__(self, text: str, *, source: str) -> None:
        self.text = text
        self.source = source
        self.pos = 0
        self.length = len(text)

    def error(self, message: str) -> ConfigError:
        return ConfigError(
            f"{self.source}: invalid JSON/JSONC: {message} at position {self.pos}"
        )

    def skip(self) -> None:
        while self.pos < self.length:
            char = self.text[self.pos]
            if char in " \t\r\n":
                self.pos += 1
                continue
            if char == "/" and self.pos + 1 < self.length:
                nxt = self.text[self.pos + 1]
                if nxt == "/":
                    self.pos += 2
                    while self.pos < self.length and self.text[self.pos] not in "\r\n":
                        self.pos += 1
                    continue
                if nxt == "*":
                    self.pos += 2
                    closed = False
                    while self.pos + 1 < self.length:
                        if self.text[self.pos] == "*" and self.text[self.pos + 1] == "/":
                            self.pos += 2
                            closed = True
                            break
                        self.pos += 1
                    if not closed:
                        raise self.error("unterminated block comment")
                    continue
            break

    def parse(self) -> _JsonNode:
        self.skip()
        node = self.parse_value()
        self.skip()
        if self.pos != self.length:
            raise self.error("unexpected trailing content")
        return node

    def parse_value(self) -> _JsonNode:
        self.skip()
        if self.pos >= self.length:
            raise self.error("unexpected end of input")
        char = self.text[self.pos]
        if char == "{":
            return self.parse_object()
        if char == "[":
            return self.parse_array()
        if char == '"':
            return self.parse_string()
        start = self.pos
        pattern = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null")
        match = pattern.match(self.text, self.pos)
        if match is None:
            raise self.error("unexpected value")
        raw = match.group(0)
        self.pos = match.end()
        if raw == "true":
            value: Any = True
        elif raw == "false":
            value = False
        elif raw == "null":
            value = None
        else:
            try:
                value = json.loads(raw)
            except ValueError as exc:
                raise self.error("invalid number") from exc
        return _JsonNode("literal", start, self.pos, value=value)

    def parse_string(self) -> _JsonNode:
        start = self.pos
        if self.text[self.pos] != '"':
            raise self.error("expected string")
        self.pos += 1
        while self.pos < self.length:
            char = self.text[self.pos]
            if char == "\\":
                self.pos += 2
                continue
            if char == '"':
                self.pos += 1
                raw = self.text[start : self.pos]
                try:
                    value = json.loads(raw)
                except ValueError as exc:
                    raise self.error("invalid string") from exc
                return _JsonNode("string", start, self.pos, value=value)
            if char in "\r\n":
                raise self.error("unterminated string")
            self.pos += 1
        raise self.error("unterminated string")

    def parse_object(self) -> _JsonNode:
        start = self.pos
        self.pos += 1
        props: list[_JsonProp] = []
        self.skip()
        if self.pos < self.length and self.text[self.pos] == "}":
            self.pos += 1
            return _JsonNode("object", start, self.pos, props=props)
        while True:
            self.skip()
            if self.pos >= self.length:
                raise self.error("unterminated object")
            if self.text[self.pos] == "}":
                self.pos += 1
                break
            key_node = self.parse_string()
            key = str(key_node.value)
            self.skip()
            if self.pos >= self.length or self.text[self.pos] != ":":
                raise self.error("expected ':'")
            self.pos += 1
            value_node = self.parse_value()
            prop = _JsonProp(key, key_node.start, key_node.end, value_node)
            props.append(prop)
            self.skip()
            if self.pos >= self.length:
                raise self.error("unterminated object")
            char = self.text[self.pos]
            if char == ",":
                prop.comma_start = self.pos
                prop.comma_end = self.pos + 1
                self.pos += 1
                self.skip()
                if self.pos < self.length and self.text[self.pos] == "}":
                    self.pos += 1
                    break
                continue
            if char == "}":
                self.pos += 1
                break
            raise self.error("expected ',' or '}'")
        return _JsonNode("object", start, self.pos, props=props)

    def parse_array(self) -> _JsonNode:
        start = self.pos
        self.pos += 1
        items: list[_JsonNode] = []
        self.skip()
        if self.pos < self.length and self.text[self.pos] == "]":
            self.pos += 1
            return _JsonNode("array", start, self.pos, items=items)
        while True:
            self.skip()
            if self.pos >= self.length:
                raise self.error("unterminated array")
            if self.text[self.pos] == "]":
                self.pos += 1
                break
            items.append(self.parse_value())
            self.skip()
            if self.pos >= self.length:
                raise self.error("unterminated array")
            char = self.text[self.pos]
            if char == ",":
                self.pos += 1
                self.skip()
                if self.pos < self.length and self.text[self.pos] == "]":
                    self.pos += 1
                    break
                continue
            if char == "]":
                self.pos += 1
                break
            raise self.error("expected ',' or ']'")
        return _JsonNode("array", start, self.pos, items=items)


def _parse_jsonc_tree(text: str, *, source: str) -> _JsonNode:
    return _JsoncTreeParser(text, source=source).parse()


def _node_to_value(node: _JsonNode) -> Any:
    if node.kind == "object":
        return {prop.key: _node_to_value(prop.value) for prop in node.props}
    if node.kind == "array":
        return [_node_to_value(item) for item in node.items]
    return node.value


def _line_indent_at(text: str, pos: int) -> str:
    line_start = text.rfind("\n", 0, pos) + 1
    prefix = text[line_start:pos]
    if prefix.strip(" \t") == "":
        return prefix
    return ""


def _find_prop(node: _JsonNode, key: str) -> _JsonProp | None:
    for prop in node.props:
        if prop.key == key:
            return prop
    return None


def _serialize_json_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _set_path_once(text: str, path: Sequence[str], value: Any, *, source: str) -> str:
    tree = _parse_jsonc_tree(text, source=source)
    if tree.kind != "object":
        raise ConfigError(f"{source}: config root must be an object")
    node = tree
    for index, part in enumerate(path[:-1]):
        if node.kind != "object":
            raise ConfigError(
                f"{source}: cannot set {'.'.join(path)} through non-object value"
            )
        prop = _find_prop(node, str(part))
        if prop is not None:
            node = prop.value
            continue
        nested: Any = value
        for remaining in reversed(path[index + 1 :]):
            nested = {remaining: nested}
        prop_text = f"{json.dumps(str(part), ensure_ascii=False)}: {_serialize_json_value(nested)}"
        if node.props:
            prop_indent = _line_indent_at(text, node.props[-1].key_start)
            if not prop_indent:
                close_indent = _line_indent_at(text, node.start)
                prop_indent = close_indent + "  "
            last = node.props[-1]
            insert_at = last.comma_end if last.comma_end is not None else last.value.end
            separator = "" if last.comma_end is not None else ","
            insertion = f"{separator}\n{prop_indent}{prop_text}"
            return text[:insert_at] + insertion + text[insert_at:]
        close_indent = _line_indent_at(text, node.start)
        prop_indent = close_indent + "  "
        inner_start = node.start + 1
        inner_end = node.end - 1
        insertion = f"\n{prop_indent}{prop_text}\n{close_indent}"
        return text[:inner_start] + insertion + text[inner_end:]
    if node.kind != "object":
        raise ConfigError(
            f"{source}: cannot set {'.'.join(path)} through non-object value"
        )
    prop = _find_prop(node, str(path[-1]))
    if prop is not None:
        return (
            text[: prop.value.start]
            + _serialize_json_value(value)
            + text[prop.value.end :]
        )
    key = str(path[-1])
    prop_text = f"{json.dumps(key, ensure_ascii=False)}: {_serialize_json_value(value)}"
    if node.props:
        prop_indent = _line_indent_at(text, node.props[-1].key_start)
        if not prop_indent:
            close_indent = _line_indent_at(text, node.start)
            prop_indent = close_indent + "  "
        last = node.props[-1]
        insert_at = last.comma_end if last.comma_end is not None else last.value.end
        separator = "" if last.comma_end is not None else ","
        insertion = f"{separator}\n{prop_indent}{prop_text}"
        return text[:insert_at] + insertion + text[insert_at:]
    close_indent = _line_indent_at(text, node.start)
    prop_indent = close_indent + "  "
    insertion = f"\n{prop_indent}{prop_text}\n{close_indent}"
    return text[: node.start + 1] + insertion + text[node.end - 1 :]


def set_jsonc_path(
    text: str, path: Sequence[str], value: Any, *, source: str = "<config>"
) -> str:
    """Set a JSONC path while preserving comments and trailing commas."""
    parts = [str(part) for part in path]
    if not parts:
        raise ConfigError(f"{source}: config path must not be empty")
    return _set_path_once(text, parts, value, source=source)


def delete_jsonc_path(
    text: str, path: Sequence[str], *, source: str = "<config>"
) -> str:
    """Delete a JSONC path if present, preserving comments elsewhere."""
    parts = [str(part) for part in path]
    if not parts:
        raise ConfigError(f"{source}: config path must not be empty")
    tree = _parse_jsonc_tree(text, source=source)
    node = tree
    for part in parts[:-1]:
        if node.kind != "object":
            return text
        prop = _find_prop(node, part)
        if prop is None or prop.value.kind != "object":
            return text
        node = prop.value
    if node.kind != "object":
        return text
    target = _find_prop(node, parts[-1])
    if target is None:
        return text
    removals: list[tuple[int, int]] = []
    if target.comma_start is not None:
        removals.append((target.key_start, target.comma_end or target.comma_end + 1))
    else:
        idx = node.props.index(target)
        removals.append((target.key_start, target.value.end))
        if idx > 0:
            prev = node.props[idx - 1]
            if prev.comma_start is not None:
                removals.append((prev.comma_start, prev.comma_end or prev.comma_start + 1))
    result = text
    for start, end in sorted(removals, key=lambda item: item[0], reverse=True):
        result = result[:start] + result[end:]
    return result


def global_config_target() -> Path:
    """Return the global config path to create/update (existing or jsonc)."""
    existing = _find_global_config()
    if existing is not None:
        return existing.resolve()
    return harness_home() / "config.jsonc"


def write_validated_config_text(
    path: str | Path,
    text: str,
    *,
    backup_original: bool = False,
) -> Path:
    """Validate JSONC text and atomically replace ``path`` (optional .bak)."""
    target = Path(path).expanduser()
    data = parse_jsonc(text, source=str(target))
    _validate_config(data, path=target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if backup_original and target.is_file():
        backup = target.with_name(target.name + ".bak")
        backup.write_bytes(target.read_bytes())
    fd, temporary = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    temp_path = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(temp_path, target)
    finally:
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass
    return target.resolve()


def _list_project_candidates(directory: Path) -> list[Path]:
    return [directory / name for name in HARNESS_CONFIG_FILENAMES if (directory / name).is_file()]


def _find_project_config(start: Path) -> Path | None:
    current = start.resolve()
    if current.is_file():
        current = current.parent
    for directory in (current, *current.parents):
        candidates = _list_project_candidates(directory)
        if len(candidates) > 1:
            names = ", ".join(path.name for path in candidates)
            raise ConfigError(
                f"ambiguous config in {directory}: found both {names}; "
                "keep only one of harness.config.jsonc / harness.config.json"
            )
        if candidates:
            return candidates[0]
    return None


def _find_global_config() -> Path | None:
    directory = harness_home()
    candidates = [
        directory / name
        for name in GLOBAL_CONFIG_FILENAMES
        if (directory / name).is_file()
    ]
    if len(candidates) > 1:
        names = ", ".join(path.name for path in candidates)
        raise ConfigError(
            f"ambiguous global config in {directory}: found both {names}; "
            "keep only one of config.jsonc / config.json"
        )
    return candidates[0] if candidates else None


def resolve_config(
    path: str | Path | None = None,
    *,
    start: str | Path | None = None,
) -> ResolvedConfig:
    """Resolve exactly one active config source and validate it."""
    if path is not None:
        config_path = Path(path).expanduser()
        if not config_path.is_file():
            raise FileNotFoundError(f"config file not found: {config_path}")
        config_path = config_path.resolve()
        source = "explicit"
        workspace = config_path.parent
    else:
        start_path = Path(start).resolve() if start is not None else Path.cwd().resolve()
        project = _find_project_config(start_path)
        if project is not None:
            config_path = project.resolve()
            source = "project"
            workspace = config_path.parent
        else:
            global_path = _find_global_config()
            if global_path is not None:
                config_path = global_path.resolve()
                source = "global"
                workspace = start_path if start_path.is_dir() else start_path.parent
            else:
                config_path = PACKAGE_DEFAULT_CONFIG.resolve()
                source = "package"
                workspace = start_path if start_path.is_dir() else start_path.parent
    text = config_path.read_text(encoding="utf-8-sig")
    data = parse_jsonc(text, source=str(config_path))
    _validate_config(data, path=config_path)
    return ResolvedConfig(
        path=config_path, data=data, source=source, workspace=workspace
    )


def find_config(start: str | Path | None = None) -> Path | None:
    """Return the active project/global/default config path.

    Kept as a path-returning compatibility helper; callers that need the
    source/workspace metadata should use :func:`resolve_config`.
    """
    return resolve_config(start=start).path


def load_raw_config(path: str | Path) -> dict[str, Any]:
    """Parse a config file without schema validation (internal helpers only)."""
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(f"config file not found: {config_path}")
    config_path = config_path.resolve()
    text = config_path.read_text(encoding="utf-8-sig")
    return parse_jsonc(text, source=str(config_path))


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the single active config (searching project -> global -> package)."""
    return resolve_config(path=path).data


def tui_preferences(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return TUI preferences from the single active config (no merging)."""
    theme = "dark"
    if isinstance(config, Mapping):
        section = config.get("tui")
        if isinstance(section, Mapping):
            candidate = str(section.get("theme") or "").strip().lower()
            if candidate in {"dark", "light"}:
                theme = candidate
    return {"theme": theme}


def save_tui_preferences(
    path: str | Path,
    preferences: Mapping[str, Any],
    *,
    source: str = "explicit",
) -> Path:
    """Persist TUI preferences into the active single-source config file.

    A project/global/explicit config is updated in place (only its own ``tui``
    section; no cross-file merge).  When the active config is the packaged
    default, a complete global config is created at
    ``~/.delta_harness/config.json`` from the packaged defaults plus the
    preference so resolution remains single-source.
    """
    target = Path(path).expanduser()
    resolved_target = target.resolve() if target.exists() else target
    is_package = source == "package" or (
        resolved_target == PACKAGE_DEFAULT_CONFIG.resolve()
    )
    if is_package:
        target = global_config_target()
        text = PACKAGE_DEFAULT_CONFIG.read_text(encoding="utf-8-sig")
    else:
        if not target.is_file():
            raise FileNotFoundError(f"config file not found: {target}")
        text = target.read_text(encoding="utf-8-sig")
    for key, value in preferences.items():
        if str(key) == "theme":
            candidate = str(value or "").strip().lower()
            if candidate not in {"dark", "light"}:
                raise ConfigError("tui.theme must be 'dark' or 'light'")
            text = set_jsonc_path(text, ["tui", "theme"], candidate, source=str(target))
        else:
            text = set_jsonc_path(
                text, ["tui", str(key)], value, source=str(target)
            )
    return write_validated_config_text(target, text)


# --- Validation --------------------------------------------------------------


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be an object")
    return value


def validate_url(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{label} is required and must be a non-empty URL")
    text = value.strip()
    parsed = urlparse(text)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigError(f"{label} must be an http(s) URL, got {text!r}")
    return text


def validate_binding_fields(
    binding: dict[str, Any],
    label: str,
    *,
    require_provider: bool = False,
    allow_unconfigured: bool = False,
) -> None:
    if not isinstance(binding, dict):
        raise ConfigError(f"{label} must be an object")
    provider = binding.get("provider")
    provider_present = isinstance(provider, str) and bool(provider.strip())
    model_id = binding.get("id")
    model_id_present = isinstance(model_id, str) and bool(model_id.strip())
    unconfigured = allow_unconfigured and not provider_present and not model_id_present
    if not unconfigured:
        if require_provider and not provider_present:
            raise ConfigError(f"{label}.provider is required")
        if provider is not None and not provider_present:
            raise ConfigError(f"{label}.provider must be a non-empty string")
        if not model_id_present:
            raise ConfigError(f"{label}.id is required and must be a non-empty string")
    context_limit = binding.get("context_limit")
    if not _is_positive_int(context_limit):
        raise ConfigError(f"{label}.context_limit is required and must be > 0")
    output_limit = binding.get("output_limit")
    if not _is_positive_int(output_limit):
        raise ConfigError(f"{label}.output_limit is required and must be > 0")
    if int(output_limit) > int(context_limit):
        raise ConfigError(f"{label}.output_limit must be <= context_limit")
    reasoning = binding.get("reasoning_effort")
    if reasoning is not None:
        if (
            not isinstance(reasoning, str)
            or reasoning.strip().lower() not in _REASONING_EFFORTS
        ):
            raise ConfigError(
                f"{label}.reasoning_effort must be one of "
                f"{', '.join(sorted(_REASONING_EFFORTS))}"
            )
    for key in (
        "price_miss_per_1m",
        "price_hit_per_1m",
        "price_write_per_1m",
        "price_out_per_1m",
        "price_cache_read_per_1m",
        "price_cache_write_per_1m",
    ):
        value = binding.get(key)
        if value is None or value == "":
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or value < 0
            or not math.isfinite(float(value))
        ):
            raise ConfigError(f"{label}.{key} must be a non-negative number or empty")
    cache_free = binding.get("cache_free")
    if cache_free is not None and not isinstance(cache_free, bool):
        raise ConfigError(f"{label}.cache_free must be a boolean")


def _validate_provider_entry(name: str, entry: Any) -> None:
    label = f"providers.{name}"
    if not isinstance(entry, dict):
        raise ConfigError(f"{label} must be an object")
    provider_type = entry.get("type")
    if provider_type is not None and provider_type not in {
        "openai-compatible",
        "anthropic",
    }:
        raise ConfigError(
            f"{label}.type must be 'openai-compatible' or 'anthropic'"
        )
    # A preset may fill type/base_url; actual resolution/validation lives in
    # providers.py, but custom/bare entries must still be explicit here.
    if provider_type is None and not entry.get("preset"):
        raise ConfigError(f"{label}.type is required")
    if entry.get("base_url") is not None:
        validate_url(entry.get("base_url"), f"{label}.base_url")
    elif not entry.get("preset"):
        raise ConfigError(f"{label}.base_url is required")


def _validate_config(data: dict[str, Any], *, path: Path) -> None:
    source = str(path)
    if not isinstance(data, dict):
        raise ConfigError(f"{source}: config must be a JSON object")
    models = data.get("models")
    if not isinstance(models, dict):
        raise ConfigError(f"{source}: missing required field: models")
    for role in _REQUIRED_TOP_LEVEL_BINDINGS:
        if role not in models:
            raise ConfigError(f"{source}: missing required field: models.{role}")
        validate_binding_fields(
            _require_mapping(models.get(role), f"models.{role}"),
            f"models.{role}",
            require_provider=False,
            allow_unconfigured=True,
        )
    providers = data.get("providers")
    gateway = data.get("gateway")
    if providers is None and gateway is None:
        raise ConfigError(
            f"{source}: missing required field: gateway (or providers)"
        )
    if gateway is not None:
        if not isinstance(gateway, dict):
            raise ConfigError(f"{source}: gateway must be an object")
        validate_url(gateway.get("base_url"), "gateway.base_url")
        runtime_raw = data.get("runtime")
        runtime_map = runtime_raw if isinstance(runtime_raw, dict) else {}
        legacy_raw_ttl = gateway.get(
            "prompt_cache_ttl",
            gateway.get(
                "cache_ttl",
                gateway.get(
                    "prompt_cache_retention",
                    runtime_map.get(
                        "prompt_cache_ttl",
                        runtime_map.get(
                            "cache_ttl", runtime_map.get("prompt_cache_retention")
                        ),
                    ),
                ),
            ),
        )
        if legacy_raw_ttl is not None:
            from delta_harness import cache_ttl

            try:
                cache_ttl.resolve_cache_ttl_policy(
                    "openai-compatible",
                    preset="9router",
                    configured=legacy_raw_ttl,
                )
            except ValueError as exc:
                raise ConfigError(
                    f"{source}: gateway.prompt_cache_ttl: {exc}"
                ) from exc
    if providers is not None:
        if not isinstance(providers, dict) or not providers:
            raise ConfigError(f"{source}: providers must be a non-empty object")
        for name, entry in providers.items():
            _validate_provider_entry(str(name), entry)
        for role in _REQUIRED_TOP_LEVEL_BINDINGS:
            binding = models[role]
            validate_binding_fields(
                binding,
                f"models.{role}",
                require_provider=False,
                allow_unconfigured=True,
            )
            provider_name = str(binding.get("provider") or "").strip()
            binding_id = str(binding.get("id") or "").strip()
            if not provider_name and not binding_id:
                # Provider presets ship with an unconfigured model binding;
                # /connect fills provider+id for both roles.
                continue
            if provider_name not in providers:
                raise ConfigError(
                    f"{source}: models.{role}.provider references unknown "
                    f"provider {provider_name!r}"
                )
            fallback = binding.get("fallback")
            if isinstance(fallback, dict):
                fb_provider = fallback.get("provider")
                if not isinstance(fb_provider, str) or fb_provider not in providers:
                    raise ConfigError(
                        f"{source}: models.{role}.fallback.provider must reference "
                        "a configured provider"
                    )
                if not isinstance(fallback.get("id"), str) or not fallback["id"].strip():
                    raise ConfigError(
                        f"{source}: models.{role}.fallback.id is required"
                    )
            elif fallback is not None and not isinstance(fallback, str):
                raise ConfigError(
                    f"{source}: models.{role}.fallback must be a string or object"
                )
    else:
        for role in _REQUIRED_TOP_LEVEL_BINDINGS:
            binding = models[role]
            validate_binding_fields(
                binding, f"models.{role}", require_provider=False
            )
            provider_name = binding.get("provider")
            if provider_name not in (None, "9router", "gateway"):
                raise ConfigError(
                    f"{source}: models.{role}.provider {provider_name!r} requires "
                    "a providers section"
                )
    worker_free = models.get("worker_free")
    if worker_free is not None:
        if not isinstance(worker_free, list):
            raise ConfigError(f"{source}: models.worker_free must be a list")
        for index, item in enumerate(worker_free):
            if isinstance(item, str):
                if not item.strip():
                    raise ConfigError(
                        f"{source}: models.worker_free[{index}] must not be empty"
                    )
            elif isinstance(item, dict):
                validate_binding_fields(
                    item, f"models.worker_free[{index}]", require_provider=False
                )
            else:
                raise ConfigError(
                    f"{source}: models.worker_free[{index}] must be a string or object"
                )
    for section in ("ledger", "runtime", "guard", "memory", "planner_executor", "tool_output", "vault", "tui", "tools", "router"):
        value = data.get(section)
        if value is not None and not isinstance(value, dict):
            raise ConfigError(f"{source}: {section} must be an object")
    guard_section = data.get("guard")
    if isinstance(guard_section, dict):
        for key in (
            "max_turns_per_task",
            "max_tokens_per_task",
            "max_same_error",
            "max_tokens_per_day",
        ):
            if key in guard_section and guard_section.get(key) is not None:
                if not _is_positive_int(guard_section.get(key)):
                    raise ConfigError(
                        f"{source}: guard.{key} must be a positive integer"
                    )
        deny_paths = guard_section.get("deny_paths")
        if deny_paths is not None:
            if not isinstance(deny_paths, list) or any(
                not isinstance(item, str) or not item.strip()
                for item in deny_paths
            ):
                raise ConfigError(
                    f"{source}: guard.deny_paths must be a list of non-empty strings"
                )
    for retry_section in ("router", "runtime", "gateway"):
        section_value = data.get(retry_section)
        if not isinstance(section_value, dict):
            continue
        if "max_retries" in section_value and section_value.get("max_retries") is not None:
            raw_retries = section_value.get("max_retries")
            if (
                isinstance(raw_retries, bool)
                or not isinstance(raw_retries, int)
                or raw_retries < 0
            ):
                raise ConfigError(
                    f"{source}: {retry_section}.max_retries must be a "
                    "non-negative integer"
                )
        if (
            "retry_backoff_sec" in section_value
            and section_value.get("retry_backoff_sec") is not None
        ):
            raw_backoff = section_value.get("retry_backoff_sec")
            if (
                isinstance(raw_backoff, bool)
                or not isinstance(raw_backoff, (int, float))
                or not math.isfinite(float(raw_backoff))
                or float(raw_backoff) < 0
            ):
                raise ConfigError(
                    f"{source}: {retry_section}.retry_backoff_sec must be a "
                    "non-negative finite number"
                )
    tui_section = data.get("tui")
    if isinstance(tui_section, dict):
        theme = tui_section.get("theme")
        if theme is not None and (
            not isinstance(theme, str) or theme.strip().lower() not in {"dark", "light"}
        ):
            raise ConfigError(f"{source}: tui.theme must be 'dark' or 'light'")
    tools_section = data.get("tools")
    if isinstance(tools_section, dict):
        from delta_harness.providers import normalize_allowlist_entries

        def _validate_allow(key: str, value: Any, label: str) -> None:
            if value is not None:
                try:
                    normalize_allowlist_entries(value, label)
                except ConfigError as exc:
                    raise ConfigError(f"{source}: {exc}") from exc

        _validate_allow(
            "network_allowlist",
            tools_section.get("network_allowlist"),
            "tools.network_allowlist",
        )
        web_section = tools_section.get("web")
        if web_section is not None:
            if not isinstance(web_section, dict):
                raise ConfigError(f"{source}: tools.web must be an object")
            for key in ("allowlist", "network_allowlist"):
                _validate_allow(key, web_section.get(key), f"tools.web.{key}")
        for tool_name in ("websearch", "webfetch"):
            tool_section = tools_section.get(tool_name)
            if isinstance(tool_section, dict):
                for key in ("allowlist", "network_allowlist"):
                    _validate_allow(
                        key, tool_section.get(key), f"tools.{tool_name}.{key}"
                    )
            elif tool_section is not None and tool_name == "websearch":
                raise ConfigError(f"{source}: tools.websearch must be an object")
    runtime_section = data.get("runtime")
    if isinstance(runtime_section, dict) and runtime_section.get("network_allowlist") is not None:
        from delta_harness.providers import normalize_allowlist_entries

        try:
            normalize_allowlist_entries(
                runtime_section.get("network_allowlist"), "runtime.network_allowlist"
            )
        except ConfigError as exc:
            raise ConfigError(f"{source}: {exc}") from exc
    if providers is not None:
        from delta_harness.providers import validate_providers_config

        validate_providers_config(data, source=source)
