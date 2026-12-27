"""Confirmation prompt parsing for Delta Cockpit modals (FR-32 Stage B)."""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "CONFIRM_KIND_GENERIC",
    "CONFIRM_KIND_PROTECTED_PATH",
    "CONFIRM_KIND_SHELL",
    "ConfirmationRequest",
    "parse_confirmation_request",
]

CONFIRM_KIND_SHELL = "shell"
CONFIRM_KIND_PROTECTED_PATH = "protected_path"
CONFIRM_KIND_GENERIC = "generic"

_VAULT_MARKER_RE = re.compile(r"\[SEC_\d+\]")
_TIMEOUT_LINE_RE = re.compile(r"\n[ \t]*timeout:[ \t]*(\d+)[ \t]*s[ \t]*$")


@dataclass(frozen=True)
class ConfirmationRequest:
    """One scrubbed manual-confirmation request waiting for a UI decision."""

    request_id: int
    kind: str
    prompt: str
    command: str = ""
    cwd: str = ""
    timeout_sec: int | None = None
    path: str = ""
    summary: str = ""
    vault_markers: tuple[str, ...] = ()

    @property
    def has_vault_handle(self) -> bool:
        return bool(self.vault_markers)


def _vault_markers(text: str) -> tuple[str, ...]:
    seen: list[str] = []
    for match in _VAULT_MARKER_RE.finditer(str(text or "")):
        marker = match.group(0)
        if marker not in seen:
            seen.append(marker)
    return tuple(seen)


def _parse_shell_prompt(raw: str, first: str, *, cwd: str) -> ConfirmationRequest:
    rest = raw[len(first) + 1 :] if "\n" in raw else ""
    timeout_sec: int | None = None
    match = _TIMEOUT_LINE_RE.search(rest)
    if match is not None:
        try:
            timeout_sec = int(match.group(1))
        except ValueError:
            timeout_sec = None
        command_block = rest[: match.start()]
    else:
        command_block = rest
    # The shell tool prefixes the command with exactly two spaces; preserve
    # everything else (including newlines and indentation) verbatim.
    if command_block.startswith("  "):
        command_block = command_block[2:]
    return ConfirmationRequest(
        request_id=0,
        kind=CONFIRM_KIND_SHELL,
        prompt=raw,
        command=command_block,
        cwd=str(cwd or ""),
        timeout_sec=timeout_sec,
        vault_markers=_vault_markers(raw),
    )


def _parse_protected_path_prompt(
    raw: str, *, cwd: str
) -> ConfirmationRequest:
    path = ""
    summary = ""
    for line in raw.splitlines()[1:]:
        stripped = line.strip()
        lowered = stripped.lower()
        if lowered.startswith("path:"):
            path = stripped.split(":", 1)[1].strip()
        elif lowered.startswith("summary:"):
            summary = stripped.split(":", 1)[1].strip()
    return ConfirmationRequest(
        request_id=0,
        kind=CONFIRM_KIND_PROTECTED_PATH,
        prompt=raw,
        cwd=str(cwd or ""),
        path=path,
        summary=summary,
        vault_markers=_vault_markers(raw),
    )


def parse_confirmation_request(
    prompt: str,
    *,
    cwd: str = "",
    request_id: int = 0,
) -> ConfirmationRequest:
    """Build a :class:`ConfirmationRequest` from a tool confirmation prompt."""
    raw = str(prompt or "")
    lines = raw.split("\n")
    first = lines[0].strip() if lines else ""
    lowered = first.lower()
    if lowered.startswith("shell command requires manual confirmation"):
        request = _parse_shell_prompt(raw, lines[0], cwd=cwd)
    elif lowered.startswith("protected path requires manual confirmation"):
        request = _parse_protected_path_prompt(raw, cwd=cwd)
    else:
        body = raw
        request = ConfirmationRequest(
            request_id=0,
            kind=CONFIRM_KIND_GENERIC,
            prompt=raw,
            command=body,
            cwd=str(cwd or ""),
            vault_markers=_vault_markers(raw),
        )
    if request.request_id != int(request_id):
        return ConfirmationRequest(
            request_id=int(request_id),
            kind=request.kind,
            prompt=request.prompt,
            command=request.command,
            cwd=request.cwd,
            timeout_sec=request.timeout_sec,
            path=request.path,
            summary=request.summary,
            vault_markers=request.vault_markers,
        )
    return request
