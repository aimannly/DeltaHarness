"""Read-only discovery helpers for SettingsHubModal (MCP, plugins, skills).

Pure Python (no Textual dependency) so the extension hub can be tested
headlessly and refreshed without touching network/process state.
"""

from __future__ import annotations

import importlib.metadata
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "discover_mcp_servers",
    "discover_plugins",
    "discover_skills",
    "plugin_entries",
    "skill_roots",
]


def _config_section(config: Any, name: str) -> Any:
    if isinstance(config, Mapping):
        return config.get(name)
    return None


def _mcp_entries(raw: Any) -> list[tuple[str, dict[str, Any]]]:
    entries: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw, Mapping):
        for name, value in raw.items():
            if isinstance(value, Mapping):
                data = dict(value)
                entries.append((str(data.get("name") or name), data))
            else:
                entries.append((str(name), {"command": value}))
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for index, item in enumerate(raw):
            if isinstance(item, Mapping):
                data = dict(item)
                name = str(
                    data.get("name") or data.get("id") or f"server-{index + 1}"
                )
                entries.append((name, data))
            elif isinstance(item, str) and item.strip():
                entries.append((item.strip(), {"name": item.strip()}))
    # De-duplicate by name while preserving order.
    seen: set[str] = set()
    unique: list[tuple[str, dict[str, Any]]] = []
    for name, data in entries:
        key = name.casefold()
        if not name or key in seen:
            continue
        seen.add(key)
        unique.append((name, data))
    return unique


def discover_mcp_servers(
    config: Any,
    *,
    overrides: Mapping[str, bool] | None = None,
    global_enabled: bool = True,
) -> list[dict[str, Any]]:
    """Return configured MCP servers with honest connection status.

    Status is one of ``connected``, ``disconnected`` or ``disabled``.  The
    repository has no live MCP transport in v0.5, so an enabled server is
    reported as ``disconnected`` unless the config entry explicitly records a
    connected/healthy state (``connected: true`` or ``status: connected``).
    """
    raw = _config_section(config, "mcp_servers")
    overrides = dict(overrides or {})
    rows: list[dict[str, Any]] = []
    for name, data in _mcp_entries(raw):
        raw_enabled = data.get("enabled", True)
        enabled = bool(raw_enabled) if not isinstance(raw_enabled, str) else (
            raw_enabled.strip().lower() not in {"0", "false", "no", "off", "disabled"}
        )
        if name in overrides:
            enabled = bool(overrides[name])
        command = str(
            data.get("command")
            or data.get("cmd")
            or data.get("url")
            or data.get("endpoint")
            or ""
        ).strip()
        explicit_status = str(data.get("status") or "").strip().lower()
        connected_flag = bool(data.get("connected", False))
        if not global_enabled or not enabled:
            status = "disabled"
        elif connected_flag or explicit_status == "connected":
            status = "connected"
        elif explicit_status in {"disconnected", "disabled"}:
            status = explicit_status
        else:
            status = "disconnected"
        rows.append(
            {
                "name": name,
                "command": command,
                "enabled": bool(enabled),
                "status": status,
                "status_raw": status,
            }
        )
    return rows


def set_config_mcp_enabled(
    config: Any, name: str, enabled: bool
) -> Any:
    """Return a shallow-copied config with ``mcp_servers.<name>.enabled`` set."""
    if not isinstance(config, Mapping):
        return config
    updated = dict(config)
    raw = updated.get("mcp_servers")
    if isinstance(raw, Mapping):
        mcp = {key: dict(value) if isinstance(value, Mapping) else value for key, value in raw.items()}
        for key in list(mcp):
            entry = mcp[key]
            if isinstance(entry, dict) and str(entry.get("name") or key) == name:
                entry["enabled"] = bool(enabled)
            elif key == name and not isinstance(entry, dict):
                mcp[key] = {"command": entry, "enabled": bool(enabled)}
        updated["mcp_servers"] = mcp
    elif isinstance(raw, list):
        items: list[Any] = []
        for index, item in enumerate(raw):
            if isinstance(item, Mapping):
                entry = dict(item)
                entry_name = str(entry.get("name") or entry.get("id") or f"server-{index + 1}")
                if entry_name == name:
                    entry["enabled"] = bool(enabled)
                items.append(entry)
            else:
                items.append(item)
        updated["mcp_servers"] = items
    return updated


def plugin_entries(config: Any) -> list[dict[str, Any]]:
    """Return installed/registered plugin entries (never invented data)."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(name: str, *, version: str = "", enabled: bool = True, source: str = "config") -> None:
        clean = str(name or "").strip()
        if not clean or clean.casefold() in seen:
            return
        seen.add(clean.casefold())
        rows.append(
            {
                "name": clean,
                "version": str(version or ""),
                "enabled": bool(enabled),
                "source": source,
            }
        )

    raw = _config_section(config, "plugins")
    global_enabled = True
    if isinstance(raw, Mapping):
        if "enabled" in raw and not isinstance(raw.get("enabled"), (list, tuple, set)):
            global_enabled = bool(raw.get("enabled"))
        items = raw.get("items") or raw.get("installed") or raw.get("registered")
        if isinstance(items, Mapping):
            for name, value in items.items():
                if isinstance(value, Mapping):
                    add(
                        str(value.get("name") or name),
                        version=str(value.get("version") or ""),
                        enabled=bool(value.get("enabled", True)),
                        source="config",
                    )
                else:
                    enabled_value = True if value is None else bool(value)
                    add(str(name), enabled=enabled_value, source="config")
        elif isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
            for item in items:
                if isinstance(item, Mapping):
                    add(
                        str(item.get("name") or item.get("id") or ""),
                        version=str(item.get("version") or ""),
                        enabled=bool(item.get("enabled", True)),
                        source="config",
                    )
                elif isinstance(item, str):
                    add(item, source="config")
        # Mapping entries directly under ``plugins`` (excluding control keys).
        for name, value in raw.items():
            if str(name) in {"enabled", "items", "installed", "registered"}:
                continue
            if isinstance(value, Mapping):
                add(
                    str(value.get("name") or name),
                    version=str(value.get("version") or ""),
                    enabled=bool(value.get("enabled", True)),
                    source="config",
                )
            elif isinstance(value, bool):
                add(str(name), enabled=value, source="config")
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for item in raw:
            if isinstance(item, Mapping):
                add(
                    str(item.get("name") or item.get("id") or ""),
                    version=str(item.get("version") or ""),
                    enabled=bool(item.get("enabled", True)),
                    source="config",
                )
            elif isinstance(item, str):
                add(item, source="config")
    if isinstance(raw, Mapping) and raw.get("enabled") is False:
        # Global plugins toggle off: keep entries visible but disabled.
        for row in rows:
            row["enabled"] = False
    _ = global_enabled
    # Real Python entry points registered for DeltaHarness plugins.
    try:
        points = importlib.metadata.entry_points()
        if hasattr(points, "select"):
            selected = points.select(group="delta_harness.plugins")
        else:  # pragma: no cover - legacy importlib.metadata API
            selected = points.get("delta_harness.plugins", [])  # type: ignore[attr-defined]
        for point in selected:
            dist_name = ""
            try:
                dist = getattr(point, "dist", None)
                dist_name = str(getattr(dist, "version", "") or "")
            except Exception:
                dist_name = ""
            add(
                str(getattr(point, "name", "") or ""),
                version=dist_name,
                enabled=True,
                source="entry_point",
            )
    except Exception:
        pass
    return rows


def discover_plugins(
    config: Any,
    *,
    global_enabled: bool = True,
    overrides: Mapping[str, bool] | None = None,
) -> list[dict[str, Any]]:
    overrides = dict(overrides or {})
    rows: list[dict[str, Any]] = []
    for entry in plugin_entries(config):
        enabled = bool(entry.get("enabled", True))
        if entry["name"] in overrides:
            enabled = bool(overrides[entry["name"]])
        if not global_enabled:
            enabled = False
        row = dict(entry)
        row["enabled"] = enabled
        row["status"] = "enabled" if enabled else "disabled"
        rows.append(row)
    return rows


def set_config_plugin_enabled(config: Any, name: str, enabled: bool) -> Any:
    if not isinstance(config, Mapping):
        return config
    updated = dict(config)
    raw = updated.get("plugins")
    if isinstance(raw, Mapping):
        plugins = {
            key: dict(value) if isinstance(value, Mapping) else value
            for key, value in raw.items()
        }
        for key, value in list(plugins.items()):
            if key in {"enabled", "items", "installed", "registered"}:
                continue
            if isinstance(value, dict) and str(value.get("name") or key) == name:
                value["enabled"] = bool(enabled)
            elif str(key) == name:
                if isinstance(value, dict):
                    value["enabled"] = bool(enabled)
                else:
                    plugins[key] = {"enabled": bool(enabled)}
        items = plugins.get("items") or plugins.get("installed") or plugins.get("registered")
        if isinstance(items, Mapping):
            for key, value in list(items.items()):
                if str(key) == name:
                    if isinstance(value, Mapping):
                        entry = dict(value)
                        entry["enabled"] = bool(enabled)
                        items[key] = entry
                    else:
                        items[key] = bool(enabled)
        elif isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
            new_items: list[Any] = []
            for item in items:
                if isinstance(item, Mapping):
                    entry = dict(item)
                    if str(entry.get("name") or entry.get("id") or "") == name:
                        entry["enabled"] = bool(enabled)
                    new_items.append(entry)
                else:
                    new_items.append(item)
            for key in ("items", "installed", "registered"):
                if key in plugins:
                    plugins[key] = new_items
        updated["plugins"] = plugins
    elif isinstance(raw, list):
        items = []
        for item in raw:
            if isinstance(item, Mapping):
                entry = dict(item)
                if str(entry.get("name") or entry.get("id") or "") == name:
                    entry["enabled"] = bool(enabled)
                items.append(entry)
            else:
                items.append(item)
        updated["plugins"] = items
    return updated


def skill_roots(workspace: Path | None, home: Path | None) -> list[tuple[Path, str]]:
    roots: list[tuple[Path, str]] = []
    seen: set[str] = set()

    def add(path: Path, source: str) -> None:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            return
        seen.add(key)
        roots.append((path, source))

    if workspace is not None:
        ws = Path(workspace)
        for relative in (
            Path(".delta_harness") / "skills",
            Path("skills"),
            Path(".opencode") / "skills",
            Path(".claude") / "skills",
            Path(".agents") / "skills",
        ):
            add(ws / relative, "project")
    if home is not None:
        home_path = Path(home)
        for relative in (Path("skills"), Path(".delta_harness") / "skills"):
            add(home_path / relative, "global")
        parent = home_path.parent
        for relative in (Path(".claude") / "skills", Path(".agents") / "skills"):
            add(parent / relative, "global")
    return roots


_FRONTMATTER_RE = re.compile(r"^---\s*$")


def _parse_skill_markdown(
    text: str, fallback_name: str
) -> tuple[str, str]:
    lines = str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    name = ""
    description = ""
    body_start = 0
    if lines and _FRONTMATTER_RE.match(lines[0].strip()):
        for index in range(1, len(lines)):
            if _FRONTMATTER_RE.match(lines[index].strip()):
                body_start = index + 1
                break
            line = lines[index]
            if ":" not in line:
                continue
            key, raw_value = line.split(":", 1)
            key = key.strip().lower()
            value = raw_value.strip().strip("'\"")
            if key == "name" and value:
                name = value
            elif key == "description" and value:
                description = value
    body_lines = lines[body_start:]
    if not name:
        for line in body_lines:
            stripped = line.strip()
            if stripped.startswith("#"):
                candidate = stripped.lstrip("#").strip()
                if candidate:
                    name = candidate
                    break
    if not description:
        for line in body_lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("---"):
                continue
            cleaned = re.sub(r"[*_`>\[\]]", "", stripped).strip()
            if cleaned:
                description = cleaned
                break
    name = (name or fallback_name).strip()[:80]
    description = " ".join(description.split())[:160]
    if not description:
        description = "No description."
    return name, description


def discover_skills(
    workspace: Path | None, *,
    home: Path | None = None,
    config: Any = None,
) -> list[dict[str, Any]]:
    """Scan project/global skill folders and return ``name``/``description``."""
    del config
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for root, source in skill_roots(workspace, home):
        try:
            if not root.is_dir():
                continue
            directories = sorted(
                [child for child in root.iterdir() if child.is_dir()],
                key=lambda path: path.name.casefold(),
            )
            files = sorted(
                [child for child in root.iterdir() if child.is_file() and child.suffix.lower() in {".md", ".markdown", ".txt"}],
                key=lambda path: path.name.casefold(),
            )
            for directory in directories:
                candidate = None
                for filename in ("SKILL.md", "skill.md", "README.md", "readme.md"):
                    path = directory / filename
                    if path.is_file():
                        candidate = path
                        break
                if candidate is None:
                    markdown = sorted(directory.glob("*.md"))
                    candidate = markdown[0] if markdown else None
                if candidate is None:
                    continue
                text = candidate.read_text(encoding="utf-8", errors="replace")
                name, description = _parse_skill_markdown(text, directory.name)
                key = name.casefold()
                if key in seen:
                    continue
                seen.add(key)
                rows.append(
                    {
                        "name": name,
                        "description": description,
                        "path": str(candidate),
                        "source": source,
                    }
                )
            for path in files:
                text = path.read_text(encoding="utf-8", errors="replace")
                name, description = _parse_skill_markdown(text, path.stem)
                key = name.casefold()
                if key in seen:
                    continue
                seen.add(key)
                rows.append(
                    {
                        "name": name,
                        "description": description,
                        "path": str(path),
                        "source": source,
                    }
                )
        except Exception:
            continue
    return rows
