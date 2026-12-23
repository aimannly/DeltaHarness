"""Minimal loader for ``harness.config.json``.

The config is loaded once per session and treated as immutable by callers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HARNESS_CONFIG_FILENAME = "harness.config.json"


def find_config(start: str | Path | None = None) -> Path | None:
    """Return the nearest ``harness.config.json`` walking up from ``start``."""
    current = Path(start).resolve() if start is not None else Path.cwd().resolve()
    if current.is_file():
        current = current.parent
    for directory in (current, *current.parents):
        candidate = directory / HARNESS_CONFIG_FILENAME
        if candidate.is_file():
            return candidate
    return None


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load harness config, searching upward when ``path`` is omitted."""
    config_path = Path(path) if path is not None else find_config()
    if config_path is None:
        raise FileNotFoundError(f"{HARNESS_CONFIG_FILENAME} not found")
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{config_path} must contain a JSON object")
    return data
