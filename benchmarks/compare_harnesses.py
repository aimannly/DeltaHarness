"""Harness adapters for the Task 11 comparison benchmark.

Contains the pinned harness metadata (DeltaHarness, ``@opencode/cli@2.6.4``
plain, and the same OpenCode plus ``@tarquinen/opencode-dcp@3.2.2``), isolated
workspace config generation, OpenCode 2.6.4 provisioning/version checks,
command builders and per-run usage/cost extraction.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
BENCH_DIR = Path(__file__).resolve().parent
for _path in (str(SRC), str(BENCH_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from delta_harness import __version__ as HARNESS_VERSION  # noqa: E402
from delta_harness.compiler.vault import LocalTokenVault  # noqa: E402
from delta_harness.procenv import clean_env  # noqa: E402
from delta_harness.router import API_KEY_ENV, normalize_usage  # noqa: E402
import bench_ab as _bench_ab  # noqa: E402

HARNESS_DELTA = "delta_harness"
HARNESS_OPENCODE_PLAIN = "opencode_plain"
HARNESS_OPENCODE_DCP = "opencode_dcp"
HARNESSES: tuple[str, ...] = (
    HARNESS_DELTA,
    HARNESS_OPENCODE_PLAIN,
    HARNESS_OPENCODE_DCP,
)

OPENCODE_VERSION = "2.6.4"
OPENCODE_CLI_PACKAGE = "@opencode/cli"
OPENCODE_CLI_SPEC = f"{OPENCODE_CLI_PACKAGE}@{OPENCODE_VERSION}"
DCP_PLUGIN_PACKAGE = "@tarquinen/opencode-dcp"
DCP_PLUGIN_VERSION = "3.2.2"
DCP_PLUGIN_SPEC = f"{DCP_PLUGIN_PACKAGE}@{DCP_PLUGIN_VERSION}"
PLUGIN_SPEC = DCP_PLUGIN_SPEC
REFERENCE_RATIOS: tuple[float, ...] = (0.1, 0.25)

# Fairness: every benchmark harness must be unable to run shell commands so
# the comparison measures context handling, not one harness's shell access.
BENCHMARK_DENIED_TOOLS: tuple[str, ...] = ("shell", "execute")

OPENCODE_9ROUTER_PROVIDER = "9router"
OPENCODE_9ROUTER_PREFIX = f"{OPENCODE_9ROUTER_PROVIDER}/"

HARNESS_INFO: dict[str, dict[str, Any]] = {
    HARNESS_DELTA: {
        "label": "DeltaHarness",
        "version": HARNESS_VERSION,
        "plugin": None,
        "opencode_version": None,
    },
    HARNESS_OPENCODE_PLAIN: {
        "label": "OpenCode 2.6.4 (plain)",
        "version": OPENCODE_VERSION,
        "plugin": None,
        "opencode_version": OPENCODE_VERSION,
        "cli_package": OPENCODE_CLI_SPEC,
    },
    HARNESS_OPENCODE_DCP: {
        "label": "OpenCode 2.6.4 + DCP 3.2.2",
        "version": OPENCODE_VERSION,
        "plugin": DCP_PLUGIN_SPEC,
        "opencode_version": OPENCODE_VERSION,
        "cli_package": OPENCODE_CLI_SPEC,
    },
}


def harness_metadata(harness: str) -> dict[str, Any]:
    if harness not in HARNESS_INFO:
        raise ValueError(f"unknown harness: {harness!r}")
    return dict(HARNESS_INFO[harness])


@dataclass(frozen=True)
class HarnessOutcome:
    executed: bool
    returncode: int | None
    timed_out: bool
    duration_ms: int
    stdout: str = ""
    stderr: str = ""
    error: str | None = None


@dataclass(frozen=True)
class OpencodeToolchain:
    binary: Path
    version: str
    plugin_spec: str = DCP_PLUGIN_SPEC
    plugin_version: str | None = None
    plugin_dir: Path | None = None


def _tail(text: str, limit: int = 1200) -> str:
    cleaned = str(text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return "..." + cleaned[-limit:]


def _platform_command(cmd: Sequence[str]) -> list[str]:
    items = [str(item) for item in cmd]
    if os.name == "nt" and items:
        executable = items[0]
        if executable.lower().endswith((".cmd", ".bat")):
            comspec = os.environ.get("COMSPEC") or "cmd.exe"
            return [comspec, "/c", *items]
    return items


def _run_process(
    cmd: Sequence[str],
    *,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        _platform_command(cmd),
        cwd=str(cwd) if cwd is not None else None,
        env=dict(env) if env is not None else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


# --- OpenCode config / commands / pinned provisioning -----------------------


def _is_link_like(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is None:
        return False
    try:
        return bool(isjunction(path))
    except OSError:
        return True


def _remove_path_safe(path: Path) -> None:
    if not os.path.lexists(path):
        return
    if _is_link_like(path):
        try:
            if path.is_symlink():
                path.unlink()
            else:
                os.rmdir(path)
        except OSError:
            pass
        return
    if path.is_dir():
        try:
            with os.scandir(path) as entries:
                for entry in list(entries):
                    _remove_path_safe(Path(entry.path))
        except OSError:
            return
        try:
            os.rmdir(path)
        except OSError:
            pass
        return
    try:
        path.unlink()
    except OSError:
        pass


def quarantine_opencode_workspace(
    workspace: str | Path, *, keep_dcp_config: bool = False
) -> list[str]:
    """Remove project-local OpenCode plugins/configs before a benchmark run."""
    root = Path(workspace)
    removed: list[str] = []
    for name in ("opencode.jsonc", "opencode.json", "opencode.json.bak"):
        candidate = root / name
        if os.path.lexists(candidate):
            _remove_path_safe(candidate)
            removed.append(name)
    opencode_dir = root / ".opencode"
    if os.path.lexists(opencode_dir):
        if _is_link_like(opencode_dir):
            _remove_path_safe(opencode_dir)
            removed.append(".opencode")
        elif opencode_dir.is_dir():
            for entry in list(os.scandir(opencode_dir)):
                entry_path = Path(entry.path)
                if keep_dcp_config and entry.name == "dcp.jsonc" and not _is_link_like(entry_path):
                    continue
                _remove_path_safe(entry_path)
                removed.append(f".opencode/{entry.name}")
            if not keep_dcp_config:
                try:
                    os.rmdir(opencode_dir)
                    removed.append(".opencode")
                except OSError:
                    pass
    return removed


def build_opencode_config(
    config: Mapping[str, Any],
    model_id: str,
    harness: str,
    *,
    plugin_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Return an isolated OpenCode V2 config with no embedded credentials."""
    if harness not in (HARNESS_OPENCODE_PLAIN, HARNESS_OPENCODE_DCP):
        raise ValueError(f"not an OpenCode harness: {harness!r}")
    models_cfg = config.get("models", {}) or {}
    role_cfg: Mapping[str, Any] = {}
    for role in ("executor", "planner"):
        candidate = models_cfg.get(role)
        if isinstance(candidate, Mapping) and candidate.get("id") == model_id:
            role_cfg = candidate
            break
    if not role_cfg and isinstance(models_cfg.get("executor"), Mapping):
        role_cfg = models_cfg["executor"]
    context_limit = int(role_cfg.get("context_limit", 120_000))
    output_limit = int(role_cfg.get("output_limit", 16_000))
    gateway_cfg = config.get("gateway", {}) or {}
    base_url = str(gateway_cfg.get("base_url", "http://localhost:20128/v1")).rstrip("/")
    result: dict[str, Any] = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"{OPENCODE_9ROUTER_PREFIX}{model_id}",
        "permissions": [
            {"action": "shell", "resource": "*", "effect": "deny"},
            {"action": "execute", "resource": "*", "effect": "deny"},
        ],
        "providers": {
            OPENCODE_9ROUTER_PROVIDER: {
                "name": "9Router",
                "package": "aisdk:@ai-sdk/openai-compatible",
                "settings": {
                    "baseURL": base_url,
                    "apiKey": "{env:" + API_KEY_ENV + "}",
                },
                "discovery": {"format": "openai"},
                "models": {
                    model_id: {
                        "limit": {"context": context_limit, "output": output_limit}
                    }
                },
            }
        },
    }
    if harness == HARNESS_OPENCODE_DCP:
        # Prefer the already-provisioned local package directory so OpenCode
        # does not re-resolve/re-install the plugin from the network at run
        # time.  Keeping the pinned spec as the fallback lets configs be
        # inspected without a provisioned toolchain.
        entry = (
            str(Path(plugin_dir).resolve())
            if plugin_dir is not None
            else DCP_PLUGIN_SPEC
        )
        result["plugins"] = [entry]
    return result


def build_dcp_config() -> dict[str, Any]:
    """Return the per-workspace DCP config used for evidence logging.

    ``debug=true`` makes DCP emit its initialization and pruning markers to
    ``$XDG_CONFIG_HOME/opencode/logs/dcp/daily/*.log``.  ``autoUpdate=false``
    prevents a benchmark run from touching network/update state.
    """
    return {
        "enabled": True,
        "debug": True,
        "autoUpdate": False,
    }


def write_dcp_config(workspace: str | Path) -> Path:
    directory = Path(workspace) / ".opencode"
    if os.path.lexists(directory) and _is_link_like(directory):
        _remove_path_safe(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "dcp.jsonc"
    if os.path.lexists(path):
        _remove_path_safe(path)
    path.write_text(
        json.dumps(build_dcp_config(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def write_opencode_config(
    workspace: str | Path,
    config: Mapping[str, Any],
    model_id: str,
    harness: str,
    *,
    plugin_dir: str | Path | None = None,
) -> Path:
    root = Path(workspace)
    is_dcp = harness == HARNESS_OPENCODE_DCP
    quarantine_opencode_workspace(root, keep_dcp_config=is_dcp)
    path = root / "opencode.json"
    if os.path.lexists(path):
        _remove_path_safe(path)
    payload = build_opencode_config(
        config, model_id, harness, plugin_dir=plugin_dir
    )
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if is_dcp:
        write_dcp_config(root)
    return path


def build_delta_config(
    config: Mapping[str, Any], workspace: str | Path
) -> tuple[dict[str, Any], Path, Path]:
    """Write a workspace-local DeltaHarness config with isolated DB paths."""
    root = Path(workspace)
    copied = copy.deepcopy(dict(config))
    runtime_cfg = copied.setdefault("runtime", {})
    if not isinstance(runtime_cfg, dict):
        runtime_cfg = {}
        copied["runtime"] = runtime_cfg
    usage_db = root / ".delta_harness" / "global_usage.db"
    runtime_cfg["global_usage_db"] = str(usage_db)
    runtime_cfg["denied_tools"] = list(BENCHMARK_DENIED_TOOLS)
    ledger_cfg = copied.setdefault("ledger", {})
    if not isinstance(ledger_cfg, dict):
        ledger_cfg = {}
        copied["ledger"] = ledger_cfg
    ledger_cfg["db_path"] = ".delta_harness/ledger.db"
    config_path = root / "harness.config.json"
    config_path.write_text(
        json.dumps(copied, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return copied, config_path, usage_db


def build_delta_command(
    config_path: str | Path, prompt: str, model_id: str
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "delta_harness.cli",
        "--config",
        str(config_path),
        "--non-interactive",
        "--prompt",
        prompt,
        "--model",
        model_id,
    ]


def build_delta_scenario_d_command(
    config_path: str | Path,
    workspace: str | Path,
    model_id: str,
) -> list[str]:
    """Command for Scenario D: two sessions with /handoff via worker_free."""
    return [
        sys.executable,
        str(BENCH_DIR / "scenario_d_driver.py"),
        "--config",
        str(config_path),
        "--workspace",
        str(workspace),
        "--model",
        model_id,
    ]


def build_opencode_command(
    binary: str | Path, prompt: str, model_id: str
) -> list[str]:
    return [
        str(binary),
        "run",
        "--standalone",
        "--format",
        "json",
        "--auto",
        "--model",
        f"{OPENCODE_9ROUTER_PREFIX}{model_id}",
        prompt,
    ]


def _live_process_env() -> dict[str, str]:
    """Clean environment carrying only the required 9Router API key."""
    env = clean_env()
    key = os.environ.get(API_KEY_ENV)
    if key:
        # clean_env strips credential names; the harness under test itself still
        # receives the configured gateway key from this process environment.
        env[API_KEY_ENV] = key
    return env


def opencode_run_home(workspace: str | Path) -> Path:
    """Return the per-run isolated home for OpenCode XDG state/cache/logs.

    The path is a sibling of the run workspace (which is itself unique per
    scenario/harness/run) so the agent never sees benchmark cache files inside
    the repository while every harness invocation still gets a fresh
    ``XDG_CONFIG_HOME``, ``XDG_DATA_HOME``, ``XDG_CACHE_HOME`` and
    ``XDG_STATE_HOME``.
    """
    ws = Path(workspace).resolve()
    return ws.parent / f".{ws.name}-opencode-home"


def _opencode_command_env(
    workspace: str | Path,
    config_path: str | Path,
    tools_dir: str | Path | None = None,
) -> dict[str, str]:
    env = _live_process_env()
    env["OPENCODE_CONFIG"] = str(Path(config_path).resolve())
    home = opencode_run_home(workspace)
    config_dir = home / "config" / "opencode"
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)
    env["APPDATA"] = str(home / "appdata")
    env["LOCALAPPDATA"] = str(home / "localappdata")
    for key, subdir in (
        ("XDG_CONFIG_HOME", "config"),
        ("XDG_DATA_HOME", "data"),
        ("XDG_CACHE_HOME", "cache"),
        ("XDG_STATE_HOME", "state"),
    ):
        target = home / subdir
        target.mkdir(parents=True, exist_ok=True)
        env[key] = str(target)
    config_dir.mkdir(parents=True, exist_ok=True)
    env["OPENCODE_CONFIG_DIR"] = str(config_dir)
    if tools_dir is not None:
        node_modules = Path(tools_dir).resolve() / "node_modules"
        if node_modules.is_dir():
            existing = env.get("NODE_PATH", "")
            env["NODE_PATH"] = (
                str(node_modules) + (os.pathsep + existing if existing else "")
            )
    return env


_DCP_LOADED_MARKERS: tuple[str, ...] = (
    "DCP initialized",
    "DCP V2 initialized",
)
_DCP_PRUNE_MARK_RE = re.compile(
    r"Marked\s+(\d+)\s+(?:duplicate|error)\s+tool\s+calls?\s+for\s+pruning"
)
_DCP_SWEEP_TOOLS_RE = re.compile(r"\btoolsSwept=(\d+)\b")
_DCP_SWEEP_TOKENS_RE = re.compile(r"\btokensSaved=(\d+)\b")


def dcp_log_paths(workspace: str | Path) -> list[Path]:
    log_root = (
        opencode_run_home(workspace)
        / "config"
        / "opencode"
        / "logs"
        / "dcp"
    )
    if not log_root.is_dir():
        return []
    return sorted(path for path in log_root.rglob("*.log") if path.is_file())


def dcp_state_paths(workspace: str | Path) -> list[Path]:
    state_root = (
        opencode_run_home(workspace)
        / "data"
        / "opencode"
        / "storage"
        / "plugin"
        / "dcp"
    )
    if not state_root.is_dir():
        return []
    return sorted(path for path in state_root.glob("*.json") if path.is_file())


def read_dcp_evidence(workspace: str | Path) -> dict[str, Any]:
    """Read DCP load/pruning evidence for one isolated benchmark run.

    Loading is only accepted when a DCP debug log contains an initialization
    marker emitted by the pinned plugin (``DCP initialized`` or
    ``DCP V2 initialized``).  Pruning is reported when DCP logs show a pruning
    strategy/compressed summary/sweep or when the persisted DCP session state
    records pruned tokens, pruned tools or compression blocks.
    """
    log_files = dcp_log_paths(workspace)
    log_text_parts: list[str] = []
    for path in log_files:
        try:
            log_text_parts.append(path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    log_text = "\n".join(log_text_parts)
    loaded = any(marker in log_text for marker in _DCP_LOADED_MARKERS)

    prune_sources: list[str] = []
    prune_tokens_est = 0
    for match in _DCP_PRUNE_MARK_RE.finditer(log_text):
        try:
            count = int(match.group(1))
        except (TypeError, ValueError):
            continue
        if count > 0:
            prune_sources.append("log:tool-prune-strategy")
            break
    if "Injected compress summary" in log_text:
        prune_sources.append("log:compress-summary")
    if "Sweep command completed" in log_text:
        sweep_tools = sum(
            int(match.group(1)) for match in _DCP_SWEEP_TOOLS_RE.finditer(log_text)
        )
        sweep_tokens = sum(
            int(match.group(1)) for match in _DCP_SWEEP_TOKENS_RE.finditer(log_text)
        )
        if sweep_tools > 0 or sweep_tokens > 0:
            prune_sources.append("log:sweep")

    for path in dcp_state_paths(workspace):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, Mapping):
            continue
        stats = payload.get("stats")
        if isinstance(stats, Mapping):
            tokens = _non_negative_int(stats.get("totalPruneTokens"))
            prune_tokens_est += tokens
        prune = payload.get("prune")
        if isinstance(prune, Mapping):
            tools = prune.get("tools")
            if isinstance(tools, Mapping) and tools:
                prune_sources.append("state:prune.tools")
            messages = prune.get("messages")
            if isinstance(messages, Mapping):
                by_message = messages.get("byMessageId")
                blocks = messages.get("blocksById")
                active_blocks = messages.get("activeBlockIds")
                if (
                    (isinstance(by_message, Mapping) and by_message)
                    or (isinstance(blocks, Mapping) and blocks)
                    or (isinstance(active_blocks, (list, tuple)) and active_blocks)
                ):
                    prune_sources.append("state:message-blocks")
        if prune_tokens_est > 0:
            prune_sources.append("state:totalPruneTokens")

    deduped_sources: list[str] = []
    for source in prune_sources:
        if source not in deduped_sources:
            deduped_sources.append(source)
    pruned = bool(deduped_sources)
    return {
        "loaded": bool(loaded),
        "pruned": bool(pruned),
        "prune_tokens_est": int(prune_tokens_est),
        "log_files": [str(path) for path in log_files],
        "state_files": [str(path) for path in dcp_state_paths(workspace)],
        "prune_sources": deduped_sources,
    }


_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def parse_opencode_version(output: str) -> str:
    match = _VERSION_RE.search(str(output or ""))
    if match is None:
        raise ValueError(f"cannot parse OpenCode version from: {output!r}")
    return f"{match.group(1)}.{match.group(2)}.{match.group(3)}"


def verify_opencode_version(
    binary: str | Path, *, expected: str = OPENCODE_VERSION
) -> str:
    path = Path(binary)
    if not path.exists():
        raise RuntimeError(f"OpenCode binary not found: {path}")
    try:
        proc = _run_process(
            [str(path), "--version"], env=clean_env(), timeout=30
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"cannot run OpenCode binary {path}: {exc}") from exc
    combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    if proc.returncode != 0:
        raise RuntimeError(
            f"OpenCode version check failed (exit {proc.returncode}): {_tail(combined)}"
        )
    try:
        version = parse_opencode_version(combined)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    if version != expected:
        raise RuntimeError(
            f"OpenCode {version} does not match pinned version {expected}; "
            f"refusing to run the benchmark with the wrong OpenCode version"
        )
    return version


def _opencode_binary_candidates(root: Path) -> list[Path]:
    names = (
        ("opencode.exe", "opencode.cmd", "opencode")
        if os.name == "nt"
        else ("opencode", "opencode.cmd", "opencode.exe")
    )
    candidates = [
        root / "node_modules" / "@opencode" / "cli" / "bin" / "opencode.exe",
        root / "node_modules" / "@opencode" / "cli" / "bin" / "opencode",
    ]
    candidates.extend(root / "node_modules" / ".bin" / name for name in names)
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).lower()
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def _read_package_version(package_json: Path) -> str | None:
    if not package_json.is_file():
        return None
    try:
        payload = json.loads(package_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(payload, Mapping) and payload.get("version"):
        return str(payload["version"])
    return None


def resolve_opencode_toolchain(
    tools_dir: str | Path,
    *,
    opencode_bin: str | Path | None = None,
    npm_bin: str | Path | None = None,
) -> OpencodeToolchain:
    """Return a verified OpenCode 2.6.4 binary and DCP 3.2.2 package.

    The globally installed ``opencode`` is deliberately ignored: the task pins
    ``@opencode/cli@2.6.4`` and fails loudly when given a different version.
    """
    root = Path(tools_dir).resolve()
    cwd_resolved = Path.cwd().resolve()
    if root == ROOT or ROOT in root.parents or root == cwd_resolved or cwd_resolved in root.parents:
        raise RuntimeError(
            "tools_dir must be a clean directory outside the repository/workspace"
        )
    root.mkdir(parents=True, exist_ok=True)
    plugin_dir = root / "node_modules" / "@tarquinen" / "opencode-dcp"
    plugin_version = _read_package_version(plugin_dir / "package.json")

    if opencode_bin is not None:
        binary = Path(opencode_bin)
        version = verify_opencode_version(binary)
        return OpencodeToolchain(
            binary=binary,
            version=version,
            plugin_spec=DCP_PLUGIN_SPEC,
            plugin_version=plugin_version,
            plugin_dir=plugin_dir if plugin_dir.is_dir() else None,
        )

    if plugin_version == DCP_PLUGIN_VERSION:
        for candidate in _opencode_binary_candidates(root):
            if not candidate.exists():
                continue
            try:
                version = verify_opencode_version(candidate)
            except RuntimeError:
                continue
            if version == OPENCODE_VERSION:
                return OpencodeToolchain(
                    binary=candidate,
                    version=version,
                    plugin_spec=DCP_PLUGIN_SPEC,
                    plugin_version=plugin_version,
                    plugin_dir=plugin_dir,
                )

    npm = str(npm_bin) if npm_bin is not None else shutil.which("npm")
    if not npm:
        raise RuntimeError(
            f"npm is required to provision {OPENCODE_CLI_SPEC} and {DCP_PLUGIN_SPEC}"
        )
    package_json = root / "package.json"
    if os.path.lexists(package_json):
        _remove_path_safe(package_json)
    package_json.write_text(
        json.dumps(
            {"name": "delta-harness-bench-tools", "private": True}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    for name in (".npmrc", "package-lock.json"):
        candidate = root / name
        if os.path.lexists(candidate):
            _remove_path_safe(candidate)
    try:
        npm_env = clean_env(
            {
                "NPM_CONFIG_IGNORE_SCRIPTS": "true",
                "NPM_CONFIG_AUDIT": "false",
                "NPM_CONFIG_FUND": "false",
            }
        )
        proc = _run_process(
            [
                npm,
                "install",
                "--prefix",
                str(root),
                "--no-save",
                "--no-package-lock",
                "--ignore-scripts",
                "--no-audit",
                "--no-fund",
                OPENCODE_CLI_SPEC,
                DCP_PLUGIN_SPEC,
            ],
            cwd=root,
            env=npm_env,
            timeout=900,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"failed to provision pinned OpenCode: {exc}") from exc
    if proc.returncode != 0:
        raise RuntimeError(
            "failed to provision pinned OpenCode/DCP plugin: "
            + _tail(f"{proc.stdout}\n{proc.stderr}", 700)
        )
    installed: Path | None = None
    for candidate in _opencode_binary_candidates(root):
        if not candidate.exists():
            continue
        try:
            version = verify_opencode_version(candidate)
        except RuntimeError:
            continue
        if version == OPENCODE_VERSION:
            installed = candidate
            break
    if installed is None:
        raise RuntimeError(
            f"installed toolchain has no OpenCode {OPENCODE_VERSION} binary"
        )
    plugin_version = _read_package_version(plugin_dir / "package.json")
    if plugin_version != DCP_PLUGIN_VERSION:
        raise RuntimeError(
            f"pinned DCP plugin {DCP_PLUGIN_SPEC} not installed "
            f"(found {plugin_version!r})"
        )
    return OpencodeToolchain(
        binary=installed,
        version=OPENCODE_VERSION,
        plugin_spec=DCP_PLUGIN_SPEC,
        plugin_version=plugin_version,
        plugin_dir=plugin_dir,
    )


def run_harness(
    harness: str,
    workspace: str | Path,
    prompt: str,
    *,
    config: Mapping[str, Any],
    model_id: str,
    timeout_sec: float = 600.0,
    opencode_toolchain: OpencodeToolchain | None = None,
    tools_dir: str | Path | None = None,
    scenario: str | None = None,
    followup_prompt: str | None = None,
) -> HarnessOutcome:
    root = Path(workspace).resolve()
    started = time.perf_counter()
    try:
        if harness == HARNESS_DELTA:
            _, config_path, _ = build_delta_config(config, root)
            if str(scenario or "").upper() == "D":
                command = build_delta_scenario_d_command(
                    config_path, root, model_id
                )
            else:
                command = build_delta_command(config_path, prompt, model_id)
            env = _live_process_env()
            if str(scenario or "").upper() == "D":
                env["DELTA_BENCH_PROMPT1"] = prompt
                env["DELTA_BENCH_PROMPT2"] = str(followup_prompt or prompt)
            src = str(SRC)
            existing_pythonpath = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = (
                src + (os.pathsep + existing_pythonpath if existing_pythonpath else "")
            )
            env["PYTHONUTF8"] = "1"
        elif harness in (HARNESS_OPENCODE_PLAIN, HARNESS_OPENCODE_DCP):
            if opencode_toolchain is None:
                raise RuntimeError("OpenCode toolchain was not prepared")
            plugin_dir = getattr(opencode_toolchain, "plugin_dir", None)
            if harness == HARNESS_OPENCODE_DCP and (
                plugin_dir is None or not Path(plugin_dir).is_dir()
            ):
                raise RuntimeError(
                    f"DCP plugin {DCP_PLUGIN_SPEC} directory not available: "
                    f"{plugin_dir!r}"
                )
            config_path = write_opencode_config(
                root, config, model_id, harness, plugin_dir=plugin_dir
            )
            if str(scenario or "").upper() == "D":
                combined = (
                    f"{prompt}\n\nAfter finishing this phase, summarize the "
                    "progress and continue in a fresh session from that summary.\n\n"
                    f"{str(followup_prompt or prompt)}"
                )
                command = build_opencode_command(
                    opencode_toolchain.binary, combined, model_id
                )
            else:
                command = build_opencode_command(
                    opencode_toolchain.binary, prompt, model_id
                )
            env = _opencode_command_env(root, config_path, tools_dir)
        else:
            raise ValueError(f"unknown harness: {harness!r}")
        proc = _run_process(command, cwd=root, env=env, timeout=timeout_sec)
        duration = int((time.perf_counter() - started) * 1000)
        return HarnessOutcome(
            executed=True,
            returncode=int(proc.returncode),
            timed_out=False,
            duration_ms=duration,
            stdout=str(proc.stdout or ""),
            stderr=str(proc.stderr or ""),
        )
    except subprocess.TimeoutExpired as exc:
        duration = int((time.perf_counter() - started) * 1000)
        stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return HarnessOutcome(
            executed=True,
            returncode=None,
            timed_out=True,
            duration_ms=duration,
            stdout=str(stdout),
            stderr=str(stderr),
            error=f"timed out after {timeout_sec}s",
        )
    except Exception as exc:
        duration = int((time.perf_counter() - started) * 1000)
        return HarnessOutcome(
            executed=False,
            returncode=None,
            timed_out=False,
            duration_ms=duration,
            error=f"{type(exc).__name__}: {exc}",
        )


# --- Usage / cost extraction ------------------------------------------------


_EMPTY_USAGE: dict[str, Any] = {
    "usage_status": "unknown",
    "input_tokens": None,
    "cached_tokens": None,
    "output_tokens": None,
    "tier0_saved_tokens_est": None,
    "esgl_saved_tokens_est": None,
    "rehydration_count": None,
    "effective_cost_verified": None,
    "effective_cost_ref_0.1": None,
    "effective_cost_ref_0.25": None,
    "cost_estimate_idr": None,
}


def _empty_usage(status: str = "unknown") -> dict[str, Any]:
    result = dict(_EMPTY_USAGE)
    result["usage_status"] = status
    return result


def _cost_fields(
    config: Mapping[str, Any],
    model_id: str,
    input_tokens: int | None,
    cached_tokens: int | None,
    output_tokens: int | None,
) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "effective_cost_verified": None,
        "effective_cost_ref_0.1": None,
        "effective_cost_ref_0.25": None,
        "cost_estimate_idr": None,
    }
    if input_tokens is None or cached_tokens is None or output_tokens is None:
        return fields
    try:
        pricing = _bench_ab.pricing_from_config(dict(config), model_id)
    except KeyError:
        return fields
    t_miss = max(0, int(input_tokens) - int(cached_tokens))
    t_hit = max(0, int(cached_tokens))
    fields["cost_estimate_idr"] = (
        t_miss * pricing.p_miss
        + t_hit * pricing.p_hit
        + int(output_tokens) * pricing.p_out
    ) / 1_000_000.0
    ratios: list[tuple[str, float]] = [
        ("ref_0.1", REFERENCE_RATIOS[0]),
        ("ref_0.25", REFERENCE_RATIOS[1]),
    ]
    try:
        verified_ratio = _bench_ab.verified_ratio(model_id)
    except KeyError:
        # Models without a PRD-pinned verified ratio (e.g. free provider
        # models configured by the user) can still report an effective cost
        # ratio derived from their configured hit/miss prices.
        verified_ratio = (
            pricing.p_hit / pricing.p_miss if pricing.p_miss > 0 else None
        )
    if verified_ratio is not None:
        ratios.insert(0, ("verified", verified_ratio))
    for key, ratio in ratios:
        result = _bench_ab.effective_cost(
            pricing.p_miss,
            pricing.p_hit,
            pricing.p_write,
            ratio=ratio,
            t_miss=t_miss,
            t_hit=t_hit,
            t_write=0.0,
        )
        fields[f"effective_cost_{key}"] = result.effective
    return fields


def compute_cost_fields(
    config: Mapping[str, Any],
    model_id: str,
    input_tokens: int | None,
    cached_tokens: int | None,
    output_tokens: int | None,
) -> dict[str, Any]:
    """Public wrapper for effective-cost fields (IDR + effective input E)."""
    return _cost_fields(config, model_id, input_tokens, cached_tokens, output_tokens)


def _pricing_identity(model_id: str) -> str:
    return str(model_id)


def read_delta_usage(
    usage_db_path: str | Path, config: Mapping[str, Any], model_id: str
) -> dict[str, Any]:
    path = Path(usage_db_path)
    if not path.is_file():
        return _empty_usage()
    try:
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT input_tokens, cached_tokens, output_tokens, "
                "tier0_saved_tokens_est, esgl_saved_tokens_est, "
                "rehydration_count, usage_status FROM llm_usage_events "
                "WHERE source = 'delta_harness'"
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return _empty_usage()
    if not rows:
        return _empty_usage()
    token_rows = [
        row
        for row in rows
        if row["input_tokens"] is not None
        and row["output_tokens"] is not None
        and row["usage_status"] in ("exact", "estimated")
    ]
    if not token_rows:
        return _empty_usage("failed")
    input_tokens = sum(int(row["input_tokens"] or 0) for row in token_rows)
    cached_tokens = sum(int(row["cached_tokens"] or 0) for row in token_rows)
    output_tokens = sum(int(row["output_tokens"] or 0) for row in token_rows)
    status = (
        "exact"
        if all(row["usage_status"] == "exact" for row in token_rows)
        else "estimated"
    )
    result = _empty_usage(status)
    result.update(
        {
            "input_tokens": input_tokens,
            "cached_tokens": cached_tokens,
            "output_tokens": output_tokens,
            "tier0_saved_tokens_est": sum(
                int(row["tier0_saved_tokens_est"] or 0) for row in rows
            ),
            "esgl_saved_tokens_est": sum(
                int(row["esgl_saved_tokens_est"] or 0) for row in rows
            ),
            "rehydration_count": sum(
                int(row["rehydration_count"] or 0) for row in rows
            ),
        }
    )
    result.update(
        _cost_fields(config, model_id, input_tokens, cached_tokens, output_tokens)
    )
    return result


def _find_usage_mapping(payload: Any) -> Mapping[str, Any] | None:
    candidates: list[Mapping[str, Any]] = []
    stack = [payload]
    while stack:
        current = stack.pop()
        if isinstance(current, Mapping):
            if any(
                key in current
                for key in (
                    "prompt_tokens",
                    "raw_input_tokens",
                    "input_tokens",
                    "completion_tokens",
                )
            ) and any(
                key in current for key in ("prompt_tokens", "completion_tokens", "output_tokens")
            ):
                candidates.append(current)
            for value in current.values():
                if isinstance(value, (Mapping, list)):
                    stack.append(value)
        elif isinstance(current, list):
            stack.extend(item for item in current if isinstance(item, (Mapping, list)))
    return candidates[-1] if candidates else None


def _non_negative_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def _step_finish_tokens(payload: Any) -> Mapping[str, Any] | None:
    """Return the token mapping of an OpenCode `step_finish` JSON event."""
    if not isinstance(payload, Mapping):
        return None
    event_type = str(payload.get("type") or "").lower().replace("-", "_")
    part = payload.get("part")
    part_mapping = part if isinstance(part, Mapping) else {}
    part_type = str(part_mapping.get("type") or "").lower().replace("-", "_")
    if event_type != "step_finish" and part_type != "step_finish":
        return None
    tokens = part_mapping.get("tokens")
    if not isinstance(tokens, Mapping):
        tokens = payload.get("tokens")
    if not isinstance(tokens, Mapping):
        return None
    return tokens


def parse_opencode_usage(
    output: str, config: Mapping[str, Any], model_id: str
) -> dict[str, Any]:
    """Extract token usage from ``opencode run --format json`` (JSONL).

    OpenCode V2 emits `step_finish` events whose `part.tokens` contain
    `input` (uncached input), `output`, `reasoning` and `cache.read` /
    `cache.write`.  Multiple steps are summed; a fallback accepts
    OpenAI-style `prompt_tokens`/`completion_tokens` payloads.
    """
    step_input = 0
    step_output = 0
    step_cache_read = 0
    step_cache_write = 0
    step_seen = False
    fallback: Mapping[str, Any] | None = None
    runtime_cfg = config.get("runtime", {}) or {}
    buffer_tokens = max(
        0, int(runtime_cfg.get("gateway_prompt_buffer_tokens", 2000))
    )
    for line in str(output or "").splitlines():
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            payload = json.loads(stripped)
        except ValueError:
            continue
        tokens = _step_finish_tokens(payload)
        if tokens is not None and ("input" in tokens or "output" in tokens):
            step_seen = True
            cache = tokens.get("cache")
            cache_mapping = cache if isinstance(cache, Mapping) else {}
            raw_step_input = _non_negative_int(tokens.get("input"))
            raw_step_cache_read = _non_negative_int(
                cache_mapping.get("read", tokens.get("cache_read"))
            )
            raw_step_cache_write = _non_negative_int(
                cache_mapping.get("write", tokens.get("cache_write"))
            )
            # Subtract the gateway prompt buffer from every step_finish event
            # before summing. A naive total-minus-buffer would under-subtract
            # for multi-step runs (N steps carry N buffer overheads).
            step_input += max(
                0, raw_step_input + raw_step_cache_read + raw_step_cache_write - buffer_tokens
            )
            step_output += _non_negative_int(tokens.get("output"))
            step_cache_read += raw_step_cache_read
            step_cache_write += raw_step_cache_write
            continue
        candidate = _find_usage_mapping(payload)
        if candidate is not None:
            fallback = candidate

    if step_seen and (step_input or step_output or step_cache_read or step_cache_write):
        total_input = step_input
        cached = step_cache_read
        result = _empty_usage("exact")
        result.update(
            {
                "input_tokens": total_input,
                "cached_tokens": cached,
                "output_tokens": step_output,
                "tier0_saved_tokens_est": 0,
                "esgl_saved_tokens_est": 0,
                "rehydration_count": 0,
            }
        )
        result.update(_cost_fields(config, model_id, total_input, cached, step_output))
        return result

    if fallback is None:
        return _empty_usage()
    gateway_cfg = config.get("gateway", {}) or {}
    metrics = normalize_usage(
        fallback,
        buffer_tokens=int(runtime_cfg.get("gateway_prompt_buffer_tokens", 2000)),
        gateway_version=str(gateway_cfg.get("version", "0.6.3")),
    )
    if (
        metrics.usage_status != "exact"
        or metrics.input_tokens is None
        or metrics.output_tokens is None
    ):
        return _empty_usage(metrics.usage_status or "unknown")
    cached = int(metrics.cached_tokens or 0)
    result = _empty_usage("exact")
    result.update(
        {
            "input_tokens": int(metrics.input_tokens),
            "cached_tokens": cached,
            "output_tokens": int(metrics.output_tokens),
            "tier0_saved_tokens_est": 0,
            "esgl_saved_tokens_est": 0,
            "rehydration_count": 0,
        }
    )
    result.update(
        _cost_fields(
            config,
            model_id,
            int(metrics.input_tokens),
            cached,
            int(metrics.output_tokens),
        )
    )
    return result


def scrub_text(text: str, vault: LocalTokenVault | None = None) -> str:
    """Scrub optional secrets from stored error tails (never values in code)."""
    cleaner = vault or LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )
    return cleaner.scrub(str(text or "")).text
