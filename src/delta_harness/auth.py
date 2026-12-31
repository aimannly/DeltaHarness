"""User-only API key store (~/.delta_harness/auth.json) and host approvals.

Auth entries are bound to the provider base URL used at ``/connect`` so a
later config change cannot silently redirect a stored credential to another
host.  Host approvals for non-official/non-local hosts using ``{env:}`` /
``{auth:}`` keys are stored in a single user-global file
(``~/.delta_harness/trusted_hosts.json``) bound to project + provider +
scheme + host + port.  A workspace-local ``.delta_harness/trusted_hosts.json``
is never read or trusted.
"""

from __future__ import annotations

import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Any
from collections.abc import Mapping
from urllib.parse import urlparse

from delta_harness.config import ConfigError, auth_store_path, harness_home
from delta_harness.procenv import is_sensitive_env_name

__all__ = [
    "AuthStoreError",
    "approval_file_path",
    "host_is_approved",
    "load_auth_store",
    "normalize_base_url",
    "resolve_auth_entry",
    "resolve_api_key_ref",
    "register_config_secrets",
    "save_auth_credential",
    "approve_host",
]


class AuthStoreError(RuntimeError):
    """Raised when auth.json is invalid or an auth reference cannot resolve."""


def normalize_base_url(value: str) -> str:
    parsed = urlparse(str(value or "").strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    netloc = host
    if port and not default_port:
        netloc = f"{host}:{port}"
    path = parsed.path.rstrip("/")
    return f"{scheme}://{netloc}{path}"


def _restrict_file_permissions(path: Path) -> None:
    """Best-effort user-only permissions on POSIX and Windows."""
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    if os.name == "nt":
        try:
            import subprocess

            user = os.environ.get("USERNAME") or ""
            if not user:
                return
            subprocess.run(
                [
                    "icacls",
                    str(path),
                    "/inheritance:r",
                    "/grant:r",
                    f"{user}:(R,W)",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
        except Exception:
            pass


def _atomic_write_json(path: Path, payload: dict[str, Any], *, private: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if private:
            os.chmod(path.parent, 0o700)
    except OSError:
        pass
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temp_path = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        if private:
            _restrict_file_permissions(temp_path)
        os.replace(temp_path, path)
        if private:
            _restrict_file_permissions(path)
    finally:
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass


def load_auth_store() -> dict[str, Any]:
    path = auth_store_path()
    if not path.is_file():
        return {"version": 1, "auth": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AuthStoreError(f"auth store tidak bisa dibaca: {path}") from exc
    if not isinstance(data, dict):
        raise AuthStoreError(f"auth store tidak valid: {path}")
    entries = data.get("auth")
    if entries is None:
        data["auth"] = {}
    elif not isinstance(entries, dict):
        raise AuthStoreError(f"auth store tidak valid: {path}")
    return data


def save_auth_credential(name: str, api_key: str, base_url: str) -> Path:
    clean_name = str(name or "").strip()
    secret = str(api_key or "").strip()
    if not clean_name:
        raise AuthStoreError("nama auth wajib diisi")
    if not secret:
        raise AuthStoreError("API key tidak boleh kosong")
    if any(ch.isspace() for ch in secret):
        raise AuthStoreError("API key tidak boleh mengandung spasi")
    parsable = urlparse(str(base_url or "").strip())
    if parsable.scheme not in {"http", "https"} or not parsable.netloc:
        raise AuthStoreError("base_url auth tidak valid")
    store = load_auth_store()
    entries = store.setdefault("auth", {})
    entries[clean_name] = {
        "key": secret,
        "base_url": normalize_base_url(str(base_url)),
        "provider": clean_name,
    }
    store["version"] = 1
    path = auth_store_path()
    _atomic_write_json(path, store, private=True)
    return path


def resolve_auth_entry(name: str, expected_base_url: str) -> str:
    clean_name = str(name or "").strip()
    store = load_auth_store()
    entry = (store.get("auth") or {}).get(clean_name)
    if not isinstance(entry, dict) or not entry.get("key"):
        raise AuthStoreError(
            f"auth {clean_name!r} tidak ditemukan di ~/.delta_harness/auth.json; "
            "jalankan /connect"
        )
    bound = normalize_base_url(str(entry.get("base_url") or ""))
    expected = normalize_base_url(expected_base_url)
    if not bound or bound != expected:
        raise AuthStoreError(
            f"auth {clean_name!r} terikat ke base_url lain ({bound or 'kosong'}); "
            f"tidak boleh dipakai untuk {expected}"
        )
    return str(entry["key"])


def resolve_api_key_ref(
    api_key_ref: Any,
    *,
    base_url: str,
    provider_label: str = "provider",
    env: dict[str, str] | None = None,
) -> str | None:
    """Resolve literal / ``{env:NAME}`` / ``{auth:name}`` key references."""
    if api_key_ref is None:
        return None
    text = str(api_key_ref).strip()
    if not text:
        return None
    environ = env if env is not None else os.environ
    if text.startswith("{env:") and text.endswith("}"):
        name = text[5:-1].strip()
        value = environ.get(name)
        if value is None or not value.strip():
            return None
        return value.strip()
    if text.startswith("{auth:") and text.endswith("}"):
        name = text[6:-1].strip()
        return resolve_auth_entry(name, base_url)
    return text


def api_key_ref_kind(api_key_ref: Any) -> str:
    text = "" if api_key_ref is None else str(api_key_ref).strip()
    if text.startswith("{env:") and text.endswith("}"):
        return "env"
    if text.startswith("{auth:") and text.endswith("}"):
        return "auth"
    return "literal" if text else "none"


def register_config_secrets(
    config: Mapping[str, Any] | None,
    vault: Any,
    *,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Register every user-owned provider key resolvable from *config* in *vault*.

    BYOK Isolation: resolved secrets only live in memory on the vault so every
    prompt/error/telemetry/export path that passes through that vault redacts
    them.  Values are never returned, logged or written to SQLite here.  Missing
    or unreadable references are ignored (best-effort scrubbing).
    """
    if not isinstance(config, Mapping) or vault is None:
        return []
    from delta_harness.providers import resolve_provider

    environ = env if env is not None else os.environ
    registered: list[str] = []
    seen_names: set[str] = set()

    def _register(value: Any) -> bool:
        text = str(value or "").strip()
        if not text:
            return False
        try:
            vault.register_secret(text)
            return True
        except Exception:
            return False

    providers = config.get("providers")
    if isinstance(providers, Mapping) and providers:
        for name, entry in providers.items():
            value: str | None = None
            try:
                spec = resolve_provider(config, str(name))
                value = resolve_api_key_ref(
                    spec.api_key_ref, base_url=spec.base_url, env=environ
                )
            except Exception:
                entry_mapping = entry if isinstance(entry, Mapping) else {}
                ref = entry_mapping.get("api_key")
                base_url = str(entry_mapping.get("base_url") or "")
                try:
                    value = resolve_api_key_ref(
                        ref, base_url=base_url, env=environ
                    )
                except Exception:
                    value = None
            if value and _register(value):
                label = str(name)
                if label not in seen_names:
                    registered.append(label)
                    seen_names.add(label)
    else:
        legacy = environ.get("NINE_ROUTER_API_KEY")
        if legacy and legacy.strip() and _register(legacy.strip()):
            registered.append("9router")
            seen_names.add("9router")
        gateway = config.get("gateway")
        if isinstance(gateway, Mapping):
            ref = gateway.get("api_key")
            if ref is not None:
                try:
                    value = resolve_api_key_ref(
                        ref,
                        base_url=str(gateway.get("base_url") or ""),
                        env=environ,
                    )
                except Exception:
                    value = None
                if value and _register(value):
                    registered.append("gateway")
                    seen_names.add("gateway")

    # Always register the legacy gateway key when present, even alongside
    # providers, so it cannot leak through logs/receipts/telemetry.
    legacy_env = environ.get("NINE_ROUTER_API_KEY")
    if legacy_env and legacy_env.strip():
        _register(legacy_env.strip())

    # Register every credential in the user auth store, including entries for
    # providers not referenced by the active config.
    try:
        store = load_auth_store()
    except Exception:
        store = {}
    auth_entries = store.get("auth") if isinstance(store, Mapping) else None
    if isinstance(auth_entries, Mapping):
        for auth_name, auth_entry in auth_entries.items():
            if not isinstance(auth_entry, Mapping):
                continue
            value = str(auth_entry.get("key") or "").strip()
            if len(value) >= 4 and _register(value):
                label = str(auth_name)
                if label not in seen_names:
                    registered.append(label)
                    seen_names.add(label)

    # Register values of credential-like environment variables (arbitrary
    # names are also removed from subprocess envs via allowlisting).
    for env_name, env_value in environ.items():
        if not is_sensitive_env_name(str(env_name)):
            continue
        value = str(env_value or "").strip()
        if len(value) >= 4 and value.lower() not in {
            "true",
            "false",
            "null",
            "none",
        }:
            _register(value)
    return registered


# --- Host approvals (global, bound to project+provider+origin) -------------


def approval_file_path(workspace: str | os.PathLike[str]) -> Path:
    """Return the user-global approval file (workspace argument kept for API)."""
    return harness_home() / "trusted_hosts.json"


def _project_key(workspace: str | os.PathLike[str]) -> str:
    try:
        return os.path.normcase(str(Path(workspace).resolve()))
    except OSError:
        return os.path.normcase(str(Path(workspace).absolute()))


def _origin_binding(
    *,
    host: str,
    base_url: str | None = None,
    scheme: str | None = None,
    port: int | None = None,
) -> tuple[str, str, int | None, str]:
    parsed = urlparse(str(base_url or "").strip()) if base_url else None
    if parsed is not None and (parsed.scheme or parsed.hostname):
        scheme_value = (parsed.scheme or scheme or "").lower()
        host_value = (parsed.hostname or host or "").strip().lower()
        if parsed.port is not None:
            port_value: int | None = int(parsed.port)
        elif port is not None:
            port_value = int(port)
        elif scheme_value == "https":
            port_value = 443
        elif scheme_value == "http":
            port_value = 80
        else:
            port_value = None
    else:
        scheme_value = str(scheme or "https").strip().lower()
        host_value = str(host or "").strip().lower()
        port_value = int(port) if port is not None else None
        if port_value is None and host_value.count(":") == 1:
            maybe_host, maybe_port = host_value.rsplit(":", 1)
            if maybe_port.isdigit():
                host_value = maybe_host
                port_value = int(maybe_port)
        if port_value is None:
            if scheme_value == "https":
                port_value = 443
            elif scheme_value == "http":
                port_value = 80
    origin = (
        f"{scheme_value}://{host_value}:{port_value}"
        if port_value is not None
        else f"{scheme_value}://{host_value}"
    )
    return scheme_value, host_value, port_value, origin


def _load_approval_entries(workspace: str | os.PathLike[str]) -> list[dict[str, Any]]:
    path = approval_file_path(workspace)
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict):
        return []
    approvals = data.get("approvals")
    if not isinstance(approvals, list):
        return []
    project = _project_key(workspace)
    entries: list[dict[str, Any]] = []
    for item in approvals:
        if not isinstance(item, dict):
            continue
        if str(item.get("project") or "") != project:
            continue
        if not item.get("host"):
            continue
        entries.append(dict(item))
    return entries


def load_approvals(workspace: str | os.PathLike[str]) -> set[str]:
    return {
        str(entry.get("origin") or entry.get("host") or "")
        for entry in _load_approval_entries(workspace)
    }


def host_is_approved(
    workspace: str | os.PathLike[str],
    host: str,
    *,
    provider: str | None = None,
    base_url: str | None = None,
    scheme: str | None = None,
    port: int | None = None,
) -> bool:
    scheme_value, host_value, port_value, _origin = _origin_binding(
        host=host, base_url=base_url, scheme=scheme, port=port
    )
    if not host_value:
        return False
    for entry in _load_approval_entries(workspace):
        if str(entry.get("host") or "").lower() != host_value:
            continue
        if str(entry.get("scheme") or "").lower() != scheme_value:
            continue
        try:
            entry_port = int(entry.get("port")) if entry.get("port") is not None else None
        except (TypeError, ValueError):
            continue
        if entry_port != port_value:
            continue
        if provider is not None and str(entry.get("provider") or "") != provider:
            continue
        return True
    return False


def approve_host(
    workspace: str | os.PathLike[str],
    host: str,
    *,
    provider: str = "",
    base_url: str | None = None,
    scheme: str | None = None,
    port: int | None = None,
) -> Path:
    scheme_value, host_value, port_value, origin = _origin_binding(
        host=host, base_url=base_url, scheme=scheme, port=port
    )
    if not host_value:
        raise ConfigError("host untuk persetujuan tidak boleh kosong")
    path = approval_file_path(workspace)
    project = _project_key(workspace)
    payload: dict[str, Any] = {"version": 2, "approvals": []}
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("approvals"), list):
                payload["approvals"] = [
                    item
                    for item in existing["approvals"]
                    if isinstance(item, dict)
                ]
        except (OSError, ValueError):
            pass
    entry = {
        "project": project,
        "provider": str(provider or ""),
        "scheme": scheme_value,
        "host": host_value,
        "port": port_value,
        "origin": origin,
    }
    key = (project, entry["provider"], scheme_value, host_value, port_value)
    kept = [
        item
        for item in payload["approvals"]
        if (
            str(item.get("project") or ""),
            str(item.get("provider") or ""),
            str(item.get("scheme") or "").lower(),
            str(item.get("host") or "").lower(),
            item.get("port"),
        )
        != key
    ]
    kept.append(entry)
    payload["approvals"] = kept
    _atomic_write_json(path, payload, private=True)
    return path


def ensure_host_approval(
    *,
    workspace: str | os.PathLike[str],
    provider_key: str,
    host: str,
    api_key_ref: Any,
    official_hosts: tuple[str, ...],
    interactive: bool,
    confirm_fn: Any = None,
    base_url: str | None = None,
    scheme: str | None = None,
    port: int | None = None,
) -> None:
    """Require one-time approval for non-official/non-local env/auth keys.

    Raises :class:`AuthStoreError` in non-interactive mode (including ``-p``)
    or when the user declines.
    """
    from delta_harness.providers import is_official_or_local_host

    if api_key_ref_kind(api_key_ref) not in {"env", "auth"}:
        return
    if is_official_or_local_host(host, official_hosts=official_hosts):
        return
    if host_is_approved(
        workspace,
        host,
        provider=provider_key,
        base_url=base_url,
        scheme=scheme,
        port=port,
    ):
        return
    if not interactive:
        raise AuthStoreError(
            f"host {host!r} untuk provider {provider_key!r} memakai key "
            f"{api_key_ref_kind(api_key_ref)} bukan host resmi/localhost dan "
            "butuh persetujuan sekali per proyek; mode -p/non-interaktif tidak "
            "dapat menyetujui"
        )
    prompt = (
        f"Provider {provider_key} memakai {api_key_ref_kind(api_key_ref)} key "
        f"ke host non-resmi {host}. Setujui untuk proyek ini? [y/N]: "
    )
    if confirm_fn is not None:
        approved = bool(confirm_fn(prompt))
    else:
        try:
            from delta_harness.tools.base import default_confirm

            approved = bool(default_confirm(prompt))
        except Exception:
            approved = False
    if not approved:
        raise AuthStoreError(
            f"persetujuan host {host!r} ditolak untuk provider {provider_key!r}"
        )
    approve_host(
        workspace,
        host,
        provider=provider_key,
        base_url=base_url,
        scheme=scheme,
        port=port,
    )


_MAX_GIT_INDEX_BYTES = 64 * 1024 * 1024


def _find_git_dir(root: Path) -> tuple[Path, Path] | None:
    """Locate (git_dir, worktree_root) without invoking git config/hooks."""
    try:
        current = root.resolve()
    except OSError:
        return None
    for candidate in (current, *current.parents):
        dotgit = candidate / ".git"
        try:
            if dotgit.is_dir():
                return dotgit, candidate
            if dotgit.is_file():
                text = dotgit.read_text(
                    encoding="utf-8", errors="replace"
                ).strip()
                if text.lower().startswith("gitdir:"):
                    target = text.split(":", 1)[1].strip()
                    resolved = Path(target)
                    if not resolved.is_absolute():
                        resolved = candidate / resolved
                    return resolved.resolve(), candidate
        except OSError:
            return None
    return None


def _read_git_index_varint(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        if offset >= len(data) or shift > 35:
            raise ValueError("invalid index varint")
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, offset
        shift += 7


def _read_git_index_paths(git_dir: Path) -> tuple[str, ...] | None:
    """Parse .git/index paths directly (v2/v3/v4), never spawning git."""
    index_path = git_dir / "index"
    try:
        if index_path.stat().st_size > _MAX_GIT_INDEX_BYTES:
            return None
        data = index_path.read_bytes()
    except OSError:
        return None
    if len(data) < 12 or data[:4] != b"DIRC":
        return None
    version, count = struct.unpack(">II", data[4:12])
    if version not in (2, 3, 4):
        return None
    offset = 12
    previous_name = b""
    names: list[str] = []
    try:
        for _ in range(count):
            entry_start = offset
            if offset + 62 > len(data):
                return None
            flags = struct.unpack(">H", data[offset + 60 : offset + 62])[0]
            offset += 62
            if version >= 3 and flags & 0x4000:
                if offset + 2 > len(data):
                    return None
                offset += 2
            if version == 4:
                strip_len, offset = _read_git_index_varint(data, offset)
                if strip_len > len(previous_name):
                    return None
                nul = data.find(b"\x00", offset)
                if nul < 0:
                    return None
                suffix = data[offset:nul]
                offset = nul + 1
                raw_name = previous_name[: len(previous_name) - strip_len] + suffix
                previous_name = raw_name
            else:
                name_len = flags & 0x0FFF
                if name_len < 0x0FFF:
                    if offset + name_len > len(data):
                        return None
                    raw_name = data[offset : offset + name_len]
                    offset += name_len
                else:
                    nul = data.find(b"\x00", offset)
                    if nul < 0:
                        return None
                    raw_name = data[offset:nul]
                    offset = nul
                if offset >= len(data) or data[offset] != 0:
                    return None
                offset += 1
                entry_len = offset - entry_start
                offset += (8 - (entry_len % 8)) % 8
                if offset > len(data):
                    return None
            names.append(raw_name.decode("utf-8", errors="surrogateescape"))
    except ValueError:
        return None
    return tuple(names)


def _path_is_git_tracked(path: Path, root: Path) -> bool:
    """Check tracked status by reading the index; never execute git/hooks."""
    found = _find_git_dir(root)
    if found is None:
        return False
    git_dir, worktree_root = found
    try:
        relative = path.resolve().relative_to(worktree_root.resolve()).as_posix()
    except (OSError, ValueError):
        return False
    tracked = _read_git_index_paths(git_dir)
    if tracked is None:
        return False
    if os.name == "nt":
        wanted = relative.casefold()
        return any(entry.casefold() == wanted for entry in tracked)
    return relative in tracked


def literal_key_warnings(
    config: Mapping[str, Any] | None,
    *,
    config_path: str | os.PathLike[str] | None = None,
    workspace: str | os.PathLike[str] | None = None,
) -> list[str]:
    """Warn when a literal API key sits in a git-tracked config file."""
    if not isinstance(config, Mapping):
        return []
    providers = config.get("providers")
    literal_providers: list[str] = []
    containers: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(providers, Mapping):
        for name, entry in providers.items():
            if isinstance(entry, Mapping):
                containers.append((str(name), entry))
    elif isinstance(config.get("gateway"), Mapping):
        containers.append(("gateway", config["gateway"]))
    for name, entry in containers:
        ref = entry.get("api_key")
        if ref is not None and api_key_ref_kind(ref) == "literal":
            literal_providers.append(name)
    if not literal_providers:
        return []
    path = Path(config_path) if config_path is not None else None
    root = Path(workspace).resolve() if workspace is not None else (path.parent if path is not None else Path.cwd())
    if path is None or not path.is_file():
        return []
    if not (root / ".git").exists() and not (root.parent / ".git").exists():
        return []
    tracked = _path_is_git_tracked(path, root)
    if not tracked:
        return []
    return [
        "Peringatan: API key literal ditemukan di config yang di-track git "
        f"({path}): provider {', '.join(sorted(literal_providers))}. "
        "Pindahkan ke {env:NAMA} atau {auth:nama}."
    ]


def auth_file_mode_is_private(path: Path) -> bool:
    if os.name == "nt":
        return path.is_file()
    try:
        mode = path.stat().st_mode & 0o777
    except OSError:
        return False
    return mode & 0o077 == 0 and bool(mode & 0o600)
