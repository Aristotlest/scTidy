"""Cache root resolution, versioned layout and per-file sidecar metadata.

The cache root is resolved from, in order: an explicit ``cache_dir`` argument,
``$SCTIDY_CACHE_DIR``, ``$XDG_CACHE_HOME/sctidy`` (default ``~/.cache/sctidy``).
The current working directory is never used as a default. Each resource version
lives in its own directory ``<root>/<resource_id>/<version>/`` and every file
carries a JSON sidecar ``<filename>.sctidy.json`` recording its provenance and a
``complete`` flag; only a file whose sidecar reports ``complete: true`` counts as
a valid cache hit.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

SIDECAR_SUFFIX = ".sctidy.json"
CACHE_DIR_ENV = "SCTIDY_CACHE_DIR"


def cache_root(cache_dir=None) -> Path:
    """Resolve the cache root directory without ever defaulting to the CWD.

    Parameters
    ----------
    cache_dir : default None
        Explicit cache root; ``None`` uses ``$SCTIDY_CACHE_DIR``, then
        ``$XDG_CACHE_HOME/sctidy`` (default ``~/.cache/sctidy``).

    Returns
    -------
    ``pathlib.Path``, the resolved (not necessarily existing) cache root.
    """
    if cache_dir is not None:
        if not isinstance(cache_dir, (str, os.PathLike)) or not str(cache_dir).strip():
            raise ValueError("cache_dir must be a non-empty path")
        return Path(cache_dir).expanduser()
    env = os.environ.get(CACHE_DIR_ENV, "").strip()
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "sctidy"


def resource_dir(resource_id: str, version: str, cache_dir=None) -> Path:
    """Return ``<cache_root>/<resource_id>/<version>`` (not created)."""
    return cache_root(cache_dir) / resource_id / version


def file_path(resource_id: str, version: str, filename: str, cache_dir=None) -> Path:
    """Return the cached path of one file of a resource version (not created)."""
    return resource_dir(resource_id, version, cache_dir) / filename


def sidecar_path(target: Path) -> Path:
    """Return the sidecar path for a cached file."""
    return target.with_name(target.name + SIDECAR_SUFFIX)


def now_iso() -> str:
    """UTC timestamp (ISO 8601, seconds)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_sidecar(target: Path) -> dict | None:
    """Return the sidecar dict for ``target`` or ``None`` when absent/corrupt."""
    path = sidecar_path(target)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def write_sidecar(target: Path, record: dict) -> None:
    """Atomically write the sidecar JSON for ``target``."""
    path = sidecar_path(target)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def is_complete(target: Path) -> bool:
    """True when ``target`` exists and its sidecar reports a complete download."""
    if not target.is_file():
        return False
    record = read_sidecar(target)
    return bool(record) and record.get("complete") is True


def make_sidecar(*, resource_id, version, filename, source_url, sha256, md5, size, license_value):
    """Build a sidecar record for a completed download."""
    return {
        "resource_id": resource_id,
        "version": version,
        "filename": filename,
        "source_url": source_url,
        "sha256": sha256,
        "md5": md5,
        "size": size,
        "license": license_value,
        "downloaded_at": now_iso(),
        "complete": True,
    }
