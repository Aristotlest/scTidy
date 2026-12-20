"""File verification with a stat-based verification cache.

Hashing a large resource on every lookup is wasteful, so verified files are
recorded in ``<cache_root>/.verify_cache.json`` keyed by absolute path with
their ``size``, ``mtime_ns``, ``inode`` and ``sha256``. A later verification
re-hashes only when the stat signature changed, the record is missing, or
``full=True`` forces it. The cache file is tolerant of corruption (it is
rebuilt) and written atomically.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from sctidy.resources._cache import cache_root, now_iso

VERIFY_CACHE_NAME = ".verify_cache.json"


def sha256_file(path, *, chunk_size=1 << 20):
    """Stream ``path`` and return its SHA-256 hex digest."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def md5_file(path, *, chunk_size=1 << 20):
    """Stream ``path`` and return its MD5 hex digest."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _stat_signature(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino}


def _verify_cache_path(cache_dir=None) -> Path:
    return cache_root(cache_dir) / VERIFY_CACHE_NAME


def _load_verify_cache(cache_dir=None) -> dict:
    path = _verify_cache_path(cache_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _store_verify_cache(data: dict, cache_dir=None) -> None:
    path = _verify_cache_path(cache_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        # The verification cache is an optimisation; failing to persist it must
        # never break verification itself.
        pass


def verified_sha256(path, *, cache_dir=None, full=False):
    """Return the SHA-256 of ``path``, using the stat-based cache when possible.

    Parameters
    ----------
    path : required
        Local file to hash.
    cache_dir : default None
        Cache root holding the verification cache (resolved as elsewhere).
    full : default False
        Bool; ``True`` always re-hashes and refreshes the cache entry.

    Returns
    -------
    ``str``, the lowercase SHA-256 hex digest.
    """
    path = Path(path)
    absolute = str(path.resolve())
    signature = _stat_signature(path)
    cache = _load_verify_cache(cache_dir)
    record = cache.get(absolute)
    if (not full and isinstance(record, dict)
            and record.get("size") == signature["size"]
            and record.get("mtime_ns") == signature["mtime_ns"]
            and record.get("inode") == signature["inode"]
            and isinstance(record.get("sha256"), str)):
        return record["sha256"]
    digest = sha256_file(path)
    cache[absolute] = {**signature, "sha256": digest, "verified_at": now_iso()}
    _store_verify_cache(cache, cache_dir)
    return digest


def check_file(path, *, sha256=None, md5=None, size=None, cache_dir=None, full=False):
    """Verify ``path`` against the expected size and digests; return the SHA-256.

    When a ``sha256`` is given it is checked with the stat cache (unless
    ``full=True``). When only ``md5`` is given the file is MD5-hashed (not
    cached, as the cache keys on sha256). ``size`` is checked first when given.
    Raises :class:`ResourceChecksumError` on any mismatch.

    Returns
    -------
    ``str`` or ``None``: the computed SHA-256 when it was computed, else ``None``.
    """
    from sctidy.resources._errors import ResourceChecksumError

    path = Path(path)
    if not path.is_file():
        raise ResourceChecksumError(f"file does not exist: {path}")
    if size is not None:
        actual = path.stat().st_size
        if actual != size:
            raise ResourceChecksumError(
                f"size mismatch for {path}: expected {size}, got {actual}")
    computed_sha = None
    if sha256 is not None:
        computed_sha = verified_sha256(path, cache_dir=cache_dir, full=full)
        if computed_sha != sha256:
            raise ResourceChecksumError(
                f"SHA-256 mismatch for {path}: expected {sha256}, got {computed_sha}")
    if md5 is not None:
        actual_md5 = md5_file(path)
        if actual_md5 != md5:
            raise ResourceChecksumError(
                f"MD5 mismatch for {path}: expected {md5}, got {actual_md5}")
    return computed_sha
