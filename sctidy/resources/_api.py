"""Public resource-layer API: resolve, fetch, list, status, verify and prune.

These functions tie the manifest, cache layout, downloader and verifier
together. :func:`resolve_resource` is the offline-first lookup (explicit path,
environment override, cache, bundled file) and is the only one a normal
analysis call uses; :func:`fetch_resource` is the single network entry point and
is reached either directly or through ``resolve_resource(allow_download=True)``.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from sctidy.resources import _cache, _manifest
from sctidy.resources._download import download_url, offline_enabled
from sctidy.resources._errors import (
    OfflineError, ResourceLicenseError, ResourceNotFoundError,
)
from sctidy.resources._verify import check_file

CONNECT_TIMEOUT = 30
READ_TIMEOUT = 300
MAX_RETRIES = 4


def _package_dir() -> Path:
    from sctidy._utils.paths import PACKAGE_DIR
    return Path(PACKAGE_DIR).resolve()


def _bundled_file(file_record) -> Path | None:
    bundled = file_record.get("bundled_path")
    if not bundled:
        return None
    candidate = _package_dir() / bundled
    return candidate if candidate.is_file() else None


def _fetch_call(resource_id, species) -> str:
    args = [repr(resource_id)]
    if species is not None:
        args.append(f"species={species!r}")
    return f"fetch_resource({', '.join(args)})"


def _env_override(entry, species):
    """Resolve the resource's env-var override to concrete file paths, or None."""
    env_name = entry.get("env")
    if not env_name:
        return None
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return None
    base = Path(raw).expanduser()
    files = _manifest.entry_files(entry, species)
    if base.is_file() and len(files) == 1:
        return [(files[0], base)]
    if base.is_dir():
        resolved = []
        for record in files:
            candidate = base / record["filename"]
            if not candidate.is_file():
                return None
            resolved.append((record, candidate))
        return resolved
    return None


def _result_path(resolved):
    """A single file's path, or the common directory for a multi-file resource."""
    if len(resolved) == 1:
        return Path(resolved[0][1])
    return Path(resolved[0][1]).parent


def fetch_resource(resource_id, *, species=None, cache_dir=None, verify=True, force=False,
                   progress=None, timeout=READ_TIMEOUT, retries=MAX_RETRIES):
    """Download a resource into the cache and return its local path.

    This is the only function that accesses the network. It refuses (with
    :class:`ResourceLicenseError`) any resource whose ``license_status`` is not
    ``'verified'`` or whose ``auto_fetch`` is ``False``, directing the user to
    supply a local file instead. Files stream to ``<cache>/<id>/<version>/`` with
    atomic rename and a provenance sidecar after the checksum passes.

    Parameters
    ----------
    resource_id : required
        Manifest resource identifier.
    species : default None
        ``'human'`` or ``'mouse'`` for species-specific resources; ``None`` fetches
        every file of the resource.
    cache_dir : default None
        Cache root; ``None`` uses ``$SCTIDY_CACHE_DIR`` then ``$XDG_CACHE_HOME/sctidy``.
    verify : default True
        Bool; the completed file is always checked against known checksums. When
        the manifest has no ``sha256``, the measured digest is stored in the
        sidecar for later verification.
    force : default False
        Bool; re-download even when a complete cached file exists.
    progress : default None
        Optional ``(downloaded, total_or_None)`` callback.
    timeout : default 300
        Read timeout in seconds.
    retries : default 4
        Maximum retries for transient failures.

    Returns
    -------
    ``pathlib.Path``: the cached file (single-file resource) or its version
    directory (multi-file resource).
    """
    entry = _manifest.get_entry(resource_id)
    if entry["license_status"] != "verified" or not entry["auto_fetch"]:
        raise ResourceLicenseError(
            f"resource {resource_id!r} is not auto-fetchable (kind={entry['kind']}, "
            f"license_status={entry['license_status']}, auto_fetch={entry['auto_fetch']}). "
            f"scTidy will not download it; provide a local file. See: {entry['source_url']}")
    files = _manifest.entry_files(entry, species)
    if not files:
        raise ResourceNotFoundError(
            f"resource {resource_id!r} declares no downloadable file for species={species!r}")
    version = entry["version"]
    resolved = []
    for record in files:
        target = _cache.file_path(resource_id, version, record["filename"], cache_dir)
        if not force and _cache.is_complete(target):
            resolved.append((record, target))
            continue
        if record["url"] is None:
            raise ResourceNotFoundError(
                f"resource {resource_id!r} file {record['filename']!r} has no url to download")
        if offline_enabled():
            raise OfflineError(
                f"SCTIDY_OFFLINE is set; cannot fetch {resource_id!r}. Expected local file: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = download_url(
            record["url"], target, sha256=record["sha256"], md5=record["md5"],
            size=record["size"], progress=progress, timeout=timeout, retries=retries,
            verify=verify, force=force, cache_dir=cache_dir)
        _cache.write_sidecar(target, _cache.make_sidecar(
            resource_id=resource_id, version=version, filename=record["filename"],
            source_url=record["url"], sha256=digest, md5=record["md5"],
            size=target.stat().st_size, license_value=entry["license"]))
        resolved.append((record, target))
    return _result_path(resolved)


def resolve_resource(resource_id, *, species=None, cache_dir=None, path=None, verify=True,
                     allow_download=False):
    """Locate a resource locally, downloading only when explicitly allowed.

    Lookup order: an explicit ``path=`` argument, the resource's environment
    variable override, the versioned cache, then a bundled file. A cached file
    that is complete and verifies is returned without any network access. When
    nothing is found, :class:`ResourceNotFoundError` is raised with a
    ready-to-paste ``fetch_resource(...)`` call; only ``allow_download=True``
    turns the miss into a download. ``SCTIDY_OFFLINE`` forbids every network
    access.

    Parameters
    ----------
    resource_id : required
        Manifest resource identifier.
    species : default None
        ``'human'`` or ``'mouse'`` for species-specific resources.
    cache_dir : default None
        Cache root; ``None`` uses the usual environment resolution.
    path : default None
        Explicit local file (or directory for a multi-file resource); returned
        after an optional verification. Highest priority.
    verify : default True
        Bool; verify checksums of cache/explicit files against the manifest
        using the stat-based cache.
    allow_download : default False
        Bool; when nothing is cached, call :func:`fetch_resource` instead of
        raising (still refused under ``SCTIDY_OFFLINE`` or the license gate).

    Returns
    -------
    ``pathlib.Path``: the resolved file (single-file resource) or directory
    (multi-file resource).
    """
    entry = _manifest.get_entry(resource_id)
    files = _manifest.entry_files(entry, species)

    if path is not None:
        target = Path(path).expanduser()
        if target.is_file():
            if verify and len(files) == 1:
                _verify_against(files[0], target, cache_dir)
            return target
        if target.is_dir():
            return target
        raise ResourceNotFoundError(f"explicit path does not exist: {target}")

    override = _env_override(entry, species)
    if override is not None:
        if verify:
            for record, resolved_path in override:
                _verify_against(record, resolved_path, cache_dir)
        return _result_path(override)

    version = entry["version"]
    cached = []
    for record in files:
        candidate = _cache.file_path(resource_id, version, record["filename"], cache_dir)
        if _cache.is_complete(candidate):
            cached.append((record, candidate))
    if files and len(cached) == len(files):
        if verify:
            for record, resolved_path in cached:
                _verify_against(record, resolved_path, cache_dir)
        return _result_path(cached)

    bundled = []
    for record in files:
        candidate = _bundled_file(record)
        if candidate is not None:
            bundled.append((record, candidate))
    if files and len(bundled) == len(files):
        return _result_path(bundled)

    if allow_download:
        return fetch_resource(resource_id, species=species, cache_dir=cache_dir, verify=verify)

    raise ResourceNotFoundError(
        f"resource {resource_id!r} (species={species!r}) is not available locally "
        f"(searched: explicit path, ${entry['env']} override, cache {_cache.resource_dir(resource_id, version, cache_dir)}, "
        f"and bundled files). Download it with: {_fetch_call(resource_id, species)}")


def _verify_against(record, target, cache_dir):
    """Verify a resolved file against the manifest sha256/md5/size when known."""
    check_file(target, sha256=record.get("sha256"), md5=record.get("md5"),
               size=record.get("size"), cache_dir=cache_dir)


def verify_resource(resource_id, *, species=None, cache_dir=None, path=None, full=False):
    """Verify a resource's local files and return a per-file report.

    Parameters
    ----------
    resource_id : required
        Manifest resource identifier.
    species : default None
        ``'human'`` or ``'mouse'`` for species-specific resources.
    cache_dir : default None
        Cache root.
    path : default None
        Explicit file to verify (single-file resources only); ``None`` checks the
        complete cached file when present, otherwise the bundled file.
    full : default False
        Bool; force a full re-hash instead of trusting the stat-based cache.

    Returns
    -------
    ``list`` of dicts with ``filename``, ``path``, ``ok``, ``sha256`` and, when a
    check fails, ``error``. ``path`` points to the file actually verified (cached
    or bundled).
    """
    entry = _manifest.get_entry(resource_id)
    files = _manifest.entry_files(entry, species)
    report = []
    for record in files:
        if path is not None and len(files) == 1:
            target = Path(path).expanduser()
        else:
            cache_target = _cache.file_path(
                resource_id, entry["version"], record["filename"], cache_dir)
            if _cache.is_complete(cache_target):
                target = cache_target
            else:
                bundled = _bundled_file(record)
                target = bundled if bundled is not None else cache_target
        row = {"filename": record["filename"], "path": str(target), "ok": False, "sha256": None}
        if not target.is_file():
            row["error"] = "missing"
            report.append(row)
            continue
        try:
            digest = check_file(target, sha256=record.get("sha256"), md5=record.get("md5"),
                                size=record.get("size"), cache_dir=cache_dir, full=full)
            row["ok"] = True
            if digest is None:
                from sctidy.resources._verify import verified_sha256
                digest = verified_sha256(target, cache_dir=cache_dir, full=full)
            row["sha256"] = digest
        except Exception as exc:        # report rather than raise so the CLI can summarise
            row["error"] = str(exc)
        report.append(row)
    return report


def list_resources(*, species=None, kind=None):
    """List the manifest resources as a DataFrame.

    Parameters
    ----------
    species : default None
        Keep only resources available for ``'human'`` or ``'mouse'`` (and
        species-agnostic ones).
    kind : default None
        Keep only resources of this kind (``'bundled'``, ``'download'``,
        ``'license_gated'`` or ``'user_supplied'``).

    Returns
    -------
    ``pandas.DataFrame`` with columns ``id``, ``title``, ``species``, ``version``,
    ``kind``, ``license``, ``license_status``, ``auto_fetch``, ``n_files`` and
    ``source_url``.
    """
    import pandas as pd

    rows = []
    for entry in load_resources():
        if species is not None and entry["species"] is not None and species not in entry["species"]:
            continue
        if kind is not None and entry["kind"] != kind:
            continue
        rows.append({
            "id": entry["id"], "title": entry["title"],
            "species": None if entry["species"] is None else ",".join(entry["species"]),
            "version": entry["version"], "kind": entry["kind"],
            "license": entry["license"], "license_status": entry["license_status"],
            "auto_fetch": entry["auto_fetch"], "n_files": len(entry["files"]),
            "source_url": entry["source_url"],
        })
    columns = ["id", "title", "species", "version", "kind", "license",
               "license_status", "auto_fetch", "n_files", "source_url"]
    return pd.DataFrame(rows, columns=columns)


def load_resources():
    """Return the validated manifest entries as a list, in manifest order."""
    manifest = _manifest.load_manifest()
    return list(manifest["resources"].values())


def resource_status(resource_id=None, *, cache_dir=None):
    """Report the local availability of one resource or every resource.

    Parameters
    ----------
    resource_id : default None
        Resource to report; ``None`` reports all.
    cache_dir : default None
        Cache root.

    Returns
    -------
    ``pandas.DataFrame`` with one row per file: ``id``, ``filename``, ``version``,
    ``status`` (``'cached'``, ``'bundled'`` or ``'missing'``), ``path``, ``size``,
    ``license_status`` and ``kind``.
    """
    import pandas as pd

    if resource_id is None:
        entries = load_resources()
    else:
        entries = [_manifest.get_entry(resource_id)]
    rows = []
    for entry in entries:
        for record in entry["files"]:
            cached = _cache.file_path(entry["id"], entry["version"], record["filename"], cache_dir)
            bundled = _bundled_file(record)
            if _cache.is_complete(cached):
                status, resolved = "cached", cached
            elif bundled is not None:
                status, resolved = "bundled", bundled
            else:
                status, resolved = "missing", None
            size = resolved.stat().st_size if resolved is not None and resolved.is_file() else None
            rows.append({
                "id": entry["id"], "filename": record["filename"], "version": entry["version"],
                "status": status, "path": None if resolved is None else str(resolved),
                "size": size, "license_status": entry["license_status"], "kind": entry["kind"],
            })
        if not entry["files"]:
            rows.append({
                "id": entry["id"], "filename": None, "version": entry["version"],
                "status": "missing", "path": None, "size": None,
                "license_status": entry["license_status"], "kind": entry["kind"],
            })
    columns = ["id", "filename", "version", "status", "path", "size", "license_status", "kind"]
    return pd.DataFrame(rows, columns=columns)


def prune_cache(resource_id=None, *, keep=2, cache_dir=None, dry_run=True):
    """Remove old cached versions, keeping the most recently used few.

    For each resource, versions are ranked by their newest file access time and
    all but the ``keep`` most recent are selected for deletion. Deletion happens
    only when ``dry_run=False``.

    Parameters
    ----------
    resource_id : default None
        Prune this resource only; ``None`` prunes all.
    keep : default 2
        Number of most-recent versions to keep per resource (>= 1).
    cache_dir : default None
        Cache root.
    dry_run : default True
        Bool; ``True`` only reports what would be removed.

    Returns
    -------
    ``list`` of dicts with ``id``, ``version``, ``path``, ``last_access`` and
    ``removed`` (bool) for every version selected for pruning.
    """
    if not isinstance(keep, int) or isinstance(keep, bool) or keep < 1:
        raise ValueError("keep must be an integer >= 1")
    import shutil as _shutil

    root = _cache.cache_root(cache_dir)
    if resource_id is None:
        resource_ids = [entry["id"] for entry in load_resources()]
    else:
        _manifest.get_entry(resource_id)       # validate the id exists
        resource_ids = [resource_id]
    planned = []
    for rid in resource_ids:
        base = root / rid
        if not base.is_dir():
            continue
        versions = []
        for version_dir in base.iterdir():
            if not version_dir.is_dir():
                continue
            access = max((p.stat().st_atime for p in version_dir.rglob("*") if p.is_file()),
                         default=version_dir.stat().st_atime)
            versions.append((access, version_dir))
        versions.sort(key=lambda item: item[0], reverse=True)
        for access, version_dir in versions[keep:]:
            removed = False
            if not dry_run:
                _shutil.rmtree(version_dir, ignore_errors=True)
                removed = True
            planned.append({
                "id": rid, "version": version_dir.name, "path": str(version_dir),
                "last_access": datetime.fromtimestamp(
                    access, timezone.utc).isoformat(timespec="seconds"),
                "removed": removed,
            })
    return planned
