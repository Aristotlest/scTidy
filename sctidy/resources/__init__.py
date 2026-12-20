"""Unified resource layer: declarative manifest, explicit download, offline-first resolve.

scTidy depends on several external resources (NicheNet prior, GO annotation
databases, CellChatDB, CellPhoneDB, pySCENIC cisTarget rankings, CellTypist
models, ...). This package gives them one declarative manifest
(``manifest.json``), one explicit network entry point
(:func:`fetch_resource`), an offline-first lookup (:func:`resolve_resource`)
that prefers an explicit path, an environment override, the versioned cache and
bundled files, plus versioned caching, license gating, verification with a
stat-based cache and a small CLI (``python -m sctidy.resources``).

The implementation lives in private submodules; the names below are the public
API.
"""
from sctidy.resources._api import (
    fetch_resource,
    list_resources,
    prune_cache,
    resolve_resource,
    resource_status,
    verify_resource,
)
from sctidy.resources._errors import (
    OfflineError,
    ResourceChecksumError,
    ResourceError,
    ResourceLicenseError,
    ResourceNotFoundError,
)

__all__ = [
    "fetch_resource",
    "resolve_resource",
    "list_resources",
    "resource_status",
    "verify_resource",
    "prune_cache",
    "ResourceError",
    "ResourceNotFoundError",
    "ResourceLicenseError",
    "ResourceChecksumError",
    "OfflineError",
]
