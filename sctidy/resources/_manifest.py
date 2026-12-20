"""Declarative resource manifest: load, validate and query the bundled catalogue.

The manifest is a JSON document shipped with the package (``manifest.json``).
Each entry declares one logical resource (a bundled table, a downloadable
model, a license-gated database, ...) and the one or more files that make it
up. Loading validates the document strictly so a malformed or unsafe entry
(duplicate id, illegal field, a license-gated resource marked auto-fetchable)
fails fast rather than silently allowing a network access.

Nothing here touches the network or the filesystem cache; this module only
parses and validates the static catalogue.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from importlib import resources as _importlib_resources
from typing import Any

from sctidy.resources._errors import ResourceError

_VALID_KINDS = frozenset({"bundled", "download", "license_gated", "user_supplied"})
_VALID_LICENSE_STATUS = frozenset({"verified", "unverified", "not_applicable"})
_VALID_SPECIES = frozenset({"human", "mouse"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MD5_RE = re.compile(r"^[0-9a-f]{32}$")

_ENTRY_KEYS = frozenset({
    "id", "title", "species", "version", "kind", "license", "license_status",
    "auto_fetch", "files", "source_url", "notes", "requires", "env",
})
_FILE_KEYS = frozenset({
    "filename", "url", "sha256", "md5", "size", "bundled_path", "species",
})


class ResourceManifestError(ResourceError):
    """The resource manifest is malformed or internally inconsistent."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ResourceManifestError(message)


def _validate_file(entry_id: str, record: Any) -> dict:
    _require(isinstance(record, dict), f"{entry_id}: each file must be an object")
    unknown = set(record) - _FILE_KEYS
    _require(not unknown, f"{entry_id}: unknown file field(s) {sorted(unknown)}")
    filename = record.get("filename")
    _require(isinstance(filename, str) and filename.strip() == filename and filename != ""
             and "/" not in filename and "\\" not in filename and filename not in (".", ".."),
             f"{entry_id}: file filename must be a plain, non-empty name without path separators")
    url = record.get("url")
    _require(url is None or (isinstance(url, str) and url.strip() == url and url != ""),
             f"{entry_id}/{filename}: url must be a non-empty string or null")
    sha256 = record.get("sha256")
    _require(sha256 is None or (isinstance(sha256, str) and bool(_SHA256_RE.match(sha256))),
             f"{entry_id}/{filename}: sha256 must be a 64-char lowercase hex digest or null")
    md5 = record.get("md5")
    _require(md5 is None or (isinstance(md5, str) and bool(_MD5_RE.match(md5))),
             f"{entry_id}/{filename}: md5 must be a 32-char lowercase hex digest or null")
    size = record.get("size")
    _require(size is None or (isinstance(size, int) and not isinstance(size, bool) and size >= 0),
             f"{entry_id}/{filename}: size must be a non-negative integer or null")
    bundled_path = record.get("bundled_path")
    _require(bundled_path is None or (isinstance(bundled_path, str) and bundled_path != ""),
             f"{entry_id}/{filename}: bundled_path must be a non-empty string or null")
    species = record.get("species")
    _require(species is None or species in _VALID_SPECIES,
             f"{entry_id}/{filename}: file species must be 'human', 'mouse' or null")
    return {
        "filename": filename, "url": url, "sha256": sha256, "md5": md5,
        "size": size, "bundled_path": bundled_path, "species": species,
    }


def _validate_entry(record: Any) -> dict:
    _require(isinstance(record, dict), "each resource entry must be an object")
    unknown = set(record) - _ENTRY_KEYS
    _require(not unknown, f"resource entry has unknown field(s) {sorted(unknown)}")
    entry_id = record.get("id")
    _require(isinstance(entry_id, str) and entry_id.strip() == entry_id and entry_id != "",
             "resource id must be a non-empty, trimmed string")
    title = record.get("title")
    _require(isinstance(title, str) and title != "", f"{entry_id}: title must be a non-empty string")
    species = record.get("species")
    _require(species is None or (isinstance(species, list) and species
                                 and all(s in _VALID_SPECIES for s in species)),
             f"{entry_id}: species must be null or a non-empty list of 'human'/'mouse'")
    version = record.get("version")
    _require(isinstance(version, str) and version != "", f"{entry_id}: version must be a non-empty string")
    kind = record.get("kind")
    _require(kind in _VALID_KINDS, f"{entry_id}: kind must be one of {sorted(_VALID_KINDS)}")
    license_status = record.get("license_status")
    _require(license_status in _VALID_LICENSE_STATUS,
             f"{entry_id}: license_status must be one of {sorted(_VALID_LICENSE_STATUS)}")
    auto_fetch = record.get("auto_fetch")
    _require(isinstance(auto_fetch, bool), f"{entry_id}: auto_fetch must be a boolean")
    _require(not (auto_fetch and license_status != "verified"),
             f"{entry_id}: auto_fetch=True requires license_status='verified'")
    license_value = record.get("license")
    _require(license_value is None or isinstance(license_value, str),
             f"{entry_id}: license must be a string or null")
    source_url = record.get("source_url")
    _require(source_url is None or isinstance(source_url, str),
             f"{entry_id}: source_url must be a string or null")
    notes = record.get("notes", "")
    _require(isinstance(notes, str), f"{entry_id}: notes must be a string")
    requires = record.get("requires", [])
    _require(isinstance(requires, list) and all(isinstance(x, str) for x in requires),
             f"{entry_id}: requires must be a list of strings")
    env = record.get("env")
    _require(env is None or (isinstance(env, str) and env != ""),
             f"{entry_id}: env must be a non-empty string or null")
    files = record.get("files", [])
    _require(isinstance(files, list), f"{entry_id}: files must be a list")
    validated_files = [_validate_file(entry_id, f) for f in files]
    filenames = [f["filename"] for f in validated_files]
    _require(len(filenames) == len(set(filenames)),
             f"{entry_id}: duplicate filename within the resource")
    # A resource that is meant to be fetched must declare at least one URL.
    if auto_fetch:
        _require(any(f["url"] for f in validated_files),
                 f"{entry_id}: auto_fetch=True but no file declares a url")
    return {
        "id": entry_id, "title": title, "species": species, "version": version,
        "kind": kind, "license": license_value, "license_status": license_status,
        "auto_fetch": auto_fetch, "source_url": source_url, "notes": notes,
        "requires": requires, "env": env, "files": validated_files,
    }


def _validate_document(document: Any) -> dict:
    _require(isinstance(document, dict), "manifest must be a JSON object")
    _require(document.get("schema_version") == 1, "manifest schema_version must be 1")
    entries = document.get("resources")
    _require(isinstance(entries, list) and entries, "manifest resources must be a non-empty list")
    validated = [_validate_entry(entry) for entry in entries]
    ids = [entry["id"] for entry in validated]
    duplicates = sorted({x for x in ids if ids.count(x) > 1})
    _require(not duplicates, f"duplicate resource id(s): {duplicates}")
    # Every declared requirement must point at a known resource.
    known = set(ids)
    for entry in validated:
        missing = [r for r in entry["requires"] if r not in known]
        _require(not missing, f"{entry['id']}: requires unknown resource(s) {missing}")
    return {"schema_version": 1, "resources": {entry["id"]: entry for entry in validated}}


def load_manifest_text(text: str) -> dict:
    """Parse and validate a manifest from JSON text; return the validated catalogue.

    Parameters
    ----------
    text : required
        JSON document text with a ``schema_version`` of 1 and a non-empty
        ``resources`` list.

    Returns
    -------
    ``dict`` with ``schema_version`` and ``resources`` (an id-keyed dict of
    validated entries).
    """
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ResourceManifestError(f"manifest is not valid JSON: {exc}") from exc
    return _validate_document(document)


@lru_cache(maxsize=1)
def _bundled_manifest() -> dict:
    text = (_importlib_resources.files("sctidy.resources") / "manifest.json").read_text(encoding="utf-8")
    return load_manifest_text(text)


def load_manifest() -> dict:
    """Return the validated bundled resource catalogue (cached).

    Returns
    -------
    ``dict`` with ``schema_version`` and an id-keyed ``resources`` dict.
    """
    return _bundled_manifest()


def get_entry(resource_id: str) -> dict:
    """Return the validated manifest entry for ``resource_id``.

    Parameters
    ----------
    resource_id : required
        Resource identifier declared in the manifest.

    Returns
    -------
    ``dict``, the validated catalogue entry.
    """
    manifest = load_manifest()
    try:
        return manifest["resources"][resource_id]
    except KeyError:
        known = ", ".join(sorted(manifest["resources"]))
        raise KeyError(f"unknown resource_id {resource_id!r}; known resources: {known}") from None


def entry_files(entry: dict, species: str | None) -> list:
    """Return the files of ``entry`` relevant to ``species``.

    A file with ``species=None`` applies to every species; a file naming a
    species is returned only when ``species`` is that value or ``None`` (no
    filter).
    """
    if species is None:
        return list(entry["files"])
    if entry["species"] is not None and species not in entry["species"]:
        raise ValueError(
            f"resource {entry['id']!r} is not available for species={species!r} "
            f"(available: {entry['species']})")
    selected = [f for f in entry["files"] if f["species"] in (None, species)]
    return selected
