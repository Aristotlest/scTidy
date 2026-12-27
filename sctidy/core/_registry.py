"""Single read/write entry point for ``uns['sctidy']``.

Key constants name the root and its sections; SCHEMA_VERSION is the value
for ``schema_version``. Lenient reads treat malformed mappings as empty;
strict reads reject them, including explicit None. Writes use copy-on-write:
a new root dict and, when targeted, a new section dict are written back to
``adata.uns[ROOT]`` without mutating either original mapping. For malformed mappings, ``replace``
starts from an empty dict, ``skip`` suppresses the write unless the value is
None, and ``raise`` applies strict validation.
"""
from collections.abc import Mapping

ROOT = 'sctidy'
SCHEMA_VERSION = '1.0'
SOURCES = 'sources'
DEFAULTS = 'defaults'
REDUCTIONS = 'reductions'
HISTORY = 'history'
ANALYSES = 'analyses'
SAMPLES = 'samples'
SPATIAL = 'spatial'
SPECIES = 'species'
CLUSTER_COLUMNS = 'cluster_columns'
SUBCLUSTER_ANNOTATION = 'subcluster_annotation'
WORKFLOWS = 'workflows'
IMPORT = 'import'
ANNOTATION = 'annotation'
MANUAL_ANNOTATION = 'manual_annotation'
PSEUDOBULK = 'pseudobulk'
SCTRANSFORM = 'sctransform'
MATURITY = 'maturity'
MATURITY_REFERENCE = 'maturity_reference'
REFERENCE = 'reference'
STATE_REFERENCE = 'state_reference'
AMBIENT_RNA = 'ambient_rna'
SUBCLUSTER = 'subcluster'
QC = 'qc'
GENE_QC = 'gene_qc'
QC_FLAGS = 'qc_flags'
QC_FILTER = 'qc_filter'
QC_FLAG_FILTER = 'qc_flag_filter'
FASTQ_WORKFLOW = 'fastq_workflow'
SCRUBLET = 'scrublet'
SCDBLFINDER = 'scdblfinder'
ASSAY = 'assay'
MODULE_SCORE = 'module_score'
DIMENSIONALITY = 'dimensionality'
FEATURE_ANNOTATION = 'feature_annotation'
SCANPY_WORKFLOW = 'scanpy_workflow'
SNN_CLUSTERING = 'snn_clustering'
CLUSTERING = 'clustering'
INTEGRATION = 'integration'
TRAJECTORY = 'trajectory'
TRAJECTORY_INPUT = 'trajectory_input'
SAMPLING = 'sampling'


def as_adata(data):
    """AnnData behind ``data`` (sctidy_object or AnnData), or None (e.g. a table)."""
    adata = getattr(data, 'adata', None)
    if hasattr(adata, 'uns'):
        return adata
    return data if hasattr(data, 'uns') else None


def _mapping(value, section, policy):
    """Return a mapping, or None to skip a write to a malformed record."""
    if isinstance(value, Mapping):
        return value
    if policy == 'raise':
        path = 'uns[sctidy]' if section is None else f'uns[sctidy][{section!r}]'
        raise ValueError(f'{path} must be a mapping')
    if policy == 'skip' and value is not None:
        return None
    return {}


def root(data, *, strict=False) -> Mapping:
    """Return the root by reference, treating malformed roots as empty unless strict."""
    uns = getattr(as_adata(data), 'uns', None)
    if not hasattr(uns, 'get'):
        return {}
    return _mapping(uns.get(ROOT, {}), None, 'raise' if strict else 'replace')


def section(data, key, *, strict=False) -> Mapping:
    """Return the section by reference; strict mode rejects malformed roots and sections."""
    value = root(data, strict=strict).get(key, {})
    return _mapping(value, key, 'raise' if strict else 'replace')


def field(data, key, *, section=None, default=None):
    """Read leniently, using default for missing fields but preserving explicit None."""
    record = root(data)
    if section is not None:
        record = record.get(section)
    return record.get(key, default) if isinstance(record, Mapping) else default


def string(data, key, *, section=None, default=None):
    """Read leniently, returning default for missing or non-string values."""
    value = field(data, key, section=section)
    return value if isinstance(value, str) else default


def _prepare(data, section, on_malformed):
    """Return the destination and detached root/target dicts, or skip."""
    adata = as_adata(data)
    if adata is None:
        raise TypeError('data must be a sctidy_object or AnnData')
    if on_malformed not in ('replace', 'skip', 'raise'):
        raise ValueError(f'unknown on_malformed policy {on_malformed!r}')
    record = _mapping(adata.uns.get(ROOT, {}), None, on_malformed)
    if record is None:
        return None
    new_root = dict(record)
    if section is None:
        return adata, new_root, new_root
    target = _mapping(record.get(section, {}), section, on_malformed)
    if target is None:
        return None
    new_root[section] = dict(target)
    return adata, new_root, new_root[section]


def set_field(data, key, value, *, section=None, on_malformed='replace') -> bool:
    """Set a field (including None) by copy-on-write; return True if written.

    ``on_malformed`` applies replace, skip or raise to the root and target section."""
    prepared = _prepare(data, section, on_malformed)
    if prepared is None:
        return False
    adata, record, target = prepared
    target[key] = value
    adata.uns[ROOT] = record
    return True


def drop_field(data, key, *, section=None, drop_empty_section=False, on_malformed='replace') -> bool:
    """Remove a field by copy-on-write; return False if absent or skipped.

    ``on_malformed`` applies replace, skip or raise to the root and target section."""
    prepared = _prepare(data, section, on_malformed)
    if prepared is None:
        return False
    adata, record, target = prepared
    if key not in target:
        return False
    del target[key]
    if section is not None and drop_empty_section and not target:
        del record[section]
    adata.uns[ROOT] = record
    return True


def update_root(data, values, *, overwrite=True, on_malformed='replace') -> bool:
    """Publish top-level values in one root copy, optionally filling only missing keys.

    ``on_malformed`` applies replace, skip or raise to the root. Return False
    if skipped or if there are no keys to write."""
    prepared = _prepare(data, None, on_malformed)
    if prepared is None:
        return False
    adata, record, _ = prepared
    if not overwrite:
        values = {key: value for key, value in values.items() if key not in record}
    if not values:
        return False
    record.update(values)
    adata.uns[ROOT] = record
    return True


def set_root(data, value) -> bool:
    """Restore ``uns[ROOT]`` wholesale to ``value`` (rollback; not copy-on-write).

    Used by history rollback to put the exact original mapping back."""
    adata = as_adata(data)
    if adata is None:
        raise TypeError('data must be a sctidy_object or AnnData')
    adata.uns[ROOT] = value
    return True


def remove_root(data) -> bool:
    """Delete ``uns[ROOT]`` entirely; return False if absent."""
    adata = as_adata(data)
    if adata is None:
        raise TypeError('data must be a sctidy_object or AnnData')
    if ROOT not in adata.uns:
        return False
    del adata.uns[ROOT]
    return True
