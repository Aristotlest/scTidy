"""Read-only, issue-only checks for an explicitly selected raw-count source."""
from collections.abc import Mapping

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.core._threads import single_threaded
from sctidy.core import _registry
from sctidy._utils.checks import _is_source_name as _source_name


def _string(value, name, optional=True):
    if value is None and optional:
        return
    if not isinstance(value, str):
        raise TypeError(f'{name} must be a string' + (' or None' if optional else ''))
    if not value.strip():
        raise ValueError(f'{name} must be nonempty and nonblank')


def _axis(index, label, issue):
    if not len(index):
        issue('error', f'{label}.empty', f'{label} axis is empty', 0)
    bad = sum(not isinstance(x, str) or not x.strip() for x in index)
    if bad:
        issue('error', f'{label}.ids', f'{label} IDs must be nonmissing nonblank strings', bad)
    dup = int(index.duplicated(keep=False).sum())
    if dup:
        issue('error', f'{label}.unique', f'{label} IDs are duplicated (all duplicate occurrences)', dup)


def _columns(frame, label, issue):
    bad = sum(not isinstance(x, str) or not x.strip() for x in frame.columns)
    if bad:
        issue('error', f'{label}.columns', f'{label} column names must be nonblank strings', bad)
    dup = int(frame.columns.duplicated(keep=False).sum())
    if dup:
        issue('error', f'{label}.columns_unique', f'{label} column names are duplicated (all occurrences)', dup)


def _annotation(frame, column, label, strings, issue):
    if column not in frame.columns:
        issue('error', f'{label}.missing', f'{label} column {column!r} is absent')
        return
    values = frame[column]
    if not isinstance(values, pd.Series):
        issue('error', f'{label}.ambiguous', f'{label} column {column!r} is not unique')
        return
    bad = 0
    for value in values:
        if not pd.api.types.is_scalar(value):
            bad += 1
        elif pd.isna(value):
            bad += 1
        elif isinstance(value, str):
            bad += not bool(value.strip())
        elif strings:
            bad += 1
    if bad:
        issue('error', f'{label}.values', f'{label} column {column!r} has missing, blank or invalid values', int(bad))


def _values(values, label, issue):
    if values.dtype.kind not in 'iuf':
        issue('error', 'counts.dtype', f'{label} must contain real numeric non-bool, non-complex values')
        return False
    finite = np.isfinite(values)
    tests = [('finite', ~finite, 'nonfinite'),
             ('nonnegative', finite & (values < 0), 'negative'),
             ('integer', finite & (values != np.floor(values)), 'fractional')]
    valid = True
    for check, mask, reason in tests:
        n = int(np.count_nonzero(mask))
        if n:
            issue('error', f'counts.{check}', f'{label}: {n} {reason} entries (not affected cells)', n)
            valid = False
    return valid


def _matrix(matrix, shape, issue):
    if matrix is None:
        issue('error', 'source.matrix', 'Selected source has no matrix')
        return
    if not isinstance(matrix, np.ndarray) and not sparse.issparse(matrix):
        issue('error', 'source.unsupported', 'Only in-memory NumPy/SciPy sparse matrices are supported; lazy data are not computed')
        return
    if matrix.ndim != 2 or matrix.shape != shape:
        issue('error', 'source.shape', 'Selected matrix shape does not match observation and source feature axes')
        return
    if sparse.issparse(matrix):
        # Inspect fragments BEFORE coalescing; cancellation must not hide invalid counts.
        coo = matrix.copy().tocoo(copy=True)
        if _values(coo.data, 'Sparse stored', issue):
            csr = coo.tocsr(copy=True)
            csr.sum_duplicates()
            _values(csr.data, 'Sparse coalesced stored', issue)
    else:
        _values(matrix, 'Dense matrix', issue)


@single_threaded
def check_sc_input(data, *, source=None, sample_column=None, library_column=None,
                   gene_symbol_column=None, species=None, cell_calling='unknown'):
    """Return issues without mutating input, inferring provenance or computing QC.

    Caller contract errors raise TypeError/ValueError; data problems are rows.
    An empty table means no issues in the checks performed, not downstream readiness.

    Parameters
    ----------
    data : required
        ``sctidy_object`` or in-memory ``AnnData``.
    source : default None
        Source to check: ``'X'``, ``'layer:<name>'`` or ``'raw'``; ``None`` uses the registered
        default source (no counts discovery).
    sample_column : default None
        obs column holding sample identity; checked for missing/blank values. ``None`` adds an info
        row.
    library_column : default None
        obs column holding library/capture identity; checked like ``sample_column``. ``None`` adds
        an info row.
    gene_symbol_column : default None
        var column holding gene symbols; values must be non-blank strings. ``None`` adds an info
        row.
    species : default None
        ``'human'``, ``'mouse'`` or ``None`` (info row; no species inference).
    cell_calling : default 'unknown'
        Declared upstream cell calling: ``'unknown'`` (info row), ``'filtered'`` or
        ``'raw_droplets'`` (warning row).

    Returns
    -------
    ``pandas.DataFrame`` with columns ``severity`` (``'error'``, ``'warning'`` or ``'info'``),
    ``check``, ``message`` and ``n_affected`` (nullable integer). An empty table means no issues in
    the checks performed, not downstream readiness.

    Examples
    --------
    >>> from sctidy.io.input_checks import check_sc_input
    >>> issues = check_sc_input(obj, source='layer:counts', sample_column='sample', species='human', cell_calling='filtered')
    """
    from sctidy.core.tidy_object import sctidy_object
    for name, value in [('source', source), ('sample_column', sample_column),
                        ('library_column', library_column), ('gene_symbol_column', gene_symbol_column),
                        ('species', species)]:
        _string(value, name)
    _string(cell_calling, 'cell_calling', optional=False)
    if source is not None and not _source_name(source):
        raise ValueError("source must be X, layer:<name>, or raw")
    if species not in (None, 'human', 'mouse'):
        raise ValueError('species must be human, mouse or None')
    if cell_calling not in ('unknown', 'filtered', 'raw_droplets'):
        raise ValueError('cell_calling must be unknown, filtered or raw_droplets')
    a = data.adata if isinstance(data, sctidy_object) else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('expected native AnnData or sctidy_object')
    rows = []

    def issue(severity, check, message, n=None):
        rows.append((severity, check, message, n))

    _axis(a.obs_names, 'obs', issue)
    _columns(a.obs, 'obs', issue)
    root = a.uns.get(_registry.ROOT, {})
    if not isinstance(root, Mapping):
        issue('error', 'registry.type', f"uns[{_registry.ROOT!r}] must be a mapping")
        root = {}
    mappings = {}
    for key in (_registry.SOURCES, _registry.DEFAULTS):
        value = root.get(key, {})
        if not isinstance(value, Mapping):
            issue('error', f'registry.{key}', f'{_registry.ROOT} {key} must be a mapping')
            value = {}
        mappings[key] = value
    sources, defaults = mappings[_registry.SOURCES], mappings[_registry.DEFAULTS]
    default = defaults.get('source')
    if 'source' in defaults and not _source_name(default):
        issue('error', 'source.default', 'Registered default source is invalid')
    for name, entry in sources.items():
        if not _source_name(name):
            issue('error', 'registry.source_name', 'Registry contains an invalid source name')
        if not isinstance(entry, Mapping):
            issue('error', 'registry.entry', 'Source registration must be a mapping')
        elif 'kind' in entry and (not isinstance(entry['kind'], str) or not entry['kind'].strip()):
            issue('error', 'registry.kind', 'Source kind must be a nonblank string')
    selected = source if source is not None else (default if _source_name(default) else None)
    if selected is None:
        issue('error', 'source.missing', 'No valid default source; provide source explicitly (no counts discovery)')
    else:
        entry = sources.get(selected)
        kind = entry.get('kind') if isinstance(entry, Mapping) else None
        if kind is None or kind == 'unknown' or not isinstance(kind, str) or not kind.strip():
            issue('warning', 'source.provenance', 'Selected source provenance is unknown; integer values or counts names do not declare counts')
        elif kind != 'counts':
            issue('error', 'source.kind', 'Selected source is declared non-counts; raw counts are required')
    # Inspect feature annotations even when selection cannot be resolved.
    var = a.raw.var if selected == 'raw' and a.raw is not None else a.var
    _axis(var.index, 'feature', issue)
    _columns(var, 'var', issue)
    for column, label in ((sample_column, 'sample'), (library_column, 'library')):
        if column is None:
            text = ('Sample identity is undeclared; orig_ident, sample, library and donor are not interchangeable'
                    if label == 'sample' else 'Library/capture identity is undeclared; capture-based doublet checks need this information')
            issue('info', f'{label}.undeclared', text)
        else:
            _annotation(a.obs, column, label, False, issue)
    if species is None:
        issue('info', 'species.unknown', 'Species is unknown; no species inference is performed')
    if gene_symbol_column is None:
        issue('info', 'symbol.undeclared', 'Future QC needs explicit symbol annotation or explicit feature sets; var_names are not assumed SYMBOL')
    else:
        _annotation(var, gene_symbol_column, 'symbol', True, issue)
    if cell_calling == 'unknown':
        issue('info', 'cell_calling.unknown', 'Upstream cell calling is unknown; not inferred from names')
    elif cell_calling == 'raw_droplets':
        issue('warning', 'cell_calling.raw_droplets', 'Raw droplets declared; downstream QC cannot replace cell calling')
    # filtered is a caller declaration, not a verified success/status row.
    if a.isbacked:
        issue('error', 'source.backed', 'Backed AnnData is unsupported; no matrix read or load is performed')
    elif selected is not None:
        if selected == 'X':
            matrix = a.X
        elif selected == 'raw':
            matrix = a.raw.X if a.raw is not None else None
        else:
            matrix = a.layers.get(selected[6:])
        _matrix(matrix, (len(a.obs), len(var)), issue)
    result = pd.DataFrame(rows, columns=['severity', 'check', 'message', 'n_affected'])
    for column in ('severity', 'check', 'message'):
        result[column] = result[column].astype('object')
    result['n_affected'] = pd.array(result['n_affected'], dtype='Int64')
    return result
