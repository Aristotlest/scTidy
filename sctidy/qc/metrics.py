"""Missing-aware per-cell QC for an explicitly selected counts source."""
from copy import deepcopy
import numbers
import warnings

import anndata as ad
import numpy as np
import pandas as pd

from sctidy.core._adata_utils import _counts
from sctidy.core.single_cell import _validate, _detach_target_metadata, _shared_copy
from sctidy._utils.tidy_table import _copy_metadata
from sctidy.core._adata_utils import _memory_only
from sctidy.core._api_utils import single_cell_only, qc_assay
from sctidy.core._species import DEFAULT_SPECIES, resolve_species
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy._utils.checks import _is_source_name as _source_name
from sctidy._utils.typing import Data

_SETS = ('mt', 'ribo', 'hb')
# Seurat-style obs names; the count columns carry the assay (RNA or Spatial).
_PCT = {'mt': 'pct_mt', 'ribo': 'pct_rb', 'hb': 'pct_hb'}


def _outputs(assay):
    return (f'nCount_{assay}', f'nFeature_{assay}', *(_PCT[k] for k in _SETS),
            *(_PCT[k] + '_unknown' for k in _SETS))


_GENE_OUTPUTS = ('gene_qc_n_cells_detected', 'gene_qc_pct_cells_detected',
                 'gene_qc_total_counts', 'gene_qc_mean_counts')


def _registry(a, source, overwrite):
    root = a.uns.get('sctidy', {})
    if not isinstance(root, dict):
        raise ValueError("uns['sctidy'] must be a dict")
    for key in ('sources', 'defaults', 'qc'):
        if key in root and not isinstance(root[key], dict):
            raise ValueError(f'sctidy {key} must be a dict')
    if 'schema_version' in root and root['schema_version'] != '1.0':
        raise ValueError("schema_version must be '1.0'")
    sources = root.get('sources', {})
    for name, entry in sources.items():
        if not _source_name(name) or not isinstance(entry, dict):
            raise ValueError('invalid source registration')
        if 'kind' in entry and (not isinstance(entry['kind'], str) or not entry['kind'].strip()):
            raise ValueError('source kind must be a nonblank string')
    defaults = root.get('defaults', {})
    if 'source' in defaults and not _source_name(defaults['source']):
        raise ValueError('invalid default source')
    kind = sources.get(source, {}).get('kind', 'unknown')
    if kind not in ('counts', 'unknown'):
        raise ValueError('selected source is declared non-counts; counts required')
    if not overwrite and ('qc' in root or any(c in a.obs for c in _outputs(qc_assay(a)))):
        raise ValueError('QC output exists; use overwrite=True')
    return root, kind


def _gene_registry(a, source, overwrite):
    """Validate the shared registry but only the gene-QC output namespace."""
    root = a.uns.get('sctidy', {})
    if not isinstance(root, dict):
        raise ValueError("uns['sctidy'] must be a dict")
    for key in ('sources', 'defaults', 'qc', 'gene_qc'):
        if key in root and not isinstance(root[key], dict):
            raise ValueError(f'sctidy {key} must be a dict')
    if 'schema_version' in root and root['schema_version'] != '1.0':
        raise ValueError("schema_version must be '1.0'")
    for name, entry in root.get('sources', {}).items():
        if not _source_name(name) or not isinstance(entry, dict):
            raise ValueError('invalid source registration')
        if 'kind' in entry and (not isinstance(entry['kind'], str) or not entry['kind'].strip()):
            raise ValueError('source kind must be a nonblank string')
    defaults = root.get('defaults', {})
    if 'source' in defaults and not _source_name(defaults['source']):
        raise ValueError('invalid default source')
    kind = root.get('sources', {}).get(source, {}).get('kind', 'unknown')
    if kind not in ('counts', 'unknown'):
        raise ValueError('selected source is declared non-counts; counts required')
    if not overwrite and ('gene_qc' in root or any(c in a.var for c in _GENE_OUTPUTS)):
        raise ValueError('gene QC output exists; use overwrite=True')
    return root, kind


def _flag_masks(var, key):
    column = 'qc_' + key
    if column not in var:
        raise ValueError(f'{column} missing in selected source var; annotate that feature axis first')
    member = np.zeros(len(var), dtype=bool)
    unknown = np.zeros(len(var), dtype=bool)
    for i, value in enumerate(var[column]):
        if not pd.api.types.is_scalar(value):
            raise ValueError(f'{column} must contain bool or numeric 0/1/NA')
        if isinstance(value, (complex, np.complexfloating, str, bytes)):
            raise ValueError(f'{column} must contain bool or numeric 0/1/NA')
        if pd.isna(value):
            unknown[i] = True
        elif isinstance(value, (numbers.Real, bool, np.bool_)) and value in (0, 1):
            member[i] = bool(value)
        else:
            raise ValueError(f'{column} must contain bool or numeric 0/1/NA')
    return member, unknown


@single_threaded
@single_cell_only
def calculate_qc(data: Data, *, source=None, overwrite=False, inplace=False) -> Data:
    """Write eight obs metrics and latest qc config; preserve missing flag semantics.

    Columns: ``nCount_<assay>``, ``nFeature_<assay>``, ``pct_mt``, ``pct_rb``,
    ``pct_hb`` and ``pct_<set>_unknown``. ``<assay>`` is ``Spatial`` when
    ``uns['sctidy']['assay'] == 'Spatial'`` (spatial readers), otherwise ``RNA``.

    Percentages use 0–100. Partial annotations give confirmed-member lower
    bounds plus unknown-count percentages; zero-total percentages are NaN.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` (in memory; not backed). The return type matches the
        input.
    source : default None
        Counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``. Must hold finite nonnegative
        integers; a source registered as non-counts is rejected, and an unregistered (unknown
        provenance) source triggers a ``UserWarning``. ``raw`` may have its own feature axis and
        its own flag columns. ``None`` picks the source registered as raw counts in
        ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only counts source
        (the object default from ``set_default_source`` chooses among several); it raises when
        there is none.
    overwrite : default False
        Python bool. Must be ``True`` when any output column or an existing ``uns['sctidy']['qc']``
        record is present.
    inplace : default False
        Python bool. ``False`` returns an independent copy; ``True`` writes into the input and
        returns it (views are rejected).

    Returns
    -------
    Same type as ``data`` (``AnnData`` or ``sctidy_object``) with the QC columns and record added.

    Examples
    --------
    >>> from sctidy.qc.metrics import calculate_qc
    >>> adata = calculate_qc(adata, source='layer:counts')
    """
    from sctidy.core.tidy_object import sctidy_object
    for name, value in (('overwrite', overwrite), ('inplace', inplace)):
        if type(value) is not bool:
            raise TypeError(f'{name} must be Python bool')
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(data, source, COUNTS)
    if not _source_name(source):
        raise ValueError('source must be X, layer:<key>, or raw')
    wrapper = isinstance(data, sctidy_object)
    a = data.adata if wrapper else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _memory_only(a)
    if inplace and a.is_view:
        raise ValueError('view inplace writes rejected; use inplace=False')
    _validate(a)
    root, kind = _registry(a, source, overwrite)
    if a.n_obs == 0:
        raise ValueError('cell axis is empty')
    counts, var = _counts(a, source)
    if counts.shape[1] == 0:
        raise ValueError('selected source feature axis is empty')
    if counts.shape != (a.n_obs, len(var)):
        raise ValueError('source shape does not match cell and feature axes')
    for frame in (a.obs, a.var, var):
        if any(not c.strip() for c in frame.columns):
            raise ValueError('column names must be nonblank strings')
    masks = {key: _flag_masks(var, key) for key in _SETS}
    counts.sum_duplicates()
    counts.eliminate_zeros()
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.int64)
    assay = qc_assay(a)
    outputs = _outputs(assay)
    metrics = {outputs[0]: totals, outputs[1]: np.diff(counts.indptr).astype(np.int64)}
    sets = {}
    for key, (member, unknown) in masks.items():
        for suffix, mask in (('', member), ('_unknown', unknown)):
            numerator = np.asarray(counts[:, mask].sum(axis=1)).ravel()
            pct = np.full(a.n_obs, np.nan, dtype=np.float64)
            if suffix or not unknown.all():
                np.divide(numerator.astype(np.float64) * 100., totals, out=pct, where=totals != 0)
            metrics[_PCT[key] + suffix] = pct
        sets[key] = {'flag_column': 'qc_' + key, 'known_features': int((~unknown).sum()),
                     'unknown_features': int(unknown.sum()), 'member_features': int(member.sum())}
    record = {
        'source': source, 'declared_kind': kind, 'metric_version': '1.0', 'sets': sets,
        'assay': assay,
        'nCount_formula': 'sum(counts)', 'nFeature_formula': 'sum(counts > 0)',
        'percent_formula': f'100 * sum(counts[flag == 1]) / nCount_{assay}',
        'unknown_percent_formula': f'100 * sum(counts[isNA(flag)]) / nCount_{assay}',
        'partial_interpretation': 'Confirmed-member percentage is a lower bound when flags are partially unknown.',
        'undefined': 'All percentages NA for zero total; confirmed percentage NA for all-NA flags.',
    }
    obs = a.obs.copy(deep=True) if inplace else _copy_metadata(a.obs)
    for column in outputs:
        obs[column] = metrics[column]
    target = a if inplace else _shared_copy(a)          # matrices shared read-only
    if not inplace:
        _detach_target_metadata(target)
    new_root = dict(root) if inplace else deepcopy(target.uns.get('sctidy', {}))
    new_root['qc'] = record
    if kind == 'unknown':
        warnings.warn('Selected source provenance is unknown; numeric checks do not prove raw counts.',
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    target.obs = obs
    target.uns['sctidy'] = new_root
    if inplace:
        return data
    return sctidy_object(target, validate=False) if wrapper else target


@single_threaded
def calculate_gene_qc(data: Data, *, source=None, overwrite=False, inplace=False) -> Data:
    """Write per-feature detection/count summaries without filtering features.

    Counts are read from the explicit source; X/layers/raw are never rewritten and
    no feature is removed. Zero-total features are valid zeros (not NA). The source
    feature axis must exactly match the main var axis, so a differently indexed
    raw axis is rejected instead of being silently mislabelled.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` (in memory). The return type matches the input.
    source : default None
        Counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``. Its feature axis must exactly match
        the main ``var`` axis (a differently indexed ``raw`` is rejected). Non-counts registrations
        are rejected; unknown provenance warns. ``None`` picks the source registered as raw counts
        in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only counts
        source (the object default from ``set_default_source`` chooses among several); it raises
        when there is none.
    overwrite : default False
        Python bool. Must be ``True`` when any output column or an existing ``gene_qc`` record is
        present.
    inplace : default False
        Python bool. ``False`` returns an independent copy; ``True`` writes into the input and
        returns it (views are rejected).

    Returns
    -------
    Same type as ``data`` with the four ``gene_qc_*`` var columns and record added.

    Examples
    --------
    >>> from sctidy.qc.metrics import calculate_gene_qc
    >>> adata = calculate_gene_qc(adata, source='layer:counts')
    """
    from sctidy.core.tidy_object import sctidy_object
    for name, value in (('overwrite', overwrite), ('inplace', inplace)):
        if type(value) is not bool:
            raise TypeError(f'{name} must be Python bool')
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(data, source, COUNTS)
    if not _source_name(source):
        raise ValueError('source must be X, layer:<key>, or raw')
    wrapper = isinstance(data, sctidy_object)
    a = data.adata if wrapper else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _memory_only(a)
    if inplace and a.is_view:
        raise ValueError('view inplace writes rejected; use inplace=False')
    _validate(a)
    root, kind = _gene_registry(a, source, overwrite)
    if a.n_obs == 0:
        raise ValueError('cell axis is empty')
    counts, var = _counts(a, source)
    if not var.index.equals(a.var_names):
        raise ValueError('source feature axis must exactly match main var; differently indexed raw is not relabelled')
    if counts.shape[1] == 0:
        raise ValueError('selected source feature axis is empty')
    if counts.shape != (a.n_obs, len(var)):
        raise ValueError('source shape does not match cell and feature axes')
    for frame in (a.obs, a.var, var):
        if not frame.columns.is_unique or any(not c.strip() for c in frame.columns):
            raise ValueError('column names must be unique nonblank strings')
    counts.sum_duplicates()
    counts.eliminate_zeros()
    csc = counts.tocsc()
    detected = np.diff(csc.indptr).astype(np.int64)
    totals = np.asarray(counts.sum(axis=0)).ravel().astype(np.int64)
    pct = detected.astype(np.float64) * 100. / a.n_obs
    mean = totals.astype(np.float64) / a.n_obs
    record = {
        'source': source, 'declared_kind': kind, 'metric_version': '1.0',
        'n_cells': int(a.n_obs), 'n_features': int(a.n_vars),
        'n_zero_total_features': int((totals == 0).sum()),
        'detection_formula': 'sum(counts > 0) per feature',
        'percent_formula': '100 * detected_cells / n_cells',
        'mean_formula': 'feature_total_counts / n_cells',
        'zero_total': 'Zero is a valid observed zero, not NA; no feature is removed.',
    }
    var_new = a.var.copy(deep=True) if inplace else _copy_metadata(a.var)
    var_new['gene_qc_n_cells_detected'] = detected
    var_new['gene_qc_pct_cells_detected'] = pct
    var_new['gene_qc_total_counts'] = totals
    var_new['gene_qc_mean_counts'] = mean
    target = a if inplace else _shared_copy(a)          # matrices shared read-only
    if not inplace:
        _detach_target_metadata(target)
        target.obs = _copy_metadata(a.obs)
    new_root = dict(root) if inplace else deepcopy(target.uns.get('sctidy', {}))
    new_root['gene_qc'] = record
    if kind == 'unknown':
        warnings.warn('Selected source provenance is unknown; numeric checks do not prove raw counts.',
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    target.var = var_new
    target.uns['sctidy'] = new_root
    if inplace:
        return data
    return sctidy_object(target, validate=False) if wrapper else target


def _copy_qc_metadata(value):
    """Detach nested metadata with the established repository helper."""
    from sctidy.core._adata_utils import _copy_uns
    return _copy_uns(value)


@single_threaded
@single_cell_only
def calculate_qc_metrics(data: Data, *, source=None, overwrite=False, inplace=False) -> Data:
    """Compose cell- and gene-level QC without changing counts or filtering.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` (in memory; not bulk).
    source : default None
        Counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``; must satisfy the requirements of
        both ``calculate_qc`` and ``calculate_gene_qc`` (feature axis identical to main ``var``).
        ``None`` picks the source registered as raw counts in ``uns['sctidy']['sources']``:
        ``'layer:counts'``, else ``X``, else the only counts source (the object default from
        ``set_default_source`` chooses among several); it raises when there is none.
    overwrite : default False
        Python bool. Must be ``True`` if either the cell-level or gene-level outputs already exist.
    inplace : default False
        Python bool. ``True`` writes the obs/var columns and both records into the input and
        returns it.

    Returns
    -------
    Same type as ``data`` with both cell-level and gene-level QC outputs.

    Examples
    --------
    >>> from sctidy.qc.metrics import calculate_qc_metrics
    >>> adata = calculate_qc_metrics(adata, source='layer:counts')
    """
    from sctidy.core.tidy_object import sctidy_object
    for name, value in (('overwrite', overwrite), ('inplace', inplace)):
        if type(value) is not bool:
            raise TypeError(f'{name} must be Python bool')
    wrapper = isinstance(data, sctidy_object)
    a = data.adata if wrapper else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _memory_only(a)
    if inplace and a.is_view:
        raise ValueError('view inplace writes rejected; use inplace=False')
    _validate(a)
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(a, source, COUNTS)
    _registry(a, source, overwrite)
    _gene_registry(a, source, overwrite)

    # AnnData.copy does not recursively isolate arbitrary nested pandas payloads.
    isolated = a.copy()
    isolated.obs = _copy_metadata(a.obs)
    isolated.var = _copy_metadata(a.var)
    _detach_target_metadata(isolated)
    isolated.uns = _copy_qc_metadata(a.uns)
    for key, value in a.varm.items():
        if isinstance(value, pd.DataFrame):
            isolated.varm[key] = _copy_metadata(value)

    # Each child retains its own validation and calculation path on this candidate.
    candidate = calculate_qc(isolated, source=source, overwrite=overwrite, inplace=True)
    candidate = calculate_gene_qc(candidate, source=source, overwrite=overwrite, inplace=True)
    result = candidate
    # Only output columns and the two child records are committed in place.
    obs, var = a.obs.copy(deep=True), a.var.copy(deep=True)
    for column in _outputs(qc_assay(a)):
        obs[column] = result.obs[column]
    for column in _GENE_OUTPUTS:
        var[column] = result.var[column]
    root = result.uns['sctidy']
    uns = dict(a.uns)
    uns['sctidy'] = root
    updates = (obs, var, uns)

    if not inplace:
        if wrapper:
            return sctidy_object(result, validate=False)
        return result

    root = a.uns.get('sctidy', {})
    new_root = dict(root)
    new_root['qc'] = result.uns['sctidy']['qc']
    new_root['gene_qc'] = result.uns['sctidy']['gene_qc']
    uns = dict(a.uns)
    uns['sctidy'] = new_root
    updates = (obs, var, uns)

    # Keep original slot objects so even a late AnnData setter failure is reversible.
    names = ('obs', 'var', 'uns')
    originals = tuple(getattr(a, name) for name in names)
    try:
        for name, value in zip(names, updates):
            setattr(a, name, value)
    except BaseException:
        # Restore AnnData's owned backing slots directly: a failing setter may
        # also reject restoration, or may raise after it has assigned its value.
        for name, original in zip(names, originals):
            a.__dict__['_' + name] = original
        raise
    return data


@sctidy_io
@single_threaded
@single_cell_only
def preview_qc(data, *, method='mad', thresholds=None, qc_columns=None,
               batch_column=None, n_mads=4, directions=None, log_columns=None,
               min_cells=3, missing='drop', min_diff='auto'):
    """Return a read-only QC report using exactly the filtering decision engine.

    Reads explicit obs metrics only; no expression source or scale is inferred.
    Small/all-missing batches retain filter_qc's explicit min_cells error policy.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` with QC metrics already in ``obs``.
    method : default 'mad'
        ``'mad'`` (per-batch median absolute deviation bounds) or ``'fixed'`` (explicit
        thresholds).
    thresholds : default None
        For ``method='fixed'``: nonempty dict ``{metric: (lower, upper)}`` with finite bounds or
        ``None`` for an open side (at least one bound). Must be ``None`` for ``'mad'``.
    qc_columns : default None
        For ``'mad'``: obs metric columns to evaluate. ``None`` uses ``nFeature_RNA``,
        ``nCount_RNA`` and ``pct_mt``, or for spatial spots (``uns['sctidy']['assay'] ==
        'Spatial'``) only ``nFeature_Spatial`` and ``nCount_Spatial`` (no ``pct_mt`` unless
        listed). Must be ``None`` for ``'fixed'``.
    batch_column : default None
        Obs column whose values define batches for per-batch MAD bounds (nonmissing strings or
        numbers of one kind). ``None`` treats all cells as one batch.
    n_mads : default 4
        Finite positive number of scaled MADs (MAD x 1.4826) from the median.
    directions : default None
        For ``'mad'``: one of ``'both'``, ``'lower'``, ``'higher'``, either as a single string or
        as a dict covering exactly the selected metrics. ``None`` uses ``'both'`` for count metrics
        and ``'higher'`` for others.
    log_columns : default None
        For ``'mad'``: subset of metrics evaluated on the ``log10(x + 1)`` scale. ``None`` uses the
        count metrics among the selected ones.
    min_cells : default 3
        Integer >= 1: minimum number of non-missing values per batch and metric for MAD bounds;
        fewer raises an error.
    missing : default 'drop'
        Handling of missing metric values: ``'drop'`` (cell is removed), ``'keep'`` (cell kept
        unless it is an outlier on another metric) or ``'error'`` (raise).
    min_diff : default 'auto'
        MAD method only. Minimum distance of a MAD bound from the batch median, on the evaluation
        scale (scuttle ``isOutlier(min.diff)``). ``'auto'`` sets 1 percentage point for ``pct_mt``
        when it is selected: in single-nucleus data most nuclei have ``pct_mt`` near 0, so the
        plain MAD upper bound collapses to about 0 and removes many nuclei. ``None`` keeps the
        plain MAD bounds (scuttle default); a dict ``{metric: value}`` (finite, >= 0) sets it per
        selected metric. Widened bounds are marked ``min_diff_applied`` in the audit thresholds and
        reported in one warning.

    Returns
    -------
    ``dict`` report with keys ``config`` (settings and counts before/kept/removed), ``thresholds``
    (DataFrame of per-batch, per-metric bounds on the evaluation and raw scales), ``cells``
    (per-cell DataFrame with metric values, lower/upper/missing flags, ``keep``, ``is_outlier``,
    ``has_missing``, ``reasons``) and ``summary`` (per-batch before/kept/removed counts).

    Examples
    --------
    >>> from sctidy.qc.metrics import preview_qc
    >>> qc_preview = preview_qc(adata, method='mad', batch_column='sample', n_mads=4)
    """
    from sctidy.qc.filtering import filter_qc
    return filter_qc(data, method=method, thresholds=thresholds, qc_columns=qc_columns,
                     batch_column=batch_column, n_mads=n_mads, directions=directions,
                     log_columns=log_columns, min_cells=min_cells, missing=missing,
                     overwrite=True, return_type='report', min_diff=min_diff)


_SYMBOL_COLUMNS = ('gene_name', 'gene_symbols', 'gene_symbol', 'feature_name')


def _qc_gene_names(var, mitochondrial_pattern):
    """Feature names the QC patterns are matched against.

    The patterns are gene-symbol patterns. When no feature ID matches the mitochondrial pattern
    (for example Ensembl IDs from ``read_sc_object`` on 10x output) and a symbol column does,
    the symbols are used; when neither matches, the percentages are 0 and a warning says so.
    """
    import re
    import warnings
    ids = var.index.astype(str)
    if any(re.search(mitochondrial_pattern, gene) for gene in ids):
        return ids
    for column in _SYMBOL_COLUMNS:
        if column in var:
            symbols = var[column].astype(str)
            if any(re.search(mitochondrial_pattern, gene) for gene in symbols):
                warnings.warn(f'add_qc_metrics: no feature ID matches {mitochondrial_pattern!r}; '
                              f'the QC patterns are matched against the gene symbols in '
                              f'var[{column!r}]', UserWarning, stacklevel=3)
                return pd.Index(symbols)
    warnings.warn(f'add_qc_metrics: no feature matches {mitochondrial_pattern!r}, so the '
                  'mitochondrial percentage is 0 for every cell; check species and that the '
                  'feature names are gene symbols', UserWarning, stacklevel=3)
    return ids


@single_threaded
@single_cell_only
def add_qc_metrics(data, *, source=None, species=DEFAULT_SPECIES,
                           mitochondrial_column='pct_mt', hemoglobin_column='pct_hb',
                           ribosomal_column='pct_rb', preserve_existing_mitochondrial=False,
                           overwrite=True, inplace=False):
    """Compute the R helper's species-pattern percentages on explicit counts.

    This separate entry matches R's patterns against the feature IDs (``var_names``);
    calculate_qc continues to use annotated feature flags and retains its missing-annotation
    semantics. When no feature ID matches the mitochondrial pattern (Ensembl IDs, as
    ``read_sc_object`` gives for 10x output) and a gene-symbol column (``gene_name``,
    ``gene_symbols``, ``gene_symbol`` or ``feature_name``) does, the patterns are matched against
    the symbols, with a UserWarning; when nothing matches, the percentages are 0 with a warning.
    ``species`` is 'human' (``^MT-``, ``^HB[^P]``, ``^RP[SL]``; default) or
    'mouse' (``^mt-``, ``^Hb[^p]``, ``^Rp[sl]``). When omitted, mouse-like
    feature names emit a UserWarning; the species is never switched.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object``. The return type matches the input.
    source : default None
        Counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite nonnegative integer
        values. ``None`` picks the source registered as raw counts in ``uns['sctidy']['sources']``:
        ``'layer:counts'``, else ``X``, else the only counts source (the object default from
        ``set_default_source`` chooses among several); it raises when there is none.
    species : default DEFAULT_SPECIES
        ``'human'`` or ``'mouse'``; selects the gene-name patterns. When omitted, human is used and
        a ``UserWarning`` is emitted if feature names look mouse-like (the species is never
        switched automatically).
    mitochondrial_column : default 'pct_mt'
        Obs column for the mitochondrial percentage. Output column names must be unique and cannot
        be ``obs_id``.
    hemoglobin_column : default 'pct_hb'
        Obs column for the haemoglobin percentage.
    ribosomal_column : default 'pct_rb'
        Obs column for the ribosomal percentage.
    preserve_existing_mitochondrial : default False
        Python bool. When ``True`` and ``mitochondrial_column`` already exists, that column is kept
        and only the other two are computed (the existing values must already be percentages).
    overwrite : default True
        Python bool. When ``False``, an error is raised if any column that would be written already
        exists. Output columns can never replace the active identity column.
    inplace : default False
        Python bool. ``True`` replaces the input's ``obs`` and returns the input.

    Returns
    -------
    Same type as ``data`` with the percentage columns added to ``obs``.

    Examples
    --------
    >>> from sctidy.qc.metrics import add_qc_metrics
    >>> adata = add_qc_metrics(adata, source='layer:counts', species='human')
    """
    import re
    from sctidy.core._adata_utils import _native_adata as _native, _candidate
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.core.single_cell import _ids
    for name, value in (('overwrite', overwrite), ('inplace', inplace),
                        ('preserve_existing_mitochondrial', preserve_existing_mitochondrial)):
        if type(value) is not bool:
            raise TypeError(f'{name} must be Python bool')
    species = resolve_species(species, lambda: _native(data).var_names,
                              caller='add_qc_metrics')
    columns = _ids([mitochondrial_column, hemoglobin_column, ribosomal_column], 'QC columns')
    if 'obs_id' in columns:
        raise ValueError('QC columns cannot overwrite obs_id')
    a = _native(data)
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(a, source, COUNTS)
    if inplace and a.is_view:
        raise ValueError('inplace view writes are unsupported')
    preserve = preserve_existing_mitochondrial and mitochondrial_column in a.obs
    targets = list(columns[1:]) if preserve else list(columns)
    if not overwrite and any(c in a.obs for c in targets):
        raise ValueError('QC metric columns already exist; use overwrite=True')
    from sctidy.core.tidy_object import _record, _mapping
    if _mapping(_record(a), 'defaults').get('idents') in targets:
        raise ValueError('QC output cannot overwrite active identities')
    counts, var = _counts(a, source)
    patterns = ('^MT-', '^HB[^P]', '^RP[SL]') if species == 'human' else ('^mt-', '^Hb[^p]', '^Rp[sl]')
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(float)
    names = _qc_gene_names(var, patterns[0])
    metrics = {}
    for column, pattern in zip(columns, patterns):
        if column not in targets:
            continue
        mask = np.array([bool(re.search(pattern, gene)) for gene in names])
        numerator = np.asarray(counts[:, mask].sum(axis=1)).ravel().astype(float)
        value = np.full(a.n_obs, np.nan)
        np.divide(100. * numerator, totals, out=value, where=totals != 0)
        metrics[column] = value
    candidate = _candidate(a)
    for column, values in metrics.items():
        candidate.obs[column] = values
    if inplace:
        a.obs = candidate.obs
        return data
    return sctidy_object(candidate) if isinstance(data, sctidy_object) else candidate
