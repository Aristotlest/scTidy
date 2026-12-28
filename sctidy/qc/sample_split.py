"""Independent sample lists; inherited integration is never reversed."""
import numbers
import re
import warnings

import numpy as np
import pandas as pd
from sctidy.core import _registry
from sctidy.core.single_cell import subset_by_ids, _shared_copy, _writable
from sctidy.core._adata_utils import _detach
from sctidy.core._adata_utils import _copy_uns
from sctidy.core._species import record_species, recorded_species, resolve_species
from sctidy.core._library import prune_library_record, record_library_column, recorded_library_column
from sctidy.core._artifacts import prune_artifact_records
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy._utils.typing import Data
from sctidy._utils.tidy_table import _duplicate_names


def _detach_split(child, source, positions):
    """Detach ordinary aligned metadata and restore attrs lost during slicing."""
    _detach(child)
    pairs = [(child.obsm, source.obsm, True), (child.varm, source.varm, False)]
    if child.raw is not None:
        pairs.append((child.raw.varm, source.raw.varm, False))
    for target, original, slice_rows in pairs:
        for key, value in list(target.items()):
            if isinstance(value, pd.DataFrame):
                source_frame = original[key]
                selected = source_frame.iloc[positions] if slice_rows else source_frame
                frame = _copy_uns(selected)
                # AnnData slicing may already have discarded these attrs.
                # Read the actual input, including when it is itself a view.
                frame.attrs = _copy_uns(source_frame.attrs)
                target[key] = frame
    return child


@single_threaded
def split_by_sample(data, *, sample_column=None, missing='error', keep_metadata_columns=None):
    """Return independent same-type children in first-observed sample order.

    ``keep_metadata_columns`` optionally restricts child.obs to the requested
    columns plus sample_column; it never infers or renames metadata.
    Only missing='error' is supported. Empty inputs, missing/blank labels,
    booleans and nonfinite/unsupported labels raise ValueError. Numeric types
    remain distinct (including integer versus float) without string coercion.
    Backed input is rejected; views produce memory copies. Inherited embeddings
    retain full-parent context; graphs and uns results require reassessment.
    No normalization, integration reversal, analysis, registry writes or IO.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object`` (views produce copies; empty input rejected).
    sample_column : default None
        Existing ``obs`` column of sample labels (nonblank strings or finite non-bool numbers;
        numeric types are kept distinct). ``None`` uses the default sample column
        (``uns['sctidy']['defaults']['sample']``, set by ``set_default_sample`` or on reading),
        else the only one of ``sample_id``, ``sample``, ``orig.ident``, ``orig_ident`` in ``obs``;
        it raises when there is none or several.
    missing : default 'error'
        Missing-label policy; only ``'error'`` is supported.
    keep_metadata_columns : default None
        Optional sequence of ``obs`` columns to keep in each child (plus ``sample_column``; must
        include the active identity column if set). ``None`` keeps all columns.

    Returns
    -------
    list of AnnData or ``sctidy_object`` children (same type as input), one per sample.

    Examples
    --------
    >>> from sctidy.qc.sample_split import split_by_sample
    >>> per_sample = split_by_sample(adata, sample_column='sample')
    """
    from sctidy.core._idents import resolve_sample_column
    sample_column = resolve_sample_column(data, sample_column, caller='split_by_sample')
    from sctidy.core.tidy_object import sctidy_object
    wrapped = isinstance(data, sctidy_object)
    a = data.adata if wrapped else data
    _writable(a, True)
    if not isinstance(sample_column, str) or sample_column not in a.obs:
        raise ValueError('sample_column must explicitly name an existing obs column')
    if not isinstance(missing, str) or missing != 'error':
        raise ValueError("only missing='error' is supported")
    if a.n_obs == 0:
        raise ValueError('cannot split empty input')
    if keep_metadata_columns is not None:
        from sctidy.core.single_cell import _ids
        if isinstance(keep_metadata_columns, str):
            raise ValueError('keep_metadata_columns must be a sequence')
        keep_metadata_columns = _ids(keep_metadata_columns, 'keep_metadata_columns').tolist()
        if not pd.Index(keep_metadata_columns).isin(a.obs.columns).all():
            raise ValueError('unknown keep_metadata_columns')
        keep_metadata_columns = list(dict.fromkeys([sample_column] + keep_metadata_columns))
        ident = _registry.section(a, _registry.DEFAULTS).get('idents')
        if ident is not None and ident not in keep_metadata_columns:
            raise ValueError('keep_metadata_columns must retain active identities')
    groups = {}
    for i, value in enumerate(a.obs[sample_column]):
        if not pd.api.types.is_scalar(value) or pd.isna(value):
            raise ValueError('sample labels must be nonmissing scalar labels')
        if isinstance(value, str):
            if not value.strip():
                raise ValueError('sample labels must be nonblank')
        elif (isinstance(value, (bool, np.bool_)) or
              not isinstance(value, numbers.Real) or not np.isfinite(value)):
            raise ValueError('sample labels must be strings or finite non-bool numbers')
        groups.setdefault((type(value), value), []).append(i)
    children = []
    # subset emits the same scientific warning per call; expose it once per split.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='subset inherits representations and induced graphs;', category=UserWarning)
        for positions in groups.values():
            child = _detach_split(subset_by_ids(a, obs_ids=a.obs_names[positions]), a, positions)
            if keep_metadata_columns is not None:
                # Preserve explicit identity while restricting metadata on request.
                drop = [c for c in child.obs.columns if c not in keep_metadata_columns]
                child.obs = child.obs.drop(columns=drop)
                prune_library_record(child)       # a dropped library column leaves no record
                prune_artifact_records(child)     # likewise a dropped pseudotime column
            children.append(sctidy_object(child) if wrapped else child)
    warnings.warn('split_by_sample inherits full-context integrated embeddings and induced graphs; '
                  'retained uns results require reassessment, not recomputation or inverse Harmony.',
                  UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    return children


_BARCODE_PATTERN = re.compile(r'(?:^|_)([ACGT]+-[0-9]+)$')
SEURAT_OUTPUT_COLUMNS = ('orig_ident', 'nCount_RNA', 'nFeature_RNA', 'pct_mt')


def _r_character(value, name):
    """R as.character for one scalar label; missing/blank labels raise."""
    if not pd.api.types.is_scalar(value) or pd.isna(value):
        raise ValueError(f'{name} contains missing values')
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f'{name} contains empty values')
        return value
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
            or not np.isfinite(value)):
        raise ValueError(f'{name} labels must be strings or finite non-bool numbers')
    if isinstance(value, numbers.Integral) or float(value).is_integer():
        return str(int(value))
    return format(float(value), '.15g')


def _renamed(data, new_names):
    """Copy with new obs_names; positional obsm/obsp/layers follow unchanged."""
    from sctidy.core.tidy_object import sctidy_object
    wrapped = isinstance(data, sctidy_object)
    a = data.adata if wrapped else data
    out = _shared_copy(a)               # matrices shared read-only
    out.obs_names = pd.Index(new_names, dtype=object)
    return sctidy_object(out) if wrapped else out


def _cell_names(a):
    names = pd.Index(a.obs_names)
    if (len(names) == 0 or names.hasnans or names.has_duplicates
            or not all(isinstance(x, str) and x for x in names)):
        raise ValueError('cell names must be non-empty, unique strings')
    return names.tolist()


@single_threaded
def rename_cells_to_barcode(data: Data) -> Data:
    """R rename_seurat_cells_to_barcode: keep the terminal ``[ACGT]+-[0-9]+``.

    Matches ``(?:^|_)([ACGT]+-[0-9]+)$`` (CC_2_AAACGAATCGGCTCTT-1 ->
    AAACGAATCGGCTCTT-1). Unmatched names or duplicated extracted barcodes
    raise; no cells are removed. Returns a renamed copy (never mutates).

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` with unique nonempty string cell names.

    Returns
    -------
    renamed copy of the input (same type).

    Examples
    --------
    >>> from sctidy.qc.sample_split import rename_cells_to_barcode
    >>> renamed = rename_cells_to_barcode(adata)
    """
    from sctidy.core.tidy_object import sctidy_object
    a = data.adata if isinstance(data, sctidy_object) else data
    _writable(a, True)
    old = _cell_names(a)
    found = [_BARCODE_PATTERN.search(x) for x in old]
    unmatched = [x for x, m in zip(old, found) if m is None]
    if unmatched:
        raise ValueError(f'cannot extract a terminal barcode from {len(unmatched)} cell name(s). '
                         f'Examples: {", ".join(unmatched[:5])}')
    new = pd.Series([m.group(1) for m in found])
    dup = new.duplicated(keep=False).to_numpy()
    if dup.any():
        examples = [f'{o} -> {n}' for o, n, d in zip(old, new, dup) if d][:5]
        raise ValueError(f'extracted barcodes are duplicated across {int(dup.sum())} cells '
                         f'({new[dup].nunique()} barcode(s)). Examples: {", ".join(examples)}. '
                         'Split by sample before renaming; no cells were removed.')
    return _renamed(data, new.tolist())


@single_threaded
def remove_cell_prefix(data: Data, *, prefix=None, identity_column='sample_id') -> Data:
    """R remove_seurat_cell_prefix: strip a sample prefix from cell names.

    With ``prefix=None`` each cell drops ``^<its identity label>_+``; otherwise
    every cell drops ``^<prefix>_*``. Labels are matched literally. Duplicated
    results raise. Returns a renamed copy (never mutates).

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` with unique nonempty string cell names.
    prefix : default None
        Prefix removed from every cell as ``^<prefix>_*``. ``None`` removes, per cell, its own
        ``identity_column`` label followed by one or more underscores (``^<label>_+``).
    identity_column : default 'sample_id'
        Existing ``obs`` column whose labels are used when ``prefix=None`` (must name an existing
        column in either case).

    Returns
    -------
    renamed copy of the input (same type).

    Examples
    --------
    >>> from sctidy.qc.sample_split import remove_cell_prefix
    >>> renamed = remove_cell_prefix(adata, identity_column='sample')
    """
    from sctidy.core.tidy_object import sctidy_object
    a = data.adata if isinstance(data, sctidy_object) else data
    _writable(a, True)
    if not isinstance(identity_column, str) or identity_column not in a.obs:
        raise ValueError('identity_column must name an existing obs column')
    old = _cell_names(a)
    if prefix is None:
        labels = [_r_character(v, identity_column) for v in a.obs[identity_column].astype(object)]
        patterns = [re.escape(x) + '_+' for x in labels]
    else:
        prefix = _r_character(prefix, 'prefix') if not isinstance(prefix, str) else prefix
        patterns = [re.escape(prefix) + '_*'] * len(old)
    new = [re.sub('^' + pat, '', name, count=1) for pat, name in zip(patterns, old)]
    if len(set(new)) != len(new) or not all(new):
        raise ValueError('removing cell prefixes would create duplicated or empty cell names')
    return _renamed(data, new)


_R_QC_COLUMNS = ('nFeature_RNA', 'nCount_RNA', 'pct_mt')


@sctidy_io
@single_threaded
def split_by_ident(data, *, source=None, identity_column='sample_id', species=None,
                   keep_metadata_columns=None, preserve_existing_mitochondrial=False,
                   run_qc=False, qc_columns=_R_QC_COLUMNS, n_mads=4,
                   directions=('both', 'both', 'higher'), log_columns=('nFeature_RNA', 'nCount_RNA'),
                   return_qc_report=False, min_diff='auto'):
    """R split_seurat_by_ident composition on AnnData.

    For each label of ``identity_column`` (R ``as.character``; first-appearance
    order): subset, rename cells to their terminal barcode, compute
    pct_mt/pct_hb/pct_rb with ``sc_qc.add_qc_metrics`` on ``source``
    counts, set ``sample``, then crop obs to orig_ident, nCount_RNA,
    nFeature_RNA, pct_mt plus ``keep_metadata_columns`` (as R does, ``sample``
    and pct_hb/pct_rb survive only when explicitly kept). Returns a dict
    ``{sample_id: child}``. Percentages use the source counts' totals, whereas
    Seurat divides by the stored nCount_<assay>; both agree when nCount is current.
    run_qc=True applies R run_qc_report's filter to each sample (no batch
    column): ``sc_qc_filter.filter_qc`` MAD bounds (scuttle isOutlier semantics,
    log10(x+1) for log_columns, inclusive bounds, missing metric -> removed,
    min_cells=1), before the metadata crop as in R; a sample left empty raises.
    Plots, preview printing and saving of the R report are not composed.
    return_qc_report=True returns ``{'objects': {...}, 'qc_reports': {...}}``
    (reports None without run_qc), else the children dict.
    Inherited embeddings and graphs keep full-parent context.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``; ``obs`` must hold the Seurat columns ``orig_ident``,
        ``nCount_RNA`` and ``nFeature_RNA`` (objects read from Seurat files have them; a merge from
        ``run_samples_integration`` does not).
    source : default None
        Count source for the QC percentages: ``'X'``, ``'layer:<key>'`` or ``'raw'``. ``None``
        picks the source registered as raw counts in ``uns['sctidy']['sources']``:
        ``'layer:counts'``, else ``X``, else the only counts source (the object default from
        ``set_default_source`` chooses among several); it raises when there is none.
    identity_column : default 'sample_id'
        Existing ``obs`` column whose labels (R ``as.character``) define the split.
    species : default None
        ``'human'`` (``^MT-``, ``^HB[^P]``, ``^RP[SL]``) or ``'mouse'`` (``^mt-``, ``^Hb[^p]``,
        ``^Rp[sl]``); ``None`` uses the species recorded on the object (or its Ensembl gene IDs)
        and raises when it is unknown.
    keep_metadata_columns : default None
        Optional sequence of extra ``obs`` columns kept after the crop (e.g. ``sample``,
        ``pct_hb``, ``pct_rb``); must include the active identity column if set.
    preserve_existing_mitochondrial : default False
        Bool; ``True`` keeps an existing ``pct_mt`` column instead of recomputing it.
    run_qc : default False
        Bool; ``True`` applies ``sc_qc_filter.filter_qc`` MAD filtering to each sample before the
        crop; a sample left empty raises.
    qc_columns : default _R_QC_COLUMNS
        Nonempty unique sequence of ``obs`` metrics filtered when ``run_qc=True``; default
        ``('nFeature_RNA', 'nCount_RNA', 'pct_mt')``.
    n_mads : default 4
        Number of MADs for the QC bounds (used when ``run_qc=True``).
    directions : default ('both', 'both', 'higher')
        Per-metric outlier direction (``'both'``, ``'lower'`` or ``'higher'``), length 1 (recycled)
        or ``len(qc_columns)``.
    log_columns : default ('nFeature_RNA', 'nCount_RNA')
        Metrics transformed with log10(x + 1) before MAD bounds.
    return_qc_report : default False
        Bool; ``True`` returns both objects and per-sample QC reports.
    min_diff : default 'auto'
        Used when ``run_qc=True``. Minimum distance of a MAD bound from the batch median, on the
        evaluation scale (scuttle ``isOutlier(min.diff)``). ``'auto'`` sets 1 percentage point for
        ``pct_mt`` when it is selected: in single-nucleus data most nuclei have ``pct_mt`` near 0,
        so the plain MAD upper bound collapses to about 0 and removes many nuclei. ``None`` keeps
        the plain MAD bounds (scuttle default); a dict ``{metric: value}`` (finite, >= 0) sets it
        per selected metric. Widened bounds are marked ``min_diff_applied`` in the audit thresholds
        and reported in one warning.

    Returns
    -------
    dict ``{sample_label: child}``; with ``return_qc_report=True``, dict with ``objects`` (that
    dict) and ``qc_reports`` (per-sample reports, or ``None`` without ``run_qc``).

    Examples
    --------
    >>> from sctidy.qc.sample_split import split_by_ident
    >>> per_sample = split_by_ident(adata, source='layer:counts', identity_column='sample', species='human', run_qc=True)
    """
    from sctidy.qc.metrics import add_qc_metrics
    from sctidy.qc.filtering import filter_qc
    from sctidy.core.tidy_object import sctidy_object, _record, _mapping
    wrapped = isinstance(data, sctidy_object)
    a = data.adata if wrapped else data
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(a, source, COUNTS)
    _writable(a, True)
    if not isinstance(identity_column, str) or not identity_column or identity_column not in a.obs:
        raise ValueError('identity_column must be one existing obs column')
    for flag_name, flag in (('preserve_existing_mitochondrial', preserve_existing_mitochondrial),
                            ('run_qc', run_qc), ('return_qc_report', return_qc_report)):
        if type(flag) is not bool:
            raise TypeError(f'{flag_name} must be Python bool')
    qc_options = None
    if run_qc:
        if isinstance(qc_columns, str) or isinstance(directions, str) or isinstance(log_columns, str):
            raise ValueError('qc_columns, directions and log_columns must be sequences')
        qc_columns, directions, log_columns = list(qc_columns), list(directions), list(log_columns)
        if not qc_columns or len(set(qc_columns)) != len(qc_columns):
            raise ValueError('qc_columns must be non-empty and unique')
        if len(directions) == 1:                    # R recycles a scalar direction
            directions = directions * len(qc_columns)
        if len(directions) != len(qc_columns):
            raise ValueError('directions must have length 1 or len(qc_columns)')
        qc_options = dict(method='mad', qc_columns=qc_columns, n_mads=n_mads,
                          directions=dict(zip(qc_columns, directions)), log_columns=log_columns,
                          batch_column=None, min_cells=1, missing='drop', min_diff=min_diff)
    output = list(SEURAT_OUTPUT_COLUMNS)
    missing = [c for c in output[:3] if c not in a.obs]
    if missing:
        raise ValueError(f'required metadata columns are missing: {", ".join(missing)}')
    if keep_metadata_columns is not None:
        if isinstance(keep_metadata_columns, str) or not all(
                isinstance(c, str) and c.strip() for c in keep_metadata_columns):
            raise ValueError('keep_metadata_columns must be None or a sequence of non-empty column names')
        absent = [c for c in keep_metadata_columns if c not in a.obs]
        if absent:
            raise ValueError(f'requested metadata columns are missing: {", ".join(absent)}')
        output = list(dict.fromkeys(output + list(keep_metadata_columns)))
    ident = _mapping(_record(a), 'defaults').get('idents')
    if ident is not None and ident not in output:
        raise ValueError('keep_metadata_columns must retain active identities')
    if a.n_obs == 0:
        raise ValueError('cannot split empty input')
    _cell_names(a)
    labels = [_r_character(v, identity_column) for v in a.obs[identity_column].astype(object)]
    species = resolve_species(species, a, caller='split_by_ident')
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(label, []).append(i)
    children, reports = {}, ({} if run_qc else None)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='subset inherits representations and induced graphs;',
                                category=UserWarning)
        for label, positions in groups.items():
            child = _detach_split(subset_by_ids(a, obs_ids=a.obs_names[positions]), a, positions)
            child = rename_cells_to_barcode(child)
            child = add_qc_metrics(child, source=source, species=species,
                                          preserve_existing_mitochondrial=preserve_existing_mitochondrial)
            record_species(child, species)      # each sample carries the species to integration
            child.obs['sample'] = label
            if run_qc:
                # R crops metadata only after QC so custom QC columns stay usable.
                missing_qc = [c for c in qc_columns if c not in child.obs]
                if missing_qc:
                    raise ValueError(f'QC columns are missing from obs: {", ".join(missing_qc)}')
                filtered = filter_qc(child, **qc_options, return_type='both')
                child, reports[label] = filtered['object'], filtered['report']
                if child.n_obs == 0:
                    raise ValueError('QC filtering removed all cells from at least one sample.')
            child.obs = child.obs[output].copy()
            prune_library_record(child)           # a dropped library column leaves no record
            prune_artifact_records(child)         # likewise a dropped pseudotime column
            children[label] = sctidy_object(child) if wrapped else child
    warnings.warn('split_by_ident inherits full-context integrated embeddings and induced graphs; '
                  'retained uns results require reassessment, not recomputation or inverse Harmony.',
                  UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if return_qc_report:
        return {'objects': children, 'qc_reports': reports}
    return children


@sctidy_io
@single_threaded
def subtract_cells_from_samples(samples, subsets, *, sample_column='sample_id', separator='_',
                                source='layer:counts', rebuild_from_counts=True, drop_empty=True):
    """Remove cells already used in subset objects from per-sample objects
    (subtract_cells_from_sample_list.R).

    A subset cell name is matched as ``<sample_id><separator><barcode>``, where ``sample_id`` is the
    single value of ``sample_column`` in each sample object and ``barcode`` its cell ID (the naming
    of per-sample objects merged with a sample prefix). Subset names that match no sample cell are
    reported with a ``UserWarning``, so a naming mismatch cannot silently remove nothing. No QC
    metrics other than ``nCount_RNA``/``nFeature_RNA`` are computed.

    Parameters
    ----------
    samples : required
        Mapping or sequence of per-sample ``AnnData``/``sctidy_object``; each must hold exactly one
        nonblank value in ``sample_column``, unique across samples (mapping keys are not used).
    subsets : required
        One ``AnnData``/``sctidy_object`` or a mapping/sequence of them whose cells are removed.
    sample_column : default 'sample_id'
        Obs column holding the sample ID.
    separator : default '_'
        String between sample ID and barcode in subset cell names.
    source : default 'layer:counts'
        Counts source (``'X'``, ``'raw'`` or ``'layer:<key>'``) used when ``rebuild_from_counts``.
    rebuild_from_counts : default True
        Python bool. ``True`` returns new objects built only from the remaining raw counts (in
        ``X`` and ``layers['counts']``) and the original obs, with ``nCount_*``/``nFeature_*``
        recomputed; normalized data, embeddings, graphs and ``uns`` results computed on the full
        sample are dropped. ``False`` returns a plain subset of the original objects.
    drop_empty : default True
        Python bool. ``True`` drops samples with no remaining cells with a ``UserWarning``;
        ``False`` raises instead.

    Returns
    -------
    ``dict`` with ``samples`` (``{sample_id: AnnData}`` in input order), ``summary`` (DataFrame:
    ``sample_id``, ``n_cells``, ``n_removed``, ``n_remaining``) and ``unmatched_cells`` (list of
    subset cell names that matched no sample cell).

    Examples
    --------
    >>> from sctidy.qc.sample_split import subtract_cells_from_samples
    >>> rest = subtract_cells_from_samples(samples, t_cells, sample_column='sample_id')['samples']
    """
    from collections.abc import Mapping
    import anndata as ad
    from scipy import sparse
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.core._adata_utils import _counts

    def native(value, label):
        value = value.adata if isinstance(value, sctidy_object) else value
        if not isinstance(value, ad.AnnData):
            raise TypeError(f'{label} must contain AnnData or sctidy_object objects')
        return value

    def objects(value, label, single_ok):
        if single_ok and isinstance(value, (ad.AnnData, sctidy_object)):
            value = [value]
        if isinstance(value, Mapping):
            value = list(value.values())
        if isinstance(value, (str, bytes, ad.AnnData, sctidy_object)) or not hasattr(value, '__iter__'):
            raise TypeError(f'{label} must be a nonempty mapping or sequence of objects')
        value = [native(v, label) for v in value]
        if not value:
            raise ValueError(f'{label} must not be empty')
        return value

    for name, value in (('rebuild_from_counts', rebuild_from_counts), ('drop_empty', drop_empty)):
        if type(value) is not bool:
            raise TypeError(f'{name} must be Python bool')
    if not isinstance(separator, str):
        raise TypeError('separator must be one string')
    if not isinstance(sample_column, str) or not sample_column.strip():
        raise ValueError('sample_column must be one nonblank string')
    sample_list = objects(samples, 'samples', False)
    subset_list = objects(subsets, 'subsets', True)
    ids = []
    for i, a in enumerate(sample_list, 1):
        if sample_column not in a.obs:
            raise ValueError(f'sample {i} has no obs column {sample_column!r}')
        values = pd.unique(a.obs[sample_column].astype(object))
        if (len(values) != 1 or pd.isna(values[0]) or not str(values[0]).strip()):
            raise ValueError(f'sample {i} must have exactly one nonmissing {sample_column!r} value; '
                             f'found: {", ".join(map(str, values))}')
        ids.append(str(values[0]))
    duplicated = _duplicate_names(ids)
    if duplicated:
        raise ValueError('duplicated sample IDs in samples: ' + ', '.join(duplicated))
    subset_cells = list(dict.fromkeys(str(c) for s in subset_list for c in s.obs_names))
    wanted = set(subset_cells)
    matched, result, rows = set(), {}, []
    for sample_id, a in zip(ids, sample_list):
        cells = a.obs_names.astype(str)
        prefixed = [f'{sample_id}{separator}{c}' for c in cells]
        removed = np.array([p in wanted for p in prefixed], dtype=bool)
        matched.update(p for p, r in zip(prefixed, removed) if r)
        keep = np.flatnonzero(~removed)
        rows.append({'sample_id': sample_id, 'n_cells': a.n_obs, 'n_removed': int(removed.sum()),
                     'n_remaining': int(keep.size)})
        if keep.size == 0:
            if not drop_empty:
                raise ValueError(f'sample {sample_id} has no remaining cells')
            warnings.warn(f'sample {sample_id} has no remaining cells and is dropped.', UserWarning,
                          skip_file_prefixes=SKIP_PACKAGE_FRAMES)
            continue
        if rebuild_from_counts:
            counts, var = _counts(a, source)
            counts = counts[keep]
            obs = a.obs.iloc[keep].copy()
            obs = obs.loc[:, [c for c in obs.columns if not re.match(r'^(nCount|nFeature)_', str(c))]]
            obs['nCount_RNA'] = np.asarray(counts.sum(axis=1), dtype=float).ravel()
            obs['nFeature_RNA'] = np.diff(sparse.csr_matrix(counts > 0).indptr).astype(np.int64)
            child = ad.AnnData(counts, obs=obs, var=var)
            child.layers['counts'] = counts.copy()
            _registry.update_root(child, {
                _registry.SOURCES: {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'}},
                _registry.DEFAULTS: {'source': 'layer:counts'},
                'schema_version': _registry.SCHEMA_VERSION})
            species = recorded_species(a)
            if species is not None:
                record_species(child, species)
            library_column = recorded_library_column(a)
            if library_column is not None and library_column in child.obs:
                record_library_column(child, library_column)   # the rebuilt sample keeps its libraries
        else:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                child = subset_by_ids(a, obs_ids=a.obs_names[keep])
        result[sample_id] = child
    unmatched = [c for c in subset_cells if c not in matched]
    if unmatched:
        warnings.warn(f'{len(unmatched)} of {len(subset_cells)} subset cell names matched no sample cell '
                      f'(expected <{sample_column}>{separator}<barcode>); first: {", ".join(unmatched[:3])}',
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    return {'samples': result, 'summary': pd.DataFrame(rows, columns=['sample_id', 'n_cells',
                                                                      'n_removed', 'n_remaining']),
            'unmatched_cells': unmatched}
