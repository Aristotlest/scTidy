"""Non-destructive QC flags, explicit flag-based filtering, and retention counts.

Flags describe observed metric values; they never drop cells, never relabel a
high-count cell as a doublet, and never write expression values. Filtering is a
separate, explicit call. Retention summaries count each cell once and refuse to
invent missing stage history.
"""
from copy import deepcopy
import numbers
from itertools import permutations
import warnings

import anndata as ad
import numpy as np
import pandas as pd

from sctidy.core import _registry
from sctidy.core._adata_utils import _memory_only
from sctidy.core.single_cell import _validate, _detach_target_metadata, _shared_copy
from sctidy._utils.tidy_table import _copy_metadata
from sctidy.qc.filtering import (
    _batches,
    _candidate,
    _check_assay_names,
    _log10p1,
    _floored_bounds,
    _min_diff_note,
    _min_diffs,
    _names,
    _numeric,
    _options,
    _positive_real,
    _raw_bound,
)
from sctidy.core._api_utils import single_cell_only
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy._utils.typing import Data

_FLAG = 'qc_flag'
_REVIEW = 'qc_review'
_MISSING = 'qc_missing'
_SEVERITY = 'qc_flag_severity'
_REASONS = 'qc_flag_reasons'
_PREFIX = 'qc_flag_'
_CATEGORIES = ['ok', 'low', 'high', 'review', 'missing']
_REVIEW_DEFAULT = ('nCount_RNA', 'nFeature_RNA', 'nCount_Spatial', 'nFeature_Spatial')
_FLAG_KEYS = {_registry.SOURCES, _registry.DEFAULTS, _registry.QC, _registry.QC_FLAGS,
              _registry.QC_FLAG_FILTER}


def _recorded_metrics(root):
    """QC metrics of the ``flag_sc_qc`` runs recorded in ``root`` and in its merged samples."""
    found = set()
    if not isinstance(root, dict):
        return found
    record = root.get(_registry.QC_FLAGS)
    config = record.get('config') if isinstance(record, dict) else None
    previous = config.get('qc_columns') if isinstance(config, dict) else None
    if isinstance(previous, (list, tuple, np.ndarray)):
        found.update(m for m in previous if isinstance(m, str))
    samples = root.get(_registry.SAMPLES)
    if isinstance(samples, dict):           # load_samples / merge: one record per sample
        for entry in samples.values():
            found |= _recorded_metrics(entry)
    return found


def _root(a, overwrite, record_key):
    root = _registry.root(a, strict=True)
    for key in _FLAG_KEYS:
        if key in root and not isinstance(root[key], dict):
            raise ValueError(f'sctidy {key} must be a dict')
    if 'schema_version' in root and root['schema_version'] != _registry.SCHEMA_VERSION:
        raise ValueError("schema_version must be '1.0'")
    for name, entry in root.get(_registry.SOURCES, {}).items():
        if not isinstance(name, str) or not (name in ('X', 'raw') or
                (name.startswith('layer:') and name[6:].strip())) or not isinstance(entry, dict):
            raise ValueError('invalid source registration')
        if 'kind' in entry and (not isinstance(entry['kind'], str) or not entry['kind'].strip()):
            raise ValueError('source kind must be a nonblank string')
    if record_key in root and not overwrite:
        raise ValueError(f'{record_key} exists; use overwrite=True')
    return root


def _review_set(metrics, review_metrics):
    if review_metrics is None:
        return {m for m in metrics if m in _REVIEW_DEFAULT}
    selected = set(_names(review_metrics, 'review_metrics', empty=True))
    if not selected.issubset(metrics):
        raise ValueError('review_metrics must be a subset of selected QC metrics')
    return selected


@single_threaded
@single_cell_only
def flag_sc_qc(data, *, method='mad', thresholds=None, qc_columns=None,
               batch_column='sample_id', n_mads=4, directions=None, log_columns=None,
               min_cells=3, missing='error', review_metrics=None,
               overwrite=False, inplace=False, min_diff='auto'):
    """Mark per-cell QC status without subsetting or changing expression.

    ``qc_flag`` means a non-review fail; ``qc_review`` means a review-only flag
    (high counts are always review-only). ``qc_missing`` records missing values
    only when ``missing='flag'``. Fixed bounds are inclusive; MAD uses the same
    1.4826 consistency constant and explicit batch column as filter_qc. This
    function never calls a doublet method.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` (in memory) with the metrics in ``obs``. The return type
        matches the input.
    method : default 'mad'
        ``'mad'`` or ``'fixed'``.
    thresholds : default None
        For ``'fixed'``: nonempty dict ``{metric: (lower, upper)}`` (finite bounds or ``None``, at
        least one bound). Must be ``None`` for ``'mad'``.
    qc_columns : default None
        For ``'mad'``: obs metric columns. ``None`` uses ``nFeature_RNA``, ``nCount_RNA`` and
        ``pct_mt``, or for spatial spots (``uns['sctidy']['assay'] == 'Spatial'``) only
        ``nFeature_Spatial`` and ``nCount_Spatial`` (no ``pct_mt`` unless listed). Must be ``None``
        for ``'fixed'``.
    batch_column : default 'sample_id'
        Obs column defining batches for per-batch bounds (default: per-sample bounds, as in
        ``filter_qc``); ``None`` uses one batch. A column absent from ``obs`` raises and names it;
        pass ``None`` or the column that labels the samples.
    n_mads : default 4
        Finite positive number of scaled MADs.
    directions : default None
        For ``'mad'``: ``'both'``, ``'lower'`` or ``'higher'`` as one string or a dict covering
        exactly the metrics. ``None`` uses ``'both'`` for count metrics and ``'higher'`` otherwise.
    log_columns : default None
        For ``'mad'``: subset of metrics evaluated on ``log10(x + 1)``. ``None`` uses the count
        metrics among them.
    min_cells : default 3
        Integer >= 1 (MAD only): minimum non-missing values per batch and metric; fewer raises.
    missing : default 'error'
        ``'error'`` (raise if any selected metric is missing) or ``'flag'`` (mark the value
        ``missing`` and set ``qc_missing``).
    review_metrics : default None
        Subset of the selected metrics whose high outliers are review-only instead of failures.
        ``None`` uses the ``nCount_*``/``nFeature_*`` metrics among them.
    overwrite : default False
        Python bool. Must be ``True`` when flag output columns or a ``qc_flags`` record already
        exist (this run's flag columns and the per-metric columns of the recorded previous run are
        then dropped first; other ``qc_flag_*`` columns are kept).
    inplace : default False
        Python bool. ``True`` writes into the input and returns it.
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
    Same type as ``data`` with the flag columns in ``obs`` and ``uns['sctidy']['qc_flags']`` (keys
    ``config``, ``thresholds``, ``summary``).

    Examples
    --------
    >>> from sctidy.qc.flags import flag_sc_qc
    >>> adata = flag_sc_qc(adata, method='mad', batch_column='sample', missing='flag')
    """
    from sctidy.core.tidy_object import sctidy_object
    for name, value in (('overwrite', overwrite), ('inplace', inplace)):
        if type(value) is not bool:
            raise TypeError(f'{name} must be Python bool')
    if not isinstance(method, str) or method not in ('mad', 'fixed'):
        raise ValueError('method must be mad or fixed')
    if not isinstance(missing, str) or missing not in ('error', 'flag'):
        raise ValueError("missing must be 'error' or 'flag'")
    _positive_real(n_mads, 'n_mads')
    if isinstance(min_cells, (bool, np.bool_)) or not isinstance(min_cells, numbers.Integral) or min_cells < 1:
        raise ValueError('min_cells must be integer >=1, not bool')
    from sctidy.core._api_utils import qc_assay
    metrics, dirs, logs, fixed = _options(method, thresholds, qc_columns, directions, log_columns,
                                          qc_assay(data))
    review = _review_set(metrics, review_metrics)
    diffs = _min_diffs(min_diff, metrics) if method == 'mad' else {}
    wrapper = isinstance(data, sctidy_object)
    a = data.adata if wrapper else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _memory_only(a)
    if inplace and a.is_view:
        raise ValueError('view inplace writes rejected; use inplace=False')
    _validate(a)
    for frame in (a.obs, a.var):
        if not frame.columns.is_unique or any(not isinstance(c, str) or not c.strip() for c in frame.columns):
            raise ValueError('metadata column names must be unique nonblank strings')
    root = _root(a, overwrite, _registry.QC_FLAGS)
    if not a.n_obs:
        raise ValueError('cell axis is empty')
    if any(m not in a.obs for m in metrics):
        _check_assay_names([m for m in metrics if m not in a.obs], qc_assay(a))
        raise ValueError('selected QC metric missing from obs')
    outputs = [_FLAG, _REVIEW, _MISSING, _SEVERITY, _REASONS] + [_PREFIX + m for m in metrics]
    if not overwrite and any(c in a.obs for c in outputs):
        raise ValueError('qc flag output exists; use overwrite=True')
    batch = _batches(a, batch_column)
    values = {m: _numeric(a.obs[m], m) for m in metrics}
    for m in logs:
        if np.any(values[m] <= -1):
            raise ValueError(f'{m}: log10p1 requires raw values > -1')
    if missing == 'error' and any(np.isnan(v).any() for v in values.values()):
        raise ValueError('missing QC values with missing=error')
    status = {m: np.full(a.n_obs, 'ok', dtype=object) for m in metrics}
    rows, collapsed, floored = [], [], {}
    batches = list(pd.unique(batch))
    for m in metrics:
        raw = values[m]
        na = np.isnan(raw)
        ev = _log10p1(raw) if m in logs else raw
        lower = np.zeros(a.n_obs, dtype=bool)
        upper = lower.copy()
        for b in batches:
            mask = (batch == b).to_numpy()
            valid = mask & ~na
            n = int(valid.sum())
            med = mad = np.nan
            floor = False
            if method == 'fixed':
                lo, hi = fixed[m]
            else:
                if n < min_cells:
                    raise ValueError(f'batch {b!r}, metric {m!r}: valid n={n} < min_cells={min_cells}')
                med, mad, lo, hi, floor = _floored_bounds(ev[valid], n_mads, dirs[m], m, diffs, floored)
                if mad == 0 and not floor:
                    collapsed.append((b, m))
            lower[valid] = ev[valid] < lo
            upper[valid] = ev[valid] > hi
            rows.append(dict(batch=b, metric=m, scale='log10p1' if m in logs else 'raw',
                             direction=dirs[m], n_valid=n, n_missing=int((mask & na).sum()),
                             eval_median=med, eval_mad=mad, eval_lower=lo, eval_upper=hi,
                             raw_lower=_raw_bound(lo, m in logs), raw_upper=_raw_bound(hi, m in logs),
                             min_diff=diffs.get(m, 0.), min_diff_applied=bool(floor)))
        status[m][na] = 'missing'
        status[m][lower & ~na] = 'low'
        status[m][upper & ~na] = 'review' if m in review else 'high'
    obs = a.obs.copy(deep=True) if inplace else _copy_metadata(a.obs)
    if overwrite:
        # Drop this run's outputs and the per-metric columns of the recorded previous runs only
        # (also those of the samples merged into this object); other obs columns that merely
        # share the prefix are user data.
        owned = set(outputs) | {_PREFIX + m for m in _recorded_metrics(root)}
        obs = obs.drop(columns=[c for c in obs if c in owned])
    fail = np.zeros(a.n_obs, dtype=bool)
    review_flag = np.zeros(a.n_obs, dtype=bool)
    missing_flag = np.zeros(a.n_obs, dtype=bool)
    reasons = np.empty(a.n_obs, dtype=object)
    for i in range(a.n_obs):
        tokens = []
        for m in metrics:
            value = status[m][i]
            if value != 'ok':
                tokens.append(f'{value}:{m}')
            if value in ('low', 'high'):
                fail[i] = True
            elif value == 'review':
                review_flag[i] = True
            elif value == 'missing':
                missing_flag[i] = True
        reasons[i] = ';'.join(tokens)
    for m in metrics:
        obs[_PREFIX + m] = pd.Categorical(status[m], categories=_CATEGORIES)
    obs[_FLAG] = fail
    obs[_REVIEW] = review_flag
    obs[_MISSING] = missing_flag
    obs[_SEVERITY] = pd.Categorical(
        np.where(fail, 'fail', np.where(review_flag | missing_flag, 'review', 'pass')),
        categories=['pass', 'review', 'fail'])
    obs[_REASONS] = reasons
    summary = pd.DataFrame([
        dict(metric=m, n_ok=int((status[m] == 'ok').sum()), n_low=int((status[m] == 'low').sum()),
             n_high=int((status[m] == 'high').sum()), n_review=int((status[m] == 'review').sum()),
             n_missing=int((status[m] == 'missing').sum()))
        for m in metrics])
    config = dict(schema=1, method=method, qc_columns=metrics, directions=dirs,
                  log_columns=logs, missing=missing, review_metrics=sorted(review),
                  n_cells=int(a.n_obs), n_fail=int(fail.sum()), n_review=int(review_flag.sum()),
                  n_missing=int(missing_flag.sum()), n_pass=int((~fail & ~review_flag & ~missing_flag).sum()),
                  high_counts_policy='review only; never removed and never called a doublet here')
    if method == 'fixed':
        config['thresholds'] = {m: [float(lo), float(hi)] for m, (lo, hi) in fixed.items()}
    if batch_column is not None:
        config['batch_column'] = batch_column
    if method == 'mad':
        config.update(nmads=float(n_mads), min_cells=int(min_cells), mad_consistency=1.4826,
                      min_diff=dict(diffs))
    record = dict(config=config, thresholds=pd.DataFrame(rows), summary=summary)
    target = a if inplace else _shared_copy(a)          # matrices shared read-only
    if not inplace:
        _detach_target_metadata(target)
    if review_flag.any():
        warnings.warn('High-count cells are flagged for review only; no cell is removed and no '
                      'doublet call is made by QC flagging.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if collapsed:
        warnings.warn(f'MAD=0 for {len(collapsed)} batch/metric pairs; collapsed cutoffs are '
                      'sensitive, not statistical significance.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    _min_diff_note(floored)
    target.obs = obs
    _registry.set_field(target, _registry.QC_FLAGS, record)
    if inplace:
        return data
    return sctidy_object(target, validate=False) if wrapper else target


@single_threaded
@single_cell_only
def filter_flagged_cells(data: Data, *, flag_column='qc_flag', review_column='qc_review',
                         exclude_review=False, sample_column=None, overwrite=False,
                         inplace=False) -> Data:
    """Subset only the explicitly requested flag columns; never auto-save.

    Default keeps review-only cells. ``exclude_review=True`` removes review
    severity cells, which includes review-only high counts and cells whose QC
    metric was missing (``qc_missing``). Per-sample counts use the explicit
    ``sample_column`` or one ``all_cells`` aggregate; a sample/library
    equivalence is never assumed.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` (in memory).
    flag_column : default 'qc_flag'
        Existing nonmissing boolean obs column; ``True`` cells are removed.
    review_column : default 'qc_review'
        Existing nonmissing boolean obs column used only when ``exclude_review=True``.
    exclude_review : default False
        Python bool. ``True`` also removes cells flagged in ``review_column`` and, if present, in
        ``qc_missing``.
    sample_column : default None
        Obs column used for per-sample counts in the audit; ``None`` gives one ``all_cells`` group.
        Cannot be ``flag``, ``review``, ``keep`` or ``reasons``.
    overwrite : default False
        Python bool. Must be ``True`` when a ``qc_flag_filter`` record already exists.
    inplace : default False
        Python bool. ``True`` subsets the input (a wrapper's internal ``adata`` is replaced) and
        returns it.

    Returns
    -------
    Same type as ``data``, subset to the kept cells, with the audit (keys ``config``, ``summary``,
    ``reasons``, ``cells``) in ``uns['sctidy']['qc_flag_filter']``.

    Examples
    --------
    >>> from sctidy.qc.flags import filter_flagged_cells
    >>> adata = filter_flagged_cells(adata, exclude_review=False, sample_column='sample')
    """
    from sctidy.core.tidy_object import sctidy_object
    for name, value in (('overwrite', overwrite), ('inplace', inplace),
                        ('exclude_review', exclude_review)):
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
    for frame in (a.obs, a.var):
        if not frame.columns.is_unique or any(not isinstance(c, str) or not c.strip() for c in frame.columns):
            raise ValueError('metadata column names must be unique nonblank strings')
    _root(a, overwrite, 'qc_flag_filter')
    if not a.n_obs:
        raise ValueError('cell axis is empty')
    columns = [flag_column]
    if exclude_review:
        columns.append(review_column)
        if _MISSING in a.obs:
            columns.append(_MISSING)
    for column in columns:
        if not isinstance(column, str) or not column.strip() or column not in a.obs:
            raise ValueError('flag columns must name existing obs columns')
        if not pd.api.types.is_bool_dtype(a.obs[column].dtype) or a.obs[column].isna().any():
            raise ValueError('flag columns must be nonmissing bool')
    flag = a.obs[flag_column].to_numpy(dtype=bool)
    if exclude_review:
        review = a.obs[review_column].to_numpy(dtype=bool)
        if _MISSING in a.obs:
            review = review | a.obs[_MISSING].to_numpy(dtype=bool)
    else:
        review = np.zeros(a.n_obs, bool)
    keep = ~flag & (~review if exclude_review else True)
    if sample_column in {'flag', 'review', 'keep', 'reasons'}:
        raise ValueError('sample_column collides with reserved audit fields')
    batch = _batches(a, sample_column)
    rows = []
    for b in pd.unique(batch):
        mask = (batch == b).to_numpy()
        rows.append(dict(sample_id=b, before=int(mask.sum()),
                         removed_fail=int((mask & flag).sum()),
                         removed_review=int((mask & review).sum()),
                         removed_total=int((mask & ~keep).sum()),
                         kept=int((mask & keep).sum())))
    reason_counts = []
    if _REASONS in a.obs:
        removed = a.obs.loc[~keep, _REASONS]
        counts = {}
        for value in removed:
            for token in str(value).split(';'):
                if token:
                    counts[token] = counts.get(token, 0) + 1
        reason_counts = [dict(reason=k, n_cells=v) for k, v in sorted(counts.items())]
    record = dict(
        config=dict(schema=1, flag_column=flag_column, review_column=review_column,
                    exclude_review=exclude_review, sample_column=sample_column,
                    n_before=int(a.n_obs), n_kept=int(keep.sum()),
                    n_removed=int((~keep).sum()),
                    policy='explicit flag subset; no automatic save'),
        summary=pd.DataFrame(rows),
        reasons=pd.DataFrame(reason_counts, columns=['reason', 'n_cells']),
        cells=pd.DataFrame({'flag': flag, 'review': review, 'keep': keep,
                            'reasons': a.obs[_REASONS].to_numpy(copy=True)
                            if _REASONS in a.obs else [''] * a.n_obs},
                           index=a.obs_names.copy()))
    if sample_column is not None:
        record['cells'][sample_column] = a.obs[sample_column].to_numpy(copy=True)
    record['cells'].index.name = 'cell_id'
    target = _candidate(a, keep, {})
    if _registry.QC_FILTER in _registry.root(a):
        _registry.set_field(target, _registry.QC_FILTER,
                            deepcopy(_registry.section(a, _registry.QC_FILTER)))
    else:
        _registry.drop_field(target, _registry.QC_FILTER)
    _registry.set_field(target, _registry.QC_FLAG_FILTER, record)
    warnings.warn('filter_flagged_cells subsets cells only; inherited graphs and representations '
                  'require reassessment. No result is saved automatically.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if inplace:
        if wrapper:
            data._adata = target
        else:
            a._inplace_subset_obs(keep)
            a.obs, a.var, a.uns = target.obs, target.var, target.uns
            for key, value in target.obsm.items():
                if isinstance(value, pd.DataFrame):
                    a.obsm[key] = value
            if a.raw is not None:
                for name in target.raw.var:
                    a.raw.var[name] = target.raw.var[name]
                for key, value in target.raw.varm.items():
                    if isinstance(value, pd.DataFrame):
                        a.raw.varm[key] = value
        return data
    return sctidy_object(target, validate=False) if wrapper else target


def _audit(root, key):
    record = root.get(key) if isinstance(root, dict) else None
    return record if isinstance(record, dict) else None


def _cells(record):
    cells = None if record is None else record.get('cells')
    if isinstance(cells, pd.DataFrame) and cells.index.is_unique:
        return cells
    return None


def _labels(frame, column):
    if column is None:
        return None
    if not isinstance(column, str) or column not in frame:
        raise ValueError('sample_column must name an existing column')
    values = frame[column]
    result = {}
    for cell, value in values.items():
        valid = ((isinstance(value, str) and bool(value.strip())) or
                 (isinstance(value, numbers.Real) and
                  not isinstance(value, (bool, np.bool_)) and np.isfinite(value)))
        result[cell] = value if valid else 'unknown'
    return result


# Doublet audits read by summarize_cell_retention: record key and its obs class column.
_DOUBLET_AUDITS = ((_registry.SCDBLFINDER, 'scDblFinder_class'),
                   (_registry.SCRUBLET, 'scrublet_class'))
_RETENTION_KEYS = (_registry.QC_FILTER, _registry.QC_FLAG_FILTER) + tuple(
    k for k, _ in _DOUBLET_AUDITS)


def _doublet_audit(root, conflicts):
    """(method, record) of the doublet audit: the one with a recorded removal when both exist."""
    present = [(key, _audit(root, key)) for key, _ in _DOUBLET_AUDITS if _audit(root, key) is not None]
    if len(present) > 1:
        removed = [(k, r) for k, r in present if isinstance(r.get('removal'), dict)]
        if len(removed) == 1:
            return removed[0]
        conflicts.append(dict(cell_id='', issue='multiple_doublet_audits',
                              detail='; '.join(k for k, _ in present)))
    return present[0] if present else (None, None)


def _recorded_labels(record, frame, sample_column, config_key, column):
    """Sample labels of an audit frame: its own sample column, or the column the step declared
    it grouped by (``config[config_key] == sample_column``); otherwise None."""
    if frame is None or sample_column is None:
        return None
    if sample_column in frame:
        return _labels(frame, sample_column)
    config = record.get('config') if isinstance(record, dict) else None
    if (config_key is not None and isinstance(config, dict) and
            config.get(config_key) == sample_column and column in frame):
        return _labels(frame, column)
    return None


def _renamed(record, sample):
    """Audits of one merged sample with cell IDs as named after the merge (``<sample>_<barcode>``)."""
    out = {}
    for key in _RETENTION_KEYS:
        audit = _audit(record, key)
        if audit is None:
            continue
        audit = dict(audit)
        if isinstance(audit.get('cells'), pd.DataFrame):
            cells = audit['cells'].copy()
            cells.index = pd.Index([f'{sample}_{c}' for c in cells.index], name=cells.index.name)
            audit['cells'] = cells
        out[key] = audit
    return out


@sctidy_io
@single_threaded
def summarize_cell_retention(data, *, sample_column=None):
    """Count each available cell once across recorded QC and doublet stages.

    Returns a dict with per-cell rows, a reconciled summary, recorded stage
    provenance, chain verification and conflict rows. The stages are read from the step records:
    ``qc_filter`` (``run_qc_report``, ``filter_qc``), ``qc_flag_filter``
    (``filter_flagged_cells``) and the doublet audit of ``scdblfinder``
    (``remove_doublets_scdblfinder``) or ``scrublet``, in whichever order they ran. A merged object
    from ``run_samples_integration`` is read per sample from ``uns['sctidy']['samples']``, its
    cells matched as ``<sample_id>_<barcode>``. Missing stage history is reported as unknown; it is
    never inferred or back-filled.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` (in memory): one sample, or a merged object.
    sample_column : default None
        Existing obs column providing sample labels (also read from recorded audits when present;
        conflicting labels are reported). ``None`` assigns all cells to ``all_cells``; removed
        cells without a recorded label get ``unknown``. For a merged object the sample of each cell
        is its record key, read from ``obs[sample_column]`` (``None``: ``obs['sample_id']``).

    Returns
    -------
    ``dict`` with keys ``cells`` (per-cell DataFrame: ``sample_id``, ``current``, ``qc_status``,
    ``doublet_status``, ``removed_by``), ``summary`` (counts by sample and status), ``stages``
    (counted universe, retained and removal-reason counts), ``chain_verified`` (bool),
    ``reconciles`` (bool) and ``conflicts`` (DataFrame of ``cell_id``, ``issue``, ``detail``).
    ``qc_status`` is ``pass``/``review``/``missing``/``fail`` from the obs flag columns, else
    ``pass`` when a QC audit records the cell as kept, ``removed`` for a recorded removal, and
    ``unknown`` without a record.

    Examples
    --------
    >>> from sctidy.qc.flags import summarize_cell_retention
    >>> table = summarize_cell_retention(adata, sample_column='sample')
    """
    from sctidy.core.tidy_object import sctidy_object
    wrapper = isinstance(data, sctidy_object)
    a = data.adata if wrapper else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _memory_only(a)
    _validate(a)
    if sample_column is not None:
        _labels(a.obs, sample_column)
    root = _registry.root(a)
    samples = root.get(_registry.SAMPLES)
    conflicts = []
    if not (isinstance(samples, dict) and samples and
            all(isinstance(r, dict) for r in samples.values())):
        rows, verified = _retention_unit(root, a.obs, list(a.obs_names), sample_column, None,
                                         conflicts)
        return _retention_result(rows, verified, conflicts, a.n_obs)
    # Merged object (run_samples_integration): each sample's records sit under
    # uns['sctidy']['samples'][sample_id] with the barcodes the sample had before the merge;
    # the merge renamed its cells <sample_id>_<barcode> and wrote the key to obs[split].
    split = 'sample_id' if sample_column is None else sample_column
    if split not in a.obs:
        raise ValueError(f'merged object: obs[{split!r}] naming the sample of each cell is '
                         'missing; pass the merge batch column as sample_column')
    labels = a.obs[split].astype(object).to_numpy()
    unmatched = sorted({str(v) for v in pd.unique(labels) if v not in samples})
    if unmatched:
        conflicts.append(dict(cell_id='', issue='sample_without_record',
                              detail=f'obs[{split!r}] values without a sample record: {unmatched}'))
    if any(_audit(root, key) is not None for key in _RETENTION_KEYS):
        conflicts.append(dict(cell_id='', issue='post_merge_audit_not_combined',
                              detail='QC/doublet audits of the merged object itself are not '
                                     'combined with the per-sample audits'))
    rows, verified = [], bool(not unmatched)
    for sample, record in samples.items():
        current = list(a.obs_names[labels == sample])
        unit_rows, unit_verified = _retention_unit(_renamed(record, sample), a.obs, current,
                                                   sample_column, sample, conflicts)
        rows += unit_rows
        verified = verified and unit_verified
    for cell in a.obs_names[~pd.Series(labels).isin(list(samples)).to_numpy()]:
        rows.append(dict(cell_id=cell, sample_id=labels[a.obs_names.get_loc(cell)], current=True,
                         qc_status='unknown', doublet_status='not_scored', removed_by=None))
    return _retention_result(rows, verified, conflicts, a.n_obs)


def _retention_unit(root, obs, current_ids, sample_column, sample, conflicts):
    """Per-cell rows of one recorded chain (one object, or one sample of a merged object).

    ``current_ids`` are the present cells of the unit in object order; ``sample`` labels every
    cell of a merged sample (its record key), else labels come from ``sample_column``.
    """
    qc = _audit(root, _registry.QC_FILTER)
    flagged = _audit(root, _registry.QC_FLAG_FILTER)
    method, doublet = _doublet_audit(root, conflicts)
    class_column = dict(_DOUBLET_AUDITS).get(method)
    if class_column is None:
        class_column = next((c for _, c in _DOUBLET_AUDITS if c in obs), None)
    qc_cells = _cells(qc)
    flag_cells = _cells(flagged)
    doublet_cells = _cells(doublet)
    ids = list(current_ids)
    seen = set(ids)
    sources = [(qc_cells, qc, 'batch_column', 'batch'),
               (flag_cells, flagged, None, None),
               (doublet_cells, doublet, 'library_column', 'library')]
    for frame, *_ in sources:
        if frame is not None:
            for cell in frame.index:
                if cell not in seen:
                    seen.add(cell)
                    ids.append(cell)
    current = set(current_ids)
    if sample is not None:
        sample_map = dict.fromkeys(ids, sample)
    elif sample_column is not None:
        sample_map = _labels(obs.loc[current_ids], sample_column)
        for frame, record, config_key, column in sources:
            recorded = _recorded_labels(record, frame, sample_column, config_key, column)
            for cell, label in (recorded or {}).items():
                if cell in sample_map and sample_map[cell] != label:
                    if cell in current:
                        conflicts.append(dict(cell_id=cell, issue='sample_label_conflict',
                                              detail='current and recorded sample labels differ'))
                else:
                    sample_map[cell] = label
    else:
        sample_map = {}
    rows = []
    removal = doublet.get('removal') if isinstance(doublet, dict) else None
    removal_recorded = isinstance(removal, dict)
    for cell in ids:
        qc_removed = []
        if qc_cells is not None and cell in qc_cells.index:
            row = qc_cells.loc[cell]
            if not bool(row.get('keep', True)):
                qc_removed.append('qc_filter')
        if flag_cells is not None and cell in flag_cells.index:
            row = flag_cells.loc[cell]
            if not bool(row.get('keep', True)):
                qc_removed.append('qc_flag_filter')
        qc_kept = any(frame is not None and cell in frame.index and 'keep' in frame and
                      frame.at[cell, 'keep'] is not None and bool(frame.at[cell, 'keep'])
                      for frame in (qc_cells, flag_cells))
        doublet_status = 'not_scored'
        doublet_removed = False
        unassessed_removed = False
        if doublet_cells is not None and cell in doublet_cells.index:
            value = doublet_cells.at[cell, 'class'] if 'class' in doublet_cells else np.nan
            if pd.isna(value):
                doublet_status = 'unassessed'
            elif value == 'doublet':
                doublet_status = 'doublet'
                doublet_removed = removal_recorded
            elif value == 'singlet':
                doublet_status = 'singlet'
            else:
                doublet_status = 'invalid'
            if doublet_status == 'unassessed':
                removal = doublet.get('removal', {}) if isinstance(doublet, dict) else {}
                unassessed_removed = isinstance(removal, dict) and removal.get('unassessed') == 'drop'
        elif cell in current and class_column is not None and class_column in obs:
            value = obs.at[cell, class_column]
            doublet_status = ('unassessed' if pd.isna(value) else
                              'doublet' if value == 'doublet' else
                              'singlet' if value == 'singlet' else 'invalid')
            # A class call alone is never evidence that removal was requested.
            doublet_removed = False
        present = cell in current
        if present:
            if qc_removed or doublet_removed or unassessed_removed:
                conflicts.append(dict(cell_id=cell, issue='recorded_removed_but_present',
                                      detail=';'.join(qc_removed) or doublet_status))
            qc_status = 'unknown'
            if _FLAG in obs or _REVIEW in obs or _MISSING in obs:
                if _FLAG in obs and bool(obs.at[cell, _FLAG]):
                    qc_status = 'fail'
                elif _REVIEW in obs and bool(obs.at[cell, _REVIEW]):
                    qc_status = 'review'
                elif _MISSING in obs and bool(obs.at[cell, _MISSING]):
                    qc_status = 'missing'
                else:
                    qc_status = 'pass'
            elif qc_kept and not qc_removed:
                qc_status = 'pass'          # recorded keep=True in a QC audit
            removed_by = None
        elif qc_removed:
            qc_status = 'removed'
            removed_by = 'qc'
        else:
            qc_status = 'unknown'
            removed_by = ('doublet' if doublet_removed else
                          'unassessed' if unassessed_removed else 'unknown')
        if len(qc_removed) > 1:
            conflicts.append(dict(cell_id=cell, issue='multiple_qc_removals',
                                  detail=';'.join(qc_removed)))
            removed_by = 'conflict'
        if qc_removed and doublet_removed:
            conflicts.append(dict(cell_id=cell, issue='qc_and_doublet_removed',
                                  detail='a cell cannot be removed twice'))
            removed_by = 'conflict'
        # A capture library is not automatically a declared sample. Removed cells
        # without a declared sample column stay explicitly unknown.
        label = ('all_cells' if sample_column is None and sample is None
                 else sample_map.get(cell, 'unknown'))
        rows.append(dict(cell_id=cell, sample_id=label, current=present,
                         qc_status=qc_status, doublet_status=doublet_status,
                         removed_by=removed_by))
    # Available latest-operation records can prove a chain only when every
    # recorded stage has a complete audit, every transition matches, and the
    # expected final ordered axis equals the object. Arithmetic alone is weaker.
    qc_frames = [frame for frame in (qc_cells, flag_cells) if frame is not None]
    complete_qc = all(record is None or frame is not None
                      for record, frame in ((qc, qc_cells), (flagged, flag_cells)))
    valid_keeps = all('keep' in frame and
                      pd.api.types.is_bool_dtype(frame['keep'].dtype) and
                      not frame['keep'].isna().any() for frame in qc_frames)
    chain_verified = False
    if (qc_frames and complete_qc and valid_keeps and removal_recorded and
            doublet_cells is not None and 'class' in doublet_cells and
            removal.get('unassessed') in ('keep', 'drop', 'error')):
        classes = doublet_cells['class']
        valid_classes = classes.dropna().isin(['singlet', 'doublet']).all()
        policy_valid = removal['unassessed'] != 'error' or not classes.isna().any()
        doublet_keep = ~classes.eq('doublet').fillna(False)
        if removal['unassessed'] == 'drop':
            doublet_keep &= classes.notna()
        # Stages in any order (doublets before QC as in the scTidy chain, or after): each
        # stage's retained cells, in order, must be the next stage's input.
        stages = [(frame.index, frame['keep'].to_numpy()) for frame in qc_frames]
        stages.append((doublet_cells.index, doublet_keep.to_numpy()))
        final_match = False
        for ordered in permutations(stages):
            transitions = all(list(left[0][left[1]]) == list(right[0])
                              for left, right in zip(ordered, ordered[1:]))
            final = list(ordered[-1][0][ordered[-1][1]]) == list(current_ids)
            final_match = final_match or final
            if transitions and final and valid_classes and policy_valid:
                chain_verified = True
        if not final_match:
            conflicts.append(dict(cell_id='', issue='final_axis_mismatch',
                                  detail='no recorded stage output equals the current axis'))
    return rows, chain_verified


def _retention_result(rows, verified, conflicts, n_obs):
    cells = pd.DataFrame(rows, columns=['cell_id', 'sample_id', 'current', 'qc_status',
                                        'doublet_status', 'removed_by'])
    cells['cell_id'] = cells['cell_id'].astype(object)
    cells = cells.set_index('cell_id')
    summary = (cells.groupby(['sample_id', 'qc_status', 'doublet_status', 'removed_by'],
                             dropna=False).size().rename('n_cells').reset_index())
    chain_verified = verified and not (cells['removed_by'] == 'unknown').any()
    removed = cells[~cells['current']]
    stages = pd.DataFrame([
        dict(stage='counted_universe', n_cells=int(len(cells)), source='union of current axis and recorded audits'),
        dict(stage='retained', n_cells=int(cells['current'].sum()), source='current object obs_names'),
        dict(stage='removed_qc', n_cells=int((removed['removed_by'] == 'qc').sum()), source='recorded QC audits'),
        dict(stage='removed_doublet', n_cells=int((removed['removed_by'] == 'doublet').sum()), source='recorded scDblFinder or Scrublet audit'),
        dict(stage='removed_unassessed', n_cells=int((removed['removed_by'] == 'unassessed').sum()), source='recorded removal policy'),
        dict(stage='removed_unknown', n_cells=int((removed['removed_by'] == 'unknown').sum()), source='absence without recorded reason'),
        dict(stage='removed_conflict', n_cells=int((removed['removed_by'] == 'conflict').sum()), source='conflicting recorded reasons; counted once'),
    ])
    reconcile = int(stages.loc[stages.stage == 'retained', 'n_cells'].iloc[0]) == n_obs and \
        int(stages.n_cells.iloc[1:].sum()) == int(len(cells))
    return dict(cells=cells, summary=summary, stages=stages,
                chain_verified=bool(chain_verified and reconcile and not conflicts),
                reconciles=bool(reconcile),
                conflicts=pd.DataFrame(conflicts, columns=['cell_id', 'issue', 'detail']))
