"""Obs-only descriptive QC filtering, with a complete pre-subset audit."""
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import math
import numbers
import re
import warnings

import anndata as ad
import numpy as np
import pandas as pd

from sctidy.core import _registry
from sctidy.core._adata_utils import _memory_only
from sctidy.core.single_cell import _validate, _ids, _detach_target_metadata
from sctidy._utils.tidy_table import _copy_metadata
from sctidy.core._api_utils import single_cell_only, qc_assay, check_renamed, require_single_cell
from sctidy.core._boundary import sctidy_io
from sctidy.core._threads import single_threaded
from sctidy._r.stats import r_mean
from sctidy._utils.facets import _r_levels
from sctidy._utils.sample_warnings import _once_per_sample
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES

_COUNT_PREFIXES = ('nFeature_', 'nCount_')
_PERCENTS = ('pct_mt', 'pct_rb', 'pct_hb')


def _default_metrics(assay):
    """Default QC metrics for the object's assay (all QC filters and flags).

    RNA: ``nFeature_RNA``, ``nCount_RNA``, ``pct_mt`` (R's defaults). Spatial: ``nFeature_Spatial``
    and ``nCount_Spatial`` only; a spot pools several cells, so its mitochondrial fraction follows
    the tissue region rather than marking a damaged cell, and spots are not flagged or removed on
    ``pct_mt`` unless it is selected explicitly.
    """
    if assay == 'Spatial':
        return ('nFeature_Spatial', 'nCount_Spatial')
    return (f'nFeature_{assay}', f'nCount_{assay}', 'pct_mt')
_DIRECTIONS = ('both', 'lower', 'higher')


def _names(value, label, *, empty=False):
    from sctidy.core._api_utils import is_name_sequence
    if not is_name_sequence(value):
        raise TypeError(f'{label} must be a string sequence')
    names = list(value)
    if (not empty and not names) or any(not isinstance(x, str) or not x.strip() for x in names):
        raise ValueError(f'{label} must contain nonblank strings')
    if len(set(names)) != len(names):
        raise ValueError(f'{label} must be unique')
    return names


def _positive_real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be a finite positive real, not bool')


def _qc_filter_registry(a, overwrite):
    root = _registry.root(a, strict=True)
    for key in (_registry.SOURCES, _registry.DEFAULTS, _registry.REDUCTIONS,
                _registry.QC, _registry.QC_FILTER):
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
    if _registry.QC_FILTER in root and not overwrite:
        raise ValueError('qc_filter exists; use overwrite=True')
    return root


def _numeric(series, name):
    dtype = series.dtype
    if (not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_complex_dtype(dtype)):
        raise ValueError(f'{name!r} must be real numeric, not bool/complex')
    values = series.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError(f'{name!r} contains inf/-inf')
    return values


def _missing_batch(column):
    """Error for a batch column absent from obs (e.g. the default 'sample_id')."""
    return ValueError(f'the obs column {column!r} is missing; pass batch_column=None for one batch '
                      'or the obs column that labels samples')


def _batches(a, column):
    if column is None:
        return pd.Series(['all_cells'] * a.n_obs, index=a.obs_names)
    if not isinstance(column, str) or not column.strip():
        raise ValueError('batch_column must name an existing nonblank obs column')
    if column not in a.obs:
        raise _missing_batch(column)
    values = a.obs[column]
    kinds = set()
    for value in values:
        if isinstance(value, str):
            if not value.strip():
                raise ValueError('batch contains blank values')
            kinds.add('string')
        elif isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_)):
            if not np.isfinite(value):
                raise ValueError('batch contains missing/nonfinite values')
            kinds.add('numeric')
        else:
            raise ValueError('batch must contain nonmissing homogeneous string or numeric values')
    if len(kinds) != 1:
        raise ValueError('batch must not mix string and numeric values')
    # Preserve actual values, but not unused category levels in report tables.
    return pd.Series(values.to_numpy(copy=True), index=a.obs_names)


def _options(method, thresholds, qc_columns, directions, log_columns, assay='RNA'):
    bounds = {}
    if method == 'fixed':
        if any(x is not None for x in (qc_columns, directions, log_columns)):
            raise ValueError('fixed requires qc_columns/directions/log_columns=None')
        if not isinstance(thresholds, dict) or not thresholds:
            raise ValueError('fixed requires a nonempty thresholds dict')
        metrics = _names(list(thresholds), 'threshold metrics')
        for metric, pair in thresholds.items():
            if not isinstance(pair, (tuple, list)) or len(pair) != 2 or all(x is None for x in pair):
                raise ValueError(f'{metric}: require (lower, upper), at least one bound')
            for value in pair:
                if value is not None and (isinstance(value, (bool, np.bool_)) or
                        not isinstance(value, numbers.Real) or not np.isfinite(value)):
                    raise ValueError(f'{metric}: bounds must be finite real non-bool or None')
            lo, hi = (-np.inf if pair[0] is None else float(pair[0]),
                      np.inf if pair[1] is None else float(pair[1]))
            if lo > hi:
                raise ValueError(f'{metric}: lower must be <= upper')
            bounds[metric] = (lo, hi)
        dirs = {m: 'higher' if bounds[m][0] == -np.inf else
                'lower' if bounds[m][1] == np.inf else 'both' for m in metrics}
        return metrics, dirs, [], bounds
    if thresholds is not None:
        raise ValueError('mad requires thresholds=None')
    metrics = list(_default_metrics(assay)) if qc_columns is None else _names(qc_columns, 'qc_columns')
    if directions is None:
        dirs = {m: 'both' if m.startswith(_COUNT_PREFIXES) else 'higher' for m in metrics}
    elif isinstance(directions, str):
        dirs = dict.fromkeys(metrics, directions)
    elif isinstance(directions, dict) and set(directions) == set(metrics):
        dirs = dict(directions)
    else:
        raise ValueError('directions must be scalar or dict covering exactly selected metrics')
    if any(not isinstance(d, str) or d not in _DIRECTIONS for d in dirs.values()):
        raise ValueError('directions must be both/lower/higher')
    logs = [m for m in metrics if m.startswith(_COUNT_PREFIXES)] if log_columns is None else _names(log_columns, 'log_columns', empty=True)
    if not set(logs).issubset(metrics):
        raise ValueError('log_columns must be a subset of selected metrics')
    return metrics, dirs, logs, bounds


def _log10p1(values):
    """R ``log10(x + 1)`` elementwise with the C library log10 (as R and
    ``math.log10``); numpy's vectorised log10 differs by ulps, which can flip
    cells sitting exactly on a MAD threshold. NaN stays NaN."""
    out = np.full(values.shape, np.nan)
    ok = ~np.isnan(values)
    out[ok] = [math.log10(v + 1.) for v in values[ok].tolist()]
    return out


# min_diff='auto': the pct_mt bound stays at least 1 percentage point from the median. Calibrated on
# nine fetal-kidney studies: it changes no single-cell sample and stops the collapse in
# single-nucleus data (median pct_mt ~0.02 %, MAD ~0), where the MAD bound removed 17 % of nuclei.
_AUTO_MIN_DIFF = {'pct_mt': 1.}


def _min_diffs(min_diff, metrics):
    """{metric: minimum distance of a MAD bound from the median} for ``min_diff``."""
    if isinstance(min_diff, str) and min_diff == 'auto':
        return {m: v for m, v in _AUTO_MIN_DIFF.items() if m in metrics}
    if min_diff is None:
        return {}
    if not isinstance(min_diff, Mapping):
        raise ValueError("min_diff must be 'auto', None or a dict {metric: non-negative number}")
    out = {}
    for m, v in min_diff.items():
        if m not in metrics:
            raise ValueError(f'min_diff: {m!r} is not a selected QC metric')
        if (isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real)
                or not np.isfinite(v) or v < 0):
            raise ValueError(f'min_diff[{m!r}] must be a finite non-negative number')
        out[m] = float(v)
    return out


def _floored_bounds(ev, nmads, direction, metric, diffs, floored):
    """_mad_bounds with the metric's min_diff; counts (floored, total) batches per metric."""
    v = diffs.get(metric, 0.)
    med, mad, lo, hi = _mad_bounds(ev, nmads, direction, v)
    floor = v > float(nmads) * (1.4826 * mad)
    if metric in diffs:
        k, n, _ = floored.get(metric, (0, 0, v))
        floored[metric] = (k + int(floor), n + 1, v)
    return med, mad, lo, hi, floor


def _min_diff_note(floored):
    """One warning per metric whose MAD bound was widened to min_diff in some batches."""
    for m, (k, n, v) in floored.items():
        if k:
            warnings.warn(f'QC MAD bounds: n_mads*MAD of {m} is below min_diff={v:g} in {k} of {n} '
                          f'batches, so those bounds are median +/- {v:g} (scuttle min.diff; '
                          'typical of single-nucleus data). min_diff=None keeps the MAD bounds.',
                          UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)


def _mad_bounds(ev, nmads, direction, min_diff=0.):
    """scuttle::isOutlier bounds for one batch of non-missing values.

    stats::mad = 1.4826 * median(|x - median(x)|); diff = max(min_diff, nmads * mad);
    bounds = median -/+ diff, with the unused side at -Inf/Inf. Operation
    order follows R so boundary cells compare identically. Returns
    (median, unscaled MAD, lower, upper).
    """
    med = float(np.median(ev))
    raw_mad = float(np.median(np.abs(ev - med)))
    width = max(float(nmads) * (1.4826 * raw_mad), min_diff)
    lo = med - width if direction in ('both', 'lower') else -np.inf
    hi = med + width if direction in ('both', 'higher') else np.inf
    return med, raw_mad, lo, hi


def _raw_bound(value, logged):
    if not logged or np.isinf(value):
        return value
    with np.errstate(over='ignore', under='ignore', invalid='raise'):
        return float(np.expm1(value * np.log(10.)))


def _candidate(a, keep, record):
    rows = np.flatnonzero(keep)
    target = a[rows, :].copy()
    target.obs = _copy_metadata(a.obs.iloc[rows])
    target.var = _copy_metadata(a.var)
    _detach_target_metadata(target)
    # Explicitly restore Raw categories from the original axis as well.
    if a.raw is not None:
        frame = _copy_metadata(a.raw.var)
        for name in frame:
            target.raw.var[name] = frame[name]
    for key, value in a.obsm.items():
        if isinstance(value, pd.DataFrame):
            target.obsm[key] = _copy_metadata(value.iloc[rows])
    for key, value in a.varm.items():
        if isinstance(value, pd.DataFrame):
            target.varm[key] = _copy_metadata(value)
    if a.raw is not None:
        for key, value in a.raw.varm.items():
            if isinstance(value, pd.DataFrame):
                target.raw.varm[key] = _copy_metadata(value)
    target.uns = deepcopy(a.uns)
    _registry.set_field(target, _registry.QC_FILTER, record)
    return target


@sctidy_io(unwrap=False)       # replaces a wrapper's AnnData in place itself
@single_threaded
@single_cell_only
def filter_qc(data, *, method='mad', thresholds=None, qc_columns=None,
              batch_column='sample_id', n_mads=4, directions=None, log_columns=None,
              min_cells=3, missing='drop', overwrite=False, inplace=False,
              return_type='object', min_diff='auto'):
    """Filter cells by inclusive fixed or per-batch MAD bounds; preserve all features.

    See docs/FILTER_QC.md for audit schema, missing policy and the dependency on
    AnnData's private _inplace_subset_obs for native inplace identity preservation.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` (in memory). The return type matches the input.
    method : default 'mad'
        ``'mad'`` (per-batch MAD outlier bounds) or ``'fixed'`` (explicit inclusive thresholds).
    thresholds : default None
        Required for ``'fixed'``: nonempty dict ``{metric: (lower, upper)}`` with finite real
        bounds, ``None`` for an open side, at least one bound, and ``lower <= upper``. Must be
        ``None`` for ``'mad'``.
    qc_columns : default None
        For ``'mad'``: unique obs metric columns to evaluate (real numeric, no inf). ``None`` uses
        ``nFeature_RNA``, ``nCount_RNA`` and ``pct_mt``, or for spatial spots
        (``uns['sctidy']['assay'] == 'Spatial'``) only ``nFeature_Spatial`` and ``nCount_Spatial``
        (no ``pct_mt`` unless listed). Must be ``None`` for ``'fixed'`` (metrics come from
        ``thresholds``).
    batch_column : default 'sample_id'
        Obs column defining batches for per-batch bounds; values must be nonmissing and all strings
        or all numbers. The default gives per-sample bounds, as in ``preview_qc_mad`` and
        ``run_qc_report``; ``None`` treats all cells as one batch. A column absent from ``obs``
        raises and names it; pass ``None`` or the column that labels the samples.
    n_mads : default 4
        Finite positive real: number of scaled MADs from the median.
    directions : default None
        For ``'mad'``: ``'both'``, ``'lower'`` or ``'higher'``, given as one string for all metrics
        or as a dict covering exactly the selected metrics. ``None`` uses ``'both'`` for
        ``nCount_*``/``nFeature_*`` and ``'higher'`` otherwise. Must be ``None`` for ``'fixed'``.
    log_columns : default None
        For ``'mad'``: subset of the selected metrics evaluated on the ``log10(x + 1)`` scale
        (values must be > -1). ``None`` uses the ``nCount_*``/``nFeature_*`` metrics among them; an
        empty sequence disables log scaling. Must be ``None`` for ``'fixed'``.
    min_cells : default 3
        Integer >= 1 (MAD only): minimum non-missing values per batch and metric; fewer raises an
        error.
    missing : default 'drop'
        Missing metric values: ``'drop'`` removes the cell, ``'keep'`` keeps it (unless it is an
        outlier on another metric), ``'error'`` raises.
    overwrite : default False
        Python bool. Must be ``True`` when a ``qc_filter`` record already exists.
    inplace : default False
        Python bool. ``True`` subsets the input (a wrapper's internal ``adata`` is replaced by the
        subset; a native AnnData is subset in place) and returns it. Not allowed with
        ``return_type='report'``.
    return_type : default 'object'
        ``'object'`` (filtered data), ``'report'`` (audit dict only; read-only) or ``'both'``.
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
    For ``'object'``, the filtered ``AnnData``/``sctidy_object``. For ``'report'``, a ``dict`` with
    keys ``config``, ``thresholds``, ``cells`` and ``summary``. For ``'both'``, a ``dict`` with
    keys ``object`` and ``report``.

    Examples
    --------
    >>> from sctidy.qc.filtering import filter_qc
    >>> adata = filter_qc(adata, method='fixed', thresholds={'nFeature_RNA': (200, None), 'pct_mt': (None, 20)})
    """
    return _filter_qc(data, method=method, thresholds=thresholds, qc_columns=qc_columns,
                      batch_column=batch_column, nmads=n_mads, directions=directions,
                      log_columns=log_columns, min_cells=min_cells, missing=missing,
                      overwrite=overwrite, inplace=inplace, return_type=return_type, min_floor=1,
                      min_diff=min_diff)


def _filter_qc(data, *, method, thresholds, qc_columns, batch_column, nmads, directions,
               log_columns, min_cells, missing, overwrite, inplace, return_type, min_floor,
               min_diff=None):
    """filter_qc engine. ``min_floor=0`` (R wrappers only) lets a batch without
    any valid value pass: its cells are all missing, as scuttle + R TRUE-fill."""
    from sctidy.core.tidy_object import sctidy_object
    for name, value in (('overwrite', overwrite), ('inplace', inplace)):
        if type(value) is not bool:
            raise TypeError(f'{name} must be Python bool')
    if return_type not in ('object', 'report', 'both'):
        raise ValueError("return_type must be 'object', 'report', or 'both'")
    if not isinstance(method, str) or method not in ('mad', 'fixed'):
        raise ValueError('method must be mad or fixed')
    if not isinstance(missing, str) or missing not in ('drop', 'keep', 'error'):
        raise ValueError('missing must be drop, keep or error')
    _positive_real(nmads, 'n_mads')
    if (isinstance(min_cells, (bool, np.bool_)) or not isinstance(min_cells, numbers.Integral)
            or min_cells < min_floor):
        raise ValueError(f'min_cells must be integer >={min_floor}, not bool')
    metrics, dirs, logs, fixed = _options(method, thresholds, qc_columns, directions, log_columns,
                                          qc_assay(data))
    diffs = _min_diffs(min_diff, metrics) if method == 'mad' else {}
    wrapper = isinstance(data, sctidy_object)
    a = data.adata if wrapper else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _memory_only(a)
    if inplace and a.is_view:
        raise ValueError('view inplace writes rejected; use inplace=False')
    _validate(a)
    frames = [a.obs, a.var]
    if a.raw is not None:
        _ids(a.raw.var_names, 'raw var_names')
        frames.append(a.raw.var)
    for frame in frames:
        if not frame.columns.is_unique or any(not isinstance(c, str) or not c.strip() for c in frame):
            raise ValueError('metadata column names must be unique nonblank strings')
    _qc_filter_registry(a, overwrite)
    if not a.n_obs:
        raise ValueError('cell axis is empty')
    if any(m not in a.obs for m in metrics):
        _check_assay_names([m for m in metrics if m not in a.obs], qc_assay(a))
        check_renamed([m for m in metrics if m not in a.obs], qc_assay(a))
        raise ValueError('selected QC metric missing from obs')
    batch = _batches(a, batch_column)
    values = {m: _numeric(a.obs[m], m) for m in metrics}
    for m in logs:
        if np.any(values[m] <= -1):
            raise ValueError(f'{m}: log10p1 requires raw values > -1')
    if missing == 'error' and any(np.isnan(v).any() for v in values.values()):
        raise ValueError('missing QC values with missing=error')
    cells = pd.DataFrame(index=a.obs_names.copy())
    cells.index.name = 'cell_id'
    cells['batch'] = batch.to_numpy(copy=True)
    reasons = [[] for _ in range(a.n_obs)]
    outlier = np.zeros(a.n_obs, dtype=bool)
    has_missing = np.zeros(a.n_obs, dtype=bool)
    rows = []
    collapsed = []
    floored = {}
    batches = pd.unique(batch)
    for m in metrics:
        cells['metric:' + m] = a.obs[m].array.copy()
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
            elif n < min_cells:
                raise ValueError(f'batch {b!r}, metric {m!r}: valid n={n} < min_cells={min_cells}')
            elif n == 0:
                # Only reachable with min_floor=0: every cell here is missing.
                lo = np.nan if dirs[m] in ('both', 'lower') else -np.inf
                hi = np.nan if dirs[m] in ('both', 'higher') else np.inf
            else:
                med, mad, lo, hi, floor = _floored_bounds(ev[valid], nmads, dirs[m], m, diffs, floored)
                if mad == 0 and not floor:
                    collapsed.append((b, m))
            lower[valid] = ev[valid] < lo
            upper[valid] = ev[valid] > hi
            rows.append(dict(batch=b, metric=m, scale='log10p1' if m in logs else 'raw',
                             direction=dirs[m], n_valid=n, n_missing=int((mask & na).sum()),
                             eval_median=med, eval_mad=mad, eval_lower=lo, eval_upper=hi,
                             raw_lower=_raw_bound(lo, m in logs), raw_upper=_raw_bound(hi, m in logs),
                             min_diff=diffs.get(m, 0.), min_diff_applied=bool(floor)))
        for flag, prefix in ((lower, 'lower'), (upper, 'upper'), (na, 'missing')):
            cells[f'{prefix}:{m}'] = flag
            for i in np.flatnonzero(flag):
                reasons[i].append(f'{prefix}:{m}')
        outlier |= lower | upper
        has_missing |= na
    keep = ~outlier & (~has_missing if missing == 'drop' else True)
    cells['keep'] = keep
    cells['is_outlier'] = outlier
    cells['has_missing'] = has_missing
    cells['reasons'] = [';'.join(r) for r in reasons]
    summary = pd.DataFrame([dict(batch=b, before=int((batch == b).sum()),
                                kept=int(keep[(batch == b).to_numpy()].sum()),
                                removed=int((~keep[(batch == b).to_numpy()]).sum())) for b in batches])
    config = dict(schema=1, method=method, qc_columns=metrics, directions=dirs,
                  log_columns=logs, missing=missing, n_before=a.n_obs,
                  n_kept=int(keep.sum()), n_removed=int((~keep).sum()))
    if method == 'fixed':
        config['thresholds'] = {m: [float(lo), float(hi)] for m, (lo, hi) in fixed.items()}
    if batch_column is not None:
        config['batch_column'] = batch_column
    if method == 'mad':
        config.update(nmads=float(nmads), min_cells=int(min_cells), mad_consistency=1.4826,
                      min_diff=dict(diffs))
    record = dict(config=config, thresholds=pd.DataFrame(rows), cells=cells, summary=summary)
    _min_diff_note(floored)          # also for read-only reports: a deviation from scuttle
    if return_type == 'report':
        if inplace:
            raise ValueError('report is read-only; inplace must be False')
        return record
    target = _candidate(a, keep, record)
    partial = []
    for m in metrics:
        if m in _PERCENTS and m + '_unknown' in a.obs:
            unknown = _numeric(a.obs[m + '_unknown'], m + '_unknown')
            if np.any(unknown > 0):
                partial.append(m)
    if collapsed:
        warnings.warn(f'MAD=0 for {len(collapsed)} batch/metric pairs; collapsed cutoffs are sensitive, '
                      'not statistical significance.', UserWarning, stacklevel=2)
    if partial:
        warnings.warn('Partial QC annotations: confirmed percentages are a lower bound; unknown counts '
                      'are not automatically excluded. Add fixed thresholds on *_unknown if needed.',
                      UserWarning, stacklevel=2)
    if not keep.all():
        from sctidy.core._adata_utils import _warn_downstream
        _warn_downstream(a, change='filter', context='filter_qc inherits induced graphs; raw retains all its features.')
    if inplace:
        if wrapper:
            data._adata = target
        else:
            # AnnData 0.12 standard private API; do not manipulate __dict__.
            a._inplace_subset_obs(keep)
            a.obs = target.obs
            a.var = target.var
            for key, value in target.obsm.items():
                if isinstance(value, pd.DataFrame):
                    a.obsm[key] = value
            if a.raw is not None:
                for name in target.raw.var:
                    a.raw.var[name] = target.raw.var[name]
                for key, value in target.raw.varm.items():
                    if isinstance(value, pd.DataFrame):
                        a.raw.varm[key] = value
            a.uns = target.uns
        result = data
    else:
        result = sctidy_object(target, validate=False) if wrapper else target
    if return_type == 'both':
        return {'object': result, 'report': record}
    return result




# ---------------------------------------------------------------------------
# R run_qc_report.R entry points (preview / filter / report).
# ---------------------------------------------------------------------------
def _r_qc_options(qc_columns, batch_column, directions, log_columns, assay='RNA'):
    """R prepare_qc argument contract -> (metrics, directions dict, logs).

    ``None`` resolves from the assay: qc_columns by ``_default_metrics``, directions ``'both'``
    for ``nCount_*``/``nFeature_*`` and ``'higher'`` otherwise, log_columns the ``nCount_*``/
    ``nFeature_*`` metrics (R's defaults for the RNA metrics).
    A length-1 ``directions`` (or a plain string) is recycled as in R.
    Duplicated log_columns (R would log-transform twice) and QC/batch names that
    collide with the qc_table columns (cell_id, is_outlier, outlier_*, missing_*)
    are rejected rather than reproduced.
    """
    if isinstance(qc_columns, str) or isinstance(log_columns, str):
        raise ValueError('qc_columns and log_columns must be sequences of column names')
    metrics = list(_default_metrics(assay)) if qc_columns is None else _names(qc_columns, 'qc_columns')
    if batch_column is not None and (not isinstance(batch_column, str) or not batch_column.strip()):
        raise ValueError('batch_column must be None or one nonblank column name')
    if directions is None:
        directions = ['both' if m.startswith(_COUNT_PREFIXES) else 'higher' for m in metrics]
    if log_columns is None:
        log_columns = [m for m in metrics if m.startswith(_COUNT_PREFIXES)]
    dirs = [directions] if isinstance(directions, str) else directions
    if isinstance(dirs, (Sequence, pd.Index, np.ndarray)):
        dirs = list(dirs)
    if (not isinstance(dirs, list) or any(not isinstance(d, str) or d not in _DIRECTIONS for d in dirs)
            or len(dirs) not in (1, len(metrics))):
        raise ValueError("directions must have length 1 or the same length as qc_columns, and "
                         "contain only 'both', 'lower', or 'higher'")
    if len(dirs) == 1:
        dirs = dirs * len(metrics)
    logs = _names(log_columns, 'log_columns', empty=True)
    if not set(logs) <= set(metrics):
        raise ValueError('log_columns must contain only names from qc_columns')
    _r_reserved(metrics, batch_column)
    return metrics, dict(zip(metrics, dirs)), logs


def _r_reserved(metrics, batch_column):
    for name in metrics + ([batch_column] if batch_column is not None else []):
        if name in ('cell_id', 'is_outlier') or name.startswith(('outlier_', 'missing_')):
            raise ValueError(f'{name!r} collides with R qc_table columns')


def _r_fixed_thresholds(fixed_thresholds, batch_column):
    """R validate_seurat_qc_fixed_thresholds -> {metric: (lower, upper)} with None for an open side.

    Accepts a nonempty mapping ``metric -> (min, max)`` on the raw scale; ``None`` or NaN
    (R ``NA``) disables a side, at least one side must be finite and ``min <= max``.
    """
    if not isinstance(fixed_thresholds, Mapping) or not fixed_thresholds:
        raise ValueError('fixed_thresholds must be a nonempty mapping, e.g. '
                         "{'nFeature_RNA': (200, 6000), 'pct_mt': (None, 20)}")
    metrics = _names(list(fixed_thresholds), 'fixed_thresholds names')
    out = {}
    for metric in metrics:
        pair = fixed_thresholds[metric]
        if isinstance(pair, (str, bytes)) or not isinstance(pair, (Sequence, np.ndarray)) or len(pair) != 2:
            raise ValueError(f'fixed_thresholds[{metric!r}] must be (min, max); use None for no bound')
        bounds = []
        for value in pair:
            if value is None or (isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))
                                 and np.isnan(value)):
                bounds.append(None)
            elif (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
                    or not np.isfinite(value)):
                raise ValueError(f'fixed_thresholds[{metric!r}] bounds must be finite numbers or None')
            else:
                bounds.append(float(value))
        if bounds == [None, None]:
            raise ValueError(f'fixed_thresholds[{metric!r}] needs at least one finite bound')
        if None not in bounds and bounds[0] > bounds[1]:
            raise ValueError(f'fixed_thresholds[{metric!r}] has min > max')
        out[metric] = tuple(bounds)
    _r_reserved(metrics, batch_column)
    return out


def _r_native(data):
    from sctidy.core.tidy_object import sctidy_object
    a = data.adata if isinstance(data, sctidy_object) else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    return a


def _r_engine(data, metrics, batch_column, nmads, dirs, logs, *, overwrite, inplace, return_type,
              fixed=None, min_diff=None):
    if fixed is not None:
        # R fixed thresholds: inclusive raw-scale bounds; nmads/directions/log_columns unused.
        return _filter_qc(data, method='fixed', thresholds=fixed, qc_columns=None,
                          batch_column=batch_column, nmads=1, directions=None, log_columns=None,
                          min_cells=0, missing='drop', overwrite=overwrite, inplace=inplace,
                          return_type=return_type, min_floor=0)
    return _filter_qc(data, method='mad', thresholds=None, qc_columns=metrics,
                      batch_column=batch_column, nmads=nmads, directions=dirs, log_columns=logs,
                      min_cells=0, missing='drop', overwrite=overwrite, inplace=inplace,
                      return_type=return_type, min_floor=0, min_diff=min_diff)


def _r_columns(a, metrics, batch_column):
    columns = list(dict.fromkeys(metrics + ([batch_column] if batch_column is not None else [])))
    absent = [c for c in columns if c not in a.obs]
    if absent:
        _check_assay_names(absent, qc_assay(a))
        check_renamed(absent, qc_assay(a))
        if absent == [batch_column]:
            raise _missing_batch(batch_column)
        raise ValueError(f'The following columns are missing from obs: {", ".join(absent)}')
    return columns


def _computable_qc(assay):
    """QC columns that the R workflow creates on import; computed here when absent."""
    return (f'nCount_{assay}', f'nFeature_{assay}', 'pct_mt')


def _check_assay_names(absent, assay):
    """Absent nCount_/nFeature_ names of the other assay (``nCount_RNA`` on spots) raise."""
    for name in absent:
        match = re.fullmatch(r'n(Count|Feature)_(RNA|Spatial)', name) if isinstance(name, str) else None
        if match and match.group(2) != assay:
            raise ValueError(f"{name!r} is not in obs: this object's assay is {assay!r}, so its count "
                             f"metrics are 'nCount_{assay}' and 'nFeature_{assay}'")


def _mito_genes(var, pattern):
    """Mask of the mitochondrial genes (``pattern``) on the feature IDs, else on the first gene-symbol
    column that add_qc_metrics also reads; None when no name matches."""
    from sctidy.qc.metrics import _SYMBOL_COLUMNS
    for names in [var.index] + [var[c] for c in _SYMBOL_COLUMNS if c in var]:
        mask = pd.Index(names.astype(str)).str.contains(pattern, regex=True)
        if mask.any():
            return mask
    return None


def _qc_values(a, missing, caller):
    """nCount_<assay> / nFeature_<assay> / pct_mt (those in ``missing``) from the raw counts."""
    from sctidy.core._adata_utils import _counts
    from sctidy.core._sources import COUNTS, resolve_source
    assay = qc_assay(a)
    n_count, n_feature = f'nCount_{assay}', f'nFeature_{assay}'
    hint = (f'add them first: {n_count}/{n_feature} as the per-cell count sum and number of '
            "detected genes, pct_mt with add_qc_metrics(source='layer:counts', species=...)")
    try:
        source = resolve_source(a, None, COUNTS)
    except ValueError as exc:
        raise ValueError(f'{caller}: obs lacks {", ".join(missing)} and no raw counts source is '
                         f'registered to compute them ({exc}); {hint}') from exc
    counts, var = _counts(a, source)
    totals = np.asarray(counts.sum(axis=1), dtype=float).ravel()
    values, note = {}, {'columns': list(missing), 'source': source}
    if n_count in missing:
        values[n_count] = totals
    if n_feature in missing:
        values[n_feature] = np.asarray((counts > 0).sum(axis=1)).ravel().astype(np.int64)
    if 'pct_mt' in missing:
        from sctidy.core._species import mitochondrial_pattern, resolve_species
        species = resolve_species(None, a, caller=f'{caller} (computing pct_mt)', accepts_species=False)
        pattern = mitochondrial_pattern(species)
        mask = _mito_genes(var, pattern)
        if mask is None:
            raise ValueError(f"{caller}: obs lacks pct_mt and no gene matches the {species} "
                             f"mitochondrial pattern {pattern!r}; " + hint)
        mito = np.asarray(counts[:, np.flatnonzero(mask)].sum(axis=1), dtype=float).ravel()
        values['pct_mt'] = np.full(a.n_obs, np.nan)
        np.divide(100. * mito, totals, out=values['pct_mt'], where=totals != 0)
        note.update(species=species, pattern=pattern,
                    n_mitochondrial_genes=int(mask.sum()))
    return values, note


def _note_text(note):
    text = f"{', '.join(note['columns'])} from {note['source']}"
    if 'species' in note:
        text += (f" (pct_mt: {note['n_mitochondrial_genes']} genes matching "
                 f"{note['pattern']!r}, {note['species']})")
    return text


@contextmanager
def _computed_qc_columns(a, metrics, caller, *, keep=False):
    """Add the default QC columns that ``metrics`` need and obs lacks, for the block only.

    ``nCount_<assay>``, ``nFeature_<assay>`` and ``pct_mt`` are computed from the registered raw
    counts and removed again on exit, so the input is unchanged; with ``keep=True`` (in-place
    filtering) they stay when the block succeeds. Count names of the other assay raise. Yields
    a note (columns, source, species) or None when nothing was missing.
    """
    _check_assay_names([m for m in metrics if m not in a.obs], qc_assay(a))
    missing = [m for m in _computable_qc(qc_assay(a)) if m in metrics and m not in a.obs]
    if not missing:
        yield None
        return
    if a.is_view:
        raise ValueError(f'{caller}: obs lacks {", ".join(missing)}; pass a copy of the view so '
                         'they can be computed')
    values, note = _qc_values(a, missing, caller)
    for name, value in values.items():
        a.obs[name] = value
    done = False
    try:
        yield note
        done = True
    finally:
        if not (keep and done):
            a.obs.drop(columns=[c for c in missing if c in a.obs], inplace=True)


def _record_computed(obj, note):
    """Store the computed-columns note in the filter audit of the result."""
    if note is not None:
        adata = _r_native(obj)
        record = dict(_registry.section(adata, _registry.QC_FILTER))
        config = dict(record.get('config', {}))
        config['computed_qc_columns'] = note
        record['config'] = config
        _registry.set_field(adata, _registry.QC_FILTER, record)


def _r_qc_table(frame, report, metrics):
    """R filter_qc_mad qc_table: cell_id, QC (+batch) columns, outlier_*, missing_*, is_outlier.

    outlier_<m> is TRUE for a MAD outlier or a missing value (R fills NA flags
    with TRUE); missing_<m> marks the missing value itself.
    """
    cells = report['cells']
    table = pd.DataFrame({'cell_id': frame.index.to_numpy(dtype=object, copy=True)})
    for column in frame:
        table[column] = frame[column].reset_index(drop=True)
    for m in metrics:
        table['outlier_' + m] = (cells['lower:' + m] | cells['upper:' + m]
                                 | cells['missing:' + m]).to_numpy(dtype=bool)
    for m in metrics:
        table['missing_' + m] = cells['missing:' + m].to_numpy(dtype=bool)
    table['is_outlier'] = table[['outlier_' + m for m in metrics]].any(axis=1)
    return table


def _r_thresholds(report, logs, batch_column, fixed):
    """R filter_qc_mad ``thresholds``: metric, batch, method, scale, lower, upper.

    MAD: one row per metric x batch (first-appearance order; batch NA without
    batch_column), bounds back-transformed ``10^t - 1`` for log10(x+1) metrics.
    Fixed: one row per metric with batch NA. NA = no bound on that side, or a
    batch without any valid value.
    """
    def raw(v, logged):
        v = np.nan if v is None else float(v)
        if not np.isfinite(v):
            return np.nan
        return 10. ** v - 1. if logged else v
    rows = []
    if fixed is not None:
        for m, (lo, hi) in fixed.items():
            rows.append(dict(metric=m, batch=None, method='fixed', scale='raw',
                             lower=raw(lo, False), upper=raw(hi, False)))
    else:
        for t in report['thresholds'].itertuples(index=False):
            logged = t.metric in logs
            empty = t.n_valid == 0
            rows.append(dict(metric=t.metric, batch=None if batch_column is None else str(t.batch),
                             method='mad', scale='log10(x+1)' if logged else 'raw',
                             lower=np.nan if empty else raw(t.eval_lower, logged),
                             upper=np.nan if empty else raw(t.eval_upper, logged)))
    out = pd.DataFrame(rows, columns=['metric', 'batch', 'method', 'scale', 'lower', 'upper'])
    out['batch'] = out['batch'].astype(object)
    return out.astype({'lower': float, 'upper': float})


@single_threaded
@single_cell_only
def preview_qc_mad(data, *, qc_columns=None, batch_column='sample_id', n_mads=4,
                      directions=None, log_columns=None, min_diff='auto'):
    """R preview_qc_mad as a table instead of printed text; read-only.

    One row per metric x batch (metrics in qc_columns order, batches in
    first-appearance order; ``all_cells`` without batch_column). Columns:
    min/median/mean/max of the non-missing raw values, scuttle MAD bounds shown
    on the raw scale (R ``10^t - 1`` for log10(x+1) metrics; -inf/inf when the
    side is unused), lower_n/upper_n outlier counts, missing count and the
    evaluation-scale bounds. A batch without any valid value gives NaN/NA, as
    R prints NA. No file is written. Defaults follow the assay (see
    filter_qc_mad). Absent nCount_<assay>/nFeature_<assay>/pct_mt are computed
    from the registered counts for the preview only (printed).

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` with the metrics in ``obs``.
    qc_columns : default None
        Sequence of unique obs metric columns. ``None`` uses the assay defaults: ``('nFeature_RNA',
        'nCount_RNA', 'pct_mt')`` for RNA, ``('nFeature_Spatial', 'nCount_Spatial')`` for Spatial
        (spots are not filtered on ``pct_mt`` unless it is listed). Names that collide with
        qc_table columns (``cell_id``, ``is_outlier``, ``outlier_*``, ``missing_*``) are rejected.
    batch_column : default 'sample_id'
        Obs column defining batches, or ``None`` for one batch (``all_cells``).
    n_mads : default 4
        Finite positive number of scaled MADs.
    directions : default None
        Per-metric ``'both'``/``'lower'``/``'higher'``; length 1 (or a string) is recycled,
        otherwise length must equal ``qc_columns``. ``None`` uses ``'both'`` for
        ``nCount_*``/``nFeature_*`` and ``'higher'`` otherwise (R's ``('both', 'both', 'higher')``
        for the RNA defaults).
    log_columns : default None
        Subset of ``qc_columns`` evaluated on ``log10(x + 1)``. ``None`` uses the
        ``nCount_*``/``nFeature_*`` metrics among them. Duplicates are rejected.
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
    ``pandas.DataFrame`` with one row per metric x batch and columns ``metric``, ``direction``,
    ``scale``, ``batch``, ``min``, ``median``, ``mean``, ``max``, ``lower``, ``lower_n``,
    ``upper``, ``upper_n``, ``missing``, ``eval_lower``, ``eval_upper`` (bounds shown on the raw
    scale in ``lower``/``upper``, on the evaluation scale in ``eval_*``).

    Examples
    --------
    >>> from sctidy.qc.filtering import preview_qc_mad
    >>> qc_preview = preview_qc_mad(adata, batch_column='sample', n_mads=4)
    """
    _positive_real(n_mads, 'n_mads')
    a = _r_native(data)
    metrics, dirs, logs = _r_qc_options(qc_columns, batch_column, directions, log_columns,
                                        qc_assay(a))
    with _computed_qc_columns(a, metrics, 'preview_qc_mad') as note:
        if note is not None:
            print(f'preview_qc_mad: computed {_note_text(note)}')
        _r_columns(a, metrics, batch_column)
        report = _r_engine(data, metrics, batch_column, n_mads, dirs, logs,
                           overwrite=True, inplace=False, return_type='report', min_diff=min_diff)
    cells = report['cells']
    batch = cells['batch'].to_numpy()
    rows = []
    for t in report['thresholds'].itertuples(index=False):
        m, logged = t.metric, t.metric in logs
        mask = batch == t.batch
        valid = mask & ~cells['missing:' + m].to_numpy(dtype=bool)
        row = dict(metric=m, direction=t.direction, scale='log10(x+1)' if logged else 'raw',
                   batch=t.batch, min=np.nan, median=np.nan, mean=np.nan, max=np.nan,
                   lower=np.nan, lower_n=pd.NA, upper=np.nan, upper_n=pd.NA,
                   missing=int(t.n_missing), eval_lower=np.nan, eval_upper=np.nan)
        if valid.any():
            raw = cells['metric:' + m].to_numpy(dtype=float, na_value=np.nan)[valid]

            def shown(v):
                if np.isinf(v) or not logged:
                    return float(v)
                return 10. ** v - 1.                      # R show_threshold: 10^value - 1
            row.update(min=float(raw.min()), median=float(np.median(raw)),
                       mean=r_mean(raw), max=float(raw.max()),
                       lower=shown(t.eval_lower), upper=shown(t.eval_upper),
                       lower_n=int((cells['lower:' + m].to_numpy(dtype=bool) & mask).sum()),
                       upper_n=int((cells['upper:' + m].to_numpy(dtype=bool) & mask).sum()),
                       eval_lower=float(t.eval_lower), eval_upper=float(t.eval_upper))
        rows.append(row)
    out = pd.DataFrame(rows)
    for column in ('lower_n', 'upper_n'):
        out[column] = out[column].astype('Int64')
    return out


@sctidy_io
@single_threaded
@single_cell_only
def filter_qc_mad(data, *, qc_columns=None, batch_column='sample_id', n_mads=4,
                     directions=None, log_columns=None, return_table=True,
                     fixed_thresholds=None, overwrite=False, inplace=False, min_diff='auto'):
    """R filter_qc_mad: per-batch scuttle MAD filter (or fixed thresholds) on obs metrics.

    log10(x+1) for log_columns; strict bounds (boundary cells kept); a missing
    metric value removes the cell; a batch whose metric is entirely missing is
    removed instead of raising (no min_cells). With ``fixed_thresholds`` the
    cells outside inclusive raw-scale bounds are removed instead (values equal to
    a bound are kept; missing values are removed). Removing every cell raises, as
    the R Seurat subset does. Returns ``{'obj_filtered', 'qc_table',
    'outlier_cells', 'thresholds'}`` (return_table=True) or the filtered object.
    The object carries the filter_qc audit in ``uns['sctidy']['qc_filter']``.
    Defaults follow ``qc_assay``: R's nFeature_RNA/nCount_RNA/pct_mt for RNA,
    nFeature_Spatial/nCount_Spatial for spots (not removed on pct_mt unless it
    is selected). Absent nCount_<assay>/nFeature_<assay>/pct_mt are computed
    from the registered raw counts (pct_mt from ``MT-``/``mt-`` genes), printed and recorded in
    ``config['computed_qc_columns']``; the input gets them only with inplace=True.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` with the metrics in ``obs``.
    qc_columns : default None
        Obs metric columns. ``None`` uses the assay defaults: ``('nFeature_RNA', 'nCount_RNA',
        'pct_mt')`` for RNA, ``('nFeature_Spatial', 'nCount_Spatial')`` for Spatial (spots are not
        filtered on ``pct_mt`` unless it is listed). Same collision rules as ``preview_qc_mad``.
    batch_column : default 'sample_id'
        Obs column defining batches (default: per-sample bounds, as in ``preview_qc_mad``), or
        ``None`` for one batch. A column absent from ``obs`` raises and names it; pass ``None`` or
        the column that labels the samples.
    n_mads : default 4
        Finite positive number of scaled MADs.
    directions : default None
        Per-metric ``'both'``/``'lower'``/``'higher'``; length 1 (or a string) is recycled,
        otherwise length must equal ``qc_columns``. ``None`` uses ``'both'`` for
        ``nCount_*``/``nFeature_*`` and ``'higher'`` otherwise (R's ``('both', 'both', 'higher')``
        for the RNA defaults).
    log_columns : default None
        Subset of ``qc_columns`` evaluated on ``log10(x + 1)``. ``None`` uses the
        ``nCount_*``/``nFeature_*`` metrics among them.
    return_table : default True
        Python bool. ``True`` returns the dict with the qc_table; ``False`` returns only the
        filtered object.
    fixed_thresholds : default None
        ``None`` uses MAD outliers. A nonempty mapping ``{metric: (min, max)}`` on the raw scale
        (``None``/NaN for an open side, at least one finite bound, ``min <= max``) switches to
        inclusive fixed thresholds for those columns only; ``qc_columns``, ``n_mads``,
        ``directions`` and ``log_columns`` are then ignored, as in R.
    overwrite : default False
        Must be ``True`` when a ``qc_filter`` record already exists.
    inplace : default False
        When ``True``, the input is filtered in place (checked first on a read-only report so an
        all-removed result leaves it untouched).
    min_diff : default 'auto'
        MAD bounds only (ignored with ``fixed_thresholds``). Minimum distance of a MAD bound from
        the batch median, on the evaluation scale (scuttle ``isOutlier(min.diff)``). ``'auto'``
        sets 1 percentage point for ``pct_mt`` when it is selected: in single-nucleus data most
        nuclei have ``pct_mt`` near 0, so the plain MAD upper bound collapses to about 0 and
        removes many nuclei. ``None`` keeps the plain MAD bounds (scuttle default); a dict
        ``{metric: value}`` (finite, >= 0) sets it per selected metric. Widened bounds are marked
        ``min_diff_applied`` in the audit thresholds and reported in one warning.

    Returns
    -------
    With ``return_table=True``, a ``dict`` with keys ``obj_filtered`` (filtered object),
    ``qc_table`` (DataFrame: ``cell_id``, the QC and batch columns, ``outlier_<metric>`` (outlier
    or missing), ``missing_<metric>``, ``is_outlier``), ``outlier_cells`` (list of cell IDs) and
    ``thresholds`` (DataFrame: ``metric``, ``batch`` (``None`` without batch or for fixed
    thresholds), ``method`` (``'mad'``/``'fixed'``), ``scale``, ``lower``, ``upper`` on the raw
    scale; NaN = no bound, or a batch without valid values). Otherwise the filtered object.

    Examples
    --------
    >>> from sctidy.qc.filtering import filter_qc_mad
    >>> qc_result = filter_qc_mad(adata, batch_column='sample', n_mads=4)
    >>> fixed = filter_qc_mad(adata, fixed_thresholds={'nFeature_RNA': (200, 6000), 'pct_mt': (None, 20)})
    """
    if type(return_table) is not bool:
        raise TypeError('return_table must be Python bool')
    if batch_column is not None and (not isinstance(batch_column, str) or not batch_column.strip()):
        raise ValueError('batch_column must be None or one nonblank column name')
    a = _r_native(data)
    if fixed_thresholds is None:
        _positive_real(n_mads, 'n_mads')
        metrics, dirs, logs = _r_qc_options(qc_columns, batch_column, directions, log_columns,
                                            qc_assay(a))
        fixed = None
    else:
        fixed = _r_fixed_thresholds(fixed_thresholds, batch_column)
        metrics, dirs, logs = list(fixed), None, []
    with _computed_qc_columns(a, metrics, 'filter_qc_mad', keep=inplace) as note:
        if note is not None:
            print(f'filter_qc_mad: computed {_note_text(note)}')
        result = _filter_qc_mad(data, a, metrics, batch_column, n_mads, dirs, logs, fixed,
                                return_table, overwrite, inplace, min_diff)
    _record_computed(result['obj_filtered'] if return_table else result, note)
    return result


def _filter_qc_mad(data, a, metrics, batch_column, n_mads, dirs, logs, fixed, return_table,
                   overwrite, inplace, min_diff=None):
    frame = a.obs[_r_columns(a, metrics, batch_column)].copy(deep=True)
    args = (data, metrics, batch_column, n_mads, dirs, logs)
    # In place: decide on a read-only report first so an all-removed input stays untouched.
    report = (_r_engine(*args, overwrite=overwrite, inplace=False, return_type='report', fixed=fixed,
                        min_diff=min_diff)
              if inplace else None)
    if report is not None and report['config']['n_kept'] == 0:
        raise ValueError('QC filtering removed all cells (R subset: No cells found).')
    if inplace:
        obj = _r_engine(*args, overwrite=overwrite, inplace=True, return_type='object', fixed=fixed,
                        min_diff=min_diff)
    else:
        both = _r_engine(*args, overwrite=overwrite, inplace=False, return_type='both', fixed=fixed,
                         min_diff=min_diff)
        obj, report = both['object'], both['report']
        if report['config']['n_kept'] == 0:
            raise ValueError('QC filtering removed all cells (R subset: No cells found).')
    if not return_table:
        return obj
    table = _r_qc_table(frame, report, metrics)
    return {'obj_filtered': obj, 'qc_table': table,
            'outlier_cells': table.loc[table.is_outlier, 'cell_id'].tolist(),
            'thresholds': _r_thresholds(report, logs, batch_column, fixed)}


@sctidy_io
@single_threaded
@single_cell_only
def run_qc_report(data, *, sample_name='sample', qc_columns=None,
                         batch_column='sample_id', n_mads=4, directions=None,
                         log_columns=None, scatter_x=None, scatter_y=None,
                         facet_column=None, fixed_thresholds=None, overwrite=False, min_diff='auto'):
    """R run_qc_report's returned list as one dict; input unchanged.

    Keys: sample_name, params (qc_cols, batch_col, nmads, directions as given,
    log_cols, fixed_thresholds, min_diff), obj_filtered (a sctidy_object for one object,
    AnnData included; a sctidy_dict for a mapping; all obs columns kept, e.g.
    scDblFinder_score/scDblFinder_class), qc_table,
    outlier_cells, thresholds, summary_table, metric_summary_table,
    batch_summary_table (None without batch_column) and plots {scatter, violin,
    density, before, after} (plotnine). before/after are dicts: 'all' pools all
    samples as in R, plus one QC overview per sample ({sample_id: figure}, that
    sample's cutoffs, before and after on shared axes), each one row: the
    raw-scale metric panels (pct_mt x axis cut to the bulk of cells), the QC
    scatter and the linear-fit scatter (display only). R's printed preview
    (``verbose``) and file outputs (output_directory/prefix/save_plot/
    save_table/plot size) are not part of this API: use preview_qc_mad and
    save explicitly. Defaults follow the assay as in filter_qc_mad (spatial
    overviews add the pct_mt distribution without a cutoff). Absent
    nCount_<assay>/nFeature_<assay>/pct_mt among the QC metrics and scatter
    axes are computed as in filter_qc_mad and kept in obj_filtered.

    A mapping ``{sample_id: object}`` (e.g. the ``sctidy_dict`` from
    ``remove_doublets_scdblfinder``) is filtered sample by sample, with the
    same MAD bounds as one merged object with ``batch_column``, without merging
    the expression matrices. ``obj_filtered`` is then a ``sctidy_dict``
    ``{sample_id: sctidy_object}`` and the tables and pooled plots cover all
    samples (see Returns).

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` with at least one cell and the metrics in ``obs``, or a
        non-empty mapping ``{sample_id: AnnData or sctidy_object}`` such as a ``sctidy_dict``.
    sample_name : default 'sample'
        Non-empty string stored as ``sample_name`` and as ``sample_id`` in the summary table (for a
        mapping: the title of the pooled plots; the summary table uses the mapping keys).
    qc_columns : default None
        Obs metric columns. ``None`` uses the assay defaults: ``('nFeature_RNA', 'nCount_RNA',
        'pct_mt')`` for RNA, ``('nFeature_Spatial', 'nCount_Spatial')`` for Spatial (spots are not
        filtered on ``pct_mt`` unless it is listed).
    batch_column : default 'sample_id'
        Obs column defining batches; ``None`` for one batch (then ``batch_summary_table`` is
        ``None``). Required for a mapping: present in every sample, no label in two samples.
    n_mads : default 4
        Finite positive number of scaled MADs.
    directions : default None
        Per-metric ``'both'``/``'lower'``/``'higher'``; length 1 (or a string) is recycled,
        otherwise length must equal ``qc_columns``. ``None`` uses ``'both'`` for
        ``nCount_*``/``nFeature_*`` and ``'higher'`` otherwise (R's ``('both', 'both', 'higher')``
        for the RNA defaults).
    log_columns : default None
        Subset of ``qc_columns`` evaluated on ``log10(x + 1)``. ``None`` uses the
        ``nCount_*``/``nFeature_*`` metrics among them.
    scatter_x : default None
        Obs metric for the x axis of the before/after scatter plot; ``None`` uses
        ``nCount_<assay>``. Computed like the QC metrics when absent.
    scatter_y : default None
        Obs metric for the y axis of the scatter plot; ``None`` uses ``nFeature_<assay>``.
    facet_column : default None
        Optional categorical obs column used as an additional facet in all three plots.
    fixed_thresholds : default None
        ``None`` keeps MAD filtering. A mapping ``{metric: (min, max)}`` switches to inclusive
        fixed thresholds (see ``filter_qc_mad``); ``qc_columns`` then become its names,
        ``log_columns`` empty and ``directions`` ``'both'``, as in R.
    overwrite : default False
        Forwarded to ``filter_qc_mad``; must be ``True`` when a ``qc_filter`` record already
        exists.
    min_diff : default 'auto'
        MAD bounds only (ignored with ``fixed_thresholds``). Minimum distance of a MAD bound from
        the batch median, on the evaluation scale (scuttle ``isOutlier(min.diff)``). ``'auto'``
        sets 1 percentage point for ``pct_mt`` when it is selected: in single-nucleus data most
        nuclei have ``pct_mt`` near 0, so the plain MAD upper bound collapses to about 0 and
        removes many nuclei. ``None`` keeps the plain MAD bounds (scuttle default); a dict
        ``{metric: value}`` (finite, >= 0) sets it per selected metric. Widened bounds are marked
        ``min_diff_applied`` in the audit thresholds and reported in one warning.

    Returns
    -------
    ``sctidy_dict`` with keys ``sample_name``, ``params`` (``qc_cols``, ``batch_col``, ``n_mads``,
    ``directions``, ``log_cols``, ``fixed_thresholds``: ``None`` or ``{metric: (min, max)}`` with
    ``None`` for an open side, ``min_diff``: the resolved ``{metric: value}``, ``None`` with fixed
    thresholds), ``obj_filtered`` (a ``sctidy_object`` for one object, AnnData included; a
    ``sctidy_dict`` for a mapping, see below; all ``obs`` columns kept), ``qc_table``,
    ``outlier_cells``, ``thresholds`` (as in ``filter_qc_mad``), ``summary_table``,
    ``metric_summary_table``, ``batch_summary_table`` (``None`` without ``batch_column``) and
    ``plots``: plotnine ``scatter``, ``violin``, ``density``; ``before`` and ``after``, each a dict
    of ``plot_qc_overview`` figures: ``'all'`` pools all samples on shared axes, followed by one
    entry per ``batch_column`` level as ``str`` (one entry keyed ``sample_name`` when
    ``batch_column`` is ``None``; ``after[sample_id]`` is ``None`` for a sample with no cells
    left), drawn with that sample's cutoffs and with before/after on shared axes. A sample named
    ``'all'`` raises ``ValueError``. Each overview is one row of panels; the ``pct_mt``
    distribution x axis is cut to the bulk of cells and ``pct_mt`` is on a square-root axis in the
    scatter. For a mapping: ``obj_filtered`` is a ``sctidy_dict`` ``{sample_id: sctidy_object}`` in
    input order, ``outlier_cells`` a ``sctidy_dict`` ``{sample_id: [cell IDs]}``, ``summary_table``
    has one row per sample, ``qc_table``/``thresholds``/``batch_summary_table`` are the per-sample
    tables stacked in input order (cell IDs as in each sample), ``metric_summary_table`` counts all
    cells, and the plots are those of the merged object: ``'all'`` overviews and the
    ``scatter``/``violin``/``density`` plots pool every sample. A sample that QC empties raises
    ``ValueError`` naming it.

    Examples
    --------
    >>> from sctidy.qc.filtering import run_qc_report
    >>> qc_report = run_qc_report(adata, sample_name='pbmc', batch_column='sample')
    >>> qc_report['plots']['after']['donorA']
    >>> qc = run_qc_report(cleaned)   # {sample_id: sctidy_object} -> obj_filtered is a sctidy_dict
    """
    if not isinstance(sample_name, str) or not sample_name:
        raise ValueError('sample_name must be one non-empty string')
    _positive_real(n_mads, 'n_mads')
    assay = _report_assay(data)
    fixed = None
    if fixed_thresholds is not None:
        fixed = _r_fixed_thresholds(fixed_thresholds, batch_column)
        metrics, log_columns = list(fixed), []
        given_dirs = ['both'] * len(fixed)
    else:
        metrics, dirs, log_columns = _r_qc_options(qc_columns, batch_column, directions,
                                                   log_columns, assay)
        given_dirs = ([directions] if isinstance(directions, str) else list(directions)
                      if directions is not None else [dirs[m] for m in metrics])
    options = dict(qc_columns=metrics, batch_column=batch_column, n_mads=n_mads,
                   directions=given_dirs, log_columns=log_columns, return_table=True,
                   fixed_thresholds=fixed, overwrite=overwrite, min_diff=min_diff)
    scatter_x = f'nCount_{assay}' if scatter_x is None else scatter_x
    scatter_y = f'nFeature_{assay}' if scatter_y is None else scatter_y
    params = {'qc_cols': metrics, 'batch_col': batch_column, 'nmads': n_mads,
              'directions': given_dirs, 'log_cols': list(log_columns), 'fixed_thresholds': fixed,
              'min_diff': None if fixed is not None else _min_diffs(min_diff, metrics)}
    # The scatter metrics are computed like the QC metrics when absent (plots need them too).
    needed = list(dict.fromkeys(metrics + [scatter_x, scatter_y]))
    look = dict(metrics=metrics, log_columns=log_columns, batch_column=batch_column,
                scatter_x=scatter_x, scatter_y=scatter_y, facet_column=facet_column,
                assay=assay, needed=needed)
    if isinstance(data, Mapping):
        return _qc_report_samples(data, sample_name, options, params, look)

    a = _r_native(data)
    if not a.n_obs:
        raise ValueError('data must contain at least one cell')
    with _computed_qc_columns(a, needed, 'run_qc_report') as note:
        if note is not None:
            print(f'run_qc_report: computed {_note_text(note)}')
        out = _qc_report_one(data, a, sample_name, options, params, look, metrics, batch_column)
    _record_computed(out['obj_filtered'], note)
    return out


def _report_assay(data):
    """qc_assay of the object, or the one assay shared by every sample of a mapping."""
    if not isinstance(data, Mapping):
        return qc_assay(data)
    assays = {qc_assay(value) for value in data.values()}
    if len(assays) > 1:
        raise ValueError('the samples mix RNA and Spatial assays; run run_qc_report on each '
                         'assay separately')
    return assays.pop() if assays else 'RNA'


def _qc_report_one(data, a, sample_name, options, params, look, metrics, batch_column):
    from sctidy.qc.plotting import prepare_qc_plots
    from sctidy.core.tidy_object import sctidy_object
    res = filter_qc_mad(data, **options)
    table, outliers, thresholds = res['qc_table'], res['outlier_cells'], res['thresholds']
    after = _r_native(res['obj_filtered'])
    summary = _qc_summary(sample_name, a.n_obs, len(outliers), after.n_obs)
    if batch_column is None:
        groups = [(sample_name, np.ones(a.n_obs, dtype=bool), np.ones(after.n_obs, dtype=bool))]
    else:
        groups = _qc_groups(a, after, batch_column)
    _no_sample_named_all(sid for sid, _, _ in groups)
    setup = _qc_overview_setup(a.obs, look)
    plots = _qc_pooled_plots(a, after, prepare_qc_plots(a.obs, table[['cell_id', 'is_outlier']]),
                             thresholds, sample_name, setup, look)
    _qc_group_overviews(plots, a, after, thresholds, groups, setup)
    # obj_filtered is always a sctidy_object (all obs columns kept, e.g. scDblFinder calls).
    obj_filtered = res['obj_filtered']
    if not isinstance(obj_filtered, sctidy_object):
        obj_filtered = sctidy_object(obj_filtered, validate=False)
    return {'sample_name': sample_name, 'params': params, 'obj_filtered': obj_filtered,
            'qc_table': table, 'outlier_cells': outliers, 'thresholds': thresholds,
            'summary_table': summary,
            'metric_summary_table': _qc_metric_summary(table, metrics),
            'batch_summary_table': _qc_batch_summary(table, metrics, batch_column),
            'plots': _plot_order(plots)}


def _qc_summary(sample_name, n, n_outliers, kept):
    return pd.DataFrame({'sample_id': [sample_name], 'total_cells': [n], 'outlier_cells': [n_outliers],
                         'kept_cells': [kept], 'removed_fraction': [n_outliers / n]})


def _qc_metric_summary(table, metrics):
    n, rows = len(table), []
    for m in metrics:
        flag, miss = table['outlier_' + m].to_numpy(), table['missing_' + m].to_numpy()
        valid_cells = n - int(miss.sum())
        valid_outliers = int((flag & ~miss).sum())
        rows.append(dict(metric=m, n_outliers=int(flag.sum()), missing_cells=int(miss.sum()),
                         valid_cells=valid_cells, valid_outliers=valid_outliers,
                         fraction=valid_outliers / valid_cells if valid_cells > 0 else np.nan))
    return pd.DataFrame(rows)


def _qc_batch_summary(table, metrics, batch_column):
    if batch_column is None:
        return None
    any_missing = table[['missing_' + m for m in metrics]].any(axis=1).to_numpy()
    values = table[batch_column]
    rows = []
    for level in _r_levels(values):
        mask = (values == level).to_numpy()
        total, out = int(mask.sum()), int(table.is_outlier.to_numpy()[mask].sum())
        rows.append({batch_column: level, 'total_cells': total, 'outlier_cells': out,
                     'kept_cells': total - out, 'removed_fraction': out / total,
                     'missing_qc_cells': int(any_missing[mask].sum())})
    batch_summary = pd.DataFrame(rows)
    if isinstance(values.dtype, pd.CategoricalDtype):
        batch_summary[batch_column] = pd.Categorical(batch_summary[batch_column],
                                                     categories=values.cat.categories)
    return batch_summary


def _qc_groups(a, after, batch_column):
    """(sample_id, before mask, after mask) per ``batch_column`` level, in R group order."""
    before_ids = a.obs[batch_column].astype(str).to_numpy()
    after_ids = after.obs[batch_column].astype(str).to_numpy()
    return [(str(level), before_ids == str(level), after_ids == str(level))
            for level in _r_levels(a.obs[batch_column])]


def _no_sample_named_all(names):
    if any(sid == 'all' for sid in names):
        raise ValueError("a sample named 'all' clashes with the pooled overview key "
                         "plots['before']['all']; rename that sample")


def _qc_overview_setup(obs, look):
    """Overview columns and axes, decided once on the unfiltered (pooled) cells."""
    import re
    from sctidy.qc.plotting import _sqrt_display
    metrics = look['metrics']
    columns = list(dict.fromkeys(metrics + [look['scatter_x'], look['scatter_y'], 'pct_mt']))
    # Spots are not filtered on pct_mt by default; its distribution is still shown (no cutoff).
    panels = (metrics + ['pct_mt'] if look['assay'] == 'Spatial' and 'pct_mt' in obs
              and 'pct_mt' not in metrics else metrics)
    # nCount_*/nFeature_* are drawn on log10(x + 1) also with fixed thresholds (display only), as in R.
    logged = list(dict.fromkeys(list(look['log_columns']) + [c for c in columns
                                                             if re.match(r'^n(Count|Feature)_', c)]))
    # pct_mt: square-root axis in the scatter, cut x range in its distribution (display only).
    root = _sqrt_display(obs, ['pct_mt'], logged)
    shared = dict(qc_columns=panels, log_columns=logged, sqrt_columns=root,
                  scatter_x=look['scatter_x'], scatter_y=look['scatter_y'])
    return dict(columns=columns, log=logged, sqrt=root, shared=shared)


def _qc_limits(obs, thresholds, setup):
    """Shared before/after axes: plotted-scale limits and the raw-unit long-tail zoom
    (sqrt columns and every distribution panel with a long tail)."""
    from sctidy.qc.plotting import _overview_limits, _tail_limits
    return dict(metric_limits=_overview_limits(obs, setup['columns'], setup['log'], thresholds,
                                               setup['sqrt']),
                raw_limits=_tail_limits(obs, setup['shared']['qc_columns'], thresholds,
                                        keep=setup['sqrt']))


def _qc_pooled_plots(a, after, plot_table, thresholds, sample_name, setup, look):
    """scatter/violin/density and the pooled 'all' before/after overviews (as in R)."""
    from sctidy.qc.plotting import plot_qc_metrics, plot_qc_overview, plot_qc_scatter
    metrics, batch_column, facet = look['metrics'], look['batch_column'], look['facet_column']
    lim = _qc_limits(a.obs, thresholds, setup)
    plots = {
        'scatter': plot_qc_scatter(plot_table, x=look['scatter_x'], y=look['scatter_y'],
                                   facet_column=facet),
        'violin': plot_qc_metrics(plot_table, qc_columns=metrics, batch_column=batch_column,
                                  plot_type='violin', facet_column=facet),
        # Same long-tail x ranges as the overview distribution panels (display only).
        'density': plot_qc_metrics(plot_table, qc_columns=metrics, batch_column=batch_column,
                                   plot_type='density', facet_column=facet,
                                   raw_limits=lim['raw_limits']),
    }
    plots['before'] = {'all': plot_qc_overview(
        a, show=False, title=f'{sample_name}: before QC', thresholds=thresholds, batch_column=batch_column,
        **lim, **setup['shared'])}
    plots['after'] = {'all': plot_qc_overview(
        after, show=False, title=f'{sample_name}: after QC', thresholds=thresholds, batch_column=batch_column,
        **lim, **setup['shared'])}
    return plots


def _qc_group_overviews(plots, a, after, thresholds, groups, setup):
    """One before/after overview per sample (batch level): that sample's cutoffs, shared axes.

    A sample left without cells after QC gets None.
    """
    from sctidy.qc.plotting import plot_qc_overview
    for sid, in_before, in_after in groups:
        own = thresholds[[b is None or (not isinstance(b, str) and pd.isna(b)) or str(b) == sid
                          for b in thresholds['batch']]]
        sample_before = a[in_before]
        lim = _qc_limits(sample_before.obs, own, setup)
        plots['before'][sid] = plot_qc_overview(
            sample_before, show=False, title=f'{sid}: before QC', thresholds=own, batch_column=None, **lim,
            **setup['shared'])
        plots['after'][sid] = (plot_qc_overview(
            after[in_after], show=False, title=f'{sid}: after QC', thresholds=own, batch_column=None, **lim,
            **setup['shared']) if in_after.any() else None)


def _plot_order(plots):
    return {k: plots[k] for k in ('scatter', 'violin', 'density', 'before', 'after')}


def _qc_report_samples(data, sample_name, options, params, look):
    """run_qc_report on {sample_id: object}: per-sample filter_qc_mad, pooled tables and plots.

    The bounds are per ``batch_column`` level, as for the merged object; only obs is pooled
    (for the plots), the expression matrices are never concatenated.
    """
    batch_column = look['batch_column']
    if not data:
        raise ValueError('data mapping must contain at least one sample')
    if batch_column is None:
        raise ValueError('batch_column is required for a mapping of samples (e.g. sample_id)')
    names = list(data)
    if any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError('sample IDs (mapping keys) must be nonblank strings')
    natives, owner = {}, {}
    for name in names:
        a = _r_native(data[name])
        require_single_cell(a, 'run_qc_report')
        if not a.n_obs:
            raise ValueError(f'sample {name!r} has no cells')
        if batch_column not in a.obs:
            raise ValueError(f'sample {name!r}: batch_column {batch_column!r} not found in obs')
        for level in _r_levels(a.obs[batch_column]):
            if str(level) in owner:
                raise ValueError(f'{batch_column} label {str(level)!r} occurs in samples '
                                 f'{owner[str(level)]!r} and {name!r}; labels must identify one sample')
            owner[str(level)] = name
        natives[name] = a
    _no_sample_named_all(owner)
    with ExitStack() as stack:
        notes = {n: stack.enter_context(_computed_qc_columns(natives[n], look['needed'],
                                                             'run_qc_report'))
                 for n in names}
        done = {n: v for n, v in notes.items() if v is not None}
        if done:
            texts = sorted({_note_text(v) for v in done.values()})
            print(f'run_qc_report: computed {"; ".join(texts)} for {len(done)} of {len(names)} '
                  f'samples ({", ".join(done)})')
        out = _qc_report_merged(data, natives, names, sample_name, options, params, look)
    for n, note in done.items():
        _record_computed(out['obj_filtered'][n], note)
    return out


def _qc_report_merged(data, natives, names, sample_name, options, params, look):
    from sctidy.qc.plotting import prepare_qc_plots
    from sctidy.core.tidy_object import sctidy_object
    batch_column, metrics = look['batch_column'], look['metrics']
    empties = []

    def step(name, a):
        try:
            return filter_qc_mad(a, **options)
        except ValueError as exc:
            if not str(exc).startswith('QC filtering removed all cells'):
                raise
            empties.append(name)
    results = _once_per_sample(natives.items(), step)
    if empties:
        raise ValueError('QC removed all cells from sample(s): ' + ', '.join(empties))
    filtered = {n: _r_native(results[n]['obj_filtered']) for n in names}

    def stacked(key):
        return pd.concat([results[n][key] for n in names], ignore_index=True)

    table, thresholds = stacked('qc_table'), stacked('thresholds')
    thresholds['batch'] = thresholds['batch'].astype(object)
    summary = pd.concat([_qc_summary(n, natives[n].n_obs, len(results[n]['outlier_cells']),
                                     filtered[n].n_obs) for n in names], ignore_index=True)
    batch_summary = pd.concat([_qc_batch_summary(results[n]['qc_table'], metrics, batch_column)
                               for n in names], ignore_index=True)

    # Plots from obs only: one obs-only AnnData per state, cell IDs made unique as <sample>_<cell>.
    def pooled(objects):
        frames = []
        for n in names:
            obs = objects[n].obs.copy()
            obs.index = pd.Index([f'{n}_{c}' for c in obs.index])
            frames.append(obs)
        obs = pd.concat(frames)
        if isinstance(obs[batch_column].dtype, pd.CategoricalDtype) or obs[batch_column].dtype == object:
            obs[batch_column] = obs[batch_column].astype(str)
        return ad.AnnData(obs=obs)

    before, after = pooled(natives), pooled(filtered)
    flags = pd.DataFrame({'cell_id': before.obs_names, 'is_outlier': table['is_outlier'].to_numpy()})
    setup = _qc_overview_setup(before.obs, look)
    plots = _qc_pooled_plots(before, after, prepare_qc_plots(before.obs, flags), thresholds,
                             sample_name, setup, look)
    _qc_group_overviews(plots, before, after, thresholds, _qc_groups(before, after, batch_column), setup)
    return {'sample_name': sample_name, 'params': params,
            'obj_filtered': {n: sctidy_object(filtered[n], validate=False) for n in names},
            'qc_table': table,
            'outlier_cells': {n: results[n]['outlier_cells'] for n in names},
            'thresholds': thresholds, 'summary_table': summary,
            'metric_summary_table': _qc_metric_summary(table, metrics),
            'batch_summary_table': batch_summary, 'plots': _plot_order(plots)}

@single_threaded
def run_qc_list(datasets, *, qc_columns=None, batch_column=None, n_mads=4,
                directions=None, log_columns=None, fixed_thresholds=None,
                overwrite=False, return_table=False, min_diff='auto'):
    """R run_qc_list: the same MAD QC applied to every sample of one named list.

    Each sample goes through ``filter_qc_mad`` with the same options, so the
    thresholds are per-sample MADs, not pooled across samples. A sample that
    loses every cell is reported by name after all samples have been tried; the
    result is never partial. Inputs are unchanged.

    Parameters
    ----------
    datasets : required
        Non-empty mapping (or pandas ``Series``) of unique, non-blank sample names to
        ``AnnData``/``sctidy_object`` objects with at least one cell. Input order is kept.
    qc_columns : default None
        Obs metric columns, as in ``filter_qc_mad`` (``None``: the defaults of each sample's
        assay).
    batch_column : default None
        Optional obs column for per-batch MAD bounds inside each sample. The default filters each
        sample as one batch: the samples are already separate, so, unlike ``filter_qc_mad``, no
        sample column is needed.
    n_mads : default 4
        Finite positive number of scaled MADs.
    directions : default None
        Per-metric ``'both'``/``'lower'``/``'higher'``, as in ``filter_qc_mad``.
    log_columns : default None
        Subset of ``qc_columns`` evaluated on ``log10(x + 1)``, as in ``filter_qc_mad``.
    fixed_thresholds : default None
        Nonempty ``{metric: (min, max)}`` mapping for inclusive fixed raw-scale bounds instead of
        MADs, as in ``filter_qc_mad``.
    overwrite : default False
        Must be ``True`` when a sample already carries a ``qc_filter`` record.
    return_table : default False
        Python bool. ``False`` returns only the filtered objects; ``True`` also returns the
        per-sample QC tables and the summary table.
    min_diff : default 'auto'
        MAD bounds only (ignored with ``fixed_thresholds``). Minimum distance of a MAD bound from
        the batch median, on the evaluation scale (scuttle ``isOutlier(min.diff)``). ``'auto'``
        sets 1 percentage point for ``pct_mt`` when it is selected: in single-nucleus data most
        nuclei have ``pct_mt`` near 0, so the plain MAD upper bound collapses to about 0 and
        removes many nuclei. ``None`` keeps the plain MAD bounds (scuttle default); a dict
        ``{metric: value}`` (finite, >= 0) sets it per selected metric. Widened bounds are marked
        ``min_diff_applied`` in the audit thresholds and reported in one warning.

    Examples
    --------
    >>> from sctidy.qc.filtering import run_qc_list
    >>> qc = run_qc_list(samples, n_mads=4, return_table=True)
    >>> filtered = qc['datasets']
    """
    from collections.abc import Mapping
    if type(return_table) is not bool:
        raise TypeError('return_table must be Python bool')
    if isinstance(datasets, pd.Series):
        if not datasets.index.is_unique:
            raise ValueError('datasets names must be unique')
        items = list(datasets.items())
    elif isinstance(datasets, Mapping):
        items = list(datasets.items())
    else:
        raise TypeError('datasets must be a mapping (or pandas Series) of sample -> object')
    if not items:
        raise ValueError('datasets must not be empty')
    names = []
    for name, obj in items:
        if not isinstance(name, str) or not name.strip():
            raise ValueError('datasets names must be non-empty strings')
        if name in names:
            raise ValueError('datasets names must be unique')
        names.append(name)
        if _r_native(obj).n_obs == 0:
            raise ValueError(f'datasets[{name!r}] has no cells')
    filtered, tables, totals, empties = {}, {}, {}, []

    def step(name, obj):
        totals[name] = _r_native(obj).n_obs
        try:
            result = filter_qc_mad(obj, qc_columns=qc_columns, batch_column=batch_column,
                                   n_mads=n_mads, directions=directions,
                                   log_columns=log_columns, return_table=True,
                                   fixed_thresholds=fixed_thresholds, overwrite=overwrite,
                                   min_diff=min_diff)
        except ValueError as exc:
            if str(exc).startswith('QC filtering removed all cells'):
                empties.append(name)
                return
            raise
        filtered[name] = result['obj_filtered']
        tables[name] = result['qc_table']
    # Each distinct warning (e.g. MAD=0) is issued once with the sample names.
    _once_per_sample(items, step)
    if empties:
        raise ValueError('QC removed all cells from sample(s): ' + ', '.join(empties))
    if not return_table:
        return filtered
    summary = pd.DataFrame({'sample': names,
                            'total_cells': [totals[n] for n in names],
                            'kept_cells': [filtered[n].n_obs for n in names]})
    summary['removed_cells'] = summary.total_cells - summary.kept_cells
    summary['removed_fraction'] = summary.removed_cells / summary.total_cells
    return {'datasets': filtered, 'qc_tables': tables, 'summary_table': summary}
