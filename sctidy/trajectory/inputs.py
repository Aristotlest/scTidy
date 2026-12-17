"""Cell sampling and count-matrix construction for trajectory workflows."""
from __future__ import annotations

import copy
import math
import warnings
from collections.abc import Mapping

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core.single_cell import subset_by_ids
from sctidy.core.tidy_object import sctidy_object
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy._utils.tidy_table import _rows_by_code
from sctidy.core._threads import single_threaded
from sctidy.core._idents import resolve_groupby
from sctidy.core._sources import COUNTS, resolve_source


def _adata(data):
    if isinstance(data, sctidy_object):
        return data.adata, sctidy_object
    if isinstance(data, ad.AnnData):
        return data, ad.AnnData
    raise TypeError("data must be an AnnData or sctidy_object")


def _out(data, value):
    return sctidy_object(value) if isinstance(data, sctidy_object) else value


def _column(adata, name, *, required=True):
    if not isinstance(name, str) or not name or name not in adata.obs:
        if required:
            raise ValueError(f"unknown metadata column {name!r}")
        return None
    return adata.obs[name]


def _valid_labels(series, name):
    if series.isna().any():
        raise ValueError(f"{name} contains missing labels")
    values = series.tolist()
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name} labels cannot be boolean")
        if isinstance(value, str):
            if not value.strip():
                raise ValueError(f"{name} labels cannot be blank")
        elif isinstance(value, (int, float, np.integer, np.floating)):
            if not np.isfinite(value):
                raise ValueError(f"{name} labels must be finite")
        else:
            raise TypeError(f"{name} labels must be strings or finite numbers")
    return values


def _groups(series):
    # Numeric equality alone would merge integer and float labels.
    groups = {}
    for row, value in enumerate(series.tolist()):
        groups.setdefault((type(value), value), []).append(row)
    return [(label, np.asarray(rows, dtype=np.intp)) for (_, label), rows in groups.items()]


def _allocate(sizes, target, protect_one=True):
    target = min(int(target), int(sum(sizes)))
    if target == 0:
        return [0] * len(sizes)
    ideal = np.asarray(sizes, dtype=float) / sum(sizes) * target
    alloc = np.floor(ideal).astype(int)
    if protect_one and target >= len(sizes):
        alloc = np.maximum(alloc, 1)
    alloc = np.minimum(alloc, sizes)
    while alloc.sum() > target:
        candidates = [i for i in range(len(sizes)) if alloc[i] > (1 if protect_one and target >= len(sizes) else 0)]
        i = min(candidates, key=lambda j: (ideal[j] - math.floor(ideal[j]), j))
        alloc[i] -= 1
    order = sorted(range(len(sizes)), key=lambda j: (-(ideal[j] - math.floor(ideal[j])), j))
    while alloc.sum() < target:
        progressed = False
        for i in order:
            if alloc[i] < sizes[i]:
                alloc[i] += 1
                progressed = True
                if alloc.sum() == target:
                    break
        if not progressed:
            raise RuntimeError("allocation exceeded available capacity")
    return alloc.tolist()


def _validate_seed(seed):
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError("random_seed must be an integer")
    if not 0 <= int(seed) <= np.iinfo(np.uint32).max:
        raise ValueError("random_seed must be in uint32 range")
    return int(seed)


_R_INT_MAX = 2**31 - 1


def _r_levels(series, name):
    """R factor level order, as used by split()/table(): categorical
    categories (unused levels included), otherwise sorted unique labels.
    Strings sort by code point (R's C-locale collation)."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        levels = list(series.cat.categories)
    else:
        values = series.tolist()
        kinds = {isinstance(v, str) for v in values}
        if len(kinds) > 1:
            raise ValueError(f"rng='r' requires {name} labels to be all strings or all numbers")
        levels = sorted(set(values))
    codes = {level: i for i, level in enumerate(levels)}
    positions = np.array([codes[v] for v in series.tolist()], dtype=np.intp)
    return list(zip(levels, _rows_by_code(positions, len(levels)), strict=True))


def _r_sample_rows(rng, groups, alloc, selected):
    # R: per group in level order, sub_df[sample.int(nrow(sub_df), n), ]
    for (_, indices), n in zip(groups, alloc):
        if n:
            selected.extend(indices[rng.sample_int(len(indices), n)].tolist())


def _r_downsample(group, sample, *, target_cells, fraction, balance_samples, seed, groupby, sample_column):
    """Port of r_scripts downsample_seurat_cells (R RNG and level order)."""
    from sctidy._r.random import _RRandom
    selected, quota = [], None
    if fraction is not None:
        rng = _RRandom(seed)
        groups = _r_levels(group, groupby)
        alloc = [min(len(ix), max(1, round(len(ix) * fraction))) for _, ix in groups]
        _r_sample_rows(rng, groups, alloc, selected)
        return selected, quota
    if balance_samples:
        # split() keeps unused factor levels (they shift the seed index i);
        # dplyr::count() for the quota and the >= 2 check sees present samples only.
        levels = _r_levels(sample, sample_column)
        present = [ix for _, ix in levels if len(ix)]
        if len(present) < 2:
            warnings.warn("balance_samples=True but fewer than 2 samples were found; "
                          "using global downsampling instead (R behaviour)", UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        else:
            quota = min(int(target_cells), min(map(len, present)))
            for i, (_, sample_indices) in enumerate(levels, start=1):
                if quota >= len(sample_indices):
                    selected.extend(sample_indices.tolist())
                    continue
                local = _r_levels(group.iloc[sample_indices], groupby)
                alloc = _allocate([len(ix) for _, ix in local], quota)
                _r_sample_rows(_RRandom(seed + i), [(g, sample_indices[ix]) for g, ix in local],
                               alloc, selected)
            return selected, quota
    n_obs = len(group)
    if n_obs <= int(target_cells):
        return list(range(n_obs)), quota
    groups = _r_levels(group, groupby)
    alloc = _allocate([len(ix) for _, ix in groups], int(target_cells))
    _r_sample_rows(_RRandom(seed), groups, alloc, selected)
    return selected, quota


@single_threaded
def downsample_cells(data, *, groupby=None, target_cells=None, fraction=None,
                     balance_samples=False, sample_column=None, random_seed=42, rng='numpy'):
    """Return an independent, deterministically sampled object.

    rng='numpy' (default) samples with numpy's default_rng(random_seed) in
    first-appearance group order. rng='r' reproduces r_scripts
    downsample_seurat_cells: R's set.seed(random_seed) Mersenne-Twister
    stream with sample.int, R factor level order (sorted labels or
    categorical categories), per-sample seeds random_seed + i, and R's
    fallback to global sampling when fewer than two samples are present.

    Parameters
    ----------
    data : required
        Nonempty AnnData or ``sctidy_object``.
    groupby : default None
        ``obs`` column of strata labels (nonblank strings or finite numbers, no missing or boolean
        values). ``None`` uses the active identity (``uns['sctidy']['defaults']['idents']``, set by
        ``set_idents``, ``find_clusters`` or ``run_samples_clustering``) and raises when none is
        recorded.
    target_cells : default None
        Positive integer total target (or per-sample cap with ``balance_samples``). Exactly one of
        ``target_cells`` and ``fraction`` is required. A target at or above the cell count keeps
        all cells.
    fraction : default None
        Fraction in (0, 1] sampled within each group (``round(n * fraction)``, at least 1 per
        group). Incompatible with ``balance_samples``.
    balance_samples : default False
        Bool; cap each sample at ``min(target_cells, smallest sample size)`` with group-stratified
        allocation within each sample. Requires ``target_cells`` and ``sample_column``.
    sample_column : default None
        ``obs`` column of sample labels; required for ``balance_samples`` and otherwise only
        validated.
    random_seed : default 42
        Integer seed in uint32 range.
    rng : default 'numpy'
        ``'numpy'`` (``numpy.random.default_rng``, first-appearance group order) or ``'r'``
        (reproduces R ``downsample_seurat_cells`` from
        ``r_scripts/build_trajectory_input_from_seurat.R``: R Mersenne-Twister ``sample.int``, R
        factor-level order, per-sample seeds ``random_seed + i``, global fallback with a warning
        when fewer than two samples are present).

    Returns
    -------
    AnnData (or ``sctidy_object``) subset to the sampled cells, with ``uns['sctidy']['sampling']``
    (mode, grouping, options, seed, input/output counts, per-sample quota when balanced).

    Examples
    --------
    >>> from sctidy.trajectory.inputs import downsample_cells
    >>> downsampled = downsample_cells(adata, groupby='celltype', target_cells=5000, random_seed=42)
    """
    groupby = resolve_groupby(data, groupby, caller='downsample_cells')
    adata, _ = _adata(data)
    if adata.n_obs == 0:
        raise ValueError("cannot sample an empty object")
    group = _column(adata, groupby)
    _valid_labels(group, groupby)
    seed = _validate_seed(random_seed)
    if not isinstance(rng, str) or rng not in ('numpy', 'r'):
        raise ValueError("rng must be 'numpy' or 'r'")
    if not isinstance(balance_samples, (bool, np.bool_)):
        raise TypeError("balance_samples must be bool")
    balance_samples = bool(balance_samples)
    if target_cells is None and fraction is None and balance_samples:
        raise ValueError("balance_samples requires target_cells")
    if (target_cells is None) == (fraction is None):
        raise ValueError("provide exactly one of target_cells or fraction")
    if target_cells is not None:
        if isinstance(target_cells, (bool, np.bool_)) or not isinstance(target_cells, (int, np.integer)) or target_cells <= 0:
            raise ValueError("target_cells must be a positive integer")
    else:
        if isinstance(fraction, (bool, np.bool_)) or not isinstance(fraction, (int, float, np.integer, np.floating)) or not np.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("fraction must be finite and in (0, 1]")
        if balance_samples:
            raise ValueError("fraction is incompatible with balance_samples")
    if balance_samples:
        sample = _column(adata, sample_column)
        _valid_labels(sample, sample_column)
    elif sample_column is not None:
        _valid_labels(_column(adata, sample_column), sample_column)

    quotas = None
    rng_numpy = np.random.default_rng(seed)
    if rng == 'r':
        n_samples = len(_r_levels(sample, sample_column)) if balance_samples else 0
        if seed + n_samples > _R_INT_MAX:
            raise ValueError("rng='r' requires random_seed + number of samples <= 2**31 - 1")
        selected, quotas = _r_downsample(group, sample if balance_samples else None,
                                         target_cells=target_cells, fraction=fraction,
                                         balance_samples=balance_samples, seed=seed,
                                         groupby=groupby, sample_column=sample_column)
        balance_samples = quotas is not None
    elif fraction is not None:
        selected = []
        for _, indices in _groups(group):
            n = min(len(indices), max(1, round(len(indices) * fraction)))
            selected.extend(rng_numpy.choice(indices, size=n, replace=False).tolist())
    elif balance_samples:
        selected = []
        sample_groups = _groups(sample)
        quotas = min(int(target_cells), min(len(ix) for _, ix in sample_groups))
        for _, sample_indices in sample_groups:
            local = group.iloc[sample_indices]
            local_groups = _groups(local)
            alloc = _allocate([len(ix) for _, ix in local_groups], quotas)
            for (_, group_indices), n in zip(local_groups, alloc):
                selected.extend(rng_numpy.choice(sample_indices[group_indices], size=n, replace=False).tolist())
    else:
        selected = []
        groups = _groups(group)
        alloc = _allocate([len(ix) for _, ix in groups], min(int(target_cells), adata.n_obs))
        for (_, indices), n in zip(groups, alloc):
            selected.extend(rng_numpy.choice(indices, size=n, replace=False).tolist())
    selected = sorted(selected)
    result = subset_by_ids(adata, obs_ids=adata.obs_names[selected].tolist())
    record = _record(result)
    record.setdefault('schema_version', '1.0')
    record.setdefault('sources', {})
    record.setdefault('reductions', {})
    record.setdefault('defaults', {})
    if fraction is not None:
        mode = 'fraction'
    elif balance_samples:
        mode = 'per-sample-balanced-target'
    else:
        mode = 'global-target'
    quota = quotas if balance_samples else None
    record['sampling'] = _sampling_record(
        groupby=groupby, sample_column=sample_column, mode=mode,
        target_cells=target_cells, fraction=fraction,
        balance_samples=balance_samples, random_state=seed,
        input_cells=adata.n_obs, output_cells=result.n_obs, quota=quota, rng=rng)
    result.uns['sctidy'] = record
    return _out(data, result)


def _matrix(adata, source):
    if source == "X":
        return adata.X
    if isinstance(source, str) and source.startswith("layer:") and source[6:] in adata.layers:
        return adata.layers[source[6:]]
    if source == "raw":
        raise ValueError("source='raw' is rejected because raw has an independent feature axis")
    raise ValueError(f"unknown same-axis source {source!r}")


def _validate_counts(matrix):
    if matrix is None or len(matrix.shape) != 2:
        raise ValueError("selected count matrix must be two-dimensional")
    dtype = matrix.dtype if sparse.issparse(matrix) else np.asarray(matrix).dtype
    if dtype.kind not in "iuf":
        raise TypeError("counts cannot be boolean, complex, or object-valued")
    if sparse.issparse(matrix):
        semantic = matrix.astype(np.float64).tocsr(copy=True)
        semantic.sum_duplicates()
        semantic.eliminate_zeros()
        values = semantic.data
    else:
        semantic = np.asarray(matrix)
        values = semantic
    if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values != np.floor(values)):
        raise ValueError("counts must be finite, non-negative integers")
    with np.errstate(over='ignore', invalid='ignore'):
        totals = np.asarray(semantic.astype(np.float64).sum(axis=0)).ravel()
    if not np.all(np.isfinite(totals)):
        raise ValueError("count sums must be finite")


def _record(adata, *, source=None, require_counts=False):
    value = adata.uns.get("sctidy", {})
    if not isinstance(value, Mapping):
        raise ValueError("uns['sctidy'] must be a mapping")
    for key in ('trajectory_input', 'sampling'):
        if key in value and not isinstance(value[key], Mapping):
            raise ValueError(f"uns['sctidy'][{key!r}] must be a mapping")
    for key in ("sources", "reductions", "defaults", "analyses"):
        if key in value and not isinstance(value[key], Mapping):
            raise ValueError(f"uns['sctidy'][{key!r}] must be a mapping")
    if require_counts and source in value.get('sources', {}):
        entry = value['sources'][source]
        if isinstance(entry, Mapping) and entry.get('kind', 'counts') != 'counts':
            raise ValueError(f"source {source!r} is registered as non-counts")
        if not isinstance(entry, Mapping):
            raise ValueError(f"source {source!r} registration must be a mapping")
    return copy.deepcopy(dict(value))


def _sampling_record(*, groupby, sample_column, mode, target_cells, fraction,
                     balance_samples, random_state, input_cells, output_cells,
                     quota=None, rng='numpy'):
    record = {
        'groupby': groupby,
        'sample_column': sample_column,
        'mode': mode,
        'target_cells': None if target_cells is None else int(target_cells),
        'fraction': None if fraction is None else float(fraction),
        'balance_samples': bool(balance_samples),
        'random_state': None if random_state is None else int(random_state),
        'input_cells': int(input_cells),
        'output_cells': int(output_cells),
    }
    if rng != 'numpy':
        record['rng'] = rng
    if quota is not None:
        record['per_sample_quota'] = int(quota)
    return record


@single_threaded
def build_trajectory_input(data, *, source=None, groupby=None, min_cells_expressed=20, min_mean_counts=0.1):
    """Filter an explicit same-axis integer count source and return a copy.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    source : default None
        Count matrix: ``'X'`` or ``'layer:<name>'``; ``'raw'`` is rejected. A source registered
        with a kind other than ``counts`` is rejected. ``None`` picks the source registered as raw
        counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only
        counts source (the object default from ``set_default_source`` chooses among several); it
        raises when there is none.
    groupby : default None
        ``obs`` column of group labels; validated (no missing/blank/boolean labels) and recorded.
        ``None`` uses the active identity (``uns['sctidy']['defaults']['idents']``, set by
        ``set_idents``, ``find_clusters`` or ``run_samples_clustering``) and raises when none is
        recorded.
    min_cells_expressed : default 20
        Nonnegative integer; keep genes with counts > 0 in at least this many cells.
    min_mean_counts : default 0.1
        Nonnegative finite value; when positive, keep only genes whose mean count across cells is
        strictly greater.

    Returns
    -------
    AnnData (or ``sctidy_object``) subset to the kept genes, with the filter settings in
    ``uns['sctidy']['trajectory_input']``. Raises an error if no gene passes.

    Examples
    --------
    >>> from sctidy.trajectory.inputs import build_trajectory_input
    >>> trajectory_input = build_trajectory_input(adata, source='layer:counts', groupby='celltype')
    """
    groupby = resolve_groupby(data, groupby, caller='build_trajectory_input')
    adata, _ = _adata(data)
    source = resolve_source(adata, source, COUNTS)
    _column(adata, groupby)
    if isinstance(min_cells_expressed, (bool, np.bool_)) or not isinstance(min_cells_expressed, (int, np.integer)) or min_cells_expressed < 0:
        raise ValueError("min_cells_expressed must be a non-negative integer")
    if isinstance(min_mean_counts, (bool, np.bool_)) or not isinstance(min_mean_counts, (int, float, np.integer, np.floating)) or not np.isfinite(min_mean_counts) or min_mean_counts < 0:
        raise ValueError("min_mean_counts must be finite and non-negative")
    matrix = _matrix(adata, source)
    _validate_counts(matrix)
    if matrix.shape[0] != adata.n_obs:
        raise ValueError("selected source must share the observation axis")
    if matrix.shape[1] != adata.n_vars:
        raise ValueError("selected source must share the feature axis")
    if not adata.n_obs or not adata.n_vars:
        raise ValueError("trajectory input cannot be empty")
    _valid_labels(_column(adata, groupby), groupby)
    _record(adata, source=source, require_counts=True)
    # Canonicalize a floating copy: duplicate coordinates are one measurement;
    # explicit zeros are not detections. Never mutate the selected source.
    work = matrix.astype(np.float64).copy()
    if sparse.issparse(work):
        work = work.tocsr()
        work.sum_duplicates()
        work.eliminate_zeros()
    detected = np.asarray((work > 0).sum(axis=0)).ravel()
    keep = detected >= int(min_cells_expressed)
    if min_mean_counts > 0:
        means = np.asarray(work.mean(axis=0)).ravel()
        keep &= means > float(min_mean_counts)
    features = adata.var_names[keep].tolist()
    if not features:
        raise ValueError("no genes passed trajectory input filtering")
    result = subset_by_ids(adata, feature_ids=features)
    record = _record(result)
    record.setdefault("schema_version", "1.0")
    record.setdefault("sources", {})
    record.setdefault("reductions", {})
    record.setdefault("defaults", {})
    record["trajectory_input"] = {
        "source": source, "groupby": groupby,
        "min_cells_expressed": int(min_cells_expressed),
        "min_mean_counts": float(min_mean_counts),
    }
    result.uns["sctidy"] = record
    return _out(data, result)


@single_threaded
def prepare_trajectory_input(data, *, source=None, groupby=None, target_cells=None, fraction=None,
                              balance_samples=False, sample_column=None, random_seed=42,
                              min_cells_expressed=20, min_mean_counts=0.1, rng='numpy'):
    """Validate counts, optionally sample cells, then construct trajectory input.

    rng is forwarded to downsample_cells; rng='r' with the R defaults
    (random_seed=123, target_cells=6000) reproduces r_scripts
    build_trajectory_input_from_seurat cell selection and gene filtering.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    source : default None
        Count matrix: ``'X'`` or ``'layer:<name>'``. ``None`` picks the source registered as raw
        counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only
        counts source (the object default from ``set_default_source`` chooses among several); it
        raises when there is none.
    groupby : default None
        ``obs`` column of group labels used for stratified sampling. ``None`` uses the active
        identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters``
        or ``run_samples_clustering``) and raises when none is recorded.
    target_cells : default None
        Forwarded to ``downsample_cells``.
    fraction : default None
        Forwarded to ``downsample_cells``.
    balance_samples : default False
        Forwarded to ``downsample_cells``; requires ``target_cells``.
    sample_column : default None
        Forwarded to ``downsample_cells``.
    random_seed : default 42
        Forwarded to ``downsample_cells``.
    min_cells_expressed : default 20
        Forwarded to ``build_trajectory_input``.
    min_mean_counts : default 0.1
        Forwarded to ``build_trajectory_input``.
    rng : default 'numpy'
        Forwarded to ``downsample_cells``: ``'numpy'`` or ``'r'``.

    Returns
    -------
    AnnData (or ``sctidy_object``) with sampled cells and filtered genes, and
    ``uns['sctidy']['sampling']`` and ``uns['sctidy']['trajectory_input']`` records.

    Examples
    --------
    >>> from sctidy.trajectory.inputs import prepare_trajectory_input
    >>> trajectory_input = prepare_trajectory_input(adata, source='layer:counts', groupby='celltype', target_cells=5000)
    """
    groupby = resolve_groupby(data, groupby, caller='prepare_trajectory_input')
    adata, _ = _adata(data)
    source = resolve_source(adata, source, COUNTS)
    _validate_counts(_matrix(adata, source))
    _validate_seed(random_seed)
    if not isinstance(balance_samples, (bool, np.bool_)):
        raise TypeError("balance_samples must be bool")
    balance_samples = bool(balance_samples)
    if sample_column is not None:
        _valid_labels(_column(adata, sample_column), sample_column)
    if target_cells is None and fraction is None:
        if balance_samples:
            raise ValueError("balance_samples requires target_cells")
        _valid_labels(_column(adata, groupby), groupby)
        sampled_adata = subset_by_ids(adata, obs_ids=adata.obs_names.tolist())
        sampled = _out(data, sampled_adata)
        record = _record(sampled_adata)
        record.setdefault('schema_version', '1.0')
        record.setdefault('sources', {})
        record.setdefault('reductions', {})
        record.setdefault('defaults', {})
        record['sampling'] = _sampling_record(
            groupby=groupby, sample_column=sample_column, mode='keep-all',
            target_cells=None, fraction=None, balance_samples=False,
            random_state=None, input_cells=adata.n_obs, output_cells=adata.n_obs)
        sampled_adata.uns['sctidy'] = record
    else:
        sampled = downsample_cells(data, groupby=groupby, target_cells=target_cells,
                                   fraction=fraction, balance_samples=balance_samples,
                                   sample_column=sample_column, random_seed=random_seed, rng=rng)
    return build_trajectory_input(sampled, source=source, groupby=groupby,
                                  min_cells_expressed=min_cells_expressed,
                                  min_mean_counts=min_mean_counts)
