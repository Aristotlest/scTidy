"""Reference-derived, descriptive categorical composition segmentation.

No trajectory inference, R bridge, object mutation, plotting or automatic IO.
See docs/PSEUDOTIME_COMPOSITION.md for the objective and replay contract.
"""
from copy import deepcopy
from itertools import product
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.special import xlogy

from sctidy._utils.tidy_table import _copy_metadata
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core._artifacts import resolve_pseudotime_column


_FIELDS = ('cell_id', 'composition_bin', 'composition_group_id',
           'composition_group_label', 'composition_region_type',
           'composition_pt_min', 'composition_pt_max')
_OBJECTIVE = '-2*sum(n_c*log(n_c/n_segment)) + (S*C-1)*log(N)'


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or not 1 <= value <= 2147483647:
        raise ValueError(f'{name} must be a nonbool positive integer <= 2147483647')
    return int(value)


def _grid(values, name):
    if isinstance(values, (str, bytes)):
        raise ValueError(f'{name} must be a nonempty integer grid')
    try:
        values = list(values)
    except TypeError as exc:
        raise ValueError(f'{name} must be a nonempty integer grid') from exc
    if not values or len(values) > 10000:
        raise ValueError(f'{name} must contain 1..10000 positive integers')
    return sorted({_integer(v, name) for v in values})


def _prepare(data, pseudotime_column, groupby, sample_column, group_order):
    if isinstance(data, pd.DataFrame):
        metadata = data
    else:
        import anndata as ad
        from sctidy.core.tidy_object import sctidy_object
        if isinstance(data, sctidy_object):
            metadata = data.meta
        elif isinstance(data, ad.AnnData):
            metadata = data.obs
        else:
            raise TypeError('data must be a DataFrame, AnnData or sctidy_object')
    if not metadata.columns.is_unique:
        raise ValueError('metadata columns must be unique')
    if not metadata.index.is_unique or any(not isinstance(v, str) or not v.strip() for v in metadata.index):
        raise ValueError('barcodes must be unique nonempty strings')
    collisions = set(_FIELDS).intersection(metadata.columns)
    if collisions:
        raise ValueError(f'generated cell-group column conflict: {sorted(collisions)}')
    for name, col in [('pseudotime_column', pseudotime_column), ('groupby', groupby),
                      ('sample_column', sample_column)]:
        if name == 'sample_column' and col is None:
            continue
        if not isinstance(col, str) or not col.strip() or col not in metadata:
            raise ValueError(f'{name} must name an existing metadata column')
    dtype = metadata[pseudotime_column].dtype
    if (not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_complex_dtype(dtype)):
        raise TypeError('pseudotime_column must have real numeric nonbool dtype')
    groups = metadata[groupby]
    if any(not isinstance(v, str) for v in groups.dropna()):
        raise TypeError('groupby must contain string labels (or string categorical labels)')
    if not (isinstance(groups.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(groups.dtype)
            or pd.api.types.is_object_dtype(groups.dtype)):
        raise TypeError('groupby must be string or categorical')
    if isinstance(groups.dtype, pd.CategoricalDtype) and any(not isinstance(v, str) for v in groups.cat.categories):
        raise TypeError('groupby categories must be strings')
    if group_order is None:
        order = []
    else:
        if isinstance(group_order, (str, bytes)):
            raise ValueError('group_order must be a sequence of unique nonblank strings')
        try:
            order = list(group_order)
        except TypeError as exc:
            raise ValueError('group_order must be a sequence') from exc
        if any(not isinstance(v, str) or not v.strip() for v in order) or len(set(order)) != len(order):
            raise ValueError('group_order must contain unique nonblank strings')
    pt = metadata[pseudotime_column].to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(pt) & groups.map(lambda x: isinstance(x, str) and bool(x.strip())).to_numpy(dtype=bool)
    if not valid.any():
        raise ValueError('No usable cells have finite pseudotime and nonmissing, nonblank group')
    cells = pd.DataFrame({'cell_id': metadata.index[valid], 'Pseudotime': pt[valid],
                          'group': groups.iloc[np.flatnonzero(valid)].to_numpy()})
    cells = cells.sort_values(['Pseudotime', 'cell_id'], kind='stable').reset_index(drop=True)
    observed = set(cells['group'])
    levels = [v for v in order if v in observed] + sorted(observed.difference(order))
    # Store raw source values, including excluded rows, not just their usable normalization.
    identity = _copy_metadata(metadata[[pseudotime_column, groupby]])
    identity.columns = ['Pseudotime', 'group']
    identity = identity.sort_index()
    if sample_column is not None:
        for v in metadata[sample_column]:
            if _sample_missing(v):
                continue
            try:
                hash(v)
            except TypeError as exc:
                raise TypeError('sample labels must be hashable scalar values') from exc
    return metadata, cells, levels, identity


def _sample_missing(value):
    missing = pd.isna(value)
    if not isinstance(missing, (bool, np.bool_)):
        raise TypeError('sample labels must be scalar values')
    return bool(missing) or (isinstance(value, str) and not value.strip())


def _seed(cells, levels, k):
    n = len(cells)
    pt = cells.Pseudotime.to_numpy()
    targets = (np.arange(1, k, dtype=np.int64) * n) // k
    ends = np.flatnonzero(np.r_[pt[:-1] != pt[1:], True]) + 1
    cuts = np.unique(ends[np.searchsorted(ends, np.maximum(1, targets))])
    cuts = cuts[cuts < n]
    initial = np.repeat(np.arange(1, len(cuts) + 2), np.diff(np.r_[0, cuts, n]))
    counts = np.zeros((len(cuts) + 1, len(levels)), dtype=np.int64)
    codes = pd.Categorical(cells['group'], categories=levels).codes
    np.add.at(counts, (initial - 1, codes), 1)
    return initial, counts


def _optimize(counts, auto_merge):
    k, c = counts.shape
    n = int(counts.sum())
    log_n = np.log(n)
    prefix = np.vstack([np.zeros(c), counts.cumsum(axis=0)])

    def cost(start, end):
        row = prefix[end] - prefix[start]
        return float(-2 * xlogy(row, row / row.sum()).sum() + c * log_n)

    if not auto_merge:
        return list(range(1, k)), sum(cost(i, i + 1) for i in range(k)) - log_n
    dp = np.full((k + 1, k + 1), np.inf)
    previous = np.full((k + 1, k + 1), -1, dtype=int)
    # Reference traversal: end, start, segment count; strict improvement only.
    for end in range(1, k + 1):
        for start in range(1, end + 1):
            value = cost(start - 1, end)
            if start == 1:
                dp[end, 1] = value
                continue
            for s in range(1, min(end - 1, k - 1) + 1):
                candidate = dp[start - 1, s] + value
                if candidate < dp[end, s + 1]:
                    dp[end, s + 1] = candidate
                    previous[end, s + 1] = start - 1
    s = int(np.argmin(dp[k, 1:])) + 1
    score = float(dp[k, s] - log_n)
    cuts = []
    end = k
    while s > 1:
        end = int(previous[end, s])
        if end < 1:
            raise RuntimeError('Internal segmentation backtrace failed')
        cuts.insert(0, end)
        s -= 1
    return cuts, score


def _tables(metadata, cells, levels, initial, cuts, sample_column):
    assignments = pd.DataFrame({'cell_id': cells.cell_id, 'initial_bin': initial,
                                'bin': np.searchsorted(cuts, initial - 1, side='right') + 1})
    regions, compositions, boundaries, proportions = [], [], [], []
    for b in range(1, len(cuts) + 2):
        sub = cells.loc[assignments.bin == b]
        count = sub['group'].value_counts().reindex(levels, fill_value=0).to_numpy(dtype=int)
        props = count / len(sub)
        proportions.append(props)
        low, high = float(sub.Pseudotime.min()), float(sub.Pseudotime.max())
        present = tuple(v for v, x in zip(levels, count) if x > 0)
        dominant = tuple(v for v, x in zip(levels, props) if x == props.max())
        regions.append(dict(bin=b, pseudotime_min=low, pseudotime_max=high, n_cells=len(sub),
                            n_types=len(present), region_type='pure' if len(present) == 1 else 'mixed',
                            present_groups=present, dominant_groups=dominant,
                            dominant_proportion=float(props.max())))
        for level, number, prop in zip(levels, count, props):
            compositions.append(dict(bin=b, group=level, n_cells=int(number), proportion=float(prop),
                                     bin_n_cells=len(sub), pseudotime_min=low, pseudotime_max=high))
    for i in range(len(cuts)):
        before, after = regions[i]['pseudotime_max'], regions[i + 1]['pseudotime_min']
        boundaries.append(dict(boundary_id=i + 1, before_bin=i + 1, after_bin=i + 2,
                               breakpoint_pseudotime=before / 2 + after / 2,
                               before_pseudotime_max=before, after_pseudotime_min=after,
                               composition_total_variation=float(np.abs(proportions[i] - proportions[i + 1]).sum() / 2)))
    result = _empty_tables(metadata)
    result.update(bin_table=pd.DataFrame(regions), composition_table=pd.DataFrame(compositions),
                  boundary_table=pd.DataFrame(boundaries, columns=result['boundary_table'].columns),
                  assignments=assignments.copy(deep=True))
    out = result['cell_groups']
    aligned = assignments.set_index('cell_id').bin.reindex(metadata.index).astype('Int64')
    out['composition_bin'] = aligned
    out['composition_group_id'] = aligned.copy()
    summary = result['bin_table'].set_index('bin')
    out['composition_group_label'] = aligned.map(lambda b: f'region{b}' if pd.notna(b) else pd.NA).astype('string')
    out['composition_region_type'] = aligned.map(summary.region_type).astype('string')
    out['composition_pt_min'] = aligned.map(summary.pseudotime_min).astype(float)
    out['composition_pt_max'] = aligned.map(summary.pseudotime_max).astype(float)
    missing_count = 0
    if sample_column is not None:
        # Typed keys prevent int 1 and string '1' (and bool True) from merging.
        labels, keys = [], []
        for v in metadata[sample_column]:
            if not _sample_missing(v) and (type(v), v) not in keys:
                keys.append((type(v), v))
                labels.append(deepcopy(v))
        samples = metadata.loc[assignments.cell_id, sample_column].tolist()
        valid = [not _sample_missing(v) for v in samples]
        missing_count = len(valid) - sum(valid)
        rows = []
        for b in summary.index:
            denominator = sum(ok and int(bb) == b for ok, bb in zip(valid, assignments.bin))
            for key, label in zip(keys, labels):
                number = sum(ok and int(bb) == b and (type(v), v) == key
                             for ok, bb, v in zip(valid, assignments.bin, samples))
                rows.append(dict(bin=b, sample_id=label, n_cells=number,
                                 labeled_bin_n_cells=denominator,
                                 proportion=number / denominator if denominator else np.nan))
        result['sample_support'] = pd.DataFrame(rows, columns=result['sample_support'].columns)
        # Do not let pandas infer a common scalar type for heterogeneous sample IDs.
        result['sample_support']['sample_id'] = pd.Series([r['sample_id'] for r in rows], dtype=object)
    return result, missing_count


def _empty_tables(metadata):
    out = _copy_metadata(metadata)
    out.insert(0, 'cell_id', metadata.index.to_numpy(copy=True))
    for col in ('composition_bin', 'composition_group_id'):
        out[col] = pd.array([pd.NA] * len(out), dtype='Int64')
    for col in ('composition_group_label', 'composition_region_type'):
        out[col] = pd.array([pd.NA] * len(out), dtype='string')
    out['composition_pt_min'] = np.nan
    out['composition_pt_max'] = np.nan
    return dict(cell_groups=out,
                bin_table=pd.DataFrame(columns=['bin', 'pseudotime_min', 'pseudotime_max', 'n_cells', 'n_types',
                                                'region_type', 'present_groups', 'dominant_groups', 'dominant_proportion']),
                composition_table=pd.DataFrame(columns=['bin', 'group', 'n_cells', 'proportion', 'bin_n_cells',
                                                        'pseudotime_min', 'pseudotime_max']),
                boundary_table=pd.DataFrame(columns=['boundary_id', 'before_bin', 'after_bin', 'breakpoint_pseudotime',
                                                     'before_pseudotime_max', 'after_pseudotime_min', 'composition_total_variation']),
                assignments=pd.DataFrame(columns=['cell_id', 'initial_bin', 'bin']),
                sample_support=pd.DataFrame(columns=['bin', 'sample_id', 'n_cells', 'labeled_bin_n_cells', 'proportion']))


def _work_limit(ks, ms, n, c):
    feasible = [k for k in ks if k <= n]
    # Conservative bounds before allocating seed tables or cubic DP work.
    if (len(ks) * len(ms) > 100000 or any(k > 256 for k in feasible)
            or sum(k ** 3 + k * k * c for k in feasible) > 20000000
            or n * max(c, 1) > 50000000):
        raise ValueError('unreasonable composition work: reduce candidate grid, seed counts or observed groups; see resource limits')


def _spec(k, counts, m, cuts, assignments, identity, levels, auto_merge):
    return dict(version=1, requested_initial_bin_count=k, initial_bin_count=len(counts),
                bin_count=len(cuts) + 1, min_cells_per_bin=m, auto_merge=bool(auto_merge),
                cuts_after_initial_bin=list(cuts), assignments=assignments.copy(deep=True),
                source_identity=_copy_metadata(identity), group_order=list(levels))


@sctidy_io
@single_threaded
def select_pseudotime_composition_bins(data, *, pseudotime_column=None, groupby=None,
                                      sample_column=None, bin_candidates=None,
                                      min_cells_candidates=None, max_bins=40,
                                      auto_merge=True, group_order=None):
    """Select a descriptive contiguous composition partition; inputs remain untouched.

    Explicit seed grids are not clipped by max_bins. Each initial bin must meet
    support before optimization with support 1. See the linked resource limits.
    Unexpected evaluation errors propagate rather than becoming missing results.

    Parameters
    ----------
    data : required
        Barcode-indexed metadata DataFrame, AnnData (``obs``) or ``sctidy_object`` (``meta``); not
        modified.
    pseudotime_column : default None
        Real numeric (non-boolean) metadata column of pseudotime. ``None`` uses the pseudotime
        column recorded on an AnnData/``sctidy_object``
        (``uns['sctidy']['defaults']['pseudotime']``, written by ``run_dpt``, ``run_slingshot``,
        ``order_monocle3_cells``/``run_monocle3_trajectory`` and
        ``add_monocle2_trajectory_to_anndata``) and raises when none is recorded or the column is
        gone; DataFrame input needs it explicitly.
    groupby : default None
        String or categorical metadata column of group labels (e.g. cell types). ``None`` uses the
        active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
        ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
    sample_column : default None
        Optional metadata column of sample labels used only for the descriptive ``sample_support``
        table; missing labels do not exclude cells.
    bin_candidates : default None
        Grid of positive integer seed bin counts (sorted, deduplicated, not clipped by
        ``max_bins``). ``None`` uses 10 through ``min(40, max_bins)`` (1 through that bound when it
        is below 10).
    min_cells_candidates : default None
        Grid of positive integer minimum cells per seed bin. ``None`` uses 10 through 40.
    max_bins : default 40
        Positive integer upper bound for the default seed grid.
    auto_merge : default True
        Bool; ``True`` merges seed bins by dynamic programming, ``False`` scores the unmerged seed
        partition.
    group_order : default None
        Unique nonblank group labels placed first in the level order; remaining observed labels
        follow lexically.

    Returns
    -------
    dict with ``cell_groups`` (all input rows with metadata and ``composition_bin``,
    ``composition_group_id``, ``composition_group_label``, ``composition_region_type``,
    ``composition_pt_min``, ``composition_pt_max``), ``bin_table``, ``composition_table``,
    ``boundary_table``, ``assignments``, ``sample_support``, ``candidate_table``, ``binning``
    (replayable specification or ``None``), ``selection``, ``configuration``, ``diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.pseudotime_composition import select_pseudotime_composition_bins
    >>> bin_selection = select_pseudotime_composition_bins(adata, pseudotime_column='Pseudotime', groupby='celltype', sample_column='sample')
    """
    from sctidy.core._idents import resolve_groupby
    groupby = resolve_groupby(data, groupby, caller='select_pseudotime_composition_bins')
    pseudotime_column = resolve_pseudotime_column(data, pseudotime_column,
                                                  caller='select_pseudotime_composition_bins')
    maximum = _integer(max_bins, 'max_bins')
    if not isinstance(auto_merge, (bool, np.bool_)):
        raise ValueError('auto_merge must be bool or np.bool_')
    upper = min(40, maximum)
    ks = _grid(bin_candidates, 'bin_candidates') if bin_candidates is not None else list(range(10 if upper >= 10 else 1, upper + 1))
    ms = _grid(min_cells_candidates, 'min_cells_candidates') if min_cells_candidates is not None else list(range(10, 41))
    metadata, cells, levels, identity = _prepare(data, pseudotime_column, groupby, sample_column, group_order)
    _work_limit(ks, ms, len(cells), len(levels))
    rows, seeds, optimized = [], {}, {}
    for k, m in product(ks, ms):
        row = dict(initial_bin_count=k, min_cells_per_bin=m, minimum_seed_cells=pd.NA,
                   maximum_seed_cells=pd.NA, effective_initial_bin_count=pd.NA,
                   evaluation_status='unsupported', score=np.nan, n_segments=pd.NA,
                   reason='requested initial bin count exceeds usable cell count', selected=False)
        if k <= len(cells):
            if k not in seeds:
                seeds[k] = _seed(cells, levels, k)
            initial, counts = seeds[k]
            sizes = counts.sum(axis=1)
            row.update(minimum_seed_cells=int(sizes.min()), maximum_seed_cells=int(sizes.max()),
                       effective_initial_bin_count=len(counts))
            if sizes.min() < m:
                row['reason'] = f'minimum initial-bin support {sizes.min()} is below requested support {m}'
            else:
                if k not in optimized:
                    optimized[k] = _optimize(counts, bool(auto_merge))
                cuts, score = optimized[k]
                row.update(evaluation_status='success', score=score, n_segments=len(cuts) + 1, reason=None)
        rows.append(row)
    table = pd.DataFrame(rows)
    for col in ('minimum_seed_cells', 'maximum_seed_cells', 'effective_initial_bin_count', 'n_segments'):
        table[col] = table[col].astype('Int64')
    zero_span = cells.Pseudotime.max() == cells.Pseudotime.min()
    success = table[table.evaluation_status == 'success']
    available = not zero_span and not success.empty
    status = ('unassessable_zero_pseudotime_span' if zero_span else
              'composition_score_selected' if available else 'no_feasible_combinations')
    selection = dict(status=status, recommendation_available=available,
                     selected_initial_bin_count=None, selected_final_segment_count=None,
                     min_cells_per_bin=None, score=None)
    result = _empty_tables(metadata)
    spec = None
    missing_samples = None
    if available:
        chosen = success.sort_values(['score', 'n_segments', 'initial_bin_count', 'min_cells_per_bin'],
                                     ascending=[True, True, False, True], kind='stable').iloc[0]
        table.loc[chosen.name, 'selected'] = True
        k, m = int(chosen.initial_bin_count), int(chosen.min_cells_per_bin)
        initial, counts = seeds[k]
        cuts, score = optimized[k]
        result, missing_samples = _tables(metadata, cells, levels, initial, cuts, sample_column)
        spec = _spec(k, counts, m, cuts, result['assignments'], identity, levels, auto_merge)
        selection.update(selected_initial_bin_count=k, selected_final_segment_count=len(cuts) + 1,
                         min_cells_per_bin=m, score=score)
    result.update(candidate_table=table, binning=spec, selection=selection,
                  configuration=dict(pseudotime_column=pseudotime_column, groupby=groupby,
                                     sample_column=sample_column, bin_candidates=ks, min_cells_candidates=ms,
                                     max_bins=maximum, auto_merge=bool(auto_merge), group_order=list(levels)),
                  diagnostics=dict(n_usable_cells=len(cells), excluded_cell_count=len(metadata) - len(cells),
                                   n_observed_groups=len(levels), evaluated_initial_partitions=len(seeds),
                                   evaluated_dp_count=len(optimized) if auto_merge else 0,
                                   unsupported_candidate_count=int((table.evaluation_status == 'unsupported').sum()),
                                   missing_sample_label_count=missing_samples,
                                   input_missing_sample_label_count=(sum(_sample_missing(v) for v in metadata[sample_column])
                                                                    if sample_column is not None else None),
                                   objective=_OBJECTIVE,
                                   interpretation='Descriptive, grid-limited; not a significance test or biological optimum.'))
    return result


@sctidy_io
@single_threaded
def compare_pseudotime_composition_bin_sensitivity(data, *, pseudotime_column=None, groupby=None,
                                                  sample_column=None, bin_candidates=None,
                                                  min_cells_values=(10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40), max_bins=40,
                                                  auto_merge=True, group_order=None):
    """R compare_monocle2_composition_bin_sensitivity: run the selector over
    ``min_cells_values`` and return R's named result.

    Keys: resolution_summary (candidate_table), breakpoint_table (bin_table,
    empty without a recommendation), type_location_summary
    (composition_table, likewise), selector_result (the full selector
    mapping), status, recommendation_available, diagnostics, interpretation.
    Tables keep the selector's Python column names.

    Parameters
    ----------
    data : required
        Barcode-indexed metadata DataFrame, AnnData or ``sctidy_object``.
    pseudotime_column : default None
        Numeric metadata column of pseudotime. ``None`` uses the pseudotime column recorded on an
        AnnData/``sctidy_object`` (``uns['sctidy']['defaults']['pseudotime']``, written by
        ``run_dpt``, ``run_slingshot``, ``order_monocle3_cells``/``run_monocle3_trajectory`` and
        ``add_monocle2_trajectory_to_anndata``) and raises when none is recorded or the column is
        gone; DataFrame input needs it explicitly.
    groupby : default None
        String or categorical metadata column of group labels. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    sample_column : default None
        Optional sample-label column (descriptive support only).
    bin_candidates : default None
        Seed bin count grid, as in ``select_pseudotime_composition_bins``.
    min_cells_values : default (10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40)
        Positive integer support values (a scalar is accepted) passed as ``min_cells_candidates``.
    max_bins : default 40
        Upper bound for the default seed grid.
    auto_merge : default True
        Bool; merge seed bins by dynamic programming.
    group_order : default None
        Labels placed first in the group level order.

    Returns
    -------
    dict with ``resolution_summary`` (candidate table), ``breakpoint_table`` (bin table, empty
    without a recommendation), ``type_location_summary`` (composition table, likewise),
    ``selector_result`` (full selector dict), ``status``, ``recommendation_available``,
    ``diagnostics``, ``interpretation``.

    Examples
    --------
    >>> from sctidy.trajectory.pseudotime_composition import compare_pseudotime_composition_bin_sensitivity
    >>> bin_sensitivity = compare_pseudotime_composition_bin_sensitivity(adata, pseudotime_column='Pseudotime', groupby='celltype')
    """
    from sctidy.core._idents import resolve_groupby
    groupby = resolve_groupby(data, groupby, caller='compare_pseudotime_composition_bin_sensitivity')
    pseudotime_column = resolve_pseudotime_column(data, pseudotime_column,
                                                  caller='compare_pseudotime_composition_bin_sensitivity')
    values = [min_cells_values] if np.isscalar(min_cells_values) else list(min_cells_values)
    if (not values or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
                          or not np.isfinite(v) or v != np.floor(v) or v < 1 for v in values)):
        raise ValueError('`min_cells_values` must contain positive integers.')
    result = select_pseudotime_composition_bins(data, pseudotime_column=pseudotime_column, groupby=groupby,
        sample_column=sample_column, bin_candidates=bin_candidates, min_cells_candidates=[int(v) for v in values],
        max_bins=max_bins, auto_merge=auto_merge, group_order=group_order)
    available = result['binning'] is not None
    return {'resolution_summary': result['candidate_table'],
            'breakpoint_table': result['bin_table'] if available else pd.DataFrame(),
            'type_location_summary': result['composition_table'] if available else pd.DataFrame(),
            'selector_result': result, 'status': result['selection']['status'],
            'recommendation_available': result['selection']['recommendation_available'],
            'diagnostics': result['diagnostics'],
            'interpretation': ('Full cell-type compositions are segmented using a descriptive penalized categorical '
                               'likelihood. Scores are not inferential or biological-optimality claims; resolution '
                               'is limited by the initial-bin grid.')}


@sctidy_io
@single_threaded
def apply_pseudotime_composition_bins(data, *, binning, pseudotime_column=None, groupby=None,
                                     sample_column=None, group_order=None):
    """Validate and replay a plain specification without transforming the input.

    Reordering is allowed; source ID/PT/group changes (including excluded rows),
    inconsistent cuts, assignments, or initial support are rejected.

    Parameters
    ----------
    data : required
        Barcode-indexed metadata DataFrame, AnnData or ``sctidy_object``.
    binning : required
        Specification dict from a selector result (``result['binning']``).
    pseudotime_column : default None
        Metadata column of pseudotime (must match the stored source identity). ``None`` uses the
        pseudotime column recorded on an AnnData/``sctidy_object``
        (``uns['sctidy']['defaults']['pseudotime']``, written by ``run_dpt``, ``run_slingshot``,
        ``order_monocle3_cells``/``run_monocle3_trajectory`` and
        ``add_monocle2_trajectory_to_anndata``) and raises when none is recorded or the column is
        gone; DataFrame input needs it explicitly.
    groupby : default None
        Metadata column of group labels (must match the stored source identity). ``None`` uses the
        active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
        ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
    sample_column : default None
        Optional sample-label column for the descriptive ``sample_support`` table.
    group_order : default None
        Group order; ``None`` uses the stored order. The resulting level order must equal the
        stored one.

    Returns
    -------
    dict with ``cell_groups``, ``bin_table``, ``composition_table``, ``boundary_table``,
    ``assignments``, ``sample_support``, ``binning``, ``diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.pseudotime_composition import apply_pseudotime_composition_bins
    >>> binned = apply_pseudotime_composition_bins(adata, binning=bin_selection['binning'], pseudotime_column='Pseudotime', groupby='celltype')
    """
    from sctidy.core._idents import resolve_groupby
    groupby = resolve_groupby(data, groupby, caller='apply_pseudotime_composition_bins')
    pseudotime_column = resolve_pseudotime_column(data, pseudotime_column,
                                                  caller='apply_pseudotime_composition_bins')
    if not isinstance(binning, dict):
        raise ValueError('binning must be a specification mapping')
    required = {'version', 'requested_initial_bin_count', 'initial_bin_count', 'bin_count',
                'min_cells_per_bin', 'auto_merge', 'cuts_after_initial_bin', 'assignments', 'source_identity', 'group_order'}
    if set(binning) != required:
        raise ValueError('binning has missing or unexpected fields')
    if _integer(binning['version'], 'version') != 1:
        raise ValueError('unsupported binning version')
    auto_merge = binning['auto_merge']
    if not isinstance(auto_merge, (bool, np.bool_)):
        raise ValueError('binning auto_merge must be bool or np.bool_')
    k, effective, segments, m = [_integer(binning[x], x) for x in
        ('requested_initial_bin_count', 'initial_bin_count', 'bin_count', 'min_cells_per_bin')]
    stored_order = binning['group_order']
    metadata, cells, levels, identity = _prepare(data, pseudotime_column, groupby, sample_column,
                                                stored_order if group_order is None else group_order)
    if not isinstance(stored_order, list) or levels != stored_order:
        raise ValueError('binning group order is inconsistent')
    _work_limit([k], [m], len(cells), len(levels))
    if k > len(cells):
        raise ValueError('binning seed count exceeds usable cells')
    try:
        pd.testing.assert_frame_equal(identity, binning['source_identity'])
    except (AssertionError, TypeError, ValueError) as exc:
        raise ValueError('binning source identity differs (ID/PT/group)') from exc
    cuts = binning['cuts_after_initial_bin']
    if not isinstance(cuts, list):
        raise ValueError('binning cuts must be a sorted unique list')
    validated = [_integer(x, 'cut') for x in cuts]
    initial, counts = _seed(cells, levels, k)
    expected_cuts, _ = _optimize(counts, bool(auto_merge))
    if (effective != len(counts) or segments != len(cuts) + 1 or validated != sorted(set(validated))
            or any(x >= effective for x in validated) or counts.sum(axis=1).min() < m
            or validated != expected_cuts):
        raise ValueError('binning cuts, counts or initial support are inconsistent')
    result, missing = _tables(metadata, cells, levels, initial, cuts, sample_column)
    try:
        pd.testing.assert_frame_equal(result['assignments'], binning['assignments'])
    except (AssertionError, TypeError, ValueError) as exc:
        raise ValueError('binning assignments are corrupted or inconsistent with cuts') from exc
    result.update(binning=_spec(k, counts, m, cuts, result['assignments'], identity, levels, auto_merge),
                  diagnostics=dict(n_usable_cells=len(cells), excluded_cell_count=len(metadata) - len(cells),
                                   missing_sample_label_count=missing))
    return result


_CANDIDATE_COLUMNS = ['initial_bin_count', 'min_cells_per_bin', 'minimum_seed_cells', 'maximum_seed_cells',
                      'effective_initial_bin_count', 'evaluation_status', 'score', 'n_segments', 'reason',
                      'selected']
_CONDITION_TEST_COLUMNS = ['stratum_id', 'branch', 'bin', 'n_cells', 'n_samples', 'n_conditions',
                           'statistic', 'p_value', 'q_value', 'n_permutations']
_CONDITION_COMPOSITION_COLUMNS = ['stratum_id', 'branch', 'bin', 'group', 'condition', 'n_cells',
                                  'condition_bin_n_cells', 'proportion', 'bin_n_cells', 'bin_proportion']
_CONDITION_SHIFT_COLUMNS = ['stratum_id', 'branch', 'bin', 'group', 'condition', 'n_cells',
                            'condition_bin_n_cells', 'proportion', 'overall_proportion', 'difference']
_CONDITION_BOUNDARY_COLUMNS = ['stratum_id', 'branch', 'condition', 'boundary_id', 'breakpoint_pseudotime',
                               'breakpoint_shift', 'pooled_breakpoint_pseudotime', 'before_pseudotime_max',
                               'after_pseudotime_min', 'composition_total_variation']
_CONDITION_SEGMENT_COLUMNS = ['stratum_id', 'branch', 'condition', 'n_cells', 'n_usable_cells', 'status',
                              'recommendation_available', 'selected_initial_bin_count',
                              'selected_final_segment_count', 'min_cells_per_bin', 'score']
_STRATA_COLUMNS = ['stratum_id', 'n_cells', 'n_usable_cells', 'status', 'recommendation_available',
                   'selected_initial_bin_count', 'selected_final_segment_count', 'min_cells_per_bin', 'score']


def _metadata(data):
    if isinstance(data, pd.DataFrame):
        return data
    import anndata as ad
    from sctidy.core.tidy_object import sctidy_object
    if isinstance(data, sctidy_object):
        return data.meta
    if isinstance(data, ad.AnnData):
        return data.obs
    raise TypeError('data must be a DataFrame, AnnData or sctidy_object')


def _label_column(metadata, column, name):
    if not isinstance(column, str) or not column.strip() or column not in metadata:
        raise ValueError(f'{name} must name an existing metadata column')
    series = metadata[column]
    if isinstance(series.dtype, pd.CategoricalDtype):
        if any(not isinstance(v, str) for v in series.cat.categories):
            raise TypeError(f'{name} categories must be strings')
    elif not (pd.api.types.is_string_dtype(series.dtype) or pd.api.types.is_object_dtype(series.dtype)):
        raise TypeError(f'{name} must be string or categorical')
    if any(not isinstance(v, str) for v in series.dropna()):
        raise TypeError(f'{name} must contain string labels (or string categorical labels)')
    return series


def _missing_labels(series):
    return series.astype(object).map(lambda x: not (isinstance(x, str) and bool(x.strip()))).to_numpy(dtype=bool)


def _usable_mask(metadata, pseudotime_column, groupby):
    pt = metadata[pseudotime_column].to_numpy(dtype=float, na_value=np.nan)
    group_ok = metadata[groupby].astype(object).map(
        lambda x: isinstance(x, str) and bool(x.strip())).to_numpy(dtype=bool)
    return np.isfinite(pt) & group_ok


def _strata_columns(metadata, strata_columns, reserved):
    if isinstance(strata_columns, (str, bytes)):
        raise ValueError('strata_columns must be a nonempty sequence of unique column names')
    try:
        columns = list(strata_columns)
    except TypeError as exc:
        raise ValueError('strata_columns must be a nonempty sequence of unique column names') from exc
    if (not columns or len(columns) > 100 or any(not isinstance(c, str) or not c.strip() for c in columns)
            or len(set(columns)) != len(columns)):
        raise ValueError('strata_columns must be a nonempty sequence of unique column names')
    for column in columns:
        if column not in metadata:
            raise ValueError('strata_columns must name existing metadata columns')
        if column in reserved:
            raise ValueError(f'strata_columns cannot reuse {column!r}')
        _label_column(metadata, column, column)
    return columns


def _stratum_labels(metadata, columns):
    frame = metadata[columns]
    missing = np.zeros(len(metadata), dtype=bool)
    for column in columns:
        missing |= _missing_labels(frame[column])
    values = frame.astype(object).to_numpy()
    labels = [None if missing[i] else tuple(row) for i, row in enumerate(values)]
    return labels, missing


def _grids(bin_candidates, min_cells_candidates, max_bins, auto_merge):
    maximum = _integer(max_bins, 'max_bins')
    if not isinstance(auto_merge, (bool, np.bool_)):
        raise ValueError('auto_merge must be bool or np.bool_')
    upper = min(40, maximum)
    ks = _grid(bin_candidates, 'bin_candidates') if bin_candidates is not None else \
        list(range(10 if upper >= 10 else 1, upper + 1))
    ms = _grid(min_cells_candidates, 'min_cells_candidates') if min_cells_candidates is not None else \
        list(range(10, 41))
    return maximum, ks, ms


def _empty_combined(metadata, columns, key, cast_strings=()):
    if key == 'candidate_table':
        frame = pd.DataFrame(columns=_CANDIDATE_COLUMNS)
    else:
        frame = _empty_tables(metadata.iloc[:0])[key].copy()
    for position, column in enumerate(columns):
        frame.insert(position, column, pd.Series(dtype='string' if column in cast_strings else object))
    frame.insert(0, 'stratum_id', pd.Series(dtype='Int64'))
    return frame


def _combine(results, labels_by_sid, columns, key, cast_strings=(), metadata=None):
    parts = []
    for sid, result in results.items():
        if result is None:
            continue
        frame = result.get(key)
        if frame is None or len(frame) == 0:
            continue
        frame = frame.copy()
        for position, (column, value) in enumerate(zip(columns, labels_by_sid[sid]), start=1):
            frame.insert(position - 1, column, value)
        frame.insert(0, 'stratum_id', sid)
        parts.append(frame.reset_index(drop=True))
    if not parts:
        return _empty_combined(metadata, columns, key, cast_strings)
    combined = pd.concat(parts, ignore_index=True)
    for column in cast_strings:
        if column in combined:
            combined[column] = pd.array(combined[column], dtype='string')
    return combined


def _combine_cell_groups(metadata, results):
    out = _empty_tables(metadata)['cell_groups']
    position = list(out.columns).index('composition_pt_max') + 1
    out.insert(position, 'composition_stratum_id', pd.array([pd.NA] * len(out), dtype='Int64'))
    pieces = []
    for sid, result in results.items():
        if result is None:
            continue
        frame = result['cell_groups']
        piece = frame[['cell_id', 'composition_bin', 'composition_group_id', 'composition_group_label',
                       'composition_region_type', 'composition_pt_min', 'composition_pt_max']].copy()
        piece['composition_stratum_id'] = pd.array([sid] * len(piece), dtype='Int64')
        pieces.append(piece)
    if not pieces:
        return out
    combined = pd.concat(pieces, ignore_index=True).set_index('cell_id').reindex(metadata.index)
    out['composition_bin'] = pd.array(combined['composition_bin'], dtype='Int64')
    out['composition_group_id'] = pd.array(combined['composition_group_id'], dtype='Int64')
    out['composition_group_label'] = pd.array(combined['composition_group_label'], dtype='string')
    out['composition_region_type'] = pd.array(combined['composition_region_type'], dtype='string')
    out['composition_pt_min'] = combined['composition_pt_min'].to_numpy(dtype=float)
    out['composition_pt_max'] = combined['composition_pt_max'].to_numpy(dtype=float)
    out['composition_stratum_id'] = pd.array(combined['composition_stratum_id'], dtype='Int64')
    return out


def _strata_frame(rows, columns, cast_strings=()):
    frame = pd.DataFrame(rows)
    ordered = ['stratum_id', *columns] + [c for c in _STRATA_COLUMNS if c not in ('stratum_id', *columns)]
    ordered += [c for c in frame.columns if c not in ordered]
    frame = frame[ordered]
    for column in ('stratum_id', 'n_cells', 'n_usable_cells', 'selected_initial_bin_count',
                   'selected_final_segment_count', 'min_cells_per_bin'):
        if column in frame:
            frame[column] = frame[column].astype('Int64')
    if 'score' in frame:
        frame['score'] = frame['score'].astype(float)
    for column in cast_strings:
        if column in frame:
            frame[column] = pd.array(frame[column], dtype='string')
    return frame


@sctidy_io
@single_threaded
def stratify_pseudotime_composition_bins(data, *, pseudotime_column=None, groupby=None, strata_columns,
                                          sample_column=None, bin_candidates=None,
                                          min_cells_candidates=None, max_bins=40,
                                          auto_merge=True, group_order=None):
    """Run the composition selector separately within each stratum of metadata columns.

    Strata are the observed combinations of string/categorical ``strata_columns`` (e.g. a
    trajectory branch column and a condition column); cells with a missing or blank stratum label
    are excluded and reported in diagnostics. Each stratum reuses the selector unchanged (same
    objective, grids, ordering and work limits), so per-stratum ``binning`` specifications replay
    with ``apply_pseudotime_composition_bins`` on the stratum subset. Inputs remain untouched and
    no file is written.

    Parameters
    ----------
    data : required
        Barcode-indexed metadata DataFrame, AnnData (``obs``) or ``sctidy_object`` (``meta``); not
        modified.
    pseudotime_column : default None
        Real numeric (non-boolean) metadata column of pseudotime. ``None`` uses the pseudotime
        column recorded on an AnnData/``sctidy_object``
        (``uns['sctidy']['defaults']['pseudotime']``, written by ``run_dpt``, ``run_slingshot``,
        ``order_monocle3_cells``/``run_monocle3_trajectory`` and
        ``add_monocle2_trajectory_to_anndata``) and raises when none is recorded or the column is
        gone; DataFrame input needs it explicitly.
    groupby : default None
        String or categorical metadata column of group labels (e.g. cell types). ``None`` uses the
        active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
        ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
    strata_columns : required
        Nonempty sequence of unique metadata column names of string or categorical labels; each
        observed label combination is one stratum. Columns must differ from ``pseudotime_column``,
        ``groupby`` and ``sample_column``.
    sample_column : default None
        Optional metadata column of sample labels used only for each stratum's descriptive
        ``sample_support`` table; missing labels do not exclude cells.
    bin_candidates : default None
        Grid of positive integer seed bin counts passed to each stratum selector (sorted,
        deduplicated, not clipped by ``max_bins``). ``None`` uses 10 through ``min(40, max_bins)``
        (1 through that bound when it is below 10).
    min_cells_candidates : default None
        Grid of positive integer minimum cells per seed bin passed to each stratum selector.
        ``None`` uses 10 through 40.
    max_bins : default 40
        Positive integer upper bound for the default seed grid.
    auto_merge : default True
        Bool; ``True`` merges seed bins by dynamic programming, ``False`` scores the unmerged seed
        partition.
    group_order : default None
        Unique nonblank group labels placed first in the level order in every stratum; remaining
        observed labels follow lexically.

    Returns
    -------
    dict with ``strata`` (one row per stratum: ``stratum_id``, the stratum columns, cell counts,
    selector status, selected counts and score), ``results`` (``{stratum_id: selector result}``,
    ``None`` for a stratum without usable cells), ``bin_table``, ``composition_table``,
    ``boundary_table``, ``assignments``, ``sample_support`` and ``candidate_table`` (the selector
    tables concatenated with leading ``stratum_id`` and stratum columns), ``cell_groups`` (all
    input rows with the composition columns and ``composition_stratum_id``), ``binning``
    (``{stratum_id: specification or None}``), ``configuration`` and ``diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.pseudotime_composition import stratify_pseudotime_composition_bins
    >>> stratified = stratify_pseudotime_composition_bins(adata, pseudotime_column='Pseudotime', groupby='celltype', strata_columns=['branch', 'condition'], sample_column='sample')
    """
    from sctidy.core._idents import resolve_groupby
    groupby = resolve_groupby(data, groupby, caller='stratify_pseudotime_composition_bins')
    pseudotime_column = resolve_pseudotime_column(data, pseudotime_column,
                                                  caller='stratify_pseudotime_composition_bins')
    maximum, ks, ms = _grids(bin_candidates, min_cells_candidates, max_bins, auto_merge)
    metadata, cells, levels, identity = _prepare(data, pseudotime_column, groupby, sample_column, group_order)
    reserved = {pseudotime_column, groupby}
    if sample_column is not None:
        reserved.add(sample_column)
    columns = _strata_columns(metadata, strata_columns, reserved)
    labels, missing = _stratum_labels(metadata, columns)
    observed = sorted({label for label in labels if label is not None})
    if not observed:
        raise ValueError('No cells have complete nonmissing string stratum labels')
    if len(observed) > 1000 or len(observed) * len(ks) * len(ms) > 100000:
        raise ValueError('unreasonable composition work: reduce strata, candidate grid or observed groups; see resource limits')
    usable = _usable_mask(metadata, pseudotime_column, groupby)
    results, rows, binning, labels_by_sid = {}, [], {}, {}
    for sid, label in enumerate(observed, start=1):
        mask = np.array([lab == label for lab in labels], dtype=bool)
        n_usable = int((usable & mask).sum())
        if n_usable == 0:
            result = None
            row = dict(stratum_id=sid, n_cells=int(mask.sum()), n_usable_cells=0,
                       status='no_usable_cells', recommendation_available=False,
                       selected_initial_bin_count=pd.NA, selected_final_segment_count=pd.NA,
                       min_cells_per_bin=pd.NA, score=np.nan)
            binning[sid] = None
        else:
            result = select_pseudotime_composition_bins(
                metadata.loc[mask], pseudotime_column=pseudotime_column, groupby=groupby,
                sample_column=sample_column, bin_candidates=ks, min_cells_candidates=ms,
                max_bins=maximum, auto_merge=bool(auto_merge), group_order=group_order)
            selection = result['selection']
            row = dict(stratum_id=sid, n_cells=int(mask.sum()), n_usable_cells=n_usable,
                       status=selection['status'],
                       recommendation_available=bool(selection['recommendation_available']),
                       selected_initial_bin_count=selection['selected_initial_bin_count'],
                       selected_final_segment_count=selection['selected_final_segment_count'],
                       min_cells_per_bin=selection['min_cells_per_bin'], score=selection['score'])
            binning[sid] = result['binning']
        row.update(zip(columns, label))
        results[sid] = result
        labels_by_sid[sid] = tuple(label)
        rows.append(row)
    strata = _strata_frame(rows, columns, cast_strings=tuple(columns))
    tables = {key: _combine(results, labels_by_sid, columns, key, cast_strings=tuple(columns),
                            metadata=metadata)
              for key in ('bin_table', 'composition_table', 'boundary_table', 'assignments',
                          'sample_support', 'candidate_table')}
    result = dict(strata=strata, results=results, binning=binning, **tables,
                  cell_groups=_combine_cell_groups(metadata, results),
                  configuration=dict(pseudotime_column=pseudotime_column, groupby=groupby,
                                     strata_columns=columns, sample_column=sample_column,
                                     bin_candidates=ks, min_cells_candidates=ms, max_bins=maximum,
                                     auto_merge=bool(auto_merge), group_order=list(levels)),
                  diagnostics=dict(n_strata=len(observed), n_usable_cells=int((usable & ~missing).sum()),
                                   excluded_cell_count=len(metadata) - int((usable & ~missing).sum()),
                                   missing_stratum_label_count=int(missing.sum()),
                                   n_observed_groups=len(levels), objective=_OBJECTIVE,
                                   interpretation='Descriptive per-stratum segmentation with the '
                                                  'grid-limited selector; strata are analyzed '
                                                  'independently and scores are not significance '
                                                  'tests.'))
    return result


def _bh_adjust(pvalues):
    values = np.asarray(pvalues, dtype=float)
    out = np.full(values.shape, np.nan)
    ok = np.isfinite(values)
    if not ok.any():
        return out
    selected = values[ok]
    count = len(selected)
    order = np.argsort(selected, kind='stable')
    ranked = selected[order] * count / np.arange(1, count + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty(count)
    adjusted[order] = np.minimum(ranked, 1.0)
    out[ok] = adjusted
    return out


def _condition_statistic(counts):
    """Generalized condition composition distance per unit; counts have shape (C, U, G)."""
    condition_totals = counts.sum(axis=2)
    unit_totals = counts.sum(axis=0)
    unit_n = unit_totals.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        condition_props = counts / condition_totals[:, :, None]
        overall_props = unit_totals / unit_n[:, None]
    valid = (condition_totals > 0) & (unit_n[None, :] > 0)
    difference = np.abs(condition_props - overall_props[None, :, :]).sum(axis=2)
    difference = np.where(valid, difference, 0.0)
    return 0.5 * difference.sum(axis=0)


@sctidy_io
@single_threaded
def compare_pseudotime_composition_conditions(data, *, pseudotime_column=None, groupby=None,
                                              condition_column, sample_column=None,
                                              branch_column=None, binning=None,
                                              bin_candidates=None, min_cells_candidates=None,
                                              max_bins=40, auto_merge=True, group_order=None,
                                              n_permutations=1000, random_seed=0):
    """Compare pseudotime composition across experimental conditions, optionally within branches.

    Regions are selected once per trajectory branch (``branch_column``; all cells as one stratum
    when ``None``) with ``select_pseudotime_composition_bins`` (or replayed from ``binning``).
    Within each branch region the composition of ``groupby`` labels is compared across
    ``condition_column`` with a sample-level permutation test: condition labels are permuted among
    samples (each sample must map to one condition), and the statistic is
    ``0.5 * sum_c sum_g |p_cg - p_g|`` (total-variation distance for two conditions). Per-condition
    breakpoints are also selected separately and reported as descriptive shifts against the pooled
    branch breakpoints. Inputs remain untouched and no file is written.

    Parameters
    ----------
    data : required
        Barcode-indexed metadata DataFrame, AnnData (``obs``) or ``sctidy_object`` (``meta``); not
        modified.
    pseudotime_column : default None
        Real numeric (non-boolean) metadata column of pseudotime. ``None`` uses the pseudotime
        column recorded on an AnnData/``sctidy_object``
        (``uns['sctidy']['defaults']['pseudotime']``, written by ``run_dpt``, ``run_slingshot``,
        ``order_monocle3_cells``/``run_monocle3_trajectory`` and
        ``add_monocle2_trajectory_to_anndata``) and raises when none is recorded or the column is
        gone; DataFrame input needs it explicitly.
    groupby : default None
        String or categorical metadata column of group labels (e.g. cell types or branches).
        ``None`` uses the active identity (``uns['sctidy']['defaults']['idents']``, set by
        ``set_idents``, ``find_clusters`` or ``run_samples_clustering``) and raises when none is
        recorded.
    condition_column : required
        String or categorical metadata column of experimental condition labels; cells with a
        missing or blank label are excluded from the comparison.
    sample_column : default None
        Metadata column of sample labels (the permutation unit). Samples in analyzed strata must
        have nonmissing labels and each sample must map to a single condition. ``None`` uses the
        default sample column (``uns['sctidy']['defaults']['sample']``, set by
        ``set_default_sample`` or on reading), else the only one of ``sample_id``, ``sample``,
        ``orig.ident``, ``orig_ident`` in ``obs``; it raises when there is none or several.
    branch_column : default None
        Optional string or categorical metadata column of trajectory branch labels; regions are
        selected per branch and condition comparisons are made within each branch. ``None`` treats
        all cells as one stratum.
    binning : default None
        ``None`` selects regions; a single specification (from a selector result) when
        ``branch_column`` is ``None``, or a ``{branch_label: specification}`` mapping when
        ``branch_column`` is given (a branch without an entry is selected automatically). Cannot be
        combined with ``bin_candidates`` or ``min_cells_candidates``.
    bin_candidates : default None
        Grid of positive integer seed bin counts passed to each selector call. ``None`` uses 10
        through ``min(40, max_bins)`` (1 through that bound when it is below 10).
    min_cells_candidates : default None
        Grid of positive integer minimum cells per seed bin. ``None`` uses 10 through 40.
    max_bins : default 40
        Positive integer upper bound for the default seed grid.
    auto_merge : default True
        Bool; ``True`` merges seed bins by dynamic programming, ``False`` scores the unmerged seed
        partition.
    group_order : default None
        Unique nonblank group labels placed first in the level order.
    n_permutations : default 1000
        Positive integer number of sample-level condition permutations (at most 100000).
    random_seed : default 0
        Nonnegative integer seed for the local NumPy generator; caller RNG state is not used or
        modified.

    Returns
    -------
    dict with ``strata`` (one row per branch stratum with the pooled selector status), ``results``
    (``{stratum_id: pooled selector or replay result}``), ``bin_table``, ``composition_table``,
    ``boundary_table``, ``assignments``, ``sample_support``, ``candidate_table``, ``binning``
    (``{stratum_id: specification or None}``), ``condition_segmentation`` (per branch and condition
    selector status), ``condition_boundary_table`` (per-condition breakpoints with
    ``breakpoint_shift`` against the pooled breakpoint of the same ``boundary_id``),
    ``condition_composition_table`` (region composition by condition),
    ``condition_group_shift_table`` (per-group proportions and differences),
    ``condition_test_table`` (permutation statistic, ``p_value``, Benjamini-Hochberg ``q_value``),
    ``cell_groups`` (all input rows with composition columns and ``composition_stratum_id``),
    ``configuration``, ``diagnostics``, ``status`` and ``recommendation_available``.

    Examples
    --------
    >>> from sctidy.trajectory.pseudotime_composition import compare_pseudotime_composition_conditions
    >>> compared = compare_pseudotime_composition_conditions(adata, pseudotime_column='Pseudotime', groupby='branch', condition_column='condition', sample_column='sample', branch_column='State')
    """
    from sctidy.core._idents import resolve_groupby
    groupby = resolve_groupby(data, groupby, caller='compare_pseudotime_composition_conditions')
    pseudotime_column = resolve_pseudotime_column(data, pseudotime_column,
                                                  caller='compare_pseudotime_composition_conditions')
    maximum, ks, ms = _grids(bin_candidates, min_cells_candidates, max_bins, auto_merge)
    n_perm = _integer(n_permutations, 'n_permutations')
    if n_perm > 100000:
        raise ValueError('n_permutations must be <= 100000')
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, Integral) or random_seed < 0:
        raise ValueError('random_seed must be a nonnegative integer')
    from sctidy.core._idents import resolve_sample_column
    sample_column = resolve_sample_column(data, sample_column, caller='compare_pseudotime_composition_conditions')
    metadata, cells, levels, identity = _prepare(data, pseudotime_column, groupby, sample_column, group_order)
    checked = [('condition_column', condition_column)]
    if branch_column is not None:
        checked.append(('branch_column', branch_column))
    for name, column in checked:
        if not isinstance(column, str) or not column.strip() or column not in metadata:
            raise ValueError(f'{name} must name an existing metadata column')
        if column in {pseudotime_column, groupby, sample_column}:
            raise ValueError(f'{name} must differ from pseudotime_column, groupby and sample_column')
    if branch_column is not None and branch_column == condition_column:
        raise ValueError('branch_column must differ from condition_column')
    condition_series = _label_column(metadata, condition_column, 'condition_column')
    branch_series = _label_column(metadata, branch_column, 'branch_column') if branch_column is not None else None
    if binning is not None:
        if not isinstance(binning, dict):
            raise ValueError('binning must be a specification mapping, a branch-label mapping or None')
        if bin_candidates is not None or min_cells_candidates is not None:
            raise ValueError('binning cannot be combined with bin_candidates or min_cells_candidates')
        if branch_column is None and 'version' not in binning:
            raise ValueError('binning must be a single specification when branch_column is None')
        if branch_column is not None and 'version' in binning:
            raise ValueError('binning must map branch labels to specifications when branch_column is given')
    if branch_column is None:
        branch_missing = np.zeros(len(metadata), dtype=bool)
        branch_values = np.array([None] * len(metadata), dtype=object)
        strata = [(1, None)]
    else:
        branch_missing = _missing_labels(branch_series)
        branch_values = branch_series.astype(object).to_numpy()
        observed = sorted({str(v) for v, bad in zip(branch_values, branch_missing) if not bad})
        if not observed:
            raise ValueError('No cells have nonmissing string branch labels')
        if len(observed) > 1000 or len(observed) * len(ks) * len(ms) > 100000:
            raise ValueError('unreasonable composition work: reduce strata, candidate grid or observed groups; see resource limits')
        strata = list(enumerate(observed, start=1))
        if binning is not None:
            extra = sorted(set(binning) - set(observed))
            if extra:
                raise ValueError(f'binning contains unobserved branch labels: {extra}')
    condition_missing = _missing_labels(condition_series)
    condition_values = condition_series.astype(object).to_numpy()
    usable_full = _usable_mask(metadata, pseudotime_column, groupby)
    results, rows, binning_out, labels_by_sid, available_by_sid = {}, [], {}, {}, {}
    for sid, branch in strata:
        if branch is None:
            mask = np.ones(len(metadata), dtype=bool)
        else:
            mask = np.array([not bad and value == branch
                             for value, bad in zip(branch_values, branch_missing)], dtype=bool)
        n_usable = int((usable_full & mask).sum())
        spec = None
        if binning is not None:
            spec = binning if branch_column is None else binning.get(branch)
        selection_fields = dict(selected_initial_bin_count=pd.NA, selected_final_segment_count=pd.NA,
                                min_cells_per_bin=pd.NA, score=np.nan)
        if n_usable == 0:
            result, status, available = None, 'no_usable_cells', False
        elif spec is not None:
            applied = apply_pseudotime_composition_bins(
                metadata.loc[mask], binning=spec, pseudotime_column=pseudotime_column, groupby=groupby,
                sample_column=sample_column, group_order=group_order)
            result = dict(applied)
            result['selection'] = dict(status='binning_replayed', recommendation_available=True,
                                       selected_initial_bin_count=spec['requested_initial_bin_count'],
                                       selected_final_segment_count=spec['bin_count'],
                                       min_cells_per_bin=spec['min_cells_per_bin'], score=np.nan)
            result['candidate_table'] = pd.DataFrame(columns=_CANDIDATE_COLUMNS)
            status, available = 'binning_replayed', True
            selection_fields = dict(selected_initial_bin_count=spec['requested_initial_bin_count'],
                                    selected_final_segment_count=spec['bin_count'],
                                    min_cells_per_bin=spec['min_cells_per_bin'], score=np.nan)
        else:
            result = select_pseudotime_composition_bins(
                metadata.loc[mask], pseudotime_column=pseudotime_column, groupby=groupby,
                sample_column=sample_column, bin_candidates=ks, min_cells_candidates=ms,
                max_bins=maximum, auto_merge=bool(auto_merge), group_order=group_order)
            selection = result['selection']
            status = selection['status']
            available = bool(selection['recommendation_available'])
            selection_fields = dict(selected_initial_bin_count=selection['selected_initial_bin_count'],
                                    selected_final_segment_count=selection['selected_final_segment_count'],
                                    min_cells_per_bin=selection['min_cells_per_bin'],
                                    score=selection['score'])
        results[sid] = result
        available_by_sid[sid] = available
        labels_by_sid[sid] = (branch,)
        binning_out[sid] = result['binning'] if result is not None else None
        rows.append(dict(stratum_id=sid, branch=branch, n_cells=int(mask.sum()), n_usable_cells=n_usable,
                         status=status, recommendation_available=available, **selection_fields))
    strata_frame = _strata_frame(rows, ['branch'], cast_strings=('branch',))
    tables = {key: _combine(results, labels_by_sid, ['branch'], key, cast_strings=('branch',),
                            metadata=metadata)
              for key in ('bin_table', 'composition_table', 'boundary_table', 'assignments',
                          'sample_support', 'candidate_table')}
    condition_rows, condition_boundary_rows = [], []
    for sid, branch in strata:
        if not available_by_sid.get(sid, False):
            continue
        branch_mask = np.ones(len(metadata), dtype=bool) if branch is None else np.array(
            [not bad and value == branch for value, bad in zip(branch_values, branch_missing)], dtype=bool)
        conditions_here = sorted({value for value, bad, inside in
                                  zip(condition_values, condition_missing, branch_mask)
                                  if inside and not bad})
        pooled_boundary = results[sid]['boundary_table'].set_index('boundary_id')['breakpoint_pseudotime']
        for condition in conditions_here:
            cmask = branch_mask & ~condition_missing & (condition_values == condition)
            n_usable_condition = int((usable_full & cmask).sum())
            if n_usable_condition == 0:
                condition_rows.append(dict(stratum_id=sid, branch=branch, condition=condition,
                                           n_cells=int(cmask.sum()), n_usable_cells=0,
                                           status='no_usable_cells', recommendation_available=False,
                                           selected_initial_bin_count=pd.NA,
                                           selected_final_segment_count=pd.NA,
                                           min_cells_per_bin=pd.NA, score=np.nan))
                continue
            cres = select_pseudotime_composition_bins(
                metadata.loc[cmask], pseudotime_column=pseudotime_column, groupby=groupby,
                sample_column=sample_column, bin_candidates=ks, min_cells_candidates=ms,
                max_bins=maximum, auto_merge=bool(auto_merge), group_order=group_order)
            csel = cres['selection']
            condition_rows.append(dict(stratum_id=sid, branch=branch, condition=condition,
                                       n_cells=int(cmask.sum()), n_usable_cells=n_usable_condition,
                                       status=csel['status'],
                                       recommendation_available=bool(csel['recommendation_available']),
                                       selected_initial_bin_count=csel['selected_initial_bin_count'],
                                       selected_final_segment_count=csel['selected_final_segment_count'],
                                       min_cells_per_bin=csel['min_cells_per_bin'], score=csel['score']))
            if csel['recommendation_available']:
                for _, boundary in cres['boundary_table'].iterrows():
                    boundary_id = int(boundary['boundary_id'])
                    pooled_bp = float(pooled_boundary[boundary_id]) if boundary_id in pooled_boundary.index else np.nan
                    breakpoint = float(boundary['breakpoint_pseudotime'])
                    condition_boundary_rows.append(dict(
                        stratum_id=sid, branch=branch, condition=condition, boundary_id=boundary_id,
                        breakpoint_pseudotime=breakpoint,
                        breakpoint_shift=breakpoint - pooled_bp if np.isfinite(pooled_bp) else np.nan,
                        pooled_breakpoint_pseudotime=pooled_bp,
                        before_pseudotime_max=float(boundary['before_pseudotime_max']),
                        after_pseudotime_min=float(boundary['after_pseudotime_min']),
                        composition_total_variation=float(boundary['composition_total_variation'])))
    if condition_rows:
        condition_segmentation = pd.DataFrame(condition_rows)[_CONDITION_SEGMENT_COLUMNS]
        for column in ('stratum_id', 'n_cells', 'n_usable_cells', 'selected_initial_bin_count',
                       'selected_final_segment_count', 'min_cells_per_bin'):
            condition_segmentation[column] = condition_segmentation[column].astype('Int64')
        condition_segmentation['score'] = condition_segmentation['score'].astype(float)
        condition_segmentation['branch'] = pd.array(condition_segmentation['branch'], dtype='string')
    else:
        condition_segmentation = pd.DataFrame(columns=_CONDITION_SEGMENT_COLUMNS)
    if condition_boundary_rows:
        condition_boundaries = pd.DataFrame(condition_boundary_rows)[_CONDITION_BOUNDARY_COLUMNS]
        condition_boundaries['branch'] = pd.array(condition_boundaries['branch'], dtype='string')
    else:
        condition_boundaries = pd.DataFrame(columns=_CONDITION_BOUNDARY_COLUMNS)

    positions = metadata.index.get_indexer(cells.cell_id.to_numpy())
    cell_condition = condition_values[positions]
    cell_condition_missing = condition_missing[positions]
    cell_sample = metadata[sample_column].iloc[positions].tolist()
    if branch_column is None:
        cell_branch = np.array([None] * len(cells), dtype=object)
        cell_branch_missing = np.zeros(len(cells), dtype=bool)
    else:
        cell_branch = branch_values[positions]
        cell_branch_missing = branch_missing[positions]
    cell_frame = pd.DataFrame({'cell_id': cells.cell_id.to_numpy(), 'group': cells.group.to_numpy(),
                               'condition': cell_condition, 'sample': cell_sample,
                               'branch': cell_branch, 'condition_missing': cell_condition_missing,
                               'branch_missing': cell_branch_missing})
    assigned_parts = []
    for sid in sorted(results):
        if not available_by_sid.get(sid, False):
            continue
        frame = results[sid]['assignments'][['cell_id', 'bin']].copy()
        frame['stratum_id'] = sid
        assigned_parts.append(frame)
    if assigned_parts:
        analysis = cell_frame.merge(pd.concat(assigned_parts, ignore_index=True), on='cell_id', how='inner')
        analysis = analysis[~analysis['condition_missing'] & ~analysis['branch_missing']].reset_index(drop=True)
    else:
        analysis = cell_frame.iloc[:0].copy()
        analysis['bin'] = pd.Series(dtype='int64')
        analysis['stratum_id'] = pd.Series(dtype='int64')
    if len(analysis) and any(_sample_missing(v) for v in analysis['sample']):
        raise ValueError('sample_column has missing labels for cells in analyzed strata')
    used_keys = {(type(v), v) for v in analysis['sample']}
    sample_keys, sample_index = [], {}
    for value in metadata[sample_column]:
        if _sample_missing(value):
            continue
        key = (type(value), value)
        if key in used_keys and key not in sample_index:
            sample_index[key] = len(sample_keys)
            sample_keys.append(key)
    analysis_keys = [(type(v), v) for v in analysis['sample']]
    analysis_sample_idx = np.array([sample_index[k] for k in analysis_keys], dtype=np.int64)
    sample_condition = {}
    for key, condition in zip(analysis_keys, analysis['condition']):
        if key in sample_condition and sample_condition[key] != condition:
            raise ValueError('each sample must map to a single condition')
        sample_condition[key] = condition
    conditions = sorted(set(analysis['condition'])) if len(analysis) else []
    condition_index = {condition: index for index, condition in enumerate(conditions)}
    sample_condition_codes = np.array([condition_index[sample_condition[key]] for key in sample_keys],
                                      dtype=np.int64)
    if len(analysis):
        unit_frame = analysis[['stratum_id', 'bin']].drop_duplicates().sort_values(
            ['stratum_id', 'bin'], kind='stable').reset_index(drop=True)
        unit_frame['unit'] = np.arange(len(unit_frame), dtype=np.int64)
        analysis = analysis.merge(unit_frame, on=['stratum_id', 'bin'], how='left')
        units = unit_frame
    else:
        units = pd.DataFrame(columns=['stratum_id', 'bin', 'unit'])
        analysis['unit'] = pd.Series(dtype='int64')
    n_samples_used = len(sample_keys)
    n_units = len(units)
    n_groups = len(levels)
    sample_counts = np.zeros((max(n_samples_used, 1), n_units, n_groups), dtype=np.int64)
    if len(analysis):
        group_codes = pd.Categorical(analysis['group'], categories=levels).codes
        np.add.at(sample_counts, (analysis_sample_idx, analysis['unit'].to_numpy(dtype=np.int64),
                                  group_codes), 1)
    n_conditions = len(conditions)
    if n_conditions:
        observed_onehot = np.zeros((max(n_samples_used, 1), n_conditions), dtype=np.int64)
        observed_onehot[np.arange(n_samples_used), sample_condition_codes] = 1
        observed_counts = np.tensordot(observed_onehot.T, sample_counts, axes=(1, 0))
        observed_stat = _condition_statistic(observed_counts)
    else:
        observed_counts = np.zeros((0, n_units, n_groups), dtype=np.int64)
        observed_stat = np.zeros(n_units)
    test_available = bool(len(analysis)) and n_conditions >= 2 and n_samples_used >= 2
    p_values = np.full(n_units, np.nan)
    if test_available:
        rng = np.random.default_rng(int(random_seed))
        exceed = np.zeros(n_units, dtype=np.int64)
        indices = np.arange(n_samples_used)
        for _ in range(n_perm):
            permuted = sample_condition_codes[rng.permutation(n_samples_used)]
            onehot = np.zeros((n_samples_used, n_conditions), dtype=np.int64)
            onehot[indices, permuted] = 1
            statistic = _condition_statistic(np.tensordot(onehot.T, sample_counts, axes=(1, 0)))
            exceed += statistic >= observed_stat - 1e-12
        p_values = (1 + exceed) / (n_perm + 1)
    q_values = _bh_adjust(p_values)
    branch_of_sid = {sid: branch for sid, branch in strata}
    test_rows, composition_rows, shift_rows = [], [], []
    for u, unit in enumerate(units.itertuples(index=False)):
        sid, b = int(unit.stratum_id), int(unit.bin)
        branch = branch_of_sid[sid]
        counts_unit = observed_counts[:, u, :]
        condition_totals = counts_unit.sum(axis=1)
        unit_totals = counts_unit.sum(axis=0)
        unit_n = int(unit_totals.sum())
        n_samples_unit = int((sample_counts[:, u, :].sum(axis=1) > 0).sum())
        test_rows.append(dict(stratum_id=sid, branch=branch, bin=b, n_cells=unit_n,
                              n_samples=n_samples_unit,
                              n_conditions=int((condition_totals > 0).sum()),
                              statistic=float(observed_stat[u]), p_value=float(p_values[u]),
                              q_value=float(q_values[u]), n_permutations=int(n_perm)))
        for g, group in enumerate(levels):
            overall = float(unit_totals[g] / unit_n) if unit_n else np.nan
            for c, condition in enumerate(conditions):
                number = int(counts_unit[c, g])
                denominator = int(condition_totals[c])
                proportion = float(number / denominator) if denominator else np.nan
                composition_rows.append(dict(stratum_id=sid, branch=branch, bin=b, group=group,
                                             condition=condition, n_cells=number,
                                             condition_bin_n_cells=denominator, proportion=proportion,
                                             bin_n_cells=unit_n, bin_proportion=overall))
                shift_rows.append(dict(stratum_id=sid, branch=branch, bin=b, group=group,
                                       condition=condition, n_cells=number,
                                       condition_bin_n_cells=denominator, proportion=proportion,
                                       overall_proportion=overall,
                                       difference=proportion - overall))
    if test_rows:
        condition_tests = pd.DataFrame(test_rows, columns=_CONDITION_TEST_COLUMNS)
        for column in ('stratum_id', 'bin', 'n_cells', 'n_samples', 'n_conditions', 'n_permutations'):
            condition_tests[column] = condition_tests[column].astype('Int64')
        condition_tests['branch'] = pd.array(condition_tests['branch'], dtype='string')
    else:
        condition_tests = pd.DataFrame(columns=_CONDITION_TEST_COLUMNS)
    if composition_rows:
        condition_composition = pd.DataFrame(composition_rows, columns=_CONDITION_COMPOSITION_COLUMNS)
        for column in ('stratum_id', 'bin', 'n_cells', 'condition_bin_n_cells', 'bin_n_cells'):
            condition_composition[column] = condition_composition[column].astype('Int64')
        condition_composition['branch'] = pd.array(condition_composition['branch'], dtype='string')
    else:
        condition_composition = pd.DataFrame(columns=_CONDITION_COMPOSITION_COLUMNS)
    if shift_rows:
        condition_shift = pd.DataFrame(shift_rows, columns=_CONDITION_SHIFT_COLUMNS)
        for column in ('stratum_id', 'bin', 'n_cells', 'condition_bin_n_cells'):
            condition_shift[column] = condition_shift[column].astype('Int64')
        condition_shift['branch'] = pd.array(condition_shift['branch'], dtype='string')
    else:
        condition_shift = pd.DataFrame(columns=_CONDITION_SHIFT_COLUMNS)
    recommendation_available = bool(any(available_by_sid.values()))
    status = ('no_recommendation' if not recommendation_available else
              'composition_compared' if test_available else 'no_test_available')
    result = dict(strata=strata_frame, results=results, binning=binning_out, **tables,
                  condition_segmentation=condition_segmentation,
                  condition_boundary_table=condition_boundaries,
                  condition_composition_table=condition_composition,
                  condition_group_shift_table=condition_shift,
                  condition_test_table=condition_tests,
                  cell_groups=_combine_cell_groups(metadata, results),
                  configuration=dict(pseudotime_column=pseudotime_column, groupby=groupby,
                                     condition_column=condition_column, sample_column=sample_column,
                                     branch_column=branch_column, bin_candidates=ks,
                                     min_cells_candidates=ms, max_bins=maximum,
                                     auto_merge=bool(auto_merge), group_order=list(levels),
                                     n_permutations=n_perm, random_seed=int(random_seed)),
                  diagnostics=dict(n_usable_cells=len(cells),
                                   excluded_cell_count=len(metadata) - len(cells),
                                   missing_condition_label_count=int((usable_full & condition_missing).sum()),
                                   missing_branch_label_count=(int((usable_full & branch_missing).sum())
                                                               if branch_column is not None else 0),
                                   n_strata=len(strata),
                                   n_branches=(len(strata) if branch_column is not None else 0),
                                   conditions=list(conditions), n_samples=n_samples_used,
                                   n_analyzed_cells=int(len(analysis)), n_units=int(n_units),
                                   n_permutations=int(n_perm), random_seed=int(random_seed),
                                   test_available=test_available,
                                   statistic='0.5*sum_c sum_g |p_cg - p_g| per region, sample-level '
                                             'permutation of condition labels',
                                   objective=_OBJECTIVE,
                                   interpretation='Descriptive segmentation per branch with sample-level '
                                                  'permutation tests of condition differences in region '
                                                  'composition; p-values are limited by the number of '
                                                  'samples, and per-condition breakpoints are '
                                                  'descriptive summaries.'),
                  status=status, recommendation_available=recommendation_available)
    return result
