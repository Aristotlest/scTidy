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
def select_pseudotime_composition_bins(data, *, pseudotime_column=None, groupby,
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
    groupby : required
        String or categorical metadata column of group labels (e.g. cell types).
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
def compare_pseudotime_composition_bin_sensitivity(data, *, pseudotime_column=None, groupby,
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
    groupby : required
        String or categorical metadata column of group labels.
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
def apply_pseudotime_composition_bins(data, *, binning, pseudotime_column=None, groupby,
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
    groupby : required
        Metadata column of group labels (must match the stored source identity).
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
