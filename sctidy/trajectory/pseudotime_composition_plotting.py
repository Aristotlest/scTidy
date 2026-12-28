"""R plot_monocle2_pseudotime_composition_breakpoints on prepared DDRTree coordinates.

Follows r_scripts/run_monocle_trajectory.R: automatic or replayed composition
segmentation, a trajectory plot with boundary-cell markers, a composition line
plot and the joined composition / boundary / cell-group tables. The R oracle
tests/trajectory/test_monocle_trajectory_r_oracle.py compares tables and built layers.
"""
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sctidy.trajectory.pseudotime_composition import (
    apply_pseudotime_composition_bins,
    select_pseudotime_composition_bins,
)
from sctidy.trajectory.monocle_trajectory_plotting import (
    plot_monocle2_trajectory,
    _discrete_scale,
    R_COLOURS,
    _PT,
)
from sctidy.plotting._plotnine_compat import stacked_plots
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy._utils.checks import _r_logical_flag as _flag

_REASONS = {   # R select_monocle2_composition_bins reason strings
    'unassessable_zero_pseudotime_span': 'Usable pseudotime has zero span; no region recommendation is available.',
    'no_feasible_combinations': 'No candidate satisfies the initial-grid and final-region support constraints.',
}
_COMPOSITION_COLUMNS = ['bin', 'group_label', 'pseudotime_min', 'pseudotime_max', 'pseudotime_mid', 'bin_n_cells',
                        'n_types', 'region_type', 'present_types', 'dominant_types', 'dominant_proportion',
                        'cell_type', 'n_cells', 'proportion']
_CORE_BOUNDARY = ['boundary_id', 'before_bin', 'after_bin', 'breakpoint_pseudotime', 'composition_total_variation']
_MARKER_BOUNDARY = ['marker_cell_id', 'marker_observed_pseudotime', 'marker_boundary_role', 'marker_cell_type',
                    'draw_group']


def _column(metadata, value, message):
    if value is not None and (not isinstance(value, str) or not value or value not in metadata):
        raise ValueError(message)


def _r_format_percent(values):
    """paste0(format(x * 100, trim = TRUE), "%"): one common decimal count
    (7 significant digits), NA for missing breaks."""
    x = np.asarray(values, dtype=float) * 100
    finite = x[np.isfinite(x)]
    decimals = 0
    for v in finite:
        text = f'{v:.7g}'
        if 'e' not in text and '.' in text:
            decimals = max(decimals, len(text.split('.')[1]))
    return [f'{v:.{decimals}f}%' if np.isfinite(v) else 'NA%' for v in x]


def _legend_labels(types):
    """.composition_legend_labels for display-safe names (<= 18 characters,
    wrapped at 16 by strwrap); longer names use R abbreviate(), not emulated."""
    import textwrap
    out = {}
    for t in dict.fromkeys(str(v) for v in types):
        if len(t) > 18:
            return None
        out[t] = '\n'.join(textwrap.wrap(t, 16, break_long_words=False, break_on_hyphens=False)) or t
    return out


def _cluster_markers(markers, coordinates, merge_distance):
    """.cluster_boundary_markers_from_coordinates: greedy complete-linkage
    groups on range-normalized coordinates, positions are group means."""
    ranges = []
    for col in ('x', 'y'):
        v = coordinates[col].to_numpy(float)
        v = v[np.isfinite(v)]
        r = float(v.max() - v.min()) if len(v) else np.nan
        ranges.append(1.0 if not np.isfinite(r) or r == 0 else r)
    points = markers[['data_dim_1', 'data_dim_2']].to_numpy(float) / np.asarray(ranges)
    dist = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
    clusters = np.zeros(len(markers), dtype=int)
    current = 0
    for i in range(len(markers)):
        if clusters[i]:
            continue
        current += 1
        members = [i]
        for j in np.flatnonzero((clusters == 0) & (dist[:, i] <= merge_distance)):
            if j != i and all(dist[j, members] <= merge_distance):
                members.append(int(j))
        clusters[members] = current
    rows = []
    for g in range(1, current + 1):
        sub = markers.loc[clusters == g]
        rows.append(dict(group=g, data_dim_1=float(sub.data_dim_1.mean()), data_dim_2=float(sub.data_dim_2.mean()),
                         label=', '.join(sub.marker_label), first_cell=sub.cell_id.iloc[0],
                         boundary_ids=tuple(sub.boundary_id)))
    return pd.DataFrame(rows)


@sctidy_io
@single_threaded
def plot_monocle2_pseudotime_composition_breakpoints(
        prepared, *, color_column='celltype', pseudotime_column='Pseudotime', max_bins=40,
        color_order=None, color_values=None, facet_column=None, point_order=None,
        facet_by_color_column=False, mark_boundary_cells=True, marker_merge_distance=0.03,
        state_column='State', binning=None, auto_merge=True, bin_candidates=None,
        min_cells_candidates=None, sample_column=None):
    """Segment pseudotime compositions and plot them with the trajectory.

    ``binning=None`` runs select_pseudotime_composition_bins (R selector,
    details = FALSE) and applies its recommendation; a supplied ``binning``
    is replayed exactly. Returns R's six-item dict: combined_plot,
    trajectory_plot, composition_plot, composition_table (14 R columns),
    boundary_table (core plus non-empty marker columns) and cell_groups
    (cell_id, composition_bin, composition_group_label, metadata).

    Display boundaries: the combined Stack uses equal panel heights
    (plotnine has no patchwork ``heights = c(1.2, 1)``); ggplot's
    ``check_overlap`` and ``vjust = -0.7`` text placement are draw-time
    options approximated by ``va='bottom'``. Legend labels are R's for
    names up to 18 characters (longer names keep the full name; R
    abbreviates them).

    Parameters
    ----------
    prepared : required
        Dict from ``prepare_monocle_trajectory`` (cells with ``cell_id``, ``x``, ``y`` and
        metadata, plus principal graph).
    color_column : default 'celltype'
        Metadata column of group labels used for segmentation and point colour.
    pseudotime_column : default 'Pseudotime'
        Metadata column of pseudotime.
    max_bins : default 40
        Upper bound of the default seed grid for automatic selection.
    color_order : default None
        Group labels placed first in the level order (passed as ``group_order``).
    color_values : default None
        Manual colours: a sequence matched by position or a dict keyed by group label; ``None``
        uses the global default categorical palette (``'topic_regulatory'`` unless changed with
        ``set_default_palette``).
    facet_column : default None
        Optional metadata column to facet the trajectory plot.
    point_order : default None
        Drawing order of colour groups in the trajectory plot (each observed group exactly once);
        ignored with facets.
    facet_by_color_column : default False
        Bool; with ``color_column='celltype'``, draw one stacked panel per cell type (incompatible
        with ``mark_boundary_cells`` when boundaries exist).
    mark_boundary_cells : default True
        Bool; mark and label the boundary marker cells on both plots.
    marker_merge_distance : default 0.03
        Finite number >= 0; distance on range-normalized coordinates within which marker cells are
        merged into one label.
    state_column : default 'State'
        Metadata column that must exist (R check of ``pData(cds)``).
    binning : default None
        Replayable specification from a selector result; cannot be combined with ``bin_candidates``
        or ``min_cells_candidates``.
    auto_merge : default True
        Bool; merge seed bins by dynamic programming during automatic selection.
    bin_candidates : default None
        Seed bin count grid for automatic selection.
    min_cells_candidates : default None
        Minimum-support grid for automatic selection.
    sample_column : default None
        Optional metadata column of sample labels; validated and passed to the automatic selector
        only (not to the replay), so it does not affect segmentation, plots or any returned table.

    Returns
    -------
    dict with ``combined_plot`` (stacked trajectory and composition plots), ``trajectory_plot``,
    ``composition_plot``, ``composition_table`` (R's 14 columns), ``boundary_table`` (core columns
    plus non-empty ``marker_*``/``draw_group`` columns), ``cell_groups`` (``cell_id``,
    ``composition_bin``, ``composition_group_label``, then metadata).

    Examples
    --------
    >>> from sctidy.trajectory.pseudotime_composition_plotting import plot_monocle2_pseudotime_composition_breakpoints
    >>> fig = plot_monocle2_pseudotime_composition_breakpoints(prepared_plot, color_column='celltype', pseudotime_column='Pseudotime')
    """
    from plotnine import (ggplot, aes, geom_line, geom_point, geom_vline, geom_text, labs, theme_bw, theme,
                          element_text, scale_x_reverse, scale_y_continuous, coord_cartesian)
    cells = prepared['cells']
    metadata = cells.drop(columns=['cell_id', 'x', 'y'])
    if not isinstance(state_column, str) or not state_column or state_column not in metadata:
        raise ValueError(f'state_column not found in pData(cds): {state_column}')
    _column(metadata, facet_column, 'facet_column not found in pData(cds).')
    facet_by_color_column = _flag(facet_by_color_column, 'facet_by_color_column')
    mark_boundary_cells = _flag(mark_boundary_cells, 'mark_boundary_cells')
    if (isinstance(marker_merge_distance, (bool, np.bool_)) or not isinstance(marker_merge_distance, (int, float, np.number))
            or not np.isfinite(marker_merge_distance) or marker_merge_distance < 0):
        raise ValueError('`marker_merge_distance` must be one finite number >= 0.')
    auto_merge = _flag(auto_merge, 'auto_merge')
    _column(metadata, sample_column, f'sample_column not found in pData(cds): {sample_column}')
    if binning is not None and (bin_candidates is not None or min_cells_candidates is not None):
        raise ValueError('`binning` cannot be combined with `bin_candidates` or `min_cells_candidates`.')
    if binning is None:
        selection = select_pseudotime_composition_bins(
            metadata, pseudotime_column=pseudotime_column, groupby=color_column, sample_column=sample_column,
            bin_candidates=bin_candidates, min_cells_candidates=min_cells_candidates, max_bins=max_bins,
            auto_merge=auto_merge, group_order=color_order)
        status = selection['selection']['status']
        if not selection['selection']['recommendation_available']:
            raise ValueError(f'Automatic composition segmentation unavailable ({status}): {_REASONS.get(status, status)}')
        binning = selection['binning']
    analysis = apply_pseudotime_composition_bins(metadata, binning=binning, pseudotime_column=pseudotime_column,
                                                 groupby=color_column, group_order=color_order)
    dropped = analysis['diagnostics']['excluded_cell_count']
    if dropped > 0:
        warnings.warn(f'{dropped} row(s) with non-finite pseudotime or missing cell type have NA group assignments.',
                      UserWarning)
    levels = list(analysis['binning']['group_order'])
    legend = _legend_labels(levels)

    # Joined composition table (R column order and names).
    regions = analysis['bin_table'].copy(deep=True)
    regions['group_label'] = 'region' + regions.bin.astype(str)
    regions['bin_n_cells'] = regions.n_cells
    regions['present_types'] = [';'.join(v) for v in regions.present_groups]
    regions['dominant_types'] = [';'.join(v) for v in regions.dominant_groups]
    composition = analysis['composition_table'].rename(columns={'group': 'cell_type'})
    composition = composition[['bin', 'cell_type', 'n_cells', 'proportion']].merge(
        regions[['bin', 'group_label', 'pseudotime_min', 'pseudotime_max', 'bin_n_cells', 'n_types', 'region_type',
                 'present_types', 'dominant_types', 'dominant_proportion']], on='bin', how='left', sort=False)
    composition['pseudotime_mid'] = (composition.pseudotime_min + composition.pseudotime_max) / 2
    composition = composition[_COMPOSITION_COLUMNS].reset_index(drop=True)

    trajectory = plot_monocle2_trajectory(prepared, color_column, color_values=color_values,
                                          facet_column=facet_column, point_order=point_order,
                                          facet_by_color_column=facet_by_color_column)
    stacked = not hasattr(trajectory, 'layers')
    if not stacked and legend is not None:
        trajectory.scales.get_scales('color').labels = [legend.get(v, v) for v in trajectory.scales.get_scales('color').limits]

    # Composition plot.
    pt = pd.to_numeric(metadata[pseudotime_column]).to_numpy(dtype=float, na_value=np.nan)
    x = cells.x.to_numpy(float)
    ok = np.isfinite(pt) & np.isfinite(x)
    rho = float(spearmanr(x[ok], pt[ok]).statistic) if ok.sum() >= 2 else np.nan
    plot_types = sorted(set(composition.cell_type))           # character colour: sort(unique()), C locale
    comp = composition.copy()
    comp['cell_type'] = pd.Categorical(comp.cell_type, categories=plot_types)
    p = ggplot(comp, aes('pseudotime_mid', 'proportion', color='cell_type', group='cell_type'))
    p += geom_line(size=.8)
    p += geom_point(size=2)
    p += scale_y_continuous(labels=_r_format_percent, expand=(.02, 0, .12, 0))
    p += labs(x='Pseudotime', y='Proportion', color=color_column, title='Composition',
              caption='PT = marker cell pseudotime')
    p += theme_bw()
    p += theme(legend_position='none', axis_text=element_text(size=14, color='black'),
               axis_title=element_text(size=14, color='black'),
               plot_title=element_text(size=14, weight='bold', ha='left'),
               plot_caption=element_text(size=14, ha='left'))
    p += coord_cartesian()
    if np.isfinite(rho) and rho < 0:
        p += scale_x_reverse()
    scale = _discrete_scale(plot_types, color_values)
    if legend is not None:
        scale.labels = [legend.get(v, v) for v in plot_types]
    p += scale
    boundary = analysis['boundary_table'].copy(deep=True)
    if len(boundary):
        p += geom_vline(boundary, aes(xintercept='breakpoint_pseudotime'), inherit_aes=False,
                        linetype='dashed', size=.5, color=R_COLOURS['grey30'])

    markers = None
    merged = None
    if mark_boundary_cells and len(boundary):
        if facet_by_color_column and color_column == 'celltype':
            raise ValueError('`mark_boundary_cells` is not supported with the stacked celltype layout.')
        assigned = analysis['assignments'][['cell_id', 'bin']].copy()
        assigned['Pseudotime'] = metadata.loc[assigned.cell_id, pseudotime_column].to_numpy(float)
        assigned['cell_type'] = metadata.loc[assigned.cell_id, color_column].astype(object).to_numpy()
        rows = []
        for b in boundary.itertuples(index=False):
            cand = assigned.loc[assigned.bin.isin([b.before_bin, b.after_bin])].copy()
            if not len(cand):
                continue
            cand['_distance'] = (cand.Pseudotime - b.breakpoint_pseudotime).abs()
            # order(distance, cell_id, method = "radix"): byte order on IDs.
            chosen = cand.sort_values(['_distance', 'cell_id'], kind='stable',
                                      key=lambda s: s if s.name == '_distance' else s.map(lambda v: v.encode())).iloc[0]
            rows.append(dict(boundary_id=int(b.boundary_id), cell_id=chosen.cell_id, cell_type=chosen.cell_type,
                             bin=int(chosen.bin), Pseudotime=float(chosen.Pseudotime),
                             boundary_role='before' if int(chosen.bin) == int(b.before_bin) else 'after'))
        if rows:
            markers = pd.DataFrame(rows)
            xy = cells.loc[markers.cell_id, ['x', 'y']].to_numpy(float)
            markers['data_dim_1'], markers['data_dim_2'] = xy[:, 0], xy[:, 1]
            markers['marker_label'] = [f'B{i}* (PT={v:.3f})' for i, v in zip(markers.boundary_id, markers.Pseudotime)]
            merged = _cluster_markers(markers, cells[['x', 'y']], float(marker_merge_distance))
            if facet_column is not None and not stacked:
                facets = trajectory.data['_facet']
                merged['_facet'] = pd.Categorical(facets.loc[merged.first_cell].astype(object).to_numpy(),
                                                  categories=facets.cat.categories)
            trajectory += geom_point(merged, aes('data_dim_1', 'data_dim_2'), inherit_aes=False, shape='o',
                                     fill='none', color='#000000', size=2, stroke=.8)
            trajectory += geom_text(merged, aes('data_dim_1', 'data_dim_2', label='label'), inherit_aes=False,
                                    va='bottom', size=2.8 * _PT)
            lookup = composition.set_index(['bin', 'cell_type']).proportion
            markers['proportion'] = [float(lookup.loc[(b, t)]) for b, t in zip(markers.bin, markers.cell_type)]
            comp_markers = pd.DataFrame({
                'Pseudotime': markers.Pseudotime, 'proportion': markers.proportion,
                'boundary_label': [f'B{i} (PT={v:.3f})' for i, v in zip(markers.boundary_id, markers.Pseudotime)]})
            p += geom_point(comp_markers, aes('Pseudotime', 'proportion'), inherit_aes=False, shape='o',
                            fill='none', color='#000000', size=2, stroke=.8)
            p += geom_text(comp_markers, aes('Pseudotime', 'proportion', label='boundary_label'), inherit_aes=False,
                           va='bottom', ha='center', size=3 * _PT, color=R_COLOURS['grey20'])

    table = boundary[_CORE_BOUNDARY].copy()
    if len(table) and markers is not None:
        by_id = markers.set_index('boundary_id')
        ids = table.boundary_id
        table['marker_cell_id'] = ids.map(by_id.cell_id).astype(object)
        table['marker_observed_pseudotime'] = ids.map(by_id.Pseudotime).astype(float)
        table['marker_boundary_role'] = ids.map(by_id.boundary_role).astype(object)
        table['marker_cell_type'] = ids.map(by_id.cell_type).astype(object)
        table['draw_group'] = [int(next(g for g, members in zip(merged.group, merged.boundary_ids) if i in members))
                               for i in ids]
        table = table[[c for c in _CORE_BOUNDARY + _MARKER_BOUNDARY if c in table and table[c].notna().any()]]
    table = table.reset_index(drop=True)

    groups = pd.DataFrame({'cell_id': metadata.index.to_numpy(copy=True)}, index=metadata.index)
    bins = analysis['assignments'].set_index('cell_id').bin.reindex(metadata.index).astype('Int64')
    groups['composition_bin'] = bins
    groups['composition_group_label'] = pd.array([f'region{b}' if pd.notna(b) else pd.NA for b in bins],
                                                 dtype='string')
    groups = pd.concat([groups, metadata.copy(deep=True)], axis=1).reset_index(drop=True)

    combined = stacked_plots([trajectory, p])
    return {'combined_plot': combined, 'trajectory_plot': trajectory, 'composition_plot': p,
            'composition_table': composition, 'boundary_table': table, 'cell_groups': groups}
