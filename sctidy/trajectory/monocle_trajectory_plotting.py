"""Display exported Monocle coordinates and principal graphs, never infer them.

Coordinates: barcode-indexed x/y table. Nodes: node-ID-indexed x/y table.
Edges: source/target node IDs. No arbitrary MST/nearest-neighbor substitute.

The plot functions reproduce the ggplot objects of
r_scripts/run_monocle_trajectory.R (monocle ``plot_cell_trajectory`` for
Monocle2, monocle3 ``plot_cells`` for Monocle3) layer by layer; the R oracle
tests/trajectory/test_monocle_trajectory_r_oracle.py compares the built layer data,
scales, facets and labels. Sizes follow ggplot units: point sizes and line
widths are passed unchanged, text sizes (mm in ggplot) are converted to points.
"""
import warnings
import numpy as np
import pandas as pd
from sctidy._utils.tidy_table import _real_values as _numeric, _table_ids as _ids
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core.plot_data import _plot_data_decorator as plot_data

_PT = 72.27 / 25.4                      # ggplot2 .pt: text size mm -> points
# X11 rgb.txt values used by the R sources (not a linear formula: grey50 = 127).
R_COLOURS = {'grey20': '#333333', 'grey30': '#4D4D4D', 'grey40': '#666666', 'grey50': '#7F7F7F',
             'grey80': '#CCCCCC', 'grey85': '#D9D9D9', 'lightgray': '#D3D3D3', 'lightgrey': '#D3D3D3',
             'black': '#000000', 'white': '#FFFFFF'}
R_GREY50 = R_COLOURS['grey50']
GGPLOT_GRADIENT = ('#132B43', '#56B1F7')   # ggplot2 scale_colour_continuous default


def _colour(value, name):
    from matplotlib.colors import is_color_like, to_hex
    if isinstance(value, str):
        key = value.lower().replace('gray', 'grey') if value.lower() != 'lightgray' else 'lightgray'
        if key in R_COLOURS:
            return R_COLOURS[key]
    if not is_color_like(value):
        raise ValueError(f'invalid colour for {name}: {value!r}')
    return to_hex(value, keep_alpha=False).upper()


def _trajectory_parts(result):
    """(coordinates, metadata, nodes, edges, root_nodes) from a Monocle trajectory result."""
    from collections.abc import Mapping
    if isinstance(result, Mapping) and {'cells', 'nodes', 'edges', 'ddrtree'} <= set(result):
        frame = result['cells']        # run_monocle2_trajectory / fit_monocle2_trajectory
        if not isinstance(frame, pd.DataFrame) or not {'x', 'y'} <= set(frame):
            raise ValueError("the Monocle 2 result needs 'cells' with x/y (dimensions >= 2)")
        metadata = frame.drop(columns=[c for c in ('x', 'y', 'cell_id') if c in frame])
        return frame[['x', 'y']], metadata, result['nodes'], result['edges'], None
    adata = getattr(result, 'adata', result)  # sctidy_object -> AnnData
    uns = getattr(adata, 'uns', None)
    if uns is not None and hasattr(adata, 'obs') and 'monocle3_graph' in uns:
        graph = uns['monocle3_graph']     # run_monocle3_trajectory / learn_monocle3_graph
        embedding = graph['embedding']
        if embedding.shape[1] < 2:
            raise ValueError('the Monocle 3 graph embedding needs two dimensions')
        coordinates = pd.DataFrame(embedding.iloc[:, :2].to_numpy(), index=embedding.index,
                                   columns=['x', 'y'])
        metadata = adata.obs.loc[embedding.index].copy(deep=True)
        if 'Pseudotime' not in metadata:
            # monocle3 pseudotime(cds); R reports unreachable cells as NA (here Inf).
            if 'monocle3_pseudotime' in metadata:
                values = metadata['monocle3_pseudotime']
            elif 'monocle3_ordering' in uns:
                values = uns['monocle3_ordering']['pseudotime']['Pseudotime'].reindex(metadata.index)
            else:
                values = None
            if values is not None:
                values = pd.to_numeric(values).astype(float)
                metadata['Pseudotime'] = values.where(np.isfinite(values))
        nodes = pd.DataFrame(graph['nodes'].iloc[:, :2].to_numpy(), index=graph['nodes'].index,
                             columns=['x', 'y'])
        ordering = uns.get('monocle3_ordering')
        roots = None if ordering is None else list(ordering['root_pr_nodes'])
        return coordinates, metadata, nodes, graph['edges'], roots
    raise ValueError('coordinates must be a DataFrame, a run_monocle2_trajectory/fit_monocle2_trajectory '
                     "result, or an AnnData/sctidy_object with uns['monocle3_graph']")


def _as_prepared(prepared):
    """Accept a prepare_monocle_trajectory result or a trajectory result it can be built from."""
    from collections.abc import Mapping
    if isinstance(prepared, Mapping) and 'segments' in prepared:
        return prepared
    return prepare_monocle_trajectory(prepared)


@plot_data
@sctidy_io
@single_threaded
def prepare_monocle_trajectory(coordinates, metadata=None, *, nodes=None, edges=None, root_nodes=None):
    """Align coordinates, metadata and an optional principal graph.

    ``root_nodes`` (Monocle3 ``root_pr_nodes``) are node IDs; plot_cells labels
    them and excludes them from branch/leaf labels.

    ``coordinates`` may instead be a trajectory result, with ``metadata``, ``nodes``, ``edges``
    and ``root_nodes`` left ``None``: a ``run_monocle2_trajectory``/``fit_monocle2_trajectory`` dict
    (DDRTree cell coordinates, principal points and MST edges), or an AnnData/``sctidy_object``
    from ``run_monocle3_trajectory`` (first two graph-embedding dimensions, ``obs``, principal
    graph and ordering roots; ``obs['monocle3_pseudotime']`` is copied to ``pseudotime`` with
    Inf shown as missing, as monocle3 reports unreachable cells as NA).

    Parameters
    ----------
    coordinates : required
        Barcode-indexed DataFrame with finite ``x``/``y`` columns, or a Monocle 2/3 trajectory
        result (see above).
    metadata : default None
        Barcode-indexed cell metadata DataFrame with unique columns; required with a coordinate
        DataFrame, must be ``None`` with a trajectory result.
    nodes : default None
        Node-ID-indexed DataFrame with finite ``x``/``y`` (principal points); supply together with
        ``edges``.
    edges : default None
        DataFrame with ``source``/``target`` node IDs; supply together with ``nodes``.
    root_nodes : default None
        Sequence of node IDs (Monocle 3 ``root_pr_nodes``); requires ``nodes``/``edges``. Labelled
        by ``plot_cells`` and excluded from branch/leaf labels.

    Returns
    -------
    dict with ``cells`` (metadata plus ``cell_id``, ``x``, ``y``), ``nodes`` (copy or ``None``),
    ``segments`` (edges with ``x``, ``y``, ``xend``, ``yend``) and ``root_nodes`` (list). For a
    user call it is a ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see ``sctidy.core.plot_data``)
    with its plot functions as methods.

    Examples
    --------
    >>> from sctidy.trajectory.monocle_trajectory_plotting import prepare_monocle_trajectory
    >>> prepared_plot = prepare_monocle_trajectory(coordinates_df, metadata, nodes=nodes_df, edges=edges_df)
    """
    if not isinstance(coordinates, pd.DataFrame):
        if any(value is not None for value in (metadata, nodes, edges, root_nodes)):
            raise ValueError('with a trajectory result, metadata/nodes/edges/root_nodes are taken '
                             'from the result and must be None')
        coordinates, metadata, nodes, edges, root_nodes = _trajectory_parts(coordinates)
    elif metadata is None:
        raise ValueError('metadata is required with a coordinates DataFrame')

    def xy(table, name):
        if not isinstance(table, pd.DataFrame) or not table.columns.is_unique or not {'x', 'y'} <= set(table):
            raise ValueError(name + ' must have unique columns including x/y')
        _ids(table.index, name + ' index')
        for col in ('x', 'y'):
            if not np.isfinite(_numeric(table[col], col)).all():
                raise ValueError(name + ' coordinates must be finite')
    xy(coordinates, 'coordinates')
    if not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique:
        raise ValueError('invalid metadata')
    _ids(metadata.index, 'metadata index')
    if set(coordinates.index) != set(metadata.index):
        raise ValueError('coordinate and metadata barcodes must match exactly')
    if {'x', 'y', 'cell_id'} & set(metadata):
        raise ValueError('metadata conflicts with x/y/cell_id')
    cells = metadata.copy(deep=True)
    cells.insert(0, 'cell_id', cells.index)
    cells['x'] = coordinates.loc[cells.index, 'x'].to_numpy(copy=True)
    cells['y'] = coordinates.loc[cells.index, 'y'].to_numpy(copy=True)
    if (nodes is None) != (edges is None):
        raise ValueError('supply both nodes and edges, or neither')
    segments = pd.DataFrame(columns=['source', 'target', 'x', 'y', 'xend', 'yend'])
    roots = []
    if nodes is not None:
        xy(nodes, 'nodes')
        if not isinstance(edges, pd.DataFrame) or not {'source', 'target'} <= set(edges):
            raise ValueError('edges require source/target')
        if edges[['source', 'target']].isna().any().any() or not edges[['source', 'target']].isin(nodes.index).all().all():
            raise ValueError('unknown graph endpoint')
        segments = edges.copy(deep=True)
        for key, side in [('x', 'source'), ('y', 'source'), ('xend', 'target'), ('yend', 'target')]:
            segments[key] = segments[side].map(nodes['x' if key.startswith('x') else 'y'])
        if root_nodes is not None:
            if isinstance(root_nodes, str) or not pd.Index(list(root_nodes)).isin(nodes.index).all():
                raise ValueError('root_nodes must be a sequence of node IDs')
            roots = list(dict.fromkeys(root_nodes))   # monocle3 root_nodes(): names keep root_pr_nodes order
    elif root_nodes is not None:
        raise ValueError('root_nodes require nodes and edges')
    return {'cells': cells, 'nodes': None if nodes is None else nodes.copy(deep=True),
            'segments': segments, 'root_nodes': roots}


def _degree(prepared):
    e = prepared['segments']
    return prepared['nodes'].index.map(pd.concat([e.source, e.target]).value_counts()).fillna(0).astype(int)


def _node_layer(prepared, node_ids, label_column):
    nodes = prepared['nodes'].loc[list(node_ids), ['x', 'y']].copy()
    nodes['node_id'] = nodes.index
    nodes[label_column] = np.arange(1, len(nodes) + 1)
    return nodes.reset_index(drop=True)


def _is_numeric(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _r_text(v):
    """as.character() of one value: integral doubles drop '.0', others use 15 significant digits."""
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    if isinstance(v, (bool, np.bool_)):
        return 'True' if v else 'False'
    if isinstance(v, (float, np.floating)):
        return str(int(v)) if float(v).is_integer() and abs(v) < 1e15 else f'{float(v):.15g}'
    return str(v)


def _r_character(series):
    """as.character(): text values (None for NA); a categorical maps through its level texts."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        levels = np.array([_r_text(v) for v in series.cat.categories] + [None], dtype=object)
        return pd.Series(levels[series.cat.codes.to_numpy()], index=series.index, dtype=object)
    return pd.Series([_r_text(v) for v in series], index=series.index, dtype=object)


def _factor(series, levels):
    """factor(as.character(x), levels): unlisted values become NA."""
    if isinstance(levels, str) or len(set(levels)) != len(list(levels)):
        raise ValueError('level orders must be sequences of unique values')
    levels = [_r_text(v) for v in levels]
    return pd.Categorical(_r_character(series), categories=levels)


def _default_levels(series):
    """ggplot discrete training: factor levels, else sorted unique values
    (numbers numerically, strings in C-locale order)."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        return [_r_text(v) for v in series.cat.categories]
    if _is_numeric(series):
        values = np.unique(series.to_numpy(dtype=float, na_value=np.nan))
        return list(_r_character(pd.Series(values[~np.isnan(values)])))
    return sorted({v for v in _r_character(series) if v is not None})


def _as_discrete(series):
    return pd.Categorical(_r_character(series), categories=_default_levels(series))


def _observed(categorical):
    """Trained discrete limits (drop = TRUE): levels that occur, in level order."""
    categorical = pd.Series(categorical)
    present = set(categorical.dropna().astype(object))
    return [v for v in categorical.cat.categories if v in present]


def _discrete_scale(limits, color_values, *, name=None, all_levels=None):
    """topic_regulatory / scale_colour_manual over the trained (drop = TRUE) limits.

    Unnamed values match limits by position; dict values match by key and
    levels without a key become na.value (ggplot2 >= 3.5 named-values limits).
    ``all_levels`` keeps one mapping for every level (stacked panels).
    """
    from plotnine import scale_color_manual
    levels = list(all_levels if all_levels is not None else limits)
    if color_values is None:
        from sctidy.plotting.palettes import sctidy_palette
        palette = dict(zip(levels, sctidy_palette(len(levels), 'topic_regulatory'))) if levels else {}
        shown = limits
    elif isinstance(color_values, dict):
        palette = {str(k): _colour(v, 'color_values') for k, v in color_values.items()}
        shown = [v for v in limits if v in palette]
    else:
        if isinstance(color_values, str):
            raise ValueError('color_values must be a sequence or mapping of colours')
        values = [_colour(v, 'color_values') for v in color_values]
        if len(values) < len(levels):
            raise ValueError(f'Insufficient values in manual scale. {len(levels)} needed but only '
                             f'{len(values)} provided.')
        palette = dict(zip(levels, values))
        shown = limits
    palette = {k: v for k, v in palette.items() if k in shown} or {'__none__': R_GREY50}
    kwargs = {} if name is None else {'name': name}
    return scale_color_manual(values=palette, limits=list(shown), breaks=list(shown),
                              na_value=R_GREY50, na_translate=True, **kwargs)


def _monocle2_base(prepared, frame, color_column, color_values, numeric, *, cell_layer=True):
    from plotnine import ggplot, aes, geom_point, geom_segment, geom_text
    if prepared['nodes'] is None:
        raise ValueError('Monocle2 trajectory plots require the principal nodes and edges')
    p = ggplot(frame, aes('x', 'y'))
    p += geom_segment(prepared['segments'], aes('x', 'y', xend='xend', yend='yend'),
                      inherit_aes=False, color='#000000', size=.75, linetype='solid')
    if cell_layer:
        p += geom_point(aes(color='_color'), size=1.5, na_rm=True)
    branches = prepared['nodes'].index[_degree(prepared).to_numpy() > 2]
    points = _node_layer(prepared, branches, 'branch_point_idx')
    p += geom_point(points, aes('x', 'y'), inherit_aes=False, size=5, color='#000000')
    p += geom_text(points, aes('x', 'y', label='branch_point_idx'), inherit_aes=False,
                   size=4 * _PT, color='#FFFFFF')
    return p


@single_threaded
def plot_monocle2_trajectory(prepared, color_column, *, color_order=None, color_values=None,
                             facet_column=None, facet_order=None, point_order=None,
                             facet_by_color_column=True):
    """R plot_monocle2_trajectory on prepared DDRTree coordinates.

    ``prepared`` comes from prepare_monocle_trajectory with the reduced cell
    coordinates (reducedDimS), principal nodes (reducedDimK) and MST edges.
    Numeric colours use ggplot's default gradient; others are discrete. ``State`` is
    discrete even when stored as integers (Monocle 2 keeps it as a factor).
    color_celltype with facet_by_color_column returns a vertical Stack with one
    highlighted panel per cell type; otherwise one ggplot. Unlike R, the
    stacked panels keep one colour per cell type across panels (R trains each
    panel's colour scale on its single level, so every panel shows the first
    colour). point_order is ignored with facets, as in R.

    Parameters
    ----------
    prepared : required
        Result of ``prepare_monocle_trajectory`` with nodes and edges, or a
        ``run_monocle2_trajectory`` / ``fit_monocle2_trajectory`` result (prepared internally).
    color_column : required
        Cell column used for colour.
    color_order : default None
        Level order; makes the column discrete (unlisted values become NA).
    color_values : default None
        Colours as a sequence (by level position, at least one per level) or a dict keyed by level;
        R grey names are accepted. Not allowed for numeric colour.
    facet_column : default None
        Cell column for row facets (ignored, with a warning, in stacked celltype mode).
    facet_order : default None
        Facet level order; in stacked celltype mode, the panel order.
    point_order : default None
        Drawing order of colour groups; must list each observed group exactly once. Ignored with
        facets.
    facet_by_color_column : default True
        With ``color_column='celltype'``, draw one stacked panel per cell type.

    Returns
    -------
    plotnine ggplot, or a vertically stacked plot composition in stacked celltype mode.

    Examples
    --------
    >>> from sctidy.trajectory.monocle_trajectory_plotting import plot_monocle2_trajectory
    >>> fig = plot_monocle2_trajectory(prepared_plot, 'State')
    """
    from plotnine import aes, geom_point, coord_cartesian, labs, theme, element_blank, element_text
    from sctidy.plotting._plotnine_compat import theme_sctidy
    from sctidy.plotting._plotnine_compat import free_facet_grid, stacked_plots
    prepared = _as_prepared(prepared)
    if color_column not in prepared['cells']:
        raise ValueError(f'color_column not found in pData(cds): {color_column}')
    if facet_column is not None and facet_column not in prepared['cells']:
        raise ValueError(f'facet_column not found in pData(cds): {facet_column}')
    frame = prepared['cells'].copy(deep=True)
    # color_order makes any column a factor, as R factor(as.character(x), levels).
    factor_levels = color_order is not None or isinstance(frame[color_column].dtype, pd.CategoricalDtype)
    # Monocle 2 orderCells stores State as a factor: integer State codes are discrete colours.
    numeric = _is_numeric(frame[color_column]) and color_order is None and color_column != 'State'
    if numeric:
        # monocle3 pseudotime(): unreachable cells are Inf (shown in na.value).
        if not _is_numeric(frame[color_column]):
            raise ValueError('pseudotime must be numeric')
        values = pd.to_numeric(frame[color_column]).to_numpy(dtype=float, na_value=np.nan)
        frame['_color'] = np.where(np.isfinite(values), values, np.nan)
        if color_values is not None:
            raise ValueError('discrete color_values cannot be used for numeric color')
    else:
        frame['_color'] = (_factor(frame[color_column], color_order) if color_order is not None
                           else _as_discrete(frame[color_column]))
    if facet_column is not None:
        frame['_facet'] = (_factor(frame[facet_column], facet_order) if facet_order is not None
                           else _as_discrete(frame[facet_column]))
    stacked = bool(facet_by_color_column) and color_column == 'celltype'
    labels = labs(x='Component 1', y='Component 2', color=color_column)
    if stacked:
        if facet_column is not None:
            warnings.warn("`facet_column` is ignored when `color_column = 'celltype'`; "
                          "cell types are displayed as vertically stacked panels.", UserWarning)
        if numeric:
            frame['_color'] = _factor(frame[color_column], _default_levels(frame[color_column]))
        text = frame['_color'].astype(object)
        valid = (np.isfinite(frame.x.to_numpy(float)) & np.isfinite(frame.y.to_numpy(float)) &
                 text.notna().to_numpy() & (text.astype(str) != '').to_numpy())
        if not valid.any():
            raise ValueError('No finite trajectory coordinates are available for celltype panels.')
        data = frame.loc[valid].copy()
        observed = list(pd.unique(data['_color'].astype(object)))
        if facet_order is not None:
            levels = [str(v) for v in facet_order if str(v) in observed]
        elif factor_levels:
            levels = [v for v in data['_color'].cat.categories if v in observed]
        else:
            levels = observed                     # R unique(): order of appearance
        if not levels:
            raise ValueError('No valid celltype levels are available for vertically stacked panels.')
        xlim = (float(data.x.min()), float(data.x.max()))
        ylim = (float(data.y.min()), float(data.y.max()))
        panel_theme = theme(axis_title=element_blank(), plot_title=element_text(size=13, weight='bold', ha='left'),
                            legend_position='none')
        panels = []
        for level in levels:
            focal = data.loc[data['_color'].astype(object) == level].copy()
            focal['_color'] = pd.Categorical([level] * len(focal), categories=levels)
            p = _monocle2_base(prepared, data, color_column, color_values, False, cell_layer=False)
            p += geom_point(data, aes('x', 'y'), inherit_aes=False, color=R_COLOURS['grey85'], size=1.5,
                            show_legend=False)
            p += geom_point(focal, aes('x', 'y', color='_color'), inherit_aes=False, size=1.5)
            p += _discrete_scale([level], color_values, all_levels=levels)
            p += coord_cartesian(xlim=xlim, ylim=ylim, expand=False)
            p += labels
            p += labs(title=level)
            p += theme_sctidy(base_size=13)
            p += panel_theme
            panels.append(p)
        return stacked_plots(panels)
    if point_order is not None and facet_column is None:
        groups = frame['_color'].astype(object)
        observed = list(pd.unique(groups.dropna()))
        order = list(point_order) if not isinstance(point_order, str) else [point_order]
        order_text = [None if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v) for v in order]
        missing = [v for v in observed if v not in order_text]
        unknown = [v for v in order_text if v not in observed]
        if missing or unknown or None in order_text or len(set(order_text)) != len(order_text):
            raise ValueError('`point_order` must contain each observed color group exactly once. '
                             f'Missing: {", ".join(map(str, missing))}; unobserved: {", ".join(map(str, unknown))}; '
                             'NA or duplicate levels are not allowed.')
        rank = groups.map({v: i for i, v in enumerate(order_text)})
        frame = frame.iloc[np.lexsort((rank.fillna(0).to_numpy(), groups.isna().to_numpy()))]
    p = _monocle2_base(prepared, frame, color_column, color_values, numeric)
    if numeric:
        from sctidy.plotting._rplot_scales import scale_color_r_gradientn
        p += scale_color_r_gradientn(list(GGPLOT_GRADIENT), na_value=R_GREY50)
    else:
        p += _discrete_scale(_observed(frame['_color']), color_values)
    if facet_column is not None:
        p += free_facet_grid(rows='_facet')
    return p + labels + theme_sctidy(base_size=13) + theme(axis_title=element_blank(), legend_position='top')


def _medians(frame, keys):
    return frame.groupby(keys, observed=True, sort=True)[['x', 'y']].median()


@single_threaded
def plot_monocle3_trajectory(prepared, color_column='celltype', *, facet_column=None, facet_n_columns=2,
                             color_order=None, color_values=None, reduction_method='UMAP',
                             point_size=.8, show_trajectory_graph=None, trajectory_graph_color='grey40',
                             trajectory_graph_segment_size=.8, label_cell_groups=False,
                             label_leaves=False, label_branch_points=False, label_principal_points=False,
                             graph_label_size=2, cluster_column=None):
    """R plot_monocle3_trajectory (monocle3 plot_cells) on prepared coordinates.

    ``color_column='Pseudotime'`` is continuous (viridis option C); any other
    column is converted to character and coloured with ``topic_regulatory`` by default, levels
    ``color_order`` or sorted values. Root nodes in ``prepared`` are always
    labelled (plot_cells label_roots = TRUE) unless label_principal_points.
    ``cluster_column`` supplies monocle3 clusters for label_cell_groups
    (most frequent colour per cluster); without it labels sit at colour-group
    medians, as plot_cells does when clusters are absent. Labels are plain
    text at the ggrepel anchor positions (repulsion is a draw-time layout).

    Parameters
    ----------
    prepared : required
        Result of ``prepare_monocle_trajectory``, or a ``run_monocle3_trajectory`` result (prepared
        internally).
    color_column : default 'celltype'
        Cell column used for colour (``'Pseudotime'`` is continuous).
    facet_column : default None
        Cell column for wrapped facets (warns and is ignored if missing).
    facet_n_columns : default 2
        Number of facet columns (positive integer).
    color_order : default None
        Discrete level order (default: sorted values).
    color_values : default None
        Colours as a sequence (matched to ``color_order`` positionally) or a dict keyed by level.
    reduction_method : default 'UMAP'
        Name used for axis labels (``<lowercase name>_1``, ``_2``).
    point_size : default 0.8
        Cell point size (positive).
    show_trajectory_graph : default None
        Draw the principal graph; ``None`` draws it only without facets (and only if nodes exist);
        ``True`` requires saved nodes/edges.
    trajectory_graph_color : default 'grey40'
        Graph segment colour.
    trajectory_graph_segment_size : default 0.8
        Graph line width (positive).
    label_cell_groups : default False
        Label colour groups (per cluster if ``cluster_column`` is given, else at group medians).
    label_leaves : default False
        Label leaf nodes.
    label_branch_points : default False
        Label branch nodes.
    label_principal_points : default False
        Label branch, leaf and root nodes by node ID instead of the separate labels.
    graph_label_size : default 2
        Graph label size in ggplot mm units (positive).
    cluster_column : default None
        Cell column of Monocle 3 clusters used by ``label_cell_groups``.

    Returns
    -------
    plotnine ggplot.

    Examples
    --------
    >>> from sctidy.trajectory.monocle_trajectory_plotting import plot_monocle3_trajectory
    >>> fig = plot_monocle3_trajectory(prepared_plot, 'celltype', label_branch_points=True)
    """
    from plotnine import ggplot, aes, geom_point, geom_segment, geom_text, labs, theme, scale_color_manual
    from sctidy.plotting._plotnine_compat import free_facet_wrap, theme_sctidy
    from sctidy._utils.checks import _real
    prepared = _as_prepared(prepared)
    _real(point_size, 'point_size', positive=True)
    _real(trajectory_graph_segment_size, 'trajectory_graph_segment_size', positive=True)
    _real(graph_label_size, 'graph_label_size', positive=True)
    if not isinstance(label_cell_groups, (bool, np.bool_)):
        raise ValueError('label_cell_groups must be bool')
    if isinstance(facet_n_columns, (bool, np.bool_)) or not isinstance(facet_n_columns, (int, np.integer)) or facet_n_columns < 1:
        raise ValueError('facet_n_columns must be a positive integer')
    frame = prepared['cells'].copy(deep=True)
    if color_column == 'Pseudotime' and color_column not in frame:
        # The R wrapper's intended message; monocle3::pseudotime() itself
        # errors first in R ("No pseudotime calculated ..."), see the oracle.
        raise ValueError('Pseudotime was not found. Run order_cells() first.')
    if color_column not in frame:
        raise ValueError(f'color_column not found in colData(cds): {color_column}')
    graph_colour = _colour(trajectory_graph_color, 'trajectory_graph_color')
    explicit_graph = show_trajectory_graph is True
    show = facet_column is None if show_trajectory_graph is None else bool(show_trajectory_graph)
    if show and prepared['nodes'] is None:
        if explicit_graph:
            raise ValueError('requested graph requires explicit saved nodes and edges')
        show = False                                         # plot_cells: "No trajectory to plot"
    pseudotime = color_column == 'Pseudotime'
    if pseudotime:
        # monocle3 pseudotime(): unreachable cells are Inf (shown in na.value).
        if not _is_numeric(frame[color_column]):
            raise ValueError('pseudotime must be numeric')
        values = pd.to_numeric(frame[color_column]).to_numpy(dtype=float, na_value=np.nan)
        frame['_color'] = np.where(np.isfinite(values), values, np.nan)   # Inf: censored to na.value
        label_cell_groups = False                                          # R wrapper passes FALSE
    else:
        text = _r_character(frame[color_column])
        order = [str(v) for v in color_order] if color_order is not None else sorted({v for v in text if v is not None})
        frame['_color'] = _factor(text, order)
    size = float(point_size)
    p = ggplot(frame, aes('x', 'y'))
    p += geom_point(color='#000000', size=1.5 * size, stroke=size / 2, na_rm=True)
    p += geom_point(aes(color='_color'), size=size, stroke=size / 2, na_rm=True)
    if not pseudotime:
        from sctidy.plotting.palettes import sctidy_palette
        levels = list(frame['_color'].cat.categories)
        if color_values is None:
            palette = dict(zip(levels, sctidy_palette(len(levels), 'topic_regulatory')))
        elif isinstance(color_values, dict):
            palette = dict(color_values)
        else:
            if len(color_values) < len(levels):
                raise ValueError('color_values must contain at least one color per level')
            palette = dict(zip(levels, color_values))
        p += scale_color_manual(values=palette, limits=levels)
    if show:
        p += geom_segment(prepared['segments'], aes('x', 'y', xend='xend', yend='yend'), inherit_aes=False,
                          color=graph_colour, size=float(trajectory_graph_segment_size), linetype='solid')
        degree = _degree(prepared).to_numpy()
        names = prepared['nodes'].index
        root_order = list(prepared.get('root_nodes') or [])    # root_nodes(): root_pr_nodes order
        roots = set(root_order)
        branch = [n for n, d in zip(names, degree) if d > 2 and n not in roots]
        leaves = [n for n, d in zip(names, degree) if d == 1 and n not in roots]
        stroke = float(trajectory_graph_segment_size)
        marker = dict(inherit_aes=False, shape='o', stroke=stroke, size=graph_label_size * 1.5)
        text_size = graph_label_size * _PT
        layers = []
        if label_principal_points:
            pps = _node_layer(prepared, branch + leaves + root_order, 'idx')
            p += geom_point(pps, aes('x', 'y'), color='#FFFFFF', fill='#000000', **marker)
            p += geom_text(pps, aes('x', 'y', label='node_id'), inherit_aes=False,
                           size=graph_label_size * 1.5 * _PT, color='#000000')
        else:
            if label_branch_points:
                layers.append((branch, 'branch_point_idx', '#FFFFFF', '#000000', '#FFFFFF'))
            if label_leaves:
                layers.append((leaves, 'leaf_idx', '#000000', R_COLOURS['lightgray'], '#000000'))
            layers.append((root_order, 'root_idx', '#000000', '#FFFFFF', '#000000'))
        for ids, column, edge, fill, label in layers:
            data = _node_layer(prepared, ids, column)
            p += geom_point(data, aes('x', 'y'), color=edge, fill=fill, **marker)
            p += geom_text(data, aes('x', 'y', label=column), inherit_aes=False, size=text_size, color=label)
    if label_cell_groups:
        valid = frame.loc[frame['_color'].notna()].copy()
        valid['_label'] = valid['_color'].astype(object)
        if cluster_column is not None:
            if cluster_column not in valid:
                raise ValueError(f'cluster_column not found in metadata: {cluster_column}')
            valid['_group'] = _r_character(valid[cluster_column])
            sizes = valid.groupby('_group').size()
            pairs = valid.groupby(['_group', '_color'], observed=True, sort=True).size().rename('n').reset_index()
            pairs['per'] = pairs.n / pairs._group.map(sizes)
            pairs = pairs.loc[pairs.per == pairs.groupby('_group').per.transform('max')]   # top_n keeps ties
            med = _medians(valid, ['_group', '_color']).reset_index()
            text_df = pairs.merge(med, on=['_group', '_color'], how='left')
        else:
            text_df = _medians(valid, ['_color']).reset_index()
        text_df['_label'] = text_df['_color'].astype(object)
        p += geom_text(text_df, aes('x', 'y', label='_label'), inherit_aes=False, size=2 * _PT)
    if pseudotime:
        from sctidy.plotting._rplot_scales import R_PLASMA_256, scale_color_r_gradientn
        p += scale_color_r_gradientn(list(R_PLASMA_256), na_value=R_GREY50)
    else:
        limits = _observed(frame['_color'])
        if color_values is not None and not isinstance(color_values, dict) and len(color_values) >= len(order):
            # R names color_values by color_order positionally, then matches by name.
            color_values = dict(zip(order, color_values))
        p += _discrete_scale(limits, color_values, all_levels=None if isinstance(color_values, dict) else limits)
    if facet_column is not None:
        if facet_column not in frame:
            warnings.warn(f'facet_column not found in colData(cds): {facet_column}', UserWarning)
        else:
            frame['_facet'] = _as_discrete(frame[facet_column])
            p.data = frame
            p += free_facet_wrap('~_facet', ncol=int(facet_n_columns))
    # Lowercase '<reduction>_<n>' axis labels (R draws '<reduction_method> n').
    axis = reduction_method.lower()
    return p + labs(x=f'{axis}_1', y=f'{axis}_2', color=color_column) + theme_sctidy(base_size=12) + theme(
        legend_position='top')


@single_threaded
def plot_monocle_trajectory(prepared, *, method='monocle2', color_column='celltype', **kwargs):
    """R plot_monocle_trajectory: ``method`` is R's ``engine`` (a prepared
    table carries no CellDataSet class, so there is no "auto"); other
    arguments go to the selected plot function. R's monocle3-only
    ``facet_n_columns``/``reduction_method`` are not accepted for Monocle2.

    Parameters
    ----------
    prepared : required
        Result of ``prepare_monocle_trajectory``, or a Monocle 2/3 trajectory result matching
        ``method``.
    method : default 'monocle2'
        ``'monocle2'`` (``plot_monocle2_trajectory``) or ``'monocle3'``
        (``plot_monocle3_trajectory``).
    color_column : default 'celltype'
        Cell column used for colour.
    **kwargs
        Passed to the selected plot function (Monocle 3-only arguments are not accepted for Monocle
        2).

    Returns
    -------
    the selected function's plot.

    Examples
    --------
    >>> from sctidy.trajectory.monocle_trajectory_plotting import plot_monocle_trajectory
    >>> fig = plot_monocle_trajectory(prepared_plot, method='monocle2', color_column='State')
    """
    if method == 'monocle2':
        return plot_monocle2_trajectory(prepared, color_column, **kwargs)
    if method == 'monocle3':
        return plot_monocle3_trajectory(prepared, color_column, **kwargs)
    raise ValueError("method must be 'monocle2' or 'monocle3'")
