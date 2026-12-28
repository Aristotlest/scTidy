"""Clustering-resolution overlay on an existing single-library embedding.

Plot-data parity target: ``r_scripts/plot_clustree_overlay.R`` which
calls ``clustree::clustree_overlay`` (clustree 0.5.1) and then restyles the
result. The computed node/edge tables, layer order, aesthetics, scales and
labels follow that R code; see ``docs/CLUSTREE_OVERLAY.md`` for the verified
scope and the documented differences.

``prepare_clustree`` / ``plot_clustree`` port ``clustree::clustree`` (the
tree, clustree 0.5.1 with ggraph 2.2.2 / igraph 2.3.4): node and edge tables,
core edges and the igraph Reingold-Tilford layout equal R's.
"""

import functools

import numpy as np
import pandas as pd

from sctidy.core._adata_utils import _native_adata as _native
from sctidy.plotting.visualization import _coordinates
from sctidy._utils.checks import _real
from sctidy._utils.tidy_table import _rows_by_code
from sctidy.clustering.cluster_plots import _overlaps
from sctidy.plotting.palettes import resolve_categorical_palette
from sctidy.core._api_utils import parse_resolution
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core.plot_data import _plot_data_decorator as plot_data

__all__ = ['prepare_clustree_overlay', 'plot_clustree_overlay', 'prepare_clustree', 'plot_clustree']

_PT = 72.27 / 25.4          # ggplot2 .pt: text size in mm -> points
_GREY75 = '#BFBFBF'
_GREY70 = '#B3B3B3'


def _r_num(x):
    """R ``as.character()`` / ``paste0()`` of one finite double (15 significant digits).

    R keeps the fewest significant digits (<= 15) that reproduce the value at
    15-digit precision and uses fixed notation unless scientific is narrower.
    """
    x = float(x)
    if x == 0:
        return '0'
    ref = float(f'{x:.14e}')
    for sig in range(1, 16):
        sci = f'{x:.{sig - 1}e}'
        if float(sci) == ref:
            break
    mantissa, exponent = sci.split('e')
    e = int(exponent)
    sci = f'{mantissa}e{"-" if e < 0 else "+"}{abs(e):02d}'
    right = max(0, sig - e - 1)
    fixed = f'{x:.{right}f}'
    return fixed if len(fixed) <= len(sci) else sci


def _cluster_matrix(obs, columns):
    """Mirror ``as.matrix(<data.frame of cluster columns>)`` in clustree.

    Yield sorted cluster codes and one R display label per observed cluster.
    All-numeric columns give a numeric matrix (numeric
    sort); otherwise a character matrix (code-point sort, R under LC_ALL=C)
    where integer columns are ``format()``-padded to a common width.
    Unsupported column types raise instead of being approximated.
    """
    kinds = []
    for column in columns:
        values = obs[column]
        if isinstance(values.dtype, pd.CategoricalDtype):
            cats = values.cat.categories
            if not all(isinstance(v, str) for v in cats) and not pd.api.types.is_integer_dtype(cats.dtype):
                raise ValueError(f'{column}: categorical clusters need string or integer categories')
            kinds.append('factor')
        elif pd.api.types.is_bool_dtype(values.dtype):
            raise ValueError(f'{column}: logical cluster columns are unsupported')
        elif pd.api.types.is_integer_dtype(values.dtype):
            kinds.append('integer')
        elif pd.api.types.is_float_dtype(values.dtype):
            kinds.append('double')
        elif values.dtype == object or pd.api.types.is_string_dtype(values.dtype):
            if not all(isinstance(v, str) for v in values):
                raise ValueError(f'{column}: object cluster columns must contain only strings')
            kinds.append('character')
        else:
            raise ValueError(f'{column}: unsupported cluster column dtype {values.dtype}')
    numeric = all(k in ('integer', 'double') for k in kinds)
    integers = all(k == 'integer' for k in kinds)
    for column, kind in zip(columns, kinds):
        values = obs[column]
        if numeric:
            v = values.to_numpy(dtype=float)
            if not np.isfinite(v).all():
                raise ValueError(f'{column}: numeric clusters must be finite')
            codes, levels = pd.factorize(values if integers else v, sort=True)
            labels = [str(int(x)) if integers else _r_num(x) for x in levels]
        else:
            if kind == 'integer':
                text = values.astype(str)
                keys = text.str.rjust(int(text.str.len().max())).to_numpy()
            elif kind == 'double':
                raise ValueError(f'{column}: double clusters mixed with non-numeric columns are '
                                 'unsupported (R format() rounding)')
            else:
                keys = values.astype(object).to_numpy()
                if kind == 'factor' and pd.api.types.is_integer_dtype(values.cat.categories.dtype):
                    keys = values.astype(str).to_numpy()
            codes, labels = pd.factorize(keys, sort=True)
        yield codes, labels


def _wanted_resolutions(value):
    """None, or the requested resolutions as a list of unique finite nonnegative floats."""
    if value is None:
        return None
    values = [value] if np.ndim(value) == 0 and not isinstance(value, (str, bytes)) else value
    if isinstance(values, (str, bytes, dict)) or not hasattr(values, '__iter__'):
        raise TypeError('resolutions must be None, a number or a sequence of numbers')
    values = list(values)
    if not values:
        raise ValueError('resolutions must name at least one resolution')
    out = []
    for v in values:
        if (isinstance(v, (bool, np.bool_, str, bytes))
                or not isinstance(v, (int, float, np.integer, np.floating))):
            raise TypeError('resolutions must contain numbers')
        v = float(v)
        if not np.isfinite(v) or v < 0:
            raise ValueError('resolutions must be finite and nonnegative')
        out.append(v)
    if len(set(out)) != len(out):
        raise ValueError('resolutions must be unique')
    return out


def _resolution_columns(obs, prefix, resolutions):
    """(columns, resolutions, R labels, slots) of the ``<prefix><r>`` columns, ascending, after
    the ``resolutions`` selection; missing assignments are rejected. ``slots`` is
    (position of each kept resolution among all matching ones ascending, their number), so a
    resolution takes the same palette colour whatever the selection."""
    wanted = _wanted_resolutions(resolutions)
    columns = [c for c in obs if isinstance(c, str) and c.startswith(prefix)
               and parse_resolution(c[len(prefix):]) is not None]
    values = np.array([parse_resolution(c[len(prefix):]) for c in columns])
    every = np.sort(values)
    if wanted is None and len(columns) < 2:
        raise ValueError('require at least two cluster columns matching prefix and numeric suffix')
    if not np.isfinite(values).all() or len(set(values)) != len(columns):
        raise ValueError('matching cluster column suffixes must be unique numeric resolutions')
    if wanted is not None:
        # Exact match after the shared token parsing: 0.8 selects '<prefix>0_8'.
        absent = [w for w in wanted if w not in set(values)]
        if absent:
            available = ', '.join(_r_num(r) for r in sorted(values)) or 'none'
            raise ValueError(f'no cluster column {prefix}<r> for resolutions '
                             f'{", ".join(_r_num(w) for w in absent)} (available: {available})')
        keep = [i for i, r in enumerate(values) if r in set(wanted)]
        columns, values = [columns[i] for i in keep], values[keep]
    missing = [c for c in columns if obs[c].isna().any()]
    if missing:
        raise ValueError('missing cluster assignments in: ' + ', '.join(missing))
    order = np.argsort(values, kind='stable')
    columns, values = [columns[i] for i in order], values[order]
    slots = (np.searchsorted(every, values), len(every))
    return columns, values, [_r_num(r) for r in values], slots


@plot_data
@sctidy_io
@single_threaded
def prepare_clustree_overlay(data, *, prefix='seurat_leiden_igraph_res_', reduction='umap',
                             components=(0, 1), library_column=None, resolutions=None):
    """Return cells/nodes/edges/resolutions without modifying the input.

    Mirrors clustree's ``get_tree_nodes`` / ``get_tree_edges``: resolutions
    ascend numerically; clusters within a resolution follow R ``sort(unique())``
    (numeric when every cluster column is numeric, otherwise code-point order
    of the R strings). Node coordinates are mean embedding coordinates and
    ``n`` the cell count. Edges connect adjacent resolutions only, in R
    ``expand.grid(from, to)`` order, keeping transitions with ``n > 0``;
    ``incoming_proportion`` = overlap / destination cluster size. ``node`` is
    the R node name ``r<resolution>C<cluster>``. ``reduction`` names the
    embedding ('umap' -> ``obsm['X_umap']``); components are zero-based.
    The returned dict is the input of :func:`plot_clustree_overlay`.
    Missing assignments are rejected. library_column validates one observed
    library; omission asserts that the caller already supplied one library.
    Cluster columns are ``<prefix><r>`` with the scTidy resolution token ``r``
    (``seurat_louvain_res_0_8`` -> 0.8; ``_api_utils.format_resolution``); other
    suffixes are ignored. The default prefix matches ``find_clusters(route='seurat')``
    under the ``'sctidy'`` workflow (Leiden, ``leiden_method='igraph'``); pass
    ``'seurat_louvain_res_'`` for Louvain or imported Seurat clusters and
    ``'scanpy_leiden_res_'`` for the scanpy route. ``resolutions`` keeps only
    the named resolutions; edges then join each kept resolution to the next
    kept one, as clustree run on those columns. One resolution gives nodes
    without edges.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object``.
    prefix : default 'seurat_leiden_igraph_res_'
        Prefix of clustering columns ``<prefix><r>`` with a scTidy resolution token (default
        matches ``find_clusters(route='seurat')`` under the ``'sctidy'`` workflow;
        ``'seurat_louvain_res_'`` for Louvain or imported Seurat clusters, ``'scanpy_leiden_res_'``
        for the Scanpy route). At least two are required.
    reduction : default 'umap'
        Embedding name (``'umap'`` reads ``obsm['X_umap']``).
    components : default (0, 1)
        Two zero-based embedding components used as x and y.
    library_column : default None
        Optional ``obs`` column checked to contain exactly one non-missing library; ``None`` means
        the caller asserts a single library.
    resolutions : default None
        Resolutions to draw: one number or a sequence of unique numbers, each matching a
        ``<prefix><r>`` column (``0.8`` selects ``<prefix>0_8``); an unknown value raises and lists
        the available ones. ``None`` uses every matching column (at least two). Each resolution
        keeps the colour it has among all matching columns, so a selection does not recolour it.

    Returns
    -------
    ``dict`` with ``'cells'``, ``'nodes'``, ``'edges'``, ``'resolutions'``, ``'reduction'``,
    ``'components'`` and ``'library_column'``. For a user call it is a ``sctidy_plot_dict`` or
    ``sctidy_plot_table`` (see ``sctidy.core.plot_data``) with its plot functions as methods.

    Examples
    --------
    >>> from sctidy.clustering.clustree_plotting import prepare_clustree_overlay
    >>> prepared = prepare_clustree_overlay(adata, prefix='seurat_leiden_igraph_res_', reduction='umap')
    """
    a = _native(data)
    if not isinstance(prefix, str) or not prefix:
        raise ValueError('prefix must be a nonempty string')
    if library_column is not None:
        if library_column not in a.obs:
            raise ValueError('library_column must name metadata')
        lib = a.obs[library_column]
        if lib.isna().any() or lib.nunique() != 1:
            raise ValueError('overlay requires one nonmissing library')
    xy = _coordinates(a, reduction, components)
    columns, resolutions, res_labels, (slots, available) = _resolution_columns(a.obs, prefix,
                                                                              resolutions)
    colours = np.asarray(resolve_categorical_palette(available), dtype=object)[slots]
    matrix = _cluster_matrix(a.obs, columns)
    cells = pd.DataFrame({'cell_id': a.obs_names.to_numpy(copy=True), 'x': xy[:, 0], 'y': xy[:, 1]})
    nodes, edges = [], []
    previous, previous_offset = None, 0
    for level, (column, resolution, res_label, (codes, labels)) in enumerate(
            zip(columns, resolutions, res_labels, matrix)):
        original = a.obs[column].to_numpy(copy=True)
        cells[column] = original
        offset = len(nodes)
        for code, selected in enumerate(_rows_by_code(codes, len(labels))):
            label, value = labels[code], original[selected[0]]
            nodes.append(dict(node_id=f'{level}:{code}', node=f'r{res_label}C{label}', level=level,
                              resolution=float(resolution), resolution_label=res_label,
                              column=column, cluster=value, cluster_label=label,
                              n=len(selected), x=float(xy[selected, 0].mean()),
                              y=float(xy[selected, 1].mean())))
        if previous is not None:
            # R expand.grid varies the source fastest, so sort by destination first.
            pairs, _ = _overlaps(codes, previous, offset - previous_offset)
            for t, s, count in pairs:
                src, dst = nodes[previous_offset + s], nodes[offset + t]
                edges.append(dict(source=src['node_id'], target=dst['node_id'],
                                  source_node=src['node'], target_node=dst['node'],
                                  n=int(count), incoming_proportion=count / dst['n'],
                                  source_resolution=src['resolution'], resolution=dst['resolution'],
                                  x=src['x'], y=src['y'], xend=dst['x'], yend=dst['y']))
        previous, previous_offset = codes, offset
    nodes = pd.DataFrame(nodes)
    edge_columns = ['source', 'target', 'source_node', 'target_node', 'n', 'incoming_proportion',
                    'source_resolution', 'resolution', 'x', 'y', 'xend', 'yend']
    return dict(cells=cells, nodes=nodes, edges=pd.DataFrame(edges, columns=edge_columns),
                resolutions=pd.DataFrame({'column': columns, 'resolution': resolutions,
                                          'label': res_labels, 'color': colours}),
                reduction=reduction, components=tuple(components), library_column=library_column)


def _resolution_colours(table, palette):
    """Per-resolution colours: the prepared ``color`` column (set over every matching column, so
    a resolution keeps its colour in any selection), else ``palette`` over the listed ones."""
    if 'color' in table:
        return list(table['color'])
    return list(palette(len(table)))


_PREPARED_KEYS = ('cells', 'nodes', 'edges', 'resolutions', 'reduction', 'components')


@single_threaded
def plot_clustree_overlay(prepared, *, point_alpha=.5, point_size=1,
        prop_filter=.05, label_nodes=True, label_size=3, node_size_range=(3, 9),
        edge_width=.5, title='Clustering resolution overlay', base_size=12, stretch=True,
        axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300):
    """Return the plotnine overlay for :func:`prepare_clustree_overlay` output.

    ``prepared`` is the dict returned by ``prepare_clustree_overlay(data, ...)``
    (data selection - prefix, reduction, components, library - happens there).

    Layers follow the R build: grey75 background cells; then, from the
    highest resolution down, that resolution's nodes (fill = resolution,
    size = cell count) and the edges INTO it (colour = source resolution,
    alpha = incoming proportion); finally node-name labels. Edges are drawn
    only when ``incoming_proportion > prop_filter`` (strict, as clustree).
    Edges are transitions, not significance tests or pseudotime; stretch
    changes aspect only, never node coordinates.

    Parameters
    ----------
    prepared : required
        Dict returned by ``prepare_clustree_overlay``.
    point_alpha : default 0.5
        Background cell alpha in [0, 1].
    point_size : default 1
        Positive background cell size.
    prop_filter : default 0.05
        Value in [0, 1]; edges are drawn only when ``incoming_proportion`` is strictly greater.
    label_nodes : default True
        Bool; draw node-name labels (``r<resolution>C<cluster>``).
    label_size : default 3
        Positive label text size (ggplot2 mm units).
    node_size_range : default (3, 9)
        Positive increasing ``(min, max)`` node size range.
    edge_width : default 0.5
        Positive edge line width.
    title : default 'Clustering resolution overlay'
        Non-empty plot title.
    base_size : default 12
        Positive base font size of ``theme_classic``.
    stretch : default True
        Bool; ``True`` uses free aspect (``coord_cartesian``), ``False`` equal aspect
        (``coord_equal``); node coordinates are unchanged.
    axis_labels : default True
        Set to False to hide axis titles, ticks and tick labels without changing limits.
    legend_position : default 'right'
        Position of visible legends (right, left, top, bottom or none). Hidden panel guides stay
        hidden.
    figsize : default None
        Optional positive finite (width, height) tuple in inches for the entire figure.
    show : default True
        Display once after any save. False returns the plot without display.
    save : default None
        Optional single image path in an existing directory, e.g. PNG, PDF or SVG.
    dpi : default 300
        Positive finite resolution for saving only.

    Returns
    -------
    plotnine ``ggplot``.

    Examples
    --------
    >>> from sctidy.clustering.clustree_plotting import prepare_clustree_overlay, plot_clustree_overlay
    >>> prepared = prepare_clustree_overlay(adata, prefix='seurat_leiden_igraph_res_')
    >>> fig = plot_clustree_overlay(prepared, prop_filter=0.1)
    >>> fig = plot_clustree_overlay(prepared, prop_filter=0.1, show=False, save='figure.png')
    """
    from sctidy.plotting._plotnine_compat import _plot_output_options
    finish = _plot_output_options(title, axis_labels, legend_position, figsize, show, save, dpi,
                                  add_title=False)
    for name, value in [('label_nodes', label_nodes), ('stretch', stretch)]:
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be boolean')
    for name, value in [('point_alpha', point_alpha), ('prop_filter', prop_filter)]:
        if not 0 <= _real(value, name) <= 1:
            raise ValueError(f'{name} must be in [0, 1]')
    for name, value in [('point_size', point_size), ('label_size', label_size),
                        ('edge_width', edge_width), ('base_size', base_size)]:
        _real(value, name, positive=True)
    if (isinstance(node_size_range, (str, bytes)) or len(node_size_range) != 2
            or any(_real(x, 'node_size_range', positive=True) <= 0 for x in node_size_range)
            or node_size_range[0] > node_size_range[1]):
        raise ValueError('node_size_range must be positive increasing bounds')
    if not isinstance(title, str) or not title:
        raise ValueError('title must be nonempty')
    if not isinstance(prepared, dict) or any(k not in prepared for k in _PREPARED_KEYS):
        raise TypeError('prepared must be the dict returned by prepare_clustree_overlay(data, ...)')
    result = prepared
    reduction, components = result['reduction'], result['components']
    levels = list(result['resolutions'].label)
    colours = dict(zip(levels, _resolution_colours(result['resolutions'],
                                                   lambda n: resolve_categorical_palette(n))))
    by_value = dict(zip(result['resolutions'].resolution, levels))
    nodes = result['nodes'].copy()
    nodes['resolution_label'] = pd.Categorical(nodes.resolution_label, categories=levels)
    edges = result['edges'].copy()
    edges = edges.loc[edges.incoming_proportion > prop_filter].reset_index(drop=True)
    edges['source_label'] = pd.Categorical([by_value[v] for v in edges.source_resolution],
                                           categories=levels)
    edges['target_label'] = pd.Categorical([by_value[v] for v in edges.resolution], categories=levels)
    from plotnine import (ggplot, aes, geom_point, geom_segment, geom_label, arrow,
        scale_size_continuous, scale_alpha_continuous, scale_color_manual, scale_fill_manual,
        coord_equal, coord_cartesian, theme_classic, theme, element_rect, element_line,
        element_text, labs)
    stroke = base_size / 22                       # ggplot2 4 default point stroke (theme borderwidth)
    p = ggplot() + geom_point(result['cells'], aes('x', 'y'), color=_GREY75, size=point_size,
                              alpha=point_alpha, shape='o', stroke=stroke)
    for level in reversed(levels):
        p += geom_point(nodes.loc[nodes.resolution_label == level].reset_index(drop=True).copy(),
                        aes('x', 'y', fill='resolution_label', size='n'),
                        shape='o', color='black', alpha=1, stroke=stroke)
        p += geom_segment(edges.loc[edges.target_label == level].reset_index(drop=True).copy(),
                          aes('x', 'y', xend='xend', yend='yend', alpha='incoming_proportion',
                              color='source_label'),
                          size=edge_width,
                          arrow=arrow(angle=30, length=edge_width * 5 / 72.27, ends='last', type='open'))
    if label_nodes:
        p += geom_label(nodes, aes('x', 'y', label='node'), size=label_size * _PT,
                        fill='white', color='black')
    p += scale_size_continuous(range=tuple(float(v) for v in node_size_range))
    p += scale_alpha_continuous(limits=(0, 1))
    p += scale_color_manual(values=colours, limits=levels, drop=False, name='Resolution')
    p += scale_fill_manual(values=colours, limits=levels, drop=False, name='Resolution')
    p += coord_cartesian() if stretch else coord_equal()
    # Lowercase '<reduction>_<n>' axis labels (R draws toupper(reduction) + ' n').
    p += labs(title=title, x=f'{reduction}_{components[0] + 1}', y=f'{reduction}_{components[1] + 1}',
              fill='Resolution', color='Resolution', size='Cell count', alpha='Incoming proportion')
    p += theme_classic(base_size=base_size)
    p += theme(panel_background=element_rect(fill='white', color='none'),
               plot_background=element_rect(fill='white', color='none'),
               axis_line=element_line(color=_GREY70, size=0.35 * _PT),
               axis_ticks=element_line(color=_GREY70, size=0.3 * _PT),
               legend_position='right', plot_title=element_text(weight='normal'))
    return finish(p)


@plot_data
@sctidy_io
@single_threaded
def prepare_clustree(data, *, prefix='seurat_leiden_igraph_res_', resolutions=None, prop_filter=.1,
                     count_filter=0):
    """Return the clustree graph and its tree layout without modifying the input.

    Port of ``clustree::clustree`` (clustree 0.5.1; layout ``'tree'``,
    ``use_core_edges=True``). Nodes are the clusters of each resolution
    (``n`` cells), in ascending resolution and R ``sort(unique())`` cluster
    order. Edges join adjacent resolutions and are kept when the overlap
    ``n > count_filter`` and ``incoming_proportion = n / destination size >
    prop_filter``. The kept edge with the largest incoming proportion into a
    node is its core edge (ties are all core). The layout is igraph
    Reingold-Tilford (``layout_as_tree``) of the core edges with ggraph's shift
    of each connected component by its index; ``y`` is the tree depth from the
    bottom, so the lowest resolution is on top. Columns, resolution tokens and
    ``resolutions`` follow :func:`prepare_clustree_overlay`; no embedding is used.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object``.
    prefix : default 'seurat_leiden_igraph_res_'
        Prefix of clustering columns ``<prefix><r>`` with a scTidy resolution token (default
        matches ``find_clusters(route='seurat')`` under the ``'sctidy'`` workflow;
        ``'seurat_louvain_res_'`` for Louvain or imported Seurat clusters, ``'scanpy_leiden_res_'``
        for the Scanpy route).
    resolutions : default None
        Resolutions to draw: one number or a sequence of unique numbers, each matching a
        ``<prefix><r>`` column (``0.8`` selects ``<prefix>0_8``); an unknown value raises and lists
        the available ones. ``None`` uses every matching column (at least two). Each resolution
        keeps the colour it has among all matching columns, so a selection does not recolour it.
    prop_filter : default 0.1
        Value in [0, 1]; edges are kept only when ``incoming_proportion`` is strictly greater (as
        clustree). It changes the core edges and so the layout.
    count_filter : default 0
        Nonnegative number; edges are kept only when the overlap ``n`` is strictly greater.

    Returns
    -------
    ``dict`` with ``'nodes'``, ``'edges'``, ``'resolutions'`` and ``'prefix'``. For a user call it
    is a ``sctidy_plot_dict`` (see ``sctidy.core.plot_data``) with ``plot_clustree`` as a method.

    Examples
    --------
    >>> from sctidy.clustering.clustree_plotting import prepare_clustree
    >>> prepared = prepare_clustree(adata, prefix='seurat_louvain_res_')
    """
    import igraph
    a = _native(data)
    if not isinstance(prefix, str) or not prefix:
        raise ValueError('prefix must be a nonempty string')
    if not 0 <= _real(prop_filter, 'prop_filter') <= 1:
        raise ValueError('prop_filter must be in [0, 1]')
    if not 0 <= _real(count_filter, 'count_filter') <= a.n_obs:
        raise ValueError('count_filter must be in [0, number of cells]')
    columns, resolutions, res_labels, (slots, available) = _resolution_columns(a.obs, prefix,
                                                                              resolutions)
    colours = np.asarray(resolve_categorical_palette(available), dtype=object)[slots]
    nodes, edges = [], []
    previous, previous_offset = None, 0
    for level, (column, resolution, res_label, (codes, labels)) in enumerate(
            zip(columns, resolutions, res_labels, _cluster_matrix(a.obs, columns))):
        original = a.obs[column].to_numpy(copy=True)
        offset = len(nodes)
        for code, selected in enumerate(_rows_by_code(codes, len(labels))):
            nodes.append(dict(node_id=f'{level}:{code}', node=f'{prefix}{res_label}C{labels[code]}',
                              level=level, resolution=float(resolution), resolution_label=res_label,
                              column=column, cluster=original[selected[0]],
                              cluster_label=labels[code], n=len(selected)))
        if previous is not None:
            # Observed overlaps in R expand.grid order (source fastest); n = 0 never passes.
            pairs, _ = _overlaps(codes, previous, offset - previous_offset)
            for t, s, count in pairs:
                src, dst = previous_offset + s, offset + t
                share = count / nodes[dst]['n']
                if count > count_filter and share > prop_filter:
                    edges.append(dict(source_index=src, target_index=dst, n=int(count),
                                      incoming_proportion=share))
        previous, previous_offset = codes, offset
    nodes = pd.DataFrame(nodes)
    edges = pd.DataFrame(edges, columns=['source_index', 'target_index', 'n', 'incoming_proportion'])
    edges['is_core'] = (edges.incoming_proportion
                        == edges.groupby('target_index').incoming_proportion.transform('max'))
    core = edges.loc[edges.is_core]
    graph = igraph.Graph(n=len(nodes), edges=list(zip(core.source_index.tolist(),
                                                      core.target_index.tolist())), directed=True)
    # igraph::layout_as_tree(mode = 'out', flip.y = TRUE), then ggraph adds the component index.
    layout = np.array(graph.layout_reingold_tilford(mode='out').coords, dtype=float).reshape(-1, 2)
    layout[:, 1] = layout[:, 1].max() - layout[:, 1]
    layout[:, 0] += np.asarray(graph.connected_components(mode='weak').membership, dtype=float)
    nodes['x'], nodes['y'] = layout[:, 0], layout[:, 1]
    src, dst = edges.source_index.to_numpy(dtype=np.intp), edges.target_index.to_numpy(dtype=np.intp)
    edges = pd.DataFrame({
        'source': nodes.node_id.to_numpy()[src], 'target': nodes.node_id.to_numpy()[dst],
        'source_node': nodes.node.to_numpy()[src], 'target_node': nodes.node.to_numpy()[dst],
        'n': edges.n.to_numpy(dtype=np.int64),
        'incoming_proportion': edges.incoming_proportion.to_numpy(dtype=float),
        'is_core': edges.is_core.to_numpy(dtype=bool),
        'source_resolution': nodes.resolution.to_numpy()[src],
        'resolution': nodes.resolution.to_numpy()[dst],
        'x': layout[src, 0], 'y': layout[src, 1], 'xend': layout[dst, 0], 'yend': layout[dst, 1]})
    return dict(nodes=nodes, edges=edges,
                resolutions=pd.DataFrame({'column': columns, 'resolution': resolutions,
                                          'label': res_labels, 'color': colours}),
                prefix=prefix)


_TREE_KEYS = ('nodes', 'edges', 'resolutions', 'prefix')


def _r_point_size(size):
    """plotnine point size drawing a ggplot2 ``shape = 19`` point of ``size`` at its diameter.

    ggplot2: fontsize = size * .pt + stroke * .stroke / 2 (stroke 0.5) and pch 19 has
    diameter 0.75 * fontsize; plotnine draws diameter (size + stroke) * sqrt(pi) with stroke 0.
    """
    return 0.75 * (float(size) * _PT + 0.5 * (96 / 25.4) / 2) / np.sqrt(np.pi)


@functools.cache
def _capped_segment():
    """geom_segment with ggraph's edge caps and grid arrowheads, sized on the drawn page.

    ``start_cap``/``end_cap`` trim each edge by that many points (1/72.27 in)
    and the arrowheads are ``arrow.length`` inches long; both are computed when
    the figure is drawn, from the final axes transform, so they keep their page
    size whatever the axes aspect. Edges shorter than both caps are dropped, as
    in ggraph.
    """
    from matplotlib.collections import LineCollection
    from matplotlib.path import Path
    from matplotlib.transforms import IdentityTransform
    from plotnine import geom_segment
    from plotnine._utils import SIZE_FACTOR, to_rgba

    class _CappedEdges(LineCollection):
        def __init__(self, xy, caps, head, **kwargs):
            # One shaft plus one path per arrowhead for every edge; colours repeat per path.
            self._xy, self._caps, self._head = xy, caps, head
            ends = 0 if head is None else (2 if head.ends == 'both' else 1)
            self._per_edge = 1 + ends
            super().__init__([], transform=IdentityTransform(), **kwargs)

        def draw(self, renderer):
            if not self.get_visible():
                return
            dpi = self.figure.dpi
            a = self.axes.transData.transform(self._xy[:, 0])
            b = self.axes.transData.transform(self._xy[:, 1])
            delta = b - a
            length = np.hypot(delta[:, 0], delta[:, 1])
            start, end = (c / 72.27 * dpi for c in self._caps)
            keep = length > start + end
            unit = delta / np.where(length > 0, length, 1)[:, None]
            a, b = a + unit * start, b - unit * end
            paths = []
            for i in range(len(a)):
                if not keep[i]:
                    paths.extend([np.full((2, 2), np.nan)] * self._per_edge)
                    continue
                paths.append(np.array([a[i], b[i]]))
                if self._head is not None:
                    size, angle = self._head.length * dpi, np.deg2rad(self._head.angle)
                    for tip, back in self._tips(a[i], b[i]):
                        direction = (back - tip) / np.hypot(*(back - tip))
                        barbs = [tip + size * np.array([
                            direction[0] * np.cos(t) - direction[1] * np.sin(t),
                            direction[0] * np.sin(t) + direction[1] * np.cos(t)])
                            for t in (angle, -angle)]
                        paths.append(np.array([barbs[0], tip, barbs[1]]))
            self._paths = [Path(v) for v in paths]
            super().draw(renderer)

        def _tips(self, a, b):
            ends = self._head.ends
            return ([(a, b)] if ends in ('first', 'both') else []) + \
                ([(b, a)] if ends in ('last', 'both') else [])

    class geom_clustree_edge(geom_segment):
        DEFAULT_PARAMS = {**geom_segment.DEFAULT_PARAMS, 'start_cap': 0., 'end_cap': 0.}

        @staticmethod
        def draw_group(data, panel_params, coord, ax, params):
            data = coord.transform(data, panel_params)
            xy = np.stack([data[['x', 'y']].to_numpy(float), data[['xend', 'yend']].to_numpy(float)],
                          axis=1)
            head = params.get('arrow') or None
            coll = _CappedEdges(xy, (params['start_cap'], params['end_cap']), head,
                                linewidth=0, zorder=params['zorder'], rasterized=params['raster'],
                                capstyle='butt', joinstyle='round', facecolor='none')
            per = coll._per_edge
            coll.set_edgecolor(np.repeat(np.asarray(to_rgba(data['color'], data['alpha'])), per,
                                         axis=0))
            coll.set_linewidth(np.repeat(data['size'].to_numpy(float) * SIZE_FACTOR, per))
            ax.add_collection(coll, autolim=False)

    return geom_clustree_edge


@single_threaded
def plot_clustree(prepared, *, node_size_range=(4, 15), node_text_size=3, edge_width=1.5,
                  edge_arrow=True, edge_arrow_ends='last', highlight_core=False, show_axis=False,
                  title=None, base_size=11,
        axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300):
    """Return the plotnine clustree tree for :func:`prepare_clustree` output.

    Layers follow ``clustree::clustree`` defaults: edges (colour = overlap ``n``
    on viridis, alpha = incoming proportion in [0, 1], arrows capped before the
    nodes), nodes (fill = resolution with the global default categorical palette
    (``'hue'`` unless changed with ``set_default_palette``), size =
    cell count) and the cluster label in each node, on ggraph's
    ``theme_graph`` (blank axes, no grid). Node colour by metadata
    (``node_colour``/``node_label`` aggregates) and the ``'sugiyama'`` layout
    are not ported.

    Parameters
    ----------
    prepared : required
        Dict returned by ``prepare_clustree``.
    node_size_range : default (4, 15)
        Positive increasing ``(min, max)`` node size range.
    node_text_size : default 3
        Positive size of the cluster label in each node (ggplot2 mm units).
    edge_width : default 1.5
        Positive edge line width.
    edge_arrow : default True
        Bool; draw arrowheads on the edges.
    edge_arrow_ends : default 'last'
        ``'last'``, ``'first'`` or ``'both'``: which end of an edge gets the arrowhead.
    highlight_core : default False
        Bool; draw core edges twice as wide.
    show_axis : default False
        Bool; show the resolutions on the y axis, titled with the prefix.
    title : default None
        Optional plot title.
    base_size : default 11
        Positive base font size of ``theme_graph``.
    axis_labels : default True
        Set to False to hide axis titles, ticks and tick labels without changing limits.
    legend_position : default 'right'
        Position of visible legends (right, left, top, bottom or none). Hidden panel guides stay
        hidden.
    figsize : default None
        Optional positive finite (width, height) tuple in inches for the entire figure.
    show : default True
        Display once after any save. False returns the plot without display.
    save : default None
        Optional single image path in an existing directory, e.g. PNG, PDF or SVG.
    dpi : default 300
        Positive finite resolution for saving only.

    Returns
    -------
    plotnine ``ggplot``.

    Examples
    --------
    >>> from sctidy.clustering.clustree_plotting import prepare_clustree, plot_clustree
    >>> fig = plot_clustree(prepare_clustree(adata, prefix='seurat_louvain_res_'))
    >>> fig = plot_clustree(prepare_clustree(adata, prefix='seurat_louvain_res_'), show=False, save='figure.png')
    """
    from sctidy.plotting._plotnine_compat import _plot_output_options
    finish = _plot_output_options(title, axis_labels, legend_position, figsize, show, save, dpi,
                                  add_title=False)
    for name, value in [('edge_arrow', edge_arrow), ('highlight_core', highlight_core),
                        ('show_axis', show_axis)]:
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be boolean')
    for name, value in [('node_text_size', node_text_size), ('edge_width', edge_width),
                        ('base_size', base_size)]:
        _real(value, name, positive=True)
    if (isinstance(node_size_range, (str, bytes)) or len(node_size_range) != 2
            or any(_real(x, 'node_size_range', positive=True) <= 0 for x in node_size_range)
            or node_size_range[0] > node_size_range[1]):
        raise ValueError('node_size_range must be positive increasing bounds')
    if edge_arrow_ends not in ('last', 'first', 'both'):
        raise ValueError("edge_arrow_ends must be 'last', 'first' or 'both'")
    if title is not None and (not isinstance(title, str) or not title):
        raise ValueError('title must be None or a nonempty string')
    if not isinstance(prepared, dict) or any(k not in prepared for k in _TREE_KEYS):
        raise TypeError('prepared must be the dict returned by prepare_clustree(data, ...)')
    from plotnine import (ggplot, aes, geom_point, geom_text, arrow, scale_size_continuous,
        scale_alpha_continuous, scale_fill_manual, scale_y_continuous, theme_bw, theme,
        element_blank, element_rect, element_line, element_text, labs)
    from sctidy.plotting._rplot_scales import R_VIRIDIS_256, scale_color_r_gradientn
    levels = list(prepared['resolutions'].label)
    colours = dict(zip(levels, _resolution_colours(prepared['resolutions'], lambda n: resolve_categorical_palette(n))))
    prefix = prepared['prefix']
    nodes = prepared['nodes'].copy()
    nodes['resolution_label'] = pd.Categorical(nodes.resolution_label, categories=levels)
    edges = prepared['edges'].copy()
    # clustree caps the arrow end by 1.5 x the mean node size (points) and the other end by 0.1.
    big, small = float(np.mean(node_size_range)) * 1.5, 0.1
    caps = dict(start_cap=small if edge_arrow_ends == 'last' else big,
                end_cap=small if edge_arrow_ends == 'first' else big) if edge_arrow else {}
    head = arrow(angle=30, length=edge_width * 5 / 72.27, ends=edge_arrow_ends, type='open') \
        if edge_arrow else None
    edge_geom = _capped_segment()
    p = ggplot(nodes)
    widths = [(False, edge_width), (True, edge_width * 2 if highlight_core else edge_width)]
    for core, width in widths:
        part = edges.loc[edges.is_core == core].reset_index(drop=True)
        if len(part):
            p += edge_geom(part, aes('x', 'y', xend='xend', yend='yend', color='n',
                                     alpha='incoming_proportion'),
                           size=width, arrow=head, **caps)
    p += geom_point(nodes, aes('x', 'y', fill='resolution_label', size='n'), shape='o', stroke=0,
                    alpha=1)
    p += geom_text(nodes, aes('x', 'y', label='cluster_label'), size=node_text_size * _PT,
                   color='black')
    p += scale_color_r_gradientn(R_VIRIDIS_256, name='count')
    p += scale_alpha_continuous(limits=(0, 1), name='in_prop')
    p += scale_fill_manual(values=colours, limits=levels,
                           drop=False, name=prefix)
    p += scale_size_continuous(range=tuple(_r_point_size(v) for v in node_size_range), name='size')
    p += theme_bw(base_size=base_size)
    p += theme(panel_background=element_blank(), panel_border=element_blank(),
               panel_grid=element_blank(), axis_title=element_blank(), axis_text=element_blank(),
               axis_ticks=element_blank(), axis_line=element_blank(),
               legend_background=element_blank(), legend_key=element_blank(),
               plot_background=element_rect(fill='white', color='none'))
    if title is not None:
        p += labs(title=title)
        p += theme(plot_title=element_text(size=18, weight='bold'))
    if show_axis:
        ys = sorted(set(nodes.y))
        if len(ys) != len(levels):
            # clustree labels the tree depths with the resolutions; filtered edges can leave a
            # node without a parent, and then the depths no longer are the resolutions.
            raise ValueError('show_axis needs one tree depth per resolution; some nodes have no '
                             'incoming edge after prop_filter/count_filter (lower them)')
        p += scale_y_continuous(breaks=ys, labels=list(reversed(levels)))
        p += labs(y=prefix)
        p += theme(axis_text_y=element_text(), axis_title_y=element_text(),
                   panel_grid_major_y=element_line(color='#EBEBEB'))
    return finish(p)

