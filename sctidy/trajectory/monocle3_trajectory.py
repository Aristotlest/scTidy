"""Native Monocle3 SimplePPT learning on explicitly supplied embeddings.

This is not an automatic preprocessing/clustering workflow. Modified source
provenance and licenses: licenses/monocle3. No monocle3-python dependency.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import igraph as ig
from scipy import sparse
from sctidy.trajectory._monocle3_core import (
    _calc_principal_graph,
    _kmeans_with_init,
    search_nn_matrix,
    _connect_tips,
    _prune_tree,
    _project2mst,
)
from sctidy.core._threads import single_threaded
from sctidy._utils.tidy_table import _rows_by_code
from sctidy.core._boundary import sctidy_io
from sctidy.core.plot_data import _plot_data_decorator as plot_data
from typing import Any
from sctidy.core._idents import resolve_groupby
from sctidy.core._artifacts import default_pseudotime, record_pseudotime

__all__ = ['fit_monocle3_simpleppt', 'learn_monocle3_graph', 'order_monocle3_cells',
           'plot_monocle3_graph']


def _matrix(x, name):
    raw = np.asarray(x)
    if raw.dtype.kind not in 'iuf' or raw.ndim != 2 or min(raw.shape) < 1:
        raise ValueError(f'{name} must be a nonempty real matrix')
    x = raw.astype(float, copy=True)
    if not np.isfinite(x).all():
        raise ValueError(f'{name} must be finite')
    return x


def _positive(x, name, integer=False):
    if isinstance(x, (bool, np.bool_)) or not np.isscalar(x) or not np.isfinite(x) or x <= 0:
        raise ValueError(f'{name} must be positive and finite')
    if integer and int(x) != x:
        raise ValueError(f'{name} must be an integer')


@sctidy_io
@single_threaded
def fit_monocle3_simpleppt(embedding, initial_centers, *, max_iter=100,
                         tol=1e-5, gamma=0.5, sigma=0.01):
    """Fit SimplePPT; input rows are cells/centers, columns are dimensions.

    Objective = sum_ij W_ij ||C_i-C_j||² - gamma*sigma*
    sum_n log(sum_k exp(-||X_n-C_k||²/sigma))). W is a symmetric
    binary minimum spanning tree updated during every iteration. This is
    reversed graph embedding, not a one-shot MST or DDRTree.
    The final evaluated objective, assignments, centers and tree are aligned.

    Parameters
    ----------
    embedding : required
        Finite real matrix with cells as rows and dimensions as columns.
    initial_centers : required
        Finite real matrix of initial principal-node centers (rows) with the same number of columns
        as ``embedding``.
    max_iter : default 100
        Maximum number of iterations; positive integer.
    tol : default 1e-05
        Positive convergence tolerance on the objective.
    gamma : default 0.5
        Positive regularization weight of the soft-assignment term.
    sigma : default 0.01
        Positive bandwidth of the soft assignment of cells to centers.

    Returns
    -------
    dict with ``centers`` (fitted node coordinates), ``adjacency`` (tree adjacency matrix),
    ``membership`` (soft cell-to-node assignment matrix), ``objective``, and ``diagnostics``
    (``converged``, ``iterations``, ``stop_reason`` = ``'tolerance'`` or ``'max_iter'``).

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_trajectory import fit_monocle3_simpleppt
    >>> ppt_fit = fit_monocle3_simpleppt(umap_coordinates, initial_centers, max_iter=100)
    """
    x = _matrix(embedding, 'embedding'); c = _matrix(initial_centers, 'initial_centers')
    if x.shape[1] != c.shape[1]:
        raise ValueError('embedding and initial_centers dimensions must match')
    for value, name, integer in [(max_iter, 'max_iter', True), (tol, 'tol', False),
                                 (gamma, 'gamma', False), (sigma, 'sigma', False)]:
        _positive(value, name, integer)
    r = _calc_principal_graph(x.T, c.T, int(max_iter), tol, gamma, sigma)
    return {'centers': r['Y'].T, 'adjacency': r['W'], 'membership': r['R'],
            'objective': r['objs'], 'diagnostics': {'converged': r['converged'],
            'iterations': r['iterations'], 'stop_reason': 'tolerance' if r['converged'] else 'max_iter'}}


def _labels(value, index, name, default):
    if value is None:
        return pd.Series(default, index=index, name=name)
    if isinstance(value, pd.Series):
        if not value.index.equals(index):
            raise ValueError(f'{name} index must exactly match embedding order')
        result = value.copy(deep=True)
    else:
        if isinstance(value, str) or len(value) != len(index):
            raise ValueError(f'{name} must have one label per cell')
        result = pd.Series(value, index=index, name=name)
    if result.isna().any():
        raise ValueError(f'{name} cannot contain missing labels; metadata itself is not modified')
    return result


def _learn_graph(embedding, *, partitions=None, clusters=None, n_centers=None,
                        seed=2016, max_iter=10, tol=1e-5, gamma=0.5, sigma=0.01,
                        close_loop=True, prune_graph=True, minimal_branch_len=10,
                        euclidean_distance_ratio=1., geodesic_distance_ratio=1/3,
                        adjusted_p_value_cutoff=0.05, nn_k=25, orthogonal_proj_tip=False):
    """Learn partition-specific principal graphs, then project all cells.

    embedding is a barcode-indexed DataFrame. Labels are explicit, not inferred;
    None partitions/clusters means a single group. Zero-valued labels are valid.
    Exact sklearn Euclidean neighbors replace the upstream neighbor framework.
    Loop closure retains the source Holm-adjusted link AND geometric criteria. Projection
    retains upstream corrected chain closure, Euclidean weights and per-partition
    minimum-positive-length offset (not exact arc-length pseudotime).
    """
    from sctidy.core.single_cell import _ids
    if not isinstance(embedding, pd.DataFrame):
        raise TypeError('embedding must be a barcode-indexed DataFrame')
    index = _ids(embedding.index, 'embedding index')
    x = _matrix(embedding, 'embedding')
    parts = _labels(partitions, index, 'partition', 1)
    clust = _labels(clusters, index, 'cluster', 1)
    for v, name in [(minimal_branch_len, 'minimal_branch_len'), (nn_k, 'nn_k')]:
        _positive(v, name, True)
    if n_centers is not None: _positive(n_centers, 'n_centers', True)
    for v, name in [(euclidean_distance_ratio, 'euclidean_distance_ratio'),
                    (geodesic_distance_ratio, 'geodesic_distance_ratio'),
                    (adjusted_p_value_cutoff, 'adjusted_p_value_cutoff')]: _positive(v, name)
    if adjusted_p_value_cutoff > 1: raise ValueError('adjusted_p_value_cutoff must be <= 1')
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('random_seed must be a nonnegative integer')
    for v in (close_loop, prune_graph, orthogonal_proj_tip):
        if not isinstance(v, bool): raise TypeError('graph switches must be bool')
    # Codes, rather than sorting user labels, preserve heterogeneous label identity.
    codes, levels = pd.factorize(parts, sort=False)
    graphs, centers, records, node_parts = [], [], {}, []
    offset = 0
    for code, rows in enumerate(_rows_by_code(codes, len(levels))):
        points = x[rows]
        n = len(rows)
        # R multi_component_RGE: min(ncol - 1, ncenter); the default cal_ncenter value is
        # replaced by ncol - 1 when it reaches ncol.
        k = max(1, min(n - 1, int(n_centers) if n_centers is not None else
                       round(clust.iloc[rows].nunique() * 15 * np.log10(max(n, 2)))))
        # Duplicate coordinates may produce fewer occupied kmeans groups. Only
        # occupied medoids become nodes; no artificial jitter in the fitted data.
        if k == 1:
            labels = np.zeros(n, dtype=int)
        else:
            labels, _ = _kmeans_with_init(points, k, seed=seed)
        # R: k = min(nn.k, n - 1) neighbours including self, self column dropped -> k - 1 averaged.
        nn = search_nn_matrix(points, points, min(nn_k, n - 1)) if n > 2 else None
        rho = np.exp(-nn['nn.dists'][:, 1:].mean(axis=1)) if nn is not None else np.ones(n)
        initial = np.asarray([points[group[np.argmax(rho[group])]]
                              for group in _rows_by_code(labels, k) if len(group)])
        fit = fit_monocle3_simpleppt(points, initial, max_iter=max_iter,
                                    tol=tol, gamma=gamma, sigma=sigma)
        y = fit['centers']; original = fit['adjacency']; adjacency = original.copy()
        # Link-test membership must refer to final principal-node IDs, not stale
        # kmeans labels whose medoids moved during optimization.
        membership = np.argmax(fit['membership'], axis=1) + 1
        if close_loop and len(y) > 1:
            adjacency = _connect_tips(adjacency, y.T, points, membership,
                euclidean_distance_ratio, geodesic_distance_ratio, adjusted_p_value_cutoff, nn_k)
        loops = int((np.count_nonzero(adjacency) - np.count_nonzero(original)) // 2)
        keep = np.arange(len(y))
        if prune_graph and len(y) > 1:
            pruned = _prune_tree(original, adjacency, int(minimal_branch_len))
            if isinstance(pruned, tuple): adjacency, keep = pruned
            if not len(keep): raise ValueError('pruning removed every principal node')
            y = y[keep]
        g = ig.Graph.Adjacency((adjacency != 0).astype(int).tolist(), mode='undirected')
        g.vs['name'] = [f'Y_{offset+j+1}' for j in range(len(y))]
        graphs.append(g); centers.append(y); node_parts.extend([code] * len(y))
        records[str(code)] = {**fit['diagnostics'], 'objective': fit['objective'],
                             'initial_centers': initial, 'kept_nodes': keep,
                             'loop_edges_added_before_pruning': loops,
                             'nodes_pruned': len(original) - len(y)}
        offset += len(y)
    g = graphs[0]
    for other in graphs[1:]: g = g.disjoint_union(other)
    y = np.concatenate(centers)
    names = [f'Y_{i+1}' for i in range(len(y))]; g.vs['name'] = names
    # Internal cell IDs avoid collisions with barcodes such as Y_1.
    cell_names = [f'cell:{i}' for i in range(len(index))]
    closest, projection, aug = _project2mst(g, y.T, x.T, codes, cell_names, names, orthogonal_proj_tip)
    nodes = pd.DataFrame(y, index=pd.Index(names, name='node'), columns=embedding.columns)
    edges = pd.DataFrame([(names[a], names[b]) for a, b in g.get_edgelist()], columns=['source', 'target'])
    closest.index = index
    return {'embedding': embedding.copy(deep=True), 'partitions': parts, 'clusters': clust,
            'partition_codes': codes, 'node_partition_codes': np.asarray(node_parts),
            'nodes': nodes, 'edges': edges, 'projection': pd.DataFrame(projection.T, index=index, columns=embedding.columns),
            'closest_node': pd.Series([names[i-1] for i in closest['V1'].astype(int)], index=index),
            'augmented_edges': pd.DataFrame([(a, b, w) for (a, b), w in zip(aug.get_edgelist(), aug.es['weight'])], columns=['source', 'target', 'weight']),
            'diagnostics': records, 'parameters': {'seed': int(seed), 'close_loop': close_loop,
            'prune_graph': prune_graph, 'max_iter': int(max_iter)}, 'schema_version': '1.0'}


_GRAPH_SERIES = ('partitions', 'clusters', 'closest_node')


def _graph_dict(graph):
    """``uns['monocle3_graph']`` with its per-cell Series restored after an h5ad round-trip.

    anndata writes a Series in ``uns`` as a one-column DataFrame; the graph is otherwise unchanged.
    """
    if not any(isinstance(graph.get(key), pd.DataFrame) for key in _GRAPH_SERIES):
        return graph
    graph = dict(graph)
    for key in _GRAPH_SERIES:
        value = graph.get(key)
        if isinstance(value, pd.DataFrame) and value.shape[1] == 1:
            column = value.columns[0]
            graph[key] = value.iloc[:, 0].rename(None if column == 'value' else column)
    return graph


def _nearest_root_cells(graph, roots):
    """Return cell positions nearest to each root within its partition."""
    names = graph['nodes'].index
    x = graph['embedding'].to_numpy(); y = graph['nodes'].to_numpy()
    source_cells = []
    for root in roots:
        j = names.get_loc(root)
        ids = np.flatnonzero(graph['partition_codes'] == graph['node_partition_codes'][j])
        source_cells.append(int(ids[np.argmin(np.sum((x[ids] - y[j])**2, axis=1))]))
    return source_cells


def _order_cells(graph, *, root_cells=None, root_pr_nodes=None):
    """Return indexed pseudotime and root diagnostics using multi-source paths.

    Like R, root cells select their closest principal nodes, and each root node
    selects its nearest observed cell. Thus an explicitly supplied root cell is
    not necessarily the zero-PT cell. Unrooted partitions have Inf, never zero.
    Root-nearest search is constrained to the root's partition to avoid leakage
    when disconnected partitions overlap geometrically.
    """
    if (root_cells is None) == (root_pr_nodes is None):
        raise ValueError('provide exactly one of root_cells or root_pr_nodes')
    graph = _graph_dict(graph)
    index = graph['embedding'].index; names = graph['nodes'].index
    roots = root_cells if root_cells is not None else root_pr_nodes
    if isinstance(roots, str) or len(roots) == 0 or len(set(roots)) != len(roots):
        raise ValueError('roots must be a nonempty unique sequence')
    if root_cells is not None:
        if not pd.Index(roots).isin(index).all(): raise ValueError('unknown root cell')
        roots = list(pd.unique(graph['closest_node'].loc[list(roots)]))
    if not pd.Index(roots).isin(names).all(): raise ValueError('unknown root principal node')
    source_cells = _nearest_root_cells(graph, roots)
    e = graph['augmented_edges']; k = len(names)
    aug = ig.Graph(n=k+len(index), edges=e[['source', 'target']].to_numpy(dtype=int).tolist())
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*unreachable.*', category=RuntimeWarning)
        distances = np.asarray(aug.distances(source=[k+i for i in source_cells], weights=e['weight'].tolist()))
    pt = distances[:, k:].min(axis=0)
    if np.isinf(pt).any(): warnings.warn('Unrooted disconnected partitions have Inf pseudotime (R semantics).', UserWarning)
    return {'pseudotime': pd.DataFrame({'Pseudotime': pt}, index=index),
            'root_pr_nodes': list(roots), 'root_nearest_cells': index[source_cells].tolist()}


def _adata(value):
    from sctidy.core.single_cell import _validate
    from sctidy.core.tidy_object import sctidy_object
    a = value.adata if isinstance(value, sctidy_object) else value
    _validate(a)
    if a.isbacked: raise ValueError('backed AnnData unsupported; call to_memory explicitly')
    return a


@single_threaded
def map_umap_to_monocle3(data, umap_coordinates_file, *, overwrite=True,
                                inplace=False):
    """R map_umap_to_monocle3: map an ID-aligned CSV to X_umap and
    subset to the shared cells in input order.

    Errors follow R's checks and messages in order (overwrite flag, existing
    UMAP, missing file, required columns, no overlap). Python additionally
    rejects duplicate CSV IDs (R silently uses the first) and non-finite
    coordinates. Other reductions survive subsetting. Inplace requires
    complete cell coverage so this result writer cannot silently change the
    input's cell axis.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object`` (backed AnnData is rejected).
    umap_coordinates_file : required
        Path to a CSV with columns ``cell_id``, ``UMAP_1``, ``UMAP_2``; at least one ID must match
        ``obs_names``.
    overwrite : default True
        Bool; if ``False`` and ``obsm['X_umap']`` already exists, raise an error.
    inplace : default False
        Bool; if ``True``, write ``obsm['X_umap']`` into ``data`` and return it. Requires every
        cell to be present in the CSV and a non-view input.

    Returns
    -------
    AnnData (or ``sctidy_object`` when given one) subset to the shared cells with
    ``obsm['X_umap']`` set; with ``inplace=True``, the input object.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_trajectory import map_umap_to_monocle3
    >>> mapped = map_umap_to_monocle3(adata, 'seurat_umap.csv')
    """
    from sctidy.core._adata_utils import _candidate
    from sctidy.core.tidy_object import sctidy_object
    for name, value in (('overwrite', overwrite), ('inplace', inplace)):
        if type(value) is not bool:
            raise TypeError(f'`{name}` must be TRUE or FALSE.' if name == 'overwrite' else f'{name} must be Python bool')
    a = _adata(data)
    if inplace and a.is_view:
        raise ValueError('inplace view writes are unsupported')
    if not overwrite and 'X_umap' in a.obsm:
        raise ValueError('UMAP reduction already exists. Use overwrite = TRUE.')
    import os
    if not os.path.exists(umap_coordinates_file):
        raise ValueError(f'File not found: {umap_coordinates_file}')
    table = pd.read_csv(umap_coordinates_file)
    required = ['cell_id', 'UMAP_1', 'UMAP_2']
    if not set(required).issubset(table):
        raise ValueError('UMAP CSV must contain columns: cell_id, UMAP_1, UMAP_2')
    from sctidy.core.single_cell import _ids
    ids = _ids(table.cell_id, 'UMAP cell IDs')
    shared = a.obs_names[a.obs_names.isin(ids)]
    if not len(shared):
        raise ValueError('No overlapping cells were found between the CSV and cds.')
    coordinates = table.set_index('cell_id').loc[shared, required[1:]].to_numpy()
    if coordinates.dtype.kind not in 'iuf' or not np.isfinite(coordinates).all():
        raise ValueError('UMAP coordinates must be finite numeric values')
    if inplace and len(shared) != a.n_obs:
        raise ValueError('inplace requires complete UMAP cell coverage')
    target = _candidate(a[shared].copy())
    target.obsm['X_umap'] = coordinates.copy()
    if inplace:
        a.obsm['X_umap'] = coordinates.copy()
        return data
    return sctidy_object(target) if isinstance(data, sctidy_object) else target


def _is_object(data):
    import anndata as ad
    from sctidy.core.tidy_object import sctidy_object
    return isinstance(data, (ad.AnnData, sctidy_object))


def _return(data, target, inplace):
    from sctidy.core.tidy_object import sctidy_object
    if inplace:
        return data
    return sctidy_object(target) if isinstance(data, sctidy_object) else target


def _obs_labels(a, value, name):
    """An obs column name selects labels from the object; other values pass through."""
    if isinstance(value, str):
        if value not in a.obs:
            raise ValueError(f'{name} column {value!r} is not in obs')
        return a.obs[value]
    return value


@plot_data
@sctidy_io
@single_threaded
def learn_monocle3_graph(data, *, reduction=None, partitions=None, clusters=None, n_centers=None,
                         random_seed=2016, max_iter=10, tol=1e-5, gamma=0.5, sigma=0.01,
                         close_loop=True, prune_graph=True, minimal_branch_len=10,
                         euclidean_distance_ratio=1., geodesic_distance_ratio=1/3,
                         adjusted_p_value_cutoff=0.05, nn_k=25, orthogonal_proj_tip=False,
                         inplace=False, overwrite=False) -> Any:
    """Learn partition-specific Monocle3 SimplePPT principal graphs, then project all cells.

    ``data`` is either a barcode-indexed embedding DataFrame (returns the graph
    dict) or an AnnData/sctidy_object with ``reduction`` naming the embedding
    ('umap', 'monocle3_umap', ...; storage ``obsm['X_<reduction>']``), which
    returns the same type with the graph dict in ``uns['monocle3_graph']``
    (copy by default; ``inplace=True`` edits and returns the input;
    ``overwrite=True`` replaces only ``monocle3_graph``). ``partitions`` /
    ``clusters`` are labels per cell (Series aligned to the cells, or a
    sequence), or an obs column name for object input; None means one group.

    Labels are explicit, not inferred. Zero-valued labels are valid. Exact
    sklearn Euclidean neighbors replace the upstream neighbor framework. Loop
    closure retains the source Holm-adjusted link AND geometric criteria
    (R ``connect_tips``/``compute_partitions``: Holm over the K x K matrix of
    represented nodes; R fixes the cutoff at 0.05, here
    ``adjusted_p_value_cutoff``). Deviations from R: cell membership is the
    final principal node (not the initial kmeans label), neighbors are exact
    (R uses its ``nn_control`` method), and zero-variance links get p = 1
    (R: 0). Projection
    retains upstream corrected chain closure, Euclidean weights and
    per-partition minimum-positive-length offset (not exact arc-length
    pseudotime). Not an R CellDataSet wrapper or numerical oracle.

    Parameters
    ----------
    data : required
        Barcode-indexed embedding DataFrame (returns the graph dict), or AnnData/``sctidy_object``
        (graph stored in ``uns['monocle3_graph']``).
    reduction : default None
        Required for object input: lowercase reduction name (e.g. ``'umap'``, ``'monocle3_umap'``;
        storage ``obsm['X_<reduction>']``). Must be ``None`` for DataFrame input.
    partitions : default None
        Partition label per cell (Series aligned to the cells or a sequence), or an ``obs`` column
        name for object input; ``None`` means a single partition. Missing labels are rejected.
    clusters : default None
        Cluster label per cell, same forms as ``partitions``; used to set the default number of
        centers. ``None`` means one cluster.
    n_centers : default None
        Positive integer number of principal nodes per partition (capped at ``n - 1``, as R).
        ``None`` uses ``round(n_clusters_in_partition * 15 * log10(n))``, bounded to [1, n - 1].
    random_seed : default 2016
        Nonnegative integer seed for k-means initialization.
    max_iter : default 10
        Maximum SimplePPT iterations per partition (R ``learn_graph_control$maxiter`` default 10).
    tol : default 1e-05
        SimplePPT convergence tolerance.
    gamma : default 0.5
        SimplePPT regularization weight.
    sigma : default 0.01
        SimplePPT bandwidth.
    close_loop : default True
        Bool; add loop edges between tips that pass both the Holm-adjusted link test and the
        geometric criteria. Only principal nodes with cells enter the link test; membership is the
        final principal node and neighbors are exact (documented deviations from R).
    prune_graph : default True
        Bool; prune the principal graph as R ``prune_tree``: side branches whose diameter + 1 is
        below ``minimal_branch_len`` and loop-closure edges spanning fewer than
        ``minimal_branch_len`` tree steps are removed.
    minimal_branch_len : default 10
        Positive integer minimal branch length kept when pruning.
    euclidean_distance_ratio : default 1.0
        Positive geometric threshold (Euclidean) for loop closure.
    geodesic_distance_ratio : default 1 / 3
        Positive geometric threshold (geodesic) for loop closure.
    adjusted_p_value_cutoff : default 0.05
        Threshold on the Holm-adjusted cluster-link p-values used for loop closure (R
        ``connect_tips``/``compute_partitions``, where it is fixed at 0.05); in (0, 1].
    nn_k : default 25
        Positive integer neighbor count used for node density and loop closure. As R, node density
        averages the distances to the ``min(nn_k, n - 1) - 1`` nearest other cells of the
        partition.
    orthogonal_proj_tip : default False
        Bool; passed to the cell projection for cells at graph tips.
    inplace : default False
        Object input only: if ``True``, edit and return the input; otherwise work on a copy.
    overwrite : default False
        Object input only: if ``True``, replace an existing ``uns['monocle3_graph']``; otherwise an
        existing key raises an error.

    Returns
    -------
    for DataFrame input, a dict with ``embedding``, ``partitions``, ``clusters``,
    ``partition_codes``, ``node_partition_codes``, ``nodes``, ``edges``, ``projection``,
    ``closest_node``, ``augmented_edges``, ``diagnostics``, ``parameters``, ``schema_version``; for
    object input, AnnData/``sctidy_object`` with that dict in ``uns['monocle3_graph']``. For a user
    call on a DataFrame the graph dict is a ``sctidy_plot_dict`` (see ``sctidy.core.plot_data``)
    drawn with ``.plot_monocle3_graph()``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_trajectory import learn_monocle3_graph
    >>> graph_adata = learn_monocle3_graph(adata, reduction='monocle3_umap', partitions='monocle3_partitions', clusters='monocle3_clusters')
    """
    options = dict(partitions=partitions, clusters=clusters, n_centers=n_centers, seed=random_seed,
                   max_iter=max_iter, tol=tol, gamma=gamma, sigma=sigma,
                   close_loop=close_loop, prune_graph=prune_graph,
                   minimal_branch_len=minimal_branch_len,
                   euclidean_distance_ratio=euclidean_distance_ratio,
                   geodesic_distance_ratio=geodesic_distance_ratio,
                   adjusted_p_value_cutoff=adjusted_p_value_cutoff, nn_k=nn_k,
                   orthogonal_proj_tip=orthogonal_proj_tip)
    if not isinstance(inplace, bool): raise TypeError('inplace must be bool')
    if not isinstance(overwrite, bool): raise TypeError('overwrite must be bool')
    if not _is_object(data):
        if reduction is not None or inplace or overwrite:
            raise ValueError('reduction, inplace and overwrite apply only to AnnData/sctidy_object input')
        if isinstance(partitions, str) or isinstance(clusters, str):
            raise ValueError('obs column names for partitions/clusters need AnnData/sctidy_object input')
        return _learn_graph(data, **options)
    from sctidy.core._api_utils import resolve_reduction
    from sctidy.trajectory.monocle3_preprocessing import _collision, _target, _prepare
    from sctidy.core.single_cell import get_embedding
    a = _adata(data)
    _prepare(a, inplace)
    if reduction is None:
        raise ValueError("reduction is required for AnnData/sctidy_object input, e.g. reduction='umap'")
    key = resolve_reduction(a, reduction)
    if not overwrite:
        _collision(a, uns=['monocle3_graph'])
    options.update(partitions=_obs_labels(a, partitions, 'partitions'),
                   clusters=_obs_labels(a, clusters, 'clusters'))
    result = _learn_graph(get_embedding(a, key).set_index('obs_id'), **options)
    target = _target(a, inplace)
    target.uns['monocle3_graph'] = result
    return _return(data, target, inplace)


def _valid_ordering(a, graph):
    """Only a complete, matching pair of ordering outputs may be replaced implicitly."""
    history = a.uns.get('monocle3_ordering')
    if not isinstance(history, dict) or 'monocle3_pseudotime' not in a.obs:
        return False
    pt = history.get('pseudotime')
    if (not isinstance(pt, pd.DataFrame) or not pt.columns.equals(pd.Index(['Pseudotime']))
            or not pt['Pseudotime'].equals(a.obs['monocle3_pseudotime'])):
        return False
    roots = history.get('root_pr_nodes')
    cells = history.get('root_nearest_cells')
    for values in (roots, cells):
        if (not isinstance(values, (list, np.ndarray))
                or (isinstance(values, np.ndarray) and values.ndim != 1)
                or not all(isinstance(v, str) for v in values)):
            return False
    if (not len(roots) or len(roots) != len(cells) or len(set(roots)) != len(roots)
            or not pd.Index(roots).isin(graph['nodes'].index).all()):
        return False
    positions = _nearest_root_cells(_graph_dict(graph), roots)
    values = pt['Pseudotime']
    return (list(cells) == a.obs_names[positions].tolist()
            and pd.api.types.is_float_dtype(values.dtype)
            and values.iloc[positions].eq(0).fillna(False).all())


@sctidy_io
@single_threaded
def order_monocle3_cells(data, *, root_cells=None, root_pr_nodes=None, inplace=False,
                         overwrite=False) -> Any:
    """Order cells along a learned Monocle3 graph (multi-source shortest paths).

    ``data`` is either the graph dict from :func:`learn_monocle3_graph`
    (returns ``{'pseudotime', 'root_pr_nodes', 'root_nearest_cells'}``) or an
    AnnData/sctidy_object holding ``uns['monocle3_graph']``, which returns the
    same type with ``obs['monocle3_pseudotime']`` and ``uns['monocle3_ordering']``
    (copy by default). Reordering reuses the graph and updates trajectory root parameters.

    Like R, root cells select their closest principal nodes, and each root node
    selects its nearest observed cell, so an explicitly supplied root cell is
    not necessarily the zero-PT cell. Unrooted partitions have Inf, never zero.
    Root-nearest search is constrained to the root's partition.

    Parameters
    ----------
    data : required
        Graph dict from ``learn_monocle3_graph``, or AnnData/``sctidy_object`` holding
        ``uns['monocle3_graph']`` for the same cells.
    root_cells : default None
        Nonempty unique sequence of cell IDs used as roots. Exactly one of ``root_cells`` and
        ``root_pr_nodes`` is required.
    root_pr_nodes : default None
        Nonempty unique sequence of principal-node names (e.g. ``'Y_1'``) used as roots.
    inplace : default False
        Object input only: if ``True``, edit and return the input; otherwise work on a copy.
    overwrite : default False
        Object input only. A complete matching pseudotime and ordering pair is replaced
        automatically; set ``True`` to replace incomplete or conflicting outputs. Reordering
        updates trajectory root parameters and preserves the graph and tests.

    Returns
    -------
    for dict input, a dict with ``pseudotime`` (DataFrame with column ``Pseudotime``),
    ``root_pr_nodes``, ``root_nearest_cells``; for object input, AnnData/``sctidy_object`` with
    ``obs['monocle3_pseudotime']`` and that dict in ``uns['monocle3_ordering']``. Initial ordering
    records the column as the default pseudotime. Reordering a valid pair preserves the existing
    default, including its absence.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_trajectory import order_monocle3_cells
    >>> obj = order_monocle3_cells(obj, root_pr_nodes=['Y_1'])
    """
    if not isinstance(inplace, bool): raise TypeError('inplace must be bool')
    if not isinstance(overwrite, bool): raise TypeError('overwrite must be bool')
    if not _is_object(data):
        if inplace or overwrite:
            raise ValueError('inplace and overwrite apply only to AnnData/sctidy_object input')
        return _order_cells(data, root_cells=root_cells, root_pr_nodes=root_pr_nodes)
    from sctidy.trajectory.monocle3_preprocessing import _target, _prepare
    a = _adata(data)
    _prepare(a, inplace)
    if 'monocle3_graph' not in a.uns:
        raise ValueError("uns['monocle3_graph'] is missing; run learn_monocle3_graph first")
    graph = a.uns['monocle3_graph']
    if not graph['embedding'].index.equals(a.obs_names): raise ValueError('graph cell index is stale')
    previous = _valid_ordering(a, graph)
    if not previous and not overwrite:
        from sctidy.trajectory.monocle3_preprocessing import _collision
        _collision(a, obs=['monocle3_pseudotime'], uns=['monocle3_ordering'])
    result = _order_cells(graph, root_cells=root_cells, root_pr_nodes=root_pr_nodes)
    target = _target(a, inplace)
    if 'monocle3_trajectory' in target.uns:
        trajectory = target.uns['monocle3_trajectory']
        params = dict(trajectory.get('parameters', {}))
        params.update(root_source='root_cell_ids' if root_cells is not None else 'root_pr_nodes',
                      root_cell_ids=list(root_cells) if root_cells is not None else None,
                      root_cell_type_label=None, root_pr_nodes=list(result['root_pr_nodes']),
                      root_nearest_cells=list(result['root_nearest_cells']))
        target.uns['monocle3_trajectory'] = {**trajectory, 'parameters': params}
    target.obs['monocle3_pseudotime'] = result['pseudotime']['Pseudotime']
    target.uns['monocle3_ordering'] = result
    if not previous:
        record_pseudotime(target, 'monocle3_pseudotime')  # initial default for pseudotime_column=None
    return _return(data, target, inplace)


@single_threaded
def run_monocle3_trajectory(data, *, source=None, cell_type_column=None,
                            root_cell_type_label=None, root_cell_ids=None,
                            umap_coordinates_file=None, n_dims=50, n_centers=None,
                            n_neighbors=15, k=20, resolution=1e-3, graph_test_k=25,
                            adjusted_p_value_cutoff=0.05, add_pseudotime=True,
                            random_seed=42, inplace=False, overwrite=False):
    """One-call native Monocle3 trajectory workflow on a raw counts layer.

    Composes the native ports: detection filtering (>10 cells, relaxed to >5
    with a warning when fewer than 100 genes pass), PCA, UMAP
    (``reduce_monocle3_dimension``), optional ``map_umap_to_monocle3``,
    Leiden CPM clustering at resolution 1e-3, partition-specific principal
    graph learning (R center count ``max(50, min(200, n_cells // 10))`` unless
    ``n_centers`` is given), ordering, and the principal-graph test. Root
    precedence follows R: ``root_cell_ids`` (intersected with the data) >
    ``root_cell_type_label`` > the most frequent cell type with a warning.

    Deviations from R: UMAP is umap-learn (not uwot) with a different RNG
    stream; ``n_centers`` is forwarded to the port, where it counts principal
    nodes per partition; BH ``fdr`` stands in for monocle3 ``q_value``; and
    disconnected partitions keep Inf pseudotime instead of NA. No R runtime or
    monocle3 dependency.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object`` holding the ``source`` counts.
    source : default None
        Raw nonnegative integer counts, ``'X'`` or ``'layer:<key>'`` (``raw`` unsupported); tested
        for trajectory-associated genes. ``None`` picks the source registered as raw counts in
        ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only counts source
        (the object default from ``set_default_source`` chooses among several); it raises when
        there is none.
    cell_type_column : default None
        ``obs`` column of cell-type labels, used only to resolve the root. ``None`` uses the active
        identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters``
        or ``run_samples_clustering``) and raises when none is recorded.
    root_cell_type_label : default None
        Label whose cells seed pseudotime; ignored when ``root_cell_ids`` is given.
    root_cell_ids : default None
        Cell IDs used as roots, intersected with ``obs_names``; no match is an error.
    umap_coordinates_file : default None
        Optional ``cell_id``/``UMAP_1``/``UMAP_2`` CSV replacing the computed UMAP and subsetting
        to shared cells; rejected with ``inplace=True``.
    n_dims : default 50
        PCA components; must be below both cells and retained genes.
    n_centers : default None
        Principal nodes per partition; ``None`` uses the R formula.
    n_neighbors : default 15
        UMAP neighbor count.
    k : default 20
        kNN count for clustering.
    resolution : default 0.001
        Leiden CPM resolution.
    graph_test_k : default 25
        Neighbor count for the principal-graph test.
    adjusted_p_value_cutoff : default 0.05
        BH ``fdr`` cutoff defining the ordering genes; in (0, 1].
    add_pseudotime : default True
        Keep ``obs['monocle3_pseudotime']``; ``False`` drops the column while
        ``uns['monocle3_ordering']`` keeps the values.
    random_seed : default 42
        Seed for PCA, UMAP, Leiden and principal-node initialization.
    inplace : default False
        If ``True``, edit and return ``data``; otherwise return a copy.
    overwrite : default False
        If ``True``, replace this workflow's existing ``obs``/``obsm``/``uns`` keys; otherwise
        their presence raises an error.

    Returns
    -------
    AnnData (or ``sctidy_object``) with ``obs['monocle3_size_factor']``,
    ``obs['monocle3_clusters']``, ``obs['monocle3_partitions']``, ``obs['monocle3_pseudotime']``
    (unless ``add_pseudotime=False``; recorded as the default pseudotime column,
    ``uns['sctidy']['defaults']['pseudotime']``), ``obsm['X_monocle3_pca']``,
    ``obsm['X_monocle3_umap']``, and ``uns`` entries ``monocle3_preprocessing``, ``monocle3_umap``,
    ``monocle3_clustering``, ``monocle3_graph``, ``monocle3_ordering`` and ``monocle3_trajectory``
    (graph test table, ordering genes, parameters and schema version). With
    ``umap_coordinates_file`` the UMAP is ``obsm['X_umap']`` and the result is subset to the shared
    cells.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_trajectory import run_monocle3_trajectory
    >>> trajectory = run_monocle3_trajectory(adata, source='layer:counts', cell_type_column='celltype', root_cell_type_label='stem')
    """
    cell_type_column = resolve_groupby(data, cell_type_column, name='cell_type_column',
                                       caller='run_monocle3_trajectory')
    for name, value in (('add_pseudotime', add_pseudotime), ('inplace', inplace),
                        ('overwrite', overwrite)):
        if type(value) is not bool:
            raise TypeError(f'{name} must be bool')
    if not isinstance(cell_type_column, str) or not cell_type_column.strip():
        raise ValueError('cell_type_column must be a nonempty string')
    if root_cell_type_label is not None and (not isinstance(root_cell_type_label, str)
                                             or not root_cell_type_label.strip()):
        raise ValueError('root_cell_type_label must be a nonempty string')
    if not np.isscalar(adjusted_p_value_cutoff) or not np.isfinite(adjusted_p_value_cutoff) \
            or not 0 < adjusted_p_value_cutoff <= 1:
        raise ValueError('adjusted_p_value_cutoff must be in (0, 1]')
    wanted = None
    if root_cell_ids is not None:
        if isinstance(root_cell_ids, (str, bytes)):
            raise ValueError('root_cell_ids must be a sequence, not a string')
        wanted = list(root_cell_ids)
        if not wanted:
            raise ValueError('root_cell_ids must be nonempty')
        if any(not isinstance(cell, str) or not cell.strip() for cell in wanted):
            raise ValueError('root_cell_ids must contain nonempty string IDs')
    for value, name in ((n_dims, 'n_dims'), (n_neighbors, 'n_neighbors'), (k, 'k'),
                        (graph_test_k, 'graph_test_k')):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) \
                or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if n_centers is not None:
        _positive(n_centers, 'n_centers', integer=True)
    _positive(resolution, 'resolution')
    if umap_coordinates_file is not None and inplace:
        raise ValueError('inplace cannot be combined with umap_coordinates_file; '
                         'mapping may subset cells')
    from sctidy.trajectory.monocle3_preprocessing import (
        preprocess_monocle3_cds,
        reduce_monocle3_dimension,
        _prepare,
        _collision,
        _target,
        _source_matrix,
    )
    from sctidy.trajectory.monocle3_clustering import cluster_monocle3_cells
    from sctidy.trajectory.monocle3_graph_test import run_monocle3_graph_test
    a = _adata(data)
    _prepare(a, inplace)
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(a, source, COUNTS)
    raw = _source_matrix(a, source)
    if cell_type_column not in a.obs:
        raise ValueError(f'cell_type_column not found in obs: {cell_type_column}')
    if a.n_obs < 10:
        raise ValueError('Too few cells to build a Monocle3 trajectory.')
    detected = (np.asarray((raw > 0).sum(axis=0)).ravel() if sparse.issparse(raw)
                else np.asarray(raw > 0).sum(axis=0))
    keep = detected > 10
    gene_filter = '>10 cells'
    if int(np.count_nonzero(keep)) < 100:
        warnings.warn('Too few genes passed the default expression threshold. '
                      'Relaxing to >5 cells.', UserWarning, stacklevel=2)
        keep = detected > 5
        gene_filter = '>5 cells (relaxed)'
    use_genes = list(a.var_names[keep])
    if len(use_genes) < 100:
        raise ValueError('Too few genes to build a Monocle3 trajectory.')
    if n_dims >= min(a.n_obs, len(use_genes)):
        raise ValueError('n_dims must be < min(cells, retained genes)')
    obs_keys = ['monocle3_size_factor', 'monocle3_clusters', 'monocle3_partitions',
                'monocle3_pseudotime']
    obsm_keys = ['X_monocle3_pca', 'X_monocle3_umap']
    uns_keys = ['monocle3_preprocessing', 'monocle3_umap', 'monocle3_clustering',
                'monocle3_graph', 'monocle3_ordering', 'monocle3_trajectory']
    if not overwrite:
        _collision(a, obs=obs_keys, obsm=obsm_keys, uns=uns_keys)
    # Root checks on the input cells before any write (inplace keeps the cell set; a UMAP
    # coordinates file may subset it, so the root cells are checked again after mapping).
    if wanted is not None:
        if not set(wanted) & set(a.obs_names):
            raise ValueError('No requested root_cell_ids are present in cds.')
    elif root_cell_type_label is not None:
        if not a.obs[cell_type_column].eq(root_cell_type_label).any():
            raise ValueError(f'root_cell_type_label not found in obs: {root_cell_type_label}')
    elif a.obs[cell_type_column].value_counts().empty:
        raise ValueError('cell_type_column has no nonmissing labels for the default root')
    work = _target(a, inplace)
    if overwrite:
        for key in obs_keys:
            if key in work.obs:
                del work.obs[key]
        for key in obsm_keys:
            if key in work.obsm:
                del work.obsm[key]
        for key in uns_keys:
            if key in work.uns:
                del work.uns[key]
    preprocess_monocle3_cds(work, source=source, use_genes=use_genes,
                            n_dims=n_dims, random_seed=random_seed, inplace=True)
    reduce_monocle3_dimension(work, reduction='monocle3_pca', n_neighbors=n_neighbors,
                              random_seed=random_seed, inplace=True)
    embedding = 'monocle3_umap'
    if umap_coordinates_file is not None:
        work = map_umap_to_monocle3(work, umap_coordinates_file, inplace=False)
        embedding = 'umap'
    cluster_monocle3_cells(work, reduction=embedding, k=k, resolution=resolution,
                           random_seed=random_seed, inplace=True)
    centers = n_centers if n_centers is not None else max(50, min(200, work.n_obs // 10))
    learn_monocle3_graph(work, reduction=embedding, partitions='monocle3_partitions',
                         clusters='monocle3_clusters', n_centers=int(centers),
                         random_seed=random_seed, inplace=True)
    labels = work.obs[cell_type_column]
    root_ids = None
    if wanted is not None:
        present = set(work.obs_names)
        root_cells = []
        seen = set()
        for cell in wanted:
            if cell in present and cell not in seen:
                root_cells.append(cell)
                seen.add(cell)
        if not root_cells:
            raise ValueError('No requested root_cell_ids are present in cds.')
        root_label = None
        root_source = 'root_cell_ids'
        root_ids = root_cells
    elif root_cell_type_label is not None:
        mask = labels.eq(root_cell_type_label)
        if not mask.any():
            raise ValueError(f'root_cell_type_label not found in obs: {root_cell_type_label}')
        root_cells = list(work.obs_names[mask.to_numpy()])
        root_label = root_cell_type_label
        root_source = 'root_cell_type_label'
    else:
        counts = labels.value_counts()
        if counts.empty:
            raise ValueError('cell_type_column has no nonmissing labels for the default root')
        top = counts[counts == counts.max()]
        root_label = sorted(top.index, key=lambda value: str(value))[0]
        warnings.warn('No root specified; using the most frequent cell type as the Monocle3 '
                      f'root: {root_label}. Set root_cell_type_label or root_cell_ids explicitly.',
                      UserWarning, stacklevel=2)
        root_cells = list(work.obs_names[labels.eq(root_label).to_numpy()])
        root_source = 'most_frequent_cell_type'
    previous_pseudotime = default_pseudotime(work)
    order_monocle3_cells(work, root_cells=root_cells, inplace=True)
    if work.obs['monocle3_pseudotime'].isna().all():
        raise ValueError('Pseudotime calculation failed.')
    table = run_monocle3_graph_test(work, source=source, reduction=embedding,
                                    neighbor_graph='principal_graph', k=graph_test_k)
    ordering_genes = list(table.index[table['fdr'] < adjusted_p_value_cutoff])
    if not add_pseudotime:
        del work.obs['monocle3_pseudotime']
        # The column is gone: restore the earlier pseudotime record, if any.
        record_pseudotime(work, None if previous_pseudotime == 'monocle3_pseudotime'
                          else previous_pseudotime)
    work.uns['monocle3_trajectory'] = {
        'graph_test': table,
        'ordering_genes': ordering_genes,
        'parameters': dict(source=source, cell_type_column=cell_type_column,
                           root_source=root_source, root_cell_type_label=root_label,
                           root_cell_ids=root_ids, embedding=embedding,
                           umap_coordinates_file=umap_coordinates_file, n_dims=n_dims,
                           n_centers=int(centers), n_neighbors=n_neighbors, k=k,
                           resolution=resolution, graph_test_k=graph_test_k,
                           adjusted_p_value_cutoff=adjusted_p_value_cutoff,
                           gene_filter=gene_filter, random_seed=random_seed),
        'schema_version': '1.0'}
    return _return(data, work, inplace)


@single_threaded
def plot_monocle3_graph(graph, ordering=None):
    """Minimal plotnine graph display on the first two supplied dimensions.

    ``graph`` is the learn_monocle3_graph dict (or ``uns['monocle3_graph']``);
    ``ordering`` the order_monocle3_cells dict. For the R ``plot_cells``
    parity plot use ``monocle_trajectory_plotting.plot_monocle3_trajectory``.

    Parameters
    ----------
    graph : required
        Graph dict from ``learn_monocle3_graph`` (or ``uns['monocle3_graph']``); needs at least two
        dimensions.
    ordering : default None
        Optional dict from ``order_monocle3_cells``; if given, points are colored by pseudotime
        (non-finite values shown as missing).

    Returns
    -------
    plotnine ``ggplot`` object.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_trajectory import plot_monocle3_graph
    >>> fig = plot_monocle3_graph(graph, ordering=ordering)
    """
    from plotnine import ggplot, aes, geom_point, geom_segment, theme_bw
    if graph['embedding'].shape[1] < 2: raise ValueError('plot requires two dimensions')
    x = graph['embedding'].iloc[:, :2].copy(); x.columns = ['x', 'y']
    nodes = graph['nodes'].iloc[:, :2]
    edges = graph['edges'].copy()
    for col, endpoint, dim in [('x', 'source', 0), ('y', 'source', 1),
                               ('xend', 'target', 0), ('yend', 'target', 1)]:
        edges[col] = edges[endpoint].map(nodes.iloc[:, dim])
    p = ggplot(x, aes('x', 'y'))
    if ordering is not None:
        values = ordering['pseudotime'].reindex(x.index)['Pseudotime']
        x['Pseudotime'] = values.where(np.isfinite(values))
        p = ggplot(x, aes('x', 'y', color='Pseudotime'))
    return (p + geom_point() + geom_segment(data=edges,
        mapping=aes(x='x', y='y', xend='xend', yend='yend'), inherit_aes=False) + theme_bw())
