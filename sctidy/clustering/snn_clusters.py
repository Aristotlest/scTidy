"""Seurat-compatible clustering of an SNN graph (FindClusters).

``_find_snn_clusters`` (public as ``find_clusters(route='seurat')``) mirrors
Seurat ``FindClusters`` for algorithms 1 (Louvain), 2 (Louvain with multilevel refinement) and 3 (SLM): an exact port of
Seurat's C++ ModularityOptimizer (Java ``Random`` stream, visiting order, tie
rules, ``n_start`` random starts, ``n_iter`` iterations, clusters renumbered by
decreasing size) followed by ``GroupSingletons``. Given the same SNN graph and
``random_seed`` the labels equal Seurat's. Algorithm 4 (Leiden) follows Seurat
``RunLeiden`` with its default ``leiden_method='leidenbase'``: the SNN graph as a
directed, unweighted igraph graph, ``RBConfigurationVertexPartition`` optimised
with leidenalg (the code leidenbase wraps), labels from 1, then
``GroupSingletons``; labels equal Seurat 6.0.1 on the oracle fixture. With
``leiden_method='igraph'`` it follows Seurat's igraph ``cluster_leiden`` on the
weighted undirected SNN graph, replaying R's random stream through python-igraph,
so labels equal Seurat's for the same graph and seed.
"""
from collections.abc import Sequence
import numbers
import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy._kernels import seurat_louvain as _core
from sctidy._utils.checks import _integral_at_least as _int
from sctidy._utils.checks import _python_bool as _bool
from sctidy.core._adata_utils import _object
from sctidy.core import _registry
from sctidy.core._api_utils import single_cell_only, cluster_column, cluster_collision_error
from sctidy.core._api_utils import record_cluster_columns, SEURAT_CLUSTER_ALGORITHMS
from sctidy.core._api_utils import graph_reduction, snn_graph_type
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.pp.snn_graph import _finish, _key, _record, _target


def _resolutions(values):
    if isinstance(values, numbers.Real) and not isinstance(values, (bool, np.bool_)):
        values = [values]
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
        raise ValueError('resolutions must be a positive number or a nonempty sequence')
    out = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) \
                or not np.isfinite(value) or value <= 0:
            raise ValueError('each resolution must be a finite positive number')
        out.append(float(value))
    if len(set(out)) != len(out):
        raise ValueError('resolutions must be unique')
    return out


@single_threaded
@single_cell_only
def _find_snn_clusters(data, *, graph_key='snn', resolutions=0.8, algorithm=1,
                      modularity_function=1, n_start=10, n_iter=10, random_seed=0,
                      group_singletons=True, cluster_prefix=None, leiden_method='leidenbase',
                      overwrite=False, inplace=False):
    """Seurat ``FindClusters`` (algorithms 1-4) on an SNN graph in ``obsp``.

    Parameters
    ----------
    graph_key : str
        SNN graph in ``obsp`` (``build_snn_graph`` output or any symmetric
        weighted graph; only the strict lower triangle is read, as Seurat).
        The graph type is taken from the ``build_snn_graph`` record (latest
        call): ``'snn'`` for its ``key_added`` graph, ``'nn'`` for its binary
        ``key_added + '_nn'`` kNN graph, otherwise ``'unknown'``. A type other
        than ``'snn'`` gives one UserWarning per call (labels and names are
        unchanged); the warning suggests a ``cluster_prefix`` that marks it.
    resolutions : float or sequence of float
        Seurat ``resolution`` (default 0.8); one obs column per value.
    algorithm : {1, 2, 3, 4}
        1 Louvain (Seurat ``FindClusters`` default), 2 Louvain with multilevel
        refinement, 3 SLM, 4 Leiden (Seurat default ``leiden_method='leidenbase'``:
        SNN weights are not used; ``modularity_function`` and ``n_start`` do not
        apply; needs leidenalg, in the ``scanpy`` extra).
    leiden_method : {'leidenbase', 'igraph'}
        Algorithm 4 only (Seurat ``leiden_method``). ``'leidenbase'`` (Seurat
        default) as above; ``'igraph'`` is Seurat's igraph ``cluster_leiden`` on
        the weighted undirected SNN graph (strict lower triangle, modularity
        objective, ``beta=0.01``, ``n_iter`` iterations), drawing R's random stream
        after ``set.seed(random_seed)`` (<= 0 becomes 1), so labels equal Seurat's
        for the same graph and seed; columns ``seurat_leiden_igraph_res_<r>``.
    modularity_function : {1, 2}
        1 standard, 2 alternative modularity (resolution <= 1).
    n_start, n_iter, random_seed : int
        Seurat ``n.start`` (10), ``n.iter`` (10), ``random.seed`` (0).
    group_singletons : bool
        Merge single-cell clusters into the most connected cluster (Seurat
        default) or label them ``'singleton'``.
    cluster_prefix : str, optional
        Optional extra prefix (default None). Columns are
        ``seurat_{algorithm}_res_{r}`` with algorithm ``louvain`` (1),
        ``louvain_mlr`` (2), ``slm`` (3) or ``leiden`` (4) and ``r`` from
        ``_api_utils.format_resolution`` (0.8 -> ``seurat_louvain_res_0_8``;
        Seurat ``RNA_snn_res.0.8``); a prefix is prepended
        (``cluster_prefix='harmony'`` -> ``harmony_seurat_louvain_res_0_8``).
        The graph key is not part of the name; it is recorded in uns. An
        existing column with the same name (for example the same algorithm and
        resolution on another graph) raises unless ``overwrite=True``.
        ``seurat_clusters`` is not written.
    data : required
        AnnData or sctidy_object.
    overwrite : default False
        Allow replacing existing columns with the same name.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    AnnData or sctidy_object with categorical label columns (levels in numeric
    order); record in ``uns['sctidy']['snn_clustering']['find_snn_clusters']``
    (latest call) and per column in ``uns['sctidy']['cluster_columns']``
    (source, algorithm, implementation, graph_key, graph_type, use_rep,
    resolution, random_seed).

    Examples
    --------
    >>> from sctidy.clustering.graph_clusters import find_clusters
    >>> adata = find_clusters(adata, route='seurat', resolutions=[0.5, 0.8], cluster_method='louvain')
    """
    _bool(overwrite, 'overwrite')
    _bool(group_singletons, 'group_singletons')
    adata, wrapped = _object(data, inplace)
    if not isinstance(graph_key, str) or graph_key not in adata.obsp:
        raise ValueError('graph_key must name an existing obsp graph')
    if algorithm not in (1, 2, 3, 4) or isinstance(algorithm, bool):
        raise ValueError('algorithm must be 1 (Louvain), 2 (multilevel refinement), 3 (SLM) '
                         'or 4 (Leiden)')
    if leiden_method not in ('leidenbase', 'igraph'):
        raise ValueError(f"leiden_method must be 'leidenbase' or 'igraph', not {leiden_method!r}")
    if algorithm == 4 and modularity_function != 1:
        raise ValueError('modularity_function applies to algorithms 1-3 only (Seurat RunLeiden '
                         'uses RBConfigurationVertexPartition)')
    if modularity_function not in (1, 2) or isinstance(modularity_function, bool):
        raise ValueError('modularity_function must be 1 or 2')
    values = _resolutions(resolutions)
    if modularity_function == 2 and max(values) > 1:
        raise ValueError('modularity_function=2 requires resolution <= 1')
    n_start = _int(n_start, 'n_start')
    n_iter = _int(n_iter, 'n_iter')
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, numbers.Integral) \
            or not -2**31 <= int(random_seed) < 2**31:
        raise ValueError('random_seed must be a 32-bit integer')
    prefix = None if cluster_prefix is None else _key(cluster_prefix, 'cluster_prefix')
    name = SEURAT_CLUSTER_ALGORITHMS[int(algorithm)]
    if algorithm == 4 and leiden_method == 'igraph':
        name = 'leiden_igraph'
    columns = [cluster_column('seurat', name, value, prefix=prefix) for value in values]
    if len(set(columns)) != len(columns):
        raise ValueError('formatted resolution column names collide')
    if not overwrite:
        for column in columns:
            if column in adata.obs:
                raise cluster_collision_error(adata, column, graph_key=graph_key,
                                              use_rep=graph_reduction(adata, graph_key), prefix=prefix)
    graph = sparse.csr_matrix(adata.obsp[graph_key], dtype=np.float64)
    if graph.shape != (adata.n_obs, adata.n_obs) or not np.isfinite(graph.data).all() \
            or (graph.data < 0).any():
        raise ValueError('graph must be a finite nonnegative cells x cells matrix')
    graph_type = snn_graph_type(adata, graph_key)
    # build_snn_graph keeps its latest call only; freeze the reduction per column.
    use_rep = graph_reduction(adata, graph_key)
    if graph_type != 'snn':
        if prefix is not None:
            hint = ''
        elif graph_type == 'unknown':
            hint = '; pass a cluster_prefix naming the graph type to mark the columns'
        else:
            hint = (f'; pass cluster_prefix={graph_type!r} to mark the columns '
                    f'(-> {cluster_column("seurat", name, values[0], prefix=graph_type)})')
        warnings.warn(f'find_clusters: graph_key {graph_key!r} has graph type {graph_type!r}, not '
                      f"the SNN graph recorded by build_neighbors(route='seurat'); it is "
                      f'clustered as given{hint}.',
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    igraph_leiden = algorithm == 4 and leiden_method == 'igraph'
    if algorithm == 4:
        from sctidy._utils.checks import _require_backend
        _require_backend(*(('igraph',) if igraph_leiden else ('igraph', 'leidenalg')))
    implementation = ('igraph_leiden_modularity_weighted' if igraph_leiden
                      else 'leidenalg_rbconfiguration_unweighted' if algorithm == 4
                      else 'seurat_modularity_optimizer')
    if igraph_leiden:
        leiden_graph, leiden_weights = _core.leiden_igraph_graph(graph)
    labels, details = {}, {}
    for value, column in zip(values, columns):
        if igraph_leiden:
            raw, modularity = _core.run_leiden_igraph(leiden_graph, leiden_weights,
                                                      resolution=value, n_iter=n_iter,
                                                      random_seed=int(random_seed))
        elif algorithm == 4:
            raw, modularity = _core.run_leiden(graph, resolution=value, n_iter=n_iter,
                                               random_seed=int(random_seed))
        else:
            raw, modularity = _core.run_modularity_clustering(
                graph, resolution=value, algorithm=int(algorithm),
                modularity_function=int(modularity_function), n_start=n_start, n_iter=n_iter,
                random_seed=int(random_seed))
        ids, n_single = _core.group_singletons(raw.astype(str), graph,
                                               group_singletons=group_singletons)
        levels = sorted(set(ids), key=lambda s: (s == 'singleton', int(s) if s.isdigit() else 0, s))
        labels[column] = pd.Categorical(ids, categories=levels)
        details[column] = dict(resolution=value, modularity=float(modularity),
                               n_clusters=len(levels), singletons=int(n_single))
    config = dict(graph_key=graph_key, algorithm=int(algorithm),
                  modularity_function=int(modularity_function), n_start=n_start, n_iter=n_iter,
                  random_seed=int(random_seed), group_singletons=group_singletons,
                  leiden_method=leiden_method if algorithm == 4 else 'not_applicable',
                  columns=columns, results=details, source='seurat', algorithm_name=name,
                  implementation=implementation,
                  cluster_prefix='unset' if prefix is None else prefix)
    uns = _record(adata, 'find_snn_clusters', config)
    entries = {}
    for column, value in zip(columns, values):
        entries[column] = dict(source='seurat', algorithm=name,
                               implementation=implementation,
                               function='find_snn_clusters', graph_key=graph_key,
                               graph_type=graph_type, use_rep=use_rep,
                               resolution=value, random_seed=int(random_seed),
                               modularity_function=int(modularity_function))
        if algorithm == 4:
            entries[column]['leiden_method'] = leiden_method
        if prefix is not None:
            entries[column]['prefix'] = prefix
    uns[_registry.ROOT] = record_cluster_columns(uns[_registry.ROOT], entries)
    target = _target(adata, inplace)
    for column, values_ in labels.items():
        target.obs[column] = pd.Categorical(values_, categories=values_.categories)
    target.uns = uns
    return _finish(data, target, wrapped, inplace)
