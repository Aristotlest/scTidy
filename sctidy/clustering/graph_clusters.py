"""Graph clustering on a neighbors graph: Scanpy Leiden/Louvain and the ``find_clusters`` route.

``find_clusters(route='scanpy')`` runs Scanpy Leiden or Louvain on a neighbors graph from
``build_neighbors``; ``route='seurat'`` runs Seurat ``FindClusters`` (``snn_clusters``).
"""
from collections.abc import Sequence
import contextlib
import importlib.util
import numbers
import warnings
import anndata as ad
import numpy as np
import pandas as pd
from sctidy.core.single_cell import _writable
from sctidy._utils.checks import _bool_flag as _bool, _positive_int, _positive_real, _require_backend
from sctidy.core._adata_utils import _warn_downstream
from sctidy.core._api_utils import accepts_sctidy_object, single_cell_only, cluster_column
from sctidy.core._api_utils import cluster_collision_error, graph_reduction
from sctidy.core._threads import single_threaded
from sctidy.core import _workflow
from sctidy.core import _registry
from sctidy.core._idents import identity_values, record_idents
from sctidy._utils.typing import Data
from sctidy.pp.dimensionality import _RESERVED, _conflict, _finish, _graphs, _route, _route_only, _start


#: cluster_method -> (operation, flavor, implementation) of the scTidy scanpy route.
#: 'leiden'/'louvain' are the igraph defaults of scTidy; the '_leidenalg' and
#: '_vtraag' methods are the default flavors of scanpy ``tl.leiden``/``tl.louvain``.
CLUSTER_METHODS = {
    'leiden': ('cluster_leiden', 'igraph', 'igraph community_leiden'),
    'leiden_leidenalg': ('cluster_leiden', 'leidenalg', 'leidenalg RBConfigurationVertexPartition'),
    'louvain': ('cluster_louvain', 'igraph', 'igraph community_multilevel'),
    'louvain_vtraag': ('cluster_louvain', 'vtraag', 'louvain (vtraag) RBConfigurationVertexPartition'),
}


#: (operation, flavor) -> cluster_method.
_FLAVOR_METHODS = {(op, flavor): name for name, (op, flavor, _) in CLUSTER_METHODS.items()}


#: leidenalg and louvain take a C int seed.
_C_SEED_MAX = 2**31 - 1


@single_threaded
@accepts_sctidy_object
@single_cell_only
def _cluster_scanpy_resolutions(data, *, neighbors_key, resolutions, cluster_method='leiden',
                                cluster_prefix=None, random_seed=0,
                                overwrite=False, inplace=False):
    """Run the same Leiden (or Louvain) adapter at several explicit resolutions, no overwrite.

    ``cluster_method='leiden'`` (default) uses :func:`_cluster_leiden` (igraph),
    ``'leiden_leidenalg'`` ``_cluster_leiden(flavor='leidenalg')``, ``'louvain'``
    :func:`_cluster_louvain` (igraph multilevel Louvain) and ``'louvain_vtraag'``
    ``_cluster_louvain(flavor='vtraag')``; see ``CLUSTER_METHODS``.
    Every column is named ``scanpy_{cluster_method}_res_<r>`` (for example
    ``scanpy_leiden_res_0_4``; ``r`` from ``_api_utils.format_resolution``);
    an optional ``cluster_prefix`` is prepended (``'sub'`` ->
    ``sub_scanpy_leiden_res_0_4``).
    The graph is never rebuilt and no resolution is renamed or silently reused.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object.
    neighbors_key : required
        Existing neighbors graph key.
    resolutions : required
        Nonempty sequence of unique, finite, positive numbers.
    cluster_method : default 'leiden'
        ``'leiden'`` (igraph), ``'leiden_leidenalg'`` (``cluster_leiden(flavor='leidenalg')``),
        ``'louvain'`` (igraph multilevel) or ``'louvain_vtraag'``
        (``cluster_louvain(flavor='vtraag')``).
    cluster_prefix : default None
        Optional nonblank prefix without whitespace prepended to each column name (``'sub'`` gives
        ``sub_scanpy_leiden_res_0_4``).
    random_seed : default 0
        Integer seed in [0, 2**32-1] ([0, 2**31-1] for the leidenalg and vtraag methods), shared by
        all resolutions.
    overwrite : default False
        Allow replacing existing cluster columns.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    Object of the input type with one categorical obs column per resolution; the run is recorded
    under ``uns['sctidy']['dimensionality']['leiden_multiresolution']``.

    Examples
    --------
    >>> from sctidy.clustering.graph_clusters import find_clusters
    >>> adata = find_clusters(adata, route='scanpy', resolutions=[0.4, 0.8, 1.2])
    """
    _bool(inplace, 'inplace')
    copy = not inplace
    if not isinstance(data, ad.AnnData):
        raise TypeError('data must be a native AnnData')
    _bool(overwrite, 'overwrite')
    _bool(copy, 'copy')
    _writable(data, copy)
    seed = _positive_int(random_seed, 'random_seed', minimum=0, maximum=2**32 - 1)
    if not isinstance(cluster_method, str) or cluster_method not in CLUSTER_METHODS:
        raise ValueError(f"cluster_method must be one of {sorted(CLUSTER_METHODS)}")
    operation, flavor, _ = CLUSTER_METHODS[cluster_method]
    _c_seed(seed, flavor, 'leidenalg' if operation == 'cluster_leiden' else 'vtraag')
    if cluster_prefix is not None and (not isinstance(cluster_prefix, str) or not cluster_prefix.strip()
                                       or any(c.isspace() for c in cluster_prefix)):
        raise ValueError('cluster_prefix must be None or nonblank without whitespace')
    if isinstance(resolutions, (str, bytes)) or not isinstance(resolutions, Sequence):
        raise TypeError('resolutions must be a nonempty sequence of positive numbers')
    values = []
    for value in resolutions:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) \
                or not np.isfinite(value) or value <= 0:
            raise ValueError('resolutions must contain finite positive non-bool numbers')
        values.append(float(value))
    if not values or len(set(values)) != len(values):
        raise ValueError('resolutions must be nonempty and unique')
    keys = [cluster_column('scanpy', cluster_method, value, prefix=cluster_prefix) for value in values]
    # Resolutions equal to 12 significant digits stay rejected (pre-2026-11-25 rule).
    if len(set(keys)) != len(keys) or len({format(v, '.12g') for v in values}) != len(values):
        raise ValueError('formatted resolution names collide')
    for key in keys:
        if not key.strip() or any(c.isspace() for c in key) or key in _RESERVED:
            raise ValueError(f'invalid or reserved output key: {key!r}')
        if not overwrite and key in data.obs:
            raise cluster_collision_error(data, key, graph_key=neighbors_key,
                                          use_rep=graph_reduction(data, neighbors_key),
                                          prefix=cluster_prefix)
        if not overwrite and key in data.uns:
            raise ValueError('existing output family requires overwrite=True')
    _require_backend('scanpy', 'igraph')
    if flavor == 'leidenalg':
        _require_backend('leidenalg')
    elif flavor == 'vtraag':
        _flavor_backend('vtraag')
        import louvain  # noqa: F401  (imported above under the shim; names it for the history)
    from sctidy.core.single_cell import _detach_target_metadata, _shared_copy
    working = _shared_copy(data)         # the runners write obs and uns only
    _detach_target_metadata(working)
    runner = _cluster_leiden if operation == 'cluster_leiden' else _cluster_louvain
    for value, key in zip(values, keys):
        runner(working, neighbors_key=neighbors_key, key_added=key,
               resolution=value, random_seed=seed, flavor=flavor, overwrite=overwrite,
               inplace=True)
    workflow = dict(_registry.section(working, _registry.DIMENSIONALITY))
    workflow['leiden_multiresolution'] = dict(
        neighbors_key=neighbors_key, cluster_method=cluster_method,
        cluster_prefix='unset' if cluster_prefix is None else cluster_prefix,
        random_state=seed, resolutions=values, keys=keys, n_resolutions=len(values))
    _registry.set_field(working, _registry.DIMENSIONALITY, workflow)
    if copy:
        result = working
    else:
        obs = data.obs.copy(deep=True)
        for key in keys:
            obs[key] = working.obs[key]
        data.obs = obs
        data.uns = working.uns
        result = data
    return result


def _cluster_flavor(operation, flavor):
    """cluster_method name of ``flavor`` for ``operation`` (cluster_leiden/cluster_louvain)."""
    flavors = [f for op, f in _FLAVOR_METHODS if op == operation]
    if not isinstance(flavor, str) or (operation, flavor) not in _FLAVOR_METHODS:
        raise ValueError(f'flavor must be one of {flavors}, not {flavor!r}')
    return _FLAVOR_METHODS[operation, flavor]


def _c_seed(seed, flavor, c_flavor):
    if flavor == c_flavor and seed > _C_SEED_MAX:
        raise ValueError(f"random_seed must be at most 2**31-1 for flavor={c_flavor!r}")


def _flavor_backend(flavor):
    """Import the extra backend of a clustering flavor (leidenalg / louvain) or raise."""
    if flavor == 'leidenalg':
        _require_backend('leidenalg')
    elif flavor == 'vtraag':
        with _pkg_resources_shim(), warnings.catch_warnings():
            # louvain 0.8.2 announces it is superseded by leidenalg on import.
            warnings.filterwarnings('ignore', message='This package has been superseded',
                                    category=DeprecationWarning)
            try:
                import louvain  # noqa: F401  (scanpy imports it again from sys.modules)
            except ImportError as exc:
                raise ImportError("flavor='vtraag' requires louvain; no installation or fallback "
                                  'performed') from exc


@contextlib.contextmanager
def _pkg_resources_shim():
    """Minimal ``pkg_resources`` while importing louvain 0.8.2 (setuptools >= 81 has none).

    louvain only calls ``get_distribution(__name__).version``; the stand-in
    answers from ``importlib.metadata`` and is removed again afterwards.
    """
    import sys
    import types
    from importlib import metadata
    if 'louvain' in sys.modules or importlib.util.find_spec('pkg_resources') is not None:
        yield
        return

    class DistributionNotFound(Exception):
        pass

    def get_distribution(name):
        try:
            return types.SimpleNamespace(version=metadata.version(name))
        except metadata.PackageNotFoundError as exc:
            raise DistributionNotFound(name) from exc

    shim = types.ModuleType('pkg_resources')
    shim.get_distribution, shim.DistributionNotFound = get_distribution, DistributionNotFound
    sys.modules['pkg_resources'] = shim
    try:
        yield
    finally:
        if sys.modules.get('pkg_resources') is shim:
            del sys.modules['pkg_resources']


def _cluster_output(data, key_added, labels, method):
    if (not labels.index.equals(data.obs_names) or labels.isna().any()
            or not isinstance(labels.dtype, pd.CategoricalDtype)
            or any(not isinstance(v, str) for v in labels.cat.categories)):
        raise ValueError(f'native {method} must return aligned nonmissing string categorical labels')


@single_threaded
@accepts_sctidy_object
@single_cell_only
def _cluster_leiden(data, *, neighbors_key, key_added=None, resolution=1.0,
                    random_seed=0, flavor='igraph', overwrite=False, inplace=False):
    """Scanpy ``tl.leiden`` partition (igraph or leidenalg flavor); no biological annotation.

    ``flavor='igraph'`` (default) is scanpy's igraph flavor: weighted undirected
    ``community_leiden`` (modularity, ``n_iterations=2``). ``flavor='leidenalg'``
    is scanpy's own default flavor: leidenalg ``RBConfigurationVertexPartition``
    on the weighted directed connectivity graph, iterated until no improvement
    (``n_iterations=-1``); its seed must be at most 2**31-1.

    ``key_added=None`` names the column ``scanpy_leiden_res_<r>`` (resolution
    1.0 -> ``scanpy_leiden_res_1_0``), or ``scanpy_leiden_leidenalg_res_<r>``
    for ``flavor='leidenalg'``; an explicit ``key_added`` is used
    verbatim. ``uns[key_added]['params']`` and
    ``uns['sctidy']['cluster_columns'][key_added]`` record source 'scanpy',
    algorithm 'leiden', implementation, neighbors key, graph type, ``use_rep``
    (obsm key the graph was built on, None if unknown), resolution and seed.
    Leiden is the default of the scTidy scanpy route; Seurat ``FindClusters``
    defaults to Louvain (``find_clusters(route='seurat', cluster_method='louvain')``,
    the ``'seurat_default'`` workflow).

    Parameters
    ----------
    data : required
        AnnData or sctidy_object.
    neighbors_key : required
        Existing neighbors graph key.
    key_added : default None
        Output obs column; ``None`` gives ``scanpy_leiden_res_<r>`` (resolution 1.0 gives
        ``scanpy_leiden_res_1_0``).
    resolution : default 1.0
        Positive real.
    random_seed : default 0
        Integer seed in [0, 2**32-1] ([0, 2**31-1] for ``flavor='leidenalg'``).
    flavor : default 'igraph'
        ``'igraph'`` (weighted undirected igraph Leiden) or ``'leidenalg'`` (scanpy's default
        flavor; needs leidenalg, in the ``scanpy`` extra).
    overwrite : default False
        Allow replacing an existing column.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    Object of the input type with a categorical cluster column, ``uns[key_added]['params']`` and a
    record in ``uns['sctidy']['cluster_columns']``.

    Examples
    --------
    >>> from sctidy.clustering.graph_clusters import find_clusters
    >>> adata = find_clusters(adata, route='scanpy', resolutions=0.8)
    """
    _bool(inplace, 'inplace')
    copy = not inplace
    method = _cluster_flavor('cluster_leiden', flavor)
    if key_added is None:
        key_added = cluster_column('scanpy', method, _positive_real(resolution, 'resolution'))
    seed = _start(data, 'cluster_leiden', key_added, random_seed, overwrite, copy)
    _c_seed(seed, flavor, 'leidenalg')
    resolution = _positive_real(resolution, 'resolution')
    _conflict(data, [('obs', key_added), ('uns', key_added)], overwrite)
    if flavor == 'igraph':
        sc, _ = _require_backend('scanpy', 'igraph')
        options = dict(directed=False, use_weights=True, n_iterations=2)
    else:
        sc, _, _ = _require_backend('scanpy', 'igraph', 'leidenalg')
        options = dict(directed=True, use_weights=True, n_iterations=-1)
    temp = _graphs(data, neighbors_key)
    with warnings.catch_warnings():
        # scanpy announces a future igraph default for the leidenalg flavor.
        warnings.filterwarnings('ignore', message='In the future, the default backend for leiden',
                                category=FutureWarning)
        sc.tl.leiden(temp, neighbors_key=neighbors_key, key_added=key_added,
                     resolution=resolution, random_state=seed, flavor=flavor, **options)
    labels = temp.obs[key_added]
    _cluster_output(data, key_added, labels, 'Leiden')
    config = dict(neighbors_key=neighbors_key, key_added=key_added, resolution=resolution,
                  random_state=seed, flavor=flavor, **options,
                  source='scanpy', algorithm=method, implementation=CLUSTER_METHODS[method][2])
    if flavor == 'leidenalg':
        config['partition_type'] = 'RBConfigurationVertexPartition'
    _warn_downstream(data, change='partition', key=key_added,
                     exclude=[('obs', key_added), ('uns', key_added)])
    return _finish(data, 'cluster_leiden', key_added, config, temp.uns[key_added], [('obs', key_added, labels.copy())], copy)


@single_threaded
@accepts_sctidy_object
@single_cell_only
def _cluster_louvain(data, *, neighbors_key, key_added=None, resolution=1.0,
                     random_seed=0, flavor='igraph', overwrite=False, inplace=False):
    """Louvain partition (igraph multilevel or scanpy vtraag flavor); no biological annotation.

    ``flavor='vtraag'`` runs scanpy ``tl.louvain(flavor='vtraag')`` with its
    defaults: the ``louvain`` package of Traag (``RBConfigurationVertexPartition``
    with ``resolution``) on the directed, unweighted connectivity graph; its
    seed must be at most 2**31-1 and the column is
    ``scanpy_louvain_vtraag_res_<r>``. The rest of this paragraph is the
    default ``flavor='igraph'``. The partition is igraph ``Graph.community_multilevel(weights, resolution)``
    (Blondel et al. multilevel Louvain) on the same undirected weighted
    connectivity graph that :func:`_cluster_leiden` uses, with igraph's random
    generator seeded by ``random_seed`` (deterministic; single-threaded). It is
    not the vtraag ``louvain`` package used by scanpy's default
    ``tl.louvain(flavor='vtraag')``, and labels may differ from that flavor;
    scanpy's own ``flavor='igraph'`` ignores ``resolution`` and the seed,
    which are honoured here.

    ``key_added=None`` names the column ``scanpy_louvain_res_<r>``; an
    explicit ``key_added`` is used verbatim. Records mirror :func:`_cluster_leiden`
    (algorithm 'louvain', implementation 'igraph community_multilevel').

    Parameters
    ----------
    data : required
        AnnData or sctidy_object.
    neighbors_key : required
        Existing neighbors graph key.
    key_added : default None
        Output obs column; ``None`` gives ``scanpy_louvain_res_<r>``.
    resolution : default 1.0
        Positive real.
    random_seed : default 0
        Integer seed in [0, 2**32-1] ([0, 2**31-1] for ``flavor='vtraag'``).
    flavor : default 'igraph'
        ``'igraph'`` (weighted undirected igraph multilevel Louvain, resolution and seed honoured)
        or ``'vtraag'`` (scanpy's default flavor; needs the ``louvain`` package, in the ``scanpy``
        extra).
    overwrite : default False
        Allow replacing an existing column.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    Object of the input type with a categorical cluster column and its records, as for
    ``cluster_leiden``.

    Examples
    --------
    >>> from sctidy.clustering.graph_clusters import find_clusters
    >>> adata = find_clusters(adata, route='scanpy', cluster_method='louvain', resolutions=0.8)
    """
    _bool(inplace, 'inplace')
    copy = not inplace
    method = _cluster_flavor('cluster_louvain', flavor)
    if key_added is None:
        key_added = cluster_column('scanpy', method, _positive_real(resolution, 'resolution'))
    seed = _start(data, 'cluster_louvain', key_added, random_seed, overwrite, copy)
    _c_seed(seed, flavor, 'vtraag')
    resolution = _positive_real(resolution, 'resolution')
    _conflict(data, [('obs', key_added), ('uns', key_added)], overwrite)
    sc, _ = _require_backend('scanpy', 'igraph')
    if flavor == 'vtraag':
        _flavor_backend('vtraag')
        import louvain  # noqa: F401  (imported above under the shim; names it for the history)
        temp = _graphs(data, neighbors_key)
        sc.tl.louvain(temp, resolution=resolution, random_state=seed, key_added=key_added,
                      flavor='vtraag', directed=True, use_weights=False, neighbors_key=neighbors_key)
        labels = temp.obs[key_added]
        _cluster_output(data, key_added, labels, 'Louvain')
        config = dict(neighbors_key=neighbors_key, key_added=key_added, resolution=resolution,
                      random_state=seed, flavor='vtraag', directed=True, use_weights=False,
                      partition_type='RBConfigurationVertexPartition',
                      source='scanpy', algorithm=method, implementation=CLUSTER_METHODS[method][2])
        _warn_downstream(data, change='partition', key=key_added,
                         exclude=[('obs', key_added), ('uns', key_added)])
        return _finish(data, 'cluster_louvain', key_added, config, temp.uns[key_added],
                       [('obs', key_added, labels.copy())], copy)
    from natsort import natsorted
    from scanpy._utils import get_igraph_from_adjacency
    from scanpy._utils.random import set_igraph_random_state
    temp = _graphs(data, neighbors_key)
    adjacency = temp.obsp[temp.uns[neighbors_key]['connectivities_key']]
    graph = get_igraph_from_adjacency(adjacency, directed=False)
    weights = np.asarray(graph.es['weight'], dtype=np.float64)
    with set_igraph_random_state(seed):
        part = graph.community_multilevel(weights=weights, resolution=resolution)
    groups = np.asarray(part.membership)
    labels = pd.Series(pd.Categorical(groups.astype('U'),
                                      categories=natsorted(map(str, np.unique(groups)))),
                       index=data.obs_names, name=key_added)
    _cluster_output(data, key_added, labels, 'Louvain')
    config = dict(neighbors_key=neighbors_key, key_added=key_added, resolution=resolution,
                  random_state=seed, flavor='igraph_multilevel', directed=False, use_weights=True,
                  source='scanpy', algorithm='louvain', implementation=CLUSTER_METHODS['louvain'][2])
    _warn_downstream(data, change='partition', key=key_added,
                     exclude=[('obs', key_added), ('uns', key_added)])
    native = {'params': {'resolution': resolution, 'random_state': seed}}
    return _finish(data, 'cluster_louvain', key_added, config, native, [('obs', key_added, labels)], copy)


#: method -> (default cluster_method, default graph_key, default resolution) of find_clusters;
#: the Seurat cluster_method comes from the workflow profile (_workflow.seurat_clustering).
_CLUSTER_DEFAULTS = {'scanpy': ('leiden', 'neighbors', 1.0), 'seurat': (None, 'snn', 0.8)}


@single_threaded
def find_clusters(data: Data, *, route=None, cluster_method=None, graph_key=None, resolutions=None,
                  random_seed=0, cluster_prefix=None, modularity_function=None, n_start=None,
                  n_iter=None, group_singletons=None, leiden_method=None, overwrite=False,
                  inplace=False) -> Data:
    """Graph clustering at one or more resolutions, Scanpy or Seurat route; no annotation.

    ``route='scanpy'`` runs the Scanpy partition on a ``build_neighbors(route='scanpy')``
    graph: ``cluster_method`` ``'leiden'`` (default; igraph ``community_leiden``,
    weighted undirected, 2 iterations), ``'leiden_leidenalg'`` (Scanpy's default
    ``tl.leiden`` flavor: leidenalg ``RBConfigurationVertexPartition``),
    ``'louvain'`` (igraph multilevel Louvain with resolution and seed honoured) or
    ``'louvain_vtraag'`` (Scanpy's default ``tl.louvain`` flavor, louvain package).
    ``route='seurat'`` is a port of Seurat ``FindClusters`` on a
    ``build_neighbors(route='seurat')`` SNN graph: ``cluster_method`` ``'louvain'``
    (algorithm 1), ``'louvain_mlr'`` (2), ``'slm'`` (3) — an exact port of
    Seurat's ModularityOptimizer, labels equal Seurat's for the same graph and
    seed — or ``'leiden'`` (4, Seurat ``RunLeiden``), followed by ``GroupSingletons``.
    Seurat Leiden with ``leiden_method='igraph'`` runs igraph
    ``cluster_leiden`` on the weighted undirected SNN graph, replaying R's random
    stream, so labels equal Seurat ``FindClusters(algorithm = 4, leiden_method =
    "igraph")`` for the same graph and seed; ``'leidenbase'`` (Seurat's own default)
    runs leidenalg on the directed, unweighted graph.

    One categorical obs column per resolution, named
    ``[<cluster_prefix>_]<method>_<cluster_method>_res_<r>`` (``r`` from
    ``_api_utils.format_resolution``: 0.8 -> ``seurat_louvain_res_0_8``); Seurat
    Leiden with ``leiden_method='igraph'`` gives ``seurat_leiden_igraph_res_<r>``. An
    existing column of the same name raises unless ``overwrite=True``. A Seurat
    graph not recorded as SNN by ``build_neighbors`` (for example its ``_nn`` kNN
    graph) is clustered as given with a warning. Arguments of one route only
    raise for the other route. The last column becomes the active identity
    (``uns['sctidy']['defaults']['idents']``, Seurat ``FindClusters``), read by
    grouping parameters left ``None``.

    Arguments left ``None`` follow the object's workflow (``set_workflow``):
    ``'sctidy'`` (default) uses the Seurat route with ``cluster_method='leiden'``,
    ``leiden_method='igraph'``; ``'seurat_default'`` the Seurat route with
    ``'louvain'`` (Seurat's ``FindClusters`` defaults; ``'leiden'`` then uses
    ``'leidenbase'``); ``'scanpy_default'`` the Scanpy route.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object.
    route : default None
        ``'seurat'`` or ``'scanpy'``; ``None`` follows the object's workflow (``set_workflow``):
        ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
    cluster_method : default None
        Algorithm of the route: ``'scanpy'`` takes ``'leiden'`` (``None``; igraph),
        ``'leiden_leidenalg'``, ``'louvain'`` (igraph multilevel) or ``'louvain_vtraag'``;
        ``'seurat'`` takes ``'louvain'`` (algorithm 1; ``None`` under the ``'seurat_default'``
        workflow), ``'louvain_mlr'`` (2), ``'slm'`` (3) or ``'leiden'`` (4; ``None`` under the
        other workflows). Leidenalg-based methods need leidenalg and ``'louvain_vtraag'`` needs
        louvain (both in the ``scanpy`` extra).
    graph_key : default None
        Graph to cluster: a Scanpy neighbors key (``'scanpy'``) or an ``obsp`` graph (``'seurat'``;
        only the strict lower triangle is read, as Seurat); ``None`` uses ``'neighbors'`` or
        ``'snn'``.
    resolutions : default None
        Positive number or nonempty sequence of unique positive numbers; ``None`` uses 1.0
        (``'scanpy'``, ``tl.leiden``) or 0.8 (``'seurat'``, ``FindClusters``).
    random_seed : default 0
        Integer seed shared by all resolutions: [0, 2**32-1] for ``'scanpy'`` ([0, 2**31-1] for
        ``'leiden_leidenalg'``/``'louvain_vtraag'``), a signed 32-bit integer for ``'seurat'``
        (Seurat ``random.seed``).
    cluster_prefix : default None
        Optional nonblank prefix without whitespace prepended to each column name.
    modularity_function : default None
        ``route='seurat'`` algorithms 1-3 only: ``1`` standard (``None``) or ``2`` alternative
        modularity (resolution <= 1).
    n_start : default None
        ``route='seurat'`` only: random starts (Seurat ``n.start``); ``None`` uses 10.
    n_iter : default None
        ``route='seurat'`` only: iterations per start (Seurat ``n.iter``); ``None`` uses 10.
    group_singletons : default None
        ``route='seurat'`` only: merge single-cell clusters into the most connected cluster
        (``None``, Seurat default) or, if False, label them ``'singleton'``.
    leiden_method : default None
        ``route='seurat'``, ``cluster_method='leiden'`` only (Seurat ``leiden_method``):
        ``'igraph'`` (weighted SNN, needs igraph) or ``'leidenbase'`` (Seurat's default;
        unweighted, needs leidenalg); ``None`` uses ``'leidenbase'`` under the ``'seurat_default'``
        workflow and ``'igraph'`` otherwise.
    overwrite : default False
        Allow replacing existing columns with the same name.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    Object of the input type with the label columns, per-column records in
    ``uns['sctidy']['cluster_columns']`` and a call record under
    ``uns['sctidy']['dimensionality']['leiden_multiresolution']`` (``'scanpy'``) or
    ``uns['sctidy']['snn_clustering']['find_snn_clusters']`` (``'seurat'``); the last column is the
    active identity.

    Examples
    --------
    >>> from sctidy.clustering.graph_clusters import find_clusters
    >>> adata = find_clusters(adata, route='seurat', resolutions=[0.5, 0.8])
    """
    method = _route(_workflow.route(data, route), 'find_clusters')
    default_method, default_graph, default_resolution = _CLUSTER_DEFAULTS[method]
    if method == 'scanpy':
        cluster_method = default_method if cluster_method is None else cluster_method
    else:
        if leiden_method is not None and cluster_method is not None and cluster_method != 'leiden':
            raise ValueError("find_clusters: leiden_method applies to cluster_method='leiden' only")
        cluster_method, leiden_method = _workflow.seurat_clustering(data, cluster_method, leiden_method)
    graph_key = default_graph if graph_key is None else graph_key
    resolutions = default_resolution if resolutions is None else resolutions
    if method == 'scanpy':
        _route_only('find_clusters', 'seurat', modularity_function=modularity_function,
                    n_start=n_start, n_iter=n_iter, group_singletons=group_singletons,
                    leiden_method=leiden_method)
        if isinstance(resolutions, numbers.Real) and not isinstance(resolutions, (bool, np.bool_)):
            resolutions = [resolutions]
        result = _cluster_scanpy_resolutions(data, neighbors_key=graph_key, resolutions=resolutions,
                                             cluster_method=cluster_method,
                                             cluster_prefix=cluster_prefix, random_seed=random_seed,
                                             overwrite=overwrite, inplace=inplace)
        return _last_column_idents(result, 'scanpy')
    from sctidy.clustering.snn_clusters import _find_snn_clusters
    from sctidy.core._api_utils import SEURAT_CLUSTER_ALGORITHMS
    algorithms = {name: number for number, name in SEURAT_CLUSTER_ALGORITHMS.items()}
    if not isinstance(cluster_method, str) or cluster_method not in algorithms:
        raise ValueError(f"find_clusters: route='seurat' cluster_method must be one of "
                         f"{list(algorithms)}, not {cluster_method!r}")
    if leiden_method is not None and cluster_method != 'leiden':
        raise ValueError("find_clusters: leiden_method applies to cluster_method='leiden' only")
    result = _find_snn_clusters(
        data, graph_key=graph_key, resolutions=resolutions,
        algorithm=algorithms[cluster_method],
        modularity_function=1 if modularity_function is None else modularity_function,
        n_start=10 if n_start is None else n_start, n_iter=10 if n_iter is None else n_iter,
        random_seed=random_seed,
        group_singletons=True if group_singletons is None else group_singletons,
        leiden_method='leidenbase' if leiden_method is None else leiden_method,
        cluster_prefix=cluster_prefix, overwrite=overwrite, inplace=inplace)
    return _last_column_idents(result, 'seurat')


def _last_column_idents(result, method):
    """Make the last resolution column the active identity (Seurat ``FindClusters``)."""
    adata = getattr(result, '_adata', result)
    if method == 'seurat':
        column = _registry.section(adata, _registry.SNN_CLUSTERING)['find_snn_clusters']['columns'][-1]
    else:
        column = _registry.section(adata, _registry.DIMENSIONALITY)['leiden_multiresolution']['keys'][-1]
    record_idents(adata, column, identity_values(adata.obs, column))
    return result
