"""Transactional convenience workflow over the existing dimensionality adapters.

Private since 2026-12-09: the public one-step entry is
``sc_workflow.run_samples_clustering(route='scanpy')``, which calls ``_run_clustering``.
"""
from collections.abc import Sequence
from importlib.metadata import version
import numbers
import warnings
import numpy as np
import pandas as pd

from sctidy.pp import dimensionality as _dim
from sctidy.clustering import graph_clusters as _gc
from sctidy.core._adata_utils import _copy_uns
from sctidy.core import _registry
from sctidy._utils.checks import _mapping
from sctidy._utils.checks import _bool_flag as _bool, _positive_int, _positive_real
from sctidy.core.single_cell import _writable
from sctidy.core._api_utils import single_cell_only, cluster_column, cluster_collision_error
from sctidy.core._api_utils import resolve_reduction
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded


#: cluster_method -> recorded backend summary.
_BACKEND_NAMES = {'leiden': 'scanpy/igraph Leiden/graph UMAP',
                  'leiden_leidenalg': 'scanpy/leidenalg Leiden/graph UMAP',
                  'louvain': 'scanpy/igraph multilevel Louvain/graph UMAP',
                  'louvain_vtraag': 'scanpy/louvain (vtraag) Louvain/graph UMAP'}
#: Extra distributions whose version is recorded for a clustering flavor.
_FLAVOR_PACKAGES = {'leidenalg': ('leidenalg',), 'vtraag': ('louvain',)}


def _name(value, label):
    if not isinstance(value, str) or not value.strip() or any(c.isspace() for c in value) or '/' in value:
        raise ValueError(f'{label} must be nonblank without whitespace or slash')
    return value


def _prepare_metadata(candidate, config):
    root = _copy_uns(dict(_registry.root(candidate)))
    root[_registry.CLUSTERING] = config
    uns = dict(candidate.uns)
    uns[_registry.ROOT] = root
    return uns


def _commit(target, candidate, families, obs):
    """Commit prepared slots; restore values on failure (obs setter may copy its container)."""
    old_obs, old_uns = target.obs, target.uns
    saved = [(axis, key, key in getattr(target, axis), getattr(target, axis).get(key))
             for axis, key in families if axis in ('obsm','obsp')]
    try:
        target.obs = obs
        for axis, key, _, _ in saved:
            getattr(target, axis)[key] = getattr(candidate, axis)[key]
        target.uns = candidate.uns
    except BaseException:
        target.obs = old_obs
        for axis, key, present, value in saved:
            if present: getattr(target, axis)[key] = value
            elif key in getattr(target, axis): del getattr(target, axis)[key]
        target.uns = old_uns
        raise


@single_threaded
@single_cell_only
def _run_clustering(data, *, reduction='pca_harmony', resolutions=(0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9),
                   n_pcs=None, neighbors_key='neighbors', cluster_method='leiden', cluster_prefix=None,
                   umap_key='umap', n_neighbors=15, min_dist=0.5, spread=1.0, random_seed=0,
                   default_resolution=None, identity_column=None, overwrite=False, inplace=False):
    """Build graph, all Leiden (or Louvain) labels and UMAP from one explicit representation.

    Defaults return an independent same-type container. n_pcs selects the leading
    dimensions (None uses all). Optional default selection requires an explicit
    identity_column; existing annotations are never overwritten. Configuration
    is latest-only. Partitions are exploratory, not biological cell types.
    Label columns are ``scanpy_{cluster_method}_res_{r}`` (default
    ``scanpy_leiden_res_0_8``; ``r`` from ``_api_utils.format_resolution``); an
    optional ``cluster_prefix`` is prepended (``'harmony'`` ->
    ``harmony_scanpy_leiden_res_0_8``). ``cluster_method='leiden'`` (default of
    the scTidy scanpy route) runs igraph Leiden; ``'louvain'`` runs igraph
    multilevel Louvain (``graph_clusters._cluster_louvain``; not the vtraag
    ``louvain`` package, so labels may differ from scanpy's default flavor).
    ``'leiden_leidenalg'`` and ``'louvain_vtraag'`` run scanpy's own default
    flavors (``_cluster_leiden(flavor='leidenalg')``,
    ``_cluster_louvain(flavor='vtraag')``).
    An existing column with the same name raises unless ``overwrite=True``.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object (same type returned).
    reduction : default 'pca_harmony'
        Reduction name of the input embedding; the default reads ``obsm['X_pca_harmony']`` and
        raises if missing.
    resolutions : default (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
        Nonempty sequence of unique positive resolutions.
    n_pcs : default None
        Number of leading embedding dimensions; ``None`` uses all.
    neighbors_key : default 'neighbors'
        Name of the neighbours graph family to write.
    cluster_method : default 'leiden'
        ``'leiden'`` (igraph Leiden), ``'leiden_leidenalg'`` (scanpy's default leidenalg flavor),
        ``'louvain'`` (igraph multilevel Louvain, ``_cluster_louvain``) or ``'louvain_vtraag'``
        (scanpy's default vtraag flavor); the last two of these need a seed <= 2**31-1.
    cluster_prefix : default None
        Optional prefix prepended to label columns (``'harmony'`` gives
        ``harmony_scanpy_leiden_res_0_8``).
    umap_key : default 'umap'
        UMAP output name (``obsm['X_<umap_key>']``, ``uns[umap_key]``).
    n_neighbors : default 15
        Integer in [2, n_obs-1].
    min_dist : default 0.5
        Finite real between 0 and ``spread``.
    spread : default 1.0
        Positive real.
    random_seed : default 0
        Integer seed in [0, 2**32-1] for graph, clustering and UMAP.
    default_resolution : default None
        Resolution (matching exactly one requested value) whose labels are copied to
        ``identity_column`` and set as active identities; must be given together with
        ``identity_column``.
    identity_column : default None
        New obs column for the selected labels; requires ``default_resolution``.
    overwrite : default False
        Allow replacing outputs owned by an earlier run.
    inplace : default False
        Modify and return ``data`` instead of an independent copy.

    Returns
    -------
    Object of the input type with the graph, one categorical label column per resolution, the UMAP
    embedding, optional identity column, and the latest configuration in
    ``uns['sctidy']['clustering']``.

    Examples
    --------
    >>> from sctidy.clustering.scanpy_clustering import _run_clustering
    >>> adata = _run_clustering(adata, reduction='pca_harmony', resolutions=[0.3, 0.5, 0.8], default_resolution=0.5, identity_column='cluster')
    """
    from sctidy.core.tidy_object import sctidy_object
    wrapped = isinstance(data, sctidy_object)
    a = data.adata if wrapped else data
    _bool(inplace,'inplace'); _bool(overwrite,'overwrite'); _writable(a,not inplace)
    seed = _positive_int(random_seed,'random_seed',minimum=0,maximum=2**32-1)
    _registry.root(a, strict=True)
    defaults = _registry.section(a, _registry.DEFAULTS, strict=True)
    previous = _registry.section(a, _registry.CLUSTERING, strict=True)
    use_rep = resolve_reduction(a, reduction)
    rep = a.obsm[use_rep]
    if isinstance(rep,pd.DataFrame):
        if not rep.index.equals(a.obs_names) or not rep.columns.is_unique or 'obs_id' in rep:
            raise ValueError('embedding DataFrame must align exactly without duplicate/obs_id columns')
        rep = rep.to_numpy()
    rep = _dim._numeric(rep,'embedding')
    if a.n_obs < 4 or rep.shape[0] != a.n_obs or rep.shape[1] < 1:
        raise ValueError('workflow requires at least 4 cells and 1 dimension for 2D UMAP')
    count = rep.shape[1] if n_pcs is None else _positive_int(n_pcs,'n_pcs',maximum=rep.shape[1])
    n_neighbors = _positive_int(n_neighbors,'n_neighbors',minimum=2,maximum=a.n_obs-1)
    spread = _positive_real(spread,'spread')
    if isinstance(min_dist,(bool,np.bool_)) or not isinstance(min_dist,numbers.Real) or not np.isfinite(min_dist) or not 0 <= min_dist <= spread:
        raise ValueError('min_dist must be finite, non-bool and between zero and spread')
    if isinstance(resolutions,(str,bytes)) or not isinstance(resolutions,Sequence):
        raise TypeError('resolutions must be a nonempty sequence')
    values = [_positive_real(v,'resolution') for v in resolutions]
    if not values or len(values) != len(set(values)):
        raise ValueError('resolutions must be nonempty and unique')
    _name(neighbors_key,'neighbors_key'); _name(umap_key,'umap_key')
    if cluster_prefix is not None: _name(cluster_prefix,'cluster_prefix')
    if not isinstance(cluster_method, str) or cluster_method not in _gc.CLUSTER_METHODS:
        raise ValueError(f'cluster_method must be one of {sorted(_gc.CLUSTER_METHODS)}')
    operation, flavor, _ = _gc.CLUSTER_METHODS[cluster_method]
    _gc._c_seed(seed, flavor, 'leidenalg' if operation == 'cluster_leiden' else 'vtraag')
    kind = _dim._OPERATIONS[operation]
    keys = [cluster_column('scanpy', cluster_method, v, prefix=cluster_prefix) for v in values]
    # Resolutions equal to 12 significant digits stay rejected (pre-2026-11-25 rule).
    if len(keys) != len(set(keys)) or len({format(v, '.12g') for v in values}) != len(values):
        raise ValueError('formatted resolution names collide')
    selected = None
    if default_resolution is not None:
        default_resolution = _positive_real(default_resolution,'default_resolution')
        matches = [key for v,key in zip(values,keys) if abs(v-default_resolution) <= 1e-10]
        if len(matches) != 1: raise ValueError('default_resolution must match exactly one requested resolution within 1e-10')
        selected = matches[0]
        _name(identity_column,'identity_column')
    elif identity_column is not None:
        raise ValueError('identity_column requires default_resolution')
    dk = 'distances' if neighbors_key == 'neighbors' else neighbors_key+'_distances'
    ck = 'connectivities' if neighbors_key == 'neighbors' else neighbors_key+'_connectivities'
    families = [('uns',neighbors_key),('obsp',dk),('obsp',ck),('uns',umap_key),('obsm','X_'+umap_key)]
    families += [(axis,key) for key in keys for axis in ('obs','uns')]
    if selected is not None: families.append(('obs',identity_column))
    # Names shared by the obs/uns pair of a Leiden family are intentional.
    owners = [(neighbors_key,'neighbors'),(dk,'neighbors'),(ck,'neighbors'),
              (umap_key,'umap'),('X_'+umap_key,'umap')]+[(k,kind) for k in keys]
    if selected is not None: owners.append((identity_column,'identity'))
    names = [k for k,_ in owners]
    if len(names) != len(set(names)): raise ValueError('output physical names collide across families')
    if use_rep in names: raise ValueError('output would overwrite the source representation')
    # Cross-axis occupied names cannot authorize deletion of unrelated data.
    allowed = set(families)
    for name in names:
        for axis in ('obs','var','uns','obsm','varm','obsp','varp','layers'):
            if name in getattr(a,axis) and (axis,name) not in allowed:
                raise ValueError('output name collides with another physical family')
    # _start inspects native schemas, declared kinds and actual latest registry.
    for op,key in [('build_neighbors',neighbors_key),('run_umap',umap_key)]+[(operation,k) for k in keys]:
        _dim._start(a,op,key,seed,overwrite,not inplace)
    for key in keys:
        if key in a.obs and (key not in a.uns or not _dim._native_schema(a.uns[key],kind)):
            raise ValueError('cluster output would replace caller annotation')
    if defaults.get('idents') in keys:
        raise ValueError('cluster output is an active identity source')
    _dim._neighbors_ownership(a,neighbors_key,dk,ck)
    if 'X_'+umap_key in a.obsm and umap_key not in a.uns:
        raise ValueError('unowned embedding output cannot be overwritten')
    # Registered reductions and graph sources are protected even under overwrite.
    protected = set()
    for entry in _mapping(_registry.section(a, _registry.REDUCTIONS),'reductions').values():
        key = entry if isinstance(entry,str) else _mapping(entry,'reduction').get('key')
        if isinstance(key,str): protected.add(key)
    for info in a.uns.values():
        if isinstance(info,dict) and isinstance(info.get('params'),dict):
            source = info['params'].get('use_rep')
            if isinstance(source,str): protected.add(source)
    if 'X_'+umap_key in protected: raise ValueError('UMAP output is a registered reduction or graph source')
    if selected is not None and identity_column in a.obs:
        owned = previous.get('identity_column') == identity_column and defaults.get('idents') == identity_column
        if not overwrite or not owned: raise ValueError('identity_column already contains protected metadata')
    if not overwrite:
        for key in keys:
            if key in a.obs:
                raise cluster_collision_error(a, key, graph_key=neighbors_key, use_rep=use_rep,
                                              prefix=cluster_prefix)
    _dim._conflict(a,families,overwrite)
    # Check every backend before graph computation or the transactional copy.
    _dim._require_backend('scanpy', 'igraph', 'umap')
    if flavor == 'leidenalg':
        _dim._require_backend('leidenalg')
    elif flavor == 'vtraag':
        _gc._flavor_backend('vtraag')
        import louvain  # noqa: F401  (imported above under the shim; names it for the history)
    # Isolate ordinary nested metadata, including pandas object cells.
    candidate = a.copy()
    candidate.obs = _copy_uns(a.obs); candidate.var = _copy_uns(a.var)
    if candidate.raw is not None:
        frame = _copy_uns(a.raw.var)
        for key in frame: candidate.raw.var[key] = frame[key]
    for axis in ('obsm','varm'):
        for key,value in getattr(a,axis).items():
            if isinstance(value,pd.DataFrame): getattr(candidate,axis)[key] = _copy_uns(value)
    candidate.uns = _copy_uns(a.uns)
    # The workflow replaces several families together; do not warn about its
    # own freshly replaced UMAP/partitions. Retained results are checked below.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Existing downstream results retained', category=UserWarning)
        _dim._build_scanpy_neighbors(candidate,reduction=reduction,n_pcs=n_pcs,n_neighbors=n_neighbors,
                             key_added=neighbors_key,random_seed=seed,overwrite=overwrite,inplace=True)
        runner = _gc._cluster_leiden if operation == 'cluster_leiden' else _gc._cluster_louvain
        for value,key in zip(values,keys):
            runner(candidate,neighbors_key=neighbors_key,key_added=key,
                   resolution=value,random_seed=seed,flavor=flavor,overwrite=overwrite,inplace=True)
        _dim.run_scanpy_umap(candidate,neighbors_key=neighbors_key,key_added=umap_key,min_dist=min_dist,
                      spread=spread,random_seed=seed,overwrite=overwrite,inplace=True)
    from sctidy.core._adata_utils import _downstream_keys
    affected = set(_downstream_keys(a, change='graph', key=neighbors_key, exclude=families))
    affected.update(_downstream_keys(a, change='representation', key='X_'+umap_key, exclude=families))
    for key in keys:
        affected.update(_downstream_keys(a, change='partition', key=key, exclude=families))
    if affected:
        slots = ', '.join(f'{axis}[{key!r}]' for axis,key in sorted(affected))
        warnings.warn(f'Existing downstream results retained, not recomputed; reassess {slots}.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if selected is not None:
        candidate.obs[identity_column] = candidate.obs[selected].copy()
        sctidy_object(candidate).set_idents(identity_column,inplace=True)
    config = dict(use_rep=use_rep,input_dim=int(rep.shape[1]),n_pcs=int(count),
        dimensions=np.arange(count,dtype=np.int64),neighbors_key=neighbors_key,
        distances_key=dk,connectivities_key=ck,resolutions=values,cluster_keys=keys,
        cluster_method=cluster_method,
        cluster_prefix='unset' if cluster_prefix is None else cluster_prefix,umap_key=umap_key,n_neighbors=n_neighbors,
        min_dist=float(min_dist),spread=float(spread),random_state=seed,
        default_resolution='unset' if selected is None else float(default_resolution),
        selected_cluster='unset' if selected is None else selected,
        identity_column='unset' if selected is None else identity_column,
        backend=_BACKEND_NAMES[cluster_method],
        versions={name:version(name) for name in ('scanpy','igraph','umap-learn','anndata')
                  + _FLAVOR_PACKAGES.get(flavor, ())})
    candidate.uns = _prepare_metadata(candidate,config)
    result = sctidy_object(candidate) if wrapped else candidate
    if not inplace: return result
    obs = a.obs.copy(deep=True)
    for axis,key in families:
        if axis == 'obs': obs[key] = candidate.obs[key]
    _commit(a,candidate,families,obs)
    return data
