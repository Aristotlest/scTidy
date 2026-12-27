"""Seurat-compatible SNN graph (FindNeighbors) and UMAP (RunUMAP).

``_build_snn_graph`` (public as ``dimensionality.build_neighbors(route='seurat')``)
mirrors Seurat ``FindNeighbors`` on an embedding: k nearest
neighbours (self included), shared-neighbour weights ``v / (2k - v)`` and
pruning of weights below ``prune_snn`` (``ComputeSNN``). ``nn_method='annoy'``
(Seurat's default) runs Seurat's Annoy search (Annoy 1.17.3 built like RcppAnnoy,
50 trees, ``search.k = -1``) and returns the same neighbours as Seurat;
``nn_method='rann'`` finds them exactly (Euclidean), as Seurat ``nn.method='rann'``.

``run_seurat_umap`` exposes Seurat ``RunUMAP`` arguments and defaults (uwot
method: cosine, 30 neighbours, min.dist 0.3, spectral init, seed 42) on an
embedding, computed with umap-learn. Coordinates are not bitwise uwot output.
"""
import numbers
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

from sctidy._kernels import seurat_louvain as _core
from sctidy._utils.checks import _integral_at_least as _int
from sctidy.core._adata_utils import _object
from sctidy.core import _registry
from sctidy.core.single_cell import _detach_target_metadata, _shared_copy
from sctidy._utils.tidy_table import _copy_metadata
from sctidy.core._api_utils import single_cell_only
from sctidy.core._api_utils import resolve_reduction
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy._utils.checks import _python_bool as _bool
from sctidy._utils.typing import Data

__all__ = ['run_seurat_umap']

_RECORD = _registry.SNN_CLUSTERING


def _key(value, name):
    if not isinstance(value, str) or not value.strip() or any(c.isspace() for c in value):
        raise ValueError(f'{name} must be a nonblank string without whitespace')
    return value


def _record(adata, operation, config):
    uns = dict(adata.uns)
    root = dict(_registry.root(adata, strict=True))
    records = dict(_registry.section(adata, _RECORD, strict=True))
    records[operation] = config
    root[_RECORD] = records
    uns[_registry.ROOT] = root
    return uns


def _target(adata, inplace):
    target = adata if inplace else _shared_copy(adata)   # matrices shared read-only
    if not inplace:
        _detach_target_metadata(target)
        target.obs = _copy_metadata(adata.obs)
    return target


def _finish(data, target, wrapped, inplace):
    from sctidy.core.tidy_object import sctidy_object
    if wrapped:
        return data if inplace else sctidy_object(target, validate=False)
    return target


_NN_METHODS = ('annoy', 'rann')
_ANNOY_TREES = 50  # Seurat FindNeighbors n.trees


def _annoy_knn(embedding, k, n_trees=_ANNOY_TREES):
    """Seurat ``AnnoyNN``: Euclidean Annoy index of the rows in order, ``n_trees`` trees,
    every row queried by vector with ``search.k = -1``; self included (0-based)."""
    from sctidy._vendor.annoy_seurat import AnnoyIndex
    index = AnnoyIndex(embedding.shape[1], 'euclidean')
    for i, row in enumerate(embedding):
        index.add_item(i, row)
    index.build(n_trees)
    out = np.empty((embedding.shape[0], k), dtype=np.int64)
    for i, row in enumerate(embedding):
        found = index.get_nns_by_vector(row, k, -1)
        if len(found) != k:
            raise ValueError(f'Annoy returned {len(found)} of {k} neighbours for cell {i}; '
                             "use nn_method='rann'")
        out[i] = found
    return out


def _exact_knn(embedding, k):
    """Exact Euclidean k nearest neighbours of every row, self included (0-based)."""
    from sklearn.neighbors import NearestNeighbors
    model = NearestNeighbors(n_neighbors=k, algorithm='auto', metric='euclidean', n_jobs=1)
    model.fit(embedding)
    return model.kneighbors(embedding, return_distance=False).astype(np.int64)


@single_threaded
@single_cell_only
def _build_snn_graph(data, *, reduction, n_dims=None, k_param=20, prune_snn=1 / 15,
                    nn_method='annoy', key_added='snn', overwrite=False, inplace=False):
    """Seurat ``FindNeighbors``: kNN (self included) and pruned SNN graphs in ``obsp``.

    Parameters
    ----------
    data : AnnData or sctidy_object
    reduction : str
        Reduction name such as ``'pca'`` (Seurat ``reduction``); reads ``obsm['X_pca']``.
    n_dims : int, optional
        Use the leading ``n_dims`` columns (Seurat ``dims = 1:n_dims``); None uses all.
    k_param : int
        Neighbours including the cell itself (Seurat ``k.param``, default 20).
        Larger than the cell count -> ``n_cells - 1`` with a warning, as Seurat.
    prune_snn : float
        SNN weights below this value are removed (Seurat ``prune.SNN``, 1/15).
    nn_method : {'annoy', 'rann'}
        Seurat ``nn.method``: ``'annoy'`` (default) gives Seurat's Annoy neighbours,
        ``'rann'`` exact Euclidean neighbours.
    key_added : str
        Writes ``obsp[key_added]`` (SNN, Seurat ``<assay>_snn``) and
        ``obsp[key_added + '_nn']`` (binary kNN, Seurat ``<assay>_nn``).
    overwrite : default False
        Allow replacing existing graphs.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    AnnData or sctidy_object; record in ``uns['sctidy']['snn_clustering']['build_snn_graph']``.

    Examples
    --------
    >>> from sctidy.pp.dimensionality import build_neighbors
    >>> adata = build_neighbors(adata, route='seurat', reduction='pca', dims=30, n_neighbors=20)
    """
    _bool(overwrite, 'overwrite')
    adata, wrapped = _object(data, inplace)
    use_rep = resolve_reduction(adata, reduction)
    rep = adata.obsm[use_rep]
    rep = rep.to_numpy() if isinstance(rep, pd.DataFrame) else rep
    rep = np.asarray(rep.toarray() if sparse.issparse(rep) else rep)
    if rep.ndim != 2 or rep.dtype.kind not in 'iuf' or rep.shape[0] != adata.n_obs:
        raise ValueError('embedding must be a numeric cells x dims matrix')
    rep = rep.astype(np.float64)
    if not np.isfinite(rep).all():
        raise ValueError('embedding must be finite')
    dims = rep.shape[1] if n_dims is None else _int(n_dims, 'dims')
    if dims > rep.shape[1]:
        raise ValueError(f'dims={dims} exceeds the {rep.shape[1]} embedding columns')
    n = adata.n_obs
    if n < 3:
        raise ValueError('SNN graph requires at least three cells')
    k = _int(k_param, 'n_neighbors', 2)
    if n < k:
        warnings.warn('n_neighbors (Seurat k.param) set larger than number of cells; using '
                      'n_cells - 1 as Seurat',
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        k = n - 1
    if isinstance(prune_snn, (bool, np.bool_)) or not isinstance(prune_snn, numbers.Real) \
            or not 0 <= prune_snn < 1:
        raise ValueError('prune_snn must be a real number in [0, 1)')
    if nn_method not in _NN_METHODS:
        raise ValueError(f"nn_method must be 'annoy' or 'rann', not {nn_method!r}")
    key = _key(key_added, 'key_added')
    nn_key = key + '_nn'
    if not overwrite and (key in adata.obsp or nn_key in adata.obsp):
        raise ValueError(f'obsp[{key!r}] or obsp[{nn_key!r}] exists; use overwrite=True')
    embedding = np.ascontiguousarray(rep[:, :dims])
    index = _annoy_knn(embedding, k) if nn_method == 'annoy' else _exact_knn(embedding, k)
    nn = sparse.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), index.ravel())),
                           shape=(n, n))
    snn = _core.compute_snn(index, float(prune_snn))
    config = dict(use_rep=use_rep, n_dims=int(dims), k_param=int(k), prune_snn=float(prune_snn),
                  nn_method=nn_method, snn_key=key, nn_key=nn_key,
                  n_edges=int((snn.nnz - snn.diagonal().astype(bool).sum()) // 2))
    uns = _record(adata, 'build_snn_graph', config)
    target = _target(adata, inplace)
    target.obsp[nn_key] = nn
    target.obsp[key] = snn
    target.uns = uns
    return _finish(data, target, wrapped, inplace)


def _real(value, name, minimum=None, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) \
            or not np.isfinite(value) or (positive and value <= 0) \
            or (minimum is not None and value < minimum):
        raise ValueError(f'{name} must be a finite {"positive " if positive else ""}real number')
    return float(value)


@single_threaded
@single_cell_only
def run_seurat_umap(data: Data, *, reduction='pca', dims=None, n_neighbors=30, n_components=2,
                    metric='cosine', n_epochs=None, learning_rate=1.0, min_dist=0.3, spread=1.0,
                    set_op_mix_ratio=1.0, local_connectivity=1, repulsion_strength=1.0,
                    negative_sample_rate=5, a=None, b=None, random_seed=42,
                    reduction_name='umap', overwrite=False, inplace=False) -> Data:
    """Seurat ``RunUMAP(reduction=, dims=)`` defaults (``umap.method='uwot'``) via umap-learn.

    Parameter names are Seurat's with ``.`` replaced by ``_``; defaults are
    Seurat 5.4.0's. The UMAP graph is built from the embedding itself (as
    Seurat), not from a precomputed neighbour graph.

    Parameters
    ----------
    data : AnnData or sctidy_object
    reduction : str
        Reduction name: ``'pca'`` reads ``obsm['X_pca']``; a lowercase obsm key
        without the ``X_`` prefix is read as is. ``'X_pca'`` raises.
    dims : int, optional
        Use the leading ``dims`` columns, i.e. Seurat ``dims = 1:dims``. None uses
        all columns (Seurat requires dims; ``run_seurat_clustering.R`` passes 1:n).
    n_neighbors, n_components, metric, n_epochs, learning_rate, min_dist, spread,
    set_op_mix_ratio, local_connectivity, repulsion_strength, negative_sample_rate, a, b
        Seurat ``n.neighbors`` ... ``b``. ``n_epochs=None`` -> 500 for <= 10000
        cells else 200 (uwot and umap-learn share this rule).
    random_seed : int
        Seurat ``seed.use`` (42). Seeds umap-learn and forces single-threaded,
        reproducible optimisation within this backend.
    reduction_name : str
        Writes ``obsm['X_' + reduction_name]`` and ``uns[reduction_name]['params']``
        (a, b; the layout read by scanpy/plot_umap).
    overwrite : default False
        Allow replacing existing outputs.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Notes
    -----
    Differences from uwot that change coordinates (not cluster labels): uwot uses
    Annoy approximate neighbours for cosine, umap-learn exact neighbours below
    4096 cells and NN-descent above; RNG streams and SGD details differ. Compare
    neighbourhood preservation or cluster layout, not coordinates.

    Returns
    -------
    AnnData or sctidy_object; record in ``uns['sctidy']['snn_clustering']['run_seurat_umap']``.

    Examples
    --------
    >>> from sctidy.pp.snn_graph import run_seurat_umap
    >>> adata = run_seurat_umap(adata, reduction='pca', dims=30)
    """
    _bool(overwrite, 'overwrite')
    adata, wrapped = _object(data, inplace)
    use_rep = resolve_reduction(adata, reduction)
    rep = adata.obsm[use_rep]
    rep = rep.to_numpy() if isinstance(rep, pd.DataFrame) else rep
    rep = np.asarray(rep.toarray() if sparse.issparse(rep) else rep)
    if rep.ndim != 2 or rep.dtype.kind not in 'iuf' or rep.shape[0] != adata.n_obs:
        raise ValueError('embedding must be a numeric cells x dims matrix')
    rep = rep.astype(np.float64)
    if not np.isfinite(rep).all():
        raise ValueError('embedding must be finite')
    n_dims = rep.shape[1] if dims is None else _int(dims, 'dims')
    if n_dims > rep.shape[1]:
        raise ValueError(f'dims={n_dims} exceeds the {rep.shape[1]} embedding columns')
    n_components = _int(n_components, 'n_components')
    if n_dims < n_components:
        raise ValueError(f'Please provide as many or more dims than n_components: {n_dims} dims, '
                         f'{n_components} components (Seurat check)')
    n = adata.n_obs
    n_neighbors = _int(n_neighbors, 'n_neighbors', 2)
    if n_neighbors > n:
        raise ValueError(f'n_neighbors={n_neighbors} exceeds the {n} cells')
    if n_components >= n - 1:
        raise ValueError('n_components must be smaller than n_cells - 1')
    if not isinstance(metric, str) or not metric:
        raise ValueError('metric must be a distance name such as "cosine"')
    if n_epochs is not None:
        n_epochs = _int(n_epochs, 'n_epochs')
    learning_rate = _real(learning_rate, 'learning_rate', positive=True)
    min_dist = _real(min_dist, 'min_dist', minimum=0)
    spread = _real(spread, 'spread', positive=True)
    if min_dist > spread:
        raise ValueError('min_dist must be <= spread')
    set_op_mix_ratio = _real(set_op_mix_ratio, 'set_op_mix_ratio', minimum=0)
    if set_op_mix_ratio > 1:
        raise ValueError('set_op_mix_ratio must be in [0, 1]')
    local_connectivity = _real(local_connectivity, 'local_connectivity', positive=True)
    repulsion_strength = _real(repulsion_strength, 'repulsion_strength', positive=True)
    negative_sample_rate = _int(negative_sample_rate, 'negative_sample_rate')
    if (a is None) != (b is None):
        raise ValueError('a and b must be given together or both None')
    if a is not None:
        a, b = _real(a, 'a', positive=True), _real(b, 'b', positive=True)
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, numbers.Integral) \
            or not 0 <= random_seed < 2**32:
        raise ValueError('random_seed must be an integer in [0, 2**32)')
    name = _key(reduction_name, 'reduction_name')
    obsm = 'X_' + name
    if obsm == use_rep:
        raise ValueError('reduction_name would overwrite the input reduction')
    if not overwrite and (obsm in adata.obsm or name in adata.uns):
        raise ValueError(f'obsm[{obsm!r}] or uns[{name!r}] exists; use overwrite=True')
    import umap
    model = umap.UMAP(n_neighbors=n_neighbors, n_components=n_components, metric=metric,
                      n_epochs=n_epochs, learning_rate=learning_rate, init='spectral',
                      min_dist=min_dist, spread=spread, set_op_mix_ratio=set_op_mix_ratio,
                      local_connectivity=local_connectivity, repulsion_strength=repulsion_strength,
                      negative_sample_rate=negative_sample_rate, a=a, b=b,
                      random_state=int(random_seed), n_jobs=1, verbose=False)
    embedding = np.asarray(model.fit_transform(rep[:, :n_dims]), dtype=np.float64)
    if embedding.shape != (n, n_components) or not np.isfinite(embedding).all():
        raise ValueError('UMAP backend returned an invalid embedding')
    epochs = n_epochs if n_epochs is not None else (500 if n <= 10000 else 200)
    config = dict(reduction=use_rep, dims=int(n_dims), n_neighbors=n_neighbors,
                  n_components=n_components, metric=metric, n_epochs=int(epochs),
                  learning_rate=learning_rate, min_dist=min_dist, spread=spread,
                  set_op_mix_ratio=set_op_mix_ratio, local_connectivity=local_connectivity,
                  repulsion_strength=repulsion_strength, negative_sample_rate=negative_sample_rate,
                  a=float(model._a), b=float(model._b), seed_use=int(random_seed), init='spectral',
                  backend=f'umap-learn {umap.__version__}', obsm_key=obsm,
                  nn_method='exact' if n < 4096 else 'nn-descent')
    uns = _record(adata, 'run_seurat_umap', config)
    uns[name] = {'params': {'a': float(model._a), 'b': float(model._b)}}
    target = _target(adata, inplace)
    target.obsm[obsm] = embedding
    target.uns = uns
    return _finish(data, target, wrapped, inplace)
