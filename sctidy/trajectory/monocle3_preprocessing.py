"""Modified Bio-Babel Monocle3 preprocessing; see licenses/monocle3.

Explicit count layer, no upstream package/R runtime, no expression-slot replacement.
PCA uses an implicit centered/scaled operator; LSI uses uncentered log TF-IDF SVD.
"""
from __future__ import annotations
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, svds
from sctidy.trajectory.monocle2_preprocessing import _integer, _flag
from sctidy.trajectory.monocle3_trajectory import _adata
from sctidy.core.single_cell import _detach_target_metadata, _ids, _shared_copy
from sctidy._utils.tidy_table import _copy_metadata
from sctidy.core._api_utils import accepts_sctidy_object
from sctidy.core._api_utils import resolve_reduction
from sctidy.core._threads import single_threaded
from sctidy._utils.typing import Data

__all__ = ['preprocess_monocle3_cds', 'reduce_monocle3_dimension']


def _prepare(value, inplace):
    _flag(inplace, 'inplace')
    a = _adata(value)
    if inplace and a.is_view:
        raise ValueError('inplace view writes unsupported')
    return a


def _collision(a, *, obs=(), obsm=(), uns=()):
    for slot, keys in ((a.obs, obs), (a.obsm, obsm), (a.uns, uns)):
        if any(k in slot for k in keys):
            raise ValueError('output already exists; choose new output keys (no silent overwrite)')
    for keys in (obs, obsm, uns):
        if any(not isinstance(k, str) or not k for k in keys) or len(set(keys)) != len(keys):
            raise ValueError('output names must be distinct nonempty strings within each slot')


def _target(a, inplace):
    if inplace:
        return a
    b = _shared_copy(a)                 # matrices shared read-only
    b.obs = _copy_metadata(a.obs)
    _detach_target_metadata(b)
    return b


def _embedding(a, key):
    from sctidy.core.single_cell import _embedding as fetch
    x = fetch(a, key).to_numpy(dtype=float)
    if x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError('embedding must be nonempty and finite')
    return x


def _svd(x, k, seed, center=False, scaling=False):
    n, p = x.shape
    mean = np.asarray(x.mean(axis=0)).ravel() if center else np.zeros(p)
    sums = np.asarray(x.sum(axis=0)).ravel()
    ss = np.asarray(x.multiply(x).sum(axis=0)).ravel()
    var = np.maximum(0., (ss - sums*sums/n)/(n-1))
    sd = np.sqrt(var) if scaling else np.ones(p)
    sd[sd == 0] = 1.
    def mv(v):
        v = np.asarray(v).ravel()/sd
        return np.asarray(x @ v).ravel() - mean @ v
    def rmv(u):
        u = np.asarray(u).ravel()
        return (np.asarray(x.T @ u).ravel() - mean*u.sum())/sd
    op = LinearOperator(x.shape, matvec=mv, rmatvec=rmv, dtype=float)
    u, s, vt = svds(op, k=k, which='LM', random_state=seed)
    order = np.argsort(-s); u, s, vt = u[:, order], s[order], vt[order]
    # Canonical loading sign, stable across dense/sparse storage and RNG states.
    signs = np.sign(vt[np.arange(k), np.argmax(abs(vt), axis=1)])
    signs[signs == 0] = 1
    vt *= signs[:, None]; u *= signs
    total = float(np.sum(var/(sd*sd))) if center else float(np.sum(ss/(sd*sd))/(n-1))
    return u*s, dict(loadings=vt.T, singular_values=s, center=mean, scale=sd,
                    explained_variance=s*s/(n-1),
                    explained_variance_ratio=(s*s/(n-1))/total if total > 0 else np.zeros(k))


def _source_matrix(a, source):
    """Count matrix named by ``source``: ``'X'`` or ``'layer:<key>'`` (raw has its own feature axis)."""
    if source == 'X':
        return a.X
    if isinstance(source, str) and source.startswith('layer:') and source[6:] in a.layers:
        return a.layers[source[6:]]
    raise ValueError("source must be 'X' or 'layer:<key>' naming an existing layer")


@single_threaded
@accepts_sctidy_object
def preprocess_monocle3_cds(data: Data, *, source=None, method='PCA', n_dims=50,
                   normalization_method='log', use_genes=None, scaling=True, random_seed=2016,
                   output_key=None, size_factor_column='monocle3_size_factor',
                   result_key='monocle3_preprocessing', inplace=False) -> Data:
    """Counts layer -> geometric-total SF -> log2(count/SF+1) -> PCA or LSI.

    Requires nonnegative integer counts and positive libraries. LSI follows the
    source: normalization, feature filtering, log TF-IDF (1e5), uncentered SVD.
    PCA always centers; scaling controls unit sample SD only. n_dims must be
    strictly below both effective dimensions; no silent dimension truncation.
    X, counts, original PCA and all unrelated metadata/results remain intact.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    source : default None
        Raw integer counts: ``'X'`` or ``'layer:<key>'`` naming an existing layer (``raw``
        unsupported: its own feature axis). ``None`` picks the source registered as raw counts in
        ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only counts source
        (the object default from ``set_default_source`` chooses among several); it raises when
        there is none.
    method : default 'PCA'
        Reduction method: ``'PCA'`` or ``'LSI'``.
    n_dims : default 50
        Number of components; must be smaller than both the number of cells and the number of
        retained genes (no silent truncation).
    normalization_method : default 'log'
        ``'log'`` (log2(count/SF+1)), ``'size_only'`` (count/SF) or ``'none'``.
    use_genes : default None
        Optional feature IDs to restrict the reduction to; all must exist in ``var_names``. Genes
        with zero total after normalization are always dropped.
    scaling : default True
        PCA only: scale genes to unit sample SD before the SVD (PCA always centers). Ignored for
        LSI.
    random_seed : default 2016
        Seed passed to the sparse SVD solver.
    output_key : default None
        ``obsm`` key for the coordinates; ``None`` uses ``'X_monocle3_pca'`` or
        ``'X_monocle3_lsi'``.
    size_factor_column : default 'monocle3_size_factor'
        ``obs`` column that receives the size factors.
    result_key : default 'monocle3_preprocessing'
        ``uns`` key for the fitted model (loadings, singular values, center/scale, explained
        variance, retained feature IDs, parameters).
    inplace : default False
        If ``True``, write into ``data`` and return it; otherwise write into a copy. Views cannot
        be modified in place.

    Returns
    -------
    AnnData (or ``sctidy_object`` when given one) with ``obs[size_factor_column]``,
    ``obsm[output_key]`` and ``uns[result_key]`` added.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_preprocessing import preprocess_monocle3_cds
    >>> preprocessed = preprocess_monocle3_cds(adata, source='layer:counts', method='PCA', n_dims=50)
    """
    a = _prepare(data, inplace)
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(a, source, COUNTS)
    raw = _source_matrix(a, source)
    if method not in ('PCA', 'LSI') or normalization_method not in ('log', 'size_only', 'none'):
        raise ValueError('method PCA/LSI and normalization_method log/size_only/none required')
    _flag(scaling, 'scaling'); random_seed = _integer(random_seed, 'random_seed')
    k = _integer(n_dims, 'n_dims', 1)
    output_key = output_key if output_key is not None else 'X_monocle3_'+method.lower()
    _collision(a, obs=[size_factor_column], obsm=[output_key], uns=[result_key])
    values = raw.data if sparse.issparse(raw) else np.asarray(raw)
    if values.dtype.kind not in 'iuf' or not np.isfinite(values).all() or np.any(values < 0) or np.any(values != np.rint(values)):
        raise ValueError('counts must be finite nonnegative integers')
    x = sparse.csr_matrix(raw, dtype=float, copy=True)
    x.sum_duplicates(); x.eliminate_zeros()
    totals = np.asarray(x.sum(axis=1)).ravel()
    if a.n_obs < 2 or np.any(totals <= 0) or not np.isfinite(totals).all():
        raise ValueError('need at least two cells and positive finite count libraries')
    sf = totals/np.exp(np.mean(np.log(totals)))
    if normalization_method != 'none':
        x = (sparse.diags(1/sf) @ x).tocsr()
        if normalization_method == 'log':
            x.data = np.log2(1+x.data)
    keep = np.asarray(x.sum(axis=0)).ravel() > 0
    if use_genes is not None:
        genes = _ids(use_genes, 'use_genes')
        if len(genes) == 0 or not genes.isin(a.var_names).all():
            raise ValueError('use_genes must name existing features')
        keep &= a.var_names.isin(genes)
    x = x[:, keep].tocsr()
    if k >= min(x.shape):
        raise ValueError('n_dims must be < min(cells, retained genes)')
    model = {}
    if method == 'LSI':
        cell_totals = np.asarray(x.sum(axis=1)).ravel()
        if np.any(cell_totals <= 0):
            raise ValueError('LSI selected features leave a zero library')
        frequency = np.asarray((x > 0).sum(axis=0)).ravel()
        x = (sparse.diags(1/cell_totals) @ x).tocsr()
        x.data = np.log1p(x.data*1e5)
        x = (x @ sparse.diags(np.log1p(a.n_obs/frequency))).tocsr()
        model.update(tfidf_cell_totals=cell_totals, tfidf_feature_frequency=frequency,
                     tfidf_scale_factor=1e5)
    coords, fitted = _svd(x, k, random_seed, center=method == 'PCA', scaling=method == 'PCA' and scaling)
    model.update(fitted)
    model.update(method=method, normalization_method=normalization_method, source=source,
                 feature_ids=a.var_names[keep].to_numpy(copy=True), seed=random_seed,
                 output_key=output_key, size_factor_column=size_factor_column,
                 pca_centered=method == 'PCA', schema_version='1.0')
    b = _target(a, inplace)
    b.obs[size_factor_column] = sf
    b.obsm[output_key] = coords
    b.uns[result_key] = model
    return b


@single_threaded
@accepts_sctidy_object
def reduce_monocle3_dimension(data: Data, *, reduction, output_key='X_monocle3_umap',
                     result_key='monocle3_umap', n_neighbors=15, min_dist=0.1,
                     metric='cosine', n_dims=2, random_seed=2016, inplace=False) -> Data:
    """Explicit deterministic umap-learn reduction, not R uwot coordinate parity.

    Single-thread seeded execution; no global RNG reset or automatic alignment.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    reduction : required
        Lowercase reduction name of the input embedding (e.g. ``'monocle3_pca'`` for
        ``obsm['X_monocle3_pca']``); storage keys such as ``'X_pca'`` are rejected.
    output_key : default 'X_monocle3_umap'
        ``obsm`` key for the UMAP coordinates.
    result_key : default 'monocle3_umap'
        ``uns`` key recording the embedding key, seed and UMAP parameters.
    n_neighbors : default 15
        UMAP neighbor count; integer >= 2 and smaller than the number of cells.
    min_dist : default 0.1
        UMAP ``min_dist``, in [0, 1].
    metric : default 'cosine'
        Distance metric passed to umap-learn.
    n_dims : default 2
        Number of output dimensions.
    random_seed : default 2016
        UMAP ``random_state`` and ``transform_seed``.
    inplace : default False
        If ``True``, write into ``data`` and return it; otherwise write into a copy.

    Returns
    -------
    AnnData (or ``sctidy_object``) with ``obsm[output_key]`` and ``uns[result_key]`` added.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_preprocessing import reduce_monocle3_dimension
    >>> reduced = reduce_monocle3_dimension(preprocessed, reduction='monocle3_pca', n_neighbors=15)
    """
    a = _prepare(data, inplace)
    _collision(a, obsm=[output_key], uns=[result_key])
    embedding_key = resolve_reduction(a, reduction)
    x = _embedding(a, embedding_key)
    random_seed = _integer(random_seed, 'random_seed'); dims = _integer(n_dims, 'n_dims', 1)
    k = _integer(n_neighbors, 'n_neighbors', 2)
    if k >= len(x) or not np.isfinite(min_dist) or not 0 <= min_dist <= 1:
        raise ValueError('n_neighbors must be < cells and min_dist in [0,1]')
    from umap import UMAP
    coords = UMAP(n_components=dims, n_neighbors=k, min_dist=min_dist,
                  metric=metric, random_state=random_seed, transform_seed=random_seed,
                  n_jobs=1, init='random').fit_transform(x)
    b = _target(a, inplace)
    b.obsm[output_key] = coords
    b.uns[result_key] = dict(embedding_key=embedding_key, seed=random_seed, n_neighbors=k,
                            min_dist=min_dist, metric=metric, backend='umap-learn',
                            output_key=output_key, n_dims=dims)
    return b
