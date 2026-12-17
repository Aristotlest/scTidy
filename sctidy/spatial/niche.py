"""Spatial niches from local cell-type composition (Seurat ``BuildNicheAssay`` port).

Port of Seurat 6.0.1 ``BuildNicheAssay`` (Seurat R/utilities.R; scaling from
src/data_manipulation.cpp ``FastSparseRowScale``; see ``docs/SPATIAL_NICHE.md``): for each cell the
labels of its ``n_neighbors`` nearest cells in physical space (the cell itself
included) are counted per label, every label column is centred and scaled over
cells with Seurat's sparse ``ScaleData`` arithmetic (clipped at 10), and the
scaled composition is clustered with R ``kmeans(nstart = 30)`` (Hartigan-Wong)
on R's ``set.seed`` random stream. Results are written to a detached copy by
default.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from sctidy._r.kmeans import r_kmeans
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core._adata_utils import _candidate, _native_adata as _native
from sctidy.core.tidy_object import sctidy_object
from sctidy._utils.checks import _bool_flag as _bool, _positive_int
from sctidy.spatial.banksy import _coordinates
from sctidy._utils.typing import Data
from sctidy.core._idents import resolve_groupby

__all__ = ['build_niche_assay']

_SCALE_MAX = 10.0


def _labels(a, groupby):
    """Cell labels and R ``sort(unique(labels))`` (present categories / sorted strings)."""
    if not isinstance(groupby, str) or groupby not in a.obs:
        raise ValueError('groupby must name an existing obs column')
    values = a.obs[groupby]
    if values.isna().any():
        raise ValueError('groupby contains missing labels')
    if isinstance(values.dtype, pd.CategoricalDtype):
        present = set(values.astype(object))
        groups = [c for c in values.cat.categories if c in present]
        labels = values.astype(object).to_numpy()
    else:
        labels = values.astype(str).to_numpy(dtype=object)
        groups = sorted(set(labels))
    return labels, groups


def _neighbor_counts(coords, onehot, k):
    """``FindNeighbors(coords, k.param = k)$nn %*% onehot`` with exact Euclidean kNN.

    Seurat sets ``k.param <- n - 1`` (with a warning) when ``n < k``. The query
    point itself is one of its ``k`` neighbours.
    """
    n = coords.shape[0]
    if n < k:
        warnings.warn('k.param set larger than number of cells. Setting k.param to number of '
                      'cells - 1.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        k = n - 1
    if k < 1:
        raise ValueError('a library needs at least two cells for niche counts')
    _, idx = cKDTree(coords).query(coords, k=k, workers=1)
    idx = np.asarray(idx).reshape(n, k)
    counts = np.zeros(onehot.shape, dtype=np.int64)
    for j in range(k):
        counts += onehot[idx[:, j]]
    return counts, k


def _seurat_sparse_scale(counts):
    """Seurat ``FastSparseRowScale`` (6.0.1 data_manipulation.cpp) per label column.

    ``mean = sum / n``, ``sigma = sqrt((sumsq - sum * sum / n) / (n - 1))``,
    ``(x - mean) * (1 / sigma)`` clipped above at 10; columns with zero sigma
    stay 0. Integer counts make the sums exact, so the arithmetic is identical.
    """
    x = counts.astype(np.float64)
    n = float(x.shape[0])
    total = x.sum(axis=0)
    sq = (x * x).sum(axis=0)
    mean = total / n
    with np.errstate(divide='ignore', invalid='ignore'):
        sigma = np.sqrt((sq - (total * total / n)) / (n - 1.0))
        valid = sigma > 0.0
        inv = np.where(valid, 1.0 / sigma, 0.0)
        scaled = (x - mean) * inv
    scaled = np.minimum(scaled, _SCALE_MAX)
    scaled[:, ~valid] = 0.0
    return scaled


@single_threaded
def build_niche_assay(data: Data, *, coordinate_key='spatial', groupby=None, library_column=None, n_neighbors=20,
                      n_niches=4, n_start=30, max_iter=10, random_seed=1, key_added='niches',
                      overwrite=False, inplace=False) -> Data:
    """Cluster cells into spatial niches by their neighbourhood label composition.

    Port of Seurat 6.0.1 ``BuildNicheAssay(object, fov, group.by = groupby,
    neighbors.k = n_neighbors, niches.k = n_niches)``. For every cell the
    ``n_neighbors`` nearest cells in ``obsm[coordinate_key]`` (exact Euclidean
    kNN, the cell itself included; ``n_neighbors - 1`` becomes ``n - 1`` with
    Seurat's warning when a library has fewer cells) are counted per label of
    ``groupby``; labels are the present categories in category order, or the
    sorted strings. Each label column of the count matrix is centred and scaled
    over all cells exactly as Seurat's sparse ``ScaleData`` (``scale.max = 10``,
    zero-variance columns set to 0), and the cells are clustered with R
    ``kmeans(centers = n_niches, nstart = n_start, iter.max = max_iter)``
    (Hartigan-Wong) after ``set.seed(random_seed)``. With one library this
    equals ``set.seed(random_seed); BuildNicheAssay(...)`` in R: Seurat itself
    draws its ``kmeans`` starts from the session RNG without a seed argument.

    ``library_column`` (optional) names an obs column of tissue sections: the
    neighbourhoods are then searched within each library only (no cross-library
    neighbours), while scaling and k-means run once over all cells so that niche
    labels are shared across libraries. Seurat's function handles one FOV at a
    time; the shared clustering is a scTidy extension. Neighbour ties at the
    ``n_neighbors``-th distance (coincident cells) follow cKDTree order and may
    differ from Seurat's Annoy index, which is approximate in general.

    Writes ``obs[key_added]`` (categorical niche ``'1'``..``str(n_niches)``),
    ``obsm[key_added + '_counts']`` (int64 cells x labels neighbourhood counts),
    ``obsm[key_added + '_scaled']`` (float64 scaled counts) and
    ``uns[key_added]`` (labels, k-means centers, withinss, tot_withinss, totss,
    betweenss, size, iter, ifault and the parameters). Existing destinations
    require ``overwrite=True``. Default returns a detached object of the input
    type; ``inplace=True`` writes into and returns the input. R k-means errors
    (empty cluster, fewer distinct rows than ``n_niches``) raise ``ValueError``;
    its warnings (non-convergence) are issued as ``UserWarning``.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    coordinate_key : default 'spatial'
        ``obsm`` key of finite real (x, y) coordinates with exactly two columns. Default
        ``'spatial'``, where the scTidy spatial readers (and scanpy) store coordinates.
    groupby : default None
        ``obs`` column of cell labels without missing values; label order is category order of
        present categories, or sorted strings. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    library_column : default None
        Optional ``obs`` column (no missing values) of tissue sections; neighbours are searched
        within each library only, while scaling and k-means run once over all cells so niche labels
        are shared.
    n_neighbors : default 20
        Positive integer number of neighbours including the cell itself; reduced to ``n - 1`` with
        a warning when a library has fewer cells.
    n_niches : default 4
        Integer >= 2, number of k-means clusters.
    n_start : default 30
        Positive integer number of k-means random starts.
    max_iter : default 10
        Positive integer maximum k-means iterations.
    random_seed : default 1
        Integer used with R ``set.seed`` semantics for the k-means starts.
    key_added : default 'niches'
        Nonblank string; writes ``obs[key_added]``, ``obsm['<key_added>_counts']``,
        ``obsm['<key_added>_scaled']`` and ``uns[key_added]``.
    overwrite : default False
        Bool; must be ``True`` to replace existing destinations.
    inplace : default False
        Bool; ``True`` writes into and returns the input (views rejected).

    Returns
    -------
    AnnData or ``sctidy_object`` (same type as input) with categorical ``obs[key_added]``
    (``'1'``..``str(n_niches)``), int64 neighbourhood counts and float64 scaled counts in ``obsm``,
    and ``uns[key_added]`` holding labels, k-means centers, ``withinss``, ``size``,
    ``tot_withinss``, ``totss``, ``betweenss``, ``iter``, ``ifault`` and the parameters.

    Examples
    --------
    >>> from sctidy.spatial.niche import build_niche_assay
    >>> spatial_niches = build_niche_assay(spatial, coordinate_key='spatial', groupby='celltype', library_column='library_id', n_niches=4)
    """
    groupby = resolve_groupby(data, groupby, caller='build_niche_assay')
    a = _native(data)
    _bool(overwrite, 'overwrite')
    _bool(inplace, 'inplace')
    if inplace and a.is_view:
        raise ValueError('inplace views are unsupported')
    if not isinstance(key_added, str) or not key_added.strip():
        raise ValueError('key_added must be a nonblank string')
    n_neighbors = _positive_int(n_neighbors, 'n_neighbors')
    n_niches = _positive_int(n_niches, 'n_niches', minimum=2)
    n_start = _positive_int(n_start, 'n_start')
    max_iter = _positive_int(max_iter, 'max_iter')
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, (int, np.integer)):
        raise ValueError('random_seed must be an integer (R set.seed semantics)')
    coords = _coordinates(a, coordinate_key)
    labels, groups = _labels(a, groupby)
    count_key, scaled_key = key_added + '_counts', key_added + '_scaled'
    if not overwrite and (key_added in a.obs or key_added in a.uns or count_key in a.obsm
                          or scaled_key in a.obsm):
        raise ValueError('existing niche destination requires overwrite=True')
    onehot = np.zeros((a.n_obs, len(groups)), dtype=np.int64)
    onehot[np.arange(a.n_obs), pd.Index(groups).get_indexer(labels)] = 1
    counts = np.zeros_like(onehot)
    used_k = {}
    if library_column is None:
        counts, used_k[None] = _neighbor_counts(coords, onehot, n_neighbors)
    else:
        if not isinstance(library_column, str) or library_column not in a.obs \
                or a.obs[library_column].isna().any():
            raise ValueError('library_column must name an obs column without missing values')
        libs = a.obs[library_column].astype(str).to_numpy(dtype=object)
        for lib in pd.unique(libs):
            ix = np.flatnonzero(libs == lib)
            counts[ix], used_k[str(lib)] = _neighbor_counts(coords[ix], onehot[ix], n_neighbors)
    scaled = _seurat_sparse_scale(counts)
    fit = r_kmeans(scaled, n_niches, nstart=n_start, iter_max=max_iter, seed=int(random_seed))
    niche = pd.Categorical([str(v) for v in fit['cluster']],
                           categories=[str(v) for v in range(1, n_niches + 1)])
    metadata = dict(
        method='Seurat 6.0.1 BuildNicheAssay port', groupby=groupby,
        coordinate_key=coordinate_key, groups=[str(g) for g in groups],
        n_neighbors=int(n_neighbors), n_niches=int(n_niches), n_start=int(n_start),
        max_iter=int(max_iter), random_seed=int(random_seed),
        neighbors='exact Euclidean kNN, self included',
        scaling='Seurat sparse ScaleData (center, scale, scale.max = 10)',
        kmeans='R stats::kmeans Hartigan-Wong, set.seed(random_seed)',
        counts_key=count_key, scaled_key=scaled_key,
        centers=fit['centers'], withinss=fit['withinss'], size=fit['size'].astype(np.int64),
        tot_withinss=float(fit['tot_withinss']), totss=float(fit['totss']),
        betweenss=float(fit['betweenss']), iter=int(fit['iter']), ifault=int(fit['ifault']))
    if library_column is None:
        metadata['n_neighbors_used'] = int(used_k[None])
    else:
        metadata['library_column'] = library_column
        metadata['n_neighbors_used'] = {k: int(v) for k, v in used_k.items()}
    target = a if inplace else _candidate(a)
    target.obs[key_added] = niche
    target.obsm[count_key] = counts
    target.obsm[scaled_key] = scaled
    target.uns[key_added] = metadata
    return data if inplace else (sctidy_object(target) if isinstance(data, sctidy_object) else target)
