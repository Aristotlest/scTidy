"""Explicit library-local coordinate graphs and descriptive spatial summaries.

kNN ties use cKDTree's deterministic selection on lexicographically sorted
observation IDs (not all equidistant neighbors); the union is symmetrized.
Distances are in caller-declared coordinate units, never inferred/rescaled.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

from sctidy.core._adata_utils import _native_adata as _native, _candidate
from sctidy.core.tidy_object import sctidy_object
from sctidy.core.single_cell import _source, _ids
from sctidy.core._sources import LOG1P, resolve_source
from sctidy.core._idents import resolve_groupby
from sctidy.core._library import resolve_library_column
from sctidy._utils.checks import _positive_int, _positive_real, _bool_flag as _bool
from sctidy._utils.tidy_table import _copy_metadata, _library_rows
from sctidy._utils._matrix import _dense_values
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy._utils.typing import Data

__all__ = ['build_spatial_neighbors', 'spatial_autocorrelation',
           'summarize_spatial_neighborhoods']


def _libraries(a, column):
    if column not in a.obs or a.obs[column].isna().any():
        raise ValueError('library_column must exist and contain no missing values')
    values = a.obs[column]
    return values.to_numpy(), list(pd.unique(values))


@single_threaded
def build_spatial_neighbors(data: Data, *, coordinate_key='spatial', library_column=None, key_added,
                            units, k=None, radius=None, overwrite=False, inplace=False) -> Data:
    """Build binary symmetric off-diagonal CSR graphs, independently per library.

    Exactly one of k/radius is required. k is capped at library size minus one;
    radius includes its boundary. Coincident observations remain distinct with
    zero physical distance, explicitly stored on the connectivity support.
    Default returns a detached object of the input type; inplace returns input.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object`` (backed and empty objects are rejected).
    coordinate_key : default 'spatial'
        ``obsm`` key holding finite real coordinates with at least two columns. Default
        ``'spatial'``, where the scTidy spatial readers (and scanpy) store coordinates.
    library_column : default None
        ``obs`` column identifying libraries/sections; must exist and have no missing values.
        Graphs are built separately per library. ``None`` takes the library column recorded on the
        object (``uns['sctidy']['spatial']['library_column']``: ``'library_id'``, written by
        ``read_visium``, ``read_visium_hd``, ``read_stereoseq`` and kept by subsetting, saving and
        ``run_samples_integration`` when every sample records it) and raises when none is recorded
        (single-cell objects record none).
    key_added : required
        Nonblank string; writes ``obsp['<key_added>_connectivities']``,
        ``obsp['<key_added>_distances']`` and metadata in ``uns[key_added]``.
    units : required
        Nonblank string describing the coordinate units; recorded in metadata, no conversion is
        done.
    k : default None
        Positive integer number of nearest neighbours (capped at library size minus one). Exactly
        one of ``k`` or ``radius`` is required.
    radius : default None
        Positive real radius in coordinate units; the boundary is included. Exactly one of ``k`` or
        ``radius`` is required.
    overwrite : default False
        Bool; must be ``True`` to replace an existing ``uns[key_added]`` or either ``obsp`` graph.
    inplace : default False
        Bool; ``True`` writes into the input (views rejected) and returns it.

    Returns
    -------
    AnnData or ``sctidy_object`` (same type as input) with the two ``obsp`` graphs and
    ``uns[key_added]`` metadata (``connectivities_key``, ``distances_key``, ``coordinate_key``,
    ``library_column``, ``units``, ``method`` ``'knn'``/``'radius'``, ``parameter``,
    ``tie_policy``, ``coordinate_conversion``).

    Examples
    --------
    >>> from sctidy.spatial.analysis import build_spatial_neighbors
    >>> spatial_nn = build_spatial_neighbors(spatial, coordinate_key='spatial', key_added='spatial_knn', units='pixel', k=6)
    """
    a = _native(data)
    library_column = resolve_library_column(a, library_column, caller='build_spatial_neighbors')
    _bool(overwrite, 'overwrite')
    _bool(inplace, 'inplace')
    if inplace and a.is_view:
        raise ValueError('inplace views are unsupported')
    if not isinstance(key_added, str) or not key_added.strip():
        raise ValueError('key_added must be a nonblank string')
    if not isinstance(units, str) or not units.strip():
        raise ValueError('units must explicitly describe the coordinate units')
    if (k is None) == (radius is None):
        raise ValueError('provide exactly one of k or radius')
    if k is not None:
        k = _positive_int(k, 'k')
    if radius is not None:
        radius = _positive_real(radius, 'radius')
    libs, levels = _libraries(a, library_column)
    if coordinate_key not in a.obsm:
        raise ValueError('unknown coordinate_key')
    coords = np.asarray(a.obsm[coordinate_key])
    if (coords.ndim != 2 or coords.shape[1] < 2 or coords.dtype.kind not in 'iuf'
            or not np.isfinite(coords).all()):
        raise ValueError('coordinates must be finite real numeric with at least two dimensions')
    coords = coords.astype(float)
    ck, dk = key_added + '_connectivities', key_added + '_distances'
    if not overwrite and (key_added in a.uns or ck in a.obsp or dk in a.obsp):
        raise ValueError('existing graph destination requires overwrite=True')
    rows, cols = [], []
    for lib, ix in _library_rows(libs).items():
        ix = ix[np.argsort(a.obs_names.to_numpy()[ix], kind='stable')]
        if len(ix) < 2:
            continue
        tree = cKDTree(coords[ix])
        if k is not None:
            # Query only O(n*k) candidates, never an n-by-n distance matrix.
            count = min(k + 1, len(ix))
            step = max(1, 262144 // count)
            for start in range(0, len(ix), step):
                block = ix[start:start + step]
                _, neighbors = tree.query(coords[block], k=count, workers=1)
                # With ties a point can be missing from its own neighbor list.
                keep = neighbors != np.arange(start, start + len(block))[:, None]
                keep[:, -1] &= ~keep[:, :-1].all(axis=1)
                rows.extend(np.repeat(block, count - 1).tolist())
                cols.extend(ix[neighbors[keep]].tolist())
        else:
            # A dense radius graph necessarily has O(n^2) output edges, not a
            # dense fallback. Enumerate one neighborhood at a time.
            for j in range(len(ix)):
                neighbors = [v for v in tree.query_ball_point(coords[ix[j]], radius, workers=1) if v != j]
                rows.extend([int(ix[j])] * len(neighbors))
                cols.extend(ix[neighbors].tolist())
    w = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(a.n_obs, a.n_obs))
    w = w.maximum(w.T)
    w.setdiag(0)
    w.eliminate_zeros()
    w.data[:] = 1
    rr, cc = w.nonzero()
    distances = np.linalg.norm(coords[rr] - coords[cc], axis=1)
    if not np.isfinite(distances).all():
        raise ValueError('coordinate distance overflow')
    d = sparse.csr_matrix((distances, (rr, cc)), shape=w.shape)
    metadata = dict(connectivities_key=ck, distances_key=dk,
                    coordinate_key=coordinate_key, library_column=library_column,
                    units=units, method='knn' if k is not None else 'radius',
                    parameter=k if k is not None else radius,
                    tie_policy='cKDTree selection on sorted obs IDs; symmetric union',
                    coordinate_conversion='none')
    # Compute and validate everything before modifying the input.
    target = a if inplace else _candidate(a)
    target.obsp[ck] = w
    target.obsp[dk] = d
    target.uns[key_added] = metadata
    return data if inplace else (sctidy_object(target) if isinstance(data, sctidy_object) else target)


def _graph(a, graph_key, library_column):
    libs, levels = _libraries(a, library_column)
    if graph_key not in a.obsp or not sparse.issparse(a.obsp[graph_key]):
        raise ValueError('graph_key must explicitly name a sparse obsp graph')
    if a.obsp[graph_key].dtype.kind not in 'biuf':
        raise ValueError('graph must have real binary connectivity weights')
    w = a.obsp[graph_key].astype(float).tocsr(copy=True)
    w.sum_duplicates()
    w.eliminate_zeros()
    if not np.isfinite(w.data).all() or np.any(w.data != 1):
        raise ValueError('graph must have finite binary connectivity weights')
    if (w != w.T).nnz:
        raise ValueError('graph must be symmetric')
    r, c = w.nonzero()
    if np.any(libs[r] != libs[c]):
        raise ValueError('cross-library graph edges are forbidden')
    # Ignore self loops for both summaries.
    w.setdiag(0)
    w.eliminate_zeros()
    return w, libs, levels


def _bh_full(p):
    out = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid], kind='stable')]
    if len(order):
        adjusted = p[order] * len(p) / np.arange(1, len(order) + 1)
        out[order] = np.minimum(1, np.minimum.accumulate(adjusted[::-1])[::-1])
    return out


@single_threaded
def spatial_autocorrelation(data, *, source=None, graph_key, library_column=None,
                            features, n_permutations, random_seed):
    """Global Moran I per library/feature, excluding isolates; no patient inference.

    Positive-autocorrelation right-tail tests share seeded permutations across features.
    BH uses the full requested feature family per library, including undefined
    tests in the family size. Feature IDs and request order are preserved.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object``.
    source : default None
        Expression source: ``'X'``, ``'layer:<key>'`` or ``'raw'``; must be real numeric in-memory
        storage, and requested features must be finite. ``None`` picks the one source registered as
        natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
        ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces
        LogNormalize); among several the object default (``set_default_source``) chooses, otherwise
        it raises, as it does when there is none. Seurat's default input is ``scale.data``; Moran I
        does not change when a feature is shifted or multiplied by a positive constant, so log1p
        values give the same result as per-feature scaled values without clipping or regression.
    graph_key : required
        ``obsp`` key of a sparse, finite, binary (weights 1), symmetric graph with no cross-library
        edges; self loops are ignored.
    library_column : default None
        ``obs`` column identifying libraries; no missing values. ``None`` takes the library column
        recorded on the object (``uns['sctidy']['spatial']['library_column']``: ``'library_id'``,
        written by ``read_visium``, ``read_visium_hd``, ``read_stereoseq`` and kept by subsetting,
        saving and ``run_samples_integration`` when every sample records it) and raises when none
        is recorded (single-cell objects record none).
    features : required
        Nonempty list of exact source feature IDs; request order is preserved.
    n_permutations : required
        Non-negative integer number of permutations; ``0`` skips permutation p-values (``p_value``
        is NaN).
    random_seed : required
        Non-negative integer seed for the permutation RNG.

    Returns
    -------
    DataFrame with one row per library x feature and columns ``library``, ``feature_id``, ``n_obs``
    (non-isolated observations), ``S0`` (sum of weights), ``morans_I``, ``p_value``, ``fdr``.
    Undefined tests (n < 3, no edges or constant values) are NaN.

    Examples
    --------
    >>> from sctidy.spatial.analysis import spatial_autocorrelation
    >>> morans = spatial_autocorrelation(spatial_nn, source='layer:lognorm', graph_key='spatial_knn_connectivities', features=['IFIT1', 'ISG15'], n_permutations=199, random_seed=0)
    """
    a = _native(data)
    b = _positive_int(n_permutations, 'n_permutations', minimum=0)
    random_seed = _positive_int(random_seed, 'random_seed', minimum=0)
    library_column = resolve_library_column(a, library_column, caller='spatial_autocorrelation')
    w, libs, levels = _graph(a, graph_key, library_column)
    source = resolve_source(a, source, LOG1P)
    x, var = _source(a, source)
    names = _ids(features, 'features')
    if not len(names) or not names.isin(var.index).all():
        raise ValueError('features must be nonempty exact source feature IDs')
    if not (sparse.issparse(x) or isinstance(x, np.ndarray)) or x.dtype.kind not in 'iuf':
        raise ValueError('expression source must be real numeric in-memory storage')
    if sparse.issparse(x):
        x = x.tocsc()
    # Validate requested expression even at isolates; never silently drop NaNs.
    for j in var.index.get_indexer(names):
        column = x[:, j]
        values = column.data if sparse.issparse(column) else column
        if not np.isfinite(values).all():
            raise ValueError('requested expression contains nonfinite values')
    rows = []
    for lib, ix in _library_rows(libs).items():
        local = w[ix][:, ix]
        active = np.asarray(local.sum(axis=1)).ravel() > 0
        ix = ix[active]
        local = local[active][:, active]
        n, s0 = len(ix), float(local.sum())
        first = len(rows)
        for name, j in zip(names, var.index.get_indexer(names)):
            col = x[ix, j]
            y = np.asarray(_dense_values(col), dtype=float).ravel()
            z = y - y.mean() if n else y
            denom = float(z @ z)
            value, p = np.nan, np.nan
            if n >= 3 and s0 > 0 and denom > 0 and not np.all(y == y[0]):
                def statistic(v):
                    return float(n / s0 * (v @ (local @ v)) / denom)
                value = statistic(z)
                if b:
                    # Replay one common permutation stream without storing b x n indices.
                    rng = np.random.default_rng(random_seed)
                    exceed = sum(statistic(rng.permutation(z)) >= value for _ in range(b))
                    p = (1 + exceed) / (b + 1)
            rows.append(dict(library=lib, feature_id=name, n_obs=n, S0=s0,
                             morans_I=value, p_value=p))
        q = _bh_full(np.array([r['p_value'] for r in rows[first:]]))
        for row, adjusted in zip(rows[first:], q):
            row['fdr'] = adjusted
    return pd.DataFrame(rows)


@sctidy_io
@single_threaded
def summarize_spatial_neighborhoods(data, *, graph_key, library_column=None, annotation_column=None):
    """Long observed neighbor counts, not enrichment or a significance test.

    Return named tables so the complete, detached original obs metadata is kept
    without colliding with reserved result-column names. Missing labels are not
    categories; a valid numeric zero is. Proportions divide by labeled neighbors.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object``.
    graph_key : required
        ``obsp`` key of a sparse binary symmetric graph without cross-library edges (self loops
        ignored).
    library_column : default None
        ``obs`` column identifying libraries; used to validate that no edge crosses libraries.
        ``None`` takes the library column recorded on the object
        (``uns['sctidy']['spatial']['library_column']``: ``'library_id'``, written by
        ``read_visium``, ``read_visium_hd``, ``read_stereoseq`` and kept by subsetting, saving and
        ``run_samples_integration`` when every sample records it) and raises when none is recorded
        (single-cell objects record none).
    annotation_column : default None
        ``obs`` column with neighbour labels. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.

    Returns
    -------
    dict with ``neighborhoods`` (long DataFrame with ``obs_id``, ``neighbor_group``,
    ``neighbor_count``, ``n_neighbors``, ``n_labeled_neighbors``, ``proportion``) and ``obs``
    (detached copy of the input ``obs``).

    Examples
    --------
    >>> from sctidy.spatial.analysis import summarize_spatial_neighborhoods
    >>> nbhd = summarize_spatial_neighborhoods(spatial_nn, graph_key='spatial_knn_connectivities', annotation_column='celltype')
    """
    a = _native(data)
    caller = 'summarize_spatial_neighborhoods'
    library_column = resolve_library_column(a, library_column, caller=caller)
    annotation_column = resolve_groupby(a, annotation_column, name='annotation_column', caller=caller)
    w, _, _ = _graph(a, graph_key, library_column)
    if annotation_column not in a.obs:
        raise ValueError('unknown annotation_column')
    labels = a.obs[annotation_column]
    groups = list(pd.unique(labels.dropna()))
    valid = labels.notna().to_numpy()
    totals = np.asarray(w.sum(axis=1)).ravel().astype(int)
    labeled = np.asarray(w @ valid.astype(int)).ravel().astype(int)
    rows = []
    for group in groups:
        mask = labels.eq(group).fillna(False).to_numpy(dtype=bool)
        counts = np.asarray(w @ mask.astype(int)).ravel().astype(int)
        for i, obs_id in enumerate(a.obs_names):
            rows.append(dict(obs_id=obs_id, neighbor_group=group,
                             neighbor_count=counts[i], n_neighbors=totals[i],
                             n_labeled_neighbors=labeled[i],
                             proportion=counts[i] / labeled[i] if labeled[i] else np.nan))
    table = pd.DataFrame(rows, columns=['obs_id', 'neighbor_group', 'neighbor_count',
                                      'n_neighbors', 'n_labeled_neighbors', 'proportion'])
    if len(table):
        order = {name: i for i, name in enumerate(a.obs_names)}
        table = table.sort_values('obs_id', key=lambda s: s.map(order), kind='stable').reset_index(drop=True)
    return {'neighborhoods': table, 'obs': _copy_metadata(a.obs)}
