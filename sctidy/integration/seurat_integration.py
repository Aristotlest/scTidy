"""Native Seurat 6.0.1 IntegrateLayers CCA/RPCA integration (LogNormalize, exact mode).

Ports CCAIntegration/RPCAIntegration -> FindIntegrationAnchors ->
IntegrateEmbeddings (PairwiseIntegrateReference/MapQueryData -> RunIntegration)
of Seurat 6.0.1 (R 4.6.2). Source-derived semantics; see
licenses/seurat6/NOTICE.md and docs/SEURAT_INTEGRATION.md. No R runtime bridge.

Exact mode replaces the randomized/approximate steps of the R defaults: exact
SVD instead of irlba (CCA) and EigenGramPCA (RPCA), exact Euclidean nearest
neighbours instead of Annoy. Everything else follows the R code path.
"""
import numbers

import numpy as np
import pandas as pd
from scipy import sparse
from sctidy._utils._neighbors import _knn, _KNN_BLOCK

from sctidy.core._api_utils import resolve_reduction
from sctidy.core._artifacts import record_default_reduction
from sctidy._r.hclust import r_hclust
from sctidy.core._threads import single_threaded
from sctidy.core import _registry
from sctidy.core._adata_utils import _native_adata as _native
from sctidy.integration.harmony import _batch, _protected
from sctidy.core._adata_utils import _copy_uns
from sctidy._utils.checks import _mapping
from sctidy.core._adata_utils import _dense, _source_axis as _source
from sctidy._utils.checks import _positive_int as _integer
from sctidy._utils.checks import _bool_flag as _bool, _positive_real
from sctidy.core._adata_utils import _target
from sctidy.core.single_cell import _ids, _writable
from sctidy._utils.tidy_table import _metadata_columns as _columns
from sctidy._utils.checks import _warn_user as _warn

__all__ = ['run_seurat_integration']
SEURAT_VERSION = '6.0.1'
_METHODS = {m: f'seurat_{SEURAT_VERSION}_log_normalize_{m}_integration_exact_v1'
            for m in ('cca', 'rpca')}


def _top_dim_features(loadings, max_features=200):
    """Seurat TopDimFeatures/Top(balanced=TRUE), features.per.dim=100, max.features.

    R round uses ties-to-even; the feature cap is strictly exclusive.
    Return indices into the PCA feature axis, preserving first occurrence.
    """
    p, d = loadings.shape

    def top(n):
        n = min(n, p)
        result = []
        for pc in range(d):
            values = loadings[:, pc]
            if n == 1:
                indices = np.argsort(np.abs(values), kind='stable')[::-1][:1]
            else:
                count = int(np.rint(n / 2))
                order = np.argsort(-values, kind='stable')
                positive, negative = order[:count], order[-count:][::-1]
                if positive[-1] == negative[-1]:
                    negative = negative[:-1]
                indices = np.r_[positive, negative]
            result.extend(indices)
        return np.asarray(list(dict.fromkeys(result)), dtype=np.intp)

    choices = [top(n) for n in range(1, 101)]
    eligible = [len(x) for x in choices if len(x) < max(2*d, max_features)]
    if not eligible:
        raise ValueError('no TopDimFeatures below max.features')
    return choices[int(np.argmax(eligible))]


def _l2norm(x):
    # Seurat L2Norm: divide rows by their L2 norm; non-finite results become 0.
    with np.errstate(divide='ignore', invalid='ignore'):
        out = x / np.sqrt((x * x).sum(axis=1))[:, None]
    out[~np.isfinite(out)] = 0.
    return out


_SCALE_BLOCK = 4096


def _scale(x):
    """Seurat 6.0.1 ScaleData fast path (FastSparseRowScale / FastDenseRowScale,
    do.center, do.scale, scale.max=10) on a cells x features matrix whose rows are
    in the order Seurat sums them (layer columns).

    Same arithmetic as the C++: per-feature sequential sums of x and x*x over the
    cells (np.cumsum is a sequential accumulation; adding the structural zeros the
    sparse kernel skips is exact), mean = sum/n, sigma =
    sqrt((sumsq - sum*sum/n)/(n-1)), value = (x - mean) * (1/sigma), upper-only clip
    at 10; rows with sigma not > 0 (or NaN) are 0. Bitwise agreement matters
    because Seurat's zero-variance screens test the scaled values exactly
    (see _rowvar_is_zero)."""
    n, p = x.shape
    total, squares = np.zeros(p), np.zeros(p)
    for start in range(0, n, _SCALE_BLOCK):
        block = x[start:start + _SCALE_BLOCK]
        total = np.cumsum(np.vstack([total, block]), axis=0)[-1]
        squares = np.cumsum(np.vstack([squares, block * block]), axis=0)[-1]
    mean = total / n
    with np.errstate(invalid='ignore'):
        sigma = np.sqrt((squares - total * total / n) / (n - 1))
    valid = sigma > 0
    inverse = np.zeros(p)
    inverse[valid] = 1. / sigma[valid]
    out = (x - mean) * inverse
    out[:, ~valid] = 0.
    return np.minimum(out, 10.)


def _rowvar_is_zero(scaled):
    """Seurat RowVar(x) == 0 for the feature columns of one object's scale.data
    (cells x features), as used by CheckFeatures (CCA) and PrepDR (RPCA).

    The C++ copies each row to an Eigen ArrayXd ``r`` and returns
    ``(r - r.mean()).square().sum() / (n - 1)``. A non-constant row is never 0. For
    a row of one repeated value c the result is 0 iff ``(c - mean)**2 == 0``, where
    ``mean = r.sum() / n`` and ``r.sum()`` is Eigen's LinearVectorizedTraversal
    redux on the aligned contiguous copy: two packet accumulators stepping over
    2-packet chunks, the remaining full packet, the horizontal packet reduction,
    then a scalar tail. Emulated here for packet size 2 doubles (SSE2), which is the
    reference x86-64 build of Seurat 6.0.1 (r46 oracle environment; checked against
    ``Seurat:::RowVar`` on constant rows). A Seurat build with AVX packets (4
    doubles) can decide differently."""
    n = scaled.shape[0]
    first = scaled[0]
    constant = (scaled == first).all(axis=0)
    c = first[constant]
    if n < 2:
        total = c.copy()
    else:
        aligned = (n // 2) * 2
        if aligned > 2:
            aligned2 = (aligned // 4) * 4
            lane = c.copy()
            for _ in range(aligned2 // 4 - 1):
                lane = lane + c                 # packet_res0 and packet_res1 lanes are equal
            lane = lane + lane                  # packet_res0 + packet_res1
            if aligned > aligned2:
                lane = lane + c                 # remaining packet
        else:
            lane = c.copy()
        total = lane + lane                     # predux of two equal lanes
        if n > aligned:
            total = total + c                   # scalar tail
    delta = c - total / n
    zero = np.zeros(scaled.shape[1], dtype=bool)
    zero[np.flatnonzero(constant)] = delta * delta == 0
    return zero


def _standardize(z):
    # Seurat C++ Standardize: center/scale each cell over features (n-1 sd).
    spread = z.std(axis=1, ddof=1, keepdims=True)
    if np.any(spread == 0) or not np.isfinite(spread).all():
        raise ValueError('a cell is constant over the CCA features; Seurat Standardize is undefined')
    return (z - z.mean(axis=1, keepdims=True)) / spread


def _cross_svd(a1, a2, d):
    """Leading d singular triplets of a1 @ a2.T through thin QR factors (exact up
    to rounding; rank <= number of features)."""
    q1, r1 = np.linalg.qr(a1)
    q2, r2 = np.linalg.qr(a2)
    u, singular, vt = np.linalg.svd(r1 @ r2.T)
    if len(singular) < d or singular[d - 1] <= np.finfo(float).eps * max(len(a1), len(a2)) * singular[0]:
        raise ValueError('requested CCA dimensions exceed the numerical rank of the cross product; lower dims')
    return q1 @ u[:, :d], q2 @ vt[:d].T


def _anchor_pairs(ab, ba, ka):
    # FindAnchorPairs: cells1 in order; which(arr.ind=TRUE) traverses rank first.
    pairs = []
    for i in range(len(ab)):
        for rank in range(ka):
            for j in ab[i, :ka]:
                if ba[j, rank] == i:
                    pairs.append((i, j))
    if not pairs:
        raise ValueError('no reciprocal anchors found between a pair of batches')
    return np.asarray(pairs, dtype=np.intp)


def _scores(pairs, aa, ab, ba, bb, ks):
    # ScoreAnchors/CountAnchorSharedNeighbors, then type-7 0.01/0.9 quantile rescale.
    n1 = len(aa)
    raw = np.array([len(set(np.r_[aa[i, :ks], ab[i, :ks] + n1]) &
                        set(np.r_[ba[j, :ks], bb[j, :ks] + n1])) for i, j in pairs], dtype=float)
    low, high = np.quantile(raw, [.01, .9], method='linear')
    if high == low:
        raise ValueError('degenerate anchor score quantiles (Seurat yields undefined scores)')
    return np.clip((raw - low) / (high - low), 0, 1)


def _rank_check(singular, d, shape, which):
    if len(singular) < d or singular[d - 1] <= np.finfo(float).eps * max(shape) * singular[0]:
        raise ValueError(f'requested PCA dimensions exceed the numerical rank of {which}; lower dims')


def _find_anchors(method, expr, scaled, batches, pairs, d, ka, ks, k_filter, max_features, l2):
    """FindIntegrationAnchors for the listed (i, j) pairs.

    Returns rows (cell1, cell2, score, dataset1, dataset2) with 0-based
    within-dataset cells, the pair rows followed by the swapped copy."""
    k = max(ka, ks)
    internal, pca = {}, {}
    if method == 'rpca':
        # RPCAIntegration: per-batch ScaleData + RunPCA(npcs=max(dims)); PrepDR drops
        # zero-variance (all-zero in this batch) features; uncentered exact SVD.
        for b, cells in enumerate(batches):
            sb, keep = scaled[b]
            u, singular, vt = np.linalg.svd(sb[:, keep], full_matrices=False)
            _rank_check(singular, d, sb.shape, f'batch {b + 1} scale.data')
            emb, load = u[:, :d] * singular[:d], vt[:d].T
            pca[b] = (emb, load, keep)
            internal[b] = _knn(emb, emb, k + 1)[0]
    rows, counts, few, many = [], [], False, False
    for i, j in pairs:
        n1 = len(batches[i])
        if method == 'cca':
            # RunCCA: CheckFeatures on object1 then object2 scale.data (RowVar == 0 dropped).
            features = np.flatnonzero(~(scaled[1][i] | scaled[1][j]))
            if not len(features):
                raise ValueError(f'no feature has nonzero variance in both batches {i + 1} and {j + 1}')
            if len(features) / scaled[0].shape[1] < .1:
                many = True
            if len(features) < 50:
                few = True
            s1, s2 = scaled[0][batches[i]][:, features], scaled[0][batches[j]][:, features]
            u, v = _cross_svd(_standardize(s1), _standardize(s2), d)
            ccv = np.vstack([u, v])
            ccv[:, ccv[0] < 0] *= -1   # RunCCA: first cell of object1 nonnegative
            space = _l2norm(ccv) if l2 else ccv
            e1, e2 = space[:n1], space[n1:]
            aa, bb = _knn(e1, e1, k + 1)[0], _knn(e2, e2, k + 1)[0]
            ab, ba = _knn(e2, e1, k)[0], _knn(e1, e2, k)[0]
        else:
            (emb1, load1, keep1), (emb2, load2, keep2) = pca[i], pca[j]
            common = keep1 & keep2
            # ReciprocalProject(do.scale=FALSE, do.center=FALSE, slot='scale.data').
            proj1 = scaled[i][0][:, common] @ load2[common[keep2]]
            proj2 = scaled[j][0][:, common] @ load1[common[keep1]]
            ref, qry = np.vstack([emb1, proj2]), np.vstack([proj1, emb2])
            if l2:
                ref = _l2norm(ref / ref.std(axis=0, ddof=1))
                qry = _l2norm(qry / qry.std(axis=0, ddof=1))
            aa, bb = internal[i], internal[j]
            ab = _knn(qry[n1:], qry[:n1], k)[0]
            ba = _knn(ref[:n1], ref[n1:], k)[0]
        found = _anchor_pairs(ab, ba, ka)
        if k_filter is not None:
            n2 = len(batches[j])
            if min(n1, n2) < k_filter:
                _warn('Number of anchor cells is less than k.filter. Retaining all anchors.')
            else:
                # ProjectDim(overwrite=TRUE): loadings = combined scale.data %*% raw CCA.
                loadings = np.vstack([s1, s2]).T @ ccv
                top = _top_dim_features(loadings, max_features=max_features)
                if len(top) == 2:
                    raise ValueError('TopDimFeatures returned exactly two features; Seurat FilterAnchors fails here')
                columns = features[top]
                x1, x2 = _l2norm(expr[batches[i]][:, columns]), _l2norm(expr[batches[j]][:, columns])
                nn = _knn(x2, x1, k_filter)[0]
                found = found[np.any(nn[found[:, 0]] == found[:, 1, None], axis=1)]
                if not len(found):
                    raise ValueError('no anchors remain after k_filter')
        score = _scores(found, aa, ab, ba, bb, ks)
        counts.append([i, j, len(found)])
        rows.append(np.column_stack([found[:, 0], found[:, 1], score,
                                     np.full(len(found), i), np.full(len(found), j)]))
    if many:
        _warn('More than 10% of provided features filtered out. Please check that the given features '
              'are present in the scale.data slot for both the assays provided here and that they '
              'have non-zero variance.')
    if few:
        _warn('Fewer than 50 features used as input for CCA.')
    table = np.vstack(rows)
    swapped = table[:, [1, 0, 2, 4, 3]]
    table = np.vstack([table, swapped])
    anchors = pd.DataFrame({'cell1': table[:, 0].astype(np.intp), 'cell2': table[:, 1].astype(np.intp),
                            'score': table[:, 2], 'dataset1': table[:, 3].astype(np.intp),
                            'dataset2': table[:, 4].astype(np.intp)})
    return anchors, counts


def _run_integration(anchors, offsets, ref_ids, ref_data, query_ids, query_data, k_weight, sd_weight):
    """RunIntegration with weight.reduction=NULL, dims=NULL (weights in the current
    query values); returns the corrected query rows in query order."""
    if len(anchors) < k_weight:
        _warn('Number of anchors is less than k.weight. Lowering k.weight for sample pair.')
        k_weight = len(anchors)
    ref_pos = pd.Index(ref_ids).get_indexer(offsets[anchors.dataset1.to_numpy()] + anchors.cell1.to_numpy())
    query_pos = pd.Index(query_ids).get_indexer(offsets[anchors.dataset2.to_numpy()] + anchors.cell2.to_numpy())
    if (ref_pos < 0).any() or (query_pos < 0).any():
        raise RuntimeError('anchor cell outside the merged objects')
    matrix = query_data[query_pos] - ref_data[ref_pos]          # FindIntegrationMatrix
    cells = pd.unique(query_pos)                                # anchors.cells2 (anchor order)
    if len(cells) < k_weight:
        raise ValueError(f'Number of anchor cells is less than k.weight. Consider lowering k.weight to '
                         f'less than {len(cells)} or increase k.anchor.')
    if k_weight < 2:
        raise ValueError('effective k.weight below 2; Seurat integration weights are undefined')
    index, distance = _knn(query_data[cells], query_data, k_weight)
    if np.any(distance[:, -1] == 0):
        raise ValueError('zero kth-anchor distance; Seurat weighting is undefined')
    affinity = 1 - distance / distance[:, -1, None]
    groups = {cell: np.flatnonzero(query_pos == cell) for cell in cells}
    groups = [groups[cell] for cell in cells]
    score = anchors.score.to_numpy()
    scale = (2 / sd_weight) ** 2
    rows, cols, values = [], [], []
    for col in range(len(query_data)):          # FindWeightsC
        used = 0
        for rank in range(k_weight):
            for row in groups[index[col, rank]]:
                if used == k_weight:
                    break
                rows.append(row); cols.append(col)
                values.append(1 - np.exp(-affinity[col, rank] * score[row] / scale))
                used += 1
            if used == k_weight:
                break
    weights = sparse.csc_matrix((values, (rows, cols)), shape=(len(anchors), len(query_data)))
    sums = np.asarray(weights.sum(axis=0)).ravel()
    if np.any(sums <= 0) or not np.isfinite(sums).all():
        raise ValueError('zero/nonfinite total anchor weight for a query cell; Seurat weights are undefined')
    weights = weights @ sparse.diags(1 / sums)
    return query_data - np.asarray(weights.T @ matrix)          # IntegrateDataC


def _parse_row(tree, row):
    out = []
    for value in tree[row]:
        out.extend(_parse_row(tree, value - 1) if value > 0 else [-value])
    return out


def _integrate(anchors, batches, orig, references, tree, k_weight, sd_weight, preserve_order):
    sizes = np.array([len(b) for b in batches])
    offsets = np.r_[0, np.cumsum(sizes)[:-1]]
    objects = {-(b + 1): (offsets[b] + np.arange(sizes[b]), orig[batches[b]]) for b in range(len(batches))}
    if len(references) == 1:
        ref_ids, ref_data = objects[-(references[0] + 1)]
    else:
        tree = tree.copy()
        for ii in range(len(tree)):
            a, b = tree[ii]
            if not preserve_order and len(objects[b][0]) > len(objects[a][0]):
                a, b = b, a
                tree[ii] = (a, b)
            datasets1 = _parse_row(tree, a - 1) if a > 0 else [-a]
            datasets2 = _parse_row(tree, b - 1) if b > 0 else [-b]
            use = (anchors.dataset1.isin(np.array(datasets1) - 1) &
                   anchors.dataset2.isin(np.array(datasets2) - 1)).to_numpy()
            (ids1, data1), (ids2, data2) = objects.pop(a), objects.pop(b)
            corrected = _run_integration(anchors[use], offsets, ids1, data1, ids2, data2,
                                         k_weight, sd_weight)
            objects[ii + 1] = (np.r_[ids1, ids2], np.vstack([data1, corrected]))
        ref_ids, ref_data = objects.pop(len(tree))
        order = np.concatenate([offsets[r] + np.arange(sizes[r]) for r in references])
        ref_data = ref_data[pd.Index(ref_ids).get_indexer(order)]
        ref_ids = order
    out_ids, out_data = [], []
    for q in sorted(set(range(len(batches))) - set(references)):   # MapQueryData
        use = (anchors.dataset1.isin(references) & (anchors.dataset2 == q)).to_numpy()
        ids2, data2 = objects[-(q + 1)]
        out_ids.append(ids2)
        out_data.append(_run_integration(anchors[use], offsets, ref_ids, ref_data, ids2, data2,
                                         k_weight, sd_weight))
    ids, values = np.concatenate(out_ids + [ref_ids]), np.vstack(out_data + [ref_data])
    result = np.empty_like(values)
    result[ids] = values
    return result, tree


def _sample_tree(anchors, sizes, references):
    # CountAnchors (lower triangle) -> [ref, ref] -> hclust(as.dist(1/sim)) -> AdjustSampleTree.
    m = len(references)
    distance = np.zeros((m, m))
    for a in range(m):
        for b in range(a):
            i, j = references[a], references[b]
            count = (anchors.dataset1.isin([i, j]) & anchors.dataset2.isin([i, j])).sum()
            if count == 0:
                raise ValueError('a pair of reference batches has no anchors; Seurat cannot build the sample tree '
                                 '(supply sample_tree or adjust the anchor parameters)')
            distance[a, b] = distance[b, a] = 1 / (count / min(sizes[i], sizes[j]))
    merge = r_hclust(distance, 'complete')[0]
    return np.where(merge < 0, -(np.asarray(references)[np.abs(merge) - 1] + 1), merge)


def _user_tree(value, references):
    tree = np.asarray(value)
    m = len(references)
    if (tree.dtype.kind not in 'iu' or tree.ndim != 2 or tree.shape != (m - 1, 2)):
        raise ValueError(f'sample_tree must be an integer ({m - 1}, 2) R merge matrix over the reference batches')
    leaves, steps = [], []
    for row, pair in enumerate(tree.tolist()):
        for value in pair:
            if value < 0:
                leaves.append(-value)
            elif value == 0 or value > row:
                raise ValueError('sample_tree positive entries must refer to earlier rows (1-based)')
            else:
                steps.append(value)
    if sorted(leaves) != [r + 1 for r in references] or sorted(steps) != list(range(1, m - 1)):
        raise ValueError('sample_tree must merge every reference batch (negative 1-based batch order) and '
                         'every earlier merge exactly once')
    return tree.astype(np.int64)


@single_threaded
def run_seurat_integration(data, *, source=None, batch_column, method='cca', reduction='pca',
                           features=None, dims=30, k_anchor=5, k_score=30, k_filter=None,
                           max_features=200, l2_norm=True, dims_to_integrate=None,
                           k_weight=100, sd_weight=1., reference=None, sample_tree=None,
                           preserve_order=False, weight_reduction=None,
                           normalization_method='LogNormalize', nn_method='exact',
                           key_added=None, overwrite=False, inplace=False,
                           max_dense_bytes=4294967296, scale_source=None):
    """Seurat 6.0.1 ``IntegrateLayers(method = CCAIntegration | RPCAIntegration)``.

    Integrates the embedding ``obsm`` of ``reduction`` (Seurat ``orig.reduction``,
    usually the joint PCA) across the batches of ``batch_column`` and writes the
    corrected embedding (Seurat ``integrated.dr``) to ``obsm[key_added]``.
    Batches are Seurat layers in order of first appearance (``split``); cells keep
    their order within a batch. Only LogNormalize data are supported; ``SCT``
    raises.

    ``source`` is the explicit LogNormalize expression (Seurat ``data`` layer,
    e.g. ``'layer:lognorm'``), never counts. ``features=None`` uses the existing
    boolean ``var['highly_variable']`` in var order (Seurat: VariableFeatures).

    By default (``scale_source=None``) the Seurat ``scale.data`` step is not
    read from storage. It is recomputed from ``source`` for ``features`` with
    the arithmetic of Seurat's default ``ScaleData`` fast path (centre, scale by
    the n-1 standard deviation from sequential sums, zero-variance features set
    to 0, upper-only clip at 10, no regression; see ``_scale``):

    - ``method='cca'``: CCAIntegration reads the user's ``scale.data`` layer,
      which in the v5 workflow is ``ScaleData`` on the joined layers
      (``by.layer=FALSE``), i.e. one scaling over all cells. scTidy computes
      exactly that when ``scale_source=None``. If the Seurat scale.data was made
      with ``ScaleData(vars.to.regress=...)``, CCA anchors use the regressed
      values; pass those values with ``scale_source`` (e.g. the
      ``scale_data(route='seurat', vars_to_regress=...)`` layer,
      ``'layer:scaled'``) to reproduce that. They are used as given for
      ``features`` (all cells), followed by the same per-batch zero-variance
      screen.
    - ``method='rpca'``: RPCAIntegration ignores the user scale.data and runs
      ``ScaleData`` (no regression) then ``RunPCA(npcs=max(dims))`` on each
      batch separately; scTidy does the same, with an exact uncentered SVD
      instead of EigenGramPCA. ``scale_source`` must therefore be ``None``.

    Exact mode: CCA uses an exact SVD (R: irlba, seed 42, or RSpectra when the
    cell-by-cell cross product has >= 1e6 entries); RPCA PCA uses an exact SVD
    (R: EigenGramPCA/irlba); all neighbour searches are exact Euclidean with
    ties broken by data order (R: Annoy, ``nn.method='annoy'``). Parameters are
    the snake_case Seurat arguments with Seurat defaults: ``dims`` is
    ``1:dims``; ``k_filter=None`` is Seurat ``NA`` (disabled, the
    CCAIntegration/RPCAIntegration default; RPCA forces it off, so a value
    raises); ``dims_to_integrate`` is None (all columns) or 1-based column
    indices; ``reference`` lists batch labels; ``sample_tree`` is an R merge
    matrix whose negative entries are 1-based batch positions in batch order.

    Zero-variance screens follow Seurat: CCA drops a feature for a pair when
    ``RowVar`` of either batch's scale.data is exactly 0 (``CheckFeatures``); RPCA
    keeps a feature in a batch PCA when ``RowVar`` > 0 (``PrepDR``). For a feature
    constant within a batch this decision is emulated bitwise for the x86-64 SSE2
    reference build of Seurat 6.0.1 (``_rowvar_is_zero``); an AVX build of Seurat
    can decide differently.

    Return the same container type, independently copied by default;
    ``inplace=True`` writes into and returns the input. An existing key needs
    ``overwrite=True``. Nothing is saved. A JSON/h5ad-safe record is written to
    ``uns['sctidy']['integration']['run_seurat_integration'][key_added]``.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object (same type returned); obs_names must be unique.
    source : default None
        Explicit nonnegative LogNormalize expression (Seurat ``data`` layer, e.g.
        ``'layer:lognorm'``), never counts. ``None`` picks the one source registered as
        natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
        ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces
        LogNormalize); among several the object default (``set_default_source``) chooses, otherwise
        it raises, as it does when there is none.
    batch_column : required
        Existing obs column whose values define the batches (Seurat layers from ``split``).
    method : default 'cca'
        ``'cca'`` (CCAIntegration) or ``'rpca'`` (RPCAIntegration).
    reduction : default 'pca'
        Lowercase reduction name of the embedding to integrate (Seurat ``orig.reduction``).
    features : default None
        Explicit unique ordered feature sequence present in ``source``; ``None`` uses bool
        ``var['highly_variable']`` in var order.
    dims : default 30
        Positive integer; dimensions ``1:dims`` are used for anchor finding. Every batch needs more
        than ``dims`` cells.
    k_anchor : default 5
        Positive integer (Seurat ``k.anchor``); ``max(k_anchor, k_score) + 1`` must not exceed the
        smallest batch.
    k_score : default 30
        Positive integer (Seurat ``k.score``).
    k_filter : default None
        Positive integer (Seurat ``k.filter``) or ``None`` for disabled (Seurat ``NA``); must be
        ``None`` for ``'rpca'``.
    max_features : default 200
        Positive integer (Seurat ``max.features``), used when filtering anchors.
    l2_norm : default True
        Bool (Seurat ``l2.norm``); L2-normalise the anchor space.
    dims_to_integrate : default None
        ``None`` (all embedding columns) or unique 1-based column indices; indices beyond the width
        reset to all columns with a warning.
    k_weight : default 100
        Positive integer (Seurat ``k.weight``), at most the smallest batch size.
    sd_weight : default 1.0
        Positive real (Seurat ``sd.weight``).
    reference : default None
        ``None`` (all batches) or a sequence of existing batch labels; only pairs including a
        reference batch are searched.
    sample_tree : default None
        Optional R merge matrix whose negative entries are 1-based batch positions; ``None`` builds
        it from anchor similarity with R ``hclust``.
    preserve_order : default False
        Bool (Seurat ``preserve.order``); if False, merge pairs are swapped by size.
    weight_reduction : default None
        Only ``None`` (Seurat default) is implemented.
    normalization_method : default 'LogNormalize'
        Only ``'LogNormalize'`` is accepted; ``'SCT'`` raises.
    nn_method : default 'exact'
        Only ``'exact'`` is accepted (Annoy is not ported).
    key_added : default None
        Output obsm key; ``None`` gives ``X_integrated_cca`` or ``X_integrated_rpca``. Nonblank, no
        whitespace or slash.
    overwrite : default False
        Allow replacing an existing ``obsm[key_added]``.
    inplace : default False
        Modify and return ``data`` instead of an independent copy.
    max_dense_bytes : default 4294967296
        Positive integer memory budget checked before dense matrices are materialised.
    scale_source : default None
        ``None`` recomputes scale.data from ``source`` (no regression). For ``method='cca'`` an
        explicit source (``'X'``, ``'raw'`` or ``'layer:<key>'``, e.g. ``'layer:scaled'``) holding
        the Seurat scale.data values, possibly regressed, for every ``features`` entry; values must
        be finite. Must be ``None`` for ``'rpca'`` (Seurat 6.0.1 RPCAIntegration rescales each
        batch without regression).

    Returns
    -------
    Object of the input type with the integrated embedding in ``obsm[key_added]`` (width of the
    used ``dims_to_integrate``) and a record under
    ``uns['sctidy']['integration']['run_seurat_integration'][key_added]`` (method id, effective
    parameters, batch order and sizes, sample tree, anchor counts); the integrated embedding
    becomes the default reduction (``uns['sctidy']['defaults']['reduction']``).

    Examples
    --------
    >>> from sctidy.integration.seurat_integration import run_seurat_integration
    >>> adata = run_seurat_integration(adata, source='layer:lognorm', batch_column='sample', method='rpca', dims=30)
    """
    from sctidy.core.tidy_object import sctidy_object
    wrapped = isinstance(data, sctidy_object)
    adata = _native(data)
    from sctidy.core._sources import LOG1P, resolve_source
    source = resolve_source(adata, source, LOG1P)
    _bool(inplace, 'inplace'); _bool(overwrite, 'overwrite')
    _bool(l2_norm, 'l2_norm'); _bool(preserve_order, 'preserve_order')
    _writable(adata, not inplace)
    if normalization_method == 'SCT':
        raise ValueError('normalization_method=SCT is not supported: this port covers LogNormalize data only '
                         '(SCTransform integration uses PrepSCTIntegration and Pearson residuals)')
    if normalization_method != 'LogNormalize':
        raise ValueError("normalization_method must be 'LogNormalize'")
    if method not in _METHODS:
        raise ValueError("method must be 'cca' (CCAIntegration) or 'rpca' (RPCAIntegration)")
    if nn_method != 'exact':
        raise NotImplementedError("only nn_method='exact' is implemented; Annoy is not ported")
    if weight_reduction is not None:
        raise NotImplementedError('only weight_reduction=None (Seurat default) is implemented')
    if scale_source is not None and method == 'rpca':
        raise ValueError('scale_source must be None for method=rpca: Seurat 6.0.1 RPCAIntegration ignores '
                         'the user scale.data and rescales each batch with ScaleData (no regression)')
    if not adata.obs_names.is_unique:
        raise ValueError('obs_names must be unique')
    if not isinstance(batch_column, str) or batch_column not in adata.obs:
        raise ValueError('batch_column must explicitly name an existing obs column')
    _batch(adata.obs[batch_column])
    values = adata.obs[batch_column].astype(object).to_numpy()
    levels = list(pd.unique(values))                      # split(): first appearance
    position = {value: i for i, value in enumerate(levels)}
    codes = np.array([position[v] for v in values])
    batches = [np.flatnonzero(codes == b) for b in range(len(levels))]
    sizes = np.array([len(b) for b in batches])

    axis = _source(adata, source)
    if features is None:
        if 'highly_variable' not in adata.var:
            raise ValueError("features=None requires var['highly_variable']; supply features or mark HVGs explicitly")
        hvg = adata.var['highly_variable']
        if not pd.api.types.is_bool_dtype(hvg.dtype) or hvg.isna().any():
            raise ValueError("var['highly_variable'] must be boolean without missing values")
        features = adata.var_names[hvg.to_numpy(dtype=bool)]
        features = features[features.isin(axis)]
    if isinstance(features, (str, bytes)):
        raise ValueError('features must be an explicit unique ordered sequence')
    genes = _ids(features, 'features').tolist()
    if not genes or not pd.Index(genes).isin(axis).all():
        raise ValueError('features must be nonempty and present in source')
    if scale_source is not None:
        scale_axis = _source(adata, scale_source)
        if not pd.Index(genes).isin(scale_axis).all():
            raise ValueError('every feature must be present in scale_source')

    use_rep = resolve_reduction(adata, reduction)
    rep = adata.obsm[use_rep]
    if isinstance(rep, pd.DataFrame):
        _columns(rep)
        if not rep.index.equals(adata.obs_names):
            raise ValueError('representation DataFrame must align exactly with obs_names')
        rep = rep.to_numpy(copy=True)
    if not isinstance(rep, np.ndarray) or rep.ndim != 2 or rep.dtype.kind not in 'iuf':
        raise ValueError('representation must be dense 2D real non-bool numeric')
    if rep.shape[0] != adata.n_obs or rep.shape[1] < 1 or not np.isfinite(rep).all():
        raise ValueError('representation must be finite with shape n_obs x positive dim')
    n_dim = rep.shape[1]
    if dims_to_integrate is None:
        dti = list(range(1, n_dim + 1))
    else:
        if isinstance(dims_to_integrate, (str, bytes, numbers.Number)):
            raise ValueError('dims_to_integrate must be None or a sequence of 1-based column indices')
        dti = [_integer(v, 'dims_to_integrate') for v in dims_to_integrate]
        if not dti or len(set(dti)) != len(dti):
            raise ValueError('dims_to_integrate must be a nonempty sequence of unique 1-based indices')
        if max(dti) > n_dim:
            _warn('Max dims.to.integrate is larger than the number of dimensions in the provided '
                  f'reduction. Setting dims.to.integrate to 1:{n_dim} and continuing.')
            dti = list(range(1, n_dim + 1))

    d = _integer(dims, 'dims')
    if sizes.min() <= d:
        raise ValueError(f'Max dimension too large: every batch needs more than dims={d} cells '
                         f'(smallest batch has {sizes.min()})')
    ka = _integer(k_anchor, 'k_anchor')
    ks = _integer(k_score, 'k_score')
    if max(ka, ks) + 1 > sizes.min():
        raise ValueError('max(k_anchor, k_score) + 1 exceeds the smallest batch; exact neighbour search impossible')
    if k_filter is not None:
        if method == 'rpca':
            raise ValueError('Seurat FindIntegrationAnchors disables k.filter for rpca; use k_filter=None')
        k_filter = _integer(k_filter, 'k_filter')
    mf = _integer(max_features, 'max_features')
    kw = _integer(k_weight, 'k_weight')
    if kw > sizes.min():
        raise ValueError(f'k.weight ({kw}) is set larger than the number of cells in the smallest object '
                         f'({sizes.min()}). Please choose a smaller k.weight.')
    sdw = _positive_real(sd_weight, 'sd_weight')
    if reference is None:
        references = list(range(len(levels)))
    else:
        if isinstance(reference, (str, bytes)) or not hasattr(reference, '__iter__'):
            raise ValueError('reference must be None or a sequence of batch labels')
        try:
            references = sorted({position[v] for v in reference})
        except (KeyError, TypeError):
            raise ValueError('reference must list existing batch labels') from None
        if not references:
            raise ValueError('reference must list at least one batch label')
    tree = None if sample_tree is None else _user_tree(sample_tree, references)

    budget = _integer(max_dense_bytes, 'max_dense_bytes')
    n, p = adata.n_obs, len(genes)
    charge = 8 * (4 * n * p + 4 * n * n_dim + 2 * _KNN_BLOCK +
                  max(3 * min(sizes[i], p) * min(sizes[j], p) + 2 * (sizes[i] + sizes[j]) * p
                      for i in range(len(sizes)) for j in range(len(sizes)) if i != j))
    if charge > budget:
        raise ValueError(f'max_dense_bytes exceeded before materialization: required {charge}')
    if not isinstance(key_added, (str, type(None))):
        raise ValueError('key_added must be None or a string')
    key = f'X_integrated_{method}' if key_added is None else key_added
    if not key.strip() or any(c.isspace() for c in key) or '/' in key:
        raise ValueError('key_added must be a nonblank key without whitespace or slash')
    root = _registry.root(adata, strict=True)
    integration = _registry.section(adata, _registry.INTEGRATION, strict=True)
    records = _mapping(integration.get('run_seurat_integration', {}), 'run_seurat_integration records')
    if key == use_rep or key in _protected(adata, root):
        raise ValueError('key_added is a protected source or owned representation')
    if key in adata.obsm and not overwrite:
        raise ValueError('existing output requires overwrite=True')

    expr = _dense(adata, source, genes)
    if (expr < 0).any():
        raise ValueError('LogNormalize expression must be nonnegative')
    if method == 'cca':
        # Joint ScaleData over the stitched layers (batch-concatenated cell order),
        # then the per-object CheckFeatures zero-variance screen of RunCCA.
        if scale_source is None:
            order = np.concatenate(batches)
            scaled = np.empty_like(expr)
            scaled[order] = _scale(expr[order])
        else:
            # User scale.data (e.g. ScaleData with vars.to.regress), as CCAIntegration reads it.
            try:
                scaled = _dense(adata, scale_source, genes)
            except ValueError as exc:
                raise ValueError(f'scale_source values must be finite: {exc}') from None
        scaled = (scaled, [_rowvar_is_zero(scaled[cells]) for cells in batches])
    else:
        scaled = {}
        for b, cells in enumerate(batches):
            sub = _scale(expr[cells])
            keep = ~_rowvar_is_zero(sub)        # RunPCA PrepDR: RowVar(scale.data) > 0
            if keep.sum() - 1 < d:
                raise ValueError(f'batch {levels[b]!r} has fewer than dims + 1 features with nonzero variance')
            scaled[b] = (sub, keep)
    combos = [(i, j) for j in range(len(levels)) for i in range(len(levels)) if i < j]
    combos.sort(key=lambda x: (x[1], x[0]))      # expand.grid order: Var1 fastest
    if reference is not None:
        combos = [(i, j) for i, j in combos if i in references or j in references]
    anchors, counts = _find_anchors(method, expr, scaled, batches, combos, d, ka, ks,
                                    k_filter, mf, l2_norm)
    if len(references) > 1 and tree is None:
        tree = _sample_tree(anchors, sizes, references)
    orig = np.asarray(rep, dtype=float)[:, np.array(dti) - 1]
    order = np.concatenate(batches)
    integrated, used_tree = _integrate(anchors, batches, orig, references, tree, kw, sdw, preserve_order)
    output = np.empty_like(integrated)
    output[order] = integrated
    if not np.isfinite(output).all():
        raise ValueError('nonfinite integrated embedding')

    config = dict(config_version='1.0', method=_METHODS[method], seurat_version=SEURAT_VERSION,
                  integration_method='CCAIntegration' if method == 'cca' else 'RPCAIntegration',
                  normalization_method='LogNormalize', source=source,
                  scale_source='recomputed' if scale_source is None else scale_source,
                  batch_column=batch_column,
                  batch_order=[str(x) for x in levels], batch_sizes=[int(x) for x in sizes],
                  use_rep=use_rep, key_added=key, n_features=p, dims=d, k_anchor=ka, k_score=ks,
                  k_filter=k_filter, max_features=mf,
                  l2_norm=l2_norm, dims_to_integrate=[int(x) for x in dti], k_weight=kw,
                  sd_weight=sdw, reference=[str(levels[r]) for r in references],
                  sample_tree=[] if used_tree is None else np.asarray(used_tree).tolist(),
                  preserve_order=preserve_order, nn_method='exact', svd='exact',
                  n_anchors=int(len(anchors)),
                  anchor_pairs=[[str(levels[i]), str(levels[j]), int(c)] for i, j, c in counts])
    candidate = _copy_uns(root)
    candidate.setdefault(_registry.INTEGRATION, {})['run_seurat_integration'] = {**_copy_uns(records), key: config}
    target = _target(adata, not inplace)
    uns = dict(target.uns) if inplace else _copy_uns(adata.uns)
    uns[_registry.ROOT] = candidate
    result = data if inplace else (sctidy_object(target) if wrapped else target)
    target.obsm[key] = output
    target.uns = uns
    record_default_reduction(target, key)   # the integrated embedding is the default
    return result
