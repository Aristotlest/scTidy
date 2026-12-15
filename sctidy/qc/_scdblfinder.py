# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 scTidy contributors
# Derived algorithm rules: scDblFinder (Germain et al.), scDblFinderPy
# (ETHZ-INS), py-scDblFinder (omicverse); _brent_fmin translates R 4.6.2 stats
# Brent_fmin (R Core Team, GPL >= 2). See licenses/scdblfinder/NOTICE.md.
"""Private, bounded CPU port of scDblFinder 1.28.0 stages; not bitwise R parity.

Deterministic stages (feature selection, size-dependent normalization, CXDS,
kNN features, training exclusions, threshold cost and its R optimize()/Brent
search) are checked against R intermediates;
artificial-doublet sampling, PCA solver and xgboost differ in RNG/library,
so full-pipeline scores and calls are compared by agreement, not identity.
"""
import json
import math
import sys
import numpy as np
from scipy import sparse
from scipy.stats import binom

VERSION = 'scDblFinder-1.28.0-port'
REFERENCES = {
    'ETHZ-INS/scDblFinderPy': '9f09ca0c4b491b517902130c7d42fb96427f970e',
    'omicverse/py-scDblFinder': '5af42f9336302dad6e3de9b0e605e47edfe6ba7b',
    'plger/scDblFinder': '1a0831bd096dad402af8c3b3e4d6e472b88ffab8',
}


def _library_seed(seed, label):
    """Per-library seed of r_scripts ``.doublet_sample_seed()`` (run_seurat_integration.R).

    name_hash = sum(code_point_i * i) mod 1000003 over the label's characters (1-based i);
    seed = (random_seed + name_hash * 7919) mod (2**31 - 1). Labels are compared as text,
    so the integer label 3 and the string label '3' get the same seed, as in R.
    """
    text = label if isinstance(label, str) else str(int(label))
    name_hash = sum(ord(c) * i for i, c in enumerate(text, 1)) % 1000003
    return int((int(seed) + name_hash * 7919) % (2**31 - 1))


def _normalize(x):
    """Feature-selection transform only: fixed target 10k and natural log1p."""
    totals = np.asarray(x.sum(axis=1)).ravel()
    out = sparse.diags(10000. / np.maximum(totals, 1)) @ x.astype(float)
    out = out.tocsr()
    out.data = np.log1p(out.data)
    return out


def _pca_normalize(x):
    """R logNormCounts on dgCMatrix: sf = centerSizeFactors(lib), log2(1+x/sf).

    centerSizeFactors divides by the mean of the positive factors; zero-library
    rows have no nonzeros and stay zero, as in the sparse R branch.
    """
    totals = np.asarray(x.sum(axis=1), dtype=float).ravel()
    positive = totals > 0
    if not positive.any():
        return sparse.csr_matrix(x.shape, dtype=float)
    mean_library = float(totals[positive].mean())
    factors = np.ones_like(totals)
    factors[positive] = totals[positive] / mean_library
    out = (sparse.diags(1. / factors) @ x.astype(float)).tocsr()
    out.data = np.log2(1. + out.data)
    out.eliminate_zeros()
    return out


def _corrected_rate(raw_rate, *, clusters=None, artificial_scores=None, n_real=None):
    """R-inspired heterotypic expected rate, recalculated from current scores."""
    raw_rate = float(raw_rate)
    if clusters is not None and len(np.unique(clusters)) >= 2:
        _, counts = np.unique(clusters, return_counts=True)
        proportions = counts / counts.sum()
        hhat = float(np.dot(proportions, proportions))
        return raw_rate * (1. - hhat), hhat
    if artificial_scores is not None:
        if n_real is None or len(artificial_scores) == 0:
            raise ValueError('n_real and artificial scores are required for unclustered correction')
        q = len(artificial_scores) / (n_real + len(artificial_scores))
        hhat = float(np.mean(np.asarray(artificial_scores) < q))
        return raw_rate * (1. - hhat), hhat
    return raw_rate, 0.


def _select_features(x, n, clusters=None):
    """selFeatures with the default propMarkers=0; ties keep feature order (stable R order).

    Random mode selects the highest raw means, ranked by exact integer totals
    (R rowMeans gives equal means for equal totals; scipy's sparse mean does
    not). Cluster mode interleaves each cluster's highest pseudobulk totals,
    de-duplicates, then takes n.
    """
    if x.shape[1] <= n:
        return np.arange(x.shape[1])
    indices = np.arange(x.shape[1])
    if clusters is None:
        totals = np.asarray(x.sum(axis=0)).ravel()
        return np.lexsort((indices, -totals))[:n]
    ordered = []
    for c in np.unique(clusters):
        totals = np.asarray(x[clusters == c].sum(axis=0)).ravel()
        ordered.append(np.lexsort((indices, -totals))[:n])
    return np.array(list(dict.fromkeys(np.asarray(ordered).T.ravel()))[:n], dtype=int)


def _simulate(x, n, rng, clusters=None):
    """Stable getArtificialDoublets/createDoublets random-mode rules.

    Unlike R, replenish rejected self-pairs to honor Python's exact n contract.
    Clustered sampling draws cross-cluster pairs (scDblFinder metacell mode is not reproduced).
    Equal halfSize/resamp=.25 use the SAME subset; no rounding outside it.
    """
    totals = np.asarray(x.sum(axis=1)).ravel()
    pool = np.flatnonzero((totals > 0) &
        (totals >= np.quantile(totals, .05)) & (totals <= np.quantile(totals, .95)))
    if len(pool) < 2:
        pool = np.arange(x.shape[0])
    a = rng.choice(pool, n)
    b = np.empty(n, dtype=int)
    if clusters is None:
        # rng.choice(pool[pool != a[i]]) draws one integer below len(pool) - 1 and indexes
        # pool without a[i]; skipping a[i]'s position gives the same partner and RNG stream
        # without building the candidate array (pool is unique and contains a[i]).
        position = np.searchsorted(pool, a)
        m = len(pool) - 1
        for i in range(n):
            j = rng.choice(m)
            b[i] = pool[j + (j >= position[i])]
    else:
        for i in range(n):
            candidates = pool[pool != a[i]]
            if rng.random() >= .1:
                cross = candidates[clusters[candidates] != clusters[a[i]]]
                if len(cross):
                    candidates = cross
            b[i] = rng.choice(candidates)
    result = (x[a].astype(float) + x[b]).tocsr()
    subset = rng.choice(n, int(np.ceil(.25*n)), replace=False)
    scales = np.ones(n)
    scales[subset] = .5
    result = (sparse.diags(scales) @ result).tocsr()
    for i in subset:
        sl = slice(result.indptr[i], result.indptr[i+1])
        result.data[sl] = rng.poisson(result.data[sl])
    result.eliminate_zeros()
    return result, a, b


def _cxds(x, nreal, ntop=500):
    """R scDblFinder cxds2 (unchanged 1.20.2 -> 1.28.0): merged marginals, real pair observations.

    Dense intermediates are bounded gene-pair matrices, not cells x genes.
    Undefined constant-score normalization returns zero rather than R's NaN.
    """
    x = x.copy().astype(float).tocsr()
    x.eliminate_zeros()
    threshold = 1.
    if x.nnz / max(1, np.prod(x.shape)) > .5:
        prevalence = np.asarray((x > 0).mean(axis=0)).ravel()
        sel = np.argsort(prevalence, kind='stable')[:ntop]
        x = x[:, sel].tocsr()
        threshold = max(1., float(np.quantile(x.data, prevalence.mean() * .5)))
    binary = x.copy()
    binary.data = (binary.data >= threshold).astype(float)
    binary.eliminate_zeros()
    p = np.asarray(binary.mean(axis=0)).ravel()
    sel = np.argsort(-(p*(1-p)), kind='stable')[:ntop]
    binary = binary[:, sel].tocsr()
    p = p[sel]
    real = binary[:nreal]
    counts = np.asarray(real.sum(axis=0)).ravel()
    co = (real.T @ real).toarray()
    obs = np.rint(counts[:, None] + counts[None, :] - 2*co)
    prob = p[:, None]*(1-p[None, :]) + p[None, :]*(1-p[:, None])
    weights = -binom.logsf(obs-1, nreal, prob)
    finite = weights[np.isfinite(weights)]
    weights = np.nan_to_num(weights, nan=0., posinf=float(finite.max(initial=0.)), neginf=0.)
    out = _pair_sums(binary, weights)
    out -= out.min(initial=0.) if not len(out) else out.min()
    return out / max(float(out.max(initial=0.)), 1e-12)


def _pair_sums(binary, weights, chunk=1 << 24):
    """``weights[np.ix_(genes, genes)].sum()`` for the stored genes of every row.

    numba gathers each row's gene-pair block into a contiguous buffer; NumPy sums it, so
    every sum is the one the former per-row ``np.ix_`` expression computed.
    """
    from sctidy._utils.exact_kernels import gather_pairs
    weights = np.ascontiguousarray(weights)
    genes = np.diff(binary.indptr).astype(np.int64)
    sizes = genes ** 2
    out = np.empty(binary.shape[0])
    first = 0
    while first < binary.shape[0]:
        last = first + 1
        total = sizes[first]
        while last < binary.shape[0] and total + sizes[last] <= chunk:
            total += sizes[last]
            last += 1
        offsets = np.zeros(last - first + 1, dtype=np.int64)
        np.cumsum(sizes[first:last], out=offsets[1:])
        buffer = gather_pairs(binary.indptr, binary.indices, weights, first, last, offsets)
        for r in range(last - first):
            g = genes[first + r]
            out[first + r] = buffer[offsets[r]:offsets[r + 1]].reshape(g, g).sum()
        first = last
    return out


def _exact_neighbors(pcs, k, jobs):
    """Bounded exact Euclidean top-k; distance then index resolves all ties.

    The distances are scikit-learn's ``euclidean_distances`` (same BLAS product per
    128-row block, same elementwise order); :func:`sctidy._utils.exact_kernels.block_topk`
    keeps the k smallest by (distance, index), which is what partition + lexsort
    selected. Memory <=128 x n distances.
    """
    n = len(pcs)
    indices = np.empty((n, k), dtype=int)
    distances = np.empty((n, k), dtype=float)
    if jobs == 1 and pcs.dtype == np.float64 and 0 < k < n:
        from sklearn.utils.extmath import row_norms, safe_sparse_dot
        from sctidy._utils.exact_kernels import block_topk
        yy = row_norms(pcs, squared=True)
        for start in range(0, n, 128):
            x = pcs[start:start+128]
            gram = safe_sparse_dot(x, pcs.T, dense_output=True)
            block_topk(gram, row_norms(x, squared=True), yy, start, k, distances, indices)
        return distances, indices
    from sklearn.metrics import pairwise_distances
    for start in range(0, n, 128):
        block = pairwise_distances(pcs[start:start+128], pcs, n_jobs=jobs)
        for row in range(len(block)):
            i = start + row
            block[row, i] = np.inf
            boundary = np.partition(block[row], k-1)[k-1]
            candidates = np.flatnonzero(block[row] <= boundary)
            chosen = candidates[np.lexsort((candidates, block[row, candidates]))[:k]]
            indices[i] = chosen
            distances[i] = block[row, chosen]
    return distances, indices


def _knn_features(pcs, nreal, jobs):
    """.defaultKnnKs and .evaluateKNN (1.28.0, exact kNN as with BNPARAM=NULL).

    Returns weighted, distanceToNearestReal, then ratio.k in R grid order.
    ``weighted`` reproduces R exactly: ``sqrt(max(k) - seq_len(max(k))) *
    1/knn$distance`` recycles the length-K vector over the n x K distance
    matrix in column-major order, so entry (i, j) gets factor v[(j*n + i) mod K],
    not v[j].
    """
    kmax = max(int(np.ceil(np.sqrt(nreal/2))), 25)
    ks = list(dict.fromkeys(k for k in (3, 10, 15, 20, 25, 50, kmax)
                            if k <= kmax and k < len(pcs)))
    distances, indices = _exact_neighbors(pcs, max(ks), jobs)
    positive = distances[:, 0][distances[:, 0] > 0]
    distances[distances == 0] = positive.min() if len(positive) else 1.
    artificial = indices >= nreal
    n, kmax = distances.shape
    recycled = (np.arange(kmax)[None, :]*n + np.arange(n)[:, None]) % kmax
    weight = np.sqrt(kmax - np.arange(1, kmax+1))[recycled] / distances
    weight /= np.maximum(weight.sum(axis=1, keepdims=True), 1e-12)
    weighted = (weight * artificial).sum(axis=1)
    real_distance = np.where(~artificial, distances, np.inf).min(axis=1)
    real_distance[~np.isfinite(real_distance)] = 2 * distances[:, 0].max()
    return np.column_stack([weighted, real_distance] +
        [artificial[:, :k].mean(axis=1) for k in ks]), ks


def _cv_round(mean, sd, tolerance=.25):
    best = int(np.argmin(mean))
    return int(np.flatnonzero(np.asarray(mean) <= mean[best] + tolerance*sd[best])[0])+1


def _cross_validate(xgb, predictors, labels, params, seed, jobs):
    # xgboost.cv calls np.random.seed even with explicit folds. Train folds
    # directly to keep the caller's legacy NumPy RNG completely untouched.
    from sklearn.model_selection import StratifiedKFold
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = []
    for train, test in split.split(predictors, labels):
        dtrain = xgb.DMatrix(predictors[train], label=labels[train], nthread=jobs)
        dtest = xgb.DMatrix(predictors[test], label=labels[test], nthread=jobs)
        folds.append((xgb.Booster(params, cache=[dtrain, dtest]), dtrain, dtest))
    means, sds = [], []
    best, stale = np.inf, 0
    for iteration in range(200):
        losses = []
        for model, train, test in folds:
            model.update(train, iteration)
            text = model.eval_set([(test, 'test')], iteration)
            losses.append(float(text.rsplit(':', 1)[1]))
        means.append(float(np.mean(losses)))
        sds.append(float(np.std(losses)))
        if means[-1] < best:
            best, stale = means[-1], 0
        else:
            stale += 1
        if stale >= 2:
            break
    # Same retained evaluation range as xgb.cv early-stopping result.
    end = int(np.argmin(means))+1
    return _cv_round(np.asarray(means[:end]), np.asarray(sds[:end])), end


SD_RATE_FRACTION = .5  # 1.28.0 .scDblscore: dbr.sd = 0.5 * gdbr + 0.025


_DBL_MAX = sys.float_info.max
_R_OPTIMIZE_TOL = sys.float_info.epsilon ** .25  # optimize() default .Machine$double.eps^0.25 (= 2^-13)
THRESHOLD_SEARCH = ('optimize(totfn, c(0, 1), maximum = FALSE)$minimum, tol = .Machine$double.eps^0.25 '
                    '(scDblFinder 1.28.0 .optimThreshold; R 4.6.2 stats Brent_fmin)')


def _brent_fmin(f, ax, bx, tol=_R_OPTIMIZE_TOL):
    """Exact port of R 4.6.2 ``Brent_fmin`` with the ``do_fmin``/``fcn1`` value rules.

    Source: R 4.6.2 ``src/library/stats/src/optimize.c`` (GPL >= 2), called by
    ``optimize()`` (``src/library/stats/R/nlm.R``). Golden-section plus
    parabolic steps, same operation order, so the evaluated abscissae equal R's
    for a bitwise-identical ``f``. Non-finite values are replaced as R does:
    -Inf -> -DBL_MAX, +Inf/NaN -> DBL_MAX. May return a local minimum.
    """
    ax, bx, tol = float(ax), float(bx), float(tol)
    if not math.isfinite(ax):
        raise ValueError("invalid 'xmin' value")
    if not math.isfinite(bx):
        raise ValueError("invalid 'xmax' value")
    if ax >= bx:
        raise ValueError("'xmin' not less than 'xmax'")
    if not math.isfinite(tol) or tol <= 0.:
        raise ValueError("invalid 'tol' value")

    def fcn(arg):
        value = float(f(arg))
        if not math.isfinite(value):
            return -_DBL_MAX if value == -math.inf else _DBL_MAX
        return value

    c = (3. - math.sqrt(5.)) * .5  # squared inverse of the golden ratio
    eps = math.sqrt(sys.float_info.epsilon)
    a = ax
    b = bx
    v = a + c * (b - a)
    w = v
    x = v
    d = 0.
    e = 0.
    fx = fcn(x)
    fv = fx
    fw = fx
    tol3 = tol / 3.
    while True:
        xm = (a + b) * .5
        tol1 = eps * abs(x) + tol3
        t2 = tol1 * 2.
        if abs(x - xm) <= t2 - (b - a) * .5:  # stopping criterion
            break
        p = 0.
        q = 0.
        r = 0.
        if abs(e) > tol1:  # fit parabola
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = (q - r) * 2.
            if q > 0.:
                p = -p
            else:
                q = -q
            r = e
            e = d
        if abs(p) >= abs(q * .5 * r) or p <= q * (a - x) or p >= q * (b - x):  # golden-section step
            e = b - x if x < xm else a - x
            d = c * e
        else:  # parabolic-interpolation step
            d = p / q
            u = x + d
            if u - a < t2 or b - u < t2:  # f must not be evaluated too close to ax or bx
                d = tol1
                if x >= xm:
                    d = -d
        if abs(d) >= tol1:  # f must not be evaluated too close to x
            u = x + d
        elif d > 0.:
            u = x + tol1
        else:
            u = x - tol1
        fu = fcn(u)
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v = w
            w = x
            x = u
            fv = fw
            fw = fx
            fx = fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v = w
                fv = fw
                w = u
                fw = fu
            elif fu <= fv or v == x or v == w:
                v = u
                fv = fu
    return x


def _threshold(scores, nreal, rate, include, importance=1., stringency=.5, *, raw_rate=None,
               sd_rate_fraction=SD_RATE_FRACTION, strict=False, expected_fn=0., sd=None):
    """scDblFinder 1.28.0 ``.optimThreshold`` (ths = NULL): R ``optimize`` over [0, 1].

    ``scores``: reals first, then artificials; ``include``: include.in.training.
    totfn(x) = importance*prop.dev^2 + 2(1-stringency)*FNR + FPR*2*stringency,
    dev against [max(0, rate-sd), min(1, rate+sd)]*nreal with
    sd = fraction*raw rate + .025 (or the given ``sd``, R ``dbr.sd``), evaluated in R's
    operation order and minimised with the exact Brent_fmin port (local minimum possible, as in R).
    """
    sd_rate = float(rate if raw_rate is None else raw_rate)
    sd = sd_rate_fraction*sd_rate + .025 if sd is None else float(sd)
    expected = np.array([max(0., rate-sd), min(1., rate+sd)])*nreal + 1  # .prop.dev adds 1
    importance, stringency, expected_fn = float(importance), float(stringency), float(expected_fn)
    scores = np.asarray(scores, dtype=float)
    include = np.asarray(include, dtype=bool)
    real = scores[:nreal]
    artificial = scores[nreal:]
    fdr_real = real[include[:nreal]]  # FPR rows: include.in.training & type == real
    any_included = bool(include.any())
    evaluations = []

    def parts(th):
        observed = 1 + int(np.count_nonzero(real >= th))
        if expected[0] < observed < expected[1]:
            dev = 0.
        else:
            dev = float(np.min(np.abs(observed - expected)/expected))
        missed = float(np.count_nonzero(artificial < th))
        fnr = max(0., missed - expected_fn)/len(artificial) if len(artificial) else math.nan
        if not any_included:
            fpr = 0.
        elif len(fdr_real):
            fpr = float(np.count_nonzero(fdr_real >= th))/len(fdr_real)
        else:
            fpr = math.nan  # R: 0/0
        cost = importance*(dev*dev)
        cost = cost + 2*(1-stringency)*fnr
        cost = cost + fpr*2*stringency
        return cost, fnr, fpr, dev*dev

    def totfn(th):
        evaluations.append(th)
        return parts(th)[0]

    th = _brent_fmin(totfn, 0., 1.)
    cost, fnr, fpr, squared_deviation = parts(th)
    return th, dict(cost=cost, fnr=fnr, fpr=fpr, squared_deviation=squared_deviation,
                    expected_lower=float(expected[0]-1), expected_upper=float(expected[1]-1),
                    sd_rate_fraction=float(sd_rate_fraction), rate_sd=float(sd),
                    strict_exclusion=bool(strict),
                    original_real_training_count=int(include[:nreal].sum()),
                    search=THRESHOLD_SEARCH, evaluations=len(evaluations))


def _training_exclusions(scores, nreal, threshold, importance, unidentifiable_cutoff):
    """1.28.0 .scDblscore exclusions for one iteration (reals first, then artificials).

    Reals called doublets (score > threshold) are excluded; if more than a
    third, the top floor(min(.5, .2/importance) * nreal) reals by score
    instead. Artificials below the unidentifiable cutoff are excluded; if more
    than a quarter, the lowest floor(.1 * n_artificial) instead.
    """
    n_artificial = len(scores) - nreal
    real_exclude = np.flatnonzero(scores[:nreal] > threshold)
    if len(real_exclude) > nreal/3:
        cap = int(np.floor(min(.5, .2/importance)*nreal))
        real_exclude = np.argsort(-scores[:nreal], kind='stable')[:cap]
    art_exclude = np.flatnonzero(scores[nreal:] < unidentifiable_cutoff)+nreal
    if len(art_exclude) > n_artificial/4:
        art_exclude = np.argsort(scores[nreal:], kind='stable')[:int(np.floor(.1*n_artificial))]+nreal
    return real_exclude, art_exclude


def _assessable(x, features):
    if len(features) < 3:
        return 'fewer_than_three_variable_features'
    z = _normalize(x[:, features])
    # Collinear normalized expression profiles cannot support a manifold call.
    from scipy.sparse.linalg import ArpackError, LinearOperator, svds
    mean = np.asarray(z.mean(axis=0)).ravel()
    # scipy may pass (n, 1) columns; flatten so the centring term cannot broadcast to a matrix
    # (the adjoint path is used when the library has fewer cells than selected features).
    op = LinearOperator(z.shape, dtype=float,
        matvec=lambda v: z@np.ravel(v)-mean@np.ravel(v),
        rmatvec=lambda u: z.T@np.ravel(u)-mean*np.ravel(u).sum(),
        matmat=lambda v: z@v-np.ones((z.shape[0], 1))@(mean@v)[None, :])
    # Not a constant v0: on the adjoint path the centred columns sum to zero, so ones can map to
    # an exactly zero vector (ARPACK error -9); a fixed-seed vector keeps the check deterministic.
    v0 = np.random.default_rng(0).uniform(.5, 1.5, min(z.shape))
    try:
        s = svds(op, k=2, return_singular_vectors=False, v0=v0)
    except ArpackError:
        # e.g. identical normalized profiles: the centred matrix is zero, so is every Krylov vector
        c = z.toarray() - mean if sparse.issparse(z) else np.asarray(z) - mean
        s = np.sort(np.linalg.svd(c, compute_uv=False))[-2:]
    if s[0] <= max(s[-1], 1)*1e-8:
        return 'normalized_expression_rank_below_two'
    return ''


_DONORM_MAX_CELLS = 50000
DONORM_RULE = ('doNorm <- ncol(e) <= 50000 on real + artificial columns; TRUE: logNormCounts(e), '
               'FALSE: raw counts (scDblFinder 1.28.0 .defaultProcessing); then centred, unscaled PCA')


def _pca_input(merged):
    """1.28.0 ``.defaultProcessing`` input: (matrix for PCA, doNorm).

    ``doNorm <- ncol(e) <= 50000`` counts real plus artificial cells. Above it
    R passes raw counts to ``scater::calculatePCA`` (centred, ``scale=FALSE``,
    all features), here as float CSR into the same PCA path.
    """
    do_norm = merged.shape[0] <= _DONORM_MAX_CELLS
    return (_pca_normalize(merged) if do_norm else merged.astype(float).tocsr()), do_norm


def _pca_scores(z, dims, seed):
    """Centered, unscaled PCA scores (R calculatePCA uses approximate irlba; this is ARPACK)."""
    from sklearn.decomposition import PCA
    pca = PCA(n_components=dims, svd_solver='arpack', random_state=seed)
    pcs = pca.fit_transform(z)  # sklearn >=1.4 supports centered sparse ARPACK
    rank = int((pca.explained_variance_ > pca.explained_variance_[0]*1e-10).sum())
    return pcs, rank


def _score_library(x, *, rate, clusters, n_features, n_components, n_artificial,
                   n_iterations, seed, n_jobs, rate_sd=None):
    """``rate_sd``: R ``dbr.sd``; None uses 0.5 * rate + 0.025 (1.28.0 .scDblscore)."""
    import xgboost as xgb
    rng = np.random.default_rng(seed)
    features = _select_features(x, n_features, clusters)
    reason = _assessable(x, features)
    if reason:
        return None, None, {'reason': reason, 'selected_features': len(features)}
    selected = x[:, features]
    if clusters is None:
        artificial, a, b = _simulate(selected, n_artificial, rng, None)
        simulation = dict(requested=int(n_artificial), actual=int(artificial.shape[0]),
                          parents=np.c_[a, b].tolist(), origins=[None] * len(a),
                          kind=['random'] * len(a), public_propRandom=None)
        origin_removed = np.zeros(artificial.shape[0], dtype=bool)
    else:
        from sctidy.qc._scdblfinder_cluster import simulate
        artificial, simulation = simulate(selected, n_artificial, rng, clusters)
        a = b = np.empty(0, dtype=int)
        origin_removed = np.zeros(artificial.shape[0], dtype=bool)
    merged = sparse.vstack([selected, artificial], format='csr')
    z, do_norm = _pca_input(merged)
    dims = min(n_components, min(z.shape)-1)
    pca_seed = int(rng.integers(0, 2**31-1))
    pcs, rank = _pca_scores(z, dims, pca_seed)
    if rank < 2:
        return None, None, {'reason': 'pca_rank_below_two', 'selected_features': len(features)}
    pcs = pcs[:, :rank]
    knn, ks = _knn_features(pcs, x.shape[0], n_jobs)
    cxds = _cxds(merged, x.shape[0])
    totals = np.asarray(merged.sum(axis=1)).ravel()
    above = merged.copy()
    above.data = (above.data > 2).astype(float)
    metrics = np.c_[totals, np.diff(merged.indptr),
                    np.asarray(above.sum(axis=1)).ravel(), cxds]
    schema = ['weighted', 'distanceToNearestReal'] + [f'ratio.k{k}' for k in ks] + \
             ['lsizes', 'nfeatures', 'nAbove2', 'cxds_score']
    blocks = [knn, metrics]
    inferred = None
    if clusters is not None:
        from sctidy.qc._scdblfinder_cluster import infer_origins, difficulty
        distances, neighbors = _exact_neighbors(pcs, max(ks), n_jobs)
        positive = distances[:, 0][distances[:, 0] > 0]
        distances[distances == 0] = positive.min() if len(positive) else 1.
        known = [None]*x.shape[0] + simulation['origins']
        inferred, ambiguous = infer_origins(neighbors, distances, known)
        initial_difficulty = difficulty(knn[:, 0], x.shape[0], inferred)
        if not np.isfinite(initial_difficulty).all():
            raise ValueError('undefined cluster difficulty: no artificial reference for inferred origin')
        blocks.append(initial_difficulty[:, None])
        schema.append('difficulty')
    pc_count = min(19, max(0, rank-1))
    blocks.append(pcs[:, :pc_count])
    schema.extend(f'PC{i+1}' for i in range(pc_count))
    predictors = np.column_stack(blocks).astype(np.float32)
    nreal = x.shape[0]
    n_artificial = artificial.shape[0]
    labels = np.r_[np.zeros(nreal), np.ones(n_artificial)]
    ratio = knn[:, -1]
    scores = (cxds + ratio/max(float(ratio.max()), 1e-12))/2
    original_include = np.ones(len(scores), dtype=bool)
    train_include = original_include.copy()
    trace = {}
    all_data = xgb.DMatrix(predictors, nthread=n_jobs)
    audit = dict(predictor_schema=schema, feature_indices=features.tolist(),
                 artificial_count=int(n_artificial), actual_artificial_count=int(artificial.shape[0]),
                 simulation_json=json.dumps(simulation, separators=(',', ':')), iterations={},
                 training_mode='scDblFinder_1.28.0_aligned',
                 cluster_scope='scDblFinder_1.28.0_explicit_cluster' if clusters is not None else 'default_random',
                 xgboost=dict(cv_subsample=.75, final_subsample=.75),
                 pca_processing=dict(doNorm=bool(do_norm), merged_cells=int(merged.shape[0]),
                                     max_cells=_DONORM_MAX_CELLS, rule=DONORM_RULE))
    unidentifiable_cutoff = 0. if clusters is not None else .2
    if clusters is not None:
        audit['origins_json'] = json.dumps(dict(known=known, inferred=inferred, ambiguous=ambiguous,
            initial_difficulty=initial_difficulty.tolist()))
    raw_rate = float(rate)
    raw_sd = SD_RATE_FRACTION*raw_rate + .025 if rate_sd is None else float(rate_sd)
    rate_trace = {}
    for iteration in range(n_iterations):
        importance = .5**iteration  # 1.28.0 decayDbr: dbr.importance halves each iteration
        corrected_rate, hhat = _corrected_rate(raw_rate, clusters=clusters,
            artificial_scores=None if clusters is not None else scores[nreal:], n_real=nreal)
        sd_fraction = SD_RATE_FRACTION
        rate_trace[str(iteration + 1)] = dict(raw_rate=raw_rate, corrected_rate=corrected_rate,
                                              raw_rate_sd=raw_sd,
                                              unidentifiable_fraction=hhat)
        active = ~origin_removed
        threshold_indices = np.r_[np.arange(nreal), nreal + np.flatnonzero(active)]
        threshold_scores = scores[threshold_indices]
        threshold_include = original_include[threshold_indices]
        fn_kwargs = {}
        if clusters is not None:
            from sctidy.qc._scdblfinder_cluster import expected_fn
            fn_kwargs['expected_fn'] = expected_fn(np.asarray(simulation['artificial_ids'])[active], clusters)
        th, threshold_diag = _threshold(threshold_scores, nreal, corrected_rate, threshold_include,
            importance, .7, raw_rate=raw_rate, sd_rate_fraction=sd_fraction, strict=True, sd=rate_sd,
            **fn_kwargs)
        real_exclude, art_exclude = _training_exclusions(scores, nreal, th, importance, unidentifiable_cutoff)
        if origin_removed.any():
            art_exclude = np.union1d(art_exclude, nreal + np.flatnonzero(origin_removed))
        train_include = original_include.copy()
        train_include[np.r_[real_exclude, art_exclude]] = False
        model_seed = int(rng.integers(0, 2**31-1))
        cv_params = dict(objective='binary:logistic', eval_metric='logloss', max_depth=4,
                         eta=.3, subsample=.75, tree_method='exact', nthread=n_jobs,
                         seed=model_seed, reg_lambda=1., reg_alpha=0., min_child_weight=1.,
                         gamma=0., colsample_bytree=1., base_score=.5, device='cpu')
        final_params = dict(cv_params)  # 1.28.0 passes subsample=.75 to the final fit too
        train = xgb.DMatrix(predictors[train_include], label=labels[train_include], nthread=n_jobs)
        rounds, cv_rounds = _cross_validate(xgb, predictors[train_include], labels[train_include],
                                           cv_params, model_seed, n_jobs)
        try:
            model = xgb.train(final_params, train, num_boost_round=rounds)
            scores = model.predict(all_data).astype(float)
        except Exception as exc:
            raise RuntimeError(f'xgboost final fit failed at iteration {iteration+1}: {exc}') from exc
        if not np.isfinite(scores).all():
            raise ValueError('nonfinite classifier predictions')
        if iteration == 0 and clusters is not None:
            from sctidy.qc._scdblfinder_cluster import origin_exclusions
            origin_removed, origin_diag = origin_exclusions(
                scores, nreal, clusters, inferred)
            audit['origin_filter'] = dict(
                excluded_indices=np.flatnonzero(origin_removed).tolist(),
                excluded_count=int(origin_removed.sum()), groups_json=json.dumps(origin_diag))
            if origin_removed.all() and len(origin_removed):
                raise ValueError('all cluster artificials were filtered as unrecognizable')
        if clusters is not None:
            audit['postfit_difficulty'] = difficulty(
                scores, nreal, inferred, postfit=True, active=~origin_removed
            ).tolist()
        trace[str(iteration+1)] = dict(seed=model_seed, rounds=rounds,
            cv_rounds=cv_rounds, raw_rate_sd=raw_sd,
            excluded_real=len(real_exclude), excluded_artificial=len(art_exclude),
            prior_importance=importance, threshold=th, threshold_diagnostics=threshold_diag,
            included_real_training=int(train_include[:nreal].sum()),
            original_real_include=int(original_include[:nreal].sum()),
            unidentifiable_cutoff=unidentifiable_cutoff, corrected_rate=corrected_rate, raw_rate=raw_rate,
            predictor_schema=schema, cv_params=cv_params, final_fit_params=final_params)
        if clusters is not None:
            trace[str(iteration+1)].update(excluded_real_indices=real_exclude.tolist(),
                excluded_artificial_indices=art_exclude.tolist(), active_artificial_count=int(active.sum()))
        audit['iterations'][str(iteration+1)] = trace[str(iteration+1)]
    if np.ptp(scores) < 1e-8:
        audit['rate_correction'] = rate_trace
        audit['constant_classifier_scores'] = True
        return None, None, {'reason': 'constant_classifier_scores', 'iterations': trace,
                           'selected_features': len(features), 'pca_dimensions': rank,
                           'rates': rate_trace, 'unidentifiable_cutoff': unidentifiable_cutoff,
                           'audit': audit, 'ablation': 'full_s5'}
    corrected_rate, final_hhat = _corrected_rate(raw_rate, clusters=clusters,
        artificial_scores=None if clusters is not None else scores[nreal:], n_real=nreal)
    final_sd_fraction = SD_RATE_FRACTION
    active = ~origin_removed
    final_indices = np.r_[np.arange(nreal), nreal + np.flatnonzero(active)]
    fn_kwargs = {}
    if clusters is not None:
        from sctidy.qc._scdblfinder_cluster import expected_fn
        fn_kwargs['expected_fn'] = expected_fn(np.asarray(simulation['artificial_ids'])[active], clusters)
    th, diagnostics = _threshold(scores[final_indices], nreal, corrected_rate,
        train_include[final_indices], raw_rate=raw_rate, sd_rate_fraction=final_sd_fraction,
        sd=rate_sd, **fn_kwargs)
    diagnostics.update(raw_rate=raw_rate, corrected_rate=corrected_rate,
                       raw_rate_sd=raw_sd,
                       final_unidentifiable_fraction=final_hhat)
    audit['final_threshold'] = float(th)
    audit['final_threshold_diagnostics'] = diagnostics
    return scores[:nreal], th, dict(reason='assessed', selected_features=len(features),
        pca_dimensions=rank, pca_seed=pca_seed, knn_k=np.array(ks), iterations=trace,
        threshold_diagnostics=diagnostics, artificial_count=n_artificial,
        raw_expected_rate=raw_rate, corrected_expected_rate=corrected_rate,
        rate_correction=rate_trace, unidentifiable_cutoff=unidentifiable_cutoff,
        parent_mode='within_library_only', simulated_same_parent=int((a == b).sum()),
        audit=audit, ablation='full_s5')
