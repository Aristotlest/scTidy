"""Private kernels for the native SingleR 2.16.0 single-reference port.

Ported from the C++ libraries that SingleR 2.16.0 calls through assorthead 1.8.0
(MIT): ``singler_classic_markers`` (classic marker choice), ``scran_markers``
/ ``scran_blocks`` / ``topicks`` (wilcox marker choice: pairwise AUCs and
top-gene queues, as called by scrapper 1.8.0 ``scoreMarkers``), ``singlepp``
(scaled ranks, L2/correlation scores, quantile, fine-tuning), ``quickstats`` /
``tatami_stats`` (medians) and ``scran_aggregate`` (cluster sums), plus the R
code of SingleR 2.16.0 (GPL-3) for ``pruneScores``. See licenses/singler/NOTICE.md.

Every arithmetic step keeps the operation order of the C++ source so that the
dense-input path is reproduced to the last bit:

* scaled ranks: tie groups get ``cur_rank + (jump - 1) / 2 - (n - 1) / 2``;
  ``sum_squares += rank * rank * jump``; values ``rank * (0.5 / sqrt(ss))``,
  or all zero when ``ss == 0`` (``scaled_ranks_dense``);
* L2: a sequential sum over marker positions of the squared difference
  (``dense_l2`` / ``scaled_ranks_dense_l2``), correlation ``clamp(1 - 2 * l2)``;
* quantile: ``precompute_quantile_details`` and ``l2_to_score``.

singlepp finds the needed order statistics with an exact k-means-seeded
nearest-neighbour search; here all reference distances are computed and the
same order statistics are taken, which gives the same values.
"""
import math

import numpy as np
from numba import njit

SINGLER_VERSION = '2.16.0'


def default_number(num_labels):
    """singler_classic_markers::default_number: round(500 * (2/3)^log2(L)).

    std::round rounds halves away from zero; the argument is positive.
    """
    if num_labels == 0:
        return 0
    x = 500.0 * math.pow(2.0 / 3.0, math.log2(float(num_labels)))
    base = math.floor(x)
    return int(base) + (1 if x - base >= 0.5 else 0)


def quickstats_median_rows(x):
    """quickstats::median per row of a dense 2-D array (tatami_stats row medians).

    Odd n: the middle order statistic. Even n: ``interpolate(upper, lower, 0.5)``,
    i.e. ``upper + (lower - upper) * 0.5`` (``upper + lower`` when upper is
    infinite), where upper/lower are the order statistics n/2 and n/2 - 1.
    Empty rows give NaN. NaN inputs are not supported (callers reject them).
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[1]
    if n == 0:
        return np.full(x.shape[0], np.nan)
    s = np.sort(x, axis=1)
    half = n // 2
    upper = s[:, half]
    if n % 2:
        return upper.copy()
    lower = s[:, half - 1]
    with np.errstate(invalid='ignore'):
        out = upper + (lower - upper) * 0.5
        inf = np.isinf(upper)
        out[inf] = upper[inf] + lower[inf]
    return out


def classic_markers(medians, num_keep):
    """singler_classic_markers::choose for one block.

    ``medians`` is labels x genes (genes in reference row order). For g1 > g2,
    ``delta = med[g1] - med[g2]`` goes to pair (g1, g2) and ``-delta`` to
    (g2, g1). Each pair keeps the ``num_keep`` largest strictly positive,
    non-NaN deltas (TopQueue bound 0, open; keep_ties = false), reported by
    decreasing delta with ties broken by increasing row index. Returns
    ``{(i, j): int array of row indices}`` for i != j; diagonal pairs are empty.
    """
    L, G = medians.shape
    rows = np.arange(G)
    out = {}
    for i in range(L):
        out[(i, i)] = np.empty(0, dtype=np.int64)
    if num_keep == 0:
        for i in range(L):
            for j in range(L):
                out[(i, j)] = np.empty(0, dtype=np.int64)
        return out
    with np.errstate(invalid='ignore'):
        for g1 in range(1, L):
            for g2 in range(g1):
                delta = medians[g1] - medians[g2]
                for (a, b, d) in ((g1, g2, delta), (g2, g1, -delta)):
                    keep = d > 0                        # also drops NaN
                    cand = rows[keep]
                    vals = d[keep]
                    order = np.lexsort((cand, -vals))
                    out[(a, b)] = cand[order[:num_keep]].astype(np.int64)
    return out


def label_medians(get_block, label_index, n_labels, n_genes, budget):
    """Per-label quickstats medians over reference cells, genes in chunks.

    ``get_block(cells, start, stop)`` returns a dense cells x genes float64 block.
    """
    medians = np.empty((n_labels, n_genes), dtype=np.float64)
    for lab in range(n_labels):
        cells = np.flatnonzero(label_index == lab)
        step = max(1, int(budget // max(1, 8 * len(cells))))
        for start in range(0, n_genes, step):
            stop = min(n_genes, start + step)
            block = get_block(cells, start, stop)
            medians[lab, start:stop] = quickstats_median_rows(block.T)
    return medians


@njit(cache=True)
def _scaled_ranks_into(values, out):
    """singlepp scaled_ranks_dense on one vector; returns has_nonzero."""
    n = values.shape[0]
    if n == 0:
        return False
    order = np.argsort(values, kind='mergesort')
    center = (n - 1) / 2.0
    ss = 0.0
    cur_rank = 0
    i = 0
    while i < n:
        j = i + 1
        v = values[order[i]]
        while j < n and values[order[j]] == v:
            j += 1
        jump = float(j - i)
        mean_rank = (float(cur_rank) + (jump - 1.0) / 2.0) - center
        for t in range(i, j):
            out[order[t]] = mean_rank
        ss += mean_rank * mean_rank * jump
        cur_rank += j - i
        i = j
    if ss == 0.0:
        for t in range(n):
            out[t] = 0.0
        return False
    mult = 0.5 / math.sqrt(ss)
    for t in range(n):
        out[t] = out[t] * mult
    return True


@njit(cache=True)
def scaled_ranks_rows(x):
    """Scaled ranks of every row of a dense 2-D array."""
    out = np.empty_like(x)
    for r in range(x.shape[0]):
        _scaled_ranks_into(x[r], out[r])
    return out


@njit(cache=True)
def scaled_ranks_rows_subset(x, rows, cols):
    """Scaled ranks of ``x[rows][:, cols]`` (columns in the given order)."""
    m = cols.shape[0]
    out = np.empty((rows.shape[0], m), dtype=np.float64)
    buf = np.empty(m, dtype=np.float64)
    for r in range(rows.shape[0]):
        src = x[rows[r]]
        for c in range(m):
            buf[c] = src[cols[c]]
        _scaled_ranks_into(buf, out[r])
    return out


def quantile_details(num, quantile):
    """singlepp precompute_quantile_details -> (right_index, find_left, right_prop)."""
    num_m1 = num - 1
    raw = float(num_m1) * float(1.0 - quantile)
    upper = math.ceil(raw)
    lower = math.floor(raw)
    if upper <= num_m1:
        return int(upper), bool(upper != lower), float(raw - lower)
    return int(num_m1), False, 0.0


@njit(cache=True)
def _l2_to_corr(l2):
    v = 1.0 - 2.0 * l2
    return max(-1.0, min(1.0, v))


@njit(cache=True)
def _score_from_l2(l2, right_index, find_left, right_prop):
    """singlepp l2_to_score: interpolated order statistic of correlations."""
    s = np.sort(l2)
    right = _l2_to_corr(s[right_index])
    if not find_left:
        return right
    left = _l2_to_corr(s[right_index - 1])
    return left + (right - left) * right_prop


@njit(cache=True)
def initial_scores(query, ref, label_starts, label_order, right_index, find_left, right_prop):
    """All-label scores: query x labels.

    ``query``/``ref`` hold scaled ranks over the full marker subset. Reference
    cells of label ``l`` are ``label_order[label_starts[l]:label_starts[l+1]]``.
    L2 is ``sum_d (q_d - r_d)^2`` in marker order (``dense_l2``).
    """
    nq = query.shape[0]
    m = query.shape[1]
    L = label_starts.shape[0] - 1
    out = np.empty((nq, L), dtype=np.float64)
    for q in range(nq):
        qv = query[q]
        for lab in range(L):
            a = label_starts[lab]
            b = label_starts[lab + 1]
            l2 = np.empty(b - a, dtype=np.float64)
            for t in range(a, b):
                rv = ref[label_order[t]]
                acc = 0.0
                for d in range(m):
                    delta = qv[d] - rv[d]
                    acc += delta * delta
                l2[t - a] = acc
            out[q, lab] = _score_from_l2(l2, right_index[lab], find_left[lab], right_prop[lab])
    return out


@njit(cache=True)
def _tune_label_score(qscaled, refscaled, right_index, find_left, right_prop):
    """scaled_ranks_dense_l2 over one label's cells: sum_d (r_d - q_d)^2."""
    n = refscaled.shape[0]
    m = qscaled.shape[0]
    l2 = np.empty(n, dtype=np.float64)
    for c in range(n):
        rv = refscaled[c]
        acc = 0.0
        for d in range(m):
            delta = rv[d] - qscaled[d]
            acc += delta * delta
        l2[c] = acc
    return _score_from_l2(l2, right_index, find_left, right_prop)


def fill_labels_in_use(scores, threshold):
    """singlepp fill_labels_in_use -> (best, delta, in_use)."""
    n = len(scores)
    if n <= 1:
        return 0, float('nan'), list(range(n))
    best = int(np.argmax(scores))                 # first maximum, like std::max_element
    top = scores[best]
    bound = top - threshold
    nxt = -1000.0
    in_use = []
    for i in range(n):
        v = scores[i]
        if v >= bound:
            in_use.append(i)
        if i != best and nxt < v:
            nxt = v
    return best, top - nxt, in_use


def update_labels_in_use(scores, threshold, in_use):
    """singlepp update_labels_in_use -> (best_label, delta, new_in_use)."""
    best_index = int(np.argmax(scores))
    top = scores[best_index]
    best_label = in_use[best_index]
    bound = top - threshold
    nxt = -1000.0
    kept = []
    for i in range(len(scores)):
        v = scores[i]
        if v >= bound:
            kept.append(in_use[i])
        if i != best_index and nxt < v:
            nxt = v
    return best_label, top - nxt, kept


def find_best_and_delta(scores):
    """singlepp find_best_and_delta (no fine-tuning)."""
    n = len(scores)
    if n <= 1:
        return 0, float('nan')
    best = int(np.argmax(scores))
    others = np.delete(scores, best)
    return best, scores[best] - others.max()


class FineTuner:
    """singlepp FineTuneSingle::run with a bounded cache of reference ranks.

    ``markers[(l, l2)]`` are positions in the full marker subset, in the stored
    marker order. The fine-tuning subset is the insertion-ordered union over
    ``l`` then ``l2`` in the labels in use (``SubsetRemapper``).
    """

    def __init__(self, ref_values, label_cells, markers, details, threshold, cache_bytes):
        self.ref = ref_values
        self.label_cells = label_cells
        self.markers = markers
        self.details = details
        self.threshold = threshold
        self.cache_bytes = cache_bytes
        self._subsets = {}
        self._ranks = {}
        self._used = 0

    def _subset(self, key):
        found = self._subsets.get(key)
        if found is None:
            seen, order = set(), []
            for l in key:
                for l2 in key:
                    for c in self.markers[(l, l2)]:
                        c = int(c)
                        if c not in seen:
                            seen.add(c)
                            order.append(c)
            found = np.asarray(order, dtype=np.int64)
            self._subsets[key] = found
        return found

    def _ref_ranks(self, key, label, subset):
        found = self._ranks.get((key, label))
        if found is None:
            found = scaled_ranks_rows_subset(self.ref, self.label_cells[label], subset)
            if self._used + found.nbytes > self.cache_bytes:
                self._ranks.clear()
                self._used = 0
            if found.nbytes <= self.cache_bytes:
                self._ranks[(key, label)] = found
                self._used += found.nbytes
        return found

    def run(self, query_values, scores):
        best, delta, in_use = fill_labels_in_use(scores, self.threshold)
        current = scores
        qbuf = None
        while 1 < len(in_use) < len(current):
            key = tuple(in_use)
            subset = self._subset(key)
            qsub = np.ascontiguousarray(query_values[subset])
            qbuf = np.empty(len(subset), dtype=np.float64)
            _scaled_ranks_into(qsub, qbuf)
            new = np.empty(len(in_use), dtype=np.float64)
            for i, lab in enumerate(in_use):
                r_idx, f_left, r_prop = self.details[lab]
                new[i] = _tune_label_score(qbuf, self._ref_ranks(key, lab, subset), r_idx, f_left, r_prop)
            best, delta, in_use = update_labels_in_use(new, self.threshold, in_use)
            current = new
        return best, delta


@njit(cache=True)
def aggregate_sums(x, groups, n_groups):
    """scran_aggregate sums: per group, add cells in cell order (gene-wise)."""
    out = np.zeros((n_groups, x.shape[1]), dtype=np.float64)
    for c in range(x.shape[0]):
        g = groups[c]
        for j in range(x.shape[1]):
            out[g, j] += x[c, j]
    return out


def _r_median(values):
    """R median.default for finite doubles (mean of the two middle values)."""
    from sctidy._r.stats import r_mean
    x = np.sort(np.asarray(values, dtype=np.float64))
    n = x.size
    half = (n + 1) // 2
    if n % 2 == 1:
        return float(x[half - 1])
    return r_mean(x[half - 1:half + 1])


def prune_scores(scores, best, delta_next, nmads=3.0, min_diff_med=-math.inf, min_diff_next=0.0):
    """SingleR::pruneScores (R) with R's three-valued logic; True = pruned.

    ``delta`` is the assigned score minus the quickstats row median of the
    scores (getDeltaFromMedian). Cells whose keep flag is NA are not pruned
    (R ignores NA in the logical subassignment).
    """
    n = scores.shape[0]
    assigned = scores[np.arange(n), best]
    delta = assigned - quickstats_median_rows(scores)
    keep_val = np.ones(n, dtype=bool)          # value where known
    keep_na = np.zeros(n, dtype=bool)
    with np.errstate(invalid='ignore'):
        c1_na = np.isnan(delta)
        c1 = delta >= min_diff_med
        c2_na = np.isnan(delta_next)
        c2 = delta_next >= min_diff_next
    # R `&`: FALSE dominates NA.
    for c, c_na in ((c1, c1_na), (c2, c2_na)):
        false_now = (~keep_val & ~keep_na) | (~c & ~c_na)
        na_now = ~false_now & (keep_na | c_na)
        keep_val = ~false_now & ~na_now
        keep_na = na_now
    true_idx = np.flatnonzero(keep_val & ~keep_na)
    for lab in np.unique(best[true_idx]):
        idx = true_idx[best[true_idx] == lab]
        current = delta[idx]
        med = _r_median(current)
        mad = 1.4826 * _r_median(np.abs(current - med))
        thresh = med - nmads * mad
        keep_val[idx] = keep_val[idx] & (current >= thresh)
    return ~keep_val & ~keep_na


# ---------------------------------------------------------------------------
# de.method = "wilcox": scrapper 1.8.0 scoreMarkers(all.pairwise = de.n,
# compute.auc = TRUE, top.index.only = TRUE) -> scran_markers v0.4.0
# score_markers_best (single block, threshold 0, mean block average with the
# scran_blocks v0.1.4 "variable" weights (0, 1000)), AUC queues of topicks.

@njit(cache=True)
def _block_weight(size):
    """scran_blocks::compute_variable_weight with bounds (0, 1000)."""
    s = float(size)
    if s < 0.0 or s == 0.0:
        return 0.0
    if s > 1000.0:
        return 1.0
    return (s - 0.0) / (1000.0 - 0.0)


@njit(cache=True)
def _auc_sweep(vals, grp, pos, less_than, equal, u):
    """One step of compute_pairwise_auc (no threshold): returns the new position.

    Only the lower triangle u[l, g] (g < l) is accumulated, as upstream.
    """
    n = vals.shape[0]
    L = less_than.shape[0]
    cur_v = vals[pos]
    cur_g = grp[pos]
    pos += 1
    tied = False
    while pos != n and vals[pos] == cur_v:
        tied = True
        equal[grp[pos]] += 1.0
        pos += 1
    if tied:
        equal[cur_g] += 1.0
        for l in range(1, L):
            num_eq = equal[l]
            if num_eq != 0.0:
                for g in range(l):
                    u[l, g] += num_eq * (less_than[g] + 0.5 * equal[g])
        for l in range(L):
            less_than[l] += equal[l]
            equal[l] = 0.0
    else:
        for g in range(cur_g):
            u[cur_g, g] += less_than[g]
        less_than[cur_g] += 1.0
    return pos


@njit(cache=True)
def pairwise_auc_block(x, groups, totals):
    """AUCs of every label pair for each gene of a dense cells x genes block.

    Returns ``auc[gene, g1, g2]`` = AUC of label g1 over label g2 (diagonal 0).
    Mirrors ``compute_pairwise_auc`` (zeros as one block, ties at 0.5) and
    ``process_auc_for_rows_block_mean`` for one block, including the
    ``(U / (n1 n2 / (w1 w2))) / (w1 w2)`` arithmetic of the weighted average.
    """
    n_cells, n_genes = x.shape
    L = totals.shape[0]
    weights = np.empty(L)
    for g in range(L):
        weights[g] = _block_weight(totals[g])
    scale = np.zeros((L, L))
    full = np.zeros((L, L))
    for g1 in range(1, L):
        denom1 = float(totals[g1])
        if denom1 == 0.0:
            continue
        for g2 in range(g1):
            denom2 = float(totals[g2])
            if denom2 == 0.0:
                continue
            bw = weights[g1] * weights[g2]
            s = (denom1 * denom2) / bw
            scale[g1, g2] = s
            scale[g2, g1] = s
            full[g1, g2] += bw
            full[g2, g1] += bw
    out = np.zeros((n_genes, L, L))
    vals = np.empty(n_cells)
    grp = np.empty(n_cells, dtype=np.int64)
    less_than = np.zeros(L)
    equal = np.zeros(L)
    num_zeros = np.zeros(L, dtype=np.int64)
    u = np.zeros((L, L))
    for j in range(n_genes):
        m = 0
        for g in range(L):
            num_zeros[g] = totals[g]
        for c in range(n_cells):
            v = x[c, j]
            if v != 0.0:
                vals[m] = v
                grp[m] = groups[c]
                num_zeros[groups[c]] -= 1
                m += 1
        order = np.argsort(vals[:m])
        sv = vals[:m][order]
        sg = grp[:m][order]
        less_than[:] = 0.0
        equal[:] = 0.0
        u[:, :] = 0.0
        pos = 0
        while pos != m and sv[pos] < 0.0:
            pos = _auc_sweep(sv, sg, pos, less_than, equal, u)
        for l in range(1, L):
            num_z = num_zeros[l]
            if num_z != 0:
                for g in range(l):
                    u[l, g] += num_z * (less_than[g] + 0.5 * num_zeros[g])
        for l in range(L):
            less_than[l] += num_zeros[l]
        while pos != m:
            pos = _auc_sweep(sv, sg, pos, less_than, equal, u)
        for l in range(1, L):
            for g in range(l):
                prod = float(totals[l]) * float(totals[g])
                u[g, l] = prod - u[l, g]
        for g1 in range(L):
            for g2 in range(L):
                if g1 == g2:
                    continue
                cur = 0.0
                s = scale[g1, g2]
                if s != 0.0:
                    cur += u[g1, g2] / s
                f = full[g1, g2]
                if f != 0.0:
                    cur /= f
                else:
                    cur = np.nan
                out[j, g1, g2] = cur
    return out


def wilcox_markers(get_block, label_index, n_labels, n_genes, num_keep, budget):
    """SingleR ``.get_genes_by_de(de.method = "wilcox")`` marker rows.

    ``get_block(start, stop)`` returns the dense reference cells x genes block
    (genes in reference row order, cells matching ``label_index``). Each pair
    (i, j), i != j, keeps the ``num_keep`` genes with the largest AUC of i over
    j among AUC > 0.5 (open bound, NaN dropped, ``keep_ties = false``), by
    decreasing AUC with ties broken by increasing row index. Returns
    ``{(i, j): int array of row indices}``; diagonal pairs are empty.
    """
    L = n_labels
    totals = np.bincount(label_index, minlength=L).astype(np.int64)
    groups = np.asarray(label_index, dtype=np.int64)
    out = {(i, i): np.empty(0, dtype=np.int64) for i in range(L)}
    off = ~np.eye(L, dtype=bool)
    if num_keep == 0 or n_genes == 0:
        for i in range(L):
            for j in range(L):
                out[(i, j)] = np.empty(0, dtype=np.int64)
        return out
    # Running best per pair, kept in increasing row order so that a stable sort
    # by decreasing AUC breaks ties by row index.
    best_val = np.empty((0, L, L))
    best_idx = np.empty((0, L, L), dtype=np.int64)
    per_gene = 8 * (len(groups) + 2 * L * L)
    step = max(1, int(budget // max(1, per_gene)))
    for start in range(0, n_genes, step):
        stop = min(n_genes, start + step)
        auc = pairwise_auc_block(np.ascontiguousarray(get_block(start, stop)), groups, totals)
        with np.errstate(invalid='ignore'):
            auc = np.where(auc > 0.5, auc, -np.inf)          # open bound 0.5; NaN dropped
        idx = np.broadcast_to(np.arange(start, stop, dtype=np.int64)[:, None, None], auc.shape)
        vals = np.concatenate([best_val, auc])
        rows = np.concatenate([best_idx, idx])
        order = np.argsort(-vals, axis=0, kind='stable')[:num_keep]
        top_val = np.take_along_axis(vals, order, axis=0)
        top_idx = np.take_along_axis(rows, order, axis=0)
        back = np.argsort(top_idx, axis=0, kind='stable')
        best_val = np.take_along_axis(top_val, back, axis=0)
        best_idx = np.take_along_axis(top_idx, back, axis=0)
    for i in range(L):
        for j in range(L):
            if not off[i, j]:
                continue
            v, r = best_val[:, i, j], best_idx[:, i, j]
            keep = np.isfinite(v)
            v, r = v[keep], r[keep]
            o = np.lexsort((r, -v))
            out[(i, j)] = r[o].astype(np.int64)
    return out
