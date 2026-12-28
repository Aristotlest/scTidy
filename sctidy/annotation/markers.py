"""Cluster marker tables: one-vs-rest markers with two methods, R post-filter, scran scores.

``find_all_markers(route='seurat')`` ports Seurat ``FindAllMarkers``;
``route='scanpy'`` uses Scanpy ``rank_genes_groups``. The two are distinct
algorithms (see ``docs/MARKERS.md``). Tests are cell-level and descriptive. They
are not sample-level condition DE tests and do not treat cells as independent
biological replicates; optional sample support counts describe coverage only.
"""
import numbers
import re

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core import _workflow
from sctidy.core._adata_utils import _memory_only
from sctidy.core.single_cell import _validate, _ids
from sctidy.core._adata_utils import _log_matrix, _same_axis
from sctidy._utils.checks import _bool_flag, _strings
from sctidy._utils._leave_one_out import _audit, _effect_changes
from sctidy.core._api_utils import check_renamed, check_retired_stat_columns
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core._idents import resolve_groupby
from sctidy.core._species import tag_table_species

_QC_GENE = re.compile(r'^(?:MT-|mt-|RPL|Rpl|RPS|Rps|HSP(?!G)|Hsp(?!g))')
_QC_NAMES = frozenset({'MALAT1', 'Malat1'})
_ENSEMBL = re.compile(r'^ENS[A-Z]*G[0-9]+(?:\.[0-9]+)?$')
_CORE_COLUMNS = ['p_value', 'avg_log2_fc', 'pct_1', 'pct_2', 'adjusted_p_value', 'cluster', 'gene_id']
_SCANPY_EXTRA = ['score', 'pct_difference', 'marker_score', 'n_cells_group', 'n_cells_out_group']
_SAMPLE_COLUMNS = ['n_samples_group', 'n_samples_out_group']


def _positive_real(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
            or not np.isfinite(value) or value < 0):
        raise ValueError(f'{name} must be finite nonnegative real, not bool')
    return float(value)


def _positive_int(value, name, minimum=1):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral)
            or value < minimum):
        raise ValueError(f'{name} must be a non-bool integer >= {minimum}')
    return int(value)


def _subset(matrix, mask):
    return matrix[mask]


def _detected(matrix, mask):
    sub = _subset(matrix, mask)
    return np.asarray(sub.getnnz(axis=0) if sparse.issparse(sub) else (sub > 0).sum(axis=0)).ravel()


def _scanpy_markers(a, *, source, groupby, groups, sample_column, min_cells_group, min_pct,
                    logfc_threshold, final_min_log2_fc, final_min_pct_in_group,
                    final_min_pct_difference, adjusted_p_value_cutoff, exclude_qc_genes,
                    exclude_ensembl, max_cells_per_ident, top_n, random_seed, gene_symbol_column):
    """``find_all_markers(route='scanpy')``: Scanpy Wilcoxon, thresholds after ranking."""
    if not isinstance(groupby, str) or not groupby.strip() or groupby not in a.obs:
        raise ValueError('groupby must name an existing obs column')
    _strings(a.obs[groupby], groupby)
    if sample_column is not None:
        if not isinstance(sample_column, str) or sample_column not in a.obs:
            raise ValueError('sample_column must name an existing obs column')
        _strings(a.obs[sample_column], sample_column)
    if gene_symbol_column is not None:
        if not isinstance(gene_symbol_column, str) or gene_symbol_column not in a.var:
            raise ValueError('gene_symbol_column must name an existing var column')
        _strings(a.var[gene_symbol_column], gene_symbol_column, allow_na=True)
    min_cells = _positive_int(min_cells_group, 'min_cells_group')
    for name, value in (('min_pct', min_pct),
                        ('final_min_pct_in_group', final_min_pct_in_group),
                        ('final_min_pct_difference', final_min_pct_difference),
                        ('adjusted_p_value_cutoff', adjusted_p_value_cutoff)):
        value = _positive_real(value, name)
        if value > 1:
            raise ValueError(f'{name} must be in [0, 1]')
    final_min_log2_fc = _positive_real(final_min_log2_fc, 'final_min_log2_fc')
    logfc_threshold = _positive_real(logfc_threshold, 'logfc_threshold')
    for name, value in (('exclude_qc_genes', exclude_qc_genes),
                        ('exclude_ensembl', exclude_ensembl)):
        if type(value) is not bool:
            raise TypeError(f'{name} must be Python bool')
    if max_cells_per_ident is not None:
        max_cells_per_ident = _positive_int(max_cells_per_ident, 'max_cells_per_ident')
    if top_n is not None:
        top_n = _positive_int(top_n, 'top_n')
    random_seed = _positive_int(random_seed, 'random_seed', minimum=0)
    labels = a.obs[groupby]
    observed = list(pd.unique(labels.dropna()))
    if groups is None:
        selected = observed
    else:
        selected = _ids(groups, 'groups').tolist()
        if any(group not in observed for group in selected):
            raise ValueError('groups must be observed labels')
    if not selected:
        raise ValueError('no groups selected')
    counts = labels.value_counts()
    for group in selected:
        n_group = int(counts.get(group, 0))
        n_rest = int(a.n_obs - n_group)
        if n_group < min_cells:
            raise ValueError(f'group {group!r} has {n_group} cells < min_cells_group={min_cells}')
        if n_rest < min_cells:
            raise ValueError(f'group {group!r} leaves {n_rest} cells < min_cells_group={min_cells}')
    _same_axis(a, source)
    matrix = _log_matrix(a, source)
    matrix.eliminate_zeros()
    binary = matrix.copy()
    binary.data = np.ones_like(binary.data, dtype=np.float64)
    if max_cells_per_ident is not None:
        if max_cells_per_ident < min_cells:
            raise ValueError('max_cells_per_ident must be >= min_cells_group')
        rng = np.random.default_rng(random_seed)
        labels = labels.copy()
        for group in observed:
            rows = np.flatnonzero(labels.eq(group).fillna(False).to_numpy(dtype=bool))
            if len(rows) > max_cells_per_ident:
                drop = rng.choice(rows, size=len(rows) - max_cells_per_ident, replace=False)
                labels.iloc[drop] = pd.NA
        work_mask = labels.notna().to_numpy()
    else:
        work_mask = np.ones(a.n_obs, dtype=bool)
    total_detected = binary[work_mask].getnnz(axis=0)
    work = ad.AnnData(X=matrix[work_mask],
                      obs=pd.DataFrame({'__group__': pd.Categorical(labels[work_mask])},
                                       index=a.obs_names[work_mask]),
                      var=pd.DataFrame(index=a.var_names))
    import scanpy as sc
    sc.tl.rank_genes_groups(work, groupby='__group__', groups=selected,
                            reference='rest', method='wilcoxon', corr_method='benjamini-hochberg',
                            tie_correct=False, n_genes=None, pts=False, random_state=random_seed)
    rows = []
    for group in selected:
        table = sc.get.rank_genes_groups_df(work, group=group)
        positions = pd.Index(a.var_names).get_indexer(table['names'])
        if (positions < 0).any():
            raise ValueError('marker result contains unknown feature IDs')
        in_group = labels.eq(group).fillna(False).to_numpy(dtype=bool)
        out_group = ~in_group & work_mask
        n_in = int(in_group.sum())
        n_out = int(out_group.sum())
        detected_in = _detected(binary, in_group)
        detected_out = total_detected - detected_in
        pct_in = detected_in / n_in
        pct_out = detected_out / n_out
        # Table rows are rank-sorted; support vectors are feature-ordered.
        pct_in_rows = pct_in[positions]
        pct_out_rows = pct_out[positions]
        log2fc = table['logfoldchanges'].to_numpy(dtype=float)
        pvalue = table['pvals'].to_numpy(dtype=float)
        pvalue_adj = table['pvals_adj'].to_numpy(dtype=float)
        score = table['scores'].to_numpy(dtype=float)
        keep = (np.isfinite(pvalue_adj) & np.isfinite(log2fc) & np.isfinite(pvalue)
                & (pvalue_adj < adjusted_p_value_cutoff)
                & (log2fc > final_min_log2_fc)
                & (pct_in_rows > min_pct)
                & (pct_in_rows > final_min_pct_in_group)
                & ((pct_in_rows - pct_out_rows) > final_min_pct_difference)
                & (log2fc > logfc_threshold))
        features = table['names'].to_numpy()
        symbols = (a.var[gene_symbol_column].reindex(features).to_numpy()
                   if gene_symbol_column is not None else features)
        if exclude_qc_genes:
            keep &= np.array([_QC_GENE.match(str(f)) is None and str(f) not in _QC_NAMES
                              for f in symbols])
        if exclude_ensembl:
            keep &= np.array([_ENSEMBL.match(str(f)) is None for f in features])
        n_samples_group = (a.obs.loc[in_group, sample_column].nunique()
                           if sample_column is not None else pd.NA)
        n_samples_out = (a.obs.loc[out_group, sample_column].nunique()
                         if sample_column is not None else pd.NA)
        for i in np.flatnonzero(keep):
            row = {'p_value': pvalue[i], 'avg_log2_fc': log2fc[i], 'pct_1': pct_in_rows[i],
                   'pct_2': pct_out_rows[i], 'adjusted_p_value': pvalue_adj[i], 'cluster': group,
                   'gene_id': features[i], 'score': score[i],
                   'pct_difference': pct_in_rows[i] - pct_out_rows[i],
                   'marker_score': log2fc[i] * (pct_in_rows[i] - pct_out_rows[i]) * pct_in_rows[i],
                   'n_cells_group': n_in, 'n_cells_out_group': n_out}
            if sample_column is not None:
                row.update(n_samples_group=n_samples_group, n_samples_out_group=n_samples_out)
            rows.append(row)
    columns = _CORE_COLUMNS + _SCANPY_EXTRA + (_SAMPLE_COLUMNS if sample_column is not None else [])
    result = pd.DataFrame(rows, columns=columns)
    if result.empty:
        raise ValueError('no markers passed the configured filters')
    result = result.sort_values(['cluster', 'marker_score', 'avg_log2_fc'],
                                ascending=[True, False, False], kind='mergesort').reset_index(drop=True)
    if top_n is not None:
        result = (result.groupby('cluster', observed=True, sort=False)
                  .head(top_n).reset_index(drop=True))
    if gene_symbol_column is not None:
        result['gene_symbol'] = a.var[gene_symbol_column].reindex(result['gene_id']).to_numpy()
    result.attrs.update(route='scanpy', random_state=random_seed,
                        gene_symbol_column=gene_symbol_column, sample_column=sample_column,
                        test='wilcoxon (Scanpy rank_genes_groups, tie_correct=False)',
                        p_adjust_method='benjamini-hochberg',
                        expression_contract='user-declared natural-log1p normalized',
                        thresholds_stage='post-ranking; BH over all source features',
                        source=source, groupby=groupby,
                        note=('Exploratory cell-level one-vs-rest ranking; not sample-level '
                              'condition DE and not independent-replicate inference.'))
    return result


# --------------------------------------------------------------------------
# Seurat FindAllMarkers (test.use='wilcox', presto backend) port
# --------------------------------------------------------------------------
def _r_round3(values):
    """R (>= 4.0) ``round(x, 3)``: nearer of floor/ceil candidates in double, ties to even.

    Differs from Python ``round`` (e.g. R gives ``round(0.2625, 3) == 0.262``).
    """
    x = np.asarray(values, dtype=np.float64)
    x10 = 1000.0 * x
    i10 = np.floor(x10)
    down = i10 / 1000.0
    up = np.ceil(x10) / 1000.0
    du, dd = up - x, x - down
    return np.where((du < dd) | ((du == dd) & (np.fmod(i10, 2.0) == 1)), up, down)


def _presto_pvalues(block, n1):
    """presto ``wilcoxauc`` two-sided p-values for the first ``n1`` rows vs the rest.

    ``block`` is a cells x features CSC matrix with nonnegative values and no
    stored zeros. Ranking follows the presto 1.1.0 ``dgCMatrix`` kernel
    (``cpp_wilcox_stats_dgc``): values compared in double precision (presto
    1.0.0 used single precision), average ranks for ties, the zero block
    ranked as one tie group; normal approximation with continuity and tie
    correction. A fully tied feature (zero rank variance) gets ``z = 0``,
    i.e. p = 1, as in presto 1.1.0 ``compute_pval``.
    """
    n, m = block.shape
    indptr = block.indptr
    nnz = np.diff(indptr)
    col = np.repeat(np.arange(m), nnz)
    values = block.data.astype(np.float64)
    order = np.lexsort((values, col))
    sorted_col = col[order]
    sorted_val = values[order]
    position = np.arange(order.size) - indptr[sorted_col]          # 0-based within column
    new_run = np.ones(order.size, dtype=bool)
    new_run[1:] = (sorted_col[1:] != sorted_col[:-1]) | (sorted_val[1:] != sorted_val[:-1])
    run_id = np.cumsum(new_run) - 1
    run_start = position[new_run].astype(np.float64)
    run_len = np.bincount(run_id).astype(np.float64)
    run_col = sorted_col[new_run]
    mean_rank = run_start + (run_len - 1) / 2 + 1
    n_zero = (n - nnz).astype(np.float64)
    rank = np.empty(order.size)
    rank[order] = mean_rank[run_id] + n_zero[sorted_col]
    in_group = block.indices < n1
    grs = np.bincount(col[in_group], weights=rank[in_group], minlength=m)
    nnz1 = np.bincount(col[in_group], minlength=m).astype(np.float64)
    n2 = n - n1
    n1n2 = float(n1 * n2)
    zero_rank = (n - nnz + 1) / 2
    ustat = (n1 - nnz1) * zero_rank + grs - n1 * (n1 + 1) / 2
    ties = run_len[run_len > 1]
    tie_sum = np.bincount(run_col[run_len > 1], weights=ties ** 3 - ties, minlength=m)
    tie_sum = tie_sum + (n_zero ** 3 - n_zero)
    z = ustat - 0.5 * n1n2
    z = z - np.sign(z) * 0.5
    x1 = float(n) ** 3 - n
    x2 = 1 / (12 * (float(n) ** 2 - n))
    usigma = np.sqrt(n1n2 * ((x1 - tie_sum) * x2))
    from scipy.special import log_ndtr, ndtr
    with np.errstate(divide='ignore', invalid='ignore'):
        z = z / usigma
    z[~np.isfinite(z)] = 0.0
    pval = 2 * ndtr(-np.abs(z))
    # scipy's ndtr flushes to 0 below ~1e-308 where R's pnorm still returns
    # subnormal values; recover them from the log-CDF so p-value order (and
    # Seurat's p_val sort) is kept for extremely strong markers.
    tiny = pval == 0
    if tiny.any():
        pval[tiny] = 2 * np.exp(log_ndtr(-np.abs(z[tiny])))
    return pval


def _sides(n, cells1, cells2):
    """Row side codes (1, 2, 0 = neither), or ``None`` if the groups repeat or overlap."""
    side = np.zeros(n, dtype=np.int8)
    side[cells1] = 1
    side[cells2] = 2
    if np.count_nonzero(side == 1) != len(cells1) or np.count_nonzero(side == 2) != len(cells2):
        return None
    return side


def _column_sums(data, ptr):
    """Column sums as scipy's CSC ``sum(axis=0)`` computes them (``np.add.reduceat``)."""
    out = np.zeros(len(ptr) - 1)
    nonempty = np.flatnonzero(np.diff(ptr))
    if nonempty.size:
        out[nonempty] = np.add.reduceat(data, ptr[nonempty])
    return out


def _group_column_stats(csc, expm1, cells1, cells2):
    """Per-feature sums of ``expm1`` and detected counts of ``csc`` in each cell group.

    Equal to ``expm1[cells].sum(axis=0)`` and ``np.diff(csc[cells].tocsc().indptr)``:
    scipy's row selection keeps stored order and its column sum is ``np.add.reduceat``,
    so the entries are gathered in stored order and summed the same way, without
    copying the matrix once per group.
    """
    from sctidy._utils.exact_kernels import count_columns, split_columns
    side = _sides(csc.shape[0], cells1, cells2)
    if side is None:
        sums = tuple(np.asarray(expm1[c].sum(axis=0)).ravel() for c in (cells1, cells2))
        return sums, tuple(np.diff(csc[c].tocsc().indptr) for c in (cells1, cells2))
    detected = count_columns(csc.indptr, csc.indices, side)
    e1, e2 = count_columns(expm1.indptr, expm1.indices, side)
    d1, p1, d2, p2 = split_columns(expm1.indptr, expm1.indices, expm1.data, side,
                                   int(e1.sum()), int(e2.sum()))
    return (_column_sums(d1, p1), _column_sums(d2, p2)), detected


def _row_block(csc, rows, columns):
    """``csc[rows][:, columns].tocsc()`` with sorted indices, without the row fancy index."""
    position = np.full(csc.shape[0], -1, dtype=np.int64)
    position[rows] = np.arange(len(rows))
    if np.count_nonzero(position >= 0) != len(rows):
        block = csc[rows][:, columns].tocsc()
        block.sort_indices()
        return block
    from sctidy._utils.exact_kernels import count_selected, gather_rows
    columns = np.asarray(columns, dtype=np.int64)
    nnz = count_selected(csc.indptr, csc.indices, columns, position)
    ptr, idx, data = gather_rows(csc.indptr, csc.indices, csc.data, columns, position, nnz)
    from scipy import sparse
    return sparse.csc_matrix((data, idx, ptr), shape=(len(rows), len(columns)))


def _seurat_prefilter(csc, expm1, cells1, cells2, *, min_pct, min_diff_pct, logfc_threshold,
                      only_pos, pseudocount, log):
    """Seurat ``FoldChange`` + ``FindMarkers.default`` feature prefilter for one comparison.

    ``csc`` is cells x features (log1p values, no stored zeros), ``expm1`` the
    same matrix with ``expm1`` applied. Returns ``(tested, fc, pct1, pct2)``:
    tested feature positions and per-feature fold change and rounded pcts.
    """
    n1, n2 = len(cells1), len(cells2)
    (sum1, sum2), (det1, det2) = _group_column_stats(csc, expm1, cells1, cells2)
    with np.errstate(divide='ignore'):
        fc = log((sum1 + pseudocount) / n1) - log((sum2 + pseudocount) / n2)
    pct1 = _r_round3(det1 / n1)
    pct2 = _r_round3(det2 / n2)
    alpha_min = np.maximum(pct1, pct2)
    alpha_diff = alpha_min - np.minimum(pct1, pct2)
    keep = (alpha_min >= min_pct) & (alpha_diff >= min_diff_pct)
    keep &= (fc >= logfc_threshold) if only_pos else (np.abs(fc) >= logfc_threshold)
    return np.flatnonzero(keep), fc, pct1, pct2


def _seurat_wilcox_table(csc, names, cells1, cells2, tested, fc, pct1, pct2, *, fc_name,
                         only_pos, n_total):
    """Presto Wilcoxon p-values and Seurat ordering/Bonferroni for prefiltered features."""
    block = _row_block(csc, np.concatenate([cells1, cells2]), tested)
    pval = _presto_pvalues(block, len(cells1))
    table = pd.DataFrame({'p_value': pval, fc_name: fc[tested], 'pct_1': pct1[tested],
                          'pct_2': pct2[tested]})
    table['gene_id'] = names[tested]
    if only_pos:
        table = table[table[fc_name] > 0]
    order = np.lexsort((-np.abs(table['pct_1'].to_numpy() - table['pct_2'].to_numpy()),
                        table['p_value'].to_numpy()))
    table = table.iloc[order]
    table.insert(4, 'adjusted_p_value', np.minimum(1.0, table['p_value'].to_numpy() * n_total))
    return table


# --------------------------------------------------------------------------
# Seurat FindMarkers test.use = 't' / 'LR' (Seurat 6.0.1 DiffTTest / LRDETest)
# --------------------------------------------------------------------------
SEURAT_TESTS = ('wilcox', 't', 'LR')
_SEURAT_TEST_LABELS = {'wilcox': 'wilcox (presto)',
                       't': 't (Welch two-sample stats::t.test)',
                       'LR': 'LR (binomial glm likelihood-ratio test, lmtest::lrtest)'}
# Seurat RunDEBlocked densifies at most 2e7 values at a time; same bound here.
_BLOCK_ELEMS = 20_000_000


class _SeuratTestError(ValueError):
    """An R error raised inside a Seurat test (FindAllMarkers skips that identity)."""


def _seurat_test(test):
    if not isinstance(test, str) or test not in SEURAT_TESTS:
        raise ValueError(f"test must be one of {SEURAT_TESTS}")
    return test


def _dense_blocks(block):
    """Yield ``(start, stop, genes x cells dense float64)`` from a cells x genes CSC block."""
    n_cells, n_genes = block.shape
    step = max(1, _BLOCK_ELEMS // max(1, n_cells))
    for start in range(0, n_genes, step):
        stop = min(n_genes, start + step)
        yield start, stop, np.ascontiguousarray(block[:, start:stop].toarray().T, dtype=np.float64)


def _r_mean_var(x):
    """R ``mean()`` and ``var()`` of each row: two-pass long-double sums (summary.c, cov.c)."""
    n = x.shape[1]
    xl = x.astype(np.longdouble)
    s = xl.sum(axis=1) / n
    s = s + (xl - s[:, None]).sum(axis=1) / n
    mean = s.astype(np.float64)
    d = xl - mean.astype(np.longdouble)[:, None]
    var = ((d * d).sum(axis=1) / (n - 1)).astype(np.float64)
    return mean, var


def _r_t_two_sided(t, df):
    """R ``2 * pt(-abs(t), df)`` following nmath/pt.c of R 4.6.2 (scipy incomplete beta)."""
    from scipy.special import betainc, betaincc, betaln
    x = -np.abs(t)
    n = df
    p = np.full(np.shape(t), np.nan)
    with np.errstate(all='ignore'):
        finite = np.isfinite(x) & np.isfinite(n) & (n > 0)
        p[np.isinf(x) & ~np.isnan(n)] = 0.0                 # pt(-Inf, n) = 0
        xf, nf = x[finite], n[finite]
        nx = 1 + (xf / nf) * xf
        big = nx > 1e100
        lval = (-0.5 * nf * (2 * np.log(np.abs(xf)) - np.log(nf))
                - betaln(0.5 * nf, 0.5) - np.log(0.5 * nf))
        val = np.where(nf > xf * xf, betaincc(0.5, nf / 2., xf * xf / (nf + xf * xf)),
                       betainc(nf / 2., 0.5, 1. / nx))
        val = np.where(big, np.exp(lval), val)
        # x <= 0 flips to the upper tail: pt = val / 2, so 2 * pt = val.
        p[finite] = 2 * (val / 2.)
    return p


def _welch_t_pvalues(block, n1):
    """Seurat ``DiffTTest``: ``t.test(x = cells.1, y = cells.2)$p.value`` per feature.

    R ``t.test.default`` (Welch): ``stderr = sqrt(vx/nx + vy/ny)`` built as in
    R, ``df = stderr^4 / (stderrx^4/(nx-1) + stderry^4/(ny-1))``, two-sided
    ``2 * pt(-|t|, df)``. A feature with ``stderr < 10 * eps * max(|mx|, |my|)``
    raises R's "data are essentially constant" (all-zero features give NaN, as in R).
    """
    eps = np.finfo(np.float64).eps
    n = block.shape[0]
    nx, ny = float(n1), float(n - n1)
    out = np.empty(block.shape[1])
    for start, stop, dense in _dense_blocks(block):
        mx, vx = _r_mean_var(dense[:, :n1])
        my, vy = _r_mean_var(dense[:, n1:])
        with np.errstate(all='ignore'):
            stderrx = np.sqrt(vx / nx)
            stderry = np.sqrt(vy / ny)
            stderr = np.sqrt(stderrx * stderrx + stderry * stderry)
            df = np.power(stderr, 4.0) / (np.power(stderrx, 4.0) / (nx - 1)
                                          + np.power(stderry, 4.0) / (ny - 1))
            constant = ~np.isnan(stderr) & (stderr < 10 * eps * np.maximum(np.abs(mx), np.abs(my)))
            if constant.any():
                raise _SeuratTestError('data are essentially constant')
            tstat = (mx - my - 0.0) / stderr
        out[start:stop] = _r_t_two_sided(tstat, df)
    return out


try:  # numba is a hard dependency; plain Python is an identical slow fallback
    from numba import njit as _njit
except ImportError:  # pragma: no cover
    def _njit(*args, **kwargs):
        return (lambda f: f) if not args or not callable(args[0]) else args[0]

_DBL_EPS = float(np.finfo(np.float64).eps)
_INV_EPS = 1.0 / _DBL_EPS


@_njit(cache=False)
def _logit_linkinv(eta):
    # R stats family.c logit_linkinv: clamp at |eta| > 30.
    if eta < -30.0:
        tmp = _DBL_EPS
    elif eta > 30.0:
        tmp = _INV_EPS
    else:
        tmp = np.exp(eta)
    return tmp / (1.0 + tmp)


@_njit(cache=False)
def _logit_mu_eta(eta):
    e = np.exp(eta)
    opexp = 1.0 + e
    if eta > 30.0 or eta < -30.0:
        return _DBL_EPS
    return e / (opexp * opexp)


@_njit(cache=False)
def _neumaier(values):
    s = 0.0
    c = 0.0
    for v in values:
        t = s + v
        if abs(s) >= abs(v):
            c += (s - t) + v
        else:
            c += (v - t) + s
        s = t
    return s + c


@_njit(cache=False)
def _binomial_dev(y, mu, out):
    # R binomial_dev_resids with unit weights and y in {0, 1}.
    for i in range(y.size):
        if y[i] != 0.0:
            out[i] = 2.0 * (np.log(1.0 / mu[i]) + 0.0)
        else:
            out[i] = 2.0 * (0.0 + np.log(1.0 / (1.0 - mu[i])))
    return _neumaier(out)


@_njit(cache=False)
def _binomial_loglik(y, mu, out):
    # logLik.glm = rank - aic / 2 with the binomial aic -2 * sum(dbinom(y, 1, mu, log = TRUE));
    # dbinom_raw (R 4.6.2) for n = 1 uses log/log1p of the smaller of p and q.
    for i in range(y.size):
        p = mu[i]
        q = 1.0 - p
        if y[i] == 0.0:
            out[i] = np.log(q) if p > q else np.log1p(-p)
        else:
            out[i] = np.log1p(-q) if p > q else np.log(p)
    return -2.0 * _neumaier(out)


@_njit(cache=False)
def _glm_logit_aic(x, y, use_x):
    """R ``glm.fit`` (binomial, logit, unit weights) on ``y ~ x`` or ``y ~ 1``; returns raw aic.

    IRLS as in R 4.6.2: ``mustart = (y + 0.5) / 2``, at most 25 iterations,
    convergence when ``|dev - devold| / (|dev| + 0.1) < 1e-8``. Weighted least
    squares per step by projection on the intercept (Householder-equivalent).
    """
    n = y.size
    eta = np.empty(n)
    mu = np.empty(n)
    w = np.empty(n)
    z = np.empty(n)
    work = np.empty(n)
    for i in range(n):
        ms = (y[i] + 0.5) / 2.0
        eta[i] = np.log(ms / (1.0 - ms))
        mu[i] = _logit_linkinv(eta[i])
    devold = _binomial_dev(y, mu, work)
    for _ in range(25):
        for i in range(n):
            me = _logit_mu_eta(eta[i])
            z[i] = eta[i] + (y[i] - mu[i]) / me
            w[i] = np.sqrt((me * me) / (mu[i] * (1.0 - mu[i])))
        saa = 0.0
        sar = 0.0
        for i in range(n):
            saa += w[i] * w[i]
            sar += w[i] * (z[i] * w[i])
        if use_x:
            sac = 0.0
            for i in range(n):
                sac += w[i] * (x[i] * w[i])
            ratio = sac / saa
            spp = 0.0
            spr = 0.0
            for i in range(n):
                perp = x[i] * w[i] - w[i] * ratio
                spp += perp * perp
                spr += perp * (z[i] * w[i])
            b1 = spr / spp
            b0 = (sar - sac * b1) / saa
            for i in range(n):
                eta[i] = b0 + x[i] * b1
        else:
            b0 = sar / saa
            for i in range(n):
                eta[i] = b0
        for i in range(n):
            mu[i] = _logit_linkinv(eta[i])
        dev = _binomial_dev(y, mu, work)
        if abs(dev - devold) / (0.1 + abs(dev)) < 1e-8:
            break
        devold = dev
    return _binomial_loglik(y, mu, work)


@_njit(cache=False)
def _lr_statistics(dense, y, null_aic):
    out = np.empty(dense.shape[0])
    ll0 = 1.0 - (null_aic + 2.0) / 2.0
    for g in range(dense.shape[0]):
        x = dense[g]
        constant = True
        for i in range(1, x.size):
            if x[i] != x[0]:
                constant = False
                break
        if constant:
            out[g] = -1.0     # rank-deficient: same fit as the null model
            continue
        aic = _glm_logit_aic(x, y, True)
        ll1 = 2.0 - (aic + 4.0) / 2.0
        out[g] = 2.0 * abs(ll0 - ll1)
    return out


def _lr_pvalues(block, n1):
    """Seurat ``LRDETest`` without latent variables.

    Per feature ``glm(group ~ GENE, binomial)`` vs ``glm(group ~ 1, binomial)``
    (response 1 for ``cells.2``) and ``lmtest::lrtest``:
    ``pchisq(2 * |logLik1 - logLik0|, df = 1, lower.tail = FALSE)``. A feature
    that is constant over the tested cells makes the GENE column aliased (rank
    1, as R's pivoting QR), so both models coincide and ``p = 1``.
    """
    from scipy.special import gammaincc
    n = block.shape[0]
    y = np.concatenate([np.zeros(n1), np.ones(n - n1)])
    null_aic = _glm_logit_aic(np.zeros(n), y, False)
    out = np.empty(block.shape[1])
    for start, stop, dense in _dense_blocks(block):
        stat = _lr_statistics(dense, y, null_aic)
        p = gammaincc(0.5, stat / 2.0)
        p[stat < 0] = 1.0
        out[start:stop] = p
    return out


def _seurat_test_table(csc, names, cells1, cells2, tested, fc, pct1, pct2, *, fc_name,
                       only_pos, n_total, test):
    """Seurat FindMarkers table for ``test`` ('wilcox' is ``_seurat_wilcox_table``)."""
    if test == 'wilcox':
        return _seurat_wilcox_table(csc, names, cells1, cells2, tested, fc, pct1, pct2,
                                    fc_name=fc_name, only_pos=only_pos, n_total=n_total)
    block = _row_block(csc, np.concatenate([cells1, cells2]), tested)
    pval = (_welch_t_pvalues if test == 't' else _lr_pvalues)(block, len(cells1))
    table = pd.DataFrame({'p_value': pval, fc_name: fc[tested], 'pct_1': pct1[tested],
                          'pct_2': pct2[tested]})
    table['gene_id'] = names[tested]
    if only_pos:
        table = table[table[fc_name] > 0]
    order = np.lexsort((-np.abs(table['pct_1'].to_numpy() - table['pct_2'].to_numpy()),
                        table['p_value'].to_numpy()))
    table = table.iloc[order]
    table.insert(4, 'adjusted_p_value', np.minimum(1.0, table['p_value'].to_numpy() * n_total))
    return table


def _seurat_inputs(a, *, source, features, logfc_threshold, min_pct, min_diff_pct, only_pos,
                   max_cells_per_ident, random_seed, min_cells_group, pseudocount, base,
                   gene_symbol_column):
    """Validate the shared Seurat FindMarkers options; return the prepared matrices."""
    for name, value in (('logfc_threshold', logfc_threshold), ('min_pct', min_pct),
                        ('pseudocount', pseudocount)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) \
                or not np.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be a finite nonnegative number')
    if isinstance(min_diff_pct, (bool, np.bool_)) or not isinstance(min_diff_pct, numbers.Real) \
            or np.isnan(min_diff_pct):
        raise ValueError('min_diff_pct must be a real number (-inf disables it)')
    if isinstance(base, (bool, np.bool_)) or not isinstance(base, numbers.Real) \
            or not np.isfinite(base) or base <= 0 or base == 1:
        raise ValueError('base must be a positive number other than 1')
    if type(only_pos) is not bool:
        raise TypeError('only_pos must be Python bool')
    if gene_symbol_column is not None:
        if not isinstance(gene_symbol_column, str) or gene_symbol_column not in a.var:
            raise ValueError('gene_symbol_column must name an existing var column')
        _strings(a.var[gene_symbol_column], gene_symbol_column, allow_na=True)
    min_cells_group = _positive_int(min_cells_group, 'min_cells_group')
    if max_cells_per_ident is not None:
        max_cells_per_ident = _positive_int(max_cells_per_ident, 'max_cells_per_ident')
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, numbers.Integral):
        raise ValueError('random_seed must be an integer (R set.seed semantics)')
    _same_axis(a, source)
    matrix = _log_matrix(a, source)
    matrix.eliminate_zeros()
    var_names = pd.Index(a.var_names)
    if features is None:
        feat_pos = np.arange(a.n_vars)
    else:
        feat_pos = var_names.get_indexer(_ids(features, 'features'))
        if (feat_pos < 0).any():
            raise ValueError('features must be source feature IDs')
    csc = matrix.tocsc()[:, feat_pos]
    expm1 = csc.copy()
    expm1.data = np.expm1(expm1.data)
    log = np.log2 if base == 2 else (np.log10 if base == 10 else (lambda x: np.log(x) / np.log(base)))
    fc_name = 'avg_log2_fc' if base == 2 else ('avg_log_fc' if base == np.e else f'avg_log{base:g}_fc')
    return dict(csc=csc, expm1=expm1, names=var_names[feat_pos].to_numpy(), n_total=a.n_vars,
                log=log, fc_name=fc_name, min_cells_group=min_cells_group,
                max_cells_per_ident=max_cells_per_ident)


def _seurat_find_markers(prepared, cells1, cells2, *, min_pct, min_diff_pct, logfc_threshold,
                         only_pos, pseudocount, random_seed, test):
    """Seurat ``FindMarkers.default`` on positional cell groups; ``None`` if no feature passes.

    Prefilter on all cells, then ``set.seed(random.seed)`` + ``sample`` of each
    side above ``max.cells.per.ident``, then the test (``test.use``).
    """
    from sctidy._r.random import _RRandom
    csc = prepared['csc']
    tested, fc, pct1, pct2 = _seurat_prefilter(
        csc, prepared['expm1'], cells1, cells2, min_pct=min_pct, min_diff_pct=min_diff_pct,
        logfc_threshold=logfc_threshold, only_pos=only_pos, pseudocount=pseudocount,
        log=prepared['log'])
    if tested.size == 0:
        return None
    max_cells = prepared['max_cells_per_ident']
    if max_cells is not None:
        n1, n2 = len(cells1), len(cells2)
        rng = _RRandom(int(random_seed))
        if n1 > max_cells:
            cells1 = cells1[rng.sample_int(n1, max_cells)]
        if n2 > max_cells:
            cells2 = cells2[rng.sample_int(n2, max_cells)]
    return _seurat_test_table(csc, prepared['names'], cells1, cells2, tested, fc, pct1, pct2,
                              fc_name=prepared['fc_name'], only_pos=only_pos,
                              n_total=prepared['n_total'], test=test)


def _seurat_markers(a, *, source, groupby, features, logfc_threshold, min_pct, min_diff_pct,
                    only_pos, max_cells_per_ident, random_seed, min_cells_group, return_thresh,
                    pseudocount, base, sample_column, gene_symbol_column, test='wilcox'):
    """``find_all_markers(route='seurat')``: Seurat ``FindAllMarkers`` (wilcox via presto, t, LR)."""
    import warnings
    test = _seurat_test(test)
    if not isinstance(groupby, str) or groupby not in a.obs:
        raise ValueError('groupby must name an existing obs column')
    labels = a.obs[groupby]
    if labels.isna().any():
        raise ValueError('groupby contains missing labels')
    if isinstance(labels.dtype, pd.CategoricalDtype):
        present = set(labels.astype(object))
        idents = [c for c in labels.cat.categories if c in present]
    else:
        idents = sorted(pd.unique(labels.astype(str)))
        labels = labels.astype(str)
    label_values = labels.astype(object).to_numpy()
    if isinstance(return_thresh, (bool, np.bool_)) or not isinstance(return_thresh, numbers.Real) \
            or not np.isfinite(return_thresh) or return_thresh < 0:
        raise ValueError('return_thresh must be a finite nonnegative number')
    if sample_column is not None:
        if not isinstance(sample_column, str) or sample_column not in a.obs:
            raise ValueError('sample_column must name an existing obs column')
        _strings(a.obs[sample_column], sample_column)
    prepared = _seurat_inputs(
        a, source=source, features=features, logfc_threshold=logfc_threshold, min_pct=min_pct,
        min_diff_pct=min_diff_pct, only_pos=only_pos, max_cells_per_ident=max_cells_per_ident,
        random_seed=random_seed, min_cells_group=min_cells_group, pseudocount=pseudocount,
        base=base, gene_symbol_column=gene_symbol_column)
    min_cells_group = prepared['min_cells_group']
    n_total = prepared['n_total']
    fc_name = prepared['fc_name']
    tables = []
    for ident in idents:
        cells1 = np.flatnonzero(label_values == ident)
        cells2 = np.flatnonzero(label_values != ident)
        if len(cells1) < min_cells_group or len(cells2) < min_cells_group:
            warnings.warn(f'group {ident!r}: fewer than {min_cells_group} cells in a comparison '
                          'group; test not performed (Seurat skips it)', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
            continue
        try:
            table = _seurat_find_markers(
                prepared, cells1, cells2, min_pct=min_pct, min_diff_pct=min_diff_pct,
                logfc_threshold=logfc_threshold, only_pos=only_pos, pseudocount=pseudocount,
                random_seed=random_seed, test=test)
        except _SeuratTestError as err:
            # FindAllMarkers catches the FindMarkers error and skips this identity.
            warnings.warn(f'group {ident!r}: test not performed ({err}; Seurat skips it)',
                          UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
            continue
        if table is None:
            continue
        table = table[table['p_value'] < return_thresh]
        table.insert(5, 'cluster', ident)
        tables.append(table)
    columns = ['p_value', fc_name, 'pct_1', 'pct_2', 'adjusted_p_value', 'cluster', 'gene_id']
    result = (pd.concat(tables, ignore_index=True) if tables
              else pd.DataFrame(columns=columns))[columns]
    if result.empty:
        warnings.warn('No DE genes identified', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if sample_column is not None:
        # Support counts over all cells of each side (before any test downsampling).
        samples = a.obs[sample_column].to_numpy()
        support = {ident: (len(pd.unique(samples[label_values == ident])),
                           len(pd.unique(samples[label_values != ident]))) for ident in idents}
        result['n_samples_group'] = np.array([support[c][0] for c in result['cluster']], dtype=np.int64)
        result['n_samples_out_group'] = np.array([support[c][1] for c in result['cluster']],
                                                 dtype=np.int64)
    if gene_symbol_column is not None:
        result['gene_symbol'] = a.var[gene_symbol_column].reindex(result['gene_id']).to_numpy()
    result['cluster'] = pd.Categorical(result['cluster'], categories=idents)
    result.attrs.update(route='seurat', source=source, groupby=groupby,
                        test=_SEURAT_TEST_LABELS[test],
                        p_adjust_method='bonferroni', n_features_adjust=int(n_total),
                        note='Seurat FindAllMarkers port; cell-level one-vs-rest test, not '
                             'replicate-aware inference.')
    return result


_METHOD_DEFAULTS = {
    'seurat': dict(min_pct=0.01, random_seed=1, min_diff_pct=-np.inf, only_pos=False,
                   return_thresh=0.01, pseudocount=1.0, base=2.0, test='wilcox'),
    'scanpy': dict(min_pct=0.1, random_seed=42, adjusted_p_value_cutoff=0.05, final_min_log2_fc=0.25,
                   final_min_pct_in_group=0.1, final_min_pct_difference=0.1,
                   exclude_qc_genes=True, exclude_ensembl=False),
}
_SEURAT_ONLY = ('features', 'min_diff_pct', 'only_pos', 'return_thresh', 'pseudocount', 'base',
                'test')
_SCANPY_ONLY = ('groups', 'adjusted_p_value_cutoff', 'final_min_log2_fc', 'final_min_pct_in_group',
                'final_min_pct_difference', 'exclude_qc_genes', 'exclude_ensembl', 'top_n')


@single_threaded
def find_all_markers(data, *, source=None, groupby=None, route=None, features=None, groups=None,
                     logfc_threshold=0.1, min_pct=None, min_diff_pct=None, only_pos=None,
                     max_cells_per_ident=None, random_seed=None, min_cells_group=3,
                     return_thresh=None, pseudocount=None, base=None, test=None,
                     adjusted_p_value_cutoff=None, final_min_log2_fc=None,
                     final_min_pct_in_group=None, final_min_pct_difference=None,
                     exclude_qc_genes=None, exclude_ensembl=None, top_n=None,
                     sample_column=None, gene_symbol_column=None):
    """One-vs-rest cluster markers by the Seurat or the Scanpy method (workflow default).

    ``route='seurat'`` ports Seurat 6.0.1 ``FindAllMarkers``. ``test='wilcox'``
    (default) is the presto Wilcoxon rank-sum (normal approximation with
    continuity and tie correction); ``test='t'`` is Seurat ``DiffTTest`` (R
    Welch ``t.test`` per feature) and ``test='LR'`` is Seurat ``LRDETest``
    without latent variables (binomial ``glm(group ~ GENE)`` against
    ``glm(group ~ 1)``, ``lmtest::lrtest`` chi-square p value). An identity whose
    t test hits R's "data are essentially constant" error is skipped with a
    warning, as ``FindAllMarkers`` does. For each identity (one vs all other cells)
    ``pct_1``/``pct_2`` are detection rates rounded with R ``round(x, 3)`` and
    ``avg_log2_fc = log2((sum(expm1(x1)) + 1)/n1) - log2((sum(expm1(x2)) + 1)/n2)``
    over all cells; features are prefiltered *before* the test by ``min_pct``
    (max of the two pcts), ``min_diff_pct`` and ``logfc_threshold`` (signed when
    ``only_pos``); ``max_cells_per_ident`` downsamples each side with R's
    ``set.seed``/``sample`` stream (R RNG port) before the test; rows are ordered
    by ``p_value`` then ``-|pct_1 - pct_2|``; ``adjusted_p_value`` is Bonferroni over all
    source features; rows with ``p_value >= return_thresh`` are dropped. Groups
    with fewer than ``min_cells_group`` cells (or rest) are skipped with a
    warning, as Seurat does. Identities follow the categorical order (observed
    levels) or sorted labels. Apply the ``find_all_cluster_markers.R`` final
    filters with ``filter_all_markers``.

    ``route='scanpy'`` uses Scanpy ``rank_genes_groups(method='wilcoxon',
    reference='rest', tie_correct=False)`` with Benjamini-Hochberg adjustment
    over all source features, Scanpy's log2 fold change from expm1 of the group
    means of the log1p values,
    ``log2((expm1(mean(x_group)) + 1e-9) / (expm1(mean(x_rest)) + 1e-9))``, and
    unrounded detection rates. All thresholds are applied to the ranked table
    *after* the test: ``adjusted_p_value < adjusted_p_value_cutoff``, ``avg_log2_fc >
    final_min_log2_fc`` and ``> logfc_threshold``, ``pct_1 > min_pct`` and
    ``> final_min_pct_in_group``, ``pct_1 - pct_2 > final_min_pct_difference``,
    plus QC-name (``MT-/mt-/RPL/Rpl/RPS/Rps/HSP/Hsp`` (``HSPG*``/``Hspg*`` kept), ``MALAT1/Malat1``; matched
    on ``gene_symbol_column`` when given) and Ensembl-ID exclusions. Only positive
    markers are returned. ``groups`` selects tested groups (default all observed
    labels; missing labels are rejected by both methods); a selected group or its rest with
    fewer than ``min_cells_group`` cells raises ``ValueError``, as does an empty
    result. ``max_cells_per_ident`` subsamples each group with NumPy
    ``default_rng(random_seed)`` and detection/support then refer to retained
    cells. Rows are ordered by cluster, ``marker_score`` and ``avg_log2_fc``
    descending; ``top_n`` keeps the first rows per cluster.

    The two methods compute ``avg_log2_fc``, ``p_value`` and ``adjusted_p_value``
    differently; on the same data they give different values and the results
    are not interchangeable. See ``docs/MARKERS.md``.

    Defaults (``None`` resolves per method):

    ============================  ==========  ==========
    parameter                     seurat      scanpy
    ============================  ==========  ==========
    ``logfc_threshold``           0.1 (pre)   0.1 (post)
    ``min_pct``                   0.01 (pre)  0.1 (post)
    ``random_seed``               1           42
    ``min_cells_group``           3 (skip)    3 (raise)
    ``min_diff_pct``              -inf        n/a
    ``only_pos``                  False       n/a
    ``return_thresh``             0.01        n/a
    ``pseudocount``               1.0         n/a
    ``base``                      2.0         n/a
    ``test``                      'wilcox'    n/a
    ``features``                  all         n/a
    ``groups``                    n/a         all
    ``adjusted_p_value_cutoff``       n/a         0.05
    ``final_min_log2_fc``          n/a         0.25
    ``final_min_pct_in_group``    n/a         0.1
    ``final_min_pct_difference``  n/a         0.1
    ``exclude_qc_genes``          n/a         True
    ``exclude_ensembl``           n/a         False
    ``top_n``                     n/a         None
    ============================  ==========  ==========

    Passing a parameter marked n/a for the chosen method raises ``ValueError``;
    for ``route='seurat'`` the final filters, QC/Ensembl exclusions and
    ``top_n`` belong to ``filter_all_markers``. ``max_cells_per_ident``,
    ``sample_column`` and ``gene_symbol_column`` apply to both.

    Returns one DataFrame with columns ``p_value, avg_log2_fc, pct_1, pct_2,
    adjusted_p_value, cluster, gene_id`` (``avg_log_fc``/``avg_log{base}FC`` for a
    Seurat ``base`` other than 2). The Scanpy method appends ``score`` (Wilcoxon
    z), ``pct_difference``, ``marker_score = avg_log2_fc * (pct_1 - pct_2) *
    pct_1``, ``n_cells_group`` and ``n_cells_out_group``. With ``sample_column``
    either method appends ``n_samples_group``/``n_samples_out_group``: the number
    of samples with at least one cell in the group and in the rest; they never
    change the test. With ``gene_symbol_column`` a ``gene_symbol`` annotation is
    appended; ``gene_id`` stays the source feature ID. ``attrs['route']`` records
    the route. The input is never modified. Cell-level tests; not sample-level
    condition DE and not replicate-aware inference.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` (in memory).
    source : default None
        Expression matrix: ``'X'``, ``'layer:<key>'`` or ``'raw'``; its feature IDs and order must
        equal the main ``var_names``. ``None`` picks the one source registered as natural-log1p
        normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
        ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize); among
        several the object default (``set_default_source``) chooses, otherwise it raises, as it
        does when there is none. A source registered as raw counts (``X`` and ``layers['counts']``
        as loaded) raises.
    groupby : default None
        ``obs`` column with the identities to test. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    route : default None
        ``'seurat'`` or ``'scanpy'``; the two are different algorithms with non-interchangeable
        statistics. ``None`` follows the object's workflow (``set_workflow``): ``'scanpy'`` under
        ``'scanpy_default'``, else ``'seurat'``.
    features : default None
        Seurat only: restrict testing to these source feature IDs (default all).
    groups : default None
        Scanpy only: groups to test (default all observed labels); unknown labels are rejected.
    logfc_threshold : default 0.1
        Minimum ``avg_log2_fc``; Seurat: pre-test filter (signed when ``only_pos``), Scanpy:
        post-ranking filter.
    min_pct : default None
        Minimum detection rate; Seurat: pre-test on max of ``pct_1``/``pct_2`` (default 0.01);
        Scanpy: post-ranking on ``pct_1`` (default 0.1).
    min_diff_pct : default None
        Seurat only: minimum ``pct_1 - pct_2`` difference before the test (default ``-inf``).
    only_pos : default None
        Seurat only: keep only positive fold changes (default ``False``).
    max_cells_per_ident : default None
        Downsample before the test (Seurat: each side to at most this many cells, R
        ``set.seed``/``sample`` port; Scanpy: each observed group to at most this many cells, NumPy
        ``default_rng``).
    random_seed : default None
        Seed for downsampling (default 1 for Seurat, 42 for Scanpy).
    min_cells_group : default 3
        Minimum cells in a group and in its rest; Seurat skips the group with a warning, Scanpy
        raises ``ValueError``.
    return_thresh : default None
        Seurat only: drop rows with ``p_value >= return_thresh`` (default 0.01).
    pseudocount : default None
        Seurat only: pseudocount in the fold-change calculation (default 1.0).
    base : default None
        Seurat only: logarithm base of the fold change (default 2.0); other bases rename the column
        ``avg_log_fc``/``avg_log{base}_fc``.
    test : default None
        Seurat only: ``'wilcox'`` (presto Wilcoxon, default), ``'t'`` (Welch t test) or ``'LR'``
        (logistic-regression likelihood-ratio test).
    adjusted_p_value_cutoff : default None
        Scanpy only: keep rows with ``adjusted_p_value`` below this (default 0.05).
    final_min_log2_fc : default None
        Scanpy only: keep rows with ``avg_log2_fc`` above this (default 0.25).
    final_min_pct_in_group : default None
        Scanpy only: keep rows with ``pct_1`` above this (default 0.1).
    final_min_pct_difference : default None
        Scanpy only: keep rows with ``pct_1 - pct_2`` above this (default 0.1).
    exclude_qc_genes : default None
        Scanpy only: drop mitochondrial, ribosomal, heat-shock and MALAT1 names (default ``True``).
    exclude_ensembl : default None
        Scanpy only: drop Ensembl-ID features (default ``False``).
    top_n : default None
        Scanpy only: keep the first ``top_n`` rows per cluster.
    sample_column : default None
        Optional ``obs`` column; appends ``n_samples_group``/``n_samples_out_group`` (samples with
        at least one cell); never changes the test.
    gene_symbol_column : default None
        Optional ``var`` column appended as ``gene_symbol`` (Scanpy QC-name exclusion matches on
        it).

    Returns
    -------
    ``pandas.DataFrame`` with ``p_value, avg_log2_fc, pct_1, pct_2, adjusted_p_value, cluster,
    gene_id`` (``adjusted_p_value`` is Bonferroni for Seurat, BH for Scanpy); the Scanpy method
    adds ``score, pct_difference, marker_score, n_cells_group, n_cells_out_group``; optional
    sample-support and ``gene_symbol`` columns; ``attrs['route']`` records the method. When the
    object records a species (``uns['sctidy']['species']``), the table carries it in
    ``attrs['species']``, which ``run_overrepresentation_analysis`` reads.

    Examples
    --------
    >>> from sctidy.annotation.markers import find_all_markers
    >>> markers = find_all_markers(adata, source='layer:lognorm', groupby='seurat_louvain_res_0_5', only_pos=True)
    """
    groupby = resolve_groupby(data, groupby, caller='find_all_markers')
    from sctidy.core.tidy_object import sctidy_object
    method = _workflow.route(data, route)
    if not isinstance(method, str) or method not in _METHOD_DEFAULTS:
        raise ValueError("route must be 'seurat' or 'scanpy'")
    given = dict(features=features, groups=groups, min_diff_pct=min_diff_pct, only_pos=only_pos,
                 return_thresh=return_thresh, pseudocount=pseudocount, base=base, test=test,
                 adjusted_p_value_cutoff=adjusted_p_value_cutoff, final_min_log2_fc=final_min_log2_fc,
                 final_min_pct_in_group=final_min_pct_in_group,
                 final_min_pct_difference=final_min_pct_difference,
                 exclude_qc_genes=exclude_qc_genes, exclude_ensembl=exclude_ensembl, top_n=top_n)
    other, foreign = (('scanpy', _SCANPY_ONLY) if method == 'seurat' else ('seurat', _SEURAT_ONLY))
    passed = [name for name in foreign if given[name] is not None]
    if passed:
        hint = (' (apply the final filters, gene exclusions and top_n with filter_all_markers)'
                if method == 'seurat' else '')
        raise ValueError(f"{', '.join(passed)} only apply to route='{other}', not "
                         f"route='{method}'{hint}")
    a = data.adata if isinstance(data, sctidy_object) else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _memory_only(a)
    _validate(a)
    source = _marker_source(a, source)
    options = {k: v for k, v in dict(given, min_pct=min_pct, random_seed=random_seed).items()
               if k in _METHOD_DEFAULTS[method] or k in ('features', 'groups', 'top_n')}
    for name, default in _METHOD_DEFAULTS[method].items():
        if options.get(name) is None:
            options[name] = default
    common = dict(source=source, groupby=groupby, logfc_threshold=logfc_threshold,
                  max_cells_per_ident=max_cells_per_ident, min_cells_group=min_cells_group,
                  sample_column=sample_column, gene_symbol_column=gene_symbol_column)
    if method == 'seurat':
        options.pop('groups')
        options.pop('top_n')
        result = _seurat_markers(a, **common, **options)
    else:
        options.pop('features')
        result = _scanpy_markers(a, **common, **options)
    return tag_table_species(result, a)


def _marker_source(adata, source):
    """Expression source of a marker test, from the source registry ``uns['sctidy']['sources']``.

    ``None`` resolves to the one source registered as ``kind='log1p_normalized'``
    (``sctidy.core._sources.resolve_source``); an explicit source registered as raw counts raises.
    """
    from sctidy.core._sources import LOG1P, resolve_source
    return resolve_source(adata, source, LOG1P, strict=True)


def _minimump(pvalues):
    """metap 1.14 ``minimump(p)$p`` (``wilkinsonp(p, r = 1)``): ``pbeta(min(p), 1, k)``.

    ``p`` outside [0, 1] are dropped; fewer than two valid values give NaN (metap
    returns ``NA`` with a warning). ``pbeta(x, 1, k) = 1 - (1 - x)^k`` is
    evaluated as ``-expm1(k * log1p(-x))``.
    """
    keep = (pvalues >= 0) & (pvalues <= 1)
    if keep.sum() < 2:
        return np.nan, True
    k = int(keep.sum())
    x = float(np.min(pvalues[keep]))
    return float(-np.expm1(k * np.log1p(-x))), False


def _label_strings(values, name):
    if isinstance(values, str):
        values = [values]
    try:
        values = list(values)
    except TypeError:
        raise TypeError(f'{name} must be a string or a list of strings') from None
    if not values or any(not isinstance(v, str) for v in values) or len(set(values)) != len(values):
        raise ValueError(f'{name} must be a non-empty list of distinct strings')
    return values


@single_threaded
def find_conserved_markers(data, *, source=None, groupby=None, group, grouping_column, reference=None,
                           test='wilcox', features=None, logfc_threshold=0.1, min_pct=0.01,
                           min_diff_pct=-np.inf, only_pos=False, max_cells_per_ident=None,
                           random_seed=1, min_cells_group=3, pseudocount=1.0, base=2.0,
                           gene_symbol_column=None):
    """Markers of ``group`` conserved across the levels of ``grouping_column``.

    Port of Seurat 6.0.1 ``FindConservedMarkers(ident.1 = group, ident.2 =
    reference, grouping.var = grouping_column)`` with its default
    ``meta.method = metap::minimump``. Within each level of ``grouping_column``
    the cells of ``group`` (labels of ``groupby``; one label or a list) are tested
    against the cells of ``reference`` in the same level, or against all other
    cells of that level when ``reference`` is ``None``, with the Seurat
    ``FindMarkers`` port used by ``find_all_markers(route='seurat')`` (same
    ``test``, prefilters, fold change, detection rates, ``max_cells_per_ident``
    downsampling with R's ``set.seed(random_seed)``/``sample`` and Bonferroni
    over all source features; no ``return_thresh``).

    Levels are visited as R ``names(sort(table(grouping)))``: ascending cell
    count, ties in level order (categorical categories, unused ones included,
    otherwise sorted strings). A level is skipped with a warning when a
    ``group`` label is absent from it, when it has fewer than ``min_cells_group``
    ``group`` cells, or when a ``reference`` label is absent from it. A level
    whose rest is empty (``reference=None``), whose reference side has fewer than
    ``min_cells_group`` cells, or whose t test meets constant data raises
    ``ValueError``, as the R function stops. Only features returned by every
    tested level are kept, in the order of the first tested level.

    Returns one DataFrame: ``gene_id``, then for each tested level ``L`` the
    columns ``L_p_value``, ``L_avg_log2_fc``, ``L_pct_1``, ``L_pct_2``,
    ``L_adjusted_p_value`` (fold-change name follows ``base`` as in
    ``find_all_markers``), then, when at least two levels were tested,
    ``max_p_value`` (row maximum of the ``L_p_value``) and ``minimump_p_value``
    (``1 - (1 - min p)^k`` over the ``k`` non-missing level p values; NaN when
    fewer than two), with rows ordered by ``minimump_p_value`` (stable, NaN last).
    With a single tested level a warning is issued and the two columns are
    omitted. ``gene_symbol_column`` appends ``gene_symbol``. ``attrs`` record the
    tested and skipped levels. Missing ``groupby``/``grouping_column`` values
    are rejected. The input is never modified. Cell-level descriptive test; not
    replicate-aware inference.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` (in memory).
    source : default None
        ``'X'``, ``'layer:<key>'`` or ``'raw'`` with natural-log1p values on the main feature axis.
        ``None`` picks the one source registered as natural-log1p normalized in
        ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
        ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize); among
        several the object default (``set_default_source``) chooses, otherwise it raises, as it
        does when there is none.
    groupby : default None
        ``obs`` column holding the identity labels; missing values rejected. ``None`` uses the
        active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
        ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
    group : required
        One label or a list of distinct labels of ``groupby`` forming the tested side.
    grouping_column : required
        ``obs`` column whose levels are tested separately (must differ from ``groupby``; missing
        values rejected).
    reference : default None
        Label(s) of the comparison side; ``None`` uses all other cells of the level. Must not share
        labels with ``group``.
    test : default 'wilcox'
        ``'wilcox'``, ``'t'`` or ``'LR'``, as in ``find_all_markers``.
    features : default None
        Restrict testing to these source feature IDs.
    logfc_threshold : default 0.1
        Pre-test fold-change filter.
    min_pct : default 0.01
        Pre-test minimum detection rate (max of the two sides).
    min_diff_pct : default -np.inf
        Pre-test minimum detection-rate difference.
    only_pos : default False
        Keep only positive fold changes.
    max_cells_per_ident : default None
        Downsample each side before the test (R ``set.seed``/``sample`` port).
    random_seed : default 1
        Seed for downsampling.
    min_cells_group : default 3
        Levels with fewer ``group`` cells are skipped with a warning; a reference side below this
        raises ``ValueError``.
    pseudocount : default 1.0
        Pseudocount in the fold-change calculation.
    base : default 2.0
        Logarithm base of the fold change (sets the fold-change column name).
    gene_symbol_column : default None
        Optional ``var`` column appended as ``gene_symbol``.

    Returns
    -------
    ``pandas.DataFrame`` with ``gene_id``, per tested level ``L`` the columns ``L_p_value,
    L_avg_log2_fc, L_pct_1, L_pct_2, L_adjusted_p_value``, and, when at least two levels were
    tested, ``max_p_value`` and ``minimump_p_value`` (rows ordered by it); ``attrs`` record tested
    and skipped levels. When the object records a species (``uns['sctidy']['species']``), the table
    carries it in ``attrs['species']``, which ``run_overrepresentation_analysis`` reads.

    Examples
    --------
    >>> from sctidy.annotation.markers import find_conserved_markers
    >>> conserved = find_conserved_markers(adata, source='layer:lognorm', groupby='celltype', group='T cells', grouping_column='condition', only_pos=True)
    """
    groupby = resolve_groupby(data, groupby, caller='find_conserved_markers')
    import warnings
    from sctidy.core.tidy_object import sctidy_object
    a = data.adata if isinstance(data, sctidy_object) else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _memory_only(a)
    _validate(a)
    source = _marker_source(a, source)
    test = _seurat_test(test)
    for name, column in (('groupby', groupby), ('grouping_column', grouping_column)):
        if not isinstance(column, str) or column not in a.obs:
            raise ValueError(f'{name} must name an existing obs column')
        if a.obs[column].isna().any():
            raise ValueError(f'{name} contains missing values')
    if groupby == grouping_column:
        raise ValueError('groupby and grouping_column must differ')
    group = _label_strings(group, 'group')
    if reference is not None:
        reference = _label_strings(reference, 'reference')
        if set(reference) & set(group):
            raise ValueError('reference must not share labels with group')
    prepared = _seurat_inputs(
        a, source=source, features=features, logfc_threshold=logfc_threshold, min_pct=min_pct,
        min_diff_pct=min_diff_pct, only_pos=only_pos, max_cells_per_ident=max_cells_per_ident,
        random_seed=random_seed, min_cells_group=min_cells_group, pseudocount=pseudocount,
        base=base, gene_symbol_column=gene_symbol_column)
    min_cells_group = prepared['min_cells_group']
    idents = a.obs[groupby].astype(str).to_numpy(dtype=object)
    grouping = a.obs[grouping_column]
    if isinstance(grouping.dtype, pd.CategoricalDtype):
        level_order = [str(c) for c in grouping.cat.categories]
    else:
        level_order = sorted(pd.unique(grouping.astype(str)))
    grouping = grouping.astype(str).to_numpy(dtype=object)
    counts = pd.Series(grouping).value_counts()
    sizes = [int(counts.get(level, 0)) for level in level_order]
    levels = [level_order[i] for i in sorted(range(len(sizes)), key=lambda i: sizes[i])]
    in_group = np.isin(idents, group)
    tables, skipped = {}, []
    for level in levels:
        in_level = grouping == level
        present = set(idents[in_level])
        missing = [g for g in group if g not in present]
        if missing:
            warnings.warn(f"Identity: {', '.join(missing)} not present in group {level}. "
                          f'Skipping {level}', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
            skipped.append(level)
            continue
        cells1 = np.flatnonzero(in_level & in_group)
        if len(cells1) < min_cells_group:
            warnings.warn(f"{level} has fewer than {min_cells_group} cells in Identity: "
                          f"{', '.join(group)}. Skipping {level}", UserWarning,
                          skip_file_prefixes=SKIP_PACKAGE_FRAMES)
            skipped.append(level)
            continue
        if reference is None:
            cells2 = np.flatnonzero(in_level & ~in_group)
            if cells2.size == 0:
                raise ValueError(f"Only one identity class present: {', '.join(group)} "
                                 f'(level {level})')
        else:
            missing = [r for r in reference if r not in present]
            if missing:
                warnings.warn(f"Identity: {', '.join(missing)} not present in group {level}. "
                              f'Skipping {level}', UserWarning,
                              skip_file_prefixes=SKIP_PACKAGE_FRAMES)
                skipped.append(level)
                continue
            cells2 = np.flatnonzero(in_level & np.isin(idents, reference))
        if len(cells2) < min_cells_group:
            raise ValueError(f'level {level}: cell group 2 has fewer than {min_cells_group} cells')
        try:
            table = _seurat_find_markers(
                prepared, cells1, cells2, min_pct=min_pct, min_diff_pct=min_diff_pct,
                logfc_threshold=logfc_threshold, only_pos=only_pos, pseudocount=pseudocount,
                random_seed=random_seed, test=test)
        except _SeuratTestError as err:
            raise ValueError(f'level {level}: {err}') from None
        if table is None:
            warnings.warn(f'level {level}: no features pass the prefilters', UserWarning,
                          skip_file_prefixes=SKIP_PACKAGE_FRAMES)
            table = pd.DataFrame(columns=['p_value', prepared['fc_name'], 'pct_1', 'pct_2',
                                          'adjusted_p_value', 'gene_id'])
        tables[level] = table.set_index('gene_id')
    if not tables:
        raise ValueError('no level of grouping_column could be tested')
    tested = list(tables)
    conserved = list(tables[tested[0]].index)
    for level in tested[1:]:
        keep = set(tables[level].index)
        conserved = [g for g in conserved if g in keep]
    blocks = []
    for level in tested:
        block = tables[level].loc[conserved]
        block.columns = [f'{level}_{c}' for c in block.columns]
        blocks.append(block)
    result = pd.concat(blocks, axis=1)
    result.index.name = 'gene_id'
    result = result.reset_index()
    if len(tested) > 1:
        pcols = [f'{level}_p_value' for level in tested]
        pmat = result[pcols].to_numpy(dtype=np.float64)
        result['max_p_value'] = (np.max(pmat, axis=1) if len(result) else np.empty(0))
        combined, few = [], False
        for row in pmat:
            value, invalid = _minimump(row[~np.isnan(row)])
            combined.append(value)
            few |= invalid
        if few:
            warnings.warn('minimump: fewer than two valid p values for some features; '
                          'minimump_p_value is NaN there (metap returns NA)', UserWarning,
                          skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        result['minimump_p_value'] = np.asarray(combined, dtype=np.float64)
        order = np.argsort(result['minimump_p_value'].to_numpy(), kind='stable')
        result = result.iloc[order].reset_index(drop=True)
    else:
        warnings.warn('Only a single group was tested', UserWarning,
                      skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if gene_symbol_column is not None:
        result['gene_symbol'] = a.var[gene_symbol_column].reindex(result['gene_id']).to_numpy()
    result.attrs.update(method='seurat FindConservedMarkers', source=source, groupby=groupby,
                        group=list(group), reference=None if reference is None else list(reference),
                        grouping_column=grouping_column, test=_SEURAT_TEST_LABELS[test],
                        tested_levels=tested, skipped_levels=skipped,
                        meta_method='metap::minimump', p_adjust_method='bonferroni (per level)',
                        n_features_adjust=int(prepared['n_total']),
                        note='Seurat FindConservedMarkers port; cell-level test per level, '
                             'not replicate-aware inference.')
    return tag_table_species(result, a)


# HSP(?!G) keeps the non-heat-shock gene HSPG2 (perlecan), as find_all_cluster_markers.R.
_R_QC_GENE = r'^(?:MT-|RPL|RPS|HSP(?!G))'


@single_threaded
def filter_all_markers(markers, *, adjusted_p_value_cutoff=0.05, final_min_log2_fc=0.25,
                       final_min_pct_in_group=0.1, final_min_pct_difference=0.1,
                       exclude_ensembl=True, exclude_qc_genes=True,
                       qc_gene_pattern=_R_QC_GENE, qc_gene_names=('MALAT1',),
                       top_n=None):
    """Post-filter a ``find_all_markers(route='seurat')`` table as find_all_cluster_markers.R does.

    Gene-name filters run first: Ensembl ``ENSG`` IDs, then ``qc_gene_pattern`` and
    ``qc_gene_names`` (R defaults ``^(?:MT-|RPL|RPS|HSP(?!G))`` and ``MALAT1``; no mouse
    prefixes). Rows are kept when ``adjusted_p_value < adjusted_p_value_cutoff``,
    ``avg_log2_fc > final_min_log2_fc``, ``pct_1 > final_min_pct_in_group`` and
    ``pct_1 - pct_2 > final_min_pct_difference``; all comparisons are strict and
    missing values drop the row. ``marker_score = avg_log2_fc * (pct_1 - pct_2) *
    pct_1`` is appended, and rows are ordered by cluster (categorical level order,
    otherwise sorted labels), ``marker_score`` descending, then ``avg_log2_fc``
    descending; ties keep input order. ``top_n`` keeps the first rows of each
    cluster, which equals dplyr ``slice_max(marker_score, n, with_ties = FALSE)``
    on that order.

    Differences from the R script: the adjusted_p_value threshold is a parameter (R fixes
    0.05), the Ensembl and QC exclusions are configurable, and a table that has only
    a natural-log ``avg_log_fc`` column (Seurat v3 or ``base=e``) is converted to
    ``avg_log2_fc = avg_log_fc / ln 2`` (R copied it unconverted). Plots, scran
    scoreMarkers and sample consistency are not part of this function. Extra
    columns (e.g. sample support) are carried along. Returns one new DataFrame;
    the input is never modified.

    A ``route='scanpy'`` table (``attrs['route'] == 'scanpy'``) raises
    ``ValueError``: that method already applies its own thresholds after ranking
    (pass them to ``find_all_markers``), and its statistics differ from the
    Seurat values these filters were written for.

    Parameters
    ----------
    markers : required
        Marker table from ``find_all_markers(route='seurat')``.
    adjusted_p_value_cutoff : default 0.05
        Keep rows with ``adjusted_p_value`` strictly below this.
    final_min_log2_fc : default 0.25
        Keep rows with ``avg_log2_fc`` strictly above this.
    final_min_pct_in_group : default 0.1
        Keep rows with ``pct_1`` strictly above this.
    final_min_pct_difference : default 0.1
        Keep rows with ``pct_1 - pct_2`` strictly above this.
    exclude_ensembl : default True
        Drop Ensembl gene IDs (``ENSG...``, ``ENSMUSG...``).
    exclude_qc_genes : default True
        Drop genes matching ``qc_gene_pattern`` or listed in ``qc_gene_names``.
    qc_gene_pattern : default _R_QC_GENE
        Regular expression for QC gene names; the module constant is ``^(?:MT-|RPL|RPS|HSP(?!G))``
        (no mouse prefixes).
    qc_gene_names : default ('MALAT1',)
        Exact gene names additionally excluded as QC genes.
    top_n : default None
        Keep the first ``top_n`` rows per cluster (equivalent to dplyr ``slice_max(marker_score, n,
        with_ties = FALSE)``).

    Returns
    -------
    new ``pandas.DataFrame`` with the retained rows plus ``marker_score``; extra input columns are
    carried along.

    Examples
    --------
    >>> from sctidy.annotation.markers import filter_all_markers
    >>> filtered = filter_all_markers(markers, adjusted_p_value_cutoff=0.05, top_n=10)
    """
    if not isinstance(markers, pd.DataFrame):
        raise TypeError('markers must be a DataFrame from find_all_markers')
    if markers.attrs.get('route') == 'scanpy':
        raise ValueError("filter_all_markers applies to find_all_markers(route='seurat') output; "
                         "route='scanpy' output is already filtered after ranking (pass its "
                         "threshold parameters to find_all_markers instead)")
    for name, value in (('exclude_ensembl', exclude_ensembl), ('exclude_qc_genes', exclude_qc_genes)):
        if type(value) is not bool:
            raise TypeError(f'{name} must be Python bool')
    for name, value in (('final_min_log2_fc', final_min_log2_fc),
                        ('final_min_pct_in_group', final_min_pct_in_group),
                        ('final_min_pct_difference', final_min_pct_difference)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value):
            raise ValueError(f'{name} must be a finite real number')
    if (isinstance(adjusted_p_value_cutoff, (bool, np.bool_)) or not isinstance(adjusted_p_value_cutoff, numbers.Real)
            or not 0 < adjusted_p_value_cutoff <= 1):
        raise ValueError('adjusted_p_value_cutoff must be a real number in (0, 1]')
    if top_n is not None:
        top_n = _positive_int(top_n, 'top_n')
    if isinstance(qc_gene_names, str) or not isinstance(qc_gene_names, (list, tuple, set, frozenset)):
        raise TypeError('qc_gene_names must be a list, tuple or set of gene names')
    try:
        qc_regex = re.compile(qc_gene_pattern)
    except (re.error, TypeError) as exc:
        raise ValueError('qc_gene_pattern must be a valid regular expression') from exc
    table = markers.copy()
    if 'avg_log2_fc' not in table and 'avg_log_fc' in table:
        # avg_log_fc is a natural-log fold change (Seurat v3 / base=e); convert to log2
        # so final_min_log2_fc and marker_score use the documented log2 scale. The R
        # script copied the column without conversion; that was a scale error.
        table['avg_log2_fc'] = pd.to_numeric(table['avg_log_fc'], errors='coerce') / np.log(2)
    missing = [c for c in ('cluster', 'gene_id', 'adjusted_p_value', 'pct_1', 'pct_2', 'avg_log2_fc') if c not in table]
    if missing:
        check_renamed([c for c in ('gene', 'pct.1', 'pct.2') if c in table], where='marker table')
        check_retired_stat_columns(table, 'markers')
        raise ValueError('markers is missing required column(s): ' + ', '.join(missing))
    for column in ('adjusted_p_value', 'pct_1', 'pct_2', 'avg_log2_fc'):
        if not pd.api.types.is_numeric_dtype(table[column]) or pd.api.types.is_bool_dtype(table[column]):
            raise ValueError(f'markers column {column} must be numeric')
    if table.empty:
        raise ValueError('markers contains no rows')
    if table['gene_id'].isna().any() or table['cluster'].isna().any():
        raise ValueError('markers gene_id and cluster must not contain missing values')
    genes = table['gene_id'].astype(str)
    keep = np.ones(len(table), dtype=bool)
    if exclude_ensembl:
        keep &= ~genes.str.contains(_ENSEMBL.pattern, regex=True).to_numpy()
    if exclude_qc_genes:
        names = frozenset(str(n) for n in qc_gene_names)
        keep &= ~(genes.str.contains(qc_regex.pattern, regex=True).to_numpy() | genes.isin(names).to_numpy())
    table = table.loc[keep]
    if table.empty:
        raise ValueError('no markers remain after gene-name filtering')
    fc = table['avg_log2_fc'].to_numpy(dtype=float)
    pct1 = table['pct_1'].to_numpy(dtype=float)
    pct2 = table['pct_2'].to_numpy(dtype=float)
    padj = table['adjusted_p_value'].to_numpy(dtype=float)
    with np.errstate(invalid='ignore'):
        passed = ((padj < adjusted_p_value_cutoff) & (fc > final_min_log2_fc)
                  & (pct1 > final_min_pct_in_group) & ((pct1 - pct2) > final_min_pct_difference))
    table = table.loc[passed]
    if table.empty:
        raise ValueError('no markers passed the configured filtering thresholds')
    fc, pct1, pct2 = fc[passed], pct1[passed], pct2[passed]
    score = fc * (pct1 - pct2) * pct1
    table = table.assign(marker_score=score)
    cluster = table['cluster']
    codes = (cluster.cat.codes.to_numpy() if isinstance(cluster.dtype, pd.CategoricalDtype)
             else pd.factorize(cluster, sort=True)[0])
    order = np.lexsort((-fc, -score, codes))
    result = table.iloc[order].reset_index(drop=True)
    if top_n is not None:
        result = result.groupby('cluster', observed=True, sort=False).head(top_n).reset_index(drop=True)
    result.attrs.update(post_filter='find_all_cluster_markers.R', adjusted_p_value_cutoff=float(adjusted_p_value_cutoff),
                        top_n=top_n)
    return result


_SCORE_EFFECTS = ('logFC.cohen', 'AUC', 'logFC.detected')
# scran effect names -> scTidy column stems (mean_/min_/median_/max_/rank_ prefixes).
_SCORE_EFFECT_PUBLIC = {'logFC.cohen': 'log_fc_cohen', 'AUC': 'auc', 'logFC.detected': 'log_fc_detected'}


def _min_rank(effects):
    """scran computeMinRank: per-comparison min-ties rank of decreasing effect."""
    from scipy.stats import rankdata
    ranks = np.full(effects.shape, np.nan)
    for j in range(effects.shape[1]):
        column = effects[:, j]
        finite = ~np.isnan(column)
        ranks[finite, j] = rankdata(-column[finite], method='min')
    with np.errstate(invalid='ignore'):
        out = np.where(np.isnan(ranks).all(axis=1), np.nan,
                       np.nanmin(np.where(np.isnan(ranks), np.inf, ranks), axis=1))
    return out


def _row_summary(effects):
    with np.errstate(invalid='ignore'), __import__('warnings').catch_warnings():
        __import__('warnings').simplefilter('ignore', RuntimeWarning)
        empty = np.isnan(effects).all(axis=1)
        mean = np.nanmean(effects, axis=1)
        low = np.where(empty, np.inf, np.nanmin(np.where(np.isnan(effects), np.inf, effects), axis=1))
        high = np.where(empty, -np.inf, np.nanmax(np.where(np.isnan(effects), -np.inf, effects), axis=1))
        median = np.nanmedian(effects, axis=1)
    return mean, low, median, high


@sctidy_io
@single_threaded
def score_markers(data, *, source=None, groupby=None, features=None):
    """scran ``scoreMarkers`` (1.34, defaults) on a log-normalized source.

    For every ordered pair of groups, Cohen's d (``(m1 - m2)/sqrt((v1 + v2)/2)``
    with sample variances, 0 when the means are equal), the AUC (Mann-Whitney U
    over ``n1*n2``, ties 0.5) and ``log_fc_detected`` (scran ``logFC.detected``; log2 ratio of detected
    proportions with scran's size-scaled pseudo-counts) are computed once per
    unordered pair and reversed (``-x`` or ``1 - x``) for the opposite
    direction, as scran does with ``lfc = 0``. Each group's table summarises its
    comparisons against all other groups (``mean/min/median/max`` ignoring NaN)
    and ``rank_*`` is the minimum over comparisons of the decreasing min-ties
    rank (``computeMinRank``). ``self/other_average`` and ``self/other_detected``
    are the group mean and detected proportion and the unweighted mean over the
    other groups. Groups follow categorical order (observed levels) or sorted
    labels; ``features`` restricts genes (``subset.row``; ranks are within it).

    No ``block``, ``pairings``, ``lfc`` or ``full.stats`` options are provided.
    Effects are cell-level and descriptive, not replicate-aware inference.

    Returns ``{group: DataFrame}`` (``gene_id`` index; scran column order with
    scran ``self.average``/``logFC.cohen``/``AUC``/``logFC.detected`` written as ``self_average``/``log_fc_cohen``/``auc``/``log_fc_detected``: ``mean_log_fc_cohen``, ``rank_auc``...).

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` (in memory).
    source : default None
        ``'X'``, ``'layer:<key>'`` or ``'raw'`` with natural-log1p values on the main feature axis.
        ``None`` picks the one source registered as natural-log1p normalized in
        ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
        ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize); among
        several the object default (``set_default_source``) chooses, otherwise it raises, as it
        does when there is none.
    groupby : default None
        ``obs`` column with the groups (categorical order or sorted labels). ``None`` uses the
        active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
        ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
    features : default None
        Restrict to these source feature IDs (scran ``subset.row``; ranks are computed within it).

    Returns
    -------
    ``dict`` ``{group: DataFrame}`` indexed by ``gene_id``, with scran columns in scran order;
    scran ``self.average``/``logFC.cohen``/``AUC``/``logFC.detected`` are written
    ``self_average``/``log_fc_cohen``/``auc``/``log_fc_detected`` (e.g. ``mean_log_fc_cohen``,
    ``rank_auc``). When the object records a species (``uns['sctidy']['species']``), each table
    carries it in ``attrs['species']``, which ``run_overrepresentation_analysis`` reads.

    Examples
    --------
    >>> from sctidy.annotation.markers import score_markers
    >>> marker_scores = score_markers(adata, source='layer:lognorm', groupby='celltype')
    """
    groupby = resolve_groupby(data, groupby, caller='score_markers')
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.annotation._scran_markers import group_stats_and_auc
    a = data.adata if isinstance(data, sctidy_object) else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _memory_only(a)
    _validate(a)
    source = _marker_source(a, source)
    if not isinstance(groupby, str) or groupby not in a.obs:
        raise ValueError('groupby must name an existing obs column')
    labels = a.obs[groupby]
    if labels.isna().any():
        raise ValueError('groupby contains missing labels')
    if isinstance(labels.dtype, pd.CategoricalDtype):
        present = set(labels.astype(object))
        levels = [c for c in labels.cat.categories if c in present]
    else:
        labels = labels.astype(str)
        levels = sorted(pd.unique(labels))
    if len(levels) < 2:
        raise ValueError('score_markers requires at least two groups')
    _same_axis(a, source)
    matrix = _log_matrix(a, source)
    matrix.eliminate_zeros()
    var_names = pd.Index(a.var_names)
    if features is None:
        feat_pos = np.arange(a.n_vars)
    else:
        feat_pos = var_names.get_indexer(_ids(features, 'features'))
        if (feat_pos < 0).any():
            raise ValueError('features must be source feature IDs')
    csc = matrix.tocsc()[:, feat_pos]
    csc.sort_indices()
    lookup = {level: i for i, level in enumerate(levels)}
    codes = np.array([lookup[v] for v in labels.astype(object)], dtype=np.int64)
    k = len(levels)
    ncells = np.bincount(codes, minlength=k).astype(np.int64)
    # collapse.symmetric: one comparison per unordered pair, left = larger index
    pairs = [(i, j) for i in range(k) for j in range(i)]
    left = np.array([p[0] for p in pairs], dtype=np.int64)
    right = np.array([p[1] for p in pairs], dtype=np.int64)
    means, variances, detected, u_stat = group_stats_and_auc(
        csc.indptr.astype(np.int64), csc.indices.astype(np.int64), csc.data.astype(np.float64),
        codes, ncells, left, right)
    nl, nr = ncells[left].astype(float), ncells[right].astype(float)
    delta = means[:, left] - means[:, right]
    with np.errstate(divide='ignore', invalid='ignore'):
        cohen = delta / np.sqrt((variances[:, left] + variances[:, right]) / 2)
    cohen[delta == 0] = 0.0
    auc = u_stat / (nl * nr)
    min_n = np.minimum(nl, nr)
    lp, rp = nl / min_n, nr / min_n
    with np.errstate(divide='ignore'):
        lfc_det = np.log2(((detected[:, left] + lp) / (nl + lp * 2))
                          / ((detected[:, right] + rp) / (nr + rp * 2)))
    effects = dict(zip(_SCORE_EFFECTS, (cohen, auc, lfc_det)))
    index = {p: q for q, p in enumerate(pairs)}
    offset = 0.01
    with np.errstate(divide='ignore'):
        logit = (detected / ncells + offset) / (1 + 2 * offset)
        back = np.exp(np.log(logit / (1 - logit)))
    prop = np.clip(back / (back + 1) * (1 + 2 * offset) - offset, 0, 1)
    genes = var_names[feat_pos]
    out = {}
    for g, level in enumerate(levels):
        others = [h for h in range(k) if h != g]
        columns = {'self_average': means[:, g], 'other_average': means[:, others].mean(axis=1),
                   'self_detected': prop[:, g], 'other_detected': prop[:, others].mean(axis=1)}
        for name, values in effects.items():
            mat = np.empty((len(genes), len(others)))
            for c, h in enumerate(others):
                if g > h:
                    mat[:, c] = values[:, index[(g, h)]]
                else:
                    col = values[:, index[(h, g)]]
                    mat[:, c] = 1 - col if name == 'AUC' else -col
            mean, low, median, high = _row_summary(mat)
            name = _SCORE_EFFECT_PUBLIC[name]
            columns.update({f'mean_{name}': mean, f'min_{name}': low, f'median_{name}': median,
                            f'max_{name}': high, f'rank_{name}': _min_rank(mat)})
        table = pd.DataFrame(columns, index=genes.copy().rename('gene_id'))
        table.attrs.update(source=source, groupby=groupby, group=level, method='scran scoreMarkers',
                           note='cell-level descriptive effect sizes; not replicate-aware inference')
        out[level] = tag_table_species(table, a)
    return out


@sctidy_io
@single_threaded
def summarize_marker_consistency(data, *, source=None, groupby=None, sample_column=None,
                                 markers, min_cells=3, leave_one_out=False):
    """Describe within-sample detection direction, never a replicate DE test.

    ``markers`` is a marker table with ``cluster`` and ``gene_id`` columns, such as
    ``find_all_markers`` output of either method (other columns are ignored).
    Return detail and summary tables keyed by ``cluster``
    and ``gene_id``. Insufficient target/background support yields NA; neutral
    eligible direction is zero. Missing sample/group rejected. The source is
    explicitly declared natural-log1p normalized, as for markers.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` (in memory).
    source : default None
        ``'X'``, ``'layer:<key>'`` or ``'raw'`` with natural-log1p values on the main feature axis;
        detection is a non-zero value. ``None`` picks the one source registered as natural-log1p
        normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
        ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize); among
        several the object default (``set_default_source``) chooses, otherwise it raises, as it
        does when there is none.
    groupby : default None
        ``obs`` column with the cluster labels used in ``markers``. ``None`` uses the active
        identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters``
        or ``run_samples_clustering``) and raises when none is recorded.
    sample_column : default None
        ``obs`` column with sample IDs. ``None`` uses the default sample column
        (``uns['sctidy']['defaults']['sample']``, set by ``set_default_sample`` or on reading),
        else the only one of ``sample_id``, ``sample``, ``orig.ident``, ``orig_ident`` in ``obs``;
        it raises when there is none or several.
    markers : required
        DataFrame with ``cluster`` and ``gene_id`` columns (e.g. ``find_all_markers`` output);
        other columns are ignored.
    min_cells : default 3
        Minimum target and background cells within a sample for it to be eligible; otherwise the
        difference is NA.
    leave_one_out : default False
        Omit each value of ``sample_column`` in turn. Average target minus background detection
        fractions equally across eligible units for each fixed marker pair. Use donor IDs for donor
        sensitivity.

    Returns
    -------
    ``dict`` with ``'detail'`` (per cluster, gene and sample: ``n_target``, ``n_background``,
    ``eligible``, ``pct_difference``) and ``'summary'`` (per cluster and gene:
    ``eligible_samples``, ``positive_samples``, ``negative_samples``, ``neutral_samples``,
    ``direction_consistency``, ``sample_coverage``). With ``leave_one_out=True``, ``leave_one_out``
    holds the full and reduced means, change, eligible counts, status and a nullable sign reversal
    flag per pair and omitted unit. When the object records a species, ``detail`` and ``summary``
    carry it in ``attrs['species']``.

    Examples
    --------
    >>> from sctidy.annotation.markers import summarize_marker_consistency
    >>> consistency = summarize_marker_consistency(adata, source='layer:lognorm', groupby='seurat_louvain_res_0_5', sample_column='sample', markers=markers)
    """
    from sctidy.core._idents import resolve_sample_column
    sample_column = resolve_sample_column(data, sample_column, caller='summarize_marker_consistency')
    groupby = resolve_groupby(data, groupby, caller='summarize_marker_consistency')
    leave_one_out = _bool_flag(leave_one_out, 'leave_one_out')
    from sctidy.core.tidy_object import sctidy_object
    a = data.adata if isinstance(data, sctidy_object) else data
    _memory_only(a)
    _validate(a)
    source = _marker_source(a, source)
    for column in (groupby, sample_column):
        if column not in a.obs:
            raise ValueError(f'unknown obs column {column!r}')
        _strings(a.obs[column], column)
    min_cells = _positive_int(min_cells, 'min_cells')
    if not isinstance(markers, pd.DataFrame) or not {'cluster', 'gene_id'} <= set(markers):
        if isinstance(markers, pd.DataFrame):
            check_renamed([c for c in ('gene',) if c in markers], where='marker table')
        raise ValueError('markers requires cluster and gene_id columns')
    pairs = markers[['cluster', 'gene_id']].astype(object).drop_duplicates()
    if pairs.empty or pairs.isna().any().any():
        raise ValueError('markers must contain nonmissing cluster-gene pairs')
    if not pairs.cluster.isin(a.obs[groupby]).all() or not pairs.gene_id.isin(a.var_names).all():
        raise ValueError('unknown marker cluster or gene ID')
    _same_axis(a, source)
    matrix = _log_matrix(a, source)
    matrix.eliminate_zeros()
    # Index only requested features. A nonzero entry is one detected cell
    # after _log_matrix has combined duplicate coordinates.
    features = pd.Index(pd.unique(pairs.gene_id))
    detected = matrix[:, a.var_names.get_indexer(features)].tocsc()
    del matrix
    codes, samples = pd.factorize(a.obs[sample_column], sort=False)
    groups = pd.Index(pd.unique(pairs.cluster))
    group_codes = groups.get_indexer(a.obs[groupby])
    totals = np.bincount(codes)
    # Bin zero on the group axis holds cells outside the requested clusters.
    targets = np.bincount((group_codes + 1) * len(samples) + codes,
                          minlength=(len(groups) + 1) * len(samples)).reshape(-1, len(samples))[1:]
    rows = []
    summaries = []
    for group, feature in pairs.itertuples(index=False, name=None):
        g = groups.get_loc(group)
        ni = targets[g]
        no = totals - ni
        eligible = (ni >= min_cells) & (no >= min_cells)
        j = features.get_loc(feature)
        cells = detected.indices[detected.indptr[j]:detected.indptr[j + 1]]
        inside = group_codes[cells] == g
        hits = codes[cells]
        nt = np.bincount(hits[inside], minlength=len(samples))
        nb = np.bincount(hits[~inside], minlength=len(samples))
        diff = np.full(len(samples), np.nan)
        diff[eligible] = nt[eligible] / ni[eligible] - nb[eligible] / no[eligible]
        rows.extend((group, feature, sample, ni[i], no[i], eligible[i], diff[i])
                    for i, sample in enumerate(samples))
        valid = diff[eligible]
        n = len(valid)
        positive = int(np.count_nonzero(valid > 0))
        negative = int(np.count_nonzero(valid < 0))
        summaries.append(dict(cluster=group, gene_id=feature, eligible_samples=n,
                              positive_samples=positive, negative_samples=negative,
                              neutral_samples=n - positive - negative,
                              direction_consistency=positive / n if n else np.nan,
                              sample_coverage=n / len(samples)))
    detail = pd.DataFrame(rows, columns=['cluster', 'gene_id', 'sample_id', 'n_target',
                                         'n_background', 'eligible', 'pct_difference'])
    summary = pd.DataFrame(summaries)
    for table in (detail, summary):
        table.attrs.update(source=source, min_cells=min_cells,
                           note='Descriptive within-sample detection direction; not biological DE')
        tag_table_species(table, a)
    result = {'detail': detail, 'summary': summary}
    if leave_one_out:
        # Each eligible sample contributes one detection difference. The
        # marker pairs are fixed, so subtraction exactly removes one term.
        values = detail.pct_difference
        by_marker = values.groupby([detail.cluster, detail.gene_id], sort=False)
        n = by_marker.transform('count')
        remaining = n - detail.eligible.astype(int)
        comparison = detail[['cluster', 'gene_id', 'sample_id']].rename(
            columns={'sample_id': 'omitted_unit'})
        comparison['n_units_remaining'] = len(samples) - 1
        comparison['n_eligible_remaining'] = remaining
        comparison['full_effect'] = by_marker.transform('mean')
        comparison['full_status'] = np.where(n > 0, 'ok', 'no_eligible_units')
        comparison['effect_without_unit'] = (
            (by_marker.transform('sum') - values.fillna(0)) / remaining.where(remaining > 0))
        comparison['status'] = np.where(remaining > 0, 'ok', 'no_eligible_units')
        _effect_changes(comparison, sample_column, 'mean_pct_difference')
        result['leave_one_out'] = _audit(
            comparison, 'summarize_marker_consistency', source=source,
            parameters=dict(groupby=groupby, min_cells=min_cells),
            support=dict(n_cells=a.n_obs, n_marker_pairs=len(pairs),
                         ineligible_unit_pairs=int((~detail.eligible).sum())),
            limitation='Fixed markers and clusters. Equal weights across eligible units only.')
    return result


def _keep_gene_names(genes, exclude_ensembl, exclude_qc_genes, qc_regex):
    """R ``keep_gene_names`` of find_all_cluster_markers.R (shared by both marker tables)."""
    genes = pd.Series(genes, dtype=object).astype(str)
    keep = np.ones(len(genes), dtype=bool)
    if exclude_ensembl:
        keep &= ~genes.str.contains(_ENSEMBL.pattern, regex=True).to_numpy()
    if exclude_qc_genes:
        keep &= ~genes.map(lambda g: qc_regex.search(g) is not None).to_numpy(dtype=bool)
    return keep


def _long_score_markers(scores, keep_names, top_n):
    """R ``score_markers`` / ``top_score_markers``: one long table, filtered and ranked."""
    parts = []
    for group, table in scores.items():
        part = table.reset_index()
        part['cluster'] = group
        parts.append(part)
    long = pd.concat(parts, ignore_index=True)
    long = long.loc[keep_names(long['gene_id'])].reset_index(drop=True)
    if long.empty:
        raise ValueError('score_markers returned no usable results after gene-name filtering')
    long['method'] = 'scran_scoreMarkers'
    # arrange(cluster, desc(mean.logFC.cohen)): character clusters in C order, NA last, stable.
    codes = _rank_c(long['cluster'])
    cohen = long['mean_log_fc_cohen'].to_numpy(dtype=float)
    order = np.lexsort((np.where(np.isnan(cohen), np.inf, -cohen), codes))
    long = long.iloc[order].reset_index(drop=True)
    top = long.groupby('cluster', sort=False).head(top_n).reset_index(drop=True)
    return long, top


@sctidy_io
@single_threaded
def find_all_cluster_markers(data, *, source=None, groupby=None, logfc_threshold=0.1, min_pct=0.1,
                             max_cells_per_ident=2000, random_seed=42,
                             adjusted_p_value_cutoff=0.05, final_min_log2_fc=0.25,
                             final_min_pct_in_group=0.1, final_min_pct_difference=0.1,
                             exclude_qc_genes=True, exclude_ensembl=True,
                             qc_gene_pattern=r'^(?:MT-|RPL|RPS|HSP(?!G))|^MALAT1$',
                             top_n=50, plot_top_n=10,
                             compute_score_markers=False, score_source=None, top_score_n=None,
                             compute_sample_consistency=False, sample_column=None,
                             min_cells_per_sample_group=3, min_positive_sample_fraction=None,
                             scaled_source=None, facet_column=None):
    """All of find_all_cluster_markers.R in one call: markers, rankings, consistency, plot data.

    Runs ``find_all_markers(route='seurat', only_pos=True)`` (Seurat 6.0.1
    ``FindAllMarkers`` port; ``logfc_threshold``, ``min_pct``,
    ``max_cells_per_ident`` and ``random_seed`` are the R script's
    ``marker_test_*``, ``max_cells_per_group`` and ``random_seed``), then the
    script's gene-name exclusion, strict final thresholds and
    ``marker_score = avg_log2_fc * (pct_1 - pct_2) * pct_1`` (``filter_all_markers``).
    ``top_n`` / ``plot_top_n`` are R ``top_markers_per_group`` /
    ``plot_top_markers_per_group`` (``slice_max(marker_score, with_ties = FALSE)``).
    As in R, at least two groups with three or more cells each are required.

    ``compute_score_markers=True`` adds scran ``scoreMarkers`` (``score_markers``
    on ``score_source``, default ``source``) as one long table with the same
    gene-name exclusion, ordered by cluster (C-locale) and decreasing
    ``mean_log_fc_cohen``; ``top_score_n`` (default ``top_n``) rows per cluster
    form ``top_score_markers``. ``compute_sample_consistency=True`` adds
    ``summarize_marker_consistency`` for every (cluster, gene) of
    ``all_markers`` over ``sample_column``; with ``min_positive_sample_fraction``
    the markers with eligible samples and ``direction_consistency`` at or above
    it form ``robust_markers``. Both are cell-level descriptions, not
    replicate-aware tests.

    ``dot_plot`` is ``prepare_dotplot`` data for the plot genes (the
    de-duplicated union of ``plot_markers`` in cluster order) with Seurat
    ``DotPlot`` settings (``col.min = 0``, no reordering); draw it with
    ``.plot_dotplot()``. ``heatmap`` is the ``DoHeatmap`` input: the plot genes x
    cells matrix in drawn order (cells sorted by group, then ``facet_column``),
    clipped to [-2.5, 2.5], with ``cell_group`` (and ``plot_facet``). Its values
    come from ``scaled_source`` when that holds every plot gene; otherwise the
    plot genes of ``source`` are scaled as Seurat ``ScaleData`` does (centre,
    sd with n - 1, clip at 10), as the R script does when ``scale.data`` lacks
    them. Rendered figures are not returned. R's legacy aliases
    (``topNum_markers``, ``top_markers4plot``, ``dot_``, ``hm_``) and plot size
    arguments are omitted. The input is never modified.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` (in memory).
    source : default None
        ``'X'``, ``'layer:<key>'`` or ``'raw'`` with natural-log1p normalized values on the main
        feature axis (Seurat ``data`` layer). ``None`` picks the one source registered as
        natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
        ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces
        LogNormalize); among several the object default (``set_default_source``) chooses, otherwise
        it raises, as it does when there is none. A source registered as raw counts (``X`` and
        ``layers['counts']`` as loaded) raises.
    groupby : default None
        ``obs`` column with the groups (R ``group_column``). ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    logfc_threshold : default 0.1
        ``FindAllMarkers`` pre-test log2 fold-change filter (R ``marker_test_logfc_threshold``).
    min_pct : default 0.1
        ``FindAllMarkers`` pre-test detection filter (R ``marker_test_min_pct``).
    max_cells_per_ident : default 2000
        Cells sampled per group before the test (R ``max_cells_per_group``); ``None`` uses all.
    random_seed : default 42
        Seed of the downsampling (R ``set.seed`` stream).
    adjusted_p_value_cutoff : default 0.05
        Keep markers with ``adjusted_p_value`` strictly below this (R ``max_adjusted_p_value``).
    final_min_log2_fc : default 0.25
        Keep markers with ``avg_log2_fc`` strictly above this.
    final_min_pct_in_group : default 0.1
        Keep markers with ``pct_1`` strictly above this.
    final_min_pct_difference : default 0.1
        Keep markers with ``pct_1 - pct_2`` strictly above this.
    exclude_qc_genes : default True
        Drop genes matching ``qc_gene_pattern`` from both marker tables.
    exclude_ensembl : default True
        Drop bare Ensembl gene IDs (``ENSG...``, ``ENSMUSG...``) from both marker tables.
    qc_gene_pattern : default r'^(?:MT-|RPL|RPS|HSP(?!G))|^MALAT1$'
        Regular expression of QC genes, R's default (human; for mouse use
        ``^(?:mt-|Rpl|Rps|Hsp(?!g))|^Malat1$``).
    top_n : default 50
        Markers kept per group in ``top_markers`` (R ``top_markers_per_group``).
    plot_top_n : default 10
        Markers per group selected for the plot genes (R ``plot_top_markers_per_group``).
    compute_score_markers : default False
        Add scran ``scoreMarkers`` rankings.
    score_source : default None
        Source for ``scoreMarkers``; ``None`` uses ``source``.
    top_score_n : default None
        Rows per group in ``top_score_markers``; ``None`` uses ``top_n``.
    compute_sample_consistency : default False
        Add within-sample detection-direction consistency; needs ``sample_column``.
    sample_column : default None
        ``obs`` column with sample or donor IDs (consistency only).
    min_cells_per_sample_group : default 3
        Minimum target and background cells within a sample for it to count.
    min_positive_sample_fraction : default None
        Minimum ``direction_consistency`` for ``robust_markers``; ``None`` leaves it ``None``.
    scaled_source : default None
        Optional scaled source (Seurat ``scale.data``, e.g. ``'layer:scaled'``) used for the
        heatmap when it holds every plot gene.
    facet_column : default None
        Optional categorical ``obs`` column; plot data are summarised within its strata (marker
        testing stays pooled).

    Returns
    -------
    ``dict`` with R's eleven elements: ``all_markers`` (filtered markers with ``marker_score``, per
    cluster by decreasing score), ``top_markers``, ``plot_markers``, ``dot_plot``
    (``prepare_dotplot`` data with ``.plot_dotplot()``), ``heatmap`` (dict ``matrix`` genes x
    cells, ``cell_group``, optional ``plot_facet``), ``score_markers`` and ``top_score_markers``
    (``None`` unless computed), ``score_markers_status`` (``'not_run'``/``'completed'``),
    ``sample_consistency`` (per cluster and gene ``eligible_samples``, ``positive_samples``,
    ``negative_samples``, ``neutral_samples``, ``direction_consistency``, ``sample_coverage``),
    ``sample_consistency_status`` (``'not_run'``, ``'single_sample_not_applicable'``,
    ``'completed'`` or ``'no_eligible_sample_group_pairs'``) and ``robust_markers``. When the
    object records a species, every table carries it in ``attrs['species']``, which
    ``run_overrepresentation_analysis`` reads.

    Examples
    --------
    >>> from sctidy.annotation.markers import find_all_cluster_markers
    >>> result = find_all_cluster_markers(adata, source='layer:lognorm', groupby='seurat_louvain_res_0_5', top_n=20)
    """
    groupby = resolve_groupby(data, groupby, caller='find_all_cluster_markers')
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.annotation._marker_heatmap import _heatmap_data
    from sctidy.plotting.dotplot import prepare_dotplot
    from sctidy.core.plot_data import _make_plot_data
    a = data.adata if isinstance(data, sctidy_object) else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    source = _marker_source(a, source)
    for name, value in (('compute_score_markers', compute_score_markers),
                        ('compute_sample_consistency', compute_sample_consistency),
                        ('exclude_qc_genes', exclude_qc_genes), ('exclude_ensembl', exclude_ensembl)):
        if type(value) is not bool:
            raise TypeError(f'{name} must be Python bool')
    top_n = _positive_int(top_n, 'top_n')
    plot_top_n = _positive_int(plot_top_n, 'plot_top_n')
    top_score_n = top_n if top_score_n is None else _positive_int(top_score_n, 'top_score_n')
    min_cells_per_sample_group = _positive_int(min_cells_per_sample_group, 'min_cells_per_sample_group')
    if min_positive_sample_fraction is not None and (
            isinstance(min_positive_sample_fraction, (bool, np.bool_))
            or not isinstance(min_positive_sample_fraction, numbers.Real)
            or not 0 <= min_positive_sample_fraction <= 1):
        raise ValueError('min_positive_sample_fraction must be None or a number in [0, 1]')
    try:
        qc_regex = re.compile(qc_gene_pattern)
    except (re.error, TypeError) as exc:
        raise ValueError('qc_gene_pattern must be a valid regular expression') from exc
    if not isinstance(groupby, str) or groupby not in a.obs:
        raise ValueError('groupby must name an existing obs column')
    _strings(a.obs[groupby], groupby)
    counts = a.obs[groupby].astype(str).value_counts()
    if len(counts) < 2:
        raise ValueError('at least two groups are required for FindAllMarkers')
    small = sorted(counts.index[counts < 3])
    if small:
        raise ValueError('each group must contain at least 3 cells; too-small group(s): ' + ', '.join(small))
    if compute_sample_consistency:
        if not isinstance(sample_column, str) or sample_column not in a.obs:
            raise ValueError('compute_sample_consistency=True needs sample_column naming an obs column')
        _strings(a.obs[sample_column], sample_column)
    if facet_column is not None:
        if not isinstance(facet_column, str) or facet_column not in a.obs:
            raise ValueError('facet_column must name one existing obs column')
        _strings(a.obs[facet_column].astype(object).astype(str)
                 if not isinstance(a.obs[facet_column].dtype, pd.CategoricalDtype)
                 else a.obs[facet_column], facet_column)

    def keep_names(genes):
        return _keep_gene_names(genes, exclude_ensembl, exclude_qc_genes, qc_regex)

    markers = find_all_markers(a, source=source, groupby=groupby, route='seurat',
                               logfc_threshold=logfc_threshold, min_pct=min_pct, only_pos=True,
                               max_cells_per_ident=max_cells_per_ident, random_seed=random_seed)
    if markers.empty:
        raise ValueError('FindAllMarkers returned no markers')
    markers = markers.loc[keep_names(markers['gene_id'])]
    if markers.empty:
        raise ValueError('no markers remain after gene-name filtering')
    all_markers = filter_all_markers(
        markers, adjusted_p_value_cutoff=adjusted_p_value_cutoff, final_min_log2_fc=final_min_log2_fc,
        final_min_pct_in_group=final_min_pct_in_group, final_min_pct_difference=final_min_pct_difference,
        exclude_ensembl=False, exclude_qc_genes=False)
    by_cluster = all_markers.groupby('cluster', observed=True, sort=False)
    top_markers = by_cluster.head(top_n).reset_index(drop=True)
    plot_markers = by_cluster.head(plot_top_n).reset_index(drop=True)

    score_table = top_scores = None
    score_status = 'not_run'
    if compute_score_markers:
        scores = score_markers(a, source=source if score_source is None else score_source,
                               groupby=groupby)
        score_table, top_scores = _long_score_markers(scores, keep_names, top_score_n)
        score_status = 'completed'

    consistency = robust = None
    if not compute_sample_consistency:
        consistency_status = 'not_run'
    elif a.obs[sample_column].astype(str).nunique() < 2:
        consistency_status = 'single_sample_not_applicable'
    else:
        summary = summarize_marker_consistency(
            a, source=source, groupby=groupby, sample_column=sample_column,
            markers=all_markers[['cluster', 'gene_id']].astype({'cluster': object}),
            min_cells=min_cells_per_sample_group)['summary']
        summary['cluster'] = summary['cluster'].astype(str)
        # arrange(cluster, gene) on character columns: C-locale order.
        order = np.lexsort((_rank_c(summary['gene_id']), _rank_c(summary['cluster'])))
        consistency = summary.iloc[order].reset_index(drop=True)
        consistency.attrs = summary.attrs
        consistency_status = ('completed' if (consistency['eligible_samples'] > 0).any()
                              else 'no_eligible_sample_group_pairs')
        if min_positive_sample_fraction is not None:
            joined = all_markers.assign(_key=all_markers['cluster'].astype(str)).merge(
                consistency.rename(columns={'cluster': '_key'}), on=['_key', 'gene_id'], how='inner')
            robust = joined.drop(columns='_key').loc[
                (joined['eligible_samples'] > 0)
                & (joined['direction_consistency'] >= min_positive_sample_fraction)].reset_index(drop=True)

    features = [g for g in pd.unique(plot_markers['gene_id'].astype(str)) if g in a.var_names]
    if not features:
        raise ValueError('no marker genes remain after feature matching')
    dot_plot = _make_plot_data(
        prepare_dotplot(a, source=source, cell_type_column=groupby, features=features,
                        scale_min=0, sort_by_percent=False, facet_column=facet_column),
        'prepare_dotplot')
    heatmap = _heatmap_data(a, source=source, scaled_source=scaled_source, features=features,
                            groupby=groupby, facet_column=facet_column)
    # Tables are tagged last: groupby/merge/lexsort steps above may drop attrs.
    for table in (all_markers, top_markers, plot_markers, score_table, top_scores, consistency, robust):
        if table is not None:
            tag_table_species(table, a)
    return dict(all_markers=all_markers, top_markers=top_markers, plot_markers=plot_markers,
                dot_plot=dot_plot, heatmap=heatmap, score_markers=score_table,
                top_score_markers=top_scores, score_markers_status=score_status,
                sample_consistency=consistency, sample_consistency_status=consistency_status,
                robust_markers=robust)


def _rank_c(values):
    """Dense C-locale (code point) rank of string values, for lexsort keys."""
    text = [str(v) for v in values]
    levels = {v: i for i, v in enumerate(sorted(set(text)))}
    return np.array([levels[v] for v in text])
