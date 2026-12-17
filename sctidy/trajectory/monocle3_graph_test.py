"""Native graph autocorrelation, adapted from pinned Bio-Babel graph_test.py.

See licenses/monocle3. Randomisation moments follow official Monocle3/spdep;
invalid tests stay NA, without a normality fallback. Not PT regression.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm
from sctidy.trajectory.monocle3_preprocessing import _prepare, _embedding, _source_matrix
from sctidy.trajectory.monocle3_clustering import _neighbors
from sctidy.trajectory.monocle2_preprocessing import _integer
from sctidy._r.stats import p_adjust_bh
from sctidy.core._api_utils import resolve_reduction
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

__all__ = ['run_monocle3_graph_test', 'compute_monocle3_graph_weights', 'compute_monocle3_spatial_statistic']


@single_threaded
def compute_monocle3_graph_weights(data, *, reduction, neighbor_graph='knn', k=25):
    """Directed exact kNN; principal graph retains same/adjacent-node links.

    Feasibility is checked on observed edges only, avoiding a cell-square mask.
    All cells, including isolates, remain in barcode order.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    reduction : required
        Reduction name of the embedding used for neighbors (e.g. ``'monocle3_umap'``).
    neighbor_graph : default 'knn'
        ``'knn'``, or ``'principal_graph'`` to keep only kNN edges whose closest principal nodes
        are identical or adjacent (requires ``uns['monocle3_graph']`` for the same cells).
    k : default 25
        Number of neighbors; integer >= 1 and smaller than the number of cells.

    Returns
    -------
    SciPy CSR sparse matrix (cells x cells) of row-standardized weights.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_graph_test import compute_monocle3_graph_weights
    >>> graph_weights = compute_monocle3_graph_weights(adata, reduction='monocle3_umap', k=25)
    """
    a = _prepare(data, False)
    embedding_key = resolve_reduction(a, reduction)
    x = _embedding(a, embedding_key)
    k = _integer(k, 'k', 1)
    if k >= len(x):
        raise ValueError('k must be smaller than cells')
    nn = _neighbors(x, k, 'euclidean')
    rows = np.repeat(np.arange(len(x)), k); cols = nn.ravel()
    if neighbor_graph == 'principal_graph':
        from sctidy.trajectory.monocle3_trajectory import _graph_dict
        g = _graph_dict(a.uns['monocle3_graph'])
        if not g['embedding'].index.equals(a.obs_names):
            raise ValueError('principal graph barcodes/order disagree')
        closest = g['closest_node'].loc[a.obs_names].to_numpy()
        allowed = set(map(tuple, g['edges'][['source', 'target']].to_numpy()))
        allowed |= {(v, u) for u, v in list(allowed)}
        keep = np.fromiter((closest[i] == closest[j] or (closest[i], closest[j]) in allowed
                            for i, j in zip(rows, cols)), bool, len(rows))
        rows, cols = rows[keep], cols[keep]
    elif neighbor_graph != 'knn':
        raise ValueError('neighbor_graph must be knn or principal_graph')
    w = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(x), len(x)))
    degree = np.asarray(w.sum(axis=1)).ravel()
    return (sparse.diags(np.divide(1., degree, out=np.zeros_like(degree), where=degree > 0)) @ w).tocsr()


@sctidy_io
@single_threaded
def compute_monocle3_spatial_statistic(values, weights, *, method='Moran_I', alternative='greater'):
    """Official randomisation moments with adjust.n=True and zero.policy=True.

    Mean/centering uses all observations; moment n excludes zero outgoing rows,
    as spdep constants do. Geary's moments retain total N where the R helper
    explicitly uses length(x). Constant/small/invalid variance tests fail NA.

    Parameters
    ----------
    values : required
        1-D numeric vector, one value per cell.
    weights : required
        Square nonnegative finite weight matrix (dense or sparse) with zero diagonal matching
        ``values``.
    method : default 'Moran_I'
        ``'Moran_I'`` or ``'Geary_C'``.
    alternative : default 'greater'
        ``'greater'``, ``'less'`` or ``'two-sided'``. For Geary's C the statistic sign is reversed
        so ``'greater'`` tests positive autocorrelation.

    Returns
    -------
    dict with ``status``, ``reason``, ``estimate``, ``statistic``, ``p_value``, and on evaluable
    input also ``n_effective``, ``n_total``, ``S0``, ``variance``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_graph_test import compute_monocle3_spatial_statistic
    >>> morans_i = compute_monocle3_spatial_statistic(gene_values, graph_weights, method='Moran_I')
    """
    if method not in ('Moran_I', 'Geary_C') or alternative not in ('greater', 'less', 'two-sided'):
        raise ValueError('invalid method or alternative')
    y = np.asarray(values, dtype=float)
    w = sparse.csr_matrix(weights, dtype=float)
    if y.ndim != 1 or w.shape != (len(y), len(y)):
        raise ValueError('weights and expression dimensions disagree')
    if not np.isfinite(w.data).all() or np.any(w.data < 0) or np.any(w.diagonal() != 0):
        raise ValueError('weights must be finite nonnegative with zero diagonal')
    out = dict(status='FAIL', reason=None, estimate=np.nan, statistic=np.nan, p_value=np.nan)
    def fail(reason):
        return dict(out, reason=reason)
    if not np.isfinite(y).all():
        return fail('nonfinite_expression')
    N = len(y); rs = np.asarray(w.sum(axis=1)).ravel(); cs = np.asarray(w.sum(axis=0)).ravel()
    n = int(np.count_nonzero(rs)); s0 = float(w.sum())
    if n < 4 or s0 <= 0:
        return fail('insufficient_nonisolated_cells')
    z = y-y.mean(); ss = float(z@z)
    if ss == 0:
        return fail('constant_expression')
    s1 = .5*float((w+w.T).power(2).sum()); s2 = float(np.sum((rs+cs)**2))
    kurt = (N if method == 'Moran_I' else n)*float(np.sum(z**4))/ss**2
    s02 = s0*s0; nn = n*n
    if method == 'Moran_I':
        estimate = n/s0*float(z@(w@z))/ss
        expectation = -1/(n-1)
        variance = (n*(s1*(nn-3*n+3)-n*s2+3*s02)-kurt*(s1*(nn-n)-2*n*s2+6*s02))/((n-1)*(n-2)*(n-3)*s02)-expectation**2
        direction = 1
    else:
        estimate = (n-1)/(2*s0)*float(np.sum(z*z*(rs+cs))-2*z@(w@z))/ss
        variance = ((n-1)*s1*(nn-3*N+3-kurt*(n-1))-.25*(n-1)*s2*(nn+3*N-6-kurt*(nn-N+2))+s02*(nn-3-kurt*(n-1)**2))/(N*(n-2)*(n-3)*s02)
        expectation = 1.; direction = -1
    out.update(estimate=estimate, n_effective=n, n_total=N, S0=s0, variance=variance)
    if not np.isfinite(variance) or variance <= 0:
        return fail('nonpositive_randomisation_variance')
    stat = direction*(estimate-expectation)/np.sqrt(variance)
    p = 2*norm.sf(abs(stat)) if alternative == 'two-sided' else norm.sf(stat) if alternative == 'greater' else norm.cdf(stat)
    return dict(out, status='OK', statistic=stat, p_value=float(p))


@single_threaded
def run_monocle3_graph_test(data, *, source=None, reduction, neighbor_graph='knn', k=25,
               method='Moran_I', alternative='greater', size_factor_column='monocle3_size_factor',
               expression_transform='log10'):
    """Return gene-indexed DataFrame plus original feature metadata; no mutation.

    log10(count/SF+0.1), or explicit identity for Gaussian/binomial responses.
    NA is gene-local (na.fail), never imputed or silently subsetted.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    source : default None
        Raw counts to test, ``'X'`` or ``'layer:<key>'`` (``raw`` unsupported). ``None`` picks the
        source registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else
        ``X``, else the only counts source (the object default from ``set_default_source`` chooses
        among several); it raises when there is none, and with ``expression_transform='identity'``
        (which tests the values as given).
    reduction : required
        Reduction name for the neighbor graph.
    neighbor_graph : default 'knn'
        ``'knn'`` or ``'principal_graph'`` (see ``compute_monocle3_graph_weights``).
    k : default 25
        Number of neighbors.
    method : default 'Moran_I'
        ``'Moran_I'`` or ``'Geary_C'``.
    alternative : default 'greater'
        ``'greater'``, ``'less'`` or ``'two-sided'``.
    size_factor_column : default 'monocle3_size_factor'
        ``obs`` column of positive finite size factors.
    expression_transform : default 'log10'
        ``'log10'`` (``log10(count/SF + 0.1)``; negative values give NA) or ``'identity'`` (raw
        layer values).

    Returns
    -------
    gene-indexed DataFrame with ``status``, ``reason``, ``morans_I`` or ``geary_C``,
    ``morans_test_statistic`` or ``geary_test_statistic``, ``p_value``, ``fdr``, moment columns,
    plus non-colliding ``var`` metadata; test settings in ``attrs``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_graph_test import run_monocle3_graph_test
    >>> graph_test = run_monocle3_graph_test(adata, source='layer:counts', reduction='monocle3_umap', neighbor_graph='principal_graph')
    """
    a = _prepare(data, False)
    if source is None and expression_transform == 'identity':
        # identity tests the layer values as given (Gaussian/binomial responses): no default scale.
        raise ValueError("expression_transform='identity' tests the source values as given; pass "
                         "source explicitly ('X' or 'layer:<key>')")
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(a, source, COUNTS)
    w = compute_monocle3_graph_weights(a, reduction=reduction, neighbor_graph=neighbor_graph, k=k)
    raw = sparse.csc_matrix(_source_matrix(a, source), dtype=float)
    sf = a.obs[size_factor_column].to_numpy(dtype=float)
    if not np.isfinite(sf).all() or np.any(sf <= 0):
        raise ValueError('size factors must be positive finite')
    if expression_transform not in ('log10', 'identity'):
        raise ValueError('expression_transform must be log10 or identity')
    rows = []
    for j in range(a.n_vars):
        y = raw[:, j].toarray().ravel()
        if expression_transform == 'log10':
            with np.errstate(invalid='ignore', divide='ignore'):
                y = np.log10(y/sf+.1) if np.all(y >= 0) else np.full_like(y, np.nan)
        rows.append(compute_monocle3_spatial_statistic(y, w, method=method, alternative=alternative))
    table = pd.DataFrame(rows, index=a.var_names)
    table['fdr'] = np.nan
    ok = (table.status == 'OK') & np.isfinite(table.p_value)
    if ok.any():
        table.loc[ok, 'fdr'] = p_adjust_bh(table.loc[ok, 'p_value'].to_numpy())
    table = table.rename(columns={'estimate': 'morans_I' if method == 'Moran_I' else 'geary_C',
                                  'statistic': 'morans_test_statistic' if method == 'Moran_I' else 'geary_test_statistic'})
    table.attrs.update(neighbor_graph=neighbor_graph, method=method, k=k,
                       zero_policy=True, adjust_n=True, expression_transform=expression_transform)
    return table.join(a.var[[c for c in a.var if c not in table]])
