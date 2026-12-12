"""Independent mathematical implementation of Monocle2 NB preprocessing.

References (Artistic-2.0): monocle-release R/utils.R, expr_models.R,
methods-CellDataSet.R and order_cells.R. No R runtime or differential test.
"""
from __future__ import annotations

from collections.abc import Mapping
from functools import partial

import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

__all__ = ['prepare_monocle2', 'select_monocle2_hvgs', 'calculate_monocle2_n_centers',
           'monocle2_dispersion_function']


def _ids(values, name):
    if values is None or isinstance(values, (str, bytes)):
        raise ValueError(f'{name} requires explicit unique string IDs')
    idx = pd.Index(values)
    if not idx.is_unique or idx.hasnans or any(not isinstance(x, str) or not x.strip() for x in idx):
        raise ValueError(f'{name} requires unique non-blank string IDs')
    return idx


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _number(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value) or not np.isrealobj(value):
        raise ValueError(f'{name} must be a finite real number >= {minimum}')
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a finite real number >= {minimum}') from None
    if not np.isfinite(v) or v < minimum:
        raise ValueError(f'{name} must be a finite real number >= {minimum}')
    return v


def _flag(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be boolean')
    return bool(value)


def _sum(x, axis):
    return np.asarray(x.sum(axis=axis)).ravel()


def _moments(x):
    mean = _sum(x, 1) / x.shape[1]
    square = x.multiply(x) if sparse.issparse(x) else x*x
    var = np.maximum(0., _sum(square, 1)/x.shape[1] - mean*mean)
    return mean, var


@single_threaded
def calculate_monocle2_n_centers(n_cells):
    """Monocle2 auto_param_selection: all cells below 100, cal_ncenter otherwise.

    Parameters
    ----------
    n_cells : required
        Integer number of cells (>= 2). Below 100 the function returns ``n_cells``; otherwise
        ``round(200*log(n)/(log(n)+log(100)))``.

    Returns
    -------
    int, the number of principal points.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_preprocessing import calculate_monocle2_n_centers
    >>> n_centers = calculate_monocle2_n_centers(5000)
    """
    n = _integer(n_cells, 'n_cells', 2)
    return n if n < 100 else int(np.rint(200*np.log(n)/(np.log(n)+np.log(100))))


def _gamma_identity(mu, y, start):
    """Gamma(identity) Fisher scoring, R glm defaults; no alternative regression."""
    design = np.column_stack([np.ones(len(mu)), 1/mu])
    if len(y) <= 2 or np.linalg.matrix_rank(design) != 2:
        raise ValueError('Gamma(identity) dispersion fit needs >2 positive, distinct-mean genes')
    coef = np.array(start, dtype=float)
    fitted = design @ coef

    def dev(m):
        return float(2*np.sum((y-m)/m - np.log(y/m)))

    old_dev = dev(fitted)
    converged = False
    for iteration in range(25):
        weighted = design / fitted[:, None]
        candidate = np.linalg.lstsq(weighted, y/fitted, rcond=None)[0]
        for _ in range(30):
            pred = design @ candidate
            if np.isfinite(pred).all() and np.all(pred > 0):
                break
            candidate = (candidate+coef)/2
        else:
            raise ValueError('Gamma(identity) positive-mean step failed')
        new_dev = dev(pred)
        coef, fitted = candidate, pred
        if abs(new_dev-old_dev)/(0.1+abs(new_dev)) < 1e-8:
            converged = True
            break
        old_dev = new_dev
    # stats::cooks.distance.glm: Pearson residuals, estimated Pearson dispersion.
    weighted = design/fitted[:, None]
    hat = np.sum(weighted * (weighted @ np.linalg.inv(weighted.T @ weighted)), axis=1)
    pearson = (y-fitted)/fitted
    scale = np.sum(pearson**2)/(len(y)-2)
    cooks = np.zeros(len(y)) if scale == 0 else (pearson**2/2/scale)*hat/(1-hat)**2
    return coef, cooks, converged, iteration+1


def _parametric_fit(mean, dispersion, eligible):
    coef = np.array([1e-6, 1.])
    converged = False
    for outer in range(11):
        ratio = np.full(len(mean), np.nan)
        ratio[eligible] = dispersion[eligible]/(coef[0]+coef[1]/mean[eligible])
        good = eligible & (ratio > 1e-6) & (ratio < 10000)
        candidate, cooks, glm_converged, glm_iterations = _gamma_identity(mean[good], dispersion[good], coef)
        candidate[0] = max(candidate[0], 1e-6)
        if not np.isfinite(candidate).all() or candidate[1] <= 0:
            raise ValueError('Monocle2 parametric dispersion fit has nonpositive slope')
        change = np.sum(np.log(candidate/coef)**2)
        coef = candidate
        if change < 1e-6:
            converged = True
            break
    return coef, good, cooks, {'converged': converged, 'outer_iterations': outer+1,
                               'glm_converged': glm_converged, 'glm_iterations': glm_iterations}


def _fit_dispersions(mean, dispersion, eligible, remove_outliers):
    fitted = np.full(len(mean), np.nan)
    used = np.zeros(len(mean), dtype=bool)
    outliers = np.zeros(len(mean), dtype=bool)
    cooks_all = np.full(len(mean), np.nan)
    try:
        coef, good, cooks, diagnostic = _parametric_fit(mean, dispersion, eligible)
        cooks_all[good] = cooks
        if remove_outliers:
            outliers = eligible & ~good
            outliers[good] = cooks > 4/eligible.sum()
            coef, good, _, diagnostic = _parametric_fit(mean, dispersion, eligible & ~outliers)
        used = good
        fitted[eligible] = coef[0]+coef[1]/mean[eligible]
        diagnostic.update(status='ok', coefficients={'asymptDisp': float(coef[0]), 'extraPois': float(coef[1])})
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        diagnostic = {'status': 'unavailable', 'reason': str(exc), 'coefficients': None}
    diagnostic['remove_outliers'] = remove_outliers
    return fitted, used, outliers, cooks_all, diagnostic


def _dispersion_trend(mean, asympt_disp, extra_pois):
    return asympt_disp + extra_pois / mean


def monocle2_dispersion_function(prepared):
    """Monocle 2 parametric dispersion trend as a callable, for the differential tests.

    The trend is ``asymptDisp + extraPois / mean`` with the coefficients that
    ``prepare_monocle2`` fitted (monocle's ``dispersionFunction``). The returned callable is
    what ``run_monocle2_differential_gene_test``, ``compare_monocle2_groups``,
    ``compare_monocle2_states`` and the BEAM functions take as ``dispersion_function``.

    Parameters
    ----------
    prepared : required
        ``prepare_monocle2`` result, or its ``dispersion_fit`` dict. The fit status must be
        ``'ok'``.

    Returns
    -------
    Callable mapping a gene's raw rounded mean to its dispersion alpha (picklable).

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_preprocessing import monocle2_dispersion_function
    >>> dispersion_function = monocle2_dispersion_function(prepared)
    """
    if not isinstance(prepared, Mapping):
        raise TypeError('prepared must be a prepare_monocle2 result or its dispersion_fit dict')
    fit = prepared.get('dispersion_fit', prepared)
    if not isinstance(fit, Mapping) or fit.get('status') != 'ok' or fit.get('coefficients') is None:
        raise ValueError('dispersion trend unavailable (dispersion_fit status is not ok)')
    coef = fit['coefficients']
    return partial(_dispersion_trend, asympt_disp=float(coef['asymptDisp']),
                   extra_pois=float(coef['extraPois']))


@sctidy_io
@single_threaded
def select_monocle2_hvgs(feature_stats, *, mean_expression_cutoff=0.1,
                         dispersion_threshold_multiplier=1., relax_if_fewer_than=None):
    """Explicit dispersion-based HVG selection, NOT differential expression.

    Optional relaxation halves both thresholds once, as in the user's R wrapper.
    Return selected IDs and effective thresholds; never selects genes in runner.

    Parameters
    ----------
    feature_stats : required
        DataFrame indexed by unique gene IDs with columns ``mean_expression``,
        ``dispersion_empirical`` and ``dispersion_fit`` (for example
        ``prepare_monocle2(...)['feature_stats']``).
    mean_expression_cutoff : default 0.1
        Minimum ``mean_expression`` (finite, >= 0).
    dispersion_threshold_multiplier : default 1.0
        Multiplier applied to ``dispersion_fit``; genes need ``dispersion_empirical >= multiplier *
        dispersion_fit`` (finite, >= 0).
    relax_if_fewer_than : default None
        Optional integer >= 1. If fewer genes than this are selected, both thresholds are halved
        once and selection is repeated.

    Returns
    -------
    dict with ``genes`` (selected IDs), ``mean_expression_cutoff`` and
    ``dispersion_threshold_multiplier`` (effective thresholds), ``relaxed`` (bool) and ``method``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_preprocessing import select_monocle2_hvgs
    >>> hvgs = select_monocle2_hvgs(prepared['feature_stats'], mean_expression_cutoff=0.1)
    """
    mean_cut = _number(mean_expression_cutoff, 'mean_expression_cutoff')
    mult = _number(dispersion_threshold_multiplier, 'dispersion_threshold_multiplier')
    required = {'mean_expression', 'dispersion_empirical', 'dispersion_fit'}
    if not isinstance(feature_stats, pd.DataFrame) or not required <= set(feature_stats):
        raise ValueError('feature_stats requires mean_expression/dispersion_empirical/dispersion_fit')
    _ids(feature_stats.index, 'feature_stats index')
    if not np.isfinite(feature_stats.dispersion_fit).any():
        raise ValueError('dispersion trend is unavailable; HVG selection cannot proceed')

    def choose(m, f):
        return feature_stats.index[(feature_stats.mean_expression >= m) &
                                   (feature_stats.dispersion_empirical >= f*feature_stats.dispersion_fit)].tolist()

    genes = choose(mean_cut, mult)
    relaxed = False
    if relax_if_fewer_than is not None:
        count = _integer(relax_if_fewer_than, 'relax_if_fewer_than', 1)
        if len(genes) < count:
            mean_cut /= 2
            mult /= 2
            genes = choose(mean_cut, mult)
            relaxed = True
    return {'genes': genes, 'mean_expression_cutoff': mean_cut,
            'dispersion_threshold_multiplier': mult, 'relaxed': relaxed,
            'method': 'NB_empirical_vs_parametric_dispersion_not_DE'}


@sctidy_io
@single_threaded
def prepare_monocle2(counts, metadata, *, ordering_genes, gene_ids=None, cell_ids=None,
                     min_expression=0.1, min_cells=10, lower_detection_limit=0.5,
                     dispersion_min_cells=1, remove_outliers=True,
                     count_mode='integer', relative_expression=True, pseudo_expression=1., scaling=True,
                     max_memory_bytes=1024**3):
    """Validate/filter counts, estimate NB moments/trend, transform explicit genes.

    ordering_genes=None returns statistics only for the automatic selection layer;
    no expression transformation is allocated in that mode.

    DataFrame is genes x cells; sparse input requires explicit IDs. Integer counts
    are required by default. count_mode='rounded_reference' permits noninteger
    counts: R's ties-to-even rounding is used for size factors and dispersion,
    while detection/log input retain original values. Zero libraries are errors.
    A failed parametric fit is explicit (NA fit, status unavailable), not a fake
    trend; explicit ordering genes can still be transformed without that trend.

    Parameters
    ----------
    counts : required
        Raw counts: genes x cells DataFrame (IDs from index/columns) or SciPy sparse matrix with
        explicit ``gene_ids``/``cell_ids``. Finite and non-negative; zero-library cells raise.
    metadata : required
        Cell metadata DataFrame indexed by barcodes that exactly match the count columns; reordered
        to count order and copied.
    ordering_genes : required
        Required keyword. Gene IDs used for the expression transform (absent or filtered genes
        raise). ``None`` returns statistics only, without the transformed matrix. Output keeps
        expression-row order, not list order.
    gene_ids : default None
        Gene IDs for sparse ``counts``; must not be given with a DataFrame.
    cell_ids : default None
        Cell IDs for sparse ``counts``; must not be given with a DataFrame.
    min_expression : default 0.1
        Detection threshold; a gene is detected in a cell when ``count > min_expression``.
    min_cells : default 10
        Genes detected in fewer than this many cells are removed.
    lower_detection_limit : default 0.5
        Detection threshold on rounded counts used only to decide dispersion-fit eligibility.
    dispersion_min_cells : default 1
        A gene is eligible for dispersion fitting when its rounded-count detection count is
        strictly greater than this value.
    remove_outliers : default True
        If true, genes with Cook's distance above ``4/n_eligible`` are removed and the dispersion
        trend is refitted.
    count_mode : default 'integer'
        ``'integer'`` requires integer counts; ``'rounded_reference'`` accepts non-integer counts,
        rounding (ties to even) for size factors and dispersion while detection and log input use
        original values.
    relative_expression : default True
        If true, divide counts by size factors before the log transform.
    pseudo_expression : default 1.0
        Pseudocount added before ``log2``. Rows that become non-finite are dropped and recorded.
    scaling : default True
        If true, centre each gene and divide by its sample SD (ddof=1). Zero-variance (and
        non-finite) rows are dropped regardless of ``scaling``.
    max_memory_bytes : default 1024 ** 3
        Positive integer byte budget for the dense transformed matrix estimate; exceeded budgets
        raise.

    Returns
    -------
    dict. With ``ordering_genes=None``: ``counts``, ``gene_ids``, ``cell_ids``, ``metadata``,
    ``feature_stats``, ``size_factors``, ``dispersion_fit``. Otherwise additionally ``expression``
    (genes x cells DataFrame), ``cell_detection``, ``ordering_genes``,
    ``requested_ordering_genes``, ``dropped_ordering_genes``, ``parameters`` and ``diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_preprocessing import prepare_monocle2
    >>> prepared = prepare_monocle2(counts_df, metadata, ordering_genes=ordering_genes)
    """
    selected = pd.Index([], dtype=object) if ordering_genes is None else _ids(ordering_genes, 'ordering_genes')
    if ordering_genes is not None and len(selected) == 0:
        raise ValueError('ordering_genes must not be empty')
    minimum = _integer(min_cells, 'min_cells', 0)
    disp_min = _integer(dispersion_min_cells, 'dispersion_min_cells', 0)
    budget = _integer(max_memory_bytes, 'max_memory_bytes', 1)
    detection = _number(min_expression, 'min_expression')
    lower = _number(lower_detection_limit, 'lower_detection_limit')
    pseudo = _number(pseudo_expression, 'pseudo_expression')
    relative = _flag(relative_expression, 'relative_expression')
    scale_rows = _flag(scaling, 'scaling')
    remove = _flag(remove_outliers, 'remove_outliers')
    if count_mode not in ('integer', 'rounded_reference'):
        raise ValueError('count_mode must be integer or rounded_reference')
    if isinstance(counts, pd.DataFrame):
        genes, cells = _ids(counts.index, 'gene IDs'), _ids(counts.columns, 'cell IDs')
        if gene_ids is not None or cell_ids is not None:
            raise ValueError('DataFrame already supplies IDs; do not supply redundant IDs')
        raw = counts.to_numpy(copy=True)
    elif sparse.issparse(counts):
        genes, cells = _ids(gene_ids, 'gene_ids'), _ids(cell_ids, 'cell_ids')
        raw = counts.copy()
    else:
        raise ValueError('counts must be a gene x cell DataFrame or scipy sparse matrix with IDs')
    if raw.ndim != 2 or raw.shape != (len(genes), len(cells)) or len(genes) < 1 or len(cells) < 2:
        raise ValueError('count shape/IDs disagree; at least one gene and two cells required')
    data = raw.data if sparse.issparse(raw) else raw
    if data.dtype.kind not in 'iuf' or not np.isfinite(data).all() or (data < 0).any():
        raise ValueError('counts must be finite nonnegative real numbers (no NA/complex/bool)')
    if count_mode == 'integer' and np.any(data != np.rint(data)):
        raise ValueError('noninteger counts require explicit count_mode=rounded_reference')
    if not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique:
        raise ValueError('metadata must be a DataFrame with unique columns')
    if set(_ids(metadata.index, 'metadata barcodes')) != set(cells):
        raise ValueError('metadata barcodes must match count columns exactly')
    meta = metadata.loc[cells].copy(deep=True)
    x = raw.astype(np.float64)
    if sparse.issparse(x):
        x = x.tocsr()
        x.sum_duplicates()
        x.eliminate_zeros()
    if not np.isfinite(_sum(x, 0)).all() or np.any(_sum(x, 0) <= 0):
        raise ValueError('zero-library cell or overflowing cell library in input')
    detected = _sum(x > detection, 1).astype(int)
    cell_detected = _sum(x > detection, 0).astype(int)
    retained = detected >= minimum
    if not retained.any():
        raise ValueError('no genes pass min_expression/min_cells')
    filtered = x[retained].copy()
    kept_genes = genes[retained]
    missing = selected.difference(kept_genes)
    if len(missing):
        raise ValueError(f'ordering_genes absent or removed by detection filter: {missing.tolist()}')
    rounded = filtered.copy()
    if sparse.issparse(rounded):
        rounded.data = np.rint(rounded.data)
        rounded.eliminate_zeros()
    else:
        rounded = np.rint(rounded)
    totals = _sum(rounded, 0)
    if not np.isfinite(totals).all() or np.any(totals <= 0):
        raise ValueError('zero-library cell after filtering/rounding, or library overflow')
    factors = totals/np.exp(np.mean(np.log(totals)))
    normalized = rounded.multiply(1/factors).tocsr() if sparse.issparse(rounded) else rounded/factors
    with np.errstate(over='ignore', invalid='ignore'):
        means, variances = _moments(normalized)
    if not np.isfinite(means).all() or not np.isfinite(variances).all():
        raise ValueError('normalized count moments overflow; rescale counts')
    disp_detected = _sum(rounded > lower, 1)
    eligible = (disp_detected > disp_min) & (means > 0)
    empirical = np.full(len(means), np.nan)
    empirical[eligible] = np.maximum(0., (variances[eligible]-np.mean(1/factors)*means[eligible])/means[eligible]**2)
    fitted, used, outliers, cooks, fit = _fit_dispersions(means, empirical, eligible, remove)
    stats = pd.DataFrame({'num_cells_expressed': detected, 'retained': retained}, index=genes.copy())
    for name, values in [('normalized_mean', means), ('normalized_variance', variances),
                         ('mean_expression', np.where(eligible, means, np.nan)),
                         ('dispersion_empirical', empirical), ('dispersion_fit', fitted),
                         ('dispersion_eligible', eligible), ('dispersion_fit_used', used),
                         ('dispersion_outlier', outliers), ('cooks_distance', cooks)]:
        stats[name] = pd.Series(values, index=kept_genes).reindex(genes)
    if ordering_genes is None:
        # Statistics-only stage: no selected-expression allocation or algorithm change.
        return {'counts': filtered, 'gene_ids': kept_genes.copy(), 'cell_ids': cells.copy(),
                'metadata': meta, 'feature_stats': stats,
                'size_factors': pd.Series(factors, index=cells.copy(), name='Size_Factor'),
                'dispersion_fit': fit}
    # Source setOrderingFilter retains expression row order, not supplied list order.
    ordering = kept_genes[kept_genes.isin(selected)]
    estimate = 8*8*len(ordering)*len(cells) + 1024**2
    if estimate > budget:
        raise ValueError(f'preprocessing estimated dense memory {estimate} bytes exceeds max_memory_bytes={budget}')
    matrix = filtered[kept_genes.get_indexer(ordering)]
    matrix = matrix.toarray() if sparse.issparse(matrix) else matrix.copy()
    if relative:
        matrix /= factors
    with np.errstate(divide='ignore', invalid='ignore'):
        matrix = np.log2(matrix+pseudo)
    finite = np.isfinite(matrix).all(axis=1)
    zero = np.zeros(len(ordering), dtype=bool)
    zero[finite] = np.var(matrix[finite], axis=1) == 0
    keep = finite & ~zero
    dropped = pd.DataFrame({'reason': np.where(~finite[~keep], 'nonfinite_log', 'zero_variance')}, index=ordering[~keep])
    matrix = matrix[keep]
    actual_ordering = ordering[keep]
    if len(actual_ordering) == 0:
        raise ValueError('all ordering genes have nonfinite values or zero variance after log transform')
    if scale_rows:
        matrix = (matrix-matrix.mean(axis=1, keepdims=True))/matrix.std(axis=1, ddof=1, keepdims=True)
    if not np.isfinite(matrix).all():
        raise ValueError('nonfinite row scaling; rescale counts')
    return {'expression': pd.DataFrame(matrix, index=actual_ordering.copy(), columns=cells.copy()),
            'counts': filtered, 'gene_ids': kept_genes.copy(), 'cell_ids': cells.copy(),
            'metadata': meta, 'feature_stats': stats,
            'size_factors': pd.Series(factors, index=cells.copy(), name='Size_Factor'),
            'cell_detection': pd.Series(cell_detected, index=cells.copy(), name='num_genes_expressed'),
            'ordering_genes': actual_ordering.tolist(), 'requested_ordering_genes': selected.tolist(),
            'dispersion_fit': fit, 'dropped_ordering_genes': dropped,
            'parameters': {'min_expression': detection, 'min_cells': minimum, 'lower_detection_limit': lower,
                           'dispersion_min_cells': disp_min, 'count_mode': count_mode,
                           'relative_expression': relative, 'pseudo_expression': pseudo, 'scaling': scale_rows},
            'diagnostics': {'size_factor_method': 'mean-geometric-mean-total_after_filter_round',
                            'variance_ddof': 0, 'scaling_ddof': 1,
                            'sparse_preserved_until_selected_transform': sparse.issparse(filtered),
                            'estimated_transform_memory_bytes': estimate,
                            'dispersion_fit_failure_policy': 'NA trend with explicit status; no substitute fit',
                            'r_strict_equivalence': 'not_claimed',
                            'relative_expr_difference': 'Python honors flag; upstream reduceDimension fails to forward it'}}
