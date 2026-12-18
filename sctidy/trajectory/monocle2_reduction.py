"""Monocle2 expression transforms and representation-only reductions.

Independent implementation of formulas in Monocle (Artistic-2.0) installed
normalize_expr_data/vstExprs/reduceDimension and order_cells.R::ica_helper.
No principal graph or ICA PQ ordering is implied by a representation.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import FastICA, PCA
from sklearn.manifold import TSNE
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from sctidy.trajectory.monocle2_preprocessing import _ids, _integer, _number, _flag
from sctidy.trajectory.monocle2_models import _formula, _aligned_vector
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

__all__ = ['variance_stabilize_monocle2_expression', 'prepare_monocle2_expression',
           'reduce_monocle2_dimension']


def _matrix(expression, gene_ids, cell_ids, genes, budget):
    budget = _integer(budget, 'max_memory_bytes', 1)
    if isinstance(expression, pd.DataFrame):
        if gene_ids is not None or cell_ids is not None:
            raise ValueError('DataFrame supplies its own IDs')
        gi, ci = _ids(expression.index, 'genes'), _ids(expression.columns, 'cells')
        raw = expression.to_numpy(copy=False)
    elif sparse.issparse(expression):
        gi, ci = _ids(gene_ids, 'genes'), _ids(cell_ids, 'cells')
        raw = expression
    else:
        raise ValueError('expression must be a DataFrame or sparse matrix with explicit IDs')
    if raw.shape != (len(gi), len(ci)) or not len(gi) or len(ci) < 2:
        raise ValueError('shape and IDs disagree; require genes and at least two cells')
    data = raw.tocoo(copy=True).data if sparse.issparse(raw) else raw
    if data.dtype.kind not in 'iuf' or not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError('expression must be finite nonnegative real nonboolean values')
    selected = gi if genes is None else _ids(genes, 'selected genes')
    if not len(selected) or len(selected.difference(gi)):
        raise ValueError('selected genes must be nonempty and present')
    selected = gi[gi.isin(selected)]  # Source retains original expression row order.
    estimate = 8*10*len(selected)*len(ci) + 1024**2
    if estimate > budget:
        raise MemoryError(f'estimated transform working memory {estimate} exceeds budget {budget}')
    idx = gi.get_indexer(selected)
    if sparse.issparse(raw):
        # Validate stored dtype before conversion; aggregate duplicates before transform.
        raw = raw.astype(float).tocsr(copy=True)
        raw.sum_duplicates()
        x = raw[idx].toarray()
    else:
        x = raw[idx].astype(float, copy=True)
    if not np.isfinite(x).all():
        raise ValueError('duplicate aggregation overflow')
    return x, selected, ci, gi, estimate


def _vst(q, asympt_disp, extra_pois):
    a = _number(asympt_disp, 'asympt_disp')
    b = _number(extra_pois, 'extra_pois')
    if a <= 0:
        raise ValueError('asympt_disp must be strictly positive')
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        y = np.log2((1+b+2*a*q+2*np.sqrt(a*q*(1+b+a*q)))/(4*a))
    if not np.isfinite(y).all():
        raise ValueError('VST overflow; rescale input')
    return y


@single_threaded
def variance_stabilize_monocle2_expression(expression, *, asympt_disp, extra_pois,
        size_factors=None, expression_matrix=False, round_vals=True, genes=None,
        gene_ids=None, cell_ids=None, max_memory_bytes=1024**3):
    """Exact source VST formula, genes x cells; expression_matrix bypasses sf/rounding.

    The default rounds normalized counts, as vstExprs does. Normalization inside
    prepare_monocle2_expression instead defaults to round_vals=False.

    Parameters
    ----------
    expression : required
        Finite non-negative genes x cells DataFrame, or SciPy sparse matrix with
        ``gene_ids``/``cell_ids``.
    asympt_disp : required
        Dispersion-trend intercept ``asymptDisp`` (strictly positive).
    extra_pois : required
        Dispersion-trend slope ``extraPois`` (>= 0).
    size_factors : default None
        Positive per-cell size factors aligned to cell IDs; required unless
        ``expression_matrix=True``, and must be ``None`` when ``expression_matrix=True``.
    expression_matrix : default False
        If true, treat ``expression`` as already normalised (no size-factor division or rounding).
    round_vals : default True
        If true (and ``expression_matrix=False``), round normalised counts before the VST, as
        ``vstExprs`` does.
    genes : default None
        Optional subset of gene IDs to transform; output keeps the original row order. ``None``
        uses all genes.
    gene_ids : default None
        Gene IDs for sparse input; not allowed with a DataFrame.
    cell_ids : default None
        Cell IDs for sparse input; not allowed with a DataFrame.
    max_memory_bytes : default 1024 ** 3
        Positive integer byte budget for the working-memory estimate; exceeded budgets raise
        ``MemoryError``.

    Returns
    -------
    pandas DataFrame (genes x cells) of VST values, with transform metadata in
    ``.attrs['transform']``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_reduction import variance_stabilize_monocle2_expression
    >>> vst_expression = variance_stabilize_monocle2_expression(counts_df, asympt_disp=0.5, extra_pois=1.2, size_factors=size_factors)
    """
    x, gi, ci, _, estimate = _matrix(expression, gene_ids, cell_ids, genes, max_memory_bytes)
    direct = _flag(expression_matrix, 'expression_matrix')
    rounding = _flag(round_vals, 'round_vals')
    if direct:
        if size_factors is not None:
            raise ValueError('expression_matrix is already normalized; do not provide size_factors')
    else:
        if size_factors is None:
            raise ValueError('raw counts require explicit size_factors')
        x /= _aligned_vector(size_factors, ci, 'size_factors', positive=True)
        if rounding:
            x = np.rint(x)
    result = pd.DataFrame(_vst(x, asympt_disp, extra_pois), index=gi, columns=ci)
    result.attrs['transform'] = dict(method='Monocle2_vstExprs_exact_formula',
        expression_matrix=direct, rounded=rounding and not direct, estimated_memory_bytes=estimate)
    return result


@sctidy_io
@single_threaded
def prepare_monocle2_expression(expression, metadata, *, size_factors=None,
        normalization_method='log', asympt_disp=None, extra_pois=None, relative_expression=True,
        pseudocount=1., residual_formula=None, scaling=True, round_vals=False,
        genes=None, gene_ids=None, cell_ids=None, max_memory_bytes=1024**3):
    """NB-count normalization -> initial variance filter -> residualization -> scale.

    Accepts finite nonnegative real counts, including explicitly fractional values.
    No size-factor or dispersion fitting is performed. No-intercept formulas remove
    all design effects; an actual Intercept column is retained when present.

    Parameters
    ----------
    expression : required
        Finite non-negative genes x cells counts (fractional values allowed): DataFrame, or SciPy
        sparse matrix with ``gene_ids``/``cell_ids``.
    metadata : required
        Cell metadata DataFrame with unique columns, indexed by barcodes that exactly match the
        expression columns.
    size_factors : default None
        Positive per-cell size factors aligned to cell IDs; required (``None`` raises).
    normalization_method : default 'log'
        One of ``'log'`` (``log2(x/sf + pseudocount)``), ``'none'`` (``x/sf + pseudocount``),
        ``'VST'`` or ``'vstExprs'`` (VST of ``x/sf``).
    asympt_disp : default None
        Dispersion-trend intercept; used (and required) by the VST methods.
    extra_pois : default None
        Dispersion-trend slope; used (and required) by the VST methods.
    relative_expression : default True
        For ``'log'`` only: if true divide by size factors before the log. ``'none'`` and VST
        always divide by size factors.
    pseudocount : default 1.0
        Pseudocount; ``None`` uses 1 for ``'log'`` and 0 otherwise.
    residual_formula : default None
        Optional model formula on ``metadata`` columns; fitted effects other than an actual
        ``Intercept`` column are removed by least squares. Rank-deficient designs or designs
        without residual degrees of freedom raise.
    scaling : default True
        If true, centre each gene and divide by its sample SD (ddof=1); numerically constant
        residual genes are dropped first.
    round_vals : default False
        For VST methods: if true, round ``x/sf`` before the VST.
    genes : default None
        Optional subset of gene IDs; output keeps original row order.
    gene_ids : default None
        Gene IDs for sparse input; not allowed with a DataFrame.
    cell_ids : default None
        Cell IDs for sparse input; not allowed with a DataFrame.
    max_memory_bytes : default 1024 ** 3
        Positive integer byte budget for the working-memory estimate; exceeded budgets raise
        ``MemoryError``.

    Returns
    -------
    dict with ``expression`` (genes x cells DataFrame), ``metadata``, ``gene_ids``, ``cell_ids``,
    ``selected_genes``, ``dropped_genes`` (with reasons), ``design``, ``coefficients``,
    ``size_factors``, ``parameters`` and ``diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_reduction import prepare_monocle2_expression
    >>> prepared_expression = prepare_monocle2_expression(counts_df, metadata, size_factors=size_factors, normalization_method='log')
    """
    x, gi, ci, original, estimate = _matrix(expression, gene_ids, cell_ids, genes, max_memory_bytes)
    if not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique:
        raise ValueError('metadata must have unique columns')
    if set(_ids(metadata.index, 'metadata cells')) != set(ci):
        raise ValueError('metadata barcodes must match expression exactly')
    meta = metadata.loc[ci].copy(deep=True)
    relative = _flag(relative_expression, 'relative_expression')
    scale = _flag(scaling, 'scaling')
    rounding = _flag(round_vals, 'round_vals')
    if normalization_method not in ('log', 'none', 'VST', 'vstExprs'):
        raise ValueError('normalization_method must be log, none, VST, or vstExprs')
    pseudo = (1. if normalization_method == 'log' else 0.) if pseudocount is None else _number(pseudocount, 'pseudocount')
    if size_factors is None:
        raise ValueError('NB normalization requires explicit size_factors')
    sf = _aligned_vector(size_factors, ci, 'size_factors', positive=True)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        if normalization_method in ('VST', 'vstExprs'):
            q = x/sf
            x = _vst(np.rint(q) if rounding else q, asympt_disp, extra_pois)
        elif normalization_method == 'log':
            x = np.log2((x/sf if relative else x)+pseudo)
        else:
            x = x/sf+pseudo  # Upstream none ignores relative_expression.
    reasons = pd.Series('', index=gi, dtype=object, name='reason')
    finite = np.isfinite(x).all(axis=1)
    var = np.full(len(gi), np.nan)
    var[finite] = np.var(x[finite], axis=1)
    initial = finite & (var > 0)
    reasons.loc[gi[~finite]] = 'nonfinite_normalization'
    reasons.loc[gi[finite & ~initial]] = 'initial_zero_variance'
    x, kept = x[initial], gi[initial]
    design = coefficients = None
    if residual_formula is not None:
        design = _formula(residual_formula, meta, extrapolate=False)
        d = design.to_numpy()
        if np.linalg.matrix_rank(d) != d.shape[1]:
            raise ValueError('residual design is rank deficient; no NA-coefficient substitution')
        if d.shape[1] >= len(ci):
            raise ValueError('residual design must leave positive residual degrees of freedom')
        beta = np.linalg.lstsq(d, x.T, rcond=None)[0]
        remove = np.asarray(design.columns != 'Intercept')
        # Bound cancellation at the scale of the input AND fitted effects, not
        # at an arbitrary absolute expression cutoff. This is a conservative
        # floating-point backward-error guard, not a biological variance filter.
        error_scale = np.maximum(np.max(np.abs(x), axis=1),
            np.max((np.abs(d[:, remove]) @ np.abs(beta[remove])).T, axis=1))
        residual_tolerance = 8 * np.finfo(float).eps * max(d.shape) * error_scale
        x = x - (d[:, remove] @ beta[remove]).T
        coefficients = pd.DataFrame(beta.T, index=kept, columns=design.columns)
        if scale:
            numerically_constant = np.max(np.abs(x-x.mean(axis=1, keepdims=True)), axis=1) <= residual_tolerance
            reasons.loc[kept[numerically_constant]] = 'zero_residual_variance'
            x, kept = x[~numerically_constant], kept[~numerically_constant]
            if not len(kept):
                raise ValueError('all selected genes removed: zero_residual_variance (numerically_constant after residualization)')
    if scale:
        with np.errstate(divide='ignore', invalid='ignore'):
            x = (x-x.mean(axis=1, keepdims=True))/x.std(axis=1, ddof=1, keepdims=True)
    good = np.isfinite(x).all(axis=1)
    reasons.loc[kept[~good]] = 'nonfinite_after_residual_scale'
    x, kept = x[good], kept[good]
    if not len(kept):
        raise ValueError('all selected genes were removed during normalization/variance/scaling')
    return dict(expression=pd.DataFrame(x, index=kept, columns=ci), metadata=meta,
        gene_ids=original.copy(), cell_ids=ci.copy(), selected_genes=gi.copy(),
        dropped_genes=reasons[reasons != ''].to_frame(), design=design, coefficients=coefficients,
        size_factors=pd.Series(sf, index=ci, name='Size_Factor'),
        parameters=dict(normalization_method=normalization_method, relative_expression=relative, pseudocount=pseudo,
                        scaling=scale, round_vals=rounding, residual_formula=residual_formula,
                        asympt_disp=asympt_disp, extra_pois=extra_pois),
        diagnostics=dict(estimated_memory_bytes=estimate, scaling_ddof=1,
            order=['normalization', 'initial_zero_variance', 'residualization', 'sample_SD_scaling', 'nonfinite_filter'],
            relative_expr_quirk='Python honors log flag; source reduceDimension does not forward flag; none/VST always use sf',
            rank_deficiency_policy='error', count_scale='finite_nonnegative_real',
            numerically_constant_policy='before scaling only: max centered residual <= 8*eps*max(design.shape)*max(input magnitude, absolute fitted-effects bound); drop as zero_residual_variance',
            residual_policy='retain actual Intercept; no-intercept removes all effects'))


@sctidy_io
@single_threaded
def reduce_monocle2_dimension(prepared, *, method='ICA', n_components=2,
        random_seed=42, n_dims=50, algorithm='parallel', fun='logcosh', alpha=1.,
        row_norm=True, max_iter=200, tol=1e-4, perplexity=30.,
        tsne_init='random', learning_rate=200., early_exaggeration=12.,
        max_memory_bytes=1024**3):
    """Return named representation results, never DDRTree or a principal graph.

    ICA whitens with population covariance (1/n), after optional sample-SD gene
    standardization, then sklearn FastICA(whiten=False). S follows the installed
    reduceDimension's uncentered FM projection; helper_scores uses centered data.
    PCA is an explicitly auxiliary representation, not an upstream reduction path.

    Parameters
    ----------
    prepared : required
        Result dict of ``prepare_monocle2_expression`` (needs ``expression`` and matching
        ``metadata``).
    method : default 'ICA'
        One of ``'ICA'``, ``'tSNE'``, ``'PCA'`` (PCA is auxiliary, not an upstream reduction path).
    n_components : default 2
        Number of output components (tSNE at most 3).
    random_seed : default 42
        Integer seed passed to FastICA, PCA and tSNE.
    n_dims : default 50
        tSNE only: number of PCA components used as tSNE input, capped at ``min(shape)-1``.
    algorithm : default 'parallel'
        ICA only: ``'parallel'`` or ``'deflation'``.
    fun : default 'logcosh'
        ICA only: ``'logcosh'`` or ``'exp'``.
    alpha : default 1.0
        ICA only: ``logcosh`` alpha in [1, 2].
    row_norm : default True
        ICA only: if true, standardise genes by sample SD before whitening.
    max_iter : default 200
        Maximum iterations for FastICA or tSNE (tSNE requires >= 250).
    tol : default 0.0001
        ICA only: positive FastICA convergence tolerance.
    perplexity : default 30.0
        tSNE only: must satisfy ``0 < perplexity <= (n_cells-1)/3``.
    tsne_init : default 'random'
        tSNE only: ``'random'`` or ``'pca'``.
    learning_rate : default 200.0
        tSNE only: positive learning rate.
    early_exaggeration : default 12.0
        tSNE only: early exaggeration (>= 1).
    max_memory_bytes : default 1024 ** 3
        Positive integer byte budget for the working-memory estimate; exceeded budgets raise
        ``MemoryError``.

    Returns
    -------
    dict with ``method``, ``metadata``, ``gene_ids``, ``cell_ids``, ``principal_graph`` (``None``),
    ``embedding`` (cells x components) and ``diagnostics``; ICA adds ``S``, ``W``, ``K``, ``A``,
    ``reconstruction_mixing``, ``helper_scores``, ``center``, ``gene_scale``; PCA/tSNE add
    ``pca_scores``, ``pca_loadings``, ``explained_variance``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_reduction import reduce_monocle2_dimension
    >>> ica_reduction = reduce_monocle2_dimension(prepared_expression, method='ICA', n_components=2)
    """
    if not isinstance(prepared, dict) or not isinstance(prepared.get('expression'), pd.DataFrame):
        raise ValueError('prepared must be a prepare_monocle2_expression result')
    fm = prepared['expression']
    gi, ci = _ids(fm.index, 'genes'), _ids(fm.columns, 'cells')
    raw = fm.to_numpy()
    if raw.dtype.kind not in 'iuf' or not np.isfinite(raw).all():
        raise ValueError('prepared expression must be finite real')
    meta = prepared.get('metadata')
    if not isinstance(meta, pd.DataFrame) or set(_ids(meta.index, 'metadata')) != set(ci):
        raise ValueError('prepared metadata does not match expression')
    k = _integer(n_components, 'n_components', 1)
    random_seed = _integer(random_seed, 'random_seed', 0)
    iters = _integer(max_iter, 'max_iter', 1)
    tolerance = _number(tol, 'tol')
    if tolerance <= 0:
        raise ValueError('tol must be positive')
    budget = _integer(max_memory_bytes, 'max_memory_bytes', 1)
    estimate = 8*(12*raw.size + 4*len(gi)**2 + 4*len(ci)**2) + 1024**2
    if estimate > budget:
        raise MemoryError(f'estimated reduction working memory {estimate} exceeds budget {budget}')
    if method not in ('ICA', 'PCA', 'tSNE'):
        raise ValueError('supported: ICA, tSNE, auxiliary PCA; DDRTree uses existing trajectory API; upstream placeholder methods unimplemented')
    x = raw.T.astype(float, copy=True)
    out = dict(method=method, metadata=meta.loc[ci].copy(deep=True),
               gene_ids=gi.copy(), cell_ids=ci.copy(), principal_graph=None)
    diagnostic = dict(seed=random_seed, source_seed=2016, n_jobs=1,
        estimated_memory_bytes=estimate, strict_R_equivalence=False,
        trajectory_compatible=False, ordering='ICA PQ ordering not implemented; no MST substitution')
    with threadpool_limits(limits=1):
        if method == 'ICA':
            if k > min(x.shape[0]-1, x.shape[1]):
                raise ValueError('ICA n_components exceeds centered rank bound')
            if algorithm not in ('parallel', 'deflation') or fun not in ('logcosh', 'exp'):
                raise ValueError('ICA requires parallel/deflation and logcosh/exp')
            a = _number(alpha, 'alpha', 1)
            if a > 2:
                raise ValueError('alpha must be in [1, 2]')
            rn = _flag(row_norm, 'row_norm')
            center = x.mean(axis=0)
            z = x-center
            sd = z.std(axis=0, ddof=1) if rn else np.ones(x.shape[1])
            if np.any(sd <= 0):
                raise ValueError('ICA row_norm encounters zero-variance gene')
            z /= sd
            u, singular, vt = np.linalg.svd(z, full_matrices=False)
            if singular[k-1] <= np.finfo(float).eps*max(z.shape)*singular[0]:
                raise ValueError('ICA requested components exceed numerical rank')
            K = vt[:k].T * (np.sqrt(len(ci))/singular[:k])
            white = z @ K
            model = FastICA(whiten=False, algorithm=algorithm, fun=fun,
                fun_args={'alpha': a} if fun == 'logcosh' else None,
                random_state=random_seed, max_iter=iters, tol=tolerance)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                helper = model.fit_transform(white)
            W = model.components_
            source_S = W @ K.T @ raw
            A = K @ np.linalg.inv(W)
            components = pd.Index([f'IC{i+1}' for i in range(k)])
            out.update(embedding=pd.DataFrame(source_S.T, index=ci, columns=components),
                S=pd.DataFrame(source_S, index=components, columns=ci),
                W=pd.DataFrame(W, index=components, columns=components),
                K=pd.DataFrame(K, index=gi, columns=components),
                A=pd.DataFrame(A, index=gi, columns=components),
                reconstruction_mixing=pd.DataFrame(np.linalg.pinv(W @ K.T), index=gi, columns=components),
                helper_scores=pd.DataFrame(helper, index=ci, columns=components),
                center=pd.Series(center, index=gi), gene_scale=pd.Series(sd, index=gi))
            messages = [str(w.message) for w in caught]
            diagnostic.update(backend='sklearn.FastICA on explicit SVD whitening',
                converged=not any(issubclass(w.category, ConvergenceWarning) for w in caught),
                n_iter=int(model.n_iter_), warnings=messages, algorithm=algorithm, fun=fun,
                alpha=a, row_norm=rn, whitening_denominator=len(ci), row_norm_ddof=1,
                source_projection='S = W @ K.T @ FM (not centered helper scores)',
                reconstruction='helper_scores @ reconstruction_mixing.T reconstructs rank-k standardized centered input; A is source K @ inv(W)',
                source_difference='dense full SVD instead of irlba; sklearn stopping/RNG not bitwise fastICA')
        else:
            requested = _integer(n_dims, 'n_dims', 1)
            npc = min(requested, min(x.shape)-1) if method == 'tSNE' else k
            if npc < 1 or npc > min(x.shape)-1:
                raise ValueError('PCA components must be <= min(shape)-1')
            sd = x.std(axis=0, ddof=1)
            if np.any(sd == 0):
                raise ValueError('standardized PCA cannot use constant genes')
            pca = PCA(n_components=npc, svd_solver='full', random_state=random_seed)
            scores = pca.fit_transform((x-x.mean(axis=0))/sd)
            out['pca_scores'] = pd.DataFrame(scores, index=ci, columns=[f'PC{i+1}' for i in range(npc)])
            out['pca_loadings'] = pd.DataFrame(pca.components_.T, index=gi, columns=out['pca_scores'].columns)
            out['explained_variance'] = pca.explained_variance_.copy()
            diagnostic.update(pca_backend='sklearn.PCA full SVD, standardized sample SD', pca_components=npc)
            if method == 'PCA':
                out['embedding'] = out['pca_scores'].copy()
                diagnostic.update(backend='sklearn.PCA', auxiliary_only=True)
            else:
                per = _number(perplexity, 'perplexity')
                if per <= 0 or len(ci)-1 < 3*per:
                    raise ValueError('require 0 < perplexity <= (n_cells-1)/3, as Rtsne; not auto-adjusted')
                if k > 3:
                    raise ValueError('Barnes-Hut tSNE supports at most three components')
                if iters < 250:
                    raise ValueError('sklearn TSNE requires max_iter >= 250')
                lr = _number(learning_rate, 'learning_rate')
                ee = _number(early_exaggeration, 'early_exaggeration', 1)
                if lr <= 0 or tsne_init not in ('random', 'pca'):
                    raise ValueError('positive learning_rate and random/pca init required')
                model = TSNE(n_components=k, perplexity=per, init=tsne_init,
                    learning_rate=lr, early_exaggeration=ee, random_state=random_seed,
                    max_iter=iters, n_jobs=1)
                emb = model.fit_transform(scores)
                out['embedding'] = pd.DataFrame(emb, index=ci, columns=[f'tSNE{i+1}' for i in range(k)])
                diagnostic.update(backend='sklearn.TSNE Barnes-Hut', kl_divergence=float(model.kl_divergence_),
                    n_iter=int(model.n_iter_), perplexity=per, init=tsne_init, learning_rate=lr,
                    early_exaggeration=ee, max_iter=iters,
                    source_difference='not bitwise Rtsne: initialization, learning-rate convention, early exaggeration and stopping differ')
    out['diagnostics'] = diagnostic
    return out
