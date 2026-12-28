"""Native gene-wise Monocle3 models, adapted from Bio-Babel expr_models.py.

Restricted formulas and separation detection reuse read-only Monocle2 helpers.
No R runtime. Quasi likelihood is never reported as a true likelihood.
See licenses/monocle3 and docs/MONOCLE3_STATISTICS.md for supported boundaries.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import patsy
from scipy import sparse
from scipy.stats import norm, t, chi2, f
from scipy.special import expit
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io


_ZI = ('zipoisson', 'zinegbinomial')


def _likelihood_fit(y, X, off, family, inflation, max_iter, tol):
    """Statsmodels likelihoods; require independent starts, score and information.

    Boundary fits are deliberately NA, not silently converted to simpler models.
    Optimizers are numerical checks, not proof of global mixture optimality.
    """
    import statsmodels.api as sm
    from statsmodels.discrete.discrete_model import NegativeBinomial
    from statsmodels.discrete.count_model import ZeroInflatedPoisson, ZeroInflatedNegativeBinomialP
    base = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit(maxiter=max_iter, tol=tol)
    beta = np.asarray(base.params)
    alpha = max(.05, float(np.sum((y-base.mu)**2-y)/np.sum(base.mu**2)))
    if family == 'negbinomial':
        model = NegativeBinomial(y, X, offset=off, loglike_method='nb2')
        starts = [np.r_[beta, alpha], np.r_[beta, max(.1, alpha*2)]]
    else:
        if not np.any(y == 0):
            raise ValueError('inflation_boundary_no_zeros')
        cls = ZeroInflatedPoisson if family == 'zipoisson' else ZeroInflatedNegativeBinomialP
        kw = {} if family == 'zipoisson' else {'p': 2}
        model = cls(y, X, exog_infl=inflation, offset=off, inflation='logit', **kw)
        starts = [np.r_[np.zeros(inflation.shape[1]), beta],
                  np.r_[np.full(inflation.shape[1], -.5), beta]]
        if family == 'zinegbinomial':
            starts = [np.r_[s, alpha*(i+1)] for i, s in enumerate(starts)]
    valid = []; diagnostics = []
    for start, method in zip(starts, ('bfgs', 'lbfgs')):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                kw = {'gtol': tol} if method == 'bfgs' else {'pgtol': tol, 'factr': 10.}
                fit = model.fit(start_params=start, method=method, maxiter=max_iter, disp=0, **kw)
                params = np.asarray(fit.params)
                # statsmodels 0.15 ZIP analytic cross-Hessian disagrees with
                # pscl under offsets. Differentiate its true likelihood using
                # the mature statsmodels central-difference backend instead.
                from statsmodels.tools.numdiff import approx_hess
                info = -approx_hess(params, model.loglike)
                info = (info+info.T)/2
                eig = np.linalg.eigvalsh(info)
                score = float(np.max(np.abs(model.score(params)))/len(y))
                covariance = np.linalg.inv(info)
                if not np.isfinite(covariance).all() or np.any(np.diag(covariance) <= 0):
                    raise ValueError('invalid_observed_covariance')
                fit._results.normalized_cov_params = covariance
                fit._results._cache.clear()
                se = np.asarray(fit.bse)
            diag = dict(method=method, converged=bool(fit.mle_retvals.get('converged', False)),
                        score_per_cell=score, log_likelihood=float(fit.llf),
                        min_information_eigenvalue=float(eig.min()),
                        warnings=[str(w.message) for w in caught])
            diagnostics.append(diag)
            if (diag['converged'] and np.isfinite(params).all() and np.isfinite(se).all()
                    and np.all(se > 0) and np.isfinite(fit.llf) and score <= max(1e-5, tol*10)
                    and eig.min() > 1e-8 and eig.max()/eig.min() < 1e12):
                valid.append(fit)
        except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError) as exc:
            diagnostics.append(dict(method=method, error=str(exc)))
    if len(valid) != 2:
        raise ValueError('unreliable_likelihood_fit: '+repr(diagnostics))
    if abs(valid[0].llf-valid[1].llf) > 1e-6*(1+abs(valid[0].llf)):
        raise ValueError('optimizer_likelihood_disagreement')
    fit = max(valid, key=lambda m: m.llf)
    if family in ('negbinomial', 'zinegbinomial') and fit.params[-1] <= 1e-6:
        raise ValueError('dispersion_boundary')
    if family in _ZI:
        pi = expit(inflation@fit.params[:inflation.shape[1]])
        if np.any(pi <= 1e-6) or np.any(pi >= 1-1e-6):
            raise ValueError('inflation_boundary_or_separation')
    return fit, diagnostics


def _is_likelihood(result):
    return result['family'] in _ZI or (result['family'] == 'negbinomial' and result['nb_size'] is None)


def _parameter_layout(result):
    layout = []
    if result['family'] in _ZI:
        layout.extend(('inflation', term) for term in result['inflation_design'].columns)
    layout.extend(('count', term) for term in result['design'].columns)
    if result['family'] == 'zinegbinomial' or (result['family'] == 'negbinomial' and result['nb_size'] is None):
        layout.append(('dispersion', 'alpha'))
    return layout
from sctidy.trajectory.monocle2_models import _formula, _separated
from sctidy._r.stats import p_adjust_bh
from sctidy.trajectory.monocle3_preprocessing import _prepare, _source_matrix

__all__ = ['fit_monocle3_models', 'get_monocle3_coefficient_table', 'evaluate_monocle3_fits', 'compare_monocle3_models', 'predict_monocle3_models']


def _qvalues(table, column='p_value', group=None):
    table['fdr'] = np.nan
    groups = [(None, table)] if group is None else table.groupby(group, sort=False)
    for _, sub in groups:
        ok = sub.index[np.isfinite(sub[column])]
        if len(ok):
            table.loc[ok, 'fdr'] = p_adjust_bh(table.loc[ok, column].to_numpy())
    return table


@sctidy_io
@single_threaded
def fit_monocle3_models(data, model_formula_str, *, source=None, expression_family='quasipoisson',
               size_factor_column='monocle3_size_factor', use_size_factors=None,
               offset=None, nb_size=None, inflation_formula_str='~ 1', max_iter=300, tol=1e-8):
    """Fit one GLM per gene, returning a named dict with native result tables.

    NB2 estimates alpha=1/size when nb_size=None; explicit size stays fixed.
    ZIP/ZINB use a separate frozen logit inflation design (default intercept).
    Offsets apply only to the count component; ZINB always estimates NB2 alpha.
    All-family default offset is log(SF), matching official Monocle3.
    Set use_size_factors=False explicitly for a zero baseline offset.
    offset is an optional barcode-indexed additive linear-predictor offset.
    Formula offset() is deliberately unsupported: pass offset explicitly.
    Counts are NOT divided by SF before fitting. Metadata NA fails globally;
    invalid responses/nonconvergence fail per gene without shrinking the cohort.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    model_formula_str : required
        One-sided Patsy formula of ``obs`` covariates (e.g. ``'~ x + C(group)'``); only column
        names, ``C()``, ``Q()`` and ``ns(column, df=...)`` are allowed, no formula ``offset()``.
        Must give a full-rank design with positive residual df.
    source : default None
        Response matrix, ``'X'`` or ``'layer:<key>'`` (raw counts for count families; ``raw``
        unsupported). ``None`` picks the source registered as raw counts in
        ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only counts source
        (the object default from ``set_default_source`` chooses among several); it raises when
        there is none. Only for count families; ``gaussian`` and ``binomial`` need an explicit
        source.
    expression_family : default 'quasipoisson'
        One of ``'quasipoisson'``, ``'poisson'``, ``'gaussian'``, ``'binomial'`` (Bernoulli 0/1
        only), ``'negbinomial'``, ``'zipoisson'``, ``'zinegbinomial'``; others raise
        ``NotImplementedError``.
    size_factor_column : default 'monocle3_size_factor'
        ``obs`` column of positive finite size factors used for the ``log(SF)`` offset.
    use_size_factors : default None
        Bool; ``None`` means ``True``. ``False`` gives a zero baseline offset.
    offset : default None
        Optional barcode-indexed Series exactly matching the cells, added to the linear-predictor
        offset (count component only).
    nb_size : default None
        ``'negbinomial'`` only: fixed positive NB2 size. ``None`` estimates NB2 ``alpha = 1/size``
        by maximum likelihood.
    inflation_formula_str : default '~ 1'
        Zero-inflated families only: separate logit inflation design formula; must stay ``'~ 1'``
        for other families.
    max_iter : default 300
        Positive integer maximum optimizer iterations.
    tol : default 1e-08
        Positive convergence tolerance.

    Returns
    -------
    dict with keys ``table`` (per-gene status/reason plus var metadata), ``models``, ``responses``,
    ``design``, ``design_info``, ``metadata``, ``offset``, ``cell_ids``, ``feature_metadata``,
    ``family``, ``formula``, ``nb_size``, ``use_size_factors``, ``source``, ``schema_version``,
    ``inflation_design``, ``inflation_design_info``, ``inflation_formula``, ``fit_diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_models import fit_monocle3_models
    >>> full_fit = fit_monocle3_models(adata, '~ Pseudotime + C(sample)', source='layer:counts', expression_family='quasipoisson')
    """
    families = ('quasipoisson', 'poisson', 'gaussian', 'binomial', 'negbinomial') + _ZI
    if expression_family not in families:
        raise NotImplementedError('supported families: '+', '.join(families)+'; mixed NB requires a validated integration backend')
    if nb_size is not None and (expression_family != 'negbinomial' or isinstance(nb_size, bool) or not np.isscalar(nb_size) or not np.isfinite(nb_size) or nb_size <= 0):
        raise ValueError('nb_size must be positive finite and is supported only for negbinomial')
    if expression_family not in _ZI and inflation_formula_str != '~ 1':
        raise ValueError('inflation_formula_str is only applicable to zero-inflated families')
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError('max_iter and tol must be positive')
    a = _prepare(data, False)
    metadata = a.obs.copy(deep=True)
    design = _formula(model_formula_str, metadata, False)
    X = design.to_numpy(dtype=float)
    if np.linalg.matrix_rank(X) != X.shape[1] or len(X) <= X.shape[1]:
        raise ValueError('design must be full rank with positive residual degrees of freedom')
    inflation = _formula(inflation_formula_str, metadata, False) if expression_family in _ZI else None
    if inflation is not None and (np.linalg.matrix_rank(inflation) != inflation.shape[1] or len(X) <= X.shape[1]+inflation.shape[1]+(expression_family == 'zinegbinomial')):
        raise ValueError('inflation design must be full rank with positive residual degrees of freedom')
    likelihood = expression_family in _ZI or (expression_family == 'negbinomial' and nb_size is None)
    count = expression_family in ('quasipoisson', 'poisson', 'negbinomial') + _ZI
    if source is None:
        if not count:
            raise ValueError(f'source=None reads the registered raw counts, which do not suit '
                             f'expression_family={expression_family!r}; pass source explicitly')
        from sctidy.core._sources import COUNTS, resolve_source
        source = resolve_source(a, None, COUNTS)
    use_sf = True if use_size_factors is None else use_size_factors
    if type(use_sf) is not bool:
        raise ValueError('use_size_factors must be bool')
    off = np.zeros(a.n_obs)
    if use_sf:
        sf = a.obs[size_factor_column].to_numpy(dtype=float)
        if not np.isfinite(sf).all() or np.any(sf <= 0):
            raise ValueError('size factors must be positive finite')
        off += np.log(sf)
    if offset is not None:
        if not isinstance(offset, pd.Series) or not offset.index.is_unique or set(offset.index) != set(a.obs_names):
            raise ValueError('offset must be a Series exactly matching barcodes')
        off += offset.loc[a.obs_names].to_numpy(dtype=float)
    if not np.isfinite(off).all():
        raise ValueError('offset must be finite')
    import statsmodels.api as sm
    family = dict(quasipoisson=sm.families.Poisson, poisson=sm.families.Poisson,
                  gaussian=sm.families.Gaussian, binomial=sm.families.Binomial)
    fam = None if likelihood else (sm.families.NegativeBinomial(alpha=1/nb_size) if expression_family == 'negbinomial' else family[expression_family]())
    raw = sparse.csc_matrix(_source_matrix(a, source), dtype=float)
    fits = {}; responses = {}; rows = []; diagnostics = {}
    for j, gene in enumerate(a.var_names):
        y = raw[:, j].toarray().ravel(); reason = None; result = None
        try:
            if not np.isfinite(y).all():
                raise ValueError('nonfinite_response')
            if count and (np.any(y < 0) or np.any(y != np.rint(y))):
                raise ValueError('count_response_requires_nonnegative_integers')
            if count and not np.any(y):
                raise ValueError('all_zero_boundary')
            if expression_family == 'binomial':
                if np.any((y != 0) & (y != 1)):
                    raise ValueError('binomial_requires_Bernoulli_0_1')
                if _separated(X, y, np.ones(len(y))):
                    raise ValueError('complete_or_quasi_separation')
            if likelihood:
                result, diagnostics[gene] = _likelihood_fit(y, X, off, expression_family,
                    None if inflation is None else inflation.to_numpy(), max_iter, tol)
            else:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    result = sm.GLM(y, X, family=fam, offset=off).fit(maxiter=max_iter, tol=tol,
                        scale='X2' if expression_family == 'quasipoisson' else None)
                if not result.converged or any('separation' in str(w.message).lower() for w in caught):
                    raise ValueError('nonconvergence_or_separation')
                if not np.isfinite(result.params).all() or not np.isfinite(result.bse).all() or result.scale <= 0:
                    raise ValueError('nonfinite_fit_or_zero_dispersion')
            if expression_family == 'gaussian' and np.linalg.norm(y-result.fittedvalues) <= np.finfo(float).eps*max(X.shape)*max(1, np.linalg.norm(y)):
                raise ValueError('zero_sigma_boundary')
        except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError) as e:
            reason = str(e); result = None
        fits[gene] = result; responses[gene] = y.copy()
        rows.append(dict(gene_id=gene, status='OK' if result is not None else 'FAIL', reason=reason))
    table = pd.DataFrame(rows).set_index('gene_id', drop=False)
    for c in a.var:
        if c not in table:
            table[c] = a.var[c]
    return dict(table=table, models=fits, responses=responses, design=design,
                design_info=design.design_info, metadata=metadata, offset=pd.Series(off, index=a.obs_names),
                cell_ids=a.obs_names.copy(), feature_metadata=a.var.copy(deep=True),
                family=expression_family, formula=model_formula_str, nb_size=nb_size,
                use_size_factors=use_sf, source=source, schema_version='1.1',
                inflation_design=inflation, inflation_design_info=None if inflation is None else inflation.design_info,
                inflation_formula=inflation_formula_str if inflation is not None else None,
                fit_diagnostics=diagnostics)


@single_threaded
def get_monocle3_coefficient_table(result):
    """Wald z for fixed-dispersion families, t for Gaussian/quasipoisson.

    BH is across valid genes separately for each frozen-design coefficient.

    Parameters
    ----------
    result : required
        Dict returned by ``fit_monocle3_models``.

    Returns
    -------
    DataFrame with ``gene_id``, ``component`` (``count``/``inflation``/``dispersion``), ``term``,
    ``estimate``, ``std_error``, ``statistic``, ``p_value``, ``status``, ``test``, ``df``, ``fdr``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_models import get_monocle3_coefficient_table
    >>> coefficients = get_monocle3_coefficient_table(full_fit)
    """
    rows = []
    for gene, mod in result['models'].items():
        for i, (component, term) in enumerate(_parameter_layout(result)):
            row = dict(gene_id=gene, component=component, term=term, estimate=np.nan, std_error=np.nan,
                       statistic=np.nan, p_value=np.nan, status='FAIL')
            if mod is not None:
                stat = mod.params[i]/mod.bse[i]
                use_t = result['family'] in ('gaussian', 'quasipoisson')
                p = 2*t.sf(abs(stat), mod.df_resid) if use_t else 2*norm.sf(abs(stat))
                # Alpha is constrained: no unconstrained Wald test against zero.
                row.update(estimate=mod.params[i], std_error=mod.bse[i], statistic=stat if component != 'dispersion' else np.nan,
                           p_value=p if component != 'dispersion' else np.nan, status='OK',
                           test=('Wald_t' if use_t else 'Wald_z') if component != 'dispersion' else None,
                           df=len(result['cell_ids'])-len(mod.params))
            rows.append(row)
    return _qvalues(pd.DataFrame(rows), group=['component', 'term'])


@single_threaded
def evaluate_monocle3_fits(result):
    """Deviance/Pearson diagnostics; quasi AIC/log likelihood remain NA.

    Parameters
    ----------
    result : required
        Dict returned by ``fit_monocle3_models``.

    Returns
    -------
    DataFrame with ``gene_id``, ``status``, ``log_likelihood``, ``AIC``, ``deviance``,
    ``pearson_chi2``, ``df_residual``, ``dispersion``, ``n_parameters``, ``alpha``, ``nb_size``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_models import evaluate_monocle3_fits
    >>> fit_evaluation = evaluate_monocle3_fits(full_fit)
    """
    rows = []
    for gene, mod in result['models'].items():
        row = dict(gene_id=gene, status='FAIL', log_likelihood=np.nan, AIC=np.nan,
                   deviance=np.nan, pearson_chi2=np.nan, df_residual=np.nan, dispersion=np.nan,
                   n_parameters=np.nan, alpha=np.nan, nb_size=np.nan)
        if mod is not None:
            k = len(mod.params) + (result['family'] == 'gaussian')
            row.update(status='OK', n_parameters=k, df_residual=len(result['cell_ids'])-k,
                       alpha=np.nan, nb_size=np.nan)
            if _is_likelihood(result):
                row['dispersion'] = 1.
                if result['family'] != 'zipoisson':
                    row.update(alpha=mod.params[-1], nb_size=1/mod.params[-1])
            else:
                row.update(deviance=mod.deviance, pearson_chi2=mod.pearson_chi2, dispersion=mod.scale)
                if result['family'] == 'negbinomial':
                    row.update(alpha=1/result['nb_size'], nb_size=result['nb_size'])
            if result['family'] != 'quasipoisson':
                row.update(log_likelihood=mod.llf, AIC=-2*mod.llf+2*k)
        rows.append(row)
    return pd.DataFrame(rows)


@single_threaded
def compare_monocle3_models(full, reduced):
    """Nested common-response/cohort/offset comparison; quasi/Gaussian use F.

    Interior Poisson, Bernoulli, NB2 and same-inflation ZIP/ZINB use LRT.
    No quasi LRT, cross-family boundary test or changing fixed NB size.

    Parameters
    ----------
    full : required
        ``fit_monocle3_models`` result for the full model.
    reduced : required
        ``fit_monocle3_models`` result for the nested reduced model.

    Returns
    -------
    DataFrame with ``gene_id``, ``status``, ``reason``, ``statistic``, ``df``, ``p_value``,
    ``test`` (``'F'`` or ``'LRT'``), ``n_parameters_full``, ``n_parameters_reduced``, ``fdr``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_models import compare_monocle3_models
    >>> lrt_table = compare_monocle3_models(full_fit, reduced_fit)
    """
    if full['family'] != reduced['family'] or full['nb_size'] != reduced['nb_size']:
        raise ValueError('families and NB size must agree')
    if not full['cell_ids'].equals(reduced['cell_ids']) or not full['offset'].equals(reduced['offset']):
        raise ValueError('comparison requires identical cells/order/offset')
    if list(full['models']) != list(reduced['models']):
        raise ValueError('comparison genes disagree')
    if full['family'] in _ZI:
        if not full['inflation_design'].equals(reduced['inflation_design']):
            raise ValueError('comparison requires identical inflation design; boundary/cross-family LRT unsupported')
    X = full['design'].to_numpy(); Z = reduced['design'].to_numpy()
    df = X.shape[1]-Z.shape[1]
    if df <= 0 or np.linalg.matrix_rank(np.column_stack([X, Z])) != X.shape[1]:
        raise ValueError('reduced design must be a strict nested subspace')
    rows = []
    for gene, mf in full['models'].items():
        if not np.array_equal(full['responses'][gene], reduced['responses'][gene], equal_nan=True):
            raise ValueError('comparison requires identical responses')
        mr = reduced['models'][gene]
        row = dict(gene_id=gene, status='FAIL', reason='failed_fit', statistic=np.nan,
                   df=df, p_value=np.nan, test=None)
        if mf is not None and mr is not None:
            kf = len(mf.params)+(full['family'] == 'gaussian')
            kr = len(mr.params)+(reduced['family'] == 'gaussian')
            if kf-kr != df:
                raise ValueError('fitted parameter counts disagree with nested design df')
            row.update(n_parameters_full=kf, n_parameters_reduced=kr)
            if full['family'] in ('quasipoisson', 'gaussian'):
                delta = mr.deviance-mf.deviance
                stat = delta/df/mf.scale
                p = f.sf(stat, df, mf.df_resid); test = 'F'
            else:
                stat = 2*(mf.llf-mr.llf); p = chi2.sf(stat, df); test = 'LRT'
            if np.isfinite(stat) and stat >= -1e-7:
                row.update(status='OK', reason=None, statistic=max(0., stat), p_value=p, test=test)
            else:
                row['reason'] = 'invalid_nested_statistic'
        rows.append(row)
    return _qvalues(pd.DataFrame(rows))


@single_threaded
def predict_monocle3_models(result, newdata=None, *, offset=None, response_type='response'):
    """Frozen Patsy design, including categorical levels and spline knots.

    New data requires an explicit TOTAL linear predictor offset (including SF),
    even for zero offsets; training predictions reuse the stored total offset.
    Returns cells x genes, failed genes NA. No refitting or auto-saving.

    Parameters
    ----------
    result : required
        Dict returned by ``fit_monocle3_models``.
    newdata : default None
        Optional uniquely indexed DataFrame of covariates; ``None`` predicts for the training cells
        with the stored total offset.
    offset : default None
        Required with ``newdata``: Series indexed like ``newdata`` giving the total
        linear-predictor offset (including size factors). Must be ``None`` without ``newdata``.
    response_type : default 'response'
        ``'response'`` (marginal mean), ``'link'`` (count linear predictor), ``'count'``
        (conditional count mean), ``'zero'`` (total zero probability) or ``'inflation'``
        (structural-zero probability); the last two need a zero-inflated family.

    Returns
    -------
    DataFrame of predictions, cells (rows) by genes (columns).

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_models import predict_monocle3_models
    >>> predicted = predict_monocle3_models(full_fit, response_type='response')
    """
    if response_type not in ('response', 'link', 'count', 'zero', 'inflation'):
        raise ValueError('response_type must be response, link, count, zero or inflation')
    if response_type in ('zero', 'inflation') and result['family'] not in _ZI:
        raise ValueError('zero/inflation predictions require a zero-inflated family')
    if newdata is None:
        design = result['design']; off = result['offset'].to_numpy(); index = result['cell_ids']
        if offset is not None:
            raise ValueError('training predictions reuse stored offset')
    else:
        if not isinstance(newdata, pd.DataFrame) or not newdata.index.is_unique:
            raise ValueError('newdata requires unique indexed DataFrame')
        design = patsy.build_design_matrices([result['design_info']], newdata, NA_action='raise')[0]
        index = newdata.index
        if not isinstance(offset, pd.Series) or not offset.index.is_unique or set(offset.index) != set(index):
            raise ValueError('newdata requires explicit indexed total offset')
        off = offset.loc[index].to_numpy(dtype=float)
    X = np.asarray(design, dtype=float)
    if not np.isfinite(X).all() or not np.isfinite(off).all():
        raise ValueError('nonfinite prediction design/offset')
    inflation = None
    if result['family'] in _ZI:
        inflation = (np.asarray(result['inflation_design']) if newdata is None else
                     np.asarray(patsy.build_design_matrices([result['inflation_design_info']], newdata, NA_action='raise')[0]))
        if not np.isfinite(inflation).all():
            raise ValueError('nonfinite inflation prediction design')
    pred = {}
    for gene, mod in result['models'].items():
        if mod is None:
            pred[gene] = np.full(len(index), np.nan)
        else:
            q = 0 if inflation is None else inflation.shape[1]
            eta = X@mod.params[q:q+X.shape[1]]+off
            if _is_likelihood(result):
                mu = np.exp(eta)
                pi = 0. if inflation is None else expit(inflation@mod.params[:q])
                if response_type == 'link':
                    value = eta  # conditional count link, not log marginal mean
                elif response_type == 'inflation':
                    value = pi
                elif response_type == 'zero':
                    p0 = (np.exp(-mu) if result['family'] == 'zipoisson' else
                          np.exp(-np.log1p(mod.params[-1]*mu)/mod.params[-1]))
                    value = pi+(1-pi)*p0
                else:
                    value = mu if response_type == 'count' else (1-pi)*mu
                pred[gene] = value
            else:
                pred[gene] = eta if response_type == 'link' else mod.family.link.inverse(eta)
    return pd.DataFrame(pred, index=index)
