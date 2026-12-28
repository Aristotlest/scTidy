"""Cell-weighted continuous-score OLS with biological donor-cluster inference.

Conditional on supplied pseudotime; not a trajectory-uncertainty model, count
likelihood, patient-balanced regression, causal model, or general GLMM.
"""
from __future__ import annotations

import numbers

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import f, t
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from sctidy.trajectory.monocle2_smooth import NaturalSplineBasis
from sctidy.core.single_cell import _ids, _select, _validate_invert
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core._artifacts import resolve_pseudotime_column

__all__ = ['trajectory_sample_statistics']


def _positive_int(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _labels(series, name):
    if series.isna().any() or any(not isinstance(v, str) or not v.strip() for v in series):
        raise ValueError(f'{name} requires nonmissing nonblank string labels')


def _input(data, metadata, source, features, *, invert):
    # Access source without copying or densifying the full matrix.
    if isinstance(data, pd.DataFrame):
        if source != 'table':
            raise ValueError("DataFrame requires source='table' (cells x features)")
        matrix, cells, axis = data, _ids(data.index, 'cells'), _ids(data.columns, 'features')
        if metadata is None:
            raise ValueError('table input requires explicit indexed metadata')
    else:
        from anndata import AnnData
        a = data if isinstance(data, AnnData) else getattr(data, 'adata', None)
        if not isinstance(a, AnnData) or a.isbacked:
            raise ValueError('expected in-memory AnnData, sctidy_object or DataFrame')
        cells = _ids(a.obs_names, 'cells')
        if source == 'X':
            matrix, axis = a.X, a.var_names
        elif source == 'raw' and a.raw is not None:
            matrix, axis = a.raw.X, a.raw.var_names
        elif isinstance(source, str) and source.startswith('layer:') and source[6:] in a.layers:
            matrix, axis = a.layers[source[6:]], a.var_names
        else:
            raise ValueError('source must explicitly select X, raw or layer:<name>')
        axis = _ids(axis, 'source features')
        metadata = a.obs if metadata is None else metadata
    if not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique:
        raise ValueError('metadata must be a DataFrame with unique columns')
    if set(_ids(metadata.index, 'metadata cells')) != set(cells):
        raise ValueError('metadata index must exactly match source cell IDs')
    _validate_invert(invert, features)
    if invert:
        chosen = axis[_select(axis, features, 'selected features', invert=True)]
    else:
        chosen = axis if features is None else _ids(features, 'selected features')
    if not len(chosen) or not chosen.isin(axis).all():
        raise ValueError('selected features must be nonempty exact source IDs')
    if not (isinstance(matrix, (pd.DataFrame, np.ndarray)) or sparse.issparse(matrix)):
        raise ValueError('lazy or unsupported expression storage; materialize explicitly')
    return matrix, cells, axis.get_indexer(chosen), chosen, metadata.loc[cells].copy()


def _support(meta, basis, branch, donor, df, min_cells):
    rows = []
    labels = ['all'] if branch is None else list(pd.unique(meta[branch]))
    for level in labels:
        group = meta if branch is None else meta.loc[meta[branch] == level]
        for label, subset in group.groupby(donor, sort=False, observed=True):
            x = basis.transform(subset['__pt'].to_numpy())
            rank = np.linalg.matrix_rank(np.c_[np.ones(len(x)), x]) if len(x) else 0
            rows.append(dict(branch=level, donor_id=label, n_cells=len(subset),
                n_samples=subset['__sample'].nunique(), n_pt=subset['__pt'].nunique(),
                pt_min=subset['__pt'].min(), pt_max=subset['__pt'].max(), spline_rank=rank,
                eligible=len(subset) >= min_cells and rank == df+1))
    return pd.DataFrame(rows)


@sctidy_io
@single_threaded
def trajectory_sample_statistics(data, metadata=None, *, source=None, response_scale,
        pseudotime_column=None, donor_column, sample_column=None, features=None,
        numeric_covariates=(), categorical_covariates=(), branch_column=None,
        branches=None, group_column=None, group_value=None, spline_df=3,
        min_donors=6, min_cells=20, min_cells_per_donor=5,
        exploratory=False, max_dense_bytes=67108864, invert=False):
    """Return one dict of statistics, coefficients, designs, support and covariance.

    Tables are cells x features. AnnData source is explicit X/layer:<key>/raw.
    response_scale must be 'continuous_expression' or 'continuous_score'; this is
    a caller declaration, not automated evidence that the scale is appropriate.
    Metadata NA/inf fails globally; response NA is removed feature-locally and
    rechecked (inf fails that feature). Zeros are valid. No formula evaluation,
    transforms, pseudotime averaging, mutation, implicit IO or prediction API.
    See docs/TRAJECTORY_SAMPLE_STATISTICS.md for exact tests and support rules.

    Parameters
    ----------
    data : required
        In-memory AnnData, ``sctidy_object``, or cells x features DataFrame.
    metadata : default None
        Cell metadata DataFrame indexed by exactly the same cell IDs (reordered by ID); required
        for DataFrame input. ``None`` uses ``obs``.
    source : default None
        ``'X'``, ``'raw'`` (own feature axis) or ``'layer:<name>'`` for AnnData; ``'table'`` for
        DataFrame input. ``None`` picks the one source registered as natural-log1p normalized in
        ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``); among several
        the object default (``set_default_source``) chooses, otherwise it raises, as it does when
        there is none. For DataFrame input ``None`` means ``'table'``.
    response_scale : required
        Caller declaration: ``'continuous_expression'`` or ``'continuous_score'``; raw counts are
        not supported or transformed.
    pseudotime_column : default None
        Finite numeric metadata column of per-cell pseudotime. ``None`` uses the pseudotime column
        recorded on an AnnData/``sctidy_object`` (``uns['sctidy']['defaults']['pseudotime']``,
        written by ``run_dpt``, ``run_slingshot``,
        ``order_monocle3_cells``/``run_monocle3_trajectory`` and
        ``add_monocle2_trajectory_to_anndata``) and raises when none is recorded or the column is
        gone; DataFrame input needs it explicitly.
    donor_column : required
        Metadata column of biological donor IDs (nonblank strings); the cluster unit for inference.
    sample_column : default None
        Metadata column of sample IDs (nonblank strings); each sample must map to exactly one
        donor. ``None`` uses the default sample column (``uns['sctidy']['defaults']['sample']``,
        set by ``set_default_sample`` or on reading), else the only one of ``sample_id``,
        ``sample``, ``orig.ident``, ``orig_ident`` in ``obs``; it raises when there is none or
        several. With ``metadata``, its columns are searched instead.
    features : default None
        Exact feature IDs to test, in order; ``None`` uses all source features.
    numeric_covariates : default ()
        Finite numeric metadata columns added as additive terms.
    categorical_covariates : default ()
        String metadata columns added as treatment-coded terms (sorted levels, first is reference);
        each level needs at least two donors.
    branch_column : default None
        Metadata column of branch labels; requires ``branches``. Adds branch main effects and
        spline-by-branch interactions.
    branches : default None
        Ordered list of at least two branch labels (first is reference); cells in other branches
        are excluded.
    group_column : default None
        Metadata column used to restrict the analysis to one group; must be given together with
        ``group_value``.
    group_value : default None
        Value of ``group_column`` selecting the cells analysed.
    spline_df : default 3
        Degrees of freedom of the natural cubic spline basis (quantile knots, built once on the
        selected cells); integer >= 1.
    min_donors : default 6
        Minimum number of donors (and of eligible donors per branch); integer >= 3.
    min_cells : default 20
        Minimum cells per feature after NA removal; integer >= 1.
    min_cells_per_donor : default 5
        Minimum cells per donor (per branch) for a donor to be eligible; the effective value is
        ``max(min_cells_per_donor, spline_df + 2)``.
    exploratory : default False
        Bool; ``True`` returns descriptive coefficients (including single-donor fits) with all
        p/q/SE/CI NA and no covariance.
    max_dense_bytes : default 67108864
        Upper bound on the estimated dense workspace; exceeding it raises ``MemoryError``.
    invert : default False
        Keep the complement of each supplied selection in original order: ``features`` on the
        source feature axis (columns for a DataFrame). Empty lists and all-false masks keep all;
        repeated exclusions count once. Selecting an entire axis or supplying no selection raises
        ``ValueError``.

    Returns
    -------
    dict with ``statistics`` (per feature and term: status, reason, cell/donor/sample counts,
    ranks, df, ``f_statistic``, ``p_value``, leverage, ``fdr`` (BH within each term)),
    ``coefficients``, ``design``, ``contrasts``, ``donor_support``, ``covariance``,
    ``feature_cells``, ``metadata``, ``parameters``. Terms are ``trend``, and with branches
    ``branch_interaction`` and ``branch_trend:<level>``.

    Examples
    --------
    >>> from sctidy.trajectory.sample_statistics import trajectory_sample_statistics
    >>> sample_stats = trajectory_sample_statistics(adata, source='layer:lognorm', response_scale='continuous_expression', pseudotime_column='Pseudotime', donor_column='donor', sample_column='sample', features=['GATA1', 'MPO'])
    """
    if response_scale not in ('continuous_expression', 'continuous_score'):
        raise ValueError('declare a suitable continuous scale; counts are not supported or transformed')
    for name, value, lower in [('spline_df', spline_df, 1), ('min_donors', min_donors, 3),
            ('min_cells', min_cells, 1), ('min_cells_per_donor', min_cells_per_donor, 1),
            ('max_dense_bytes', max_dense_bytes, 1)]:
        _positive_int(value, name, lower)
    if type(exploratory) is not bool:
        raise ValueError('exploratory must be bool')
    if isinstance(data, pd.DataFrame) and pseudotime_column is None:
        raise ValueError('trajectory_sample_statistics: DataFrame input requires pseudotime_column '
                         'explicitly; None reads the column recorded on an AnnData/sctidy_object')
    pseudotime_column = resolve_pseudotime_column(data, pseudotime_column,
                                                  caller='trajectory_sample_statistics')
    if source is None:
        from sctidy.core._sources import LOG1P, resolve_source
        source = 'table' if isinstance(data, pd.DataFrame) else resolve_source(data, None, LOG1P)
    matrix, cells, positions, feature_ids, meta = _input(data, metadata, source, features, invert=invert)
    from sctidy.core._idents import resolve_sample_column
    sample_column = resolve_sample_column(data if metadata is None else metadata, sample_column,
                                          caller='trajectory_sample_statistics')
    numeric = _ids(numeric_covariates, 'numeric covariates').tolist()
    categorical = _ids(categorical_covariates, 'categorical covariates').tolist()
    roles = [pseudotime_column, donor_column, sample_column] + numeric + categorical
    if branch_column is not None:
        roles.append(branch_column)
    if any(not isinstance(c, str) or c not in meta for c in roles) or len(set(roles)) != len(roles):
        raise ValueError('explicit distinct metadata columns are required for all roles')
    if any(c.startswith('__') for c in meta.columns if isinstance(c, str)):
        raise ValueError('metadata names starting __ are reserved')
    if (group_column is None) != (group_value is None):
        raise ValueError('group_column and group_value must be supplied together')
    selected = np.ones(len(meta), dtype=bool)
    if group_column is not None:
        if group_column not in meta or meta[group_column].isna().any():
            raise ValueError('group column absent or missing')
        selected &= meta[group_column].eq(group_value).to_numpy()
    levels = None
    if branch_column is None and branches is not None:
        raise ValueError('branches requires branch_column')
    if branch_column is not None:
        if branches is None:
            raise ValueError('explicit ordered branches required; first is reference')
        levels = _ids(branches, 'branches').tolist()
        if len(levels) < 2:
            raise ValueError('branch comparison requires at least two branches')
        _labels(meta[branch_column], branch_column)
        selected &= meta[branch_column].isin(levels).to_numpy()
    row_positions = np.flatnonzero(selected)
    meta = meta.loc[selected].copy()
    if not len(meta):
        raise ValueError('restriction selects no cells')
    if levels is not None and set(levels) != set(meta[branch_column]):
        raise ValueError('requested branch absent after restriction')
    for c in [donor_column, sample_column] + categorical:
        _labels(meta[c], c)
    if meta.groupby(sample_column, observed=True)[donor_column].nunique().max() != 1:
        raise ValueError('each sample ID must map to exactly one biological donor')
    for c in [pseudotime_column] + numeric:
        if (not pd.api.types.is_numeric_dtype(meta[c]) or pd.api.types.is_bool_dtype(meta[c])
                or not np.isfinite(meta[c].to_numpy(dtype=float)).all()):
            raise ValueError(f'{c} must be finite numeric, without missing metadata')
    # Budget before basis allocation and before any dense response conversion.
    n = len(meta)
    cat_levels = {c: sorted(pd.unique(meta[c])) for c in categorical}
    p = 1+spline_df+sum(len(v)-1 for v in cat_levels.values())+len(numeric)
    if levels:
        p += (len(levels)-1)*(spline_df+1)
    estimate = 8*(n*(p+4)+len(feature_ids)*(p*p+6*p)+p*p*4)
    if estimate > max_dense_bytes:
        raise MemoryError(f'dense workspace estimate {estimate} exceeds max_dense_bytes')
    meta['__pt'] = meta[pseudotime_column].astype(float)
    meta['__sample'] = meta[sample_column]
    basis = NaturalSplineBasis(meta['__pt'].to_numpy(), df=spline_df)
    spline = basis.transform(meta['__pt'].to_numpy())
    columns = ['Intercept'] + [f'pt[{j}]' for j in range(spline_df)]
    arrays = [np.ones((n, 1)), spline]
    terms = {'trend': list(range(1, 1+spline_df))}
    for c in numeric:
        columns.append(f'numeric:{c}'); arrays.append(meta[c].to_numpy(dtype=float)[:, None])
    for c, values in cat_levels.items():
        for level in values[1:]:
            columns.append(f'categorical:{c}[{level}]'); arrays.append((meta[c] == level).to_numpy(dtype=float)[:, None])
    if levels:
        for level in levels[1:]:
            b = (meta[branch_column] == level).to_numpy(dtype=float)[:, None]
            columns.append(f'branch[{level}]'); arrays.append(b)
        interaction = []
        for level in levels[1:]:
            b = (meta[branch_column] == level).to_numpy(dtype=float)[:, None]
            interaction.extend(range(len(columns), len(columns)+spline_df))
            columns.extend([f'pt[{j}]:branch[{level}]' for j in range(spline_df)])
            arrays.append(spline*b)
        terms['branch_interaction'] = interaction
        for level in levels:
            terms[f'branch_trend:{level}'] = list(range(spline_df))  # contrasts constructed below
    X = np.column_stack(arrays)
    contrasts = {name: np.eye(p)[indices] for name, indices in terms.items() if not name.startswith('branch_trend:')}
    if levels:
        for i, level in enumerate(levels):
            R = np.eye(p)[terms['trend']].copy()
            if i:
                R += np.eye(p)[terms['branch_interaction'][(i-1)*spline_df:i*spline_df]]
            contrasts[f'branch_trend:{level}'] = R
    design = pd.DataFrame(X, index=meta.index, columns=columns)
    stats_rows, coef_rows, supports = [], [], []
    covariances, masks = {}, {}
    # Sparse column slicing stays sparse and converts one selected gene only.
    if sparse.issparse(matrix):
        matrix = matrix.tocsc(copy=False)
    for feature, pos in zip(feature_ids, positions):
        raw = matrix.iloc[row_positions, pos].to_numpy() if isinstance(matrix, pd.DataFrame) else matrix[row_positions, pos]
        if sparse.issparse(raw):
            raw = raw.toarray().ravel()
        raw = np.asarray(raw).ravel()
        if raw.dtype.kind not in 'iuf':
            raise ValueError('selected response must have real nonboolean numeric dtype')
        valid = ~np.isnan(raw)
        local = meta.loc[valid]
        x, y = X[valid], raw[valid].astype(float)
        masks[feature] = local.index.copy()
        support = _support(local, basis, branch_column, donor_column, spline_df, max(min_cells_per_donor, spline_df+2))
        support.insert(0, 'feature_id', feature); supports.append(support)
        g = local[donor_column].nunique()
        rank = int(np.linalg.matrix_rank(x)) if len(x) else 0
        reason = None
        if not np.isfinite(y).all(): reason = 'nonfinite_response'
        elif len(y) < min_cells or len(y) <= p: reason = 'insufficient_cells_or_residual_df'
        elif rank != p: reason = 'rank_deficient_design'
        elif np.ptp(y) == 0: reason = 'constant_response'
        max_leverage = np.nan; max_cluster_leverage = np.nan
        fit = None; covariance = None
        if reason is None:
            fit = sm.OLS(y, x).fit()
            q = np.linalg.qr(x, mode='reduced')[0]
            max_leverage = float(np.max(np.sum(q*q, axis=1)))
            max_cluster_leverage = max(float(np.linalg.eigvalsh(q[local[donor_column].eq(d).to_numpy()].T @ q[local[donor_column].eq(d).to_numpy()])[-1]) for d in pd.unique(local[donor_column]))
            if max_leverage >= 1-1e-8 or max_cluster_leverage >= 1-1e-8:
                reason = 'unit_cell_or_cluster_leverage'
            elif np.linalg.norm(fit.resid) <= 1e-10*max(np.linalg.norm(y-y.mean()), np.finfo(float).tiny):
                reason = 'deterministic_response'
            elif g < min_donors:
                reason = 'insufficient_donors'
            elif support.empty or (support.groupby('branch', observed=True).eligible.sum().reindex(levels if levels else ['all'], fill_value=0) < min_donors).any():
                reason = 'insufficient_donor_pseudotime_support'
            else:
                if levels:
                    ranges = local.groupby(branch_column, observed=True)['__pt'].agg(['min', 'max'])
                    lower, upper = ranges['min'].max(), ranges['max'].min()
                    shared = local.loc[local['__pt'].between(lower, upper)]
                    shared_support = _support(shared, basis, branch_column, donor_column, spline_df, max(min_cells_per_donor, spline_df+2))
                    if shared_support.empty or (shared_support.groupby('branch', observed=True).eligible.sum().reindex(levels, fill_value=0) < min_donors).any():
                        reason = 'insufficient_shared_branch_pseudotime_support'
                for c in categorical:
                    if any(local.loc[local[c] == v, donor_column].nunique() < 2 for v in cat_levels[c]):
                        reason = 'unreplicated_covariate_level'
            if reason is None and not exploratory:
                robust = fit.get_robustcov_results(cov_type='cluster', groups=local[donor_column].to_numpy(), use_correction=True, df_correction=True, use_t=True)
                covariance = robust.cov_params()
                covariances[feature] = pd.DataFrame(covariance, index=columns, columns=columns)
        if g == 1 and not exploratory:
            fit = None  # Single-donor coefficients require explicit opt-in.
        for name, R in contrasts.items():
            status = 'NA'; why = reason; statistic = probability = np.nan
            r = len(R); covariance_rank = 0
            if exploratory and fit is not None:
                status, why = 'exploratory', reason or 'explicit_exploratory'
            elif reason is None:
                V = R@covariance@R.T
                eig = np.linalg.eigvalsh(V)
                covariance_rank = int(np.sum(eig > max(float(np.max(np.abs(eig))), np.finfo(float).tiny)*1e-10))
                # Do not invert a singular tested subspace or let tiny roundoff
                # uncertainty manufacture a significant result.
                scale = float(np.var(y))*float(np.linalg.norm(R@fit.normalized_cov_params@R.T, 2))
                if g <= r or covariance_rank != r or eig[0] <= max(scale*1e-12, np.finfo(float).tiny):
                    why = 'singular_or_insufficient_cluster_test'
                else:
                    b = R@fit.params
                    statistic = float(b@np.linalg.solve(V, b)/r)
                    probability = float(f.sf(statistic, r, g-1))
                    status, why = 'OK', None
            stats_rows.append(dict(feature_id=feature, term=name, status=status, reason=why,
                n_cells=len(y), n_missing=int((~valid).sum()), n_donors=g,
                n_samples=local[sample_column].nunique(), design_rank=rank, residual_df=len(y)-rank,
                df_num=r, df_denom=g-1, covariance_rank=covariance_rank,
                f_statistic=statistic, p_value=probability, max_cell_leverage=max_leverage,
                max_cluster_leverage=max_cluster_leverage))
        for j, column in enumerate(columns):
            se = lo = hi = probability = np.nan
            coefficient_floor = np.inf if fit is None else np.var(y)*fit.normalized_cov_params[j, j]*1e-12
            if covariance is not None and covariance[j, j] > max(coefficient_floor, np.finfo(float).tiny):
                se = np.sqrt(covariance[j, j]); critical = t.ppf(.975, g-1)
                lo, hi = fit.params[j]-critical*se, fit.params[j]+critical*se
                probability = 2*t.sf(abs(fit.params[j]/se), g-1)
            coef_rows.append(dict(feature_id=feature, coefficient=column,
                estimate=np.nan if fit is None else fit.params[j], se=se,
                ci_low=lo, ci_high=hi, p_value=probability, df=g-1,
                status='exploratory' if exploratory and fit is not None else ('OK' if covariance is not None else 'NA')))
    statistics = pd.DataFrame(stats_rows)
    statistics['fdr'] = np.nan
    for term, block in statistics.groupby('term', sort=False):
        idx = block.index[block.status.eq('OK') & block.p_value.notna()]
        if len(idx):
            statistics.loc[idx, 'fdr'] = multipletests(statistics.loc[idx, 'p_value'], method='fdr_bh')[1]
    return dict(statistics=statistics, coefficients=pd.DataFrame(coef_rows), design=design,
        contrasts={name: pd.DataFrame(R, columns=columns) for name, R in contrasts.items()},
        donor_support=pd.concat(supports, ignore_index=True), covariance=covariances,
        feature_cells=masks, metadata=meta.drop(columns=['__pt', '__sample']),
        parameters=dict(source=source, response_scale=response_scale, spline=basis.parameters(),
            categorical_levels=cat_levels, branches=levels, donor_column=donor_column,
            sample_column=sample_column, numeric_covariates=numeric,
            categorical_covariates=categorical, pseudotime_column=pseudotime_column,
            group_column=group_column, group_value=group_value,
            min_donors=min_donors, min_cells=min_cells,
            min_cells_per_donor=max(min_cells_per_donor, spline_df+2), exploratory=exploratory,
            estimand='cell-weighted conditional Gaussian OLS; reference-branch trend if branches supplied',
            inference='CR1 G/(G-1)*(N-1)/(N-P); coefficient t(G-1); joint F(r,G-1)',
            bh_family='evaluable features separately for each named joint term; coefficients unadjusted',
            uncertainty='conditional on supplied estimated pseudotime; no trajectory uncertainty',
            memory_estimate_bytes=estimate))
