"""Sample-level arcsin-sqrt proportion regression, not full propeller."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from sctidy.core._pseudobulk import _RESERVED
from sctidy.stats.sample_analysis import summarize_composition
from sctidy._utils.checks import _bool_flag, _column, _strings
from sctidy._utils._leave_one_out import _audit, _design_signature, _RefitUnavailable, _unit_refits
from sctidy.core.single_cell import _input_table, _ids
from sctidy._utils.tidy_table import _metadata_columns as _columns
from sctidy.core._threads import single_threaded
from sctidy.core._idents import resolve_groupby


@single_threaded
def run_sample_differential_abundance(data, *, sample_column=None, groupby=None, samples,
                                      condition, biological_unit, reference, contrast,
                                      pair_column=None, categorical_covariates=None,
                                      numeric_covariates=None, groups=None,
                                      denominator='all', missing='error', alpha=0.05,
                                      leave_one_out=False):
    """OLS(arcsin(sqrt(p))) with HC3, t inference, contrast minus reference.

    Exactly two observed conditions; no implicit subsetting of conditions. Each
    independent subject has one sample, or exactly one sample in each condition
    with pair_column declaring the same subject partition as biological_unit.
    Empty denominators are recorded in attrs; incomplete pairs always raise.
    Optional whole-unit deletion refits reuse the original sample proportions.
    See docs/SAMPLE_DIFFERENTIAL_ABUNDANCE.md for scientific limits.

    Parameters
    ----------
    data : required
        Native AnnData of cells.
    sample_column : default None
        ``obs`` column of sample IDs. ``None`` uses the default sample column
        (``uns['sctidy']['defaults']['sample']``, set by ``set_default_sample`` or on reading),
        else the only one of ``sample_id``, ``sample``, ``orig.ident``, ``orig_ident`` in ``obs``;
        it raises when there is none or several.
    groupby : default None
        ``obs`` column of group labels (e.g. cell types). ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    samples : required
        Sample-level DataFrame with a ``sample_id`` column and the condition, unit, pair and
        covariate columns; reserved output column names are rejected.
    condition : required
        Column of nonempty string conditions; observed values must be exactly ``reference`` and
        ``contrast``.
    biological_unit : required
        Column of biological unit (subject) IDs; without ``pair_column``, units must not repeat and
        each condition needs at least 2.
    reference : required
        Reference condition label.
    contrast : required
        Contrast condition label (distinct from ``reference``).
    pair_column : default None
        Optional column declaring pairs (same partition as ``biological_unit``); each pair must
        have exactly one sample per condition (at least 2 pairs) and enters as a fixed effect.
    categorical_covariates : default None
        List of string covariate columns, treatment-coded with sorted first level as baseline.
    numeric_covariates : default None
        List of finite real numeric covariate columns.
    groups : default None
        Optional list of groups to test; ``None`` uses all.
    denominator : default 'all'
        ``'all'`` or ``'labeled'`` proportion denominator, as in ``summarize_composition``.
    missing : default 'error'
        ``'error'`` or ``'drop'`` handling of missing group labels, as in
        ``summarize_composition``.
    alpha : default 0.05
        Real in (0, 1) for the confidence interval level.
    leave_one_out : default False
        Refit after omitting each included ``biological_unit``, removing both samples of a pair
        together. Reuse sample proportions and rebuild the design and HC3 uncertainty.

    Returns
    -------
    DataFrame with one row per group: ``group``, ``reference``, ``contrast``,
    ``mean_proportion_reference``, ``mean_proportion_contrast``, ``raw_proportion_difference``,
    ``coefficient``, ``standard_error``, ``ci_low``, ``ci_high``, ``p_value``, ``fdr``, ``status``
    (``'ok'``, ``'constant_proportion'``, ``'zero_residual_variance'``,
    ``'unestimable_uncertainty'``), ``n_samples``, ``n_biological_units``, ``residual_df``; design
    and exclusion metadata in ``attrs['analysis']``. With ``leave_one_out=True``, return a dict
    with this table under ``result`` and a ``leave_one_out`` table of full and reduced
    coefficients, change, status and a nullable sign reversal flag per group and omitted unit.

    Examples
    --------
    >>> from sctidy.stats.sample_differential_abundance import run_sample_differential_abundance
    >>> da_table = run_sample_differential_abundance(adata, sample_column='sample', groupby='celltype', samples=sample_table, condition='condition', biological_unit='donor', reference='control', contrast='treated')
    """
    from sctidy.core._idents import resolve_sample_column
    sample_column = resolve_sample_column(data, sample_column, caller='run_sample_differential_abundance')
    groupby = resolve_groupby(data, groupby, caller='run_sample_differential_abundance')
    leave_one_out = _bool_flag(leave_one_out, 'leave_one_out')
    frame = _input_table(samples).reset_index(drop=True)
    _columns(frame)
    reserved = _RESERVED | {'coefficient', 'standard_error', 'ci_low', 'ci_high', 'p_value', 'fdr', 'status'}
    if set(frame.columns) & reserved:
        raise ValueError('sample metadata collide with reserved output columns')
    _ids(_column(frame, 'sample_id'), 'sample_id')
    cats = [] if categorical_covariates is None else _ids(categorical_covariates, 'categorical_covariates').tolist()
    nums = [] if numeric_covariates is None else _ids(numeric_covariates, 'numeric_covariates').tolist()
    for name in [condition, biological_unit] + ([] if pair_column is None else [pair_column]):
        _strings(_column(frame, name), name)
    for value in [reference, contrast]:
        if not isinstance(value, str) or not value.strip():
            raise ValueError('reference and contrast must be nonempty strings')
    if reference == contrast or set(frame[condition]) != {reference, contrast}:
        raise ValueError('observed conditions must be exactly distinct reference and contrast')
    if (condition in {'sample_id', biological_unit, pair_column}
            or (pair_column is not None and pair_column == 'sample_id')):
        raise ValueError('condition/sample/unit/pair roles conflict')
    if (set(cats) & set(nums) or set(cats + nums) & {'sample_id', condition, biological_unit, pair_column}):
        raise ValueError('covariates conflict with ID/condition/unit/pair roles')
    if (isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, (int, float, np.number))
            or np.iscomplexobj(alpha) or not np.isfinite(alpha) or not 0 < alpha < 1):
        raise ValueError('alpha must be a finite real in (0, 1)')
    for name in cats:
        _strings(_column(frame, name), name)
    for name in nums:
        col = _column(frame, name)
        if (not pd.api.types.is_numeric_dtype(col.dtype) or pd.api.types.is_bool_dtype(col.dtype)
                or pd.api.types.is_complex_dtype(col.dtype) or col.isna().any()
                or not np.isfinite(col.to_numpy(dtype=float)).all()):
            raise ValueError(f'{name} must contain finite real non-bool numeric values')

    def validate_units(f):
        if pair_column is None:
            if f[biological_unit].duplicated().any():
                raise ValueError('repeated biological units/technical libraries require explicit pairing; no merging')
            if any((f[condition] == level).sum() < 2 for level in [reference, contrast]):
                raise _RefitUnavailable('insufficient_units', 'at least 2 independent biological units per condition required')
        else:
            mapping = f.groupby(biological_unit, observed=True)[pair_column].nunique()
            reverse = f.groupby(pair_column, observed=True)[biological_unit].nunique()
            if not mapping.eq(1).all() or not reverse.eq(1).all():
                raise ValueError('pair and biological unit must declare the same subject partition')
            if f.duplicated([pair_column, condition]).any():
                raise ValueError('technical replicates/multiple observations per pair-condition unsupported')
            sizes = f.groupby(pair_column, observed=True).size()
            if not sizes.eq(2).all():
                raise ValueError('incomplete pairs: no automatic dropping or merging')
            if len(sizes) < 2:
                raise _RefitUnavailable('insufficient_units', 'at least 2 independent complete pairs required')

    validate_units(frame)
    # Reuse the existing all/labeled denominator contract on the full cell input.
    support = summarize_composition(data, sample_column=sample_column, groupby=groupby,
                                    samples=frame[['sample_id']], groups=groups,
                                    denominator=denominator, missing=missing)
    if support.empty:
        raise ValueError('at least one declared group required')
    chosen = list(pd.unique(support.group))
    empty = support.loc[support.denominator_n == 0, 'sample_id'].drop_duplicates().tolist()
    excluded = [{'sample_id': s, 'reason': 'empty_denominator'} for s in empty]
    frame = frame.loc[~frame.sample_id.isin(empty)].sort_values('sample_id').reset_index(drop=True)
    validate_units(frame)
    proportions = support.pivot(index='sample_id', columns='group', values='proportion')
    aligned = proportions.loc[frame.sample_id, chosen].to_numpy(dtype=float)

    def fit(keep):
        subset = frame.loc[keep].reset_index(drop=True)
        validate_units(subset)
        return _abundance_fit(subset, aligned[keep], **settings)

    settings = dict(chosen=chosen, condition=condition, biological_unit=biological_unit,
                    pair_column=pair_column, cats=cats, nums=nums, reference=reference,
                    contrast=contrast, alpha=alpha, denominator=denominator, missing=missing,
                    excluded=excluded)
    result = _abundance_fit(frame, aligned, **settings)
    if not leave_one_out:
        return result
    out = _unit_refits(result, frame[biological_unit].to_numpy(), biological_unit,
                       'group', 'coefficient', fit)
    _audit(out['leave_one_out'], 'run_sample_differential_abundance', source='obs',
           parameters=dict(sample_column=sample_column, groupby=groupby, condition=condition,
                           reference=reference, contrast=contrast, pair_column=pair_column,
                           categorical_covariates=cats, numeric_covariates=nums, groups=chosen,
                           alpha=alpha, denominator=denominator, missing=missing),
           support=dict(n_samples=len(frame), n_groups=len(chosen),
                        design=_design_signature(frame, biological_unit, condition, cats + nums)),
           exclusions=excluded,
           limitation='Transformed proportions relative to the chosen denominator. HC3 uncertainty.')
    return out


def _abundance_fit(frame, aligned, *, chosen, condition, biological_unit, pair_column,
                   cats, nums, reference, contrast, alpha, denominator, missing, excluded):
    # Position-based names avoid formula injection and user/dummy-name collisions.
    columns = [np.ones(len(frame)), (frame[condition] == contrast).to_numpy(dtype=float)]
    labels = ['intercept', 'contrast_minus_reference']
    coding = {}
    for name in cats + ([] if pair_column is None else [pair_column]):
        levels = sorted(pd.unique(frame[name]))
        coding[name] = levels
        for level in levels[1:]:
            columns.append((frame[name] == level).to_numpy(dtype=float))
            labels.append(f'x{len(labels)}')
    for name in nums:
        columns.append(frame[name].to_numpy(dtype=float))
        labels.append(f'x{len(labels)}')
    design = np.column_stack(columns)
    rank = int(np.linalg.matrix_rank(design))
    residual_df = len(frame) - rank
    if rank != design.shape[1]:
        raise _RefitUnavailable('rank_deficient', 'rank deficient/confounded design; contrast not certified estimable')
    if residual_df <= 0:
        raise _RefitUnavailable('no_residual_df', 'saturated design: residual df must be positive')
    leverage = np.sum(design * np.linalg.pinv(design).T, axis=1)
    if np.any(1 - leverage <= 1e-10):
        raise _RefitUnavailable('unit_leverage', 'unit leverage: HC3 uncertainty undefined')
    rows = []
    mask = (frame[condition] == contrast).to_numpy()
    n_units = frame[biological_unit].nunique()
    for group, p in zip(chosen, aligned.T, strict=True):
        y = np.arcsin(np.sqrt(p))
        row = {'group': group, 'reference': reference, 'contrast': contrast,
               'mean_proportion_reference': float(p[~mask].mean()),
               'mean_proportion_contrast': float(p[mask].mean()),
               'raw_proportion_difference': float(p[mask].mean() - p[~mask].mean()),
               'coefficient': np.nan, 'standard_error': np.nan,
               'ci_low': np.nan, 'ci_high': np.nan, 'p_value': np.nan, 'fdr': np.nan,
               'status': 'ok', 'n_samples': len(frame),
               'n_biological_units': n_units, 'residual_df': residual_df}
        if np.ptp(y) == 0:
            row['status'] = 'constant_proportion'
        else:
            fit = sm.OLS(y, design).fit(cov_type='HC3', use_t=True)
            # Numerical roundoff must not turn a deterministic fit into evidence.
            tol = np.finfo(float).eps * max(1., float(np.linalg.norm(y))) * max(design.shape) * 100
            if np.linalg.norm(fit.resid) <= tol:
                row['status'] = 'zero_residual_variance'
            else:
                ci = fit.conf_int(alpha=alpha)[1]
                stats = [fit.params[1], fit.bse[1], ci[0], ci[1], fit.pvalues[1]]
                if not np.isfinite(stats).all() or fit.bse[1] <= 0:
                    row['status'] = 'unestimable_uncertainty'
                else:
                    row.update(dict(zip(['coefficient', 'standard_error', 'ci_low', 'ci_high', 'p_value'], map(float, stats))))
        rows.append(row)
    result = pd.DataFrame(rows)
    evaluable = result.status.eq('ok')
    if evaluable.any():
        result.loc[evaluable, 'fdr'] = multipletests(result.loc[evaluable, 'p_value'], method='fdr_bh')[1]
    result.attrs['analysis'] = {
        'model': 'OLS(arcsin(sqrt(proportion))); HC3; two-sided t with residual df',
        'direction': 'contrast minus reference', 'denominator': denominator, 'missing': missing,
        'condition': condition, 'biological_unit': biological_unit, 'pair_column': pair_column,
        'categorical_covariates': cats, 'numeric_covariates': nums,
        'categorical_reference_coding': coding, 'alpha': float(alpha),
        'sample_ids': frame.sample_id.tolist(), 'excluded_samples': excluded,
        'declared_family': chosen, 'bh_evaluable_family': result.loc[evaluable, 'group'].tolist(),
        'bh_family_size': int(evaluable.sum()), 'design_rank': rank,
        'design_columns': labels, 'interpretation': 'relative to chosen denominator; not absolute abundance or joint compositional inference'}
    return result
