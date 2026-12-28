"""Read-only two-condition pseudobulk DE (native DESeq2 1.54.0 Wald port, or the
native edgeR 5.0.0 quasi-likelihood port): independent units or complete pairs
with a subject fixed effect.

Counts/source/ID validation reuses P1/P2 helpers. No Scanpy, formula API,
automatic sample removal, backend fallback, or permanent audit.
"""
import warnings
from numbers import Real

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core.single_cell import _validate, _ids, get_expression
from sctidy._utils.tidy_table import _metadata_columns as _columns, _copy_metadata
from sctidy.stats.sample_analysis import check_sample_design
from sctidy._utils.checks import _bool_flag, _column, _strings
from sctidy._utils._leave_one_out import _audit, _design_signature, _RefitUnavailable, _unit_refits
from sctidy.core._adata_utils import _counts
from sctidy.core._boundary import sctidy_io
from sctidy.core._species import tag_table_species
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core.history import _record_aliases
from sctidy._kernels.deseq2_size_factors import RULE as POSCOUNTS_RULE

_STATS = ['base_mean', 'log2_fold_change', 'lfc_se', 'stat', 'p_value', 'fdr']
# Output column -> key in the vendored DESeq2 results dict (DESeq2 R names); the port keeps
# DESeq2 names internally and only the public table uses scTidy names.
_DESEQ2_KEYS = {'base_mean': 'baseMean', 'log2_fold_change': 'log2FoldChange', 'lfc_se': 'lfcSE',
                'p_value': 'pvalue', 'fdr': 'padj'}


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f'{name} must be a positive non-bool integer')


def _label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be an explicit nonempty string')


DESIGN_MODES = ('independent', 'subject_fixed_effect')
DE_METHODS = ('deseq2', 'edger_qlf')
# Deprecated method values -> canonical value (same computation; FutureWarning).
DE_METHOD_ALIASES = {'pydeseq2': 'deseq2'}


def _method(method, robust):
    """Validate the backend choice and return the canonical method name.

    ``'pydeseq2'`` is a deprecated alias of ``'deseq2'`` (the native DESeq2
    1.54.0 port; PyDESeq2 is not used): it gives identical results and warns.
    ``robust`` exists only for edgeR QL.
    """
    if isinstance(method, str) and method in DE_METHOD_ALIASES:
        canonical = DE_METHOD_ALIASES[method]
        # Attributed to the first frame outside the package, however many wrappers sit between.
        warnings.warn(f"method={method!r} is deprecated; use method={canonical!r} (the same native "
                      f"DESeq2 1.54.0 port, identical results)", FutureWarning,
                      skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        method = canonical
    if method not in DE_METHODS:
        raise ValueError(f'method must be one of {DE_METHODS}, got {method!r}')
    if not isinstance(robust, (bool, np.bool_)):
        raise ValueError('robust must be bool')
    if robust and method != 'edger_qlf':
        raise ValueError("robust=True requires method='edger_qlf'")
    return method


def _fit_edger_qlf(counts, samples, feature_ids, design, vector, min_count, robust):
    """filterByExpr(design) -> TMM -> glmQLFit(legacy=FALSE) -> glmQLFTest (edgeR 5.0.0 port).

    ``counts`` is samples x features (validated nonnegative integer counts),
    ``design`` a samples x coefficients DataFrame aligned to ``samples`` and
    ``vector`` the contrast over its columns. Returns (result, attrs).
    """
    from sctidy._vendor import edger
    from sctidy._vendor.expression_filter import filter_by_expr
    from sctidy._vendor.limma.utils import p_adjust
    from sctidy._vendor.tmm import tmm_normalization

    dense = counts.toarray() if sparse.issparse(counts) else np.asarray(counts)
    frame = pd.DataFrame(np.asarray(dense, dtype=float).T.copy(),
                         index=pd.Index(np.asarray(feature_ids, dtype=object)),
                         columns=pd.Index(np.asarray(samples, dtype=object)))
    x = design.loc[list(samples)].to_numpy(dtype=float, copy=True)
    passed = filter_by_expr(frame, design=x, min_count=min_count).to_numpy(dtype=bool)
    if not passed.any():
        raise _RefitUnavailable('all_filtered', 'all genes were filtered out')
    kept = frame.loc[passed]
    values = kept.to_numpy(copy=True)
    lib_size = values.sum(axis=0)   # keep.lib.sizes=FALSE
    if np.any(lib_size == 0):
        raise _RefitUnavailable('empty_filtered_library', 'library is all zero after count filtering')
    norm_factors = tmm_normalization(kept, reference_sample=None)['norm_factors'].to_numpy()
    fit = edger.glm_ql_fit(values, x, lib_size=lib_size, norm_factors=norm_factors, robust=robust)
    nonzero = np.flatnonzero(vector)
    if len(nonzero) == 1 and vector[nonzero[0]] == 1.0:
        test = edger.glm_ql_ftest(fit, coef=int(nonzero[0]))
    else:
        test = edger.glm_ql_ftest(fit, contrast=np.asarray(vector, dtype=float))
    table = test['table']
    effective = lib_size * norm_factors
    scale = effective / np.exp(np.mean(np.log(effective)))
    full = {name: np.full(len(passed), np.nan) for name in _STATS + ['log_cpm']}
    full['base_mean'][passed] = (values / scale[None, :]).mean(axis=1)
    full['log2_fold_change'][passed] = table['logFC'].to_numpy(dtype=float)
    full['stat'][passed] = table['F'].to_numpy(dtype=float)
    pvalue = table['PValue'].to_numpy(dtype=float)
    full['p_value'][passed] = pvalue
    full['fdr'][passed] = p_adjust(pvalue, 'BH')
    full['log_cpm'][passed] = table['logCPM'].to_numpy(dtype=float)
    result = pd.DataFrame({'feature_id': np.asarray(feature_ids, dtype=object).copy()})
    for name in _STATS:
        result[name] = full[name]
    result['passed_filter'] = passed
    result['log_cpm'] = full['log_cpm']
    df_prior = np.asarray(fit['df_prior'], dtype=float)
    attrs = {'method': 'edger_qlf',
             'backend': 'sctidy._vendor.edger: port of edgeR 5.0.0 glmQLFit(legacy=FALSE) + glmQLFTest',
             'filtering': f'filterByExpr(design, min.count={min_count}); keep.lib.sizes=FALSE',
             'normalization': 'TMM (edgeR normLibSizes)',
             'norm_factors': dict(zip(samples, norm_factors.tolist())),
             'robust': bool(robust),
             'dispersion': float(fit['dispersion']),
             'average_ql_dispersion': float(fit['average_ql_dispersion']),
             'df_prior': float(df_prior) if df_prior.ndim == 0 else df_prior.tolist(),
             'columns': {'base_mean': 'mean of counts / (TMM effective library size / its geometric mean)',
                         'log2_fold_change': 'edgeR logFC (glmFit prior.count 0.125)',
                         'lfc_se': 'not provided by the QL F-test (NaN)',
                         'stat': 'quasi-likelihood F statistic', 'p_value': 'QL F-test p-value',
                         'fdr': 'Benjamini-Hochberg over filter-passing features',
                         'log_cpm': 'edgeR AveLogCPM'},
             'fdr_scope': 'this group and contrast; BH over filterByExpr-passing features'}
    return result, attrs


def _fit_deseq2(fitted, x, vector, alpha, cooks_two_group_heuristic):
    """DESeq2 1.54.0 Wald route through the native port (``sctidy._vendor.deseq2``).

    ``fitted`` is samples x filter-passing features (validated counts), ``x`` the
    samples x coefficients model matrix and ``vector`` the numeric contrast.
    Returns ({column: values over the passing features}, backend attrs).
    """
    from sctidy._vendor import deseq2

    dense = fitted.toarray() if sparse.issparse(fitted) else np.asarray(fitted)
    fit = deseq2.deseq2_wald(np.asarray(dense, dtype=float), np.asarray(x, dtype=float),
                             np.asarray(vector, dtype=float), float(alpha),
                             cooks_two_group_heuristic=bool(cooks_two_group_heuristic))
    attrs = {'method': 'deseq2', 'backend': deseq2.BACKEND, 'backend_version': deseq2.VERSION,
             'cooks_two_group_heuristic': bool(cooks_two_group_heuristic),
             'dispersion_trend': dict(fit['trend']), 'dispersion_prior': dict(fit['prior']),
             'dispersion_rule': deseq2.DISPERSION_RULE}
    return {name: np.asarray(fit['results'][_DESEQ2_KEYS.get(name, name)], dtype=float)
            for name in _STATS}, attrs


@sctidy_io(wrap='input')
@single_threaded
@_record_aliases(method=DE_METHOD_ALIASES)
def run_pseudobulk_de(data, *, source=None, group, condition, biological_unit, reference,
                      contrast, design_mode='independent', sample_column='sample_id',
                      groupby=None, categorical_covariates=None, numeric_covariates=None,
                      min_count=10, min_samples=2, alpha=0.05, max_values=1000000,
                      method='deseq2', robust=False, leave_one_out=False):
    """Return all source features, LFC=contrast/reference; never mutate ``data``.

    ``design_mode='independent'``: one sample per independent biological unit,
    design ``condition`` plus optional categorical/numeric covariates.
    ``design_mode='subject_fixed_effect'``: complete reference/contrast pairs
    per biological unit (subject), design ``subject + condition`` with the
    subject as a fixed effect; no extra covariates. User-declared independence
    of the units is not verified. ``sample_column``/``groupby`` name the
    pseudobulk sample-ID and group columns of ``data.obs`` (the
    aggregate_pseudobulk defaults are 'sample_id' and 'group').

    ``method='deseq2'`` (default) runs the native port of DESeq2 1.54.0
    (``sctidy._vendor.deseq2``; PyDESeq2 is not used); ``'pydeseq2'`` is a
    deprecated alias with identical results and a FutureWarning (attrs and
    history record ``'deseq2'``): features with at least ``min_count``
    counts in ``min_samples`` samples are kept, then DESeq(test="Wald", fitType="parametric",
    sfType="poscounts", betaPrior=FALSE, minReplicatesForReplace=7,
    minmu=0.5) and results(contrast, alpha, independentFiltering=TRUE,
    pAdjustMethod="BH", default Cook cutoff), no shrinkage. That includes
    the poscounts size factors over every gene that is not all zero, the
    parametric trend fitted on genes with dispGeneEst > 100 * minDisp, the
    prior variance of estimateDispersionsPriorVar (MAD rule, or the DESeq2 KL
    simulation when residual df <= 3), MAP dispersions with the dispersion
    outlier rule, IRLS with R's L-BFGS-B fallback, Cook's outlier replacement
    and refit with >= 7 replicates, and the two-group Cook heuristic only for
    the independent design without covariates (DESeq2 applies it to a design
    formula with one two-level factor). When the parametric fit fails, DESeq2's
    automatic fitType="local" substitution is used as in DESeq2 (the locfit
    1.5-9.12 local trend, ported) and a UserWarning carries DESeq2's note.
    attrs ``method`` ('deseq2'), ``backend``, ``backend_version``,
    ``cooks_two_group_heuristic``, ``dispersion_trend`` (type 'parametric' with coefficients, or 'local' with
    the locfit fit), ``dispersion_prior`` (variance, rule) and
    ``dispersion_rule`` record what was used.
    max_values bounds selected matrix elements before dense conversion, not total
    memory. Columns: feature_id, base_mean, log2_fold_change, lfc_se, stat, p_value
    (DESeq2 baseMean, log2FoldChange, lfcSE, stat, pvalue), fdr (DESeq2 padj) and passed_filter; filtered-out features
    have all six statistics NaN. attrs are merely
    conveniences, not a durable audit. Two units (or complete pairs) per
    condition is only a hard floor, not a power guarantee.

    ``method='edger_qlf'``
    uses the native edgeR 5.0.0 quasi-likelihood port on the same design and
    contrast: filterByExpr on the design (``min_count`` is its min.count;
    ``min_samples`` and ``alpha`` are not used), TMM, glmQLFit (legacy=FALSE,
    ``robust`` prior) and glmQLFTest. log2_fold_change is edgeR logFC, stat the
    QL F statistic, lfc_se NaN, fdr BH over filter-passing features, base_mean
    the mean of counts scaled by TMM effective library sizes (relative to their
    geometric mean); an extra ``log_cpm`` column holds edgeR AveLogCPM.
    ``robust`` is only valid with ``method='edger_qlf'``.

    Parameters
    ----------
    data : required
        In-memory pseudobulk AnnData or ``sctidy_object`` (e.g. from ``aggregate_pseudobulk``).
    source : default None
        Count source: ``'X'``, ``'layer:<key>'`` or ``'raw'``; nonnegative integer counts. ``None``
        picks the source registered as raw counts in ``uns['sctidy']['sources']``:
        ``'layer:counts'``, else ``X``, else the only counts source (the object default from
        ``set_default_source`` chooses among several); it raises when there is none.
        ``aggregate_pseudobulk`` registers its ``X`` as counts.
    group : required
        Group label selecting rows where ``obs[groupby] == group``.
    condition : required
        ``obs`` condition column; observed values must be exactly ``reference`` and ``contrast``.
    biological_unit : required
        ``obs`` biological unit column; unique per sample in ``'independent'`` mode, paired in
        ``'subject_fixed_effect'`` mode.
    reference : required
        Reference condition label.
    contrast : required
        Contrast condition label; log2 fold change is contrast / reference.
    design_mode : default 'independent'
        ``'independent'`` (at least 2 units per condition) or ``'subject_fixed_effect'`` (complete
        reference/contrast pairs per unit, at least 2 pairs, no extra covariates).
    sample_column : default 'sample_id'
        ``obs`` column of sample IDs.
    groupby : default None
        ``obs`` column of group labels. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``), else the ``'group'`` column written by
        ``aggregate_pseudobulk``; it raises when neither exists.
    categorical_covariates : default None
        List of string ``obs`` covariates (independent mode only).
    numeric_covariates : default None
        List of numeric ``obs`` covariates (independent mode only).
    min_count : default 10
        Positive integer; ``'deseq2'``: minimum count per sample for the filter; ``'edger_qlf'``:
        ``filterByExpr`` ``min.count``.
    min_samples : default 2
        Positive integer; ``'deseq2'``: number of samples that must reach ``min_count``. Unused by
        ``'edger_qlf'``.
    alpha : default 0.05
        Real in (0, 1); DESeq2 ``results(alpha)`` for independent filtering. Unused by
        ``'edger_qlf'``.
    max_values : default 1000000
        Positive integer bound on selected matrix elements before densification.
    method : default 'deseq2'
        ``'deseq2'`` (native DESeq2 port; ``'pydeseq2'`` is a deprecated alias) or ``'edger_qlf'``
        (native edgeR QL port).
    robust : default False
        Bool; robust QL prior, only valid with ``method='edger_qlf'``.
    leave_one_out : default False
        Refit after omitting each ``biological_unit`` in the selected group, removing both samples
        of a pair together. Each fit repeats filtering, normalization and estimation with the
        selected method.

    Returns
    -------
    DataFrame with one row per source feature: ``feature_id``, ``base_mean``, ``log2_fold_change``,
    ``lfc_se``, ``stat``, ``p_value``, ``fdr``, ``passed_filter`` (plus ``log_cpm`` for
    ``'edger_qlf'``); filtered features have NaN statistics. Design and backend metadata are in
    ``attrs``. With ``leave_one_out=True``, return a dict with this table under ``result`` and a
    ``leave_one_out`` table of full and reduced log2 fold changes, change, status and a nullable
    sign reversal flag per feature and omitted unit. When the input records a species (copied by
    ``aggregate_pseudobulk``), the DE table carries it in ``attrs['species']``.

    Examples
    --------
    >>> from sctidy.stats.differential_expression import run_pseudobulk_de
    >>> de_table = run_pseudobulk_de(pseudobulk, source='X', group='T cell', condition='condition', biological_unit='donor', reference='control', contrast='treated', method='deseq2')
    """
    leave_one_out = _bool_flag(leave_one_out, 'leave_one_out')
    _validate(data)
    from sctidy.core._idents import resolve_pseudobulk_groupby
    groupby = resolve_pseudobulk_groupby(data, groupby, caller='run_pseudobulk_de')
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(data, source, COUNTS)
    method = _method(method, robust)
    if data.isbacked:
        raise ValueError('backed data require explicit to_memory()')
    if design_mode not in DESIGN_MODES:
        raise ValueError(f'design_mode must be one of {DESIGN_MODES}, got {design_mode!r}')
    for name, value in [('group', group), ('condition', condition),
                        ('biological_unit', biological_unit), ('reference', reference),
                        ('contrast', contrast), ('sample_column', sample_column), ('groupby', groupby)]:
        _label(value, name)
    if sample_column == groupby:
        raise ValueError('sample_column and groupby must differ')
    if reference == contrast:
        raise ValueError('reference and contrast must differ')
    for name, value in [('min_count', min_count), ('min_samples', min_samples), ('max_values', max_values)]:
        _positive(value, name)
    if (isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, Real)
            or not np.isfinite(alpha) or not 0 < alpha < 1):
        raise ValueError('alpha must be finite non-bool real in (0, 1)')
    paired = design_mode == 'subject_fixed_effect'
    if paired and (categorical_covariates is not None or numeric_covariates is not None):
        raise ValueError("design_mode='subject_fixed_effect' takes no extra covariates")
    cats = [] if categorical_covariates is None else _ids(categorical_covariates, 'categorical_covariates').tolist()
    nums = [] if numeric_covariates is None else _ids(numeric_covariates, 'numeric_covariates').tolist()
    if (condition == biological_unit or condition in {sample_column, groupby}
            or biological_unit == groupby or set(cats) & set(nums)
            or set(cats + nums) & {condition, biological_unit, sample_column, groupby}):
        raise ValueError('condition/biological_unit/covariate roles conflict with each other or sample/group IDs')
    if paired and biological_unit == sample_column:
        raise ValueError(f'biological_unit={sample_column} cannot form complete pairs with unique sample IDs')
    labels = _column(data.obs, groupby)
    _strings(labels, groupby, allow_na=True)
    rows = np.flatnonzero((labels == group).fillna(False).to_numpy(dtype=bool))
    if not len(rows):
        raise ValueError('selected group has no observed samples')

    def fit(selected):
        return _group_de(data, selected, source=source, group=group, condition=condition,
                         biological_unit=biological_unit, reference=reference, contrast=contrast,
                         design_mode=design_mode, sample_column=sample_column, groupby=groupby,
                         cats=cats, nums=nums, min_count=min_count, min_samples=min_samples,
                         alpha=alpha, max_values=max_values, method=method, robust=robust)

    result = tag_table_species(fit(rows), data)
    if not leave_one_out:
        return result
    units = data.obs[biological_unit].iloc[rows].to_numpy()
    out = _unit_refits(result, units, biological_unit, 'feature_id', 'log2_fold_change',
                       lambda keep: fit(rows[keep]))
    _audit(out['leave_one_out'], 'run_pseudobulk_de', source=source,
           parameters=dict(group=group, groupby=groupby, sample_column=sample_column,
                           method=method, design=design_mode, condition=condition, reference=reference,
                           contrast=contrast, min_count=min_count, min_samples=min_samples,
                           alpha=alpha, robust=robust, categorical_covariates=cats,
                           numeric_covariates=nums, max_values=max_values),
           support=dict(n_samples=len(rows), n_features=len(result),
                        design=_design_signature(data.obs.iloc[rows], biological_unit, condition, cats + nums),
                        n_filtered=int((~result.passed_filter).sum())),
           limitation='Selected group only. Filtering and normalization are repeated per deletion.')
    return out


def _group_de(adata, rows, *, source, group, condition, biological_unit, reference, contrast,
              design_mode, sample_column, groupby, cats, nums, min_count, min_samples,
              alpha, max_values, method, robust):
    paired = design_mode == 'subject_fixed_effect'
    obs = _copy_metadata(adata.obs.iloc[rows])
    samples = _ids(_column(obs, sample_column), sample_column)
    if paired:
        units = _column(obs, biological_unit)
        _strings(units, 'biological_unit')
    else:
        units = _ids(_column(obs, biological_unit), 'biological_unit')
    cond = _column(obs, condition)
    _strings(cond, condition)
    if set(cond) != {reference, contrast}:
        raise ValueError('observed conditions must be exactly reference and contrast')
    if paired:
        pairs = pd.DataFrame({'unit': units.to_numpy(copy=True), 'condition': cond.to_numpy(copy=True)})
        if pairs.duplicated(['unit', 'condition']).any():
            raise ValueError('multiple samples per pair-condition (technical repeats) are not supported')
        sizes = pairs.groupby('unit', sort=False, observed=True).size()
        if not sizes.eq(2).all():
            raise ValueError('each biological unit requires a complete reference/contrast pair')
        n_pairs = len(sizes)
        if n_pairs < 2:
            raise _RefitUnavailable('insufficient_units', 'at least 2 complete independent biological pairs are required')
    elif any(int((cond == level).sum()) < 2 for level in (reference, contrast)):
        raise _RefitUnavailable('insufficient_units', 'each condition requires at least 2 independent biological units')

    # Safe internal metadata names avoid sample-ID and dummy-column collisions,
    # even if user names/levels contain formula punctuation or brackets.
    metadata = pd.DataFrame({'sample_id': samples.to_numpy(copy=True),
                             'unit': units.to_numpy(copy=True),
                             'condition': cond.to_numpy(copy=True)})
    mapping = {}
    if paired:
        checked = check_sample_design(metadata, condition='condition', biological_unit='unit',
                                      pair_column='unit', reference=reference)
    else:
        mapped_cats, mapped_nums = [], []
        for kind, names, mapped in [('cat', cats, mapped_cats), ('num', nums, mapped_nums)]:
            for i, name in enumerate(names):
                safe = f'{kind}{i}'
                metadata[safe] = _column(obs, name).reset_index(drop=True).copy(deep=True)
                mapping[safe] = name
                mapped.append(safe)
        checked = check_sample_design(metadata, condition='condition', biological_unit='unit',
                                      reference=reference, categorical_covariates=mapped_cats,
                                      numeric_covariates=mapped_nums)
    info = checked['design_info']
    if not info['full_rank'] or info['residual_df'] <= 0:
        raise _RefitUnavailable('rank_deficient' if not info['full_rank'] else 'no_residual_df',
                                'design must be full rank with residual_df > 0')
    if paired and (info['n_samples'] != 2 * n_pairs or info['residual_df'] != n_pairs - 1):
        raise ValueError('unexpected dimensions for a complete paired design')
    design = checked['design_matrix'].copy(deep=True)
    target = f'condition[{contrast}]'
    positions = np.flatnonzero(design.columns == target)
    if len(positions) != 1:
        raise ValueError('condition dummy must have exactly one design column')
    vector = np.zeros(design.shape[1], dtype=float)
    vector[positions[0]] = 1.0
    result, backend_attrs = _fit_pseudobulk(
        adata, source, rows, samples, design, vector, min_count, min_samples, alpha, max_values,
        method=method, robust=robust, two_group_design=not paired and not cats and not nums)
    result.attrs = {'group': group, 'source': source, 'reference': reference, 'contrast': contrast,
                    'design_mode': design_mode, 'sample_column': sample_column, 'group_key': groupby,
                    'log2_fold_change': 'contrast/reference', 'sample_ids': samples.tolist(),
                    'design_matrix': design.to_dict(orient='split'),
                    'fdr_scope': 'this group and contrast; backend testable/independently filtered genes'}
    result.attrs.update(backend_attrs)
    if paired:
        result.attrs.update({'biological_unit': biological_unit, 'biological_units': units.tolist(),
                             'sample_to_unit': dict(zip(samples, units)), 'n_pairs': n_pairs,
                             'model': 'subject_fixed_effect + condition',
                             'scope': 'complete pairs; no extra covariates/interactions/causal guarantee'})
    else:
        result.attrs['covariate_mapping'] = mapping
    return result


def _fit_pseudobulk(pb, source, rows, samples, design, vector, min_count, min_samples,
                    alpha, max_values, *, method, robust, two_group_design=False):
    """Fit either backend on selected counts and return the full feature table and metadata."""
    if method == 'deseq2' and min_samples > len(rows):
        raise _RefitUnavailable('min_samples_exceeded', 'min_samples exceeds selected sample count')
    if source == 'raw':
        if pb.raw is None:
            raise ValueError('raw is absent')
        var = pb.raw.var
    elif source == 'X' or (isinstance(source, str) and source.startswith('layer:') and source[6:] in pb.layers):
        var = pb.var
    else:
        raise ValueError("source must be 'X', existing 'layer:<key>', or 'raw'")
    _ids(var.index, 'source var_names')
    _columns(var)
    if len(rows) * len(var) > max_values:
        raise ValueError('selected counts exceed max_values before densification')
    expression = get_expression(pb, source=source, obs_ids=pb.obs_names[rows])
    # Validate only selected counts with the same strict, overflow-safe P2 helper.
    selected = ad.AnnData(X=expression.matrix, var=_copy_metadata(var))
    counts, _ = _counts(selected, 'X')
    if np.any(np.asarray(counts.sum(axis=1)).ravel() == 0):
        raise ValueError('selected original library is all zero')
    if method == 'edger_qlf':
        return _fit_edger_qlf(counts, samples, expression.feature_ids, design, vector, min_count,
                              robust)
    passed = np.asarray((counts >= min_count).sum(axis=0)).ravel() >= min_samples
    if not passed.any():
        raise _RefitUnavailable('all_filtered', 'all genes were filtered out')
    fitted = counts[:, passed]
    if np.any(np.asarray(fitted.sum(axis=1)).ravel() == 0):
        raise _RefitUnavailable('empty_filtered_library', 'library is all zero after count filtering')

    x = design.loc[list(samples)].to_numpy(dtype=float, copy=True)
    # DESeq2 results() keeps a Cook outlier when >= 3 counts exceed it only for a design formula
    # with one two-level factor: here the independent design without covariates.
    two_group = design.shape[1] == 2 and two_group_design
    stats, attrs = _fit_deseq2(fitted, x, vector, alpha, two_group)
    result = pd.DataFrame({'feature_id': expression.feature_ids.to_numpy(copy=True)})
    for name in _STATS:
        column = np.full(len(passed), np.nan)
        column[passed] = stats[name]
        result[name] = column
    result['passed_filter'] = passed
    return result, {'size_factors_fit_type': 'poscounts', 'size_factors_rule': POSCOUNTS_RULE,
                    'alpha': float(alpha), **attrs}
