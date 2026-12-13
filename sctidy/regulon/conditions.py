"""Descriptive four-condition raw AUC contrasts; no cell-level inference.

Python port of ``analyze_pyscenic_conditions`` in
``r_scripts/analyze_pyscenic_conditions.R`` (R oracle:
tests/regulon/test_regulon_conditions_r_oracle.py). Row order, group levels, NA
handling, comparability flags, module summaries, diagnostics and settings
follow the R code. Cells use the native exact-barcode policy: AUC and metadata
must share the same barcode set, and group/sample labels must be nonblank
strings. R instead intersects barcodes and drops unannotated cells; scTidy does
not provide that matching and raises instead.
"""
import itertools

import numpy as np
import pandas as pd

from sctidy._utils.tidy_table import _table_ids as _ids, _real_values as _numeric
from sctidy.regulon.specificity import _analysis_table, _inputs
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io


_CONTRASTS = {'reference_treatment': 'cond_reference_treatment_delta',
              'comparison_treatment': 'cond_comparison_treatment_delta',
              'response_difference': 'cond_response_difference'}
_SAMPLE_COLUMNS = ['regulon', 'cell_group', 'sample_id', 'genotype', 'treatment', 'cond_n_cells',
                   'cond_n_valid', 'cond_valid_fraction', 'cond_qualified', 'cond_mean_auc']
_MODULE_COLUMNS = ['hc_module', 'cell_group', 'cond_contrast', 'cond_n_module_regulons',
    'cond_n_comparable', 'cond_fraction_comparable', 'cond_mean_delta', 'cond_median_delta',
    'cond_n_positive', 'cond_n_negative', 'cond_n_zero', 'cond_fraction_positive', 'cond_fraction_negative']
_MODULE_DTYPES = dict(hc_module='Int64', cell_group=object, cond_contrast=object, cond_n_module_regulons=int,
    cond_n_comparable=int, cond_fraction_comparable=float, cond_mean_delta=float, cond_median_delta=float,
    cond_n_positive=int, cond_n_negative=int, cond_n_zero=int, cond_fraction_positive=float,
    cond_fraction_negative=float)
_RESPONSE_CONTRASTS = {
    'reference_treatment': 'cond_reference_target_auc - cond_reference_baseline_auc',
    'comparison_treatment': 'cond_comparison_target_auc - cond_comparison_baseline_auc',
    'response_difference': 'cond_comparison_treatment_delta - cond_reference_treatment_delta'}


def _levels(value, name):
    if isinstance(value, str):
        raise ValueError(f'{name} requires two explicit labels, not a string')
    try:
        values = list(value)
    except TypeError as exc:
        raise ValueError(f'{name} requires two explicit labels') from exc
    _ids(values, name)
    if len(values) != 2:
        raise ValueError(f'{name} requires exactly two labels in reference/target order')
    return values


def _modules(table):
    """One row per regulon: regulon, hc_module (Int64), hc_tree_eligible (boolean).

    As in R, missing eligibility is allowed (treated as not eligible) and an
    eligible regulon without a module ID is left out of the module summary.
    """
    if table is None:
        return None
    table = _analysis_table(table, 'module_table')
    if isinstance(table, pd.DataFrame) and 'module' in table and 'hc_module' not in table:
        table = table.rename(columns={'module': 'hc_module'})
    required = ['regulon', 'hc_module', 'hc_tree_eligible']
    if not isinstance(table, pd.DataFrame) or not table.columns.is_unique or any(c not in table for c in required):
        raise ValueError('module_table requires regulon, hc_module and hc_tree_eligible from analyze_pyscenic_modules')
    # Native HC is long by cell_group: verify, then collapse only identical assignments.
    cols = table[required].drop_duplicates().reset_index(drop=True)
    _ids(cols.regulon, 'one consistent module assignment per regulon')
    if not pd.api.types.is_bool_dtype(cols.hc_tree_eligible.dtype):
        raise TypeError('hc_tree_eligible must be boolean (nullable boolean allowed)')
    v = _numeric(cols.hc_module, 'hc_module')
    valid = np.isfinite(v)
    if np.any(v[valid] < 1) or np.any(v[valid] != np.floor(v[valid])):
        raise ValueError('hc_module must contain positive integers or NA')
    return pd.DataFrame({'regulon': cols.regulon.astype(object).to_numpy(),
                         'hc_module': pd.array([int(x) if ok else pd.NA for x, ok in zip(v, valid)], dtype='Int64'),
                         'hc_tree_eligible': pd.array(cols.hc_tree_eligible, dtype='boolean')})


def _group_levels(auc, metadata, cell_type_column):
    """R ``.psm_group_levels``: observed factor levels, else first appearance in AUC cell order."""
    labels = metadata[cell_type_column].reindex(auc.index)
    if isinstance(labels.dtype, pd.CategoricalDtype):
        observed = set(labels.dropna())
        return [c for c in labels.cat.categories if c in observed]
    return list(pd.unique(labels))


def _sample_grid(a, g, s, levs, design_ids, min_cells):
    """Mean AUC per design sample x group x regulon over each regulon's observed cells."""
    n_reg = a.shape[1]
    means, rows = {}, []
    positions = pd.DataFrame({'sample': s, 'group': g}).groupby(['sample', 'group'], sort=False).indices
    for sid in design_ids:
        for group in levs:
            indices = positions.get((sid, group), ())
            n_cells = len(indices)
            if n_cells:
                sub = a[indices]
                observed = ~np.isnan(sub)
                n_valid = observed.sum(axis=0)
                filled = np.where(observed, sub, 0.)
                # Scale by the observed maximum so the sum cannot overflow.
                scale = filled.max(axis=0)
                scale = np.where(scale > 0, scale, 1.)
                qualified = n_valid >= min_cells
                with np.errstate(invalid='ignore', divide='ignore'):
                    mean = np.where(qualified, (filled / scale).sum(axis=0) / n_valid * scale, np.nan)
                fraction = n_valid / n_cells
            else:
                n_valid = np.zeros(n_reg, dtype=int)
                qualified = np.zeros(n_reg, dtype=bool)
                mean = np.full(n_reg, np.nan)
                fraction = np.full(n_reg, np.nan)
            means[sid, group] = mean
            rows.append((group, sid, n_cells, n_valid, fraction, qualified, mean))
    return means, rows


def _module_summary(response, modules, levs):
    if modules is None:
        return pd.DataFrame(columns=_MODULE_COLUMNS)
    eligible = modules[modules.hc_tree_eligible.fillna(False).to_numpy(dtype=bool) & modules.hc_module.notna().to_numpy()]
    if not len(eligible):
        return pd.DataFrame(columns=_MODULE_COLUMNS)
    index = {key: i for i, key in enumerate(zip(response.regulon, response.cell_group))}
    rows = []
    for module in sorted(set(eligible.hc_module.astype(int))):
        members = eligible.regulon[eligible.hc_module.astype(int).to_numpy() == module].tolist()
        for group in levs:
            idx = [index.get((reg, group)) for reg in members]
            for contrast, col in _CONTRASTS.items():
                values = response[col].to_numpy(dtype=float)
                v = np.array([values[i] if i is not None else np.nan for i in idx])
                v = v[np.isfinite(v)]
                count = len(v)
                # Signed arithmetic means use scaling to avoid sum overflow.
                scale = float(np.max(np.abs(v))) if count else 0.
                if not count:
                    mean = median = np.nan
                elif scale:
                    mean, median = float(np.mean(v / scale) * scale), float(np.median(v / scale) * scale)
                else:
                    mean = median = 0.
                rows.append(dict(hc_module=module, cell_group=group, cond_contrast=contrast,
                    cond_n_module_regulons=len(members), cond_n_comparable=count,
                    cond_fraction_comparable=count / len(members), cond_mean_delta=mean,
                    cond_median_delta=median, cond_n_positive=int((v > 0).sum()),
                    cond_n_negative=int((v < 0).sum()), cond_n_zero=int((v == 0).sum()),
                    cond_fraction_positive=float((v > 0).sum() / count) if count else np.nan,
                    cond_fraction_negative=float((v < 0).sum() / count) if count else np.nan))
    return pd.DataFrame(rows, columns=_MODULE_COLUMNS)


@sctidy_io
@single_threaded
def analyze_pyscenic_conditions(auc, metadata, *, sample_design, genotype_levels,
        treatment_levels, cell_type_column='celltype', sample_column='sample_id',
        min_cells_per_sample_group=1, module_table=None, cell_policy='exact'):
    """Raw mean-AUC responses over four explicit design samples (one per genotype x treatment).

    ``genotype_levels`` = [reference, comparison], ``treatment_levels`` =
    [baseline, target]; nothing is inferred from label text or row order.
    Every regulon x cell group x design sample is kept, including absent data:
    NA AUC is ignored per regulon, zero is observed, and a sample-group mean is
    NA (never 0) below ``min_cells_per_sample_group`` observed cells. No p,
    ratio, CI or causal claim; ``cond_response_difference`` is arithmetic, not
    an interaction test.

    ``module_table`` optionally accepts the ``analyze_pyscenic_modules`` result
    (the dict or its long ``df``: ``regulon``, ``hc_module``/``module``, ``hc_tree_eligible`` = R
    ``hc_eligible``); the complete tree-eligible membership defines module
    denominators. Cell groups follow R: observed categorical levels, otherwise
    first appearance in AUC cell order.

    Returns a dict keyed like the R list: ``sample_df``, ``response_df``,
    ``module_summary``, ``diagnostics``, ``settings``.

    Parameters
    ----------
    auc : required
        Cells x regulons AUC ``pandas.DataFrame`` (finite nonnegative or NA; unique string labels).
    metadata : required
        Barcode-indexed ``pandas.DataFrame`` with exactly the same barcodes as ``auc``.
    sample_design : required
        ``pandas.DataFrame`` with exactly four rows and only the columns ``sample_id``,
        ``genotype``, ``treatment``, containing one sample per genotype x treatment combination.
        All metadata sample IDs must appear in it.
    genotype_levels : required
        Two explicit labels ``[reference, comparison]`` (not a string).
    treatment_levels : required
        Two explicit labels ``[baseline, target]`` (not a string).
    cell_type_column : default 'celltype'
        Metadata column with the cell groups; group order is the observed categorical levels, else
        first appearance in AUC cell order.
    sample_column : default 'sample_id'
        Metadata sample column; must be given and differ from ``cell_type_column``.
    min_cells_per_sample_group : default 1
        Positive integer minimum observed cells for a sample x group x regulon mean.
    module_table : default None
        Optional ``analyze_pyscenic_modules`` result, the dict or its ``df`` (columns ``regulon``,
        ``hc_module`` or ``module``, ``hc_tree_eligible``); when given, module assignments are
        attached and a per-module summary is computed.
    cell_policy : default 'exact'
        Only ``'exact'`` is supported.

    Returns
    -------
    ``dict`` with keys ``sample_df`` (per regulon x group x design sample counts,
    ``cond_qualified`` and ``cond_mean_auc``), ``response_df`` (per regulon x group condition
    means, ``cond_reference_treatment_delta``, ``cond_comparison_treatment_delta``,
    ``cond_response_difference``, comparability flags, ``hc_module``, ``hc_tree_eligible``),
    ``module_summary`` (per module x group x contrast counts, mean/median delta and sign fractions;
    empty without ``module_table``), ``diagnostics`` (dict of counts, levels, sample coverage and
    notes) and ``settings`` (dict of the parameters used).

    Examples
    --------
    >>> from sctidy.regulon.conditions import analyze_pyscenic_conditions
    >>> condition_res = analyze_pyscenic_conditions(auc_matrix, cell_metadata, sample_design=sample_design, genotype_levels=['WT', 'KO'], treatment_levels=['vehicle', 'IFN'])
    """
    if sample_column is None or sample_column == cell_type_column:
        raise ValueError('sample_column must be explicit and differ from cell_type_column')
    gt, tr = _levels(genotype_levels, 'genotype_levels'), _levels(treatment_levels, 'treatment_levels')
    required = ['sample_id', 'genotype', 'treatment']
    if (not isinstance(sample_design, pd.DataFrame) or not sample_design.columns.is_unique
            or set(sample_design.columns) != set(required) or len(sample_design) != 4):
        raise ValueError('sample_design requires exactly four rows and only sample_id/genotype/treatment columns')
    design = pd.DataFrame({c: sample_design[c].to_numpy(dtype=object, copy=True) for c in required})
    _ids(design.sample_id, 'design sample IDs')
    for c in ['genotype', 'treatment']:
        _ids(pd.unique(design[c]), c)
    pairs = list(zip(design.genotype, design.treatment))
    if len(set(pairs)) != 4 or set(pairs) != set(itertools.product(gt, tr)):
        raise ValueError('sample_design must contain exactly one sample per explicit genotype x treatment combination')
    modules = _modules(module_table)
    a, g, s, _, samples = _inputs(auc, metadata, cell_type_column, sample_column,
                                  min_cells_per_sample_group, cell_policy)
    if not set(samples) <= set(design.sample_id):
        raise ValueError('metadata contains sample IDs absent from sample_design')
    regs = list(auc.columns)
    n_reg = len(regs)
    levs = _group_levels(auc, metadata, cell_type_column)
    design_ids = design.sample_id.tolist()

    means, grid = _sample_grid(a, g, s, levs, design_ids, min_cells_per_sample_group)
    by_id = design.set_index('sample_id')
    sample_df = pd.DataFrame({
        'regulon': np.tile(np.array(regs, dtype=object), len(grid)),
        'cell_group': np.repeat(np.array([r[0] for r in grid], dtype=object), n_reg),
        'sample_id': np.repeat(np.array([r[1] for r in grid], dtype=object), n_reg),
        'genotype': np.repeat(by_id.genotype.reindex([r[1] for r in grid]).to_numpy(dtype=object), n_reg),
        'treatment': np.repeat(by_id.treatment.reindex([r[1] for r in grid]).to_numpy(dtype=object), n_reg),
        'cond_n_cells': np.repeat(np.array([r[2] for r in grid], dtype=int), n_reg),
        'cond_n_valid': np.concatenate([r[3] for r in grid]).astype(int),
        'cond_valid_fraction': np.concatenate([r[4] for r in grid]).astype(float),
        'cond_qualified': np.concatenate([r[5] for r in grid]).astype(bool),
        'cond_mean_auc': np.concatenate([r[6] for r in grid]).astype(float)}, columns=_SAMPLE_COLUMNS)

    def condition_id(genotype, treatment):
        return design.sample_id[(design.genotype == genotype) & (design.treatment == treatment)].iloc[0]

    condition_sample_ids = {'reference_baseline': condition_id(gt[0], tr[0]),
                            'reference_target': condition_id(gt[0], tr[1]),
                            'comparison_baseline': condition_id(gt[1], tr[0]),
                            'comparison_target': condition_id(gt[1], tr[1])}
    blocks = []
    for group in levs:
        rb, rt, cb, ct = [means[condition_sample_ids[k], group] for k in condition_sample_ids]
        with np.errstate(over='ignore', invalid='ignore'):
            rd, cd = rt - rb, ct - cb
            dd = cd - rd
        if np.isinf(np.concatenate([rd, cd, dd])).any():
            raise ValueError('raw AUC contrast overflows float64')
        r_ok, c_ok = ~np.isnan(rb) & ~np.isnan(rt), ~np.isnan(cb) & ~np.isnan(ct)
        blocks.append(pd.DataFrame({'regulon': np.array(regs, dtype=object), 'cell_group': group,
            'cond_reference_baseline_auc': rb, 'cond_reference_target_auc': rt,
            'cond_comparison_baseline_auc': cb, 'cond_comparison_target_auc': ct,
            'cond_reference_treatment_delta': rd, 'cond_comparison_treatment_delta': cd,
            'cond_response_difference': dd, 'cond_reference_comparable': r_ok,
            'cond_comparison_comparable': c_ok, 'cond_response_comparable': r_ok & c_ok}))
    response = pd.concat(blocks, ignore_index=True)
    if modules is None:
        response['hc_module'] = pd.array([pd.NA] * len(response), dtype='Int64')
        response['hc_tree_eligible'] = pd.array([pd.NA] * len(response), dtype='boolean')
    else:
        mapped = modules.set_index('regulon').reindex(response.regulon)
        response['hc_module'] = pd.array(mapped.hc_module.to_numpy(), dtype='Int64')
        response['hc_tree_eligible'] = pd.array(mapped.hc_tree_eligible.to_numpy(), dtype='boolean')

    module_summary = _module_summary(response, modules, levs).astype(_MODULE_DTYPES)
    for table in [sample_df, response, module_summary]:
        table['cell_group'] = table.cell_group.astype(metadata[cell_type_column].dtype)

    coverage = design.copy()
    coverage['cond_n_cells'] = [int((s == sid).sum()) for sid in design_ids]
    coverage['cond_n_groups_with_cells'] = [len(set(g[s == sid])) for sid in design_ids]
    coverage['cond_sample_present'] = coverage.cond_n_cells.gt(0)
    contrast_labels = {
        'reference_treatment': f'{gt[0]} {tr[1]} - {gt[0]} {tr[0]}',
        'comparison_treatment': f'{gt[1]} {tr[1]} - {gt[1]} {tr[0]}',
        'response_difference': f'({gt[1]} {tr[1]} - {gt[1]} {tr[0]}) - ({gt[0]} {tr[1]} - {gt[0]} {tr[0]})'}
    observed = set(samples)
    diagnostics = dict(
        annotation_source='cell_metadata', auc_orientation='cells_by_regulons',
        n_cells_auc=len(a), n_cells_unmatched=0, n_cells_matched=len(a),
        n_cells_excluded_missing_annotation=0, n_cells_used=len(a), n_regulons=n_reg,
        n_groups=len(levs), group_levels=list(levs),
        group_counts={lev: int((g == lev).sum()) for lev in levs},
        n_design_samples=len(design), design_sample_ids=list(design_ids),
        observed_input_samples=sorted(observed),
        missing_design_samples=[sid for sid in design_ids if sid not in observed],
        sample_coverage=coverage, genotype_levels=list(gt), treatment_levels=list(tr),
        condition_sample_ids=dict(condition_sample_ids), response_contrasts=dict(_RESPONSE_CONTRASTS),
        contrast_labels=dict(contrast_labels), min_cells_per_sample_group=min_cells_per_sample_group,
        module_result_supplied=modules is not None,
        sample_id_policy=('sample ids are mapped to conditions only through `sample_design`; '
                          'missing/empty ids and ids absent from the design are rejected; '
                          'missing design samples keep their grid rows as NA, never 0'),
        response_note=('raw mean-AUC contrasts only; no p-value/ratio/CI; '
                       'cond_response_difference is arithmetic, not an interaction test; '
                       'one sample per condition, no biological replicates'),
        exploratory=True)
    settings = dict(
        cell_type_column=cell_type_column, sample_column=sample_column, group_levels=list(levs),
        sample_design=design.copy(), genotype_levels=list(gt), treatment_levels=list(tr),
        min_cells_per_sample_group=min_cells_per_sample_group,
        condition_sample_ids=dict(condition_sample_ids), response_contrasts=dict(_RESPONSE_CONTRASTS),
        contrast_labels=dict(contrast_labels), module_result_supplied=modules is not None,
        design_model='one sample per condition; no biological replicates')
    return dict(sample_df=sample_df, response_df=response, module_summary=module_summary,
                diagnostics=diagnostics, settings=settings)
