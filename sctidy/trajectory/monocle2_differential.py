"""Fixed-size NB categorical LRT for Monocle2 ordering-gene screening.

Independent mathematics; reference monocle-release R/differential_expression.R
and expr_models.R (Artistic-2.0). Only ~categorical versus ~1, no generic formula,
IRLS, BEAM, smoothing, offsets, or patient-level inference.
"""
from __future__ import annotations

import numbers
import warnings
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import xlogy
from scipy.stats import chi2

from sctidy.trajectory.monocle2_preprocessing import (_ids, _integer, _number, _flag, monocle2_dispersion_function,
                                                      select_monocle2_hvgs)
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy._r.stats import p_adjust_bh
from sctidy.core._boundary import sctidy_io

__all__ = ['run_monocle2_differential_gene_test', 'compare_monocle2_groups', 'compare_monocle2_states',
           'select_monocle2_ordering_genes']


def _groups(metadata, cells, column):
    if not isinstance(column, str) or not column:
        raise ValueError('cell_type_column must be a nonempty column name')
    if not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique or column not in metadata:
        raise ValueError('cell_type_column must exist in metadata with unique columns')
    if set(_ids(metadata.index, 'metadata barcodes')) != set(cells):
        raise ValueError('metadata barcodes must match count columns exactly')
    labels = metadata.loc[cells, column]
    if labels.isna().any():
        raise ValueError('NA categorical groups are not allowed; no cells are silently removed')
    # Numeric labels are accepted only as explicitly categorical, never as a slope.
    if not isinstance(labels.dtype, pd.CategoricalDtype):
        if not all(isinstance(v, str) and v for v in labels):
            raise ValueError('cell_type_column must contain nonempty strings or explicit categorical labels')
    elif any((isinstance(v, str) and not v) or
             (isinstance(v, (float, np.floating)) and not np.isfinite(v)) for v in labels):
        raise ValueError('empty or nonfinite categorical labels are not allowed')
    codes, levels = pd.factorize(labels, sort=False)
    return codes, levels


@single_threaded
def run_monocle2_differential_gene_test(counts, metadata, *, cell_type_column='celltype',
                           size_factors, dispersion_function, gene_ids=None,
                           cell_ids=None, relative_expression=True, count_mode='integer'):
    """Return every tested gene, with LR/df/p_value/fdr/means/hint and short reason.

    DataFrame counts are genes x cells; sparse counts require explicit IDs.
    size_factors is a barcode-indexed Series, strictly positive even when relative
    expression is disabled. dispersion_function maps mean(round(raw)) to alpha.
    Response is round(raw / size_factor) when relative_expression=True, otherwise
    round(raw), both ties-to-even. Nonpositive alpha is unsupported (including
    the alpha=0 Poisson limit), not a silent family switch. Failed tests retain NA.
    Single observed group has no test (df=0, NA p/q); unused categories do not count.

    Parameters
    ----------
    counts : required
        Raw counts: genes x cells DataFrame, or SciPy sparse matrix with ``gene_ids``/``cell_ids``
        (at least two cells).
    metadata : required
        Cell metadata DataFrame with barcodes exactly matching the count columns.
    cell_type_column : default 'celltype'
        Group column; values must be non-empty strings or an explicit pandas categorical, with no
        NA.
    size_factors : required
        Required keyword. Strictly positive barcode-indexed Series matching the cells.
    dispersion_function : required
        Required keyword. Callable mapping a gene's raw rounded mean to a scalar dispersion alpha
        (> 0); ``monocle2_dispersion_function(prepared)`` gives the fitted Monocle 2 trend.
    gene_ids : default None
        Gene IDs for sparse ``counts``; not allowed with a DataFrame.
    cell_ids : default None
        Cell IDs for sparse ``counts``; not allowed with a DataFrame.
    relative_expression : default True
        If true, the response is ``round(raw/size_factor)``; otherwise ``round(raw)``.
    count_mode : default 'integer'
        ``'integer'`` (counts must be integers) or ``'rounded_reference'`` (non-integer counts
        accepted).

    Returns
    -------
    DataFrame indexed by ``gene_id`` with ``LR``, ``df``, ``p_value``, ``fdr``, ``mean``,
    ``raw_rounded_mean``, ``dispersion``, ``size``, ``reason``; model notes in ``.attrs``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_differential import run_monocle2_differential_gene_test
    >>> de_table = run_monocle2_differential_gene_test(counts_df, metadata, cell_type_column='celltype', size_factors=size_factors, dispersion_function=dispersion_function)
    """
    relative = _flag(relative_expression, 'relative_expression')
    if count_mode not in ('integer', 'rounded_reference'):
        raise ValueError('count_mode must be integer or rounded_reference')
    if not callable(dispersion_function):
        raise ValueError('dispersion_function must be callable')
    if isinstance(counts, pd.DataFrame):
        if gene_ids is not None or cell_ids is not None:
            raise ValueError('DataFrame already supplies IDs')
        genes, cells = _ids(counts.index, 'gene IDs'), _ids(counts.columns, 'cell IDs')
        raw = counts.to_numpy(copy=True)
    elif sparse.issparse(counts):
        genes, cells = _ids(gene_ids, 'gene_ids'), _ids(cell_ids, 'cell_ids')
        raw = counts.copy()
    else:
        raise ValueError('counts must be a DataFrame or sparse matrix with IDs')
    if raw.shape != (len(genes), len(cells)) or not len(genes) or len(cells) < 2:
        raise ValueError('counts shape/IDs disagree or fewer than two cells')
    values = raw.tocoo(copy=False).data if sparse.issparse(raw) else raw
    if values.dtype.kind not in 'iuf' or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('counts must be finite nonnegative real numbers')
    if sparse.issparse(raw):
        # Validate original values before any lossy cast or duplicate summation.
        raw = raw.astype(float).tocsr(copy=True)
        raw.sum_duplicates()
        values = raw.data
        if not np.isfinite(values).all():
            raise ValueError('counts must be finite nonnegative real numbers')
    if count_mode == 'integer' and np.any(values != np.rint(values)):
        raise ValueError('noninteger counts require count_mode=rounded_reference')
    if not isinstance(size_factors, pd.Series) or set(_ids(size_factors.index, 'size factor barcodes')) != set(cells):
        raise ValueError('size_factors must be a barcode-indexed Series matching cells')
    sf = size_factors.loc[cells].to_numpy()
    if sf.dtype.kind not in 'iuf' or not np.isfinite(sf).all() or (sf <= 0).any():
        raise ValueError('size_factors must be finite positive real numbers')
    codes, levels = _groups(metadata, cells, cell_type_column)
    groups = [codes == i for i in range(len(levels))]
    rows = []
    for i in range(len(genes)):
        x = raw.getrow(i).toarray().ravel() if sparse.issparse(raw) else raw[i].astype(float)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            raw_mean = float(np.mean(np.rint(x)))
            y = np.rint(x/sf if relative else x)
            mean = float(y.mean())
        row = dict(LR=np.nan, df=len(levels)-1, p_value=np.nan, fdr=np.nan,
                   mean=mean, raw_rounded_mean=raw_mean, dispersion=np.nan,
                   size=np.nan, reason=None)
        if len(levels) < 2:
            row['reason'] = 'single_group'
        elif not np.isfinite(y).all() or not np.isfinite(raw_mean) or not np.isfinite(mean):
            row['reason'] = 'response_overflow'
        elif not np.any(y):
            # Only an actually zero response guarantees identical likelihoods.
            row.update(LR=0., p_value=1.)
        elif raw_mean == 0:
            # Source hint is NULL here: VGAM negbinomial.size defaults to Inf.
            # Its log-likelihood limit is Poisson, not an alpha<=0 fallback.
            fitted = np.array([y[g].mean() for g in groups])[codes]
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                lr = float(2*np.sum(xlogy(y, fitted) - fitted - xlogy(y, mean) + mean))
            row.update(size=np.inf, reason='source_default_size_infinite')
            if not np.isfinite(lr) or lr < -1e-7:
                row['reason'] = 'likelihood_unavailable'
            else:
                row.update(LR=max(0., lr), p_value=float(chi2.sf(max(0., lr), len(levels)-1)))
        else:
            try:
                alpha = dispersion_function(raw_mean)
                if isinstance(alpha, (bool, np.bool_)) or np.ndim(alpha) != 0:
                    raise ValueError('nonscalar hint')
                alpha = float(alpha)
                row['dispersion'] = alpha
                if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(1/alpha):
                    row['reason'] = 'nonpositive_or_nonfinite_dispersion'
                else:
                    size = 1/alpha
                    row['size'] = size
                    fitted = np.array([y[g].mean() for g in groups])[codes]
                    # Combinatorial terms cancel. log1p avoids p rounding to 1.
                    # xlogy defines 0*log(0)=0 for zero-mean groups (boundary MLE).
                    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                        full = xlogy(y, fitted) - (y+size)*np.log1p(fitted/size)
                        null = xlogy(y, mean) - (y+size)*np.log1p(mean/size)
                        lr = float(2*np.sum(full-null))
                    if not np.isfinite(lr) or lr < -1e-7:
                        row['reason'] = 'likelihood_unavailable'
                    else:
                        row.update(LR=max(0., lr), p_value=float(chi2.sf(max(0., lr), len(levels)-1)))
            except (ValueError, TypeError, OverflowError, FloatingPointError):
                row['reason'] = 'dispersion_hint_unavailable'
        rows.append(row)
    result = pd.DataFrame(rows, index=pd.Index(genes, name='gene_id'))
    result['fdr'] = p_adjust_bh(result.p_value.to_numpy())
    result.attrs.update(model='fixed_size_NB_categorical_vs_intercept',
                        cell_type_column=cell_type_column, group_count=len(levels),
                        relative_expression=relative, bh_scope='finite successful candidate p-values',
                        alpha_zero_policy='unsupported; no Poisson substitution')
    return result


def _r_character(value):
    """R ``as.character`` for one non-missing metadata scalar (1.0 -> '1', TRUE)."""
    if isinstance(value, (bool, np.bool_)):
        return 'TRUE' if value else 'FALSE'
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        v = float(value)
        if not np.isfinite(v):
            return 'NaN' if np.isnan(v) else ('Inf' if v > 0 else '-Inf')
        return str(int(v)) if v.is_integer() else format(v, '.15g')
    return str(value)


def _match_metadata_value(values, target):
    """R ``.match_metadata_value``: ``!is.na(x) & as.character(x) == as.character(t)``."""
    key = _r_character(target)
    return np.array([not pd.isna(v) and _r_character(v) == key
                     for v in pd.Series(values).astype(object)], dtype=bool)


def _two_values(values, name):
    """R ``.validate_two_group_values``: length 2, nonmissing, nzchar(as.character)."""
    if isinstance(values, (str, bytes, Mapping)) or values is None:
        raise ValueError(f'{name} must be a length-2 vector with non-missing values.')
    try:
        values = list(values)
    except TypeError:
        raise ValueError(f'{name} must be a length-2 vector with non-missing values.') from None
    if (len(values) != 2 or any(not pd.api.types.is_scalar(v) or pd.isna(v) for v in values)
            or any(not _r_character(v) for v in values)):
        raise ValueError(f'{name} must be a length-2 vector with non-missing values.')
    return values


def _thresholds(fold_change_threshold, adjusted_p_value_cutoff, pseudocount):
    fc = _number(fold_change_threshold, 'fold_change_cutoff', 1)
    cutoff = _number(adjusted_p_value_cutoff, 'adjusted_p_value_cutoff')
    if not 0 < cutoff <= 1:
        raise ValueError('adjusted_p_value_cutoff must be in (0, 1].')
    return fc, cutoff, _number(pseudocount, 'pseudocount')


def _group_names(group_1_name, group_2_name):
    """R ``.validate_group_names``: two different nonempty strings."""
    if (not isinstance(group_1_name, str) or not isinstance(group_2_name, str)
            or not group_1_name or not group_2_name or group_1_name == group_2_name):
        raise ValueError('group_1_name and group_2_name must be different non-empty strings.')
    return group_1_name, group_2_name


def _resolve_genes(genes, available):
    """R ``.resolve_monocle2_gene_ids``: unique requested IDs present, request order."""
    if genes is None:
        return list(available)
    values = [genes] if isinstance(genes, str) else genes
    try:
        values = list(values)
    except TypeError:
        raise ValueError('genes must be None or a character vector of non-missing gene IDs.') from None
    if any(not isinstance(g, str) or not g for g in values):
        raise ValueError('genes must be None or a character vector of non-missing gene IDs.')
    present = set(available)
    selected = list(dict.fromkeys(g for g in values if g in present))
    if not selected:
        raise ValueError('No genes from genes were found in counts.')
    return selected


def _comparison_inputs(counts, metadata, size_factors, gene_ids, cell_ids, columns):
    """IDs, barcode-aligned metadata and the R ``.validate_size_factors`` check (all cells)."""
    if not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique:
        raise ValueError('metadata must be a DataFrame with unique columns')
    meta_ids = _ids(metadata.index, 'metadata barcodes')
    if isinstance(counts, pd.DataFrame):
        if gene_ids is not None or cell_ids is not None:
            raise ValueError('DataFrame already supplies IDs')
        genes, cells = _ids(counts.index, 'gene IDs'), _ids(counts.columns, 'cell IDs')
    elif sparse.issparse(counts):
        genes, cells = _ids(gene_ids, 'gene_ids'), _ids(cell_ids, 'cell_ids')
        if counts.shape != (len(genes), len(cells)):
            raise ValueError('counts shape/IDs disagree')
    else:
        raise ValueError('counts must be a DataFrame or sparse matrix with IDs')
    if set(meta_ids) != set(cells):
        raise ValueError('metadata barcodes must match counts exactly')
    for argument, column in columns.items():
        if not isinstance(column, str) or not column:
            raise ValueError(f'{argument} must be a single non-empty column name.')
        if column not in metadata:
            raise ValueError(f'{argument} not found in metadata: {column}')
    if not isinstance(size_factors, pd.Series) or set(_ids(size_factors.index, 'size factor barcodes')) != set(cells):
        raise ValueError('size_factors must be a barcode-indexed Series matching all count cells')
    sf = size_factors.loc[cells]
    values = sf.to_numpy()
    if values.dtype.kind not in 'iuf' or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Size_Factor must contain only positive finite numbers.')
    return genes, cells, metadata.loc[cells].copy(deep=True), sf.copy()


def _compare_core(counts, genes, cells, metadata, size_factors, test_genes, order,
                  first, group_1_name, group_2_name, dispersion_function,
                  pseudocount, relative_expression, count_mode):
    """R subset -> differentialGeneTest(~compare_group) -> group statistics.

    ``order`` holds the positions of the subset cells (R column order), ``first``
    marks group-1 cells within that subset and ``test_genes`` the rows tested
    (BH runs over exactly these rows, as in R ``cds_subset[gene_ids, ]``).
    """
    sub_cells = cells[order]
    rows = genes.get_indexer(test_genes)
    if isinstance(counts, pd.DataFrame):
        sub = counts.iloc[rows, order].copy()
        ids = {}
    else:
        sub = counts.tocsr()[rows][:, order].copy()
        ids = dict(gene_ids=pd.Index(test_genes), cell_ids=sub_cells)
    submeta = metadata.iloc[order].copy()
    submeta['compare_group'] = pd.Categorical(np.where(first, group_1_name, group_2_name),
                                              categories=[group_1_name, group_2_name])
    sf = size_factors.iloc[order].copy()
    test = run_monocle2_differential_gene_test(sub, submeta, cell_type_column='compare_group', size_factors=sf,
                                  dispersion_function=dispersion_function, relative_expression=relative_expression,
                                  count_mode=count_mode, **ids)
    raw = sparse.csr_matrix(sub.to_numpy(dtype=float) if isinstance(sub, pd.DataFrame) else sub, dtype=float)
    norm = raw.multiply(1 / sf.to_numpy(dtype=float)[None, :]).tocsr()
    mean1 = np.asarray(norm[:, first].mean(axis=1)).ravel()
    mean2 = np.asarray(norm[:, ~first].mean(axis=1)).ravel()
    with np.errstate(divide='ignore', invalid='ignore'):
        logfc = np.log2((mean1 + pseudocount) / (mean2 + pseudocount))
    return test, mean1, mean2, logfc


def _classify(table, cutoff, fc, group_1_name, group_2_name):
    """R significant / preferred_group / color_group (dplyr case_when, first match)."""
    q, logfc = table['fdr'].to_numpy(dtype=float), table['log2_fc'].to_numpy(dtype=float)
    with np.errstate(invalid='ignore'):
        significant = ~np.isnan(q) & (q < cutoff) & (np.abs(logfc) > np.log2(fc))
        preferred = np.where(logfc > 0, group_1_name, np.where(logfc < 0, group_2_name, 'no_change'))
    color = np.where(significant & (preferred == group_1_name), f'{group_1_name} (sig)',
                     np.where(significant & (preferred == group_2_name), f'{group_2_name} (sig)',
                              'Not significant'))
    return significant, preferred.astype(object), color.astype(object)


@sctidy_io
@single_threaded
def compare_monocle2_groups(counts, metadata, *, group_1, group_2,
                             size_factors, dispersion_function, cell_type_column='celltype',
                             state_column='State', group_1_name=None, group_2_name=None,
                             fold_change_cutoff=1.5, adjusted_p_value_cutoff=0.05,
                             pseudocount=0.1, gene_ids=None, cell_ids=None,
                             relative_expression=True, count_mode='integer'):
    """R ``compare_monocle2_groups``: two (cell type, state) groups, ~compare_group NB LRT.

    Selection, default names, normalized means, log2_fc, significance and the
    sorted ``significant_genes`` follow the R wrapper. Labels are matched as R
    ``as.character`` (State 1 matches selector '1'). The test is
    :func:`run_monocle2_differential_gene_test` on the subset cells (fixed size from
    ``dispersion_function(mean(round(raw)))``, closed-form categorical MLE),
    BH over the successfully tested genes; failed tests are status 'FAIL' with
    p_value = fdr = 1 (R pval = qval = 1) (``reason`` says why). Returns one dict keyed like the R
    list; ``cds_subset`` is not duplicated: ``subset_cell_ids`` names its cells.

    Parameters
    ----------
    counts : required
        Raw counts: genes x cells DataFrame, or sparse matrix with ``gene_ids``/``cell_ids``.
    metadata : required
        Cell metadata DataFrame with barcodes exactly matching the counts; must contain
        ``cell_type_column`` and ``state_column``.
    group_1 : required
        Required keyword. Length-2 ``(cell type, State)`` selector for group 1.
    group_2 : required
        Required keyword. Length-2 ``(cell type, State)`` selector for group 2; must differ from
        and not overlap group 1.
    size_factors : required
        Required keyword. Positive barcode-indexed Series for all count cells.
    dispersion_function : required
        Required keyword. Callable mapping raw rounded mean to dispersion alpha.
    cell_type_column : default 'celltype'
        Metadata column matched against the first selector element.
    state_column : default 'State'
        Metadata column matched against the second selector element.
    group_1_name : default None
        Label for group 1; ``None`` uses ``<celltype>_State<state>``.
    group_2_name : default None
        Label for group 2; ``None`` uses ``<celltype>_State<state>``. Names must differ.
    fold_change_cutoff : default 1.5
        Fold change (>= 1); significant genes need ``abs(log2_fc) > log2(threshold)``.
    adjusted_p_value_cutoff : default 0.05
        Significance cutoff in (0, 1]; significant genes need ``fdr < cutoff``.
    pseudocount : default 0.1
        Pseudocount added to both group means in ``log2_fc``.
    gene_ids : default None
        Gene IDs for sparse ``counts``.
    cell_ids : default None
        Cell IDs for sparse ``counts``.
    relative_expression : default True
        Passed to the NB test (divide by size factors before rounding).
    count_mode : default 'integer'
        ``'integer'`` or ``'rounded_reference'``.

    Returns
    -------
    dict with ``differential_result`` (all genes: ``gene``, ``status``, ``family``, ``p_value``,
    ``fdr``, test diagnostics, ``mean_<group>`` columns, ``log2_fc``, ``significant``,
    ``preferred_group``, ``color_group``), ``significant_genes`` (sorted by ``fdr``, then
    descending ``abs(log2_fc)``), ``group_info``, ``subset_cell_ids``, ``comparison`` and
    ``parameters``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_differential import compare_monocle2_groups
    >>> group_de = compare_monocle2_groups(counts_df, metadata, group_1=('T cell', '1'), group_2=('T cell', '2'), size_factors=size_factors, dispersion_function=dispersion_function)
    """
    group_1 = _two_values(group_1, 'group_1')
    group_2 = _two_values(group_2, 'group_2')
    if [_r_character(v) for v in group_1] == [_r_character(v) for v in group_2]:
        raise ValueError('group_1 and group_2 must define different celltype-state combinations.')
    fc, cutoff, pc = _thresholds(fold_change_cutoff, adjusted_p_value_cutoff, pseudocount)
    genes, cells, meta, sf = _comparison_inputs(
        counts, metadata, size_factors, gene_ids, cell_ids,
        {'cell_type_column': cell_type_column, 'state_column': state_column})
    m1 = (_match_metadata_value(meta[cell_type_column], group_1[0])
          & _match_metadata_value(meta[state_column], group_1[1]))
    m2 = (_match_metadata_value(meta[cell_type_column], group_2[0])
          & _match_metadata_value(meta[state_column], group_2[1]))
    if np.any(m1 & m2):
        raise ValueError('group_1 and group_2 must not select overlapping cells.')
    if not m1.any() or not m2.any():
        raise ValueError('No cells were found for one or both requested celltype-state groups.')
    if group_1_name is None:
        group_1_name = f'{_r_character(group_1[0])}_State{_r_character(group_1[1])}'
    if group_2_name is None:
        group_2_name = f'{_r_character(group_2[0])}_State{_r_character(group_2[1])}'
    g1, g2 = _group_names(group_1_name, group_2_name)
    order = np.flatnonzero(m1 | m2)  # R cds[, selected_cells] keeps original order
    test, mean1, mean2, logfc = _compare_core(
        counts, genes, cells, meta, sf, list(genes), order, m1[order], g1, g2,
        dispersion_function, pc, relative_expression, count_mode)
    diagnostics = test.drop(columns=['p_value', 'fdr'])
    ok = test.p_value.notna().to_numpy()
    # R differentialGeneTest: FAIL rows carry pval = qval = 1 (here p_value = fdr = 1), outside the BH set.
    result = pd.DataFrame({'gene': list(genes),
                           'status': np.where(ok, 'OK', 'FAIL').astype(object),
                           'family': 'negbinomial_size',
                           'p_value': np.where(ok, test.p_value.to_numpy(), 1.),
                           'fdr': np.where(ok, test.fdr.to_numpy(), 1.)},
                          index=test.index)
    result = pd.concat([result, diagnostics], axis=1)
    result[f'mean_{g1}'] = mean1
    result[f'mean_{g2}'] = mean2
    result['log2_fc'] = logfc
    result['significant'], result['preferred_group'], result['color_group'] = _classify(result, cutoff, fc, g1, g2)
    sig = result.loc[result.significant.to_numpy()]
    # R dplyr::arrange(qval, desc(abs(log2_fc))) (qval = fdr here) is stable on ties.
    sig = sig.iloc[np.lexsort((-np.abs(sig.log2_fc.to_numpy()), sig.fdr.to_numpy()))].copy()
    group_info = pd.DataFrame({'group': [g1, g2], 'cell_type': [group_1[0], group_2[0]],
                               'state': [group_1[1], group_2[1]],
                               'cells': [int(m1.sum()), int(m2.sum())]})
    return {'differential_result': result, 'significant_genes': sig,
            'group_info': group_info, 'subset_cell_ids': list(cells[order]),
            'comparison': f'{g1}_vs_{g2}',
            'parameters': {'fold_change_cutoff': fc, 'adjusted_p_value_cutoff': cutoff,
                           'pseudocount': pc, 'log2_fc_direction': 'group_1_over_group_2'}}


@single_threaded
def compare_monocle2_states(counts, metadata, *, state_values, size_factors,
                            dispersion_function, genes=None, state_column='State',
                            fold_change_cutoff=1.5, gene_detection_minimum_expression=0.2,
                            adjusted_p_value_cutoff=0.01, group_1_name=None, group_2_name=None,
                            pseudocount=0.1, gene_ids=None, cell_ids=None,
                            relative_expression=True, count_mode='integer'):
    """R ``compare_monocle2_states``: two States, ~compare_group NB LRT on ``genes`` only.

    Unlike :func:`compare_monocle2_groups`, cells are selected by State alone,
    only ``genes`` (R ``gene_ids``; unique, present, request order) are tested,
    so BH covers exactly those genes, and one flat DataFrame is returned:
    gene, mean_group1, mean_group2, log2_fc, fdr, preferred_group, significant,
    color_group. ``gene_detection_minimum_expression`` is validated only: R
    ``detectGenes`` annotates num_cells_expressed, which this result never uses.
    Failed tests get fdr = 1 as in R (listed in ``attrs['failed_genes']``).

    Parameters
    ----------
    counts : required
        Raw counts: genes x cells DataFrame, or sparse matrix with ``gene_ids``/``cell_ids``.
    metadata : required
        Cell metadata DataFrame with barcodes exactly matching the counts.
    state_values : required
        Required keyword. Two different State values (group 1, group 2), matched as R
        ``as.character``.
    size_factors : required
        Required keyword. Positive barcode-indexed Series for all count cells.
    dispersion_function : required
        Required keyword. Callable mapping raw rounded mean to dispersion alpha.
    genes : default None
        Gene IDs to test; absent IDs are dropped, duplicates removed, request order kept (none
        present raises). ``None`` tests all genes.
    state_column : default 'State'
        Metadata column holding States.
    fold_change_cutoff : default 1.5
        Fold change (>= 1); significant genes need ``abs(log2_fc) > log2(threshold)``.
    gene_detection_minimum_expression : default 0.2
        Validated as a number only; it does not affect the result (R ``detectGenes`` annotation is
        unused).
    adjusted_p_value_cutoff : default 0.01
        Significance cutoff in (0, 1].
    group_1_name : default None
        Label for the first State; ``None`` uses ``State_<s>``.
    group_2_name : default None
        Label for the second State; ``None`` uses ``State_<s>``.
    pseudocount : default 0.1
        Pseudocount added to both means in ``log2_fc``.
    gene_ids : default None
        Gene IDs for sparse ``counts``.
    cell_ids : default None
        Cell IDs for sparse ``counts``.
    relative_expression : default True
        Passed to the NB test.
    count_mode : default 'integer'
        ``'integer'`` or ``'rounded_reference'``.

    Returns
    -------
    DataFrame indexed by ``gene_id`` with ``gene``, ``mean_group1``, ``mean_group2``, ``log2_fc``,
    ``fdr``, ``preferred_group``, ``significant``, ``color_group``; comparison details in
    ``.attrs``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_differential import compare_monocle2_states
    >>> state_de = compare_monocle2_states(counts_df, metadata, state_values=['1', '2'], size_factors=size_factors, dispersion_function=dispersion_function)
    """
    states = _two_values(state_values, 'state_values')
    if _r_character(states[0]) == _r_character(states[1]):
        raise ValueError('state_values must contain two different states.')
    fc, cutoff, pc = _thresholds(fold_change_cutoff, adjusted_p_value_cutoff, pseudocount)
    _number(gene_detection_minimum_expression, 'gene_detection_minimum_expression')
    all_genes, cells, meta, sf = _comparison_inputs(
        counts, metadata, size_factors, gene_ids, cell_ids, {'state_column': state_column})
    selected = _resolve_genes(genes, all_genes)
    if group_1_name is None:
        group_1_name = f'State_{_r_character(states[0])}'
    if group_2_name is None:
        group_2_name = f'State_{_r_character(states[1])}'
    g1, g2 = _group_names(group_1_name, group_2_name)
    m1 = _match_metadata_value(meta[state_column], states[0])
    m2 = _match_metadata_value(meta[state_column], states[1])
    if np.any(m1 & m2):
        raise ValueError('state_values must not select overlapping cells.')
    if not m1.any() or not m2.any():
        raise ValueError('No cells were found for one or both requested states.')
    # R cds[, c(cells_group_1, cells_group_2)]: group-1 block first.
    order = np.concatenate([np.flatnonzero(m1), np.flatnonzero(m2)])
    first = np.arange(len(order)) < int(m1.sum())
    test, mean1, mean2, logfc = _compare_core(
        counts, all_genes, cells, meta, sf, selected, order, first, g1, g2,
        dispersion_function, pc, relative_expression, count_mode)
    ok = test.p_value.notna().to_numpy()
    out = pd.DataFrame({'gene': selected, 'mean_group1': mean1, 'mean_group2': mean2,
                        'log2_fc': logfc, 'fdr': np.where(ok, test.fdr.to_numpy(), 1.)},
                       index=pd.Index(selected, name='gene_id'))
    significant, preferred, color = _classify(out, cutoff, fc, g1, g2)
    out['preferred_group'] = preferred
    out['significant'] = significant
    out['color_group'] = color
    out.attrs.update(comparison=f'{g1}_vs_{g2}', group_names=[g1, g2],
                     cells=[int(m1.sum()), int(m2.sum())],
                     model='fixed_size_NB_categorical_vs_intercept',
                     bh_scope='selected genes, successful tests',
                     failed_genes=[g for g, good in zip(selected, ok) if not good],
                     failed_fdr='1 (R differentialGeneTest FAIL convention)', pseudocount=pc,
                     fold_change_cutoff=fc, adjusted_p_value_cutoff=cutoff,
                     log2_fc_direction='group_1_over_group_2')
    return out


@sctidy_io
@single_threaded
def add_monocle2_custom_group(data, state_to_group, *, output_column='custom_group',
                              default_group_label=None, state_column='State',
                              overwrite=True, inplace=False):
    """Map states on an AnnData or a trajectory dict containing ``cds``.

    Only the requested obs column is replaced; no trajectory is recomputed.
    States are looked up by their R ``as.character`` label (State 1 or 1.0 -> '1');
    unmapped states keep that label unless ``default_group_label`` is given.

    Parameters
    ----------
    data : required
        AnnData, ``sctidy_object``, or a trajectory dict containing ``cds`` (one of those objects).
        Backed or empty objects are rejected.
    state_to_group : required
        Non-empty mapping from State labels (non-empty strings) to group labels (non-empty
        strings).
    output_column : default 'custom_group'
        Name of the ``obs`` column written.
    default_group_label : default None
        Label for unmapped States; ``None`` keeps the State label itself.
    state_column : default 'State'
        ``obs`` column holding States; must exist with no NA.
    overwrite : default True
        Python bool; if false, an existing ``output_column`` raises.
    inplace : default False
        Python bool; if true, modify ``data`` and return it.

    Returns
    -------
    the updated object of the same kind (AnnData, ``sctidy_object``, or trajectory dict with
    updated ``cds``).

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_differential import add_monocle2_custom_group
    >>> grouped = add_monocle2_custom_group(adata, {'1': 'early', '2': 'fate_a', '3': 'fate_b'}, output_column='custom_group')
    """
    from copy import deepcopy
    from sctidy.core._adata_utils import _native_adata as _native
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.core.single_cell import set_metadata

    for name, value in (('overwrite', overwrite), ('inplace', inplace)):
        if type(value) is not bool:
            raise TypeError(f'{name} must be Python bool')
    if (not isinstance(state_to_group, Mapping) or not state_to_group or
            any(not isinstance(k, str) or not k or
                not isinstance(v, str) or not v for k, v in state_to_group.items())):
        raise ValueError('state_to_group must map non-empty string states to non-empty labels')
    if default_group_label is not None and (not isinstance(default_group_label, str) or not default_group_label):
        raise ValueError('default_group_label must be None or one non-empty string')
    if not isinstance(output_column, str) or not output_column:
        raise ValueError('output_column must be a single non-empty string.')
    is_dict = isinstance(data, dict)
    if is_dict and 'cds' not in data:
        raise ValueError('trajectory dict must contain cds')
    original = data['cds'] if is_dict else data
    a = _native(original)
    if state_column not in a.obs or a.obs[state_column].isna().any():
        raise ValueError('state_column must name complete state metadata')
    states = [_r_character(v) for v in a.obs[state_column].tolist()]
    values = [state_to_group.get(s, s if default_group_label is None else default_group_label) for s in states]
    frame = pd.DataFrame({'obs_id': a.obs_names, output_column: values})
    result = set_metadata(a, frame, columns=[output_column], overwrite=overwrite, inplace=inplace)
    if isinstance(original, sctidy_object):
        result = original if inplace else sctidy_object(result)
    if not is_dict:
        return result
    if inplace:
        return data
    copied = deepcopy({k: v for k, v in data.items() if k != 'cds'})
    copied['cds'] = result
    return copied




@sctidy_io
@single_threaded
def select_monocle2_ordering_genes(prepared, *, cell_type_column='celltype',
                                   mean_expression_cutoff=0.1,
                                   dispersion_threshold_multiplier=1.,
                                   max_variable_genes_for_de_test=2000,
                                   adjusted_p_value_cutoff=0.05,
                                   relative_expression=True, count_mode='integer'):
    """R-wrapper HVG -> one relaxation -> DE cap -> BH/FDR -> HVG fallback.

    HVGs are ranked by empirical dispersion (stable ties); fallback without significance
    uses the first 1000 of that ranking.
    Single group uses all HVGs with warning (explicit failed-DE policy).
    No hidden file writes or generic-formula support.

    Parameters
    ----------
    prepared : required
        ``prepare_monocle2`` result (statistics-only is enough) with ``feature_stats``,
        ``dispersion_fit`` (status ``'ok'`` required), ``counts``, ``gene_ids``, ``cell_ids``,
        ``metadata``, ``size_factors``.
    cell_type_column : default 'celltype'
        Metadata group column for the DE test.
    mean_expression_cutoff : default 0.1
        HVG minimum mean expression.
    dispersion_threshold_multiplier : default 1.0
        HVG dispersion multiplier relative to the fitted trend.
    max_variable_genes_for_de_test : default 2000
        Integer >= 1; at most this many HVGs (highest empirical dispersion, stable ties) are
        tested.
    adjusted_p_value_cutoff : default 0.05
        Value in [0, 1]; genes with ``fdr`` below it are selected.
    relative_expression : default True
        Passed to the DE test.
    count_mode : default 'integer'
        Passed to the DE test.

    Returns
    -------
    dict with ``ordering_genes``, ``highly_variable_genes``, ``de_genes``, ``differential_test``,
    ``feature_stats``, ``hvg_selection``, ``selection_policy`` and ``parameters``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_differential import select_monocle2_ordering_genes
    >>> ordering_genes = select_monocle2_ordering_genes(prepared, cell_type_column='celltype')
    """
    cap = _integer(max_variable_genes_for_de_test, 'max_variable_genes_for_de_test', 1)
    cutoff = _number(adjusted_p_value_cutoff, 'adjusted_p_value_cutoff')
    if cutoff > 1:
        raise ValueError('adjusted_p_value_cutoff must be between 0 and 1')
    hvg = select_monocle2_hvgs(prepared['feature_stats'],
                              mean_expression_cutoff=mean_expression_cutoff,
                              dispersion_threshold_multiplier=dispersion_threshold_multiplier,
                              relax_if_fewer_than=50)
    if hvg['relaxed']:
        warnings.warn('Fewer than 50 HVGs: halved both thresholds once.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    genes = hvg['genes']
    if not genes:
        raise ValueError('no highly variable genes after one relaxation')
    # Rank HVGs by empirical dispersion (stable ties) as the R wrapper does, so the
    # DE cap and the first-1000 fallback keep the most variable genes.
    genes = prepared['feature_stats'].loc[genes, 'dispersion_empirical'].sort_values(
        ascending=False, kind='stable').index.tolist()
    candidates = genes[:cap]
    fit = prepared['dispersion_fit']
    if fit.get('status') != 'ok' or fit.get('coefficients') is None:
        raise ValueError('dispersion trend unavailable; automatic DE cannot proceed')
    trend = monocle2_dispersion_function(fit)
    loc = prepared['gene_ids'].get_indexer(candidates)
    if np.any(loc < 0):
        raise ValueError('HVG candidates absent from prepared counts')
    matrix = prepared['counts'][loc]
    if not sparse.issparse(matrix):
        matrix = pd.DataFrame(matrix, index=candidates, columns=prepared['cell_ids'])
        ids = {}
    else:
        ids = dict(gene_ids=candidates, cell_ids=prepared['cell_ids'])
    de = run_monocle2_differential_gene_test(matrix, prepared['metadata'], cell_type_column=cell_type_column,
                                size_factors=prepared['size_factors'], dispersion_function=trend,
                                relative_expression=relative_expression, count_mode=count_mode, **ids)
    selected = de.index[de.fdr < cutoff].tolist()
    policy = 'significant_DE'
    if de.attrs['group_count'] < 2 or not de.p_value.notna().any():
        selected, policy = genes.copy(), 'HVG_fallback_DE_unavailable'
        warnings.warn('DE unavailable (single group or no successful tests); using all HVGs.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    elif not selected:
        selected, policy = genes[:1000], 'HVG_first1000_no_significance'
        warnings.warn('No significant ordering genes; using the 1000 most dispersed HVGs.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    return {'ordering_genes': selected, 'highly_variable_genes': genes,
            'de_genes': candidates, 'differential_test': de,
            'feature_stats': prepared['feature_stats'].copy(deep=True),
            'hvg_selection': hvg, 'selection_policy': policy,
            'parameters': dict(cell_type_column=cell_type_column,
                               max_variable_genes_for_de_test=cap,
                               adjusted_p_value_cutoff=cutoff,
                               relative_expression=relative_expression, count_mode=count_mode)}
