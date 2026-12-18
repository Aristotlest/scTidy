"""Bulk DESeq2: raw-count group comparisons following r_scripts/run_bulk_deseq2.R."""
import math

import numpy as np
import pandas as pd

from sctidy.core._threads import single_threaded
from sctidy.stats.bulk_limma import (
    _bulk_frames,
    _tag_species,
    _check_deg_options,
    _check_label_cutoffs,
    _expression_volcano,
    _ids,
)
from sctidy.core._boundary import sctidy_io
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from sctidy.core.tidy_dict import sctidy_dict

__all__ = ['run_bulk_deseq2']

_COLUMNS = {'base_mean': 'baseMean', 'log2_fold_change': 'log2FoldChange', 'lfc_se': 'lfcSE',
            'stat': 'stat', 'p_value': 'pvalue', 'fdr': 'padj'}


def _ratio_size_factors(counts):
    """DESeq2 ``estimateSizeFactorsForMatrix(type = "ratio")`` (the ``DESeq()`` default).

    ``counts`` is genes x samples. No geometric-mean rescaling, as in DESeq2.
    """
    from sctidy._kernels.deseq2_size_factors import _libm, _r_median
    from sctidy._kernels.glmgampoi_overdisp import _r_rowmeans
    x = np.asarray(counts, dtype=float)
    with np.errstate(divide='ignore'):
        logs = np.where(x > 0, _libm(np.where(x > 0, x, 1.0), math.log), -np.inf)
    log_geo_means = _r_rowmeans(logs)
    finite = np.isfinite(log_geo_means)
    if not finite.any():
        raise ValueError('every gene contains at least one zero; DESeq2 ratio size factors '
                         'cannot be computed')
    factors = np.empty(x.shape[1])
    for j in range(x.shape[1]):
        use = finite & (x[:, j] > 0)
        factors[j] = math.exp(_r_median(logs[use, j] - log_geo_means[use]))
    return factors


def _parse_comparisons(comparisons, levels):
    if (isinstance(comparisons, str) or not hasattr(comparisons, '__iter__')):
        raise ValueError("comparisons must be a non-empty sequence of unique 'A - B' strings")
    comparisons = list(comparisons)
    if not comparisons or any(not isinstance(c, str) for c in comparisons) \
            or len(set(comparisons)) != len(comparisons):
        raise ValueError("comparisons must be a non-empty sequence of unique 'A - B' strings")
    pairs = {}
    for text in comparisons:
        parts = [p.strip() for p in text.split('-')]
        if len(parts) != 2 or not all(p in levels for p in parts) or parts[0] == parts[1]:
            raise ValueError(f"comparison {text!r} must be 'A - B' with two different groups "
                             f"among: {', '.join(levels)}")
        pairs[text] = tuple(parts)
    return pairs


@sctidy_io
@single_threaded
def run_bulk_deseq2(counts, samples=None, comparisons=None, *, condition, biological_unit,
                    log2_fc_cutoff=np.log2(1.5), p_value_cutoff=0.05, p_value_column='fdr',
                    label_log2_fc_up=None, label_log2_fc_down=None) -> 'sctidy_dict':
    """DESeq2 Wald group comparisons on raw bulk counts, as in run_bulk_deseq2.R.

    Parameters
    ----------
    counts : required
        Genes x samples DataFrame of finite nonnegative integer raw counts, or a bulk
        ``sctidy_object``/AnnData with ``value_type='counts'``.
    samples : default None
        Sample-indexed metadata DataFrame whose IDs match the count columns exactly; may be
        ``None`` for a bulk object (its ``obs`` is used).
    comparisons : default None
        Required non-empty sequence of unique ``'A - B'`` strings (A over B); A and B are different
        groups. Group names containing ``-`` are rejected.
    condition : required
        Metadata column of nonempty string group labels; at least two groups and more samples than
        groups.
    biological_unit : required
        Metadata column of unique nonempty string biological unit IDs.
    log2_fc_cutoff : default np.log2(1.5)
        Nonnegative absolute log2 fold change used for ``regulation`` labels and volcano lines.
    p_value_cutoff : default 0.05
        P-value threshold in (0, 1) for ``regulation`` labels; also the DESeq2 ``results`` alpha
        for independent filtering.
    p_value_column : default 'fdr'
        ``'fdr'`` (DESeq2 ``padj``) or ``'p_value'``, the column compared to ``p_value_cutoff``.
    label_log2_fc_up : default None
        Optional nonnegative threshold; significant genes with log2 fold change >= this are
        labelled on the volcano.
    label_log2_fc_down : default None
        Optional nonnegative threshold; significant genes with log2 fold change <= -this are
        labelled on the volcano.

    Returns
    -------
    dict with ``df`` (per-comparison tables with ``gene_id``, ``base_mean``, ``log2_fold_change``,
    ``lfc_se``, ``stat``, ``p_value``, ``fdr``, ``fold_change``, ``regulation``), ``plot``
    (per-comparison plotnine volcano), ``size_factors``, ``design``, ``sample_metadata``,
    ``diagnostics`` and ``backend``. For a bulk object input, each ``df`` table records the
    object's species (``uns['sctidy']['species']``, see ``set_species``) in ``attrs['species']``,
    which ``run_overrepresentation_analysis`` and ``convert_gene_ids_to_symbol`` read.

    Examples
    --------
    >>> from sctidy.stats.bulk_deseq2 import run_bulk_deseq2
    >>> deseq2_res = run_bulk_deseq2(bulk_counts, sample_table, ['treated - control'], condition='condition', biological_unit='donor')
    """
    from sctidy._vendor import deseq2
    from sctidy._vendor.deseq2._core import _pvalue_adjustment
    from sctidy._vendor.tmm import validate_counts

    _check_deg_options(log2_fc_cutoff, p_value_cutoff, p_value_column)
    if not p_value_cutoff < 1:
        raise ValueError('p_value_cutoff is the DESeq2 results alpha and must be < 1')
    _check_label_cutoffs(label_log2_fc_up, label_log2_fc_down)
    source = counts
    counts, samples = _bulk_frames(counts, samples, 'counts', role='counts', counts=True)
    if comparisons is None:
        raise ValueError("comparisons are required, e.g. ['B - A']")
    if not isinstance(counts, pd.DataFrame) or not isinstance(samples, pd.DataFrame):
        raise TypeError('counts and samples must be DataFrames')
    a = np.asarray(validate_counts(counts), dtype=float)
    _ids(pd.Index(counts.index), 'gene IDs')
    _ids(samples.index, 'metadata samples')
    if (samples.columns.has_duplicates
            or any(not isinstance(c, str) or not c.strip() for c in (condition, biological_unit))
            or condition == biological_unit):
        raise ValueError('metadata roles/columns conflict')
    if set(samples.index) != set(counts.columns):
        raise ValueError('metadata and counts must have exactly matching sample IDs')
    meta = samples.loc[counts.columns].copy(deep=True)
    for column in (condition, biological_unit):
        if column not in meta or any(not isinstance(v, str) or not v.strip() for v in meta[column]):
            raise ValueError('metadata requires nonmissing string condition and biological units')
    if meta[biological_unit].duplicated().any():
        raise ValueError('independent biological units must be unique')
    labels = meta[condition].to_numpy()
    levels = sorted(set(labels))
    if len(levels) < 2:
        raise ValueError('at least two groups are required')
    if any('-' in g for g in levels):
        raise ValueError("group names containing '-' are ambiguous in comparisons; rename them")
    pairs = _parse_comparisons(comparisons, levels)

    # design = ~ group: intercept + treatment coding, first (sorted) level as reference.
    design = pd.DataFrame({'intercept': 1.0}, index=meta.index)
    for g in levels[1:]:
        design[g] = (labels == g).astype(float)
    x = design.to_numpy()
    if np.linalg.matrix_rank(x) < x.shape[1] or len(x) <= x.shape[1]:
        raise ValueError('more samples than groups are required for DESeq2 dispersion estimation')
    size_factors = _ratio_size_factors(a)
    samples_by_genes = a.T
    # results() applies the two-group Cook heuristic when the design is one two-level factor.
    two_group = len(levels) == 2

    tables, plots, diagnostics = {}, {}, {}
    for name, (up, down) in pairs.items():
        vector = np.array([0.0] + [1.0 if g == up else -1.0 if g == down else 0.0
                                   for g in levels[1:]])
        fit = deseq2.deseq2_wald(samples_by_genes, x, vector, float(p_value_cutoff),
                                 size_factors=size_factors, cooks_two_group_heuristic=two_group)
        res = {k: np.asarray(v, dtype=float).copy() for k, v in fit['results'].items()}
        # Character contrast (contrastAllZeroCharacter): genes whose A and B samples are all zero
        # get LFC 0, stat 0, p 1; numeric contrasts that use the reference level skip this.
        # results() runs cleanContrast before the Cook filter, so Cook outliers among them keep
        # LFC 0 and stat 0 with p NA.
        in_pair = np.isin(labels, [up, down])
        zero = (a[:, in_pair].sum(axis=1) == 0) & ~fit['genes']['all_zero']
        if zero.any():
            res['log2FoldChange'][zero] = 0.0
            res['stat'][zero] = 0.0
            res['pvalue'][zero & ~fit['genes']['cooks_outlier']] = 1.0
            res['padj'] = _pvalue_adjustment(res['baseMean'], res['pvalue'], p_value_cutoff)[0]
        table = pd.DataFrame({'gene_id': counts.index.astype(str)})
        for column, key in _COLUMNS.items():
            table[column] = res[key]
        table['fold_change'] = 2.0 ** table['log2_fold_change']
        p = table[p_value_column].to_numpy()
        lfc = table['log2_fold_change'].to_numpy()
        with np.errstate(invalid='ignore'):
            significant = ~np.isnan(p) & (p < p_value_cutoff) & ~np.isnan(lfc)
            regulation = np.where(significant & (lfc > 0) & (lfc >= log2_fc_cutoff), 'up',
                                  np.where(significant & (lfc < 0) & (lfc <= -log2_fc_cutoff),
                                           'down', 'not_significant'))
        table['regulation'] = regulation
        tables[name] = table
        plot_table = table.assign(log_fc=table['log2_fold_change'])
        plots[name] = _expression_volcano(plot_table, name, p_value_column, p_value_cutoff,
                                          log2_fc_cutoff, {up: 1, down: -1},
                                          label_log2_fc_up, label_log2_fc_down)
        diagnostics[name] = {'contrast': (up, down), 'contrast_all_zero_genes': int(zero.sum()),
                             'cooks_outlier_genes': int(fit['genes']['cooks_outlier'].sum()),
                             'dispersion_trend': dict(fit['trend'])}
    _tag_species(tables, source)
    return {'df': tables, 'plot': plots,
            'size_factors': pd.Series(size_factors, index=counts.columns.copy(), name='size_factor'),
            'design': design, 'sample_metadata': meta, 'diagnostics': diagnostics,
            'backend': {'implementation': 'sctidy._vendor.deseq2', 'version': deseq2.VERSION,
                        'size_factor_type': 'ratio', 'cooks_two_group_heuristic': two_group}}
