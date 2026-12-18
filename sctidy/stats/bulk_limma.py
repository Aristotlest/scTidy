"""Bulk limma: raw-count TMM/voom and continuous group/explicit-design models."""
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from sctidy._vendor.limma import voom, lm_fit, contrasts_fit, e_bayes

from sctidy._vendor.tmm import tmm_normalization, filter_by_cpm
from sctidy._vendor.expression_filter import filter_by_expr, required_sample_support
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core._species import tag_table_species
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from sctidy.core.tidy_dict import sctidy_dict

__all__ = ["as_expression_matrix", "run_bulk_limma", "run_bulk_limma_expression",
           "run_bulk_limma_design"]


def _tag_species(tables, data):
    """Copy the species recorded on a bulk object to every result table (``attrs['species']``)."""
    for table in tables.values():
        tag_table_species(table, data)


def _bulk_frames(data, samples, data_name, *, role, counts):
    """DataFrames from a bulk sctidy_object/AnnData; DataFrames pass through.

    Returns (genes x samples values, sample metadata). Counts paths require
    value_type='counts'; continuous paths reject raw counts."""
    if isinstance(data, pd.DataFrame):
        return data, samples
    adata = getattr(data, '_adata', data)
    record = getattr(adata, 'uns', {}).get('sctidy') if hasattr(adata, 'uns') else None
    if not hasattr(adata, 'obs_names') or not isinstance(record, dict) or record.get('data_type') != 'bulk':
        raise TypeError(f'{data_name} must be a DataFrame or a bulk sctidy_object/AnnData '
                        "(read_sc_object(..., platform='bulk') or aggregate_pseudobulk)")
    value_type = record.get('value_type')
    if counts and value_type != 'counts':
        raise ValueError(f"this raw-count path needs a bulk object with value_type='counts'; got {value_type!r}")
    if not counts and value_type == 'counts':
        raise ValueError("raw counts need the TMM/voom path: use run_bulk_limma, "
                         "or a bulk object with a continuous value_type")
    from scipy import sparse
    matrix = adata.layers['counts'] if counts and 'counts' in adata.layers else adata.X
    matrix = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    if counts:
        matrix = matrix.astype(np.int64) if np.equal(matrix, np.floor(matrix)).all() else matrix
    frame = pd.DataFrame(matrix.T, index=pd.Index(adata.var_names.astype(str)),
                         columns=pd.Index(adata.obs_names.astype(str)))
    if samples is None:
        samples = adata.obs.copy()
        samples.index = samples.index.astype(str)
    return frame, samples


def _value_type(data):
    record = getattr(getattr(data, '_adata', data), 'uns', None)
    record = record.get('sctidy') if isinstance(record, dict) or hasattr(record, 'get') else None
    return record.get('value_type') if isinstance(record, dict) else None


def _ids(values, label):
    if len(values) == 0 or any(not isinstance(v, str) or not v.strip() for v in values) or values.has_duplicates:
        raise ValueError(f'{label} must be unique nonempty string IDs')


@single_threaded
def as_expression_matrix(expression_data, gene_column=0, log_transform=False):
    """Convert an expression DataFrame to a genes x samples float DataFrame.

    Port of r_scripts as_expression_matrix.R. ``gene_column`` is a column name
    or a 0-based position (R uses 1-based; the default first column matches R's
    ``gene_column = 1``). Gene IDs may be strings or integers and become string
    index labels; float/bool gene IDs are rejected instead of relying on R's
    as.character formatting. Sample columns must be real numeric (not bool or
    complex) and finite. ``log_transform=True`` applies log2(x + 1) and requires
    non-negative values. Gene and sample order are preserved; no data is saved.
    Returns a new DataFrame (index = gene IDs, columns = sample names).

    Parameters
    ----------
    expression_data : required
        DataFrame with at least one row, a gene ID column and at least one finite real numeric
        sample column; column names must be unique nonempty strings.
    gene_column : default 0
        Column name or 0-based position of the gene IDs (strings or integers, unique, nonempty).
    log_transform : default False
        Bool; ``True`` applies log2(x + 1) and requires nonnegative values.

    Returns
    -------
    DataFrame of genes (string index) x samples.

    Examples
    --------
    >>> from sctidy.stats.bulk_limma import as_expression_matrix
    >>> expr_matrix = as_expression_matrix(expression_table, gene_column='gene_id', log_transform=True)
    """
    if (not isinstance(expression_data, pd.DataFrame) or expression_data.shape[0] == 0
            or expression_data.shape[1] < 2):
        raise ValueError('expression_data needs at least one row, one gene column and one sample column.')
    names = list(expression_data.columns)
    if (any(not isinstance(c, str) or not c.strip() for c in names)
            or len(set(names)) != len(names)):
        raise ValueError('Column names must be non-empty and unique.')
    if not isinstance(log_transform, (bool, np.bool_)):
        raise ValueError('log_transform must be TRUE or FALSE.')
    if (isinstance(gene_column, (int, np.integer)) and not isinstance(gene_column, (bool, np.bool_))
            and 0 <= gene_column < len(names)):
        index = int(gene_column)
    elif isinstance(gene_column, str) and gene_column in names:
        index = names.index(gene_column)
    else:
        raise ValueError('gene_column must be a single valid column name or 0-based integer position.')
    genes = expression_data.iloc[:, index]
    if isinstance(genes.dtype, pd.CategoricalDtype):
        genes = genes.astype(object)
    values = genes.tolist()
    if any(v is None or (not isinstance(v, (str, int, np.integer)) or isinstance(v, (bool, np.bool_)))
           for v in values):
        raise ValueError('Gene IDs must be non-missing strings or integers.')
    gene_ids = [str(v) for v in values]
    if any(not g.strip() for g in gene_ids) or len(set(gene_ids)) != len(gene_ids):
        raise ValueError('Gene IDs must be non-missing, non-empty and unique.')
    samples = expression_data.drop(columns=names[index])
    if any(dtype.kind not in 'iuf' for dtype in samples.dtypes):
        raise ValueError('All sample columns must be numeric vectors.')
    matrix = samples.to_numpy(dtype=float, copy=True)
    if not np.isfinite(matrix).all():
        raise ValueError('Expression values must be finite.')
    if log_transform:
        if (matrix < 0).any():
            raise ValueError('log_transform requires non-negative expression values.')
        matrix = np.log2(matrix + 1)
    return pd.DataFrame(matrix, index=pd.Index(gene_ids, name=None),
                        columns=pd.Index(list(samples.columns)))


def _check_p_options(p_value_cutoff, p_value_column):
    """Validate p_value_cutoff and p_value_column ('fdr' or 'p_value')."""
    renamed = {'adj.P.Val': 'fdr', 'P.Value': 'p_value', 'adj_P_Val': 'fdr', 'P_Value': 'p_value'}
    if isinstance(p_value_column, str) and p_value_column in renamed:
        raise ValueError(f'p_value_column {p_value_column!r} was renamed to '
                         f'{renamed[p_value_column]!r}')
    if not 0 < p_value_cutoff <= 1 or p_value_column not in ('fdr', 'p_value'):
        raise ValueError('p_value_cutoff must be in (0,1]; select fdr or p_value')


def _check_deg_options(log2_fc_cutoff, p_value_cutoff, p_value_column):
    """Validate DEG labelling options shared by the limma table builders."""
    for value, name in [(log2_fc_cutoff, 'log2_fc_cutoff'), (p_value_cutoff, 'p_value_cutoff')]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be a finite nonnegative real scalar')
    _check_p_options(p_value_cutoff, p_value_column)


@sctidy_io
@single_threaded
def run_bulk_limma(counts, samples=None, comparisons=None, *, condition,
                   biological_unit, tmm_reference_sample=None,
                   filter_method='filter_by_expr', min_cpm=None,
                   min_samples=None, min_count=10, min_total_count=15,
                   large_n=10, min_prop=0.7, max_n_samples=40, trim_lfc=0.3,
                   trim_sum=0.05, tmm_method='TMM',
                   log2_fc_cutoff=np.log2(1.5), p_value_cutoff=0.05,
                   p_value_column='fdr', label_log2_fc_up=None,
                   label_log2_fc_down=None) -> 'sctidy_dict':
    """Raw-count TMM/voom limma with one or more linear contrasts in one shared model.

    ``counts`` is a genes x samples DataFrame of finite non-negative integer
    raw counts (not TPM or pretransformed expression) with a sample-indexed
    ``samples`` DataFrame, or a bulk sctidy_object/AnnData with
    ``value_type='counts'`` (its counts and ``obs`` are used; ``samples`` may
    then be None). Metadata IDs must match exactly. Independent biological
    units must be unique, with >=2 groups and >=2 samples per group.
    Group names are ASCII Python identifiers (not keywords), never repaired.
    ``comparisons`` is a sequence of contrast expressions over the groups, e.g.
    ``['B - A']`` for a two-group comparison (positive log_fc = B over A) or
    ``['(B + C)/2 - A']``; result tables are keyed by the expression text.
    Sorted group columns and the safe expression contrast grammar are shared
    with run_bulk_limma_expression. Positive effects follow contrast weights.
    Filtering uses original libraries (filter_method='filter_by_expr' with the
    edgeR 5.0 rule, required support capped at max_n_samples, or 'cpm' with
    explicit min_cpm and min_samples); retained libraries enter TMM then voom
    with the limma 4.0 adaptive lowess span (``tmm_reference_sample`` names the TMM reference sample;
    None selects it automatically after filtering).
    One shared weighted fit and moderation handles every contrast. BH is per
    contrast over all retained genes, including NA hypotheses in its denominator.
    All input genes remain, filtered-out statistics are NA. Each table also
    carries log_odds (limma B, backend lods, NA if unavailable), fold_change (2**log_fc) and
    regulation (up/down/not_significant from p_value_column < p_value_cutoff and |log_fc| >=
    log2_fc_cutoff, as in run_bulk_limma_expression). Genes removed by the
    expression filter have NA in log_odds, fold_change and regulation; they are never
    labelled not_significant. ``plot`` holds one volcano per contrast as in
    run_bulk_limma.R (retained genes only; optional labels via
    label_log2_fc_up/down). Returns one dict, without counts copies,
    mutation, saving or a full-chain R-parity claim. See docs/BULK_LIMMA.md.

    Parameters
    ----------
    counts : required
        Genes x samples DataFrame of finite nonnegative integer raw counts, or a bulk
        ``sctidy_object``/AnnData with ``value_type='counts'``.
    samples : default None
        Sample-indexed metadata DataFrame whose IDs match the count columns exactly; may be
        ``None`` for a bulk object (its ``obs`` is used).
    comparisons : default None
        Required sequence of contrast expressions over group names, e.g. ``['B - A']`` or ``['(B +
        C)/2 - A']`` (names, finite scalars, ``+``, ``-``, scalar ``*``, scalar ``/``,
        parentheses).
    condition : required
        Metadata column of group labels; ASCII Python identifiers (not keywords), at least two
        groups with at least 2 samples each.
    biological_unit : required
        Metadata column of unique nonempty string biological unit IDs.
    tmm_reference_sample : default None
        Sample ID used as TMM reference; ``None`` selects it automatically after filtering.
    filter_method : default 'filter_by_expr'
        ``'filter_by_expr'`` (edgeR 5.0 ``filterByExpr`` rule) or ``'cpm'`` (CPM >= ``min_cpm`` in
        >= ``min_samples`` samples).
    min_cpm : default None
        Positive CPM threshold; only with ``filter_method='cpm'`` (required there).
    min_samples : default None
        Integer number of samples; only with ``filter_method='cpm'`` (required there).
    min_count : default 10
        ``filterByExpr`` minimum count, converted to a CPM cutoff using the median library size.
    min_total_count : default 15
        ``filterByExpr`` minimum total count per gene.
    large_n : default 10
        ``filterByExpr`` group size above which the required sample support is relaxed.
    min_prop : default 0.7
        ``filterByExpr`` proportion in [0, 1] applied to group size beyond ``large_n``.
    max_n_samples : default 40
        ``filterByExpr`` cap on required sample support.
    trim_lfc : default 0.3
        TMM log-ratio trim fraction in [0, 0.5).
    trim_sum : default 0.05
        TMM abundance trim fraction in [0, 0.5).
    tmm_method : default 'TMM'
        ``'TMM'`` or ``'TMMwsp'``.
    log2_fc_cutoff : default np.log2(1.5)
        Nonnegative absolute log2 fold change used for ``regulation`` labels and volcano lines.
    p_value_cutoff : default 0.05
        P-value threshold in (0, 1] for ``regulation`` labels.
    p_value_column : default 'fdr'
        ``'fdr'`` or ``'p_value'``, the column compared to ``p_value_cutoff``.
    label_log2_fc_up : default None
        Optional nonnegative threshold; significant genes with ``log_fc`` >= this are labelled on
        the volcano.
    label_log2_fc_down : default None
        Optional nonnegative threshold; significant genes with ``log_fc`` <= -this are labelled on
        the volcano.

    Returns
    -------
    dict with ``df`` (per-contrast tables with ``gene_id``, ``passed_filter``, ``log_fc``,
    ``ave_expr``, ``t``, ``p_value``, ``fdr``, ``log_odds``, ``fold_change``, ``regulation``),
    ``plot`` (per-contrast plotnine volcano), ``fit``, ``weighted_fit``, ``voom``, ``design``,
    ``contrasts``, ``sample_metadata``, ``libraries``, ``filter``, ``normalization`` and
    ``fdr_scope``. For a bulk object input, each ``df`` table records the object's species
    (``uns['sctidy']['species']``, see ``set_species``) in ``attrs['species']``, which
    ``run_overrepresentation_analysis`` and ``convert_gene_ids_to_symbol`` read.

    Examples
    --------
    >>> from sctidy.stats.bulk_limma import run_bulk_limma
    >>> limma_res = run_bulk_limma(bulk_counts, sample_table, ['treated - control'], condition='condition', biological_unit='donor')
    """
    import keyword
    import re
    from sctidy._vendor.tmm import validate_counts

    _check_deg_options(log2_fc_cutoff, p_value_cutoff, p_value_column)
    _check_label_cutoffs(label_log2_fc_up, label_log2_fc_down)
    source = counts
    counts, samples = _bulk_frames(counts, samples, 'counts', role='counts', counts=True)
    if comparisons is None:
        raise ValueError("comparisons are required, e.g. ['B - A']")
    if not isinstance(counts, pd.DataFrame) or not isinstance(samples, pd.DataFrame):
        raise TypeError('counts and samples must be DataFrames')
    a = validate_counts(counts)
    for value, name in [(trim_lfc, 'trim_lfc'), (trim_sum, 'trim_sum')]:
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number))
                or not np.isfinite(value) or value < 0 or value >= .5):
            raise ValueError(f'invalid {name}')
    if tmm_reference_sample is not None and tmm_reference_sample not in counts.columns:
        raise ValueError('explicit TMM reference sample must exist')
    _ids(samples.index, 'metadata samples')
    if (samples.columns.has_duplicates
            or any(not isinstance(c, str) or not c.strip()
                   for c in (condition, biological_unit))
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
    labels = meta[condition]
    if any(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', g) is None
           or keyword.iskeyword(g) for g in labels):
        raise ValueError('groups must be ASCII Python identifiers, not keywords; no name repair')
    groups = sorted(set(labels))
    if len(groups) < 2 or any((labels == g).sum() < 2 for g in groups):
        raise ValueError('at least two groups, each with >=2 independent samples required')
    design = pd.DataFrame({g: (labels == g).astype(float) for g in groups}, index=meta.index)
    x = design.to_numpy()
    rank = np.linalg.matrix_rank(x)
    if rank != x.shape[1] or len(x)-rank <= 0:
        raise ValueError('full-rank design and positive residual df required')
    contrasts = _expression_contrasts(comparisons, groups)
    if filter_method not in {'cpm', 'filter_by_expr'}:
        raise ValueError("filter_method must be 'cpm' or 'filter_by_expr'")
    if filter_method == 'filter_by_expr' and (min_cpm is not None or min_samples is not None):
        raise ValueError('min_cpm and min_samples apply only to filter_method=cpm')
    original_lib = a.sum(axis=0, dtype=float)
    if filter_method == 'cpm':
        keep = filter_by_cpm(counts, min_cpm=min_cpm, min_samples=min_samples).to_numpy()
        filter_info = {'method': 'cpm',
                       'rule': 'original-library CPM >= min_cpm in >= min_samples samples',
                       'min_cpm': float(min_cpm), 'min_samples': int(min_samples)}
    else:
        keep = filter_by_expr(counts, group=labels, min_count=min_count,
                              min_total_count=min_total_count, large_n=large_n,
                              min_prop=min_prop, max_n_samples=max_n_samples).to_numpy()
        required = required_sample_support(labels.value_counts().loc[groups].min(), large_n=large_n,
                                           min_prop=min_prop, max_n_samples=max_n_samples)
        filter_info = {'method': 'filter_by_expr',
                       'rule': 'group-aware original-library CPM support and total count',
                       'min_count': float(min_count), 'min_total_count': float(min_total_count),
                       'large_n': float(large_n), 'min_prop': float(min_prop),
                       'max_n_samples': float(max_n_samples),
                       'cpm_cutoff': float(min_count/np.median(original_lib)*1e6),
                       'required_samples': required}
    if keep.sum() < 2:
        raise ValueError('at least two retained genes required for voom')
    retained = a[keep].copy()
    lib = retained.sum(axis=0, dtype=float)
    if (lib <= 0).any():
        raise ValueError('zero library after expression filtering')
    normalization = tmm_normalization(counts.loc[keep], reference_sample=tmm_reference_sample,
                                      trim_lfc=trim_lfc, trim_sum=trim_sum, method=tmm_method)
    nf = normalization['norm_factors'].to_numpy()
    effective = lib * nf
    if not np.all(np.isfinite(nf) & (nf > 0)) or not np.all(np.isfinite(effective) & (effective > 0)):
        raise ValueError('nonfinite/nonpositive normalization factors')
    # Apply factors to library sizes only, never to the raw retained counts.
    # R limma 4.0.0 voom defaults: adaptive.span=TRUE, i.e. the lowess span is
    # chooseLowessSpan(n_genes, small.n=50, min.span=0.3) (span=0.5 unused).
    v = voom(retained, design=design, lib_size=effective, normalize_method='none', plot=False,
             adaptive_span=True)
    if not np.all(np.isfinite(v['weights']) & (v['weights'] > 0)):
        raise ValueError('nonfinite/nonpositive voom weights')
    weighted = lm_fit(v, design=design)
    fit = e_bayes(contrasts_fit(weighted, contrasts), trend=False, robust=False)
    tables = {}
    for i, name in enumerate(contrasts.columns):
        p = fit['p_value'][:, i]
        if np.isinf(p).any() or np.any(np.isfinite(p) & ((p < 0) | (p > 1))):
            raise ValueError('invalid backend P values')
        # Retained NA hypotheses count in the family but remain NA in output.
        q = false_discovery_control(np.where(np.isnan(p), 1., p), method='bh')
        q[np.isnan(p)] = np.nan
        table = pd.DataFrame({'gene_id': counts.index.copy(), 'passed_filter': keep})
        # limma topTable logFC/AveExpr/t/B are log_fc/ave_expr/t/log_odds here.
        for column, values in [('log_fc', fit['coefficients'][:, i]),
                               ('ave_expr', v['E'].mean(axis=1)),
                               ('t', fit['t'][:, i]), ('p_value', p), ('fdr', q)]:
            table[column] = np.nan
            table.loc[keep, column] = values
        tables[name] = table
    # Reuse the continuous-model labelling on retained genes only; filtered
    # genes keep NA in log_odds, fold_change and regulation.
    labelled = _expression_tables(fit, counts.index[keep], contrasts.columns,
                                  p_value_column, p_value_cutoff, log2_fc_cutoff)
    for name, table in tables.items():
        for column in ('log_odds', 'fold_change'):
            table[column] = np.nan
            table.loc[keep, column] = labelled[name][column].to_numpy()
        table['regulation'] = np.full(len(table), np.nan, dtype=object)
        table.loc[keep, 'regulation'] = labelled[name]['regulation'].to_numpy()
    libraries = pd.DataFrame({'original_library_size': original_lib, 'library_size': lib,
                              'norm_factor': nf, 'effective_library_size': effective},
                             index=counts.columns.copy())
    plots = {name: _expression_volcano(table, name, p_value_column, p_value_cutoff, log2_fc_cutoff,
                                       contrasts[name], label_log2_fc_up, label_log2_fc_down)
             for name, table in tables.items()}
    _tag_species(tables, source)
    return {'df': tables, 'plot': plots, 'fit': fit, 'weighted_fit': weighted, 'voom': v,
            'design': design, 'contrasts': contrasts, 'sample_metadata': meta,
            'libraries': libraries, 'filter': filter_info,
            'normalization': {'implementation': 'independent TMM',
                              'diagnostics': normalization['diagnostics'],
                              'reference_sample': normalization['diagnostics']['reference_sample'],
                              'trim_lfc': trim_lfc, 'trim_sum': trim_sum,
                              'effective_library_size': 'retained library_size * norm_factor',
                              'R_parity': False},
            'fdr_scope': 'all retained genes per contrast; NA statistics preserved'}


def _expression_contrasts(comparisons, groups):
    """Parse a bounded linear arithmetic language, never executable Python."""
    import ast
    if isinstance(comparisons, (str, bytes, dict, set)):
        raise ValueError('comparisons must be an ordered sequence of unique strings')
    try:
        names = list(comparisons)
    except TypeError as error:
        raise ValueError('comparisons must be an ordered sequence') from error
    _ids(pd.Index(names), 'comparisons')
    columns = []
    for text in names:
        if len(text) > 4096:
            raise ValueError('contrast exceeds 4096 characters')
        try:
            tree = ast.parse(text.strip(), mode='eval')
        except (SyntaxError, RecursionError) as error:
            raise ValueError('invalid contrast syntax') from error
        if sum(1 for _ in ast.walk(tree)) > 256:
            raise ValueError('contrast exceeds 256 AST nodes')

        def parse(node):
            # (weights, constant, structurally contains a group name).
            if isinstance(node, ast.Name) and node.id in groups:
                return np.eye(len(groups))[groups.index(node.id)], 0., True
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                try:
                    value = float(node.value)
                except OverflowError as error:
                    raise ValueError('nonfinite scalar') from error
                if np.isfinite(value):
                    return np.zeros(len(groups)), value, False
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                w, c, has_group = parse(node.operand)
                sign = -1 if isinstance(node.op, ast.USub) else 1
                return sign*w, sign*c, has_group
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                a, b, ga = parse(node.left)
                c, d, gc = parse(node.right)
                with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                    if isinstance(node.op, (ast.Add, ast.Sub)):
                        sign = -1 if isinstance(node.op, ast.Sub) else 1
                        w, constant = a+sign*c, b+sign*d
                    elif isinstance(node.op, ast.Mult) and not (ga and gc):
                        w, constant = a*d+c*b, b*d
                    elif isinstance(node.op, ast.Div) and not gc and d != 0:
                        w, constant = a/d, b/d
                    else:
                        raise ValueError('only scalar multiplication and nonzero scalar division allowed')
                if not np.isfinite(w).all() or not np.isfinite(constant):
                    raise ValueError('contrast arithmetic must be finite')
                return w, constant, ga or gc
            raise ValueError('unknown group or forbidden contrast syntax')

        try:
            weights, constant, _ = parse(tree.body)
        except (RecursionError, OverflowError) as error:
            raise ValueError('invalid contrast arithmetic') from error
        if constant != 0 or not np.isfinite(weights).all() or not np.any(weights != 0):
            raise ValueError('contrast must be finite, nonzero, with zero constant term')
        columns.append(weights)
    return pd.DataFrame(np.column_stack(columns), index=groups, columns=names)


def _expression_volcano(table, name, p_column, p_cutoff, fc_cutoff, weights=None,
                        label_up=None, label_down=None):
    """Volcano following run_bulk_limma.R: title/legend names from contrast weights,
    p floored at the smallest normal double (R pmax(p, .Machine$double.xmin)),
    optional gene labels for significant genes beyond label_up/label_down.
    Labels use plotnine adjust_text, so positions differ from R ggrepel."""
    from plotnine import (ggplot, aes, geom_point, geom_text, scale_color_manual, labs,
                          theme_classic, theme, element_text, guides, guide_legend,
                          geom_vline, geom_hline)
    frame = table.copy(deep=True)
    p = frame[p_column].to_numpy(dtype=float)
    frame['neg_log10_p'] = -np.log10(np.maximum(p, np.finfo(float).tiny))
    simple = False
    if weights is not None:
        w = pd.Series(weights)
        pos, neg = list(w.index[w == 1]), list(w.index[w == -1])
        simple = int((w != 0).sum()) == 2 and len(pos) == 1 and len(neg) == 1
    up_name = f'{pos[0]}-high' if simple else 'Positive contrast'
    down_name = f'{neg[0]}-high' if simple else 'Negative contrast'
    title = f'{pos[0]} vs {neg[0]}' if simple else name
    levels = ('down', 'not_significant', 'up')
    n = {c: int((frame.regulation == c).sum()) for c in levels}
    legend = {'down': f"{down_name}  (n = {n['down']})",
              'not_significant': f"Not significant  (n = {n['not_significant']})",
              'up': f"{up_name}  (n = {n['up']})"}
    plot = (ggplot(frame, aes('log_fc', 'neg_log10_p'))
            + geom_point(aes(color='regulation'), alpha=.8, size=2, na_rm=True)
            + scale_color_manual(values={'up': '#CF0A01', 'down': '#215360',
                                         'not_significant': '#BFBFBF'},
                                 limits=list(levels), breaks=list(levels),
                                 labels=[legend[c] for c in levels], drop=False)
            + geom_hline(yintercept=-np.log10(p_cutoff), linetype='dashed', color='#8C8C8C', size=.35)
            + geom_vline(xintercept=[-fc_cutoff, fc_cutoff], linetype='dashed', color='#8C8C8C', size=.35)
            + labs(title=title,
                   subtitle=f'FoldChange ≥ {2**fc_cutoff:.4g}  |  {p_column} < {p_cutoff:g}',
                   x='log2 fold change', y=f'-log10({p_column})', color='')
            + theme_classic(base_size=11)
            + theme(plot_title=element_text(weight='bold', size=15, color='#243447'),
                    plot_subtitle=element_text(size=10, color='#595959'),
                    legend_position='top', legend_text=element_text(size=9))
            + guides(color=guide_legend(nrow=1)))
    if label_up is not None or label_down is not None:
        significant = (frame[p_column] < p_cutoff) & frame['log_fc'].notna()
        mask = pd.Series(False, index=frame.index)
        if label_up is not None:
            mask |= significant & (frame['log_fc'] > 0) & (frame['log_fc'] >= label_up)
        if label_down is not None:
            mask |= significant & (frame['log_fc'] < 0) & (frame['log_fc'] <= -label_down)
        labelled = frame.loc[mask]
        if len(labelled):
            plot += geom_text(aes(label='gene_id'), data=labelled, size=8,
                              adjust_text={'arrowprops': {'arrowstyle': '-', 'lw': .4}})
    return plot


def _check_label_cutoffs(label_up, label_down):
    for value, name in [(label_up, 'label_log2_fc_up'), (label_down, 'label_log2_fc_down')]:
        if value is not None and (isinstance(value, (bool, np.bool_))
                                  or not isinstance(value, (int, float, np.integer, np.floating))
                                  or not np.isfinite(value) or value < 0):
            raise ValueError(f'{name} must be None or a finite nonnegative real scalar')


@sctidy_io
@single_threaded
def run_bulk_limma_expression(expression_data, sample_metadata=None, comparisons=None, *,
                              gene_column=None, sample_column='sample_id',
                              groupby='groups_', log_transform=True,
                              log2_fc_cutoff=np.log2(1.5), p_value_cutoff=0.05,
                              p_value_column='fdr', label_log2_fc_up=None,
                              label_log2_fc_down=None) -> 'sctidy_dict':
    """Fit continuous genes x samples expression, not a raw-count dispatch.

    Callers assert samples are independent biological units (>=2 per group).
    No pairing/covariates are inferred or checked. Optional log2(x+1), no
    TMM/voom/filtering. False accepts signed pretransformed expression.
    Gene IDs come from the index or an explicit column (integer is 0-based).
    Groups must match ASCII [A-Za-z_][A-Za-z0-9_]* and not Python keywords;
    unlike R make.names, names are never repaired. Design columns are sorted
    lexicographically, independent of metadata order or categorical levels.
    Contrasts allow names, finite scalars, +, -, scalar *, scalar /, parentheses.
    The group design and contrast matrix are then fitted by
    run_bulk_limma_design (one lm_fit/contrasts_fit/e_bayes call), so both
    entries give identical results for the same design.
    ``expression_data`` may also be a bulk sctidy_object/AnnData with a
    continuous value_type (tpm, fpkm, protein, log_expression); its ``obs``
    supplies the metadata when ``sample_metadata`` is None (sample IDs from the
    obs index). log_expression input requires log_transform=False.
    Returns df/plot contrast dictionaries, fit/design/contrasts/sample_metadata
    plus the run_bulk_limma_design coefficients/df_residual/provenance.
    All genes stay in input order; log_odds (limma B) uses backend lods, or NA if unavailable.
    BH includes all genes per contrast, preserving NA. No expression copies in
    the return, automatic saves, random labels, ggrepel, or R-parity claim.

    Parameters
    ----------
    expression_data : required
        Genes x samples DataFrame, or a bulk ``sctidy_object``/AnnData with a continuous
        ``value_type`` (``tpm``, ``fpkm``, ``protein``, ``log_expression``); raw counts are
        rejected.
    sample_metadata : default None
        Metadata DataFrame with sample-ID and group columns covering every expression sample; may
        be ``None`` for a bulk object.
    comparisons : default None
        Required sequence of contrast expressions over group names (same grammar as
        ``run_bulk_limma``).
    gene_column : default None
        Column name or 0-based position of gene IDs; ``None`` uses the index.
    sample_column : default 'sample_id'
        Metadata column of sample IDs.
    groupby : default 'groups_'
        Metadata column of group labels (ASCII Python identifiers, not keywords).
    log_transform : default True
        Bool; apply log2(x + 1) (nonnegative input required). Must be ``False`` for
        ``log_expression`` objects.
    log2_fc_cutoff : default np.log2(1.5)
        As in ``run_bulk_limma``.
    p_value_cutoff : default 0.05
        As in ``run_bulk_limma``.
    p_value_column : default 'fdr'
        As in ``run_bulk_limma``.
    label_log2_fc_up : default None
        As in ``run_bulk_limma``.
    label_log2_fc_down : default None
        As in ``run_bulk_limma``.

    Returns
    -------
    dict as returned by ``run_bulk_limma_design`` (``df``, ``plot``, ``fit``, ``coefficients``,
    ``design``, ``contrasts``, ``df_residual``, ``provenance``) plus ``sample_metadata``. For a
    bulk object input, each ``df`` table records the object's species
    (``uns['sctidy']['species']``, see ``set_species``) in ``attrs['species']``, which
    ``run_overrepresentation_analysis`` and ``convert_gene_ids_to_symbol`` read.

    Examples
    --------
    >>> from sctidy.stats.bulk_limma import run_bulk_limma_expression
    >>> limma_res = run_bulk_limma_expression(tpm_table, sample_table, ['treated - control'], sample_column='sample_id', groupby='condition')
    """
    import keyword
    import re
    value_type = _value_type(expression_data)
    if value_type == 'log_expression' and log_transform:
        raise ValueError("value_type='log_expression' is already log scale; pass log_transform=False")
    from_object = not isinstance(expression_data, pd.DataFrame)
    source = expression_data
    expression_data, sample_metadata = _bulk_frames(expression_data, sample_metadata, 'expression_data',
                                                    role='expression', counts=False)
    if from_object and sample_column not in sample_metadata:
        sample_metadata = sample_metadata.assign(**{sample_column: sample_metadata.index})
    if comparisons is None:
        raise ValueError("comparisons are required, e.g. ['B - A']")
    if not isinstance(expression_data, pd.DataFrame) or not isinstance(sample_metadata, pd.DataFrame):
        raise TypeError('expression_data and sample_metadata must be DataFrames')
    _ids(expression_data.columns, 'expression columns')
    _ids(sample_metadata.columns, 'metadata columns')
    if expression_data.empty:
        raise ValueError('expression_data must contain genes and samples')
    if gene_column is None:
        genes = expression_data.index
        data = expression_data
    else:
        if isinstance(gene_column, (int, np.integer)) and not isinstance(gene_column, (bool, np.bool_)):
            if gene_column < 0 or gene_column >= expression_data.shape[1]:
                raise ValueError('gene_column position is out of bounds (0-based)')
            gene_column = expression_data.columns[gene_column]
        if not isinstance(gene_column, str) or gene_column not in expression_data:
            raise ValueError('gene_column must name an existing column or 0-based position')
        genes = pd.Index(expression_data[gene_column])
        data = expression_data.drop(columns=gene_column)
    _ids(genes, 'genes')
    if data.shape[1] == 0:
        raise ValueError('expression samples required')
    if any(not isinstance(c, str) or not c.strip() for c in (sample_column, groupby)) or sample_column == groupby:
        raise ValueError('metadata roles must be distinct nonblank column names')
    if sample_column not in sample_metadata or groupby not in sample_metadata:
        raise ValueError('metadata sample-ID and group columns required')
    ids = pd.Index(sample_metadata[sample_column])
    _ids(ids, 'all metadata sample IDs')
    if not data.columns.isin(ids).all():
        raise ValueError('every expression sample needs metadata')
    meta = sample_metadata.iloc[ids.get_indexer(data.columns)].copy(deep=True)
    meta.index = data.columns.copy()
    labels = meta[groupby]
    if any(not isinstance(g, str) or re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', g) is None or keyword.iskeyword(g) for g in labels):
        raise ValueError('groups must be ASCII Python identifiers, not keywords; no name repair')
    groups = sorted(set(labels))
    if any((labels == g).sum() < 2 for g in groups):
        raise ValueError('each group requires >=2 independent biological samples')
    design = pd.DataFrame({g: (labels == g).astype(float) for g in groups}, index=meta.index)
    x = design.to_numpy()
    rank = np.linalg.matrix_rank(x)
    if rank != x.shape[1] or len(x)-rank <= 0:
        raise ValueError('full-rank design and positive residual df required')
    contrasts = _expression_contrasts(comparisons, groups)
    if not isinstance(log_transform, (bool, np.bool_)):
        raise ValueError('log_transform must be boolean')
    for value, name in [(log2_fc_cutoff, 'log2_fc_cutoff'), (p_value_cutoff, 'p_value_cutoff')]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be a finite nonnegative real scalar')
    _check_p_options(p_value_cutoff, p_value_column)
    if any(dtype.kind not in 'iuf' for dtype in data.dtypes):
        raise ValueError('expression must be real numeric, non-bool and noncomplex')
    values = data.to_numpy(dtype=float, copy=True)
    if not np.isfinite(values).all():
        raise ValueError('expression must be finite')
    if log_transform:
        if (values < 0).any():
            raise ValueError('log_transform requires nonnegative expression')
        values = np.log2(values+1)
    _check_label_cutoffs(label_log2_fc_up, label_log2_fc_down)
    frame = pd.DataFrame(values, index=pd.Index(genes), columns=data.columns.copy())
    result = run_bulk_limma_design(frame, design, contrasts, log_transform=False,
                                   log2_fc_cutoff=log2_fc_cutoff, p_value_cutoff=p_value_cutoff,
                                   p_value_column=p_value_column, label_log2_fc_up=label_log2_fc_up,
                                   label_log2_fc_down=label_log2_fc_down)
    result['provenance'] = dict(result['provenance'], log_transform=bool(log_transform),
                                transform='log2(x+1)' if log_transform else 'none')
    result['sample_metadata'] = meta
    _tag_species(result['df'], source)
    return result


def _expression_tables(fit, genes, names, p_value_column, p_value_cutoff, log2_fc_cutoff):
    """Shared continuous-model tables; BH families retain NA hypotheses."""
    tables = {}
    for i, name in enumerate(names):
        p = fit['p_value'][:, i]
        if np.isinf(p).any() or np.any(np.isfinite(p) & ((p < 0) | (p > 1))):
            raise ValueError('invalid backend P values')
        q = false_discovery_control(np.where(np.isnan(p), 1., p), method='bh')
        q[np.isnan(p)] = np.nan
        fc = fit['coefficients'][:, i]
        selected = q if p_value_column == 'fdr' else p
        significant = (selected < p_value_cutoff) & ~np.isnan(fc)
        status = np.full(len(genes), 'not_significant', dtype=object)
        status[significant & (fc > 0) & (fc >= log2_fc_cutoff)] = 'up'
        status[significant & (fc < 0) & (fc <= -log2_fc_cutoff)] = 'down'
        with np.errstate(over='ignore', under='ignore'):
            fold = np.exp2(fc)
        tables[name] = pd.DataFrame({'gene_id': genes, 'log_fc': fc, 'ave_expr': fit['Amean'],
                                    't': fit['t'][:, i], 'p_value': p, 'fdr': q,
                                    'log_odds': fit['lods'][:, i] if fit.get('lods') is not None else np.nan,
                                    'fold_change': fold, 'regulation': status})
    return tables


@sctidy_io
@single_threaded
def run_bulk_limma_design(expression_data, design, contrasts, *, log_transform=False,
                          log2_fc_cutoff=np.log2(1.5), p_value_cutoff=0.05,
                          p_value_column='fdr', label_log2_fc_up=None,
                          label_log2_fc_down=None) -> 'sctidy_dict':
    """Fit caller-specified continuous-expression OLS models and named contrasts.

    Labelled DataFrames: genes x samples, samples x coefficients, coefficients x
    comparisons. Exact ID sets are required; rows are explicitly aligned to the
    expression samples and design coefficients. Names are never parsed/repaired.
    Signed transformed expression is the default; optional log2(x+1) requires
    nonnegative input. No count dispatch, normalization, filtering or saving.

    Full column rank uses the backend R-style QR tolerance 1e-7 (including near
    dependencies); positive residual df is required. Thus every finite contrast
    is estimable. Patient indicators are fixed effects, NOT block correlation,
    duplicateCorrelation or mixed effects. The caller supplies batch, numeric,
    patient and interaction columns and is responsible for scientific validity.

    One dict returns df/plot by comparison, moderated fit, labelled coefficient
    estimates, aligned independent design/contrasts copies, gene-indexed residual
    df and provenance. No expression copy is returned. BH is per comparison over
    all genes, preserving NA. Existing continuous-entry table/plot semantics apply.
    ``expression_data`` may be a bulk sctidy_object/AnnData with a continuous
    value_type (genes x samples is taken from it; raw counts raise).

    Parameters
    ----------
    expression_data : required
        Labelled genes x samples DataFrame (finite real numeric), or a bulk object with a
        continuous ``value_type``.
    design : required
        Samples x coefficients numeric DataFrame whose index matches the expression samples
        exactly.
    contrasts : required
        Coefficients x comparisons numeric DataFrame whose index matches the design columns
        exactly; each column nonzero.
    log_transform : default False
        Bool; apply log2(x + 1) (nonnegative input required).
    log2_fc_cutoff : default np.log2(1.5)
        As in ``run_bulk_limma``.
    p_value_cutoff : default 0.05
        As in ``run_bulk_limma``.
    p_value_column : default 'fdr'
        As in ``run_bulk_limma``.
    label_log2_fc_up : default None
        As in ``run_bulk_limma``.
    label_log2_fc_down : default None
        As in ``run_bulk_limma``.

    Returns
    -------
    dict with ``df`` (per-comparison tables: ``gene_id``, ``log_fc``, ``ave_expr``, ``t``,
    ``p_value``, ``fdr``, ``log_odds``, ``fold_change``, ``regulation``), ``plot`` (volcanoes),
    ``fit``, ``coefficients``, ``design``, ``contrasts``, ``df_residual`` and ``provenance``. For a
    bulk object input, each ``df`` table records the object's species
    (``uns['sctidy']['species']``, see ``set_species``) in ``attrs['species']``, which
    ``run_overrepresentation_analysis`` and ``convert_gene_ids_to_symbol`` read.

    Examples
    --------
    >>> from sctidy.stats.bulk_limma import run_bulk_limma_design
    >>> limma_res = run_bulk_limma_design(log_expression, design, contrasts, p_value_column='fdr')
    """
    if _value_type(expression_data) == 'log_expression' and log_transform:
        raise ValueError("value_type='log_expression' is already log scale; pass log_transform=False")
    source = expression_data
    expression_data, _ = _bulk_frames(expression_data, None, 'expression_data',
                                      role='expression', counts=False)
    _check_label_cutoffs(label_log2_fc_up, label_log2_fc_down)
    from sctidy._vendor.limma.lmfit import _dqrdc2_pivot

    frames = [(expression_data, 'expression_data'), (design, 'design'),
              (contrasts, 'contrasts')]
    for frame, name in frames:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f'{name} must be a labelled DataFrame')
        _ids(frame.index, f'{name} rows')
        _ids(frame.columns, f'{name} columns')
        if any(dtype.kind not in 'iuf' for dtype in frame.dtypes):
            raise ValueError(f'{name} must be real non-bool numeric')
    if set(design.index) != set(expression_data.columns):
        raise ValueError('design and expression must have exactly matching sample IDs')
    if set(contrasts.index) != set(design.columns):
        raise ValueError('contrasts and design must have exactly matching coefficient IDs')
    # Preserve supplied labels and dtypes; float conversion is only for computation.
    design = design.loc[expression_data.columns].copy(deep=True)
    contrasts = contrasts.loc[design.columns].copy(deep=True)
    values, x, c = [frame.to_numpy(dtype=float, copy=True)
                    for frame in (expression_data, design, contrasts)]
    if not all(np.isfinite(a).all() for a in (values, x, c)):
        raise ValueError('expression, design and contrasts must be finite')
    if not isinstance(log_transform, (bool, np.bool_)):
        raise ValueError('log_transform must be boolean')
    for value, name in [(log2_fc_cutoff, 'log2_fc_cutoff'), (p_value_cutoff, 'p_value_cutoff')]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be a finite nonnegative real scalar')
    _check_p_options(p_value_cutoff, p_value_column)
    if not np.any(c != 0, axis=0).all():
        raise ValueError('each contrast must be nonzero')
    if x.shape[0] <= x.shape[1]:
        raise ValueError('full-rank design and positive residual df required')
    # Use the fit engine's own rank decision, not numpy's much looser default.
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        _, rank = _dqrdc2_pivot(x)
    if rank != x.shape[1]:
        raise ValueError('design is rank deficient at backend QR tolerance 1e-7; contrasts not estimable')
    if log_transform:
        if (values < 0).any():
            raise ValueError('log_transform requires nonnegative expression')
        values = np.log2(values + 1)
    coefficient_fit = lm_fit(values, design=design)
    if (coefficient_fit['rank'] != x.shape[1]
            or not np.isfinite(coefficient_fit['coefficients']).all()
            or not np.isfinite(coefficient_fit['cov_coefficients']).all()
            or not np.isfinite(coefficient_fit['stdev_unscaled']).all()):
        raise ValueError('backend design fit is not finite/full-rank; rescale design columns')
    coefficients = pd.DataFrame(coefficient_fit['coefficients'].copy(),
                                index=expression_data.index.copy(), columns=design.columns.copy())
    fit = e_bayes(contrasts_fit(coefficient_fit, contrasts), trend=False, robust=False)
    tables = _expression_tables(fit, expression_data.index, contrasts.columns,
                                p_value_column, p_value_cutoff, log2_fc_cutoff)
    plots = {name: _expression_volcano(table, name, p_value_column, p_value_cutoff, log2_fc_cutoff,
                                       contrasts[name], label_log2_fc_up, label_log2_fc_down)
             for name, table in tables.items()}
    _tag_species(tables, source)
    return {'df': tables, 'plot': plots, 'fit': fit, 'coefficients': coefficients,
            'design': design, 'contrasts': contrasts,
            'df_residual': pd.Series(fit['df_residual'].copy(), index=expression_data.index.copy(),
                                     name='df_residual'),
            'provenance': {'schema': 'bulk_limma_design/1', 'method': 'unweighted OLS',
                           'log_transform': bool(log_transform),
                           'transform': 'log2(x+1)' if log_transform else 'none',
                           'rank': int(rank), 'rank_policy': 'backend R-style QR tol=1e-7',
                           'moderation': {'trend': False, 'robust': False},
                           'fdr_scope': 'all input genes separately per comparison; NA preserved',
                           'pairing': 'caller-supplied fixed effects only; no correlation model'}}
