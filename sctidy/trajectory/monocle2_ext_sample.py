"""scTidy extension: sample-level pseudotime trend test for a Monocle 2 trajectory.

Not Monocle 2 behaviour. Monocle 2's pseudotime tests treat every cell as an
independent observation; cells from one biological sample are not independent,
so those P values describe cells, not replicates. This extension makes the
biological sample the replicate unit:

1. cells are binned on global pseudotime quantiles;
2. raw counts are summed per (sample, bin) unit (pseudobulk);
3. edgeR-style filterByExpr, TMM factors and limma voom (limma 4.0 adaptive
   span) are applied to the units;
4. the weighted linear model has one fixed effect per sample plus a natural
   cubic spline (R ``splines::ns``) of the unit's mean pseudotime, the
   time-course-with-subjects design of the limma User's Guide; with a
   sample-level ``condition_column`` it adds condition x spline interactions;
5. the spline (or interaction) columns are tested jointly with the moderated F
   statistic of ``eBayes``, then BH over the retained genes.

It reuses the vendored limma/edgeR ports (the same chain as run_bulk_limma) and
does not modify any replicated Monocle 2 function. It is not validated against
an R oracle; tests use synthetic data with a known null and known trends.
"""
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.trajectory._monocle2_ext_common import (
    EXTENSION_NOTE,
    check_fraction,
    check_int,
    check_nonnegative,
    check_trajectory,
)
from sctidy._r.stats import p_adjust_bh
from sctidy._vendor.expression_filter import filter_by_expr, required_sample_support
from sctidy._vendor.limma import contrasts_fit, e_bayes, lm_fit, voom
from sctidy._vendor.limma.squeeze_var import _natural_spline_basis
from sctidy._vendor.tmm import tmm_normalization, validate_counts
from sctidy.core._boundary import sctidy_io
from sctidy.core._threads import single_threaded

MODEL_NOTE = ('Units within a sample are assumed independent given the sample effect; '
              'sample-specific trend shapes (random slopes) are not modelled and, if '
              'present, make the common-trend test anti-conservative. For a branched '
              'trajectory restrict states to one lineage: pseudotime is not comparable '
              'across branches.')
_GRID = 101


def _label(value, name):
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        raise ValueError(f'{name} values must be nonmissing')
    text = str(value)
    if not text.strip():
        raise ValueError(f'{name} values must be nonempty')
    return text


def _pseudotime(trajectory, states):
    if isinstance(trajectory, pd.Series):
        if states is not None:
            raise ValueError('states needs a trajectory result with a State column')
        pt = trajectory
    else:
        cells = check_trajectory(trajectory)
        if states is not None:
            if isinstance(states, str) or not hasattr(states, '__iter__'):
                raise ValueError('states must be a list of State labels')
            wanted = {str(s) for s in states}
            have = set(cells['State'].astype(str))
            if not wanted or not wanted <= have:
                raise ValueError(f'states must be a nonempty subset of {sorted(have)}')
            cells = cells.loc[cells['State'].astype(str).isin(wanted)]
        pt = cells['Pseudotime']
    if pt.index.has_duplicates or not len(pt):
        raise ValueError('pseudotime cell IDs must be unique and nonempty')
    values = pd.to_numeric(pt, errors='coerce').to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('pseudotime must be finite for every used cell')
    return pd.Series(values, index=pd.Index(pt.index.astype(str)))


def _cell_counts(counts, gene_ids, cell_ids, cells):
    if isinstance(counts, pd.DataFrame):
        if gene_ids is not None or cell_ids is not None:
            raise ValueError('DataFrame already supplies IDs')
        genes = pd.Index(counts.index.astype(str))
        columns = pd.Index(counts.columns.astype(str))
        matrix = counts.to_numpy()
    elif sparse.issparse(counts):
        if gene_ids is None or cell_ids is None:
            raise ValueError('sparse counts need gene_ids and cell_ids')
        genes, columns = pd.Index(pd.Index(gene_ids).astype(str)), pd.Index(pd.Index(cell_ids).astype(str))
        matrix = sparse.csc_matrix(counts)
    else:
        raise ValueError('counts must be a genes x cells DataFrame or a sparse matrix with IDs')
    if matrix.shape != (len(genes), len(columns)):
        raise ValueError('counts shape and IDs disagree')
    data = matrix.data if sparse.issparse(matrix) else matrix
    if data.dtype.kind not in 'iuf' or not np.isfinite(data).all() or (data < 0).any() \
            or (data != np.floor(data)).any():
        raise ValueError('counts must be raw finite nonnegative integers')
    if genes.has_duplicates or columns.has_duplicates:
        raise ValueError('gene and cell IDs must be unique')
    missing = cells.difference(columns)
    if len(missing):
        raise ValueError(f'{len(missing)} trajectory cells are absent from counts, e.g. {missing[0]}')
    return genes, columns, matrix


@sctidy_io
@single_threaded
def run_monocle2_sample_pseudotime_test(trajectory, counts, metadata, *, sample_column=None, condition_column=None,
                                        states=None, gene_ids=None, cell_ids=None, n_bins=5,
                                        min_cells_per_unit=10, min_units_per_sample=2, spline_df=3,
                                        min_count=10, min_total_count=15, large_n=10, min_prop=0.7,
                                        max_n_samples=40):
    """Test pseudotime trends with biological samples as replicates (pseudobulk limma-voom).

    scTidy extension, not Monocle 2 behaviour. ``trajectory`` is an
    order_monocle2_cells / fit_monocle2_trajectory result (``states``
    restricts it to a set of State labels, e.g. one lineage) or a
    barcode-indexed pseudotime Series. ``counts`` are raw integer counts,
    genes x cells (DataFrame, or sparse with ``gene_ids``/``cell_ids``); only
    the trajectory cells are used. ``metadata`` is indexed by barcode and
    holds ``sample_column`` (the biological replicate) and the optional
    sample-level ``condition_column``.

    Units are (sample, pseudotime bin) pairs, bins being ``n_bins`` global
    pseudotime quantile bins. Units with fewer than ``min_cells_per_unit``
    cells, then samples with fewer than ``min_units_per_sample`` retained
    units, are excluded (recorded in ``units``). The design is sample fixed
    effects + ``ns(unit mean pseudotime, df=spline_df)``. Without a condition
    the spline columns are tested (H0: no common within-sample trend). With a
    condition the condition x spline interactions are tested (H0: the trend
    shape is the same in every condition; the first sorted level is the
    reference). Filtering uses filterByExpr with ``group`` = bin (or
    condition and bin); voom uses TMM-scaled retained library sizes.

    Returns a dict: ``statistics`` (gene_id, passed_filter, ave_expr (limma AveExpr), F,
    p_value, fdr = BH over retained genes, and the shift-invariant
    effect size ``trend_range_log2`` or ``trend_difference_range_log2_<level>``:
    max - min of the fitted log2-CPM trend over the observed unit pseudotime
    range, or of the trend difference to the reference over the range where
    every condition has retained units (``parameters['shared_pseudotime_range']``);
    NaN for filtered genes), ``units``, ``design``, ``parameters`` and
    ``diagnostics``. With ``condition_column``, levels without a shared
    pseudotime range raise, and levels covering different pseudotime bins warn.

    Parameters
    ----------
    trajectory : required
        ``order_monocle2_cells`` / ``fit_monocle2_trajectory`` result, or a barcode-indexed
        pseudotime Series.
    counts : required
        Raw integer counts, genes x cells: DataFrame, or sparse matrix with
        ``gene_ids``/``cell_ids``; only trajectory cells are used.
    metadata : required
        Cell metadata indexed by barcode containing ``sample_column`` (and ``condition_column``).
    sample_column : default None
        Metadata column of the biological sample (replicate unit). ``None`` uses the only one of
        ``sample_id``, ``sample``, ``orig.ident``, ``orig_ident`` among the columns of this table;
        it raises when there is none or several.
    condition_column : default None
        Optional sample-level condition column (constant within each sample; >= 2 levels, each with
        >= 2 retained samples).
    states : default None
        Optional list of State labels restricting the trajectory (e.g. one lineage); requires a
        trajectory result.
    gene_ids : default None
        Gene IDs for sparse counts.
    cell_ids : default None
        Cell IDs for sparse counts.
    n_bins : default 5
        Number of global pseudotime quantile bins (integer >= 2).
    min_cells_per_unit : default 10
        Units with fewer cells are excluded (integer >= 1).
    min_units_per_sample : default 2
        Samples with fewer retained units are excluded (integer >= 2).
    spline_df : default 3
        Natural-spline degrees of freedom (integer >= 1; 1 gives a linear term).
    min_count : default 10
        ``filterByExpr`` minimum count (scaled to CPM by the median library size).
    min_total_count : default 15
        ``filterByExpr`` minimum total count per gene.
    large_n : default 10
        ``filterByExpr`` group size above which the required support is relaxed.
    min_prop : default 0.7
        ``filterByExpr`` proportion used for the relaxation (in (0, 1]).
    max_n_samples : default 40
        ``filterByExpr`` cap on required sample support (positive integer, or ``numpy.inf`` to
        disable).

    Returns
    -------
    dict with ``statistics`` (``gene_id``, ``passed_filter``, ``ave_expr``, ``f_statistic``,
    ``p_value``, ``fdr``, and ``trend_range_log2`` or ``trend_difference_range_log2_<level>``),
    ``units`` (per unit: ``sample_id``, ``bin``, cells, mean pseudotime, inclusion reason, library
    size, norm factor), ``design``, ``parameters`` and ``diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_ext_sample import run_monocle2_sample_pseudotime_test
    >>> sample_test = run_monocle2_sample_pseudotime_test(trajectory, counts_df, metadata, sample_column='sample', n_bins=5)
    """
    if not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique:
        raise ValueError('metadata must be a DataFrame with unique columns')
    from sctidy.core._idents import resolve_sample_column
    sample_column = resolve_sample_column(metadata, sample_column, caller='run_monocle2_sample_pseudotime_test')
    keys = [sample_column] + ([] if condition_column is None else [condition_column])
    if any(not isinstance(k, str) or k not in metadata for k in keys) or len(set(keys)) != len(keys):
        raise ValueError('sample_column/condition_column must be distinct metadata columns')
    n_bins = check_int(n_bins, 'n_bins', 2)
    min_cells = check_int(min_cells_per_unit, 'min_cells_per_unit', 1)
    min_units = check_int(min_units_per_sample, 'min_units_per_sample', 2)
    spline_df = check_int(spline_df, 'spline_df', 1)
    check_nonnegative(min_count, 'min_count')
    check_nonnegative(min_total_count, 'min_total_count')
    check_nonnegative(large_n, 'large_n')
    check_fraction(min_prop, 'min_prop')
    if max_n_samples != np.inf:
        check_int(max_n_samples, 'max_n_samples', 1)

    pt = _pseudotime(trajectory, states)
    cells = pt.index
    meta = metadata.copy()
    meta.index = meta.index.astype(str)
    if meta.index.has_duplicates:
        raise ValueError('metadata barcodes must be unique')
    absent = cells.difference(meta.index)
    if len(absent):
        raise ValueError(f'{len(absent)} trajectory cells are absent from metadata, e.g. {absent[0]}')
    meta = meta.loc[cells]
    samples = np.array([_label(v, sample_column) for v in meta[sample_column]], dtype=object)
    genes, columns, matrix = _cell_counts(counts, gene_ids, cell_ids, cells)

    edges = np.quantile(pt.to_numpy(), np.linspace(0, 1, n_bins + 1))
    bins = np.searchsorted(edges[1:-1], pt.to_numpy(), side='right') + 1
    cell_units = pd.DataFrame({'sample_id': samples, 'bin': bins, 'Pseudotime': pt.to_numpy()}, index=cells)
    if condition_column is not None:
        conditions = np.array([_label(v, condition_column) for v in meta[condition_column]], dtype=object)
        per_sample = pd.Series(conditions).groupby(samples).nunique()
        if (per_sample > 1).any():
            raise ValueError(f'{condition_column} must be constant within each sample')
        cell_units['condition'] = conditions
    units = (cell_units.groupby(['sample_id', 'bin'], sort=True)
             .agg(n_cells=('Pseudotime', 'size'), mean_pseudotime=('Pseudotime', 'mean'))
             .reset_index())
    if condition_column is not None:
        units['condition'] = units['sample_id'].map(dict(zip(samples, conditions)))
    units.index = [f'{s}|bin{b}' for s, b in zip(units['sample_id'], units['bin'])]
    if units.index.has_duplicates:
        raise ValueError('sample labels collide with the unit ID scheme <sample>|bin<k>')
    units['reason'] = np.where(units['n_cells'] < min_cells, 'too_few_cells', '')
    kept_per_sample = units.loc[units['reason'] == ''].groupby('sample_id').size()
    thin = set(kept_per_sample.index[kept_per_sample < min_units])
    units.loc[(units['reason'] == '') & units['sample_id'].isin(thin), 'reason'] = 'sample_too_few_units'
    units['included'] = units['reason'] == ''
    used = units.loc[units['included']].copy()
    kept_samples = sorted(set(used['sample_id']))
    if len(kept_samples) < 2:
        raise ValueError('at least two samples with enough retained units are required')
    if condition_column is not None:
        levels = sorted(set(used['condition']))
        per_level = used.groupby('condition')['sample_id'].nunique()
        if len(levels) < 2 or (per_level < 2).any():
            raise ValueError('condition_column needs >= 2 levels, each with >= 2 retained samples')

    # Pseudobulk: sum raw counts of the included cells of each unit.
    unit_of_cell = pd.Series([f'{s}|bin{b}' for s, b in zip(cell_units['sample_id'], cell_units['bin'])],
                             index=cells)
    unit_of_cell = unit_of_cell[unit_of_cell.isin(used.index)]
    position = columns.get_indexer(unit_of_cell.index)
    unit_code = used.index.get_indexer(unit_of_cell.to_numpy())
    indicator = sparse.csr_matrix((np.ones(len(position)), (position, unit_code)),
                                  shape=(len(columns), len(used)))
    summed = matrix @ indicator
    summed = summed.toarray() if sparse.issparse(summed) else np.asarray(summed, dtype=float)
    pseudobulk = pd.DataFrame(summed, index=genes, columns=used.index)
    values = validate_counts(pseudobulk)

    group = used['bin'].map(lambda b: f'bin{b}')
    if condition_column is not None:
        group = used['condition'] + '|' + group
    keep = filter_by_expr(pseudobulk, group=group.to_numpy(), min_count=min_count,
                          min_total_count=min_total_count, large_n=large_n, min_prop=min_prop,
                          max_n_samples=max_n_samples).to_numpy()
    if keep.sum() < 2:
        raise ValueError('fewer than two genes pass filterByExpr')
    retained = values[keep]
    lib = retained.sum(axis=0)
    if (lib <= 0).any():
        raise ValueError('zero unit library after expression filtering')
    nf = tmm_normalization(pseudobulk.loc[keep], reference_sample=None)['norm_factors'].to_numpy()
    effective = lib * nf
    used['library_size'], used['norm_factor'] = lib, nf

    # Design: sample fixed effects + ns(mean pseudotime) [+ condition x spline].
    t = used['mean_pseudotime'].to_numpy()
    lo, hi = float(t.min()), float(t.max())
    if hi <= lo:
        raise ValueError('retained units span no pseudotime range')
    shared = (lo, hi)
    if condition_column is not None:
        # Condition curves are compared only where every level has retained units; outside that
        # range a level's curve is an extrapolation.
        by_level = used.groupby('condition')['mean_pseudotime']
        shared = (float(by_level.min().max()), float(by_level.max().min()))
        if shared[1] <= shared[0]:
            raise ValueError('condition levels share no pseudotime range (retained unit mean pseudotime '
                             'per level: ' + ', '.join(f'{k} {v.min():.3g}-{v.max():.3g}' for k, v in by_level)
                             + '); the condition x trend test needs overlapping trajectories')
        covered = used.groupby('condition')['bin'].agg(lambda b: tuple(sorted(set(b))))
        if covered.nunique() > 1:
            warnings.warn('condition levels cover different pseudotime bins ('
                          + '; '.join(f'{k}: {list(v)}' for k, v in covered.items())
                          + '); the F test extrapolates each curve beyond its own units, and '
                          'trend_difference_range_log2 is taken over the shared range '
                          f'{shared[0]:.3g}-{shared[1]:.3g} only', UserWarning, stacklevel=2)
    grid = np.linspace(*shared, _GRID)  # effect sizes: full range, or the conditions' shared range
    if spline_df == 1:  # column space of R ns(x, df=1): linear in x
        basis, grid_basis = ((t - lo) / (hi - lo))[:, None], ((grid - lo) / (hi - lo))[:, None]
    else:
        basis, (boundary, interior) = _natural_spline_basis(t, spline_df, intercept=False, return_knots=True)
        grid_basis = _natural_spline_basis(grid, spline_df, intercept=False, boundary_knots=boundary,
                                           interior_knots=interior)
    spline = [f'ns{j + 1}' for j in range(spline_df)]
    design = pd.DataFrame({f'sample_{s}': (used['sample_id'] == s).astype(float).to_numpy() for s in kept_samples},
                          index=used.index)
    for j, name in enumerate(spline):
        design[name] = basis[:, j]
    tested = spline
    if condition_column is not None:
        tested = []
        for level in levels[1:]:
            on = (used['condition'] == level).to_numpy(dtype=float)
            for j, name in enumerate(spline):
                design[f'{level}:{name}'] = on * basis[:, j]
                tested.append(f'{level}:{name}')
    x = design.to_numpy()
    rank = np.linalg.matrix_rank(x)
    residual_df = len(x) - x.shape[1]
    if rank != x.shape[1] or residual_df <= 0:
        raise ValueError(f'design is rank deficient or has no residual df ({len(x)} units, '
                         f'{x.shape[1]} columns, rank {rank}); lower spline_df or add units')

    v = voom(retained, design=design, lib_size=effective, normalize_method='none', plot=False,
             adaptive_span=True)
    if not np.all(np.isfinite(v['weights']) & (v['weights'] > 0)):
        raise ValueError('nonfinite/nonpositive voom weights')
    weighted = lm_fit(v, design=design)
    contrasts = pd.DataFrame(0., index=design.columns, columns=tested)
    for name in tested:
        contrasts.loc[name, name] = 1.
    fit = e_bayes(contrasts_fit(weighted, contrasts), trend=False, robust=False)
    p = np.asarray(fit['F_p_value'], dtype=float)
    q = np.full(len(p), np.nan)
    finite = np.isfinite(p)
    q[finite] = p_adjust_bh(p[finite])

    statistics = pd.DataFrame({'gene_id': genes.to_numpy(), 'passed_filter': keep})
    coef = np.asarray(weighted['coefficients'], dtype=float)
    col = {name: i for i, name in enumerate(design.columns)}
    effects = {}
    if condition_column is None:
        curve = grid_basis @ coef[:, [col[n] for n in spline]].T
        effects['trend_range_log2'] = curve.max(axis=0) - curve.min(axis=0)
    else:
        for level in levels[1:]:
            curve = grid_basis @ coef[:, [col[f'{level}:{n}'] for n in spline]].T
            effects[f'trend_difference_range_log2_{level}'] = curve.max(axis=0) - curve.min(axis=0)
    for column, values_ in [('ave_expr', v['E'].mean(axis=1)), ('f_statistic', np.asarray(fit['F'], dtype=float)),
                            ('p_value', p), ('fdr', q), *effects.items()]:
        statistics[column] = np.nan
        statistics.loc[keep, column] = values_

    unit_table = units.copy()
    unit_table['library_size'] = used['library_size'].reindex(unit_table.index)
    unit_table['norm_factor'] = used['norm_factor'].reindex(unit_table.index)
    required = required_sample_support(int(group.value_counts().min()), large_n=large_n, min_prop=min_prop,
                                       max_n_samples=max_n_samples)
    parameters = dict(sample_column=sample_column, condition_column=condition_column,
                      states=None if states is None else [str(s) for s in states], n_bins=n_bins,
                      bin_edges=edges.tolist(), min_cells_per_unit=min_cells,
                      min_units_per_sample=min_units, spline_df=spline_df,
                      spline_boundary=(lo, hi), shared_pseudotime_range=shared, min_count=float(min_count),
                      min_total_count=float(min_total_count), large_n=float(large_n),
                      min_prop=float(min_prop), max_n_samples=float(max_n_samples),
                      filter_required_units=required,
                      reference_condition=None if condition_column is None else levels[0],
                      tested_columns=list(tested), voom_adaptive_span=True)
    diagnostics = dict(extension=EXTENSION_NOTE, model=MODEL_NOTE, biological_replicates=True,
                       replicate_unit=sample_column, observation_unit='sample x pseudotime bin',
                       hypothesis=('common within-sample pseudotime trend' if condition_column is None
                                   else 'trend shape differs between conditions'),
                       n_cells=int(used['n_cells'].sum()), n_samples=len(kept_samples),
                       n_units=len(used), n_units_excluded=int((~units['included']).sum()),
                       samples_excluded=sorted(set(units['sample_id']) - set(kept_samples)),
                       n_genes=len(genes), n_genes_tested=int(keep.sum()), residual_df=int(residual_df),
                       df_prior=float(np.atleast_1d(fit['df_prior'])[0]), fdr_scope='retained genes')
    return dict(statistics=statistics, units=unit_table, design=design, parameters=parameters,
                diagnostics=diagnostics)
