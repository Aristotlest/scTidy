"""Seurat 6 ``TrajDETest`` on AnnData (native Python, no R at runtime).

``run_trajectory_de`` ports ``TrajDETest.Seurat`` -> ``TrajDETest.Assay`` /
``StdAssay`` -> ``TrajDETest.default`` of Seurat 6.0.1, including its internal
``filterByExpr`` copy, ``FoldChange.default`` and the glmGamPoi 1.26.0 model
``glm_gp(counts, design = model.matrix(~ Traj + latent), size_factors = FALSE)``
followed by ``test_de(contrast = "Traj")`` (private port in
``_glmgampoi_122``).  See docs/SEURAT6_SAMPLE_LEVEL.md for the mapping,
deviations and boundaries.
"""
import math
import numbers
from collections.abc import Sequence

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy._kernels import glmgampoi_122 as _ggp
from sctidy._utils._matrix import _block_rows, _dense_values
from sctidy.core.single_cell import _complement_positions, _exclusions, _source, _validate_invert
from sctidy.core._species import tag_table_species
from sctidy.core._threads import single_threaded

__all__ = ['run_trajectory_de']

# The glmGamPoi port keeps R names (``pval``/``adj_pval``); the public table is
# renamed once at the return boundary so the R oracle can compare against R's
# own columns.
_R_TO_PUBLIC = {'p_Traj': 'p_value', 'adj_pval': 'fdr', 'beta_Traj': 'beta_trajectory',
                'lfc': 'log2_fold_change'}
_RESULT_COLUMNS = ['gene_id', 'beta_trajectory', 'p_value', 'fdr', 'avg_log2_fc', 'pct_1', 'pct_2']


def _r_round(x, digits):
    """R 4.x ``round(x, digits)`` (nmath ``fround``) for finite x >= 0 arrays."""
    x = np.asarray(x, dtype=float)
    out = x.copy()
    pow10 = 10.0 ** digits
    with np.errstate(invalid='ignore'):
        ok = np.isfinite(x) & (x != 0)
    xv = x[ok]
    l10x = math.log10(2) * (0.5 + np.floor(np.log2(np.abs(xv))))
    skip = l10x + digits > 15
    sgn = np.sign(xv)
    ax = np.abs(xv)
    x10 = ax * pow10
    i10 = np.floor(x10)
    xd = i10 / pow10
    xu = np.ceil(x10) / pow10
    du = xu - ax
    dd = ax - xd
    res = np.where((du < dd) | ((np.fmod(i10, 2.0) == 1) & (du == dd)), xu, xd)
    out[ok] = np.where(skip, xv, sgn * res)
    return out


def _r_quantile7(x, probs):
    """``stats::quantile(x, probs, type = 7)`` (R 4.5.3 arithmetic)."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    out = []
    for p in probs:
        index = 1 + max(n - 1, 0) * p          # type 7: fuzz = 0
        lo = math.floor(index)
        hi = math.ceil(index)
        qs = x[lo - 1]
        h = index - lo
        if index > lo and x[hi - 1] != qs:
            qs = (1 - h) * qs + h * x[hi - 1]
        out.append(qs)
    return out


def _labels(values, name, universe, universe_name, *, invert=False):
    if isinstance(values, str) or not isinstance(values, Sequence) and not isinstance(
            values, (np.ndarray, pd.Index)):
        raise TypeError(f'{name} must be a sequence of strings (not a single string)')
    values = _exclusions(universe, values, name) if invert else list(values)
    if not values and not invert:
        raise ValueError(f'{name} must not be empty')
    if not all(isinstance(v, str) for v in values):
        raise TypeError(f'{name} must contain only strings')
    if len(set(values)) != len(values):
        raise ValueError(f'{name} contains duplicates')
    missing = [v for v in values if v not in universe]
    if missing:
        raise KeyError(f'{name} not found in {universe_name}: {missing[:5]}')
    if invert:
        return universe[_complement_positions(universe, values, name)].tolist()
    return values


def _dense_rows(matrix, rows, cols):
    """Dense float features ``rows`` x cells ``cols`` from a cells x features matrix."""
    if sparse.issparse(matrix):
        sub = _dense_values(matrix[:, rows][cols])
    else:
        sub = np.asarray(matrix)[np.ix_(cols, rows)]
    return np.array(sub, dtype=float).T


def _model_matrix(frame):
    """``model.matrix(~ ., frame)`` with treatment contrasts.

    Numeric columns enter as is; bool columns become ``<name>TRUE``; string /
    object columns become factors with C-locale sorted levels; pandas
    categoricals keep their category order (unused levels are kept, as R
    keeps unused factor levels).  The first level is the reference.
    """
    cols = [np.ones(len(frame))]
    names = ['(Intercept)']
    for name in frame.columns:
        series = frame[name]
        if isinstance(series.dtype, pd.CategoricalDtype):
            levels = [str(v) for v in series.cat.categories]
            values = series.astype(str).to_numpy()
        elif pd.api.types.is_bool_dtype(series.dtype):
            cols.append(series.to_numpy(dtype=float))
            names.append(f'{name}TRUE')
            continue
        elif pd.api.types.is_numeric_dtype(series.dtype):
            cols.append(series.to_numpy(dtype=float))
            names.append(str(name))
            continue
        else:
            values = series.to_numpy(dtype=object)
            if not all(isinstance(v, str) for v in values):
                raise TypeError(f'latent column {name!r} must be numeric, bool, string or categorical')
            levels = sorted(set(values), key=lambda s: s.encode('utf-8'))
        if len(levels) < 2:
            raise ValueError(f'latent column {name!r}: contrasts can be applied only to factors '
                             'with 2 or more levels (R model.matrix error)')
        for level in levels[1:]:
            cols.append((values == level).astype(float))
            names.append(f'{name}{level}')
    return np.column_stack(cols), names


def _filter_by_expr(y, min_count, min_prop, large_n=10, min_total_count=15):
    """Seurat 6 internal ``filterByExpr`` with ``group = design = NULL``."""
    lib = y.sum(axis=0)
    mss = float(y.shape[1])
    if mss > large_n:
        mss = large_n + (mss - large_n) * min_prop
    cutoff = min_count / float(np.median(lib)) * 1e6
    with np.errstate(divide='ignore', invalid='ignore'):
        cpm = y / lib * 1e6
    hit = cpm >= cutoff
    # R: NaN CPM (zero library) makes rowSums NA, so the gene is not kept.
    has_nan = np.isnan(cpm).any(axis=1)
    tol = 1e-14
    keep_cpm = (hit.sum(axis=1) >= mss - tol) & ~has_nan
    keep_total = y.sum(axis=1) >= min_total_count - tol
    return keep_cpm & keep_total


def _fold_change(data, cells1, cells2, pseudocount):
    with np.errstate(divide='ignore', invalid='ignore'):
        m1, m2 = data[:, cells1], data[:, cells2]
        pct1 = _r_round((m1 > 0).sum(axis=1) / len(cells1), 3)
        pct2 = _r_round((m2 > 0).sum(axis=1) / len(cells2), 3)
        d1 = np.log2((np.expm1(m1).sum(axis=1) + pseudocount) / m1.shape[1])
        d2 = np.log2((np.expm1(m2).sum(axis=1) + pseudocount) / m2.shape[1])
    return d1 - d2, pct1, pct2


def _real(value, name, positive=False, nonneg=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value):
        raise ValueError(f'{name} must be a finite real number, not bool')
    if positive and value <= 0:
        raise ValueError(f'{name} must be > 0')
    if nonneg and value < 0:
        raise ValueError(f'{name} must be >= 0')
    return float(value)


@single_threaded
def run_trajectory_de(data, *, trajectory_column, counts_source=None, data_source=None,
                       latent_columns=None, cells=None, features=None,
                       log2_fc_cutoff=0.0, quantile_breaks=(1 / 3, 2 / 3), min_pct=0.1,
                       min_count=10, pseudocount=1.0, complete_results=False, invert=False):
    """Trajectory differential expression (Seurat 6 ``TrajDETest``).

    For each feature, fits the Gamma-Poisson GLM
    ``counts ~ Traj + latent`` with glmGamPoi 1.26.0 semantics (no size
    factors / offsets, Cox-Reid adjusted overdispersion, trended QL shrinkage)
    and tests the ``Traj`` coefficient with the quasi-likelihood F test.

    Parameters
    ----------
    data : AnnData
        Never modified.
    trajectory_column : str
        Numeric ``obs`` column (R ``traj.var``; exactly one).  Must be finite
        on the selected cells.
    counts_source, data_source : str or None
        ``'X'``, ``'layer:<key>'`` or ``'raw'``.  ``counts_source`` holds raw
        counts (R: ``TrajDETest`` always forces ``layer = "counts"``); it must
        be finite non-negative whole numbers.  ``data_source`` holds the
        log1p-normalised ``data`` layer used only for ``avg_log2_fc``/``pct``
        (R ``FoldChange`` on ``LayerData(object, "data")``).  Both sources must
        have identical feature IDs and order.  ``None`` takes the source
        registered in ``uns['sctidy']['sources']``: raw counts
        (``'layer:counts'``, else ``X``) for ``counts_source``, the one
        natural-log1p source (``'layer:lognorm'`` after ``normalize_log1p``)
        for ``data_source``.
    latent_columns : sequence of str, optional
        ``obs`` columns added to the design (R ``latent.vars``): numeric as is,
        bool as ``<name>TRUE``, strings as factors with C-locale sorted levels,
        categoricals in category order.  Missing values are rejected (R's
        ``model.matrix`` would silently drop rows and then fail).
    cells : sequence of str, optional
        Cells to model (R ``samples``), in the given order; default all.
    features : sequence of str, optional
        Candidate features (R ``features``), in the given order; default all.
    log2_fc_cutoff : float
        If non-zero, keep only filtered features with ``|avg_log2_fc| >=``
        threshold.
    quantile_breaks : (float, float)
        R ``prob.break.point``: type-7 quantiles of the trajectory; group 2
        (bottom) is ``Traj <= q1`` and group 1 (top) is ``Traj > q2``.
    min_pct : float
        Passed as ``min.prop`` to ``filterByExpr`` (as Seurat does).
    min_count : float
        ``filterByExpr`` ``min.count``.
    pseudocount : float
        R ``pseudocount.use`` in the fold-change mean function.
    complete_results : bool
        False returns ``gene_id, beta_trajectory, p_value, fdr, avg_log2_fc,
        pct_1, pct_2``; True returns every ``beta_*`` column plus ``name,
        p_value, fdr, f_statistic, df1, df2, log2_fold_change, gene_id, avg_log2_fc,
        pct_1, pct_2``.
    invert : default False
        Keep the complement of each supplied selection in original order: ``cells`` and
        ``features`` independently on the observation and source feature axes. Empty lists keep
        all; repeated exclusions count once. Selecting an entire axis or supplying no selection
        raises ``ValueError``.

    Returns
    -------
    pandas.DataFrame indexed by feature ID, sorted by ``p_value`` (stable).
    ``p_value`` is the raw quasi-likelihood F p-value (R ``p_Traj``) and
    ``fdr`` its Benjamini-Hochberg adjustment (R ``adj_pval``); the R names
    exist only inside the glmGamPoi port and the R-oracle comparison.

    Notes
    -----
    * R's trailing ``...`` arguments of ``TrajDETest`` are forwarded to
      ``TrajDETest.default`` and silently ignored there; this port accepts no
      extra keywords.
    * Overdispersion: glmGamPoi maximises a Cox-Reid log-likelihood whose
      ``log det`` term is wrong when the LU decomposition pivots (negative
      pivots are floored at 1e-50), while its score is correct, so ``nlminb``
      stops at points that are neither optimum.  This port returns the root
      of glmGamPoi's own score (the corrected maximum likelihood estimate).
      Near-zero dispersions (flat likelihood) and genes on which R falls back
      to a second ``nlminb`` run can still differ; see the documentation.
    * Rare glmGamPoi fallbacks (BFGS ``optim`` when Fisher scoring does not
      converge, ``optimize`` in group-wise fits) are not ported and raise.

    Examples
    --------
    >>> from sctidy.trajectory.differential_expression import run_trajectory_de
    >>> trajectory_de = run_trajectory_de(adata, trajectory_column='Pseudotime', counts_source='layer:counts', data_source='layer:lognorm')
    """
    if not isinstance(data, ad.AnnData):
        raise TypeError('data must be an AnnData object')
    if not isinstance(complete_results, (bool, np.bool_)):
        raise ValueError('complete_results must be bool')
    if not isinstance(trajectory_column, str) or trajectory_column not in data.obs:
        raise KeyError('trajectory_column must name an existing obs column (exactly one variable)')
    traj_series = data.obs[trajectory_column]
    if (pd.api.types.is_bool_dtype(traj_series.dtype)
            or not pd.api.types.is_numeric_dtype(traj_series.dtype)):
        raise TypeError('trajectory_column must be numeric (not bool or categorical)')
    latent_columns = [] if latent_columns is None else _labels(
        latent_columns, 'latent_columns', set(data.obs.columns), 'obs')
    if trajectory_column in latent_columns or 'Traj' in latent_columns:
        raise ValueError("latent_columns must not repeat trajectory_column or be named 'Traj'")
    log2_fc_cutoff = _real(log2_fc_cutoff, 'log2_fc_cutoff', nonneg=True)
    min_pct = _real(min_pct, 'min_pct', nonneg=True)
    min_count = _real(min_count, 'min_count', nonneg=True)
    pseudocount = _real(pseudocount, 'pseudocount', nonneg=True)
    if (isinstance(quantile_breaks, (str, bytes)) or not isinstance(quantile_breaks, Sequence)
            or len(quantile_breaks) != 2):
        raise ValueError('quantile_breaks must be a numeric vector of length 2.')
    quantile_breaks = [_real(q, 'quantile_breaks') for q in quantile_breaks]
    if not all(0 <= q <= 1 for q in quantile_breaks):
        raise ValueError("quantile_breaks must lie in [0, 1] ('probs' outside [0,1])")

    from sctidy.core._sources import COUNTS, LOG1P, resolve_source
    counts_source = resolve_source(data, counts_source, COUNTS)
    data_source = resolve_source(data, data_source, LOG1P)
    counts, counts_var = _source(data, counts_source)
    expression, data_var = _source(data, data_source)
    if not counts_var.index.equals(data_var.index):
        raise ValueError('counts_source and data_source must have identical feature IDs and order')
    obs_names = data.obs_names
    if not obs_names.is_unique:
        raise ValueError('obs_names must be unique')
    _validate_invert(invert, cells, features)
    cell_list = list(obs_names) if cells is None else _labels(
        cells, 'cells', obs_names, 'obs_names', invert=invert)
    feat_all = counts_var.index
    feature_list = list(feat_all) if features is None else _labels(
        features, 'features', feat_all, 'source features', invert=invert)
    cell_idx = obs_names.get_indexer(cell_list)
    feat_idx = feat_all.get_indexer(feature_list)

    traj = traj_series.to_numpy(dtype=float)[cell_idx]
    if not np.isfinite(traj).all():
        raise ValueError('trajectory_column must be finite on the selected cells')
    latent = data.obs.iloc[cell_idx][latent_columns].copy() if latent_columns else None
    if latent is not None:
        if latent.isna().any().any():
            raise ValueError('latent_columns must not contain missing values')
        for name in latent.columns:
            if pd.api.types.is_numeric_dtype(latent[name].dtype) and not pd.api.types.is_bool_dtype(
                    latent[name].dtype):
                if not np.isfinite(latent[name].to_numpy(dtype=float)).all():
                    raise ValueError(f'latent column {name!r} must be finite')

    y = _dense_rows(counts, feat_idx, cell_idx)
    if not np.isfinite(y).all() or (y < 0).any() or (y != np.round(y)).any():
        raise ValueError('counts_source must contain finite non-negative whole-number counts')

    keep = _filter_by_expr(y, min_count, min_pct)
    de_rows = np.flatnonzero(keep)
    if de_rows.size == 0:
        raise ValueError('No features pass filterByExpr (min_count / min_pct); nothing to test')
    de_features = [feature_list[i] for i in de_rows]

    q1, q2 = _r_quantile7(traj, quantile_breaks)
    bottom = cell_idx[traj <= q1]
    top = cell_idx[traj > q2]
    data_rows = feat_all.get_indexer(de_features)
    all_cells = np.arange(data.n_obs)
    step = _block_rows(data.n_obs, buffers=4)
    summaries = []
    for start in range(0, len(data_rows), step):
        data_sub = _dense_rows(expression, data_rows[start:start + step], all_cells)
        if not np.isfinite(data_sub).all():
            raise ValueError('data_source must be finite')
        summaries.append(_fold_change(data_sub, top, bottom, pseudocount))
    fc, pct1, pct2 = (np.concatenate(values) for values in zip(*summaries))
    fc_frame = pd.DataFrame({'avg_log2_fc': fc, 'pct_1': pct1, 'pct_2': pct2}, index=de_features)
    if log2_fc_cutoff != 0:
        sel = np.abs(fc) >= log2_fc_cutoff
        de_rows = de_rows[sel]
        de_features = [f for f, s in zip(de_features, sel) if s]
        if not de_features:
            raise ValueError('No features remain after log2_fc_cutoff')

    frame = pd.DataFrame({'Traj': traj})
    if latent is not None:
        latent.index = range(len(latent))
        frame = pd.concat([frame, latent], axis=1)
    design, coef_names = _model_matrix(frame)
    if design.shape[1] >= design.shape[0]:
        raise ValueError('The model matrix has at least as many columns as cells')

    y = y[de_rows]
    fit = _ggp.glm_gp(y, design)
    test = _ggp.test_de_contrast(fit, y, coef_names.index('Traj'))
    result = pd.DataFrame(fit['Beta'], index=de_features, columns=[f'beta_{c}' for c in coef_names])
    result['name'] = de_features
    result['p_Traj'] = test['pval']
    result['adj_pval'] = test['adj_pval']
    result['f_statistic'] = test['f_statistic']
    result['df1'] = test['df1']
    result['df2'] = test['df2']
    result['lfc'] = test['lfc']
    result['gene_id'] = de_features
    result = pd.concat([result, fc_frame.loc[de_features]], axis=1)
    order = np.argsort(result['p_Traj'].to_numpy(), kind='stable')   # NaN last like R order()
    result = result.iloc[order]
    # Vendor (R) names -> scTidy names, applied only on the public return path.
    result = result.rename(columns=_R_TO_PUBLIC)
    if not complete_results:
        result = result[_RESULT_COLUMNS].copy()
    return tag_table_species(result, data)
