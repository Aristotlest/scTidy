"""Local GSVA using GSEApy's native GSVA implementation."""
from __future__ import annotations

import math
import numbers

import numpy as np
import pandas as pd

from sctidy.stats.overrepresentation import _gene_sets, _size_bounds
from sctidy._utils.checks import _bool_flag
from sctidy._utils._leave_one_out import _audit, _design_signature, _effect_changes
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import require_single_thread, single_threaded
from sctidy.core._boundary import sctidy_io


class _ExactIdGSVA:
    """Disable GSEApy's uppercase heuristic while retaining its algorithm."""
    def check_uppercase(self, gene_list):
        return True


@single_threaded
def run_gsva(
    expression,
    *,
    gene_sets,
    kcdf="Gaussian",
    weight=1.0,
    mx_diff=True,
    abs_rnk=False,
    min_gene_set_size=15,
    max_gene_set_size=1000,
    random_seed=42,
    n_jobs=1,
    duplicate_genes="error",
):
    """Run local GSEApy GSVA on a genes-by-samples DataFrame.

    IDs are matched exactly. The result is a copy of GSEApy's long result
    table; this function does not mutate or save an expression container.
    ``duplicate_genes='first'`` keeps the first row per gene ID with a warning,
    as R run_gsva.R does; the default ``'error'`` rejects duplicates.
    ``n_jobs``: only 1 is supported in this release. Rows with constant
    values (including all-zero rows) are discarded with a warning before
    scoring and before gene-set size filtering, as R GSVA does.

    Parameters
    ----------
    expression : required
        Genes-by-samples DataFrame with nonblank string IDs, at least two genes and two samples,
        and finite values (nonnegative integer counts for ``kcdf='Poisson'``).
    gene_sets : required
        Mapping of term to gene IDs, or a local GMT file path. Size bounds apply after intersecting
        with the expression genes; terms covering the whole background are excluded.
    kcdf : default 'Gaussian'
        ``'Gaussian'`` for continuous/log expression, or ``'Poisson'`` for nonnegative integer
        counts.
    weight : default 1.0
        Finite nonnegative rank weight passed to the backend; it is bounded so that the rank-power
        sums stay within float64 range.
    mx_diff : default True
        Bool passed to GSEApy GSVA ``mx_diff``.
    abs_rnk : default False
        Bool passed to GSEApy GSVA ``abs_rnk``.
    min_gene_set_size : default 15
        Positive integer minimum gene-set size after intersection (GSEApy default; R ``run_gsva.R``
        and GSVA ``gsvaParam`` use 1).
    max_gene_set_size : default 1000
        Integer maximum gene-set size after intersection (>= ``min_gene_set_size``), or
        ``math.inf`` (GSEApy default 1000; R ``run_gsva.R`` and GSVA ``gsvaParam`` use ``Inf``).
    random_seed : default 42
        Integer in [0, 2**64 - 1] passed to GSEApy as ``seed``.
    n_jobs : default 1
        Only 1 is supported in this release.
    duplicate_genes : default 'error'
        ``'error'`` rejects duplicate gene IDs; ``'first'`` keeps the first row per ID with a
        warning, as R ``run_gsva.R`` does.

    Returns
    -------
    copy of GSEApy's native long result table (``res2d``, columns ``Name``, ``Term``, ``ES``).

    Examples
    --------
    >>> from sctidy.stats.gsva_analysis import run_gsva
    >>> gsva_long = run_gsva(log_expression, gene_sets='h.all.v2024.1.Hs.symbols.gmt', kcdf='Gaussian')
    """
    if not isinstance(expression, pd.DataFrame):
        raise TypeError("expression must be a pandas DataFrame.")
    if duplicate_genes not in ("error", "first"):
        raise ValueError("duplicate_genes must be 'error' or 'first'.")
    if duplicate_genes == "first" and not expression.index.is_unique:
        import warnings

        warnings.warn("Duplicate gene IDs: retaining the first row per ID, as in R run_gsva.R.",
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        expression = expression.loc[~expression.index.duplicated(keep="first")]
    if expression.shape[0] < 2 or expression.shape[1] < 2:
        raise ValueError("expression must contain at least two genes and two samples.")
    for axis_name, axis in (("index", expression.index), ("columns", expression.columns)):
        if not axis.is_unique:
            raise ValueError(f"expression {axis_name} must contain unique IDs.")
        if any(not isinstance(value, str) for value in axis):
            raise TypeError(f"expression {axis_name} entries must be strings.")
        if any(not value.strip() for value in axis):
            raise ValueError(f"expression {axis_name} entries must not be blank.")
    if kcdf not in ("Gaussian", "Poisson"):
        raise ValueError("kcdf must be 'Gaussian' or 'Poisson'.")
    raw = expression.to_numpy()
    for value in raw.flat:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise TypeError("expression values must be finite real numbers, not booleans.")
        if not math.isfinite(value):
            raise ValueError("expression values must be finite.")
    values = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("expression values must be finite after float64 conversion.")
    # R GSVA (2.0.7 and 3.0.0) .filterGenes/.filter_rows_mask: dense rows whose
    # min equals max are discarded before row normalization; fewer than two
    # remaining rows is an error. Gene sets are then mapped to the kept rows.
    constant = values.min(axis=1) == values.max(axis=1)
    if constant.any():
        import warnings

        n_constant = int(constant.sum())
        if expression.shape[0] - n_constant < 2:
            raise ValueError("Less than two rows left after discarding rows with constant values (as R GSVA).")
        warnings.warn(f"{n_constant} row(s) with constant values throughout the columns are discarded, "
                      "as in R GSVA.", UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        expression = expression.loc[~constant]
        values = values[~constant]
    if kcdf == "Gaussian":
        # GSEApy's Rust backend computes row mean, squared deviations, variance,
        # then bandwidth = sqrt(variance) / 4. Reject arithmetic that would
        # underflow/overflow there (constant rows were discarded above).
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for row in values:
                mean = np.sum(row, dtype=np.float64) / row.size
                variance_terms = (mean - row) ** 2
                variance = np.sum(variance_terms, dtype=np.float64) / (row.size - 1)
                bandwidth = np.sqrt(variance) / 4.0
                if (not math.isfinite(mean) or not np.isfinite(variance_terms).all()
                        or np.any((mean != row) & (variance_terms == 0.0))
                        or not math.isfinite(variance) or variance == 0.0
                        or not math.isfinite(bandwidth) or bandwidth == 0.0):
                    raise ValueError(
                        "Gaussian kcdf row variance/bandwidth is outside safe float64 range."
                    )
    # R GSVA accepts negative values under the Gaussian kernel; GSEApy Poisson mode would clip them.
    if kcdf == "Poisson" and (np.any(values < 0) or not np.equal(values, np.floor(values)).all()):
        raise ValueError("Poisson kcdf requires nonnegative integer counts.")
    min_gene_set_size, max_gene_set_size = _size_bounds(min_gene_set_size, max_gene_set_size)
    n_jobs = require_single_thread(n_jobs, "n_jobs")
    if isinstance(weight, bool) or not isinstance(weight, numbers.Real) or not math.isfinite(weight) or weight < 0:
        raise ValueError("weight must be a finite nonnegative real number.")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int) or not 0 <= random_seed <= 2**64 - 1:
        raise ValueError("random_seed must be an integer in [0, 2**64 - 1].")
    if not isinstance(mx_diff, bool) or not isinstance(abs_rnk, bool):
        raise TypeError("mx_diff and abs_rnk must be booleans.")

    sets = _gene_sets(gene_sets)
    background = set(expression.index)
    eligible = {}
    for term, genes in sets.items():
        matched = list(dict.fromkeys(gene for gene in genes if gene in background))
        if min_gene_set_size <= len(matched) <= max_gene_set_size and len(matched) < len(background):
            eligible[term] = matched
    if not eligible:
        raise ValueError("No gene sets meet size bounds after intersection with expression genes; full-background sets are excluded by GSEApy.")

    # Rust assigns each gene a rank score abs(rank - n_genes / 2). Bound the
    # largest possible term sum before the backend evaluates rank_score^weight.
    max_rank = expression.shape[0] // 2
    max_term_size = max(map(len, eligible.values()))
    log_power_sum = weight * math.log(max_rank) + math.log(max_term_size)
    if log_power_sum > math.log(np.finfo(np.float64).max):
        raise ValueError(
            "weight is too large for the expression rank range and term sizes "
            "to remain within float64 range."
        )

    from gseapy.gsva import GSVA

    class _GSVAExact(_ExactIdGSVA, GSVA):
        pass

    # Convert to a private float64 frame, never modifying the caller's object.
    # Rows are reversed on purpose: each gene's kcdf statistic depends only on its
    # own row, so row order only decides exact ties. GSEApy's Rust ranking gives
    # the earlier row the lower rank at ties; reversing reproduces R GSVA
    # colRanks(Z, ties.method = "last"). Exact ties arise easily with few samples
    # (e.g. saturated Gaussian kcdf values).
    data = pd.DataFrame(values[::-1].copy(), index=expression.index[::-1].copy(),
                        columns=expression.columns.copy())
    runner = _GSVAExact(
        data=data,
        gene_sets=eligible,
        outdir=None,
        kcdf=kcdf,
        weight=weight,
        mx_diff=mx_diff,
        abs_rnk=abs_rnk,
        min_size=min_gene_set_size,
        max_size=max(map(len, eligible.values())),     # sets are filtered above; finite for the backend
        seed=random_seed,
        threads=n_jobs,
        verbose=False,
    )
    runner.run()
    return runner.res2d.copy()


@sctidy_io
@single_threaded
def compare_gsva_groups(
    gsva_scores, sample_metadata, comparisons, *, adjusted_p_value_cutoff=0.05,
    sample_column="sample_id", groupby="groups_", pathway_column=0,
):
    """Compare pathway scores between sample groups with limma ``~0 + group``.

    Port of the R function ``compare_gsva_scores`` in run_gsva.R (bulk sample
    groups, named contrasts). ``compare_score_conditions`` is the separate
    condition-versus-reference test with an explicit biological unit
    (independent or paired design).

    ``gsva_scores`` is R-shaped: one pathway column (name or 0-based position)
    plus numeric sample columns. ``sample_metadata`` maps ``sample_column``
    to the group column ``groupby`` (R ``groups_``). Every score sample needs
    metadata; extra metadata rows are ignored. All groups enter one design, so the residual
    variance is pooled across every group, as in R; any group size is allowed
    while the design is full rank with positive residual df. ``comparisons``
    use the bounded ``makeContrasts`` arithmetic of ``bulk_limma`` (names,
    finite scalars, + - * / and parentheses); group labels must be ASCII
    identifiers and are never repaired.

    One lm_fit/contrasts_fit/e_bayes(trend=False, robust=False) call; each
    table follows ``topTable(coef=i, n=Inf, adjust.method="BH")``: columns
    log_fc, ave_expr, t, p_value, fdr, log_odds (limma logFC, AveExpr, t, P.Value,
    adj.P.Val, B), rows sorted by log_odds descending
    (ties keep input order), then ``term_id`` (R ``Pathway``) and ``regulation`` (``up``/``down`` when
    fdr < cutoff and log_fc > 0 / < 0, else ``not_significant``; the same
    vocabulary as ``bulk_limma``). R's Direction/Significant pair is folded into this
    one column; R labelled logFC == 0 as DN. Scores must be finite; NA scores
    and duplicated pathway IDs are rejected. R returns an empty plot list, so
    no plots are produced. Returns ``{'df': {comparison: DataFrame}, 'fit',
    'design', 'contrasts', 'sample_metadata'}``.

    Parameters
    ----------
    gsva_scores : required
        R-shaped DataFrame with one pathway column of unique nonblank IDs and finite numeric sample
        columns.
    sample_metadata : required
        DataFrame that maps sample IDs to groups. Every score sample needs a row; extra rows are
        ignored.
    comparisons : required
        Named contrasts in the bounded ``makeContrasts`` arithmetic of ``bulk_limma``: group names,
        finite scalars, ``+ - * /`` and parentheses.
    adjusted_p_value_cutoff : default 0.05
        Value in (0, 1]; rows get ``regulation`` ``up``/``down`` (by the sign of ``log_fc``) when
        ``fdr`` is below it, otherwise ``not_significant``.
    sample_column : default 'sample_id'
        Metadata column of sample IDs.
    groupby : default 'groups_'
        Metadata column of group labels; labels must be ASCII identifiers that are not Python
        keywords.
    pathway_column : default 0
        Name or 0-based position of the pathway column in ``gsva_scores``.

    Returns
    -------
    dict with these keys: - ``df``: a DataFrame per comparison, with ``log_fc``, ``ave_expr``,
    ``t``, ``p_value``, ``fdr``, ``log_odds``, ``term_id`` (R ``Pathway``) and ``regulation``
    (``up``/``down``/``not_significant``, as in ``bulk_limma``). - ``fit`` - ``design`` -
    ``contrasts`` - ``sample_metadata``

    Examples
    --------
    >>> from sctidy.stats.gsva_analysis import compare_gsva_groups
    >>> gsva_cmp = compare_gsva_groups(gsva_scores, sample_table, ['treated - control'], groupby='condition')
    """
    import keyword
    import re

    from sctidy._vendor.limma import contrasts_fit, e_bayes, lm_fit
    from sctidy.stats.bulk_limma import _expression_contrasts

    if not isinstance(gsva_scores, pd.DataFrame) or not isinstance(sample_metadata, pd.DataFrame):
        raise TypeError("gsva_scores and sample_metadata must be pandas DataFrames.")
    if gsva_scores.shape[1] < 2 or gsva_scores.shape[0] < 1:
        raise ValueError("gsva_scores needs a pathway column and sample columns.")
    if not gsva_scores.columns.is_unique:
        raise ValueError("gsva_scores column names must be unique.")
    if isinstance(pathway_column, (int, np.integer)) and not isinstance(pathway_column, (bool, np.bool_)):
        if not 0 <= pathway_column < gsva_scores.shape[1]:
            raise ValueError("pathway_column position is out of bounds (0-based).")
        pathway_column = gsva_scores.columns[pathway_column]
    if pathway_column not in gsva_scores.columns:
        raise ValueError("pathway_column must name an existing column or 0-based position.")
    pathways = pd.Index(gsva_scores[pathway_column])
    if any(not isinstance(v, str) or not v.strip() for v in pathways) or not pathways.is_unique:
        raise ValueError("Pathway IDs must be unique nonblank strings.")
    data = gsva_scores.drop(columns=pathway_column)
    if any(dtype.kind not in "iuf" for dtype in data.dtypes):
        raise ValueError("GSVA scores must be numeric (not boolean or complex).")
    values = data.to_numpy(dtype=float, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("GSVA scores must be finite.")
    if (not isinstance(sample_column, str) or not isinstance(groupby, str)
            or sample_column == groupby
            or not {sample_column, groupby} <= set(sample_metadata.columns)):
        raise ValueError("sample_metadata lacks required columns.")
    ids = pd.Index(sample_metadata[sample_column].astype(str))
    if not ids.is_unique:
        raise ValueError("sample IDs must be unique.")
    samples = pd.Index([str(c) for c in data.columns])
    if not samples.isin(ids).all():
        raise ValueError("Every GSVA sample needs metadata.")
    meta = sample_metadata.iloc[ids.get_indexer(samples)].copy(deep=True)
    meta.index = samples
    labels = meta[groupby]
    if labels.isna().any():
        raise ValueError("Some samples lack group metadata.")
    if any(not isinstance(g, str) or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", g) is None
           or keyword.iskeyword(g) for g in labels):
        raise ValueError("Group labels must be ASCII identifiers (not keywords); no name repair.")
    levels = sorted(set(labels))
    design = pd.DataFrame({g: (labels == g).astype(float).to_numpy() for g in levels}, index=samples)
    x = design.to_numpy()
    if np.linalg.matrix_rank(x) != x.shape[1] or x.shape[0] - x.shape[1] <= 0:
        raise ValueError("A full-rank design with positive residual df is required.")
    contrasts = _expression_contrasts(comparisons, levels)
    cutoff = adjusted_p_value_cutoff
    if (isinstance(cutoff, (bool, np.bool_)) or not isinstance(cutoff, numbers.Real)
            or not math.isfinite(cutoff) or not 0 < cutoff <= 1):
        raise ValueError("adjusted_p_value_cutoff must be in (0, 1].")
    from scipy.stats import false_discovery_control

    fit = e_bayes(contrasts_fit(lm_fit(values, design=design), contrasts), trend=False, robust=False)
    tables = {}
    for i, name in enumerate(contrasts.columns):
        p = np.asarray(fit["p_value"][:, i], dtype=float)
        table = pd.DataFrame({
            "log_fc": fit["coefficients"][:, i], "ave_expr": fit["Amean"], "t": fit["t"][:, i],
            "p_value": p, "fdr": false_discovery_control(p, method="bh"),
            "log_odds": fit["lods"][:, i],
        }, index=pathways.copy())
        # topTable sort.by = "B": order(lods, decreasing = TRUE), ties stable.
        table = table.iloc[np.argsort(-table["log_odds"].to_numpy(), kind="stable")]
        table["term_id"] = table.index.to_numpy()   # R column Pathway
        significant = (table["fdr"] < cutoff).to_numpy()
        table["regulation"] = np.select(
            [significant & (table["log_fc"] > 0).to_numpy(), significant & (table["log_fc"] < 0).to_numpy()],
            ["up", "down"], default="not_significant").astype(object)
        tables[name] = table
    return {"df": tables, "fit": fit, "design": design, "contrasts": contrasts, "sample_metadata": meta}


def _score_design(metadata, condition, biological_unit, reference, contrast, design):
    """Build an explicit full-rank two-condition Patsy design."""
    import patsy

    frame = pd.DataFrame({
        "effect": (metadata[condition] == contrast).astype(float).to_numpy(),
        "subject": pd.Categorical(metadata[biological_unit]).codes,
    })
    formula = "1 + effect" if design == "independent" else "1 + C(subject) + effect"
    matrix = patsy.dmatrix(formula, frame)
    vector = pd.DataFrame(0.0, index=matrix.design_info.column_names, columns=["effect"])
    vector.loc["effect", "effect"] = 1.0
    return matrix, vector


def _score_deletions(values, units, ref, alt, stats, support, unit_column, descriptive):
    """Compare group means for both independent units and complete pairs."""
    codes, names = pd.factorize(units, sort=False)
    reduced = []
    counts = []
    for mask, column in [(ref, 'n_reference'), (alt, 'n_contrast')]:
        # A unit contributes at most one score to this condition. For paired
        # scores the incomplete pairs have already been masked on both sides.
        contribution = np.full((len(values), len(names)), np.nan)
        contribution[:, codes[mask]] = values[:, mask]
        remaining = support[column].to_numpy()[:, None] - np.isfinite(contribution)
        # Sum the two sides separately so removing an extreme observation
        # does not cancel the whole contribution of the other units.
        contribution[np.isnan(contribution)] = 0
        without = np.zeros_like(contribution)
        without[:, 1:] = np.cumsum(contribution[:, :-1], axis=1)
        without[:, :-1] += np.cumsum(contribution[:, :0:-1], axis=1)[:, ::-1]
        reduced.append(np.divide(without, remaining,
                                 out=np.full_like(contribution, np.nan), where=remaining > 0))
        counts.append(remaining)
    minimum = 1 if descriptive else 2
    nr, na = counts
    eligible = (nr >= minimum) & (na >= minimum)
    full_ok = (support.n_reference >= minimum) & (support.n_contrast >= minimum)
    change = reduced[1] - reduced[0]
    full = stats.effect.where(full_ok).to_numpy()
    table = pd.DataFrame({
        'pathway': np.repeat(stats.index.to_numpy(), len(names)),
        'omitted_unit': np.tile(names, len(stats)), 'n_units_remaining': len(names) - 1,
        'n_reference_remaining': nr.ravel(), 'n_contrast_remaining': na.ravel(),
        'full_effect': np.repeat(full, len(names)),
        'full_status': np.repeat(np.where(full_ok, 'ok', 'insufficient_units'), len(names)),
        'effect_without_unit': np.where(eligible, change, np.nan).ravel(),
        'status': np.where(eligible, 'ok', 'insufficient_units').ravel(),
    })
    return _effect_changes(table, unit_column, 'score_difference')


@sctidy_io
@single_threaded
def compare_score_conditions(
    scores, *, sample_metadata, condition, biological_unit, reference, contrast,
    design, descriptive=False, max_memory_bytes=512 * 1024 ** 2, leave_one_out=False,
):
    """Compare signed continuous pathways-by-samples scores with the vendored limma port.

    The effect is contrast minus reference, in original score units. Metadata
    is indexed by sample ID. Biological units must be independent, or complete
    subjects with one sample per condition for a paired fixed-subject design.
    No normalization, log transform, file output or axis inference is performed.

    Parameters
    ----------
    scores : required
        Pathways-by-samples DataFrame of real numeric scores with unique nonblank string IDs; NA is
        allowed, infinite values are not.
    sample_metadata : required
        DataFrame indexed by sample ID; its index must match the columns of ``scores`` exactly.
    condition : required
        Metadata column holding exactly the two condition labels.
    biological_unit : required
        Metadata column of biological units; it must differ from ``condition``.
    reference : required
        Reference condition label.
    contrast : required
        Contrast condition label; distinct from ``reference``.
    design : required
        ``'independent'`` (unique units, ``1 + effect``) or ``'paired'`` (one sample per unit and
        condition, ``1 + C(subject) + effect``).
    descriptive : default False
        Bool; when True, only group means and effects are reported without inference. When False,
        at least two units per condition are required.
    max_memory_bytes : default 512 * 1024 ** 2
        Positive integer budget in bytes; raises ``MemoryError`` if the estimated working memory
        exceeds it.
    leave_one_out : default False
        Compare mean differences on fixed scores after removing each unit. Keep complete pairs
        within each pathway. No additional limma tests are run.

    Returns
    -------
    dict with these keys: - ``statistics``: per pathway, ``effect``, ``mean_reference``,
    ``mean_contrast``, ``df_residual``, ``t``, ``p_value``, ``fdr`` and ``log_odds``. -
    ``support``: ``n_reference``, ``n_contrast``, ``n_pairs`` and ``eligible``. - ``design``: the
    full design matrix. - ``parameters``: the run settings, including the limma prior and the BH
    family size. - ``leave_one_out`` (optional) compares effects and remaining condition counts by
    pathway and omitted unit.

    Examples
    --------
    >>> from sctidy.stats.gsva_analysis import compare_score_conditions
    >>> score_cmp = compare_score_conditions(pathway_scores, sample_metadata=sample_table, condition='condition', biological_unit='donor', reference='control', contrast='treated', design='independent')
    """
    leave_one_out = _bool_flag(leave_one_out, 'leave_one_out')
    if not isinstance(scores, pd.DataFrame) or not isinstance(sample_metadata, pd.DataFrame):
        raise TypeError("scores and sample_metadata must be pandas DataFrames.")
    if scores.empty or not scores.index.is_unique or not scores.columns.is_unique:
        raise ValueError("scores must be nonempty with unique pathway and sample IDs.")
    for axis in (scores.index, scores.columns):
        if any(not isinstance(v, str) or not v.strip() for v in axis):
            raise ValueError("Score IDs must be nonblank strings.")
    if not sample_metadata.index.is_unique or not sample_metadata.columns.is_unique:
        raise ValueError("Metadata IDs and columns must be unique.")
    if set(sample_metadata.index) != set(scores.columns):
        raise ValueError("Metadata sample IDs must match score columns exactly.")
    if condition == biological_unit or condition not in sample_metadata or biological_unit not in sample_metadata:
        raise ValueError("Specify distinct existing condition and biological_unit columns.")
    if design not in ("independent", "paired") or not isinstance(descriptive, bool):
        raise ValueError("design must be independent or paired; descriptive must be boolean.")
    if reference == contrast or pd.isna(reference) or pd.isna(contrast):
        raise ValueError("reference and contrast must be distinct nonmissing labels.")
    metadata = sample_metadata.loc[scores.columns, [condition, biological_unit]].copy(deep=True)
    if metadata.isna().any().any():
        raise ValueError("Condition and biological unit cannot be missing.")
    if not metadata[condition].isin([reference, contrast]).all() or not all(
        (metadata[condition] == label).any() for label in (reference, contrast)
    ):
        raise ValueError("Metadata must contain exactly the specified two conditions.")
    if design == "independent":
        if metadata[biological_unit].duplicated().any():
            raise ValueError("Independent biological units must be unique; technical repeats are not replicates.")
    else:
        counts = metadata.groupby([biological_unit, condition], observed=True).size().unstack(fill_value=0)
        if not (counts.reindex(columns=[reference, contrast], fill_value=0) == 1).all().all():
            raise ValueError("Paired subjects require exactly one sample in each condition.")
    if (isinstance(max_memory_bytes, (bool, np.bool_)) or not isinstance(max_memory_bytes, numbers.Integral)
            or max_memory_bytes < 1):
        raise ValueError("max_memory_bytes must be a positive integer (bytes).")
    # Bound dense copies and backend working arrays before materializing values.
    estimate = scores.size * 8 * 16 + scores.shape[1] ** 2 * 8 * 4
    if leave_one_out:
        estimate += len(scores) * metadata[biological_unit].nunique() * 320
    if estimate > max_memory_bytes:
        raise MemoryError("Score comparison working estimate exceeds max_memory_bytes.")
    for dtype in scores.dtypes:
        if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_complex_dtype(dtype):
            raise TypeError("Scores must be real numeric values (NA allowed), not booleans.")
    values = scores.to_numpy(dtype=float, na_value=np.nan, copy=True)
    if np.isinf(values).any():
        raise ValueError("Infinite scores are not supported.")
    groups = metadata[condition].to_numpy()
    ref = groups == reference
    alt = groups == contrast
    if not descriptive and (ref.sum() < 2 or alt.sum() < 2):
        raise ValueError("Inference requires at least two biological units per condition.")
    full_design, _ = _score_design(metadata, condition, biological_unit, reference, contrast, design)
    support_rows, masks = [], {}
    stats = pd.DataFrame(np.nan, index=scores.index.copy(), columns=[
        "effect", "mean_reference", "mean_contrast", "df_residual", "t", "p_value", "fdr", "log_odds",
    ])
    for i, row in enumerate(values):
        valid = np.isfinite(row)
        if design == "paired":
            complete = metadata.loc[valid].groupby(biological_unit, observed=True).size()
            valid &= metadata[biological_unit].isin(complete.index[complete == 2]).to_numpy()
            if leave_one_out:
                row[~valid] = np.nan
        nr, na = int((valid & ref).sum()), int((valid & alt).sum())
        eligible = nr >= 2 and na >= 2
        support_rows.append((nr, na, nr if design == "paired" else np.nan, eligible))
        if nr:
            stats.iloc[i, 1] = row[valid & ref].mean()
        if na:
            stats.iloc[i, 2] = row[valid & alt].mean()
        stats.iloc[i, 0] = stats.iloc[i, 2] - stats.iloc[i, 1]
        if eligible and not descriptive:
            masks.setdefault(tuple(valid), []).append(i)
    support = pd.DataFrame(support_rows, index=scores.index.copy(), columns=[
        "n_reference", "n_contrast", "n_pairs", "eligible",
    ])
    prior = None
    if masks:
        from statsmodels.stats.multitest import multipletests

        from sctidy._vendor.limma import contrasts_fit, e_bayes, lm_fit

        ids, coefficients, unscaled, sigma, df_residual = [], [], [], [], []
        for mask, rows in masks.items():
            mask = np.asarray(mask)
            matrix, vector = _score_design(metadata.loc[mask], condition, biological_unit, reference, contrast, design)
            subset = values[np.ix_(rows, np.flatnonzero(mask))]
            fit = contrasts_fit(lm_fit(subset, design=np.asarray(matrix)), contrasts=vector.to_numpy())
            ids.extend(scores.index[rows])
            coefficients.append(np.asarray(fit["coefficients"], dtype=float).reshape(len(rows), 1))
            unscaled.append(np.asarray(fit["stdev_unscaled"], dtype=float).reshape(len(rows), 1))
            sigma.append(np.asarray(fit["sigma"], dtype=float).reshape(-1))
            df_residual.append(np.asarray(fit["df_residual"], dtype=float).reshape(-1))
        # Each one-dimensional contrast carries its own unscaled SE. Covariance
        # is unused for these marginal t/B tests; no multi-contrast F is requested,
        # so the merged fit carries no design.
        merged = {"coefficients": np.vstack(coefficients), "stdev_unscaled": np.vstack(unscaled),
                  "sigma": np.concatenate(sigma), "df_residual": np.concatenate(df_residual)}
        fit = e_bayes(merged, trend=False, robust=False)
        ids = pd.Index(ids)
        for column, array in (("effect", fit["coefficients"]), ("df_residual", fit["df_residual"]),
                              ("t", fit["t"]), ("p_value", fit["p_value"]), ("log_odds", fit["lods"])):
            stats.loc[ids, column] = np.asarray(array).reshape(-1)
        finite = np.isfinite(stats["p_value"])
        if finite.any():
            stats.loc[finite, "fdr"] = multipletests(stats.loc[finite, "p_value"], method="fdr_bh")[1]
        prior = {"df_prior": np.asarray(fit["df_prior"]).copy(), "s2_prior": np.asarray(fit["s2_prior"]).copy()}
    result = {
        "statistics": stats,
        "support": support,
        "design": pd.DataFrame(np.asarray(full_design), index=scores.columns.copy(), columns=full_design.design_info.column_names),
        "parameters": {"condition": condition, "biological_unit": biological_unit, "reference": reference,
                       "contrast": contrast, "design": design, "descriptive": descriptive,
                       "max_memory_bytes": int(max_memory_bytes), "backend": "sctidy._vendor.limma", "prior": prior,
                       "bh_family_size": int(np.isfinite(stats["p_value"]).sum())},
    }
    if leave_one_out:
        table = _score_deletions(values, metadata[biological_unit], ref, alt, stats, support,
                                 biological_unit, descriptive)
        result['leave_one_out'] = _audit(
            table, 'compare_score_conditions', source='scores',
            parameters={k: v for k, v in result['parameters'].items() if k != 'prior'},
            support=dict(n_samples=scores.shape[1], n_pathways=len(scores),
                         design=_design_signature(metadata, biological_unit, condition),
                         n_ineligible_for_inference=int((~support.eligible).sum()),
                         excluded_score_cells=int(np.isnan(values).sum())),
            limitation='Fixed scores and within-pathway complete pairs. No new moderated tests.')
    return result
