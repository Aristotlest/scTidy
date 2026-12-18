"""Explicit caller-supplied EMT pattern scores; no built-in biological signature."""
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy.stats import ks_2samp
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

__all__ = ["score_emt_signed_z", "score_emt_ks"]


def _preflight(expression, signature, column, max_memory_bytes, signed):
    if not isinstance(expression, pd.DataFrame) or not isinstance(signature, pd.DataFrame):
        raise ValueError("expression and signature must be pandas DataFrames")
    if expression.empty:
        raise ValueError("Nonempty gene x observation expression required")
    for ids in (expression.index, expression.columns):
        if ids.has_duplicates or any(not isinstance(x, str) or not x.strip() for x in ids):
            raise ValueError("Expression IDs must be unique nonempty strings")
    if signature.empty or signature.columns.has_duplicates or not {"gene", column}.issubset(signature.columns):
        raise ValueError("Explicit nonempty signature with unique gene and sign/class columns required")
    genes = signature["gene"]
    if genes.duplicated().any() or any(not isinstance(x, str) or not x.strip() for x in genes):
        raise ValueError("Signature gene IDs must be unique nonempty strings")
    if column == "sign":
        if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating))
               or x not in (-1, 1) for x in signature[column]):
            raise ValueError("Signature sign must be real nonboolean -1/+1")
    elif not signature[column].isin(["Epi", "Mes"]).all():
        raise ValueError("Signature class must be Epi/Mes")
    if any(pd.api.types.is_bool_dtype(t) or pd.api.types.is_complex_dtype(t)
           or not pd.api.types.is_numeric_dtype(t) for t in expression.dtypes):
        raise ValueError("Real numeric nonboolean expression required")
    if (isinstance(max_memory_bytes, (bool, np.bool_)) or not isinstance(max_memory_bytes, (int, np.integer))
            or max_memory_bytes < 1):
        raise ValueError("max_memory_bytes must be a positive integer (bytes)")
    n_present = int(genes.isin(expression.index).sum())
    # Conservative working-array estimate, not a process RSS guarantee.
    scan_rows = min(expression.shape[0], 1024)
    cells = n_present * expression.shape[1]
    estimated = (scan_rows * expression.shape[1] * 24 +
                 cells * (64 if signed else 8) + len(signature) * 256 +
                 expression.shape[1] * 512) / 2**20
    if estimated * 2**20 > max_memory_bytes:
        raise MemoryError(f"Estimated working memory {estimated:.3f} MiB exceeds "
                          f"max_memory_bytes={int(max_memory_bytes)} bytes")
    # Validate the entire input in bounded row blocks, including non-signature genes.
    for start in range(0, expression.shape[0], 1024):
        block = expression.iloc[start:start + 1024].to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(block).all() or (block < 0).any():
            raise ValueError("Finite nonnegative expression required; missing values are not zero")
    support = signature[["gene", column]].copy(deep=True).reset_index(drop=True)
    support["present"] = support.gene.isin(expression.index)
    return support, estimated


@sctidy_io
@single_threaded
def score_emt_signed_z(expression, signature, *, expression_scale, max_memory_bytes=512 * 1024 ** 2):
    """Score genes x samples after log2(x+1), using sample SD and a shared denominator.

    Signature columns: gene/sign (-1 or +1). Missing genes are excluded; constant
    genes have NA contributions. Cohort-dependent scores are not EMT causal evidence.
    max_memory_bytes is a preflight estimate in bytes, not a hard RSS limit.

    Parameters
    ----------
    expression : required
        Genes x samples ``DataFrame`` (at least two samples) of finite non-negative real values
        with unique non-empty string IDs.
    signature : required
        ``DataFrame`` with unique ``gene`` IDs and a ``sign`` column containing -1 or +1.
    expression_scale : required
        Must be ``'linear_nonnegative'``.
    max_memory_bytes : default 512 * 1024 ** 2
        Positive integer preflight budget in bytes for estimated working arrays; exceeding it
        raises ``MemoryError`` (not a hard RSS limit).

    Returns
    -------
    ``dict`` with ``'statistics'`` (``observation``, ``score``, ``n_effective``, ``status``,
    ``n_positive``, ``positive_contribution``, ``n_negative``, ``negative_contribution``),
    ``'support'`` (``gene``, ``sign``, ``present``, ``status``), ``'contributions'`` (measured
    genes x samples) and ``'parameters'``.

    Examples
    --------
    >>> from sctidy.pp.emt_scoring import score_emt_signed_z
    >>> emt = score_emt_signed_z(bulk_expression, emt_signature, expression_scale='linear_nonnegative')
    """
    if expression_scale != "linear_nonnegative":
        raise ValueError("Signed-z requires expression_scale='linear_nonnegative'")
    support, estimated = _preflight(expression, signature, "sign", max_memory_bytes, True)
    if expression.shape[1] < 2:
        raise ValueError("At least two samples required")
    measured = support.loc[support.present]
    genes = measured.gene.tolist()
    if not genes:
        raise ValueError("No signature genes measured")
    logged = expression.loc[genes].to_numpy(dtype=float, copy=True)
    np.log2(logged + 1, out=logged)
    sd = logged.std(axis=1, ddof=1)
    usable = (np.ptp(logged, axis=1) > 0) & (sd > 0)
    contribution = np.full(logged.shape, np.nan)
    contribution[usable] = (logged[usable] - logged[usable].mean(axis=1, keepdims=True)) / sd[usable, None]
    signs = measured.sign.to_numpy(dtype=float)
    contribution *= signs[:, None]
    n = int(usable.sum())
    out = pd.DataFrame({"observation": expression.columns,
                        "score": contribution[usable].sum(axis=0) / n if n else np.nan,
                        "n_effective": n, "status": "ok" if n else "all_constant"})
    for sign, label in ((1, "positive"), (-1, "negative")):
        mask = usable & (signs == sign)
        out[f"n_{label}"] = int(mask.sum())
        out[f"{label}_contribution"] = contribution[mask].sum(axis=0) / n if n else np.nan
    state = dict(zip(genes, np.where(usable, "effective", "constant")))
    support["status"] = [state.get(g, "missing") for g in support.gene]
    return {"statistics": out, "support": support,
            "contributions": pd.DataFrame(contribution, index=genes, columns=expression.columns),
            "parameters": {"expression_scale": expression_scale, "transform": "log2(x+1)",
                           "ddof": 1, "denominator": "measured nonconstant signature genes",
                           "observation_unit": "sample", "max_memory_bytes": int(max_memory_bytes),
                           "estimated_working_mib": estimated}}


def _signed_branch(d_me, p_me, d_em, p_em):
    # Greater means CDF direction; retain strict legacy priority and positive ties.
    if p_me < 0.05:
        return -d_me, "mes_cdf_greater_significant"
    if p_em < 0.05:
        return d_em, "epi_cdf_greater_significant"
    if d_em >= d_me:
        return d_em, "nonsignificant_positive_or_tie"
    return -d_me, "nonsignificant_negative"


@sctidy_io
@single_threaded
def score_emt_ks(expression, signature, *, observation_unit, expression_scale, ks_method,
                 max_memory_bytes=512 * 1024 ** 2):
    """SciPy-backed descriptive KS score with explicit units, scale and requested method.

    Signature columns: gene/class (Epi or Mes). No transform is performed.
    Warnings are recorded and re-emitted; SciPy does not expose its successful
    algorithm. This is not claimed to be pointwise equivalent to R.

    Parameters
    ----------
    expression : required
        Genes x observations ``DataFrame`` of finite non-negative real values with unique non-empty
        string IDs.
    signature : required
        ``DataFrame`` with unique ``gene`` IDs and a ``class`` column containing ``'Epi'`` or
        ``'Mes'``; each class needs at least one measured gene.
    observation_unit : required
        Declared unit of the columns: ``'sample'`` or ``'cell'`` (recorded in parameters).
    expression_scale : required
        Declared scale: ``'linear_nonnegative'`` or ``'log_nonnegative'``; no transform is
        performed.
    ks_method : required
        Passed to ``ks_2samp`` as ``method``: ``'exact'``, ``'asymp'`` or ``'auto'``.
    max_memory_bytes : default 512 * 1024 ** 2
        Positive integer preflight budget in bytes; exceeding it raises ``MemoryError``.

    Returns
    -------
    ``dict`` with ``'statistics'`` (per observation: ``score``, ``branch``, ``D_two``,
    ``two_sided_p_value``, ``D_mes_epi_greater``, ``mes_epi_greater_p_value``,
    ``D_epi_mes_greater``, ``epi_mes_greater_p_value``, ``n_epi``, ``n_mes``, ``mean_epi``,
    ``mean_mes``, ``ties``, ``scipy_warnings``), ``'support'`` (``gene``, ``class``, ``present``,
    ``status``) and ``'parameters'``.

    Examples
    --------
    >>> from sctidy.pp.emt_scoring import score_emt_ks
    >>> emt = score_emt_ks(bulk_expression, emt_signature, observation_unit='sample', expression_scale='linear_nonnegative', ks_method='auto')
    """
    if observation_unit not in ("sample", "cell"):
        raise ValueError("observation_unit must be sample/cell")
    if expression_scale not in ("linear_nonnegative", "log_nonnegative"):
        raise ValueError("Declare linear_nonnegative/log_nonnegative; no transform is performed")
    if ks_method not in ("exact", "asymp", "auto"):
        raise ValueError("ks_method must be exact/asymp/auto")
    support, estimated = _preflight(expression, signature, "class", max_memory_bytes, False)
    groups = {c: support.loc[support.present & (support["class"] == c), "gene"].tolist()
              for c in ("Epi", "Mes")}
    if not all(groups.values()):
        raise ValueError("Both signature classes require at least one measured gene")
    rows = []
    for obs in expression.columns:
        e = expression.loc[groups["Epi"], obs].to_numpy(dtype=float)
        m = expression.loc[groups["Mes"], obs].to_numpy(dtype=float)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            two = ks_2samp(m, e, alternative="two-sided", method=ks_method)
            me = ks_2samp(m, e, alternative="greater", method=ks_method)
            em = ks_2samp(e, m, alternative="greater", method=ks_method)
        for warning in caught:
            warnings.warn(str(warning.message), warning.category, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        score, branch = _signed_branch(me.statistic, me.pvalue, em.statistic, em.pvalue)
        rows.append({"observation": obs, "score": score, "branch": branch,
                     "D_two": two.statistic, "two_sided_p_value": two.pvalue,
                     "D_mes_epi_greater": me.statistic, "mes_epi_greater_p_value": me.pvalue,
                     "D_epi_mes_greater": em.statistic, "epi_mes_greater_p_value": em.pvalue,
                     "n_epi": len(e), "n_mes": len(m), "mean_epi": e.mean(), "mean_mes": m.mean(),
                     "ties": np.unique(np.r_[e, m]).size < len(e) + len(m),
                     "scipy_warnings": [str(w.message) for w in caught]})
    support["status"] = np.where(support.present, "effective", "missing")
    return {"statistics": pd.DataFrame(rows), "support": support,
            "parameters": {"method_requested": ks_method, "algorithm_used": "not exposed by scipy",
                           "scipy_version": scipy.__version__, "observation_unit": observation_unit,
                           "expression_scale": expression_scale, "transform": "none",
                           "p_value_cutoff": 0.05,
                           "r_pointwise_equivalence": "not tested", "max_memory_bytes": int(max_memory_bytes),
                           "estimated_working_mib": estimated}}
