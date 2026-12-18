"""Thin, ordered-timepoint fuzzy c-means adapter (no differential inference)."""
from numbers import Integral, Real
import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core.plot_data import _plot_data_decorator as plot_data


@plot_data
@sctidy_io
@single_threaded
def run_mfuzz(expression, *, n_clusters, m=None, min_membership=0.6, min_std=0.0,
              random_seed=123, error=1e-5, max_iter=1000, max_memory_bytes=512 * 1024 ** 2):
    """Cluster genes × ordered timepoints using scikit-fuzzy cmeans.

    Biological replicates must be explicitly aggregated upstream. Zero and
    negative observations are valid; nonfinite observations are rejected.
    max_memory_bytes is a conservative array estimate in bytes, not an RSS limit.
    The backend's process-global NumPy RNG is restored even on failure; calls
    must not race other threads using that RNG. No files or plots are created.

    Parameters
    ----------
    expression : required
        pandas DataFrame, genes (rows) x ordered timepoints (columns, at least two); real numeric
        finite values, unique nonblank IDs.
    n_clusters : required
        Number of clusters; integer >= 2 and smaller than the number of retained nonconstant genes.
    m : default None
        Fuzzifier, finite and > 1. ``None`` estimates it with the Schwammle-Jensen formula from the
        retained gene count and the number of timepoints.
    min_membership : default 0.6
        Threshold in [0, 1]; a gene is core when its maximum membership is strictly greater.
    min_std : default 0.0
        Genes whose sample SD (ddof=1) is <= this are removed before standardisation, as in the R
        ``min_std``/Mfuzz ``filter.std`` step; ``0`` removes constant genes only.
    random_seed : default 123
        Integer in [0, 2**32 - 1] passed to the backend.
    error : default 1e-05
        Positive stopping tolerance passed to ``cmeans``.
    max_iter : default 1000
        Maximum iterations; integer >= 1.
    max_memory_bytes : default 512 * 1024 ** 2
        Positive integer budget in bytes for a conservative array-size estimate checked before
        dense conversion (not an RSS limit); exceeding it raises ``MemoryError``.

    Returns
    -------
    dict with ``expression`` (retained genes, original scale), ``standardized``, ``membership``
    (genes x clusters, 1-based labels), ``clusters`` (``cluster``, ``membership``, ``is_core`` per
    gene), ``cluster_summary`` (``cluster``, ``n_genes``, ``n_core_genes``), ``centers``,
    ``core_genes``, ``excluded_features`` (removed genes), ``parameters`` (``cluster_count``,
    ``min_std``, ``min_membership``, ``fuzzifier``, ``random_seed``), ``diagnostics`` (m and its
    source, standard FPC, seed, iterations, convergence status, objective history, backend, budget
    and axis details). For a user call it is a ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see
    ``sctidy.core.plot_data``) drawn with ``.plot_mfuzz_clusters()``.

    Examples
    --------
    >>> from sctidy.stats.timecourse_analysis import run_mfuzz
    >>> mfuzz_result = run_mfuzz(timecourse_df, n_clusters=6, min_membership=0.6)
    """
    def real(value, name, lower, upper=None, strict=False):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not np.isfinite(value) or (value <= lower if strict else value < lower)
                or (upper is not None and value > upper)):
            raise ValueError(f"{name} must be finite and in the allowed range")
        return float(value)

    def integer(value, name, minimum, maximum=None):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                or value < minimum or (maximum is not None and value > maximum)):
            raise ValueError(f"{name} must be an integer in the allowed range")
        return int(value)

    if not isinstance(expression, pd.DataFrame):
        raise TypeError("expression must be a pandas DataFrame (genes × ordered timepoints)")
    n, d = expression.shape
    if n == 0 or d < 2:
        raise ValueError("Require nonempty genes and at least two timepoints")
    for axis, name in ((expression.index, "feature"), (expression.columns, "timepoint")):
        if (isinstance(axis, pd.MultiIndex) or not axis.is_unique or axis.hasnans
                or any(isinstance(x, str) and not x.strip() for x in axis)):
            raise ValueError(f"{name} IDs must be nonempty, nonmissing and unique (single level)")
    c = integer(n_clusters, "n_clusters", 2)
    if c >= n:
        raise ValueError("n_clusters must be less than the retained gene count")
    random_seed = integer(random_seed, "random_seed", 0, 2**32 - 1)
    max_iter = integer(max_iter, "max_iter", 1)
    error = real(error, "error", 0, strict=True)
    threshold = real(min_membership, "min_membership", 0, 1)
    min_std = real(min_std, "min_std", 0)
    budget = integer(max_memory_bytes, "max_memory_bytes", 1)
    m_source = "Schwammle-Jensen" if m is None else "user"
    if m is not None:
        m = real(m, "m", 1, strict=True)
    # Check before dense conversion/copies, allowing for outputs, work arrays,
    # distance/power normalization temporaries and objective history copies.
    estimate = 8 * (12 * n * d + 24 * n * c + 6 * c * d + 4 * max_iter + 12 * n)
    if estimate > budget:
        raise MemoryError(f"Estimated arrays {estimate} bytes exceed max_memory_bytes={budget}; not a hard RSS limit")
    for dtype in expression.dtypes:
        if not is_numeric_dtype(dtype) or is_bool_dtype(dtype) or is_complex_dtype(dtype):
            raise TypeError("expression requires real numeric, non-bool, non-complex columns")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
            x = expression.to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
            if not np.isfinite(x).all():
                raise ValueError("expression must contain only finite values; NA is not zero")
            row_sd = x.std(axis=1, ddof=1)
            if not np.isfinite(row_sd).all():
                raise ValueError("Row SD is not finite at float64 precision")
            # Exact equality: a constant row's float SD can be a tiny nonzero rounding residue.
            constant = np.all(x == x[:, :1], axis=1)
            # R run_mfuzz_clustering: keep <- gene_sd > min_std.
            keep = ~constant & (row_sd > min_std)
            retained = int(keep.sum())
            if c >= retained:
                raise ValueError("n_clusters must be less than the retained nonconstant gene count")
            values = x[keep]
            sd = row_sd[keep]
            if np.any(sd <= 0):
                raise ValueError("Retained row SD is not positive at float64 precision")
            z = (values - values.mean(axis=1, keepdims=True)) / sd[:, None]
            if not np.isfinite(z).all():
                raise ValueError("Standardization produced nonfinite values")
            if m is None:
                # Exact Schwämmle–Jensen expression in the supplied R reference.
                m = (1 + (1418 / retained + 22.05) * float(d)**(-2)
                     + (12.33 / retained + 0.243)
                     * float(d)**(-0.0406 * np.log(retained) - 0.1134))
            if not np.isfinite(m) or m <= 1:
                raise ValueError("Estimated m must be finite and greater than one")
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("Numerical overflow/underflow in standardization or m estimation; rescale input explicitly") from exc

    # Internal BSD-3-Clause closure from the verified scikit-fuzzy 0.5.0 sdist.
    # Preserve upstream identity in diagnostics for output compatibility.
    from sctidy._vendor import fcm as skfuzzy
    from sctidy._vendor.fcm import cmeans

    state = np.random.get_state()
    try:
        # This backend calls np.random.seed and np.random.rand (not Python RNG).
        # Raising on underflow prevents silent membership-power degeneracy.
        with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
            centers, u, _, distances, objective, iterations, backend_fpc = cmeans(
                z.T, c, m, error, max_iter, seed=random_seed)
    except (FloatingPointError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("cmeans numerical failure (including membership-power underflow); no valid fit returned") from exc
    finally:
        np.random.set_state(state)
    if (centers.shape != (c, d) or u.shape != (c, retained)
            or not all(np.isfinite(a).all() for a in (centers, u, distances, objective))
            or len(objective) != iterations or not np.isfinite(backend_fpc)
            or np.any(u < 0) or np.any(u > 1)
            or not np.allclose(u.sum(axis=0), 1, rtol=1e-10, atol=1e-12)):
        raise ValueError("cmeans returned an invalid/nonfinite fuzzy partition")
    fpc = float(np.sum(u**2) / retained)
    if not 1 / c - 1e-12 <= fpc <= 1 + 1e-12 or not np.isclose(fpc, backend_fpc):
        raise ValueError("Invalid standard fuzzy partition coefficient")
    # cmeans does not return the final stopping delta. Reaching the cap is
    # conservatively flagged even if its last iteration met the tolerance.
    converged = iterations < max_iter
    if not converged:
        warnings.warn("cmeans reached max_iter; convergence is not certified", RuntimeWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    ids = expression.index[keep].copy()
    labels = pd.Index(range(1, c + 1), name="cluster")
    winners = u.argmax(axis=0)
    confidence = u[winners, np.arange(retained)]
    clusters = pd.DataFrame({"cluster": winners + 1, "membership": confidence,
                             "is_core": confidence > threshold}, index=ids)
    assigned = np.bincount(winners, minlength=c)
    core_assigned = np.bincount(winners[confidence > threshold], minlength=c)
    cluster_summary = pd.DataFrame({"cluster": range(1, c + 1), "n_genes": assigned,
                                    "n_core_genes": core_assigned})
    removed = np.flatnonzero(~keep)
    excluded_reason = np.where(constant[removed], "constant", "sd <= min_std")
    return {
        "expression": pd.DataFrame(values, index=ids, columns=expression.columns.copy()),
        "standardized": pd.DataFrame(z, index=ids.copy(), columns=expression.columns.copy()),
        "membership": pd.DataFrame(u.T.copy(), index=ids.copy(), columns=labels),
        "clusters": clusters,
        "cluster_summary": cluster_summary,
        "centers": pd.DataFrame(centers, index=labels.copy(), columns=expression.columns.copy()),
        "core_genes": clusters.loc[clusters["is_core"], ["cluster", "membership"]].copy(),
        "excluded_features": pd.DataFrame({"reason": excluded_reason},
                                          index=expression.index[removed].copy()),
        "parameters": {"cluster_count": c, "min_std": min_std, "min_membership": threshold,
                       "fuzzifier": float(m), "random_seed": random_seed},
        "diagnostics": {
            "m": float(m), "m_method": m_source,
            "fpc": fpc, "seed": random_seed, "iterations": int(iterations),
            "converged": converged, "convergence_status": "tolerance_met" if converged else "iteration_limit_unverified",
            "objective": objective.copy(), "backend": "skfuzzy.cluster.cmeans",
            "backend_version": skfuzzy.__version__, "error": error, "maxiter": max_iter,
            "min_membership": threshold, "min_std": min_std, "estimated_array_bytes": estimate,
            "max_memory_bytes": budget, "input_genes": n, "retained_genes": retained,
            "timepoints": tuple(expression.columns), "standardization_ddof": 1,
            "tie_rule": "first cluster in 1-based backend order", "time_weighting": "none",
        },
    }

def calculate_fpc(membership):
    """Bezdek fuzzy partition coefficient of a membership matrix.

    FPC = sum(u^2) / N for an N x c membership matrix whose rows sum to 1:
    1 is a crisp partition and 1/c the all-equal lower bound, so values are
    not comparable across cluster counts. No clustering or file I/O.

    Parameters
    ----------
    membership : required
        pandas DataFrame or array-like real numeric (non-boolean) matrix, >= 1 row x >= 2 columns;
        finite and non-negative with rows summing to 1 within 1e-6.

    Returns
    -------
    float.

    Examples
    --------
    >>> from sctidy.stats.timecourse_analysis import calculate_fpc
    >>> fpc = calculate_fpc(mfuzz_result['membership'])
    """
    message = "membership must be a numeric matrix with >= 1 row and >= 2 columns"
    if isinstance(membership, pd.DataFrame):
        if any(is_bool_dtype(dtype) or not is_numeric_dtype(dtype) for dtype in membership.dtypes):
            raise ValueError(message)
        values = membership.to_numpy(dtype=float, na_value=np.nan)
    else:
        values = np.asarray(membership)
        if (values.dtype == bool or not np.issubdtype(values.dtype, np.number)
                or is_complex_dtype(values.dtype)):
            raise ValueError(message)
        values = values.astype(float, copy=False)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 2:
        raise ValueError(message)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("membership must be non-negative with rows summing to 1")
    if np.any(np.abs(values.sum(axis=1) - 1.) > 1e-6):
        raise ValueError("membership must be non-negative with rows summing to 1")
    return float(np.sum(values ** 2) / values.shape[0])
