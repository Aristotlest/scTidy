"""Standalone table-based pySCENIC-compatible AUCell scoring and GRN inference.

Both run on scTidy native ports (sctidy.regulon._pyscenic_native, sctidy.regulon._grn_native);
no pySCENIC, arboreto, ctxcore or Dask import is needed.
"""
import math
import numbers
import warnings

import numpy as np
import pandas as pd

from sctidy.regulon._memory import expression_preflight as _expression_preflight
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import require_single_thread, single_threaded


def _strings(values, label, unique=False):
    items = list(values)
    if any(not isinstance(v, str) or not v.strip() for v in items):
        raise ValueError(f"{label} must contain nonblank string IDs")
    if unique and len(items) != len(set(items)):
        raise ValueError(f"{label} must be unique")
    return items


def _numeric(dtype, label):
    # Reject extension and sparse dtypes before any implicit densification.
    if isinstance(dtype, pd.api.extensions.ExtensionDtype):
        raise TypeError(f"{label}: pandas extension/sparse dtypes are unsupported; provide dense NumPy real numeric dtypes")
    if not isinstance(dtype, np.dtype) or dtype.kind not in "iuf":
        raise TypeError(f"{label} must use real numeric dtypes, not bool/object/complex")


@single_threaded
def run_pyscenic_aucell(expression, regulons, *, expression_scale,
                       auc_threshold=0.05, noweights=False, normalize=False,
                       random_seed=42, n_jobs=1, max_memory_bytes=None):
    """Return detached float64 cells x regulons native AUCell scores.

    Inputs are dense expression and exact four-column final membership tables.
    No transformation, filtering, ID mapping, file IO or threshold estimation
    is performed. auc_threshold is a recovery-rank fraction, not an activity
    threshold. The expression copy and native rank/sort workspaces can require
    several dense matrices. Optional max_memory_bytes checks a conservative known-
    array estimate in bytes before copies/imports, not a hard RSS bound; None
    preserves behavior without OOM protection. Backend extras are unbounded.
    ``n_jobs``: only 1 is supported in this release.

    Parameters
    ----------
    expression : required
        Dense cells x genes ``pandas.DataFrame`` with real NumPy numeric dtypes and unique nonblank
        string cell and gene IDs. Sparse, extension, boolean, object and complex dtypes are
        rejected.
    regulons : required
        Final-membership ``pandas.DataFrame`` with exactly the columns ``regulon``, ``tf``,
        ``target``, ``weight``; one TF per regulon, unique (regulon, target) pairs, finite
        nonnegative weights with a positive total per regulon.
    expression_scale : required
        Required declaration of the expression scale: ``'counts'`` or ``'normalized'``. It is not a
        transformation request; ``'counts'`` requires integer values.
    auc_threshold : default 0.05
        Recovery-rank fraction in ``(0, 1]`` used for the AUC rank cutoff (not an activity
        threshold); the cutoff must be valid for the number of genes.
    noweights : default False
        Strict bool passed to the native AUCell; ``True`` ignores the membership weights in scoring
        (weights are still validated).
    normalize : default False
        Strict bool; ``True`` applies the native per-regulon maximum normalisation. Non-finite
        results (e.g. an all-zero regulon) raise an error.
    random_seed : default 42
        Non-boolean integer in the uint32 range, forwarded to the backend for reproducible tie
        shuffling.
    n_jobs : default 1
        Only ``1`` is supported in this version.
    max_memory_bytes : default None
        Optional positive integer budget in bytes checked against a conservative estimate of known
        dense workspaces before copies; exceeding it raises ``MemoryError``. Not a hard RSS limit.
        ``None`` skips the check.

    Returns
    -------
    ``pandas.DataFrame`` of float64 AUC scores (cells x regulons, input cell order and first-seen
    regulon order). ``attrs`` holds ``parameters`` and per-regulon target ``coverage``.

    Examples
    --------
    >>> from sctidy.regulon.inference import run_pyscenic_aucell
    >>> auc_matrix = run_pyscenic_aucell(expression, regulons, expression_scale='counts', auc_threshold=0.05)
    """
    _expression_preflight(expression, 'auc', max_memory_bytes,
                         regulons=len(regulons) if isinstance(regulons, pd.DataFrame) else 0)
    if not isinstance(expression, pd.DataFrame):
        raise TypeError("expression must be a dense cells x genes pandas DataFrame")
    if expression.empty:
        raise ValueError("expression must have nonempty cell and gene axes")
    cells = _strings(expression.index, "cell IDs", unique=True)
    genes = _strings(expression.columns, "gene IDs", unique=True)
    if not isinstance(expression_scale, str) or expression_scale not in ("counts", "normalized"):
        raise ValueError("expression_scale must be 'counts' or 'normalized'")
    for dtype in expression.dtypes:
        _numeric(dtype, "expression")
    # Read the original representation first; conversion must not legalize it.
    original_values = expression.to_numpy(copy=False)
    for column_position in range(expression.shape[1]):
        values = original_values[:, column_position]
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("expression must be finite and nonnegative")
        if expression_scale == "counts" and values.dtype.kind == "f" and not (values == np.floor(values)).all():
            raise ValueError("counts must contain integer values")
    for value, label in ((noweights, "noweights"), (normalize, "normalize")):
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{label} must be bool")
    noweights, normalize = bool(noweights), bool(normalize)
    require_single_thread(n_jobs, "n_jobs")
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, numbers.Integral):
        raise TypeError("random_seed must be a non-boolean integer")
    if not 0 <= random_seed <= 2**32 - 1:
        raise ValueError("random_seed must be in the uint32 range [0, 2**32-1]")
    if isinstance(auc_threshold, (bool, np.bool_)) or not isinstance(auc_threshold, numbers.Real):
        raise TypeError("auc_threshold must be a finite real number in (0, 1]")
    auc_threshold = float(auc_threshold)
    if not math.isfinite(auc_threshold) or not 0 < auc_threshold <= 1:
        raise ValueError("auc_threshold must be finite and in (0, 1]")
    if not isinstance(regulons, pd.DataFrame):
        raise TypeError("regulons must be a final-membership pandas DataFrame")
    required = {"regulon", "tf", "target", "weight"}
    if not regulons.columns.is_unique or len(regulons.columns) != 4 or set(regulons.columns) != required:
        raise ValueError("final membership requires exactly four columns: regulon, tf, target, weight; raw CTX occurrences/extras are unsupported")
    if regulons.empty:
        raise ValueError("final membership must not be empty")
    # Rebuild without attrs; no arbitrary metadata is copied or propagated.
    weight_position = list(regulons.columns).index("weight")
    weight_dtype = regulons.dtypes.iloc[weight_position]
    _numeric(weight_dtype, "weight")
    membership_values = regulons.to_numpy(copy=False)
    regulons = pd.DataFrame({column: (membership_values[:, position].astype(weight_dtype)
                                     if column == "weight" else membership_values[:, position])
                             for position, column in enumerate(regulons.columns)})
    for column in ("regulon", "tf", "target"):
        _strings(regulons[column], column)
    if regulons.duplicated(["regulon", "target"]).any():
        raise ValueError("duplicate (regulon, target) final membership")
    _numeric(regulons["weight"].dtype, "weight")
    weights = regulons["weight"].to_numpy(copy=False)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("weight must be finite and nonnegative, even with noweights=True")
    groups, coverage = [], []
    gene_set = set(genes)
    for name, group in regulons.groupby("regulon", sort=False, observed=True):
        if group["tf"].nunique() != 1:
            raise ValueError(f"regulon {name!r} must have exactly one TF")
        membership = dict(zip(group["target"], map(float, group["weight"])))
        with np.errstate(over="ignore"):
            total = np.sum(list(membership.values()), dtype=np.float64)
        if not math.isfinite(total) or total <= 0:
            raise ValueError(f"regulon {name!r} requires finite positive total weight")
        matched = [g for g in membership if g in gene_set]
        fraction = len(matched) / len(membership)
        if fraction < 0.8:
            raise ValueError(f"regulon {name!r}: {len(matched)}/{len(membership)} targets matched; coverage must be >=80%")
        if not any(membership[g] > 0 for g in matched):
            raise ValueError(f"regulon {name!r} requires positive matched weight")
        groups.append((name, group["tf"].iloc[0], membership))
        coverage.append({"regulon": name, "matched_targets": len(matched),
                         "total_targets": len(membership), "fraction": fraction})
    from sctidy.regulon._ctxcore_native import Regulon, derive_rank_cutoff
    from sctidy.regulon._pyscenic_native import aucell
    # Upstream cutoff validation, not an independently implemented rank rule.
    # A returned cutoff of zero is legal: the native AUC can genuinely be zero.
    try:
        derive_rank_cutoff(auc_threshold, len(genes))
    except AssertionError as exc:
        raise ValueError(f"native AUCell rank cutoff is invalid for {len(genes)} genes and auc_threshold={auc_threshold}: {exc}") from exc
    for item in coverage:
        if item["fraction"] < 1:
            warnings.warn(f"regulon {item['regulon']!r}: {item['matched_targets']}/{item['total_targets']} targets matched expression", UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    signatures = [Regulon(name=name, transcription_factor=tf, gene2weight=membership)
                  for name, tf, membership in groups]
    # Construct from values to avoid pandas deepcopy of arbitrary input attrs.
    x = pd.DataFrame(expression.to_numpy(dtype=np.float64, copy=True),
                     index=pd.Index(cells, name=expression.index.name),
                     columns=pd.Index(genes, name=expression.columns.name))
    native = aucell(x, signatures, auc_threshold=auc_threshold, noweights=noweights,
                    normalize=normalize, seed=int(random_seed))
    order = [name for name, _, _ in groups]
    if not isinstance(native, pd.DataFrame):
        raise TypeError("native AUCell result must be a DataFrame")
    actual_cells = _strings(native.index, "backend cell IDs", unique=True)
    actual_regulons = _strings(native.columns, "backend regulon IDs", unique=True)
    if set(actual_cells) != set(cells) or set(actual_regulons) != set(order):
        raise ValueError("native AUCell output axes do not match expected cells/regulons")
    for dtype in native.dtypes:
        _numeric(dtype, "backend output")
    # Positional indexing of NumPy values avoids inheriting backend attrs.
    values = native.to_numpy(dtype=np.float64, copy=False)
    values = values[np.ix_(native.index.get_indexer(cells), native.columns.get_indexer(order))]
    if not np.isfinite(values).all():
        raise ValueError("native AUCell returned nonfinite scores (normalize=True may divide by zero); scores are not filled")
    result = pd.DataFrame(values, index=pd.Index(cells, name=expression.index.name),
                          columns=pd.Index(order, name=native.columns.name))
    result.attrs = {"parameters": {"expression_scale": expression_scale,
                                  "auc_threshold": auc_threshold,
                                  "auc_threshold_semantics": "recovery_rank_fraction_not_activity_threshold",
                                  "noweights": noweights, "normalize": normalize,
                                  "random_seed": int(random_seed), "n_jobs": 1},
                    "coverage": coverage}
    return result


@single_threaded
def run_pyscenic_grn(expression, *, tf_names, expression_scale,
                     method='grnboost2', random_seed=42, n_jobs=1, max_memory_bytes=None):
    """Infer predictive TF -> target associations from dense cells x genes data.

    Explicit, unique string TF IDs are matched exactly. Missing TFs warn;
    constant matched TFs warn and are excluded. No expression transformation
    or target filtering is performed. Importance has no regulatory sign and
    is not causal evidence. Empty networks remain empty.

    Runs the scTidy port of arboreto 0.1.6 GRNBoost2/GENIE3 (one scikit-learn
    regression per target, ``random_state=random_seed`` for every target) in
    the current process; no Dask scheduler, environment variable or network
    service is used. ``n_jobs``: only 1 is supported in this release;
    targets are trained sequentially in the calling process with BLAS/OpenMP
    pools limited to one thread. Optional max_memory_bytes checks known
    dense arrays in bytes before copies, not a hard RSS bound. None provides no
    OOM protection. Python/NumPy process-global RNG states are restored around
    training, including errors: NOT thread-concurrent safe. No files are saved.

    Parameters
    ----------
    expression : required
        Dense cells x genes ``pandas.DataFrame`` (at least 2 cells and 2 genes) with real numeric
        dtypes, finite nonnegative values and unique nonblank string IDs.
    tf_names : required
        Non-string iterable of unique nonblank string TF IDs, matched exactly to expression gene
        IDs; at least one must match.
    expression_scale : required
        Required declaration: ``'counts'`` (integer values required) or ``'normalized'``. No
        transformation is applied.
    method : default 'grnboost2'
        ``'grnboost2'`` (GradientBoostingRegressor with arboreto early stopping) or ``'genie3'``
        (RandomForestRegressor).
    random_seed : default 42
        Non-boolean uint32 integer used as ``random_state`` for every target regression.
    n_jobs : default 1
        Only ``1`` is supported in this version.
    max_memory_bytes : default None
        Optional positive integer budget in bytes checked against an estimate of known dense arrays
        before copies; exceeding it raises ``MemoryError``. Not a hard RSS limit. ``None`` skips
        the check.

    Returns
    -------
    ``pandas.DataFrame`` with columns ``TF``, ``target``, ``importance`` (unique edges, no
    self-edges), sorted by descending importance then TF and target. May be empty. ``attrs`` holds
    ``parameters``, ``tf_counts`` and backend ``versions``.

    Examples
    --------
    >>> from sctidy.regulon.inference import run_pyscenic_grn
    >>> adjacency = run_pyscenic_grn(expression, tf_names=tf_names, expression_scale='counts', method='grnboost2')
    """
    _expression_preflight(expression, 'grn', max_memory_bytes)
    if not isinstance(expression, pd.DataFrame):
        raise TypeError("expression must be a dense cells x genes pandas DataFrame")
    if expression.empty or expression.shape[0] < 2 or expression.shape[1] < 2:
        raise ValueError("expression requires at least 2 cells and 2 genes for non-self training")
    _strings(expression.index, "cell IDs", unique=True)
    genes = _strings(expression.columns, "gene IDs", unique=True)
    if not isinstance(expression_scale, str) or expression_scale not in ("counts", "normalized"):
        raise ValueError("expression_scale must be 'counts' or 'normalized'")
    for dtype in expression.dtypes:
        _numeric(dtype, "expression")
    raw = expression.to_numpy(copy=False)
    for position in range(expression.shape[1]):
        values = raw[:, position]
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("expression must be finite and nonnegative")
        if expression_scale == "counts" and values.dtype.kind == "f" and not (values == np.floor(values)).all():
            raise ValueError("counts must contain integer values")
    if isinstance(tf_names, (str, bytes)):
        raise TypeError("tf_names must be an explicit non-string iterable of unique string IDs")
    try:
        tfs = _strings(tf_names, "TF IDs", unique=True)
    except TypeError as exc:
        raise TypeError("tf_names must be an explicit iterable of string IDs") from exc
    if not tfs:
        raise ValueError("tf_names must not be empty")
    if not isinstance(method, str) or method not in ("grnboost2", "genie3"):
        raise ValueError("method must be 'grnboost2' or 'genie3'")
    n_jobs = require_single_thread(n_jobs, "n_jobs")
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, numbers.Integral):
        raise TypeError("random_seed must be a non-boolean integer")
    if not 0 <= random_seed <= 2**32 - 1:
        raise ValueError("random_seed must be in the uint32 range [0, 2**32-1]")
    positions = {gene: i for i, gene in enumerate(genes)}
    matched = [tf for tf in tfs if tf in positions]
    if not matched:
        raise ValueError("no TF IDs match expression genes exactly")
    active = [tf for tf in matched if not np.all(raw[:, positions[tf]] == raw[0, positions[tf]])]
    if not active:
        raise ValueError("all matched TFs are constant; no usable TF predictors")
    missing, constant = len(tfs) - len(matched), len(matched) - len(active)
    if missing:
        warnings.warn(f"{missing}/{len(tfs)} TF IDs missing from expression", UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if constant:
        warnings.warn(f"{constant}/{len(matched)} matched TFs are constant and explicitly excluded as predictors", UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    import random
    from importlib.metadata import version

    from sctidy.regulon._grn_native import infer_network
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        try:
            tf, target, importance = infer_network(np.array(raw, copy=True), genes, active, method=method,
                                                   seed=int(random_seed), n_jobs=int(n_jobs))
        except Exception as exc:
            raise RuntimeError("native GRN training failed; no empty fallback was generated") from exc
    finally:
        try:
            random.setstate(py_state)
        finally:
            np.random.set_state(np_state)
    native = pd.DataFrame({"TF": pd.Series(tf, dtype=object), "target": pd.Series(target, dtype=object),
                           "importance": np.asarray(importance, dtype=np.float64)})
    if not isinstance(native, pd.DataFrame):
        raise TypeError("native GRN result must be a DataFrame")
    if list(native.columns) != ["TF", "target", "importance"]:
        raise ValueError("native GRN output requires exactly TF, target, importance columns")
    # Use raw arrays to detach attrs, index and all backend-owned buffers.
    output_values = native.to_numpy(copy=False)
    tf = _strings(output_values[:, 0], "backend TF IDs")
    target = _strings(output_values[:, 1], "backend target IDs")
    _numeric(native.dtypes.iloc[2], "backend importance")
    importance = np.array(output_values[:, 2], dtype=np.float64, copy=True)
    if not np.isfinite(importance).all() or (importance < 0).any():
        raise ValueError("native importance must be finite and nonnegative")
    if not set(tf) <= set(active) or not set(target) <= set(genes):
        raise ValueError("native edges contain unexpected TF or target IDs")
    if any(a == b for a, b in zip(tf, target)):
        raise ValueError("native GRN returned unexpected self edges")
    result = pd.DataFrame({"TF": pd.Series(tf, dtype=object),
                           "target": pd.Series(target, dtype=object),
                           "importance": importance})
    if result.duplicated(["TF", "target"]).any():
        raise ValueError("native GRN returned duplicate edges")
    result = result.sort_values(["importance", "TF", "target"],
                                ascending=[False, True, True], kind="stable").reset_index(drop=True)
    result.attrs = {"parameters": {"method": method, "expression_scale": expression_scale,
                                   "random_seed": int(random_seed), "n_jobs": int(n_jobs)},
                    "tf_counts": {"requested": len(tfs), "missing": missing,
                                  "constant_excluded": constant, "used": len(active)},
                    "versions": {"backend": "sctidy.regulon._grn_native (arboreto 0.1.6 port)",
                                 "scikit-learn": version("scikit-learn")}}
    if result.empty:
        result.attrs["empty_reason"] = "regressions returned no nonzero-importance edges"
    return result
