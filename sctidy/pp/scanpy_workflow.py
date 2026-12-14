"""Explicit native-AnnData Scanpy normalization, scaling and HVG adapters.

Uses P1 private validation/ordinary-metadata copy helpers and P2 _counts.
Counts use the conservative total-stored-counts <= int64 max bound.
No filtering, downstream recomputation, automatic counts discovery or audit trail.
"""
import contextlib
import numbers
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core import _workflow
from sctidy.core.single_cell import _writable, _source
from sctidy._utils.tidy_table import _copy_metadata
from sctidy.core.single_cell import _csr_index_dtype, _csr_selected  # moved to core for the R bridge
from sctidy.core._adata_utils import _counts, _count_source
from sctidy._utils.checks import _column, _strings
from sctidy.core._api_utils import accepts_sctidy_object
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy._utils.typing import Data
from sctidy._utils.checks import (
    _positive_int,
    _positive_real,
    _require_backend,
    _bool_flag as _bool,
)
from sctidy.core._adata_utils import (
    _same_axis,
    _log_matrix,
    _target,
    _warn_downstream,
)

# Reserved Scanpy HVG family: even columns absent from the current flavor
# conflict, and are removed on explicit overwrite. Other metadata is retained.
HVG_COLUMNS = frozenset({
    'highly_variable', 'means', 'dispersions', 'dispersions_norm',
    'variances', 'variances_norm', 'highly_variable_rank',
    'highly_variable_nbatches', 'highly_variable_intersection',
})


def _start(adata, overwrite, copy):
    _bool(overwrite, 'overwrite')
    _bool(copy, 'copy')
    _writable(adata, copy)
    # Validate latest-config namespaces before any computation; never overwrite
    # malformed user metadata. Unknown dict keys are preserved, not a history.
    root = adata.uns.get('sctidy', {})
    if not isinstance(root, dict):
        raise ValueError("uns['sctidy'] must be a dict")
    workflow = root.get('scanpy_workflow', {})
    if not isinstance(workflow, dict):
        raise ValueError("uns['sctidy']['scanpy_workflow'] must be a dict")


def _audit(adata, operation, config):
    uns = dict(adata.uns)
    root = dict(uns.get('sctidy', {}))
    workflow = dict(root.get('scanpy_workflow', {}))
    old = workflow.get(operation, {})
    if not isinstance(old, dict):
        raise ValueError(f'unknown non-dict latest-config metadata for {operation}')
    workflow[operation] = {**old, **config}
    root['scanpy_workflow'] = workflow
    uns['sctidy'] = root
    return uns


def _copy_uns_for_target(target, uns):
    # Preserve AnnData.copy's ordinary nested-uns isolation, including unknown
    # namespaces, while installing just the prepared changes.
    from copy import deepcopy
    result = dict(target.uns)
    for key in ('sctidy', 'hvg', 'log1p'):
        if key in uns:
            result[key] = deepcopy(uns[key])
    return result


@single_threaded
@accepts_sctidy_object
def normalize_log1p(data: Data, *, source=None, target_sum=10000.0, layer='lognorm',
                    set_x=False, route=None, overwrite=False, inplace=False) -> Data:
    """Library-size normalization then natural log1p, output float CSR layer.

    ``route='seurat'`` (the Seurat route) reproduces Seurat 6.0.1
    ``NormalizeData(normalization.method='LogNormalize')`` bit for bit: per cell
    ``log1p(x * (scale_factor / library_size))`` with the C library ``log1p``
    and ``scale_factor`` truncated to an integer as in Seurat's C++ ``LogNorm``
    (so ``target_sum`` must be a whole number). The two routes differ only in
    floating-point rounding (about 1 ulp), but those differences break or create
    ties, which matters for rank-based tests such as Wilcoxon marker p-values.

    Counts never replaced. X replacement requires explicit set_x and a separate
    counts source. Zero libraries stay zero (warning + latest-config count).

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object``.
    source : default None
        Counts source (``'X'``, ``'raw'`` or ``'layer:<key>'``) with nonnegative integers; its
        feature axis must exactly match the main ``var``. ``None`` picks the source registered as
        raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only
        counts source (the object default from ``set_default_source`` chooses among several); it
        raises when there is none.
    target_sum : default 10000.0
        Finite positive total per cell after scaling. Must be a whole number for
        ``route='seurat'``.
    layer : default 'lognorm'
        Nonblank name of the output layer; cannot be the source layer.
    set_x : default False
        Bool. ``True`` also replaces ``X`` with the normalised values and sets ``uns['log1p']``;
        not allowed with ``source='X'``.
    route : default None
        ``'seurat'`` (Seurat route: reproduces Seurat 6.0.1
        ``NormalizeData(normalization.method='LogNormalize')``) or ``'scanpy'`` (scanpy route:
        ``scanpy.pp.normalize_total`` + ``scanpy.pp.log1p``). The two differ only in floating-point
        rounding. ``None`` follows the object's workflow (``set_workflow``): ``'scanpy'`` under
        ``'scanpy_default'``, else ``'seurat'``.
    overwrite : default False
        Bool. Required if the target layer already exists.
    inplace : default False
        Bool. ``True`` writes into the input.

    Returns
    -------
    Same type as ``data`` with the normalised layer (and ``X`` when ``set_x=True``).

    Examples
    --------
    >>> from sctidy.pp.scanpy_workflow import normalize_log1p
    >>> adata = normalize_log1p(adata, source='layer:counts', target_sum=10000.0, layer='lognorm')
    """
    flavor = _workflow.route(data, route)
    if flavor not in ('scanpy', 'seurat'):
        raise ValueError("route must be 'scanpy' or 'seurat'")
    _bool(inplace, 'inplace')
    copy = not inplace
    _start(data, overwrite, copy)
    _bool(set_x, 'set_x')
    target_sum = _positive_real(target_sum, 'target_sum')
    if not isinstance(layer, str) or not layer.strip():
        raise ValueError('layer must be a nonempty nonblank string, not None')
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(data, source, COUNTS)
    _same_axis(data, source)
    if source == 'layer:' + layer:
        raise ValueError('target layer cannot overwrite source counts layer, even with overwrite=True')
    if source == 'X' and set_x:
        raise ValueError('source X with set_x=True would lose counts; first save counts in a layer')
    if layer in data.layers and not overwrite:
        raise ValueError('existing target layer requires overwrite=True')
    sc = _require_backend('scanpy')
    fused = None
    if flavor == 'seurat':
        _check_seurat_scale(target_sum)
        # Validates the count values in the same pass; None hands every other case to _counts.
        fused = _seurat_log_normalize_source(_count_source(data, source)[0], target_sum)
    if fused is not None:
        output, zero, finite = fused
    else:
        # copy=False: counts may share arrays with the source layer; this path only reads it.
        counts, _ = _counts(data, source, copy=False)
        matrix = counts.astype(np.float64)
        matrix.sum_duplicates()
        zero = int(np.count_nonzero(np.asarray(matrix.sum(axis=1)).ravel() == 0))
        if flavor == 'seurat':
            output = _seurat_log_normalize(matrix, target_sum)
        else:
            temp = ad.AnnData(matrix)
            sc.pp.normalize_total(temp, target_sum=target_sum)
            sc.pp.log1p(temp, base=None)
            output = sparse.csr_matrix(temp.X)
        finite = bool(np.isfinite(output.data).all())
    if zero:
        warnings.warn(f'{zero} zero-library cells kept at zero, not NA or removed', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if not finite:
        raise ValueError('normalization produced nonfinite values')
    uns = _audit(data, 'normalize_log1p', dict(source=source, target_sum=target_sum,
                 layer=layer, set_X=bool(set_x), route=flavor, zero_library_cells=zero))
    # Register the output so consumers that require kind='log1p_normalized' (CellChat,
    # CellPhoneDB, NicheNet) accept source='layer:<layer>' (and 'X' when set_x=True).
    root = uns['sctidy']
    sources = dict(root.get('sources', {}))
    entry = {'kind': 'log1p_normalized', 'operation': 'normalize_log1p', 'source': source,
             'route': flavor, 'target_sum': target_sum}
    sources['layer:' + layer] = {**entry, 'location': 'layer', 'key': layer, 'id': 'layer:' + layer}
    if set_x:
        sources['X'] = {**entry, 'location': 'X', 'id': 'X'}
    root['sources'] = sources
    root.setdefault('schema_version', '1.0')
    working = output.copy() if set_x else None
    if set_x:
        uns['log1p'] = {'base': None}
        _warn_downstream(data)
    target = _target(data, copy)
    final_uns = uns if not copy else _copy_uns_for_target(target, uns)
    target.layers[layer] = output
    if set_x:
        target.X = working
    target.uns = final_uns
    return target


def _seurat_log_normalize(matrix, target_sum):
    """Seurat 6.0.1 C++ ``LogNormColumn``: ``log1p(x * (int(scale_factor) / col_sum))`` per cell.

    ``math.log1p`` is the C library function R's C++ code calls; numpy's vectorized
    ``log1p`` can differ by 1 ulp. Library sums of integer counts are exact.
    """
    import math
    _check_seurat_scale(target_sum)
    csr = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
    csr.eliminate_zeros()
    csr.sort_indices()
    scale = float(int(target_sum))
    kernel = _lognorm_kernel()
    if kernel is not None:
        out = np.empty_like(csr.data)
        kernel(csr.indptr.astype(np.int64, copy=False), csr.data, scale, out)
        csr.data = out
        return csr
    # Fallback (no numba, or numba vectorizing with Intel SVML, whose log1p may differ by 1 ulp).
    totals = np.zeros(csr.shape[0])
    nnz = np.diff(csr.indptr)
    rows = np.repeat(np.arange(csr.shape[0]), nnz)
    # Sequential per-cell sums in storage order, as the C++ loop accumulates them.
    np.add.at(totals, rows, csr.data)
    with np.errstate(divide='ignore'):
        mult = scale / totals
    scaled = csr.data * mult[rows]
    csr.data = np.frompyfunc(math.log1p, 1, 1)(scaled).astype(np.float64) if scaled.size else scaled
    return csr


_LOGNORM_KERNEL = []


def _lognorm_kernel():
    """Compiled per-cell loop of ``_seurat_log_normalize`` (same operations, scalar C ``log1p``), or None."""
    if not _LOGNORM_KERNEL:
        kernel = None
        try:
            import numba
            if not numba.config.USING_SVML:
                import math

                @numba.njit(cache=False, error_model='numpy')
                def kernel(indptr, data, scale, out):
                    for i in range(indptr.size - 1):
                        total = 0.0
                        for k in range(indptr[i], indptr[i + 1]):   # sequential sum in storage order
                            total += data[k]
                        mult = scale / total
                        for k in range(indptr[i], indptr[i + 1]):
                            out[k] = math.log1p(data[k] * mult)
        except ImportError:
            kernel = None
        _LOGNORM_KERNEL.append(kernel)
    return _LOGNORM_KERNEL[0]


def _check_seurat_scale(target_sum):
    if float(target_sum) != int(target_sum):
        raise ValueError("route='seurat' needs a whole-number target_sum (Seurat truncates scale.factor to int)")


_LOGNORM_FUSED = []
_LOGNORM_MEMO = 1024          # per-cell log1p cache for integer counts below this value
_FUSED_DTYPES = (np.dtype(np.float32), np.dtype(np.float64), np.dtype(np.int32), np.dtype(np.int64))


def _lognorm_fused_kernel():
    """One pass over canonical CSR counts: the count checks of ``_counts`` and the Seurat
    LogNormalize of ``_seurat_log_normalize`` (same per-cell sums, same C ``log1p`` arguments).

    Within a cell ``mult`` is fixed, so ``log1p(c * mult)`` depends only on the integer count
    ``c``; it is evaluated once per distinct small count and reused, which gives the same bits.
    Returns ``(status, zero_cells, nonfinite, max_count)``; status 0 = done, 1 = a value is not
    a finite nonnegative whole number below 2**63, 2 = an explicit stored zero (both stop early).
    None without a usable numba."""
    if not _LOGNORM_FUSED:
        kernel = None
        try:
            import numba
            if not numba.config.USING_SVML:
                import math

                @numba.njit(cache=False, error_model='numpy')
                def kernel(indptr, data, scale, out):
                    table = np.empty(_LOGNORM_MEMO, dtype=np.float64)
                    stamp = np.full(_LOGNORM_MEMO, -1, dtype=np.int64)
                    zero_cells = 0
                    nonfinite = 0
                    top = 0.0
                    for i in range(indptr.size - 1):
                        total = 0.0
                        for k in range(indptr[i], indptr[i + 1]):
                            v = float(data[k])
                            # NaN fails v >= 0; +inf fails the 2**63 bound (as _counts).
                            if not (v >= 0.0) or v >= 9.223372036854775808e18 or v != math.floor(v):
                                return 1, zero_cells, nonfinite, top
                            if v == 0.0:
                                return 2, zero_cells, nonfinite, top
                            if v > top:
                                top = v
                            total += v
                        if total == 0.0:
                            zero_cells += 1
                        mult = scale / total
                        for k in range(indptr[i], indptr[i + 1]):
                            v = float(data[k])
                            if v < _LOGNORM_MEMO:
                                c = int(v)
                                if stamp[c] != i:
                                    y = math.log1p(v * mult)
                                    if not math.isfinite(y):
                                        nonfinite += 1
                                    table[c] = y
                                    stamp[c] = i
                                out[k] = table[c]
                            else:
                                y = math.log1p(v * mult)
                                if not math.isfinite(y):
                                    nonfinite += 1
                                out[k] = y
                    return 0, zero_cells, nonfinite, top
        except ImportError:
            kernel = None
        _LOGNORM_FUSED.append(kernel)
    return _LOGNORM_FUSED[0]


def _seurat_log_normalize_source(matrix, target_sum):
    """Seurat LogNormalize straight from the declared count matrix (canonical CSR, float32/64 or
    int32/64, no explicit zeros), validating the values in the same pass.

    Returns ``(csr, zero_library_cells, all_finite)``, bitwise equal to ``_seurat_log_normalize``
    on the ``_counts`` result, or None so that ``_counts`` and the general path decide (invalid
    or overflow-bound values raise there with their usual message). ``matrix`` is only read.
    """
    kernel = _lognorm_fused_kernel()
    if (kernel is None or not sparse.issparse(matrix) or matrix.format != 'csr'
            or matrix.dtype not in _FUSED_DTYPES):
        return None
    view = sparse.csr_matrix(matrix, copy=False)      # canonical-format cache stays off the caller's object
    if not view.has_canonical_format:
        return None
    out = np.empty(view.data.size, dtype=np.float64)
    status, zero, nonfinite, top = kernel(view.indptr.astype(np.int64, copy=False), view.data,
                                          float(int(target_sum)), out)
    if status or (out.size and out.size * int(top) > int(np.iinfo(np.int64).max)):
        return None
    # Fresh index arrays with the source's dtypes (the tuple constructor may downcast them).
    view.indices, view.indptr, view.data = view.indices.copy(), view.indptr.copy(), out
    return view, int(zero), not nonfinite


# dloess messages that R stats::loess (simpleLoess) reports with warning(); scikit-misc raises
# them as ValueError after the fit is complete (fitted values equal R's).
_LOESS_R_WARNINGS = ('pseudoinverse used at', 'neighborhood radius', 'reciprocal condition number',
                     'There are other near singularities as well')


@contextlib.contextmanager
def _loess_warns_like_r(batches=()):
    """Inside the block, scikit-misc loess fits warn instead of raising on R's warning messages."""
    import skmisc.loess as module
    original = module.loess
    levels = iter(batches)

    class loess(original):
        def __init__(self, x, y, *args, **kwargs):
            batch = next(levels, None)
            # Scanpy passes only genes with positive variance. Native LOESS
            # can segfault on empty input before it can raise a Python error.
            if len(x) == 0:
                where = '' if batch is None else f' in batch {batch!r}'
                raise ValueError(f'No genes with positive variance{where} for Seurat HVG selection')
            super().__init__(x, y, *args, **kwargs)

        def fit(self):
            try:
                return super().fit()
            except ValueError as exc:
                text = exc.args[0] if exc.args else ''
                text = text.decode() if isinstance(text, bytes) else str(text)
                if not text.startswith(_LOESS_R_WARNINGS):
                    raise
                warnings.warn(f'vst loess: {text} (R stats::loess warns and keeps the fit; so does scTidy)',
                              UserWarning, stacklevel=2)

    module.loess = loess
    try:
        yield
    finally:
        module.loess = original


def _seurat_consensus_hvg(sc, temp, batch_key, n_top, n_bins, span):
    """Seurat ``.GetConsensusFeatures`` over per-batch vst rankings; returns (selected, nbatches, rank)."""
    names = np.asarray(temp.var_names, dtype=object)
    n = names.size
    positions = []  # per batch: 1-based position in that batch's top list, 0 when absent
    batches = temp.obs[batch_key]
    levels = batches.cat.categories if isinstance(batches.dtype, pd.CategoricalDtype) else pd.unique(batches)
    for level in levels:
        part = temp[(batches == level).to_numpy()].copy()
        part.obs = pd.DataFrame(index=part.obs_names)
        with _loess_warns_like_r([level]):
            sc.pp.highly_variable_genes(part, flavor='seurat_v3', n_top_genes=n_top, n_bins=n_bins,
                                        span=span, subset=False, inplace=True)
        v = part.var['variances_norm'].to_numpy(dtype=np.float64)
        # R order(decreasing=TRUE) keeps NA last; -NaN also sorts last here.
        top = np.argsort(-v, kind='stable')[:n_top]
        pos = np.zeros(n, dtype=np.int64)
        pos[top] = np.arange(1, top.size + 1)
        positions.append(pos)
    positions = np.vstack(positions)
    chosen = _seurat_consensus_order(names, positions, n_top)
    selected = np.zeros(n, dtype=bool)
    selected[chosen] = True
    rank = np.full(n, np.nan)
    rank[chosen] = np.arange(chosen.size, dtype=np.float64)
    return selected, (positions > 0).sum(axis=0).astype(np.int64), rank


def _seurat_consensus_order(names, positions, n_top):
    """Seurat ``.GetConsensusFeatures`` ordering; returns the chosen feature indices in order.

    ``positions`` is batches x features with the 1-based position of each feature in
    that batch's top list (0 when absent). Order: number of batches (descending),
    median position over the batches that list it (ascending), feature name in
    byte order (R's C-locale ``table``/``sort`` keeps names alphabetical within ties).
    Within-batch positions of features with exactly tied standardized variance
    follow input order here; R orders them by last-bit rounding noise.
    """
    nbatches = (positions > 0).sum(axis=0)
    candidates = np.flatnonzero(nbatches > 0)
    medians = [np.median(positions[positions[:, j] > 0, j]) for j in candidates]
    keys = [str(names[j]).encode('utf-8') for j in candidates]
    order = sorted(range(candidates.size), key=lambda i: (-nbatches[candidates[i]], medians[i], keys[i]))
    return candidates[np.asarray(order[:n_top], dtype=np.int64)]


@single_threaded
@accepts_sctidy_object
def mark_low_expression(data: Data, *, source=None, min_cells=3, min_counts=0,
                        key_added='low_expression', overwrite=False, inplace=False) -> Data:
    """Mark features detected in fewer than ``min_cells`` cells; never subset.

    Detection uses the explicit counts source and a strict ``count > min_counts``
    rule. This is a low-information marker, distinct from HVG selection, and does
    not remove features or alter the matrix.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object``.
    source : default None
        Counts source with the same feature axis as main ``var``. ``None`` picks the source
        registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``,
        else the only counts source (the object default from ``set_default_source`` chooses among
        several); it raises when there is none.
    min_cells : default 3
        Integer >= 1: features detected in fewer cells are marked ``True``.
    min_counts : default 0
        Integer >= 0: a cell counts as detecting a feature when its count is strictly greater than
        this value.
    key_added : default 'low_expression'
        Nonblank name of the output ``var`` column.
    overwrite : default False
        Bool. Required if ``key_added`` already exists.
    inplace : default False
        Bool. ``True`` writes into the input.

    Returns
    -------
    Same type as ``data`` with the boolean ``var[key_added]`` column.

    Examples
    --------
    >>> from sctidy.pp.scanpy_workflow import mark_low_expression
    >>> adata = mark_low_expression(adata, source='layer:counts', min_cells=3)
    """
    _bool(inplace, 'inplace')
    copy = not inplace
    _start(data, overwrite, copy)
    if not isinstance(key_added, str) or not key_added.strip():
        raise ValueError('key_added must be a nonblank string')
    if isinstance(min_cells, (bool, np.bool_)) or not isinstance(min_cells, numbers.Integral) or min_cells < 1:
        raise ValueError('min_cells must be a non-bool integer >= 1')
    if isinstance(min_counts, (bool, np.bool_)) or not isinstance(min_counts, numbers.Integral) or min_counts < 0:
        raise ValueError('min_counts must be a non-bool integer >= 0')
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(data, source, COUNTS)
    _same_axis(data, source)
    if key_added in data.var and not overwrite:
        raise ValueError('existing target var column requires overwrite=True')
    counts, _ = _counts(data, source)
    counts.sum_duplicates()
    counts.eliminate_zeros()
    csc = counts.tocsc()
    if min_counts == 0:
        detected = np.diff(csc.indptr).astype(np.int64)
    else:
        lo, hi = csc.indptr[:-1], csc.indptr[1:]
        detected = np.fromiter((int((csc.data[a:b] > min_counts).sum())
                                for a, b in zip(lo, hi)), dtype=np.int64, count=data.n_vars)
    low = detected < int(min_cells)
    candidate = _copy_metadata(data.var.drop(columns=[key_added] if key_added in data.var else []))
    candidate[key_added] = low
    config = dict(source=source, min_cells=int(min_cells), min_counts=int(min_counts),
                  key_added=key_added, n_marked=int(low.sum()),
                  rule=f'count > {int(min_counts)}', feature_removal=False)
    uns = _audit(data, 'mark_low_expression', config)
    target = _target(data, copy)
    final_uns = uns if not copy else _copy_uns_for_target(target, uns)
    target.var = candidate
    target.uns = final_uns
    return target


def _regression_design(obs, vars_to_regress):
    """Seurat/R lm design: intercept, numeric columns as is, factors treatment-coded."""
    columns = [np.ones(len(obs), dtype=np.float64)]
    for name in vars_to_regress:
        series = obs[name]
        if series.isna().any():
            raise ValueError(f'vars_to_regress column {name!r} has missing values')
        if pd.api.types.is_bool_dtype(series.dtype) or (
                pd.api.types.is_numeric_dtype(series.dtype)
                and not isinstance(series.dtype, pd.CategoricalDtype)):
            values = series.to_numpy(dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f'vars_to_regress column {name!r} must be finite')
            columns.append(values)
            continue
        if isinstance(series.dtype, pd.CategoricalDtype):
            levels = [lev for lev in series.cat.categories if (series == lev).any()]
            values = series.astype(object).to_numpy()
        else:  # R factor() of a character vector sorts the levels
            values = series.astype(str).to_numpy()
            levels = sorted(set(values))
        for level in levels[1:]:
            columns.append((values == level).astype(np.float64))
    return np.column_stack(columns)


def _seurat_scale(dense, design, zero_center, max_value):
    """Seurat ScaleData: regress (OLS residuals), centre, sd(n-1), NaN->0, clip upper tail."""
    y = np.array(dense, dtype=np.float64, copy=True)
    rank = None
    if design is not None:
        u, singular, _ = np.linalg.svd(design, full_matrices=False)
        rank = int((singular > 1e-7 * singular[0]).sum())
        basis = u[:, :rank]
        y -= basis @ (basis.T @ y)
    n = y.shape[0]
    if n < 2:
        raise ValueError("route='seurat' scaling requires at least two observations")
    if zero_center:
        y -= y.mean(axis=0)
    sd = np.sqrt((y * y).sum(axis=0) / (n - 1))
    with np.errstate(invalid='ignore', divide='ignore'):
        y /= sd
    if max_value is not None:
        y[y > max_value] = max_value
    y[~np.isfinite(y)] = 0.0
    return y, rank


@single_threaded
@accepts_sctidy_object
def scale_data(data: Data, *, source=None, layer='scaled', zero_center=True, max_value=None,
               mask_var=None, allow_dense=False, max_dense_bytes=20_000_000_000,
               route=None, vars_to_regress=None,
               overwrite=False, inplace=False) -> Data:
    """Optional per-feature scaling into a separate layer; counts remain intact.

    Sparse input is densified only with explicit ``allow_dense=True`` and within
    ``max_dense_bytes``. ``mask_var=None`` writes a dense float64 layer over all
    features. With ``mask_var`` only the selected features are scaled and the
    layer is a float64 ``scipy.sparse.csr_matrix`` that stores every selected
    value (exact zeros included) in every row and nothing for unselected
    features, so ``layer.toarray()`` is bitwise the former dense layer with
    zeros for unselected features (``layer_format='csr_selected'`` in the
    latest config). ``max_dense_bytes`` bounds the allocations actually made: the
    dense work array over the selected features plus the output layer (dense
    over all features, or the CSR arrays).

    ``route='scanpy'`` is ``scanpy.pp.scale``: no regression, both
    tails clipped at ``max_value`` and constant features set to 0.
    ``route='seurat'`` (the Seurat route) mirrors Seurat ``ScaleData``: optional linear
    ``vars_to_regress`` (OLS residuals with intercept; numeric obs columns as
    is, string/categorical columns treatment-coded; aliased columns dropped),
    centring, sd with n-1, constant features set to 0 and only the UPPER tail
    clipped at ``max_value`` (pass ``max_value=10`` for the Seurat default).

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object``.
    source : default None
        Finite numeric source (``'X'``, ``'raw'`` or ``'layer:<key>'``) with the same feature axis
        as main ``var``. ``None`` picks the one source registered as natural-log1p normalized in
        ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
        ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize); among
        several the object default (``set_default_source``) chooses, otherwise it raises, as it
        does when there is none.
    layer : default 'scaled'
        Nonblank output layer name; cannot be the source layer.
    zero_center : default True
        Bool. Centre each feature to mean zero.
    max_value : default None
        Positive clipping value, or ``None`` for no clipping. ``'scanpy'`` clips both tails (only
        the upper tail when ``zero_center=False``); ``'seurat'`` clips only the upper tail
        (Seurat's default is 10).
    mask_var : default None
        Name of a nonmissing boolean ``var`` column selecting the features to scale; ``None``
        scales all features.
    allow_dense : default False
        Bool. Must be ``True`` to densify a sparse source.
    max_dense_bytes : default 20_000_000_000
        Positive limit in bytes on the dense work array plus the output layer; exceeding it raises
        an error.
    route : default None
        ``'seurat'`` (Seurat route: mirrors Seurat ``ScaleData``: optional regression, centring, sd
        with n-1, constant features set to 0, upper-tail clipping; pass ``max_value=10`` for the
        ScaleData clip) or ``'scanpy'`` (scanpy route: ``scanpy.pp.scale``). ``None`` follows the
        object's workflow (``set_workflow``): ``'scanpy'`` under ``'scanpy_default'``, else
        ``'seurat'``.
    vars_to_regress : default None
        Obs column name or list of unique names regressed out by OLS with intercept before scaling
        (numeric columns as is, string/categorical treatment-coded). Requires ``route='seurat'``.
    overwrite : default False
        Bool. Required if the target layer already exists.
    inplace : default False
        Bool. ``True`` writes into the input.

    Returns
    -------
    Same type as ``data`` with the scaled layer.

    Examples
    --------
    >>> from sctidy.pp.scanpy_workflow import scale_data
    >>> adata = scale_data(adata, source='layer:lognorm', mask_var='highly_variable', max_value=10, allow_dense=True)
    """
    flavor = _workflow.route(data, route)
    if flavor not in ('scanpy', 'seurat'):
        raise ValueError("route must be 'scanpy' or 'seurat'")
    if vars_to_regress is not None:
        if isinstance(vars_to_regress, str):
            vars_to_regress = [vars_to_regress]
        vars_to_regress = list(vars_to_regress)
        if flavor != 'seurat':
            raise ValueError("vars_to_regress requires route='seurat'")
        if not vars_to_regress or len(set(vars_to_regress)) != len(vars_to_regress):
            raise ValueError('vars_to_regress must be nonempty unique obs column names')
        for name in vars_to_regress:
            if not isinstance(name, str) or name not in data.obs:
                raise ValueError(f'vars_to_regress entry {name!r} is not an obs column')
    _bool(inplace, 'inplace')
    copy = not inplace
    _start(data, overwrite, copy)
    _bool(zero_center, 'zero_center')
    _bool(allow_dense, 'allow_dense')
    max_dense_bytes = _positive_real(max_dense_bytes, 'max_dense_bytes')
    if max_value is not None:
        max_value = _positive_real(max_value, 'max_value')
    if not isinstance(layer, str) or not layer.strip():
        raise ValueError('layer must be a nonempty nonblank string')
    from sctidy.core._sources import LOG1P, resolve_source
    source = resolve_source(data, source, LOG1P)
    _same_axis(data, source)
    if source == 'layer:' + layer:
        raise ValueError('target layer cannot overwrite the scaling source')
    if layer in data.layers and not overwrite:
        raise ValueError('existing target layer requires overwrite=True')
    selected = data.n_vars
    mask = None
    if mask_var is not None:
        if not isinstance(mask_var, str) or mask_var not in data.var:
            raise ValueError('mask_var must be None or an existing main var bool column')
        column = data.var[mask_var]
        if not pd.api.types.is_bool_dtype(column.dtype) or column.isna().any():
            raise ValueError('mask_var must be nonmissing bool')
        mask = column.to_numpy(dtype=bool, copy=True)
        selected = int(mask.sum())
    if selected < 1:
        raise ValueError('scaling requires at least one selected feature')
    sc = _require_backend('scanpy')
    matrix, _ = _source(data, source)
    sparse_input = sparse.issparse(matrix)
    if sparse_input:
        values = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
        values.sum_duplicates()
        values.sort_indices()
        finite = values.data
    else:
        values = np.array(matrix, dtype=np.float64, copy=True)
        finite = values
    if not np.isfinite(finite).all():
        raise ValueError('scaling source must be finite real numeric')
    # Count what is allocated: the dense work array over the selected features
    # plus the output layer (dense over ALL features without mask_var; with
    # mask_var the CSR data/indices/indptr of the selected columns only).
    n_obs = int(data.n_obs)
    work_bytes = n_obs * selected * 8
    if mask is None:
        output_bytes = n_obs * data.n_vars * 8
        layer_format = 'dense'
    else:
        index_bytes = np.dtype(_csr_index_dtype(n_obs * selected, data.n_vars)).itemsize
        output_bytes = n_obs * selected * (8 + index_bytes) + (n_obs + 1) * index_bytes
        layer_format = 'csr_selected'
    dense_bytes = work_bytes + output_bytes
    if dense_bytes > max_dense_bytes:
        raise ValueError(f'scaling requires about {dense_bytes/1e9:.3f} GB (dense work array over '
                         f'{selected} selected features plus the {layer_format} output layer) '
                         f'(> max_dense_bytes={max_dense_bytes:.0f}); reduce mask_var or raise the limit explicitly')
    if sparse_input and not allow_dense:
        raise ValueError('sparse scaling would densify; set allow_dense=True explicitly')
    if sparse_input:
        dense = values[:, mask].toarray() if mask is not None else values.toarray()
    else:
        dense = values[:, mask] if mask is not None else values
    rank = None
    if flavor == 'seurat':
        design = _regression_design(data.obs, vars_to_regress) if vars_to_regress else None
        scaled, rank = _seurat_scale(dense, design, zero_center, max_value)
    else:
        temp = ad.AnnData(np.array(dense, dtype=np.float64, copy=True))
        sc = _require_backend('scanpy')
        sc.pp.scale(temp, zero_center=zero_center, max_value=max_value, copy=False)
        scaled = temp.X
    if mask is not None:
        scaled = np.asarray(scaled, dtype=np.float64)
        if not np.isfinite(scaled).all():
            raise ValueError('scaling produced nonfinite values; constant/empty features are not repaired')
        output = _csr_selected(scaled, np.flatnonzero(mask), data.n_vars)
    else:
        output = np.asarray(scaled, dtype=np.float64)
        if not np.isfinite(output).all():
            raise ValueError('scaling produced nonfinite values; constant/empty features are not repaired')
    config = dict(source=source, layer=layer, zero_center=bool(zero_center),
                  max_value=max_value, mask_var=mask_var, allow_dense=bool(allow_dense),
                  max_dense_bytes=float(max_dense_bytes), selected_features=int(selected),
                  dense_bytes=int(dense_bytes), layer_format=layer_format, route=flavor,
                  vars_to_regress=list(vars_to_regress) if vars_to_regress else None,
                  regression_rank=rank)
    uns = _audit(data, 'scale_data', config)
    target = _target(data, copy)
    final_uns = uns if not copy else _copy_uns_for_target(target, uns)
    target.layers[layer] = output
    target.uns = final_uns
    return target


def _gene_list(value, name):
    """None -> []; a string or an iterable of nonblank strings -> list (order kept)."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if isinstance(value, (bytes, dict)) or not hasattr(value, '__iter__'):
        raise ValueError(f'{name} must be a string or a sequence of strings')
    items = list(value)
    if any(not isinstance(v, str) or not v.strip() for v in items):
        raise ValueError(f'{name} must contain nonblank strings')
    return items


def _present_excluded(var_names, excluded):
    """Excluded genes present in ``var_names`` (order kept); absent ones are warned about."""
    requested = list(dict.fromkeys(excluded))
    names = set(var_names)
    present = [g for g in requested if g in names]
    if len(present) < len(requested):
        absent = [g for g in requested if g not in names]
        shown = ', '.join(absent[:10]) + (' ...' if len(absent) > 10 else '')
        warnings.warn(f'exclude_genes: {len(absent)} gene(s) absent from var_names and ignored: {shown}',
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    return present


def _restore_excluded_rows(var, var_names):
    """Reindex HVG output to all genes: masked genes are not variable, with NaN statistics."""
    full = var.reindex(var_names)
    present = var_names.isin(var.index)
    for name in full:
        column = var[name]
        if pd.api.types.is_bool_dtype(column) or name == 'highly_variable_nbatches':
            values = np.zeros(len(var_names), dtype=column.dtype)
            values[present] = column.reindex(var_names[present]).to_numpy()
            full[name] = values
    return full


@single_threaded
@accepts_sctidy_object
def select_highly_variable(data: Data, *, source=None, route=None, n_top_genes, batch_column=None,
                           n_bins=20, span=0.3, batch_combine=None, exclude_genes=None,
                           overwrite=False, inplace=False) -> Data:
    """Mark (never subset) HVG with the Seurat route (vst) or the scanpy route (dispersion).

    ``route='seurat'`` runs Scanpy's ``flavor='seurat_v3'`` (Seurat
    ``FindVariableFeatures`` vst on counts; loess messages that R reports as warnings, such
    as near singularities in small samples, are warnings here too and the fit is kept);
    ``route='scanpy'`` runs Scanpy's
    default ``flavor='seurat'`` dispersion rule on log-normalized values, a USER
    semantic declaration of natural-log1p normalization;
    numeric validation cannot prove normalization and does not guess counts.
    Standard HVG_COLUMNS are reserved, all stale flavor columns cleared only
    with overwrite=True. No downstream graph/representation recomputation.
    ``route=None`` follows the object's workflow (``set_workflow``; ``'seurat'``
    unless ``'scanpy_default'``) and ``batch_combine=None`` follows ``route``.

    With ``batch_column``, ``batch_combine`` sets how per-batch selections are merged.
    ``'scanpy'`` is Scanpy's rule. ``'seurat'`` (the Seurat route;
    ``route='seurat'`` only) reproduces Seurat 5+/6 ``FindVariableFeatures`` on split layers
    followed by ``.GetConsensusFeatures``: each batch ranks features by its vst
    standardized variance (stable descending order) and keeps its top
    ``n_top_genes``; features are then ordered by the number of batches that
    selected them (descending), the median within-batch position (ascending),
    and the feature name in byte (C-locale) order, and the first ``n_top_genes``
    are marked. ``highly_variable_nbatches`` counts batches that selected the
    feature and ``highly_variable_rank`` is the 0-based consensus position
    (NaN when not selected); ``means``/``variances``/``variances_norm`` remain
    Scanpy's batch summaries.

    ``exclude_genes`` (for example sex-chromosome genes in a mixed-sex
    integration) are masked before the computation, as if removed from the
    matrix: the ``n_top_genes`` are chosen among the remaining genes, and mean
    bins, vst ranks and per-batch counts are computed without them. Masked genes
    get ``highly_variable=False``, NaN statistics and ranks, and
    ``highly_variable_nbatches=0``. Genes absent from ``var_names`` are ignored
    with a warning; ``n_top_genes`` larger than the remaining genes raises. This
    differs from ``run_samples_integration``, which unmarks the genes after the
    selection without refilling.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object``.
    source : default None
        Source with the same feature axis as main ``var``: integer counts for ``'seurat'`` (vst),
        natural-log1p normalised values for ``'scanpy'``. ``None`` picks from
        ``uns['sctidy']['sources']``: the raw-counts source (``'layer:counts'`` first) for
        ``'seurat'``, the one natural-log1p source (``'layer:lognorm'`` after ``normalize_log1p``)
        for ``'scanpy'``; it raises when none matches.
    route : default None
        ``'seurat'`` (Seurat route: Seurat ``vst`` on counts, run as Scanpy ``flavor='seurat_v3'``;
        requires ``scikit-misc``) or ``'scanpy'`` (scanpy route: Scanpy's default dispersion rule,
        Scanpy ``flavor='seurat'``; the caller declares the source is natural-log1p normalised). No
        automatic fallback. ``None`` follows the object's workflow (``set_workflow``): ``'scanpy'``
        under ``'scanpy_default'``, else ``'seurat'``.
    n_top_genes : required
        Integer in [1, n_vars]: number of genes to mark (ties may change the exact number).
    batch_column : default None
        Optional obs column of string batch labels for batch-aware selection.
    n_bins : default 20
        Integer >= 2, forwarded to Scanpy (number of mean-expression bins).
    span : default 0.3
        Real in (0, 1], forwarded to Scanpy (loess span for ``route='seurat'``).
    batch_combine : default None
        How per-batch selections are merged when ``batch_column`` is given: ``'seurat'`` (Seurat
        route: Seurat 5+/6 ``FindVariableFeatures`` on split layers with ``.GetConsensusFeatures``;
        requires ``route='seurat'``) or ``'scanpy'`` (Scanpy's rule); ``None`` uses the value of
        ``route``. Ignored without ``batch_column``.
    exclude_genes : default None
        Optional gene ID or list of gene IDs (``var_names``) masked before the computation, e.g.
        chrY genes and ``XIST``/``TSIX`` in a mixed-sex integration. The ``n_top_genes`` are chosen
        among the remaining genes (bins, ranks and batch counts are computed without the masked
        genes); masked genes are not variable and have NaN statistics. Absent IDs are ignored with
        a warning; ``n_top_genes`` must not exceed the remaining genes.
    overwrite : default False
        Bool. Required when HVG columns or ``uns['hvg']`` already exist.
    inplace : default False
        Bool. ``True`` writes into the input.

    Returns
    -------
    Same type as ``data`` with HVG columns in ``var``.

    Examples
    --------
    >>> from sctidy.pp.scanpy_workflow import select_highly_variable
    >>> adata = select_highly_variable(adata, source='layer:counts', route='seurat', n_top_genes=2000, batch_column='sample',
    ...                                exclude_genes=['XIST', 'TSIX', 'RPS4Y1', 'DDX3Y', 'UTY', 'KDM5D'])
    """
    flavor = _workflow.route(data, route)
    if flavor not in ('seurat', 'scanpy'):
        raise ValueError("route must be 'seurat' (vst) or 'scanpy' (dispersion); no automatic fallback")
    if batch_combine is None:
        batch_combine = flavor
    if batch_combine not in ('scanpy', 'seurat'):
        raise ValueError("batch_combine must be 'scanpy' or 'seurat'")
    excluded = _gene_list(exclude_genes, 'exclude_genes')
    if batch_column is not None and batch_combine == 'seurat' and flavor != 'seurat':
        raise ValueError("batch_combine='seurat' requires route='seurat'; "
                         "pass batch_combine='scanpy' with route='scanpy'")
    # Scanpy's names for the two routes.
    scanpy_flavor = 'seurat_v3' if flavor == 'seurat' else 'seurat'
    _bool(inplace, 'inplace')
    copy = not inplace
    _start(data, overwrite, copy)
    # Seurat vst ranks counts; Scanpy's dispersion rule reads natural-log1p values.
    from sctidy.core._sources import COUNTS, LOG1P, resolve_source
    source = resolve_source(data, source, COUNTS if flavor == 'seurat' else LOG1P)
    _same_axis(data, source)
    n_top_genes = _positive_int(n_top_genes, 'n_top_genes', maximum=data.n_vars)
    n_bins = _positive_int(n_bins, 'n_bins', minimum=2)
    span = _positive_real(span, 'span')
    if span > 1:
        raise ValueError('span must be in (0, 1]')
    if not overwrite and (set(data.var) & HVG_COLUMNS or 'hvg' in data.uns):
        raise ValueError('existing HVG family columns/uns require overwrite=True')
    excluded_present = _present_excluded(data.var_names, excluded) if excluded else []
    kept = ~data.var_names.isin(excluded_present)
    if n_top_genes > int(kept.sum()):
        raise ValueError(f'n_top_genes ({n_top_genes}) exceeds the {int(kept.sum())} genes left after exclude_genes')
    obs = pd.DataFrame(index=data.obs_names)
    if batch_column is not None:
        batch = _column(data.obs, batch_column)
        _strings(batch, 'batch_column')
        obs[batch_column] = (batch.cat.remove_unused_categories()
                          if isinstance(batch.dtype, pd.CategoricalDtype) else batch.copy())
    sc = _require_backend('scanpy')
    if flavor == 'seurat':
        try:
            from skmisc.loess import loess  # noqa: F401
        except ImportError as exc:
            raise ImportError("route='seurat' (vst) requires skmisc (scikit-misc); install explicitly outside this workflow") from exc
        # copy=False: may share arrays with the source layer. scanpy's seurat_v3 only reads X
        # (batch subsets are copies); sum duplicates on a private copy when needed.
        matrix, _ = _counts(data, source, copy=False)
        if not matrix.has_canonical_format:
            matrix = matrix.copy()
            matrix.sum_duplicates()
    else:
        matrix = _log_matrix(data, source)
    if excluded_present:
        # Masked genes do not enter the computation (bins, ranks, batch counts);
        # the n_top_genes are chosen among the remaining genes.
        matrix = matrix[:, np.flatnonzero(kept)]
    temp = ad.AnnData(matrix, obs=obs, var=pd.DataFrame(index=data.var_names[kept]))
    sc = _require_backend('scanpy')
    # Scanpy fits one LOESS per batch in np.unique order.
    batches = np.unique(obs[batch_column].to_numpy()) if batch_column is not None else ()
    with _loess_warns_like_r(batches):
        sc.pp.highly_variable_genes(temp, flavor=scanpy_flavor, n_top_genes=n_top_genes,
                                   batch_key=batch_column, n_bins=n_bins, span=span,
                                   subset=False, inplace=True)
    if batch_combine == 'seurat' and batch_column is not None:
        selected, nbatches, rank = _seurat_consensus_hvg(sc, temp, batch_column, n_top_genes, n_bins, span)
        temp.var['highly_variable'] = selected
        temp.var['highly_variable_nbatches'] = nbatches
        temp.var['highly_variable_rank'] = rank
        temp.var = temp.var.drop(columns=['highly_variable_intersection'], errors='ignore')
    result_var = _restore_excluded_rows(temp.var, data.var_names) if excluded_present else temp.var
    candidate = _copy_metadata(data.var.drop(columns=list(set(data.var) & HVG_COLUMNS)))
    for name in result_var:
        candidate[name] = result_var[name]
    config = dict(source=source, route=flavor, scanpy_flavor=scanpy_flavor, n_top_genes=n_top_genes,
                  batch_key=batch_column, n_bins=n_bins, span=span, batch_combine=batch_combine)
    if excluded:
        config.update(exclude_genes=list(dict.fromkeys(excluded)), excluded_genes=excluded_present)
    uns = _audit(data, 'select_highly_variable', config)
    uns['hvg'] = {**temp.uns.get('hvg', {}), **config}
    _warn_downstream(data, change='hvg')
    target = _target(data, copy)
    final_uns = uns if not copy else _copy_uns_for_target(target, uns)
    target.var = candidate
    target.uns = final_uns
    return target
