"""Single-library Seurat-style translation-corrected mark variograms.

Derived from spatstat.explore 3.6-0 markcorr/sewsmod and R 4.4.3
stats::density.default (GPL-2.0-or-later); see licenses/markvariogram.
No R is called at runtime. Only the translation curve used by Seurat's
ComputeRMetric is evaluated, not the unused isotropic curve.
"""
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

from sctidy.core._adata_utils import _native_adata as _native
from sctidy.core.single_cell import _source, _ids
from sctidy.core._sources import LOG1P, resolve_source
from sctidy.core._library import resolve_library_column
from sctidy._utils.checks import _positive_int, _positive_real
from sctidy._utils._matrix import _dense_values
from sctidy.core._threads import single_threaded

__all__ = ['find_spatially_variable_features']


def _density_setup(distances, r):
    # R bw.nrd0 uses unweighted distances, including both ordered pairs.
    hi = np.std(distances, ddof=1)
    lo = min(hi, np.subtract(*np.percentile(distances, [75, 25])) / 1.34)
    if lo == 0:
        lo = hi or abs(distances[0]) or 1.0
    bw = 0.9 * lo * len(distances) ** (-0.2)
    n = 2 ** int(np.ceil(np.log2(max(512, len(r)))))
    lower, upper = r[0] - 4 * bw, r[-1] + 4 * bw
    grid = np.linspace(lower, upper, n)
    position = (distances - lower) / (upper - lower) * (n - 1)
    left = np.floor(position).astype(int)
    fraction = position - left
    k = np.arange(2 * n, dtype=float) * (upper - lower) / (n - 1)
    k[n+1:] = -k[n-1:0:-1]
    kernel = np.exp(-0.5 * (k / bw) ** 2) / (np.sqrt(2 * np.pi) * bw)
    return n, grid, left, fraction, np.fft.fft(kernel), bw


def _density(weights, setup, r):
    n, grid, left, fraction, kernel, _ = setup
    bins = np.zeros(2 * n)
    for offset, factor in ((0, 1 - fraction), (1, fraction)):
        index = left + offset
        valid = (index >= 0) & (index < n)
        np.add.at(bins, index[valid], weights[valid] * factor[valid])
    smoothed = np.maximum(0, np.fft.ifft(np.fft.fft(bins) * np.conj(kernel)).real[:n])
    return np.interp(r, grid, smoothed)


@single_threaded
def find_spatially_variable_features(data, *, source=None, features, coordinate_key='spatial',
                                    library_column=None, library, units, r_metric=5.0,
                                    n_features=2000, max_pairs=2000000):
    """Return one native DataFrame; no mutation, saving, normalization or R.

    Explicitly select ONE library (other libraries are not pooled). Coordinates
    are two-dimensional in declared units. The window is their bounding box.
    Uses Seurat RunMarkVario's dataframe-mark path: population mark variance,
    default Gaussian density smoothing, default r grid, translation correction
    capped at 100, and nearest-grid r_metric (clamped to grid endpoints).
    Lower r_metric values rank first; ties preserve requested feature order.
    Constants/nonfinite marks remain rows with NA metrics and nullable flags.
    Sparse expression is densified one selected feature at a time, not globally.
    Pair support is quadratic in the worst case and guarded by max_pairs.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    source : default None
        Expression source: ``'X'``, ``'layer:<key>'`` or ``'raw'``; must be real numeric in-memory
        storage. ``None`` picks the one source registered as natural-log1p normalized in
        ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
        ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize); among
        several the object default (``set_default_source``) chooses, otherwise it raises, as it
        does when there is none. Seurat's default input is ``scale.data``; the normalized mark
        variogram does not change when a feature is shifted or multiplied by a positive constant,
        so log1p values give the same result as per-feature scaled values without clipping or
        regression.
    features : required
        Nonempty list of unique exact feature IDs of the source; output keeps this order.
    coordinate_key : default 'spatial'
        ``obsm`` key of a finite real n x 2 coordinate matrix; selected points must be
        noncoincident and span a positive-area bounding box. Default ``'spatial'``, where the
        scTidy spatial readers (and scanpy) store coordinates.
    library_column : default None
        ``obs`` column identifying libraries; must have no missing values. ``None`` takes the
        library column recorded on the object (``uns['sctidy']['spatial']['library_column']``:
        ``'library_id'``, written by ``read_visium``, ``read_visium_hd``, ``read_stereoseq`` and
        kept by subsetting, saving and ``run_samples_integration`` when every sample records it)
        and raises when none is recorded (single-cell objects record none).
    library : required
        Scalar value of ``library_column`` selecting the single library to analyse (at least three
        observations).
    units : required
        Nonblank string describing coordinate units; recorded in ``attrs``, no conversion is done.
    r_metric : default 5.0
        Nonnegative real distance (in coordinate units) at which the variogram is read; the nearest
        grid radius is used, clamped to the grid endpoints.
    n_features : default 2000
        Non-negative integer; at most this many valid top-ranked features are flagged
        ``spatially_variable=True`` (not a significance threshold; ``0`` flags none).
    max_pairs : default 2000000
        Positive integer upper bound on ordered close coordinate pairs, checked before pair arrays
        are allocated; exceeding it raises ``ValueError``.

    Returns
    -------
    DataFrame in requested feature order with columns ``feature_id``, ``library``, ``n_obs``,
    ``r_metric``, ``r_requested``, ``r_used``, ``status`` (``'ok'``, ``'constant'``,
    ``'nonfinite'``, ``'numeric_overflow'``, ``'insufficient_density'``), ``rank`` (nullable Int64)
    and ``spatially_variable`` (nullable boolean); method metadata is stored in ``attrs``.
    Undefined rows keep NA metric, rank and flag.

    Examples
    --------
    >>> from sctidy.spatial.variable_features import find_spatially_variable_features
    >>> svf = find_spatially_variable_features(spatial, source='layer:lognorm', features=['IFIT1', 'ISG15', 'MX1'], coordinate_key='spatial', library='slice1', units='pixel', r_metric=100.0)
    """
    a = _native(data)
    n_features = _positive_int(n_features, 'n_features', minimum=0)
    max_pairs = _positive_int(max_pairs, 'max_pairs')
    if r_metric != 0:
        r_metric = _positive_real(r_metric, 'r_metric')
    elif isinstance(r_metric, (bool, np.bool_)):
        raise ValueError('r_metric must be a nonnegative real, not bool')
    r_metric = float(r_metric)
    if not isinstance(units, str) or not units.strip():
        raise ValueError('units must explicitly describe coordinate units')
    library_column = resolve_library_column(a, library_column, caller='find_spatially_variable_features')
    if (library_column not in a.obs or a.obs[library_column].isna().any()
            or not pd.api.types.is_scalar(library) or pd.isna(library)):
        raise ValueError('library_column must be complete and library an explicit scalar')
    ix = np.flatnonzero(a.obs[library_column].eq(library).to_numpy())
    if len(ix) < 3:
        raise ValueError('selected library must contain at least three observations')
    if coordinate_key not in a.obsm:
        raise ValueError('unknown coordinate_key')
    coords = np.asarray(a.obsm[coordinate_key])[ix]
    if (coords.ndim != 2 or coords.shape[1] != 2 or coords.dtype.kind not in 'iuf'
            or not np.isfinite(coords).all()):
        raise ValueError('selected coordinates must be finite real numeric n-by-2')
    coords = coords.astype(float)
    extent = np.ptp(coords, axis=0)
    area = np.prod(extent)
    if not np.isfinite(area) or area <= 0:
        raise ValueError('coordinate bounding rectangle must have finite positive area')
    if len(np.unique(coords, axis=0)) != len(coords):
        raise ValueError('coincident coordinates are unsupported; no points are silently removed')
    source = resolve_source(a, source, LOG1P)
    x, var = _source(a, source)
    names = _ids(features, 'features')
    if not len(names) or not names.isin(var.index).all():
        raise ValueError('features must be nonempty exact source feature IDs')
    if not (sparse.issparse(x) or isinstance(x, np.ndarray)) or x.dtype.kind not in 'iuf':
        raise ValueError('expression source must use real numeric in-memory storage')
    if sparse.issparse(x):
        x = x.tocsc()
    rmax = min(min(extent) / 4, np.sqrt(1000 * area / (np.pi * len(ix))))
    r = np.linspace(0, rmax, 513)
    tree = cKDTree(coords)
    # Count before allocating pair arrays. count_neighbors includes self pairs.
    count = int(tree.count_neighbors(tree, rmax)) - len(ix)
    if count > max_pairs:
        raise ValueError(f'ordered pair count {count} exceeds max_pairs={max_pairs}')
    if count < 2:
        raise ValueError('no close pairs in the default spatstat r range')
    pairs = tree.query_pairs(rmax, output_type='ndarray')
    i, j = pairs[:, 0], pairs[:, 1]
    delta = np.abs(coords[i] - coords[j])
    d = np.linalg.norm(delta, axis=1)
    # Ordered pairs are required for the nrd0 bandwidth, even though weights
    # and half squared differences are symmetric.
    d = np.tile(d, 2)
    wt = np.tile(np.minimum(100, area / np.prod(extent - delta, axis=1)), 2)
    setup = _density_setup(d, r)
    denominator = _density(wt, setup, r)
    metric_index = int(np.argmin(np.abs(r - r_metric)))
    rows = []
    for name, col in zip(names, var.index.get_indexer(names)):
        y = x[ix, col]
        y = np.asarray(_dense_values(y), dtype=float).ravel()
        metric, status = np.nan, 'nonfinite'
        if np.isfinite(y).all() and np.all(y == y[0]):
            status = 'constant'
        elif np.isfinite(y).all():
            with np.errstate(over='ignore', invalid='ignore'):
                variance = np.mean((y - y.mean()) ** 2)
                ff = np.tile(0.5 * (y[i] - y[j]) ** 2, 2)
            status = 'constant' if variance == 0 else 'numeric_overflow'
            if variance > 0 and np.isfinite(variance) and np.isfinite(ff).all():
                numerator = _density(wt * ff, setup, r)
                den = variance * denominator[metric_index]
                # FFT roundoff outside distance support can give arbitrary ratios
                # of ~1e-13 values, including platform-dependent NaN/Inf in R.
                floor = 100 * np.finfo(float).eps * np.max(denominator)
                status = 'insufficient_density'
                if denominator[metric_index] > floor and np.isfinite(den):
                    metric = numerator[metric_index] / den
                    status = 'ok' if np.isfinite(metric) else 'numeric_overflow'
        rows.append(dict(feature_id=name, library=library, n_obs=len(ix),
                         r_metric=metric, r_requested=r_metric, r_used=r[metric_index],
                         status=status))
    result = pd.DataFrame(rows)
    result['rank'] = pd.array([pd.NA] * len(result), dtype='Int64')
    result['spatially_variable'] = pd.array([pd.NA] * len(result), dtype='boolean')
    valid = result.index[result.status.eq('ok')]
    order = result.loc[valid].sort_values('r_metric', kind='stable').index
    result.loc[order, 'rank'] = np.arange(1, len(order) + 1)
    result.loc[order, 'spatially_variable'] = np.arange(len(order)) < n_features
    if len(valid) < len(result):
        warnings.warn('Undefined markvariograms retained as NA; see status column', RuntimeWarning)
    result.attrs.update(method='markvariogram', correction='translate', units=units,
                        source=source, coordinate_key=coordinate_key,
                        library_column=library_column, normalisation='population variance',
                        bandwidth=setup[-1], r_max=rmax, ordered_pairs=count,
                        reference='Seurat 5.4.0 / spatstat.explore 3.6-0 / R 4.4.3')
    return result
