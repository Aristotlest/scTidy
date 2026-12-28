"""Seurat 6 ``PlotAnnotatedHeatmap`` on AnnData (native Python, matplotlib).

``plot_annotated_heatmap`` ports Seurat 6.0.1 ``PlotAnnotatedHeatmap`` and its
helper ``.scslide_build_heatmap_annotation`` (scSLIDE sample-level workflow):
cells are ordered by ``sort.by`` (R ``order``), the body colours come from
``circlize::colorRamp2(hm.limit, hm.colors)`` (0.4.18, CIE LAB interpolation
through colorspace 2.1.4's C conversion, end colours saturate), numeric
annotation bars use ``colorRamp2(c(min, median, max), colours)`` and
categorical bars use the global default categorical palette per level
(``'hue'`` unless changed with ``set_default_palette``).  Optional clustering follows
ComplexHeatmap 2.30.0 defaults (``hclust(dist(x), "complete")`` then
``reorder(dendrogram, -rowMeans / -colMeans, mean)``).  No R at runtime; see
docs/SEURAT6_SAMPLE_LEVEL.md for the mapping, deviations and boundaries.
"""
from collections.abc import Mapping, Sequence
import numbers
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy._r.hclust import r_dist, r_hclust
from sctidy.plotting._rplot_scales import r_col2hex
from sctidy.plotting.palettes import resolve_categorical_palette
from sctidy.core.single_cell import _source
from sctidy.core._adata_utils import _selected_csr_columns, _selected_csr_dense
from sctidy.core._boundary import sctidy_io
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded

__all__ = ['plot_annotated_heatmap']

R_NA_GREY = '#BEBEBE'          # ComplexHeatmap na_col = "grey"

# colorspace 2.1.3 colorspace.c constants (D65 white from CheckWhite);
# oracle-checked against colorspace 2.1.4.
_XN, _YN, _ZN = 95.047, 100.000, 108.883
_KAPPA = 24389.0 / 27.0
_EPSILON = 216.0 / 24389.0


def _ftrans(u):
    return np.where(u > 0.03928, np.power((u + 0.055) / 1.055, 2.4), u / 12.92)


def _gtrans(u):
    with np.errstate(invalid='ignore'):
        return np.where(u > 0.00304, 1.055 * np.power(u, 1 / 2.4) - 0.055, 12.92 * u)


def _srgb_to_lab(rgb):
    """colorspace ``as(sRGB(rgb), "LAB")`` (sRGB_to_XYZ then XYZ_to_LAB)."""
    rgb = np.asarray(rgb, dtype=float)
    r, g, b = _ftrans(rgb[:, 0]), _ftrans(rgb[:, 1]), _ftrans(rgb[:, 2])
    x = _YN * (0.412453 * r + 0.357580 * g + 0.180423 * b)
    y = _YN * (0.212671 * r + 0.715160 * g + 0.072169 * b)
    z = _YN * (0.019334 * r + 0.119193 * g + 0.950227 * b)
    xr, yr, zr = x / _XN, y / _YN, z / _ZN

    def f(t):
        return np.where(t > _EPSILON, np.power(t, 1.0 / 3.0), (_KAPPA / 116.0) * t + 16.0 / 116.0)
    lum = np.where(yr > _EPSILON, 116.0 * np.power(yr, 1.0 / 3.0) - 16.0, _KAPPA * yr)
    xt, yt, zt = f(xr), f(yr), f(zr)
    return np.stack([lum, 500.0 * (xt - yt), 200.0 * (yt - zt)], axis=1)


def _lab_to_srgb(lab):
    """colorspace ``as(LAB(lab), "sRGB")`` (LAB_to_XYZ then XYZ_to_sRGB)."""
    lum, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    with np.errstate(invalid='ignore'):
        y = np.where(lum <= 0, 0.0,
                     np.where(lum <= 8.0, lum * _YN / _KAPPA,
                              np.where(lum <= 100, _YN * np.power((lum + 16) / 116, 3), _YN)))
        fy = np.where(y <= _EPSILON * _YN, (_KAPPA / 116.0) * y / _YN + 16.0 / 116.0,
                      np.power(y / _YN, 1.0 / 3.0))
    fx = fy + (a / 500.0)
    x = np.where(np.power(fx, 3) <= _EPSILON, _XN * (fx - 16.0 / 116.0) / (_KAPPA / 116.0),
                 _XN * np.power(fx, 3))
    fz = fy - (b / 200.0)
    z = np.where(np.power(fz, 3) <= _EPSILON, _ZN * (fz - 16.0 / 116.0) / (_KAPPA / 116.0),
                 _ZN * np.power(fz, 3))
    return np.stack([_gtrans((3.240479 * x - 1.537150 * y - 0.498535 * z) / _YN),
                     _gtrans((-0.969256 * x + 1.875992 * y + 0.041556 * z) / _YN),
                     _gtrans((0.055648 * x - 0.204043 * y + 1.057311 * z) / _YN)], axis=1)


def _srgb_hex(rgb):
    """colorspace ``hex(sRGB(rgb))`` for channels already restricted to [0, 1]."""
    ints = (255 * np.asarray(rgb, dtype=float) + .5).astype(np.int64)      # C (int) truncation
    return ['#%02X%02X%02X' % tuple(row) for row in ints]


def _opaque_rgb(colour, name):
    """R ``col2rgb(colour) / 255`` for an opaque colour spec."""
    try:
        hex_ = r_col2hex(colour)
    except ValueError as err:
        raise ValueError(f'{name}: {err}') from None
    if len(hex_) == 9:
        raise ValueError(f'{name}: semi-transparent colours are not supported ({colour!r})')
    return [int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5)]


class _ColorRamp2:
    """``circlize::colorRamp2(breaks, colors)`` (space = "LAB", transparency 0)."""

    def __init__(self, breaks, colors, name='colors'):
        breaks = np.asarray(breaks, dtype=float)
        if len(breaks) != len(colors):
            raise ValueError('Length of `breaks` should be equal to `colors`.')
        od = np.argsort(breaks, kind='stable')            # R order(): stable
        breaks = breaks[od]
        colors = [colors[i] for i in od]
        keep = np.r_[True, breaks[1:] != breaks[:-1]]     # duplicated() keeps the first
        breaks = breaks[keep]
        colors = [c for c, k in zip(colors, keep) if k]
        if len(breaks) < 2:
            raise ValueError('You should have at least two distinct break values.')
        self.breaks = breaks
        self.lab = _srgb_to_lab(np.array([_opaque_rgb(c, name) for c in colors]))

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        shape = x.shape
        flat = x.reshape(-1)
        out = np.full(flat.shape, None, dtype=object)
        ok = ~np.isnan(flat)
        x2 = np.clip(flat[ok], self.breaks[0], self.breaks[-1])
        # .bincode(right = TRUE, include.lowest = TRUE): (b_i, b_i+1], b_0 in bin 0.
        ibin = np.clip(np.searchsorted(self.breaks, x2, side='left') - 1, 0, len(self.breaks) - 2)
        res = np.empty(len(x2), dtype=object)
        for i in np.unique(ibin):
            sel = ibin == i
            b1, b2 = self.breaks[i], self.breaks[i + 1]
            c1, c2 = self.lab[i], self.lab[i + 1]
            xs = x2[sel]
            lab = np.stack([(xs - b2) * (c2[j] - c1[j]) / (b2 - b1) + c2[j] for j in range(3)], axis=1)
            rgb = np.clip(_lab_to_srgb(lab), 0.0, 1.0)     # circlize .restrict_in
            res[sel] = _srgb_hex(rgb)
        out[ok] = res
        return out.reshape(shape)


def _hex_to_rgba(hex_array):
    flat = np.asarray(hex_array, dtype=object).reshape(-1)
    out = np.empty((len(flat), 4))
    for k, h in enumerate(flat):
        vals = [int(h[i:i + 2], 16) for i in range(1, len(h), 2)]
        if len(vals) == 3:
            vals.append(255)
        out[k] = np.asarray(vals) / 255.0
    return out.reshape(np.shape(hex_array) + (4,))


# ---------------------------------------------------------------------------
# ordering and clustering
# ---------------------------------------------------------------------------
def _c_rank(values):
    """Ranks of strings in C-locale (byte) collation."""
    uniq = sorted(set(values), key=lambda s: s.encode('utf-8'))
    pos = {v: i for i, v in enumerate(uniq)}
    return np.array([pos[v] for v in values], dtype=float)


def _sort_key(series, name):
    """Numeric sort key + missing flag reproducing R ``order`` on FetchData output."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        codes = series.cat.codes.to_numpy()
        return codes.astype(float), codes < 0
    missing = series.isna().to_numpy()
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.to_numpy(dtype=float), missing
    if pd.api.types.is_numeric_dtype(series.dtype):
        return series.to_numpy(dtype=float, na_value=np.nan), missing
    values = series.to_numpy(dtype=object)
    present = [v for v, m in zip(values, missing) if not m]
    if not all(isinstance(v, str) for v in present):
        raise TypeError(f'sort_by column {name!r} must be numeric, bool, string or categorical')
    key = np.zeros(len(values))
    if present:
        key[~missing] = _c_rank(present)
    return key, missing


def _r_order(columns):
    """R ``order(...)`` (na.last = TRUE, stable ties) over several key columns."""
    keys = []
    for key, missing in reversed(columns):
        key = np.where(missing, 0.0, key)
        keys.extend([key, missing.astype(int)])
    return np.lexsort(keys)


def _r_mean2(a, b):
    """R ``mean(c(a, b))`` (long double sum with one refinement pass)."""
    s = (np.longdouble(a) + np.longdouble(b)) / 2
    t = (np.longdouble(a) - s) + (np.longdouble(b) - s)
    return float(s + t / 2)


def _r_row_means(m):
    """R ``rowMeans`` (sequential long double accumulation)."""
    acc = np.add.accumulate(np.asarray(m, dtype=np.longdouble), axis=1)[:, -1]
    return (acc / m.shape[1]).astype(float)


def _cluster_order(m):
    """ComplexHeatmap row clustering of ``m`` (rows are clustered).

    Returns (order, segments) where ``segments`` are dendrogram line segments
    in (leaf position, height) coordinates for drawing.
    """
    n = m.shape[0]
    if n < 2:
        return np.arange(n), []
    merge, height, _ = r_hclust(r_dist(m), 'complete')
    weights = -_r_row_means(m)
    nodes = []          # per merge step: (leaves, value, child descriptors)
    for k in range(n - 1):
        kids = []
        for v in merge[k]:
            if v < 0:
                kids.append(([-v - 1], float(weights[-v - 1]), ('leaf', -v - 1)))
            else:
                leaves, value, _ = nodes[v - 1]
                kids.append((leaves, value, ('node', v - 1)))
        if kids[1][1] < kids[0][1]:                       # sort.list(vals): stable
            kids = [kids[1], kids[0]]
        nodes.append((kids[0][0] + kids[1][0], _r_mean2(kids[0][1], kids[1][1]),
                      (kids[0][2], kids[1][2])))
    order = np.asarray(nodes[-1][0])
    pos = np.empty(n)
    pos[order] = np.arange(n)
    centre, segments = {}, []
    for k in range(n - 1):
        xy = []
        for kind, idx in nodes[k][2]:
            xy.append((pos[idx], 0.0) if kind == 'leaf' else (centre[idx], height[idx]))
        h = height[k]
        segments.extend([[(xy[0][0], xy[0][1]), (xy[0][0], h)], [(xy[0][0], h), (xy[1][0], h)],
                         [(xy[1][0], h), (xy[1][0], xy[1][1])]])
        centre[k] = (xy[0][0] + xy[1][0]) / 2
    return order, segments


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------
def _names(value, name, allow_single=True):
    if isinstance(value, str):
        if not allow_single:
            raise TypeError(f'{name} must be a sequence of strings')
        return [value]
    from sctidy.core._api_utils import is_name_sequence
    if not is_name_sequence(value):
        raise TypeError(f'{name} must be a string or a sequence of strings')
    value = list(value)
    if not value:
        raise ValueError(f'{name} must not be empty')
    if not all(isinstance(v, str) for v in value):
        raise TypeError(f'{name} must contain only strings')
    return value


def _bool(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be bool')
    return bool(value)


def _annotation_spec(series, name, colours):
    """``.scslide_build_heatmap_annotation`` for one column -> (hex per cell, legend)."""
    numeric = (pd.api.types.is_numeric_dtype(series.dtype)
               and not pd.api.types.is_bool_dtype(series.dtype)
               and not isinstance(series.dtype, pd.CategoricalDtype))
    missing = series.isna().to_numpy()
    if numeric:
        values = series.to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values[~missing]).all():
            raise ValueError(f'annotation column {name!r} must be finite where present')
        cols = ('#4575b4', 'white', '#d73027') if colours is None else colours
        if isinstance(cols, str) or len(cols) != 3:
            raise ValueError(f"anno.colors for the numeric variable '{name}' must be three colors "
                             '(for the min, median, and max values).')
        present = values[~missing]
        if present.size == 0:
            raise ValueError(f'annotation column {name!r} has no non-missing values')
        breaks = [present.min(), float(np.median(present)), present.max()]
        ramp = _ColorRamp2(breaks, list(cols), name=f'annotation_colors[{name!r}]')
        hexes = np.where(missing, R_NA_GREY, ramp(np.where(missing, 0.0, values)))
        return hexes.astype(object), dict(kind='continuous', breaks=breaks, ramp=ramp)
    # categorical: levels(factor(values)) -> present levels only
    if isinstance(series.dtype, pd.CategoricalDtype):
        present = set(series.dropna().astype(str))
        levels = [str(c) for c in series.cat.categories if str(c) in present]
        labels = series.astype(object).where(~series.isna(), None).to_numpy()
        labels = np.array([None if v is None else str(v) for v in labels], dtype=object)
    elif pd.api.types.is_bool_dtype(series.dtype) or series.dtype == object and all(
            isinstance(v, (bool, np.bool_)) for v in series.dropna()):
        labels = np.array([None if m else ('True' if v else 'False')
                           for v, m in zip(series.to_numpy(dtype=object), missing)], dtype=object)
        levels = [lv for lv in ('False', 'True') if lv in set(labels[~missing])]
    else:
        raw = series.to_numpy(dtype=object)
        if not all(isinstance(v, str) for v in raw[~missing]):
            raise TypeError(f'annotation column {name!r} must be numeric, bool, string or categorical')
        labels = np.array([None if m else v for v, m in zip(raw, missing)], dtype=object)
        levels = sorted(set(labels[~missing]), key=lambda s: s.encode('utf-8'))
    if not levels:
        raise ValueError(f'annotation column {name!r} has no non-missing values')
    cols = resolve_categorical_palette(len(levels)) if colours is None else colours
    if isinstance(cols, (str, Mapping)) or len(cols) < len(levels):
        raise ValueError(f"anno.colors for the categorical variable '{name}' must supply at least "
                         f'{len(levels)} colors (one per level).')
    mapping = {}
    for level, colour in zip(levels, list(cols)[:len(levels)]):
        try:
            mapping[level] = r_col2hex(colour)
        except ValueError as err:
            raise ValueError(f'annotation_colors[{name!r}]: {err}') from None
    # ComplexHeatmap maps NA and blank strings ("^\\s*$") to na_col.
    hexes = np.array([R_NA_GREY if (v is None or v.strip() == '') else mapping[v] for v in labels],
                     dtype=object)
    return hexes, dict(kind='discrete', levels=levels, colors=mapping)


def _annotated_heatmap_data(adata, *, features, sort_by, source, annotation_columns=None,
                            annotation_colors=None, limits=(-2, 0, 2),
                            colors=('#4575b4', 'white', '#d73027'), cluster_rows=False,
                            cluster_columns=False):
    """Everything ``plot_annotated_heatmap`` draws, as data (private).

    Returns a dict with ``matrix`` (features x cells, drawn order),
    ``row_names``, ``column_names``, ``body_hex`` / ``body_rgba`` (same
    shape), ``annotations`` (ordered dict name -> dict(hex, rgba, legend)),
    ``dropped_features`` and dendrogram ``row_segments`` /
    ``column_segments``.
    """
    if not isinstance(adata, ad.AnnData):
        raise TypeError('adata must be an AnnData object')
    cluster_rows = _bool(cluster_rows, 'cluster_rows')
    cluster_columns = _bool(cluster_columns, 'cluster_columns')
    features = _names(features, 'features')
    sort_by = _names(sort_by, 'sort_by')
    for col in sort_by:
        if col not in adata.obs.columns:
            raise KeyError(f'sort_by column {col!r} not found in obs')
    annotation_columns = [] if annotation_columns is None else _names(annotation_columns, 'annotation_columns')
    if len(set(annotation_columns)) != len(annotation_columns):
        raise ValueError('annotation_columns contains duplicates')
    for col in annotation_columns:
        if col not in adata.obs.columns:
            raise KeyError(f'annotation column {col!r} not found in obs')
    if annotation_colors is None:
        colour_map = {}
    elif not annotation_columns:
        raise ValueError('annotation_colors requires annotation_columns')
    elif isinstance(annotation_colors, Mapping):
        unknown = [k for k in annotation_colors if k not in annotation_columns]
        if unknown:
            raise KeyError(f'annotation_colors keys not in annotation_columns: {unknown}')
        colour_map = dict(annotation_colors)
    elif isinstance(annotation_colors, Sequence) and not isinstance(annotation_colors, str):
        if len(annotation_colors) != len(annotation_columns):
            raise ValueError('positional annotation_colors must have one entry per annotation column')
        colour_map = dict(zip(annotation_columns, annotation_colors))
    else:
        raise TypeError('annotation_colors must be None, a mapping or a sequence (one entry per column)')
    if isinstance(limits, (str, bytes)) or not isinstance(limits, (Sequence, np.ndarray)):
        raise TypeError('limits must be a numeric sequence')
    if isinstance(colors, (str, bytes)) or not isinstance(colors, (Sequence, np.ndarray)):
        raise TypeError('colors must be a sequence of colours')
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real) or not np.isfinite(v)
           for v in limits):
        raise ValueError('limits must contain finite real numbers')
    if len(limits) != len(colors):
        raise ValueError('Length of `breaks` should be equal to `colors`.')
    ramp = _ColorRamp2(list(limits), list(colors), name='colors')

    if not adata.obs_names.is_unique:
        raise ValueError('obs_names must be unique')
    matrix, var = _source(adata, source)
    var_names = pd.Index(var.index)
    if not var_names.is_unique:
        raise ValueError('source feature names must be unique')
    unique = list(dict.fromkeys(features))               # R unique()
    missing = [f for f in unique if f not in var_names]
    if missing:
        warnings.warn(f"The following features are absent from source {source!r} and were dropped: "
                      f"{', '.join(missing)}", UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    kept = [f for f in unique if f in var_names]
    if not kept:
        raise ValueError(f'None of the requested features are present in source {source!r}.')
    idx = var_names.get_indexer(kept)
    columns = _selected_csr_columns(matrix)
    if columns is not None:
        # scale_data(mask_var=...) CSR layer: exactly the former dense ``scaled[:, idx]``.
        sub = _selected_csr_dense(matrix, columns, idx, order='F')
    elif sparse.issparse(matrix):
        sub = sparse.csc_matrix(matrix)[:, idx].toarray()
    else:
        sub = np.asarray(matrix)[:, idx]
    try:
        mat = np.array(sub, dtype=float).T                # features x cells
    except (TypeError, ValueError):
        raise TypeError('source must be numeric') from None
    if np.isinf(mat).any():
        raise ValueError('source values must not be infinite')

    col_order = _r_order([_sort_key(adata.obs[c], c) for c in sort_by])
    mat = mat[:, col_order]
    cells = list(adata.obs_names[col_order])
    obs = adata.obs.iloc[col_order]

    row_segments, column_segments = [], []
    if (cluster_rows or cluster_columns) and np.isnan(mat).any():
        raise ValueError('clustering requires a source without missing values')
    row_order = np.arange(mat.shape[0])
    if cluster_rows:
        row_order, row_segments = _cluster_order(mat)
    column_order = np.arange(mat.shape[1])
    if cluster_columns:
        column_order, column_segments = _cluster_order(mat.T)
    mat = mat[np.ix_(row_order, column_order)]
    cells = [cells[i] for i in column_order]
    obs = obs.iloc[column_order]

    body_hex = np.full(mat.shape, R_NA_GREY, dtype=object)
    ok = ~np.isnan(mat)
    if ok.any():
        body_hex[ok] = ramp(mat[ok])
    annotations = {}
    for col in annotation_columns:
        # R computes the annotation from the sorted cells; clustering only
        # permutes columns afterwards, which does not change the colours.
        hexes, legend = _annotation_spec(obs[col], col, colour_map.get(col))
        annotations[col] = dict(hex=hexes, rgba=_hex_to_rgba(hexes), legend=legend)
    return dict(matrix=mat, row_names=[kept[i] for i in row_order], column_names=cells,
                body_hex=body_hex, body_rgba=_hex_to_rgba(body_hex), annotations=annotations,
                dropped_features=missing, ramp=ramp, limits=list(map(float, limits)),
                row_segments=row_segments, column_segments=column_segments)


@sctidy_io(wrap='input')
@single_threaded
def plot_annotated_heatmap(data, *, features, sort_by, source=None, annotation_columns=None,
                           annotation_colors=None, limits=(-2, 0, 2),
                           colors=('#4575b4', 'white', '#d73027'), cluster_rows=False,
                           cluster_columns=False, show_column_names=False, row_font_size=12,
                           title=None, axis_labels=True, legend_position='right', figsize=None,
                           show=True, save=None, dpi=300):
    """Annotated features x cells expression heatmap (Seurat 6 ``PlotAnnotatedHeatmap``).

    Parameters
    ----------
    data : AnnData
        Never modified.
    features : str or sequence of str
        Heatmap rows, de-duplicated in order (R ``unique``).  Features absent
        from ``source`` are dropped with a warning; none present is an error.
    sort_by : str or sequence of str
        ``obs`` columns ordering the cells (R ``order``: later columns break
        ties, missing values last, ties keep ``obs`` order).  Strings sort in
        C-locale byte order, categoricals by category order, bool False first.
    source : str or None, default None
        ``'X'``, ``'layer:<key>'`` or ``'raw'``.  ``None`` uses ``'layer:scaled'``
        (the ``scale_data`` output, Seurat's ``scale.data``) and raises when that
        layer is absent.
    annotation_columns : str or sequence of str, optional
        ``obs`` columns drawn as top annotation bars (R ``anno.var``).
        Numeric columns use a three-colour ``colorRamp2`` at (min, median,
        max); other columns are categorical with one colour per present level
        (C-locale sorted strings, category order for categoricals,
        ``FALSE``/``TRUE`` for bool).  Missing values are drawn grey.
    annotation_colors : mapping or sequence, optional
        R ``anno.colors``: a mapping keyed by annotation column, or a sequence
        matched positionally (one entry per column).  ``None`` entries use the
        defaults (blue-white-red for numeric, the global default categorical palette
        (``'hue'`` unless changed with ``set_default_palette``) for
        categorical).  Categorical colours are assigned to levels by position.
    limits, colors : sequence
        R ``hm.limit`` / ``hm.colors``: breakpoints and colours of the body
        ``colorRamp2`` (LAB interpolation; values beyond the range saturate).
    cluster_rows, cluster_columns : bool
        ComplexHeatmap default clustering (euclidean, complete linkage,
        dendrogram reordered by -row/-column means); column clustering
        overrides ``sort_by``.  Dendrograms are drawn.
    show_column_names : bool
        Draw cell names under the body.
    row_font_size : float
        Font size of the feature names (drawn left of the body).
    title : default None
        String heading. None preserves the default.
    axis_labels : default True
        Set False to hide axis labels, tick marks and tick text.
    legend_position : default 'right'
        One of right, left, top, bottom or none.
    figsize : default None
        Positive finite (width, height) tuple in inches. None keeps the default.
    show : default True
        Display once after optional export.
    save : default None
        Matplotlib image path (PNG, PDF, SVG). None skips export.
    dpi : default 300
        Positive finite export resolution in dots per inch.

    Returns
    -------
    matplotlib.figure.Figure
        The body is ``AxesImage`` on the axes labelled ``'heatmap_body'`` and
        each annotation bar is on ``'annotation:<column>'``; their pixel
        colours are exactly the R hex colours.

    Notes
    -----
    R's ``...`` passthrough to ``ComplexHeatmap::Heatmap`` is not supported.
    The figure reproduces the ComplexHeatmap colours and order, not its exact
    grid layout (legend placement, annotation borders and sizes differ).

    Examples
    --------
    >>> from sctidy.annotation.annotated_heatmap import plot_annotated_heatmap
    >>> fig = plot_annotated_heatmap(adata, features=['CD3E', 'MS4A1', 'LYZ', 'NKG7'], sort_by='celltype', source='layer:lognorm', annotation_columns=['celltype', 'condition'], limits=(0, 1.5, 3))
    >>> result = plot_annotated_heatmap(adata, features=['CD3E'], source='X', sort_by='celltype', show=False, save='heat.png')
    >>> result = obj.plot_annotated_heatmap(features=['CD3E'], source='X', sort_by='celltype')
    """
    from sctidy.core._sources import resolve_scaled_source
    source = resolve_scaled_source(data, source, caller='plot_annotated_heatmap')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Patch

    show_column_names = _bool(show_column_names, 'show_column_names')
    if (isinstance(row_font_size, (bool, np.bool_)) or not isinstance(row_font_size, numbers.Real)
            or not np.isfinite(row_font_size) or row_font_size <= 0):
        raise ValueError('row_font_size must be a positive finite number')
    heatmap = _annotated_heatmap_data(data, features=features, sort_by=sort_by, source=source,
                                   annotation_columns=annotation_columns,
                                   annotation_colors=annotation_colors, limits=limits, colors=colors,
                                   cluster_rows=cluster_rows, cluster_columns=cluster_columns)
    n_rows, n_cols = heatmap['matrix'].shape
    n_anno = len(heatmap['annotations'])
    heights = ([0.8] if heatmap['column_segments'] else []) + [0.22] * n_anno + [max(1.5, 0.22 * n_rows)]
    widths = ([0.8] if heatmap['row_segments'] else []) + [6.0, 1.6]
    left = 1.0 + 0.012 * row_font_size * max(len(str(r)) for r in heatmap['row_names'])
    bottom = 0.4 + (1.0 if show_column_names else 0.0)
    from sctidy.plotting._plot_common import _plot_output
    with _plot_output(title, axis_labels, legend_position, figsize, show, save, dpi) as finish:
        fig = plt.figure(figsize=figsize or (left + sum(widths), bottom + sum(heights) + 0.3))
        horizontal = legend_position in ('top', 'bottom')
        if legend_position != 'right':
            widths.pop()
        grid = fig.add_gridspec(len(heights), len(widths), height_ratios=heights, width_ratios=widths,
                                left=left / (left + sum(widths)) + (.18 if legend_position == 'left' else 0),
                                right=0.98,
                                bottom=bottom / (bottom + sum(heights) + 0.3) + (.24 if legend_position == 'bottom' else 0),
                                top=(.68 if legend_position == 'top' else .97) - (.11 if title else 0),
                                hspace=0.08, wspace=0.03)
        body_col = 1 if heatmap['row_segments'] else 0
        row0 = 1 if heatmap['column_segments'] else 0
        body_row = row0 + n_anno
        body = fig.add_subplot(grid[body_row, body_col], label='heatmap_body')
        body.imshow(heatmap['body_rgba'], aspect='auto', interpolation='nearest', resample=False)
        body.set_yticks(range(n_rows), heatmap['row_names'], fontsize=row_font_size)
        body.tick_params(axis='y', length=0)
        if show_column_names:
            body.set_xticks(range(n_cols), heatmap['column_names'], rotation=90, fontsize=8)
        else:
            body.set_xticks([])
        for name, ann in heatmap['annotations'].items():
            k = list(heatmap['annotations']).index(name)
            ax = fig.add_subplot(grid[row0 + k, body_col], sharex=body, label=f'annotation:{name}')
            ax.imshow(ann['rgba'][None, :, :], aspect='auto', interpolation='nearest', resample=False)
            ax.set_yticks([0], [name], fontsize=9)
            ax.yaxis.tick_right()
            ax.tick_params(axis='both', length=0, labelbottom=False)
        if heatmap['column_segments']:
            ax = fig.add_subplot(grid[0, body_col], sharex=body, label='column_dendrogram')
            ax.add_collection(LineCollection(heatmap['column_segments'], colors='black', linewidths=0.6))
            ax.set_ylim(0, max(p[1] for s in heatmap['column_segments'] for p in s) * 1.02)
            ax.axis('off')
        if heatmap['row_segments']:
            ax = fig.add_subplot(grid[body_row, 0], sharey=body, label='row_dendrogram')
            segs = [[(-h, x) for x, h in s] for s in heatmap['row_segments']]
            ax.add_collection(LineCollection(segs, colors='black', linewidths=0.6))
            ax.set_xlim(-max(p[1] for s in heatmap['row_segments'] for p in s) * 1.02, 0)
            ax.axis('off')
        body.set_xlim(-0.5, n_cols - 0.5)
        body.set_ylim(n_rows - 0.5, -0.5)
        # Legends: body colour bar ("Expression") and one legend per annotation.
        if legend_position == 'none':
            return finish(fig)
        if legend_position == 'right':
            legend_ax = fig.add_subplot(grid[:, -1], label='legends')
        elif horizontal:
            y = (.64 if title else .75) if legend_position == 'top' else .01
            legend_ax = fig.add_axes([.05, y, .9, .23], label='legends')
        else:
            legend_ax = fig.add_axes([.01, .04, .16, .86], label='legends')
        legend_ax.axis('off')
        lo, hi = heatmap['ramp'].breaks[0], heatmap['ramp'].breaks[-1]
        grad = _hex_to_rgba(heatmap['ramp'](np.linspace(hi, lo, 101)))[:, None, :]
        cax = legend_ax.inset_axes([.02, .2, .025, .6] if horizontal else [.05, .55, .12, .4])
        cax.imshow(grad, aspect='auto', extent=(0, 1, lo, hi))
        cax.set_xticks([])
        cax.yaxis.tick_right()
        cax.set_yticks(heatmap['limits'])
        cax.set_title('Expression', fontsize=9, loc='left')
        handles = []
        for name, ann in heatmap['annotations'].items():
            legend = ann['legend']
            handles.append(Patch(color='none', label=name))
            if legend['kind'] == 'discrete':
                handles += [Patch(facecolor=c, edgecolor='black', label=lv) for lv, c in legend['colors'].items()]
            else:
                vals = legend['breaks']
                handles += [Patch(facecolor=legend['ramp']([v])[0], edgecolor='black', label=f'{v:.3g}')
                            for v in vals]
        if handles:
            legend_ax.legend(handles=handles, loc='lower left', fontsize=8, frameon=False,
                             ncols=max(1, (len(handles) + 1) // 2) if horizontal else 1,
                             bbox_to_anchor=(.18, 0) if horizontal else (0, 0))
        return finish(fig)
