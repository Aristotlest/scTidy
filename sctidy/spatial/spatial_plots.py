"""Read-only spatial coordinates and explicitly mapped image plotnine rendering.

Plot-data parity target: ``r_scripts/plot_spatial.R`` (Seurat 6.0.1
``SpatialDimPlot``/``SpatialFeaturePlot`` for image objects, otherwise the
metadata-coordinate fallback). See ``docs/SPATIAL_PLOTTING.md`` for the
verified oracle scope; caller-registered images (``image_mapping`` /
``image`` + ``image_extent``) are Python extensions without an R counterpart.
"""
import functools
from collections.abc import Mapping
import numbers
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.plotting.visualization import _start, _requests, _obs_column, _labels
from sctidy.plotting.palettes import category_colors
from sctidy._utils.checks import _real
from sctidy.core.single_cell import _source, _select
from sctidy._utils.checks import _positive_int
from sctidy.core._adata_utils import _copy_uns
from sctidy.plotting._rplot_scales import (
    R_VIRIDIS_256,
    r_colour_ramp,
    r_color_ramp_palette,
    r_rescale,
    scale_color_r_gradientn,
)
from sctidy._r.random import _r_sample
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core.plot_data import _plot_data_decorator as plot_data

__all__ = ['prepare_spatial', 'plot_spatial']

_R_INT_MAX = 2147483647
# RColorBrewer "Spectral" (11) reversed: Seurat:::SpatialColors' colorRampPalette input.
_SPATIAL_RAMP = ('#5E4FA2', '#3288BD', '#66C2A5', '#ABDDA4', '#E6F598', '#FFFFBF',
                 '#FEE08B', '#FDAE61', '#F46D43', '#D53E4F', '#9E0142')


@functools.cache
def _spatial_colors_100():
    """Seurat:::SpatialColors(100); built on first use (the colour conversion needs matplotlib,
    which ``prepare_spatial`` does not)."""
    return tuple(r_color_ramp_palette(_SPATIAL_RAMP, 100))


_R_GREY50 = '#7F7F7F'
# R colors() names whose col2rgb() value equals matplotlib's definition. Other
# names (e.g. green/grey/purple, which differ, or R-only grey50) are rejected.
_R_COLOR_NAMES = frozenset('''white aliceblue antiquewhite aquamarine azure beige bisque black
blanchedalmond blue blueviolet brown burlywood cadetblue chartreuse chocolate coral cornflowerblue
cornsilk cyan darkblue darkcyan darkgoldenrod darkgray darkgreen darkgrey darkkhaki darkmagenta
darkolivegreen darkorange darkorchid darkred darksalmon darkseagreen darkslateblue darkslategray
darkslategrey darkturquoise darkviolet deeppink deepskyblue dimgray dimgrey dodgerblue firebrick
floralwhite forestgreen gainsboro ghostwhite gold goldenrod greenyellow honeydew hotpink indianred
ivory khaki lavender lavenderblush lawngreen lemonchiffon lightblue lightcoral lightcyan
lightgoldenrodyellow lightgray lightgreen lightgrey lightpink lightsalmon lightseagreen lightskyblue
lightslategray lightslategrey lightsteelblue lightyellow limegreen linen magenta mediumaquamarine
mediumblue mediumorchid mediumpurple mediumseagreen mediumslateblue mediumspringgreen
mediumturquoise mediumvioletred midnightblue mintcream mistyrose moccasin navajowhite navy oldlace
olivedrab orange orangered orchid palegoldenrod palegreen paleturquoise palevioletred papayawhip
peachpuff peru pink plum powderblue red rosybrown royalblue saddlebrown salmon sandybrown seagreen
seashell sienna skyblue slateblue slategray slategrey snow springgreen steelblue tan thistle tomato
turquoise violet wheat whitesmoke yellow yellowgreen'''.split())


def _r_color(value, label):
    """One colour R ``col2rgb`` and matplotlib read identically, as given."""
    if isinstance(value, str):
        v = value.strip()
        if (v == value and v.startswith('#') and len(v) in (7, 9)
                and all(c in '0123456789abcdefABCDEF' for c in v[1:])):
            return value
        if value in _R_COLOR_NAMES:
            return value
    raise ValueError(f'{label} must be #RRGGBB/#RRGGBBAA hex or an R colour name with the same '
                     f'value in matplotlib, not {value!r}')


def _colors(values, label='colors'):
    if isinstance(values, (str, bytes, Mapping)) or not len(values):
        raise ValueError('provide a nonempty sequence of valid colors')
    return [_r_color(v, label) for v in values]


def _resolve_colors(color_values, levels):
    """R ``.resolve_spatial_colors`` (named partial or unnamed per level) -> dict."""
    if color_values is None:
        return None
    if isinstance(color_values, Mapping):
        if any(not isinstance(k, str) or not k for k in color_values):
            raise ValueError('`color_values` names must be unique, non-empty, and non-missing.')
        values = _colors(list(color_values.values()), 'color_values')
        if not levels:
            raise ValueError('No plotted categories are available for named `color_values`.')
        names = list(color_values)
        matched = [k for k in names if k in levels]
        unmatched = [k for k in names if k not in levels]
        if not matched:
            raise ValueError('No names in `color_values` match plotted categories. Unmatched names: '
                             + ', '.join(unmatched) + '. Plotted categories: ' + ', '.join(levels) + '.')
        if unmatched:
            warnings.warn('`color_values` has names not present in plotted categories: '
                          + ', '.join(unmatched) + '. Plotted categories: ' + ', '.join(levels)
                          + '. Categories without an explicit color will use default colors.',
                          UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        palette = category_colors(levels)
        palette.update({k: v for k, v in zip(names, values) if k in levels})
        return palette
    values = _colors(color_values, 'color_values')
    if len(values) < len(levels):
        raise ValueError(f'`color_values` must contain at least one color per plotted category '
                         f'({len(levels)} needed, {len(values)} supplied).')
    return dict(zip(levels, values[:len(levels)]))


def _scale_fill_r_gradientn(colors, **kwargs):
    from plotnine import scale_fill_gradientn
    scale = scale_fill_gradientn(colors=list(colors), **kwargs)
    scale.palette = r_colour_ramp(colors)
    scale.rescaler = r_rescale
    return scale


def _numeric(value, label):
    if isinstance(value, (pd.Series, pd.DataFrame)):
        dtypes = [value.dtype] if isinstance(value, pd.Series) else value.dtypes
        if any(not pd.api.types.is_numeric_dtype(d) or pd.api.types.is_bool_dtype(d)
               or pd.api.types.is_complex_dtype(d) for d in dtypes):
            raise ValueError(f'{label} must be real numeric non-boolean')
        return value.to_numpy(dtype=float, na_value=np.nan, copy=True)
    if sparse.issparse(value):
        if value.dtype.kind not in 'iuf':
            raise ValueError(f'{label} must be real numeric non-boolean')
        value = value.astype(float).toarray()
    value = np.asarray(value)
    if value.dtype.kind not in 'iuf':
        raise ValueError(f'{label} must be real numeric non-boolean')
    return np.array(value, dtype=float, copy=True)


@plot_data
@sctidy_io
@single_threaded
def prepare_spatial(data, *, coordinate_key=None, coordinate_columns=None,
        cell_type_column=None, features=None, source=None, split_by=None,
        max_cell_count=200000, random_seed=42, order=False, library_column=None,
        image_mapping=None, facet_column=None, visium=None):
    """Prepare detached full obs metadata and per-feature plotting tables.

    Choose exactly one coordinate source: first two columns of an explicit obsm
    key (x then y), or two explicit obs columns. Missing/nonfinite coordinates,
    colors, and missing/empty splits are retained with validity flags but not
    selected. Sampling occurs among all input barcodes before validity filtering
    and reproduces R ``set.seed(random_seed); sample(cells, max_cell_count)`` exactly
    (``sample_order`` = position in R's sample, -1 if not drawn; R's script uses
    random_seed 42 and max_cell_count 2e5, the defaults here; None disables sampling). Each feature must retain at least one
    selected row. No orientation inferred.

    ``visium`` selects R's native Seurat image path (``SpatialDimPlot`` /
    ``SpatialFeaturePlot``) for one AnnData Visium library:
    ``{'library_id': key of uns['spatial'], 'image_scale': 'lowres'|'hires',
    'pt_size_factor': 1.6}``. ``coordinate_key`` must then name obsm full-
    resolution pixel coordinates (column, row) as scanpy stores them; plot
    coordinates become ``(col, row) * tissue_<scale>_scalef`` (Seurat
    ``GetTissueCoordinates(scale=)``). Exactly one library must be present;
    order and image_mapping are rejected, every coordinate must be finite,
    sampled categories nonmissing and nonblank, sampled features finite.
    facet_column is supported there (R forces Seurat ``crop = FALSE``; see
    ``plot_spatial``).

    For multiple libraries/images, supply library_column and image_mapping:
    {image_id: {'library': obs_library_id, 'coordinate_unit': unit,
                'y_direction': 'up' or 'down', 'image': RGB_or_RGBA_array,
                'image_extent': (xmin, xmax, ymin, ymax)}}.
    Image/extent may both be absent for coordinate-only panels. Every observed
    library must be covered; multiple registered images may share a library.
    Coordinates are never transformed or combined. Sampling remains global;
    any image/feature without selected valid rows raises an explicit error.

    facet_column (R plot_spatial) names one categorical obs column with
    nonmissing nonblank labels; it sets split_by to that column (split_by, if
    given, must select the same column) and orders Split by its levels.
    Otherwise Split levels are the categories of a categorical column or the
    code-point sorted labels of a string column (R ``facet_wrap`` order).

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    coordinate_key : default None
        ``obsm`` key whose first two columns are x then y. Give at most one of ``coordinate_key``
        or ``coordinate_columns``; with neither, ``obsm['spatial']`` is used (where the scTidy
        spatial readers store coordinates). With ``visium``, must hold full-resolution pixel
        coordinates (column, row).
    coordinate_columns : default None
        Two ``obs`` column names (x then y).
    cell_type_column : default None
        ``obs`` column for a categorical colour plot. Exactly one of ``cell_type_column`` or
        ``features`` is required.
    features : default None
        Feature name or list of names for continuous colour plots; one panel per feature.
    source : default None
        With ``features``: ``'X'``, ``'raw'``, ``'layer:<key>'`` or ``'obs'`` (read features as
        numeric ``obs`` columns); ``None`` picks the one source registered as natural-log1p
        normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
        ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize); among
        several the object default (``set_default_source``) chooses, otherwise it raises, as it
        does when there is none. Must be ``None`` for categorical plots.
    split_by : default None
        Optional ``obs`` column whose values define facets (missing values kept in a final "NA"
        facet); levels are categories, or sorted labels for strings.
    max_cell_count : default 200000
        Positive integer; when there are more observations, this many are sampled with the
        R-compatible RNG. ``None`` disables sampling.
    random_seed : default 42
        Integer in 0..2147483647 for the sampling RNG.
    order : default False
        Bool stored in the result; when ``True``, drawing stably sorts points by feature value.
        Rejected on the Visium path.
    library_column : default None
        ``obs`` column of library IDs; used together with ``image_mapping`` for multiple
        libraries/images.
    image_mapping : default None
        Mapping ``{image_id: {'library', 'coordinate_unit', 'y_direction' ('up'/'down'), optional
        'image', 'image_extent'}}`` covering every observed library; coordinates are never
        transformed or combined.
    facet_column : default None
        Categorical ``obs`` column with nonmissing nonblank labels; sets ``split_by`` to this
        column (a given ``split_by`` must match) and orders facets by its levels.
    visium : default None
        Dict ``{'library_id': key of uns['spatial'], 'image_scale': 'lowres' or 'hires',
        'pt_size_factor': ...}`` selecting the native Seurat image path for one Visium library;
        ``order`` and ``image_mapping`` are rejected there.

    Returns
    -------
    dict with ``panels`` (per colour name: ``df`` table, ``continuous``, ``color_name``,
    ``factor_levels``), ``metadata`` (detached copy of ``obs``), ``split_by``, ``source``,
    ``coordinate_key``, ``coordinate_columns``, ``order``, ``seed``, ``max_cell_count``, plus
    ``facet_column``, ``library_column``/``image_mapping`` or Visium entries when used. For a user
    call it is a ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see ``sctidy.core.plot_data``) with
    its plot functions as methods.

    Examples
    --------
    >>> from sctidy.spatial.spatial_plots import prepare_spatial
    >>> prepared = prepare_spatial(spatial, coordinate_key='spatial', features=['IFIT1', 'ISG15'], source='layer:lognorm')
    """
    from sctidy.core.tidy_object import sctidy_object
    if isinstance(data, sctidy_object):
        data = data.adata
    _start(data)
    if coordinate_key is None and coordinate_columns is None:
        coordinate_key = 'spatial'                   # where the spatial readers store coordinates
    if features is not None and source is None:
        from sctidy.core._sources import LOG1P, resolve_source
        source = resolve_source(data, None, LOG1P)
    if visium is not None:
        return _prepare_visium(data, visium=visium, coordinate_key=coordinate_key,
            coordinate_columns=coordinate_columns, cell_type_column=cell_type_column,
            features=features, source=source, split_by=split_by, max_cell_count=max_cell_count,
            random_seed=random_seed, order=order, library_column=library_column, image_mapping=image_mapping,
            facet_column=facet_column)
    if library_column is not None or image_mapping is not None:
        return _prepare_images(
            data, library_column=library_column, image_mapping=image_mapping,
            coordinate_key=coordinate_key, coordinate_columns=coordinate_columns,
            cell_type_column=cell_type_column, features=features, source=source,
            split_by=split_by, max_cell_count=max_cell_count, random_seed=random_seed, order=order,
            facet_column=facet_column)
    if not isinstance(order, (bool, np.bool_)):
        raise ValueError('order must be boolean')
    if facet_column is not None:
        from sctidy.plotting.embedding_plotting import _facet_values
        facet_labels, facet_levels = _facet_values(data.obs, facet_column)
        existing = 'sample_id' if split_by is True else split_by
        if existing is not None and existing != facet_column:
            raise ValueError('facet_column and split_by must select the same column when both are supplied')
        split_by = facet_column
    if (coordinate_key is None) == (coordinate_columns is None):
        raise ValueError('provide exactly one coordinate_key or coordinate_columns')
    if coordinate_columns is not None:
        cols = _requests(coordinate_columns, 'coordinate_columns')
        if len(cols) != 2:
            raise ValueError('coordinate_columns must contain x then y')
        xy = np.column_stack([_numeric(_obs_column(data, c), c) for c in cols])
    else:
        if not isinstance(coordinate_key, str) or coordinate_key not in data.obsm:
            raise ValueError('coordinate_key must name an existing obsm key')
        coords = data.obsm[coordinate_key]
        if coords.ndim != 2 or coords.shape[1] < 2:
            raise ValueError('coordinates require at least two columns')
        if isinstance(coords, pd.DataFrame):
            if not coords.index.equals(data.obs_names):
                raise ValueError('coordinate barcodes must exactly match obs_names')
            coords = coords.iloc[:, :2]
        else:
            coords = coords[:, :2]
        xy = _numeric(coords, 'coordinates')
    if (cell_type_column is None) == (features is None):
        raise ValueError('provide exactly one cell_type_column or features')
    continuous = features is not None
    if continuous:
        names = list(_requests([features] if isinstance(features, str) else features, 'features'))
    else:
        if source is not None:
            raise ValueError('source applies only to continuous features')
        _obs_column(data, cell_type_column)
        names = [cell_type_column]
    random_seed = _positive_int(random_seed, 'random_seed', minimum=0, maximum=_R_INT_MAX)
    sampled = np.ones(data.n_obs, dtype=bool)
    sample_order = np.arange(data.n_obs, dtype=np.int64)
    if max_cell_count is not None:
        maximum = _positive_int(max_cell_count, 'max_cell_count', maximum=_R_INT_MAX)
        if data.n_obs > maximum:
            drawn = _r_sample(data.n_obs, maximum, random_seed)
            sampled[:] = False
            sampled[drawn] = True
            sample_order[:] = -1
            sample_order[drawn] = np.arange(maximum)
    metadata = _copy_uns(data.obs)
    frame = metadata.add_prefix('obs:').reset_index(drop=True)
    frame['cell_id'] = data.obs_names.to_numpy(copy=True)
    frame['x'], frame['y'] = xy[:, 0], xy[:, 1]
    frame['sampled'] = sampled
    frame['sample_order'] = sample_order
    frame['valid_coordinates'] = np.isfinite(xy).all(axis=1)
    frame['valid_split'] = True
    if facet_column is not None:
        frame['Split'] = pd.Categorical(facet_labels.to_numpy(copy=True), categories=facet_levels, ordered=True)
    elif split_by is not None:
        raw = _obs_column(data, split_by)
        splits, levels = _labels(raw)
        if not isinstance(raw.dtype, pd.CategoricalDtype):
            levels = sorted(levels)                          # R facet_wrap: sort(unique()), LC_ALL=C
        frame['Split'] = pd.Categorical(splits, categories=levels, ordered=True)
        frame['valid_split'] = splits.notna().to_numpy()
    panels = {}
    for name in names:
        part = _copy_uns(frame)
        factor_levels = None
        if continuous:
            if source == 'obs':
                values = _numeric(_obs_column(data, name), name)
            else:
                matrix, var = _source(data, source)
                if matrix is None:
                    raise ValueError('selected source matrix is absent')
                index = _select(var.index, [name], 'features', order='request')
                values = _numeric(matrix[:, index], name).reshape(-1)
            part['ColorValue'] = values
            part['valid_color'] = np.isfinite(values)
        else:
            raw = _obs_column(data, name)
            labels, levels = _labels(raw)
            if isinstance(raw.dtype, pd.CategoricalDtype):
                factor_levels = list(levels)
            part['ColorValue'] = pd.Categorical(labels, categories=[v for v in levels if v != ''], ordered=True)
            part['valid_color'] = labels.notna().to_numpy() & labels.ne('').fillna(False).to_numpy(dtype=bool)
        # R keeps rows with a missing split value (drawn in a final "NA" facet).
        part['selected'] = part[['sampled', 'valid_coordinates', 'valid_color']].all(axis=1)
        if not part.selected.any():
            raise ValueError('No valid observations remain after filtering missing values.'
                             f' ({name})')
        panels[name] = dict(df=part, continuous=continuous, color_name=name, factor_levels=factor_levels)
    result = dict(panels=panels, metadata=metadata, split_by=split_by, source=source,
                  coordinate_key=coordinate_key, coordinate_columns=coordinate_columns,
                  order=bool(order), seed=random_seed, max_cell_count=max_cell_count)
    if facet_column is not None:
        result['facet_column'] = facet_column
    return result


_VISIUM_KEYS = {'library_id', 'image_scale', 'pt_size_factor'}


def _prepare_visium(adata, *, visium, coordinate_key, coordinate_columns, facet_column, order,
                    library_column, image_mapping, **kwargs):
    """R native path: one Visium library, Seurat lowres/hires plot coordinates."""
    if not isinstance(visium, Mapping) or 'library_id' not in visium or set(visium) - _VISIUM_KEYS:
        raise ValueError("visium must be a mapping with 'library_id' and optional 'image_scale', "
                         "'pt_size_factor'")
    if coordinate_columns is not None or not isinstance(coordinate_key, str):
        raise ValueError('visium requires coordinate_key naming obsm full-resolution (col, row) pixels')
    if library_column is not None or image_mapping is not None:
        raise ValueError('visium cannot be combined with library_column/image_mapping')
    if not isinstance(order, (bool, np.bool_)) or order:
        raise ValueError('order applies only to the metadata-coordinate fallback (R native path ignores it)')
    library = visium['library_id']
    scale = visium.get('image_scale', 'lowres')
    if scale not in ('lowres', 'hires'):
        raise ValueError("image_scale must be 'lowres' or 'hires'")
    factor = visium.get('pt_size_factor', 1.6)
    if (isinstance(factor, (bool, np.bool_)) or not isinstance(factor, numbers.Real)
            or not np.isfinite(factor) or factor <= 0):
        raise ValueError('pt_size_factor must be a finite positive real')
    spatial = adata.uns.get('spatial')
    if not isinstance(spatial, Mapping) or list(spatial) != [library] or not isinstance(library, str):
        raise ValueError("uns['spatial'] must hold exactly the one library named by library_id "
                         '(R draws every image of the object)')
    entry = spatial[library]
    images = entry.get('images') if isinstance(entry, Mapping) else None
    factors = entry.get('scalefactors') if isinstance(entry, Mapping) else None
    if not isinstance(images, Mapping) or scale not in images or not isinstance(factors, Mapping):
        raise ValueError(f"uns['spatial'][{library!r}] needs images[{scale!r}] and scalefactors")
    image = images[scale]
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] not in (3, 4) or min(image.shape[:2]) < 1:
        raise ValueError('the library image must be an in-memory RGB/RGBA ndarray')
    if image.dtype != np.uint8 and (image.dtype.kind != 'f' or not np.isfinite(image).all()
                                    or image.min() < 0 or image.max() > 1):
        raise ValueError('the library image must be uint8 or finite floating values in [0, 1]')
    numbers_ = {}
    for key in (f'tissue_{scale}_scalef', 'spot_diameter_fullres'):
        value = factors.get(key)
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
                or not np.isfinite(value) or value <= 0):
            raise ValueError(f'scalefactors[{key!r}] must be a finite positive real')
        numbers_[key] = float(value)
    base = prepare_spatial(adata, coordinate_key=coordinate_key, facet_column=facet_column, **kwargs)
    scalef, spot = numbers_[f'tissue_{scale}_scalef'], numbers_['spot_diameter_fullres']
    for name, panel in base['panels'].items():
        df = panel['df']
        if not df.valid_coordinates.all():
            raise ValueError('every spot needs finite image coordinates on the native path')
        df['x'] = df['x'] * scalef
        df['y'] = df['y'] * scalef
        df['sample_order'] = np.where(df.sampled, np.arange(len(df)), -1)   # subset keeps object order
        df['selected'] = df.sampled & df.valid_split                       # native: NA splits not drawn
        bad = df.sampled & ~df.valid_color
        if bad.any():
            raise ValueError(f'{name}: missing/blank/nonfinite values among sampled spots are unsupported '
                             '(Seurat draws them as an NA/blank level in grey50)')
        if base['split_by'] is not None:
            blank = df.sampled & df[f'obs:{base["split_by"]}'].astype(object).eq('').to_numpy()
            if blank.any():
                raise ValueError('blank split labels are unsupported (R draws a panel titled "")')
    height, width = image.shape[:2]
    base['visium'] = dict(library_id=library, image_scale=scale, pt_size_factor=float(factor),
                          image=image.copy(), scalefactor=scalef, spot_diameter_fullres=spot,
                          radius=(spot * scalef) / max(height, width))
    return base


def _registered_image(image, image_extent):
    """Validate and detach a caller-registered raster, without reading files."""
    if (image is None) != (image_extent is None):
        raise ValueError('image and image_extent must be supplied together')
    if image is None:
        return None, None
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] not in (3, 4) or min(image.shape[:2]) < 1:
        raise ValueError('image must be an in-memory RGB/RGBA ndarray')
    if image.dtype != np.uint8 and (image.dtype.kind != 'f' or not np.isfinite(image).all() or image.min() < 0 or image.max() > 1):
        raise ValueError('image must be uint8 or finite floating values in [0, 1]')
    extent = np.asarray(image_extent)
    if extent.shape != (4,) or extent.dtype.kind not in 'iuf' or not np.isfinite(extent).all() or extent[0] >= extent[1] or extent[2] >= extent[3]:
        raise ValueError('image_extent must be finite xmin<xmax, ymin<ymax')
    return image.copy(), extent.astype(float)


def _prepare_images(adata, *, library_column, image_mapping, **kwargs):
    """Use the single-coordinate preparer once; never merge library spaces."""
    labels, _ = _labels(_obs_column(adata, library_column))
    if labels.isna().any() or labels.str.strip().eq('').any():
        raise ValueError('library_column must contain nonmissing nonempty library IDs')
    if not isinstance(image_mapping, Mapping) or not image_mapping:
        raise ValueError('image_mapping must be a nonempty mapping of image IDs to specifications')
    registrations = {}
    for image_id, spec in image_mapping.items():
        if not isinstance(image_id, str) or not image_id.strip() or not isinstance(spec, Mapping):
            raise ValueError('image IDs must be nonempty strings with mapping specifications')
        required = {'library', 'coordinate_unit', 'y_direction'}
        if not required.issubset(spec) or set(spec) - (required | {'image', 'image_extent'}):
            raise ValueError('each image specification requires library, coordinate_unit, y_direction; optional image/image_extent')
        library, unit, direction = (spec[k] for k in ('library', 'coordinate_unit', 'y_direction'))
        if not isinstance(library, str) or library not in set(labels):
            raise ValueError('each image library must exactly match an observed library ID')
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError('coordinate_unit must be an explicit nonempty string')
        if direction not in ('up', 'down'):
            raise ValueError("y_direction must be 'up' or 'down'")
        image, extent = _registered_image(spec.get('image'), spec.get('image_extent'))
        registrations[image_id] = dict(library=library, coordinate_unit=unit,
                                        y_direction=direction, image=image, image_extent=extent)
    if {s['library'] for s in registrations.values()} != set(labels):
        raise ValueError('image_mapping must cover every observed library explicitly')
    base = prepare_spatial(adata, **kwargs)
    # Full tables, including invalid/unsampled rows, remain stored only once.
    # Image membership is applied during plotting, not by modifying coordinates.
    for panel in base['panels'].values():
        panel['df']['Library'] = labels.to_numpy(copy=True)
    for image_id, spec in registrations.items():
        for name, panel in base['panels'].items():
            if not (panel['df'].selected & panel['df'].Library.eq(spec['library'])).any():
                raise ValueError(f'no valid selected observations for image {image_id}, feature {name}')
    base.update(library_column=library_column, image_mapping=registrations)
    return base


def _plot_images(prepared, *, y_direction, image, image_extent, **kwargs):
    """Compose isolated single-image plots with consistent feature color scales."""
    if y_direction is not None or image is not None or image_extent is not None:
        raise ValueError('mapped plots use y_direction/image/image_extent from image_mapping only')
    plots = []
    if kwargs['title'] is not None and not isinstance(kwargs['title'], str):
        raise ValueError('title must be a string or None')
    for name, panel in prepared['panels'].items():
        options = dict(kwargs)
        if panel['continuous'] and options['expression_range'] is None:
            values = panel['df'].loc[panel['df'].selected, 'ColorValue']
            low, high = float(values.min()), float(values.max())
            # An equal-valued feature is still valid; let the scale train on it.
            shared_limits = (low, high)
        else:
            shared_limits = None
        shared_levels = None
        if not panel['continuous']:          # one palette for every image of this column
            ordered = panel['df'].loc[panel['df'].selected].sort_values('sample_order', kind='stable')
            shared_levels = list(dict.fromkeys(ordered['ColorValue'].astype(object)))
        for image_id, spec in prepared['image_mapping'].items():
            part = dict(panel)
            part['df'] = _copy_uns(panel['df'].loc[panel['df'].Library.eq(spec['library'])])
            single = dict(prepared, panels={name: part}, _shared_levels=shared_levels)
            single.pop('image_mapping')
            options['title'] = f"{kwargs['title'] if kwargs['title'] is not None else name} | {image_id} [{spec['coordinate_unit']}]"
            p = plot_spatial(single, show=False, y_direction=spec['y_direction'],
                                    image=spec['image'], image_extent=spec['image_extent'], **options)
            if shared_limits is not None:
                p.scales.get_scales('color').limits = shared_limits
            plots.append(p)
    if len(plots) == 1:
        return plots[0]
    from plotnine.composition import Beside
    columns = kwargs['plot_n_columns'] or min(4, len(plots))
    columns = _positive_int(columns, 'plot_n_columns')
    return _spatial_composition([Beside(plots[i:i + columns]) for i in range(0, len(plots), columns)])


def _spatial_plot_class():
    from plotnine import ggplot

    class SpatialPlot(ggplot):
        def draw(self, *, show=False):
            # plotnine 0.15 retains figure/axes across draw and shallow-copies
            # the figure in save_helper. Rebuild all artists, not just images.
            if hasattr(self, 'axs'):
                for key in ('figure', 'axs', '_gridspec'):
                    self.__dict__.pop(key, None)
            figure = super().draw(show=show)
            # Enforce physical data-unit equality even after save resizes the
            # figure or a composition allocates a rectangular subplot slot.
            for ax in self.axs:
                ax.set_aspect('equal', adjustable='box')
            return figure

    return SpatialPlot


def _spatial_composition(rows):
    from plotnine.composition import Stack
    from plotnine import ggplot, theme
    from plotnine.exceptions import PlotnineError
    from plotnine._utils import to_inches

    # Our width-aware save bypasses the usual scTidy plot subclass.
    from sctidy.core._plot_display import _plot_display

    @_plot_display(default_copy=True)
    class SpatialComposition(Stack):
        def draw(self, *, show=False):
            # A new composition figure must also receive fresh child axes.
            def clear(item):
                for key in ('figure', 'axs', '_gridspec', 'plotspecs'):
                    item.__dict__.pop(key, None)
                if not isinstance(item, ggplot):
                    for child in item:
                        if child is not None:
                            clear(child)
            clear(self)
            return super().draw(show=show)

        def save(self, filename, format=None, dpi=None, *, width=None,
                 height=None, units='in', limitsize=False, verbose=True, **kwargs):
            from copy import deepcopy
            target = deepcopy(self)
            if (width is None) != (height is None):
                raise PlotnineError('You must specify both width and height')
            settings = {}
            if width is not None:
                size = (to_inches(width, units), to_inches(height, units))
                if limitsize and max(size) > 25:
                    raise PlotnineError('Dimensions exceed 25 inches')
                settings['figure_size'] = size
            if dpi is not None:
                settings['dpi'] = dpi
            if settings:
                target += theme(**settings)
            figure = target.draw()
            figure.savefig(filename, format=format, **kwargs)

    return SpatialComposition(rows)


def _image_layer(image, extent):
    from plotnine.geoms.geom import geom
    from plotnine import aes

    class SpatialImage(geom):
        REQUIRED_AES = {'xmin', 'xmax', 'ymin', 'ymax'}
        DEFAULT_AES = {}
        DEFAULT_PARAMS = {'stat': 'identity', 'position': 'identity', 'na_rm': False}

        def draw_panel(self, data, panel_params, coord, ax):
            corners = pd.DataFrame({'x': [data.xmin.iloc[0], data.xmax.iloc[0]],
                                    'y': [data.ymin.iloc[0], data.ymax.iloc[0]]})
            transformed = coord.transform(corners, panel_params)
            from matplotlib.image import AxesImage
            artist = AxesImage(ax, extent=(transformed.x.min(), transformed.x.max(),
                               transformed.y.min(), transformed.y.max()),
                               origin='upper', interpolation='nearest', zorder=0)
            # plotnine can reuse axes on draw -> save; keep this layer idempotent.
            for previous in list(ax.images):
                if previous.get_gid() == 'sctidy-spatial-background':
                    previous.remove()
            artist.set_gid('sctidy-spatial-background')
            artist.set_data(image)
            artist.set_clip_path(ax.patch)
            ax.add_image(artist)

    x0, x1, y0, y1 = extent
    return SpatialImage(data=pd.DataFrame(dict(xmin=[x0], xmax=[x1], ymin=[y0], ymax=[y1])),
                        mapping=aes(xmin='xmin', xmax='xmax', ymin='ymin', ymax='ymax'),
                        inherit_aes=False)


def _wrap(plots, ncol=None):
    """patchwork::wrap_plots(plots, ncol): row-major ggplot2::wrap_dims grid."""
    from plotnine.composition import Beside, plot_spacer
    from plotnine.facets.facet_wrap import wrap_dims
    if len(plots) == 1:
        return plots[0]
    nrow, ncol = wrap_dims(len(plots), None, ncol)
    rows = []
    for i in range(0, len(plots), ncol):
        row = list(plots[i:i + ncol])
        row += [plot_spacer() for _ in range(ncol - len(row))]     # patchwork leaves the cells empty
        rows.append(Beside(row))
    composition = _spatial_composition(rows)
    # Beside copies its ggplots. Expose the actual panels in patchwork order,
    # without trailing spacers, so inspection reflects output theme overrides.
    composition.panel_plots = [panel for row in composition for panel in row][:len(plots)]
    composition.dims = (nrow, ncol)
    return composition


def _split_labeller(label):
    return 'NA' if label == 'nan' else label    # ggplot2 labels the missing-value panel "NA"


def _spot_geom(image, spot_npc, crop=True):
    """Seurat GeomSpatial: image under filled, outline-free spots of diameter
    0.75 * Radius * pt.size.factor panel widths (grid pch 21 at size in npc).

    crop=False (Seurat 6.0.1 GeomSpatial): the panel scales are overridden to
    the unexpanded image range x [0, width], y [-height, 0] before spots and
    image are placed, so the image fills the whole panel and spots sit at their
    image-relative position, whatever the (expanded) coordinate panel range."""
    from plotnine import geom_point
    from matplotlib.collections import EllipseCollection
    from matplotlib.colors import to_rgba_array
    height, width = image.shape[:2]
    draw_range = None if crop else ((0., float(width)), (-float(height), 0.))

    class geom_spatial(geom_point):
        DEFAULT_AES = {**geom_point.DEFAULT_AES, 'alpha': 1, 'stroke': 0}

        def draw_panel(self, data, panel_params, coord, ax):
            from matplotlib.image import AxesImage
            data = coord.transform(data, panel_params)
            for previous in list(ax.images):
                if previous.get_gid() == 'sctidy-spatial-image':
                    previous.remove()
            x, y = np.asarray(data['x'], dtype=float), np.asarray(data['y'], dtype=float)
            if draw_range is None:
                extent, transform = (0, width, -height, 0), ax.transData
            else:                                   # panel npc of the overridden image range
                (x0, x1), (y0, y1) = draw_range
                extent, transform = (0, 1, 0, 1), ax.transAxes
                x, y = (x - x0) / (x1 - x0), (y - y0) / (y1 - y0)
            artist = AxesImage(ax, extent=extent, origin='upper',
                               interpolation='nearest', zorder=0)     # rows 0..H at y 0..-H (scale_y_reverse)
            artist.set_transform(transform)
            artist.set_gid('sctidy-spatial-image')
            artist.set_data(image)
            artist.set_clip_path(ax.patch)
            ax.add_image(artist)
            face = to_rgba_array(list(data['fill']))
            face[:, 3] = np.asarray(data['alpha'], dtype=float)
            diameter = np.full(len(data), 0.75 * spot_npc)
            ax.add_collection(EllipseCollection(
                widths=diameter, heights=diameter, angles=np.zeros(len(data)), units='width',
                offsets=np.column_stack([x, y]), offset_transform=transform,
                facecolors=face, edgecolors='none', linewidths=0, zorder=self.params['zorder']))

    layer = geom_spatial(shape='o')
    layer.spot_size_npc = spot_npc               # R pointsGrob size = Radius * pt.size.factor (npc)
    layer.image_extent = (0, width, -height, 0)  # drawn (xmin, xmax, ymin, ymax) of the image
    layer.crop = crop
    layer.draw_range = draw_range                # None: the coordinate panel range
    return layer


@single_threaded
def plot_spatial(prepared, *, y_direction=None, point_size=1, point_alpha=.8,
        color_values=None, expression_range=None, expression_colors=None,
        plot_n_columns=None, title=None, image=None, image_extent=None,
        axis_labels=True, legend_position=None, figsize=None, show=True, save=None, dpi=300):
    """Draw prepared panels as R ``plot_spatial`` would, optionally saving one image.

    Metadata-coordinate fallback (R branch without a Seurat image): points in
    R's sampled order (``order = TRUE`` then stably sorts features), missing/
    blank categories and nonfinite coordinates/features dropped, categorical
    colour levels in first-appearance order with the global default categorical
    palette (``'hue'`` unless changed with ``set_default_palette``; named
    ``color_values`` may be partial, with R's warning), continuous
    colours ``viridis_pal()(256)`` or ``expression_colors`` through R's Lab
    ``colour_ramp`` (limits = data range, or ``expression_range`` with squish),
    ``geom_point(size = point_size / 5, alpha = point_alpha)`` (R's
    non-scattermore branch), ``coord_fixed() + theme_void()``, one
    ``facet_wrap(~split)`` with missing splits in a final "NA" panel, title =
    ``title`` or the column/feature. ``y_direction`` ('up' = R, 'down' reverses
    y) is required; one caller-registered RGB/RGBA ``image`` with extent
    (xmin, xmax, ymin, ymax) may be drawn under every panel (Python extension).
    Several features: one plot per feature titled by the feature, wrapped with
    ``plot_n_columns`` or ``min(4, n)`` columns (``title`` is rejected; R
    ignores it). By default, each panel keeps its R-matched legend position
    (continuous Visium features at top; categorical/fallback at right); an
    explicit ``legend_position`` moves each visible legend, while hidden guides
    remain hidden. ``show=True`` displays once; ``save`` optionally exports.

    Native image path (``prepare_spatial(..., visium=...)``): Seurat
    ``SpatialDimPlot``/``SpatialFeaturePlot`` (crop = TRUE). Spot centres are
    scaled image pixels with y reversed, the library image spans x [0, width],
    y [-height, 0]; fill = the global default categorical palette (``'hue'`` unless
    changed with ``set_default_palette``; factor: all categories; character:
    sorted present labels) or ``color_values`` resolved over the sampled
    categories, features ``SpatialColors(100)`` over the panel (min, max)
    with the legend on top. ``split_by`` gives one plot per split value in
    first-appearance order titled by the value (missing splits are not drawn),
    wrapped without a column count. With ``facet_column`` and one plot R calls
    Seurat with crop = FALSE (Seurat 6.0.1): panels follow the facet levels
    present, each spans the whole image (spots at their image-relative
    position), categories share one named palette (``color_values`` or the
    global default categorical palette over all sampled categories), features share limits
    (``expression_range`` or the sampled range) on ``viridis_pal()(256)`` or
    ``expression_colors`` with squish. With several features R passes the facet
    column as a plain ``split_by`` (crop = TRUE, first-appearance order). Leave
    ``y_direction``/``image``/``image_extent`` unset; ``point_size``,
    ``point_alpha``, ``expression_range``/``expression_colors`` (unless one
    faceted plot) and a ``title`` with ``split_by`` are rejected because R
    silently ignores them there.

    Mapped preparations use each image's direction/extent and require leaving
    y_direction/image/image_extent unset here. Each image has isolated axes;
    color scales are shared per feature across libraries and split facets.

    Parameters
    ----------
    prepared : required
        Dict returned by ``prepare_spatial``.
    y_direction : default None
        ``'up'`` (as R) or ``'down'`` (reverses y); required on the coordinate fallback path; must
        be unset for Visium and image-mapped preparations.
    point_size : default 1
        Positive point size (drawn as ``point_size / 5``); must stay at default on the Visium path.
    point_alpha : default 0.8
        Point opacity in (0, 1]; must stay at default on the Visium path.
    color_values : default None
        Categorical colours: named (possibly partial) mapping or unnamed per-level list. The global
        default categorical palette (``'hue'`` unless changed with ``set_default_palette``)
        supplies defaults and fills gaps. Rejected for feature plots.
    expression_range : default None
        Two finite increasing numbers used as continuous colour limits (values squished). Feature
        plots only; on the native Visium image path rejected unless one plot is faceted.
    expression_colors : default None
        At least two colours for the continuous gradient instead of viridis. Feature plots only; on
        the native Visium image path rejected unless one plot is faceted.
    plot_n_columns : default None
        Positive integer number of columns when several plots are wrapped; default ``min(4, n)``.
    title : default None
        String title for a single plot; rejected with several features (each is titled by its
        feature).
    image : default None
        One caller-registered RGB/RGBA array drawn under every panel on the fallback path (Python
        extension).
    image_extent : default None
        ``(xmin, xmax, ymin, ymax)`` extent of ``image``.
    axis_labels : default True
        Set to False to hide axis titles, ticks and tick labels without changing limits.
    legend_position : default None
        Preserve panel defaults (continuous Visium features: top; categorical and fallback plots:
        right). An explicit right, left, top, bottom or none applies to visible legends; hidden
        guides stay hidden.
    figsize : default None
        Optional positive finite (width, height) tuple in inches for the entire figure.
    show : default True
        Display once after any save. False returns the plot without display.
    save : default None
        Optional single image path in an existing directory, e.g. PNG, PDF or SVG.
    dpi : default 300
        Positive finite resolution for saving only.

    Returns
    -------
    plotnine ``ggplot`` for a single plot, or a plotnine composition wrapping several plots.

    Examples
    --------
    >>> from sctidy.spatial.spatial_plots import plot_spatial
    >>> fig = plot_spatial(prepared, y_direction='down', point_size=1)
    >>> fig = plot_spatial(prepared, y_direction='down', point_size=1, show=False, save='figure.png')
    """
    from sctidy.plotting._plotnine_compat import _plot_output_options
    finish = _plot_output_options(title, axis_labels, legend_position, figsize, show, save, dpi,
                                  add_title=False, allow_default_legend=True)
    if 'image_mapping' in prepared:
        return finish(_plot_images(prepared, y_direction=y_direction, image=image,
                            image_extent=image_extent, point_size=point_size,
                            point_alpha=point_alpha, color_values=color_values,
                            expression_range=expression_range, expression_colors=expression_colors,
                            plot_n_columns=plot_n_columns, title=title))
    size = _real(point_size, 'point_size', positive=True)
    alpha = _real(point_alpha, 'point_alpha', positive=True)
    if alpha > 1:
        raise ValueError('point_alpha must be in (0, 1]')
    ncol = None if plot_n_columns is None else _positive_int(plot_n_columns, 'plot_n_columns')
    if title is not None and not isinstance(title, str):
        raise ValueError('title must be a string or None')
    panels = list(prepared['panels'].values())
    continuous = panels[0]['continuous']
    if continuous and color_values is not None:
        raise ValueError('`color_values` applies only to categorical plots; use `expression_colors` '
                         'for feature plots.')
    if not continuous and (expression_range is not None or expression_colors is not None):
        raise ValueError('`expression_range` and `expression_colors` require `feature`.')
    limits = None
    if expression_range is not None:
        bounds = np.asarray(expression_range)
        if (bounds.shape != (2,) or bounds.dtype.kind not in 'iuf' or not np.isfinite(bounds).all()
                or bounds[0] >= bounds[1]):
            raise ValueError('expression_range must be two finite increasing numbers')
        limits = (float(bounds[0]), float(bounds[1]))
    gradient = None
    if expression_colors is not None:
        gradient = _colors(expression_colors, 'expression_colors')
        if len(gradient) < 2:
            raise ValueError('`expression_colors` must be NULL or at least two non-empty colors.')
    if len(panels) > 1 and title is not None:
        raise ValueError('title applies to one plot; R ignores it for several features and titles '
                         'each feature plot by its feature')
    if 'visium' in prepared:
        if y_direction is not None or image is not None or image_extent is not None:
            raise ValueError('the native image path sets orientation and image from uns["spatial"]')
        if size != 1 or alpha != .8:
            raise ValueError('point_size and point_alpha are ignored by R on the native image path; '
                             'leave them at their defaults')
        # R recurses per feature for several features, passing the facet column as split_by
        # only: those panels are ordinary crop = TRUE split plots.
        facet = 'facet_column' in prepared and len(panels) == 1
        if not facet and (limits is not None or gradient is not None):
            raise ValueError('expression_range and expression_colors are ignored by R on the native '
                             'image path unless one plot is faceted; leave them at their defaults')
        if title is not None and prepared['split_by'] is not None:
            raise ValueError('R adds the title to an undrawn patchwork filler with split_by on the '
                             'native image path (it never appears); unsupported')
        plots = [_plot_visium(prepared, panel, color_values, title if len(panels) == 1 else panel['color_name'],
                              facet=facet, limits=limits, gradient=gradient)
                 for panel in panels]
        return finish(_wrap(plots, ncol or min(4, len(plots))))
    if y_direction not in ('up', 'down'):
        raise ValueError("y_direction must be 'up' or 'down'")
    image, extent = _registered_image(image, image_extent)
    plots = [_plot_fallback(prepared, panel, size=size, alpha=alpha, color_values=color_values,
                            limits=limits, gradient=gradient, y_direction=y_direction, image=image,
                            extent=extent, title=title if len(panels) == 1 else panel['color_name'])
             for panel in panels]
    return finish(_wrap(plots, ncol or min(4, len(plots))))


def _plot_fallback(prepared, panel, *, size, alpha, color_values, limits, gradient, y_direction,
                   image, extent, title):
    from plotnine import (aes, geom_point, coord_fixed, theme_void, labs, facet_wrap,
                          scale_y_reverse, scale_color_manual)
    from mizani.bounds import censor, squish
    ggplot = _spatial_plot_class()
    data = _copy_uns(panel['df'].loc[panel['df'].selected]).sort_values('sample_order', kind='stable')
    name = panel['color_name']
    if panel['continuous'] and prepared['order']:
        data = data.sort_values('ColorValue', kind='stable')                # base::order (radix, stable)
    if not panel['continuous']:
        labels = data['ColorValue'].astype(object)
        levels = prepared.get('_shared_levels') or list(dict.fromkeys(labels))   # factor(levels = unique(x))
        data['ColorValue'] = pd.Categorical(labels, categories=levels)
        palette = _resolve_colors(color_values, levels) or category_colors(levels)
    p = ggplot(data, aes('x', 'y', color='ColorValue'))
    if image is not None:
        p += _image_layer(image, extent)
    p += geom_point(size=size / 5, alpha=alpha)
    if panel['continuous']:
        p += scale_color_r_gradientn(list(gradient or R_VIRIDIS_256), limits=limits,
                                     oob=censor if limits is None else squish, name=name)
    else:
        p += scale_color_manual(values=palette, limits=levels, name=name)
    if image is None:
        p += coord_fixed()
    if prepared['split_by'] is not None:
        split = data['Split']
        if split.isna().any() and 'nan' in split.cat.categories:
            raise ValueError('a split label "nan" cannot be told apart from the missing-value panel')
        p += facet_wrap('~Split', labeller=_split_labeller)
    if y_direction == 'down':
        p += scale_y_reverse()
    if image is not None:
        ylimits = tuple(extent[2:]) if y_direction == 'up' else tuple(extent[2:][::-1])
        p += coord_fixed(xlim=tuple(extent[:2]), ylim=ylimits, expand=False)
    p += theme_void()
    p += labs(title=title if title is not None else name)
    return p


def _plot_visium(prepared, panel, color_values, title, *, facet=False, limits=None, gradient=None):
    """Seurat 6.0.1 SpatialDimPlot / SpatialFeaturePlot, one panel per split.

    crop = TRUE unless ``facet`` (facet_column with one plot); then R calls Seurat
    with crop = FALSE: panels follow the facet levels present, the panel spans the
    whole image (x [0, width], y [-height, 0], default expansion), categories
    share one named palette, features share limits (expression_range or the
    sampled range) on viridis_pal()(256) / expression_colors with squish."""
    from mizani.bounds import squish
    from plotnine import (aes, coord_fixed, theme_gray, theme, element_blank, ggtitle,
                          scale_y_reverse, scale_fill_manual)
    info = prepared['visium']
    df = panel['df'].loc[panel['df'].selected]
    name = panel['color_name']
    cols = None
    if not panel['continuous']:                  # R resolves colours over the sampled object
        present = list(panel['df'].loc[panel['df'].sampled, 'ColorValue'].astype(object).unique())
        if panel['factor_levels'] is not None:
            category_levels = [v for v in panel['factor_levels'] if v in set(present)]
        else:
            category_levels = sorted(present)
        cols = _resolve_colors(color_values, category_levels)
        if facet and cols is None:               # setNames(default_palette(n), category_levels)
            cols = category_colors(category_levels)
    elif facet and limits is None:               # range(FetchData(sampled object)), finite values
        values = panel['df'].loc[panel['df'].sampled, 'ColorValue'].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        limits = (float(values.min()), float(values.max()))
    split = prepared['split_by']
    if split is None:
        groups = [(None, df)]
    elif facet:                                  # levels(droplevels(sampled facet factor))
        present = set(df['Split'].dropna())
        groups = [(value, df.loc[df['Split'].eq(value).to_numpy()])
                  for value in df['Split'].cat.categories if value in present]
    else:
        groups = [(value, df.loc[df[f'obs:{split}'].astype(object).eq(value).to_numpy()])
                  for value in pd.unique(df[f'obs:{split}'].astype(object).dropna())]
    if not groups:
        raise ValueError('`split_by` has no non-missing values to plot.')
    height, width = info['image'].shape[:2]
    ggplot = _spatial_plot_class()
    plots = []
    for value, data in groups:
        data = _copy_uns(data)
        if panel['continuous']:
            if facet:
                fill = _scale_fill_r_gradientn(list(gradient or R_VIRIDIS_256), limits=limits, oob=squish,
                                               name=name)
            else:
                values = data['ColorValue'].to_numpy(dtype=float)
                fill = _scale_fill_r_gradientn(_spatial_colors_100(), name=name,
                                               limits=(float(values.min()), float(values.max())))
            legend = 'top'
        else:
            labels = data['ColorValue'].astype(object)
            if panel['factor_levels'] is not None:
                levels = list(panel['factor_levels'])                       # factor: all categories
                limits_ = [v for v in levels if v in set(labels)]
            else:
                levels = limits_ = sorted(set(labels))                      # factor(): sorted labels
            palette = category_colors(levels) if cols is None else cols
            data['ColorValue'] = pd.Categorical(labels, categories=limits_)
            fill = scale_fill_manual(values={k: palette[k] for k in limits_}, limits=limits_, name=name,
                                     na_value=_R_GREY50)
            legend = 'right'
        p = ggplot(data, aes('x', 'y', fill='ColorValue'))
        p += _spot_geom(info['image'], info['radius'] * info['pt_size_factor'], crop=not facet)
        p += fill
        p += scale_y_reverse()
        # crop = FALSE: coord_fixed(xlim = c(0, width), ylim = c(0, height)) on the reversed
        # scale (ggplot2 >= 4); plotnine expresses the same panel range as ylim (height, 0).
        p += coord_fixed(xlim=(0, width), ylim=(height, 0)) if facet else coord_fixed()
        p += theme_gray()
        p += theme(axis_line=element_blank(), axis_text=element_blank(), axis_title=element_blank(),
                   axis_ticks=element_blank(), panel_background=element_blank(),
                   # R draws theme_grey's white grid under the image (invisible); matplotlib
                   # would draw it on top, so it is blanked (style only).
                   panel_grid=element_blank(), legend_position=legend)
        label = title if value is None else str(value)
        if label is not None:
            p += ggtitle(label)
        plots.append(p)
    return _wrap(plots)
