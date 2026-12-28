"""Read-only, explicit-source summaries and plotnine plots.

No symbol/species/cell-type inference, normalization, statistical inference,
or global plotting configuration. plotnine is optional
until a plot is requested. Views are read-only; backed inputs require to_memory().
"""
from collections.abc import Sequence
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core.single_cell import _validate, _ids, _select, _source
from sctidy.core._api_utils import is_name_sequence
from sctidy._utils.tidy_table import _metadata_columns as _columns
from sctidy.core._boundary import sctidy_io
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core.plot_data import _plot_data_decorator as plot_data
from sctidy._utils.checks import _real
from sctidy.core._idents import resolve_groupby

__all__ = ['summarize_expression', 'plot_embedding', 'plot_feature',
           'plot_expression_summary',
           'plot_composition']


def _start(adata):
    _validate(adata)
    if adata.isbacked:
        raise ValueError('backed input requires explicit adata.to_memory()')


def _requests(values, name):
    if not is_name_sequence(values):
        raise ValueError(f'{name} must be a nonempty sequence of unique string IDs')
    result = _ids(values, name)
    if not len(result):
        raise ValueError(f'{name} cannot be empty')
    return result


def _numeric_selected(value, label, allow_nan=True):
    """Detach only selected columns, cast BEFORE canonicalizing duplicate sums."""
    if not (isinstance(value, np.ndarray) or sparse.issparse(value)):
        raise TypeError(f'{label} must be ndarray or scipy sparse')
    if value.ndim != 2 or value.dtype.kind not in 'iuf':
        raise ValueError(f'{label} must be 2D non-bool real numeric')
    if sparse.issparse(value):
        detached = value.copy()
        detached.data = np.array(detached.data, dtype=np.float64, copy=True)
        if np.isinf(detached.data).any():
            raise ValueError(f'{label} contains Inf')
        with np.errstate(over='ignore', invalid='ignore'):
            result = sparse.csc_matrix(detached, copy=True)
            result.sum_duplicates()
            result.sort_indices()
        values = result.data
    else:
        result = np.array(value, dtype=np.float64, copy=True)
        values = result
    if np.isinf(values).any() or not allow_nan and np.isnan(values).any():
        raise ValueError(f'{label} contains Inf/overflow or nonfinite coordinates')
    return result


def _expression(adata, source, features):
    wanted = _requests(features, 'features')
    if not isinstance(source, str):
        raise ValueError("source must be explicit 'X', 'layer:<key>', or 'raw'")
    matrix, var = _source(adata, source)
    if matrix is None:
        raise ValueError('selected source matrix is absent')
    fi = _select(var.index, wanted, 'features', order='request')
    # Do not validate unselected values or densify the complete source.
    selected = matrix[:, fi]
    return _numeric_selected(selected, 'selected expression'), wanted


def _feature_display_labels(adata, source, features, feature_label):
    """Resolve display text on the selected source axis; never change identity."""
    if feature_label is None:
        return dict(zip(features, features))
    _, var = _source(adata, source)
    if not isinstance(feature_label, str) or feature_label not in var.columns:
        raise ValueError('feature_label must name an existing column on the selected source feature axis')
    values = var.loc[list(features), feature_label]
    labels = {}
    for identifier, value in zip(features, values):
        if pd.api.types.is_scalar(value) and pd.isna(value):
            labels[identifier] = identifier
        elif isinstance(value, str):
            labels[identifier] = value if value.strip() else identifier
        else:
            raise ValueError('feature_label values must be strings or missing')
    # Keep duplicate display names visibly distinguishable without merging dots.
    counts = pd.Series(list(labels.values()), dtype=object).value_counts()
    return {identifier: (f'{label} [{identifier}]' if counts[label] > 1 else label)
            for identifier, label in labels.items()}


def _column(matrix, j):
    if sparse.issparse(matrix):
        result = np.zeros(matrix.shape[0], dtype=np.float64)
        lo, hi = matrix.indptr[j:j + 2]
        result[matrix.indices[lo:hi]] = matrix.data[lo:hi]
        return result
    return matrix[:, j]


def _labels(series, allow_bool=False):
    if allow_bool and pd.api.types.is_bool_dtype(series.dtype):
        labels = series.map({True: 'True', False: 'False'}).astype(object)
        levels = list(pd.unique(labels[labels.notna()]))
    elif isinstance(series.dtype, pd.CategoricalDtype):
        levels = series.cat.categories.tolist()
        if any(not isinstance(x, str) for x in levels):
            raise ValueError('categorical labels must be strings (numeric categories are not inferred)')
        labels = series.astype(object)
    elif (pd.api.types.is_object_dtype(series.dtype) or
          isinstance(series.dtype, pd.StringDtype)):
        if any(not isinstance(x, str) for x in series[series.notna()]):
            raise ValueError('labels must be strings, not numeric or mixed objects')
        labels = series.astype(object)
        levels = list(pd.unique(labels[labels.notna()]))
    else:
        raise ValueError('group/discrete labels must be strings')
    return labels, levels


_STATISTICS = ('mean', 'median', 'sd', 'min', 'max', 'q25', 'q75', 'sum', 'pct_expressing')


def _statistics(values):
    if values is None:
        return None
    if not is_name_sequence(values):
        raise ValueError('statistics must be a sequence of: ' + ', '.join(_STATISTICS))
    names = list(values)
    if (len(set(names)) != len(names) or
            any(not isinstance(name, str) or name not in _STATISTICS for name in names)):
        raise ValueError('statistics must be unique names from: ' + ', '.join(_STATISTICS))
    return tuple(names)


def _obs_column(adata, name):
    if not isinstance(name, str) or name not in adata.obs.columns:
        raise ValueError('provide an existing explicit obs column name')
    return adata.obs[name]


@plot_data
@sctidy_io(wrap='input')
@single_threaded
def summarize_expression(data, *, source=None, features, groupby=None, groups=None,
                         expression_threshold=0.0, missing_groups='error', statistics=None,
                         sample_column=None, nonzero_only=False):
    """Seven-column group × feature table; means/percent use feature-valid cells.

    NaN is missing, implicit sparse zero is valid. Unused categories remain with
    zero support and NaN statistics. Negative thresholds are allowed: the percent
    is a threshold fraction, NOT a biological detection rate or marker test.
    Output categoricals are explicitly ordered by declared/requested order.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object``.
    source : default None
        Expression source: ``'X'``, ``'layer:<key>'`` or ``'raw'``. ``None`` picks the source
        registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``,
        else the only counts source (the object default from ``set_default_source`` chooses among
        several); it raises when there is none.
    features : required
        Non-empty sequence of unique feature IDs, matched exactly on the source feature axis.
    groupby : default None
        Existing ``obs`` column of string or string-categorical labels. ``None`` uses the active
        identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters``
        or ``run_samples_clustering``) and raises when none is recorded.
    groups : default None
        Optional non-empty sequence of unique groups to report, in the given order; unknown groups
        raise.
    expression_threshold : default 0.0
        Finite real threshold for ``pct_expressing`` (values strictly above it); negative values
        are allowed.
    missing_groups : default 'error'
        ``'error'`` raises on cells with missing group or sample labels; ``'exclude'`` drops them
        with a warning.
    statistics : default None
        Value columns in the requested order from ``'mean'``, ``'median'``, ``'sd'``, ``'min'``,
        ``'max'``, ``'q25'``, ``'q75'``, ``'sum'``, ``'pct_expressing'``; ``None`` means ``('mean',
        'pct_expressing')``.
    sample_column : default None
        Existing ``obs`` column of sample IDs; when given, rows are group x sample x feature and
        every statistic is computed within one sample.
    nonzero_only : default False
        Bool; value statistics (not ``pct_expressing``) use only non-zero valid values.

    Returns
    -------
    ``pandas.DataFrame`` with columns ``group``, ``feature``, ``n_cells``, ``n_valid``,
    ``n_missing`` and the requested ``statistics`` (``sample`` after ``group`` when
    ``sample_column`` is given; ``group``, ``sample`` and ``feature`` are ordered categoricals;
    ``attrs`` record ``source``, ``expression_threshold``, ``statistics``, ``sample_column`` and
    ``nonzero_only``). For a user call it is a ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see
    ``sctidy.core.plot_data``) drawn with ``.plot_expression_summary()``.

    Examples
    --------
    >>> from sctidy.plotting.visualization import summarize_expression
    >>> summary = summarize_expression(adata, source='layer:lognorm', features=['CD3E', 'MS4A1'], groupby='celltype')
    >>> umi = summarize_expression(adata, source='layer:counts', features=['CD3E', 'MS4A1'],
    ...                            groupby='celltype', statistics=['median', 'q25', 'q75', 'sum'],
    ...                            sample_column='sample', nonzero_only=True)
    """
    groupby = resolve_groupby(data, groupby, caller='summarize_expression')
    _start(data)
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(data, source, COUNTS)
    threshold = _real(expression_threshold, 'expression_threshold')
    if missing_groups not in ('error', 'exclude'):
        raise ValueError("missing_groups must be 'error' or 'exclude'")
    statistics = _statistics(statistics)
    if not isinstance(nonzero_only, (bool, np.bool_)):
        raise TypeError('nonzero_only must be bool')
    labels, levels = _labels(_obs_column(data, groupby))
    sample_labels = sample_levels = None
    if sample_column is not None:
        if sample_column == groupby:
            raise ValueError('sample_column must differ from groupby')
        sample_labels, sample_levels = _labels(_obs_column(data, sample_column))
    if groups is not None:
        selected_groups = _requests(groups, 'groups')
        if not selected_groups.isin(levels).all():
            raise ValueError('unknown groups')
        levels = selected_groups.tolist()
    n_missing_groups = int(labels.isna().sum())
    if n_missing_groups:
        if missing_groups == 'error':
            raise ValueError(f'{n_missing_groups} cells have missing group labels')
        warnings.warn(f'excluding {n_missing_groups} cells with missing group labels',
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if sample_labels is not None:
        n_missing_samples = int(sample_labels.isna().sum())
        if n_missing_samples:
            if missing_groups == 'error':
                raise ValueError(f'{n_missing_samples} cells have missing sample labels')
            warnings.warn(f'excluding {n_missing_samples} cells with missing sample labels',
                          UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    matrix, wanted = _expression(data, source, features)
    # Keep one position per included cell instead of a full-length mask per
    # combination. Only the single-axis summary reports unused groups.
    if sample_labels is None:
        positions = labels.groupby(labels, sort=False).indices
        empty = np.empty(0, dtype=np.intp)
        blocks = [(group, None, positions.get(group, empty)) for group in levels]
    else:
        positions = labels.groupby([labels, sample_labels], sort=False).indices
        selected = set(levels)
        blocks = [(group, sample, indices) for (group, sample), indices in positions.items()
                  if group in selected]
    names = ('mean', 'pct_expressing') if statistics is None else statistics
    # Only a per-feature n_obs vector, never an n_obs × all_features dense array.
    rows = []
    counts_warning = False
    for j, feature in enumerate(wanted):
        values = _column(matrix, j)
        if source == 'layer:counts':
            observed = values[~np.isnan(values)]
            if observed.size and (np.any(observed < 0) or
                                  not np.array_equal(observed, np.floor(observed))):
                counts_warning = True
        for group, sample, indices in blocks:
            n_cells = len(indices)
            valid = values[indices]
            valid = valid[~np.isnan(valid)]
            n_valid = len(valid)
            non_zero = valid[valid != 0] if nonzero_only else valid
            computed = []
            for name in names:
                value = np.nan
                if name == 'pct_expressing':
                    if n_valid:
                        value = 100.0 * int(np.count_nonzero(valid > threshold)) / n_valid
                elif len(non_zero):
                    with np.errstate(over='ignore', invalid='ignore'):
                        if name == 'mean':
                            value = np.sum(non_zero, dtype=np.float64) / len(non_zero)
                        elif name == 'median':
                            value = np.median(non_zero)
                        elif name == 'sd':
                            value = np.std(non_zero, ddof=1) if len(non_zero) > 1 else np.nan
                        elif name == 'min':
                            value = np.min(non_zero)
                        elif name == 'max':
                            value = np.max(non_zero)
                        elif name == 'q25':
                            value = np.quantile(non_zero, 0.25)
                        elif name == 'q75':
                            value = np.quantile(non_zero, 0.75)
                        elif name == 'sum':
                            value = np.sum(non_zero, dtype=np.float64)
                if name != 'pct_expressing' and np.isinf(value):
                    raise ValueError(f'float64 expression {name} overflow or is non-finite; '
                                     'rescale the source explicitly')
                computed.append(value)
            if sample_labels is not None:
                rows.append((group, sample, feature, n_cells, n_valid, n_cells - n_valid,
                             *computed))
            else:
                rows.append((group, feature, n_cells, n_valid, n_cells - n_valid, *computed))
    if counts_warning:
        warnings.warn("source 'layer:counts' holds negative or non-integer values; it may already "
                      'be normalised or log-transformed', UserWarning,
                      skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    columns = ['group'] + (['sample'] if sample_labels is not None else []) + [
        'feature', 'n_cells', 'n_valid', 'n_missing', *names]
    result = pd.DataFrame(rows, columns=columns)
    result['group'] = pd.Categorical(result['group'], categories=levels, ordered=True)
    if sample_labels is not None:
        result['sample'] = pd.Categorical(result['sample'], categories=sample_levels,
                                          ordered=True)
    result['feature'] = pd.Categorical(result['feature'], categories=wanted, ordered=True)
    # Group-major long table, stable request order, including unused categories.
    keys = ['group'] + (['sample'] if sample_labels is not None else []) + ['feature']
    result = result.sort_values(keys).reset_index(drop=True)
    result.attrs.update(source=source, expression_threshold=threshold, statistics=names,
                        sample_column=sample_column, nonzero_only=bool(nonzero_only))
    return result


def _coordinates(adata, reduction, components):
    from sctidy.core._api_utils import resolve_reduction
    key = resolve_reduction(adata, reduction)
    if (isinstance(components, (str, bytes)) or
            not isinstance(components, (Sequence, np.ndarray)) or len(components) != 2 or
            any(isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer))
                for c in components) or components[0] == components[1]):
        raise ValueError('components must be two distinct 0-based non-bool integers')
    value = adata.obsm[key]
    if isinstance(value, pd.DataFrame):
        _columns(value)
        if 'obs_id' in value.columns or not value.index.equals(adata.obs_names):
            raise ValueError('embedding DataFrame requires aligned index and no obs_id column')
        if any(c < 0 or c >= value.shape[1] for c in components):
            raise ValueError('components out of range')
        selected = value.iloc[:, list(components)].to_numpy()
    elif isinstance(value, np.ndarray) or sparse.issparse(value):
        if value.ndim != 2 or any(c < 0 or c >= value.shape[1] for c in components):
            raise ValueError('components out of range or embedding not 2D')
        selected = value[:, list(components)]
    else:
        raise TypeError('embedding must be ndarray, sparse, or aligned DataFrame')
    selected = _numeric_selected(selected, 'embedding coordinates', allow_nan=False)
    return selected.toarray() if sparse.issparse(selected) else selected


_NA_COLOR_UNSET = object()


def _mpl(ax, *, cmap=None, na_color=_NA_COLOR_UNSET):
    # Import lazily. No backend, style, rcParams, or seaborn operations.
    import matplotlib as mpl
    from matplotlib.axes import Axes
    from matplotlib import colors
    if ax is not None and not isinstance(ax, Axes):
        raise TypeError('ax must be a matplotlib.axes.Axes')
    color_map = mpl.colormaps.get_cmap(cmap) if cmap is not None else None
    if na_color is not _NA_COLOR_UNSET:
        if na_color is None:
            raise ValueError('na_color must be a valid Matplotlib color, not None')
        colors.to_rgba(na_color)
    return mpl, color_map


def _point_style(point_size, point_alpha):
    size = _real(point_size, 'point_size', positive=True)
    alpha = _real(point_alpha, 'point_alpha')
    if not 0 <= alpha <= 1:
        raise ValueError('point_alpha must be in [0, 1]')
    return size, alpha


def _plot_points(coords, values, *, reduction, components, label, colors, cmap, limits, na_color,
                 size, alpha, heading, ax, options):
    """Draw every cell once, in obs order: a ggplot, or ``ax`` itself when one is supplied.

    ``values`` is None (one colour), labels keyed by ``colors``, or floats with NaN.
    """
    title, axis_labels, legend_position, figsize, show, save, dpi = options
    axis_names = [f'{reduction}_{c + 1}' for c in components]
    continuous = values is not None and colors is None
    if continuous and np.isnan(values).all():
        values, continuous, uniform = None, False, na_color      # no colorbar without values
    else:
        uniform = '#1f77b4'
    if continuous and limits is None:
        from matplotlib.transforms import nonsingular
        # A constant feature gets a finite range around its value.
        limits = nonsingular(np.nanmin(values), np.nanmax(values), expander=0.1)
    if ax is not None:
        from sctidy.plotting._plot_common import _plot_output
        with _plot_output(title, axis_labels, legend_position, figsize, show, save, dpi) as finish:
            _points_on_axes(ax, coords, values, label=label, colors=colors, cmap=cmap,
                            limits=limits, na_color=na_color, uniform=uniform, size=size,
                            alpha=alpha, position=legend_position)
            ax.set(xlabel=axis_names[0], ylabel=axis_names[1])
            if heading is not None:
                ax.set_title(heading)
            return finish(ax)

    from sctidy.plotting._plotnine_compat import _plot_output_options, theme_sctidy
    finish = _plot_output_options(title, axis_labels, legend_position, figsize, show, save, dpi,
                                  add_title=True, create_parents=True)
    from plotnine import (aes, geom_point, ggplot, guide_legend, guides, labs,
                          scale_color_gradientn, scale_color_manual, theme)
    from sctidy.plotting._patch_geoms import hex_color, marker
    frame = pd.DataFrame(dict(x=coords[:, 0], y=coords[:, 1]))
    style = dict(marker(size, 1.5), alpha=alpha)
    plot = ggplot(frame, aes('x', 'y'))
    if values is None:
        plot = plot + geom_point(color=hex_color(uniform), **style)
    elif continuous:
        from mizani.bounds import squish
        frame['value'] = values
        plot = (plot + geom_point(aes(color='value'), **style)
                + scale_color_gradientn([hex_color(c) for c in cmap(np.linspace(0, 1, 256))],
                                        limits=tuple(map(float, limits)), oob=squish,
                                        na_value=hex_color(na_color), name=label))
    else:
        frame['label'] = pd.Categorical(values, categories=list(colors))
        # One group keeps obs order; otherwise later categories would cover earlier ones.
        plot = (plot + geom_point(aes(color='label', group=1), **style)
                + scale_color_manual({k: hex_color(c) for k, c in colors.items()},
                                     limits=list(colors), name=label)
                + guides(color=guide_legend(override_aes=dict(marker(49), alpha=1))))
    plot = (plot + labs(x=axis_names[0], y=axis_names[1], title=heading)
            + theme_sctidy() + theme(figure_size=(6.4, 4.8)))
    return finish(plot)


def _points_on_axes(ax, coords, values, *, label, colors, cmap, limits, na_color, uniform, size,
                    alpha, position):
    """The points of ``_plot_points`` on a caller's Matplotlib Axes."""
    style = dict(s=size, alpha=alpha)
    if values is None:
        ax.scatter(coords[:, 0], coords[:, 1], color=uniform, **style)
    elif colors is None:
        from matplotlib.colors import Normalize
        cmap = cmap.copy()
        cmap.set_bad(na_color)
        artist = ax.scatter(coords[:, 0], coords[:, 1], c=np.ma.masked_invalid(values), cmap=cmap,
                            norm=Normalize(*limits, clip=True), plotnonfinite=True, **style)
        if position != 'none':
            ax.figure.colorbar(artist, ax=ax, label=label, location=position)
    else:
        from matplotlib.colors import to_rgba
        from matplotlib.lines import Line2D
        rgba = np.asarray([to_rgba(colors[v]) for v in values]).reshape(-1, 4)
        ax.scatter(coords[:, 0], coords[:, 1], c=rgba, **style)
        if colors and position != 'none':
            loc, anchor = {
                'right': ('center left', (1.02, .5)),
                'left': ('center right', (-.15, .5)),
                'top': ('lower center', (.5, 1.1)),
                'bottom': ('upper center', (.5, -.15)),
            }[position]
            ax.legend(handles=[Line2D([], [], marker='o', linestyle='', color=c, label=k)
                               for k, c in colors.items()],
                      title=label, frameon=False, loc=loc, bbox_to_anchor=anchor)


@sctidy_io(wrap='input')
@single_threaded
def plot_embedding(data, *, reduction='umap', color=None, components=(0, 1), palette=None,
                   na_color='#bdbdbd', point_size=8.0, point_alpha=0.8, ax=None,
                   color_values=None, title=None, axis_labels=True, legend_position='right',
                   figsize=None, show=True, save=None, dpi=300):
    """Plot selected explicit coordinates; color is only an obs column, never a gene.

    Bool columns are discrete 'True'/'False'; categorical levels must be strings.
    Legends contain observed categories in declaration order, then unique NA label.
    Discrete colours default to the global default categorical palette (``'hue'``
    unless changed with ``set_default_palette``); palette dicts must match observed labels
    exactly and uns palettes are never used.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object``.
    reduction : default 'umap'
        Embedding name resolved in ``obsm`` (``'umap'`` reads ``obsm['X_umap']``; ndarray, sparse
        or index-aligned DataFrame).
    color : default None
        Optional existing ``obs`` column; ``None`` draws uniform points.
    components : default (0, 1)
        Two distinct zero-based integer components.
    palette : default None
        Dict whose keys exactly match the observed discrete labels; only for discrete ``color``
        (default: the global default categorical palette, ``'hue'`` unless changed with
        ``set_default_palette``; ``uns`` palettes are never used).
    na_color : default '#bdbdbd'
        Valid Matplotlib colour for missing values.
    point_size : default 8.0
        Positive finite marker size.
    point_alpha : default 0.8
        Point alpha in [0, 1].
    ax : default None
        Optional Matplotlib ``Axes`` to draw on. A ggplot cannot draw into existing Axes, so the
        same points are then drawn with Matplotlib and this ``Axes`` is returned.
    color_values : default None
        Partial observed-label mapping (the global default categorical palette fills gaps,
        ``'hue'`` unless changed with ``set_default_palette``) or one color per observed category
        in order. Excludes palette and continuous data.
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
    plotnine ``ggplot`` that accepts ``+ theme(...)``; the supplied ``Axes`` when ``ax`` is given.

    Examples
    --------
    >>> from sctidy.plotting.visualization import plot_embedding
    >>> fig = plot_embedding(adata, reduction='umap', color='celltype')
    >>> result = plot_embedding(adata, color='celltype', show=False, save='plot_embedding.png')
    >>> result = obj.plot_embedding(color='celltype')
    """
    _start(data)
    coords = _coordinates(data, reduction, components)
    size, alpha = _point_style(point_size, point_alpha)
    mpl, cmap = _mpl(ax, cmap='viridis', na_color=na_color)
    series = _obs_column(data, color) if color is not None else None
    continuous = (series is not None and pd.api.types.is_numeric_dtype(series.dtype)
                  and not pd.api.types.is_bool_dtype(series.dtype)
                  and not isinstance(series.dtype, pd.CategoricalDtype))
    values = labels = levels = colors = None
    if continuous:
        if pd.api.types.is_complex_dtype(series.dtype):
            raise ValueError('continuous colors must be real')
        values = series.to_numpy(dtype=np.float64, na_value=np.nan)
        if np.isinf(values).any():
            raise ValueError('continuous color contains Inf')
    elif series is not None:
        labels, declared = _labels(series, allow_bool=True)
        levels = [v for v in declared if labels.eq(v).any()]
        if palette is not None:
            if not isinstance(palette, dict) or set(palette) != set(levels):
                raise ValueError('palette must be a dict matching observed labels exactly')
            for v in palette.values():
                mpl.colors.to_rgba(v)
            colors = {v: palette[v] for v in levels}
        else:
            from sctidy.plotting.palettes import category_colors
            colors = category_colors(levels)
    if (continuous or series is None) and palette is not None:
        raise ValueError('palette is only supported for discrete obs color')
    if color_values is not None:
        if palette is not None or colors is None:
            raise ValueError('color_values requires discrete color and excludes palette')
        from sctidy.plotting._plot_common import _discrete_colors
        _discrete_colors(colors, color_values)
    if labels is not None:
        values = labels.astype(object).to_numpy(copy=True)
        missing = labels.isna().to_numpy()
        if missing.any():
            missing_label = 'Missing'
            if missing_label in levels:
                missing_label = '<NA>'
            while missing_label in levels:
                missing_label = f'{missing_label} (NA)'
            values[missing] = missing_label
            colors[missing_label] = na_color
    return _plot_points(coords, values, reduction=reduction, components=components, label=color,
                        colors=colors, cmap=cmap, limits=None, na_color=na_color, size=size,
                        alpha=alpha, heading=None, ax=ax,
                        options=(title, axis_labels, legend_position, figsize, show, save, dpi))


@sctidy_io(wrap='input')
@single_threaded
def plot_feature(data, *, reduction='umap', source=None, feature, components=(0, 1), cmap='viridis',
                 na_color='#bdbdbd', point_size=8.0, point_alpha=0.8, ax=None,
                 feature_label=None,
                 expression_colors=None, expression_range=None, title=None, axis_labels=True,
                 legend_position='right', figsize=None, show=True, save=None, dpi=300):
    """One exact feature, unchanged values including negatives/zero and gray NaN.

    No sorting/subsampling/log/scale/clipping. All-NaN plots omit the colorbar.
    feature_label optionally selects a display column on the source feature axis;
    missing/blank text falls back to the original ID. Matching always uses IDs.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object``.
    reduction : default 'umap'
        Embedding name resolved in ``obsm`` (``'umap'`` reads ``obsm['X_umap']``).
    source : default None
        Explicit expression source: ``'X'``, ``'layer:<key>'`` or ``'raw'``. ``None`` picks the one
        source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
        (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose
        ``data`` layer reproduces LogNormalize); among several the object default
        (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
    feature : required
        Non-empty exact feature ID.
    components : default (0, 1)
        Two distinct zero-based integer components.
    cmap : default 'viridis'
        Matplotlib colormap name or ``Colormap``.
    na_color : default '#bdbdbd'
        Valid Matplotlib colour for missing values.
    point_size : default 8.0
        Positive finite marker size.
    point_alpha : default 0.8
        Point alpha in [0, 1].
    ax : default None
        Optional Matplotlib ``Axes`` to draw on. A ggplot cannot draw into existing Axes, so the
        same points are then drawn with Matplotlib and this ``Axes`` is returned.
    feature_label : default None
        Optional column on the source feature axis used for display text only; missing or blank
        values fall back to the ID.
    expression_colors : default None
        Colormap name, object or at least two colors. Overrides cmap.
    expression_range : default None
        Finite increasing (low, high) tuple for display clipping only.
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
    plotnine ``ggplot`` that accepts ``+ theme(...)``; the supplied ``Axes`` when ``ax`` is given.

    Examples
    --------
    >>> from sctidy.plotting.visualization import plot_feature
    >>> fig = plot_feature(adata, reduction='umap', source='layer:lognorm', feature='CD3E')
    >>> result = plot_feature(adata, source='X', feature='CD3E', show=False, save='plot_feature.png')
    >>> result = obj.plot_feature(source='X', feature='CD3E')
    """
    _start(data)
    if not isinstance(feature, str) or not feature.strip():
        raise ValueError('feature must be a nonempty exact feature ID string')
    from sctidy.core._sources import LOG1P, resolve_source
    source = resolve_source(data, source, LOG1P)
    matrix, _ = _expression(data, source, [feature])
    display = _feature_display_labels(data, source, [feature], feature_label)[feature]
    values = _column(matrix, 0)
    coords = _coordinates(data, reduction, components)
    size, alpha = _point_style(point_size, point_alpha)
    from sctidy.plotting._plot_common import _expression_style
    cmap, norm = _expression_style(cmap, expression_colors, expression_range)
    _, color_map = _mpl(ax, cmap=cmap, na_color=na_color)
    if color_map is None:
        raise ValueError('cmap must name a colormap or be a Colormap')
    return _plot_points(coords, values, reduction=reduction, components=components,
                        label=f'{display} ({source})', colors=None, cmap=color_map,
                        limits=None if norm is None else (norm.vmin, norm.vmax),
                        na_color=na_color, size=size, alpha=alpha, heading=display, ax=ax,
                        options=(title, axis_labels, legend_position, figsize, show, save, dpi))


@single_threaded
def plot_expression_summary(summary, *, feature, groupby=None):
    """Plot one feature from an existing summarize_expression result.

    No expression matrix access or statistical calculation is performed here.

    Parameters
    ----------
    summary : required
        DataFrame with at least ``group``, ``feature``, ``mean`` and ``pct_expressing``, with
        unique non-missing groups per feature.
    feature : required
        Feature present in ``summary``.
    groupby : default None
        Optional string used only as the x-axis label (default ``'Group'``).

    Returns
    -------
    plotnine ``ggplot``.

    Examples
    --------
    >>> from sctidy.plotting.visualization import summarize_expression, plot_expression_summary
    >>> summary = summarize_expression(adata, source='layer:lognorm', features=['CD3E', 'MS4A1'], groupby='celltype')
    >>> fig = plot_expression_summary(summary, feature='CD3E', groupby='celltype')
    """
    required = {'group', 'feature', 'mean', 'pct_expressing'}
    if not isinstance(summary, pd.DataFrame) or not required.issubset(summary.columns):
        raise ValueError(f'summary must contain columns {sorted(required)}')
    if not isinstance(feature, str) or feature not in summary['feature'].astype(object).tolist():
        raise ValueError('feature must identify a feature present in summary')
    selected = summary.loc[summary['feature'].astype(object) == feature,
                           ['group', 'mean', 'pct_expressing']].copy()
    if selected.empty or selected['group'].isna().any() or selected['group'].duplicated().any():
        raise ValueError('summary must have nonempty rows and unique, nonmissing groups per feature')
    if groupby is not None and not isinstance(groupby, str):
        raise ValueError('groupby must be a string or None')

    from plotnine import aes, geom_point, ggplot, labs, scale_size_continuous, theme_minimal

    selected = selected.rename(columns={'group': 'group_label', 'mean': 'mean_expression'})
    return (ggplot(selected, aes(x='group_label', y='mean_expression',
                                size='pct_expressing', color='mean_expression'))
            + geom_point()
            + scale_size_continuous(name='Above threshold (%)', range=(1, 10))
            + labs(x=groupby or 'Group', y='Mean expression', color='Mean expression',
                   title=feature, caption=f"Source: {summary.attrs.get('source', 'unspecified')}")
            + theme_minimal())


@single_threaded
def plot_composition(summary, *, sample_order=None, group_order=None,
                     color_values=None, title=None, legend_position='right',
        axis_labels=True, figsize=None, show=True, save=None, dpi=300):
    """Plot an existing ``summarize_composition`` table as stacked proportions.

    This function consumes the table as-is: it does not access AnnData, recount
    cells, or renormalize selected groups. Empty samples remain on the x-axis;
    their NaN proportions produce no artificial bar. Unlike the R wrapper that
    recalculates percentages from cells, a selected subset may therefore sum to
    less than one by design.

    Parameters
    ----------
    summary : required
        DataFrame with ``sample_id``, ``group`` (non-empty strings, unique pairs) and
        ``proportion`` (real, NaN or in [0, 1]).
    sample_order : default None
        Optional order containing exactly all observed sample labels.
    group_order : default None
        Optional order containing exactly all observed group labels.
    color_values : default None
        Optional dict of valid colours keyed by exactly all group labels.
    title : default None
        Optional plot title.
    legend_position : default 'right'
        One of ``'right'``, ``'left'``, ``'top'``, ``'bottom'``, ``'none'``.
    axis_labels : default True
        Set to False to hide axis titles, ticks and tick labels without changing limits.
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
    plotnine ``ggplot``.

    Examples
    --------
    >>> from sctidy.plotting.visualization import plot_composition
    >>> fig = plot_composition(composition, title='Cell-type composition')
    >>> fig = plot_composition(composition, title='Cell-type composition', show=False, save='figure.png')
    """
    from sctidy.plotting._plotnine_compat import _plot_output_options
    finish = _plot_output_options(title, axis_labels, legend_position, figsize, show, save, dpi,
                                  add_title=False)
    required = {'sample_id', 'group', 'proportion'}
    if not isinstance(summary, pd.DataFrame) or not required.issubset(summary.columns):
        raise ValueError(f'summary must contain columns {sorted(required)}')
    frame = summary.loc[:, ['sample_id', 'group', 'proportion']].copy()
    if frame[['sample_id', 'group']].isna().any().any():
        raise ValueError('summary sample_id and group labels must be nonmissing')
    for column in ('sample_id', 'group'):
        labels = frame[column].astype(object)
        if any(not isinstance(value, str) or not value.strip() for value in labels):
            raise ValueError(f'{column} labels must be nonempty strings')
    if frame.duplicated(['sample_id', 'group']).any():
        raise ValueError('summary must have unique sample_id × group rows')
    if not pd.api.types.is_numeric_dtype(frame['proportion'].dtype) or pd.api.types.is_bool_dtype(frame['proportion'].dtype):
        raise ValueError('proportion must use a real numeric dtype, not bool or text')
    proportions = pd.to_numeric(frame['proportion'], errors='coerce')
    invalid = proportions.notna() & (~np.isfinite(proportions) |
                                      (proportions < 0) | (proportions > 1))
    if invalid.any():
        raise ValueError('proportion must be NaN or finite in [0, 1]')
    frame['proportion'] = proportions.astype(float)

    def levels(values, column, argument):
        observed = list(pd.unique(frame[column]))
        if values is None:
            return observed
        if isinstance(values, (str, bytes)):
            raise ValueError(f'{argument} must be a sequence of unique labels')
        declared = list(values)
        if (any(not isinstance(x, str) or not x.strip() for x in declared)
                or len(declared) != len(set(declared))):
            raise ValueError(f'{argument} must contain unique nonempty string labels')
        if set(declared) != set(observed):
            raise ValueError(f'{argument} must contain exactly all observed labels')
        return declared

    sample_levels = levels(sample_order, 'sample_id', 'sample_order')
    group_levels = levels(group_order, 'group', 'group_order')
    if not sample_levels or not group_levels:
        raise ValueError('summary must contain at least one sample and group label')
    if legend_position not in ('right', 'left', 'top', 'bottom', 'none'):
        raise ValueError("legend_position must be 'right', 'left', 'top', 'bottom', or 'none'")

    from matplotlib import colors as mpl_colors
    from plotnine import (aes, geom_col, ggplot, labs, scale_fill_manual,
                          scale_y_continuous, theme, theme_minimal)

    if color_values is not None:
        if not isinstance(color_values, dict) or set(color_values) != set(group_levels):
            raise ValueError('color_values must be a dict matching all group labels exactly')
        for value in color_values.values():
            try:
                mpl_colors.to_rgba(value)
            except (TypeError, ValueError) as exc:
                raise ValueError('color_values contains an invalid color') from exc
        palette = {label: color_values[label] for label in group_levels}
    else:
        palette = None

    frame['sample_id'] = pd.Categorical(frame['sample_id'], categories=sample_levels,
                                        ordered=True)
    frame['group'] = pd.Categorical(frame['group'], categories=group_levels,
                                    ordered=True)
    plot = (ggplot(frame, aes(x='sample_id', y='proportion', fill='group'))
            + geom_col(position='stack', na_rm=True)
            + scale_y_continuous(limits=(0, 1), breaks=np.linspace(0, 1, 6))
            + labs(x='Sample', y='Proportion', title=title)
            + theme_minimal()
            + theme(legend_position=legend_position))
    if palette is None:
        from sctidy.plotting.palettes import category_colors
        palette = category_colors(group_levels)
    plot = plot + scale_fill_manual(values=palette, drop=False)
    return finish(plot)



