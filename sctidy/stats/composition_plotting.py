"""Cell-composition percentage plot from explicit cell metadata.

Python port of r_scripts/plot_cell_type_percentage.R
(plot_cell_type_percentage); plot data and specification are checked
against ggplot2::ggplot_build() in tests/stats/test_cell_type_percentage_r_oracle.py.
"""
import warnings

import numpy as np
import pandas as pd
from sctidy.plotting.embedding_plotting import _colors, _facet_values
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core.plot_data import _plot_data_decorator as plot_data

# ggplot2 .pt: text size in mm -> points.
_PT = 72.27 / 25.4


def _missing(v):
    return v is None or (not isinstance(v, str) and bool(pd.isna(v)))


def _level_vector(value, name):
    # R level_vector(): NULL or a non-empty character vector, unique, non-missing, non-empty.
    if value is None:
        return None
    if isinstance(value, str):
        value = [value]
    value = list(value)
    if (not value or not all(isinstance(v, str) for v in value) or any(v == '' for v in value)
            or len(set(value)) != len(value)):
        raise ValueError(f'{name} must be NULL or a non-empty character vector with unique, non-missing values.')
    return value


def _levels(order, observed):
    # R c(intersect(order, observed), setdiff(observed, order)); unobserved names are ignored.
    if order is None:
        return list(observed)
    seen = set(observed)
    return [x for x in order if x in seen] + [x for x in observed if x not in set(order)]


@plot_data
@sctidy_io
@single_threaded
def prepare_cell_type_percentage(metadata, groupby='sample_id', cell_type_column='celltype', *,
                                        group_order=None, cell_type_order=None, facet_column=None):
    """Group x cell-type counts/percentages (R plot_data); no plotting or file writes.

    Labels are compared as strings (R as.character). Missing or empty ('')
    labels raise; whitespace-only labels are valid categories, as in R.
    Levels are first-appearance order with ``group_order``/``cell_type_order``
    moved to the front; requested names that are not observed are ignored (R
    intersect/setdiff). Rows follow R's tidyr::complete() order: groups and
    cell types sorted by code point (C-locale byte order); with
    ``facet_column`` rows are grouped by facet level and only groups observed
    in that facet are completed. ``percentage`` is ``100 * n / sum(n)`` within
    group (or facet x group). Returns a dict with 'table', 'group_levels',
    'cell_type_levels' (and 'facet_column', 'facet_levels' when faceted).

    Parameters
    ----------
    metadata : required
        Cell metadata DataFrame with unique column names.
    groupby : default 'sample_id'
        Non-empty name of the grouping column (bars).
    cell_type_column : default 'celltype'
        Non-empty name of the cell-type column (stack categories).
    group_order : default None
        Optional non-empty unique string(s) moved to the front of the group levels (otherwise
        first-appearance order); unobserved names are ignored.
    cell_type_order : default None
        Same as ``group_order``, for cell-type levels.
    facet_column : default None
        Optional existing column of non-missing, non-blank labels used as facets; levels follow
        category order for categoricals, otherwise first appearance.

    Returns
    -------
    ``dict`` with ``'table'``, ``'group_levels'`` and ``'cell_type_levels'`` (plus
    ``'facet_column'`` and ``'facet_levels'`` when faceted). For a user call it is a
    ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see ``sctidy.core.plot_data``) with its plot
    functions as methods.

    Examples
    --------
    >>> from sctidy.stats.composition_plotting import prepare_cell_type_percentage
    >>> prepared = prepare_cell_type_percentage(adata.obs, groupby='sample', cell_type_column='celltype')
    """
    if not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique:
        raise TypeError('metadata must be a DataFrame')
    for name, col in (('group_by', groupby), ('cell_type_column', cell_type_column)):
        if not isinstance(col, str) or col == '':
            raise ValueError(f'{name} must be one non-missing character value.')
    group_order = _level_vector(group_order, 'group_order')
    cell_type_order = _level_vector(cell_type_order, 'cell_type_order')
    absent = [c for c in (groupby, cell_type_column) if c not in metadata.columns]
    if absent:
        raise ValueError('Metadata column(s) not found: ' + ', '.join(dict.fromkeys(absent)))
    if facet_column is not None:
        facet_labels, facets = _facet_values(metadata, facet_column)
    columns = {}
    invalid = []
    for key, col in (('group', groupby), ('cell_category', cell_type_column)):
        raw = metadata[col].astype(object).to_numpy()
        bad = np.array([_missing(v) for v in raw], dtype=bool)
        labels = np.array([str(v) for v in raw], dtype=object)
        if bad.any() or (labels == '').any():
            invalid.append(col)
        columns[key] = labels
    if invalid:
        raise ValueError('Metadata column(s) contain missing or empty values: ' + ', '.join(invalid))
    frame = pd.DataFrame(columns)
    groups = _levels(group_order, list(dict.fromkeys(frame.group)))
    types = _levels(cell_type_order, list(dict.fromkeys(frame.cell_category)))
    if facet_column is None:
        counts = _complete(frame, sorted(groups), sorted(types))
    else:
        frame['plot_facet'] = facet_labels.to_numpy()
        parts = []
        for facet in facets:
            sub = frame.loc[frame['plot_facet'].eq(facet)]
            part = _complete(sub, sorted(set(sub.group)), sorted(types))
            part.insert(0, 'plot_facet', facet)
            parts.append(part)
        counts = pd.concat(parts, ignore_index=True)
        counts['plot_facet'] = pd.Categorical(counts['plot_facet'], categories=facets, ordered=True)
    keys = ['plot_facet', 'group'] if facet_column is not None else ['group']
    total = counts.groupby(keys, sort=False, observed=True)['n'].transform('sum').to_numpy(dtype=float)
    counts['percentage'] = 100 * counts['n'].to_numpy(dtype=float) / total     # R: 100 * n / sum(n)
    counts['group'] = pd.Categorical(counts.group, categories=groups, ordered=True)
    counts['cell_category'] = pd.Categorical(counts.cell_category, categories=types, ordered=True)
    out = {'table': counts, 'group_levels': groups, 'cell_type_levels': types}
    if facet_column is not None:
        out.update(facet_column=facet_column, facet_levels=list(facets))
    return out


def _complete(frame, groups, types):
    index = pd.MultiIndex.from_product([groups, types], names=['group', 'cell_category'])
    n = frame.groupby(['group', 'cell_category']).size().reindex(index, fill_value=0)
    return n.astype(int).rename('n').reset_index()


def _resolve_colors(color_values, levels):
    """R .resolve_cell_type_colors(): full level -> colour dict.

    None -> the global default categorical palette over all levels. A dict (named R
    vector) overrides matching levels and keeps the global default colours for the rest
    (unmatched names warn; no match raises). A sequence (unnamed vector) must
    hold at least one colour per level; the first len(levels) are used.
    Colour validity uses matplotlib's colour parser (R col2rgb names that
    matplotlib cannot draw, e.g. 'grey50', are rejected).
    """
    from sctidy.plotting.palettes import category_colors
    defaults = category_colors(levels)
    if color_values is None:
        return defaults
    if isinstance(color_values, pd.Series):
        color_values = color_values.to_dict()
    named = isinstance(color_values, dict)
    if isinstance(color_values, str):
        values = [color_values]
    else:
        values = list(color_values.values()) if named else list(color_values)
    if not values or not all(isinstance(v, str) for v in values):
        raise ValueError('`color_values` must be NULL or a non-empty character vector.')
    if any(v == '' for v in values):
        raise ValueError('`color_values` must not contain missing or empty color values.')
    try:
        _colors(values)
    except ValueError:
        from matplotlib.colors import is_color_like
        raise ValueError('`color_values` contains invalid colors: '
                         + ', '.join(v for v in values if not is_color_like(v))) from None
    if named:
        names = list(color_values)
        if not all(isinstance(k, str) and k != '' for k in names):
            raise ValueError('`color_values` names must be unique, non-empty, and non-missing.')
        if not levels:
            raise ValueError('No plotted categories are available for named `color_values`.')
        matched = [k for k in names if k in defaults]
        unmatched = [k for k in names if k not in defaults]
        if not matched:
            raise ValueError('No names in `color_values` match plotted categories. Unmatched names: '
                             + ', '.join(unmatched) + '. Plotted categories: ' + ', '.join(levels) + '.')
        if unmatched:
            warnings.warn('`color_values` has names not present in plotted categories: ' + ', '.join(unmatched)
                          + '. Plotted categories: ' + ', '.join(levels)
                          + '. Categories without an explicit color will use default colors.', UserWarning,
                          skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        defaults.update({k: color_values[k] for k in matched})
        return defaults
    if len(values) < len(levels):
        raise ValueError('`color_values` must contain at least one color per plotted category ('
                         f'{len(levels)} needed, {len(values)} supplied).')
    return dict(zip(levels, values[:len(levels)]))


def _boundaries(frame, faceted, groups, bar_width):
    """R line_data: per-bar cumulative boundaries joined across adjacent groups."""
    keys = ['plot_facet'] if faceted else []
    pos = {g: i + 1 for i, g in enumerate(groups)}
    data = frame.sort_values(keys + ['group', 'cell_category'], kind='stable').copy()
    # R cumsum() accumulates in long double; the y < 100 filter depends on it.
    cum = np.empty(len(data))
    for _, idx in data.groupby(keys + ['group'], sort=False, observed=True).indices.items():
        cum[idx] = np.cumsum(data.percentage.to_numpy()[idx].astype(np.longdouble)).astype(float)
    data['y'] = cum
    data['x'] = data.group.map(pos).astype(float) + bar_width / 2
    data = data.sort_values(keys + ['cell_category', 'group'], kind='stable')
    by = data.groupby(keys + ['cell_category'], sort=False, observed=True)
    data['xend'] = by.group.shift(-1).map(pos).astype(float) - bar_width / 2
    data['yend'] = by.y.shift(-1)
    data = data.loc[data.xend.notna() & (data.y < 100)]
    return data[keys + ['group', 'cell_category', 'x', 'xend', 'y', 'yend']].reset_index(drop=True)


@single_threaded
def plot_cell_type_percentage(prepared, *, color_values=None, show_value=True, show_line=True,
                                     bar_width=.6, legend_position='right', title=None,
                                     y_axis_title_size=13, y_axis_text_size=11.7, x_axis_text_size=12,
                                     x_axis_text_angle=30, value_size=3,
        axis_labels=True, figsize=None, show=True, save=None, dpi=300):
    """Stacked percentage bars (R plot_cell_type_percentage plot part).

    Layers follow R: geom_col (black outline, position_stack(reverse=True)),
    optional boundary segments (linewidth 0.4) when show_line and more than one
    group, optional labels ``'%.1f%% (n=%d)'`` (faceted: newline before
    ``(n=``) for percentage > 0 at the stack centre, size 3 mm. Fill is
    scale_fill_manual over all cell-type levels (R colour resolution, default
    the global default categorical palette), legend 'Cell Type' reversed; y is 0-100 with 25% breaks,
    '%' labels and no expansion. Displays the ggplot by default and saves only on request.

    Unlike R, a stack whose long-double cumulative sum ends a hair above 100
    is squished to 100 instead of being censored (R drops that bar segment).

    Parameters
    ----------
    prepared : required
        Dict returned by ``prepare_cell_type_percentage``.
    color_values : default None
        ``None`` (the global default categorical palette over all cell types, ``'hue'`` unless
        changed with ``set_default_palette``), a dict overriding matching cell types (unmatched
        names warn; no match raises), or a sequence with at least one colour per cell type (the
        first ones are used). Colours must be valid matplotlib colours.
    show_value : default True
        Bool; draw percentage and count labels.
    show_line : default True
        Bool; draw boundary segments between adjacent bars (only when there is more than one
        group).
    bar_width : default 0.6
        Finite bar width in (0, 1].
    legend_position : default 'right'
        One of ``'right'``, ``'left'``, ``'top'``, ``'bottom'``, ``'none'``.
    title : default None
        Optional plot title string.
    y_axis_title_size : default 13
        Positive font size (points) of the y-axis title.
    y_axis_text_size : default 11.7
        Positive font size (points) of the y-axis percentage labels.
    x_axis_text_size : default 12
        Positive font size (points) of the x-axis group labels.
    x_axis_text_angle : default 30
        Finite rotation of the x-axis group labels in degrees (0: horizontal, centred).
    value_size : default 3
        Positive text size of the percentage and count labels on the bars (ggplot2 mm units, as
        ``geom_text(size=)``; 3 is about 8.5 pt).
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
    >>> from sctidy.stats.composition_plotting import prepare_cell_type_percentage, plot_cell_type_percentage
    >>> prepared = prepare_cell_type_percentage(adata.obs, groupby='sample', cell_type_column='celltype')
    >>> fig = plot_cell_type_percentage(prepared, show_value=False)
    >>> fig = plot_cell_type_percentage(prepared, show_value=False, show=False, save='figure.png')
    """
    from sctidy.plotting._plotnine_compat import _plot_output_options
    finish = _plot_output_options(title, axis_labels, legend_position, figsize, show, save, dpi,
                                  add_title=False)
    if not isinstance(prepared, dict) or not {'table', 'group_levels', 'cell_type_levels'} <= set(prepared):
        raise ValueError('invalid prepared percentage result')
    for name, value in (('show_value', show_value), ('show_line', show_line)):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be one non-missing logical value.')
    if (isinstance(bar_width, (bool, np.bool_)) or not isinstance(bar_width, (int, float, np.number))
            or not np.isfinite(bar_width) or not 0 < bar_width <= 1):
        raise ValueError('bar_width must be one finite numeric value in (0, 1].')
    if legend_position not in ('right', 'left', 'top', 'bottom', 'none'):
        raise ValueError('legend_position must be one of right, left, top, bottom, none')
    if title is not None and not isinstance(title, str):
        raise ValueError('title must be NULL or one non-missing character value.')
    from sctidy._utils.checks import _real
    y_title_size = _real(y_axis_title_size, 'y_axis_title_size', positive=True)
    y_size = _real(y_axis_text_size, 'y_axis_text_size', positive=True)
    x_size = _real(x_axis_text_size, 'x_axis_text_size', positive=True)
    angle = _real(x_axis_text_angle, 'x_axis_text_angle')
    value_size = _real(value_size, 'value_size', positive=True)
    frame = prepared['table'].copy(deep=True)
    groups = list(prepared['group_levels'])
    types = list(prepared['cell_type_levels'])
    fill_values = _resolve_colors(color_values, types)
    from mizani.bounds import squish
    from plotnine import (aes, element_blank, element_text, facet_wrap, geom_col, geom_segment, geom_text,
                          ggplot, guide_legend, labs, position_stack, scale_fill_manual, scale_y_continuous,
                          theme)
    from sctidy.plotting._plotnine_compat import INK, theme_sctidy
    faceted = 'plot_facet' in frame
    p = ggplot(frame, aes('group', 'percentage', fill='cell_category')) + \
        geom_col(width=bar_width, color='black', position=position_stack(reverse=True))
    if show_line and len(groups) > 1:
        line = _boundaries(frame, faceted, groups, bar_width)
        p = p + geom_segment(line, aes(x='x', xend='xend', y='y', yend='yend'), inherit_aes=False,
                             color='black', size=.4)
    if show_value:
        fmt = '{:.1f}%\n(n={})' if faceted else '{:.1f}% (n={})'
        text = frame.loc[frame.percentage > 0].copy()
        text['label'] = [fmt.format(v, int(k)) for v, k in zip(text.percentage, text.n)]
        p = p + geom_text(text, aes(label='label'), position=position_stack(vjust=.5, reverse=True),
                         size=value_size * _PT)
    p = (p + scale_fill_manual(values=fill_values, breaks=types, drop=False, name='Cell Type',
                               guide=guide_legend(reverse=True))
         + scale_y_continuous(limits=(0, 100), breaks=[0, 25, 50, 75, 100],
                              labels=['0%', '25%', '50%', '75%', '100%'], expand=(0, 0), oob=squish)
         + labs(x=None, y='Cell proportion', title=title) + theme_sctidy(base_size=13, frame=False)
         + theme(legend_position=legend_position,
                 axis_text_x=element_text(size=x_size, color=INK, rotation=angle,
                                          ha='right' if angle else 'center'),
                 axis_text_y=element_text(size=y_size, color=INK),
                 axis_title_y=element_text(size=y_title_size, color=INK),
                 axis_title_x=element_blank()))     # R labs(x = NULL): no x title
    if faceted:
        p = p + facet_wrap('plot_facet')
    return finish(p)
