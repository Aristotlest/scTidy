"""Seurat-style dotplot from explicit AnnData expression sources.

This is a bounded counterpart, not an invocation of Seurat. Inputs are declared
nonnegative log1p normalized expression or linear nonnegative expression.
"""
import warnings
from collections.abc import Mapping
import numpy as np
import pandas as pd
from sctidy.plotting.visualization import _expression, _column, _labels, _obs_column, _start, _requests
from sctidy._utils.checks import _real
from sctidy.core._threads import single_threaded
from sctidy._r.stats import r_mean
from sctidy.core.plot_data import _plot_data_decorator as plot_data
from sctidy.core._idents import resolve_groupby


@plot_data
@single_threaded
def prepare_dotplot(data, *, source=None, cell_type_column=None, features=None,
        additional_features=None, group_order=None, input_scale='log1p',
        scale=True, scale_min=0, scale_max=2.5, sort_by_percent=True, facet_column=None,
        feature_label=None):
    """Return complete group x feature summaries, no plotting or file writes.

    Follows Seurat::DotPlot as called by plot_dotplot.R:
    avg_exp = mean(expm1(x)) for log1p inputs, otherwise mean(x).
    pct_exp = (finite observations > 0) / finite observations * 100. Colour
    uses log1p(avg_exp), with scale=True sample-SD standardized per gene across
    the retained groups (or group x facet combinations) and clipped to
    scale_min/scale_max; a constant gene gives NA (R NaN). With only ONE retained
    group/combination R skips scaling (warning), so colour is log1p(avg_exp).
    Missing expression is ignored per feature with actual support counts retained.
    group_order filters groups before aggregation/scaling, as in the R wrapper
    (cells with missing labels are then dropped); without it groups follow the
    categorical categories or, for strings, R factor() sorting (C-locale
    code-point order) and missing labels are rejected.
    Features are de-duplicated like R (unique() of flat features plus
    additional_features; within each named panel). additional_features with
    named panels form a final panel named '' (R's unnamed list element); a
    feature in two panels is rejected (R errors on duplicated factor levels).

    facet_column (R plot_dotplot) names one categorical obs column with
    nonmissing nonblank labels. Summaries are then computed per observed
    group x facet combination (rows gain categorical 'plot_facet') and scaled
    once per gene across all retained combinations, as Seurat DotPlot does on
    the R combined grouping; sort_by_percent uses all combinations.

    feature_label optionally names a column on the selected source's feature
    axis (e.g. 'gene_label') used as display text: rows gain an ordered
    categorical 'feature_label' (missing/blank text falls back to the ID;
    duplicate labels get an ' [ID]' suffix). 'feature' always keeps the IDs.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    source : default None
        ``'X'``, ``'raw'`` or ``'layer:<key>'`` with non-negative expression on the declared
        ``input_scale``. ``None`` picks the one source registered as natural-log1p normalized in
        ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
        ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize); among
        several the object default (``set_default_source``) chooses, otherwise it raises, as it
        does when there is none; only with ``input_scale='log1p'``.
    cell_type_column : default None
        ``obs`` column with group labels; string groups are ordered by C-locale sort, categorical
        groups by category order. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    features : default None
        Sequence of feature IDs, or a mapping panel name -> feature IDs (named panels); duplicates
        are removed as R ``unique()``.
    additional_features : default None
        Extra feature IDs; with named panels they form a final panel named ``''``.
    group_order : default None
        Groups to keep, in order; other groups (and cells with missing labels) are dropped with a
        warning before aggregation. Without it, missing labels are rejected.
    input_scale : default 'log1p'
        ``'log1p'`` or ``'linear'``.
    scale : default True
        Bool; standardise ``log1p(avg_exp)`` per gene across groups. Skipped with a warning when
        only one group/combination is retained.
    scale_min : default 0
        Lower clip of the scaled colour value; must be below ``scale_max``.
    scale_max : default 2.5
        Upper clip of the scaled colour value.
    sort_by_percent : default True
        Bool; order features (within panels) by decreasing maximum ``pct_exp``.
    facet_column : default None
        Optional categorical ``obs`` column with non-missing labels; summaries are computed per
        observed group x facet combination (column ``plot_facet``).
    feature_label : default None
        Optional column on the source feature axis used as display text (``feature_label`` column;
        blank falls back to the ID, duplicates get an `` [ID]`` suffix).

    Returns
    -------
    ``DataFrame`` with ``group``, ``feature``, ``n_cells``, ``n_valid``, ``n_missing``,
    ``avg_exp``, ``pct_exp``, ``avg_exp_log1p``, ``avg_exp_scaled``, plus ``plot_facet``,
    ``feature_label``, ``feature_panel`` when applicable; settings in ``attrs``. For a user call it
    is a ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see ``sctidy.core.plot_data``) with its
    plot functions as methods.

    Examples
    --------
    >>> from sctidy.plotting.dotplot import prepare_dotplot
    >>> table = prepare_dotplot(adata, source='layer:lognorm', cell_type_column='celltype', features={'T cells': ['CD3E', 'CD3D'], 'B cells': ['MS4A1', 'CD79A']})
    """
    cell_type_column = resolve_groupby(data, cell_type_column, name='cell_type_column',
                                       caller='prepare_dotplot')
    from sctidy.core.tidy_object import sctidy_object
    data = data.adata if isinstance(data, sctidy_object) else data
    _start(data)
    if input_scale not in ('log1p','linear'):
        raise ValueError('input_scale must be log1p or linear')
    from sctidy.core._sources import LOG1P, resolve_source
    if source is None and input_scale != 'log1p':
        raise ValueError("source=None picks the natural-log1p source; pass source explicitly with "
                         "input_scale='linear'")
    source = resolve_source(data, source, LOG1P)
    if not isinstance(scale,(bool,np.bool_)):
        raise ValueError('scale must be boolean')
    if not isinstance(sort_by_percent,(bool,np.bool_)):
        raise ValueError('sort_by_percent must be boolean')
    scale_min = _real(scale_min,'scale_min'); scale_max = _real(scale_max,'scale_max')
    if scale_min >= scale_max:
        raise ValueError('scale_min must be below scale_max')
    if facet_column is not None:
        from sctidy.plotting.embedding_plotting import _facet_values
        facet_labels, facet_levels = _facet_values(data.obs, facet_column)
        facet_labels = facet_labels.to_numpy()
    wanted = []
    panels = {}
    def unique_ids(values, name):
        return list(_requests(list(dict.fromkeys(_listed(values, name))), name))
    if isinstance(features,Mapping):
        groups = [(panel, unique_ids(names,'features')) for panel, names in features.items()]
        for panel, _ in groups:
            if not isinstance(panel,str) or not panel.strip():raise ValueError('feature panel names must be nonempty strings')
        if additional_features is not None:
            groups.append(('', unique_ids(additional_features,'additional_features')))
        for panel, names in groups:
            for name in names:
                if name in panels:raise ValueError('features must be unique across panels (R: duplicated factor levels)')
                panels[name]=panel;wanted.append(name)
    else:
        requested = []
        if features is not None:requested += _listed(features,'features')
        if additional_features is not None:requested += _listed(additional_features,'additional_features')
        if requested:wanted = unique_ids(requested,'features')
    if not wanted:
        raise ValueError('provide features or additional_features')
    labels, levels = _labels(_obs_column(data,cell_type_column))
    if group_order is None:
        if labels.isna().any():
            raise ValueError('missing group labels must be resolved explicitly')
        if not isinstance(_obs_column(data,cell_type_column).dtype, pd.CategoricalDtype):
            levels = sorted(levels)          # R factor(): sort(unique(x)) under LC_COLLATE=C
    levels = [x for x in levels if labels.eq(x).any()]
    if group_order is not None:
        requested = list(_requests(group_order,'group_order'))
        dropped = [x for x in dict.fromkeys(labels.astype(object).where(labels.notna(),'NA')) if x not in requested]
        if dropped:
            warnings.warn('group_order drops groups: ' + ', '.join(dropped), UserWarning)
        levels = [x for x in requested if x in levels]
        if not levels:
            raise ValueError('no cells match group_order')
    # Query the source feature IDs without materializing its matrix.
    from sctidy.core.single_cell import _source
    _, var = _source(data,source)
    missing = [x for x in wanted if x not in var.index]
    if missing:
        warnings.warn('Skipping absent features: ' + ', '.join(missing), UserWarning)
    wanted = [x for x in wanted if x in var.index]
    if not wanted:
        raise ValueError('no requested features are present')
    matrix, _ = _expression(data,source,wanted)
    masks = [labels.eq(group).to_numpy(dtype=bool) for group in levels]
    combos = [(group, None, mask) for group, mask in zip(levels,masks)]
    if facet_column is not None:
        # R interaction(group, facet, drop=TRUE, lex.order=TRUE): observed combinations only.
        combos = [(group, facet, mask & (facet_labels == facet)) for group, mask in zip(levels,masks)
                  for facet in facet_levels if (mask & (facet_labels == facet)).any()]
        facet_levels = [f for f in facet_levels if any(c[1] == f for c in combos)]
    rows = []
    for j, feature in enumerate(wanted):
        values = _column(matrix,j)
        for group, facet, mask in combos:
            valid = values[mask]; valid = valid[np.isfinite(valid)]
            if (valid < 0).any():
                raise ValueError('selected retained expression must be nonnegative')
            with np.errstate(over='ignore',invalid='ignore'):
                linear = np.expm1(valid) if input_scale=='log1p' else valid
                mean = r_mean(linear) if len(valid) else np.nan
            if len(valid) and not np.isfinite(mean):
                raise ValueError('expression transform/mean overflow')
            row = dict(group=group, feature=feature, n_cells=int(mask.sum()),
                n_valid=len(valid), n_missing=int(mask.sum())-len(valid), avg_exp=mean,
                pct_exp=np.count_nonzero(valid>0)/len(valid)*100 if len(valid) else np.nan)
            if facet_column is not None:
                row = {'group': group, 'plot_facet': facet, **{k: v for k, v in row.items() if k != 'group'}}
            rows.append(row)
    out = pd.DataFrame(rows)
    out['avg_exp_log1p'] = np.log1p(out.avg_exp)
    out['avg_exp_scaled'] = np.nan
    if scale and len(combos) == 1:
        warnings.warn('Only one identity present, the expression values will be not scaled', UserWarning)
        scale = False
    elif scale and len(combos) < 5:
        warnings.warn('Scaling data with a low number of groups may produce misleading results', UserWarning)
    for feature in wanted:
        mask = out.feature.eq(feature)
        vals = out.loc[mask,'avg_exp_log1p'].to_numpy()
        finite = np.isfinite(vals)
        colour = vals.copy()
        if scale:
            colour[:] = np.nan
            if finite.sum()>1:
                # R scale(): colMeans centre, sqrt(sum(v^2)/(n-1)); 0/0 -> NaN for constants.
                v = vals[finite] - float(_r_sum(vals[finite]) / np.longdouble(finite.sum()))
                sd = np.sqrt(float(_r_sum(v * v)) / (finite.sum() - 1))
                with np.errstate(invalid='ignore', divide='ignore'):
                    colour[finite] = np.clip(v / sd, scale_min, scale_max)
        out.loc[mask,'avg_exp_scaled'] = colour
    out['group'] = pd.Categorical(out.group,categories=levels,ordered=True)
    if sort_by_percent:
        ordered=[]
        panel_order=list(dict.fromkeys(panels[x] for x in wanted)) if panels else [None]
        for panel in panel_order:
            candidates=[x for x in wanted if not panels or panels[x]==panel]
            scores={x: out.loc[out.feature.eq(x),'pct_exp'].max(skipna=True) for x in candidates}
            ordered.extend(sorted(candidates,key=lambda x:(-scores[x] if np.isfinite(scores[x]) else np.inf,
                                                            candidates.index(x))))
        wanted=ordered
    out['feature'] = pd.Categorical(out.feature,categories=wanted,ordered=True)
    if feature_label is not None:
        from sctidy.plotting.visualization import _feature_display_labels
        display = _feature_display_labels(data, source, wanted, feature_label)
        out['feature_label'] = pd.Categorical(out.feature.astype(object).map(display),
            categories=[display[x] for x in wanted], ordered=True)
    if panels:
        out['feature_panel']=pd.Categorical(out.feature.map(panels),
            categories=list(dict.fromkeys(panels[x] for x in wanted)),ordered=True)
    if facet_column is not None:
        out['plot_facet'] = pd.Categorical(out['plot_facet'],categories=facet_levels,ordered=True)
        out = out.sort_values(['group','plot_facet','feature']).reset_index(drop=True)
    else:
        out = out.sort_values(['group','feature']).reset_index(drop=True)
    out.attrs.update(source=source,input_scale=input_scale,scale=bool(scale),scale_min=scale_min,scale_max=scale_max,
                     sort_by_percent=bool(sort_by_percent))
    if facet_column is not None:
        out.attrs['facet_column'] = facet_column
    return out


@single_threaded
def plot_dotplot(table, *, point_size=10, legend_position='right',
        x_axis_text_angle=45, x_axis_text_size=12, y_axis_text_size=12, strip_text_size=11.7,
        title=None, color_values=('#D3D3D3','#0000FF'),
        axis_labels=True, figsize=None, show=True, save=None, dpi=300):
    """Plot a prepared table with Seurat DotPlot's scales (R plot_dotplot).

    No aggregation or scientific inference occurs here. The x axis shows the
    'feature_label' column when prepare_dotplot added one. Dot radius follows
    scale_radius(range = c(0, point_size)) over the OBSERVED pct_exp range (R
    limits c(NA, NA)); colour is scale_colour_gradient(low, high) in R's Lab
    interpolation over the observed avg_exp_scaled range, NA in grey50 with the
    missing numeric summaries retained in the table. Legend titles are Seurat's
    'Percent Expressed' / 'Average Expression'.

    Parameters
    ----------
    table : required
        Non-empty result of ``prepare_dotplot``.
    point_size : default 10
        Positive maximum dot radius (``scale_radius(range = c(0, point_size))``).
    legend_position : default 'right'
        ``'left'``, ``'right'``, ``'top'``, ``'bottom'`` or ``'none'``.
    x_axis_text_angle : default 45
        Rotation of x-axis feature labels in degrees.
    x_axis_text_size : default 12
        Positive font size (points) of the x-axis feature labels.
    y_axis_text_size : default 12
        Positive font size (points) of the y-axis group labels.
    strip_text_size : default 11.7
        Positive font size (points) of the facet strip labels: the feature-group strips on top and,
        with ``facet_column``, the row strips.
    title : default None
        Optional plot title string.
    color_values : default ('#D3D3D3', '#0000FF')
        At least two valid colours for the gradient (low to high).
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
    >>> from sctidy.plotting.dotplot import prepare_dotplot, plot_dotplot
    >>> table = prepare_dotplot(adata, source='layer:lognorm', cell_type_column='celltype', features=['CD3E', 'MS4A1', 'LYZ'])
    >>> fig = plot_dotplot(table, point_size=8)
    >>> fig = plot_dotplot(table, point_size=8, show=False, save='figure.png')
    """
    from sctidy.plotting._plotnine_compat import _plot_output_options
    finish = _plot_output_options(title, axis_labels, legend_position, figsize, show, save, dpi,
                                  add_title=False)
    required = {'group','feature','avg_exp_scaled','pct_exp'}
    if not isinstance(table,pd.DataFrame) or not required <= set(table) or table.empty:
        raise ValueError('table must be a nonempty prepared dotplot table')
    point_size = _real(point_size,'point_size',positive=True)
    angle = _real(x_axis_text_angle,'x_axis_text_angle')
    x_size = _real(x_axis_text_size,'x_axis_text_size',positive=True)
    y_size = _real(y_axis_text_size,'y_axis_text_size',positive=True)
    strip_size = _real(strip_text_size,'strip_text_size',positive=True)
    if legend_position not in ('left','right','top','bottom','none'):
        raise ValueError('invalid legend_position')
    if title is not None and not isinstance(title,str):
        raise ValueError('title must be a string or None')
    from matplotlib.colors import is_color_like
    if isinstance(color_values,str) or len(color_values)<2 or not all(is_color_like(x) for x in color_values):
        raise ValueError('color_values must contain at least two valid colors')
    from plotnine import (ggplot,aes,geom_point,scale_size_radius,
        labs,theme,element_text,element_blank,element_line)
    from sctidy.plotting._plotnine_compat import INK, theme_sctidy
    from sctidy.plotting._rplot_scales import R_GREY50, scale_color_r_gradientn
    frame = table.copy(deep=True)
    x = 'feature_label' if 'feature_label' in frame else 'feature'
    # Dots on a light dotted guide grid; text in the shared scTidy look (appearance only).
    plot = (ggplot(frame,aes(x,'group',size='pct_exp',color='avg_exp_scaled'))
        + geom_point()
        + scale_size_radius(range=(0,point_size),name='Percent Expressed')
        + scale_color_r_gradientn(list(color_values),name='Average Expression',na_value=R_GREY50)
        + labs(x=None,y=None,title=title) + theme_sctidy(base_size=13)
        + theme(legend_position=legend_position,axis_title=element_blank(),
            axis_text_y=element_text(size=y_size,color=INK),
            axis_text_x=element_text(size=x_size,color=INK,rotation=angle,ha='right' if angle else 'center'),
            strip_text=element_text(size=strip_size,color=INK,weight='bold'),
            panel_grid_major=element_line(color='#ececec',size=0.3,linetype='dotted'),
            panel_spacing=0.004))
    if 'plot_facet' in frame:
        # R: facet_grid(rows=.plot_facet, cols=feature.groups) with feature panels, else facet_wrap.
        if 'feature_panel' in frame:
            from sctidy.plotting._plotnine_compat import free_facet_grid
            plot=plot+free_facet_grid(rows='plot_facet',cols='feature_panel',scales='free_x',space='free_x')
        else:
            from plotnine import facet_wrap
            plot=plot+facet_wrap('plot_facet')
    elif 'feature_panel' in frame:
        from sctidy.plotting._plotnine_compat import free_facet_grid
        plot=plot+free_facet_grid('. ~ feature_panel',scales='free_x',space='free_x')
    return finish(plot)


def _r_sum(x):
    """R long-double sequential sum (sum(), colSums) as an extended-precision scalar."""
    return np.cumsum(np.asarray(x, dtype=np.longdouble))[-1]


def _listed(values, name):
    """Validated request sequence as a list (duplicates allowed; R unique() follows)."""
    from sctidy.core._api_utils import is_name_sequence
    if not is_name_sequence(values):
        raise ValueError(f'{name} must be a nonempty sequence of string IDs')
    values = list(values)
    if not values or any(not isinstance(x, str) or not x for x in values):
        raise ValueError(f'{name} must be a nonempty sequence of nonempty string IDs')
    return values
