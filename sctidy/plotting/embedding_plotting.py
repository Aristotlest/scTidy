"""Plot existing two-dimensional AnnData reductions; never infer embeddings."""
import warnings
from collections.abc import Mapping
import numpy as np
import pandas as pd
from sctidy.plotting.visualization import _start, _labels, _obs_column, _expression, _column, _requests
from sctidy._utils.checks import _real
from sctidy.plotting._rplot_scales import icu_numeric_sort
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core.plot_data import _plot_data_decorator as plot_data


@plot_data
@sctidy_io
@single_threaded
def prepare_umap(data, *, reduction='umap', cell_type_column=None,
        features=None, source=None, split_by=None, split_levels=None,
        filter_unassigned=False, order=True, facet_column=None):
    """Return named df/counts/medians plus display metadata (R plot_umap data).

    Exactly one categorical obs column or ONE continuous feature is required
    (a sequence of features returns ``{'feature_panels': {name: prepared}}``).
    Gene values use source (None: the registered natural-log1p source); source='obs' reads a
    numeric non-boolean real metadata column (complex columns are rejected). With source=None a
    feature absent from the resolved expression feature axis but present as a numeric
    non-boolean real obs column resolves to 'obs' (with no expression source registered, only
    when the feature is not in var_names or raw.var_names), independently for each panel of a
    multi-feature request; a name present on the axis and as a numeric non-boolean real obs
    column uses the expression source and warns (categorical, boolean or complex obs columns do
    not warn). Several registered sources without a usable default raise rather than falling
    back to obs when the feature is on a candidate feature axis; duplicate obs column names
    raise when obs is needed, and unknown features raise. The resolved source is stored as
    'source' in each continuous prepared result.
    Follows the R code: missing/empty categories become 'unassigned' or, with
    filter_unassigned, are excluded before the levels are formed; levels follow
    stringr::str_sort(numeric=TRUE) (ICU "en"; exact for printable ASCII and
    CJK Unified Ideographs, other characters use a warned codepoint fallback).
    Cells with nonfinite coordinates or (continuous) values are kept in df with
    selected=False, as R drops them before drawing; their count is 'n_invalid'
    and plot_umap warns 'Removed n cells ...'. split_levels selects and
    orders panels; otherwise first appearance (or facet_column levels).
    Axis names are the obsm DataFrame's first two column names, else
    '<reduction>_1/2', e.g. 'umap_1' (R colnames(Embeddings) / paste0(reduction, '_', 1:2)).
    reduction is the lowercase name ('umap' reads obsm['X_umap']).
    All original obs metadata remain prefixed; no expression transforms,
    embedding recalculation or automatic saving.

    facet_column (R plot_umap) names one categorical obs column with
    nonmissing nonblank labels; it sets split_by to that column (split_by, if
    given, must select the same column) and orders Split by its levels.
    With several features it is kept for every feature panel, so panels follow
    the facet levels (deliberate deviation: R's recursion drops facet_column
    and falls back to first appearance).

    Parameters
    ----------
    data : required
        AnnData with the reduction in ``obsm``.
    reduction : default 'umap'
        Lowercase reduction name (``'umap'`` reads ``obsm['X_umap']``); the first two dimensions
        are used.
    cell_type_column : default None
        Categorical ``obs`` column to colour by; exactly one of this and ``features`` is required.
    features : default None
        One feature name (continuous colouring) or a sequence of names, which returns one prepared
        panel per feature.
    source : default None
        Source of gene features: ``'X'``, ``'raw'`` or ``'layer:<key>'``; ``'obs'`` reads a numeric
        non-boolean real ``obs`` column (complex columns are rejected). ``None`` picks the one
        source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
        (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object);
        among several the object default (``set_default_source``) chooses; several without a usable
        default raise rather than falling back to obs when the feature is on a candidate axis. A
        feature missing from that source's feature axis but present as a numeric non-boolean real
        ``obs`` column uses ``'obs'`` (with no registered expression source only when the feature
        is not in ``var_names`` or ``raw.var_names``); a name in both uses the expression source
        with a warning when the obs column is numeric non-boolean real (categorical, boolean or
        complex obs columns do not warn); a categorical ``obs`` column raises and should be passed
        as ``cell_type_column``; duplicate obs column names raise when obs is needed and unknown
        features raise. With several features each panel resolves independently when
        ``source=None``.
    split_by : default None
        ``obs`` column defining facet panels; ``True`` means ``'sample_id'``. Split labels of
        selected cells must be non-missing and non-empty.
    split_levels : default None
        Panels to keep and their order (requires ``split_by``); otherwise first appearance or
        ``facet_column`` levels.
    filter_unassigned : default False
        Bool; exclude missing/empty categories instead of labelling them ``'unassigned'``.
    order : default True
        Bool; for continuous features, sort cells by value so higher values are drawn last.
    facet_column : default None
        Categorical ``obs`` column with non-missing labels; sets ``split_by`` to it (a given
        ``split_by`` must match) and orders panels by its levels.

    Returns
    -------
    ``dict`` with ``'df'``, ``'counts'``, ``'medians'``, ``'continuous'``, ``'color_name'``,
    ``'source'`` (continuous only; the source actually read, including auto-resolved ``'obs'``),
    ``'reduction'``, ``'split_by'``, ``'dim_names'``, ``'n_invalid'`` (and ``'facet_column'``); for
    several features ``{'feature_panels': {name: dict}}``. For a user call it is a
    ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see ``sctidy.core.plot_data``) with its plot
    functions as methods.

    Examples
    --------
    >>> from sctidy.plotting.embedding_plotting import prepare_umap
    >>> prepared = prepare_umap(adata, cell_type_column='celltype', split_by='condition')
    """
    _start(data)
    if facet_column is not None:
        facet_labels,facet_levels=_facet_values(data.obs,facet_column)
        existing='sample_id' if split_by is True else split_by
        if existing is not None and existing!=facet_column:
            raise ValueError('facet_column and split_by must select the same column when both are supplied')
        split_by=facet_column
    if features is not None and not isinstance(features,str):
        if cell_type_column is not None:raise ValueError('provide exactly one of cell_type_column or features')
        names=list(_requests(features,'features'))
        # Deliberate deviation from R: its recursion passes split_by (already
        # facet_column) but drops facet_column, so R panels fall back to first
        # appearance. Python keeps facet_column, so every feature panel follows
        # the facet column's level order, as in the single-feature path.
        return {'feature_panels':{name:prepare_umap(data,reduction=reduction,
            features=name,source=source,split_by=split_by,split_levels=split_levels,
            filter_unassigned=filter_unassigned,order=order,facet_column=facet_column) for name in names}}
    if (cell_type_column is None)==(features is None):
        raise ValueError('provide exactly one of cell_type_column or features')
    for value in (filter_unassigned,order):
        if not isinstance(value,(bool,np.bool_)):
            raise ValueError('filter_unassigned/order must be boolean')
    xy,dim_names=_embedding_xy(data,reduction)
    frame=data.obs.copy(deep=True).add_prefix('obs:').reset_index(drop=True)
    frame['cell_id']=data.obs_names.to_numpy(copy=True)
    # Coordinate columns use the lowercase '<reduction>_<n>' convention.
    xcol,ycol=f'{reduction}_1',f'{reduction}_2'
    frame[xcol]=xy[:,0];frame[ycol]=xy[:,1]
    # R plot_data rows before split/validity filtering (filter_unassigned only).
    rows=np.ones(len(frame),dtype=bool)
    continuous=features is not None
    if continuous:
        if not isinstance(features,str) or not features.strip():
            raise NotImplementedError('this entry supports one continuous feature per plot')
        if source is None:
            from sctidy.core._sources import resolve_feature_source
            source=resolve_feature_source(data,features)
        if source=='obs':
            from sctidy.core._sources import _require_numeric_obs
            vals=_obs_column(data,features)
            _require_numeric_obs(vals,features)
            vals=vals.to_numpy(dtype=float,na_value=np.nan)
        else:
            from sctidy.core._sources import LOG1P, resolve_source
            source=resolve_source(data,source,LOG1P)
            mat,_=_expression(data,source,[features]);vals=_column(mat,0)
        frame['ColorValue']=vals
        valid_values=np.isfinite(vals)
    else:
        labels,_=_labels(_obs_column(data,cell_type_column))
        labels=labels.to_numpy(copy=True)
        valid=np.array([isinstance(x,str) and len(x)>0 for x in labels])
        if filter_unassigned:
            rows &= valid
            if not rows.any():raise ValueError('No cells remain after filtering unassigned categories.')
        labels[~valid]='unassigned'
        # R: stringr::str_sort(unique(values), numeric = TRUE) over the retained rows.
        levels=icu_numeric_sort(dict.fromkeys(labels[rows]))
        frame['ColorValue']=pd.Categorical(np.where(rows,labels,None),categories=levels,ordered=True)
        valid_values=rows.copy()
    if split_by is True:split_by='sample_id'
    if split_levels is not None and split_by is None:
        raise ValueError('split_levels requires split_by')
    selected=rows.copy()
    if split_by is not None:
        if not isinstance(split_by,str):raise ValueError('split_by must name an obs column')
        if facet_column is not None:splits,levels=facet_labels,facet_levels
        else:splits,levels=_labels(_obs_column(data,split_by))
        if splits[rows].isna().any() or splits[rows].eq('').any():
            raise ValueError('selected split labels must be nonmissing and nonempty')
        if split_levels is not None:
            levels=list(_requests(split_levels,'split_levels'))
            selected &= splits.isin(levels).to_numpy()
        elif facet_column is None:levels=list(pd.unique(splits[rows]))
        frame['Split']=pd.Categorical(splits,categories=levels,ordered=True)
    if not selected.any():raise ValueError('No cells remain after split_levels filtering.')
    valid_rows = np.isfinite(xy).all(axis=1) & valid_values
    n_invalid = int((selected & ~valid_rows).sum())     # R: "dropped n cells with invalid ..."
    selected &= valid_rows
    frame['selected']=selected
    if not selected.any():raise ValueError('No finite coordinates and values remain for plotting.')
    if continuous and order:
        frame=frame.sort_values('ColorValue',kind='stable',na_position='first').reset_index(drop=True)
    counts=pd.DataFrame();medians=pd.DataFrame()
    if not continuous:
        keys=(['Split'] if split_by is not None else [])+['ColorValue']
        drawn=frame.loc[frame.selected]
        counts=drawn.groupby(keys,observed=True,sort=True).size().rename('n').reset_index()
        if split_by is not None:
            # R: n / sum(n) * 100 (this order decides %.2f label rounding at ties).
            counts['percent']=counts.n/counts.groupby('Split',observed=True).n.transform('sum')*100
        else:counts['percent']=counts.n/counts.n.sum()*100
        medians=drawn.groupby(keys,observed=True,sort=True)[[xcol,ycol]].median().reset_index()
    result=dict(df=frame,counts=counts,medians=medians,continuous=continuous,
                color_name=features if continuous else cell_type_column,reduction=reduction,split_by=split_by,
                dim_names=dim_names,n_invalid=n_invalid)
    if continuous:result['source']=source
    if facet_column is not None:result['facet_column']=facet_column
    return result


def _embedding_xy(adata, reduction):
    """First two reduction dimensions and their names; nonfinite values kept.

    R: Embeddings(object, reduction)[, 1:2]; dimension names are
    colnames(...)[1:2], else paste0(reduction, '_', 1:2). Invalid coordinates
    are dropped later (selected=False), as plot_umap.R does.
    """
    from scipy import sparse
    from sctidy.core._api_utils import resolve_reduction
    value=adata.obsm[resolve_reduction(adata,reduction)]
    names=None
    if isinstance(value,pd.DataFrame):
        if not value.index.equals(adata.obs_names):
            raise ValueError('embedding DataFrame must be indexed by obs_names')
        if value.shape[1]<2:raise ValueError('reduction must have at least 2 dimensions')
        part=value.iloc[:,:2]
        if any(not pd.api.types.is_numeric_dtype(t) or pd.api.types.is_bool_dtype(t) for t in part.dtypes):
            raise ValueError('embedding coordinates must be real numeric')
        names=[str(c) for c in part.columns]
        xy=part.to_numpy(dtype=float,na_value=np.nan,copy=True)
    elif isinstance(value,np.ndarray) or sparse.issparse(value):
        if value.ndim!=2 or value.shape[1]<2:raise ValueError('reduction must have at least 2 dimensions')
        if value.dtype.kind not in 'iuf':raise ValueError('embedding coordinates must be real numeric')
        part=value[:,:2]
        xy=np.array(part.toarray() if sparse.issparse(part) else part,dtype=float,copy=True)
    else:
        raise TypeError('embedding must be ndarray, sparse, or aligned DataFrame')
    if names is None or any(not n or n=='nan' for n in names):
        names=[f'{reduction}_1',f'{reduction}_2']
    return xy,names


@single_threaded
def plot_umap(prepared, *, point_size=.5, point_alpha=.6,
        color_values=None, expression_range=None, expression_colors=None,
        label_repel=True, show_counts=True, count_position=25, count_size=3.2,
        axis_labels=True, facet_n_columns=None, legend_position='top', plot_n_columns=None,
        title=None, figsize=None, show=True, save=None, dpi=300):
    """Plot prepared coordinates with R plot_umap's layers and scales.

    Categorical: global default categorical palette (``'hue'`` unless changed with
    ``set_default_palette``), or color_values (named: partial, defaults to the
    global default palette over all levels; unnamed: first n), median labels (adjustText
    text instead of ggrepel boxes) unless the reduction is 'spatial', and
    count/percent annotations. Continuous: R Lab-interpolated viridis(256) or
    expression_colors gradient; expression_range sets limits with squish.
    label_repel/show_counts are ignored for continuous features (as in R).
    Count labels are one multi-line block per panel at
    x = max(<reduction>_1) - count_position, y = max(<reduction>_2) (whole plot,
    as in R), with one line per category in category order.
    Multiple features: one titled panel per feature, plot_n_columns per row.
    ``title`` is a whole-figure heading above those feature titles.

    Parameters
    ----------
    prepared : required
        Result of ``prepare_umap``.
    point_size : default 0.5
        Non-negative point size.
    point_alpha : default 0.6
        Point alpha in (0, 1].
    color_values : default None
        Categorical only: mapping category -> colour (partial; others use the global default
        categorical palette, ``'hue'`` unless changed with ``set_default_palette``) or a sequence
        with at least one colour per level.
    expression_range : default None
        Continuous only: finite increasing ``(low, high)`` colour limits; out-of-range values are
        squished.
    expression_colors : default None
        Continuous only: at least two colours for the gradient (default viridis).
    label_repel : default True
        Bool; draw median group labels (categorical; skipped for ``reduction='spatial'``).
    show_counts : default True
        Bool; draw one multi-line count/percent block per panel (categorical).
    count_position : default 25
        Offset subtracted from the maximum x coordinate to place the count block.
    count_size : default 3.2
        Positive text size of the count/percent block (ggplot2 mm units, as ``geom_text(size=)``;
        3.2 is about 9 pt).
    axis_labels : default True
        Bool; show axis titles from ``dim_names``.
    facet_n_columns : default None
        Positive integer columns for split panels (default ``min(4, n_panels)``).
    legend_position : default 'top'
        ``'top'``, ``'bottom'``, ``'left'``, ``'right'`` or ``'none'``.
    plot_n_columns : default None
        Positive integer panels per row for multi-feature input (default ``min(4, n_features)``).
    title : default None
        Optional whole-figure title above the feature titles on multi-panel UMAP plots.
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
    plotnine ``ggplot``, or a plotnine composition of titled panels for multi-feature input.

    Examples
    --------
    >>> from sctidy.plotting.embedding_plotting import prepare_umap, plot_umap
    >>> prepared = prepare_umap(adata, features='CD3E', source='layer:lognorm')
    >>> fig = plot_umap(prepared, point_size=0.3)
    >>> fig = plot_umap(prepared, point_size=0.3, show=False, save='figure.png')
    """
    from sctidy.plotting._plotnine_compat import _plot_output_options
    finish = _plot_output_options(title, axis_labels, legend_position, figsize, show, save, dpi,
                                  add_title='feature_panels' not in prepared)
    if plot_n_columns is not None:
        from sctidy._utils.checks import _positive_integral as _positive_int
        _positive_int(plot_n_columns, 'plot_n_columns')
    if 'feature_panels' in prepared:
        from plotnine import ggtitle
        panels=[plot_umap(panel,show=False,point_size=point_size,point_alpha=point_alpha,
            color_values=color_values,expression_range=expression_range,expression_colors=expression_colors,
            label_repel=label_repel,show_counts=show_counts,count_position=count_position,count_size=count_size,
            axis_labels=axis_labels,facet_n_columns=facet_n_columns,legend_position=legend_position)
            +ggtitle(name) for name,panel in prepared['feature_panels'].items()]
        from plotnine.composition import Beside, Stack
        from sctidy.plotting._plotnine_compat import _titled_stack_class
        columns = plot_n_columns or min(4, len(panels))
        rows = [Beside(panels[i:i + columns]) for i in range(0, len(panels), columns)]
        if not title or not title.strip():
            return finish(Stack(rows))
        return finish(_titled_stack_class()(rows, title))
    for value in (label_repel,show_counts,axis_labels):
        if not isinstance(value,(bool,np.bool_)):raise ValueError('display flags must be boolean')
    size=_real(point_size,'point_size');alpha=_real(point_alpha,'point_alpha')
    count_position=_real(count_position,'count_position')
    count_size=_real(count_size,'count_size',positive=True)
    if size<0 or not 0<alpha<=1:raise ValueError('invalid point size/alpha')
    if legend_position not in ('top','bottom','left','right','none'):raise ValueError('invalid legend_position')
    if facet_n_columns is not None:
        from sctidy._utils.checks import _positive_integral as _positive_int
        _positive_int(facet_n_columns,'facet_n_columns')
    from plotnine import (ggplot,aes,geom_point,geom_text,facet_wrap,guides,guide_legend,
        scale_color_manual,theme,element_blank,labs)
    from matplotlib import patheffects
    from sctidy.plotting._plotnine_compat import theme_sctidy
    from mizani.bounds import squish
    from sctidy.plotting._rplot_scales import R_GREY50, R_VIRIDIS_256, scale_color_r_gradientn
    from sctidy.plotting.palettes import resolve_categorical_palette
    n_invalid=int(prepared.get('n_invalid',0))
    if n_invalid:
        # R plot_umap message; ggplot2-style "Removed n rows".
        warnings.warn(f'Removed {n_invalid} cells with nonfinite coordinates or values '
                      '(not drawn, as in R plot_umap).',UserWarning,skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    frame=prepared['df'].loc[prepared['df'].selected].copy()
    xcol,ycol=f"{prepared['reduction']}_1",f"{prepared['reduction']}_2"
    p=ggplot(frame,aes(xcol,ycol,color='ColorValue'))+geom_point(size=size,alpha=alpha)
    if prepared['continuous']:
        if color_values is not None:raise ValueError('color_values requires categorical values')
        if expression_range is not None:
            if len(expression_range)!=2 or not np.isfinite(expression_range).all() or expression_range[0]>=expression_range[1]:
                raise ValueError('expression_range must be finite increasing bounds')
            expression_range=(float(expression_range[0]),float(expression_range[1]))
        if expression_colors is not None:
            _colors(expression_colors)
            if len(expression_colors)<2:raise ValueError('continuous gradient requires at least two colors')
        colors=R_VIRIDIS_256 if expression_colors is None else list(expression_colors)
        # R: limits = expression_range, oob = squish (censor when NULL: no-op on data limits).
        p=p+scale_color_r_gradientn(colors,limits=expression_range,oob=squish,
                                    name=prepared['color_name'],na_value=R_GREY50)
    else:
        if expression_range is not None or expression_colors is not None:raise ValueError('expression colors require a continuous feature')
        if color_values is None:
            # Use the global default categorical palette over the levels present in the drawn data.
            present=[x for x in frame.ColorValue.cat.categories if (frame.ColorValue==x).any()]
            p=p+scale_color_manual(values=dict(zip(present,resolve_categorical_palette(len(present)))))
        else:
            # Named partial mappings fall back to the global default palette over all factor levels.
            levels=list(frame.ColorValue.cat.categories)
            defaults=dict(zip(levels,resolve_categorical_palette(len(levels))))
            if isinstance(color_values,Mapping):
                _colors(list(color_values.values()))
                if not set(color_values)&set(levels):raise ValueError('no palette names match categories')
                if set(color_values)-set(levels):warnings.warn('Ignoring absent color category names',UserWarning)
                defaults.update({k:v for k,v in color_values.items() if k in levels})
            else:
                _colors(color_values)
                if len(color_values)<len(levels):raise ValueError('not enough category colors')
                defaults=dict(zip(levels,color_values))
            p=p+scale_color_manual(values=defaults)
        # R skips the median labels for reduction "spatial".
        if label_repel and prepared['reduction']!='spatial':
            labels=prepared['medians'].copy(deep=True)
            # White halo keeps the labels readable over the points (appearance only).
            p=p+geom_text(labels,aes(xcol,ycol,label='ColorValue'),
                inherit_aes=False,adjust_text={'arrowprops':{'arrowstyle':'-','color':'#7F7F7F'}},
                size=4*_PT,fontweight='bold',color='black',
                path_effects=[patheffects.withStroke(linewidth=2.5,foreground='white')])
        if show_counts:
            drawn=frame.loc[frame.selected]
            counts=prepared['counts']
            # R: one geom_text row per panel, lines joined with "\n"; x/y from
            # max(Dim_1)/max(Dim_2) of the drawn cells minus count_position.
            # Panels follow the counts row order (R factor level order); the
            # non-split case has one block and no facet column, as in R.
            split=prepared['split_by'] is not None
            groups=counts.groupby('Split',observed=True,sort=False) if split else [(None,counts)]
            blocks=[]
            for level,part in groups:
                lines=[f'{g}: {pct:.2f}% {n/1000:.2f}k'
                       for g,pct,n in zip(part.ColorValue,part.percent,part.n)]
                blocks.append({'Split':level,'label':'\n'.join(lines)} if split else {'label':'\n'.join(lines)})
            blocks=pd.DataFrame(blocks)
            if split:
                # Keep R's factor level order for the facet panels.
                blocks['Split']=pd.Categorical(blocks.Split,categories=counts.Split.cat.categories,ordered=True)
            blocks['_x']=float(drawn[xcol].max())-count_position
            blocks['_y']=float(drawn[ycol].max())
            p=p+geom_text(blocks,aes('_x','_y',label='label'),inherit_aes=False,ha='left',va='top',
                          size=count_size*_PT,lineheight=1.25,color='#333333')
        p=p+guides(color=guide_legend(override_aes={'size':4,'alpha':1}))
    if prepared['split_by'] is not None:
        p=p+facet_wrap('~Split',ncol=facet_n_columns or min(4,frame.Split.nunique()))
    dim_names=prepared.get('dim_names',[f"{prepared['reduction']}_1",f"{prepared['reduction']}_2"])
    p=p+theme_sctidy(base_size=12)+theme(legend_position=legend_position,aspect_ratio=1,
        legend_key_size=14)
    if axis_labels:
        return finish(p+labs(color=prepared['color_name'],x=dim_names[0],y=dim_names[1]))
    # R labs(x = NULL, y = NULL): no axis titles (plotnine keeps mapping names for None).
    return finish(p+labs(color=prepared['color_name'])+theme(axis_title=element_blank()))


_PT = 72.27 / 25.4   # ggplot2 .pt: text size in mm -> points


def _colors(colors):
    from matplotlib.colors import is_color_like
    if isinstance(colors,str) or not len(colors) or not all(is_color_like(x) for x in colors):
        raise ValueError('provide a nonempty valid color sequence')


def _facet_values(obs, facet_column):
    """R facet_column check: one existing obs column of nonmissing, nonblank
    categorical scalar labels. Returns (string labels Series, levels); levels
    are observed categories in category order for categoricals, otherwise
    first-appearance order (R levels(droplevels(x)) / unique(x)).
    """
    import numbers
    if (not isinstance(facet_column,str) or not facet_column.strip() or
            not isinstance(obs,pd.DataFrame) or facet_column not in obs.columns):
        raise ValueError('facet_column must name one existing metadata column')
    raw=obs[facet_column]
    message='facet_column must contain non-missing, non-blank categorical labels'
    if isinstance(raw,pd.DataFrame):raise ValueError(message)
    values=raw.astype(object).to_numpy()
    missing=np.array([v is None or (not isinstance(v,(str,list,tuple,dict,set,np.ndarray)) and bool(pd.isna(v)))
                      for v in values],dtype=bool)
    if missing.any() or any(not isinstance(v,(str,numbers.Number,np.generic)) for v in values):
        raise ValueError(message)
    labels=pd.Series([str(v) for v in values],index=raw.index,dtype=object)
    if labels.str.strip().eq('').any():raise ValueError(message)
    observed=list(dict.fromkeys(labels))
    if isinstance(raw.dtype,pd.CategoricalDtype):
        present=set(observed)
        return labels,[str(c) for c in raw.cat.categories if str(c) in present]
    return labels,observed
