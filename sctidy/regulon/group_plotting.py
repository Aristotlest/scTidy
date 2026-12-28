"""Continuous cell-level regulon boxplots, with saved thresholds only."""
import warnings
from collections.abc import Mapping
import numpy as np
import pandas as pd
from anndata import AnnData
from sctidy.core._idents import resolve_groupby
from sctidy.regulon.regulon_io import _auc
from sctidy._utils.tidy_table import _table_ids as _ids
from sctidy._utils.facets import _facet_factor
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core.plot_data import _plot_data_decorator as plot_data


@plot_data
@sctidy_io
@single_threaded
def prepare_pyscenic_auc_by_group(auc, metadata, cell_type_column=None, regulon_names=None,
        *, thresholds=None, group_order=None, facet_column=None):
    """Match overlapping barcodes in metadata order; keep all original metadata.

    Native cells x regulons AUC input; missing values stay NA and valid zeros
    stay zero. No binarization, threshold estimation, or sample inference.
    Returns df and one per-regulon diagnostics table (finite-cell support,
    full range, 5-95% range and narrow-distribution flag).
    ``facet_column`` names one categorical metadata column (validated over all
    metadata rows, R factor levels); df gains a barcode-aligned ``facet_value``
    column and pooled diagnostics are unchanged.

    Parameters
    ----------
    auc : required
        Cells x regulons AUC ``pandas.DataFrame`` (unique string labels).
    metadata : required
        Barcode-indexed ``pandas.DataFrame``; only barcodes also in ``auc`` are used. AnnData or
        ``sctidy_object`` input uses its ``obs``.
    cell_type_column : default None
        Metadata column with group labels (nonblank strings or NA); levels are present categories
        or sorted labels. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded. A DataFrame records no
        identity, so it needs the column name.
    regulon_names : default None
        Sequence (not a string) of regulons to plot; absent names warn and are skipped, none
        present raises. Must be given; the ``None`` default only allows ``cell_type_column`` to be
        omitted.
    thresholds : default None
        Optional ``pandas.Series`` (unique index) or mapping regulon -> finite threshold or NA,
        drawn as a reference line.
    group_order : default None
        Optional sequence of group labels placed first in this order; absent labels warn.
    facet_column : default None
        Optional categorical metadata column; adds a barcode-aligned ``facet_value`` column used
        for faceting.

    Returns
    -------
    ``dict`` with keys ``df`` (long ``pandas.DataFrame`` with ``obs:``-prefixed metadata,
    ``cell_id``, ``cell_group``, ``regulon_name``, ``auc``, ``selected`` and optionally
    ``facet_value``) and ``diagnostics`` (``pandas.DataFrame`` with ``regulon_name``, ``n_cells``,
    ``n_valid``, ``n_plotted``, ``value_range``, ``central_range``, ``narrow``, ``threshold``). For
    a user call it is a ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see
    ``sctidy.core.plot_data``) with its plot functions as methods.

    Examples
    --------
    >>> from sctidy.regulon.group_plotting import prepare_pyscenic_auc_by_group
    >>> prepared = prepare_pyscenic_auc_by_group(auc_matrix, cell_metadata, 'celltype', ['STAT1(+)', 'IRF7(+)'], thresholds=thresholds)
    """
    _auc(auc)
    if regulon_names is None:
        raise TypeError('prepare_pyscenic_auc_by_group: regulon_names is required')
    source_object = metadata
    if isinstance(metadata, AnnData):
        metadata = metadata.obs
    if not isinstance(metadata,pd.DataFrame) or not metadata.columns.is_unique:
        raise TypeError('metadata must be a DataFrame with unique columns, AnnData or sctidy_object')
    _ids(metadata.index,'metadata index')
    cell_type_column = resolve_groupby(source_object, cell_type_column, name='cell_type_column',
                                       caller='prepare_pyscenic_auc_by_group')
    if cell_type_column not in metadata:
        raise ValueError('cell_type_column must name a metadata column')
    if isinstance(regulon_names,str):raise ValueError('regulon_names must be a sequence')
    names=list(_ids(regulon_names,'regulon_names'))
    absent=[x for x in names if x not in auc.columns]
    if absent:warnings.warn('Skipping absent regulons: '+', '.join(absent),UserWarning)
    names=[x for x in names if x in auc.columns]
    if not names:raise ValueError('no requested regulons are present')
    facets=None if facet_column is None else _facet_factor(metadata,facet_column)
    cells=metadata.index[metadata.index.isin(auc.index)]
    if not len(cells):raise ValueError('no overlapping cell barcodes')
    labels=metadata.loc[cells,cell_type_column]
    observed=list(pd.unique(labels.dropna()))
    if any(not isinstance(x,str) or not x.strip() for x in observed):
        raise ValueError('groups must be nonblank strings or NA')
    levels=([x for x in labels.cat.categories if x in observed]
        if isinstance(labels.dtype,pd.CategoricalDtype) else sorted(observed))
    if not levels:raise ValueError('no observed groups')
    if group_order is not None:
        if isinstance(group_order,str):raise ValueError('group_order must be a sequence')
        requested=list(_ids(group_order,'group_order'))
        if set(requested)-set(levels):warnings.warn('Ignoring absent requested groups',UserWarning)
        levels=[x for x in requested if x in levels]+[x for x in levels if x not in requested]
    if thresholds is not None:
        if isinstance(thresholds,pd.Series):
            if not thresholds.index.is_unique:raise ValueError('threshold index must be unique')
        elif not isinstance(thresholds,Mapping):raise TypeError('thresholds must be a Series or mapping')
    frames=[];diagnostics=[]
    for name in names:
        frame=metadata.loc[cells].copy(deep=True).add_prefix('obs:').reset_index(drop=True)
        frame['cell_id']=cells.to_numpy(copy=True)
        frame['cell_group']=pd.Categorical(labels,categories=levels,ordered=True)
        frame['regulon_name']=name
        frame['auc']=auc.loc[cells,name].to_numpy(dtype=float,na_value=np.nan)
        frame['selected']=frame.cell_group.notna() & frame.auc.notna()
        if facets is not None:
            frame['facet_value']=pd.Categorical(facets.loc[cells].astype(object),
                categories=facets.cat.categories,ordered=True)
        values=frame.auc.to_numpy();values=values[np.isfinite(values)]
        full=float(np.ptp(values)) if len(values) else np.nan
        central=float(np.diff(np.quantile(values,[.05,.95]))[0]) if len(values) else np.nan
        narrow=not np.isfinite(full) or full==0 or not np.isfinite(central) or central/full<.3
        threshold=thresholds.get(name,np.nan) if thresholds is not None else np.nan
        if threshold is None or pd.isna(threshold):threshold=np.nan
        elif isinstance(threshold,(bool,np.bool_)) or not isinstance(threshold,(int,float,np.number)) or not np.isfinite(threshold):
            raise ValueError('saved thresholds must be finite real values or NA')
        diagnostics.append(dict(regulon_name=name,n_cells=len(frame),n_valid=len(values),
            n_plotted=int(frame.selected.sum()),value_range=full,central_range=central,
            narrow=bool(narrow),threshold=threshold))
        frames.append(frame)
    return dict(df=pd.concat(frames,ignore_index=True),diagnostics=pd.DataFrame(diagnostics))


def _narrow(values):
    values=values[np.isfinite(values)]
    full=float(np.ptp(values)) if len(values) else np.nan
    central=float(np.diff(np.quantile(values,[.05,.95]))[0]) if len(values) else np.nan
    return not np.isfinite(full) or full==0 or not np.isfinite(central) or central/full<.3


@sctidy_io
@single_threaded
def plot_pyscenic_auc_by_group(prepared, *, warning_label='Narrow activity distribution'):
    """Return a named dict of native plotnine plots, one per requested regulon.

    A df prepared with facet_column is drawn with facet_wrap(~facet_value);
    the pooled narrow warning is then replaced by warnings recomputed within
    each observed facet stratum, as in R.

    Parameters
    ----------
    prepared : required
        ``dict`` returned by ``prepare_pyscenic_auc_by_group``.
    warning_label : default 'Narrow activity distribution'
        String annotation shown on plots (or facets) flagged as narrow.

    Returns
    -------
    ``dict`` mapping regulon name -> ``plotnine.ggplot``.

    Examples
    --------
    >>> from sctidy.regulon.group_plotting import plot_pyscenic_auc_by_group
    >>> plots = plot_pyscenic_auc_by_group(prepared)
    """
    if not isinstance(warning_label,str):raise ValueError('warning_label must be a string')
    from plotnine import ggplot,aes,geom_boxplot,labs,theme_bw,theme,element_text,geom_hline,annotate,scale_fill_manual
    faceted='facet_value' in prepared['df'].columns
    plots={}
    for row in prepared['diagnostics'].itertuples(index=False):
        frame=prepared['df'].loc[prepared['df'].regulon_name.eq(row.regulon_name)].copy()
        groups = list(frame.cell_group.cat.categories) if isinstance(frame.cell_group.dtype, pd.CategoricalDtype) else list(pd.unique(frame.cell_group))
        from sctidy.plotting.palettes import category_colors
        palette = category_colors(groups)
        p=(ggplot(frame,aes('cell_group','auc',fill='cell_group'))
           +geom_boxplot(alpha=.7,outlier_size=1,na_rm=True)
           +scale_fill_manual(values=palette, limits=groups, drop=False)
           +labs(title=row.regulon_name,x=None,y='AUC value',fill=None)
           +theme_bw(base_size=14)+theme(legend_position='none',
               axis_text_x=element_text(rotation=45,ha='right'),plot_title=element_text(ha='center',weight='bold')))
        if np.isfinite(row.threshold):
            p=(p+geom_hline(yintercept=row.threshold,color='red',linetype='dashed',size=1)
               +annotate('text',x=np.inf,y=row.threshold,label=f'{row.threshold:.3f}',ha='right',va='bottom',size=10))
        if row.narrow and not faceted:
            p=p+annotate('text',x=np.inf,y=np.inf,label=warning_label,ha='right',va='top',color='orange',size=10)
        if faceted:
            from plotnine import geom_text,facet_wrap
            levels=list(frame.facet_value.cat.categories)
            flagged=[v for v,piece in frame.groupby('facet_value',observed=True,sort=True)
                     if _narrow(piece.auc.to_numpy(dtype=float))]
            if flagged:
                marks=pd.DataFrame({'facet_value':pd.Categorical(flagged,categories=levels,ordered=True),
                    '_x':np.inf,'_y':np.inf})
                p=p+geom_text(marks,aes(x='_x',y='_y'),label=warning_label,inherit_aes=False,
                    ha='right',va='top',color='orange',size=10)
            p=p+facet_wrap('facet_value')
        plots[row.regulon_name]=p
    return plots
