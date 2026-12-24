"""QC display from existing cell metadata and explicit saved outlier flags."""
import numpy as np
import pandas as pd
from sctidy._utils.tidy_table import _real_values as _numeric, _table_ids as _ids
from sctidy._utils.checks import _real
from sctidy.plotting._plotnine_compat import free_facet_wrap
from sctidy.core._threads import single_threaded
from sctidy.core.plot_data import _plot_data_decorator as plot_data


@plot_data
@single_threaded
def prepare_qc_plots(metadata, qc_table=None):
    """Return metadata with exact barcode-aligned saved flags; no QC detection.

    qc_table columns: cell_id, is_outlier (bool/nullable bool). Missing flag rows
    and NA flags default to False, matching R. Original metadata are preserved.

    Parameters
    ----------
    metadata : required
        ``pandas.DataFrame`` of cell metadata with unique columns and a valid cell-ID index; must
        not already contain ``cell_id`` or ``is_outlier``.
    qc_table : default None
        Optional DataFrame with columns ``cell_id`` and boolean (or nullable boolean)
        ``is_outlier``, for example the ``qc_table`` from ``filter_qc_mad``. ``None`` sets all
        flags to ``False``.

    Returns
    -------
    ``pandas.DataFrame`` copy of ``metadata`` with ``cell_id`` (first column) and ``is_outlier``
    added. For a user call it is a ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see
    ``sctidy.core.plot_data``) with its plot functions as methods.

    Examples
    --------
    >>> from sctidy.qc.plotting import prepare_qc_plots
    >>> qc_plot_table = prepare_qc_plots(adata.obs, qc_table=qc_result['qc_table'])
    """
    if not isinstance(metadata,pd.DataFrame) or not metadata.columns.is_unique:
        raise TypeError('metadata must be a DataFrame with unique columns')
    _ids(metadata.index,'metadata index')
    if 'cell_id' in metadata or 'is_outlier' in metadata:
        raise ValueError('metadata cell_id/is_outlier columns conflict with plot keys')
    out=metadata.copy(deep=True)
    out.insert(0,'cell_id',metadata.index.to_numpy(copy=True))
    out['is_outlier']=False
    if qc_table is not None:
        if not isinstance(qc_table,pd.DataFrame) or not {'cell_id','is_outlier'}<=set(qc_table):
            if isinstance(qc_table,pd.DataFrame) and 'cell' in qc_table:
                from sctidy.core._api_utils import check_renamed
                check_renamed(['cell'],where='qc_table')
            raise ValueError('qc_table requires cell_id and is_outlier')
        _ids(qc_table.cell_id,'qc_table cell_id')
        if not pd.api.types.is_bool_dtype(qc_table.is_outlier.dtype):
            raise ValueError('saved is_outlier flags must be boolean or nullable boolean')
        flags=qc_table.set_index('cell_id').is_outlier.astype('boolean').reindex(metadata.index).fillna(False)
        out['is_outlier']=flags.to_numpy(dtype=bool)
    out.attrs['qc_display_only']=True
    return out


def _style(point_size,point_alpha):
    size=_real(point_size,'point_size');alpha=_real(point_alpha,'point_alpha')
    if size<0 or not 0<alpha<=1:raise ValueError('invalid point size/alpha')
    return size,alpha


def _columns(table,columns):
    for col in columns:
        if not isinstance(col,str) or col not in table:
            from sctidy.core._api_utils import check_renamed
            check_renamed([col])
            raise ValueError('missing QC metric column')
        _numeric(table[col],col)


def _plot_facet(table,facet_column):
    """R facet_column: one categorical metadata column; return (labels, levels).

    Levels follow R factor(..., levels=droplevels levels or unique observed).
    """
    from sctidy._utils.facets import _facet_labels, _facet_levels
    labels,categories=_facet_labels(table,facet_column)
    return labels,_facet_levels(categories,labels)


@single_threaded
def plot_qc_scatter(table, *, x='nCount_RNA',y='nFeature_RNA',point_size=.8,point_alpha=.7,
        facet_column=None):
    """Before/after comparison without actually removing cells from input.

    ``facet_column`` (R facet_wrap(.plot_facet) on both before/after panels)
    names one categorical metadata column; panels become facet rows x stage
    columns (Before | After), keeping R's left/right before-after layout.

    Parameters
    ----------
    table : required
        DataFrame from ``prepare_qc_plots`` (needs ``is_outlier`` and the metric columns).
    x : default 'nCount_RNA'
        Numeric column for the x axis.
    y : default 'nFeature_RNA'
        Numeric column for the y axis.
    point_size : default 0.8
        Point size (>= 0).
    point_alpha : default 0.7
        Point transparency in (0, 1].
    facet_column : default None
        Optional categorical column; panels become facet rows x stage columns.

    Returns
    -------
    plotnine ``ggplot``.

    Examples
    --------
    >>> from sctidy.qc.plotting import plot_qc_scatter
    >>> fig = plot_qc_scatter(qc_plot_table, x='nCount_RNA', y='nFeature_RNA')
    """
    _columns(table,[x,y]);size,alpha=_style(point_size,point_alpha)
    if facet_column is not None:labels,levels=_plot_facet(table,facet_column)
    before=table.copy(deep=True);before['_stage']='Before filtering'
    after=table.loc[~table.is_outlier].copy();after['_stage']='After filtering'
    frame=pd.concat([before,after],ignore_index=True)
    frame['_stage']=pd.Categorical(frame._stage,categories=['Before filtering','After filtering'],ordered=True)
    frame['_outlier']=pd.Categorical(frame.is_outlier.map({False:'False',True:'True'}),categories=['False','True'])
    if facet_column is not None:
        keep=~table.is_outlier.to_numpy(dtype=bool)
        frame['_plot_facet']=pd.Categorical(np.concatenate([labels.to_numpy(),labels.to_numpy()[keep]]),
            categories=levels,ordered=True)
    from plotnine import ggplot,aes,geom_point,facet_wrap,facet_grid,scale_color_manual,theme_classic,labs
    panels=facet_wrap('~_stage',ncol=2) if facet_column is None else facet_grid('_plot_facet ~ _stage')
    return (ggplot(frame,aes(x,y,color='_outlier'))+geom_point(size=size,alpha=alpha,na_rm=True)
        +panels+scale_color_manual(values={'False':'#4DBBD5','True':'#E64B35'},name='Outlier')
        +theme_classic()+labs(x=x,y=y))


@single_threaded
def plot_qc_metrics(table, *, qc_columns=('nFeature_RNA','nCount_RNA','pct_mt'),
        batch_column='sample_id',plot_type='violin',facet_n_columns=None,point_size=.2,point_alpha=.7,random_seed=0,
        facet_column=None,raw_limits=None):
    """QC metrics, grouped by existing flags; never normalize or detect outliers.

    R violin keeps metrics on a shared value axis, optionally facets batches
    (panel order as ggplot2: factor levels, otherwise sorted values);
    density facets metrics (or metric rows x batch columns) with free scales;
    with batches every panel has its own x axis (R's facet_grid shares x down
    a column) and the batches of one metric share its x range.
    ``facet_column`` (R) names one categorical metadata column and replaces the
    panel layout with facet_wrap over [metric (density only), batch, facet],
    scales='free', ncol=facet_n_columns.
    Sparse/constant density groups follow plotnine's warnings, never fabricated.
    ``raw_limits`` (density only, display only) cuts the x axis of long-tailed
    metrics: their curves are the densities of all cells evaluated on the cut
    range, and the caption gives the range and the number of cells beyond it.

    Parameters
    ----------
    table : required
        DataFrame from ``prepare_qc_plots``.
    qc_columns : default ('nFeature_RNA', 'nCount_RNA', 'pct_mt')
        Sequence (not a string) of unique numeric metric columns.
    batch_column : default 'sample_id'
        Column without missing values; violin plots facet by batch, density plots use metric rows x
        batch columns, each panel with its own x axis and one x range per metric. ``None`` draws
        all cells as one batch; a column absent from the table raises.
    plot_type : default 'violin'
        ``'violin'`` or ``'density'``.
    facet_n_columns : default None
        Positive integer number of facet columns, or ``None`` for the plotnine default.
    point_size : default 0.2
        Size of jittered points on violin plots (>= 0; ``0`` draws no points). Validated but not
        drawn for density plots.
    point_alpha : default 0.7
        Value in (0, 1]; used as the fill transparency of density curves (violin points use a fixed
        alpha).
    random_seed : default 0
        Non-bool integer in [0, 2**32) for the jitter positions.
    facet_column : default None
        Optional categorical column; replaces the panel layout with a facet over [metric (density
        only), batch, facet] with free scales.
    raw_limits : default None
        Density plots only. ``None`` draws the full range (as in R); ``'auto'`` cuts the x axis of
        each metric with a long tail at Q3 + 3 IQR plus 5% (only when values lie beyond it); or
        ``{metric: (min, max)}`` x ranges in raw units (``run_qc_report`` passes the ranges of its
        overview figures). Metrics whose range covers all their values are drawn unchanged.

    Returns
    -------
    plotnine ``ggplot``.

    Examples
    --------
    >>> from sctidy.qc.plotting import plot_qc_metrics
    >>> fig = plot_qc_metrics(qc_plot_table, batch_column='sample', plot_type='violin')
    """
    if isinstance(qc_columns,str):raise ValueError('qc_columns must be a sequence')
    columns=list(_ids(qc_columns,'qc_columns'));_columns(table,columns)
    size,alpha=_style(point_size,point_alpha)
    if plot_type not in ('violin','density'):raise ValueError('plot_type must be violin or density')
    if facet_n_columns is not None:
        from sctidy._utils.checks import _positive_integral as _positive_int
        _positive_int(facet_n_columns,'facet_n_columns')
    if isinstance(random_seed,(bool,np.bool_)) or not isinstance(random_seed,(int,np.integer)) or not 0<=random_seed<2**32:
        raise ValueError('random_seed must be a non-bool integer in [0,2**32)')
    if batch_column is not None:
        if batch_column not in table:
            from sctidy.qc.filtering import _missing_batch
            raise _missing_batch(batch_column)
        if table[batch_column].isna().any():raise ValueError('invalid batch column')
    if isinstance(raw_limits,str) and raw_limits=='auto':
        raw_limits=_tail_limits(table,columns)
    else:
        raw_limits=_raw_limits_arg(raw_limits)
    if raw_limits and plot_type!='density':raise ValueError("raw_limits applies to plot_type='density' only")
    if facet_column is not None:labels,levels=_plot_facet(table,facet_column)
    ids=['cell_id','is_outlier']+([batch_column] if batch_column is not None else [])
    frame=table[ids+columns].melt(id_vars=ids,value_vars=columns,var_name='metric',value_name='value')
    frame['metric']=pd.Categorical(frame.metric,categories=columns,ordered=True)
    frame['_outlier']=pd.Categorical(frame.is_outlier.map({False:'False',True:'True'}),categories=['False','True'],ordered=True)
    if batch_column is not None:
        # R facets order batches like ggplot2 ulevels: factor levels, else sorted (C collation).
        from sctidy._utils.facets import _r_levels
        frame['_batch']=pd.Categorical(frame[batch_column],categories=_r_levels(table[batch_column]),ordered=True)
    if facet_column is not None:
        # melt stacks value_vars column-major: one full cell block per metric.
        frame['_plot_facet']=pd.Categorical(np.tile(labels.to_numpy(),len(columns)),categories=levels,ordered=True)
    from plotnine import (ggplot,aes,geom_violin,geom_point,position_jitter,geom_density,
        scale_fill_manual,scale_color_manual,theme_classic,labs)
    colors={'False':'#4DBBD5','True':'#E64B35'}
    if plot_type=='violin':
        p=ggplot(frame,aes('metric','value',fill='_outlier'))+geom_violin(scale='width',trim=True,color='none',alpha=.8,na_rm=True)
        if size>0:p=p+geom_point(aes(color='_outlier'),position=position_jitter(width=.15,height=0,random_state=np.random.RandomState(int(random_seed))),size=size,alpha=.35,show_legend=False,na_rm=True)
        if batch_column is not None:p=p+free_facet_wrap('~_batch',scales='free_y',ncol=facet_n_columns)
        p=p+labs(x=None,y='Value',title='QC metrics violin plot')
    else:
        # Long-tailed metrics: densities of all cells evaluated on the cut x range only.
        limits={}
        for metric,(lo,hi) in (raw_limits or {}).items():
            v=frame.value[frame.metric==metric].to_numpy(dtype=float)
            v=v[np.isfinite(v)]
            if metric in columns and v.size and (v.max()>hi or v.min()<lo):limits[metric]=(lo,hi)
        keys=['metric']+(['_batch'] if batch_column is not None else [])+(['_plot_facet'] if facet_column is not None else [])+['_outlier']
        curves,caption=_density_curves(frame,keys,limits,alpha) if limits else (None,None)
        # The plot keeps R's long data; geom_density draws only the metrics that are not cut.
        p=ggplot(frame,aes('value',fill='_outlier',color='_outlier'))
        if not limits:p=p+geom_density(alpha=alpha,size=.8,na_rm=True)
        elif not frame.metric.isin(list(limits)).all():
            p=p+geom_density(data=frame[~frame.metric.isin(list(limits))],alpha=alpha,size=.8,na_rm=True)
        if curves is not None:p=p+curves
        if caption is not None:p=p+labs(caption=caption)
        p=p+_metric_x_span(frame,keys[:-1],limits)
        if batch_column is None:p=p+free_facet_wrap('~metric',scales='free',ncol=facet_n_columns)
        else:
            # Metric rows x batch columns as R's facet_grid(metric ~ batch), but each panel has its
            # own x axis (a grid shares x down a column, which squeezes the small-valued metrics);
            # the batches of one metric keep a common x range through _metric_x_span.
            p=p+free_facet_wrap(['metric','_batch'],scales='free',ncol=len(frame._batch.cat.categories))
        p=p+labs(x='Value',y='Density',title='QC metrics density plot')
    if facet_column is not None:
        # R adds a second facet_wrap, which replaces the branch-specific facet.
        panel_columns=(['metric'] if plot_type=='density' else [])+(['_batch'] if batch_column is not None else [])+['_plot_facet']
        p=p+free_facet_wrap(panel_columns,scales='free',ncol=facet_n_columns)
    return p+scale_fill_manual(values=colors,name='Outlier')+scale_color_manual(values=colors,name='Outlier')+theme_classic()


_CUT_COLOR = '#E64B35'


def _overview_thresholds(thresholds):
    """R seurat_qc_overview_thresholds: None / thresholds table / {metric: (min, max)}
    -> DataFrame(metric, batch, lower, upper) on the raw scale (NaN = no bound)."""
    cols = ['metric', 'batch', 'lower', 'upper']
    if thresholds is None:
        return pd.DataFrame({c: pd.Series(dtype=object if c in ('metric', 'batch') else float) for c in cols})
    if isinstance(thresholds, pd.DataFrame):
        if not {'metric', 'lower', 'upper'} <= set(thresholds):
            raise ValueError('thresholds table needs columns metric, lower and upper')
        batch = thresholds['batch'] if 'batch' in thresholds else pd.Series([None] * len(thresholds))
        return pd.DataFrame({'metric': thresholds['metric'].astype(str).to_numpy(),
                             'batch': [None if pd.isna(b) else str(b) for b in batch],
                             'lower': pd.to_numeric(thresholds['lower']).to_numpy(float),
                             'upper': pd.to_numeric(thresholds['upper']).to_numpy(float)})
    from sctidy.qc.filtering import _r_fixed_thresholds
    fixed = _r_fixed_thresholds(thresholds, None)
    return pd.DataFrame({'metric': list(fixed), 'batch': [None] * len(fixed),
                         'lower': [np.nan if lo is None else float(lo) for lo, _ in fixed.values()],
                         'upper': [np.nan if hi is None else float(hi) for _, hi in fixed.values()]})


def _plotted(column, values, log_columns, sqrt_columns=()):
    v = np.asarray(values, dtype=float)
    if column in log_columns:
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.log10(v + 1.)
    if column in sqrt_columns:
        with np.errstate(invalid='ignore'):
            return np.sqrt(v)
    return v


def _sqrt_display(obs, sqrt_columns, log_columns):
    """Columns drawn on a square-root axis: requested, not log-drawn, numeric and >= 0."""
    if sqrt_columns is None:
        return []
    if isinstance(sqrt_columns, str):
        sqrt_columns = [sqrt_columns]
    out = []
    for column in dict.fromkeys(sqrt_columns):
        if column in log_columns or column not in obs:
            continue
        v = pd.to_numeric(obs[column], errors='coerce').to_numpy(dtype=float, na_value=np.nan)
        if not (v < 0).any():
            out.append(column)
    return out


def _sqrt_breaks(lo, hi):
    """Tick positions (plotted scale) and raw labels for a square-root axis on [lo, hi]:
    0 and 1-2-5 steps, thinned so neighbouring ticks stay at least 10% of the axis apart."""
    lo, hi = max(float(lo), 0.), float(hi)
    if not np.isfinite(hi) or hi <= lo:
        return None
    raw = [0.] + [m * 10. ** k for k in range(-3, 7) for m in (1., 2., 5.)]
    raw = [r for r in raw if lo * lo - 1e-12 <= r <= hi * hi + 1e-12]
    gap, kept = .1 * (hi - lo), []
    for r in raw:
        if not kept or np.sqrt(r) - np.sqrt(kept[-1]) >= gap:
            kept.append(r)
    if len(kept) < 2:
        return None
    return [float(np.sqrt(r)) for r in kept], [f'{r:g}' for r in kept]


def _overview_limits(obs, columns, log_columns=(), thresholds=None, sqrt_columns=()):
    """R seurat_qc_overview_limits: per-column (min, max) on the plotted scale covering
    the data and the finite thresholds, so before/after figures share their axes."""
    thr = _overview_thresholds(thresholds)
    out = {}
    for column in [c for c in columns if c in obs]:
        sel = thr.metric == column
        v = np.concatenate([obs[column].to_numpy(dtype=float, na_value=np.nan),
                            thr.lower[sel].to_numpy(float), thr.upper[sel].to_numpy(float)])
        v = _plotted(column, v, log_columns, sqrt_columns)
        v = v[np.isfinite(v)]
        if v.size:
            out[column] = (float(v.min()), float(v.max()))
    return out


def _overview_raw_limits(obs, columns, thresholds=None):
    """Raw-unit x range for long-tailed columns: up to max(Q3 + 3 IQR, finite cutoffs) plus 5%,
    never beyond the data and cutoffs; (min, max) when nothing is cut. Display only."""
    thr = _overview_thresholds(thresholds)
    out = {}
    for column in [c for c in columns if c in obs]:
        v = pd.to_numeric(obs[column], errors='coerce').to_numpy(dtype=float, na_value=np.nan)
        v = v[np.isfinite(v)]
        if not v.size:
            continue
        sel = thr.metric == column
        cuts = np.concatenate([thr.lower[sel].to_numpy(float), thr.upper[sel].to_numpy(float)])
        cuts = cuts[np.isfinite(cuts)]
        lo = float(min(v.min(), cuts.min())) if cuts.size else float(v.min())
        full = float(max(v.max(), cuts.max())) if cuts.size else float(v.max())
        q1, q3 = np.quantile(v, [.25, .75])
        want = max(float(q3 + 3. * (q3 - q1)), float(cuts.max()) if cuts.size else -np.inf)
        hi = want + .05 * (want - lo)
        out[column] = (lo, hi) if lo < hi < full else (lo, full)
    return out


def _tail_limits(obs, columns, thresholds=None, keep=()):
    """``_overview_raw_limits`` for the columns whose long tail is cut (x range ends below the
    data maximum), plus the columns in ``keep``. Display only."""
    out = {}
    for column, (lo, hi) in _overview_raw_limits(obs, columns, thresholds).items():
        if not lo < hi:                      # constant column: nothing to cut
            continue
        v = pd.to_numeric(obs[column], errors='coerce').to_numpy(dtype=float, na_value=np.nan)
        if column in keep or (np.isfinite(v).any() and hi < np.nanmax(v[np.isfinite(v)])):
            out[column] = (lo, hi)
    return out


def _raw_limits_arg(value, name='raw_limits'):
    """None, or {column: (min, max)} with finite min < max (floats)."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f'{name} must be None or a dict of (min, max)')
    out = {}
    for key, lim in value.items():
        try:
            lo, hi = (float(x) for x in lim)
        except (TypeError, ValueError):
            raise ValueError(f'{name}[{key!r}] must be (min, max)') from None
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValueError(f'{name}[{key!r}] must be finite with min < max')
        out[key] = (lo, hi)
    return out


def _density_curves(frame, keys, limits, alpha):
    """Density curves of the long-tailed metrics evaluated on their cut x range.

    The kernel density uses all cells of a group (plotnine ``geom_density`` defaults: gaussian,
    bw nrd0, n 1024) and is evaluated on [min, max] of ``limits[metric]`` only, so the panel's
    free x axis covers the bulk of the cells. Returns (layer or None, caption or None).
    """
    from plotnine import aes, geom_area
    from plotnine.stats.stat_density import compute_density
    params = dict(kernel='gau', bw='nrd0', adjust=1, cut=3, gridsize=None, n=1024,
                  clip=(-np.inf, np.inf), bounds=(-np.inf, np.inf))
    parts, notes = [], []
    for metric, (lo, hi) in limits.items():
        rows = frame[frame.metric == metric]
        v = rows.value.to_numpy(dtype=float)
        beyond = int(((v > hi) | (v < lo)).sum())
        notes.append(f'{metric} at {_fmt(lo)} to {_fmt(hi)} ({beyond} cells beyond)')
        for group, part in rows.groupby(keys, observed=True, sort=False):
            curve = compute_density(part.value.to_numpy(dtype=float), None, (lo, hi), params)
            if len(curve):
                curve = curve[['x', 'density']].rename(columns={'x': 'value'})
                for key, level in zip(keys, group if isinstance(group, tuple) else (group,)):
                    curve[key] = pd.Categorical([level] * len(curve),
                                                categories=frame[key].cat.categories,
                                                ordered=frame[key].cat.ordered)
                parts.append(curve)
    if not parts:
        return None, None
    curves = pd.concat(parts, ignore_index=True)
    layer = geom_area(curves, aes('value', 'density', fill='_outlier', color='_outlier'),
                      inherit_aes=False, alpha=alpha, size=.8, position='identity')
    return layer, 'x axis cut for long tails: ' + '; '.join(notes)


def _metric_x_span(frame, panels, limits):
    """Invisible layer giving every panel of a metric the same x range: the cut range for
    ``limits`` metrics, the finite data range across all panels otherwise."""
    from plotnine import aes, geom_blank
    parts = []
    for metric, rows in frame.groupby('metric', observed=True, sort=False):
        v = rows.value.to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        if metric in limits:
            span = limits[metric]
        elif v.size:
            span = (float(v.min()), float(v.max()))
        else:
            continue
        cells = rows[panels].drop_duplicates()
        parts.append(pd.concat([cells.assign(value=x) for x in span], ignore_index=True))
    if not parts:
        return geom_blank()
    return geom_blank(pd.concat(parts, ignore_index=True), aes(x='value'), inherit_aes=False)


def _fmt(v):
    return 'none' if pd.isna(v) else f'{v:.4g}'


@single_threaded
def plot_qc_overview(data, *, qc_columns=('nFeature_RNA', 'nCount_RNA', 'pct_mt'),
        log_columns=('nFeature_RNA', 'nCount_RNA'), sqrt_columns=('pct_mt',), thresholds=None,
        batch_column='sample_id', scatter_x='nCount_RNA', scatter_y='nFeature_RNA', color_column='pct_mt',
        title=None, metric_limits=None, raw_limits=None, bins=50, point_size=.3, point_alpha=.5,
        axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300):
    """R plot_qc_overview: QC distributions with cutoffs plus scatters in one row.

    One panel per QC metric on the raw scale (``<metric> (raw scale)``) with a
    histogram and density curve (one density curve per batch with
    ``batch_column``) and dashed cutoff lines; subtitle ``cutoff <lower> to
    <upper>`` (``per-batch cutoffs`` with several rows) and ``outside k of n
    (p%)`` for the valid cells. When a metric has a long tail (values beyond
    Q3 + 3 IQR plus 5%), and always for ``sqrt_columns`` (default ``pct_mt``),
    the x axis ends at max(Q3 + 3 IQR, cutoffs) plus 5%, so a few high values do
    not squeeze the bulk of cells against zero; the histogram bins cover that
    range, the density uses all cells and the x label gives the number of cells
    beyond the axis. Then grey scatters of ``scatter_x`` vs ``scatter_y`` (titled with
    ``title`` and the cell count) and of ``scatter_x`` vs ``color_column``, the
    latter with a least-squares line on the drawn axes and Pearson r / Spearman
    rho in the subtitle; scatter axes use log10(x + 1) for ``log_columns`` and a
    square-root axis with raw-unit ticks for ``sqrt_columns``. Cutoff lines are
    red, or coloured per batch as the density curves when thresholds are per
    batch. Cutoffs are always given on the raw scale; transformed axes are
    display only (R draws the distributions on the log scale and colours the
    first scatter). Read-only.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` with the QC metrics in ``obs``.
    qc_columns : default ('nFeature_RNA', 'nCount_RNA', 'pct_mt')
        Sequence of unique numeric obs columns, one raw-scale distribution panel each.
    log_columns : default ('nFeature_RNA', 'nCount_RNA')
        Columns drawn on log10(x + 1) in the scatters.
    sqrt_columns : default ('pct_mt',)
        Long-tailed columns: drawn on a square-root axis with raw-value tick labels in the
        scatters, and their distribution panel x axis is always cut at max(Q3 + 3 IQR, cutoffs)
        plus 5%; ignored for columns in ``log_columns``, absent from ``obs`` or with negative
        values. ``None`` or ``()`` keeps the raw scatter scale; other distribution panels are still
        cut when they have a long tail.
    thresholds : default None
        ``None`` (no lines), the ``thresholds`` table returned by ``filter_qc_mad`` /
        ``run_qc_report``, or ``{metric: (min, max)}`` on the raw scale (``None`` = no bound).
    batch_column : default 'sample_id'
        Obs column; one density curve (and cutoff line colour) per batch. ``None`` draws one curve
        for all cells; a column absent from ``obs`` raises.
    scatter_x : default 'nCount_RNA'
        Numeric obs column for the scatter x axis.
    scatter_y : default 'nFeature_RNA'
        Numeric obs column for the first scatter y axis.
    color_column : default 'pct_mt'
        Numeric obs column on the y axis of the second scatter (with a linear fit and
        correlations); that scatter is skipped when the column is absent, ``None``, or equal to
        ``scatter_x``/``scatter_y``.
    title : default None
        Optional figure title (shown with the cell count above the first scatter).
    metric_limits : default None
        Optional ``{column: (min, max)}`` axis ranges on the plotted (scatter) scale, used to share
        axes between a before and an after figure; distribution panels not in ``raw_limits`` use
        the same ranges converted back to raw units.
    raw_limits : default None
        Optional ``{column: (min, max)}`` x ranges of the distribution panels in raw units, to
        share the cut ranges between a before and an after figure; ``None`` cuts ``sqrt_columns``
        and every long-tailed metric from this figure's data and cutoffs; ``{}`` draws every panel
        over its full range.
    bins : default 50
        Positive number of histogram bins.
    point_size : default 0.3
        Scatter point size (>= 0).
    point_alpha : default 0.5
        Scatter point transparency in (0, 1].
    axis_labels : default True
        Set to False to hide axis titles, ticks and tick labels without changing limits.
    legend_position : default 'right'
        Position of visible legends (right, left, top, bottom or none). Only the final batch guide
        is moved. Other panel guides remain hidden.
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
    plotnine composition (``Beside``, one row: the metric panels then the scatters), sized ``(4.4 *
    n_panels (+ 1 with batch_column), 4.6)`` inches; change it with ``fig &
    plotnine.theme(figure_size=(w, h))`` or ``fig.save(path, width=w, height=h)`` (no 25-inch
    limit).

    Examples
    --------
    >>> from sctidy.qc.plotting import plot_qc_overview
    >>> fig = plot_qc_overview(adata, thresholds={'pct_mt': (None, 20)}, title='before QC')
    >>> fig = plot_qc_overview(adata, thresholds={'pct_mt': (None, 20)}, title='before QC', show=False, save='figure.png')
    """
    from sctidy.plotting._plotnine_compat import _plot_output_options
    finish = _plot_output_options(title, axis_labels, legend_position, figsize, show, save, dpi,
                                  add_title=False)
    from functools import reduce
    from sctidy.qc.filtering import _r_native
    from scipy import stats
    from plotnine import (ggplot, aes, geom_histogram, geom_density, geom_vline, geom_hline, scale_color_manual,
                          geom_point, geom_abline, coord_cartesian, scale_x_continuous,
                          scale_y_continuous, theme, theme_classic, labs, after_stat)
    a = _r_native(data)
    if isinstance(qc_columns, str) or not len(qc_columns):
        raise ValueError('qc_columns must be a non-empty sequence of unique names')
    qc_columns = list(_ids(qc_columns, 'qc_columns'))
    if isinstance(log_columns, str):
        log_columns = [log_columns]
    log_columns = list(log_columns)
    sqrt_columns = _sqrt_display(a.obs, sqrt_columns, log_columns)
    size, alpha = _style(point_size, point_alpha)
    if isinstance(bins, (bool, np.bool_)) or not isinstance(bins, (int, float, np.integer, np.floating)) \
            or not np.isfinite(bins) or bins < 1:
        raise ValueError('bins must be one positive number')
    if metric_limits is not None and not isinstance(metric_limits, dict):
        raise ValueError('metric_limits must be None or a dict of (min, max)')
    metric_limits = metric_limits or {}
    raw_limits = _raw_limits_arg(raw_limits)
    if title is not None and not isinstance(title, str):
        raise ValueError('title must be None or one string')
    obs = a.obs
    if color_column is not None and color_column not in obs:
        color_column = None
    needed = list(dict.fromkeys(qc_columns + [scatter_x, scatter_y]
                                + ([color_column] if color_column is not None else [])))
    absent = [c for c in needed + ([batch_column] if batch_column is not None else []) if c not in obs]
    if absent:
        from sctidy.core._api_utils import check_renamed
        from sctidy.qc.filtering import _missing_batch
        check_renamed(absent)
        if absent == [batch_column]:
            raise _missing_batch(batch_column)
        raise ValueError(f'The following columns are missing from obs: {", ".join(absent)}')
    for column in needed:
        _numeric(obs[column], column)
    thr = _overview_thresholds(thresholds)
    batch = None
    if batch_column is not None:
        batch = obs[batch_column].astype(str).to_numpy()
        batch_levels = list(pd.unique(batch))
        from sctidy.plotting.palettes import sctidy_palette
        batch_colors = dict(zip(batch_levels, sctidy_palette(len(batch_levels), 'topic_regulatory')))

    def axis_label(column):
        if column in log_columns:
            return f'log10({column} + 1)'
        return f'{column} (sqrt axis)' if column in sqrt_columns else column

    def plotted(column, values):
        return _plotted(column, values, log_columns, sqrt_columns)

    def sqrt_ticks(column, values):
        # Raw-unit ticks on the axis range (shared limits when given, else the data).
        lim = metric_limits.get(column)
        if lim is None:
            v = np.asarray(values, dtype=float)
            v = v[np.isfinite(v)]
            lim = (v.min(), v.max()) if v.size else None
        return None if lim is None else _sqrt_breaks(*lim)

    zoom = (_tail_limits(obs, qc_columns, thresholds, keep=sqrt_columns) if raw_limits is None
            else raw_limits)

    def raw_range(column):
        # Raw-unit x range: raw_limits / the long-tail zoom, else metric_limits converted back.
        if column in zoom:
            return zoom[column]
        lim = metric_limits.get(column)
        if lim is None:
            return None
        lim = np.asarray(lim, dtype=float)
        if column in log_columns:
            return tuple(10. ** lim - 1.)
        return tuple(lim ** 2) if column in sqrt_columns else tuple(lim)

    def metric_panel(column, legend):
        # Distribution on the raw scale, cutoffs in raw units.
        values = obs[column].to_numpy(dtype=float, na_value=np.nan)
        df = pd.DataFrame({'value': values})
        th = thr[thr.metric == column].reset_index(drop=True)
        lim = raw_range(column)
        # Zoomed (long-tailed) columns: bins span the drawn range, the density still uses all cells.
        width = (dict(binwidth=(lim[1] - lim[0]) / bins, boundary=lim[0])
                 if column in zoom and lim[1] > lim[0] else dict(bins=int(bins)))
        if batch is None:
            p = (ggplot(df, aes('value'))
                 + geom_histogram(aes(y=after_stat('density')), fill='#CCCCCC', color='none',
                                  na_rm=True, **width)
                 + geom_density(color='#3C5488', size=.7, na_rm=True))
        else:
            df['batch'] = pd.Categorical(batch, categories=batch_levels)
            p = (ggplot(df, aes('value', color='batch')) + geom_density(size=.7, na_rm=True)
                 + labs(color=batch_column) + scale_color_manual(values=batch_colors, limits=batch_levels, drop=False))
        valid = ~np.isnan(values)
        subtitle = f'n = {int(valid.sum())}'
        if len(th):
            outside = np.zeros(len(values), dtype=bool)
            for row in th.itertuples(index=False):
                rows = np.ones(len(values), dtype=bool) if row.batch is None or batch is None \
                    else batch == row.batch
                with np.errstate(invalid='ignore'):
                    out = ((~np.isnan(row.lower) & (values < row.lower))
                           | (~np.isnan(row.upper) & (values > row.upper)))
                outside |= rows & valid & out
            cutoff = (f'cutoff {_fmt(th.lower[0])} to {_fmt(th.upper[0])}' if len(th) == 1
                      else 'per-batch cutoffs')
            n_valid, n_out = int(valid.sum()), int(outside.sum())
            subtitle = (f'{cutoff}\noutside {n_out} of {n_valid} '
                        f'({100. * n_out / n_valid if n_valid else 0.:.1f}%)')
            lines = pd.DataFrame({'x': np.concatenate([th.lower, th.upper]).astype(float),
                                  'batch': list(th.batch) * 2})
            lines = lines[np.isfinite(lines.x)]
            if len(lines):
                if batch is not None and lines.batch.notna().all():
                    lines['batch'] = pd.Categorical(lines.batch, categories=batch_levels)
                    p = p + geom_vline(lines, aes(xintercept='x', color='batch'), linetype='dashed', size=.6)
                else:
                    p = p + geom_vline(lines, aes(xintercept='x'), color=_CUT_COLOR, linetype='dashed', size=.6)
        if (~valid).any():
            subtitle += f'; missing {int((~valid).sum())}'
        xlabel = column
        if lim is not None:
            p = p + coord_cartesian(xlim=lim)
            with np.errstate(invalid='ignore'):
                beyond = int((values > lim[1]).sum())
            if column in zoom and beyond:
                xlabel = f'{column} (axis cut at {_fmt(lim[1])}; {beyond} cells beyond)'
        p = p + theme_classic() + labs(title=f'{column} (raw scale)', subtitle=subtitle,
                                       x=xlabel, y='Density')
        return p if legend else p + theme(legend_position='none')

    def cut_lines(column):
        # Cutoffs on the plotted scale with their batch, coloured as in the distribution panels.
        th = thr[thr.metric == column]
        lines = pd.DataFrame({'v': plotted(column, np.concatenate([th.lower, th.upper])),
                              'batch': list(th.batch) * 2})
        lines = lines[np.isfinite(lines.v)].drop_duplicates()
        if batch is not None and len(lines) and lines.batch.notna().all():
            lines['batch'] = pd.Categorical(lines.batch, categories=batch_levels)
            return lines, True
        return lines.drop_duplicates('v'), False

    def fit_subtitle(df):
        ok = df[np.isfinite(df.x) & np.isfinite(df.y)]
        if len(ok) < 3 or ok.x.nunique() < 2 or ok.y.nunique() < 2:
            return None, f'no linear fit (n = {len(ok)})'
        slope, intercept = np.polyfit(ok.x.to_numpy(), ok.y.to_numpy(), 1)
        r = stats.pearsonr(ok.x, ok.y)[0]
        rho = stats.spearmanr(ok.x, ok.y)[0]
        return (float(intercept), float(slope)), \
            f'linear fit on the drawn axes, n = {len(ok)}\nPearson r = {r:.3f}, Spearman \u03c1 = {rho:.3f}'

    def scatter_panel(x, y, header, fit=False):
        # Grey points; the trend line (fit=True) is the least-squares line on the drawn axes.
        df = pd.DataFrame({'x': plotted(x, obs[x].to_numpy(dtype=float, na_value=np.nan)),
                           'y': plotted(y, obs[y].to_numpy(dtype=float, na_value=np.nan))})
        p = ggplot(df, aes('x', 'y')) + geom_point(size=size, alpha=alpha, color='#9E9E9E', na_rm=True)
        subtitle = None
        if fit:
            coef, subtitle = fit_subtitle(df)
            if coef is not None:
                p = p + geom_abline(intercept=coef[0], slope=coef[1], color='#3C5488', size=.8)
        for axis, column in (('x', x), ('y', y)):
            ticks = sqrt_ticks(column, df[axis]) if column in sqrt_columns else None
            if ticks is not None:
                scale = scale_x_continuous if axis == 'x' else scale_y_continuous
                p = p + scale(breaks=ticks[0], labels=ticks[1])
        for column, geom, key in ((x, geom_vline, 'xintercept'), (y, geom_hline, 'yintercept')):
            lines, by_batch = cut_lines(column)
            if not len(lines):
                continue
            if by_batch:
                p = p + geom(lines, aes(**{key: 'v'}, color='batch'), linetype='dashed', size=.5)
                p = p + scale_color_manual(values=batch_colors, limits=batch_levels, drop=False)
            else:
                p = p + geom(lines, aes(**{key: 'v'}), color=_CUT_COLOR, linetype='dashed', size=.5)
        p = p + coord_cartesian(xlim=metric_limits.get(x), ylim=metric_limits.get(y))
        p = p + theme_classic() + labs(x=axis_label(x), y=axis_label(y), title=header, subtitle=subtitle)
        return p + theme(legend_position='none')

    last = len(qc_columns) - 1
    legend = [batch is not None and i == last for i in range(len(qc_columns))]
    metrics = [metric_panel(c, lg) for c, lg in zip(qc_columns, legend)]
    header = f'{title} ({a.n_obs} cells)' if title else f'{a.n_obs} cells'
    scatters = [scatter_panel(scatter_x, scatter_y, header)]
    if color_column is not None and color_column not in (scatter_x, scatter_y):
        scatters.append(scatter_panel(scatter_x, color_column, None, fit=True))
    panels = metrics + scatters
    fig = reduce(lambda l, r: l | r, panels)
    # One row; override the size with ``fig & theme(figure_size=...)``.
    return finish(fig & theme(figure_size=(4.4 * len(panels) + (1. if batch is not None else 0.), 4.6)))
