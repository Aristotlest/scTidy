"""Cell-level precomputed AUC heatmaps; no inference, tests or persistence."""
from collections.abc import Mapping
import warnings

import numpy as np
import pandas as pd
from sctidy.core._adata_utils import _native_adata as _native
from sctidy._r.hclust import DIST_METHODS, LINKAGE_METHODS, r_cutree, r_dist, r_hclust, r_linkage_name
from sctidy.regulon.module_plotting import _names
from sctidy._utils.checks import _positive_integral as _positive_int
from sctidy._utils.facets import _facet_factor
from sctidy._utils.checks import _real
from sctidy.core._threads import single_threaded
from sctidy._utils.checks import _whole_number as _whole
from sctidy.core.plot_data import _plot_data_decorator as plot_data
from sctidy.core._idents import resolve_groupby

__all__ = ['prepare_pyscenic_auc', 'plot_pyscenic_auc']

_COOLWARM = ('#3B4CC0', '#F7F7F7', '#B40426')


def _r_row_stat(frame, stat):
    """Per-row R ``rowMeans`` (long-double sequential sum / n) or
    ``apply(x, 1, sd)`` (cov.c: long-double mean with one correction pass,
    then long-double sum of squares / (n - 1)) over the observed values.
    Exact R arithmetic keeps constant rows at sd 0 (so they scale to 0)."""
    out = []
    for row in frame.to_numpy(dtype=float):
        x = row[~np.isnan(row)].astype(np.longdouble)
        n = len(x)
        if stat == 'mean':
            out.append(float(np.cumsum(x)[-1] / n) if n else np.nan)
            continue
        if n < 2:
            out.append(np.nan)
            continue
        m = np.cumsum(x)[-1] / n
        if np.isfinite(m):
            m = m + np.cumsum(x - m)[-1] / n
        out.append(float(np.sqrt(np.longdouble(float(np.cumsum((x - m) * (x - m))[-1] / (n - 1))))))
    return pd.Series(out, index=frame.index, dtype=float)


def _palette_values(color_palette):
    """R's early ``color_palette`` check: a non-empty character vector without
    NA or empty strings. Returns the entries as a list."""
    values = [color_palette] if isinstance(color_palette, str) else color_palette
    try:
        values = list(values)
    except TypeError:
        values = None
    if not values or any(not isinstance(x, str) or not x for x in values):
        raise ValueError('`color_palette` must be a palette name or a non-empty color vector.')
    return values


def _r_palette(values):
    """R palette resolution: coolwarm, an exact ``hcl.pals()`` name -> 11
    ``hcl.colors``, or an explicit vector validated by ``col2rgb``. Returns
    '#RRGGBB' strings. Semi-transparent colours are rejected (boundary)."""
    from sctidy.plotting._rplot_scales import R_HCL_PALS, r_col2hex, r_hcl_pal_colors
    if values == ['coolwarm']:
        return list(_COOLWARM)
    if len(values) == 1:
        if values[0] not in R_HCL_PALS:
            raise ValueError(f'Unknown `color_palette`: {values[0]}. Use `coolwarm`, a palette '
                             'from `grDevices::hcl.pals()` or a vector of at least two colors.')
        return r_hcl_pal_colors(11, values[0])
    colors = [r_col2hex(x) for x in values]
    if any(len(c) == 9 for c in colors):
        raise ValueError('semi-transparent palette colours are not supported')
    return colors


@plot_data
@single_threaded
def prepare_pyscenic_auc(activity_result, data, *, cell_type_column=None,
        top_n=None, regulon_names=None, group_order=None, scale_rows=True,
        cluster_rows=True, row_cluster_k=None, cluster_number=None,
        row_distance_method='euclidean', row_hclust_method='complete',
        max_plot_entries=2_000_000, facet_column=None):
    """Return a complete selected-regulon x matched-cell long DataFrame.

    Input is an explicitly named DataFrame or mapping with auc_matrix/auc_mtx.
    Both axes need unique string IDs; exactly one axis must overlap barcodes.
    Cells follow AUC input order within metadata groups. NA AUC remains NA;
    SD ranking/scaling uses observed values (sample SD). Constant observed rows
    become zero after centering, not missing. Clustering requires all selected
    values finite: disable it for incomplete rows; no imputation is performed.
    Row clustering is R ``dist(method) -> hclust(method) -> cutree(k)`` (exact
    ports in _r_hclust, all R distance/linkage methods), clusters renumbered by
    first appearance along ``hclust$order``. cluster is a regulon row cluster,
    never a cell-type identity. Annotations are invalid only when missing or
    the empty string (R ``nzchar``). ``row_cluster_k`` is ignored when
    ``cluster_rows=False`` (as in R).
    ``facet_column`` names one categorical obs column (validated over all obs,
    R factor levels); a barcode-aligned ``facet_value`` column is added and
    clustering/selection are unchanged.

    Parameters
    ----------
    activity_result : required
        AUC ``pandas.DataFrame`` (either orientation; exactly one axis must overlap the cell
        barcodes) or a mapping with key ``auc_matrix`` or legacy ``auc_mtx``.
    data : required
        In-memory ``AnnData`` or ``sctidy_object`` providing cell metadata in ``obs``.
    cell_type_column : default None
        ``obs`` column with cell groups; matched cells with missing or empty labels are excluded
        with a warning. ``None`` uses the active identity (``uns['sctidy']['defaults']['idents']``,
        set by ``set_idents``, ``find_clusters`` or ``run_samples_clustering``) and raises when
        none is recorded.
    top_n : default None
        Positive integer number of highest-SD regulons to keep when ``regulon_names`` is ``None``;
        ``None`` keeps all.
    regulon_names : default None
        Optional sequence of regulons to show in this order; absent names warn, none found raises.
    group_order : default None
        Optional sequence of group labels placed first in this order; remaining groups follow.
        Absent labels warn.
    scale_rows : default True
        Bool; ``True`` centres and scales each regulon row (sample SD over observed values).
    cluster_rows : default True
        Bool; ``True`` orders rows by hierarchical clustering and assigns row clusters.
    row_cluster_k : default None
        Integer number of row clusters in ``[1, n_regulons]``; ``None`` uses the number of cell
        groups (raises if larger than the regulon count). Ignored when ``cluster_rows=False``.
    cluster_number : default None
        Optional row-cluster number in ``[1, k]``; only rows of that cluster are marked
        ``selected`` for drawing. Requires ``cluster_rows=True``.
    row_distance_method : default 'euclidean'
        R ``dist`` method: ``'euclidean'``, ``'maximum'``, ``'manhattan'``, ``'canberra'``,
        ``'binary'`` or ``'minkowski'``.
    row_hclust_method : default 'complete'
        Linkage (R ``hclust`` port): ``'ward_d'`` (R ``ward.D``), ``'ward'`` (R ``ward.D2``),
        ``'single'``, ``'complete'``, ``'average'``, ``'mcquitty'``, ``'median'`` or
        ``'centroid'``.
    max_plot_entries : default 2000000
        Positive integer upper bound on regulons x cells in the returned table; exceeding it
        raises.
    facet_column : default None
        Optional categorical ``obs`` column; adds a barcode-aligned ``facet_value`` column used for
        faceting (selection and clustering unchanged).

    Returns
    -------
    long ``pandas.DataFrame`` with columns ``cell_id``, ``regulon``, ``auc_raw``, ``auc_score``,
    ``cell_group``, ``cluster`` (row cluster, nullable Int64), ``row_order``, ``selected`` and
    optionally ``facet_value``. ``attrs`` records ``cell_order``, ``regulon_order``,
    ``group_order``, ``scale_rows``, ``cluster_rows``. For a user call it is a ``sctidy_plot_dict``
    or ``sctidy_plot_table`` (see ``sctidy.core.plot_data``) with its plot functions as methods.

    Examples
    --------
    >>> from sctidy.regulon.auc_plotting import prepare_pyscenic_auc
    >>> prepared = prepare_pyscenic_auc(auc_matrix, adata, cell_type_column='celltype', top_n=50)
    """
    cell_type_column = resolve_groupby(data, cell_type_column, name='cell_type_column',
                                       caller='prepare_pyscenic_auc')
    a = _native(data)
    if not isinstance(cell_type_column, str) or cell_type_column not in a.obs:
        raise ValueError('cell_type_column must explicitly name metadata')
    facets = None if facet_column is None else _facet_factor(a.obs, facet_column)
    for name, value in [('scale_rows', scale_rows), ('cluster_rows', cluster_rows)]:
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be boolean')
    if not isinstance(row_distance_method, str) or row_distance_method not in DIST_METHODS:
        raise ValueError('`row_distance_method` must be one of: ' + ', '.join(DIST_METHODS) + '.')
    if not isinstance(row_hclust_method, str) or row_hclust_method not in LINKAGE_METHODS:
        raise ValueError('`row_hclust_method` must be one of: ' + ', '.join(LINKAGE_METHODS) + '.')
    if top_n is not None:
        top_n = _positive_int(top_n, 'top_n')
    if cluster_number is not None and not cluster_rows:
        raise ValueError('`cluster_number` requires `cluster_rows = TRUE`.')
    limit = _positive_int(max_plot_entries, 'max_plot_entries')
    if isinstance(activity_result, pd.DataFrame):
        matrix = activity_result
    elif isinstance(activity_result, Mapping):
        first, legacy = activity_result.get('auc_matrix'), activity_result.get('auc_mtx')
        if first is not None and legacy is not None:
            if not isinstance(first, pd.DataFrame) or not isinstance(legacy, pd.DataFrame) or not first.equals(legacy):
                raise ValueError('auc_matrix and auc_mtx conflict; supply one or identical DataFrames')
        matrix = first if first is not None else legacy
    else:
        raise TypeError('activity_result must be a DataFrame or explicit AUC mapping')
    if not isinstance(matrix, pd.DataFrame) or matrix.empty:
        raise ValueError('AUC must be a nonempty named DataFrame')
    _names(matrix.index, 'AUC index')
    _names(matrix.columns, 'AUC columns')
    if any(not pd.api.types.is_numeric_dtype(t) or pd.api.types.is_bool_dtype(t)
           or pd.api.types.is_complex_dtype(t) for t in matrix.dtypes):
        raise ValueError('AUC must be real numeric non-boolean')
    row_match = matrix.index.isin(a.obs_names).any()
    col_match = matrix.columns.isin(a.obs_names).any()
    if row_match == col_match:
        raise ValueError('cannot infer AUC orientation from barcode overlap')
    oriented = matrix.T if row_match else matrix
    cells = oriented.columns[oriented.columns.isin(a.obs_names)]
    annotation = a.obs.loc[cells, cell_type_column].copy()
    valid = annotation.notna() & annotation.astype('string').ne('').fillna(False)
    if not valid.all():
        warnings.warn(f'{int((~valid).sum())} matched cells lack annotations and are excluded.',
                      UserWarning)
    annotation = annotation.loc[valid]
    if annotation.empty:
        raise ValueError('No matched cells with valid annotations remain.')
    if isinstance(annotation.dtype, pd.CategoricalDtype):
        groups = [str(x) for x in annotation.cat.categories if x in set(annotation)]
    else:
        groups = list(pd.unique(annotation.astype(str)))
    if len(groups) != len(set(groups)):
        raise ValueError('metadata labels collide after string conversion')
    if group_order is not None:
        requested = _names(group_order, 'group_order')
        absent = [g for g in requested if g not in groups]
        if absent:
            warnings.warn('The following group_order are absent from the data: '
                          + ', '.join(absent), UserWarning)
        groups = [g for g in requested if g in groups] + [g for g in groups if g not in requested]
    annotation = pd.Series(pd.Categorical(annotation.astype(str), categories=groups, ordered=True), index=annotation.index)
    annotation = annotation.sort_values(kind='stable')
    values = oriented.loc[:, annotation.index].astype(float).copy()
    if np.isinf(values.to_numpy()).any():
        raise ValueError('AUC contains infinite values')
    # NA-only rows rank last; ties preserve the original regulon order.
    sds = _r_row_stat(values, 'sd')
    if regulon_names is None:
        names = sds.sort_values(ascending=False, kind='stable', na_position='last').index.tolist()
        if top_n is not None:
            names = names[:top_n]
    else:
        requested = _names(regulon_names, 'regulon_names')
        absent = [n for n in requested if n not in values.index]
        if absent:
            warnings.warn('The following regulons are absent from the AUC matrix: '
                          + ', '.join(absent), UserWarning)
        names = [n for n in requested if n in values.index]
        if not names:
            raise ValueError('None of the requested regulons were found in the AUC matrix.')
    # Bound the FULL returned table even when cluster_number draws only a subset.
    if len(names)*len(annotation) > limit:
        raise ValueError(
            f'The requested heatmap would create {len(names)*len(annotation)} entries, exceeding '
            f'`max_plot_entries` ({limit}). Use the module-level plot '
            '(`plot_pyscenic_modules`) or reduce the regulon count via '
            '`regulon_names` (or `top_n`).')
    raw = values.loc[names].copy()
    displayed = raw.copy()
    if scale_rows:
        sd = _r_row_stat(raw, 'sd')
        sd = sd.mask(sd.isna() | sd.eq(0), 1.0)
        displayed = raw.sub(_r_row_stat(raw, 'mean'), axis=0).div(sd, axis=0)
    clusters = pd.Series(pd.array([pd.NA]*len(names), dtype='Int64'), index=names)
    ordered = names
    if cluster_rows:
        if not np.isfinite(displayed.to_numpy()).all():
            raise ValueError('row clustering requires complete finite AUC; disable cluster_rows for NA')
        n_display = len(names)
        if row_cluster_k is None:
            k = len(groups)
            if k > n_display:
                raise ValueError(
                    f'The default number of row clusters ({k}, one per annotated cell group) '
                    f'exceeds the {n_display} displayed regulon(s). Supply `row_cluster_k` to '
                    'set the number of row clusters explicitly.')
        else:
            if not _whole(row_cluster_k) or not 1 <= row_cluster_k <= n_display:
                raise ValueError(f'`row_cluster_k` must be one finite integer between 1 and {n_display}.')
            k = int(row_cluster_k)
        if cluster_number is not None:
            if not _whole(cluster_number) or not 1 <= cluster_number <= k:
                raise ValueError(f'`cluster_number` must be one finite integer between 1 and {k}.')
            cluster_number = int(cluster_number)
        if n_display > 1:
            merge, _, leaf = r_hclust(r_dist(displayed.to_numpy(), row_distance_method),
                                      r_linkage_name(row_hclust_method))
            ordered = [names[i] for i in leaf]
            raw_clusters = pd.Series(r_cutree(merge, k), index=names)
            remap = {c: i+1 for i, c in enumerate(pd.unique(raw_clusters.loc[ordered]))}
            clusters = raw_clusters.map(remap).astype('Int64')
        else:
            clusters.iloc[0] = 1
    n_cells = len(annotation)
    frame = pd.DataFrame({'cell_id': np.tile(annotation.index.to_numpy(), len(ordered)),
        'regulon': np.repeat(ordered, n_cells),
        'auc_raw': raw.loc[ordered].to_numpy().ravel(),
        'auc_score': displayed.loc[ordered].to_numpy().ravel(),
        'cell_group': pd.Categorical(np.tile(annotation.astype(str).to_numpy(), len(ordered)), categories=groups, ordered=True),
        'cluster': pd.array(np.repeat(clusters.loc[ordered].to_numpy(), n_cells), dtype='Int64'),
        'row_order': np.repeat(np.arange(1, len(ordered)+1), n_cells)})
    frame['selected'] = True if cluster_number is None else frame.cluster.eq(cluster_number).fillna(False)
    if facets is not None:
        frame['facet_value'] = pd.Categorical(facets.loc[frame.cell_id].astype(object),
                                              categories=facets.cat.categories, ordered=True)
    frame.attrs.update(cell_order=annotation.index.tolist(), regulon_order=ordered,
                       group_order=groups, scale_rows=bool(scale_rows), cluster_rows=bool(cluster_rows))
    return frame


_PREPARED_COLUMNS = ('cell_id', 'regulon', 'auc_score', 'cell_group', 'selected')


@single_threaded
def plot_pyscenic_auc(prepared, *, legend_limits=(-2, 2), color_palette='coolwarm',
        show_row_names=False, row_name_size=8, group_label_size=8):
    """Return the plotnine heatmap for :func:`prepare_pyscenic_auc` output; never save/show.

    ``prepared`` is the long DataFrame from ``prepare_pyscenic_auc(...)``
    (selection, scaling, clustering and faceting are decided there).

    Legend squishing affects colors only, not returned scores or clustering.
    Unlike R, incomplete AUC is allowed without clustering (NA tiles use R's
    ``na.value`` grey50). ``color_palette`` follows R: ``'coolwarm'``, an exact
    ``grDevices::hcl.pals()`` name (11 ``hcl.colors``), or >= 2 R colours
    (``col2rgb`` names/hex). Fill uses R's Lab ``pal_gradient_n`` with
    ``values = c(0, .5, 1)`` for 3-colour palettes when ``scale_rows=True``.
    Drawn with ``geom_raster`` + ``facet_grid(cols = cell_group)``;
    facet_column draws facet_grid(cols = facet_value + cell_group) as in R.

    Parameters
    ----------
    prepared : required
        Long ``pandas.DataFrame`` returned by ``prepare_pyscenic_auc`` (with its ``attrs``).
    legend_limits : default (-2, 2)
        ``None`` or an increasing pair of finite numbers; colour scale limits (out-of-range values
        are squished).
    color_palette : default 'coolwarm'
        ``'coolwarm'``, an exact R ``grDevices::hcl.pals()`` name (11 colours), or a sequence of at
        least two R colours (names or hex; semi-transparent colours rejected).
    show_row_names : default False
        Bool; show regulon names on the y axis.
    row_name_size : default 8
        Nonnegative font size of row names.
    group_label_size : default 8
        Nonnegative font size of the group strip labels.

    Returns
    -------
    ``plotnine.ggplot`` object.

    Examples
    --------
    >>> from sctidy.regulon.auc_plotting import plot_pyscenic_auc
    >>> fig = plot_pyscenic_auc(prepared, show_row_names=True)
    """
    palette_values = _palette_values(color_palette)
    if legend_limits is not None:
        if (isinstance(legend_limits, (str, bytes)) or len(legend_limits) != 2
                or any(isinstance(x, (bool, np.bool_)) for x in legend_limits)
                or not np.isfinite(np.asarray(legend_limits, dtype=float)).all()
                or legend_limits[0] >= legend_limits[1]):
            raise ValueError('`legend_limits` must be NULL or an increasing finite numeric vector of length two.')
        legend_limits = (float(legend_limits[0]), float(legend_limits[1]))
    for name, value in [('row_name_size', row_name_size), ('group_label_size', group_label_size)]:
        if _real(value, name) < 0:
            raise ValueError(f'`{name}` must be one non-negative finite number.')
    if not isinstance(show_row_names, (bool, np.bool_)):
        raise ValueError('`show_row_names` must be TRUE or FALSE.')
    if (not isinstance(prepared, pd.DataFrame) or any(c not in prepared for c in _PREPARED_COLUMNS)
            or 'cell_order' not in prepared.attrs or 'scale_rows' not in prepared.attrs):
        raise TypeError('prepared must be the DataFrame returned by prepare_pyscenic_auc(...)')
    frame = prepared
    scale_rows = frame.attrs['scale_rows']
    facet_column = 'facet_value' if 'facet_value' in frame else None
    drawn = frame.loc[frame.selected].copy()
    rows = list(pd.unique(drawn.regulon))
    drawn['regulon'] = pd.Categorical(drawn.regulon, categories=rows[::-1], ordered=True)
    drawn['cell_id'] = pd.Categorical(drawn.cell_id, categories=frame.attrs['cell_order'], ordered=True)
    palette = _r_palette(palette_values)
    from plotnine import (ggplot, aes, geom_raster, facet_grid, theme_bw, theme,
                          element_blank, element_text, labs)
    from mizani.bounds import squish
    from sctidy.plotting._rplot_scales import R_GREY50, scale_fill_r_gradientn
    values = (0, .5, 1) if scale_rows and len(palette) == 3 else None
    p = (ggplot(drawn, aes('cell_id', 'regulon', fill='auc_score')) + geom_raster()
         + facet_grid(cols='cell_group' if facet_column is None else ['facet_value', 'cell_group'],
                      scales='free_x', space='free_x')
         + labs(x=None, y=None) + theme_bw()
         + theme(axis_text_x=element_blank(), axis_ticks_x=element_blank(),
                 axis_title_x=element_blank(),
                 axis_text_y=element_text(size=row_name_size) if show_row_names else element_blank(),
                 axis_ticks_y=element_blank(), axis_title_y=element_blank(),
                 panel_grid=element_blank(), strip_text_x=element_text(size=group_label_size))
         + scale_fill_r_gradientn(palette, values=values, limits=legend_limits, oob=squish,
                                  na_value=R_GREY50, name='AUC Z-score' if scale_rows else 'AUC'))
    return p
