"""Plot selected gene expression against externally computed pseudotime."""
from collections.abc import Mapping
import numbers
import warnings

import numpy as np
import pandas as pd
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core._api_utils import nonempty_strings


@single_threaded
def plot_monocle2_gene_trends(expression, cell_metadata, feature_metadata, gene_ids, state_values, *,
                              color_column='State', trend_mode='overall', free_y_scale=True,
                              point_size=1.2, point_alpha=0.8, smooth_method='loess', gam_k=10,
                              line_width=1.3, show_curve_outline=True, show_point_legend=True,
                              point_colors=None, line_colors=None, overall_curve_color='red',
                              cell_id_column='cell_id', pseudotime_column='Pseudotime',
                              state_column='State', gene_name_column='gene_short_name',
                              gam_weight_column=None, facet_column=None):
    """R ``plot_monocle2_gene_trends`` on exported expression/trajectory tables.

    No trajectory inference: ``expression`` is a feature-by-cell table (R
    ``exprs(cds)``), ``cell_metadata`` holds cell IDs, pseudotime and State
    (``pData``), ``feature_metadata`` the gene short names (``fData``). As in R,
    cells are restricted to ``state_values`` (deduplicated) with finite
    pseudotime, nonfinite expression is omitted, the first feature per short
    name is used, absent genes warn ("These genes were not found: ..."), rows
    follow feature-table then cell order and gene facets are sorted by name
    (R ``facet_wrap`` on a character column; codepoint = R C-locale order).

    Points and curves are coloured by State with the global default categorical palette
    (``'hue'`` unless changed with ``set_default_palette``)
    by default; point alpha is 0.9. User colours are R colour names or hex.
    ``loess`` is ggplot2 ``geom_smooth(method = "loess", span = 0.75)`` (the
    cloess code via scikit-misc, R ``stats::loess`` defaults); ``gam`` fits the
    Gaussian ``s(x, bs = "cs", k = gam_k)`` REML model natively (``_gam_cs``;
    k = 10 is ggplot2's default; ``gam_weight_column`` is a Python extension),
    predicted on R's 80-point ``seq(range(x))`` grid. Curves are fitted per gene
    panel (x facet value) and, for by_state, per State; no confidence band.
    ``color_column`` only titles the State legend. ``facet_column`` names one
    categorical cell_metadata column; panels become facet_wrap(gene, facet).
    Python requires at least 8 (loess) / ``gam_k`` (gam) distinct pseudotimes
    per fitted group and raises instead of silently dropping a failed curve.

    Returns the plotnine ggplot (plot data in ``.data``); inputs are not
    modified and nothing is saved. Boundary: plotnine has one colour scale, so
    the by_state curve colours are exact but R's second "<color_column>
    (curves)" legend (ggnewscale) is not drawn.

    Parameters
    ----------
    expression : required
        Feature x cell DataFrame of numeric, non-boolean values (R ``exprs(cds)``), unique row and
        column IDs. Non-finite values are omitted.
    cell_metadata : required
        Cell table (R ``pData``) with ``cell_id_column``, ``pseudotime_column`` (numeric) and
        ``state_column``.
    feature_metadata : required
        Feature table (R ``fData``) indexed by unique feature IDs, with ``gene_name_column``.
    gene_ids : required
        Non-empty gene short names to plot.
    state_values : required
        Non-missing State labels to include (compared as strings, deduplicated); each must have
        cells with finite pseudotime.
    color_column : default 'State'
        Non-empty text used only in the State legend title.
    trend_mode : default 'overall'
        ``'overall'`` (one curve per gene panel) or ``'by_state'`` (one curve per State).
    free_y_scale : default True
        Boolean; if true, panels use free y scales.
    point_size : default 1.2
        Finite non-negative point size.
    point_alpha : default 0.8
        Point alpha in [0, 1].
    smooth_method : default 'loess'
        ``'loess'`` or ``'gam'``.
    gam_k : default 10
        Integer GAM basis dimension (negative -> 10, values below 3 raised to 3 with a warning,
        values above 30 rejected). Each fitted group needs at least ``gam_k`` distinct pseudotimes
        (8 for loess).
    line_width : default 1.3
        Finite non-negative curve width.
    show_curve_outline : default True
        Boolean; draw a white outline beneath curves.
    show_point_legend : default True
        Boolean; show the point colour legend.
    point_colors : default None
        State point colours: mapping State -> colour, or a sequence as long as ``state_values`` (R
        colour names or hex). ``None`` uses the global default categorical palette (``'hue'``
        unless changed with ``set_default_palette``) with alpha 0.9.
    line_colors : default None
        State curve colours for ``'by_state'``, same forms; ``None`` uses the global default
        categorical palette (``'hue'`` unless changed with ``set_default_palette``).
    overall_curve_color : default 'red'
        Colour of the overall curve (R colour name or hex).
    cell_id_column : default 'cell_id'
        Column of ``cell_metadata`` with unique, non-missing cell IDs matching expression columns.
    pseudotime_column : default 'Pseudotime'
        Column of ``cell_metadata`` with pseudotime.
    state_column : default 'State'
        Column of ``cell_metadata`` with States.
    gene_name_column : default 'gene_short_name'
        Column of ``feature_metadata`` with gene short names.
    gam_weight_column : default None
        Optional ``cell_metadata`` column of finite non-negative GAM weights; only with
        ``smooth_method='gam'`` (Python extension).
    facet_column : default None
        Optional categorical ``cell_metadata`` column; panels become gene x facet value.

    Returns
    -------
    plotnine ``ggplot`` object (plot data in ``.data``).

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_plotting import plot_monocle2_gene_trends
    >>> fig = plot_monocle2_gene_trends(expression_df, cell_metadata, feature_metadata, ['GATA1', 'MPO'], ['1', '2', '3'], trend_mode='overall')
    """
    if not isinstance(color_column, str) or not color_column.strip():
        raise ValueError('color_column must be a nonempty legend label')
    genes = nonempty_strings(gene_ids, 'gene_ids')
    if isinstance(state_values, (str, bytes)) or any(pd.isna(x) or not str(x).strip() for x in state_values):
        raise ValueError('state_values must be a sequence of nonmissing state labels')
    states = list(dict.fromkeys(str(x) for x in state_values))       # R unique(as.character())
    if not states:
        raise ValueError('state_values must be a non-empty vector without missing values')
    if trend_mode not in {'overall', 'by_state'}:
        raise ValueError("trend_mode must be 'overall' or 'by_state'")
    if smooth_method not in {'loess', 'gam'}:
        raise ValueError("smooth_method must be 'loess' or 'gam'")
    try:
        from sctidy._r.gam_cs import _normalize_cs_k, fit_cs
    except ImportError as exc:
        raise ImportError('GAM requires the internal _gam_cs module and its NumPy/SciPy dependencies') from exc
    gam_k = _normalize_cs_k(gam_k)
    if gam_k > 30:
        raise ValueError('gam_k is blocked pending long DDOT / blocked DSYTRD validation')
    for flag in (free_y_scale, show_curve_outline, show_point_legend):
        if not isinstance(flag, (bool, np.bool_)):
            raise ValueError('plot flags must be boolean')
    for value, name in ((point_size, 'point_size'), (point_alpha, 'point_alpha'), (line_width, 'line_width')):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be a finite nonnegative number')
    if point_alpha > 1:
        raise ValueError('point_alpha must be in [0, 1]')
    if len(states) < 2 and trend_mode == 'by_state':
        warnings.warn('Only one state was selected; by_state will produce one curve.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if not isinstance(cell_metadata, pd.DataFrame) or not {cell_id_column, pseudotime_column, state_column} <= set(cell_metadata):
        raise ValueError('cell_metadata lacks required id, pseudotime, or state columns')
    if not isinstance(feature_metadata, pd.DataFrame) or gene_name_column not in feature_metadata:
        raise ValueError('feature_metadata must contain the gene short-name column')
    if not isinstance(expression, pd.DataFrame):
        raise TypeError('expression must be a feature-by-cell DataFrame with named axes')
    if not expression.index.is_unique or not expression.columns.is_unique:
        raise ValueError('expression feature and cell identifiers must be unique')
    if cell_metadata[cell_id_column].isna().any() or cell_metadata[cell_id_column].duplicated().any():
        raise ValueError('cell IDs must be unique and nonmissing')
    if not pd.api.types.is_numeric_dtype(cell_metadata[pseudotime_column]):
        raise ValueError('pseudotime values must be numeric')
    if feature_metadata.index.has_duplicates:
        raise ValueError('feature IDs must be unique')
    if expression.empty or any(not pd.api.types.is_numeric_dtype(t) or pd.api.types.is_bool_dtype(t) for t in expression.dtypes):
        raise ValueError('expression values must be numeric and non-boolean')

    if gam_weight_column is not None:
        if smooth_method != 'gam':
            raise ValueError('gam_weight_column requires smooth_method=gam')
        if gam_weight_column not in cell_metadata:
            raise ValueError('gam_weight_column is absent from cell_metadata')
        w = cell_metadata[gam_weight_column].to_numpy(dtype=float)
        if not np.isfinite(w).all() or np.any(w < 0):
            raise ValueError('GAM weights must be finite and nonnegative')

    facets = None
    if facet_column is not None:
        from sctidy._utils.facets import _facet_factor
        facets = _facet_factor(cell_metadata, facet_column)
    selected_meta = cell_metadata.copy(deep=True)
    if facets is not None:
        selected_meta['facet_value'] = facets.array
    selected_meta[cell_id_column] = selected_meta[cell_id_column].astype(str)
    selected_meta[state_column] = selected_meta[state_column].astype(str)
    selected_meta[pseudotime_column] = pd.to_numeric(selected_meta[pseudotime_column], errors='coerce')
    selected_meta = selected_meta.loc[
        selected_meta[state_column].isin(states) & np.isfinite(selected_meta[pseudotime_column])
    ].copy()
    if selected_meta.empty:
        raise ValueError('No cells with finite Pseudotime were found for the selected states.')
    missing_states = [state for state in states if state not in set(selected_meta[state_column])]
    if missing_states:
        raise ValueError('No cells with finite Pseudotime were found for state(s): ' + ', '.join(missing_states))
    if not selected_meta[cell_id_column].isin(expression.columns).all():
        raise ValueError('selected cell IDs are absent from expression columns')

    # R gene_map: fData rows whose short name is requested, first feature per name,
    # in fData order (this is also the plot-data row order).
    wanted = set(genes)
    gene_map = {}
    for fid, name in feature_metadata[gene_name_column].items():
        if isinstance(name, str) and name in wanted:
            gene_map.setdefault(name, fid)
    missing_genes = [gene for gene in dict.fromkeys(genes) if gene not in gene_map]
    if missing_genes:
        warnings.warn('These genes were not found: ' + ', '.join(missing_genes), UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if not gene_map:
        raise ValueError('None of the input gene_ids were found in fData(cds)$gene_short_name.')
    if not pd.Index(list(gene_map.values())).isin(expression.index).all():
        raise ValueError('selected feature IDs are absent from expression rows')
    rows = []
    for gene, fid in gene_map.items():
        vals = expression.loc[fid, selected_meta[cell_id_column]].to_numpy(dtype=float)
        part = selected_meta.copy(deep=True)
        part['expression'] = vals
        part['gene'] = gene
        rows.append(part)
    plot_data = pd.concat(rows, ignore_index=True)
    plot_data = plot_data.loc[np.isfinite(plot_data.expression) & np.isfinite(plot_data[pseudotime_column])].copy()
    if plot_data.empty:
        raise ValueError('No finite expression values are available for plotting.')
    plot_data = plot_data.reset_index(drop=True)
    plot_data['state_value'] = pd.Categorical(plot_data[state_column], categories=states, ordered=True)
    # facet_wrap(vars(gene)) on a character column: sorted panel order.
    plot_data['gene'] = pd.Categorical(plot_data.gene, categories=sorted(gene_map), ordered=True)

    smooth_groups = ['gene', 'state_value'] if trend_mode == 'by_state' else ['gene']
    if facets is not None:
        smooth_groups.insert(1, 'facet_value')
    coverage = plot_data.groupby(smooth_groups, observed=True)[pseudotime_column].nunique()
    minimum = gam_k if smooth_method == 'gam' else 8
    if (coverage < minimum).any():
        raise ValueError(f'{smooth_method.upper()} requires at least {minimum} distinct pseudotimes per fitted gene/state group')

    from sctidy.plotting._rplot_scales import r_alpha, r_col2hex
    from sctidy.plotting.palettes import resolve_categorical_palette
    point_palette = _palette(point_colors, states, 'point_colors')
    if point_palette is None:
        point_palette = dict(zip(states, r_alpha(resolve_categorical_palette(len(states)), 0.9)))
    line_palette = _palette(line_colors, states, 'line_colors')
    if line_palette is None:
        line_palette = dict(zip(states, resolve_categorical_palette(len(states))))
    try:
        overall_curve_color = r_col2hex(overall_curve_color)
    except ValueError as exc:
        raise ValueError(f'overall_curve_color: {exc}') from exc
    try:
        from plotnine import (ggplot, aes, geom_point, geom_smooth, geom_line,
                              scale_color_manual, labs, theme_bw, theme, element_text, element_blank)
    except ImportError as exc:
        raise ImportError('plot_monocle2_gene_trends requires plotnine') from exc
    x = pseudotime_column
    plot = (ggplot(plot_data, aes(x, 'expression'))
            + geom_point(aes(color='state_value'), size=float(point_size), alpha=float(point_alpha),
                         show_legend=bool(show_point_legend))
            + scale_color_manual(values=point_palette, name=f'{color_column} (points)'))
    outline = dict(color='#FFFFFF', size=float(line_width) + 0.8)
    if smooth_method == 'gam':
        fitted = _gam_curves(plot_data, smooth_groups, x, gam_k, gam_weight_column, fit_cs, facets, trend_mode)
        curve_aes = aes(x, 'expression', group='state_value' if trend_mode == 'by_state' else 'gene')
        if show_curve_outline:
            plot += geom_line(data=fitted, mapping=curve_aes, inherit_aes=False, **outline)
        if trend_mode == 'by_state':
            for state in states:
                plot += geom_line(data=fitted.loc[fitted.state_value == state], mapping=curve_aes,
                                  inherit_aes=False, color=line_palette[state], size=float(line_width))
        else:
            plot += geom_line(data=fitted, mapping=curve_aes, inherit_aes=False,
                              color=overall_curve_color, size=float(line_width))
    else:
        smooth = {'method': 'loess', 'se': False, 'span': 0.75, 'n': 80}
        if trend_mode == 'by_state':
            if show_curve_outline:
                plot += geom_smooth(aes(group='state_value'), **outline, **smooth)
            for state in states:
                plot += geom_smooth(data=plot_data.loc[plot_data.state_value == state],
                                    mapping=aes(x, 'expression', group=1), inherit_aes=False,
                                    color=line_palette[state], size=float(line_width), **smooth)
        else:
            if show_curve_outline:
                plot += geom_smooth(aes(group=1), **outline, **smooth)
            plot += geom_smooth(aes(group=1), color=overall_curve_color, size=float(line_width), **smooth)
    from sctidy.plotting._plotnine_compat import free_facet_wrap
    plot = (plot
            + free_facet_wrap('~gene' if facets is None else '~gene+facet_value',
                              scales='free_y' if free_y_scale else 'fixed')
            + labs(x='Pseudotime', y='Expression')
            + theme_bw()
            + theme(strip_text=element_text(weight='bold'), panel_grid_major=element_blank(),
                    panel_grid_minor=element_blank(), legend_position='top'))
    return plot


def _gam_curves(plot_data, smooth_groups, x, gam_k, gam_weight_column, fit_cs, facets, trend_mode):
    """Native s(x, bs = "cs") REML fits per group on R's 80-point seq(range(x))."""
    from sctidy.plotting._rplot_scales import r_seq_length_out
    curves = []
    for key, part in plot_data.groupby(smooth_groups, observed=True, sort=True):
        try:
            _, model = fit_cs(part[x].to_numpy(), part.expression.to_numpy(), k=gam_k,
                              weights=None if gam_weight_column is None else part[gam_weight_column].to_numpy(dtype=float))
            grid = pd.DataFrame({'x': r_seq_length_out(part[x].min(), part[x].max(), 80)})
            prediction, _, _ = model.predict(None, grid, ci=False)
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f'GAM group {key!r}: {exc}') from exc
        curve = pd.DataFrame({x: grid.x, 'expression': np.asarray(prediction).ravel(),
                              'gene': part.gene.iloc[0]})
        if trend_mode == 'by_state':
            curve['state_value'] = part.state_value.iloc[0]
        if facets is not None:
            curve['facet_value'] = part.facet_value.iloc[0]
        curves.append(curve)
    fitted = pd.concat(curves, ignore_index=True)
    fitted['gene'] = pd.Categorical(fitted.gene, categories=plot_data.gene.cat.categories, ordered=True)
    if trend_mode == 'by_state':
        fitted['state_value'] = pd.Categorical(fitted.state_value, categories=plot_data.state_value.cat.categories,
                                               ordered=True)
    if facets is not None:
        fitted['facet_value'] = pd.Categorical(fitted.facet_value, categories=facets.cat.categories, ordered=True)
    return fitted


def _palette(colors, states, name):
    """R validate_palette: named -> values[states]; unnamed -> same length as states."""
    from sctidy.plotting._rplot_scales import r_col2hex
    if colors is None:
        return None
    if isinstance(colors, (str, bytes)):
        raise ValueError(f'{name} must be a character color vector.')
    if isinstance(colors, Mapping):
        if not set(states) <= set(colors):
            raise ValueError(f'{name} must contain a named color for every selected state.')
        values = [colors[state] for state in states]
    else:
        values = list(colors)
        if len(values) != len(states):
            raise ValueError(f'{name} must have the same length as state_values.')
    try:
        return dict(zip(states, (r_col2hex(value) for value in values)))
    except ValueError as exc:
        raise ValueError(f'{name} must be a character color vector: {exc}') from exc
