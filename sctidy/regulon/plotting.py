"""Plot precomputed regulon summaries; no inference or automatic file output."""
import numbers
import numpy as np
import pandas as pd

from sctidy._utils.tidy_table import _table_ids as _ids, _real_values as _numeric
from sctidy._utils.facets import _facet_factor
from sctidy.core._threads import single_threaded
from sctidy._utils.facets import _r_levels

# ggplot2 scale_shape() -> scales::pal_shape(solid = TRUE): R pch 16, 17, 15, 3, 7, 8.
R_SHAPE_PCH = (16, 17, 15, 3, 7, 8)
# matplotlib markers for those pch codes; 7 (square with a cross) has no exact
# matplotlib glyph and uses 'X' (draw-time boundary, not layer data).
_PCH_MARKER = {16: 'o', 17: '^', 15: 's', 3: '+', 7: 'X', 8: '*'}
_TITLE = 'Sample-level AUC diagnostics (no replicates, descriptive only)'


@single_threaded
def plot_pyscenic_sample_diagnostics(sample_summary, *, regulon_names=None,
                                     cell_groups=None, sample_order=None,
                                     sample_metadata=None, condition_columns=None,
                                     show_mean_line=True, point_size=3,
                                     facet_scales='free_y', facet_column=None):
    """Display sample means from summarize_pyscenic_auc(level='sample').

    Plot half of R ``plot_pyscenic_sample_diagnostics`` (R aggregates cells
    itself; here the means come precomputed). Rows with NA ``mean_auc`` (no
    valid cells, which R never creates) are dropped; observed zero is kept.
    ``regulon_names``/``cell_groups`` only filter (absent labels are ignored,
    an all-absent request is an error); as in R, panels, the sample axis and
    condition legends use ggplot2 discrete order: present categories of a
    categorical column, otherwise sorted labels (C locale). ``sample_order``
    (Python-only) selects and orders the sample axis explicitly. The dashed
    line (one ``geom_hline`` row per point, R ``gray50``) is the unweighted
    mean of the finite sample means, not a cell-weighted mean. Conditions
    come from a unique sample-indexed ``sample_metadata`` table; colour uses
    the global default categorical palette (``'hue'`` unless changed with
    ``set_default_palette``) by default and shape R pch 16, 17, 15, 3, 7, 8 (max 6 levels).
    No hypothesis tests, cell aggregation, candidate selection or file writes.
    ``facet_column`` (R .plot_facet) names one categorical sample_summary
    column holding the cell-metadata stratum each sample mean was aggregated
    within (e.g. per-stratum summarize_pyscenic_auc output concatenated). It
    joins the row key, the dashed-line grouping and facet_wrap(regulon,
    cell_group, facet_value).

    Parameters
    ----------
    sample_summary : required
        ``pandas.DataFrame`` from ``summarize_pyscenic_auc(level='sample')`` with columns
        ``regulon``, ``cell_group``, ``sample_id``, ``mean_auc`` and unique rows per key.
    regulon_names : default None
        Optional sequence of regulons to keep (absent labels ignored; an all-absent request
        raises).
    cell_groups : default None
        Optional sequence of cell groups to keep (same rules as ``regulon_names``).
    sample_order : default None
        Optional sequence of sample IDs selecting and ordering the sample axis; all must be
        present. Otherwise samples follow sorted / categorical order.
    sample_metadata : default None
        Sample-indexed ``pandas.DataFrame`` providing the condition columns; required when
        ``condition_columns`` is given.
    condition_columns : default None
        One or two ``sample_metadata`` column names: the first maps to colour, the second to shape
        (at most 6 levels). Values must be nonblank strings.
    show_mean_line : default True
        Strict bool; draw the dashed per-panel mean line.
    point_size : default 3
        Finite positive point size.
    facet_scales : default 'free_y'
        Facet scale sharing: ``'fixed'``, ``'free'``, ``'free_x'`` or ``'free_y'``.
    facet_column : default None
        Optional ``sample_summary`` column holding a stratum label; it joins the row key, the
        mean-line grouping and the facets.

    Returns
    -------
    ``plotnine.ggplot`` object.

    Examples
    --------
    >>> from sctidy.regulon.plotting import plot_pyscenic_sample_diagnostics
    >>> fig = plot_pyscenic_sample_diagnostics(sample_summary, regulon_names=['STAT1(+)', 'IRF7(+)'], sample_metadata=sample_table, condition_columns='condition')
    """
    required = ['regulon', 'cell_group', 'sample_id', 'mean_auc']
    if not isinstance(sample_summary, pd.DataFrame) or not sample_summary.columns.is_unique or not set(required) <= set(sample_summary):
        hint = ("; the sample column is now 'sample_id' (was 'sample')"
                if isinstance(sample_summary, pd.DataFrame) and 'sample' in sample_summary else '')
        raise ValueError('sample_summary must contain regulon, cell_group, sample_id, mean_auc' + hint)
    frame = sample_summary.copy(deep=True)
    facets = None if facet_column is None else _facet_factor(frame, facet_column)
    key = required[:3] if facets is None else required[:3] + [facet_column]
    if frame.empty or frame.duplicated(key).any():
        raise ValueError('sample summary must be nonempty with unique regulon/group/sample rows')
    for col in required[:3]:
        _ids(pd.unique(frame[col]), col)
    frame['mean_auc'] = _numeric(frame.mean_auc, 'mean_auc', nonnegative=True)
    if not isinstance(show_mean_line, (bool, np.bool_)):
        raise ValueError('`show_mean_line` must be TRUE or FALSE.')
    if isinstance(point_size, (bool, np.bool_)) or not isinstance(point_size, numbers.Real) or not np.isfinite(point_size) or point_size <= 0:
        raise ValueError('point_size must be finite and positive')
    if facet_scales not in ('fixed', 'free', 'free_x', 'free_y'):
        raise ValueError('invalid facet_scales')

    def keep(column, wanted, message):
        if wanted is None:
            return
        if isinstance(wanted, (str, bytes)):
            raise ValueError(f'`{column}` selection must be a sequence')
        wanted = _ids(wanted, column)
        mask = frame[column].isin(wanted)
        if not mask.any():
            raise ValueError(message)
        return mask

    masks = [keep('regulon', regulon_names, 'None of the specified `regulon_names` are in the sample summary.'),
             keep('cell_group', cell_groups, 'None of the specified `cell_groups` are in the sample summary.')]
    if sample_order is not None:
        if isinstance(sample_order, (str, bytes)):
            raise ValueError('sample selection must be a sequence')
        samples = _ids(sample_order, 'sample').tolist()
        if not set(samples) <= set(frame['sample_id']):
            raise ValueError('sample selection contains absent labels')
        masks.append(frame['sample_id'].isin(samples))
    if facets is not None:
        frame['facet_value'] = facets.array
    for mask in masks:
        if mask is not None:
            frame = frame.loc[mask.loc[frame.index]]
    frame = frame.loc[frame.mean_auc.notna()].copy()
    if frame.empty:
        raise ValueError('selection contains no finite sample means')
    # Levels come from the drawn rows only (R trains scales/facets on sample_agg).
    levels = {col: _r_levels(frame[col]) for col in required[:3]}
    if sample_order is not None:
        levels['sample_id'] = [x for x in samples if x in set(frame['sample_id'])]
    conditions = []
    if condition_columns is not None:
        if isinstance(condition_columns, (str, bytes)):
            raise ValueError('condition_columns must contain one or two column names')
        conditions = _ids(condition_columns, 'condition_columns').tolist()
        if len(conditions) not in (1, 2):
            raise ValueError('condition_columns must contain one or two column names')
        if not isinstance(sample_metadata, pd.DataFrame) or not sample_metadata.columns.is_unique:
            raise ValueError('conditions require sample-indexed sample_metadata')
        _ids(sample_metadata.index, 'sample_metadata index')
        if not set(conditions) <= set(sample_metadata):
            raise ValueError('missing condition columns')
        if not set(frame['sample_id']) <= set(sample_metadata.index):
            raise ValueError('missing sample condition metadata')
        for i, col in enumerate(conditions):
            series = sample_metadata.loc[frame['sample_id'], col]
            if series.isna().any() or any(not isinstance(x, str) or not x.strip() for x in series):
                raise ValueError('conditions must be nonblank, nonmissing categorical strings')
            values = series.astype(object).to_numpy(copy=True)
            if isinstance(series.dtype, pd.CategoricalDtype):
                present = set(values)
                order = [c for c in series.cat.categories if c in present]
            else:
                order = sorted(set(values))
            if i == 1 and len(order) > len(R_SHAPE_PCH):
                raise ValueError('The shape palette can deal with a maximum of 6 discrete values; '
                                 f'`{col}` has {len(order)}.')
            frame[f'condition_{i}'] = pd.Categorical(values, categories=order)
    for col in required[:3]:
        frame[col] = pd.Categorical(frame[col].astype(object), categories=levels[col], ordered=True)
    panels = ['regulon', 'cell_group'] if facets is None else ['regulon', 'cell_group', 'facet_value']
    # dplyr group_by() output order: rows sorted by the grouping keys.
    frame = frame.sort_values(panels[:2] + ['sample_id'] + panels[2:], kind='stable')
    if show_mean_line:
        frame['group_mean_auc'] = frame.groupby(panels, observed=True)['mean_auc'].transform('mean')
    frame = frame.reset_index(drop=True)
    from plotnine import (ggplot, aes, geom_point, geom_hline, facet_wrap, labs, theme_bw,
                          theme, element_text, scale_color_manual, scale_shape_manual)
    from sctidy.plotting._rplot_scales import R_GREY50
    from sctidy.plotting.palettes import category_colors
    plot = ggplot(frame, aes('sample_id', 'mean_auc'))
    if show_mean_line:
        plot += geom_hline(aes(yintercept='group_mean_auc'), linetype='dashed', color=R_GREY50, size=0.4)
    mapping = {}
    if conditions:
        mapping['color'] = 'condition_0'
        hue = frame.condition_0.cat.categories.tolist()
        plot += scale_color_manual(values=category_colors(hue), breaks=hue)
    if len(conditions) == 2:
        mapping['shape'] = 'condition_1'
        shapes = frame.condition_1.cat.categories.tolist()
        plot += scale_shape_manual(values=dict(zip(shapes, (_PCH_MARKER[p] for p in R_SHAPE_PCH))),
                                   breaks=shapes)
    plot += geom_point(aes(**mapping), size=float(point_size), alpha=0.8)
    subtitle = ('Points = sample means; dashed line = group mean across samples' if show_mean_line
                else 'Points = sample means')
    return (plot + facet_wrap(panels, scales=facet_scales, ncol=4)
            + labs(x='Sample', y='Mean regulon AUC', color=conditions[0] if conditions else None,
                   shape=conditions[1] if len(conditions) == 2 else None,
                   title=_TITLE, subtitle=subtitle)
            + theme_bw(base_size=11)
            + theme(axis_text_x=element_text(rotation=45, ha='right', size=9),
                    strip_text=element_text(size=9), legend_position='top'))
