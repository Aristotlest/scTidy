"""Plotnine views of ``estimate_maturity`` results: held-out calibration, query estimates,
per-sample ages and clock genes. No computation beyond selecting and ordering rows; plots are
returned undrawn.
"""
from collections.abc import Mapping
from numbers import Integral

import numpy as np
import pandas as pd

from sctidy.core import _registry
from sctidy.core._threads import single_threaded
from sctidy.plotting._plotnine_compat import free_facet_wrap, theme_sctidy

__all__ = ['plot_maturity', 'plot_maturity_by_condition', 'plot_maturity_heatmap']

_KINDS = ('calibration', 'estimates', 'samples', 'genes')

_POINT_SHAPE = 'o'
_IN_RANGE = 'within reference range'
_CLIPPED = 'clipped to reference range'


def _table(result, key, kind):
    table = result.get(key)
    if not isinstance(table, pd.DataFrame):
        raise ValueError(f"kind={kind!r} needs result[{key!r}], which is None: "
                         'run estimate_maturity with a reference')
    return table


def _calibration(result):
    from plotnine import aes, geom_abline, geom_point, ggplot, labs
    validation = _table(result, 'validation', 'calibration')
    calibration = _table(result, 'calibration', 'calibration').set_index('cell_type')
    if not len(validation):
        raise ValueError('result has no held-out reference units to plot')
    data = validation.copy()
    label = {t: f'{t}\nMAE {row.mae:.1f} (baseline {row.baseline_mae:.1f})'
             for t, row in calibration.iterrows()}
    data['panel'] = pd.Categorical(data['cell_type'].map(label),
                                   categories=[label[t] for t in calibration.index if t in label])
    return (ggplot(data, aes(x='age', y='age_estimate', color='dataset'))
            + geom_abline(slope=1, intercept=0, linetype='dashed', color='#7f7f7f')
            + geom_point(size=1.8, alpha=0.85)
            + free_facet_wrap('~panel', ncol=4)
            + labs(x='Reference age', y='Held-out estimate', color='Dataset')
            + theme_sctidy())


def _estimates(result):
    from plotnine import aes, element_text, geom_point, geom_pointrange, ggplot, labs, theme
    estimates = _table(result, 'estimates', 'estimates')
    has_age = 'age' in estimates and estimates['age'].notna().any()
    value = 'age' if has_age else 'index'
    data = estimates[estimates[value].notna()].copy()
    if not len(data):
        raise ValueError(f'result has no query unit with an {value}')
    data['sample'] = pd.Categorical(data['sample'], categories=list(pd.unique(estimates['sample'])))
    if has_age:
        data['extrapolated'] = data['extrapolated'].map({True: 'yes', False: 'no'})
        layer = (aes(x='sample', y='age', ymin='age_low', ymax='age_high', color='extrapolated'),
                 geom_pointrange(size=0.4), 'Estimated age (90% interval)')
    else:
        layer = (aes(x='sample', y='index'), geom_point(size=2), 'Maturity index')
    plot = (ggplot(data, layer[0]) + layer[1]
            + free_facet_wrap('~cell_type', ncol=4)
            + labs(x='Sample', y=layer[2])
            + theme_sctidy()
            + theme(axis_text_x=element_text(rotation=45, ha='right')))
    if has_age:
        from plotnine import scale_color_manual
        plot += scale_color_manual(values={'no': '#1a1a1a', 'yes': '#E63946'}, name='Clipped to\nreference range')
    return plot


def _has_age(table):
    return isinstance(table, pd.DataFrame) and 'age' in table and table['age'].notna().any()


def _result_level(result):
    """``level`` recorded in the result's query ``uns``, when available."""
    query = result.get('query')
    try:
        stored = _registry.section(query, _registry.MATURITY)
        for entry in stored.values():
            level = entry.get('parameters', {}).get('level')
            if level in ('cell_type', 'sample', 'both'):
                return level
    except Exception:
        pass
    return None


def _samples(result):
    from plotnine import (aes, geom_point, geom_segment, ggplot, labs, scale_shape_manual,
                          scale_y_continuous)
    estimates = result.get('estimates')
    if not isinstance(estimates, pd.DataFrame):
        raise ValueError("kind='samples' needs estimated ages in result['estimates']: run "
                         'estimate_maturity with a reference')
    sample_level = result.get('sample_level')
    sample_estimates = (sample_level.get('estimates')
                        if isinstance(sample_level, Mapping) else None)
    level = _result_level(result)
    if isinstance(sample_estimates, pd.DataFrame):
        cell_est, whole_est = estimates, sample_estimates
    elif level == 'sample':
        cell_est, whole_est = None, estimates
    elif level == 'cell_type':
        cell_est, whole_est = estimates, None
    elif (_has_age(estimates) and 'cell_type' in estimates
          and set(estimates['cell_type'].dropna().astype(str)) <= {'all'}
          and not estimates['sample'].duplicated().any()):
        # a level='sample' result without query metadata: one whole-sample unit per sample
        cell_est, whole_est = None, estimates
    else:
        cell_est, whole_est = estimates, None

    cell = cell_est[cell_est['age'].notna()].copy() if _has_age(cell_est) else None
    whole = whole_est[whole_est['age'].notna()].copy() if _has_age(whole_est) else None
    if (cell is None or not len(cell)) and (whole is None or not len(whole)):
        raise ValueError("kind='samples' needs estimated ages in result: run estimate_maturity "
                         'with a reference')

    # sample order follows the result (query samples first, then any whole-sample-only samples)
    order = []
    for table in (cell_est, whole_est):
        if not isinstance(table, pd.DataFrame) or 'sample' not in table:
            continue
        drawn = set()
        if table is cell_est and cell is not None and len(cell):
            drawn |= set(cell['sample'])
        if table is whole_est and whole is not None and len(whole):
            drawn |= set(whole['sample'])
        for sample in pd.unique(table['sample']):
            if sample in drawn and sample not in order:
                order.append(sample)
    n = len(order)
    position = {sample: n - 1 - i for i, sample in enumerate(order)}

    def extrapolated_flag(frame):
        if 'extrapolated' not in frame:
            return np.zeros(len(frame), dtype=bool)
        return frame['extrapolated'].astype('boolean').fillna(False).to_numpy(dtype=bool)

    def clipped_label(frame):
        return pd.Series(np.where(extrapolated_flag(frame), _CLIPPED, _IN_RANGE),
                         index=frame.index)

    frames = []
    if cell is not None and len(cell):
        parts = []
        for sample, part in cell.groupby('sample', sort=False):
            types = sorted({str(t) for t in part['cell_type']})
            k = len(types)
            offset = {t: (j - (k - 1) / 2) * 0.16 for j, t in enumerate(types)}
            part = part.copy()
            part['y'] = position[sample] + np.array([offset[str(t)] for t in part['cell_type']], dtype=float)
            parts.append(part)
        cell = pd.concat(parts)
        frames.append(pd.DataFrame({
            'sample': cell['sample'].to_numpy(),
            'row': cell['sample'].map({s: i for i, s in enumerate(order)}).to_numpy(),
            'y': cell['y'].to_numpy(dtype=float),
            'age': cell['age'].to_numpy(dtype=float),
            'age_low': np.nan,
            'age_high': np.nan,
            'cell_type': cell['cell_type'].to_numpy(),
            'layer': 'cell_type',
            'is_sample': False,
            'extrapolated': extrapolated_flag(cell),
            'clipped': clipped_label(cell).to_numpy(),
        }))
    if whole is not None and len(whole):
        low = (whole['age_low'].to_numpy(dtype=float) if 'age_low' in whole
               else np.full(len(whole), np.nan))
        high = (whole['age_high'].to_numpy(dtype=float) if 'age_high' in whole
                else np.full(len(whole), np.nan))
        frames.append(pd.DataFrame({
            'sample': whole['sample'].to_numpy(),
            'row': whole['sample'].map({s: i for i, s in enumerate(order)}).to_numpy(),
            'y': whole['sample'].map(position).to_numpy(dtype=float),
            'age': whole['age'].to_numpy(dtype=float),
            'age_low': low,
            'age_high': high,
            'cell_type': None,
            'layer': 'sample',
            'is_sample': True,
            'extrapolated': extrapolated_flag(whole),
            'clipped': clipped_label(whole).to_numpy(),
        }))
    data = pd.concat(frames, ignore_index=True)
    data['sample'] = pd.Categorical(data['sample'], categories=order)

    cell_data = data[~data['is_sample']]
    whole_data = data[data['is_sample']]
    plot = (ggplot(data, aes(x='age', y='y'))
            + geom_segment(data=whole_data,
                           mapping=aes(x='age_low', xend='age_high', y='y', yend='y'),
                           color='#1a1a1a', size=0.7, na_rm=True))
    cell_parts = [(cell_data[~cell_data['extrapolated']], {}),
                  (cell_data[cell_data['extrapolated']], {'fill': 'none'})]
    for part, extra in cell_parts:
        if len(part):
            plot += geom_point(data=part,
                               mapping=aes(x='age', y='y', color='cell_type', shape='clipped'),
                               size=1.8, alpha=0.85, na_rm=True, **extra)
    whole_parts = [(whole_data[~whole_data['extrapolated']], {}),
                   (whole_data[whole_data['extrapolated']], {'fill': 'none'})]
    for part, extra in whole_parts:
        if len(part):
            plot += geom_point(data=part,
                               mapping=aes(x='age', y='y', shape='clipped'),
                               color='#1a1a1a', size=3.4, na_rm=True, **extra)
    plot = plot + scale_shape_manual(values={_IN_RANGE: _POINT_SHAPE, _CLIPPED: _POINT_SHAPE},
                                     limits=[_IN_RANGE, _CLIPPED], name=None)
    plot = plot + scale_y_continuous(breaks=[position[s] for s in order], labels=list(order))
    plot = plot + labs(x='Estimated age', y='Sample', color='Cell type')
    plot = plot + theme_sctidy()
    return plot


def _genes(result, n_top_genes):
    from plotnine import aes, geom_point, geom_segment, geom_vline, ggplot, labs, scale_y_discrete
    signatures = _table(result, 'signatures', 'genes')
    data = signatures[signatures['weight'].notna() & (signatures['weight'] != 0)].copy()
    if not len(data):
        raise ValueError("kind='genes' needs clock weights (estimate_maturity with a reference)")
    data['magnitude'] = data['weight'].abs()
    data = (data.sort_values(['cell_type', 'magnitude'], ascending=[True, False], kind='stable')
            .groupby('cell_type', sort=False).head(n_top_genes))
    # one category per (cell type, gene), ordered by weight within each facet
    data = data.sort_values(['cell_type', 'weight'], kind='stable')
    data['key'] = data['gene'] + '\x1f' + data['cell_type']
    data['key'] = pd.Categorical(data['key'], categories=list(dict.fromkeys(data['key'])))
    data['direction'] = np.where(data['weight'] > 0, 'late (+)', 'early (-)')
    return (ggplot(data, aes(y='key', x='weight', color='direction'))
            + geom_vline(xintercept=0, color='#7f7f7f')
            + geom_segment(aes(x=0, xend='weight', y='key', yend='key'))
            + geom_point(size=1.8)
            + scale_y_discrete(labels=lambda keys: [k.split('\x1f')[0] for k in keys])
            + free_facet_wrap('~cell_type', ncol=4, scales='free_y')
            + labs(x='Clock weight (age units per reference SD)', y=None, color='Direction')
            + theme_sctidy())


def _ordered_names(labels, order, name):
    labels = [str(label) for label in labels]
    if order is None:
        return labels
    if isinstance(order, (str, bytes)):
        raise ValueError(f'{name} must be a sequence of names, not a single string')
    order = [str(value) for value in order]
    if not order:
        raise ValueError(f'{name} is empty')
    available = set(labels)
    unknown = [value for value in order if value not in available]
    if unknown:
        raise ValueError(f'{name} has unknown names: {unknown}')
    if len(set(order)) != len(order):
        raise ValueError(f'{name} has duplicate names')
    return order


def _age_unit(result):
    """Age unit recorded in the result's query ``uns``, defaulting to ``'days'``."""
    query = result.get('query')
    try:
        stored = _registry.section(query, _registry.MATURITY)
        for entry in stored.values():
            unit = entry.get('parameters', {}).get('age_unit')
            if isinstance(unit, str) and unit.strip():
                return unit
    except Exception:
        pass
    return 'days'


@single_threaded
def plot_maturity_heatmap(result, *, cell_type_order=None, sample_order=None, annotate=True,
                          show_calibration=True, title=None, axis_labels=True, figsize=None,
                          show=True, save=None, dpi=300):
    """Heatmap of estimated age per sample x cell type.

    Draws the estimated age of every query cell type in every sample as a coloured tile with
    its calibrated 90% interval and cell count, plus the whole-sample row and the right-hand
    reference-clock notes when the result has them. Display only: ``result`` is never modified
    and no file is written unless ``save`` is given.

    Parameters
    ----------
    result : required
        The dict returned by ``estimate_maturity``; it must come from a run with a reference
        (estimated ages). Never modified.
    cell_type_order : default None
        Sequence of row (query cell type) names to draw, in this order; a subset is allowed and
        unknown or duplicate names raise ``ValueError``. ``None`` keeps the first-appearance order.
    sample_order : default None
        Sequence of column (sample) names to draw, as ``cell_type_order``.
    annotate : default True
        Bool; write the age, interval and cell count in each tile, and ``n/a`` for missing tiles.
        ``False`` writes no tile text.
    show_calibration : default True
        Bool; draw the right-hand reference-clock note column and the spacer row. ``False`` uses
        the full width for the heatmap.
    title : default None
        String heading; ``None`` draws no heading.
    axis_labels : default True
        Set ``False`` to hide axis labels, tick marks and tick text.
    figsize : default None
        Positive finite ``(width, height)`` tuple in inches; ``None`` scales the figure with the
        number of rows and columns.
    show : default True
        Display once after optional export.
    save : default None
        Matplotlib image path (PNG, PDF, SVG); ``None`` skips export.
    dpi : default 300
        Positive finite export resolution in dots per inch.

    Returns
    -------
    ``matplotlib.figure.Figure`` (heatmap on the axes labelled ``'maturity_heatmap'``).

    Examples
    --------
    >>> from sctidy.stats.maturity_plotting import plot_maturity_heatmap
    >>> fig = plot_maturity_heatmap(maturity, show=False, save='maturity_heatmap.png')
    """
    if not isinstance(result, Mapping) or 'estimates' not in result:
        raise TypeError('result must be the dict returned by estimate_maturity')
    for name, value in (('annotate', annotate), ('show_calibration', show_calibration)):
        if not isinstance(value, bool):
            raise ValueError(f'{name} must be bool')
    estimates = result.get('estimates')
    if not isinstance(estimates, pd.DataFrame):
        raise ValueError('plot_maturity_heatmap needs estimated ages: run estimate_maturity '
                         'with a reference')
    sample_level = result.get('sample_level')
    sample_estimates = (sample_level.get('estimates')
                        if isinstance(sample_level, Mapping) else None)
    level = _result_level(result)
    if isinstance(sample_estimates, pd.DataFrame):
        cell_est, whole_est = estimates, sample_estimates
        cal_cell, cal_whole = result.get('calibration'), sample_level.get('calibration')
    elif level == 'sample':
        cell_est, whole_est = None, estimates
        cal_cell, cal_whole = None, result.get('calibration')
    elif level == 'cell_type':
        cell_est, whole_est = estimates, None
        cal_cell, cal_whole = result.get('calibration'), None
    elif ('cell_type' in estimates
          and set(estimates['cell_type'].dropna().astype(str)) <= {'all'}
          and not estimates['sample'].duplicated().any()):
        cell_est, whole_est = None, estimates
        cal_cell, cal_whole = None, result.get('calibration')
    else:
        cell_est, whole_est = estimates, None
        cal_cell, cal_whole = result.get('calibration'), None
    layers = [table for table in (cell_est, whole_est) if isinstance(table, pd.DataFrame)]
    if not any(_has_age(table) for table in layers):
        raise ValueError('plot_maturity_heatmap needs estimated ages: run estimate_maturity '
                         'with a reference')

    raw_types = (list(dict.fromkeys(cell_est['cell_type'].astype(str)))
                 if cell_est is not None and 'cell_type' in cell_est else [])
    types = _ordered_names(raw_types, cell_type_order, 'cell_type_order')
    raw_samples = []
    for table in (cell_est, whole_est):
        if isinstance(table, pd.DataFrame) and 'sample' in table:
            for value in pd.unique(table['sample']):
                sample = str(value)
                if sample not in raw_samples:
                    raw_samples.append(sample)
    samples = _ordered_names(raw_samples, sample_order, 'sample_order')
    unit = _age_unit(result)

    def grid(frame, column, fill=None):
        if frame is None or not types or column not in frame:
            return np.full((len(types), len(samples)), np.nan)
        data = frame.assign(sample=frame['sample'].astype(str),
                            cell_type=frame['cell_type'].astype(str))
        if column == 'extrapolated':
            data = data.assign(extrapolated=data['extrapolated'].astype(float))
        values = (data.pivot_table(index='cell_type', columns='sample', values=column,
                                   aggfunc='first')
                  .reindex(index=types, columns=samples)
                  .to_numpy(dtype=float, na_value=np.nan))
        if fill is not None:
            values = np.where(np.isfinite(values), values, fill)
        return values

    def whole_row(column, fill=None):
        if whole_est is None or column not in whole_est:
            return np.full(len(samples), np.nan)
        data = whole_est.assign(sample=whole_est['sample'].astype(str))
        if column == 'extrapolated':
            data = data.assign(extrapolated=data['extrapolated'].astype(float))
        values = data.set_index('sample')[column].reindex(samples).to_numpy(
            dtype=float, na_value=np.nan)
        if fill is not None:
            values = np.where(np.isfinite(values), values, fill)
        return values

    whole = whole_est is not None
    n_types, n_cols = len(types), len(samples)
    spacer = show_calibration and whole
    grids = {}
    for column, fill in (('age', None), ('age_low', None), ('age_high', None),
                         ('n_cells', None), ('extrapolated', 0.0)):
        blocks = [grid(cell_est, column, fill)]
        if whole:
            if spacer:
                blocks.append(np.full((1, n_cols), np.nan))
            blocks.append(whole_row(column, fill)[None, :])
        grids[column] = np.vstack(blocks)
    age, age_low = grids['age'], grids['age_low']
    age_high, n_cells, extrap = grids['age_high'], grids['n_cells'], grids['extrapolated']
    n_rows = age.shape[0]

    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from sctidy.plotting._plot_common import _plot_output

    with _plot_output(title, axis_labels, 'right', figsize, show, save, dpi) as finish:
        finite = age[np.isfinite(age)]
        if finite.size:
            vmin = np.floor(finite.min() / 5.0) * 5.0
            vmax = np.ceil(finite.max() / 5.0) * 5.0
        else:
            vmin, vmax = 0.0, 5.0
        if vmin == vmax:
            vmin -= 2.5
            vmax += 2.5
        if figsize is None:
            rows = n_types + (1 if whole else 0)
            if show_calibration:
                figsize = (max(9.6, 1.55 * n_cols + 4.9), 1.4 + 0.56 * rows)
            else:
                figsize = (max(5.0, 1.55 * n_cols + 1.5), 1.4 + 0.56 * rows)
        fig = plt.figure(figsize=figsize, layout='constrained')
        if show_calibration:
            gs = fig.add_gridspec(1, 2, width_ratios=[n_cols, 3.7])
            ax = fig.add_subplot(gs[0, 0], label='maturity_heatmap')
            ax_note = fig.add_subplot(gs[0, 1], sharey=ax)
        else:
            ax = fig.add_subplot(label='maturity_heatmap')
            ax_note = None

        cmap = matplotlib.colormaps['magma'].copy()
        cmap.set_bad('lightgrey')
        mesh = ax.pcolormesh(np.ma.masked_invalid(age), cmap=cmap, vmin=vmin, vmax=vmax,
                             edgecolors='white', linewidth=0.8)
        if spacer:
            ax.add_patch(Rectangle((0, n_types), n_cols, 1, facecolor='white',
                                   edgecolor='none', zorder=2))
        ax.set(xlim=(0, n_cols), ylim=(n_rows, 0))
        ax.set_xticks(np.arange(n_cols) + 0.5, samples, rotation=0, fontsize=10)
        yticks = list(np.arange(n_types) + 0.5)
        ylabels = list(types)
        if whole:
            yticks.append(n_rows - 0.5)
            ylabels.append('Whole sample')
        ax.set_yticks(yticks, ylabels, rotation=0, fontsize=9)
        ax.set_xlabel('Sample', fontsize=9)
        ax.set_ylabel('Cell type', fontsize=9)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

        if annotate:
            for i in range(n_rows):
                if spacer and i == n_types:
                    continue
                for j in range(n_cols):
                    if not np.isfinite(age[i, j]):
                        ax.text(j + 0.5, i + 0.5, 'n/a', ha='center', va='center',
                                fontsize=8, color='0.35')
                        continue
                    red, green, blue = mesh.cmap(mesh.norm(age[i, j]))[:3]
                    fg = ('white' if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.5
                          else '0.1')
                    dagger = '†' if extrap[i, j] > 0.5 else ''
                    ax.text(j + 0.5, i + 0.36, f'{age[i, j]:.1f}{dagger}', ha='center',
                            va='center', fontsize=11.5, fontweight='bold', color=fg)
                    if np.isfinite(age_low[i, j]) and np.isfinite(age_high[i, j]):
                        ax.text(j + 0.5, i + 0.62,
                                f'({age_low[i, j]:.0f}–{age_high[i, j]:.0f})',
                                ha='center', va='center', fontsize=8, color=fg)
                    if np.isfinite(n_cells[i, j]):
                        ax.text(j + 0.5, i + 0.82, f'n={int(n_cells[i, j]):,}', ha='center',
                                va='center', fontsize=7, color=fg, alpha=0.9)

        if show_calibration:
            def number(row, column):
                try:
                    return float(row[column])
                except Exception:
                    return np.nan

            def calibration_line(row):
                if row is None:
                    return 'reference calibration n/a'
                parts = []
                low, high = number(row, 'age_min'), number(row, 'age_max')
                if np.isfinite(low) and np.isfinite(high):
                    parts.append(f'ref {low:.1f}–{high:.1f} {unit}')
                datasets = number(row, 'n_datasets')
                if np.isfinite(datasets):
                    parts.append(f'{int(datasets)} datasets')
                mae = number(row, 'mae')
                parts.append(f'held-out MAE {mae:.1f} {unit}' if np.isfinite(mae)
                             else 'held-out MAE n/a')
                return ' | '.join(parts)

            def calibration_row(table, cell_type):
                if not isinstance(table, pd.DataFrame) or not len(table):
                    return None
                if 'cell_type' not in table:
                    return None
                hits = table.loc[table['cell_type'].astype(str) == str(cell_type)]
                return None if not len(hits) else hits.iloc[0]

            def note(row_y, clock, row):
                ax_note.text(0.02, row_y + 0.36, f'clock: {clock}', ha='left', va='center',
                             fontsize=8.5, color='0.1')
                ax_note.text(0.02, row_y + 0.68, calibration_line(row), ha='left', va='center',
                             fontsize=7.5, color='0.35')

            for i, cell_type in enumerate(types):
                reference = cell_type
                if cell_est is not None and 'reference_cell_type' in cell_est:
                    hits = cell_est.loc[cell_est['cell_type'].astype(str) == cell_type,
                                        'reference_cell_type']
                    for value in hits:
                        if pd.notna(value) and str(value).strip():
                            reference = str(value)
                            break
                note(i, reference, calibration_row(cal_cell, reference))
            if whole:
                whole_cal = (cal_whole.iloc[0] if isinstance(cal_whole, pd.DataFrame)
                             and len(cal_whole) else None)
                note(n_types + 1, 'whole sample (all cells pooled)', whole_cal)
            ax_note.set_xlim(0, 1)
            ax_note.set_ylim(n_rows, 0)
            ax_note.axis('off')
            cb = fig.colorbar(mesh, ax=ax_note, location='right', shrink=0.55, aspect=18,
                              pad=0.01, fraction=0.09)
            cb.set_label(f'Estimated age ({unit})', fontsize=8.5)
        else:
            cb = fig.colorbar(mesh, ax=ax, location='right', shrink=0.8,
                              label=f'Estimated age ({unit})')
        cb.ax.tick_params(labelsize=8)
        cb.outline.set_visible(False)

        if annotate:
            footnote = (f'Tile: estimated age in {unit} (bold), calibrated 90% interval and '
                        'cells in the unit; † extrapolated at the reference age boundary; grey '
                        'n/a = no estimate.')
        else:
            footnote = f'Tile: estimated age in {unit} (bold); grey n/a = no estimate.'
        if show_calibration:
            footnote += ('\nRight: reference clock mapped to the row, its reference age range '
                         'and datasets, and held-out MAE.')
        if whole:
            footnote += ' Bottom row: whole-sample clock pooled over all cells.'
        fig.supxlabel(footnote, fontsize=7.8, color='0.3')
        return finish(fig)


@single_threaded
def plot_maturity(result, *, kind='calibration', n_top_genes=20):
    """Plot an ``estimate_maturity`` result.

    - ``'calibration'``: held-out reference units, estimated vs true age (dashed identity
      line), coloured by dataset, one panel per cell type labelled with its MAE and the
      baseline MAE (always predicting the training mean age).
    - ``'estimates'``: query units per sample and cell type, age with its interval (red:
      clipped to the reference age range), or the index when there is no age.
    - ``'samples'``: one row per sample (first sample at the top), estimated age on x.
      Small points are cell-type ages coloured by cell type, vertically offset
      deterministically within the sample row; clipped ages are hollow. A large dark point
      with a horizontal interval is the whole-sample clock and its interval, from
      ``result['sample_level']`` or from ``estimates`` for a ``level='sample'`` result.
      A ``level='cell_type'`` result has no whole-sample age, so only cell-type points are
      drawn (no average is computed).
    - ``'genes'``: the ``n_top_genes`` clock genes with the largest absolute weight per cell
      type.

    Parameters
    ----------
    result : required
        The dict returned by ``estimate_maturity``.
    kind : default 'calibration'
        ``'calibration'``, ``'estimates'``, ``'samples'`` or ``'genes'``; ``'calibration'``,
        ``'samples'`` and ``'genes'`` need a reference result.
    n_top_genes : default 20
        Genes per cell type for ``kind='genes'``.

    Returns
    -------
    plotnine ggplot object (not drawn).

    Examples
    --------
    >>> from sctidy.stats.maturity_plotting import plot_maturity
    >>> plot = plot_maturity(maturity, kind='samples')
    """
    if not isinstance(result, Mapping) or 'estimates' not in result:
        raise TypeError('result must be the dict returned by estimate_maturity')
    if kind not in _KINDS:
        raise ValueError(f'kind must be one of {_KINDS}')
    if (isinstance(n_top_genes, (bool, np.bool_)) or not isinstance(n_top_genes, Integral)
            or n_top_genes < 1):
        raise ValueError('n_top_genes must be an integer >= 1')
    if kind == 'calibration':
        return _calibration(result)
    if kind == 'estimates':
        return _estimates(result)
    if kind == 'samples':
        return _samples(result)
    return _genes(result, int(n_top_genes))


@single_threaded
def plot_maturity_by_condition(result, *, condition=None, ncol=3):
    """Compare estimated age across experimental conditions per cell type.

    Points are the estimated age of each query unit, coloured by condition; a wide bar marks
    the mean age of each cell type x condition group, and each cell type gets its own y-axis
    panel. Display only: ``result`` is never modified and no file is written.

    Parameters
    ----------
    result : required
        The dict returned by ``estimate_maturity`` with estimated ages; ``result['estimates']``
        must have ``age``, ``sample`` and ``cell_type`` columns.
    condition : default None
        How to label the condition of each sample: ``None`` uses the sample id; a ``Mapping`` or
        ``pandas.Series`` of ``{sample: condition}`` (a missing sample raises ``KeyError``); or the
        name of an existing ``estimates`` column (unknown column raises ``ValueError``).
    ncol : default 3
        Positive integer; number of facet columns.

    Returns
    -------
    plotnine ggplot object (not drawn).

    Examples
    --------
    >>> from sctidy.stats.maturity_plotting import plot_maturity_by_condition
    >>> plot = plot_maturity_by_condition(maturity, condition={'s1': 'control', 's2': 'treated'})
    """
    if not isinstance(result, Mapping) or 'estimates' not in result:
        raise TypeError('result must be the dict returned by estimate_maturity')
    if (isinstance(ncol, (bool, np.bool_)) or not isinstance(ncol, Integral)
            or ncol < 1):
        raise ValueError('ncol must be an integer >= 1')
    estimates = result.get('estimates')
    if not isinstance(estimates, pd.DataFrame):
        raise TypeError('result must be the dict returned by estimate_maturity')
    for column in ('age', 'sample', 'cell_type'):
        if column not in estimates:
            raise ValueError(f'result["estimates"] is missing the {column!r} column')
    if not (condition is None or isinstance(condition, (str, Mapping, pd.Series))):
        raise TypeError('condition must be None, a column name, a mapping or a pandas Series')
    if isinstance(condition, str) and condition not in estimates:
        raise ValueError(f'condition={condition!r} is not a column of result["estimates"]')

    data = estimates[estimates['age'].notna()].copy()
    if not len(data):
        raise ValueError('result has no query unit with an age')
    if condition is None:
        x_label = 'Sample'
        data['condition'] = data['sample'].astype(str)
    elif isinstance(condition, str):
        x_label = 'Experimental condition'
        data['condition'] = data[condition].astype(str)
    else:
        x_label = 'Experimental condition'
        mapping = {str(key): value for key, value in dict(condition).items()}
        samples = [str(sample) for sample in pd.unique(estimates['sample'])]
        missing = [sample for sample in samples if sample not in mapping]
        if missing:
            raise KeyError(f'condition is missing samples: {missing}')
        data['condition'] = data['sample'].astype(str).map(mapping).astype(str)
    data['cell_type'] = data['cell_type'].astype(str)
    cond_mean = data.groupby(['cell_type', 'condition'], as_index=False)['age'].mean()

    from plotnine import (aes, element_text, facet_wrap, geom_crossbar, geom_point, ggplot,
                          labs, position_jitter, theme)
    return (ggplot(data, aes(x='condition', y='age'))
            + geom_point(aes(color='condition'), size=1.5, alpha=0.85,
                         position=position_jitter(width=0.12, height=0.0, random_state=0))
            + geom_crossbar(data=cond_mean,
                            mapping=aes(x='condition', y='age', ymin='age', ymax='age'),
                            width=0.45, alpha=0.25, color='#333333')
            + facet_wrap('~ cell_type', ncol=int(ncol), scales='free_y')
            + labs(x=x_label, y='Estimated age', color='Condition')
            + theme_sctidy()
            + theme(axis_text_x=element_text(rotation=45, ha='right')))
