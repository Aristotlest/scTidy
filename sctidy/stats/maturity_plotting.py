"""Plotnine views of ``estimate_maturity`` results: held-out calibration, query estimates,
per-sample ages and clock genes. No computation beyond selecting and ordering rows; plots are
returned undrawn.
"""
from collections.abc import Mapping
from numbers import Integral

import numpy as np
import pandas as pd

from sctidy.core._threads import single_threaded
from sctidy.plotting._plotnine_compat import free_facet_wrap, theme_sctidy

__all__ = ['plot_maturity']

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
        stored = query.uns.get('sctidy', {}).get('maturity', {})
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
