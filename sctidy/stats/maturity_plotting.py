"""Plotnine views of ``estimate_maturity`` results: held-out calibration, query estimates and
clock genes. No computation beyond selecting and ordering rows; plots are returned undrawn.
"""
from collections.abc import Mapping
from numbers import Integral

import numpy as np
import pandas as pd

from sctidy.core._threads import single_threaded
from sctidy.plotting._plotnine_compat import free_facet_wrap, theme_sctidy

__all__ = ['plot_maturity']

_KINDS = ('calibration', 'estimates', 'genes')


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
    - ``'genes'``: the ``n_top_genes`` clock genes with the largest absolute weight per cell
      type.

    Parameters
    ----------
    result : required
        The dict returned by ``estimate_maturity``.
    kind : default 'calibration'
        ``'calibration'``, ``'estimates'`` or ``'genes'``; ``'calibration'`` and ``'genes'`` need a
        reference result.
    n_top_genes : default 20
        Genes per cell type for ``kind='genes'``.

    Returns
    -------
    plotnine ggplot object (not drawn).

    Examples
    --------
    >>> from sctidy.stats.maturity_plotting import plot_maturity
    >>> plot = plot_maturity(maturity, kind='estimates')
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
    return _genes(result, int(n_top_genes))
