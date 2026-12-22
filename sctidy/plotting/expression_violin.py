"""Standalone combined expression violin preparation, tests and plotting.

Python port of r_scripts/plot_expression_violin.R (seurat_violin_impl,
bulk_violin_impl, faceted_violin and the public wrapper). Computed plot data
(ggplot2 4.0.1 StatYdensity/StatBoxplot layers, brackets, labels, scales,
facets, titles and theme sizes) are checked against ggplot2::ggplot_build() in
tests/plotting/test_expression_violin_r_oracle.py. Bulk tables get log2(x+1)
by default (as in R), so they are expected on a linear scale such as TPM;
already-log tables must pass log_transform=False. A bulk object
(``uns['sctidy']['data_type'] == 'bulk'``) is plotted per sample from its own
matrix and obs, and log2(x+1) follows its recorded value_type. No automatic
saving, normalization or biological-replicate inference from cells.
"""
from copy import deepcopy
from collections.abc import Mapping
import numbers
import numpy as np
import pandas as pd
from sctidy.plotting.visualization import _start, _expression, _column, _requests, _labels, _obs_column
from sctidy._utils.checks import _real
from sctidy.core._threads import single_threaded
from sctidy._r.stats import p_adjust_bh, r_wilcox_test_p
from sctidy.core._api_utils import nonempty_strings
from sctidy.core._boundary import sctidy_io
from sctidy.core.plot_data import _plot_data_decorator as plot_data
from sctidy._utils.facets import (
    _facet_name,
    _facet_labels,
    _facet_levels,
)
from sctidy.core._idents import resolve_groupby
from sctidy.core._api_utils import data_type_of

__all__ = ['plot_expression_violin', 'prepare_bulk_violin', 'plot_bulk_violin',
           'prepare_sc_violin', 'compare_sc_violin_groups', 'plot_sc_violin']


def _detach(frame):
    result = frame.copy(deep=True)
    for col in result:
        if pd.api.types.is_object_dtype(result[col].dtype):
            result[col] = [deepcopy(v) for v in result[col]]
    result.attrs = deepcopy(frame.attrs)
    return result


def _pairs(comparisons):
    if not isinstance(comparisons, (list, tuple)) or not comparisons:
        raise ValueError('comparisons must contain distinct two-group pairs')
    pairs = []
    for pair in comparisons:
        values = nonempty_strings(pair, 'comparison groups', unique=True)
        if len(values) != 2 or frozenset(values) in [frozenset(p) for p in pairs]:
            raise ValueError('comparisons must contain unique unordered two-group pairs')
        pairs.append(tuple(values))
    return pairs


def _ordered(groups, order):
    if order is None:
        return groups
    order = nonempty_strings(order, 'group_order', unique=True)
    return [g for g in order if g in groups] + [g for g in groups if g not in order]


def _palette(colors, groups, default=None):
    """R colour resolution: None -> ``default`` (backend default palette);
    a mapping must cover ``groups`` (extra names allowed); an unnamed sequence
    must hold exactly one colour per group and follows ``groups``."""
    from matplotlib.colors import to_rgba
    if colors is None:
        return dict(default or {})
    if isinstance(colors, Mapping):
        nonempty_strings(colors.keys(), 'color_values names', unique=True)
        palette = dict(colors)
        if not set(groups) <= set(palette):
            raise ValueError('color_values is missing displayed groups: '
                             + ', '.join(g for g in groups if g not in palette))
    else:
        if isinstance(colors, (str, bytes)):
            raise ValueError('color_values must be a mapping or color sequence')
        try:
            values = list(colors)
        except TypeError as exc:
            raise ValueError('color_values must be a color sequence') from exc
        if len(values) != len(groups):
            raise ValueError('Unnamed color_values must have exactly one color per displayed group.')
        palette = dict(zip(groups, values))
    for value in palette.values():
        if not isinstance(value, str) or not value:
            raise ValueError('color_values must contain valid color strings')
        try:
            to_rgba(value)
        except ValueError:
            raise ValueError(f'color_values contains invalid colors: {value}') from None
    return palette


# ---------------------------------------------------------------- R formatting
_PT = 72.27 / 25.4            # ggplot2 .pt: text size in mm -> points


def _r_format(x, digits):
    """R ``format(x, digits=digits)`` / formatReal for one finite double."""
    x = float(x)
    if x == 0:
        return '0'
    neg = x < 0
    mant, exp = f'{abs(x):.{digits - 1}e}'.split('e')
    kp = int(exp)
    sig = mant.replace('.', '').rstrip('0') or '0'
    nsig = len(sig)
    rgt = max(0, nsig - kp - 1)
    width_fixed = neg + (kp + 1 if kp >= 0 else 1) + (rgt + 1 if rgt else 0)
    width_sci = neg + (nsig + 1 if nsig > 1 else 1) + (4 if abs(kp) < 100 else 5)
    if width_fixed <= width_sci:
        return f'{x:.{rgt}f}'
    body = sig[0] + ('.' + sig[1:] if nsig > 1 else '')
    return ('-' if neg else '') + body + 'e' + ('-' if kp < 0 else '+') + f'{abs(kp):02d}'


def _r_character(x):
    """R ``as.character(<double>)`` as used by ``paste0`` (15 significant digits).
    Missing and infinite values print as Python's ``nan``/``inf``."""
    x = float(x)
    if np.isnan(x):
        return 'nan'
    if np.isinf(x):
        return 'inf' if x > 0 else '-inf'
    return _r_format(x, 15)


def _r_signif_label(x):
    """R ``paste0(signif(x, 3))``."""
    from sctidy._r.stats import _signif
    x = float(x)
    return _r_character(_signif(x, 3) if np.isfinite(x) else x)


def _r_format_pval(p):
    """R ``format.pval(p, digits = 2, eps = 1e-4)`` for one value."""
    p = float(p)
    if np.isnan(p):
        return 'nan'
    if p < 1e-4:
        return '<1e-04'
    return _r_format(p, 2)


# ---------------------------------------------------------------- R violin stat
def _r_approx1(x, y, v):
    """R ``approx(x, y, v, ties = "ordered")`` (C approx1 bisection), rule 1."""
    n = len(x)
    if v < x[0] or v > x[n - 1]:
        return np.nan
    i, j = 0, n - 1
    while i < j - 1:
        ij = (i + j) // 2
        if v < x[ij]:
            j = ij
        else:
            i = ij
    if v == x[j]:
        return y[j]
    if v == x[i]:
        return y[i]
    return y[i] + (y[j] - y[i]) * ((v - x[i]) / (x[j] - x[i]))


def _r_density(y, bw, start, stop, n=512):
    """R 4.4 ``density(y, bw = bw, n = n, from = start, to = stop)`` (gaussian,
    linear binning + FFT, new coordinates); returns (grid, density)."""
    from sctidy._r.stats import _approx, _bin_dist, _dnorm, _seq_len_out
    lo, up = start - 4 * bw, stop + 4 * bw
    binned = _bin_dist(y, lo, up, n)
    kords = _seq_len_out(0.0, (2 * n - 1) / (n - 1) * (up - lo), 2 * n)
    kords[n + 1:] = -kords[1:n][::-1]
    kords = _dnorm(kords, bw)
    conv = np.fft.ifft(np.fft.fft(binned) * np.conj(np.fft.fft(kords)))
    dens = np.maximum(0.0, conv.real[:n])
    grid = _seq_len_out(start, stop, n)
    return grid, _approx(_seq_len_out(lo, up, n), dens, grid)


def _r_ydensity_group(data):
    """ggplot2 4.0.1 StatYdensity$compute_group (trim = TRUE, bw = "nrd0",
    n = 512, quantiles 0.25/0.5/0.75 appended, grid rows equal to a quantile
    removed). Groups with fewer than two values are dropped with a warning."""
    import warnings
    from sctidy._r.stats import _bw_nrd0
    from sctidy._r.stats import r_quantile7
    y = data['y'].to_numpy(dtype=float)
    if len(y) < 2:
        warnings.warn('Groups with fewer than two datapoints have been dropped.', UserWarning, stacklevel=2)
        return pd.DataFrame()
    bw = _bw_nrd0(y)
    grid, dens = _r_density(y, bw, float(y.min()), float(y.max()))
    nx = len(y)
    top = np.nanmax(dens)
    xs = data['x'].to_numpy(dtype=float)
    x = (xs.min() + xs.max()) / 2 if np.unique(xs).size > 1 else xs[0]
    out = pd.DataFrame({'x': np.full(len(grid), x), 'density': dens, 'scaled': dens / top,
                        'ndensity': dens / top, 'count': dens * nx, 'wdensity': dens * nx,
                        'n': np.full(len(grid), float(nx)), 'y': grid, 'width': np.full(len(grid), .9)})
    probs = np.array([.25, .5, .75])
    quants = r_quantile7(y, probs)
    rows = {var: [_r_approx1(grid, out[var].to_numpy(), q) for q in quants]
            for var in out.columns if var != 'y'}
    rows.update(y=quants, quantile=probs)
    out = out.loc[~np.isin(grid, quants)]
    out['quantile'] = np.nan
    return pd.concat([out, pd.DataFrame(rows)[out.columns]], ignore_index=True)


_STAT_CACHE = {}


def _r_violin(scale='area', **kwargs):
    """geom_violin layer whose stat is the ggplot2 4.0.1 StatYdensity port."""
    if 'stat' not in _STAT_CACHE:
        from plotnine.stats.stat import stat
        from plotnine.stats.stat_ydensity import stat_ydensity

        class stat_r_ydensity(stat_ydensity):
            def compute_group(self, data, scales):
                return _r_ydensity_group(data)

            def compute_panel(self, data, scales):
                data = stat.compute_panel(self, data, scales)
                if not len(data):
                    return data
                if self.params['scale'] == 'width':
                    data['violinwidth'] = data['scaled']
                else:                                     # 'area': density / panel max
                    data['violinwidth'] = data['density'] / np.nanmax(data['density'])
                return data

        _STAT_CACHE['stat'] = stat_r_ydensity
    return _STAT_CACHE['stat'](geom='violin', scale=scale, trim=True, **kwargs)


def _keep_oob(x, range=(0, 1), only_finite=True):
    return x


def _x_scale(groups):
    """R discrete x: integer positions, labels, continuous range [0.4, k + 0.6]."""
    from plotnine import scale_x_continuous
    k = len(groups)
    return scale_x_continuous(breaks=list(range(1, k + 1)), labels=list(groups), limits=(1, max(k, 1)),
                              expand=(0, .6), oob=_keep_oob)


def _compose(plots, ncol):
    """patchwork::wrap_plots(plots, ncol): byrow, empty cells padded."""
    if len(plots) == 1:
        return plots[0]
    from plotnine.composition import Beside, plot_spacer
    ncol = int(ncol)
    rows = []
    for start in range(0, len(plots), ncol):
        row = plots[start:start + ncol]
        rows.append(Beside(row + [plot_spacer() for _ in range(ncol - len(row))]))
    return _fresh_stack(rows)


def _style(point_size, offset, columns, seed):
    for value, name in ((point_size, 'point_size'), (offset, 'p_value_label_offset')):
        if _real(value, name) < 0:
            raise ValueError(f'{name} must be nonnegative')
    if columns is not None and (isinstance(columns, (bool, np.bool_)) or
            not isinstance(columns, numbers.Integral) or not 1 <= columns <= np.iinfo(np.int32).max):
        raise ValueError('plot_n_columns must be a positive integer')
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, numbers.Integral) or not 0 <= seed <= np.iinfo(np.int32).max:
        raise ValueError('random_seed must be a nonnegative 32-bit integer')


def _cell_p(x, y):
    # R 4.6 wilcox.test(x, y) defaults: exact (conditional on ties) when both n < 50.
    return r_wilcox_test_p(x, y)


def _bulk_p(x, y):
    # R wilcox.test(a, b, exact = FALSE, correct = TRUE), R 4.6 asymptotic arithmetic.
    return r_wilcox_test_p(x, y, exact=False)


# Faceted mode (R faceted_violin): one facet column; BH n spans every requested
# feature x observed facet x comparison, including NA hypotheses.
_FACET_STAT_COLUMNS = ['feature', 'facet_value', 'group1', 'group2', 'n_group1', 'n_group2',
                       'median_group1', 'median_group2', 'p_value', 'testability']
# R faceted_violin stats column order (bulk adds gene/facet after label_y).
# ``fdr`` is R's ``p_fdr``; the R name stays only in the plot label text.
_FACET_R_COLUMNS = _FACET_STAT_COLUMNS + ['label_y', 'gene_id', 'facet', 'fdr', 'label', 'label_x']


def _facet_columns(stats):
    return stats[[c for c in _FACET_R_COLUMNS if c in stats]]


def _facet_n(facet_n_columns):
    if facet_n_columns is not None and (isinstance(facet_n_columns, (bool, np.bool_)) or
            not isinstance(facet_n_columns, numbers.Integral) or
            not 1 <= facet_n_columns <= np.iinfo(np.int32).max):
        raise ValueError('facet_n_columns must be None or one positive integer')


def _facet_tests(frame, features, facets, pairs, groups, *, cell):
    """Feature x facet x comparison rank-sum table with facet-level BH.

    frame holds rows with nonmissing groups; cell uses R 4.6 wilcox.test defaults
    (exact under ties when both n < 50), bulk uses asymptotic with continuity. label_y is added by _facet_label_y.
    """
    feat = frame.feature.astype(object).to_numpy()
    fac = frame.facet_value.astype(object).to_numpy()
    grp = frame.group.astype(object).to_numpy()
    val = frame.value.to_numpy(dtype=float)
    gene = None if cell else frame.gene_id.to_numpy(dtype=object)
    records = []
    for feature in features:
        for facet in facets:
            mask = (feat == feature) & (fac == facet)
            v, g = val[mask], grp[mask]
            missing = (not cell) and all(pd.isna(x) for x in gene[mask])
            for g1, g2 in pairs:
                a = v[(g == g1) & np.isfinite(v)]
                b = v[(g == g2) & np.isfinite(v)]
                reason = ('missing_gene' if missing else 'insufficient_samples' if min(len(a), len(b)) < 2
                          else 'constant_expression' if np.unique(np.concatenate([a, b])).size == 1 else 'tested')
                if reason != 'tested':
                    p = np.nan
                elif cell:
                    p = _cell_p(a, b)
                else:
                    p = _bulk_p(a, b)
                row = {'feature': feature, 'facet_value': facet, 'group1': g1, 'group2': g2,
                       'n_group1': len(a), 'n_group2': len(b),
                       'median_group1': float(np.median(a)) if len(a) else np.nan,
                       'median_group2': float(np.median(b)) if len(b) else np.nan,
                       'p_value': p, 'testability': reason}
                records.append(row)
    stats = pd.DataFrame.from_records(records, columns=_FACET_STAT_COLUMNS)
    for col in ('n_group1', 'n_group2'):
        stats[col] = stats[col].astype(int)
    for col in ('median_group1', 'median_group2', 'p_value'):
        stats[col] = stats[col].astype(float)
    stats['fdr'] = p_adjust_bh(stats.p_value.to_numpy(dtype=float), len(features) * len(facets) * len(pairs))
    stats['label'] = ['BH=' + _r_signif_label(q) if state == 'tested' else f'{state}; test NA'
                      for q, state in zip(stats.fdr, stats.testability)]
    stats['facet_value'] = pd.Categorical(stats.facet_value, categories=facets, ordered=True)
    positions = {g: i + 1 for i, g in enumerate(groups)}
    x1 = stats.group1.map(positions).astype(float)
    x2 = stats.group2.map(positions).astype(float)
    # An absent requested group has no x coordinate; keep its NA label centered in its panel.
    stats['label_x'] = ((x1 + x2) / 2).fillna((len(groups) + 1) / 2)
    stats.attrs['bh_n'] = len(features) * len(facets) * len(pairs)
    return stats


def _facet_label_y(stats, frame, pairs, offset):
    """R label_y: facet-panel max + (offset + j*max(offset, .12)) * feature x facet span."""
    feat = frame.feature.astype(object).to_numpy()
    fac = frame.facet_value.astype(object).to_numpy()
    val = frame.value.to_numpy(dtype=float)
    index = {frozenset(p): j for j, p in enumerate(pairs)}
    result = []
    for feature, facet, g1, g2 in zip(stats.feature, stats.facet_value.astype(object), stats.group1, stats.group2):
        v = val[(feat == feature) & (fac == facet)]
        v = v[np.isfinite(v)]
        lo, hi = (float(v.min()), float(v.max())) if len(v) else (0.0, 0.0)
        span = max(hi - lo, abs(lo), abs(hi), 1.0)
        j = index.get(frozenset((g1, g2)), 0)
        result.append(hi + (float(offset) + j * max(float(offset), .12)) * span)
    return np.asarray(result, dtype=float)


_FACET_CAPTION = 'Two-sided Wilcoxon; BH across requested features x observed facets x comparisons.'


def _plot_faceted(frame, stats, *, features, facets, groups, palette, facet_column,
                  facet_n_columns, plot_n_columns, point_size, random_seed, y_label, default_columns):
    """R faceted_violin plots: one ggplot per feature with an inner
    facet_wrap(~facet_value, drop = FALSE), wrapped plot_n_columns per row."""
    from plotnine import (aes, geom_blank, geom_boxplot, geom_point, geom_segment, geom_text,
                          position_jitter, scale_y_continuous, scale_fill_manual, theme_bw, theme,
                          element_blank, element_rect, element_text, labs)
    from sctidy.plotting._plotnine_compat import free_facet_wrap
    frame = frame.loc[np.isfinite(frame.value.to_numpy(dtype=float))].copy()
    positions = {g: i + 1 for i, g in enumerate(groups)}
    frame['_x'] = frame.group.astype(object).map(positions).astype(float)
    frame['facet_value'] = pd.Categorical(frame.facet_value.astype(object), categories=facets, ordered=True)
    ann_all = stats.copy(deep=True)
    ann_all['facet_value'] = pd.Categorical(ann_all.facet_value.astype(object), categories=facets, ordered=True)
    panels = pd.DataFrame({'facet_value': pd.Categorical(facets, categories=facets, ordered=True)})
    plots = []
    for feature in features:
        dat = frame.loc[frame.feature.astype(object).eq(feature)].copy()
        ann = ann_all.loc[ann_all.feature.astype(object).eq(feature)].copy()
        valid = dat.value.to_numpy(dtype=float)
        lo, hi = (float(valid.min()), float(valid.max())) if len(valid) else (0.0, 0.0)
        drop = max(hi - lo, abs(lo), abs(hi), 1.0) * .02
        ann['xmin'] = ann.group1.map(positions).astype(float)
        ann['xmax'] = ann.group2.map(positions).astype(float)
        # R draws brackets with na.rm = TRUE: absent groups (NA x) are dropped.
        brackets = ann.loc[ann.xmin.notna() & ann.xmax.notna()].copy()
        brackets['tick_y'] = brackets.label_y - drop
        p = (_violin_plot_class()(dat, aes('_x', 'value', group='group'))
             + _r_violin(mapping=aes(fill='group'), alpha=.35)
             # outlier.shape = NA: outliers stay in the data but are not drawn.
             + geom_boxplot(aes(fill='group'), width=.16, outlier_alpha=0, outlier_size=0)
             + geom_point(position=position_jitter(width=.1, height=0,
                 random_state=np.random.RandomState(int(random_seed))), size=float(point_size), alpha=.6)
             + geom_blank(data=panels, inherit_aes=False)
             + geom_segment(brackets, aes(x='xmin', xend='xmax', y='label_y', yend='label_y'),
                            inherit_aes=False, size=.5)
             + geom_segment(brackets, aes(x='xmin', xend='xmin', y='label_y', yend='tick_y'),
                            inherit_aes=False, size=.5)
             + geom_segment(brackets, aes(x='xmax', xend='xmax', y='label_y', yend='tick_y'),
                            inherit_aes=False, size=.5)
             + geom_text(ann, aes(x='label_x', y='label_y', label='label'),
                         inherit_aes=False, size=3 * _PT, va='bottom')
             + free_facet_wrap('~facet_value', ncol=facet_n_columns, drop=False,
                               labeller=lambda value: f'{facet_column} = {value}')
             + _x_scale(groups)
             + scale_fill_manual(values=palette, limits=list(groups), drop=False)
             + scale_y_continuous(expand=(.05, 0, .18, 0))
             + theme_bw() + theme(legend_position='none', axis_title_x=element_blank(),
                                  plot_title=element_text(ha='left'),
                                  # R theme_bw strips: fill grey85, colour grey20.
                                  strip_background=element_rect(fill='#D9D9D9', color='#333333'))
             + labs(x='', title=feature, y=y_label(feature), caption=_FACET_CAPTION))
        plots.append(p)
    ncol = int(plot_n_columns) if plot_n_columns is not None else min(len(plots), default_columns)
    return _compose(plots, ncol)


def _fresh_stack(rows):
    """Stack of feature rows that redraws from fresh copies on every draw/save.

    plotnine 0.15.1 compositions assign each subplot's figure/gridspec before
    drawing; ViolinPlot redraw cleanup would drop that state on a second draw.
    The rows themselves are never drawn, so copies of the current rows (which
    include anything added with ``&``, ``*`` or ``+``, e.g. a figure size) are pristine.
    """
    from plotnine.composition import Stack

    class FacetStack(Stack):
        def draw(self, *, show=False):
            return Stack(deepcopy(self.items)).draw(show=show)

        def save(self, filename, format=None, dpi=None, **kwargs):
            self.draw().savefig(filename, format=format, dpi=dpi)

    return FacetStack(rows)


def _object_kind(data):
    """'bulk' or 'cells' for AnnData/sctidy_object input, None for tables."""
    from anndata import AnnData
    from sctidy.core.tidy_object import sctidy_object
    if not isinstance(data, (AnnData, sctidy_object)):
        return None
    return 'bulk' if data_type_of(data) == 'bulk' else 'cells'


def _reject_bulk(data, caller):
    """Cell violins read cells; a bulk object goes to the sample-level violin."""
    if _object_kind(data) == 'bulk':
        raise ValueError(
            f"{caller}() draws cells and received a bulk object (uns['sctidy']['data_type'] == "
            "'bulk'); use plot_expression_violin(bulk_object, features, groupby=..., "
            "comparisons=...) for sample-level violins, or prepare_bulk_violin with an expression "
            'table and sample metadata.')


def _table_input(table, caller):
    """compare_sc_violin_groups / plot_sc_violin take the prepare_sc_violin table, not an object."""
    _reject_bulk(table, caller)
    if _object_kind(table) is not None:
        raise TypeError(f'{caller}() takes the table returned by prepare_sc_violin, not an object')


# log2(x + 1) per bulk value_type (read_sc_object(platform='bulk') VALUE_TYPES): linear scales
# are transformed, log_expression is already log. 'protein' is left out: abundances are stored
# both as linear intensities and as log values, so the scale must be stated.
_BULK_LOG = {'counts': True, 'tpm': True, 'fpkm': True, 'log_expression': False}
_BULK_Y_NAME = {'counts': 'counts', 'tpm': 'TPM', 'fpkm': 'FPKM', 'protein': 'protein'}
# Synthetic metadata column holding the obs_names of a bulk object (its sample IDs).
_OBS_ID = 'obs_id'


def _bulk_record(adata):
    root = adata.uns.get('sctidy')
    return root if isinstance(root, Mapping) else {}


def _bulk_source(adata, source, caller):
    """``source=None`` of a bulk object: the source registered with the object's value_type."""
    from sctidy.core._sources import COUNTS, resolve_source, sources_of_kind
    if source is not None:
        return source
    record = _bulk_record(adata)
    value_type = record.get('value_type')
    if value_type == COUNTS:
        return resolve_source(adata, None, COUNTS)
    found = sources_of_kind(adata, value_type) if isinstance(value_type, str) else []
    if len(found) == 1:
        return found[0]
    defaults = record.get('defaults')
    default = defaults.get('source') if isinstance(defaults, Mapping) else None
    if default in found:
        return default
    raise ValueError(f"{caller}: source=None takes the source registered with the bulk object's "
                     f"value_type ({value_type!r}) in uns['sctidy']['sources'], and "
                     f"{'several are' if found else 'none is'} registered; pass source explicitly "
                     "('X' or 'layer:<key>')")


def _bulk_scale(adata, source, log_transform, caller):
    """(log_transform, y title) for a bulk object, from the registered kind of ``source``."""
    from sctidy.core._sources import registered_kind
    kind = registered_kind(adata, source)
    if log_transform is None:
        if kind not in _BULK_LOG:
            what = (f'registered as {kind!r}, which is stored both linear and log-scaled'
                    if kind == 'protein' else
                    f'registered as {kind!r}' if kind is not None else 'not registered')
            raise ValueError(f"{caller}: log_transform=None follows the bulk value_type of the "
                             f"source, but {source!r} is {what}; pass log_transform=True for "
                             "linear values (log2(x+1)) or False for already-log values")
        log_transform = _BULK_LOG[kind]
    elif not isinstance(log_transform, (bool, np.bool_)):
        raise ValueError('log_transform must be None or boolean')
    elif log_transform and kind == 'log_expression':
        raise ValueError(f"{caller}: {source!r} is registered as 'log_expression' (already log "
                         'scale); pass log_transform=False or None')
    title = f"log2({_BULK_Y_NAME.get(kind, 'x')} + 1)" if log_transform else 'Expression'
    return bool(log_transform), title


def _bulk_object_input(data, features, feature_aliases, source, log_transform, caller):
    """Genes x samples table and sample metadata of a bulk object, for prepare_bulk_violin.

    Only the requested (and aliased) genes are read; the sample IDs are the obs_names,
    stored in a synthetic metadata column. Returns (expression, metadata, sample column,
    log_transform, y title).
    """
    from scipy import sparse
    from sctidy.core.single_cell import _source
    adata = getattr(data, 'adata', data)
    _start(adata)
    source = _bulk_source(adata, source, caller)
    log_transform, title = _bulk_scale(adata, source, log_transform, caller)
    matrix, var = _source(adata, source)
    requested = nonempty_strings(features, 'features', unique=True)
    aliases = list((feature_aliases or {}).values()) if isinstance(feature_aliases, Mapping) else []
    wanted = [g for g in dict.fromkeys(requested + [str(a) for a in aliases]) if g in var.index]
    if not wanted:
        raise ValueError(f'{caller}: none of the features are in the source {source!r}')
    values = matrix[:, var.index.get_indexer(wanted)]
    values = values.toarray() if sparse.issparse(values) else np.asarray(values)
    samples = pd.Index(adata.obs_names.astype(str))
    expression = pd.DataFrame(values.T.astype(float), index=pd.Index(wanted), columns=samples)
    meta = _detach(adata.obs)
    column = _OBS_ID
    while column in meta:
        column = '_' + column
    meta.insert(0, column, samples.to_numpy())
    meta.index = pd.RangeIndex(len(meta))
    return expression, meta, column, log_transform, title


@plot_data
@sctidy_io
@single_threaded
def prepare_bulk_violin(expression_data, sample_metadata, features, comparisons, *,
                     gene_column=0, sample_column='sample_id', groupby='groups_',
                     log_transform=True, feature_aliases=None, point_size=1.0,
                     plot_n_columns=5, p_value_label_offset=0.12, random_seed=42,
                     color_values=None, row_names=None, sample_names=None, group_order=None,
                     facet_column=None, facet_n_columns=None):
    """Prepare detached bulk data and sample-level tests, without rendering.

    ``log_transform=True`` (R default) applies log2(x+1) and titles the y axis
    'log2(TPM + 1)'; input is expected on a linear scale such as TPM. Pass
    ``log_transform=False`` for already-log data (y title 'Expression').

    ``facet_column`` (R faceted_violin) names one categorical sample_metadata
    column aligned by sample ID; tests then run per feature x facet x
    comparison with BH n = features x observed facets x comparisons, and
    comparison groups may be absent. ``facet_n_columns`` sets panels per row.

    As in R, stats and df carry ``facet`` (the panel label: the feature, or
    ``"feature (actual)"`` for an alias), labels are
    ``"P=<format.pval>; BH=<format.pval>"`` (``digits = 2, eps = 1e-4``) and
    the default palette is ``colorRampPalette(c("#4C78A8", "#E45756",
    "#59A14F"))`` over the comparison groups in comparison order (faceted:
    ``hcl.colors(n, "Dark 3")`` over the final group order).

    Parameters
    ----------
    expression_data : required
        Genes x samples ``DataFrame`` (with a gene ID column or gene index) or a 2-D numeric NumPy
        array (requires ``row_names`` and ``sample_names``); no infinite values.
    sample_metadata : required
        ``DataFrame`` with unique columns including ``sample_column`` and ``groupby``; every
        expression sample must have a row.
    features : required
        Unique non-empty feature IDs to plot.
    comparisons : required
        Non-empty list of unique unordered two-group pairs.
    gene_column : default 0
        Column name or zero-based position of gene IDs (R is 1-based); if that position holds a
        numeric column, the index is used as gene IDs.
    sample_column : default 'sample_id'
        Metadata column with unique non-empty sample IDs.
    groupby : default 'groups_'
        Metadata column with non-missing group labels.
    log_transform : default True
        Bool; apply ``log2(x+1)`` (requires non-negative values; y title ``log2(TPM + 1)``);
        ``False`` for already-log data (y title ``Expression``).
    feature_aliases : default None
        Mapping requested symbol -> actual row ID, used when the requested symbol is absent.
    point_size : default 1.0
        Non-negative jitter point size stored for plotting.
    plot_n_columns : default 5
        Positive integer number of feature panels per row; ``None`` uses 5 (the R bulk default).
    p_value_label_offset : default 0.12
        Non-negative relative offset of p-value labels above the data.
    random_seed : default 42
        Non-negative 32-bit integer seed for the plot jitter.
    color_values : default None
        Mapping group -> colour covering all groups, or one colour per group in final group order;
        ``None`` uses the R default palette.
    row_names : default None
        Gene IDs for NumPy array input.
    sample_names : default None
        Sample IDs for NumPy array input.
    group_order : default None
        Groups to place first in this order; other comparison groups follow.
    facet_column : default None
        Optional categorical metadata column (non-missing labels) aligned by sample ID; tests run
        per feature x facet x comparison.
    facet_n_columns : default None
        Positive integer number of facet panels per row.

    Returns
    -------
    ``dict`` with ``'stats'``, ``'df'`` (long sample table), ``'sample_metadata'``, ``'palette'``,
    ``'log_transform'``, ``'point_size'``, ``'plot_n_columns'``, ``'random_seed'``, plus
    ``'facet_column'`` and ``'facet_n_columns'`` when faceted. For a user call it is a
    ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see ``sctidy.core.plot_data``) with its plot
    functions as methods.

    Examples
    --------
    >>> from sctidy.plotting.expression_violin import prepare_bulk_violin
    >>> prepared = prepare_bulk_violin(bulk_expression, sample_metadata, ['CD3E', 'MS4A1'], [('tumor', 'normal')], groupby='condition')
    """
    requested = nonempty_strings(features, 'features', unique=True)
    nonempty_strings([sample_column, groupby], 'metadata column names', unique=True)
    if not (isinstance(gene_column, str) or isinstance(gene_column, numbers.Integral)
            and not isinstance(gene_column, (bool, np.bool_)) and gene_column >= 0):
        raise ValueError('gene_column must be a column name or nonnegative index')
    pairs = _pairs(comparisons)
    union = list(dict.fromkeys(g for pair in pairs for g in pair))
    groups = _ordered(union, group_order)
    if not isinstance(sample_metadata, pd.DataFrame) or not {sample_column, groupby} <= set(sample_metadata):
        raise ValueError('sample_metadata lacks the requested ID/group columns')
    if not sample_metadata.columns.is_unique:
        raise ValueError('metadata columns must be unique')
    meta = _detach(sample_metadata)
    meta[sample_column] = meta[sample_column].astype('string')
    if meta[sample_column].isna().any() or meta[sample_column].str.strip().eq('').any() or meta[sample_column].duplicated().any():
        raise ValueError('metadata sample IDs must be unique and nonempty')
    if meta[groupby].isna().any() or meta[groupby].astype('string').str.strip().eq('').any():
        raise ValueError('group labels must be nonempty and nonmissing')
    if not isinstance(log_transform, (bool, np.bool_)):
        raise ValueError('log_transform must be boolean')
    _style(point_size, p_value_label_offset, plot_n_columns, random_seed)
    _facet_n(facet_n_columns)
    if facet_column is not None:
        _facet_labels(sample_metadata, facet_column)
    if feature_aliases is not None:
        if not isinstance(feature_aliases, Mapping):
            raise ValueError('feature_aliases must map requested symbols to actual symbols')
        nonempty_strings(feature_aliases.keys(), 'alias keys', unique=True)
        nonempty_strings(feature_aliases.values(), 'alias values')

    if isinstance(expression_data, pd.DataFrame):
        frame = expression_data.copy(deep=True)
        if frame.empty or not frame.columns.is_unique:
            raise ValueError('expression must be nonempty with unique columns')
        if isinstance(gene_column, numbers.Integral) and gene_column >= frame.shape[1]:
            raise ValueError('gene_column index out of range')
        gene_table = isinstance(gene_column, str) or (
            isinstance(gene_column, numbers.Integral) and not isinstance(gene_column, (bool, np.bool_))
            and 0 <= gene_column < frame.shape[1]
            and not pd.api.types.is_numeric_dtype(frame.dtypes.iloc[int(gene_column)])
        )
        if gene_table:
            if isinstance(gene_column, str):
                if gene_column not in frame.columns:
                    raise ValueError('gene_column not found')
                gene_col = gene_column
            else:
                gene_col = frame.columns[int(gene_column)]
            genes = nonempty_strings(frame.pop(gene_col), 'gene IDs', unique=True)
            if frame.shape[1] == 0 or not frame.columns.is_unique or any(not isinstance(x, str) or not x.strip() for x in frame.columns):
                raise ValueError('expression sample columns must be unique nonempty strings')
            if any(not pd.api.types.is_numeric_dtype(t) or pd.api.types.is_bool_dtype(t) or pd.api.types.is_complex_dtype(t) for t in frame.dtypes):
                raise ValueError('expression sample columns must be numeric and non-boolean')
            matrix_df = pd.DataFrame(frame.to_numpy(dtype=float), index=genes, columns=frame.columns)
        else:
            matrix_df = frame
            if not matrix_df.index.is_unique or not matrix_df.columns.is_unique:
                raise ValueError('matrix gene and sample names must be unique')
            matrix_df.index = nonempty_strings(matrix_df.index, 'gene IDs', unique=True)
            matrix_df.columns = nonempty_strings(matrix_df.columns, 'sample IDs', unique=True)
            if any(not pd.api.types.is_numeric_dtype(t) or pd.api.types.is_bool_dtype(t) or pd.api.types.is_complex_dtype(t) for t in matrix_df.dtypes):
                raise ValueError('matrix values must be numeric and non-boolean')
            matrix_df = matrix_df.astype(float)
    else:
        if not isinstance(expression_data, np.ndarray) or expression_data.ndim != 2 or expression_data.dtype.kind not in 'iuf':
            raise ValueError('expression_data must be a numeric gene-by-sample matrix or DataFrame')
        if row_names is None or sample_names is None:
            raise ValueError('numeric matrix input requires explicit row_names and sample_names')
        matrix_df = pd.DataFrame(expression_data.copy())
        genes = nonempty_strings(row_names, 'row_names', unique=True)
        samples = nonempty_strings(sample_names, 'sample_names', unique=True)
        if len(genes) != matrix_df.shape[0] or len(samples) != matrix_df.shape[1]:
            raise ValueError('row_names/sample_names lengths must match matrix dimensions')
        matrix_df.index, matrix_df.columns = genes, samples
        matrix_df = matrix_df.astype(float)

    if matrix_df.empty:
        raise ValueError('expression matrix must be nonempty')
    if np.isinf(matrix_df.to_numpy(dtype=float)).any():
        raise ValueError('infinite expression values are not supported')
    if not matrix_df.columns.isin(meta[sample_column]).all():
        raise ValueError('some expression samples have no metadata')
    meta = meta.set_index(sample_column, drop=False).loc[matrix_df.columns].reset_index(drop=True)
    keep = meta[groupby].astype(str).isin(groups).to_numpy()
    meta = meta.loc[keep].reset_index(drop=True)
    matrix_df = matrix_df.loc[:, keep]
    if facet_column is None and set(meta[groupby].astype(str)) != set(groups):
        raise ValueError('both comparison groups must be present')
    if facet_column is not None and not len(meta):
        raise ValueError('no samples belong to the comparison groups')
    values = matrix_df.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError('infinite expression values are not supported')
    if log_transform:
        if np.any(values < 0):
            raise ValueError('log_transform requires nonnegative expression')
        values = np.log2(values + 1)
    matrix_df.iloc[:, :] = values

    actual = [f if f in matrix_df.index else (feature_aliases or {}).get(f, f) for f in requested]
    present = [g in matrix_df.index for g in actual]
    matched = [actual[i] for i in range(len(requested)) if present[i]]
    if len(matched) != len(set(matched)):
        raise ValueError('requested features map to duplicate actual genes')
    records, long_rows = [], []
    group_values = meta[groupby].astype(str).to_numpy()
    facet_labels = [f if a == f else f'{f} ({a})' for f, a in zip(requested, actual)]
    for feature, gene, found, label in zip(requested, actual, present, facet_labels):
        y = matrix_df.loc[gene].to_numpy(dtype=float) if found else np.full(len(meta), np.nan)
        for j, pair in enumerate(pairs):
            a = y[(group_values == pair[0]) & np.isfinite(y)]
            b = y[(group_values == pair[1]) & np.isfinite(y)]
            reason = ('missing_gene' if not found else 'insufficient_samples' if min(len(a), len(b)) < 2
                      else 'constant_expression' if np.unique(np.concatenate([a, b])).size == 1 else 'tested')
            p = _bulk_p(a, b) if reason == 'tested' else np.nan
            valid = y[np.isfinite(y)]
            span = max(float(np.ptp(valid)), float(np.max(np.abs(valid))), 1.0) if len(valid) else 1.0
            top = float(valid.max()) if len(valid) else 0.0
            records.append({'feature': feature, 'gene_id': gene if found else None, 'facet': label,
                            'group1': pair[0], 'group2': pair[1],
                            'n_group1': len(a), 'n_group2': len(b), 'median_group1': float(np.median(a)) if len(a) else np.nan,
                            'median_group2': float(np.median(b)) if len(b) else np.nan, 'p_value': p,
                            'testability': reason, 'label_y': top + (float(p_value_label_offset) + j * max(float(p_value_label_offset), .12)) * span})
        long_rows.extend({'feature': feature, 'gene_id': gene if found else None, 'facet': label, 'sample_id': sample,
                          'group': group, 'value': value}
                         for sample, group, value in zip(meta[sample_column].astype(str), group_values, y))
    stats = pd.DataFrame.from_records(records)
    stats['fdr'] = p_adjust_bh(stats.p_value.to_numpy(dtype=float), len(requested) * len(pairs))
    states = {'missing_gene': 'Gene not found', 'constant_expression': 'Constant; test NA',
              'insufficient_samples': 'Insufficient samples; test NA'}
    stats['label'] = [f'P={_r_format_pval(p)}; BH={_r_format_pval(q)}' if state == 'tested' else states[state]
                      for p, q, state in zip(stats.p_value, stats.fdr, stats.testability)]
    long_df = pd.DataFrame.from_records(long_rows)
    long_df['feature'] = pd.Categorical(long_df.feature, categories=requested, ordered=True)
    long_df['group'] = pd.Categorical(long_df.group, categories=groups, ordered=True)
    long_df['facet'] = pd.Categorical(long_df.facet, categories=facet_labels, ordered=True)

    positions = {g: i + 1 for i, g in enumerate(groups)}
    stats['label_x'] = (stats.group1.map(positions) + stats.group2.map(positions)) / 2
    if facet_column is None:
        from sctidy.plotting._rplot_scales import r_color_ramp_palette
        default = dict(zip(union, r_color_ramp_palette(['#4C78A8', '#E45756', '#59A14F'], len(union))))
    else:
        from sctidy.plotting._rplot_scales import r_hcl_colors
        default = dict(zip(groups, r_hcl_colors(len(groups), 'Dark 3')))
    palette = _palette(color_values, groups, default)
    result = {'stats': stats, 'df': long_df, 'sample_metadata': _detach(meta),
              'palette': palette, 'log_transform': bool(log_transform),
              'point_size': point_size, 'plot_n_columns': plot_n_columns,
              'random_seed': random_seed}
    if facet_column is None:
        return result
    labels, categories = _facet_labels(meta, facet_column)
    by_sample = dict(zip(meta[sample_column].astype(str), labels))
    facet_values = long_df.sample_id.map(by_sample)
    facets = _facet_levels(categories, facet_values)
    long_df['facet_value'] = pd.Categorical(facet_values, categories=facets, ordered=True)
    facet_stats = _facet_tests(long_df, requested, facets, pairs, groups, cell=False)
    facet_stats['label_y'] = _facet_label_y(facet_stats, long_df, pairs, p_value_label_offset)
    facet_stats['gene_id'] = facet_stats.feature.map(dict(zip(stats.feature, stats.gene_id)))
    facet_stats['facet'] = facet_stats.feature.map(dict(zip(requested, facet_labels)))
    facet_stats = _facet_columns(facet_stats)
    result.update(stats=facet_stats, df=long_df, facet_column=facet_column,
                  facet_n_columns=facet_n_columns)
    return result


_BULK_PREPARED_KEYS = ('stats', 'df', 'sample_metadata', 'palette', 'log_transform', 'point_size',
                       'plot_n_columns', 'random_seed')


@single_threaded
def plot_bulk_violin(prepared):
    """Render :func:`prepare_bulk_violin` output (tests, styling and facets are
    decided there); returns the plot. No file I/O.

    Parameters
    ----------
    prepared : required
        Dict returned by ``prepare_bulk_violin``.

    Returns
    -------
    plotnine plot object.

    Examples
    --------
    >>> from sctidy.plotting.expression_violin import prepare_bulk_violin, plot_bulk_violin
    >>> prepared = prepare_bulk_violin(bulk_expression, sample_metadata, ['CD3E', 'MS4A1'], [('tumor', 'normal')], groupby='condition')
    >>> fig = plot_bulk_violin(prepared)
    """
    if not isinstance(prepared, dict) or any(k not in prepared for k in _BULK_PREPARED_KEYS):
        raise TypeError('prepared must be the dict returned by prepare_bulk_violin(...)')
    return _plot_bulk(prepared) if prepared.get('facet_column') is None else _plot_bulk_faceted(prepared)


def _violin_plot_class():
    from plotnine import ggplot

    class ViolinPlot(ggplot):
        def draw(self, *, show=False):
            # Rebuild retained artists after draw/save, including resized saves.
            # Keep the facet's independent scales and ordinary violin aspect.
            if hasattr(self, 'axs'):
                for key in ('figure', 'axs', '_gridspec'):
                    self.__dict__.pop(key, None)
            return super().draw(show=show)

    return ViolinPlot


def _plot_bulk_faceted(result):
    frame = result['df']
    return _plot_faceted(frame, result['stats'], features=list(frame.feature.cat.categories),
        facets=list(frame.facet_value.cat.categories), groups=list(frame.group.cat.categories),
        palette=result['palette'], facet_column=result['facet_column'],
        facet_n_columns=result['facet_n_columns'], plot_n_columns=result['plot_n_columns'],
        point_size=result['point_size'], random_seed=result['random_seed'],
        y_label=lambda feature: _y_title(result), default_columns=5)


def _y_title(result):
    # R: 'log2(TPM + 1)' or 'Expression'; a bulk object names its value_type ('y_label').
    return result.get('y_label') or ('log2(TPM + 1)' if result['log_transform'] else 'Expression')


_BULK_CAPTION = ('Each point is one sample; two-sided Wilcoxon rank-sum; '
                 'BH across requested genes and comparisons.')


def _plot_bulk(result):
    """R bulk_violin_impl plot plus the public wrapper's bracket layer."""
    from plotnine import (aes, geom_boxplot, geom_point, geom_text, geom_segment, scale_fill_manual,
                          scale_y_continuous, labs, theme_bw, theme, element_blank, element_rect,
                          element_text, position_jitter)
    from sctidy.plotting._plotnine_compat import free_facet_wrap
    groups = list(result['df'].group.cat.categories)
    positions = {g: i + 1 for i, g in enumerate(groups)}
    frame = result['df'].loc[np.isfinite(result['df'].value.to_numpy(dtype=float))].copy()
    frame['_x'] = frame.group.astype(object).map(positions).astype(float)
    facets = result['df'].facet.cat.categories
    stats = result['stats'].copy(deep=True)
    # Every facet-bearing layer must retain the same ordered categorical dtype.
    stats['facet'] = pd.Categorical(stats.facet, categories=facets, ordered=True)
    stats['xmin'] = stats.group1.map(positions).astype(float)
    stats['xmax'] = stats.group2.map(positions).astype(float)
    return (_violin_plot_class()(frame, aes('_x', 'value', group='group'))
            + _r_violin(mapping=aes(fill='group'), alpha=.35, size=.3)
            # outlier.shape = NA: outliers stay in the data but are not drawn.
            + geom_boxplot(aes(fill='group'), width=.16, outlier_alpha=0, outlier_size=0, alpha=.5, size=.3)
            + geom_point(position=position_jitter(width=.1, height=0,
                random_state=np.random.RandomState(int(result['random_seed']))),
                size=float(result['point_size']), alpha=.8)
            + geom_text(data=stats, mapping=aes(x='label_x', y='label_y', label='label'),
                inherit_aes=False, size=2.6 * _PT, va='bottom')
            + free_facet_wrap('~facet', ncol=5 if result['plot_n_columns'] is None else int(result['plot_n_columns']), scales='free_y', drop=False)
            + scale_y_continuous(expand=(.05, 0, .15, 0))
            + scale_fill_manual(values=result['palette'])
            + labs(x='', y=_y_title(result), caption=_BULK_CAPTION)
            + theme_bw(base_size=10)
            + theme(legend_position='none', axis_text_x=element_text(rotation=25, ha='right'),
                    strip_background=element_rect(fill='#F2F2F2', color='#333333'), axis_title_x=element_blank(),
                    plot_title=element_text(ha='left'))
            + geom_segment(data=stats, mapping=aes(x='xmin', xend='xmax', y='label_y', yend='label_y'),
                inherit_aes=False, size=.3)
            + _x_scale(groups))


@plot_data
@single_threaded
def prepare_sc_violin(data, *, source=None, features, groupby=None, group_order=None,
                          facet_column=None):
    """Return cell x feature rows with original obs metadata, without transformation.

    Source must be explicit. Missing values remain in the result; selected marks
    finite values with nonempty group labels, after stripping group whitespace.
    Numeric metadata features require source='obs'; genes require X/raw/layer.
    ``facet_column`` adds a categorical ``facet_value`` column (categorical obs
    categories intersected with observed labels, else first-appearance order).

    Parameters
    ----------
    data : required
        Single-cell AnnData or ``sctidy_object``; a bulk object raises (use
        ``plot_expression_violin`` for sample-level violins).
    source : default None
        ``'X'``, ``'raw'`` or ``'layer:<key>'`` for genes, or ``'obs'`` for numeric metadata
        features. ``None`` picks the one source registered as natural-log1p normalized in
        ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
        ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize); among
        several the object default (``set_default_source``) chooses, otherwise it raises, as it
        does when there is none; metadata features still need ``source='obs'``.
    features : required
        Feature IDs (or ``obs`` column names with ``source='obs'``); must differ from ``groupby``.
    groupby : default None
        ``obs`` column with group labels (whitespace stripped; empty labels excluded). Groups are
        sorted. ``None`` uses the active identity (``uns['sctidy']['defaults']['idents']``, set by
        ``set_idents``, ``find_clusters`` or ``run_samples_clustering``) and raises when none is
        recorded.
    group_order : default None
        Groups to place first in this order; others follow.
    facet_column : default None
        Optional categorical ``obs`` column (non-missing labels) added as ``facet_value``.

    Returns
    -------
    ``DataFrame`` with ``obs:*`` columns, ``cell_id``, ``feature``, ``group``, ``value``,
    ``selected`` (and ``facet_value``); settings in ``attrs``. For a user call it is a
    ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see ``sctidy.core.plot_data``) with its plot
    functions as methods.

    Examples
    --------
    >>> from sctidy.plotting.expression_violin import prepare_sc_violin
    >>> table = prepare_sc_violin(adata, source='layer:lognorm', features=['CD3E', 'MS4A1'], groupby='celltype')
    """
    _reject_bulk(data, 'prepare_sc_violin')
    groupby = resolve_groupby(data, groupby, caller='prepare_sc_violin')
    from sctidy.core.tidy_object import sctidy_object
    if isinstance(data, sctidy_object):
        data = data.adata
    _start(data)
    wanted = list(_requests(features,'features'))
    if groupby in wanted:
        raise ValueError('features and groupby must differ')
    from sctidy.core._sources import LOG1P, resolve_source
    source = resolve_source(data, source, LOG1P)
    if source == 'obs':
        cols = [_obs_column(data, f) for f in wanted]
        if any(not pd.api.types.is_numeric_dtype(c.dtype) or pd.api.types.is_bool_dtype(c.dtype)
               or pd.api.types.is_complex_dtype(c.dtype) for c in cols):
            raise ValueError('obs features must be real numeric non-boolean')
        matrix = np.column_stack([c.to_numpy(dtype=float, na_value=np.nan) for c in cols])
        if np.isinf(matrix).any():
            raise ValueError('infinite obs expression')
    else:
        matrix, _ = _expression(data,source,wanted)
    labels, _ = _labels(_obs_column(data,groupby))
    groups = labels.map(lambda x: x.strip() if isinstance(x,str) else x)
    levels = sorted(set(groups.dropna())-{''})
    if not levels:
        raise ValueError('no nonempty groups')
    levels = _ordered(levels, group_order)
    if facet_column is not None:
        facet_labels, facet_categories = _facet_labels(data.obs, facet_column)
        kept = pd.Categorical(groups, categories=levels).notna()
        facets = _facet_levels(facet_categories, facet_labels.to_numpy()[kept])
        facet_values = pd.Categorical(facet_labels.to_numpy(), categories=facets, ordered=True)
    # Prefix original obs columns to avoid collisions with long-table keys.
    metadata = _detach(data.obs).add_prefix('obs:').reset_index(drop=True)
    frames=[]
    for j,feature in enumerate(wanted):
        values = _column(matrix,j)
        frame=_detach(metadata)
        frame['cell_id']=data.obs_names.to_numpy(copy=True)
        frame['feature']=feature
        frame['group']=pd.Categorical(groups,categories=levels,ordered=True)
        frame['value']=values
        frame['selected']=np.isfinite(values) & frame.group.notna().to_numpy()
        if facet_column is not None:
            frame['facet_value']=facet_values.copy()
        frames.append(frame)
    out=pd.concat(frames,ignore_index=True)
    out['feature']=pd.Categorical(out.feature,categories=wanted,ordered=True)
    if not out.selected.any():
        raise ValueError('no finite observations to plot')
    out.attrs.update(source=source,groupby=groupby)
    if facet_column is not None:
        out.attrs['facet_column']=facet_column
    return out


def _feature_levels(table, feature):
    """R per-feature cluster levels: observed groups (finite value, nonempty
    label) in the table's level order (sorted, then ``group_order``)."""
    rows = table.loc[table.selected & table.feature.astype(object).eq(feature)]
    observed = set(rows.group.astype(object))
    return [g for g in table.group.cat.categories if g in observed]


@single_threaded
def compare_sc_violin_groups(table, *, comparisons):
    """Optional CELL-level rank-sum tests, BH within each feature (R
    seurat_violin_impl).

    Per feature, comparison groups must be observed ("Comparison groups were
    not found in the data."). p-values are ``wilcox.test(value ~ cluster)``
    with R 4.6 defaults: exact if both n < 50 (conditional on ties), otherwise
    normal approximation with tie and continuity corrections; constant data give
    1 on the exact branch and NaN on the asymptotic branch. BH is R ``p.adjust(method = "fdr")`` within each
    feature, so NaN p-values are excluded from n. ``label`` is
    ``"p_fdr = " + signif(fdr, 3)`` printed as R does (the R label text keeps
    ``p_fdr``; NaN -> "NaN").
    Columns: feature, group1, group2, p_value, fdr, label (R omits feature
    for a single feature). No patient-level inference.

    Faceted tables (``attrs['facet_column']``) test feature x facet_value x
    comparison with testability states; BH n = features x facets x comparisons.

    Parameters
    ----------
    table : required
        Result of ``prepare_sc_violin``; an AnnData/``sctidy_object`` raises (a bulk object points
        to ``plot_expression_violin``).
    comparisons : required
        Non-empty list of unique unordered two-group pairs; groups must be observed for each
        feature.

    Returns
    -------
    ``DataFrame`` with ``feature``, ``group1``, ``group2``, ``p_value``, ``fdr``, ``label``
    (faceted: also ``facet_value``, counts, medians and ``testability``). ``fdr`` is R's ``p_fdr``
    (BH, ``p.adjust(method = "fdr")``); the plot label text keeps R's ``"p_fdr = ..."``.

    Examples
    --------
    >>> from sctidy.plotting.expression_violin import prepare_sc_violin, compare_sc_violin_groups
    >>> table = prepare_sc_violin(adata, source='layer:lognorm', features=['CD3E', 'MS4A1'], groupby='celltype')
    >>> stats = compare_sc_violin_groups(table, comparisons=[('T cells', 'B cells')])
    """
    _table_input(table, 'compare_sc_violin_groups')
    pairs = _pairs(comparisons)
    if table.attrs.get('facet_column') is not None:
        return _cell_facet_tests(table, pairs)
    rows = []
    for feature in table.feature.cat.categories:
        levels = _feature_levels(table, feature)
        sub = table.loc[table.selected & table.feature.eq(feature)]
        if any(g not in levels for pair in pairs for g in pair):
            raise ValueError('Comparison groups were not found in the data.')
        block = []
        for g1, g2 in pairs:
            # Formula interface: the first factor level is the x sample.
            lo, hi = sorted((g1, g2), key=levels.index)
            x = sub.loc[sub.group.eq(lo), 'value'].to_numpy(dtype=float)
            y = sub.loc[sub.group.eq(hi), 'value'].to_numpy(dtype=float)
            block.append(dict(feature=feature, group1=g1, group2=g2, p_value=_cell_p(x, y)))
        fdr = p_adjust_bh([r['p_value'] for r in block])
        for r, q in zip(block, fdr):
            r.update(fdr=float(q), label='p_fdr = ' + _r_signif_label(q))
        rows.extend(block)
    out = pd.DataFrame(rows, columns=['feature', 'group1', 'group2', 'p_value', 'fdr', 'label'])
    out.attrs['inference_unit'] = 'cell; descriptive, not biological replication'
    return out


def _cell_facet_frame(table):
    if 'facet_value' not in table:
        raise ValueError('faceted table lacks facet_value')
    return table.loc[table.group.notna().to_numpy()]


def _cell_facet_tests(table, pairs):
    frame = _cell_facet_frame(table)
    out = _facet_tests(frame, list(table.feature.cat.categories), list(table.facet_value.cat.categories),
                       pairs, list(table.group.cat.categories), cell=True)
    out.attrs['inference_unit'] = 'cell; descriptive, not biological replication'
    return out


def _plot_seurat_faceted(table, stats, *, point_size, offset, plot_n_columns, random_seed,
                         color_values, facet_n_columns):
    frame = _cell_facet_frame(table)
    if not table.selected.any():
        raise ValueError('no selected observations')
    groups = list(table.group.cat.categories)
    facets = list(table.facet_value.cat.categories)
    features = list(table.feature.cat.categories)
    from sctidy.plotting._rplot_scales import r_hcl_colors
    palette = _palette(color_values, groups, dict(zip(groups, r_hcl_colors(len(groups), 'Dark 3'))))
    if stats is None or not len(stats):
        ann = pd.DataFrame(columns=_FACET_R_COLUMNS)
    else:
        required = {'feature', 'facet_value', 'group1', 'group2', 'fdr', 'label'}
        if not required <= set(stats):
            raise ValueError('faceted stats missing required annotation columns')
        ann = stats.copy(deep=True)
        if not set(ann.feature) <= set(features) or not set(ann.facet_value.astype(object)) <= set(facets):
            raise ValueError('stats reference absent features/facets')
        if not ann.fdr.dropna().between(0, 1).all():
            raise ValueError('stats fdr must be finite probabilities')
        pairs = list(dict.fromkeys(zip(ann.group1, ann.group2)))
        positions = {g: i + 1 for i, g in enumerate(groups)}
        ann['label_x'] = ((ann.group1.map(positions) + ann.group2.map(positions)) / 2).fillna((len(groups) + 1) / 2)
        ann['label_y'] = _facet_label_y(ann, frame, pairs, offset)
    return _plot_faceted(frame, ann, features=features, facets=facets, groups=groups,
        palette=palette, facet_column=table.attrs['facet_column'], facet_n_columns=facet_n_columns,
        plot_n_columns=plot_n_columns, point_size=point_size, random_seed=random_seed,
        y_label=lambda feature: f'Exp_{feature}', default_columns=3)


@single_threaded
def plot_sc_violin(table, *, stats=None, point_size=.02, plot_n_columns=None,
        p_value_label_offset=.03, random_seed=42, color_values=None, facet_n_columns=None,
        title=None, axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300):
    """R seurat_violin_impl plots from precomputed optional stats only.

    One ggplot per feature (title = feature when several), composed in rows of
    ``plot_n_columns`` (default ``min(n, 3)``; R ``patchwork::wrap_plots``).
    Each plot uses the feature's observed groups (finite values) on x, the R
    width-scaled violin (only groups with >= 2 values), grey30 jitter, a black
    narrow boxplot, white median points, comparison brackets at
    ``max + i * 0.08 * range`` and ``"p_fdr = ..."`` labels, y title
    ``Exp_<feature>`` and no x title. Default fill is ``scales::hue_pal()`` over
    the groups that keep a violin; ``color_values`` is resolved against the
    first feature's groups (R ``apply_colors``) and applied to every plot.

    Faceted tables draw one plot per feature with an inner
    ``facet_wrap(~facet_value, ncol=facet_n_columns, drop=False)`` and default
    ``hcl.colors(n, "Dark 3")`` fill over all groups.

    Parameters
    ----------
    table : required
        Result of ``prepare_sc_violin``; an AnnData/``sctidy_object`` raises (a bulk object points
        to ``plot_expression_violin``).
    stats : default None
        Optional result of ``compare_sc_violin_groups`` used for brackets and labels.
    point_size : default 0.02
        Non-negative jitter point size.
    plot_n_columns : default None
        Positive integer plots per row (default ``min(n_features, 3)``).
    p_value_label_offset : default 0.03
        Non-negative label offset as a fraction of the y range.
    random_seed : default 42
        Non-negative 32-bit integer seed for the jitter.
    color_values : default None
        Mapping group -> colour or a colour sequence, resolved against the first feature's groups;
        ``None`` uses the ggplot hue palette (faceted: ``hcl.colors(n, "Dark 3")``).
    facet_n_columns : default None
        Positive integer facet panels per row for faceted tables.
    title : default None
        Optional single-panel title. Feature titles remain on multi-panel plots.
    axis_labels : default True
        Set to False to hide axis titles, ticks and tick labels without changing limits.
    legend_position : default 'right'
        Position of visible legends (right, left, top, bottom or none). Hidden panel guides stay
        hidden.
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
    plotnine plot or composition of per-feature plots.

    Examples
    --------
    >>> from sctidy.plotting.expression_violin import prepare_sc_violin, plot_sc_violin
    >>> table = prepare_sc_violin(adata, source='layer:lognorm', features=['CD3E', 'MS4A1'], groupby='celltype')
    >>> fig = plot_sc_violin(table, plot_n_columns=2)
    >>> fig = plot_sc_violin(table, plot_n_columns=2, show=False, save='figure.png')
    """
    from sctidy.plotting._plotnine_compat import _plot_output_options
    finish = _plot_output_options(title, axis_labels, legend_position, figsize, show, save, dpi,
                                  add_title=True)
    _table_input(table, 'plot_sc_violin')
    point_size=_real(point_size,'point_size')
    offset=_real(p_value_label_offset,'p_value_label_offset')
    if point_size<0 or offset<0:
        raise ValueError('point_size and offset must be nonnegative')
    _style(point_size, offset, plot_n_columns, random_seed)
    _facet_n(facet_n_columns)
    if table.attrs.get('facet_column') is not None:
        return finish(_plot_seurat_faceted(table, stats, point_size=point_size, offset=offset,
            plot_n_columns=plot_n_columns, random_seed=random_seed,
            color_values=color_values, facet_n_columns=facet_n_columns))
    if not table.selected.any():
        raise ValueError('no selected observations')
    features = list(table.feature.cat.categories)
    ann_all = None
    if stats is not None and len(stats):
        required = {'feature', 'group1', 'group2', 'fdr', 'label'}
        if not required <= set(stats):
            raise ValueError('stats missing required annotation columns')
        ann_all = stats.copy(deep=True)
        if not set(ann_all.feature) <= set(features):
            raise ValueError('stats reference absent features/groups')
        if not ann_all.fdr.dropna().between(0, 1).all():
            raise ValueError('stats fdr must be finite probabilities')
    first = _feature_levels(table, features[0])
    palette = None if color_values is None else _palette(color_values, first)
    plots = []
    for feature in features:
        ann = None if ann_all is None else ann_all.loc[ann_all.feature.astype(object).eq(feature)]
        plots.append(_plot_seurat_feature(table, feature, ann, point_size=point_size, offset=offset,
                                          random_seed=random_seed, palette=palette,
                                          title=feature if len(features) > 1 else None))
    return finish(_compose(plots, plot_n_columns if plot_n_columns is not None else min(len(plots), 3)))


def _plot_seurat_feature(table, feature, ann, *, point_size, offset, random_seed, palette, title):
    """One R seurat_violin_impl ggplot (single feature)."""
    from plotnine import (aes, geom_boxplot, geom_point, geom_segment, geom_text, stat_summary,
                          position_jitter, scale_fill_manual, theme_bw, theme, element_blank,
                          element_text, labs)
    from sctidy.plotting._rplot_scales import r_hue_pal
    levels = _feature_levels(table, feature)
    frame = table.loc[table.selected & table.feature.astype(object).eq(feature)].copy()
    frame['group'] = pd.Categorical(frame.group.astype(object), categories=levels, ordered=True)
    positions = {g: i + 1 for i, g in enumerate(levels)}
    frame['_x'] = frame.group.astype(object).map(positions).astype(float)
    values = frame.value.to_numpy(dtype=float)
    y_max = float(values.max())
    y_range = float(values.max() - values.min())
    if not np.isfinite(y_range) or y_range == 0:
        y_range = max(abs(y_max), .1) * .1
    # Only the violin maps fill, so the trained fill levels are the groups that
    # keep a violin (>= 2 values); R manual limits intersect them with names.
    counts = frame.group.value_counts()
    limits = [g for g in levels if counts.get(g, 0) >= 2]
    if palette is None:
        fill = dict(zip(limits, r_hue_pal(len(limits))))
    else:
        fill = palette
        limits = [g for g in limits if g in fill]
    p = (_violin_plot_class()(frame, aes('_x', 'value', group='group'))
         + _r_violin(scale='width', mapping=aes(fill='group'))
         + geom_point(position=position_jitter(width=.2,
               random_state=np.random.RandomState(int(random_seed))),
               size=float(point_size), alpha=.6, color='#4D4D4D')
         + geom_boxplot(size=.2, width=.04, fill='black', outlier_color='black')
         + stat_summary(fun_y=np.median, geom='point', shape='o', size=2, fill='white', color='black'))
    if ann is not None and len(ann):
        ann = ann.copy(deep=True)
        ann['xmin'] = ann.group1.map(positions).astype(float)
        ann['xmax'] = ann.group2.map(positions).astype(float)
        if ann[['xmin', 'xmax']].isna().any().any():
            raise ValueError('stats reference absent features/groups')
        ann['y_position'] = y_max + np.arange(1, len(ann) + 1) * y_range * .08
        ann['tick_y'] = ann.y_position - y_range * .02
        ann['label_x'] = (ann.xmin + ann.xmax) / 2
        ann['label_y'] = ann.y_position + y_range * float(offset)
        p = (p + geom_segment(ann, aes(x='xmin', xend='xmax', y='y_position', yend='y_position'),
                              inherit_aes=False, size=.5)
             + geom_segment(ann, aes(x='xmin', xend='xmin', y='y_position', yend='tick_y'),
                            inherit_aes=False, size=.5)
             + geom_segment(ann, aes(x='xmax', xend='xmax', y='y_position', yend='tick_y'),
                            inherit_aes=False, size=.5)
             + geom_text(ann, aes(x='label_x', y='label_y', label='label'), inherit_aes=False, size=4 * _PT))
    return (p + _x_scale(levels) + scale_fill_manual(values=fill, limits=limits) + theme_bw()
            + theme(plot_title=element_text(size=14, weight='bold', ha='left'), text=element_text(size=12),
                    axis_title=element_text(weight='bold'), axis_title_x=element_blank(),
                    axis_text_x=element_text(size=11, rotation=0), legend_position='none')
            + labs(x='', y=f'Exp_{feature}', title=title))


@sctidy_io
@single_threaded
def plot_expression_violin(data, features, groupby=None, comparisons=None, *,
        sample_metadata=None, source=None, group_order=None, plot_n_columns=None,
        point_size=None, p_value_label_offset=None, random_seed=42, color_values=None,
        gene_column=None, sample_column=None, log_transform=None,
        feature_aliases=None, row_names=None, sample_names=None, facet_column=None,
        facet_n_columns=None):
    """Return plot/stats/df (and bulk sample_metadata), without mutating input.

    Three inputs: a single-cell AnnData/sctidy_object (cells), a bulk object
    (``uns['sctidy']['data_type'] == 'bulk'``: ``read_sc_object(platform='bulk')``,
    ``create_sc_object(data_type='bulk')`` or ``aggregate_pseudobulk``; one
    point per sample) and a bulk table (genes x samples DataFrame/NumPy array
    with ``sample_metadata``). Bulk comparisons are required; cell comparisons
    are opt-in cell-level descriptive tests.

    Parameters follow plot_expression_violin.R unless noted: ``features`` is a
    unique feature sequence; ``groupby`` names the group metadata column.
    ``groupby=None`` uses the active identity for cells
    (``uns['sctidy']['defaults']['idents']``); bulk objects and tables have no
    active identity and require it (R's default ``"groups_"`` is no longer
    assumed). ``comparisons`` contains unique unordered group pairs.
    Cells use obs and the ``source`` (``None``: the registered natural-log1p
    source; 'X', 'raw', 'layer:<key>', or 'obs' for numeric metadata
    features). A bulk object uses its obs (the obs_names are the sample IDs;
    ``groupby`` and ``facet_column`` are obs columns) and its matrix:
    ``source=None`` takes the source registered with its value_type (``'X'``,
    or ``'layer:counts'`` for counts); ``sample_metadata``, ``gene_column``,
    ``sample_column``, ``row_names`` and ``sample_names`` must stay ``None``.
    A bulk table needs ``sample_metadata`` with unique ``sample_column`` IDs
    (``None``: R's ``'sample_id'``).
    ``group_order`` moves listed observed groups first without dropping others;
    bulk retains only the union of comparison groups.

    ``plot_n_columns=None``, ``point_size=None`` and
    ``p_value_label_offset=None`` select cell defaults (at most 3 columns, .02,
    .03) or bulk defaults (5 columns, 1., .12; faceted bulk ``min(n, 5)``
    outer columns). ``gene_column=None`` means R's first column (zero-based
    ``0``), or a column name; named numeric DataFrame matrices use their
    index. NumPy matrices require ``row_names`` and ``sample_names``.
    ``log_transform=None`` means ``True`` (R default, log2(x+1), y title
    'log2(TPM + 1)') for bulk tables, so they are expected on a linear scale
    such as TPM; already-log tables must pass ``log_transform=False`` (y title
    'Expression'). For a bulk object ``None`` follows the registered value_type
    of the source: counts, TPM and FPKM get log2(x+1) (y title
    'log2(<scale> + 1)'), ``log_expression`` is used as stored, and ``protein``
    (stored linear or log) or an unregistered source raises and asks for an
    explicit value. As in R it is ignored for cells.
    ``feature_aliases`` explicitly maps requested to actual bulk feature IDs.
    ``random_seed=42`` controls local plot jitter, not global RNG state.
    ``color_values`` maps groups to colors (extra names allowed) or is a color
    sequence following final group order; None keeps R's backend defaults
    (cells: ``scales::hue_pal()`` over violin groups; bulk:
    ``colorRampPalette(c("#4C78A8", "#E45756", "#59A14F"))`` over the
    comparison groups in comparison order; faceted: ``hcl.colors(n, "Dark 3")``).

    Bulk tests give each sample one observation, never inferred cell replicates;
    BH covers all requested features x comparisons, retaining NA hypotheses.
    A bulk object gives the same statistics as the table of its matrix and obs.
    Cell BH is per feature across comparisons (R ``p.adjust(method = "fdr")``:
    NaN p-values from constant data are excluded from n). Labels follow R
    printing: bulk ``"P=<format.pval>; BH=<format.pval>"``, cells
    ``"p_fdr = <signif(., 3)>"``, faceted ``"BH=<signif(., 3)>"``. NA statistics remain NA and valid
    zeros remain values. Return type is the existing dict with plot, stats, df,
    and (bulk only) detached sample_metadata; there is no file output.

    ``facet_column`` (R faceted_violin) names one categorical metadata column
    (obs of an object, or bulk sample_metadata aligned by sample ID); labels must be
    nonmissing and nonblank. Categorical columns keep categories that are
    observed, otherwise first-appearance order; empty feature panels are kept.
    Stats then gain ``facet_value`` and use feature x facet x comparison tests
    with BH n = len(features) * len(facets) * len(comparisons), NA included;
    bulk comparison groups may be absent. Each feature is one plot with an
    inner facet wrap (``facet_n_columns`` panels per row, strip
    ``"<facet_column> = <level>"``), arranged ``plot_n_columns`` per row.
    ``facet_column=None`` keeps the non-faceted behavior unchanged.

    Parameters
    ----------
    data : required
        Single-cell AnnData/``sctidy_object`` (cells), a bulk AnnData/``sctidy_object`` (samples in
        ``obs``, sample IDs = ``obs_names``), or a bulk genes x samples ``DataFrame``/NumPy array.
    features : required
        Unique feature IDs.
    groupby : default None
        Group column (``obs`` for cells and bulk objects, ``sample_metadata`` for bulk tables).
        ``None`` uses the active identity for cells (``uns['sctidy']['defaults']['idents']``, set
        by ``set_idents``, ``find_clusters`` or ``run_samples_clustering``) and raises when none is
        recorded; bulk objects and bulk tables have no active identity and require it (R's default
        ``'groups_'`` is not assumed).
    comparisons : default None
        Unique unordered group pairs; required for bulk, optional for cells.
    sample_metadata : default None
        Bulk tables only: sample metadata ``DataFrame``; must be ``None`` for objects (a bulk
        object uses its ``obs``).
    source : default None
        Objects only. Cells: ``'X'``, ``'raw'``, ``'layer:<key>'`` or ``'obs'``; ``None`` picks the
        one registered natural-log1p source. Bulk object: ``'X'`` or ``'layer:<key>'``; ``None``
        takes the source registered with its ``value_type`` (``'layer:counts'`` for counts, else
        ``'X'``). Must be ``None`` for bulk tables.
    group_order : default None
        Groups to place first in this order.
    plot_n_columns : default None
        Plots per row; ``None`` gives at most 3 (cells), 5 (bulk) or ``min(n, 5)`` (faceted bulk).
    point_size : default None
        Jitter point size; ``None`` gives 0.02 (cells) or 1.0 (bulk).
    p_value_label_offset : default None
        Label offset; ``None`` gives 0.03 (cells) or 0.12 (bulk).
    random_seed : default 42
        Seed for the local plot jitter.
    color_values : default None
        Mapping group -> colour or a colour sequence in final group order; ``None`` keeps R
        defaults.
    gene_column : default None
        Bulk tables only: gene ID column name or zero-based position; ``None`` is R's first column
        (``0``). Must be ``None`` for objects.
    sample_column : default None
        Bulk tables only: metadata sample ID column; ``None`` is R's ``'sample_id'``. Must be
        ``None`` for objects.
    log_transform : default None
        Bulk only: apply ``log2(x+1)``; ignored for cells. ``None`` is ``True`` for bulk tables (R
        default); for a bulk object it follows the registered ``value_type`` of the source:
        ``counts``, ``tpm``, ``fpkm`` -> ``True``, ``log_expression`` -> ``False``, ``protein``
        (stored linear or log) or an unregistered source raises. ``True`` on ``log_expression``
        raises.
    feature_aliases : default None
        Bulk only: mapping requested -> actual feature IDs.
    row_names : default None
        Bulk NumPy input only: gene IDs.
    sample_names : default None
        Bulk NumPy input only: sample IDs.
    facet_column : default None
        Optional categorical metadata column for faceted plots and per-facet tests.
    facet_n_columns : default None
        Positive integer facet panels per row.

    Returns
    -------
    ``dict`` with ``'plot'``, ``'stats'``, ``'df'``, plus ``'sample_metadata'`` for bulk input (for
    a bulk object: its ``obs`` with the ``obs_names`` in a leading ``obs_id`` column).

    Examples
    --------
    >>> from sctidy.plotting.expression_violin import plot_expression_violin
    >>> violin = plot_expression_violin(adata, ['CD3E', 'MS4A1'], groupby='celltype', comparisons=[('T cells', 'B cells')], source='layer:lognorm')
    >>> bulk_violin = plot_expression_violin(bulk, ['FREM1'], groupby='condition', comparisons=[('RA', 'OA')])
    """
    kind = _object_kind(data)
    cell = kind == 'cells'
    size = (.02 if cell else 1.) if point_size is None else point_size
    offset = (.03 if cell else .12) if p_value_label_offset is None else p_value_label_offset
    _style(size, offset, plot_n_columns, random_seed)
    _facet_n(facet_n_columns)
    if facet_column is not None:
        _facet_name(facet_column)
    table_only = {'gene_column': gene_column, 'sample_column': sample_column,
                  'row_names': row_names, 'sample_names': sample_names}
    if cell:
        if sample_metadata is not None:
            raise ValueError('AnnData uses its own obs metadata')
        # R ignores log_transform for Seurat (never applied to cells); the other bulk-only options raise.
        if feature_aliases is not None or any(v is not None for v in table_only.values()):
            raise ValueError('bulk-only options cannot be applied to AnnData')
        if facet_column is None:
            table = prepare_sc_violin(data, source=source, features=features,
                        groupby=groupby, group_order=group_order)
            stats = (compare_sc_violin_groups(table, comparisons=comparisons)
                     if comparisons is not None else pd.DataFrame(columns=['feature', 'group1', 'group2', 'p_value', 'fdr', 'label']))
            plot = plot_sc_violin(table, show=False, stats=stats, point_size=size,
                        p_value_label_offset=offset, plot_n_columns=plot_n_columns,
                        random_seed=random_seed, color_values=color_values)
            return {'plot': plot, 'stats': stats, 'df': table}
        table = prepare_sc_violin(data, source=source, features=features,
                    groupby=groupby, group_order=group_order, facet_column=facet_column)
        if comparisons is not None:
            pairs = _pairs(comparisons)
            stats = compare_sc_violin_groups(table, comparisons=comparisons)
            stats['label_y'] = _facet_label_y(stats, _cell_facet_frame(table), pairs, offset)
            stats = _facet_columns(stats)
        else:
            stats = _facet_columns(pd.DataFrame(columns=_FACET_R_COLUMNS).drop(columns=['gene_id', 'facet']))
        plot = plot_sc_violin(table, show=False, stats=stats, point_size=size,
                    p_value_label_offset=offset, plot_n_columns=plot_n_columns,
                    random_seed=random_seed, color_values=color_values,
                    facet_n_columns=facet_n_columns)
        return {'plot': plot, 'stats': stats, 'df': table}
    y_label = None
    if kind == 'bulk':
        if sample_metadata is not None:
            raise ValueError('a bulk object uses its own obs as sample metadata')
        given = [name for name, value in table_only.items() if value is not None]
        if given:
            raise ValueError(f"{', '.join(given)} apply only to bulk tables; a bulk object takes its "
                             'genes from var_names and its sample IDs from obs_names')
        if groupby is None:
            raise ValueError("plot_expression_violin: a bulk object has no active identity; pass "
                             "groupby, the obs column that holds the sample groups")
        data, sample_metadata, sample_column, log_transform, y_label = _bulk_object_input(
            data, features, feature_aliases, source, log_transform, 'plot_expression_violin')
        gene_column = 0
    else:
        if source is not None:
            raise ValueError('source applies only to AnnData/sctidy_object input')
        if groupby is None:
            raise ValueError("plot_expression_violin: groupby is required for a bulk table: the "
                             "sample_metadata column that holds the sample groups (R's default "
                             "'groups_' is not assumed)")
        gene_column = 0 if gene_column is None else gene_column
        sample_column = 'sample_id' if sample_column is None else sample_column
        log_transform = True if log_transform is None else log_transform
    facet = {} if facet_column is None else {'facet_column': facet_column, 'facet_n_columns': facet_n_columns}
    # Faceted bulk: NULL plot_n_columns means min(n_features, 5) outer columns.
    columns = 5 if plot_n_columns is None and facet_column is None else plot_n_columns
    prepared = prepare_bulk_violin(data, sample_metadata, features, comparisons,
        groupby=groupby, group_order=group_order,
        plot_n_columns=columns,
        point_size=size, p_value_label_offset=offset, random_seed=random_seed,
        color_values=color_values, gene_column=gene_column, sample_column=sample_column,
        log_transform=log_transform, feature_aliases=feature_aliases,
        row_names=row_names, sample_names=sample_names, **facet)
    if y_label is not None:
        prepared['y_label'] = y_label
    return {'plot': plot_bulk_violin(prepared), 'stats': prepared['stats'], 'df': prepared['df'],
            'sample_metadata': prepared['sample_metadata']}
