"""Shared plotnine layers of the query x reference similarity heatmaps (display only)."""
import numpy as np
import pandas as pd

_POINTS = np.sqrt(np.pi)     # plotnine draws a line of ``size`` s at s * sqrt(pi) points


def tile_text_colors(values, cmap_name, vmin, vmax, dark_text):
    """White on dark tiles, ``dark_text`` on light ones (relative luminance below 0.5)."""
    import matplotlib
    from matplotlib.colors import Normalize
    rgba = matplotlib.colormaps[cmap_name](Normalize(vmin, vmax)(np.asarray(values, dtype=float)))
    luminance = rgba[:, :3] @ np.array([0.2126, 0.7152, 0.0722])
    return np.where(luminance < 0.5, 'white', dark_text)


def _axis_name(names):
    """The axis name shared by the panels; different names are joined in panel order."""
    return ' / '.join(dict.fromkeys(str(name) for name in names if name is not None))


def similarity_heatmap(panels, *, limit, annotate, highlight_best, figure_size, facet_ncol=None):
    """One ggplot of ``[(name, table), ...]`` on a shared symmetric ``RdBu_r`` scale.

    Tiles are keyed by panel and position, so equal names in different panels stay separate.
    ``facet_ncol=None`` draws a single panel without a strip.
    """
    from mizani.bounds import squish
    from plotnine import (aes, element_blank, element_text, geom_text, geom_tile, ggplot, labs,
                          scale_color_identity, scale_fill_cmap, scale_x_discrete,
                          scale_y_discrete, theme)

    from sctidy.plotting._plotnine_compat import free_facet_wrap, theme_sctidy

    frames, x_labels, y_labels = [], {}, {}
    for k, (_, table) in enumerate(panels):
        values = table.to_numpy(dtype=float)
        n_rows, n_cols = values.shape
        x_keys = [f'{k}:{j}' for j in range(n_cols)]
        y_keys = [f'{k}:{i}' for i in range(n_rows)]
        x_labels.update(zip(x_keys, map(str, table.columns)))
        y_labels.update(zip(y_keys, map(str, table.index)))
        best = np.zeros(values.shape, dtype=bool)
        for i, row in enumerate(values):
            if np.isfinite(row).any():
                best[i, int(np.nanargmax(row))] = True
        frames.append(pd.DataFrame(dict(
            panel=str(k), x=np.tile(x_keys, n_rows), y=np.repeat(y_keys, n_cols),
            row=np.repeat([str(r) for r in table.index], n_cols),
            column=np.tile([str(c) for c in table.columns], n_rows),
            value=values.ravel(), best=best.ravel())))
    data = pd.concat(frames, ignore_index=True)
    data['panel'] = pd.Categorical(data['panel'], [str(k) for k in range(len(panels))])
    data['x'] = pd.Categorical(data['x'], list(x_labels))
    data['y'] = pd.Categorical(data['y'], list(y_labels)[::-1])      # first row at the top

    plot = (ggplot(data, aes('x', 'y'))
            + geom_tile(aes(fill='value'), width=1, height=1, color='white',
                        size=0.3 / _POINTS)
            + scale_fill_cmap(cmap_name='RdBu_r', limits=(-limit, limit), oob=squish,
                              na_value='lightgrey', name='Similarity')
            + scale_x_discrete(labels=x_labels, expand=(0, 0))
            + scale_y_discrete(labels=y_labels, expand=(0, 0))
            + labs(x=_axis_name(table.columns.name for _, table in panels),
                   y=_axis_name(table.index.name for _, table in panels))
            + theme_sctidy(frame=False)
            + theme(figure_size=figure_size, axis_line=element_blank(),
                    axis_text_x=element_text(size=8, rotation=90, ha='center', va='top'),
                    axis_text_y=element_text(size=9),
                    strip_background=element_blank(), strip_text=element_text(size=10)))
    if annotate:
        text = data[np.isfinite(data['value'])].copy()
        if len(text):
            text['label'] = [f'{value:.2f}' for value in text['value']]
            text['ink'] = tile_text_colors(text['value'], 'RdBu_r', -limit, limit, '#262626')
            plot = (plot + geom_text(aes(label='label', color='ink'), data=text, size=7)
                    + scale_color_identity())
    if highlight_best and data['best'].any():
        # Explicit tile size: plotnine would derive it from the spacing of the boxed cells.
        plot = plot + geom_tile(data=data[data['best']], width=1, height=1, fill='none',
                                color='black', size=1.8 / _POINTS)
    if facet_ncol is not None:
        names = {str(k): str(name) for k, (name, _) in enumerate(panels)}
        plot = plot + free_facet_wrap('panel', ncol=facet_ncol, scales='free',
                                      labeller=names)
    return plot
