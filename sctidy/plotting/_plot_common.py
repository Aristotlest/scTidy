"""Display and export options for Matplotlib plots."""
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from math import isfinite
from numbers import Real
from os import fspath
from pathlib import Path

import numpy as np

from sctidy.core.object_display import _active_displayhook, _note_shown, _plot_children


def _finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and isfinite(x)


def _pair(value):
    return isinstance(value, tuple) and len(value) == 2 and all(map(_finite, value))


def _destination(save, panels):
    from matplotlib.backend_bases import FigureCanvasBase
    if save is None:
        return None
    try:
        name = fspath(save)
        if not isinstance(name, str) or not name.strip() or '\x00' in name:
            raise ValueError('save requires a nonempty path')
        path = Path(name)
        if panels:
            if not path.is_dir() and (path.exists() or path.suffix):
                raise ValueError('save requires a directory for CellRank figures')
        elif (path.suffix[1:].lower() not in FigureCanvasBase.get_supported_filetypes()
              or path.is_dir() or name.endswith('/')):
            raise ValueError('save requires a supported image file extension')
        return path
    except (TypeError, OSError) as exc:
        raise ValueError('invalid save path') from exc


def _show_figures(result):
    """Show once and remember each figure, including those reached via ax.figure."""
    from matplotlib import pyplot as plt
    plt.show()
    if _active_displayhook() is None:
        return

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    seen = {}

    def note(item):
        if id(item) in seen:
            return
        seen[id(item)] = item
        try:
            if isinstance(item, Figure):
                _note_shown(item, figure=True)
            elif isinstance(item, Axes):
                note(item.figure)
            else:
                for child in _plot_children(item):
                    note(child)
        except Exception:  # An unreadable branch must not hide its siblings.
            pass

    note(result)


@contextmanager
def _plot_output(title, axis_labels, legend_position, figsize, show, save, dpi, panels=()):
    from matplotlib import pyplot as plt
    if not isinstance(show, bool) or not isinstance(axis_labels, bool):
        raise ValueError('show and axis_labels must be bool')
    if not isinstance(legend_position, str) or legend_position not in (
            'left', 'right', 'top', 'bottom', 'none'):
        raise ValueError('invalid legend_position')
    if figsize is not None and (not _pair(figsize) or min(figsize) <= 0):
        raise ValueError('figsize must be a positive finite pair')
    if not _finite(dpi) or dpi <= 0:
        raise ValueError('dpi must be positive and finite')
    if title is not None and not isinstance(title, str):
        if (not panels or not isinstance(title, Mapping) or set(title).difference(panels)
                or not all(isinstance(v, str) for v in title.values())):
            raise ValueError('invalid title or panel name')
    path = _destination(save, panels)
    before = set(plt.get_fignums())

    def finish(result):
        for key, item in (result.items() if panels else [(None, result)]):
            fig = item.figure if hasattr(item, 'tick_params') else item
            if figsize is not None:
                fig.set_size_inches(*figsize)
            heading = title.get(key) if isinstance(title, Mapping) else title
            if heading is not None:
                (fig.suptitle if item is fig else item.set_title)(heading)
            if not axis_labels:
                for ax in (fig.axes if item is fig else [item]):
                    if ax.get_label() in ('<colorbar>', 'legends'):
                        continue
                    ax.set(xlabel='', ylabel='')
                    ax.tick_params(which='both', left=False, right=False, top=False,
                                   bottom=False, labelleft=False, labelright=False,
                                   labeltop=False, labelbottom=False)
            if path is not None:
                target = path / f'{key}.png' if panels else path
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    fig.savefig(target, dpi=dpi, bbox_inches='tight')
                except OSError as exc:
                    raise ValueError(f'cannot save figure to {target}') from exc
        if show:
            _show_figures(result)
        return result

    try:
        with plt.rc_context():
            yield finish
    except Exception:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)
        raise


def _colors(value):
    from matplotlib.colors import to_rgba
    if isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, np.ndarray)):
        raise ValueError('expected a sequence of colors')
    try:
        return [to_rgba(c) for c in value]
    except (ValueError, TypeError) as exc:
        raise ValueError('invalid color sequence') from exc


def _discrete_colors(colors, value):
    if isinstance(value, Mapping):
        if set(value).difference(colors):
            raise ValueError('color_values keys must be observed labels')
        colors.update(zip(value, _colors(list(value.values()))))
    else:
        sequence = _colors(value)
        if len(sequence) != len(colors):
            raise ValueError('color_values must match observed categories')
        colors.update(zip(colors, sequence))


def _expression_style(cmap, colors, limits):
    from matplotlib.colors import Colormap, LinearSegmentedColormap, Normalize
    if colors is not None:
        if isinstance(colors, (str, Colormap)):
            cmap = colors
        else:
            sequence = _colors(colors)
            if len(sequence) < 2:
                raise ValueError('expression_colors needs at least two colors')
            cmap = LinearSegmentedColormap.from_list('expression', sequence)
    if limits is None:
        return cmap, None
    if not _pair(limits) or limits[0] >= limits[1]:
        raise ValueError('expression_range must be a finite increasing pair')
    return cmap, Normalize(*limits, clip=True)
