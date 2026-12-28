"""Local free-facet scale preservation for plotnine 0.15.1 draw -> save.
No upstream global monkeypatch. plotnine imports remain lazy.
"""
from copy import deepcopy
from functools import cache

from sctidy.core.object_display import _note_pending_plot


def stacked_plots(plots):
    """Native vertical composition with reliable repeated draw/save."""
    from plotnine.composition import Stack

    class StableStack(Stack):
        def save(self,filename,format=None,dpi=None,**kwargs):
            figure=self.draw()
            figure.savefig(filename,format=format,dpi=dpi)

    return StableStack(plots)


def _panel_grid(plots, ncol):
    """Rows of at most ``ncol`` panels; empty cells of the last row stay blank.

    Every plot must carry the same ``figure_size``: the last cell sizes the whole figure.
    """
    from plotnine import theme
    from plotnine.composition import Beside, Stack, plot_spacer

    ncol = min(ncol, len(plots))
    blanks = -len(plots) % ncol
    size = plots[0].theme.getp('figure_size')
    cells = [*plots, *(plot_spacer() + theme(figure_size=size) for _ in range(blanks))]
    return Stack([Beside(cells[i:i + ncol]) for i in range(0, len(cells), ncol)])


def _combined_plots(plots):
    """Fresh vertical composition of ``plots`` in which each keeps its own height."""
    from plotnine import ggplot, theme
    from plotnine.composition import Stack
    from sctidy.core._figures import _undrawn

    items = [_undrawn(deepcopy(plot)) for plot in plots]
    if len(items) == 1:
        return items[0]
    sizes = [(item if isinstance(item, ggplot) else item.last_plot).theme.getp('figure_size')
             for item in items]
    return Stack(items) & theme(figure_size=(max(w for w, _ in sizes), sum(h for _, h in sizes)))


@cache
def _titled_stack_class(subject='UMAP'):
    """Load plotnine lazily and reuse one class for scTidy's save wrapper.

    ``subject`` names the plot in the messages about a title that does not fit.
    """
    from contextlib import nullcontext
    from warnings import warn
    from matplotlib import rcParams
    from matplotlib.artist import Artist
    from plotnine._mpl.gridspec import p9GridSpec
    from plotnine._mpl.layout_manager import PlotnineCompositionLayoutEngine
    from plotnine._mpl.layout_manager._layout_tree import LayoutTree
    from plotnine._mpl.layout_manager._spaces import LayoutSpaces
    from plotnine.composition import Stack
    from plotnine.exceptions import PlotnineError, PlotnineWarning

    message = (f'The {subject} title leaves insufficient space for the feature panels; '
               'increase figsize or shorten the title.')

    def check_panel_bounds(panels, renderer, grid_bounds, heading_bounds):
        """Validate final axes and feature-title geometry in display space."""
        tol = 1e-6  # display-coordinate roundoff only
        left, bottom, right, top = grid_bounds
        for panel in panels:
            ceiling = min(top, heading_bounds.y0)
            title = panel.theme.targets.plot_title
            if title is not None and title.get_visible():
                title_bounds = title.get_window_extent(renderer)
                # Feature titles must be below the whole-figure heading and
                # above their own axes; both are actual renderer bounds.
                if title_bounds.y1 >= heading_bounds.y0:
                    raise PlotnineError(message)
                ceiling = min(ceiling, title_bounds.y0)
            if not panel.axs:
                raise PlotnineError(message)
            for ax in panel.axs:
                box = ax.get_window_extent(renderer)
                if not (box.width > 0 and box.height > 0
                        and left - tol <= box.x0 and box.x1 <= right + tol
                        and bottom - tol <= box.y0 and box.y1 <= ceiling + tol):
                    raise PlotnineError(message)

    class PanelCheck(Artist):
        # Run after the outer layout engine but before facet strips try to
        # invert a potentially degenerate axes transform. Draw no pixels.
        zorder = float('-inf')

        def __init__(self, grid):
            super().__init__()
            self.set_in_layout(False)
            self.grid = grid

        def draw(self, renderer):
            self.grid.check_panels(renderer)

    class NestedHeadingGrid(p9GridSpec):
        """Reserve the heading inside the slot assigned by the outer composition."""
        def __init__(self, stack, figure, nest_into):
            # Only the outer composition owns plotspecs. Keep the actual UMAP
            # plots so even a facet outside its assigned slot gets checked.
            self.panels = [panel for row in stack for panel in row]
            # Match Figure.suptitle without taking over the outer figure title.
            self.heading = figure.text(
                0, 0, stack.title, ha='center', va='top',
                size=rcParams['figure.titlesize'],
                weight=rcParams['figure.titleweight'])
            self._heading_clip_warned = False
            super().__init__(stack.nrow, stack.ncol, figure, nest_into=nest_into)
            figure.add_artist(PanelCheck(self))

        def get_subplot_params(self, figure=None):
            # The outer layout can move/resize this slot during alignment.
            # Nested p9GridSpecs return fresh parameters in figure coordinates.
            params = super().get_subplot_params(figure)
            fig = self.figure
            y = params.top - .02 * (params.top - params.bottom)
            self.heading.set_position(((params.left + params.right) / 2, y))
            bounds = self.heading.get_window_extent(fig._get_renderer())
            top = bounds.transformed(fig.transFigure.inverted()).y0
            if bounds.height <= 0 or top <= params.bottom:
                raise PlotnineError(message)
            params.update(top=top)
            return params

        def check_panels(self, renderer):
            # Compare final display coordinates, including the origin shift
            # applied by savefig when exporting a custom or tight bounding box.
            fig = self.figure
            params = super().get_subplot_params(fig)
            (left, bottom), (right, top) = fig.transFigure.transform([
                (params.left, params.bottom), (params.right, params.top)])
            heading = self.heading.get_window_extent(renderer)
            if not self._heading_clip_warned and (heading.x0 < left or heading.x1 > right):
                warn(f'The {subject} title may be clipped; increase the width in figsize '
                     'or split the title across lines.', PlotnineWarning)
                self._heading_clip_warned = True

            # An aborted plotnine layout can leave positive-sized axes but
            # feature titles at the figure origin instead of above their axes.
            check_panel_bounds(self.panels, renderer, (left, bottom, right, top), heading)

    class HeadingLayout(PlotnineCompositionLayoutEngine):
        def __init__(self, stack, heading):
            super().__init__(stack)
            self.heading = heading

        def execute(self, fig):
            # Recompute the space in figure coordinates before plotnine lays out
            # the panels, including on resize and export with a different DPI.
            renderer = fig._get_renderer()
            heading = self.heading.get_window_extent(renderer)
            bounds = heading.transformed(fig.transFigure.inverted())
            top = bounds.y0
            # Matplotlib suppresses ValueError from layout engines on resize.
            if bounds.height <= 0 or top <= 0:
                raise PlotnineError(message)
            self.composition.gridspec.update(top=top)

            # Follow plotnine 0.15's composition layout, but check the actual
            # facet sizes after row/column alignment and before applying them.
            # A positive grid height can still be consumed by facet spacing.
            with getattr(renderer, '_draw_disabled', nullcontext)():
                spaces = {ps.plot: LayoutSpaces(ps.plot) for ps in self.composition.plotspecs}
            try:
                # On resize the previous axes can already be too large for
                # the new grid, even before the new facet sizes are known.
                LayoutTree.create(self.composition, spaces).harmonise()
            except ValueError as exc:
                raise PlotnineError(message) from exc
            for space in spaces.values():
                params = space.get_gridspec_params()
                if not (params.valid and space.w > 0 and space.h > 0):
                    raise PlotnineError(message)
            for plot, space in spaces.items():
                plot.facet._panels_gridspec.layout(space.gsparams)
                space.items._adjust_positions(space)

            # Only after _adjust_positions are feature title extents meaningful.
            params = self.composition.gridspec.get_subplot_params(fig)
            (left, bottom), (right, grid_top) = fig.transFigure.transform([
                (params.left, params.bottom), (params.right, params.top)])
            check_panel_bounds(spaces.keys(), renderer, (left, bottom, right, grid_top), heading)
            if bounds.x0 < 0 or bounds.x1 > 1:
                warn(f'The {subject} title may be clipped; increase the width in figsize '
                     'or split the title across lines.', PlotnineWarning)

    class TitledStack(Stack):
        def __init__(self, rows, title):
            super().__init__(rows)
            self.title = title

        def __truediv__(self, rhs):
            # Stack.__truediv__ normally flattens the left operand into rows.
            return Stack([self, rhs])

        def _create_gridspec(self, figure, nest_into):
            # Outer plotnine compositions lay out our rows without calling draw.
            if nest_into is not None and self.title and self.title.strip():
                self.gridspec = NestedHeadingGrid(self, figure, nest_into)
            else:
                super()._create_gridspec(figure, nest_into)

        def draw(self, *, show=False):
            if not self.title or not self.title.strip():
                return super().draw(show=show)
            # plotnine 0.15 reuses artists on redraw. Build a fresh grid for
            # each draw/save and reserve space before the layout engine runs.
            stack = Stack(deepcopy(self.items))
            figure = stack.draw(show=False)
            figure.set_layout_engine(HeadingLayout(stack, figure.suptitle(self.title)))
            if show:
                import matplotlib.pyplot as plt
                from plotnine._utils.context import reopen
                reopen(figure)
                plt.show()
            return figure

    return TitledStack


def _preserved_facet(base, *args, **kwargs):
    return _preserved_class(base)(*args, **kwargs)


def _restore_facet(base, state):
    cls = _preserved_class(base)
    facet = cls.__new__(cls)
    facet.__dict__.update(state)
    return facet


def _panel_scales(scales):
    from plotnine.scales.scales import Scales

    class PanelScales(Scales):
        def __deepcopy__(self, memo):
            result=type(self)()
            memo[id(self)]=result
            list.extend(result,[deepcopy(x,memo) for x in self])
            return result

        def __reduce__(self):               # the class is local, so pickle rebuilds it
            return _panel_scales, (list(self),)

    result=PanelScales()
    list.extend(result,scales)
    return result


def _preserved_class(base):
    class PreservedFacet(base):
        def init_scales(self,layout,x_scale=None,y_scale=None):
            result=super().init_scales(layout,x_scale,y_scale)
            for axis in ('x','y'):
                if hasattr(result,axis):
                    setattr(result,axis,_panel_scales(getattr(result,axis)))
            return result

        def __reduce__(self):               # the class is local, so pickle rebuilds it
            return _restore_facet, (base, self.__dict__.copy())

    return PreservedFacet


def free_facet_wrap(*args, **kwargs):
    from plotnine.facets.facet_wrap import facet_wrap
    return _preserved_facet(facet_wrap,*args,**kwargs)


def free_facet_grid(*args, **kwargs):
    from plotnine.facets.facet_grid import facet_grid
    return _preserved_facet(facet_grid,*args,**kwargs)


# Shared look of the scTidy figures: white panel, thin black frame, no grid, black tick labels,
# plain strips; the scales, legends and drawn data stay those of the matching R function.
INK = '#1a1a1a'
STRIP_FILL = '#f2f2f2'


def theme_sctidy(base_size=11, *, frame=True, grid=False):
    """plotnine theme for scTidy plots (appearance only; never changes data, scales or legends).

    ``frame``: thin black panel border (False: left and bottom axis lines only).
    ``grid``: light major grid lines on both axes.
    """
    from plotnine import (element_blank, element_line, element_rect, element_text, theme,
                          theme_bw)
    small = base_size * 0.9
    look = theme_bw(base_size=base_size) + theme(
        text=element_text(color=INK),
        axis_text=element_text(size=small, color=INK),
        axis_title=element_text(size=base_size, color=INK),
        axis_ticks=element_line(color=INK, size=0.4),
        axis_ticks_length=3,
        panel_grid=element_blank(),
        panel_border=element_rect(color=INK, fill='none', size=0.6) if frame else element_blank(),
        strip_background=element_rect(fill=STRIP_FILL, color=INK, size=0.6),
        strip_text=element_text(size=small, color=INK, weight='bold'),
        legend_title=element_text(size=small, color=INK),
        legend_text=element_text(size=small, color=INK),
        legend_key=element_blank(),
        legend_background=element_blank(),
        plot_title=element_text(size=base_size * 1.15, color=INK, ha='left', weight='bold'),
        plot_background=element_rect(fill='white', color='white'))
    if not frame:
        look = look + theme(axis_line=element_line(color=INK, size=0.5))
    if grid:
        look = look + theme(panel_grid_major=element_line(color='#e6e6e6', size=0.4))
    return look


def _plot_output_options(title, axis_labels, legend_position, figsize, show, save, dpi, *,
                         add_title, allow_default_legend=False, create_parents=False, panels=()):
    """Validate before building panels and return a single whole-figure renderer.

    ``create_parents``: create the missing parent directories of ``save`` and report a failed
    write as ``ValueError`` (the export policy of the former Matplotlib heatmaps).
    ``panels``: names of the plots of a function that returns a dict. ``finish`` then takes and
    returns that dict, ``title`` may map names to text, ``save`` is a directory for
    ``<name>.png``, and all plots share one display (one combined figure).
    """
    if panels:
        return _plot_group_options(title, axis_labels, legend_position, figsize, show, save, dpi,
                                   add_title=add_title, panels=panels)
    from math import isfinite
    from numbers import Real
    from pathlib import Path
    import numpy as np

    def positive(value):
        return (isinstance(value, Real) and not isinstance(value, bool)
                and isfinite(value) and value > 0)

    if title is not None and not isinstance(title, str):
        raise ValueError('title must be a string or None')
    for name, value in (('axis_labels', axis_labels), ('show', show)):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be boolean')
    if not (allow_default_legend and legend_position is None):
        if not isinstance(legend_position, str) or legend_position not in (
                'right', 'left', 'top', 'bottom', 'none'):
            if allow_default_legend:
                raise ValueError("invalid legend_position: choose right, left, top, bottom, "
                                 "'none' (hide the legend) or None (keep the panel default)")
            raise ValueError('invalid legend_position: choose right, left, top, bottom or none')
    if figsize is not None and not (isinstance(figsize, tuple) and len(figsize) == 2
                                    and all(map(positive, figsize))):
        raise ValueError('figsize must be a pair of positive finite numbers in inches')
    if not positive(dpi):
        raise ValueError('dpi must be a positive finite number')
    if save is not None:
        from matplotlib.backend_bases import FigureCanvasBase
        try:
            path = Path(save)
            if ((not create_parents and not path.parent.is_dir()) or (path.exists() and not path.is_file())
                    or path.suffix[1:].lower() not in FigureCanvasBase.get_supported_filetypes()):
                raise ValueError('save requires a supported image filename in an existing directory')
        except (TypeError, OSError) as exc:
            raise ValueError('invalid save path') from exc

    def finish(plot):
        from plotnine import ggplot, labs

        children = _style_plot(plot, axis_labels, legend_position, figsize)
        if add_title and title is not None:
            if isinstance(plot, ggplot):
                plot += labs(title=title)
            elif children and type(plot).__name__ != 'FacetStack':
                first = children[0]
                first += labs(title=title + '\n' + (first.labels.title or ''))
        if save is not None:
            _export_plot(plot, path, dpi, create_parents)
        if show:
            # In IPython the show waits for the cell value so that an appended
            # ``+ theme(figure_size=...)`` is applied and only one plot is shown.
            _note_pending_plot(plot, _show_plot)
        return plot

    return finish


def _style_plot(plot, axis_labels, legend_position, figsize):
    """Apply the shared appearance options in place; return the ggplots of ``plot``."""
    from plotnine import element_blank, ggplot, theme

    def panels(item):
        if isinstance(item, ggplot):
            yield item
        else:
            for child in item:
                if child is not None:
                    yield from panels(child)

    children = list(panels(plot))
    for panel in children:
        settings = {}
        current = panel.theme.getp('legend_position')
        if current != 'none' and legend_position is not None:
            settings['legend_position'] = legend_position
        if figsize is not None:
            settings['figure_size'] = figsize
        if not axis_labels:
            settings.update(axis_title=element_blank(), axis_text=element_blank(),
                            axis_ticks=element_blank())
        if settings:
            panel += theme(**settings)
    return children


def _show_plot(target):
    import matplotlib.pyplot as plt
    from plotnine._utils.context import reopen
    before = set(plt.get_fignums())
    try:
        # Drawing trains scales and installs axes. Keep the returned spec pristine.
        figure = deepcopy(target).draw(show=False)
        reopen(figure)
        plt.show()
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)


def _export_plot(plot, path, dpi, create_parents):
    import matplotlib.pyplot as plt
    before = set(plt.get_fignums())
    try:
        # Saving happens before any appended theme can be known.
        figure = deepcopy(plot).draw(show=False)
        try:
            if create_parents:
                path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(path, dpi=dpi)
        except OSError as exc:
            if not create_parents:
                raise
            raise ValueError(f'cannot save figure to {path}') from exc
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)


def _plot_group_options(title, axis_labels, legend_position, figsize, show, save, dpi, *,
                        add_title, panels):
    """``_plot_output_options`` for a dict of plots shown together as one figure."""
    from collections.abc import Mapping
    from sctidy.plotting._plot_common import _destination, _plot_output

    # Entering the context validates every option with the messages of the dict functions.
    with _plot_output(title, axis_labels, legend_position, figsize, show, save, dpi, panels=panels):
        path = _destination(save, panels)

    def titled(plot, heading):
        from plotnine import ggplot, labs
        if isinstance(plot, ggplot):
            return plot + labs(title=heading)
        return _titled_stack_class('figure')(plot.items, heading)

    def finish(plots):
        plots = dict(plots)
        for name, plot in plots.items():
            _style_plot(plot, axis_labels, legend_position, figsize)
            heading = title.get(name) if isinstance(title, Mapping) else title
            if add_title and heading is not None:
                plots[name] = titled(plot, heading)
        if path is not None:
            for name, plot in plots.items():
                _export_plot(plot, path / f'{name}.png', dpi, True)
        if show:
            _note_pending_plot(plots, lambda shown: _show_plot(_combined_plots(shown.values())))
        return plots

    return finish
