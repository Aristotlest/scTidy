"""Local free-facet scale preservation for plotnine 0.15.1 draw -> save.
No upstream global monkeypatch. plotnine imports remain lazy.
"""
from copy import deepcopy
from dis import get_instructions
from functools import cache, wraps
from inspect import signature
from sys import _getframe
from types import MemberDescriptorType

from sctidy.core.object_display import _active_displayhook, _inherit_shown, _note_shown


@cache
def _return_offsets(code):
    return frozenset(ins.offset for ins in get_instructions(code) if ins.opname == 'RETURN_VALUE')


def _native_layout_completion():
    """Defer the panel's display record until native Compose.draw returns normally."""
    frame = _getframe(2)
    if frame.f_code.co_name != '_draw_plots':
        return None

    from plotnine.composition import Beside, Compose, Stack

    caller = frame.f_back
    native_draw_codes = set()
    native_draw = Compose.draw
    while native_draw is not None:
        code = getattr(native_draw, '__code__', None)
        if code is not None:
            native_draw_codes.add(code)
        native_draw = getattr(native_draw, '__wrapped__', None)
    if (frame.f_code is Compose._draw_plots.__code__ and caller is not None
            and caller.f_code in native_draw_codes
            and type(caller.f_locals['self']) in (Beside, Stack) and caller.f_locals['show']):
        # Panels share the layout figure, but may return before a later panel
        # fails, and even plt.show() itself can fail. By displayhook time the
        # frame is at RETURN_VALUE only if drawing and showing both completed.
        # This keeps native composition types and save methods untouched, with
        # no plotnine or Matplotlib monkeypatching.
        offsets = _return_offsets(caller.f_code)

        def completed():
            nonlocal caller
            if caller is not None and caller.f_lasti in offsets:
                caller = None  # Once resolved, no need to retain the draw locals.
            return caller is None

        return completed
    return None


def _plot_display(cls=None, *, default_copy=False):
    """Track copies and explicit draws on scTidy subclasses, never plotnine itself."""
    if cls is None:
        return lambda cls: _plot_display(cls, default_copy=default_copy)
    draw = getattr(cls, 'draw', None)
    deep = getattr(cls, '__deepcopy__', None)
    shallow = getattr(cls, '__copy__', None)

    if draw is not None:
        try:
            draw_signature = signature(draw)
        except (TypeError, ValueError):
            draw_signature = None

        parameters = draw_signature.parameters if draw_signature else {}
        keyword_options = next((p.name for p in parameters.values() if p.kind is p.VAR_KEYWORD), None)
        show_parameter = parameters.get('show')
        explicit_show = (show_parameter is not None and show_parameter.name != keyword_options
                         and show_parameter.kind is not show_parameter.VAR_POSITIONAL)

        @wraps(draw)
        def draw_once(self, *args, **kwargs):
            figure = draw(self, *args, **kwargs)
            if _active_displayhook() is not None:
                try:
                    show = kwargs.get('show')
                    if draw_signature is not None:
                        bound = draw_signature.bind(self, *args, **kwargs)
                        bound.apply_defaults()
                        if explicit_show:
                            show = bound.arguments['show']
                        else:
                            show = bound.arguments.get(keyword_options, {}).get('show')
                    if show:
                        _note_shown(figure, figure=True)
                    elif (completed := _native_layout_completion()) is not None:
                        _note_shown(figure, figure=True, completed=completed)
                except Exception:
                    pass
            return figure

        cls.draw = draw_once

    if shallow is not None:
        @wraps(shallow)
        def copy_once(self, *args, **kwargs):
            return _inherit_shown(self, shallow(self, *args, **kwargs))
        cls.__copy__ = copy_once
    elif default_copy:
        def copy_once(self):
            # Preserve the default shallow state of the plotnine Python classes,
            # including inherited/private slots on their subclasses.
            kind = type(self)
            result = kind.__new__(kind)
            if hasattr(self, '__dict__'):
                vars(result).update(vars(self))
            for base in kind.__mro__:
                for slot in vars(base).values():
                    if isinstance(slot, MemberDescriptorType):
                        try:
                            value = slot.__get__(self)
                        except AttributeError:  # an uninitialized slot
                            continue
                        slot.__set__(result, value)
            return _inherit_shown(self, result)

        cls.__copy__ = copy_once

    if deep is not None:
        @wraps(deep)
        def deepcopy_once(self, *args, **kwargs):
            return _inherit_shown(self, deep(self, *args, **kwargs))

        cls.__deepcopy__ = deepcopy_once
    return cls


def stacked_plots(plots):
    """Native vertical composition with reliable repeated draw/save."""
    from plotnine.composition import Stack

    class StableStack(Stack):
        def save(self,filename,format=None,dpi=None,**kwargs):
            figure=self.draw()
            figure.savefig(filename,format=format,dpi=dpi)

    return StableStack(plots)


@cache
def _titled_stack_class():
    """Load plotnine lazily and reuse one class for scTidy's save wrapper."""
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

    message = ('The UMAP title leaves insufficient space for the feature panels; '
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
                warn('The UMAP title may be clipped; increase the width in figsize '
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
                warn('The UMAP title may be clipped; increase the width in figsize '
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
    from plotnine.scales.scales import Scales

    class PanelScales(Scales):
        def __deepcopy__(self, memo):
            result=type(self)()
            memo[id(self)]=result
            list.extend(result,[deepcopy(x,memo) for x in self])
            return result

    class PreservedFacet(base):
        def init_scales(self,layout,x_scale=None,y_scale=None):
            result=super().init_scales(layout,x_scale,y_scale)
            for axis in ('x','y'):
                if hasattr(result,axis):
                    scales=PanelScales()
                    list.extend(scales,getattr(result,axis))
                    setattr(result,axis,scales)
            return result

    return PreservedFacet(*args,**kwargs)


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
                         add_title, allow_default_legend=False):
    """Validate before building panels and return a single whole-figure renderer."""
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
            if (not path.parent.is_dir() or (path.exists() and not path.is_file())
                    or path.suffix[1:].lower() not in FigureCanvasBase.get_supported_filetypes()):
                raise ValueError('save requires a supported image filename in an existing directory')
        except (TypeError, OSError) as exc:
            raise ValueError('invalid save path') from exc

    def finish(plot):
        from plotnine import element_blank, ggplot, labs, theme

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
        if add_title and title is not None:
            if isinstance(plot, ggplot):
                plot += labs(title=title)
            elif children and type(plot).__name__ != 'FacetStack':
                first = children[0]
                first += labs(title=title + '\n' + (first.labels.title or ''))
        if not show and save is None:
            return plot

        import matplotlib.pyplot as plt
        from plotnine._utils.context import reopen
        before = set(plt.get_fignums())
        try:
            # Drawing trains scales and installs axes. Keep the returned spec pristine.
            figure = deepcopy(plot).draw(show=False)
            if save is not None:
                figure.savefig(path, dpi=dpi)
            if show:
                reopen(figure)
                plt.show()
                _note_shown(plot, plotnine=True)
        finally:
            for number in set(plt.get_fignums()) - before:
                plt.close(number)
        return plot

    return finish
