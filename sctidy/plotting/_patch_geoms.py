"""Private plotnine geoms and helpers for shapes plotnine 0.15 does not provide.

plotnine has no curved arrow (``geom_curve``), rounded rectangle or size-aware text layout, so
these geoms add Matplotlib artists from inside a normal layer; the plot stays one ggplot object.
Line widths are in points. Import this module lazily: it imports plotnine.
"""
import numpy as np
from plotnine.geoms.geom import geom

POINTS = np.sqrt(np.pi)     # plotnine draws a line of ``size`` s at s * sqrt(pi) points


def marker(area, linewidth=0.0):
    """``size``/``stroke`` of ``geom_point`` equal to ``Axes.scatter(s=area, linewidths=...)``."""
    stroke = linewidth / POINTS
    return dict(size=np.sqrt(area / np.pi) - stroke, stroke=stroke)


def hex_color(color):
    """Any Matplotlib colour as ``#rrggbb`` (plotnine accepts fewer colour formats)."""
    from matplotlib.colors import to_hex
    if isinstance(color, str) and color.lower() == 'none':
        return 'none'
    return to_hex(color, keep_alpha=False)


class geom_arc_arrow(geom):
    """Arrow from (x, y) to (xend, yend) bent by ``rad``; ends shrink by points, not data."""

    REQUIRED_AES = {'x', 'y', 'xend', 'yend'}
    DEFAULT_AES = {'color': 'black', 'alpha': 1, 'rad': 0.0, 'linewidth': 1.0, 'head': 10.0}
    DEFAULT_PARAMS = {'stat': 'identity', 'position': 'identity', 'na_rm': False,
                      'arrowstyle': '-|>', 'shrink': (0.0, 0.0)}

    def draw_panel(self, data, panel_params, coord, ax):
        from matplotlib.patches import FancyArrowPatch
        data = coord.transform(data, panel_params)
        for row in data.to_dict('records'):
            ax.add_patch(FancyArrowPatch(
                (row['x'], row['y']), (row['xend'], row['yend']),
                connectionstyle=f"arc3,rad={row['rad']:.2f}",
                arrowstyle=self.params['arrowstyle'], mutation_scale=row['head'],
                linewidth=row['linewidth'], color=row['color'], alpha=row['alpha'],
                shrinkA=self.params['shrink'][0], shrinkB=self.params['shrink'][1],
                zorder=self.params['zorder']))


class geom_round_box(geom):
    """Rounded rectangle; ``pad``/``rounding`` are x units and ``aspect`` is y units per x unit."""

    REQUIRED_AES = {'xmin', 'xmax', 'ymin', 'ymax'}
    DEFAULT_AES = {'color': 'black', 'fill': 'none', 'pad': 0.0, 'rounding': 0.0,
                   'aspect': 1.0, 'linewidth': 1.0}
    DEFAULT_PARAMS = {'stat': 'identity', 'position': 'identity', 'na_rm': False}

    def draw_panel(self, data, panel_params, coord, ax):
        from matplotlib.patches import FancyBboxPatch
        data = coord.transform(data, panel_params)
        for row in data.to_dict('records'):
            ax.add_patch(FancyBboxPatch(
                (row['xmin'], row['ymin']), row['xmax'] - row['xmin'], row['ymax'] - row['ymin'],
                boxstyle=f"round,pad={row['pad']},rounding_size={row['rounding']}",
                mutation_aspect=row['aspect'], linewidth=row['linewidth'],
                edgecolor=row['color'], facecolor=row['fill'], zorder=self.params['zorder']))


class geom_equal_aspect(geom):
    """Draws nothing; gives its panels equal x and y units inside their grid cell.

    ``coord_fixed`` would resize every row of the grid, including rows that hold a legend.
    """

    REQUIRED_AES = {'x', 'y'}
    DEFAULT_PARAMS = {'stat': 'identity', 'position': 'identity', 'na_rm': False}

    def draw_panel(self, data, panel_params, coord, ax):
        ax.set_aspect('equal', adjustable='box')


class geom_row_heading(geom):
    """Text above a panel row: ``x`` is a figure fraction, ``offset`` is in points."""

    REQUIRED_AES = {'x', 'y', 'label'}
    DEFAULT_PARAMS = {'stat': 'identity', 'position': 'identity', 'na_rm': False,
                      'figure_x': 0.5, 'offset': 4.0, 'fontsize': 12, 'ha': 'center'}

    def draw_panel(self, data, panel_params, coord, ax):
        from matplotlib.transforms import blended_transform_factory
        for label in data['label']:
            ax.annotate(label, (self.params['figure_x'], 1),
                        xycoords=blended_transform_factory(ax.figure.transFigure, ax.transAxes),
                        xytext=(0, self.params['offset']), textcoords='offset points',
                        ha=self.params['ha'], va='bottom', fontsize=self.params['fontsize'],
                        fontweight='bold', annotation_clip=False, zorder=self.params['zorder'])


class geom_sized_layout(geom):
    """Calls ``painter(ax, (width, height))`` at draw time with the final figure size in inches.

    For layouts that depend on that size, which an appended ``theme(figure_size=...)`` changes.
    """

    REQUIRED_AES = {'x', 'y'}
    DEFAULT_PARAMS = {'stat': 'identity', 'position': 'identity', 'na_rm': False,
                      'painter': None}

    def draw_panel(self, data, panel_params, coord, ax):
        self.params['painter'](ax, tuple(map(float, ax.figure.get_size_inches())))
