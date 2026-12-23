"""Whole-figure output for the public plotnine entry points."""
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
from PIL import Image
import pytest
from plotnine import ggplot
from plotnine.composition import Beside, Stack

from tests.core.test_figure_save_size import _cells
from tests.plotting.test_composition_visualization import table
from sctidy.clustering import clustree_plotting as tree
from sctidy.plotting import dotplot, embedding_plotting, expression_violin, visualization
from sctidy.qc.plotting import plot_qc_overview
from sctidy.spatial import spatial_plots
from sctidy.stats import composition_plotting


def cases():
    from functools import partial
    data = _cells()
    data.obs['sample_id'] = ['a', 'b'] * 20
    data.obs['r_0_1'] = np.arange(40) % 2
    data.obs['r_0_2'] = np.arange(40) % 4
    data.obsm['X_umap'] = np.random.default_rng(5).normal(size=(40, 2))
    data.obsm['spatial'] = data.obsm['X_umap'].copy()
    features = dict(features=['g1', 'g2'], source='X')
    yield plot_qc_overview, data, Beside
    yield visualization.plot_composition, table(), ggplot
    yield tree.plot_clustree, tree.prepare_clustree(data, prefix='r_'), ggplot
    yield tree.plot_clustree_overlay, tree.prepare_clustree_overlay(data, prefix='r_'), ggplot
    yield composition_plotting.plot_cell_type_percentage, (
        composition_plotting.prepare_cell_type_percentage(data.obs, 'sample_id', 'group')), ggplot
    yield dotplot.plot_dotplot, dotplot.prepare_dotplot(
        data, cell_type_column='group', **features), ggplot
    yield embedding_plotting.plot_umap, embedding_plotting.prepare_umap(data, **features), Stack
    yield partial(spatial_plots.plot_spatial, y_direction='down'), spatial_plots.prepare_spatial(
        data, coordinate_key='spatial', **features), Stack
    yield expression_violin.plot_sc_violin, expression_violin.prepare_sc_violin(
        data, groupby='group', facet_column='sample_id', **features), Stack


@pytest.mark.parametrize('index', range(9))
def test_output(index, tmp_path, monkeypatch):
    import pickle
    from itertools import islice
    draw, data, cls = next(islice(cases(), index, None))
    original = pickle.dumps(data)
    rc = dict(plt.rcParams)
    shown = []
    monkeypatch.setattr(plt, 'show', lambda: shown.append(plt.gcf().get_size_inches().tolist()))
    before = plt.get_fignums()
    path = tmp_path / 'out.png'
    for option, value in [('save', ''), ('save', tmp_path), ('save', tmp_path / 'x.bad'),
                          ('save', tmp_path / 'missing' / 'x.png'), ('axis_labels', 1),
                          ('show', 1), ('legend_position', 'middle'), ('title', 1),
                          ('figsize', (True, 2)), ('figsize', [2, 3]), ('figsize', (0, 1)),
                          ('dpi', False), ('dpi', np.inf), ('dpi', -1)]:
        with pytest.raises(ValueError, match=option):
            draw(data, **{option: value})
    assert not shown
    assert isinstance(draw(data, show=False), cls)
    assert not shown
    plot = draw(data, figsize=(14, 6), save=path, dpi=60, axis_labels=False,
                legend_position='none')
    assert isinstance(plot, cls)
    assert shown == [[14, 6]]
    with Image.open(path) as image:
        image.load()
        assert image.size == (840, 360)
    fig = plot.draw(show=False)
    assert fig.axes and not any(ax.get_xlabel() or ax.get_ylabel() for ax in fig.axes)
    assert not any(ax.get_xticklabels() or ax.get_yticklabels() for ax in fig.axes)
    assert pickle.dumps(data) == original

    def fail(*args, **kwargs):
        plt.figure()
        raise RuntimeError('output failed')

    monkeypatch.setattr(Figure, 'savefig', fail)
    with pytest.raises(RuntimeError, match='output failed'):
        draw(data, save=path)
    monkeypatch.setattr(cls, 'draw', fail)
    with pytest.raises(RuntimeError, match='output failed'):
        draw(data)
    assert len(shown) == 1
    assert before == plt.get_fignums()
    assert dict(plt.rcParams) == rc


def test_umap_multifeature_title_is_figure_heading(tmp_path, monkeypatch):
    data = _cells()
    data.obsm['X_umap'] = np.random.default_rng(5).normal(size=(40, 2))
    prepared = embedding_plotting.prepare_umap(data, features=['g1', 'g2'], source='X')
    title = 'Whole figure heading'
    shown = []
    monkeypatch.setattr(plt, 'show', lambda: shown.append(plt.gcf().get_suptitle()))
    path = tmp_path / 'umap.svg'
    with plt.rc_context({'svg.fonttype': 'none'}):
        plot = embedding_plotting.plot_umap(prepared, title=title, save=path)
    assert shown == [title]
    assert path.read_text().count(title) == 1
    assert isinstance(plot, Stack)
    assert [panel.labels.title for row in plot for panel in row] == ['g1', 'g2']
    for _ in range(2):
        figure = plot.draw()
        figure.canvas.draw()
        assert figure.get_suptitle() == title
        texts = {text.get_text(): text.get_window_extent() for text in figure.texts}
        assert texts[title].y0 > max(texts['g1'].y1, texts['g2'].y1)
    single = embedding_plotting.plot_umap(prepared['feature_panels']['g1'],
                                          title='Single title', show=False)
    assert single.labels.title == 'Single title'


@pytest.mark.parametrize('composition', [Stack, Beside])
def test_umap_heading_survives_outer_composition(composition, tmp_path):
    from plotnine import theme

    data = _cells()
    data.obsm['X_umap'] = np.random.default_rng(5).normal(size=(40, 2))
    prepared = embedding_plotting.prepare_umap(data, features=['g1', 'g2'], source='X')
    title = 'Nested UMAP heading'
    plot = embedding_plotting.plot_umap(prepared, title=title, legend_position='none', show=False)
    neighbor = embedding_plotting.plot_umap(
        prepared['feature_panels']['g1'], title='Neighbor', legend_position='none', show=False)
    # Put the UMAP below or to the right so a figure-wide suptitle would be wrong.
    outer = composition([neighbor, plot]) & theme(figure_size=(12, 8))
    figure = outer.draw()
    figure.canvas.draw()
    assert len(figure.axes) == 3
    assert [t.get_text() for t in figure.texts].count(title) == 1
    texts = {t.get_text(): t.get_window_extent() for t in figure.texts}
    heading = texts[title]
    assert heading.y0 > max(texts['g1'].y1, texts['g2'].y1)
    assert figure.axes[1].bbox.x0 < heading.x0 < heading.x1 < figure.axes[2].bbox.x1
    if composition is Stack:
        assert heading.y1 < figure.axes[0].bbox.y0
    else:
        assert heading.x0 > figure.axes[0].bbox.x1

    # Also exercise the operators: native Stack division flattens its left operand.
    combined = plot / neighbor if composition is Stack else plot | neighbor
    path = tmp_path / f'nested-{composition.__name__}.svg'
    with plt.rc_context({'svg.fonttype': 'none'}):
        (combined & theme(figure_size=(12, 8))).save(path)
    svg = path.read_text()
    for label in (title, 'g1', 'g2', 'Neighbor'):
        assert svg.count(f'>{label}</text>') == 1
    assert [panel.labels.title for row in plot for panel in row] == ['g1', 'g2']


def _nested_umap(composition, size, *, title='Nested UMAP heading', split=False, columns=None):
    from plotnine import theme

    data = _cells()
    data.obsm['X_umap'] = np.random.default_rng(5).normal(size=(40, 2))
    data.obs['sample_id'] = [f'sample-{i}' for i in range(5)] * 8
    prepared = embedding_plotting.prepare_umap(
        data, features=['g1', 'g2'], source='X', split_by='sample_id' if split else None)
    plot = embedding_plotting.plot_umap(
        prepared, title=title, plot_n_columns=columns, legend_position='none', show=False)
    neighbor = embedding_plotting.plot_umap(
        prepared['feature_panels']['g1'], title='Neighbor', legend_position='none', show=False)
    return composition([neighbor, plot]) & theme(figure_size=size)


@pytest.mark.parametrize(('composition', 'size', 'unplaced', 'infeasible'), [
    (Stack, (12, 2.8), (12, .5), (12, .3)),
    (Beside, (12, 1.4), (12, .3), (12, .1)),
])
def test_nested_umap_checks_actual_panel_space(composition, size, unplaced, infeasible, tmp_path):
    from plotnine.exceptions import PlotnineError

    outer = _nested_umap(composition, size)
    figure = outer.draw()
    figure.canvas.draw()
    assert len(figure.axes) == 3
    renderer = figure.canvas.get_renderer()
    heading = next(t for t in figure.texts if t.get_text() == 'Nested UMAP heading')
    panels = [panel for row in outer[1] for panel in row]
    assert [p.theme.targets.plot_title.get_text() for p in panels] == ['g1', 'g2']
    for panel in panels:
        feature = panel.theme.targets.plot_title.get_window_extent(renderer)
        assert feature.y1 < heading.get_window_extent(renderer).y0
        ax, = panel.axs
        assert ax.bbox.width > 0 and ax.bbox.height > 0
        assert ax.bbox.y1 < feature.y0
    output = tmp_path / f'nested-compact-{composition.__name__}.png'
    figure.savefig(output)
    assert output.stat().st_size > 0

    # Positive axes alone are not enough: plotnine can abandon layout and
    # leave the feature titles at the origin. Even smaller slots lose all space.
    for invalid in (unplaced, infeasible, (.35, 4)):
        with pytest.raises(PlotnineError, match='UMAP title.*figsize'):
            _nested_umap(composition, invalid).draw().canvas.draw()


def test_umap_heading_style_matches_suptitle_in_composition():
    title = 'Styled heading'
    outer = _nested_umap(Stack, (12, 6), title=title)
    with plt.rc_context({'figure.titlesize': 19, 'figure.titleweight': 'bold'}):
        for plot in (outer[1], outer):
            figure = plot.draw()
            figure.canvas.draw()
            texts = {t.get_text(): t for t in figure.texts}
            heading = texts[title]
            assert heading.get_fontsize() == 19
            assert heading.get_fontweight() == 'bold'
            assert heading.get_window_extent().y0 > max(
                texts[name].get_window_extent().y1 for name in ('g1', 'g2'))


@pytest.mark.parametrize('target', ['heading', 'axes'])
def test_standalone_umap_rejects_overlapping_feature_title(target):
    from matplotlib.transforms import Affine2D
    from plotnine.exceptions import PlotnineError

    plot = _nested_umap(Stack, (12, 6))[1]
    figure = plot.draw()
    figure.canvas.draw()
    texts = {t.get_text(): t for t in figure.texts}
    feature = texts['g2']
    bounds = feature.get_window_extent()
    destination = (texts[figure.get_suptitle()].get_window_extent() if target == 'heading'
                   else figure.axes[1].bbox)
    # Offset only the feature title, keeping the layout engine active on redraw.
    shift = Affine2D().translate(destination.x0 - bounds.x0, destination.y1 - bounds.y1)
    feature.set_transform(feature.get_transform() + shift)
    assert feature.get_window_extent().overlaps(destination)
    with pytest.raises(PlotnineError, match='UMAP title.*figsize'):
        figure.canvas.draw()
    assert all(ax.bbox.width > 0 and ax.bbox.height > 0 for ax in figure.axes)
    assert feature.get_window_extent().overlaps(destination)


def test_nested_umap_rejects_overlapping_feature_title():
    from plotnine.exceptions import PlotnineError

    outer = _nested_umap(Stack, (12, 4))
    figure = outer.draw()
    figure.canvas.draw()
    # Freeze the axes in a valid layout; move only the second feature title.
    figure.set_layout_engine('none')
    heading = next(t for t in figure.texts if t.get_text() == 'Nested UMAP heading')
    feature = outer[1][0][1].theme.targets.plot_title
    feature.set_transform(heading.get_transform())
    feature.set_position(heading.get_position())
    assert feature.get_window_extent().overlaps(heading.get_window_extent())
    with pytest.raises(PlotnineError, match='UMAP title.*figsize'):
        figure.canvas.draw()


def test_nested_umap_checks_every_facet_in_every_feature_row():
    from plotnine.exceptions import PlotnineError

    outer = _nested_umap(Beside, (12, 8), split=True, columns=1)
    figure = outer.draw()
    figure.canvas.draw()
    figure.set_layout_engine('none')
    first, second = outer[1]
    assert len(first[0].axs) == len(second[0].axs) == 5
    # Only the last facet of the second feature moves into the neighbor's
    # slot or collapses. All other axes remain valid throughout.
    ax = second[0].axs[-1]
    x, y, w, h = ax.get_position().bounds
    for invalid in [(0, y, w, h), (x, y, 0, h), (x, y, w, 0)]:
        ax.set_position(invalid)
        with pytest.raises(PlotnineError, match='UMAP title.*figsize'):
            figure.canvas.draw()
    ax.set_position((x, y, w, h))
    figure.canvas.draw()


@pytest.mark.parametrize('composition', [Stack, Beside])
def test_nested_umap_export_with_shifted_bounds(composition, tmp_path):
    import warnings
    from matplotlib.transforms import Bbox
    from plotnine.exceptions import PlotnineWarning

    figure = _nested_umap(composition, (12, 4)).draw()
    with warnings.catch_warnings():
        warnings.filterwarnings('error', '.*UMAP title.*clipped', PlotnineWarning)
        for name, bbox in [('tight', 'tight'), ('custom', Bbox.from_extents(-1, -.25, 13, 7))]:
            path = tmp_path / f'{name}.png'
            figure.savefig(path, bbox_inches=bbox, dpi=120)
            with Image.open(path) as image:
                image.load()
                if name == 'custom':
                    assert image.size == (1680, 870)


def test_nested_umap_heading_warns_when_clipped():
    from plotnine.exceptions import PlotnineWarning

    outer = _nested_umap(Beside, (4, 4), title='Wide nested title ' * 20)
    with pytest.warns(PlotnineWarning, match='UMAP title.*clipped.*figsize'):
        outer.draw().canvas.draw()


def test_umap_heading_allows_compact_multirow_facets(tmp_path):
    from plotnine import element_text, theme

    data = _cells()
    data.obsm['X_umap'] = np.random.default_rng(5).normal(size=(40, 2))
    groups = [f'sample-{i}' for i in range(5)]
    data.obs['sample_id'] = groups * 8
    prepared = embedding_plotting.prepare_umap(
        data, features=['g1', 'g2'], source='X', split_by='sample_id')
    title = 'Compact split UMAP'
    # Small strips leave room for two rows even when the full panel span
    # (including the gap between rows) is below two lines of theme text.
    plot = embedding_plotting.plot_umap(
        prepared, title=title, figsize=(6, .96), axis_labels=False,
        legend_position='none', show=False) & theme(
            strip_text_x=element_text(size=6, margin=dict(t=1, b=1, unit='pt')))
    figure = plot.draw()
    figure.canvas.draw()
    assert len(figure.axes) == 2 * len(groups)
    texts = {t.get_text(): t.get_window_extent() for t in figure.texts}
    assert texts[title].y0 > max(texts['g1'].y1, texts['g2'].y1)
    for panel, start in zip(plot[0], (0, len(groups)), strict=True):
        axes = figure.axes[start:start + len(groups)]
        rows = len({round(ax.bbox.y0, 6) for ax in axes})
        assert rows == 2
        span = max(ax.bbox.y1 for ax in axes) - min(ax.bbox.y0 for ax in axes)
        assert span * 72 / figure.dpi < rows * panel.theme.getp(('text', 'size'))
        for ax in axes:
            assert ax.bbox.width > 0 and ax.bbox.height > 0
            assert ax.bbox.y1 < texts[title].y0
            assert not ax.get_xticklabels() and not ax.get_yticklabels()
    path = tmp_path / 'compact-split.png'
    plot.save(path, dpi=150, verbose=False)
    with Image.open(path) as image:
        image.load()
        assert image.size == (900, 144)


def test_umap_multifeature_heading_with_automatic_facet_rows(tmp_path):
    data = _cells()
    data.obsm['X_umap'] = np.random.default_rng(5).normal(size=(40, 2))
    # Five groups wrap onto a second row at the default four columns.
    groups = [f'sample-{i}' for i in range(5)]
    data.obs['sample_id'] = groups * 8
    prepared = embedding_plotting.prepare_umap(
        data, features=['g1', 'g2'], source='X', split_by='sample_id')
    title = 'UMAP by sample'
    path = tmp_path / 'split-umap.svg'
    with plt.rc_context({'svg.fonttype': 'none'}):
        plot = embedding_plotting.plot_umap(
            prepared, title=title, figsize=(12, 6), show=False, save=path)
    svg = path.read_text()
    assert svg.count(title) == 1
    for group in groups:
        assert svg.count(group) == 2

    figure = plot.draw()
    figure.canvas.draw()
    assert len(figure.axes) == 2 * len(groups)
    assert len({round(ax.get_position().y0, 6) for ax in figure.axes}) == 2
    assert figure.get_suptitle() == title
    texts = {text.get_text(): text.get_window_extent() for text in figure.texts}
    assert texts[title].y0 > max(texts['g1'].y1, texts['g2'].y1)


@pytest.mark.parametrize('composition', [Stack, Beside])
def test_composition_title_preserves_panel_headings(composition):
    from plotnine import labs
    from sctidy.plotting._plotnine_compat import _plot_output_options

    first = ggplot() + labs(title='First')
    second = ggplot() + labs(title='Second')
    plot = composition([first, second])
    finish = _plot_output_options('Heading', True, 'right', None, False, None, 300,
                                  add_title=True)
    assert [panel.labels.title for panel in finish(plot)] == ['Heading\nFirst', 'Second']


def test_violin_composition_keeps_feature_titles():
    table = expression_violin.prepare_sc_violin(_cells(), groupby='group',
                                               features=['g1', 'g2'], source='X')
    plot = expression_violin.plot_sc_violin(table, title='Single panel only', show=False)
    assert [panel.labels.title for row in plot for panel in row] == ['g1', 'g2']


@pytest.mark.parametrize('height, columns, axis_labels, legend, lines', [
    (1.5, 2, True, 'none', 3),  # Same canvas and title as below, but room without the guides.
    (1.8, 2, True, 'top', 1),
    (1.2, 1, False, 'none', 1),
    (2.4, 1, False, 'top', 1),
])
def test_umap_heading_allows_compact_panels(tmp_path, height, columns, axis_labels, legend, lines):
    data = _cells()
    data.obsm['X_umap'] = np.random.default_rng(5).normal(size=(40, 2))
    prepared = embedding_plotting.prepare_umap(data, features=['g1', 'g2'], source='X')
    title = '\n'.join(['Tall title'] * lines)
    path = tmp_path / 'compact.png'
    plot = embedding_plotting.plot_umap(
        prepared, title=title, figsize=(6, height), plot_n_columns=columns,
        axis_labels=axis_labels, legend_position=legend, show=False, save=path, dpi=150)
    for attempt in range(2):
        if attempt:
            plot.save(path, dpi=150, verbose=False)
        with Image.open(path) as image:
            assert image.size == (900, round(height * 150))
        figure = plot.draw()
        figure.canvas.draw()
        assert len(figure.axes) == 2
        assert len({round(ax.get_position().y0, 6) for ax in figure.axes}) == 2 // columns
        texts = {text.get_text(): text.get_window_extent() for text in figure.texts}
        assert texts[title].y0 > max(texts['g1'].y1, texts['g2'].y1)
        for ax in figure.axes:
            assert ax.bbox.width > 0 and ax.bbox.height > 0
            assert ax.bbox.y1 < texts[title].y0
            if not axis_labels:
                assert not ax.get_xticklabels() and not ax.get_yticklabels()


def test_umap_empty_heading_uses_untitled_layout(tmp_path):
    data = _cells()
    data.obsm['X_umap'] = np.random.default_rng(5).normal(size=(40, 2))
    prepared = embedding_plotting.prepare_umap(data, features=['g1', 'g2'], source='X')
    options = dict(figsize=(6, 1), plot_n_columns=1, axis_labels=False,
                   legend_position='none', show=False, dpi=150)
    reference = embedding_plotting.plot_umap(prepared, title=None, **options)
    baseline = reference.draw()
    baseline.canvas.draw()
    for title in ('', '  \n '):
        path = tmp_path / 'empty.png'
        plot = embedding_plotting.plot_umap(prepared, title=title, save=path, **options)
        assert type(plot) is type(reference)
        figure = plot.draw()
        figure.canvas.draw()
        assert figure._suptitle is None
        assert type(figure.get_layout_engine()) is type(baseline.get_layout_engine())
        assert len(figure.axes) == 2
        for ax, expected in zip(figure.axes, baseline.axes, strict=True):
            assert ax.bbox.height > 0
            assert ax.get_position().bounds == pytest.approx(expected.get_position().bounds)
        with Image.open(path) as image:
            assert image.size == (900, 150)


def test_umap_heading_warns_about_horizontal_clipping():
    from plotnine.exceptions import PlotnineWarning

    data = _cells()
    data.obsm['X_umap'] = np.random.default_rng(5).normal(size=(40, 2))
    prepared = embedding_plotting.prepare_umap(data, features=['g1', 'g2'], source='X')
    figure = embedding_plotting.plot_umap(
        prepared, title='Wide title ' * 20, figsize=(6, 4), show=False).draw()
    with pytest.warns(PlotnineWarning, match='UMAP title.*clipped.*figsize'):
        figure.canvas.draw()


@pytest.mark.parametrize('lines, split', [(3, False), (12, False), (1, True)],
                         ids=['no-panel-space', 'title-overflows', 'facet-spacing'])
def test_umap_heading_rejects_infeasible_canvas(tmp_path, lines, split):
    from plotnine.exceptions import PlotnineError

    data = _cells()
    data.obsm['X_umap'] = np.random.default_rng(5).normal(size=(40, 2))
    data.obs['sample_id'] = [f'sample-{i}' for i in range(5)] * 8
    prepared = embedding_plotting.prepare_umap(
        data, features=['g1', 'g2'], source='X', split_by='sample_id' if split else None)
    title = '\n'.join(['Tall title'] * lines)
    options = dict(title=title, figsize=(6, 1.5), show=False)
    if split:
        # The strip and gap between facet rows consume the remaining height.
        options.update(figsize=(6, 1), axis_labels=False, legend_position='none')
    figure = embedding_plotting.plot_umap(prepared, **options).draw()
    with pytest.raises(PlotnineError, match='UMAP title.*figsize'):
        figure.canvas.draw()
    with pytest.raises(PlotnineError, match='UMAP title.*figsize'):
        embedding_plotting.plot_umap(prepared, **options, save=tmp_path / 'too-small.png', dpi=150)

    # A rejected layout must not prevent a later resize and export.
    figure.set_size_inches(6, 6)
    figure.canvas.draw()
    texts = {text.get_text(): text.get_window_extent() for text in figure.texts}
    assert texts[title].y0 > max(texts['g1'].y1, texts['g2'].y1)
    figure.savefig(tmp_path / 'resized.png', dpi=150)
    with Image.open(tmp_path / 'resized.png') as image:
        assert image.size == (900, 900)


def test_umap_heading_reflows_when_figure_height_changes():
    from plotnine.exceptions import PlotnineError

    data = _cells()
    data.obsm['X_umap'] = np.random.default_rng(5).normal(size=(40, 2))
    prepared = embedding_plotting.prepare_umap(data, features=['g1', 'g2'], source='X')
    title = 'Whole figure\nSecond line'
    plot = embedding_plotting.plot_umap(prepared, title=title, figsize=(8, 6), show=False)
    figure = plot.draw()
    figure.canvas.draw()
    # The heading still fits, but the previous axes no longer fit below it.
    figure.set_size_inches(8, .5)
    with pytest.raises(PlotnineError, match='UMAP title.*figsize'):
        figure.canvas.draw()
    for height in (2.5, 6):
        figure.set_size_inches(8, height)
        figure.canvas.draw()
        texts = {text.get_text(): text.get_window_extent() for text in figure.texts}
        assert texts[title].y0 > max(texts['g1'].y1, texts['g2'].y1)


def test_visible_legend_override_leaves_hidden_guides_alone():
    draw, data, _ = next(cases())
    plot = draw(data, show=False, legend_position='left')
    assert [p.theme.getp('legend_position') for p in plot] == ['none', 'none', 'left', 'none', 'none']
    with pytest.raises(ValueError, match='legend_position'):
        draw(data, show=False, legend_position=None)


def test_ipython_shows_each_plot_once(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    code = r"""
import sys
from functools import partial
from IPython.testing.globalipapp import start_ipython
ip = start_ipython()
import matplotlib.pyplot as plt
import numpy as np
from plotnine import theme
from tests.core.test_figure_save_size import _cells
from sctidy.annotation.annotated_heatmap import plot_annotated_heatmap
from sctidy.plotting.embedding_plotting import prepare_umap, plot_umap
from sctidy.plotting.dotplot import prepare_dotplot, plot_dotplot

cells = _cells()
cells.obsm['X_umap'] = np.random.default_rng(5).normal(size=(40, 2))
features = dict(features=['g1', 'g2'], source='X')
ip.user_ns.update(
    umap=partial(plot_umap, prepare_umap(cells, cell_type_column='group')),
    multi=partial(plot_umap, prepare_umap(cells, **features)),
    dot=partial(plot_dotplot, prepare_dotplot(cells, cell_type_column='group', **features)),
    heat=partial(plot_annotated_heatmap, cells, sort_by='group', **features),
    theme=theme,
    path=sys.argv[1])

# Exercise the real displayhook, replacing only rich formatting to avoid rendering again.
events = []
plt.show = lambda: events.append('show')
ip.displayhook.compute_format_data = lambda value: ({'text/plain': 'plot'}, {})
ip.displayhook.write_format_data = lambda *args, **kwargs: events.append('auto')

def check(cell, *expected):
    events.clear()
    ip.run_cell(cell).raise_error()
    assert events == list(expected), (cell, events, expected)
    plt.close('all')

check('umap(show=True)', 'show')
check('fig = umap(show=True)', 'show')
check('fig', 'auto')
check('fig = umap(show=True); fig', 'show', 'auto')
check('umap(show=True, save=path)', 'show')
check('umap(show=False)', 'auto')
check('fig = umap(show=False)')
check('multi(show=True)', 'show')
check("multi(show=True, title='Features')", 'show')
check('dot(show=True)', 'show')
check('heat(show=True)', 'show')
check("heat(show=True, legend_position='none')", 'show')
check('heat(show=False)', 'auto')
check('def f():\n    return umap(show=True)\nf()', 'show')
check('umap(show=True), dot(show=True)', 'show', 'show')
check('[umap(show=True), heat(show=True)]', 'show', 'show')
check('umap(show=True), 42', 'show', 'auto')
check("umap(show=True) + theme(figure_size=(7, 6), aspect_ratio='auto')", 'show')
check("umap(show=True) + theme(figure_size=(7, 6)) + theme(aspect_ratio='auto')", 'show')
check("multi(show=True) + theme(figure_size=(7, 6))", 'show')
check("umap(show=False) + theme(figure_size=(7, 6))", 'auto')
check("umap(show=True, save=path) + theme(figure_size=(7, 6))", 'show')
check("p = umap(show=True); p + theme(figure_size=(7, 6))", 'show', 'auto')
"""
    path = tmp_path / 'umap.png'
    done = subprocess.run([sys.executable, '-B', '-c', code, str(path)],
                          cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert path.stat().st_size > 0
