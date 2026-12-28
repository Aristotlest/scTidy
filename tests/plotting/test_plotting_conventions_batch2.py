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


def test_show_figures_registration_is_best_effort(monkeypatch):
    from sctidy.plotting._plot_common import _show_figures

    class Broken(dict):
        def values(self):
            raise RuntimeError('cannot iterate')

    calls = []
    monkeypatch.setattr(plt, 'show', lambda: calls.append(1))
    cyclic = []
    cyclic.append(cyclic)
    _show_figures(cyclic)
    _show_figures(Broken())
    assert calls == [1, 1]

    def fail():
        raise RuntimeError('show failed')

    monkeypatch.setattr(plt, 'show', fail)
    with pytest.raises(RuntimeError, match='show failed'):
        _show_figures(Broken())


def test_plain_python_show_does_not_inspect_return_values(monkeypatch):
    from collections import UserDict
    from sctidy.core import object_display
    from sctidy.plotting._plot_common import _show_figures

    events = []

    class Panels(UserDict):
        def values(self):
            events.append('values')
            return super().values()

    class Plots(list):
        def __iter__(self):
            events.append('iter')
            return super().__iter__()

    monkeypatch.setattr(object_display, '_display_shell', lambda: None)
    monkeypatch.setattr(plt, 'show', lambda: events.append('show'))
    _show_figures(Panels(panel=Plots([Figure()])))
    _show_figures(Plots([Figure()]))
    assert events == ['show', 'show']


def test_plot_display_preserves_slots_and_optional_draw_signature(monkeypatch):
    from copy import copy
    from inspect import signature
    from sctidy.core import _plot_display as display_mod

    class Base:
        __slots__ = ('__payload',)

        def __init__(self, value):
            self.__payload = value

        def draw(self, show=False, /, *, extra=None):
            return self.__payload, extra

    @display_mod._plot_display(default_copy=True)
    class Plot(Base):
        __slots__ = ('unused',)

    @display_mod._plot_display
    class NoDraw:
        def __new__(cls, value):
            result = super().__new__(cls)
            result.value = value
            return result

        def __getnewargs__(self):
            return (self.value,)

    # A generic decoration must leave the standard copy reduction protocol in place.
    assert not hasattr(NoDraw, '__copy__')
    original = NoDraw([])
    duplicate = copy(original)
    assert type(duplicate) is NoDraw and duplicate is not original
    assert duplicate.value is original.value

    events = []
    monkeypatch.setattr(display_mod, '_active_displayhook', lambda: object())
    monkeypatch.setattr(display_mod, '_note_shown', lambda fig, **kw: events.append(fig))
    value = []
    plot = Plot(value)
    duplicate = copy(plot)
    assert type(duplicate) is Plot and duplicate is not plot
    assert not hasattr(duplicate, 'unused')
    assert signature(Plot.draw) == signature(Base.draw)
    assert duplicate.draw()[0] is value
    assert not events
    drawn = duplicate.draw(True, extra='extra')
    assert drawn == (value, 'extra') and events == [drawn]
    assert not hasattr(Plot, '__deepcopy__') and not hasattr(plot, '__or__')
    assert not hasattr(NoDraw, 'draw')


def test_plot_display_tracks_show_forwarded_through_kwargs(monkeypatch):
    from sctidy.core import _plot_display as display_mod

    calls, shown, recorded = [], [], []
    figure = Figure()
    monkeypatch.setattr(display_mod, '_active_displayhook', lambda: object())
    monkeypatch.setattr(display_mod, '_note_shown', lambda *args, **kwargs: recorded.append((args, kwargs)))

    def render(*, show=False, extra):
        if show:
            shown.append(figure)
        return figure

    @display_mod._plot_display
    class Plot:
        def draw(self, **options):
            calls.append(options.copy())
            return render(**options)

    plot, extra = Plot(), object()
    assert plot.draw(extra=extra) is figure
    assert plot.draw(show=False, extra=extra) is figure
    assert plot.draw(show=True, extra=extra) is figure
    assert calls == [dict(extra=extra), dict(show=False, extra=extra), dict(show=True, extra=extra)]
    assert shown == [figure]
    assert recorded == [((figure,), dict(figure=True))]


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
from copy import copy, deepcopy
import pickle
from plotnine import theme, labs, scale_x_continuous
from sctidy.core.tidy_object import sctidy_object
from tests.plotting.test_plotting_conventions_batch2 import cases, spatial_plots
from tests.trajectory.test_cellrank_plotting import mocked_fate
from sctidy.communication.cellphonedb import plot_cellphonedb_interactions
import pandas as pd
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
    obj=sctidy_object(cells, validate=False),
    prepared=prepare_umap(cells, cell_type_column='group'),
    dots=prepare_dotplot(cells, cell_type_column='group', **features),
    rank=sctidy_object(mocked_fate(), validate=False).plot_cellrank_result,
    bars=partial(plot_cellphonedb_interactions, pd.DataFrame(dict(
        interacting_pair=['A'], cell_pair=['B'], means=[1.]))),
    axes=lambda: plt.subplots()[1],
    theme=theme, labs=labs, scale=scale_x_continuous, copy=copy, deepcopy=deepcopy,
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
check("obj.plot_umap(cell_type_column='group', show=True) + labs(title='Cells') + theme()", 'show')
check("prepared.plot_umap(show=True) + scale() + theme()", 'show')
check("dots.plot_dotplot(show=True) + labs(title='Dots')", 'show')
check("multi(show=True, title='Features') + theme() + labs(x='x')", 'show')
check("multi(show=False, title='Features').draw(show=True)", 'show')
check("copy(umap(show=True))", 'show')
check("deepcopy(umap(show=True))", 'show')
check("umap(show=True), umap(show=False) + theme()", 'show', 'auto')
check('[[umap(show=True)], (heat(show=True),)]', 'show', 'show')
from sctidy.core.object_display import glimpse
ip.user_ns.update(df=cells.obs, glimpse=glimpse)
check('[df.peek(), glimpse(df)]')
check('[df.peek(), umap(show=True)]', 'show')
check('[df.peek(), [umap(show=True)]]', 'show', 'auto')
check('([heat(show=True)], glimpse(df))', 'show', 'auto')
for layout in ('umap(show=False) | dot(show=False)', 'dot(show=False) / umap(show=False)',
               'umap(show=False) - dot(show=False)',
               '(umap(show=False) | dot(show=False)) / umap(show=False)',
               '(umap(show=False) / dot(show=False)) | dot(show=False)'):
    check(f'({layout}).draw(show=True)', 'show')
    check(f'({layout}).draw(show=False)', 'auto')

# Compare the native type, save dispatch, and PNG bytes with the same shell
# disabled. Native Compose.save ignores dimensions; the scTidy wrapper doesn't.
from io import BytesIO
from plotnine.composition import Beside, Stack
from sctidy.core import object_display
from unittest.mock import patch
for operator, expected in (('|', Beside), ('/', Stack), ('-', Beside)):
    expr = f'umap(show=False) {operator} dot(show=False)'
    check(f'layout = {expr}')
    layout = ip.user_ns['layout']
    first, second = BytesIO(), BytesIO()
    with patch.object(object_display, '_display_shell', return_value=None):
        plain_layout = eval(expr, ip.user_ns)
        plain_layout.save(second, format='png', width=2, height=3, dpi=50)
    assert type(layout) is type(plain_layout) is expected
    assert layout.save.__func__ is plain_layout.save.__func__ is expected.save
    layout.save(first, format='png', width=2, height=3, dpi=50)
    assert first.getvalue() == second.getvalue()
    check(f'(layout := umap(show=True) {operator} dot(show=False))', 'show', 'auto')
    assert type(ip.user_ns['layout']) is expected
    check(f'(umap(show=False) {operator} dot(show=True)).draw(show=True)', 'show', 'show')

# A panel returning a Figure isn't a completed show. A caller may catch an
# error in a later panel, or in show itself, and return that same Figure.
class LayoutError(Exception):
    pass


def draw_failed_layout(failure):
    layout = ip.user_ns['umap'](show=False) | ip.user_ns['dot'](show=False)
    assert type(layout) is Beside
    if failure == 'panel':
        target = patch.object(layout.items[-1], 'draw', side_effect=LayoutError)
    else:
        target = patch.object(plt, 'show', side_effect=LayoutError)
    with target, plt.rc_context():
        try:
            layout.draw(show=True)
        except LayoutError:
            assert layout.items[0].axs and layout.items[0].figure is layout.figure
            return layout.figure
        raise AssertionError('draw should have failed')


ip.user_ns['draw_failed_layout'] = draw_failed_layout
check('draw_failed_layout("panel")', 'auto')
check('draw_failed_layout("show")', 'auto')

# A saved context that never uses the display guard must not keep the native
# draw frame (and thus the layout and figure) alive after post_run_cell.
from contextvars import copy_context
from gc import collect
from weakref import ref

def copy_context_after_draw():
    layout = ip.user_ns['umap'](show=False) | ip.user_ns['dot'](show=False)
    figure = layout.draw(show=True)
    return copy_context(), ref(layout), ref(figure)

try:
    child, layout_ref, figure_ref = copy_context_after_draw()
finally:
    ip.events.trigger('post_run_cell', None)
    plt.close('all')
collect()
assert layout_ref() is None and figure_ref() is None
assert child is not None

from matplotlib.figure import Figure
from pathlib import Path
cells.obsm['spatial'] = cells.obsm['X_umap'].copy()
spatial_path = Path(sys.argv[1]).with_name('spatial.png')
ip.user_ns.update(spatial_path=spatial_path, spatial=partial(
    spatial_plots.plot_spatial, spatial_plots.prepare_spatial(cells, coordinate_key='spatial', **features),
    y_direction='down'))
check('sp = spatial(show=False)')
sp = ip.user_ns['sp']
assert type(sp).__name__ == 'SpatialComposition'
previous = None
for show in (True, True, False):
    check(f'(sf := sp.draw(show={show}))', 'show' if show else 'auto')
    sf = ip.user_ns['sf']
    assert isinstance(sf, Figure) and sf is not previous and len(sf.axes) == 2
    assert [panel.axs[0] for panel in sp.panel_plots] == sf.axes
    assert all(ax.figure is sf for ax in sf.axes)
    previous = sf
check('(modified := (sp + theme()).draw(show=True))', 'show')
assert len(ip.user_ns['modified'].axes) == 2
check('sp.save(spatial_path, width=8, height=4, dpi=60)')
assert spatial_path.stat().st_size > 100
check('sp.draw(show=True)', 'show')

for draw, data, cls in cases():
    ip.user_ns['plot'] = partial(draw, data)
    check('plot(show=True) + theme(figure_size=(10, 6)) + labs(x="x")', 'show')
    check('copy(deepcopy(plot(show=True))) + theme()', 'show')
    check('plot(show=False) + theme()', 'auto')
    check('plot(show=False).draw(show=True)', 'show')

# Spec-only APIs must not suppress the automatic display. Cover single,
# composed and dict-contained plots from outside sctidy.plotting as well.
from tests.communication.test_cellchat_dotplot import table, plot_cellchat_communication_dotplot
from sctidy.communication.nichenet import plot_nichenet_ligand_target_heatmap
from tests.regulon.test_sc_regulon_plotting import summary, plot as diagnostics
from tests.trajectory import test_monocle_trajectory_plotting as trajectory
from tests.stats.test_timecourse_plotting import expression, plot_mfuzz_fpc
from tests.plotting.test_bulk_plotting import fixture, violin
from sctidy.qc.plotting import plot_qc_scatter, plot_qc_metrics
xy, meta, nodes, edges = trajectory.data()
prepared = trajectory.prepare_monocle_trajectory(xy, meta, nodes=nodes, edges=edges)
for spec in (
    partial(plot_qc_scatter, cells.obs),
    partial(plot_qc_metrics, cells.obs.assign(cell_id=cells.obs_names), batch_column=None),
    partial(plot_cellchat_communication_dotplot, table()),
    partial(plot_nichenet_ligand_target_heatmap, pd.DataFrame([[1.]])),
    partial(diagnostics, summary()),
    partial(trajectory.plot_monocle2_trajectory, prepared, 'celltype', facet_by_color_column=True),
    partial(trajectory.plot_monocle3_trajectory, prepared, 'Pseudotime'),
    lambda: plot_mfuzz_fpc(expression(), max_cluster_count=3, m=2)['plot'],
    lambda: violin(*fixture(), ['G1'], [['low', 'high']])['plot'],
):
    ip.user_ns['spec'] = spec
    check('spec() + theme()', 'auto')
    check('(spec() + theme()).draw(show=True)', 'show')

# Exercise registration and the real hook on the same container graph.
from collections import UserDict
from sctidy.plotting._plot_common import _show_figures
class Panels(list):
    pass
class Pair(tuple):
    pass
class Broken(UserDict):
    def values(self):
        raise RuntimeError('cannot read panels')

def graph(kind):
    fig = Figure()
    if kind == 'cycle':
        result = [fig]
        result.append(result)
    elif kind == 'shared':
        result = [fig]
        for _ in range(32):
            result = [result, result]
    elif kind == 'broken':
        result = [Broken(), fig]
    else:
        result = UserDict(panel=Panels([Pair([fig, fig])]))
    _show_figures(result)
    return result

ip.user_ns.update(graph=graph, UserDict=UserDict, Panels=Panels, Pair=Pair, Figure=Figure)
check('graph("cycle")', 'show', 'auto')
check('graph("shared")', 'show')
check('graph("broken")', 'show', 'auto')
check('graph("broken")[1]', 'show')
check('graph("custom")', 'show')
for form in ('UserDict(panel={})', 'Panels([{}])', 'Pair([{}])'):
    check(form.format('graph("custom")'), 'show')
    check(form.format('[graph("custom"), Figure()]'), 'show', 'auto')
for empty in ('UserDict()', 'Panels()', 'Pair()'):
    check(f'[graph("custom"), {empty}]', 'show', 'auto')

check('rank(show=True)', 'show')
check('rank(show=False)', 'auto')
check('list(rank(show=True).values())', 'show')
check('rank(show=False)["terminal_states"]', 'auto')
check('rank(show=True)["fate_probabilities"]', 'show')
check('obj.plot_embedding(color="group", show=True)', 'show')
check('obj.plot_feature(source="X", feature="g1", show=True)', 'show')
check('obj.plot_embedding(color="group", show=False)', 'auto')
check('obj.plot_feature(source="X", feature="g1", show=False)', 'auto')
check('bars(show=True)', 'show')
check('bars(show=False)', 'auto')
check('bars(show=True) + theme(figure_size=(7, 6))', 'show')
check('bars(show=True, ax=axes()).figure', 'show')
check('bars(show=True, ax=axes())', 'show', 'auto')  # Axes still gets its ordinary text repr
check('bars(show=False, ax=axes()).figure', 'auto')

check("saved = obj.plot_umap(cell_type_column='group', show=True) + theme()", 'show')
saved = ip.user_ns['saved']
assert saved.prepared.prepared_by == 'prepare_umap'
assert '_sctidy_shown_codes' not in vars(saved)
saved.custom = 'kept'
restored = deepcopy(saved)
assert restored.custom == 'kept' and restored.prepared.keys() == saved.prepared.keys()
assert '_sctidy_shown_codes' not in repr(saved)
check('saved + theme()', 'auto')
# Manual colour palettes contain local functions. Use a pickleable ggplot to
# isolate the display guard from plotnine's own serialization limitations.
from tests.core.test_figure_save_size import _public_figure
from sctidy.plotting._plotnine_compat import _plot_output_options
ip.user_ns.update(simple=_public_figure, finish=_plot_output_options(
    None, True, 'right', None, True, None, 100, add_title=False))
check('base = simple(); left = base + labs(title="L"); right = base + labs(title="R")')
check('(finish(left), right)[1]', 'show', 'auto')
check('(finish(left), base)[1]', 'show', 'auto')
check('deepcopy(finish(left)) + theme()', 'show')
check('plain = finish(simple()) + theme()', 'show')
plain = ip.user_ns['plain']
assert vars(plain).keys() == vars(_public_figure()).keys()
assert pickle.loads(pickle.dumps(plain)).data.equals(plain.data)
check('fig = heat(show=True)', 'show')
fig = ip.user_ns['fig']
assert '_sctidy_shown_codes' not in vars(fig)
restored = pickle.loads(pickle.dumps(fig))
assert restored.data.equals(fig.data)
assert len(restored.draw(show=False).axes) == len(fig.draw(show=False).axes) >= 1
plt.close('all')

# Stub only the optional velocity backends, still returning real Matplotlib axes.
from types import SimpleNamespace
from unittest.mock import patch
cells.layers['velocity'] = cells.X.copy()
cells.uns['velocity_graph'] = np.eye(cells.n_obs)
cells.obs['velocity_pseudotime'] = cells.obs['velocity_confidence'] = 0.
def panels(data, *, ncols, show, **kw):
    assert not show
    return plt.subplots(1, ncols)[1]
sc = SimpleNamespace(pl=SimpleNamespace(umap=panels))
scv = SimpleNamespace(pl=SimpleNamespace(velocity_embedding_stream=lambda data, **kw: kw['ax']))
with patch.dict(sys.modules, scanpy=sc, scvelo=scv):
    velocity = 'obj.plot_velocity_result(method="scvelo", annotation_column="group"'
    check(velocity + ', show=True)', 'show', 'auto')  # mixed Figure and Axes mapping
    check(velocity + ', show=True)["embedding"]', 'show')
    check(velocity + ', show=True)["stream"].figure', 'show')
    check(velocity + ', show=False)["embedding"]', 'auto')
    check('obj.plot_rna_velocity(color="group", show=True).figure', 'show')
    check('obj.plot_rna_velocity(color=["group", "velocity_confidence"], show=True)["group"].figure', 'show')
    check('obj.plot_rna_velocity(color="group", show=False).figure', 'auto')

"""
    path = tmp_path / 'umap.png'
    done = subprocess.run([sys.executable, '-B', '-c', code, str(path)],
                          cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert path.stat().st_size > 0
