"""Matplotlib display, export and validation on synthetic inputs."""
from functools import partial
from unittest.mock import Mock

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from PIL import Image
from plotnine import ggplot

from sctidy.annotation.annotated_heatmap import plot_annotated_heatmap
from sctidy.communication.cellphonedb import plot_cellphonedb_interactions
from sctidy.plotting.visualization import plot_embedding, plot_feature
from sctidy.trajectory.cellrank_analysis import plot_cellrank_result
from tests.trajectory.test_cellrank_plotting import mocked_fate


@pytest.fixture(autouse=True)
def cleanup():
    yield
    plt.close('all')


@pytest.mark.parametrize('kind', ['embedding', 'feature', 'rank', 'heat', 'bars'])
def test_options(kind, tmp_path, monkeypatch):
    a = mocked_fate()
    table = pd.DataFrame(dict(interacting_pair=['A'], cell_pair=['B'], means=[1.]))
    old = a.copy()
    original = table.copy()
    plot = {
        'embedding': partial(plot_embedding, a, color='group'),
        'feature': partial(plot_feature, a, source='X', feature='0'),
        'rank': partial(plot_cellrank_result, a),
        'heat': partial(plot_annotated_heatmap, a, source='X', features=['0'], sort_by='group'),
        'bars': partial(plot_cellphonedb_interactions, table),
    }[kind]
    rc = dict(mpl.rcParams)
    show = Mock()
    monkeypatch.setattr(plt, 'show', show)
    path = tmp_path / ('rank' if kind == 'rank' else 'out.png')
    result = plot(title='test', axis_labels=False, figsize=(8, 4),
                  legend_position='none', save=path, dpi=80)
    show.assert_called_once_with()
    if kind == 'rank':
        assert set(result) == {'terminal_states', 'fate_probabilities'}
    else:
        assert isinstance(result, ggplot)
    for key, item in (result.items() if kind == 'rank' else [(None, result)]):
        if isinstance(item, ggplot):
            assert item.labels.title == 'test'
            fig = item.draw(show=False)
        else:
            fig = item if isinstance(item, Figure) else item.figure
            assert (fig.get_suptitle() if item is fig else item.get_title()) == 'test'
        assert tuple(fig.get_size_inches()) == (8, 4)
        assert len(fig.axes) == (3 if key else 1)
        if isinstance(item, ggplot):
            from matplotlib.offsetbox import AnchoredOffsetbox
            assert not any(isinstance(child, AnchoredOffsetbox) for child in fig.get_children())
        for ax in fig.axes:
            assert not ax.get_legend() and not ax.get_xticklabels() and not ax.get_yticklabels()
        with Image.open(path / (key + '.png') if key else path) as im:
            im.load()
            assert im.format == 'PNG' and im.info['dpi'][0] == pytest.approx(80, abs=.1)
    plot(show=False, legend_position='top')
    show.assert_called_once_with()
    assert dict(mpl.rcParams) == rc
    np.testing.assert_equal(old.X, a.X)
    pd.testing.assert_frame_equal(a.obs, old.obs)
    pd.testing.assert_frame_equal(table, original)
    before = plt.get_fignums()
    for options in [dict(dpi=True), dict(dpi=np.inf), dict(figsize=(0, 2)),
                    dict(figsize=(2, np.nan)), dict(show=1), dict(axis_labels=0),
                    dict(title={'bad': 'x'}), dict(title=8), dict(legend_position='bad'),
                    dict(save=''), dict(save=tmp_path / 'a.bad')]:
        with pytest.raises(ValueError):
            plot(**options)
        assert plt.get_fignums() == before
    monkeypatch.setattr(Figure, 'savefig', Mock(side_effect=OSError))
    with pytest.raises(ValueError):
        plot(save=path)
    assert plt.get_fignums() == before
    if kind == 'bars':
        _, axis = plt.subplots()
        before = plt.get_fignums()
        with pytest.raises(ValueError):
            plot(ax=axis, save=path)
        assert plt.get_fignums() == before


def test_bars_on_axes(tmp_path, monkeypatch):
    table = pd.DataFrame(dict(interacting_pair=['A'], cell_pair=['B'], means=[1.]))
    show = Mock()
    monkeypatch.setattr(plt, 'show', show)
    _, axis = plt.subplots()
    path = tmp_path / 'out.png'
    result = plot_cellphonedb_interactions(
        table, ax=axis, title='test', axis_labels=False, figsize=(8, 4), save=path, dpi=80)
    show.assert_called_once_with()
    assert result is axis and axis.get_title() == 'test'
    assert tuple(axis.figure.get_size_inches()) == (8, 4)
    assert not axis.get_xticklabels() and not axis.get_yticklabels()
    with Image.open(path) as im:
        assert im.format == 'PNG' and im.info['dpi'][0] == pytest.approx(80, abs=.1)


@pytest.mark.parametrize('options,message', [
    (dict(dpi=True), 'dpi must be positive and finite'),
    (dict(figsize=(0, 2)), 'figsize must be a positive finite pair'),
    (dict(show=1), 'show and axis_labels must be bool'),
    (dict(title=8), 'invalid title or panel name'),
    (dict(legend_position='bad'), 'invalid legend_position'),
    (dict(save='a.bad'), 'save requires a supported image file extension'),
])
def test_bars_option_messages(options, message):
    table = pd.DataFrame(dict(interacting_pair=['A'], cell_pair=['B'], means=[1.]))
    _, axis = plt.subplots()
    for ax in (None, axis):
        with pytest.raises(ValueError) as error:
            plot_cellphonedb_interactions(table, ax=ax, **options)
        assert str(error.value) == message


def test_colors():
    a = mocked_fate()
    from matplotlib.offsetbox import AnchoredOffsetbox
    import matplotlib.text as mt
    embed = partial(plot_embedding, a, color='group', show=False)
    for value in [{'x': 'red'}, ['red', 'blue', 'black']]:
        plot = embed(color_values=value, legend_position='left')
        drawn = plot.draw(show=False)
        ax, = drawn.axes
        np.testing.assert_equal(ax.collections[0].get_facecolor()[0, :3], [1, 0, 0])
        assert plot.theme.getp('legend_position') == 'left'
        legend = [box for box in drawn.get_children() if isinstance(box, AnchoredOffsetbox)]
        assert legend
        texts = [t.get_text() for t in legend[0].findobj(mt.Text)]
        assert texts == ['group', 'x', 'y', 'z']
    feature = partial(plot_feature, a, source='X', feature='0', show=False)
    plot = feature(cmap='plasma', expression_colors=['red', 'blue'],
                   expression_range=(-1, 0), legend_position='bottom')
    drawn = plot.draw(show=False)
    ax, = drawn.axes
    scale = [s for s in plot.scales if type(s).__name__ == 'scale_color_gradientn'][0]
    assert scale.limits == (-1.0, 0.0) and plot.theme.getp('legend_position') == 'bottom'
    face = ax.collections[0].get_facecolor()[:, :3]
    assert len(face) == 6
    np.testing.assert_allclose(face, np.tile([0, 0, 1], (6, 1)), atol=1e-3)
    before = plt.get_fignums()
    for plot, options in [(embed, dict(color_values=x)) for x in
                          [1, ['red'], {'bad': 'red'}, {'x': 'invalid'}]] + [
            (embed, dict(color_values={}, palette={})),
            (feature, dict(expression_colors=['red'])),
            (feature, dict(expression_colors='unknown')),
            (feature, dict(expression_range=(2, 1))),
            (feature, dict(expression_range=(0, np.inf)))]:
        with pytest.raises(ValueError):
            plot(**options)
    assert plt.get_fignums() == before
