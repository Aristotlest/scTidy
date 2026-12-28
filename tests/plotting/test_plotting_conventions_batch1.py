"""Matplotlib display, export and validation on synthetic inputs."""
from functools import partial
from unittest.mock import Mock

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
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
        assert isinstance(result, ggplot if kind == 'heat' else Axes)
    for key, item in (result.items() if kind == 'rank' else [(None, result)]):
        if kind == 'heat':
            assert item.labels.title == 'test'
            fig = item.draw()
        else:
            fig = item if isinstance(item, Figure) else item.figure
            assert (fig.get_suptitle() if item is fig else item.get_title()) == 'test'
        assert tuple(fig.get_size_inches()) == (8, 4)
        assert len(fig.axes) == (3 if key else 1)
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
    if isinstance(result, Axes):
        with pytest.raises(ValueError):
            plot(ax=result, save=path)
        assert plt.get_fignums() == before


def test_colors():
    a = mocked_fate()
    embed = partial(plot_embedding, a, color='group', show=False)
    for value in [{'x': 'red'}, ['red', 'blue', 'black']]:
        ax = embed(color_values=value, legend_position='left')
        np.testing.assert_equal(ax.collections[0].get_facecolors()[0, :3], [1, 0, 0])
        assert not ax.get_legend().get_frame_on()
    feature = partial(plot_feature, a, source='X', feature='0', show=False)
    ax = feature(cmap='plasma', expression_colors=['red', 'blue'],
                 expression_range=(-1, 0), legend_position='bottom')
    artist = ax.collections[0]
    assert artist.get_clim() == (-1, 0) and artist.norm(1) == 1
    assert artist.cmap(0.) == (1, 0, 0, 1)
    assert artist.colorbar.orientation == 'horizontal'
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
