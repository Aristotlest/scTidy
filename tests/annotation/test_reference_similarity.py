import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle

from sctidy.annotation.reference_similarity import plot_reference_similarity


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


@pytest.fixture
def table():
    return pd.DataFrame([[0.62, -0.13, 0.20], [0.10, 0.31, 0.75]],
                        index=['T', 'B'], columns=['r1', 'r2', 'r3'])


def draw(table, **kwargs):
    fig = plot_reference_similarity(table, show=False, **kwargs)
    ax = next(a for a in fig.axes if a.get_label() == 'reference_similarity')
    return fig, ax


def boxes(ax):
    return [(int(p.get_y()), int(p.get_x())) for p in ax.patches if isinstance(p, Rectangle)]


def texts(ax):
    return [t.get_text() for t in ax.texts]


def ticks(ax):
    return ([t.get_text() for t in ax.get_yticklabels()], [t.get_text() for t in ax.get_xticklabels()])


def test_look(table):
    fig, ax = draw(table)
    mesh = ax.collections[0]
    assert mesh.get_clim() == pytest.approx((-0.8, 0.8))
    assert mesh.get_cmap().name == 'RdBu_r'
    assert mesh.get_linewidth()[0] == pytest.approx(0.3)
    assert texts(ax) == ['0.62', '-0.13', '0.20', '0.10', '0.31', '0.75']
    assert {t.get_fontsize() for t in ax.texts} == {7}
    assert {(t.get_rotation(), t.get_fontsize()) for t in ax.get_xticklabels()} == {(90, 8)}
    assert {t.get_fontsize() for t in ax.get_yticklabels()} == {9}
    assert ax.yaxis_inverted()
    bar = next(a for a in fig.axes if a.get_label() == '<colorbar>')
    assert bar.get_ylabel() == 'Similarity'


@pytest.mark.parametrize('values, limit', [([[-0.72, 0.31]], 0.8), ([[0.21, 0.55]], 0.6),
                                           ([[-3.14, 2.0]], 3.2)])
def test_limits_are_symmetric_and_not_capped(values, limit):
    _, ax = draw(pd.DataFrame(values, index=['q'], columns=['a', 'b']))
    assert ax.collections[0].get_clim() == pytest.approx((-limit, limit))


def test_default_size():
    fig, _ = draw(pd.DataFrame(np.zeros((10, 43))), annotate=False)
    assert fig.get_size_inches() == pytest.approx([22, 6.8], abs=0.1)


def test_best_match_box(table):
    _, ax = draw(table)
    assert boxes(ax) == [(0, 0), (1, 2)]
    assert ax.patches[0].get_linewidth() == pytest.approx(1.8)
    assert ax.patches[0].get_edgecolor() == to_rgba('black')
    _, ax = draw(table, highlight_best=False)
    assert boxes(ax) == []


def test_orders_select_and_best_uses_displayed_columns(table):
    _, ax = draw(table, query_order=['B', 'T'], reference_order=['r2', 'r1'])
    assert ticks(ax) == (['B', 'T'], ['r2', 'r1'])
    assert texts(ax) == ['0.31', '0.10', '-0.13', '0.62']
    assert boxes(ax) == [(0, 0), (1, 1)]


def test_nan(table):
    table.loc['T', 'r1'] = np.nan
    table.loc['B'] = np.nan
    fig, ax = draw(table)
    assert texts(ax) == ['-0.13', '0.20']
    assert boxes(ax) == [(0, 2)]
    fig.canvas.draw()
    colours = ax.collections[0].get_facecolors().reshape(-1, 4)
    assert colours[0] == pytest.approx(to_rgba('lightgrey'))


def test_nullable_missing_value():
    _, ax = draw(pd.DataFrame({'a': pd.array([0.5, None], dtype='Float64'), 'b': [1, 2]}))
    assert texts(ax) == ['0.50', '1.00', '2.00']


@pytest.mark.parametrize('value', [0.0, np.nan])
def test_no_range_still_draws(value):
    fig, ax = draw(pd.DataFrame(np.full((2, 3), value)))
    fig.canvas.draw()
    low, high = ax.collections[0].get_clim()
    assert low == -high < 0


@pytest.mark.parametrize('position', ['left', 'right', 'top', 'bottom', 'none'])
def test_legend_position(table, position):
    fig, _ = draw(table, legend_position=position, title='Heading')
    fig.canvas.draw()
    assert len(fig.axes) == (1 if position == 'none' else 2)
    assert fig.get_suptitle() == 'Heading'


@pytest.mark.parametrize('suffix', ['png', 'pdf'])
def test_save(table, tmp_path, suffix):
    path = tmp_path / f'similarity.{suffix}'
    draw(table, save=path, dpi=50)
    assert path.stat().st_size > 0


def test_input_is_not_modified(table):
    table.loc['T', 'r2'] = np.nan
    before = table.copy(deep=True)
    draw(table, query_order=['B', 'T'], reference_order=['r3', 'r2'])
    pd.testing.assert_frame_equal(table, before)


@pytest.mark.parametrize('bad, message', [
    (pd.DataFrame(), 'empty'),
    (pd.DataFrame(index=['a']), 'empty'),
    (pd.DataFrame([[1.0], [2.0]], index=['a', 'a']), 'duplicate'),
    (pd.DataFrame([[1.0, 2.0]], columns=['a', 'a']), 'duplicate'),
    (pd.DataFrame({'a': ['x']}), 'non-numeric'),
    (pd.DataFrame({'a': [True]}), 'non-numeric'),
    (pd.DataFrame({'a': [np.inf]}), 'infinite'),
    (pd.DataFrame({'a': [-np.inf]}), 'infinite'),
    (np.ones((2, 2)), 'DataFrame'),
])
def test_bad_tables(bad, message):
    with pytest.raises(ValueError, match=message):
        plot_reference_similarity(bad, show=False)


@pytest.mark.parametrize('argument, name', [('query_order', 'T'), ('reference_order', 'r1')])
def test_bad_orders(table, argument, name):
    for order, message in (([name, 'missing'], 'unknown'), ([name, name], 'duplicate'),
                           ([], 'empty'), (name, 'sequence')):
        with pytest.raises(ValueError, match=message):
            plot_reference_similarity(table, show=False, **{argument: order})


@pytest.mark.parametrize('argument', ['highlight_best', 'annotate'])
def test_flags_must_be_bool(table, argument):
    with pytest.raises(ValueError, match=argument):
        plot_reference_similarity(table, show=False, **{argument: 'yes'})
