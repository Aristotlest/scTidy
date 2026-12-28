"""Synthetic tests for CellPhoneDB tidy/plot helpers ported from py_scripts.

py_scripts cellphonedb_process.py (stdlib/numpy/pandas/scipy only) is loaded
from its path as the behavioural oracle on the same synthetic native tables.
"""
from tests import _paths
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from plotnine import ggplot

from sctidy.communication.cellphonedb import plot_cellphonedb_interactions, tidy_cellphonedb_interactions

ORACLE_PATH = Path(_paths.setting('SCTIDY_PY_SCRIPTS') or _paths.MISSING_DIR) / 'cellphonedb_process.py'


@pytest.fixture(scope='module')
def oracle():
    if not ORACLE_PATH.is_file():
        pytest.skip('external py_scripts cellphonedb_process.py oracle not available (set SCTIDY_PY_SCRIPTS)')
    flag = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location('pyscripts_cellphonedb_process', ORACLE_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = flag
    return module


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def significant_means():
    """CPDB 5-shaped wide table: annotations, numeric rank, then cell|cell columns."""
    pairs = ['TGFB1_TGFBR1', 'CXCL12_CXCR4', 'WNT5A_FZD5', 'IL6_IL6R', 'VEGFA_KDR']
    frame = pd.DataFrame({
        'id_cp_interaction': [f'CPI-{i}' for i in range(5)],
        'interacting_pair': pairs,
        'partner_a': [f'simple:{p.split("_")[0]}' for p in pairs],
        'partner_b': [f'simple:{p.split("_")[1]}' for p in pairs],
        'secreted': [True, True, False, True, True],
        'directionality': ['Ligand-Receptor'] * 5,
        'classification': ['Signaling by X'] * 5,
        'rank': [0.25, 0.5, 0.0, 0.75, 0.25],
        'A|A': [np.nan, 1.2, np.nan, 0.0, np.nan],
        'A|B': [0.8, np.nan, np.nan, 2.4, 0.3],
        'B|A': [np.nan, np.nan, np.nan, np.nan, 0.9],
        'B|B': [3.1, 0.5, np.nan, np.nan, 0.3],
    })
    return frame


def test_tidy_matches_oracle_and_does_not_mutate(oracle):
    wide = significant_means()
    before = wide.copy()
    ours = tidy_cellphonedb_interactions(wide)
    theirs = oracle.tidy_significant_interactions(wide.copy())
    pd.testing.assert_frame_equal(ours, theirs)
    pd.testing.assert_frame_equal(wide, before)
    assert list(ours.columns) == [*before.columns[:8], 'cell_pair', 'means']
    # Melt order is cell-pair major; NaN and zero means are dropped.
    assert list(zip(ours['cell_pair'], ours['interacting_pair'])) == [
        ('A|A', 'CXCL12_CXCR4'), ('A|B', 'TGFB1_TGFBR1'), ('A|B', 'IL6_IL6R'),
        ('A|B', 'VEGFA_KDR'), ('B|A', 'VEGFA_KDR'), ('B|B', 'TGFB1_TGFBR1'),
        ('B|B', 'CXCL12_CXCR4'), ('B|B', 'VEGFA_KDR')]
    assert ours.index.equals(pd.RangeIndex(len(ours)))


@pytest.mark.parametrize('variant', ['index', 'unnamed_index', 'strings', 'separator'])
def test_tidy_variants_match_oracle(oracle, variant):
    wide = significant_means()
    separator = '|'
    if variant == 'index':
        wide = wide.set_index('interacting_pair')
    elif variant == 'unnamed_index':
        wide = wide.set_index('interacting_pair')
        wide.index.name = None
    elif variant == 'strings':
        wide['A|B'] = wide['A|B'].astype(object)
        wide.loc[1, 'A|B'] = 'n/a'
    else:
        separator = '::'
        wide = wide.rename(columns=lambda c: c.replace('|', '::'))
    ours = tidy_cellphonedb_interactions(wide, separator=separator)
    theirs = oracle.tidy_significant_interactions(wide.copy(), separator=separator)
    pd.testing.assert_frame_equal(ours, theirs)
    assert 'interacting_pair' in ours.columns


@pytest.mark.parametrize('value,kwargs,error', [
    (np.ones((2, 2)), {}, TypeError),
    (pd.DataFrame({'x': [1]}), {}, ValueError),
    (pd.DataFrame({'interacting_pair': ['a'], 'value': [1]}), {}, ValueError),
    (pd.DataFrame({'interacting_pair': ['a'], 'A|B': [1]}), {'separator': ''}, ValueError),
    (pd.DataFrame({'interacting_pair': ['a'], 'means': [1], 'A|B': [1]}), {}, ValueError),
])
def test_tidy_validation(value, kwargs, error):
    with pytest.raises(error):
        tidy_cellphonedb_interactions(value, **kwargs)


def bars(axis):
    labels = [t.get_text() for t in axis.get_yticklabels()]
    widths = [p.get_width() for p in axis.patches]
    return labels, widths


def ggplot_bars(figure):
    """Labels and bar lengths of a drawn horizontal ggplot, bottom to top."""
    axis, = figure.axes
    labels = [t.get_text() for t in axis.get_yticklabels()]
    boxes = sorted((path.get_extents() for item in axis.collections for path in item.get_paths()),
                   key=lambda box: box.y0)
    np.testing.assert_allclose([box.x0 for box in boxes], 0, atol=1e-12)
    np.testing.assert_allclose([(box.y0 + box.y1) / 2 for box in boxes], axis.get_yticks())
    return labels, [box.width for box in boxes]


@pytest.mark.parametrize('top_n', [1, 3, 20])
def test_plot_matches_oracle(oracle, tmp_path, monkeypatch, top_n):
    monkeypatch.chdir(tmp_path)
    tidy = tidy_cellphonedb_interactions(significant_means())
    before = tidy.copy()
    ours = plot_cellphonedb_interactions(tidy, top_n=top_n)
    assert isinstance(ours, ggplot) and plt.get_fignums() == []
    assert os.listdir(tmp_path) == []
    pd.testing.assert_frame_equal(tidy, before)
    figure, theirs = oracle.plot_cpdb_interactions(tidy.copy(), top_n=top_n)
    drawn = ours.draw(show=False)
    labels, widths = ggplot_bars(drawn)
    assert labels == bars(theirs)[0]
    np.testing.assert_allclose(widths, bars(theirs)[1], rtol=1e-12)
    assert tuple(drawn.get_size_inches()) == tuple(figure.get_size_inches())
    assert (ours.labels.title, ours.labels.x, ours.labels.y) == (
        theirs.get_title(), theirs.get_xlabel(), theirs.get_ylabel())
    assert labels[-1] == 'TGFB1_TGFBR1' and widths[-1] == pytest.approx(3.1)


def test_plot_on_existing_axes():
    _, axis = plt.subplots()
    tidy = tidy_cellphonedb_interactions(significant_means())
    assert plot_cellphonedb_interactions(tidy, top_n=np.int64(2), ax=axis) is axis
    assert len(plt.get_fignums()) == 1
    labels, widths = ggplot_bars(
        plot_cellphonedb_interactions(tidy, top_n=2, show=False).draw(show=False))
    assert labels == bars(axis)[0]
    np.testing.assert_allclose(widths, bars(axis)[1], rtol=1e-12)


def test_ggplot_bars_rank_by_maximum_without_oracle():
    table = pd.DataFrame({'interacting_pair': ['low', 'top', 'mid', 'top', 'low', 'cut'],
                          'cell_pair': list('ABCDEF'),
                          'means': [.5, 1., 2., 3., .7, .1]})
    plot = plot_cellphonedb_interactions(table, top_n=3, show=False)
    assert isinstance(plot, ggplot) and plt.get_fignums() == []
    assert (plot.labels.title, plot.labels.x, plot.labels.y) == (
        'Top significant CellPhoneDB interactions',
        'Maximum significant mean across cell-type pairs', 'Ligand-receptor pair')
    labels, widths = ggplot_bars(plot.draw(show=False))
    assert labels == ['low', 'mid', 'top']      # bottom to top
    np.testing.assert_allclose(widths, [.7, 2., 3.])
    # Drawing the same object again must not swap the axis titles.
    for _ in range(2):
        plot.draw(show=False)
        assert plot.theme.targets.axis_title_x.get_text() == plot.labels.x == (
            'Maximum significant mean across cell-type pairs')
        assert plot.theme.targets.axis_title_y.get_text() == plot.labels.y == 'Ligand-receptor pair'
    many = pd.DataFrame({'interacting_pair': [f'p{i}' for i in range(20)], 'cell_pair': 'A|B',
                         'means': np.arange(1., 21.)})
    for count, height in [(1, 3), (20, 7)]:
        size = plot_cellphonedb_interactions(many, top_n=count, show=False).draw(
            show=False).get_size_inches()
        np.testing.assert_allclose(size, (9, height))


@pytest.mark.parametrize('value,kwargs,error', [
    ([1], {}, TypeError),
    (pd.DataFrame({'interacting_pair': ['a'], 'means': [1.0]}), {}, ValueError),
    (pd.DataFrame({'interacting_pair': ['a'], 'cell_pair': ['A|B'], 'means': [np.nan]}), {}, ValueError),
    (pd.DataFrame({'interacting_pair': ['a'], 'cell_pair': ['A|B'], 'means': [1.0]}), {'top_n': 0}, ValueError),
    (pd.DataFrame({'interacting_pair': ['a'], 'cell_pair': ['A|B'], 'means': [1.0]}), {'top_n': True}, ValueError),
    (pd.DataFrame({'interacting_pair': ['a'], 'cell_pair': ['A|B'], 'means': [1.0]}), {'top_n': 2.0}, ValueError),
    (pd.DataFrame({'interacting_pair': ['a'], 'cell_pair': ['A|B'], 'means': [1.0]}), {'ax': 'axis'}, TypeError),
])
def test_plot_validation_creates_no_figure(value, kwargs, error):
    with pytest.raises(error):
        plot_cellphonedb_interactions(value, **kwargs)
    assert plt.get_fignums() == []
