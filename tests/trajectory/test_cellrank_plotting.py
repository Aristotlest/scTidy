"""Synthetic tests for plot_cellrank_result (port of py_scripts run_cellrank.py).

The py_scripts function is loaded from its path as a behavioural oracle on the
same synthetic memberships/fate probabilities; it needs scVelo to import.
"""
from tests import _paths
import importlib.util
from copy import deepcopy
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.text import Text
from plotnine import element_text, ggplot, theme
from plotnine.composition import Compose, plot_spacer
from scipy import sparse

from sctidy.trajectory.cellrank_analysis import plot_cellrank_result, run_cellrank_fate
from sctidy.core.tidy_object import sctidy_object

PY_SCRIPTS = Path(_paths.setting('SCTIDY_PY_SCRIPTS') or _paths.MISSING_DIR)
STATES = {'A': ['end_A'], 'B': ['end_B'], 'C': ['end_C1', 'end_C2']}


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def mocked_fate():
    """Hand-built run_cellrank_fate-shaped output; no CellRank backend needed."""
    names = ['start', 'mid', 'end_A', 'end_B', 'end_C1', 'end_C2']
    a = ad.AnnData(np.ones((6, 2)), obs=pd.DataFrame({'group': list('xxyyzz')}, index=names))
    a.obsm['X_umap'] = np.array([[0., 0.], [1., .5], [2., 1.], [2., -1.], [3., 0.], [3., .3]])
    fate = pd.DataFrame([[.2, .3, .5], [.1, .6, .3], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]],
                        index=a.obs_names.copy(), columns=list(STATES))
    a.obsm['cellrank_fate_probabilities'] = fate
    terminal = pd.DataFrame([(k, c) for k, cells in STATES.items() for c in cells],
                            columns=['terminal_state', 'cell_id'])
    a.uns['sctidy'] = {'schema_version': '1.0', 'analyses': {'cellrank_fate': {'terminal_states': terminal}}}
    return a


def panels_of(item):
    """The panels of a returned composition, without the blank cells of the last row."""
    if isinstance(item, ggplot):
        return [] if isinstance(item, plot_spacer) else [item]
    return [panel for child in item for panel in panels_of(child)]


def plot_data(item):
    return [(p.data[['x', 'y']].to_numpy(), p.data['value'].to_numpy()) for p in panels_of(item)]


def drawn(item):
    figure = deepcopy(item).draw(show=False)
    figure.canvas.draw()
    return figure


def scatter_data(figure):
    """Drawn offsets, areas and RGBA colours of each panel of a Matplotlib figure."""
    return [(np.asarray(c.get_offsets()), c.get_sizes(), c.get_facecolors())
            for axis in figure.axes for c in axis.collections if isinstance(c, PathCollection)]


def test_plot_matches_oracle_without_mutation(tmp_path, monkeypatch):
    a = mocked_fate()
    before = a.copy()
    monkeypatch.chdir(tmp_path)
    ours = plot_cellrank_result(a)
    assert list(ours) == ['terminal_states', 'fate_probabilities']
    assert all(isinstance(f, Compose) for f in ours.values())
    assert os.listdir(tmp_path) == []
    pd.testing.assert_frame_equal(a.obsm['cellrank_fate_probabilities'], before.obsm['cellrank_fate_probabilities'])
    assert sorted(a.obsm) == sorted(before.obsm) and sorted(a.uns) == sorted(before.uns)
    for key, name in (('terminal_states', 'terminal state'), ('fate_probabilities', 'fate probability')):
        assert [p.labels.title for p in panels_of(ours[key])] == [f'{name}: {s}' for s in 'ABC']
        assert all((p.labels.x, p.labels.y) == ('umap_1', 'umap_2') for p in panels_of(ours[key]))
    data = plot_data(ours['terminal_states'])
    np.testing.assert_array_equal(np.column_stack([d[1] for d in data]),
                                  [[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]])
    np.testing.assert_array_equal(np.column_stack([d[1] for d in plot_data(ours['fate_probabilities'])]),
                                  a.obsm['cellrank_fate_probabilities'].to_numpy())
    # Drawn as before: 3 square points, no outline, viridis with the limits of each panel.
    for item in ours.values():
        for (offsets, sizes, colors), (xy, values) in zip(scatter_data(drawn(item)), plot_data(item), strict=True):
            np.testing.assert_allclose(offsets, xy)
            np.testing.assert_allclose(sizes, 3)
            np.testing.assert_allclose(colors, plt.cm.viridis(plt.Normalize()(values)), atol=1 / 255)
    pytest.importorskip('scvelo', reason='py_scripts run_cellrank oracle imports scVelo')
    if not (PY_SCRIPTS / 'run_cellrank.py').is_file():
        pytest.skip('external py_scripts run_cellrank.py oracle not available (set SCTIDY_PY_SCRIPTS)')
    # Oracle: native-style obsm arrays in the py_scripts result layout.
    native = a.copy()
    native.obsm['term_states_fwd_memberships'] = np.column_stack([d[1] for d in data])
    native.obsm['lineages_fwd'] = a.obsm['cellrank_fate_probabilities'].to_numpy()
    del native.obsm['cellrank_fate_probabilities']
    del native.uns['sctidy']
    target = tmp_path / 'oracle' / 'results' / 'sample1' / 'cellrank_result' / 'scvelo' / 'cellrank_result.h5ad'
    target.parent.mkdir(parents=True)
    native.write_h5ad(target)
    existing = set(plt.get_fignums())
    old_flag, old_path, modules = sys.dont_write_bytecode, list(sys.path), set(sys.modules)
    sys.dont_write_bytecode = True
    sys.path.append(str(PY_SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location('run_cellrank', PY_SCRIPTS / 'run_cellrank.py')
        oracle = importlib.util.module_from_spec(spec)
        sys.modules['run_cellrank'] = oracle
        spec.loader.exec_module(oracle)
        oracle.plot_cellrank_result('scvelo', seurat_input='sample1.rds', annotation_column='group',
                                    work_dir=tmp_path / 'oracle', figure_width=6, figure_height=3,
                                    fate_figure_width=7, fate_figure_height=4)
    finally:
        for name in set(sys.modules) - modules:
            sys.modules.pop(name, None)
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_flag
    theirs = [plt.figure(n) for n in plt.get_fignums() if n not in existing]
    assert len(theirs) == 2
    for mine, other in zip(ours.values(), theirs, strict=True):
        mine = drawn(mine + theme(figure_size=tuple(other.get_size_inches())))
        assert tuple(mine.get_size_inches()) == tuple(other.get_size_inches())
        other.canvas.draw()    # maps the scalar values to colours
        for (o1, s1, c1), (o2, s2, c2) in zip(scatter_data(mine), scatter_data(other), strict=True):
            np.testing.assert_allclose(o1, o2)
            np.testing.assert_allclose(s1, np.broadcast_to(s2, s1.shape))
            np.testing.assert_allclose(c1, c2, atol=1 / 255)


def fate_with_states(n):
    """``n`` terminal states on n + 2 cells."""
    names, states = [f'c{i}' for i in range(n + 2)], [f's{i}' for i in range(n)]
    a = ad.AnnData(np.ones((n + 2, 2)), obs=pd.DataFrame(index=names))
    a.obsm['X_umap'] = np.random.default_rng(0).normal(size=(n + 2, 2))
    fate = np.vstack([np.eye(n), np.random.default_rng(1).dirichlet(np.ones(n), 2)])
    a.obsm['cellrank_fate_probabilities'] = pd.DataFrame(fate, index=names, columns=states)
    a.uns['sctidy'] = {'schema_version': '1.0', 'analyses': {'cellrank_fate': {
        'terminal_states': pd.DataFrame(dict(terminal_state=states, cell_id=names[:n]))}}}
    return a


@pytest.mark.parametrize('n', [1, 2, 3, 4, 7])
def test_grid_layout(n):
    for item in plot_cellrank_result(fate_with_states(n), show=False).values():
        columns = min(3, n)
        rows = [list(row) for row in item]
        assert [len(row) for row in rows] == [columns] * -(-n // columns)
        cells = [cell for row in rows for cell in row]
        assert [isinstance(c, plot_spacer) for c in cells] == [i >= n for i in range(len(cells))]
        figure = drawn(item)
        assert tuple(figure.get_size_inches()) == (10.0, 8.0)
        panels = [ax for ax in figure.axes if ax.collections]
        assert len(panels) == n
        boxes = [ax.get_position() for ax in panels]
        # Reading order, with aligned rows and columns.
        for i, box in enumerate(boxes):
            assert box.x0 == pytest.approx(boxes[i % columns].x0)
            assert box.y0 == pytest.approx(boxes[i - i % columns].y0)
        assert all(boxes[i].x1 < boxes[i + 1].x0 for i in range(n - 1) if (i + 1) % columns)
        assert all(boxes[i].y0 > boxes[i + columns].y1 for i in range(n - columns))
        # Blank cells have no visible axis text or ticks.
        for ax in figure.axes:
            if not ax.collections:
                assert not ax.get_xticklabels() and not ax.get_yticklabels()


def test_constant_panel_uses_the_former_colour():
    # One terminal state: all fates are 1, which Matplotlib's colorbar centred in the colour map.
    item = plot_cellrank_result(fate_with_states(1), show=False)['fate_probabilities']
    (_, _, colors), = scatter_data(drawn(item))
    np.testing.assert_allclose(colors, np.tile(plt.cm.viridis(.5), (3, 1)), atol=2 / 255)


def test_titles_themes_and_wrapper():
    a = mocked_fate()
    items = plot_cellrank_result(a, show=False, title={'fate_probabilities': 'Fates'})
    assert [drawn(item).get_suptitle() for item in items.values()] == ['', 'Fates']
    for item in items.values():
        assert tuple(drawn(item + theme(figure_size=(10, 10))).get_size_inches()) == (10, 10)
        styled = item & theme(plot_title=element_text(size=5))
        assert {p.theme.getp(('plot_title', 'size')) for p in panels_of(styled)} == {5}
    wrapped = sctidy_object(a).plot_cellrank_result()
    assert set(wrapped) == {'terminal_states', 'fate_probabilities'}
    assert not hasattr(sctidy_object, 'PlotCellRankResult')


def test_save_errors(tmp_path):
    (tmp_path / 'file').write_text('x')
    for save in (tmp_path / 'file', tmp_path / 'out.png'):
        with pytest.raises(ValueError, match='save requires a directory'):
            plot_cellrank_result(mocked_fate(), save=save)
    target = tmp_path / 'new' / 'nested'
    plot_cellrank_result(mocked_fate(), show=False, save=target, dpi=30)
    assert sorted(os.listdir(target)) == ['fate_probabilities.png', 'terminal_states.png']


def broken(kind):
    a = mocked_fate()
    if kind == 'no_umap':
        del a.obsm['X_umap']
    elif kind == 'umap_3d':
        a.obsm['X_umap'] = np.ones((6, 3))
    elif kind == 'umap_nan':
        a.obsm['X_umap'][0, 0] = np.nan
    elif kind == 'no_fate':
        del a.obsm['cellrank_fate_probabilities']
    elif kind == 'no_record':
        del a.uns['sctidy']
    elif kind == 'fate_nan':
        a.obsm['cellrank_fate_probabilities'].iloc[0, 0] = np.nan
    elif kind == 'state_mismatch':
        a.uns['sctidy']['analyses']['cellrank_fate']['terminal_states'].loc[0, 'terminal_state'] = 'Z'
    elif kind == 'unknown_barcode':
        a.uns['sctidy']['analyses']['cellrank_fate']['terminal_states'].loc[0, 'cell_id'] = 'ghost'
    return a


@pytest.mark.parametrize('kind', ['no_umap', 'umap_3d', 'umap_nan', 'no_fate', 'no_record',
                                  'fate_nan', 'state_mismatch', 'unknown_barcode'])
def test_invalid_inputs(kind):
    with pytest.raises(ValueError):
        plot_cellrank_result(broken(kind))
    assert plt.get_fignums() == []


@pytest.mark.parametrize('size', [(6, 4), (12, 9)])
def test_post_hoc_resize_relayouts(size):
    for item in plot_cellrank_result(mocked_fate(), title='heading').values():
        figure = drawn(item + theme(figure_size=size))
        assert tuple(figure.get_size_inches()) == size
        renderer = figure.canvas.get_renderer()
        canvas = figure.bbox
        texts = [text for text in figure.findobj(Text) if text.get_visible() and text.get_text()]
        assert {'heading', 'umap_1', 'umap_2'} <= {text.get_text() for text in texts}
        for text in texts:
            if text.get_text() in ('heading', 'umap_1', 'umap_2') or ': ' in text.get_text():
                box = text.get_window_extent(renderer)
                assert canvas.x0 <= box.x0 and box.x1 <= canvas.x1
                assert canvas.y0 <= box.y0 and box.y1 <= canvas.y1


@pytest.mark.parametrize('kwargs', [{'figure_width': 6}, {'fate_figure_height': 4},
                                    {'figure_size': (6, 4)}, {'fate_figure_size': (6, 4)}])
def test_removed_size_parameters(kwargs):
    with pytest.raises(TypeError):
        plot_cellrank_result(mocked_fate(), **kwargs)
    with pytest.raises(TypeError):
        sctidy_object(mocked_fate()).plot_cellrank_result(**kwargs)
    assert plt.get_fignums() == []


def test_real_fate_output_roundtrip(tmp_path):
    if importlib.util.find_spec('cellrank') is None:
        pytest.skip('optional CellRank backend is not installed')
    a = ad.AnnData(np.ones((4, 2)), obs=pd.DataFrame(index=['start', 'mid', 'end_A', 'end_B']))
    a.obsp['cellrank_transition'] = sparse.csr_matrix([[.2, .3, .1, .4], [0, .5, .4, .1], [0, 0, 1, 0], [0, 0, 0, 1]])
    a.obsm['X_umap'] = np.array([[0., 0.], [1., 0.], [2., 1.], [2., -1.]])
    out = run_cellrank_fate(a, terminal_states={'A': ['end_A'], 'B': ['end_B']})
    out.write_h5ad(tmp_path / 'fate.h5ad')
    figures = plot_cellrank_result(ad.read_h5ad(tmp_path / 'fate.h5ad'))
    data = plot_data(figures['fate_probabilities'])
    np.testing.assert_allclose(np.column_stack([d[1] for d in data]),
                               [[.425, .575], [.8, .2], [1, 0], [0, 1]], atol=1e-10)
