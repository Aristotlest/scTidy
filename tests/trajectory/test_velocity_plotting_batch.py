"""Synthetic tests for velocity plotting and batch runs ported from py_scripts.

py_scripts plot_rna_velocity.py / velocity_workflow.py are loaded from their
paths as behavioural oracles (no bytecode is written to the read-only tree).
"""
from tests import _paths
import importlib.util
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

pytest.importorskip('scvelo', reason='optional scVelo backend is not importable')
import matplotlib  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.collections import LineCollection, PathCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from sctidy.core.tidy_object import sctidy_object  # noqa: E402
from tests.trajectory.test_velocity_analysis import model_fixture, model_run  # noqa: E402
from sctidy.trajectory.velocity_analysis import (  # noqa: E402
    plot_rna_velocity,
    plot_velocity_result,
    run_velocity,
    run_velocity_batch,
)

PY_SCRIPTS = Path(_paths.setting('SCTIDY_PY_SCRIPTS') or _paths.MISSING_DIR)


@contextmanager
def oracle_modules(*names):
    """Load py_scripts modules by path; scTidy modules keep import precedence."""
    missing = [name for name in names if not (PY_SCRIPTS / f'{name}.py').is_file()]
    if missing:
        pytest.skip(f'external py_scripts oracle not available: {missing} (set SCTIDY_PY_SCRIPTS)')
    old_flag, old_path = sys.dont_write_bytecode, list(sys.path)
    before = set(sys.modules)
    sys.dont_write_bytecode = True
    sys.path.append(str(PY_SCRIPTS))
    try:
        loaded = []
        for name in names:
            spec = importlib.util.spec_from_file_location(name, PY_SCRIPTS / f'{name}.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            loaded.append(module)
        yield loaded
    finally:
        for name in set(sys.modules) - before:
            sys.modules.pop(name, None)
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_flag


@pytest.fixture(scope='module')
def result():
    import scvelo as scv
    a = model_run(model_fixture(), random_seed=7)
    a.obsm['X_umap'] = np.asarray(a.obsm['X_pca'][:, :2], dtype=float).copy()
    a.obs['cell_type'] = pd.Categorical(np.where(np.arange(a.n_obs) < 40, 'A', 'B'))
    scv.tl.velocity_confidence(a)
    scv.tl.velocity_pseudotime(a)
    for key in [k for k in a.obsm if k.startswith('velocity_')]:
        del a.obsm[key]
    return a


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def snapshot(a):
    return {'obs': a.obs.copy(), 'obsm': sorted(a.obsm), 'uns': sorted(a.uns),
            'layers': {k: (v.copy() if not sparse.issparse(v) else v.toarray()) for k, v in a.layers.items()},
            'sparse_velocity': sparse.issparse(a.layers['velocity'])}


def assert_unchanged(a, snap):
    pd.testing.assert_frame_equal(a.obs, snap['obs'])
    assert sorted(a.obsm) == snap['obsm'] and sorted(a.uns) == snap['uns']
    assert sparse.issparse(a.layers['velocity']) == snap['sparse_velocity']
    for key, value in snap['layers'].items():
        current = a.layers[key]
        np.testing.assert_array_equal(current.toarray() if sparse.issparse(current) else current, value)


def offsets(axis):
    return [np.asarray(c.get_offsets()) for c in axis.collections if isinstance(c, PathCollection)]


def segments(axis):
    return [np.concatenate([np.asarray(s) for s in c.get_segments()]) for c in axis.collections
            if isinstance(c, LineCollection) and len(c.get_segments())]


def arrows(axis):
    from matplotlib.quiver import Quiver
    return [np.column_stack([np.ravel(q.X), np.ravel(q.Y), np.ravel(q.U), np.ravel(q.V)])
            for q in axis.collections if isinstance(q, Quiver)]


def assert_same_axis(ours, theirs):
    assert ours.get_title() == theirs.get_title()
    for left, right in zip(arrows(ours), arrows(theirs), strict=True):
        np.testing.assert_allclose(left, right)
    for left, right in zip(offsets(ours), offsets(theirs), strict=True):
        np.testing.assert_allclose(left, right)
    for left, right in zip(segments(ours), segments(theirs), strict=True):
        np.testing.assert_allclose(left, right)


def panel_axes(figure):
    return [axis for axis in figure.axes if axis.get_title()]


@pytest.mark.parametrize('plot', ['stream', 'grid', 'embedding', 'umap'])
def test_plot_rna_velocity_matches_oracle_without_mutation(result, plot, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    snap = snapshot(result)
    ours = plot_rna_velocity(result, color='cell_type', plot=plot, show=False)
    assert isinstance(ours, Axes)
    assert tuple(ours.figure.get_size_inches()) == (8.0, 8.0)
    ours.figure.set_size_inches(5, 4)  # size is set by the caller, not a parameter
    assert_unchanged(result, snap)
    assert os.listdir(tmp_path) == []
    with oracle_modules('plot_rna_velocity') as (oracle,):
        theirs = oracle.plot_rna_velocity(result.copy(), 'cell_type', plot=plot, figsize=(5, 4), show=False)
    assert len(theirs) == 1
    if plot in ('grid', 'embedding'):
        assert arrows(ours) and arrows(ours)[0].shape[0] > 0
    if plot == 'stream':
        assert segments(ours)
    assert tuple(ours.figure.get_size_inches()) == tuple(theirs[0].get_size_inches())
    assert_same_axis(ours, theirs[0].axes[0])


def test_plot_rna_velocity_multiple_colors_and_wrapper(result):
    out = plot_rna_velocity(result, color=['cell_type', 'velocity_pseudotime'])
    assert list(out) == ['cell_type', 'velocity_pseudotime']
    assert all(isinstance(v, Axes) for v in out.values())
    assert out['cell_type'].figure is not out['velocity_pseudotime'].figure
    wrapped = sctidy_object(result).plot_rna_velocity(color='cell_type', plot='umap')
    assert isinstance(wrapped, Axes)
    assert not hasattr(sctidy_object, 'PlotRnaVelocity')


def test_plot_rna_velocity_obsp_graph_on_copy_only(result):
    a = result.copy()
    a.obsp['velocity_graph'] = a.uns.pop('velocity_graph')
    a.obsp['velocity_graph_neg'] = a.uns.pop('velocity_graph_neg')
    assert isinstance(plot_rna_velocity(a, color='cell_type'), Axes)
    assert 'velocity_graph' not in a.uns and 'velocity_umap' not in a.obsm


@pytest.mark.parametrize('kwargs,error', [
    ({'color': []}, ValueError), ({'color': 'missing'}, ValueError),
    ({'color': ['cell_type', 'cell_type']}, ValueError), ({'color': 3}, TypeError),
    ({'color': 'cell_type', 'plot': 'heatmap'}, ValueError),
    ({'color': 'cell_type', 'figure_width': 5}, TypeError),
    ({'color': 'cell_type', 'figure_size': (5, 4)}, TypeError),
    ({'color': 'cell_type', 'smooth': -1}, ValueError),
    ({'color': 'cell_type', 'min_mass': np.nan}, ValueError),
    ({'color': 'cell_type', 'reduction': 'tsne'}, KeyError),
    ({'color': 'cell_type', 'reduction': 'X_umap'}, ValueError),
    ({'color': 'cell_type', 'reduction': ''}, TypeError),
])
def test_plot_rna_velocity_validation(result, kwargs, error):
    with pytest.raises(error):
        plot_rna_velocity(result, **kwargs)
    assert plt.get_fignums() == []


@pytest.mark.parametrize('drop', ['layer', 'graph', 'embedding', 'nonfinite'])
def test_plot_rna_velocity_requires_velocity_fields(result, drop):
    a = result.copy()
    if drop == 'layer':
        del a.layers['velocity']
    elif drop == 'graph':
        del a.uns['velocity_graph']
    elif drop == 'embedding':
        del a.obsm['X_umap']
    else:
        a.obsm['X_umap'][0, 0] = np.inf
    # A missing embedding is an unknown reduction (KeyError, resolve_reduction).
    with pytest.raises(KeyError if drop == 'embedding' else ValueError):
        plot_rna_velocity(a, color='cell_type')


def run_oracle_result(a, method, tmp_path, **kwargs):
    subdirectory, filename = {
        'scVelo': ('scvelo_result', 'scvelo_stochastic_result.h5ad'),
        'VeloVI': ('velovi_result', 'velovi_result.h5ad')}[method]
    target = tmp_path / 'oracle' / 'results' / 'sample1' / 'velocity_result' / subdirectory / filename
    target.parent.mkdir(parents=True)
    a.write_h5ad(target)
    existing = set(plt.get_fignums())
    with oracle_modules('plot_rna_velocity', 'run_rna_velocity', 'velocity_workflow') as modules:
        modules[-1].plot_velocity_result(method, seurat_input='sample1.rds', annotation_column='cell_type',
                                         work_dir=tmp_path / 'oracle', show=False, **kwargs)
    return [plt.figure(n) for n in plt.get_fignums() if n not in existing]


def velovi_like(result):
    a = result.copy()
    a.obs['latent_time'] = np.linspace(0, 1, a.n_obs)
    del a.obs['velocity_pseudotime']
    a.layers['velocity'] = sparse.csr_matrix(a.layers['velocity'])
    return a


@pytest.mark.parametrize('method,build,n_panels', [
    ('scVelo', lambda r: r.copy(), 3), ('VeloVI', velovi_like, 2)])
def test_plot_velocity_result_matches_oracle(result, tmp_path, monkeypatch, method, build, n_panels):
    a = build(result)
    snap = snapshot(a)
    monkeypatch.chdir(tmp_path)
    ours = plot_velocity_result(a, method=method.lower(), annotation_column='cell_type',
                                time_cmap='viridis', show=False)
    assert set(ours) == {'embedding', 'stream'}
    assert isinstance(ours['embedding'], Figure) and isinstance(ours['stream'], Axes)
    assert tuple(ours['embedding'].get_size_inches()) == (10.0, 8.0)
    assert tuple(ours['stream'].figure.get_size_inches()) == (8.0, 8.0)
    ours['embedding'].set_size_inches(9, 4)
    ours['stream'].figure.set_size_inches(5, 5)
    assert_unchanged(a, snap)
    assert os.listdir(tmp_path) == []
    theirs = run_oracle_result(a, method, tmp_path, umap_figure_width=9, umap_figure_height=4,
                               figure_width=5, figure_height=5, time_cmap='viridis')
    assert len(theirs) == 2
    mine, other = panel_axes(ours['embedding']), panel_axes(theirs[0])
    assert len(mine) == n_panels
    assert [x.get_title() for x in mine] == [x.get_title() for x in other]
    for left, right in zip(mine, other, strict=True):
        assert_same_axis(left, right)
    assert tuple(ours['embedding'].get_size_inches()) == tuple(theirs[0].get_size_inches())
    assert tuple(ours['stream'].figure.get_size_inches()) == tuple(theirs[1].get_size_inches())
    assert_same_axis(ours['stream'], theirs[1].axes[0])


def test_plot_velocity_result_metric_requirements_and_wrapper(result):
    a = result.copy()
    del a.obs['velocity_confidence']
    with pytest.raises(ValueError, match='velocity_confidence'):
        plot_velocity_result(a, method='scvelo', annotation_column='cell_type')
    with pytest.raises(ValueError, match='latent_time'):
        plot_velocity_result(result, method='velovi', annotation_column='cell_type')
    # The UniTVelo backend was removed: the method choice now fails clearly.
    with pytest.raises(ValueError, match='UniTVelo backend was removed'):
        plot_velocity_result(result, method='unitvelo', annotation_column='cell_type')
    with pytest.raises(ValueError, match='UniTVelo backend was removed'):
        plot_velocity_result(result, method='UniTVelo', annotation_column='cell_type')
    wrapped = sctidy_object(result).plot_velocity_result(method='scvelo', annotation_column='cell_type')
    assert isinstance(wrapped['embedding'], Figure)


@pytest.mark.parametrize('kwargs,error', [
    ({'save': 'file.png'}, ValueError), ({'title': {'bad': 'x'}}, ValueError),
    ({'method': 'dynamo'}, ValueError), ({'method': None}, ValueError),
    ({'annotation_column': 'missing'}, ValueError), ({'annotation_column': ''}, ValueError),
    ({'time_cmap': 3}, TypeError), ({'time_cmap': 'not_a_cmap'}, ValueError),
    ({'umap_figure_width': 9}, TypeError), ({'figure_height': 5}, TypeError),
    ({'smooth': 'x'}, ValueError),
])
def test_plot_velocity_result_validation(result, kwargs, error):
    options = {'method': 'scvelo', 'annotation_column': 'cell_type', **kwargs}
    # Compare with figures already open: under xdist other tests on this worker may leave some.
    before = set(plt.get_fignums())
    with pytest.raises(error):
        plot_velocity_result(result, **options)
    assert set(plt.get_fignums()) == before


def test_velocity_display_save(result, tmp_path, monkeypatch):
    from PIL import Image
    from sctidy.plotting.palettes import get_colors
    shown = []
    monkeypatch.setattr(plt, 'show', lambda: shown.append(sorted(tmp_path.glob('*.png'))))
    before = dict(plt.rcParams)
    snap = snapshot(result)
    path = tmp_path / 'cells.png'
    custom = {'A': '#ff0000'}
    ax = sctidy_object(result).plot_rna_velocity(
        color='cell_type', plot='umap', point_size=12, point_alpha=.6, title='Cells',
        axis_labels=False, legend_position='top', figsize=(5, 4), color_values=custom,
        save=path, dpi=100)
    assert shown == [[path]]
    with Image.open(path) as image:
        assert image.info['dpi'][0] == pytest.approx(100, abs=.1)
        image.verify()
    assert tuple(ax.figure.get_size_inches()) == (5, 4)
    assert ax.get_title() == 'Cells' and not ax.get_xlabel() and not ax.get_xticklabels()
    assert not ax.get_legend().get_frame_on()
    points = ax.collections[0]
    assert points.get_alpha() == .6 and points.get_sizes()[0] == 12
    expected = get_colors(result, 'cell_type', palette='topic_regulatory') | custom
    assert custom == {'A': '#ff0000'}
    assert [matplotlib.colors.to_hex(x) for x in points.get_facecolors()] == [
        expected[k].lower() for k in result.obs.cell_type]
    keys = ['velocity_pseudotime', 'cell_type']
    out = plot_rna_velocity(result, color=keys, plot='umap', show=False, save=tmp_path / 'plots',
                            title={'cell_type': 'Types'}, legend_position='none', dpi=60)
    assert list(out) == keys and len(shown) == 1
    assert all((tmp_path / 'plots' / f'{k}.png').is_file() for k in keys)
    assert len(out[keys[0]].figure.axes) == 1 and out[keys[1]].get_legend() is None
    assert_unchanged(result, snap)
    assert dict(plt.rcParams) == before


@pytest.mark.parametrize('plot', ['stream', 'grid', 'embedding', 'umap'])
def test_velocity_continuous(result, plot):
    ax = plot_rna_velocity(result, color='velocity_pseudotime', plot=plot, show=False,
                           expression_colors=['red', 'blue'], expression_range=(.2, .8))
    points = next(c for c in ax.collections if isinstance(c, PathCollection))
    assert points.get_clim() == (.2, .8)
    assert matplotlib.colors.to_hex(points.cmap(0.)) == '#ff0000'
    assert len(ax.figure.axes) > 1 or ax.child_axes


@pytest.mark.parametrize('kwargs', [
    dict(point_size=True), dict(point_alpha=0), dict(point_alpha=1.5), dict(axis_labels=1),
    dict(title={'bad': 'x'}), dict(legend_position='bad'), dict(figsize=(0, 1)),
    dict(save='x.invalid'), dict(save=''), dict(save='x.png', dpi=True),
    dict(expression_range=(0, 1)), dict(expression_colors='plasma'),
    dict(color='velocity_confidence', color_values={}),
    dict(color='velocity_confidence', expression_range=(2, 1)),
    dict(color='velocity_confidence', expression_colors=['red']),
])
def test_velocity_style_errors(result, kwargs):
    before = plt.get_fignums()
    with pytest.raises(ValueError):
        plot_rna_velocity(result, **({'color': 'cell_type'} | kwargs))
    assert plt.get_fignums() == before


def test_velocity_boolean_palette_and_cleanup(result, tmp_path):
    from sctidy.plotting.palettes import get_colors
    a = result.copy()
    a.obs['flag'] = a.obs.cell_type == 'A'
    palette = get_colors(a, 'flag', palette='topic_regulatory')
    for values in (None, palette, list(palette.values())):
        ax = plot_rna_velocity(a, color='flag', plot='umap', show=False, color_values=values)
        assert [t.get_text() for t in ax.legend_.texts] == list(palette)
        assert [matplotlib.colors.to_hex(v) for v in ax.collections[0].get_facecolors()] == [
            palette[str(k)].lower() for k in a.obs.flag]
    before = plt.get_fignums()
    with pytest.raises(ValueError):
        plot_rna_velocity(a, color=['flag', 'velocity_confidence'], plot='umap', color_values=palette)
    assert plt.get_fignums() == before


def test_velocity_chain(tmp_path, monkeypatch):
    a = small(3)
    a.obsm['X_umap'] = np.random.default_rng(4).normal(size=(a.n_obs, 2))
    shown = []
    monkeypatch.setattr(plt, 'show', lambda: shown.append(len(list(tmp_path.glob('*.png')))))
    out = sctidy_object(a).run_velocity(**BATCH).plot_velocity_result(
        method='scvelo', annotation_column='cell_type', save=tmp_path, dpi=60,
        title={'stream': 'Flow', 'embedding': 'Metrics'}, legend_position='none')
    assert shown == [2] and out['stream'].get_title() == 'Flow'
    assert out['embedding'].get_suptitle() == 'Metrics'
    assert {p.name for p in tmp_path.iterdir()} == {'embedding.png', 'stream.png'}
    assert 'velocity' not in a.layers


def small(seed):
    a = model_fixture()
    rng = np.random.default_rng(seed)
    a.obs['cell_type'] = rng.choice(['A', 'B'], a.n_obs)
    return a


BATCH = dict(min_shared_counts=1, n_top_genes=40, n_pcs=10, n_neighbors=15)


def test_run_velocity_batch_matches_single_runs_without_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first, second = small(1), sctidy_object(small(2))
    before = first.copy()
    out = run_velocity_batch({'s2': second, 's1': first}, annotation_column='cell_type',
                             random_seed=7, **BATCH)
    assert list(out) == ['s2', 's1']
    assert isinstance(out['s1'], sctidy_object) and isinstance(out['s2'], sctidy_object)
    assert os.listdir(tmp_path) == []
    assert (first.X != before.X).nnz == 0 and 'velocity' not in first.layers
    single = run_velocity(first, random_seed=7, **BATCH)
    np.testing.assert_array_equal(out['s1'].layers['velocity'], single.layers['velocity'])
    np.testing.assert_array_equal(out['s1'].X.toarray(), single.X.toarray())
    assert out['s1'].uns['sctidy']['analyses']['velocity']['random_seed'] == 7


def test_run_velocity_batch_explicit_h5ad_output(tmp_path):
    paths = {'s1': tmp_path / 's1.h5ad'}
    out = run_velocity_batch({'s1': small(1), 's2': small(2)}, output_h5ad=paths, **BATCH)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['s1.h5ad']
    reread = ad.read_h5ad(paths['s1'])
    np.testing.assert_allclose(reread.layers['velocity'], out['s1'].layers['velocity'])
    with pytest.raises(FileExistsError):
        run_velocity_batch({'s1': small(1)}, output_h5ad=paths, **BATCH)


def test_run_velocity_batch_failure_note_keeps_type(tmp_path):
    bad = small(2)
    bad.layers['unspliced'] = bad.layers['unspliced'].astype(float)
    bad.layers['unspliced'][0, 0] = 0.5
    paths = {'good': tmp_path / 'good.h5ad', 'bad': tmp_path / 'bad.h5ad'}
    with pytest.raises(ValueError, match='integer counts') as caught:
        run_velocity_batch({'good': small(1), 'bad': bad}, output_h5ad=paths, **BATCH)
    assert any("dataset 'bad'" in note for note in caught.value.__notes__)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['good.h5ad']


@pytest.mark.parametrize('build,error', [
    (lambda tmp: ([small(1)], {}), TypeError),
    (lambda tmp: ({}, {}), TypeError),
    (lambda tmp: ({' ': small(1)}, {}), ValueError),
    (lambda tmp: ({'s1': np.ones((2, 2))}, {}), TypeError),
    (lambda tmp: ({'s1': small(1)}, {'annotation_column': 'missing'}), ValueError),
    (lambda tmp: ({'s1': small(1)}, {'output_h5ad': {'s9': tmp / 'x.h5ad'}}), ValueError),
    (lambda tmp: ({'s1': small(1)}, {'output_h5ad': {'s1': tmp / 'x.txt'}}), ValueError),
    (lambda tmp: ({'s1': small(1)}, {'output_h5ad': {'s1': tmp / 'no' / 'x.h5ad'}}), FileNotFoundError),
    (lambda tmp: ({'s1': small(1), 's2': small(2)},
                  {'output_h5ad': {'s1': tmp / 'x.h5ad', 's2': tmp / 'x.h5ad'}}), ValueError),
    (lambda tmp: ({'s1': small(1)}, {'output_h5ad': [tmp / 'x.h5ad']}), TypeError),
    (lambda tmp: ({'s1': small(1)}, {'overwrite': 1}), TypeError),
])
def test_run_velocity_batch_validation_before_any_run(tmp_path, build, error):
    datasets, kwargs = build(tmp_path)
    with pytest.raises(error):
        run_velocity_batch(datasets, **kwargs)
    assert list(tmp_path.iterdir()) == []


def test_run_velocity_batch_rejects_blank_labels_and_missing_layers():
    a = small(1)
    a.obs.loc[a.obs_names[0], 'cell_type'] = ' '
    with pytest.raises(ValueError, match='blank'):
        run_velocity_batch({'s1': a}, annotation_column='cell_type')
    b = small(1)
    del b.layers['unspliced']
    with pytest.raises(ValueError, match='spliced'):
        run_velocity_batch({'s1': b})
    shared = small(1)
    with pytest.raises(ValueError, match='distinct'):
        run_velocity_batch({'s1': shared, 's2': shared})
