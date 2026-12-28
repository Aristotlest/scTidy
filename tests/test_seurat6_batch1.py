"""Pure-Python contracts of the Seurat 6 batch 1 ports (no R needed).

Validation errors, non-mutation and documented boundaries for
``normalize_chi_squared``, ``run_diffusion_map``, ``run_trajectory_de`` and
``plot_annotated_heatmap``.  Numerical parity is in
tests/test_seurat6_batch1_r_oracle.py.
"""
import copy

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.pp import dimensionality
from sctidy.annotation import annotated_heatmap as sah
from sctidy.stats import sample_density as sc_sample_density
from sctidy.trajectory import differential_expression as tde


def _snapshot(adata):
    return (adata.X.copy(), {k: v.copy() for k, v in adata.layers.items()}, adata.obs.copy(),
            adata.var.copy(), copy.deepcopy(dict(adata.uns)), set(adata.obsm.keys()))


def _assert_unchanged(adata, snap):
    x, layers, obs, var, uns, obsm = snap
    np.testing.assert_array_equal(np.asarray(adata.X), np.asarray(x))
    assert set(adata.layers) == set(layers)
    for k, v in layers.items():
        np.testing.assert_array_equal(np.asarray(adata.layers[k]), np.asarray(v))
    pd.testing.assert_frame_equal(adata.obs, obs)
    pd.testing.assert_frame_equal(adata.var, var)
    assert set(adata.uns) == set(uns)
    assert set(adata.obsm.keys()) == obsm


# ---------------------------------------------------------------------------
# normalize_chi_squared
# ---------------------------------------------------------------------------
def test_normalize_chi_squared_containers_and_formula():
    counts = np.array([[3, 0, 1], [0, 0, 0], [5, 2, 7]])
    expected = np.outer(counts.sum(1), counts.sum(0)) / counts.sum()
    with np.errstate(divide='ignore', invalid='ignore'):
        ref = np.nan_to_num((counts - expected) / np.sqrt(expected))
    out = sc_sample_density.normalize_chi_squared(counts)
    assert isinstance(out, np.ndarray) and out.dtype == np.float64
    np.testing.assert_allclose(out, ref, rtol=1e-14)
    np.testing.assert_allclose(sc_sample_density.normalize_chi_squared(sparse.csr_matrix(counts)), ref, rtol=1e-14)
    frame = pd.DataFrame(counts, index=['a', 'b', 'c'], columns=['s1', 's2', 's3'])
    before = frame.copy()
    res = sc_sample_density.normalize_chi_squared(frame)
    assert list(res.index) == ['a', 'b', 'c'] and list(res.columns) == ['s1', 's2', 's3']
    pd.testing.assert_frame_equal(frame, before)
    assert (sc_sample_density.normalize_chi_squared(np.zeros((2, 2))) == 0).all()


@pytest.mark.parametrize('bad, err', [
    (np.array([[1.5, 2]]), ValueError),
    (np.array([[-1, 2]]), ValueError),
    (np.array([[np.nan, 2]]), ValueError),
    (np.array([[True, False]]), TypeError),
    (np.zeros((0, 3)), ValueError),
    (np.zeros(3), ValueError),
    ([[1, 2]], TypeError),
])
def test_normalize_chi_squared_rejects(bad, err):
    with pytest.raises(err):
        sc_sample_density.normalize_chi_squared(bad)


# ---------------------------------------------------------------------------
# run_diffusion_map
# ---------------------------------------------------------------------------
@pytest.fixture
def dm_adata():
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0, 1, 40))
    x = np.column_stack([np.sin(3 * t), np.cos(2 * t), t]) @ rng.normal(size=(3, 6)) + rng.normal(scale=0.3, size=(40, 6))
    a = ad.AnnData(x, obs=pd.DataFrame(index=[f'c{i}' for i in range(40)]),
                   var=pd.DataFrame({'hv': [True] * 5 + [False]}, index=[f'f{i}' for i in range(6)]))
    a.layers['scaled'] = x * 2
    return a


def test_run_diffusion_map_is_non_mutating_and_records(dm_adata):
    snap = _snapshot(dm_adata)
    out = dimensionality.run_diffusion_map(dm_adata, source='layer:scaled', mask_var='hv', n_comps=5)
    _assert_unchanged(dm_adata, snap)
    assert out is not dm_adata
    assert out.obsm['X_diffmap'].shape == (40, 5)
    meta = out.uns['diffmap']
    assert meta['features'] == ['f0', 'f1', 'f2', 'f3', 'f4']
    assert len(meta['stdev']) == 5 and len(meta['sigma']) == 40
    assert meta['params']['metric'] == 'cosine' and meta['params']['k'] == 39
    noweight = dimensionality.run_diffusion_map(dm_adata, source='layer:scaled', mask_var='hv', n_comps=5,
                                                weight_by_var=False)
    ratio = out.obsm['X_diffmap'] / noweight.obsm['X_diffmap']
    np.testing.assert_allclose(ratio, np.broadcast_to(np.sqrt(np.clip(meta['stdev'], 0, None)), ratio.shape),
                               rtol=1e-12)


def test_run_diffusion_map_inplace_and_overwrite(dm_adata):
    a = dm_adata.copy()
    assert dimensionality.run_diffusion_map(a, source='X', n_comps=3, inplace=True) is a
    assert 'X_diffmap' in a.obsm
    with pytest.raises(ValueError):
        dimensionality.run_diffusion_map(a, source='X', n_comps=3, inplace=True)
    dimensionality.run_diffusion_map(a, source='X', n_comps=4, inplace=True, overwrite=True)
    assert a.obsm['X_diffmap'].shape[1] == 4


def test_run_diffusion_map_distance_matrix_matches_euclidean(dm_adata):
    x = dm_adata.X
    dist = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    np.fill_diagonal(dist, 0)
    dist = np.maximum(dist, dist.T)
    a = dimensionality.run_diffusion_map(dm_adata, source='X', n_comps=4, metric='euclidean')
    b = dimensionality.run_diffusion_map(dm_adata, source='X', n_comps=4, distance_matrix=dist)
    np.testing.assert_allclose(a.uns['diffmap']['stdev'], b.uns['diffmap']['stdev'], rtol=1e-9)
    assert b.uns['diffmap']['params']['distance_matrix'] is True


@pytest.mark.parametrize('kwargs, err', [
    (dict(metric='l2'), ValueError),
    (dict(n_comps=0), ValueError),
    (dict(n_comps=39), ValueError),                       # n <= n_eigs + 1
    (dict(mask_var='missing'), ValueError),
    (dict(mask_var='hv', distance_matrix=np.zeros((40, 40))), ValueError),
    (dict(distance_matrix=np.zeros((40, 40))), ValueError),   # zero off-diagonal
    (dict(distance_matrix=np.ones((3, 3))), ValueError),
    (dict(weight_by_var=1), ValueError),
    (dict(inplace='no'), ValueError),
])
def test_run_diffusion_map_rejects(dm_adata, kwargs, err):
    with pytest.raises(err):
        dimensionality.run_diffusion_map(dm_adata, source='X', **kwargs)


def test_run_diffusion_map_rejects_duplicate_cells(dm_adata):
    a = dm_adata.copy()
    a.X[1] = a.X[0]
    with pytest.raises(ValueError, match='duplicate'):
        dimensionality.run_diffusion_map(a, source='X', n_comps=3)


# ---------------------------------------------------------------------------
# run_trajectory_de
# ---------------------------------------------------------------------------
@pytest.fixture
def traj_adata():
    rng = np.random.default_rng(5)
    n, g = 60, 25
    pt = rng.uniform(0, 4, n)
    mu = np.exp(rng.normal(2.5, 0.5, g)[:, None] + rng.normal(0, 0.2, g)[:, None] * pt[None])
    counts = rng.poisson(mu).astype(float).T
    data = np.log1p(counts / counts.sum(1, keepdims=True) * 1e4)
    obs = pd.DataFrame({'pt': pt, 'batch': rng.choice(['x', 'y'], n), 'one': ['k'] * n,
                        'flag': rng.choice([True, False], n), 'num': rng.normal(size=n)},
                       index=[f'c{i}' for i in range(n)])
    a = ad.AnnData(data, obs=obs, var=pd.DataFrame(index=[f'g{i}' for i in range(g)]))
    a.layers['counts'] = counts
    return a


def test_run_trajectory_de_non_mutating_and_columns(traj_adata):
    snap = _snapshot(traj_adata)
    res = tde.run_trajectory_de(traj_adata, trajectory_column='pt', counts_source='layer:counts',
                                 data_source='X', latent_columns=['batch', 'flag', 'num'])
    _assert_unchanged(traj_adata, snap)
    assert list(res.columns) == ['gene_id', 'beta_trajectory', 'p_value', 'fdr', 'avg_log2_fc', 'pct_1', 'pct_2']
    assert (np.diff(res['p_value'].to_numpy()) >= 0).all()
    assert list(res.index) == list(res['gene_id'])
    full = tde.run_trajectory_de(traj_adata, trajectory_column='pt', counts_source='layer:counts',
                                  data_source='X', latent_columns=['batch', 'flag', 'num'], complete_results=True)
    assert [c for c in full.columns if c.startswith('beta_')] == [
        'beta_(Intercept)', 'beta_trajectory', 'beta_batchy', 'beta_flagTRUE', 'beta_num']
    pd.testing.assert_series_equal(full['p_value'], res['p_value'])


def test_run_trajectory_de_sparse_counts_equal_dense(traj_adata):
    a = traj_adata.copy()
    a.layers['counts'] = sparse.csr_matrix(a.layers['counts'])
    d = tde.run_trajectory_de(traj_adata, trajectory_column='pt', counts_source='layer:counts', data_source='X')
    s = tde.run_trajectory_de(a, trajectory_column='pt', counts_source='layer:counts', data_source='X')
    pd.testing.assert_frame_equal(d, s)


def test_run_trajectory_de_features_and_cells_subset(traj_adata):
    feats = ['g3', 'g1', 'g7']
    cells = list(traj_adata.obs_names[::2])
    res = tde.run_trajectory_de(traj_adata, trajectory_column='pt', counts_source='layer:counts',
                                 data_source='X', features=feats, cells=cells, min_count=1, min_pct=0.0)
    assert set(res.index) <= set(feats)


@pytest.mark.parametrize('kwargs, err', [
    (dict(trajectory_column='missing'), KeyError),
    (dict(trajectory_column='batch'), TypeError),
    (dict(trajectory_column='flag'), TypeError),
    (dict(latent_columns='batch'), TypeError),
    (dict(latent_columns=['one']), ValueError),             # < 2 factor levels
    (dict(latent_columns=['pt']), ValueError),
    (dict(latent_columns=['nope']), KeyError),
    (dict(cells=['c0', 'c0']), ValueError),
    (dict(features=['zzz']), KeyError),
    (dict(log2_fc_cutoff=-1), ValueError),
    (dict(log2_fc_cutoff=True), ValueError),
    (dict(quantile_breaks=(0.3,)), ValueError),
    (dict(quantile_breaks=(0.3, 1.5)), ValueError),
    (dict(complete_results=1), ValueError),
    (dict(min_count=1e9), ValueError),                       # nothing passes filterByExpr
])
def test_run_trajectory_de_rejects(traj_adata, kwargs, err):
    base = dict(trajectory_column='pt', counts_source='layer:counts', data_source='X')
    base.update(kwargs)
    with pytest.raises(err):
        tde.run_trajectory_de(traj_adata, **base)


def test_run_trajectory_de_rejects_non_counts_and_na(traj_adata):
    with pytest.raises(ValueError, match='whole-number'):
        tde.run_trajectory_de(traj_adata, trajectory_column='pt', counts_source='X', data_source='X')
    a = traj_adata.copy()
    a.obs.loc['c0', 'num'] = np.nan
    with pytest.raises(ValueError, match='missing'):
        tde.run_trajectory_de(a, trajectory_column='pt', counts_source='layer:counts', data_source='X',
                               latent_columns=['num'])
    b = traj_adata.copy()
    b.obs.loc['c0', 'pt'] = np.nan
    with pytest.raises(ValueError, match='finite'):
        tde.run_trajectory_de(b, trajectory_column='pt', counts_source='layer:counts', data_source='X')
    with pytest.raises(TypeError):
        tde.run_trajectory_de(a, trajectory_column='pt', counts_source='layer:counts', data_source='X',
                               extra=1)


def test_run_trajectory_de_helpers_match_r_rules():
    # Values printed by R 4.5.3: round(c(0.0125, 0.0135, 0.0145), 3); round(2.675, 2)
    assert tde._r_round(np.array([0.0125, 0.0135, 0.0145, 2 / 3]), 3).tolist() == [0.013, 0.014, 0.015, 0.667]
    assert tde._r_round(np.array([2.675]), 2).tolist() == [2.67]
    assert tde._r_quantile7(np.arange(1, 11), [1 / 3, 2 / 3]) == pytest.approx([4.0, 7.0])
    frame = pd.DataFrame({'Traj': [0.1, 0.2, 0.3], 'g': ['b', 'B', 'a']})
    design, names = tde._model_matrix(frame)
    assert names == ['(Intercept)', 'Traj', 'ga', 'gb']          # C locale: B < a < b
    np.testing.assert_array_equal(design[:, 2:], [[0, 1], [0, 0], [1, 0]])


# ---------------------------------------------------------------------------
# plot_annotated_heatmap
# ---------------------------------------------------------------------------
@pytest.fixture
def hm_adata():
    rng = np.random.default_rng(9)
    n, g = 20, 6
    obs = pd.DataFrame({'pt': rng.uniform(0, 1, n), 'grp': rng.choice(['u', 'v'], n),
                        'score': rng.normal(size=n), 'const': np.ones(n)},
                       index=[f'c{i}' for i in range(n)])
    a = ad.AnnData(rng.normal(size=(n, g)), obs=obs, var=pd.DataFrame(index=[f'g{i}' for i in range(g)]))
    return a


def test_color_ramp2_known_values():
    ramp = sah._ColorRamp2([-2, 0, 2], ['#4575b4', 'white', '#d73027'])
    # circlize::colorRamp2(c(-2, 0, 2), c("#4575b4", "white", "#d73027"))(c(-9, -2, 0, 1, 2, 9))
    assert list(ramp([-9, -2, 0, 2, 9])) == ['#4575B4', '#4575B4', '#FFFFFF', '#D73027', '#D73027']
    assert sah._ColorRamp2([1, 0], ['white', 'black'])(np.array([0.0]))[0] == '#000000'
    with pytest.raises(ValueError, match='two distinct'):
        sah._ColorRamp2([1, 1], ['white', 'black'])


def _panel_images(plot, figure):
    """{(panel_row, panel_column): RGBA image, first feature at the top} of the drawn heatmap."""
    layout = plot.facet.layout.layout.sort_values('PANEL')
    return {(str(row.panel_row), str(row.panel_column)): np.asarray(ax.images[0].get_array())
            for row, ax in zip(layout.itertuples(), figure.axes) if ax.images}


def test_plot_annotated_heatmap_non_mutating(hm_adata):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex
    from plotnine import ggplot
    snap = _snapshot(hm_adata)
    kwargs = dict(features=['g2', 'g0'], sort_by='pt', source='X',
                  annotation_columns=['grp', 'score'], cluster_rows=True, cluster_columns=True)
    plot = sah.plot_annotated_heatmap(hm_adata, show_column_names=True, **kwargs)
    assert isinstance(plot, ggplot)
    fig = plot.draw()
    try:
        _assert_unchanged(hm_adata, snap)
        layout = plot.facet.layout.layout
        assert list(layout['panel_row'].cat.categories) == [
            'column_dendrogram', 'annotation:grp', 'annotation:score', 'heatmap_body']
        assert list(layout['panel_column'].cat.categories) == ['row_dendrogram', 'heatmap_body']
        # The drawn colours are the computed ones.
        data = sah._annotated_heatmap_data(hm_adata, **kwargs)
        images = _panel_images(plot, fig)
        assert set(images) == {(row, 'heatmap_body') for row in
                               ('annotation:grp', 'annotation:score', 'heatmap_body')}
        hexes = lambda image: [[to_hex(c).upper() for c in row] for row in image]
        assert hexes(images['heatmap_body', 'heatmap_body']) == data['body_hex'].tolist()
        for name, ann in data['annotations'].items():
            assert hexes(images[f'annotation:{name}', 'heatmap_body']) == [list(ann['hex'])]
        body = fig.axes[-1]
        left = fig.axes[-2]
        assert [t.get_text() for t in body.get_xticklabels()] == list(data['column_names'])
        assert [t.get_text() for t in left.get_yticklabels()] == list(data['row_names'])
        assert not {'row_dendrogram', 'heatmap_body'} & {
            t.get_text() for t in fig.findobj(matplotlib.text.Text)}
    finally:
        plt.close(fig)


@pytest.mark.parametrize('kwargs, err', [
    (dict(features=[]), ValueError),
    (dict(sort_by='missing'), KeyError),
    (dict(annotation_columns=['missing']), KeyError),
    (dict(annotation_columns=['grp', 'grp']), ValueError),
    (dict(annotation_columns=['grp'], annotation_colors={'other': ['red']}), KeyError),
    (dict(annotation_columns=['grp'], annotation_colors={'grp': ['red']}), ValueError),
    (dict(annotation_columns=['score'], annotation_colors={'score': ['red', 'blue']}), ValueError),
    (dict(annotation_columns=['const']), ValueError),                  # min == median == max
    (dict(annotation_columns=['grp', 'score'], annotation_colors=[None]), ValueError),
    (dict(annotation_colors={'grp': None}), ValueError),
    (dict(limits=(0, 1), colors=('red',)), ValueError),
    (dict(limits=(1, 1), colors=('red', 'blue')), ValueError),
    (dict(limits=(0, np.nan), colors=('red', 'blue')), ValueError),
    (dict(colors=('red', 'notacolour', 'blue')), ValueError),
    (dict(colors=('#FF000080', 'white', 'blue')), ValueError),
    (dict(cluster_rows=1), ValueError),
])
def test_annotated_heatmap_rejects(hm_adata, kwargs, err):
    base = dict(features=['g0', 'g1'], sort_by='pt', source='X')
    base.update(kwargs)
    with pytest.raises(err):
        sah._annotated_heatmap_data(hm_adata, **base)


def test_annotated_heatmap_no_present_feature(hm_adata):
    with pytest.warns(UserWarning, match='nope'), pytest.raises(ValueError, match='None of the requested'):
        sah._annotated_heatmap_data(hm_adata, features=['nope'], sort_by='pt', source='X')


def test_plot_annotated_heatmap_rejects_style_args(hm_adata):
    with pytest.raises(ValueError):
        sah.plot_annotated_heatmap(hm_adata, features=['g0'], sort_by='pt', source='X', row_font_size=0)
    with pytest.raises(ValueError):
        sah.plot_annotated_heatmap(hm_adata, features=['g0'], sort_by='pt', source='X', show_column_names='y')
    with pytest.raises(TypeError):
        sah.plot_annotated_heatmap(hm_adata, features=['g0'], sort_by='pt', source='X', name='x')


def test_annotated_heatmap_missing_features_warn_and_sort_rules(hm_adata):
    a = hm_adata.copy()
    a.obs['key'] = pd.Categorical(['z', 'y'] * 10, categories=['z', 'y'])
    a.obs.loc['c3', 'pt'] = np.nan
    with pytest.warns(UserWarning, match='zzz'):
        data = sah._annotated_heatmap_data(a, features=['g1', 'zzz', 'g1'], sort_by=['key', 'pt'], source='X')
    assert data['row_names'] == ['g1'] and data['dropped_features'] == ['zzz']
    cols = data['column_names']
    assert all(a.obs.loc[c, 'key'] == 'z' for c in cols[:10])          # category order, not alphabetical
    pts = a.obs.loc[cols[:10], 'pt'].to_numpy()
    assert (np.diff(pts) >= 0).all()
    assert cols[-1] == 'c3'                                              # NA last within its 'y' block


def test_run_trajectory_de_invert_raw(traj_adata):
    from sctidy.core.tidy_object import sctidy_object
    raw = traj_adata.copy()
    raw.X = raw.layers['counts'].copy()
    a = traj_adata[:, :3].copy()
    a.raw = raw
    kw = dict(trajectory_column='pt', counts_source='raw', data_source='raw', min_count=1, min_pct=0.)
    default = tde.run_trajectory_de(a, **kw)
    for options in (dict(invert=False), dict(invert=True, features=[], cells=[])):
        pd.testing.assert_frame_equal(default, tde.run_trajectory_de(a, **kw, **options))
    for cells, features in [(['c2', 'c0'], None), (None, ['g8']), (['c3'], ['g7', 'g7'])]:
        expected = tde.run_trajectory_de(a, **kw, cells=a.obs_names[~a.obs_names.isin(cells or [])],
                                        features=raw.var_names[~raw.var_names.isin(features or [])])
        options = dict(cells=cells, features=features, invert=True)
        pd.testing.assert_frame_equal(tde.run_trajectory_de(a, **kw, **options), expected)
        pd.testing.assert_frame_equal(sctidy_object(a).run_trajectory_de(**kw, **options), expected)
    for options in ({}, dict(cells=a.obs_names), dict(features=raw.var_names)):
        with pytest.raises(ValueError):
            tde.run_trajectory_de(a, **kw, invert=True, **options)
    for axis in ('cells', 'features'):
        with pytest.raises(KeyError):
            tde.run_trajectory_de(a, **kw, invert=True, **{axis: ['missing']})
    with pytest.raises(TypeError):
        tde.run_trajectory_de(a, **kw, invert=0, features=[])
