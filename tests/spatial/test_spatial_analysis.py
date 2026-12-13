"""Small exact spatial graph/statistic fixtures; no study data."""
import numpy as np
import pandas as pd
import pytest
import anndata as ad
from scipy import sparse
from sctidy.spatial.analysis import (
    build_spatial_neighbors,
    spatial_autocorrelation,
    summarize_spatial_neighborhoods,
)
from sctidy.core.tidy_object import sctidy_object


def fixture():
    a = ad.AnnData(sparse.csr_matrix([[0., 1., 1.], [5, 1, 1], [1, 1, 0],
                                     [2, 1, 0], [3, 1, -1]]),
                   obs=pd.DataFrame({'slide': ['a', 'b', 'a', 'a', 'a'],
                                     'label': [0, 0, None, 1, 1]},
                                    index=['z', 'singleton', 'x', 'w', 'v']),
                   var=pd.DataFrame(index=['gradient', 'constant', 'zero_I']))
    a.layers['counts'] = a.X.copy()
    a.obsm['xy'] = np.array([[0, 0], [0, 0], [1, 0], [2, 0], [3, 0]], float)
    a.uns['nested'] = {'x': {'y': [1, 2]}}
    return a


def graph(a=None, **kwargs):
    return build_spatial_neighbors(fixture() if a is None else a,
        coordinate_key='xy', library_column='slide', key_added='s', units='pixel', **kwargs)


def moran(a, **kwargs):
    return spatial_autocorrelation(a, source='X', graph_key='s_connectivities',
        library_column='slide', features=['zero_I', 'constant', 'gradient'],
        n_permutations=kwargs.pop('n_permutations', 0), random_seed=kwargs.pop('random_seed', 11), **kwargs)


def test_exact_graph_copy_and_wrapper():
    a = fixture()
    a.obs['nested'] = [{'x': [1]} for _ in range(a.n_obs)]
    a.var['nested'] = [{'x': [2]} for _ in range(a.n_vars)]
    b = graph(a, k=1)
    expected = np.zeros((5, 5))
    for i, j in [(0, 2), (2, 3), (3, 4)]:
        expected[i, j] = expected[j, i] = 1
    np.testing.assert_array_equal(b.obsp['s_connectivities'].toarray(), expected)
    np.testing.assert_array_equal(b.obsp['s_distances'].toarray(), expected)
    assert 's' not in a.uns
    b.obs.iloc[0]['nested']['x'].append(8)
    b.var.iloc[0]['nested']['x'].append(8)
    b.uns['nested']['x']['y'].append(3)
    assert a.obs.iloc[0]['nested'] == {'x': [1]}
    assert a.var.iloc[0]['nested'] == {'x': [2]}
    assert a.uns['nested']['x']['y'] == [1, 2]
    assert (a.layers['counts'] != b.layers['counts']).nnz == 0
    wrapped = graph(sctidy_object(a), k=1)
    assert isinstance(wrapped, sctidy_object)
    assert (wrapped.adata.obsp['s_connectivities'] != b.obsp['s_connectivities']).nnz == 0
    assert graph(a, k=1, inplace=True) is a


def test_radius_no_edges_ties_and_order():
    a = fixture()
    b = graph(a, radius=1)
    assert b.obsp['s_connectivities'].nnz == 6
    empty = graph(a, radius=.1)
    assert empty.obsp['s_connectivities'].nnz == 0
    assert moran(empty).morans_I.isna().all()
    a.obsm['xy'][2] = a.obsm['xy'][0]
    tied = graph(a, k=1)
    shuffled = a[[4, 2, 0, 1, 3]].copy()
    other = graph(shuffled, k=1)[a.obs_names].copy()
    assert (tied.obsp['s_connectivities'] != other.obsp['s_connectivities']).nnz == 0
    assert tied.obsp['s_connectivities'][0, 2] == 1
    assert tied.obsp['s_distances'][0, 2] == 0


def test_moran_hand_formula_and_zero():
    t = moran(graph(k=1))
    assert t.feature_id.tolist() == ['zero_I', 'constant', 'gradient'] * 2
    rows = t[t.library == 'a'].set_index('feature_id')
    # Four-node path: z=(-1.5,-.5,.5,1.5), z'Wz=2.5, z'z=5, S0=6.
    assert rows.loc['gradient', 'morans_I'] == pytest.approx(1/3)
    assert rows.loc['zero_I', 'morans_I'] == 0
    assert np.isnan(rows.loc['constant', 'morans_I'])
    assert rows.loc['gradient', 'n_obs'] == 4
    assert t[t.library == 'b'].n_obs.eq(0).all()
    assert t.p_value.isna().all()


def test_actual_permutation_seed_and_full_family_bh():
    a = graph(k=1)
    t = moran(a, n_permutations=39, random_seed=12)
    pd.testing.assert_frame_equal(t, moran(a, n_permutations=39, random_seed=12))
    assert not t.p_value.equals(moran(a, n_permutations=39, random_seed=13).p_value)
    w = a.obsp['s_connectivities'][[0, 2, 3, 4]][:, [0, 2, 3, 4]]
    for name in ['zero_I', 'gradient']:
        rng = np.random.default_rng(12)
        z = a[:, name].X.toarray().ravel()[[0, 2, 3, 4]]
        z = z - z.mean()
        stat = lambda v: 4 / 6 * (v @ (w @ v)) / (z @ z)
        expected = (1 + sum(stat(rng.permutation(z)) >= stat(z) for _ in range(39))) / 40
        assert t.loc[t.feature_id.eq(name) & t.library.eq('a'), 'p_value'].iloc[0] == expected
    p = t[t.library.eq('a')].p_value.to_numpy()
    good = np.flatnonzero(np.isfinite(p))
    order = good[np.argsort(p[good])]
    expected = np.minimum(1, np.minimum.accumulate((p[order] * 3 / np.arange(1, 3))[::-1])[::-1])
    np.testing.assert_allclose(t[t.library.eq('a')].fdr.to_numpy()[order], expected)


def test_permutation_order_and_non_binary_constants():
    a = graph(k=1)
    a.X = a.X.toarray()
    a.X[:, 1] = .1
    original = moran(a, n_permutations=99)
    reverse = spatial_autocorrelation(
        a, source='X', graph_key='s_connectivities', library_column='slide',
        features=['gradient', 'constant', 'zero_I'], n_permutations=99, random_seed=11)
    keys = ['library', 'feature_id']
    pd.testing.assert_frame_equal(original.set_index(keys).sort_index(), reverse.set_index(keys).sort_index())
    assert original.loc[original.feature_id.eq('constant'), 'morans_I'].isna().all()


def test_neighborhood_exact_and_missing():
    a = graph(k=1)
    out = summarize_spatial_neighborhoods(a, graph_key='s_connectivities',
        library_column='slide', annotation_column='label')
    pd.testing.assert_frame_equal(out['obs'], a.obs)
    t = out['neighborhoods']
    assert set(t.neighbor_group) == {0, 1}
    assert t[t.obs_id.eq('z')].proportion.isna().all()
    assert t[t.obs_id.eq('singleton')].n_neighbors.eq(0).all()
    middle = t[t.obs_id.eq('x')].set_index('neighbor_group')
    assert middle.neighbor_count.tolist() == [1, 1]
    assert middle.n_neighbors.eq(2).all()
    assert middle.proportion.eq(.5).all()
    assert t[t.obs_id.eq('v') & t.neighbor_group.eq(0)].proportion.iloc[0] == 0


@pytest.mark.parametrize('case', ['nan', 'missing', 'mode', 'overwrite', 'units'])
def test_atomic_invalid_graph(case):
    a = graph(k=1)
    old = a.obsp['s_connectivities'].copy()
    options = dict(k=1, overwrite=True, inplace=True)
    if case == 'nan': a.obsm['xy'][0, 0] = np.nan
    if case == 'missing': a.obs.loc['z', 'slide'] = None
    if case == 'mode': options['radius'] = 2
    if case == 'overwrite': options['overwrite'] = False
    if case == 'units':
        with pytest.raises(ValueError):
            build_spatial_neighbors(a, coordinate_key='xy', library_column='slide', key_added='s', units='', k=1, inplace=True)
        return
    with pytest.raises(ValueError): graph(a, **options)
    assert (a.obsp['s_connectivities'] != old).nnz == 0


def test_reject_cross_library_and_invalid_source():
    a = graph(k=1)
    a.obsp['s_connectivities'][0, 1] = 1
    a.obsp['s_connectivities'][1, 0] = 1
    with pytest.raises(ValueError, match='cross-library'): moran(a)
    with pytest.raises(ValueError, match='cross-library'):
        summarize_spatial_neighborhoods(a, graph_key='s_connectivities', library_column='slide', annotation_column='label')
    a = graph(k=1)
    a.X[1, 0] = np.nan
    with pytest.raises(ValueError, match='nonfinite'): moran(a)
    a = graph(k=1)
    with pytest.raises(ValueError):
        spatial_autocorrelation(a, source='layer:absent', graph_key='s_connectivities', library_column='slide', features=['gradient'], n_permutations=0, random_seed=1)


def test_two_supported_nodes_and_dense_raw_source():
    a = fixture()
    a.obs['slide'] = ['pair', 'singleton', 'pair', 'other', 'other']
    a = graph(a, k=1)
    t = moran(a)
    assert t.n_obs.tolist() == [2, 2, 2, 0, 0, 0, 2, 2, 2]
    assert t.morans_I.isna().all()
    a = graph(k=1)
    a.X = a.X.toarray()
    a.raw = a.copy()
    dense = moran(a)
    raw = spatial_autocorrelation(a, source='raw', graph_key='s_connectivities',
        library_column='slide', features=['zero_I', 'constant', 'gradient'], n_permutations=0, random_seed=11)
    pd.testing.assert_frame_equal(dense, raw)
    wrapped = moran(sctidy_object(a))
    pd.testing.assert_frame_equal(dense, wrapped)
    with pytest.raises(ValueError, match='exact'):
        spatial_autocorrelation(a, source='X', graph_key='s_connectivities',
            library_column='slide', features=['guessed_symbol'], n_permutations=0, random_seed=11)


def test_graph_validation_and_empty_annotation():
    a = graph(k=1)
    a.obs['label'] = None
    out = summarize_spatial_neighborhoods(a, graph_key='s_connectivities',
        library_column='slide', annotation_column='label')
    assert out['neighborhoods'].empty
    pd.testing.assert_frame_equal(out['obs'], a.obs)
    a.obsp['s_connectivities'] = a.obsp['s_connectivities'].astype(complex)
    a.obsp['s_connectivities'].data[:] = 1 + 2j
    with pytest.raises(ValueError, match='real binary'): moran(a)
    a = graph(k=1)
    a.obsp['s_connectivities'].data[0] = .5
    with pytest.raises(ValueError, match='binary'): moran(a)
    a = graph(k=1)
    a.obsp['s_connectivities'][0, 2] = 0
    with pytest.raises(ValueError, match='symmetric'): moran(a)


def test_native_h5ad_and_plot(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    from sctidy.spatial.spatial_plots import prepare_spatial, plot_spatial
    a = graph(k=1)
    path = tmp_path / 'graph.h5ad'
    a.write_h5ad(path)
    b = ad.read_h5ad(path)
    assert (a.obsp['s_connectivities'] != b.obsp['s_connectivities']).nnz == 0
    assert a.uns['s'] == b.uns['s']
    np.testing.assert_array_equal(a.layers['counts'].toarray(), b.layers['counts'].toarray())
    p = plot_spatial(prepare_spatial(b, coordinate_key='xy', features=['gradient'], source='X'), y_direction='down')
    assert p.draw().axes
    p.save(tmp_path / 'plot.png', verbose=False)
    assert (tmp_path / 'plot.png').stat().st_size > 0
