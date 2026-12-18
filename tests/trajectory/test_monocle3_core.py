"""Synthetic numerical oracles; no external package or real data."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp
from sctidy.trajectory.monocle3_trajectory import (
    fit_monocle3_simpleppt,
    learn_monocle3_graph,
    order_monocle3_cells,
    plot_monocle3_graph,
)
from sctidy.trajectory._monocle3_core import _connect_tips, _prune_tree


def frame(x):
    return pd.DataFrame(x, index=[f'c{i}' for i in range(len(x))], columns=['x', 'y'])


@pytest.mark.parametrize('offset', [0., 1e8, -1e8])
def test_squared_distances_translation_zero_and_unit(offset):
    from sctidy.trajectory._monocle3_core import _pairwise_sq_dist
    a = np.array([[0., 1., 1.], [0., 0., 0.]])
    b = np.array([[1., 0.], [0., 2.]])
    np.testing.assert_array_equal(_pairwise_sq_dist(a + offset, a + offset),
                                  [[0., 1., 1.], [1., 0., 0.], [1., 0., 0.]])
    np.testing.assert_array_equal(_pairwise_sq_dist(a + offset, b + offset),
                                  [[1., 4.], [0., 5.], [0., 5.]])


@pytest.mark.parametrize('offset', [0., 1e8, -1e8])
def test_neighbors_and_nearest_principal_node_translation(offset):
    import igraph as ig
    from sctidy.trajectory._monocle3_core import search_nn_matrix, _find_nearest_point_on_mst
    x = np.array([[0., 0.], [1., 0.], [3., 0.]]) + offset
    nn = search_nn_matrix(x, x, 3)
    np.testing.assert_array_equal(nn['nn.idx'], [[1, 2, 3], [2, 1, 3], [3, 2, 1]])
    np.testing.assert_array_equal(nn['nn.dists'], [[0., 1., 3.], [0., 1., 2.], [0., 2., 3.]])
    duplicate = search_nn_matrix(x[[0, 0, 1]], x[:1], 3)
    np.testing.assert_array_equal(duplicate['nn.dists'], [[0., 0., 1.]])
    g = ig.Graph(n=2, edges=[(0, 1)]); g.vs['name'] = ['Y_1', 'Y_2']
    nearest = _find_nearest_point_on_mst(g, x[[0, 2]].T, x.T,
        np.zeros(3), ['a', 'b', 'c'], ['Y_1', 'Y_2'])
    np.testing.assert_array_equal(nearest['V1'], [1, 1, 2])


def test_soft_assignment_translation():
    from sctidy.trajectory._monocle3_core import _soft_assignment
    x = np.array([[0., 1., 3.], [0., 0., 0.]])
    c = x[:, [0, 2]]
    p, obj = _soft_assignment(x, c, .8)
    shifted_p, shifted_obj = _soft_assignment(x + 1e8, c + 1e8, .8)
    np.testing.assert_array_equal(shifted_p, p)
    assert shifted_obj == obj


def test_loop_geometry_translation_accept_and_reject():
    # Integer coordinates avoid input quantization under the large translation.
    y = np.array([[0., 4., 4., 0.], [0., 0., 4., 1.]])
    a = np.zeros((4, 4))
    for i in range(3): a[i, i+1] = a[i+1, i] = 1
    points = np.repeat(y.T, 20, axis=0)
    membership = np.repeat(np.arange(1, 5), 20)
    for ratio, expected in [(1., 1), (.1, 0)]:
        base = _connect_tips(a, y, points, membership, ratio, 1/3, 1., 25)
        shifted = _connect_tips(a, y + 1e8, points + 1e8, membership, ratio, 1/3, 1., 25)
        assert base[0, 3] == expected
        np.testing.assert_array_equal(shifted, base)


def test_independent_one_update_and_objective():
    x = np.array([[0., 0.], [1., .2], [2., -.1], [3., 0.]])
    c = np.array([[0., .1], [3., .1]])
    gamma, sigma = .7, .8
    d = ((x[:, None] - c[None])**2).sum(2)
    p = np.exp(-d/sigma-logsumexp(-d/sigma, axis=1)[:, None])
    w = np.array([[0., 1.], [1., 0.]])
    lap = np.diag(w.sum(0))-w
    expected = np.linalg.solve(2*lap+gamma*np.diag(p.sum(0)), gamma*p.T@x)
    fit = fit_monocle3_simpleppt(x, c, max_iter=2, gamma=gamma, sigma=sigma, tol=1e-14)
    np.testing.assert_allclose(fit['centers'], expected, atol=1e-12)
    def objective(cc):
        return 2*np.sum((cc[0]-cc[1])**2)-gamma*sigma*logsumexp(-((x[:, None]-cc[None])**2).sum(2)/sigma, axis=1).sum()
    np.testing.assert_allclose(fit['objective'], [objective(c), objective(expected)], atol=1e-12)
    np.testing.assert_allclose(fit['membership'].sum(1), 1)
    assert fit['diagnostics']['stop_reason'] == 'max_iter'


def test_objective_monotone_and_duplicates():
    x = np.array([[0., 0.], [0., 0.], [1., 0.], [2., 0.]])
    fit = fit_monocle3_simpleppt(x, np.array([[0., 0.], [0., 0.], [2., 0.]]), max_iter=40, sigma=.2)
    assert np.count_nonzero(fit['adjacency']) == 4
    assert np.all(np.diff(fit['objective']) <= 1e-9)
    assert np.isfinite(fit['centers']).all()
    zero = fit_monocle3_simpleppt(np.zeros((5, 2)), np.zeros((3, 2)), max_iter=4)
    assert np.count_nonzero(zero['adjacency']) == 4
    assert zero['diagnostics']['converged']


@pytest.mark.parametrize('shape', ['line', 'Y', 'loop', 'duplicate'])
def test_synthetic_graphs(shape):
    t = np.linspace(0, 1, 60)
    if shape == 'line': x = np.c_[t*5, t*0]
    elif shape == 'Y': x = np.vstack([np.c_[t[:20], t[:20]*0], np.c_[1+t[:20], t[:20]], np.c_[1+t[:20], -t[:20]]])
    elif shape == 'loop': x = np.c_[np.cos(t*2*np.pi), np.sin(t*2*np.pi)]
    else: x = np.repeat([[0., 0.], [1., 0.], [2., 1.]], 20, axis=0)
    emb = frame(x)
    g = learn_monocle3_graph(emb, n_centers=10, max_iter=20, minimal_branch_len=2)
    assert len(g['projection']) == len(x)
    assert np.isfinite(g['projection']).all().all()
    r = order_monocle3_cells(g, root_cells=['c0'])
    assert np.isfinite(r['pseudotime']).all().all()
    assert r['pseudotime'].min().iloc[0] == 0
    assert g['diagnostics']['0']['iterations'] <= 20


def test_partition_roots_and_shortest_path_oracle():
    import igraph as ig
    x = frame(np.tile(np.c_[np.arange(10), np.zeros(10)], (2, 1)))
    partitions = pd.Series([0]*10+[2]*10, index=x.index)
    g = learn_monocle3_graph(x, partitions=partitions, n_centers=4, close_loop=False, prune_graph=False)
    with pytest.warns(UserWarning, match='Inf'):
        one = order_monocle3_cells(g, root_cells=['c0'])
    assert np.isinf(one['pseudotime'].iloc[10:]).all().all()
    allroots = order_monocle3_cells(g, root_cells=['c0', 'c10'])
    assert len(allroots['root_pr_nodes']) == 2
    assert np.isfinite(allroots['pseudotime']).all().all()
    e = g['augmented_edges']; k = len(g['nodes'])
    a = ig.Graph(n=k+20, edges=e[['source', 'target']].to_numpy(dtype=int).tolist())
    # Independent all-pairs Floyd-Warshall on explicitly augmented edge weights.
    d = np.full((k+20, k+20), np.inf); np.fill_diagonal(d, 0)
    for s, t, w in e.itertuples(index=False, name=None):
        d[int(s), int(t)] = d[int(t), int(s)] = min(d[int(s), int(t)], w)
    for j in range(len(d)): d = np.minimum(d, d[:, j, None]+d[None, j, :])
    sources = [k+x.index.get_loc(c) for c in allroots['root_nearest_cells']]
    np.testing.assert_allclose(allroots['pseudotime']['Pseudotime'], d[sources, k:].min(0))
    assert allroots['root_nearest_cells'][0] in x.index[:10]
    assert allroots['root_nearest_cells'][1] in x.index[10:]
    assert (allroots['pseudotime']['Pseudotime'] > 0).any()


def test_projection_line_numeric_oracle():
    from sctidy.trajectory._monocle3_core import _project2mst
    import igraph as ig
    y = np.array([[0., 2.], [0., 0.]])
    z = np.array([[.25, 1., 1.75], [1., -1., .5]])
    g = ig.Graph(n=2, edges=[(0, 1)]); g.vs['name'] = ['Y_1', 'Y_2']
    cv, projected, aug = _project2mst(g, y, z, np.zeros(3), ['a', 'b', 'c'], ['Y_1', 'Y_2'])
    np.testing.assert_allclose(projected, [[.25, 1, 1.75], [0, 0, 0]])
    # chain lengths .25,.75,.75,.25 each get min-positive offset .25.
    assert sorted(aug.es['weight']) == [.5, .5, 1., 1., 2.]


def test_loop_qvalue_and_geometry_real_closure():
    # Open nearly closed polygon; neighbors bridge its tips through cell evidence.
    theta = np.linspace(.05, 2*np.pi-.05, 12)
    y = np.array([np.cos(theta), np.sin(theta)])
    a = np.zeros((12, 12)); a[np.arange(11), np.arange(1, 12)] = 1; a += a.T
    points = np.repeat(y.T, 20, axis=0)
    membership = np.repeat(np.arange(1, 13), 20)
    closed = _connect_tips(a, y, points, membership, 1., 1/3, .05, 25)
    assert closed[0, 11] == 1  # no mocked q-values
    blocked = _connect_tips(a, y, points, membership, .01, 1/3, .05, 25)
    assert blocked[0, 11] == 0


def test_pruning_short_branch():
    a = np.zeros((7, 7))
    for u, v in [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6)]: a[u, v] = a[v, u] = 1
    pruned, keep = _prune_tree(a, a, 3)
    assert len(keep) < 7
    assert pruned.shape == (len(keep), len(keep))


def _adjacency(n, edges):
    a = np.zeros((n, n))
    for u, v in edges:
        a[u, v] = a[v, u] = 1
    return a


def test_pruning_matches_r_prune_tree():
    # Reference: monocle3 1.4.27 monocle3:::prune_tree(..., minimal_branch_len = 10).
    path = [(i, i + 1) for i in range(13)]
    # A short loop-closure edge (tree distance 6 < 10) is removed; the path stays.
    pruned, keep = _prune_tree(_adjacency(14, path), _adjacency(14, path + [(2, 8)]), 10)
    assert keep.tolist() == list(range(14))
    assert sorted(zip(*np.nonzero(np.triu(pruned, 1)))) == path
    # A bushy side branch (12 vertices, diameter + 1 = 3 < 10) is removed as a whole.
    tree = [(i, i + 1) for i in range(19)] + [(10, 20)] + [(20, j) for j in range(21, 32)]
    pruned, keep = _prune_tree(_adjacency(32, tree), _adjacency(32, tree), 10)
    assert keep.tolist() == list(range(11))
    assert sorted(zip(*np.nonzero(np.triu(pruned, 1)))) == [(i, i + 1) for i in range(10)]
    # Fewer nodes than minimal_branch_len: the loop-closed tree is returned unchanged.
    small = _adjacency(5, [(0, 1), (1, 2), (2, 3), (3, 4)])
    assert _prune_tree(small, small, 10) is small


def test_singletons_collision_and_seed():
    x = frame([[0., 0.], [1., 1.], [1., 1.]])
    x.index = ['Y_1', 'b', 'c']
    p = [0, 2, 2]
    a = learn_monocle3_graph(x, partitions=p, random_seed=23)
    b = learn_monocle3_graph(x, partitions=p, random_seed=23)
    pd.testing.assert_frame_equal(a['nodes'], b['nodes'])
    r = order_monocle3_cells(a, root_cells=['Y_1', 'b'])
    assert np.isfinite(r['pseudotime']).all().all()
    assert a['parameters']['seed'] == 23


def test_anndata_facade_preservation_and_draw():
    import anndata as ad
    from sctidy.core.tidy_object import sctidy_object
    x = frame(np.c_[np.linspace(0, 3, 20), np.zeros(20)])
    a = ad.AnnData(np.arange(60).reshape(20, 3), obs=pd.DataFrame({'p': [0]*20,
        'meta': pd.Categorical(['a', None]*10)}, index=x.index))
    a.layers['counts'] = a.X.copy(); a.obsm['X_test'] = x.to_numpy()
    wrapped = sctidy_object(a).learn_monocle3_graph(reduction='test', partitions='p', n_centers=5)
    ordered = wrapped.order_monocle3_cells(root_cells=['c0'])
    assert 'monocle3_graph' not in a.uns
    np.testing.assert_array_equal(ordered.adata.X, a.X)
    np.testing.assert_array_equal(ordered.adata.layers['counts'], a.layers['counts'])
    np.testing.assert_array_equal(ordered.adata.obsm['X_test'], a.obsm['X_test'])
    pd.testing.assert_frame_equal(ordered.meta[a.obs.columns], a.obs)
    fig = plot_monocle3_graph(ordered.adata.uns['monocle3_graph'], ordered.adata.uns['monocle3_ordering']).draw()
    assert len(fig.axes) == 1
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_graph_survives_h5ad_round_trip(tmp_path):
    # anndata stores the per-cell Series of uns['monocle3_graph'] as one-column DataFrames.
    import anndata as ad
    from sctidy.trajectory.monocle3_graph_test import run_monocle3_graph_test
    rng = np.random.default_rng(5); t = np.linspace(0, 10, 120)
    a = ad.AnnData(rng.poisson(2, (120, 6)).astype(float),
                   obs=pd.DataFrame({'monocle3_size_factor': 1.}, index=[f'c{i}' for i in range(120)]))
    a.obsm['X_umap'] = np.c_[t, np.sin(t) + rng.normal(scale=.1, size=120)]
    g = learn_monocle3_graph(a, reduction='umap')
    g.write_h5ad(tmp_path / 'g.h5ad')
    back = ad.read_h5ad(tmp_path / 'g.h5ad')
    assert isinstance(back.uns['monocle3_graph']['closest_node'], pd.DataFrame)
    want = order_monocle3_cells(g, root_cells=['c0'])
    got = order_monocle3_cells(back, root_cells=['c0'])
    np.testing.assert_array_equal(got.obs['monocle3_pseudotime'], want.obs['monocle3_pseudotime'])
    pd.testing.assert_frame_equal(
        run_monocle3_graph_test(back, source='X', reduction='umap', neighbor_graph='principal_graph', k=5),
        run_monocle3_graph_test(g, source='X', reduction='umap', neighbor_graph='principal_graph', k=5))


@pytest.mark.parametrize('kwargs', [{'sigma': 0}, {'gamma': -1}, {'max_iter': 0}, {'max_iter': 1.2}, {'tol': np.nan}])
def test_fit_validation(kwargs):
    with pytest.raises(ValueError): fit_monocle3_simpleppt([[0, 0]], [[0, 0]], **kwargs)


def test_roots_and_missing_labels_rejected():
    x = frame([[0., 0.], [1., 1.], [2., 2.]])
    with pytest.raises(ValueError): learn_monocle3_graph(x, partitions=[0, None, 0])
    g = learn_monocle3_graph(x)
    for kw in [{}, {'root_cells': []}, {'root_cells': ['bad']}, {'root_pr_nodes': ['bad']},
               {'root_cells': ['c0'], 'root_pr_nodes': ['Y_1']}]:
        with pytest.raises(ValueError): order_monocle3_cells(g, **kw)


def test_one_function_accepts_frames_and_objects():
    import anndata as ad
    from sctidy.core.tidy_object import sctidy_object
    x = frame(np.c_[np.linspace(0, 3, 20), np.zeros(20)])
    a = ad.AnnData(np.ones((20, 2)), obs=pd.DataFrame({'p': [0]*20}, index=x.index))
    a.obsm['X_test'] = x.to_numpy()
    plain = learn_monocle3_graph(x, partitions=a.obs['p'], n_centers=5)
    stored = learn_monocle3_graph(a, reduction='test', partitions='p', n_centers=5)
    assert isinstance(stored, sctidy_object) and 'monocle3_graph' not in a.uns
    np.testing.assert_allclose(stored.uns['monocle3_graph']['nodes'].to_numpy(), plain['nodes'].to_numpy())
    wrapped = learn_monocle3_graph(sctidy_object(a), reduction='test', partitions=a.obs['p'], n_centers=5)
    assert isinstance(wrapped, sctidy_object)
    ordered = order_monocle3_cells(stored, root_cells=['c0'])
    pd.testing.assert_series_equal(ordered.obs['monocle3_pseudotime'],
        order_monocle3_cells(plain, root_cells=['c0'])['pseudotime']['Pseudotime'], check_names=False)
    assert isinstance(order_monocle3_cells(wrapped, root_cells=['c0']), sctidy_object)
    with pytest.raises(ValueError, match="use reduction='test'"):
        learn_monocle3_graph(a, reduction='X_test')
    with pytest.raises(ValueError, match='reduction is required'):
        learn_monocle3_graph(a)
    with pytest.raises(ValueError, match='only to AnnData'):
        learn_monocle3_graph(x, reduction='test')
    with pytest.raises(ValueError, match='obs column names'):
        learn_monocle3_graph(x, partitions='p')
    with pytest.raises(ValueError, match="column 'q' is not in obs"):
        learn_monocle3_graph(a, reduction='test', partitions='q')
    with pytest.raises(ValueError, match='only to AnnData'):
        order_monocle3_cells(plain, root_cells=['c0'], inplace=True)
    with pytest.raises(ValueError, match='run learn_monocle3_graph first'):
        order_monocle3_cells(a, root_cells=['c0'])
