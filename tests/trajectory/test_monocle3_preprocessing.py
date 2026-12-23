import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import anndata as ad
from sctidy.trajectory.monocle3_preprocessing import preprocess_monocle3_cds, reduce_monocle3_dimension
from sctidy.trajectory.monocle3_clustering import cluster_monocle3_cells, compute_monocle3_partitions
from sctidy.core.tidy_object import sctidy_object


def fixture(sparse_input=False):
    rng = np.random.default_rng(31)
    counts = rng.poisson(rng.uniform(1, 10, (48, 16))).astype(float)
    a = ad.AnnData(np.full(counts.shape, -7.),
                   obs=pd.DataFrame({'missing': pd.array([None, 2]*24, dtype='Int64'),
                       'group': pd.Categorical(['a', None]*24, categories=['a','unused'])},
                       index=[f'c{i}' for i in range(48)]),
                   var=pd.DataFrame({'symbol': [None]+['gene']*15}, index=[f'g{i}' for i in range(16)]))
    a.layers['counts'] = sparse.csr_matrix(counts) if sparse_input else counts
    a.obsm['X_pca'] = np.ones((48, 3))
    return a, counts


@pytest.mark.parametrize('method', ['PCA', 'LSI'])
def test_dense_sparse_seed_and_reference(method):
    a, counts = fixture(); b, _ = fixture(True)
    out = preprocess_monocle3_cds(a, source='layer:counts', method=method, n_dims=4)
    other = preprocess_monocle3_cds(b, source='layer:counts', method=method, n_dims=4)
    key = 'X_monocle3_'+method.lower()
    np.testing.assert_allclose(out.obsm[key], other.obsm[key], atol=1e-8)
    np.testing.assert_array_equal(a.X, -7*np.ones(counts.shape))
    np.testing.assert_array_equal(a.layers['counts'], counts)
    np.testing.assert_array_equal(out.obsm['X_pca'], a.obsm['X_pca'])
    pd.testing.assert_frame_equal(out.obs[a.obs.columns], a.obs)
    pd.testing.assert_frame_equal(out.var, a.var)
    assert 'monocle3_preprocessing' not in a.uns
    sf = counts.sum(1)/np.exp(np.log(counts.sum(1)).mean())
    np.testing.assert_allclose(out.obs.monocle3_size_factor, sf)
    x = np.log2(counts/sf[:, None]+1)
    if method == 'PCA':
        x = (x-x.mean(0))/x.std(0, ddof=1)
    else:
        x = np.log1p(x/x.sum(1)[:, None]*1e5)*np.log1p(len(x)/(x > 0).sum(0))
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    np.testing.assert_allclose(out.uns['monocle3_preprocessing']['singular_values'], s[:4], atol=1e-8)
    expected = x @ vt[:4].T
    np.testing.assert_allclose(out.obsm[key] @ out.obsm[key].T, expected @ expected.T, atol=1e-7)
    if method == 'PCA':
        assert out.uns['monocle3_preprocessing']['explained_variance_ratio'].sum() < 1
    with pytest.raises(ValueError, match='exists'):
        preprocess_monocle3_cds(out, source='layer:counts', method=method, n_dims=4)


def test_sparse_never_densifies_and_rng_unchanged(monkeypatch):
    a, _ = fixture(True)
    def forbidden(*args, **kwargs):
        raise AssertionError('sparse densification forbidden')
    monkeypatch.setattr(sparse.csr_matrix, 'toarray', forbidden)
    monkeypatch.setattr(sparse.csr_matrix, 'todense', forbidden)
    np.random.seed(817)
    state = np.random.get_state()
    preprocess_monocle3_cds(a, source='layer:counts', n_dims=4)
    after = np.random.get_state()
    np.testing.assert_array_equal(state[1], after[1])
    assert state[2:] == after[2:]
    preprocess_monocle3_cds(a, source='layer:counts', method='LSI', n_dims=4)


def test_validation_atomic_and_alias():
    a, _ = fixture()
    with pytest.raises(ValueError):
        preprocess_monocle3_cds(a, source='layer:absent', inplace=True)
    assert 'monocle3_preprocessing' not in a.uns
    a.layers['counts'][0] = 0
    with pytest.raises(ValueError, match='libraries'):
        preprocess_monocle3_cds(a, source='layer:counts', n_dims=4, inplace=True)
    assert 'monocle3_size_factor' not in a.obs


def test_source_reads_x_or_named_layer_only():
    a, counts = fixture()
    layer = preprocess_monocle3_cds(a, source='layer:counts', n_dims=4)
    b = a.copy()
    b.X = counts.copy()
    x = preprocess_monocle3_cds(b, source='X', n_dims=4)
    np.testing.assert_allclose(x.obsm['X_monocle3_pca'], layer.obsm['X_monocle3_pca'], atol=1e-10)
    assert x.uns['monocle3_preprocessing']['source'] == 'X'
    assert layer.uns['monocle3_preprocessing']['source'] == 'layer:counts'
    for bad in ('counts', 'raw', 'layer:absent'):
        with pytest.raises(ValueError, match="source must be 'X' or 'layer:<key>'"):
            preprocess_monocle3_cds(a, source=bad, n_dims=4)
    # source=None reads the registry (2026-12-17); this fixture registers no counts source.
    with pytest.raises(ValueError, match="kind='counts'"):
        preprocess_monocle3_cds(a, source=None, n_dims=4)


@pytest.mark.parametrize('method', ['leiden', 'louvain'])
def test_clustering_seed(method):
    a, _ = fixture()
    a.obsm['test'] = np.random.default_rng(2).normal(size=(48, 3))
    x = cluster_monocle3_cells(a, reduction='test', k=5, weight=True, cluster_method=method)
    y = cluster_monocle3_cells(a, reduction='test', k=5, weight=True, cluster_method=method)
    pd.testing.assert_series_equal(x.obs.monocle3_clusters, y.obs.monocle3_clusters)
    nn = x.uns['monocle3_clustering']['neighbors']
    assert all(i not in row for i, row in enumerate(nn))
    with pytest.raises(ValueError, match='exists'):
        cluster_monocle3_cells(x, reduction='test', k=5)
    pd.testing.assert_frame_equal(x.obs[a.obs.columns], a.obs)


def test_duplicate_coordinates_and_isolated_partitions():
    import igraph as ig
    a, _ = fixture(); a.obsm['same'] = np.ones((48, 2))
    out = cluster_monocle3_cells(a, reduction='same', k=3)
    assert all(i not in row for i, row in enumerate(out.uns['monocle3_clustering']['neighbors']))
    g = ig.Graph(n=6, edges=[(0,1), (1,2), (3,4), (4,5)])
    parts = compute_monocle3_partitions(g, [0,0,0,1,1,1])
    np.testing.assert_array_equal(parts['partitions'], [1,1,1,2,2,2])


def test_partition_holm_counts_isolated_cluster_entries_as_r():
    # R compute_partitions (monocle3 1.4.27, r46): pnorm_over_mat gives p = 0 for the K x K
    # entries of a cluster without inter-cluster links (zero variance and zero centred value);
    # Holm then ranks them first. Constants from the R run of this graph.
    import igraph as ig
    rng = np.random.default_rng(4)
    mem = np.repeat(np.arange(1, 7), 20); edges = []
    for c in range(6):
        ids = np.flatnonzero(mem == c + 1)
        edges += [(int(a), int(b)) for a, b in zip(ids[:-1], ids[1:])]
    for a, b, w in [(1, 2, 6), (2, 3, 5), (3, 4, 4), (4, 5, 3), (1, 5, 1), (1, 3, 1)]:
        for _ in range(w):
            edges.append((int(rng.choice(np.flatnonzero(mem == a))), int(rng.choice(np.flatnonzero(mem == b)))))
    out = compute_monocle3_partitions(ig.Graph(n=len(mem), edges=edges), mem)
    links = out['links'].query('source < target').set_index(['source', 'target'])['adjusted_p_value']
    np.testing.assert_allclose([links[(0, 1)], links[(2, 3)], links[(3, 4)]],
                               [0.096627, 0.860787, 0.0693423], rtol=1e-5)
    np.testing.assert_array_equal([out['partitions'][mem == c][0] for c in range(1, 7)], [1, 2, 3, 4, 5, 6])


def test_umap_learn_order_plot():
    from sctidy.trajectory.monocle3_trajectory import plot_monocle3_graph
    a, _ = fixture(True)
    obj = sctidy_object(a).preprocess_monocle3_cds(source='layer:counts', n_dims=5)
    reduced = obj.reduce_monocle3_dimension(reduction='monocle3_pca', n_neighbors=7)
    again = reduce_monocle3_dimension(obj.adata, reduction='monocle3_pca', n_neighbors=7)
    np.testing.assert_array_equal(reduced.adata.obsm['X_monocle3_umap'], again.obsm['X_monocle3_umap'])
    clustered = reduced.cluster_monocle3_cells(reduction='monocle3_umap', k=7)
    learned = clustered.learn_monocle3_graph(reduction='monocle3_umap',
        partitions='monocle3_partitions', clusters='monocle3_clusters',
        n_centers=5, close_loop=False, prune_graph=False, max_iter=10)
    ordered = learned.order_monocle3_cells(root_cells=['c0'])
    fig = plot_monocle3_graph(ordered.adata.uns['monocle3_graph'], ordered.adata.uns['monocle3_ordering']).draw()
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)
    assert 'monocle3_pseudotime' not in learned.meta
    rerooted = ordered.order_monocle3_cells(root_pr_nodes=['Y_1'])
    assert rerooted is not ordered
    assert rerooted.adata.uns['monocle3_ordering']['root_pr_nodes'] == ['Y_1']
    assert rerooted.order_monocle3_cells(root_cells=['c0'], inplace=True) is rerooted
    pd.testing.assert_frame_equal(rerooted.meta, ordered.meta)
    pd.testing.assert_frame_equal(ordered.meta[a.obs.columns], a.obs)
