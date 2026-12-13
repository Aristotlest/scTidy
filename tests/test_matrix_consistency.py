"""Cross-module regression for noncanonical storage and floating constants."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy._utils._matrix import _dense_values
from sctidy.core.single_cell import fetch_data
from sctidy.core.verbs import fetch
from sctidy.spatial.analysis import spatial_autocorrelation
from sctidy.stats.sample_density import normalize_chi_squared


@pytest.mark.parametrize('layout', ['csr', 'csc'])
def test_integer_duplicates_match_logical_matrix(layout):
    x = sparse.csr_matrix((np.array([150, 150, 20, 40, 130, 120, 30], dtype=np.uint8),
                           np.zeros(7, int), np.array([0, 2, 3, 4, 5, 6, 7])), shape=(6, 2)).asformat(layout)
    expected = np.array([[300, 0], [20, 0], [40, 0], [130, 0], [120, 0], [30, 0]])
    before = x.data.copy()

    def run(matrix):
        a = ad.AnnData(matrix, var=pd.DataFrame(index=['g', 'h']))
        a.obs['library'] = 'L'
        a.obsp['w'] = sparse.diags([np.ones(5)] * 2, [-1, 1], format='csr')
        assert fetch(a, ['g'], source='X').iloc[0, 0] == 300
        assert fetch_data(a, feature_ids=['g'], source='X')['gene:g'].iloc[0] == 300
        return spatial_autocorrelation(a, source='X', graph_key='w', library_column='library',
                                       features=['g', 'h'], n_permutations=99, random_seed=42)

    actual = run(x)
    pd.testing.assert_frame_equal(actual, run(expected))
    assert actual.morans_I.iloc[0] == pytest.approx(-.28414779499404047)
    zeros = run(np.column_stack([expected[:, 0], np.full(6, .1)]))
    assert zeros.iloc[1][['morans_I', 'p_value', 'fdr']].isna().all()
    y = sparse.csr_matrix((np.array([150, 150, 50, 5, 100], dtype='uint8'),
                           [0, 0, 1, 0, 1], [0, 3, 5]), shape=(2, 2)).asformat(layout)
    assert not y.has_canonical_format
    np.testing.assert_allclose(normalize_chi_squared(y), normalize_chi_squared(np.array([[300, 50], [5, 100]])))
    np.testing.assert_array_equal(before, x.data)
    assert not x.has_canonical_format


def test_extreme_integers_and_complex_counts():
    x = sparse.csr_matrix(([np.iinfo(np.int64).max, 1], [0, 0], [0, 2]), shape=(1, 1))
    with pytest.raises(OverflowError):
        _dense_values(x)
    with pytest.raises(TypeError):
        normalize_chi_squared(pd.DataFrame([[2 + 1j]]))


def test_neighbor_blocks_keep_exact_ties_and_release_workspaces(monkeypatch):
    from scipy.spatial.distance import cdist
    from sctidy._utils import _neighbors
    rng = np.random.default_rng(35)
    data = rng.integers(-2, 3, (155, 4))
    queries = data[:23]
    distances = cdist(queries, data)
    expected = np.argsort(distances, axis=1, kind='stable')[:, :8]
    monkeypatch.setattr(_neighbors, '_KNN_BLOCK', 340)
    ix, d = _neighbors._knn(data, queries, 8)
    np.testing.assert_array_equal(ix, expected)
    np.testing.assert_array_equal(d, np.take_along_axis(distances, expected, axis=1))
    assert ix.base is None and d.base is None


def test_blocked_projection_matches_dense_reference(monkeypatch):
    from sctidy.stats import sample_density as density
    rng = np.random.default_rng(48)
    matrix = rng.normal(size=(71, 15))
    a = ad.AnnData(sparse.csr_matrix(matrix))
    load = pd.DataFrame(rng.normal(size=(15, 3)), index=a.var_names)
    monkeypatch.setattr(density, '_block_rows', lambda *args, **kwargs: 4)
    out = density.project_cell_embeddings(a, a[:30], query_source='X', reference_source='X',
                                           loadings=load)
    expected = (matrix - matrix[:30].mean(axis=0)) / matrix[:30].std(axis=0, ddof=1)
    np.testing.assert_allclose(out, np.minimum(expected, 10) @ load.values, atol=1e-13)
