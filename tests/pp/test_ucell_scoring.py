import anndata as ad
import numpy as np
import pandas as pd
import importlib.util
import pytest
from scipy import sparse

from sctidy.core.tidy_object import sctidy_object
from sctidy.pp.ucell_scoring import add_ucell_score

needs_pyucell = pytest.mark.skipif(importlib.util.find_spec('pyucell') is None, reason='optional upstream pyucell (oracle) not installed')


def _adata(matrix, genes=('A', 'B', 'C')):
    return ad.AnnData(matrix, obs=pd.DataFrame({'keep': [1, 2]}, index=['c1', 'c2']),
                      var=pd.DataFrame(index=list(genes)))


@pytest.mark.parametrize('store', [True, False])
def test_ucell_duplicate_coordinates(store):
    x = sparse.csr_matrix((np.array([150, 150, 100, 20], dtype=np.uint8),
                           [0, 0, 1, 2], [0, 4]), shape=(1, 3))
    out = add_ucell_score(ad.AnnData(x), signatures={'s': ['0']}, max_rank=3, store_ranks=store)
    assert out.obs.s_UCell.iloc[0] == 1.0
    assert x.data.tolist() == [150, 150, 100, 20]


@needs_pyucell
def test_ucell_matches_direct_backend_on_x_and_preserves_copy():
    import pyucell
    a = _adata(np.array([[1., 2., 0.], [0., 3., 4.]]))
    expected = a.copy()
    pyucell.compute_ucell_scores(expected, {'s': ['A+', 'C-']}, max_rank=3,
                                 ties_method='average', missing_genes='impute',
                                 chunk_size=500, w_neg=1., suffix='_UCell',
                                 n_jobs=1, device='cpu')
    result = add_ucell_score(a, signatures={'s': ['A+', 'C-']}, max_rank=3)
    np.testing.assert_allclose(result.obs['s_UCell'], expected.obs['s_UCell'])
    assert 's_UCell' not in a.obs
    assert result.obs['keep'].tolist() == [1, 2]


@pytest.mark.parametrize('matrix', [
    sparse.csr_matrix([[1., 0., 2.], [0., 3., 1.]]),
    sparse.csc_matrix([[1., 0., 2.], [0., 3., 1.]]),
    np.array([[1., 0., 2.], [0., 3., 1.]]),
])
def test_ucell_matrix_storage_and_layer(matrix):
    a = _adata(matrix)
    a.layers['counts'] = matrix.copy()
    result = add_ucell_score(a, source='layer:counts', signatures={'s': ['A', 'B']})
    assert result.obs['s_UCell'].notna().all()
    assert sparse.issparse(result.X) == sparse.issparse(a.X)


def test_ucell_raw_axis_and_container_inplace():
    a = _adata(np.ones((2, 3)))
    raw = ad.AnnData(np.array([[2., 0.], [0., 3.]]), obs=a.obs.copy(),
                    var=pd.DataFrame(index=['R1', 'R2']))
    a.raw = raw
    result = add_ucell_score(a, source='raw', signatures={'s': ['R1', 'R2']})
    assert 's_UCell' in result.obs
    assert 's_UCell' not in a.obs
    obj = sctidy_object(a)
    assert add_ucell_score(obj, signatures={'s': ['A']}, inplace=True) is obj
    assert 's_UCell' in obj.adata.obs


def test_ucell_validation_and_collision():
    a = _adata(np.ones((2, 3)))
    with pytest.raises(ValueError, match='nonnegative'):
        add_ucell_score(_adata(np.array([[1., -1., 0.], [0., 1., 1.]])), signatures={'s': ['A']})
    with pytest.raises(ValueError, match='repeats'):
        add_ucell_score(a, signatures={'s': ['A+', 'A+']})
    with pytest.raises(ValueError, match='conflict'):
        add_ucell_score(a, signatures={'s': ['A+', 'A-']})
    with pytest.raises(ValueError, match='no genes'):
        add_ucell_score(a, signatures={'s': ['Z']})
    add_ucell_score(a, signatures={'s': ['A']}, inplace=True)
    with pytest.raises(ValueError, match='exists'):
        add_ucell_score(a, signatures={'s': ['A']}, overwrite=False, inplace=True)
    add_ucell_score(a, signatures={'s': ['A']}, overwrite=True, inplace=True)


def test_ucell_preserves_one_suffix_parse_for_feature_ids():
    a = _adata(np.ones((2, 2)), genes=('A+', 'B'))
    result = add_ucell_score(a, signatures={'s': ['A++']}, max_rank=2)
    assert result.obs['s_UCell'].notna().all()
    with pytest.raises(ValueError, match='no genes'):
        add_ucell_score(_adata(np.ones((2, 2)), genes=('A', 'B')), signatures={'s': ['A++']})
    with pytest.raises(ValueError, match='whitespace'):
        add_ucell_score(a, signatures={'s': [' A+']})


def test_ucell_rejects_mapping_dataframe_and_complex_expression():
    a = _adata(np.ones((2, 3)))
    with pytest.raises(TypeError, match='gene sequence'):
        add_ucell_score(a, signatures={'s': {'A': 1}})
    with pytest.raises(TypeError, match='gene sequence'):
        add_ucell_score(a, signatures={'s': pd.DataFrame({'gene': ['A']})})
    with pytest.raises(ValueError, match='nonnegative'):
        add_ucell_score(_adata(np.array([[4 + 9j, 1, 0], [0, 1, 1]])), signatures={'s': ['A']})


def test_documented_parameters_forwarded_and_overwrite_is_not_inplace(monkeypatch):
    from sctidy._vendor import pyucell
    seen = {}

    def backend(work, **kwargs):
        seen.update(kwargs)
        np.testing.assert_array_equal(work.X, [[5., 0., 2.], [1., 3., 0.]])
        work.obs['s_score'] = [0., .25]

    monkeypatch.setattr(pyucell, 'compute_ucell_scores', backend)
    a = _adata(np.ones((2, 3)))
    a.layers['counts'] = np.array([[5., 0., 2.], [1., 3., 0.]])
    a.obs['s_score'] = [9., 9.]
    obj = sctidy_object(a)
    out = add_ucell_score(obj, signatures={'s': ['A+', 'B-', 'absent']},
        source='layer:counts', max_rank=7, chunk_size=2, n_jobs=1,
        w_neg=.5, missing_genes='skip', suffix='_score', overwrite=True)
    assert isinstance(out, sctidy_object) and out is not obj
    np.testing.assert_array_equal(obj.adata.obs.s_score, [9., 9.])
    np.testing.assert_array_equal(out.adata.obs.s_score, [0., .25])
    assert seen == dict(signatures={'s': ['A+', 'absent', 'B-']}, max_rank=7,
        ties_method='average', missing_genes='skip', chunk_size=2,
        w_neg=.5, suffix='_score', n_jobs=1, device='cpu')
    # Only n_jobs=1 is supported in this release.
    with pytest.raises(ValueError, match='n_jobs=2: multi-threaded'):
        add_ucell_score(obj, signatures={'s': ['A+']}, source='layer:counts', n_jobs=2, overwrite=True)


@pytest.mark.parametrize('keyword', ['genes', 'core_count', 'negative_weight', 'layer'])
def test_r_only_keywords_are_not_silent_aliases(keyword):
    with pytest.raises(TypeError, match=keyword):
        add_ucell_score(_adata(np.ones((2, 3))), signatures={'s': ['A']}, **{keyword: 1})
