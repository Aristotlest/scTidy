"""Synthetic contract and independent SciPy/hand-calculated oracles."""
import copy
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse, stats
from sctidy.pp.feature_statistics import feature_cv
from sctidy.core.tidy_object import sctidy_object


def fixture(storage=np.asarray):
    x = np.array([[0, 0, 5, np.nan, 3, -1, -2],
                  [2, 0, 5, np.nan, np.nan, 1, -4],
                  [4, 0, 5, np.nan, np.nan, np.nan, -6],
                  [np.nan, 0, 5, np.nan, np.nan, np.nan, np.nan]])
    a = ad.AnnData(storage(x), var=pd.DataFrame(index=list('abcdefg')))
    a.obs['nested'] = [{'v': [1]} for _ in range(4)]
    a.uns['nested'] = {'v': [1]}
    return a


@pytest.mark.parametrize('storage', [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_known_values_oracle_and_unchanged(storage):
    a = fixture(storage)
    before = copy.deepcopy(a)
    result = feature_cv(a, source='X')
    assert result.feature_id.tolist() == list('abcdefg')
    assert result.n_obs.tolist() == [4] * 7
    assert result.n_valid.tolist() == [3, 4, 4, 0, 1, 2, 3]
    assert result.status.tolist() == ['ok', 'zero_mean', 'ok', 'all_missing',
                                      'insufficient_observations', 'zero_mean', 'negative_mean']
    np.testing.assert_allclose(result.cv, [1, np.nan, 0, np.nan, np.nan, np.nan, -.5], equal_nan=True)
    assert result.loc[0, 'mean'] == 2 and result.loc[0, 'sd'] == 2
    assert result.loc[4, 'mean'] == 3 and np.isnan(result.loc[4, 'sd'])
    x = a.X.toarray() if sparse.issparse(a.X) else a.X
    for j in [0, 2, 6]:
        assert result.cv[j] == pytest.approx(stats.variation(x[:, j], ddof=1, nan_policy='omit'))
    pd.testing.assert_frame_equal(a.obs, before.obs)
    pd.testing.assert_frame_equal(a.var, before.var)
    assert a.uns == before.uns
    if sparse.issparse(a.X):
        for attr in ['data', 'indices', 'indptr']:
            np.testing.assert_array_equal(getattr(a.X, attr), getattr(before.X, attr))
    else:
        np.testing.assert_array_equal(a.X, before.X)


def test_source_raw_axis_facade_order_and_metadata():
    a = fixture()
    a.layers['counts'] = a.X.copy()
    a.raw = a.copy()
    a = a[:, ['c', 'a']].copy()
    a.raw.var['meta'] = [{'v': [1]} for _ in range(7)]
    before = a.copy()
    result = feature_cv(sctidy_object(a), source='raw', feature_ids=['g', 'a'])
    assert result.feature_id.tolist() == ['g', 'a']
    np.testing.assert_allclose(result.cv, [-.5, 1])
    assert feature_cv(a, source='layer:counts').feature_id.tolist() == ['c', 'a']
    pd.testing.assert_frame_equal(a.raw.var, before.raw.var)
    np.testing.assert_array_equal(a.raw.X, before.raw.X)
    np.testing.assert_array_equal(a.layers['counts'], before.layers['counts'])
    result.loc[0, 'mean'] = 123
    np.testing.assert_array_equal(a.X, before.X)


@pytest.mark.parametrize('storage', [sparse.csr_matrix, sparse.csc_matrix])
def test_duplicates_do_not_mutate_or_overflow_integer(storage):
    # Duplicate int8 entries must be promoted before summation (100+100=200).
    c = sparse.csc_matrix((np.array([100, 100, 0, 4], dtype=np.int8),
                           np.array([0, 0, 1, 2]), np.array([0, 4])), shape=(3, 1))
    if storage is sparse.csr_matrix:
        c = c.tocsr()
    a = ad.AnnData(c)
    before = (c.data.copy(), c.indices.copy(), c.indptr.copy())
    r = feature_cv(a, source='X')
    assert r['mean'][0] == pytest.approx(68)
    assert r.cv[0] == pytest.approx(stats.variation([200., 0, 4], ddof=1))
    for current, prior in zip([c.data, c.indices, c.indptr], before):
        np.testing.assert_array_equal(current, prior)


@pytest.mark.parametrize('storage', [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
@pytest.mark.parametrize('dtype', [bool, complex])
def test_original_dtype_rejected(storage, dtype):
    a = ad.AnnData(storage(np.ones((3, 2), dtype=dtype)))
    with pytest.raises(ValueError, match='dtype'):
        feature_cv(a, source='X')


@pytest.mark.parametrize('x', [np.array([[np.inf], [1.]]), np.array([[1e308], [1e308]]),
                              np.array([[-1e308], [1e308]])])
@pytest.mark.parametrize('storage', [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_nonfinite_inputs_and_outputs(x, storage):
    with pytest.raises(ValueError, match='Inf|non-finite|overflow'):
        feature_cv(ad.AnnData(storage(x)), source='X')


def test_budget_and_dtype_before_scan_copy_or_slice(monkeypatch):
    a = fixture(sparse.csr_matrix)
    def trap(*args, **kwargs):
        raise AssertionError('matrix accessed before preflight')
    monkeypatch.setattr(sparse.csr_matrix, '__getitem__', trap)
    monkeypatch.setattr(sparse.csr_matrix, 'copy', trap)
    monkeypatch.setattr(np, 'isinf', trap)
    with pytest.raises(ValueError, match='max_values'):
        feature_cv(a, source='X', max_values=3)
    a._X = sparse.csr_matrix(np.ones((4, 7), dtype=bool))
    with pytest.raises(ValueError, match='dtype'):
        feature_cv(a, source='X')


@pytest.mark.parametrize('storage', [sparse.csr_matrix, sparse.csc_matrix])
def test_only_per_feature_densification(storage, monkeypatch):
    a = fixture(storage)
    original = storage.toarray
    def bounded(self, *args, **kwargs):
        assert self.shape == (4, 1)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(storage, 'toarray', bounded)
    assert len(feature_cv(a, source='X', feature_ids=['g', 'a'], max_values=8)) == 2


@pytest.mark.parametrize('ids', [['a', 'a'], ['absent'], [], 'a'])
def test_invalid_ids(ids):
    with pytest.raises(ValueError):
        feature_cv(fixture(), source='X', feature_ids=ids)


@pytest.mark.parametrize('budget', [True, np.bool_(True), -1, 1.5, None])
def test_invalid_budget(budget):
    with pytest.raises(ValueError, match='max_values'):
        feature_cv(fixture(), source='X', max_values=budget)


def test_backed_and_invalid_input_source(tmp_path):
    a = fixture()
    a.obs = pd.DataFrame(index=a.obs_names)
    a.write_h5ad(tmp_path / 'synthetic.h5ad')
    b = ad.read_h5ad(tmp_path / 'synthetic.h5ad', backed='r')
    try:
        with pytest.raises(ValueError, match='in-memory'):
            feature_cv(b, source='X')
    finally:
        b.file.close()
    for source in ['raw', 'layer:absent', 'counts', None]:
        with pytest.raises(ValueError, match='source'):
            feature_cv(a, source=source)
    with pytest.raises(TypeError):
        feature_cv(np.ones((2, 2)), source='X')
    # source=None needs a registered counts source; this plain AnnData has none
    with pytest.raises(ValueError, match='source'):
        feature_cv(a)
    with pytest.raises(TypeError):
        feature_cv(np.ones((2, 2)))
    a.var_names = ['a'] * 7
    with pytest.raises(ValueError, match='unique'):
        feature_cv(a, source='X')


@pytest.mark.parametrize('storage', [sparse.csr_matrix, sparse.csc_matrix])
def test_duplicate_nan_zero_and_overflow(storage):
    # Construct in each storage directly: never canonicalize the test fixture.
    if storage is sparse.csc_matrix:
        x = storage((np.array([1., np.nan, 0., 2.]), [0, 0, 1, 2], [0, 4]), shape=(3, 1))
    else:
        x = storage((np.array([1., np.nan, 0., 2.]), [0, 0, 0, 0], [0, 2, 3, 4]), shape=(3, 1))
    before = x.data.copy()
    r = feature_cv(ad.AnnData(x), source='X')
    assert r.n_valid[0] == 2 and r['mean'][0] == 1
    assert r.cv[0] == pytest.approx(np.sqrt(2))
    np.testing.assert_array_equal(x.data, before)
    x.data[:2] = 1e308
    with np.errstate(over='ignore'):
        with pytest.raises(ValueError, match='overflow|non-finite'):
            feature_cv(ad.AnnData(x), source='X')


def test_dense_budget_before_scan_copy_or_slice(monkeypatch):
    class Trap(np.ndarray):
        def __getitem__(self, key):
            raise AssertionError('dense matrix sliced before budget')
        def copy(self, *args, **kwargs):
            raise AssertionError('dense matrix copied before budget')
    a = ad.AnnData(np.ones((4, 3)).view(Trap))
    def trap(*args, **kwargs):
        raise AssertionError('values scanned before budget')
    monkeypatch.setattr(np, 'isinf', trap)
    with pytest.raises(ValueError, match='max_values'):
        feature_cv(a, source='X', max_values=11)


def test_view_budget_before_matrix_property(monkeypatch):
    a = fixture(sparse.csr_matrix)[:, :2]
    def trap(self):
        raise AssertionError('AnnData.X accessed before budget')
    monkeypatch.setattr(ad.AnnData, 'X', property(trap))
    with pytest.raises(ValueError, match='max_values'):
        feature_cv(a, source='X', max_values=1)


def test_random_oracle_all_storages():
    rng = np.random.default_rng(42)
    x = rng.normal(2, 3, size=(23, 9))
    x[rng.random(x.shape) < .3] = 0
    x[rng.random(x.shape) < .1] = np.nan
    expected = stats.variation(x, axis=0, ddof=1, nan_policy='omit')
    for storage in [np.asarray, sparse.csr_matrix, sparse.csc_matrix]:
        r = feature_cv(ad.AnnData(storage(x)), source='X')
        np.testing.assert_allclose(r.cv, expected)
        np.testing.assert_allclose(r['mean'], np.nanmean(x, axis=0))
        np.testing.assert_allclose(r.sd, np.nanstd(x, axis=0, ddof=1))


def test_empty_observations_and_features():
    a = ad.AnnData(np.empty((0, 2)))
    r = feature_cv(a, source='X', max_values=0)
    assert r.status.tolist() == ['all_missing'] * 2
    assert (r.n_valid == 0).all()
    assert feature_cv(ad.AnnData(np.empty((3, 0))), source='X').empty


def test_invert_features_budget_and_order():
    a = fixture()
    default = feature_cv(a, source='X')
    for options in (dict(invert=False), dict(feature_ids=[], invert=True)):
        pd.testing.assert_frame_equal(default, feature_cv(a, source='X', **options))
    options = dict(source='X', feature_ids=list('fecabf'), invert=True)
    expected = feature_cv(a, source='X', feature_ids=['d', 'g'])
    pd.testing.assert_frame_equal(feature_cv(a, **options, max_values=8), expected)
    pd.testing.assert_frame_equal(sctidy_object(a).feature_cv(**options), expected)
    with pytest.raises(ValueError, match='max_values'):
        feature_cv(a, source='X', feature_ids=['a'], invert=True, max_values=23)
    for ids in (None, a.var_names, ['unknown']):
        with pytest.raises(ValueError):
            feature_cv(a, source='X', feature_ids=ids, invert=True)
    with pytest.raises(TypeError):
        feature_cv(a, source='X', feature_ids=[], invert=1)
