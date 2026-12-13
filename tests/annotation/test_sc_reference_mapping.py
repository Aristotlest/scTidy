"""Synthetic contracts; no real atlas or accuracy calibration claim."""
import copy

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.decomposition import PCA

from sctidy.annotation.label_prediction import fit_reference_mapping as fit, map_query_labels as map_labels
from sctidy.core.tidy_object import sctidy_object


def obj(x=None, labels=None):
    x = np.array([[0., 0.], [2., 0.], [8., 0.], [10., 0.]]) if x is None else x
    a = ad.AnnData(x, obs=pd.DataFrame(index=[f'c{i}' for i in range(x.shape[0])]),
                   var=pd.DataFrame(index=[f'g{i}' for i in range(x.shape[1])]))
    if labels is not None:
        a.obs['label'] = labels
    return a


def model(a=None, **kwargs):
    if a is None:
        a = obj(labels=[0, 0, 1, 1])
    return fit(a, label_column='label', source='X', genes=['g0', 'g1'],
               expression_scale='log_normalized', n_components=1, **kwargs)


def predict(q, m, **kwargs):
    return map_labels(q, reference_model=m, source='X', expression_scale='log_normalized',
                      k=kwargs.pop('k', 1), **kwargs)


def test_mapping_duplicate_coordinates():
    x = sparse.csr_matrix((np.array([150, 150, 100, 120, 120, 120, 60, 90], dtype=np.uint8),
                           [0, 0, 1, 0, 1, 0, 0, 1], [0, 3, 5, 6, 8]), shape=(4, 2))
    a = ad.AnnData(x)
    a.obs['label'] = list('AABB')
    model = fit(a, label_column='label', source='X', genes=['0', '1'],
                expression_scale='log_normalized', n_components=1)
    np.testing.assert_allclose(model['mean'], [150., 77.5])
    assert x.nnz == 8


def test_independent_hand_oracle_zero_tie_thresholds():
    m = model()
    q = obj(np.array([[0., 0.], [5., 0.], [9., 0.], [30., 0.]]))
    result = predict(q, m, k=2)['predictions']
    # Hand calculation in the single varying gene: nearest pairs (0,2),
    # (2,8), (8,10), (10,8). Middle query has a 1:1 vote tie.
    assert result.candidate_label.tolist() == [0, 0, 1, 1]
    assert result.accepted.tolist() == [True, False, True, True]
    assert result.support.tolist() == [1., .5, 1., 1.]
    assert result.margin.tolist() == [1., 0., 1., 1.]
    np.testing.assert_allclose(result.nearest_distance, [0, 3, 1, 20])
    assert pd.isna(result.predicted_label.iloc[1])
    assert type(result.predicted_label.iloc[0]) in (int, np.int64)
    assert predict(q, m, max_distance=2)['predictions'].reason.tolist() == [
        'accepted', 'max_distance', 'accepted', 'max_distance']
    low = predict(obj(np.array([[1., 0.]])), m, k=3, min_support=.8)['predictions']
    assert low.reason.iloc[0] == 'low_support'
    # Equal geometric distances at k boundary use original reference row order.
    assert predict(obj(np.array([[5., 0.]])), m)['predictions'].candidate_label.iloc[0] == 0


def test_reference_only_sklearn_and_batch_invariance():
    x = np.array([[0., 1., 2.], [2., 1., 1.], [7., 4., 2.], [9., 3., 0.]])
    a = obj(x, ['a', 'a', 'b', 'b'])
    m = fit(a, label_column='label', source='X', genes=a.var_names,
            expression_scale='log_normalized', n_components=2, random_seed=9)
    p = PCA(n_components=2, svd_solver='full', random_state=9).fit(x)
    np.testing.assert_allclose(m['components'], p.components_)
    np.testing.assert_allclose(m['reference_embedding'], p.transform(x))
    q = obj(np.array([[1., 2., 3.], [40., 50., 20.]]))
    r = predict(q, m)
    np.testing.assert_allclose(r['query_embedding'], p.transform(q.X))
    single = predict(q[:1].copy(), m, batch_size=1)
    np.testing.assert_allclose(single['query_embedding'], r['query_embedding'][:1])
    pd.testing.assert_frame_equal(single['predictions'], r['predictions'].iloc[:1])


@pytest.mark.parametrize('storage', ['dense', 'csr'])
@pytest.mark.parametrize('source', ['X', 'layer:log', 'raw'])
def test_axes_sources_and_facade(storage, source):
    a = obj(labels=pd.Categorical([0, 0, 2, 2], categories=[2, 0, 7], ordered=True))
    q = obj(np.array([[9., 0.]]))
    expected = predict(q, model(a))['predictions']
    for v in (a, q):
        if storage == 'csr':
            v.X = sparse.csr_matrix(v.X)
        if source == 'layer:log':
            v.layers['log'] = v.X.copy()
        if source == 'raw':
            raw = ad.AnnData(sparse.hstack([sparse.csr_matrix(v.X), sparse.csr_matrix(np.ones((v.n_obs, 1)))]).tocsr(),
                             obs=v.obs.copy(), var=pd.DataFrame(index=['g0', 'g1', 'extra']))
            v.raw = raw
    m = fit(sctidy_object(a), label_column='label', source=source, genes=['g1', 'g0'],
            expression_scale='log_normalized', n_components=1)
    q = q[:, ::-1].copy()
    r = map_labels(sctidy_object(q), reference_model=m, source=source,
                   expression_scale='log_normalized', k=1)
    pd.testing.assert_frame_equal(r['predictions'], expected)
    assert r['predictions'].predicted_label.cat.categories.tolist() == [2, 0, 7]


def test_nested_metadata_and_no_mutation():
    a = obj(labels=[0, 0, 'B', 'B'])
    q = obj(np.array([[1., 0.]]))
    for v in (a, q):
        v.obs['nested'] = [{'x': [1]} for _ in range(v.n_obs)]
        v.obs.attrs['meta'] = {'x': [2]}
        v.uns['keep'] = {'x': [3]}
        v.layers['counts'] = v.X.copy()
    original_a, original_q = a.copy(), q.copy()
    m = model(a)
    before = copy.deepcopy(m)
    r = predict(q, m)
    np.testing.assert_array_equal(a.X, original_a.X)
    np.testing.assert_array_equal(q.X, original_q.X)
    np.testing.assert_array_equal(m['components'], before['components'])
    pd.testing.assert_frame_equal(m['obs'], before['obs'])
    pd.testing.assert_frame_equal(a.obs, original_a.obs)
    pd.testing.assert_frame_equal(q.obs, original_q.obs)
    assert a.uns == original_a.uns and q.uns == original_q.uns
    np.testing.assert_array_equal(a.layers['counts'], original_a.layers['counts'])
    r['obs'].iloc[0]['nested']['x'].append(4)
    r['obs'].attrs['meta']['x'].append(4)
    assert q.obs.iloc[0]['nested']['x'] == [1]
    assert q.obs.attrs['meta']['x'] == [2]
    q.obs.iloc[0]['nested']['x'].append(5)
    assert r['obs'].iloc[0]['nested']['x'] == [1, 4]
    m['obs'].iloc[0]['nested']['x'].append(6)
    assert a.obs.iloc[0]['nested']['x'] == [1]
    a.obs.iloc[1]['nested']['x'].append(7)
    assert m['obs'].iloc[1]['nested']['x'] == [1]
    assert r['predictions'].predicted_label.iloc[0] == 0
    assert predict(obj(np.array([[9., 0.]])), m)['predictions'].predicted_label.iloc[0] == 'B'


@pytest.mark.parametrize('value', [np.nan, np.inf, -1.])
def test_bad_expression(value):
    a = obj(labels=[0, 0, 1, 1]); a.X[0, 0] = value
    with pytest.raises(ValueError, match='finite nonnegative'):
        model(a)
    with pytest.raises(ValueError, match='finite nonnegative'):
        predict(obj(np.array([[value, 0.]])), model())


@pytest.mark.parametrize('kwargs', [dict(k=0), dict(k=True), dict(k=1.5), dict(k=5),
    dict(min_support=True), dict(min_support=1.1), dict(min_support=np.nan),
    dict(max_distance=-1), dict(max_distance=np.inf), dict(batch_size=False),
    dict(max_dense_bytes=1.5)])
def test_query_parameters(kwargs):
    with pytest.raises(ValueError):
        predict(obj(np.array([[1., 0.]])), model(), **kwargs)


@pytest.mark.parametrize('kwargs', [dict(random_seed=True), dict(random_seed=-1), dict(random_seed=2**32),
    dict(n_components=2), dict(n_components=False), dict(max_dense_bytes=True)])
def test_fit_parameters(kwargs):
    a = obj(labels=[0, 0, 1, 1])
    args = dict(label_column='label', source='X', genes=['g0', 'g1'],
                expression_scale='log_normalized', n_components=1)
    args.update(kwargs)
    with pytest.raises(ValueError):
        fit(a, **args)


def test_invalid_axes_labels_scale_and_backed(tmp_path):
    for labels in ([0, 0, None, 1], [0, 0, 0, 0]):
        with pytest.raises(ValueError):
            model(obj(labels=labels))
    with pytest.raises(ValueError, match='variation|degenerate'):
        model(obj(np.ones((4, 2)), [0, 0, 1, 1]))
    m = model()
    q = obj(np.array([[1., 0.]]))
    with pytest.raises(ValueError, match='missing required'):
        predict(q[:, :1].copy(), m)
    for axis in ('obs_names', 'var_names'):
        a = obj(labels=[0, 0, 1, 1])
        setattr(a, axis, ['same'] * len(getattr(a, axis)))
        with pytest.raises(ValueError, match='unique'):
            model(a)
    with pytest.raises(ValueError, match='unique'):
        fit(obj(labels=[0, 0, 1, 1]), label_column='label', source='X',
            genes=['g0', 'g0'], expression_scale='log_normalized', n_components=1)
    with pytest.raises(ValueError, match='empty'):
        predict(q[:0].copy(), m)
    with pytest.raises(ValueError, match='expression_scale'):
        map_labels(q, reference_model=m, source='X', expression_scale='counts', k=1)
    path = tmp_path / 'backed.h5ad'; q.write_h5ad(path)
    backed = ad.read_h5ad(path, backed='r')
    try:
        with pytest.raises(ValueError, match='backed'):
            predict(backed, m)
    finally:
        backed.file.close()


def test_memory_guard_and_no_full_raw_densification(monkeypatch):
    a = obj(labels=[0, 0, 1, 1]); a.X = sparse.csr_matrix(a.X)
    original = sparse.csr_matrix.toarray
    calls = []
    def bounded(self, *args, **kwargs):
        calls.append(self.shape)
        assert self.shape[1] == 2
        return original(self, *args, **kwargs)
    monkeypatch.setattr(sparse.csr_matrix, 'toarray', bounded)
    with pytest.raises(ValueError, match='max_dense_bytes'):
        model(a, max_dense_bytes=1)
    assert calls == []
    m = model(a)
    q = obj(sparse.csr_matrix([[1., 0.], [9., 0.]]))
    q.raw = ad.AnnData(sparse.csr_matrix(np.ones((2, 100))), obs=q.obs.copy(),
                       var=pd.DataFrame(index=['g0', 'g1'] + [f'extra{i}' for i in range(98)]))
    calls.clear()
    with pytest.raises(ValueError, match='max_dense_bytes'):
        predict(q, m, max_dense_bytes=1)
    assert calls == []
    map_labels(q, reference_model=m, source='raw', expression_scale='log_normalized',
               k=1, batch_size=1)
    assert calls == [(1, 2), (1, 2)]


def test_nullable_labels_zero_duplicate_neighbors_and_full_model_unchanged():
    a = obj(np.array([[0., 0.], [0., 0.], [8., 0.], [10., 0.]]),
            pd.array([0, 1, 1, 1], dtype='Int64'))
    m = model(a)
    before = copy.deepcopy(m)
    q = obj(np.array([[0., 0.]]))
    one = predict(q, m)['predictions']
    assert one.predicted_label.iloc[0] == 0
    assert str(one.predicted_label.dtype) == 'Int64'
    tied = predict(q, m, k=2)['predictions']
    assert tied.reason.iloc[0] == 'vote_tie'
    assert tied.nearest_distance.iloc[0] == 0
    assert pd.isna(tied.predicted_label.iloc[0])
    assert tied.candidate_label.iloc[0] == 0
    for key in m:
        if isinstance(m[key], np.ndarray):
            np.testing.assert_array_equal(m[key], before[key])
        elif isinstance(m[key], pd.Series):
            pd.testing.assert_series_equal(m[key], before[key])
        elif isinstance(m[key], pd.DataFrame):
            pd.testing.assert_frame_equal(m[key], before[key])
        elif isinstance(m[key], pd.Index):
            pd.testing.assert_index_equal(m[key], before[key])
        else:
            assert m[key] == before[key]


def test_invalid_raw_axis_and_unselected_values():
    q = obj(np.array([[1., 0.]]))
    raw = ad.AnnData(np.array([[1., 0., np.nan]]), obs=q.obs.copy(),
                    var=pd.DataFrame(index=['g0', 'g1', 'unselected']))
    q.raw = raw
    r = map_labels(q, reference_model=model(), source='raw',
                   expression_scale='log_normalized', k=1)
    assert r['predictions'].accepted.iloc[0]
    raw.var_names = ['g0', 'g1', 'g1']
    q.raw = raw
    with pytest.raises(ValueError, match='unique'):
        map_labels(q, reference_model=model(), source='raw',
                   expression_scale='log_normalized', k=1)
    with pytest.raises(ValueError, match='source must'):
        map_labels(q, reference_model=model(), source='layer:absent',
                   expression_scale='log_normalized', k=1)


def test_barcode_transfer_still_exact():
    from sctidy.annotation.label_transfer import transfer_cell_labels
    a = obj(labels=[0, 0, 1, 1]); q = obj(np.array([[99., 0.]]))
    q.obs_names = ['not-shared']
    with pytest.raises(ValueError, match='no shared barcodes'):
        transfer_cell_labels(q, a, columns=['label'])
    q.obs_names = ['c0']
    copied = transfer_cell_labels(q, a, columns=['label'], source_only='ignore')
    assert copied.obs.label.iloc[0] == 0
    assert 'label' not in q.obs
