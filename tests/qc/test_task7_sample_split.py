"""Synthetic contract: wrong grouping/slicing or shared metadata must fail."""
import warnings
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
import pytest
from sctidy.core.tidy_object import sctidy_object


def fixture():
    a = ad.AnnData(sparse.csr_matrix(np.arange(12).reshape(4, 3)),
        obs=pd.DataFrame({'sample': pd.Categorical(['b','a','b','a'], categories=['a','b','unused']),
                          'nested': [[0] for _ in range(4)]}, index=['c0','c1','c2','c3']),
        var=pd.DataFrame({'nested': [[0] for _ in range(3)]}, index=['g0','g1','g2']))
    a.layers['counts'] = a.X.copy()
    a.obsp['graph'] = sparse.csr_matrix(np.arange(16).reshape(4,4))
    a.obsm['X_harmony'] = np.arange(8).reshape(4,2).astype(float)
    a.obsm['meta'] = pd.DataFrame({'n': [[0] for _ in range(4)]}, index=a.obs_names)
    a.varm['meta'] = pd.DataFrame({'n': [[0] for _ in range(3)]}, index=a.var_names)
    a.raw = ad.AnnData(sparse.csr_matrix(np.arange(20).reshape(4,5)), obs=a.obs.copy(),
        var=pd.DataFrame({'nested': [[0] for _ in range(5)]}, index=[f'r{i}' for i in range(5)]))
    a.uns['sctidy'] = {'sources': {'counts': {'nested': pd.DataFrame({'n': [[0]]})}}}
    return a


def split(a, **kw):
    from sctidy.qc.sample_split import split_by_sample
    return split_by_sample(a, sample_column='sample', **kw)


def test_order_exact_slices_and_one_warning():
    a = fixture()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        items = split(a)
    assert len(caught) == 1
    assert type(items) is list and len(items) == 2
    assert [x.obs_names.tolist() for x in items] == [['c0','c2'],['c1','c3']]
    for child, ids in zip(items, ([0,2], [1,3])):
        assert type(child) is ad.AnnData
        for key in ['X','counts']:
            actual = child.X if key == 'X' else child.layers[key]
            assert (actual != a.X[ids]).nnz == 0
        assert (child.obsp['graph'] != a.obsp['graph'][ids][:,ids]).nnz == 0
        assert (child.raw.X != a.raw.X[ids]).nnz == 0
        assert child.raw.n_vars == 5
        np.testing.assert_array_equal(child.obsm['X_harmony'], a.obsm['X_harmony'][ids])


def test_all_nested_slots_parent_and_sibling_isolation():
    a = fixture(); b,c = split(a)
    getters = [lambda x:x.obs['nested'].iloc[0], lambda x:x.var['nested'].iloc[0],
        lambda x:x.raw.var['nested'].iloc[0], lambda x:x.obsm['meta']['n'].iloc[0],
        lambda x:x.varm['meta']['n'].iloc[0],
        lambda x:x.uns['sctidy']['sources']['counts']['nested']['n'].iloc[0]]
    for get in getters:
        get(b).append(9)
        assert get(a) == [0] and get(c) == [0]
    b.X.data[0] = 999; b.layers['counts'].data[0] = 998; b.raw.X.data[0] = 997
    b.obsm['X_harmony'][0,0] = 996; b.obsp['graph'].data[0] = 995
    assert a.X[0,1] == 1 and c.X[0,1] == 4
    assert a.layers['counts'][0,1] == 1 and a.raw.X[0,1] == 1
    assert a.obsm['X_harmony'][0,0] == 0 and a.obsp['graph'][0,1] == 1


@pytest.mark.parametrize('values', [[1,'1',1,'1'], [1,1.0,'1','1']])
def test_typed_labels(values):
    a=fixture(); a.obs['sample']=pd.Series(values,index=a.obs_names,dtype=object)
    children=split(a)
    assert len(children) == (2 if type(values[1]) is str else 3)
    assert children[0].obs_names.tolist() == (['c0','c2'] if type(values[1]) is str else ['c0'])


@pytest.mark.parametrize('bad', [None, np.nan, pd.NA, True, '', '  ', [], float('inf')])
def test_invalid_labels_atomic(bad):
    a=fixture(); a.obs['sample']=pd.Series(['b','a','b',bad],index=a.obs_names,dtype=object)
    with pytest.raises(ValueError): split(a)
    assert a.n_obs == 4 and 'sample_split' not in a.uns


def test_invalid_arguments_empty_view_backed(monkeypatch):
    from sctidy.qc.sample_split import split_by_sample
    a=fixture()
    for column in ['absent', 123, ['sample'], 'nested']:
        with pytest.raises(ValueError): split_by_sample(a,sample_column=column)
    # None resolves the only recognised sample column ('sample') instead of failing
    assert [c.obs_names.tolist() for c in split_by_sample(a,sample_column=None)] == [['c0','c2'],['c1','c3']]
    assert [c.obs_names.tolist() for c in split_by_sample(a,sample_column=None)] == [c.obs_names.tolist() for c in split(a)]
    with pytest.raises(ValueError): split(a,missing='drop')
    with pytest.raises(ValueError): split(a[:0].copy())
    with pytest.raises(TypeError): split_by_sample({},sample_column='sample')
    with pytest.raises(TypeError): split(a,inplace=True)
    children=split(a[:3]); assert not any(c.is_view for c in children)
    monkeypatch.setattr(ad.AnnData,'isbacked',property(lambda self:True))
    with pytest.raises(ValueError,match='backed'): split(a)


def test_alias_and_wrapper_list():
    from sctidy.qc.sample_split import split_by_sample
    obj=sctidy_object(fixture())
    children=obj.split_by_sample(sample_column='sample')
    assert type(children) is list and all(type(c) is sctidy_object for c in children)
    assert children[0].adata.obs_names.tolist() == ['c0','c2']
    children[0].adata.var['nested'].iloc[0].append(1)
    assert obj.adata.var['nested'].iloc[0] == [0]


@pytest.mark.parametrize('wrapped', [False, True])
@pytest.mark.parametrize('csr', [False, True])
@pytest.mark.parametrize('view', [False, True])
@pytest.mark.parametrize('with_raw,path', [(True, 'raw_cells'), (True, 'obsm'), (False, 'obsm'), (True, 'varm'), (False, 'varm'), (True, 'raw_attrs')])
def test_aligned_frame_metadata_preserved_and_bidirectionally_detached(wrapped, csr, view, with_raw, path):
    # Removing source-attrs restoration or raw.varm recursion must break this.
    a = fixture()
    if not csr:
        a.X = a.X.toarray()
    if with_raw:
        a.raw.varm['meta'] = pd.DataFrame({'payload': [{'tags': ['original']} for _ in range(5)],
            'category': pd.Categorical(['x'] * 5, categories=['x', 'unused'], ordered=True)}, index=a.raw.var_names)
    else:
        a.raw = None
    frames = [a.obsm['meta'], a.varm['meta']]
    if with_raw:
        frames.append(a.raw.varm['meta'])
    for frame in frames:
        frame.attrs = {'provenance': {'sources': ['original'], 'details': [{'unit': ['counts']}]}}
    if view:
        a = a[[2, 1, 0], :]
    import copy
    source_attrs = {key: copy.deepcopy(frame.attrs) for key, frame in
        [('obsm', a.obsm['meta']), ('varm', a.varm['meta'])] +
        ([('raw_attrs', a.raw.varm['meta'])] if with_raw else [])}
    raw_categories = a.raw.varm['meta']['category'].cat.categories.tolist() if with_raw else None
    children = split(sctidy_object(a) if wrapped else a)
    b, c = [x.adata if wrapped else x for x in children]
    def get(z):
        if path == 'raw_cells':
            return z.raw.varm['meta'].iloc[0, 0]['tags']
        frame = z.raw.varm['meta'] if path == 'raw_attrs' else getattr(z, path)['meta']
        assert frame.attrs == source_attrs[path]
        # A view may already have lost attrs before being passed to the API.
        # Its actual empty attrs are the source contract, not the ancestor's.
        return frame.attrs.setdefault('provenance', {'details': [{'unit': ['counts']}]})['details'][0]['unit']
    aa, bb, cc = [get(z) for z in (a, b, c)]
    expected = ['original'] if path == 'raw_cells' else ['counts']
    bb.append('B'); assert aa == expected and cc == expected
    aa.append('P'); assert bb == expected + ['B'] and cc == expected
    cc.append('C'); assert aa == expected + ['P'] and bb == expected + ['B']
    assert b.raw is None if not with_raw else b.raw.var_names.tolist() == [f'r{i}' for i in range(5)]
    if with_raw:
        assert b.raw.varm['meta']['category'].cat.categories.tolist() == raw_categories
        assert b.raw.varm['meta']['category'].cat.ordered
