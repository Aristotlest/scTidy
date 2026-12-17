"""Synthetic filter_qc contracts; no scientific input files or expression analysis."""
from copy import deepcopy
import inspect
import json
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.qc.filtering import filter_qc
from sctidy.core.tidy_object import sctidy_object


def fixture(vals=(0., 1., 2., 3., 100.)):
    n = len(vals)
    obs = pd.DataFrame({'q': vals, 'group': pd.Categorical(['a'] * n, categories=['a','unused']),
                        'nested': [{'x':[i]} for i in range(n)]}, index=[f'c{i}' for i in range(n)])
    var = pd.DataFrame({'cat': pd.Categorical(['v','v'], categories=['v','unused']),
                        'nested': [{'x':[1]}, {'x':[2]}]}, index=['g0','g1'])
    a = ad.AnnData(sparse.csr_matrix(np.arange(n*2).reshape(n,2)), obs=obs, var=var)
    a.layers['counts'] = a.X.copy()
    a.obsm['embedding'] = np.arange(n*2).reshape(n,2)
    a.obsm['meta'] = pd.DataFrame({'nested':[{'x':[i]} for i in range(n)]}, index=a.obs_names)
    a.obsp['graph'] = sparse.csr_matrix(np.ones((n,n)))
    a.varm['loadings'] = np.eye(2)
    a.varp['feature_graph'] = sparse.eye(2).tocsr()
    raw = ad.AnnData(sparse.csr_matrix(np.arange(n*3).reshape(n,3)), obs=pd.DataFrame(index=a.obs_names),
                     var=pd.DataFrame({'cat':pd.Categorical(['r']*3,categories=['r','unused']),
                                       'nested':[{'x':[i]} for i in range(3)]}, index=['r0','r1','r2']))
    a.raw = raw
    a.uns['sctidy'] = {'sources':{'layer:counts':{'kind':'counts'}}, 'defaults':{'source':'layer:counts'},
                       'qc':{'old':[1]}, 'other':{'x':[1]}}
    a.uns['old_analysis'] = {'x':[1]}
    return a


def run(a, **kw):
    kw.setdefault('batch_column', None)     # the fixture has no sample_id: one pooled batch
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        return filter_qc(a, **kw)


def fixed(a, bounds=(1,3), **kw):
    return run(a, method='fixed', thresholds={'q':bounds}, **kw)


def record(a):
    return (a.adata if isinstance(a, sctidy_object) else a).uns['sctidy']['qc_filter']


@pytest.mark.parametrize('bounds,ids', [((1,3),['c1','c2','c3']), ((None,1),['c0','c1']),
                                       ((3,None),['c3','c4']), ((1,1),['c1']),
                                       ((-1,101),['c0','c1','c2','c3','c4']), ((101,None),[])])
def test_fixed_inclusive_single_double_zero(bounds, ids):
    a=fixture(); b=fixed(a,bounds)
    assert b.obs_names.tolist()==ids and b.n_vars==2 and b.raw.n_vars==3
    assert 'qc_filter' not in a.uns['sctidy']
    r=record(b); assert r['cells'].index.tolist()==a.obs_names.tolist()
    assert r['config']['n_removed']==5-len(ids)
    assert r['thresholds'].eval_median.isna().all() and r['thresholds'].eval_mad.isna().all()
    assert r['cells'].index.name=='cell_id'


@pytest.mark.parametrize('pair', [(None,None),(np.inf,2),(1,-np.inf),(np.nan,3),(True,3),
                                 (1,False),(3,1),('1',2),(1+2j,3),[1],1])
def test_invalid_bounds(pair):
    with pytest.raises((ValueError,TypeError)):
        filter_qc(fixture(),method='fixed',thresholds={'q':pair},batch_column=None,inplace=True)


@pytest.mark.parametrize('policy,kept', [('drop',['c1']),('keep',['c1','c2'])])
def test_missing_not_outlier(policy,kept):
    a=fixture([0.,1.,np.nan,10.]); b=fixed(a,(1,2),missing=policy)
    c=record(b)['cells']
    assert b.obs_names.tolist()==kept
    assert c.loc['c2','has_missing'] and not c.loc['c2','is_outlier']
    assert c.loc['c2','reasons']=='missing:q' and pd.isna(c.loc['c2','metric:q'])
    assert c.loc['c0','reasons']=='lower:q' and c.loc['c3','reasons']=='upper:q'
    with pytest.raises(ValueError,match='missing'):
        fixed(a,(1,2),missing='error',inplace=True)
    assert a.n_obs==4 and 'qc_filter' not in a.uns['sctidy']


@pytest.mark.parametrize('direction', ['both','lower','higher'])
def test_mad_math_boundary_and_consistency(direction):
    # median 2, unscaled MAD 1, width exactly 1.
    a=fixture([0.,1.,2.,3.,100.])
    b=run(a,qc_columns=['q'],log_columns=[],directions=direction,n_mads=1/1.4826)
    t=record(b)['thresholds'].iloc[0]
    assert t.eval_median==2 and t.eval_mad==1
    assert t.eval_lower==(1 if direction!='higher' else -np.inf)
    assert t.eval_upper==(3 if direction!='lower' else np.inf)
    assert record(b)['cells'].loc[['c1','c3'],'keep'].all()
    assert record(b)['config']['mad_consistency']==1.4826


def test_log_and_defaults():
    a=fixture([0.,9.,99.,999.,9999.]); a.obs['nCount_RNA']=a.obs.q
    b=run(a,qc_columns=['nCount_RNA'],n_mads=1/1.4826)
    t=record(b)['thresholds'].iloc[0]
    assert t.scale=='log10p1'
    np.testing.assert_allclose([t.eval_median,t.eval_mad,t.raw_lower,t.raw_upper],[2,1,9,999])
    a.obs['nFeature_RNA']=a.obs.q; a.obs['pct_mt']=np.arange(5.)
    b=run(a)
    assert record(b)['config']['directions']=={'nFeature_RNA':'both','nCount_RNA':'both','pct_mt':'higher'}
    assert record(b)['config']['log_columns']==['nFeature_RNA','nCount_RNA']
    a.obs['nCount_RNA']=-1
    with pytest.raises(ValueError,match='> -1'): run(a,qc_columns=['nCount_RNA'])


def test_batch_independent_no_automatic_condition_grouping():
    a=fixture([1,2,3,101,102,103]); a.obs['sample']=['control']*3+['treated']*3
    pooled=run(a,qc_columns=['q'],n_mads=1)
    separate=run(a,qc_columns=['q'],batch_column='sample',n_mads=1)
    assert len(record(pooled)['thresholds'])==1
    assert record(separate)['thresholds'].eval_median.tolist()==[2.,102.]
    assert record(separate)['summary'].batch.tolist()==['control','treated']
    a.obs['batch']=[1]*3+[2]*3
    b=fixed(a,(2,102),batch_column='batch')
    assert record(b)['summary'].batch.tolist()==[1,2]
    assert record(b)['thresholds'].raw_lower.tolist()==[2.,2.]


@pytest.mark.parametrize('policy', ['drop','keep'])
def test_unbalanced_batch_missing_and_minimum(policy):
    a=fixture([1.,2.,3.,np.nan,11.,12.,13.,14.,np.nan]); a.obs['b']=['a']*4+['b']*5
    b=run(a,qc_columns=['q'],batch_column='b',missing=policy)
    assert record(b)['thresholds'].n_valid.tolist()==[3,4]
    assert record(b)['thresholds'].n_missing.tolist()==[1,1]
    assert record(b)['cells'].loc['c3','keep']==(policy=='keep')
    with pytest.raises(ValueError,match="batch 'a'.*metric 'q'"):
        run(a,qc_columns=['q'],batch_column='b',min_cells=4,inplace=True)
    assert a.n_obs==9 and 'qc_filter' not in a.uns['sctidy']


def test_mad_zero_warning_true_cutoff():
    a=fixture([1.,1.,1.,2.])
    with pytest.warns(UserWarning) as w:
        b=filter_qc(a,qc_columns=['q'],batch_column=None)
    assert sum('MAD=0' in str(x.message) for x in w)==1
    assert record(b)['thresholds'].eval_upper.tolist()==[1.]
    assert b.n_obs==3


@pytest.mark.parametrize('wrapper,inplace', [(False,False),(True,False),(False,True),(True,True)])
def test_types_identity_alias_and_all_slots(wrapper,inplace):
    a=fixture(); original=a
    source=sctidy_object(a) if wrapper else a
    b=fixed(source,inplace=inplace)
    target=b.adata
    assert isinstance(b,sctidy_object)              # boundary: AnnData input is returned wrapped
    assert (b is source)==(inplace and wrapper)
    if wrapper and inplace: assert b.adata is not original and original.n_obs==5
    if not wrapper and inplace: assert target is original
    assert target.obs_names.tolist()==['c1','c2','c3']
    assert target.obs.group.cat.categories.tolist()==['a','unused']
    assert target.var.cat.cat.categories.tolist()==['v','unused']
    assert target.raw.var.cat.cat.categories.tolist()==['r','unused']
    np.testing.assert_array_equal(target.X.toarray(),np.arange(10).reshape(5,2)[1:4])
    np.testing.assert_array_equal(target.layers['counts'].toarray(),target.X.toarray())
    assert target.obsp['graph'].shape==(3,3) and target.obsm['embedding'].shape==(3,2)
    assert target.varm['loadings'].shape==(2,2) and target.varp['feature_graph'].shape==(2,2)
    np.testing.assert_array_equal(target.raw.X.toarray(),np.arange(15).reshape(5,3)[1:4])
    assert target.uns['sctidy']['qc']=={'old':[1]}
    assert str(inspect.signature(sctidy_object.filter_qc)).replace('self, ', 'data, ')==str(inspect.signature(filter_qc))


def test_nested_isolation_and_wrapper_forwarding():
    a=fixture(); b=sctidy_object(a).filter_qc(method='fixed',thresholds={'q':(1,3)},batch_column=None)
    b.meta.iloc[0]['nested']['x'].append(99)
    b.features.iloc[0]['nested']['x'].append(99)
    b.adata.raw.var.iloc[0]['nested']['x'].append(99)
    b.adata.obsm['meta'].iloc[0]['nested']['x'].append(99)
    b.adata.uns['sctidy']['other']['x'].append(99)
    assert a.obs.iloc[1]['nested']=={'x':[1]}
    assert a.var.iloc[0]['nested']=={'x':[1]}
    assert a.raw.var.iloc[0]['nested']=={'x':[0]}
    assert a.obsm['meta'].iloc[1]['nested']=={'x':[1]}
    assert a.uns['sctidy']['other']=={'x':[1]}


def test_induced_graph_warning_once():
    a=fixture(); a.obsp['graph']=sparse.csr_matrix(np.arange(25).reshape(5,5))
    with pytest.warns(UserWarning,match='induced graphs') as w:
        b=filter_qc(a,method='fixed',thresholds={'q':(1,3)},batch_column=None)
    assert len(w)==1
    np.testing.assert_array_equal(b.obsp['graph'].toarray(),np.arange(25).reshape(5,5)[1:4,1:4])
    assert b.uns['old_analysis']==a.uns['old_analysis']


def test_h5ad_full_audit_na_inf_schema_and_categories(tmp_path):
    a=fixture([0.,1.,np.nan,3.]); a.obs['q']=a.obs.q.astype(float)
    # Object nested values are deliberately not h5ad-compatible input metadata.
    a.obs.drop(columns='nested',inplace=True); a.var.drop(columns='nested',inplace=True)
    a.raw.var.drop(columns='nested',inplace=True); del a.obsm['meta']
    b=fixed(a,(1,None),missing='keep'); path=tmp_path/'audit.h5ad'; b.write_h5ad(path)
    c=ad.read_h5ad(path); r=record(c)
    assert r['config']['schema']==1 and r['cells'].index.tolist()==a.obs_names.tolist()
    assert pd.isna(r['cells'].loc['c2','metric:q']) and not r['cells'].loc['c0','keep']
    assert np.isposinf(r['thresholds'].raw_upper.iloc[0])
    assert c.obs.group.cat.categories.tolist()==['a','unused']
    assert r['thresholds'].eval_mad.isna().all()


@pytest.mark.parametrize('kw', [dict(n_mads=True),dict(n_mads=0),dict(n_mads=np.inf),dict(n_mads='4'),
    dict(min_cells=True),dict(min_cells=0),dict(min_cells=1.5),dict(inplace=1),dict(overwrite=np.bool_(True)),
    dict(method='oops'),dict(missing='oops'),dict(thresholds={}),dict(qc_columns=[]),dict(qc_columns='q'),
    dict(qc_columns=['q','q']),dict(qc_columns=[' ']),dict(qc_columns=['absent']),
    dict(directions={}),dict(directions={'q':'both','extra':'lower'}),dict(directions=['both']),
    dict(directions='upper'),dict(log_columns=['absent']),dict(batch_column='absent')])
def test_bad_parameters_no_mutation(kw):
    a=fixture(); saved=deepcopy(a)
    options=dict(qc_columns=['q'],batch_column=None,inplace=True); options.update(kw)
    with pytest.raises((ValueError,TypeError)): filter_qc(a,**options)
    pd.testing.assert_frame_equal(a.obs,saved.obs); pd.testing.assert_frame_equal(a.var,saved.var)
    assert a.uns==saved.uns and a.n_obs==5
    np.testing.assert_array_equal(a.X.toarray(),saved.X.toarray())


@pytest.mark.parametrize('values', [[True]*5,[1j]*5,['1']*5,[0,1,np.inf,3,4],[0,1,-np.inf,3,4]])
def test_invalid_metric_values(values):
    a=fixture(); a.obs['q']=values
    with pytest.raises(ValueError): fixed(a,inplace=True)
    assert a.n_obs==5


@pytest.mark.parametrize('values', [[1,'1',1,1,1],['a','', 'a','a','a'],[1,2,np.nan,2,2],
                                    [[1]]*5,[1j]*5,[True]*5])
def test_invalid_batch_values(values):
    a=fixture(); a.obs['b']=values
    with pytest.raises(ValueError): fixed(a,batch_column='b',inplace=True)
    assert a.n_obs==5


def test_registry_overwrite_and_colliding_metric_names():
    a=fixture(); a.obs['keep']=a.obs.q; a.obs['batch']=a.obs.q; a.obs['cell_id']=a.obs.q
    b=run(a,method='fixed',thresholds={'keep':(1,3),'batch':(1,3),'cell_id':(1,3)})
    c=record(b)['cells']; assert c['metric:keep'].tolist()==a.obs.q.tolist()
    assert c.keep.dtype==bool and 'metric:batch' in c and 'metric:cell_id' in c
    with pytest.raises(ValueError,match='overwrite'): fixed(b)
    fixed(b,overwrite=True)
    for key in ('sources','defaults','qc','qc_filter'):
        a=fixture(); a.uns['sctidy'][key]=[]
        with pytest.raises(ValueError): fixed(a,overwrite=True,inplace=True)
    a=fixture(); a.uns['sctidy']=[]
    with pytest.raises(ValueError): fixed(a,overwrite=True)


@pytest.mark.parametrize('change', ['duplicate','blank','bad_id','raw_id','empty'])
def test_axes_and_columns_validation(change):
    a=fixture()
    if change=='duplicate': a.obs.columns=['q','q','nested']
    if change=='blank': a.var[' ']=1
    if change=='bad_id': a.obs_names=['x']*5
    if change=='raw_id': a.raw.var_names.values[0]=' '
    if change=='empty': a=a[:0].copy()
    with pytest.raises(ValueError): fixed(a,inplace=True)


def test_fixed_reject_ignored_options_and_wrong_thresholds():
    for kw in ({'qc_columns':['q']},{'directions':'both'},{'log_columns':[]}):
        with pytest.raises(ValueError): fixed(fixture(),**kw)
    for t in (None,{},[],{'q':(None,None)}):
        with pytest.raises(ValueError): run(fixture(),method='fixed',thresholds=t)


def test_views_backed_lazy_and_missing_data(tmp_path):
    a=fixture(); v=a[:4]
    b=fixed(v); assert not b.is_view and v.is_view
    with pytest.raises(ValueError,match='view'): fixed(v,inplace=True)
    with pytest.raises(TypeError): filter_qc(None)
    simple=ad.AnnData(np.ones((3,2)),obs=pd.DataFrame({'q':[1,2,3]},index=['a','b','c']))
    path=tmp_path/'backed.h5ad'; simple.write_h5ad(path)
    backed=ad.read_h5ad(path,backed='r')
    try:
        with pytest.raises(ValueError,match='backed'): fixed(backed)
    finally: backed.file.close()
    import importlib.util
    if importlib.util.find_spec('dask'):
        import dask.array as da
        simple.X=da.from_array(np.ones((3,2)),chunks=(1,2))
        with pytest.raises(ValueError,match='lazy'): fixed(simple)


def test_partial_warning_and_explicit_unknown_threshold():
    a=fixture(); a.obs['pct_mt']=[0,1,2,3,4]; a.obs['pct_mt_unknown']=[0,0,5,0,0]
    with pytest.warns(UserWarning) as ws:
        b=filter_qc(a,method='fixed',thresholds={'pct_mt':(None,10)},batch_column=None)
    assert sum('lower bound' in str(w.message) for w in ws)==1 and b.n_obs==5
    b=run(a,method='fixed',thresholds={'pct_mt_unknown':(None,0)})
    assert b.n_obs==4 and record(b)['cells'].loc['c2','reasons']=='upper:pct_mt_unknown'


def test_batch_unused_levels_and_no_all_collision():
    a=fixture(); a.obs['b']=pd.Categorical(['all','all','x','x','x'],categories=['unused','all','x'])
    b=fixed(a,batch_column='b'); r=record(b)
    assert r['summary'].batch.tolist()==['all','x']
    assert b.obs.b.cat.categories.tolist()==['unused','all','x']
    assert r['config']['n_before']==5 and r['summary'].before.sum()==5


def test_raw_cutoff_overflow_is_unbounded():
    a=fixture([0.,1.,2.,3.,1e300])
    b=run(a,qc_columns=['q'],log_columns=['q'],n_mads=1e308)
    assert np.isposinf(record(b)['thresholds'].raw_upper.iloc[0])


def test_count_columns_of_any_assay_default_to_both_and_log():
    # nCount_*/nFeature_* of any assay (e.g. ADT), as documented, not only RNA/Spatial.
    a=fixture([0.,9.,99.,999.,9999.]); a.obs['nCount_ADT']=a.obs.q; a.obs['nFeature_ADT']=a.obs.q
    a.obs['pct_mt']=np.arange(5.)
    b=run(a,qc_columns=['nCount_ADT','nFeature_ADT','pct_mt'])
    assert record(b)['config']['directions']=={'nCount_ADT':'both','nFeature_ADT':'both','pct_mt':'higher'}
    assert record(b)['config']['log_columns']==['nCount_ADT','nFeature_ADT']
