"""Synthetic counts only; arithmetic and mutation contracts for step 3."""
from copy import deepcopy
import warnings
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sctidy.qc.metrics import calculate_qc, _outputs

_OUTPUTS = _outputs('RNA')
from sctidy.core.tidy_object import sctidy_object


def fixture(matrix=None):
    if matrix is None:
        matrix = np.array([[2, 3, 5], [0, 0, 4], [0, 0, 0]], dtype=np.int64)
    a = ad.AnnData(matrix, obs=pd.DataFrame(index=['c1','c2','zero']),
                   var=pd.DataFrame({'qc_mt':[0.,1.,np.nan], 'qc_ribo':[0.,0.,np.nan],
                                     'qc_hb':[0.,0.,np.nan]}, index=['TP53','MT-CYB','unknown']))
    a.uns['sctidy'] = {'sources':{'X':{'kind':'counts'}}, 'defaults':{'source':'X'}}
    return a


@pytest.mark.parametrize('convert', [np.array, sparse.csr_matrix, sparse.csc_matrix, sparse.csr_array, sparse.csc_array])
def test_arithmetic_formats(convert):
    a = fixture(convert(np.array([[2,3,5],[0,0,4],[0,0,0]])))
    out = calculate_qc(a, source='X')
    assert out is not a and list(out.obs) == list(_OUTPUTS)
    assert out.obs.nCount_RNA.tolist() == [10,4,0]
    assert out.obs.nFeature_RNA.tolist() == [3,1,0]
    for key in ('mt','rb','hb'):
        np.testing.assert_allclose(out.obs['pct_'+key], [30 if key=='mt' else 0,0,np.nan], equal_nan=True)
        np.testing.assert_allclose(out.obs['pct_'+key+'_unknown'], [50,100,np.nan], equal_nan=True)
    assert all(out.obs[c].dtype == (np.int64 if c in _OUTPUTS[:2] else np.float64) for c in _OUTPUTS)
    assert not len(a.obs.columns)
    assert out.uns['sctidy']['qc']['sets']['mt'] == {'flag_column':'qc_mt','known_features':2,'unknown_features':1,'member_features':1}


@pytest.mark.parametrize('fmt', ['csr','csc'])
def test_sparse_duplicates_zeros_unchanged(fmt):
    # duplicate feature 0: 1+1; explicit zero feature 1, count 5 feature 2.
    x = sparse.csr_matrix((np.array([1,1,0,5,0]), np.array([0,0,1,2,1]), np.array([0,4,5,5])),shape=(3,3))
    if fmt == 'csc':
        x = sparse.csc_matrix((np.array([1,1,0,0,5]), np.array([0,0,0,1,0]), np.array([0,2,4,5])),shape=(3,3))
    a=fixture(x); saved=[v.copy() for v in (x.data,x.indices,x.indptr)]
    out=calculate_qc(a,source='X')
    assert out.obs.nCount_RNA.tolist()==[7,0,0]
    assert out.obs.nFeature_RNA.tolist()==[2,0,0]
    assert a.X is x
    for actual, before in zip((x.data,x.indices,x.indptr),saved): np.testing.assert_array_equal(actual,before)


@pytest.mark.parametrize('flags', [[np.nan]*3, [0]*3, [False]*3, [pd.NA]*3, [1,0,None]])
def test_flag_boundaries(flags):
    a=fixture(); a.var['qc_mt']=flags
    out=calculate_qc(a,source='X')
    if all(pd.isna(x) for x in flags):
        assert out.obs.pct_mt.isna().all()
        np.testing.assert_allclose(out.obs.pct_mt_unknown,[100,100,np.nan],equal_nan=True)
    elif flags[0] in (0,False):
        np.testing.assert_allclose(out.obs.pct_mt,[0,0,np.nan],equal_nan=True)
        np.testing.assert_allclose(out.obs.pct_mt_unknown,[0,0,np.nan],equal_nan=True)
    else: assert out.obs.pct_mt.iloc[0]==20


def test_raw_axis_and_layer():
    a=fixture(); raw=ad.AnnData(np.array([[7,1],[2,0],[0,0]]),obs=a.obs.copy(),var=pd.DataFrame({'qc_mt':[1,0],'qc_ribo':[0,0],'qc_hb':[0,0]},index=['different','axis']))
    a.raw=raw; a.uns['sctidy']['sources']['raw']={'kind':'counts'}
    out=calculate_qc(a,source='raw'); assert out.obs.nCount_RNA.tolist()==[8,2,0]
    assert out.obs.pct_mt.iloc[0]==87.5
    assert out.uns['sctidy']['defaults']=={'source':'X'}
    del a.raw.var['qc_mt']
    with pytest.raises(ValueError,match='feature axis'): calculate_qc(a,source='raw',inplace=True)
    a.layers['chosen']=np.ones((3,3),dtype=int); a.uns['sctidy']['sources']['layer:chosen']={'kind':'counts'}
    assert calculate_qc(a,source='layer:chosen').obs.nCount_RNA.tolist()==[3,3,3]


@pytest.mark.parametrize('kind', [None,'unknown','missing'])
def test_unknown_single_warning_no_registration(kind):
    a=fixture()
    if kind is None: del a.uns['sctidy']
    elif kind=='missing': a.uns['sctidy']['sources']['X']={}
    else: a.uns['sctidy']['sources']['X']['kind']=kind
    old=deepcopy(a.uns)
    with pytest.warns(UserWarning,match='do not prove') as caught: out=calculate_qc(a,source='X')
    assert len(caught)==1 and a.uns==old
    assert out.uns['sctidy']['qc']['declared_kind']=='unknown'
    assert out.uns['sctidy'].get('sources')==old.get('sctidy',{}).get('sources')


def assert_atomic(a, **kwargs):
    obs=a.obs.copy(deep=True); var=a.var.copy(deep=True); uns=deepcopy(a.uns)
    refs=(a.X,a.raw, *a.layers.values())
    with pytest.raises((ValueError,TypeError)): calculate_qc(a,inplace=True,**kwargs)
    pd.testing.assert_frame_equal(a.obs,obs); pd.testing.assert_frame_equal(a.var,var)
    assert a.uns==uns
    assert all(x is y for x,y in zip(refs,(a.X,a.raw,*a.layers.values())))


@pytest.mark.parametrize('value', [-1,.5,np.inf,np.nan,True,1+0j,2**63])
def test_invalid_counts_atomic(value):
    dtype=complex if isinstance(value,complex) else bool if isinstance(value,bool) else float
    a=fixture(np.full((3,3),value,dtype=dtype)); assert_atomic(a,source='X')


def test_int64_max_and_oversum():
    x=np.zeros((3,3),dtype=np.int64); x[0,0]=np.iinfo(np.int64).max
    assert calculate_qc(fixture(x),source='X').obs.nCount_RNA.iloc[0]==np.iinfo(np.int64).max
    x[0,1]=1; assert_atomic(fixture(x),source='X')
    a=fixture(np.full((3,3),np.uint64(2**63),dtype=np.uint64)); assert_atomic(a,source='X')


@pytest.mark.parametrize('value', ['1','0',1j,complex(np.nan,0),np.inf,-1,2,[1]])
def test_invalid_flags_atomic(value):
    a=fixture(); a.var['qc_mt']=pd.Series([value,0,0],index=a.var_names,dtype=object)
    assert_atomic(a,source='X')


@pytest.mark.parametrize('root', [[],None,{'sources':[]},{'defaults':[]},{'qc':[]},{'sources':{'X':[]}},{'sources':{'bad':{}}},{'sources':{'X':{'kind':None}}},{'defaults':{'source':'bad'}},{'schema_version':'bad'},{'sources':{'X':{'kind':'lognorm'}}}])
def test_bad_registry_atomic(root):
    a=fixture(); a.uns['sctidy']=root; assert_atomic(a,source='X',overwrite=True)


@pytest.mark.parametrize('source',['','layer:','layer: ','layer:absent','raw','bad',1])
def test_invalid_source_atomic(source): assert_atomic(fixture(),source=source)


@pytest.mark.parametrize('column',list(_OUTPUTS)+['record'])
def test_collision_atomic_and_overwrite(column):
    a=fixture(); a.obs['qc:old']=42; a.var['qc:old']=43; a.uns['other']={'keep':[1]}
    if column=='record': a.uns['sctidy']['qc']={}
    else: a.obs[column]=-1
    assert_atomic(a,source='X')
    out=calculate_qc(a,source='X',overwrite=True)
    assert out.obs['qc:old'].eq(42).all() and out.var['qc:old'].eq(43).all()
    assert out.uns['other']=={'keep':[1]}


@pytest.mark.parametrize('option',['overwrite','inplace'])
@pytest.mark.parametrize('value',[1,np.bool_(True),None,'yes'])
def test_python_bool_options(option,value):
    with pytest.raises(TypeError): calculate_qc(fixture(),source='X',**{option:value})


@pytest.mark.parametrize('problem',['obs_ids','var_ids','obs_columns','var_columns','blank_columns','missing_flag','empty_cells','empty_features'])
def test_axis_validation_atomic(problem):
    a=fixture()
    if problem=='obs_ids': a.obs_names=['x','x','z']
    elif problem=='var_ids': a.var_names=['x',' ','z']
    elif problem=='obs_columns': a.obs=pd.DataFrame([[1,2]]*3,index=a.obs_names,columns=['x','x'])
    elif problem=='var_columns': a.var.columns=['qc_mt','qc_mt','qc_hb']
    elif problem=='blank_columns': a.obs[' ']=1
    elif problem=='missing_flag': del a.var['qc_hb']
    elif problem=='empty_cells': a=a[:0].copy()
    else: a=a[:,:0].copy()
    assert_atomic(a,source='X')


def test_alias_wrapper_and_signature():
    obj=sctidy_object(fixture()); out=obj.calculate_qc(source='X')
    assert isinstance(out,sctidy_object) and out is not obj
    assert obj.calculate_qc(source='X',inplace=True) is obj
    for kwargs in ({'source':'X','copy':True},{'source':'X','qc_vars':[]},{'source':'X','percent_top':None},{'source':'X','species':'human'}):
        with pytest.raises(TypeError): calculate_qc(fixture(),**kwargs)
    with pytest.raises(TypeError): calculate_qc(object(),source='X')


def enriched():
    a=fixture(); a.obs['nested']=[[1],[2],[3]]; a.var['nested']=[[1],[2],[3]]
    a.obs['cat']=pd.Categorical(['a',None,'a'],categories=['a','unused'],ordered=True)
    a.obs['nullable']=pd.array([1,None,3],dtype='Int64')
    a.raw=a.copy(); a.layers['counts']=a.X.copy()
    a.obsm['embedding']=np.ones((3,2)); a.obsm['frame']=pd.DataFrame({'nested':[[1],[2],[3]]},index=a.obs_names)
    a.obsp['graph']=sparse.eye(3,format='csr'); a.varm['loadings']=np.ones((3,2)); a.varp['graph']=sparse.eye(3,format='csr')
    a.uns['nested']={'items':[1]}
    return a


def test_full_copy_and_inplace_references():
    a=enriched(); out=calculate_qc(a,source='X')
    for left,right in ((a.obs,out.obs),(a.var,out.var),(a.raw.var,out.raw.var),(a.obsm['frame'],out.obsm['frame'])):
        assert left['nested'].iloc[0] is not right['nested'].iloc[0]
        right['nested'].iloc[0].append(9); assert left['nested'].iloc[0]==[1]
    pd.testing.assert_series_equal(a.obs['cat'],out.obs['cat']); pd.testing.assert_series_equal(a.obs['nullable'],out.obs['nullable'])
    assert out.raw is not a.raw and out.X is not a.X
    for slot in ('layers','obsm','obsp','varm','varp'):
        for key in getattr(a,slot): assert getattr(a,slot)[key] is not getattr(out,slot)[key]
    out.uns['nested']['items'].append(2); assert a.uns['nested']['items']==[1]
    refs={name:getattr(a,name) for name in ('X','raw','var','uns')}
    slots={slot:dict(getattr(a,slot)) for slot in ('layers','obsm','obsp','varm','varp')}
    old_nested=a.obs['nested'].iloc[0]
    assert calculate_qc(a,source='X',inplace=True) is a
    assert all(getattr(a,name) is ref for name,ref in refs.items())
    assert a.obs['nested'].iloc[0] is old_nested
    for slot,items in slots.items():
        for key,value in items.items(): assert getattr(a,slot)[key] is value


def test_view_backed_lazy(tmp_path):
    a=fixture(); view=a[:2]
    assert not calculate_qc(view,source='X').is_view
    with pytest.raises(ValueError,match='view'): calculate_qc(view,source='X',inplace=True)
    path=tmp_path/'backed.h5ad'; a.write_h5ad(path); backed=ad.read_h5ad(path,backed='r')
    try:
        with pytest.raises(ValueError,match='backed'): calculate_qc(backed,source='X')
    finally: backed.file.close()
    class LazyArray:
        shape = (3, 3)
        ndim = 2
        def __array__(self, *args, **kwargs):
            raise AssertionError('lazy array coerced')
        def compute(self):
            raise AssertionError('lazy array computed')
    lazy=fixture()
    lazy._X = LazyArray()
    with pytest.raises(ValueError,match='lazy'): calculate_qc(lazy,source='X')
    a._layers['lazy'] = LazyArray()
    with pytest.raises(ValueError,match='lazy'): calculate_qc(a,source='X')


def test_h5ad_roundtrip(tmp_path):
    a=fixture(); a.obs['group']=pd.Categorical(['x',None,'x'],categories=['x','unused'],ordered=True)
    out=calculate_qc(a,source='X'); path=tmp_path/'synthetic.h5ad'; out.write_h5ad(path); loaded=ad.read_h5ad(path)
    pd.testing.assert_frame_equal(out.obs,loaded.obs)
    pd.testing.assert_frame_equal(out.var,loaded.var)
    assert loaded.uns['sctidy']['qc']==out.uns['sctidy']['qc']


def test_synthetic_annotation_linear_example():
    from sctidy.pp.features import annotate_sc_features
    from sctidy.io.object_io import create_sc_object
    obj=create_sc_object(np.array([[2,3,5],[0,0,4],[0,0,0]],dtype=np.int64),obs_ids=['c1','c2','c3'],feature_ids=['TP53','MT-CYB','SCTIDY_UNKNOWN_FEATURE'])
    annotated=annotate_sc_features(obj,species='human',from_type='SYMBOL')
    qc=annotated.calculate_qc(source='X')
    np.testing.assert_allclose(qc.meta.pct_mt,[30,0,np.nan],equal_nan=True)
    np.testing.assert_allclose(qc.meta.pct_mt_unknown,[50,100,np.nan],equal_nan=True)


def test_no_whole_sparse_densification(monkeypatch):
    a=fixture(sparse.csr_matrix(np.array([[2,3,5],[0,0,4],[0,0,0]])))
    def forbidden(*args,**kwargs): raise AssertionError('must not densify')
    monkeypatch.setattr(sparse.csr_matrix,'toarray',forbidden)
    monkeypatch.setattr(sparse.csr_matrix,'todense',forbidden)
    assert calculate_qc(a,source='X').obs.nCount_RNA.tolist()==[10,4,0]


def test_sparse_duplicate_overflow_atomic():
    x=sparse.csr_matrix((np.array([np.iinfo(np.int64).max,1]),np.array([0,0]),np.array([0,2,2,2])),shape=(3,3))
    a=fixture(x); before=x.data.copy(); assert_atomic(a,source='X')
    np.testing.assert_array_equal(x.data,before)


@pytest.mark.parametrize('dtype',['boolean','Int64','Float64'])
def test_nullable_flag_dtypes(dtype):
    a=fixture(); a.var['qc_mt']=pd.array([0,1,None],dtype=dtype)
    out=calculate_qc(a,source='X')
    np.testing.assert_allclose(out.obs.pct_mt,[30,0,np.nan],equal_nan=True)


def test_warning_as_error_leaves_inplace_unchanged():
    a=fixture(); del a.uns['sctidy']; before=a.obs.copy(deep=True)
    with warnings.catch_warnings():
        warnings.simplefilter('error',UserWarning)
        with pytest.raises(UserWarning): calculate_qc(a,source='X',inplace=True)
    pd.testing.assert_frame_equal(a.obs,before); assert 'sctidy' not in a.uns
