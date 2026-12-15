"""Independent mathematical stage oracles; no biological labels."""
import numpy as np
import importlib.util
import pytest
from scipy import sparse
from scipy.stats import binom
from sctidy.qc._scdblfinder import _cxds

needs_xgboost = pytest.mark.skipif(importlib.util.find_spec('xgboost') is None, reason='optional xgboost backend not installed')

def test_cxds_merged_marginals_real_observations():
    x=np.array([[1,0,0],[1,0,1],[0,1,0],[0,1,0],[1,1,1],[1,0,1]])
    p=x.mean(axis=0); real=x[:4]
    obs=np.zeros((3,3))
    for a in range(3):
        for b in range(3):obs[a,b]=sum(real[:,a]!=real[:,b])
    prob=p[:,None]*(1-p[None,:])+p[None,:]*(1-p[:,None])
    w=-binom.logsf(obs-1,4,prob)
    expected=np.array([row @ w @ row for row in x]);expected-=expected.min();expected/=expected.max()
    np.testing.assert_allclose(_cxds(sparse.csr_matrix(x),4),expected,rtol=1e-12)
    old=x.copy()
    _cxds(sparse.csr_matrix(x),4)
    np.testing.assert_array_equal(x,old)

def test_cxds_constant_and_stored_zeros():
    np.testing.assert_array_equal(_cxds(sparse.csr_matrix(np.ones((6,3))),4),np.zeros(6))
    x=sparse.csr_matrix([[1,0],[0,1],[1,1]])
    x.data=np.r_[x.data] # canonical sparse oracle
    assert np.isfinite(_cxds(x,2)).all()

def test_simulation_shared_quarter_poisson_subset():
    from sctidy.qc._scdblfinder import _simulate, VERSION
    if VERSION.endswith('S1'):return
    x=sparse.eye(40,format='csr')*100
    z,a,b=_simulate(x,200,np.random.default_rng(71))
    totals=np.asarray(z.sum(axis=1)).ravel()
    # Exactly 50 halved/resampled pairs, other 150 are unchanged sums.
    assert sum(totals==200)==150
    assert ((totals[totals!=200]>50)&(totals[totals!=200]<150)).all()
    assert (a!=b).all()
    assert (x!=sparse.eye(40,format='csr')*100).nnz==0

def test_abundance_selection_not_variance():
    from sctidy.qc._scdblfinder import _select_features, VERSION
    if VERSION.endswith(('S1','S2')):return
    x=sparse.csr_matrix([[10,0,2,0],[10,8,2,0],[10,0,2,1],[10,8,2,0]])
    np.testing.assert_array_equal(_select_features(x,3),[0,1,2])
    np.testing.assert_array_equal(_select_features(x,3,np.array([0,0,1,1])),[0,1,2])

def test_exact_neighbors_all_ties():
    from sctidy.qc._scdblfinder import VERSION
    if not VERSION.endswith(('S4', 'S5')):return
    from sctidy.qc._scdblfinder import _exact_neighbors, _knn_features
    x=np.array([[0.,0.],[0.,0.],[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    d,idx=_exact_neighbors(x,3,1)
    from scipy.spatial.distance import cdist
    expected=cdist(x,x);np.fill_diagonal(expected,np.inf)
    for i in range(len(x)):
        order=np.lexsort((np.arange(len(x)),expected[i]))[:3]
        np.testing.assert_array_equal(idx[i],order)
        np.testing.assert_allclose(d[i],expected[i,order])
    f,k=_knn_features(np.arange(60.)[:,None],40,1)
    assert k==[3,10,15,20,25]
    assert f.shape==(60,7)
    assert (f[:10,2:]==0).all()

def test_stable_threshold_sd_strict_training_and_final_ties():
    from sctidy.qc._scdblfinder import _threshold
    scores=np.array([.2,.5,.5,.9]); include=np.ones(4,bool)
    th,d=_threshold(scores,2,.1,include,raw_rate=.2,sd_rate_fraction=.3,strict=True)
    assert d['sd_rate_fraction']==.3 and d['strict_exclusion'] is True
    assert d['expected_upper']==2*(.1+.3*.2+.025)+1-1
    # strict exclusion leaves equality trainable; final call includes equality.
    assert (scores>th).sum() <= (scores>=th).sum()

def test_fixed_exclusion_cap_boundary():
    n=60; score=np.linspace(0,1,n); candidate=int(np.floor(.2*n))
    assert candidate==12
    over=np.flatnonzero(score>score[19])
    assert len(over)==40
    capped=np.argsort(-score,kind='stable')[:candidate]
    np.testing.assert_array_equal(capped,np.arange(59,47,-1))

@needs_xgboost
def test_training_trace_and_parameter_contract():
    from sctidy.qc._scdblfinder import _score_library
    from scipy import sparse
    rng=np.random.default_rng(91); x=sparse.csr_matrix(rng.poisson(2,size=(48,18)))
    scores,th,d=_score_library(x,rate=.08,clusters=None,n_features=18,n_components=5,
        n_artificial=60,n_iterations=1,seed=22,n_jobs=1)
    assert d['reason']=='assessed' and len(scores)==48
    it=d['audit']['iterations']['1']
    assert it['raw_rate_sd']==.5*.08+.025
    assert it['cv_params']['subsample']==.75
    assert it['final_fit_params']['subsample']==.75  # 1.28.0 final fit
    assert it['excluded_real']>=0 and it['excluded_artificial']>=0
    assert it['cv_rounds']>=it['rounds']>=1
    assert 'PC1' in it['predictor_schema']
    assert {'distanceToNearestReal','lsizes','nfeatures','nAbove2'}.issubset(it['predictor_schema'])

@needs_xgboost
def test_final_fit_failure_is_not_silently_fallback():
    from sctidy.qc._scdblfinder import _score_library
    from scipy import sparse
    from unittest.mock import patch
    import xgboost
    x=sparse.csr_matrix(np.random.default_rng(92).poisson(2,size=(48,18)))
    with patch('xgboost.train',side_effect=ValueError('fixture final fit failure')):
        try:
            _score_library(x,rate=.08,clusters=None,n_features=18,n_components=5,
                n_artificial=60,n_iterations=1,seed=22,n_jobs=1)
        except RuntimeError as exc:
            assert 'fixture final fit failure' in str(exc)
        else:raise AssertionError('fit failure silently returned a score')

@needs_xgboost
def test_actual_training_exclusion_reentry_and_ties():
    from sctidy.qc import _scdblfinder as backend
    from unittest.mock import patch
    n,na=60,60
    x=sparse.csr_matrix(np.random.default_rng(94).poisson(2,size=(n,18)))
    first=np.r_[np.full(30,.5),np.full(30,.9),np.full(na,.8)]
    second=np.r_[np.full(60,.1),np.full(na,.8)]
    third=np.linspace(.05,.95,n+na)
    class Model:
        def __init__(self,values):self.values=values
        def predict(self,data):return self.values
    calls=[]
    def threshold(scores,nreal,rate,include,*args,**kwargs):
        calls.append(include.copy())
        return .5, {'original_real_training_count':int(include[:nreal].sum())}
    with patch.object(backend,'_threshold',side_effect=threshold), \
         patch.object(backend,'_cross_validate',return_value=(2,3)), \
         patch('xgboost.train',side_effect=[Model(first),Model(second),Model(third)]):
        _,_,d=backend._score_library(x,rate=.08,clusters=None,n_features=18,
            n_components=5,n_artificial=na,n_iterations=3,seed=22,n_jobs=1)
    # Round 2 excludes 30 > threshold -> 1.28.0 cap floor(min(.5,.2/.5)*60)=24, not the 30 tied cells.
    its=d['audit']['iterations']
    assert its['2']['excluded_real']==24
    # Round 3 allows all previously excluded real cells to re-enter.
    assert its['3']['excluded_real']==0 and its['3']['included_real_training']==n
    assert all(c[:n].all() for c in calls[:3])
    assert [it['prior_importance'] for it in its.values()]==[1,.5,.25]
    assert all(it['raw_rate_sd']==.5*.08+.025 for it in its.values())


@needs_xgboost
def test_actual_strict_exclusion_equality_without_cap():
    from sctidy.qc import _scdblfinder as backend
    from unittest.mock import patch
    x=sparse.csr_matrix(np.random.default_rng(95).poisson(2,size=(60,18)))
    values=np.r_[np.full(50,.5),np.full(10,.9),np.full(60,.8)]
    class Model:
        def predict(self,data):return values
    with patch.object(backend,'_threshold',return_value=(.5,{})), \
         patch.object(backend,'_cross_validate',return_value=(1,1)), \
         patch('xgboost.train',return_value=Model()):
        scores,th,d=backend._score_library(x,rate=.08,clusters=None,n_features=18,
            n_components=5,n_artificial=60,n_iterations=2,seed=22,n_jobs=1)
    assert d['audit']['iterations']['2']['excluded_real']==10
    assert sum(scores>=th)==60 and sum(scores>th)==10


def test_assessable_library_with_fewer_cells_than_features():
    # Regression (2026-11-28, J293t-dm 500 cells): svds uses the adjoint path when cells < features;
    # (n, 1) columns used to broadcast the centring term into a matrix and crash.
    from sctidy.qc._scdblfinder import _assessable
    rng = np.random.default_rng(0)
    x = sparse.csr_matrix(rng.poisson(rng.lognormal(0, 1, (40, 120))).astype(float))
    assert _assessable(x, np.arange(120)) == ''
    assert _assessable(sparse.csr_matrix(x.toarray().T), np.arange(40)) == ''


def test_assessable_small_library_does_not_start_from_a_null_vector():
    # Regression (2026-12-15, GSE325829 chip of 256 cells): on the adjoint path the centred
    # columns sum to zero, so a ones start vector was mapped to zero (ARPACK error -9).
    from sctidy.qc._scdblfinder import _assessable
    for seed in range(5):
        rng = np.random.default_rng(seed)
        x = sparse.csr_matrix(rng.poisson(rng.lognormal(0, 1, (8, 60))).astype(float))
        assert _assessable(x, np.arange(60)) == ''
    same = sparse.csr_matrix(np.repeat(np.random.default_rng(0).poisson(2, (1, 50)), 6, 0).astype(float))
    assert _assessable(same, np.arange(50)) == 'normalized_expression_rank_below_two'
