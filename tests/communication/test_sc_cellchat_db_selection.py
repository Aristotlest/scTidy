"""Native DB and selection regression against exported official R CellChat artefacts.

The artefacts are external (not versioned); the module is skipped only when they
are absent (override the location with SCTIDY_CELLCHAT_DB_ARTIFACTS).
"""
from tests import _paths
import os
from pathlib import Path
import sys
from copy import deepcopy
import numpy as np
import pandas as pd
import anndata as ad
import pytest
from scipy import sparse
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sctidy.communication import cellchat as cc
from sctidy.communication._cellchat_native import SOURCE_SHA, _wilcoxon

ART = Path(_paths.setting('SCTIDY_CELLCHAT_DB_ARTIFACTS') or _paths.MISSING_DIR)
if not (ART / 'oracle-expression.tsv').is_file():
    pytest.skip('external CellChat DB-selection R artefacts not available', allow_module_level=True)
RTOL, ATOL = 1e-10, 1e-12


def meta(species='human'):
    return dict(species=species,package_version='2.2.0',source_commit=SOURCE_SHA,
                schema='CellChatDB-2.2.0-native',database_version='CellChatDB v1+v2',
                provenance='Installed official R CellChat export; synthetic expression only')


def db(species='human'):
    return cc.import_cellchat_db(species=species,metadata=meta(species),directory=ART/species)


def expression():
    x=pd.read_csv(ART/'oracle-expression.tsv',sep='\t',index_col=0)
    a=ad.AnnData(x.to_numpy(),obs=pd.DataFrame({'group':['a']*12+['b']*12},index=x.index),var=pd.DataFrame(index=x.columns))
    a.uns['sctidy']={'sources':{'X':{'kind':'log1p_normalized'}}}
    return a


def select(a=None,database=None,**kw):
    kw.setdefault('p_value_cutoff',1)
    return cc.select_cellchat_resource(expression() if a is None else a,database=db() if database is None else database,
        source='X',groupby='group',species='human',**kw)


@pytest.mark.parametrize('sp,counts',[('human',[3233,338,32,26827]),('mouse',[3379,337,33,25520])])
def test_official_import_exact(sp,counts):
    d=db(sp)
    assert list(d['counts'].values())==counts
    for name,table in d['tables'].items():
        expected=pd.read_csv(ART/sp/(name+'.tsv'),sep='\t',dtype=str,keep_default_na=False)
        expected=expected.set_index(expected.columns[0]); expected.index.name=None
        pd.testing.assert_frame_equal(table,expected)
    assert len(d['file_sha256'])==4
    assert d['tables']['interaction'].index[0]=='TGFB1_TGFBR1_TGFBR2'
    assert 'TGFb agonist' in d['tables']['cofactor'].index


def test_actual_r_selection_and_native_computation():
    a=expression(); before=a.copy(); s=select(a)
    assert set(s['signaling_genes'])==set((ART/'oracle-signaling.txt').read_text().splitlines())
    # CellChat marker columns mapped to the scTidy names on the comparison side.
    ref=pd.read_csv(ART/'oracle-markers.tsv',sep='\t').rename(columns={'features':'gene_id','pvalues.adj':'pvalues_adj','pct.1':'pct_1','pct.2':'pct_2'})
    ref=ref.sort_values(['clusters','gene_id']).reset_index(drop=True)
    got=s['markers'].sort_values(['clusters','gene_id']).reset_index(drop=True)
    assert got[['clusters','gene_id']].equals(ref[['clusters','gene_id']])
    for col in ['pvalues','pvalues_adj','logFC','pct_1','pct_2']:
        np.testing.assert_allclose(got[col],ref[col],rtol=RTOL,atol=ATOL,equal_nan=True)
    assert set(s['selected_interactions'].index)==set((ART/'oracle-interactions.txt').read_text().splitlines())
    # Oracle was generated with upstream computeCommunProb(population.size = FALSE).
    result=cc.infer_cellchat_native(a,selection=s,source='X',groupby='group',species='human',n_boot=2,population_size=False)
    expected=pd.read_csv(ART/'oracle-prob.tsv',sep='\t',index_col=0).to_numpy()
    np.testing.assert_allclose(result['interactions'].prob.to_numpy().reshape(2,2),expected,rtol=RTOL,atol=ATOL)
    np.testing.assert_array_equal(a.X,before.X); assert a.uns==before.uns
    pd.testing.assert_frame_equal(a.obs,before.obs)
    # Independent arithmetic, using only native table values and NumPy.
    d=s['database']; row=s['selected_interactions'].iloc[0]; genes=list(a.var_names)
    z=a.X/a.X.max(); q=np.array([(np.quantile(z[k:k+12],.25,axis=0)+2*np.quantile(z[k:k+12],.5,axis=0)+np.quantile(z[k:k+12],.75,axis=0))/4 for k in [0,12]])
    L=q[:,genes.index(row.ligand)]
    sub=[v for v in d['tables']['complex'].loc[row.receptor] if v]
    R=np.prod(q[:,[genes.index(v) for v in sub]],axis=1)**(1/len(sub))
    for name,activation in [('co_A_receptor',True),('co_I_receptor',False)]:
        if row[name]:
            members=[v for v in d['tables']['cofactor'].loc[row[name]] if v and v in genes]
            factor=np.prod(1+q[:,[genes.index(v) for v in members]],axis=1)
            R=R*factor if activation else R/factor
    lr=np.outer(L,R); expected_hand=lr/(.5+lr)
    for name,activation in [('agonist',True),('antagonist',False)]:
        if row[name]:
            members=[v for v in d['tables']['cofactor'].loc[row[name]] if v and v in genes]
            vals=q[:,[genes.index(v) for v in members]]
            f=np.prod(1+vals/(.5+vals),axis=1) if activation else np.prod(.5/(.5+vals),axis=1)
            expected_hand*=np.outer(f,f)
    assert len([v for v in d['tables']['cofactor'].loc[row.agonist] if v])>1
    np.testing.assert_allclose(expected_hand,expected,rtol=RTOL,atol=ATOL)


def test_independent_rank_statistics():
    ref=pd.read_csv(ART/'oracle-rank.tsv',sep='\t').set_index('case').p
    # U=0 has two extreme allocations among choose(6,3)=20 allocations.
    assert _wilcoxon(np.array([1,2,3]),np.array([4,5,6]))==pytest.approx(2/20)
    assert ref['exact']==pytest.approx(2/20)
    x=np.array([0,0,2,3]); y=np.array([0,1,1,4])
    # R >= 4.5: both n < 50, so the exact test runs under ties, using the permutation
    # distribution of the average ranks (2,2,6,7 | 2,4.5,4.5,8): enumerate all 70 splits.
    from itertools import combinations
    from scipy.stats import rankdata
    r=rankdata(np.concatenate([x,y])); w=r[:4].sum()-10
    null=np.array([r[list(c)].sum()-10 for c in combinations(range(8),4)])
    hand=min(2*np.mean(null<=w+1e-8),2*np.mean(null>=w-1e-8),1)
    assert _wilcoxon(x,y)==pytest.approx(hand,rel=RTOL,abs=ATOL)
    assert ref['ties']==pytest.approx(hand,rel=RTOL,abs=ATOL)
    # Constant input: R 4.6 exact branch gives 1 (point-mass distribution).
    assert _wilcoxon(np.ones(4),np.ones(4))==1.0
    assert ref['constant']==1.0


@pytest.mark.parametrize('matrix',[np.asarray,sparse.csr_matrix,sparse.csc_matrix])
def test_sparse_axis_order_source_nonmutation(matrix):
    a=expression(); base=select(a)
    a=a[::-1,::-1].copy(); a.X=matrix(a.X)
    a.layers['norm']=a.X.copy(); a.raw=a.copy()
    for source in ['X','raw','layer:norm']:
        a.uns['sctidy']['sources'][source]={'kind':'log1p_normalized'}
        s=cc.select_cellchat_resource(a,database=db(),source=source,groupby='group',species='human',p_value_cutoff=1)
        for name in ['pvalues','logFC','pct_1','pct_2','pvalues_adj']:
            left=s['gene_evidence'].set_index(['clusters','gene_id'])[name].sort_index()
            right=base['gene_evidence'].set_index(['clusters','gene_id'])[name].sort_index()
            np.testing.assert_allclose(left,right,rtol=RTOL,atol=ATOL,equal_nan=True)
        assert set(s['selected_interactions'].index)==set(base['selected_interactions'].index)


@pytest.mark.parametrize('change',['species','schema','version','dangling','cofactor','absent_subunit','duplicate_id'])
def test_corrupted_native_tables(change):
    d=db(); t=d['tables']; m=meta()
    if change=='species': m['species']='mouse'
    elif change=='schema': t['interaction']['new_field']='x'
    elif change=='version': m['database_version']='future'
    elif change=='dangling': t['interaction'].iloc[0,t['interaction'].columns.get_loc('ligand')]='missing'
    elif change=='cofactor': t['interaction'].iloc[0,t['interaction'].columns.get_loc('agonist')]='TGFB1'
    elif change=='absent_subunit': t['complex'].iloc[0,0]='missing'
    elif change=='duplicate_id': t['complex'].index=['dup']*len(t['complex'])
    with pytest.raises(ValueError): cc.import_cellchat_db(species='human',metadata=m,tables=t)


def test_missing_complex_subunit_and_partial_overexpression():
    a=expression(); s=select(a)
    assert 'TGFB1_TGFBR1_TGFBR2' in s['selected_interactions'].index
    # One subunit being overexpressed suffices, but all must exist in signaling.
    a.X[:,a.var_names.get_loc('TGFBR2')]=1
    s=select(a)
    assert 'TGFB1_TGFBR1_TGFBR2' in s['selected_interactions'].index
    assert set(s['selected_interactions'].index)==set((ART/'oracle-partial-interactions.txt').read_text().splitlines())
    a=a[:,a.var_names!='TGFBR2'].copy(); s=select(a)
    assert set(s['selected_interactions'].index)==set((ART/'oracle-missing-interactions.txt').read_text().splitlines())
    assert 'TGFB1_TGFBR1_TGFBR2' not in s['selected_interactions'].index
    assert s['interaction_audit'].loc['TGFB1_TGFBR1_TGFBR2','reason']=='absent_LR_subunits'


def test_small_synthetic_database_and_mutable_inputs():
    original=db(); t={k:v.iloc[:0].copy() for k,v in original['tables'].items()}
    t['interaction']=original['tables']['interaction'].iloc[:1].copy()
    t['complex']=original['tables']['complex'].loc[['TGFbR1_R2']].copy()
    ids=[v for v in t['interaction'].iloc[0][['agonist','antagonist','co_A_receptor','co_I_receptor']] if v]
    t['cofactor']=original['tables']['cofactor'].loc[ids].copy()
    genes={'TGFB1','TGFBR1','TGFBR2'}|{v for v in t['cofactor'].to_numpy().ravel() if v}
    t['geneInfo']=original['tables']['geneInfo'].loc[original['tables']['geneInfo'].Symbol.isin(genes)].copy()
    d=cc.import_cellchat_db(species='human',metadata=meta(),tables=t)
    assert d['counts']['interaction']==1
    t['complex'].iloc[0,0]='CORRUPTED'
    assert d['tables']['complex'].iloc[0,0]!='CORRUPTED'
    with pytest.raises(ValueError): cc.import_cellchat_db(species='human',metadata=meta(),tables=t)
    a=expression(); s=select(a,database=d,variable_both=False,only_pos=False)
    assert len(s['selected_interactions'])==1
    a.obs.iloc[0,0]='changed'
    with pytest.raises(ValueError,match='cell axis/labels'):
        cc.infer_cellchat_native(a,selection=s,source='X',groupby='group',species='human',n_boot=1)


def test_native_bridge_budget_before_dense_slice():
    a=expression(); s=select(a)
    with pytest.raises(MemoryError):
        cc.infer_cellchat_native(a,selection=s,source='X',groupby='group',species='human',n_boot=1,memory_budget_mb=1e-10)


def test_degenerate_selection_and_errors():
    a=expression(); a.X[:]=0
    s=select(a); assert not len(s['selected_interactions']); assert set(s['gene_evidence'].reason)=={'detection'}
    a=expression(); a.obs['group']='a'
    with pytest.raises(ValueError): select(a)
    for kw in [{'do_fast':True},{'design':'paired'},{'p_value_cutoff':2},{'memory_budget_mb':1e-8}]:
        with pytest.raises((ValueError,MemoryError)): select(**kw)
    a=expression(); a.uns['sctidy']['sources']['X']['kind']='normalized'
    with pytest.raises(ValueError): select(a)


def test_scaling_uses_all_db_signaling_not_all_source():
    a=expression(); s=select(a)
    baseline=cc.infer_cellchat_native(a,selection=s,source='X',groupby='group',species='human',n_boot=1)
    b=ad.AnnData(np.column_stack([a.X,np.full(a.n_obs,10000)]),obs=a.obs.copy(),var=pd.DataFrame(index=[*a.var_names,'NOT_A_DB_GENE']))
    b.uns=deepcopy(a.uns)
    got=cc.infer_cellchat_native(b,selection=s,source='X',groupby='group',species='human',n_boot=1)
    np.testing.assert_allclose(baseline['interactions'].prob,got['interactions'].prob,rtol=RTOL,atol=ATOL)


def test_native_source_defaults_to_the_selection_source():
    # source=None takes selection['provenance']['source']; an explicit other source still raises.
    a=expression(); s=select(a)
    got=cc.infer_cellchat_native(a,selection=s,groupby='group',species='human',n_boot=1)
    want=cc.infer_cellchat_native(a,selection=s,source='X',groupby='group',species='human',n_boot=1)
    pd.testing.assert_frame_equal(got['interactions'],want['interactions'])
    a.layers['copy']=a.X.copy(); a.uns['sctidy']['sources']['layer:copy']={'kind':'log1p_normalized'}
    with pytest.raises(ValueError,match='selection source/groupby mismatch'):
        cc.infer_cellchat_native(a,selection=s,source='layer:copy',groupby='group',species='human',n_boot=1)


def test_flatten_matches_native_bridge():
    # flatten_cellchat_db on the selected interactions gives the resource infer_cellchat_native scores.
    a=expression(); s=select(a)
    universe=set(s['signaling_genes'])
    sub={'tables':{**s['database']['tables'],'interaction':s['selected_interactions']}}
    flat=cc.flatten_cellchat_db(sub,genes=universe)
    assert flat['interaction_id'].tolist()==s['selected_interactions'].index.tolist()
    native=cc.infer_cellchat_native(a,selection=s,source='X',groupby='group',species='human',n_boot=2,population_size=False)
    direct=cc.infer_cellchat_communication(_signaling(a,s),source='X',groupby='group',
        species='human',resource=flat,n_boot=2,population_size=False)
    np.testing.assert_allclose(direct['interactions'].prob.to_numpy(),native['interactions'].prob.to_numpy(),rtol=0,atol=0)
    pathway=s['selected_interactions']['pathway_name'].iloc[0]
    one=cc.flatten_cellchat_db(db(),pathways=[pathway],genes=a.var_names)
    assert set(one['pathway_name'])=={pathway}
    assert set(flat.loc[flat.pathway_name==pathway,'interaction_id'])<=set(one['interaction_id'])


def _signaling(a,s):
    genes=list(a.var_names[a.var_names.isin(s['signaling_genes'])])
    out=ad.AnnData(X=a[:,genes].X.copy(),obs=a.obs.copy(),var=pd.DataFrame(index=genes))
    out.uns['sctidy']={'sources':{'X':{'kind':'normalized'}}}
    return out
