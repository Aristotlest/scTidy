"""Synthetic exact-mode Seurat 6.0.1 oracle (R 4.6.2); no research data."""
from tests import _paths
import os
import subprocess
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.annotation.anchor_transfer import find_transfer_anchors, transfer_anchor_labels, _weight_matrix

R = _paths.RSCRIPT
# Same explicit library as the filter oracle (the reference R library).
R_ENV = _paths.r_env()


def fixture():
    rng = np.random.default_rng(712)
    x = np.log1p(rng.poisson(rng.uniform(1, 12, (44, 16))))
    y = np.log1p(rng.poisson(rng.uniform(1, 12, (37, 16))))
    a = ad.AnnData(x, obs=pd.DataFrame(index=[f'r{i:03}' for i in range(44)]),var=pd.DataFrame(index=[f'g{i:02}' for i in range(16)]))
    b = ad.AnnData(y, obs=pd.DataFrame(index=[f'q{i:03}' for i in range(37)]),var=a.var.copy())
    labels = pd.Series(['A','B','C','A']*11,index=a.obs_names)
    return a,b,labels


def find(a,b,**kw):
    args = dict(features=list(a.var_names), reference_source='X', query_source='X', expression_scale='LogNormalize', n_pcs=6, k_anchor=4,k_score=9)
    args.update(kw)
    return find_transfer_anchors(a,b,**args)


def test_default_features_and_filter_boundaries():
    from sctidy.annotation.anchor_transfer import run_seurat_label_transfer
    a,b,labels = fixture()
    with pytest.raises(ValueError, match='highly_variable'):
        find(a,b,features=None)
    a.var['highly_variable'] = [True]*12 + [False]*4
    b = b[:, 1:].copy()
    expected = find(a,b,features=list(a.var_names[1:12]))
    actual = find(a,b,features=None)
    assert actual['provenance']['features'] == list(a.var_names[1:12])
    pd.testing.assert_frame_equal(actual['anchors'], expected['anchors'])
    with pytest.warns(UserWarning, match='k.filter'):
        filtered = find(a,b,features=None,k_filter=200)
    pd.testing.assert_frame_equal(filtered['anchors'], actual['anchors'])
    for bad in (True, 0, -1, 2.5):
        with pytest.raises(ValueError, match='k_filter'):
            find(a,b,features=None,k_filter=bad)
    a.obs['type'] = labels
    with pytest.warns(UserWarning, match='k.filter'):
        result = run_seurat_label_transfer(a,'type',b,reference_source='X',
            query_source='X',expression_scale='LogNormalize',n_pcs=6,k_anchor=4,
            k_score=9,k_weight=8,return_type='predictions')
    expected_predictions = transfer_anchor_labels(expected,labels,k_weight=8)['predictions']
    np.testing.assert_array_equal(result['Transfer_predicted_id'], expected_predictions.predicted_label)


def test_filter_active_and_small_reference():
    a,b,_ = fixture()
    unfiltered = find(a,b)
    filtered = find(a,b,k_filter=5)
    assert 0 < len(filtered['anchors']) < len(unfiltered['anchors'])
    with pytest.warns(UserWarning, match='anchor cells'):
        kept = find(a[:32].copy(),b,k_filter=35)
    pd.testing.assert_frame_equal(kept['anchors'],find(a[:32].copy(),b)['anchors'])


@pytest.mark.parametrize('values', [[1]*16, [True]*15+[None], [False]*16])
def test_default_features_invalid_or_empty(values):
    a,b,_ = fixture()
    a.var['highly_variable'] = values
    with pytest.raises(ValueError, match='highly_variable|features'):
        find(a,b,features=None)


def test_top_dim_features_r_balanced_rounding():
    from sctidy.integration.seurat_integration import _top_dim_features
    # Five available genes: R round(5/2)=2, so the middle gene is excluded.
    # Four extremes first appear at nfeatures=3 (round(3/2)=2).
    np.testing.assert_array_equal(_top_dim_features(np.array([[-4.],[-1.],[0.],[2.],[3.]])),
                                  [4,3,0,1])


@pytest.mark.parametrize('l2_norm',[True, False])
def test_pinned_r_oracle(tmp_path,l2_norm):
    a,b,labels = fixture()
    pd.DataFrame(a.X.T,index=a.var_names,columns=a.obs_names).to_csv(tmp_path/'r.csv')
    pd.DataFrame(b.X.T,index=b.var_names,columns=b.obs_names).to_csv(tmp_path/'q.csv')
    script = r'''
    suppressPackageStartupMessages(library(Seurat))
    stopifnot(as.character(packageVersion('Seurat')) == '6.0.1')
    stopifnot(as.character(packageVersion('RANN')) == '2.6.3')
    stopifnot(as.character(packageVersion('RcppAnnoy')) == '0.0.23')
    options(Seurat.object.assay.version='v3')
    x <- as.matrix(read.csv('r.csv',row.names=1,check.names=FALSE))
    y <- as.matrix(read.csv('q.csv',row.names=1,check.names=FALSE))
    r <- CreateSeuratObject(counts=x); q <- CreateSeuratObject(counts=y)
    r <- SetAssayData(r,layer='data',new.data=as(x,'dgCMatrix'))
    q <- SetAssayData(q,layer='data',new.data=as(y,'dgCMatrix'))
    features <- rownames(x)
    r <- ScaleData(r,features=features,verbose=FALSE)
    write.csv(t(GetAssayData(r,layer='scale.data')),'scaled.csv')
    r <- RunPCA(r,features=features,npcs=6,approx=FALSE,verbose=FALSE)
    write.csv(Embeddings(r[['pca']]),'reference.csv')
    write.csv(Loadings(r[['pca']]),'loadings.csv')
    proj <- ProjectCellEmbeddings(query=q,reference=r,reduction='pca',dims=1:6,normalization.method='LogNormalize',verbose=FALSE)
    write.csv(proj,'projection.csv')
    # Use full high-level branch, not just an isolated MNN surrogate.
    s <- FindTransferAnchors(reference=r,query=q,features=features,npcs=6,dims=1:6,
         approx.pca=FALSE,nn.method='rann',eps=0,k.anchor=4,k.score=9,verbose=FALSE)
    write.csv(s@anchors,'anchors.csv',row.names=FALSE)
    # Test-only exact mode; retain unmodified Annoy diagnostic separately.
    labels <- rep(c('A','B','C','A'),11)
    wa <- TransferData(s,refdata=labels,k.weight=8,verbose=FALSE,only.weights=TRUE,n.trees=100)
    write.csv(as.matrix(wa),'weights_annoy_diagnostic.csv')
    trace('FindWeights',where=asNamespace('Seurat'),tracer=quote(nn.method <- 'rann'),print=FALSE)
    pred <- TransferData(s,refdata=labels,k.weight=8,verbose=FALSE,n.trees=100)
    write.csv(pred,'predictions.csv')
    w <- TransferData(s,refdata=labels,k.weight=8,verbose=FALSE,only.weights=TRUE,n.trees=100)
    write.csv(as.matrix(w),'weights.csv')
    ob <- s@object.list[[1]]
    ob <- Seurat:::SetIntegrationData(ob,integration.name='integrated',slot='anchors',new.data=s@anchors)
    ob <- Seurat:::SetIntegrationData(ob,integration.name='integrated',slot='neighbors',new.data=list(cells1=s@reference.cells,cells2=s@query.cells))
    ob <- Seurat:::FindIntegrationMatrix(ob,verbose=FALSE)
    ob <- Seurat:::FindWeights(ob,reduction=ob[['pcaproject']],dims=1:6,k=8,nn.method='rann',eps=0,verbose=FALSE)
    write.csv(as.matrix(Seurat:::GetIntegrationData(ob,integration.name='integrated',slot='weights')),'weights_exact.csv')
    '''
    script = script.replace("approx.pca=FALSE,nn.method='rann'", "l2.norm=" + ('TRUE' if l2_norm else 'FALSE') + ",approx.pca=FALSE,nn.method='rann'")
    run = subprocess.run([R,'--vanilla','-e',script],cwd=tmp_path,env=R_ENV,capture_output=True,text=True,timeout=90)
    (tmp_path/'r-stderr.txt').write_text(run.stderr)
    assert run.returncode == 0, run.stderr
    s = find(a,b,l2_norm=l2_norm)
    read = lambda name: pd.read_csv(tmp_path/name,index_col=0).to_numpy()
    x = a.X
    np.testing.assert_allclose(np.minimum((x-x.mean(0))/x.std(0,ddof=1),10),read('scaled.csv'),atol=2e-12,rtol=2e-12)
    # Sign alignment only; nondegenerate singular values in this fixture.
    sign = np.sign((s['loadings'].to_numpy()*read('loadings.csv')).sum(0))
    np.testing.assert_allclose(s['loadings']*sign,read('loadings.csv'),atol=2e-10,rtol=2e-10)
    np.testing.assert_allclose(s['reference_embedding']*sign,read('reference.csv'),atol=2e-10,rtol=2e-10)
    np.testing.assert_allclose(s['query_embedding']*sign,read('projection.csv'),atol=2e-10,rtol=2e-10)
    ranchors = pd.read_csv(tmp_path/'anchors.csv')
    anchors = s['anchors']
    np.testing.assert_array_equal(a.obs_names.get_indexer(anchors.reference_cell)+1,ranchors.cell1)
    # TransferAnchorSet uses LOCAL query indices.
    np.testing.assert_array_equal(b.obs_names.get_indexer(anchors.query_cell)+1,ranchors.cell2)
    np.testing.assert_allclose(anchors.score,ranchors.score,atol=1e-12,rtol=1e-12)
    result = transfer_anchor_labels(s,labels,k_weight=8)
    for name in ['weights_exact.csv','weights.csv']:
        np.testing.assert_allclose(result['weights'].toarray(),read(name),atol=2e-10,rtol=2e-10)
    # R's default Annoy weighting path (n.trees=100) is approximate; scTidy
    # supports only the exact path. On this fixture Annoy finds the same
    # neighbours (same support); its float32 distances leave ~4e-8..8e-8.
    annoy = read('weights_annoy_diagnostic.csv')
    np.testing.assert_array_equal(result['weights'].toarray() != 0, annoy != 0)
    assert float(np.abs(result['weights'].toarray()-annoy).max()) < 1e-6
    pred = pd.read_csv(tmp_path/'predictions.csv',index_col=0)
    for c in result['class_scores']:
        np.testing.assert_allclose(result['class_scores'][c],pred[f'prediction.score.{c}'],atol=2e-10,rtol=2e-10)
    np.testing.assert_array_equal(result['predictions'].predicted_label,pred['predicted.id'])


def test_hand_weighting_duplicate_anchor_truncation():
    anchors = pd.DataFrame(dict(reference_cell=['r0','r1','r2','r3'],query_cell=['q0','q0','q1','q2'],score=[1.,.5,1.,1.]))
    q = pd.DataFrame([[0.],[1.],[3.],[.5]],index=['q0','q1','q2','q3'])
    w = _weight_matrix(anchors,q,3,1.).toarray()
    # q3 unique-cell distances .5,.5,2.5 -> affinities .8,.8,0;
    # expansion keeps q0's TWO anchors, then q1's one anchor.
    expected = 1-np.exp(-np.array([.8,.4,.8])/4)
    np.testing.assert_allclose(w[:,3],np.r_[expected/expected.sum(),0],atol=1e-15)
    np.testing.assert_allclose(w.sum(0),1,atol=1e-15)


@pytest.mark.parametrize('source',['X','raw','layer:lognorm'])
@pytest.mark.parametrize('storage',['dense','csr','csc'])
def test_sources_permutations_nonmutation(source,storage):
    a,b,labels = fixture()
    s = find(a,b)
    expected = transfer_anchor_labels(s,labels,k_weight=8)
    for z in (a,b):
        if storage != 'dense': z.X = getattr(sparse,storage+'_matrix')(z.X)
        z.raw = z.copy()
        z.layers['lognorm'] = z.X.copy()
    # Query cell and feature order are irrelevant. Reference cell order is NOT:
    # as in R, anchor rows follow reference input order and FindWeights truncates
    # at k_weight anchors, so only the anchor set/scores are reference-order free.
    ref_reversed = a[::-1].copy()
    a = a[:,::-1].copy(); b = b[::-1,::-1].copy()
    before = a.copy(), b.copy()
    actual = find(a,b,reference_source=source,query_source=source,features=list(reversed(a.var_names)))
    result = transfer_anchor_labels(actual,labels.sample(frac=1,random_state=1),k_weight=8)
    np.testing.assert_allclose(result['class_scores'].loc[expected['class_scores'].index],expected['class_scores'],atol=1e-12)
    pd.testing.assert_frame_equal(actual['anchors'], s['anchors'])
    flipped = find(ref_reversed,b,reference_source=source,query_source=source)['anchors']
    key = ['reference_cell','query_cell']
    pd.testing.assert_frame_equal(flipped.sort_values(key).reset_index(drop=True),
                                  s['anchors'].sort_values(key).reset_index(drop=True))
    for z,old in zip((a,b),before):
        np.testing.assert_array_equal(z.X.toarray() if sparse.issparse(z.X) else z.X,old.X.toarray() if sparse.issparse(old.X) else old.X)
        pd.testing.assert_frame_equal(z.obs,old.obs)
        assert not z.uns and not z.obsm


@pytest.mark.parametrize('kw',[dict(normalization_method='SCT'),dict(reduction='lsiproject'),dict(nn_method='annoy'),dict(approx_pca=True)])
def test_reject_unsupported(kw):
    a,b,_ = fixture()
    with pytest.raises(NotImplementedError): find(a,b,**kw)


def test_input_boundaries():
    a,b,labels = fixture()
    with pytest.raises(ValueError,match='features'): find(a,b,features=['missing'])
    with pytest.raises(ValueError,match='max_dense_bytes'): find(a,b,max_dense_bytes=10)
    with pytest.raises(ValueError): find(a,b,n_pcs=True)
    bad = a.copy(); bad.X[:,0]=0
    with pytest.raises(ValueError,match='zero-variance'): find(bad,b)
    bad = a.copy(); bad.X[:]=bad.X[:,[0]]
    with pytest.raises(ValueError,match='rank'): find(bad,b)
    s = find(a,b)
    with pytest.raises(TypeError,match='continuous'): transfer_anchor_labels(s,labels.to_numpy(),k_weight=8)
    with pytest.raises(ValueError,match='cover'): transfer_anchor_labels(s,labels.iloc[:-1],k_weight=8)
    with pytest.raises(NotImplementedError): transfer_anchor_labels(s,labels,weight_reduction='pca')
    with pytest.raises(ValueError,match='max_dense_bytes'): transfer_anchor_labels(s,labels,k_weight=8,max_dense_bytes=10)
    s['anchors'].loc[:,'score']=0
    with pytest.raises(ValueError,match='uncovered'): transfer_anchor_labels(s,labels,k_weight=8)


def test_exact_ties_and_zero_bandwidth():
    from sctidy._utils._neighbors import _knn
    ix,dist = _knn(np.array([[0.],[0.],[1.]]),np.array([[0.]]),3)
    np.testing.assert_array_equal(ix,[[0,1,2]])
    anchors = pd.DataFrame(dict(query_cell=['a','b'],score=[1.,1.]))
    with pytest.raises(ValueError,match='zero kth'):
        _weight_matrix(anchors,pd.DataFrame([[0.],[0.]],index=['a','b']),2,1.)


def test_clipped_scaling_and_thin_wrapper(tmp_path):
    from sctidy.core.tidy_object import sctidy_object
    a,b,_ = fixture()
    result = sctidy_object(b).find_transfer_anchors(a, features=list(a.var_names),
        reference_source='X',query_source='X',expression_scale='LogNormalize',
        n_pcs=6,k_anchor=4,k_score=9)
    assert len(result['anchors']) > 0
    # More than 100 cells are necessary for a single outlier to exceed z=10.
    rng = np.random.default_rng(19)
    x = rng.uniform(0,1,(130,5)); x[0,0] = 1000
    y = rng.uniform(0,1,(35,5)); y[0,0] = 2000
    a = ad.AnnData(x,obs=pd.DataFrame(index=[f'r{i:03}' for i in range(130)]),var=pd.DataFrame(index=[f'g{i}' for i in range(5)]))
    b = ad.AnnData(y,obs=pd.DataFrame(index=[f'q{i:03}' for i in range(35)]),var=a.var.copy())
    s = find(a,b,n_pcs=3,k_anchor=3,k_score=7)
    pd.DataFrame(x.T).to_csv(tmp_path/'x.csv')
    pd.DataFrame(y.T).to_csv(tmp_path/'y.csv')
    script = r'''suppressPackageStartupMessages(library(Seurat))
    x <- as.matrix(read.csv('x.csv',row.names=1)); y <- as.matrix(read.csv('y.csv',row.names=1))
    z <- Seurat:::FastSparseRowScale(as(x,'dgCMatrix'),display_progress=FALSE)
    p <- prcomp(t(z),rank.=3)
    w <- Seurat:::FastSparseRowScaleWithKnownStats(as(y,'dgCMatrix'),mu=rowMeans(x),sigma=apply(x,1,sd),display_progress=FALSE)
    write.csv(p$rotation[,1:3],'load.csv'); write.csv(p$x[,1:3],'ref.csv')
    write.csv(t(w) %*% p$rotation[,1:3],'qry.csv')'''
    run = subprocess.run([R,'--vanilla','-e',script],cwd=tmp_path,capture_output=True,text=True,timeout=30)
    assert run.returncode == 0,run.stderr
    load = pd.read_csv(tmp_path/'load.csv',index_col=0).to_numpy()
    sign = np.sign((s['loadings'].to_numpy()*load).sum(0))
    assert abs(s['feature_statistics'].pca_center.iloc[0]) > .001
    np.testing.assert_allclose(s['reference_embedding']*sign,pd.read_csv(tmp_path/'ref.csv',index_col=0),atol=2e-10,rtol=2e-10)
    np.testing.assert_allclose(s['query_embedding']*sign,pd.read_csv(tmp_path/'qry.csv',index_col=0),atol=2e-10,rtol=2e-10)
