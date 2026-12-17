"""Synthetic high-level Seurat oracle for filtering and default HVG selection."""
from tests import _paths
import json
import os
import subprocess

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.annotation.anchor_transfer import find_transfer_anchors, transfer_anchor_labels

R = _paths.RSCRIPT


@pytest.mark.parametrize('default_features', [False, True])
def test_filter_200_r_oracle(tmp_path, default_features):
    rng = np.random.default_rng(713)
    genes = pd.Index([f'g{i:03}' for i in range(260)])
    profile = rng.uniform(.4, 1.2, (3, 260))
    for c in range(3):
        profile[c, c*60:(c+1)*60] += 2
    ref_class, qry_class = np.arange(240) % 3, np.arange(630) % 3
    x = np.maximum(0, profile[ref_class] + rng.normal(0, .8, (240, 260)))
    y = np.maximum(0, profile[qry_class] + rng.normal(0, .8, (630, 260)))
    # Heterogeneous positive expression magnitude challenges the difference
    # between projected-PC neighbors and row-normalized expression neighbors.
    x *= rng.lognormal(0, .8, (240, 1))
    y *= rng.lognormal(0, .8, (630, 1))
    a = ad.AnnData(x, obs=pd.DataFrame(index=[f'r{i:03}' for i in range(240)]),
                   var=pd.DataFrame(index=genes))
    b = ad.AnnData(y, obs=pd.DataFrame(index=[f'q{i:03}' for i in range(630)]),
                   var=a.var.copy())
    a.var['highly_variable'] = np.arange(260) % 7 != 0
    selected = genes[a.var.highly_variable] if default_features else genes
    for name, obj in [('r', a), ('q', b)]:
        pd.DataFrame(obj.X.T, index=obj.var_names, columns=obj.obs_names).to_csv(tmp_path/f'{name}.csv')
    pd.Series(selected).to_csv(tmp_path/'features.csv',index=False,header=False)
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
    f <- readLines('features.csv'); VariableFeatures(r) <- f
    features <- FEATURES
    s <- FindTransferAnchors(r,q,features=features,npcs=6,dims=1:6,
        k.anchor=5,k.score=30,k.filter=200,approx.pca=FALSE,nn.method='rann',eps=0,verbose=FALSE)
    write.csv(s@anchors,'anchors.csv',row.names=FALSE)
    top <- Seurat:::TopDimFeatures(s@object.list[[1]],reduction='pcaproject.l2',
        dims=1:6,features.per.dim=100,max.features=200,projected=TRUE)
    writeLines(top,'top.txt')
    labels <- c('A','B','C')[(0:239)%%3+1]
    set.seed(42)
    sa <- FindTransferAnchors(r,q,features=features,npcs=6,dims=1:6,
        k.anchor=5,k.score=30,k.filter=200,verbose=FALSE)
    pa <- TransferData(sa,refdata=labels,k.weight=50,verbose=FALSE)
    write.csv(pa,'default.csv')
    trace('FindWeights',where=asNamespace('Seurat'),tracer=quote(nn.method <- 'rann'),print=FALSE)
    pred <- TransferData(s,refdata=labels,k.weight=50,verbose=FALSE)
    write.csv(pred,'predictions.csv')
    '''.replace('FEATURES', 'NULL' if default_features else 'f')
    env = _paths.r_env()
    run = subprocess.run([R,'--vanilla','-e',script],cwd=tmp_path,env=env,
                         capture_output=True,text=True,timeout=180)
    (tmp_path/'r-stderr.txt').write_text(run.stderr)
    assert run.returncode == 0, run.stderr
    args = dict(features=None if default_features else list(selected),
        reference_source='X',query_source='X',
        n_pcs=6,k_anchor=5,k_score=30)
    unfiltered = find_transfer_anchors(a,b,**args)
    s = find_transfer_anchors(a,b,**args,k_filter=200)
    anchors = s['anchors']
    assert len(anchors) < len(unfiltered['anchors'])
    # Direct source oracle also catches a wrong Top rounding or feature cap.
    from sctidy.integration.seurat_integration import _top_dim_features
    chosen = s['loadings'].index[_top_dim_features(s['loadings'].to_numpy())]
    assert set(chosen) == set((tmp_path/'top.txt').read_text().splitlines())
    assert len(chosen) < 200
    ra = pd.read_csv(tmp_path/'anchors.csv')
    py_pairs = list(zip(a.obs_names.get_indexer(anchors.reference_cell)+1,
                        b.obs_names.get_indexer(anchors.query_cell)+1))
    r_pairs = list(zip(ra.cell1, ra.cell2))
    union = set(py_pairs) | set(r_pairs)
    jaccard = len(set(py_pairs) & set(r_pairs)) / len(union)
    r_scores = dict(zip(r_pairs,ra.score))
    score_error = max(abs(v-r_scores[p]) for p,v in zip(py_pairs,anchors.score) if p in r_scores)
    result = transfer_anchor_labels(s,pd.Series(np.array(['A','B','C'])[ref_class],index=a.obs_names))['predictions']
    pred = pd.read_csv(tmp_path/'predictions.csv',index_col=0)
    default = pd.read_csv(tmp_path/'default.csv',index_col=0)
    agreement = float(np.mean(result.predicted_label.to_numpy() == pred['predicted.id'].to_numpy()))
    max_error = float(np.max(np.abs(result.prediction_score.to_numpy()-pred['prediction.score.max'].to_numpy())))
    default_agreement = float(np.mean(result.predicted_label.to_numpy() == default['predicted.id'].to_numpy()))
    metrics = dict(scenario='features_NULL' if default_features else 'k_filter_200',
        candidates=len(unfiltered['anchors']),retained=len(anchors),r_retained=len(ra),
        selected_filter_features=len(chosen),anchor_jaccard=jaccard,
        anchor_score_max_difference=score_error,label_agreement=agreement,
        prediction_score_max_difference=max_error,r_default_label_agreement=default_agreement)
    (tmp_path/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics))
    assert jaccard == 1
    assert score_error < 1e-12
    assert agreement == 1
    assert max_error < 2e-10
    assert default_agreement >= .95
