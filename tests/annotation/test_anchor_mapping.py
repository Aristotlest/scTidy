"""Seurat 6.0.1 MappingScore / MapQuery (IntegrateEmbeddings) oracle and the UMAP projection
contract; synthetic data only."""
from tests import _paths
import subprocess

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.annotation.anchor_transfer import (find_transfer_anchors, map_query, mapping_score,
                                               run_seurat_label_transfer)

R = _paths.RSCRIPT
R_ENV = _paths.r_env()
CONFIGS = [(20, 10, 40, 15, True), (20, 6, 40, 15, True), (15, 10, 30, 30, False)]


def fixture(seed=5):
    rng = np.random.default_rng(seed)
    g = 40
    prof = rng.uniform(0.5, 6, (4, g))
    prof[np.arange(4)[:, None], rng.choice(g, (4, 6))] *= 5
    rc = np.repeat([0, 1, 2], [60, 50, 40])
    qc = np.repeat([0, 1, 3], [50, 40, 30])          # cluster 3 is absent from the reference
    x = np.log1p(rng.poisson(prof[rc] * rng.uniform(.7, 1.3, (len(rc), 1))))
    y = np.log1p(rng.poisson(prof[qc] * rng.uniform(.7, 1.3, (len(qc), 1))))
    var = pd.DataFrame(index=[f'g{i:02}' for i in range(g)])
    a = ad.AnnData(x, obs=pd.DataFrame(index=[f'r{i:03}' for i in range(len(rc))]), var=var)
    b = ad.AnnData(y, obs=pd.DataFrame(index=[f'q{i:03}' for i in range(len(qc))]), var=var.copy())
    a.obs['label'] = np.array(['A', 'B', 'C'])[rc]
    return a, b, qc


def anchors(a, b, **kw):
    args = dict(features=list(a.var_names), reference_source='X', query_source='X',
                expression_scale='LogNormalize', n_pcs=10, k_anchor=5, k_score=30)
    args.update(kw)
    return find_transfer_anchors(a, b, **args)


def with_umap(a, s):
    from sctidy.pp.snn_graph import run_seurat_umap
    a = a.copy()
    a.obsm['X_pca'] = s['reference_embedding'].loc[a.obs_names].to_numpy()
    return run_seurat_umap(a, reduction='pca')


def test_r_oracle_mapping_score_and_integrated_embedding(tmp_path):
    a, b, _ = fixture()
    pd.DataFrame(a.X.T, index=a.var_names, columns=a.obs_names).to_csv(tmp_path / 'r.csv')
    pd.DataFrame(b.X.T, index=b.var_names, columns=b.obs_names).to_csv(tmp_path / 'q.csv')
    configs = ', '.join(f'c({k},{n},{s},{m},{int(f)})' for k, n, s, m, f in CONFIGS)
    script = r'''
    suppressPackageStartupMessages(library(Seurat))
    stopifnot(as.character(packageVersion('Seurat')) == '6.0.1')
    stopifnot(as.character(packageVersion('RANN')) == '2.6.3')
    options(Seurat.object.assay.version='v3')
    x <- as.matrix(read.csv('r.csv',row.names=1,check.names=FALSE))
    y <- as.matrix(read.csv('q.csv',row.names=1,check.names=FALSE))
    r <- CreateSeuratObject(counts=x); q <- CreateSeuratObject(counts=y)
    r <- SetAssayData(r,layer='data',new.data=as(x,'dgCMatrix'))
    q <- SetAssayData(q,layer='data',new.data=as(y,'dgCMatrix'))
    features <- rownames(x)
    r <- ScaleData(r,features=features,verbose=FALSE)
    r <- RunPCA(r,features=features,npcs=10,approx=FALSE,verbose=FALSE)
    write.csv(Embeddings(r[['pca']]),'refpca_orig.csv')
    s <- FindTransferAnchors(reference=r,query=q,features=features,reference.reduction='pca',dims=1:10,
         approx.pca=FALSE,nn.method='rann',eps=0,k.anchor=5,k.score=30,verbose=FALSE)
    write.csv(s@anchors,'anchors.csv',row.names=FALSE)
    for (cfg in list(CONFIGS)) {
      ms <- suppressMessages(MappingScore(s,kanchors=cfg[1],ndim=cfg[2],ksmooth=cfg[3],ksnn=cfg[4],
            subtract.first.nn=as.logical(cfg[5]),nn.method='rann',verbose=FALSE))
      write.csv(data.frame(score=ms),sprintf('ms_%d_%d_%d_%d_%d.csv',cfg[1],cfg[2],cfg[3],cfg[4],cfg[5]))
    }
    # TransferData / IntegrateEmbeddings weights with exact neighbours.
    trace('FindWeights',where=asNamespace('Seurat'),tracer=quote(nn.method <- 'rann'),print=FALSE)
    labels <- rep(c('A','B','C'),c(60,50,40))
    mq <- suppressWarnings(MapQuery(s,query=q,reference=r,refdata=list(id=labels),
          reference.reduction='pca',transferdata.args=list(k.weight=30),verbose=FALSE))
    write.csv(Embeddings(mq[['ref.pca']]),'refpca.csv')
    '''.replace('CONFIGS', configs)
    run = subprocess.run([R, '--vanilla', '-e', script], cwd=tmp_path, env=R_ENV,
                         capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr
    s = anchors(a, b)
    ranchors = pd.read_csv(tmp_path / 'anchors.csv')
    np.testing.assert_array_equal(a.obs_names.get_indexer(s['anchors'].reference_cell) + 1, ranchors.cell1)
    np.testing.assert_array_equal(b.obs_names.get_indexer(s['anchors'].query_cell) + 1, ranchors.cell2)
    # The reverse weighting reaches anchors whose query cell repeats (dup = last).
    keep = ~s['anchors'].reference_cell.duplicated()
    assert s['anchors'].query_cell[keep].duplicated().any()
    for k, n, ks, kn, first in CONFIGS:
        ours = mapping_score(s, k_weight=k, n_dims=n, k_smooth=ks, k_snn=kn, subtract_first_nn=first)
        ref = pd.read_csv(tmp_path / f'ms_{k}_{n}_{ks}_{kn}_{int(first)}.csv', index_col=0).score
        assert list(ours.index) == list(ref.index)
        np.testing.assert_allclose(ours.to_numpy(), ref.to_numpy(), rtol=0, atol=1e-12)
    assert (ours < 1).sum() > 50                      # not a clipped-to-1 comparison
    mapped = map_query(s, k_weight=30)
    sign = np.sign((s['reference_embedding'].to_numpy() *
                    pd.read_csv(tmp_path / 'refpca_orig.csv', index_col=0).to_numpy()).sum(0))
    ref = pd.read_csv(tmp_path / 'refpca.csv', index_col=0)
    np.testing.assert_allclose(mapped['embedding'].to_numpy() * sign,
                               ref.loc[mapped['embedding'].index].to_numpy(), rtol=0, atol=1e-10)


def test_mapping_score_contract():
    a, b, _ = fixture()
    s = anchors(a, b)
    score = mapping_score(s, k_weight=20, k_smooth=40, k_snn=15)
    assert score.name == 'mapping_score' and list(score.index) == list(b.obs_names)
    assert ((score > 0) & (score <= 1)).all()
    # Query order follows the input; values follow cell IDs.
    order = b.obs_names[::-1]
    permuted = mapping_score(anchors(a, b[order].copy()), k_weight=20, k_smooth=40, k_snn=15)
    assert list(permuted.index) == list(order)
    np.testing.assert_allclose(permuted.loc[b.obs_names], score, rtol=0, atol=1e-12)
    with pytest.raises(NotImplementedError, match='pcaproject'):
        mapping_score(anchors(a, b, reduction='rpca'))
    with pytest.raises(NotImplementedError, match='l2_norm'):
        mapping_score(anchors(a, b, l2_norm=False), k_weight=20, k_smooth=40)
    for kw in (dict(k_snn=50, k_smooth=40), dict(k_smooth=500), dict(k_weight=10 ** 4),
               dict(n_dims=11), dict(snn_prune=2), dict(subtract_first_nn=1)):
        with pytest.raises((ValueError, TypeError)):
            mapping_score(s, **{'k_weight': 20, 'k_smooth': 40, 'k_snn': 15, **kw})
    with pytest.raises(ValueError, match='max_dense_bytes'):
        mapping_score(s, k_weight=20, k_smooth=40, k_snn=15, max_dense_bytes=1000)


def test_map_query_umap_projection():
    a, b, qc = fixture()
    s = anchors(a, b)
    ref = with_umap(a, s)
    first, second = map_query(s, ref, k_weight=30), map_query(s, ref, k_weight=30)
    assert set(first) == {'embedding', 'umap', 'provenance'}
    pd.testing.assert_frame_equal(first['umap'], second['umap'])          # seeded, single thread
    umap = first['umap']
    assert umap.shape == (b.n_obs, 2) and list(umap.index) == list(b.obs_names)
    assert np.isfinite(umap.to_numpy()).all()
    assert first['provenance']['umap']['a'] == ref.uns['umap']['params']['a']
    # Query cells of reference clusters land next to their reference cluster.
    centroid = pd.DataFrame(ref.obsm['X_umap'], index=ref.obs_names).groupby(ref.obs['label'].values).mean()
    nearest = centroid.index[np.linalg.norm(umap.to_numpy()[:, None] - centroid.to_numpy()[None],
                                            axis=2).argmin(1)]
    assert (nearest[qc == 0] == 'A').all() and (nearest[qc == 1] == 'B').all()
    assert set(map_query(s, k_weight=30)) == {'embedding', 'provenance'}
    pd.testing.assert_frame_equal(map_query(s, k_weight=30)['embedding'], first['embedding'])
    bare = ref.copy()
    del bare.uns['umap']
    with pytest.warns(UserWarning, match='a/b'):
        map_query(s, bare, k_weight=30)
    with pytest.raises(ValueError, match='umap_key'):
        map_query(s, ref, umap_key='X_tsne', k_weight=30)
    with pytest.raises(ValueError, match='reference cell'):
        map_query(s, ref[:100].copy(), k_weight=30)
    with pytest.raises(ValueError, match='metric'):
        map_query(s, ref, metric='manhattan', k_weight=30)
    with pytest.warns(UserWarning, match='CCA'):
        cca = anchors(a, b, reduction='cca')
    with pytest.raises(NotImplementedError, match='pcaproject'):
        map_query(cca)


def test_label_transfer_mapping_outputs():
    a, b, _ = fixture()
    s = anchors(a, b)
    ref = with_umap(a, s)
    kw = dict(features=list(a.var_names), reference_source='X', query_source='X',
              expression_scale='LogNormalize', n_pcs=10, k_filter=None, k_weight=30)
    out = run_seurat_label_transfer(ref, 'label', b, mapping_score=True, umap_key='X_umap', **kw)
    np.testing.assert_allclose(out.obs['Transfer_mapping_score'], mapping_score(s), rtol=0, atol=1e-12)
    mapped = map_query(s, ref, k_weight=30)
    np.testing.assert_allclose(out.obsm['X_ref_pca'], mapped['embedding'].to_numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(out.obsm['X_ref_umap'], mapped['umap'].to_numpy(), rtol=0, atol=1e-12)
    assert 'X_ref_umap' not in b.obsm and 'Transfer_mapping_score' not in b.obs
    table = run_seurat_label_transfer(ref, 'label', b, mapping_score=True, return_type='predictions', **kw)
    assert 'Transfer_mapping_score' in table
    with pytest.raises(ValueError, match='overwrite'):
        run_seurat_label_transfer(ref, 'label', out, umap_key='X_umap', overwrite=False, **kw)
    with pytest.raises(ValueError, match='query output'):
        run_seurat_label_transfer(ref, 'label', b, umap_key='X_umap', return_type='predictions', **kw)
    with pytest.raises(NotImplementedError, match='pcaproject'):
        run_seurat_label_transfer(ref, 'label', b, mapping_score=True, reduction='rpca', **kw)
    with pytest.raises(TypeError, match='mapping_score'):
        run_seurat_label_transfer(ref, 'label', b, mapping_score=1, **kw)
    target = b.copy()
    run_seurat_label_transfer(ref, 'label', target, umap_key='X_umap', inplace=True, **kw)
    assert {'X_ref_pca', 'X_ref_umap'} <= set(target.obsm) and 'Transfer_predicted_id' in target.obs
    # A rerun without the score drops the stale owned column.
    rerun = run_seurat_label_transfer(ref, 'label', out, **kw)
    assert 'Transfer_mapping_score' not in rerun.obs
