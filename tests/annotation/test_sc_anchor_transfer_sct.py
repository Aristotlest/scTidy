"""SCT pcaproject anchor transfer (the Azimuth 0.5.1 mapping path), Seurat 6.0.1 oracle.

RunAzimuth calls FindTransferAnchors(normalization.method = "SCT", k.filter = NA) and
TransferData(k.weight = 50); the R side runs exactly those, in the declared exact mode
(approx.pca = FALSE, nn.method = 'rann', eps = 0; FindWeights traced to 'rann').
Two levels: with R's own SCT model injected (transfer step only) and end to end with
scTidy's run_sctransform. Synthetic counts only.
"""
from tests import _paths
import math
import os
import subprocess

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import io, sparse

from sctidy.annotation.anchor_transfer import (
    _sct_query_residuals,
    find_transfer_anchors,
    run_seurat_label_transfer,
    transfer_anchor_labels,
)
from sctidy.pp.sctransform import run_sctransform

R = _paths.RSCRIPT
R_ENV = _paths.r_env()
NPCS, VF = 12, 120
TYPES = np.array(['A', 'B', 'C'])


def counts_fixture(seed=2026, nr=360, nq=180, g=240):
    rng = np.random.default_rng(seed)
    base = rng.gamma(0.6, 3.0, g)
    effect = rng.gamma(2.0, 0.5, (3, g))

    def make(n, prefix):
        group = rng.integers(0, 3, n)
        library = rng.lognormal(np.log(1500), 0.35, n)
        x = rng.poisson(base[None, :] * effect[group] * (library / base.sum())[:, None]).astype(np.int64)
        return x, group, [f'{prefix}{i:03d}' for i in range(n)]

    x, gx, rn = make(nr, 'r')
    y, gy, qn = make(nq, 'q')
    genes = [f'G{i:03d}' for i in range(g)]
    a = ad.AnnData(sparse.csr_matrix(x), obs=pd.DataFrame(index=rn), var=pd.DataFrame(index=genes))
    b = ad.AnnData(sparse.csr_matrix(y), obs=pd.DataFrame(index=qn), var=pd.DataFrame(index=genes))
    a.obs['type'] = TYPES[gx]
    b.obs['truth'] = TYPES[gy]
    return a, b


@pytest.fixture(scope='module')
def sct_reference():
    a, b = counts_fixture()
    return run_sctransform(a, source='X', variable_features_n=VF), b


R_SCRIPT = r'''
suppressPackageStartupMessages({library(Seurat); library(Matrix)})
stopifnot(as.character(packageVersion('Seurat')) == '6.0.1')
stopifnot(as.character(packageVersion('sctransform')) == '0.4.3')
stopifnot(as.character(packageVersion('RANN')) == '2.6.3')
read <- function(f, cells) { m <- as(readMM(f), 'CsparseMatrix'); dimnames(m) <- list(readLines('genes.txt'), readLines(cells)); m }
x <- read('ref.mtx', 'rcells.txt'); y <- read('query.mtx', 'qcells.txt')
labels <- readLines('labels.txt')
r <- CreateSeuratObject(counts = x); q <- CreateSeuratObject(counts = y)
r <- suppressWarnings(SCTransform(r, vst.flavor = 'v2', variable.features.n = VF, verbose = FALSE))
m <- r[['SCT']]@SCTModel.list[[1]]
write.csv(m@feature.attributes, 'model.csv')
writeLines(format(m@arguments$sct.clip.range, digits = 17), 'clip.txt')
writeLines(VariableFeatures(r), 'variable.txt')
write.csv(t(GetAssayData(r, assay = 'SCT', layer = 'scale.data')), 'scale.csv')
s <- FindTransferAnchors(reference = r, query = q, normalization.method = 'SCT', reference.assay = 'SCT',
                         query.assay = 'RNA', npcs = NPCS, dims = 1:NPCS, approx.pca = FALSE,
                         nn.method = 'rann', eps = 0, k.filter = NA, verbose = FALSE)
write.csv(s@anchors, 'anchors.csv', row.names = FALSE)
writeLines(s@anchor.features, 'features.txt')
write.csv(Embeddings(s@object.list[[1]][['pcaproject']]), 'pcaproject.csv')
res <- Seurat:::FetchResiduals_reference(object = y, reference.SCT.model = m,
                                         features = s@anchor.features, nCount_UMI = q$nCount_RNA)
write.csv(t(as.matrix(res)), 'query_residuals.csv')
trace('FindWeights', where = asNamespace('Seurat'), tracer = quote(nn.method <- 'rann'), print = FALSE)
pred <- TransferData(s, refdata = labels, k.weight = 50, dims = 1:NPCS, verbose = FALSE)
write.csv(pred, 'predictions.csv')
'''


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    if not os.path.exists(R):
        pytest.skip('reference Rscript not configured')
    d = tmp_path_factory.mktemp('sct_transfer')
    a, b = counts_fixture()
    io.mmwrite(d/'ref.mtx', sparse.csr_matrix(a.X.T))
    io.mmwrite(d/'query.mtx', sparse.csr_matrix(b.X.T))
    (d/'genes.txt').write_text('\n'.join(a.var_names) + '\n')
    (d/'rcells.txt').write_text('\n'.join(a.obs_names) + '\n')
    (d/'qcells.txt').write_text('\n'.join(b.obs_names) + '\n')
    (d/'labels.txt').write_text('\n'.join(a.obs['type']) + '\n')
    script = R_SCRIPT.replace('NPCS', str(NPCS)).replace('= VF', f'= {VF}')
    env = dict(R_ENV, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    run = subprocess.run([R, '--vanilla', '-e', script], cwd=d, env=env, capture_output=True,
                         text=True, timeout=300)
    assert run.returncode == 0, run.stderr
    return d


def injected_reference(d):
    """Reference AnnData carrying R's own SCT model in the run_sctransform record layout."""
    a, _ = counts_fixture()
    model = pd.read_csv(d/'model.csv', index_col=0)
    scale = pd.read_csv(d/'scale.csv', index_col=0)
    for name, column in (('theta', 'theta'), ('intercept', '(Intercept)'), ('log_umi', 'log_umi'),
                         ('residual_mean', 'residual_mean')):
        a.var[f'sct_{name}'] = model[column].reindex(a.var_names).to_numpy()
    a.obsm['sct_scale_data'] = scale.loc[a.obs_names].to_numpy()
    clip = [float(v) for v in (d/'clip.txt').read_text().split()]
    a.uns['sctidy'] = {'sctransform': {'sct': dict(
        function='run_sctransform', variable_features=(d/'variable.txt').read_text().split(),
        scale_data_features=list(scale.columns),
        parameters=dict(vst_flavor='v2', do_center=True, do_scale=False,
                        min_variance='umi_median', clip_range=clip))}}
    return a


def sct_anchors(a, b, **kw):
    args = dict(normalization_method='SCT', query_source='X', expression_scale='counts', n_pcs=NPCS)
    args.update(kw)
    return find_transfer_anchors(a, b, **args)


def test_transfer_step_matches_seurat_with_r_sct_model(oracle):
    a, b = injected_reference(oracle), counts_fixture()[1]
    s = sct_anchors(a, b)
    assert s['provenance']['features'] == (oracle/'features.txt').read_text().split()
    emb = pd.read_csv(oracle/'pcaproject.csv', index_col=0)
    ref = emb.loc[[c + '_reference' for c in s['reference_embedding'].index]].to_numpy()
    qry = emb.loc[[c + '_query' for c in s['query_embedding'].index]].to_numpy()
    sign = np.sign((s['reference_embedding'].to_numpy() * ref).sum(0))
    np.testing.assert_allclose(s['reference_embedding'].to_numpy() * sign, ref, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(s['query_embedding'].to_numpy() * sign, qry, atol=1e-10, rtol=1e-10)
    anchors, ranchors = s['anchors'], pd.read_csv(oracle/'anchors.csv')
    np.testing.assert_array_equal(a.obs_names.get_indexer(anchors.reference_cell) + 1, ranchors.cell1)
    np.testing.assert_array_equal(b.obs_names.get_indexer(anchors.query_cell) + 1, ranchors.cell2)
    np.testing.assert_allclose(anchors.score, ranchors.score, atol=1e-12, rtol=1e-12)
    result = transfer_anchor_labels(s, a.obs['type'], k_weight=50)
    pred = pd.read_csv(oracle/'predictions.csv', index_col=0).loc[result['class_scores'].index]
    for c in result['class_scores']:
        np.testing.assert_allclose(result['class_scores'][c], pred[f'prediction.score.{c}'], atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(result['predictions'].predicted_label, pred['predicted.id'])


def test_query_residuals_match_fetch_residuals_reference(oracle):
    a, b = injected_reference(oracle), counts_fixture()[1]
    features = (oracle/'features.txt').read_text().split()
    expected = pd.read_csv(oracle/'query_residuals.csv', index_col=0).loc[b.obs_names, features]
    params = a.var.loc[features, ['sct_theta', 'sct_intercept', 'sct_log_umi', 'sct_residual_mean']].to_numpy().T
    depth = np.asarray(b.X.sum(axis=1), dtype=float).ravel()
    clip = a.uns['sctidy']['sctransform']['sct']['parameters']['clip_range']
    actual = _sct_query_residuals(b[:, features].X.toarray().astype(float), np.log10(depth), *params, clip)
    np.testing.assert_allclose(actual, expected.to_numpy(), atol=1e-12, rtol=1e-12)


def test_end_to_end_with_native_sctransform(oracle, sct_reference):
    a, b = sct_reference
    assert a.uns['sctidy']['sctransform']['sct']['variable_features'] == (oracle/'variable.txt').read_text().split()
    table = run_seurat_label_transfer(a, 'type', b, normalization_method='SCT', query_source='X',
                                      expression_scale='counts', n_pcs=NPCS, return_type='predictions')
    pred = pd.read_csv(oracle/'predictions.csv', index_col=0).loc[table.index]
    np.testing.assert_array_equal(table['Transfer_predicted_id'], pred['predicted.id'])
    # The native SCT fit agrees with R within its documented tolerance; here far tighter.
    np.testing.assert_allclose(table['Transfer_prediction_score_max'], pred['prediction.score.max'], atol=1e-8)
    assert (table['Transfer_predicted_id'] == b.obs.loc[table.index, 'truth']).mean() > 0.95


def test_residual_formula_by_hand():
    counts = np.array([[0., 3.], [5., 0.], [1., 1.], [40., 2.]])
    log_umi = np.log10([100., 200., 50., 400.])
    theta, intercept = np.array([2., np.inf]), np.array([-4., -5.])
    slope, rmean = np.array([1., 1.2]), np.array([.1, -.2])
    out = _sct_query_residuals(counts, log_umi, theta, intercept, slope, rmean, (-1.5, 1.5))
    mu = np.exp(intercept + slope * log_umi[:, None])
    var = np.maximum(mu + mu**2 / theta, 0.04)              # theta = Inf -> Poisson variance
    expected = np.clip(np.clip((counts - mu) / np.sqrt(var), -2, 2) - rmean, -1.5, 1.5)
    np.testing.assert_allclose(out, expected, rtol=1e-15)
    assert out[3, 0] == 1.5                                 # clipped at sqrt(4 cells) first, then the reference range


def test_provenance_order_invariance_and_nonmutation(sct_reference):
    a, b = sct_reference
    before = a.copy(), b.copy()
    s = sct_anchors(a, b)
    p = s['provenance']
    assert p['method'] == 'seurat_6.0.1_sct_pcaproject_exact_v1'
    assert p['normalization_method'] == 'SCT' and p['reference_source'] is None and p['k_filter'] is None
    assert p['query_min_variance'] == pytest.approx(0.04)
    assert p['query_residual_clip'] == [-math.sqrt(b.n_obs), math.sqrt(b.n_obs)]
    assert p['sct_clip_range'] == list(a.uns['sctidy']['sctransform']['sct']['parameters']['clip_range'])
    assert list(s['feature_statistics'].columns) == ['theta', 'intercept', 'log_umi', 'residual_mean', 'pca_center']
    shuffled = b[np.random.default_rng(3).permutation(b.n_obs)].copy()
    pd.testing.assert_frame_equal(sct_anchors(a, shuffled)['anchors'], s['anchors'])
    for x, y in zip((a, b), before):
        np.testing.assert_array_equal(x.X.toarray(), y.X.toarray())
        assert x.obs.equals(y.obs) and x.var.equals(y.var)


def test_sct_ignores_k_filter_in_label_transfer_and_object_method(sct_reference):
    from sctidy.core.tidy_object import sctidy_object
    a, b = sct_reference
    common = dict(normalization_method='SCT', query_source='X', expression_scale='counts', n_pcs=NPCS,
                  return_type='predictions')
    default = run_seurat_label_transfer(a, 'type', b, **common)
    pd.testing.assert_frame_equal(run_seurat_label_transfer(a, 'type', b, k_filter=7, **common), default)
    s = sctidy_object(b).find_transfer_anchors(a, normalization_method='SCT', query_source='X',
                                               expression_scale='counts', n_pcs=NPCS)
    pd.testing.assert_frame_equal(s['anchors'], sct_anchors(a, b)['anchors'])


def test_sct_validation(sct_reference):
    a, b = sct_reference
    with pytest.raises(NotImplementedError, match='pcaproject only'):
        sct_anchors(a, b, reduction='rpca')
    with pytest.raises(ValueError, match='k.filter=NA'):
        sct_anchors(a, b, k_filter=20)
    with pytest.raises(ValueError, match='reference_source must be None'):
        sct_anchors(a, b, reference_source='X')
    with pytest.raises(ValueError, match="'counts'"):
        sct_anchors(a, b, expression_scale='LogNormalize')
    with pytest.raises(ValueError, match='no run_sctransform record'):
        sct_anchors(a, b, sct_key='other')
    with pytest.raises(ValueError, match='reference_source is required'):
        find_transfer_anchors(a, b, query_source='X', expression_scale='LogNormalize')
    outside = [g for g in a.var_names if g not in a.uns['sctidy']['sctransform']['sct']['scale_data_features']]
    with pytest.raises(ValueError, match='scale.data'):
        sct_anchors(a, b, features=outside[:20])
    empty = b.copy()
    dense = empty.X.toarray()
    dense[0] = 0
    empty.X = sparse.csr_matrix(dense)
    with pytest.raises(ValueError, match='zero-total query cells'):
        sct_anchors(a, empty)
    fractional = b.copy()
    fractional.X = fractional.X.astype(float) * 0.5
    with pytest.raises(ValueError, match='integers'):
        sct_anchors(a, fractional)
    broken = a.copy()
    del broken.obsm['sct_scale_data']
    with pytest.raises(ValueError, match='scale.data'):
        sct_anchors(broken, b)
