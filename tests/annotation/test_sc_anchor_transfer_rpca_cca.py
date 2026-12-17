"""Exact-mode Seurat 6.0.1 oracle for reduction='rpca'/'cca' label transfer.

R side sources r_scripts/run_seurat_label_transfer.R and forces the declared
exact mode: FindTransferAnchors nn.method='rann', approx.pca=FALSE; FindWeights
nn.method='rann'; RunCCA's irlba replaced by base svd. The unmodified irlba CCA
path is recorded as a diagnostic. Synthetic data only.
"""
from tests import _paths
import json
import os
import subprocess
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.annotation.anchor_transfer import (
    find_transfer_anchors,
    run_seurat_label_transfer,
    transfer_anchor_labels,
)

R = _paths.RSCRIPT
WRAPPER = _paths.r_script('run_seurat_label_transfer.R')
R_ENV = _paths.r_env()
pytestmark = pytest.mark.skipif(not (os.path.exists(R) and WRAPPER.exists()), reason='reference R or r_scripts missing')
D, KA, KS = 8, 5, 12
CASES = [('rpca', 'NULL', None), ('rpca', 'rpca.ref', 20), ('cca', 'cca', None), ('cca', 'cca', 20)]


def fixture(seed=2026, nr=100, nq=120, p=60):
    rng = np.random.default_rng(seed)
    programs = rng.uniform(1, 10, (3, p))

    def make(n, prefix, shift):
        types = rng.integers(0, 3, n)
        x = np.log1p(rng.poisson(programs[types] * rng.uniform(.7, 1.3, (n, 1)) * shift))
        names = [f'{prefix}{i:03}' for i in rng.permutation(n)]        # unsorted input order
        return ad.AnnData(x, obs=pd.DataFrame({'type': np.array(list('ABC'))[types]}, index=names),
                          var=pd.DataFrame(index=[f'g{i:02}' for i in range(p)]))
    return make(nr, 'r', 1.), make(nq, 'q', rng.uniform(.8, 1.2, p))


def _r_script():
    cases = ',\n'.join(f'list(red="{r}", w={w if w == "NULL" else repr(w)}, kf={"NULL" if k is None else k})'
                       for r, w, k in CASES)
    return f'''
suppressPackageStartupMessages(library(Seurat))
stopifnot(as.character(packageVersion("Seurat")) == "6.0.1")
options(Seurat.object.assay.version = "v3")
source("{WRAPPER}")
x <- as.matrix(read.csv("r.csv", row.names = 1, check.names = FALSE))
y <- as.matrix(read.csv("q.csv", row.names = 1, check.names = FALSE))
meta <- read.csv("labels.csv", row.names = 1)
r <- CreateSeuratObject(counts = x, meta.data = meta); q <- CreateSeuratObject(counts = y)
r <- SetAssayData(r, layer = "data", new.data = as(x, "dgCMatrix"))
q <- SetAssayData(q, layer = "data", new.data = as(y, "dgCMatrix"))
features <- rownames(x)
fta <- function(red, kf, l2 = TRUE) FindTransferAnchors(r, q, features = features, reduction = red,
  dims = 1:{D}, k.anchor = {KA}, k.score = {KS}, k.filter = if (is.null(kf)) NA else kf, l2.norm = l2,
  approx.pca = FALSE, nn.method = "rann", eps = 0, verbose = FALSE)
# Diagnostic: unmodified irlba CCA (R default) before forcing the exact SVD.
irlba_cca <- suppressWarnings(fta("cca", NULL))
# UseMethod finds the namespace binding first, so trace it: the tracer defines a
# frame-local irlba (exact base svd) that shadows Seurat's imported irlba.
exact_calls <- 0L
trace("RunCCA.default", where = asNamespace("Seurat"), print = FALSE, tracer = quote({{
  exact_calls <<- exact_calls + 1L
  irlba <- function(A, nv, ...) {{ s <- svd(A, nu = nv, nv = nv); list(d = s$d[seq_len(nv)], u = s$u, v = s$v) }}
}}))
trace("FindTransferAnchors", where = asNamespace("Seurat"),
      tracer = quote({{nn.method <- "rann"; approx.pca <- FALSE}}), print = FALSE)
trace("FindWeights", where = asNamespace("Seurat"), tracer = quote(nn.method <- "rann"), print = FALSE)
out <- list()
exact_cca <- suppressWarnings(fta("cca", NULL))
stopifnot(exact_calls == 1L)
out$irlba_cca_same_anchors <- identical(dim(irlba_cca@anchors), dim(exact_cca@anchors)) &&
  all(irlba_cca@anchors[, 1:2] == exact_cca@anchors[, 1:2])
out$irlba_cca_max_embedding_diff <- max(abs(Embeddings(irlba_cca@object.list[[1]][["cca"]]) -
  Embeddings(exact_cca@object.list[[1]][["cca"]])))
cases <- list({cases})
for (i in seq_along(cases)) {{
  cs <- cases[[i]]
  for (l2 in c(TRUE, FALSE)) {{
    s <- suppressWarnings(fta(cs$red, cs$kf, l2))
    write.csv(s@anchors, sprintf("anchors_%d_%s.csv", i, l2), row.names = FALSE)
  }}
  s <- suppressWarnings(fta(cs$red, cs$kf, FALSE))
  ob <- s@object.list[[1]]
  for (nm in intersect(c("cca", "rpca.ref", "rpca.query", "pcaproject"), Reductions(ob))) {{
    write.csv(Embeddings(ob[[nm]]), sprintf("emb_%d_%s.csv", i, nm))
    write.csv(Loadings(ob[[nm]]), sprintf("load_%d_%s.csv", i, nm))
  }}
  p <- suppressWarnings(run_seurat_label_transfer(r, "type", q, reduction = cs$red, dims = 1:{D},
    k.anchor = {KA}, k.filter = cs$kf, k.score = {KS}, features = features, weight.reduction = cs$w,
    return_type = "predictions_df"))
  write.csv(p, sprintf("pred_%d.csv", i))
}}
msg <- function(expr) tryCatch({{ expr; "no error" }}, error = function(e) conditionMessage(e))
out$cca_default_weight <- msg(run_seurat_label_transfer(r, "type", q, reduction = "cca", dims = 1:{D},
  k.anchor = {KA}, k.filter = NULL, k.score = {KS}, features = features, return_type = "predictions_df"))
out$jpca <- msg(run_seurat_label_transfer(r, "type", q, reduction = "jpca", dims = 1:{D},
  k.anchor = {KA}, k.filter = NULL, k.score = {KS}, features = features, return_type = "predictions_df"))
out$exact_svd_calls <- exact_calls
writeLines(jsonlite::toJSON(out, auto_unbox = TRUE, digits = NA), "out.json")
'''


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('rpca_cca')
    a, b = fixture()
    pd.DataFrame(a.X.T, index=a.var_names, columns=a.obs_names).to_csv(tmp / 'r.csv', float_format='%.17g')
    pd.DataFrame(b.X.T, index=b.var_names, columns=b.obs_names).to_csv(tmp / 'q.csv', float_format='%.17g')
    a.obs[['type']].to_csv(tmp / 'labels.csv')
    (tmp / 'oracle.R').write_text(_r_script())
    run = subprocess.run([R, '--vanilla', 'oracle.R'], cwd=tmp, env=R_ENV, capture_output=True, text=True,
                         timeout=500)
    assert run.returncode == 0, run.stderr[-3000:]
    return a, b, tmp, json.loads((tmp / 'out.json').read_text())


def _find(a, b, reduction, k_filter, l2_norm=True):
    return find_transfer_anchors(a, b, features=list(a.var_names), reference_source='X', query_source='X', n_pcs=D, k_anchor=KA, k_score=KS,
                                 k_filter=k_filter, l2_norm=l2_norm, reduction=reduction)


def _read(tmp, name):
    return pd.read_csv(tmp / name, index_col=0)


def _strip(frame, suffix):
    return frame.rename(index=lambda s: s[:-len(suffix)] if s.endswith(suffix) else s)


@pytest.mark.parametrize('case', range(len(CASES)))
@pytest.mark.parametrize('l2_norm', [True, False])
def test_anchors_match_r(oracle, case, l2_norm):
    a, b, tmp, _ = oracle
    reduction, _, k_filter = CASES[case]
    s = _find(a, b, reduction, k_filter, l2_norm)
    want = pd.read_csv(tmp / f'anchors_{case+1}_{str(l2_norm).upper()}.csv')
    got = s['anchors']
    # TransferAnchorSet uses positions in the INPUT cell order (local query index).
    got_pairs = np.c_[a.obs_names.get_indexer(got.reference_cell) + 1, b.obs_names.get_indexer(got.query_cell) + 1]
    # Row order too: FindWeights' k_weight truncation depends on it.
    np.testing.assert_array_equal(got_pairs, want[['cell1', 'cell2']].to_numpy())
    np.testing.assert_allclose(got.score.to_numpy(), want.score.to_numpy(), atol=1e-12)
    assert len(got) > 50


@pytest.mark.parametrize('case', [0, 2])
def test_embeddings_match_r(oracle, case):
    a, b, tmp, _ = oracle
    reduction = CASES[case][0]
    s = _find(a, b, reduction, None, False)
    if reduction == 'cca':
        emb = _read(tmp, f'emb_{case+1}_cca.csv')
        ref = _strip(emb.iloc[:a.n_obs], '_reference').loc[s['reference_embedding'].index]
        qry = _strip(emb.iloc[a.n_obs:], '_query').loc[s['query_embedding'].index]
        # Same sign rule as RunCCA (first input reference cell >= 0): no alignment.
        np.testing.assert_allclose(s['reference_embedding'], ref, atol=1e-10)
        np.testing.assert_allclose(s['query_embedding'], qry, atol=1e-10)
        np.testing.assert_allclose(s['loadings'], _read(tmp, f'load_{case+1}_cca.csv').loc[s['loadings'].index],
                                   atol=1e-9, rtol=1e-10)
        return
    rec = s['reciprocal']
    ref_load = _read(tmp, f'load_{case+1}_rpca.ref.csv').loc[s['loadings'].index].to_numpy()
    q_load = _read(tmp, f'load_{case+1}_rpca.query.csv').loc[rec['query_loadings'].index].to_numpy()
    s1 = np.sign((s['loadings'].to_numpy() * ref_load).sum(0))
    s2 = np.sign((rec['query_loadings'].to_numpy() * q_load).sum(0))
    np.testing.assert_allclose(s['loadings'] * s1, ref_load, atol=1e-10)
    np.testing.assert_allclose(rec['query_loadings'] * s2, q_load, atol=1e-10)
    rref = _read(tmp, f'emb_{case+1}_rpca.ref.csv')
    rqry = _read(tmp, f'emb_{case+1}_rpca.query.csv')
    pairs = [(s['reference_embedding'], rref.iloc[:a.n_obs], '_reference', s1),
             (rec['query_in_reference_pca'], rref.iloc[a.n_obs:], '_query', s1),
             (rec['reference_in_query_pca'], rqry.iloc[:a.n_obs], '_reference', s2),
             (rec['query_pca'], rqry.iloc[a.n_obs:], '_query', s2)]
    for got, want, suffix, sign in pairs:
        np.testing.assert_allclose(got * sign, _strip(want, suffix).loc[got.index], atol=1e-10)
    proj = _strip(_read(tmp, f'emb_{case+1}_pcaproject.csv').iloc[a.n_obs:], '_query')
    np.testing.assert_allclose(s['weight_embeddings']['pcaproject'] * s1, proj.loc[s['query_embedding'].index],
                               atol=1e-10)


@pytest.mark.parametrize('case', range(len(CASES)))
def test_wrapper_predictions_match_r(oracle, case):
    a, b, tmp, _ = oracle
    reduction, weight, k_filter = CASES[case]
    got = run_seurat_label_transfer(a, 'type', b, features=list(a.var_names), reference_source='X',
                                    query_source='X', n_pcs=D, k_anchor=KA,
                                    k_score=KS, k_filter=k_filter, k_weight=50, reduction=reduction,
                                    weight_reduction=None if weight == 'NULL' else weight.replace('rpca.ref', 'rpca_ref'),
                                    return_type='predictions')
    # Seurat metadata names use '.'; scTidy output names use '_'.
    want = _read(tmp, f'pred_{case+1}.csv').loc[got.index].rename(columns=lambda c: c.replace('.', '_'))
    assert got['Transfer_predicted_id'].tolist() == want['Transfer_predicted_id'].tolist()
    for c in ['A', 'B', 'C', 'max']:
        np.testing.assert_allclose(got[f'Transfer_prediction_score_{c}'], want[f'Transfer_prediction_score_{c}'],
                                   atol=1e-10, err_msg=c)


def test_r_errors_and_irlba_diagnostic(oracle):
    a, b, _, out = oracle
    assert 'pcaproject) is not present' in out['cca_default_weight']
    with pytest.raises(ValueError, match=r'weight_reduction \(pcaproject\) is not present'):
        run_seurat_label_transfer(a, 'type', b, features=list(a.var_names), reference_source='X',
                                  query_source='X', n_pcs=D, k_anchor=KA,
                                  k_score=KS, k_filter=None, reduction='cca', return_type='predictions')
    assert 'Please select either pcaproject, rpca, cca, or lsiproject' in out['jpca']
    with pytest.raises(ValueError, match='Please select either pcaproject, rpca, cca, or lsiproject'):
        _find(a, b, 'jpca', None)
    # R default irlba CCA vs the exact SVD on this fixture: same anchors, tiny embedding drift.
    assert out['exact_svd_calls'] > 1
    assert out['irlba_cca_same_anchors'] is True
    assert 0 < out['irlba_cca_max_embedding_diff'] < 1e-5   # observed 1.5e-6 (irlba tolerance)


def test_weight_reduction_availability():
    a, b = fixture()
    pca = _find(a, b, 'pcaproject', None)
    rpca = _find(a, b, 'rpca', None)
    labels = a.obs['type']
    assert set(rpca['weight_embeddings']) == {'pcaproject', 'rpca_ref'}
    with pytest.raises(ValueError, match=r'\(cca\) is not present'):
        transfer_anchor_labels(pca, labels, weight_reduction='cca')
    with pytest.raises(ValueError, match=r'\(rpca_ref\) is not present'):
        transfer_anchor_labels(pca, labels, weight_reduction='rpca_ref')
    with pytest.raises(NotImplementedError):
        transfer_anchor_labels(rpca, labels, weight_reduction='rpca_ref', l2_norm=True)
    with pytest.raises(NotImplementedError):
        transfer_anchor_labels(rpca, labels, weight_reduction='pca')
    # rpca default weighting space is the same reference-statistics projection as pcaproject.
    pd.testing.assert_frame_equal(rpca['weight_embeddings']['pcaproject'], pca['query_embedding'])
    with pytest.warns(UserWarning, match='Fewer than 50 features'):
        find_transfer_anchors(a[:, :40].copy(), b[:, :40].copy(), features=list(a.var_names[:40]),
                              reference_source='X', query_source='X',
                              n_pcs=D, k_anchor=KA, k_score=KS, reduction='cca')
