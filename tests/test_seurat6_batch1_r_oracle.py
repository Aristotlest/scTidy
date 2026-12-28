"""R oracles for the Seurat 6.0.1 sample-level batch 1 ports.

Each oracle runs unmodified Seurat 6 code in the sctidy conda R
(``SCTIDY_RSCRIPT``: R 4.6.2, Seurat 6.0.1, destiny 3.28.0,
glmGamPoi 1.26.0, ComplexHeatmap 2.30.0, circlize 0.4.18) on
fixed-seed synthetic data written to ``tmp_path``.  Tests skip only when that
Rscript or Seurat >= 6 is unavailable.  R is a test oracle only; production
code never calls R.
"""
from tests import _paths
import functools
import json
import os
from pathlib import Path
import subprocess
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.pp import dimensionality
from sctidy.stats import sample_density as sc_sample_density
from sctidy.trajectory import differential_expression as tde

RSCRIPT = _paths.RSCRIPT


@functools.lru_cache(maxsize=1)
def _seurat_major():
    if not os.path.exists(RSCRIPT):
        return None
    try:
        out = subprocess.run([RSCRIPT, '--vanilla', '-e',
                              'cat(as.character(packageVersion("Seurat")))'],
                             capture_output=True, text=True, timeout=300, env=_env())
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        return int(out.stdout.strip().split('.')[0])
    except ValueError:
        return None


def _env():
    env = {k: v for k, v in os.environ.items() if k in ('PATH', 'HOME', 'TMPDIR')}
    env.update(LC_ALL='C', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    return env


pytestmark = pytest.mark.skipif((_seurat_major() or 0) < 6,
                                reason='sctidy Rscript with Seurat >= 6 unavailable')


def _run_r(directory, script):
    path = Path(directory) / 'oracle.R'
    path.write_text(script)
    res = subprocess.run([RSCRIPT, '--vanilla', str(path), str(directory)],
                         capture_output=True, text=True, timeout=1800, env=_env())
    assert res.returncode == 0, res.stderr[-3000:]
    return res


def _write(frame, path):
    frame.to_csv(path, float_format='%.17g')


# ---------------------------------------------------------------------------
# NormalizeChiSquared
# ---------------------------------------------------------------------------
CHISQ_R = r'''
suppressPackageStartupMessages(library(Seurat))
d <- commandArgs(TRUE)[1]
ct <- as.matrix(read.csv(file.path(d, "counts.csv"), row.names = 1, check.names = FALSE))
res <- NormalizeChiSquared(ct, verbose = FALSE)
write.csv(res, file.path(d, "res.csv"))
bad <- tryCatch({NormalizeChiSquared(ct + 0.5, verbose = FALSE); "no error"},
                error = function(e) conditionMessage(e))
writeLines(bad, file.path(d, "error.txt"))
'''


def test_normalize_chi_squared_matches_seurat6(tmp_path):
    rng = np.random.default_rng(20261123)
    counts = rng.poisson(rng.gamma(2.0, 3.0, size=(30, 1)) * rng.gamma(3.0, 1.0, size=(1, 12)))
    counts[4] = 0                      # empty landmark (0/0 -> 0 in R)
    counts[:, 7] = 0                   # empty sample
    frame = pd.DataFrame(counts, index=[f'lm{i}' for i in range(30)],
                         columns=[f'S{i}' for i in range(12)])
    _write(frame, tmp_path / 'counts.csv')
    _run_r(tmp_path, CHISQ_R)
    ref = pd.read_csv(tmp_path / 'res.csv', index_col=0)
    out = sc_sample_density.normalize_chi_squared(frame)
    assert list(out.index) == list(ref.index) and list(out.columns) == list(ref.columns)
    np.testing.assert_allclose(out.to_numpy(), ref.to_numpy(), rtol=1e-12, atol=1e-13)
    assert (out.iloc[4] == 0).all() and (out['S7'] == 0).all()
    msg = (tmp_path / 'error.txt').read_text().strip()
    with pytest.raises(ValueError) as err:
        sc_sample_density.normalize_chi_squared(frame + 0.5)
    assert str(err.value) == msg


# ---------------------------------------------------------------------------
# RunDiffusionMap
# ---------------------------------------------------------------------------
DIFFMAP_R = r'''
suppressPackageStartupMessages({library(Seurat); library(Matrix)})
d <- commandArgs(TRUE)[1]
run_case <- function(prefix) {
  x <- as.matrix(read.csv(file.path(d, paste0(prefix, "_x.csv")), row.names = 1, check.names = FALSE))
  # x: features x cells (Seurat orientation), stored as the scale.data layer.
  counts <- as(matrix(1, nrow(x), ncol(x), dimnames = dimnames(x)), "dgCMatrix")
  obj <- suppressWarnings(CreateSeuratObject(counts))
  obj <- SetAssayData(obj, layer = "scale.data", new.data = x)
  obj
}
dump <- function(obj, tag, red = "DiffMap") {
  write.csv(Embeddings(obj, red), file.path(d, paste0(tag, "_emb.csv")))
  write.csv(data.frame(stdev = Stdev(obj, red)), file.path(d, paste0(tag, "_stdev.csv")))
}
obj <- run_case("small")
feats <- rownames(obj)
w <- character(0)
o1 <- withCallingHandlers(RunDiffusionMap(obj, features = feats, ncomp = 10, verbose = TRUE),
                          warning = function(cond) {w <<- c(w, conditionMessage(cond)); invokeRestart("muffleWarning")})
dump(o1, "cosine")
writeLines(w, file.path(d, "cosine_warnings.txt"))
dump(suppressWarnings(RunDiffusionMap(obj, features = feats, ncomp = 10, metric = "euclidean", verbose = FALSE)), "euclidean")
dump(suppressWarnings(RunDiffusionMap(obj, features = feats, ncomp = 10, weight.by.var = FALSE, verbose = FALSE)), "noweight")
dmat <- as.matrix(read.csv(file.path(d, "small_dist.csv"), row.names = 1, check.names = FALSE))
dump(suppressWarnings(RunDiffusionMap(obj, distance.matrix = as.dist(dmat), ncomp = 10, verbose = FALSE)), "dist")
dense_err <- tryCatch({suppressWarnings(RunDiffusionMap(obj, distance.matrix = dmat, ncomp = 10, verbose = FALSE)); "no error"},
                      error = function(e) conditionMessage(e))
one_err <- tryCatch({suppressWarnings(RunDiffusionMap(obj, features = feats, ncomp = 1, verbose = FALSE)); "no error"},
                    error = function(e) conditionMessage(e))
big <- run_case("large")
dump(suppressWarnings(RunDiffusionMap(big, features = rownames(big), ncomp = 6, verbose = FALSE)), "large")
writeLines(jsonlite::toJSON(list(dense_err = dense_err, one_err = one_err,
                                 seurat = as.character(packageVersion("Seurat")),
                                 destiny = as.character(packageVersion("destiny"))), auto_unbox = TRUE),
           file.path(d, "info.json"))
'''


def _diffmap_inputs(directory):
    rng = np.random.default_rng(11)
    n, p = 90, 24
    # Noisy 1-D trajectory: well separated top eigenvalues (min gap > 0.01).
    t = np.sort(rng.uniform(0, 1, n))
    load = rng.normal(size=(3, p))
    x = np.column_stack([np.sin(2 * np.pi * t), np.cos(3 * t), t]) @ load + rng.normal(scale=0.5, size=(n, p))
    x = np.column_stack([x, np.full(n, 0.25)])           # constant feature (PrepDR5 drops it)
    cells = [f'cell{i:03d}' for i in range(n)]
    feats = [f'f{i:02d}' for i in range(p + 1)]
    _write(pd.DataFrame(x.T, index=feats, columns=cells), directory / 'small_x.csv')
    dist = np.sqrt(((x[:, None, :p] - x[None, :, :p]) ** 2).sum(-1))
    dist = np.round(dist, 6)                               # exact decimal round-trip
    np.fill_diagonal(dist, 0.0)
    dist_frame = pd.DataFrame(dist, index=cells, columns=cells)
    _write(dist_frame, directory / 'small_dist.csv')
    nb, pb = 1100, 8                                       # k < n - 1: sparse kNN path
    t = rng.uniform(0, 3 * np.pi, nb)
    xb = np.column_stack([np.cos(t), np.sin(t), t / 3] + [rng.normal(scale=0.3, size=nb) for _ in range(pb - 3)])
    xb = xb + rng.normal(scale=0.05, size=xb.shape)
    cells_b = [f'b{i:04d}' for i in range(nb)]
    _write(pd.DataFrame(xb.T, index=[f'v{i}' for i in range(pb)], columns=cells_b), directory / 'large_x.csv')
    small = ad.AnnData(x, obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=feats))
    large = ad.AnnData(xb, obs=pd.DataFrame(index=cells_b), var=pd.DataFrame(index=[f'v{i}' for i in range(pb)]))
    return small, large, dist_frame


@pytest.fixture(scope='module')
def diffmap_oracle(tmp_path_factory):
    directory = tmp_path_factory.mktemp('diffmap')
    small, large, dist = _diffmap_inputs(directory)
    _run_r(directory, DIFFMAP_R)
    return directory, small, large, dist


def _aligned_error(py, ref):
    """Max error after per-component sign alignment, relative to the column scale."""
    worst = 0.0
    for j in range(ref.shape[1]):
        a, b = py[:, j], ref[:, j]
        a = a if a @ b >= 0 else -a
        # Components with negative eigenvalues are weighted to exactly 0.
        scale = float(np.max(np.abs(b))) or 1.0
        worst = max(worst, float(np.max(np.abs(a - b))) / scale)
    return worst


def _ref(directory, tag):
    emb = pd.read_csv(directory / f'{tag}_emb.csv', index_col=0)
    stdev = pd.read_csv(directory / f'{tag}_stdev.csv', index_col=0)['stdev'].to_numpy()
    return emb, stdev


@pytest.mark.parametrize('tag, kwargs', [
    ('cosine', dict(metric='cosine')),
    ('euclidean', dict(metric='euclidean')),
    ('noweight', dict(metric='cosine', weight_by_var=False)),
    ('dist', dict(distance_matrix='dist')),
    ('large', dict(metric='cosine', n_comps=6)),
])
def test_run_diffusion_map_matches_seurat6(diffmap_oracle, tag, kwargs):
    directory, small, large, dist = diffmap_oracle
    adata = large if tag == 'large' else small
    kwargs = dict(kwargs)
    kwargs.setdefault('n_comps', 10)
    if kwargs.get('distance_matrix') == 'dist':
        kwargs['distance_matrix'] = dist
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = dimensionality.run_diffusion_map(adata, source='X', **kwargs)
    emb, stdev = _ref(directory, tag)
    assert list(emb.index) == list(adata.obs_names)
    np.testing.assert_allclose(out.uns['diffmap']['stdev'], stdev, rtol=1e-6, atol=0)
    assert _aligned_error(out.obsm['X_diffmap'], emb.to_numpy()) < 1e-6
    if tag == 'cosine':
        r_warn = (directory / 'cosine_warnings.txt').read_text()
        assert 'f24' in r_warn and any('f24' in str(w.message) for w in caught)
        assert out.uns['diffmap']['features'] == [f'f{i:02d}' for i in range(24)]
    assert 'X_diffmap' not in adata.obsm                     # input not mutated


def test_run_diffusion_map_documented_r_deviations(diffmap_oracle):
    directory, small, _, dist = diffmap_oracle
    info = json.loads((directory / 'info.json').read_text())
    assert info['seurat'] == '6.0.1' and info['destiny'] == '3.28.0'
    # A dense base matrix fails inside destiny; Python accepts the dense array.
    assert info['dense_err'] != 'no error'
    # R: diag(sqrt(stdev)) with a length-1 stdev builds an identity of size
    # floor(sqrt(stdev)) (0 x 0 here), so ncomp = 1 errors.  Python returns
    # the weighted first component.
    assert info['one_err'] != 'no error'
    with pytest.warns(UserWarning, match='zero variance.*f24'):
        one = dimensionality.run_diffusion_map(small, source='X', n_comps=1)
    emb, _ = _ref(directory, 'cosine')
    assert _aligned_error(one.obsm['X_diffmap'], emb.to_numpy()[:, :1]) < 1e-6


def test_scanpy_diffmap_fails_the_oracle(diffmap_oracle):
    sc = pytest.importorskip('scanpy')
    directory, small, _, _ = diffmap_oracle
    _, stdev = _ref(directory, 'cosine')
    a = small[:, :24].copy()
    sc.pp.neighbors(a, n_neighbors=15, use_rep='X', metric='cosine')
    sc.tl.diffmap(a, n_comps=11)
    scanpy_ev = np.asarray(a.uns['diffmap_evals'])[1:]
    assert np.max(np.abs(scanpy_ev - stdev) / np.abs(stdev)) > 1e-2


# ---------------------------------------------------------------------------
# TrajDETest
# ---------------------------------------------------------------------------
GLMGAMPOI_LL_FIX_R = r'''
# Test-only correction of glmGamPoi 1.22.0/1.26.0 conventional_loglikelihood_fast():
# upstream sums log(diag(U)) of a *pivoted* LU and floors negative pivots at
# 1e-50, so the Cox-Reid log det is wrong whenever the LU pivots (for example
# an intercept plus a covariate larger than 1).  The score is correct.  This
# replacement keeps every other term and uses log|det(b)| (LAPACK dgetrf).
fix_glmgampoi_ll <- function() {
  ns <- asNamespace("glmGamPoi")
  orig <- get("conventional_loglikelihood_fast", envir = ns)
  fixed <- function(y, mu, log_theta, model_matrix, do_cr_adj,
                    unique_counts = numeric(0), count_frequencies = numeric(0)) {
    base <- orig(y, mu, log_theta, model_matrix, FALSE, unique_counts, count_frequencies)
    if (!do_cr_adj) return(base)
    w <- 1 / (1 / mu + exp(log_theta))
    b <- crossprod(model_matrix, model_matrix * w)
    base - 0.5 * as.numeric(determinant(b, logarithm = TRUE)$modulus) * 0.99
  }
  unlockBinding("conventional_loglikelihood_fast", ns)
  assign("conventional_loglikelihood_fast", fixed, envir = ns)
  lockBinding("conventional_loglikelihood_fast", ns)
  invisible(orig)
}
'''

TRAJDE_R = r'''
suppressPackageStartupMessages({library(Seurat); library(Matrix)})
d <- commandArgs(TRUE)[1]
counts <- as.matrix(read.csv(file.path(d, "counts.csv"), row.names = 1, check.names = FALSE))
data <- as.matrix(read.csv(file.path(d, "data.csv"), row.names = 1, check.names = FALSE))
meta <- read.csv(file.path(d, "meta.csv"), row.names = 1)
subset <- read.csv(file.path(d, "subset.csv"))[[1]]
obj <- CreateSeuratObject(as(counts, "dgCMatrix"), meta.data = meta)
obj <- SetAssayData(obj, layer = "data", new.data = as(data, "dgCMatrix"))
stopifnot(identical(unname(as.matrix(LayerData(obj, layer = "data"))), unname(data)))
run <- function(tag, ...) {
  res <- suppressMessages(TrajDETest(obj, traj.var = "pt", verbose = FALSE, ...))
  write.csv(res, file.path(d, paste0(tag, ".csv")))
}
cases <- function(mode) {
  run(paste0("plain_", mode))
  run(paste0("latent_", mode), latent.vars = c("lat_num", "lat_cat"))
  run(paste0("logfc_", mode), logfc.threshold = 0.3)
  run(paste0("subset_", mode), samples = subset)
  run(paste0("complete_", mode), latent.vars = "lat_num", complete.results = TRUE)
}
cases("orig")
# Evidence for the log-likelihood defect: numerical gradient of the upstream
# ll versus its analytical score on one gene with a pivoting design.
ns <- asNamespace("glmGamPoi")
mm <- cbind(1, meta$pt)
y <- counts[1, ]
mu <- rep(mean(y), length(y)) * exp(0.01 * (meta$pt - mean(meta$pt)))
num_grad <- function(lt) {
  f <- function(v) ns$conventional_loglikelihood_fast(y, mu, v, mm, TRUE, numeric(0), numeric(0))
  (f(lt + 1e-5) - f(lt - 1e-5)) / 2e-5
}
lt <- log(0.3)
score <- ns$conventional_score_function_fast(y, mu, lt, mm, TRUE, numeric(0), numeric(0))
g_orig <- num_grad(lt)
FIX_PLACEHOLDER
fix_glmgampoi_ll()
g_fixed <- num_grad(lt)
cases("fixed")
writeLines(jsonlite::toJSON(list(score = score, grad_orig = g_orig, grad_fixed = g_fixed,
                                 seurat = as.character(packageVersion("Seurat")),
                                 glmgampoi = as.character(packageVersion("glmGamPoi"))),
                            auto_unbox = TRUE, digits = NA), file.path(d, "info.json"))
'''

TRAJDE_CASES = {
    'plain': dict(),
    'latent': dict(latent_columns=['lat_num', 'lat_cat']),
    'logfc': dict(log2_fc_cutoff=0.3),
    'subset': dict(cells='subset'),
    'complete': dict(latent_columns=['lat_num'], complete_results=True),
}


def _trajde_inputs(directory):
    rng = np.random.default_rng(20261123)
    n, g = 160, 180
    pt = rng.uniform(0, 10, n)
    lat_num = rng.normal(size=n)
    lat_cat = rng.choice(['b', 'a', 'C'], n)
    base = rng.normal(2.2, 0.8, g)
    slope = rng.normal(0, 0.12, g)
    slope[:30] = 0
    mu = np.exp(base[:, None] + slope[:, None] * pt[None, :] + 0.2 * (lat_cat == 'a')[None, :])
    size = rng.uniform(1, 10, g)
    counts = rng.negative_binomial(size[:, None], size[:, None] / (size[:, None] + mu)).astype(float)
    genes = [f'gene{i:03d}' for i in range(g)]
    cells = [f'cell{i:03d}' for i in range(n)]
    data = np.log1p(counts / counts.sum(0) * 1e4)
    _write(pd.DataFrame(counts, index=genes, columns=cells), directory / 'counts.csv')
    _write(pd.DataFrame(data, index=genes, columns=cells), directory / 'data.csv')
    meta = pd.DataFrame({'pt': pt, 'lat_num': lat_num, 'lat_cat': lat_cat}, index=cells)
    _write(meta, directory / 'meta.csv')
    subset = cells[::2] + cells[1::4]
    pd.Series(subset).to_csv(directory / 'subset.csv', index=False)
    adata = ad.AnnData(data.T.copy(), obs=meta.copy(), var=pd.DataFrame(index=genes))
    adata.layers['counts'] = counts.T.copy()
    return adata, subset


@pytest.fixture(scope='module')
def trajde_oracle(tmp_path_factory):
    directory = tmp_path_factory.mktemp('trajde')
    adata, subset = _trajde_inputs(directory)
    _run_r(directory, TRAJDE_R.replace('FIX_PLACEHOLDER', GLMGAMPOI_LL_FIX_R))
    results = {}
    for name, kwargs in TRAJDE_CASES.items():
        kwargs = dict(kwargs)
        if kwargs.get('cells') == 'subset':
            kwargs['cells'] = subset
        results[name] = tde.run_trajectory_de(adata, trajectory_column='pt', counts_source='layer:counts',
                                               data_source='X', **kwargs)
    return directory, adata, results


EXACT = ('avg_log2FC', 'pct_1', 'pct_2', 'df1')
MODEL = ('f_statistic', 'df2', 'lfc')


@pytest.mark.parametrize('case', list(TRAJDE_CASES))
def test_run_trajectory_de_matches_seurat6_with_corrected_ll(trajde_oracle, case):
    directory, _, results = trajde_oracle
    # Seurat column names mapped to the scTidy names on the comparison side.
    ref = pd.read_csv(directory / f'{case}_fixed.csv', index_col=0).rename(
        columns={'gene_ID': 'gene_id', 'pct.1': 'pct_1', 'pct.2': 'pct_2'})
    # The comparison is done in R's own column names: scTidy renames p_Traj/adj_pval/
    # beta_Traj/lfc/avg_log2FC only at its public return boundary (tde._R_TO_PUBLIC).
    to_r = {new: old for old, new in tde._R_TO_PUBLIC.items()} | {'avg_log2_fc': 'avg_log2FC'}
    py = results[case].rename(columns=to_r)
    assert list(py.columns) == list(ref.columns)
    assert set(py.index) == set(ref.index)                    # filterByExpr / logfc gene set
    assert list(py['gene_id']) == list(py.index)
    # p ordering: identical except swaps between p values tied within tolerance.
    if list(py.index) != list(ref.index):
        p_ref = ref['p_Traj'].reindex(py.index).to_numpy()
        assert np.all(np.diff(p_ref) >= -1e-4 * np.abs(p_ref[1:])), 'p ordering differs beyond ties'
    py = py.loc[ref.index]
    for col in ref.columns:
        a = py[col].to_numpy()
        b = ref[col].to_numpy()
        if col in ('gene_id', 'name'):
            assert list(a) == list(b)
        elif col in EXACT:
            np.testing.assert_allclose(a.astype(float), b, rtol=1e-10, atol=1e-12)
        elif col.startswith('beta_') or col in MODEL:
            np.testing.assert_allclose(a.astype(float), b, rtol=1e-6, atol=1e-9)
        elif col in ('p_Traj', 'adj_pval'):
            # Measured max relative error 3.2e-5: glmGamPoi stops nlminb at its
            # relative-function tolerance; Python solves the score equation.
            np.testing.assert_allclose(a.astype(float), b, rtol=1e-4, atol=1e-300)
        else:
            raise AssertionError(f'unexpected column {col}')


def test_run_trajectory_de_documented_glmgampoi_ll_deviation(trajde_oracle):
    directory, _, results = trajde_oracle
    info = json.loads((directory / 'info.json').read_text())
    assert info['seurat'] == '6.0.1' and info['glmgampoi'] == '1.26.0'
    # The upstream ll is inconsistent with its own score; the corrected ll is not.
    assert abs(info['grad_orig'] - info['score']) > 1e-3 * max(1.0, abs(info['score']))
    assert abs(info['grad_fixed'] - info['score']) < 1e-5 * max(1.0, abs(info['score']))
    # Unmodified R therefore differs materially from the corrected estimate.
    worst = 0.0
    for case in TRAJDE_CASES:
        orig = pd.read_csv(directory / f'{case}_orig.csv', index_col=0)
        py = results[case].rename(columns={'p_value': 'p_Traj', 'avg_log2_fc': 'avg_log2FC'}).loc[orig.index]
        worst = max(worst, float(np.max(np.abs(py['p_Traj'] - orig['p_Traj']) / orig['p_Traj'])))
        np.testing.assert_allclose(py['avg_log2FC'], orig['avg_log2FC'], rtol=1e-10, atol=1e-12)
    assert worst > 1e-2


# ---------------------------------------------------------------------------
# PlotAnnotatedHeatmap
# ---------------------------------------------------------------------------
HEATMAP_R = r'''
suppressPackageStartupMessages({library(Seurat); library(ComplexHeatmap); library(Matrix)})
d <- commandArgs(TRUE)[1]
x <- as.matrix(read.csv(file.path(d, "scale.csv"), row.names = 1, check.names = FALSE))
meta <- read.csv(file.path(d, "meta.csv"), row.names = 1, stringsAsFactors = FALSE)
meta$fct <- factor(meta$fct, levels = c("zeta", "alpha", "Mid", "unused"))
obj <- suppressWarnings(CreateSeuratObject(as(matrix(1, nrow(x), ncol(x), dimnames = dimnames(x)), "dgCMatrix"),
                                           meta.data = meta))
obj <- SetAssayData(obj, layer = "scale.data", new.data = x)
pdf(NULL)
dump <- function(tag, h) {
  ht <- draw(h)
  ro <- row_order(ht); co <- column_order(ht)
  body <- map_to_colors(h@matrix_color_mapping, h@matrix)[ro, co, drop = FALSE]
  write.csv(substr(body, 1, 7), file.path(d, paste0(tag, "_body.csv")))
  ann <- list()
  if (!is.null(h@top_annotation)) {
    for (v in names(h@top_annotation@anno_list)) {
      a <- h@top_annotation@anno_list[[v]]
      ann[[v]] <- substr(map_to_colors(a@color_mapping, a@fun@var_env$value)[co], 1, 7)
    }
  }
  writeLines(jsonlite::toJSON(list(rows = rownames(h@matrix)[ro], cols = colnames(h@matrix)[co], ann = ann),
                              auto_unbox = FALSE), file.path(d, paste0(tag, ".json")))
}
w <- character(0)
hA <- withCallingHandlers(
  PlotAnnotatedHeatmap(obj, features = c("g03", "g01", "absent", "g03", "g07", "g00", "g05"),
                       sort.by = "pt", anno.var = c("group", "score")),
  warning = function(cond) {w <<- c(w, conditionMessage(cond)); invokeRestart("muffleWarning")})
writeLines(w, file.path(d, "A_warnings.txt"))
dump("A", hA)
dump("B", PlotAnnotatedHeatmap(obj, features = sprintf("g%02d", 0:9), sort.by = c("group", "pt2"),
                               anno.var = c("cond", "flag", "fct"),
                               anno.colors = list(cond = c("navy", "#FFAA00", "grey90", "red")),
                               hm.limit = c(-1, 0.5, 3), hm.colors = c("navy", "grey90", "firebrick")))
dump("C", PlotAnnotatedHeatmap(obj, features = sprintf("g%02d", c(1:9, 11)), sort.by = "pt",
                               anno.var = "group", cluster.rows = TRUE, cluster.columns = TRUE))
dump("D", PlotAnnotatedHeatmap(obj, features = sprintf("g%02d", c(2, 4, 6, 8)), sort.by = c("fct", "flag", "pt"),
                               anno.var = c("score", "group"),
                               anno.colors = list(c("black", "white", "purple"),
                                                  c("#111111", "#222222", "#333333", "#444444")),
                               hm.limit = c(1, -1), hm.colors = c("yellow", "darkgreen")))
'''

HEATMAP_CASES = {
    'A': dict(features=['g03', 'g01', 'absent', 'g03', 'g07', 'g00', 'g05'], sort_by='pt',
              annotation_columns=['group', 'score']),
    'B': dict(features=[f'g{i:02d}' for i in range(10)], sort_by=['group', 'pt2'],
              annotation_columns=['cond', 'flag', 'fct'],
              annotation_colors={'cond': ['navy', '#FFAA00', 'grey90', 'red']},
              limits=(-1, 0.5, 3), colors=('navy', 'grey90', 'firebrick')),
    'C': dict(features=[f'g{i:02d}' for i in (*range(1, 10), 11)], sort_by='pt',
              annotation_columns='group', cluster_rows=True, cluster_columns=True),
    'D': dict(features=['g02', 'g04', 'g06', 'g08'], sort_by=['fct', 'flag', 'pt'],
              annotation_columns=['score', 'group'],
              annotation_colors=[['black', 'white', 'purple'], ['#111111', '#222222', '#333333', '#444444']],
              limits=(1, -1), colors=('yellow', 'darkgreen')),
}


def _heatmap_inputs(directory):
    rng = np.random.default_rng(2026)
    n_genes, n_cells = 12, 48
    x = rng.normal(scale=1.6, size=(n_genes, n_cells))
    x[0, :6] = [-2, 0, 2, -7.5, 9, 0.5]                    # breaks and saturation
    x[0, 6] = np.nan                                          # NA body cell -> grey
    x[10] = rng.normal(size=n_cells)
    genes = [f'g{i:02d}' for i in range(n_genes)]
    cells = [f'cell{i:02d}' for i in range(n_cells)]
    meta = pd.DataFrame({
        'pt': np.round(rng.uniform(0, 5, n_cells), 1),            # ties broken by cell order
        'pt2': rng.normal(size=n_cells),
        'group': rng.choice(['b', 'B', 'a', 'a2'], n_cells),      # C-locale: B < a < a2 < b
        'cond': rng.choice(['x', 'y', 'z'], n_cells),
        'score': rng.normal(size=n_cells),
        'flag': rng.choice([True, False], n_cells),
        'fct': rng.choice(['zeta', 'alpha', 'Mid'], n_cells),
    }, index=cells)
    meta.loc['cell05', 'score'] = np.nan
    meta.loc['cell09', 'cond'] = ' '                              # blank -> NA colour
    _write(pd.DataFrame(x, index=genes, columns=cells), directory / 'scale.csv')
    _write(meta, directory / 'meta.csv')
    obs = meta.copy()
    obs['fct'] = pd.Categorical(obs['fct'], categories=['zeta', 'alpha', 'Mid', 'unused'])
    adata = ad.AnnData(np.zeros((n_cells, n_genes)), obs=obs, var=pd.DataFrame(index=genes))
    adata.layers['scale.data'] = x.T.copy()
    return adata


@pytest.fixture(scope='module')
def heatmap_oracle(tmp_path_factory):
    directory = tmp_path_factory.mktemp('heatmap')
    adata = _heatmap_inputs(directory)
    _run_r(directory, HEATMAP_R)
    return directory, adata


@pytest.mark.parametrize('case', list(HEATMAP_CASES))
def test_annotated_heatmap_matches_complexheatmap(heatmap_oracle, case):
    from sctidy.annotation import annotated_heatmap as sah
    directory, adata = heatmap_oracle
    ref = json.loads((directory / f'{case}.json').read_text())
    body = pd.read_csv(directory / f'{case}_body.csv', index_col=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        data = sah._annotated_heatmap_data(adata, source='layer:scale.data', **HEATMAP_CASES[case])
    assert data['row_names'] == ref['rows']
    assert data['column_names'] == ref['cols']
    assert list(body.index) == ref['rows'] and list(body.columns) == ref['cols']
    assert (data['body_hex'] == body.to_numpy(dtype=object)).all()
    assert list(data['annotations']) == list(ref['ann'])
    from sctidy.plotting._rplot_scales import r_hue_pal
    from sctidy.plotting.palettes import sctidy_palette
    from sctidy.plotting._rplot_scales import r_col2hex
    kw = HEATMAP_CASES[case]
    cols = kw.get('annotation_columns')
    names = [cols] if isinstance(cols, str) else list(cols or [])
    ac = kw.get('annotation_colors')
    explicit = (set(ac) if isinstance(ac, dict)
                else set(names[:len(ac)]) if isinstance(ac, list) and ac else set())
    for name, hexes in ref['ann'].items():
        got = list(data['annotations'][name]['hex'])
        if name not in explicit and data['annotations'][name]['legend']['kind'] == 'discrete':
            legend = data['annotations'][name]['legend']
            levels = legend['levels']
            topic = [r_col2hex(c).upper() for c in sctidy_palette(len(levels), 'hue')]
            assert [r_col2hex(legend['colors'][lv]).upper() for lv in levels] == topic, name
            r_hex = [r_col2hex(c).upper() for c in hexes]
            distinct = list(dict.fromkeys(r_hex))
            for n in range(1, len(levels) + 8):
                pal = [r_col2hex(c).upper() for c in r_hue_pal(n)]
                if set(distinct) <= set(pal):
                    break
            else:
                raise AssertionError(f'{name}: R colours are not a hue palette: {distinct}')
            mapping = {pal[i]: topic[i] for i in range(len(levels))}
            assert set(distinct) <= set(mapping), (name, distinct)
            assert got == [mapping[c] for c in r_hex], name
        else:
            assert got == hexes, name
    if case == 'A':
        r_warn = (directory / 'A_warnings.txt').read_text()
        assert 'absent' in r_warn and any('absent' in str(w.message) for w in caught)
        assert data['body_hex'][ref['rows'].index('g00'), ref['cols'].index('cell06')] == '#BEBEBE'


@pytest.mark.parametrize('case', ['A', 'C'])
def test_annotated_heatmap_figure_pixels_match_helper(heatmap_oracle, case):
    from plotnine import ggplot
    import matplotlib.pyplot as plt
    from sctidy.annotation import annotated_heatmap as sah
    directory, adata = heatmap_oracle
    kwargs = HEATMAP_CASES[case]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        data = sah._annotated_heatmap_data(adata, source='layer:scale.data', **kwargs)
        plot = sah.plot_annotated_heatmap(adata, source='layer:scale.data', show=False, **kwargs)
        assert isinstance(plot, ggplot)
        fig = plot.draw()
    try:
        layout = plot.facet.layout.layout.sort_values('PANEL')
        images = {str(row.panel_row): np.asarray(ax.images[0].get_array())
                  for row, ax in zip(layout.itertuples(), fig.axes) if ax.images}
        np.testing.assert_allclose(images['heatmap_body'], data['body_rgba'], atol=1e-12)
        for name, ann in data['annotations'].items():
            np.testing.assert_allclose(images[f'annotation:{name}'][0], ann['rgba'], atol=1e-12)
        # The feature names belong to the first panel of the body row.
        first = [str(row.panel_row) for row in layout.itertuples()].index('heatmap_body')
        labels = [t.get_text() for t in fig.axes[first].get_yticklabels()]
        assert labels == list(data['row_names'])
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_rgb_ramp_fails_the_heatmap_oracle(heatmap_oracle):
    """A plain RGB-interpolated ramp (matplotlib) is not circlize's LAB ramp."""
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    directory, adata = heatmap_oracle
    body = pd.read_csv(directory / 'A_body.csv', index_col=0)
    mat = adata[body.columns, list(body.index)].layers['scale.data'].T
    cmap = LinearSegmentedColormap.from_list('rgb', [(0, '#4575b4'), (0.5, 'white'), (1, '#d73027')], N=4096)
    rgb = np.array([[to_hex(cmap((min(max(v, -2), 2) + 2) / 4)).upper() if np.isfinite(v) else '#BEBEBE'
                     for v in row] for row in mat], dtype=object)
    mismatch = (rgb != body.to_numpy(dtype=object)).mean()
    assert mismatch > 0.5
