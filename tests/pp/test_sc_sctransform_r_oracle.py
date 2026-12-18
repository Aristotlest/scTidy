"""Live R oracle for ``run_sctransform`` (Seurat 6.0.1 ``SCTransform(vst.flavor = "v2")``).

Runs the configured ``SCTIDY_RSCRIPT`` (R 4.6.2, Seurat 6.0.1, sctransform 0.4.3,
glmGamPoi 1.26.0) on fixed-seed synthetic counts written to ``tmp_path``.
Opt-in (slow native Cox-Reid fits): ``SCTIDY_RUN_R_ORACLES=1`` or
``SCT_RUN_R_ORACLE=1``.

Two levels are checked per configuration:

* end to end: sampled step-1 cells and genes (exact sets), model parameters,
  residual variance, VariableFeatures (set and order), scale.data and corrected
  counts against R within the docs/VALIDATION.md SCTransform tolerances
  (rtol 0.03, corrected counts atol 1), every configuration (the former
  Poisson-boundary and knife-edge variance conflicts are resolved by the
  glmGamPoi 1.26.0 port and sctransform row statistics, 2026-11-29);
* output stage: with R's own regularized parameters, ``log_umi``, ``min_var``,
  residual mean/variance, scale.data and corrected counts are bitwise equal.

Also checks the sctransform row statistics (row_gmean, row_var, rowMeans) bitwise.
"""
from tests import _paths
import functools
import json
import math
import os
from pathlib import Path
import subprocess

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import io as spio
from scipy import sparse

from tests import r_oracle_switch
from sctidy.pp import sctransform as sct
from sctidy._kernels.sct_sampling import _r_row_stats

RSCRIPT = _paths.RSCRIPT
RTOL = 0.03


def _env():
    env = {k: v for k, v in os.environ.items() if k in ('PATH', 'HOME', 'TMPDIR')}
    env.update(LC_ALL='C', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    return env


@functools.lru_cache(maxsize=1)
def _versions():
    if not os.path.exists(RSCRIPT):
        return None
    try:
        out = subprocess.run([RSCRIPT, '--vanilla', '-e',
                              'cat(sapply(c("Seurat","sctransform","glmGamPoi"), '
                              'function(p) as.character(packageVersion(p))), sep=",")'],
                             capture_output=True, text=True, timeout=300, env=_env())
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


pytestmark = [
    pytest.mark.skipif(not r_oracle_switch.opt_in('SCT_RUN_R_ORACLE'),
                       reason=r_oracle_switch.reason('SCT_RUN_R_ORACLE')),
]


def _counts(seed, n, p, *, sparsity=0., ties=0, zero_genes=0):
    """Cells x genes NB counts with depth variation; optional tied and empty genes."""
    rng = np.random.default_rng(seed)
    depth = rng.lognormal(0., .45, size=n)
    mean = np.exp(rng.normal(.2, 1.1, size=p))
    size = np.exp(rng.normal(.5, .8, size=p))
    mu = np.outer(depth, mean)
    x = rng.negative_binomial(size, size/(size+mu)).astype(np.int64)
    if sparsity:
        x[rng.random(x.shape) < sparsity] = 0
    if ties:
        # A strongly overdispersed gene copied ``ties`` times: exactly tied residual variance.
        base = np.zeros(n, dtype=np.int64)
        hot = rng.choice(n, size=max(6, n//8), replace=False)
        base[hot] = rng.integers(8, 40, size=len(hot))
        for k in range(ties):
            x[:, 1+k] = base
    if zero_genes:
        x[:, -zero_genes:] = 0
        x[:3, -1] = 1                              # detected in < min_cells cells
    empty = x.sum(axis=1) == 0
    x[empty, 0] = 1
    return x


CONFIGS = {
    # name: (data kwargs, run_sctransform kwargs)
    'ncol_lt_ncells': (dict(seed=11, n=60, p=36, zero_genes=2),
                       dict(n_genes=8, variable_features_n=15)),
    'ncol_gt_ncells': (dict(seed=12, n=80, p=24),
                       dict(ncells=50, variable_features_n=10)),
    'gene_sampling': (dict(seed=13, n=70, p=48),
                      dict(ncells=40, n_genes=10, variable_features_n=20, seed_use=42)),
    'vf_null_rvth': (dict(seed=14, n=64, p=40),
                     dict(n_genes=9, variable_features_n=None, variable_features_rv_th=1.3,
                          do_correct_umi=False)),
    'ties': (dict(seed=15, n=72, p=40, ties=3),
             dict(n_genes=10, variable_features_n=2)),
    'sparse': (dict(seed=16, n=90, p=60, sparsity=.85),
               dict(ncells=60, n_genes=8, variable_features_n=12, return_only_var_genes=False,
                    min_cells=3)),
    'beyond_old_budget': (dict(seed=17, n=150, p=800, zero_genes=5),
                          dict(ncells=100, n_genes=8, variable_features_n=60)),
}

R_SCRIPT = r'''
args <- commandArgs(TRUE); d <- args[1]
suppressPackageStartupMessages({library(Matrix); library(Seurat); library(jsonlite)})
cfgs <- fromJSON(file.path(d, "configs.json"), simplifyVector = FALSE)
f17 <- function(x) ifelse(is.na(x), "NA", sprintf("%.17g", x))
wtab <- function(df, path) {
  out <- data.frame(row.names = rownames(df), check.names = FALSE)
  for (col in colnames(df)) {
    v <- df[[col]]
    out[[col]] <- if (is.numeric(v)) f17(v) else as.character(v)
  }
  write.csv(out, path, quote = TRUE)
}
wmat <- function(m, path) {
  m <- as.matrix(m)
  out <- matrix(f17(m), nrow(m), ncol(m), dimnames = dimnames(m))
  write.csv(out, path, quote = TRUE)
}
wsp <- function(m, path) {
  t <- summary(as(m, "CsparseMatrix"))
  write.csv(data.frame(i = t$i, j = t$j, x = f17(t$x)), path, row.names = FALSE)
}
for (cfg in cfgs) {
  name <- cfg$name
  m <- as(readMM(file.path(d, paste0(name, ".mtx"))), "CsparseMatrix")
  dimnames(m) <- list(readLines(file.path(d, paste0(name, ".genes"))),
                      readLines(file.path(d, paste0(name, ".cells"))))
  stats <- data.frame(row.names = rownames(m), gmean = sctransform:::row_gmean(m, eps = 1),
                      amean = rowMeans(m), variance = sctransform:::row_var(m))
  wtab(stats, file.path(d, paste0(name, "_rowstats.csv")))
  obj <- CreateSeuratObject(counts = m)
  a <- list(object = obj, vst.flavor = "v2", verbose = FALSE, ncells = cfg$ncells,
            seed.use = cfg$seed_use, n_genes = cfg$n_genes, min_cells = cfg$min_cells,
            variable.features.rv.th = cfg$rv_th, do.correct.umi = cfg$do_correct_umi,
            return.only.var.genes = cfg$return_only_var_genes)
  a["variable.features.n"] <- list(if (is.null(cfg$vfn)) NULL else cfg$vfn)
  obj <- do.call(SCTransform, a)
  assay <- obj[["SCT"]]
  model <- slot(assay, "SCTModel.list")[[1]]
  ca <- slot(model, "cell.attributes")
  fa <- slot(model, "feature.attributes")
  arg <- slot(model, "arguments")
  writeLines(rownames(ca)[ca$cells_step1], file.path(d, paste0(name, "_cells_step1.txt")))
  writeLines(rownames(fa)[fa$genes_log_gmean_step1], file.path(d, paste0(name, "_genes_step1.txt")))
  writeLines(VariableFeatures(assay), file.path(d, paste0(name, "_vf.txt")))
  wtab(fa, file.path(d, paste0(name, "_features.csv")))
  wtab(ca, file.path(d, paste0(name, "_cells.csv")))
  sd <- LayerData(assay, layer = "scale.data")
  wmat(sd, file.path(d, paste0(name, "_scale.csv")))
  cn <- LayerData(assay, layer = "counts")
  writeLines(rownames(cn), file.path(d, paste0(name, "_counts_genes.txt")))
  wsp(cn, file.path(d, paste0(name, "_counts.csv")))
  wsp(LayerData(assay, layer = "data"), file.path(d, paste0(name, "_data.csv")))
  mv <- arg$min_variance
  writeLines(c(if (is.numeric(mv)) f17(mv) else as.character(mv), f17(unlist(slot(model, "clips")$sct))),
             file.path(d, paste0(name, "_args.txt")))
}
writeLines(c(as.character(packageVersion("Seurat")), as.character(packageVersion("sctransform")),
             as.character(packageVersion("glmGamPoi")), R.version.string,
             as.character(getOption("Seurat.nthreads", 1))), file.path(d, "versions.txt"))
'''


def _adata(x):
    a = ad.AnnData(sparse.csr_matrix(x.astype(float)))
    a.obs_names = [f'cell{i:03d}' for i in range(x.shape[0])]
    a.var_names = [f'gene{j:03d}' for j in range(x.shape[1])]
    return a


def _read(path):
    return pd.read_csv(path, index_col=0, na_values=['NA'], keep_default_na=False, float_precision='round_trip')


def _sp(path, shape):
    t = pd.read_csv(path, float_precision='round_trip')
    return sparse.csr_matrix((t['x'].to_numpy(float), (t['i'].to_numpy()-1, t['j'].to_numpy()-1)),
                             shape=shape)


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    if _versions() is None or not _versions().startswith('6.0.1,0.4.3,1.26.0'):
        pytest.skip(f'needs Seurat 6.0.1 / sctransform 0.4.3 / glmGamPoi 1.26.0 at SCTIDY_RSCRIPT; got {_versions()}')
    root = Path(os.environ.get('SCT_FACADE_ORACLE_DIR', '')) if os.environ.get('SCT_FACADE_ORACLE_DIR') \
        else tmp_path_factory.mktemp('sct_facade')
    root.mkdir(parents=True, exist_ok=True)
    cfgs, data = [], {}
    for name, (dkw, kw) in CONFIGS.items():
        x = _counts(**dkw)
        a = _adata(x)
        spio.mmwrite(str(root/f'{name}.mtx'), sparse.coo_matrix(x.T), field='integer')
        (root/f'{name}.genes').write_text('\n'.join(a.var_names)+'\n')
        (root/f'{name}.cells').write_text('\n'.join(a.obs_names)+'\n')
        full = dict(ncells=5000, n_genes=2000, min_cells=5, variable_features_n=3000,
                    variable_features_rv_th=1.3, do_correct_umi=True, return_only_var_genes=True,
                    seed_use=1448145)
        full.update(kw)
        cfgs.append(dict(name=name, ncells=full['ncells'], n_genes=full['n_genes'],
                         min_cells=full['min_cells'], vfn=full['variable_features_n'],
                         rv_th=full['variable_features_rv_th'], do_correct_umi=full['do_correct_umi'],
                         return_only_var_genes=full['return_only_var_genes'], seed_use=full['seed_use']))
        data[name] = (a, kw)
    (root/'configs.json').write_text(json.dumps(cfgs))
    (root/'oracle.R').write_text(R_SCRIPT)
    res = subprocess.run([RSCRIPT, '--vanilla', str(root/'oracle.R'), str(root)],
                         capture_output=True, text=True, timeout=1800, env=_env())
    assert res.returncode == 0, res.stderr[-3000:]
    # CONFIGS use the R/vst argument names; run_sctransform takes the scTidy names (renamed in v0.1.0)
    py_name = {'ncells': 'n_cells', 'seed_use': 'random_seed', 'variable_features_n': 'n_top_genes'}
    fitted = {name: sct.run_sctransform(a, source='X', **{py_name.get(k, k): v for k, v in kw.items()})
              for name, (a, kw) in data.items()}
    return root, data, fitted


def _r(root, name, a):
    f = _read(root/f'{name}_features.csv')
    c = _read(root/f'{name}_cells.csv')
    counts_genes = (root/f'{name}_counts_genes.txt').read_text().split()
    shape = (len(counts_genes), a.n_obs)
    args = (root/f'{name}_args.txt').read_text().split()
    return dict(features=f, cells=c, counts_genes=counts_genes,
                counts=_sp(root/f'{name}_counts.csv', shape), data=_sp(root/f'{name}_data.csv', shape),
                scale=_read(root/f'{name}_scale.csv'),
                vf=(root/f'{name}_vf.txt').read_text().split(),
                cells_step1=(root/f'{name}_cells_step1.txt').read_text().split(),
                genes_step1=(root/f'{name}_genes_step1.txt').read_text().split(),
                min_var=float(args[0]), clip=[float(v) for v in args[1:3]])


def test_versions_recorded(oracle):
    root, _, _ = oracle
    lines = (root/'versions.txt').read_text().split('\n')
    assert lines[:3] == ['6.0.1', '0.4.3', '1.26.0']


@pytest.mark.parametrize('name', list(CONFIGS))
def test_row_statistics_bitwise(oracle, name):
    root, data, _ = oracle
    a, _ = data[name]
    r = _read(root/f'{name}_rowstats.csv')
    gmean, amean, variance, _ = _r_row_stats(a.X)
    np.testing.assert_array_equal(gmean, r['gmean'].to_numpy())
    np.testing.assert_array_equal(amean, r['amean'].to_numpy())
    np.testing.assert_array_equal(variance, r['variance'].to_numpy())


@pytest.mark.parametrize('name', list(CONFIGS))
def test_sampled_step1_sets_exact(oracle, name):
    root, data, fitted = oracle
    a, _ = data[name]
    r = _r(root, name, a)
    rec = fitted[name].uns['sctidy']['sctransform']['sct']
    assert sorted(rec['rng']['sampled_cells']) == sorted(r['cells_step1'])
    assert sorted(rec['rng']['step1_genes']) == sorted(r['genes_step1'])
    model = fitted[name].var_names[fitted[name].var['sct_modeled'].to_numpy()]
    assert list(model) == list(r['features'].index)


@pytest.mark.parametrize('name', list(CONFIGS))
def test_end_to_end_against_seurat(oracle, name):
    root, data, fitted = oracle
    a, kw = data[name]
    out = fitted[name]
    r = _r(root, name, a)
    rec = out.uns['sctidy']['sctransform']['sct']
    # Sampled step-1 sets are exact (R stream + density draw). An uncertified draw
    # only warns; the sets must still be identical.
    assert set(rec['rng']['certificate']) >= {'certified', 'min_margin', 'near_tie_draws'}
    assert sorted(rec['rng']['sampled_cells']) == sorted(r['cells_step1'])
    assert sorted(rec['rng']['step1_genes']) == sorted(r['genes_step1'])
    f = r['features']
    model = out.var_names[out.var['sct_modeled'].to_numpy()]
    assert list(model) == list(f.index)
    v = out.var.loc[f.index]
    np.testing.assert_allclose(v['sct_log_umi'], f['log_umi'], rtol=1e-12)
    np.testing.assert_allclose(v['sct_intercept'], f['(Intercept)'], rtol=RTOL)
    finite = np.isfinite(f['theta'].to_numpy())
    np.testing.assert_array_equal(np.isfinite(v['sct_theta'].to_numpy()), finite)
    np.testing.assert_allclose(v['sct_theta'].to_numpy()[finite], f['theta'].to_numpy()[finite], rtol=RTOL)
    np.testing.assert_allclose(v['sct_residual_variance'], f['residual_variance'], rtol=RTOL)
    np.testing.assert_allclose(v['sct_residual_mean'], f['residual_mean'], rtol=RTOL, atol=1e-8)
    np.testing.assert_allclose(v['sct_detection_rate'], f['detection_rate'], rtol=1e-15)
    np.testing.assert_allclose(v['sct_gmean'], f['gmean'], rtol=1e-15)
    np.testing.assert_allclose(v['sct_variance'], f['variance'], rtol=1e-15)
    # VariableFeatures: exact set and order (stable decreasing residual-variance sort).
    assert rec['variable_features'] == r['vf']
    ranked = out.var.loc[out.var['sct_variable']].sort_values('sct_variable_rank').index.tolist()
    assert ranked == r['vf']
    assert rec['scale_data_features'] == list(r['scale'].index)
    assert np.allclose(rec['parameters']['clip_range'], r['clip'], rtol=0, atol=0)
    np.testing.assert_allclose(out.obsm['sct_scale_data'], r['scale'].to_numpy().T, rtol=RTOL, atol=1e-6)
    genes = r['counts_genes']
    pos = out.var_names.get_indexer(genes)
    corrected = out.layers['sct_counts'][:, pos].toarray()
    assert np.abs(corrected-r['counts'].T.toarray()).max() <= 1
    np.testing.assert_allclose(out.layers['sct_data'][:, pos].toarray(), r['data'].T.toarray(),
                               rtol=0, atol=math.log(2))
    if not kw.get('do_correct_umi', True):
        assert genes == list(out.var_names)
    else:
        assert genes == list(model)


@pytest.mark.parametrize('name', list(CONFIGS))
def test_output_stage_bitwise_with_r_parameters(oracle, name):
    """Seurat C++ output kernels reproduced exactly when fed R's fitted parameters."""
    root, data, fitted = oracle
    a, kw = data[name]
    out = fitted[name]
    r = _r(root, name, a)
    f, c = r['features'], r['cells']
    counts = sparse.csr_matrix(a.X, dtype=float)
    depth = np.asarray(counts.sum(axis=1)).ravel()
    log_umi = np.array([math.log10(v) for v in depth])
    np.testing.assert_array_equal(log_umi, c.loc[a.obs_names, 'log_umi'].to_numpy())
    model = a.var_names.get_indexer(f.index)
    mc = counts[:, model].tocsc()
    rec = out.uns['sctidy']['sctransform']['sct']
    assert rec['model']['min_variance'] == r['min_var']
    theta = f['theta'].to_numpy(); intercept = f['(Intercept)'].to_numpy(); slope = f['log_umi'].to_numpy()
    target = sct._r_median(log_umi)
    n = a.n_obs
    for chunk in (1, 7, len(model)):
        mean, var, corrected = sct._output_stage(mc, theta, intercept, slope, log_umi, target, r['min_var'],
                                                 (-math.sqrt(n), math.sqrt(n)),
                                                 kw.get('do_correct_umi', True), chunk)
        np.testing.assert_array_equal(var, f['residual_variance'].to_numpy())
        np.testing.assert_array_equal(mean, f['residual_mean'].to_numpy())
        if kw.get('do_correct_umi', True):
            assert (corrected != r['counts'].T.tocsc()).nnz == 0
        scale_genes = list(r['scale'].index)
        local = pd.Index(f.index).get_indexer(scale_genes)
        sd = np.empty((n, len(local)))
        sct._scale_stage(mc[:, local], theta[local], intercept[local], slope[local], log_umi, r['min_var'],
                         tuple(r['clip']), True, chunk, sd)
        np.testing.assert_array_equal(sd, r['scale'].to_numpy().T)
        order = sct._variable_features(var, kw.get('variable_features_n', 3000),
                                       kw.get('variable_features_rv_th', 1.3))
        assert list(f.index[order]) == r['vf']


def test_ties_are_exact_and_ordered_like_r(oracle):
    root, data, fitted = oracle
    a, _ = data['ties']
    out = fitted['ties']
    r = _r(root, 'ties', a)
    tied = ['gene001', 'gene002', 'gene003']
    rv = out.var.loc[tied, 'sct_residual_variance'].to_numpy()
    assert rv[0] == rv[1] == rv[2]
    rv_r = r['features'].loc[tied, 'residual_variance'].to_numpy()
    assert rv_r[0] == rv_r[1] == rv_r[2]
    # Stable decreasing sort: tied genes keep gene order; the full ranking matches R
    # (variable_features_n is chosen per run so the cut may fall inside the tie).
    full = sct._variable_features(out.var.loc[out.var['sct_modeled'], 'sct_residual_variance'].to_numpy(),
                                  None, -np.inf)
    ranked = list(out.var_names[out.var['sct_modeled'].to_numpy()][full])
    pos = [ranked.index(g) for g in tied]
    assert pos == sorted(pos) and pos == list(range(pos[0], pos[0]+3))
    assert out.uns['sctidy']['sctransform']['sct']['variable_features'] == r['vf']


def test_beyond_old_budget_case_is_large(oracle):
    _, data, fitted = oracle
    a, _ = data['beyond_old_budget']
    assert a.n_obs*a.n_vars > 100_000
    assert fitted['beyond_old_budget'].uns['sctidy']['sctransform']['sct']['rng']['cell_sampling']
