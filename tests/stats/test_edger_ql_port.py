"""edgeR 5.0.0 quasi-likelihood port (sctidy._vendor.edger).

(a) R oracle: the full DGEList -> filterByExpr(design) -> normLibSizes (TMM) ->
    glmQLFit (legacy=FALSE) -> glmQLFTest pipeline of edgeR 5.0.0 on synthetic
    negative binomial counts, compared quantity by quantity.
(b) API: run_pseudobulk_de / run_pseudobulk_design_de with method='edger_qlf'.
(c) The default method='deseq2' (native DESeq2 1.54.0 port) path is unchanged.

Synthetic data only; R runs in a temporary directory with --vanilla.
"""
from tests import _paths
import json
import os
import subprocess
import zlib

import numpy as np
import pandas as pd
import pytest

from sctidy._vendor import edger
from sctidy._vendor.expression_filter import filter_by_expr
from sctidy._vendor.limma.utils import p_adjust
from sctidy._vendor.tmm import tmm_normalization

RSCRIPT = _paths.RSCRIPT
HAS_R = os.path.exists(RSCRIPT)
needs_r = pytest.mark.skipif(not HAS_R, reason=f'R reference Rscript missing: {RSCRIPT}')

# Tolerance for every compared quantity (relative, with a tiny absolute floor
# for values that are exactly zero in both implementations).
RTOL = 1e-6


def _counts(seed, n_genes, means_by_sample, size=4.0, zero_rows=0, low_rows=0, one_sided_rows=0):
    rng = np.random.default_rng(seed)
    n_lib = means_by_sample.shape[1]
    base = rng.gamma(0.6, 80.0, n_genes)
    mean = base[:, None] * means_by_sample[:n_genes]
    counts = rng.negative_binomial(size, size / (size + mean)).astype(float)
    row = 0
    if zero_rows:
        counts[row:row + zero_rows] = 0.0
        row += zero_rows
    if low_rows:
        counts[row:row + low_rows] = rng.poisson(0.3, (low_rows, n_lib))
        row += low_rows
    if one_sided_rows:
        # all zero in the first libraries: fitted values near zero there
        counts[row:row + one_sided_rows, : n_lib // 2] = 0.0
        row += one_sided_rows
    return counts


def _effects(n_genes, labels, changes, rng):
    eff = np.ones((n_genes, len(labels)))
    for level, (start, stop, fold) in changes.items():
        eff[start:stop, np.asarray(labels) == level] = fold
    lib = rng.uniform(0.7, 1.4, len(labels))
    return eff * lib[None, :]


def _scenario(name):
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    if name.startswith('two_group'):
        labels = ['a'] * 3 + ['b'] * 3
        design = np.column_stack([np.ones(6), [0, 0, 0, 1, 1, 1]])
        eff = _effects(500, labels, {'b': (20, 60, 3.0)}, rng)
        counts = _counts(11, 500, eff, zero_rows=6, low_rows=20, one_sided_rows=4)
        return counts, design, {'coef': 2}
    if name.startswith('three_group'):
        labels = ['a'] * 3 + ['b'] * 3 + ['c'] * 4
        lv = np.asarray(labels)
        design = np.column_stack([np.ones(10), lv == 'b', lv == 'c']).astype(float)
        eff = _effects(600, labels, {'b': (10, 50, 0.3), 'c': (40, 90, 2.5)}, rng)
        counts = _counts(23, 600, eff, zero_rows=5, low_rows=15, one_sided_rows=3)
        return counts, design, {'contrast': [0.0, -1.0, 1.0]}
    if name.startswith('paired'):
        subjects = np.repeat(np.arange(4), 2)
        cond = np.tile([0, 1], 4)
        design = np.column_stack([np.ones(8)] + [subjects == s for s in (1, 2, 3)] + [cond]).astype(float)
        eff = _effects(450, list(cond), {1: (0, 40, 2.2)}, rng)
        eff *= rng.uniform(0.6, 1.6, 4)[subjects][None, :]
        one_sided = 0 if name == 'paired_clean' else 3
        counts = _counts(37, 450, eff, zero_rows=4, low_rows=20, one_sided_rows=one_sided)
        return counts, design, {'coef': 5}
    raise KeyError(name)


SCENARIOS = {
    # name: (filter, robust, treat_lfc)
    'two_group': (True, False, 0.0),
    'two_group_robust': (True, True, 0.0),
    'two_group_raw': (False, False, 0.0),           # all-zero, low-count, one-sided rows kept
    'three_group_contrast': (True, False, 0.0),
    'three_group_contrast_robust': (False, True, 0.0),
    'paired': (True, False, 0.0),
    'paired_robust': (False, True, 0.0),
    'paired_clean': (True, False, 0.0),            # no gene with an all-zero block of libraries
    'two_group_treat': (True, False, 0.5),        # TREAT/upshot branch (lfc > 0)
    'paired_treat': (True, True, 0.5),
}


def _run_r(tmp_path, counts, design, test, filt, robust, lfc):
    np.savetxt(tmp_path / 'counts.csv', counts, delimiter=',', fmt='%.17g')
    np.savetxt(tmp_path / 'design.csv', design, delimiter=',', fmt='%.17g')
    if 'contrast' in test:
        call = f'glmQLFTest(fit, contrast=c({",".join(map(repr, test["contrast"]))}), lfc={lfc!r})'
    else:
        call = f'glmQLFTest(fit, coef={test["coef"]}, lfc={lfc!r})'
    (tmp_path / 'oracle.R').write_text(f'''suppressPackageStartupMessages({{library(edgeR); library(jsonlite)}})
stopifnot(packageVersion("edgeR") == "5.0.0")
counts <- unname(as.matrix(read.csv("counts.csv", header = FALSE)))
design <- unname(as.matrix(read.csv("design.csv", header = FALSE)))
y <- DGEList(counts)
keep <- rep(TRUE, nrow(y))
if ({str(filt).upper()}) keep <- filterByExpr(y, design)
y <- y[keep, , keep.lib.sizes = FALSE]
y <- normLibSizes(y)
fit <- glmQLFit(y, design, robust = {str(robust).upper()})
res <- {call}
f <- function(v) {{ v <- as.vector(v); ifelse(is.na(v), "NA", sprintf("%.17g", v)) }}
writeLines(toJSON(list(keep = keep, lib_size = f(y$samples$lib.size), norm_factors = f(y$samples$norm.factors),
  ave_log_cpm = f(fit$AveLogCPM), dispersion = f(fit$dispersion),
  average_ql_dispersion = f(fit$average.ql.dispersion), coefficients = f(fit$coefficients),
  unshrunk_coefficients = f(fit$unshrunk.coefficients), deviance = f(fit$deviance),
  fitted_values = f(fit$fitted.values), df_residual_adj = f(fit$df.residual.adj),
  deviance_adj = f(fit$deviance.adj), s2_post = f(fit$s2.post), s2_prior = f(fit$s2.prior),
  df_prior = f(fit$df.prior), logFC = f(res$table$logFC), logCPM = f(res$table$logCPM),
  F = f(res$table$F), PValue = f(res$table$PValue), FDR = f(p.adjust(res$table$PValue, "BH")),
  df_total = f(res$df.total))), "out.json")
''')
    env = {k: v for k, v in os.environ.items() if k != 'R_LIBS'}
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True,
                          text=True, env=env)
    assert proc.returncode == 0, proc.stderr[-3000:]
    out = json.loads((tmp_path / 'out.json').read_text())
    return {k: (np.asarray(v, dtype=bool) if k == 'keep' else
                np.array([np.nan if x == 'NA' else float(x) for x in v])) for k, v in out.items()}


def _run_py(counts, design, test, filt, robust, lfc):
    samples = [f's{i}' for i in range(counts.shape[1])]
    frame = pd.DataFrame(counts, columns=samples, index=[f'g{i}' for i in range(counts.shape[0])])
    keep = (filter_by_expr(frame, design=design).to_numpy() if filt
            else np.ones(counts.shape[0], dtype=bool))
    kept = frame.loc[keep]
    nf = tmm_normalization(kept, reference_sample=None)['norm_factors'].to_numpy()
    fit = edger.glm_ql_fit(kept.to_numpy(), design, lib_size=kept.to_numpy().sum(axis=0),
                           norm_factors=nf, robust=robust)
    if 'contrast' in test:
        res = edger.glm_ql_ftest(fit, contrast=np.asarray(test['contrast']), lfc=lfc)
    else:
        res = edger.glm_ql_ftest(fit, coef=test['coef'] - 1, lfc=lfc)
    tab = res['table']
    return {'keep': keep, 'lib_size': fit['lib_size'] / nf, 'norm_factors': nf,
            'ave_log_cpm': fit['ave_log_cpm'], 'dispersion': np.atleast_1d(fit['dispersion']),
            'average_ql_dispersion': np.atleast_1d(fit['average_ql_dispersion']),
            'coefficients': fit['coefficients'].ravel(order='F'),
            'unshrunk_coefficients': fit['unshrunk_coefficients'].ravel(order='F'),
            'deviance': fit['deviance'], 'fitted_values': fit['fitted_values'].ravel(order='F'),
            'df_residual_adj': fit['df_residual_adj'], 'deviance_adj': fit['deviance_adj'],
            's2_post': fit['s2_post'], 's2_prior': np.atleast_1d(fit['s2_prior']),
            'df_prior': np.atleast_1d(fit['df_prior']), 'logFC': tab['logFC'].to_numpy(),
            'logCPM': tab['logCPM'].to_numpy(), 'F': tab['F'].to_numpy(),
            'PValue': tab['PValue'].to_numpy(), 'FDR': p_adjust(tab['PValue'].to_numpy(), 'BH'),
            'df_total': np.atleast_1d(res['df_total'])}


QUANTITIES = ['norm_factors', 'ave_log_cpm', 'dispersion', 'average_ql_dispersion', 'coefficients',
              'unshrunk_coefficients', 'deviance', 'fitted_values', 'df_residual_adj',
              'deviance_adj', 's2_post', 's2_prior', 'df_prior', 'logFC', 'logCPM', 'F', 'PValue',
              'FDR', 'df_total']
# Absolute floor for elements that are numerically zero (coefficients of order
# 1e-16, F of order 1e-10 from deviance cancellation) or belong to genes whose
# fitted values tend to zero in a whole block of libraries: there the
# Levenberg iterations are ill-conditioned and rounding differences between
# the platform LAPACK used by R and this port are amplified to ~1e-8. P-values
# and FDR are compared on the relative scale only.
ATOL = {name: 1e-7 for name in QUANTITIES}
ATOL.update(PValue=0.0, FDR=0.0)


def _compare(got, want):
    """Return {quantity: (max relative diff over |R| >= 1e-6, max absolute diff)}
    and the quantities violating |diff| <= RTOL * |R| + ATOL."""
    assert got['keep'].tolist() == want['keep'].tolist()
    report, bad = {}, {}
    for name in QUANTITIES:
        w = want[name]
        g = np.broadcast_to(np.asarray(got[name], dtype=float), w.shape)
        assert np.array_equal(np.isnan(g), np.isnan(w)), name
        ok = ~np.isnan(w)
        diff = np.abs(g[ok] - w[ok])
        big = np.abs(w[ok]) >= 1e-6
        rel = float(np.max(diff[big] / np.abs(w[ok][big]))) if big.any() else 0.0
        report[name] = (rel, float(diff.max()) if diff.size else 0.0)
        if np.any(diff > RTOL * np.abs(w[ok]) + ATOL[name]):
            bad[name] = report[name]
    return report, bad


def _record(name, report):
    path = os.environ.get('SCTIDY_EDGER_ORACLE_REPORT')
    if path:
        with open(path, 'a') as handle:
            handle.write(json.dumps({'scenario': name, **report}) + '\n')


@needs_r
@pytest.mark.parametrize('name', list(SCENARIOS))
def test_glm_ql_pipeline_matches_edger(tmp_path, name):
    counts, design, test = _scenario(name)
    filt, robust, lfc = SCENARIOS[name]
    want = _run_r(tmp_path, counts, design, test, filt, robust, lfc)
    got = _run_py(counts, design, test, filt, robust, lfc)
    report, bad = _compare(got, want)
    _record(name, report)
    assert not bad, bad


# ---------------------------------------------------------------------------
# (b) public API: run_pseudobulk_de / run_pseudobulk_design_de, method='edger_qlf'
# ---------------------------------------------------------------------------
import anndata as ad  # noqa: E402

from sctidy.stats.differential_expression import run_pseudobulk_de  # noqa: E402
from sctidy.stats.pseudobulk_design import build_pseudobulk_design, run_pseudobulk_design_de  # noqa: E402

STATS = ['base_mean', 'log2_fold_change', 'lfc_se', 'stat', 'p_value', 'fdr']
API_TO_R = {'log2_fold_change': 'logFC', 'stat': 'F', 'p_value': 'PValue', 'fdr': 'FDR',
            'log_cpm': 'logCPM'}


def _pb(kind='independent', n_genes=300, seed=5):
    rng = np.random.default_rng(seed)
    if kind == 'paired':
        units = [f'd{i}' for i in range(5)] * 2
        cond = ['control'] * 5 + ['treated'] * 5
    elif kind == 'three':
        units = [f'd{i}' for i in range(12)]
        cond = ['A'] * 4 + ['B'] * 4 + ['C'] * 4
    else:
        units = [f'd{i}' for i in range(8)]
        cond = ['control'] * 4 + ['treated'] * 4
    n = len(units)
    base = rng.gamma(0.7, 60.0, n_genes)
    mu = np.tile(base, (n, 1)) * rng.uniform(0.6, 1.5, n)[:, None]
    lv = np.asarray(cond)
    mu[lv == (lv[-1]), 5:30] *= 3.0
    if kind == 'three':
        mu[lv == 'B', 30:45] *= 0.4
    if kind == 'paired':
        mu *= np.tile(rng.uniform(0.5, 2.0, 5), 2)[:, None]
    values = rng.negative_binomial(5, 5 / (5 + mu)).astype(np.int64)
    values[:, :3] = 0                    # filtered out
    obs = pd.DataFrame({'group': 'T', 'sample_id': [f's{i}' for i in range(n)],
                        'condition': cond, 'donor': units,
                        'batch': (['a', 'b'] * n)[:n]}, index=[f'pb{i}' for i in range(n)])
    return ad.AnnData(values, obs=obs, var=pd.DataFrame(index=[f'g{i:03d}' for i in range(n_genes)]))


def _run_api(pb, **kwargs):
    args = dict(source='X', group='T', condition='condition', biological_unit='donor',
                reference='control', contrast='treated', method='edger_qlf')
    args.update(kwargs)
    return run_pseudobulk_de(pb, **args)


def _check_frame(result, pb):
    assert result.columns.tolist() == ['feature_id', *STATS, 'passed_filter', 'log_cpm']
    assert result['feature_id'].tolist() == pb.var_names.tolist()
    passed = result['passed_filter'].to_numpy(dtype=bool)
    assert not passed[:3].any() and passed.sum() > 50
    assert result.loc[~passed, STATS + ['log_cpm']].isna().all().all()
    assert result.loc[passed, ['base_mean', 'log2_fold_change', 'stat', 'p_value', 'fdr',
                               'log_cpm']].notna().all().all()
    assert result['lfc_se'].isna().all()
    np.testing.assert_allclose(result.loc[passed, 'fdr'],
                               p_adjust(result.loc[passed, 'p_value'].to_numpy(), 'BH'), rtol=0, atol=0)
    # base_mean: counts scaled by TMM effective library sizes relative to their geometric mean
    counts = np.asarray(pb.X, dtype=float)[:, passed]
    effective = counts.sum(axis=1) * np.array(list(result.attrs['norm_factors'].values()))
    scale = effective / np.exp(np.log(effective).mean())
    np.testing.assert_allclose(result.loc[passed, 'base_mean'], (counts / scale[:, None]).mean(axis=0),
                               rtol=1e-12)
    for key in ['method', 'backend', 'filtering', 'normalization', 'dispersion',
                'average_ql_dispersion', 'df_prior', 'robust', 'columns']:
        assert key in result.attrs
    assert result.attrs['method'] == 'edger_qlf'
    assert 'size_factors_fit_type' not in result.attrs


def _api_vs_r(tmp_path, result, pb, design, test, robust):
    counts = np.asarray(pb.X, dtype=float).T
    want = _run_r(tmp_path, counts, design, test, True, robust, 0.0)
    assert result['passed_filter'].tolist() == want['keep'].tolist()
    passed = want['keep']
    report = {}
    for col, rname in API_TO_R.items():
        got = result.loc[passed, col].to_numpy(dtype=float)
        diff = np.abs(got - want[rname])
        assert np.all(diff <= RTOL * np.abs(want[rname]) + ATOL.get(rname, 1e-7)), (col, diff.max())
        report[col] = float(np.max(diff / np.maximum(np.abs(want[rname]), 1e-300)))
    return report


@needs_r
@pytest.mark.parametrize('robust', [False, True])
def test_run_pseudobulk_de_edger_matches_r(tmp_path, robust):
    pb = _pb()
    before = pb.copy()
    result = _run_api(pb, robust=robust, categorical_covariates=['batch'])
    _check_frame(result, pb)
    assert result.attrs['robust'] is robust
    assert result.attrs['log2_fold_change'] == 'contrast/reference'
    design = pd.DataFrame(**result.attrs['design_matrix'])
    col = design.columns.get_loc('condition[treated]')
    report = _api_vs_r(tmp_path, result, pb, design.to_numpy(dtype=float), {'coef': col + 1}, robust)
    _record(f'api_independent_robust={robust}', {k: (v, 0.0) for k, v in report.items()})
    # never mutates the input
    assert np.array_equal(pb.X, before.X) and pb.obs.equals(before.obs)


@needs_r
def test_run_pseudobulk_de_edger_paired_matches_r(tmp_path):
    pb = _pb('paired')
    result = _run_api(pb, design_mode='subject_fixed_effect')
    _check_frame(result, pb)
    design = pd.DataFrame(**result.attrs['design_matrix'])
    col = design.columns.get_loc('condition[treated]')
    _api_vs_r(tmp_path, result, pb, design.to_numpy(dtype=float), {'coef': col + 1}, False)
    assert result.attrs['n_pairs'] == 5


@needs_r
def test_run_pseudobulk_design_de_edger_contrast_matches_r(tmp_path):
    pb = _pb('three')
    built = build_pseudobulk_design(pb.obs, condition='condition', biological_unit='donor',
                                    design_mode='independent',
                                    categorical_references={'condition': 'A'})
    design = built['design_matrix']
    level = dict(zip(built['column_mapping']['level'], built['column_mapping']['column']))
    contrast = pd.Series({c: 0.0 for c in design.columns})
    contrast[level['C']] = 1.0
    contrast[level['B']] = -1.0
    result = run_pseudobulk_design_de(pb, source='X', group='T', condition='condition',
                                      biological_unit='donor', design_mode='independent',
                                      design=design, contrast=contrast, method='edger_qlf',
                                      robust=True)
    _check_frame(result, pb)
    assert result.attrs['contrast'] == contrast.to_dict()
    assert result.attrs['residual_df'] == 12 - design.shape[1]
    x = design.loc[pb.obs['sample_id']].to_numpy(dtype=float)
    _api_vs_r(tmp_path, result, pb, x,
              {'contrast': contrast.reindex(design.columns).tolist()}, True)


def test_unit_contrast_equals_coefficient_test():
    """A unit contrast in the design API equals the coefficient test of the simple API."""
    pb = _pb()
    simple = _run_api(pb)
    # EdgeR uses the design-based filter, irrespective of the DESeq2 threshold.
    pd.testing.assert_frame_equal(simple, _run_api(pb, min_samples=pb.n_obs + 1), check_exact=True)
    design = pd.DataFrame(**simple.attrs['design_matrix'])
    design.index = pb.obs['sample_id'].to_numpy()
    contrast = pd.Series({c: float(c == 'condition[treated]') for c in design.columns})
    general = run_pseudobulk_design_de(pb, source='X', group='T', condition='condition',
                                       biological_unit='donor', design_mode='independent',
                                       design=design, contrast=contrast, method='edger_qlf',
                                       min_samples=pb.n_obs + 1)
    pd.testing.assert_frame_equal(simple[STATS + ['passed_filter', 'log_cpm']],
                                  general[STATS + ['passed_filter', 'log_cpm']], check_exact=True)


def test_edger_option_validation():
    pb = _pb()
    for kwargs in [dict(method='edger'), dict(method=None), dict(method='edger_qlf', robust=1),
                   dict(method='deseq2', robust=True), dict(method='edger_qlf', robust='yes')]:
        with pytest.raises(ValueError):
            _run_api(pb, **kwargs)
    design = build_pseudobulk_design(pb.obs, condition='condition', biological_unit='donor',
                                     design_mode='independent',
                                     categorical_references={'condition': 'control'})['design_matrix']
    contrast = pd.Series({c: float(c == 'condition[treated]') for c in design.columns})
    with pytest.raises(ValueError):
        run_pseudobulk_design_de(pb, source='X', group='T', condition='condition',
                                 biological_unit='donor', design_mode='independent',
                                 design=design, contrast=contrast, robust=True)
    zero = pb.copy()
    zero.X[:] = 0
    zero.X[:, 0] = 1
    with pytest.raises(ValueError, match='filtered out'):
        _run_api(zero)


def test_filter_by_expr_design_rule():
    """filterByExpr(design=): required sample support is 1/max(hat(design))."""
    from sctidy._vendor.expression_filter import design_min_sample_size
    group = np.array(['a'] * 3 + ['b'] * 5)
    design = np.column_stack([np.ones(8), group == 'b']).astype(float)
    assert design_min_sample_size(design) == pytest.approx(3.0, rel=1e-12)
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(rng.poisson(8, (40, 8)).astype(float),
                         index=[f'g{i}' for i in range(40)], columns=[f's{i}' for i in range(8)])
    by_group = filter_by_expr(frame, group=pd.Series(group, index=frame.columns))
    by_design = filter_by_expr(frame, design=design)
    pd.testing.assert_series_equal(by_group, by_design)
    with pytest.raises(ValueError, match='exactly one'):
        filter_by_expr(frame)
    with pytest.raises(ValueError, match='exactly one'):
        filter_by_expr(frame, group=group, design=design)


# ---------------------------------------------------------------------------
# (c) the default method='deseq2' path (native DESeq2 1.54.0 port) is unchanged
# ---------------------------------------------------------------------------
def test_default_method_is_deseq2_and_unchanged():
    pb = _pb(n_genes=60)
    args = dict(source='X', group='T', condition='condition', biological_unit='donor',
                reference='control', contrast='treated')
    default = run_pseudobulk_de(pb, **args)
    explicit = run_pseudobulk_de(pb, **args, method='deseq2')
    pd.testing.assert_frame_equal(default, explicit, check_exact=True)
    assert default.columns.tolist() == ['feature_id', *STATS, 'passed_filter']
    assert default.attrs['method'] == 'deseq2' and default.attrs['size_factors_fit_type'] == 'poscounts'
    assert default.attrs == explicit.attrs


def test_package_provenance_files():
    import hashlib
    import tomllib
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    pkg = root / 'sctidy' / '_vendor' / 'edger'
    assert edger.__version__ == '5.0.0'
    manifest = json.loads((pkg / 'SOURCE_MANIFEST.json').read_text())
    assert manifest['version'] == '5.0.0'
    assert manifest['source_tarball']['md5'] == '68c8bd0c9b7e7ae9a7b4b4aa2377c1c3'
    files = {p.name for p in pkg.iterdir() if p.is_file() and p.name != 'SOURCE_MANIFEST.json'}
    assert set(manifest['vendored_sha256']) == files
    for name, digest in manifest['vendored_sha256'].items():
        assert hashlib.sha256((pkg / name).read_bytes()).hexdigest() == digest, name
    assert 'Version 2, June 1991' in (pkg / 'LICENSE').read_text()
    config = tomllib.loads((root / 'pyproject.toml').read_text())
    assert config['tool']['setuptools']['package-data']['sctidy._vendor.edger'] == \
        ['LICENSE', 'NOTICE', '*.json']
