"""R oracle: sc_qc_filter.preview_qc_mad / filter_qc_mad / run_qc_report
and the sc_qc_plotting data behind the report plots vs the unchanged
r_scripts/run_qc_report.R on a synthetic Seurat object built in the reference R environment (R 4.6.2, Seurat 6.0.1)
(tmp only). split_by_ident's per-sample no-batch filter is covered by
test_split_by_ident_r_oracle.py; this file covers batch-wise MAD, exact
threshold boundaries, log10(x+1), missing values (zero-count cell, all-missing
batch), factor/character batch ordering, preview table, report summaries and
plot data/facet layout. Exact for strings/order/NA/logicals; floats rtol 1e-10.
"""
from tests import _paths
import json
import math
import os
import re
from pathlib import Path
import subprocess
import warnings

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sctidy.core.tidy_object import sctidy_object
from sctidy.qc.filtering import filter_qc_mad, preview_qc_mad, run_qc_report

RSCRIPT = _paths.RSCRIPT
R_SOURCE = _paths.r_script('run_qc_report.R')
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_SOURCE.exists()),
                                reason='reference R or r_scripts missing')

GENES = ['MT-CO1', 'MT-ND1', 'MT-ATP6', 'RPS3', 'RPL5', 'RPLP0', 'RPS27A', 'ACTB', 'CD3E',
         'LYZ', 'HBB', 'GAPDH']
GROUP_LEVELS = ['g3', 'g1', 'unused', 'g2']
NMADS = 1.7
W1 = NMADS * (1.4826 * 1.)        # R: nmads * mad(); log-scale unscaled MAD = 1
W3 = NMADS * (1.4826 * 3.)        # raw-scale unscaled MAD = 3
T_LOG = 2. + W1                   # log10(x+1) upper bound of the designed batches


def _log_boundary():
    """x with C log10(x + 1) == T_LOG exactly, chosen where the former
    log1p(x)/log(10) does not hit it; and the next x strictly above."""
    v0 = 10. ** T_LOG - 1.
    hits = [v0 + k * np.spacing(v0) for k in range(-3000, 3000)]
    hits = [v for v in hits if math.log10(v + 1.) == T_LOG]
    on = next(v for v in hits if np.log1p(v) / np.log(10.) != T_LOG)
    above = np.nextafter(max(hits), np.inf)
    assert math.log10(above + 1.) > T_LOG
    return float(on), float(above)


def _data(seed=20261122):
    rng = np.random.default_rng(seed)
    on, above = _log_boundary()
    base_log = [9., 9., 9., 99., 99., 99., 999., 999., 999.]       # log10(x+1) = 1, 2, 3
    base_score = [0., 0., 0., 3., 3., 3., -3., -3., -3.]
    rows = []
    for batch, hi_log, hi_score in (('S1', on, W3), ('S4', above, np.nextafter(W3, np.inf))):
        # Median 2 / 0 and unscaled MAD 1 / 3 are unchanged by the two added cells.
        for lg, sc in zip(base_log + [0., hi_log], base_score + [-W3, hi_score]):
            rows.append(dict(batch=batch, log_metric=lg, score=sc))
    for batch, n in (('S2', 25), ('S3', 8), ('s0', 10)):
        for _ in range(n):
            rows.append(dict(batch=batch, log_metric=float(rng.gamma(2., 50.)),
                             score=np.nan if batch == 'S3' else float(rng.normal(0, 2))))
    meta = pd.DataFrame(rows)
    n = len(meta)
    lam = rng.gamma(1.5, 3., len(GENES))
    scale = rng.uniform(.5, 1.5, n)
    counts = rng.poisson(lam[None, :] * scale[:, None]).astype(float)
    s2 = np.flatnonzero(meta.batch == 'S2')
    counts[s2[0]] = 0                                   # zero-count cell -> NA pct_mt
    counts[s2[1]] *= 20                                 # high-count outlier
    counts[s2[2], :3] += 60                             # high-MT outlier
    counts[np.flatnonzero(meta.batch == 's0')[0]] = 0
    counts[np.flatnonzero(meta.batch == 's0')[0], 7] = 1  # very low but nonzero
    meta.loc[s2[3], 'log_metric'] = np.nan
    meta.loc[s2[4], 'score'] = np.nan
    meta['celltype'] = rng.choice(['T', 'B', 'NK'], n)
    meta['group'] = rng.choice(['g1', 'g2', 'g3'], n)
    meta['neg'] = 1.
    meta.loc[0, 'neg'] = -1.
    meta['allna'] = np.nan
    meta['badbatch'] = 'x'
    meta.loc[5, 'badbatch'] = np.nan
    order = rng.permutation(n)                          # interleave batches
    meta, counts = meta.iloc[order].reset_index(drop=True), counts[order]
    meta.index = [f'AAC{i:03d}_{b}' for i, b in enumerate(meta.batch)]
    meta = meta.rename(columns={'batch': 'orig.ident'})
    return counts, meta


def _r(v):
    if v is None:
        return 'NULL'
    if isinstance(v, dict):                 # fixed_thresholds: list(metric = c(min, max)), None -> NA
        return 'list(' + ', '.join(f'{json.dumps(k)} = c(' + ', '.join(
            'NA_real_' if x is None else _r(x) for x in pair) + ')' for k, pair in v.items()) + ')'
    if isinstance(v, bool):
        return 'TRUE' if v else 'FALSE'
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (list, tuple)):
        if not v:
            return 'character(0)'
        return 'c(' + ','.join(_r(x) for x in v) + ')'
    if isinstance(v, float) and np.isnan(v):
        return 'NA_real_'
    if isinstance(v, float) and np.isinf(v):
        return 'Inf' if v > 0 else '-Inf'
    return repr(v)


_R_ARGS = {'n_mads': 'nmads'}      # scTidy argument -> R reference script argument


def _call(fn, kw):
    return f'{fn}(s, ' + ', '.join(f'{_R_ARGS.get(k, k)} = {_r(v)}' for k, v in kw.items()) + ')'


DESIGN = dict(qc_columns=['log_metric', 'score', 'pct_mt'], batch_column='orig.ident', n_mads=NMADS,
              directions=['higher', 'both', 'higher'], log_columns=['log_metric'])
FILTER = {
    'design_batch': DESIGN,
    'nobatch_scalar': dict(qc_columns=['nCount_RNA', 'pct_rb', 'score'], batch_column=None, n_mads=3,
                           directions=['both'], log_columns=[]),
    'defaults_batch': dict(batch_column='orig.ident', n_mads=2),
    'factor_batch': dict(batch_column='group', n_mads=1.5, directions=['lower', 'both', 'higher'],
                         log_columns=['nCount_RNA']),
    # Inclusive raw-scale bounds: score -3/3 and log_metric 999 sit exactly on a bound.
    'fixed_batch': dict(batch_column='orig.ident',
                        fixed_thresholds={'score': (-3., 3.), 'log_metric': (None, 999.)}),
    'fixed_nobatch': dict(batch_column=None, n_mads=-1,     # n_mads unused with fixed thresholds
                          fixed_thresholds={'nFeature_RNA': (5, None), 'pct_mt': (float('nan'), 30.)}),
}
PREVIEW = {
    'design_batch': DESIGN,
    'preview_nobatch': dict(batch_column=None, n_mads=2.5),
    'preview_factor': dict(qc_columns=['score', 'nFeature_RNA'], batch_column='group', n_mads=1.2,
                           directions=['lower'], log_columns=['nFeature_RNA']),
}
REPORT = {
    'report_design': dict(DESIGN, sample_name='SYN'),
    'report_default_facet': dict(facet_column='celltype'),
    'report_nobatch': dict(batch_column=None, n_mads=2),
    'report_factor': dict(batch_column='group', n_mads=2.5, scatter_x='nCount_RNA', scatter_y='pct_mt',
                          facet_column='celltype'),
    'report_fixed': dict(batch_column='orig.ident', facet_column='celltype',
                         fixed_thresholds={'score': (-3., 3.), 'pct_mt': (None, 30.)}),
}
ERRORS = {
    'nmads_zero': ('filter_qc_mad', dict(n_mads=0)),
    'nmads_negative': ('filter_qc_mad', dict(n_mads=-1)),
    'nmads_na': ('filter_qc_mad', dict(n_mads=float('nan'))),
    'nmads_inf': ('filter_qc_mad', dict(n_mads=float('inf'))),
    'nmads_logical': ('filter_qc_mad', dict(n_mads=True)),
    'nmads_vector': ('filter_qc_mad', dict(n_mads=[1, 2])),
    'bad_direction': ('filter_qc_mad', dict(directions=['both', 'up', 'higher'])),
    'direction_length': ('filter_qc_mad', dict(directions=['both', 'both'])),
    'log_not_in_qc': ('filter_qc_mad', dict(log_columns=['pct_rb'])),
    'duplicated_qc': ('filter_qc_mad', dict(qc_columns=['score', 'score'], directions=['both'],
                                               log_columns=[])),
    'missing_column': ('filter_qc_mad', dict(qc_columns=['nope'], directions=['both'], log_columns=[])),
    'non_numeric': ('filter_qc_mad', dict(qc_columns=['celltype'], directions=['both'], log_columns=[])),
    'log_le_minus_one': ('filter_qc_mad', dict(qc_columns=['neg'], directions=['both'],
                                                  log_columns=['neg'])),
    'batch_with_na': ('filter_qc_mad', dict(batch_column='badbatch')),
    'batch_missing': ('filter_qc_mad', dict(batch_column='nobatchcol')),
    'all_removed': ('filter_qc_mad', dict(qc_columns=['allna'], directions=['both'], log_columns=[])),
    'fixed_empty': ('filter_qc_mad', dict(fixed_thresholds={})),
    'fixed_both_na': ('filter_qc_mad', dict(fixed_thresholds={'score': (None, None)})),
    'fixed_min_gt_max': ('filter_qc_mad', dict(fixed_thresholds={'score': (3., -3.)})),
    'fixed_inf': ('filter_qc_mad', dict(fixed_thresholds={'score': (0., float('inf'))})),
    'fixed_length': ('filter_qc_mad', dict(fixed_thresholds={'score': [0.]})),
    'fixed_missing_column': ('filter_qc_mad', dict(fixed_thresholds={'nope': (0., 1.)})),
    'fixed_non_numeric': ('filter_qc_mad', dict(fixed_thresholds={'celltype': (0., 1.)})),
    'fixed_all_removed': ('filter_qc_mad', dict(fixed_thresholds={'score': (100., None)})),
    'preview_bad_nmads': ('preview_qc_mad', dict(n_mads=0)),
    'report_empty_sample': ('run_qc_report', dict(sample_name='', verbose=False)),
}

R_TEMPLATE = r'''suppressPackageStartupMessages({library(Seurat); library(Matrix); library(jsonlite); library(ggplot2)})
source("@SOURCE@")
t <- read.delim("m.tsv"); obs <- read.delim("obs.tsv", stringsAsFactors = FALSE, check.names = FALSE)
genes <- readLines("genes.txt")
mat <- sparseMatrix(i = t$i, j = t$j, x = t$x, dims = c(length(genes), nrow(obs)), dimnames = list(genes, obs$cell))
md <- data.frame(obs[-1], row.names = obs$cell, check.names = FALSE)
md$group <- factor(md$group, levels = readLines("levels.txt"))
s <- suppressWarnings(CreateSeuratObject(mat, meta.data = md[setdiff(names(md), "orig.ident")]))
s$orig.ident <- md$orig.ident
s[["pct_mt"]] <- PercentageFeatureSet(s, pattern = "^MT-")
s[["pct_rb"]] <- PercentageFeatureSet(s, pattern = "^RP[SL]")
num <- function(v) ifelse(is.na(v), "NA", ifelse(is.infinite(v), ifelse(v > 0, "Inf", "-Inf"), sprintf("%.17g", v)))
enc <- function(df) {
  if (is.null(df)) return(NULL)
  df <- as.data.frame(df, check.names = FALSE)
  list(columns = names(df), values = lapply(df, function(v) {
    if (is.factor(v)) v <- as.character(v)
    if (is.double(v)) num(v) else ifelse(is.na(v), "NA", as.character(v))
  }))
}
lay <- function(p) enc(ggplot_build(p)$layout$layout)
labs_of <- function(p) { l <- get_labs(p); lapply(l[c("title", "x", "y")], function(v) if (is.null(v)) "NULL" else as.character(v)) }
long_cols <- function(d) intersect(c("cell", "metric", "value", "is_outlier", "orig.ident", "group", ".plot_facet"), names(d))
preview_full <- function(qc, batch, nmads, dirs, logs) {
  prep <- prepare_qc(s, qc, batch, dirs, logs)
  b <- if (is.null(batch)) rep("all_cells", nrow(prep$qc_df)) else prep$qc_df[[batch]]
  out <- list()
  for (i in seq_along(qc)) for (bb in unique(b)) {
    v <- prep$qc_eval[[qc[i]]][b == bb]
    th <- if (any(!is.na(v))) suppressWarnings(compute_seurat_qc_outlier(v, nmads, prep$directions[i]))$thresholds else c(lower = NA, higher = NA)
    out[[length(out) + 1]] <- c(qc[i], as.character(bb), num(unname(th["lower"])), num(unname(th["higher"])))
  }
  out
}
# Overview: per top panel subtitle + dashed cutoff positions; scatter limits; first-scatter colour limits.
overview <- function(p) {
  top <- lapply(seq_len(length(p[[1]]$patches$plots) + 1L), function(i) p[[1]][[i]])
  list(subtitle = vapply(top, function(q) q$labels$subtitle, ""),
       title = vapply(top, function(q) q$labels$title, ""),
       vlines = lapply(top, function(q) num(sort(unlist(lapply(Filter(function(l) inherits(l$geom, "GeomVline"), q$layers),
                                                          function(l) l$data$xintercept %||% l$data$x))))),
       xlim = lapply(top, function(q) num(q$coordinates$limits$x %||% c(NA, NA))),
       scatter_x = num(p[[2]][[1]]$coordinates$limits$x %||% c(NA, NA)),
       scatter_y = num(p[[2]][[1]]$coordinates$limits$y %||% c(NA, NA)),
       n_scatter = length(p[[2]]$patches$plots) + 1L)
}
err <- function(expr) tryCatch({ suppressWarnings(suppressMessages(force(expr))); FALSE }, error = function(e) TRUE)
res <- list(meta = enc(s@meta.data[c("nCount_RNA", "nFeature_RNA", "pct_mt", "pct_rb")]), filter = list(),
            filter_object = NULL, preview = list(), report = list(), errors = list())
@BODY@
writeLines(toJSON(res, auto_unbox = FALSE, null = "null", digits = NA), "out.json")
'''


def _r_body():
    lines = []
    for name, kw in FILTER.items():
        lines.append(f'r <- suppressWarnings(suppressMessages({_call("filter_qc_mad", kw)}))')
        lines.append(f'res$filter[["{name}"]] <- list(qc_table = enc(r$qc_table), outlier_cells = as.character(r$outlier_cells), '
                     'kept = as.character(colnames(r$obj_filtered)), thresholds = enc(r$thresholds))')
    lines.append('o <- suppressWarnings(suppressMessages(' +
                 _call('filter_qc_mad', dict(DESIGN, return_table=False)) + '))')
    lines.append('res$filter_object <- list(class = class(o)[1], kept = as.character(colnames(o)))')
    for name, kw in PREVIEW.items():
        args = {k: kw.get(k, d) for k, d in (('qc_columns', ['nFeature_RNA', 'nCount_RNA', 'pct_mt']),
                                               ('batch_column', 'orig.ident'), ('n_mads', 4),
                                               ('directions', ['both', 'both', 'higher']),
                                               ('log_columns', ['nFeature_RNA', 'nCount_RNA']))}
        lines.append(f'txt <- capture.output(suppressWarnings({_call("preview_qc_mad", kw)}))')
        lines.append(f'res$preview[["{name}"]] <- list(text = txt, full = preview_full('
                     f'{_r(args["qc_columns"])}, {_r(args["batch_column"])}, {_r(args["n_mads"])}, '
                     f'{_r(args["directions"])}, {_r(args["log_columns"])}))')
    for name, kw in REPORT.items():
        lines.append(f'r <- suppressWarnings(suppressMessages({_call("run_qc_report", dict(kw, verbose=False))}))')
        lines.append(f'''x <- {_r(kw.get("scatter_x", "nCount_RNA"))}; y <- {_r(kw.get("scatter_y", "nFeature_RNA"))}
sc_cols <- intersect(c("cell", x, y, "is_outlier", ".plot_facet"), names(r$plots$scatter[[1]]$data))
res$report[["{name}"]] <- list(sample_name = r$sample_name,
  params = lapply(r$params, function(v) if (is.null(v)) "NULL" else if (is.list(v)) lapply(v, num) else if (is.double(v)) num(v) else as.character(v)),
  qc_table = enc(r$qc_table), outlier_cells = as.character(r$outlier_cells), kept = as.character(colnames(r$obj_filtered)),
  summary_table = enc(r$summary_table), metric_summary_table = enc(r$metric_summary_table),
  batch_summary_table = enc(r$batch_summary_table),
  scatter_before = enc(r$plots$scatter[[1]]$data[sc_cols]), scatter_after = enc(r$plots$scatter[[2]]$data[sc_cols]),
  scatter_layout = lay(r$plots$scatter[[1]]), scatter_labs = labs_of(r$plots$scatter[[1]]),
  violin = enc(r$plots$violin$data[long_cols(r$plots$violin$data)]), violin_layout = lay(r$plots$violin),
  violin_labs = labs_of(r$plots$violin),
  density = enc(r$plots$density$data[long_cols(r$plots$density$data)]), density_layout = lay(r$plots$density),
  density_labs = labs_of(r$plots$density), thresholds = enc(r$thresholds),
  overview_before = overview(r$plots$overview_before), overview_after = overview(r$plots$overview_after))''')
    for name, (fn, kw) in ERRORS.items():
        lines.append(f'res$errors[["{name}"]] <- err({_call(fn, kw)})')
    return '\n'.join(lines)


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('seurat_qc_report_oracle')
    counts, meta = _data()
    m = sp.coo_matrix(counts.T)
    pd.DataFrame({'i': m.row + 1, 'j': m.col + 1, 'x': m.data}).to_csv(tmp / 'm.tsv', sep='\t', index=False)
    meta.rename_axis('cell').reset_index().to_csv(tmp / 'obs.tsv', sep='\t', index=False,
                                                   float_format='%.17g', na_rep='NA')
    (tmp / 'genes.txt').write_text('\n'.join(GENES) + '\n')
    (tmp / 'levels.txt').write_text('\n'.join(GROUP_LEVELS) + '\n')
    script = R_TEMPLATE.replace('@SOURCE@', str(R_SOURCE)).replace('@BODY@', _r_body())
    (tmp / 'oracle.R').write_text(script)
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-4000:]
    want = json.loads((tmp / 'out.json').read_text())
    obs = meta.rename(columns=R_COLS)                  # scTidy sample column
    rmeta = want['meta']['values']
    obs['nCount_RNA'] = counts.sum(1)
    obs['nFeature_RNA'] = (counts > 0).sum(1).astype(np.int64)
    np.testing.assert_array_equal(obs['nCount_RNA'], [float(v) for v in rmeta['nCount_RNA']])
    np.testing.assert_array_equal(obs['nFeature_RNA'], [int(v) for v in rmeta['nFeature_RNA']])
    for col in ('pct_mt', 'pct_rb'):                    # identical inputs: take R's PercentageFeatureSet
        obs[col] = [np.nan if v == 'NA' else float(v) for v in rmeta[col]]
    obs['group'] = pd.Categorical(obs['group'], categories=GROUP_LEVELS)
    a = ad.AnnData(sp.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=GENES))
    return a, want


# R (Seurat) names -> scTidy names, applied on the comparison side.
R_COLS = {'cell': 'cell_id', 'orig.ident': 'sample_id'}


def _py_kw(kw):
    kw = dict(kw)
    if 'batch_column' in kw:
        kw['batch_column'] = R_COLS.get(kw['batch_column'], kw['batch_column'])
    return kw


def _from_r(want):
    columns = [R_COLS.get(c, c) for c in want['columns']]
    values = {R_COLS.get(c, c): v for c, v in want['values'].items()}
    return {'columns': columns, 'values': values}


def _values(series):
    return ['NA' if pd.isna(v) else str(v) for v in series.astype(object)]


def _check_frame(got, want, label):
    assert want is not None, label
    want = _from_r(want)
    assert list(got.columns) == want['columns'], label
    for col in want['columns']:
        exp, ser = want['values'][col], got[col]
        assert len(ser) == len(exp), f'{label}.{col}'
        if pd.api.types.is_bool_dtype(ser.dtype):
            assert [str(bool(v)).upper() for v in ser] == exp, f'{label}.{col}'
        elif pd.api.types.is_integer_dtype(ser.dtype):
            assert [float(v) for v in ser] == [float(v) for v in exp], f'{label}.{col}'
        elif pd.api.types.is_float_dtype(ser.dtype):
            e = np.array([np.nan if v == 'NA' else float(v) for v in exp])
            np.testing.assert_allclose(ser.to_numpy(float), e, rtol=1e-10, atol=0, equal_nan=True,
                                       err_msg=f'{label}.{col}')
            np.testing.assert_array_equal(np.isnan(ser.to_numpy(float)), np.isnan(e))
        else:
            assert _values(ser) == exp, f'{label}.{col}'


def _limits(coord, axis):
    lim = getattr(coord, 'limits', None)
    v = getattr(lim, axis, None) if lim is not None else None
    return [np.nan, np.nan] if v is None else [float(x) for x in v]


def _num(values):
    return np.array([np.nan if v == 'NA' else float(v) for v in values], dtype=float)


SQRT_AXIS = ('pct_mt',)      # scTidy: square-root scatter axis and cut distribution range (display only)


def _sqrt_axis(values, column):
    """R raw-scale positions of a SQRT_AXIS column moved to the square-root display scale."""
    v = _num(values)
    if column not in SQRT_AXIS:
        return v
    with np.errstate(invalid='ignore'):
        return np.sqrt(v)


def _check_overview(fig, want, label, scatter=('nCount_RNA', 'nFeature_RNA'), logged=(), cut=None):
    """plot_qc_overview vs R: distribution-panel titles, subtitles (cutoffs and
    outside counts), dashed cutoff positions and shared axis limits, and the
    first scatter's limits. scTidy draws the distributions on the raw scale, so
    R positions of ``logged`` columns (R log10(x + 1) axis) are moved back to
    raw units; the cut x range of SQRT_AXIS and long-tailed columns is
    scTidy-only (checked in test_qc_overview_per_sample and
    test_qc_long_tail_axes; here it must lie within R's range, and an after
    figure keeps the range ``cut`` of its before figure). Scatter positions of
    SQRT_AXIS columns are compared on the square-root scale. Returns the cut
    ranges {column: (min, max)}."""
    from plotnine import geom_vline
    from plotnine import ggplot
    panels = [fig] if isinstance(fig, ggplot) else [fig[i] for i in range(len(fig))]
    n = len(want['title'])
    top, bottom = panels[:n], panels[n:]
    assert [p.labels.title for p in top] == [f'{t} (raw scale)' for t in want['title']], label
    assert [p.labels.subtitle for p in top] == want['subtitle'], label

    def raw(values, column):
        v = _num(values)
        return 10. ** v - 1. if column in logged else v

    found = {}
    for p, column, vl, xl in zip(top, want['title'], want['vlines'], want['xlim']):
        got = sorted(float(v) for l in p.layers if isinstance(l.geom, geom_vline)
                     for v in l.geom.data['x'])
        np.testing.assert_allclose(got, raw(vl, column), rtol=1e-9, atol=0, err_msg=label)
        if column in SQRT_AXIS:
            continue
        if cut is not None and column in cut:
            assert _limits(p.coordinates, 'x') == cut[column], label
            continue
        if (p.labels.x or '').startswith(f'{column} (axis cut at '):
            r_hi = raw(xl, column)[1]
            assert np.isnan(r_hi) or _limits(p.coordinates, 'x')[1] < r_hi * (1 + 1e-9), label
            found[column] = _limits(p.coordinates, 'x')
            continue
        np.testing.assert_allclose(_limits(p.coordinates, 'x'), raw(xl, column),
                                   rtol=1e-9, atol=0, equal_nan=True, err_msg=label)
    assert len(bottom) == want['n_scatter'][0], label
    first = bottom[0]
    np.testing.assert_allclose(_limits(first.coordinates, 'x'), _sqrt_axis(want['scatter_x'], scatter[0]),
                               rtol=1e-12, equal_nan=True, err_msg=label)
    np.testing.assert_allclose(_limits(first.coordinates, 'y'), _sqrt_axis(want['scatter_y'], scatter[1]),
                               rtol=1e-12, equal_nan=True, err_msg=label)
    return found


def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*args, **kw)


def test_boundary_design_is_discriminating():
    """Cells sit exactly on R's bounds; the former arithmetic would move them."""
    on, _ = _log_boundary()
    assert math.log10(on + 1.) == T_LOG and np.log1p(on) / np.log(10.) != T_LOG
    assert np.log1p(999.) / np.log(10.) != 3.                       # former MAD input changes too
    assert (NMADS * 1.4826) * 3. != W3                              # former multiplication order


@pytest.mark.parametrize('name', list(FILTER))
def test_filter_seurat_qc_matches_r(oracle, name):
    a, want = oracle
    before = a.obs.copy(deep=True)
    got = _quiet(filter_qc_mad, a, **_py_kw(FILTER[name]))
    w = want['filter'][name]
    assert list(got) == ['obj_filtered', 'qc_table', 'outlier_cells', 'thresholds']
    _check_frame(got['qc_table'], w['qc_table'], name)
    _check_frame(got['thresholds'], w['thresholds'], name + '.thresholds')
    assert got['outlier_cells'] == w['outlier_cells']
    assert 0 < len(w['outlier_cells']) < a.n_obs                   # non-trivial decision
    assert got['obj_filtered'].obs_names.tolist() == w['kept']
    assert got['obj_filtered'].n_vars == a.n_vars
    pd.testing.assert_frame_equal(a.obs, before)                   # input untouched
    if name == 'design_batch':
        t = got['qc_table'].set_index('cell_id')
        s1 = t[t['sample_id'] == 'S1']
        s4 = t[t['sample_id'] == 'S4']
        # exact bounds kept (S1), one ulp beyond removed (S4); S3 score all NA -> removed.
        assert not s1['outlier_log_metric'].any() and not s1['outlier_score'].any()
        assert s4['outlier_log_metric'].sum() == 1 and s4['outlier_score'].sum() == 1
        assert t.loc[t['sample_id'] == 'S3', 'outlier_score'].all()
        assert t.loc[t['sample_id'] == 'S3', 'missing_score'].all()


def test_filter_seurat_qc_object_only_and_inplace(oracle):
    a, want = oracle
    obj = _quiet(filter_qc_mad, a, **_py_kw(DESIGN), return_table=False)
    assert isinstance(obj, sctidy_object)
    assert obj.obs_names.tolist() == want['filter_object']['kept']
    b = a.copy()
    same = _quiet(filter_qc_mad, b, **_py_kw(DESIGN), return_table=False, inplace=True)
    assert same.adata is b and b.obs_names.tolist() == want['filter_object']['kept']


def _preview_rows(text):
    rows = []
    for line in text:
        if line.count(' | ') == 3 and not line.startswith('Batch') and '指标' not in line:
            batch, stats, thresholds, missing = line.split(' | ')
            pairs = re.findall(r'(\S+)\(\s*(\d+)\)', thresholds)
            rows.append((batch.strip(), stats.split(), pairs or thresholds.split(), missing.strip()))
    return rows


def _shown(value):
    if pd.isna(value):
        return 'NA'
    if np.isinf(value):
        return '-Inf' if value < 0 else 'Inf'
    return '%.3g' % value


@pytest.mark.parametrize('name', list(PREVIEW))
def test_preview_seurat_qc_matches_r(oracle, name):
    a, want = oracle
    got = _quiet(preview_qc_mad, a, **_py_kw(PREVIEW[name]))
    w = want['preview'][name]
    printed = _preview_rows(w['text'])
    assert len(printed) == len(got) == len(w['full'])
    for row, (batch, stats, thresholds, missing), full in zip(got.itertuples(index=False), printed, w['full']):
        assert [row.metric, str(row.batch)] == full[:2]
        assert str(row.batch) == batch
        assert int(missing) == row.missing
        if pd.isna(row.lower_n):
            assert stats == ['NA'] * 4 and thresholds == ['NA', 'NA'] and full[2:] == ['NA', 'NA']
            continue
        assert ['%.3g' % v for v in (row.min, row.median, row.mean, row.max)] == stats
        assert thresholds == [(_shown(row.lower), str(row.lower_n)), (_shown(row.upper), str(row.upper_n))]
        np.testing.assert_allclose([row.eval_lower, row.eval_upper], [float(v) for v in full[2:]],
                                   rtol=1e-10, atol=0)
    if name == 'design_batch':
        assert got.batch.drop_duplicates().tolist() == list(pd.unique(a.obs['sample_id']))
        s3 = got[(got.metric == 'score') & (got.batch == 'S3')].iloc[0]
        assert pd.isna(s3.lower_n) and s3.missing == 8


def _r_long(want, metrics):
    """R pivot_longer is cell-major; Python melt is metric-major (same rows per
    metric, same cell order). Reorder R rows metric-major for the comparison."""
    frame = pd.DataFrame(want['values'])[want['columns']].rename(columns=R_COLS)
    return frame.iloc[np.argsort([metrics.index(m) for m in frame.metric], kind='stable')].reset_index(drop=True)


def _facet_values(layout, columns):
    return [tuple(str(v) for v in row) for row in layout[columns].itertuples(index=False)]


def _r_facets(layout):
    frame = pd.DataFrame(layout['values'])[layout['columns']]
    keep = [c for c in frame if c not in ('PANEL', 'ROW', 'COL', 'SCALE_X', 'SCALE_Y', 'COORD')]
    return frame, keep


def _py_layout(plot):
    plot.draw()
    plt.close('all')
    return plot.layout.layout


@pytest.mark.parametrize('name', list(REPORT))
def test_run_seurat_qc_report_matches_r(oracle, name):
    a, want = oracle
    kw = _py_kw(REPORT[name])
    before = a.obs.copy(deep=True)
    got = _quiet(run_qc_report, a, **kw)
    w = want['report'][name]
    assert list(got) == ['sample_name', 'params', 'obj_filtered', 'qc_table', 'outlier_cells', 'thresholds',
                         'summary_table', 'metric_summary_table', 'batch_summary_table', 'plots']
    assert got['sample_name'] == w['sample_name'][0]
    params = got['params']
    # min_diff (resolved pct_mt floor, scTidy addition; R has no min.diff) follows the R keys.
    assert list(params) == list(w['params']) + ['min_diff']
    assert params['min_diff'] == (None if w['params']['fixed_thresholds'] != ['NULL']
                                  else {'pct_mt': 1.} if 'pct_mt' in params['qc_cols'] else {})
    for key in ('qc_cols', 'directions', 'log_cols'):
        assert params[key] == w['params'][key], key
    assert (params['batch_col'] or 'NULL') == R_COLS.get(w['params']['batch_col'][0], w['params']['batch_col'][0])
    assert float(params['nmads']) == float(w['params']['nmads'][0])
    if w['params']['fixed_thresholds'] == ['NULL']:
        assert params['fixed_thresholds'] is None
    else:
        assert {k: ['NA' if b is None else '%.17g' % b for b in pair]
                for k, pair in params['fixed_thresholds'].items()} == w['params']['fixed_thresholds']
    _check_frame(got['qc_table'], w['qc_table'], name + '.qc_table')
    assert got['outlier_cells'] == w['outlier_cells']
    assert isinstance(got['obj_filtered'], sctidy_object)
    assert got['obj_filtered'].adata.obs_names.tolist() == w['kept']
    # R defect: inside tibble(), length(outlier_cells) sees the just-built
    # one-row column, so R's removed_fraction is always 1 / total_cells.
    # Python reports the intended outlier_cells / total_cells (cf. R batch summary).
    summary = got['summary_table']
    rs = w['summary_table']['values']
    assert float(rs['removed_fraction'][0]) == 1. / float(rs['total_cells'][0])
    assert summary.removed_fraction[0] == summary.outlier_cells[0] / summary.total_cells[0]
    # R names the summary column 'sample'; scTidy output tables use 'sample_id'.
    rs = {('sample_id' if k == 'sample' else k): v for k, v in rs.items()}
    _check_frame(summary.drop(columns='removed_fraction'),
                 {'columns': ['sample_id' if c == 'sample' else c for c in w['summary_table']['columns']
                              if c != 'removed_fraction'],
                  'values': rs}, name + '.summary')
    _check_frame(got['metric_summary_table'], w['metric_summary_table'], name + '.metric_summary')
    if w['batch_summary_table'] is None:
        assert got['batch_summary_table'] is None
    else:
        _check_frame(got['batch_summary_table'], w['batch_summary_table'], name + '.batch_summary')
    pd.testing.assert_frame_equal(a.obs, before)

    plots = got['plots']
    assert list(plots) == ['scatter', 'violin', 'density', 'before', 'after']
    _check_frame(got['thresholds'], w['thresholds'], name + '.thresholds')
    x, y = kw.get('scatter_x', 'nCount_RNA'), kw.get('scatter_y', 'nFeature_RNA')
    # The pooled overviews plots[stage]['all'] are R's overview_before/overview_after.
    # R draws log_cols, and nCount_*/nFeature_* also with fixed thresholds, on log10(x + 1).
    logged = set(got['params']['log_cols']) | {c for c in got['params']['qc_cols']
                                               if re.match(r'^n(Count|Feature)_', c)}
    cut = None
    for stage in ('before', 'after'):
        key = 'overview_' + stage
        cut = _check_overview(plots[stage]['all'], w[key], f'{name}.{key}', scatter=(x, y),
                              logged=logged, cut=cut)
    data = plots['scatter'].data
    for stage, key in (('Before filtering', 'scatter_before'), ('After filtering', 'scatter_after')):
        part = data[data._stage == stage].reset_index(drop=True)
        cols = ['cell_id', x, y, 'is_outlier'] + (['_plot_facet'] if 'facet_column' in kw else [])
        part = part[cols].rename(columns={'_plot_facet': '.plot_facet'})
        if stage == 'After filtering':
            part['is_outlier'] = part['is_outlier'].astype(bool)
        _check_frame(part, w[key], f'{name}.{key}')
    assert plots['scatter'].labels.x == w['scatter_labs']['x'][0]
    assert plots['scatter'].labels.y == w['scatter_labs']['y'][0]
    if 'facet_column' in kw:
        r_layout, facet_cols = _r_facets(w['scatter_layout'])
        py = _py_layout(plots['scatter'])
        py = py[py._stage == 'Before filtering']
        assert _facet_values(py, ['_plot_facet']) == _facet_values(r_layout, facet_cols)

    metrics = params['qc_cols']
    batch = params['batch_col']
    for kind in ('violin', 'density'):
        frame = plots[kind].data.copy()
        r_long = _r_long(w[kind], metrics)
        cols = ['cell_id', 'metric', 'value', '_outlier'] + ([batch] if batch else []) + \
            (['_plot_facet'] if 'facet_column' in kw else [])
        frame = frame[cols].rename(columns={'_outlier': 'is_outlier', '_plot_facet': '.plot_facet'})
        frame = frame[[c for c in r_long.columns]]
        # scTidy labels outliers True/False; R prints TRUE/FALSE.
        frame['is_outlier'] = frame['is_outlier'].astype(str).str.upper()
        _check_frame(frame.reset_index(drop=True), {'columns': list(r_long.columns),
                     'values': {c: r_long[c].tolist() for c in r_long}}, f'{name}.{kind}')
        labs = plots[kind].labels
        assert labs.title == w[f'{kind}_labs']['title'][0]
        assert (labs.y or 'NULL') == w[f'{kind}_labs']['y'][0]
        if batch is None and 'facet_column' not in kw and kind == 'violin':
            continue
        r_layout, facet_cols = _r_facets(w[f'{kind}_layout'])
        py = _py_layout(plots[kind])
        py_cols = [c for c in py.columns if c not in ('PANEL', 'ROW', 'COL', 'SCALE_X', 'SCALE_Y',
                                                      'AXIS_X', 'AXIS_Y')]
        assert len(py_cols) == len(facet_cols)
        assert _facet_values(py, py_cols) == _facet_values(r_layout, facet_cols), f'{name}.{kind}'
        assert _facet_values(py, ['ROW', 'COL']) == _facet_values(r_layout, ['ROW', 'COL']), f'{name}.{kind}'
    if batch == 'sample_id':                            # C-locale sort, not appearance order
        assert list(pd.unique(a.obs[batch])) != sorted(pd.unique(a.obs[batch]))


@pytest.mark.parametrize('name', list(ERRORS))
def test_r_errors_are_python_errors(oracle, name):
    a, want = oracle
    assert want['errors'][name] == [True], name
    fn, kw = ERRORS[name]
    func = {'filter_qc_mad': filter_qc_mad, 'preview_qc_mad': preview_qc_mad,
            'run_qc_report': run_qc_report}[fn]
    kw = {k: v for k, v in kw.items() if k != 'verbose'}
    with pytest.raises((ValueError, TypeError)):
        _quiet(func, a, **kw)
