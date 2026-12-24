"""R oracle: r_scripts/run_monocle_trajectory.R (sourced unchanged, reference R 4.6.2,
LC_ALL=C, synthetic fixed-seed data in tmp only) vs the Python Monocle
trajectory/plot/composition functions.

Covered (one R run per engine, module fixtures):
- run_monocle_trajectory(trajectory_method = "monocle2") == fit_monocle2_trajectory:
  HVGs, DE gene order, q values, ordering genes and summary, with monocle's
  diff_test_helper VGAM epsilon patched 0.1 -> 1e-12 (the Python fit is the
  converged one; the default epsilon gap, ~1e-9 in q here, is documented,
  not emulated). The ordering stage is proven exactly by feeding R's Z/Y/MST
  to order_monocle2_cells (pseudotime, State, root cell, branch points).
  DDRTree boundary: R stops after fewer updates than Python's default
  relative-objective rule; with max_iter capped at R's count (3 here) the
  whole Python run reproduces R (Z/Y up to per-axis sign, PT, State, root,
  branch points). Default runs therefore differ end to end.
- plot_monocle2_trajectory / plot_monocle_trajectory (monocle2): ggplot_build
  layer data vs built plotnine layers (x/y/xend/yend, colour, size, label,
  PANEL), facet layout, coord ranges, colour limits and axis labels for the
  stacked celltype layout, facet_grid, point_order + manual colours and the
  continuous pseudotime gradient; R error/warning text.
- compare_monocle2_composition_bin_sensitivity -> R-named result.
- plot_monocle2_pseudotime_composition_breakpoints: 14-column composition
  table, boundary table with marker columns, cell groups, trajectory and
  composition layers (markers, merged labels, dashed cuts, percent labels,
  reversed axis), automatic and replayed binning, R errors.
- map_umap_to_monocle3: R error order/messages and subsetting.
- plot_monocle3_trajectory / plot_monocle_trajectory (monocle3) on an injected
  UMAP + principal graph (monocle3 plot_cells): cell/underlayer points, graph,
  root/branch/leaf/principal-point labels, group labels, plasma pseudotime
  with Inf, manual colours, facet_wrap.

Tolerances: strings, order, NA and colours exact; floats rtol 1e-10.
Text sizes: ggplot mm * 72.27 / 25.4 = plotnine points. Shapes: R 19/1/21 =
plotnine 'o' with fill None / 'none' / colour.

Documented deviations (verified R behaviour, not copied; asserted below):
(a) stacked celltype panels: R maps every focal panel to the first palette
    colour (each panel's scale trains on one level; unnamed color_values
    likewise), Python keeps one colour per cell type across panels.
(b) plot_monocle3_trajectory(color_column = "pseudotime") without
    pseudotime: R's own check is dead code because monocle3::pseudotime()
    errors first; Python raises the wrapper's intended message.
Boundaries (not compared): seurat_object label source (no Seurat object in
Python; pass the labels in metadata), ggrepel/check_overlap/vjust draw-time
text placement, patchwork heights, monocle3 end-to-end run (UMAP/Leiden RNG).
"""
from tests import _paths
from tests._monocle2_dplyr_shim import MONOCLE2_DPLYR_SHIM
import copy
import json
import os
from pathlib import Path
import subprocess
import warnings

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import pytest

from sctidy.trajectory.monocle2_trajectory import order_monocle2_cells, fit_monocle2_trajectory
from sctidy.trajectory.monocle3_trajectory import map_umap_to_monocle3
from sctidy.trajectory.monocle_trajectory_plotting import (
    plot_monocle2_trajectory,
    plot_monocle3_trajectory,
    plot_monocle_trajectory,
    prepare_monocle_trajectory,
)
from sctidy.trajectory.pseudotime_composition_plotting import plot_monocle2_pseudotime_composition_breakpoints
from sctidy.trajectory.pseudotime_composition import (
    compare_pseudotime_composition_bin_sensitivity,
    select_pseudotime_composition_bins,
)
from sctidy.plotting._rplot_scales import r_hue_pal
from sctidy.plotting.palettes import sctidy_palette

RSCRIPT = _paths.RSCRIPT
SRC = _paths.r_script('run_monocle_trajectory.R')
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and SRC.exists()),
                                reason='reference R or r_scripts/run_monocle_trajectory.R missing')
_PT = 72.27 / 25.4
CANDIDATES = dict(bin_candidates=[4, 6, 8], min_cells_candidates=[8, 12])
STATE_COLOURS = ['#1B9E77', '#D95F02', '#7570B3', '#E7298A', '#66A61E', '#E6AB02', '#A6761D', '#666666', '#000000']
TYPE_COLOURS = ['#1B9E77', '#D95F02', '#7570B3']

R_COMMON = r'''
num <- function(v) { v <- as.vector(v); ifelse(is.na(v) & !is.nan(v), "NA", ifelse(is.nan(v), "NaN",
  ifelse(is.infinite(v), ifelse(v > 0, "Inf", "-Inf"), sprintf("%.17g", v)))) }
enc <- function(df) {
  df <- as.data.frame(df, check.names = FALSE, stringsAsFactors = FALSE)
  list(columns = names(df), values = lapply(df, function(v) {
    if (is.factor(v)) v <- as.character(v)
    if (is.list(v)) v <- vapply(v, function(x) paste(x, collapse = ";"), character(1))
    if (is.double(v)) num(v) else ifelse(is.na(v), "NA", as.character(v))
  }))
}
lab1 <- function(v) if (is.null(v)) "NULL" else if (length(v) == 1 && is.na(v)) "NA" else as.character(v)
lims <- function(b, aes) { sc <- b$plot$scales$get_scales(aes); if (is.null(sc)) "NULL" else {
  v <- sc$get_limits(); if (is.numeric(v)) num(v) else as.character(v) } }
build <- function(p) {
  b <- ggplot_build(p)
  keep <- c("x", "y", "xend", "yend", "xintercept", "colour", "fill", "size", "linewidth", "stroke",
            "shape", "linetype", "label", "PANEL")
  lay <- b$layout$layout
  l <- get_labs(p)
  list(layers = lapply(b$data, function(d) enc(d[intersect(keep, names(d))])),
       layout = enc(lay[setdiff(names(lay), c("SCALE_X", "SCALE_Y"))]),
       labs = sapply(c("x", "y", "colour", "title", "caption"), function(k) lab1(l[[k]]), simplify = FALSE),
       colour_limits = lims(b, "colour"),
       xrange = lapply(b$layout$panel_params, function(pp) num(pp$x.range)),
       yrange = lapply(b$layout$panel_params, function(pp) num(pp$y.range)),
       ylabels = lapply(b$layout$panel_params, function(pp) as.character(pp$y$get_labels())),
       xtrans = b$layout$panel_scales_x[[1]]$get_transformation()$name,
       legend = lab1(p$theme$legend.position))
}
stacked <- function(p) list(panels = lapply(seq_len(length(p)), function(i) build(p[[i]])))
err <- function(expr) tryCatch({ suppressWarnings(suppressMessages(force(expr))); "NO ERROR" },
                               error = function(e) conditionMessage(e))
warn_of <- function(expr) { w <- character(); withCallingHandlers(suppressMessages(force(expr)),
  warning = function(x) { w <<- c(w, conditionMessage(x)); invokeRestart("muffleWarning") }); w }
'''

R_MONOCLE2 = MONOCLE2_DPLYR_SHIM + r'''suppressPackageStartupMessages({library(monocle); library(jsonlite); library(ggplot2)})
api <- new.env(); suppressMessages(sys.source("@SRC@", envir = api))
@COMMON@
helper <- get("diff_test_helper", asNamespace("monocle"))
replace_epsilon <- function(expr) {
  if (is.call(expr)) {
    if (!is.null(names(expr)) && "epsilon" %in% names(expr) && identical(expr[["epsilon"]], 0.1)) expr[["epsilon"]] <- 1e-12
    for (i in seq_along(expr)[-1]) if (!is.null(expr[[i]])) expr[[i]] <- replace_epsilon(expr[[i]])
  }
  expr
}
tight <- helper; body(tight) <- replace_epsilon(body(helper))
assignInNamespace("diff_test_helper", tight, ns = "monocle")
x <- as.matrix(read.csv("counts.csv", row.names = 1, check.names = FALSE))
m <- read.csv("cells.csv", row.names = 1, stringsAsFactors = FALSE)
f <- data.frame(gene_short_name = rownames(x), row.names = rownames(x))
r <- suppressWarnings(suppressMessages(api$run_monocle_trajectory(
  list(counts = x, phenodata = m, featuredata = f), trajectory_method = "monocle2")))
cds <- r$cds; pd0 <- pData(cds)
stopifnot(identical(rownames(pd0), colnames(reducedDimS(cds))))
out <- list(run = list(
  ordering = r$ordering_genes, hvg = r$highly_variable_genes, de_genes = rownames(r$differential_test),
  de_q = num(r$differential_test$qval), summary = r$summary, names = names(r),
  Z = num(reducedDimS(cds)), cells = colnames(reducedDimS(cds)),
  Y = num(reducedDimK(cds)), Ynames = colnames(reducedDimK(cds)),
  mst = enc(igraph::as_data_frame(minSpanningTree(cds))[, 1:2]),
  pt = num(pd0$Pseudotime), state = as.character(pd0$State), state_levels = levels(pd0$State),
  celltype = pd0$celltype, batch = pd0$batch,
  root = cds@auxOrderingData$DDRTree$root_cell, bp = cds@auxOrderingData$DDRTree$branch_points))
q <- function(expr) suppressMessages(force(expr))
po <- rev(levels(droplevels(pd0$State)))
cv <- c(@STATE_COLOURS@)
tv <- c(@TYPE_COLOURS@)
out$state_point_order <- po
out$plots <- list(
  stacked_default = stacked(q(api$plot_monocle2_trajectory(cds, "celltype"))),
  facet_grid = build(q(api$plot_monocle2_trajectory(cds, "celltype", facet_by_color_column = FALSE,
    facet_column = "batch", color_order = c("C", "A", "B"), facet_order = c("b2", "b1")))),
  state_point_order = build(q(api$plot_monocle2_trajectory(cds, "State", point_order = po, color_values = cv))),
  pseudotime = build(q(api$plot_monocle2_trajectory(cds, "Pseudotime"))),
  stacked_named = stacked(suppressWarnings(q(api$plot_monocle2_trajectory(cds, "celltype", facet_column = "batch",
    facet_order = c("C", "A"), color_values = c(A = tv[1], B = tv[2], C = tv[3]))))),
  stacked_unnamed = stacked(q(api$plot_monocle2_trajectory(cds, "celltype", color_values = tv))),
  dispatch_state = build(q(api$plot_monocle_trajectory(cds, color_column = "State"))))
out$warnings <- list(stacked_facet = warn_of(api$plot_monocle2_trajectory(cds, "celltype", facet_column = "batch")))
out$errors <- list(
  point_order = err(api$plot_monocle2_trajectory(cds, "State", point_order = c(po[-1], "zz"))),
  color_missing = err(api$plot_monocle2_trajectory(cds, "nope")),
  facet_missing = err(api$plot_monocle2_trajectory(cds, "State", facet_column = "nope")),
  engine = err(api$plot_monocle_trajectory(list())))

bp_out <- function(b) list(names = names(b), composition = enc(b$composition_table),
  boundary = enc(b$boundary_table), cells = enc(b$cell_groups[, 1:3]),
  traj = build(b$trajectory_plot), comp = build(b$composition_plot))
bp <- function(...) suppressWarnings(q(api$plot_monocle2_pseudotime_composition_breakpoints(cds, ...)))
sel <- api$select_monocle2_composition_bins(cds = cds, bin_candidates = c(4L, 6L, 8L), min_cells_candidates = c(8L, 12L))
out$breakpoints <- list(
  auto = bp_out(bp(bin_candidates = c(4L, 6L, 8L), min_cells_candidates = c(8L, 12L))),
  styled = bp_out(bp(bin_candidates = c(4L, 6L, 8L), min_cells_candidates = c(8L, 12L), color_order = c("C", "B", "A"),
    color_values = tv, facet_column = "batch", marker_merge_distance = 0.25)),
  replay = bp_out(bp(binning = sel$binning, mark_boundary_cells = FALSE)))
out$breakpoint_errors <- list(
  both = err(bp(binning = sel$binning, bin_candidates = 4L)),
  stacked = err(bp(bin_candidates = c(4L, 6L, 8L), min_cells_candidates = c(8L, 12L), facet_by_color_column = TRUE)),
  unavailable = err(bp(bin_candidates = 4L, min_cells_candidates = 1000L)),
  state = err(bp(state_column = "nope")),
  facet = err(bp(facet_column = "nope")))
c1 <- api$compare_monocle2_composition_bin_sensitivity(metadata = pd0, bin_candidates = c(4L, 6L, 8L),
  min_cells_values = c(8L, 12L))
c2 <- api$compare_monocle2_composition_bin_sensitivity(metadata = pd0, bin_candidates = 4L, min_cells_values = 1000L)
out$compare <- list(names = names(c1), status = c1$status, available = c1$recommendation_available,
  interpretation = c1$interpretation,
  resolution = enc(c1$resolution_summary[, c("initial_bin_count", "min_cells_per_bin", "evaluation_status", "score", "selected")]),
  breakpoint_bins = c1$breakpoint_table$bin, type_rows = nrow(c1$type_location_summary),
  none_status = c2$status, none_available = c2$recommendation_available,
  none_rows = c(nrow(c2$breakpoint_table), nrow(c2$type_location_summary)),
  error_values = err(api$compare_monocle2_composition_bin_sensitivity(metadata = pd0, min_cells_values = 0)),
  error_fraction = err(api$compare_monocle2_composition_bin_sensitivity(metadata = pd0, min_cells_values = 1.5)))
writeLines(toJSON(out, auto_unbox = FALSE, null = "null", digits = NA), "out.json")
'''

R_MONOCLE3 = r'''suppressPackageStartupMessages({library(monocle3); library(jsonlite); library(ggplot2)})
api <- new.env(); suppressMessages(sys.source("@SRC@", envir = api))
@COMMON@
x <- as.matrix(read.csv("m3_counts.csv", row.names = 1, check.names = FALSE))
m <- read.csv("m3_cells.csv", row.names = 1, stringsAsFactors = FALSE)
cds <- suppressWarnings(new_cell_data_set(x, cell_metadata = m[c("celltype", "batch")],
  gene_metadata = data.frame(gene_short_name = rownames(x), row.names = rownames(x))))
out <- list(map_errors = list(
  flag = err(api$map_umap_to_monocle3(cds, "umap.csv", overwrite = NA)),
  file = err(api$map_umap_to_monocle3(cds, "missing.csv")),
  columns = err(api$map_umap_to_monocle3(cds, "badcols.csv")),
  disjoint = err(api$map_umap_to_monocle3(cds, "disjoint.csv"))))
mapped <- suppressMessages(api$map_umap_to_monocle3(cds, "umap.csv"))
out$map_errors$exists <- err(api$map_umap_to_monocle3(mapped, "umap.csv", overwrite = FALSE))
out$map <- list(cells = colnames(mapped), umap = num(SingleCellExperiment::reducedDims(mapped)$UMAP),
                reductions = names(SingleCellExperiment::reducedDims(mapped)))
out$no_pseudotime <- err(api$plot_monocle3_trajectory(mapped, "pseudotime"))
nodes <- read.csv("m3_nodes.csv", row.names = 1)
edges <- read.csv("m3_edges.csv", stringsAsFactors = FALSE)
mapped@principal_graph[["UMAP"]] <- igraph::graph_from_data_frame(edges, directed = FALSE,
  vertices = data.frame(name = rownames(nodes)))
dp <- t(as.matrix(nodes[, c("x", "y")])); colnames(dp) <- rownames(nodes)
pt <- setNames(m[colnames(mapped), "pseudotime"], colnames(mapped))
mapped@principal_graph_aux[["UMAP"]] <- list(dp_mst = dp, root_pr_nodes = c(@ROOTS@), pseudotime = pt)
q <- function(expr) suppressMessages(force(expr))
tv <- c(@TYPE_COLOURS@)
out$plots <- list(
  default = build(q(api$plot_monocle3_trajectory(mapped))),
  pseudotime = build(q(api$plot_monocle3_trajectory(mapped, "pseudotime", label_branch_points = TRUE,
    label_leaves = TRUE, point_size = 1.2, trajectory_graph_color = "steelblue", graph_label_size = 3))),
  styled = build(q(api$plot_monocle3_trajectory(mapped, "celltype", color_order = c("C", "A", "B"),
    color_values = tv, label_cell_groups = TRUE, facet_column = "batch", facet_n_columns = 1))),
  principal = build(q(api$plot_monocle3_trajectory(mapped, "batch", label_principal_points = TRUE,
    show_trajectory_graph = TRUE))),
  dispatch = build(q(api$plot_monocle_trajectory(mapped))))
out$warnings <- list(facet = warn_of(api$plot_monocle3_trajectory(mapped, facet_column = "nope")))
out$errors <- list(color = err(api$plot_monocle3_trajectory(mapped, "nope")))
writeLines(toJSON(out, auto_unbox = FALSE, null = "null", digits = NA), "out.json")
'''


def _rvec(values):
    return ', '.join(json.dumps(v) for v in values)


def _run_r(tmp, template, extra=None):
    script = (template.replace('@COMMON@', R_COMMON).replace('@SRC@', str(SRC))
              .replace('@STATE_COLOURS@', _rvec(STATE_COLOURS)).replace('@TYPE_COLOURS@', _rvec(TYPE_COLOURS)))
    for key, value in (extra or {}).items():
        script = script.replace(key, value)
    (tmp / 'oracle.R').write_text(script)
    env = dict(os.environ, LC_ALL='C', LANG='C')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp, capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads((tmp / 'out.json').read_text())


def _monocle2_data():
    rng = np.random.default_rng(7)
    n, g = 90, 160
    t = np.sort(rng.uniform(0, 1, n))
    branch = np.where(t < 0.3, 0, rng.integers(1, 3, n))
    ct = np.where(branch == 0, 'A', np.where(branch == 1, 'B', 'C')).astype(object)
    mu = np.empty((g, n))
    for i in range(g):
        kind, base = i % 4, rng.uniform(1, 6)
        mu[i] = (base * (0.2 + 3 * t) if kind == 0 else base * (0.3 + 8 * (branch == 1) * (t - 0.3)) if kind == 1
                 else base * (0.3 + 8 * (branch == 2) * (t - 0.3)) if kind == 2 else np.full(n, base))
    mu = np.clip(mu, 0.05, None)
    sf = rng.uniform(0.6, 1.6, n)
    counts = rng.negative_binomial(8, 8 / (8 + mu * sf)).astype(int)
    cells = [f'c{i:03d}' for i in range(n)]
    perm = rng.permutation(n)
    x = pd.DataFrame(counts[:, perm], index=[f'g{i:03d}' for i in range(g)], columns=[cells[j] for j in perm])
    meta = pd.DataFrame({'celltype': ct[perm], 'batch': rng.choice(['b1', 'b2'], n)}, index=x.columns)
    return x, meta


@pytest.fixture(scope='module')
def m2(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('monocle2_trajectory_oracle')
    x, meta = _monocle2_data()
    x.to_csv(tmp / 'counts.csv')
    meta.to_csv(tmp / 'cells.csv')
    want = _run_r(tmp, R_MONOCLE2)
    run = want['run']
    cells = run['cells']
    z = _floats(run['Z']).reshape((2, -1), order='F')
    y = _floats(run['Y']).reshape((2, -1), order='F')
    metadata = pd.DataFrame({
        'celltype': pd.Series(run['celltype'], dtype=object).to_numpy(), 'batch': run['batch'],
        'Pseudotime': _floats(run['pt']),
        'State': pd.Categorical(run['state'], categories=run['state_levels'])}, index=cells)
    nodes = pd.DataFrame({'x': y[0], 'y': y[1]}, index=run['Ynames'])
    mst = _frame(run['mst'])
    edges = pd.DataFrame({'source': mst['from'], 'target': mst['to']})
    prepared = prepare_monocle_trajectory(pd.DataFrame({'x': z[0], 'y': z[1]}, index=cells), metadata,
                                          nodes=nodes, edges=edges)
    return dict(want=want, counts=x, meta=meta, z=z, y=y, prepared=prepared, metadata=metadata, edges=edges)


def _monocle3_data():
    rng = np.random.default_rng(20261122)
    n, g = 60, 30
    cells = [f'm{i:02d}' for i in range(n)]
    counts = pd.DataFrame(rng.poisson(3, (g, n)), index=[f'gene{i:02d}' for i in range(g)], columns=cells)
    meta = pd.DataFrame({'celltype': rng.choice(['A', 'B', 'C'], n), 'batch': rng.choice(['b2', 'b1'], n),
                         'pseudotime': np.round(rng.uniform(0, 12, n), 3)}, index=cells)
    meta.iloc[7, meta.columns.get_loc('pseudotime')] = np.inf          # unreachable cell
    nodes = pd.DataFrame({'x': [0., 1, 2, 3, 2.5, 4, 2, 1.5], 'y': [0., .5, 1, 1.5, 2.5, 1, -1, -2]},
                         index=[f'Y_{i}' for i in range(1, 9)])
    edges = pd.DataFrame({'source': ['Y_1', 'Y_2', 'Y_3', 'Y_3', 'Y_4', 'Y_3', 'Y_7'],
                          'target': ['Y_2', 'Y_3', 'Y_4', 'Y_5', 'Y_6', 'Y_7', 'Y_8']})
    umap = pd.DataFrame({'cell_id': cells, 'UMAP_1': rng.normal(2, 1.2, n).round(6),
                         'UMAP_2': rng.normal(0.5, 1.2, n).round(6)})
    umap = pd.concat([umap.drop(index=[3, 11, 40, 41, 59]),
                      pd.DataFrame({'cell_id': ['x1', 'x2'], 'UMAP_1': [9., 8.], 'UMAP_2': [9., 8.]})])
    return counts, meta, nodes, edges, umap.sample(frac=1, random_state=3)


@pytest.fixture(scope='module')
def m3(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('monocle3_trajectory_oracle')
    counts, meta, nodes, edges, umap = _monocle3_data()
    counts.to_csv(tmp / 'm3_counts.csv')
    meta.to_csv(tmp / 'm3_cells.csv', float_format='%.17g')
    nodes.to_csv(tmp / 'm3_nodes.csv', float_format='%.17g')
    edges.to_csv(tmp / 'm3_edges.csv', index=False)
    umap.to_csv(tmp / 'umap.csv', index=False, float_format='%.17g')
    umap.rename(columns={'UMAP_1': 'U1'}).to_csv(tmp / 'badcols.csv', index=False)
    umap.assign(cell_id='z' + umap.cell_id).to_csv(tmp / 'disjoint.csv', index=False)
    roots = ['Y_6', 'Y_1']                                           # not vertex order
    want = _run_r(tmp, R_MONOCLE3, {'@ROOTS@': _rvec(roots)})
    adata = ad.AnnData(counts.T.to_numpy(float), obs=meta[['celltype', 'batch']].copy(),
                       var=pd.DataFrame(index=counts.index))
    return dict(want=want, tmp=tmp, adata=adata, meta=meta, nodes=nodes, edges=edges, roots=roots)


# ---------------------------------------------------------------- helpers
def _frame(enc):
    return pd.DataFrame({c: enc['values'][c] for c in enc['columns']}, columns=enc['columns'])


def _floats(values):
    out = []
    for v in values:
        out.append({'NA': np.nan, 'NaN': np.nan, 'Inf': np.inf, '-Inf': -np.inf}.get(v, None)
                   if v in ('NA', 'NaN', 'Inf', '-Inf') else float(v))
    return np.array(out, dtype=float)


def _close(got, exp, label):
    got = np.asarray(got, dtype=float)
    exp = _floats(exp) if not isinstance(exp, np.ndarray) else exp
    assert got.shape == exp.shape, (label, got.shape, exp.shape)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(exp), err_msg=label)
    np.testing.assert_allclose(got, exp, rtol=1e-10, atol=1e-14, equal_nan=True, err_msg=label)


R_NAMED = {'black': '#000000', 'white': '#FFFFFF', 'grey50': '#7F7F7F', 'grey85': '#D9D9D9', 'grey40': '#666666',
           'grey30': '#4D4D4D', 'grey20': '#333333', 'lightgray': '#D3D3D3', 'grey80': '#CCCCCC'}


def _colour(v):
    if v is None or (not isinstance(v, str) and pd.isna(v)) or v in ('NA', 'none'):
        return 'NA'
    v = R_NAMED.get(v.lower(), v.lower() if not v.startswith('#') else v)
    return matplotlib.colors.to_hex(v, keep_alpha=False).upper()


def _built(p):
    b = copy.deepcopy(p)
    b._build()
    return b


def _layer(b, i):
    return b.layers[i].data.reset_index(drop=True)


R_LINETYPE = {'1': 'solid', '2': 'dashed', 'solid': 'solid', 'dashed': 'dashed'}


def _check_layer(py, enc, label, *, text_size=False, skip=()):
    r = _frame(enc)
    assert len(py) == len(r), (label, len(py), len(r))
    if 'PANEL' in r and r.PANEL.nunique() > 1:
        # Faceted plotnine data is grouped by panel; draw order within each
        # panel is what is compared (stable sort keeps R's row order).
        py = py.iloc[np.argsort(py.PANEL.astype(int).to_numpy(), kind='stable')].reset_index(drop=True)
        r = r.iloc[np.argsort(r.PANEL.astype(int).to_numpy(), kind='stable')].reset_index(drop=True)
    for col in r.columns:
        if col in skip:
            continue
        name = f'{label}.{col}'
        if col in ('x', 'y', 'xend', 'yend', 'xintercept', 'stroke'):
            _close(py[col], r[col].tolist(), name)
        elif col == 'colour':
            assert [_colour(v) for v in py['color']] == [_colour(v) for v in r[col]], name
        elif col == 'fill':
            assert [_colour(v) for v in py['fill']] == [_colour(v) for v in r[col]], name
        elif col == 'size':
            _close(py['size'], _floats(r[col]) * (_PT if text_size else 1), name)
        elif col == 'linewidth':
            _close(py['size'], r[col].tolist(), name)
        elif col == 'shape':
            assert set(py['shape']) <= {'o'} and set(r[col]) <= {'19', '1', '21'}, name
            if 'fill' not in r.columns:
                continue
            open_ring = r[col] == '1'
            assert py['fill'][open_ring.to_numpy()].eq('none').all(), name
        elif col == 'linetype':
            assert py['linetype'].tolist() == [R_LINETYPE[v] for v in r[col]], name
        elif col == 'label':
            assert [str(v) for v in py['label']] == r[col].tolist(), name
        elif col == 'PANEL':
            assert [str(v) for v in py['PANEL']] == r[col].tolist(), name


def _shown(labels):
    # Out-of-range breaks: R keeps them as NA (formatted 'NA%'), plotnine as None; neither is drawn.
    return [str(v) for v in labels if v is not None and str(v) not in ('NA', 'NA%')]


def _check_ranges(b, w, label):
    for i, pp in enumerate(b.layout.panel_params):
        _close(pp.x.range, w['xrange'][i], f'{label}.xrange[{i}]')
        _close(pp.y.range, w['yrange'][i], f'{label}.yrange[{i}]')


def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*args, **kw)


def _message(fn, *args, **kw):
    try:
        _quiet(fn, *args, **kw)
    except (ValueError, TypeError) as exc:
        return str(exc)
    return 'NO ERROR'


# ---------------------------------------------------------------- monocle2 workflow
def test_monocle2_run_selection_summary_and_dispatch(m2):
    run = m2['want']['run']
    assert run['names'] == ['cds', 'differential_test', 'ordering_genes', 'highly_variable_genes', 'state',
                            'pseudotime', 'summary']
    got = _quiet(fit_monocle2_trajectory, m2['counts'], m2['meta'])
    assert got['highly_variable_genes'] == run['hvg']
    de = got['differential_test']
    assert de.index.tolist() == run['de_genes']
    _close(de.fdr.to_numpy(), run['de_q'], 'de.fdr')               # R epsilon patched to 1e-12
    assert sorted(got['ordering_genes']) == sorted(run['ordering'])
    assert got['summary'] == {k: v[0] for k, v in run['summary'].items()}
    assert got['cells'].index.tolist() == run['cells']


def test_monocle2_ordering_from_r_ddrtree_is_exact(m2):
    run = m2['want']['run']
    names = run['Ynames']
    idx = {n: i for i, n in enumerate(names)}
    edges = np.array([[idx[s], idx[t]] for s, t in zip(m2['edges'].source, m2['edges'].target)])
    meta = m2['meta'].loc[run['cells']]
    o = order_monocle2_cells({'Z': m2['z'], 'Y': m2['y'], 'edges': edges}, meta, cell_ids=run['cells'])
    cells = o['cells'].loc[run['cells']]
    _close(cells.Pseudotime.to_numpy(), run['pt'], 'Pseudotime')
    assert cells.State.astype(str).tolist() == run['state']
    graph = o['trajectory_graph']
    assert graph['cell_root'] == run['root'][0]
    assert [names[int(v[2:]) - 1] for v in graph['principal_branch_nodes']] == run['bp']
    assert len(run['bp']) >= 1                                        # branched fixture


def test_monocle2_end_to_end_at_r_ddrtree_stop(m2):
    # R DDRTree stops after 3 updates on this fixture (its diagnostic is
    # evaluated before an update, docs/DDRTREE.md); Python's default
    # relative-objective rule converges later. Capping Python at R's
    # iteration count reproduces the whole R run. Component signs come from
    # the PCA initialisation's eigenvector convention (trajectory/ddrtree.py) and are
    # not fixed by R, so each axis is compared up to sign.
    run = m2['want']['run']
    default = _quiet(fit_monocle2_trajectory, m2['counts'], m2['meta'])
    assert default['ddrtree']['n_iter'] > 3
    got = _quiet(fit_monocle2_trajectory, m2['counts'], m2['meta'], max_iter=3)
    cells = got['cells'].loc[run['cells']]
    z = np.vstack([cells.x, cells.y])
    y = np.vstack([got['nodes'].x, got['nodes'].y])
    for axis in range(2):
        sign = np.sign(z[axis] @ m2['z'][axis])
        np.testing.assert_allclose(sign * z[axis], m2['z'][axis], rtol=1e-10, atol=1e-11 * np.abs(m2['z'][axis]).max())
        np.testing.assert_allclose(sign * y[axis], m2['y'][axis], rtol=1e-10, atol=1e-11 * np.abs(m2['y'][axis]).max())
    _close(cells.Pseudotime.to_numpy(), run['pt'], 'Pseudotime')
    assert cells.State.astype(str).tolist() == run['state']
    graph = got['trajectory_graph']
    assert graph['cell_root'] == run['root'][0]
    assert [run['Ynames'][int(v[2:]) - 1] for v in graph['principal_branch_nodes']] == run['bp']


# ---------------------------------------------------------------- monocle2 plots
def _check_monocle2_plot(b, w, label, *, labs=True, compare_colors=True):
    assert len(b.layers) == len(w['layers']), label
    sizes = {i: True for i, l in enumerate(b.layers) if type(l.geom).__name__ == 'geom_text'}
    for i in range(len(b.layers)):
        _check_layer(_layer(b, i), w['layers'][i], f'{label}.layer{i}', text_size=i in sizes,
                     skip=() if compare_colors else ('colour',))
    _check_ranges(b, w, label)
    if labs:
        assert (b.labels.x, b.labels.y, b.labels.color) == (w['labs']['x'][0], w['labs']['y'][0], w['labs']['colour'][0])


def test_monocle2_stacked_celltype_panels(m2):
    w = m2['want']['plots']
    topic = sctidy_palette(3, 'topic_regulatory')
    for case, kw in [('stacked_default', {}),
                     ('stacked_named', dict(facet_order=['C', 'A'], color_values=dict(zip('ABC', TYPE_COLOURS)))),
                     ('stacked_unnamed', dict(color_values=TYPE_COLOURS))]:
        stack = _quiet(plot_monocle2_trajectory, m2['prepared'], 'celltype', **kw)
        panels = w[case]['panels']
        assert len(stack.items) == len(panels), case
        levels = []
        for i, (p, rp) in enumerate(zip(stack.items, panels)):
            b = _built(p)
            levels.append(rp['labs']['title'][0])
            assert b.labels.title == rp['labs']['title'][0]
            focal = len(b.layers) - 1
            # Layers: graph, branch points/labels, grey background, focal cells.
            for j in range(focal):
                _check_layer(_layer(b, j), rp['layers'][j], f'{case}[{i}].layer{j}',
                             text_size=type(b.layers[j].geom).__name__ == 'geom_text')
            _check_layer(_layer(b, focal), rp['layers'][focal], f'{case}[{i}].focal', skip=('colour',))
            _check_ranges(b, rp, f'{case}[{i}]')
            assert rp['legend'] == ['none'] and b.theme.themeables['legend_position'].properties['value'] == 'none'
            r_colour = {_colour(v) for v in _frame(rp['layers'][focal]).colour}
            py_colour = {_colour(v) for v in _layer(b, focal).color}
            if case == 'stacked_named':
                assert py_colour == r_colour == {dict(zip('ABC', TYPE_COLOURS))[levels[-1]]}
            else:
                # Deviation (a): R paints every focal panel with the first colour.
                first = TYPE_COLOURS[0] if case == 'stacked_unnamed' else topic[0]
                if case == 'stacked_unnamed':
                    assert r_colour == {first}
                expected = (TYPE_COLOURS if case == 'stacked_unnamed' else topic)[i]
                assert py_colour == {expected}
        if case == 'stacked_default':
            # Character celltype: R unique() order of the cds cells.
            assert levels == list(pd.unique(m2['metadata'].celltype))
        if case == 'stacked_named':
            assert levels == ['C', 'A']
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        plot_monocle2_trajectory(m2['prepared'], 'celltype', facet_column='batch')
    assert [str(x.message) for x in caught] == m2['want']['warnings']['stacked_facet']


def test_monocle2_facet_grid_point_order_and_gradient(m2):
    w = m2['want']['plots']
    p = plot_monocle2_trajectory(m2['prepared'], 'celltype', facet_by_color_column=False, facet_column='batch',
                                 color_order=['C', 'A', 'B'], facet_order=['b2', 'b1'])
    b = _built(p)
    _check_monocle2_plot(b, w['facet_grid'], 'facet_grid', compare_colors=False)
    assert list(b.scales.get_scales('color').map(b.scales.get_scales('color').final_limits)) == \
        sctidy_palette(len(b.scales.get_scales('color').final_limits), 'topic_regulatory')
    lay, rlay = b.layout.layout, _frame(w['facet_grid']['layout'])
    assert [str(v) for v in lay.PANEL] == rlay.PANEL.tolist()
    assert lay.ROW.astype(str).tolist() == rlay.ROW.tolist() and lay._facet.astype(str).tolist() == rlay.batch.tolist()
    assert list(b.scales.get_scales('color').final_limits) == w['facet_grid']['colour_limits']

    order = m2['want']['state_point_order']
    p = plot_monocle2_trajectory(m2['prepared'], 'State', point_order=order, color_values=STATE_COLOURS)
    b = _built(p)
    _check_monocle2_plot(b, w['state_point_order'], 'state_point_order')
    assert list(b.scales.get_scales('color').final_limits) == w['state_point_order']['colour_limits']
    assert _shown(w['state_point_order']['ylabels'][0]) == _shown(b.layout.panel_params[0].y.labels)

    b = _built(plot_monocle2_trajectory(m2['prepared'], 'Pseudotime'))
    _check_monocle2_plot(b, w['pseudotime'], 'pseudotime')

    b = _built(plot_monocle_trajectory(m2['prepared'], method='monocle2', color_column='State'))
    _check_monocle2_plot(b, w['dispatch_state'], 'dispatch_state', compare_colors=False)


def test_monocle2_plot_errors(m2):
    e = m2['want']['errors']
    order = m2['want']['state_point_order']
    assert _message(plot_monocle2_trajectory, m2['prepared'], 'State', point_order=order[1:] + ['zz']) == e['point_order'][0]
    assert _message(plot_monocle2_trajectory, m2['prepared'], 'nope') == e['color_missing'][0]
    assert _message(plot_monocle2_trajectory, m2['prepared'], 'State', facet_column='nope') == e['facet_missing'][0]
    assert e['engine'][0] == "Unable to infer engine from cds. Set engine = 'monocle2' or 'monocle3' explicitly."


# ---------------------------------------------------------------- composition
def _check_table(py, enc, label):
    r = _frame(enc)
    assert py.columns.tolist() == r.columns.tolist(), label
    for col in r.columns:
        v = py[col]
        if pd.api.types.is_float_dtype(v):
            _close(v.to_numpy(float), r[col].tolist(), f'{label}.{col}')
        else:
            assert ['NA' if pd.isna(x) else str(x) for x in v] == r[col].tolist(), f'{label}.{col}'


def _check_breakpoints(got, w, label, *, compare_colors=True):
    assert list(got) == w['names']
    _check_table(got['composition_table'], w['composition'], f'{label}.composition')
    _check_table(got['boundary_table'], w['boundary'], f'{label}.boundary')
    _check_table(got['cell_groups'].iloc[:, :3], w['cells'], f'{label}.cells')
    for part in ('traj', 'comp'):
        b = _built(got['trajectory_plot' if part == 'traj' else 'composition_plot'])
        rw = w[part]
        assert len(b.layers) == len(rw['layers']), (label, part)
        for i in range(len(b.layers)):
            _check_layer(_layer(b, i), rw['layers'][i], f'{label}.{part}.layer{i}',
                         text_size=type(b.layers[i].geom).__name__ == 'geom_text',
                         skip=() if compare_colors else ('colour',))
        if not compare_colors:
            scale = b.scales.get_scales('color')
            levels = list(scale.final_limits)
            assert list(scale.map(levels)) == sctidy_palette(len(levels), 'topic_regulatory'), f'{label}.{part}'
        _check_ranges(b, rw, f'{label}.{part}')
        assert len(b.layout.layout) == len(rw['layout']['values']['PANEL'])
        if part == 'comp':
            assert _shown(b.layout.panel_params[0].y.labels) == _shown(rw['ylabels'][0])
            assert (rw['xtrans'][0] == 'reverse') == (b.scales.get_scales('x').trans.__class__.__name__ == 'reverse_trans')
            assert (b.labels.x, b.labels.y, b.labels.title, b.labels.caption) == tuple(
                rw['labs'][k][0] for k in ('x', 'y', 'title', 'caption'))


def test_breakpoints_auto_styled_and_replay(m2):
    w = m2['want']['breakpoints']
    prepared = m2['prepared']
    auto = plot_monocle2_pseudotime_composition_breakpoints(prepared, **CANDIDATES)
    _check_breakpoints(auto, w['auto'], 'auto', compare_colors=False)
    assert 'marker_cell_id' in auto['boundary_table'] and len(auto['boundary_table']) >= 2
    styled = plot_monocle2_pseudotime_composition_breakpoints(
        prepared, color_order=['C', 'B', 'A'], color_values=TYPE_COLOURS, facet_column='batch',
        marker_merge_distance=.25, **CANDIDATES)
    _check_breakpoints(styled, w['styled'], 'styled')
    selected = select_pseudotime_composition_bins(m2['metadata'], pseudotime_column='Pseudotime', groupby='celltype',
                                                  bin_candidates=CANDIDATES['bin_candidates'],
                                                  min_cells_candidates=CANDIDATES['min_cells_candidates'])
    replay = plot_monocle2_pseudotime_composition_breakpoints(prepared, binning=selected['binning'],
                                                              mark_boundary_cells=False)
    _check_breakpoints(replay, w['replay'], 'replay', compare_colors=False)


def test_breakpoint_errors(m2):
    e = m2['want']['breakpoint_errors']
    prepared = m2['prepared']
    fn = plot_monocle2_pseudotime_composition_breakpoints
    selected = select_pseudotime_composition_bins(m2['metadata'], pseudotime_column='Pseudotime', groupby='celltype',
                                                  **CANDIDATES)
    assert _message(fn, prepared, binning=selected['binning'], bin_candidates=[4]) == e['both'][0]
    assert _message(fn, prepared, facet_by_color_column=True, **CANDIDATES) == e['stacked'][0]
    assert _message(fn, prepared, bin_candidates=[4], min_cells_candidates=[1000]) == e['unavailable'][0]
    assert _message(fn, prepared, state_column='nope') == e['state'][0]
    assert _message(fn, prepared, facet_column='nope') == e['facet'][0]


def test_compare_sensitivity_r_names(m2):
    w = m2['want']['compare']
    got = compare_pseudotime_composition_bin_sensitivity(m2['metadata'], pseudotime_column='Pseudotime',
                                                         groupby='celltype', bin_candidates=[4, 6, 8],
                                                         min_cells_values=[8, 12])
    assert list(got) == w['names']
    assert [got['status']] == w['status'] and [got['recommendation_available']] == w['available']
    assert [got['interpretation']] == w['interpretation']
    r = _frame(w['resolution'])
    table = got['resolution_summary']
    assert table[['initial_bin_count', 'min_cells_per_bin']].astype(str).values.tolist() == \
        r[['initial_bin_count', 'min_cells_per_bin']].values.tolist()
    assert table.evaluation_status.tolist() == r.evaluation_status.tolist()
    _close(table.score.to_numpy(float), r.score.tolist(), 'score')
    assert [str(v).upper() for v in table.selected] == r.selected.tolist()
    assert got['breakpoint_table'].bin.tolist() == w['breakpoint_bins']
    assert [len(got['type_location_summary'])] == w['type_rows']
    none = compare_pseudotime_composition_bin_sensitivity(m2['metadata'], pseudotime_column='Pseudotime',
                                                          groupby='celltype', bin_candidates=[4],
                                                          min_cells_values=[1000])
    assert [none['status']] == w['none_status'] and [none['recommendation_available']] == w['none_available']
    assert [len(none['breakpoint_table']), len(none['type_location_summary'])] == w['none_rows']
    for key, value in (('error_values', [0]), ('error_fraction', [1.5])):
        assert _message(compare_pseudotime_composition_bin_sensitivity, m2['metadata'],
                        pseudotime_column='Pseudotime', groupby='celltype', min_cells_values=value) == w[key][0]


# ---------------------------------------------------------------- monocle3
def test_map_seurat_umap_errors_and_subset(m3):
    w, tmp, adata = m3['want'], m3['tmp'], m3['adata']
    e = w['map_errors']
    for key, kw in (('flag', dict(overwrite=None)), ('columns', {}), ('disjoint', {})):
        name = {'flag': 'umap.csv', 'columns': 'badcols.csv', 'disjoint': 'disjoint.csv'}[key]
        assert _message(map_umap_to_monocle3, adata, tmp / name, **kw) == e[key][0], key
    missing = tmp / 'missing.csv'
    assert _message(map_umap_to_monocle3, adata, missing) == e['file'][0].replace('missing.csv', str(missing))
    mapped = map_umap_to_monocle3(adata, tmp / 'umap.csv')
    assert mapped.obs_names.tolist() == w['map']['cells']
    _close(mapped.obsm['X_umap'].ravel(order='F'), w['map']['umap'], 'X_umap')
    assert _message(map_umap_to_monocle3, mapped, tmp / 'umap.csv', overwrite=False) == e['exists'][0]
    assert adata.n_obs == 60 and 'X_umap' not in adata.obsm


def _m3_prepared(m3, with_pseudotime=True):
    mapped = map_umap_to_monocle3(m3['adata'], m3['tmp'] / 'umap.csv')
    coords = pd.DataFrame(mapped.obsm['X_umap'], index=mapped.obs_names, columns=['x', 'y'])
    meta = mapped.obs[['celltype', 'batch']].astype(object).copy()
    if with_pseudotime:
        meta['Pseudotime'] = m3['meta'].loc[mapped.obs_names, 'pseudotime'].to_numpy()
        return prepare_monocle_trajectory(coords, meta, nodes=m3['nodes'], edges=m3['edges'],
                                          root_nodes=m3['roots'])
    return prepare_monocle_trajectory(coords, meta)


def _check_m3(b, w, label, *, compare_colors=True):
    assert len(b.layers) == len(w['layers']), (label, len(b.layers), len(w['layers']))
    for i in range(len(b.layers)):
        _check_layer(_layer(b, i), w['layers'][i], f'{label}.layer{i}',
                     text_size=type(b.layers[i].geom).__name__ == 'geom_text',
                     skip=() if compare_colors else ('colour',))
    _check_ranges(b, w, label)
    # R labels axes 'UMAP 1'; the package uses lowercase 'umap_1'.
    want = tuple(w['labs'][k][0].lower().replace(' ', '_') for k in ('x', 'y'))
    assert (b.labels.x, b.labels.y) == want


def test_monocle3_plots(m3):
    w = m3['want']
    prepared = _m3_prepared(m3)
    cases = {
        'default': dict(),
        'pseudotime': dict(color_column='Pseudotime', label_branch_points=True, label_leaves=True, point_size=1.2,
                           trajectory_graph_color='steelblue', graph_label_size=3),
        'styled': dict(color_column='celltype', color_order=['C', 'A', 'B'], color_values=TYPE_COLOURS,
                       label_cell_groups=True, facet_column='batch', facet_n_columns=1),
        'principal': dict(color_column='batch', label_principal_points=True, show_trajectory_graph=True),
    }
    for name, kw in cases.items():
        b = _built(plot_monocle3_trajectory(prepared, **kw))
        _check_m3(b, w['plots'][name], name, compare_colors=kw.get('color_values') is not None or name == 'pseudotime')
        if name in ('default', 'principal'):
            scale = b.scales.get_scales('color')
            levels = list(scale.final_limits)
            assert list(scale.map(levels)) == sctidy_palette(len(levels), 'topic_regulatory')
        if name == 'styled':
            lay, rlay = b.layout.layout, _frame(w['plots'][name]['layout'])
            assert lay.ROW.astype(str).tolist() == rlay.ROW.tolist()
            assert lay.COL.astype(str).tolist() == rlay.COL.tolist()
            assert lay._facet.astype(str).tolist() == rlay.batch.tolist()
    b = _built(plot_monocle_trajectory(prepared, method='monocle3'))
    _check_m3(b, w['plots']['dispatch'], 'dispatch', compare_colors=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        plot_monocle3_trajectory(prepared, facet_column='nope')
    assert [str(x.message) for x in caught] == w['warnings']['facet']
    assert _message(plot_monocle3_trajectory, prepared, 'nope') == w['errors']['color'][0]
    # Deviation (b): R's pseudotime check is unreachable; monocle3 errors first.
    assert w['no_pseudotime'][0].startswith('No pseudotime calculated for reduction_method = UMAP')
    assert _message(plot_monocle3_trajectory, _m3_prepared(m3, False), 'Pseudotime') == \
        'Pseudotime was not found. Run order_cells() first.'
