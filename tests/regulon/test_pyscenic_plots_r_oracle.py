"""R oracle: pySCENIC plotting (sc_regulon_auc_plotting, sc_regulon_module_plotting,
sc_regulon_plotting) vs the unchanged r_scripts plot_pyscenic_auc_ggplot.R,
plot_pyscenic_modules_ggplot.R and plot_pyscenic_sample_diagnostics.R
(R 4.6.2 / Seurat 6.0.1 / ggplot2 4.0.4 in the reference R environment, LC_ALL=C; tmp files only).

Parity means the COMPUTED plot data and specification, not pixels. R returns
the returned ``df``/``p$data`` and ggplot_build() layer data (raster/tile:
x/y/fill/PANEL/xmin/xmax/ymin/ymax; hline: yintercept/colour/linetype/
linewidth; points: x/y/colour/shape/size/alpha), the PANEL layout and facet
values, the fill scale (limits, breaks, labels, mapped colours, title), the
discrete axis labels per panel, the plot labels and the condition/warning
messages. Python builds the plotnine figure (deepcopy + _build) and compares
the same items. Strings/order/NA/colours are exact; floats rtol 1e-10.

Inputs are synthetic, fixed-seed and identical on both sides: R gets a
minimal Seurat object (CreateSeuratObject on a 2-gene sparse matrix plus the
metadata) and ``list(auc_matrix = ...)``; Python gets an AnnData with the same
obs. The modules case gives R ``list(df = <hc_* columns>)`` and Python the
native analyze_pyscenic_modules column names. Sample diagnostics: Python
reproduces R's per-call cell aggregation with
summarize_pyscenic_auc(level='sample', min_cells_per_sample_group=1).

R defects asserted, not copied (see docs/R_PLOT_MIGRATION.md):
* plot_pyscenic_auc_ggplot.R:119/148/194/202 name non-existent arguments in
  their messages (`seurat_obj`, `scale_row`, `pyscenic_res`); Python names the
  real ones.
* plot_pyscenic_sample_diagnostics.R:304 keeps the subtitle "dashed line =
  group mean across samples" when show_mean_line = FALSE draws no line.
"""
from tests import _paths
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

from sctidy.regulon.auc_plotting import plot_pyscenic_auc, prepare_pyscenic_auc

AUC_PLOT = ('legend_limits', 'color_palette', 'show_row_names', 'row_name_size', 'group_label_size')
from sctidy.regulon.module_plotting import plot_pyscenic_modules, prepare_pyscenic_modules_heatmap
from sctidy.plotting._rplot_scales import r_hue_pal
from sctidy.plotting.palettes import sctidy_palette
from sctidy.regulon.plotting import R_SHAPE_PCH, _PCH_MARKER, plot_pyscenic_sample_diagnostics
from sctidy.regulon.specificity import summarize_pyscenic_auc

RSCRIPT = _paths.RSCRIPT
R_DIR = _paths.R_SCRIPTS_DIR
R_SOURCES = [R_DIR / f'{n}.R' for n in ('plot_pyscenic_auc_ggplot', 'plot_pyscenic_modules_ggplot',
                                        'plot_pyscenic_sample_diagnostics')]
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and all(p.exists() for p in R_SOURCES)),
                                reason='reference R or r_scripts missing')
SEED = 20261122


# ---------------------------------------------------------------- synthetic inputs
def _auc_data():
    """7 regulons x 22 AUC cells (20 annotated in obs, 2 unmatched)."""
    rng = np.random.default_rng(SEED)
    cells = [f'cell{i:02d}' for i in range(20)]
    groups = list('BACCABBCAACBBACABCCA')                     # first appearance B, A, C
    regs = ['Rg_a', 'Rg_b', 'Rg_c', 'Rg_d', 'Rg_e', 'Rg_f', 'Rg_g']
    m = rng.random((len(regs), 22)).round(6)
    m[2] = .3                                                 # constant: sd 0 -> scaled 0
    m[4] = m[1]                                               # tie with Rg_b in SD and distance
    m[5, :8] += .5
    auc = pd.DataFrame(m, index=regs, columns=cells + ['ghost1', 'ghost2'])
    obs = pd.DataFrame({'ct': groups}, index=cells)
    obs['ct_f'] = pd.Categorical(groups, categories=['unused', 'C', 'B', 'A'])
    na = obs.ct.astype(object).copy()
    na.iloc[3], na.iloc[6] = None, ''
    obs['ct_na'] = na
    space = obs.ct.astype(object).copy()
    space.iloc[[1, 5]] = ' '                                  # R nzchar(' ') is TRUE: a valid label
    obs['ct_space'] = space
    obs['batch'] = ['y' if i % 3 else 'x' for i in range(20)]
    return auc, obs


def _module_data():
    """R/analysis-shaped regulon x group summary: 8 regulons, groups G1..G4,
    one ineligible regulon; group G5 exists only for the ineligible one."""
    rng = np.random.default_rng(SEED + 1)
    regs = ['M_h', 'M_a', 'M_c', 'M_f', 'M_b', 'M_g', 'M_e', 'M_d']
    groups = ['G3', 'G1', 'G4', 'G2']
    module = {'M_h': 2, 'M_a': 1, 'M_c': 3, 'M_f': 2, 'M_b': 1, 'M_g': 3, 'M_e': 1, 'M_d': None}
    order = {'M_h': 4, 'M_a': 2, 'M_c': 7, 'M_f': 5, 'M_b': 1, 'M_g': 6, 'M_e': 3, 'M_d': None}
    rows = [(r, g) for r in regs for g in groups] + [('M_d', 'G5')]
    t = pd.DataFrame(rows, columns=['regulon', 'cell_group'])
    t['mean_auc'] = rng.random(len(t)).round(6)
    t['mean_auc_z'] = rng.normal(0, 1.4, len(t)).round(6)
    t['rss'] = rng.random(len(t)).round(6)
    t['delta_auc'] = rng.normal(0, .1, len(t)).round(6)
    t['module'] = t.regulon.map(module).astype('Int64')
    t['row_order'] = t.regulon.map(order).astype('Int64')
    t['hc_tree_eligible'] = t.module.notna().astype(bool)
    t['cell_group'] = pd.Categorical(t.cell_group, categories=['G3', 'G1', 'G4', 'G2', 'G5'])
    return t


def _sample_data():
    """4 regulons x 48 cells; samples s1/s2/s10 (sorted s1 < s10 < s2), groups
    A/B/C, one (regulon, group, sample) cell set fully NA."""
    rng = np.random.default_rng(SEED + 2)
    n = 48
    cells = [f'sc{i:02d}' for i in range(n)]
    sample = np.array(['s2', 's1', 's10'] * 16)
    group = np.array((['B', 'A', 'B', 'C'] * 12))
    auc = pd.DataFrame(rng.random((4, n)).round(6), index=['Rz', 'Ra', 'Rm', 'Rb'], columns=cells)
    auc.iloc[1, rng.choice(n, 6, replace=False)] = np.nan
    auc.loc['Rm', [c for c, s, g in zip(cells, sample, group) if s == 's10' and g == 'C']] = np.nan
    obs = pd.DataFrame({'ct': group, 'sample': sample}, index=cells)
    obs['genotype'] = obs['sample'].map({'s1': 'WT', 's2': 'KO', 's10': 'WT'})
    obs['treatment'] = obs['sample'].map({'s1': 'veh', 's2': 'drug', 's10': 'drug'})
    obs['batch'] = ['b2' if i % 4 < 2 else 'b1' for i in range(n)]
    return auc, obs


AUC_CASES = {
    'default': dict(cell_type_column='ct'),
    'topn_order_k': dict(cell_type_column='ct', top_n=5, group_order=['C', 'Z', 'A'], scale_rows=False,
                         legend_limits=None, row_cluster_k=2, cluster_number=2),
    'names_nocluster_viridis': dict(cell_type_column='ct', regulon_names=['Rg_f', 'absent', 'Rg_a', 'Rg_c'],
                                    cluster_rows=False, row_cluster_k=99, color_palette='viridis'),
    'canberra_wardD2_vector': dict(cell_type_column='ct', row_distance_method='canberra',
                                   row_hclust_method='ward', row_cluster_k=3,
                                   color_palette=['navy', 'White', '#B2182B'], show_row_names=True),
    'manhattan_average_hcl': dict(cell_type_column='ct', row_distance_method='manhattan',
                                  row_hclust_method='average', row_cluster_k=4, cluster_number=3,
                                  color_palette='Blue-Red 3', legend_limits=[-1, 1.5]),
    'maximum_centroid_4col': dict(cell_type_column='ct', row_distance_method='maximum',
                                  row_hclust_method='centroid', row_cluster_k=3,
                                  color_palette=['#000000', 'grey 40', 'Light Blue', '#fc0']),
    'minkowski_mcquitty': dict(cell_type_column='ct', row_distance_method='minkowski',
                                    row_hclust_method='mcquitty', scale_rows=False, row_cluster_k=2),
    'median_k5': dict(cell_type_column='ct', row_hclust_method='median', row_cluster_k=5,
                         cluster_number=1),
    'factor_levels': dict(cell_type_column='ct_f', group_order=['A']),
    'na_blank_labels': dict(cell_type_column='ct_na', row_cluster_k=2),
    'space_label': dict(cell_type_column='ct_space', row_hclust_method='single'),
    'facet': dict(cell_type_column='ct', facet_column='batch', row_cluster_k=2, cluster_number=1),
    'single_regulon': dict(cell_type_column='ct', regulon_names=['Rg_d'], row_cluster_k=1),
    # errors / R messages
    'err_k_default': dict(cell_type_column='ct', regulon_names=['Rg_a', 'Rg_b']),
    'err_k_range': dict(cell_type_column='ct', row_cluster_k=8),
    'err_cluster_number': dict(cell_type_column='ct', row_cluster_k=2, cluster_number=3),
    'err_cluster_number_nocluster': dict(cell_type_column='ct', cluster_rows=False, cluster_number=1),
    'err_max_entries': dict(cell_type_column='ct', max_plot_entries=139),
    'err_dist': dict(cell_type_column='ct', row_distance_method='cosine'),
    'err_hclust': dict(cell_type_column='ct', row_hclust_method='kmeans'),
    'err_palette_name': dict(cell_type_column='ct', color_palette='Dark3'),
    'err_palette_single_colour': dict(cell_type_column='ct', color_palette='red'),
    'err_palette_invalid': dict(cell_type_column='ct', color_palette=['red', 'notacolour']),
    'err_palette_empty': dict(cell_type_column='ct', color_palette=['red', '']),
    'err_legend': dict(cell_type_column='ct', legend_limits=[2, 1]),
    'err_regulons': dict(cell_type_column='ct', regulon_names=['absent']),
    'err_scale_rows': dict(cell_type_column='ct', scale_rows='yes'),
}
# R messages that name non-existent arguments (R bug, not copied): R text, Python text.
AUC_RENAMED = {'err_scale_rows': ('`scale_row` must be TRUE or FALSE.', 'scale_rows must be boolean'),
               # Python names the renamed module plot (R plot_pyscenic_modules_ggplot); rest identical.
               'err_max_entries': ('The requested heatmap would create 140 entries, exceeding `max_plot_entries` (139). '
                                   'Use the module-level plot (`plot_pyscenic_modules_ggplot`) or reduce the regulon count '
                                   'via `regulon_names` (or `top_n`).',
                                   'The requested heatmap would create 140 entries, exceeding `max_plot_entries` (139). '
                                   'Use the module-level plot (`plot_pyscenic_modules`) or reduce the regulon count '
                                   'via `regulon_names` (or `top_n`).')}
AUC_MESSAGE_EXACT = {'err_k_default', 'err_k_range', 'err_cluster_number', 'err_cluster_number_nocluster',
                     'err_max_entries', 'err_dist', 'err_palette_name',
                     'err_palette_single_colour', 'err_palette_empty', 'err_legend', 'err_regulons'}

MODULE_PREP = ('regulon_names', 'group_order', 'cluster_number', 'cluster_columns', 'column_distance_method',
               'column_hclust_method', 'max_plot_entries')
MODULE_CASES = {
    'default': dict(),
    'names_order_hcl': dict(regulon_names=['M_c', 'M_d', 'M_a', 'nope', 'M_h'], group_order=['G2', 'G9', 'G4'],
                            legend_limits=None, color_palette='Purple-Green', show_row_names=True),
    'module_cluster_cols': dict(cluster_number=1, cluster_columns=True, group_order=['G2'],
                                column_distance_method='manhattan', column_hclust_method='average'),
    'cluster_cols_vector': dict(cluster_columns=True, column_distance_method='canberra',
                                column_hclust_method='ward_d', color_palette=['navy', 'gold', 'white', 'red3'],
                                legend_limits=[-1, 3]),
    'cluster_cols_single_subset': dict(regulon_names=['M_g', 'M_c'], cluster_columns=True,
                                       column_hclust_method='centroid', color_palette=['blue', 'red']),
    'err_cluster_number': dict(cluster_number=9),
    'err_cluster_number_float': dict(cluster_number=1.5),
    'err_names_ineligible': dict(regulon_names=['M_d', 'nope']),
    'err_max_entries': dict(max_plot_entries=27),
    'err_dist': dict(column_distance_method='cosine'),
    'err_hclust': dict(column_hclust_method='kmeans'),
    'err_palette_name': dict(color_palette='nope'),
    'err_palette_short': dict(color_palette=[]),
    'err_palette_invalid': dict(color_palette=['red', 'notacolour']),
    'err_group_order_dup': dict(group_order=['G1', 'G1']),
    'err_filter_empty': dict(regulon_names=['M_a'], cluster_number=2),
}
MODULE_MESSAGE_EXACT = {'err_cluster_number', 'err_cluster_number_float', 'err_names_ineligible',
                        'err_max_entries', 'err_dist', 'err_palette_name', 'err_palette_short',
                        'err_filter_empty'}

SAMPLE_CASES = {
    'default': dict(),
    'one_condition_filters': dict(regulon_names=['Rm', 'absent', 'Ra'], cell_groups=['C', 'B', 'Q'],
                                  condition_columns=['genotype']),
    'two_conditions_noline': dict(condition_columns=['treatment', 'genotype'], show_mean_line=False,
                                  facet_scales='free', point_size=2),
    'facet': dict(regulon_names=['Rb'], facet_column='batch', condition_columns=['genotype', 'treatment'],
                  facet_scales='fixed'),
}


# ---------------------------------------------------------------- R side
R_TEMPLATE = r'''suppressPackageStartupMessages({library(Seurat); library(Matrix); library(jsonlite)
  library(ggplot2); library(dplyr)})
for (f in @SOURCES@) source(f)
inp <- fromJSON("input.json", simplifyVector = TRUE)
mk_auc <- function(a) {
  m <- a$values
  if (!is.matrix(m)) m <- do.call(rbind, m)
  matrix(as.numeric(m), nrow = nrow(m), dimnames = list(a$rows, a$cols))
}
mk_obs <- function(o) {
  md <- as.data.frame(lapply(o$columns, function(v) { v[vapply(v, is.null, NA)] <- NA; unlist(v) }),
                      stringsAsFactors = FALSE, check.names = FALSE)
  rownames(md) <- o$index
  md
}
mk_seurat <- function(md) {
  mat <- Matrix::sparseMatrix(i = 1, j = 1, x = 1, dims = c(2, nrow(md)), dimnames = list(c("g1", "g2"), rownames(md)))
  suppressWarnings(CreateSeuratObject(mat, meta.data = md))
}
auc1 <- mk_auc(inp$auc); md1 <- mk_obs(inp$obs)
md1$ct_f <- factor(md1$ct_f, levels = c("unused", "C", "B", "A"))
s1 <- mk_seurat(md1)
auc3 <- mk_auc(inp$sauc); s3 <- mk_seurat(mk_obs(inp$sobs))
mdf <- mk_obs(inp$modules)
mdf$cell_group <- factor(mdf$cell_group, levels = c("G3", "G1", "G4", "G2", "G5"))
mdf$hc_eligible <- as.logical(mdf$hc_eligible)
for (k in c("hc_module", "hc_row_order")) mdf[[k]] <- as.integer(mdf[[k]])
num <- function(v) { v <- as.numeric(v); ifelse(is.na(v) & !is.nan(v), "NA", ifelse(is.nan(v), "NaN",
  ifelse(is.infinite(v), ifelse(v > 0, "Inf", "-Inf"), sprintf("%.17g", v)))) }
enc <- function(df) {
  df <- as.data.frame(df, check.names = FALSE)
  list(columns = names(df), levels = lapply(df, function(v) if (is.factor(v)) levels(v) else NULL),
       values = lapply(df, function(v) {
    if (is.factor(v)) v <- as.character(v)
    if (is.double(v) || is.integer(v)) num(v) else ifelse(is.na(v), "NA", as.character(v))
  }))
}
lab1 <- function(v) if (is.null(v)) "NULL" else if (length(v) == 1 && is.na(v)) "NA" else as.character(v)
capture <- function(expr) {
  warns <- character(0)
  val <- withCallingHandlers(
    tryCatch(expr, error = function(e) structure(list(msg = conditionMessage(e)), class = "r_err")),
    warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") },
    message = function(m) invokeRestart("muffleMessage"))
  list(val = val, warnings = warns)
}
keep <- c("x", "y", "fill", "colour", "shape", "size", "alpha", "PANEL", "xmin", "xmax", "ymin", "ymax",
          "yintercept", "linetype", "linewidth", "stroke")
fill_scale <- function(b) {
  fs <- b$plot$scales$get_scales("fill")
  if (is.null(fs)) return(NULL)
  br <- fs$get_breaks()
  br <- br[!is.na(br)]
  list(limits = num(fs$get_limits()), breaks = num(br), labels = as.character(fs$get_labels(br)),
       colours = as.character(fs$map(br)), title = lab1(fs$name))
}
disc_scale <- function(b, aes) {
  sc <- b$plot$scales$get_scales(aes)
  if (is.null(sc)) return(NULL)
  br <- sc$get_breaks()
  list(breaks = as.character(br), values = as.character(sc$map(br)), title = lab1(sc$name))
}
build <- function(p, df) {
  b <- ggplot_build(p)
  pp <- b$layout$panel_params
  lb <- p$labels
  list(layers = lapply(b$data, function(d) enc(d[intersect(keep, names(d))])),
       geoms = unname(vapply(p$layers, function(l) class(l$geom)[1], "")),
       layer_params = unname(lapply(p$layers, function(l) lapply(l$aes_params, lab1))),
       layout = enc(b$layout$layout), fill = fill_scale(b),
       colour = disc_scale(b, "colour"), shape = disc_scale(b, "shape"),
       labs = lapply(get_labs(p)[c("x", "y", "title", "subtitle", "fill", "colour", "shape")], lab1),
       xlabels = lapply(pp, function(q) as.character(q$x$get_labels())),
       ylabels = lapply(pp, function(q) as.character(q$y$get_labels())),
       df = if (is.null(df)) NULL else enc(df), data = enc(p$data))
}
run <- function(expr, df_of = NULL) {
  cap <- capture(expr)
  if (inherits(cap$val, "r_err")) return(list(error = cap$val$msg, warnings = cap$warnings))
  v <- cap$val
  p <- if (inherits(v, "ggplot")) v else v$plot
  df <- if (inherits(v, "ggplot")) NULL else v$df
  c(build(p, df), list(warnings = cap$warnings))
}
res <- list(auc = list(), modules = list(), sample = list())
@BODY@
writeLines(toJSON(res, auto_unbox = FALSE, null = "null", digits = NA), "out.json", useBytes = TRUE)
'''


def _r(v):
    if v is None:
        return 'NULL'
    if isinstance(v, bool):
        return 'TRUE' if v else 'FALSE'
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (list, tuple)):
        return 'character(0)' if not v else 'c(' + ', '.join(_r(x) for x in v) + ')'
    return repr(v)


# scTidy linkage names -> R hclust names.
_R_LINKAGE = {'ward': 'ward.D2', 'ward_d': 'ward.D'}


def _args(kw):
    return ', '.join(f'`{k}` = {_r(_R_LINKAGE.get(v, v) if k.endswith("hclust_method") else v)}'
                     for k, v in kw.items())


def _r_body():
    lines = []
    for name, kw in AUC_CASES.items():
        lines.append(f'res$auc[["{name}"]] <- run(plot_pyscenic_auc_ggplot(list(auc_matrix = auc1), s1, {_args(kw)}))')
    for name, kw in MODULE_CASES.items():
        sep = ', ' if kw else ''
        lines.append(f'res$modules[["{name}"]] <- run(plot_pyscenic_modules_ggplot(list(df = mdf){sep}{_args(kw)}))')
    for name, kw in SAMPLE_CASES.items():
        sep = ', ' if kw else ''
        lines.append(f'res$sample[["{name}"]] <- run(plot_pyscenic_sample_diagnostics(list(auc_matrix = auc3), '
                     f'seurat_object = s3, cell_type_column = "ct", sample_column = "sample"{sep}{_args(kw)}))')
    return '\n'.join(lines)


def _enc_matrix(m):
    return {'rows': list(m.index), 'cols': list(m.columns),
            'values': [[None if np.isnan(x) else float(x) for x in row] for row in m.to_numpy()]}


def _enc_obs(df):
    cols = {}
    for c in df.columns:
        v = df[c].astype(object)
        cols[c] = [None if (x is None or (isinstance(x, float) and np.isnan(x)) or x is pd.NA) else
                   (x if isinstance(x, str) else (bool(x) if isinstance(x, (bool, np.bool_)) else float(x)))
                   for x in v]
    return {'index': list(df.index), 'columns': cols}


MODULE_RENAME = {'mean_auc': 'hc_mean_auc', 'mean_auc_z': 'hc_mean_z', 'rss': 'hc_rss',
                 'delta_auc': 'hc_delta_auc', 'module': 'hc_module', 'row_order': 'hc_row_order',
                 'hc_tree_eligible': 'hc_eligible'}


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('pyscenic_plots_oracle')
    auc, obs = _auc_data()
    sauc, sobs = _sample_data()
    mods = _module_data()
    payload = {'auc': _enc_matrix(auc), 'obs': _enc_obs(obs.astype({'ct_f': object})),
               'sauc': _enc_matrix(sauc), 'sobs': _enc_obs(sobs),
               'modules': _enc_obs(mods.rename(columns=MODULE_RENAME).astype({'cell_group': object}))}
    (tmp / 'input.json').write_text(json.dumps(payload))
    script = (R_TEMPLATE.replace('@SOURCES@', _r([str(p) for p in R_SOURCES]))
              .replace('@BODY@', _r_body()))
    (tmp / 'oracle.R').write_text(script)
    env = dict(os.environ, LC_ALL='C', LANG='C')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp, capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads((tmp / 'out.json').read_text())


# ---------------------------------------------------------------- helpers
def _built(p):
    b = copy.deepcopy(p)
    b._build()
    return b


def _frame(enc):
    return pd.DataFrame({c: enc['values'][c] for c in enc['columns']}, columns=enc['columns'])


def _floats(values):
    return np.array([np.nan if v in ('NA', 'NaN') else float(v) for v in values], dtype=float)


def _close(got, exp, label):
    got = np.asarray(got, dtype=float)
    exp = _floats(exp) if not isinstance(exp, np.ndarray) else exp
    assert got.shape == exp.shape, label
    np.testing.assert_array_equal(np.isnan(got), np.isnan(exp), err_msg=label)
    np.testing.assert_allclose(got, exp, rtol=1e-10, atol=0, equal_nan=True, err_msg=label)


def _hex(v):
    return matplotlib.colors.to_hex(v, keep_alpha=False).upper()


# R pch -> plotnine marker; 19 is geom_point's default shape.
_MARKER = {19: 'o', **_PCH_MARKER}


def _r_colour(v):
    from sctidy.plotting._rplot_scales import r_col2hex
    return r_col2hex(v)


def _strs(series):
    return ['NA' if pd.isna(x) else str(x) for x in series]


def _call(fn, *args, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            out = fn(*args, **kw)
        except (ValueError, TypeError) as exc:
            return None, str(exc), [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    return out, None, [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


def _panel_labels(b, axis):
    out = []
    for pp in b.layout.panel_params:
        view = getattr(pp, axis)
        out.append([str(x) for x in view.labels])
    return out


def _fill(b):
    fs = b.scales.get_scales('fill')
    breaks = np.asarray(fs.get_breaks(), dtype=float)
    breaks = breaks[np.isfinite(breaks)]
    return dict(limits=np.asarray(fs.final_limits, dtype=float), breaks=breaks,
                labels=[str(x) for x in fs.get_labels(breaks)],
                colours=[_hex(c) for c in fs.map(breaks)], title=fs.name)


def _check_layout(b, w, vars_, label):
    lay = _frame(w['layout'])
    py = b.layout.layout
    assert py.PANEL.astype(str).tolist() == lay.PANEL.tolist(), f'{label}.layout.PANEL'
    for c in ('ROW', 'COL'):
        assert py[c].astype(int).tolist() == [int(x) for x in lay[c]], f'{label}.layout.{c}'
    for py_col, r_col in vars_.items():
        assert _strs(py[py_col]) == lay[r_col].tolist(), f'{label}.layout.{py_col}'


def _check_fill(b, w, label):
    got, exp = _fill(b), w['fill']
    _close(got['limits'], exp['limits'], f'{label}.fill.limits')
    _close(got['breaks'], exp['breaks'], f'{label}.fill.breaks')
    assert got['labels'] == exp['labels'], f'{label}.fill.labels'
    assert got['colours'] == exp['colours'], f'{label}.fill.colours'
    assert got['title'] == exp['title'][0], f'{label}.fill.title'


def _check_tiles(b, w, label, extent=True):
    r = _frame(w['layers'][0])
    py = b.layers[0].data
    assert len(py) == len(r), f'{label}.tiles.rows'
    order_r = np.lexsort((_floats(r.y), _floats(r.x), r.PANEL.astype(int).to_numpy()))
    order_p = np.lexsort((py.y.to_numpy(float), py.x.to_numpy(float), py.PANEL.astype(int).to_numpy()))
    r, py = r.iloc[order_r].reset_index(drop=True), py.iloc[order_p].reset_index(drop=True)
    assert py.PANEL.astype(str).tolist() == r.PANEL.tolist(), f'{label}.tiles.PANEL'
    for c in ('x', 'y') + (('xmin', 'xmax', 'ymin', 'ymax') if extent else ()):
        _close(py[c], r[c], f'{label}.tiles.{c}')
    assert [_hex(c) for c in py.fill] == r.fill.tolist(), f'{label}.tiles.fill'


def _check_messages(got_err, got_warn, w, label, exact):
    assert ('error' in w) == (got_err is not None), f'{label}: R error={w.get("error")} Python error={got_err}'
    if exact and got_err is not None:
        assert got_err == w['error'][0], label
    assert got_warn == list(w['warnings']), f'{label}.warnings'


# ---------------------------------------------------------------- plot_pyscenic_auc
def _auc_inputs():
    auc, obs = _auc_data()
    return auc, ad.AnnData(np.zeros((len(obs), 2)), obs=obs)


@pytest.mark.parametrize('name', list(AUC_CASES))
def test_auc_ggplot_matches_r(oracle, name):
    w = oracle['auc'][name]
    auc, data = _auc_inputs()
    before_auc, before_obs = auc.copy(deep=True), data.obs.copy(deep=True)
    kw = AUC_CASES[name]
    rest = {k: v for k, v in kw.items() if k in AUC_PLOT}

    def both():
        table = prepare_pyscenic_auc({'auc_matrix': auc}, data,
                                     **{k: v for k, v in kw.items() if k not in AUC_PLOT})
        return {'df': table, 'plot': plot_pyscenic_auc(table, **rest)}
    out, err, warns = _call(both)
    pd.testing.assert_frame_equal(auc, before_auc)
    pd.testing.assert_frame_equal(data.obs, before_obs)
    if name in AUC_RENAMED:
        r_text, py_text = AUC_RENAMED[name]
        assert w['error'][0] == r_text and err == py_text, name
        return
    _check_messages(err, warns, w, name, name in AUC_MESSAGE_EXACT)
    if err is not None:
        return
    # 1. returned df: rows, cells, regulons, scaled scores, groups, clusters, order.
    rd, df = _frame(w['df']), out['df']
    facet = 'facet_column' in AUC_CASES[name]
    r_cols = ['cell_id', 'regulon', 'auc_score', 'cell_group', 'cluster', 'row_order', 'selected'] + (
        ['.plot_facet'] if facet else [])
    assert list(rd.columns) == r_cols, name
    assert len(df) == len(rd), name
    for c in ('cell_id', 'regulon'):
        assert df[c].tolist() == rd[c].tolist(), f'{name}.df.{c}'
    _close(df.auc_score, rd.auc_score, f'{name}.df.auc_score')
    assert _strs(df.cell_group) == rd.cell_group.tolist(), f'{name}.df.cell_group'
    assert df.cell_group.cat.categories.tolist() == w['df']['levels']['cell_group'], f'{name}.levels'
    assert _strs(df.cluster) == rd.cluster.tolist(), f'{name}.df.cluster'
    assert df.row_order.astype(str).tolist() == rd.row_order.tolist(), f'{name}.df.row_order'
    assert [str(bool(x)).upper() for x in df.selected] == rd.selected.tolist(), f'{name}.df.selected'
    if facet:
        assert _strs(df.facet_value) == rd['.plot_facet'].tolist(), f'{name}.df.facet'
        assert df.facet_value.cat.categories.tolist() == w['df']['levels']['.plot_facet'], f'{name}.facet.levels'
    # 2. built plot: raster, panels, per-panel axis labels, fill scale.
    b = _built(out['plot'])
    assert w['geoms'] == ['GeomRaster'] and type(b.layers[0].geom).__name__ == 'geom_raster', name
    _check_tiles(b, w, name)
    _check_layout(b, w, {'cell_group': 'cell_group', **({'facet_value': '.plot_facet'} if facet else {})}, name)
    assert _panel_labels(b, 'y') == [list(x) for x in w['ylabels']], f'{name}.ylabels'
    assert _panel_labels(b, 'x') == [list(x) for x in w['xlabels']], f'{name}.xlabels'
    _check_fill(b, w, name)


def test_auc_r_defect_messages_documented(oracle):
    """R argument-name typos (plot_pyscenic_auc_ggplot.R:148) are asserted, not copied."""
    assert oracle['auc']['err_scale_rows']['error'] == ['`scale_row` must be TRUE or FALSE.']


# ---------------------------------------------------------------- plot_pyscenic_modules
@pytest.mark.parametrize('name', list(MODULE_CASES))
def test_modules_ggplot_matches_r(oracle, name):
    w = oracle['modules'][name]
    src = _module_data()
    before = src.copy(deep=True)
    kw = MODULE_CASES[name]
    prep = {k: v for k, v in kw.items() if k in MODULE_PREP}
    rest = {k: v for k, v in kw.items() if k not in MODULE_PREP}

    def both():
        table = prepare_pyscenic_modules_heatmap(src, **prep)
        return table, plot_pyscenic_modules(table, **rest)
    out, err, warns = _call(both)
    pd.testing.assert_frame_equal(src, before)
    _check_messages(err, warns, w, name, name in MODULE_MESSAGE_EXACT)
    if err is not None:
        return
    table, p = out
    rd = _frame(w['df'])
    drawn = table.loc[table.selected].reset_index(drop=True)
    assert len(drawn) == len(rd), name
    assert drawn.regulon.tolist() == rd.regulon.tolist(), f'{name}.df.regulon'
    assert _strs(drawn.cell_group) == rd.cell_group.tolist(), f'{name}.df.cell_group'
    assert drawn.cell_group.cat.categories.tolist() == w['df']['levels']['cell_group'], f'{name}.group_levels'
    for py_col, r_col in MODULE_RENAME.items():
        if r_col in ('hc_eligible',):
            continue
        if py_col in ('module', 'row_order'):
            assert _strs(drawn[py_col]) == rd[r_col].tolist(), f'{name}.df.{r_col}'
        else:
            _close(drawn[py_col], rd[r_col], f'{name}.df.{r_col}')
    assert _strs(drawn.module) == rd.hc_global.tolist(), f'{name}.df.hc_global'
    # regulon factor levels (reversed row order) live on the plotted data.
    assert p.data.regulon.cat.categories.tolist() == w['data']['levels']['regulon'], f'{name}.regulon_levels'
    b = _built(p)
    assert w['geoms'] == ['GeomTile'] and type(b.layers[0].geom).__name__ == 'geom_tile', name
    _check_tiles(b, w, name)
    _check_layout(b, w, {}, name)
    assert _panel_labels(b, 'x') == [list(x) for x in w['xlabels']], f'{name}.xlabels'
    assert _panel_labels(b, 'y') == [list(x) for x in w['ylabels']], f'{name}.ylabels'
    _check_fill(b, w, name)


# ---------------------------------------------------------------- plot_pyscenic_sample_diagnostics
def _sample_python(kw):
    auc, obs = _sample_data()
    cells = auc.T
    conditions = kw.get('condition_columns') or []
    facet = kw.get('facet_column')

    def summarize(index):
        return summarize_pyscenic_auc(cells.loc[index], obs.loc[index], cell_type_column='ct',
                                      sample_column='sample', level='sample', min_cells_per_sample_group=1)
    if facet is None:
        summary = summarize(obs.index)
    else:
        parts = []
        for level in pd.unique(obs[facet]):
            part = summarize(obs.index[obs[facet].eq(level)])
            part[facet] = level
            parts.append(part)
        summary = pd.concat(parts, ignore_index=True)
    meta = obs[['sample', *conditions]].drop_duplicates().set_index('sample') if conditions else None
    plot_kw = {k: v for k, v in kw.items() if k not in ('condition_columns',)}
    before = summary.copy(deep=True)
    out = plot_pyscenic_sample_diagnostics(summary, sample_metadata=meta,
                                           condition_columns=conditions or None, **plot_kw)
    pd.testing.assert_frame_equal(summary, before)
    return out


@pytest.mark.parametrize('name', list(SAMPLE_CASES))
def test_sample_diagnostics_matches_r(oracle, name):
    w = oracle['sample'][name]
    kw = SAMPLE_CASES[name]
    p, err, warns = _call(_sample_python, kw)
    _check_messages(err, warns, w, name, False)
    facet = 'facet_column' in kw
    b = _built(p)
    _check_layout(b, w, {'regulon': 'regulon', 'cell_group': 'cell_group',
                         **({'facet_value': '.plot_facet'} if facet else {})}, name)
    assert _panel_labels(b, 'x') == [list(x) for x in w['xlabels']], f'{name}.xlabels'
    # p$data: R's dplyr-sorted sample means and the group means.
    rd = _frame(w['data'])
    data = p.data
    # R names the sample column 'sample'; scTidy output tables use 'sample_id'.
    for c, rc in (('regulon', 'regulon'), ('cell_group', 'cell_group'), ('sample_id', 'sample')):
        assert _strs(data[c]) == rd[rc].tolist(), f'{name}.data.{c}'
    _close(data.mean_auc, rd.mean_auc, f'{name}.data.mean_auc')
    assert data.n_cells_valid.astype(str).tolist() == rd.n_cells.tolist(), f'{name}.data.n_cells'
    if kw.get('show_mean_line', True):
        _close(data.group_mean_auc, rd.group_mean_auc, f'{name}.data.group_mean_auc')
    conds = kw.get('condition_columns') or []
    colour_map = {}
    if conds:
        breaks = list(w['colour']['breaks'])
        r_hue = [_r_colour(c) for c in r_hue_pal(len(breaks))]
        topic = [_hex(c) for c in sctidy_palette(len(breaks), 'topic_regulatory')]
        assert [_r_colour(c) for c in w['colour']['values']] == r_hue, f'{name}.colour.r_palette'
        colour_map = dict(zip(r_hue, topic))
    geoms = list(w['geoms'])
    assert [type(layer.geom).__name__ for layer in b.layers] == [
        {'GeomHline': 'geom_hline', 'GeomPoint': 'geom_point'}[g] for g in geoms], name
    for i, geom in enumerate(geoms):
        # plotnine's facet map reorders rows by PANEL (stable); R keeps data order.
        r, py = _frame(w['layers'][i]), b.layers[i].data
        r = r.iloc[np.argsort(r.PANEL.astype(int).to_numpy(), kind='stable')].reset_index(drop=True)
        assert len(py) == len(r), f'{name}.{geom}.rows'
        assert py.PANEL.astype(str).tolist() == r.PANEL.tolist(), f'{name}.{geom}.PANEL'
        if geom == 'GeomHline':
            _close(py.yintercept, r.yintercept, f'{name}.hline.y')
            params = w['layer_params'][i]
            assert _r_colour(params['colour'][0]) == _hex(b.layers[i].geom.aes_params['color']), name
            assert params['linetype'] == ['dashed'] and b.layers[i].geom.aes_params['linetype'] == 'dashed'
            _close([b.layers[i].geom.aes_params['size']], params['linewidth'], f'{name}.hline.linewidth')
        else:
            _close(py.x, r.x, f'{name}.point.x')
            _close(py.y, r.y, f'{name}.point.y')
            expected_colour = [colour_map.get(_r_colour(c), _r_colour(c)) for c in r.colour]
            assert [_hex(c) for c in py.color] == expected_colour, f'{name}.point.colour'
            assert py['shape'].tolist() == [_MARKER[int(float(s))] for s in r['shape']], f'{name}.point.shape'
            _close(py['size'], r['size'], f'{name}.point.size')
            _close(py.alpha, r.alpha, f'{name}.point.alpha')
    for aes, key in (('color', 'colour'), ('shape', 'shape')):
        if w[key] is None or not w[key]:
            assert aes not in p.mapping or aes not in b.layers[-1].mapping
            continue
        sc = b.scales.get_scales(aes)
        breaks = list(sc.get_breaks())
        assert breaks == w[key]['breaks'], f'{name}.{key}.breaks'
        mapped = list(sc.map(breaks))
        if aes == 'color':
            assert [_hex(c) for c in mapped] == [_hex(c) for c in sctidy_palette(len(breaks), 'topic_regulatory')], f'{name}.colour.values'
        else:
            assert mapped == [_MARKER[int(float(s))] for s in w[key]['values']], f'{name}.shape.values'
    labs = {k: (v[0] if v else None) for k, v in w['labs'].items()}
    assert p.labels.get('x', None) == labs['x'] and p.labels.get('y', None) == labs['y'], name
    assert p.labels.get('title', None) == labs['title'], name
    if kw.get('show_mean_line', True):
        assert p.labels.get('subtitle', None) == labs['subtitle'], name
    else:   # R keeps the dashed-line subtitle without a line (R defect, not copied).
        assert labs['subtitle'] == 'Points = sample means; dashed line = group mean across samples'
        assert p.labels.get('subtitle', None) == 'Points = sample means'
    if conds:
        assert p.labels.get('color', None) == labs['colour'] == conds[0], name
    if len(conds) == 2:
        assert p.labels.get('shape', None) == labs['shape'] == conds[1], name


def test_shape_palette_matches_r_pch():
    assert R_SHAPE_PCH == (16, 17, 15, 3, 7, 8)


# ---------------------------------------------------------------- palettes
def test_hcl_palettes_and_colour_names_match_r(tmp_path):
    from sctidy.plotting._rplot_scales import R_COLOURS_HEX, R_HCL_PALS, r_col2hex, r_hcl_pal_colors
    script = r'''suppressPackageStartupMessages(library(jsonlite))
pals <- grDevices::hcl.pals()
out <- list(pals = pals, cols = lapply(pals, function(p) grDevices::hcl.colors(11L, palette = p)),
            names = colors(), hex = apply(col2rgb(colors()), 2, function(v) sprintf("#%02X%02X%02X", v[1], v[2], v[3])),
            odd = apply(col2rgb(c("Light Blue", "GREY 50", "#abc", "#AABBCCFF", "#aabbcc80"), alpha = TRUE), 2,
                        function(v) sprintf("#%02X%02X%02X%02X", v[1], v[2], v[3], v[4])))
writeLines(toJSON(out, digits = NA), "hcl.json")
'''
    (tmp_path / 'hcl.R').write_text(script)
    proc = subprocess.run([RSCRIPT, '--vanilla', 'hcl.R'], cwd=tmp_path, capture_output=True, text=True,
                          env=dict(os.environ, LC_ALL='C', LANG='C'))
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads((tmp_path / 'hcl.json').read_text())
    assert list(R_HCL_PALS) == out['pals']
    for name, cols in zip(out['pals'], out['cols']):
        assert r_hcl_pal_colors(11, name) == cols, name
    assert dict(zip(out['names'], out['hex'])) == R_COLOURS_HEX
    odd = [r_col2hex(x) for x in ('Light Blue', 'GREY 50', '#abc', '#AABBCCFF', '#aabbcc80')]
    assert [x if len(x) == 9 else x + 'FF' for x in odd] == out['odd']
