"""R oracle: sc_embedding_plotting (prepare/plot_umap) and sc_dotplot
(prepare/plot_dotplot) vs the unchanged r_scripts/plot_umap.R and
plot_dotplot.R (Seurat 6.0.1 / ggplot2 4.0.4 in the reference R environment, R 4.6.2; tmp files only).

Plot parity means the COMPUTED plot data and specification, not pixels. For
each case the R side extracts ggplot_build() layer data (x, y, colour, size,
alpha, label, PANEL), the panel layout, legend/axis titles, colour-scale
limits and per-panel discrete axis labels, plus p$data (DotPlot's avg.exp /
pct.exp / avg.exp.scaled / feature.groups / .plot_facet) and the drawn cell
order; the Python side builds the plotnine figure (deepcopy + _build) and
compares the same items. Strings/order/NA/colours are exact (hex compared
case-insensitively; R 'grey50' == #7F7F7F); floats rtol 1e-10. The embedding
is precomputed and stored in both objects (never recomputed). R runs with
LC_ALL=C (sort()/factor() code-point collation; stringr::str_sort uses ICU and
is locale-independent here). No randomised layers exist in these scripts
(ggrepel moves labels only at draw time; its layer data are the medians).

Documented deviation from plot_umap.R (verified R behaviour, not
copied; asserted against R's own values in test_documented_umap_deviations):
(a) multi-feature + facet_column: R's recursion drops facet_column, so its
    panels follow first appearance; Python keeps the facet level order.
"""
from tests import _paths
import copy
import json
import os
import re
from pathlib import Path
import subprocess
import warnings

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sctidy.plotting.dotplot import plot_dotplot, prepare_dotplot
from sctidy.plotting.embedding_plotting import plot_umap, prepare_umap

RSCRIPT = _paths.RSCRIPT
R_UMAP = _paths.r_script('plot_umap.R')
R_DOT = _paths.r_script('plot_dotplot.R')
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_UMAP.exists() and R_DOT.exists()),
                                reason='reference R or r_scripts missing')

GENES = ['CD3D', 'LYZ', 'MS4A1', 'NKG7', 'PPBP', 'TIEA', 'TIEB', 'ZERO', 'SPARSE', 'CONST']
CTYPES = ['T10', 'T2', 't1', 'B cell', 'b_cell', 'Mono', 'mono', 'NK', '09', '9']
CLUSTERS = ['c2', 'c10', 'C1', 'b', 'B']
CLUSTER_F_LEVELS = ['k3', 'k1', 'unused', 'k2']
CONDITION_LEVELS = ['treated', 'ctrl', 'spare']
# Chinese / mixed labels: ICU radical-stroke Han order, numbers after Han, Ext-A, numeric tie
CTYPES_ZH = ['T细胞', 'T细胞2', 'T细胞10', 'T细胞02', '巨噬细胞', 'B细胞', 'CD4 T细胞', '细胞1', '细胞 1',
             '㐀细胞', 'NK细胞', '单核细胞']
N = 160


def _data(seed=20261122):
    rng = np.random.default_rng(seed)
    cells = [f'cell{i:03d}' for i in range(N)]
    ctype = rng.choice(CTYPES, N).astype(object)
    ctype[rng.choice(N, 6, replace=False)] = None
    ctype[np.flatnonzero(pd.isna(ctype) == False)[:4]] = ''              # noqa: E712
    ctype[[1, 2]] = ['9', '09']                                          # ICU numeric tie: first appearance
    cluster = rng.choice(CLUSTERS, N)
    cluster[:5] = ['c2', 'B', 'c10', 'b', 'C1']                          # appearance != C sort
    meta = pd.DataFrame({
        'ctype': ctype, 'cluster': cluster,
        'cluster_f': pd.Categorical(rng.choice(['k1', 'k2', 'k3'], N), categories=CLUSTER_F_LEVELS),
        'orig.ident': np.r_[['S2', 'S1', 'S10'], rng.choice(['S1', 'S2', 'S10'], N - 3)],
        'condition': pd.Categorical(np.r_[['ctrl'], rng.choice(['ctrl', 'treated'], N - 1)],
                                    categories=CONDITION_LEVELS),
        'score': np.round(rng.normal(0, 1, N), 1)}, index=cells)
    meta.loc[meta.index[[3, 50, 51]], 'score'] = np.nan
    zrng = np.random.default_rng(seed + 1)                               # separate stream: other columns unchanged
    zh = zrng.choice(CTYPES_ZH, N).astype(object)
    zh[[7, 8, 9]] = ['T细胞02', 'T细胞2', None]
    zh[[20, 21]] = ['', None]
    meta['ctype_zh'] = zh
    emb = rng.normal(0, 4, (N, 2))
    emb[5, 0] = np.nan
    emb[17, 1] = np.inf
    emb[40, 0] = -np.inf
    # Deterministic (no RNG draw): panels with disjoint Dim_2 ranges, so the
    # per-panel count-label range differs from the whole-plot range.
    meta['band'] = np.where(emb[:, 1] >= 1., 'upper', 'lower').astype(object)
    x = np.zeros((N, len(GENES)))
    rate = {g: rng.uniform(.1, .9, len(CLUSTERS)) for g in GENES}
    for j, g in enumerate(GENES):
        p = np.array([rate[g][CLUSTERS.index(c)] for c in cluster])
        x[:, j] = np.log1p(rng.gamma(2., 2., N)) * (rng.random(N) < p)
    col = GENES.index
    x[:, col('PPBP')] *= cluster == 'c10'                                # one group only
    x[:, col('SPARSE')] *= ~np.isin(cluster, ['b', 'c2'])                # zero in some groups
    x[:, col('TIEB')] = x[:, col('TIEA')]                                # tied percent/means
    x[:, col('ZERO')] = 0.
    x[:, col('CONST')] = .7                                              # constant: R scale -> NaN
    x[:, col('MS4A1')] = np.where(x[:, col('MS4A1')] > 0, x[:, col('MS4A1')], 0.)
    return meta, emb, x


def _r(v):
    if v is None:
        return 'NULL'
    if isinstance(v, bool):
        return 'TRUE' if v else 'FALSE'
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, dict):
        if all(isinstance(x, str) for x in v.values()):
            return 'c(' + ', '.join(f'{json.dumps(k)} = {json.dumps(x)}' for k, x in v.items()) + ')'
        return 'list(' + ', '.join(f'{json.dumps(k)} = {_r(x)}' for k, x in v.items()) + ')'
    if isinstance(v, (list, tuple)):
        return 'c(' + ', '.join(_r(x) for x in v) + ')'
    return repr(v)


def _call(fn, kw):
    return f'{fn}(s, ' + ', '.join(f'`{k}` = {_r(v)}' for k, v in kw.items()) + ')'


HEX12 = ['#1B9E77', '#D95F02', '#7570B3', '#E7298A', '#66A61E', '#E6AB02', '#A6761D', '#666666',
         '#8DD3C7', '#BEBADA', '#FB8072', '#80B1D3']
UMAP = {
    'cat_default': dict(cell_type_column='ctype'),
    'cat_filter_named': dict(cell_type_column='ctype', filter_unassigned=True, point_size=1.2,
                             point_alpha=.3, color_values={'T2': '#123456', 'mono': '#ABCDEF',
                                                           'absent': '#FF0000'}),
    'cat_split_unnamed': dict(cell_type_column='ctype', split_by='orig.ident', facet_n_columns=2,
                              color_values=HEX12, label_repel=False, legend_position='right'),
    'cat_split_levels': dict(cell_type_column='cluster', split_by=True, split_levels=['S10', 'S1', 'S99'],
                             count_position=1.5, axis_labels=False),
    'cat_facet': dict(cell_type_column='ctype', facet_column='condition', count_position=-2.),
    'cat_facet_band': dict(cell_type_column='cluster', facet_column='band', count_position=.5),
    'cat_spatial': dict(cell_type_column='cluster_f', reduction='spatial'),
    'cat_zh': dict(cell_type_column='ctype_zh'),     # named Chinese color_values: R under LC_ALL=C cannot match them (native-encoding translation)
    'cont_gene_split': dict(features='CD3D', split_by='orig.ident'),
    'cont_gene_range': dict(features='LYZ', order=False, expression_range=[.5, 2.],
                            expression_colors=['#000000', '#FF0000', '#FFFF00']),
    'cont_meta_facet': dict(features='score', facet_column='condition', facet_n_columns=1),
    'cont_multi': dict(features=['CD3D', 'score'], plot_n_columns=1, expression_range=[0., 1.5]),
    'cont_multi_facet': dict(features=['CD3D', 'LYZ'], facet_column='condition'),
}
DOT = {
    'flat_sort': dict(cell_type_column='cluster',
                      features=['CD3D', 'LYZ', 'ZERO', 'TIEA', 'TIEB', 'PPBP', 'MISSING', 'CONST'],
                      additional_features=['LYZ', 'NKG7', 'SPARSE']),
    'flat_nosort_order': dict(cell_type_column='cluster', features=['SPARSE', 'CD3D', 'LYZ', 'CONST'],
                              sort_by_percent=False, col_min=-1, group_order=['c2', 'C1', 'b', 'zz'],
                              dot_scale=6, title='Dots', x_axis_text_angle=30, legend_position='bottom'),
    'panels_sort': dict(cluster_column='cluster_f',
                        features={'Tcell': ['CD3D', 'TIEB', 'TIEA', 'CD3D'], 'Mye': ['LYZ', 'PPBP']},
                        additional_features=['NKG7', 'ZERO']),
    'panels_nosort': dict(cell_type_column='cluster', features={'A': ['LYZ', 'CD3D'], 'B': ['SPARSE']},
                          sort_by_percent=False, group_order=['b', 'c10', 'B', 'C1'], col_min=-2.5),
    'facet_flat': dict(cell_type_column='cluster', features=['CD3D', 'LYZ', 'SPARSE', 'PPBP'],
                       facet_column='condition'),
    'facet_panels': dict(cell_type_column='cluster_f', features={'P': ['CD3D', 'PPBP'], 'Q': ['LYZ']},
                         additional_features=['SPARSE'], facet_column='orig.ident'),
    'facet_nosort_order': dict(cell_type_column='cluster', features=['LYZ', 'CD3D'], facet_column='orig.ident',
                               sort_by_percent=False, group_order=['B', 'c2']),
    'single_group': dict(cell_type_column='cluster', features=['CD3D', 'LYZ', 'ZERO'], group_order=['c10']),
}
ERRORS = {
    'umap_color_no_match': ('umap', dict(cell_type_column='ctype', color_values={'zzz': '#000000'})),
    'umap_color_too_few': ('umap', dict(cell_type_column='ctype', color_values=['#000000', '#FFFFFF'])),
    'umap_split_levels_none': ('umap', dict(cell_type_column='ctype', split_by='orig.ident', split_levels=['S99'])),
    'umap_range_reversed': ('umap', dict(features='CD3D', expression_range=[2., 1.])),
    'umap_colors_with_feature': ('umap', dict(features='CD3D', color_values=['#000000'])),
    'umap_split_and_facet': ('umap', dict(cell_type_column='ctype', split_by='orig.ident', facet_column='condition')),
    'dot_duplicate_panels': ('dot', dict(cell_type_column='cluster', features={'A': ['CD3D', 'LYZ'], 'B': ['LYZ']})),
    'dot_additional_in_panel': ('dot', dict(cell_type_column='cluster', features={'A': ['CD3D']},
                                            additional_features=['CD3D'])),
    'dot_group_order_none': ('dot', dict(cell_type_column='cluster', features=['CD3D'], group_order=['zz'])),
    'dot_missing_column': ('dot', dict(cell_type_column='nope', features=['CD3D'])),
}

R_TEMPLATE = r'''suppressPackageStartupMessages({library(Seurat); library(Matrix); library(jsonlite); library(ggplot2)})
source("@UMAP@"); source("@DOT@")
t <- read.delim("m.tsv"); obs <- read.delim("obs.tsv", stringsAsFactors = FALSE, check.names = FALSE,
                                             na.strings = "NA", encoding = "UTF-8")
genes <- readLines("genes.txt"); e <- read.delim("emb.tsv")
mat <- sparseMatrix(i = t$i, j = t$j, x = t$x, dims = c(length(genes), nrow(obs)), dimnames = list(genes, obs$cell))
md <- data.frame(obs[-1], row.names = obs$cell, check.names = FALSE)
md$cluster_f <- factor(md$cluster_f, levels = @CLF@)
md$condition <- factor(md$condition, levels = @COND@)
s <- suppressWarnings(CreateSeuratObject(mat, meta.data = md[setdiff(names(md), "orig.ident")]))
s[["RNA"]]$data <- mat
s$orig.ident <- md$orig.ident
emb <- as.matrix(e[c("d1", "d2")]); rownames(emb) <- obs$cell
s[["umap"]] <- CreateDimReducObject(embeddings = `colnames<-`(emb, c("umap_1", "umap_2")), key = "umap_", assay = "RNA")
s[["spatial"]] <- CreateDimReducObject(embeddings = `colnames<-`(emb, c("spatial_1", "spatial_2")), key = "spatial_", assay = "RNA")
num <- function(v) ifelse(is.na(v) & !is.nan(v), "NA", ifelse(is.nan(v), "NaN", ifelse(is.infinite(v), ifelse(v > 0, "Inf", "-Inf"), sprintf("%.17g", v))))
enc <- function(df) {
  df <- as.data.frame(df, check.names = FALSE)
  list(columns = names(df), values = lapply(df, function(v) {
    if (is.factor(v)) v <- as.character(v)
    if (is.double(v)) num(v) else ifelse(is.na(v), "NA", as.character(v))
  }))
}
lab1 <- function(v) if (is.null(v)) "NULL" else if (length(v) == 1 && is.na(v)) "NA" else as.character(v)
labs_of <- function(p) { l <- get_labs(p); sapply(c("x", "y", "colour", "size", "title"), function(k) lab1(l[[k]]), simplify = FALSE) }
lims <- function(b, aes) { sc <- b$plot$scales$get_scales(aes); if (is.null(sc)) "NULL" else { v <- sc$get_limits(); if (is.numeric(v)) num(v) else as.character(v) } }
build <- function(p) {
  b <- ggplot_build(p)
  keep <- c("x", "y", "colour", "size", "alpha", "label", "PANEL", "hjust", "fontface")
  list(layers = lapply(b$data, function(d) enc(d[intersect(keep, names(d))])),
       layout = enc(b$layout$layout), labs = labs_of(p), colour_limits = lims(b, "colour"),
       size_limits = lims(b, "size"), legend_position = lab1(p$theme$legend.position),
       xlabels = lapply(b$layout$panel_params, function(pp) as.character(pp$x$get_labels())),
       ylabels = lapply(b$layout$panel_params, function(pp) as.character(pp$y$get_labels())),
       data_rows = rownames(p$data))
}
err <- function(expr) tryCatch({ suppressWarnings(suppressMessages(force(expr))); FALSE }, error = function(e) TRUE)
res <- list(umap = list(), dot = list(), errors = list())
@BODY@
# Collation is done; switch only the output charset so jsonlite writes UTF-8 instead of <xx> escapes.
invisible(Sys.setlocale("LC_CTYPE", "C.UTF-8"))
writeLines(toJSON(res, auto_unbox = FALSE, null = "null", digits = NA), "out.json", useBytes = TRUE)
'''


def _r_body():
    lines = []
    for name, kw in UMAP.items():
        lines.append(f'p <- suppressWarnings(suppressMessages({_call("plot_umap", kw)}))')
        if isinstance(kw.get('features'), list):
            lines.append(f'res$umap[["{name}"]] <- list(multi = TRUE, ncol = p$patches$layout$ncol, '
                         'panels = lapply(seq_along(p$patches$plots) , function(i) build(p[[i]])), '
                         'last = build(p[[length(p$patches$plots) + 1]]))')
        else:
            lines.append(f'res$umap[["{name}"]] <- build(p)')
    for name, kw in DOT.items():
        lines.append(f'p <- suppressWarnings(suppressMessages({_call("plot_dotplot", kw)}))')
        lines.append(f'res$dot[["{name}"]] <- c(build(p), list(data = enc(p$data)))')
    for name, (kind, kw) in ERRORS.items():
        fn = 'plot_umap' if kind == 'umap' else 'plot_dotplot'
        lines.append(f'res$errors[["{name}"]] <- err({_call(fn, kw)})')
    return '\n'.join(lines)


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('seurat_umap_dotplot_oracle')
    meta, emb, x = _data()
    m = sp.coo_matrix(x.T)
    pd.DataFrame({'i': m.row + 1, 'j': m.col + 1, 'x': m.data}).to_csv(
        tmp / 'm.tsv', sep='\t', index=False, float_format='%.17g')
    out = meta.astype({'cluster_f': object, 'condition': object}).copy()
    out.rename_axis('cell').reset_index().to_csv(tmp / 'obs.tsv', sep='\t', index=False,
                                                 float_format='%.17g', na_rep='NA')
    pd.DataFrame({'d1': emb[:, 0], 'd2': emb[:, 1]}).to_csv(tmp / 'emb.tsv', sep='\t', index=False,
                                                            float_format='%.17g')
    (tmp / 'genes.txt').write_text('\n'.join(GENES) + '\n')
    script = (R_TEMPLATE.replace('@UMAP@', str(R_UMAP)).replace('@DOT@', str(R_DOT))
              .replace('@CLF@', _r(CLUSTER_F_LEVELS)).replace('@COND@', _r(CONDITION_LEVELS))
              .replace('@BODY@', _r_body()))
    (tmp / 'oracle.R').write_text(script)
    env = dict(os.environ, LC_ALL='C', LANG='C')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp, capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr[-4000:]
    want = json.loads((tmp / 'out.json').read_text(encoding='utf-8'))
    # scTidy sample column; the R side keeps Seurat's orig.ident.
    a = ad.AnnData(x.copy(), obs=meta.rename(columns=R_COLS), var=pd.DataFrame(index=GENES))
    a.obsm['X_umap'] = pd.DataFrame(emb, index=a.obs_names, columns=['umap_1', 'umap_2'])
    a.obsm['spatial'] = pd.DataFrame(emb, index=a.obs_names, columns=['spatial_1', 'spatial_2'])
    return a, want


# ---------------------------------------------------------------- helpers
def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*args, **kw)


def _built(p):
    b = copy.deepcopy(p)
    b._build()
    return b


def _frame(enc):
    return pd.DataFrame({c: enc['values'][c] for c in enc['columns']}, columns=enc['columns'])


R_NAMED = {'black': '#000000', 'grey50': '#7F7F7F', 'white': '#FFFFFF'}


def _colour(v):
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return 'NA'
    v = R_NAMED.get(v, v)
    return matplotlib.colors.to_hex(v, keep_alpha=False).upper() if v != 'NA' else 'NA'


def _floats(values):
    return np.array([np.nan if v in ('NA', 'NaN') else float(v) for v in values], dtype=float)


def _close(got, exp, label):
    got = np.asarray(got, dtype=float)
    exp = _floats(exp)
    assert got.shape == exp.shape, label
    np.testing.assert_array_equal(np.isnan(got), np.isnan(exp), err_msg=label)
    np.testing.assert_allclose(got, exp, rtol=1e-10, atol=0, equal_nan=True, err_msg=label)


def _title(b, aes):
    sc = b.scales.get_scales(aes)
    name = getattr(sc, 'name', None) if sc is not None else None
    if isinstance(name, str):
        return name
    value = getattr(b.labels, aes, None)
    return 'NULL' if value is None else value


def _layout(b, rename=None):
    lay = b.layout.layout.copy()
    if rename:
        lay = lay.rename(columns=rename)
    return lay


def _check_layout(b, want_layout, facet_cols, rename=None):
    r = _frame(want_layout)
    py = _layout(b, rename)
    assert len(py) == len(r)
    for col in ['PANEL', 'ROW', 'COL'] + facet_cols:
        assert [str(v) for v in py[col]] == list(r[col]), col


def _py_layer(b, i):
    return b.layers[i].data.reset_index(drop=True)


R_COLS = {'orig.ident': 'sample_id'}


def _py_kw(kw):
    return {k: R_COLS.get(v, v) if k in ('split_by', 'facet_column') and isinstance(v, str) else v
            for k, v in kw.items()}


def _umap_args(kw, a):
    kw = _py_kw(kw)
    reduction = kw.get('reduction', 'umap')
    prep = dict(reduction=reduction)
    for k in ('cell_type_column', 'features', 'split_by', 'split_levels', 'filter_unassigned', 'order',
              'facet_column'):
        if k in kw:
            prep[k] = kw[k]
    feats = kw.get('features')
    if isinstance(feats, str):
        prep['source'] = 'obs' if feats in a.obs.columns else 'X'
    plot = {k: kw[k] for k in ('point_size', 'point_alpha', 'color_values', 'expression_range',
                               'expression_colors', 'label_repel', 'show_counts', 'count_position',
                               'axis_labels', 'facet_n_columns', 'legend_position', 'plot_n_columns')
            if k in kw}
    return prep, plot


def _py_umap(a, kw):
    prep, plot = _umap_args(kw, a)
    feats = kw.get('features')
    if isinstance(feats, list) and all(f in a.var_names for f in feats):
        prepared = _quiet(prepare_umap, a, **dict(prep, source='X'))   # real recursion
    elif isinstance(feats, list):
        # Mixed gene/obs features need one Python prepare call per source (R FetchData
        # resolves each); emulate the Python recursion (split_by and facet_column kept).
        panels = {}
        for f in feats:
            one = dict(prep, features=f, source='obs' if f in a.obs.columns else 'X')
            panels[f] = _quiet(prepare_umap, a, **one)
        prepared = {'feature_panels': panels}
    else:
        prepared = _quiet(prepare_umap, a, **prep)
    return prepared, _quiet(plot_umap, prepared, **plot)


def _umap_colour_map(prepared, w, kw):
    """Translate R's default hue palette for UMAP categories to scTidy's topic palette."""
    from sctidy.plotting._rplot_scales import r_hue_pal
    from sctidy.plotting.palettes import sctidy_palette
    frame = prepared['df']
    drawn = frame.loc[frame.selected]
    r_levels = [str(x) for x in w['colour_limits']]
    r_default = [_colour(c) for c in r_hue_pal(len(r_levels))]
    cv = kw.get('color_values')
    if cv is None:
        present = [x for x in frame.ColorValue.cat.categories if (drawn.ColorValue == x).any()]
        assert [str(x) for x in present] == r_levels, 'R legend levels'
        py_default = [_colour(c) for c in sctidy_palette(len(present), 'topic_regulatory')]
        return dict(zip(r_default, py_default)), set(r_default)
    levels_all = list(frame.ColorValue.cat.categories)
    topic = [_colour(c) for c in sctidy_palette(len(levels_all), 'topic_regulatory')]
    mapping = {}
    for x in r_levels:
        i = [str(y) for y in levels_all].index(x)
        if isinstance(cv, dict):
            r_hex = _colour(cv[x]) if x in cv else r_default[i]
            py_hex = _colour(cv[x]) if x in cv else topic[i]
        else:
            r_hex = py_hex = _colour(cv[i])
        mapping[r_hex] = py_hex
        if x not in (cv if isinstance(cv, dict) else ()):
            assert r_hex == r_default[i] or not isinstance(cv, dict)
    return mapping, set(r_default)


def _check_umap_plot(p, prepared, w, kw, label, split_order=None):
    """Compare one single-panel-set UMAP plot with R ggplot_build output.

    split_order=(R levels, Python levels) marks deviation (a): panels are then
    matched by Split label instead of PANEL number.
    """
    b = _built(p)
    continuous = prepared['continuous']
    colour_map = _umap_colour_map(prepared, w, kw)[0] if not continuous else {}
    # Layer count / order: points, [median labels], [count text].
    n_r = len(w['layers'])
    assert len(b.layers) == n_r, label
    # Drawn cells, in drawing order (R p$data rownames == prepared selected cell order).
    drawn = prepared['df'].loc[prepared['df'].selected]
    assert drawn.cell_id.tolist() == w['data_rows'], label
    pts_r = _frame(w['layers'][0])
    pts = _py_layer(b, 0)
    lay_r, lay_py = _frame(w['layout']), _layout(b)
    if prepared['split_by'] is not None:
        by_label = dict(zip(lay_py.Split.astype(str), lay_py.PANEL.astype(str)))
        to_py = {r: by_label[s] for r, s in zip(lay_r.PANEL, lay_r.Split)}
    else:
        to_py = {r: r for r in lay_r.PANEL}
    # Within-panel draw order is what matters; compare per panel (same Split label) in sequence.
    for panel in pts_r.PANEL.unique():
        rp = pts_r[pts_r.PANEL == panel]
        pp = pts[pts.PANEL.astype(str) == to_py[panel]]
        _close(pp.x, rp.x, f'{label}.points.x[{panel}]')
        _close(pp.y, rp.y, f'{label}.points.y[{panel}]')
        want = [colour_map.get(_colour(c), _colour(c)) for c in rp.colour]
        assert [_colour(c) for c in pp.color] == want, f'{label}.colour[{panel}]'
        _close(pp['size'], rp['size'], f'{label}.size')
        _close(pp.alpha, rp.alpha, f'{label}.alpha')
    assert len(pts) == len(pts_r), label
    k = 1
    if not continuous and kw.get('label_repel', True) and kw.get('reduction', 'umap') != 'spatial':
        lr, lp = _frame(w['layers'][k]), _py_layer(b, k)
        assert [str(v) for v in lp.label] == list(lr.label), f'{label}.labels'
        assert [str(v) for v in lp.PANEL] == list(lr.PANEL), f'{label}.labels.PANEL'
        _close(lp.x, lr.x, f'{label}.labels.x')
        _close(lp.y, lr.y, f'{label}.labels.y')
        k += 1
    if not continuous and kw.get('show_counts', True):
        cr, cp = _frame(w['layers'][k]), _py_layer(b, k)
        # R's sprintf() under LC_ALL=C translates UTF-8 labels to native '<U+XXXX>' escapes; decode them.
        want_counts = [re.sub(r'<U\+([0-9A-F]{4,6})>', lambda m: chr(int(m.group(1), 16)), v) for v in cr.label]
        assert [str(v) for v in cp.label] == want_counts, f'{label}.counts'
        assert [str(v) for v in cp.PANEL] == list(cr.PANEL), f'{label}.counts.PANEL'
        _close(cp.x, cr.x, f'{label}.counts.x')
        _close(cp.y, cr.y, f'{label}.counts.y')
        assert set(cr.hjust) == {'0'} and set(cp.ha) == {'left'}
        k += 1
    assert k == n_r, label
    # Panels and order.
    facet = ['Split'] if prepared['split_by'] is not None else []
    if split_order is None:
        _check_layout(b, w['layout'], facet)
    else:
        assert list(lay_r.Split) == split_order[0], f'{label}: R first-appearance panels'
        assert [str(v) for v in lay_py.Split] == split_order[1], f'{label}: Python facet-level panels'
        _check_layout(b, w['layout'], [])
    # Legend / colour mapping.
    lim = w['colour_limits']
    sc = b.scales.get_scales('color')
    if continuous:
        _close(sc.final_limits if kw.get('expression_range') is None else sc.limits, lim, f'{label}.limits')
    else:
        assert [str(v) for v in sc.final_limits] == lim, f'{label}.legend levels'
    # Titles.
    labs = w['labs']
    assert _title(b, 'color') == labs['colour'][0], label
    if kw.get('axis_labels', True):
        assert (b.labels.x, b.labels.y) == (labs['x'][0], labs['y'][0]), label
    else:
        assert labs['x'] == ['NULL'] and labs['y'] == ['NULL'], label
        assert type(b.theme.themeables['axis_title']).__name__ == 'axis_title'
        assert b.theme.themeables['axis_title'].is_blank()
    assert b.theme.themeables['legend_position'].properties['value'] == w['legend_position'][0]


@pytest.mark.parametrize('name', list(UMAP))
def test_plot_seurat_umap_matches_r(oracle, name):
    a, want = oracle
    kw = UMAP[name]
    obs, obsm = a.obs.copy(deep=True), a.obsm['X_umap'].copy(deep=True)
    prepared, p = _py_umap(a, kw)
    w = want['umap'][name]
    if isinstance(kw.get('features'), list):
        assert w['multi'] == [True]
        r_panels = w['panels'] + [w['last']]
        beside = list(p)
        assert len(beside) == int(np.ceil(len(kw['features']) / int(w['ncol'][0] if w['ncol'] else 4)))
        flat = [q for row in beside for q in row]
        assert len(flat) == len(r_panels)
        for f, q, rw in zip(kw['features'], flat, r_panels):
            sub = prepared['feature_panels'][f]
            assert _built(q).labels.title == rw['labs']['title'][0] == f
            # Deviation (a): R recursion drops facet_column, so R panels follow first
            # appearance (ctrl, treated); Python keeps the factor levels (treated, ctrl).
            order = (['ctrl', 'treated'], ['treated', 'ctrl']) if name == 'cont_multi_facet' else None
            _check_umap_plot(q, sub, rw, dict(kw, features=f), f'{name}.{f}', split_order=order)
    else:
        _check_umap_plot(p, prepared, w, kw, name)
    pd.testing.assert_frame_equal(a.obs, obs)
    pd.testing.assert_frame_equal(a.obsm['X_umap'], obsm)


def test_documented_umap_deviations(oracle):
    """R value vs Python value for the documented plot_umap.R deviation."""
    a, want = oracle
    # (a) Multiple features + facet_column. R recursion drops facet_column and orders the
    # panels by first appearance; Python keeps the facet column's (categorical) levels.
    w = want['umap']['cont_multi_facet']
    prepared, _ = _py_umap(a, UMAP['cont_multi_facet'])
    levels = [c for c in a.obs.condition.cat.categories if c in set(a.obs.condition)]
    assert levels == ['treated', 'ctrl'] and a.obs.condition.iloc[0] == 'ctrl'
    for i, f in enumerate(UMAP['cont_multi_facet']['features']):
        rw = (w['panels'] + [w['last']])[i]
        assert list(_frame(rw['layout']).Split) == ['ctrl', 'treated'], f'{f}: R first appearance'
        sub = prepared['feature_panels'][f]
        assert sub['facet_column'] == 'condition'
        assert sub['df'].Split.cat.categories.tolist() == levels, f'{f}: Python facet levels'


def _dot_args(kw):
    kw = _py_kw(kw)
    prep = dict(source='X', cell_type_column=kw.get('cell_type_column', kw.get('cluster_column')))
    for k in ('features', 'additional_features', 'group_order', 'col_min', 'sort_by_percent', 'facet_column'):
        if k in kw:
            # The R wrapper keeps Seurat's col.min; scTidy names it scale_min.
            prep['scale_min' if k == 'col_min' else k] = kw[k]
    plot = dict(point_size=kw.get('dot_scale', 10))
    for k in ('legend_position', 'x_axis_text_angle', 'title'):
        if k in kw:
            plot[k] = kw[k]
    return prep, plot


@pytest.mark.parametrize('name', list(DOT))
def test_plot_seurat_dotplot_matches_r(oracle, name):
    a, want = oracle
    kw = DOT[name]
    obs, before = a.obs.copy(deep=True), a.X.copy()
    prep, plot = _dot_args(kw)
    table = _quiet(prepare_dotplot, a, **prep)
    p = _quiet(plot_dotplot, table, **plot)
    w = want['dot'][name]
    # 1. DotPlot summaries keyed by (feature, group[, facet]).
    rd = _frame(w['data'])
    keys_r = ['features.plot', 'id'] + (['.plot_facet'] if 'facet_column' in kw else [])
    keys_py = ['feature', 'group'] + (['plot_facet'] if 'facet_column' in kw else [])
    rd = rd.sort_values(keys_r).reset_index(drop=True)
    py = table.astype({k: str for k in keys_py}).sort_values(keys_py).reset_index(drop=True)
    assert py[keys_py].values.tolist() == rd[keys_r].values.tolist(), name
    _close(py.avg_exp, rd['avg.exp'], f'{name}.avg.exp')
    _close(py.pct_exp, rd['pct.exp'], f'{name}.pct.exp')
    _close(py.avg_exp_scaled, rd['avg.exp.scaled'], f'{name}.avg.exp.scaled')
    if 'feature.groups' in rd:
        assert py.feature_panel.astype(str).tolist() == rd['feature.groups'].tolist()
    else:
        assert 'feature_panel' not in table
    # Level orders (axes): features and groups.
    assert [str(x) for x in table.feature.cat.categories] == \
        [x for x in dict.fromkeys(_r_levels(w, 'xlabels'))], name
    b = _built(p)
    # 2. Built layer: positions, size, colour per panel (row order is not drawn-meaningful).
    lr = _frame(w['layers'][0])
    lp = _py_layer(b, 0)
    cols_r = ['PANEL', 'x', 'y']
    r_rows = sorted(zip(lr.PANEL, _floats(lr.x), _floats(lr.y), _floats(lr['size']),
                        [_colour(c) for c in lr.colour]))
    p_rows = sorted(zip(lp.PANEL.astype(str), lp.x.astype(float), lp.y.astype(float), lp['size'].astype(float),
                        [_colour(c) for c in lp.color]))
    assert len(r_rows) == len(p_rows), name
    for rr, pr in zip(r_rows, p_rows):
        assert rr[0] == pr[0] and rr[1] == pr[1] and rr[2] == pr[2], (name, rr, pr)
        np.testing.assert_allclose(pr[3], rr[3], rtol=1e-10, atol=1e-12, err_msg=f'{name}.size')
        assert pr[4] == rr[4], (name, 'colour', rr, pr)
    # 3. Panel layout and per-panel axis labels (feature order within free-x panels).
    rename = {'feature_panel': 'feature.groups', 'plot_facet': '.plot_facet'}
    facet_cols = [c for c in _frame(w['layout']).columns
                  if c not in ('PANEL', 'ROW', 'COL', 'SCALE_X', 'SCALE_Y', 'COORD')]
    _check_layout(b, w['layout'], facet_cols, rename)
    for i, pp in enumerate(b.layout.panel_params):
        assert list(pp.x.labels) == w['xlabels'][i], (name, i)
        assert list(pp.y.labels) == w['ylabels'][i], (name, i)
    # 4. Legends / title / scale limits.
    labs = w['labs']
    assert _title(b, 'color') == labs['colour'][0] == 'Average Expression'
    assert _title(b, 'size') == labs['size'][0] == 'Percent Expressed'
    assert (b.labels.title or 'NULL') == labs['title'][0]
    # R DotPlot labs 'Features'/'Identity' are hidden by theme(axis.title.x/y = element_blank()).
    assert (labs['x'][0], labs['y'][0]) == ('Features', 'Identity')
    assert b.theme.themeables['axis_title'].is_blank()
    _close(b.scales.get_scales('size').final_limits, w['size_limits'], f'{name}.size_limits')
    _close(b.scales.get_scales('color').final_limits, w['colour_limits'], f'{name}.colour_limits')
    assert b.theme.themeables['legend_position'].properties['value'] == w['legend_position'][0]
    pd.testing.assert_frame_equal(a.obs, obs)
    np.testing.assert_array_equal(a.X, before)


def _r_levels(w, key):
    return [x for panel in w[key] for x in panel]


def _py_error(a, kind, kw):
    if kind == 'umap':
        prep, plot = _umap_args(kw, a)
        if 'color_values' in kw and 'features' in kw:
            return plot_umap(prepare_umap(a, **prep), **plot)
        return plot_umap(prepare_umap(a, **prep), **plot)
    prep, plot = _dot_args(kw)
    return plot_dotplot(prepare_dotplot(a, **prep), **plot)


@pytest.mark.parametrize('name', list(ERRORS))
def test_r_errors_are_python_errors(oracle, name):
    a, want = oracle
    kind, kw = ERRORS[name]
    assert want['errors'][name] == [True], name
    with pytest.raises((ValueError, TypeError)):
        _quiet(_py_error, a, kind, kw)


def test_oracle_design_is_discriminating(oracle):
    """The fixture exercises the branches that separate R from naive choices."""
    a, want = oracle
    from sctidy.plotting._rplot_scales import icu_numeric_sort
    labels = [x for x in dict.fromkeys(a.obs.ctype) if isinstance(x, str) and x]
    assert icu_numeric_sort(labels) != sorted(labels)                 # ICU vs code point
    assert want['umap']['cat_default']['colour_limits'][:3] == ['9', '09', 'B cell']  # tie keeps appearance
    groups = list(dict.fromkeys(a.obs.cluster))
    assert groups != sorted(groups)                                   # R factor() sorts
    assert not np.isfinite(a.obsm['X_umap'].to_numpy()).all()        # R drops invalid coordinates
    const = np.full(np.count_nonzero(a.obs.cluster == 'c2'), np.expm1(.7))
    assert np.mean(const) != np.expm1(.7)                             # np.mean breaks constant genes


def _r_str_sort(tmp_path, labels):
    """stringr::str_sort(numeric = TRUE) in R under LC_ALL=C, for labels and their reverse."""
    (tmp_path / 'in.json').write_text(json.dumps(labels))     # ASCII JSON: \\u escapes -> UTF-8 in R
    script = ('x <- jsonlite::fromJSON("in.json"); Encoding(x) <- "UTF-8"; '
              'out <- list(a = stringr::str_sort(x, numeric = TRUE), b = stringr::str_sort(rev(x), numeric = TRUE)); '
              'invisible(Sys.setlocale("LC_CTYPE", "C.UTF-8")); '
              'writeLines(jsonlite::toJSON(out), "out.json", useBytes = TRUE)')
    proc = subprocess.run([RSCRIPT, '--vanilla', '-e', script], cwd=tmp_path, capture_output=True, text=True,
                          env=dict(os.environ, LC_ALL='C', LANG='C'))
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads((tmp_path / 'out.json').read_text(encoding='utf-8'))


def test_icu_numeric_sort_matches_stringr(tmp_path):
    """Randomised ASCII labels sorted by stringr::str_sort(numeric=TRUE) in R."""
    from sctidy.plotting._rplot_scales import icu_numeric_sort
    rng = np.random.default_rng(7)
    alphabet = list('abcXYZ019 _-.+()/') + ['0', '1', '2']
    labels = [''.join(rng.choice(alphabet, rng.integers(1, 6))) for _ in range(800)]
    labels += [chr(c) + s for c in range(32, 127) for s in ('a', 'A', '1', ' ')]
    want = _r_str_sort(tmp_path, labels)
    assert icu_numeric_sort(labels) == want['a']
    assert icu_numeric_sort(labels[::-1]) == want['b']


CJK_FIXED = ['T细胞', '巨噬细胞', 'T细胞2', 'T细胞10', 'T细胞02', 'CD4 T细胞', 'B细胞', 't细胞', '细胞', '细胞1',
             '细胞 1', '细胞10', '细胞2', '细胞_2', '細胞', '一', '龥', '㐀', '䶵', '_细胞', '(细胞)', 'NK细胞',
             '单核细胞', '单核细胞2', 'CD8+ T细胞', '树突状细胞', 'T', 'Z', '2', '10']


def test_icu_numeric_sort_cjk_matches_stringr(tmp_path):
    """Chinese, mixed ASCII+Chinese and digits after Han (URO + Ext-A) equal R str_sort exactly."""
    from sctidy.plotting._rplot_scales import icu_numeric_sort
    rng = np.random.default_rng(11)
    han = [chr(c) for c in rng.choice(np.r_[0x4E00:0xA000, 0x3400:0x4DC0], 60, replace=False)]
    alphabet = han[:12] + list('aZ09 _.-')
    labels = CJK_FIXED + han + [''.join(rng.choice(alphabet, rng.integers(1, 6))) for _ in range(500)]
    want = _r_str_sort(tmp_path, labels)
    with warnings.catch_warnings():
        warnings.simplefilter('error')                                 # exact branch: no fallback warning
        assert icu_numeric_sort(labels) == want['a']
        assert icu_numeric_sort(labels[::-1]) == want['b']


def test_icu_han_table_matches_stringr(tmp_path):
    """The bundled Han rank table is R's str_sort of every URO + Ext-A character."""
    from sctidy._utils.icu_han_order import HAN_ORDER
    script = ('x <- intToUtf8(c(0x4E00:0x9FFF, 0x3400:0x4DBF), multiple = TRUE); '
              'writeLines(as.character(utf8ToInt(paste(stringr::str_sort(x, numeric = TRUE), collapse = ""))), '
              '"out.txt")')
    proc = subprocess.run([RSCRIPT, '--vanilla', '-e', script], cwd=tmp_path, capture_output=True, text=True,
                          env=dict(os.environ, LC_ALL='C', LANG='C'))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert [ord(c) for c in HAN_ORDER] == [int(v) for v in (tmp_path / 'out.txt').read_text().split()]


# Characters outside printable ASCII and CJK URO/Ext-A: deterministic codepoint fallback + one warning.
# R (ICU root) differs: full-width forms sort with their ASCII equivalents, accented Latin with the
# base letter, Greek after Latin but before Han; the fallback puts them all after Han by codepoint.
FALLBACK = ['T细胞', 'Ｔ细胞', 'ｂ', 'b', '１０', '2', '（', 'Ä', 'é', 'α', 'γδ T', 'T cell', '巨噬细胞']


def test_icu_numeric_sort_fallback_warns(tmp_path):
    from sctidy.plotting._rplot_scales import icu_numeric_sort
    with pytest.warns(UserWarning, match='may differ from R') as rec:
        got = icu_numeric_sort(FALLBACK)
    assert len(rec) == 1
    with pytest.warns(UserWarning, match='may differ from R'):
        assert icu_numeric_sort(FALLBACK[::-1]) == got                 # deterministic, no input-order effect
    want = _r_str_sort(tmp_path, FALLBACK)['a']
    exact = [v for v in got if all(ord(c) < 127 or 0x3400 <= ord(c) <= 0x4DBF or 0x4E00 <= ord(c) <= 0x9FFF
                                   for c in v)]
    assert exact == [v for v in want if v in exact]                    # ASCII/CJK subset keeps R's relative order
    assert got != want                                                 # documented difference (record, not parity)
    print('R      :', want)
    print('Python :', got)


def test_lab_colour_ramp_matches_scales(tmp_path):
    """scales::colour_ramp / pal_seq_gradient / viridis_pal()(256) gradients, exact hex."""
    from sctidy.plotting._rplot_scales import R_VIRIDIS_256, r_colour_ramp
    rng = np.random.default_rng(11)
    x = np.r_[rng.random(1500), 0., 1., .5]
    sets = [['#D3D3D3', '#0000FF'], ['#000000', '#FF0000', '#FFFF00'], list(R_VIRIDIS_256),
            ['#' + ''.join(f'{v:02X}' for v in rng.integers(0, 256, 3)) for _ in range(5)]]
    (tmp_path / 'in.json').write_text(json.dumps({'x': x.tolist(), 'sets': sets}))
    script = ('d <- jsonlite::fromJSON("in.json", simplifyVector = FALSE); x <- unlist(d$x); '
              'out <- lapply(d$sets, function(cc) scales::colour_ramp(unlist(cc))(x)); '
              'out$viridis <- substr(scales::viridis_pal()(256), 1, 7); '
              'out$seq <- scales::pal_seq_gradient("lightgrey", "blue")(x); '
              'writeLines(jsonlite::toJSON(out), "out.json")')
    proc = subprocess.run([RSCRIPT, '--vanilla', '-e', script], cwd=tmp_path, capture_output=True, text=True,
                          env=dict(os.environ, LC_ALL='C', LANG='C'))
    assert proc.returncode == 0, proc.stderr[-2000:]
    want = json.loads((tmp_path / 'out.json').read_text())
    assert list(R_VIRIDIS_256) == want['viridis']
    for i, cc in enumerate(sets):
        assert r_colour_ramp(cc)(x) == want[str(i + 1)] if str(i + 1) in want else want[i]
    assert r_colour_ramp(['#D3D3D3', '#0000FF'])(x) == want['seq']
