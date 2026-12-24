"""R oracle: sc_spatial_plotting (prepare/plot_spatial) vs the unchanged
r_scripts/plot_spatial.R (Seurat 6.0.1, R 4.6.2 trial environment; tmp
files only, synthetic data only).

Plot parity means the COMPUTED plot data and specification, not pixels. R
walks the returned patchwork (dims from ggplot2::wrap_dims, order) and, per
ggplot, extracts ggplot_build() layer data (x, y, colour/fill, alpha, PANEL),
facet layout, scale limits / mapped colours, labels, coord ratio, y
transform, panel ranges, legend position and blanked theme items; for the
native image path also the GeomSpatial image size, spot size (npc) and the
image viewport. Python builds every plotnine figure (deepcopy + _build) and
compares the same items. Strings / order / NA / colours exact; floats rtol
1e-10. R runs with LC_ALL=C (base sort() and facet order are code point).

Fallback: the metadata-coordinate branch (object without image). Native: a
VisiumV2 slice from Read10X_Image (lowres or hires PNG + scalefactors) and
the same pixels / scale factors in AnnData uns['spatial']; ``nw`` is a
non-square (48 x 80) lowres image for Seurat's crop = FALSE facet panels.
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

from sctidy.spatial import spatial_plots as ssp
from sctidy.spatial.spatial_plots import plot_spatial, prepare_spatial

RSCRIPT = _paths.RSCRIPT
R_SCRIPT = _paths.r_script('plot_spatial.R')
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_SCRIPT.exists()),
                                reason='reference R or r_scripts missing')
N = 30
CELLS = [f'BC{i:02d}' for i in range(1, N + 1)]
LOWRES, HIRES, SPOT = 0.0457, 0.0914, 89.56
GREYS = ['#111111', '#222222', '#333333', '#444444', '#555555']


def _data(seed=20261122):
    rng = np.random.default_rng(seed)
    ct = rng.choice(['b', 'a', 'C', 'c'], N)
    ctm = ct.astype(object).copy()
    ctm[[2, 9]] = ''
    ctm[[4, 17]] = None
    sp = rng.choice(['s2', 's1', 'S0'], N)
    spm = sp.astype(object).copy()
    spm[[6, 21]] = None
    X, Y = rng.uniform(0, 10, N), rng.uniform(0, 6, N)
    X[3], Y[11] = np.nan, np.inf
    score = rng.uniform(0, 1, N)
    score[8] = np.nan
    obs = pd.DataFrame({
        'X': X, 'Y': Y, 'ct': ct, 'ctm': ctm,
        'ctf': pd.Categorical(rng.choice(['b', 'a', 'c'], N), categories=['z', 'b', 'a', 'c']),
        'sp': sp, 'spm': spm,
        'spf': pd.Categorical(rng.choice(['t2', 't1'], N), categories=['t2', 't3', 't1']),
        'score': score, 'scorec': np.round(rng.uniform(-1, 2, N), 6),
    }, index=CELLS)
    expr = np.vstack([np.round(rng.gamma(1.2, 1.1, N) * (rng.uniform(size=N) > .25), 6),
                      np.round(rng.uniform(0, 3, N), 6), np.full(N, 1.25)])
    full = np.column_stack([rng.integers(60, 990, N), rng.integers(60, 990, N)]).astype(float)  # col, row
    low = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)
    high = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
    return obs, ['G1', 'G2', 'G3'], expr, full, low, high


def _wide():
    return np.random.default_rng(20261127).integers(0, 256, (48, 80, 3), dtype=np.uint8)


def _anndata():
    obs, genes, expr, full, low, high = _data()
    a = ad.AnnData(expr.T.copy(), obs=obs.copy(), var=pd.DataFrame(index=genes))
    a.obsm['spatial'] = full.copy()
    a.uns['spatial'] = {'slice1': {
        'images': {'lowres': low.astype(float) / 255., 'hires': high.astype(float) / 255.},
        'scalefactors': {'tissue_lowres_scalef': LOWRES, 'tissue_hires_scalef': HIRES,
                         'spot_diameter_fullres': SPOT, 'fiducial_diameter_fullres': 144.6}}}
    return a


def _wide_anndata(a):
    w = a.copy()
    w.uns['spatial']['slice1']['images'] = {'lowres': _wide().astype(float) / 255.}
    return w


CASES = {
    # metadata-coordinate fallback (no image)
    'fb_ct': ('fb', dict(cell_type_column='ctm')),
    'fb_ct_split_sample': ('fb', dict(cell_type_column='ctm', split_by='sp', max_cell_count=20)),
    'fb_factor_named': ('fb', dict(cell_type_column='ctf', split_by='spf',
                                   color_values={'a': '#FF0000', 'q': '#00FF00'})),
    'fb_unnamed': ('fb', dict(cell_type_column='ct', color_values=GREYS, point_size=2, point_alpha=.5)),
    'fb_gene_order': ('fb', dict(features='G1', order=True, max_cell_count=25)),
    'fb_score_range': ('fb', dict(features='score', expression_range=[.2, .7],
                                  expression_colors=['#000000', 'yellow', '#FF0000'], split_by='sp')),
    'fb_multi_ncol': ('fb', dict(features=['G1', 'G2'], plot_n_columns=1)),
    'fb_multi3': ('fb', dict(features=['G1', 'G2', 'G3'], split_by='sp', max_cell_count=22)),
    'fb_facet_char': ('fb', dict(cell_type_column='ct', facet_column='sp')),
    'fb_facet_factor': ('fb', dict(features='score', facet_column='spf', max_cell_count=24)),
    'fb_title': ('fb', dict(features='G2', title='T2')),
    'fb_split_factor_gene': ('fb', dict(features='G1', split_by='spf')),
    'fb_na_split': ('fb', dict(cell_type_column='ct', split_by='spm')),
    # native Seurat image path (VisiumV2 slice)
    'nv_ct': ('nv', dict(cell_type_column='ct')),
    'nv_factor': ('nv', dict(cell_type_column='ctf')),
    'nv_named': ('nv', dict(cell_type_column='ct', color_values={'b': '#FF0000'})),
    'nv_unnamed': ('nv', dict(cell_type_column='ctf', color_values=GREYS[:3])),
    'nv_gene': ('nv', dict(features='G1')),
    'nv_score_title': ('nv', dict(features='scorec', title='Score')),
    'nv_const': ('nv', dict(features='G3')),
    'nv_split_ct': ('nv', dict(cell_type_column='ct', split_by='sp', max_cell_count=20)),
    'nv_split_named': ('nv', dict(cell_type_column='ct', split_by='sp', color_values={'a': '#FF0000'})),
    'nv_split_gene': ('nv', dict(features='G1', split_by='spf')),
    'nv_na_split': ('nv', dict(cell_type_column='ct', split_by='spm')),
    'nv_multi': ('nv', dict(features=['G1', 'G2', 'G3'], plot_n_columns=2)),
    'nv_multi_split': ('nv', dict(features=['G1', 'G2'], split_by='spf')),
    'nv_pt': ('nv', dict(features='G2', **{'pt.size.factor': 2.5})),
    'nh_hires': ('nh', dict(cell_type_column='ct', **{'image.scale': 'hires'})),
    # facet_column: R calls Seurat with crop = FALSE (whole-image panels, shared palette/limits)
    'nv_facet': ('nv', dict(cell_type_column='ct', facet_column='sp')),
    'nv_facet_factor': ('nv', dict(cell_type_column='ctf', facet_column='spf', max_cell_count=24)),
    'nv_facet_named': ('nv', dict(cell_type_column='ct', facet_column='sp', color_values={'a': '#FF0000'})),
    'nv_facet_gene': ('nv', dict(features='G1', facet_column='spf')),
    'nv_facet_range': ('nv', dict(features='scorec', facet_column='sp', expression_range=[0, 1],
                                  expression_colors=['#000000', 'yellow', '#FF0000'])),
    'nv_facet_multi': ('nv', dict(features=['G1', 'G2'], facet_column='sp')),
    'nw_facet': ('nw', dict(cell_type_column='ct', facet_column='sp')),
    'nw_facet_gene': ('nw', dict(features='G2', facet_column='spf')),
}
# R runs these but silently ignores an argument or draws invalid levels; Python raises.
REJECTED = {
    'fb_multi_title': ('fb', dict(features=['G1', 'G2', 'G3'], split_by='sp', max_cell_count=22,
                                  title='ignored'), 'fb_multi3'),
    'nv_ignored_range': ('nv', dict(features='G1', expression_range=[0, 1],
                                    expression_colors=['#000000', '#FFFFFF']), 'nv_gene'),
    'nv_ignored_order': ('nv', dict(features='G1', order=True, point_size=3, point_alpha=.2), 'nv_gene'),
    'nv_split_title': ('nv', dict(cell_type_column='ct', split_by='sp', title='T'), None),
    'nv_missing_ct': ('nv', dict(cell_type_column='ctm'), None),
    'nv_facet_title': ('nv', dict(cell_type_column='ct', facet_column='sp', title='T'), None),
    # several features: R recurses with split_by only (crop = TRUE), dropping the range
    'nv_facet_multi_range': ('nv', dict(features=['G1', 'G2'], facet_column='sp', expression_range=[0, 1]),
                             'nv_facet_multi'),
}
ERRORS = {
    'both': ('fb', dict(cell_type_column='ct', features='G1')),
    'neither': ('fb', dict()),
    'colors_feature': ('fb', dict(features='G1', color_values=['#000000'])),
    'range_ct': ('fb', dict(cell_type_column='ct', expression_range=[0, 1])),
    'range_bad': ('fb', dict(features='G1', expression_range=[1, 0])),
    'alpha_big': ('fb', dict(cell_type_column='ct', point_alpha=1.1)),
    'size_zero': ('fb', dict(cell_type_column='ct', point_size=0)),
    'few_colors': ('fb', dict(cell_type_column='ct', color_values=GREYS[:2])),
    'bad_color': ('fb', dict(cell_type_column='ct', color_values=['#000000', 'notacolour', '#111111',
                                                                  '#222222'])),
    'no_match': ('fb', dict(cell_type_column='ct', color_values={'q': '#000000'})),
    'one_color_ramp': ('fb', dict(features='G1', expression_colors=['#000000'])),
    'facet_missing': ('fb', dict(cell_type_column='ct', facet_column='spm')),
    'facet_split_conflict': ('fb', dict(cell_type_column='ct', facet_column='sp', split_by='spf')),
    'ncol_zero': ('fb', dict(features=['G1', 'G2'], plot_n_columns=0)),
}

R_TEMPLATE = r'''
suppressPackageStartupMessages({library(Seurat); library(jsonlite); library(ggplot2); library(Matrix)})
source("@SCRIPT@")
num <- function(v) ifelse(is.na(v) & !is.nan(v), "NA", ifelse(is.nan(v), "NaN", sprintf("%.17g", v)))
txt <- function(v) ifelse(is.na(v), "NA", as.character(v))
enc <- function(df) {
  df <- as.data.frame(df, check.names = FALSE)
  list(columns = names(df), values = lapply(df, function(v) {
    if (is.factor(v)) v <- as.character(v)
    if (is.double(v)) num(v) else txt(v)
  }))
}
lab1 <- function(v) if (is.null(v)) "NULL" else as.character(v)
obs <- read.delim("obs.tsv", stringsAsFactors = FALSE, check.names = FALSE, na.strings = "<NA>",
                  colClasses = "character")
types <- fromJSON("types.json", simplifyVector = FALSE)
md <- data.frame(row.names = obs$cell, check.names = FALSE, x = seq_len(nrow(obs)))[, 0, drop = FALSE]
for (nm in names(types)) {
  t <- types[[nm]]; v <- obs[[nm]]
  md[[nm]] <- switch(t$type, factor = factor(v, levels = unlist(t$levels)),
                     double = as.numeric(v), character = v)
}
ex <- as.matrix(read.delim("expr.tsv", check.names = FALSE, row.names = 1))
mk <- function(cells) {
  m <- Matrix(ex[, cells, drop = FALSE], sparse = TRUE)
  s <- suppressWarnings(CreateSeuratObject(m, meta.data = md[cells, , drop = FALSE], assay = "Spatial"))
  LayerData(s, assay = "Spatial", layer = "data") <- m
  s
}
vis <- function(dir, image) {
  s <- mk(obs$cell)
  im <- Read10X_Image(dir, image.name = image, assay = "Spatial", slice = "slice1")
  s[["slice1"]] <- im[Cells(s)]
  s
}
objects <- list(fb = mk(obs$cell), nv = vis("spatial", "tissue_lowres_image.png"),
                nh = vis("spatial", "tissue_hires_image.png"),
                nw = vis("spatial_wide", "tissue_lowres_image.png"))
pick <- function(d, keep) d[intersect(keep, names(d))]
leaf <- function(g, native) {
  b <- ggplot_build(g)
  th <- ggplot2:::plot_theme(g)
  l <- get_labs(g)
  sc <- function(aes) {
    s <- b$plot$scales$get_scales(aes)
    if (is.null(s)) return("NULL")
    lim <- s$get_limits()
    out <- list(discrete = s$is_discrete(), limits = if (is.numeric(lim)) num(lim) else txt(lim))
    if (s$is_discrete()) out$mapped <- txt(s$map(lim))
    out
  }
  blank <- function(k) inherits(th[[k]], "element_blank")
  pp <- b$layout$panel_params[[1]]
  out <- list(
    geoms = unname(vapply(g$layers, function(x) class(x$geom)[1], "")),
    data = enc(pick(b$data[[1]], c("x", "y", "colour", "fill", "alpha", "PANEL"))),
    layout = enc(b$layout$layout[, intersect(c("PANEL", "ROW", "COL", "split_value"),
                                             names(b$layout$layout)), drop = FALSE]),
    facet = class(g$facet)[1],
    scales = list(colour = sc("colour"), fill = sc("fill")),
    labs = sapply(c("title", "colour", "fill"), function(k) lab1(l[[k]]), simplify = FALSE),
    coord = class(g$coordinates)[1],
    ratio = num(if (is.null(g$coordinates$ratio)) NA_real_ else g$coordinates$ratio),
    ytrans = lab1(b$plot$scales$get_scales("y")$trans$name),
    xrange = num(pp$x.range), yrange = num(pp$y.range),
    legend = lab1(th$legend.position),
    blank = sapply(c("panel.background", "axis.text.x", "axis.text.y", "axis.title.x", "axis.title.y",
                     "axis.ticks.x", "axis.ticks.y", "axis.line.x", "axis.line.y"), blank, simplify = FALSE),
    aes_params = lapply(g$layers[[1]]$aes_params, function(v) if (is.numeric(v)) num(v) else txt(v)))
  if (native) {
    gp <- g$layers[[1]]$geom_params
    out$crop <- gp$crop; out$image_scale <- gp$image.scale
    out$img_dim <- dim(gp$image)
    gt <- ggplotGrob(g); pan <- gt$grobs[[which(gt$layout$name == "panel")]]
    spg <- pan$children[[grep("geom_spatial", names(pan$children))]]
    pts <- spg$children[[length(spg$children)]]
    vp <- spg$children[[1]]$vp
    out$pts_size <- num(as.numeric(pts$size)); out$pts_lwd <- num(pts$gp$lwd)
    out$img_vp <- num(c(as.numeric(vp$x), as.numeric(vp$y), as.numeric(vp$width), as.numeric(vp$height)))
  }
  out
}
walk <- function(p, native) {
  if (inherits(p, "patchwork")) {
    n <- length(p)
    items <- lapply(seq_len(n), function(i) walk(p[[i]], native))
    if (n == 1) return(items[[1]])
    lay <- p$patches$layout
    return(list(kind = "grid", n = n, dims = ggplot2::wrap_dims(n, lay$nrow, lay$ncol),
                byrow = lab1(lay$byrow), items = items))
  }
  list(kind = "plot", plot = leaf(p, native))
}
cases <- fromJSON("cases.json", simplifyVector = FALSE)
res <- list()
for (nm in names(cases)) {
  cs <- cases[[nm]]
  args <- lapply(cs$args, function(v) if (is.list(v)) unlist(v) else v)
  warns <- character()
  r <- withCallingHandlers(tryCatch({
    p <- do.call(plot_spatial, c(list(objects[[cs$object]]), args))
    list(ok = TRUE, tree = walk(p, cs$object != "fb"))
  }, error = function(e) list(ok = FALSE, error = conditionMessage(e))),
  message = function(m) invokeRestart("muffleMessage"),
  warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") })
  r$warnings <- warns[!grepl("^Not validating", warns)]
  res[[nm]] <- r
}
# set.seed(42) on the hidden native split title: it lands on an undrawn plot_filler
p <- suppressWarnings(suppressMessages(plot_spatial(objects$nv, cell_type_column = "ct",
                                                           split_by = "sp", title = "T")))
filler <- list(top_class = class(p)[1], top_title = lab1(p$labels$title))
set.seed(42); s1 <- sample.int(12, 8)
set.seed(7); s2 <- sample.int(70000, 5)
set.seed(42); s3 <- sample.int(1e7 + 1, 6)
set.seed(2147483647); s4 <- sample.int(5, 5)
set.seed(42); s5 <- sample.int(30, 20)
aux <- list(samples = list(a = s1, b = s2, c = s3, d = s4, e = s5), filler = filler,
            spatial_colors = Seurat:::SpatialColors(100),
            viridis = scales::viridis_pal()(256),
            hue = lapply(1:7, function(n) scales::hue_pal()(n)),
            wrap = lapply(1:20, function(n) ggplot2::wrap_dims(n)),
            wrap_ncol = lapply(1:12, function(n) lapply(1:4, function(k) ggplot2::wrap_dims(n, NULL, k))))
write_json(list(cases = res, aux = aux), "out.json", auto_unbox = FALSE, digits = NA, null = "null")
'''


def _write(d):
    from PIL import Image
    obs, genes, expr, full, low, high = _data()
    types, o = {}, pd.DataFrame(index=obs.index)
    for c in obs.columns:
        v = obs[c]
        if isinstance(v.dtype, pd.CategoricalDtype):
            types[c] = {'type': 'factor', 'levels': list(v.cat.categories)}
        elif pd.api.types.is_float_dtype(v.dtype):
            types[c] = {'type': 'double'}
        else:
            types[c] = {'type': 'character'}

        def text(x, kind=types[c]['type']):
            if x is None or (isinstance(x, float) and np.isnan(x) and kind != 'double'):
                return '<NA>'
            if isinstance(x, float):
                return 'NaN' if np.isnan(x) else ('Inf' if np.isposinf(x) else repr(x))
            return str(x)
        o[c] = [text(x) for x in v.astype(object)]
    o.insert(0, 'cell', obs.index)
    o.to_csv(d / 'obs.tsv', sep='\t', index=False)
    (d / 'types.json').write_text(json.dumps(types))
    pd.DataFrame(expr, index=genes, columns=CELLS).map(repr).to_csv(d / 'expr.tsv', sep='\t')
    sp = d / 'spatial'
    sp.mkdir()
    Image.fromarray(low).save(sp / 'tissue_lowres_image.png')
    Image.fromarray(high).save(sp / 'tissue_hires_image.png')
    wide = d / 'spatial_wide'
    wide.mkdir()
    Image.fromarray(_wide()).save(wide / 'tissue_lowres_image.png')
    for folder in (sp, wide):
        (folder / 'scalefactors_json.json').write_text(json.dumps({
            'tissue_hires_scalef': HIRES, 'tissue_lowres_scalef': LOWRES,
            'fiducial_diameter_fullres': 144.6, 'spot_diameter_fullres': SPOT}))
        pd.DataFrame({'barcode': CELLS, 'in_tissue': 1, 'array_row': np.arange(N), 'array_col': np.arange(N),
                      'pxl_row_in_fullres': full[:, 1].astype(int),
                      'pxl_col_in_fullres': full[:, 0].astype(int)}
                     ).to_csv(folder / 'tissue_positions.csv', index=False)
    cases = {k: {'object': v[0], 'args': v[1]} for k, v in {**CASES, **ERRORS}.items()}
    cases.update({k: {'object': v[0], 'args': v[1]} for k, v in REJECTED.items()})
    (d / 'cases.json').write_text(json.dumps(cases))


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('seurat_spatial_oracle')
    _write(tmp)
    (tmp / 'oracle.R').write_text(R_TEMPLATE.replace('@SCRIPT@', str(R_SCRIPT)))
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp, capture_output=True, text=True,
                          env=dict(os.environ, LC_ALL='C', LANG='C'))
    if proc.returncode and 'there is no package' in proc.stderr:
        pytest.skip('R packages missing: ' + proc.stderr[-300:])
    assert proc.returncode == 0, proc.stderr[-4000:]
    return _anndata(), json.loads((tmp / 'out.json').read_text())


# ---------------------------------------------------------------- helpers
def _frame(enc):
    return pd.DataFrame({c: enc['values'][c] for c in enc['columns']}, columns=enc['columns'])


def _floats(values):
    return np.array([np.nan if v in ('NA', 'NaN') else float(v) for v in values], dtype=float)


def _close(got, exp, label):
    got = np.asarray(got, dtype=float)
    exp = _floats(exp)
    assert got.shape == exp.shape, label
    np.testing.assert_allclose(got, exp, rtol=1e-10, atol=0, equal_nan=True, err_msg=label)


def _colour(v):
    if v is None or (not isinstance(v, str) and pd.isna(v)) or v == 'NA':
        return 'NA'
    return matplotlib.colors.to_hex(v, keep_alpha=False).upper()


def _split(kw):
    """R case arguments -> (prepare kwargs, plot kwargs, native?)."""
    kw = dict(kw)
    plot_keys = ('point_size', 'point_alpha', 'color_values', 'expression_range', 'expression_colors',
                 'plot_n_columns', 'title')
    plot = {k: kw.pop(k) for k in plot_keys if k in kw}
    visium = {}
    if 'pt.size.factor' in kw:
        visium['pt_size_factor'] = kw.pop('pt.size.factor')
    if 'image.scale' in kw:
        visium['image_scale'] = kw.pop('image.scale')
    features = kw.get('features')
    if features is not None:
        names = [features] if isinstance(features, str) else features
        kw['source'] = 'obs' if all(n in ('score', 'scorec') for n in names) else 'X'
    return kw, plot, visium


def _python(a, obj, kw):
    prep, plot, visium = _split(kw)
    if obj == 'fb':
        prepared = prepare_spatial(a, coordinate_columns=['X', 'Y'], **prep)
        return plot_spatial(prepared, y_direction='up', **plot)
    if obj == 'nw':
        a = _wide_anndata(a)
    prepared = prepare_spatial(a, coordinate_key='spatial',
                                      visium={'library_id': 'slice1', **visium}, **prep)
    return plot_spatial(prepared, **plot)


def _palette_domain(a, kw, native, limits):
    """Category levels whose order assigns the default palette (production rule)."""
    col = kw.get('cell_type_column')
    if not native or col is None:
        return limits
    series = a.obs[col]
    factor = isinstance(series.dtype, pd.CategoricalDtype)
    if 'facet_column' not in kw and kw.get('color_values') is None:
        return list(series.cat.categories) if factor else limits
    mask = np.ones(len(series), dtype=bool)
    maximum = kw.get('max_cell_count', 200000)
    if len(series) > maximum:
        mask[:] = False
        from sctidy._r.random import _r_sample
        mask[_r_sample(len(series), maximum, kw.get('random_seed', 42))] = True
    present = set(pd.Series(series.astype(object).to_numpy()[mask]).dropna())
    if factor:
        return [v for v in series.cat.categories if v in present]
    return sorted(present)


def _expected_colours(limits, color_values, domain=None):
    """Python default palette (topic_regulatory over domain) with explicit overrides."""
    from sctidy.plotting.palettes import sctidy_palette
    domain = list(limits if domain is None else domain)
    palette = dict(zip(domain, sctidy_palette(len(domain), 'topic_regulatory')))
    if color_values is not None:
        if isinstance(color_values, dict):
            palette.update({k: _colour(v) for k, v in color_values.items() if k in palette})
        else:
            values = [color_values] if isinstance(color_values, str) else list(color_values)
            palette.update({k: _colour(v) for k, v in zip(domain, values)})
    return [palette.get(level) for level in limits]


def compare_tree(out, tree, label, native, *, color_values=None, domain=None):
    if tree['kind'] == ['grid']:
        assert hasattr(out, 'panel_plots'), f'{label}: R returned a {tree["n"]}-plot patchwork'
        assert [len(out.panel_plots)] == tree['n'], label
        assert list(out.dims) == tree['dims'] and tree['byrow'] == ['NULL'], f'{label}.dims'
        for i, (item, sub) in enumerate(zip(out.panel_plots, tree['items'])):
            compare_tree(item, sub, f'{label}[{i}]', native, color_values=color_values,
                         domain=domain)
        return
    assert not hasattr(out, 'panel_plots'), f'{label}: R returned one ggplot'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        b = copy.deepcopy(out)
        b._build()
    compare_leaf(b, tree['plot'], label, native, color_values=color_values, domain=domain)


def compare_leaf(b, w, label, native, *, color_values=None, domain=None):
    aes = 'fill' if native else 'colour'
    py_aes = 'fill' if native else 'color'
    assert [type(l.geom).__name__ for l in b.layers] == [
        'geom_spatial' if native else 'geom_point'], label
    assert w['geoms'] == ['GeomSpatial' if native else 'GeomScattermore'], label
    # ggplot2 keeps built rows in input order; plotnine groups them by PANEL. Each
    # panel is drawn separately, so rows are compared panel by panel, in order.
    r = _frame(w['data'])
    r = r.iloc[np.argsort(r.PANEL.astype(int).to_numpy(), kind='stable')].reset_index(drop=True)
    py = b.layers[0].data
    py = py.iloc[np.argsort(py.PANEL.astype(int).to_numpy(), kind='stable')].reset_index(drop=True)
    assert len(py) == len(r), f'{label}.n'
    _close(py.x, r.x, f'{label}.x')
    _close(py.y, r.y, f'{label}.y')
    _close(py.alpha, r.alpha, f'{label}.alpha')
    assert [str(v) for v in py.PANEL] == list(r.PANEL), f'{label}.PANEL'
    other = 'colour' if native else 'fill'
    assert w['scales'][other] == ['NULL'], label
    sc, ws = b.scales.get_scales(py_aes), w['scales'][aes]
    py_cols = [_colour(c) for c in py[py_aes]]
    r_cols = [_colour(c) for c in r[aes]]
    if ws['discrete'] == [True]:
        limits = [str(v) for v in sc.final_limits]
        assert limits == ws['limits'], f'{label}.limits'
        expected_mapped = _expected_colours(limits, color_values,
                                            domain=limits if domain is None else domain)
        actual_mapped = [_colour(c) for c in sc.map(np.array(limits, dtype=object))]
        assert actual_mapped == expected_mapped, (
            f'{label}.mapped: got {actual_mapped}, expected {expected_mapped}, '
            f'limits={limits}, domain={domain}, r_mapped={[_colour(c) for c in ws["mapped"]]}')
        # Layer colours follow R's level -> colour mapping, translated to the Python palette.
        translation = {}
        for r_col, py_col in zip(ws['mapped'], expected_mapped):
            translation.setdefault(_colour(r_col), py_col)
        assert py_cols == [translation.get(c, c) for c in r_cols], f'{label}.{aes}'
    else:
        assert py_cols == r_cols, f'{label}.{aes}'
        _close(sc.final_limits, ws['limits'], f'{label}.limits')
    labs = w['labs']
    assert (b.labels.title if b.labels.title is not None else 'NULL') == labs['title'][0], f'{label}.title'
    assert sc.name == labs[aes][0], f'{label}.legend_title'
    # facets
    facet = type(b.facet).__name__
    assert facet == {'FacetNull': 'facet_null', 'FacetWrap': 'facet_wrap'}[w['facet'][0]], label
    lay = _frame(w['layout'])
    got = b.layout.layout
    assert [str(v) for v in got.PANEL] == list(lay.PANEL), f'{label}.layout'
    assert [str(v) for v in got.ROW] == list(lay.ROW) and [str(v) for v in got.COL] == list(lay.COL), label
    if 'split_value' in lay:
        assert [ssp._split_labeller(str(v)) for v in got.Split] == list(lay.split_value), f'{label}.facets'
    assert w['coord'] == ['CoordCartesian'] and type(b.coordinates).__name__ == 'coord_fixed', label
    _close([b.coordinates.ratio], w['ratio'], f'{label}.ratio')
    yscale = b.scales.get_scales('y')
    ytrans = getattr(yscale, 'trans', None) or 'identity'
    assert [ytrans if isinstance(ytrans, str) else type(ytrans).__name__] == w['ytrans'], label
    _close(b.layout.panel_params[0].x.range, w['xrange'], f'{label}.xrange')
    _close(b.layout.panel_params[0].y.range, w['yrange'], f'{label}.yrange')
    assert b.theme.getp('legend_position') == w['legend'][0], f'{label}.legend'
    for key, flag in w['blank'].items():          # every element R blanks is blank here
        name = key.replace('.', '_').replace('axis_ticks_', 'axis_ticks_major_')
        if flag[0]:
            assert b.theme.T.is_blank(name), f'{label}.{key} should be blank'
    if native:
        geom = b.layers[0].geom
        _close([geom.spot_size_npc], w['pts_size'][:1], f'{label}.spot')
        assert set(w['pts_size']) == {w['pts_size'][0]} and set(w['pts_lwd']) == {'NA'}, label
        assert w['crop'] == [geom.crop], label
        x0, x1, y0, y1 = geom.image_extent
        assert [x1, -y0] == w['img_dim'][:2][::-1], f'{label}.img_dim'
        # crop = FALSE: GeomSpatial maps spots and image through the unexpanded image
        # range, not the coordinate panel range (geom.draw_range is what Python draws).
        xr, yr = geom.draw_range or (b.layout.panel_params[0].x.range, b.layout.panel_params[0].y.range)
        vp = [(x0 - xr[0]) / (xr[1] - xr[0]), (y1 - yr[0]) / (yr[1] - yr[0]),
              (x1 - x0) / (xr[1] - xr[0]), (y1 - y0) / (yr[1] - yr[0])]
        _close(vp, w['img_vp'], f'{label}.image_viewport')
    else:
        assert set(w['aes_params']) == {'alpha'}, label


# ---------------------------------------------------------------- tests
@pytest.mark.parametrize('name', list(CASES))
def test_spatial_matches_r(oracle, name):
    a, want = oracle
    r = want['cases'][name]
    assert r['ok'] == [True], r.get('error')
    obj, kw = CASES[name]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        before = a.copy()
        out = _python(a, obj, kw)
    assert [str(w.message) for w in caught if issubclass(w.category, UserWarning)] == r['warnings']
    native = obj != 'fb'
    domain = _palette_domain(a, kw, native, None)
    compare_tree(out, r['tree'], name, native, color_values=kw.get('color_values'), domain=domain)
    # inputs untouched
    pd.testing.assert_frame_equal(a.obs, before.obs)
    np.testing.assert_array_equal(a.obsm['spatial'], before.obsm['spatial'])


@pytest.mark.parametrize('name', list(REJECTED))
def test_r_ignored_or_invalid_options_raise(oracle, name):
    a, want = oracle
    obj, kw, same_as = REJECTED[name]
    r = want['cases'][name]
    assert r['ok'] == [True], name                         # R runs without an error ...
    with pytest.raises(ValueError):
        _python(a, obj, kw)
    if same_as is not None:                                # ... ignoring the option entirely
        assert r['tree'] == want['cases'][same_as]['tree'], name


def test_r_quirks_behind_rejections(oracle):
    a, want = oracle
    titles = [i['plot']['labs']['title'][0] for i in want['cases']['nv_split_title']['tree']['items']]
    assert 'T' not in titles                               # split title is never drawn
    assert want['aux']['filler'] == {'top_class': ['patchwork'], 'top_title': ['T']}
    lim = want['cases']['nv_missing_ct']['tree']['plot']['scales']['fill']['limits']
    assert lim == ['', 'C', 'a', 'b', 'c', 'NA']           # blank and NA drawn as levels
    facet = want['cases']['nv_facet_title']['tree']['items'][0]['plot']
    assert facet['crop'] == [False] and 'T' not in [i['plot']['labs']['title'][0]
                                                    for i in want['cases']['nv_facet_title']['tree']['items']]


@pytest.mark.parametrize('name', list(ERRORS))
def test_r_errors_are_python_errors(oracle, name):
    a, want = oracle
    assert want['cases'][name]['ok'] == [False], name
    obj, kw = ERRORS[name]
    with pytest.raises(ValueError):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _python(a, obj, kw)


def test_r_sampler_palettes_and_grid_dims(oracle):
    _, want = oracle
    aux = want['aux']
    calls = {'a': (12, 8, 42), 'b': (70000, 5, 7), 'c': (10 ** 7 + 1, 6, 42), 'd': (5, 5, 2147483647),
             'e': (30, 20, 42)}
    for key, (n, size, seed) in calls.items():
        assert (ssp._r_sample(n, size, seed) + 1).tolist() == aux['samples'][key], key
    assert list(ssp._spatial_colors_100()) == aux['spatial_colors']
    assert [c + 'FF' for c in ssp.R_VIRIDIS_256] == aux['viridis']
    from sctidy.plotting._rplot_scales import r_hue_pal
    for n, hue in enumerate(aux['hue'], start=1):
        assert r_hue_pal(n) == hue, n
    from plotnine.facets.facet_wrap import wrap_dims
    assert [list(wrap_dims(n)) for n in range(1, 21)] == aux['wrap']
    for n, row in enumerate(aux['wrap_ncol'], start=1):
        assert [list(wrap_dims(n, None, k)) for k in range(1, 5)] == row, n


def test_grid_pch21_npc_diameter(tmp_path):
    """GeomSpatial spot diameter: grid pch 21 at size s (npc) is 0.75 * s * viewport width."""
    script = r'''
m <- function(w, h) {
  f <- tempfile(fileext = ".png"); png(f, width = w, height = h, type = "cairo")
  grid::grid.newpage()
  grid::grid.points(grid::unit(0.5, "npc"), grid::unit(0.5, "npc"), pch = 21, size = grid::unit(0.5, "npc"),
                    gp = grid::gpar(col = "red", fill = "red", lwd = NA))
  dev.off(); px <- png::readPNG(f)
  red <- px[, , 1] > 0.9 & px[, , 2] < 0.2
  max(rowSums(red))
}
writeLines(as.character(c(m(400, 400), m(400, 200), m(200, 400))), "out.txt")
'''
    proc = subprocess.run([RSCRIPT, '--vanilla', '-e', script], cwd=tmp_path, capture_output=True, text=True,
                          env=dict(os.environ, LC_ALL='C', LANG='C'))
    if proc.returncode and ('png' in proc.stderr or 'cairo' in proc.stderr):
        pytest.skip('R png/cairo unavailable')
    assert proc.returncode == 0, proc.stderr
    widths = [int(v) for v in (tmp_path / 'out.txt').read_text().split()]
    for got, width in zip(widths, (400, 400, 200)):
        assert abs(got - 0.75 * 0.5 * width) <= 1.5, (got, width)


def test_oracle_design_is_discriminating(oracle):
    a, want = oracle
    # R sample() order differs from numpy and from sorted order
    r = ssp._r_sample(30, 20, 42)
    assert r.tolist() != sorted(r.tolist())
    assert r.tolist() != np.random.default_rng(42).choice(30, 20, replace=False).tolist()
    # fallback levels: first appearance, not sorted; facets: C sort, not first appearance
    fb = want['cases']['fb_ct']['tree']['plot']['scales']['colour']['limits']
    assert fb != sorted(fb) and fb == list(dict.fromkeys(a.obs.ctm[a.obs.ctm.ne('') & a.obs.ctm.notna()
                                                                   & np.isfinite(a.obs.X) & np.isfinite(a.obs.Y)]))
    lay = _frame(want['cases']['fb_ct_split_sample']['tree']['plot']['layout']).split_value.tolist()
    assert lay == sorted(lay) and lay != list(dict.fromkeys(a.obs.sp))
    # native factor hue spans unused categories; character levels are code-point sorted
    nvf = want['cases']['nv_factor']['tree']['plot']['scales']['fill']
    from sctidy.plotting._rplot_scales import r_hue_pal
    assert nvf['mapped'] == r_hue_pal(4)[1:] and nvf['discrete'] == [True]
    assert want['cases']['nv_ct']['tree']['plot']['scales']['fill']['limits'] == ['C', 'a', 'b', 'c']
    # missing split values form a final "NA" facet in the fallback
    assert _frame(want['cases']['fb_na_split']['tree']['plot']['layout']).split_value.tolist()[-1] == 'NA'
