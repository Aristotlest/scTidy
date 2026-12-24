"""R oracle: expression_violin vs the unchanged r_scripts/plot_expression_violin.R
(Seurat 6.0.1 / ggplot2 4.0.4 in the reference R environment, R 4.6.2, LC_ALL=C; tmp files only).

Parity means COMPUTED plot data and specification, not pixels. For every
ggplot (each patchwork subplot) R extracts ggplot_build() layer data -- violin
density/scaled/violinwidth incl. ggplot2 4.0 quantile rows, boxplot five-number
summaries/notches/outliers, median points, bracket segments and p-value texts
-- plus the PANEL layout, strip labels, per-panel x labels and y range, fill
mapping, titles/axis labels/captions and legend position; the stats table is
compared column by column (p-values and BH rtol 1e-10, labels exact).
geom_jitter/geom_point jitter layers are excluded (R RNG stream). Strings,
ordering, NA and colours are exact; floats rtol 1e-10 (violin densities from
the FFT also get an absolute floor of 1e-12 * max density per group).
"""
from tests import _paths
import copy
import json
import os
from pathlib import Path
import subprocess
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from sctidy.plotting import expression_violin as ev
from sctidy.plotting._rplot_scales import r_color_ramp_palette, r_hcl_colors, r_hue_pal
from sctidy.plotting.palettes import sctidy_palette

RSCRIPT = _paths.RSCRIPT
R_SOURCE = _paths.r_script('plot_expression_violin.R')
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_SOURCE.exists()),
                                reason='reference R or r_scripts missing')

GENES = ['G1', 'G2', 'G3', 'G4']
BATCH_LEVELS = ['unused', 'b2', 'b1']


def _cells(seed=20261122):
    """Synthetic cells: Chinese and whitespace-padded labels, NA/empty groups,
    a one-cell group, a sparse tied gene, a gene constant in two groups."""
    rng = np.random.default_rng(seed)
    sizes = {'T细胞': 60, 'B': 38, ' B ': 2, 'Mono': 30, 'NK': 12, 'DC': 1}
    groups = np.concatenate([[g] * k for g, k in sizes.items()] + [[None, '']])
    n = len(groups)
    order = rng.permutation(n)
    groups = groups[order]
    clean = np.array([(g or '').strip() for g in groups], dtype=object)
    shift = {'T细胞': 2.0, 'B': 1.0, 'Mono': 0.5, 'NK': 1.5, 'DC': 3.0, '': 0.0}
    g1 = np.array([shift[c] for c in clean]) + rng.normal(0, 1, n)          # no ties
    g2 = np.where(rng.random(n) < .45, 0., np.round(rng.gamma(2., 1., n), 1))  # ties
    g3 = np.where(np.isin(clean, ['Mono', 'NK']), 0., np.round(rng.normal(3, 1, n), 2))
    g4 = rng.normal(5, 2, n)
    x = np.column_stack([g1, g2, g3, g4])
    score = rng.normal(10, 3, n)
    score[clean == 'DC'] = np.nan                       # DC level dropped for 'score'
    score[rng.choice(n, 5, replace=False)] = np.nan
    obs = pd.DataFrame({'cluster': np.asarray(groups, dtype=object),
                        'score': score,
                        'sample': rng.choice(['s1', 's2', 's3'], n),
                        'batch': pd.Categorical(rng.choice(['b1', 'b2'], n), categories=BATCH_LEVELS)},
                       index=[f'c{i:03d}' for i in range(n)])
    return AnnData(x, obs=obs, var=pd.DataFrame(index=GENES))


def _bulk(seed=7):
    rng = np.random.default_rng(seed)
    groups = ['A'] * 6 + ['B'] * 5 + ['C'] * 6 + ['D'] * 3
    samples = [f'S{i:02d}' for i in range(len(groups))]
    rng.shuffle(samples)
    base = {'A': 3., 'B': 5., 'C': 4., 'D': 1.}
    ga = np.array([2 ** (base[g] + rng.normal(0, .7)) for g in groups])
    gb = np.round(np.array([2 ** (base[g] / 2 + rng.normal(0, .5)) for g in groups]), 0)    # ties
    gconst = np.full(len(groups), 8.)
    gfew = np.array([np.nan if g == 'B' and i % 5 else 2. + i for i, g in enumerate(groups)])  # B: 1 finite
    expr = pd.DataFrame({'gene': ['GA', 'GB', 'GCONST', 'GFEW'],
                         **{s: [ga[i], gb[i], gconst[i], gfew[i]] for i, s in enumerate(samples)}})
    meta = pd.DataFrame({'samples_': samples[::-1], 'groups_': groups[::-1],
                         'batch': pd.Categorical(rng.choice(['x2', 'x1'], len(groups))[::-1],
                                                 categories=['x2', 'x1', 'x0'])})
    meta.loc[meta.groups_.eq('C'), 'batch'] = 'x1'          # C absent from facet x2
    return expr, meta


SEURAT = {
    'one_gene': dict(features=['G1'], groupby='cluster',
                     comparisons=[('T细胞', 'B'), ('Mono', 'NK'), ('B', 'Mono')]),
    'three_genes': dict(features=['G1', 'G2', 'G3'], groupby='cluster',
                        comparisons=[('Mono', 'NK'), ('T细胞', 'B')], group_order=['NK', 'zz', 'T细胞']),
    'metadata_named_colours': dict(features=['score'], groupby='cluster', comparisons=[('B', 'NK')],
                                   color_values={'B': '#111111', 'Mono': '#222222', 'NK': '#333333',
                                                 'T细胞': '#444444', 'extra': '#555555'},
                                   point_size=.5, p_value_label_offset=.1),
    'unnamed_colours_cols': dict(features=['G4', 'G1'], groupby='cluster', plot_n_columns=1,
                                 color_values=['#AA0000', '#00AA00', '#0000AA', '#AAAA00', '#00AAAA']),
    'no_tests': dict(features=['G2'], groupby='cluster'),
}
SEURAT_FACET = {
    'facet_factor': dict(features=['G1', 'G3'], groupby='cluster', facet_column='batch',
                         comparisons=[('Mono', 'NK'), ('T细胞', 'DC'), ('B', 'T细胞')],
                         group_order=['Mono'], facet_n_columns=1),
    'facet_chr_colours': dict(features=['score'], groupby='cluster', facet_column='sample',
                              comparisons=[('B', 'Mono')],
                              color_values=['#AA0000', '#00AA00', '#0000AA', '#AAAA00', '#00AAAA']),
    'facet_no_tests': dict(features=['G2'], groupby='cluster', facet_column='sample'),
}
BULK = {
    'bulk_log': dict(features=['GA', 'alias', 'GMISSING', 'GCONST', 'GFEW'],
                     comparisons=[('A', 'B'), ('C', 'A')], feature_aliases={'alias': 'GB'},
                     group_order=['C', 'zz']),          # log_transform omitted: R and Python default TRUE
    'bulk_plain_colours': dict(features=['GB', 'GA'], comparisons=[('B', 'C')], log_transform=False,
                               plot_n_columns=1, p_value_label_offset=.3,
                               color_values={'C': '#123456', 'B': '#654321', 'Q': '#000000'}),
    'bulk_matrix': dict(features=['GA'], comparisons=[('A', 'B'), ('A', 'C'), ('B', 'C')],
                        log_transform=True, matrix=True),
}
BULK_FACET = {
    'bulk_facet': dict(features=['GA', 'GCONST'], comparisons=[('A', 'B'), ('B', 'C')],
                       facet_column='batch', group_order=['B']),           # default log_transform
    'bulk_facet_cols': dict(features=['GB', 'GA', 'GFEW'], comparisons=[('A', 'C')], facet_column='batch',
                            log_transform=False, plot_n_columns=2, facet_n_columns=2,
                            color_values={'A': '#0000FF', 'C': '#FF0000', 'B': '#00FF00'}),
}
# R errors must be Python ValueError/TypeError.
ERRORS = {
    'seurat_comparison_absent': ('seurat', dict(features=['G1'], groupby='cluster', comparisons=[('B', 'zz')])),
    'seurat_dup_features': ('seurat', dict(features=['G1', 'G1'], groupby='cluster')),
    'seurat_feature_missing': ('seurat', dict(features=['NOPE'], groupby='cluster')),
    'seurat_group_missing': ('seurat', dict(features=['G1'], groupby='nope')),
    'seurat_unnamed_colours_short': ('seurat', dict(features=['G1'], groupby='cluster',
                                                    color_values=['#000000', '#111111'])),
    'seurat_named_colours_partial': ('seurat', dict(features=['G1'], groupby='cluster',
                                                    color_values={'B': '#000000'})),
    'seurat_invalid_colour': ('seurat', dict(features=['G1'], groupby='cluster',
                                             color_values=['#000000', 'notacolour', '#000000', '#000000', '#000000'])),
    'seurat_bad_pair': ('seurat', dict(features=['G1'], groupby='cluster', comparisons=[('B',)])),
    'seurat_negative_point_size': ('seurat', dict(features=['G1'], groupby='cluster', point_size=-1)),
    'seurat_dup_group_order': ('seurat', dict(features=['G1'], groupby='cluster', group_order=['B', 'B'])),
    'bulk_missing_group': ('bulk', dict(features=['GA'], comparisons=[('A', 'Z')], log_transform=True)),
    'bulk_dup_pair': ('bulk', dict(features=['GA'], comparisons=[('A', 'B'), ('B', 'A')], log_transform=True)),
    'bulk_alias_duplicate': ('bulk', dict(features=['GA', 'x'], comparisons=[('A', 'B')], log_transform=True,
                                          feature_aliases={'x': 'GA'})),
    'bulk_negative_log': ('bulk_neg', dict(features=['GA'], comparisons=[('A', 'B')])),   # default log_transform
    'facet_na_labels': ('seurat', dict(features=['G1'], groupby='cluster', facet_column='sample_na')),
    'facet_missing_column': ('seurat', dict(features=['G1'], groupby='cluster', facet_column='nope')),
    'facet_unnamed_colours_short': ('seurat', dict(features=['G1'], groupby='cluster', facet_column='sample',
                                                   color_values=['#000000'])),
    'facet_n_columns_zero': ('bulk', dict(features=['GA'], comparisons=[('A', 'B')], facet_column='batch',
                                          facet_n_columns=0, log_transform=True)),
}
P_VALUES = [1.0, .5, .05, .0499999, 1e-4, 9.99e-5, 1.234e-4, 1.2345e-4, 1.5e-3, .0105, .995, 2.5e-10, .1 + .2,
            1 / 3, 123456., 1e5, 1.234e-5, .25, .00015, 2 / 3 * 1e-3, .999999, 1e-15, 4.4e-16]

R_TEMPLATE = r'''suppressPackageStartupMessages({library(Seurat); library(Matrix); library(jsonlite); library(ggplot2); library(patchwork)})
source("@SOURCE@")
`%||%` <- function(a, b) if (is.null(a)) b else a
# No encoding mark: under LC_ALL=C data and literal group names stay native bytes.
obs <- read.delim("obs.tsv", stringsAsFactors = FALSE, check.names = FALSE, na.strings = "NA")
x <- as.matrix(read.delim("x.tsv", check.names = FALSE, row.names = 1))
md <- data.frame(obs[-1], row.names = obs$cell, check.names = FALSE)
md$cluster[is.na(md$cluster) & obs$cluster %in% ""] <- ""
md$batch <- factor(md$batch, levels = @BATCH@)
m <- as(t(x), "dgCMatrix")
s <- suppressWarnings(CreateSeuratObject(counts = m, meta.data = md))
s <- SetAssayData(s, layer = "data", new.data = m)
bexpr <- read.delim("bulk_expr.tsv", stringsAsFactors = FALSE, check.names = FALSE)
bmeta <- read.delim("bulk_meta.tsv", stringsAsFactors = FALSE, check.names = FALSE)
bmeta$batch <- factor(bmeta$batch, levels = c("x2", "x1", "x0"))
bmat <- as.matrix(bexpr[-1]); rownames(bmat) <- bexpr$gene
bneg <- bexpr; bneg[1, 2] <- -1
num <- function(v) ifelse(is.na(v) & !is.nan(v), "NA", ifelse(is.nan(v), "NaN", ifelse(is.infinite(v), ifelse(v > 0, "Inf", "-Inf"), sprintf("%.17g", v))))
enc <- function(df) {
  df <- as.data.frame(df, check.names = FALSE)
  df <- df[!vapply(df, is.list, TRUE)]
  list(columns = names(df), values = lapply(df, function(v) {
    if (is.factor(v)) v <- as.character(v)
    if (is.double(v)) num(v) else ifelse(is.na(v), "NA", as.character(v))
  }))
}
lab1 <- function(v) if (is.null(v)) "NULL" else if (length(v) == 1 && is.na(v)) "NA" else as.character(v)
text_el <- function(th, name) {
  e <- calc_element(name, th)
  if (inherits(e, "ggplot2::element_blank") || inherits(e, "element_blank")) return("blank")
  list(size = num(e$size %||% NA), face = lab1(e$face), angle = num(e$angle %||% NA), hjust = num(e$hjust %||% NA))
}
build1 <- function(q) {
  geoms <- vapply(q$layers, function(l) class(l$geom)[1], "")
  jit <- vapply(q$layers, function(l) inherits(l$position, "PositionJitter"), TRUE)
  # Jitter is excluded from parity: neutralise its vertical jitter so the
  # y range only reflects deterministic layers (Python does the same).
  for (i in which(jit)) { l <- q$layers[[i]]; l$position <- position_jitter(width = 0.2, height = 0, seed = 1) }
  b <- suppressWarnings(ggplot_build(q))
  th <- ggplot2:::plot_theme(q)
  lay <- as.data.frame(b$layout$layout)
  fv <- setdiff(names(lay), c("PANEL", "ROW", "COL", "SCALE_X", "SCALE_Y", "COORD"))
  strips <- if (length(fv)) unlist(b$layout$facet$params$labeller(lay[fv])) else character()
  pp <- b$layout$panel_params
  fs <- b$plot$scales$get_scales("fill"); lim <- fs$get_limits()
  layers <- lapply(seq_along(b$data), function(i) {
    if (jit[i] || geoms[i] == "GeomBlank") return(NULL)
    d <- b$data[[i]]
    out <- enc(d)
    if ("outliers" %in% names(d)) out$outliers <- lapply(d$outliers, num)
    out
  })
  list(geoms = geoms, jitter = jit, layers = layers, layout = enc(lay[c("PANEL", "ROW", "COL", fv)]),
       strips = strips,
       xlabels = lapply(pp, function(p) as.character(p$x$get_labels())),
       xrange = lapply(pp, function(p) num(p$x$continuous_range)),
       yrange = lapply(pp, function(p) num(p$y$continuous_range)),
       labs = lapply(setNames(nm = c("x", "y", "title", "caption")), function(k) lab1(get_labs(q)[[k]])),
       fill = list(limits = as.character(lim), colours = as.character(fs$map(lim))),
       theme = list(legend = lab1(th$legend.position), axis_title_x = text_el(th, "axis.title.x"),
                    axis_title_y = text_el(th, "axis.title.y"), axis_text_x = text_el(th, "axis.text.x"),
                    plot_title = text_el(th, "plot.title"), strip_fill = grDevices::rgb(t(grDevices::col2rgb(calc_element("strip.background", th)$fill)), maxColorValue = 255)))
}
run <- function(r) {
  p <- r$plot
  pw <- inherits(p, "patchwork")
  out <- list(stats = enc(r$stats), patchwork = pw, ncol = if (pw) p$patches$layout$ncol else NULL,
              plots = if (pw) lapply(seq_along(p), function(i) build1(p[[i]])) else list(build1(p)))
  if (!is.null(r$df)) out$df <- enc(r$df)
  out
}
err <- function(expr) tryCatch({ suppressWarnings(suppressMessages(force(expr))); FALSE }, error = function(e) TRUE)
res <- list(cases = list(), errors = list())
pv <- c(@PVALUES@)
res$fmt <- list(x = num(pv), signif3 = as.character(signif(pv, 3)),
                pval = vapply(pv, function(p) format.pval(p, digits = 2, eps = 0.0001), ""))
res$pal <- list(hcl = lapply(1:40, function(n) hcl.colors(n, "Dark 3")),
                ramp = lapply(1:40, function(n) colorRampPalette(c("#4C78A8", "#E45756", "#59A14F"))(n)))
@BODY@
invisible(Sys.setlocale("LC_CTYPE", "C.UTF-8"))
writeLines(toJSON(res, auto_unbox = FALSE, null = "null", digits = NA), "out.json", useBytes = TRUE)
'''


def _r(v):
    if v is None:
        return 'NULL'
    if isinstance(v, bool):
        return 'TRUE' if v else 'FALSE'
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, dict):
        return 'c(' + ', '.join(f'{json.dumps(k, ensure_ascii=False)} = {_r(x)}' for k, x in v.items()) + ')'
    if isinstance(v, list) and v and isinstance(v[0], tuple):
        return 'list(' + ', '.join(_r(list(x)) for x in v) + ')'
    if isinstance(v, (list, tuple)):
        return 'c(' + ', '.join(_r(x) for x in v) + ')'
    return repr(v)


def _r_call(kind, kw):
    # Python groupby is the R script's group_column argument.
    kw = {('group_column' if k == 'groupby' else k): v for k, v in kw.items()}
    obj = {'seurat': 's', 'bulk': 'bexpr', 'bulk_neg': 'bneg'}[kind]
    if kw.pop('matrix', False):
        obj = 'bmat'
    if kind != 'seurat':
        kw = {'group_column': 'groups_', 'sample_metadata': None, **kw}
    args = ', '.join(('`sample_metadata` = bmeta' if k == 'sample_metadata' else f'`{k}` = {_r(v)}')
                     for k, v in kw.items())
    return f'plot_expression_violin({obj}, {args})'


def _r_body():
    lines = []
    for name, (kind, kw) in [*((n, ('seurat', k)) for n, k in {**SEURAT, **SEURAT_FACET}.items()),
                             *((n, ('bulk', k)) for n, k in {**BULK, **BULK_FACET}.items())]:
        lines.append(f'res$cases[["{name}"]] <- run(suppressWarnings(suppressMessages({_r_call(kind, kw)})))')
    for name, (kind, kw) in ERRORS.items():
        lines.append(f'res$errors[["{name}"]] <- err({_r_call(kind, kw)})')
    return '\n'.join(lines)


def _write_inputs(tmp, adata, bulk):
    obs = adata.obs.copy()
    obs['batch'] = obs.batch.astype(object)
    obs.rename_axis('cell').reset_index().to_csv(tmp / 'obs.tsv', sep='\t', index=False, na_rep='NA',
                                                 float_format='%.17g', encoding='utf-8')
    pd.DataFrame(adata.X, index=adata.obs_names, columns=adata.var_names).rename_axis('cell').to_csv(
        tmp / 'x.tsv', sep='\t', float_format='%.17g')
    expr, meta = bulk
    expr.to_csv(tmp / 'bulk_expr.tsv', sep='\t', index=False, na_rep='NA', float_format='%.17g')
    meta.astype({'batch': object}).to_csv(tmp / 'bulk_meta.tsv', sep='\t', index=False)


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('expression_violin_oracle')
    adata, bulk = _cells(), _bulk()
    adata.obs['sample_na'] = adata.obs['sample'].astype(object)
    adata.obs.iloc[4, adata.obs.columns.get_loc('sample_na')] = None
    _write_inputs(tmp, adata, bulk)
    script = (R_TEMPLATE.replace('@SOURCE@', str(R_SOURCE)).replace('@BATCH@', _r(BATCH_LEVELS))
              .replace('@PVALUES@', ', '.join(repr(float(p)) for p in P_VALUES)).replace('@BODY@', _r_body()))
    (tmp / 'oracle.R').write_text(script, encoding='utf-8')
    env = dict(os.environ, LC_ALL='C', LANG='C')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp, capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr[-4000:]
    return adata, bulk, json.loads((tmp / 'out.json').read_text(encoding='utf-8'))


# ---------------------------------------------------------------- Python side
def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*args, **kw)


def _py_call(kind, kw, adata, bulk):
    kw = dict(kw)
    if kind == 'seurat':
        source = 'obs' if 'score' in kw['features'] else 'X'
        return _quiet(ev.plot_expression_violin, adata, source=source, **kw)
    expr, meta = bulk
    if kind == 'bulk_neg':
        expr = expr.copy()
        expr.iloc[0, 1] = -1.
    common = dict(groupby='groups_', sample_metadata=meta, sample_column='samples_')
    if kw.pop('matrix', False):
        return _quiet(ev.plot_expression_violin, expr.iloc[:, 1:].to_numpy(dtype=float), row_names=list(expr.gene),
                      sample_names=list(expr.columns[1:]), **common, **kw)
    return _quiet(ev.plot_expression_violin, expr, **common, **kw)


def _frame(enc):
    return pd.DataFrame({c: enc['values'][c] for c in enc['columns']}, columns=enc['columns'])


def _floats(values):
    return np.array([np.nan if v in ('NA', 'NaN') else float(v) for v in values], dtype=float)


def _close(got, exp, label, atol=0.):
    got = np.asarray(got, dtype=float)
    exp = _floats(exp) if not isinstance(exp, np.ndarray) else exp
    assert got.shape == exp.shape, (label, got.shape, exp.shape)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(exp), err_msg=label)
    np.testing.assert_allclose(got, exp, rtol=1e-10, atol=atol, equal_nan=True, err_msg=label)


def _hex(v):
    return matplotlib.colors.to_hex(v, keep_alpha=False).upper()


def _strings(values):
    return ['NA' if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v) for v in values]


def _subplots(p):
    from plotnine import ggplot
    from plotnine.composition import plot_spacer
    if isinstance(p, ggplot):
        return [p], None
    rows = list(p.items)
    plots = [q for row in rows for q in row.items if not isinstance(q, plot_spacer)]
    return plots, len(rows[0].items)


def _built(p):
    b = copy.deepcopy(p)
    for layer in b.layers:
        # Mirror the oracle: jitter is excluded and its height neutralised.
        if type(layer.position).__name__ == 'position_jitter':
            layer.position.params['height'] = 0
    _quiet(b._build)
    return b


def _geom(layer):
    return ''.join(part.title() for part in type(layer.geom).__name__.split('_'))


def _jitter(layer):
    return type(layer.position).__name__ == 'position_jitter'


def _by_panel(df, x=True):
    df = df.copy()
    if not len(df):
        return df
    df['_p'] = [int(str(v)) for v in df.PANEL]
    df['_x'] = df.x.astype(float) if x else 0.
    return df.sort_values(['_p', '_x'], kind='stable').reset_index(drop=True)


def _r_layer(enc):
    df = _frame(enc)
    if not len(df):
        return df
    if 'outliers' in enc:
        df['outliers'] = enc['outliers']
    df['_p'] = df.PANEL.astype(int)
    df['_x'] = _floats(df.x)
    return df.sort_values(['_p', '_x'], kind='stable').reset_index(drop=True)


def _check_violin(py, r, label):
    for c in ('x', 'y', 'n', 'quantile', 'xmin', 'xmax', 'width'):
        _close(py[c], r[c], f'{label}.{c}')
    # FFT densities: absolute floor 1e-12 x the largest density of the panel.
    floor = 1e-12 * np.nanmax(_floats(r.density))
    for c in ('density', 'count', 'wdensity'):
        _close(py[c], r[c], f'{label}.{c}', atol=floor * max(1., np.nanmax(_floats(r.n))))
    for c in ('scaled', 'ndensity', 'violinwidth'):
        _close(py[c], r[c], f'{label}.{c}', atol=1e-12)
    assert [_hex(v) for v in py.fill] == [_hex(v) for v in r.fill], f'{label}.fill'


def _check_layer(geom, py, r, label):
    if not len(r):
        assert not len(py), label                 # e.g. no comparisons: empty annotation layers
        return
    if geom == 'GeomViolin':
        assert len(py) == len(r), (label, len(py), len(r))
        _check_violin(py, r, label)
    elif geom == 'GeomBoxplot':
        assert len(py) == len(r), label
        for c in ('ymin', 'lower', 'middle', 'upper', 'ymax', 'notchupper', 'notchlower', 'x', 'xmin', 'xmax'):
            _close(py[c], r[c], f'{label}.{c}')
        for got, exp in zip(py.outliers, r.outliers):
            _close(sorted(got), np.sort(_floats(exp)), f'{label}.outliers')
    elif geom == 'GeomPoint':                                   # stat_summary median
        assert len(py) == len(r), label
        for c in ('x', 'y'):
            _close(py[c], r[c], f'{label}.{c}')
    elif geom == 'GeomSegment':
        # R keeps NA brackets in built data (dropped at draw, na.rm = TRUE).
        keep = ~np.isnan(_floats(r.x)) & ~np.isnan(_floats(r.xend))
        r = r.loc[keep].reset_index(drop=True)
        assert len(py) == len(r), (label, len(py), len(r))
        for c in ('x', 'xend', 'y', 'yend'):
            _close(py[c], r[c], f'{label}.{c}')
    elif geom == 'GeomText':
        assert len(py) == len(r), label
        assert py.label.tolist() == list(r.label), f'{label}.label'
        for c in ('x', 'y'):
            _close(py[c], r[c], f'{label}.{c}')
    else:
        raise AssertionError(geom)


def _text_el(th, name, want, label):
    face = {None: 'plain', 'normal': 'plain', 'bold': 'bold'}[th.getp((name, 'weight'))]
    rotation = th.getp((name, 'rotation'), 0)
    rotation = {'vertical': 90, 'horizontal': 0}.get(rotation, rotation)
    _close([th.getp((name, 'size'))], want['size'], f'{label}.{name}.size')
    assert face == want['face'][0], (label, name, face)
    _close([float(rotation)], want['angle'], f'{label}.{name}.angle')
    # R hjust runs along the text; plotnine places the y title along the axis with va.
    just = th.get_va(name) if name == 'axis_title_y' else th.get_ha(name)
    _close([just], want['hjust'], f'{label}.{name}.hjust')


def _check_plot(p, w, label):
    assert [_geom(layer) for layer in p.layers] == w['geoms'], (label, [_geom(x) for x in p.layers])
    assert [_jitter(layer) for layer in p.layers] == w['jitter'], label
    b = _built(p)
    for i, layer in enumerate(b.layers):
        if w['layers'][i] is None:
            continue
        _check_layer(w['geoms'][i], _by_panel(layer.data), _r_layer(w['layers'][i]), f'{label}.layer{i}')
    lay = _frame(w['layout'])
    py_lay = b.layout.layout
    assert len(py_lay) == len(lay), label
    for c in lay.columns:
        assert [str(v) for v in py_lay[c]] == list(lay[c]), f'{label}.layout.{c}'
    facet_vars = [c for c in lay.columns if c not in ('PANEL', 'ROW', 'COL')]
    if facet_vars:
        from plotnine.iapi import strip_label_details
        strips = [b.facet.labeller(strip_label_details({facet_vars[0]: str(v)}, {'dimension': 'cols'}))
                  .variables[facet_vars[0]] for v in py_lay[facet_vars[0]]]
        assert strips == w['strips'], (label, strips)
    else:
        assert w['strips'] == []
    for i, pp in enumerate(b.layout.panel_params):
        assert list(pp.x.labels) == w['xlabels'][i], (label, i, list(pp.x.labels))
        _close(pp.x.range, w['xrange'][i], f'{label}.xrange{i}')
        _close(pp.y.range, w['yrange'][i], f'{label}.yrange{i}')
    sc = b.scales.get_scales('fill')
    assert list(sc.final_limits) == w['fill']['limits'], (label, sc.final_limits)
    assert [_hex(v) for v in sc.map(list(sc.final_limits))] == w['fill']['colours'], label
    labs = w['labs']
    assert (b.labels.get('y', None), b.labels.get('title', None) or 'NULL', b.labels.get('caption', None) or 'NULL') == \
        (labs['y'][0], labs['title'][0], labs['caption'][0]), label
    th = b.theme.themeables
    # R labs(x = NULL) drops the x title; plotnine blanks axis_title_x.
    assert labs['x'][0] == 'NULL' and th['axis_title_x'].is_blank(), label
    assert th.getp('legend_position') == w['theme']['legend'][0], label
    for key, name in (('axis_title_y', 'axis_title_y'), ('axis_text_x', 'axis_text_x'), ('plot_title', 'plot_title')):
        _text_el(th, name, w['theme'][key], label)
    if facet_vars:
        assert _hex(th.getp(('strip_background', 'facecolor'))) == w['theme']['strip_fill'][0], label


# R output column 'gene' is the scTidy output column 'gene_id'.
_R_NAMES = {'gene': 'gene_id', 'p_fdr': 'fdr'}  # R column names -> scTidy public names


def _check_stats(stats, w, label, *, seurat_plain):
    rs = _frame(w).rename(columns=_R_NAMES)
    cols = list(rs.columns)
    if seurat_plain and 'feature' not in cols:
        cols = ['feature'] + cols            # Python always carries feature (R omits it for one feature).
    assert list(stats.columns) == cols, (label, list(stats.columns), cols)
    assert len(stats) == len(rs), label
    for c in rs.columns:
        col = stats[c]
        if pd.api.types.is_numeric_dtype(col.dtype) and not pd.api.types.is_bool_dtype(col.dtype):
            _close(col.to_numpy(dtype=float), rs[c], f'{label}.stats.{c}')
        else:
            assert _strings(col.astype(object)) == list(rs[c]), (label, c, _strings(col.astype(object)), list(rs[c]))


def _check_df(df, w, label):
    rd = _frame(w).rename(columns=_R_NAMES)
    assert len(df) == len(rd), label
    for c in rd.columns:
        col = df[c]
        if c == 'value':
            _close(col.to_numpy(dtype=float), rd[c], f'{label}.df.value')
        else:
            assert _strings(col.astype(object)) == list(rd[c]), (label, c)


def _check_case(kind, kw, adata, bulk, w, label):
    before_obs, before_x = adata.obs.copy(deep=True), adata.X.copy()
    before_bulk = [x.copy(deep=True) for x in bulk]
    result = _py_call(kind, kw, adata, bulk)
    pd.testing.assert_frame_equal(adata.obs, before_obs)
    np.testing.assert_array_equal(adata.X, before_x)
    for x, y in zip(bulk, before_bulk):
        pd.testing.assert_frame_equal(x, y)
    _check_stats(result['stats'], w['stats'], label, seurat_plain=kind == 'seurat' and 'facet_column' not in kw)
    if 'df' in w:
        _check_df(result['df'], w['df'], label)
    plots, ncol = _subplots(result['plot'])
    assert (ncol is not None) == w['patchwork'][0], label
    if ncol is not None:
        assert ncol == w['ncol'][0], (label, ncol)
    assert len(plots) == len(w['plots']), label
    for i, (p, raw_wp) in enumerate(zip(plots, w['plots'])):
        wp = copy.deepcopy(raw_wp)
        if kw.get('color_values') is None:
            limits = list(wp['fill']['limits'])
            old = list(wp['fill']['colours'])
            if kind == 'bulk' and 'facet_column' not in kw and kw.get('comparisons'):
                # Bulk defaults are assigned over the comparison-group union in comparison order,
                # then re-ordered to the fill limits by level; map old colour -> level -> new colour.
                union = list(dict.fromkeys(g for pair in kw['comparisons'] for g in pair))
                palette = dict(zip(union, sctidy_palette(len(union), 'topic_regulatory')))
                new = [palette.get(level, fallback)
                       for level, fallback in zip(limits, sctidy_palette(len(limits), 'topic_regulatory'))]
            else:
                new = sctidy_palette(len(limits), 'topic_regulatory')
            by_old = {str(before).upper(): after for before, after in zip(old, new)}
            wp['fill']['colours'] = new
            for layer in wp['layers']:
                if layer is None or 'fill' not in layer['values']:
                    continue
                layer['values']['fill'] = [by_old.get(str(value).upper(), value)
                                           for value in layer['values']['fill']]
        _check_plot(p, wp, f'{label}[{i}]')


CASES = {**{n: ('seurat', k) for n, k in {**SEURAT, **SEURAT_FACET}.items()},
         **{n: ('bulk', k) for n, k in {**BULK, **BULK_FACET}.items()}}


@pytest.mark.parametrize('name', list(CASES))
def test_expression_violin_matches_r(oracle, name):
    adata, bulk, want = oracle
    kind, kw = CASES[name]
    _check_case(kind, kw, adata, bulk, want['cases'][name], name)


@pytest.mark.parametrize('name', list(ERRORS))
def test_r_errors_are_python_errors(oracle, name):
    adata, bulk, want = oracle
    assert want['errors'][name] == [True], name
    kind, kw = ERRORS[name]
    with pytest.raises((ValueError, TypeError)):
        _py_call(kind, kw, adata, bulk)


def test_r_number_formatting(oracle):
    fmt = oracle[2]['fmt']
    _close(P_VALUES, fmt['x'], 'fmt.x')
    assert [ev._r_signif_label(p) for p in P_VALUES] == fmt['signif3']
    assert [ev._r_format_pval(p) for p in P_VALUES] == fmt['pval']


def test_default_palettes(oracle):
    pal = oracle[2]['pal']
    for n in range(1, 41):
        assert [c.upper() for c in r_hcl_colors(n, 'Dark 3')] == [c.upper() for c in pal['hcl'][n - 1]], n
        assert r_color_ramp_palette(['#4C78A8', '#E45756', '#59A14F'], n) == pal['ramp'][n - 1], n


def test_oracle_design_is_discriminating(oracle):
    want = oracle[2]['cases']
    one = want['one_gene']['plots'][0]
    # A one-cell group keeps its x slot but loses its violin and fill level.
    assert 'DC' in one['xlabels'][0] and 'DC' not in one['fill']['limits']
    assert one['fill']['colours'] == r_hue_pal(4)
    # ggplot2 4.0 violin quantile rows are present.
    assert set(_frame(one['layers'][0])['quantile']) == {'NA', '0.25', '0.5', '0.75'}
    # A constant comparison (G3: Mono vs NK, all zero) uses R 4.6's exact test under
    # ties, whose point-mass permutation distribution gives p = 1 (R 4.4.3 gave NaN).
    st = _frame(want['three_genes']['stats'])
    row = st[(st.feature == 'G3') & (st.group1 == 'Mono') & (st.group2 == 'NK')]
    assert list(row.p_value.astype(float)) == [1.0]
    # Bulk keeps colour per group under group_order; facets default to hcl Dark 3.
    assert want['bulk_log']['plots'][0]['fill']['limits'] == ['C', 'A', 'B']
    assert want['facet_no_tests']['plots'][0]['fill']['colours'] == r_hcl_colors(5, 'Dark 3')
    labels = list(_frame(want['bulk_log']['stats']).label)
    assert any(x.startswith('P=<1e-04') or '; BH=' in x for x in labels)
    assert {'Gene not found', 'Constant; test NA', 'Insufficient samples; test NA'} <= set(labels)
