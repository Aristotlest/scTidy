"""R oracle: gsea_plotting.plot_preranked_gsea_gene and
monocle2_plotting.plot_monocle2_gene_trends vs the unchanged
r_scripts/plot_preranked_gsea_gene.R and r_scripts/plot_monocle2_gene_trends.R
(reference R environment: R 4.6.2, ggplot2 4.0.4, enrichplot 2.0.0, clusterProfiler 4.22.0,
DOSE 4.8.0, org.Hs.eg.db/org.Mm.eg.db 3.24.6, monocle 2.42.0, mgcv 1.9.5,
patchwork 1.3.2; LC_ALL=C; temporary files only).

Parity means COMPUTED plot data, not pixels.

GSEA: R builds a real clusterProfiler gseaResult (GSEA with TERM2GENE on a
fixed-seed ranked geneList of real ENTREZIDs, keytype set to "ENTREZID"), plus
directly edited copies for label formatting edges. For each of the three
patchwork panels R exports ggplot_build() layer data -- running ES line, hit
lineranges, enrichplot's rank colour band, ranked-metric segments, the red
marker lines/text and the NES/FDR/p label -- with titles, axis labels, x/y
continuous ranges and legend position, the gene_marker attribute and the
warnings. Python receives R's geneList, gene set, exponent, result table and
the SYMBOL -> ENTREZID list that AnnotationDbi::mapIds derived (symbol_map), so
org.*.eg.db never becomes a runtime dependency.

Gene trends: R builds a monocle2 CellDataSet from the same synthetic tables and
exports ggplot_build() data of points, outline and curve layers, the panel
layout (sorted genes, facet values), colour scales, ranges, labels and theme
switches. LOESS is compared at rtol 1e-10 (both sides run the same cloess
code; observed max relative difference ~7e-13). GAM (mgcv REML vs the native _gam_cs port)
cannot be bitwise: the grid x is compared at rtol 1e-10 and the fitted curve at
max|dy| <= 1e-5 x the R curve's range per group, the predeclared acceptance
limit of docs/ALGORITHMIC_REPLACEMENT_GAM.md (normalized fitted value).

Strings, order, NA and colours are exact; other floats rtol 1e-10 (the
running ES line adds an absolute floor of 1e-12 x max|ES| because its last
point is analytically 0 and both cumulative sums leave ~1e-15 there).
"""
from tests import _paths
from tests._monocle2_dplyr_shim import MONOCLE2_DPLYR_SHIM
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

from sctidy.plotting._rplot_scales import r_col2hex
from sctidy.stats.gsea_plotting import plot_preranked_gsea_gene, prepare_preranked_gsea_curve
from sctidy.trajectory.monocle2_plotting import plot_monocle2_gene_trends

RSCRIPT = _paths.RSCRIPT
R_GSEA = _paths.r_script('plot_preranked_gsea_gene.R')
R_TRENDS = _paths.r_script('plot_monocle2_gene_trends.R')
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_GSEA.exists() and R_TRENDS.exists()),
                                reason='reference R or r_scripts missing')
PT = 72.27 / 25.4

R_COMMON = r'''
`%||%` <- function(a, b) if (is.null(a)) b else a
num <- function(v) ifelse(is.na(v) & !is.nan(v), "NA", ifelse(is.nan(v), "NaN", ifelse(is.infinite(v), ifelse(v > 0, "Inf", "-Inf"), sprintf("%.17g", v))))
enc <- function(df) {
  if (is.null(df)) return(NULL)
  df <- as.data.frame(df, check.names = FALSE)
  df <- df[!vapply(df, is.list, TRUE)]
  list(columns = names(df), values = lapply(df, function(v) {
    if (is.factor(v)) v <- as.character(v)
    if (is.double(v)) num(v) else ifelse(is.na(v), "NA", as.character(v))
  }))
}
lab1 <- function(v) if (is.null(v)) "NULL" else if (length(v) == 1 && is.na(v)) "NA" else as.character(v)
catch <- function(expr, keep) {
  w <- character()
  value <- withCallingHandlers(expr, warning = function(c) {
    m <- conditionMessage(c)
    if (grepl(keep, m)) w <<- c(w, m)
    invokeRestart("muffleWarning")
  }, message = function(c) invokeRestart("muffleMessage"))
  list(value = value, warnings = w)
}
err <- function(expr) tryCatch({ suppressWarnings(suppressMessages(force(expr))); FALSE }, error = function(e) TRUE)
'''

# ======================================================================= GSEA
# Marker specs: ('rank', k) -> symbol of the gene at rank k of the fixture;
# ('symbol', s) -> literal symbol.
GSEA_CASES = {
    'plain_up': ('hsa', 'UP', None, False),
    'member_pvalue': ('hsa', 'UP', ('rank', 4), True),
    'nonmember_down': ('hsa', 'DOWN', ('rank', 33), True),
    'rank_first': ('hsa', 'DOWN', ('rank', 1), False),
    'rank_last': ('hsa', 'UP', ('rank', -1), True),
    'multi_id_symbol': ('hsa', 'UP', ('symbol', 'HBD'), False),
    'not_in_db': ('hsa', 'UP', ('symbol', 'NOTAGENE1'), False),
    'unranked_symbol': ('hsa', 'DOWN', ('symbol', 'TP53'), False),
    'exponent_half': ('hsa_exp', 'UP', ('rank', 60), True),
    'format_edges': ('hsa_fmt', 'UP', None, True),
    'format_edges2': ('hsa_fmt2', 'DOWN', ('rank', 10), True),
    'mouse': ('mmu', 'MUP', ('rank', 20), True),
}
GSEA_ERRORS = {
    'absent_set': ('hsa', 'NOPE', None, 'hsa', False),
    'blank_symbol': ('hsa', 'UP', '', 'hsa', False),
    'symbol_vector': ('hsa', 'UP', ['A1BG', 'A2M'], 'hsa', False),
    'bad_organism': ('hsa', 'UP', None, 'xyz', False),
    'show_pvalue_na': ('hsa', 'UP', None, 'hsa', None),
}

GSEA_R = r'''suppressPackageStartupMessages({library(clusterProfiler); library(enrichplot); library(AnnotationDbi)
  library(org.Hs.eg.db); library(org.Mm.eg.db); library(ggplot2); library(patchwork); library(jsonlite)})
source("@SOURCE@")
@COMMON@
fixture <- function(egsym, n, extra, seed) {
  tab <- toTable(egsym)
  set.seed(seed)
  ids <- unique(c(head(tab$gene_id, n), extra))
  sort(setNames(rnorm(length(ids), sd = 1.5), ids), decreasing = TRUE)
}
run_gsea <- function(gl, t2g, t2n, exponent = 1) {
  set.seed(42)
  res <- suppressWarnings(GSEA(gl, TERM2GENE = t2g, TERM2NAME = t2n, exponent = exponent, minGSSize = 5,
                               maxGSSize = 500, pvalueCutoff = 1, eps = 0, seed = TRUE, verbose = FALSE))
  res@keytype <- "ENTREZID"
  res
}
gl <- fixture(org.Hs.egSYMBOL, 140, c("3045", "100187828"), 20261122)
stopifnot(!"7157" %in% names(gl), all(c("3045", "100187828") %in% names(gl)))
N <- length(gl)
up <- unique(c(names(gl)[c(1, 2, 4, 5, 7, 9, 12, 15, 20, 30, 60, 100)], "100187828"))
down <- names(gl)[N - c(0, 1, 3, 4, 6, 9, 13, 20, 40, 80)]
t2g <- data.frame(term = c(rep("UP", length(up)), rep("DOWN", length(down))), gene = c(up, down))
t2n <- data.frame(term = c("UP", "DOWN"), name = c("Up-ranked set", "Down-ranked set"))
objs <- list(hsa = run_gsea(gl, t2g, t2n), hsa_exp = run_gsea(gl, t2g, t2n, 0.5))
fmt <- objs$hsa
fmt@result["UP", "NES"] <- 2.0005; fmt@result["UP", "p.adjust"] <- 0.001; fmt@result["UP", "pvalue"] <- 0.00099999
objs$hsa_fmt <- fmt
fmt2 <- objs$hsa
fmt2@result["DOWN", "NES"] <- -1.23456; fmt2@result["DOWN", "p.adjust"] <- 0.0105; fmt2@result["DOWN", "pvalue"] <- 0.9995
objs$hsa_fmt2 <- fmt2
glm <- fixture(org.Mm.egSYMBOL, 80, character(), 7)
mup <- names(glm)[c(1, 3, 6, 8, 11, 14, 25, 40)]
objs$mmu <- run_gsea(glm, data.frame(term = "MUP", gene = mup), data.frame(term = "MUP", name = "Mouse set"))
orgs <- list(hsa = org.Hs.eg.db, mmu = org.Mm.eg.db)
res <- list(fixtures = list(), cases = list(), errors = list())
for (k in names(objs)) {
  o <- objs[[k]]
  res$fixtures[[k]] <- list(ids = names(o@geneList), values = num(unname(o@geneList)),
    exponent = num(o@params$exponent), sets = lapply(o@geneSets[c("UP", "DOWN", "MUP")[c("UP", "DOWN", "MUP") %in% names(o@geneSets)]], as.character),
    table = enc(as.data.frame(o)[c("ID", "Description", "enrichmentScore", "NES", "pvalue", "p.adjust")]))
}
build_panel <- function(q) {
  b <- suppressWarnings(ggplot_build(q))
  th <- ggplot2:::plot_theme(q)
  pp <- b$layout$panel_params[[1]]
  list(geoms = vapply(q$layers, function(l) class(l$geom)[1], ""), layers = lapply(b$data, enc),
       labs = lapply(setNames(nm = c("x", "y", "title")), function(k) lab1(get_labs(q)[[k]])),
       xrange = num(pp$x$continuous_range), yrange = num(pp$y$continuous_range),
       legend = lab1(th$legend.position))
}
case <- function(obj, set_id, spec_kind, spec_value, org, show_p) {
  o <- objs[[obj]]
  sym <- NULL
  if (spec_kind == "rank") {
    r <- as.integer(spec_value); if (r < 0) r <- length(o@geneList)
    sym <- unname(mapIds(orgs[[org]], keys = names(o@geneList)[r], keytype = "ENTREZID", column = "SYMBOL"))
  } else if (spec_kind == "symbol") sym <- spec_value
  in_keys <- !is.null(sym) && sym %in% keys(orgs[[org]], keytype = "SYMBOL")
  ids <- if (in_keys) suppressMessages(mapIds(orgs[[org]], keys = sym, keytype = "SYMBOL", column = "ENTREZID", multiVals = "list")[[1]]) else NULL
  out <- catch(plot_preranked_gsea_gene(o, set_id, gene_symbol = sym, organism = org, show_pvalue = show_p),
               "^(Gene|Symbol)")
  p <- out$value
  list(symbol = sym %||% "NULL", in_keys = in_keys, ids = as.character(ids), warnings = out$warnings,
       patchwork = inherits(p, "patchwork"), n = length(p),
       panels = lapply(1:3, function(i) build_panel(p[[i]])), marker = enc(attr(p, "gene_marker")))
}
@BODY@
writeLines(toJSON(res, auto_unbox = FALSE, null = "null", digits = NA), "out.json", useBytes = TRUE)
'''


def _r(v):
    if v is None:
        return 'NULL' if v is None else v
    if isinstance(v, bool):
        return 'TRUE' if v else 'FALSE'
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, dict):
        return 'c(' + ', '.join(f'{json.dumps(k)} = {_r(x)}' for k, x in v.items()) + ')'
    if isinstance(v, (list, tuple)):
        return 'c(' + ', '.join(_r(x) for x in v) + ')'
    return repr(v)


def _run_r(tmp, script):
    (tmp / 'oracle.R').write_text(script, encoding='utf-8')
    env = dict(os.environ, LC_ALL='C', LANG='C')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp, capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads((tmp / 'out.json').read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def gsea_oracle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('gsea_gene_oracle')
    body = []
    for name, (obj, set_id, spec, show_p) in GSEA_CASES.items():
        kind, value = spec if spec else ('none', '')
        org = 'mmu' if obj == 'mmu' else 'hsa'
        body.append(f'res$cases[["{name}"]] <- case("{obj}", "{set_id}", "{kind}", {_r(str(value))}, '
                    f'"{org}", {_r(show_p)})')
    for name, (obj, set_id, sym, org, show_p) in GSEA_ERRORS.items():
        sp = 'NA' if show_p is None else _r(show_p)
        body.append(f'res$errors[["{name}"]] <- err(plot_preranked_gsea_gene(objs${obj}, {_r(set_id)}, '
                    f'gene_symbol = {_r(sym)}, organism = {_r(org)}, show_pvalue = {sp}))')
    script = (GSEA_R.replace('@SOURCE@', str(R_GSEA)).replace('@COMMON@', R_COMMON)
              .replace('@BODY@', '\n'.join(body)))
    return _run_r(tmp, script)


# ------------------------------------------------------------ shared helpers
def _frame(enc):
    if enc is None:
        return None
    return pd.DataFrame({c: enc['values'][c] for c in enc['columns']}, columns=enc['columns'])


def _floats(values):
    out = []
    for v in values:
        out.append({'NA': np.nan, 'NaN': np.nan, 'Inf': np.inf, '-Inf': -np.inf}.get(v, None)
                   if v in ('NA', 'NaN', 'Inf', '-Inf') else float(v))
    return np.array(out, dtype=float)


def _close(got, exp, label, rtol=1e-10, atol=0.):
    got = np.asarray(got, dtype=float)
    exp = exp if isinstance(exp, np.ndarray) else _floats(exp)
    assert got.shape == exp.shape, (label, got.shape, exp.shape)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(exp), err_msg=label)
    np.testing.assert_array_equal(np.isinf(got), np.isinf(exp), err_msg=label)
    fin = np.isfinite(exp)
    np.testing.assert_allclose(got[fin], exp[fin], rtol=rtol, atol=atol, err_msg=label)
    assert (got[np.isinf(got)] == exp[np.isinf(exp)]).all(), label


def _hex(v):
    """Exact colour identity: R names via col2rgb table, alpha kept when not FF."""
    if isinstance(v, str):
        return r_col2hex(v).upper()
    return matplotlib.colors.to_hex(v, keep_alpha=True).upper()


def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*args, **kw)


def _caught(fn, *args, **kw):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        value = fn(*args, **kw)
    return value, [str(w.message) for w in record if issubclass(w.category, UserWarning)]


def _built(p):
    b = copy.deepcopy(p)
    _quiet(b._build)
    return b


def _geom(layer):
    return type(layer.geom).__name__


def _label(value):
    return 'NULL' if value in (None, '') else value


# ------------------------------------------------------------------ GSEA side
def _curve(fixture, set_id):
    # clusterProfiler ID/Description/enrichmentScore/NES/pvalue/p.adjust are the scTidy columns
    # term_id/term_description/enrichment_score/nes/p_value/adjusted_p_value.
    table = _frame(fixture['table']).rename(columns={'ID': 'term_id', 'Description': 'term_description',
                                                     'enrichmentScore': 'enrichment_score', 'NES': 'nes',
                                                     'pvalue': 'p_value', 'p.adjust': 'adjusted_p_value'})
    for col in ('enrichment_score', 'nes', 'p_value', 'adjusted_p_value'):
        table[col] = _floats(table[col])
    ranking = pd.Series(_floats(fixture['values']), index=fixture['ids'])
    return prepare_preranked_gsea_curve(ranking, gene_sets={set_id: fixture['sets'][set_id]},
                                        gene_set_id=set_id, weight=float(_floats(fixture['exponent'])[0]),
                                        gsea_result=table, result_format='clusterprofiler')


def _gsea_python(oracle, name, symbol_map=True):
    obj, set_id, spec, show_p = GSEA_CASES[name]
    r = oracle['cases'][name]
    curve = _curve(oracle['fixtures'][obj], set_id)
    kw = dict(gene_set_id=set_id, species='mouse' if obj == 'mmu' else 'human', show_pvalue=show_p)
    if spec is not None:
        kw['gene_symbol'] = r['symbol'][0]
        if symbol_map:
            kw['symbol_map'] = {r['symbol'][0]: r['ids']} if r['in_keys'][0] else {}
    return curve, _caught(plot_preranked_gsea_gene, curve, **kw)


GSEA_GEOMS = [['GeomLine', 'GeomLabel'], ['GeomLinerange', 'GeomRect'], ['GeomSegment']]
PY_GEOMS = {'GeomLine': 'geom_line', 'GeomLabel': 'geom_label', 'GeomLinerange': 'geom_linerange',
            'GeomRect': 'geom_rect', 'GeomSegment': 'geom_segment', 'GeomVline': 'geom_vline',
            'GeomText': 'geom_text'}


def _check_gsea_layer(geom, py, r, label):
    assert len(py) == len(r), (label, len(py), len(r))
    if geom == 'GeomLine':
        _close(py.x, r.x, label + '.x')
        # The last running score is analytically 0 (Phit = Pmiss = 1); both
        # cumulative sums leave last-bit residue there, hence a 1e-12 floor.
        _close(py.y, r.y, label + '.y', atol=1e-12 * np.nanmax(np.abs(_floats(r.y))))
        assert {_hex(c) for c in py.color} == {_hex(c) for c in r.colour} == {'#2A78D6'}, label
        _close(py['size'], r.linewidth, label + '.linewidth')
    elif geom == 'GeomLabel':
        assert py.label.tolist() == r.label.tolist(), label
        _close(py.x, r.x, label + '.x')
        _close(py.y, r.y, label + '.y')
        assert [_hex(c) for c in py.color] == [_hex(c) for c in r.colour], label
        assert [_hex(c) for c in py.fill] == [_hex(c) for c in r.fill], label
        _close(py['size'] / PT, r['size'], label + '.size')
        _close(py.alpha, r.alpha, label + '.alpha')
        _close(py.lineheight, r.lineheight, label + '.lineheight')
        assert py.fontweight.tolist() == r.fontface.tolist() == ['bold'], label
        # Boundary: R hjust 1.08 / vjust 1.12 -> matplotlib right/top.
        assert r.hjust.tolist() == ['1.0800000000000001'] and r.vjust.tolist() == ['1.1200000000000001']
        assert py.ha.tolist() == ['right'] and py.va.tolist() == ['top'], label
    elif geom == 'GeomLinerange':
        for c in ('x', 'ymin', 'ymax'):
            _close(py[c], r[c], f'{label}.{c}')
        assert {_hex(c) for c in py.color} == {_hex(c) for c in r.colour}, label
    elif geom == 'GeomRect':
        for c in ('xmin', 'xmax', 'ymin', 'ymax', 'alpha'):
            _close(py[c], r[c], f'{label}.{c}')
        assert [_hex(c) for c in py.fill] == [_hex(c) for c in r.fill], label
    elif geom == 'GeomSegment':
        for c in ('x', 'xend', 'y', 'yend'):
            _close(py[c], r[c], f'{label}.{c}')
        assert {_hex(c) for c in py.color} == {_hex(c) for c in r.colour} == {'#BEBEBE'}, label
    elif geom == 'GeomVline':
        _close(py.xintercept, r.xintercept, label + '.xintercept')
        assert [_hex(c) for c in py.color] == [_hex(c) for c in r.colour], label
        assert py.linetype.tolist() == r.linetype.tolist(), label
        _close(py['size'], r.linewidth, label + '.linewidth')
    elif geom == 'GeomText':
        assert py.label.tolist() == r.label.tolist(), label
        _close(py.x, r.x, label + '.x')
        _close(py.y, r.y, label + '.y')
        assert [_hex(c) for c in py.color] == [_hex(c) for c in r.colour], label
        _close(py['size'] / PT, r['size'], label + '.size')
        # Boundary: fractional R hjust -> nearest matplotlib alignment.
        expected = [('left', 'center', 'right')[int(np.floor(h * 2 + .5))] for h in _floats(r.hjust)]
        assert py.ha.tolist() == expected, label
    else:
        raise AssertionError(geom)


@pytest.mark.parametrize('name', list(GSEA_CASES))
def test_gsea_panels_match_r(gsea_oracle, name):
    r = gsea_oracle['cases'][name]
    curve, (p, warns) = _gsea_python(gsea_oracle, name)
    assert r['patchwork'] == [True] and r['n'] == [3]
    assert warns == r['warnings'], (warns, r['warnings'])
    items = list(p.items)
    assert len(items) == 3
    for i, (q, rp) in enumerate(zip(items, r['panels'])):
        label = f'{name}.panel{i + 1}'
        b = _built(q)
        assert [PY_GEOMS[g] for g in rp['geoms']] == [_geom(layer) for layer in b.layers], label
        for j, (layer, renc) in enumerate(zip(b.layers, rp['layers'])):
            _check_gsea_layer(rp['geoms'][j], layer.data.reset_index(drop=True), _frame(renc), f'{label}.{j}')
        labels = b.labels
        for key in ('x', 'y', 'title'):
            got = _label(getattr(labels, key, None))
            if key in ('x', 'y') and got != 'NULL' and b.theme.getp(f'axis_title_{key}') is not None \
                    and type(b.theme.themeables.get(f'axis_title_{key}')).__name__ == 'axis_title_' + key \
                    and b.theme.themeables[f'axis_title_{key}'].is_blank():
                got = 'NULL'
            assert got == rp['labs'][key][0], (label, key, got, rp['labs'][key])
        pp = b.layout.panel_params[0]
        _close(pp.x.range, rp['xrange'], label + '.xrange')
        _close(pp.y.range, rp['yrange'], label + '.yrange')
        if i < 2:
            assert b.theme.getp('legend_position') == rp['legend'][0] == 'none', label
    if r['marker'] is None:
        assert p.gene_marker is None
    else:
        rm = _frame(r['marker'])
        gm = p.gene_marker
        assert gm.columns.tolist() == rm.columns.tolist()
        assert gm.gene_symbol.tolist() == rm.gene_symbol.tolist()
        assert gm.entrez_id.tolist() == rm.entrez_id.tolist()
        assert gm['rank'].tolist() == [int(x) for x in rm['rank']]
        _close(gm.statistic, rm.statistic, name + '.statistic')
        assert gm.in_pathway.tolist() == [x == 'TRUE' for x in rm.in_pathway]


@pytest.mark.parametrize('name', ['member_pvalue', 'nonmember_down', 'rank_first', 'rank_last',
                                  'exponent_half', 'format_edges2', 'not_in_db', 'unranked_symbol', 'mouse'])
def test_gsea_shipped_snapshot_reproduces_r_mapping(gsea_oracle, name):
    """Without symbol_map the shipped offline OrgDb snapshot (a newer OrgDb
    release than the R library's OrgDb 3.24.6) gives R's marker for these stable symbols."""
    r = gsea_oracle['cases'][name]
    _, (p, warns) = _gsea_python(gsea_oracle, name, symbol_map=False)
    assert warns == r['warnings']
    if r['marker'] is None:
        assert p.gene_marker is None
    else:
        assert p.gene_marker.entrez_id.tolist() == _frame(r['marker']).entrez_id.tolist()


def test_gsea_curve_and_statistics_source(gsea_oracle):
    """The curve kernel reproduces DOSE::gseaScores and the bound clusterProfiler
    table supplies NES/adjusted p/p/Description (no inference in Python)."""
    for name in ('member_pvalue', 'exponent_half', 'mouse'):
        obj, set_id, _, _ = GSEA_CASES[name]
        fixture = gsea_oracle['fixtures'][obj]
        curve = _curve(fixture, set_id)
        assert curve.gene_id.tolist() == fixture['ids']
        table = _frame(fixture['table']).set_index('ID')
        assert curve.attrs['description'] == table.loc[set_id, 'Description']
        assert curve.attrs['nes'] == float(table.loc[set_id, 'NES'])
        assert curve.attrs['fdr'] == float(table.loc[set_id, 'p.adjust'])


@pytest.mark.parametrize('name', list(GSEA_ERRORS))
def test_gsea_r_errors_are_python_errors(gsea_oracle, name):
    assert gsea_oracle['errors'][name] == [True]
    obj, set_id, sym, org, show_p = GSEA_ERRORS[name]
    curve = _curve(gsea_oracle['fixtures'][obj], 'UP')
    with pytest.raises((ValueError, TypeError)):
        plot_preranked_gsea_gene(curve, gene_set_id=set_id, gene_symbol=sym,
                                 species={'hsa': 'human', 'mmu': 'mouse'}.get(org, org), show_pvalue=show_p)


def test_gsea_inputs_unchanged(gsea_oracle):
    curve = _curve(gsea_oracle['fixtures']['hsa'], 'UP')
    before, attrs = curve.copy(deep=True), copy.deepcopy(curve.attrs)
    mapping = {'HBD': ['3045', '100187828']}
    _quiet(plot_preranked_gsea_gene, curve, gene_set_id='UP', gene_symbol='HBD', symbol_map=mapping,
           show_pvalue=True)
    pd.testing.assert_frame_equal(curve, before)
    assert curve.attrs == attrs
    assert mapping == {'HBD': ['3045', '100187828']}


# ================================================================ gene trends
STATE_LEVELS = ['1', '2', '3', '4']
BATCH_LEVELS = ['unused', 'v', 'u']
TREND_CASES = {
    'overall_loess': dict(gene_ids=['Zeta', 'Beta', 'alpha', 'nope'], state_values=[2, 1]),
    'by_state_loess': dict(gene_ids=['alpha', 'Zeta'], state_values=['1', '2', '3'], trend_mode='by_state'),
    'by_state_loess_custom': dict(gene_ids=['Beta', 'Zeta'], state_values=['3', '1'], trend_mode='by_state',
                                  point_colors={'1': 'grey', '3': '#123456', '9': 'red'},
                                  line_colors=['navy', 'darkorange'], color_column='Cohort',
                                  free_y_scale=False, show_curve_outline=False, show_point_legend=False,
                                  point_size=2.0, point_alpha=0.5, line_width=0.7),
    'overall_loess_options': dict(gene_ids=['alpha'], state_values=['1', '2', '3'], overall_curve_color='blue',
                                  point_colors=['red', 'green3', '#000000'], line_width=2.0),
    'duplicates_one_state': dict(gene_ids=['Zeta', 'Zeta', 'Beta'], state_values=['2', '2'],
                                 trend_mode='by_state'),
    'facet_loess': dict(gene_ids=['Zeta', 'Beta'], state_values=['1', '2'], trend_mode='by_state',
                        facet_column='batch'),
    'overall_gam': dict(gene_ids=['Zeta', 'Beta', 'alpha'], state_values=['1', '2', '3'], smooth_method='gam'),
    'by_state_gam': dict(gene_ids=['Beta', 'alpha'], state_values=['2', '3'], trend_mode='by_state',
                         smooth_method='gam'),
    'facet_gam': dict(gene_ids=['alpha'], state_values=['1', '2'], smooth_method='gam', facet_column='batch'),
}
TREND_ERRORS = {
    'no_genes': dict(gene_ids=['nope'], state_values=['1']),
    'empty_gene': dict(gene_ids=[''], state_values=['1']),
    'missing_state': dict(gene_ids=['Zeta'], state_values=['1', 'zz']),
    'alpha_above_one': dict(gene_ids=['Zeta'], state_values=['1'], point_alpha=1.5),
    'negative_size': dict(gene_ids=['Zeta'], state_values=['1'], point_size=-1.0),
    'bad_trend_mode': dict(gene_ids=['Zeta'], state_values=['1'], trend_mode='x'),
    'bad_smooth_method': dict(gene_ids=['Zeta'], state_values=['1'], smooth_method='x'),
    'palette_short': dict(gene_ids=['Zeta'], state_values=['1', '2'], point_colors=['red']),
    'palette_named_partial': dict(gene_ids=['Zeta'], state_values=['1', '2'], line_colors={'1': 'red'}),
    'facet_absent': dict(gene_ids=['Zeta'], state_values=['1'], facet_column='nope'),
}

TRENDS_R = MONOCLE2_DPLYR_SHIM + r'''suppressPackageStartupMessages({library(monocle); library(ggplot2); library(jsonlite)})
source("@SOURCE@")
@COMMON@
pd <- read.delim("cells.tsv", stringsAsFactors = FALSE, check.names = FALSE, na.strings = "NA")
rownames(pd) <- pd$cell_id; pd$cell_id <- NULL
pd$State <- factor(pd$State, levels = @STATES@)
pd$batch <- factor(pd$batch, levels = @BATCH@)
fd <- read.delim("features.tsv", stringsAsFactors = FALSE, check.names = FALSE, row.names = 1)
m <- as.matrix(read.delim("expr.tsv", check.names = FALSE, row.names = 1, na.strings = "NA"))
cds <- suppressWarnings(newCellDataSet(m, phenoData = new("AnnotatedDataFrame", pd),
  featureData = new("AnnotatedDataFrame", fd), expressionFamily = VGAM::uninormal()))
scale_info <- function(s) {
  lim <- s$get_limits()
  list(aesthetics = s$aesthetics, name = lab1(s$name), limits = as.character(lim), colours = as.character(s$map(lim)))
}
build <- function(p) {
  b <- suppressWarnings(suppressMessages(ggplot_build(p)))
  th <- ggplot2:::plot_theme(p)
  lay <- as.data.frame(b$layout$layout)
  fv <- setdiff(names(lay), c("PANEL", "ROW", "COL", "SCALE_X", "SCALE_Y", "COORD"))
  cs <- Filter(function(s) any(grepl("^colour", s$aesthetics)), b$plot$scales$scales)
  list(geoms = vapply(p$layers, function(l) class(l$geom)[1], ""),
       show_legend = lab1(p$layers[[1]]$show.legend),
       layers = lapply(b$data, enc), layout = enc(lay[c("PANEL", "ROW", "COL", fv)]),
       free_y = isTRUE(b$layout$facet$params$free$y),
       xrange = lapply(b$layout$panel_params, function(q) num(q$x$continuous_range)),
       yrange = lapply(b$layout$panel_params, function(q) num(q$y$continuous_range)),
       colour_scales = lapply(cs, scale_info),
       labs = lapply(setNames(nm = c("x", "y")), function(k) lab1(get_labs(p)[[k]])),
       legend = lab1(th$legend.position), strip_face = lab1(calc_element("strip.text", th)$face))
}
res <- list(cases = list(), errors = list())
@BODY@
writeLines(toJSON(res, auto_unbox = FALSE, null = "null", digits = NA), "out.json", useBytes = TRUE)
'''


def _trend_inputs(seed=20261122):
    rng = np.random.default_rng(seed)
    n = 120
    cells = [f'c{i:03d}' for i in range(n)]
    pseudotime = np.round(rng.uniform(0, 10, n), 6)
    pseudotime[[5, 17]] = np.nan
    pseudotime[40] = np.inf
    state = np.array(['1', '2', '3'] * 38 + ['4'] * 6, dtype=object)[rng.permutation(n)]
    batch = np.where(rng.random(n) < .5, 'u', 'v')
    meta = pd.DataFrame({'cell_id': cells, 'Pseudotime': pseudotime, 'State': state, 'batch': batch})
    features = pd.DataFrame({'gene_short_name': ['Zeta', 'alpha', 'Beta', 'Beta', 'Delta']},
                            index=['f1', 'f2', 'f3', 'f4', 'f5'])
    pt = np.nan_to_num(pseudotime, nan=5., posinf=5.)
    expr = np.vstack([np.sin(pt) + rng.normal(0, .3, n), np.cos(pt / 2) * 3 + rng.normal(0, .2, n),
                      pt ** 2 / 10 + rng.normal(0, 1, n), rng.normal(0, 1, n), rng.normal(0, 1, n)])
    expr[0, [3, 8, 60]] = np.nan
    expression = pd.DataFrame(expr, index=features.index, columns=cells)
    return expression, meta, features


def _trend_meta(meta):
    meta = meta.copy()
    meta['State'] = pd.Categorical(meta.State, categories=STATE_LEVELS)
    meta['batch'] = pd.Categorical(meta.batch, categories=BATCH_LEVELS)
    return meta


def _trend_r_call(kw):
    args = ', '.join(f'`{k}` = {_r(v)}' for k, v in kw.items())
    return f'plot_monocle2_gene_trends(cds, {args})'


@pytest.fixture(scope='module')
def trends_oracle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('gene_trends_oracle')
    expression, meta, features = _trend_inputs()
    meta.to_csv(tmp / 'cells.tsv', sep='\t', index=False, na_rep='NA', float_format='%.17g')
    features.rename_axis('feature_id').to_csv(tmp / 'features.tsv', sep='\t')
    expression.rename_axis('feature_id').to_csv(tmp / 'expr.tsv', sep='\t', na_rep='NA', float_format='%.17g')
    body = []
    for name, kw in TREND_CASES.items():
        body.append(f'o <- catch({_trend_r_call(kw)}, "^(These genes|Only one state)")')
        body.append(f'res$cases[["{name}"]] <- c(build(o$value), list(warnings = o$warnings))')
    for name, kw in TREND_ERRORS.items():
        body.append(f'res$errors[["{name}"]] <- err(print({_trend_r_call(kw)}))')
    script = (TRENDS_R.replace('@SOURCE@', str(R_TRENDS)).replace('@COMMON@', R_COMMON)
              .replace('@STATES@', _r(STATE_LEVELS)).replace('@BATCH@', _r(BATCH_LEVELS))
              .replace('@BODY@', '\n'.join(body)))
    return (expression, meta, features), _run_r(tmp, script)


def _trend_python(inputs, kw):
    expression, meta, features = inputs
    return _caught(plot_monocle2_gene_trends, expression, _trend_meta(meta), features, **kw)


def _states(kw):
    return list(dict.fromkeys(str(s) for s in kw['state_values']))


def _sorted_curve(df, key):
    out = df.copy()
    out['_p'] = [int(str(v)) for v in out.PANEL]
    out['_k'] = key
    out['_x'] = out.x.astype(float)
    return out.sort_values(['_p', '_k', '_x'], kind='stable').reset_index(drop=True)


def _r_curve(enc, by_state):
    df = _frame(enc)
    key = df.group.astype(int).to_numpy() if by_state else np.zeros(len(df), dtype=int)
    return _sorted_curve(df, key)


def _check_curve(py, r, label, gam, colour_map=None):
    assert len(py) == len(r), (label, len(py), len(r))
    assert py._p.tolist() == r._p.tolist() and py._k.tolist() == r._k.tolist(), label
    _close(py.x, r.x, label + '.x')
    y_r = _floats(r.y)
    if gam:
        for (_, _), idx in r.groupby(['_p', '_k']).groups.items():
            idx = np.asarray(idx)
            span = np.ptp(y_r[idx])
            err = np.max(np.abs(py.y.to_numpy(dtype=float)[idx] - y_r[idx])) / span
            assert err <= 1e-5, (label, err)
    else:
        _close(py.y, y_r, label + '.y')
    colours_r = [_hex(c) for c in r.colour]
    if colour_map:
        colours_r = [colour_map.get(c, c) for c in colours_r]
    assert [_hex(c) for c in py.color] == colours_r, label
    _close(py['size'], r.linewidth, label + '.linewidth')


@pytest.mark.parametrize('name', list(TREND_CASES))
def test_trend_layers_match_r(trends_oracle, name):
    inputs, oracle = trends_oracle
    r = oracle['cases'][name]
    kw = TREND_CASES[name]
    p, warns = _trend_python(inputs, kw)
    assert warns == r['warnings'], (warns, r['warnings'])
    b = _built(p)
    states = _states(kw)
    by_state = kw.get('trend_mode') == 'by_state'
    from sctidy.plotting._rplot_scales import r_alpha, r_hue_pal_cl
    from sctidy.plotting.palettes import sctidy_palette
    n_states = len(states)
    if kw.get('point_colors') is None:
        r_points = [_hex(c) for c in r_alpha(r_hue_pal_cl(n_states, c=100, l=60), 0.9)]
        py_points = [_hex(c) for c in r_alpha(sctidy_palette(n_states, 'topic_regulatory'), 0.9)]
        point_map = dict(zip(r_points, py_points))
    else:
        point_map = {}
    if kw.get('line_colors') is None:
        r_lines = [_hex(c) for c in r_hue_pal_cl(n_states, c=150, l=45)]
        py_lines = [_hex(c) for c in sctidy_palette(n_states, 'topic_regulatory')]
        line_map = dict(zip(r_lines, py_lines))
    else:
        line_map = {}
    gam = kw.get('smooth_method') == 'gam'
    outline = kw.get('show_curve_outline', True)
    # Layers: R [point, outline?, curves]; Python splits by_state curves per State.
    assert r['geoms'] == ['GeomPoint' if not by_state else 'NewGeomPoint'] + ['GeomSmooth'] * (1 + outline)
    curve_geom = 'geom_line' if gam else 'geom_smooth'
    n_curves = len(states) if by_state else 1
    assert [_geom(layer) for layer in b.layers] == ['geom_point'] + [curve_geom] * (outline + n_curves)
    # Panel layout: sorted genes (C locale), facet levels.
    lay_r = _frame(r['layout'])
    lay = b.layout.layout
    assert lay.PANEL.astype(int).tolist() == lay_r.PANEL.astype(int).tolist()
    assert lay.gene.astype(str).tolist() == lay_r.gene.tolist()
    if 'facet_column' in kw:
        assert lay.facet_value.astype(str).tolist() == lay_r['.plot_facet'].tolist()
    # Points in R row order (fData order, then cells) within each panel; plotnine
    # groups its built layer rows by PANEL, so both sides are stably PANEL-sorted.
    pts_r = _frame(r['layers'][0])
    pts_r = pts_r.iloc[np.argsort(pts_r.PANEL.astype(int).to_numpy(), kind='stable')].reset_index(drop=True)
    colour_col = 'colour' if 'colour' in pts_r else 'colour_ggnewscale_1'
    pts = b.layers[0].data
    pts = pts.iloc[np.argsort(pts.PANEL.astype(int).to_numpy(), kind='stable')].reset_index(drop=True)
    assert len(pts) == len(pts_r)
    assert pts.PANEL.astype(int).tolist() == pts_r.PANEL.astype(int).tolist()
    for c in ('x', 'y', 'size', 'alpha'):
        _close(pts[c], pts_r[c], f'{name}.points.{c}')
    expected_pts = [_hex(c) for c in pts_r[colour_col]]
    expected_pts = [point_map.get(c, c) for c in expected_pts]
    assert [_hex(c) for c in pts.color] == expected_pts, name
    assert str(p.layers[0].show_legend).upper() == r['show_legend'][0]
    # Curves.
    layers = b.layers[1:]
    if outline:
        o_r = _r_curve(r['layers'][1], by_state)
        o_py = layers[0].data
        key = (o_py.group.astype(int).to_numpy() if by_state else np.zeros(len(o_py), dtype=int))
        _check_curve(_sorted_curve(o_py, key), o_r, f'{name}.outline', gam, line_map)
        layers = layers[1:]
    c_r = _r_curve(r['layers'][-1], by_state)
    parts = []
    for k, layer in enumerate(layers):
        parts.append(_sorted_curve(layer.data, np.full(len(layer.data), k + 1 if by_state else 0)))
    c_py = _sorted_curve(pd.concat(parts, ignore_index=True), pd.concat(parts, ignore_index=True)._k.to_numpy())
    _check_curve(c_py, c_r, f'{name}.curves', gam, line_map)
    # Scales, ranges, labels, theme.
    point_scale = next(s for s in r['colour_scales'] if s['aesthetics'][0] in ('colour', 'colour_ggnewscale_1')
                       and s['name'][0].endswith('(points)'))
    scale = b.scales.get_scales('color')
    assert scale.name == point_scale['name'][0]
    assert point_scale['limits'] == states
    got = scale.map(pd.Series(point_scale['limits']))
    r_scale = [_hex(c) for c in point_scale['colours']]
    assert [_hex(c) for c in got] == [point_map.get(c, c) for c in r_scale]
    assert b.facet.free['y'] == r['free_y'][0]
    for i, pp in enumerate(b.layout.panel_params):
        _close(pp.x.range, r['xrange'][i], f'{name}.xrange{i}')
        span = np.ptp(_floats(r['yrange'][i]))
        _close(pp.y.range, r['yrange'][i], f'{name}.yrange{i}', rtol=0 if gam else 1e-10,
               atol=1e-5 * span if gam else 1e-12 * span)
    assert _label(b.labels.x) == r['labs']['x'][0] and _label(b.labels.y) == r['labs']['y'][0]
    assert b.theme.getp('legend_position') == r['legend'][0] == 'top'
    assert b.theme.getp(('strip_text', 'weight')) == r['strip_face'][0] == 'bold'


def test_trend_documented_deviations(trends_oracle):
    """by_state: R draws a second legend "<color_column> (curves)" via ggnewscale;
    plotnine has one colour scale, so the curve colours are exact (checked above)
    but that legend is absent. The returned value is the plot itself."""
    inputs, oracle = trends_oracle
    r = oracle['cases']['by_state_loess']
    names = [s['name'][0] for s in r['colour_scales']]
    assert names == ['State (points)', 'State (curves)']
    p, _ = _trend_python(inputs, TREND_CASES['by_state_loess'])
    assert [s.name for s in p.scales if 'color' in s.aesthetics] == ['State (points)']


@pytest.mark.parametrize('name', list(TREND_ERRORS))
def test_trend_r_errors_are_python_errors(trends_oracle, name):
    inputs, oracle = trends_oracle
    assert oracle['errors'][name] == [True]
    with pytest.raises((ValueError, TypeError)):
        _trend_python(inputs, TREND_ERRORS[name])


def test_trend_inputs_unchanged(trends_oracle):
    inputs, _ = trends_oracle
    expression, meta, features = inputs
    meta = _trend_meta(meta)
    before = (expression.copy(deep=True), meta.copy(deep=True), features.copy(deep=True))
    _quiet(plot_monocle2_gene_trends, expression, meta, features, ['Zeta', 'Beta'], ['1', '2'],
           trend_mode='by_state', smooth_method='gam', facet_column='batch')
    for got, exp in zip((expression, meta, features), before):
        pd.testing.assert_frame_equal(got, exp)
