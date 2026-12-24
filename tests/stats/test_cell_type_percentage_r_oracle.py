"""R oracle: sc_composition_plotting (prepare/plot_cell_type_percentage)
vs the unchanged r_scripts/plot_cell_type_percentage.R (Seurat 6.0.1 /
ggplot2 4.0.4 in the reference R environment, R 4.6.2, LC_ALL=C; tmp files only).

Parity means the COMPUTED plot data and specification, not pixels. R extracts
p$data and ggplot_build() layer data (bars: x/xmin/xmax/ymin/ymax/fill/colour;
boundary segments: x/xend/y/yend; labels: x/y/label), PANEL layout, fill
legend (breaks, title, colours, reverse), y breaks/labels/limits, per-panel x
labels, titles and legend position. The Python side builds the plotnine figure
(deepcopy + _build) and compares the same items. Strings/order/NA/colours are
exact; floats rtol 1e-10. The R script and the Python API expose only the canonical
function and the `color_values` argument.

One R defect is asserted rather than copied: R's long-double cumsum can put
the top of a 100% stack at 100.00000000000001, and scale_y_continuous(limits =
c(0, 100)) then censors that segment (ymax NA, bar not drawn). Python keeps it
(squished to 100).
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

from sctidy.stats.composition_plotting import plot_cell_type_percentage, prepare_cell_type_percentage

RSCRIPT = _paths.RSCRIPT
R_SOURCE = _paths.r_script('plot_cell_type_percentage.R')
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_SOURCE.exists()),
                                reason='reference R or r_scripts missing')

TYPES = ['NK', 'Mono', 'T细胞', 'B cell', 'DC']               # first appearance (fixed below)
TYPE_F_LEVELS = ['unused', 'DC', 'B cell', 'T细胞', 'Mono', 'NK']
CONDITION_LEVELS = ['treated', 'ctrl', 'spare']
# Per-sample counts. S3 in level order (NK 4, Mono 9, T 1) overshoots 100 in R's
# long-double cumsum; S1 has one DC cell of 80 (1.25%: exact binary tie -> "1.2").
SPEC = {'S2': {'T细胞': 9, 'B cell': 4, 'Mono': 9, 'NK': 1},
        'S1': {'T细胞': 30, 'B cell': 20, 'Mono': 19, 'NK': 10, 'DC': 1},
        'S10': {'T细胞': 3, 'B cell': 3, 'Mono': 3},
        'S3': {'NK': 4, 'Mono': 9, 'T细胞': 1}}


def _data(seed=20261122):
    rng = np.random.default_rng(seed)
    rows = [(s, t) for s, d in SPEC.items() for t, k in d.items() for _ in range(k)]
    first = [('S2', 'NK'), ('S1', 'Mono'), ('S10', 'T细胞'), ('S3', 'Mono'), ('S2', 'B cell'), ('S1', 'DC')]
    rest = list(rows)
    for item in first:
        rest.remove(item)
    rest = [rest[i] for i in rng.permutation(len(rest))]
    rows = first + rest
    n = len(rows)
    meta = pd.DataFrame(rows, columns=['orig.ident', 'celltype'])
    meta['celltype_f'] = pd.Categorical(meta.celltype, categories=TYPE_F_LEVELS)
    meta['condition'] = pd.Categorical(np.r_[['ctrl'], rng.choice(['ctrl', 'treated'], n - 1)],
                                       categories=CONDITION_LEVELS)
    meta['site'] = np.r_[['knee', 'hip'], rng.choice(['hip', 'knee', 'ankle'], n - 2)]
    meta.loc[meta['orig.ident'].eq('S10'), 'site'] = 'ankle'       # S10 only in one facet
    meta['one'] = 'all'
    na = meta.celltype.astype(object).copy()
    na.iloc[7] = None
    meta['ctype_na'] = na
    blank = meta.celltype.astype(object).copy()
    blank.iloc[9] = ''
    meta['ctype_blank'] = blank
    space = meta.celltype.astype(object).copy()
    space.iloc[11] = '  '                                          # R nzchar('  ') is TRUE: valid label
    meta['ctype_space'] = space
    fna = meta.site.astype(object).copy()
    fna.iloc[3] = None
    meta['site_na'] = fna
    meta.index = [f'cell{i:03d}' for i in range(n)]
    return meta


CASES = {
    'default': dict(cell_type_column='celltype'),
    'orders_style': dict(cell_type_column='celltype', group_order=['S10', 'S99', 'S1'],
                         cell_type_order=['DC', 'zzz', 'T细胞'], bar_width=.8, legend_position='bottom',
                         title='Composition'),
    'named_partial': dict(cell_type_column='celltype', color_values={'NK': '#123456', 'absent': '#FF0000',
                                                                     'Mono': '#ABCDEF'}),
    'unnamed_long': dict(cell_type_column='celltype_f', show_value=False,
                         color_values=['#111111', '#222222', '#333333', '#444444', '#555555', '#666666']),
    'no_line': dict(cell_type_column='celltype', show_line=False, legend_position='none'),
    'space_label': dict(cell_type_column='ctype_space', show_value=False),
    'single_group': dict(group_column='one', cell_type_column='celltype'),
    'facet_factor': dict(cell_type_column='celltype', facet_column='condition'),
    'facet_chr_order': dict(cell_type_column='celltype', facet_column='site', group_order=['S3', 'S10'],
                            cell_type_order=['B cell'], bar_width=.5),
    'facet_single_group': dict(group_column='one', cell_type_column='celltype', facet_column='site'),
}
ERRORS = {
    'na_label': dict(cell_type_column='ctype_na'),
    'blank_label': dict(cell_type_column='ctype_blank'),
    'missing_column': dict(cell_type_column='nope'),
    'no_color_match': dict(cell_type_column='celltype', color_values={'zzz': '#000000'}),
    'too_few_colors': dict(cell_type_column='celltype', color_values=['#000000', '#FFFFFF']),
    'invalid_color': dict(cell_type_column='celltype', color_values={'NK': 'not-a-colour'}),
    'empty_color': dict(cell_type_column='celltype', color_values={'NK': ''}),
    'bar_width_zero': dict(cell_type_column='celltype', bar_width=0),
    'bar_width_big': dict(cell_type_column='celltype', bar_width=1.5),
    'dup_group_order': dict(cell_type_column='celltype', group_order=['S1', 'S1']),
    'dup_type_order': dict(cell_type_column='celltype', cell_type_order=['NK', 'NK']),
    'facet_na': dict(cell_type_column='celltype', facet_column='site_na'),
    'facet_missing': dict(cell_type_column='celltype', facet_column='nope'),
    'show_value_na': dict(cell_type_column='celltype', show_value=None),
}

R_TEMPLATE = r'''suppressPackageStartupMessages({library(Seurat); library(Matrix); library(jsonlite); library(ggplot2)})
source("@SOURCE@")
# No encoding mark: under LC_ALL=C both the data and the literal levels stay native bytes.
obs <- read.delim("obs.tsv", stringsAsFactors = FALSE, check.names = FALSE, na.strings = "NA")
md <- data.frame(obs[-1], row.names = obs$cell, check.names = FALSE)
for (k in c("ctype_na", "ctype_blank", "ctype_space", "site_na")) md[[k]][is.na(md[[k]]) & obs[[k]] %in% ""] <- ""
md$celltype_f <- factor(md$celltype_f, levels = @TYPEF@)
md$condition <- factor(md$condition, levels = @COND@)
mat <- Matrix::sparseMatrix(i = 1, j = 1, x = 1, dims = c(2, nrow(md)), dimnames = list(c("g1", "g2"), rownames(md)))
s <- suppressWarnings(CreateSeuratObject(mat, meta.data = md[setdiff(names(md), "orig.ident")]))
s$orig.ident <- md$orig.ident
num <- function(v) ifelse(is.na(v) & !is.nan(v), "NA", ifelse(is.nan(v), "NaN", ifelse(is.infinite(v), ifelse(v > 0, "Inf", "-Inf"), sprintf("%.17g", v))))
enc <- function(df) {
  df <- as.data.frame(df, check.names = FALSE)
  list(columns = names(df), values = lapply(df, function(v) {
    if (is.factor(v)) v <- as.character(v)
    if (is.double(v)) num(v) else ifelse(is.na(v), "NA", as.character(v))
  }))
}
lab1 <- function(v) if (is.null(v)) "NULL" else if (length(v) == 1 && is.na(v)) "NA" else as.character(v)
build <- function(p) {
  b <- ggplot_build(p)
  keep <- c("x", "xend", "y", "yend", "ymin", "ymax", "xmin", "xmax", "fill", "colour", "label", "PANEL",
            "group", "size", "linewidth", "alpha")
  fs <- b$plot$scales$get_scales("fill")
  br <- fs$get_breaks()
  pp <- b$layout$panel_params
  list(layers = lapply(b$data, function(d) enc(d[intersect(keep, names(d))])),
       geoms = vapply(p$layers, function(l) class(l$geom)[1], ""),
       layout = enc(b$layout$layout), labs = lapply(get_labs(p)[c("x", "y", "title", "fill")], lab1),
       fill = list(breaks = as.character(br), colours = as.character(fs$map(br)), title = lab1(fs$name),
                   reverse = isTRUE(fs$guide$params$reverse)),
       legend_position = lab1(p$theme$legend.position),
       xlabels = lapply(pp, function(q) as.character(q$x$get_labels())),
       ybreaks = lapply(pp, function(q) num(q$y$get_breaks())),
       ylabels = lapply(pp, function(q) as.character(q$y$get_labels())),
       yrange = lapply(pp, function(q) num(q$y$continuous_range)),
       data = enc(p$data))
}
err <- function(expr) tryCatch({ suppressWarnings(suppressMessages(force(expr))); FALSE }, error = function(e) TRUE)
res <- list(cases = list(), errors = list())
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
        return 'c(' + ', '.join(f'{json.dumps(k, ensure_ascii=False)} = {json.dumps(x)}' for k, x in v.items()) + ')'
    if isinstance(v, (list, tuple)):
        return 'c(' + ', '.join(_r(x) for x in v) + ')'
    return repr(v)


def _call(fn, kw):
    return f'{fn}(s, ' + ', '.join(f'`{k}` = {_r(v)}' for k, v in kw.items()) + ')'


def _r_body():
    lines = []
    for name, kw in CASES.items():
        lines.append(f'res$cases[["{name}"]] <- build(suppressWarnings(suppressMessages('
                     f'{_call("plot_cell_type_percentage", kw)})))')
    for name, kw in ERRORS.items():
        lines.append(f'res$errors[["{name}"]] <- err({_call("plot_cell_type_percentage", kw)})')
    return '\n'.join(lines)


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('cell_type_percentage_oracle')
    meta = _data()
    out = meta.astype({'celltype_f': object, 'condition': object}).copy()
    out.rename_axis('cell').reset_index().to_csv(tmp / 'obs.tsv', sep='\t', index=False, na_rep='NA',
                                                 encoding='utf-8')
    script = (R_TEMPLATE.replace('@SOURCE@', str(R_SOURCE)).replace('@TYPEF@', _r(TYPE_F_LEVELS))
              .replace('@COND@', _r(CONDITION_LEVELS)).replace('@BODY@', _r_body()))
    (tmp / 'oracle.R').write_text(script, encoding='utf-8')
    env = dict(os.environ, LC_ALL='C', LANG='C')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp, capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr[-4000:]
    return meta, json.loads((tmp / 'out.json').read_text(encoding='utf-8'))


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


def _floats(values):
    return np.array([np.nan if v in ('NA', 'NaN') else float(v) for v in values], dtype=float)


def _close(got, exp, label):
    got = np.asarray(got, dtype=float)
    exp = _floats(exp) if not isinstance(exp, np.ndarray) else exp
    assert got.shape == exp.shape, label
    np.testing.assert_array_equal(np.isnan(got), np.isnan(exp), err_msg=label)
    np.testing.assert_allclose(got, exp, rtol=1e-10, atol=0, equal_nan=True, err_msg=label)


def _close_squished(got, exp, label):
    """R censors (NA) stack tops from a long-double cumsum just above the 0-100
    limits; Python squishes them to exactly 100 (documented R defect)."""
    exp = _floats(exp)
    got = np.asarray(got, dtype=float)
    over = np.isnan(exp)
    _close(got[~over], exp[~over], label)
    np.testing.assert_array_equal(got[over], 100., err_msg=label)


def _expected_fill(breaks, color_values):
    """Python fill colours for breaks: topic_regulatory defaults with explicit overrides."""
    from sctidy.plotting.palettes import sctidy_palette
    expected = list(sctidy_palette(len(breaks), 'topic_regulatory'))
    if color_values is None:
        return expected
    if isinstance(color_values, dict):
        for i, label in enumerate(breaks):
            if label in color_values:
                expected[i] = _hex(color_values[label])
        return expected
    values = [color_values] if isinstance(color_values, str) else list(color_values)
    return [_hex(v) for v in values[:len(breaks)]]


def _order(df, keys):
    df = df.copy()
    sort = []
    for k in keys:
        col = df[k].astype(str) if k in ('PANEL', 'fill') else df[k]
        if k not in ('PANEL', 'fill') and col.dtype == object:
            col = pd.Series(_floats(col), index=df.index)
        df['_k' + k] = col.astype(int) if k == 'PANEL' else col
        sort.append('_k' + k)
    return df.sort_values(sort, kind='stable').drop(columns=sort).reset_index(drop=True)


def _geom(layer):
    return ''.join(part.title() for part in type(layer.geom).__name__.split('_'))


def _hex(v):
    return matplotlib.colors.to_hex(v, keep_alpha=False).upper()


def _split(kw):
    # Cases use R argument names; R group_column is Python groupby.
    prep = {('groupby' if k == 'group_column' else k): kw[k] for k in (
        'group_column', 'cell_type_column', 'group_order', 'cell_type_order', 'facet_column') if k in kw}
    prep.setdefault('groupby', 'orig.ident')
    plot = {k: v for k, v in kw.items()
            if k in ('color_values', 'show_value', 'show_line', 'bar_width', 'legend_position', 'title')}
    return prep, plot


def _py(meta, kw):
    prep, plot = _split(kw)
    prepared = _quiet(prepare_cell_type_percentage, meta, **prep)
    return prepared, _quiet(plot_cell_type_percentage, prepared, **plot)


def _check(meta, kw, w, label):
    before = meta.copy(deep=True)
    prepared, p = _py(meta, kw)
    pd.testing.assert_frame_equal(meta, before)
    faceted = 'facet_column' in kw
    # 1. p$data: counts, percentages, row order and factor levels.
    rd = _frame(w['data']).rename(columns={'.plot_facet': 'plot_facet'})   # R name -> scTidy name
    t = prepared['table']
    cols = (['plot_facet'] if faceted else []) + ['group', 'cell_category', 'n', 'percentage']
    assert list(rd.columns) == cols, label
    assert list(t.columns) == cols, label
    for c in cols[:-2]:
        assert t[c].astype(str).tolist() == rd[c].tolist(), f'{label}.{c}'
    assert t.n.astype(int).tolist() == [int(v) for v in rd.n], label
    _close(t.percentage, rd.percentage, f'{label}.percentage')
    b = _built(p)
    geoms = list(w['geoms'])
    assert [_geom(layer) for layer in b.layers] == geoms, label
    fill = w['fill']
    expected_fill = _expected_fill(fill['breaks'], kw.get('color_values'))
    r_rank = {_hex(c): i for i, c in enumerate(fill['colours'])}
    py_rank = {col: i for i, col in enumerate(expected_fill)}
    for i, geom in enumerate(geoms):
        # Row order and internal group ids are not plot semantics; rows are
        # matched by panel, x and stack rank (bars) or panel, x, y (segments, text).
        r = _frame(w['layers'][i])
        py = b.layers[i].data.copy()
        py['PANEL'] = py.PANEL.astype(str)
        assert len(py) == len(r), f'{label}.{geom}.rows'
        if geom == 'GeomCol':
            py['fill'] = [_hex(v) for v in py.fill]
            r['_rank'] = [r_rank[_hex(v)] for v in r.fill]
            py['_rank'] = [py_rank[c] for c in py.fill]
            r = _order(r, ['PANEL', 'x', '_rank'])
            py = _order(py, ['PANEL', 'x', '_rank'])
        else:
            r = _order(r, ['PANEL', 'x', 'y'])
            py = _order(py, ['PANEL', 'x', 'y'])
        assert py.PANEL.tolist() == r.PANEL.tolist(), f'{label}.{geom}.PANEL'
        if geom == 'GeomCol':
            for c in ('x', 'xmin', 'xmax'):
                _close(py[c], r[c], f'{label}.bars.{c}')
            for c in ('ymin', 'ymax'):
                _close_squished(py[c], r[c], f'{label}.bars.{c}')
            assert py.fill.tolist() == [expected_fill[r_rank[_hex(v)]] for v in r.fill], f'{label}.bars.fill'
            assert {_hex(v) for v in py.color} == {'#000000'} and set(r.colour) == {'black'}
        elif geom == 'GeomSegment':
            for c in ('x', 'xend', 'y'):
                _close(py[c], r[c], f'{label}.segments.{c}')
            _close_squished(py.yend, r.yend, f'{label}.segments.yend')
            assert set(py.color) == {'black'} and set(r.colour) == {'black'}
            _close(py['size'], np.full(len(py), .4), label)
            assert set(r.linewidth) == {'0.40000000000000002'}
        elif geom == 'GeomText':
            assert py.label.tolist() == list(r.label), f'{label}.labels'
            for c in ('x', 'y'):
                _close(py[c], r[c], f'{label}.text.{c}')
            assert set(r['size']) == {'3'}
            _close(py['size'], np.full(len(py), 3 * 72.27 / 25.4), label)
        else:
            raise AssertionError(geom)
    # 2. Panels, x labels and y axis.
    lay = _frame(w['layout'])
    py_lay = b.layout.layout
    assert len(py_lay) == len(lay), label
    for c in ['PANEL', 'ROW', 'COL'] + (['.plot_facet'] if faceted else []):
        py_c = 'plot_facet' if c == '.plot_facet' else c
        assert [str(v) for v in py_lay[py_c]] == list(lay[c]), f'{label}.layout.{c}'
    for i, pp in enumerate(b.layout.panel_params):
        assert list(pp.x.labels) == w['xlabels'][i], (label, i)
        _close(pp.y.breaks, w['ybreaks'][i], f'{label}.ybreaks')
        assert list(pp.y.labels) == w['ylabels'][i], (label, i)
        _close(pp.y.range, w['yrange'][i], f'{label}.yrange')
    # 3. Fill legend and labels.
    sc = b.scales.get_scales('fill')
    assert list(sc.get_breaks()) == fill['breaks'], label
    assert [_hex(v) for v in sc.map(fill['breaks'])] == expected_fill, label
    assert sc.name == fill['title'][0] == 'Cell Type'
    assert sc.guide.reverse is True and fill['reverse'] == [True]
    labs = w['labs']
    assert (b.labels.y, b.labels.title or 'NULL') == (labs['y'][0], labs['title'][0]), label
    # R labs(x = NULL) drops the x title; plotnine blanks axis_title_x.
    assert labs['x'][0] == 'NULL' and b.theme.themeables['axis_title_x'].is_blank()
    assert b.theme.themeables['legend_position'].properties['value'] == w['legend_position'][0]
    return prepared, b


@pytest.mark.parametrize('name', list(CASES))
def test_cell_type_percentage_matches_r(oracle, name):
    meta, want = oracle
    _check(meta, CASES[name], want['cases'][name], name)


@pytest.mark.parametrize('name', list(ERRORS))
def test_r_errors_are_python_errors(oracle, name):
    meta, want = oracle
    assert want['errors'][name] == [True], name
    with pytest.raises((ValueError, TypeError)):
        _py(meta, ERRORS[name])


def test_oracle_design_is_discriminating(oracle):
    meta, want = oracle
    d = want['cases']['default']
    # Appearance order, not sorted; R LC_ALL=C sort would differ.
    assert d['xlabels'][0] == ['S2', 'S1', 'S10', 'S3'] != sorted(d['xlabels'][0])
    assert d['fill']['breaks'] == TYPES
    # Exact binary 1.25% tie formatted half-even, and the S3 overshoot is present.
    labels = _frame(d['layers'][2]).label.tolist()
    assert '1.2% (n=1)' in labels
    assert np.isnan(_floats(_frame(d['layers'][0]).ymax)).sum() == 3      # R defect present in S3
    assert np.isnan(_floats(_frame(d['layers'][1]).yend)).sum() == 1
    # Default fill is scales::hue_pal (not plotnine/mizani defaults).
    from sctidy.plotting._rplot_scales import r_hue_pal
    assert d['fill']['colours'] == r_hue_pal(len(TYPES))
    # Whitespace-only labels are valid R categories.
    assert '  ' in want['cases']['space_label']['fill']['breaks']
