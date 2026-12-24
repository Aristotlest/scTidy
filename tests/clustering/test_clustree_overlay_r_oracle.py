"""R oracle: sc_clustree_plotting (prepare/plot_clustree_overlay) vs the
unchanged r_scripts/plot_clustree_overlay.R (clustree 0.5.1, Seurat
6.0.1, ggplot2 4.0.4 in the reference R environment, R 4.6.2; tmp files only, synthetic data only).

Plot parity means the COMPUTED plot data and specification, not pixels. R
extracts ggplot_build() data for every layer (x, y, xend, yend, colour, fill,
size, alpha, shape, stroke, linewidth, label), the geom classes and arrows,
scale limits, labels, coordinate class, panel ranges and the restyled theme
items; Python builds the plotnine figure (deepcopy + _build) and compares the
same items. Strings / order / NA / colours are exact; floats rtol 1e-10. The
embedding is stored in both objects (never recomputed). R runs with LC_ALL=C:
clustree orders clusters with base sort() (code point under C). ggrepel moves
labels only at draw time; its layer data are the node centroids.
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

from sctidy.clustering.clustree_plotting import plot_clustree_overlay, prepare_clustree_overlay
from sctidy.plotting._rplot_scales import r_hcl_colors
from sctidy.plotting.palettes import sctidy_palette

RSCRIPT = _paths.RSCRIPT
R_SCRIPT = _paths.r_script('plot_clustree_overlay.R')
pytestmark = pytest.mark.skipif(not (os.path.exists(RSCRIPT) and R_SCRIPT.exists()),
                                reason='reference R or r_scripts missing')
_PT = 72.27 / 25.4
N = 60


def _data(seed=20261122):
    rng = np.random.default_rng(seed)
    cells = [f'cell{i:02d}' for i in range(N)]
    r02 = rng.choice(['0', '1'], N)
    r04 = np.where(r02 == '0', rng.choice(['0', '2'], N), '1')               # split
    r08 = rng.choice(['0', '1', '2', '10'], N)                              # merges; '10' < '2'
    r12 = np.where(r08 == '10', rng.choice(['10', '11'], N), r08)
    tie1 = np.repeat(['a', 'b'], N // 2)
    tie2 = np.array(['x'] * 10 + ['y'] * 20 + ['x'] * 10 + ['z'] * 20)      # x: in_prop exactly .5
    bug1 = rng.choice(['0', '1'], N)
    bug2 = np.tile(['0', '1', '2'], N // 3)                                  # independent of bug1
    bug3 = np.char.add(bug2, rng.choice(['', '9'], N))                       # refinement: in_prop 1
    meta = pd.DataFrame({
        'RNA_snn_res.0.2': pd.Categorical(r02), 'RNA_snn_res.1.2': pd.Categorical(r12),
        'RNA_snn_res.0.4': pd.Categorical(r04), 'RNA_snn_res.0.8': pd.Categorical(r08),
        'RNA_snn_res.notes': np.full(N, 'note'),
        'res.0.0001': rng.integers(0, 3, N), 'res.1.5': rng.integers(0, 12, N),
        'res.100000': rng.integers(0, 4, N),
        'mix.0.5': rng.integers(1, 11, N), 'mix.1': pd.Categorical(rng.choice(['a', 'B', 'b', 'A'], N)),
        'tie.0.1': pd.Categorical(tie1), 'tie.0.2': pd.Categorical(tie2),
        'bug.0.1': pd.Categorical(bug1), 'bug.0.2': pd.Categorical(bug2), 'bug.0.3': pd.Categorical(bug3),
        'one.0.1': pd.Categorical(r02),
        'dup.0.2': pd.Categorical(r02), 'dup.0.20': pd.Categorical(r04),
        'na.0.1': pd.Categorical(r02), 'na.0.2': pd.Categorical(np.where(np.arange(N) == 3, None, r04)),
    }, index=cells)
    emb = rng.normal(0, 2, (N, 3))
    return meta, emb


CASES = {
    'default': dict(),
    'options': dict(point_alpha=.3, point_size=2, prop_filter=0, label_nodes=False, label_size=4,
                    node_size_range=[2, 6], edge_width=1, title='Overlay T', base_size=9, stretch=False,
                    dims=[1, 3]),
    'numeric': dict(prefix='res.', dims=[2, 3], prop_filter=.2, label_size=2.5),
    'mixed': dict(prefix='mix.', prop_filter=.1),
    'tie': dict(prefix='tie.', prop_filter=.5),
    'no_edges': dict(prop_filter=1),
}
BUG = dict(prefix='bug.', prop_filter=.75)
ERRORS = {
    'prop_negative': dict(prop_filter=-.1), 'alpha_big': dict(point_alpha=1.1),
    'size_zero': dict(point_size=0), 'edge_zero': dict(edge_width=0), 'label_zero': dict(label_size=0),
    'base_zero': dict(base_size=0), 'dims_dup': dict(dims=[1, 1]), 'dims_exceed': dict(dims=[1, 4]),
    'range_reversed': dict(node_size_range=[5, 1]), 'range_zero': dict(node_size_range=[0, 1]),
    'title_empty': dict(title=''), 'stretch_text': dict(stretch='yes'), 'label_nodes_text': dict(label_nodes='no'),
    'reduction_missing': dict(reduction='tsne'), 'prefix_one': dict(prefix='one.'),
    'prefix_duplicate': dict(prefix='dup.'), 'prefix_missing_assignment': dict(prefix='na.'),
    'prefix_absent': dict(prefix='absent.'),
}


# R (Seurat meta.data) prefixes -> scTidy prefixes; R's default RNA_snn_res. is
# seurat_louvain_res_ (Seurat FindClusters algorithm 1). Suffixes become scTidy resolution tokens.
PY_PREFIX = {'RNA_snn_res.': 'seurat_louvain_res_', 'res.': 'res_', 'mix.': 'mix_', 'tie.': 'tie_', 'bug.': 'bug_',
             'one.': 'one_', 'dup.': 'dup_', 'na.': 'na_', 'absent.': 'absent_'}


def _py_name(column):
    for old, new in PY_PREFIX.items():
        if column.startswith(old):
            suffix = column[len(old):]
            if suffix.replace('.', '', 1).isdigit():
                suffix = suffix.replace('.', '_') if '.' in suffix else suffix + '_0'
            return new + suffix
    return column


def _r(v):
    if isinstance(v, bool):
        return 'TRUE' if v else 'FALSE'
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (list, tuple)):
        return 'c(' + ', '.join(_r(x) for x in v) + ')'
    return repr(v)


def _call(kw):
    return 'plot_clustree_overlay(s' + ''.join(f', `{k}` = {_r(v)}' for k, v in kw.items()) + ')'


R_TEMPLATE = r'''suppressPackageStartupMessages({library(Seurat); library(jsonlite); library(ggplot2)})
source("@SCRIPT@")
obs <- read.delim("obs.tsv", stringsAsFactors = FALSE, check.names = FALSE, na.strings = "NA", colClasses = "character")
types <- fromJSON("types.json"); e <- read.delim("emb.tsv")
md <- data.frame(row.names = obs$cell, check.names = FALSE, x = seq_len(nrow(obs)))[, 0, drop = FALSE]
for (nm in names(types)) md[[nm]] <- switch(types[[nm]], factor = factor(obs[[nm]]),
                                            integer = as.integer(obs[[nm]]), character = obs[[nm]])
m <- Matrix::Matrix(0, 2, nrow(obs), sparse = TRUE, dimnames = list(c("G1", "G2"), obs$cell))
s <- suppressWarnings(CreateSeuratObject(m, meta.data = md))
emb <- as.matrix(e); rownames(emb) <- obs$cell; colnames(emb) <- paste0("umap_", 1:3)
s[["umap"]] <- CreateDimReducObject(embeddings = emb, key = "umap_", assay = "RNA")
num <- function(v) ifelse(is.na(v) & !is.nan(v), "NA", ifelse(is.nan(v), "NaN", sprintf("%.17g", v)))
enc <- function(df) {
  df <- as.data.frame(df, check.names = FALSE)
  list(columns = names(df), values = lapply(df, function(v) {
    if (is.factor(v)) v <- as.character(v)
    if (is.double(v)) num(v) else ifelse(is.na(v), "NA", as.character(v))
  }))
}
lab1 <- function(v) if (is.null(v)) "NULL" else as.character(v)
lims <- function(b, aes) { sc <- b$plot$scales$get_scales(aes); if (is.null(sc)) "NULL" else { v <- sc$get_limits(); if (is.numeric(v)) num(v) else as.character(v) } }
build <- function(p) {
  b <- ggplot_build(p)
  keep <- c("x", "y", "xend", "yend", "colour", "fill", "size", "alpha", "shape", "stroke", "linewidth", "label")
  l <- get_labs(p); th <- p$theme
  list(geoms = unname(vapply(p$layers, function(x) class(x$geom)[1], "")),
       layers = lapply(b$data, function(d) enc(d[intersect(keep, names(d))])),
       arrows = unname(lapply(p$layers, function(x) { a <- x$geom_params$arrow
         if (is.null(a)) "NULL" else c(num(as.numeric(a$length)), as.character(unclass(a)$angle),
                                       c("open", "closed")[unclass(a)$type], c("first", "last", "both")[unclass(a)$ends]) })),
       limits = sapply(c("colour", "fill", "size", "alpha"), function(a) lims(b, a), simplify = FALSE),
       labs = sapply(c("x", "y", "title", "colour", "fill", "size", "alpha"), function(k) lab1(l[[k]]), simplify = FALSE),
       coord = class(p$coordinates)[1], ratio = num(if (is.null(p$coordinates$ratio)) NA_real_ else p$coordinates$ratio),
       legend = lab1(th$legend.position),
       xrange = num(b$layout$panel_params[[1]]$x.range), yrange = num(b$layout$panel_params[[1]]$y.range),
       theme = list(axis_line = c(th$axis.line$colour, num(th$axis.line$linewidth)),
                    axis_ticks = c(th$axis.ticks$colour, num(th$axis.ticks$linewidth)),
                    title_face = th$plot.title$face, base = num(th$text$size),
                    panel_fill = th$panel.background$fill, plot_fill = th$plot.background$fill))
}
err <- function(expr) tryCatch({ suppressWarnings(suppressMessages(force(expr))); FALSE }, error = function(e) TRUE)
res <- list(cases = list(), errors = list())
@BODY@
writeLines(toJSON(res, auto_unbox = FALSE, null = "null", digits = NA), "out.json")
'''


def _body():
    lines = []
    for name, kw in dict(CASES, bug=BUG).items():
        lines.append(f'res$cases[["{name}"]] <- build(suppressWarnings(suppressMessages({_call(kw)})))')
    for name, kw in ERRORS.items():
        lines.append(f'res$errors[["{name}"]] <- err({_call(kw)})')
    return '\n'.join(lines)


def _types(meta):
    out = {}
    for c in meta:
        v = meta[c]
        out[c] = ('factor' if isinstance(v.dtype, pd.CategoricalDtype)
                  else 'integer' if pd.api.types.is_integer_dtype(v.dtype) else 'character')
    return out


@pytest.fixture(scope='module')
def oracle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('clustree_overlay_oracle')
    meta, emb = _data()
    meta.astype(object).rename_axis('cell').reset_index().to_csv(tmp / 'obs.tsv', sep='\t', index=False,
                                                                 na_rep='NA')
    (tmp / 'types.json').write_text(json.dumps(_types(meta)))
    pd.DataFrame(emb, columns=['d1', 'd2', 'd3']).to_csv(tmp / 'emb.tsv', sep='\t', index=False,
                                                         float_format='%.17g')
    (tmp / 'oracle.R').write_text(R_TEMPLATE.replace('@SCRIPT@', str(R_SCRIPT)).replace('@BODY@', _body()))
    env = dict(os.environ, LC_ALL='C', LANG='C')
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp, capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr[-4000:]
    want = json.loads((tmp / 'out.json').read_text())
    a = ad.AnnData(np.zeros((N, 2)), obs=meta.rename(columns=_py_name), var=pd.DataFrame(index=['G1', 'G2']))
    a.obsm['X_umap'] = emb.copy()
    return a, want


# ---------------------------------------------------------------- helpers
def _frame(enc):
    return pd.DataFrame({c: enc['values'][c] for c in enc['columns']}, columns=enc['columns'])


R_NAMED = {'black': '#000000', 'grey75': '#BFBFBF', 'grey70': '#B3B3B3', 'white': '#FFFFFF'}


def _topic_from_r(w):
    """Map R hcl Dark 3 default colours to the scTidy topic_regulatory palette by level order."""
    n = len(w['limits']['colour'])
    r_default = [c.upper() for c in r_hcl_colors(n, 'Dark 3')]
    topic = [c.upper() for c in sctidy_palette(n, 'topic_regulatory')]
    return dict(zip(r_default, topic)), set(r_default)


def _translate(colours, mapping, allowed, tag):
    values = [_colour(c) for c in colours]
    assert set(values) <= allowed | {'#000000', '#FFFFFF', '#BFBFBF', '#ADADAD', 'NA'}, tag
    return [mapping.get(v, v) for v in values]


def _colour(v):
    if v is None or (not isinstance(v, str) and pd.isna(v)) or v == 'NA':
        return 'NA'
    return matplotlib.colors.to_hex(R_NAMED.get(v, v), keep_alpha=False).upper()


def _floats(values):
    return np.array([np.nan if v in ('NA', 'NaN') else float(v) for v in values], dtype=float)


def _close(got, exp, label):
    got = np.asarray(got, dtype=float)
    exp = _floats(exp)
    assert got.shape == exp.shape, label
    np.testing.assert_allclose(got, exp, rtol=1e-10, atol=0, equal_nan=True, err_msg=label)


def _py_kwargs(kw):
    kw = dict(kw)
    reduction = kw.pop('reduction', 'umap')
    # R's default prefix RNA_snn_res. is the Louvain columns here; scTidy's default prefix
    # follows the 'sctidy' workflow (seurat_leiden_igraph_res_), so it is passed explicitly.
    kw['prefix'] = PY_PREFIX[kw.get('prefix', 'RNA_snn_res.')]
    dims = kw.pop('dims', [1, 2])
    if 'node_size_range' in kw:
        kw['node_size_range'] = tuple(kw['node_size_range'])
    return dict(kw, reduction=reduction, components=(dims[0] - 1, dims[1] - 1))


_PREPARE = ('prefix', 'reduction', 'components', 'library_column')


def _overlay(a, kw):
    """prepare_clustree_overlay then plot_clustree_overlay on R-style kwargs."""
    kw = _py_kwargs(kw)
    prepared = prepare_clustree_overlay(a, **{k: kw.pop(k) for k in _PREPARE if k in kw})
    return prepared, plot_clustree_overlay(prepared, **kw)


def _run(a, kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out, plot = _overlay(a, kw)
        b = copy.deepcopy(plot)
        b._build()
    return out, b


GEOMS = {'GeomPoint': 'geom_point', 'GeomSegment': 'geom_segment', 'GeomLabelRepel': 'geom_label'}


def compare(b, w, label, *, skip_edge_colour=False):
    """Compare a built plotnine figure with one R build record (raises AssertionError)."""
    assert [type(l.geom).__name__ for l in b.layers] == [GEOMS[g] for g in w['geoms']], label
    for i, (layer, enc) in enumerate(zip(b.layers, w['layers'])):
        r, py = _frame(enc), layer.data.reset_index(drop=True)
        tag = f'{label}.layer{i}'
        assert len(py) == len(r), tag
        if not len(r):
            continue
        geom = w['geoms'][i]
        for col in ('x', 'y', 'xend', 'yend'):
            if col in r:
                _close(py[col], r[col], f'{tag}.{col}')
        if geom == 'GeomPoint':
            _close(py['size'], r['size'], f'{tag}.size')
            _close(py['stroke'], r['stroke'], f'{tag}.stroke')
            _close(py['alpha'], r['alpha'], f'{tag}.alpha')
            mapping, allowed = _topic_from_r(w)
            assert [_colour(c) for c in py.color] == _translate(r.colour, mapping, allowed, f'{tag}.colour'), f'{tag}.colour'
            assert [_colour(c) for c in py.fill] == _translate(r.fill, mapping, allowed, f'{tag}.fill'), f'{tag}.fill'
            # R shape 16 (solid) / 21 (filled, black border) are both plotnine 'o'; the fill
            # column (NA for 16) distinguishes them and is compared above.
            assert set(r['shape']) <= {'16', '21'} and set(py['shape']) == {'o'}, f'{tag}.shape'
        elif geom == 'GeomSegment':
            _close(py['size'], r['linewidth'], f'{tag}.linewidth')
            _close(py['alpha'], r['alpha'], f'{tag}.alpha')
            if not skip_edge_colour:
                mapping, allowed = _topic_from_r(w)
                assert [_colour(c) for c in py.color] == _translate(r.colour, mapping, allowed, f'{tag}.colour'), f'{tag}.colour'
            arrow = layer.geom.params['arrow']
            want = w['arrows'][i]
            _close([arrow.length * 72.27], [want[0]], f'{tag}.arrow')
            assert [str(arrow.angle), arrow.type, arrow.ends] == want[1:], f'{tag}.arrow'
        else:
            assert [str(v) for v in py.label] == list(r.label), f'{tag}.label'
            _close(py['size'] / _PT, r['size'], f'{tag}.size')
            assert set(r.alpha) == {'NA'} and set(py.alpha) == {1}, f'{tag}.alpha'   # NA = opaque
            assert {_colour(c) for c in py.color} == {_colour(c) for c in r.colour} == {'#000000'}
            assert {_colour(c) for c in py.fill} == {_colour(c) for c in r.fill} == {'#FFFFFF'}
    for aes, r_aes in [('color', 'colour'), ('fill', 'fill')]:
        assert [str(v) for v in b.scales.get_scales(aes).final_limits] == w['limits'][r_aes], f'{label}.{aes}'
    for aes in ('size', 'alpha'):
        _close(b.scales.get_scales(aes).final_limits, w['limits'][aes], f'{label}.{aes}.limits')
    labs = w['labs']
    got = dict(x=b.labels.x, y=b.labels.y, title=b.labels.title, size=b.labels.size, alpha=b.labels.alpha,
               colour=b.scales.get_scales('color').name, fill=b.scales.get_scales('fill').name)
    for k, v in got.items():
        want = labs[k][0]
        if k in ('x', 'y'):
            # R labels axes 'UMAP 1'; the package uses lowercase 'umap_1'.
            want = want.lower().replace(' ', '_')
        assert v == want, f'{label}.labs.{k}'
    # ggplot2 4: coord_equal() is CoordCartesian with ratio 1; plotnine uses coord_fixed(ratio=1).
    assert w['coord'] == ['CoordCartesian'], label
    if w['ratio'] == ['NA']:
        assert type(b.coordinates).__name__ == 'coord_cartesian', label
    else:
        assert type(b.coordinates).__name__ == 'coord_fixed', label
        _close([b.coordinates.ratio], w['ratio'], f'{label}.ratio')
    _close(b.layout.panel_params[0].x.range, w['xrange'], f'{label}.xrange')
    _close(b.layout.panel_params[0].y.range, w['yrange'], f'{label}.yrange')
    th, rt = b.theme.themeables, w['theme']
    assert b.theme.getp('legend_position') == w['legend'][0], label
    for key in ('axis_line', 'axis_ticks'):
        props = th[key].properties
        assert _colour(props['color']) == _colour(rt[key][0]), f'{label}.{key}'
        _close([props['linewidth'] / _PT], [rt[key][1]], f'{label}.{key}.linewidth')
    assert rt['title_face'] == ['plain'] and th['plot_title'].properties['weight'] == 'normal', label
    _close([th['text'].properties['size']], rt['base'], f'{label}.base_size')
    assert _colour(th['panel_background'].properties['facecolor']) == _colour(rt['panel_fill'][0])
    assert _colour(th['plot_background'].properties['facecolor']) == _colour(rt['plot_fill'][0])


# ---------------------------------------------------------------- tests
@pytest.mark.parametrize('name', list(CASES))
def test_clustree_overlay_matches_r(oracle, name):
    a, want = oracle
    before = a.copy()
    out, b = _run(a, CASES[name])
    compare(b, want['cases'][name], name)
    pd.testing.assert_frame_equal(a.obs, before.obs)
    np.testing.assert_array_equal(a.obsm['X_umap'], before.obsm['X_umap'])
    # Prepared nodes are exactly the R node layers (ascending resolution) and label layer.
    w = want['cases'][name]
    node_layers = [i for i, g in enumerate(w['geoms']) if g == 'GeomPoint'][1:]
    node_x = np.concatenate([_floats(_frame(w['layers'][i])['x']) for i in reversed(node_layers)])
    _close(out['nodes'].x, node_x, f'{name}.prepared nodes x')
    if CASES[name].get('label_nodes', True):
        assert out['nodes'].node.tolist() == _frame(w['layers'][-1]).label.tolist()


def test_clustree_r_bug_edge_colour_relabel(oracle):
    """clustree 0.5.1 relabels edge source levels positionally
    (levels(edges$from_r) <- levels(nodes$r)). When a lower resolution keeps
    no edge, later edges inherit the wrong resolution colour. Python keeps the
    true source resolution; everything else matches R."""
    a, want = oracle
    w = want['cases']['bug']
    out, b = _run(a, BUG)
    compare(b, w, 'bug', skip_edge_colour=True)
    # Layer order: background, nodes 0.3, edges -> 0.3, nodes 0.2, edges -> 0.2 (empty), ...
    assert len(_frame(w['layers'][4])) == 0 and len(_frame(w['layers'][2])) > 0
    mapping, allowed = _topic_from_r(w)
    r_colours = {mapping.get(_colour(c), _colour(c)) for c in _frame(w['layers'][2]).colour}
    py_colours = {_colour(c) for c in b.layers[2].data.color}
    level_colours = dict(zip(['0.1', '0.2', '0.3'],
                             [mapping.get(_colour(c), _colour(c)) for c in w['limits']['colour']]))
    fill = {lv: mapping.get(_colour(_frame(w['layers'][j]).fill[0]), _colour(_frame(w['layers'][j]).fill[0]))
            for lv, j in [('0.3', 1), ('0.2', 3), ('0.1', 5)]}
    assert {_colour(_frame(w['layers'][j]).fill[0]) for j in (1, 3, 5)} <= allowed
    assert r_colours == {fill['0.1']}          # R: edges 0.2 -> 0.3 drawn in the 0.1 colour
    assert py_colours == {fill['0.2']}         # Python: true source resolution 0.2
    assert set(level_colours) == {'0.1', '0.2', '0.3'}


@pytest.mark.parametrize('name', list(ERRORS))
def test_r_errors_are_python_errors(oracle, name):
    a, want = oracle
    assert want['errors'][name] == [True], name
    # an unknown reduction is a KeyError (resolve_reduction); everything else ValueError
    with pytest.raises(KeyError if name == 'reduction_missing' else ValueError):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _overlay(a, ERRORS[name])


def test_r_number_formatting(oracle, tmp_path):
    from sctidy.clustering.clustree_plotting import _r_num
    values = [0.1 + 0.2, 1 / 3, 123456.7, 1e15, 1e-5, 0.1234567890123456, 100, 0.001, 2.5e-4, 1e5, 123456,
              1e-4, 1234567, 100000.5, 1e16, 12345678901234567, 2e5, 1.5, 0.0, 12.0, 0.30000000000000004]
    script = ('x <- scan("in.txt", quiet = TRUE); writeLines(paste0("r", x), "out.txt")')
    (tmp_path / 'in.txt').write_text('\n'.join(f'{v!r}' for v in values) + '\n')
    proc = subprocess.run([RSCRIPT, '--vanilla', '-e', script], cwd=tmp_path, capture_output=True, text=True,
                          env=dict(os.environ, LC_ALL='C', LANG='C'))
    assert proc.returncode == 0, proc.stderr
    assert ['r' + _r_num(v) for v in values] == (tmp_path / 'out.txt').read_text().splitlines()


def test_oracle_design_is_discriminating(oracle):
    a, want = oracle
    # R sort differs from first appearance and from numeric order of string labels.
    first = list(dict.fromkeys(a.obs['seurat_louvain_res_0_8'].astype(str)))
    assert first != sorted(first) and sorted(first) != sorted(first, key=int)
    nodes = prepare_clustree_overlay(a, prefix='seurat_louvain_res_')['nodes']
    assert nodes.loc[nodes.resolution == .8, 'cluster_label'].tolist() == ['0', '1', '10', '2']
    numeric = prepare_clustree_overlay(a, prefix='res_')['nodes']
    labels = numeric.loc[numeric.resolution == 1.5, 'cluster_label'].tolist()
    assert labels == [str(i) for i in range(12)]                       # numeric matrix: numeric sort
    assert numeric.node.iloc[0] == 'r1e-04C0' and 'r1e+05C0' in set(numeric.node)
    mixed = prepare_clustree_overlay(a, prefix='mix_')['nodes']
    assert mixed.cluster_label.iloc[0] == ' 1' and ' 2' in set(mixed.cluster_label)   # format() padding
    assert mixed.loc[mixed.resolution == 1, 'cluster_label'].tolist() == ['A', 'B', 'a', 'b']
    tie = prepare_clustree_overlay(a, prefix='tie_')['edges']
    assert (tie.incoming_proportion == .5).sum() == 2                  # strict > drops exact ties
    assert len(_frame(want['cases']['tie']['layers'][2])) == 2
    assert all(len(_frame(enc)) == 0 for g, enc in zip(want['cases']['no_edges']['geoms'],
                                                       want['cases']['no_edges']['layers'])
               if g == 'GeomSegment')
