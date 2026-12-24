"""prepare_clustree / plot_clustree: the clustree tree (clustree::clustree port).

The R oracle runs clustree 0.5.1 (ggraph 2.2.2, igraph 2.3.4) in the reference
R environment on synthetic clusterings and compares the graph and the tree
layout (``return = 'graph'`` / ``'layout'``): node names, sizes, edges, counts,
in_prop and core flags exactly, coordinates to 1e-12. Pixels are not compared.
"""
from tests import _paths
import os
import subprocess

import anndata as ad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from sctidy.clustering.clustree_plotting import plot_clustree, prepare_clustree
from sctidy.core.tidy_object import sctidy_object


def _nested(n, ks, noise, seed, letters=False):
    """Clusterings that mostly refine one another, with a share of reassigned cells."""
    rng = np.random.default_rng(seed)
    base = rng.random(n)
    out = []
    for k in ks:
        labels = np.minimum((base * k).astype(int), k - 1)
        flip = rng.random(n) < noise
        labels[flip] = rng.integers(0, k, flip.sum())
        out.append(np.array([f'{v}' if not letters else 'c' + str(v) for v in labels], dtype=object)
                   if letters else labels)
    return out


def _adata(columns):
    n = len(next(iter(columns.values())))
    obs = pd.DataFrame(columns, index=[f'c{i}' for i in range(n)])
    return ad.AnnData(np.zeros((n, 1)), obs=obs)


CASES = {
    # name: (resolutions, cluster counts, noise, seed, string labels)
    'refining': (['0_1', '0_2', '0_4', '0_8', '1_2'], [1, 2, 3, 5, 8], .05, 1, False),
    'noisy': (['0_2', '0_4', '0_5', '0_6', '1_0', '1_5'], [2, 4, 4, 7, 10, 12], .15, 2, False),
    'merging': (['0_3', '0_6', '0_9'], [3, 6, 9], .4, 3, False),
    'strings': (['0_1', '0_5', '2_0'], [2, 5, 12], .1, 4, True),   # '10' sorts before '2'
}
OPTIONS = {
    'default': dict(),
    'no_filter': dict(prop_filter=0),
    'strict': dict(prop_filter=.3),
    'count': dict(count_filter=5),
    'subset': dict(resolutions=[0.2, 0.5, 1.5]),
}
RUNS = [('refining', 'default'), ('refining', 'no_filter'), ('noisy', 'default'),
        ('noisy', 'no_filter'), ('noisy', 'strict'), ('noisy', 'count'), ('noisy', 'subset'),
        ('merging', 'default'), ('merging', 'no_filter'), ('strings', 'default')]


def _case(name):
    tokens, ks, noise, seed, letters = CASES[name]
    labels = _nested(400, ks, noise, seed, letters)
    return {f'res_{t}': v for t, v in zip(tokens, labels)}


def test_tree_structure_and_core_edges():
    a = _adata(_case('refining'))
    got = prepare_clustree(a, prefix='res_')
    nodes, edges = got['nodes'], got['edges']
    assert got['resolutions'].label.tolist() == ['0.1', '0.2', '0.4', '0.8', '1.2']
    assert nodes.groupby('level').n.sum().tolist() == [400] * 5
    assert nodes.node.iloc[0] == 'res_0.1C0'
    assert (edges.incoming_proportion > 0.1).all() and (edges.n > 0).all()
    # Each node below the top has core edges = its kept incoming edges with the largest share.
    for target, group in edges.groupby('target'):
        assert group.is_core.tolist() == (group.incoming_proportion
                                          == group.incoming_proportion.max()).tolist()
    # Root on top: y decreases with the tree depth; the lowest resolution is the highest row.
    assert nodes.loc[nodes.level == 0, 'y'].iloc[0] == nodes.y.max()
    at = nodes.set_index('node_id')
    assert np.allclose(edges.x, at.loc[edges.source, 'x']) and np.allclose(edges.yend, at.loc[edges.target, 'y'])


def test_filters_and_resolutions_select_edges_and_columns():
    a = _adata(_case('noisy'))
    old = a.copy()
    full = prepare_clustree(a, prefix='res_', prop_filter=0)
    strict = prepare_clustree(a, prefix='res_', prop_filter=.3)
    counted = prepare_clustree(a, prefix='res_', prop_filter=0, count_filter=5)
    assert set(zip(strict['edges'].source, strict['edges'].target)) == set(
        zip(*full['edges'].loc[full['edges'].incoming_proportion > .3, ['source', 'target']].T.values))
    assert (counted['edges'].n > 5).all()
    assert len(counted['edges']) == (full['edges'].n > 5).sum()
    sub = prepare_clustree(a, prefix='res_', resolutions=[1.5, 0.2])
    assert sub['resolutions'].column.tolist() == ['res_0_2', 'res_1_5']
    assert set(sub['nodes'].level) == {0, 1}
    one = prepare_clustree(a, prefix='res_', resolutions=0.4)
    assert len(one['edges']) == 0 and len(one['nodes']) == 4
    fig = plot_clustree(one).draw(); fig.canvas.draw(); plt.close(fig)
    from anndata.tests.helpers import assert_equal
    assert_equal(a, old)


def test_plot_layers_scales_and_options():
    prepared = prepare_clustree(_adata(_case('noisy')), prefix='res_')
    p = plot_clustree(prepared)
    names = [type(layer.geom).__name__ for layer in p.layers]
    assert names == ['geom_clustree_edge', 'geom_clustree_edge', 'geom_point', 'geom_text']
    pd.testing.assert_frame_equal(p.data.drop(columns='resolution_label'),
                                  prepared['nodes'].drop(columns='resolution_label'))
    assert p.layers[0].geom.params['end_cap'] == pytest.approx(14.25)
    assert p.layers[0].geom.params['start_cap'] == pytest.approx(0.1)
    wide = plot_clustree(prepared, highlight_core=True, edge_width=2, edge_arrow=False)
    assert [layer.geom.aes_params['size'] for layer in wide.layers[:2]] == [2, 4]
    assert wide.layers[0].geom.params['arrow'] is None and 'end_cap' not in wide.layers[0].geom.aes_params
    both = plot_clustree(prepared, edge_arrow_ends='both')
    assert both.layers[0].geom.params['start_cap'] == pytest.approx(14.25)
    for fig_plot in (p, wide, both, plot_clustree(prepared, show_axis=True, title='T')):
        fig = fig_plot.draw(); fig.canvas.draw(); plt.close(fig)
    axis = plot_clustree(prepared, show_axis=True)
    fig = axis.draw(); fig.canvas.draw()
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ['1.5', '1', '0.6', '0.5', '0.4', '0.2']
    plt.close(fig)
    # Node sizes are ggplot2 shape-19 diameters: (4, 15) mm-size range -> plotnine range.
    from sctidy.clustering.clustree_plotting import _r_point_size
    scale = [s for s in p.scales if 'size' in s.aesthetics][0]
    assert (scale.palette(0), scale.palette(1)) == pytest.approx((_r_point_size(4), _r_point_size(15)))


def test_resolution_colours_are_fixed_across_selections():
    from matplotlib.colors import to_hex
    from sctidy.plotting._rplot_scales import r_hue_pal
    a = _adata(_case('noisy'))
    full = prepare_clustree(a, prefix='res_')['resolutions'].set_index('label').color
    assert full.tolist() == sctidy_palette(6, 'topic_regulatory')
    sub = prepare_clustree(a, prefix='res_', resolutions=[0.4, 1.5])
    assert sub['resolutions'].color.tolist() == full[['0.4', '1.5']].tolist()
    fig = plot_clustree(sub).draw()
    fig.canvas.draw()
    points = [c for c in fig.axes[0].collections if type(c).__name__ == 'PathCollection']
    drawn = {to_hex(c, keep_alpha=False) for coll in points for c in coll.get_facecolor()}
    assert drawn == {full['0.4'].lower(), full['1.5'].lower()}
    plt.close(fig)
    # A prepared table without colours (older plot data) falls back to the listed resolutions.
    old = dict(sub, resolutions=sub['resolutions'].drop(columns='color'))
    fig = plot_clustree(old).draw()
    fig.canvas.draw()
    points = [c for c in fig.axes[0].collections if type(c).__name__ == 'PathCollection']
    assert {to_hex(c, keep_alpha=False) for coll in points for c in coll.get_facecolor()} == {
        c.lower() for c in sctidy_palette(2, 'topic_regulatory')}
    plt.close(fig)


def _drawn_edges(fig):
    """Shaft and arrowhead paths (pixels) of the edge collections of a drawn figure."""
    shafts, heads = [], []
    for coll in fig.axes[0].collections:
        if type(coll).__name__ == '_CappedEdges':
            for path in coll.get_paths():
                v = path.vertices
                if np.isnan(v).any():
                    continue
                (shafts if len(v) == 2 else heads).append(v)
    return np.array(shafts), np.array(heads)


@pytest.mark.parametrize('figure_size', [(6.4, 4.8), (12, 3)])
def test_capped_edges_and_arrowheads_keep_their_page_size(figure_size):
    from plotnine import theme
    prepared = prepare_clustree(_adata(_case('merging')), prefix='res_')
    fig = (plot_clustree(prepared) + theme(figure_size=figure_size)).draw()
    fig.canvas.draw()
    ax, dpi = fig.axes[0], fig.dpi
    shafts, heads = _drawn_edges(fig)
    assert len(shafts) == len(prepared['edges']) and len(heads) == len(shafts)
    nodes = ax.transData.transform(prepared['nodes'][['x', 'y']].to_numpy())
    edges = prepared['edges']
    at = dict(zip(prepared['nodes'].node_id, range(len(nodes))))
    target = nodes[[at[t] for t in edges.target]]
    source = nodes[[at[s] for s in edges.source]]
    # Arrow end stops 1.5 x mean(4, 15) = 14.25 pt before the target centre, the tail 0.1 pt
    # after the source centre (the collections draw the non-core edges first).
    order = np.r_[np.flatnonzero(~edges.is_core), np.flatnonzero(edges.is_core)]
    pt = dpi / 72.27
    np.testing.assert_allclose(np.hypot(*(shafts[:, 1] - target[order]).T), 14.25 * pt, rtol=1e-9)
    np.testing.assert_allclose(np.hypot(*(shafts[:, 0] - source[order]).T), 0.1 * pt, rtol=1e-6)
    # Open arrowheads: two 7.5 pt barbs (edge_width 1.5 x 5) at 30 degrees from the shaft.
    np.testing.assert_allclose(heads[:, 1], shafts[:, 1], atol=1e-9)
    for barb in (heads[:, 0], heads[:, 2]):
        back = barb - heads[:, 1]
        np.testing.assert_allclose(np.hypot(*back.T), 7.5 * pt, rtol=1e-9)
        shaft = shafts[:, 0] - shafts[:, 1]
        cos = (back * shaft).sum(1) / np.hypot(*back.T) / np.hypot(*shaft.T)
        np.testing.assert_allclose(cos, np.cos(np.deg2rad(30)), rtol=1e-9)
    plt.close(fig)


def test_object_methods_and_errors():
    a = _adata(_case('refining'))
    obj = sctidy_object(a)
    prepared = obj.prepare_clustree(prefix='res_', resolutions=[0.1, 0.4])
    assert prepared.plot_functions == ('plot_clustree',)
    pd.testing.assert_frame_equal(prepared['edges'],
                                  prepare_clustree(a, prefix='res_', resolutions=[0.1, 0.4])['edges'])
    fig = obj.plot_clustree(prefix='res_', show_axis=True)
    assert fig.prepared.prepared_by == 'prepare_clustree'
    plt.close(fig.draw())
    for kwargs, error in ((dict(prefix=''), ValueError), (dict(prefix='res_', prop_filter=1.5), ValueError),
                          (dict(prefix='res_', count_filter=-1), ValueError),
                          (dict(prefix='res_', count_filter=401), ValueError),
                          (dict(prefix='res_', resolutions=[9]), ValueError),
                          (dict(prefix='none_'), ValueError)):
        with pytest.raises(error):
            prepare_clustree(a, **kwargs)
    a.obs.loc['c3', 'res_0_2'] = np.nan
    with pytest.raises(ValueError, match='missing cluster assignments'):
        prepare_clustree(a, prefix='res_')
    prepared = prepare_clustree(_adata(_case('refining')), prefix='res_')
    for kwargs in (dict(node_size_range=(5, 2)), dict(edge_width=0), dict(edge_arrow='yes'),
                   dict(edge_arrow_ends='end'), dict(title=''), dict(show_axis=1)):
        with pytest.raises(ValueError):
            plot_clustree(prepared, **kwargs)
    with pytest.raises(TypeError):
        plot_clustree({'nodes': prepared['nodes']})


def test_show_axis_rejects_trees_whose_depths_are_not_resolutions():
    # A cluster whose incoming edges are all filtered becomes a root of its own.
    a = _adata({'res_0_1': np.repeat([0, 1], 50), 'res_0_2': np.r_[np.repeat([0, 1], 45), np.full(10, 2)]})
    a.obs['res_0_2'] = np.where(np.arange(100) % 10 == 0, 2, a.obs['res_0_2'])
    prepared = prepare_clustree(a, prefix='res_', prop_filter=.9)
    if len(set(prepared['nodes'].y)) != 2:
        with pytest.raises(ValueError, match='show_axis'):
            plot_clustree(prepared, show_axis=True)
    plt.close(plot_clustree(prepared).draw())


R_ORACLE = r'''
suppressPackageStartupMessages(library(clustree))
runs <- read.csv('runs.csv', stringsAsFactors = FALSE)
for (i in seq_len(nrow(runs))) {
  df <- read.csv(runs$file[i], check.names = FALSE, colClasses = runs$class[i])
  args <- list(df, prefix = 'res.', prop_filter = runs$prop_filter[i], count_filter = runs$count_filter[i])
  lay <- do.call(clustree, c(args, return = 'layout'))
  g <- do.call(clustree, c(args, return = 'graph'))
  e <- igraph::as_data_frame(g, 'edges')
  write.csv(data.frame(node = lay$node, x = sprintf('%.17g', lay$x), y = sprintf('%.17g', lay$y),
                       size = lay$size), sprintf('out_%d_nodes.csv', i), row.names = FALSE)
  write.csv(data.frame(from = e$from, to = e$to, count = e$count, in_prop = sprintf('%.17g', e$in_prop),
                       is_core = e$is_core), sprintf('out_%d_edges.csv', i), row.names = FALSE)
}
writeLines(c(as.character(packageVersion('clustree')), as.character(packageVersion('ggraph')),
             as.character(packageVersion('igraph'))), 'versions.txt')
'''


@pytest.mark.skipif(not os.path.exists(_paths.RSCRIPT), reason='reference R missing')
def test_r_clustree_oracle(tmp_path):
    rows, expected = [], []
    for i, (case, option) in enumerate(RUNS, start=1):
        columns = _case(case)
        opts = OPTIONS[option]
        if 'resolutions' in opts:
            wanted = {f'res_{str(r).replace(".", "_")}' for r in opts['resolutions']}
            r_columns = {k: v for k, v in columns.items() if k in wanted}
        else:
            r_columns = columns
        frame = pd.DataFrame({'res.' + k[4:].replace('_', '.').removesuffix('.0'): v
                              for k, v in r_columns.items()})
        file = f'in_{i}.csv'
        frame.to_csv(tmp_path / file, index=False)
        rows.append(dict(file=file, cls='character' if CASES[case][4] else 'integer',
                         prop_filter=opts.get('prop_filter', .1), count_filter=opts.get('count_filter', 0)))
        expected.append(prepare_clustree(_adata(columns), prefix='res_', **opts))
    pd.DataFrame(rows).rename(columns={'cls': 'class'}).to_csv(tmp_path / 'runs.csv', index=False)
    (tmp_path / 'oracle.R').write_text(R_ORACLE)
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path, capture_output=True,
                          text=True, env=_paths.r_env(dict(os.environ, LC_ALL='C', LANG='C')))
    if proc.returncode != 0 and 'clustree' in proc.stderr and 'there is no package' in proc.stderr:
        pytest.skip('clustree is not installed in the reference R library')
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert (tmp_path / 'versions.txt').read_text().split() == ['0.5.1', '2.2.2', '2.3.4']
    for i, got in enumerate(expected, start=1):
        r_nodes = pd.read_csv(tmp_path / f'out_{i}_nodes.csv', dtype={'x': float, 'y': float})
        r_edges = pd.read_csv(tmp_path / f'out_{i}_edges.csv')
        nodes, edges = got['nodes'], got['edges']
        assert nodes.node.str.replace('res_', 'res.', n=1, regex=False).tolist() == r_nodes.node.tolist(), RUNS[i - 1]
        assert nodes.n.tolist() == r_nodes['size'].tolist()
        np.testing.assert_allclose(nodes[['x', 'y']].to_numpy(), r_nodes[['x', 'y']].to_numpy(), rtol=0, atol=1e-12)
        index = {node_id: k + 1 for k, node_id in enumerate(nodes.node_id)}
        assert [index[s] for s in edges.source] == r_edges['from'].tolist(), RUNS[i - 1]
        assert [index[t] for t in edges.target] == r_edges['to'].tolist()
        assert edges.n.tolist() == r_edges['count'].tolist()
        np.testing.assert_allclose(edges.incoming_proportion, r_edges.in_prop, rtol=0, atol=1e-14)
        assert edges.is_core.tolist() == r_edges.is_core.tolist()
