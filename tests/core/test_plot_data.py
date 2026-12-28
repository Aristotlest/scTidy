"""prepare_*(...).plot_*(): typed plot data, object methods and unchanged native results."""
import importlib
import inspect
import pickle

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sctidy import sctidy_dict, sctidy_object
from sctidy.core import plot_data as pdm
from sctidy.core.plot_data import sctidy_plot_dict, sctidy_plot_table
from sctidy.stats.composition_plotting import prepare_cell_type_percentage
from sctidy.plotting.dotplot import plot_dotplot, prepare_dotplot
from sctidy.plotting.embedding_plotting import plot_umap, prepare_umap
from sctidy.qc.plotting import prepare_qc_plots


@pytest.fixture
def adata():
    rng = np.random.default_rng(0)
    x = sp.csr_matrix(rng.poisson(1, (60, 5)).astype(float))
    obs = pd.DataFrame({'cl': pd.Categorical(rng.choice(['a', 'b'], 60)),
                        'sample_id': rng.choice(['s1', 's2'], 60),
                        'nCount_RNA': rng.integers(100, 200, 60),
                        'nFeature_RNA': rng.integers(50, 90, 60), 'pct_mt': rng.random(60)},
                       index=[f'c{i}' for i in range(60)])
    a = ad.AnnData(x, obs=obs, var=pd.DataFrame(index=list('ABCDE')))
    a.layers['lognorm'] = x.copy()
    a.obsm['X_umap'] = rng.normal(size=(60, 2))
    return a


# Producers that live in another module than their plot function
_PRODUCER_MODULE = {'run_mfuzz': 'stats.timecourse_analysis', 'correlate_gene_scores': 'stats.gene_score_correlation',
                    'calculate_gene_score_correlation': 'stats.gene_score_correlation',
                    'infer_cellchat_communication': 'communication.cellchat',
                    'summarize_composition': 'stats.sample_analysis',
                    'summarize_pyscenic_auc': 'regulon.specificity'}


def _producer(prepared_by, paths):
    modules = [_PRODUCER_MODULE[prepared_by]] if prepared_by in _PRODUCER_MODULE else \
        sorted({p.rsplit('.', 1)[0] for p in paths})
    found = [getattr(importlib.import_module(f'sctidy.{m}'), prepared_by, None) for m in modules]
    return [f for f in found if f is not None]


def test_every_registered_plot_function_exists_and_takes_the_prepared_data():
    for prepared_by, paths in pdm._PLOTS.items():
        assert _producer(prepared_by, paths), prepared_by
        for path in paths:
            module, name = path.rsplit('.', 1)
            function = getattr(importlib.import_module(f'sctidy.{module}'), name)
            first = next(iter(inspect.signature(function).parameters.values()))
            assert first.kind in (first.POSITIONAL_ONLY, first.POSITIONAL_OR_KEYWORD), path
            assert hasattr(sctidy_plot_dict, name) and hasattr(sctidy_plot_table, name)


def test_every_registered_function_is_decorated():
    for prepared_by, paths in pdm._PLOTS.items():
        found = _producer(prepared_by, paths)
        assert found and all(getattr(f, '_plot_data', False) for f in found), prepared_by


def test_dict_result_chains_and_matches_the_function_form(adata):
    umap = prepare_umap(adata, cell_type_column='cl')
    assert type(umap) is sctidy_plot_dict and isinstance(umap, sctidy_dict)
    assert umap.prepared_by == 'prepare_umap' and umap.plot_functions == ('plot_umap',)
    assert type(umap.native()) is dict and umap.native().keys() == umap.keys()
    assert umap.plot_umap().data.equals(plot_umap(umap.native()).data)
    assert not hasattr(umap, 'plot')


def test_table_result_chains_keeps_values_and_degrades_on_selection(adata):
    dots = prepare_dotplot(adata, source='layer:lognorm', cell_type_column='cl',
                                  features=['A', 'B'])
    assert type(dots) is sctidy_plot_table and isinstance(dots, pd.DataFrame)
    assert dots.type == 'sctidy_plot_table'
    native = dots.native()
    assert type(native) is pd.DataFrame
    pd.testing.assert_frame_equal(native, pd.DataFrame(dots))
    assert type(dots[['group']]) is pd.DataFrame and type(dots.copy()) is pd.DataFrame
    assert dots.plot_dotplot().data.equals(plot_dotplot(native).data)

def test_table_keeps_the_pandas_plot_accessor(adata):
    from pandas.plotting import PlotAccessor
    dots = prepare_dotplot(adata, source='layer:lognorm', cell_type_column='cl',
                                  features=['A', 'B'])
    assert type(dots.plot) is PlotAccessor
    ax = dots.plot.scatter(x='avg_exp_scaled', y='pct_exp')
    assert type(ax).__name__ == 'Axes'


def test_wrong_plot_method_names_the_right_one(adata):
    umap = prepare_umap(adata, cell_type_column='cl')
    with pytest.raises(TypeError, match=r'plot_dotplot does not draw the result of '
                                        r'prepare_umap; use \.plot_umap\(\)'):
        umap.plot_dotplot()


def test_several_plot_functions_default_first(adata):
    qc = prepare_qc_plots(adata.obs)
    assert qc.plot_functions == ('plot_qc_metrics', 'plot_qc_scatter')
    qc.plot_qc_metrics()
    qc.plot_qc_scatter()


def test_feature_panels_chain(adata):
    panels = prepare_umap(adata, features=['A', 'B'], source='layer:lognorm')
    assert type(panels) is sctidy_plot_dict
    panels.plot_umap()


def test_object_methods_return_plot_data_with_the_function_values(adata):
    obj = sctidy_object(adata)
    umap = obj.prepare_umap(cell_type_column='cl')
    assert type(umap) is sctidy_plot_dict
    pd.testing.assert_frame_equal(umap['df'], prepare_umap(adata, cell_type_column='cl')['df'])
    dots = obj.prepare_dotplot(source='layer:lognorm', cell_type_column='cl', features=['A'])
    assert type(dots) is sctidy_plot_table
    violin = obj.prepare_sc_violin(source='layer:lognorm', features=['A'], groupby='cl')
    assert type(violin) is sctidy_plot_table
    violin.plot_sc_violin()
    share = obj.prepare_cell_type_percentage('sample_id', 'cl')
    assert type(share) is sctidy_plot_dict
    expected = prepare_cell_type_percentage(adata.obs, 'sample_id', 'cl')
    pd.testing.assert_frame_equal(share['table'], expected['table'])
    share.plot_cell_type_percentage()


def test_internal_calls_receive_native_results(adata):
    # sc_qc_filter and nested feature panels call prepare_* from inside the package
    from sctidy.plotting import embedding_plotting as emb
    panels = emb.prepare_umap(adata, features=['A', 'B'], source='layer:lognorm')
    assert all(type(v) is not sctidy_plot_dict for v in panels['feature_panels'].values())
    assert pdm._make_plot_data([1], 'prepare_umap') == [1]


def test_pipe_and_map_return_plot_data_like_a_direct_call(adata):
    obj = sctidy_object(adata)
    piped = obj.pipe(prepare_umap, cell_type_column='cl')
    assert type(piped) is sctidy_plot_dict and piped.plot_functions == ('plot_umap',)
    mapped = sctidy_dict(a=obj).map(prepare_umap, cell_type_column='cl')
    assert type(mapped['a']) is sctidy_plot_dict


def test_plot_methods_have_params():
    for cls in (sctidy_plot_dict, sctidy_plot_table):
        assert cls.plot_umap.params()['parameter'].tolist() == ['*args', '**kwargs']


def test_pickle_round_trip(adata):
    umap = prepare_umap(adata, cell_type_column='cl')
    dots = prepare_dotplot(adata, source='layer:lognorm', cell_type_column='cl', features=['A'])
    for value in (umap, dots):
        back = pickle.loads(pickle.dumps(value))
        assert type(back) is type(value) and back.prepared_by == value.prepared_by


def test_plot_data_pickled_under_a_former_name_loads_under_the_new_name(adata):
    dots = prepare_dotplot(adata, source='layer:lognorm', cell_type_column='cl', features=['A'])
    umap = prepare_umap(adata, cell_type_column='cl')
    # What pickles written before the 2026-12-09 rename contain.
    old_dots = pdm._rebuild_table(dots.native(), 'prepare_seurat_dotplot')
    old_umap = pdm._rebuild_dict(dict(umap), 'prepare_seurat_umap')
    assert old_dots.prepared_by == 'prepare_dotplot' and old_umap.prepared_by == 'prepare_umap'
    assert old_dots.plot_functions == ('plot_dotplot',) and old_umap.plot_functions == ('plot_umap',)
    assert set(pdm._FORMER_NAMES.values()) <= set(pdm._PLOTS)


def test_unknown_prepare_name_rejected():
    with pytest.raises(ValueError, match='unknown plot data source'):
        sctidy_plot_dict({}, prepared_by='prepare_nothing')


# ---------------------------------------------- analysis results drawn as they are
def test_analysis_results_chain_to_their_plot(adata):
    from sctidy.stats.timecourse_analysis import run_mfuzz
    from sctidy.stats.timecourse_plotting import plot_mfuzz_clusters
    from sctidy.stats.sample_analysis import summarize_composition
    from sctidy.plotting.visualization import plot_composition, summarize_expression, plot_expression_summary
    rng = np.random.default_rng(0)
    expression = pd.DataFrame(rng.normal(size=(24, 4)), index=[f'g{i}' for i in range(24)],
                              columns=[f't{i}' for i in range(4)])
    fuzz = run_mfuzz(expression, n_clusters=3, m=2)
    assert type(fuzz) is sctidy_plot_dict and fuzz.plot_functions == ('plot_mfuzz_clusters',)
    assert fuzz.plot_mfuzz_clusters().data.equals(plot_mfuzz_clusters(fuzz.native()).data)
    share = summarize_composition(adata, sample_column='sample_id', groupby='cl')
    assert type(share) is sctidy_plot_table
    assert share.plot_composition().data.equals(plot_composition(share.native()).data)
    expr = summarize_expression(adata, source='layer:lognorm', features=['A', 'B'], groupby='cl')
    assert type(expr) is sctidy_plot_table
    expr.plot_expression_summary(feature='A')
    with pytest.raises(TypeError, match=r'use \.plot_expression_summary\(\)'):
        expr.plot_composition()


def test_cellphonedb_table_chains():
    from sctidy.communication.cellphonedb import tidy_cellphonedb_interactions
    wide = pd.DataFrame({'id_cp_interaction': ['CPI-0', 'CPI-1'],
                         'interacting_pair': ['TGFB1_TGFBR1', 'IL6_IL6R'],
                         'rank': [0.25, 0.5], 'A|B': [0.8, 2.4], 'B|A': [np.nan, 0.9]})
    tidy = tidy_cellphonedb_interactions(wide)
    assert type(tidy) is sctidy_plot_table
    plot = tidy.plot_cellphonedb_interactions(top_n=2)
    assert type(plot).__name__ == 'ggplot'


def test_conditional_results():
    from sctidy.regulon.specificity import summarize_pyscenic_auc
    from sctidy.trajectory.monocle3_trajectory import learn_monocle3_graph
    auc = pd.DataFrame({'R1': [0., 0.5, 0.8, 0.6]}, index=['c1', 'c2', 'c3', 'c4'])
    meta = pd.DataFrame({'celltype': ['A'] * 4, 'sample_id': ['s1', 's1', 's2', 's2']},
                        index=auc.index)
    assert type(summarize_pyscenic_auc(auc, meta, level='sample')) is sctidy_plot_table
    assert type(summarize_pyscenic_auc(auc, meta)) is pd.DataFrame       # level='group'
    t = np.linspace(0, 1, 60)
    emb = pd.DataFrame(np.c_[t * 5, t * 0], index=[f'c{i}' for i in range(60)],
                       columns=['UMAP_1', 'UMAP_2'])
    graph = learn_monocle3_graph(emb, n_centers=10, max_iter=20, minimal_branch_len=2)
    assert type(graph) is sctidy_plot_dict
    graph.plot_monocle3_graph()
    obj = sctidy_object(ad.AnnData(np.zeros((60, 1)), obs=pd.DataFrame(index=emb.index),
                                   obsm={'X_umap': emb.to_numpy()}))
    out = learn_monocle3_graph(obj, reduction='umap', n_centers=10, max_iter=20,
                               minimal_branch_len=2)
    assert type(out) is sctidy_object                                  # graph stored in uns


def test_object_analysis_and_plot_methods(adata):
    obj = sctidy_object(adata)
    expr = obj.summarize_expression(source='layer:lognorm', features=['A'], groupby='cl')
    assert type(expr) is sctidy_plot_table
    expr.plot_expression_summary(feature='A')
    share = obj.summarize_composition(sample_column='sample_id', groupby='cl')
    assert type(share) is sctidy_plot_table
    share.plot_composition()
    assert type(obj.plot_embedding(reduction='umap', color='cl')).__name__ == 'ggplot'
    assert type(obj.plot_feature(reduction='umap', source='layer:lognorm', feature='A')).__name__ == 'ggplot'
    obj.plot_qc_overview(qc_columns=('nFeature_RNA', 'nCount_RNA', 'pct_mt'))
    obj.plot_annotated_heatmap(features=['A', 'B'], sort_by='cl', source='layer:lognorm')
    obj.plot_expression_violin(['A'], groupby='cl', source='layer:lognorm')


def test_object_nichenet_and_score_correlation_results_are_plot_data(monkeypatch):
    import sctidy.communication.nichenet as nn
    import sctidy.stats.gene_score_correlation as gsc
    monkeypatch.setattr(nn, 'run_nichenet', lambda *a, **k: {'ligand_target_matrix': None})
    monkeypatch.setattr(gsc, 'calculate_gene_score_correlation', lambda *a, **k: {'correlation': None})
    obj = sctidy_object(ad.AnnData(np.zeros((2, 1))))
    nichenet = obj.run_nichenet(source='X', groupby='g', receiver='r', condition_column='c',
                                condition_oi='a', condition_reference='b')
    assert type(nichenet) is sctidy_plot_dict
    assert nichenet.plot_functions == ('plot_nichenet_ligand_target_heatmap',)
    corr = obj.calculate_gene_score_correlation(['A'], ['B'])
    assert corr.plot_functions == ('plot_gene_score_correlation',)


def test_registered_analysis_functions_are_decorated():
    from sctidy.communication import cellchat as sc_cellchat, nichenet as sc_nichenet
    from sctidy.stats import gene_score_correlation
    for f in (sc_cellchat.infer_cellchat_communication, sc_nichenet.run_nichenet,
              gene_score_correlation.correlate_gene_scores,
              gene_score_correlation.calculate_gene_score_correlation):
        assert f._plot_data


_ONE_STEP = {  # object method -> (module, call arguments: prepare part, plot part)
    'umap': ('plotting.embedding_plotting', dict(cell_type_column='cl'), dict(point_size=2, show_counts=False)),
    'dotplot': ('plotting.dotplot', dict(source='layer:lognorm', cell_type_column='cl', features=['A', 'B']),
                dict(point_size=6, title='t')),
    'sc_violin': ('plotting.expression_violin', dict(source='layer:lognorm', features=['A'], groupby='cl'),
                  dict(point_size=0.1, random_seed=7)),
    'spatial': ('spatial.spatial_plots', dict(coordinate_key='spatial', cell_type_column='cl'),
                dict(y_direction='down', point_size=2)),
    'cell_type_percentage': ('stats.composition_plotting', dict(groupby='sample_id', cell_type_column='cl'),
                             dict(show_value=False, bar_width=0.5)),
    'clustree': ('clustering.clustree_plotting', dict(prefix='cl_res_', prop_filter=0),
                 dict(edge_width=1, show_axis=True)),
}


def _layers(plot):
    return [(type(layer.geom).__name__, layer.geom.aes_params) for layer in plot.layers]


@pytest.mark.parametrize('name', sorted(_ONE_STEP))
def test_one_step_object_plot_methods_draw_the_prepare_then_plot_result(adata, name):
    module, prep, plot = _ONE_STEP[name]
    adata.obsm['spatial'] = np.random.default_rng(1).uniform(0, 100, (adata.n_obs, 2))
    adata.obs['cl_res_0_1'] = adata.obs['cl'].astype(str)
    adata.obs['cl_res_0_2'] = np.random.default_rng(2).choice(['x', 'y', 'z'], adata.n_obs)
    mod = importlib.import_module(f'sctidy.{module}')
    data = adata.obs if name == 'cell_type_percentage' else adata
    expected = getattr(mod, f'plot_{name}')(getattr(mod, f'prepare_{name}')(data, **prep), **plot)
    fig = getattr(sctidy_object(adata), f'plot_{name}')(**prep, **plot)
    assert type(fig).__qualname__ == type(expected).__qualname__  # violin/spatial classes are made per call
    pd.testing.assert_frame_equal(fig.data, expected.data)
    assert _layers(fig) == _layers(expected)
    # The figure carries its prepare result as plot data that redraws the same figure.
    prepared = getattr(sctidy_object(adata), f'prepare_{name}')(**prep)
    assert type(fig.prepared) is type(prepared) and fig.prepared.prepared_by == f'prepare_{name}'
    assert fig.prepared.plot_functions == prepared.plot_functions
    if isinstance(prepared, pd.DataFrame):
        pd.testing.assert_frame_equal(fig.prepared, prepared)
    else:
        assert list(fig.prepared) == list(prepared)
        for key, value in prepared.items():
            if isinstance(value, pd.DataFrame):
                pd.testing.assert_frame_equal(fig.prepared[key], value)
    redrawn = getattr(fig.prepared, f'plot_{name}')(**plot)
    pd.testing.assert_frame_equal(redrawn.data, fig.data)
    assert _layers(redrawn) == _layers(fig)


@pytest.mark.parametrize('name', sorted(_ONE_STEP))
def test_one_step_object_plot_methods_take_every_prepare_and_plot_argument(name):
    """The method signature is the prepare method's arguments followed by the plot function's."""
    mod = importlib.import_module(f'sctidy.{_ONE_STEP[name][0]}')
    method = inspect.signature(getattr(sctidy_object, f'plot_{name}')).parameters
    prep = inspect.signature(getattr(sctidy_object, f'prepare_{name}')).parameters
    plot = list(inspect.signature(getattr(mod, f'plot_{name}')).parameters.values())[1:]
    expected = [(p.name, p.default) for p in list(prep.values()) + plot]
    assert [(p.name, p.default) for p in method.values()] == expected


def test_one_step_umap_with_several_features_returns_the_composition(adata):
    fig = sctidy_object(adata).plot_umap(features=['A', 'B'], source='layer:lognorm', plot_n_columns=1)
    expected = plot_umap(prepare_umap(adata, features=['A', 'B'], source='layer:lognorm'), plot_n_columns=1)
    assert type(fig) is type(expected) and len(fig) == len(expected)


def test_one_step_dotplot_passes_font_sizes(adata):
    kw = dict(source='layer:lognorm', cell_type_column='cl', features=['A'])
    sizes = dict(x_axis_text_size=7, y_axis_text_size=15, strip_text_size=9)
    fig = sctidy_object(adata).plot_dotplot(**kw, **sizes)
    expected = plot_dotplot(prepare_dotplot(adata, **kw), **sizes)
    for name in ('axis_text_x', 'axis_text_y', 'strip_text'):
        assert fig.theme.themeables[name].properties['size'] == \
            expected.theme.themeables[name].properties['size']
    assert fig.theme.themeables['axis_text_x'].properties['size'] == 7


def test_one_step_cell_type_percentage_passes_sizes(adata):
    sizes = dict(y_axis_title_size=20, y_axis_text_size=6, x_axis_text_size=16, x_axis_text_angle=90)
    fig = sctidy_object(adata).plot_cell_type_percentage('cl', 'cl', value_size=5, **sizes)
    themed = fig.theme.themeables
    assert [themed[k].properties['size'] for k in ('axis_title_y', 'axis_text_y', 'axis_text_x')] == [20, 6, 16]
    assert themed['axis_text_x'].properties['rotation'] == 90
    default = sctidy_object(adata).plot_cell_type_percentage('cl', 'cl')
    assert fig.layers[-1].geom.aes_params['size'] == pytest.approx(5 / 3 * default.layers[-1].geom.aes_params['size'])


def test_one_step_umap_passes_count_size(adata):
    fig = sctidy_object(adata).plot_umap(cell_type_column='cl', label_repel=False, count_size=5)
    expected = plot_umap(prepare_umap(adata, cell_type_column='cl'), label_repel=False, count_size=5)
    assert fig.layers[1].geom.aes_params['size'] == expected.layers[1].geom.aes_params['size']
    assert fig.layers[1].geom.aes_params['size'] != plot_umap(prepare_umap(adata, cell_type_column='cl'),
                                                         label_repel=False).layers[1].geom.aes_params['size']


@pytest.mark.parametrize('name, kwargs', [
    ('umap', dict(features=['A', 'B'], source='layer:lognorm', plot_n_columns=1)),   # Compose
    ('sc_violin', dict(source='layer:lognorm', features=['A', 'B'], groupby='cl')),   # FacetStack
    ('dotplot', dict(source='layer:lognorm', cell_type_column='cl', features=['A'])),  # ggplot
])
def test_one_step_plot_keeps_prepared_through_add_and_draws(adata, name, kwargs):
    from plotnine import theme_bw
    import matplotlib.pyplot as plt
    fig = getattr(sctidy_object(adata), f'plot_{name}')(**kwargs)
    assert fig.prepared.prepared_by == f'prepare_{name}'
    themed = fig + theme_bw()
    assert themed is not fig and themed.prepared.prepared_by == f'prepare_{name}'
    assert type(themed.prepared) is type(fig.prepared)
    plt.close(themed.draw())
    plt.close(fig.draw())


def test_plot_table_deepcopy_keeps_plot_data_but_copy_gives_a_dataframe():
    import copy
    table = sctidy_plot_table(pd.DataFrame({'x': [1.0, 2.0]}), copy=False)
    table.attrs = {'k': [1]}
    table.prepared_by = 'prepare_dotplot'
    deep = copy.deepcopy(table)
    assert type(deep) is sctidy_plot_table and deep.prepared_by == 'prepare_dotplot'
    assert deep.attrs == {'k': [1]} and deep.attrs['k'] is not table.attrs['k']
    deep.loc[0, 'x'] = 9.0
    assert table.loc[0, 'x'] == 1.0
    assert type(table.copy()) is pd.DataFrame


def test_per_sample_expression_summary_is_a_plain_table(adata):
    from sctidy.plotting.visualization import summarize_expression
    obj = sctidy_object(adata)
    grouped = summarize_expression(obj, source='layer:lognorm', features=['A'], groupby='cl')
    per_sample = summarize_expression(obj, source='layer:lognorm', features=['A'], groupby='cl',
                                      sample_column='sample_id')
    assert type(grouped) is sctidy_plot_table and type(per_sample) is pd.DataFrame


def test_annotated_heatmap_accepts_sctidy_object(adata):
    from plotnine import ggplot
    from sctidy.annotation.annotated_heatmap import plot_annotated_heatmap
    plot = plot_annotated_heatmap(sctidy_object(adata), features=['A', 'B'], sort_by='cl',
                                  source='layer:lognorm')
    assert isinstance(plot, ggplot)
