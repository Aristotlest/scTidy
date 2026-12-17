"""Grouping parameters left None read the active identity (2026-12-17).

Synthetic data only. ``groupby``/``cell_type_column`` of functions that group the cells of one
object by identity default to None and take ``uns['sctidy']['defaults']['idents']``
(``resolve_groupby``); ``infer_cellchat_native`` takes the selection's groupby. ``set_idents``/
``get_idents`` are free functions, and the free ``find_clusters`` sets the active identity.
"""
import importlib
import inspect
import pickle
import re
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.core._idents import resolve_groupby
from sctidy.core.tidy_object import sctidy_object
from sctidy.workflows.samples_workflow import get_idents, set_idents

#: (module, function, parameter) changed to default None.
CHANGED = [
    ('annotation.markers', 'find_all_markers', 'groupby'),
    ('annotation.markers', 'find_conserved_markers', 'groupby'),
    ('annotation.markers', 'score_markers', 'groupby'),
    ('annotation.markers', 'summarize_marker_consistency', 'groupby'),
    ('annotation.markers', 'find_all_cluster_markers', 'groupby'),
    ('annotation.manual_labels', 'annotate_cells_manual', 'groupby'),
    ('annotation.manual_labels', 'summarize_celltype_qc', 'cell_type_column'),
    ('clustering.subcluster', 'find_subclusters', 'groupby'),
    ('communication._cellchat_native', 'select_cellchat_resource', 'groupby'),
    ('communication.cellchat', 'infer_cellchat_communication', 'groupby'),
    ('communication.cellchat', 'infer_cellchat_native', 'groupby'),
    ('communication.cellphonedb', 'run_cellphonedb_statistical', 'groupby'),
    ('communication.nichenet', 'get_expressed_genes', 'groupby'),
    ('communication.nichenet', 'run_nichenet', 'groupby'),
    ('communication.nichenet', 'generate_info_tables', 'groupby'),
    ('core.single_cell', 'map_annotations', 'groupby'),
    ('plotting.dotplot', 'prepare_dotplot', 'cell_type_column'),
    ('plotting.expression_violin', 'prepare_sc_violin', 'groupby'),
    ('plotting.visualization', 'summarize_expression', 'groupby'),
    ('regulon.auc_plotting', 'prepare_pyscenic_auc', 'cell_type_column'),
    ('spatial.niche', 'build_niche_assay', 'groupby'),
    ('stats.milo', 'annotate_milo_nhoods', 'groupby'),
    ('stats.sample_analysis', 'summarize_composition', 'groupby'),
    ('stats.sample_analysis', 'aggregate_pseudobulk', 'groupby'),
    ('stats.sample_differential_abundance', 'run_sample_differential_abundance', 'groupby'),
    ('stats.expression_comparison', 'summarize_celltype_state_expression', 'cell_type_column'),
    ('trajectory.inputs', 'downsample_cells', 'groupby'),
    ('trajectory.inputs', 'build_trajectory_input', 'groupby'),
    ('trajectory.inputs', 'prepare_trajectory_input', 'groupby'),
    ('trajectory.paga', 'run_paga', 'groupby'),
    ('trajectory.slingshot', 'run_slingshot', 'groupby'),
    ('trajectory.monocle2_trajectory', 'run_monocle2_trajectory', 'cell_type_column'),
    ('trajectory.monocle3_trajectory', 'run_monocle3_trajectory', 'cell_type_column'),
    ('workflows.samples_workflow', 'rerun_subclustering', 'groupby'),
]
METHODS = ['find_all_markers', 'find_all_cluster_markers', 'find_subclusters', 'run_nichenet',
           'map_annotations', 'prepare_dotplot', 'plot_dotplot', 'prepare_sc_violin',
           'plot_sc_violin', 'summarize_expression', 'summarize_celltype_qc',
           'annotate_cells_manual', 'build_niche_assay', 'summarize_composition',
           'downsample_cells', 'build_trajectory_input', 'prepare_trajectory_input', 'run_paga',
           'run_slingshot', 'rerun_subclustering', 'summarize_celltype_state_expression',
           'run_monocle3_trajectory']
NO_IDENTS = "groupby=None uses the active identity (uns['sctidy']['defaults']['idents']), but no active identity is recorded"


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return function(*args, **kwargs)


def _data(idents='cluster'):
    rng = np.random.default_rng(7)
    counts = rng.poisson(rng.uniform(0.5, 6, 30), (60, 30)).astype(float)
    a = ad.AnnData(sparse.csr_matrix(np.log1p(counts)),
                   obs=pd.DataFrame({'cluster': pd.Categorical(['a', 'b', 'c'] * 20),
                                     'other': pd.Categorical(rng.permutation(['a', 'b', 'c'] * 20)),
                                     'sample': [f's{i % 4}' for i in range(60)]},
                                    index=[f'c{i}' for i in range(60)]),
                   var=pd.DataFrame(index=[f'g{i}' for i in range(30)]))
    a.layers['counts'] = sparse.csr_matrix(counts)
    a.obsm['spatial'] = rng.uniform(0, 100, (60, 2))
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'log1p_normalized'},
                                   'layer:counts': {'kind': 'counts'}},
                       'species': 'human', 'defaults': {}}
    if idents is not None:
        a.uns['sctidy']['defaults']['idents'] = idents
    return a


def _equal(x, y):
    x, y = getattr(x, 'adata', x), getattr(y, 'adata', y)
    if isinstance(x, ad.AnnData):
        pd.testing.assert_frame_equal(x.obs, y.obs)
        assert x.obs_names.tolist() == y.obs_names.tolist()
    elif isinstance(x, pd.DataFrame):
        pd.testing.assert_frame_equal(pd.DataFrame(x), pd.DataFrame(y))
    elif isinstance(x, dict):
        assert x.keys() == y.keys()
        for key in x:
            _equal(x[key], y[key])
    elif isinstance(x, (list, tuple, np.ndarray, pd.Index)):
        assert list(x) == list(y)
    else:
        assert x == y


@pytest.mark.parametrize('module,name,param', CHANGED)
def test_grouping_parameter_defaults_to_none(module, name, param):
    function = getattr(importlib.import_module(f'sctidy.{module}'), name)
    assert inspect.signature(function).parameters[param].default is None


@pytest.mark.parametrize('name', METHODS)
def test_method_grouping_parameter_defaults_to_none(name):
    parameters = inspect.signature(getattr(sctidy_object, name)).parameters
    param = 'cell_type_column' if 'cell_type_column' in parameters else 'groupby'
    assert parameters[param].default is None


def test_resolve_groupby_explicit_record_and_errors():
    a = _data()
    assert resolve_groupby(a, 'other', caller='f') == 'other'          # explicit wins
    assert resolve_groupby(a, None, caller='f') == 'cluster'
    assert resolve_groupby(sctidy_object(a), None, caller='f') == 'cluster'
    with pytest.raises(ValueError, match=re.escape('f: ' + NO_IDENTS)):
        resolve_groupby(_data(None), None, caller='f')
    with pytest.raises(ValueError, match=r"f: cell_type_column=None .*pass cell_type_column "
                                         r"explicitly or set the active identity with set_idents"):
        resolve_groupby(_data(None), None, name='cell_type_column', caller='f')
    with pytest.raises(ValueError, match="the active identity 'gone' is not an obs column"):
        resolve_groupby(_data('gone'), None, caller='f')


def _cases():
    from sctidy.annotation.markers import score_markers
    from sctidy.communication.nichenet import get_expressed_genes
    from sctidy.core.single_cell import map_annotations
    from sctidy.plotting.dotplot import prepare_dotplot
    from sctidy.plotting.visualization import summarize_expression
    from sctidy.spatial.niche import build_niche_assay
    from sctidy.stats.sample_analysis import aggregate_pseudobulk, summarize_composition
    from sctidy.trajectory.inputs import downsample_cells
    return [
        ('annotation', score_markers, 'groupby', dict(source='X')),
        ('communication', get_expressed_genes, 'groupby', dict(source='X', cell_type='a', pct=0.75)),
        ('core', map_annotations, 'groupby',
         dict(mapping={'a': 'T', 'b': 'B', 'c': 'M'}, column='label')),
        ('plotting', prepare_dotplot, 'cell_type_column', dict(source='X', features=['g0', 'g1'])),
        ('plotting', summarize_expression, 'groupby', dict(source='X', features=['g0', 'g1'])),
        ('spatial', build_niche_assay, 'groupby', dict(n_neighbors=5, n_niches=2, n_start=2)),
        ('stats', summarize_composition, 'groupby', dict(sample_column='sample')),
        ('stats', aggregate_pseudobulk, 'groupby', dict(sample_column='sample')),
        ('trajectory', downsample_cells, 'groupby', dict(target_cells=6)),
    ]


@pytest.mark.parametrize('case', range(9))
def test_default_equals_explicit_active_identity(case):
    _, function, param, kwargs = _cases()[case]
    a = _data()
    before = pickle.dumps(a)
    got = _quiet(function, a, **kwargs)
    want = _quiet(function, a, **{param: 'cluster'}, **kwargs)
    _equal(got, want)
    other = _quiet(function, a, **{param: 'other'}, **kwargs)     # explicit column is not overridden
    with pytest.raises(AssertionError):
        _equal(got, other)
    assert pickle.dumps(a) == before
    with pytest.raises(ValueError, match=re.escape(f'{function.__name__}: {param}=None uses the active identity')):
        _quiet(function, _data(None), **kwargs)


def test_method_default_equals_explicit_active_identity():
    obj = sctidy_object(_data())
    got = obj.summarize_composition(sample_column='sample')
    want = obj.summarize_composition(sample_column='sample', groupby='cluster')
    pd.testing.assert_frame_equal(pd.DataFrame(got), pd.DataFrame(want))
    assert obj.set_idents('other').summarize_composition(sample_column='sample').equals(
        obj.summarize_composition(sample_column='sample', groupby='other'))


def test_find_subclusters_default_uses_active_identity():
    from tests.clustering.test_task7_subcluster import fixture
    from sctidy.clustering.subcluster import find_subclusters
    a = fixture()                                   # active identity 'main'
    got = _quiet(find_subclusters, a, groups=['A'], resolutions=[0.3], route='scanpy', graph_key='given')
    want = _quiet(find_subclusters, a, groupby='main', groups=['A'], resolutions=[0.3], route='scanpy',
                  graph_key='given')
    pd.testing.assert_frame_equal(got.obs.drop(columns='nested'), want.obs.drop(columns='nested'))
    assert got.uns['sctidy']['subcluster']['groupby'] == 'main'


def test_free_set_idents_and_get_idents():
    a = _data(None)
    a.obs['label'] = ['t', 'b', 'm'] * 20
    before = pickle.dumps(a)
    assert get_idents(a) is None
    b = set_idents(a, 'label', levels=['m', 't', 'b'], ordered=True)
    assert pickle.dumps(a) == before                     # copy by default
    assert get_idents(b) == 'label'
    assert b.obs['label'].cat.categories.tolist() == ['m', 't', 'b'] and b.obs['label'].cat.ordered
    assert set_idents(a, 'label', inplace=True) is a and get_idents(a) == 'label'
    obj = sctidy_object(_data())
    moved = set_idents(obj, 'other')
    assert isinstance(moved, sctidy_object) and get_idents(moved) == 'other'
    assert get_idents(obj) == obj.get_idents() == 'cluster'
    _equal(obj.set_idents('other', levels=['c', 'b', 'a']).adata.obs,
           set_idents(obj, 'other', levels=['c', 'b', 'a']).adata.obs)
    with pytest.raises(ValueError, match="unknown metadata column 'absent'"):
        set_idents(a, 'absent')
    with pytest.raises(ValueError, match='levels omit observed labels'):
        set_idents(a, 'label', levels=['t'])
    with pytest.raises(TypeError, match='identity labels must be strings'):
        set_idents(ad.AnnData(obs=pd.DataFrame({'n': [1, 2]}, index=['x', 'y'])), 'n')
    with pytest.raises(TypeError, match='inplace must be Python bool'):
        set_idents(a, 'label', inplace=1)
    a.uns['sctidy']['defaults']['idents'] = 'dropped'
    assert get_idents(a) is None                          # recorded column no longer in obs


@pytest.mark.parametrize('route,graph_key,prefix', [('scanpy', 'given', 'scanpy_leiden_res_'),
                                                    ('seurat', 'given_c', 'seurat_leiden_igraph_res_')])
def test_free_find_clusters_sets_the_last_column_as_active_identity(route, graph_key, prefix):
    from tests.clustering.test_task7_subcluster import fixture
    from sctidy.clustering.graph_clusters import find_clusters
    a = fixture()
    before = pickle.dumps(a)
    b = _quiet(find_clusters, a, route=route, graph_key=graph_key, resolutions=[0.3, 0.5])
    assert pickle.dumps(a) == before and get_idents(a) == 'main'
    assert get_idents(b) == prefix + '0_5'
    assert isinstance(b.obs[prefix + '0_5'].dtype, pd.CategoricalDtype)
    obj = sctidy_object(fixture())
    c = _quiet(obj.find_clusters, route=route, graph_key=graph_key, resolutions=[0.3])
    assert c.get_idents() == prefix + '0_3' and obj.get_idents() == 'main'
    assert _quiet(obj.find_clusters, route=route, graph_key=graph_key, resolutions=[0.3],
                  inplace=True) is obj
    assert obj.get_idents() == prefix + '0_3'


def test_infer_cellchat_native_groupby_defaults_to_the_selection():
    from tests import _paths
    from pathlib import Path
    if not (Path(_paths.setting('SCTIDY_CELLCHAT_DB_ARTIFACTS') or _paths.MISSING_DIR)
            / 'oracle-expression.tsv').is_file():
        pytest.skip('external CellChat DB-selection R artefacts not available')
    from sctidy.communication import cellchat as cc
    from tests.communication.test_sc_cellchat_db_selection import expression, select
    a = expression()
    s = select(a)                       # built with groupby='group'; the object has no active identity
    got = cc.infer_cellchat_native(a, selection=s, species='human', n_boot=1)
    want = cc.infer_cellchat_native(a, selection=s, groupby='group', species='human', n_boot=1)
    pd.testing.assert_frame_equal(got['interactions'], want['interactions'])
    a.obs['other'] = a.obs['group']
    with pytest.raises(ValueError, match='selection source/groupby mismatch'):
        cc.infer_cellchat_native(a, selection=s, groupby='other', species='human', n_boot=1)
