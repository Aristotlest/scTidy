"""Workflow profiles (set_workflow): route arguments left None follow the object's workflow."""
import json

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from sctidy.pp.dimensionality import build_neighbors, run_pca
from sctidy.clustering.graph_clusters import find_clusters
from sctidy.core.history import get_history, methods_text
from sctidy.annotation.markers import find_all_markers
from sctidy.core.tidy_dict import sctidy_dict
from sctidy.core.tidy_object import sctidy_object
from sctidy.workflows.samples_workflow import get_workflow, run_samples_integration, set_workflow
from sctidy.pp.scanpy_workflow import normalize_log1p, scale_data, select_highly_variable


def _counts(n_obs=90, n_vars=40, seed=0):
    rng = np.random.default_rng(seed)
    a = ad.AnnData(sp.csr_matrix(rng.poisson(1.0, (n_obs, n_vars)).astype(np.float32)))
    a.obs_names = [f'c{i}' for i in range(n_obs)]
    a.var_names = [f'g{i}' for i in range(n_vars)]
    a.layers['counts'] = a.X.copy()
    return a


@pytest.fixture(scope='module')
def embedded():
    a = normalize_log1p(_counts(), source='layer:counts', route='seurat')
    a = scale_data(a, source='layer:lognorm', allow_dense=True, route='seurat')
    return run_pca(a, source='layer:scaled', route='seurat', n_comps=8)


def _defaults(adata, function):
    history = get_history(adata)
    row = history[history['function'] == function].iloc[-1]
    value = row['defaults']
    return json.loads(value) if isinstance(value, str) else dict(value)


def _label_columns(adata):
    return [c for c in adata.obs.columns if '_res_' in c]


def test_without_a_workflow_the_sctidy_profile_applies(embedded):
    assert get_workflow(embedded) == 'sctidy'
    a = build_neighbors(embedded, reduction='pca', dims=8)
    a = find_clusters(a, resolutions=[0.5])
    assert _label_columns(a) == ['seurat_leiden_igraph_res_0_5']
    recorded = _defaults(a, 'find_clusters')
    assert recorded['workflow'] == 'sctidy'
    assert (recorded['route'], recorded['cluster_method'], recorded['leiden_method']) == \
        ('seurat', 'leiden', 'igraph')


def test_seurat_default_profile_uses_seurat_findclusters_defaults(embedded):
    a = set_workflow(embedded, 'seurat_default')
    a = find_clusters(build_neighbors(a, reduction='pca', dims=8), resolutions=[0.5])
    assert _label_columns(a) == ['seurat_louvain_res_0_5']
    recorded = _defaults(a, 'find_clusters')
    assert (recorded['workflow'], recorded['cluster_method']) == ('seurat_default', 'louvain')
    assert recorded.get('leiden_method') is None


def test_seurat_default_profile_runs_leiden_with_leidenbase(embedded):
    pytest.importorskip('leidenalg')
    a = set_workflow(embedded, 'seurat_default')
    a = find_clusters(build_neighbors(a, reduction='pca', dims=8), cluster_method='leiden',
                      resolutions=[0.5])
    assert _label_columns(a) == ['seurat_leiden_res_0_5']
    assert _defaults(a, 'find_clusters')['leiden_method'] == 'leidenbase'


def test_scanpy_default_profile_routes_every_step_to_scanpy():
    a = set_workflow(_counts(), 'scanpy_default')
    a = normalize_log1p(a, source='layer:counts')
    a = select_highly_variable(a, source='layer:lognorm', n_top_genes=20)
    a = scale_data(a, source='layer:lognorm', allow_dense=True)
    a = run_pca(a, source='layer:scaled', n_comps=8)
    a = find_clusters(build_neighbors(a, reduction='pca', dims=8), resolutions=[0.5])
    assert _label_columns(a) == ['scanpy_leiden_res_0_5']
    for function in ('normalize_log1p', 'select_highly_variable', 'scale_data', 'build_neighbors',
                     'find_clusters'):
        recorded = _defaults(a, function)
        assert (recorded['route'], recorded['workflow']) == ('scanpy', 'scanpy_default'), function
    markers = find_all_markers(a, source='layer:lognorm', groupby='scanpy_leiden_res_0_5')
    assert markers.attrs['route'] == 'scanpy'


def test_explicit_arguments_win_over_the_profile(embedded):
    a = set_workflow(embedded, 'scanpy_default')
    a = build_neighbors(a, route='seurat', reduction='pca', dims=8)
    # A Seurat route under a Scanpy profile takes the 'sctidy' clustering choice.
    b = find_clusters(a, route='seurat', resolutions=[0.5])
    assert _label_columns(b) == ['seurat_leiden_igraph_res_0_5']
    c = find_clusters(a, route='seurat', cluster_method='louvain', resolutions=[0.5])
    assert _label_columns(c) == ['seurat_louvain_res_0_5']
    assert 'workflow' not in _defaults(
        find_clusters(a, route='seurat', cluster_method='louvain', resolutions=[0.6]), 'find_clusters')


def test_hvg_batch_combine_follows_flavor():
    a = set_workflow(_counts(), 'scanpy_default')
    a.obs['batch'] = np.where(np.arange(a.n_obs) % 2, 'b1', 'b2')
    a = normalize_log1p(a, source='layer:counts')
    a = select_highly_variable(a, source='layer:lognorm', n_top_genes=20, batch_column='batch')
    assert _defaults(a, 'select_highly_variable')['batch_combine'] == 'scanpy'


def test_set_workflow_copies_unless_inplace_and_validates():
    a = _counts()
    b = set_workflow(a, 'seurat_default')
    assert get_workflow(a) == 'sctidy' and get_workflow(b) == 'seurat_default'
    assert b.uns['sctidy']['defaults']['workflow'] == 'seurat_default'
    assert set_workflow(a, 'scanpy_default', inplace=True) is a
    assert get_workflow(a) == 'scanpy_default'
    obj = sctidy_object(_counts())
    out = obj.set_workflow('seurat_default')
    assert isinstance(out, sctidy_object) and out.get_workflow() == 'seurat_default'
    assert obj.get_workflow() == 'sctidy'
    with pytest.raises(ValueError, match='workflow must be one of'):
        set_workflow(a, 'seurat')
    a.uns['sctidy']['defaults']['workflow'] = 'unknown'
    with pytest.raises(ValueError, match='workflow must be one of'):
        normalize_log1p(a, source='layer:counts')


def test_sample_mapping_workflow_reaches_the_merged_object():
    samples = sctidy_dict(s1=_counts(seed=1), s2=_counts(seed=2))
    chosen = samples.set_workflow('seurat_default')
    assert isinstance(chosen, sctidy_dict)
    assert chosen.get_workflow() == 'seurat_default' and samples.get_workflow() == 'sctidy'
    assert all(isinstance(v, sctidy_object) for v in chosen.values())
    from sctidy.workflows.samples_workflow import _merge_samples
    merged = _merge_samples(chosen, 'sample_id')
    assert get_workflow(merged) == 'seurat_default'
    mixed = {'s1': set_workflow(_counts(seed=1), 'scanpy_default'), 's2': _counts(seed=2)}
    with pytest.raises(ValueError, match='different workflows'):
        get_workflow(mixed)
    with pytest.raises(ValueError, match='different workflows'):
        run_samples_integration(mixed, source='layer:counts')


def test_methods_text_names_the_workflow(embedded):
    a = set_workflow(embedded, 'seurat_default')
    a = find_clusters(build_neighbors(a, reduction='pca', dims=8), resolutions=[0.5])
    text = methods_text(a)
    assert "followed the scTidy workflow 'seurat_default'" in text
    assert 'set_workflow' not in text


# --- Profile chosen by the readers ------------------------------------------------------------------

def _read(tmp_path, adata, name, **options):
    import warnings
    from sctidy.io.object_io import read_sc_object
    path = tmp_path / f'{name}.h5ad'
    adata.write_h5ad(path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        obj = read_sc_object(path, **options)
    messages = [str(w.message) for w in caught if 'workflow' in str(w.message)]
    return obj, messages


def _seurat_columns(a):
    import pandas as pd
    a.obs['RNA_snn_res.0.8'] = pd.Categorical(np.where(np.arange(a.n_obs) % 2, '0', '1'))
    return a


def _findclusters_log(algorithm, leiden_method=None):
    import pandas as pd
    params = {'algorithm': [algorithm], 'resolution': [0.8]}
    if leiden_method is not None:
        params['leiden_method'] = [leiden_method]
    return pd.DataFrame({'name': ['NormalizeData.RNA', 'FindClusters'], 'time_stamp': ['t', 't'],
                         'assay_used': ['RNA', 'RNA'], 'call_string': ['', ''],
                         'params_json': ['{}', json.dumps(params)]})


def test_reader_leaves_raw_counts_without_a_profile(tmp_path):
    obj, messages = _read(tmp_path, _counts(), 'raw')
    assert messages == [] and get_workflow(obj) == 'sctidy'
    assert 'workflow' not in obj.adata.uns['sctidy'].get('defaults', {})


def test_reader_infers_seurat_default_from_seurat_clustering(tmp_path):
    obj, messages = _read(tmp_path, _seurat_columns(_counts()), 'seurat')
    assert get_workflow(obj) == 'seurat_default'
    assert len(messages) == 1 and "workflow 'seurat_default' from Seurat clustering columns" in messages[0]
    record = obj.adata.uns['sctidy']['import']['workflow']
    assert (record['workflow'], record['source']) == ('seurat_default', 'seurat')
    assert 'RNA_snn_res.0.8' in record['evidence']


@pytest.mark.parametrize('algorithm, leiden_method, expected', [
    (1, None, 'seurat_default'), (4, 'leidenbase', 'seurat_default'), (4, None, 'seurat_default'),
    (4, 'igraph', 'sctidy')])
def test_reader_reads_the_seurat_findclusters_algorithm(tmp_path, algorithm, leiden_method, expected):
    a = _seurat_columns(_counts())
    a.uns['sctidy'] = {'import': {'commands': _findclusters_log(algorithm, leiden_method)}}
    obj, messages = _read(tmp_path, a, f'alg{algorithm}{leiden_method}')
    assert get_workflow(obj) == expected
    assert f'FindClusters algorithm {algorithm}' in obj.adata.uns['sctidy']['import']['workflow']['evidence']


def test_reader_infers_scanpy_default_from_scanpy_results(tmp_path):
    import pandas as pd
    a = _counts()
    a.obs['leiden'] = pd.Categorical(np.where(np.arange(a.n_obs) % 2, '0', '1'))
    a.uns['leiden'] = {'params': {'resolution': 1.0}}
    a.uns['neighbors'] = {'params': {'n_neighbors': 15}}
    obj, messages = _read(tmp_path, a, 'scanpy')
    assert get_workflow(obj) == 'scanpy_default' and len(messages) == 1
    assert 'scanpy_leiden_res_1_0' in obj.adata.obs  # renaming still applies


def test_reader_sets_nothing_when_seurat_and_scanpy_results_conflict(tmp_path):
    a = _seurat_columns(_counts())
    a.uns['neighbors'] = {'params': {'n_neighbors': 15}}
    obj, messages = _read(tmp_path, a, 'conflict')
    assert get_workflow(obj) == 'sctidy' and 'Seurat and Scanpy results both found' in messages[0]
    assert obj.adata.uns['sctidy']['import']['workflow']['source'] == 'conflict'


def test_reader_keeps_a_saved_profile_and_explicit_workflow_wins(tmp_path):
    first, _ = _read(tmp_path, _seurat_columns(_counts()), 'first')
    saved = tmp_path / 'saved.h5ad'
    set_workflow(first.adata, 'scanpy_default', inplace=True)
    first.adata.write_h5ad(saved)
    from sctidy.io.object_io import read_sc_object
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        again = read_sc_object(saved)
    assert get_workflow(again) == 'scanpy_default'
    obj, messages = _read(tmp_path, _seurat_columns(_counts()), 'explicit', workflow='sctidy')
    assert messages == [] and get_workflow(obj) == 'sctidy'
    assert obj.adata.uns['sctidy']['import']['workflow']['source'] == 'argument'
    with pytest.raises(ValueError, match='workflow must be one of'):
        _read(tmp_path, _counts(), 'bad', workflow='seurat')


def test_reader_gives_pre_profile_sctidy_objects_a_profile_from_their_history(tmp_path, embedded):
    # Objects analysed by scTidy before profiles existed: history but no stored workflow.
    seurat = find_clusters(build_neighbors(embedded, route='seurat', reduction='pca', dims=8),
                           route='seurat', cluster_method='louvain', resolutions=[0.5])
    obj, messages = _read(tmp_path, seurat, 'old_seurat')
    assert get_workflow(obj) == 'sctidy' and 'scTidy analysis history' in messages[0]
    scanpy = find_clusters(build_neighbors(embedded, route='scanpy', reduction='pca', dims=8),
                           route='scanpy', resolutions=[0.5])
    obj, _ = _read(tmp_path, scanpy, 'old_scanpy')
    assert get_workflow(obj) == 'scanpy_default'


# --- run_samples_integration follows the profile -------------------------------------------------

def _integration_record(adata):
    return adata.uns['sctidy']['workflows']['run_samples_integration']


def test_scanpy_default_samples_integrate_on_the_scanpy_route():
    samples = sctidy_dict(s1=_counts(seed=1), s2=_counts(seed=2)).set_species('human').set_workflow('scanpy_default')
    merged = samples.run_samples_integration(source='layer:counts', variable_feature_count=20)
    a = merged.adata
    record = _integration_record(a)
    assert record['route'] == 'scanpy' and record['hvg_batch_combine'] == 'scanpy'
    assert list(record['vars_to_regress']) == []
    assert 'dispersions_norm' in a.var and 'variances_norm' not in a.var   # Scanpy dispersion rule
    from sctidy.workflows.samples_workflow import _merge_samples
    expected = normalize_log1p(_merge_samples(samples, 'sample_id'), source='layer:counts',
                               route='scanpy')
    assert np.allclose(a.layers['lognorm'].toarray(), expected.layers['lognorm'].toarray())
    defaults = _defaults(a, 'run_samples_integration')
    assert defaults['route'] == 'scanpy' and defaults['regress_variables'] == []
    assert defaults['workflow'] == 'scanpy_default'
    assert 'Scanpy defaults' in methods_text(a)


def test_integration_default_is_the_seurat_route_and_explicit_flavor_wins():
    samples = sctidy_dict(s1=_counts(seed=1), s2=_counts(seed=2)).set_species('human')
    default = samples.run_samples_integration(source='layer:counts', variable_feature_count=20).adata
    explicit = samples.run_samples_integration(source='layer:counts', variable_feature_count=20,
                                               route='seurat', regress_variables=('pct_mt',)).adata
    assert _integration_record(default)['route'] == 'seurat'
    assert list(_integration_record(default)['vars_to_regress']) == ['pct_mt']
    assert np.array_equal(default.obsm['X_pca_harmony'], explicit.obsm['X_pca_harmony'])
    defaults = _defaults(default, 'run_samples_integration')
    assert defaults['route'] == 'seurat' and defaults['regress_variables'] == ['pct_mt']
    assert 'Seurat 6.0.1 split-layer workflow' in methods_text(default)
    # route='seurat' on scanpy_default samples runs the Seurat route
    scanpy_samples = samples.set_workflow('scanpy_default')
    overridden = scanpy_samples.run_samples_integration(source='layer:counts', route='seurat',
                                                        variable_feature_count=20).adata
    assert _integration_record(overridden)['route'] == 'seurat'
    assert np.array_equal(overridden.obsm['X_pca_harmony'], default.obsm['X_pca_harmony'])


def test_scanpy_route_integration_rejects_regression_and_bad_flavor():
    samples = sctidy_dict(s1=_counts(seed=1), s2=_counts(seed=2)).set_species('human')
    with pytest.raises(ValueError, match="need route='seurat'"):
        samples.run_samples_integration(source='layer:counts', route='scanpy',
                                        regress_variables=['pct_mt'])
    with pytest.raises(ValueError, match="need route='seurat'"):
        samples.run_samples_integration(source='layer:counts', route='scanpy', run_cell_cycle=True)
    with pytest.raises(ValueError, match='route must be'):
        samples.run_samples_integration(source='layer:counts', route='seurat_v3')
    # an empty regression is allowed on the Scanpy route
    a = samples.run_samples_integration(source='layer:counts', route='scanpy', regress_variables=(),
                                        variable_feature_count=20).adata
    assert _integration_record(a)['route'] == 'scanpy'
