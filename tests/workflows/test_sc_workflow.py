"""Synthetic contracts for sc_workflow (run_samples_integration, run_samples_clustering)."""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('skmisc.loess')
pytest.importorskip('scanpy')

from sctidy.pp.cell_cycle import CC_GENES_2019
from sctidy.core.tidy_object import sctidy_object
from sctidy.workflows.samples_workflow import run_samples_integration, run_samples_clustering

FEATURES = 100


def _adata(batches=('s1', 's2', 's3'), per=80, p=300, seed=0):
    rng = np.random.default_rng(seed)
    n = per * len(batches)
    genes = [f'G{i}' for i in range(p)]
    genes[:5] = ['MT-CO1', 'MT-CO2', 'MT-ND1', 'MT-ND2', 'MT-ATP6']
    genes[5:25] = list(CC_GENES_2019['s_genes'])[:10] + list(CC_GENES_2019['g2m_genes'])[:10]
    types = rng.integers(0, 3, n)
    programs = rng.gamma(2., 1., (3, p))
    labels = np.repeat(list(batches), per)
    shift = {b: rng.gamma(5., .2, p) for b in batches}
    counts = rng.poisson(programs[types] * np.vstack([shift[b] for b in labels]) * 1.5).astype(float)
    a = ad.AnnData(counts.copy(), obs=pd.DataFrame({'sample_id': labels},
                                                   index=[f'c{i}' for i in range(n)]),
                   var=pd.DataFrame(index=genes))
    a.layers['counts'] = counts
    a.uns['sctidy'] = {'species': 'human'}      # as recorded by load_samples
    return a


def _pct_mt(a):
    counts = a.layers['counts']
    mt = a.var_names.str.match('^MT-')
    return 100. * counts[:, mt].sum(1) / counts.sum(1)


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return function(*args, **kwargs)


def _manual(a, *, multi, cell_cycle=False, regress=('pct_mt',), seed=42):
    """The documented steps called one by one with identical arguments."""
    from sctidy.pp.dimensionality import run_pca
    from sctidy.pp.cell_cycle import score_cell_cycle
    from sctidy.integration.harmony import run_harmony
    from sctidy.pp.scanpy_workflow import normalize_log1p, scale_data, select_highly_variable
    b = a.copy()
    b.obs['pct_mt'] = _pct_mt(b)
    b = normalize_log1p(b, source='layer:counts', target_sum=10000.0, layer='lognorm', route='seurat')
    b = select_highly_variable(b, source='layer:counts', route='seurat', n_top_genes=FEATURES,
                               batch_column='sample_id' if multi else None,
                               batch_combine='seurat' if multi else 'scanpy')
    regress = list(regress)
    if cell_cycle:
        s = [g for g in CC_GENES_2019['s_genes'] if g in b.var_names]
        g2m = [g for g in CC_GENES_2019['g2m_genes'] if g in b.var_names]
        b = score_cell_cycle(b, source='layer:lognorm', s_genes=s, g2m_genes=g2m,
                             split_column='sample_id' if multi else None)
        regress += ['S_Score', 'G2M_Score']
    n_comps = min(50, b.n_obs - 1, int(b.var['highly_variable'].sum()) - 1)
    b = scale_data(b, source='layer:lognorm', layer='scaled', max_value=10, mask_var='highly_variable',
                   allow_dense=True, route='seurat', vars_to_regress=regress or None)
    b = run_pca(b, source='layer:scaled', n_comps=n_comps, mask_var='highly_variable', random_seed=seed)
    if multi:
        b = run_harmony(b, batch_column='sample_id', reduction='pca', key_added='X_pca_harmony',
                        random_seed=seed, lamb=1., max_iter_kmeans=20, epsilon_cluster=1e-5,
                        epsilon_harmony=1e-2, backend='harmony_r')
    return b


def _dense(matrix):
    return matrix.toarray() if hasattr(matrix, 'toarray') else np.asarray(matrix)


def _same_outputs(got, expected, harmony=True):
    np.testing.assert_array_equal(_dense(got.layers['lognorm']), _dense(expected.layers['lognorm']))
    np.testing.assert_array_equal(_dense(got.layers['scaled']), _dense(expected.layers['scaled']))
    np.testing.assert_array_equal(got.var['highly_variable'], expected.var['highly_variable'])
    np.testing.assert_array_equal(got.obs['pct_mt'], expected.obs['pct_mt'])
    np.testing.assert_array_equal(got.obsm['X_pca'], expected.obsm['X_pca'])
    np.testing.assert_array_equal(got.varm['PCs'], expected.varm['PCs'])
    if harmony:
        np.testing.assert_array_equal(got.obsm['X_pca_harmony'], expected.obsm['X_pca_harmony'])


@pytest.mark.parametrize('batches', [('s1', 's2'), ('s1', 's2', 's3')])
def test_multi_batch_equals_step_by_step_and_input_untouched(batches):
    a = _adata(batches)
    before = a.copy()
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        warnings.filterwarnings('ignore', message='.*(Tensorflow|deprecated).*')
        out = run_samples_integration(a, source='layer:counts', variable_feature_count=FEATURES)
    assert out is not a and isinstance(out, ad.AnnData)
    _same_outputs(out, _quiet(_manual, a, multi=True))
    assert not np.array_equal(out.obsm['X_pca_harmony'], out.obsm['X_pca'])
    record = out.uns['sctidy']['workflows']['run_samples_integration']
    assert record['harmony'] == 'harmony_r' and record['batches'] == list(batches)
    assert record['hvg_batch_combine'] == 'seurat' and record['vars_to_regress'] == ['pct_mt']
    assert record['n_comps'] == 50 and record['pct_mt'] == 'computed'
    # Non-mutation: the input keeps its fields and gains nothing.
    assert list(a.layers) == ['counts'] and not a.obsm and a.uns['sctidy'] == {'species': 'human'}
    assert list(a.obs.columns) == ['sample_id'] and list(a.var.columns) == []
    np.testing.assert_array_equal(a.X, before.X)


def test_single_sample_copies_pca_with_warning_and_clusters_end_to_end():
    a = _adata(('only',), per=120)
    with pytest.warns(UserWarning, match='Only one group'):
        out = _quiet_except_one_group(a)
    _same_outputs(out, _quiet(_manual, a, multi=False), harmony=False)
    np.testing.assert_array_equal(out.obsm['X_pca_harmony'], out.obsm['X_pca'])
    assert out.obsm['X_pca_harmony'] is not out.obsm['X_pca']
    record = out.uns['sctidy']['workflows']['run_samples_integration']
    assert record['harmony'] == 'copy_of_pca' and record['hvg_batch_combine'] == 'none'
    clustered = _quiet(run_samples_clustering, out, dims=20, resolutions=[0.3, 0.8],
                       default_resolution=0.3)
    for column in ('seurat_leiden_igraph_res_0_3', 'seurat_leiden_igraph_res_0_8'):
        assert isinstance(clustered.obs[column].dtype, pd.CategoricalDtype)
    assert clustered.obsm['X_umap'].shape == (a.n_obs, 2)
    assert {'snn', 'snn_nn'} <= set(clustered.obsp)
    assert clustered.uns['sctidy']['defaults']['idents'] == 'seurat_leiden_igraph_res_0_3'
    assert 'X_umap' not in out.obsm and 'snn' not in out.obsp


def _quiet_except_one_group(a, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*(Tensorflow|deprecated).*')
        return run_samples_integration(a, source='layer:counts', variable_feature_count=FEATURES, **kwargs)


def test_clustering_equals_building_blocks_and_records():
    from sctidy.pp.dimensionality import build_neighbors
    from sctidy.clustering.graph_clusters import find_clusters
    from sctidy.pp.snn_graph import run_seurat_umap
    integrated = _quiet(run_samples_integration, _adata(), source='layer:counts',
                        variable_feature_count=FEATURES)
    with pytest.warns(UserWarning, match='beyond the available 50'):
        got = _quiet_clustering(integrated, dims=60, resolutions=[0.4, 0.9], random_seed=7)
    n = integrated.n_obs
    b = build_neighbors(integrated, route='seurat', reduction='pca_harmony', dims=50, n_neighbors=min(20, n - 1))
    b = find_clusters(b, route='seurat', graph_key='snn', resolutions=[0.4, 0.9], random_seed=7)
    b = _quiet(run_seurat_umap, b, reduction='pca_harmony', dims=50, n_neighbors=min(30, n - 1),
               min_dist=0.3, random_seed=7)
    assert (got.obsp['snn'] != b.obsp['snn']).nnz == 0
    for column in ('seurat_leiden_igraph_res_0_4', 'seurat_leiden_igraph_res_0_9'):
        pd.testing.assert_series_equal(got.obs[column], b.obs[column])
    np.testing.assert_array_equal(got.obsm['X_umap'], b.obsm['X_umap'])
    record = got.uns['sctidy']['workflows']['run_samples_clustering']
    assert record['route'] == 'seurat' and record['n_dims'] == 50 and record['dims_requested'] == 60
    assert record['idents'] == 'seurat_leiden_igraph_res_0_9' and record['default_column'] == 'unset'


def _quiet_clustering(data, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*(Tensorflow|deprecated).*')
        return run_samples_clustering(data, **kwargs)


def test_resolution_grid_prefix_and_missing_default_resolution():
    integrated = _quiet(run_samples_integration, _adata(('s1', 's2')), source='layer:counts',
                        variable_feature_count=FEATURES)
    with pytest.warns(UserWarning, match='default_resolution not found'):
        got = _quiet_clustering(integrated, dims=10, resolution_start=0.2, resolution_end=0.6,
                                resolution_step=0.2, cluster_prefix='harmony', default_resolution=0.5)
    record = got.uns['sctidy']['workflows']['run_samples_clustering']
    assert record['resolutions'] == [0.2, 0.4, 0.6]
    assert record['cluster_columns'] == [f'harmony_seurat_leiden_igraph_res_0_{d}' for d in (2, 4, 6)]
    assert record['default_column'] == 'not_found' and record['idents'] == 'harmony_seurat_leiden_igraph_res_0_6'


def test_mapping_input_merges_like_seurat():
    a = _adata(('s1', 's2'))
    parts = {name: a[a.obs.sample_id == name].copy() for name in ('s1', 's2')}
    for part in parts.values():
        del part.obs['sample_id']
    out = _quiet(run_samples_integration, parts, source='layer:counts', variable_feature_count=FEATURES)
    assert isinstance(out, ad.AnnData) and out.uns['sctidy']['species'] == 'human'
    assert list(out.obs_names[:2]) == ['s1_c0', 's1_c1']
    assert list(out.obs['sample_id'].cat.categories) == ['s1', 's2']
    merged = a.copy()
    merged.obs_names = [f'{s}_{c}' for s, c in zip(a.obs.sample_id, a.obs_names)]
    _same_outputs(out, _quiet(_manual, merged, multi=True))
    for name, part in parts.items():
        part.uns['sctidy'] = {'species': 'human', 'ambient_rna': {'rho': 0.1 if name == 's1' else 0.2}}
    kept = _quiet(run_samples_integration, parts, source='layer:counts', variable_feature_count=FEATURES)
    assert kept.uns['sctidy']['samples']['s1']['ambient_rna']['rho'] == 0.1
    assert kept.uns['sctidy']['samples']['s2']['ambient_rna']['rho'] == 0.2
    assert 'run_samples_integration' in kept.uns['sctidy']['workflows']
    kept.uns['sctidy']['samples']['s1']['ambient_rna']['rho'] = 9.0
    assert parts['s1'].uns['sctidy']['ambient_rna']['rho'] == 0.1     # copied, not shared
    for part in parts.values():
        part.uns['sctidy'] = {'species': 'human'}
    single = _quiet(run_samples_integration, {'s1': parts['s1']}, source='layer:counts',
                    variable_feature_count=FEATURES)
    assert single.obs_names.equals(parts['s1'].obs_names)       # no prefix for one sample
    assert (single.obs['sample_id'] == 's1').all() and 'sample_id' not in parts['s1'].obs
    with pytest.raises(ValueError, match='mapping'):
        run_samples_integration(parts, source='layer:counts', inplace=True)
    # every sample must state the same species
    del parts['s2'].uns['sctidy']
    with pytest.raises(ValueError, match=r"samples \['s2'\] have no recorded species"):
        _quiet(run_samples_integration, parts, source='layer:counts', variable_feature_count=FEATURES)
    parts['s2'].uns['sctidy'] = {'species': 'mouse'}
    with pytest.raises(ValueError, match='different species'):
        _quiet(run_samples_integration, parts, source='layer:counts', variable_feature_count=FEATURES)


def test_cell_cycle_on_and_off():
    a = _adata(('s1', 's2'))
    on = _quiet(run_samples_integration, a, source='layer:counts', variable_feature_count=FEATURES,
                run_cell_cycle=True)
    _same_outputs(on, _quiet(_manual, a, multi=True, cell_cycle=True))
    record = on.uns['sctidy']['workflows']['run_samples_integration']
    assert record['cell_cycle'] == 'scored'
    assert record['vars_to_regress'] == ['pct_mt', 'S_Score', 'G2M_Score']
    off = _quiet(run_samples_integration, a, source='layer:counts', variable_feature_count=FEATURES)
    assert 'S_Score' not in off.obs
    assert off.uns['sctidy']['workflows']['run_samples_integration']['cell_cycle'] == 'off'
    assert not np.array_equal(_dense(on.layers['scaled']), _dense(off.layers['scaled']))
    few = a[:, ~a.var_names.isin(CC_GENES_2019['s_genes'])].copy()
    with pytest.warns(UserWarning, match='Too few cell-cycle genes'):
        skipped = _quiet_except(few, run_cell_cycle=True)
    assert skipped.uns['sctidy']['workflows']['run_samples_integration']['cell_cycle'] == \
        'skipped_too_few_genes'
    assert 'S_Score' not in skipped.obs


def _quiet_except(a, **kwargs):
    return _quiet_except_one_group(a, **kwargs)


def test_missing_regress_variable_warns_and_is_dropped():
    a = _adata(('s1', 's2'))
    with pytest.warns(UserWarning, match='not found in obs and ignored: absent'):
        out = _quiet_except(a, regress_variables=['pct_mt', 'absent'])
    record = out.uns['sctidy']['workflows']['run_samples_integration']
    assert record['vars_to_regress'] == ['pct_mt'] and record['missing_regress_variables'] == ['absent']
    _same_outputs(out, _quiet(_manual, a, multi=True))
    none = _quiet(run_samples_integration, a, source='layer:counts', variable_feature_count=FEATURES,
                  regress_variables=())
    _same_outputs(none, _quiet(_manual, a, multi=True, regress=()))


def test_existing_pct_mt_kept_exclude_genes_and_wrapper_inplace():
    a = _adata(('s1', 's2'))
    a.obs['pct_mt'] = 1.
    out = _quiet(run_samples_integration, a, source='layer:counts', variable_feature_count=FEATURES,
                 regress_variables=())
    assert (out.obs['pct_mt'] == 1.).all()
    assert out.uns['sctidy']['workflows']['run_samples_integration']['pct_mt'] == 'existing'
    hvg = list(out.var_names[out.var['highly_variable']][:3])
    excluded = _quiet(run_samples_integration, a, source='layer:counts', variable_feature_count=FEATURES,
                      regress_variables=(), exclude_genes=hvg + ['not_a_gene'])
    assert not excluded.var.loc[hvg, 'highly_variable'].any()
    assert int(excluded.var['highly_variable'].sum()) == FEATURES - 3
    assert excluded.uns['sctidy']['workflows']['run_samples_integration']['excluded_genes'] == hvg
    obj = sctidy_object(_adata(('s1', 's2')))
    wrapped = _quiet(run_samples_integration, obj, source='layer:counts', variable_feature_count=FEATURES)
    assert isinstance(wrapped, sctidy_object) and wrapped is not obj and 'X_pca' not in obj.adata.obsm
    target = _adata(('s1', 's2'))
    result = _quiet(run_samples_integration, target, source='layer:counts',
                    variable_feature_count=FEATURES, inplace=True)
    assert result is target and 'X_pca_harmony' in target.obsm and 'lognorm' in target.layers
    with pytest.raises(ValueError, match='overwrite'):
        _quiet(run_samples_integration, target, source='layer:counts', variable_feature_count=FEATURES)


def test_methods_text_describes_both_wrappers():
    from sctidy.core.history import get_history, methods_text
    out = _quiet(run_samples_integration, _adata(('s1', 's2')), source='layer:counts',
                 variable_feature_count=FEATURES)
    clustered = _quiet_clustering(out, dims=10, resolutions=[0.5])
    assert list(get_history(clustered)['function']) == ['run_samples_integration', 'run_samples_clustering']
    text = methods_text(clustered)
    assert 'scTidy run_samples_integration' in text and 'harmony 2.1.0' in text
    assert 'scTidy run_samples_clustering' in text and 'variable_feature_count=100' in text


@pytest.mark.parametrize('kwargs, error, match', [
    (dict(batch_column='absent'), ValueError, 'batch_column'),
    (dict(random_seed=-1), ValueError, 'random_seed'),
    (dict(variable_feature_count=1), ValueError, 'variable_feature_count'),
    (dict(harmony_lambda=0), ValueError, 'harmony_lambda'),
    (dict(mitochondrial_pattern='^mt-'), TypeError, 'mitochondrial_pattern was removed'),
    (dict(exclude_sex_genes='human'), TypeError, 'exclude_sex_genes must be True or False'),
    (dict(s_genes=['A']), ValueError, 'together'),
    (dict(run_cell_cycle=1), TypeError, 'run_cell_cycle'),
    (dict(regress_variables=[1]), ValueError, 'regress_variables'),
    (dict(exclude_genes='ALL'), ValueError, 'Fewer than two'),
])
def test_integration_validation(kwargs, error, match):
    a = _adata(('s1', 's2'), per=30)
    if kwargs.get('exclude_genes') == 'ALL':
        kwargs = dict(exclude_genes=list(a.var_names))
    with pytest.raises(error, match=match):
        _quiet(run_samples_integration, a, source='layer:counts',
               **{'variable_feature_count': 50, **kwargs})


def test_integration_rejects_missing_batches_and_bad_input():
    a = _adata(('s1', 's2'), per=30)
    a.obs.loc['c0', 'sample_id'] = None
    with pytest.raises(ValueError, match='missing'):
        run_samples_integration(a, source='layer:counts')
    with pytest.raises(TypeError, match='AnnData'):
        run_samples_integration(np.zeros((3, 3)), source='X')
    with pytest.raises(ValueError, match='at least one sample'):
        run_samples_integration({}, source='X')
    b = _adata(('s1',), per=30)
    c = b.copy()
    c.var_names = ['G0'] + list(b.var_names[1:-1]) + ['G0']
    with pytest.warns(UserWarning, match='overwriting existing obs column'), \
            pytest.raises(ValueError, match="sample 'y' has duplicated var_names"):
        run_samples_integration({'x': b, 'y': c}, source='layer:counts')


def test_integration_missing_layer_and_constant_batch_in_subprocess():
    import subprocess
    import sys
    # A regression here can crash the interpreter inside native LOESS.
    code = """
import anndata as ad
import numpy as np
import pytest
from sctidy.workflows.samples_workflow import run_samples_integration
from sctidy.pp.scanpy_workflow import select_highly_variable
rng = np.random.default_rng(45)
a = ad.AnnData(rng.poisson(rng.uniform(1, 12, 96), size=(80, 96)))
a.layers['counts'] = a.X.copy()
a.obs['pct_mt'] = rng.uniform(size=80)
b = a.copy()
del b.layers['counts']
for route in ['seurat', 'scanpy']:
    with pytest.raises(ValueError, match='B.*counts'):
        run_samples_integration({'A': a, 'B': b}, source='layer:counts', route=route, variable_feature_count=30)
b.layers['counts'] = np.ones(b.shape)
with pytest.raises(ValueError, match='variable|variance'):
    select_highly_variable(b, source='layer:counts', n_top_genes=30, route='seurat')
with pytest.raises(ValueError, match='variable|variance'):
    run_samples_integration({'A': a, 'B': b}, source='layer:counts', variable_feature_count=30)
"""
    run = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr


def test_mapping_merge_conflicting_ids_and_partial_layers():
    from sctidy.workflows.samples_workflow import _merge_samples
    a = _adata(('A',))
    b = _adata(('B',))
    del b.layers['counts']
    a.var['gene_ids'] = a.var_names
    b.var['gene_ids'] = b.var_names
    b.var.iloc[0, 0] = 'other'
    with pytest.raises(ValueError, match='gene_ids.*MT-CO1'):
        _merge_samples({'A': a, 'B': b}, 'sample_id')
    b.var.iloc[0, 0] = None
    merged = _merge_samples({'A': a, 'B': b}, 'sample_id')
    assert 'counts' not in merged.layers and 'counts' in a.layers
    assert merged.var.gene_ids.iloc[0] == 'MT-CO1'


def test_mapping_merge_takes_the_union_of_genes_like_seurat():
    from scipy import sparse
    from sctidy.workflows.samples_workflow import _merge_samples
    a = _adata(('s1', 's2'), per=40)
    a.var['gene_ids'] = [f'ID{i}' for i in range(a.n_vars)]
    parts = {name: a[a.obs.sample_id == name].copy() for name in ('s1', 's2')}
    # per-sample min_cells filtering: s1 lacks G299, s2 lacks G298 and its genes are reordered
    parts['s1'] = parts['s1'][:, parts['s1'].var_names != 'G299'].copy()
    s2 = parts['s2'][:, parts['s2'].var_names != 'G298']
    parts['s2'] = s2[:, s2.var_names[::-1]].copy()
    parts['s2'].X = sparse.csr_matrix(parts['s2'].X)
    parts['s2'].layers['counts'] = sparse.csr_matrix(parts['s2'].layers['counts'])
    merged = _merge_samples(parts, 'sample_id')
    expected = list(parts['s1'].var_names) + ['G299']          # Seurat: x's order, then y's new
    assert list(merged.var_names) == expected
    assert list(merged.var['gene_ids']) == list(a.var.loc[expected, 'gene_ids'])
    dense = lambda m: m.toarray() if sparse.issparse(m) else np.asarray(m)
    counts = dense(merged.layers['counts'])
    for name, part in parts.items():
        rows = (merged.obs['sample_id'] == name).to_numpy()
        np.testing.assert_array_equal(counts[rows][:, merged.var_names.get_indexer(part.var_names)],
                                      dense(part.layers['counts']))
        lacking = ~merged.var_names.isin(part.var_names)
        assert lacking.sum() == 1 and not counts[rows][:, lacking].any()
    np.testing.assert_array_equal(counts[:, :-1][(merged.obs['sample_id'] == 's1').to_numpy()],
                                  dense(parts['s1'].layers['counts']))
    out = _quiet(run_samples_integration, parts, source='layer:counts', variable_feature_count=FEATURES)
    assert list(out.var_names) == expected and 'X_pca_harmony' in out.obsm


@pytest.mark.parametrize('kwargs, match', [
    (dict(dims=0), 'dims'),
    (dict(resolutions=[0.5, 0.5]), 'unique'),
    (dict(resolutions=[]), 'nonempty'),
    (dict(resolution_start=0.9, resolution_end=0.1), 'resolution_end'),
    (dict(resolution_step=0), 'resolution_step'),
    (dict(umap_min_dist=0), 'umap_min_dist'),
    (dict(cluster_prefix='a b'), 'cluster_prefix'),
    (dict(reduction='X_pca'), 'reduction'),
    (dict(route='harmony'), 'route'),
    (dict(route='Seurat'), 'route'),
    (dict(n_neighbors=10), "route='scanpy' only"),
    (dict(n_neighbors=10, spread=1.0), "n_neighbors, spread apply to route='scanpy'"),
    (dict(cluster_method='leiden_leidenalg'), "route='seurat' cluster_method must be one of"),
    (dict(cluster_method=1), "route='seurat' cluster_method"),
    (dict(route='scanpy', cluster_method='slm'), "route='scanpy' cluster_method must be one of"),
    (dict(route='scanpy', n_neighbors=1), 'n_neighbors'),
    (dict(route='scanpy', umap_min_dist=2.0), 'min_dist'),
])
def test_clustering_validation(kwargs, match):
    a = _adata(('s1',), per=30)
    a.obsm['X_pca_harmony'] = np.random.default_rng(0).normal(size=(a.n_obs, 5))
    a.obsm['X_pca'] = a.obsm['X_pca_harmony'].copy()
    with pytest.raises((ValueError, KeyError), match=match):
        run_samples_clustering(a, **kwargs)


def test_clustering_needs_two_dims():
    a = _adata(('s1',), per=30)
    a.obsm['X_pca_harmony'] = np.ones((a.n_obs, 1))
    with pytest.warns(UserWarning, match='beyond'), pytest.raises(ValueError, match='Not enough dimensions'):
        run_samples_clustering(a, dims=5)


def test_cleaned_sample_dict_input_and_no_doublet_step():
    pytest.importorskip('xgboost')
    from sctidy.qc.doublets import remove_doublets_scdblfinder
    from sctidy.core.tidy_dict import sctidy_dict
    a = _adata(('s1', 's2'), per=120)
    parts = {s: a[a.obs['sample_id'] == s].copy() for s in ('s1', 's2')}
    cleaned = _quiet(remove_doublets_scdblfinder, parts, source='layer:counts', library_column='sample_id',
                     min_cells=50)
    assert type(cleaned) is sctidy_dict
    out = _quiet(run_samples_integration, cleaned, source='layer:counts',
                 variable_feature_count=FEATURES)
    kept = [f'{s}_{c}' for s, obj in cleaned.items() for c in obj.obs_names]
    assert out.obs_names.tolist() == kept
    record = out.uns['sctidy']['workflows']['run_samples_integration']
    assert 'run_doublet_detection' not in record and 'doublets_removed' not in record
    assert {'scDblFinder_score', 'scDblFinder_class'} <= set(out.obs)   # calls are carried along


@pytest.mark.parametrize('old', [dict(run_doublet_detection=True), dict(min_cells_for_doublet=50),
                                 dict(scdblfinder_arguments={})])
def test_removed_doublet_arguments_point_to_remove_doublets_scdblfinder(old):
    with pytest.raises(TypeError, match='remove_doublets_scdblfinder'):
        run_samples_integration(_adata(('s1',), per=30), source='layer:counts', **old)
    with pytest.raises(TypeError, match='unexpected keyword'):
        run_samples_integration(_adata(('s1',), per=30), source='layer:counts', bogus=1)


# --------------------------------------------------------------------------- route='scanpy'
def _scanpy_input(per=60):
    a = _adata(('s1', 's2'), per=per)
    a.obsm['X_pca_harmony'] = np.random.default_rng(3).normal(size=(a.n_obs, 12))
    return a


def test_scanpy_route_equals_run_clustering_and_records():
    from sctidy.clustering.scanpy_clustering import _run_clustering as run_clustering
    a = _scanpy_input()
    before = a.copy()
    got = _quiet_clustering(a, route='scanpy', dims=10, resolutions=[0.3, 0.8],
                            default_resolution=0.3)
    ref = _quiet(run_clustering, a, reduction='pca_harmony', resolutions=[0.3, 0.8], n_pcs=10,
                 n_neighbors=15, min_dist=0.5, spread=1.0, random_seed=42)
    for column in ('scanpy_leiden_res_0_3', 'scanpy_leiden_res_0_8'):
        pd.testing.assert_series_equal(got.obs[column], ref.obs[column])
    np.testing.assert_array_equal(got.obsm['X_umap'], ref.obsm['X_umap'])
    assert (got.obsp['connectivities'] != ref.obsp['connectivities']).nnz == 0
    assert got.uns['sctidy']['defaults']['idents'] == 'scanpy_leiden_res_0_3'
    record = got.uns['sctidy']['workflows']['run_samples_clustering']
    assert record['route'] == 'scanpy' and record['algorithm'] == 'leiden'
    assert record['random_seed'] == 42 and record['n_dims'] == 10 and record['n_neighbors'] == 15
    assert record['umap_min_dist'] == 0.5 and record['idents'] == 'scanpy_leiden_res_0_3'
    assert 'X_umap' not in a.obsm and a.uns['sctidy'] == {'species': 'human'}         # input untouched
    assert list(a.obs.columns) == list(before.obs.columns)


def test_scanpy_route_louvain_prefix_wrapper_inplace_and_rerun():
    a = _scanpy_input(per=40)
    obj = sctidy_object(a, validate=False)
    out = _quiet_clustering(obj, route='scanpy', dims=8, resolutions=[0.5], cluster_method='louvain',
                            cluster_prefix='harmony', inplace=True)
    assert out is obj and 'harmony_scanpy_louvain_res_0_5' in obj.obs
    assert obj.uns['sctidy']['defaults']['idents'] == 'harmony_scanpy_louvain_res_0_5'
    with pytest.raises(ValueError):
        _quiet_clustering(obj, route='scanpy', dims=8, resolutions=[0.5], cluster_method='louvain',
                          cluster_prefix='harmony')
    again = _quiet_clustering(obj, route='scanpy', dims=8, resolutions=[0.5], cluster_method='louvain',
                              cluster_prefix='harmony', overwrite=True)
    pd.testing.assert_series_equal(again.obs['harmony_scanpy_louvain_res_0_5'],
                                   obj.obs['harmony_scanpy_louvain_res_0_5'])
    assert again.uns['sctidy']['defaults']['idents'] == 'harmony_scanpy_louvain_res_0_5'


def test_scanpy_route_dims_warning_and_methods_text():
    from sctidy.core.history import get_history, methods_text
    a = _scanpy_input(per=40)
    with pytest.warns(UserWarning, match='beyond the available 12'):
        got = _quiet_clustering(a, route='scanpy', dims=30, resolutions=[0.5])
    assert got.uns['sctidy']['workflows']['run_samples_clustering']['n_dims'] == 12
    assert list(get_history(got)['function']) == ['run_samples_clustering']
    text = methods_text(got)
    assert 'Scanpy k-nearest-neighbour graph with the Leiden algorithm' in text
    assert "route='scanpy'" in text and 'scTidy run_samples_clustering' in text
    seurat = _quiet_clustering(a, dims=10, resolutions=[0.5])
    assert 'ports of Seurat FindNeighbors' in methods_text(seurat)


@pytest.mark.parametrize('cluster_method, algorithm, leiden_method',
                         [('louvain_mlr', 2, None), ('slm', 3, None), ('leiden', 4, None),
                          ('leiden', 4, 'leidenbase')])
def test_seurat_route_cluster_methods_equal_find_clusters(cluster_method, algorithm, leiden_method):
    if leiden_method == 'leidenbase':
        pytest.importorskip('leidenalg')
    from sctidy.core.history import methods_text
    from sctidy.pp.dimensionality import build_neighbors
    from sctidy.clustering.graph_clusters import find_clusters
    a = _scanpy_input(per=40)
    got = _quiet_clustering(a, dims=10, resolutions=[0.5, 1.0], random_seed=7,
                            cluster_method=cluster_method, leiden_method=leiden_method)
    b = build_neighbors(a, route='seurat', reduction='pca_harmony', dims=10, n_neighbors=min(20, a.n_obs - 1))
    b = find_clusters(b, route='seurat', graph_key='snn', resolutions=[0.5, 1.0],
                      cluster_method=cluster_method, leiden_method=leiden_method, random_seed=7)
    token = 'leiden_igraph' if cluster_method == 'leiden' and leiden_method is None else cluster_method
    columns = [f'seurat_{token}_res_0_5', f'seurat_{token}_res_1_0']
    for column in columns:
        pd.testing.assert_series_equal(got.obs[column], b.obs[column])
    assert 'seurat_louvain_res_0_5' not in got.obs
    record = got.uns['sctidy']['workflows']['run_samples_clustering']
    assert record['algorithm'] == cluster_method and record['cluster_columns'] == columns
    assert record['leiden_method'] == ('not_applicable' if cluster_method != 'leiden'
                                       else leiden_method or 'igraph')
    assert got.uns['sctidy']['defaults']['idents'] == columns[-1]
    assert got.uns['sctidy']['cluster_columns'][columns[0]]['algorithm'] == token
    if leiden_method == 'leidenbase':
        assert 'FindClusters (Leiden, with leidenalg on the unweighted graph' in methods_text(got)
    elif cluster_method == 'leiden':
        assert 'FindClusters (Leiden, with igraph on the weighted graph' in methods_text(got)


@pytest.mark.parametrize('cluster_method, backend', [('leiden_leidenalg', 'leidenalg'),
                                                     ('louvain_vtraag', 'louvain')])
def test_scanpy_route_scanpy_default_flavors(cluster_method, backend):
    import importlib.util
    if importlib.util.find_spec(backend) is None:   # louvain cannot be imported bare (pkg_resources)
        pytest.skip(f'{backend} not installed')
    from sctidy.core.history import methods_text
    from sctidy.clustering.scanpy_clustering import _run_clustering as run_clustering
    a = _scanpy_input(per=40)
    got = _quiet_clustering(a, route='scanpy', dims=10, resolutions=[0.5, 1.0],
                            cluster_method=cluster_method)
    ref = _quiet(run_clustering, a, reduction='pca_harmony', resolutions=[0.5, 1.0], n_pcs=10,
                 n_neighbors=15, min_dist=0.5, spread=1.0, random_seed=42,
                 cluster_method=cluster_method)
    columns = [f'scanpy_{cluster_method}_res_0_5', f'scanpy_{cluster_method}_res_1_0']
    for column in columns:
        pd.testing.assert_series_equal(got.obs[column], ref.obs[column])
    record = got.uns['sctidy']['workflows']['run_samples_clustering']
    assert record['algorithm'] == cluster_method and record['cluster_columns'] == columns
    assert backend in methods_text(got)


def test_old_name_is_gone():
    import sctidy
    import sctidy.workflows.samples_workflow as workflow
    assert not hasattr(workflow, 'run_seurat_clustering')
    with pytest.raises(AttributeError):
        sctidy.run_seurat_clustering


def test_leiden_method_argument_checks():
    a = _scanpy_input(per=10)
    with pytest.raises(ValueError, match="cluster_method='leiden' only"):
        run_samples_clustering(a, dims=10, resolutions=[0.5], cluster_method='louvain',
                               leiden_method='igraph')
    with pytest.raises(ValueError, match='leiden_method must be'):
        run_samples_clustering(a, dims=10, resolutions=[0.5], cluster_method='leiden',
                               leiden_method='walktrap')
    with pytest.raises(ValueError, match="route='seurat' only"):
        run_samples_clustering(a, route='scanpy', dims=10, resolutions=[0.5],
                               leiden_method='igraph')


def test_mapping_merge_keeps_each_slides_spatial_library():
    # concat drops uns; uns['spatial'] is keyed by library_id, as squidpy/scanpy expect.
    from sctidy.workflows.samples_workflow import _merge_samples
    a = _adata(('s1', 's2'), per=10)
    parts = {name: a[a.obs.sample_id == name].copy() for name in ('s1', 's2')}
    for name, part in parts.items():
        part.uns['spatial'] = {name: {'scalefactors': {'tissue_hires_scalef': 0.5},
                                      'images': {'hires': np.zeros((4, 4, 3))}}}
    merged = _merge_samples(parts, 'sample_id')
    assert list(merged.uns['spatial']) == ['s1', 's2']
    assert merged.uns['spatial']['s2']['scalefactors'] == {'tissue_hires_scalef': 0.5}
    # Slides read with one library ID (scanpy's 'spatial'): the later one takes its sample name.
    for name, part in parts.items():
        part.uns['spatial'] = {'spatial': {'images': {'hires': np.full((4, 4, 3), float(name[1]))}}}
        part.obs['library_id'] = pd.Categorical(['spatial'] * part.n_obs)
    with pytest.warns(UserWarning, match="library 'spatial' -> 's2' renamed"):
        merged = _merge_samples(parts, 'sample_id')
    assert list(merged.uns['spatial']) == ['spatial', 's2']
    assert merged.uns['spatial']['s2']['images']['hires'][0, 0, 0] == 2.0
    by_sample = merged.obs.groupby('sample_id', observed=True)['library_id'].unique()
    assert [list(v) for v in by_sample] == [['spatial'], ['s2']]
    assert list(parts['s2'].uns['spatial']) == ['spatial']          # the input is not renamed
