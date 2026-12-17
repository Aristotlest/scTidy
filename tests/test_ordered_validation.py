"""Bounded precision, dependency ordering and retained-result warning regressions."""
import importlib.util
import sys
import warnings
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.clustering import graph_clusters as gc
from sctidy.pp import dimensionality as d
from sctidy.pp import scanpy_workflow as w
from sctidy.clustering.scanpy_clustering import _run_clustering as run_clustering
from sctidy.qc.filtering import filter_qc


def fixture():
    rng = np.random.default_rng(32)
    a = ad.AnnData(sparse.csr_matrix(rng.poisson(3, (24, 12)).astype(np.float32)))
    a.layers['counts'] = a.X.copy()
    a.obs['q'] = np.arange(a.n_obs)
    a.obs['ordinary'] = pd.Categorical(['a', 'b'] * 12)
    a.uns['sctidy'] = {'reductions': {'old': {'key': 'not_present'}}}
    a.uns['ordinary'] = {'names': ['metadata']}
    a.raw = a.copy()
    return a


def stale(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = call()
    return result, [str(x.message) for x in caught if 'Existing downstream' in str(x.message)]


@pytest.mark.parametrize('inplace', [False, True])
def test_first_linear_execution_and_overwrite_have_no_stale_warning(inplace):
    a = fixture()
    a, messages = stale(lambda: w.normalize_log1p(a, source='layer:counts', set_x=True, inplace=inplace))
    assert not messages
    a, messages = stale(lambda: w.select_highly_variable(a, source='X', route='scanpy', n_top_genes=6, inplace=inplace))
    assert not messages
    a, messages = stale(lambda: d.run_pca(a, source='X', n_comps=3, inplace=inplace))
    assert not messages
    a, messages = stale(lambda: run_clustering(a, reduction='pca', resolutions=[0.3, 0.7], n_neighbors=4, inplace=inplace))
    assert not messages
    a, messages = stale(lambda: run_clustering(a, reduction='pca', resolutions=[0.3, 0.7], n_neighbors=4, overwrite=True, inplace=inplace))
    assert not messages


@pytest.mark.parametrize('inplace', [False, True])
def test_precise_old_keys_and_source_independence(inplace):
    a = d.run_pca(fixture(), source='X', n_comps=3)
    a = run_clustering(a, reduction='pca', resolutions=[0.3], n_neighbors=4)
    a.uns['markers'] = {'names': np.array(['g']), 'scores': np.array([1.]), 'params': {'groupby': 'scanpy_leiden_res_0_3'}}
    old = a.obsm['X_umap'].copy()
    b, messages = stale(lambda: d.run_pca(a, source='X', n_comps=3, overwrite=True, inplace=inplace))
    assert len(messages) == 1
    assert all(key in messages[0] for key in ('connectivities', 'X_umap', 'scanpy_leiden_res_0_3', 'markers'))
    assert "obsm['X_pca']" not in messages[0]
    np.testing.assert_array_equal(b.obsm['X_umap'], old)
    assert (a is b) == inplace
    # An independent representation/graph is unaffected by PCA recomputation.
    c = fixture()
    c.obsm['external'] = np.ones((24, 2))
    c = d.build_neighbors(c, route='scanpy', reduction='external', n_neighbors=4)
    _, messages = stale(lambda: d.run_pca(c, source='X', n_comps=3))
    assert not messages


@pytest.mark.parametrize('inplace', [False, True])
def test_filter_metadata_raw_registry_and_actual_results(inplace):
    a = fixture()
    _, messages = stale(lambda: filter_qc(a, method='fixed', thresholds={'q': (1, 20)}, batch_column=None,
                                          inplace=inplace))
    assert not messages
    a = fixture()
    a.obsm['old_embedding'] = np.ones((24, 2))
    a.obsp['old_graph'] = sparse.eye(24, format='csr')
    b, messages = stale(lambda: filter_qc(a, method='fixed', thresholds={'q': (1, 20)}, batch_column=None,
                                          inplace=inplace))
    assert len(messages) == 1 and 'old_embedding' in messages[0] and 'old_graph' in messages[0]
    assert b.raw.n_vars == 12
    a = fixture()
    a.obsm['old_embedding'] = np.ones((24, 2))
    _, messages = stale(lambda: filter_qc(a, method='fixed', thresholds={'q': (0, None)}, batch_column=None))
    assert not messages


def test_hvg_only_warns_for_hvg_dependent_pca():
    a = fixture()
    a = w.normalize_log1p(a, source='layer:counts', set_x=True)
    a = w.select_highly_variable(a, source='X', route='scanpy', n_top_genes=6)
    independent = d.run_pca(a, source='X', n_comps=3)
    _, messages = stale(lambda: w.select_highly_variable(independent, source='X', route='scanpy', n_top_genes=6, overwrite=True))
    assert not messages
    dependent = d.run_pca(a, source='X', mask_var='highly_variable', n_comps=3)
    dependent = run_clustering(dependent, reduction='pca', resolutions=[0.3], n_neighbors=4)
    _, messages = stale(lambda: w.select_highly_variable(dependent, source='X', route='scanpy', n_top_genes=6, overwrite=True))
    assert len(messages) == 1 and 'X_pca' in messages[0] and 'connectivities' in messages[0]


def test_partition_markers_and_workflow_retained_custom_results():
    a = d.run_pca(fixture(), source='X', n_comps=3)
    a = run_clustering(a, reduction='pca', resolutions=[0.3], n_neighbors=4)
    a.uns['markers'] = {'names': ['g'], 'scores': [1.], 'params': {'groupby': 'scanpy_leiden_res_0_3'}}
    _, messages = stale(lambda: gc._cluster_leiden(a, neighbors_key='neighbors', key_added='scanpy_leiden_res_0_3', overwrite=True))
    assert len(messages) == 1 and "uns['markers']" in messages[0]
    _, messages = stale(lambda: run_clustering(a, reduction='pca', resolutions=[0.3], n_neighbors=4, overwrite=True))
    assert len(messages) == 1 and "uns['markers']" in messages[0]
    assert 'X_umap' not in messages[0] and "obs['scanpy_leiden_res_0_3']" not in messages[0]


@pytest.mark.parametrize('missing', ['scanpy', 'igraph', 'umap'])
def test_clustering_missing_backend_before_copy_or_graph(missing):
    a = fixture()
    a.obsm['rep'] = np.ones((24, 3))
    with patch.dict(sys.modules, {missing: None}), patch.object(ad.AnnData, 'copy', side_effect=AssertionError('copy before preflight')), patch.object(d, '_build_scanpy_neighbors', side_effect=AssertionError('graph before preflight')):
        with pytest.raises(ImportError, match=missing):
            run_clustering(a, reduction='rep', n_neighbors=4, resolutions=[0.3], inplace=True)
    assert 'neighbors' not in a.uns


@pytest.mark.parametrize('name,kwargs,expensive', [
    ('normalize_log1p', {'source': 'layer:counts'}, '_counts'),
    ('select_highly_variable', {'source': 'X', 'route': 'scanpy', 'n_top_genes': 6}, '_log_matrix'),
    ('scale_data', {'source': 'X', 'allow_dense': True}, None),
])
def test_scanpy_missing_before_matrix_work(name, kwargs, expensive):
    a = fixture()
    with patch.dict(sys.modules, {'scanpy': None}):
        if expensive:
            with patch.object(w, expensive, side_effect=AssertionError('matrix work before preflight')):
                with pytest.raises(ImportError, match='scanpy'):
                    getattr(w, name)(a, inplace=True, **kwargs)
        else:
            with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('dense before preflight')):
                with pytest.raises(ImportError, match='scanpy'):
                    getattr(w, name)(a, inplace=True, **kwargs)
    assert not any(k in a.layers for k in ('scaled', 'lognorm'))


def test_optional_skmisc_and_igraph_fail_before_matrix_graph():
    a = fixture()
    with patch.dict(sys.modules, {'skmisc.loess': None}), patch.object(w, '_counts', side_effect=AssertionError('counts before preflight')):
        with pytest.raises(ImportError, match='skmisc'):
            w.select_highly_variable(a, source='X', route='seurat', n_top_genes=6)
    with patch.dict(sys.modules, {'igraph': None}), patch.object(d, '_graphs', side_effect=AssertionError('graphs before preflight')):
        with pytest.raises(ImportError, match='igraph'):
            gc._cluster_leiden(a, neighbors_key='neighbors')


def test_fastq_scanpy_preflight_before_vendor():
    from sctidy.fastq import omics_workflow as f
    with patch.dict(sys.modules, {'scanpy': None}), patch.object(f, 'run_cellranger_workflow', side_effect=AssertionError('vendor before preflight')):
        with pytest.raises(ImportError, match='scanpy'):
            f.run_omics_workflow(platform='10x_chromium', sample_id='synthetic', output_dir='unused', run=True)
