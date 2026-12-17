"""Bounded facade/source/seed contracts for ordered batch 5; synthetic only."""
import importlib
import inspect
import json
from pathlib import Path
from unittest.mock import patch

import anndata as ad
from anndata.tests.helpers import assert_equal
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.clustering import graph_clusters as gc
from sctidy.pp import dimensionality as d
from sctidy.pp import scanpy_workflow as w
from sctidy.io.object_io import create_sc_object
from sctidy.pp.features import annotate_sc_features
from sctidy.qc.metrics import calculate_qc, calculate_gene_qc, calculate_qc_metrics
from sctidy.qc.filtering import filter_qc
from sctidy.annotation.markers import find_all_markers
from sctidy.core.tidy_object import sctidy_object


def fixture():
    rng = np.random.default_rng(734)
    values = rng.poisson(1.5, (36, 16))
    values[:18, :4] += 15
    values[18:, 4:8] += 15
    obj = create_sc_object(sparse.csr_matrix(values), obs_ids=[f'c{i}' for i in range(36)],
                           feature_ids=['CD3D', 'CD3E', 'TRAC', 'IL7R', 'MS4A1', 'CD79A',
                                        'CD74', 'CD37', 'LYZ', 'FCN1', 'CTSS', 'TYROBP',
                                        'ACTB', 'GAPDH', 'MT-CO1', 'RPL13A'])
    obj.adata.obs['group'] = pd.Categorical(['A'] * 18 + ['B'] * 18)
    return obj



def without_history(adata):
    """Copy without the analysis history, which records each run's call name and time, and
    without the native-edit baseline that reading ``obj.adata`` stores (sctidy.core._native)."""
    out = adata.copy()
    out.uns.get('sctidy', {}).pop('history', None)
    out.uns.get('sctidy', {}).pop('native_baseline', None)
    return out


def last_function(adata):
    history = adata.uns['sctidy']['history']
    return history[max(history)]['function']


PAIRS = [
    (annotate_sc_features, 'annotate_sc_features', {'species': 'human', 'from_type': 'SYMBOL'}),
    (calculate_qc, 'calculate_qc', {'source': 'layer:counts'}),
    (calculate_gene_qc, 'calculate_gene_qc', {'source': 'layer:counts'}),
    (calculate_qc_metrics, 'calculate_qc_metrics', {'source': 'layer:counts'}),
    (filter_qc, 'filter_qc', {'method': 'fixed', 'thresholds': {'nCount_RNA': (1, None)}, 'batch_column': None}),
    (w.normalize_log1p, 'normalize_log1p', {'source': 'layer:counts'}),
    (w.select_highly_variable, 'select_highly_variable',
     {'source': 'layer:lognorm', 'route': 'scanpy', 'n_top_genes': 10}),
    (d.run_pca, 'run_pca', {'source': 'layer:lognorm', 'n_comps': 3, 'random_seed': 29}),
    (d.build_neighbors, 'build_neighbors', {'route': 'scanpy', 'reduction': 'pca', 'n_neighbors': 5,
                                            'random_seed': 29}),
    (d.run_scanpy_umap, 'run_scanpy_umap', {'neighbors_key': 'neighbors', 'random_seed': 29}),
]


@pytest.fixture(scope='module')
def stages():
    a = fixture()
    annotated = a.annotate_sc_features(species='human', from_type='SYMBOL')
    qc = annotated.calculate_qc(source='layer:counts')
    normalized = qc.normalize_log1p(source='layer:counts')
    pca = normalized.run_pca(source='layer:lognorm', n_comps=3, random_seed=29)
    graph = pca.build_neighbors(route='scanpy', reduction='pca', n_neighbors=5, random_seed=29)
    return [a, annotated, annotated, annotated, qc, qc, normalized, normalized, pca, graph]


@pytest.mark.parametrize('index', range(len(PAIRS)))
def test_facade_real_copy_inplace_and_default_signature(index, stages):
    func, method, options = PAIRS[index]
    fparams = dict(list(inspect.signature(func).parameters.items())[1:])
    mparams = dict(list(inspect.signature(getattr(sctidy_object, method)).parameters.items())[1:])
    assert fparams == mparams
    base = stages[index].adata.copy()
    old = base.copy()
    # Newer annotation/QC APIs accept the wrapper directly; others are native-only.
    direct = func(base, **options)
    direct = direct.adata if isinstance(direct, sctidy_object) else direct   # boundary-wrapped APIs
    wrapped = getattr(sctidy_object(base), method)(**options)
    assert isinstance(wrapped, sctidy_object)
    assert wrapped.adata is not base
    assert_equal(without_history(direct), without_history(wrapped.adata))
    assert last_function(direct) == func.__name__
    assert last_function(wrapped.adata) == f'sctidy_object.{method}'
    assert_equal(base, old)
    target = sctidy_object(base.copy())
    old_native = target.adata
    returned = getattr(target, method)(**options, inplace=True)
    assert returned is target
    if method != 'filter_qc':
        assert target.adata is old_native
    else:
        assert target.adata is not old_native  # documented wrapper replacement
    assert_equal(without_history(direct), without_history(target.adata))
    assert last_function(target.adata) == f'sctidy_object.{method}'


@pytest.mark.parametrize('func,method,options', PAIRS)
def test_facade_forwards_explicit_options_without_reinterpretation(func, method, options):
    target = fixture()
    fake_result = target if func in (annotate_sc_features, calculate_qc, calculate_gene_qc,
                                     calculate_qc_metrics, filter_qc) else target.adata
    module = importlib.import_module(func.__module__)
    with patch.object(module, func.__name__, return_value=fake_result) as backend:
        result = getattr(target, method)(**options, inplace=True, overwrite=True)
    assert result is target
    assert backend.call_args.kwargs == {**{p: v.default for p, v in
        inspect.signature(func).parameters.items() if p != next(iter(inspect.signature(func).parameters))
        and v.default is not inspect.Parameter.empty}, **options, 'inplace': True, 'overwrite': True}


def test_changed_seed_reaches_real_dimensionality_backends(stages):
    import scanpy as sc
    for seed in (7, 31):
        for func, native, base, options in (
            (d.run_pca, 'pp.pca', stages[7].adata, {'source': 'layer:lognorm', 'n_comps': 3}),
            (d.build_neighbors, 'pp.neighbors', stages[8].adata,
             {'route': 'scanpy', 'reduction': 'pca', 'n_neighbors': 5}),
            (d.run_scanpy_umap, 'tl.umap', stages[9].adata, {'neighbors_key': 'neighbors'}),
            (gc._cluster_leiden, 'tl.leiden', stages[9].adata, {'neighbors_key': 'neighbors'}),
        ):
            namespace, name = native.split('.')
            owner = getattr(sc, namespace)
            with patch.object(owner, name, wraps=getattr(owner, name)) as real:
                func(base, random_seed=seed, **options)
            assert real.call_args.kwargs['random_state'] == seed


def test_marker_facade_seed_subsampling_and_readonly(stages):
    import scanpy as sc
    obj = stages[7]
    before = obj.adata.copy()
    for seed in (7, 31):
        with patch.object(sc.tl, 'rank_genes_groups', wraps=sc.tl.rank_genes_groups) as real:
            first = obj.find_all_markers(source='layer:lognorm', groupby='group', route='scanpy',
                                       max_cells_per_ident=10, random_seed=seed)
        assert real.call_args.kwargs['random_state'] == seed
        second = find_all_markers(obj, source='layer:lognorm', groupby='group', route='scanpy',
                                  max_cells_per_ident=10, random_seed=seed)
        pd.testing.assert_frame_equal(first, second)
        assert (first.n_cells_group == 10).all()
    assert_equal(obj.adata, before)


def test_raw_axis_exception_and_error_nonmutation(stages):
    obj = stages[7]
    a = obj.adata.copy()
    # raw has an independent extra feature; QC may use it, matrix transforms may not.
    raw = ad.AnnData(sparse.hstack([a.layers['counts'], sparse.csr_matrix(np.ones((a.n_obs, 1)))],
                                 format='csr'), obs=a.obs.copy(),
                     var=pd.DataFrame(index=list(a.var_names) + ['raw_only']))
    for flag in ('qc_mt', 'qc_ribo', 'qc_hb'):
        raw.var[flag] = 0.0
    a.raw = raw
    before = a.copy()
    got = calculate_qc(a, source='raw', overwrite=True)
    np.testing.assert_array_equal(got.obs.nCount_RNA, np.asarray(raw.X.sum(axis=1)).ravel())
    for func, options in ((w.normalize_log1p, {}),
                           (w.select_highly_variable, {'route': 'scanpy', 'n_top_genes': 5}),
                           (d.run_pca, {'n_comps': 2}),
                           (find_all_markers, {'groupby': 'group', 'route': 'scanpy'}),
                           (find_all_markers, {'groupby': 'group'})):
        with pytest.raises(ValueError, match='exactly match main var'):
            func(a, source='raw', **options)
        assert_equal(a, before)
    with pytest.raises(ValueError):
        sctidy_object(a).normalize_log1p(source='layer:counts', layer='counts', overwrite=True, inplace=True)
    assert_equal(a, before)


def test_selected_manifest_matches_current_ast():
    from scripts.source_inventory import inventory
    current = inventory()
    manifest = json.loads((Path(__file__).resolve().parents[1] / 'docs/api_manifest.json').read_text())
    for module in ('io.object_io', 'pp.features', 'qc.metrics', 'qc.filtering', 'pp.scanpy_workflow',
                   'pp.dimensionality', 'annotation.markers', 'core.tidy_object'):
        assert current[module]['public'] == manifest[module]['public']
