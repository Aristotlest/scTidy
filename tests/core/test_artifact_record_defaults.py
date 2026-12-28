"""Artifact parameters left None read an object record (2026-12-18).

Synthetic data only. ``reduction`` of ``build_neighbors`` reads
``uns['sctidy']['defaults']['reduction']`` (written by ``run_pca`` and the integration
functions); ``neighbors_key`` of ``run_scanpy_umap``/``run_paga``/``run_dpt``/
``build_milo_nhoods`` takes the one ``build_neighbors(route='scanpy')`` graph; ``pseudotime_column``
of the pseudotime-composition trio and ``trajectory_sample_statistics`` (object input) reads
``uns['sctidy']['defaults']['pseudotime']`` (written by ``run_dpt``, ``run_slingshot``,
``order_monocle3_cells`` and ``add_monocle2_trajectory_to_anndata``). ``plot_embedding``/
``plot_feature`` default to ``reduction='umap'``.
"""
import copy
import importlib
import inspect
import re
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.core._artifacts import (prune_artifact_records, record_pseudotime,
                                    resolve_default_reduction, resolve_neighbors_key,
                                    resolve_pseudotime_column)
from sctidy.core.tidy_object import sctidy_object

#: (module, function, parameter, new default)
CHANGED = [
    ('pp.dimensionality', 'build_neighbors', 'reduction', None),
    ('pp.dimensionality', 'run_scanpy_umap', 'neighbors_key', None),
    ('trajectory.paga', 'run_paga', 'neighbors_key', None),
    ('trajectory.paga', 'run_dpt', 'neighbors_key', None),
    ('stats.milo', 'build_milo_nhoods', 'neighbors_key', None),
    ('trajectory.pseudotime_composition', 'select_pseudotime_composition_bins', 'pseudotime_column', None),
    ('trajectory.pseudotime_composition', 'compare_pseudotime_composition_bin_sensitivity',
     'pseudotime_column', None),
    ('trajectory.pseudotime_composition', 'apply_pseudotime_composition_bins', 'pseudotime_column', None),
    ('trajectory.sample_statistics', 'trajectory_sample_statistics', 'pseudotime_column', None),
    ('plotting.visualization', 'plot_embedding', 'reduction', 'umap'),
    ('plotting.visualization', 'plot_feature', 'reduction', 'umap'),
]
#: Kept explicit (see docs/API_PARAMETER_DECISIONS.md).
KEPT_REQUIRED = [('trajectory.slingshot', 'run_slingshot', 'reduction'),
                 ('stats.sample_density', 'find_sm_nn', 'reduction')]
PT = 'trajectory_dpt_pseudotime'


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return function(*args, **kwargs)


def _data():
    rng = np.random.default_rng(3)
    n, g = 90, 30
    cluster = np.repeat(['a', 'b', 'c'], n // 3)
    t = np.linspace(0, 1, n)
    mu = 1 + 8 * np.outer(t, rng.uniform(0, 1, g)) + 8 * np.outer(1 - t, rng.uniform(0, 1, g))
    counts = rng.poisson(mu).astype(float)
    obs = pd.DataFrame({'cluster': pd.Categorical(cluster),
                        'sample': [f's{i % 6}' for i in range(n)],
                        'donor': [f'd{i % 6}' for i in range(n)]},
                       index=[f'c{i}' for i in range(n)])
    a = ad.AnnData(sparse.csr_matrix(np.log1p(counts)), obs=obs,
                   var=pd.DataFrame(index=[f'g{i}' for i in range(g)]))
    a.layers['counts'] = sparse.csr_matrix(counts)
    a.obsm['X_umap'] = np.column_stack([t * 10, rng.normal(scale=0.3, size=n)])
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'log1p_normalized'},
                                   'layer:counts': {'kind': 'counts'}},
                       'species': 'human', 'defaults': {}}
    return a


def _defaults(a):
    return getattr(a, 'adata', a).uns['sctidy'].get('defaults', {})


def _pca():
    from sctidy.pp.dimensionality import run_pca
    return _quiet(run_pca, _data(), source='X', n_comps=5, route='scanpy')


def _graph(a, key='neighbors'):
    from sctidy.pp.dimensionality import build_neighbors
    return _quiet(build_neighbors, a, route='scanpy', reduction='pca', n_neighbors=10,
                  key_added=key)


def _dpt(a):
    from sctidy.trajectory.paga import run_dpt
    return _quiet(run_dpt, a, root_cell='c0', neighbors_key='neighbors', n_components=5, n_dcs=5)


# ---------------------------------------------------------------- signatures

@pytest.mark.parametrize('module,name,param,default', CHANGED)
def test_parameter_default(module, name, param, default):
    function = getattr(importlib.import_module(f'sctidy.{module}'), name)
    assert inspect.signature(function).parameters[param].default == default
    if hasattr(sctidy_object, name):
        method = inspect.signature(getattr(sctidy_object, name)).parameters
        assert method[param].default == default


@pytest.mark.parametrize('module,name,param', KEPT_REQUIRED)
def test_kept_explicit(module, name, param):
    function = getattr(importlib.import_module(f'sctidy.{module}'), name)
    assert inspect.signature(function).parameters[param].default is inspect.Parameter.empty


# ------------------------------------------------------------------ reduction

def test_run_pca_records_and_copy_leaves_input():
    from sctidy.pp.dimensionality import run_pca
    a = _data()
    before = copy.deepcopy(a.uns['sctidy'])
    out = _quiet(run_pca, a, source='X', n_comps=5, route='scanpy')
    assert _defaults(out)['reduction'] == 'pca'
    assert a.uns['sctidy'] == before and 'X_pca' not in a.obsm


def test_run_pca_keeps_an_integrated_default():
    from sctidy.pp.dimensionality import run_pca
    a = _pca()
    a.obsm['X_pca_harmony'] = a.obsm['X_pca'].copy()
    a.uns['sctidy']['defaults']['reduction'] = 'pca_harmony'
    out = _quiet(run_pca, a, source='X', n_comps=4, route='scanpy', overwrite=True)
    assert _defaults(out)['reduction'] == 'pca_harmony'


def test_build_neighbors_default_equals_explicit():
    from sctidy.pp.dimensionality import build_neighbors
    a = _pca()
    implicit = _quiet(build_neighbors, a, route='scanpy', n_neighbors=10)
    explicit = _quiet(build_neighbors, a, route='scanpy', reduction='pca', n_neighbors=10)
    assert (implicit.obsp['connectivities'] != explicit.obsp['connectivities']).nnz == 0
    assert implicit.uns['neighbors']['params'] == explicit.uns['neighbors']['params']
    obj = sctidy_object(a)
    method = _quiet(obj.build_neighbors, route='scanpy', n_neighbors=10)
    assert (method.adata.obsp['connectivities'] != explicit.obsp['connectivities']).nnz == 0


def test_missing_or_stale_reduction_record_raises():
    from sctidy.pp.dimensionality import build_neighbors
    a = _data()
    a.obsm['X_pca'] = np.ones((a.n_obs, 3))
    with pytest.raises(ValueError, match=re.escape(
            "build_neighbors: reduction=None uses the default reduction "
            "(uns['sctidy']['defaults']['reduction']), but no default reduction is recorded")):
        build_neighbors(a, route='scanpy')
    a.uns['sctidy']['defaults']['reduction'] = 'gone'
    with pytest.raises(ValueError, match="the recorded reduction 'gone' is not a unique obsm"):
        resolve_default_reduction(a, None, caller='f')
    assert resolve_default_reduction(a, 'umap', caller='f') == 'umap'     # explicit wins


def test_harmony_records_integrated_embedding():
    pytest.importorskip('harmonypy')
    from sctidy.integration.harmony import run_harmony
    a = _pca()
    out = _quiet(run_harmony, a, batch_column='sample', reduction='pca', max_iter_harmony=2)
    assert _defaults(out)['reduction'] == 'pca_harmony'
    assert _defaults(a)['reduction'] == 'pca'                          # input untouched


def test_strict_validation_accepts_recorded_default():
    obj = sctidy_object(_pca())
    obj.adata.uns['sctidy']['schema_version'] = '1.0'
    obj.validate(strict=True)
    pd.testing.assert_frame_equal(obj.get_embedding(), obj.get_embedding('pca'))


# ------------------------------------------------------------- neighbor graph

def test_neighbors_key_default_equals_explicit():
    from sctidy.pp.dimensionality import run_scanpy_umap
    from sctidy.trajectory.paga import run_paga
    from sctidy.stats.milo import build_milo_nhoods
    a = _graph(_pca())
    assert resolve_neighbors_key(a, None, caller='f') == 'neighbors'
    u1 = _quiet(run_scanpy_umap, a, key_added='umap2')
    u2 = _quiet(run_scanpy_umap, a, neighbors_key='neighbors', key_added='umap2')
    np.testing.assert_array_equal(u1.obsm['X_umap2'], u2.obsm['X_umap2'])
    p1 = _quiet(run_paga, a, groupby='cluster')
    p2 = _quiet(run_paga, a, groupby='cluster', neighbors_key='neighbors')
    assert (p1.uns['trajectory_paga']['connectivities']
            != p2.uns['trajectory_paga']['connectivities']).nnz == 0
    m1 = _quiet(build_milo_nhoods, a, prop=0.2)
    m2 = _quiet(build_milo_nhoods, a, neighbors_key='neighbors', prop=0.2)
    assert (m1.obsm['nhoods'] != m2.obsm['nhoods']).nnz == 0
    d1 = _quiet(sctidy_object(a).run_dpt, root_cell='c0', n_components=5, n_dcs=5)
    np.testing.assert_array_equal(d1.meta[PT], _dpt(a).obs[PT])


def test_neighbors_key_none_or_several_raises():
    from sctidy.pp.dimensionality import run_scanpy_umap
    a = _pca()
    with pytest.raises(ValueError, match=re.escape(
            "run_scanpy_umap: neighbors_key=None uses the neighbors graph built by "
            "build_neighbors(route='scanpy')")) as error:
        run_scanpy_umap(a)
    assert 'holds none' in str(error.value)
    both = _graph(_graph(a), key='second')
    with pytest.raises(ValueError, match=r"holds several \(\['neighbors', 'second'\]\)"):
        resolve_neighbors_key(both, None, caller='run_paga')


# ----------------------------------------------------------------- pseudotime

def test_run_dpt_records_pseudotime_and_copy_leaves_input():
    a = _graph(_pca())
    before = copy.deepcopy(a.uns['sctidy'])
    out = _dpt(a)
    assert _defaults(out)['pseudotime'] == PT
    assert a.uns['sctidy'] == before


def test_pseudotime_consumers_default_equals_explicit():
    from sctidy.trajectory.pseudotime_composition import (
        apply_pseudotime_composition_bins, compare_pseudotime_composition_bin_sensitivity,
        select_pseudotime_composition_bins)
    from sctidy.trajectory.sample_statistics import trajectory_sample_statistics
    obj = sctidy_object(_dpt(_graph(_pca())))
    options = dict(groupby='cluster', bin_candidates=[2, 3], min_cells_candidates=[5])
    s1 = select_pseudotime_composition_bins(obj, **options)
    s2 = select_pseudotime_composition_bins(obj, pseudotime_column=PT, **options)
    pd.testing.assert_frame_equal(s1['bin_table'], s2['bin_table'])
    assert s1['configuration']['pseudotime_column'] == PT
    m1 = obj.select_pseudotime_composition_bins(**options)
    pd.testing.assert_frame_equal(m1['bin_table'], s2['bin_table'])
    c1 = compare_pseudotime_composition_bin_sensitivity(obj, groupby='cluster', bin_candidates=[2, 3],
                                                        min_cells_values=[5])
    c2 = compare_pseudotime_composition_bin_sensitivity(obj, pseudotime_column=PT, groupby='cluster',
                                                        bin_candidates=[2, 3], min_cells_values=[5])
    pd.testing.assert_frame_equal(c1['resolution_summary'], c2['resolution_summary'])
    if s2['binning'] is not None:
        r1 = apply_pseudotime_composition_bins(obj, binning=s2['binning'], groupby='cluster')
        r2 = apply_pseudotime_composition_bins(obj, binning=s2['binning'], pseudotime_column=PT,
                                               groupby='cluster')
        pd.testing.assert_frame_equal(r1['bin_table'], r2['bin_table'])
    options = dict(source='X', response_scale='continuous_expression', donor_column='donor',
                   sample_column='sample', features=['g0', 'g1'], min_donors=3, min_cells=5,
                   min_cells_per_donor=1)
    t1 = _quiet(trajectory_sample_statistics, obj, **options)
    t2 = _quiet(trajectory_sample_statistics, obj, pseudotime_column=PT, **options)
    pd.testing.assert_frame_equal(t1['statistics'], t2['statistics'])


def test_pseudotime_missing_record_and_table_input_raise():
    from sctidy.trajectory.pseudotime_composition import select_pseudotime_composition_bins
    from sctidy.trajectory.sample_statistics import trajectory_sample_statistics
    a = _data()
    a.obs['pt'] = np.linspace(0, 1, a.n_obs)
    with pytest.raises(ValueError, match=re.escape(
            "select_pseudotime_composition_bins: pseudotime_column=None uses the pseudotime column "
            "recorded on the object (uns['sctidy']['defaults']['pseudotime']), but no pseudotime "
            "column is recorded")):
        select_pseudotime_composition_bins(a, groupby='cluster')
    with pytest.raises(ValueError, match='a table needs pseudotime_column explicitly'):
        select_pseudotime_composition_bins(a.obs, groupby='cluster')
    with pytest.raises(ValueError, match='DataFrame input requires pseudotime_column'):
        trajectory_sample_statistics(pd.DataFrame(a.X.toarray(), index=a.obs_names,
                                                  columns=a.var_names), a.obs, source='table',
                                     response_scale='continuous_expression',
                                     donor_column='donor', sample_column='sample')
    record_pseudotime(a, 'gone')
    with pytest.raises(ValueError, match="the recorded column 'gone' is not an obs column"):
        resolve_pseudotime_column(a, None, caller='f')
    assert resolve_pseudotime_column(a, 'pt', caller='f') == 'pt'      # explicit wins


def test_slingshot_records_unified_pseudotime():
    from sctidy.trajectory.slingshot import run_slingshot
    a = _data()
    out = _quiet(run_slingshot, a, groupby='cluster', reduction='umap', start_cluster='a',
                 n_epochs=2)
    assert _defaults(out)['pseudotime'] == 'slingshot_unified_pseudotime'
    assert 'pseudotime' not in _defaults(a)


def test_monocle3_order_records_pseudotime(monkeypatch):
    import sctidy.trajectory.monocle3_trajectory as m3
    a = _data()
    a.uns['monocle3_graph'] = {'embedding': pd.DataFrame(index=a.obs_names)}
    monkeypatch.setattr(m3, '_order_cells', lambda graph, **kw: {
        'pseudotime': pd.DataFrame({'Pseudotime': np.linspace(0, 1, a.n_obs)}, index=a.obs_names),
        'root_pr_nodes': ['Y_1'], 'root_nearest_cells': ['c0']})
    out = m3.order_monocle3_cells(a, root_pr_nodes=['Y_1'])
    assert _defaults(out)['pseudotime'] == 'monocle3_pseudotime'
    assert 'pseudotime' not in _defaults(a)


def test_monocle2_adapter_records_pseudotime():
    from sctidy.trajectory.monocle2_ext_anndata import add_monocle2_trajectory_to_anndata
    from tests._monocle2_ext_synthetic import clean_trajectory
    counts, _, ref = clean_trajectory()
    a = ad.AnnData(X=np.zeros((counts.shape[1], 2), dtype=np.float32),
                   obs=pd.DataFrame(index=list(counts.columns)), var=pd.DataFrame(index=['v1', 'v2']))
    out = add_monocle2_trajectory_to_anndata(a, ref, key_added='m2')
    assert _defaults(out)['pseudotime'] == 'm2_pseudotime'
    assert 'sctidy' not in a.uns


# ---------------------------------------------------- records follow the data

def test_split_and_verbs_do_not_leave_stale_records():
    from sctidy.qc.sample_split import split_by_sample
    from sctidy.core import verbs
    a = _dpt(_graph(_pca()))
    parts = _quiet(split_by_sample, a, sample_column='sample',
                   keep_metadata_columns=['sample', 'cluster'])
    assert all('pseudotime' not in _defaults(p) for p in parts)
    kept = _quiet(split_by_sample, a, sample_column='sample')
    assert all(_defaults(p)['pseudotime'] == PT for p in kept)
    obj = sctidy_object(a)
    dropped = verbs.select(obj, drop=PT)
    assert 'pseudotime' not in _defaults(dropped) and _defaults(obj)['pseudotime'] == PT
    renamed = verbs.rename(obj, {PT: 'pt'})
    assert _defaults(renamed)['pseudotime'] == 'pt' and _defaults(obj)['pseudotime'] == PT


def test_prune_drops_only_stale_records():
    a = _pca()
    record_pseudotime(a, 'gone')
    prune_artifact_records(a)
    assert _defaults(a) == {'reduction': 'pca'}
    del a.obsm['X_pca']
    prune_artifact_records(a)
    assert _defaults(a) == {}


# ------------------------------------------------------------------- plotting

def test_plot_reduction_defaults_to_umap():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sctidy.plotting.visualization import plot_embedding, plot_feature
    a = _data()

    def offsets(plot):
        ax, = plot.draw(show=False).axes
        return ax.collections[0].get_offsets()

    for function, extra in ((plot_embedding, dict(color='cluster')),
                            (plot_feature, dict(source='X', feature='g0'))):
        implicit = function(a, show=False, **extra)
        explicit = function(a, reduction='umap', show=False, **extra)
        np.testing.assert_array_equal(offsets(implicit), offsets(explicit))
        plt.close('all')
