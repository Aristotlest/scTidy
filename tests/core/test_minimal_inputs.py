"""Minimal external inputs: source/sample_column/groupby/cell_type_column default to None.

Synthetic data only. Covers the source registry resolution (counts and scaled), the h5ad
``layer:counts`` registration and sample default recorded by ``read_sc_object``,
``set_default_sample``, the state-expression sample diagnostics, the pseudobulk ``group``
fallback, the spliced/unspliced requirement of ``prepare_velocity_input`` and the
active-identity default of ``prepare_pyscenic_auc_by_group``.
"""
import inspect
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.annotation.annotated_heatmap import plot_annotated_heatmap
from sctidy.core import _sources as S
from sctidy.core._idents import (record_default_sample, resolve_pseudobulk_groupby,
                                 resolve_sample_column)
from sctidy.core.single_cell import get_expression
from sctidy.core.tidy_object import sctidy_object
from sctidy.io.object_io import read_sc_object
from sctidy.pp.dimensionality import run_diffusion_map, run_pca
from sctidy.pp.scanpy_workflow import normalize_log1p, scale_data
from sctidy.qc.sample_split import split_by_sample
from sctidy.regulon.group_plotting import prepare_pyscenic_auc_by_group
from sctidy.stats.differential_expression import run_pseudobulk_de
from sctidy.stats.expression_comparison import (summarize_celltype_state_expression,
                                                summarize_state_expression)
from sctidy.stats.pseudobulk_design import run_pseudobulk_design_de
from sctidy.stats.sample_density import run_pls
from sctidy.trajectory.velocity_analysis import prepare_velocity_input


def _adata(n=24, p=5, *, obs=None, register=('X', 'layer:counts'), counts=True, seed=0):
    rng = np.random.default_rng(seed)
    x = sparse.csr_matrix(rng.poisson(2.0, (n, p)).astype(np.int64))
    if obs is None:
        obs = pd.DataFrame({'state': ['a', 'b'] * (n // 2)}, index=[f'c{i}' for i in range(n)])
    a = ad.AnnData(x.astype(float), obs=obs, var=pd.DataFrame(index=[f'g{i}' for i in range(p)]))
    if counts:
        a.layers['counts'] = x.copy()
    if register is not None:
        a.uns['sctidy'] = {'sources': {k: {'kind': 'counts'} for k in register}, 'defaults': {}}
    return a


def _scaled():
    a = _adata()
    n = normalize_log1p(a, source='layer:counts')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return scale_data(n, source='layer:lognorm', allow_dense=True)


# ---- source=None --------------------------------------------------------------------------

def test_resolve_source_counts_prefers_layer_counts_then_x_and_uses_default():
    a = _adata()
    assert S.resolve_source(a, None, S.COUNTS) == 'layer:counts'
    del a.layers['counts']
    assert S.resolve_source(a, None, S.COUNTS) == 'X'
    b = _adata(register=('layer:a', 'layer:b'))
    b.layers['a'] = b.layers['counts'].copy()
    b.layers['b'] = b.layers['counts'].copy()
    with pytest.raises(ValueError, match=r"several sources are registered as kind='counts' "
                                         r"\(layer:a, layer:b\)"):
        S.resolve_source(b, None, S.COUNTS)
    chosen = sctidy_object(b).set_default_source('layer:b')
    assert S.resolve_source(chosen, None, S.COUNTS) == 'layer:b'
    assert S.resolve_source(b, 'layer:any', S.COUNTS) == 'layer:any'   # explicit unchanged


def test_resolve_scaled_source_uses_only_layer_scaled():
    a = _adata()
    with pytest.raises(ValueError, match=r"caller: source=None uses layers\['scaled'\]"):
        S.resolve_scaled_source(a, None, caller='caller')
    a.layers['scaled'] = a.X.toarray()
    assert S.resolve_scaled_source(a, None, caller='caller') == 'layer:scaled'
    assert S.resolve_scaled_source(sctidy_object(a), None, caller='caller') == 'layer:scaled'
    assert S.resolve_scaled_source(_adata(), 'layer:any', caller='caller') == 'layer:any'


def test_run_pca_none_uses_log1p_source_and_errors_without_one():
    a = _adata()
    n = normalize_log1p(a, source='layer:counts')
    auto = run_pca(n, n_comps=3)
    explicit = run_pca(n, source='layer:lognorm', n_comps=3)
    np.testing.assert_allclose(auto.obsm['X_pca'], explicit.obsm['X_pca'])
    with pytest.raises(ValueError, match="kind='log1p_normalized'.*there is none"):
        run_pca(a, n_comps=3)


def test_scaled_functions_need_layer_scaled_and_accept_it():
    a = _adata()
    with pytest.raises(ValueError, match=r"run_diffusion_map: source=None uses layers\['scaled'\]"):
        run_diffusion_map(a, n_comps=2)
    with pytest.raises(ValueError, match=r"run_pls: source=None uses layers\['scaled'\]"):
        run_pls(a, response='state')
    with pytest.raises(ValueError, match=r"plot_annotated_heatmap: source=None uses layers\['scaled'\]"):
        plot_annotated_heatmap(a, features=['g0'], sort_by='state')
    s = _scaled()
    auto = run_diffusion_map(s, n_comps=2)
    explicit = run_diffusion_map(s, source='layer:scaled', n_comps=2)
    np.testing.assert_allclose(auto.obsm['X_diffmap'], explicit.obsm['X_diffmap'])
    s.obs['resp'] = np.linspace(0.0, 1.0, s.n_obs)
    features = ['g0', 'g1', 'g2']
    auto = run_pls(s, response='resp', features=features, n_comps=2)
    explicit = run_pls(s, source='layer:scaled', response='resp', features=features, n_comps=2)
    pd.testing.assert_frame_equal(auto['scores'], explicit['scores'])


# ---- read_sc_object: layer:counts and sample defaults --------------------------------------

def test_h5ad_registers_counts_layer_without_overwriting(tmp_path):
    _adata(register=None).write_h5ad(tmp_path / 'plain.h5ad')
    rec = read_sc_object(tmp_path / 'plain.h5ad').adata.uns['sctidy']
    assert rec['sources'] == {'layer:counts': {'kind': 'counts'}}
    assert rec['defaults']['source'] == 'layer:counts'

    existing = _adata(register=None)
    existing.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}}, 'defaults': {'source': 'X'}}
    existing.write_h5ad(tmp_path / 'existing.h5ad')
    rec = read_sc_object(tmp_path / 'existing.h5ad').adata.uns['sctidy']
    assert rec['sources'] == {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'}}
    assert rec['defaults']['source'] == 'X'

    already = _adata(register=None)
    already.uns['sctidy'] = {'sources': {'layer:counts': {'kind': 'counts'}},
                             'defaults': {'source': 'layer:counts'}}
    already.write_h5ad(tmp_path / 'already.h5ad')
    rec = read_sc_object(tmp_path / 'already.h5ad').adata.uns['sctidy']
    assert rec['sources'] == {'layer:counts': {'kind': 'counts'}}

    floats = _adata(register=None, counts=False)
    floats.layers['counts'] = floats.X.astype(float) * 0.5
    floats.write_h5ad(tmp_path / 'floats.h5ad')
    with pytest.warns(UserWarning, match="not registered as counts"):
        rec = read_sc_object(tmp_path / 'floats.h5ad').adata.uns.get('sctidy', {})
    assert 'layer:counts' not in rec.get('sources', {})

    _adata(register=None).write_h5ad(tmp_path / 'kind.h5ad')
    rec = read_sc_object(tmp_path / 'kind.h5ad', source_kind='counts').adata.uns['sctidy']
    assert rec['sources'] == {'X': {'kind': 'counts'}}
    assert rec['defaults']['source'] == 'X'


def test_read_sc_object_records_unique_sample_column(tmp_path):
    obs = pd.DataFrame({'sample': ['s1', 's2'] * 12}, index=[f'c{i}' for i in range(24)])
    _adata(obs=obs, register=None).write_h5ad(tmp_path / 'one.h5ad')
    rec = read_sc_object(tmp_path / 'one.h5ad').adata.uns['sctidy']
    assert rec['defaults']['sample'] == 'sample'

    two = pd.DataFrame({'sample_id': ['s1'] * 24, 'sample': ['s1', 's2'] * 12}, index=obs.index)
    _adata(obs=two, register=None).write_h5ad(tmp_path / 'two.h5ad')
    rec = read_sc_object(tmp_path / 'two.h5ad').adata.uns['sctidy']
    assert 'sample' not in rec['defaults']

    recorded = _adata(obs=two, register=None)
    recorded.uns['sctidy'] = {'sources': {}, 'defaults': {'sample': 'sample_id'}}
    recorded.write_h5ad(tmp_path / 'recorded.h5ad')
    rec = read_sc_object(tmp_path / 'recorded.h5ad').adata.uns['sctidy']
    assert rec['defaults']['sample'] == 'sample_id'


def test_resolve_sample_column_candidates_defaults_and_errors():
    obs = pd.DataFrame({'orig.ident': ['s1'] * 6}, index=[f'c{i}' for i in range(6)])
    a = ad.AnnData(np.ones((6, 2)), obs=obs)
    assert resolve_sample_column(a, None, caller='t') == 'orig.ident'
    assert resolve_sample_column(a, 'other', caller='t') == 'other'     # explicit unchanged
    assert resolve_sample_column(pd.DataFrame(columns=['orig_ident']), None, caller='t') == 'orig_ident'

    both = ad.AnnData(np.ones((4, 2)), obs=pd.DataFrame({'donor': ['d1', 'd2'] * 2,
                                                         'sample': ['s1', 's2'] * 2,
                                                         'sample_id': ['x1', 'x2'] * 2}))
    with pytest.raises(ValueError, match=r"t: sample_column=None .*obs has several sample columns "
                                         r"\(sample_id, sample\)"):
        resolve_sample_column(both, None, caller='t')
    both.uns['sctidy'] = {'defaults': {'sample': 'donor'}}
    assert resolve_sample_column(both, None, caller='t') == 'donor'
    record_default_sample(both)                   # keeps the recorded default
    assert both.uns['sctidy']['defaults']['sample'] == 'donor'

    none = ad.AnnData(np.ones((4, 2)), obs=pd.DataFrame({'donor': ['d1', 'd2'] * 2}))
    with pytest.raises(ValueError, match=r"t: sample_column=None .*obs has none of sample_id, sample, "
                                         r"orig\.ident, orig_ident"):
        resolve_sample_column(none, None, caller='t')
    with pytest.raises(ValueError, match=r"the metadata table has none of"):
        resolve_sample_column(pd.DataFrame(columns=['donor']), None, caller='t')
    record_default_sample(none)
    assert 'sctidy' not in none.uns or 'sample' not in none.uns['sctidy'].get('defaults', {})


def test_set_default_sample_copy_inplace_and_validation():
    obs = pd.DataFrame({'sample': ['s1', 's2'] * 12, 'donor': ['d1'] * 24},
                       index=[f'c{i}' for i in range(24)])
    obj = sctidy_object(_adata(obs=obs))
    chosen = obj.set_default_sample('sample')
    assert chosen is not obj
    assert obj.adata.uns['sctidy']['defaults'].get('sample') is None
    assert chosen.adata.uns['sctidy']['defaults']['sample'] == 'sample'
    assert resolve_sample_column(chosen, None, caller='t') == 'sample'
    assert chosen.set_default_sample('donor').adata.uns['sctidy']['defaults']['sample'] == 'donor'
    assert obj.set_default_sample('sample', inplace=True) is obj
    assert obj.adata.uns['sctidy']['defaults']['sample'] == 'sample'
    with pytest.raises(ValueError, match="column 'absent' must name an existing obs column"):
        obj.set_default_sample('absent')
    with pytest.raises(TypeError, match='inplace must be bool'):
        obj.set_default_sample('sample', inplace='yes')


# ---- sample_column=None in state expression -----------------------------------------------

_STATE_KW = dict(state_values=['a', 'b'], state_column='state', expression_scale='linear_nonnegative',
                 normalization_method='none', size_factor_column=None, pseudocount=1.0)


def test_state_expression_sample_default_and_unknown_diagnostic():
    a = _adata()
    unknown = summarize_state_expression(a, **_STATE_KW)
    assert 'sample_labels_unknown' in unknown['diagnostics']['code'].tolist()
    params = unknown['parameters'].set_index('parameter')['value']
    assert params['sample_column'] is None

    obs = pd.DataFrame({'state': ['a', 'b'] * 12, 'sample': [f's{i % 3}' for i in range(24)]},
                       index=a.obs_names)
    b = _adata(obs=obs)
    auto = summarize_state_expression(b, **_STATE_KW)
    explicit = summarize_state_expression(b, sample_column='sample', **_STATE_KW)
    for key in ('statistics', 'sample_statistics', 'diagnostics', 'parameters'):
        pd.testing.assert_frame_equal(auto[key], explicit[key])
    assert 'sample_labels_unknown' not in auto['diagnostics']['code'].tolist()
    assert auto['parameters'].set_index('parameter')['value']['sample_column'] == 'sample'

    # A sample column already used by another role falls back to "samples unknown".
    clash = _adata(obs=pd.DataFrame({'sample': ['a', 'b'] * 12}, index=a.obs_names))
    res = summarize_state_expression(clash, state_values=['a', 'b'], state_column='sample',
                                     expression_scale='linear_nonnegative',
                                     normalization_method='none', size_factor_column=None,
                                     pseudocount=1.0)
    assert 'sample_labels_unknown' in res['diagnostics']['code'].tolist()


def test_celltype_state_expression_resolves_identity_and_sample():
    obs = pd.DataFrame({'ct': ['T', 'T', 'B', 'B'] * 6, 'state': ['a', 'b'] * 12,
                        'sample': [f's{i % 3}' for i in range(24)]},
                       index=[f'c{i}' for i in range(24)])
    a = _adata(obs=obs)
    a.uns['sctidy']['defaults']['idents'] = 'ct'
    kw = dict(group_1=('T', 'a'), group_2=('T', 'b'), state_column='state',
              expression_scale='linear_nonnegative', normalization_method='none',
              size_factor_column=None, pseudocount=1.0)
    auto = summarize_celltype_state_expression(a, **kw)
    explicit = summarize_celltype_state_expression(a, cell_type_column='ct', sample_column='sample',
                                                   **kw)
    pd.testing.assert_frame_equal(auto['statistics'], explicit['statistics'])
    assert 'sample_labels_unknown' not in auto['diagnostics']['code'].tolist()


# ---- groupby=None fallback and cell_type_column=None ---------------------------------------

def test_pseudobulk_groupby_falls_back_to_group_column():
    obs = pd.DataFrame({'group': ['g1', 'g2'] * 12, 'cluster': ['a', 'b'] * 12},
                       index=[f'c{i}' for i in range(24)])
    a = _adata(obs=obs)
    assert resolve_pseudobulk_groupby(a, 'cluster', caller='t') == 'cluster'
    assert resolve_pseudobulk_groupby(a, None, caller='t') == 'group'
    a.uns['sctidy']['defaults']['idents'] = 'cluster'
    assert resolve_pseudobulk_groupby(a, None, caller='t') == 'cluster'
    with pytest.raises(ValueError, match="t: groupby=None uses the active identity"):
        resolve_pseudobulk_groupby(_adata(), None, caller='t')
    for fn in (run_pseudobulk_de, run_pseudobulk_design_de):
        assert inspect.signature(fn).parameters['groupby'].default is None


def test_prepare_pyscenic_auc_by_group_resolves_identity_and_requires_regulons():
    obs = pd.DataFrame({'ct': ['T', 'B'] * 12}, index=[f'c{i}' for i in range(24)])
    a = _adata(obs=obs)
    a.uns['sctidy']['defaults']['idents'] = 'ct'
    auc = pd.DataFrame({'R1': np.arange(a.n_obs, dtype=float)}, index=a.obs_names)
    with pytest.raises(TypeError, match='regulon_names is required'):
        prepare_pyscenic_auc_by_group(auc, a.obs, cell_type_column='ct')
    with pytest.raises(ValueError, match='cell_type_column=None reads the active identity'):
        prepare_pyscenic_auc_by_group(auc, a.obs, regulon_names=['R1'])
    auto = prepare_pyscenic_auc_by_group(auc, a, regulon_names=['R1'])
    explicit = prepare_pyscenic_auc_by_group(auc, a, cell_type_column='ct', regulon_names=['R1'])
    pd.testing.assert_frame_equal(auto['df'], explicit['df'])
    wrapped = prepare_pyscenic_auc_by_group(auc, sctidy_object(a), regulon_names=['R1'])
    pd.testing.assert_frame_equal(auto['df'], wrapped['df'])


# ---- velocity and explicit parameters ------------------------------------------------------

def test_prepare_velocity_input_resolves_counts_and_requires_splice_sources():
    a = _adata()
    with pytest.raises(ValueError, match="source=None needs a source registered as kind='counts'"):
        prepare_velocity_input(_adata(register=None), a, spliced_source='layer:counts',
                               unspliced_source='layer:counts')
    with pytest.raises(ValueError, match='spliced_source=None cannot be resolved'):
        prepare_velocity_input(a, a, unspliced_source='layer:counts')
    with pytest.raises(ValueError, match='unspliced_source=None cannot be resolved'):
        prepare_velocity_input(a, a, spliced_source='layer:counts')
    a.layers['spliced'] = a.layers['counts'].copy()
    a.layers['unspliced'] = a.layers['counts'].copy()
    explicit = prepare_velocity_input(_adata(), a, source='layer:counts', spliced_source='layer:spliced',
                                      unspliced_source='layer:unspliced')
    auto = prepare_velocity_input(_adata(), a, spliced_source='layer:spliced',
                                  unspliced_source='layer:unspliced')
    np.testing.assert_array_equal(auto.X.toarray(), explicit.X.toarray())


def test_explicit_parameters_unchanged_without_registry():
    plain = ad.AnnData(np.arange(8, dtype=float).reshape(4, 2),
                       obs=pd.DataFrame({'donor': ['d1', 'd2', 'd1', 'd2']},
                                        index=[f'c{i}' for i in range(4)]),
                       var=pd.DataFrame(index=['g1', 'g2']))
    assert get_expression(plain, source='X').matrix.shape == plain.shape
    children = split_by_sample(plain, sample_column='donor')
    assert [c.n_obs for c in children] == [2, 2]
    with pytest.raises(ValueError, match='sample_column=None'):
        split_by_sample(plain)
