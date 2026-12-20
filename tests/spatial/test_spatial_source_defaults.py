"""Spatial defaults: source=None reads the source registry, coordinate_key defaults to 'spatial'.

Synthetic data only. Log1p functions (Moran, mark variogram, BANKSY, prepare_spatial features)
take the one registered natural-log1p source; RCTD and the SCT kernels take the registered
raw-counts source ('layer:counts' first).
"""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.spatial.analysis import build_spatial_neighbors, spatial_autocorrelation
from sctidy.spatial.banksy import build_banksy_matrix
from sctidy.spatial.deconvolution import run_rctd, run_rctd_list
from sctidy.spatial.niche import build_niche_assay
from sctidy.spatial.sct import (sctransform_glmgampoi, sctransform_glmgampoi_offset,
                                sctransform_nb, sctransform_nb_offset, sctransform_nb_theta_given,
                                sctransform_v2)
from sctidy.spatial.spatial_plots import prepare_spatial
from sctidy.spatial.variable_features import find_spatially_variable_features
from tests.spatial.test_spatial_deconvolution import fixture as rctd_fixture

LOG1P_REG = {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'},
             'layer:lognorm': {'kind': 'log1p_normalized'}}


def _tissue(n=120, g=8, seed=3, registry=True):
    """Counts in X/layers['counts'], log1p values in layers['lognorm'], coordinates in obsm['spatial']."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 30, (n, 2))
    rate = np.full((n, g), 2.0)
    rate[np.ix_(xy[:, 0] > 15, np.arange(g // 2))] *= 5
    counts = rng.poisson(rate).astype(float)
    log1p = np.log1p(counts / counts.sum(axis=1, keepdims=True).clip(1) * 1e4)
    a = ad.AnnData(sparse.csr_matrix(counts),
                   obs=pd.DataFrame({'lib': 'L', 'cl': pd.Categorical(np.where(xy[:, 1] > 15, 'u', 'd'))},
                                    index=[f'c{i}' for i in range(n)]),
                   var=pd.DataFrame(index=[f'g{j}' for j in range(g)]))
    a.layers['counts'] = a.X.copy()
    a.layers['lognorm'] = log1p
    a.obsm['spatial'] = xy
    if registry:
        a.uns['sctidy'] = {'sources': dict(LOG1P_REG), 'defaults': {'source': 'X'}}
    return a


def _equal(x, y):
    if isinstance(x, pd.DataFrame):
        pd.testing.assert_frame_equal(x, y)
    elif isinstance(x, dict):
        assert x.keys() == y.keys()
        for k in x:
            _equal(x[k], y[k])
    elif sparse.issparse(x):
        np.testing.assert_array_equal(x.toarray(), y.toarray())
    elif isinstance(x, np.ndarray):
        np.testing.assert_array_equal(x, y)
    else:
        assert x == y


def _graph(a):
    return build_spatial_neighbors(a, library_column='lib', key_added='s', units='um', k=6)


def test_neighbors_default_coordinate_key():
    a = _tissue()
    auto, explicit = _graph(a), build_spatial_neighbors(
        a, coordinate_key='spatial', library_column='lib', key_added='s', units='um', k=6)
    _equal(auto.obsp['s_connectivities'], explicit.obsp['s_connectivities'])
    _equal(auto.obsp['s_distances'], explicit.obsp['s_distances'])


def test_moran_auto_source_is_registered_log1p_and_scale_invariant():
    a = _graph(_tissue())
    kw = dict(graph_key='s_connectivities', library_column='lib', features=list(a.var_names),
              n_permutations=99, random_seed=5)
    auto = spatial_autocorrelation(a, **kw)
    pd.testing.assert_frame_equal(auto, spatial_autocorrelation(a, source='layer:lognorm', **kw))
    # Seurat's default input is scale.data (per-gene z-score); Moran's I is invariant to it.
    x = a.layers['lognorm']
    a.layers['scaled'] = (x - x.mean(0)) / x.std(0, ddof=1)
    scaled = spatial_autocorrelation(a, source='layer:scaled', **kw)
    np.testing.assert_allclose(auto.morans_I, scaled.morans_I, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(auto.p_value, scaled.p_value)


def test_svf_auto_source_and_coordinate_key():
    a = _tissue()
    a.uns['sctidy']['spatial'] = {'library_column': 'lib'}
    kw = dict(features=list(a.var_names), library_column='lib', library='L', units='um', r_metric=5)
    auto = find_spatially_variable_features(a, **{**kw, 'library_column': None})
    explicit = find_spatially_variable_features(a, source='layer:lognorm', coordinate_key='spatial', **kw)
    pd.testing.assert_frame_equal(auto, explicit)
    assert auto.attrs['source'] == 'layer:lognorm'
    x = a.layers['lognorm']
    a.layers['scaled'] = (x - x.mean(0)) / x.std(0, ddof=1)
    scaled = find_spatially_variable_features(a, source='layer:scaled', **kw)
    np.testing.assert_allclose(auto.r_metric, scaled.r_metric, rtol=0, atol=1e-12)
    assert auto['rank'].tolist() == scaled['rank'].tolist()


def test_banksy_auto_source_and_coordinate_key():
    a = _tissue()
    auto = build_banksy_matrix(a, lambda_value=0.2, n_neighbors=10)
    explicit = build_banksy_matrix(a, source='layer:lognorm', coordinate_key='spatial',
                                   lambda_value=0.2, n_neighbors=10)
    _equal(np.asarray(auto.X), np.asarray(explicit.X))
    assert list(auto.var_names) == list(explicit.var_names)


def test_niche_default_coordinate_key():
    a = _tissue()
    kw = dict(groupby='cl', n_neighbors=10, n_niches=2, random_seed=1)
    auto, explicit = build_niche_assay(a, **kw), build_niche_assay(a, coordinate_key='spatial', **kw)
    _equal(auto.obsm['niches_counts'], explicit.obsm['niches_counts'])
    pd.testing.assert_series_equal(auto.obs['niches'], explicit.obs['niches'])


def test_prepare_spatial_defaults():
    a = _tissue()
    auto = prepare_spatial(a, features=['g0', 'g5'])
    explicit = prepare_spatial(a, coordinate_key='spatial', features=['g0', 'g5'], source='layer:lognorm')
    assert auto['source'] == 'layer:lognorm' and auto['coordinate_key'] == 'spatial'
    _equal(auto['panels'], explicit['panels'])
    # Explicit obs columns still win over the default obsm key.
    a.obs['x'], a.obs['y'] = a.obsm['spatial'][:, 0], a.obsm['spatial'][:, 1]
    cols = prepare_spatial(a, coordinate_columns=['x', 'y'], features=['g0'])
    assert cols['coordinate_key'] is None


@pytest.mark.parametrize('call', ['moran', 'svf', 'banksy', 'prepare'])
def test_log1p_functions_raise_without_registered_log1p(call):
    a = _tissue(registry=False)
    with pytest.raises(ValueError, match='log1p'):
        if call == 'moran':
            spatial_autocorrelation(_graph(a), graph_key='s_connectivities', library_column='lib',
                                    features=['g0'], n_permutations=0, random_seed=1)
        elif call == 'svf':
            find_spatially_variable_features(a, features=['g0'], library_column='lib', library='L',
                                             units='um', r_metric=5)
        elif call == 'banksy':
            build_banksy_matrix(a, lambda_value=0.2, n_neighbors=10)
        else:
            prepare_spatial(a, features=['g0'])


def _counts_registered(adata, *, counts_layer=True):
    adata.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}}}
    if counts_layer:
        adata.layers['counts'] = adata.X.copy()
        adata.uns['sctidy']['sources']['layer:counts'] = {'kind': 'counts'}
    return adata


def test_rctd_auto_counts_source():
    r, a = rctd_fixture()
    _counts_registered(r); _counts_registered(a)
    a.uns['sctidy']['spatial'] = {'library_column': 'lib'}
    kw = dict(cell_type_column='type', library_column='lib', library='L', units='um')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        auto = run_rctd(r, a, **{**kw, 'library_column': None})
        explicit = run_rctd(r, a, reference_source='layer:counts', spatial_source='layer:counts',
                            coordinate_key='spatial', **kw)
    pd.testing.assert_frame_equal(auto['weights'], explicit['weights'])
    with pytest.raises(ValueError, match='counts'):
        run_rctd(rctd_fixture()[0], a, **kw)          # reference without a registry


def test_rctd_list_resolves_per_slice():
    r, a = rctd_fixture()
    b = a.copy()
    b.obs_names = [f't{i}' for i in range(b.n_obs)]
    b.obs['lib'] = 'L2'
    b.obsm['spatial'] = np.asarray(a.obsm['spatial']) + 100
    _counts_registered(r)
    _counts_registered(a)                             # resolves to layer:counts
    _counts_registered(b, counts_layer=False)         # only X is registered
    for tissue in (a, b):
        tissue.uns['sctidy']['spatial'] = {'library_column': 'lib'}
    kw = dict(cell_type_column='type', library_column='lib', units='um')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        auto = run_rctd_list(r, spatial_objects={'s1': a, 's2': b}, **{**kw, 'library_column': None})
        explicit = run_rctd_list(r, spatial_objects={'s1': a, 's2': b}, reference_source='X',
                                 spatial_source='X', coordinate_key='spatial', **kw)
    for name in ('s1', 's2'):
        pd.testing.assert_frame_equal(auto[name]['weights'], explicit[name]['weights'])


@pytest.mark.parametrize('transform', [
    sctransform_nb_offset, sctransform_nb, sctransform_nb_theta_given, sctransform_v2,
    sctransform_glmgampoi, sctransform_glmgampoi_offset,
])
def test_sct_auto_counts_source(transform):
    a = _tissue(g=60)  # enough genes for dispersion regularization after outlier removal
    kw = dict(library_column=None, covariates=[], random_seed=1)
    if transform in (sctransform_glmgampoi, sctransform_nb_theta_given):
        kw['predictors'] = []
    if transform is sctransform_nb_theta_given:
        kw['theta_given'] = pd.Series(np.linspace(2, 8, a.n_vars), index=a.var_names)
    auto = transform(a, **kw)
    explicit = transform(a, source='layer:counts', **kw)
    _equal(auto.layers['sct_residuals'], explicit.layers['sct_residuals'])
