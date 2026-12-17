"""R QC entry points take their defaults from the assay (synthetic data only).

Spatial spots: MAD bounds on nFeature_Spatial / nCount_Spatial, no pct_mt filtering unless it is
selected; count names of the other assay raise. RNA keeps R's defaults.
"""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sctidy.qc.filtering import filter_qc_mad, preview_qc_mad, run_qc_list, run_qc_report


def _object(assay='Spatial', name='S1', n=150, seed=3):
    rng = np.random.default_rng(seed)
    genes = [f'MT-G{i}' for i in range(3)] + [f'GENE{i}' for i in range(40)]
    x = sp.csr_matrix(rng.poisson(rng.gamma(2., 1., len(genes)), (n, len(genes))).astype(np.float32))
    obs = pd.DataFrame({'sample_id': name}, index=[f'{name}_{i}' for i in range(n)])
    a = ad.AnnData(x, obs=obs, var=pd.DataFrame(index=genes))
    a.layers['counts'] = a.X.copy()
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'}},
                       'defaults': {'source': 'layer:counts'}, 'schema_version': '1.0',
                       'assay': assay}
    # pct_mt as stored by load_samples; one spot far above the rest.
    pct = rng.normal(5., .5, n)
    pct[0] = 80.
    a.obs['pct_mt'] = pct
    return a


def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*args, **kw)


def test_spatial_report_defaults_skip_pct_mt():
    a = _object()
    before = a.obs.copy()
    out = _quiet(run_qc_report, a, batch_column=None)
    assert out['params']['qc_cols'] == ['nFeature_Spatial', 'nCount_Spatial']
    assert out['params']['directions'] == ['both', 'both']
    assert out['params']['log_cols'] == ['nFeature_Spatial', 'nCount_Spatial']
    assert set(out['thresholds'].metric) == {'nFeature_Spatial', 'nCount_Spatial'}
    kept = out['obj_filtered'].adata
    assert 'S1_0' in kept.obs_names                      # high pct_mt spot is not removed
    assert {'nCount_Spatial', 'nFeature_Spatial'} <= set(kept.obs)
    assert not {'nCount_RNA', 'nFeature_RNA'} & set(kept.obs)
    counts = a[kept.obs_names].layers['counts']
    np.testing.assert_allclose(kept.obs['nCount_Spatial'], np.asarray(counts.sum(axis=1)).ravel())
    pd.testing.assert_frame_equal(a.obs, before)
    assert set(out['plots']['before']) == {'all', 'sample'}


def test_spatial_pct_mt_filters_only_when_selected():
    a = _object()
    out = _quiet(run_qc_report, a, batch_column=None,
                 qc_columns=['nFeature_Spatial', 'nCount_Spatial', 'pct_mt'])
    assert out['params']['directions'] == ['both', 'both', 'higher']
    assert out['params']['min_diff'] == {'pct_mt': 1.}
    assert 'S1_0' in out['outlier_cells']
    fixed = _quiet(run_qc_report, a, batch_column=None, fixed_thresholds={'pct_mt': (None, 50)})
    assert fixed['outlier_cells'] == ['S1_0']


@pytest.mark.parametrize('assay', ['RNA', 'Spatial'])
def test_partial_fixed_thresholds_compute_scatter_metrics(assay):
    a = _object(assay)
    out = _quiet(run_qc_report, a, batch_column=None,
                 fixed_thresholds={f'nCount_{assay}': (1, None), 'pct_mt': (None, 50)})
    assert list(out['thresholds'].metric) == [f'nCount_{assay}', 'pct_mt']
    assert {f'nCount_{assay}', f'nFeature_{assay}'} <= set(out['obj_filtered'].adata.obs)
    assert f'nFeature_{assay}' not in a.obs


@pytest.mark.parametrize('call', [
    lambda a: filter_qc_mad(a, qc_columns=['nCount_RNA']),
    lambda a: preview_qc_mad(a, batch_column=None, qc_columns=['nFeature_RNA']),
    lambda a: run_qc_report(a, batch_column=None, fixed_thresholds={'nCount_RNA': (1, None)}),
    lambda a: run_qc_report(a, batch_column=None, scatter_x='nCount_RNA'),
])
def test_rna_names_on_spatial_raise_with_spatial_names(call):
    with pytest.raises(ValueError, match="assay is 'Spatial'.*'nCount_Spatial'"):
        _quiet(call, _object())


def test_spatial_names_on_rna_raise():
    with pytest.raises(ValueError, match="assay is 'RNA'.*'nCount_RNA'"):
        _quiet(filter_qc_mad, _object('RNA'), qc_columns=['nCount_Spatial'])


def test_spatial_filter_preview_list_defaults():
    a = _object()
    assert list(_quiet(preview_qc_mad, a, batch_column=None).metric) == [
        'nFeature_Spatial', 'nCount_Spatial']
    res = _quiet(filter_qc_mad, a)
    assert set(res['thresholds'].metric) == {'nFeature_Spatial', 'nCount_Spatial'}
    assert 'S1_0' not in res['outlier_cells']
    listed = _quiet(run_qc_list, {'S1': a, 'S2': _object(name='S2', seed=4)}, return_table=True)
    assert all('nCount_Spatial' in t for t in listed['qc_tables'].values())


def test_mapping_spatial_and_mixed_assays():
    samples = {'S1': _object(name='S1'), 'S2': _object(name='S2', seed=4)}
    out = _quiet(run_qc_report, samples)
    assert out['params']['qc_cols'] == ['nFeature_Spatial', 'nCount_Spatial']
    assert all('nCount_Spatial' in v.adata.obs for v in out['obj_filtered'].values())
    mixed = {'S1': _object(name='S1'), 'S2': _object('RNA', name='S2', seed=4)}
    with pytest.raises(ValueError, match='mix RNA and Spatial'):
        _quiet(run_qc_report, mixed)


def test_rna_defaults_and_derived_options():
    a = _object('RNA')
    out = _quiet(run_qc_report, a, batch_column=None)
    assert out['params']['qc_cols'] == ['nFeature_RNA', 'nCount_RNA', 'pct_mt']
    assert out['params']['directions'] == ['both', 'both', 'higher']
    assert out['params']['log_cols'] == ['nFeature_RNA', 'nCount_RNA']
    assert 'S1_0' in out['outlier_cells']
    custom = _quiet(preview_qc_mad, a, batch_column=None, qc_columns=['nCount_RNA', 'pct_mt'])
    assert list(custom.direction) == ['both', 'higher']
    assert list(custom.scale) == ['log10(x+1)', 'raw']


def _with_counts(a):
    counts = a.layers['counts']
    a.obs['nCount_Spatial'] = np.asarray(counts.sum(axis=1)).ravel()
    a.obs['nFeature_Spatial'] = np.asarray((counts > 0).sum(axis=1)).ravel()
    return a


def test_python_qc_entry_points_share_spatial_defaults():
    from sctidy.qc.filtering import filter_qc
    from sctidy.qc.flags import flag_sc_qc
    from sctidy.qc.metrics import preview_qc
    a = _with_counts(_object())
    flagged = _quiet(flag_sc_qc, a)
    assert 'qc_flag_pct_mt' not in flagged.obs
    assert {'qc_flag_nFeature_Spatial', 'qc_flag_nCount_Spatial'} <= set(flagged.obs)
    assert not flagged.obs.loc['S1_0', 'qc_flag']        # high pct_mt spot is not flagged
    kept = _quiet(filter_qc, a)
    assert 'S1_0' in kept.adata.obs_names
    preview = _quiet(preview_qc, a)
    assert set(preview['thresholds'].metric) == {'nFeature_Spatial', 'nCount_Spatial'}
    # pct_mt is used when it is listed.
    chosen = ['nFeature_Spatial', 'nCount_Spatial', 'pct_mt']
    flagged = _quiet(flag_sc_qc, a, qc_columns=chosen)
    assert flagged.obs.loc['S1_0', 'qc_flag_pct_mt'] == 'high'
    assert 'S1_0' not in _quiet(filter_qc, a, qc_columns=chosen).adata.obs_names


@pytest.mark.parametrize('name', ['flag', 'filter'])
def test_python_qc_entry_points_name_the_spatial_metrics(name):
    from sctidy.qc.filtering import filter_qc
    from sctidy.qc.flags import flag_sc_qc
    fn = flag_sc_qc if name == 'flag' else filter_qc
    with pytest.raises(ValueError, match="assay is 'Spatial'.*'nCount_Spatial'"):
        fn(_with_counts(_object()), qc_columns=['nCount_RNA'])
