"""QC steps compute absent nCount_RNA / nFeature_RNA / pct_mt from the registered counts.

The input stays unchanged; the result carries the columns and the note in the filter audit
(synthetic data only).
"""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sctidy.core.tidy_dict import sctidy_dict
from sctidy.core.tidy_object import sctidy_object
from sctidy.qc.filtering import filter_qc_mad, preview_qc_mad, run_qc_report
from sctidy.qc.metrics import add_qc_metrics

QC = ['nCount_RNA', 'nFeature_RNA', 'pct_mt']


def _counts_object(name='S1', n=120, seed=1, mito='MT-', registered=True, species='auto'):
    rng = np.random.default_rng(seed)
    genes = [f'{mito}G{i}' for i in range(4)] + [f'GENE{i}' for i in range(40)]
    x = sp.csr_matrix(rng.poisson(rng.gamma(2., 1., len(genes)), (n, len(genes))).astype(np.float32))
    obs = pd.DataFrame({'sample_id': name}, index=[f'{name}_{i}' for i in range(n)])
    a = ad.AnnData(x, obs=obs, var=pd.DataFrame(index=genes))
    if registered:
        a.layers['counts'] = a.X.copy()
        a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'}},
                           'defaults': {'source': 'layer:counts'}, 'schema_version': '1.0'}
    if species == 'auto':
        species = {'MT-': 'human', 'mt-': 'mouse'}.get(mito)
    if species is not None:                      # as recorded by load_samples
        a.uns['sctidy'] = {**a.uns.get('sctidy', {}), 'species': species}
    return a


def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*args, **kw)


def test_report_computes_absent_columns_and_leaves_input_unchanged(capsys):
    a = _counts_object()
    before = a.obs.copy()
    out = _quiet(run_qc_report, a)
    assert 'run_qc_report: computed nCount_RNA, nFeature_RNA, pct_mt from layer:counts' in capsys.readouterr().out
    pd.testing.assert_frame_equal(a.obs, before)
    got = out['obj_filtered'].adata
    want = _quiet(add_qc_metrics, a, source='layer:counts', species='human').obs.loc[got.obs_names]
    np.testing.assert_allclose(got.obs['pct_mt'], want['pct_mt'])
    counts = a[got.obs_names].layers['counts']
    np.testing.assert_allclose(got.obs['nCount_RNA'], np.asarray(counts.sum(axis=1)).ravel())
    np.testing.assert_array_equal(got.obs['nFeature_RNA'], np.asarray((counts > 0).sum(axis=1)).ravel())
    note = got.uns['sctidy']['qc_filter']['config']['computed_qc_columns']
    assert note == {'columns': QC, 'source': 'layer:counts', 'species': 'human', 'pattern': '^MT-',
                    'n_mitochondrial_genes': 4}


def test_mouse_names_and_existing_columns_kept(capsys):
    a = _counts_object(mito='mt-')
    a.obs['nCount_RNA'] = np.asarray(a.X.sum(axis=1)).ravel()
    res = _quiet(filter_qc_mad, a)
    assert 'computed nFeature_RNA, pct_mt from layer:counts' in capsys.readouterr().out
    note = res['obj_filtered'].uns['sctidy']['qc_filter']['config']['computed_qc_columns']
    assert note['columns'] == ['nFeature_RNA', 'pct_mt'] and note['species'] == 'mouse'
    assert list(a.obs.columns) == ['sample_id', 'nCount_RNA']


def test_nothing_missing_prints_nothing(capsys):
    a = _quiet(run_qc_report, _counts_object())['obj_filtered'].adata
    capsys.readouterr()
    res = _quiet(filter_qc_mad, a, overwrite=True)
    assert capsys.readouterr().out == ''
    assert 'computed_qc_columns' not in res['obj_filtered'].uns['sctidy']['qc_filter']['config']


def test_inplace_keeps_columns_preview_does_not():
    a = _counts_object()
    _quiet(preview_qc_mad, a, batch_column=None)
    assert list(a.obs.columns) == ['sample_id']
    _quiet(filter_qc_mad, a, inplace=True)
    assert set(QC) <= set(a.obs.columns)
    assert a.uns['sctidy']['qc_filter']['config']['computed_qc_columns']['columns'] == QC


def test_unclear_species_and_missing_counts_raise():
    a = _counts_object(mito='XX-')
    with pytest.raises(ValueError, match=r'run_qc_report \(computing pct_mt\): the species is unknown.*set_species'):
        _quiet(run_qc_report, a)
    a = _counts_object(mito='XX-', species='human')
    with pytest.raises(ValueError, match="obs lacks pct_mt.*add_qc_metrics"):
        _quiet(run_qc_report, a)
    assert list(a.obs.columns) == ['sample_id']
    b = _counts_object(registered=False)
    with pytest.raises(ValueError, match='no raw counts source is registered'):
        _quiet(filter_qc_mad, b)


def test_sample_mapping_prints_once(capsys):
    samples = sctidy_dict(S1=sctidy_object(_counts_object('S1', seed=1), validate=False),
                          S2=sctidy_object(_counts_object('S2', seed=2), validate=False))
    out = _quiet(run_qc_report, samples)
    printed = capsys.readouterr().out.splitlines()
    assert printed == ['run_qc_report: computed nCount_RNA, nFeature_RNA, pct_mt from layer:counts '
                       "(pct_mt: 4 genes matching '^MT-', human) for 2 of 2 samples (S1, S2)"]
    assert all(list(v.obs.columns) == ['sample_id'] for v in samples.values())
    for v in out['obj_filtered'].values():
        assert set(QC) <= set(v.obs.columns)
        assert v.adata.uns['sctidy']['qc_filter']['config']['computed_qc_columns']['species'] == 'human'
