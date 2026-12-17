"""Synthetic run_qc_list contracts: per-sample MAD QC over a named list."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
import warnings
from scipy import sparse

from sctidy.qc.filtering import filter_qc_mad, run_qc_list
from sctidy.core.tidy_object import sctidy_object


def sample(n=30, offset=0.0):
    values = np.arange(n, dtype=float) + offset
    obs = pd.DataFrame({'nFeature_RNA': values, 'nCount_RNA': values * 10.,
                        'pct_mt': np.full(n, 5.)}, index=[f'c{i}' for i in range(n)])
    return ad.AnnData(sparse.csr_matrix(np.ones((n, 2))), obs=obs,
                      var=pd.DataFrame(index=['g0', 'g1']))


def test_default_returns_filtered_objects_in_order_and_keeps_inputs():
    a, b = sample(), sample()
    result = run_qc_list({'second': b, 'first': a},
                         fixed_thresholds={'nFeature_RNA': (2, 20)})
    assert isinstance(result, dict) and list(result) == ['second', 'first']
    assert all(x.n_obs == 19 for x in result.values())
    assert a.n_obs == b.n_obs == 30
    assert result['first'] is not a


def test_return_table_summary_and_per_sample_mad():
    # Different scales: pooled filtering would call the shifted sample outlying, so each
    # sample must equal its own single-object filter_qc_mad call.
    a, b = sample(), sample(offset=1000.)
    result = run_qc_list({'a': a, 'b': b}, n_mads=3, return_table=True)
    assert set(result) == {'datasets', 'qc_tables', 'summary_table'}
    summary = result['summary_table']
    assert summary.columns.tolist() == ['sample', 'total_cells', 'kept_cells',
                                        'removed_cells', 'removed_fraction']
    assert summary['sample'].tolist() == ['a', 'b']
    assert summary.total_cells.tolist() == [30, 30]
    assert list(result['qc_tables']) == ['a', 'b']
    kept = []
    for name, obj in [('a', a), ('b', b)]:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            single = filter_qc_mad(obj, batch_column=None, n_mads=3, return_table=True)
        pd.testing.assert_frame_equal(result['qc_tables'][name], single['qc_table'])
        self_kept = single['obj_filtered'].n_obs
        kept.append(self_kept)
        assert result['datasets'][name].n_obs == self_kept
        assert result['qc_tables'][name].is_outlier.sum() == 30 - self_kept
    assert summary.kept_cells.tolist() == kept
    assert summary.removed_cells.tolist() == [30 - k for k in kept]
    assert np.allclose(summary.removed_fraction, (30 - np.array(kept)) / 30)


def test_fixed_threshold_counts_and_fraction():
    result = run_qc_list({'s': sample()},
                         fixed_thresholds={'nFeature_RNA': (5, 25), 'pct_mt': (None, 6)},
                         return_table=True)
    summary = result['summary_table'].iloc[0]
    assert (summary.total_cells, summary.kept_cells, summary.removed_cells) == (30, 21, 9)
    assert summary.removed_fraction == pytest.approx(9 / 30)


def test_empty_sample_named_after_trying_all_samples():
    good, empty, also_empty = sample(), sample(offset=1000.), sample(offset=1000.)
    with pytest.raises(ValueError, match=r'removed all cells from sample\(s\): empty, other'):
        run_qc_list({'good': good, 'empty': empty, 'other': also_empty},
                    fixed_thresholds={'nFeature_RNA': (0, 40)})
    # Per-sample windows: a range covering both scales keeps every sample.
    out = run_qc_list({'good': good, 'empty': empty},
                      fixed_thresholds={'nFeature_RNA': (0, 1100)})
    assert list(out) == ['good', 'empty']


def test_input_validation():
    with pytest.raises(TypeError, match='mapping'):
        run_qc_list([sample()])
    with pytest.raises(ValueError, match='not be empty'):
        run_qc_list({})
    with pytest.raises(ValueError, match='non-empty strings'):
        run_qc_list({' ': sample()})
    with pytest.raises(ValueError, match='unique'):
        run_qc_list(pd.Series([sample(), sample()], index=['a', 'a']))
    with pytest.raises(ValueError, match='no cells'):
        run_qc_list({'empty': sample()[0:0].copy()})
    with pytest.raises(TypeError, match='return_table'):
        run_qc_list({'a': sample()}, return_table=1)
    with pytest.raises(TypeError, match='AnnData'):
        run_qc_list({'a': 42})


def test_sctidy_object_and_overwrite_record():
    obj = sctidy_object(sample())
    out = run_qc_list({'a': obj}, fixed_thresholds={'nFeature_RNA': (2, 20)})
    assert isinstance(out['a'], sctidy_object)
    with pytest.raises(ValueError, match='overwrite'):
        run_qc_list({'a': out['a']}, fixed_thresholds={'nFeature_RNA': (2, 20)})
    again = run_qc_list({'a': out['a']}, fixed_thresholds={'nFeature_RNA': (2, 20)},
                        overwrite=True)
    assert again['a'].adata.n_obs == 19
