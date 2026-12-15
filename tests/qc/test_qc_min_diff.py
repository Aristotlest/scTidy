"""min_diff: scuttle isOutlier(min.diff) floor on MAD bounds, 'auto' = 1 point for pct_mt.

Single-nucleus data have pct_mt near 0 in most nuclei, so the plain MAD upper bound collapses
to about 0; the floor keeps it at median + 1 (synthetic data only).
"""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.core.tidy_object import sctidy_object
from sctidy.qc.filtering import filter_qc, filter_qc_mad, preview_qc_mad, run_qc_list, run_qc_report
from sctidy.qc.flags import flag_sc_qc
from sctidy.qc.metrics import preview_qc

FLOOR = 'below min_diff=1'


def nuclei(n=200, seed=0, sample='s1'):
    """Most nuclei at pct_mt 0 (MAD 0), a tail of 0.5-0.9 and clear outliers at 3 and 8."""
    rng = np.random.default_rng(seed)
    pct = np.zeros(n)
    pct[-12:-2] = np.linspace(.5, .9, 10)
    pct[-2:] = (3., 8.)
    obs = pd.DataFrame({'nFeature_RNA': rng.integers(800, 1200, n).astype(float),
                        'nCount_RNA': rng.integers(1500, 2500, n).astype(float),
                        'pct_mt': pct, 'sample_id': sample},
                       index=[f'{sample}_c{i}' for i in range(n)])
    return ad.AnnData(sparse.csr_matrix(np.ones((n, 2), dtype=np.float32)), obs=obs,
                      var=pd.DataFrame(index=['g0', 'g1']))


def cells(n=200, seed=1, sample='c'):
    """Cell-like pct_mt (gamma, median about 4): nmads*MAD far above 1, the floor is inactive."""
    a = nuclei(n, seed, sample)
    a.obs['pct_mt'] = np.random.default_rng(seed).gamma(4., 1., n)
    return a


def caught(fn, *args, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        out = fn(*args, **kw)
    return out, [str(x.message) for x in w]


def row(report, metric='pct_mt'):
    t = report['thresholds']
    return t[t.metric == metric].iloc[0]


def test_auto_floors_collapsed_pct_mt_bound_and_warns_once():
    a = nuclei()
    report, msgs = caught(filter_qc, a, return_type='report')
    r = row(report)
    assert r.eval_mad == 0 and r.eval_upper == 1. and r.min_diff == 1. and r.min_diff_applied
    assert report['config']['min_diff'] == {'pct_mt': 1.}
    removed = report['cells'].index[~report['cells']['keep']].tolist()
    assert removed == ['s1_c198', 's1_c199']                       # 0.5-0.9 kept, 3 and 8 removed
    assert sum(FLOOR in m for m in msgs) == 1
    assert not any(m.startswith('MAD=0') for m in msgs)            # floored, not collapsed
    other = report['thresholds'][report['thresholds'].metric != 'pct_mt']
    assert (other.min_diff == 0).all() and not other.min_diff_applied.any()


def test_none_keeps_scuttle_bounds():
    report, msgs = caught(filter_qc, nuclei(), return_type='report', min_diff=None)
    r = row(report)
    assert r.eval_upper == 0. and r.min_diff == 0. and not r.min_diff_applied
    assert report['config']['min_diff'] == {}
    assert int((~report['cells']['keep']).sum()) == 12
    assert not any(FLOOR in m for m in msgs)


def test_inactive_floor_leaves_cell_data_unchanged():
    a = cells()
    auto, msgs = caught(filter_qc, a, return_type='report')
    plain = filter_qc(a, return_type='report', min_diff=None)
    assert not row(auto).min_diff_applied and row(auto).min_diff == 1.
    assert row(auto).eval_upper == row(plain).eval_upper
    assert auto['cells']['keep'].tolist() == plain['cells']['keep'].tolist()
    assert not any(FLOOR in m for m in msgs)


def test_bound_is_inclusive_at_median_plus_min_diff():
    a = nuclei()
    a.obs.loc['s1_c198', 'pct_mt'] = 1.
    a.obs.loc['s1_c199', 'pct_mt'] = np.nextafter(1., 2.)
    keep = caught(filter_qc, a, return_type='report')[0]['cells']['keep']
    assert keep['s1_c198'] and not keep['s1_c199']


def test_dict_sets_other_metrics_and_validates():
    a = nuclei()
    report = caught(filter_qc, a, return_type='report', min_diff={'nCount_RNA': 10.})[0]
    assert report['config']['min_diff'] == {'nCount_RNA': 10.}
    assert row(report).eval_upper == 0.                            # dict replaces 'auto'
    assert row(report, 'nCount_RNA').min_diff == 10.
    for bad, match in (({'pct_rb': 1}, 'not a selected QC metric'),
                       ({'pct_mt': -1}, 'non-negative'), ({'pct_mt': True}, 'non-negative'),
                       ({'pct_mt': np.inf}, 'non-negative'), ('always', "'auto', None or a dict")):
        with pytest.raises(ValueError, match=match):
            filter_qc(a, return_type='report', min_diff=bad)


def test_fixed_thresholds_ignore_min_diff():
    report = filter_qc(nuclei(), method='fixed', thresholds={'pct_mt': (None, .6)},
                       return_type='report')
    assert 'min_diff' not in report['config']
    assert not row(report).min_diff_applied and row(report).min_diff == 0.


def test_per_batch_counts_in_warning():
    a = ad.concat([nuclei(sample='s1'), cells(seed=2)], label='batch', keys=['s1', 'cells'],
                  index_unique=None)
    report, msgs = caught(filter_qc, a, batch_column='batch', return_type='report')
    t = report['thresholds']
    assert t[t.metric == 'pct_mt'].set_index('batch').min_diff_applied.to_dict() == {
        's1': True, 'cells': False}
    assert [m for m in msgs if FLOOR in m] and 'in 1 of 2 batches' in [m for m in msgs if FLOOR in m][0]


def test_flag_sc_qc_and_preview_share_the_floor():
    a = nuclei()
    flagged, msgs = caught(flag_sc_qc, a)
    record = flagged.uns['sctidy']['qc_flags']
    assert record['config']['min_diff'] == {'pct_mt': 1.} and row(record).min_diff_applied
    assert flagged.obs['qc_flag'].sum() == 2 and any(FLOOR in m for m in msgs)
    plain, msgs = caught(flag_sc_qc, a, min_diff=None)
    assert any(m.startswith('MAD=0') for m in msgs)
    assert plain.obs['qc_flag'].sum() == 12
    assert caught(preview_qc, a)[0]['config']['min_diff'] == {'pct_mt': 1.}


def test_r_entry_points_forward_min_diff():
    a = nuclei()
    q, _ = caught(filter_qc_mad, a)
    assert q['outlier_cells'] == ['s1_c198', 's1_c199']
    assert q['obj_filtered'].uns['sctidy']['qc_filter']['config']['min_diff'] == {'pct_mt': 1.}
    th = q['thresholds'].set_index('metric')
    assert th.loc['pct_mt', 'upper'] == 1.
    assert len(caught(filter_qc_mad, a, min_diff=None)[0]['outlier_cells']) == 12
    preview = caught(preview_qc_mad, a, batch_column=None)[0].set_index('metric')
    assert preview.loc['pct_mt', 'upper'] == 1. and preview.loc['pct_mt', 'upper_n'] == 2
    report, _ = caught(run_qc_report, a, batch_column=None)
    assert report['params']['min_diff'] == {'pct_mt': 1.}
    assert len(report['outlier_cells']) == 2
    fixed, _ = caught(run_qc_report, a, batch_column=None, fixed_thresholds={'pct_mt': (None, 5)})
    assert fixed['params']['min_diff'] is None


def test_sample_dict_reports_floor_once_with_sample_names():
    data = {'s1': nuclei(sample='s1'), 's2': nuclei(seed=3, sample='s2')}
    result, msgs = caught(run_qc_list, data)
    assert [x.n_obs for x in result.values()] == [198, 198]
    floor = [m for m in msgs if FLOOR in m]
    assert len(floor) == 1 and floor[0].endswith('[samples: s1, s2]')
    report, msgs = caught(run_qc_report, data)
    floor = [m for m in msgs if FLOOR in m]
    assert len(floor) == 1 and floor[0].endswith('[samples: s1, s2]')


def test_object_methods_forward_min_diff():
    obj = sctidy_object(nuclei(), validate=False)
    assert caught(obj.filter_qc)[0].n_obs == 198
    assert caught(obj.filter_qc, min_diff=None)[0].n_obs == 188
    assert caught(obj.preview_qc, min_diff=None)[0]['config']['min_diff'] == {}
    assert caught(obj.flag_sc_qc)[0].obs['qc_flag'].sum() == 2
