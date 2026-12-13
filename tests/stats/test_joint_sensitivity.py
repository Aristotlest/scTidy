"""Cross-method sensitivity using synthetic inputs with a known influential donor."""
import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.annotation.markers import summarize_marker_consistency
from sctidy.clustering.cluster_plots import summarize_cluster_transitions
from sctidy.stats.gsva_analysis import compare_score_conditions
from sctidy.stats.sample_analysis import calibrate_unit_sensitivity as calibrate
from sctidy.stats.sample_analysis import summarize_unit_sensitivity as summarize


def scores(ids='abcd', column='donor', values=(0., 0., 4., -1.)):
    data = pd.DataFrame([values], columns=list('stuv'), index=['path'])
    meta = pd.DataFrame({column: list(ids), 'arm': list('AABB')}, index=data.columns)
    return compare_score_conditions(data, sample_metadata=meta, condition='arm',
                                    biological_unit=column, reference='A', contrast='B',
                                    design='independent', descriptive=True, leave_one_out=True)


def cells():
    obs = pd.DataFrame({'donor': list('aaaaaaaa' 'bbbbbbbb' 'cccccccc'),
                        'r0_1': list('TTTTBBBB' * 3),
                        'r0_2': list('XXXXYYYY' * 2 + 'XXXXZZZZ')},
                       index=[f'c{i}' for i in range(24)])
    x = np.array(([0] * 4 + [1, 0, 0, 0]) * 2 + [1] * 4 + [0] * 4)
    a = ad.AnnData(x[:, None], obs=obs)
    a.obsm['X_umap'] = np.zeros((24, 2))
    markers = summarize_marker_consistency(
        a, source='X', groupby='r0_1', sample_column='donor', leave_one_out=True,
        markers=pd.DataFrame({'cluster': ['T'], 'gene_id': ['0']}))
    transitions = summarize_cluster_transitions(a, prefix='r', sample_column='donor',
                                                leave_one_out=True)
    return markers, transitions


def test_known_donor_reversals_and_fixed_partition_loss():
    markers, transitions = cells()
    score = scores()['leave_one_out'].iloc[::-1]
    before = score.copy(deep=True)
    report = summarize({'score': score, 'marker': markers, 'cluster': transitions})
    summary = report['summary'].set_index('omitted_unit')
    assert summary.index.tolist() == list('dcba')
    assert summary.loc['c', 'n_flagged_methods'] == 3
    assert summary.loc['c', 'multiple_methods']
    assert not summary.loc['a', 'multiple_methods']
    assert pd.isna(summary.loc['d', 'multiple_methods'])
    assert summary.loc['d', 'n_present_methods'] == 1
    detail = report['detail'].set_index(['omitted_unit', 'analysis'])
    assert detail.loc[('d', 'marker'), 'status'] == 'absent'
    assert pd.isna(detail.loc[('d', 'marker'), 'n_flagged'])
    assert detail.loc[('c', 'cluster'), 'n_unavailable'] == 1
    assert detail.loc[('c', 'score'), 'max_abs_change'] == pytest.approx(2.5)
    events = report['events']
    assert events.omitted_unit.tolist() == ['c'] * 3
    assert events.event.tolist() == ['direction_reversed', 'direction_reversed', 'lost_proportion']
    assert score.iloc[events.iloc[0].row_position].omitted_unit == 'c'
    assert len(json.loads(json.dumps(report['summary'].attrs['audit'], allow_nan=False))['inputs']) == 3
    pd.testing.assert_frame_equal(score, before)


def test_thresholds_repeated_calls_and_unavailable():
    marker, _ = cells()
    out = summarize({'a': scores(), 'b': scores(), 'm': marker},
                    min_abs_change={'a': 2.5, 'm': 1.})
    row = out['summary'].set_index('omitted_unit').loc['c']
    assert row.n_flagged_analyses == 2 and row.n_flagged_methods == 1
    assert not row.multiple_methods
    assert out['events'].analysis.tolist() == ['a', 'b']
    na = scores(values=(0., 0., np.nan, np.nan))
    report = summarize({'x': na, 'y': marker})
    assert report['detail'].query("analysis == 'x'").status.eq('unavailable').all()
    assert report['summary'].multiple_methods.isna().all()
    assert summarize({'a': na, 'b': na})['events'].empty


def test_different_column_names_need_confirmation_and_exact_id_types():
    left, right = scores(), scores(column='patient')
    inputs = {'x': left, 'y': right}
    with pytest.raises(ValueError, match='unit_columns'):
        summarize(inputs)
    with pytest.raises(ValueError, match='unit_columns'):
        summarize(inputs, unit_columns={'x': 'patient', 'y': 'donor'})
    out = summarize(inputs, unit_columns={'x': 'donor', 'y': 'patient'})
    assert out['summary'].n_present_methods.eq(1).all()
    with pytest.raises(ValueError, match='same type'):
        summarize({'x': left, 'y': scores(ids=range(4))})


@pytest.mark.parametrize('bad', [{'x': -1}, {'bad': .1}, {'x': np.nan}, {'x': True}, 1.])
def test_invalid_cutoffs(bad):
    with pytest.raises(ValueError, match='min_abs_change'):
        summarize({'x': scores(), 'y': scores()}, min_abs_change=bad)


def test_invalid_or_partial_results_rejected():
    d = scores()['leave_one_out']
    for bad in [d.iloc[:3], d.iloc[[0, 0, 1, 2]], d.assign(effect_change=7), d.drop(columns=['pathway']),
                pd.DataFrame(d.to_dict()), {'statistics': d}]:
        with pytest.raises(ValueError):
            summarize({'x': d, 'y': bad})
    with pytest.raises(ValueError):
        summarize({'x': d})


def test_panel_maxima_ties_reused_method_and_missing_unit():
    marker, _ = cells()
    # For c, the marker change is 5/12. Score changes of 2.5 and 5 are one method.
    def panel(value):
        return {'a': scores(values=(0., 0., value, -1.)),
                'b': scores(values=(0., 0., value * 2, -2.)), 'm': marker}

    scales = {'m': 1 / 12, 'a': 1., 'b': 1.}
    ref = calibrate((panel(value) for value in [0., 2., 4.]), scales=scales)
    np.testing.assert_allclose(ref.max_joint_change, [0., 3., 5.])
    json.dumps(ref.attrs['audit'], allow_nan=False)
    before = ref.copy(deep=True)
    inputs = panel(4.)
    inputs['m'] = marker['leave_one_out'].iloc[::-1]
    report = summarize(dict(reversed(inputs.items())), reference=ref)
    rows = report['summary'].set_index('omitted_unit')
    assert rows.loc['c', 'joint_change'] == pytest.approx(5.)
    assert rows.loc['c', 'reference_tail'] == .5  # Include one tie and the observed draw.
    assert rows.loc['a', 'reference_tail'] == 1.
    assert pd.isna(rows.loc['d', 'reference_tail'])
    assert pd.isna(rows.loc['d', 'joint_change'])
    assert rows.loc['c', 'n_flagged_methods'] == 2
    pd.testing.assert_frame_equal(report['events'], summarize(dict(reversed(inputs.items())))['events'])
    pd.testing.assert_frame_equal(before, ref)
    audit = report['summary'].attrs['audit']['reference']
    assert audit['n_controls'] == 3 and audit['scales'] == scales
    json.dumps(audit, allow_nan=False)


def test_panel_uses_second_largest_method_including_lost_proportions():
    marker, transitions = cells()
    inputs = {'m': marker, 's': scores(), 't': transitions}
    scales = {'m': 5 / 24, 's': 1., 't': .01}
    ref = calibrate([inputs], scales=scales)
    # c has a marker score of 2, score contrast of 2.5 and larger cluster loss.
    assert ref.max_joint_change.tolist() == [2.5]
    other = dict(inputs, s=scores(values=(0., 0., 6., -1.)))
    result = summarize(other, reference=ref)['summary'].set_index('omitted_unit')
    assert result.loc['c', 'joint_change'] == 3.5
    assert result.loc['c', 'reference_tail'] == .5


def test_reference_checks_arm_sizes_and_which_targets_are_missing():
    marker, _ = cells()
    def panel(arms, swap=False):
        data = pd.DataFrame([[0., 0., 1., 4., -1., 1.], [0., 1., 2., 1., 2., 3.]],
                            columns=list('stuvwx'), index=['p', 'q'])
        data.iloc[int(swap), 0] = np.nan
        meta = pd.DataFrame({'donor': list('abcdef'), 'arm': list(arms)}, index=data.columns)
        score = compare_score_conditions(data, sample_metadata=meta, condition='arm',
                                         biological_unit='donor', reference='A', contrast='B',
                                         design='independent', descriptive=True, leave_one_out=True)
        return {'s': score, 'm': marker}

    ref = calibrate([panel('AAABBB')], scales={'m': .05, 's': .25})
    for changed in [panel('AAAABB'), panel('AAABBB', swap=True)]:
        with pytest.raises(ValueError, match='panel'):
            summarize(changed, reference=ref)


def test_design_signature_tracks_pairs_and_covariates_without_ids():
    from sctidy._utils._leave_one_out import _design_signature
    design = pd.DataFrame(dict(id=list('aabb'), arm=list('ABAB'), x=[1., 3., 2., 4.]))
    def signature(frame):
        return _design_signature(frame, 'id', 'arm', ['x'])
    assert signature(design) == signature(design.assign(id=list('ccdd')).iloc[::-1])
    assert signature(design) != signature(design.assign(id=list('abba')))
    assert signature(design) != signature(design.assign(x=design.x + 1))


def test_panel_reference_rejects_incompatible_controls_and_edited_maxima():
    marker, _ = cells()
    inputs = {'s': scores(), 'm': marker}
    scales = {'s': 1., 'm': .1}
    ref = calibrate([inputs], scales=scales)
    score = inputs['s']['leave_one_out']
    for other in [score.assign(pathway='different'), scores(ids='abde'),
                  scores(values=(0., 0., np.nan, np.nan))]:
        changed = dict(inputs, s=other)
        with pytest.raises(ValueError, match='panel|comparable'):
            calibrate([inputs, changed], scales=scales)
        with pytest.raises(ValueError, match='panel|comparable'):
            summarize(changed, reference=ref)
    with pytest.raises(ValueError, match='min_abs_change'):
        summarize(inputs, reference=ref, min_abs_change={'s': 1.})
    for bad in [ref.iloc[:0], ref.assign(max_joint_change=0.), ref.assign(max_joint_change=np.nan),
                pd.DataFrame(ref.to_dict()), 'not a reference']:
        with pytest.raises(ValueError, match='reference'):
            summarize(inputs, reference=bad)
    with pytest.raises(ValueError, match='controls'):
        calibrate([], scales=scales)
    with pytest.raises(ValueError, match='comparable'):
        calibrate([{'s': scores(), 'm': scores()}], scales=scales)


@pytest.mark.parametrize('invalid', [None, {}, {'s': 1.}, {'s': 1., 'm': 0}, {'m': np.inf, 's': 1.},
                                     {'s': True, 'm': 1.}, {'s': 1., 'm': 1., 'extra': 2.}])
def test_panel_scales_are_positive_and_explicit(invalid):
    with pytest.raises(ValueError, match='scales'):
        calibrate([{'s': scores(), 'm': cells()[0]}], scales=invalid)
