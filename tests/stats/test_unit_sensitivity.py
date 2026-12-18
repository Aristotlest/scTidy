"""Synthetic cross-module deletion checks and portable audit records."""
import json

import numpy as np
import pandas as pd
import pytest

from sctidy.clustering.cluster_plots import summarize_cluster_transitions
from sctidy.core.tidy_object import sctidy_object
from sctidy.stats.gsva_analysis import compare_score_conditions
from tests.clustering.test_sc_cluster_visualization import fixture
from tests.spatial.test_spatial_neighborhood_statistics import compare_run, library_fixture


def audit(table, name, count):
    record = json.loads(json.dumps(table.attrs['audit'], allow_nan=False))
    assert record['function'] == name
    assert record['support']['n_units'] == count
    assert record['support']['n_comparisons'] == sum(record['deletion_status'].values()) == len(table)
    assert record['limitation'] and record['sctidy_version']
    return record


def test_fixed_intersections_zero_and_undefined():
    a = fixture()
    a.obs['donor'] = pd.Categorical(['d1', 'd1', 'd1', 'd2', 'd3', 'd3'],
                                    categories=['unused', 'd3', 'd1', 'd2'])
    out = sctidy_object(a).summarize_cluster_transitions(sample_column='donor', leave_one_out=True)
    plain = summarize_cluster_transitions(a, sample_column='donor')
    for old, new in zip(plain, out['result'], strict=True):
        pd.testing.assert_frame_equal(old, new)
    d = out['leave_one_out']
    assert len(d) == 2 * len(plain.edges) * 3 and 'direction_reversed' not in d
    assert audit(d, 'summarize_cluster_transitions', 3)['source'] == 'obs'
    for row in d.itertuples():
        obs = a.obs[a.obs.donor != row.omitted_unit]
        source, target = plain.nodes.loc[row.source], plain.nodes.loc[row.target]
        x = obs[source.column].eq(source.cluster)
        y = obs[target.column].eq(target.cluster)
        total = x.sum() if row.measure == 'outgoing' else y.sum()
        assert row.denominator_remaining == total and row.n_shared_remaining == (x & y).sum()
        if total:
            assert row.status == 'ok' and row.effect_without_unit == (x & y).sum() / total
        else:
            assert row.status == 'empty_target' and np.isnan(row.effect_change)
    assert (d.effect_without_unit == 0).any()
    a.obs['donor'] = 'all'
    d = summarize_cluster_transitions(a, sample_column='donor', leave_one_out=True)['leave_one_out']
    assert set(d.status) == {'empty_source', 'empty_target'}
    with pytest.raises(ValueError, match='sample_column'):
        summarize_cluster_transitions(a, leave_one_out=True)


@pytest.mark.parametrize('paired', [False, True])
def test_score_deletions_match_direct_limma_with_missing_scores(paired):
    scores = pd.DataFrame(np.random.default_rng(63).normal(size=(20, 10)),
                          index=[f'p{i}' for i in range(20)], columns=list('abcdefghij'))
    scores.iloc[0, 2] = np.nan
    scores.iloc[1, 2:5] = np.nan
    before = scores.copy()
    meta = pd.DataFrame({'condition': ['A'] * 5 + ['B'] * 5,
                         'unit': list(range(5)) * 2 if paired else list(range(10))}, index=scores.columns)
    opts = dict(condition='condition', biological_unit='unit', reference='A', contrast='B',
                design='paired' if paired else 'independent')
    out = compare_score_conditions(scores, sample_metadata=meta.iloc[::-1], leave_one_out=True, **opts)
    plain = compare_score_conditions(scores, sample_metadata=meta, **opts)
    for key in ['statistics', 'support', 'design']:
        pd.testing.assert_frame_equal(plain[key], out[key])
    d = out['leave_one_out']
    audit(d, 'compare_score_conditions', meta.unit.nunique())
    for unit, part in d.groupby('omitted_unit'):
        m = meta.loc[meta.unit != unit]
        want = compare_score_conditions(scores[m.index], sample_metadata=m, **opts)
        expected = want['statistics'].effect.where(want['support'].eligible)
        assert part.pathway.tolist() == scores.index.tolist()
        np.testing.assert_allclose(part.effect_without_unit, expected, equal_nan=True, atol=1e-12)
        assert part.n_reference_remaining.tolist() == want['support'].n_reference.tolist()
        assert part.n_contrast_remaining.tolist() == want['support'].n_contrast.tolist()
    assert d.loc[d.status.eq('insufficient_units'), 'direction_reversed'].isna().all()
    pd.testing.assert_frame_equal(scores, before)
    with pytest.raises(MemoryError):
        compare_score_conditions(scores, sample_metadata=meta, max_memory_bytes=31457, leave_one_out=True, **opts)


def test_descriptive_score_sign_and_missing_arm():
    scores = pd.DataFrame([[0., 0., 4., -1.]], index=['p'], columns=list('abcd'))
    meta = pd.DataFrame(dict(arm=list('AABB'), donor=list('abcd')), index=scores.columns)
    opts = dict(condition='arm', biological_unit='donor', reference='A', contrast='B',
                design='independent', descriptive=True, leave_one_out=True)
    d = compare_score_conditions(scores, sample_metadata=meta, **opts)['leave_one_out']
    assert d.direction_reversed.tolist() == [False, False, True, False]
    scores.loc['p', 'c'] = 1e20
    extreme = compare_score_conditions(scores, sample_metadata=meta, **opts)['leave_one_out']
    assert extreme.loc[extreme.omitted_unit == 'c', 'effect_without_unit'].item() == -1
    scores.loc['p', 'c'] = np.nan
    d = compare_score_conditions(scores, sample_metadata=meta, **opts)['leave_one_out']
    assert d.status.tolist()[-1] == 'insufficient_units'
    assert pd.isna(d.direction_reversed.iloc[-1])


@pytest.mark.parametrize('paired', [False, True])
def test_spatial_omits_all_slices_and_rebuilds_covariates(paired):
    s, m = library_fixture(paired)
    s = pd.concat([s, s.assign(library=s.library + '_slice')], ignore_index=True)
    m = pd.concat([m, m.assign(library=m.library + '_slice')], ignore_index=True)
    s.attrs['analysis'] = {'seed': np.int64(7), 'graph_key': 'spatial'}
    opts = dict(library_replicates='equal', numeric_covariates=['age'],
                design='paired' if paired else 'independent',
                categorical_covariates=None if paired else ['batch'])
    out = compare_run(s, m, leave_one_out=True, **opts)
    pd.testing.assert_frame_equal(out['inference'], compare_run(s, m, **opts)['inference'])
    d = out['leave_one_out']
    record = audit(d, 'compare_spatial_neighborhoods', m.patient.nunique())
    assert record['parameters']['enrichment']['seed'] == 7
    for row in d.itertuples():
        keep = m[m.patient != row.omitted_unit]
        expected = compare_run(s[s.library.isin(keep.library)], keep, **opts)['inference'].iloc[0]
        assert row.effect_without_unit == pytest.approx(expected.coefficient)
        assert row.n_units_remaining == keep.patient.nunique()


def test_spatial_undefined_pair_kept_and_too_few_patients():
    s, m = library_fixture()
    other = s.assign(type_b='N')
    other.loc[0, ['status', 'edge_fraction_residual']] = ['absent_type', np.nan]
    d = compare_run(pd.concat([s, other]), m, leave_one_out=True)['leave_one_out']
    assert len(d) == 24
    invalid = d[d.type_b == 'N']
    assert invalid.full_status.eq('undefined_patient_effect').all()
    assert invalid.status.eq('ok').sum() == 1
    assert invalid.direction_reversed.isna().all()
    idx = [0, 1, 6, 7]
    small = compare_run(s.loc[idx], m.loc[idx], leave_one_out=True)['leave_one_out']
    assert small.status.eq('insufficient_units').all()
