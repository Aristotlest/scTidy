"""Whole-unit deletion against hand calculations and independent public reruns."""
import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.annotation.markers import summarize_marker_consistency
from sctidy.stats.sample_differential_abundance import run_sample_differential_abundance
from tests.stats import test_differential_expression as independent
from tests.stats import test_paired_differential_expression as paired
from tests.stats.test_sample_differential_abundance import fixture


def abundance(a, samples, **kwargs):
    return run_sample_differential_abundance(
        a, sample_column='sample', groupby='kind', samples=samples, condition='condition',
        biological_unit='donor', reference='A', contrast='B', **kwargs)


@pytest.mark.parametrize('is_paired', [False, True])
def test_abundance_matches_direct_deletions_and_keeps_declared_groups(is_paired):
    a, samples = fixture(is_paired)
    options = dict(pair_column='donor') if is_paired else dict(numeric_covariates=['age'])
    options['groups'] = ['B', 'T', 'unused']
    out = abundance(a, samples, leave_one_out=True, **options)
    pd.testing.assert_frame_equal(out['result'], abundance(a, samples, **options))
    d = out['leave_one_out']
    assert d.attrs['effect'] == 'coefficient'
    assert d.attrs['unit_column'] == 'donor'
    assert len(d) == samples.donor.nunique() * 3
    for unit, rows in d.groupby('omitted_unit', sort=False):
        reduced = samples.loc[samples.donor != unit]
        cells = a[a.obs['sample'].isin(reduced.sample_id)].copy()
        # AnnData drops unused categories on slicing. Keep the original hypothesis axis.
        cells.obs['kind'] = cells.obs['kind'].cat.set_categories(a.obs['kind'].cat.categories)
        expected = abundance(cells, reduced, **options)
        assert rows.group.tolist() == options['groups']
        assert rows.status.tolist() == expected.status.tolist()
        np.testing.assert_allclose(rows.effect_without_unit, expected.coefficient, equal_nan=True)
        assert rows.n_units_remaining.eq(reduced.donor.nunique()).all()
    unused = d.group.eq('unused')
    assert d.loc[unused, 'direction_reversed'].isna().all()
    assert d.loc[~unused, 'direction_reversed'].eq(False).all()


def test_abundance_exclusions_and_invalid_reduced_design():
    a, samples = fixture()
    small = samples.iloc[[0, 1, 6, 7, 8]].copy()
    cells = a[a.obs['sample'].isin(small.sample_id)].copy()
    out = abundance(cells, samples, groups=['T'], leave_one_out=True)
    d = out['leave_one_out'].set_index('omitted_unit')
    report = json.loads(json.dumps(d.attrs['audit'], allow_nan=False))
    assert report['support']['n_units'] == len(small)
    assert {r['sample_id'] for r in report['exclusions']} == set(samples.sample_id) - set(small.sample_id)
    assert set(d.index) == set(small.donor)
    assert d.loc['d0', 'status'] == 'insufficient_units'
    assert pd.isna(d.loc['d0', 'effect_without_unit'])
    assert pd.isna(d.loc['d0', 'direction_reversed'])
    assert d.loc['d6', 'status'] == 'ok'
    with pytest.raises(ValueError, match='at least 2'):
        abundance(cells[cells.obs['sample'] != 's00'].copy(), small.iloc[1:], leave_one_out=True)


@pytest.mark.parametrize('api, method', [(independent, 'deseq2'), (paired, 'edger_qlf')])
def test_pseudobulk_recomputes_with_same_backend_and_whole_donors(api, method):
    pb = api.fixture()
    pb.layers['counts'] = sparse.csr_matrix(pb.X)
    before = pb.copy()
    opts = dict(method=method, source='layer:counts')
    if method == 'edger_qlf':
        # The DESeq2 count filter must not constrain edgeR refits.
        opts['min_samples'] = pb.n_obs
    out = api.run(pb, leave_one_out=True, **opts)
    pd.testing.assert_frame_equal(out['result'], api.run(pb, **opts))
    d = out['leave_one_out']
    assert d.attrs['effect'] == 'log2_fold_change'
    report = json.loads(json.dumps(d.attrs['audit'], allow_nan=False))
    assert report['source'] == 'layer:counts' and report['parameters']['method'] == method
    assert len(d) == pb.obs.donor.nunique() * pb.n_vars
    rows = d[d.omitted_unit.eq('d0')]
    expected = api.run(pb[pb.obs.donor.ne('d0')].copy(), **opts)
    assert rows.feature_id.tolist() == pb.var_names.tolist()
    np.testing.assert_allclose(rows.effect_without_unit, expected.log2_fold_change, equal_nan=True)
    np.testing.assert_allclose(rows.effect_change, expected.log2_fold_change.to_numpy()
                               - out['result'].log2_fold_change.to_numpy(), equal_nan=True)
    assert rows.status.iloc[0] == 'filtered'
    assert pd.isna(rows.direction_reversed.iloc[0])
    assert rows.n_units_remaining.eq(pb.obs.donor.nunique() - 1).all()
    from anndata.tests.helpers import assert_equal
    assert_equal(pb, before)


def test_complete_pair_minimum_is_enforced_after_deletion(monkeypatch):
    pb = paired.fixture()[[0, 1, 4, 5]].copy()
    calls = []

    def backend(counts, x, vector, alpha, cooks_two_group_heuristic):
        calls.append(x.shape)
        return {k: np.ones(counts.shape[1]) for k in paired.STATS}, {}

    monkeypatch.setattr('sctidy.stats.differential_expression._fit_deseq2', backend)
    out = paired.run(pb, leave_one_out=True)
    assert calls == [(4, 3)]
    assert out['leave_one_out'].status.eq('insufficient_units').all()
    assert out['leave_one_out'].direction_reversed.isna().all()


@pytest.mark.parametrize('storage', [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_marker_equal_unit_weight_reversal_and_ineligible_support(storage):
    # The eligible donor differences are 1, -1/4 and -1/4. d has no background.
    values = np.array([1] * 4 + [0] * 4 + ([0] * 4 + [1, 0, 0, 0]) * 2 + [1] * 4)
    obs = pd.DataFrame({'donor': list('a' * 8 + 'b' * 8 + 'c' * 8 + 'd' * 4),
                        'kind': list('TTTTBBBB' * 3 + 'TTTT')}, index=[f'c{i}' for i in range(28)])
    a = ad.AnnData(storage(np.column_stack([values, np.ones(28)])), obs=obs)
    markers = pd.DataFrame({'cluster': ['T', 'T', 'T'], 'gene_id': ['0', '1', '0']})
    opts = dict(source='X', groupby='kind', sample_column='donor', markers=markers)
    out = summarize_marker_consistency(a, leave_one_out=True, **opts)
    plain = summarize_marker_consistency(a, **opts)
    assert list(plain) == ['detail', 'summary']
    for key in plain:
        pd.testing.assert_frame_equal(out[key], plain[key])
    d = out['leave_one_out']
    first = d[d.gene_id.eq('0')].set_index('omitted_unit')
    report = json.loads(json.dumps(d.attrs['audit'], allow_nan=False))
    assert report['support']['ineligible_unit_pairs'] == 2 and report['n_reversals'] == 1
    np.testing.assert_allclose(first.full_effect, 1/6)
    np.testing.assert_allclose(first.effect_without_unit, [-.25, .375, .375, 1/6])
    assert first.direction_reversed.tolist() == [True, False, False, False]
    assert first.n_eligible_remaining.tolist() == [2, 2, 2, 3]
    assert not d[d.gene_id.eq('1')].direction_reversed.any()
    none = summarize_marker_consistency(a, min_cells=9, leave_one_out=True, **opts)['leave_one_out']
    assert none.status.eq('no_eligible_units').all()
    assert none.direction_reversed.isna().all()


def test_abundance_reports_unit_leverage_only_for_affected_deletions():
    a, samples = fixture()
    samples['batch'] = ['rare', 'rare'] + ['common'] * 10
    d = abundance(a, samples, groups=['T'], categorical_covariates=['batch'],
                  leave_one_out=True)['leave_one_out']
    assert d.status.tolist() == ['unit_leverage'] * 2 + ['ok'] * 10
    assert d.direction_reversed.isna().tolist() == [True] * 2 + [False] * 10


def test_pseudobulk_design_failure_and_backend_error(monkeypatch):
    pb = independent.fixture()
    pb.obs['age'] = [1, 0, 0, 0, 0, 0, 0, 0]

    def backend(counts, x, vector, alpha, cooks_two_group_heuristic):
        return {k: np.ones(counts.shape[1]) for k in independent.STATS}, {}

    target = 'sctidy.stats.differential_expression._fit_deseq2'
    monkeypatch.setattr(target, backend)
    d = independent.run(pb, numeric_covariates=['age'], leave_one_out=True)['leave_one_out']
    assert d.loc[d.omitted_unit.eq('d0'), 'status'].eq('rank_deficient').all()
    assert d.loc[d.omitted_unit.ne('d0'), 'status'].isin(['ok', 'filtered']).all()

    def fails_on_refit(counts, *args, **kwargs):
        if counts.shape[0] < pb.n_obs:
            raise ValueError('backend error')
        return backend(counts, *args, **kwargs)

    monkeypatch.setattr(target, fails_on_refit)
    with pytest.raises(ValueError, match='backend error'):
        independent.run(pb, leave_one_out=True)


def test_pseudobulk_filtering_recomputed_after_deletion(monkeypatch):
    pb = independent.fixture()[:, :2].copy()
    pb.X[:] = 1
    pb.X[:2, 1] = 10

    def backend(counts, x, vector, alpha, cooks_two_group_heuristic):
        return {k: np.ones(counts.shape[1]) for k in independent.STATS}, {}

    monkeypatch.setattr('sctidy.stats.differential_expression._fit_deseq2', backend)
    d = independent.run(pb, leave_one_out=True)['leave_one_out']
    assert d.loc[d.omitted_unit.isin(['d0', 'd1']), 'status'].eq('all_filtered').all()
    assert d.loc[d.status.eq('all_filtered'), 'direction_reversed'].isna().all()
    assert d.status.eq('ok').sum() == 6


def test_leave_one_out_flag_and_input_errors():
    a, samples = fixture()
    with pytest.raises(ValueError, match='leave_one_out'):
        abundance(a, samples, leave_one_out=1)
    with pytest.raises(ValueError, match='max_values'):
        independent.run(independent.fixture(), max_values=10, leave_one_out=True)
