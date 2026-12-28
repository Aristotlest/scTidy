"""Stratified composition selection and condition comparison (synthetic data only)."""
import copy

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.core.tidy_object import sctidy_object
from sctidy.trajectory.pseudotime_composition import (
    apply_pseudotime_composition_bins,
    compare_pseudotime_composition_conditions,
    select_pseudotime_composition_bins,
    stratify_pseudotime_composition_bins,
)


def _branch_frame():
    """Two branches with opposite cell-type transitions along pseudotime."""
    rows = []
    patterns = {
        'b1': [('A', 12), ('A', 10), ('B', 10), ('B', 12)],
        'b2': [('B', 12), ('B', 10), ('A', 10), ('A', 12)],
    }
    for branch, blocks in patterns.items():
        for seed, (label, n) in enumerate(blocks):
            for _ in range(n):
                rows.append((float(seed), label, branch))
    frame = pd.DataFrame(rows, columns=['pt', 'celltype', 'branch'],
                         index=[f'c{j:04d}' for j in range(len(rows))])
    frame['sample'] = [f's{j % 4}' for j in range(len(frame))]
    return frame


def _condition_frame(identical=False):
    """Two branches, two conditions, three samples per condition (samples shared by branches)."""
    samples = [('s1', 'ctrl'), ('s2', 'ctrl'), ('s3', 'ctrl'), ('s4', 'treat'), ('s5', 'treat'),
               ('s6', 'treat')]
    rows = []
    for branch in ('br1', 'br2'):
        for sample, condition in samples:
            for seed in range(4):
                if identical:
                    dominant = 'A' if seed < 2 else 'B'
                elif condition == 'ctrl':
                    dominant = 'A' if seed < 2 else 'B'
                else:
                    dominant = 'A' if seed < 3 else 'B'
                other = 'B' if dominant == 'A' else 'A'
                rows.extend((float(seed), dominant, condition, sample, branch) for _ in range(18))
                rows.extend((float(seed), other, condition, sample, branch) for _ in range(2))
    frame = pd.DataFrame(rows, columns=['pt', 'celltype', 'condition', 'sample', 'branch'],
                         index=[f'c{j:05d}' for j in range(len(rows))])
    return frame


def _stratify(frame=None, **kwargs):
    options = dict(pseudotime_column='pt', groupby='celltype', strata_columns=['branch'],
                   sample_column='sample', bin_candidates=[4], min_cells_candidates=[1])
    options.update(kwargs)
    return stratify_pseudotime_composition_bins(_branch_frame() if frame is None else frame,
                                                 **options)


def _compare(frame=None, **kwargs):
    options = dict(pseudotime_column='pt', groupby='celltype', condition_column='condition',
                   sample_column='sample', branch_column='branch', bin_candidates=[4],
                   min_cells_candidates=[1], n_permutations=100, random_seed=3)
    if 'binning' in kwargs:
        options.pop('bin_candidates')
        options.pop('min_cells_candidates')
    options.update(kwargs)
    return compare_pseudotime_composition_conditions(_condition_frame() if frame is None else frame,
                                                     **options)


class TestStratify:
    def test_matches_per_stratum_selector_and_combines_tables(self):
        frame = _branch_frame()
        result = _stratify(frame)
        assert list(result['strata']['stratum_id']) == [1, 2]
        assert list(result['strata']['branch']) == ['b1', 'b2']
        assert list(result['strata']['recommendation_available']) == [True, True]
        for sid, branch in zip((1, 2), ('b1', 'b2')):
            expected = select_pseudotime_composition_bins(
                frame[frame.branch == branch], pseudotime_column='pt', groupby='celltype',
                sample_column='sample', bin_candidates=[4], min_cells_candidates=[1])
            got = result['results'][sid]
            pd.testing.assert_frame_equal(got['bin_table'], expected['bin_table'])
            pd.testing.assert_frame_equal(got['boundary_table'], expected['boundary_table'])
            pd.testing.assert_frame_equal(got['composition_table'], expected['composition_table'])
            assert result['binning'][sid]['cuts_after_initial_bin'] == \
                expected['binning']['cuts_after_initial_bin']
        assert list(result['bin_table'].columns[:2]) == ['stratum_id', 'branch']
        assert list(result['boundary_table'].columns[:2]) == ['stratum_id', 'branch']
        assert set(result['bin_table']['branch']) == {'b1', 'b2'}
        assert list(result['boundary_table']['stratum_id']) == [1, 2]
        assert list(result['cell_groups']['cell_id']) == list(frame.index)
        assert set(result['cell_groups']['composition_stratum_id'].dropna()) == {1, 2}
        assert result['diagnostics']['n_strata'] == 2
        assert result['diagnostics']['missing_stratum_label_count'] == 0
        assert result['configuration']['strata_columns'] == ['branch']

    def test_multi_column_strata_and_missing_labels(self):
        frame = _branch_frame()
        frame['condition'] = 'c1'
        frame.loc[frame.index[:70], 'condition'] = 'c2'
        frame.loc[frame.index[0], 'condition'] = None
        result = _stratify(frame, strata_columns=['branch', 'condition'])
        assert list(result['strata'].columns[:3]) == ['stratum_id', 'branch', 'condition']
        assert len(result['strata']) == 3
        labels = [tuple(row[1:3]) for row in
                  result['strata'].itertuples(index=False, name=None)]
        assert labels == sorted(labels) == [('b1', 'c2'), ('b2', 'c1'), ('b2', 'c2')]
        assert result['diagnostics']['missing_stratum_label_count'] == 1
        assert result['strata']['n_cells'].sum() == len(frame) - 1
        first = result['cell_groups'].iloc[0]
        assert pd.isna(first['composition_stratum_id'])
        assert pd.isna(first['composition_bin'])
        assert result['cell_groups']['composition_bin'].notna().sum() == \
            int(result['strata']['n_usable_cells'].sum())

    def test_stratum_without_usable_cells(self):
        frame = _branch_frame()
        frame['branch'] = frame['branch'].astype(object)
        frame.loc[frame.index[0], 'branch'] = 'b3'
        frame.loc[frame.index[0], 'pt'] = np.nan
        result = _stratify(frame)
        row = result['strata'].set_index('branch').loc['b3']
        assert row['status'] == 'no_usable_cells'
        assert not row['recommendation_available']
        assert result['results'][int(row['stratum_id'])] is None
        assert result['binning'][int(row['stratum_id'])] is None

    def test_stratum_binning_replays(self):
        frame = _branch_frame()
        result = _stratify(frame)
        subset = frame[frame.branch == 'b1']
        replayed = apply_pseudotime_composition_bins(
            subset, binning=result['binning'][1], pseudotime_column='pt', groupby='celltype',
            sample_column='sample')
        pd.testing.assert_frame_equal(replayed['bin_table'], result['results'][1]['bin_table'])
        pd.testing.assert_frame_equal(replayed['boundary_table'],
                                      result['results'][1]['boundary_table'])

    def test_anndata_object_and_method_forms_match(self):
        frame = _branch_frame()
        adata = ad.AnnData(np.zeros((len(frame), 2)), obs=frame.copy())
        expected = _stratify(frame)
        from_adata = _stratify(adata)
        pd.testing.assert_frame_equal(expected['bin_table'], from_adata['bin_table'])
        obj = sctidy_object(adata)
        from_method = obj.stratify_pseudotime_composition_bins(
            pseudotime_column='pt', groupby='celltype', strata_columns=['branch'],
            sample_column='sample', bin_candidates=[4], min_cells_candidates=[1])
        pd.testing.assert_frame_equal(expected['bin_table'], from_method['bin_table'])
        pd.testing.assert_frame_equal(expected['boundary_table'], from_method['boundary_table'])

    def test_input_is_not_modified(self):
        frame = _branch_frame()
        before = copy.deepcopy(frame)
        _stratify(frame)
        pd.testing.assert_frame_equal(frame, before)

    @pytest.mark.parametrize('columns,error,match', [
        ('branch', ValueError, 'strata_columns must be a nonempty sequence'),
        ([], ValueError, 'strata_columns must be a nonempty sequence'),
        (['branch', 'branch'], ValueError, 'strata_columns must be a nonempty sequence'),
        (['missing'], ValueError, 'strata_columns must name existing metadata columns'),
        (['celltype'], ValueError, 'strata_columns cannot reuse'),
        (['sample'], ValueError, 'strata_columns cannot reuse'),
        (['pt'], ValueError, 'strata_columns cannot reuse'),
    ])
    def test_strata_column_validation(self, columns, error, match):
        with pytest.raises(error, match=match):
            _stratify(strata_columns=columns)

    def test_non_string_strata_and_empty_labels_raise(self):
        frame = _branch_frame()
        frame['code'] = np.arange(len(frame)) % 2
        with pytest.raises(TypeError, match='code must be string or categorical'):
            _stratify(frame, strata_columns=['code'])
        frame['blank'] = '  '
        with pytest.raises(ValueError, match='No cells have complete nonmissing string stratum labels'):
            _stratify(frame, strata_columns=['blank'])


class TestCompare:
    def test_condition_comparison_structure_and_statistic(self):
        frame = _condition_frame()
        result = _compare(frame, n_permutations=200)
        assert result['status'] == 'composition_compared'
        assert result['recommendation_available']
        assert list(result['strata']['branch']) == ['br1', 'br2']
        assert set(result['condition_test_table']['branch']) == {'br1', 'br2'}
        assert list(result['condition_test_table'].columns) == [
            'stratum_id', 'branch', 'bin', 'n_cells', 'n_samples', 'n_conditions', 'statistic',
            'p_value', 'q_value', 'n_permutations']
        tests = result['condition_test_table']
        assert (tests['n_permutations'] == 200).all()
        assert tests['statistic'].between(0, 1).all()
        assert ((tests['p_value'] > 0) & (tests['p_value'] <= 1)).all()
        assert (tests['q_value'] >= tests['p_value'] - 1e-12).all()
        assert (tests['p_value'] < 0.2).any()
        composition = result['condition_composition_table']
        for (sid, b), part in composition.groupby(['stratum_id', 'bin']):
            overall = part.drop_duplicates('group').set_index('group')['bin_proportion']
            expected = 0.5 * sum(
                np.abs(sub.set_index('group')['proportion'].reindex(overall.index) - overall).sum()
                for _, sub in part.groupby('condition'))
            got = tests[(tests.stratum_id == sid) & (tests.bin == b)]['statistic'].iloc[0]
            assert got == pytest.approx(expected)
        per_condition = composition.groupby(['stratum_id', 'bin', 'condition']).agg(
            total=('n_cells', 'sum'), expected=('condition_bin_n_cells', 'first'))
        assert (per_condition['total'] == per_condition['expected']).all()
        shift = result['condition_group_shift_table']
        assert np.allclose(shift['difference'].dropna(),
                           (shift['proportion'] - shift['overall_proportion']).dropna())
        assert list(result['cell_groups']['cell_id']) == list(frame.index)
        assert set(result['cell_groups']['composition_stratum_id'].dropna()) == {1, 2}
        assert result['diagnostics']['conditions'] == ['ctrl', 'treat']
        assert result['diagnostics']['n_samples'] == 6
        assert result['diagnostics']['test_available'] is True

    def test_identical_conditions_give_unit_pvalue(self):
        result = _compare(_condition_frame(identical=True), n_permutations=50)
        tests = result['condition_test_table']
        assert (tests['statistic'] == 0).all()
        assert (tests['p_value'] == 1).all()
        assert (tests['q_value'] == 1).all()

    def test_seed_reproducibility_and_caller_rng_untouched(self):
        frame = _condition_frame()
        np.random.seed(12345)
        before = np.random.get_state()[1].copy()
        first = _compare(frame, n_permutations=60, random_seed=7)
        after = np.random.get_state()[1]
        np.testing.assert_array_equal(before, after)
        second = _compare(frame, n_permutations=60, random_seed=7)
        pd.testing.assert_frame_equal(first['condition_test_table'],
                                      second['condition_test_table'])
        pd.testing.assert_frame_equal(first['condition_boundary_table'],
                                      second['condition_boundary_table'])

    def test_condition_breakpoints_and_segmentation(self):
        result = _compare()
        boundaries = result['condition_boundary_table']
        assert list(boundaries.columns) == [
            'stratum_id', 'branch', 'condition', 'boundary_id', 'breakpoint_pseudotime',
            'breakpoint_shift', 'pooled_breakpoint_pseudotime', 'before_pseudotime_max',
            'after_pseudotime_min', 'composition_total_variation']
        assert set(boundaries['condition']) <= {'ctrl', 'treat'}
        np.testing.assert_allclose(
            boundaries['breakpoint_shift'],
            boundaries['breakpoint_pseudotime'] - boundaries['pooled_breakpoint_pseudotime'])
        segmentation = result['condition_segmentation']
        assert list(segmentation.columns) == [
            'stratum_id', 'branch', 'condition', 'n_cells', 'n_usable_cells', 'status',
            'recommendation_available', 'selected_initial_bin_count', 'selected_final_segment_count',
            'min_cells_per_bin', 'score']
        assert len(segmentation) == 4
        assert segmentation['recommendation_available'].all()

    def test_without_branch_column(self):
        result = _compare(branch_column=None)
        assert len(result['strata']) == 1
        assert pd.isna(result['strata']['branch'].iloc[0])
        assert pd.isna(result['condition_test_table']['branch'].iloc[0])
        assert result['diagnostics']['n_branches'] == 0
        assert result['status'] == 'composition_compared'

    def test_binning_replay_matches_selection(self):
        frame = _condition_frame()
        selected = _compare(frame, branch_column=None, n_permutations=40)
        spec = selected['binning'][1]
        replayed = _compare(frame, branch_column=None, binning=spec, n_permutations=40)
        pd.testing.assert_frame_equal(selected['bin_table'], replayed['bin_table'])
        pd.testing.assert_frame_equal(selected['boundary_table'], replayed['boundary_table'])
        pd.testing.assert_frame_equal(selected['condition_test_table'],
                                      replayed['condition_test_table'])
        assert replayed['strata']['status'].tolist() == ['binning_replayed']
        stratified = _stratify(frame, strata_columns=['branch'])
        mapping = {'br1': stratified['binning'][1], 'br2': stratified['binning'][2]}
        replayed_branch = _compare(frame, binning=mapping, n_permutations=40)
        assert replayed_branch['strata']['status'].tolist() == ['binning_replayed'] * 2
        pd.testing.assert_frame_equal(stratified['bin_table'],
                                      replayed_branch['bin_table'])

    def test_no_usable_cells_and_no_recommendation(self):
        frame = _condition_frame()
        frame['pt'] = np.nan
        with pytest.raises(ValueError, match='No usable cells'):
            _compare(frame)
        frame = _condition_frame()
        frame['pt'] = 1.0
        result = _compare(frame)
        assert result['status'] == 'no_recommendation'
        assert not result['recommendation_available']
        assert result['condition_test_table'].empty
        assert list(result['condition_test_table'].columns)[0] == 'stratum_id'

    def test_validation_errors(self):
        frame = _condition_frame()
        with pytest.raises(ValueError, match='condition_column must name an existing metadata column'):
            _compare(frame, condition_column='missing')
        with pytest.raises(ValueError, match='condition_column must differ from pseudotime_column'):
            _compare(frame, condition_column='celltype')
        with pytest.raises(ValueError, match='branch_column must differ from condition_column'):
            _compare(frame, branch_column='condition')
        with pytest.raises(ValueError, match='sample_column must name an existing metadata column'):
            _compare(frame, sample_column='missing')
        # sample_column=None resolves the only recognised sample column ('sample')
        assert _compare(frame, sample_column=None)['status'] == _compare(frame)['status']
        with pytest.raises(ValueError, match='binning cannot be combined'):
            _compare(frame, binning={'version': 1}, bin_candidates=[4])
        with pytest.raises(ValueError, match='binning must be a single specification'):
            _compare(frame, branch_column=None, binning={'br1': None})
        with pytest.raises(ValueError, match='binning must map branch labels'):
            _compare(frame, binning={'version': 1})
        with pytest.raises(ValueError, match='unobserved branch labels'):
            _compare(frame, binning={'other': {}})
        with pytest.raises(ValueError, match='n_permutations must be a nonbool positive integer'):
            _compare(frame, n_permutations=0)
        with pytest.raises(ValueError, match='random_seed must be a nonnegative integer'):
            _compare(frame, random_seed=-1)

    def test_sample_missing_or_mixed_condition_raises(self):
        frame = _condition_frame()
        frame['sample'] = frame['sample'].astype(object)
        frame.loc[frame.index[0], 'sample'] = None
        with pytest.raises(ValueError, match='sample_column has missing labels for cells in analyzed strata'):
            _compare(frame)
        frame = _condition_frame()
        first = frame.index[frame['sample'] == 's1'][0]
        frame.loc[first, 'condition'] = 'treat'
        with pytest.raises(ValueError, match='each sample must map to a single condition'):
            _compare(frame)

    def test_object_method_and_input_untouched(self):
        frame = _condition_frame()
        before = copy.deepcopy(frame)
        expected = _compare(frame)
        pd.testing.assert_frame_equal(frame, before)
        adata = ad.AnnData(np.zeros((len(frame), 2)), obs=frame.copy())
        obj = sctidy_object(adata)
        got = obj.compare_pseudotime_composition_conditions(
            pseudotime_column='pt', groupby='celltype', condition_column='condition',
            sample_column='sample', branch_column='branch', bin_candidates=[4],
            min_cells_candidates=[1], n_permutations=100, random_seed=3)
        pd.testing.assert_frame_equal(expected['condition_test_table'],
                                      got['condition_test_table'])
        pd.testing.assert_frame_equal(expected['bin_table'], got['bin_table'])
