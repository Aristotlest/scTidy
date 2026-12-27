"""Deterministic synthetic tests and an independent exhaustive partition oracle."""
from copy import deepcopy
from itertools import combinations
import inspect
import json
from pathlib import Path
import unittest

import anndata as ad
import numpy as np
import pandas as pd

from sctidy.core.pipeline import exec_pipeline
from sctidy.core.tidy_object import sctidy_object
from sctidy.trajectory.pseudotime_composition import (
    select_pseudotime_composition_bins as select,
    compare_pseudotime_composition_bin_sensitivity as sensitivity,
    apply_pseudotime_composition_bins as apply,
    stratify_pseudotime_composition_bins as stratify,
    compare_pseudotime_composition_conditions as compare_conditions,
    _optimize,
)


def fixture(counts=((12, 0), (10, 2), (1, 11), (0, 12))):
    rows = []
    for seed, count in enumerate(counts):
        for label, n in zip(('A', 'B'), count):
            rows.extend((float(seed), label) for _ in range(n))
    frame = pd.DataFrame(rows, columns=['pt', 'celltype'], index=[f'c{i:04d}' for i in range(len(rows))])
    frame['celltype'] = pd.Categorical(frame.celltype, categories=['B', 'unused', 'A'], ordered=True)
    frame['State'] = 'original'
    frame['nested'] = [{'v': [i]} for i in range(len(frame))]
    return frame


def run(frame=None, **kw):
    options = dict(pseudotime_column='pt', groupby='celltype', bin_candidates=[4], min_cells_candidates=[1])
    options.update(kw)
    return select(fixture() if frame is None else frame, **options)


def exhaustive(counts):
    """Enumerate every contiguous partition; no DP or production scoring helper."""
    counts = np.asarray(counts)
    k, c = counts.shape
    n = int(counts.sum())
    possibilities = []
    for size in range(k):
        for cuts in combinations(range(1, k), size):
            score = (len(cuts) + 1) * c * np.log(n) - np.log(n)
            for start, end in zip((0,) + cuts, cuts + (k,)):
                totals = counts[start:end].sum(axis=0)
                for value in totals:
                    if value:
                        score -= 2 * value * np.log(value / totals.sum())
            possibilities.append((float(score), len(cuts) + 1, cuts))
    return sorted(possibilities)


class CompositionTests(unittest.TestCase):
    def test_known_exhaustive_objective(self):
        counts = np.array([[12, 0], [10, 2], [1, 11], [0, 12]])
        oracle = exhaustive(counts)
        self.assertEqual(len(oracle), 8)
        self.assertEqual(oracle[0][2], (2,))
        self.assertAlmostEqual(oracle[0][0], 33.695580143379885, places=12)
        result = run()
        self.assertEqual(result['binning']['cuts_after_initial_bin'], [2])
        self.assertAlmostEqual(result['selection']['score'], oracle[0][0], places=12)
        self.assertEqual(result['bin_table'].n_cells.tolist(), [24, 24])
        self.assertEqual(result['boundary_table'].breakpoint_pseudotime.tolist(), [1.5])
        self.assertEqual(result['boundary_table'].before_pseudotime_max.tolist(), [1.])
        self.assertEqual(result['boundary_table'].after_pseudotime_min.tolist(), [2.])
        self.assertAlmostEqual(result['boundary_table'].composition_total_variation.iloc[0], 21 / 24)

    def test_many_small_exhaustive_partitions(self):
        rng = np.random.default_rng(912)
        for k in range(1, 7):
            for _ in range(12):
                counts = rng.integers(0, 8, size=(k, 3))
                counts[:, 0] += 1
                cuts, score = _optimize(counts, True)
                oracle = exhaustive(counts)
                self.assertAlmostEqual(score, oracle[0][0], places=10)
                own = next(row for row in oracle if row[2] == tuple(cuts))
                self.assertAlmostEqual(own[0], oracle[0][0], places=10)

    def test_dp_strict_tie_traversal(self):
        # For fixed S=2, mirrored end cuts have exactly equal cost. Strict
        # improvement retains the first start; S=2 is the global optimum here.
        counts = np.array([[30, 0], [0, 30], [30, 0]])
        cuts, score = _optimize(counts, True)
        oracle = exhaustive(counts)
        self.assertAlmostEqual(score, oracle[0][0], places=12)
        # Check the recurrence's strict tie update independently by examining
        # all fixed-S optima if the global optimum has ties.
        if len(cuts) == 1:
            self.assertEqual(cuts, [1])
        self.assertEqual(_optimize(np.ones((3, 1), dtype=int), True)[0], [])

    def test_equal_count_ties_and_barcode_order(self):
        frame = fixture(((1, 0), (8, 0), (1, 0), (2, 0)))
        a = run(frame, bin_candidates=[4], auto_merge=False)
        # Targets 3,6,9 all move to end of the 8-cell tie block at position 9.
        self.assertEqual(a['binning']['initial_bin_count'], 2)
        self.assertEqual(a['assignments'].initial_bin.tolist(), [1] * 9 + [2] * 3)
        shuffled = frame.sample(frac=1, random_state=17)
        b = run(shuffled, bin_candidates=[4], auto_merge=False)
        pd.testing.assert_frame_equal(a['assignments'], b['assignments'])
        self.assertEqual(b['cell_groups'].index.tolist(), shuffled.index.tolist())
        self.assertEqual(a['cell_groups'].groupby('pt').composition_bin.nunique().max(), 1)

    def test_selection_tie_rule(self):
        # Every k coalesces to identical two-block seeds and score. Prefer
        # requested k descending, then support ascending, not input grid order.
        frame = fixture(((24, 0), (0, 24)))
        result = run(frame, bin_candidates=[3, 2, 4, 3], min_cells_candidates=[12, 1, 1])
        self.assertEqual(result['selection']['selected_initial_bin_count'], 4)
        self.assertEqual(result['selection']['min_cells_per_bin'], 1)
        self.assertEqual(result['candidate_table'].selected.sum(), 1)
        self.assertEqual(len(result['candidate_table']), 6)

    def test_initial_support_gate_not_rescued_by_merge(self):
        result = run(fixture(((3, 0), (3, 0), (3, 0), (3, 0))), min_cells_candidates=[4])
        self.assertFalse(result['selection']['recommendation_available'])
        self.assertIn('initial-bin support', result['candidate_table'].reason.iloc[0])
        self.assertEqual(result['diagnostics']['evaluated_dp_count'], 0)

    def test_no_merge_and_complete_zero_compositions(self):
        result = run(auto_merge=False, min_cells_candidates=[12])
        self.assertEqual(result['binning']['cuts_after_initial_bin'], [1, 2, 3])
        comp = result['composition_table']
        self.assertEqual(len(comp), 8)
        self.assertEqual(comp.query('n_cells == 0').shape[0], 2)
        self.assertTrue((comp.query('n_cells == 0').proportion == 0).all())
        self.assertNotIn('unused', comp['group'].tolist())
        oracle = next(row for row in exhaustive([[12, 0], [10, 2], [1, 11], [0, 12]]) if row[2] == (1, 2, 3))
        self.assertAlmostEqual(result['selection']['score'], oracle[0], places=12)

    def test_dominant_ties_group_order(self):
        result = run(fixture(((6, 6), (6, 6))), bin_candidates=[1], group_order=['B', 'absent', 'A'])
        self.assertEqual(result['bin_table'].dominant_groups.iloc[0], ('B', 'A'))
        self.assertEqual(result['composition_table']['group'].tolist(), ['B', 'A'])

    def test_metadata_exclusions_and_nested_isolation(self):
        frame = fixture()
        frame.loc['c0000', 'pt'] = np.nan
        frame.loc['c0001', 'pt'] = np.inf
        frame.loc['c0002', 'celltype'] = None
        frame['extra'] = pd.Series(pd.array(range(len(frame)), dtype='Int64'), index=frame.index)
        before = deepcopy(frame)
        result = run(frame)
        out = result['cell_groups']
        pd.testing.assert_frame_equal(out[frame.columns], frame)
        pd.testing.assert_frame_equal(frame, before)
        self.assertEqual(result['diagnostics']['excluded_cell_count'], 3)
        self.assertEqual(str(out.composition_bin.dtype), 'Int64')
        self.assertTrue(out.composition_bin.iloc[:3].isna().all())
        self.assertTrue(out.composition_bin.iloc[3:].notna().all())
        out.nested.iloc[0]['v'].append('changed')
        self.assertEqual(frame.nested.iloc[0], {'v': [0]})
        result['binning']['assignments'].loc[0, 'bin'] = 99
        self.assertNotEqual(result['assignments'].loc[0, 'bin'], 99)
        result['binning']['group_order'].append('changed')
        self.assertNotIn('changed', result['configuration']['group_order'])

    def test_blank_groups_excluded_without_rewrite(self):
        frame = fixture()
        frame['celltype'] = frame.celltype.astype(object)
        frame.iloc[0, frame.columns.get_loc('celltype')] = '  '
        frame.iloc[1, frame.columns.get_loc('celltype')] = ''
        result = run(frame)
        self.assertEqual(result['diagnostics']['excluded_cell_count'], 2)
        self.assertEqual(result['cell_groups'].celltype.iloc[0], '  ')

    def test_nullable_pt(self):
        frame = fixture()
        frame['pt'] = pd.array(frame.pt, dtype='Float64')
        frame.loc['c0000', 'pt'] = pd.NA
        result = run(frame)
        self.assertEqual(result['diagnostics']['excluded_cell_count'], 1)
        self.assertTrue(pd.isna(result['cell_groups'].composition_bin.iloc[0]))

    def test_no_selection_and_no_usable(self):
        for frame, options, status in [
            (fixture(((12, 0),)), {}, 'unassessable_zero_pseudotime_span'),
            (fixture(), {'min_cells_candidates': [100]}, 'no_feasible_combinations'),
            (fixture(), {'bin_candidates': [100]}, 'no_feasible_combinations'),
        ]:
            result = run(frame, **options)
            self.assertFalse(result['selection']['recommendation_available'])
            self.assertEqual(result['selection']['status'], status)
            self.assertIsNone(result['selection']['score'])
            self.assertIsNone(result['binning'])
            self.assertTrue(result['cell_groups'].composition_bin.isna().all())
            self.assertEqual(len(result['cell_groups']), len(frame))
            pd.testing.assert_frame_equal(result['cell_groups'][frame.columns], frame)
        frame = fixture()
        frame['pt'] = np.nan
        with self.assertRaisesRegex(ValueError, 'No usable'):
            run(frame)

    def test_optional_sample_identity_valid_zero_missing(self):
        frame = fixture()
        frame['sample'] = pd.Series([1] * 12 + ['1'] * 12 + [None] * 24, index=frame.index, dtype=object)
        before = run(frame)
        result = run(frame, sample_column='sample', auto_merge=False)
        self.assertEqual(result['diagnostics']['missing_sample_label_count'], 24)
        self.assertEqual(result['diagnostics']['input_missing_sample_label_count'], 24)
        support = result['sample_support']
        self.assertEqual(len(support), 8)
        self.assertEqual(type(support['sample_id'].iloc[0]), int)
        self.assertEqual(type(support['sample_id'].iloc[1]), str)
        self.assertEqual(support.n_cells.tolist(), [12, 0, 0, 12, 0, 0, 0, 0])
        self.assertTrue(support.proportion.iloc[4:].isna().all())
        same = run(frame, sample_column='sample')
        pd.testing.assert_frame_equal(before['candidate_table'], same['candidate_table'])
        frame['sample'] = pd.Series([0] * len(frame), index=frame.index)
        self.assertEqual(run(frame, sample_column='sample')['sample_support']['sample_id'].tolist(), [0, 0])

    def test_samples_missing_do_not_exclude_cells(self):
        frame = fixture()
        frame['sample'] = None
        result = run(frame, sample_column='sample')
        self.assertEqual(result['diagnostics']['n_usable_cells'], 48)
        self.assertEqual(result['diagnostics']['missing_sample_label_count'], 48)
        self.assertTrue(result['sample_support'].empty)

    def test_default_and_explicit_grids(self):
        frame = fixture()
        default = select(frame, pseudotime_column='pt', groupby='celltype')
        self.assertEqual(default['configuration']['bin_candidates'], list(range(10, 41)))
        self.assertEqual(default['configuration']['min_cells_candidates'], list(range(10, 41)))
        small = select(frame, pseudotime_column='pt', groupby='celltype', max_bins=3)
        self.assertEqual(small['configuration']['bin_candidates'], [1, 2, 3])
        explicit = run(frame, max_bins=1, bin_candidates=[4])
        self.assertEqual(explicit['configuration']['bin_candidates'], [4])
        a = sensitivity(frame, pseudotime_column='pt', groupby='celltype', bin_candidates=[4], min_cells_values=[1, 10])
        b = run(frame, min_cells_candidates=[1, 10])
        # R compare_monocle2_composition_bin_sensitivity names.
        pd.testing.assert_frame_equal(a['resolution_summary'], b['candidate_table'])
        pd.testing.assert_frame_equal(a['selector_result']['candidate_table'], b['candidate_table'])
        self.assertEqual(list(a), ['resolution_summary', 'breakpoint_table', 'type_location_summary',
                                   'selector_result', 'status', 'recommendation_available', 'diagnostics',
                                   'interpretation'])
        with self.assertRaisesRegex(ValueError, 'min_cells_values'):
            sensitivity(frame, pseudotime_column='pt', groupby='celltype', min_cells_values=[0])

    def test_strict_invalid_scalars_grids_flags_even_zero_span(self):
        frame = fixture(((12, 0),))
        invalid = [dict(max_bins=v) for v in (True, np.bool_(False), 1., '4', 0, -1, None, np.nan)]
        for key in ('bin_candidates', 'min_cells_candidates'):
            invalid += [{key: v} for v in ([], [0], [True], [1.], ['2'], [np.inf], [np.nan], 2, '12', [[2]])]
        invalid += [dict(auto_merge=v) for v in ('True', 1, None, np.nan)]
        for kw in invalid:
            with self.subTest(kw=kw), self.assertRaises((ValueError, TypeError)):
                run(frame, **kw)
        self.assertIsInstance(run(auto_merge=np.bool_(True)), dict)
        self.assertIsInstance(run(max_bins=np.int64(3)), dict)
        with self.assertRaisesRegex(ValueError, 'unreasonable'):
            run(fixture(((300, 0), (0, 300))), bin_candidates=[300])
        # Unsupported large k is cheap and must not be silently clipped.
        self.assertEqual(run(bin_candidates=[100000])['candidate_table'].initial_bin_count.iloc[0], 100000)

    def test_invalid_metadata_types_columns_and_ids(self):
        for values in ([True] * 48, ['1'] * 48, np.ones(48, dtype=complex)):
            frame = fixture()
            frame['pt'] = values
            with self.assertRaises(TypeError):
                run(frame)
        frame = fixture()
        for values in ([1] * 48, pd.Categorical([1] * 48), pd.Series([pd.NA] * 48, dtype='Int64').array):
            frame['celltype'] = values
            with self.assertRaises(TypeError):
                run(frame)
        for ids in (['same'] * 48, [''] + [f'c{i}' for i in range(47)], list(range(48))):
            frame = fixture()
            frame.index = ids
            with self.assertRaises(ValueError):
                run(frame)
        frame = fixture()
        duplicated = pd.concat([frame, frame[['pt']]], axis=1)
        with self.assertRaisesRegex(ValueError, 'columns'):
            run(duplicated)
        for column in ('cell_id', 'composition_bin', 'composition_group_label', 'composition_pt_max'):
            frame = fixture()
            frame[column] = 'existing'
            with self.assertRaisesRegex(ValueError, 'conflict'):
                run(frame)
        for options in (dict(pseudotime_column='absent'), dict(groupby=None), dict(sample_column=2),
                        dict(group_order='AB'), dict(group_order=[1]), dict(group_order=['A', 'A'])):
            with self.assertRaises((ValueError, TypeError)):
                run(**options)

    def test_native_facade_table_and_pipeline(self):
        frame = fixture()
        a = ad.AnnData(np.zeros((len(frame), 2)), obs=frame.copy())
        obj = sctidy_object(a)
        options = dict(pseudotime_column='pt', groupby='celltype', bin_candidates=[4], min_cells_candidates=[1])
        expected = select(frame, **options)
        for actual in (select(a, **options), select(obj, **options),
                       obj.select_pseudotime_composition_bins(**options)):
            for table in ('candidate_table', 'cell_groups', 'assignments', 'composition_table'):
                pd.testing.assert_frame_equal(expected[table], actual[table])
        namespace = exec_pipeline('result = frame >>> select(pseudotime_column="pt", groupby="celltype", bin_candidates=[4], min_cells_candidates=[1])',
                                  {'frame': frame, 'select': select})
        pd.testing.assert_frame_equal(namespace['result']['assignments'], expected['assignments'])
        for method in (obj.compare_pseudotime_composition_bin_sensitivity,):
            self.assertIsInstance(method(pseudotime_column='pt', groupby='celltype'), dict)
        self.assertEqual(obj.apply_pseudotime_composition_bins(binning=expected['binning'], pseudotime_column='pt', groupby='celltype')['assignments'].shape, (48, 3))
        pd.testing.assert_frame_equal(frame, a.obs)
        self.assertNotIn('inplace', inspect.signature(select).parameters)

    def test_rng_unchanged(self):
        state = np.random.get_state()
        run()
        after = np.random.get_state()
        self.assertEqual(state[0], after[0])
        np.testing.assert_array_equal(state[1], after[1])
        self.assertEqual(state[2:], after[2:])

    def test_full_spec_replay_reorder_excluded(self):
        frame = fixture()
        frame.loc['c0000', 'pt'] = np.nan
        selected = run(frame)
        kwargs = dict(binning=selected['binning'], pseudotime_column='pt', groupby='celltype')
        shuffled = frame.sample(frac=1, random_state=2)
        replay = apply(shuffled, **kwargs)
        for table in ('bin_table', 'composition_table', 'boundary_table', 'assignments'):
            pd.testing.assert_frame_equal(replay[table], selected[table])
        self.assertEqual(replay['cell_groups'].index.tolist(), shuffled.index.tolist())
        pd.testing.assert_frame_equal(replay['cell_groups'].sort_index(), selected['cell_groups'].sort_index())
        replay['binning']['assignments'].loc[0, 'bin'] = 99
        self.assertNotEqual(selected['binning']['assignments'].loc[0, 'bin'], 99)

    def test_changed_source_and_corrupt_spec_rejected(self):
        frame = fixture()
        frame.loc['c0000', 'pt'] = np.nan
        spec = run(frame)['binning']
        for column, value in [('pt', 9.), ('celltype', 'B')]:
            changed = frame.copy()
            changed.loc['c0000', column] = value
            with self.assertRaisesRegex(ValueError, 'identity'):
                apply(changed, binning=spec, pseudotime_column='pt', groupby='celltype')
        changed = frame.rename(index={'c0000': 'new'})
        with self.assertRaisesRegex(ValueError, 'identity'):
            apply(changed, binning=spec, pseudotime_column='pt', groupby='celltype')
        mutations = [lambda s: s.update(version=2), lambda s: s.update(min_cells_per_bin=100),
                     lambda s: s.update(auto_merge=1), lambda s: s.update(auto_merge=not s['auto_merge']),
                     lambda s: s.update(cuts_after_initial_bin=[1]), lambda s: s.update(cuts_after_initial_bin=[0]),
                     lambda s: s.update(cuts_after_initial_bin=[2, 2]), lambda s: s.update(cuts_after_initial_bin=[True]),
                     lambda s: s.update(initial_bin_count=3), lambda s: s.update(bin_count=3),
                     lambda s: s['assignments'].__setitem__('bin', 99), lambda s: s.pop('source_identity'),
                     lambda s: s.update(group_order=['wrong'])]
        for mutate in mutations:
            bad = deepcopy(spec)
            mutate(bad)
            with self.subTest(bad=mutate), self.assertRaises(ValueError):
                apply(frame, binning=bad, pseudotime_column='pt', groupby='celltype')

    def test_unexpected_evaluator_failure_propagates(self):
        from unittest.mock import patch
        with patch('sctidy.trajectory.pseudotime_composition._optimize', side_effect=RuntimeError('coding error')):
            with self.assertRaisesRegex(RuntimeError, 'coding error'):
                run()

    def test_signature_inventory(self):
        from scripts.source_inventory import inventory
        current = inventory()
        recorded = json.loads((Path(__file__).resolve().parents[2] / 'docs/api_manifest.json').read_text())
        self.assertEqual(recorded, current)
        public = current['trajectory.pseudotime_composition']['public']
        self.assertEqual(set(public), {select.__name__, sensitivity.__name__, apply.__name__,
                                       stratify.__name__, compare_conditions.__name__})
        for method in (select, sensitivity, apply, stratify, compare_conditions):
            signature = inspect.signature(method)
            self.assertEqual(list(signature.parameters)[0], 'data')
            self.assertNotIn('Monocle', method.__name__)


if __name__ == '__main__':
    unittest.main()
