"""Contracts for tidy verbs on plain pandas tables (former ``tidy_table`` functions)."""
import unittest
import os
import subprocess
import sys
import textwrap
import numpy as np
import pandas as pd

from sctidy.core import verbs
from sctidy._utils.tidy_table import _duplicate_names, _library_rows, _rows_by_code


def test_row_groups_match_independent_masks_including_unused_levels():
    rng = np.random.default_rng(4)
    for n_groups in (1, 4, 5, 100):
        codes = rng.integers(n_groups, size=80, dtype=np.int32)
        groups = _rows_by_code(codes, n_groups)
        assert len(groups) == n_groups
        for i, rows in enumerate(groups):
            np.testing.assert_array_equal(rows, np.flatnonzero(codes == i))
    assert _rows_by_code(np.array([], dtype=int), 0) == []
    groups = _library_rows(np.array(['s4', 's2', 's4', 's0', 's1', 's3'], dtype=object))
    assert list(groups) == ['s4', 's2', 's0', 's1', 's3']
    np.testing.assert_array_equal(groups['s4'], [0, 2])
    assert _duplicate_names(['z', 'b', 'a', 'z', 'b', 'z']) == ['b', 'z']


class TidyTableTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({'x': pd.array([2, 1, 1, 0], dtype='Int64'),
                                   'cat': pd.Categorical(['b', 'a', None, 'b'],
                                                         categories=['a', 'b', 'unused']),
                                   'payload': [{'v': [i]} for i in range(4)]},
                                  index=[8, 7, 6, 5])

    def test_select_rename_filter_and_detachment(self):
        selected = verbs.select(self.frame, 'cat', 'payload')
        self.assertEqual(selected.index.tolist(), [8, 7, 6, 5])
        self.assertEqual(list(selected.cat.cat.categories), ['a', 'b', 'unused'])
        selected.iloc[0].payload['v'].append(99)
        self.assertEqual(self.frame.iloc[0].payload, {'v': [0]})
        renamed = verbs.rename(self.frame, {'x': 'value'})
        self.assertEqual(list(renamed.columns), ['value', 'cat', 'payload'])
        filtered = verbs.filter(self.frame, lambda t: t.x.ge(1).astype('boolean'))
        self.assertEqual(filtered.index.tolist(), [8, 7, 6])
        self.assertEqual(verbs.filter(self.frame, pd.Series([True, pd.NA, False, True],
                                                           index=self.frame.index, dtype='boolean')).index.tolist(), [8, 5])

    def test_mutate_order_alignment_and_array_rules(self):
        result = verbs.mutate(self.frame, twice=lambda t: t.x * 2,
                              flag=True, seq=np.array([1, 2, 3, 4]))
        self.assertEqual(result.twice.tolist(), [4, 2, 2, 0])
        self.assertEqual(result.flag.tolist(), [True] * 4)
        with self.assertRaisesRegex(ValueError, 'not aligned with the cells'):
            verbs.mutate(self.frame, bad=pd.Series([1, 2, 3, 4], index=list('abcd')))
        with self.assertRaises(ValueError):
            verbs.mutate(self.frame, bad=np.ones((2, 2)))

    def test_object_dtype_and_duplicate_index_are_preserved(self):
        frame = pd.DataFrame(
            {'values': pd.Series([1, None, 0], index=[4, 4, 9], dtype=object)},
            index=[4, 4, 9],
        )
        selected = verbs.select(frame, 'values')
        self.assertEqual(selected.index.tolist(), [4, 4, 9])
        self.assertEqual(selected['values'].dtype, object)
        self.assertEqual(selected['values'].tolist(), [1, None, 0])

    def test_mutate_object_array_deep_copies_nested_values(self):
        values = np.array([{'items': [1]}, {'items': [2]}], dtype=object)
        result = verbs.mutate(self.frame.iloc[:2], added=values)
        result.added.iloc[0]['items'].append(99)
        self.assertEqual(values[0], {'items': [1]})
        self.assertEqual(result.added.dtype, object)

    def test_mutate_preserves_extension_dtype_and_accepts_scalars(self):
        categories = pd.Categorical(['a', None, 'b', 'a'],
                                    categories=['b', 'a', 'unused'], ordered=True)
        nullable = pd.array([0, None, 2, 3], dtype='Int64')
        result = verbs.mutate(self.frame, categories=categories, nullable=nullable,
                              missing=None, timestamp=pd.Timestamp('2024-01-01'),
                              nat=pd.NaT)
        self.assertTrue(result.categories.dtype.ordered)
        self.assertEqual(list(result.categories.cat.categories), ['b', 'a', 'unused'])
        self.assertEqual(str(result.nullable.dtype), 'Int64')
        self.assertTrue(pd.isna(result.categories.iloc[1]))
        self.assertEqual(result.nullable.iloc[0], 0)
        self.assertTrue(result.missing.isna().all())
        self.assertEqual(result.timestamp.iloc[0], pd.Timestamp('2024-01-01'))
        self.assertTrue(result.nat.isna().all())

    def test_import_does_not_load_scientific_stack(self):
        code = textwrap.dedent('''
            import builtins
            original = builtins.__import__
            def blocked(name, *args, **kwargs):
                if name.split('.')[0] in {'anndata', 'scipy'}:
                    raise AssertionError('blocked import: ' + name)
                return original(name, *args, **kwargs)
            builtins.__import__ = blocked
            from sctidy._utils import tidy_table
            from sctidy.core import verbs
            import pandas as pd
            frame = pd.DataFrame({'x': [1, 2], 'y': [None, 'a']})
            assert verbs.select(frame, 'x').x.iloc[0] == 1
            assert verbs.filter(frame, 'y != "b"').index.tolist() == [1]
            assert verbs.filter(frame, frame.x.gt(1)).index.tolist() == [1]
            assert verbs.count(frame, 'y')['n'].tolist() == [1, 1]
            assert verbs.mutate(frame, z='x * 2').z.tolist() == [2, 4]
            assert verbs.rename(frame, {'x': 'w'}).columns.tolist() == ['w', 'y']
            assert verbs.distinct(frame, 'x').index.tolist() == [0, 1]
        ''')
        subprocess.run([sys.executable, '-c', code], check=True,
                       env={**os.environ, 'PYTHONPATH': os.path.dirname(os.path.dirname(__file__))})

    def test_removed_table_functions(self):
        from sctidy._utils import tidy_table
        self.assertFalse(hasattr(tidy_table, 'select_columns'))
        self.assertFalse(hasattr(tidy_table, 'filter_rows'))
        for name in ('rename_columns', 'mutate_columns', 'arrange_rows', 'distinct_rows'):
            self.assertFalse(hasattr(tidy_table, name), name)

    def test_stable_arrange_distinct_and_na(self):
        sorted_frame = verbs.arrange(self.frame, 'cat', na_position='last')
        self.assertEqual(sorted_frame.index.tolist(), [7, 8, 5, 6])
        self.assertEqual(verbs.arrange(self.frame, 'cat', na_position='first').index.tolist(),
                         [6, 7, 8, 5])
        self.assertEqual(verbs.arrange(self.frame, verbs.desc('cat')).index.tolist(), [8, 5, 7, 6])
        self.assertEqual(verbs.distinct(self.frame, 'cat').index.tolist(), [8, 7, 6])
        self.assertEqual(verbs.distinct(self.frame, 'cat', keep='last').index.tolist(), [7, 6, 5])
        self.assertEqual(verbs.distinct(self.frame, 'cat', keep=False).index.tolist(), [7, 6])
        self.assertEqual(list(verbs.distinct(self.frame, 'cat').columns), ['x', 'cat', 'payload'])
        kept = verbs.distinct(self.frame, 'cat')
        kept.payload.iloc[0]['v'].append(99)
        self.assertEqual(self.frame.payload.iloc[0], {'v': [0]})

    def test_validation_and_input_unchanged(self):
        before = self.frame.copy(deep=True)
        for operation in [lambda: verbs.select(self.frame),
                          lambda: verbs.select(self.frame, 'missing'),
                          lambda: verbs.rename(self.frame, {'x': 'cat'}),
                          lambda: verbs.rename(self.frame, {'missing': 'y'}),
                          lambda: verbs.filter(self.frame, pd.Series([True] * 4)),
                          lambda: verbs.arrange(self.frame, 'missing'),
                          lambda: verbs.arrange(self.frame, 'x', na_position='middle'),
                          lambda: verbs.distinct(self.frame, 'missing'),
                          lambda: verbs.distinct(self.frame, 'cat', keep='none')]:
            with self.assertRaises((TypeError, ValueError, KeyError)):
                operation()
        pd.testing.assert_frame_equal(self.frame, before)


if __name__ == '__main__':
    unittest.main()
