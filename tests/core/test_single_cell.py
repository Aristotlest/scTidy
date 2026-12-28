"""P1 contracts against synthetic AnnData and native pandas."""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
import warnings
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DEPENDENCIES = ('anndata', 'numpy', 'pandas', 'scipy')
AVAILABLE = all(importlib.util.find_spec(name) is not None for name in DEPENDENCIES)
if AVAILABLE:
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from sctidy.core import single_cell as st


def fixture():
    obs = pd.DataFrame({
        'sample': ['s1', 's1', 's2', 's2'],
        'cluster': ['0', '0', '1', '1'],
        'kind': pd.Categorical(['B', None, 'A', 'B'], categories=['Z', 'B', 'A'], ordered=False),
        'rank': pd.Categorical(['lo', 'hi', None, 'lo'], categories=['hi', 'lo', 'unused'], ordered=True),
        'nullable': pd.array([0, None, 2, 3], dtype='Int64'),
        'flag': pd.array([True, None, False, True], dtype='boolean'),
    }, index=['c1', 'c2', 'c3', 'c4'])
    var = pd.DataFrame({'symbol': ['DUP', 'DUP', 'THIRD']}, index=['g1', 'g2', 'g3'])
    counts = sparse.csr_matrix(np.arange(12).reshape(4, 3))
    a = ad.AnnData(counts.astype(float) * .5, obs=obs, var=var)
    a.layers['counts'] = counts.copy()
    a.obsm['X_umap'] = np.arange(8, dtype=float).reshape(4, 2)
    a.obsm['named'] = pd.DataFrame({'left': [1., 2., 3., 4.], 'right': [5., 6., 7., 8.]}, index=a.obs_names)
    a.obsp['connectivities'] = sparse.csr_matrix(np.arange(16).reshape(4, 4))
    a.varm['loadings'] = np.arange(6).reshape(3, 2)
    a.uns['old_results'] = {'note': 'not recomputed', 'values': np.array([1, 2])}
    a.raw = ad.AnnData(sparse.csr_matrix(np.arange(16).reshape(4, 4)),
                       obs=obs.copy(), var=pd.DataFrame(index=['g1', 'g2', 'g3', 'raw_extra']))
    return a


@unittest.skipUnless(AVAILABLE, 'P1 optional scientific dependencies are not installed')
class SingleCellTests(unittest.TestCase):
    def test_invert_expression_axes(self):
        from sctidy.core.tidy_object import sctidy_object
        a = self.a
        kw = dict(source='raw', order='request')
        for rows, cols in [(['c4', 'c2'], None), (None, ['g2']), (['c3'], ['g3', 'g1', 'g3']), ([], [])]:
            selection = dict(obs_ids=rows, feature_ids=cols, invert=np.bool_(True))
            expected = a.raw.to_adata()[~a.obs_names.isin(rows or []), ~a.raw.var_names.isin(cols or [])]
            for result in (st.get_expression(a, **kw, **selection),
                           sctidy_object(a).get_expression(**kw, **selection)):
                self.assertIsInstance(result, st.Expression)
                self.assertTrue(result.obs_ids.equals(expected.obs_names))
                self.assertTrue(result.feature_ids.equals(expected.var_names))
                self.assert_matrix(result.matrix, expected.X)
        result = st.get_expression(a, **kw, obs_ids=np.zeros(a.n_obs, bool),
                                   feature_ids=[False, True, False, True], invert=True)
        self.assertTrue(result.obs_ids.equals(a.obs_names))
        self.assertEqual(result.feature_ids.tolist(), ['g1', 'g3'])
        for rows in (a.obs_names, ['bad']):
            with self.assertRaises(ValueError):
                st.get_expression(a, **kw, obs_ids=rows, invert=True)

    def test_invert_fetch_and_boundaries(self):
        from sctidy.core.tidy_object import sctidy_object
        a = self.a
        kw = dict(source='raw', obs_columns=['sample'], embeddings=['X_umap'])
        excluded = ['g3', 'g1', 'g1']
        expected = st.fetch_data(a, **kw, feature_ids=['g2', 'raw_extra'])
        actual = st.fetch_data(a, **kw, feature_ids=excluded, invert=True, max_values=8)
        pd.testing.assert_frame_equal(actual, expected)
        pd.testing.assert_frame_equal(sctidy_object(a).fetch_data(
            **kw, feature_ids=excluded, invert=True), expected)
        with self.assertRaisesRegex(ValueError, 'max_values'):
            st.fetch_data(a, **kw, feature_ids=['g1'], invert=True, max_values=11)
        for fn in (st.get_expression, st.fetch_data):
            for ids in (None, a.var_names, ['unknown']):
                with self.assertRaises(ValueError):
                    fn(a, source='X', feature_ids=ids, invert=True)
            for invalid in (0, 1, 'true'):
                with self.assertRaises(TypeError):
                    fn(a, source='X', feature_ids=[], invert=invalid)
            default = fn(a, source='X', feature_ids=a.var_names)
            for result in (fn(a, source='X', feature_ids=a.var_names, invert=False),
                           fn(a, source='X', feature_ids=[], invert=True)):
                if fn is st.get_expression:
                    self.assert_matrix(result.matrix, default.matrix)
                else:
                    pd.testing.assert_frame_equal(result, default)

    def setUp(self):
        self.a = fixture()

    def assert_matrix(self, left, right):
        if sparse.issparse(left):
            left = left.toarray()
        if sparse.issparse(right):
            right = right.toarray()
        np.testing.assert_equal(left, right)

    def child(self, **kwargs):
        with self.assertWarnsRegex(UserWarning, 'require reassessment'):
            return st.subset_by_ids(self.a, **kwargs)

    def assert_unchanged(self, before):
        pd.testing.assert_frame_equal(self.a.obs, before.obs)
        pd.testing.assert_frame_equal(self.a.var, before.var)
        self.assert_matrix(self.a.X, before.X)
        self.assert_matrix(self.a.layers['counts'], before.layers['counts'])
        self.assert_matrix(self.a.obsp['connectivities'], before.obsp['connectivities'])
        np.testing.assert_equal(self.a.obsm['X_umap'], before.obsm['X_umap'])
        np.testing.assert_equal(self.a.uns['old_results']['values'], before.uns['old_results']['values'])
        self.assert_matrix(self.a.raw.X, before.raw.X)

    def test_all_setter_defaults_copy_and_explicit_inplace(self):
        import copy
        self.add_nested_metadata()
        self.a.uns['nested_copy_contract'] = {'values': [1]}
        table = pd.DataFrame({'obs_id': self.a.obs_names, 'new': range(self.a.n_obs)})
        child = self.a[:2].copy()
        child.obs['new'] = [1, 2]
        cases = [
            (st.set_metadata, (table,), {}, 'new'),
            (st.map_annotations, (), dict(groupby='cluster',
             mapping={'0': 'A', '1': 'B'}, column='annotation'), 'annotation'),
            (st.transfer_annotations, (child,), dict(columns=['new']), 'new'),
        ]
        from anndata.tests.helpers import assert_equal
        for func, args, kwargs, column in cases:
            with self.subTest(operation=func.__name__):
                before = copy.deepcopy(self.a)
                result = func(self.a, *args, **kwargs)
                self.assertIsNot(result, self.a)
                assert_equal(self.a, before)
                self.assertNotIn(column, self.a.obs)
                self.assertIn(column, result.obs)
                inplace = copy.deepcopy(self.a)
                self.assertIs(func(inplace, *args, inplace=True, **kwargs), inplace)
                pd.testing.assert_frame_equal(result.obs, inplace.obs)
                result.obs.at['c1', 'payload']['tags'].append('result')
                result.var.iloc[0]['payload']['tags'].append('result')
                result.raw.var.iloc[0]['payload']['tags'].append('result')
                result.obsm['nested'].iloc[0, 0]['tags'].append('result')
                result.uns['nested_copy_contract']['values'].append(2)
                result.X[0, 0] = 99
                assert_equal(self.a, before)

    def test_metadata_pandas_lossless_and_independent(self):
        frame = st.get_metadata(self.a)
        pd.testing.assert_frame_equal(frame.set_index('obs_id').rename_axis(None), self.a.obs)
        self.assertFalse(frame.kind.cat.ordered)
        self.assertTrue(frame['rank'].cat.ordered)
        self.assertEqual(str(frame.nullable.dtype), 'Int64')
        self.assertEqual(str(frame.flag.dtype), 'boolean')
        frame.loc[0, 'sample'] = 'edited'
        self.assertEqual(self.a.obs.loc['c1', 'sample'], 's1')

    def test_default_pandas_preserves_category_levels_and_order_contract(self):
        frame = st.get_metadata(self.a)
        self.assertIsInstance(frame, pd.DataFrame)
        back = frame
        self.assertEqual(list(back.kind.cat.categories), ['Z', 'B', 'A'])
        self.assertEqual(list(back['rank'].cat.categories), ['hi', 'lo', 'unused'])
        self.assertFalse(back.kind.cat.ordered)
        st.set_metadata(self.a, frame, columns=['kind', 'rank'], overwrite=True, inplace=True)
        self.assertFalse(self.a.obs.kind.cat.ordered)
        self.assertTrue(self.a.obs['rank'].cat.ordered)

    def test_transfer_then_pandas_string_na_regression(self):
        child = self.child(obs_ids=['c4', 'c2'])
        child.obs['fine'] = ['Fine2', None]
        st.transfer_annotations(self.a, child, columns=['fine'], inplace=True)
        series = st.get_metadata(self.a)['fine']
        self.assertEqual(series.iloc[1], 'Fine2')
        self.assertTrue(series.iloc[[0, 2, 3]].isna().all())
        self.assertTrue(pd.isna(series.iloc[0]))

    def test_string_missing_and_all_na_not_stringified(self):
        self.a.obs['objects'] = [np.nan, 'x', None, pd.NA]
        self.a.obs['strings'] = pd.array([pd.NA, 'x', None, np.nan], dtype='string')
        self.a.obs['empty_object'] = pd.Series([None, pd.NA, np.nan, None], index=self.a.obs_names, dtype=object)
        self.a.obs['empty_string'] = pd.array([None] * 4, dtype='string')
        result = st.get_metadata(self.a) 
        for name in ['objects', 'strings']:
            self.assertEqual(result[name].iloc[1], 'x')
            self.assertTrue(result[name].iloc[[0, 2, 3]].isna().all())
            pd.testing.assert_series_equal(result[name], self.a.obs[name].reset_index(drop=True))
        for name in ['empty_object', 'empty_string']:
            self.assertTrue(result[name].isna().all())

    def test_numeric_nan_null_and_valid_zero(self):
        self.a.obs['float'] = [0., np.nan, 2., 3.]
        # Explicit nullable Float64 storage distinguishes NaN payload from mask.
        self.a.obs['masked'] = pd.arrays.FloatingArray(
            np.array([0., np.nan, 2., 3.]), np.array([False, False, True, False]))
        result = st.get_metadata(self.a) 
        self.assertEqual(result['float'][0], 0)
        self.assertTrue(np.isnan(result['float'][1]))

        self.assertEqual(result['masked'][0], 0)
        self.assertTrue(np.isnan(result['masked'][1]))
        self.assertTrue(pd.isna(result['masked'].iloc[2]))

    def test_unrepresentable_mixed_types_and_categories_use_pandas(self):
        for values in [[1, 'x', None, 2], [{'a': 1}, 'x', None, None]]:
            self.a.obs['mixed'] = values
            pd.testing.assert_series_equal(st.get_metadata(self.a)['mixed'], self.a.obs.mixed.reset_index(drop=True))
            pd.testing.assert_series_equal(st.get_metadata(self.a)['mixed'],
                                           self.a.obs.mixed.reset_index(drop=True))
        self.a.obs.drop(columns='mixed', inplace=True)
        self.a.obs['mixed_cat'] = pd.Categorical([1, 'x', None, 1], categories=[1, 'x'])
        self.assertEqual(list(st.get_metadata(self.a).mixed_cat.cat.categories), [1, 'x'])
        self.assertEqual(list(st.get_metadata(self.a).mixed_cat.cat.categories), [1, 'x'])

    def test_feature_ids_not_duplicate_symbols(self):
        table = st.get_features(self.a)
        self.assertEqual(list(table.feature_id), ['g1', 'g2', 'g3'])
        self.assertEqual(list(table.symbol), ['DUP', 'DUP', 'THIRD'])
        with self.assertRaises(ValueError):
            st.get_expression(self.a, source='X', feature_ids=['DUP'])
        table.loc[0, 'symbol'] = 'edit'
        self.assertEqual(self.a.var.loc['g1', 'symbol'], 'DUP')

    def test_embedding_array_named_and_read_copy(self):
        table = st.get_embedding(self.a, 'X_umap')
        self.assertEqual(list(table.columns), ['obs_id', 'X_umap:1', 'X_umap:2'])
        named = st.get_embedding(self.a, 'named')
        self.assertEqual(list(named.columns), ['obs_id', 'left', 'right'])
        named.loc[0, 'left'] = -99
        self.assertEqual(self.a.obsm['named'].iloc[0, 0], 1.)
        with self.assertRaises(ValueError):
            st.get_embedding(self.a, 'guess')
        self.a.obsm['bad'] = sparse.csr_matrix(np.eye(4))
        with self.assertRaises(TypeError):
            st.get_embedding(self.a, 'bad')

    def test_expression_three_explicit_sources(self):
        for source, expected in [('X', self.a.X), ('layer:counts', self.a.layers['counts']), ('raw', self.a.raw.X)]:
            result = st.get_expression(self.a, source=source)
            self.assertIsInstance(result, st.Expression)
            self.assertTrue(sparse.issparse(result.matrix))
            self.assert_matrix(result.matrix, expected)
            result.matrix.data[:] = -10
            self.assertFalse(np.any(expected.data == -10))
        dense = self.a.copy()
        dense.X = dense.X.toarray()
        result = st.get_expression(dense, source='X')
        result.matrix[:] = -1
        self.assertEqual(dense.X[0, 0], 0)
        for source in ['counts', 'layer:missing', None]:
            with self.assertRaises(ValueError):
                st.get_expression(self.a, source=source)
        self.a.raw = None
        with self.assertRaisesRegex(ValueError, 'raw is absent'):
            st.get_expression(self.a, source='raw')
        # source=None needs a registered counts source; this plain AnnData has none
        with self.assertRaisesRegex(ValueError, 'source'):
            st.get_expression(self.a)
        with self.assertRaises(TypeError):
            st.get_expression(np.ones((2, 2)))

    def test_expression_raw_extra_order_and_sparse_copy(self):
        with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('no densification')):
            result = st.get_expression(self.a, source='raw', obs_ids=['c4', 'c2'],
                                       feature_ids=['raw_extra', 'g1'])
            request = st.get_expression(self.a, source='raw', obs_ids=['c4', 'c2'],
                                        feature_ids=['raw_extra', 'g1'], order='request')
        self.assertEqual(list(result.obs_ids), ['c2', 'c4'])
        self.assertEqual(list(result.feature_ids), ['g1', 'raw_extra'])
        self.assertEqual(list(request.obs_ids), ['c4', 'c2'])
        self.assertEqual(list(request.feature_ids), ['raw_extra', 'g1'])
        self.assert_matrix(request.matrix, [[15, 12], [7, 4]])
        request.matrix.data[:] = -1
        self.assertEqual(self.a.raw.X[3, 3], 15)

    def test_object_expression_keeps_the_requested_order(self):
        from sctidy.core.tidy_object import sctidy_object
        e = sctidy_object(self.a).get_expression(source='raw', obs_ids=['c4', 'c2'], feature_ids=['raw_extra', 'g1'], order='request')
        self.assertEqual(list(e.obs_ids), ['c4', 'c2'])
        self.assertEqual(list(e.feature_ids), ['raw_extra', 'g1'])
        self.assert_matrix(e.matrix, [[15, 12], [7, 4]])


    def test_expression_id_validation(self):
        for bad in [[], ['c1', 'c1'], ['missing'], [None], [True], [1], [''], 'c1']:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                st.get_expression(self.a, source='X', obs_ids=bad)
        for bad in [[], ['g1', 'g1'], ['bad'], [np.nan], [' ']]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                st.get_expression(self.a, source='X', feature_ids=bad)
        with self.assertRaises(ValueError):
            st.get_expression(self.a, source='X', order='random')

    def test_fetch_joint_prefixes_alignment_na_zero(self):
        self.a.obs['g1'] = ['meta', None, 'm', 'n']
        table = st.fetch_data(self.a, obs_columns=['g1', 'kind'], feature_ids=['g3', 'g1'],
                              source='layer:counts', embeddings=['X_umap', 'named'], max_values=8)
        self.assertEqual(list(table.columns), ['obs_id', 'obs:g1', 'obs:kind', 'gene:g1', 'gene:g3',
                                               'X_umap:1', 'X_umap:2', 'named:left', 'named:right'])
        self.assertEqual(table.loc[0, 'obs:g1'], 'meta')
        self.assertTrue(pd.isna(table.loc[1, 'obs:g1']))
        self.assertEqual(table.loc[0, 'gene:g1'], 0)
        np.testing.assert_equal(table['gene:g3'].to_numpy(), [2, 5, 8, 11])
        self.assertEqual(list(st.fetch_data(self.a).columns), ['obs_id'])
        st.fetch_data(self.a, obs_columns=['sample'])  # no expression, no source needed
        with self.assertRaisesRegex(ValueError, 'explicit source'):
            st.fetch_data(self.a, feature_ids=['g1'])

    def test_fetch_wide_table_keeps_order_and_detaches_values(self):
        x = np.arange(3 * 160, dtype=np.int32).reshape(3, 160)
        a = ad.AnnData(x)
        with warnings.catch_warnings():
            warnings.simplefilter('error', pd.errors.PerformanceWarning)
            table = st.fetch_data(a, feature_ids=a.var_names.tolist(), source='X')
        self.assertEqual(list(table), ['obs_id'] + [f'gene:{i}' for i in range(160)])
        np.testing.assert_array_equal(table.iloc[:, 1:].to_numpy(), x)
        table.iloc[0, 1] = -1
        self.assertEqual(a.X[0, 0], 0)

    def test_fetch_budget_rejects_before_read_or_densification(self):
        # Guard only forbidden operations; matrices and all normal paths remain real.
        with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('densified')), \
             patch.object(st, 'get_expression', side_effect=AssertionError('matrix read')):
            with self.assertRaisesRegex(ValueError, 'before densification'):
                st.fetch_data(self.a, feature_ids=['g1', 'g2'], source='X', max_values=7)
        for budget in [True, -1, 1.2]:
            with self.assertRaises(ValueError):
                st.fetch_data(self.a, feature_ids=['g1'], source='X', max_values=budget)

    def test_fetch_output_collision_rejected(self):
        self.a.obsm['gene'] = np.ones((4, 1))
        self.a.var_names = ['1', 'g2', 'g3']
        with self.assertRaisesRegex(ValueError, 'collision'):
            st.fetch_data(self.a, feature_ids=['1'], source='X', embeddings=['gene'])

    def test_fetch_preserves_semantic_scores_fields(self):
        self.a.obsm['scores'] = pd.DataFrame(
            {'T_cell': [0.8, 0.1, 0.7, 0.2], 'B_cell': [0.2, 0.9, 0.3, 0.8]},
            index=self.a.obs_names)
        result = st.fetch_data(self.a, embeddings=['scores', 'X_umap'])
        self.assertEqual(list(result.columns),
                         ['obs_id', 'scores:T_cell', 'scores:B_cell', 'X_umap:1', 'X_umap:2'])
        np.testing.assert_equal(result['scores:T_cell'].to_numpy(), [0.8, 0.1, 0.7, 0.2])
        self.assertEqual(list(st.get_embedding(self.a, 'scores').columns),
                         ['obs_id', 'T_cell', 'B_cell'])

    def test_fetch_named_final_collisions_rejected(self):
        self.a.obsm['gene'] = pd.DataFrame({'g1': [1, 2, 3, 4]}, index=self.a.obs_names)
        with self.assertRaisesRegex(ValueError, 'collision: gene:g1'):
            st.fetch_data(self.a, feature_ids=['g1'], source='X', embeddings=['gene'])
        self.a.obsm['obs'] = pd.DataFrame({'sample': [1, 2, 3, 4]}, index=self.a.obs_names)
        with self.assertRaisesRegex(ValueError, 'collision: obs:sample'):
            st.fetch_data(self.a, obs_columns=['sample'], embeddings=['obs'])
        self.a.obsm['a'] = pd.DataFrame({'b:c': [1, 2, 3, 4]}, index=self.a.obs_names)
        self.a.obsm['a:b'] = pd.DataFrame({'c': [5, 6, 7, 8]}, index=self.a.obs_names)
        with self.assertRaisesRegex(ValueError, 'collision: a:b:c'):
            st.fetch_data(self.a, embeddings=['a', 'a:b'])

    def test_set_full_object_to_categorical_uses_input_dtype_and_ids(self):
        a = self.a[:3].copy()
        a.obs['label'] = pd.Series(['old'] * 3, index=a.obs_names, dtype=object)
        table = pd.DataFrame({'obs_id': ['c3', 'c1', 'c2'], 'label': pd.Categorical(
            ['B', 'A', 'B'], categories=['B', 'A', 'unused'], ordered=True)})
        st.set_metadata(a, table, overwrite=True, inplace=True)
        self.assertEqual(a.obs.label.tolist(), ['A', 'B', 'B'])
        self.assertEqual(a.obs.label.dtype, table.label.dtype)
        self.assertEqual(a.obs.label.cat.categories.tolist(), ['B', 'A', 'unused'])
        self.assertTrue(a.obs.label.cat.ordered)

    def test_set_partial_object_to_categorical_preserves_unselected_values(self):
        self.a.obs['label'] = pd.Series(['old_z', 'replaced', 'old_a', 'replaced'],
                                        index=self.a.obs_names, dtype=object)
        table = pd.DataFrame({'obs_id': ['c4', 'c2'], 'label': pd.Categorical(
            ['B', None], categories=['B', 'A', 'unused'], ordered=True)})
        st.set_metadata(self.a, table, overwrite=True, allow_partial=True, inplace=True)
        result = self.a.obs.label
        self.assertEqual(result.cat.categories.tolist(), ['B', 'A', 'unused', 'old_z', 'old_a'])
        self.assertTrue(result.cat.ordered)
        self.assertEqual(result.loc[['c1', 'c3', 'c4']].tolist(), ['old_z', 'old_a', 'B'])
        self.assertTrue(pd.isna(result.loc['c2']))  # None really replaces the old value

    def test_set_new_categorical_keeps_unused_levels_and_missing(self):
        table = pd.DataFrame({'obs_id': ['c4', 'c2'], 'new': pd.Categorical(
            [None, 'B'], categories=['B', 'A', 'unused'], ordered=False)})
        st.set_metadata(self.a, table, allow_partial=True, inplace=True)
        self.assertEqual(self.a.obs.new.dtype, table.new.dtype)
        self.assertEqual(self.a.obs.new.cat.categories.tolist(), ['B', 'A', 'unused'])
        self.assertFalse(self.a.obs.new.cat.ordered)
        self.assertEqual(self.a.obs.loc['c2', 'new'], 'B')
        self.assertTrue(self.a.obs.new.loc[['c1', 'c3', 'c4']].isna().all())

    def test_set_category_conversion_later_failure_is_atomic(self):
        self.a.obs['label'] = pd.Series(['old'] * 4, index=self.a.obs_names, dtype=object)
        before = self.a.obs.copy(deep=True)
        table = pd.DataFrame({'obs_id': ['c4', 'c2'], 'label': pd.Categorical(
            ['B', None], categories=['B', 'A', 'unused'], ordered=True),
            'nullable': ['not an integer', 'not an integer']})
        with self.assertRaises((ValueError, TypeError)):
            st.set_metadata(self.a, table, overwrite=True, allow_partial=True, inplace=True)
        pd.testing.assert_frame_equal(self.a.obs, before)
        self.assertEqual(self.a.obs.label.dtype, object)

    def test_set_object_none_is_real_write_with_shuffled_ids(self):
        self.a.obs['label'] = pd.Series(['old'] * 4, index=self.a.obs_names, dtype=object)
        table = pd.DataFrame({'obs_id': ['c4', 'c2'], 'label': pd.Series(['new', None], dtype=object)})
        st.set_metadata(self.a, table, overwrite=True, allow_partial=True, inplace=True)
        self.assertIsNone(self.a.obs.loc['c2', 'label'])
        self.assertEqual(self.a.obs.label.loc[['c1', 'c3', 'c4']].tolist(), ['old', 'old', 'new'])

    def add_nested_metadata(self):
        for frame in [self.a.obs, self.a.var, self.a.raw.var]:
            frame['payload'] = [{'tags': [str(i)]} for i in range(len(frame))]
        self.a.obsm['nested'] = pd.DataFrame(
            {'payload': [{'tags': [str(i)]} for i in range(self.a.n_obs)]}, index=self.a.obs_names)

    def test_get_pandas_nested_metadata_both_directions(self):
        self.add_nested_metadata()
        for getter, frame in [(st.get_metadata, self.a.obs), (st.get_features, self.a.var)]:
            with self.subTest(getter=getter.__name__):
                result = getter(self.a)
                result.at[0, 'payload']['tags'].append('result')
                self.assertEqual(frame.iloc[0].payload['tags'], ['0'])
                frame.iloc[1].payload['tags'].append('source')
                self.assertEqual(result.at[1, 'payload']['tags'], ['1'])
        result = st.get_metadata(self.a)
        self.assertEqual(str(result.nullable.dtype), 'Int64')
        self.assertEqual(str(result.flag.dtype), 'boolean')
        self.assertEqual(result['rank'].dtype, self.a.obs['rank'].dtype)

    def test_embedding_and_fetch_pandas_nested_independence(self):
        self.add_nested_metadata()
        for getter in [lambda: st.get_embedding(self.a, 'nested'),
                       lambda: st.fetch_data(self.a, embeddings=['nested'])]:
            result = getter()
            column = result.columns[1]
            result.at[0, column]['tags'].append('result')
            self.assertEqual(self.a.obsm['nested'].at['c1', 'payload']['tags'], ['0'])
            self.a.obsm['nested'].at['c2', 'payload']['tags'].append('source')
            self.assertNotIn('source', result.at[1, column]['tags'])
            self.a.obsm['nested'].at['c2', 'payload']['tags'].remove('source')
        result = st.fetch_data(self.a, obs_columns=['payload'])
        result.at[0, 'obs:payload']['tags'].append('result')
        self.assertEqual(self.a.obs.at['c1', 'payload']['tags'], ['0'])

    def test_subset_nested_obs_var_raw_and_obsm_both_directions(self):
        self.add_nested_metadata()
        with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('densified')):
            child = self.child(obs_ids=['c3', 'c1'], feature_ids=['g3', 'g1'])
        for source, result in [(self.a.obs, child.obs), (self.a.var, child.var),
                               (self.a.raw.var, child.raw.var),
                               (self.a.obsm['nested'], child.obsm['nested'])]:
            first, second = result.index[:2]
            result.at[first, 'payload']['tags'].append('child')
            self.assertNotIn('child', source.at[first, 'payload']['tags'])
            source.at[second, 'payload']['tags'].append('parent')
            self.assertNotIn('parent', result.at[second, 'payload']['tags'])

    def test_set_nested_input_and_existing_candidate_are_detached(self):
        self.add_nested_metadata()
        old_obs = self.a.obs
        table = pd.DataFrame({'obs_id': ['c4', 'c2'],
                              'new': [{'tags': ['D']}, {'tags': ['B']}]})
        st.set_metadata(self.a, table, allow_partial=True, inplace=True)
        table.at[0, 'new']['tags'].append('input')
        self.assertEqual(self.a.obs.at['c4', 'new']['tags'], ['D'])
        self.a.obs.at['c2', 'new']['tags'].append('target')
        self.assertEqual(table.at[1, 'new']['tags'], ['B'])
        old_obs.at['c1', 'payload']['tags'].append('old_frame')
        self.assertEqual(self.a.obs.at['c1', 'payload']['tags'], ['0'])
        self.a.obs.at['c2', 'payload']['tags'].append('candidate')
        self.assertEqual(old_obs.at['c2', 'payload']['tags'], ['1'])

    def test_set_copy_true_detaches_unselected_native_metadata(self):
        self.add_nested_metadata()
        table = pd.DataFrame({'obs_id': ['c4'], 'new': [1]})
        with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('densified')):
            target = st.set_metadata(self.a, table, allow_partial=True, inplace=False)
        for source, result in [(self.a.obs, target.obs), (self.a.var, target.var),
                               (self.a.raw.var, target.raw.var),
                               (self.a.obsm['nested'], target.obsm['nested'])]:
            first, second = result.index[:2]
            result.at[first, 'payload']['tags'].append('target')
            self.assertNotIn('target', source.at[first, 'payload']['tags'])
            source.at[second, 'payload']['tags'].append('source')
            self.assertNotIn('source', result.at[second, 'payload']['tags'])
        self.assertNotIn('new', self.a.obs)

    def test_set_view_copy_true_detaches_nested_metadata(self):
        self.add_nested_metadata()
        target = st.set_metadata(self.a[:2], pd.DataFrame({'obs_id': ['c1'], 'new': [1]}),
                                 allow_partial=True, inplace=False)
        target.obs.at['c1', 'payload']['tags'].append('view-copy')
        target.raw.var.at['g1', 'payload']['tags'].append('raw-copy')
        self.assertEqual(self.a.obs.at['c1', 'payload']['tags'], ['0'])
        self.assertEqual(self.a.raw.var.at['g1', 'payload']['tags'], ['0'])

    def test_metadata_deepcopy_failure_rejected_without_mutation(self):
        class Uncopyable:
            def __deepcopy__(self, memo):
                raise RuntimeError('cannot copy')
        table = pd.DataFrame({'obs_id': ['c1'], 'new': [Uncopyable()]})
        before = self.a.obs.copy(deep=True)
        with self.assertRaisesRegex(TypeError, 'deepcopy metadata'):
            st.set_metadata(self.a, table, allow_partial=True, inplace=True)
        pd.testing.assert_frame_equal(self.a.obs, before)
        self.a.obs['bad'] = [Uncopyable(), None, None, None]
        for action in [lambda: st.get_metadata(self.a),
                       lambda: st.subset_by_ids(self.a, obs_ids=['c1']),
                       lambda: st.set_metadata(self.a, pd.DataFrame({'obs_id': ['c1'], 'new': [1]}),
                                               allow_partial=True, inplace=True)]:
            with self.assertRaisesRegex(TypeError, 'deepcopy metadata'):
                action()
            self.assertNotIn('new', self.a.obs)
            self.assertIsInstance(self.a.obs.at['c1', 'bad'], Uncopyable)
        self.a.obs.drop(columns='bad', inplace=True)
        self.a.raw.var['bad'] = [Uncopyable(), None, None, None]
        with self.assertRaisesRegex(TypeError, 'deepcopy metadata'):
            st.set_metadata(self.a, pd.DataFrame({'obs_id': ['c1'], 'new': [1]}),
                            allow_partial=True, inplace=False)
        pd.testing.assert_frame_equal(self.a.obs, before)
        self.assertIsInstance(self.a.raw.var.at['g1', 'bad'], Uncopyable)

    def test_subset_complete_metadata_axes_raw_graphs_and_independence(self):
        child = self.child(obs_ids=['c4', 'c2'], feature_ids=['g3', 'g1'])
        self.assertFalse(child.is_view)
        self.assertEqual(list(child.obs_names), ['c2', 'c4'])
        self.assertEqual(list(child.var_names), ['g1', 'g3'])
        pd.testing.assert_frame_equal(child.obs, self.a.obs.iloc[[1, 3]])
        pd.testing.assert_frame_equal(child.var, self.a.var.iloc[[0, 2]])
        self.assert_matrix(child.layers['counts'], self.a.layers['counts'][[1, 3]][:, [0, 2]])
        self.assert_matrix(child.obsp['connectivities'], [[5, 7], [13, 15]])
        np.testing.assert_equal(child.varm['loadings'], self.a.varm['loadings'][[0, 2]])
        np.testing.assert_equal(child.obsm['X_umap'], self.a.obsm['X_umap'][[1, 3]])
        self.assertEqual(list(child.raw.var_names), ['g1', 'g2', 'g3', 'raw_extra'])
        self.assertEqual(child.uns['old_results']['note'], 'not recomputed')
        before = self.a.copy()
        child.obs.loc['c2', 'sample'] = 'edit'
        child.X.data[:] = -1
        child.layers['counts'].data[:] = -1
        child.raw.X.data[:] = -1
        child.obsp['connectivities'].data[:] = -1
        child.obsm['X_umap'][:] = -1
        child.uns['old_results']['values'][:] = -1
        self.assert_unchanged(before)
        view_child = st.subset_by_ids(self.a[:2], obs_ids=['c1'])
        self.assertFalse(view_child.is_view)
        view_child.obs.loc['c1', 'sample'] = 'view independent'
        self.assertEqual(self.a.obs.loc['c1', 'sample'], 's1')

    def test_subset_rejects_bad_ids_without_mutation(self):
        before = self.a.copy()
        for kwargs in [{'obs_ids': []}, {'feature_ids': []}, {'obs_ids': ['bad']},
                       {'feature_ids': ['g1', 'g1']}]:
            with self.assertRaises(ValueError):
                st.subset_by_ids(self.a, **kwargs)
            self.assert_unchanged(before)

    def test_set_full_sorted_id_alignment_and_only_requested(self):
        before = self.a.copy()
        table = pd.DataFrame({'obs_id': ['c4', 'c3', 'c2', 'c1'],
                              'label': ['d', 'c', 'b', 'a'], 'ignored': [1, 2, 3, 4]})
        result = st.set_metadata(self.a, table, columns=['label'])
        self.assertIsNot(result, self.a)
        self.assertEqual(list(result.obs.label), ['a', 'b', 'c', 'd'])
        self.assertNotIn('ignored', self.a.obs)
        result.obs.drop(columns='label', inplace=True)
        self.assert_unchanged(before)

    def test_partial_integer_ids_are_exact(self):
        for dtype, start in [('int64', 2**53), ('uint64', 2**63)]:
            table = pd.DataFrame({'obs_id': self.a.obs_names[:2],
                                  'unit': np.array([start, start + 1], dtype=dtype)})
            out = st.set_metadata(self.a, table, allow_partial=True)
            self.assertEqual(out.obs.unit.iloc[:2].tolist(), [start, start + 1])
            self.assertTrue(out.obs.unit.iloc[2:].isna().all())
            self.assertNotIn('unit', self.a.obs)

    def test_partial_update_na_zero_new_na(self):
        st.set_metadata(self.a, pd.DataFrame({'obs_id': ['c4', 'c2'], 'nullable': [None, 0],
                                             'new': ['yes', None]}),
                        overwrite=True, allow_partial=True, inplace=True)
        self.assertEqual(str(self.a.obs.nullable.dtype), 'Int64')
        self.assertEqual(list(self.a.obs.nullable[:3]), [0, 0, 2])
        self.assertTrue(pd.isna(self.a.obs.loc['c4', 'nullable']))
        self.assertTrue(pd.isna(self.a.obs.loc['c1', 'new']))
        self.assertTrue(pd.isna(self.a.obs.loc['c2', 'new']))
        self.assertEqual(self.a.obs.loc['c4', 'new'], 'yes')

    def test_set_category_merges_levels_preserves_flag_and_unselected(self):
        for name in ['kind', 'rank']:
            original = self.a.obs[name].copy()
            incoming = pd.Categorical(['new', None], categories=['incoming_unused', 'new'], ordered=True)
            st.set_metadata(self.a, pd.DataFrame({'obs_id': ['c4', 'c2'], name: incoming}),
                            columns=[name], overwrite=True, allow_partial=True, inplace=True)
            result = self.a.obs[name]
            self.assertEqual(result.cat.ordered, original.cat.ordered)
            self.assertEqual(list(result.cat.categories), list(original.cat.categories) + ['incoming_unused', 'new'])
            self.assertEqual(result.loc['c4'], 'new')
            self.assertTrue(pd.isna(result.loc['c2']))
            pd.testing.assert_series_equal(result.loc[['c1', 'c3']].astype(object),
                                           original.loc[['c1', 'c3']].astype(object))

    def test_set_accepts_only_native_pandas_tables(self):
        a = fixture()
        result = st.set_metadata(a, pd.DataFrame({'obs_id': ['c4'], 'new': ['n']}), allow_partial=True, inplace=True)
        self.assertEqual(result.obs.loc['c4', 'new'], 'n')
        for table in [{'obs_id': ['c1'], 'new': [1]}, np.array([['c1', 1]])]:
            with self.assertRaisesRegex(TypeError, 'pandas.DataFrame'):
                st.set_metadata(self.a, table, allow_partial=True, inplace=True)

    def test_getters_have_no_format_option(self):
        for action in [lambda: st.get_metadata(self.a, format='pandas'),
                       lambda: st.fetch_data(self.a, format='pandas'),
                       lambda: st.get_features(self.a, format='pandas'),
                       lambda: st.get_embedding(self.a, 'X_umap', format='pandas')]:
            with self.assertRaises(TypeError):
                action()

    def test_core_import_and_get_set_without_optional_table_backends(self):
        code = r'''import builtins
real_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'tidypyrs', 'polars', 'pyarrow'}:
        raise ImportError('blocked project-optional backend: ' + name)
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
import anndata as ad
import numpy as np
import pandas as pd
from sctidy.core import single_cell as st
a = ad.AnnData(np.ones((2, 1)), obs=pd.DataFrame({'x': [1, 2]}, index=['a', 'b']))
t = st.get_metadata(a)
assert isinstance(t, pd.DataFrame)
st.set_metadata(a, t.assign(y=[3, 4]), columns=['y'], inplace=True)
assert a.obs.y.tolist() == [3, 4]
'''
        import subprocess
        run = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_set_invalid_tables_atomic(self):
        tables = [pd.DataFrame({'obs_id': ['c1', 'c1'], 'new': [1, 2]}),
                  pd.DataFrame({'obs_id': ['c1', 'extra'], 'new': [1, 2]}),
                  pd.DataFrame({'obs_id': ['c1', None], 'new': [1, 2]}),
                  pd.DataFrame({'obs_id': ['c1', np.nan], 'new': [1, 2]}),
                  pd.DataFrame({'obs_id': ['c1', True], 'new': [1, 2]}),
                  pd.DataFrame({'obs_id': ['c1', 2], 'new': [1, 2]}),
                  pd.DataFrame({'obs_id': [' '], 'new': [1]}),
                  pd.DataFrame({'wrong': ['c1'], 'new': [1]}),
                  pd.DataFrame(columns=['obs_id', 'new']),
                  pd.DataFrame([['c1', 1, 2]], columns=['obs_id', 'new', 'new'])]
        before = self.a.copy()
        for table in tables:
            with self.subTest(table=table), self.assertRaises((ValueError, TypeError)):
                st.set_metadata(self.a, table, allow_partial=True, inplace=True)
            self.assert_unchanged(before)

    def test_set_coverage_overwrite_and_all_columns_atomic(self):
        before = self.a.copy()
        for table, kwargs in [
            (pd.DataFrame({'obs_id': ['c1'], 'new': [1]}), {}),
            (pd.DataFrame({'obs_id': ['c1'], 'sample': ['new']}), {'allow_partial': True}),
            (pd.DataFrame({'obs_id': ['c1'], 'new': [1]}), {'columns': ['missing'], 'allow_partial': True}),
            (pd.DataFrame({'obs_id': ['c1'], 'new': [1], 'nullable': ['not an integer']}),
             {'overwrite': True, 'allow_partial': True}),
        ]:
            with self.assertRaises((ValueError, TypeError)):
                st.set_metadata(self.a, table, **kwargs, inplace=True)
            self.assert_unchanged(before)
            self.assertNotIn('new', self.a.obs)

    def test_set_copy_and_view_rules(self):
        table = pd.DataFrame({'obs_id': ['c1'], 'new': [1]})
        result = st.set_metadata(self.a, table, allow_partial=True, inplace=False)
        self.assertIsNot(result, self.a)
        self.assertNotIn('new', self.a.obs)
        view = self.a[:2]
        with self.assertRaisesRegex(ValueError, 'view'):
            st.set_metadata(view, table, allow_partial=True, inplace=True)
        detached = st.set_metadata(view, table, allow_partial=True, inplace=False)
        self.assertFalse(detached.is_view)
        self.assertNotIn('new', view.obs)
        self.assertNotIn('new', self.a.obs)

    def test_backed_explicit_rules(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'backed.h5ad'
            self.a.write_h5ad(path)
            backed = ad.read_h5ad(path, backed='r')
            try:
                with self.assertRaisesRegex(ValueError, 'backed'):
                    st.set_metadata(backed, pd.DataFrame({'obs_id': ['c1'], 'n': [1]}), allow_partial=True, inplace=False)
                with self.assertRaisesRegex(ValueError, 'to_memory'):
                    st.get_expression(backed, source='X')
            finally:
                backed.file.close()

    def test_map_annotations_policies_atomic_and_copy(self):
        before = self.a.copy()
        with self.assertRaisesRegex(ValueError, 'unmapped'):
            st.map_annotations(self.a, groupby='cluster', mapping={'0': 'A'}, column='type', inplace=True)
        self.assert_unchanged(before)
        result = st.map_annotations(self.a, groupby='cluster', mapping={'0': 'A', '1': 'B'}, column='type', inplace=False)
        self.assertEqual(list(result.obs["type"]), ['A', 'A', 'B', 'B'])
        self.assertNotIn('type', self.a.obs)
        st.map_annotations(self.a, groupby='cluster', mapping={'0': 'A'}, column='type', unmapped='na', inplace=True)
        self.assertTrue(self.a.obs["type"].iloc[2:].isna().all())
        st.map_annotations(self.a, groupby='cluster', mapping={'0': 'A'}, column='type', unmapped='keep', overwrite=True, inplace=True)
        self.assertEqual(list(self.a.obs["type"]), ['A', 'A', '1', '1'])
        self.a.obs.loc['c1', 'cluster'] = None
        with self.assertRaises(ValueError):
            st.map_annotations(self.a, groupby='cluster', mapping={'0': 'A', '1': 'B'}, column='type', overwrite=True, inplace=True)
        st.map_annotations(self.a, groupby='cluster', mapping={'0': 'A'}, column='type', unmapped='keep', overwrite=True, inplace=True)
        self.assertTrue(pd.isna(self.a.obs.loc['c1', 'type']))

    def test_transfer_existing_partial_na_and_failures(self):
        child = self.child(obs_ids=['c4', 'c2'])
        child.obs['sample'] = ['fine', None]
        before = self.a.copy()
        with self.assertRaises(ValueError):
            st.transfer_annotations(self.a, child, columns=['sample'], inplace=True)
        self.assert_unchanged(before)
        result = st.transfer_annotations(self.a, child, columns=['sample'], overwrite=True, inplace=False)
        self.assertEqual(result.obs.loc['c1', 'sample'], 's1')
        self.assertEqual(result.obs.loc['c2', 'sample'], 'fine')
        self.assertTrue(pd.isna(result.obs.loc['c4', 'sample']))
        self.assert_unchanged(before)
        for ids in [['c2', 'outsider'], ['c2', 'c2']]:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                child.obs_names = ids
            with self.assertRaises(ValueError):
                st.transfer_annotations(self.a, child, columns=['sample'], overwrite=True, inplace=True)
            self.assert_unchanged(before)

    def test_reserved_collisions_and_axis_validation(self):
        self.a.obs['obs_id'] = 'collision'
        for fn in [st.get_metadata, st.fetch_data]:
            with self.assertRaisesRegex(ValueError, 'collid'):
                fn(self.a)
        with self.assertRaises(ValueError):
            st.set_metadata(self.a, pd.DataFrame({'obs_id': ['c1'], 'new': [1]}), allow_partial=True, inplace=True)
        self.a.obs.drop(columns='obs_id', inplace=True)
        self.a.var['feature_id'] = 'collision'
        with self.assertRaises(ValueError):
            st.get_features(self.a)
        for axis, ids in [('obs_names', ['c1', 'c1', 'c3', 'c4']),
                          ('var_names', ['g1', '', 'g3'])]:
            a = fixture()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                setattr(a, axis, ids)
            with self.assertRaises(ValueError):
                st.get_metadata(a)

    def test_h5ad_roundtrip_all_native_slots_and_flags(self):
        st.map_annotations(self.a, groupby='cluster', mapping={'0': 'A', '1': 'B'}, column='annotation', inplace=True)
        st.set_metadata(self.a, pd.DataFrame({'obs_id': ['c2'], 'new': ['fine']}), allow_partial=True, inplace=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'synthetic.h5ad'
            self.a.write_h5ad(path)
            loaded = ad.read_h5ad(path)
        self.assertEqual(list(loaded.obs_names), list(self.a.obs_names))
        self.assertEqual(list(loaded.obs.kind.cat.categories), ['Z', 'B', 'A'])
        self.assertFalse(loaded.obs.kind.cat.ordered)
        self.assertTrue(loaded.obs['rank'].cat.ordered)
        self.assertEqual(str(loaded.obs.nullable.dtype), 'Int64')
        self.assertEqual(str(loaded.obs.flag.dtype), 'boolean')
        self.assertEqual(loaded.obs.loc['c1', 'nullable'], 0)
        self.assertTrue(pd.isna(loaded.obs.loc['c2', 'nullable']))
        self.assertTrue(pd.isna(loaded.obs.loc['c1', 'new']))
        self.assert_matrix(loaded.layers['counts'], self.a.layers['counts'])
        self.assert_matrix(loaded.obsp['connectivities'], self.a.obsp['connectivities'])
        self.assert_matrix(loaded.raw.X, self.a.raw.X)
        np.testing.assert_equal(loaded.varm['loadings'], self.a.varm['loadings'])
        self.assertEqual(loaded.uns['old_results']['note'], 'not recomputed')
        self.assertEqual(st.get_metadata(loaded)['new'].iloc[1], 'fine')
        self.assertTrue(st.get_metadata(loaded)['new'].iloc[[0, 2, 3]].isna().all())

    def test_tidy_pipeline_id_aligned_metadata_roundtrip(self):
        from IPython.core.interactiveshell import InteractiveShell
        from sctidy.core.pipeline_interactive import enable_pipeline, disable_pipeline
        from sctidy.core.verbs import (
            filter as filter_rows,
            mutate as mutate_columns,
            select as select_columns,
        )
        shell = InteractiveShell()
        shell.user_ns.update({'adata': self.a, 'get_metadata': st.get_metadata,
                              'filter_rows': filter_rows, 'mutate_columns': mutate_columns,
                              'select_columns': select_columns, 'set_metadata': st.set_metadata})
        enable_pipeline(shell)
        try:
            source = "tidy_labels = (adata >>> get_metadata(columns=['sample', 'cluster']) >>> filter_rows(lambda t: t['cluster'].eq('0')) >>> mutate_columns(label=lambda t: t['sample'] + '_' + t['cluster']) >>> select_columns('obs_id', 'label'))\nresult = adata >>> set_metadata(tidy_labels, columns=['label'], allow_partial=True)"
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                run = shell.run_cell(source, store_history=False)
            self.assertTrue(run.success, (run.error_before_exec, run.error_in_exec))
        finally:
            disable_pipeline(shell)
            shell.cleanup()
        self.assertNotIn('label', self.a.obs)
        self.assertEqual(shell.user_ns['result'].obs.loc['c1', 'label'], 's1_0')
        self.assertEqual(shell.user_ns['result'].obs.loc['c2', 'label'], 's1_0')
        self.assertTrue(pd.isna(shell.user_ns['result'].obs.loc['c3', 'label']))

    @unittest.skipUnless(importlib.util.find_spec('scanpy'), 'Scanpy is not installed')
    def test_scanpy_consumes_returned_native_anndata(self):
        import scanpy as sc
        child = self.child(obs_ids=['c1', 'c2'], feature_ids=['g1', 'g3'])
        before = self.a.copy()
        sc.pp.calculate_qc_metrics(child, layer='counts', percent_top=None, inplace=True)
        self.assertIsInstance(child, ad.AnnData)
        self.assertIn('total_counts', child.obs)
        np.testing.assert_equal(child.obs.total_counts.to_numpy(), [2, 8])
        self.assert_unchanged(before)

    @unittest.skipUnless(importlib.util.find_spec('IPython'), 'IPython is not installed')
    def test_real_shell_pipeline_set_subset_and_transfer(self):
        from IPython.core.interactiveshell import InteractiveShell
        from sctidy.core.pipeline_interactive import enable_pipeline, disable_pipeline
        shell = InteractiveShell()
        shell.user_ns.update({'a': self.a, 'st': st, 'pd': pd})
        enable_pipeline(shell)
        try:
            source = '''result = (
    a
    >>> st.set_metadata(pd.DataFrame({'obs_id': ['c4'], 'fine': ['B']}), allow_partial=True, inplace=True)
    >>> st.subset_by_ids(obs_ids=['c4', 'c2'])
)
result.obs_names.tolist()'''
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                result = shell.run_cell(source, store_history=False)
            self.assertTrue(result.success, (result.error_before_exec, result.error_in_exec))
            self.assertEqual(result.result, ['c2', 'c4'])
            self.assertEqual(self.a.obs.loc['c4', 'fine'], 'B')
            self.assertEqual(self.a.n_obs, 4)
            child = shell.user_ns['result']
            self.assertFalse(child.is_view)
            child.obs.loc['c4', 'fine'] = 'independent'
            self.assertEqual(self.a.obs.loc['c4', 'fine'], 'B')
        finally:
            disable_pipeline(shell)
            shell.cleanup()


if __name__ == '__main__':
    unittest.main()
