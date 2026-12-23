import copy
import unittest
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.stats.expression_comparison import summarize_celltype_state_expression, summarize_state_expression
from sctidy.core.tidy_object import sctidy_object


def call(data, **kw):
    defaults = dict(source='X', group_1=('T', 0), group_2=('T', 1),
        cell_type_column='celltype', state_column='State', sample_column='donor',
        expression_scale='linear_nonnegative', normalization_method='size_factor',
        size_factor_column='sf', pseudocount=.1)
    defaults.update(kw)
    return summarize_celltype_state_expression(data, **defaults)


def fixture(matrix=None):
    obs = pd.DataFrame({'celltype':['T']*4, 'State':[0,0,1,1],
        'donor':['a','a','b','b'], 'sf':[1.,2.,1.,3.]},
        index=['c1','c2','c3','c4'])
    x = np.array([[2,0],[8,4],[3,2],[9,0]], dtype=np.int64) if matrix is None else matrix
    return ad.AnnData(x, obs=obs, var=pd.DataFrame(index=['g1','g2']))


class ExpressionComparisonTests(unittest.TestCase):
    def test_invert_feature_selection(self):
        a = fixture()
        common = dict(source='X', state_column='State', sample_column='donor',
                      expression_scale='linear_nonnegative', normalization_method='none',
                      size_factor_column=None, pseudocount=.1)
        for fn, groups in [(summarize_state_expression, dict(state_values=[0, 1])),
                           (summarize_celltype_state_expression, dict(
                               group_1=('T', 0), group_2=('T', 1), cell_type_column='celltype'))]:
            kw = dict(**common, **groups)
            default = fn(a, **kw)['statistics']
            for options in (dict(invert=False), dict(feature_ids=[], invert=True)):
                pd.testing.assert_frame_equal(fn(a, **kw, **options)['statistics'], default)
            selection = dict(feature_ids=['g1', 'g1'], invert=True, max_values=15)
            result = fn(a, **kw, **selection)['statistics']
            self.assertEqual(result.feature_id.tolist(), ['g2'])
            method = getattr(sctidy_object(a), fn.__name__)
            pd.testing.assert_frame_equal(result, method(**kw, **selection)['statistics'])
            with self.assertRaisesRegex(ValueError, 'max_values'):
                fn(a, **kw, invert=True, feature_ids=[], max_values=29)
            for ids in (None, a.var_names, ['unknown']):
                with self.assertRaises(ValueError):
                    fn(a, **kw, feature_ids=ids, invert=True)
            with self.assertRaises(TypeError):
                fn(a, **kw, invert=0, feature_ids=['g1'])

    def test_hand_oracle_dense_csr_csc_and_facade(self):
        for x in [np.array([[2,0],[8,4],[3,2],[9,0]], dtype=np.int64),
                  sparse.csr_matrix([[2,0],[8,4],[3,2],[9,0]]),
                  sparse.csc_matrix([[2,0],[8,4],[3,2],[9,0]])]:
            a = fixture(x)
            r = call(a)
            np.testing.assert_allclose(r['statistics'].mean_group_1, [3,1])
            np.testing.assert_allclose(r['statistics'].mean_group_2, [3,1])
            np.testing.assert_allclose(r['statistics'].log2_fc, [0,0], atol=1e-14)
            self.assertEqual(list(r), ['statistics','sample_statistics','group_info','diagnostics','parameters'])
            wrapped = sctidy_object(a).summarize_celltype_state_expression(
                source='X', group_1=('T',0), group_2=('T',1), cell_type_column='celltype',
                state_column='State', sample_column='donor', expression_scale='linear_nonnegative',
                normalization_method='size_factor', size_factor_column='sf', pseudocount=.1)
            pd.testing.assert_frame_equal(r['statistics'], wrapped['statistics'])

    def test_sparse_never_densifies_and_source_feature_axis(self):
        a = fixture(sparse.csr_matrix([[2,0],[8,4],[3,2],[9,0]]))
        a.layers['counts'] = sparse.csr_matrix([[20,0],[80,40],[30,20],[90,0]])
        a.raw = ad.AnnData(sparse.csr_matrix([[9,8],[7,6],[5,4],[3,2]]),
                           obs=a.obs.copy(), var=pd.DataFrame(index=['raw_b','raw_a']))
        with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('dense')):
            r = call(a, source='layer:counts', feature_ids=['g2'])
        self.assertEqual(r['statistics'].feature_id.tolist(), ['g2'])
        r = call(a, source='raw')
        self.assertEqual(r['statistics'].feature_id.tolist(), ['raw_b','raw_a'])
        self.assertEqual(r['statistics'].mean_group_1.tolist(), [6.25, 5.5])

    def test_unequal_sample_size_and_missing_sample(self):
        a = ad.AnnData(np.array([[0.],[4.],[4.],[4.],[2.]], float), obs=pd.DataFrame({
            'State':[0,0,0,0,1], 'sample':['A','B','B','B',None]}, index=list('abcde')),
            var=pd.DataFrame(index=['g']))
        r = summarize_state_expression(a, source='X', state_values=[0,1], state_column='State',
            sample_column='sample', expression_scale='linear_nonnegative', normalization_method='none',
            size_factor_column=None, pseudocount=.1)
        self.assertEqual(r['statistics'].mean_group_1.iloc[0], 3.)
        self.assertEqual(r['sample_statistics'].mean_expression.tolist(), [0.,4.])
        self.assertEqual(r['group_info'].n_observed_samples.tolist(), [2,0])
        self.assertTrue(pd.isna(r['group_info'].cell_type.iloc[0]))
        self.assertTrue(any(r['diagnostics'].code == 'missing_sample:group_2'))

    def test_typed_labels_missing_selector_and_explicit_scope(self):
        a = ad.AnnData(np.array([[1.],[2.],[3.],[4.],[9.]]), obs=pd.DataFrame({
            'ct':['T','T','T','T',None], 's':[0,'0',False,0,0], 'd':['a','b','c','d','e']},
            index=list('abcde')), var=pd.DataFrame(index=['g']))
        r = summarize_celltype_state_expression(a, source='X', group_1=('T',0), group_2=('T','0'),
            cell_type_column='ct', state_column='s', sample_column='d',
            expression_scale='linear_nonnegative', normalization_method='none', size_factor_column=None,pseudocount=0)
        self.assertEqual(r['group_info'].n_cells.tolist(), [2,1])
        r = summarize_state_expression(a, source='X', state_values=[0,False], state_column='s',
            sample_column=None, expression_scale='linear_nonnegative', normalization_method='none',
            size_factor_column=None,pseudocount=.1)
        self.assertEqual(r['group_info'].n_cells.tolist(), [3,1])
        self.assertTrue(any(r['diagnostics'].code == 'missing_selector:s'))

    def test_zero_status_and_extreme_stable_log_effect(self):
        a = ad.AnnData(np.array([[0.,1e308],[0.,1e308],[0.,0.],[0.,0.]]),
            obs=pd.DataFrame({'celltype':['T']*4,'State':[0,0,1,1], 'donor':['a','a','b','b'], 'sf':[1.,1.,1.,1.]},index=list('abcd')),
            var=pd.DataFrame(index=['zero','large']))
        r = call(a, normalization_method='none', size_factor_column=None, pseudocount=0)
        self.assertEqual(r['statistics'].effect_status.tolist(),
                         ['undefined_both_zero','positive_infinity'])
        self.assertEqual(r['statistics'].effect_status.iloc[1], 'positive_infinity')
        self.assertTrue(np.isnan(r['statistics'].log2_fc.iloc[0]))

    def test_validation_and_output_cap(self):
        a = fixture()
        for kw in [dict(feature_ids=['unknown']), dict(feature_ids=['g1','g1']),
                   dict(group_1=('T',0), group_2=('T',0)),
                   dict(max_values=1), dict(pseudocount=True),
                   dict(normalization_method='none'), dict(normalization_method='size_factor', size_factor_column=None)]:
            with self.subTest(kw=kw), self.assertRaises((ValueError, TypeError)):
                call(a, **kw)
        with self.assertRaises(ValueError):
            summarize_state_expression(a, source='X', state_values='01', state_column='State',
                sample_column=None, expression_scale='linear_nonnegative', normalization_method='none',
                size_factor_column=None,pseudocount=.1)

    def test_invalid_selected_values_and_duplicate_sparse_validation_before_sum(self):
        for val in [-1., np.nan, np.inf, 1+2j]:
            a = fixture(np.array([[val,0],[8,4],[3,2],[9,0]]))
            with self.subTest(val=val), self.assertRaises(ValueError):
                call(a)
        # Duplicate COO entries sum to a legal value, but an original negative is invalid.
        m = sparse.coo_matrix((np.array([-1.,2.,1.,4.,3.,2.,9.,0.]),
            (np.array([0,0,1,1,2,2,3,3]), np.array([0,0,0,1,0,1,0,1]))), shape=(4,2)).tocsr()
        # Build uncanonicalized COO with negative + positive duplicates on selected cell.
        m = sparse.coo_matrix((np.array([-1.,3.,8.,4.,3.,2.,9.,0.]),
            (np.array([0,0,1,1,2,2,3,3]), np.array([0,0,0,1,0,1,0,1]))), shape=(4,2))
        m = sparse.csr_matrix((np.array([-1.,3.,8.,4.,3.,2.,9.,0.]),
            np.array([0,0,0,1,0,1,0,1]), np.array([0,2,4,6,8])), shape=(4,2))
        a = fixture(m)
        with self.assertRaises(ValueError):
            call(a)

    def test_size_factors_all_cells_and_readonly_nested(self):
        a = fixture()
        a.obs['nested'] = [{'x':[1]}, {'x':[2]}, {'x':[3]}, {'x':[4]}]
        before = copy.deepcopy(a.obs['nested'].tolist())
        a.obs.loc['c4','sf'] = np.nan
        with self.assertRaises(ValueError):
            call(a)
        self.assertEqual(a.obs['nested'].tolist(), before)
        self.assertTrue(a.obs.sf.isna().iloc[-1])

    def test_metadata_and_source_are_unchanged(self):
        a = fixture(sparse.csr_matrix([[2,0],[8,4],[3,2],[9,0]]))
        before = a.copy()
        call(a)
        pd.testing.assert_frame_equal(a.obs, before.obs)
        pd.testing.assert_frame_equal(a.var, before.var)
        np.testing.assert_array_equal(a.X.data, before.X.data)
        self.assertEqual(a.uns, before.uns)


if __name__ == '__main__':
    unittest.main()
