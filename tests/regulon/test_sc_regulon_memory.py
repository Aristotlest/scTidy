"""Synthetic memory gates, independent of native backend compatibility."""
import builtins
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.regulon._memory import dense_bytes, expression_preflight
from sctidy.regulon.inference import run_pyscenic_aucell, run_pyscenic_grn
from sctidy.regulon.cistarget import run_pyscenic_cistarget


class Noncopyable:
    def __deepcopy__(self, memo):
        raise AssertionError('metadata must not be copied')


def fixture():
    x = pd.DataFrame({'TF': np.arange(1, 5, dtype=np.int16),
                      'g': np.arange(2, 6, dtype=np.float64)},
                     index=['NA', '001', 'c3', 'c4'])
    x.attrs = {'sentinel': Noncopyable(), 'NA': pd.NA}
    return x


def calls(x, budget):
    yield lambda: run_pyscenic_grn(x, tf_names=['TF'], expression_scale='counts', max_memory_bytes=budget)
    yield lambda: run_pyscenic_aucell(x, pd.DataFrame({'regulon': ['TF(+)'], 'tf': ['TF'],
                       'target': ['g'], 'weight': [1.]}), expression_scale='counts', max_memory_bytes=budget)
    yield lambda: run_pyscenic_cistarget(x, pd.DataFrame({'TF': ['TF'], 'target': ['g'],
                       'importance': [1.]}), ranking_paths=['unused'], motif_annotations_path='unused',
                       expression_scale='counts', max_memory_bytes=budget)


class MemoryTests(unittest.TestCase):
    def test_integrated_gate_before_copy_and_native_import(self):
        x = fixture()
        before = x.to_numpy().copy()
        attrs = x.attrs
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name.split('.')[0] in {'pyscenic', 'ctxcore', 'dask', 'distributed', 'arboreto', 'pyarrow'} \
                    or name in {'sctidy.regulon._grn_native', 'sctidy.regulon._pyscenic_native', 'sctidy.regulon._ctxcore_native'}:
                raise AssertionError('native import before gate')
            return original_import(name, *args, **kwargs)

        for call in calls(x, 1):
            with patch.object(pd.DataFrame, 'to_numpy', side_effect=AssertionError('interleave before gate')), \
                 patch.object(pd.DataFrame, 'copy', side_effect=AssertionError('copy before gate')), \
                 patch('builtins.__import__', side_effect=guarded_import):
                with self.assertRaisesRegex(MemoryError, r'estimated.*bytes.*max_memory_bytes=.*bytes'):
                    call()
        np.testing.assert_array_equal(x.to_numpy(), before)
        self.assertIs(x.attrs, attrs)
        self.assertEqual(x.index[0], 'NA')
        self.assertIs(x.attrs['NA'], pd.NA)
        self.assertEqual(x.dtypes.iloc[0], np.dtype('int16'))

    def test_valid_heterogeneous_metadata_only_and_exact_estimate(self):
        x = fixture()
        # Resident 40 + promoted copies 128 + validation 64 + masks 16
        # + GRN predictor copies 128 + estimator 32 = 408 bytes.
        with patch.object(pd.DataFrame, 'to_numpy', side_effect=AssertionError('interleaved')):
            self.assertEqual(expression_preflight(x, 'grn', 408), 408)
            for stage in ('ctx', 'auc'):
                self.assertGreater(expression_preflight(x, stage, 10 * 2**20, edges=1, regulons=1), 0)
        with self.assertRaises(MemoryError):
            expression_preflight(x, 'grn', 407)
        a = expression_preflight(x, 'ctx', 10 * 2**20)
        b = expression_preflight(x, 'ctx', 10 * 2**20, mask_dropouts=False)
        self.assertEqual(b - a, 2 * 8 * 2)

    def test_only_selected_correlations_match_full_matrix(self):
        from sctidy.regulon._pyscenic_native import add_correlation
        x = pd.DataFrame(np.random.default_rng(19).normal(size=(31, 11)))
        x.columns = list('abcdefghijk')
        x['k'] = 0.
        edges = pd.DataFrame(dict(TF=list('adack'), target=list('efeca'), importance=1.))
        with np.errstate(invalid='ignore'):
            full = pd.DataFrame(np.corrcoef(x.values.T), index=x.columns, columns=x.columns)
        expected = [full.loc[a, b] for a, b in zip(edges.TF, edges.target)]
        with patch.object(np, 'corrcoef', side_effect=AssertionError('quadratic workspace')):
            got = add_correlation(edges, x)
        np.testing.assert_allclose(got.rho, expected, atol=1e-14)

    def test_sparse_never_densifies(self):
        for format in ('csr', 'csc', 'coo'):
            x = sparse.eye(10, format=format)
            data = x.data.copy()
            with patch.object(x, 'toarray', side_effect=AssertionError('densified')):
                for call in calls(x, 1):
                    with self.assertRaises(MemoryError):
                        call()
                for call in calls(x, 10 * 2**20):
                    with self.assertRaisesRegex(TypeError, 'sparse'):
                        call()
            np.testing.assert_array_equal(x.data, data)

    def test_strict_budget_all_entries(self):
        for budget in (True, np.bool_(False), '1', 1j, [], 1.5, np.nan, np.inf, -np.inf, 0, -1):
            for call in calls(fixture(), budget):
                with self.subTest(budget=budget), self.assertRaises((TypeError, ValueError)):
                    call()
        for budget in (2**20, np.int64(2**21)):
            self.assertGreater(expression_preflight(fixture(), 'grn', budget), 0)

    def test_dtype_rejection_without_conversion(self):
        for dtype in (object, bool, complex, 'Int64', 'Float64', pd.SparseDtype(float)):
            x = pd.DataFrame([[1, 2], [3, 4]], columns=['TF', 'g']).astype(dtype)
            for call in calls(x, 10 * 2**20):
                with patch.object(pd.DataFrame, 'to_numpy', side_effect=AssertionError('converted')):
                    with self.assertRaises(TypeError):
                        call()

    def test_overflow_safe_shape_arithmetic(self):
        self.assertEqual(dense_bytes((np.int64(2**62), np.int64(2**62)), 8), 2**127)
        for shape in ((-1, 2), (True, 2), (1, 2, 3)):
            with self.assertRaises((TypeError, ValueError)):
                dense_bytes(shape, 8)
        with self.assertRaises(MemoryError):
            expression_preflight(fixture(), 'auc', 1, regulons=2**100)

    def test_none_is_noop_and_values_still_validated(self):
        self.assertIsNone(expression_preflight(object(), 'ignored', None))
        for budget in (None, 10 * 2**20):
            for invalid in (np.nan, -1, np.inf):
                x = fixture()
                x.iloc[0, 1] = invalid
                for call in calls(x, budget):
                    with self.assertRaisesRegex(ValueError, 'finite and nonnegative'):
                        call()

    def test_valid_budget_preserves_scientific_guard(self):
        for budget in (None, 10 * 2**20):
            x = fixture()
            x.iloc[0, 1] = 0.5
            for call in calls(x, budget):
                with self.assertRaisesRegex(ValueError, 'integer'):
                    call()


if __name__ == '__main__':
    unittest.main(verbosity=2)
