"""Synthetic native-backend and input-contract tests."""
import random
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
try:  # upstream scikit-fuzzy is an optional oracle only
    from skfuzzy.cluster import cmeans
except ModuleNotFoundError:
    cmeans = None

from sctidy.stats.timecourse_analysis import run_mfuzz


def fixture():
    return pd.DataFrame([
        [-2, -1, 0, 1, 2], [-3, -1, 0, 2, 4], [-1, -.7, .2, 1, 3],
        [3, 2, 0, -1, -2], [2, 1, .1, -.5, -3], [4, 1, 0, -2, -4],
        [0, 2, 3, 2, 0], [0, 1, 2, 1, 0], [1, 0, 1, 0, 1],
        [0, 0, 0, 0, 0], [4, 4, 4, 4, 4]],
        index=[f"g{i}" for i in range(11)], columns=["t10", "t2", "t0", "t9", "t1"], dtype=float)


class TestMfuzz(unittest.TestCase):
    @unittest.skipIf(cmeans is None, 'optional upstream scikit-fuzzy (oracle) not installed')
    def test_direct_oracle(self):
        x = fixture()
        out = run_mfuzz(x, n_clusters=3, m=2, random_seed=77)
        state = np.random.get_state()
        try:
            oracle = cmeans(out['standardized'].to_numpy().T, 3, 2, 1e-5, 1000, seed=77)
        finally:
            np.random.set_state(state)
        np.testing.assert_allclose(out['centers'], oracle[0], rtol=0, atol=0)
        np.testing.assert_allclose(out['membership'], oracle[1].T, rtol=0, atol=0)
        np.testing.assert_allclose(out['diagnostics']['objective'], oracle[4], rtol=0, atol=0)
        self.assertEqual(out['diagnostics']['fpc'], oracle[6])
        self.assertTrue(out['diagnostics']['converged'])

    def test_standardization_m_and_soft_partition(self):
        out = run_mfuzz(fixture(), n_clusters=3)
        x = fixture().iloc[:9]
        z = (x.to_numpy() - x.to_numpy().mean(1)[:, None]) / x.to_numpy().std(1, ddof=1)[:, None]
        np.testing.assert_allclose(out['standardized'], z)
        expected = 1 + (1418/9+22.05)*5**(-2) + (12.33/9+.243)*5**(-.0406*np.log(9)-.1134)
        self.assertEqual(out['diagnostics']['m'], expected)
        self.assertEqual(out['diagnostics']['m_method'], 'Schwammle-Jensen')
        u = out['membership'].to_numpy()
        self.assertTrue(np.all((u >= 0) & (u <= 1)))
        np.testing.assert_allclose(u.sum(1), 1)
        self.assertAlmostEqual(out['diagnostics']['fpc'], np.sum(u*u)/9)
        self.assertGreaterEqual(out['diagnostics']['fpc'], 1/3)
        self.assertLessEqual(out['diagnostics']['fpc'], 1)
        self.assertTrue(np.any((u > .1) & (u < .9)))
        self.assertEqual(list(out['expression'].columns), list(x.columns))
        self.assertEqual(list(out['excluded_features'].index), ['g9', 'g10'])
        self.assertEqual(out['expression'].loc['g0', 't0'], 0)
        self.assertLess(out['expression'].loc['g0', 't10'], 0)

    @unittest.skipIf(cmeans is None, 'optional upstream scikit-fuzzy (oracle) not installed')
    def test_seed_repeat_input_and_rng_restoration(self):
        x = fixture(); before = x.copy(deep=True)
        npstate = np.random.get_state(); pyst = random.getstate()
        a = run_mfuzz(x, n_clusters=3, m=2, random_seed=9)
        after = np.random.get_state()
        self.assertEqual(npstate[0], after[0]); np.testing.assert_array_equal(npstate[1], after[1]); self.assertEqual(npstate[2:], after[2:])
        self.assertEqual(pyst, random.getstate())
        b = run_mfuzz(x, n_clusters=3, m=2, random_seed=9)
        assert_frame_equal(a['membership'], b['membership'])
        assert_frame_equal(x, before)
        with patch('sctidy._vendor.fcm.cmeans', wraps=cmeans) as backend:
            run_mfuzz(x, n_clusters=3, m=2, random_seed=456)
            self.assertEqual(backend.call_args.kwargs['seed'], 456)

    def test_core_strict_and_argmax(self):
        first = run_mfuzz(fixture(), n_clusters=3, m=2)
        threshold = float(first['clusters']['membership'].iloc[0])
        out = run_mfuzz(fixture(), n_clusters=3, m=2, min_membership=threshold)
        self.assertNotIn('g0', out['core_genes'].index)
        u = out['membership'].to_numpy()
        np.testing.assert_array_equal(out['clusters']['cluster'], u.argmax(1)+1)
        self.assertEqual(set(out['core_genes'].index), set(out['clusters'].index[u.max(1)>threshold]))
        self.assertEqual(len(out['expression']), 9)
        self.assertEqual(len(out['membership']), 9)

    def test_missing_and_bad_dtypes(self):
        for val in [np.nan, np.inf, -np.inf]:
            x = fixture(); x.iloc[0, 0] = val
            with self.subTest(val=val), self.assertRaises(ValueError):
                run_mfuzz(x, n_clusters=3)
        for x in [fixture().astype(bool), fixture().astype(complex), fixture().astype(str)]:
            with self.assertRaises(TypeError): run_mfuzz(x, n_clusters=3)
        x = fixture().astype('Float64'); x.iloc[0, 0] = pd.NA
        with self.assertRaises(ValueError): run_mfuzz(x, n_clusters=3)

    def test_ids(self):
        for axis in [0, 1]:
            for bad in ['duplicate', 'empty', 'missing']:
                x = fixture(); ids = list(x.index if axis == 0 else x.columns)
                ids[0] = ids[1] if bad == 'duplicate' else ('' if bad == 'empty' else None)
                if axis == 0: x.index = ids
                else: x.columns = ids
                with self.subTest(axis=axis, bad=bad), self.assertRaises(ValueError):
                    run_mfuzz(x, n_clusters=3)

    def test_parameters(self):
        for kwargs in [dict(n_clusters=1), dict(n_clusters=True), dict(n_clusters=9),
                       dict(n_clusters=3.0), dict(m=1), dict(m=np.inf), dict(m=True),
                       dict(random_seed=-1), dict(random_seed=2**32), dict(random_seed=True), dict(max_iter=0),
                       dict(error=0), dict(error=np.nan), dict(min_membership=-.1),
                       dict(min_membership=1.1), dict(max_memory_bytes=0), dict(max_memory_bytes=1.5)]:
            args = dict(n_clusters=3); args.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_mfuzz(fixture(), **args)
        for x in [fixture().iloc[:0], fixture().iloc[:, :1], fixture().iloc[9:]]:
            with self.assertRaises(ValueError): run_mfuzz(x, n_clusters=2)
        with self.assertRaises(TypeError): run_mfuzz(np.ones((5, 3)), n_clusters=2)

    def test_memory_check_precedes_conversion_and_backend(self):
        x = fixture()
        with patch.object(pd.DataFrame, 'to_numpy', side_effect=AssertionError('copy too early')), patch('sctidy._vendor.fcm.cmeans', side_effect=AssertionError('backend too early')):
            with self.assertRaises(MemoryError):
                run_mfuzz(x, n_clusters=3, max_memory_bytes=1)
        out = run_mfuzz(x, n_clusters=3, m=2, max_memory_bytes=2 * 1024 ** 2)
        self.assertLess(out['diagnostics']['estimated_array_bytes'], 2*1024**2)

    def test_nonconvergence(self):
        with self.assertWarnsRegex(RuntimeWarning, 'max_iter'):
            out = run_mfuzz(fixture(), n_clusters=3, m=2, max_iter=1)
        self.assertFalse(out['diagnostics']['converged'])
        self.assertEqual(out['diagnostics']['iterations'], 1)

    def test_numerical_failure_and_rng_restore(self):
        x = fixture(); x.iloc[0] = [1e308, -1e308, 1e308, -1e308, 0]
        with self.assertRaisesRegex(ValueError, 'overflow/underflow'):
            run_mfuzz(x, n_clusters=3)
        x = fixture(); x.iloc[0] = [1e-300, 2e-300, 3e-300, 4e-300, 5e-300]
        with self.assertRaises(ValueError): run_mfuzz(x, n_clusters=3)
        state = np.random.get_state()
        with self.assertRaisesRegex(ValueError, 'underflow'):
            run_mfuzz(fixture(), n_clusters=3, m=1e6)
        now = np.random.get_state()
        np.testing.assert_array_equal(state[1], now[1]); self.assertEqual(state[2:], now[2:])
        with patch('sctidy._vendor.fcm.cmeans', side_effect=RuntimeError('native failure')):
            with self.assertRaises(RuntimeError): run_mfuzz(fixture(), n_clusters=3, m=2)
        np.testing.assert_array_equal(state[1], np.random.get_state()[1])

    @unittest.skipIf(cmeans is None, 'optional upstream scikit-fuzzy (oracle) not installed')
    def test_ties_and_threshold_endpoints(self):
        def tied(*args, **kwargs):
            result = list(cmeans(*args, **kwargs))
            result[1][:] = 1 / 3
            result[6] = float(np.sum(result[1]**2) / result[1].shape[1])
            return tuple(result)
        with patch('sctidy._vendor.fcm.cmeans', side_effect=tied):
            out = run_mfuzz(fixture(), n_clusters=3, m=2, min_membership=1/3)
        self.assertTrue((out['clusters']['cluster'] == 1).all())
        self.assertTrue(out['core_genes'].empty)
        out = run_mfuzz(fixture(), n_clusters=3, m=2, min_membership=0)
        self.assertEqual(len(out['core_genes']), 9)
        out = run_mfuzz(fixture(), n_clusters=3, m=2, min_membership=1)
        self.assertTrue(out['core_genes'].empty)

    @unittest.skipIf(cmeans is None, 'optional upstream scikit-fuzzy (oracle) not installed')
    def test_default_m_direct_oracle(self):
        out = run_mfuzz(fixture(), n_clusters=3, random_seed=912)
        state = np.random.get_state()
        try:
            expected = cmeans(out['standardized'].to_numpy().T, 3,
                              out['diagnostics']['m'], 1e-5, 1000, seed=912)
        finally:
            np.random.set_state(state)
        np.testing.assert_array_equal(out['centers'], expected[0])
        np.testing.assert_array_equal(out['membership'], expected[1].T)
        np.testing.assert_array_equal(out['diagnostics']['objective'], expected[4])
        self.assertEqual(out['diagnostics']['fpc'], expected[6])

    @unittest.skipIf(cmeans is None, 'optional upstream scikit-fuzzy (oracle) not installed')
    def test_backend_invalid_partition(self):
        def invalid(*args, **kwargs):
            result = list(cmeans(*args, **kwargs)); result[1][0, 0] = np.nan
            return tuple(result)
        with patch('sctidy._vendor.fcm.cmeans', side_effect=invalid):
            with self.assertRaisesRegex(ValueError, 'partition'):
                run_mfuzz(fixture(), n_clusters=3, m=2)

    def test_min_std_cluster_summary_and_parameters(self):
        x = fixture()
        x.loc["g11"] = 0.1  # constant row whose float SD is a nonzero rounding residue
        base = run_mfuzz(x, n_clusters=3, m=2, random_seed=77)
        self.assertEqual(base['excluded_features'].to_dict('index'),
                         {g: {'reason': 'constant'} for g in ('g9', 'g10', 'g11')})
        summary = base['cluster_summary']
        self.assertEqual(list(summary.columns), ['cluster', 'n_genes', 'n_core_genes'])
        self.assertEqual(summary['cluster'].tolist(), [1, 2, 3])
        clusters = base['clusters']
        self.assertEqual(summary['n_genes'].tolist(),
                         [int((clusters['cluster'] == k).sum()) for k in (1, 2, 3)])
        self.assertEqual(summary['n_core_genes'].tolist(),
                         [int(((clusters['cluster'] == k) & clusters['is_core']).sum()) for k in (1, 2, 3)])
        self.assertEqual(base['parameters'], {'cluster_count': 3, 'min_std': 0.0, 'min_membership': 0.6,
                                              'fuzzifier': 2.0, 'random_seed': 77})
        sd = x.std(axis=1, ddof=1)
        cut = float(sd.loc["g8"])  # g8 has the smallest nonzero SD; keep <- sd > min_std drops it
        out = run_mfuzz(x, n_clusters=3, m=2, min_std=cut)
        self.assertEqual(out['excluded_features'].loc[list(sd.index[(sd <= cut) & (sd > 1e-12)]), 'reason'].unique().tolist(),
                         ['sd <= min_std'])
        self.assertNotIn("g8", out['expression'].index)
        self.assertTrue((sd.loc[out['expression'].index] > cut).all())
        self.assertEqual(out['parameters']['min_std'], cut)
        for bad in (-1, float('nan'), True):
            with self.assertRaisesRegex(ValueError, 'min_std'):
                run_mfuzz(x, n_clusters=3, min_std=bad)


if __name__ == '__main__':
    unittest.main()
