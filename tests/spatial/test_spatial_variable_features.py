"""Synthetic numerical and contract tests; R oracle is offline, not a dependency."""
import copy
import unittest
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.spatial.variable_features import find_spatially_variable_features as find


class MarkVariogramTests(unittest.TestCase):
    def setUp(self):
        coords = np.array([(x, y) for y in range(9) for x in range(9)], dtype=float)
        self.a = ad.AnnData(np.column_stack([coords[:, 0], coords.sum(axis=1) % 2,
                                             (coords[:, 0] == 0).astype(float)]))
        self.a.var_names = ['gradient', 'checker', 'zero']
        self.a.obs['library'] = pd.Categorical(['one'] * 81)
        self.a.obs['missing'] = np.nan
        self.a.layers['counts'] = sparse.csr_matrix(self.a.X)
        self.a.obsm['spatial'] = coords
        self.a.uns['nested'] = {'zero': 0, 'missing': None}
        self.kw = dict(source='X', features=list(self.a.var_names), coordinate_key='spatial',
                       library_column='library', library='one', units='grid', r_metric=1)

    def call(self, a=None, **kw):
        return find(self.a if a is None else a, **(self.kw | kw))

    def test_real_seurat_oracle(self):
        # Seurat 5.4.0 / spatstat.explore 3.6-0; 81-point synthetic grid.
        expected = [0.037505, 2.000061, 0.316445]
        np.testing.assert_allclose(self.call().r_metric, expected, atol=5e-7, rtol=0)
        self.assertEqual(self.call(n_features=1)['rank'].tolist(), [1, 3, 2])
        self.assertEqual(self.call(n_features=1).spatially_variable.tolist(), [True, False, False])

    def test_irregular_real_oracle(self):
        i = np.arange(1, 91)
        xy = np.column_stack([(i*np.sqrt(2)) % 9, (i*np.sqrt(3)) % 8])
        a = ad.AnnData(np.column_stack([np.sin(xy[:, 0])+xy[:, 1]/3,
                                        (i % 7 == 0).astype(float), np.cos(xy[:, 1]*2)]))
        a.var_names = ['a', 'b', 'c']; a.obs['library'] = 'one'; a.obsm['spatial'] = xy
        expected = [[.010487, 1.139746, .219056], [.017107, 1.152200, .271902],
                    [.117168, .603780, 1.733040], [.414063, .678554, 1.243084]]
        for r, e in zip([0, .4, 1.2, 5], expected):
            out = self.call(a, features=['a', 'b', 'c'], r_metric=r)
            np.testing.assert_allclose(out.r_metric, e, rtol=0, atol=5e-7)
            self.assertLessEqual(out.r_used.iloc[0], out.attrs['r_max'])

    def test_empty_distance_tail_is_na_not_fft_noise(self):
        with self.assertWarns(RuntimeWarning):
            out = self.call(r_metric=0)
        self.assertEqual(out.status.tolist(), ['insufficient_density'] * 3)
        self.assertTrue(out.r_metric.isna().all())

    def test_sparse_and_nonmutation(self):
        before = self.a.copy(); metadata = copy.deepcopy(self.a.uns)
        dense = self.call(); sp = self.call(source='layer:counts')
        np.testing.assert_allclose(dense.r_metric, sp.r_metric, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(self.a.X, before.X)
        self.assertEqual((self.a.layers['counts'] != before.layers['counts']).nnz, 0)
        pd.testing.assert_frame_equal(self.a.obs, before.obs)
        pd.testing.assert_frame_equal(self.a.var, before.var)
        np.testing.assert_array_equal(self.a.obsm['spatial'], before.obsm['spatial'])
        self.assertEqual(self.a.uns, metadata)

    def test_missing_constant_and_zero(self):
        self.a.X[:, 0] = 0; self.a.X[0, 1] = np.nan
        with self.assertWarns(RuntimeWarning):
            out = self.call()
        self.assertEqual(out.status.tolist(), ['constant', 'nonfinite', 'ok'])
        self.assertTrue(out.r_metric.iloc[:2].isna().all())
        self.assertTrue(out.spatially_variable.iloc[:2].isna().all())
        self.assertTrue(np.isfinite(out.r_metric.iloc[2]))
        self.assertTrue(np.isnan(self.a.X[0, 1]))

    def test_constant_decimal_cannot_outrank_gradient(self):
        for value in (.1, .2, .7):
            self.a.X[:, 2] = value
            with self.assertWarns(RuntimeWarning):
                result = self.call(n_features=1)
            self.assertEqual(result.status.iloc[2], 'constant')
            self.assertTrue(pd.isna(result['rank'].iloc[2]))
            self.assertEqual(result['rank'].iloc[0], 1)

    def test_population_variance_and_affine_marks(self):
        original = self.call().r_metric.to_numpy()
        self.a.X = self.a.X * -3 + 7
        np.testing.assert_allclose(self.call().r_metric, original, atol=1e-13)

    def test_selection_and_ties(self):
        self.a.X[:, 1] = self.a.X[:, 0]
        out = self.call(features=['checker', 'gradient'], n_features=0)
        self.assertEqual(out['rank'].tolist(), [1, 2])
        self.assertEqual(out.spatially_variable.tolist(), [False, False])
        self.a.raw = self.a.copy()
        np.testing.assert_allclose(self.call(source='raw').r_metric, self.call().r_metric)

    def test_explicit_single_library(self):
        other = self.a.copy(); other.obs['library'] = 'two'; other.obsm['spatial'] += 100
        combined = ad.concat([self.a, other], index_unique='-')
        combined.X[81:, :] = np.nan
        np.testing.assert_allclose(self.call(combined).r_metric, self.call().r_metric)
        self.assertEqual(self.call(combined).n_obs.tolist(), [81]*3)

    def test_negative_options(self):
        for kw in [dict(source=None), dict(source='counts'), dict(features=[]),
                   dict(features=['unknown']), dict(features=['zero', 'zero']),
                   dict(units=''), dict(library='unknown'), dict(library=None),
                   dict(library_column='absent'), dict(coordinate_key='absent'),
                   dict(r_metric=-1), dict(r_metric=True), dict(r_metric=np.inf),
                   dict(n_features=True), dict(max_pairs=1)]:
            with self.subTest(kw=kw), self.assertRaises((ValueError, TypeError)):
                self.call(**kw)

    def test_negative_geometry(self):
        for kind in ['coincident', 'flat', 'nonfinite', '3d', 'nopairs']:
            a = self.a.copy()
            if kind == 'coincident': a.obsm['spatial'][0] = a.obsm['spatial'][1]
            if kind == 'flat': a.obsm['spatial'][:, 1] = 0
            if kind == 'nonfinite': a.obsm['spatial'][0, 0] = np.nan
            if kind == '3d': a.obsm['spatial'] = np.ones((81, 3))
            if kind == 'nopairs':
                a = a[:3].copy(); a.obsm['spatial'] = np.array([[0.,0.], [1.,0.], [0.,1.]])
            with self.subTest(kind=kind), self.assertRaises(ValueError): self.call(a)

    def test_wrapper_and_detached_result(self):
        from sctidy.core.tidy_object import sctidy_object
        out = self.call(sctidy_object(self.a))
        self.assertIs(type(out), pd.DataFrame)
        out.iloc[0, 0] = 'changed'
        self.assertEqual(self.a.var_names[0], 'gradient')


if __name__ == '__main__':
    unittest.main()
