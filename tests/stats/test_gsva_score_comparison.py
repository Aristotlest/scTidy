"""Vendored-limma backend contracts for compare_score_conditions (inmoose only as optional oracle)."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import patsy
import pytest
from statsmodels.stats.multitest import multipletests

from sctidy._vendor import limma as vendored_limma
from sctidy._vendor.limma import contrasts_fit, e_bayes, lm_fit
from sctidy.stats.gsva_analysis import compare_score_conditions


def _design(m, paired):
    frame = {'effect': (m.condition == '001').astype(float).to_numpy(), 'subject': pd.Categorical(m.unit).codes}
    x = patsy.dmatrix('1 + C(subject) + effect' if paired else '1 + effect', frame)
    c = pd.DataFrame(0., index=x.design_info.column_names, columns=['effect'])
    c.loc['effect'] = 1
    return x, c


class TestScoreComparison(unittest.TestCase):
    def setUp(self):
        self.y = pd.DataFrame(np.random.default_rng(92).normal(size=(60, 8)),
                              index=[f'p{i}' for i in range(60)], columns=[f's{i}' for i in range(8)])
        self.y.iloc[:10, 4:] += 1
        self.y.loc['zero'] = 0.
        self.y.loc['constant'] = 2.
        self.m = pd.DataFrame({'condition': ['NA'] * 4 + ['001'] * 4,
                               'unit': [f'u{i}' for i in range(8)]}, index=self.y.columns)

    def call(self, y=None, m=None, **kw):
        options = dict(condition='condition', biological_unit='unit', reference='NA', contrast='001', design='independent')
        options.update(kw)
        return compare_score_conditions(self.y if y is None else y, sample_metadata=self.m if m is None else m, **options)

    def oracle(self, y, m, paired=False):
        x, c = _design(m, paired)
        return contrasts_fit(lm_fit(np.asarray(y, dtype=float), design=np.asarray(x)), contrasts=c.to_numpy())

    def test_direct_backend_constants_bh_unchanged_reorder(self):
        y, m = self.y.copy(deep=True), self.m.copy(deep=True)
        result = self.call(m=m.iloc[::-1])
        native = e_bayes(self.oracle(y, m), trend=False, robust=False)
        for name, key in [('effect', 'coefficients'), ('t', 't'), ('p_value', 'p_value'), ('log_odds', 'lods'), ('df_residual', 'df_residual')]:
            np.testing.assert_allclose(result['statistics'][name], np.asarray(native[key]).ravel(), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(result['statistics']['fdr'], multipletests(np.asarray(native['p_value']).ravel(), method='fdr_bh')[1])
        self.assertTrue(np.isfinite(result['statistics'].loc[['zero', 'constant'], 'p_value']).all())
        self.assertEqual(result['parameters']['backend'], 'sctidy._vendor.limma')
        pd.testing.assert_frame_equal(self.y, y)
        pd.testing.assert_frame_equal(self.m, m)
        pd.testing.assert_frame_equal(result['statistics'], self.call()['statistics'])

    def test_na_masks_single_shared_prior_and_subset_oracle(self):
        y = self.y.copy()
        y.iloc[0:5, 0] = np.nan
        y.iloc[5:10, 5] = np.nan
        y.loc['all_missing'] = np.nan
        y.loc['insufficient'] = [0, np.nan, np.nan, np.nan, 1, 2, 3, 4]
        with patch.object(vendored_limma, 'e_bayes', wraps=e_bayes) as eb:
            result = self.call(y=y)
        self.assertEqual(eb.call_count, 1)
        merged = eb.call_args.args[0]
        self.assertNotIn('design', merged)
        coef = np.asarray(merged['coefficients'])[:, 0]
        # Rebuild all rows from independent complete-subset fits.
        for mask in [np.array([False] + [True] * 7), np.array([True] * 5 + [False, True, True]), np.ones(8, dtype=bool)]:
            ids = [i for i in y.index if np.array_equal(np.isfinite(y.loc[i]), mask)]
            fit = self.oracle(y.loc[ids, mask], self.m.loc[mask])
            np.testing.assert_allclose(result['statistics'].loc[ids, 'effect'], np.asarray(fit['coefficients'])[:, 0])
            np.testing.assert_allclose(result['statistics'].loc[ids, 'df_residual'], fit['df_residual'])
            rows = [int(np.flatnonzero(coef == v)[0]) for v in result['statistics'].loc[ids, 'effect']]
            np.testing.assert_allclose(np.asarray(merged['stdev_unscaled'])[rows, 0], np.asarray(fit['stdev_unscaled'])[:, 0])
            np.testing.assert_allclose(np.asarray(merged['sigma'])[rows], fit['sigma'])
        for name in ['all_missing', 'insufficient']:
            self.assertFalse(result['support'].loc[name, 'eligible'])
            self.assertTrue(result['statistics'].loc[name, ['t', 'p_value', 'fdr']].isna().all())
        p = result['statistics'].p_value
        np.testing.assert_allclose(result['statistics'].loc[p.notna(), 'fdr'], multipletests(p.dropna(), method='fdr_bh')[1])

    def test_varying_residual_df_matches_frozen_r_limma(self):
        # Frozen R limma 3.62.2 eBayes() on the same merged fit (coefficients,
        # stdev.unscaled, sigma, df.residual); residual df varies by NA mask.
        y = self.y.copy()
        y.iloc[0:5, 0] = np.nan
        y.iloc[5:10, 5] = np.nan
        result = self.call(y=y)
        # rtol 1e-10: df_prior comes from an iterative trigamma inversion whose last
        # bits vary with the CPU (1.03e-12 relative seen on a GitHub runner).
        np.testing.assert_allclose(result['parameters']['prior']['df_prior'], 3.73486474876503, rtol=1e-10)
        np.testing.assert_allclose(result['parameters']['prior']['s2_prior'], 0.284103243524787, rtol=1e-10)
        np.testing.assert_allclose(result['statistics'].t.iloc[:3], [4.883469906737, 0.459462071943943, 2.16804977346989],
                                   rtol=1e-10)

    def test_paired_direction_df_missing_pairs(self):
        m = self.m.copy()
        m['unit'] = ['001', 'NA', 'u2', 'u3'] * 2
        result = self.call(m=m, design='paired')
        native = e_bayes(self.oracle(self.y, m, paired=True))
        np.testing.assert_allclose(result['statistics'].t, np.asarray(native['t']).ravel())
        np.testing.assert_allclose(result['statistics'].df_residual, 3)
        np.testing.assert_allclose(result['statistics'].effect, (self.y.iloc[:, 4:].to_numpy() - self.y.iloc[:, :4].to_numpy()).mean(axis=1), atol=1e-12)
        y = self.y.copy(); y.iloc[0, 0] = np.nan
        result = self.call(y=y, m=m, design='paired')
        mask = np.array([False, True, True, True] * 2)
        subset = self.oracle(y.iloc[[0], mask], m.loc[mask], paired=True)
        self.assertEqual(len(result['parameters']['prior']['s2_prior'].reshape(-1)), 1)
        np.testing.assert_allclose(result['statistics'].loc['p0', 'effect'], np.asarray(subset['coefficients'])[0, 0])
        self.assertEqual(result['statistics'].loc['p0', 'df_residual'], 2)
        self.assertEqual(result['support'].loc['p0', 'n_pairs'], 3)
        with self.assertRaises(ValueError):
            self.call(y=self.y.iloc[:, 1:], m=m.iloc[1:], design='paired')

    def test_single_sample_descriptive_technical_repeats(self):
        y = self.y.iloc[:, [0, 4]]; m = self.m.loc[y.columns]
        with self.assertRaises(ValueError):
            self.call(y=y, m=m)
        out = self.call(y=y, m=m, descriptive=True)
        self.assertTrue(out['statistics'][['t', 'p_value', 'fdr']].isna().all().all())
        self.assertTrue(out['statistics'].effect.notna().all())
        m = self.m.copy(); m.iloc[1, 1] = m.iloc[0, 1]
        with self.assertRaises(ValueError): self.call(m=m)
        out = self.call(descriptive=True)
        self.assertTrue(out['statistics'].p_value.isna().all())

    def test_single_eligible_pathway_no_duplicate_in_prior(self):
        y = self.y.iloc[[0]].copy()
        with patch.object(vendored_limma, 'e_bayes', wraps=e_bayes) as eb:
            out = self.call(y=y)
        self.assertEqual(len(eb.call_args.args[0]['coefficients']), 1)
        self.assertEqual(eb.call_count, 1)
        np.testing.assert_allclose(out['statistics'].effect, y.iloc[:, 4:].mean(axis=1) - y.iloc[:, :4].mean(axis=1))
        self.assertTrue(np.isfinite(out['statistics'].p_value).all())

    def test_validation_and_resource_preflight(self):
        with patch.object(vendored_limma, 'lm_fit', side_effect=AssertionError('must not call backend')):
            with self.assertRaises(MemoryError): self.call(max_memory_bytes=104)
            with self.assertRaises(ValueError): self.call(m=self.m.iloc[:-1])
            y = self.y.copy(); y.iloc[0, 0] = np.inf
            with self.assertRaises(ValueError): self.call(y=y)
            with self.assertRaises(TypeError): self.call(y=self.y.astype(bool))
        y = self.y.copy(); y.iloc[:] = np.nan
        out = self.call(y=y)
        self.assertEqual(len(out['statistics']), len(y))
        self.assertTrue(out['statistics'].p_value.isna().all())


def _import_inmoose_limma():
    # Importing inmoose registers a pandas DataFrame accessor named 'type' (inmoose.deseq2), which
    # replaces scTidy's df.type for every later test in the process; only limma is used here.
    import pandas as pd
    before = pd.DataFrame.__dict__.get('type')
    try:
        return pytest.importorskip('inmoose.limma')
    finally:
        if before is not None:
            pd.DataFrame.type = before


@pytest.mark.parametrize('paired', [False, True])
def test_equals_inmoose_when_residual_df_is_shared(paired):
    """Former inmoose 0.8.1 backend: identical statistics when every row shares one mask."""
    inmoose = _import_inmoose_limma()
    t = TestScoreComparison()
    t.setUp()
    m = t.m.copy()
    if paired:
        m['unit'] = ['001', 'NA', 'u2', 'u3'] * 2
    result = t.call(m=m, design='paired' if paired else 'independent')['statistics']
    x, c = _design(m, paired)
    native = inmoose.eBayes(inmoose.contrasts_fit(inmoose.lmFit(t.y, design=x), contrasts=c))
    for name, v in [('effect', native.coefficients), ('t', native.t), ('p_value', native.p_value),
                    ('log_odds', native.lods), ('df_residual', native.df_residual)]:
        np.testing.assert_allclose(result[name], np.asarray(v).ravel(), rtol=1e-10, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
