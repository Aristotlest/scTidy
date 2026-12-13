"""Synthetic sample-level numerical and validation contracts; no research data."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import anndata as ad
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import sparse
from statsmodels.stats.multitest import multipletests
from sctidy.stats.sample_differential_abundance import run_sample_differential_abundance as run


def fixture(paired=False):
    n = 12
    samples = pd.DataFrame({'sample_id': [f's{i:02}' for i in range(n)],
                            'condition': ['A'] * 6 + ['B'] * 6,
                            'donor': [f'd{i}' for i in range(n)],
                            'batch': ['x', 'y'] * 6,
                            'age': [20, 35, 28, 42, 31, 46] * 2})
    if paired:
        samples['donor'] = [f'd{i}' for i in range(6)] * 2
    # Positive T, negative B, and unchanged N, with genuine donor variability.
    t = [10, 14, 12, 18, 11, 15, 30, 32, 36, 33, 35, 31]
    neutral = [10, 12, 14, 9, 11, 13] * 2
    obs = []
    for s, nt, nn in zip(samples.sample_id, t, neutral):
        obs.extend((s, g) for g, count in [('T', nt), ('N', nn), ('B', 100-nt-nn)] for _ in range(count))
    frame = pd.DataFrame(obs, columns=['sample', 'kind'])
    frame.index = [f'c{i}' for i in range(len(frame))]
    frame['kind'] = pd.Categorical(frame.kind, categories=['T', 'N', 'B', 'unused'])
    return ad.AnnData(sparse.csr_matrix((len(frame), 1)), obs=frame), samples


class AbundanceTests(unittest.TestCase):
    def call(self, a=None, s=None, **kw):
        if a is None:
            a, default = fixture()
            if s is None:
                s = default
        return run(a, sample_column='sample', groupby='kind', samples=s,
                   condition='condition', biological_unit=kw.pop('biological_unit', 'donor'),
                   reference=kw.pop('reference', 'A'), contrast=kw.pop('contrast', 'B'), **kw)

    def test_independent_real_effects_and_bh(self):
        r = self.call().set_index('group')
        self.assertGreater(r.loc['T', 'coefficient'], 0)
        self.assertLess(r.loc['B', 'coefficient'], 0)
        self.assertLess(r.loc['T', 'p_value'], .001)
        self.assertGreater(r.loc['N', 'p_value'], .9)
        self.assertEqual(r.loc['unused', 'status'], 'constant_proportion')
        self.assertTrue(r.loc['unused', ['coefficient', 'p_value', 'fdr']].isna().all())
        np.testing.assert_allclose(r.loc[['T', 'N', 'B'], 'fdr'], multipletests(r.loc[['T', 'N', 'B'], 'p_value'], method='fdr_bh')[1])

    def test_direct_backend_oracle_covariates_and_reversal(self):
        a, s = fixture()
        r = self.call(a, s, categorical_covariates=['batch'], numeric_covariates=['age']).set_index('group')
        x = np.column_stack([np.ones(12), np.r_[np.zeros(6), np.ones(6)], (s.batch == 'y').astype(float), s.age])
        p = np.array([10, 14, 12, 18, 11, 15, 30, 32, 36, 33, 35, 31])/100
        f = sm.OLS(np.arcsin(np.sqrt(p)), x).fit(cov_type='HC3', use_t=True)
        np.testing.assert_allclose(r.loc['T', ['coefficient', 'standard_error', 'p_value']].astype(float), [f.params[1], f.bse[1], f.pvalues[1]], rtol=1e-11)
        np.testing.assert_allclose(r.loc['T', ['ci_low', 'ci_high']].astype(float), f.conf_int()[1])
        reverse = self.call(a, s, reference='B', contrast='A', categorical_covariates=['batch'], numeric_covariates=['age']).set_index('group')
        self.assertAlmostEqual(reverse.loc['T', 'coefficient'], -r.loc['T', 'coefficient'])
        self.assertAlmostEqual(reverse.loc['T', 'p_value'], r.loc['T', 'p_value'])

    def test_paired_oracle(self):
        a, s = fixture(True)
        r = self.call(a, s, pair_column='donor').set_index('group')
        x = np.column_stack([np.ones(12), (s.condition == 'B').astype(float), *[(s.donor == f'd{i}').astype(float) for i in range(1, 6)]])
        y = np.arcsin(np.sqrt(np.array([10,14,12,18,11,15,30,32,36,33,35,31])/100))
        f = sm.OLS(y, x).fit(cov_type='HC3', use_t=True)
        np.testing.assert_allclose(r.loc['T', ['coefficient', 'standard_error', 'p_value']].astype(float), [f.params[1], f.bse[1], f.pvalues[1]])
        self.assertEqual(r.loc['T', 'n_biological_units'], 6)

    def test_order_denominator_and_copy_safety(self):
        a, s = fixture()
        before, obs = s.copy(deep=True), a.obs.copy(deep=True)
        r = self.call(a, s)
        shuffled = a[np.arange(a.n_obs)[::-1]].copy()
        # AnnData slicing removes unused categories; preserve the declared family.
        shuffled.obs['kind'] = shuffled.obs.kind.cat.set_categories(a.obs.kind.cat.categories)
        reordered = self.call(shuffled, s.iloc[::-1])
        pd.testing.assert_frame_equal(r, reordered)
        only = self.call(a, s, groups=['T'])
        pd.testing.assert_frame_equal(r.iloc[:1].drop(columns='fdr').reset_index(drop=True), only.drop(columns='fdr'))
        self.assertAlmostEqual(only.iloc[0].fdr, only.iloc[0].p_value)
        doubled = ad.concat([a, a], index_unique='-')
        pd.testing.assert_frame_equal(r, self.call(doubled, s))
        pd.testing.assert_frame_equal(s, before)
        pd.testing.assert_frame_equal(a.obs, obs)

    def test_requested_order_with_shuffled_categorical_ids_and_exclusion(self):
        a, samples = fixture()
        expected = self.call(a, samples, groups=['unused', 'B', 'T'])
        samples.loc[len(samples)] = ['empty', 'B', 'extra', 'x', 25]
        samples = samples.sample(frac=1, random_state=11)
        samples['sample_id'] = pd.Categorical(samples.sample_id)
        actual = self.call(a, samples, groups=['unused', 'B', 'T'])
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual(actual.attrs['analysis']['declared_family'], ['unused', 'B', 'T'])
        self.assertEqual(actual.attrs['analysis']['excluded_samples'][0]['sample_id'], 'empty')

    def test_empty_exclusion_and_missing_labels(self):
        a, s = fixture()
        empty = pd.DataFrame([{'sample_id': 'empty', 'condition': 'A', 'donor': 'empty', 'batch': 'x', 'age': 30}])
        r = self.call(a, pd.concat([s, empty], ignore_index=True))
        self.assertEqual(r.attrs['analysis']['excluded_samples'], [{'sample_id': 'empty', 'reason': 'empty_denominator'}])
        a.obs.iloc[0, a.obs.columns.get_loc('kind')] = None
        with self.assertRaises(ValueError):
            self.call(a, s)
        all_r = self.call(a, s, missing='drop', denominator='all')
        labeled = self.call(a, s, missing='drop', denominator='labeled')
        self.assertNotEqual(all_r.iloc[0].mean_proportion_reference, labeled.iloc[0].mean_proportion_reference)

    def test_schema_and_covariate_failures(self):
        a, s = fixture()
        bad = [s.assign(sample_id=['s00']*12), s.rename(columns={'age': 'donor'}), s.assign(n_cells=1), s.assign(coefficient=0), s.assign(condition=['A']*12)]
        for b in bad:
            with self.subTest(columns=b.columns.tolist()), self.assertRaises(ValueError):
                self.call(a, b)
        for col, kw in [('age', {'numeric_covariates':['age']}), ('batch', {'categorical_covariates':['batch']}), ('donor', {})]:
            b = s.copy(); b.loc[0, col] = None
            with self.assertRaises(ValueError):
                self.call(a, b, **kw)
        for kw in [{'categorical_covariates':['batch','batch']}, {'numeric_covariates':['donor']}, {'groups':[]}, {'reference':'absent'}]:
            with self.assertRaises(ValueError):
                self.call(a, s, **kw)
        with self.assertRaises(ValueError):
            self.call(a, s.iloc[1:])

    def test_confounding_saturation_and_unit_leverage(self):
        a, s = fixture()
        s['batch'] = s.condition
        with self.assertRaisesRegex(ValueError, 'rank deficient'):
            self.call(a, s, categorical_covariates=['batch'])
        s['age'] = 1
        with self.assertRaisesRegex(ValueError, 'rank deficient'):
            self.call(a, s, numeric_covariates=['age'])
        s['batch'] = s.sample_id
        with self.assertRaises(ValueError):
            self.call(a, s, categorical_covariates=['batch'])
        s['batch'] = ['singleton'] + ['other']*11
        with self.assertRaisesRegex(ValueError, 'leverage'):
            self.call(a, s, categorical_covariates=['batch'])

    def test_replication_pairs_and_technical_repeats(self):
        a, s = fixture()
        s['donor'] = ['d0']*6 + ['d1']*6
        with self.assertRaisesRegex(ValueError, 'repeated'):
            self.call(a, s)
        a, s = fixture(True)
        with self.assertRaisesRegex(ValueError, 'repeated'):
            self.call(a, s)
        for b in [s.iloc[1:], s.assign(pair=s.sample_id)]:
            aa = a[a.obs['sample'].isin(b.sample_id)]
            with self.assertRaises(ValueError):
                self.call(aa, b, pair_column='pair' if 'pair' in b else 'donor')
        b = s.copy(); b.loc[1, 'donor'] = 'd0'
        with self.assertRaises(ValueError):
            self.call(a, b, pair_column='donor')
        b = s.copy(); b['pair'] = b.donor
        self.assertTrue((self.call(a, b, pair_column='pair').n_biological_units == 6).all())
        small = s.iloc[[0,6]]
        with self.assertRaisesRegex(ValueError, 'at least 2'):
            self.call(a[a.obs['sample'].isin(small.sample_id)], small, pair_column='donor')

    def test_constants_zero_one_and_deterministic_fit(self):
        a, s = fixture()
        a.obs['kind'] = pd.Categorical(['T']*a.n_obs, categories=['T','zero'])
        r = self.call(a, s)
        self.assertEqual(r.status.tolist(), ['constant_proportion']*2)
        self.assertTrue(r.p_value.isna().all())
        a.obs['kind'] = np.where(a.obs['sample'].isin(s.sample_id[:6]), 'T', 'B')
        r = self.call(a, s)
        self.assertEqual(set(r.status), {'zero_residual_variance'})
        self.assertTrue(r.p_value.isna().all())

    def test_paired_time_varying_covariate_oracle(self):
        a, s = fixture(True)
        s['time_cov'] = [1, 3, 2, 5, 4, 8, 2, 5, 3, 4, 7, 9]
        r = self.call(a, s, pair_column='donor', numeric_covariates=['time_cov']).set_index('group')
        x = np.column_stack([np.ones(12), (s.condition == 'B').astype(float), *[(s.donor == f'd{i}').astype(float) for i in range(1, 6)], s.time_cov])
        y = np.arcsin(np.sqrt(np.array([10,14,12,18,11,15,30,32,36,33,35,31])/100))
        f = sm.OLS(y, x).fit(cov_type='HC3', use_t=True)
        np.testing.assert_allclose(r.loc['T', ['coefficient','standard_error','p_value']].astype(float), [f.params[1],f.bse[1],f.pvalues[1]])
        with self.assertRaisesRegex(ValueError, 'rank deficient'):
            self.call(a, s, pair_column='donor', numeric_covariates=['age'])

    def test_all_na_empty_and_insufficient_independent_units(self):
        a, s = fixture()
        a.obs['kind'] = pd.Categorical([None]*a.n_obs, categories=['T'])
        r = self.call(a, s, missing='drop', denominator='all')
        self.assertEqual(r.iloc[0].status, 'constant_proportion')
        with self.assertRaises(ValueError):
            self.call(a, s, missing='drop', denominator='labeled')
        a, s = fixture()
        small = s.iloc[[0,6,7]]
        with self.assertRaisesRegex(ValueError, 'at least 2'):
            self.call(a[a.obs['sample'].isin(small.sample_id)], small)
        for values in [[True]*12, [np.inf]*12, ['1']*12, [1j]*12]:
            with self.assertRaises(ValueError):
                self.call(a, s.assign(age=values), numeric_covariates=['age'])
        # The input role declaration is essential: no API can identify disguised
        # technical libraries if the user supplies fabricated unique donors.

    def test_empty_pair_member_not_dropped(self):
        a, s = fixture(True)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.call(a[a.obs['sample'] != 's00'], s, pair_column='donor')


if __name__ == '__main__':
    unittest.main()
