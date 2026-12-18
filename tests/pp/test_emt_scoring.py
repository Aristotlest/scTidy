"""Synthetic-only production tests; no biological signature or R oracle."""
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sctidy.pp import emt_scoring as emt
from sctidy.pp.emt_scoring import score_emt_signed_z, score_emt_ks, _signed_branch as signed_branch

class ProductionTests(unittest.TestCase):
    def setUp(self):
        # Artificial IDs and numeric patterns, not biological signatures or data.
        self.x = pd.DataFrame([[0., 1., 3.], [3., 1., 0.], [0., 0., 0.]],
                              index=["toy_up", "toy_down", "toy_constant"], columns=["s0", "s1", "s2"])
        self.sig = pd.DataFrame({"gene": ["toy_down", "toy_missing", "toy_constant", "toy_up"],
                                 "sign": [-1, 1, 1, 1]})

    def zscore(self, x=None, sig=None):
        return score_emt_signed_z(self.x if x is None else x, self.sig if sig is None else sig,
                                  expression_scale="linear_nonnegative")

    def test_z_exact_transform_ddof_denominator_zero(self):
        r = self.zscore()
        np.testing.assert_allclose(r["statistics"].score, [-1, 0, 1], atol=1e-15)
        self.assertEqual(r["statistics"].n_effective.tolist(), [2]*3)
        np.testing.assert_allclose(r["statistics"].positive_contribution + r["statistics"].negative_contribution,
                                   r["statistics"].score)
        self.assertEqual(r["support"].status.tolist(), ["effective", "missing", "constant", "effective"])
        self.assertTrue(r["contributions"].loc["toy_constant"].isna().all())

    def test_z_key_join_and_input_immutability(self):
        before, sigbefore = self.x.copy(deep=True), self.sig.copy(deep=True)
        a = self.zscore()["statistics"]
        b = self.zscore(self.x.iloc[::-1], self.sig.iloc[::-1])["statistics"]
        pd.testing.assert_frame_equal(a, b)
        pd.testing.assert_frame_equal(before, self.x)
        pd.testing.assert_frame_equal(sigbefore, self.sig)

    def test_z_non_power_transform_oracle(self):
        x = self.x.copy(); x.loc["toy_up"] = [0, 2, 8]
        y = np.log2(x.loc[["toy_down", "toy_up"]].to_numpy()+1)
        expected = ((y-y.mean(axis=1, keepdims=True))/y.std(axis=1, ddof=1)[:, None] * np.array([-1, 1])[:, None]).mean(axis=0)
        np.testing.assert_allclose(self.zscore(x)["statistics"].score, expected)

    def test_z_all_constant_and_valid_zero(self):
        r = self.zscore(self.x*0)["statistics"]
        self.assertTrue(r.score.isna().all())
        self.assertEqual(set(r.status), {"all_constant"})
        self.assertEqual(self.zscore()["statistics"].score.iloc[1], 0)

    def test_invalid_and_missing(self):
        for value in (np.nan, np.inf, -1):
            x = self.x.copy(); x.iloc[0, 0] = value
            with self.assertRaises(ValueError): self.zscore(x)
        for s in (pd.concat([self.sig, self.sig.iloc[:1]]), self.sig.assign(sign=0),
                  self.sig.assign(sign=True), self.sig.assign(gene="not_measured")):
            with self.assertRaises(ValueError): self.zscore(sig=s)
        with self.assertRaises(ValueError): self.zscore(self.x.iloc[:, :1])
        with self.assertRaises(ValueError): self.zscore(self.x.astype(bool))
        with self.assertRaises(ValueError): self.zscore(self.x.astype(complex))
        with self.assertRaises(ValueError): self.zscore(self.x.set_axis(["same"]*3))
        with self.assertRaises(ValueError): score_emt_signed_z(self.x, self.sig, expression_scale="log_nonnegative")

    def ks_fixture(self):
        e = np.arange(12, dtype=float)
        m = np.arange(12, dtype=float)+20
        x = pd.DataFrame({"mes_high": np.r_[e, m], "epi_high": np.r_[m, e],
                          "all_zero": np.zeros(24), "tied_mixed": np.tile([0., 1., 1., 2.], 6)},
                         index=[f"toy_{i}" for i in range(24)])
        s = pd.DataFrame({"gene": x.index, "class": ["Epi"]*12+["Mes"]*12})
        return x, s

    def test_ks_six_fields_direct_scipy_oracle(self):
        x, s = self.ks_fixture()
        for method in ("exact", "asymp", "auto"):
            r = score_emt_ks(x, s, observation_unit="cell", expression_scale="linear_nonnegative", ks_method=method)
            for row in r["statistics"].itertuples():
                e, m = x[row.observation].iloc[:12], x[row.observation].iloc[12:]
                for a, b, alt, dc, pc in ((m, e, "two-sided", "D_two", "two_sided_p_value"),
                                          (m, e, "greater", "D_mes_epi_greater", "mes_epi_greater_p_value"),
                                          (e, m, "greater", "D_epi_mes_greater", "epi_mes_greater_p_value")):
                    oracle = ks_2samp(a, b, alternative=alt, method=method)
                    np.testing.assert_allclose([getattr(row, dc), getattr(row, pc)], [oracle.statistic, oracle.pvalue])
            scores = r["statistics"].set_index("observation").score
            self.assertEqual(scores["mes_high"], 1)
            self.assertEqual(scores["epi_high"], -1)
            self.assertEqual(scores["all_zero"], 0)
            self.assertTrue(r["statistics"].set_index("observation").loc["all_zero", "ties"])

    def test_ks_strict_branch_boundary_priority_tie(self):
        # Synthetic statistics isolate branch logic; these are not claimed KS datasets.
        cases = [((.2, .049, .8, .001), (-.2, "mes_cdf_greater_significant")),
                 ((.2, .05, .8, .049), (.8, "epi_cdf_greater_significant")),
                 ((.8, .05, .2, .05), (-.8, "nonsignificant_negative")),
                 ((.5, .5, .5, .5), (.5, "nonsignificant_positive_or_tie")),
                 ((0, 1, 0, 1), (0, "nonsignificant_positive_or_tie"))]
        for args, expected in cases: self.assertEqual(signed_branch(*args), expected)

    def test_ks_cdf_direction_from_empirical_grid(self):
        x, s = self.ks_fixture()
        r = score_emt_ks(x, s, observation_unit="sample", expression_scale="linear_nonnegative", ks_method="exact")
        for row in r["statistics"].itertuples():
            e, m = x[row.observation].iloc[:12].to_numpy(), x[row.observation].iloc[12:].to_numpy()
            grid = np.unique(np.r_[e, m])
            fe = (e[:, None] <= grid).mean(axis=0)
            fm = (m[:, None] <= grid).mean(axis=0)
            self.assertAlmostEqual(row.D_mes_epi_greater, max(0, (fm-fe).max()))
            self.assertAlmostEqual(row.D_epi_mes_greater, max(0, (fe-fm).max()))

    def test_ks_missing_empty_duplicate_class_and_reordering(self):
        x, s = self.ks_fixture()
        kw = dict(observation_unit="cell", expression_scale="linear_nonnegative", ks_method="exact")
        original = x.copy(deep=True)
        a = score_emt_ks(x, s, **kw)
        b = score_emt_ks(x.iloc[::-1], s.iloc[::-1], **kw)
        pd.testing.assert_frame_equal(a["statistics"], b["statistics"])
        pd.testing.assert_frame_equal(x, original)
        extra = pd.concat([s, pd.DataFrame({"gene": ["toy_absent"], "class": ["Mes"]})])
        self.assertEqual(score_emt_ks(x, extra, **kw)["support"].status.iloc[-1], "missing")
        for bad in (s.assign(**{"class": "unknown"}), pd.concat([s, s.iloc[:1]]), s.iloc[:12]):
            with self.assertRaises(ValueError): score_emt_ks(x, bad, **kw)
        with self.assertRaises(ValueError): score_emt_ks(x* np.nan, s, **kw)



    def test_full_input_validation_both_estimators(self):
        x, sig = self.ks_fixture()
        cases = [x.iloc[:0], x.iloc[:, :0], x.set_axis(["dup"]*len(x)),
                 x.set_axis(["dup"]*len(x.columns), axis=1),
                 x.rename(index={x.index[0]: " "}), x.rename(columns={x.columns[0]: ""}),
                 x.rename(index={x.index[0]: None}), x.rename(columns={x.columns[0]: 4}),
                 x.astype(bool), x.astype(complex), x.astype(str)]
        for value in (np.nan, np.inf, -np.inf, -1):
            bad = x.copy(); bad.iloc[-1, -1] = value; cases.append(bad)
        for bad in cases:
            with self.subTest(shape=bad.shape, dtypes=str(bad.dtypes.iloc[0]) if len(bad.columns) else "empty"):
                for scorer, signature, kw in (
                    (score_emt_signed_z, pd.DataFrame({"gene": x.index, "sign": 1}), {}),
                    (score_emt_ks, sig, dict(observation_unit="sample", ks_method="exact"))):
                    with self.assertRaises(ValueError):
                        scorer(bad, signature, expression_scale="linear_nonnegative", **kw)
        # Invalid values outside the signature still invalidate the entire expression.
        bad = self.x.copy(); bad.loc["not_in_signature"] = [0, np.nan, 0]
        with self.assertRaises(ValueError): self.zscore(bad)

    def test_signature_validation_both_estimators(self):
        x, ks = self.ks_fixture()
        for column, sig in (("sign", self.sig), ("class", ks)):
            variants = [sig.iloc[:0], sig.drop(columns=column),
                        sig.assign(gene=""), sig.assign(gene=None), sig.assign(gene=3),
                        pd.concat([sig, sig.iloc[:1]]),
                        pd.concat([sig, sig[[column]]], axis=1)]
            for value in (None, np.nan, np.inf, True, 1+1j, "invalid"):
                bad = sig.copy(); bad[column] = value; variants.append(bad)
            for bad in variants:
                with self.assertRaises(ValueError):
                    if column == "sign": self.zscore(sig=bad)
                    else: score_emt_ks(x, bad, observation_unit="cell", expression_scale="linear_nonnegative", ks_method="exact")
        with self.assertRaises(ValueError): self.zscore(sig=self.sig.assign(gene=["a", "b", "c", "d"]))
        with self.assertRaises(ValueError): self.zscore(self.x, self.sig.assign(sign=pd.NA))

    def test_explicit_options_and_memory_preflight(self):
        x, sig = self.ks_fixture()
        kw = dict(observation_unit="sample", expression_scale="linear_nonnegative", ks_method="exact")
        for key, value in (("observation_unit", "unknown"), ("expression_scale", "counts"), ("ks_method", "unknown")):
            with self.assertRaises(ValueError): score_emt_ks(x, sig, **(kw | {key: value}))
        for budget in (0, -1, True, 1.5, np.inf, np.nan, "512"):
            with self.assertRaises(ValueError): score_emt_signed_z(self.x, self.sig, expression_scale="linear_nonnegative", max_memory_bytes=budget)
        with patch.object(pd.DataFrame, "to_numpy", side_effect=AssertionError("copy before preflight")):
            with self.assertRaises(MemoryError): score_emt_signed_z(self.x, self.sig, expression_scale="linear_nonnegative", max_memory_bytes=1)
            with self.assertRaises(MemoryError): score_emt_ks(x, sig, **kw, max_memory_bytes=1)
        score_emt_signed_z(self.x, self.sig, expression_scale="linear_nonnegative", max_memory_bytes=1024 ** 2)
        with self.assertRaises(TypeError): score_emt_signed_z(self.x, self.sig)
        with self.assertRaises(TypeError): score_emt_ks(x, sig, expression_scale="linear_nonnegative", observation_unit="cell")

    def test_unequal_sides_and_real_small_nonsignificant_oracle(self):
        x = pd.DataFrame({"small": [0., 1., 2., 3., 4.]}, index=list("abcde"))
        sig = pd.DataFrame({"gene": list("abcde"), "class": ["Epi"]*2 + ["Mes"]*3})
        before, sigbefore = x.copy(deep=True), sig.copy(deep=True)
        for method in ("exact", "auto", "asymp"):
            result = score_emt_ks(x, sig, observation_unit="sample", expression_scale="log_nonnegative", ks_method=method)
            row = result["statistics"].iloc[0]
            for a, b, alt, d, p in ((x.small[2:], x.small[:2], "two-sided", "D_two", "two_sided_p_value"),
                                    (x.small[2:], x.small[:2], "greater", "D_mes_epi_greater", "mes_epi_greater_p_value"),
                                    (x.small[:2], x.small[2:], "greater", "D_epi_mes_greater", "epi_mes_greater_p_value")):
                oracle = ks_2samp(a, b, alternative=alt, method=method)
                np.testing.assert_allclose([row[d], row[p]], [oracle.statistic, oracle.pvalue])
            self.assertEqual((row.n_epi, row.n_mes), (2, 3))
            if method in ("exact", "auto"):
                self.assertGreaterEqual(row.epi_mes_greater_p_value, .05)
                self.assertEqual(row.branch, "nonsignificant_positive_or_tie")
            self.assertEqual(result["parameters"]["method_requested"], method)
            self.assertEqual(result["parameters"]["algorithm_used"], "not exposed by scipy")
        pd.testing.assert_frame_equal(x, before); pd.testing.assert_frame_equal(sig, sigbefore)

    def test_signed_unequal_sign_counts_and_single_side(self):
        x = pd.DataFrame([[0.,1.,3.], [0.,1.,3.], [3.,1.,0.]], index=list("abc"))
        x.columns = ["s0", "s1", "s2"]
        sig = pd.DataFrame({"gene": list("cab"), "sign": [-1, 1, 1]})
        r = self.zscore(x, sig)["statistics"]
        np.testing.assert_allclose(r.score, [-1, 0, 1])
        np.testing.assert_allclose(r.positive_contribution, [-2/3, 0, 2/3])
        np.testing.assert_allclose(r.negative_contribution, [-1/3, 0, 1/3])
        r = self.zscore(x, sig.assign(sign=1))["statistics"]
        np.testing.assert_array_equal(r.negative_contribution, 0)
        r = self.zscore(x*0, sig)["statistics"]
        self.assertTrue(r[["score", "positive_contribution", "negative_contribution"]].isna().all().all())
        self.assertTrue((r.n_effective == 0).all())

    def test_warning_record_and_passthrough_mock_only(self):
        # Simulates an upstream warning solely to test plumbing, not actual fallback.
        x, sig = self.ks_fixture()
        def warned(*args, **kw):
            warnings.warn("synthetic upstream warning (plumbing only)", RuntimeWarning)
            return ks_2samp(*args, **kw)
        with patch.object(emt, "ks_2samp", side_effect=warned) as call:
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                r = score_emt_ks(x, sig, observation_unit="cell", expression_scale="linear_nonnegative", ks_method="exact")
        self.assertEqual(call.call_count, 12)
        self.assertEqual(sum("synthetic upstream" in str(w.message) for w in seen), 12)
        self.assertTrue(all(len(w) == 3 for w in r["statistics"].scipy_warnings))
        self.assertEqual(r["parameters"]["method_requested"], "exact")
        self.assertNotEqual(r["parameters"]["algorithm_used"], "exact")
