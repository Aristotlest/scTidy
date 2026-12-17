"""Synthetic P2 contracts. No real data, inference or plotting."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
AVAILABLE = all(importlib.util.find_spec(x) for x in
                ('anndata', 'numpy', 'pandas', 'scipy'))
if AVAILABLE:
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from sctidy.stats.sample_analysis import summarize_composition as composition
    from sctidy.stats.sample_analysis import aggregate_pseudobulk as pseudobulk
    from sctidy.stats.sample_analysis import check_sample_design as design


def fixture():
    obs = pd.DataFrame({'sample': ['s2', 's1', 's2', 's1', 's3'],
                        'kind': pd.Categorical(['B', 'A', None, 'B', 'A'],
                                               categories=['B', 'A', 'unused'], ordered=True)},
                       index=['c0', 'c1', 'c2', 'c3', 'c4'])
    var = pd.DataFrame({'meta': [{'x': [1]}, {'x': [2]}]}, index=['g1', 'g2'])
    counts = sparse.csr_matrix([[1, 0], [2, 3], [5, 6], [0, 0], [0, 0]], dtype=np.int64)
    a = ad.AnnData(counts.copy(), obs=obs, var=var)
    a.layers['counts'] = counts.copy()
    a.raw = ad.AnnData(sparse.hstack([counts, sparse.csr_matrix(np.ones((5, 1), dtype=np.int64))]).tocsr(),
                       obs=obs.copy(), var=pd.DataFrame(index=['g1', 'g2', 'extra']))
    return a


def sample_table():
    return pd.DataFrame({'sample_id': ['empty', 's3', 's1', 's2'],
                         'condition': pd.Categorical(['C', 'B', 'A', 'B'], categories=['B', 'A', 'C', 'U']),
                         'patient': ['p0', 'p3', 'p1', 'p2'],
                         'age': pd.array([None, 30, 20, 40], dtype='Int64')})


@unittest.skipUnless(AVAILABLE, 'P2 scientific dependencies unavailable')
class CompositionTests(unittest.TestCase):
    def result(self, a=None, **kwargs):
        return composition(fixture() if a is None else a, sample_column='sample', groupby='kind',
                           missing='drop', **kwargs)

    def test_complete_support_and_order(self):
        r = self.result()
        self.assertEqual(r.sample_id.tolist(), ['s2'] * 3 + ['s1'] * 3 + ['s3'] * 3)
        self.assertEqual(r.group.tolist(), ['B', 'A', 'unused'] * 3)
        self.assertEqual(r.n_cells.tolist(), [1, 0, 0, 1, 1, 0, 0, 1, 0])
        self.assertEqual(r.n_total.tolist(), [2] * 6 + [1] * 3)
        self.assertEqual(r.n_labeled.tolist(), [1] * 3 + [2] * 3 + [1] * 3)
        self.assertEqual(r.n_missing.tolist(), [1] * 3 + [0] * 6)
        self.assertTrue(r.group.cat.ordered)

    def test_explicit_empty_sample_and_dtype_join(self):
        s = sample_table()
        r = self.result(samples=s)
        self.assertEqual(r.sample_id.tolist(), list(np.repeat(s.sample_id, 3)))
        self.assertTrue(r.iloc[:3].proportion.isna().all())
        self.assertEqual(r.iloc[:3].n_total.tolist(), [0, 0, 0])
        self.assertEqual(r.condition.dtype, s.condition.dtype)
        self.assertEqual(r.age.dtype, s.age.dtype)
        self.assertEqual(r.loc[r.sample_id == 's1', 'age'].tolist(), [20] * 3)
        pd.testing.assert_frame_equal(s, sample_table())

    def test_group_selection_denominators_unchanged(self):
        for denom in ['all', 'labeled']:
            full = self.result(denominator=denom, samples=sample_table())
            r = self.result(denominator=denom, groups=['A'], samples=sample_table())
            pd.testing.assert_frame_equal(full.loc[full.group == 'A'].reset_index(drop=True), r.native())

    def test_missing_all_labeled_and_valid_zero(self):
        a = self.result()
        l = self.result(denominator='labeled')
        self.assertEqual(a.iloc[0].proportion, .5)
        self.assertEqual(l.iloc[0].proportion, 1.)
        self.assertEqual(a.iloc[1].proportion, 0.)
        self.assertLess(a.loc[a.sample_id == 's2', 'proportion'].sum(), 1.)
        with self.assertRaises(ValueError):
            composition(fixture(), sample_column='sample', groupby='kind')

    def test_all_missing_group_denominator(self):
        a = fixture()
        a.obs['kind'] = pd.Categorical([None] * 5, categories=['declared'])
        self.assertTrue(self.result(a, denominator='labeled').proportion.isna().all())
        self.assertTrue((self.result(a).proportion == 0).all())
        self.assertTrue((self.result(a).n_missing == self.result(a).n_total).all())

    def test_noncategory_first_seen_and_group_request_order(self):
        a = fixture()
        a.obs['kind'] = ['Z', 'A', 'Z', 'B', 'A']
        self.assertEqual(self.result(a).group.tolist()[:3], ['Z', 'A', 'B'])
        self.assertEqual(self.result(a, groups=['B', 'Z']).group.tolist()[:2], ['B', 'Z'])

    def test_unknown_duplicate_malformed_groups(self):
        for groups in [['typo'], ['A', 'A'], [' '], [1], [None], 'A']:
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                self.result(groups=groups)

    def test_invalid_sample_and_group_values(self):
        for key in ['sample', 'kind']:
            for bad in [1, True, ' ', '', ['nested']]:
                a = fixture()
                a.obs[key] = a.obs[key].astype(object)
                a.obs.at['c0', key] = bad
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    self.result(a)
        for missing in [None, np.nan, pd.NA]:
            a = fixture()
            a.obs.at['c0', 'sample'] = missing
            with self.assertRaises(ValueError):
                self.result(a)

    def test_sample_tables_reject_unknown_missing_duplicate_reserved_nonpandas(self):
        tables = [pd.DataFrame({'sample_id': ['s1']}),
                  pd.DataFrame({'sample_id': ['s1', 's1', 's2', 's3']}),
                  pd.DataFrame({'sample_id': ['s1', None, 's2', 's3']}),
                  sample_table().assign(n_cells=4), sample_table().drop(columns='sample_id')]
        for table in tables:
            with self.assertRaises(ValueError):
                self.result(samples=table)
        with self.assertRaisesRegex(TypeError, 'pandas.DataFrame'):
            self.result(samples={'sample_id': ['s1']})

    def test_pandas_input_and_default_output(self):
        s = sample_table().drop(columns=['condition', 'age'])
        expected = self.result(samples=s)
        pd.testing.assert_frame_equal(expected, self.result(samples=s))
        r = composition(fixture(), sample_column='sample', groupby='kind', missing='drop')
        self.assertIsInstance(r, pd.DataFrame)
        self.assertEqual(list(r.group.cat.categories), ['B', 'A', 'unused'])
        with self.assertRaisesRegex(TypeError, 'format'):
            self.result(format='pandas')

    def test_axis_validation_and_bad_options(self):
        for axis in ['obs_names', 'var_names']:
            a = fixture()
            setattr(a, axis, ['dup'] * len(getattr(a, axis)))
            with self.assertRaises(ValueError):
                self.result(a)
        with self.assertRaises(ValueError):
            self.result(denominator='selected')
        with self.assertRaises(ValueError):
            composition(fixture(), sample_column='sample', groupby='kind', missing='ignore')

    def test_no_cells_keeps_explicit_support(self):
        a = fixture()[:0].copy()
        a.obs['kind'] = pd.Categorical([], categories=['B', 'A', 'unused'])
        r = self.result(a, samples=sample_table())
        self.assertEqual(len(r), 12)
        self.assertTrue((r.n_cells == 0).all())
        self.assertTrue(r.proportion.isna().all())
        with self.assertRaisesRegex(ValueError, 'no sample-group'):
            pseudobulk(a, sample_column='sample', groupby='kind', source='X', samples=sample_table())

    def test_malformed_unused_categories_rejected(self):
        a = fixture()
        a.obs['kind'] = pd.Categorical(['B'] * 5, categories=['B', 3])
        with self.assertRaises(ValueError):
            self.result(a)
        a.obs['kind'] = pd.Categorical(['B'] * 5, categories=['B', ' '])
        with self.assertRaises(ValueError):
            self.result(a)

    def test_nested_metadata_isolation(self):
        s = sample_table()
        s['nested'] = [{'v': [i]} for i in range(4)]
        r = self.result(samples=s)
        r.iloc[0]['nested']['v'].append(99)
        self.assertEqual(s.iloc[0]['nested'], {'v': [0]})
        self.assertEqual(r.iloc[1]['nested'], {'v': [0]})


@unittest.skipUnless(AVAILABLE, 'P2 scientific dependencies unavailable')
class PseudobulkTests(unittest.TestCase):
    def pb(self, a=None, **kwargs):
        return pseudobulk(fixture() if a is None else a, sample_column='sample', groupby='kind',
                          source=kwargs.pop('source', 'layer:counts'), missing='drop', **kwargs)

    def test_counts_support_ids_and_real_zero_library(self):
        pb = self.pb(samples=sample_table())
        self.assertIsInstance(pb, ad.AnnData)
        self.assertTrue(sparse.isspmatrix_csr(pb.X))
        self.assertEqual(pb.X.dtype, np.dtype('int64'))
        self.assertEqual(pb.obs_names.tolist(), ['pb000001', 'pb000002', 'pb000003', 'pb000004'])
        self.assertEqual(pb.obs.sample_id.tolist(), ['s3', 's1', 's1', 's2'])
        np.testing.assert_array_equal(pb.X.toarray(), [[0, 0], [0, 0], [2, 3], [1, 0]])
        # AnnData 0.13 exposes X through the native None layer; no named
        # duplicate counts layer is created in either tested version.
        self.assertEqual([key for key in pb.layers if key is not None], [])
        s = pb.uns['sctidy']['pseudobulk']['support']
        self.assertEqual(len(s), 12)
        self.assertTrue(s.loc[~s.included, 'pseudobulk_id'].isna().all())
        self.assertEqual(s.loc[s.included, 'pseudobulk_id'].tolist(), pb.obs_names.tolist())
        self.assertEqual(pb.obs.age.dtype, sample_table().age.dtype)

    def test_min_cells_no_fake_rows_and_none_qualify(self):
        a = fixture()
        a.obs['kind'] = ['B', 'B', 'B', 'B', 'B']
        pb = self.pb(a, samples=sample_table(), min_cells=2)
        self.assertEqual(pb.obs.sample_id.tolist(), ['s1', 's2'])
        np.testing.assert_array_equal(pb.X.toarray(), [[2, 3], [6, 6]])
        self.assertEqual(pb.uns['sctidy']['pseudobulk']['support'].included.tolist(), [False, False, True, True])
        with self.assertRaisesRegex(ValueError, 'no sample-group'):
            self.pb(min_cells=2)
        for invalid in [True, np.bool_(True), 0, -1, 1.0, '1']:
            with self.assertRaises(ValueError):
                self.pb(min_cells=invalid)

    def test_raw_additional_features(self):
        pb = self.pb(source='raw')
        self.assertEqual(pb.var_names.tolist(), ['g1', 'g2', 'extra'])
        np.testing.assert_array_equal(pb.X.toarray()[:, 2], [1, 1, 1, 1])

    def test_dense_float_integer_counts(self):
        a = fixture()
        a.X = a.layers['counts'].toarray().astype(float)
        pb = self.pb(a, source='X')
        self.assertEqual(pb.X.dtype, np.dtype('int64'))
        np.testing.assert_array_equal(pb.X.toarray(), self.pb().X.toarray())

    def test_sparse_never_densifies(self):
        for cls in [sparse.csr_matrix, sparse.csc_matrix, sparse.coo_matrix]:
            a = fixture()
            a.X = cls(a.X).tocsr() if cls is sparse.coo_matrix else cls(a.X)
            with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('dense')), \
                 patch.object(sparse.csc_matrix, 'toarray', side_effect=AssertionError('dense')):
                pb = self.pb(a, source='X')
                self.assertEqual(pb.X.shape, (4, 2))

    def test_counts_illegal_values_dense_and_sparse(self):
        for bad in [-1, .1, np.nan, np.inf, -np.inf, 2**63]:
            for is_sparse in [False, True]:
                a = fixture()
                x = np.zeros((5, 2), dtype=float)
                x[0, 0] = bad
                a.X = sparse.csr_matrix(x) if is_sparse else x
                with self.subTest(bad=bad, sparse=is_sparse), self.assertRaises(ValueError):
                    self.pb(a, source='X')
        for dtype in [bool, complex, np.uint64]:
            a = fixture()
            a.X = np.full((5, 2), 2**63 if dtype == np.uint64 else 1, dtype=dtype)
            with self.assertRaises(ValueError):
                self.pb(a, source='X')

    def test_overflow_total_bound_and_duplicate_sparse_storage(self):
        a = fixture()
        a.X = np.full((5, 2), 2**62, dtype=np.int64)
        with self.assertRaisesRegex(ValueError, 'overflow bound'):
            self.pb(a, source='X')
        a.X = sparse.csr_matrix((np.array([2**62, 2**62], dtype=np.int64),
                                 np.array([0, 0]), np.array([0, 2, 2, 2, 2, 2])), shape=(5, 2))
        with self.assertRaisesRegex(ValueError, 'overflow bound'):
            self.pb(a, source='X')
        a.X = sparse.csr_matrix((np.array([1, 2], dtype=np.int64),
                                 np.array([0, 0]), np.array([0, 2, 2, 2, 2, 2])), shape=(5, 2))
        self.assertEqual(self.pb(a, source='X').X[0, 0], 3)
        # size * max exceeds int64 but the exact total does not: must not raise (exact fallback path)
        x = np.zeros((5, 2), dtype=np.int64); x[0, 0] = 2**62; x[1, 1] = 1
        a.X = x
        self.assertEqual(int(self.pb(a, source='X').X.sum()), 2**62 + 1)

    def test_count_value_checks_match_elementwise_reference(self):
        from sctidy.core import _adata_utils as sa

        def reference(v):
            return bool(not np.isfinite(v).all() or (v < 0).any()
                        or (v != np.floor(v)).any() or (v >= 2**63).any())
        cases = [np.array([], dtype=np.float64), np.array([0., 3., 7.]), np.array([1., np.nan]),
                 np.array([np.inf]), np.array([-np.inf]), np.array([2., -1.]), np.array([0.5]),
                 np.array([-0.0, 1.0]), np.array([2.0**63]), np.array([2.0**63 - 1024]),
                 np.array([1e300]), np.array([3., 2.5], dtype=np.float32),
                 np.array([2.0**63], dtype=np.float32), np.array([4., 1.], dtype=np.float16),
                 np.array([5, -2], dtype=np.int64), np.array([5, 9], dtype=np.int32),
                 np.array([2**63], dtype=np.uint64), np.array([2**63 - 1, 3], dtype=np.uint64),
                 np.array([], dtype=np.int64)]
        for v in cases:
            with self.subTest(dtype=v.dtype, values=v.tolist()), np.errstate(over='ignore'):
                bad, top = sa._count_values_bad_and_max(v)
                self.assertEqual(bad, reference(v))
                if not bad:
                    self.assertEqual(top, int(v.max()) if v.size else 0)

    def test_counts_copy_flag_and_stored_entry_validation(self):
        from sctidy.core._adata_utils import _counts
        a = fixture()
        m = sparse.csr_matrix(np.arange(10, dtype=np.int64).reshape(5, 2))
        a.layers['c'] = m
        shared, _ = _counts(a, 'layer:c', copy=False)
        private, _ = _counts(a, 'layer:c')
        self.assertTrue(np.shares_memory(shared.data, m.data))
        self.assertFalse(np.shares_memory(private.data, m.data))
        # an invalid value hidden in a duplicate stored entry is still rejected (summing gives 0)
        bad = np.array([1.0, -1.0]), np.array([0, 0])
        for m in (sparse.csr_matrix((*bad, np.array([0, 2, 2, 2, 2, 2])), shape=(5, 2)),
                  sparse.csc_matrix((*bad, np.array([0, 2, 2])), shape=(5, 2))):
            a.layers['c'] = m
            with self.subTest(fmt=m.format):
                self.assertEqual(m.nnz, 2)
                with self.assertRaisesRegex(ValueError, 'finite nonnegative'):
                    _counts(a, 'layer:c')

    def test_source_none_reads_the_registered_counts(self):
        # No registry: source=None has nothing to resolve to.
        with self.assertRaisesRegex(ValueError, "kind='counts'"):
            pseudobulk(fixture(), sample_column='sample', groupby='kind', missing='drop')
        a = fixture()
        a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'}}}
        got = pseudobulk(a, sample_column='sample', groupby='kind', missing='drop')
        want = self.pb(a)
        np.testing.assert_array_equal(got.X.toarray(), want.X.toarray())
        pd.testing.assert_frame_equal(got.obs, want.obs)
        self.assertEqual(got.uns['sctidy']['sources'], {'X': {'kind': 'counts'}})
        for source in ['counts', 'layer:absent', 'auto']:
            with self.assertRaises(ValueError):
                self.pb(source=source)
        a = fixture()
        a.raw = None
        with self.assertRaises(ValueError):
            self.pb(a, source='raw')

    def test_groups_do_not_redefine_support_totals(self):
        pb = self.pb(groups=['A'], samples=sample_table())
        self.assertEqual(pb.obs.sample_id.tolist(), ['s3', 's1'])
        s = pb.uns['sctidy']['pseudobulk']['support']
        self.assertEqual(s.n_total.tolist(), [0, 1, 2, 2])
        self.assertEqual(s.n_labeled.tolist(), [0, 1, 2, 1])
        self.assertEqual(s.n_cells.tolist(), [0, 1, 1, 0])

    def test_collision_free_ids(self):
        a = fixture()
        a.obs['sample'] = ['a|b', 'a', 'a|b', 'a', 'a']
        a.obs['kind'] = ['c', 'b|c', 'c', 'b|c', 'b|c']
        pb = self.pb(a)
        self.assertTrue(pb.obs_names.is_unique)
        self.assertEqual(pb.n_obs, 2)

    def test_duplicate_csr_entries_read_only_and_selected_support(self):
        a = fixture()
        matrix = sparse.csr_matrix((np.array([1, 3, 2, 7, 11, 13, 17], dtype=np.int64),
                                    [1, 0, 1, 1, 0, 0, 1], [0, 3, 4, 5, 6, 7]), shape=a.shape)
        a.layers['counts'] = matrix
        original = matrix.copy()
        for arr in (matrix.data, matrix.indices, matrix.indptr):
            arr.flags.writeable = False
        pb = self.pb(a, groups=['unused', 'B'])
        np.testing.assert_array_equal(pb.X.toarray(), original.toarray()[a.obs.kind == 'B'])
        self.assertFalse(np.shares_memory(matrix.data, pb.X.data))
        for attr in ('data', 'indices', 'indptr'):
            np.testing.assert_array_equal(getattr(matrix, attr), getattr(original, attr))

    def test_output_isolation(self):
        a, s = fixture(), sample_table()
        s['nested'] = [{'x': [i]} for i in range(4)]
        pb = self.pb(a, samples=s)
        pb.var.iloc[0]['meta']['x'].append(99)
        pb.obs.iloc[0]['nested']['x'].append(99)
        pb.X.data[:] = 99
        support = pb.uns['sctidy']['pseudobulk']['support']
        support.iloc[0]['nested']['x'].append(99)
        self.assertEqual(a.var.iloc[0]['meta'], {'x': [1]})
        self.assertEqual(s.iloc[1]['nested'], {'x': [1]})
        self.assertEqual(s.iloc[0]['nested'], {'x': [0]})
        self.assertEqual(a.layers['counts'][0, 0], 1)
        self.assertEqual(pb.obs.iloc[0]['nested'], {'x': [1, 99]})

    def test_h5ad_round_trip_without_global_settings(self):
        a = fixture()
        a.var = pd.DataFrame({'symbol': ['A', 'B']}, index=a.var_names)
        original = ad.settings.allow_write_nullable_strings
        pb = self.pb(a, samples=sample_table())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'synthetic.h5ad'
            pb.write_h5ad(path)
            read = ad.read_h5ad(path)
        self.assertEqual(ad.settings.allow_write_nullable_strings, original)
        self.assertEqual(read.X.dtype, np.dtype('int64'))
        np.testing.assert_array_equal(read.X.toarray(), pb.X.toarray())
        support = read.uns['sctidy']['pseudobulk']['support']
        self.assertIsInstance(support, pd.DataFrame)
        self.assertTrue(support.loc[~support.included, 'pseudobulk_id'].isna().all())
        self.assertEqual(support.sample_id.tolist(), pb.uns['sctidy']['pseudobulk']['support'].sample_id.tolist())
        self.assertEqual(read.obs.age.dtype, sample_table().age.dtype)

    @unittest.skipUnless(importlib.util.find_spec('scanpy'), 'Scanpy unavailable in second environment')
    def test_native_scanpy_qc_accepts_counts(self):
        import scanpy as sc
        pb = self.pb()
        sc.pp.calculate_qc_metrics(pb, percent_top=None, inplace=True, log1p=False)
        np.testing.assert_array_equal(pb.obs.total_counts.to_numpy(), [1, 0, 5, 0])


@unittest.skipUnless(AVAILABLE, 'P2 scientific dependencies unavailable')
class DesignTests(unittest.TestCase):
    def samples(self):
        return pd.DataFrame({'sample_id': ['s1', 's2', 's3', 's4'],
                             'condition': pd.Categorical(['A', 'A', 'B', 'B'], categories=['B', 'unused', 'A']),
                             'patient': ['p1', 'p2', 'p3', 'p4'],
                             'batch': ['x', 'y', 'x', 'y'], 'age': pd.array([20, 30, 25, 45], dtype='Int64')})

    def check(self, s=None, **kwargs):
        return design(self.samples() if s is None else s, condition='condition', biological_unit=kwargs.pop('biological_unit', 'patient'), **kwargs)

    def codes(self, result):
        return set(result['diagnostics'].issue)

    def test_balanced_replicated_and_reference_coding(self):
        r = self.check()
        self.assertEqual(set(r), {'condition_summary', 'design_matrix', 'diagnostics', 'design_info'})
        self.assertEqual(r['condition_summary'].condition.tolist(), ['B', 'A'])
        self.assertEqual(r['condition_summary'].n_biological_units.tolist(), [2, 2])
        self.assertEqual(r['design_matrix'].columns.tolist(), ['intercept', 'condition[A]'])
        self.assertEqual(r['design_matrix'].index.tolist(), ['s1', 's2', 's3', 's4'])
        self.assertEqual(r['design_info'], {'n_samples': 4, 'n_units': 4, 'n_columns': 2, 'rank': 2,
                                           'residual_df': 2, 'full_rank': True, 'reference': 'B'})
        self.assertTrue(r['diagnostics'].empty)
        r = self.check(reference='A')
        self.assertEqual(r['design_matrix']['condition[B]'].tolist(), [0., 0., 1., 1.])

    def test_string_levels_sorted_as_r_factor(self):
        # Plain strings take R's factor() order (sorted; first level is the baseline), categoricals
        # their category order; the condition column comes last, as in ~ covariates + condition.
        s = self.samples().assign(condition=['B', 'B', 'A', 'A'], batch=['y', 'x', 'y', 'x'])
        r = self.check(s, categorical_covariates=['batch'])
        self.assertEqual(r['design_info']['reference'], 'A')
        self.assertEqual(r['condition_summary'].condition.tolist(), ['A', 'B'])
        self.assertEqual(r['design_matrix'].columns.tolist(), ['intercept', 'batch[y]', 'condition[B]'])
        s['batch'] = pd.Categorical(s.batch, categories=['y', 'x'])
        r = self.check(s, categorical_covariates=['batch'], reference='B')
        self.assertEqual(r['design_matrix'].columns.tolist(), ['intercept', 'batch[x]', 'condition[A]'])

    def test_two_conditions_one_sample_each_full_rank_not_inference(self):
        s = self.samples().iloc[[0, 2]]
        r = self.check(s)
        self.assertTrue(r['design_info']['full_rank'])
        self.assertEqual(r['design_info']['residual_df'], 0)
        self.assertIn('insufficient_units', self.codes(r))
        self.assertIn('no_residual_df', self.codes(r))

    def test_single_condition_legal(self):
        r = self.check(self.samples().iloc[:2])
        self.assertIn('single_condition', self.codes(r))
        self.assertEqual(r['design_info']['n_columns'], 1)

    def test_batch_perfect_confounding(self):
        s = self.samples()
        s['batch'] = ['x', 'x', 'y', 'y']
        r = self.check(s, categorical_covariates=['batch'])
        self.assertFalse(r['design_info']['full_rank'])
        self.assertIn('rank_deficient', self.codes(r))
        self.assertIn('columns are linearly dependent', r['diagnostics'].message.iloc[0])

    def test_constant_numeric_rank_deficiency(self):
        s = self.samples()
        s['constant'] = 1.
        r = self.check(s, numeric_covariates=['constant'])
        self.assertIn('rank_deficient', self.codes(r))
        self.assertEqual(r['design_info']['rank'], 2)
        self.assertEqual(r['design_info']['residual_df'], 2)

    def test_pair_complete_added_once(self):
        s = self.samples()
        s['patient'] = ['p1', 'p2', 'p1', 'p2']
        r = self.check(s, pair_column='patient', categorical_covariates=['patient'])
        self.assertEqual(r['design_matrix'].columns.tolist(), ['intercept', 'patient[p2]', 'condition[A]'])
        self.assertEqual(r['design_info']['rank'], 3)
        self.assertEqual(self.codes(r), {'repeated_biological_units'})

    def test_pair_incomplete_and_multiple_sample(self):
        s = self.samples()
        s['patient'] = ['p1', 'p1', 'p1', 'p2']
        r = self.check(s, pair_column='patient')
        self.assertIn('incomplete_pair', self.codes(r))
        self.assertIn('multiple_samples_per_pair_condition', self.codes(r))
        self.assertNotIn('unit_crosses_conditions', self.codes(r))

    def test_unit_crosses_conditions_without_pair(self):
        s = self.samples()
        s['patient'] = ['p1', 'p2', 'p1', 'p2']
        self.assertIn('unit_crosses_conditions', self.codes(self.check(s)))

    def test_multiple_libraries_cannot_increase_biological_replication(self):
        s = self.samples()
        s['patient'] = ['p1', 'p1', 'p2', 'p2']
        r = self.check(s)
        self.assertEqual(r['condition_summary'].n_samples.tolist(), [2, 2])
        self.assertEqual(r['condition_summary'].n_biological_units.tolist(), [1, 1])
        self.assertIn('insufficient_units', self.codes(r))
        self.assertIn('repeated_biological_units', self.codes(r))
        self.assertNotIn('patient[p2]', r['design_matrix'].columns)
        r = self.check(s, biological_unit='sample_id')
        self.assertNotIn('insufficient_units', self.codes(r))

    def test_na_in_every_requested_design_column_rejected(self):
        for name in ['sample_id', 'patient', 'condition', 'batch', 'age']:
            s = self.samples()
            s.loc[0, name] = None
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.check(s, categorical_covariates=['batch'], numeric_covariates=['age'], pair_column='patient')

    def test_malformed_design_strings_and_numeric(self):
        for column in ['condition', 'patient', 'batch']:
            for value in [True, 1, '', ' ']:
                s = self.samples()
                s[column] = s[column].astype(object)
                s.loc[0, column] = value
                with self.assertRaises(ValueError):
                    self.check(s, categorical_covariates=['batch'])
        for values in [[True] * 4, [1, 2, np.nan, 3], [1, 2, np.inf, 3], ['1'] * 4, [1j] * 4]:
            s = self.samples()
            s['age'] = values
            with self.assertRaises(ValueError):
                self.check(s, numeric_covariates=['age'])

    def test_conflicting_covariates_and_reference(self):
        for kw in [{'categorical_covariates': ['batch', 'batch']}, {'numeric_covariates': ['age', 'age']},
                   {'categorical_covariates': ['condition']}, {'numeric_covariates': ['condition']},
                   {'categorical_covariates': ['age'], 'numeric_covariates': ['age']},
                   {'pair_column': 'condition'}, {'pair_column': 'age', 'numeric_covariates': ['age']},
                   {'reference': 'unused'}, {'reference': 1}, {'categorical_covariates': ['missing']}]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.check(**kw)

    def test_table_inputs_order_and_no_mutation(self):
        s = self.samples().iloc[[2, 0, 3, 1]].reset_index(drop=True)
        original = s.copy(deep=True)
        r = self.check(s, numeric_covariates=['age'])
        self.assertEqual(r['design_matrix'].index.tolist(), s.sample_id.tolist())
        np.testing.assert_array_equal(r['design_matrix'].age, s.age.astype(float))
        pd.testing.assert_frame_equal(s, original)
        with self.assertRaisesRegex(TypeError, 'explicitly convert'):
            self.check(s.to_dict('list'))

    def test_explicit_biological_unit_and_id_schema(self):
        with self.assertRaises(TypeError):
            design(self.samples(), condition='condition')
        for s in [self.samples().assign(sample_id=['s1'] * 4), self.samples().iloc[:0],
                  self.samples().drop(columns='patient')]:
            with self.assertRaises(ValueError):
                self.check(s)
        with self.assertRaisesRegex(TypeError, 'pandas.DataFrame'):
            self.check({'sample_id': self.samples().sample_id})


if __name__ == '__main__':
    unittest.main()
