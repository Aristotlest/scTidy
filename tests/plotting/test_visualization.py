"""Synthetic read-only contracts; real Agg rendering, no scientific input files."""
import importlib.util
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from scipy import sparse
from sctidy.plotting import visualization as v

HAS_MPL = importlib.util.find_spec('matplotlib') is not None
if HAS_MPL:
    import matplotlib
    matplotlib.use('Agg')  # Test-only, never implementation-global.
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba


def fixture(kind='dense'):
    x = np.array([[0, np.nan, 9], [2, 4, 8], [np.nan, 0, 7], [-2, np.nan, 6.]])
    if kind == 'csr':
        x = sparse.csr_matrix(x)
    elif kind == 'csc':
        x = sparse.csc_matrix(x)
    a = ad.AnnData(x, obs=pd.DataFrame(index=['c0', 'c1', 'c2', 'c3']),
                   var=pd.DataFrame(index=['g0', 'g1', 'other']))
    a.obs['cluster'] = pd.Categorical(['b', 'b', 'a', 'a'], categories=['a', 'unused', 'b'])
    a.obs['text'] = pd.array(['b', 'b', 'a', 'a'], dtype='string')
    a.obs['number'] = [0., np.nan, 2., -1.]
    a.obs['boolean'] = [True, False, True, False]
    a.obs['nested'] = [{'x': [i]} for i in range(4)]
    a.var['symbol'] = ['S', 'S', 'T']
    a.layers['saved'] = a.X.copy()
    a.obsm['X_demo'] = np.array([[0., 1, np.nan], [2, 3, np.nan], [4, 5, np.nan], [6, 7, np.nan]])
    a.uns['cluster_colors'] = ['red', 'blue', 'green']
    a.uns['user'] = {'nested': [1]}
    return a


def summary(a, **kwargs):
    options = dict(source='X', features=['g1', 'g0'], groupby='cluster')
    options.update(kwargs)
    return v.summarize_expression(a, **options)


def snapshot(a):
    # Stable native buffers + ordinary metadata, not AnnData's noncanonical pickle.
    def matrix(x):
        if sparse.issparse(x):
            return (type(x).__name__, x.shape, x.dtype.str, x.data.tobytes(),
                    x.indices.tobytes(), x.indptr.tobytes())
        return (x.dtype.str, x.shape, x.tobytes())
    return pickle.dumps((a.obs, a.var, a.uns, matrix(a.X),
                         {k: matrix(x) for k, x in a.layers.items()},
                         {k: x for k, x in a.obsm.items()},
                         None if a.raw is None else (a.raw.var, matrix(a.raw.X))))


class SummaryTests(unittest.TestCase):
    def test_dense_exact_support_and_order(self):
        t = summary(fixture())
        self.assertEqual(t.columns.tolist(), ['group', 'feature', 'n_cells', 'n_valid', 'n_missing', 'mean', 'pct_expressing'])
        self.assertEqual(list(zip(t.group, t.feature)), [('a', 'g1'), ('a', 'g0'), ('unused', 'g1'), ('unused', 'g0'), ('b', 'g1'), ('b', 'g0')])
        np.testing.assert_array_equal(t.n_cells, [2, 2, 0, 0, 2, 2])
        np.testing.assert_array_equal(t.n_valid, [1, 1, 0, 0, 1, 2])
        np.testing.assert_array_equal(t.n_missing, [1, 1, 0, 0, 1, 0])
        np.testing.assert_allclose(t['mean'], [0, -2, np.nan, np.nan, 4, 1], equal_nan=True)
        np.testing.assert_allclose(t.pct_expressing, [0, 0, np.nan, np.nan, 100, 50], equal_nan=True)
        self.assertTrue(t.group.cat.ordered)
        self.assertEqual(t.attrs, {'source': 'X', 'expression_threshold': 0.0,
                                   'statistics': ('mean', 'pct_expressing'),
                                   'sample_column': None, 'nonzero_only': False})

    def test_csr_csc_exact(self):
        expected = summary(fixture())
        for kind in ['csr', 'csc']:
            with self.subTest(kind=kind):
                assert_frame_equal(summary(fixture(kind)), expected)

    def test_noncanonical_duplicates_explicit_zero_unchanged(self):
        for cls in [sparse.csr_matrix, sparse.csc_matrix]:
            # Raw CSR entries: c0 g0 1+1, explicit g1 zero; c1 g0 NaN+1.
            raw = sparse.csr_matrix((np.array([1., 1., 0., np.nan, 1., -2., 3.]),
                                    [0, 0, 1, 0, 0, 1, 1], [0, 3, 5, 7, 7]), shape=(4, 3))
            if cls is sparse.csc_matrix:
                # Build CSC with unmerged duplicate entries independently.
                raw = sparse.csc_matrix((np.array([1., 1., np.nan, 1., 0., -2., 3.]),
                                        [0, 0, 1, 1, 0, 2, 2], [0, 4, 7, 7]), shape=(4, 3))
            a = fixture(); a.X = raw
            before = snapshot(a)
            t = summary(a, groupby='text')
            np.testing.assert_allclose(t['mean'], [0, 2, .5, 0], equal_nan=True)
            np.testing.assert_array_equal(t.n_valid, [2, 1, 2, 2])
            self.assertEqual(snapshot(a), before)

    def test_int_duplicate_cast_before_sum(self):
        a = fixture()
        a.X = sparse.csr_matrix((np.array([120, 120], dtype='int8'), [0, 0], [0, 2, 2, 2, 2]), shape=(4, 3))
        t = summary(a, features=['g0'], groups=['b'])
        self.assertEqual(t['mean'][0], 120.)

    def test_negative_threshold_implicit_zero(self):
        for kind in ['dense', 'csr', 'csc']:
            t = summary(fixture(kind), expression_threshold=-1)
            np.testing.assert_allclose(t.pct_expressing, [100, 0, np.nan, np.nan, 100, 100], equal_nan=True)

    def test_all_missing_and_empty(self):
        a = fixture('csr'); a.X = sparse.csr_matrix(np.full((4, 3), np.nan))
        t = summary(a)
        self.assertTrue(t['mean'].isna().all()); self.assertTrue(t.pct_expressing.isna().all())
        self.assertEqual(t.n_valid.sum(), 0)
        self.assertEqual(t.n_missing.sum(), 8)

    def test_plain_string_observed_order(self):
        t = summary(fixture(), groupby='text')
        self.assertEqual(t.group.cat.categories.tolist(), ['b', 'a'])

    def test_explicit_group_order(self):
        t = summary(fixture(), groups=['b', 'unused', 'a'])
        self.assertEqual(t.group.cat.categories.tolist(), ['b', 'unused', 'a'])

    def test_missing_group_error_and_counted_exclusion(self):
        a = fixture(); a.obs.loc['c1', 'cluster'] = np.nan
        before = snapshot(a)
        with self.assertRaisesRegex(ValueError, '1 cells'):
            summary(a)
        with self.assertWarnsRegex(UserWarning, 'excluding 1 cells'):
            t = summary(a, missing_groups='exclude')
        self.assertEqual(t[t.group == 'b'].n_cells.tolist(), [1, 1])
        self.assertEqual(snapshot(a), before)

    def test_all_missing_groups_exclude_unused_remain(self):
        a = fixture(); a.obs['cluster'] = pd.Categorical([None] * 4, categories=['a', 'unused', 'b'])
        with self.assertWarnsRegex(UserWarning, 'excluding 4'):
            t = summary(a, missing_groups='exclude')
        self.assertEqual(len(t), 6); self.assertEqual(t.n_cells.sum(), 0)

    def test_empty_plain_groups(self):
        a = fixture(); a.obs['text'] = pd.array([None] * 4, dtype='string')
        with self.assertWarns(UserWarning):
            t = summary(a, groupby='text', missing_groups='exclude')
        self.assertEqual(t.shape, (0, 7))

    def test_raw_different_axis(self):
        a = fixture()
        raw = ad.AnnData(np.array([[0, 2], [4, 6], [8, 10], [12, 14.]]),
                        obs=a.obs.copy(), var=pd.DataFrame(index=['extra', 'g1']))
        a.raw = raw
        before = snapshot(a)
        t = summary(a, source='raw', features=['extra'], groups=['b'])
        self.assertEqual(t['mean'][0], 2)
        self.assertEqual(snapshot(a), before)

    def test_raw_columns_validated(self):
        a = fixture(); a.raw = a.copy(); a.raw.var.columns = [7]
        with self.assertRaises(ValueError):
            summary(a, source='raw')

    def test_raw_ids_validated(self):
        a = fixture(); a.raw = a.copy(); a.raw.var.index = ['x', 'x', 'z']
        with self.assertRaises(ValueError):
            summary(a, source='raw')

    def test_layer_and_view_readonly(self):
        a = fixture('csc'); before = snapshot(a)
        assert_frame_equal(summary(a, source='layer:saved'), summary(a))
        view = a[:2, :]; self.assertTrue(view.is_view)
        b = snapshot(view); summary(view); self.assertTrue(view.is_view)
        self.assertEqual(snapshot(view), b); self.assertEqual(snapshot(a), before)

    def test_backed_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'synthetic.h5ad'
            # Minimal native fixture avoids unrelated nested/string writer limits.
            ad.AnnData(np.zeros((2, 1)), obs=pd.DataFrame({'cluster': ['a', 'a']},
                         index=['c0', 'c1']), var=pd.DataFrame(index=['g0'])).write_h5ad(path)
            a = ad.read_h5ad(path, backed='r')
            try:
                with self.assertRaisesRegex(ValueError, 'to_memory'):
                    summary(a)
                with self.assertRaisesRegex(ValueError, 'to_memory'):
                    v.plot_embedding(a, reduction='demo')
            finally:
                a.file.close()

    def test_no_sparse_densification_or_full_copy(self):
        a = fixture('csr')
        with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('dense')), \
             patch.object(sparse.csc_matrix, 'toarray', side_effect=AssertionError('dense')), \
             patch.object(sparse.csr_matrix, 'todense', side_effect=AssertionError('dense')), \
             patch.object(ad.AnnData, 'copy', side_effect=AssertionError('full copy')):
            summary(a)

    def test_unselected_nan_inf_allowed(self):
        for kind in ['dense', 'csr', 'csc']:
            a = fixture(); a.X[:, 2] = [np.nan, np.inf, -np.inf, np.nan]
            if kind != 'dense':
                a.X = getattr(sparse, kind + '_matrix')(a.X)
            summary(a)
            with self.assertRaises(ValueError):
                summary(a, features=['other'])

    def test_sum_overflow_rejected(self):
        a = fixture(); a.X[:, 0] = np.finfo(float).max
        with self.assertRaisesRegex(ValueError, 'overflow'):
            summary(a, features=['g0'])

    def test_duplicate_sum_overflow_rejected(self):
        a = fixture(); a.X = sparse.csr_matrix((np.array([1e308, 1e308]), [0, 0], [0, 2, 2, 2, 2]), shape=(4, 3))
        with self.assertRaisesRegex(ValueError, 'overflow'):
            summary(a)

    def test_bad_thresholds(self):
        for threshold in [True, np.bool_(False), np.inf, np.nan, '0', 1j]:
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                summary(fixture(), expression_threshold=threshold)

    def test_bad_feature_requests(self):
        for features in ['g0', [], ['g0', 'g0'], ['SYMBOL'], [''], [None], [1], {'g0'}, None]:
            with self.subTest(features=features), self.assertRaises((ValueError, TypeError)):
                summary(fixture(), features=features)

    def test_bad_groups_and_groupby(self):
        for opts in [dict(groupby='number'), dict(groupby='boolean'), dict(groupby='bad'), dict(groupby=1),
                     dict(groups=['bad']), dict(groups=[]), dict(groups=['a', 'a']), dict(groups='a'),
                     dict(missing_groups='drop')]:
            with self.subTest(opts=opts), self.assertRaises((ValueError, TypeError)):
                summary(fixture(), **opts)

    def test_bad_label_types(self):
        for values in [[1, 2, 1, 2], ['a', 1, None, 'b'], pd.Categorical([1, 2, 1, 2])]:
            a = fixture(); a.obs['bad'] = values
            with self.assertRaises(ValueError):
                summary(a, groupby='bad')

    def test_bad_sources(self):
        for source in ['auto', 'layer:no', 'raw', '', None, 1, ['X']]:
            with self.subTest(source=source), self.assertRaises((ValueError, TypeError)):
                summary(fixture(), source=source)

    def test_bool_complex_matrices_rejected(self):
        for dtype in ['bool', 'complex128']:
            a = fixture(); a.X = np.ones((4, 3), dtype=dtype)
            with self.assertRaises(ValueError):
                summary(a)

    def test_strict_p1_axes_and_columns(self):
        for axis in ['obs', 'var']:
            for invalid in ['ids', 'columns']:
                a = fixture(); frame = getattr(a, axis)
                if invalid == 'ids':
                    frame.index = ['same'] * len(frame)
                else:
                    frame.columns = [1] * len(frame.columns)
                with self.assertRaises(ValueError):
                    summary(a)

    def test_no_matplotlib_or_scanpy_import_required(self):
        script = """
import builtins
real = builtins.__import__
def guard(name, *a, **k):
    if name.split('.')[0] in ('matplotlib', 'scanpy'):
        raise ImportError('deliberately unavailable')
    return real(name, *a, **k)
builtins.__import__ = guard
from sctidy.plotting import visualization as v
import anndata as ad
import numpy as np
import pandas as pd
a = ad.AnnData(np.array([[0.], [2.]]), obs=pd.DataFrame({'g':['a','a']}, index=['c0','c1']), var=pd.DataFrame(index=['f']))
t = v.summarize_expression(a, source='X', features=['f'], groupby='g')
assert t['mean'][0] == 1 and t['pct_expressing'][0] == 50
print('summary without matplotlib/scanpy: PASS')
"""
        result = subprocess.run([sys.executable, '-c', script], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(HAS_MPL, 'matplotlib is not installed')
def stats_fixture(kind='dense'):
    x = np.array([[0., 4.], [1., 0.], [2., 0.], [np.nan, 6.], [10., 8.], [0., 2.]])
    if kind != 'dense':
        x = getattr(sparse, kind + '_matrix')(x)
    a = ad.AnnData(x, obs=pd.DataFrame(index=[f'c{i}' for i in range(6)]),
                   var=pd.DataFrame(index=['g0', 'g1']))
    a.obs['cluster'] = pd.Categorical(['A', 'A', 'A', 'B', 'B', 'B'],
                                      categories=['A', 'unused', 'B'])
    a.obs['sample'] = pd.Categorical(['s1', 's1', 's2', 's1', 's1', 's2'],
                                     categories=['s2', 's1'])
    return a


def column(a, feature):
    x = a.X.toarray() if sparse.issparse(a.X) else np.asarray(a.X)
    return x[:, a.var_names.get_loc(feature)]


EXPECTED = {
    'mean': lambda v: np.mean(v),
    'median': lambda v: np.median(v),
    'sd': lambda v: np.std(v, ddof=1) if v.size > 1 else np.nan,
    'min': lambda v: np.min(v),
    'max': lambda v: np.max(v),
    'q25': lambda v: np.quantile(v, .25),
    'q75': lambda v: np.quantile(v, .75),
    'sum': lambda v: np.sum(v, dtype=np.float64),
    'pct_expressing': lambda v: 100. * np.count_nonzero(v > 0) / v.size,
}


class SummaryStatisticsTests(unittest.TestCase):
    def summarize(self, a, **kwargs):
        options = dict(source='X', features=['g0', 'g1'], groupby='cluster')
        options.update(kwargs)
        return v.summarize_expression(a, **options)

    def test_default_columns_and_attrs(self):
        t = self.summarize(stats_fixture())
        self.assertEqual(t.columns.tolist(), ['group', 'feature', 'n_cells', 'n_valid',
                                              'n_missing', 'mean', 'pct_expressing'])
        self.assertEqual(t.attrs['statistics'], ('mean', 'pct_expressing'))
        self.assertIsNone(t.attrs['sample_column'])
        self.assertFalse(t.attrs['nonzero_only'])

    def test_requested_statistics_match_numpy(self):
        names = ['median', 'sd', 'min', 'max', 'q25', 'q75', 'sum']
        for kind in ['dense', 'csr', 'csc']:
            with self.subTest(kind=kind):
                a = stats_fixture(kind)
                before = snapshot(a)
                t = self.summarize(a, statistics=names)
                self.assertEqual(t.columns.tolist(), ['group', 'feature', 'n_cells',
                                                      'n_valid', 'n_missing', *names])
                for _, row in t.iterrows():
                    values = column(a, row.feature)
                    mask = (a.obs['cluster'] == row.group).to_numpy()
                    valid = values[mask]
                    valid = valid[~np.isnan(valid)]
                    for name in names:
                        expected = EXPECTED[name](valid) if valid.size else np.nan
                        if np.isnan(expected):
                            self.assertTrue(np.isnan(row[name]),
                                            msg=f'{kind} {row.group}/{row.feature}/{name}')
                        else:
                            self.assertEqual(row[name], expected,
                                             msg=f'{kind} {row.group}/{row.feature}/{name}')
                self.assertEqual(snapshot(a), before)

    def test_nonzero_only_stats_and_percent(self):
        a = stats_fixture()
        names = ['mean', 'median', 'sd', 'min', 'max', 'sum', 'pct_expressing']
        t = self.summarize(a, statistics=names)
        z = self.summarize(a, statistics=names, nonzero_only=True)
        pd.testing.assert_series_equal(t['pct_expressing'], z['pct_expressing'])
        # A/g0 pool: [0, 1, 2]; nonzero_only: [1, 2]
        row_t = t[(t.group == 'A') & (t.feature == 'g0')].iloc[0]
        row_z = z[(z.group == 'A') & (z.feature == 'g0')].iloc[0]
        self.assertEqual(row_t['mean'], 1.)
        self.assertEqual(row_z['mean'], 1.5)
        self.assertEqual(row_z['median'], 1.5)
        self.assertEqual(row_z['min'], 1.)
        self.assertEqual(row_z['max'], 2.)
        self.assertEqual(row_z['sum'], 3.)
        # B/g0 pool: [np.nan, 10, 0]; valid: [10, 0]; nonzero_only: [10]
        row_b = z[(z.group == 'B') & (z.feature == 'g0')].iloc[0]
        self.assertEqual(row_b['mean'], 10.)
        self.assertEqual(row_b['median'], 10.)
        self.assertTrue(np.isnan(row_b['sd']))
        # Zeros still count as valid and in the denominator.
        self.assertEqual(t[(t.group == 'B') & (t.feature == 'g0')]['mean'].iloc[0], 5.)

    def test_sample_column_rows_values_and_categories(self):
        for kind in ['dense', 'csr']:
            with self.subTest(kind=kind):
                a = stats_fixture(kind)
                t = self.summarize(a, sample_column='sample', statistics=['sum', 'median'])
                self.assertEqual(t.columns.tolist(), ['group', 'sample', 'feature', 'n_cells',
                                                      'n_valid', 'n_missing', 'sum', 'median'])
                self.assertEqual(t['sample'].cat.categories.tolist(), ['s2', 's1'])
                self.assertTrue(t['sample'].cat.ordered)
                self.assertEqual([(str(g), str(s)) for g, s in zip(t.group, t['sample'])],
                                 [('A', 's2'), ('A', 's2'), ('A', 's1'), ('A', 's1'),
                                  ('B', 's2'), ('B', 's2'), ('B', 's1'), ('B', 's1')])
                for _, row in t.iterrows():
                    mask = ((a.obs['cluster'] == row.group) &
                            (a.obs['sample'] == row['sample'])).to_numpy()
                    values = column(a, row.feature)
                    valid = values[mask]
                    valid = valid[~np.isnan(valid)]
                    self.assertEqual(row.n_cells, int(mask.sum()))
                    self.assertEqual(row.n_valid, valid.size)
                    self.assertEqual(row['sum'], np.sum(valid, dtype=np.float64))
                    self.assertEqual(row['median'], np.median(valid))
                self.assertEqual(t.attrs['sample_column'], 'sample')

    def test_sample_missing_labels_and_validation(self):
        a = stats_fixture()
        a.obs.loc['c0', 'sample'] = np.nan
        with self.assertRaisesRegex(ValueError, '1 cells'):
            self.summarize(a, sample_column='sample')
        with self.assertWarnsRegex(UserWarning, 'excluding 1 cells'):
            t = self.summarize(a, sample_column='sample', missing_groups='exclude')
        self.assertEqual(t[(t.group == 'A') & (t['sample'] == 's1')].n_cells.tolist(), [1, 1])
        with self.assertRaises(ValueError):
            self.summarize(a, sample_column='missing')
        with self.assertRaises(ValueError):
            self.summarize(a, sample_column='cluster')
        numeric = stats_fixture(); numeric.obs['number'] = np.arange(6.)
        with self.assertRaises(ValueError):
            self.summarize(numeric, sample_column='number')

    def test_counts_source_checked(self):
        a = stats_fixture()
        a.layers['counts'] = np.array([[0., 4.], [1., 0.], [2., 0.], [1., 6.],
                                       [10., 8.], [0., 2.]])
        self.summarize(a, source='layer:counts')
        a.layers['counts'] = a.layers['counts'] - 1
        with self.assertWarnsRegex(UserWarning, 'normalised or log-transformed'):
            self.summarize(a, source='layer:counts')
        a.layers['counts'] = np.array([[0., 4.], [1., 0.], [2., 0.], [1., 6.],
                                       [10., 8.5], [0., 2.]])
        with self.assertWarnsRegex(UserWarning, 'normalised or log-transformed'):
            self.summarize(a, source='layer:counts')

    def test_statistics_validation_and_empty_request(self):
        a = stats_fixture()
        for bad in ('median', ['median', 'median'], ['median', 'nope'], [1], 3,
                    np.array([['median', 'mean']])):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.summarize(a, statistics=bad)
        for bad in (1, 0, 'yes'):
            with self.assertRaises(TypeError):
                self.summarize(a, nonzero_only=bad)
        empty = self.summarize(a, statistics=[])
        self.assertEqual(empty.columns.tolist(), ['group', 'feature', 'n_cells', 'n_valid',
                                                  'n_missing'])
        indexed = self.summarize(a, statistics=pd.Index(['median']))
        self.assertEqual(indexed.columns.tolist()[-1], 'median')
        array = self.summarize(a, statistics=np.array(['median']))
        self.assertEqual(array.columns.tolist()[-1], 'median')

    def test_empty_group_kept_in_pool_mode_not_sample_mode(self):
        a = stats_fixture()
        pool = self.summarize(a, statistics=['median'])
        self.assertEqual(pool[pool.group == 'unused'].n_cells.tolist(), [0, 0])
        self.assertTrue(pool[pool.group == 'unused']['median'].isna().all())
        sampled = self.summarize(a, sample_column='sample')
        self.assertNotIn('unused', set(sampled.group.astype(str)))


class PlotTests(unittest.TestCase):
    def setUp(self):
        self.existing = set(plt.get_fignums())
        self.a = fixture()

    def tearDown(self):
        for number in set(plt.get_fignums()) - self.existing:
            plt.close(number)

    def embedding(self, **kwargs):
        opts = dict(reduction='demo'); opts.update(kwargs)
        return v.plot_embedding(self.a, **opts)

    def feature(self, **kwargs):
        opts = dict(reduction='demo', source='X', feature='g1'); opts.update(kwargs)
        return v.plot_feature(self.a, **opts)

    def drawn(self, plot):
        drawn = plot.draw(show=False)
        ax, = drawn.axes
        return drawn, ax

    @staticmethod
    def legend_texts(drawn):
        from matplotlib.offsetbox import AnchoredOffsetbox
        import matplotlib.text as mt
        return [t.get_text() for box in drawn.get_children()
                if isinstance(box, AnchoredOffsetbox) for t in box.findobj(mt.Text)]

    def test_plotnine_summary_and_linear_composition_reuse(self):
        import plotnine
        result = summary(self.a)
        with patch.object(v, 'summarize_expression', side_effect=AssertionError('recomputed')):
            first = v.plot_expression_summary(result, feature='g1', groupby='cluster')
            second = v.plot_expression_summary(result, feature='g0', groupby='cluster')
        self.assertIsInstance(first, plotnine.ggplot)
        self.assertIsInstance(first | second, plotnine.composition._beside.Beside)
        self.assertEqual(first.data['group_label'].astype(object).tolist(), ['a', 'unused', 'b'])
        with self.assertRaises(ValueError):
            v.plot_expression_summary(result, feature='missing')

    def check_offsets(self, ax):
        np.testing.assert_equal(ax.collections[0].get_offsets(), self.a.obsm['X_demo'][:, :2])

    def test_embedding_plain_coordinates_and_labels(self):
        plot = self.embedding(); drawn, ax = self.drawn(plot); self.check_offsets(ax)
        self.assertEqual(plot.labels.x, 'demo_1'); self.assertEqual(plot.labels.y, 'demo_2')
        self.assertEqual(len(drawn.axes), 1)

    def test_continuous_nan_zero_all_cells_original_order(self):
        plot = self.embedding(color='number'); drawn, ax = self.drawn(plot); self.check_offsets(ax)
        face = ax.collections[0].get_facecolor()
        np.testing.assert_allclose(face[1, :3], to_rgba('#bdbdbd')[:3], atol=1e-3)
        for index in (0, 2, 3):
            self.assertFalse(np.allclose(face[index, :3], to_rgba('#bdbdbd')[:3], atol=1e-3))
        self.assertEqual(self.legend_texts(drawn)[0], 'number')

    def test_categorical_observed_declaration_order(self):
        plot = self.embedding(color='cluster'); drawn, ax = self.drawn(plot); self.check_offsets(ax)
        self.assertEqual(self.legend_texts(drawn), ['cluster', 'a', 'b'])

    def test_bool_discrete(self):
        plot = self.embedding(color='boolean')
        self.assertEqual(self.legend_texts(plot.draw(show=False)), ['boolean', 'True', 'False'])

    def test_missing_legend_conflicts(self):
        self.a.obs['labels'] = pd.Categorical(['Missing', '<NA>', None, 'Missing'],
                                              categories=['unused', '<NA>', 'Missing'])
        plot = self.embedding(color='labels'); drawn, ax = self.drawn(plot)
        self.assertEqual(self.legend_texts(drawn),
                         ['labels', '<NA>', 'Missing', '<NA> (NA)'])
        self.check_offsets(ax)

    def test_all_na_discrete(self):
        self.a.obs['all'] = pd.array([None] * 4, dtype='string')
        plot = self.embedding(color='all'); drawn, ax = self.drawn(plot); self.check_offsets(ax)
        self.assertEqual(self.legend_texts(drawn), ['all', 'Missing'])

    def test_all_na_continuous(self):
        self.a.obs['all'] = np.nan
        plot = self.embedding(color='all'); drawn, ax = self.drawn(plot); self.check_offsets(ax)
        self.assertEqual(len(drawn.axes), 1)
        self.assertEqual(self.legend_texts(drawn), [])

    def test_discrete_default_uses_hue_and_custom_mapping_wins(self):
        from sctidy.plotting.palettes import sctidy_palette
        plot = self.embedding(color='cluster'); drawn, ax = self.drawn(plot)
        expected = [to_rgba(c)[:3] for c in sctidy_palette(2, 'hue')]
        # Fixture cells are ordered b, b, a, a; declared levels are a, b.
        np.testing.assert_allclose(ax.collections[0].get_facecolor()[:, :3],
                                   [expected[1]] * 2 + [expected[0]] * 2, atol=1e-3)
        custom = {'a': '#123456', 'b': '#ABCDEF'}
        before = custom.copy()
        plot = self.embedding(color='cluster', color_values=custom)
        drawn, ax = self.drawn(plot)
        self.assertEqual(custom, before)
        np.testing.assert_allclose(ax.collections[0].get_facecolor()[:, :3],
                                   [to_rgba(custom['b'])[:3]] * 2 + [to_rgba(custom['a'])[:3]] * 2,
                                   atol=1e-3)

    def test_palette_colors_and_no_uns_use(self):
        plot = self.embedding(color='cluster', palette={'a': '#000000', 'b': 'yellow'})
        _, ax = self.drawn(plot)
        np.testing.assert_allclose(ax.collections[0].get_facecolor()[:, :3],
                                   [to_rgba('yellow')[:3]] * 2 + [to_rgba('black')[:3]] * 2,
                                   atol=1e-3)

    def test_string_object_and_nullable_numeric_bool(self):
        for values in [pd.array([1, None, 0, 2], dtype='Int64'),
                       pd.array([True, None, False, True], dtype='boolean'),
                       np.array(['b', 'a', None, 'b'], dtype=object)]:
            self.a.obs['col'] = values
            plot = self.embedding(color='col'); _, ax = self.drawn(plot); self.check_offsets(ax)

    def test_selected_components_only_and_swapped(self):
        plot = self.embedding(components=(1, 0)); _, ax = self.drawn(plot)
        np.testing.assert_equal(ax.collections[0].get_offsets(), self.a.obsm['X_demo'][:, [1, 0]])
        self.assertEqual(plot.labels.x, 'demo_2')

    def test_sparse_embedding_only_selected_densified(self):
        self.a.obsm['X_demo'] = sparse.csr_matrix(self.a.obsm['X_demo'])
        original = sparse.csc_matrix.toarray
        def guard(matrix, *args, **kwargs):
            self.assertEqual(matrix.shape, (4, 2))
            return original(matrix, *args, **kwargs)
        with patch.object(sparse.csc_matrix, 'toarray', guard):
            plot = self.embedding(); _, ax = self.drawn(plot)
        np.testing.assert_equal(ax.collections[0].get_offsets(), [[0, 1], [2, 3], [4, 5], [6, 7]])

    def test_dataframe_embedding(self):
        self.a.obsm['df'] = pd.DataFrame({'one': [0., 2, 4, 6], 'two': [1., 3, 5, 7], 'unused': ['x'] * 4}, index=self.a.obs_names)
        plot = self.embedding(reduction='df'); _, ax = self.drawn(plot); self.check_offsets(ax)

    def test_feature_raw_axis_labels_and_values(self):
        raw = ad.AnnData(np.array([[0], [-2], [np.nan], [6.]]), obs=self.a.obs.copy(), var=pd.DataFrame(index=['extra']))
        self.a.raw = raw
        plot = self.feature(source='raw', feature='extra'); drawn, ax = self.drawn(plot)
        self.check_offsets(ax)
        face = ax.collections[0].get_facecolor()
        np.testing.assert_allclose(face[2, :3], to_rgba('#bdbdbd')[:3], atol=1e-3)
        for index in (0, 1, 3):
            self.assertFalse(np.allclose(face[index, :3], to_rgba('#bdbdbd')[:3], atol=1e-3))
        self.assertEqual(plot.labels.title, 'extra')
        self.assertEqual(self.legend_texts(drawn)[0], 'extra (raw)')

    def test_feature_na_gray_not_colorbar(self):
        plot = self.feature(); drawn, ax = self.drawn(plot); self.check_offsets(ax)
        face = ax.collections[0].get_facecolor()
        np.testing.assert_allclose(face[[0, 3], :3], [to_rgba('#bdbdbd')[:3]] * 2, atol=1e-3)
        scale = [s for s in plot.scales if type(s).__name__ == 'scale_color_gradientn']
        self.assertEqual(len(scale), 1)
        vmin, vmax = scale[0].limits
        self.assertLessEqual(vmin, 0)
        self.assertGreaterEqual(vmax, 4)

    def test_feature_all_na_and_constant_zero(self):
        for value in [np.nan, 0., -2.]:
            self.a.X[:, 0] = value
            plot = self.feature(feature='g0'); drawn, ax = self.drawn(plot); self.check_offsets(ax)
            if np.isnan(value):
                self.assertEqual(len(drawn.axes), 1)
                self.assertEqual(self.legend_texts(drawn), [])
            else:
                self.assertTrue(self.legend_texts(drawn))
                scale = [s for s in plot.scales if type(s).__name__ == 'scale_color_gradientn']
                self.assertTrue(all(np.isfinite(scale[0].limits)))

    def test_feature_sparse_no_full_dense(self):
        self.a = fixture('csr')
        with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('dense')), \
             patch.object(sparse.csc_matrix, 'toarray', side_effect=AssertionError('dense')), \
             patch.object(ad.AnnData, 'copy', side_effect=AssertionError('copy')):
            plot = self.feature()
        _, ax = self.drawn(plot)
        self.check_offsets(ax)

    def test_axes_identity_and_single_new_figure(self):
        import plotnine
        for call in [self.embedding, self.feature]:
            _, ax = plt.subplots(); before = set(plt.get_fignums())
            self.assertIs(call(ax=ax), ax)
            self.assertEqual(before, set(plt.get_fignums()))
            new = call()
            self.assertIsInstance(new, plotnine.ggplot)
            # A ggplot is lazy: no pyplot figure is created before drawing.
            self.assertEqual(set(plt.get_fignums()), before)
            self.assertEqual(len(new.draw(show=False).axes), 1)

    def test_input_rc_uns_and_palette_readonly_no_show_save(self):
        before = snapshot(self.a); rc = dict(matplotlib.rcParams)
        palette = {'a': 'red', 'b': 'blue'}; p = pickle.dumps(palette)
        with patch.object(plt, 'show', side_effect=AssertionError('show')), \
             patch.object(matplotlib.figure.Figure, 'savefig', side_effect=AssertionError('save')):
            self.embedding(color='cluster', palette=palette, show=False); self.feature(show=False)
        self.assertEqual(snapshot(self.a), before); self.assertEqual(pickle.dumps(palette), p)
        self.assertEqual(dict(matplotlib.rcParams), rc)

    def test_view_plot_does_not_materialize(self):
        self.a = self.a[:2, :]; before = snapshot(self.a)
        self.embedding(color='cluster'); self.feature()
        self.assertTrue(self.a.is_view); self.assertEqual(snapshot(self.a), before)

    def test_bad_embedding_parameters_no_new_figures(self):
        for opts in [dict(reduction='umap'), dict(reduction=None), dict(reduction='X_demo'), dict(reduction='DEMO'), dict(components=(0, 0)), dict(components=(True, 1)),
                     dict(components=(0, 3)), dict(components=(-1, 1)), dict(components=(0., 1)),
                     dict(components=(0,)), dict(components=None), dict(color='g0'), dict(color=1),
                     dict(point_size=0), dict(point_size=True), dict(point_size=np.inf), dict(point_alpha=True),
                     dict(point_alpha=-.1), dict(point_alpha=1.1), dict(point_alpha=np.nan), dict(na_color='not-a-color'),
                     dict(ax='axes'), dict(palette={'a': 'red'}), dict(color='number', palette={}),
                     dict(color='cluster', palette={'a': 'badcolor', 'b': 'red'}),
                     dict(color='cluster', palette={'a':'red', 'b':'blue', 'unused':'green'})]:
            before = set(plt.get_fignums())
            with self.subTest(opts=opts), self.assertRaises((ValueError, TypeError, KeyError)):
                self.embedding(**opts)
            self.assertEqual(set(plt.get_fignums()), before)

    def test_bad_color_types_and_inf_no_figures(self):
        for values in [[1, 'a', None, 'b'], pd.Categorical([1, 2, 1, 2]), [0, np.inf, 1, 2], [1j] * 4]:
            self.a.obs['bad'] = values; before = set(plt.get_fignums())
            with self.assertRaises((ValueError, TypeError)):
                self.embedding(color='bad')
            self.assertEqual(set(plt.get_fignums()), before)

    def test_bad_coordinates_no_figures(self):
        for value in [np.array([[np.nan, 1]] * 4), np.array([[np.inf, 1]] * 4),
                      np.ones((4, 2), dtype=bool), np.ones((4, 2), dtype=complex),
                      pd.DataFrame({'obs_id': range(4), 'b': range(4)}, index=self.a.obs_names)]:
            self.a.obsm['bad'] = value; before = set(plt.get_fignums())
            with self.assertRaises((ValueError, TypeError)):
                self.embedding(reduction='bad')
            self.assertEqual(set(plt.get_fignums()), before)

    def test_misaligned_dataframe_index_rejected(self):
        self.a.obsm['df'] = pd.DataFrame(np.ones((4, 2)), index=self.a.obs_names, columns=['x', 'y'])
        self.a.obsm['df'].index = self.a.obs_names[::-1]
        before = set(plt.get_fignums())
        with self.assertRaises(ValueError):
            self.embedding(reduction='df')
        self.assertEqual(set(plt.get_fignums()), before)

    def test_bad_feature_inputs_no_figures(self):
        for opts in [dict(feature=['g0']), dict(feature='S'), dict(feature=''), dict(source='auto'),
                     dict(cmap='bad-cmap'), dict(cmap=None), dict(point_size=0), dict(ax=1)]:
            before = set(plt.get_fignums())
            with self.subTest(opts=opts), self.assertRaises((ValueError, TypeError)):
                self.feature(**opts)
            self.assertEqual(set(plt.get_fignums()), before)
        self.a.X[0, 1] = np.inf
        with self.assertRaises(ValueError):
            self.feature()
        self.assertEqual(set(plt.get_fignums()), before)

    def test_real_agg_png_svg_rendering(self):
        # Explicit test artifacts only; no automatic saving.
        with tempfile.TemporaryDirectory() as folder:
            for name, plot in [('embedding', self.embedding(color='cluster')),
                               ('feature', self.feature())]:
                figure = plot.draw(show=False)
                png = Path(folder) / f'sctidy_visualization_{name}.png'
                svg = Path(folder) / f'sctidy_visualization_{name}.svg'
                figure.savefig(png); figure.savefig(svg)
                self.assertTrue(png.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
                self.assertGreater(png.stat().st_size, 1000)
                self.assertIn('<svg', svg.read_text()); self.assertGreater(svg.stat().st_size, 1000)


if __name__ == '__main__':
    unittest.main()
