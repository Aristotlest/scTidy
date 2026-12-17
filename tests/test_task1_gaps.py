"""Synthetic-only task-1 mainline gap tests; no scientific input files.

Written with unittest so both ``python -m unittest`` and ``pytest`` discover it.
"""
import tempfile
import unittest
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.qc.metrics import calculate_gene_qc
from sctidy.qc.filtering import filter_qc
from sctidy.qc.flags import flag_sc_qc, filter_flagged_cells, summarize_cell_retention
from sctidy.annotation.manual_labels import annotate_cells_manual, summarize_celltype_qc
from sctidy.annotation.markers import find_all_markers
from sctidy.core.tidy_object import sctidy_object
from sctidy.pp.scanpy_workflow import mark_low_expression, scale_data, normalize_log1p, select_highly_variable
from sctidy.pp.dimensionality import run_pca, build_neighbors, run_scanpy_umap
from sctidy.clustering.graph_clusters import find_clusters


def counts_fixture():
    matrix = np.array([[2, 3, 5, 0], [0, 0, 4, 0], [0, 0, 0, 0]], dtype=np.int64)
    a = ad.AnnData(matrix, obs=pd.DataFrame(index=['c1', 'c2', 'zero']),
                   var=pd.DataFrame({'qc_mt': [0., 1., np.nan, np.nan],
                                     'qc_ribo': [0., 0., np.nan, np.nan],
                                     'qc_hb': [0., 0., np.nan, np.nan]},
                                    index=['TP53', 'MT-CYB', 'unknown', 'empty']))
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}},
                       'defaults': {'source': 'X'}}
    return a


def flag_fixture():
    obs = pd.DataFrame({
        'nCount_RNA': [50., 40., 1000., 60., 70., 1000.],
        'nFeature_RNA': [60., 10., 70., 80., np.nan, 90.],
        'pct_mt': [5., 6., 7., 30., 8., 40.],
        'sample': ['s1', 's1', 's1', 's2', 's2', 's2'],
    }, index=['c0', 'c1', 'c2', 'c3', 'c4', 'c5'])
    a = ad.AnnData(np.ones((6, 2), dtype=np.int64), obs=obs,
                   var=pd.DataFrame(index=['g1', 'g2']))
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}},
                       'defaults': {'source': 'X'}}
    return a


def expression_fixture(n_obs=80, n_vars=50, seed=3):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(0.5, size=(n_obs, n_vars)).astype(np.int64)
    groups = np.array(['A'] * (n_obs // 2) + ['B'] * (n_obs // 2))
    # Group-specific genes are absent in the other group so detection support is
    # separable; background genes stay low but nonzero.
    counts[groups == 'A', 6:12] = 0
    counts[groups == 'B', :6] = 0
    counts[groups == 'A', :6] += rng.poisson(8, size=(n_obs // 2, 6))
    counts[groups == 'B', 6:12] += rng.poisson(8, size=(n_obs // 2, 6))
    # Empty droplets retained as realistic zero-count cells for the explicit filter.
    counts[-6:, :] = 0
    samples = np.array(['s1', 's2', 's1', 's2'] * (n_obs // 4))
    obs = pd.DataFrame({'group': pd.Categorical(groups, categories=['A', 'B']),
                        'sample': samples,
                        'batch': samples}, index=[f'c{i}' for i in range(n_obs)])
    genes = [f'g{i}' for i in range(n_vars)]
    var = pd.DataFrame({'qc_mt': np.zeros(n_vars),
                        'qc_ribo': np.zeros(n_vars),
                        'qc_hb': np.zeros(n_vars)}, index=genes)
    var.loc[genes[0], 'qc_mt'] = 1.
    var.loc[genes[1], 'qc_ribo'] = 1.
    a = ad.AnnData(sparse.csr_matrix(counts), obs=obs, var=var)
    a.layers['counts'] = a.X.copy()
    a.layers['spliced'] = sparse.csr_matrix(rng.poisson(1.0, size=(n_obs, n_vars)))
    a.layers['unspliced'] = sparse.csr_matrix(rng.poisson(.5, size=(n_obs, n_vars)))
    a.uns['sctidy'] = {'sources': {'layer:counts': {'kind': 'counts'}},
                       'defaults': {'source': 'layer:counts'},
                       'schema_version': '1.0'}
    return a


class GeneQCTests(unittest.TestCase):
    def test_arithmetic_non_destructive_and_alias(self):
        a = counts_fixture()
        before = a.X.copy()
        out = calculate_gene_qc(a, source='X')
        self.assertIsNot(out, a)
        self.assertEqual(out.var['gene_qc_n_cells_detected'].tolist(), [1, 1, 2, 0])
        np.testing.assert_allclose(out.var['gene_qc_pct_cells_detected'],
                                   [100 / 3, 100 / 3, 200 / 3, 0.])
        self.assertEqual(out.var['gene_qc_total_counts'].tolist(), [2, 3, 9, 0])
        np.testing.assert_allclose(out.var['gene_qc_mean_counts'], [2 / 3, 1., 3., 0.])
        np.testing.assert_array_equal(a.X, before)
        self.assertNotIn('gene_qc_total_counts', a.var)
        self.assertNotIn('gene_qc', a.uns['sctidy'])
        self.assertEqual(out.uns['sctidy']['gene_qc']['n_zero_total_features'], 1)

    def test_zero_total_is_valid_and_collision_and_inplace(self):
        a = counts_fixture()
        out = calculate_gene_qc(a, source='X')
        self.assertEqual(out.var.loc['empty', 'gene_qc_n_cells_detected'], 0)
        self.assertEqual(out.var.loc['empty', 'gene_qc_mean_counts'], 0.)
        self.assertFalse(pd.isna(out.var.loc['empty', 'gene_qc_mean_counts']))
        with self.assertRaises(ValueError):
            calculate_gene_qc(out, source='X')
        a.var['gene_qc_total_counts'] = -1
        with self.assertRaises(ValueError):
            calculate_gene_qc(a, source='X')
        self.assertIs(calculate_gene_qc(out, source='X', overwrite=True, inplace=True), out)
        self.assertEqual(out.var['gene_qc_total_counts'].tolist(), [2, 3, 9, 0])

    def test_raw_axis_mismatch_rejected_and_wrapper(self):
        a = counts_fixture()
        a.layers['counts'] = a.X.copy()
        a.uns['sctidy']['sources']['layer:counts'] = {'kind': 'counts'}
        out = calculate_gene_qc(a, source='layer:counts')
        self.assertEqual(out.var['gene_qc_total_counts'].tolist(), [2, 3, 9, 0])
        raw = ad.AnnData(np.ones((3, 2), dtype=int), obs=a.obs.copy(),
                         var=pd.DataFrame(index=['other1', 'other2']))
        a.raw = raw
        a.uns['sctidy']['sources']['raw'] = {'kind': 'counts'}
        with self.assertRaises(ValueError):
            calculate_gene_qc(a, source='raw')
        wrapped = sctidy_object(counts_fixture())
        result = wrapped.calculate_gene_qc(source='X')
        self.assertIsInstance(result, sctidy_object)
        self.assertIsNot(result, wrapped)
        self.assertIs(wrapped, wrapped.calculate_gene_qc(source='X', inplace=True))


class QCFlagTests(unittest.TestCase):
    def run_flags(self, a, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            kwargs.setdefault('batch_column', None)     # flag_fixture has no sample_id
            return flag_sc_qc(a, **kwargs)

    def fixed(self, a, missing='flag', **kwargs):
        return self.run_flags(a, method='fixed',
                              thresholds={'nCount_RNA': (None, 100),
                                          'nFeature_RNA': (50, None),
                                          'pct_mt': (None, 20)},
                              missing=missing, **kwargs)

    def test_overwrite_drops_only_flag_columns_it_owns(self):
        # A rerun removes the previous run's per-metric columns, not user columns sharing the prefix.
        out = self.fixed(flag_fixture())
        out.obs['qc_flag_manual'] = True
        again = self.run_flags(out, method='fixed', thresholds={'pct_mt': (None, 20)},
                               missing='flag', overwrite=True)
        flags = [c for c in again.obs if c.startswith('qc_flag_')]
        self.assertEqual(sorted(flags), ['qc_flag_manual', 'qc_flag_pct_mt', 'qc_flag_reasons',
                                         'qc_flag_severity'])

    def test_overwrite_after_merge_drops_the_samples_flag_columns(self):
        # After merging, each sample's flag record sits under uns['sctidy']['samples']; a rerun
        # with fewer metrics must not keep a stale per-metric column next to the new qc_flag.
        from sctidy.workflows.samples_workflow import _merge_samples
        a = flag_fixture()
        parts = {name: self.fixed(a[a.obs['sample'] == name].copy()) for name in ('s1', 's2')}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            merged = _merge_samples(parts, 'sample_id')
        self.assertNotIn('qc_flags', merged.uns['sctidy'])
        self.assertIn('qc_flag_nCount_RNA', merged.obs)
        merged.obs['qc_flag_manual'] = True
        again = self.run_flags(merged, method='fixed', thresholds={'pct_mt': (None, 20)},
                               missing='flag', overwrite=True)
        flags = [c for c in again.obs if c.startswith('qc_flag_')]
        self.assertEqual(sorted(flags), ['qc_flag_manual', 'qc_flag_pct_mt', 'qc_flag_reasons',
                                         'qc_flag_severity'])

    def test_high_counts_review_not_fail_or_doublet(self):
        a = flag_fixture()
        out = self.fixed(a)
        self.assertFalse(out.obs.loc['c2', 'qc_flag'])
        self.assertTrue(out.obs.loc['c2', 'qc_review'])
        self.assertEqual(out.obs.loc['c2', 'qc_flag_severity'], 'review')
        self.assertIn('review:nCount_RNA', out.obs.loc['c2', 'qc_flag_reasons'])
        self.assertTrue(out.obs.loc['c1', 'qc_flag'])
        self.assertEqual(out.obs.loc['c1', 'qc_flag_nFeature_RNA'], 'low')
        self.assertTrue(out.obs.loc['c3', 'qc_flag'])
        self.assertEqual(out.obs.loc['c3', 'qc_flag_pct_mt'], 'high')
        self.assertTrue(out.obs.loc['c4', 'qc_missing'])
        self.assertEqual(out.obs.loc['c4', 'qc_flag_severity'], 'review')
        self.assertTrue(out.obs.loc['c5', 'qc_flag'])
        self.assertTrue(out.obs.loc['c5', 'qc_review'])
        self.assertEqual(out.n_obs, a.n_obs)
        self.assertNotIn('scrublet_class', out.obs)
        self.assertNotIn('scrublet_score', out.obs)
        self.assertNotIn('nCount_RNA', out.uns['sctidy']['qc_flags']['config']['qc_columns'][1:])
        self.assertIn('review only', out.uns['sctidy']['qc_flags']['config']['high_counts_policy'])
        # Input is untouched by the default call.
        self.assertNotIn('qc_flag', a.obs)
        self.assertNotIn('qc_flags', a.uns['sctidy'])

    def test_missing_error_and_explicit_flag(self):
        a = flag_fixture()
        with self.assertRaises(ValueError):
            self.fixed(a, missing='error')
        out = self.fixed(a)
        self.assertIn('missing:nFeature_RNA', out.obs.loc['c4', 'qc_flag_reasons'])

    def test_mad_thresholds_match_filter_qc(self):
        a = flag_fixture()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            flagged = flag_sc_qc(a, method='mad', qc_columns=['nCount_RNA'], batch_column=None,
                                 directions={'nCount_RNA': 'both'},
                                 log_columns=['nCount_RNA'], n_mads=1.0)
            filtered = filter_qc(a, method='mad', qc_columns=['nCount_RNA'], batch_column=None,
                                 directions={'nCount_RNA': 'both'},
                                 log_columns=['nCount_RNA'], n_mads=1.0,
                                 missing='keep')
        left = flagged.uns['sctidy']['qc_flags']['thresholds'].iloc[0]
        right = filtered.uns['sctidy']['qc_filter']['thresholds'].iloc[0]
        for name in ('eval_median', 'eval_mad', 'eval_lower', 'eval_upper'):
            self.assertAlmostEqual(left[name], right[name])
        self.assertEqual(left['metric'], right['metric'])

    def test_filter_default_keeps_review_and_explicit_review_removal(self):
        a = flag_fixture()
        flagged = self.fixed(a)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            kept = filter_flagged_cells(flagged, sample_column='sample')
            strict = filter_flagged_cells(flagged, exclude_review=True)
        self.assertEqual(kept.obs_names.tolist(), ['c0', 'c2', 'c4'])
        self.assertEqual(strict.obs_names.tolist(), ['c0'])
        summary = kept.uns['sctidy']['qc_flag_filter']['summary'].set_index('sample_id')
        self.assertEqual(summary.loc['s1', 'removed_fail'], 1)
        self.assertEqual(summary.loc['s2', 'removed_fail'], 2)
        self.assertEqual(summary.loc['s1', 'removed_total'], 1)
        self.assertEqual(summary.loc['s2', 'removed_total'], 2)
        self.assertEqual(flagged.n_obs, 6)
        self.assertNotIn('qc_filter', kept.uns['sctidy'])

    def test_wrapper_and_signature_aliases(self):
        obj = sctidy_object(flag_fixture())
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            result = obj.flag_sc_qc(method='fixed', batch_column=None,
                                  thresholds={'nCount_RNA': (None, 100),
                                              'nFeature_RNA': (50, None),
                                              'pct_mt': (None, 20)},
                                  missing='flag')
            self.assertIsInstance(result, sctidy_object)
            self.assertIs(obj.flag_sc_qc(method='fixed', batch_column=None,
                                       thresholds={'nCount_RNA': (None, 100),
                                                   'nFeature_RNA': (50, None),
                                                   'pct_mt': (None, 20)},
                                       missing='flag', inplace=True), obj)


class RetentionTests(unittest.TestCase):
    def audit_fixture(self):
        obs = pd.DataFrame({'qc_flag': [False, False, False],
                            'qc_review': [False, True, False],
                            'qc_missing': [False, False, False]},
                           index=['c1', 'c3', 'c4'])
        a = ad.AnnData(np.ones((3, 2), dtype=int), obs=obs,
                       var=pd.DataFrame(index=['g1', 'g2']))
        qc_cells = pd.DataFrame({'keep': [False, True, True, True, True],
                                 'reasons': ['low:q', '', '', '', '']},
                                index=['c0', 'c1', 'c2', 'c3', 'c4'])
        doublet_cells = pd.DataFrame(
            {'class': pd.Categorical(['singlet', 'doublet', 'singlet', None],
                                     categories=['singlet', 'doublet'])},
            index=['c1', 'c2', 'c3', 'c4'])
        a.uns['sctidy'] = {
            'qc_filter': {'config': {'n_before': 5, 'n_removed': 1}, 'cells': qc_cells},
            'scrublet': {'cells': doublet_cells,
                            'removal': {'unassessed': 'keep', 'input_cells': 4,
                                        'retained_cells': 3}},
        }
        return a

    def test_each_cell_counted_once(self):
        report = summarize_cell_retention(self.audit_fixture())
        cells = report['cells']
        self.assertEqual(cells.index.tolist(), ['c1', 'c3', 'c4', 'c0', 'c2'])
        self.assertEqual(cells.loc['c0', 'removed_by'], 'qc')
        self.assertEqual(cells.loc['c2', 'removed_by'], 'doublet')
        self.assertEqual(cells.loc['c1', 'doublet_status'], 'singlet')
        self.assertEqual(cells.loc['c4', 'doublet_status'], 'unassessed')
        stages = report['stages'].set_index('stage')['n_cells']
        self.assertEqual(int(stages['counted_universe']), 5)
        self.assertEqual(int(stages['retained']), 3)
        self.assertEqual(int(stages['removed_qc']), 1)
        self.assertEqual(int(stages['removed_doublet']), 1)
        self.assertEqual(report['summary']['n_cells'].sum(), 5)
        self.assertTrue(report['reconciles'])
        self.assertTrue(report['chain_verified'])
        self.assertTrue(report['conflicts'].empty)

    def test_conflict_is_reported_not_hidden(self):
        a = self.audit_fixture()
        a.uns['sctidy']['qc_filter']['cells'].loc['c1', 'keep'] = False
        report = summarize_cell_retention(a)
        self.assertFalse(report['conflicts'].empty)
        self.assertIn('recorded_removed_but_present',
                      set(report['conflicts']['issue']))

    def test_no_audit_is_unknown_not_fabricated(self):
        a = flag_fixture()
        report = summarize_cell_retention(a)
        self.assertEqual(int(report['stages'].set_index('stage').loc['counted_universe', 'n_cells']), 6)
        self.assertTrue((report['cells']['qc_status'] == 'unknown').all())
        self.assertTrue((report['cells']['doublet_status'] == 'not_scored').all())
        self.assertTrue(report['reconciles'])


class LowExpressionAndScaleTests(unittest.TestCase):
    def low_fixture(self):
        counts = np.array([[0, 1, 5], [0, 0, 5], [0, 0, 0]], dtype=np.int64)
        a = ad.AnnData(counts, obs=pd.DataFrame(index=['c1', 'c2', 'c3']),
                       var=pd.DataFrame(index=['g0', 'g1', 'g2']))
        a.layers['counts'] = a.X.copy()
        a.uns['sctidy'] = {'sources': {'layer:counts': {'kind': 'counts'}},
                           'defaults': {'source': 'layer:counts'}}
        return a

    def test_mark_low_expression_never_subsets(self):
        a = self.low_fixture()
        before = a.X.copy()
        out = mark_low_expression(a, source='layer:counts', min_cells=2)
        self.assertEqual(out.var['low_expression'].tolist(), [True, True, False])
        self.assertEqual(out.n_vars, 3)
        np.testing.assert_array_equal(a.X, before)
        self.assertFalse(len(a.var.columns))
        self.assertNotIn('highly_variable', out.var)
        with self.assertRaises(ValueError):
            mark_low_expression(out, source='layer:counts', min_cells=2)
        self.assertTrue(out.uns['sctidy']['scanpy_workflow']['mark_low_expression']['feature_removal'] is False)

    def test_scale_contract(self):
        a = self.low_fixture()
        a.layers['lognorm'] = sparse.csr_matrix(
            np.array([[0., 1., 4.], [1., 2., 5.], [2., 3., 6.]]))
        with self.assertRaises(ValueError):
            scale_data(a, source='layer:lognorm')
        out = scale_data(a, source='layer:lognorm', allow_dense=True)
        self.assertEqual(out.layers['scaled'].shape, a.shape)
        np.testing.assert_allclose(np.mean(out.layers['scaled'], axis=0), 0., atol=1e-12)
        np.testing.assert_allclose(np.std(out.layers['scaled'], axis=0, ddof=1), 1., atol=1e-12)
        self.assertNotIn('scaled', a.layers)
        with self.assertRaises(ValueError):
            scale_data(a, source='layer:lognorm', allow_dense=True, max_dense_bytes=1)
        a.var['pick'] = [True, False, True]
        masked = scale_data(a, source='layer:lognorm', allow_dense=True, mask_var='pick')
        self.assertTrue(sparse.isspmatrix_csr(masked.layers['scaled']))
        self.assertTrue(np.all(masked.layers['scaled'].toarray()[:, 1] == 0))
        self.assertFalse(np.all(masked.layers['scaled'].toarray()[:, 0] == 0))
        bad = a.copy()
        bad.layers['lognorm'] = sparse.csr_matrix(np.array([[0., np.nan, 1.], [1., 2., 3.], [2., 3., 4.]]))
        with self.assertRaises(ValueError):
            scale_data(bad, source='layer:lognorm', allow_dense=True)


class ClusteringTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(11)
        a = ad.AnnData(np.zeros((40, 6)), obs=pd.DataFrame(index=[f'c{i}' for i in range(40)]),
                       var=pd.DataFrame(index=[f'g{i}' for i in range(6)]))
        a.obsm['X_pca'] = rng.normal(size=(40, 6))
        return a

    def test_multiresolution_names_and_copy(self):
        a = self.fixture()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            nb = build_neighbors(a, route='scanpy', reduction='pca', n_neighbors=8, random_seed=3)
            out = find_clusters(nb, route='scanpy', graph_key='neighbors',
                                                 resolutions=[0.3, 0.8], random_seed=3)
        self.assertIn('scanpy_leiden_res_0_3', out.obs)
        self.assertIn('scanpy_leiden_res_0_8', out.obs)
        self.assertNotIn('scanpy_leiden_res_0_3', nb.obs)
        record = out.uns['sctidy']['dimensionality']['leiden_multiresolution']
        self.assertEqual(record['random_state'], 3)
        self.assertEqual(record['keys'], ['scanpy_leiden_res_0_3', 'scanpy_leiden_res_0_8'])
        with self.assertRaises(ValueError):
            find_clusters(nb, route='scanpy', graph_key='neighbors',
                                           resolutions=[0.3, 0.3])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            inplace = find_clusters(nb, route='scanpy', graph_key='neighbors',
                                                     resolutions=[0.5], inplace=True)
        self.assertIs(inplace, nb)
        self.assertIn('scanpy_leiden_res_0_5', nb.obs)


class MarkerTests(unittest.TestCase):
    def marker_fixture(self, **kwargs):
        a = expression_fixture(**kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            return normalize_log1p(a, source='layer:counts', layer='lognorm')

    def test_markers_support_and_filters(self):
        a = self.marker_fixture()
        before = a.X.copy()
        result = find_all_markers(a, source='layer:lognorm', groupby='group', route='scanpy',
                                  sample_column='sample', min_cells_group=5)
        self.assertEqual(set(result['cluster']), {'A', 'B'})
        self.assertTrue(len(result) > 0)
        self.assertTrue(set(result.loc[result.cluster == 'A', 'gene_id']).issubset({f'g{i}' for i in range(6)}))
        self.assertTrue(set(result.loc[result.cluster == 'B', 'gene_id']).issubset({f'g{i}' for i in range(6, 12)}))
        np.testing.assert_allclose(
            result['marker_score'],
            result['avg_log2_fc'] * result['pct_difference'] * result['pct_1'])
        self.assertTrue((result['n_cells_group'] >= 5).all())
        self.assertTrue((result['n_samples_group'] == 2).all())
        self.assertEqual((a.X != before).nnz, 0)
        with self.assertRaises(ValueError):
            find_all_markers(a, source='layer:counts', groupby='group', route='scanpy',
                             groups=['missing'])

    def test_qc_gene_exclusion_and_insufficient_groups(self):
        a = expression_fixture(n_obs=20, n_vars=12)
        a.var.index = ['MT-CO1', 'RPL13A', 'MALAT1'] + [f'g{i}' for i in range(9)]
        a.var['qc_mt'] = [1.] + [0.] * 11
        a.var['qc_ribo'] = [0., 1.] + [0.] * 10
        a.var['qc_hb'] = 0.
        a.layers['counts'] = a.X.copy()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            a = normalize_log1p(a, source='layer:counts', layer='lognorm')
        result = find_all_markers(a, source='layer:lognorm', groupby='group', route='scanpy',
                                  min_cells_group=3)
        self.assertFalse(set(result['gene_id']) & {'MT-CO1', 'RPL13A', 'MALAT1'})
        small = a[:4].copy()
        small.obs['group'] = pd.Categorical(['A', 'A', 'B', 'B'])
        with self.assertRaises(ValueError):
            find_all_markers(small, source='layer:lognorm', groupby='group', route='scanpy',
                             min_cells_group=3)


class AnnotationTests(unittest.TestCase):
    def fixture(self):
        a = expression_fixture(n_obs=40, n_vars=20)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            return normalize_log1p(a, source='layer:counts', layer='lognorm')

    def test_evidence_uncertainty_and_original_clusters(self):
        a = self.fixture()
        default = annotate_cells_manual(a, groupby='group', mapping={'A': 'Alpha'},
                                        column='celltype')
        # The default keeps the label of groups absent from mapping.
        self.assertEqual(int((default.obs['celltype'] == 'B').sum()), 20)
        self.assertEqual(default.uns['sctidy']['manual_annotation']['celltype']['n_uncertain'], 0)
        out = annotate_cells_manual(a, groupby='group', mapping={'A': 'Alpha'},
                                    evidence={'A': 'synthetic panel A'},
                                    column='celltype', unmapped='uncertain')
        self.assertEqual(int((out.obs['celltype'] == 'Alpha').sum()), 20)
        self.assertEqual(int((out.obs['celltype'] == 'Uncertain').sum()), 20)
        self.assertIn('group', out.obs)
        self.assertEqual(set(out.obs['group'].cat.categories), {'A', 'B'})
        record = out.uns['sctidy']['manual_annotation']['celltype']
        self.assertEqual(record['original_cluster_column'], 'group')
        self.assertEqual(record['n_uncertain'], 20)
        table = record['mapping_table'].set_index('group')
        self.assertEqual(table.loc['A', 'label'], 'Alpha')
        self.assertEqual(table.loc['A', 'evidence'], 'synthetic panel A')
        self.assertTrue(bool(table.loc['B', 'uncertain']))
        with self.assertRaises(ValueError):
            annotate_cells_manual(a, groupby='group', mapping={'A': 'Alpha'},
                                  column='celltype', unmapped='error')
        with self.assertRaises(ValueError):
            annotate_cells_manual(a, groupby='group', mapping={'A': 'Alpha'},
                                  column='group')
        obj = sctidy_object(self.fixture())
        self.assertIs(obj.annotate_cells_manual(groupby='group', mapping={'A': 'Alpha'},
                                              evidence={'A': 'e'}, column='celltype',
                                              inplace=True), obj)

    def test_post_annotation_support_counts(self):
        a = self.fixture()
        a.obs['qc_flag'] = [True] * 4 + [False] * 36
        a.obs['qc_review'] = [False] * 4 + [True] * 4 + [False] * 32
        a.obs['qc_missing'] = False
        a.obs['scrublet_class'] = pd.Categorical(
            ['doublet'] * 4 + ['singlet'] * 30 + [None] * 6,
            categories=['singlet', 'doublet'])
        ann = annotate_cells_manual(a, groupby='group', mapping={'A': 'Alpha'},
                                    evidence={'A': 'e'}, column='celltype')
        before = ann.n_obs
        table = summarize_celltype_qc(ann, sample_column='sample', cell_type_column='celltype')
        self.assertEqual(int(table['n_cells'].sum()), before)
        self.assertEqual(int(table['n_qc_fail'].sum()), 4)
        self.assertEqual(int(table['n_qc_review'].sum()), 4)
        self.assertEqual(int(table['n_doublet'].sum()), 4)
        self.assertEqual(int(table['n_unassessed'].sum()), 6)
        self.assertEqual(str(table['n_qc_fail'].dtype), 'Int64')
        self.assertEqual(ann.n_obs, before)
        self.assertEqual(
            len(sctidy_object(ann).summarize_celltype_qc(
                sample_column='sample', cell_type_column='celltype')), 4)

    def test_unavailable_sources_are_na_not_zero(self):
        a = self.fixture()
        ann = annotate_cells_manual(a, groupby='group', mapping={'A': 'Alpha'},
                                    column='celltype')
        ann.obs['scrublet_class'] = pd.Categorical(
            ['singlet'] * 40, categories=['singlet', 'doublet'])
        table = summarize_celltype_qc(ann, sample_column='sample', cell_type_column='celltype')
        self.assertTrue(table['n_qc_fail'].isna().all())
        self.assertTrue(table['pct_qc_fail'].isna().all())
        self.assertTrue((table['n_doublet'] == 0).all())


class EndToEndTests(unittest.TestCase):
    def test_linear_synthetic_workflow_and_h5ad_roundtrip(self):
        a = expression_fixture()
        a.obs['valid_zero_or_na'] = [0., np.nan] * 40
        a.obs['label_or_na'] = pd.Categorical(['known', None] * 40, categories=['known', 'unused'])
        a.var['feature_note'] = pd.Categorical(['kept'] * a.n_vars, categories=['kept', 'unused'])
        a.raw = a.copy()
        a.uns['custom_metadata'] = {'values': np.array([0., np.nan]), 'label': 'retain'}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            qc = calculate_gene_qc(calculate_qc := __import__('sctidy.qc.metrics', fromlist=['_']).calculate_qc(a, source='layer:counts'),
                                   source='layer:counts')
            flagged = flag_sc_qc(qc, method='fixed', batch_column=None,
                                 thresholds={'nCount_RNA': (20, None),
                                             'nFeature_RNA': (5, None),
                                             'pct_mt': (None, 50)},
                                 missing='flag')
            retained = filter_flagged_cells(flagged, sample_column='sample')
            normalized = normalize_log1p(retained, source='layer:counts', layer='lognorm')
            low = mark_low_expression(normalized, source='layer:counts', min_cells=5)
            hvg = select_highly_variable(low, source='layer:lognorm', route='scanpy',
                                         n_top_genes=20)
            scaled = scale_data(hvg, source='layer:lognorm', allow_dense=True,
                                max_dense_bytes=1_000_000_000)
            pca = run_pca(scaled, source='layer:scaled', mask_var='highly_variable',
                          n_comps=10, random_seed=7)
            neighbors = build_neighbors(pca, route='scanpy', reduction='pca', n_neighbors=10,
                                        dims=10, random_seed=7)
            multi = find_clusters(neighbors, route='scanpy', graph_key='neighbors',
                                                    resolutions=[0.2, 0.6], random_seed=7)
            umap = run_scanpy_umap(multi, neighbors_key='neighbors', random_seed=7)
            markers = find_all_markers(umap, source='layer:lognorm', groupby='group',
                                       route='scanpy', sample_column='sample', min_cells_group=5)
            annotated = annotate_cells_manual(umap, groupby='group',
                                              mapping={'A': 'Alpha'}, evidence={'A': 'panel A'},
                                              column='celltype')
            support = summarize_celltype_qc(annotated, sample_column='sample',
                                            cell_type_column='celltype')
            retention = summarize_cell_retention(annotated, sample_column='sample')
        self.assertEqual(a.n_obs, 80)
        self.assertLessEqual(retained.n_obs, a.n_obs)
        self.assertEqual(retained.uns['sctidy']['qc_flag_filter']['config']['n_removed'],
                         a.n_obs - retained.n_obs)
        self.assertGreater(len(markers), 0)
        self.assertEqual(int(support['n_cells'].sum()), annotated.n_obs)
        self.assertEqual(int(retention['stages'].set_index('stage').loc['retained', 'n_cells']),
                         annotated.n_obs)
        self.assertTrue(retention['reconciles'])
        self.assertEqual(umap.uns['sctidy']['dimensionality']['run_pca']['random_state'], 7)
        self.assertEqual(umap.uns['sctidy']['dimensionality']['build_neighbors']['random_state'], 7)
        self.assertEqual(umap.uns['sctidy']['dimensionality']['run_umap']['random_state'], 7)
        self.assertEqual(
            umap.uns['sctidy']['dimensionality']['leiden_multiresolution']['random_state'], 7)

        with tempfile.TemporaryDirectory() as directory:
            path = directory + '/task1_roundtrip.h5ad'
            annotated.write_h5ad(path)
            loaded = ad.read_h5ad(path)
        for layer in ('counts', 'spliced', 'unspliced', 'lognorm', 'scaled'):
            self.assertEqual(loaded.layers[layer].shape, loaded.shape)
            left, right = loaded.layers[layer], annotated.layers[layer]
            if sparse.issparse(left):
                self.assertEqual((left != right).nnz, 0)
            else:
                np.testing.assert_allclose(left, right)
        pd.testing.assert_frame_equal(loaded.obs, annotated.obs)
        pd.testing.assert_frame_equal(loaded.var, annotated.var)
        pd.testing.assert_frame_equal(loaded.raw.var, annotated.raw.var)
        self.assertEqual((loaded.raw.X != annotated.raw.X).nnz, 0)
        np.testing.assert_allclose(loaded.uns['custom_metadata']['values'], [0., np.nan])
        for key in annotated.obsm:
            np.testing.assert_allclose(loaded.obsm[key], annotated.obsm[key])
        for key in annotated.obsp:
            self.assertEqual((loaded.obsp[key] != annotated.obsp[key]).nnz, 0)
        for column in ('group', 'sample', 'celltype', 'qc_flag', 'qc_review',
                       'qc_flag_severity', 'gene_qc_total_counts'):
            self.assertIn(column, loaded.obs if column != 'gene_qc_total_counts' else loaded.var)
        self.assertEqual(loaded.obsp['distances'].shape, (loaded.n_obs, loaded.n_obs))
        self.assertEqual(loaded.obsp['connectivities'].shape, (loaded.n_obs, loaded.n_obs))
        self.assertEqual(loaded.obsm['X_pca'].shape[1], 10)
        self.assertEqual(loaded.obsm['X_umap'].shape[1], 2)
        for key in ('qc', 'gene_qc', 'qc_flags', 'qc_flag_filter', 'scanpy_workflow',
                    'dimensionality', 'manual_annotation'):
            self.assertIn(key, loaded.uns['sctidy'])
        self.assertTrue(loaded.var['highly_variable'].dtype == bool)
        self.assertTrue(loaded.var['low_expression'].dtype == bool)
        self.assertEqual(loaded.uns['sctidy']['qc_flag_filter']['config']['n_before'],
                         a.n_obs)


if __name__ == '__main__':
    unittest.main()
