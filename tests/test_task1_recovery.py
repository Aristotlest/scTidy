"""Boundary regressions for the task1 recovery; synthetic inputs only."""
import tempfile
import unittest
from unittest.mock import patch
import warnings
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.annotation.manual_labels import annotate_cells_manual
from sctidy.qc.flags import flag_sc_qc, filter_flagged_cells, summarize_cell_retention
from sctidy.pp.scanpy_workflow import scale_data, normalize_log1p
from sctidy.annotation.markers import find_all_markers


class RecoveryTests(unittest.TestCase):
    def test_manual_na_evidence_roundtrip(self):
        a = ad.AnnData(np.ones((4, 2)), obs=pd.DataFrame(
            {'cluster': ['a', 'a', 'b', 'b']}, index=list('wxyz')))
        out = annotate_cells_manual(a, groupby='cluster', mapping={'a': 'Alpha'},
                                    column='type', unmapped='na')
        with tempfile.TemporaryDirectory() as directory:
            out.write_h5ad(directory + '/manual.h5ad')
            restored = ad.read_h5ad(directory + '/manual.h5ad')
        table = restored.uns['sctidy']['manual_annotation']['type']['mapping_table']
        self.assertTrue(table['evidence'].isna().all())
        self.assertTrue(table.loc[table.group == 'b', 'label'].isna().all())
        self.assertTrue(restored.obs.loc[['y', 'z'], 'type'].isna().all())
        self.assertNotIn('type', a.obs)

    def test_masked_scale_budget_counts_selected_csr_output(self):
        # Batch 14: selected work array (32 B) + CSR output (48 B data/indices + 20 B indptr) = 100 B.
        a = ad.AnnData(sparse.csr_matrix(np.ones((4, 100))))
        a.var['pick'] = [True] + [False] * 99
        with patch('scipy.sparse.csr_matrix.toarray', side_effect=AssertionError('densified before budget check')):
            with self.assertRaisesRegex(ValueError, 'max_dense_bytes'):
                scale_data(a, source='X', mask_var='pick', allow_dense=True,
                           max_dense_bytes=99)
        self.assertNotIn('scaled', a.layers)

    def test_score_is_not_removal_and_missing_history_not_verified(self):
        a = ad.AnnData(np.ones((3, 2)))
        a.obs['scrublet_class'] = pd.Categorical(['doublet', 'singlet', None])
        a.uns['sctidy'] = {'scrublet': {'cells': pd.DataFrame(
            {'class': a.obs['scrublet_class']}, index=a.obs_names)}}
        report = summarize_cell_retention(a)
        self.assertTrue(report['conflicts'].empty)
        self.assertFalse(report['chain_verified'])
        self.assertTrue(report['reconciles'])

    def test_retention_preserves_removed_sample_and_overlap_once(self):
        a = ad.AnnData(np.ones((4, 2)), obs=pd.DataFrame(
            {'sample': ['s1', 's1', 's2', 's2'], 'total_counts': [0., 4., 0., 5.]},
            index=['a', 'b', 'c', 'd']))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            flagged = flag_sc_qc(a, method='fixed', thresholds={'total_counts': (1, None)}, batch_column=None)
            kept = filter_flagged_cells(flagged, sample_column='sample')
        report = summarize_cell_retention(kept, sample_column='sample')
        self.assertEqual(report['cells'].loc['a', 'sample_id'], 's1')
        self.assertEqual(report['cells'].loc['c', 'sample_id'], 's2')
        self.assertEqual(len(report['cells']), 4)
        self.assertTrue(report['reconciles'])

    def test_marker_subsample_uses_only_selected_cells(self):
        rng = np.random.default_rng(3)
        counts = rng.poisson(1, size=(40, 8))
        counts[:20, :4] += 10
        counts[20:, 4:] += 10
        a = ad.AnnData(sparse.csr_matrix(counts), obs=pd.DataFrame(
            {'cluster': ['a']*20 + ['b']*20, 'sample': ['s1', 's2']*20},
            index=[f'c{i}' for i in range(40)]))
        a = normalize_log1p(a, source='X')
        result = find_all_markers(a, source='layer:lognorm', groupby='cluster', route='scanpy',
                                  max_cells_per_ident=10, sample_column='sample',
                                  final_min_pct_difference=0, random_seed=7)
        self.assertTrue((result.n_cells_group == 10).all())
        self.assertTrue((result.n_cells_out_group == 10).all())
        self.assertEqual(set(result.cluster), {'a', 'b'})

    def test_overlapping_stage_removals_reconcile_but_are_not_verified(self):
        a = ad.AnnData(np.ones((1, 2)), obs=pd.DataFrame(index=['kept']))
        qc = pd.DataFrame({'keep': [False, True]}, index=['removed', 'kept'])
        a.uns['sctidy'] = {
            'qc_filter': {'cells': qc}, 'qc_flag_filter': {'cells': qc.copy()},
            'scrublet': {'cells': pd.DataFrame({'class': ['singlet']}, index=['kept']),
                           'removal': {'unassessed': 'keep'}}}
        report = summarize_cell_retention(a)
        self.assertEqual(len(report['cells']), 2)
        self.assertTrue(report['reconciles'])
        self.assertFalse(report['chain_verified'])
        self.assertFalse(report['conflicts'].empty)

    def test_marker_explicit_sparse_zeros_do_not_count_as_detection(self):
        rng = np.random.default_rng(9)
        counts = rng.poisson(1, size=(40, 8))
        counts[:20, :4] += 8
        counts[20:, 4:] += 8
        counts[:20, 6:] = 0
        a = ad.AnnData(sparse.csr_matrix(counts), obs=pd.DataFrame(
            {'cluster': ['a']*20 + ['b']*20}, index=[f'c{i}' for i in range(40)]))
        a = normalize_log1p(a, source='X')
        base = find_all_markers(a, source='layer:lognorm', groupby='cluster', route='scanpy',
                                final_min_pct_difference=0)
        matrix = a.layers['lognorm'].toarray()
        rows, cols = np.indices(matrix.shape)
        a.layers['lognorm'] = sparse.csr_matrix((matrix.ravel(),
            (rows.ravel(), cols.ravel())), shape=matrix.shape)
        explicit = find_all_markers(a, source='layer:lognorm', groupby='cluster', route='scanpy',
                                    final_min_pct_difference=0)
        pd.testing.assert_frame_equal(base, explicit)

    def test_all_unmapped_features_roundtrip_as_real_na(self):
        from sctidy.pp.features import annotate_sc_features
        a = ad.AnnData(np.ones((3, 2)), var=pd.DataFrame(index=['synthetic_unknown1', 'synthetic_unknown2']))
        out = annotate_sc_features(a, species='human', from_type='SYMBOL')
        with tempfile.TemporaryDirectory() as directory:
            out.write_h5ad(directory + '/features.h5ad')
            restored = ad.read_h5ad(directory + '/features.h5ad')
        self.assertTrue(restored.var['gene_symbol'].isna().all())
        self.assertTrue(restored.var['qc_mt'].isna().all())
        self.assertEqual(restored.var_names.tolist(), a.var_names.tolist())
