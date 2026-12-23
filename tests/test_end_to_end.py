"""Synthetic cross-module workflows using real optional backends."""
import importlib.util
import tempfile
from pathlib import Path
import unittest

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.core.single_cell import (
    set_metadata,
    map_annotations,
    get_expression,
    fetch_data,
    get_embedding,
    get_metadata,
)
from sctidy.stats.sample_analysis import summarize_composition, aggregate_pseudobulk, check_sample_design
from sctidy.stats.differential_expression import run_pseudobulk_de


def available(*names):
    return all(importlib.util.find_spec(n) is not None for n in names)


def cells(paired=False):
    rng = np.random.default_rng(20261028)
    n_samples, per_sample, genes = 12, 12, 120
    means = rng.uniform(8, 60, genes)
    mu = np.tile(means, (n_samples * per_sample, 1))
    mu[6 * per_sample:, 3:15] *= 2
    counts = rng.negative_binomial(12, 12 / (12 + mu)).astype('int64')
    counts[:, 0] = 0
    obs = pd.DataFrame({'sample': np.repeat([f's{i}' for i in range(n_samples)], per_sample),
                        'cluster': pd.Categorical(
                            (['c0'] * 6 + ['c1'] * 6) * n_samples,
                            categories=['c0', 'c1', 'unused'])},
                       index=[f'cell{i}' for i in range(len(counts))])
    samples = pd.DataFrame({'sample_id': [f's{i}' for i in range(n_samples)],
                            'condition': ['control'] * 6 + ['treated'] * 6,
                            'donor': ([f'd{i}' for i in range(6)] * 2 if paired else
                                      [f'd{i}' for i in range(n_samples)])})
    a = ad.AnnData(sparse.csr_matrix(counts), obs=obs,
                   var=pd.DataFrame(index=[f'g{i:03d}' for i in range(genes)]))
    a.layers['counts'] = a.X.copy()
    return a, samples


class EndToEndTests(unittest.TestCase):
    def test_aggregate_pseudobulk_method(self):
        from sctidy.core.tidy_object import sctidy_object

        a, samples = cells()
        obj = sctidy_object(a)
        before = obj.adata.copy()
        options = dict(sample_column='sample', groupby='cluster', source='layer:counts',
                       samples=samples, min_cells=3)
        expected = aggregate_pseudobulk(obj, **options)
        actual = obj.aggregate_pseudobulk(**options)
        for result in (actual, expected):
            self.assertIsInstance(result, sctidy_object)
        for left, right in ((actual.adata, expected.adata), (obj.adata, before)):
            pd.testing.assert_frame_equal(left.obs, right.obs)
            pd.testing.assert_frame_equal(left.var, right.var)
            self.assertEqual((left.X != right.X).nnz, 0)
            self.assertEqual(set(left.layers), set(right.layers))
            for key in left.layers:
                self.assertEqual((left.layers[key] != right.layers[key]).nnz, 0)
        self.assertEqual(obj.adata.uns, before.uns)
        got, want = (result.adata.uns['sctidy'] for result in (actual, expected))
        self.assertEqual(got['sources'], want['sources'])
        audit, reference = dict(got['pseudobulk']), dict(want['pseudobulk'])
        pd.testing.assert_frame_equal(audit.pop('support'), reference.pop('support'))
        self.assertEqual(audit, reference)
        with self.assertRaisesRegex(ValueError, 'min_cells'):
            obj.aggregate_pseudobulk(**dict(options, min_cells=0))

    @unittest.skipUnless(available('scanpy', 'umap', 'igraph', 'matplotlib'),
                         'single-cell chain requires Scanpy/UMAP/igraph/Matplotlib')
    def test_single_cell_chain(self):
        from sctidy.qc.metrics import calculate_qc
        from sctidy.pp.scanpy_workflow import normalize_log1p, select_highly_variable
        from sctidy.pp.dimensionality import run_pca, build_neighbors, run_scanpy_umap
        from sctidy.clustering.graph_clusters import find_clusters
        from sctidy.plotting.visualization import summarize_expression, plot_feature
        from sctidy.plotting.dotplot import prepare_dotplot, plot_dotplot
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        a, _ = cells()
        original = a.layers['counts'].copy()
        ids = a.obs_names.copy()
        table = pd.DataFrame({'obs_id': ids[::-1], 'quality': np.arange(a.n_obs)})
        a = set_metadata(a, table)
        self.assertEqual(a.obs.loc[ids[0], 'quality'], a.n_obs - 1)
        a = map_annotations(a, groupby='cluster', mapping={'c0': 'T', 'c1': 'B', 'unused': 'empty'}, column='type')
        for flag in ('qc_mt', 'qc_ribo', 'qc_hb'):
            a.var[flag] = np.arange(a.n_vars) == {'qc_mt': 1, 'qc_ribo': 2, 'qc_hb': 3}[flag]
        a = calculate_qc(a, source='layer:counts')
        a = normalize_log1p(a, source='layer:counts')
        a = select_highly_variable(a, source='layer:lognorm', route='scanpy', n_top_genes=60)
        a = run_pca(a, source='layer:lognorm', mask_var='highly_variable', n_comps=10)
        a = build_neighbors(a, route='scanpy', reduction='pca', dims=10, n_neighbors=8)
        a = run_scanpy_umap(a, neighbors_key='neighbors')
        a = find_clusters(a, route='scanpy')
        self.assertTrue(a.obs_names.equals(ids))
        self.assertEqual((a.layers['counts'] != original).nnz, 0)
        self.assertTrue({'nCount_RNA', 'scanpy_leiden_res_1_0'} <= set(a.obs))
        self.assertEqual(get_embedding(a, 'X_umap').shape, (a.n_obs, 3))
        self.assertEqual(get_metadata(a, columns=['scanpy_leiden_res_1_0']).shape[0], a.n_obs)
        expression = get_expression(a, source='layer:lognorm', feature_ids=['g003'])
        self.assertEqual(expression.matrix.shape, (a.n_obs, 1))
        fetched = fetch_data(a, feature_ids=['g003'], source='layer:lognorm',
                             obs_columns=['type'], embeddings=['X_umap'])
        self.assertEqual(fetched['obs_id'].tolist(), ids.tolist())
        summary = summarize_expression(a, source='layer:lognorm', features=['g000', 'g003'], groupby='cluster')
        self.assertEqual(summary.n_cells.sum(), 2 * a.n_obs)
        self.assertTrue(summary.loc[summary['group'] == 'unused', 'mean'].isna().all())
        self.assertTrue((summary.loc[(summary.feature == 'g000') & (summary.n_cells > 0), 'mean'] == 0).all())
        figure = Figure()
        canvas = FigureCanvasAgg(figure)
        ax = figure.subplots()
        self.assertIs(plot_feature(a, reduction='umap', source='layer:lognorm', feature='g003', ax=ax), ax)
        canvas.draw()
        self.assertGreater(len(canvas.buffer_rgba()), 0)
        dots = prepare_dotplot(a, source='layer:lognorm', features=['g000', 'g003'],
                                      cell_type_column='type')
        self.assertEqual(set(dots['feature']), {'g000', 'g003'})
        dot_figure = plot_dotplot(dots).draw()
        dot_figure.canvas.draw()
        import matplotlib.pyplot as plt
        plt.close(dot_figure)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'synthetic.h5ad'
            a.write_h5ad(path)
            restored = ad.read_h5ad(path)
            np.testing.assert_allclose(restored.obsm['X_umap'], a.obsm['X_umap'])
            self.assertEqual((restored.layers['counts'] != original).nnz, 0)
            self.assertIn('neighbors', restored.uns)

    def test_independent_cells_to_de(self):
        a, samples = cells()
        before = a.X.copy()
        obs = a.obs.copy(deep=True)
        # Include an explicitly empty sample to distinguish NA from valid zero.
        declared = pd.concat([samples, pd.DataFrame({'sample_id': ['empty'],
                              'condition': ['control'], 'donor': ['empty_donor']})], ignore_index=True)
        comp = summarize_composition(a, sample_column='sample', groupby='cluster', samples=declared)
        self.assertTrue(comp.loc[comp.sample_id == 'empty', 'proportion'].isna().all())
        self.assertTrue((comp.loc[(comp['group'] == 'unused') & (comp.sample_id != 'empty'), 'proportion'] == 0).all())
        pb = aggregate_pseudobulk(a, sample_column='sample', groupby='cluster', samples=declared, source='layer:counts')
        support = pb.uns['sctidy']['pseudobulk']['support']
        self.assertEqual(int(support.included.sum()), 24)
        part = pb.obs.loc[pb.obs['group'] == 'c0']
        design = check_sample_design(part, condition='condition', biological_unit='donor', reference='control')
        self.assertTrue(design['design_info']['full_rank'])
        pb_before = pb.X.copy()
        result = run_pseudobulk_de(pb, source='X', group='c0', condition='condition', biological_unit='donor',
                                   reference='control', contrast='treated')
        self.check_result(result, a)
        self.assertEqual((pb.X != pb_before).nnz, 0)
        self.assertEqual((a.X != before).nnz, 0)
        pd.testing.assert_frame_equal(a.obs, obs)

    def check_result(self, result, a):
        self.assertEqual(result.feature_id.tolist(), a.var_names.tolist())
        self.assertEqual(list(result), ['feature_id', 'base_mean', 'log2_fold_change', 'lfc_se', 'stat', 'p_value', 'fdr', 'passed_filter'])
        self.assertFalse(result.loc[0, 'passed_filter'])
        self.assertTrue(result.loc[0, ['base_mean', 'log2_fold_change', 'lfc_se', 'stat', 'p_value', 'fdr']].isna().all())
        self.assertGreater(result.passed_filter.sum(), 50)

    def test_paired_cells_to_de_and_legacy_rejection(self):
        a, samples = cells(paired=True)
        pb = aggregate_pseudobulk(a, sample_column='sample', groupby='cluster', samples=samples, source='layer:counts')
        part = pb.obs.loc[pb.obs['group'] == 'c0']
        design = check_sample_design(part, condition='condition', biological_unit='donor', pair_column='donor', reference='control')
        self.assertEqual(design['design_info']['residual_df'], 5)
        self.assertTrue(design['design_info']['full_rank'])
        before = pb.X.copy()
        obs = pb.obs.copy(deep=True)
        args = dict(source='X', group='c0', condition='condition', biological_unit='donor', reference='control', contrast='treated')
        with self.assertRaises(ValueError):
            run_pseudobulk_de(pb, **args)
        result = run_pseudobulk_de(pb, design_mode='subject_fixed_effect', **args)
        self.check_result(result, a)
        self.assertEqual((pb.X != before).nnz, 0)
        pd.testing.assert_frame_equal(pb.obs, obs)

    @unittest.skipUnless(available('IPython'), 'interactive chain requires IPython')
    def test_real_interactive_cross_module_pipeline(self):
        from IPython.core.interactiveshell import InteractiveShell
        from sctidy.core.pipeline_interactive import enable_pipeline, disable_pipeline, pipeline_enabled
        a, _ = cells()
        shell = InteractiveShell()
        shell.user_ns.update(a=a, map_annotations=map_annotations, summarize_composition=summarize_composition)
        try:
            enable_pipeline(shell)
            self.assertTrue(pipeline_enabled(shell))
            execution = shell.run_cell("result = (a >>> map_annotations(groupby='cluster', mapping={'c0':'T','c1':'B','unused':'empty'}, column='type') >>> summarize_composition(sample_column='sample', groupby='type'))")
            self.assertIsNone(execution.error_before_exec)
            self.assertIsNone(execution.error_in_exec)
            self.assertEqual(shell.user_ns['result'].n_cells.sum(), a.n_obs)
        finally:
            disable_pipeline(shell)
            self.assertFalse(pipeline_enabled(shell))
            shell.history_manager.end_session()
