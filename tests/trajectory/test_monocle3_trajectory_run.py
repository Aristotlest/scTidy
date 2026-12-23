"""run_monocle3_trajectory: one-call native Monocle3 workflow on counts."""
from copy import deepcopy
import os
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp

from sctidy.trajectory.monocle3_trajectory import run_monocle3_trajectory


def fixture(n=60, g=120, seed=0):
    rng = np.random.default_rng(seed)
    types = np.array(['a', 'b', 'c'] * (n // 3), dtype=object)[:n]
    counts = rng.poisson(1.0, size=(n, g)) + 1
    for j in range(g):
        rows = np.flatnonzero(types == ['a', 'b', 'c'][j % 3])
        counts[rows, j] += rng.poisson(4.0, size=len(rows))
    obs = pd.DataFrame({'type': pd.Categorical(types)}, index=[f'c{i}' for i in range(n)])
    var = pd.DataFrame(index=[f'g{j}' for j in range(g)])
    a = ad.AnnData(sp.csr_matrix(counts), obs=obs, var=var)
    a.layers['counts'] = a.X.copy()
    return a


def run(data, **kwargs):
    options = dict(source='layer:counts', cell_type_column='type', n_dims=5,
                  n_neighbors=10, k=10, graph_test_k=10, random_seed=7)
    options.update(kwargs)
    return run_monocle3_trajectory(data, **options)


class Monocle3TrajectoryRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()
        cls.before = cls.data.copy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            cls.out = run(cls.data)
        cls.warnings = [str(item.message) for item in caught]

    def test_reorder(self):
        from sctidy.trajectory.monocle3_trajectory import order_monocle3_cells
        from sctidy.core.history import set_history_recording
        # Isolate ordering writes from the framework's automatic call log.
        self.addCleanup(set_history_recording, set_history_recording(False))
        original = self.out.copy()
        original.obs['user'] = np.arange(original.n_obs)
        original.uns['sctidy']['defaults']['pseudotime'] = 'user'
        original.obsm['user'] = np.ones((original.n_obs, 2))
        original.uns['user'] = {'nested': {'array': np.arange(4)}}
        original.uns['monocle3_trajectory']['parameters']['user'] = {'keep': True}
        before = original.copy()

        def same(actual, expected):
            if isinstance(expected, dict):
                self.assertEqual(actual.keys(), expected.keys())
                for key in expected:
                    same(actual[key], expected[key])
            elif isinstance(expected, pd.DataFrame):
                pd.testing.assert_frame_equal(actual, expected)
            elif isinstance(expected, pd.Series):
                pd.testing.assert_series_equal(actual, expected)
            elif sp.issparse(expected):
                self.assertEqual((actual != expected).nnz, 0)
            else:
                np.testing.assert_equal(actual, expected)

        def check(current, ordering=None):
            obs = before.obs.copy()
            uns = deepcopy(before.uns)
            if ordering is not None:
                obs['monocle3_pseudotime'] = ordering['pseudotime']['Pseudotime']
                uns['monocle3_ordering'] = ordering
                params = current.uns['monocle3_trajectory']['parameters']
                for key in ('root_source', 'root_cell_ids', 'root_cell_type_label',
                            'root_pr_nodes', 'root_nearest_cells'):
                    uns['monocle3_trajectory']['parameters'][key] = params[key]
                for key in ('root_pr_nodes', 'root_nearest_cells'):
                    self.assertEqual(params[key], ordering[key])
            same(current.obs, obs)
            same(dict(current.obsm), dict(before.obsm))
            same(current.uns, uns)

        graph = original.uns['monocle3_graph']
        entry = original.uns['monocle3_trajectory']
        node = graph['nodes'].index[-1]
        expected = order_monocle3_cells(graph, root_pr_nodes=[node])
        out = order_monocle3_cells(original, root_pr_nodes=[node])
        updated = out.uns['monocle3_trajectory']
        params = updated['parameters']
        self.assertEqual(params['root_source'], 'root_pr_nodes')
        self.assertEqual(params['root_pr_nodes'], [node])
        self.assertIsNone(params['root_cell_type_label'])
        self.assertIsNone(params['root_cell_ids'])
        self.assertEqual(entry['parameters']['root_source'], 'most_frequent_cell_type')
        self.assertIsNot(out, original)
        check(original)
        check(out, expected)
        expected = order_monocle3_cells(graph, root_cells=['c0'])
        self.assertIs(order_monocle3_cells(out, root_cells=['c0'], inplace=True), out)
        params = out.uns['monocle3_trajectory']['parameters']
        self.assertEqual(params['root_cell_ids'], ['c0'])
        self.assertEqual(params['root_source'], 'root_cell_ids')
        self.assertIsNone(params['root_cell_type_label'])
        check(out, expected)
        check(original)

    def test_reorder_without_default(self):
        from sctidy.trajectory.monocle3_trajectory import order_monocle3_cells
        obj = self.out.copy()
        del obj.uns['sctidy']['defaults']['pseudotime']
        out = order_monocle3_cells(obj, root_cells=['c0'])
        self.assertNotIn('pseudotime', out.uns['sctidy']['defaults'])

    def test_ordering_conflicts(self):
        from sctidy.trajectory.monocle3_trajectory import order_monocle3_cells
        for case in ('obs_only', 'uns_only', 'partial', 'mismatch', 'ragged', 'wrong_cell', 'nonzero'):
            with self.subTest(case=case):
                obj = self.out.copy()
                record = obj.uns['monocle3_ordering']
                if case == 'ragged':
                    record['root_pr_nodes'] = [['Y_1'], ['Y_2', 'Y_3']]
                elif case == 'wrong_cell':
                    # Even a zero time cannot substitute for the actual nearest cell.
                    other = obj.obs_names[~obj.obs_names.isin(record['root_nearest_cells'])][0]
                    record['root_nearest_cells'][0] = other
                    obj.obs.loc[other, 'monocle3_pseudotime'] = 0.
                    record['pseudotime'].loc[other, 'Pseudotime'] = 0.
                elif case == 'nonzero':
                    root = record['root_nearest_cells'][0]
                    obj.obs.loc[root, 'monocle3_pseudotime'] = 1.
                    record['pseudotime'].loc[root, 'Pseudotime'] = 1.
                elif case == 'obs_only':
                    del obj.uns['monocle3_ordering']
                elif case == 'uns_only':
                    del obj.obs['monocle3_pseudotime']
                elif case == 'partial':
                    del obj.uns['monocle3_ordering']['root_pr_nodes']
                else:
                    obj.obs['monocle3_pseudotime'] = -1.
                with self.assertRaisesRegex(ValueError, 'exists'):
                    order_monocle3_cells(obj, root_cells=['c0'], inplace=True)
                out = order_monocle3_cells(obj, root_cells=['c0'], overwrite=True)
                self.assertIn('monocle3_ordering', out.uns)
                self.assertIn('monocle3_pseudotime', out.obs)

    def test_end_to_end_outputs(self):
        out = self.out
        self.assertIsInstance(out, ad.AnnData)
        for key in ('monocle3_size_factor', 'monocle3_clusters', 'monocle3_partitions',
                    'monocle3_pseudotime'):
            self.assertIn(key, out.obs)
        for key in ('X_monocle3_pca', 'X_monocle3_umap'):
            self.assertIn(key, out.obsm)
        entry = out.uns['monocle3_trajectory']
        self.assertEqual(entry['schema_version'], '1.0')
        self.assertEqual(entry['parameters']['root_source'], 'most_frequent_cell_type')
        self.assertEqual(entry['parameters']['root_cell_type_label'], 'a')
        self.assertEqual(entry['parameters']['gene_filter'], '>10 cells')
        table = entry['graph_test']
        self.assertIsInstance(table, pd.DataFrame)
        self.assertEqual(len(table), self.data.n_vars)
        self.assertTrue({'morans_I', 'p_value', 'fdr'}.issubset(table.columns))
        self.assertTrue(set(entry['ordering_genes']).issubset(set(table.index)))
        pseudotime = out.obs['monocle3_pseudotime'].to_numpy(dtype=float)
        self.assertTrue(np.isfinite(pseudotime).any())
        self.assertIn('root_nearest_cells', out.uns['monocle3_ordering'])

    def test_default_root_warns(self):
        self.assertTrue(any('most frequent cell type' in text for text in self.warnings))

    def test_input_is_not_mutated(self):
        self.assertEqual(list(self.data.obs.columns), list(self.before.obs.columns))
        self.assertEqual(list(self.data.obsm), list(self.before.obsm))
        self.assertEqual(set(self.data.uns), set(self.before.uns))

    def test_add_pseudotime_false_restores_pseudotime_record(self):
        from sctidy.core._artifacts import (default_pseudotime, record_pseudotime,
                                            resolve_pseudotime_column)
        from sctidy.trajectory.pseudotime_composition import select_pseudotime_composition_bins
        data = self.data.copy()
        data.obs['cluster'] = np.asarray(data.obs['type'].astype(str))
        data.obs['earlier_pt'] = np.linspace(0.0, 1.0, data.n_obs)
        record_pseudotime(data, 'earlier_pt')
        out = run(data, root_cell_ids=['c0', 'c1'], add_pseudotime=False)
        self.assertNotIn('monocle3_pseudotime', out.obs)
        self.assertEqual(default_pseudotime(out), 'earlier_pt')
        self.assertEqual(resolve_pseudotime_column(out, None, caller='test'), 'earlier_pt')
        self.assertEqual(default_pseudotime(data), 'earlier_pt')
        # No earlier record: the flag leaves no pseudotime record behind.
        plain = self.data.copy()
        plain.obs['cluster'] = np.asarray(plain.obs['type'].astype(str))
        dropped = run(plain, root_cell_ids=['c0', 'c1'], add_pseudotime=False)
        self.assertNotIn('monocle3_pseudotime', dropped.obs)
        self.assertIsNone(default_pseudotime(dropped))
        self.assertNotIn('pseudotime', dropped.uns.get('sctidy', {}).get('defaults', {}))
        with self.assertRaisesRegex(ValueError, 'no pseudotime column is recorded'):
            select_pseudotime_composition_bins(dropped, groupby='cluster')
        # A record pointing at the dropped column does not survive either.
        stale = self.data.copy()
        stale.obs['monocle3_pseudotime'] = np.linspace(0.0, 1.0, stale.n_obs)
        record_pseudotime(stale, 'monocle3_pseudotime')
        del stale.obs['monocle3_pseudotime']
        out_stale = run(stale, root_cell_ids=['c0', 'c1'], add_pseudotime=False)
        self.assertNotIn('pseudotime', out_stale.uns.get('sctidy', {}).get('defaults', {}))

    def test_root_ids_and_pseudotime_flag(self):
        out = run(self.data.copy(), root_cell_ids=['c0', 'c59', 'c3'],
                  add_pseudotime=False)
        entry = out.uns['monocle3_trajectory']
        self.assertEqual(entry['parameters']['root_source'], 'root_cell_ids')
        self.assertEqual(entry['parameters']['root_cell_ids'], ['c0', 'c59', 'c3'])
        self.assertIsNone(entry['parameters']['root_cell_type_label'])
        self.assertNotIn('monocle3_pseudotime', out.obs)
        values = out.uns['monocle3_ordering']['pseudotime']['Pseudotime'].to_numpy(float)
        self.assertTrue(np.isfinite(values).any())

    def test_collision_overwrite_and_inplace(self):
        with self.assertRaisesRegex(ValueError, 'output already exists'):
            run(self.out.copy())
        work = self.out.copy()
        out = run(work, overwrite=True, inplace=True)
        self.assertIs(out, work)
        self.assertIn('monocle3_pseudotime', work.obs)

    def test_umap_coordinates_file(self):
        rng = np.random.default_rng(1)
        ids = list(self.data.obs_names[::2])
        table = pd.DataFrame({'cell_id': ids, 'UMAP_1': rng.normal(size=len(ids)),
                              'UMAP_2': rng.normal(size=len(ids))})
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'umap.csv')
            table.to_csv(path, index=False)
            out = run(self.data.copy(), umap_coordinates_file=path)
        self.assertEqual(out.n_obs, len(ids))
        self.assertEqual(list(out.obs_names), ids)
        entry = out.uns['monocle3_trajectory']
        self.assertEqual(entry['parameters']['embedding'], 'umap')
        self.assertEqual(entry['parameters']['umap_coordinates_file'], path)
        np.testing.assert_allclose(out.obsm['X_umap'],
                                   table[['UMAP_1', 'UMAP_2']].to_numpy(), atol=1e-12)

    def test_validation(self):
        data = self.data
        with self.assertRaisesRegex(ValueError, "source must be 'X' or 'layer:<key>'"):
            run(data, source='raw')
        with self.assertRaisesRegex(ValueError, 'cell_type_column not found'):
            run(data, cell_type_column='cell_type')
        with self.assertRaisesRegex(ValueError, 'Too few cells'):
            run(fixture(n=6))
        with self.assertRaisesRegex(ValueError, 'Too few genes'):
            run(fixture(g=90))
        with self.assertRaisesRegex(ValueError, 'n_dims must be < min'):
            run(data, n_dims=120)
        with self.assertRaisesRegex(ValueError, 'adjusted_p_value_cutoff'):
            run(data, adjusted_p_value_cutoff=0)
        with self.assertRaisesRegex(ValueError, 'root_cell_ids must be a sequence'):
            run(data, root_cell_ids='c0')
        with self.assertRaisesRegex(ValueError, 'root_cell_ids must be nonempty'):
            run(data, root_cell_ids=[])
        with self.assertRaisesRegex(ValueError, 'must be a positive integer'):
            run(data, k=0)
        with self.assertRaisesRegex(ValueError, 'inplace cannot be combined'):
            run(data, inplace=True, umap_coordinates_file='umap.csv')
        with self.assertRaisesRegex(TypeError, 'add_pseudotime must be bool'):
            run(data, add_pseudotime=1)

    def test_unknown_root_errors(self):
        with self.assertRaisesRegex(ValueError, 'No requested root_cell_ids'):
            run(self.data.copy(), root_cell_ids=['nope'])
        with self.assertRaisesRegex(ValueError, 'root_cell_type_label not found'):
            run(self.data.copy(), root_cell_type_label='missing')

    def test_unknown_root_with_inplace_leaves_input_untouched(self):
        for kwargs, message in (({'root_cell_ids': ['nope']}, 'No requested root_cell_ids'),
                                ({'root_cell_type_label': 'missing'}, 'root_cell_type_label not found')):
            work = self.data.copy()
            before = (list(work.obs.columns), list(work.obsm), list(work.uns))
            with self.assertRaisesRegex(ValueError, message):
                run(work, inplace=True, **kwargs)
            self.assertEqual((list(work.obs.columns), list(work.obsm), list(work.uns)), before)


if __name__ == '__main__':
    unittest.main()
