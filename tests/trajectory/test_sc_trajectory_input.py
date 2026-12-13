"""Synthetic contracts for independent trajectory-input verbs."""
import json
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.core.tidy_object import sctidy_object
from sctidy.trajectory.inputs import downsample_cells, build_trajectory_input, prepare_trajectory_input
from sctidy.core.pipeline import exec_pipeline


def test_group_rows_keep_numeric_types_and_unused_r_levels():
    from sctidy.trajectory.inputs import _groups, _r_levels
    values = pd.Series([1, 1.0, '1', 1, '1', 1.0], dtype=object)
    groups = _groups(values)
    assert [type(key) for key, rows in groups] == [int, float, str]
    assert [rows.tolist() for key, rows in groups] == [[0, 3], [1, 5], [2, 4]]
    cat = pd.Series(pd.Categorical(['z', 'b', 'z'], categories=list('abcde') + ['z']))
    assert [rows.tolist() for key, rows in _r_levels(cat, 'group')] == [[], [1], [], [], [], [0, 2]]


def fixture(groups=None):
    groups = groups if groups is not None else ['a'] * 6 + ['b'] * 3 + ['rare']
    n = len(groups)
    a = ad.AnnData(np.full((n, 4), -7.), obs=pd.DataFrame({
        'group': pd.Categorical(groups, categories=list(dict.fromkeys(groups)) + ['unused']),
        'sample': ['s1'] * (n // 2) + ['s2'] * (n - n // 2),
        'celltype': ['original'] * n,
        'nullable': pd.array([pd.NA] + [0] * (n - 1), dtype='Int64'),
        'nested': [{'x': [0]} for _ in range(n)]}, index=[f'c{i}' for i in range(n)]),
        var=pd.DataFrame(index=['g0', 'g1', 'g2', 'g3']))
    counts = np.zeros((n, 4)); counts[:, 0] = 2; counts[:2, 1] = 1; counts[:, 2] = 1
    a.layers['counts'] = sparse.csr_matrix(counts)
    a.layers['decoy'] = np.ones((n, 4)) * 0.4
    a.raw = ad.AnnData(np.ones((n, 6)), obs=pd.DataFrame(index=a.obs_names),
                       var=pd.DataFrame({'nested': [{'x': [0]} for _ in range(6)]}, index=[f'r{i}' for i in range(6)]))
    a.obsm['X_old'] = np.arange(n * 2).reshape(n, 2)
    a.obsp['graph'] = sparse.eye(n, format='csr')
    a.uns['unrelated'] = {'nested': [1]}
    a.uns['sctidy'] = {'sources': {'layer:counts': {'kind': 'counts'}}}
    return a


class TrajectoryInputTests(unittest.TestCase):
    def setUp(self):
        self.warnings = warnings.catch_warnings()
        self.warnings.__enter__()
        warnings.simplefilter('ignore', UserWarning)

    def tearDown(self):
        self.warnings.__exit__(None, None, None)

    def test_global_oracles_and_rare(self):
        # Independently specified expected allocations in first-observed order.
        cases = [(['b'] * 4 + ['a'] * 4, 3, {'b': 2, 'a': 1}),
                 (['a'] * 98 + ['b', 'c'], 3, {'a': 1, 'b': 1, 'c': 1}),
                 (['a'] * 6 + ['b'] * 3 + ['rare'], 5, {'a': 3, 'b': 1, 'rare': 1}),
                 (['a', 'b', 'c'], 1, {'a': 1}),
                 (['a', 'b'], 99, {'a': 1, 'b': 1})]
        for groups, target, expected in cases:
            with self.subTest(target=target, groups=len(groups)):
                a = fixture(groups)
                b = downsample_cells(a, groupby='group', target_cells=target)
                actual = b.obs.group.value_counts().to_dict()
                self.assertEqual({k: v for k, v in actual.items() if v}, expected)
                self.assertEqual(list(b.obs_names), sorted(b.obs_names, key=list(a.obs_names).index))
                self.assertEqual(list(b.obs_names), list(downsample_cells(a, groupby='group', target_cells=target).obs_names))

    def test_fraction_ties_even_sum(self):
        a = fixture(['a'] * 5 + ['b'] * 3 + ['c'])
        b = downsample_cells(a, groupby='group', fraction=.5)
        self.assertEqual(b.obs.group.value_counts().to_dict(), {'a': 2, 'b': 2, 'c': 1, 'unused': 0})

    def test_balanced_within_sample_and_single_sample(self):
        a = fixture(['a'] * 4 + ['b'] + ['a'] * 2 + ['c'] * 3)
        b = downsample_cells(a, groupby='group', target_cells=3, balance_samples=True, sample_column='sample')
        self.assertEqual(b.obs['sample'].value_counts().to_dict(), {'s1': 3, 's2': 3})
        self.assertEqual({k: v for k, v in b.obs.groupby('sample', observed=True)['group'].value_counts().loc['s1'].to_dict().items() if v}, {'a': 2, 'b': 1})
        self.assertEqual({k: v for k, v in b.obs.groupby('sample', observed=True)['group'].value_counts().loc['s2'].to_dict().items() if v}, {'c': 2, 'a': 1})
        a.obs['sample'] = 'one'
        self.assertEqual(downsample_cells(a, groupby='group', target_cells=3, balance_samples=True, sample_column='sample').n_obs, 3)
        a.obs['sample'] = ['small'] + ['large'] * 9
        self.assertEqual(downsample_cells(a, groupby='group', target_cells=50, balance_samples=True, sample_column='sample').n_obs, 2)

    def test_rng_numeric_string_and_categories(self):
        a = fixture()
        a.obs['group'] = [0, '0'] * 5
        before = np.random.get_state()
        b = downsample_cells(a, groupby='group', target_cells=2)
        after = np.random.get_state()
        for x, y in zip(before, after):
            np.testing.assert_equal(x, y)
        self.assertEqual(set(map(type, b.obs.group)), {int, str})

    def test_sampling_rejections(self):
        a = fixture()
        for value in ['False', 1, 0, None]:
            with self.subTest(balance_samples=value), self.assertRaises((ValueError, TypeError)):
                downsample_cells(a, groupby='group', target_cells=1, balance_samples=value, sample_column='sample')
        cases = [{}, {'target_cells': 2, 'fraction': .2}, {'target_cells': True},
                 {'target_cells': 2.0}, {'fraction': True}, {'fraction': np.nan},
                 {'fraction': 0}, {'fraction': .5, 'balance_samples': True},
                 {'target_cells': 2, 'random_seed': -1}, {'target_cells': 2, 'random_seed': 2**32},
                 {'target_cells': 2, 'random_seed': True}, {'target_cells': 2, 'sample_column': 'absent'},
                 {'target_cells': 2, 'balance_samples': True}]
        for options in cases:
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                downsample_cells(fixture(), groupby='group', **options)
        for value in [None, True, '', '  ', float('inf'), []]:
            a = fixture(); a.obs['group'] = [value] * a.n_obs
            with self.subTest(label=value), self.assertRaises((ValueError, TypeError)):
                downsample_cells(a, groupby='group', target_cells=2)
        with self.assertRaises(ValueError):
            downsample_cells(fixture()[:0].copy(), groupby='group', target_cells=2)
        for value in ['False', 1, 0, None]:
            with self.subTest(prepare_balance=value), self.assertRaises((ValueError, TypeError)):
                prepare_trajectory_input(a, source='layer:counts', groupby='group',
                                         balance_samples=value, sample_column='sample')
        with self.assertRaises(ValueError):
            prepare_trajectory_input(a, source='layer:counts', groupby='group',
                                     balance_samples=True, sample_column='sample')
        with self.assertRaises(ValueError):
            prepare_trajectory_input(a, source='layer:counts', groupby='group',
                                     random_seed=-1)
        with self.assertRaises(ValueError):
            prepare_trajectory_input(a, source='layer:counts', groupby='group',
                                     sample_column='missing')

    def test_declared_count_source_contract(self):
        for source in ['X', 'layer:counts']:
            for kind in ['lognorm', 'unknown', 'scaled', None]:
                a = fixture()
                a.X = a.layers['counts'].copy()
                a.uns['sctidy']['sources'][source] = {'kind': kind}
                for fn, options in [(build_trajectory_input, {}),
                                    (prepare_trajectory_input, {'target_cells': 3})]:
                    with self.subTest(source=source, kind=kind, fn=fn.__name__), self.assertRaisesRegex(ValueError, 'non-counts'):
                        fn(a, source=source, groupby='group', min_cells_expressed=0, **options)
        for registered in [True, False]:
            a = fixture()
            if not registered:
                del a.uns['sctidy']['sources']['layer:counts']
            b = build_trajectory_input(a, source='layer:counts', groupby='group', min_cells_expressed=0, min_mean_counts=0)
            self.assertEqual(b.shape, a.shape)

    def test_latest_sampling_config_and_roundtrip(self):
        cases = [({}, 'keep-all', 10),
                 ({'sample_column': 'sample', 'random_seed': 0}, 'keep-all', 10),
                 ({'target_cells': 4}, 'global-target', 4),
                 ({'target_cells': 4, 'sample_column': 'sample', 'random_seed': 0}, 'global-target', 4),
                 ({'fraction': .5}, 'fraction', 6),
                 ({'fraction': .5, 'sample_column': 'sample'}, 'fraction', 6),
                 ({'target_cells': 3, 'balance_samples': np.bool_(True), 'sample_column': 'sample'}, 'per-sample-balanced-target', 6)]
        for options, mode, total in cases:
            with self.subTest(mode=mode, options=options):
                a = fixture()
                del a.obs['nested']; del a.raw.var['nested']
                before = a.uns['sctidy'].copy()
                b = prepare_trajectory_input(a, source='layer:counts', groupby='group',
                    min_cells_expressed=0, min_mean_counts=0, **options)
                r = b.uns['sctidy']['sampling']
                self.assertEqual(r['mode'], mode)
                self.assertEqual(r['input_cells'], 10)
                self.assertEqual(r['output_cells'], total)
                self.assertEqual(r['groupby'], 'group')
                self.assertEqual(r['sample_column'], options.get('sample_column'))
                self.assertEqual(r['target_cells'], options.get('target_cells'))
                self.assertEqual(r['fraction'], options.get('fraction'))
                self.assertEqual(r['balance_samples'], bool(options.get('balance_samples', False)))
                self.assertEqual(r['random_state'], None if mode == 'keep-all' else options.get('random_seed', 42))
                if mode == 'per-sample-balanced-target':
                    self.assertEqual(r['per_sample_quota'], 3)
                self.assertEqual(a.uns['sctidy'], before)
                self.assertTrue(pd.isna(b.obs['nullable'].iloc[0]) if mode == 'keep-all' else True)
                self.assertEqual(b.layers['counts'][:, -1].nnz, 0)
                self.assertIn('trajectory_input', b.uns['sctidy'])
                with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / 'examples') as directory:
                    path = Path(directory) / 'sampling.h5ad'
                    b.write_h5ad(path)
                    loaded = ad.read_h5ad(path)
                self.assertEqual(loaded.uns['sctidy']['sampling'], r)
                c = downsample_cells(b, groupby='group', fraction=1, random_seed=7)
                self.assertEqual(c.uns['sctidy']['sampling']['mode'], 'fraction')
                self.assertEqual(c.uns['sctidy']['sampling']['random_state'], 7)
                self.assertNotIn('per_sample_quota', c.uns['sctidy']['sampling'])
                self.assertEqual(b.uns['sctidy']['sampling'], r)
                c.uns['unrelated']['nested'].append(2)
                self.assertEqual(a.uns['unrelated']['nested'], [1])
                self.assertNotIn('history', c.uns['sctidy']['sampling'])

    def test_keep_all_validation_with_valid_groups(self):
        for options in [{'random_seed': -1}, {'random_seed': True},
                        {'sample_column': 'absent'}, {'balance_samples': True},
                        {'balance_samples': 1}, {'balance_samples': 'False'}]:
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                prepare_trajectory_input(fixture(), source='layer:counts', groupby='group', **options)
        for label in [pd.NA, '', np.inf, True]:
            a = fixture(); a.obs['sample'] = [label] + [0] * 9
            with self.subTest(label=label), self.assertRaises((ValueError, TypeError)):
                prepare_trajectory_input(a, source='layer:counts', groupby='group', sample_column='sample')
        a = fixture(); a.obs['sample'] = 0
        b = prepare_trajectory_input(a, source='layer:counts', groupby='group',
            sample_column='sample', balance_samples=np.bool_(False), min_cells_expressed=0, min_mean_counts=0)
        self.assertTrue(b.obs['sample'].eq(0).all())
        pd.testing.assert_series_equal(a.obs['nullable'], b.obs['nullable'])
        b.obs.iloc[0]['nested']['x'].append(1)
        self.assertEqual(a.obs.iloc[0]['nested'], {'x': [0]})

    def test_source_strict_mean_and_zero_disabled(self):
        a = fixture()
        b = build_trajectory_input(a, source='layer:counts', groupby='group', min_cells_expressed=2, min_mean_counts=1)
        self.assertEqual(b.var_names.tolist(), ['g0'])
        np.testing.assert_array_equal(b.X, np.full((10, 1), -7.))
        self.assertEqual(build_trajectory_input(a, source='layer:counts', groupby='group', min_cells_expressed=0, min_mean_counts=0).n_vars, 4)
        self.assertEqual(a.n_vars, 4)
        with self.assertRaises(ValueError):
            build_trajectory_input(a, source='raw', groupby='group')
        with self.assertRaises(ValueError):
            build_trajectory_input(a, source='X', groupby='group', min_cells_expressed=0)

    def test_sparse_csr_csc_duplicates_zeros(self):
        for format_ in ['csr', 'csc']:
            a = fixture(['a', 'b', 'a'])
            # Noncanonical CSR: duplicate g0 in cell0; explicit g1 zero.
            m = sparse.csr_matrix((np.array([1., 2., 0., 1.]), np.array([0, 0, 1, 1]), np.array([0, 3, 4, 4])), shape=(3, 4))
            a.layers['counts'] = m if format_ == 'csr' else m.tocsc()
            # Duplicate positive entries sum to one measurement; explicit zero is not detection.
            a.obs['group'] = ['a', 'a', 'b']
            b = build_trajectory_input(a, source='layer:counts', groupby='group', min_cells_expressed=1, min_mean_counts=0)
            self.assertEqual(b.var_names.tolist(), ['g0', 'g1'])
            self.assertEqual(float(b.layers['counts'][0, 0]), 3.0)
            with self.assertRaises(ValueError):
                build_trajectory_input(a, source='layer:counts', groupby='group', min_cells_expressed=2, min_mean_counts=0)

    def test_bad_counts_before_filter_and_sampling(self):
        for value in [-1., .5, np.nan, np.inf]:
            a = fixture(); m = a.layers['counts'].toarray(); m[-1, -1] = value; a.layers['counts'] = m
            for fn, extra in [(build_trajectory_input, {}), (prepare_trajectory_input, {'target_cells': 1})]:
                with self.subTest(value=value, fn=fn.__name__), self.assertRaises(ValueError):
                    fn(a, source='layer:counts', groupby='group', min_cells_expressed=100, **extra)
        for dtype in [bool, complex]:
            a = fixture(); a.layers['counts'] = np.ones(a.shape, dtype=dtype)
            with self.assertRaises(TypeError):
                build_trajectory_input(a, source='layer:counts', groupby='group')
        a = fixture(); a.layers['counts'] = np.full(a.shape, 1e308)
        with self.assertRaises(ValueError):
            prepare_trajectory_input(a, source='layer:counts', groupby='group', target_cells=1)

    def test_count_dtype_rejected_before_conversion(self):
        for format_ in ['dense', 'csr', 'csc']:
            for value, dtype in [(True, np.bool_), (1 + 2j, np.complex128),
                                 (1 + 0j, np.complex128)]:
                for fn, options in [(build_trajectory_input, {}),
                                    (prepare_trajectory_input, {'target_cells': 1})]:
                    with self.subTest(format=format_, value=value, fn=fn.__name__):
                        a = fixture()
                        matrix = np.full(a.shape, value, dtype=dtype)
                        if format_ != 'dense':
                            matrix = getattr(sparse, f'{format_}_matrix')(matrix)
                        a.layers['counts'] = matrix
                        with warnings.catch_warnings():
                            # Reject the original dtype without a lossy cast warning.
                            warnings.simplefilter('error')
                            with self.assertRaisesRegex(TypeError, 'counts cannot be'):
                                fn(a, source='layer:counts', groupby='group',
                                   min_cells_expressed=0, min_mean_counts=0, **options)

    def test_real_count_dtypes_remain_accepted(self):
        for format_ in ['dense', 'csr', 'csc']:
            for dtype in [np.int32, np.int64, np.uint32, np.float32, np.float64]:
                for fn in [build_trajectory_input, prepare_trajectory_input]:
                    with self.subTest(format=format_, dtype=dtype, fn=fn.__name__):
                        a = fixture()
                        expected = a.layers['counts'].toarray().astype(dtype)
                        matrix = expected.copy()
                        if format_ != 'dense':
                            matrix = getattr(sparse, f'{format_}_matrix')(matrix)
                        a.layers['counts'] = matrix
                        b = fn(a, source='layer:counts', groupby='group',
                               min_cells_expressed=0, min_mean_counts=0)
                        actual = b.layers['counts']
                        if sparse.issparse(actual):
                            actual = actual.toarray()
                        np.testing.assert_array_equal(actual, expected)
                        self.assertEqual(actual.dtype, expected.dtype)

    def test_isolation_wrapper_raw_graphs_and_latest(self):
        a = fixture(); a.uns['sctidy'] = {'sources': {'layer:counts': {'kind': 'counts'}}, 'other': {'x': [1]}}
        b = sctidy_object(a).prepare_trajectory_input(source='layer:counts', groupby='group', target_cells=7, min_cells_expressed=1, min_mean_counts=0)
        self.assertIsInstance(b, sctidy_object)
        self.assertEqual(b.adata.raw.n_vars, 6)
        self.assertEqual(b.adata.obsp['graph'].shape, (7, 7))
        self.assertEqual(b.meta.group.cat.categories.tolist(), a.obs.group.cat.categories.tolist())
        self.assertEqual(b.meta.celltype.unique().tolist(), ['original'])
        b.meta.iloc[0]['nested']['x'].append(2)
        b.adata.raw.var.iloc[0]['nested']['x'].append(2)
        b.adata.uns['sctidy']['other']['x'].append(2)
        self.assertEqual(a.obs.iloc[0]['nested'], {'x': [0]})
        self.assertEqual(a.raw.var.iloc[0]['nested'], {'x': [0]})
        self.assertEqual(a.uns['sctidy']['other']['x'], [1])
        c = b.build_trajectory_input(source='layer:counts', groupby='group', min_cells_expressed=0, min_mean_counts=0)
        self.assertEqual(c.adata.uns['sctidy']['trajectory_input']['min_cells_expressed'], 0)
        self.assertEqual(b.adata.uns['sctidy']['trajectory_input']['min_cells_expressed'], 1)
        self.assertEqual(sctidy_object(a).downsample_cells(groupby='group', target_cells=2).adata.n_obs, 2)

    def test_registry_failures(self):
        for record in [[], {'sources': []}, {'defaults': 'bad'}, {'trajectory_input': []}, {'analyses': []}]:
            a = fixture(); a.uns['sctidy'] = record
            with self.subTest(record=record), self.assertRaises(ValueError):
                build_trajectory_input(a, source='layer:counts', groupby='group', min_cells_expressed=0)

    def test_h5ad_roundtrip(self):
        a = fixture(); del a.obs['nested']; del a.raw.var['nested']
        # AnnData's nullable integer writer is supported; no synthetic serialization shim.
        b = prepare_trajectory_input(a, source='layer:counts', groupby='group', min_cells_expressed=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.h5ad'
            b.write_h5ad(path)
            c = ad.read_h5ad(path)
        self.assertEqual(c.shape, b.shape)
        self.assertEqual(c.raw.n_vars, 6)
        self.assertEqual(c.uns['sctidy']['trajectory_input']['source'], 'layer:counts')

    def test_pipeline_and_notebook(self):
        ns = {'a': fixture(), 'downsample_cells': downsample_cells, 'build_trajectory_input': build_trajectory_input}
        exec_pipeline("result = a >>> downsample_cells(groupby='group', target_cells=4) >>> build_trajectory_input(source='layer:counts', groupby='group', min_cells_expressed=1, min_mean_counts=0)", ns)
        self.assertEqual(ns['result'].n_obs, 4)
        import nbformat
        from nbclient import NotebookClient
        notebook_path = Path(__file__).resolve().parents[2] / 'examples/trajectory_input_workflow.ipynb'
        notebook = nbformat.read(notebook_path, as_version=4)
        notebook.cells.append(nbformat.v4.new_code_cell(
            f"import os, sys\nassert os.path.realpath(sys.executable) == {os.path.realpath(sys.executable)!r}"))
        executed = NotebookClient(notebook, timeout=120, kernel_name='python3').execute(cwd=str(notebook_path.parents[1]))
        code_outputs = [output for cell in executed.cells if cell.cell_type == 'code' for output in cell.get('outputs', [])]
        self.assertTrue(any('AnnData object with n_obs × n_vars = 6 × 2' in str(output.get('data', {}).get('text/plain', '')) for output in code_outputs))


if __name__ == '__main__':
    unittest.main()
