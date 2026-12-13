import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.io.object_io import create_sc_object, read_sc_object


class CreateScObjectTests(unittest.TestCase):
    def test_dataframe_ids_metadata_alignment_and_copy(self):
        counts = pd.DataFrame([[1, 0, 2], [0, 3, 1]], index=['c2', 'c1'], columns=['g.1', 'g-1', 'g3'])
        nested = {'items': [1]}
        obs = pd.DataFrame({'nested': [nested, {'items': [2]}]}, index=['c1', 'c2'])
        var = pd.DataFrame({'symbol': ['S', 'S', 'T']}, index=['g3', 'g.1', 'g-1'])
        obj = create_sc_object(counts, obs=obs, var=var)
        self.assertEqual(obj.adata.shape, (2, 3))
        self.assertEqual(obj.meta.index.tolist(), ['c2', 'c1'])
        self.assertEqual(obj.features.index.tolist(), ['g.1', 'g-1', 'g3'])
        self.assertEqual(obj.features.symbol.tolist(), ['S', 'T', 'S'])
        obj.meta.iloc[0, 0]['items'].append(9)
        self.assertEqual(nested['items'], [1])
        counts.iloc[0, 0] = 99
        self.assertEqual(obj.adata.X[0, 0], 1)
        obj.adata.X[0, 0] = 7
        self.assertEqual(obj.adata.layers['counts'][0, 0], 1)
        obj.validate(strict=True)

    def test_explicit_ids_and_native_orientation(self):
        matrix = np.array([[1, 2, 3], [4, 5, 6]])
        obj = create_sc_object(matrix, obs_ids=['c1', 'c2'], feature_ids=['a', 'b', 'c'])
        self.assertEqual(obj.adata.shape, (2, 3))
        self.assertEqual(obj.adata.obs_names.tolist(), ['c1', 'c2'])
        self.assertEqual(obj.adata.var_names.tolist(), ['a', 'b', 'c'])
        with self.assertRaisesRegex(ValueError, 'required'):
            create_sc_object(matrix)

    def test_integer_index_names_of_metadata_are_dropped(self):
        genes = pd.read_csv(pd.io.common.StringIO('x\ta\nx\tb\n'), sep='\t', header=None)[1]
        var = pd.DataFrame(index=pd.Index(genes))
        obs = pd.DataFrame({'s': ['u', 'v']}, index=pd.Index(['c1', 'c2'], name=0))
        self.assertEqual(var.index.name, 1)
        obj = create_sc_object(sparse.csr_matrix(np.array([[1, 0], [2, 3]])), obs=obs, var=var,
                               obs_ids=['c1', 'c2'], feature_ids=['a', 'b'])
        self.assertIsNone(obj.adata.var.index.name)
        self.assertIsNone(obj.adata.obs.index.name)
        self.assertEqual(obj.split_by_sample(sample_column='s')[0].adata.n_obs, 1)

    def test_categorical_metadata_preserved_and_h5ad(self):
        counts = pd.DataFrame([[1, 0], [0, 2]], index=['c1', 'c2'], columns=['g1', 'g2'])
        obs = pd.DataFrame({'group': pd.Categorical(['a', None], categories=['b', 'a', 'unused'], ordered=True)}, index=['c1', 'c2'])
        obj = create_sc_object(counts, obs=obs)
        self.assertEqual(obj.meta.group.cat.categories.tolist(), ['b', 'a', 'unused'])
        self.assertTrue(obj.meta.group.cat.ordered)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'created.h5ad'
            obj.adata.write_h5ad(path)
            loaded = ad.read_h5ad(path)
        self.assertEqual(loaded.uns['sctidy']['defaults']['source'], 'layer:counts')
        self.assertEqual(loaded.obs.group.cat.categories.tolist(), ['b', 'a', 'unused'])

    def test_sparse_no_densification_and_duplicate_coordinates(self):
        class NoArrayCSR(sparse.csr_matrix):
            def toarray(self, *args, **kwargs):
                raise AssertionError('toarray called')
        source = NoArrayCSR([[1, 0], [0, 2]])
        out = create_sc_object(source, obs_ids=['c1', 'c2'], feature_ids=['g1', 'g2'])
        self.assertTrue(sparse.issparse(out.adata.X))
        bad = sparse.coo_matrix(([-1, 2], ([0, 0], [0, 0])), shape=(1, 1))
        with self.assertRaisesRegex(ValueError, 'nonnegative'):
            create_sc_object(bad, obs_ids=['c'], feature_ids=['g'])

    def test_duplicate_counts_are_summed_without_wraparound(self):
        for dtype, value in [(np.uint8, 150), (np.int16, 20000), (np.float32, 2**24)]:
            with self.subTest(dtype=dtype):
                x = sparse.coo_matrix((np.array([value, value, 1], dtype=dtype),
                                       ([0, 0, 0], [0, 0, 0])), shape=(1, 1))
                a = create_sc_object(x, obs_ids=['c'], feature_ids=['g']).adata
                for m in (a.X, a.layers['counts']):
                    self.assertTrue(sparse.issparse(m))
                    self.assertEqual(int(m[0, 0]), 2 * value + 1)
                self.assertEqual(x.nnz, 3)
        x = sparse.csr_matrix(([2**62] * 4, [0] * 4, [0, 4]), shape=(1, 1))
        with self.assertRaisesRegex(ValueError, 'overflow'):
            create_sc_object(x, obs_ids=['c'], feature_ids=['g'])

    def test_rejections_and_alias_identity(self):
        import sctidy.io.object_io as object_io
        self.assertFalse(hasattr(object_io, 'ReadScTidyObject') or hasattr(object_io, 'CreateScTidyObject'))
        for values in ([[1.5]], [[np.nan]], [[np.inf]], [[-1]], [[True]], [['1']]):
            with self.subTest(values=values), self.assertRaises((ValueError, TypeError)):
                create_sc_object(np.asarray(values), obs_ids=['c'], feature_ids=['g'])
        with self.assertRaisesRegex(ValueError, 'match'):
            create_sc_object(pd.DataFrame([[1]], index=['c'], columns=['g']), obs_ids=['other'])
        with self.assertRaisesRegex(ValueError, 'exactly match'):
            create_sc_object(pd.DataFrame([[1]], index=['c'], columns=['g']), obs=pd.DataFrame(index=['other']))
        with self.assertRaises(ValueError):
            create_sc_object(np.ones((0, 1)), obs_ids=[], feature_ids=['g'])
        with patch('subprocess.run', side_effect=AssertionError('subprocess called')):
            create_sc_object(np.ones((1, 1)), obs_ids=['c'], feature_ids=['g'])


if __name__ == '__main__':
    unittest.main()
