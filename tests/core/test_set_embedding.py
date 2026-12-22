import tempfile
import unittest
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from sctidy.core.single_cell import _validate_embedding_positions, get_embedding, set_embedding
from sctidy.core.tidy_object import sctidy_object
from sctidy.plotting.embedding_plotting import prepare_umap


class SetEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.data = ad.AnnData(np.ones((3, 2)), obs=pd.DataFrame(index=['c1', 'c2', 'c3']))
        self.data.obsm['other'] = np.ones((3, 1))
        self.data.uns['retained'] = {'yes': True}
        self.frame = pd.DataFrame({'UMAP_1': [10, 20, 30], 'UMAP_2': [11, 21, 31]},
                                  index=['c3', 'c1', 'c2'])

    def test_dataframe_ids_reorder_and_copy(self):
        result = set_embedding(self.data, self.frame)
        np.testing.assert_array_equal(result.obsm['X_umap'], [[20, 21], [30, 31], [10, 11]])
        self.assertIsInstance(result, ad.AnnData)
        self.assertIsNot(result, self.data)
        self.assertNotIn('X_umap', self.data.obsm)
        self.assertNotIn('sctidy', self.data.uns)
        self.assertEqual(result.obs_names.tolist(), ['c1', 'c2', 'c3'])
        self.assertIn('other', result.obsm)
        self.assertEqual(result.uns['retained'], self.data.uns['retained'])
        np.testing.assert_array_equal(result.obsm['other'], self.data.obsm['other'])
        result.uns['retained']['yes'] = False
        self.assertTrue(self.data.uns['retained']['yes'])
        self.frame.iloc[0, 0] = -1
        self.assertEqual(result.obsm['X_umap'][2, 0], 10)

    def test_dataframe_id_column_and_explicit_columns(self):
        frame = pd.DataFrame({'id': ['c1', 'c2', 'c3'], 'x': [1, 2, 3], 'y': [4, 5, 6]})
        result = set_embedding(self.data, frame, columns=('id', 'x', 'y'))
        np.testing.assert_array_equal(result.obsm['X_umap'][:, 0], [1, 2, 3])
        result = set_embedding(self.data, frame.rename(columns={'id': 'cell_id'}))
        self.assertEqual(result.obsm['X_umap'].shape, (3, 2))

    def test_csv_and_array(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'embedding.csv'
            pd.DataFrame({'cell_id': ['c1', 'c2', 'c3'], 'UMAP_1': [1, 2, 3],
                          'UMAP_2': [4, 5, 6]}).to_csv(path, index=False)
            coords = set_embedding(self.data, path).obsm['X_umap']
            self.assertEqual(coords.shape, (3, 2))
            np.testing.assert_array_equal(coords, [[1, 4], [2, 5], [3, 6]])
        result = set_embedding(self.data, np.array([[1, 2], [3, 4], [5, 6]]))
        np.testing.assert_array_equal(result.obsm['X_umap'], [[1, 2], [3, 4], [5, 6]])

    def test_ndarray_rejects_columns_without_mutating_input(self):
        coords = np.arange(6).reshape(3, 2)
        before = self.data.copy()
        for inplace in (False, True):
            with self.subTest(inplace=inplace):
                with self.assertRaisesRegex(ValueError, 'columns.*DataFrame.*CSV'):
                    set_embedding(self.data, coords, columns=('cell_id', 'x', 'y'), inplace=inplace)
                self.assertEqual(set(self.data.obsm), set(before.obsm))
                np.testing.assert_array_equal(self.data.obsm['other'], before.obsm['other'])
                pd.testing.assert_frame_equal(self.data.obs, before.obs)
                self.assertEqual(self.data.uns, before.uns)

    def test_validation_overwrite_and_wrapper(self):
        with self.assertRaisesRegex(ValueError, 'missing=.*c3'):
            set_embedding(self.data, pd.DataFrame({'cell_id': ['c1', 'c2'], 'UMAP_1': [1, 2], 'UMAP_2': [3, 4]}))
        with self.assertRaises(ValueError):
            set_embedding(self.data, np.array([[np.nan, 1], [2, 3], [4, 5]]))
        set_embedding(self.data, np.zeros((3, 2)), inplace=True)
        with self.assertRaisesRegex(ValueError, 'already exists'):
            set_embedding(self.data, np.ones((3, 2)))
        with warnings.catch_warnings():
            warnings.simplefilter('error', UserWarning)
            result = set_embedding(self.data, np.ones((3, 2)), overwrite=True)
        np.testing.assert_array_equal(result.obsm['X_umap'], np.ones((3, 2)))
        np.testing.assert_array_equal(self.data.obsm['X_umap'], np.zeros((3, 2)))
        obj = sctidy_object(self.data.copy())
        self.assertIsInstance(obj.set_embedding(np.zeros((3, 2)), overwrite=True), sctidy_object)

    def test_wrong_shape_and_view(self):
        with self.assertRaises(ValueError):
            set_embedding(self.data, np.ones((3, 3)))
        view = self.data[:2]
        with self.assertRaisesRegex(ValueError, '^view inplace writes rejected$'):
            set_embedding(view, np.ones((2, 2)), inplace=True)
        result = set_embedding(view, np.ones((2, 2)))
        self.assertFalse(result.is_view)
        self.assertNotIn('X_umap', self.data.obsm)

    def test_id_column_selection(self):
        for name in ('cell_id', 'obs_id'):
            with self.subTest(name=name):
                frame = self.frame.rename_axis(name).reset_index().assign(other=0)
                result = set_embedding(self.data, frame)
                np.testing.assert_array_equal(result.obsm['X_umap'], [[20, 21], [30, 31], [10, 11]])
        frame = self.frame.assign(cell_id=self.frame.index, obs_id=['c1', 'c2', 'c3'], barcode=self.frame.index)
        with self.assertRaisesRegex(ValueError, 'must agree'):
            set_embedding(self.data, frame)
        for names in (['barcode', 'UMAP_2', 'UMAP_1'], pd.Index(['barcode', 'UMAP_2', 'UMAP_1'])):
            result = set_embedding(self.data, frame, columns=names)
            np.testing.assert_array_equal(result.obsm['X_umap'], [[21, 20], [31, 30], [11, 10]])
        with self.assertRaisesRegex(ValueError, 'columns=.*cell_id.*ndarray'):
            set_embedding(self.data, self.frame.reset_index(drop=True))

    def test_mixed_type_column_labels_select_by_position(self):
        data = ad.AnnData(np.ones((2, 1)), obs=pd.DataFrame(index=['a', 'b']))
        frame = pd.DataFrame({'cell_id': ['a', 'b'], None: [1., 2.], 1: [10., 20.]})
        result = set_embedding(data, frame)
        np.testing.assert_array_equal(result.obsm['X_umap'], [[1, 10], [2, 20]])

    def test_mixed_labels_preserve_umap_and_explicit_coordinate_order(self):
        frame = pd.DataFrame({'cell_id': ['c1', 'c2', 'c3'], None: [7, 8, 9],
                              'UMAP_2': [10, 20, 30], 'UMAP_1': [1, 2, 3]})
        result = set_embedding(self.data, frame)
        np.testing.assert_array_equal(result.obsm['X_umap'], [[1, 10], [2, 20], [3, 30]])
        result = set_embedding(self.data, frame, columns=('cell_id', 'UMAP_2', 'UMAP_1'))
        np.testing.assert_array_equal(result.obsm['X_umap'], [[10, 1], [20, 2], [30, 3]])

    def test_invalid_coordinate_positions_are_rejected(self):
        for positions in ([-1, 2], [1, -1], [1], [1, 2, 0], [1, 3]):
            with self.subTest(positions=positions):
                with self.assertRaisesRegex(ValueError, 'exactly two coordinate columns'):
                    _validate_embedding_positions(np.array(positions), n_columns=3)

    def test_boolean_coordinate_labels_preserve_table_order(self):
        frame = self.frame.rename(columns={'UMAP_1': True, 'UMAP_2': False})
        for source in (frame, frame.rename_axis('cell_id').reset_index()):
            with self.subTest(columns=source.columns.tolist()):
                result = set_embedding(self.data, source)
                np.testing.assert_array_equal(result.obsm['X_umap'], [[20, 21], [30, 31], [10, 11]])

    def test_id_columns_compare_values_not_storage_types(self):
        for dtype in ('string', 'category'):
            with self.subTest(dtype=dtype):
                frame = self.frame.assign(cell_id=self.frame.index.astype(object),
                                          obs_id=pd.array(self.frame.index, dtype=dtype))
                result = set_embedding(self.data, frame)
                np.testing.assert_array_equal(result.obsm['X_umap'], [[20, 21], [30, 31], [10, 11]])
                frame['obs_id'] = pd.array(['c1', 'c3', 'c2'], dtype=dtype)
                with self.assertRaisesRegex(ValueError, 'must agree'):
                    set_embedding(self.data, frame)
        with self.assertRaisesRegex(ValueError, 'unique'):
            set_embedding(self.data, self.frame.assign(cell_id=self.frame.index, obs_id='wrong'))
        self.data.obs_names = ['1', '2', '3']
        for col in ('cell_id', 'obs_id'):
            with self.subTest(col=col), self.assertRaisesRegex(ValueError, 'string'):
                frame = self.frame.assign(cell_id=self.data.obs_names, obs_id=self.data.obs_names)
                frame[col] = [1, 2, 3]
                set_embedding(self.data, frame)

    def test_invalid_table_ids(self):
        for ids, reason in [(['c1', 'c2', 'c2'], 'unique'), (['c1', 'c2', 'c4'], 'extra=.*c4'),
                            (['c1', 'c2', ' c3'], 'missing=.*c3'), (['c1', 'c2', ''], 'string'),
                            (['c1', 'c2', '  '], 'string'), (['c1', 'c2', None], 'string'),
                            (['c1', 'c2', 3], 'string')]:
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, reason):
                set_embedding(self.data, self.frame.assign(cell_id=ids), inplace=True)
        with self.assertRaisesRegex(ValueError, 'unique'):
            set_embedding(self.data, self.frame.rename(index={'c1': 'c2'}))
        self.assertNotIn('X_umap', self.data.obsm)

    def test_table_columns_and_coordinates(self):
        frame = self.frame.rename_axis('id').reset_index()
        for columns in ('id', {'id', 'UMAP_1', 'UMAP_2'}, ['id', 'UMAP_1'],
                        ['id', 'id', 'UMAP_2'], ['id', '', 'UMAP_2'], ['id', 1, 'UMAP_2'],
                        ['ID', 'UMAP_1', 'UMAP_2']):
            with self.subTest(columns=columns), self.assertRaisesRegex(ValueError, 'column'):
                set_embedding(self.data, frame, columns=columns)
        with self.assertRaisesRegex(ValueError, 'exactly two'):
            set_embedding(self.data, self.frame.rename(columns={'UMAP_1': 'x'}).assign(other=0))
        for value in ('text', np.inf, np.nan, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                set_embedding(self.data, self.frame.assign(UMAP_1=value))

    def test_csv_selection_and_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'embedding.csv'
            for text in ('', '\ncell_id,x,y\nc1,1,2\nc2,3,4\nc3,5,6', 'cell_id,x,y\n',
                         'cell_id,x,y\n"c1,1,2', 'x,y\n1,2\n3,4\n5,6'):
                with self.subTest(text=text), self.assertRaises(ValueError):
                    path.write_text(text)
                    set_embedding(self.data, path)
            path.write_text('obs_id,x,y\nc2,3,4\nc3,5,6\nc1,1,2')
            result = set_embedding(self.data, str(path))
            np.testing.assert_array_equal(result.obsm['X_umap'], [[1, 2], [3, 4], [5, 6]])
            path.write_text('label,y,x,unused\nc2,4,3,0\nc1,2,1,0\nc3,6,5,0')
            result = set_embedding(self.data, path, columns=('label', 'x', 'y'))
            np.testing.assert_array_equal(result.obsm['X_umap'], [[1, 2], [3, 4], [5, 6]])
            self.data.obs_names = ['1', '2', '3']
            path.write_text('cell_id,x,y\n1,1,2\n2,3,4\n3,5,6')
            np.testing.assert_array_equal(set_embedding(self.data, path).obsm['X_umap'],
                                          [[1, 2], [3, 4], [5, 6]])
            with self.assertRaisesRegex(ValueError, 'string'):
                set_embedding(self.data, pd.DataFrame({'cell_id': [1, 2, 3], 'x': [1, 3, 5], 'y': [2, 4, 6]}))
            self.data.obs_names = ['NA', 'c2', 'c3']
            path.write_text('cell_id,x,y\nNA,1,2\nc2,3,4\nc3,5,6')
            np.testing.assert_array_equal(set_embedding(self.data, path).obsm['X_umap'][0], [1, 2])

    def test_csv_ids_are_literal_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'embedding.csv'
            for name, ids, columns in (
                ('cell_id', ['001', '002', '003'], None),
                ('obs_id', ['True', 'False', 'TRUE'], None),
                ('barcode', ['01', '1', '001'], ('barcode', 'x', 'y')),
                ('bar,code', ['a,b', 'c"d', ' e '], ('bar,code', 'x', 'y')),
            ):
                with self.subTest(name=name, ids=ids):
                    self.data.obs_names = ids
                    pd.DataFrame({name: ids[::-1], 'x': [1, 3, 5], 'y': [2, 4, 6]}).to_csv(path, index=False)
                    result = set_embedding(self.data, path, columns=columns)
                    np.testing.assert_array_equal(result.obsm['X_umap'], [[5, 6], [3, 4], [1, 2]])

    def test_duplicate_headers_rejected_before_column_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'embedding.csv'
            for names, columns in [(['cell_id', 'cell_id', 'UMAP_1', 'UMAP_2'], None),
                                   (['cell_id', 'UMAP_1', 'UMAP_1', 'UMAP_2'], None),
                                   (['id', 'x,y', 'x,y', 'z'], ('id', 'x,y', 'z'))]:
                frame = pd.DataFrame([[cell, 1, 2, 3] for cell in self.data.obs_names], columns=names)
                frame.to_csv(path, index=False)
                for source in (frame, path):
                    with self.subTest(names=names, source=type(source)), self.assertRaisesRegex(ValueError, 'unique'):
                        set_embedding(self.data, source, columns=columns)

    def test_csv_record_width_must_match_header_before_overwrite(self):
        original = np.zeros((3, 2))
        self.data.obsm['X_umap'] = original
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'embedding.csv'
            for text in ('cell_id,UMAP_1,UMAP_2\nc1,c2,1,2\nc2,c1,3,4\nc3,c3,5,6',
                         'cell_id,UMAP_1,UMAP_2,unused\nc1,1,2,a\nc2,3,4\nc3,5,6,b'):
                with self.subTest(text=text):
                    path.write_text(text)
                    with self.assertRaisesRegex(ValueError, 'fields'):
                        set_embedding(self.data, path, inplace=True, overwrite=True)
                    self.assertIs(self.data.obsm['X_umap'], original)
                    np.testing.assert_array_equal(original, np.zeros((3, 2)))

    def test_masked_coordinates_cannot_overwrite(self):
        self.data.obsm['X_umap'] = np.zeros((3, 2))
        coords = np.ma.array(np.ones((3, 2)))
        coords[1, 0] = np.ma.masked
        self.assertTrue(np.isfinite(coords.data).all())
        with self.assertRaisesRegex(ValueError, 'masked'):
            set_embedding(self.data, coords, inplace=True, overwrite=True)
        np.testing.assert_array_equal(self.data.obsm['X_umap'], np.zeros((3, 2)))

    def test_warning_callback_cannot_change_validated_coordinates(self):
        self.data.obsm['X_umap'] = np.zeros((3, 2))
        self.data.uns['sctidy'] = {'reductions': {'umap': {'key': 'X_umap'}}}
        coords = np.arange(6, dtype=np.float64).reshape(3, 2)
        expected = coords.copy()

        def mutate_on_warning(message, *args, **kwargs):
            if 'registered embedding' in str(message):
                coords[:] = np.nan

        with warnings.catch_warnings():
            warnings.simplefilter('always', UserWarning)
            warnings.showwarning = mutate_on_warning
            set_embedding(self.data, coords, overwrite=True, inplace=True)
        self.assertTrue(np.isnan(coords).all())
        np.testing.assert_array_equal(self.data.obsm['X_umap'], expected)

    def test_bad_arrays_and_arguments(self):
        for array in (np.ones(3), np.ones((3, 2, 1)), np.ones((2, 2)), np.empty((0, 2)),
                      np.ones((3, 2), dtype=str), np.ones((3, 2), dtype=bool),
                      np.ones((3, 2), dtype=complex), np.full((3, 2), np.inf)):
            with self.subTest(array=array), self.assertRaises(ValueError):
                set_embedding(self.data, array)
        for columns in (None, ('cell_id', 'x', 'y')):
            with self.subTest(columns=columns), self.assertRaisesRegex(TypeError, 'embedding'):
                set_embedding(self.data, [[1, 2]] * 3, columns=columns)
        for key, error in ((1, TypeError), ('', ValueError), ('umap', ValueError), ('x_umap', ValueError)):
            with self.subTest(key=key), self.assertRaisesRegex(error, 'key'):
                set_embedding(self.data, self.frame, key=key)
        for param in ('inplace', 'overwrite'):
            with self.subTest(param=param), self.assertRaisesRegex(TypeError, '^' + param):
                set_embedding(self.data, self.frame, **{param: 1})

    def test_registered_reductions(self):
        self.data.obsm['X_umap'] = np.zeros((3, 2))
        self.data.uns['sctidy'] = {'reductions': {'umap': {'key': 'X_umap'}}}
        result = set_embedding(self.data, self.frame, key='X_tsne')
        np.testing.assert_array_equal(result.obsm['X_tsne'], [[20, 21], [30, 31], [10, 11]])
        with self.assertRaisesRegex(ValueError, 'already exists'):
            set_embedding(self.data, self.frame, overwrite=False)
        with self.assertWarns(UserWarning) as caught:
            result = set_embedding(self.data, self.frame, overwrite=True)
        self.assertIn('registered embedding', str(caught.warning))
        np.testing.assert_array_equal(result.obsm['X_umap'], [[20, 21], [30, 31], [10, 11]])
        self.assertEqual(result.uns['sctidy']['reductions'], {'umap': {'key': 'X_umap'}})
        self.data.obsm['X_other'] = np.zeros((3, 2))
        self.data.uns['sctidy']['reductions']['umap'] = 'X_other'
        with self.assertRaisesRegex(ValueError, "registered 'umap'.*X_other.*X_umap"):
            set_embedding(self.data, self.frame, overwrite=True, inplace=True)
        np.testing.assert_array_equal(self.data.obsm['X_umap'], np.zeros((3, 2)))
        self.assertIn('X_tsne', set_embedding(self.data, self.frame, key='X_tsne').obsm)

    def test_default_and_downstream_warnings(self):
        self.data.obsm['X_tsne'] = np.zeros((3, 2))
        self.data.uns['sctidy'] = {'defaults': {'reduction': 'tsne'}}
        with self.assertWarnsRegex(UserWarning, 'registered embedding'):
            set_embedding(self.data, self.frame, key='X_tsne', overwrite=True)
        del self.data.uns['sctidy']
        self.data.obsp['distances'] = np.eye(3)
        self.data.uns['neighbors'] = {'distances_key': 'distances', 'params': {'use_rep': 'X_tsne'}}
        with self.assertWarnsRegex(UserWarning, 'downstream.*neighbors'):
            set_embedding(self.data, self.frame, key='X_tsne', overwrite=True)

    def test_numpy_flags_and_identity(self):
        coords = np.ones((3, 2))
        result = set_embedding(self.data, coords, inplace=np.bool_(True), overwrite=np.bool_(False))
        self.assertIs(result, self.data)
        coords[:] = 0
        np.testing.assert_array_equal(self.data.obsm['X_umap'], np.ones((3, 2)))
        result = set_embedding(self.data, coords, inplace=np.bool_(False), overwrite=np.bool_(True))
        self.assertIsNot(result, self.data)
        np.testing.assert_array_equal(result.obsm['X_umap'], coords)
        self.assertIs(set_embedding(self.data, coords, overwrite=True, inplace=True), self.data)

    def test_wrapper_and_readers(self):
        self.data.obs['group'] = pd.Categorical(['a', 'b', 'a'])
        obj = sctidy_object(self.data)
        result = set_embedding(obj, self.frame)
        self.assertIsInstance(result, sctidy_object)
        self.assertIsNot(result, obj)
        self.assertNotIn('X_umap', obj.adata.obsm)
        self.assertIs(obj.set_embedding(self.frame, inplace=True), obj)
        self.assertIs(set_embedding(obj, self.frame, overwrite=True, inplace=True), obj)
        expected = [[20, 21], [30, 31], [10, 11]]
        table = get_embedding(result.adata, 'X_umap')
        self.assertEqual(table['obs_id'].tolist(), ['c1', 'c2', 'c3'])
        np.testing.assert_array_equal(table.iloc[:, 1:], expected)
        pd.testing.assert_frame_equal(obj.get_embedding('umap'), table)
        prepared = prepare_umap(result, reduction='umap', cell_type_column='group')
        df = prepared['df'].set_index('cell_id').loc[self.data.obs_names]
        np.testing.assert_array_equal(df[['umap_1', 'umap_2']], expected)


if __name__ == '__main__':
    unittest.main()
