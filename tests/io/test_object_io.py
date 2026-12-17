import tempfile, unittest, gzip
from pathlib import Path
import anndata as ad
import numpy as np
from scipy import io, sparse
from sctidy.io.object_io import read_sc_object

class TestObjectIO(unittest.TestCase):
    def test_matrix_table_explicit_delimiters_and_width(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'table.txt'
            p.write_text('\t"g\t1"\tg2\n001\t10\t15\n')
            a = read_sc_object(p, format='tsv', orientation='cells_by_features').adata
            self.assertEqual(list(a.obs_names), ['001'])
            self.assertEqual(list(a.var_names), ['g\t1', 'g2'])
            p = Path(d) / 'table.tsv.csv'
            p.write_text('id,g1,g2\n001,10,15\n')
            a = read_sc_object(p, format='csv', orientation='cells_by_features').adata
            self.assertEqual(a.X.toarray().tolist(), [[10, 15]])

    def test_matrix_table_invalid_fields(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'table.csv'
            for opts in [dict(orientation='cells_by_features'), dict(platform='bulk', value_type='counts')]:
                for text in ['id,g1,g2\nc1,10,15,20\nc2,40,45,50\n', 'id,g1,g2\nc1,10\n',
                             'id,g1,\nc1,10,15\n', 'id,g1,  \nc1,10,15\n']:
                    with self.subTest(opts=opts, text=text):
                        p.write_text(text)
                        with self.assertRaisesRegex(ValueError, 'fields|header'):
                            read_sc_object(p, **opts)

    def test_h5ad_registry_and_source_kind(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.h5ad'; a=ad.AnnData(np.eye(2)); a.uns['sctidy']={'sources':{'X':{'kind':'counts'},'layer:z':{'kind':'counts'}}}; a.write_h5ad(p)
            self.assertIn('layer:z',read_sc_object(p).adata.uns['sctidy']['sources'])
            with self.assertRaisesRegex(ValueError,'conflicts'): read_sc_object(p,source_kind='unknown')

    def test_gz_mtx_metadata_reorder(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with gzip.open(p/'matrix.mtx.gz','wb') as f: io.mmwrite(f,sparse.coo_matrix([[1,0],[0,2]]))
            (p/'features.tsv').write_text('g1\tG1\tGene Expression\ng2\tG2\tGene Expression\n'); (p/'barcodes.tsv').write_text('c1\nc2\n')
            (p/'meta.csv').write_text('obs_id,batch\nc2,b\nc1,a\n')
            obj=read_sc_object(p,format='mtx',matrix_file='matrix.mtx.gz',feature_file='features.tsv',barcode_file='barcodes.tsv',orientation='cells_by_features',metadata_file='meta.csv')
            self.assertEqual(obj.meta.batch.tolist(),['a','b'])
            self.assertEqual(obj.adata.uns['sctidy']['defaults']['source'],'X')

    def test_table_ids_missing_values_and_mtx_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'expr.csv').write_text(',001,002\ng01,1,\ng02,0,2\n')
            obj=read_sc_object(p/'expr.csv',orientation='features_by_cells')
            self.assertEqual(obj.adata.obs_names.tolist(),['001','002'])
            self.assertEqual(obj.adata.var_names.tolist(),['g01','g02'])
            self.assertTrue(np.isnan(obj.adata.X[1,0]))
            (p/'matrix.mtx').write_text('');
            with self.assertRaisesRegex(ValueError,'feature_file'): read_sc_object(p,format='auto',matrix_file='matrix.mtx')

    def test_metadata_ids_and_10x_semantics(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); io.mmwrite(p/'expr.mtx',sparse.coo_matrix([[1,0],[0,2]]))
            (p/'genes.tsv').write_text('01\tA\n02\tB\n'); (p/'cells.tsv').write_text('001\nNA\n')
            (p/'meta.csv').write_text('obs_id,score,literal\nNA,,NA\n001,0,x\n')
            kw=dict(matrix_file='expr.mtx',feature_file='genes.tsv',barcode_file='cells.tsv',orientation='features_by_cells',metadata_file='meta.csv')
            obj=read_sc_object(p,**kw)
            self.assertEqual(obj.meta.index.tolist(),['001','NA'])
            self.assertTrue(np.isnan(obj.meta.score.iloc[1])); self.assertEqual(obj.meta.literal.iloc[1],'NA')
            self.assertEqual(obj.adata.uns['sctidy']['sources']['X']['kind'],'unknown')
            (p/'meta.csv').write_text('obs_id,score\n,1\n001,0\n')
            with self.assertRaisesRegex(ValueError,'nonempty'): read_sc_object(p,**kw)
            (p/'genes.tsv').unlink()
            io.mmwrite(p/'matrix.mtx',sparse.coo_matrix([[1,0],[0,2]]))
            (p/'features.tsv').write_text('01\tA\n02\tB\n'); (p/'barcodes.tsv').write_text('001\nNA\n')
            ten=read_sc_object(p,format='10x')
            self.assertIsNot(ten.adata.layers['counts'],ten.adata.X)   # independent copies, as create
            self.assertFalse(np.shares_memory(ten.adata.layers['counts'].data,ten.adata.X.data))
            self.assertEqual((ten.adata.layers['counts']!=ten.adata.X).nnz,0)
            # No index name from the header-less feature table (AnnData rejects a non-string name
            # on the next var assignment, e.g. in run_scdblfinder).
            self.assertIsNone(ten.adata.var.index.name)
            ten.adata.var=ten.adata.var.copy()
            self.assertEqual(ten.adata.uns['sctidy']['sources']['X']['kind'],'counts')
            with self.assertRaisesRegex(ValueError,'conflicts'): read_sc_object(p,format='10x',source_kind='unknown')
            (p/'dupe.csv').write_text(',001,001\n01,1,2\n')
            with self.assertRaisesRegex(ValueError,'duplicate'): read_sc_object(p/'dupe.csv',orientation='features_by_cells')
            (p/'ids.csv').write_text(',001,NA\n001,1,2\nNA,0,1\n')
            named=read_sc_object(p/'ids.csv',orientation='features_by_cells')
            self.assertEqual(named.features.index.tolist(),['001','NA'])

    def test_numeric_looking_axis_ids_keep_leading_zeros(self):
        with tempfile.TemporaryDirectory() as d:
            for ext, sep in [('csv', ','), ('tsv', '\t')]:
                path = Path(d) / f'expr.{ext}'
                path.write_text(',x,y\n001,1,2\n002,3,4\n'.replace(',', sep))
                for direction, axis in [('cells_by_features', 'obs_names'),
                                        ('features_by_cells', 'var_names')]:
                    with self.subTest(ext=ext, direction=direction):
                        obj = read_sc_object(path, orientation=direction)
                        self.assertEqual(getattr(obj.adata, axis).tolist(), ['001', '002'])

    def test_named_csv_and_directory_ambiguity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'expr.csv').write_text(',c1,c2\ng1,0,2\ng2,3,0\n')
            obj=read_sc_object(p/'expr.csv',orientation='features_by_cells')
            self.assertEqual(obj.adata.shape,(2,2)); self.assertEqual(obj.adata.var_names.tolist(),['g1','g2'])
            (p/'matrix.mtx').write_text(''); (p/'features.tsv').write_text('g1\n'); (p/'barcodes.tsv').write_text('c1\n'); (p/'x.h5ad').touch()
            with self.assertRaisesRegex(ValueError,'exactly one'): read_sc_object(p)


def test_read_sc_object_records_species(tmp_path):
    import pytest
    from sctidy.workflows.samples_workflow import get_species
    p = tmp_path / 'table.csv'
    p.write_text('id,ENSMUSG00000000001,ENSMUSG00000000002\nc1,10,15\n')
    assert get_species(read_sc_object(p, format='csv', orientation='cells_by_features')) == 'mouse'
    with pytest.raises(ValueError, match="species='human', but the Ensembl gene IDs are mouse"):
        read_sc_object(p, format='csv', orientation='cells_by_features', species='human')
    q = tmp_path / 'symbols.csv'
    q.write_text('id,Actb,Gapdh\nc1,10,15\n')
    assert get_species(read_sc_object(q, format='csv', orientation='cells_by_features')) is None
    obj = read_sc_object(q, format='csv', orientation='cells_by_features', species='mouse')
    assert get_species(obj) == 'mouse'
    obj.adata.write_h5ad(tmp_path / 'a.h5ad')       # a saved record is read back
    assert get_species(read_sc_object(tmp_path / 'a.h5ad')) == 'mouse'
    with pytest.raises(ValueError, match="recorded as 'mouse'"):
        read_sc_object(tmp_path / 'a.h5ad', species='human')
