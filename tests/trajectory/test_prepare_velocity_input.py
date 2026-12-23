"""Real alignment arithmetic, storage safety and copy-only preparation contracts."""
import random
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core.tidy_object import sctidy_object
from sctidy.trajectory.velocity_analysis import prepare_velocity_input


def fixture(format='csr'):
    convert = {'dense': np.asarray, 'csr': sparse.csr_matrix, 'csc': sparse.csc_matrix}[format]
    target = ad.AnnData(convert([[8, 0], [6, 7]]),
                        obs=pd.DataFrame(index=['c2', 'c1']), var=pd.DataFrame(index=['gB', 'gA']))
    donor = ad.AnnData(convert(np.arange(1, 10).reshape(3, 3)),
                       obs=pd.DataFrame(index=['c1', 'c2', 'c3']), var=pd.DataFrame(index=['gA', 'gB', 'gC']))
    donor.layers['u'] = donor.X * 10
    return target, donor


def prepare(target, donor, **kwargs):
    params = dict(source='X', spliced_source='X', unspliced_source='layer:u')
    params.update(kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        return prepare_velocity_input(target, donor, **params)


def values(matrix):
    if not sparse.issparse(matrix):
        return matrix.tolist()
    coo = matrix.tocoo()
    result = [[0] * matrix.shape[1] for _ in range(matrix.shape[0])]
    for r, c, v in zip(coo.row, coo.col, coo.data):
        result[r][c] += int(v)
    return result


class PrepareVelocityTests(unittest.TestCase):
    def test_invert_before_alignment(self):
        target, donor = fixture()
        default = prepare(target, donor)
        for options in (dict(invert=False), dict(invert=True, obs_ids=[], feature_ids=[])):
            result = prepare(target, donor, **options)
            self.assertEqual(values(result.layers['spliced']), values(default.layers['spliced']))
        donor = donor[['c2'], ['gA']].copy()
        options = dict(obs_ids=['c1', 'c1'], feature_ids=['gB'], invert=True)
        result = prepare(target, donor, **options)
        self.assertEqual(values(result.layers['spliced']), [[4]])
        wrapped = sctidy_object(target).prepare_velocity_input(
            donor, source='X', spliced_source='X', unspliced_source='layer:u', **options)
        self.assertEqual(values(wrapped.adata.X), values(result.X))
        alignment = result.uns['sctidy']['analyses']['prepare_velocity_input']['alignment']
        for axis in ('cells', 'features'):
            self.assertEqual(alignment['requested_' + axis], 1)
            self.assertEqual(alignment['retained_' + axis], 1)
        for selection, policy in [(dict(obs_ids=['c1']), 'gene_policy'),
                                  (dict(feature_ids=['gB']), 'cell_policy')]:
            with self.assertRaises(ValueError):
                prepare(target, donor, invert=True, **selection)
            out = prepare(target, donor, invert=True, **selection, **{policy: 'intersection'})
            self.assertEqual(values(out.layers['spliced']), [[4]])
        target, donor = fixture()
        for selection in ({}, dict(obs_ids=target.obs_names), dict(feature_ids=target.var_names),
                          dict(obs_ids=['missing']), dict(feature_ids=['missing'])):
            with self.assertRaises(ValueError):
                prepare(target, donor, invert=True, **selection)
        with self.assertRaises(TypeError):
            prepare(target, donor, invert=1, obs_ids=[])

    def test_oracle_formats_no_densification_and_rng(self):
        for format in ('dense', 'csr', 'csc'):
            with self.subTest(format=format):
                target, donor = fixture(format)
                py_state, np_state = random.getstate(), np.random.get_state()
                with patch.object(sparse.csr_matrix, 'toarray', side_effect=AssertionError('dense')), \
                     patch.object(sparse.csc_matrix, 'toarray', side_effect=AssertionError('dense')):
                    result = prepare(target, donor, obs_ids=['c1', 'c2'], feature_ids=['gA', 'gB'])
                self.assertEqual(values(result.layers['spliced']), [[5, 4], [2, 1]])
                self.assertEqual(values(result.layers['unspliced']), [[50, 40], [20, 10]])
                self.assertEqual(values(result.X), [[8, 0], [6, 7]])
                self.assertEqual(list(result.obs_names), ['c2', 'c1'])
                self.assertEqual(list(result.var_names), ['gB', 'gA'])
                self.assertEqual(py_state, random.getstate())
                after = np.random.get_state()
                self.assertEqual(np_state[0], after[0])
                np.testing.assert_array_equal(np_state[1], after[1])
                self.assertEqual(np_state[2:], after[2:])
                result.X[0, 0] = 99
                result.layers['spliced'][0, 0] = 88
                self.assertEqual(values(target.X), [[8, 0], [6, 7]])
                self.assertEqual(values(donor.X)[1][1], 5)
                self.assertEqual(set(donor.layers), {'u'})

    def test_shuffles_and_zero(self):
        target, donor = fixture()
        donor.X[0, 0] = 0
        donor.layers['u'][0, 0] = 0
        donor = donor[[2, 1, 0], [2, 1, 0]].copy()
        result = prepare(target, donor)
        self.assertEqual(values(result.layers['spliced']), [[5, 4], [2, 0]])
        self.assertEqual(values(result.layers['unspliced']), [[50, 40], [20, 0]])

    def test_selection_policies(self):
        target, donor = fixture()
        donor = donor[['c1', 'c3'], ['gA', 'gC']].copy()
        with self.assertRaises(ValueError):
            prepare(target, donor)
        result = prepare(target, donor, cell_policy='intersection', gene_policy='intersection')
        self.assertEqual(result.shape, (1, 1))
        self.assertEqual(result.obs_names.tolist(), ['c1'])
        self.assertEqual(result.var_names.tolist(), ['gA'])
        record = result.uns['sctidy']['analyses']['prepare_velocity_input']
        self.assertEqual(record['alignment']['lost_cells'], 1)
        self.assertEqual(record['alignment']['lost_features'], 1)
        for key, ids in [('obs_ids', ['unknown']), ('feature_ids', ['unknown']),
                         ('obs_ids', []), ('feature_ids', ['gA', 'gA']), ('obs_ids', 'c1')]:
            with self.subTest(key=key, ids=ids), self.assertRaises(ValueError):
                prepare(target, donor, **{key: ids}, cell_policy='intersection', gene_policy='intersection')
        donor.obs_names = ['x', 'y']
        with self.assertRaises(ValueError):
            prepare(target, donor, cell_policy='intersection', gene_policy='intersection')
        target, donor = fixture()
        donor.var_names = ['x', 'y', 'z']
        with self.assertRaises(ValueError):
            prepare(target, donor, gene_policy='intersection')

    def test_mapping(self):
        target, donor = fixture()
        donor.obs_names = ['sample:c1', 'sample:c2', 'c3']
        mapping = {'sample:c1': 'c1', 'sample:c2': 'c2'}
        result = prepare(target, donor, barcode_map=mapping)
        self.assertEqual(values(result.layers['spliced']), [[5, 4], [2, 1]])
        support = result.uns['sctidy']['analyses']['prepare_velocity_input']['cell_support']
        self.assertEqual(support.donor_original_id.tolist(), ['sample:c2', 'sample:c1'])
        for bad in ({'unknown': 'c1'}, {'sample:c1': 'unknown'}, {'sample:c1': ''},
                    {'sample:c1': 'c1', 'sample:c2': 'c1'}, pd.DataFrame({'a': ['b']})):
            with self.subTest(bad=str(bad)), self.assertRaises((TypeError, ValueError)):
                prepare(target, donor, barcode_map=bad)
        target, donor = fixture()
        with self.assertRaises(ValueError):
            prepare(target, donor, barcode_map={'c3': 'c1'})

    def test_flags_sources_registry_and_ids(self):
        target, donor = fixture()
        for kwargs in ({'inplace': True}, {'inplace': 'False'}, {'inplace': 0},
                       {'overwrite': 'True'}, {'overwrite': 1}, {'cell_policy': 'auto'},
                       {'gene_policy': None}, {'source': 'raw'}, {'spliced_source': 'raw'},
                       {'unspliced_source': 'layer:missing'}, {'source': 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                prepare(target, donor, **kwargs)
        self.assertEqual(prepare(target, donor, inplace=np.bool_(False), overwrite=np.bool_(False)).shape, (2, 2))
        for owner in ('target', 'donor'):
            for slot in ('obs', 'var'):
                t, d = fixture()
                a = t if owner == 'target' else d
                frame = getattr(a, slot)
                frame['x'] = 0
                frame['y'] = 1
                frame.columns = ['duplicate', 'duplicate']
                with self.assertRaises(ValueError):
                    prepare(t, d)
            for key, value in [('sctidy', []), ('sources', []), ('analyses', []),
                               ('reductions', []), ('defaults', []), ('sources', {'X': 'bad'})]:
                t, d = fixture()
                a = t if owner == 'target' else d
                a.uns['sctidy'] = value if key == 'sctidy' else {key: value}
                with self.assertRaises(ValueError):
                    prepare(t, d, overwrite=True)
        for axis in ('obs_names', 'var_names'):
            for names in (['same', 'same'], ['', 'valid']):
                t, d = fixture()
                setattr(t, axis, names)
                with self.assertRaises(ValueError):
                    prepare(t, d)

    def test_original_dtype_and_values_all_sources(self):
        for source in ('target', 'spliced', 'unspliced'):
            for bad in (True, 1j, np.nan, np.inf, -1, 1.5, 2**63):
                t, d = fixture('dense')
                dtype = complex if isinstance(bad, complex) else bool if isinstance(bad, bool) else float
                matrix = np.full((2, 2) if source == 'target' else (3, 3), bad, dtype=dtype)
                if source == 'target':
                    t.X = matrix
                elif source == 'spliced':
                    d.X = matrix
                else:
                    d.layers['u'] = matrix
                with self.subTest(source=source, bad=bad), self.assertRaises(ValueError):
                    prepare(t, d)
        t, d = fixture('dense')
        t.X = np.array([[1, 2], [3, 4]], dtype=object)
        with self.assertRaises(ValueError):
            prepare(t, d)
        t, d = fixture('dense')
        d.X[2, 2] = -1
        self.assertEqual(prepare(t, d).shape, (2, 2))  # Excluded entries are not validated.

    def test_duplicates_before_consolidation(self):
        for format in ('csr', 'csc'):
            for entries, expected in (([-1, 3], None), ([2**62, 2**62], None), ([1, 3], 4)):
                for owner in ('target', 'donor'):
                    t, d = fixture()
                    size = 2 if owner == 'target' else 3
                    constructor = sparse.csr_matrix if format == 'csr' else sparse.csc_matrix
                    matrix = constructor((np.array(entries, dtype=np.int64), np.array([0, 0]),
                                          np.array([0, 2] + [2] * (size - 1))), shape=(size, size))
                    if owner == 'target':
                        t.X = matrix
                    else:
                        d.X = matrix
                    with self.subTest(format=format, entries=entries, owner=owner):
                        if expected is None:
                            with self.assertRaises(ValueError):
                                prepare(t, d)
                        else:
                            result = prepare(t, d)
                            self.assertEqual(values(result.X if owner == 'target' else result.layers['spliced'])
                                             [0 if owner == 'target' else 1][0 if owner == 'target' else 1], expected)
                    self.assertEqual(matrix.nnz, 2)
        t, d = fixture()
        t.X = sparse.csr_matrix(np.full((2, 2), 2**62, dtype=np.int64))
        self.assertEqual(values(prepare(t, d).X)[0][0], 2**62)  # No global total bound.

    def test_metadata_raw_and_nested_isolation(self):
        t, d = fixture()
        t.obs['category'] = pd.Categorical(['State0', 'NA'], categories=['State0', 'NA', 'unused'])
        t.obs['nullable'] = pd.array([0, None], dtype='Int64')
        t.obs['literal'] = ['NA', '001']
        t.obs['nested'] = [{'a': [1]}, {'a': [2]}]
        t.var['nested'] = [{'a': [3]}, {'a': [4]}]
        raw = ad.AnnData(sparse.csr_matrix(np.ones((2, 3))), obs=t.obs.copy(),
                         var=pd.DataFrame({'nested': [{'a': [5]}] * 3}, index=['r1', 'r2', 'r3']))
        t.raw = raw
        t.uns['nested'] = {'frame': pd.DataFrame({'object': [{'a': [6]}]})}
        t.layers['counts'] = t.X * 2
        t.obsm['X_umap'] = np.ones((2, 2))
        t.obsp['connectivities'] = sparse.eye(2, format='csr')
        t.layers['Ms'] = t.X.copy()
        t.layers['velocity'] = t.X.copy()
        t.uns['neighbors'] = {'params': {'n_neighbors': 1}}
        t.uns['sctidy'] = {'sources': {'X': {'kind': 'processed'}}, 'analyses': {'velocity': {'old': True}}}
        result = prepare(t, d, source='layer:counts', obs_ids=['c1'], feature_ids=['gA'])
        self.assertEqual(result.raw.shape, (1, 3))
        self.assertEqual(result.raw.var_names.tolist(), ['r1', 'r2', 'r3'])
        self.assertEqual(result.obs.category.cat.categories.tolist(), ['State0', 'NA', 'unused'])
        self.assertEqual(str(result.obs.nullable.dtype), 'Int64')
        self.assertTrue(pd.isna(result.obs.nullable.iloc[0]))
        self.assertEqual(result.obs.literal.iloc[0], '001')
        self.assertEqual(values(result.X), [[14]])
        result.obs.nested.iloc[0]['a'].append(99)
        result.var.nested.iloc[0]['a'].append(99)
        result.raw.var.nested.iloc[0]['a'].append(99)
        result.uns['nested']['frame'].object.iloc[0]['a'].append(99)
        self.assertEqual(t.obs.nested.iloc[1], {'a': [2]})
        self.assertEqual(t.var.nested.iloc[1], {'a': [4]})
        self.assertEqual(t.raw.var.nested.iloc[0], {'a': [5]})
        self.assertEqual(t.uns['nested']['frame'].object.iloc[0], {'a': [6]})
        record = result.uns['sctidy']['analyses']['prepare_velocity_input']
        keys = record['inherited_status']['key'].tolist()
        for key in ('obsm:X_umap', 'obsp:connectivities', 'layer:Ms', 'layer:velocity',
                    'uns:neighbors', 'sctidy.analyses:velocity', 'sctidy.sources:X'):
            self.assertIn(key, keys)
        self.assertEqual(record['previous_source_annotations']['X']['kind'], 'processed')
        self.assertFalse(record['model_computed'])

    def test_pipeline_and_failure_atomicity(self):
        from sctidy.core.pipeline import compile_pipeline
        t, d = fixture()
        namespace = {'target': t, 'donor': d, 'prepare_velocity_input': prepare_velocity_input}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            exec(compile_pipeline("result = target >>> prepare_velocity_input(_, donor, source='X', spliced_source='X', unspliced_source='layer:u')"), namespace)
        self.assertEqual(values(namespace['result'].layers['spliced']), [[5, 4], [2, 1]])
        t.obs['nested'] = [{'x': [1]}, {'x': [2]}]
        t.uns['frame'] = pd.DataFrame({'nested': [{'x': [3]}]})
        d.X.data[0] = -1
        with self.assertRaises(ValueError):
            prepare(t, d)
        self.assertEqual(t.obs.nested.iloc[0], {'x': [1]})
        self.assertEqual(t.uns['frame'].nested.iloc[0], {'x': [3]})
        self.assertNotIn('sctidy', t.uns)
        self.assertNotIn('spliced', t.layers)
        self.assertEqual(values(t.X), [[8, 0], [6, 7]])

    def test_collision_wrapper_view_and_h5ad(self):
        t, d = fixture()
        first = prepare(t, d)
        first.uns['unrelated'] = {'answer': 42}
        with self.assertRaises(FileExistsError):
            prepare(first, d)
        second = prepare(first, d, overwrite=True)
        self.assertEqual(second.uns['unrelated'], {'answer': 42})
        self.assertIn('prepare_velocity_input', second.uns['sctidy']['analyses'])
        for key in ('spliced', 'unspliced'):
            t, d = fixture()
            t.layers[key] = t.X.copy()
            with self.assertRaises(FileExistsError):
                prepare(t, d)
            self.assertEqual(prepare(t, d, overwrite=True).shape, (2, 2))
        t, d = fixture()
        wrapper = sctidy_object(t)
        result = wrapper.prepare_velocity_input(sctidy_object(d), source='X', spliced_source='X', unspliced_source='layer:u')
        self.assertIsInstance(result, sctidy_object)
        self.assertIs(wrapper.adata, t)
        self.assertIsInstance(prepare(t, sctidy_object(d)), ad.AnnData)
        self.assertFalse(prepare(t[:], d[:]).is_view)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'prepared.h5ad'
            second.write_h5ad(path)
            loaded = ad.read_h5ad(path)
            self.assertEqual(values(loaded.layers['spliced']), [[5, 4], [2, 1]])
            for owner in ('target', 'donor'):
                original = t if owner == 'target' else d
                original.write_h5ad(path)
                backed = ad.read_h5ad(path, backed='r')
                try:
                    with self.assertRaises(ValueError):
                        prepare(backed if owner == 'target' else t, backed if owner == 'donor' else d)
                finally:
                    backed.file.close()


if __name__ == '__main__':
    unittest.main()
