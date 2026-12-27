"""read_reference / write_reference: standard reference dataset folders and bundles."""
import json
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import sctidy
from sctidy.core.tidy_dict import sctidy_dict
from sctidy.core.tidy_object import sctidy_object
from sctidy.io.reference_io import read_reference, write_reference

ROW = ['d1', 'd1', 'd2', 'd2', 'd3', 'd3']
TYPE = ['A', 'B', 'A', 'B', 'A', 'B']
N_CELLS = [30, 25, 40, 20, 15, 10]
DATASET = ['D1', 'D1', 'D1', 'D1', 'D2', 'D2']
PF_DAY = [10.0, 10.0, 12.0, 12.0, 14.0, 14.0]
GENES = ['G0', 'G1', 'ENSG00000000003.15', 'ENSG00000000003']


def _counts():
    rng = np.random.default_rng(0)
    matrix = rng.poisson(5, (6, len(GENES))).astype(np.int64)
    matrix[:, 2] = 3
    matrix[:, 3] = 4
    return matrix


def _source_adata():
    counts = _counts()
    obs = pd.DataFrame({
        'donor': ROW, 'cell_type': TYPE, 'n_cells': N_CELLS, 'dataset': DATASET,
        'pf_day': PF_DAY,
    }, index=[f'u{i}' for i in range(len(TYPE))])
    return ad.AnnData(sparse.csr_matrix(counts), obs=obs,
                      var=pd.DataFrame(index=GENES))


def _summary():
    return pd.DataFrame({
        'cell_type': ['B', 'A'], 'confidence': ['medium', 'high'], 'compartment': ['x', 'y'],
        'n_units': [3, 3], 'units_ge20': [2, 3], 'datasets_ge20': [2, 1], 'n_cells': [55, 85],
    })


def _lodo():
    return pd.DataFrame({
        'cell_type': ['A', 'B'], 'units': [3, 3], 'datasets': [2, 2], 'mae': [1.0, 2.0],
        'baseline_mae': [5.0, 6.0], 'spearman': [0.8, 0.7], 'confidence': ['high', 'low'],
    })


def _bundle(**kwargs):
    kwargs.setdefault('age_column', 'pf_day')
    return read_reference(_source_adata(), summary=_summary(), lodo=_lodo(), **kwargs)


# ---------------------------------------------------------------- read_reference
def test_read_reference_standardizes_and_builds_tables():
    source = _source_adata()
    before = source.copy()
    bundle = read_reference(source, summary=_summary(), lodo=_lodo(), age_column='pf_day')
    assert isinstance(bundle, sctidy_dict)
    assert list(bundle.keys()) == ['reference', 'support', 'lodo']
    ref = bundle['reference']
    assert isinstance(ref, sctidy_object)
    obs = ref.obs
    assert obs.index.tolist() == [f'u{i}' for i in range(len(TYPE))]
    assert obs.index.name is None
    assert obs['cell_type'].tolist() == TYPE and obs['cell_type'].dtype == object
    assert obs['dataset'].tolist() == DATASET and obs['dataset'].dtype == object
    assert obs['n_cells'].tolist() == N_CELLS and obs['n_cells'].dtype == np.int64
    assert obs['donor'].tolist() == ROW and obs['donor'].dtype == object
    assert obs['age'].tolist() == PF_DAY and obs['age'].dtype == np.float64
    assert obs['pf_day'].tolist() == PF_DAY          # source column kept beside the standard one
    counts = _counts()
    assert sparse.isspmatrix_csr(ref.adata.X) and ref.adata.X.dtype == np.int64
    # duplicate Ensembl versions are merged (first occurrence position, counts summed)
    assert ref.adata.n_vars == 3
    assert ref.adata.var_names.tolist() == ['G0', 'G1', 'ENSG00000000003']
    expected = np.column_stack([counts[:, :2], counts[:, 2] + counts[:, 3]])
    np.testing.assert_array_equal(ref.adata.X.toarray(), expected)
    assert obs['total_counts'].tolist() == expected.sum(axis=1).tolist()
    assert obs['total_counts'].dtype == np.int64
    root = ref.adata.uns['sctidy']
    assert root['data_type'] == 'bulk' and root['value_type'] == 'counts'
    assert root['sources']['X']['kind'] == 'counts'
    record = root['reference']
    assert record['kind'] == 'sctidy_reference_v1'
    assert record['n_units'] == 6 and record['n_genes'] == 3
    datasets = record['datasets']
    assert list(datasets.columns) == ['dataset', 'units', 'n_cells', 'donors', 'age_min', 'age_max']
    assert datasets['dataset'].tolist() == ['D1', 'D2']
    assert datasets['units'].tolist() == [4, 2]
    assert datasets['n_cells'].tolist() == [115, 25]
    assert datasets['donors'].tolist() == [2, 1]
    assert datasets['age_min'].tolist() == [10.0, 14.0]
    summary = record['summary']
    assert list(summary.columns) == ['cell_type', 'units', 'datasets', 'n_cells', 'donors',
                                     'age_min', 'age_max']
    assert summary['cell_type'].tolist() == ['A', 'B']
    assert summary['units'].tolist() == [3, 3]
    assert summary['datasets'].tolist() == [2, 2]
    assert summary['n_cells'].tolist() == [85, 55]
    assert summary['donors'].tolist() == [3, 3]
    assert summary['age_min'].tolist() == [10.0, 10.0]
    assert summary['age_max'].tolist() == [14.0, 14.0]
    assert record['parameters']['age_column'] == 'pf_day'
    # source untouched
    pd.testing.assert_frame_equal(source.obs, before.obs)
    np.testing.assert_array_equal(source.X.toarray(), before.X.toarray())
    assert 'sctidy' not in source.uns

    support = bundle['support']
    assert support.index.name == 'reference_cell_type'
    assert support.index.tolist() == ['B', 'A']       # file row order
    assert list(support.columns) == ['label_confidence', 'compartment', 'n_units',
                                     'units_ge20', 'datasets_ge20', 'n_cells', 'lodo_confidence']
    assert support['label_confidence'].tolist() == ['medium', 'high']
    assert support['lodo_confidence'].tolist() == ['low', 'high']
    lodo = bundle['lodo']
    assert lodo.index.name == 'reference_cell_type'
    assert lodo.index.tolist() == ['A', 'B']
    assert 'confidence' in lodo.columns and 'label_confidence' not in lodo.columns
    assert lodo['confidence'].tolist() == ['high', 'low']


def test_read_reference_without_summary_or_lodo():
    bundle = read_reference(_source_adata(), age_column='pf_day')
    assert list(bundle.keys()) == ['reference', 'support']
    support = bundle['support']
    assert support.index.name == 'reference_cell_type'
    assert list(support.columns) == ['n_units', 'n_datasets', 'n_cells']
    assert support.index.tolist() == ['A', 'B']
    assert support['n_units'].tolist() == [3, 3]
    assert support['n_datasets'].tolist() == [2, 2]
    assert support['n_cells'].tolist() == [85, 55]


def test_read_reference_lodo_confidence_missing_types():
    lodo = _lodo().iloc[:1]
    bundle = read_reference(_source_adata(), lodo=lodo)
    support = bundle['support']
    assert support['lodo_confidence'].tolist()[0] == 'high'
    assert pd.isna(support['lodo_confidence'].tolist()[1])


def test_read_reference_dataset_column_none_and_species():
    bundle = read_reference(_source_adata(), dataset_column=None, species='human')
    obs = bundle['reference'].obs
    assert obs['dataset'].tolist() == ['reference'] * 6
    record = bundle['reference'].adata.uns['sctidy']['reference']
    assert record['datasets']['dataset'].tolist() == ['reference']
    assert bundle['reference'].adata.uns['sctidy']['species'] == 'human'
    assert bundle['support']['n_datasets'].tolist() == [1, 1]


def test_read_reference_is_idempotent_on_standard_object():
    first = _bundle()
    again = read_reference(first['reference'])
    pd.testing.assert_frame_equal(again['reference'].obs, first['reference'].obs)
    np.testing.assert_array_equal(again['reference'].adata.X.toarray(),
                                  first['reference'].adata.X.toarray())
    assert again['reference'].adata.var_names.tolist() == \
        first['reference'].adata.var_names.tolist()


def test_top_level_exports_include_reference_io():
    assert 'read_reference' in sctidy.__all__ and 'write_reference' in sctidy.__all__
    assert sctidy.read_reference is read_reference
    assert sctidy.write_reference is write_reference


def _drop(obj, column):
    obj.obs = obj.obs.drop(columns=column)
    return obj


def _assign(obj, column, values):
    obj.obs[column] = values
    return obj


@pytest.mark.parametrize('mutate, message', [
    (lambda a: _drop(a, 'cell_type'), 'cell_type_column'),
    (lambda a: _drop(a, 'n_cells'), 'n_cells_column'),
    (lambda a: _assign(a, 'n_cells', [0, 1, 2, 3, 4, 5]), 'positive integers'),
    (lambda a: _assign(a, 'n_cells', [-1, 1, 2, 3, 4, 5]), 'positive integers'),
    (lambda a: _assign(a, 'n_cells', [1.5, 1, 2, 3, 4, 5]), 'positive integers'),
    (lambda a: _assign(a, 'n_cells', [None, 1, 2, 3, 4, 5]), 'positive integers'),
    (lambda a: _assign(a, 'pf_day', ['x', 'y', 'z', 'w', 'v', 'u']), 'finite numbers'),
    (lambda a: _drop(a, 'dataset'), 'dataset_column'),
    (lambda a: _drop(a, 'donor'), 'donor_column'),
])
def test_read_reference_column_errors(mutate, message):
    with pytest.raises(ValueError, match=message):
        read_reference(mutate(_source_adata()), age_column='pf_day', donor_column='donor')


@pytest.mark.parametrize('kwargs', [
    dict(cell_type_column='missing'), dict(dataset_column='missing'),
    dict(n_cells_column='missing'), dict(donor_column='missing'),
    dict(age_column='missing'), dict(cell_type_column=''), dict(age_column=1),
])
def test_read_reference_bad_column_arguments(kwargs):
    with pytest.raises(ValueError):
        read_reference(_source_adata(), **kwargs)


@pytest.mark.parametrize('bad', [
    pd.DataFrame({'type': ['A']}, index=['A']),
    pd.DataFrame({'cell_type': ['A', 'A']}, index=['A', 'B']),
    pd.DataFrame({'cell_type': ['A', 'A']}, index=['A', 'A']),
])
def test_read_reference_bad_summary(bad):
    with pytest.raises(ValueError):
        read_reference(_source_adata(), summary=bad)


@pytest.mark.parametrize('bad', [
    pd.DataFrame({'mae': [1.0]}, index=['A']),
    pd.DataFrame({'cell_type': ['A']}, index=['A', 'A']),
])
def test_read_reference_bad_lodo(bad):
    with pytest.raises(ValueError):
        read_reference(_source_adata(), lodo=bad)


def test_read_reference_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_reference(tmp_path / 'missing.h5ad')
    with pytest.raises(FileNotFoundError):
        read_reference(tmp_path / 'missing_folder')
    with pytest.raises(ValueError):
        read_reference(123)


def test_read_reference_single_h5ad_file(tmp_path):
    path = tmp_path / 'ref.h5ad'
    _source_adata().write_h5ad(path)
    bundle = read_reference(path, summary=_summary(), lodo=_lodo(), age_column='pf_day')
    assert list(bundle.keys()) == ['reference', 'support', 'lodo']
    assert bundle['reference'].obs['age'].tolist() == PF_DAY


# ---------------------------------------------------------------- write_reference / folders
def _extra_object():
    obj = ad.AnnData(sparse.csr_matrix(np.arange(6, dtype=np.int64).reshape(2, 3)),
                     obs=pd.DataFrame({'k': ['a', 'b']}, index=['x', 'y']))
    return sctidy_object(obj)


def _folder_bundle():
    bundle = _bundle()
    bundle['extra_table'] = pd.DataFrame({'value': [1, 2, 3], 'label': ['a', 'b', 'c']})
    bundle['extra_object'] = _extra_object()
    bundle['extra_meta'] = {'version': 1, 'tags': ['a', 'b']}
    return bundle


def test_write_and_read_folder_roundtrip(tmp_path):
    bundle = _folder_bundle()
    folder = tmp_path / 'ref_folder'
    assert write_reference(bundle, folder, name='fetal_kidney') is None
    assert sorted(p.name for p in folder.iterdir()) == [
        'extra_meta.json', 'extra_object.h5ad', 'extra_table.tsv', 'lodo.tsv',
        'reference.h5ad', 'reference.json', 'support.tsv']
    manifest = json.loads((folder / 'reference.json').read_text())
    assert manifest['kind'] == 'sctidy_reference_folder_v1'
    assert manifest['name'] == 'fetal_kidney'
    assert list(manifest['files']) == ['reference', 'support', 'lodo', 'extra_table',
                                       'extra_object', 'extra_meta']
    assert manifest['files']['reference'] == 'reference.h5ad'
    assert manifest['files']['support'] == 'support.tsv'
    assert manifest['files']['lodo'] == 'lodo.tsv'
    assert manifest['files']['extra_table'] == 'extra_table.tsv'
    assert manifest['files']['extra_object'] == 'extra_object.h5ad'
    assert manifest['files']['extra_meta'] == 'extra_meta.json'

    back = read_reference(folder)
    assert list(back.keys()) == ['reference', 'support', 'lodo', 'extra_table', 'extra_object',
                                 'extra_meta']
    pd.testing.assert_frame_equal(back['reference'].obs, bundle['reference'].obs)
    np.testing.assert_array_equal(back['reference'].adata.X.toarray(),
                                  bundle['reference'].adata.X.toarray())
    pd.testing.assert_frame_equal(back['support'], bundle['support'])
    pd.testing.assert_frame_equal(back['lodo'], bundle['lodo'])
    pd.testing.assert_frame_equal(back['extra_table'], bundle['extra_table'])
    np.testing.assert_array_equal(back['extra_object'].adata.X.toarray(),
                                  bundle['extra_object'].adata.X.toarray())
    pd.testing.assert_frame_equal(back['extra_object'].adata.obs,
                                  bundle['extra_object'].adata.obs)
    assert back['extra_meta'] == bundle['extra_meta']
    assert back['reference'].adata.uns['sctidy']['reference']['kind'] == 'sctidy_reference_v1'


def test_write_reference_overwrite_and_directory_name(tmp_path):
    folder = tmp_path / 'named_dir'
    write_reference(_bundle(), folder)
    assert json.loads((folder / 'reference.json').read_text())['name'] == 'named_dir'
    with pytest.raises(FileExistsError):
        write_reference(_bundle(), folder)
    assert write_reference(_bundle(), folder, overwrite=True) is None
    assert read_reference(folder)['reference'].obs['age'].tolist() == PF_DAY
    with pytest.raises(FileNotFoundError):
        write_reference(_bundle(), tmp_path / 'no_parent' / 'folder')


def test_write_reference_from_object_with_summary_and_lodo(tmp_path):
    obj = _source_adata()
    snapshot = obj.copy()
    folder = tmp_path / 'from_object'
    write_reference(obj, folder, summary=_summary(), lodo=_lodo(), age_column='pf_day')
    pd.testing.assert_frame_equal(obj.obs, snapshot.obs)
    assert 'sctidy' not in obj.uns
    back = read_reference(folder)
    expected = read_reference(obj, summary=_summary(), lodo=_lodo(), age_column='pf_day')
    pd.testing.assert_frame_equal(back['reference'].obs, expected['reference'].obs)
    np.testing.assert_array_equal(back['reference'].adata.X.toarray(),
                                  expected['reference'].adata.X.toarray())
    pd.testing.assert_frame_equal(back['support'], expected['support'])
    pd.testing.assert_frame_equal(back['lodo'], expected['lodo'])


@pytest.mark.parametrize('content', [None, {'kind': 'other_kind', 'files': {}}])
def test_read_folder_manifest_errors(tmp_path, content):
    folder = tmp_path / 'ref'
    folder.mkdir()
    if content is not None:
        (folder / 'reference.json').write_text(json.dumps(content))
    with pytest.raises(ValueError, match='reference dataset folder'):
        read_reference(folder)


@pytest.mark.parametrize('name', ['../outside.h5ad', '/tmp/outside.h5ad'])
def test_read_folder_rejects_paths_outside_the_folder(tmp_path, name):
    folder = tmp_path / 'ref'
    folder.mkdir()
    (folder / 'reference.h5ad').write_bytes(b'x')
    (folder / 'reference.json').write_text(json.dumps({
        'kind': 'sctidy_reference_folder_v1', 'name': 'x',
        'files': {'reference': 'reference.h5ad', 'extra': name}}))
    with pytest.raises(ValueError, match='inside'):
        read_reference(folder)


def test_read_folder_unknown_extension(tmp_path):
    _bundle()
    folder = tmp_path / 'ref'
    write_reference(_bundle(), folder)
    manifest = json.loads((folder / 'reference.json').read_text())
    (folder / 'extra.bin').write_bytes(b'x')
    manifest['files']['extra'] = 'extra.bin'
    (folder / 'reference.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='extension'):
        read_reference(folder)


def test_read_folder_ignores_undeclared_files_with_warning(tmp_path):
    folder = tmp_path / 'ref'
    write_reference(_bundle(), folder)
    (folder / 'stray.tsv').write_text('a\tb\n1\t2\n')
    with pytest.warns(UserWarning, match='ignored'):
        bundle = read_reference(folder)
    assert 'stray' not in bundle


@pytest.mark.parametrize('kwargs', [
    dict(summary=pd.DataFrame({'cell_type': ['A']})),
    dict(lodo=pd.DataFrame({'cell_type': ['A']})),
    dict(donor_column='donor'), dict(age_column='age'),
])
def test_read_folder_rejects_object_arguments(tmp_path, kwargs):
    folder = tmp_path / 'ref'
    write_reference(_bundle(), folder)
    with pytest.raises(ValueError):
        read_reference(folder, **kwargs)


def test_write_reference_bad_reference_and_extra(tmp_path):
    with pytest.raises(ValueError, match='reference'):
        write_reference({}, tmp_path / 'a')
    with pytest.raises(ValueError, match='extra'):
        write_reference({'reference': _source_adata(), 'bad': object()}, tmp_path / 'b')
    with pytest.raises(ValueError, match='extra key'):
        write_reference({'reference': _source_adata(), 'a/b': pd.DataFrame({'x': [1]})},
                        tmp_path / 'c')
    with pytest.raises(TypeError):
        write_reference(_bundle(), tmp_path / 'd', overwrite='yes')


def test_folder_spec_declares_folder_kind_and_species(tmp_path):
    folder = tmp_path / 'ref'
    write_reference(_bundle(), folder, species='human')
    manifest = json.loads((folder / 'reference.json').read_text())
    assert manifest['species'] == 'human'
    back = read_reference(folder)
    assert back['reference'].adata.uns['sctidy']['species'] == 'human'
    # undeclared file names in manifest must be relative paths of files in the folder
    (folder / 'support.tsv').unlink()
    with pytest.raises(FileNotFoundError):
        read_reference(folder)


def test_write_reference_fills_missing_bundle_tables(tmp_path):
    standard = _bundle()['reference']
    folder = tmp_path / 'partial'
    write_reference({'reference': standard}, folder, summary=_summary(), lodo=_lodo(),
                    age_column='pf_day')
    back = read_reference(folder)
    assert list(back.keys()) == ['reference', 'support', 'lodo']
    assert back['support']['label_confidence'].tolist() == ['medium', 'high']
    assert back['support']['lodo_confidence'].tolist() == ['low', 'high']
    assert 'confidence' in back['lodo'].columns


def test_read_folder_key_order_and_generated_support(tmp_path):
    source = _bundle()
    folder = tmp_path / 'ref'
    write_reference(source, folder)
    manifest = json.loads((folder / 'reference.json').read_text())
    (folder / 'support.tsv').unlink()
    manifest['files'] = {'lodo': 'lodo.tsv', 'reference': 'reference.h5ad'}
    (folder / 'reference.json').write_text(json.dumps(manifest))
    back = read_reference(folder)
    assert list(back.keys()) == ['reference', 'support', 'lodo']
    support = back['support']
    assert support.index.name == 'reference_cell_type'
    assert list(support.columns) == ['n_units', 'n_datasets', 'n_cells', 'lodo_confidence']
    assert support['n_units'].tolist() == [3, 3]
    assert support['lodo_confidence'].tolist() == ['high', 'low']
