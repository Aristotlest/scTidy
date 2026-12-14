"""sctidy_object.update_h5ad rewrites only obs, var and uns of an existing h5ad file."""
import hashlib

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import sctidy as st

pytestmark = pytest.mark.filterwarnings('ignore')


def _adata(n_obs=90, n_vars=40, seed=0):
    rng = np.random.default_rng(seed)
    x = sp.random(n_obs, n_vars, density=0.3, format='csr', dtype=np.float32, random_state=seed)
    x.data = rng.integers(1, 20, x.nnz).astype(np.float32)    # counts
    obs = pd.DataFrame({'sample_id': np.repeat(['s1', 's2', 's3'], n_obs // 3),
                        'celltype': pd.Categorical(np.tile(['PT', 'LOH', 'Stromal'], n_obs // 3))},
                       index=[f'c{i}' for i in range(n_obs)])
    a = ad.AnnData(x, obs=obs, var=pd.DataFrame(index=[f'g{i}' for i in range(n_vars)]))
    a.layers['counts'] = x.copy()
    a.layers['dense'] = rng.random((n_obs, n_vars))
    a.obsm['X_umap'] = rng.random((n_obs, 2))
    a.obsm['table'] = pd.DataFrame({'x': np.arange(n_obs), 's': ['u'] * n_obs}, index=a.obs_names)
    a.obsp['connectivities'] = sp.random(n_obs, n_obs, density=0.05, format='csr', random_state=seed)
    return a


def _md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def _matrices(path):
    """Digest of every dataset outside obs, var and uns."""
    digest = hashlib.md5()
    with h5py.File(path) as f:
        def visit(name, item):
            if isinstance(item, h5py.Dataset) and not name.startswith(('obs', 'var', 'uns')):
                digest.update(name.encode())
                value = item[()]
                digest.update(str(value.tolist()).encode() if item.dtype.kind == 'O'
                              else np.ascontiguousarray(value).tobytes())
        f.visititems(visit)
    return digest.hexdigest()


@pytest.fixture
def saved(tmp_path):
    path = tmp_path / 'a.h5ad'
    st.sctidy_object(_adata()).write_h5ad(path)
    return path


def test_writes_new_labels_and_keeps_matrices(saved):
    before = _matrices(saved)
    obj = st.read_sc_object(saved)
    obj = obj.annotate_cells_manual(groupby='celltype', mapping={'PT': 'Epithelial'}, column='maintype')
    assert obj.update_h5ad(saved) is None
    back = st.read_sc_object(saved)
    assert back.obs['maintype'].value_counts().to_dict() == {'Epithelial': 30, 'LOH': 30, 'Stromal': 30}
    assert 'maintype' in back.uns['sctidy']['manual_annotation']
    assert _matrices(saved) == before
    with h5py.File(saved) as f:
        assert not any(key.startswith('__sctidy') for key in f)


def test_writes_var_changes(saved):
    before = _matrices(saved)
    obj = st.read_sc_object(saved)
    obj.mark_low_expression(source='layer:counts', min_cells=3).update_h5ad(saved)
    assert 'low_expression' in ad.read_h5ad(saved).var.columns
    assert _matrices(saved) == before


def _changed_x(obj):
    a = obj.adata.copy()
    a.X = a.X.copy()
    a.X.data[0] += 1
    return st.sctidy_object(a)


def _extra_layer(obj):
    a = obj.adata.copy()
    a.layers['extra'] = a.X.copy()
    return st.sctidy_object(a)


@pytest.mark.parametrize('change, message', [
    (_changed_x, 'X differs'),
    (lambda obj: obj.filter("sample_id != 's1'"), '90 cells in the file, 60 in the object'),
    (_extra_layer, "layers['extra'] is in the object, not in the file"),
])
def test_refuses_other_changes_without_writing(saved, change, message):
    before = _md5(saved)
    obj = change(st.read_sc_object(saved))
    with pytest.raises(ValueError, match=message.replace('[', r'\[').replace(']', r'\]')):
        obj.update_h5ad(saved)
    assert _md5(saved) == before


def test_check_matrices_false_compares_shapes_only(saved):
    obj = _changed_x(st.read_sc_object(saved))
    obj.update_h5ad(saved, check_matrices=False)    # same shapes: accepted, the file keeps its X
    with pytest.raises(ValueError, match='X differs'):
        obj.update_h5ad(saved)
    with pytest.raises(TypeError, match='check_matrices'):
        obj.update_h5ad(saved, check_matrices='no')


def test_unwritable_uns_raises_before_writing(saved):
    before = _md5(saved)
    a = st.read_sc_object(saved).adata.copy()
    a.uns['fig'] = object()
    with pytest.raises(TypeError, match=r"uns\['fig'\]"):
        st.sctidy_object(a).update_h5ad(saved)
    assert _md5(saved) == before


def test_missing_file(saved):
    with pytest.raises(FileNotFoundError):
        st.read_sc_object(saved).update_h5ad(saved.with_name('missing.h5ad'))


def test_plain_anndata_file_with_raw_keeps_compression(tmp_path):
    path = tmp_path / 'plain.h5ad'
    a = _adata()
    a.raw = a.copy()
    a.write_h5ad(path, compression='gzip')
    before = _matrices(path)
    obj = st.read_sc_object(path)
    obj.annotate_cells_manual(groupby='celltype', mapping={'LOH': 'Tubule'}, column='maintype').update_h5ad(path)
    back = ad.read_h5ad(path)
    assert back.obs['maintype'].value_counts().to_dict() == {'PT': 30, 'Tubule': 30, 'Stromal': 30}
    assert back.raw is not None and back.raw.shape == a.shape
    assert _matrices(path) == before
    with h5py.File(path) as f:
        assert f['obs/maintype'].compression == 'gzip'


def test_repeated_updates_do_not_grow_the_file(saved):
    saved.chmod(0o640)
    obj = st.read_sc_object(saved)
    obj = obj.annotate_cells_manual(groupby='celltype', mapping={'PT': 'Epithelial'}, column='maintype')
    obj.update_h5ad(saved)
    size = saved.stat().st_size
    for _ in range(3):
        obj.update_h5ad(saved)
    assert saved.stat().st_size <= size
    assert saved.stat().st_mode & 0o777 == 0o640
    assert [p.name for p in saved.parent.iterdir()] == [saved.name]     # no temporary file left
