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


def _core_matrices(path):
    """Digest of every dataset in X, layers, obsp and raw (obsm excluded)."""
    digest = hashlib.md5()
    with h5py.File(path) as f:
        def visit(name, item):
            if (isinstance(item, h5py.Dataset)
                    and name.startswith(('X', 'layers', 'obsp', 'raw'))):
                digest.update(name.encode())
                value = item[()]
                digest.update(str(value.tolist()).encode() if item.dtype.kind == 'O'
                              else np.ascontiguousarray(value).tobytes())
        f.visititems(visit)
    return digest.hexdigest()


def _x_address(path):
    import h5py.h5o
    with h5py.File(path) as f:
        return h5py.h5o.get_info(f['X/data'].id).addr


def _no_leftovers(path):
    with h5py.File(path) as f:
        assert not any(key.startswith('__sctidy') for key in f)
        if 'obsm' in f:
            assert not any(key.startswith('__sctidy') for key in f['obsm'])


@pytest.fixture
def saved_gzip(tmp_path):
    path = tmp_path / 'g.h5ad'
    st.sctidy_object(_adata()).write_h5ad(path, compression='gzip')
    return path


def test_detects_obsm_add_modify_and_delete(saved_gzip):
    before_core = _core_matrices(saved_gzip)
    inode = saved_gzip.stat().st_ino
    addr = _x_address(saved_gzip)
    obj = st.read_sc_object(saved_gzip)
    new_umap = obj.obsm['X_umap'] + 0.5
    obj.adata.obsm['X_umap'] = new_umap
    obj.adata.obsm['X_new'] = np.arange(obj.n_obs * 2, dtype=np.float64).reshape(obj.n_obs, 2)
    del obj.adata.obsm['table']
    assert obj.update_h5ad(saved_gzip) is None
    back = st.read_sc_object(saved_gzip)
    assert set(back.obsm.keys()) == {'X_umap', 'X_new'}
    assert np.array_equal(back.obsm['X_umap'], new_umap)
    assert np.array_equal(back.obsm['X_new'], obj.obsm['X_new'])
    assert _core_matrices(saved_gzip) == before_core
    assert _x_address(saved_gzip) == addr
    assert saved_gzip.stat().st_ino == inode
    with h5py.File(saved_gzip) as f:
        assert f['obsm/X_umap'].compression == 'gzip'
        assert f['obsm']['X_new'].compression == 'gzip'
    _no_leftovers(saved_gzip)


def test_obsm_update_combined_with_obs_var_uns(saved):
    before_core = _core_matrices(saved)
    obj = st.read_sc_object(saved)
    obj = obj.annotate_cells_manual(groupby='celltype', mapping={'PT': 'Epithelial'}, column='maintype')
    obj.adata.obsm['X_umap'] = obj.adata.obsm['X_umap'] * 2
    obj.adata.uns['custom'] = {'note': 'updated'}
    obj.adata.var['flag'] = obj.adata.var_names.str.startswith('g1')
    obj.update_h5ad(saved)
    back = st.read_sc_object(saved)
    assert back.obs['maintype'].value_counts().to_dict() == {'Epithelial': 30, 'LOH': 30, 'Stromal': 30}
    assert back.var['flag'].sum() == obj.adata.var['flag'].sum()
    assert back.uns['custom'] == {'note': 'updated'}
    assert np.array_equal(back.obsm['X_umap'], obj.adata.obsm['X_umap'])
    assert _core_matrices(saved) == before_core
    _no_leftovers(saved)


def _changed_x_and_obsm(obj):
    a = obj.adata.copy()
    a.X = a.X.copy()
    a.X.data[0] += 1
    a.obsm['X_umap'] = a.obsm['X_umap'] + 1
    return st.sctidy_object(a)


def _extra_layer_and_obsm(obj):
    a = obj.adata.copy()
    a.layers['extra'] = a.X.copy()
    a.obsm['X_new'] = np.zeros((a.n_obs, 2))
    return st.sctidy_object(a)


@pytest.mark.parametrize('change, message', [
    (_changed_x_and_obsm, 'X differs'),
    (_extra_layer_and_obsm, "layers['extra'] is in the object, not in the file"),
])
def test_obsm_change_refused_when_other_part_changed(saved, change, message):
    before = _md5(saved)
    obj = change(st.read_sc_object(saved))
    with pytest.raises(ValueError, match=message.replace('[', r'\[').replace(']', r'\]')):
        obj.update_h5ad(saved)
    assert _md5(saved) == before
    _no_leftovers(saved)


def test_check_matrices_false_obsm_keys_and_shapes_only(saved):
    obj = st.read_sc_object(saved)
    original = obj.obsm['X_umap'].copy()
    obj.adata.obsm['X_umap'] = original + 1.0          # same shape, different values
    obj.update_h5ad(saved, check_matrices=False)
    assert np.array_equal(st.read_sc_object(saved).obsm['X_umap'], original)
    # check_matrices=True detects the value change and writes it
    obj.update_h5ad(saved)
    assert np.array_equal(st.read_sc_object(saved).obsm['X_umap'], original + 1.0)
    # shape change and key additions/deletions are detected in the fast mode
    obj.adata.obsm['X_umap'] = np.zeros((obj.n_obs, 3))
    obj.adata.obsm['X_added'] = np.ones((obj.n_obs, 2))
    del obj.adata.obsm['table']
    obj.update_h5ad(saved, check_matrices=False)
    back = st.read_sc_object(saved)
    assert back.obsm['X_umap'].shape == (obj.n_obs, 3)
    assert 'X_added' in back.obsm and 'table' not in back.obsm


def test_obsm_local_update_write_failure_falls_back(saved_gzip, monkeypatch):
    import anndata.io as aio
    real = aio.write_elem

    def failing(store, k, elem, **kwargs):
        if str(k).startswith('__sctidy_new_'):
            raise RuntimeError('simulated temporary write failure')
        return real(store, k, elem, **kwargs)

    monkeypatch.setattr(aio, 'write_elem', failing)
    before_core = _core_matrices(saved_gzip)
    obj = st.read_sc_object(saved_gzip)
    obj.adata.obsm['X_new'] = np.ones((obj.n_obs, 2))
    obj.update_h5ad(saved_gzip)          # local path fails, rollback, atomic rewrite succeeds
    back = st.read_sc_object(saved_gzip)
    assert np.array_equal(back.obsm['X_new'], obj.obsm['X_new'])
    assert _core_matrices(saved_gzip) == before_core
    _no_leftovers(saved_gzip)
    assert [p.name for p in saved_gzip.parent.iterdir()] == [saved_gzip.name]


def test_obsm_update_failure_leaves_file_intact(saved_gzip, monkeypatch):
    import anndata.io as aio

    def failing(store, k, elem, **kwargs):
        raise RuntimeError('simulated write failure')

    monkeypatch.setattr(aio, 'write_elem', failing)
    before = _md5(saved_gzip)
    obj = st.read_sc_object(saved_gzip)
    obj.adata.obsm['X_new'] = np.ones((obj.n_obs, 2))
    with pytest.raises(RuntimeError, match='simulated write failure'):
        obj.update_h5ad(saved_gzip)
    assert _md5(saved_gzip) == before
    _no_leftovers(saved_gzip)
    assert st.read_sc_object(saved_gzip).obsm['X_umap'].shape == (obj.n_obs, 2)
    assert [p.name for p in saved_gzip.parent.iterdir()] == [saved_gzip.name]


def test_obsm_local_update_swap_failure_rolls_back(saved_gzip, monkeypatch):
    import h5py
    real_move = h5py.Group.move
    fired = {'done': False}

    def failing_move(self, source, dest):
        if (not fired['done'] and str(source).startswith('/obsm/__sctidy_new_')
                and str(dest).endswith('/obsm/X_umap')):
            fired['done'] = True
            raise RuntimeError('simulated swap failure')
        return real_move(self, source, dest)

    monkeypatch.setattr(h5py.Group, 'move', failing_move)
    before_core = _core_matrices(saved_gzip)
    obj = st.read_sc_object(saved_gzip)
    new = obj.obsm['X_umap'] + 3.0
    obj.adata.obsm['X_umap'] = new
    obj.update_h5ad(saved_gzip)           # swap fails, rollback, atomic rewrite succeeds
    assert fired['done']
    back = st.read_sc_object(saved_gzip)
    assert np.array_equal(back.obsm['X_umap'], new)
    assert _core_matrices(saved_gzip) == before_core
    _no_leftovers(saved_gzip)


def test_obsm_rollback_restores_original_when_fallback_fails(saved_gzip, monkeypatch):
    import h5py
    from sctidy.core import _h5ad_io
    before_obsm = st.read_sc_object(saved_gzip).obsm['X_umap'].copy()
    before_obs = st.read_sc_object(saved_gzip).obs.copy()
    real_move = h5py.Group.move
    fired = {'done': False}

    def failing_move(self, source, dest):
        if (not fired['done'] and str(source).startswith('/obsm/__sctidy_new_')):
            fired['done'] = True
            raise RuntimeError('simulated swap failure')
        return real_move(self, source, dest)

    def failing_rewrite(*args, **kwargs):
        raise RuntimeError('fallback rewrite unavailable')

    monkeypatch.setattr(h5py.Group, 'move', failing_move)
    monkeypatch.setattr(_h5ad_io, '_rewrite_file', failing_rewrite)
    obj = st.read_sc_object(saved_gzip)
    obj.annotate_cells_manual(groupby='celltype', mapping={'PT': 'Epithelial'}, column='maintype')
    obj.adata.obsm['X_umap'] = obj.adata.obsm['X_umap'] + 3.0
    with pytest.raises(RuntimeError, match='fallback rewrite unavailable'):
        obj.update_h5ad(saved_gzip)
    back = st.read_sc_object(saved_gzip)
    assert np.array_equal(back.obsm['X_umap'], before_obsm)
    assert 'maintype' not in back.obs.columns
    assert back.obs.equals(before_obs)
    _no_leftovers(saved_gzip)


def test_existing_error_semantics_kept(saved):
    from sctidy.core._h5ad_io import update_metadata
    # view without pending conversions updates and stays a view
    view = st.read_sc_object(saved).adata[:]
    assert view.is_view
    update_metadata(view, saved)
    assert view.is_view
    # backed object is refused
    backed = ad.read_h5ad(saved, backed='r')
    with pytest.raises(ValueError, match='in-memory object'):
        update_metadata(backed, saved)
    # non-AnnData h5 file is refused
    plain = saved.with_name('plain.h5')
    with h5py.File(plain, 'w') as f:
        f['a'] = 1
    with pytest.raises(ValueError, match='not an AnnData h5ad file'):
        update_metadata(st.read_sc_object(saved).adata, plain)


def test_obsm_write_to_file_without_obsm_group(tmp_path):
    """When the h5ad file has no obsm group initially, new obsm keys must be written."""
    path = tmp_path / 'no_obsm.h5ad'
    # Create a minimal AnnData without obsm
    a = ad.AnnData(sp.random(50, 30, density=0.3, format='csr', random_state=0),
                   obs=pd.DataFrame({'sample': ['s1'] * 50}, index=[f'c{i}' for i in range(50)]),
                   var=pd.DataFrame(index=[f'g{i}' for i in range(30)]))
    a.write_h5ad(path)
    # Remove obsm group if it exists but is empty
    with h5py.File(path, 'r+') as f:
        if 'obsm' in f and len(f['obsm']) == 0:
            del f['obsm']
    with h5py.File(path, 'r') as f:
        assert 'obsm' not in f
    # Load, add obsm, and update
    obj = st.read_sc_object(path)
    obj.adata.obsm['X_umap'] = np.random.random((50, 2))
    obj.adata.obsm['X_pca'] = np.random.random((50, 10))
    obj.update_h5ad(path)
    # Verify obsm keys were written
    back = st.read_sc_object(path)
    assert set(back.obsm.keys()) == {'X_umap', 'X_pca'}
    assert back.obsm['X_umap'].shape == (50, 2)
    assert back.obsm['X_pca'].shape == (50, 10)
    with h5py.File(path) as f:
        assert 'obsm' in f
        assert set(f['obsm']) == {'X_umap', 'X_pca'}
