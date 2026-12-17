"""Slot-level sharing: a non-inplace result shares the input's unchanged matrices read-only.

Covers the helpers (single_cell._readonly_alias / _shared_copy), the three ``_target`` helpers
that build non-inplace results, and the main line normalize -> HVG -> scale -> PCA ->
neighbors -> clusters -> UMAP on an object. Synthetic data only.
"""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.trajectory import monocle3_preprocessing
from sctidy.pp import snn_graph as sc_snn_clustering, scanpy_workflow
from sctidy.core.tidy_object import sctidy_object
from sctidy.core.single_cell import _readonly_alias, _shared_copy


def _adata():
    rng = np.random.default_rng(3)
    counts = sparse.random(60, 30, density=0.3, format='csr', random_state=3, dtype=np.float32)
    counts.data = rng.poisson(3, counts.data.size).astype(np.float32) + 1
    a = ad.AnnData(counts.copy(), obs=pd.DataFrame({'s': rng.choice(['a', 'b'], 60)},
                                                   index=[f'c{i}' for i in range(60)]),
                   var=pd.DataFrame({'g': [f'x{i}' for i in range(30)]},
                                    index=[f'G{i}' for i in range(30)]))
    a.layers['counts'] = counts
    a.layers['dense'] = rng.normal(size=(60, 30))
    a.obsm['X_pca'] = rng.normal(size=(60, 5))
    a.obsm['table'] = pd.DataFrame({'u': np.arange(60)}, index=a.obs_names)
    a.varm['loadings'] = rng.normal(size=(30, 5))
    a.obsp['graph'] = sparse.csr_matrix(np.eye(60))
    a.uns['nested'] = {'values': [1, 2]}
    a.raw = a.copy()
    return a


def _matrices(a):
    """(name, array buffer) for every shared matrix slot of ``a``."""
    def buffer(m):
        return m.data if sparse.issparse(m) else m
    out = [('X', buffer(a.X)), ('raw.X', buffer(a.raw.X))]
    for slot in ('layers', 'obsm', 'varm', 'obsp'):
        out += [(f'{slot}[{k}]', buffer(v)) for k, v in getattr(a, slot).items()
                if not isinstance(v, pd.DataFrame)]
    return out


def test_readonly_alias_shares_memory_and_blocks_writes():
    dense = np.arange(6.0).reshape(2, 3)
    alias = _readonly_alias(dense)
    assert np.shares_memory(alias, dense) and not alias.flags.writeable and dense.flags.writeable
    with pytest.raises(ValueError, match='read-only'):
        alias[0, 0] = 1
    for fmt in ('csr', 'csc'):
        m = sparse.random(5, 4, density=0.5, format=fmt, random_state=0)
        alias = _readonly_alias(m)
        assert alias.format == fmt and (alias != m).nnz == 0
        assert all(np.shares_memory(getattr(alias, n), getattr(m, n)) for n in ('data', 'indices', 'indptr'))
        with pytest.raises(ValueError, match='read-only'):
            alias.data[0] = 1
    # A non-canonical matrix is not aliased (scipy may sort it in place), and no format flag is
    # cached on the input by the check.
    unsorted = sparse.csr_matrix((np.array([1.0, 2.0]), np.array([2, 0]), np.array([0, 2, 2])), shape=(2, 3))
    before = dict(vars(unsorted))
    assert _readonly_alias(unsorted) is None
    m = sparse.random(5, 4, density=0.5, format='csr', random_state=1)
    m.__dict__.pop('_has_sorted_indices', None), m.__dict__.pop('_has_canonical_format', None)
    before_m = set(vars(m))
    assert _readonly_alias(m) is not None and set(vars(m)) == before_m
    assert vars(unsorted).keys() == before.keys()
    assert _readonly_alias(pd.DataFrame({'a': [1]})) is None
    assert _readonly_alias(sparse.coo_matrix(np.eye(2))) is None


def test_shared_copy_shares_matrices_and_copies_metadata():
    a = _adata()
    before = a.copy()
    b = _shared_copy(a)
    for (name, mine), (_, theirs) in zip(_matrices(b), _matrices(a)):
        assert np.shares_memory(mine, theirs), name
        assert not mine.flags.writeable and theirs.flags.writeable, name
    assert b.obs is not a.obs and b.var is not a.var and b.raw.var is not a.raw.var
    assert b.obsm['table'] is not a.obsm['table']
    assert b.uns['nested']['values'] is not a.uns['nested']['values']
    b.obs['new'] = 1
    b.uns['nested']['values'].append(3)
    b.layers['added'] = b.layers['dense'] * 2               # replacing a slot is allowed
    with pytest.raises(ValueError, match='read-only'):
        b.layers['dense'][0, 0] = 0.0
    assert 'new' not in a.obs and a.uns['nested']['values'] == [1, 2] and 'added' not in a.layers
    np.testing.assert_array_equal(a.layers['dense'], before.layers['dense'])
    writable = b.copy()                                      # AnnData.copy gives writable arrays
    writable.layers['dense'][0, 0] = 0.0
    assert a.layers['dense'][0, 0] == before.layers['dense'][0, 0]


def test_shared_copy_of_a_view_is_a_full_copy():
    a = _adata()
    view = a[:10]
    b = _shared_copy(view)
    assert not b.is_view and b.layers['dense'].flags.writeable
    assert not np.shares_memory(b.layers['dense'], a.layers['dense'])


@pytest.mark.parametrize('target', [
    lambda a: scanpy_workflow._target(a, True),
    lambda a: sc_snn_clustering._target(a, False),
    lambda a: monocle3_preprocessing._target(a, False),
])
def test_targets_share_matrices_read_only(target):
    a = _adata()
    b = target(a)
    assert b is not a
    for (name, mine), (_, theirs) in zip(_matrices(b), _matrices(a)):
        assert np.shares_memory(mine, theirs) and not mine.flags.writeable, name
    assert b.obs is not a.obs and b.var is not a.var


def test_main_line_chain_shares_unchanged_slots_and_keeps_the_input():
    before = _adata()
    o0 = sctidy_object(before.copy())   # passed directly: later steps share its matrices
    a = o0._adata                       # (a held AnnData is copied: test_tidy_verbs.py)
    o1 = o0.normalize_log1p(source='layer:counts')
    o2 = o1.select_highly_variable(source='layer:counts', n_top_genes=10)
    o3 = o2.scale_data(source='layer:lognorm', allow_dense=True)
    o4 = o3.run_pca(source='layer:scaled', n_comps=5, key_added='pca2')
    o5 = o4.build_neighbors(reduction='pca2', dims=5)
    o6 = o5.find_clusters(resolutions=[0.5])
    o7 = o6.run_seurat_umap(reduction='pca2', dims=5)
    # Sharing is internal (``_adata``); ``obj.adata`` from user code unshares (tests/core/test_native_adata.py).
    for step in (o1, o2, o3, o4, o5, o6, o7):
        assert np.shares_memory(step._adata.layers['counts'].data, a.layers['counts'].data)
        assert not step._adata.layers['counts'].data.flags.writeable
    assert np.shares_memory(o7._adata.layers['scaled'], o3._adata.layers['scaled'])
    assert np.shares_memory(o7._adata.obsm['X_pca2'], o4._adata.obsm['X_pca2'])
    with pytest.raises(ValueError, match='read-only'):
        o7._adata.layers['scaled'][0, 0] = 0.0
    # The input object is unchanged and still writable.
    assert set(a.layers) == {'counts', 'dense'} and list(a.obsm) == ['X_pca', 'table']
    assert (a.layers['counts'] != before.layers['counts']).nnz == 0
    assert a.layers['counts'].data.flags.writeable
    pd.testing.assert_frame_equal(a.obs, before.obs)
    # obj.copy() is independent and writable.
    value = o3._adata.layers['scaled'][0, 0]
    free = o7.copy()
    free.adata.layers['scaled'][0, 0] = value + 1.0
    assert o3._adata.layers['scaled'][0, 0] == value == o7._adata.layers['scaled'][0, 0]
    # A user-side edit of o7 through obj.adata never reaches o3 or o4.
    o7.adata.layers['scaled'][0, 0] = value + 2.0
    o7.adata.obsm['X_pca2'][0, 0] += 1.0
    assert o3._adata.layers['scaled'][0, 0] == value
    assert not np.shares_memory(o7._adata.obsm['X_pca2'], o4._adata.obsm['X_pca2'])

def _assert_shared(result, a):
    # internal storage: reading slots through the wrapper from user code unshares them
    result = getattr(result, '_adata', result)
    mine = dict(_matrices(result))
    for name, theirs in _matrices(a):
        assert np.shares_memory(mine[name], theirs) and not mine[name].flags.writeable, name
        assert theirs.flags.writeable, name


def test_finish_write_shares_matrices():
    from sctidy.core.single_cell import _finish_write
    a = _adata()

    def write(target):
        target.obs['added'] = 1.0
        target.obsm['new'] = np.zeros((a.n_obs, 2))
    b = _finish_write(a, a, False, False, write)
    _assert_shared(b, a)
    assert 'added' not in a.obs and 'new' not in a.obsm and b.obsm['new'].flags.writeable


@pytest.mark.parametrize('step', [
    lambda a: __import__('sctidy.qc.metrics', fromlist=['x']).calculate_qc(a, source='layer:counts'),
    lambda a: __import__('sctidy.qc.metrics', fromlist=['x']).calculate_gene_qc(a, source='layer:counts'),
    lambda a: __import__('sctidy.pp.cell_cycle', fromlist=['x']).add_module_score(
        a, source='layer:dense', features={'score': ['G0', 'G1', 'G2']}, n_bins=3, n_ctrl=5),
])
def test_qc_and_scoring_writers_share_matrices(step):
    a = _adata()
    for key in ('mt', 'ribo', 'hb'):                       # feature sets that calculate_qc needs
        a.var[f'qc_{key}'] = np.arange(a.n_vars) % 7 == len(key)
    before = a.copy()
    b = step(a)
    _assert_shared(b, a)
    assert list(a.obs.columns) == list(before.obs.columns) and list(a.var.columns) == list(before.var.columns)


def _clustered():
    import scanpy as sc
    from sctidy.clustering.graph_clusters import find_clusters
    a = _adata()
    del a.obsp['graph']
    sc.pp.neighbors(a, use_rep='X_pca', n_neighbors=10)
    # scanpy's distances have unsorted indices; non-canonical matrices are copied, not shared
    a.obsp['distances'].sort_indices()
    return a, find_clusters(a, route='scanpy', graph_key='neighbors', resolutions=[0.5],
                            cluster_method='leiden')


def test_scanpy_find_clusters_and_subclusters_share_matrices():
    from sctidy.clustering.subcluster import find_subclusters
    a, clustered = _clustered()
    _assert_shared(clustered, a)
    column = clustered.obs.columns[-1]
    base = clustered.copy()
    sub = find_subclusters(base, groupby=column, groups=[base.obs[column].iloc[0]],
                           resolutions=[0.3], route='scanpy', graph_key='neighbors')
    _assert_shared(sub, base)
    assert 'subcluster_scanpy_leiden_res_0_3' in sub.obs and 'subcluster_scanpy_leiden_res_0_3' not in base.obs


def test_find_subclusters_rejects_inplace_on_a_view():
    from sctidy.clustering.subcluster import find_subclusters
    _, clustered = _clustered()
    column = clustered.obs.columns[-1]
    view = clustered[:40]
    kwargs = dict(groupby=column, groups=[view.obs[column].iloc[0]], resolutions=[0.3],
                  route='scanpy', graph_key='neighbors')
    with pytest.raises(ValueError, match='view'):
        find_subclusters(view, inplace=True, **kwargs)
    assert find_subclusters(view, **kwargs).n_obs == 40


def _qc_ready():
    """_adata() with integer counts, a library column, QC columns and gene symbols."""
    from sctidy.qc.metrics import calculate_qc
    a = _adata()
    a.obs['library'] = ['L1'] * 30 + ['L2'] * 30
    for key in ('mt', 'ribo', 'hb'):
        a.var[f'qc_{key}'] = np.arange(a.n_vars) % 7 == len(key)
    return calculate_qc(a, source='layer:counts').copy()     # writable input


@pytest.mark.parametrize('name, step', [
    ('flag_sc_qc', lambda a: __import__('sctidy.qc.flags', fromlist=['x']).flag_sc_qc(
        a, method='mad', qc_columns=['nCount_RNA', 'nFeature_RNA'], batch_column=None)),
    ('run_scdblfinder', lambda a: __import__('sctidy.qc.doublets', fromlist=['x']).run_scdblfinder(
        a, source='layer:counts', library_column='library', n_features=20, n_components=3, min_cells=20)),
    ('run_scrublet', lambda a: __import__('sctidy.qc.doublets', fromlist=['x']).run_scrublet(
        a, source='layer:counts', library_column='library', n_prin_comps=3, min_cells=20)),
    ('score_cell_cycle', lambda a: __import__('sctidy.pp.cell_cycle', fromlist=['x']).score_cell_cycle(
        a, source='layer:dense', s_genes=['G0', 'G1', 'G2'], g2m_genes=['G3', 'G4', 'G5'], n_bins=3, n_ctrl=5)),
    ('add_ucell_score', lambda a: __import__('sctidy.pp.ucell_scoring', fromlist=['x']).add_ucell_score(
        a, signatures={'sig': ['G0', 'G1', 'G2']}, source='layer:counts', max_rank=20)),
])
def test_qc_doublet_and_scoring_writers_share_matrices(name, step):
    a = _qc_ready()
    before = a.copy()
    b = step(a)
    _assert_shared(b, a)
    pd.testing.assert_frame_equal(a.obs, before.obs)
    assert list(a.var.columns) == list(before.var.columns), name


def test_large_uns_arrays_are_shared_read_only_and_released_on_exposure():
    a = _adata()
    image = np.zeros((600, 600, 3), dtype=np.float32)          # 4.3 MB, like a spatial image
    a.uns['spatial'] = {'lib': {'images': {'hires': image}, 'small': np.arange(5.0)}}
    b = _shared_copy(a)
    shared = b.uns['spatial']['lib']['images']['hires']
    assert np.shares_memory(shared, image) and not shared.flags.writeable and image.flags.writeable
    small = b.uns['spatial']['lib']['small']
    assert not np.shares_memory(small, a.uns['spatial']['lib']['small']) and small.flags.writeable
    assert b.uns['spatial'] is not a.uns['spatial']
    with pytest.raises(ValueError, match='read-only'):
        shared[0, 0, 0] = 1.0
    # A user-held AnnData is not shared; an exposed result gets writable, unshared images.
    obj = sctidy_object(a)
    out = obj.mutate(flag=1)
    native = out.adata
    hires = native.uns['spatial']['lib']['images']['hires']
    assert hires.flags.writeable
    hires[0, 0, 0] = 5.0
    assert image[0, 0, 0] == 0.0
    inner = sctidy_object(a.copy())
    derived = inner.mutate(flag=1)
    assert np.shares_memory(derived._adata.uns['spatial']['lib']['images']['hires'],
                            inner._adata.uns['spatial']['lib']['images']['hires'])
    hires = derived.adata.uns['spatial']['lib']['images']['hires']   # still held by ``inner``
    assert hires.flags.writeable
    hires[0, 0, 0] = 7.0
    assert inner._adata.uns['spatial']['lib']['images']['hires'][0, 0, 0] == 0.0


def _barcoded():
    a = _adata()
    a.obs_names = [f'S1_AAAC-{i}' for i in range(a.n_obs)]
    a.obs['seurat_clusters'] = (np.arange(a.n_obs) % 2).astype(str)
    a.obs['cells'] = [[i] for i in range(a.n_obs)]          # object cells
    return a


@pytest.mark.parametrize('name, step', [
    ('set_idents', lambda o: o.set_idents('s')),
    ('set_default_source', lambda o: o.set_default_source('layer:counts')),
    ('set_workflow', lambda o: __import__('sctidy.workflows.samples_workflow', fromlist=['x']).set_workflow(
        o, 'seurat_default')),
    ('standardize_column_names', lambda o: __import__(
        'sctidy.core.column_names', fromlist=['x']).standardize_column_names(o)),
    ('rename_cells_to_barcode', lambda o: __import__(
        'sctidy.qc.sample_split', fromlist=['x']).rename_cells_to_barcode(o)),
])
def test_metadata_steps_share_matrices(name, step):
    from sctidy.core.history import get_history
    obj = sctidy_object(_barcoded())         # not held by this test: its matrices may be shared
    a = obj._adata
    before = a.copy()
    b = step(obj)
    _assert_shared(b, a)
    assert list(a.obs.columns) == list(before.obs.columns) and a.obs_names.equals(before.obs_names)
    assert b._adata.obs['cells'].iloc[0] == [0]
    if name.startswith('set_'):              # recorded steps
        assert get_history(b)['function'].iloc[-1].endswith(name)
    if name in ('set_idents', 'set_default_source'):    # object cells detached as with copy=True
        assert b._adata.obs['cells'].iloc[0] is not a.obs['cells'].iloc[0]
    # A write through the result's .adata (user code) unshares the slot and leaves the input.
    b.adata.X.data[0] = -1.0
    assert a.X.data[0] == before.X.data[0]
    # A user-held input is never aliased.
    held = _barcoded()
    c = step(sctidy_object(held))
    for slot, theirs in _matrices(held):
        assert not np.shares_memory(dict(_matrices(c._adata))[slot], theirs), (name, slot)


@pytest.mark.parametrize('edit', ['adata', 'uns'])
def test_owner_edit_of_a_large_uns_array_does_not_reach_a_derived_result(edit):
    # The owner's uns arrays are writable but shared with results; exposing them unshares them.
    a = _adata()
    a.uns['img'] = np.zeros((600, 600))                        # 2.9 MB, shared by _shared_copy
    owner = sctidy_object(a.copy())
    derived = owner.mutate(flag=1)
    assert np.shares_memory(derived._adata.uns['img'], owner._adata.uns['img'])
    uns = owner.adata.uns if edit == 'adata' else owner.uns
    uns['img'][0, 0] = 7.0
    assert derived._adata.uns['img'][0, 0] == 0.0
    # results derived after exposure copy the exposed arrays instead of sharing them
    later = owner.mutate(flag=2)
    assert not np.shares_memory(later._adata.uns['img'], owner._adata.uns['img'])


def test_assigning_uns_keeps_the_dropped_arrays_shared_and_marks_the_new_dict_user_held():
    # obj.uns = {...} replaces the dict: the arrays it drops are not copied first, and the new
    # dict (held by the user) is copied, not shared, by results derived later.
    a = _adata()
    a.uns['img'] = np.zeros((600, 600))
    owner = sctidy_object(a.copy())
    derived = owner.mutate(flag=1)
    old = owner._adata.uns
    shared = old['img']
    assert np.shares_memory(derived._adata.uns['img'], shared)
    owner.uns = {'img': np.ones((600, 600))}
    assert old['img'] is shared                           # not replaced by a throwaway copy
    later = owner.mutate(flag=2)
    assert not np.shares_memory(later._adata.uns['img'], owner._adata.uns['img'])
    owner._adata.uns['img'][0, 0] = 7.0
    assert later._adata.uns['img'][0, 0] == 1.0
