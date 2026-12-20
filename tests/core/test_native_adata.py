"""Native AnnData/Scanpy work through ``obj.adata`` and ``obj.native`` (sctidy.core._native).

``obj.adata`` from user code unshares read-only slots (zero-copy when no other object holds the
buffer, a copy otherwise), edits stay in the object and are recorded at the next scTidy step as an
``untracked_modification`` step; ``obj.native(f, ...)`` records the function and its parameters.
Synthetic data only.
"""
import gc

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.core import _native
from sctidy.core.history import get_history, methods_text, set_history_recording
from sctidy.core.tidy_object import sctidy_object

sc = pytest.importorskip('scanpy')


def _adata(n_obs=120, n_vars=40, seed=0):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(2, (n_obs, n_vars)).astype(np.float32)
    a = ad.AnnData(sparse.csr_matrix(counts),
                   obs=pd.DataFrame({'group': rng.choice(['a', 'b', 'c'], n_obs)},
                                    index=[f'c{i}' for i in range(n_obs)]),
                   var=pd.DataFrame(index=[f'G{i}' for i in range(n_vars)]))
    a.layers['counts'] = a.X.copy()
    return a


def _lognorm():
    """A result object whose matrices are read-only aliases of its input's."""
    return sctidy_object(_adata()).normalize_log1p(source='layer:counts', set_x=True)


def _functions(obj):
    return list(get_history(obj)['function'])


@pytest.mark.parametrize('levels,ordered', [(['B', 'A'], False), (['A', 'B'], True), (['A', 'B', 'C'], False)])
def test_native_categorical_metadata(levels, ordered):
    a = _adata(n_obs=2)
    a.obs['group'] = pd.Categorical(['A', 'B'])
    obj = sctidy_object(a)
    exposed = obj.adata
    assert not _functions(obj)
    exposed.obs['group'] = exposed.obs.group.cat.set_categories(levels, ordered=ordered)
    assert _functions(obj) == ['untracked_modification']


@pytest.mark.parametrize('field,value', [
    ('species', 'mouse'), ('defaults', {'idents': 'group'}),
    ('sources', {'X': {'kind': 'counts'}}), ('spatial', {'library_column': 'group'}),
])
def test_native_registry_changes_are_detected_once(field, value):
    a = _adata()
    a.uns['sctidy'] = {'species': 'human'}
    obj = sctidy_object(a)
    obj.adata.uns['sctidy'][field] = value
    assert _functions(obj) == ['untracked_modification']
    assert field in str(get_history(obj).iloc[0]['params']['changes'])
    out = obj.set_idents('group')
    assert _functions(out).count('untracked_modification') == 1
    assert _functions(obj) == ['untracked_modification']


def test_native_legacy_baseline_upgrades_without_false_positives():
    import json
    a = _adata()
    a.uns['sctidy'] = {'species': 'human'}
    old = _native.fingerprint(a)
    old['v'] = 2
    old.pop('registry', None)
    a.uns['sctidy'][_native.BASELINE] = json.dumps(old)
    obj = sctidy_object(a)
    exposed = obj.adata
    assert _functions(obj) == []
    exposed.uns['sctidy']['species'] = 'mouse'
    assert _functions(obj) == ['untracked_modification']


def test_registry_h5ad_keeps_baseline_across_string_array_conversion(tmp_path):
    a = _adata()
    a.uns['sctidy'] = {'import': {'recomputed_obs_columns': ['nCount_RNA', 'pct_mt']},
                       'species': 'human'}
    obj = sctidy_object(a)
    obj.adata
    obj.write_h5ad(tmp_path / 'registry.h5ad')
    back = sctidy_object(ad.read_h5ad(tmp_path / 'registry.h5ad'))
    assert not _functions(back)
    back.adata.uns['sctidy']['import']['recomputed_obs_columns'][0] = 'nFeature_RNA'
    assert _functions(back) == ['untracked_modification']


def test_legacy_categorical_baseline(tmp_path):
    import json
    a = _adata(n_obs=2)
    a.obs['group'] = pd.Categorical(['A', 'B'])
    old = _native.fingerprint(a)
    old['v'] = 1
    old['obs']['group'] = _native._adler(pd.util.hash_pandas_object(a.obs.group, index=False).to_numpy())
    a.uns['sctidy'] = {_native.BASELINE: json.dumps(old)}
    path = tmp_path / 'legacy.h5ad'
    a.write_h5ad(path)
    obj = sctidy_object(ad.read_h5ad(path))
    exposed = obj.adata
    assert not _functions(obj)
    exposed.obs['group'] = exposed.obs.group.cat.as_ordered()
    assert _functions(obj) == ['untracked_modification']


def _address(array):
    return array.__array_interface__['data'][0]


# ------------------------------------------------------------------- unsharing

def test_internal_access_keeps_sharing_and_external_access_makes_slots_writable():
    obj = _lognorm()
    assert not obj._adata.layers['counts'].data.flags.writeable
    get_history(obj)                                   # internal access: nothing changes
    assert not _native.is_exposed(obj._adata)
    a = obj.adata
    assert a is obj._adata and _native.is_exposed(a)
    for name in ('counts', 'lognorm'):
        assert a.layers[name].data.flags.writeable, name
    assert a.X.data.flags.writeable


def test_unshared_slot_is_made_writable_without_a_copy():
    upstream = sctidy_object(_adata())
    obj = upstream.normalize_log1p(source='layer:counts')
    before = _address(obj._adata.layers['counts'].data)
    del upstream
    gc.collect()
    obj.adata.layers['counts'].data[0] += 1            # no other holder: flipped in place
    assert _address(obj._adata.layers['counts'].data) == before


def test_slot_shared_with_another_object_is_copied_before_writing():
    upstream = sctidy_object(_adata())
    obj = upstream.normalize_log1p(source='layer:counts')
    original = upstream._adata.layers['counts'].data.copy()
    obj.adata.layers['counts'].data[:] = 0
    np.testing.assert_array_equal(upstream._adata.layers['counts'].data, original)
    assert not np.shares_memory(obj._adata.layers['counts'].data, upstream._adata.layers['counts'].data)
    # the upstream object's own buffer is held by obj's alias until the copy: exposing the upstream
    # object copies its buffer, so edits there never reach results made from it
    downstream = upstream.normalize_log1p(source='layer:counts')
    upstream.adata.layers['counts'].data[:] = -1
    np.testing.assert_array_equal(downstream._adata.layers['counts'].data, original)


def test_results_of_an_exposed_object_do_not_share_its_buffers():
    obj = _lognorm()
    a = obj.adata
    result = obj.run_pca(source='layer:lognorm', n_comps=5)
    assert not np.shares_memory(result._adata.layers['lognorm'].data, a.layers['lognorm'].data)
    a.layers['lognorm'].data[:] = 0                    # the user's handle cannot reach the result
    assert result._adata.layers['lognorm'].data.any()


# ----------------------------------------------------------- untracked edits

def test_native_edit_is_recorded_at_the_next_step_with_checked_scanpy_parameters():
    obj = _lognorm()
    a = obj.adata
    sc.pp.highly_variable_genes(a, n_top_genes=15)
    sc.pp.pca(a, n_comps=6)
    sc.pp.neighbors(a, n_neighbors=8, n_pcs=5)
    result = obj.set_idents('group')
    assert _functions(result)[-2:] == ['untracked_modification', 'sctidy_object.set_idents']
    step = get_history(result).iloc[-2]
    changes = step['params']['changes']
    assert "obsm['X_pca'] added" in changes and "obsp['connectivities'] added" in changes
    blocks = {b['function']: b for b in step['params']['scanpy']}
    assert blocks['scanpy.pp.pca']['status'] == 'consistent'
    assert 'mask_var' not in blocks['scanpy.pp.pca']['unverified']
    assert blocks['scanpy.pp.neighbors']['status'] == 'consistent'
    assert {'n_neighbors', 'n_pcs'}.isdisjoint(blocks['scanpy.pp.neighbors']['unverified'])
    assert blocks['scanpy.pp.highly_variable_genes']['status'] == 'consistent'
    text = methods_text(result)
    assert 'modified outside scTidy' in text
    assert 'scanpy.pp.neighbors with' in text and 'n_neighbors=8' in text
    assert 'consistent with the data' in text and 'SCANPY: large-scale' in text
    assert 'was installed when the change was detected' in text


def test_scanpy_parameters_that_contradict_the_data_are_reported():
    obj = _lognorm()
    a = obj.adata
    sc.pp.pca(a, n_comps=6)
    sc.pp.neighbors(a, n_neighbors=8)
    a.uns['neighbors']['params']['n_neighbors'] = 20   # inconsistent with the stored graph
    a.uns['log1p'] = {'base': 2.0}                      # a block whose value cannot be checked
    result = obj.set_idents('group')
    blocks = {b['function']: b for b in get_history(result).iloc[-2]['params']['scanpy']}
    assert blocks['scanpy.pp.neighbors']['status'] == 'inconsistent'
    assert blocks['scanpy.pp.log1p']['status'] == 'unverifiable'
    text = methods_text(result)
    assert 'inconsistent with the data' in text and 'n_neighbors=20 implies 19' in text
    assert 'could not be verified from the data' in text


def test_untracked_edit_without_scanpy_parameters_lists_the_changed_slots():
    obj = _lognorm()
    sc.pp.scale(obj.adata, max_value=10)               # Scanpy stores no parameters for scale
    obj.adata.obs['flag'] = True
    result = obj.set_idents('group')
    params = get_history(result).iloc[-2]['params']
    assert sorted(params['changes']) == sorted(['X changed', "var column 'mean' added",
                                                "var column 'std' added", "obs column 'flag' added"])
    assert params['scanpy'] == []


def test_history_views_show_a_pending_edit_without_writing_it():
    obj = _lognorm()
    obj.adata.obs['flag'] = 1
    stored = dict(obj._adata.uns['sctidy']['history'])
    assert _functions(obj)[-1] == 'untracked_modification'
    assert 'modified outside scTidy' in obj.methods_text()
    assert obj._adata.uns['sctidy']['history'] == stored


def test_inputs_of_a_non_inplace_call_stay_unchanged():
    obj = _lognorm()
    obj.adata.obs['flag'] = 1
    stored = obj._adata.uns['sctidy']
    first = obj.set_idents('group')
    assert obj._adata.uns['sctidy'] is stored          # the edit is stored in the result only
    assert _functions(first)[-2] == 'untracked_modification'
    second = obj.mutate(score=1.0)                     # another result of the same object has it too
    assert _functions(second)[-1] == 'untracked_modification'
    obj.mutate(score=2.0, inplace=True)                # inplace: stored once, baseline re-taken
    assert _functions(obj).count('untracked_modification') == 1


def test_view_access_takes_no_baseline():
    obj = sctidy_object(_adata()[:10], validate=False)
    assert obj.adata.is_view
    assert _native.BASELINE not in obj._adata.uns.get('sctidy', {})


def test_unchanged_object_records_nothing():
    obj = _lognorm()
    obj.adata.obs.head()                               # read only
    assert _functions(obj.set_idents('group')) == ['sctidy_object.normalize_log1p',
                                                   'sctidy_object.set_idents']


def test_scanpy_copy_rewrapped_in_a_new_object_is_detected():
    obj = _lognorm()
    rewrapped = sctidy_object(sc.pp.scale(obj.adata, copy=True))
    assert _functions(rewrapped.set_idents('group'))[-2] == 'untracked_modification'


@pytest.mark.parametrize('convert', [False, True])
def test_h5ad_converted_columns_keep_history(tmp_path, convert):
    a = _adata(n_obs=3)
    a.obs['unit'] = np.array([2**53, 2**53 + 1, None], dtype=object)
    a.obs['mixed'] = ['A', None, 'B']
    a.obs['repeat'] = ['y', 'y', 'z']
    obj = sctidy_object(a)
    original = obj.adata.uns['sctidy'][_native.BASELINE]
    path = tmp_path / 'converted.h5ad'
    with pytest.warns(UserWarning, match='unit'):
        obj.write_h5ad(path, convert_strings_to_categoricals=convert)
    assert obj.adata.uns['sctidy'][_native.BASELINE] == original
    assert not _functions(obj)
    back = sctidy_object(ad.read_h5ad(path))
    assert not _functions(back)
    back.adata.obs['mixed'] = back.adata.obs.mixed.cat.as_ordered()
    assert _functions(back) == ['untracked_modification']


def test_h5ad_round_trip_keeps_the_baseline_without_false_changes(tmp_path):
    obj = _lognorm()
    obj.adata.uns['note'] = {'values': [1, 2], 'name': 'x'}   # list -> array on h5ad
    obj = obj.set_idents('group')                       # records the edit; baseline is dropped
    obj.adata                                           # new baseline on the result
    obj.write_h5ad(tmp_path / 'o.h5ad')
    back = sctidy_object(ad.read_h5ad(tmp_path / 'o.h5ad'))
    assert _functions(back.set_idents('group'))[-1] == 'sctidy_object.set_idents'
    assert 'untracked_modification' not in _functions(back.set_idents('group'))[-2:]
    sc.pp.scale(back.adata)
    assert _functions(back.set_idents('group'))[-2] == 'untracked_modification'


def test_write_h5ad_records_a_pending_edit_first(tmp_path):
    obj = _lognorm()
    obj.adata.obs['flag'] = 1
    obj.write_h5ad(tmp_path / 'o.h5ad')
    back = ad.read_h5ad(tmp_path / 'o.h5ad')
    assert list(get_history(back)['function'])[-1] == 'untracked_modification'


def test_scTidy_changes_after_exposure_are_not_reported_as_native_edits():
    obj = _lognorm()
    obj.adata                                           # baseline taken, nothing edited
    obj.run_pca(source='layer:lognorm', n_comps=5, inplace=True)
    obj.mutate(score=1.0, inplace=True)
    obj.rename({'score': 'score2'}, inplace=True)
    obj.arrange('group', inplace=True)
    obj = obj.filter("group != 'c'").select('group', 'score2')
    obj = obj.set_idents('group')
    assert 'untracked_modification' not in _functions(obj)


def test_recording_disabled_takes_no_baseline():
    previous = set_history_recording(False)
    try:
        obj = _lognorm()
        obj.adata.obs['flag'] = 1
        assert _native.BASELINE not in obj._adata.uns.get('sctidy', {})
    finally:
        set_history_recording(previous)


def test_validate_does_not_count_the_baseline_as_a_registration():
    obj = sctidy_object(ad.AnnData(np.ones((3, 2), dtype=np.float32)))
    obj.adata
    assert obj.validate()['registered'] is False


# --------------------------------------------------------------------- native()

def test_native_records_name_parameters_and_defaults():
    obj = _lognorm()
    out = obj.native(sc.pp.scale, max_value=10)
    assert out is not obj and not np.array_equal(out._adata.X, obj._adata.X.toarray())
    step = get_history(out).iloc[-1]
    assert step['function'] == 'scanpy.pp.scale'
    assert step['params'] == {'max_value': 10}
    assert step['defaults']['zero_center'] is True and 'copy' in step['defaults']
    assert step['versions']['scanpy'] == sc.__version__
    text = methods_text(out)
    assert 'The function scanpy.pp.scale (Scanpy ' in text and 'with max_value=10' in text
    assert 'zero_center=True' in text and 'copy=' not in text
    assert 'SCANPY: large-scale' in text
    assert _native.BASELINE not in out._adata.uns['sctidy']


def test_native_accepts_functions_returning_an_anndata_and_inplace_calls():
    obj = _lognorm()
    out = obj.native(sc.pp.pca, n_comps=4, copy=True)
    assert out._adata.obsm['X_pca'].shape == (120, 4) and 'X_pca' not in obj._adata.obsm
    assert get_history(out).iloc[-1]['params'] == {'copy': True, 'n_comps': 4}
    same = out.native(sc.pp.neighbors, n_neighbors=6, inplace=True)
    assert same is out and 'connectivities' in out._adata.obsp
    out = out.set_idents('group')
    assert _functions(out)[-3:] == ['scanpy.pp.pca', 'scanpy.pp.neighbors', 'sctidy_object.set_idents']


def test_native_rejects_scTidy_functions_and_non_anndata_results():
    obj = _lognorm()
    from sctidy.core.single_cell import subset_by_ids
    with pytest.raises(ValueError, match='call scTidy functions directly'):
        obj.native(subset_by_ids, obs_ids=['c0'])
    with pytest.raises(TypeError, match='returned DataFrame'):
        obj.native(lambda a: a.obs)
    with pytest.raises(TypeError, match='inplace must be bool'):
        obj.native(sc.pp.scale, inplace=1)


def test_native_records_a_pending_edit_first():
    obj = _lognorm()
    obj.adata.obs['flag'] = 1
    out = obj.native(sc.pp.scale)
    assert _functions(out)[-2:] == ['untracked_modification', 'scanpy.pp.scale']


def test_public_name_resolves_scanpy_aliases():
    assert _native.public_name(sc.pp.scale) == 'scanpy.pp.scale'
    assert _native.public_name(sc.tl.umap) == 'scanpy.tl.umap'

    def mine(a):
        return a
    assert _native.public_name(mine).endswith('test_public_name_resolves_scanpy_aliases.<locals>.mine')


def test_metadata_properties_keep_matrices_shared_but_edits_are_recorded():
    obj = _lognorm()
    obj.obs['flag'] = 1                                 # forwarded metadata property
    assert not _native.is_exposed(obj._adata)
    assert not obj._adata.layers['counts'].data.flags.writeable
    assert _functions(obj.set_idents('group'))[-2] == 'untracked_modification'


@pytest.mark.parametrize('prop', ['meta', 'metadata', 'features'])
def test_metadata_properties_from_user_code_record_edits(prop):
    obj = _lognorm()
    frame = getattr(obj, prop)
    frame['edited'] = 1
    assert _functions(obj.set_idents('group'))[-2] == 'untracked_modification'


def test_native_on_a_view_works_on_a_copy():
    obj = sctidy_object(_adata()[:10], validate=False)
    out = obj.native(sc.pp.normalize_total, target_sum=10.0)
    assert not out.adata.is_view and out.n_obs == 10
    np.testing.assert_allclose(np.asarray(out.X.sum(axis=1)).ravel(), 10.0, rtol=1e-5)
