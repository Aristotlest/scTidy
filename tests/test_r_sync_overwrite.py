"""Synthetic overwrite contracts against the current R helper semantics."""
from copy import deepcopy
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

BAD = [None, pd.NA, np.nan, 1, 'TRUE', [True, False], np.bool_(True)]


def data():
    a = ad.AnnData(np.array([[1., 2., 3., 4.], [4., 3., 2., 1.], [2., 1., 4., 3.]]),
        obs=pd.DataFrame({'cluster': ['a', 'a', 'b'], 'State': [1, 1, 2],
                          'keep': ['x', 'y', 'z']}, index=['c1', 'c2', 'c3']),
        var=pd.DataFrame(index=['MT-A', 'HBA1', 'RPS1', 'g']))
    a.obsm['X_umap'] = np.full((3, 2), 9.)
    a.obsm['X_pca'] = np.full((3, 2), 8.)
    return a


def calls(tmp_path):
    from sctidy.pp.ucell_scoring import add_ucell_score
    from sctidy.annotation.manual_labels import annotate_cells_manual
    from sctidy.annotation.label_transfer import transfer_cell_labels
    from sctidy.trajectory.monocle2_differential import add_monocle2_custom_group
    from sctidy.trajectory.monocle3_trajectory import map_umap_to_monocle3
    from sctidy.qc.metrics import add_qc_metrics
    csv = tmp_path / 'umap.csv'
    pd.DataFrame({'cell_id': ['c3', 'c1', 'c2'], 'UMAP_1': [3, 1, 2],
                  'UMAP_2': [6, 4, 5]}).to_csv(csv, index=False)
    def transfer(a, **kw):
        sub = a[:1].copy(); sub.obs['fine'] = 'new'
        return transfer_cell_labels(a, sub, columns=['fine'], output_column='result',
                                    fallback_column='cluster', **kw)
    return [
        ('ucell', 'm_UCell', lambda a, **kw: add_ucell_score(a, signatures={'m': ['g']}, max_rank=4, **kw)),
        ('annotation', 'result', lambda a, **kw: annotate_cells_manual(a, groupby='cluster', mapping={'a': 'new'}, column='result', unmapped='original', **kw)),
        ('subcluster', 'result', transfer),
        ('custom_group', 'custom_group', lambda a, **kw: add_monocle2_custom_group(a, {'1': 'new'}, **kw)),
        ('umap', None, lambda a, **kw: map_umap_to_monocle3(a, csv, **kw)),
        ('qc', 'pct_rb', lambda a, **kw: add_qc_metrics(a, source='X', species='human', **kw)),
    ]


@pytest.mark.parametrize('index', range(6))
def test_result_overwrite_copy_and_strict_bool(tmp_path, index):
    name, column, call = calls(tmp_path)[index]
    a = data()
    if column:
        a.obs[column] = 'stale'
    before = a.copy()
    for bad in BAD:
        with pytest.raises((TypeError, ValueError), match='overwrite'):
            call(a, overwrite=bad, inplace=True)
        assert_frame_equal(a.obs, before.obs)
    with pytest.raises(ValueError):
        call(a, overwrite=False, inplace=True)
    assert_frame_equal(a.obs, before.obs)
    np.testing.assert_array_equal(a.obsm['X_umap'], before.obsm['X_umap'])
    out = call(a, overwrite=True)
    assert out is not a
    assert_frame_equal(a.obs, before.obs)
    unchanged = before.obs.columns.drop(column) if column else before.obs.columns
    assert_frame_equal(out.obs[unchanged], before.obs[unchanged])
    np.testing.assert_array_equal(a.X, before.X)
    np.testing.assert_array_equal(out.obsm['X_pca'], before.obsm['X_pca'])
    if column:
        assert not out.obs[column].eq('stale').any()
    else:
        np.testing.assert_array_equal(out.obsm['X_umap'][:, 0], [1, 2, 3])
    same = call(a, overwrite=True, inplace=True)
    assert getattr(same, 'adata', same) is a        # boundary-wrapped APIs return a wrapper of a


def test_qc_preserved_mitochondrial_and_patterns():
    from sctidy.qc.metrics import add_qc_metrics
    a = data(); a.obs['pct_mt'] = 87.
    out = add_qc_metrics(a, source='X', species='human', overwrite=False,
                                preserve_existing_mitochondrial=True)
    assert out.obs.pct_mt.eq(87).all()
    np.testing.assert_allclose(out.obs.pct_hb, [20, 30, 10])
    np.testing.assert_allclose(out.obs.pct_rb, [30, 20, 40])
    assert 'pct_hb' not in a.obs
    with pytest.raises(ValueError):
        add_qc_metrics(a, source='X', species='human', overwrite=False)


def test_custom_trajectory_dict_preserves_other_entries():
    from sctidy.trajectory.monocle2_differential import add_monocle2_custom_group
    tr = {'cds': data(), 'other': {'keep': [1]}}
    out = add_monocle2_custom_group(tr, {'1': 'A'})
    assert out['cds'].obs.custom_group.tolist() == ['A', 'A', '2']
    assert 'custom_group' not in tr['cds'].obs
    out['other']['keep'].append(2)
    assert tr['other']['keep'] == [1]


def test_rctd_exact_owned_fields_and_copy(monkeypatch):
    from tests.spatial.test_spatial_deconvolution import fixture, run
    from sctidy.spatial import deconvolution as module
    r, a = fixture()
    prefix = 'R.+_'
    for c in ['first_type', 'second_weight', 'weight_A']:
        a.obs[prefix + c] = 99
    for c in ['notes', 'weight_absent']:
        a.obs[prefix + c] = 'keep'
    a.obs['Rxxx_first_type'] = 'keep'
    before = a.obs.copy(deep=True)
    original = module.fit
    def fail(*args, **kwargs):
        pytest.fail('Protected collisions must precede fitting')
    monkeypatch.setattr(module, 'fit', fail)
    for bad in BAD:
        with pytest.raises(TypeError, match='overwrite'):
            run(r, a, metadata_prefix=prefix, return_type='spatial', overwrite=bad)
    with pytest.raises(ValueError, match='already exists'):
        run(r, a, metadata_prefix=prefix, return_type='spatial', overwrite=False, inplace=True)
    assert_frame_equal(a.obs, before)
    monkeypatch.setattr(module, 'fit', original)
    out = run(r, a, metadata_prefix=prefix, return_type='spatial', overwrite=True)
    assert prefix + 'first_type' not in out.obs and prefix + 'second_weight' not in out.obs
    assert out.obs[prefix + 'notes'].eq('keep').all()
    assert out.obs[prefix + 'weight_absent'].eq('keep').all()
    assert out.obs.Rxxx_first_type.eq('keep').all()
    assert out.obs[prefix + 'weight_A'].between(0, 1).all()
    assert_frame_equal(a.obs, before)


def test_label_transfer_cleanup_rejection_and_raw_output(monkeypatch):
    from sctidy.annotation import anchor_transfer as module
    a = data(); a.obs['label'] = ['A', 'B', 'C']
    b = data(); prefix = 'T.+_'
    for c in ['predicted_id', 'prediction_score_old', 'predicted_label', 'prediction_rejected']:
        b.obs[prefix + c] = 'stale'
    b.obs[prefix + 'notes'] = 'keep'
    b.obs[prefix + 'predicted_id_notes'] = 'keep'
    b.obs['Txxx_prediction_score_old'] = 'keep'
    before = b.obs.copy(deep=True)
    def fail(*args, **kwargs):
        pytest.fail('Protected collisions must precede anchors')
    monkeypatch.setattr(module, 'find_transfer_anchors', fail)
    args = dict(features=list(a.var_names), reference_source='X', query_source='X',
                expression_scale='LogNormalize', metadata_prefix=prefix)
    for bad in BAD:
        with pytest.raises(TypeError, match='overwrite'):
            module.run_seurat_label_transfer(a, 'label', b, overwrite=bad, **args)
    with pytest.raises(ValueError, match='already exists'):
        module.run_seurat_label_transfer(a, 'label', b, overwrite=False, inplace=True, **args)
    assert_frame_equal(b.obs, before)
    scores = pd.DataFrame([[.75, .25, 0], [.6, .39, .01], [np.nan, .1, .1]],
                          index=b.obs_names, columns=['A', 'B', 'C'])
    pred = pd.DataFrame({'predicted_label': ['A'] * 3, 'prediction_score': [.75, .6, .8]}, index=b.obs_names)
    monkeypatch.setattr(module, 'find_transfer_anchors', lambda *a, **kw: {})
    monkeypatch.setattr(module, 'transfer_anchor_labels', lambda *a, **kw: {'predictions': pred, 'class_scores': scores})
    out = module.run_seurat_label_transfer(a, 'label', b, return_type='both',
        min_prediction_score=.75, min_score_margin=.5, overwrite=True, **args)
    assert out['predictions'][prefix + 'prediction_rejected'].tolist() == [False, True, True]
    assert out['query'].obs[prefix + 'predicted_label'].tolist() == ['A', 'Unassigned', 'Unassigned']
    assert_frame_equal(b.obs, before)
    clean = module.run_seurat_label_transfer(a, 'label', b, **args)
    for c in ['prediction_score_old', 'predicted_label', 'prediction_rejected']:
        assert prefix + c not in clean.obs
    for c in [prefix + 'notes', prefix + 'predicted_id_notes', 'Txxx_prediction_score_old']:
        assert clean.obs[c].eq('keep').all()
    raw = module.run_seurat_label_transfer(a, 'label', b, overwrite=False, return_type='predictions', **args)
    assert isinstance(raw, pd.DataFrame)
    assert_frame_equal(b.obs, before)
    assert module.run_seurat_label_transfer(a, 'label', b, inplace=True, **args).adata is b
    assert prefix + 'prediction_score_old' not in b.obs


def test_split_r_entry_has_no_overwrite_result_target():
    from sctidy.qc.sample_split import split_by_sample
    a = data(); before = a.obs.copy(deep=True)
    with pytest.warns(UserWarning):
        children = split_by_sample(a, sample_column='cluster')
    children[0].obs['keep'] = 'changed'
    assert_frame_equal(a.obs, before)
