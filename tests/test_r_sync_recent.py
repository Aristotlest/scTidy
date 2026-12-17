"""Regression tests for changes made during the recent R synchronization."""
import inspect
import numpy as np
import pandas as pd
import pytest


def test_umap_plot_and_facet_columns_are_independent():
    import matplotlib.pyplot as plt
    from tests.test_r_sync_overwrite import data
    from sctidy.plotting.embedding_plotting import prepare_umap, plot_umap
    a = data(); a.obs['split'] = ['A', 'B', 'C']
    prepared = prepare_umap(a, features=['g', 'MT-A'], source='X', split_by='split')
    plot = plot_umap(prepared, plot_n_columns=2, facet_n_columns=1, show_counts=False)
    fig = plot.draw()
    assert len(fig.axes) == 6
    fig.canvas.draw()
    positions = [ax.get_position() for ax in fig.axes]
    assert len({round(p.x0, 2) for p in positions}) == 2
    plt.close(fig)
    with pytest.raises(TypeError, match='n_columns'):
        plot_umap(prepared, n_columns=1)
    for bad in (0, True, 1.5):
        with pytest.raises(ValueError):
            plot_umap(prepared, facet_n_columns=bad)


def test_layout_public_names_no_old_aliases():
    from sctidy.qc.plotting import plot_qc_metrics
    from sctidy.trajectory.monocle_trajectory_plotting import plot_monocle3_trajectory
    for function in (plot_qc_metrics, plot_monocle3_trajectory):
        assert 'facet_n_columns' in inspect.signature(function).parameters
        assert 'n_columns' not in inspect.signature(function).parameters


def test_spatial_composition_columns_do_not_override_split_facets():
    import matplotlib.pyplot as plt
    from tests.test_r_sync_overwrite import data
    from sctidy.spatial.spatial_plots import prepare_spatial, plot_spatial
    a = data(); a.obsm['spatial'] = np.array([[0., 0.], [1., 1.], [2., 2.]])
    a.obs['split'] = ['A', 'B', 'C']
    prepared = prepare_spatial(a, coordinate_key='spatial',
        features='g', source='X', split_by='split')
    for columns in (1, 3):
        plot = plot_spatial(prepared, y_direction='up', plot_n_columns=columns)
        assert plot.facet._ncol is None
        fig = plot.draw(); fig.canvas.draw()
        assert len(fig.axes) == 3
        plt.close(fig)


def test_bulk_ucell_overwrite_is_validated_but_does_not_change_tables():
    from sctidy.pp.ucell_scoring import score_ucell_bulk
    expression = pd.DataFrame([[1., 3., 2.], [3., 1., 4.], [2., 2., 1.]],
                              index=['a', 'b', 'c'], columns=['s1', 's2', 's3'])
    meta = pd.DataFrame({'sample_id': ['s3', 's1', 's2'], 'groups_': ['B', 'A', 'A']})
    args = dict(signatures={'m': ['a']}, max_rank=3, sample_metadata=meta)
    a = score_ucell_bulk(expression, overwrite=False, **args)
    b = score_ucell_bulk(expression, overwrite=True, **args)
    for key in a:
        pd.testing.assert_frame_equal(a[key], b[key])
    scores = a['sample_scores']
    assert scores.groups_.tolist() == ['A', 'A', 'B']
    assert a['group_scores'].A.iloc[0] == scores.m_UCell.iloc[:2].mean()
    for bad in (None, pd.NA, 1, 'TRUE', [True, False]):
        with pytest.raises(TypeError, match='overwrite'):
            score_ucell_bulk(expression, overwrite=bad, **args)


def test_volcano_header_threshold_and_actual_counts():
    import matplotlib.pyplot as plt
    from sctidy.stats.bulk_limma import _expression_volcano
    frame = pd.DataFrame({'log_fc': [-2., 0., 3.], 'fdr': [.01, .8, .001],
                          'regulation': ['down', 'not_significant', 'up']})
    before = frame.copy(deep=True)
    # Current run_bulk_limma.R: simple +1/-1 contrast -> "A vs B" title, "A-high  (n = k)" legend.
    plot = _expression_volcano(frame, 'RA - OA', 'fdr', .05, 1., weights={'RA': 1., 'OA': -1.})
    assert plot.labels.title == 'RA vs OA'
    assert 'FoldChange ≥ 2' in plot.labels.subtitle
    scale = plot.scales.get_scales('color')
    assert list(scale.labels) == ['OA-high  (n = 1)', 'Not significant  (n = 1)', 'RA-high  (n = 1)']
    general = _expression_volcano(frame, '(RA + RB)/2 - OA', 'fdr', .05, 1.,
                                  weights={'RA': .5, 'RB': .5, 'OA': -1.})
    assert general.labels.title == '(RA + RB)/2 - OA'
    assert list(general.scales.get_scales('color').labels)[0] == 'Negative contrast  (n = 1)'
    plt.close(plot.draw())
    pd.testing.assert_frame_equal(frame, before)


@pytest.mark.parametrize('categorical', [False, True])
def test_cluster_annotation_unassigned_and_original(categorical):
    from tests.test_r_sync_overwrite import data
    from sctidy.annotation.manual_labels import annotate_clusters
    import anndata as ad
    a = ad.concat([data(), data()], index_unique='-')
    values = ['1', '', None, 'unassigned', '2', '1']
    a.obs['cluster'] = pd.Categorical(values) if categorical else values
    before = a.copy()
    out = annotate_clusters(a, 'cluster', {'1': 'one'})
    assert out.obs.cell_type.iloc[[0, 1, 3, 4, 5]].tolist() == ['one', '', 'unassigned', '2', 'one']
    assert pd.isna(out.obs.cell_type.iloc[2])
    out = annotate_clusters(a, 'cluster', {'1': 'one', 'unassigned': 'Unknown'}, unmatched_value='Other')
    assert out.obs.cell_type.tolist() == ['one', 'Unknown', 'Unknown', 'Unknown', 'Other', 'one']
    pd.testing.assert_frame_equal(a.obs, before.obs)
    with pytest.raises(ValueError, match='overwrite'):
        annotate_clusters(out, 'cluster', {'1': 'one'}, overwrite=False)
    for bad in (None, pd.NA, 1, 'TRUE', [True, False]):
        with pytest.raises(TypeError, match='overwrite'):
            annotate_clusters(a, 'cluster', {'1': 'one'}, overwrite=bad)
    a.obs['numeric'] = [1., 1., 2., 2., 3., 3.]
    out = annotate_clusters(a, 'numeric', {'1': 'one'})
    assert out.obs.cell_type.tolist() == ['one', 'one', '2', '2', '3', '3']
    assert annotate_clusters(a, 'numeric', {'1': 'one'}, inplace=True) is a


def test_anchor_reserved_class_name_rejected_before_computation(monkeypatch):
    from tests.test_r_sync_overwrite import data
    from sctidy.annotation import anchor_transfer as module
    a = data(); a.obs['label'] = ['max', 'T', 'T']
    def forbidden(*args, **kwargs):
        raise AssertionError('anchor computation must not run')
    monkeypatch.setattr(module, 'find_transfer_anchors', forbidden)
    with pytest.raises(ValueError, match='reserved'):
        module.run_seurat_label_transfer(a, 'label', data(), features=['g'],
            reference_source='X', query_source='X')


def test_native_anchor_wrapper_matches_existing_backend():
    from tests.annotation.test_sc_anchor_transfer import fixture, find
    from sctidy.annotation.anchor_transfer import transfer_anchor_labels, run_seurat_label_transfer
    a, b, labels = fixture(); a.obs['label'] = labels
    expected = transfer_anchor_labels(find(a, b), labels, k_weight=10)
    out = run_seurat_label_transfer(a, 'label', b, features=list(a.var_names),
        reference_source='X', query_source='X',
        n_pcs=6, k_anchor=4, k_score=9, k_weight=10, return_type='both')
    np.testing.assert_allclose(out['predictions']['Transfer_prediction_score_max'],
                               expected['predictions'].prediction_score)
    assert out['predictions']['Transfer_predicted_id'].tolist() == expected['predictions'].predicted_label.tolist()
    assert not len(b.obs.columns)
