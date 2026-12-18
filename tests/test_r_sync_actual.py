"""Synthetic R synchronization contracts; no R execution or scientific data."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sctidy.qc.sample_split import split_by_sample
from sctidy.annotation.label_transfer import transfer_cell_labels
from sctidy.plotting.embedding_plotting import prepare_umap, plot_umap


def data():
    a = ad.AnnData(np.array([[1., 2.], [3., 4.], [5., 6.]]),
        obs=pd.DataFrame({'sample': ['s', 's', 't'],
            'parent': pd.Categorical(['A', None, 'B'], categories=['A', 'B', 'unused'])},
            index=['c0', 'c1', 'c2']), var=pd.DataFrame(index=['g0', 'g1']))
    a.obsm['X_umap'] = np.array([[0., 0.], [1., 2.], [3., 4.]])
    return a


def test_split_metadata_subset_copy_and_errors():
    a = data(); before = a.obs.copy()
    with pytest.warns(UserWarning):
        children = split_by_sample(a, sample_column='sample', keep_metadata_columns=['parent'])
    assert list(children[0].obs) == ['sample', 'parent']
    assert children[0].obs.parent.cat.categories.tolist() == ['A', 'B', 'unused']
    children[0].X[0, 0] = 99
    assert a.X[0, 0] == 1
    assert_frame_equal(a.obs, before)
    for columns in (['missing'], 'parent', ['parent', 'parent']):
        with pytest.raises(ValueError):
            split_by_sample(a, sample_column='sample', keep_metadata_columns=columns)


def test_subcluster_fallback_categories_overwrite_and_inplace():
    a = data(); b = a[[0]].copy(); b.obs['fine'] = ['new']
    out = transfer_cell_labels(a, b, columns=['fine'], output_column='mapped', fallback_column='parent')
    assert out.obs.mapped.iloc[0] == 'new' and pd.isna(out.obs.mapped.iloc[1])
    assert out.obs.mapped.iloc[2] == 'B'
    assert out.obs.mapped.cat.categories.tolist() == ['A', 'B', 'unused', 'new']
    assert 'mapped' not in a.obs
    a.obs['mapped'] = 'old'; before = a.obs.copy()
    with pytest.raises(ValueError):
        transfer_cell_labels(a, b, columns=['fine'], output_column='mapped', fallback_column='parent', overwrite=False, inplace=True)
    assert_frame_equal(a.obs, before)
    assert transfer_cell_labels(a, b, columns=['fine'], output_column='mapped', fallback_column='parent', overwrite=True, inplace=True) is a
    b.obs_names = ['outside']
    out = transfer_cell_labels(a, b, columns=['fine'], output_column='other', fallback_column='parent', source_only='ignore')
    assert out.obs.other.equals(out.obs.parent)


def test_manual_original_preserves_na():
    from sctidy.annotation.manual_labels import annotate_cells_manual
    a = data()
    out = annotate_cells_manual(a, groupby='parent', mapping={'A': 'new'},
                                column='mapped', unmapped='keep')
    assert out.obs.mapped.iloc[0] == 'new'
    assert pd.isna(out.obs.mapped.iloc[1]) and out.obs.mapped.iloc[2] == 'B'
    assert 'mapped' not in a.obs


def test_rctd_metadata_copy_and_collision():
    from tests.spatial.test_spatial_deconvolution import fixture, run
    r, a = fixture()
    result = run(r, a, return_type='both')
    assert set(result) == {'spatial', 'rctd'}
    assert 'RCTD_weight_A' in result['spatial'].obs and 'RCTD_cell_type' not in a.obs
    with pytest.raises(ValueError, match='metadata already exists'):
        run(r, result['spatial'], return_type='spatial', overwrite=False)
    assert run(r, a, return_type='spatial', inplace=True).adata is a


def test_embedding_layout_draw_agg():
    import matplotlib.pyplot as plt
    a = data()
    prepared = prepare_umap(a, features=['g0', 'g1'], source='X')
    p = plot_umap(prepared, plot_n_columns=2, show_counts=False)
    figure = p.draw()
    assert len(figure.axes) == 2
    plt.close(figure)
    with pytest.raises(ValueError):
        plot_umap(prepared, plot_n_columns=0)
