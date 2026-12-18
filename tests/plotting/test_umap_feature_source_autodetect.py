"""Automatic feature source detection for prepare_umap/plot_umap."""
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from sctidy.plotting.embedding_plotting import prepare_umap, plot_umap


def make_adata(*, registered=True, obs_extra=None):
    x = np.array([[1.0, 0.0], [2.0, 1.0], [0.0, 3.0], [4.0, 0.0]])
    obs = pd.DataFrame(
        {'cluster': pd.Categorical(['a', 'a', 'b', 'b']),
         'Meta_UCell': [0.2, 0.8, 0.1, 0.6],
         'Flag': [True, False, True, False]},
        index=[f'c{i}' for i in range(4)])
    if obs_extra:
        obs = obs.assign(**obs_extra)
    a = AnnData(x, obs=obs, var=pd.DataFrame(index=['GeneA', 'GeneB']))
    a.obsm['X_umap'] = np.array([[0., 0.], [1., 1.], [2., 0.], [3., 1.]])
    if registered:
        a.uns['sctidy'] = {'sources': {
            'layer:lognorm': {'kind': 'log1p_normalized'},
            'layer:counts': {'kind': 'counts'}},
            'defaults': {}}
        a.layers['lognorm'] = x.copy()
        a.layers['counts'] = x.copy()
    return a


def test_obs_numeric_feature_is_detected_without_registry():
    a = make_adata(registered=False)
    prepared = prepare_umap(a, features='Meta_UCell')
    assert prepared['continuous'] is True
    assert prepared['source'] == 'obs'
    assert prepared['color_name'] == 'Meta_UCell'
    np.testing.assert_array_equal(
        prepared['df'].sort_values('cell_id').ColorValue,
        [0.2, 0.8, 0.1, 0.6])


def test_obs_numeric_feature_is_detected_with_registered_gene_source():
    a = make_adata()
    prepared = prepare_umap(a, features='Meta_UCell')
    assert prepared['source'] == 'obs'
    np.testing.assert_allclose(
        prepared['df'].sort_values('cell_id').ColorValue,
        [0.2, 0.8, 0.1, 0.6])


def test_gene_feature_keeps_existing_registered_source():
    a = make_adata()
    prepared = prepare_umap(a, features='GeneB')
    assert prepared['source'] == 'layer:lognorm'
    np.testing.assert_array_equal(
        prepared['df'].sort_values('cell_id').ColorValue,
        [0.0, 1.0, 3.0, 0.0])


def test_explicit_source_still_wins_and_obs_errors_without_conversion():
    a = make_adata()
    prepared = prepare_umap(a, features='GeneA', source='layer:counts')
    assert prepared['source'] == 'layer:counts'
    np.testing.assert_array_equal(
        prepared['df'].sort_values('cell_id').ColorValue,
        [1.0, 2.0, 0.0, 4.0])
    with pytest.raises(ValueError):
        prepare_umap(a, features='Meta_UCell', source='layer:lognorm')


def test_name_present_in_gene_source_and_numeric_obs_uses_gene_and_warns():
    a = make_adata(obs_extra={'GeneA': [10.0, 20.0, 30.0, 40.0]})
    with pytest.warns(UserWarning, match="'GeneA'.*both.*source='obs'"):
        prepared = prepare_umap(a, features='GeneA')
    assert prepared['source'] == 'layer:lognorm'
    np.testing.assert_array_equal(
        prepared['df'].sort_values('cell_id').ColorValue,
        [1.0, 2.0, 0.0, 4.0])
    explicit = prepare_umap(a, features='GeneA', source='obs')
    assert explicit['source'] == 'obs'
    np.testing.assert_array_equal(
        explicit['df'].sort_values('cell_id').ColorValue,
        [10.0, 20.0, 30.0, 40.0])


def test_categorical_or_non_real_obs_feature_has_clear_error():
    a = make_adata(registered=False)
    with pytest.raises(ValueError, match='cell_type_column'):
        prepare_umap(a, features='cluster')
    with pytest.raises(ValueError, match='numeric non-boolean'):
        prepare_umap(a, features='Flag')
    a.obs['Complex'] = np.array([1 + 1j, 2 + 0j, 0j, 1j])
    with pytest.raises(ValueError, match='numeric non-boolean'):
        prepare_umap(a, features='Complex')
    with pytest.raises(ValueError, match='numeric non-boolean'):
        prepare_umap(a, features='Complex', source='obs')


def test_multiple_features_resolve_each_panel_independently():
    a = make_adata()
    prepared = prepare_umap(a, features=['GeneA', 'Meta_UCell'])
    panels = prepared['feature_panels']
    assert panels['GeneA']['source'] == 'layer:lognorm'
    assert panels['Meta_UCell']['source'] == 'obs'
    fig = plot_umap(prepared)
    fig.draw()


def test_explicit_source_applies_to_all_feature_panels():
    a = make_adata()
    panels = prepare_umap(a, features=['GeneA', 'GeneB'], source='X')['feature_panels']
    assert panels['GeneA']['source'] == panels['GeneB']['source'] == 'X'


def test_obs_feature_and_gene_feature_keep_invalid_value_handling():
    a = make_adata(obs_extra={'MetaNaN': [0.1, np.nan, 0.3, 0.4]})
    prepared = prepare_umap(a, features='MetaNaN')
    assert prepared['source'] == 'obs'
    assert prepared['n_invalid'] == 1
    assert prepared['df'].selected.sum() == 3


def test_missing_feature_with_no_source_registry_raises_source_error():
    a = make_adata(registered=False)
    with pytest.raises(ValueError, match='source=None'):
        prepare_umap(a, features='NotThere')
