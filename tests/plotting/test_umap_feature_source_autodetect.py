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


def test_missing_feature_with_registered_source_raises():
    a = make_adata()
    with pytest.raises(ValueError, match='not on the feature axis'):
        prepare_umap(a, features='NotThere')


def test_ambiguous_registered_sources_do_not_fall_back_to_same_named_obs():
    a = make_adata(obs_extra={'GeneA': [10.0, 20.0, 30.0, 40.0]})
    a.uns['sctidy']['sources']['layer:lognorm2'] = {'kind': 'log1p_normalized'}
    a.layers['lognorm2'] = a.layers['lognorm'].copy()
    with pytest.raises(ValueError, match='several sources'):
        prepare_umap(a, features='GeneA')
    # A feature on no candidate axis may still resolve to a numeric obs column.
    prepared = prepare_umap(a, features='Meta_UCell')
    assert prepared['source'] == 'obs'


def test_default_source_chooses_among_several_registered_sources():
    a = make_adata()
    a.uns['sctidy']['sources']['layer:lognorm2'] = {'kind': 'log1p_normalized'}
    a.layers['lognorm2'] = a.layers['lognorm'] * 10
    a.uns['sctidy']['defaults']['source'] = 'layer:lognorm2'
    prepared = prepare_umap(a, features='GeneA')
    assert prepared['source'] == 'layer:lognorm2'
    np.testing.assert_array_equal(
        prepared['df'].sort_values('cell_id').ColorValue,
        [10.0, 20.0, 0.0, 40.0])


def test_raw_feature_axis_is_used_when_raw_is_the_registered_source():
    a = make_adata()
    raw = AnnData(
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]),
        obs=a.obs.copy(),
        var=pd.DataFrame(index=['RawOnly', 'GeneB']))
    a.raw = raw
    a.uns['sctidy'] = {
        'sources': {'raw': {'kind': 'log1p_normalized'}},
        'defaults': {}}
    prepared = prepare_umap(a, features='RawOnly')
    assert prepared['source'] == 'raw'
    np.testing.assert_array_equal(
        prepared['df'].sort_values('cell_id').ColorValue,
        [1.0, 3.0, 5.0, 7.0])
    # A feature on adata.var_names but not on raw.var_names is not a raw feature.
    with pytest.raises(ValueError, match='not on the feature axis'):
        prepare_umap(a, features='GeneA')


def test_duplicate_obs_columns_do_not_break_gene_lookup_and_raise_for_obs():
    from sctidy.core._sources import resolve_feature_source
    a = make_adata()
    a.obs = pd.concat([
        a.obs,
        pd.Series([10.0, 20.0, 30.0, 40.0], index=a.obs.index, name='GeneA'),
        pd.Series([1.0, 2.0, 3.0, 4.0], index=a.obs.index, name='GeneA')], axis=1)
    assert resolve_feature_source(a, 'GeneA') == 'layer:lognorm'
    a.obs = pd.concat([
        a.obs.drop(columns=['GeneA']),
        pd.Series([1.0, 2.0, 3.0, 4.0], index=a.obs.index, name='Dup'),
        pd.Series([5.0, 6.0, 7.0, 8.0], index=a.obs.index, name='Dup')], axis=1)
    with pytest.raises(ValueError, match='duplicate'):
        resolve_feature_source(a, 'Dup')


def test_auto_and_explicit_obs_type_errors_share_message():
    a = make_adata(registered=False)
    with pytest.raises(ValueError) as auto:
        prepare_umap(a, features='Flag')
    with pytest.raises(ValueError) as explicit:
        prepare_umap(a, features='Flag', source='obs')
    assert str(auto.value) == str(explicit.value)
    assert 'numeric non-boolean real' in str(auto.value)


def test_no_registered_source_does_not_fall_back_to_same_named_obs_gene():
    a = make_adata(registered=False, obs_extra={'GeneA': [10.0, 20.0, 30.0, 40.0]})
    with pytest.raises(ValueError, match='source=None'):
        prepare_umap(a, features='GeneA')
    prepared = prepare_umap(a, features='GeneA', source='obs')
    assert prepared['source'] == 'obs'


def test_no_registered_source_raw_axis_feature_raises_instead_of_obs():
    a = make_adata(registered=False, obs_extra={'RawOnly': [1.0, 2.0, 3.0, 4.0]})
    a.raw = AnnData(
        np.array([[1.0], [2.0], [3.0], [4.0]]),
        obs=a.obs.copy(), var=pd.DataFrame(index=['RawOnly']))
    with pytest.raises(ValueError, match='source=None'):
        prepare_umap(a, features='RawOnly')


def test_bool_and_complex_errors_do_not_suggest_cell_type_column():
    a = make_adata(registered=False)
    a.obs['Complex'] = np.array([1 + 1j, 2 + 0j, 0j, 1j])
    for feature in ('Flag', 'Complex'):
        with pytest.raises(ValueError) as auto:
            prepare_umap(a, features=feature)
        assert 'numeric non-boolean real' in str(auto.value)
        assert 'cell_type_column' not in str(auto.value)
        with pytest.raises(ValueError) as explicit:
            prepare_umap(a, features=feature, source='obs')
        assert str(auto.value) == str(explicit.value)
    with pytest.raises(ValueError, match='cell_type_column'):
        prepare_umap(a, features='cluster')


def test_ambiguity_checks_the_candidates_named_in_the_error():
    a = make_adata()
    a.raw = AnnData(
        np.array([[1.0], [2.0], [3.0], [4.0]]),
        obs=a.obs.copy(), var=pd.DataFrame(index=['RawOnly']))
    a.uns['sctidy']['sources'] = {
        'X': {'kind': 'log1p_normalized'},
        'raw': {'kind': 'log1p_normalized'}}
    a.obs['RawOnly'] = [1.0, 2.0, 3.0, 4.0]
    with pytest.raises(ValueError, match='several sources'):
        prepare_umap(a, features='GeneA')
    with pytest.raises(ValueError, match='several sources'):
        prepare_umap(a, features='RawOnly')
    prepared = prepare_umap(a, features='Meta_UCell')
    assert prepared['source'] == 'obs'
