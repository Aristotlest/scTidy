"""Unit tests for sctidy.plotting.palettes.get_colors (no R required)."""
import re
import warnings

import numpy as np
import pandas as pd
import pytest
import anndata as ad

from sctidy.plotting.palettes import get_colors, sctidy_palette
from sctidy.plotting.embedding_plotting import prepare_umap
from sctidy.core.tidy_object import sctidy_object

HEX = re.compile(r'^#[0-9A-F]{6}$')


def _adata(obs):
    n = len(next(iter(obs.values())))
    frame = pd.DataFrame(obs)
    adata = ad.AnnData(X=np.zeros((n, 3), dtype=np.float64), obs=frame)
    adata.obs_names = [f'cell{i}' for i in range(n)]
    adata.var_names = ['g0', 'g1', 'g2']
    adata.obsm['X_umap'] = np.linspace(0, 1, n * 2).reshape(n, 2)
    return adata


def _string_adata():
    return _adata({'celltype': ['B', 'A', 'C', 'A', 'B', None]})


def test_default_hue_mapping_and_order():
    adata = _string_adata()
    colors = get_colors(adata, 'celltype')
    assert isinstance(colors, dict) and not isinstance(colors, pd.Series)
    # str_sort(numeric=TRUE) order over observed non-missing labels.
    assert list(colors) == ['A', 'B', 'C']
    assert list(colors.values()) == sctidy_palette(3, 'hue')
    assert all(HEX.match(c) for c in colors.values())


def test_explicit_topic_regulatory_palette_and_expansion():
    adata = _adata({'celltype': [f'g{i}' for i in range(18)]})
    colors = get_colors(adata, 'celltype', palette='topic_regulatory')
    assert list(colors.values()) == sctidy_palette(18, 'topic_regulatory')
    assert len(set(colors.values())) == 18


def test_palette_set1_and_over_limit():
    adata = _string_adata()
    colors = get_colors(adata, 'celltype', palette='Set1')
    assert list(colors.values()) == sctidy_palette(3, 'Set1')
    big = _adata({'ct': [f'c{i}' for i in range(12)]})
    with pytest.raises(ValueError):
        get_colors(big, 'ct', palette='Set1')


def test_rev_reverses_palette_not_keys():
    adata = _string_adata()
    forward = get_colors(adata, 'celltype')
    reversed_ = get_colors(adata, 'celltype', rev=True)
    assert list(reversed_) == list(forward)                       # keys keep category order
    assert list(reversed_.values()) == list(forward.values())[::-1]


def test_ordered_categorical_uses_category_order():
    adata = _adata({'ord': pd.Categorical(['low', 'high', 'mid', 'high', 'low', 'mid'],
                                           categories=['low', 'mid', 'high'], ordered=True)})
    assert list(get_colors(adata, 'ord')) == ['low', 'mid', 'high']


def test_ordered_categorical_drops_unobserved_categories():
    adata = _adata({'ord': pd.Categorical(['low', 'high', 'low'],
                                           categories=['low', 'mid', 'high'], ordered=True)})
    assert list(get_colors(adata, 'ord')) == ['low', 'high']       # 'mid' not observed


def test_string_order_matches_plot_umap_numeric_sort():
    adata = _adata({'ct': ['cluster2', 'cluster10', 'cluster1', 'cluster2', 'cluster10', 'cluster1']})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        prepared = prepare_umap(adata, cell_type_column='ct')
        plot_levels = list(prepared['df']['ColorValue'].cat.categories)
    assert list(get_colors(adata, 'ct')) == plot_levels == ['cluster1', 'cluster2', 'cluster10']


def test_missing_values_skipped():
    adata = _adata({'ct': ['A', None, 'B', np.nan, 'A']})
    colors = get_colors(adata, 'ct')
    assert list(colors) == ['A', 'B']


def test_levels_fixed_mapping_over_subset():
    adata = _string_adata()
    full = get_colors(adata, 'celltype', levels=['A', 'B', 'C'])
    subset = adata[adata.obs['celltype'].isin(['A', 'B'])].copy()
    # Fixed mapping is independent of which labels the data holds.
    assert get_colors(subset, 'celltype', levels=['A', 'B', 'C']) == full
    assert len(get_colors(subset, 'celltype', levels=['A', 'B', 'C'])) == 3


def test_levels_missing_labels_still_mapped():
    adata = _string_adata()
    colors = get_colors(adata, 'celltype', levels=['A', 'B', 'C', 'D'])
    assert list(colors) == ['A', 'B', 'C', 'D']                    # 'D' absent from data, still coloured


@pytest.mark.parametrize('bad', [['A', 'A'], ['A', ''], ['A', None, 'B'], [], ['A', 1]])
def test_levels_illegal(bad):
    adata = _string_adata()
    with pytest.raises(ValueError):
        get_colors(adata, 'celltype', levels=bad)


def test_observed_label_not_in_levels_raises():
    adata = _string_adata()
    with pytest.raises(ValueError, match='observed labels missing from levels'):
        get_colors(adata, 'celltype', levels=['A', 'B'])


def test_numeric_column_rejected():
    adata = _adata({'num': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    with pytest.raises(TypeError):
        get_colors(adata, 'num')
    with pytest.raises(TypeError):                                 # even with levels given
        get_colors(adata, 'num', levels=['1.0', '2.0'])


def test_boolean_column_accepted():
    adata = _adata({'flag': pd.array([True, False, True, False, True, None], dtype='boolean')})
    colors = get_colors(adata, 'flag')
    assert set(colors) == {'True', 'False'}


def test_sctidy_object_and_anndata_agree():
    adata = _string_adata()
    obj = sctidy_object(adata, copy=True)
    assert obj.get_colors('celltype') == get_colors(adata, 'celltype')
    assert obj.get_colors('celltype', palette='Set1', rev=True) == \
        get_colors(adata, 'celltype', palette='Set1', rev=True)


def test_rejects_non_anndata_and_unknown_column():
    with pytest.raises(TypeError):
        get_colors(pd.DataFrame({'celltype': ['A', 'B']}), 'celltype')
    with pytest.raises(ValueError):
        get_colors(_string_adata(), 'not_a_column')


def test_result_usable_as_color_values_for_plot_umap():
    adata = _string_adata()
    colors = get_colors(adata, 'celltype', palette='Set1')
    plotnine = pytest.importorskip('plotnine')
    from sctidy.plotting.embedding_plotting import plot_umap
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        prepared = prepare_umap(adata, cell_type_column='celltype', filter_unassigned=True)
        figure = plot_umap(prepared, color_values=colors)
    assert isinstance(figure, plotnine.ggplot)
