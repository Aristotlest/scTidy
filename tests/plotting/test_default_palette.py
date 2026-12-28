"""Global default categorical palette (``set_default_palette`` and friends).

Covers the ContextVar-backed configuration API, the priority rule (an explicit
``color_values``/``palette``/``cols`` argument wins), ``palette_context``
restoration (including on exceptions), invalid names, unchanged continuous
gradients and the shared level -> colour mapping across included plots.
"""
import contextvars

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from sctidy.plotting import palettes as palette_module
from sctidy.plotting.embedding_plotting import plot_umap as plot_umap_figure, prepare_umap
from sctidy.plotting.palettes import (category_colors, get_default_palette, palette_context,
                                      palettes, reset_default_palette, resolve_categorical_palette,
                                      sctidy_palette, set_default_palette)
from sctidy.plotting.visualization import plot_embedding, plot_feature
from sctidy.stats.composition_plotting import (plot_cell_type_percentage,
                                               prepare_cell_type_percentage)


@pytest.fixture(autouse=True)
def _reset():
    """Every test starts and ends from the documented default."""
    reset_default_palette()
    yield
    reset_default_palette()
    plt.close('all')


def _adata():
    obs = pd.DataFrame({'celltype': pd.Categorical(['B', 'T', 'B', 'NK', 'T', 'B'],
                                                   categories=['B', 'T', 'NK']),
                        'sample': ['s1', 's1', 's2', 's2', 's1', 's2'],
                        'score': [0., 1., 2., 3., 4., 5.]},
                       index=[f'c{i}' for i in range(6)])
    a = AnnData(np.arange(6, dtype=float)[:, None], obs=obs,
                var=pd.DataFrame(index=['gene']))
    a.obsm['X_umap'] = np.arange(12, dtype=float).reshape(6, 2)
    return a


def _umap_colors(a=None, **kwargs):
    """Level -> colour mapping of the drawn categorical UMAP scale."""
    prepared = prepare_umap(_adata() if a is None else a, cell_type_column='celltype')
    figure = plot_umap_figure(prepared, show=False, **kwargs)
    scale = figure.scales.get_scales('color')
    levels = list(figure.data.ColorValue.cat.categories)
    return levels, list(scale.map(levels))


def _composition_colors(**kwargs):
    meta = _adata().obs[['sample', 'celltype']].copy()
    prepared = prepare_cell_type_percentage(meta, groupby='sample', cell_type_column='celltype')
    figure = plot_cell_type_percentage(prepared, **kwargs)
    scale = figure.scales.get_scales('fill')
    levels = list(prepared['cell_type_levels'])
    return levels, [matplotlib.colors.to_hex(c, keep_alpha=False).upper()
                    for c in scale.map(levels)]


def test_default_palette_is_hue_and_umap_default_matches():
    assert get_default_palette() == 'hue'
    assert resolve_categorical_palette(4) == sctidy_palette(4, 'hue')
    assert category_colors(['a', 'b']) == dict(zip(['a', 'b'], sctidy_palette(2, 'hue')))
    levels, colors = _umap_colors()
    assert colors == sctidy_palette(len(levels), 'hue')
    _, fill = _composition_colors()
    assert fill == sctidy_palette(3, 'hue')
    face = _embedding_facecolors(_adata())
    expected = category_colors(['B', 'T', 'NK'], 'hue')
    cells = ['B', 'T', 'B', 'NK', 'T', 'B']
    np.testing.assert_allclose(face, [matplotlib.colors.to_rgba(expected[c])[:3] for c in cells],
                               atol=1e-3)


def _embedding_facecolors(a, **kwargs):
    """Per-cell RGB of the drawn embedding point layer in obs order."""
    plot = plot_embedding(a, color='celltype', show=False, **kwargs)
    drawn = plot.draw(show=False)
    ax, = drawn.axes
    return ax.collections[0].get_facecolor()[:, :3]


def test_set_default_palette_changes_included_plots():
    set_default_palette('Set2')
    assert get_default_palette() == 'Set2'
    expected = sctidy_palette(8, 'Set2')

    levels, colors = _umap_colors()
    assert colors == expected[:len(levels)]

    comp_levels, comp_colors = _composition_colors()
    assert comp_levels == ['B', 'T', 'NK']          # categorical level order is unchanged
    assert comp_colors == expected[:len(comp_levels)]


def test_alias_and_namespaced_names_are_accepted():
    for name in ('ggplot', 'hue', 'Set1', 'viridis', 'brewer:Set2', 'tab10', 'Dark 3',
                 'npg', 'nature', 'aaas', 'science', 'cell', 'lancet', 'nejm', 'jama', 'bmj',
                 'jco', 'd3', 'nrc', 'ucscgb', 'igv', 'cosmic', 'uchicago', 'material',
                 'style:npg', 'topic', 'topic_regulatory'):
        set_default_palette(name)
        assert get_default_palette() == name
        assert resolve_categorical_palette(3) == sctidy_palette(3, name)


def test_new_styles_are_usable_and_aliases_match():
    for name in ('npg', 'nature', 'nrc', 'aaas', 'science', 'cell', 'lancet', 'nejm', 'jama',
                 'bmj', 'jco', 'd3', 'ucscgb', 'igv', 'cosmic', 'uchicago', 'material'):
        set_default_palette(name)
        colors = resolve_categorical_palette(3)
        assert len(colors) == 3 and all(len(c) == 7 and c.startswith('#') for c in colors)
    assert sctidy_palette(4, 'nature') == sctidy_palette(4, 'npg')
    assert sctidy_palette(4, 'science') == sctidy_palette(4, 'aaas')
    assert sctidy_palette(4, 'style:npg') == sctidy_palette(4, 'npg')
    assert sctidy_palette(4, 'style:lancet') == sctidy_palette(4, 'lancet')
    # Fixed-size styles reject more categories than they hold.
    set_default_palette('jama')
    with pytest.raises(ValueError, match='at most 7'):
        resolve_categorical_palette(8)
    with pytest.raises(ValueError):
        set_default_palette('not-a-style')


def test_topic_regulatory_values_survive_the_default_change():
    set_default_palette('topic_regulatory')
    assert resolve_categorical_palette(4) == sctidy_palette(4, 'topic_regulatory')
    assert sctidy_palette(4, 'topic') == sctidy_palette(4, 'topic_regulatory')
    assert sctidy_palette(3, 'topic_regulatory') == ['#1B5E98', '#4BA6AA', '#A4783F']


def test_reverse_flag_reverses_default_only():
    set_default_palette('Set2', reverse=True)
    assert resolve_categorical_palette(3) == sctidy_palette(3, 'Set2')[::-1]
    levels, colors = _umap_colors()
    assert colors == sctidy_palette(len(levels), 'Set2')[::-1]


def test_explicit_arguments_override_the_global_default():
    set_default_palette('Set2')
    set2 = sctidy_palette(8, 'Set2')
    # plot_umap: an explicit color_values mapping fills the gaps with the global default.
    levels, colors = _umap_colors(color_values={'T': '#123456'})
    mapping = dict(zip(levels, set2[:len(levels)]))
    mapping['T'] = '#123456'
    assert colors == [mapping[x] for x in levels]
    # An explicit sequence replaces every colour.
    _, seq = _umap_colors(color_values=['#111111', '#222222', '#333333'])
    assert seq == ['#111111', '#222222', '#333333']
    # plot_cell_type_percentage: the same priority rule for color_values.
    _, fill = _composition_colors(color_values={'B': '#abcdef'})
    assert fill[0] == '#ABCDEF' and fill[1:] == set2[1:len(fill)]
    # plot_embedding: an explicit palette dict wins and must match the observed labels.
    prepared = _adata()
    face = _embedding_facecolors(
        prepared, palette={'B': '#111111', 'T': '#222222', 'NK': '#333333'})
    cells = ['B', 'T', 'B', 'NK', 'T', 'B']
    custom = {'B': '#111111', 'T': '#222222', 'NK': '#333333'}
    np.testing.assert_allclose(face, [matplotlib.colors.to_rgba(custom[c])[:3] for c in cells],
                               atol=1e-3)
    # resolve_categorical_palette / category_colors take an explicit palette or sequence.
    assert resolve_categorical_palette(2, 'Set1') == sctidy_palette(2, 'Set1')
    assert resolve_categorical_palette(2, ['#aaaaaa', '#bbbbbb']) == ['#aaaaaa', '#bbbbbb']
    assert category_colors(['b'], ['#aaaaaa']) == {'b': '#aaaaaa'}


def test_palette_context_restores_on_exit_and_error():
    set_default_palette('Set1')
    with palette_context('Set2', reverse=True):
        assert get_default_palette() == 'Set2'
        assert resolve_categorical_palette(2) == sctidy_palette(2, 'Set2')[::-1]
    assert get_default_palette() == 'Set1'
    assert resolve_categorical_palette(2) == sctidy_palette(2, 'Set1')
    with pytest.raises(RuntimeError):
        with palette_context('Dark 3'):
            assert get_default_palette() == 'Dark 3'
            raise RuntimeError('boom')
    assert get_default_palette() == 'Set1'
    # Nested contexts restore the outer value in order.
    with palette_context('Set3'):
        with palette_context('Set2'):
            assert get_default_palette() == 'Set2'
        assert get_default_palette() == 'Set3'
    assert get_default_palette() == 'Set1'


def test_invalid_names_and_reverse_raise():
    for bad in ('not-a-palette', '', 'Set99', 'hcl:no such palette'):
        with pytest.raises(ValueError):
            set_default_palette(bad)
        with pytest.raises(ValueError):
            with palette_context(bad):
                pass
    assert get_default_palette() == 'hue'     # failed calls change nothing
    for bad in ('yes', 1, None):
        with pytest.raises(TypeError):
            set_default_palette('Set2', reverse=bad)
        with pytest.raises(TypeError):
            with palette_context('Set2', reverse=bad):
                pass
    with pytest.raises(TypeError):
        set_default_palette(None)
    # Every name list entry is accepted.
    for name in palettes():
        set_default_palette(name)
        assert get_default_palette() == name
    reset_default_palette()


def test_reset_default_palette():
    set_default_palette('Set2', reverse=True)
    reset_default_palette()
    assert get_default_palette() == 'hue'
    assert resolve_categorical_palette(2) == sctidy_palette(2, 'hue')


def test_contextvar_isolation_between_contexts():
    """A copy_context() does not see later sets, and threads start from the default."""
    import threading

    set_default_palette('Set1')
    copied = contextvars.copy_context()
    set_default_palette('Set2')
    assert copied.run(get_default_palette) == 'Set1'
    assert get_default_palette() == 'Set2'

    seen = {}

    def worker():
        seen['start'] = get_default_palette()
        set_default_palette('Set3')
        seen['after'] = get_default_palette()

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    assert seen == {'start': 'hue', 'after': 'Set3'}
    assert get_default_palette() == 'Set2'


def test_continuous_colours_are_not_affected():
    a = _adata()

    def feature_colours():
        plot = plot_feature(a, feature='gene', source='X', show=False)
        ax, = plot.draw(show=False).axes
        rgba = np.asarray(ax.collections[0].get_facecolor(), dtype=float)
        return rgba

    set_default_palette('Set2')
    before = feature_colours()
    set_default_palette('Dark 3', reverse=True)
    after = feature_colours()
    np.testing.assert_allclose(before, after)
    assert not np.allclose(before[:, 0], before[:, 2])      # viridis-like gradient, not categorical
    # plot_umap feature colouring is continuous too: the global categorical default does not
    # change its gradient.
    prepared = prepare_umap(a, features='gene', source='X')
    gradients = []
    for name in ('Set2', 'Dark 3'):
        set_default_palette(name)
        figure = plot_umap_figure(prepared, expression_colors=['#000000', '#ffffff'], show=False)
        scale = figure.scales.get_scales('color')
        gradients.append([tuple(scale.map([0.0, 5.0]))])
    assert gradients[0] == gradients[1]


def test_same_levels_map_to_the_same_colours_across_plots():
    """One ordered level set -> one colour mapping, whichever plot resolves it."""
    a = _adata()
    set_default_palette('Set2')
    levels, colors = _umap_colors(a)
    mapping = dict(zip(levels, colors))
    # The composition plot keeps its own level order (sorted); passing the same
    # explicit order gives the identical mapping, as category_colors defines it.
    meta = a.obs[['sample', 'celltype']].copy()
    prepared = prepare_cell_type_percentage(meta, groupby='sample', cell_type_column='celltype',
                                           cell_type_order=levels)
    figure = plot_cell_type_percentage(prepared, show=False)
    scale = figure.scales.get_scales('fill')
    comp_colors = [matplotlib.colors.to_hex(c, keep_alpha=False).upper()
                   for c in scale.map(list(prepared['cell_type_levels']))]
    assert dict(zip(prepared['cell_type_levels'], comp_colors)) == mapping
    assert mapping == category_colors(levels)
    # plot_embedding uses the same source for its default colours, in its own
    # observed-level (categorical) order.
    face = _embedding_facecolors(a)
    expected = category_colors(['B', 'T', 'NK'])
    np.testing.assert_allclose(face, [matplotlib.colors.to_rgba(expected[c])[:3]
                                      for c in ['B', 'T', 'B', 'NK', 'T', 'B']], atol=1e-3)


def test_undocumented_private_state_is_a_contextvar():
    sentinel = palette_module._CURRENT_PALETTE
    assert isinstance(sentinel, contextvars.ContextVar)
    with palette_context('Set2'):
        token = sentinel.set(('Set1', False))
        sentinel.reset(token)
        assert get_default_palette() == 'Set2'
