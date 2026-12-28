"""Unit tests for sctidy.plotting.palettes (no R required)."""
import re

import numpy as np

import pytest

from sctidy.plotting import palettes as palette_module
from sctidy.plotting._palette_data import (BREWER_TABLES, STYLE_PALETTES, TAB_COLORS,
                                           TOPIC_REGULATORY_PALETTE)
from sctidy.plotting._rplot_scales import R_HCL_PALS, R_VIRIDIS_256, r_hcl_pal_colors, r_hue_pal
from sctidy.plotting.palettes import hue_pal, palettes, preview_palette, sctidy_palette

HEX = re.compile(r'^#[0-9A-F]{6}$')
VIRIDIS_FAMILY = ('viridis', 'plasma', 'magma', 'inferno', 'cividis', 'rocket', 'mako', 'turbo')


def test_hue_pal_matches_r_helper_and_length():
    for n in (1, 2, 3, 4, 7, 20):
        got = hue_pal(n)
        assert isinstance(got, list)
        assert len(got) == n
        assert all(HEX.match(c) for c in got)
        assert got == r_hue_pal(n)
    assert hue_pal(0) == []


def test_hue_pal_parameters_and_direction():
    assert hue_pal(5, c=50, l=50, h=(0, 360), h_start=30, direction=-1) == \
        hue_pal(5, c=50, l=50, h=(0, 360), h_start=30)[::-1]
    assert hue_pal(4, direction=-1) == hue_pal(4)[::-1]
    assert hue_pal(3, h_start=360) == hue_pal(3)
    assert hue_pal(4, c=50) != hue_pal(4)


def test_hue_pal_validation():
    for bad in (True, False, 2.0, '3', None):
        with pytest.raises(TypeError):
            hue_pal(bad)
    with pytest.raises(ValueError):
        hue_pal(-1)
    with pytest.raises(ValueError):
        hue_pal(3, direction=0)
    with pytest.raises(ValueError):
        hue_pal(3, direction=-2)
    with pytest.raises(ValueError):
        hue_pal(3, h=(15,))
    with pytest.raises(ValueError):
        hue_pal(3, c=-1)
    with pytest.raises(ValueError):
        hue_pal(3, l=101)


def test_sctidy_palette_returns_list_of_hex():
    for name in ('hue', 'viridis', 'Set1', 'Dark 3', 'tab10', 'topic_regulatory',
                 'npg', 'aaas', 'cell', 'lancet', 'material'):
        got = sctidy_palette(5, name)
        assert isinstance(got, list)
        assert len(got) == 5
        assert all(isinstance(c, str) and HEX.match(c) for c in got)
    assert sctidy_palette(0, 'viridis') == []
    assert sctidy_palette(0, 'Set1') == []


def test_sctidy_palette_length_follows_n():
    for name in ('hue', 'viridis', 'magma', 'Dark 3', 'Blues', 'tab20'):
        assert len(sctidy_palette(1, name)) == 1
        assert len(sctidy_palette(9, name)) == 9
    for opt in VIRIDIS_FAMILY:
        for n in (1, 2, 3, 7, 30, 256, 300):
            assert len(sctidy_palette(n, opt)) == n


def _linear_srgb_reference(n):
    anchors = np.asarray([[int(c[i:i + 2], 16) for i in (1, 3, 5)]
                          for c in TOPIC_REGULATORY_PALETTE], dtype=float)
    targets = np.linspace(0.0, 1.0, n)
    knots = np.linspace(0.0, 1.0, len(anchors))
    return ['#' + ''.join(f'{int(np.rint(v)):02X}' for v in row)
            for row in np.column_stack([np.interp(targets, knots, anchors[:, j]) for j in range(3)])]


def test_topic_regulatory_palette_extends_by_linear_srgb_interpolation():
    from sctidy.plotting.palettes import get_colors
    assert sctidy_palette(0, 'topic_regulatory') == []
    assert sctidy_palette(15, 'topic_regulatory') == list(TOPIC_REGULATORY_PALETTE)
    for n in (16, 20):
        colors = sctidy_palette(n, 'topic_regulatory')
        assert len(colors) == n and len(set(colors)) == n
        assert all(HEX.fullmatch(c) for c in colors)
        assert colors == _linear_srgb_reference(n)
        assert sctidy_palette(n, 'topic_regulatory', rev=True) == colors[::-1]
    # get_colors uses the requested palette and supports the same expanded count.
    import anndata as ad
    import pandas as pd
    data = ad.AnnData(np.zeros((20, 1)), obs=pd.DataFrame({'group': [f'g{i}' for i in range(20)]}))
    assert list(get_colors(data, 'group', palette='topic_regulatory').values()) == \
        sctidy_palette(20, 'topic_regulatory')


def test_aliases_and_case_insensitivity():
    assert sctidy_palette(6, 'ggplot') == sctidy_palette(6, 'hue')
    assert sctidy_palette(6, 'ggplot2') == sctidy_palette(6, 'hue')
    assert sctidy_palette(6, 'scales') == sctidy_palette(6, 'hue')
    assert sctidy_palette(6, 'HUE') == sctidy_palette(6, 'hue')
    assert sctidy_palette(5, 'SET1') == sctidy_palette(5, 'Set1')
    assert sctidy_palette(5, 'set1') == sctidy_palette(5, 'Set1')
    assert sctidy_palette(5, 'dark 3') == sctidy_palette(5, 'Dark 3')
    assert sctidy_palette(5, 'TAB10') == sctidy_palette(5, 'tab10')
    assert sctidy_palette(5, 'VIRIDIS') == sctidy_palette(5, 'viridis')


def test_hue_kwargs_and_rev():
    assert sctidy_palette(5, 'hue', c=50, l=50, direction=-1) == hue_pal(5, c=50, l=50, direction=-1)
    assert sctidy_palette(5, 'ggplot', h=(0, 360), h_start=30) == hue_pal(5, h=(0, 360), h_start=30)
    assert sctidy_palette(5, 'hue', rev=True) == hue_pal(5)[::-1]
    assert sctidy_palette(5, 'viridis', rev=True) == sctidy_palette(5, 'viridis')[::-1]
    assert sctidy_palette(5, 'Set1', rev=True) == sctidy_palette(5, 'Set1')[::-1]
    assert sctidy_palette(5, 'Dark 3', rev=True) == r_hcl_pal_colors(5, 'Dark 3', rev=True)
    assert sctidy_palette(4, 'tab10', rev=True) == sctidy_palette(4, 'tab10')[::-1]
    with pytest.raises(TypeError):
        sctidy_palette(5, 'viridis', c=50)


def test_known_values():
    assert hue_pal(4) == r_hue_pal(4)
    assert sctidy_palette(3, 'viridis') == ['#440154', '#21908C', '#FDE725']
    assert sctidy_palette(256, 'viridis') == list(R_VIRIDIS_256)
    assert sctidy_palette(3, 'Blues') == ['#DEEBF7', '#9ECAE1', '#3182BD']
    assert sctidy_palette(1, 'Blues') == ['#DEEBF7']
    assert sctidy_palette(2, 'Blues') == ['#DEEBF7', '#9ECAE1']
    assert sctidy_palette(4, 'Blues') == ['#EFF3FF', '#BDD7E7', '#6BAED6', '#2171B5']
    assert sctidy_palette(4, 'Set1') == ['#E41A1C', '#377EB8', '#4DAF4A', '#984EA3']
    assert sctidy_palette(4, 'tab10') == ['#1F77B4', '#FF7F0E', '#2CA02C', '#D62728']
    assert sctidy_palette(5, 'Dark 3') == r_hcl_pal_colors(5, 'Dark 3')


def test_fixed_palettes_boundaries():
    for name, table in BREWER_TABLES.items():
        mx = max(table)
        assert len(sctidy_palette(mx, name)) == mx
        with pytest.raises(ValueError, match=f'at most {mx}'):
            sctidy_palette(mx + 1, name)
    for name, colors in TAB_COLORS.items():
        assert len(sctidy_palette(len(colors), name)) == len(colors)
        with pytest.raises(ValueError, match=f'at most {len(colors)}'):
            sctidy_palette(len(colors) + 1, name)


def test_name_collisions_and_namespaces():
    # Bare names resolve hue -> viridis -> RColorBrewer -> hcl.pals -> matplotlib.
    assert sctidy_palette(5, 'Spectral') == sctidy_palette(5, 'brewer:Spectral')
    assert sctidy_palette(5, 'Spectral') != sctidy_palette(5, 'hcl:Spectral')
    assert sctidy_palette(5, 'hcl:Spectral') == r_hcl_pal_colors(5, 'Spectral')
    assert sctidy_palette(5, 'Viridis') == sctidy_palette(5, 'viridis')
    assert sctidy_palette(5, 'hcl:Viridis') == r_hcl_pal_colors(5, 'Viridis')
    assert sctidy_palette(5, 'hcl:Viridis') != sctidy_palette(5, 'viridis')
    assert sctidy_palette(5, 'viridis:viridis') == sctidy_palette(5, 'viridis')
    assert sctidy_palette(5, 'brewer:Blues') == sctidy_palette(5, 'Blues')
    with pytest.raises(ValueError, match='unknown palette'):
        sctidy_palette(5, 'hcl:NotAPalette')
    with pytest.raises(ValueError, match='unknown palette'):
        sctidy_palette(5, 'viridis:Set1')
    with pytest.raises(ValueError, match='unknown palette'):
        sctidy_palette(5, 'brewer:viridis')


def test_hcl_names_and_prefix():
    # Every hcl.pals name is reachable through the hcl: prefix and matches r_hcl_pal_colors.
    for name in R_HCL_PALS:
        assert sctidy_palette(5, 'hcl:' + name) == r_hcl_pal_colors(5, name)
    # Unique prefix matching follows grDevices charmatch.
    assert sctidy_palette(5, 'Red-Blu') == sctidy_palette(5, 'Red-Blue')


def test_palettes_listing():
    names = palettes()
    assert names == sorted(set(names))
    assert isinstance(names, list)
    for required in ('hue', 'viridis', 'plasma', 'Set1', 'Spectral', 'Dark 3', 'tab10',
                     'hcl:Spectral', 'hcl:Viridis', *STYLE_PALETTES):
        assert required in names
    for alias in ('ggplot', 'ggplot2', 'scales', 'nature', 'science', 'topic'):
        assert alias not in names
    for name in names:
        assert len(sctidy_palette(3, name)) == 3


def test_validation_errors():
    for bad in (True, False, 2.0, '3', None):
        with pytest.raises(TypeError):
            sctidy_palette(bad, 'viridis')
    with pytest.raises(ValueError):
        sctidy_palette(-1, 'viridis')
    with pytest.raises(TypeError):
        sctidy_palette(3, 123)
    with pytest.raises(TypeError):
        sctidy_palette(3, 'viridis', rev='yes')
    with pytest.raises(ValueError, match='unknown palette') as exc:
        sctidy_palette(3, 'no-such-palette')
    assert 'viridis' in str(exc.value)
    assert 'available palettes' in str(exc.value)


def test_preview_palette_integer_paths_and_exports():
    assert preview_palette(5).colors == sctidy_palette(5)
    assert preview_palette(8, 'Set1').colors == sctidy_palette(8, 'Set1')
    assert preview_palette(6, 'hue', c=50, l=50, direction=-1).colors == \
        sctidy_palette(6, 'hue', c=50, l=50, direction=-1)
    assert preview_palette(5, rev=True).colors == sctidy_palette(5, rev=True)
    assert preview_palette(0).colors == []
    assert preview_palette(0)._repr_html_().startswith('<div')
    assert str(preview_palette(0)) == ''
    assert 'preview_palette' in palette_module.__all__
    assert 'preview_palette' not in palettes()


def test_preview_palette_color_list_paths_and_validation():
    colors = hue_pal(8)
    assert preview_palette(colors).colors == colors
    assert preview_palette(['#00bfc4', '#f8766d']).colors == ['#00BFC4', '#F8766D']
    assert preview_palette(['#00BFC4', '#F8766D'], rev=True).colors == ['#F8766D', '#00BFC4']
    with pytest.raises(ValueError, match='position 0'):
        preview_palette(['red'])
    with pytest.raises(ValueError, match='position 1'):
        preview_palette(['#00BFC4', None])
    for kwargs in ({'palette': 'viridis'}, {'c': 50}):
        with pytest.raises(TypeError):
            preview_palette(['#00BFC4'], **kwargs)
    for bad in (None, True, False, 1.5):
        with pytest.raises(TypeError):
            preview_palette(bad)
    with pytest.raises(ValueError):
        preview_palette(-1)


def test_preview_palette_html_contains_accessible_swatches():
    preview = preview_palette(['#00BFC4', '#F8766D'])
    html = preview._repr_html_()
    assert 'class="sctidy-palette"' in html
    for color in preview.colors:
        assert f'background-color:{color}' in html
        assert f'title="{color}"' in html
        assert f'aria-label="{color}"' in html
    assert preview._repr_html_() == html


def test_preview_palette_terminal_ansi_and_no_color(monkeypatch):
    preview = preview_palette(['#00BFC4', '#F8766D'])
    monkeypatch.delenv('NO_COLOR', raising=False)
    assert str(preview) == '\x1b[48;2;0;191;196m  \x1b[0m \x1b[48;2;248;118;109m  \x1b[0m'
    monkeypatch.setenv('NO_COLOR', '1')
    assert str(preview) == '#00BFC4 #F8766D'
    monkeypatch.setenv('NO_COLOR', '')
    many = preview_palette(['#000000'] * 33)
    rendered = str(many)
    block = '\x1b[48;2;0;0;0m  \x1b[0m'
    assert rendered == ' '.join([block] * 32) + '\n' + block


def test_preview_palette_single_hex_and_iterators():
    assert preview_palette('#abcdef').colors == ['#ABCDEF']
    colors = sctidy_palette(5, 'Set1')
    assert preview_palette(iter(colors), rev=True).colors == colors[::-1]
    assert preview_palette(colors).colors is not colors
    for bad in ('#abc', '#12345678', '#abcdef\n', '#12345g'):
        with pytest.raises(ValueError) as exc:
            preview_palette(['#000000', bad])
        assert repr(bad) in str(exc.value)
        assert 'position 1' in str(exc.value)


def test_preview_palette_generation_errors():
    with pytest.raises(ValueError, match='unknown palette'):
        preview_palette(3, 'no-such-palette')
    with pytest.raises(TypeError, match='unexpected keyword'):
        preview_palette(3, 'viridis', c=50)


def test_style_palettes_known_values_and_aliases():
    assert sctidy_palette(10, 'npg') == list(STYLE_PALETTES['npg'])
    assert sctidy_palette(10, 'npg')[:3] == ['#E64B35', '#4DBBD5', '#00A087']
    assert sctidy_palette(10, 'nature') == sctidy_palette(10, 'npg')
    assert sctidy_palette(10, 'nrc') == sctidy_palette(10, 'npg')
    assert sctidy_palette(10, 'aaas')[:3] == ['#3B4992', '#EE0000', '#008B45']
    assert sctidy_palette(10, 'science') == sctidy_palette(10, 'aaas')
    assert sctidy_palette(9, 'lancet')[:3] == ['#00468B', '#ED0000', '#42B540']
    assert sctidy_palette(8, 'nejm')[:3] == ['#BC3C29', '#0072B5', '#E18727']
    assert sctidy_palette(7, 'jama')[:3] == ['#374E55', '#DF8F44', '#00A1D5']
    assert sctidy_palette(9, 'bmj')[:3] == ['#2A6EBB', '#F0AB00', '#C50084']
    assert sctidy_palette(10, 'jco')[:3] == ['#0073C2', '#EFC000', '#868686']
    assert sctidy_palette(10, 'd3') == sctidy_palette(10, 'tab10')
    assert sctidy_palette(9, 'uchicago')[:3] == ['#800000', '#767676', '#FFA319']
    assert sctidy_palette(10, 'cosmic')[:3] == ['#2E2A2B', '#CF4E9C', '#8C57A2']
    assert sctidy_palette(10, 'cell') == list(STYLE_PALETTES['cell'])
    assert sctidy_palette(19, 'material') == list(STYLE_PALETTES['material'])
    # Aliases, case-insensitivity and the style: namespace prefix all resolve to the same colours.
    for alias, canonical in (('nature', 'npg'), ('SCIENCE', 'aaas'), ('style:cell', 'cell'),
                             ('style:IGV', 'igv'), ('Style:Npg', 'npg')):
        assert sctidy_palette(5, alias) == sctidy_palette(5, canonical)
    with pytest.raises(ValueError, match='unknown palette'):
        sctidy_palette(3, 'style:not-a-style')


def test_style_palettes_fixed_length_and_reverse():
    for name, colors in STYLE_PALETTES.items():
        assert len(sctidy_palette(len(colors), name)) == len(colors)
        with pytest.raises(ValueError, match=f'at most {len(colors)}'):
            sctidy_palette(len(colors) + 1, name)
        assert sctidy_palette(4, name, rev=True) == sctidy_palette(4, name)[::-1]
        assert all(HEX.fullmatch(c) for c in sctidy_palette(3, name))
    assert preview_palette(4, 'npg').colors == sctidy_palette(4, 'npg')
    assert preview_palette(4, 'cell').colors == sctidy_palette(4, 'cell')
