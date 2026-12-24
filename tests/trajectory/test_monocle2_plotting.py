import numpy as np
import pandas as pd
import pytest

from sctidy.trajectory.monocle2_plotting import plot_monocle2_gene_trends


def fixture():
    cells = [f'c{i}' for i in range(40)]
    meta = pd.DataFrame({'cell_id': cells, 'Pseudotime': np.tile(np.arange(20), 2),
                         'State': ['1'] * 20 + ['2'] * 20})
    meta.loc[0, 'Pseudotime'] = np.nan
    features = pd.DataFrame({'gene_short_name': ['A', 'B']}, index=['idA', 'idB'])
    expr = pd.DataFrame([np.arange(40), np.arange(40)[::-1]], index=['idA', 'idB'], columns=cells)
    return expr, meta, features


def test_pseudotime_trends_modes_and_real_render():
    expr, meta, features = fixture()
    before = (expr.copy(deep=True), meta.copy(deep=True), features.copy(deep=True))
    # Returns the plot itself (R returns the ggplot); absent genes warn like R.
    with pytest.warns(UserWarning, match='These genes were not found: Missing'):
        result = plot_monocle2_gene_trends(expr, meta, features, ['B', 'A', 'Missing'], ['2', '1'],
                                           trend_mode='by_state')
    # facet_wrap(vars(gene)) on a character column: panels sorted by gene name.
    assert result.data.gene.cat.categories.tolist() == ['A', 'B']
    assert result.data.state_value.cat.categories.tolist() == ['2', '1']
    assert 'c0' not in set(result.data.cell_id)
    result.draw()
    pd.testing.assert_frame_equal(expr, before[0])
    pd.testing.assert_frame_equal(meta, before[1])
    pd.testing.assert_frame_equal(features, before[2])
    overall = plot_monocle2_gene_trends(expr, meta, features, ['A'], ['1', '2'], trend_mode='overall')
    overall.draw()


def test_state_palette_defaults_and_overrides():
    from sctidy.plotting._rplot_scales import r_alpha
    from sctidy.plotting.palettes import sctidy_palette

    states = ['2', '1']
    args = (*fixture(), ['A'], states)
    defaults = sctidy_palette(2, 'topic_regulatory')
    points = {'1': '#123456', '2': '#ABCDEF'}
    lines = ['#124578', '#234567']
    for options, expected_points, expected_lines in [
        ({}, r_alpha(defaults, 0.9), defaults),
        (dict(point_colors=points, line_colors=lines), ['#ABCDEF', '#123456'], lines),
    ]:
        plot = plot_monocle2_gene_trends(*args, trend_mode='by_state', show_curve_outline=False,
                                         **options)
        assert list(plot.scales.get_scales('color').map(states)) == expected_points
        assert [layer.geom.aes_params['color'] for layer in plot.layers[1:]] == expected_lines


def test_true_loess_linear_oracle():
    expr, meta, features = fixture()
    for j, cell in enumerate(meta.cell_id):
        expr.loc['idA', cell] = 2 * meta.loc[j, 'Pseudotime'] + 1
    result = plot_monocle2_gene_trends(expr, meta, features, ['A'], ['1', '2'],
                                      show_curve_outline=False)
    result.draw()
    fitted = result._build_objs.layers[1].data
    np.testing.assert_allclose(fitted.y, 2 * fitted.x + 1, atol=1e-8)

    renamed=plot_monocle2_gene_trends(expr,meta,features,['A'],['1'],color_column='cohort')
    assert renamed.scales.get_scales('color').name=='cohort (points)'
    assert renamed.data.state_value.cat.categories.tolist()==['1']
    with pytest.raises(ValueError, match='8 distinct'):
        plot_monocle2_gene_trends(expr, meta.iloc[:5], features, ['A'], ['1'])


def test_validation_and_state_coverage():
    expr, meta, features = fixture()
    with pytest.warns(UserWarning, match='These genes were not found: absent'), \
            pytest.raises(ValueError, match='None of the input gene_ids were found'):
        plot_monocle2_gene_trends(expr, meta, features, ['absent'], ['1', '2'])
    with pytest.raises(ValueError, match='No cells with finite Pseudotime were found for state\\(s\\): missing'):
        plot_monocle2_gene_trends(expr, meta, features, ['A'], ['missing', '2'])
    with pytest.raises(ValueError):
        plot_monocle2_gene_trends(expr, meta, features, ['A'], ['1', '2'], trend_mode='invalid')
