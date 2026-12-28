"""plot_maturity on a synthetic estimate_maturity result (drawn with the Agg backend)."""
import matplotlib

matplotlib.use('Agg')

import numpy as np  # noqa: E402

import pytest  # noqa: E402

from sctidy.stats.maturity import estimate_maturity  # noqa: E402
from sctidy.stats.maturity_plotting import plot_maturity, plot_maturity_heatmap  # noqa: E402
from tests.stats.test_maturity import REF_ARGS, _make  # noqa: E402


@pytest.fixture(scope='module')
def results():
    query, ref, _, _ = _make()
    with_ref = estimate_maturity(query, reference=ref, **REF_ARGS)
    table = with_ref['signatures']
    only = estimate_maturity(query, signatures=table[['gene', 'stage', 'cell_type']], source='X',
                             sample_column='sample', cell_type_column='cell_type', n_bootstrap=10)
    return with_ref, only


@pytest.mark.parametrize('kind', ['calibration', 'estimates', 'genes'])
def test_plots_draw(results, kind):
    import matplotlib.pyplot as plt
    plot = plot_maturity(results[0], kind=kind, n_top_genes=5)
    data = plot.data
    if kind == 'genes':
        assert data.groupby('cell_type').size().max() <= 5
    if kind == 'calibration':
        assert data['panel'].str.contains('baseline').all()
    figure = plot.draw()
    plt.close(figure)


def test_signatures_only_result(results):
    import matplotlib.pyplot as plt
    plot = plot_maturity(results[1], kind='estimates')
    assert plot.mapping['y'] == 'index'
    plt.close(plot.draw())
    for kind in ('calibration', 'genes'):
        with pytest.raises(ValueError, match='reference'):
            plot_maturity(results[1], kind=kind)


def test_argument_errors(results):
    with pytest.raises(ValueError, match='kind'):
        plot_maturity(results[0], kind='profiles')
    with pytest.raises(ValueError, match='n_top_genes'):
        plot_maturity(results[0], kind='genes', n_top_genes=0)
    with pytest.raises(TypeError, match='estimate_maturity'):
        plot_maturity({'x': 1})


@pytest.fixture(scope='module')
def level_results(results):
    query, ref, _, _ = _make()
    sample = estimate_maturity(query, reference=ref, level='sample', **REF_ARGS)
    both = estimate_maturity(query, reference=ref, level='both', **REF_ARGS)
    return {'cell_type': results[0], 'sample': sample, 'both': both}


def test_samples_kind_for_each_level(level_results):
    import matplotlib.pyplot as plt

    for level, res in level_results.items():
        plot = plot_maturity(res, kind='samples')
        data = plot.data
        cell = data[~data['is_sample']]
        whole = data[data['is_sample']]
        estimate = res['estimates']
        expected_cell = estimate[estimate['age'].notna()] if 'age' in estimate else estimate.iloc[:0]
        if level == 'sample':
            assert len(cell) == 0
            assert len(whole) == len(expected_cell)
            np.testing.assert_allclose(whole['age'].to_numpy(), expected_cell['age'].to_numpy())
            np.testing.assert_allclose(whole['age_low'].to_numpy(), expected_cell['age_low'].to_numpy())
            np.testing.assert_allclose(whole['age_high'].to_numpy(), expected_cell['age_high'].to_numpy())
        else:
            assert len(cell) == len(expected_cell)
            assert (cell['layer'] == 'cell_type').all()
            np.testing.assert_allclose(cell['age'].to_numpy(), expected_cell['age'].to_numpy())
            if level == 'both':
                sample_est = res['sample_level']['estimates']
                sample_est = sample_est[sample_est['age'].notna()]
                assert len(whole) == len(sample_est)
                np.testing.assert_allclose(whole['age'].to_numpy(), sample_est['age'].to_numpy())
                np.testing.assert_allclose(whole['age_low'].to_numpy(), sample_est['age_low'].to_numpy())
                np.testing.assert_allclose(whole['age_high'].to_numpy(), sample_est['age_high'].to_numpy())
                assert whole['cell_type'].isna().all()
            else:
                # a level='cell_type' result has no whole-sample age; never average cell types
                assert len(whole) == 0
        figure = plot.draw()
        plt.close(figure)


def test_samples_clipped_hollow_marker(level_results):
    import matplotlib.pyplot as plt
    import matplotlib.text as mtext

    res = level_results['cell_type']
    estimates = res['estimates'].copy()
    estimates['extrapolated'] = False
    estimates.loc[estimates.index[0], 'extrapolated'] = True
    clipped = {**res, 'estimates': estimates, 'query': None}
    plot = plot_maturity(clipped, kind='samples')
    row = plot.data[plot.data['extrapolated']]
    assert len(row) == 1
    assert row['clipped'].iloc[0] == 'clipped to reference range'
    figure = plot.draw()
    texts = [t.get_text() for t in figure.findobj(mtext.Text)]
    plt.close(figure)
    assert 'clipped to reference range' in texts


def test_samples_order_and_deterministic_offsets(level_results):
    res = level_results['both']
    plot = plot_maturity(res, kind='samples')
    data = plot.data
    order = list(dict.fromkeys(res['estimates']['sample']))
    assert list(data['sample'].cat.categories) == order
    first = data.loc[data['sample'] == order[0], 'y']
    last = data.loc[data['sample'] == order[-1], 'y']
    assert first.max() > last.min()
    assert data.loc[data['is_sample'], 'y'].is_unique
    # cell-type points of a sample sit at distinct, deterministic vertical offsets
    cells = data[~data['is_sample']]
    for _, part in cells.groupby('sample', observed=True):
        assert part['y'].is_unique
    again = plot_maturity(res, kind='samples').data
    np.testing.assert_allclose(data['y'].to_numpy(), again['y'].to_numpy())
    np.testing.assert_allclose(cells.sort_values(['sample', 'cell_type'])['y'].to_numpy(),
                               again[~again['is_sample']].sort_values(['sample', 'cell_type'])['y'].to_numpy())


def test_samples_without_any_age_raises(results):
    with pytest.raises(ValueError, match='age'):
        plot_maturity(results[1], kind='samples')
    res = results[0]
    bad = {**res, 'estimates': res['estimates'].assign(
        age=np.nan, age_low=np.nan, age_high=np.nan)}
    with pytest.raises(ValueError, match='age'):
        plot_maturity(bad, kind='samples')


def _row_labels(ax):
    """Row names from the top."""
    ticks = sorted(zip(ax.get_yticks(), ax.get_yticklabels()), key=lambda item: -item[0])
    return [label.get_text() for _, label in ticks]


def test_heatmap_draws_each_level(level_results):
    import matplotlib.pyplot as plt
    from plotnine import ggplot

    for level, res in level_results.items():
        plot = plot_maturity_heatmap(res, show=False)
        assert isinstance(plot, ggplot)
        fig = plot.draw()
        ax, = fig.axes
        labels = _row_labels(ax)
        types = list(dict.fromkeys(res['estimates']['cell_type'].astype(str)))
        if level == 'sample':
            assert labels == ['Whole sample']
        elif level == 'both':
            assert labels == types + ['Whole sample']
        else:
            assert labels == types
            assert 'Whole sample' not in labels
        plt.close(fig)


def test_heatmap_tile_text_and_annotate(level_results):
    import matplotlib.pyplot as plt
    import matplotlib.text as mtext

    res = level_results['both']
    fig = plot_maturity_heatmap(res, show=False).draw()
    texts = [t.get_text() for t in fig.findobj(mtext.Text)]
    n_cells = int(res['estimates']['n_cells'].iloc[0])
    assert any(t.startswith('n=') for t in texts)
    assert f'n={n_cells:,}' in texts
    plt.close(fig)
    fig = plot_maturity_heatmap(res, show=False, annotate=False).draw()
    texts = [t.get_text() for t in fig.findobj(mtext.Text)]
    assert not any(t.startswith('n=') for t in texts)
    assert 'n/a' not in texts
    plt.close(fig)


def test_heatmap_calibration_column(level_results):
    import matplotlib.pyplot as plt
    import matplotlib.text as mtext

    res = level_results['both']
    for show in (True, False):
        fig = plot_maturity_heatmap(res, show=False, show_calibration=show).draw()
        texts = [t.get_text() for t in fig.findobj(mtext.Text)]
        assert any(t.startswith('clock: ') for t in texts) is show
        assert any('held-out MAE' in t for t in texts) is show
        plt.close(fig)


def test_heatmap_ordering_and_errors(level_results):
    import matplotlib.pyplot as plt

    res = level_results['both']
    types = list(dict.fromkeys(res['estimates']['cell_type'].astype(str)))
    order = types[::-1]
    fig = plot_maturity_heatmap(res, show=False, cell_type_order=order).draw()
    labels = _row_labels(fig.axes[0])
    assert labels == order + ['Whole sample']
    plt.close(fig)
    samples = list(dict.fromkeys(res['estimates']['sample'].astype(str)))
    sample_order = samples[::-1]
    fig = plot_maturity_heatmap(res, show=False, sample_order=sample_order).draw()
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == sample_order
    plt.close(fig)
    bad_orders = ['A', [], ['ZZZ'], [types[0], types[0]]]
    for name, base in (('cell_type_order', types), ('sample_order', samples)):
        for bad in bad_orders:
            with pytest.raises(ValueError, match=name):
                plot_maturity_heatmap(res, show=False, **{name: bad})


def test_heatmap_argument_errors(results):
    with pytest.raises(TypeError, match='estimate_maturity'):
        plot_maturity_heatmap({'x': 1}, show=False)
    with pytest.raises(ValueError, match='age'):
        plot_maturity_heatmap(results[1], show=False)
    for kwargs in ({'annotate': 'yes'}, {'show_calibration': 1},
                   {'annotate': np.bool_(True)}):
        with pytest.raises(ValueError, match='bool'):
            plot_maturity_heatmap(results[0], show=False, **kwargs)
    for kwargs in ({'figsize': (0, 1)}, {'dpi': 0}):
        with pytest.raises(ValueError):
            plot_maturity_heatmap(results[0], show=False, **kwargs)
    with pytest.raises(ValueError):
        plot_maturity_heatmap(results[0], show=False, save='x.txt')


def test_heatmap_does_not_save_or_modify(level_results, tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    res = level_results['both']
    before = res['estimates'].copy(deep=True)
    before_whole = res['sample_level']['estimates'].copy(deep=True)
    columns = list(res['estimates'].columns)
    whole_columns = list(res['sample_level']['estimates'].columns)
    monkeypatch.chdir(tmp_path)
    fig = plot_maturity_heatmap(res, show=False).draw()
    assert list(tmp_path.iterdir()) == []
    plt.close(fig)
    assert res['estimates'].equals(before)
    assert res['sample_level']['estimates'].equals(before_whole)
    assert list(res['estimates'].columns) == columns
    assert list(res['sample_level']['estimates'].columns) == whole_columns


def test_heatmap_tile_colours_follow_age(level_results):
    import matplotlib
    import matplotlib.pyplot as plt

    res = level_results['cell_type']
    plot = plot_maturity_heatmap(res, show=False)
    ages = res['estimates'].assign(
        sample=res['estimates']['sample'].astype(str),
        cell_type=res['estimates']['cell_type'].astype(str)).set_index(['cell_type', 'sample'])['age']
    drawn = plot.data.set_index(['cell_type', 'sample'])['age']
    np.testing.assert_allclose(drawn.reindex(ages.index).to_numpy(), ages.to_numpy())
    low, high = next(s for s in plot.scales if 'fill' in s.aesthetics).limits
    assert low == np.floor(ages.min() / 5) * 5 and high == np.ceil(ages.max() / 5) * 5
    fig = plot.draw()
    tiles = fig.axes[0].collections[0]
    centres = {tuple(np.round((p.vertices.min(0) + p.vertices.max(0)) / 2, 3)): colour
               for p, colour in zip(tiles.get_paths(), tiles.get_facecolor())}
    for row in plot.data[plot.data['age'].notna()].itertuples():
        expected = matplotlib.colormaps['magma']((row.age - low) / (high - low))
        np.testing.assert_allclose(centres[round(row.x, 3), round(row.y, 3)], expected, atol=0.02)
    plt.close(fig)


def test_heatmap_missing_tile_and_degenerate_range(level_results):
    import matplotlib.pyplot as plt
    import matplotlib.text as mtext

    res = level_results['both']
    dropped = res['estimates'].drop(index=res['estimates'].index[0])
    fig = plot_maturity_heatmap({**res, 'estimates': dropped}, show=False).draw()
    texts = [t.get_text() for t in fig.findobj(mtext.Text)]
    assert 'n/a' in texts
    plt.close(fig)
    degenerate = {**res, 'estimates': res['estimates'].assign(
        age=100.0, age_low=95.0, age_high=105.0)}
    fig = plot_maturity_heatmap(degenerate, show=False).draw()
    plt.close(fig)


# plot_maturity_by_condition -------------------------------------------------

def test_by_condition_default(results):
    import matplotlib.pyplot as plt
    from sctidy.stats.maturity_plotting import plot_maturity_by_condition

    res = results[0]
    plot = plot_maturity_by_condition(res)
    assert hasattr(plot, 'draw')
    estimates = res['estimates']
    drawn = estimates[estimates['age'].notna()]
    assert list(plot.data['condition']) == drawn['sample'].astype(str).tolist()
    assert plot.mapping['x'] == 'condition'
    assert plot.mapping['y'] == 'age'
    assert plot.facet is not None
    figure = plot.draw()
    assert len(figure.axes) >= 1
    plt.close(figure)


def test_by_condition_mapping_and_columns(results):
    import pandas as pd
    from sctidy.stats.maturity_plotting import plot_maturity_by_condition

    res = results[0]
    estimates = res['estimates']
    drawn = estimates[estimates['age'].notna()]
    samples = [str(s) for s in pd.unique(estimates['sample'])]
    mapping = {s: ('A' if i % 2 == 0 else 'B') for i, s in enumerate(samples)}
    expected = drawn['sample'].astype(str).map(mapping).tolist()

    plot = plot_maturity_by_condition(res, condition=mapping)
    assert list(plot.data['condition']) == expected
    plot = plot_maturity_by_condition(res, condition=pd.Series(mapping))
    assert list(plot.data['condition']) == expected

    with pytest.raises(KeyError, match=samples[1]):
        plot_maturity_by_condition(res, condition={samples[0]: 'A'})

    with_cond = {**res, 'estimates': estimates.assign(
        condition=estimates['sample'].astype(str).map(mapping))}
    plot = plot_maturity_by_condition(with_cond, condition='condition')
    assert list(plot.data['condition']) == expected

    with pytest.raises(ValueError, match='nope'):
        plot_maturity_by_condition(res, condition='nope')
    with pytest.raises(TypeError, match='condition'):
        plot_maturity_by_condition(res, condition=123)


def test_by_condition_mean_layer(results):
    from plotnine.geoms import geom_crossbar
    from sctidy.stats.maturity_plotting import plot_maturity_by_condition

    plot = plot_maturity_by_condition(results[0])
    layers = [layer for layer in plot.layers if isinstance(layer.geom, geom_crossbar)]
    assert len(layers) == 1
    data = plot.data
    expected = data.groupby(['cell_type', 'condition'], as_index=False)['age'].mean()
    got = getattr(layers[0], 'data', None)
    if got is None:
        got = layers[0]._data
    assert len(got) == len(expected)
    merged = expected.merge(got[['cell_type', 'condition', 'age']],
                            on=['cell_type', 'condition'], suffixes=('_exp', '_got'))
    assert len(merged) == len(expected)
    np.testing.assert_allclose(merged['age_exp'].to_numpy(), merged['age_got'].to_numpy())


def test_by_condition_errors(results):
    from sctidy.stats.maturity_plotting import plot_maturity_by_condition

    res = results[0]
    with pytest.raises(TypeError, match='estimate_maturity'):
        plot_maturity_by_condition({'x': 1})
    with pytest.raises(TypeError, match='estimate_maturity'):
        plot_maturity_by_condition({'estimates': None})
    nan_age = {**res, 'estimates': res['estimates'].assign(age=np.nan)}
    with pytest.raises(ValueError, match='age'):
        plot_maturity_by_condition(nan_age)
    for ncol in (0, -1, True):
        with pytest.raises(ValueError, match='ncol'):
            plot_maturity_by_condition(res, ncol=ncol)
    for column in ('age', 'sample', 'cell_type'):
        missing = {**res, 'estimates': res['estimates'].drop(columns=[column])}
        with pytest.raises(ValueError, match=column):
            plot_maturity_by_condition(missing)


def test_by_condition_no_save_or_modify(results, tmp_path, monkeypatch):
    from pandas.testing import assert_frame_equal
    from sctidy.stats.maturity_plotting import plot_maturity_by_condition

    res = results[0]
    before = res['estimates'].copy(deep=True)
    columns = list(res['estimates'].columns)
    monkeypatch.chdir(tmp_path)
    plot_maturity_by_condition(res)
    assert list(tmp_path.iterdir()) == []
    assert_frame_equal(res['estimates'], before)
    assert list(res['estimates'].columns) == columns
