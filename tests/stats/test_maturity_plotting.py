"""plot_maturity on a synthetic estimate_maturity result (drawn with the Agg backend)."""
import matplotlib

matplotlib.use('Agg')

import numpy as np  # noqa: E402

import pytest  # noqa: E402

from sctidy.stats.maturity import estimate_maturity  # noqa: E402
from sctidy.stats.maturity_plotting import plot_maturity  # noqa: E402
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
