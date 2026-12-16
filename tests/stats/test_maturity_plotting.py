"""plot_maturity on a synthetic estimate_maturity result (drawn with the Agg backend)."""
import matplotlib

matplotlib.use('Agg')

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
