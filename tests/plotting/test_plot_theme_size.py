"""Appended ``+ theme(figure_size=...)`` applies to the single shown plot."""
import subprocess
import sys


def test_ipython_appended_theme_size_and_single_display(tmp_path):
    code = r"""
import sys
from functools import partial
from IPython.testing.globalipapp import start_ipython
ip = start_ipython()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plotnine import theme
from sctidy.plotting.embedding_plotting import prepare_umap, plot_umap
from sctidy.plotting.visualization import plot_composition
from tests.core.test_figure_save_size import _cells

cells = _cells()
cells.obsm['X_umap'] = np.random.default_rng(5).normal(size=(40, 2))
prepared = prepare_umap(cells, cell_type_column='group')
summary = pd.DataFrame(dict(sample_id=['s1', 's2'], group=['g1', 'g2'],
                            proportion=[0.4, 0.6]))
ip.user_ns.update(
    plot_umap=partial(plot_umap, prepared),
    plot_composition=partial(plot_composition, summary),
    theme=theme,
    path=sys.argv[1],
)

events = []
def fake_show(*args, **kwargs):
    size = tuple(round(float(x), 3) for x in plt.gcf().get_size_inches())
    events.append(('show', size))
plt.show = fake_show
ip.displayhook.compute_format_data = lambda value: ({'text/plain': 'plot'}, {})
ip.displayhook.write_format_data = lambda *args, **kwargs: events.append(('auto',))

def check(cell, *expected):
    events.clear()
    ip.run_cell(cell).raise_error()
    assert events == list(expected), (cell, events, expected)
    plt.close('all')

default = ('show', (6.4, 4.8))
ten = ('show', (10.0, 10.0))

check("plot_umap(show=True) + theme(figure_size=(10, 10), aspect_ratio='auto')", ten)
check("plot_umap(show=True) + theme(figure_size=(10, 10))", ten)
check("plot_umap(show=True)", default)
check("fig = plot_umap(show=True)", default)
check("plot_umap(show=True, save=path) + theme(figure_size=(10, 10))", ten)
check("plot_composition(show=True) + theme(figure_size=(10, 10))", ten)
check("plot_composition(show=True)", default)
check("fig = plot_umap(show=False) + theme(figure_size=(10, 10))")
"""
    result = subprocess.run(
        [sys.executable, '-B', '-c', code, str(tmp_path / 'figure.png')],
        capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + '\n' + result.stderr
    assert (tmp_path / 'figure.png').stat().st_size > 100
