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


def test_ipython_heatmaps_theme_size_and_single_display(tmp_path):
    """The four heatmaps: one display each, sized by an appended theme."""
    code = r"""
import sys
from functools import partial
from pathlib import Path
from IPython.testing.globalipapp import start_ipython
ip = start_ipython()
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from plotnine import ggplot, theme
from sctidy.annotation.annotated_heatmap import plot_annotated_heatmap
from sctidy.annotation.reference_similarity import plot_reference_similarity
from sctidy.core.tidy_object import sctidy_object
from sctidy.stats.maturity_plotting import plot_maturity_heatmap
from sctidy.workflows.subcluster_annotation import plot_subcluster_similarity
from tests.core.test_figure_save_size import _cells
from tests.workflows.test_subcluster_annotation import _fake_subcluster_result

estimates = pd.DataFrame(dict(sample=['s1', 's2'] * 2, cell_type=['T', 'T', 'B', 'B'],
                              age=[10., 20., 30., 40.], age_low=[8., 18., 28., 38.],
                              age_high=[12., 22., 32., 42.], n_cells=[50, 60, 70, 80],
                              extrapolated=[False, False, False, True]))
heat = dict(features=['g1', 'g2'], source='X', sort_by='group', annotation_columns=['group'])
plots = dict(
    reference=partial(plot_reference_similarity, pd.DataFrame(
        [[0.6, -0.1], [0.1, 0.7]], index=['T', 'B'], columns=['r1', 'r2'])),
    annotated=partial(plot_annotated_heatmap, _cells(), **heat),
    method=partial(sctidy_object(_cells(), validate=False).plot_annotated_heatmap, **heat),
    subcluster=partial(plot_subcluster_similarity, _fake_subcluster_result()),
    maturity=partial(plot_maturity_heatmap, dict(estimates=estimates)),
)
out = Path(sys.argv[1])
ip.user_ns.update(theme=theme)

events = []
def fake_show(*args, **kwargs):
    assert len(plt.get_fignums()) == 1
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

ten = ('show', (10.0, 10.0))
for name, plot in plots.items():
    quiet = plot(show=False)
    assert isinstance(quiet, ggplot) and not plt.get_fignums(), name
    default = ('show', tuple(round(float(x), 3) for x in quiet.theme.getp('figure_size')))
    path = out / (name + '.png')
    ip.user_ns.update(plot=plot, path=path, later=out / (name + '_later.png'))
    check('plot()', default)
    check('fig = plot()', default)
    check('plot() + theme(figure_size=(10, 10))', ten)
    check('fig = plot() + theme(figure_size=(10, 10))', ten)
    check('plot(figsize=(7, 5))', ('show', (7.0, 5.0)))
    check('plot(figsize=(7, 5), save=path, dpi=50) + theme(figure_size=(10, 10))', ten)
    assert Image.open(path).size == (350, 250), name
    check('fig = plot(show=False)')
    check('plot(show=False)', ('auto',))
    check('fig = plot(show=False) + theme(figure_size=(10, 10))')
    check('fig.save(later, dpi=50, verbose=False)')
    assert Image.open(ip.user_ns['later']).size == (500, 500), name
    check('fig.draw(show=True)', ten)
"""
    result = subprocess.run([sys.executable, '-B', '-c', code, str(tmp_path)],
                            capture_output=True, text=True, timeout=500)
    assert result.returncode == 0, result.stdout + '\n' + result.stderr


def test_ipython_batch2a_theme_size_and_single_display(tmp_path):
    """Embedding, feature, topic map and flowchart: one display, appended theme size."""
    code = r"""
import sys
from functools import partial
from pathlib import Path
from IPython.testing.globalipapp import start_ipython
ip = start_ipython()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import anndata as ad
from PIL import Image
from plotnine import ggplot, theme
from sctidy.plotting.visualization import plot_embedding, plot_feature
from sctidy.plotting.topic_regulatory_map import plot_topic_regulatory_map
from sctidy.plotting.flowchart import plot_reference_workflow_flowchart
from tests.core.test_figure_save_size import _cells

cells = _cells()
cells.obsm['X_umap'] = np.random.default_rng(5).normal(size=(cells.n_obs, 2))
a = ad.AnnData(np.zeros((4, 1)), obs=pd.DataFrame({'state': ['a', 'a', 'b', 'b']}))
a.obsm['X_umap'] = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
a.obsm['topic_activity'] = pd.DataFrame([[1, 0], [.8, .2], [.2, .8], [0, 1]],
                                        index=a.obs_names, columns=['1', '2'])
edges = pd.DataFrame(columns=['source_topic', 'target_topic', 'sig_TAP', 'TAP_scaled',
                              'sig_TRS', 'TRS_scaled'])
plots = dict(
    embedding=partial(plot_embedding, cells, color='group'),
    feature=partial(plot_feature, cells, source='X', feature='g1'),
    topic=partial(plot_topic_regulatory_map, a, state_column='state', edges=edges,
                  state_topics={'a': ['1'], 'b': ['2']}),
    flowchart=partial(plot_reference_workflow_flowchart),
)
out = Path(sys.argv[1])
ip.user_ns.update(theme=theme)

events = []
def fake_show(*args, **kwargs):
    assert len(plt.get_fignums()) == 1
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

ten = ('show', (10.0, 10.0))
for name, plot in plots.items():
    quiet = plot(show=False)
    assert isinstance(quiet, ggplot) and not plt.get_fignums(), name
    default = ('show', tuple(round(float(x), 3) for x in quiet.theme.getp('figure_size')))
    path = out / (name + '.png')
    ip.user_ns.update(plot=plot, path=path, later=out / (name + '_later.png'))
    check('plot()', default)
    check('fig = plot()', default)
    check('plot() + theme(figure_size=(10, 10))', ten)
    check('fig = plot() + theme(figure_size=(10, 10))', ten)
    check('plot(figsize=(7, 5))', ('show', (7.0, 5.0)))
    check('plot(figsize=(7, 5), save=path, dpi=50) + theme(figure_size=(10, 10))', ten)
    assert Image.open(path).size == (350, 250), name
    check('fig = plot(show=False)')
    check('plot(show=False)', ('auto',))
    check('fig = plot(show=False) + theme(figure_size=(10, 10))')
    check('fig.save(later, dpi=50, verbose=False)')
    assert Image.open(ip.user_ns['later']).size == (500, 500), name
    check('fig.draw(show=True)', ten)
"""
    result = subprocess.run([sys.executable, '-B', '-c', code, str(tmp_path)],
                            capture_output=True, text=True, timeout=500)
    assert result.returncode == 0, result.stdout + '\n' + result.stderr


def test_ipython_cellphonedb_theme_size_and_single_display(tmp_path):
    """CellPhoneDB bars: one display, appended theme size."""
    code = r"""
import sys
from functools import partial
from pathlib import Path
from IPython.testing.globalipapp import start_ipython
ip = start_ipython()
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from plotnine import ggplot, theme
from sctidy.communication.cellphonedb import plot_cellphonedb_interactions

table = pd.DataFrame(dict(interacting_pair=['A_B', 'C_D', 'A_B'], cell_pair=['x|y', 'x|y', 'y|x'],
                          means=[1., 2., 3.]))
plots = dict(bars=partial(plot_cellphonedb_interactions, table))
out = Path(sys.argv[1])
ip.user_ns.update(theme=theme)

events = []
def fake_show(*args, **kwargs):
    assert len(plt.get_fignums()) == 1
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

ten = ('show', (10.0, 10.0))
for name, plot in plots.items():
    quiet = plot(show=False)
    assert isinstance(quiet, ggplot) and not plt.get_fignums(), name
    default = ('show', tuple(round(float(x), 3) for x in quiet.theme.getp('figure_size')))
    path = out / (name + '.png')
    ip.user_ns.update(plot=plot, path=path, later=out / (name + '_later.png'))
    assert default == ('show', (9.0, 3.0))
    check('plot()', default)
    check('fig = plot()', default)
    check('plot() + theme(figure_size=(10, 10))', ten)
    check('fig = plot() + theme(figure_size=(10, 10))', ten)
    check('plot(figsize=(7, 5))', ('show', (7.0, 5.0)))
    check('plot(figsize=(7, 5), save=path, dpi=50) + theme(figure_size=(10, 10))', ten)
    assert Image.open(path).size == (350, 250), name
    check('fig = plot(show=False)')
    check('plot(show=False)', ('auto',))
    check('fig = plot(show=False) + theme(figure_size=(10, 10))')
    check('fig.save(later, dpi=50, verbose=False)')
    assert Image.open(ip.user_ns['later']).size == (500, 500), name
    check('fig.draw(show=True)', ten)

# The ax exception shows the supplied figure once and returns that Axes.
_, axis = plt.subplots(figsize=(4, 3))
ip.user_ns.update(axis=axis)
check('same = plot(ax=axis)', ('show', (4.0, 3.0)))
assert ip.user_ns['same'] is axis
"""
    result = subprocess.run([sys.executable, '-B', '-c', code, str(tmp_path)],
                            capture_output=True, text=True, timeout=500)
    assert result.returncode == 0, result.stdout + '\n' + result.stderr


def test_ipython_plot_group_theme_size_and_single_display(tmp_path):
    """CellRank dict: one combined display, or only the entry a cell ends with."""
    code = r"""
import sys
from pathlib import Path
from IPython.testing.globalipapp import start_ipython
ip = start_ipython()
import matplotlib.pyplot as plt
from PIL import Image
from plotnine import element_text, theme
from sctidy.core.tidy_object import sctidy_object
from sctidy.trajectory.cellrank_analysis import plot_cellrank_result
from tests.trajectory.test_cellrank_plotting import mocked_fate

out = Path(sys.argv[1])
data = mocked_fate()
ip.user_ns.update(data=data, obj=sctidy_object(data, validate=False), plot=plot_cellrank_result,
                  theme=theme, element_text=element_text, out=out)

events = []
def fake_show(*args, **kwargs):
    assert len(plt.get_fignums()) == 1
    figure = plt.gcf()
    figure.canvas.draw()
    titles = sorted(t.get_text().split(':')[0] for t in figure.findobj(plt.Text) if ': ' in t.get_text())
    events.append((tuple(round(float(x), 3) for x in figure.get_size_inches()),
                   titles.count('terminal state'), titles.count('fate probability')))
plt.show = fake_show
ip.displayhook.compute_format_data = lambda value: ({'text/plain': 'plot'}, {})
ip.displayhook.write_format_data = lambda *args, **kwargs: events.append('auto')

def check(cell, *expected):
    events.clear()
    ip.run_cell(cell).raise_error()
    assert events == list(expected), (cell, events, expected)
    assert 'draw(' in cell or not plt.get_fignums(), cell
    plt.close('all')

both = ((10.0, 16.0), 3, 3)
for call in ('plot(data)', 'obj.plot_cellrank_result()'):
    check(call, both)
    check('fig = ' + call, both)
    check('fig', 'auto')
    check(call + "['terminal_states'] + theme(figure_size=(10, 10))", ((10.0, 10.0), 3, 0))
    check(call + "['fate_probabilities']", ((10.0, 8.0), 0, 3))
check('fig = plot(data); fig', both)
check("fig = plot(data)\nfig['terminal_states'] + theme(figure_size=(10, 10))", ((10.0, 10.0), 3, 0))
check("fig = plot(data)\nfig['fate_probabilities'] & theme(text=element_text(size=7))", ((10.0, 8.0), 0, 3))
check("fig = plot(data)\nfig['fate_probabilities']", ((10.0, 8.0), 0, 3))
check("big = plot(data)['terminal_states'] + theme(figure_size=(10, 10))", ((10.0, 10.0), 3, 0))
check("fig = plot(data)\n{'a': 1}", both, 'auto')
check("fig = plot(data)\n42", both, 'auto')
check('[plot(data), plot(data)]', both, both)
check('plot(data, figsize=(7, 5))', ((7.0, 10.0), 3, 3))
check("plot(data, title='heading')", both)
check('plot(data, show=False)', 'auto')
check('fig = plot(data, show=False)')
check("fig['terminal_states'] + theme(figure_size=(10, 10))", 'auto')
check("fig['terminal_states'].draw(show=True)", ((10.0, 8.0), 3, 0))
check("plot(data, figsize=(7, 5), save=out / 'a', dpi=50)['terminal_states'] + theme(figure_size=(10, 10))",
      ((10.0, 10.0), 3, 0))
for name in ('terminal_states', 'fate_probabilities'):
    assert Image.open(out / 'a' / (name + '.png')).size == (350, 250)
# Saving an entry in the same cell does not replace the display of the dict.
check("fig = plot(data)\nfig['terminal_states'].save(out / 'b.png', dpi=50)", both)
assert Image.open(out / 'b.png').size == (500, 400)
"""
    result = subprocess.run([sys.executable, '-B', '-c', code, str(tmp_path)],
                            capture_output=True, text=True, timeout=500)
    assert result.returncode == 0, result.stdout + '\n' + result.stderr


def test_ipython_velocity_theme_size_and_single_display(tmp_path):
    """Velocity ggplot/dict-group: one combined display and appended figure_size."""
    code = r"""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from IPython.testing.globalipapp import start_ipython
ip = start_ipython()
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from plotnine import theme
from sctidy.core.tidy_object import sctidy_object
from tests.core.test_figure_save_size import _cells

out = Path(sys.argv[1])
cells = _cells()
cells.obsm['X_umap'] = np.random.default_rng(5).normal(size=(cells.n_obs, 2))
cells.layers['velocity'] = cells.X.copy()
cells.uns['velocity_graph'] = np.eye(cells.n_obs)
cells.obs['velocity_pseudotime'] = cells.obs['velocity_confidence'] = 0.
sc = SimpleNamespace(pl=SimpleNamespace(embedding=lambda data, **kw: kw['ax']))
scv = SimpleNamespace(pl=SimpleNamespace(velocity_embedding_stream=lambda data, **kw: kw['ax']))

events = []
def fake_show(*args, **kwargs):
    assert len(plt.get_fignums()) == 1
    figure = plt.gcf()
    figure.canvas.draw()
    events.append((tuple(round(float(x), 3) for x in figure.get_size_inches()), len(figure.axes)))
plt.show = fake_show
ip.displayhook.compute_format_data = lambda value: ({'text/plain': 'plot'}, {})
ip.displayhook.write_format_data = lambda *args, **kwargs: events.append('auto')

def check(cell, *expected):
    events.clear()
    ip.run_cell(cell).raise_error()
    assert events == list(expected), (cell, events, expected)
    assert 'draw(' in cell or not plt.get_fignums(), cell
    plt.close('all')

ip.user_ns.update(obj=sctidy_object(cells, validate=False), theme=theme, out=out)
with patch.dict(sys.modules, scanpy=sc, scvelo=scv):
    velocity = 'obj.plot_rna_velocity(color="group"'
    check(velocity + ')', ((8.0, 8.0), 1))
    check('fig = ' + velocity + ')', ((8.0, 8.0), 1))
    check('fig', 'auto')
    check(velocity + ') + theme(figure_size=(6, 5))', ((6.0, 5.0), 1))
    check(velocity + ', show=False) + theme(figure_size=(6, 5))', 'auto')
    multi = 'obj.plot_rna_velocity(color=["group", "velocity_confidence"]'
    check(multi + ')', ((8.0, 16.0), 2))
    check(multi + ')["velocity_confidence"] + theme(figure_size=(7, 6))', ((7.0, 6.0), 1))
    check(multi + ', save=out / "plots", dpi=50)', ((8.0, 16.0), 2))
    assert Image.open(out / 'plots' / 'group.png').size == (400, 400)
    assert Image.open(out / 'plots' / 'velocity_confidence.png').size == (400, 400)
    result = 'obj.plot_velocity_result(method="scvelo", annotation_column="group"'
    check(result + ')', ((10.0, 16.0), 4))
    check('fig = ' + result + ')', ((10.0, 16.0), 4))
    check('fig', 'auto')
    check(result + ')["embedding"] + theme(figure_size=(9, 4))', ((9.0, 4.0), 3))
    check(result + ')["stream"] + theme(figure_size=(7, 6))', ((7.0, 6.0), 1))
    check(result + ', show=False)["embedding"]', 'auto')
    check(result + ', save=out / "result", dpi=50)', ((10.0, 16.0), 4))
    assert Image.open(out / 'result' / 'embedding.png').size == (500, 400)
    assert Image.open(out / 'result' / 'stream.png').size == (400, 400)
"""
    result = subprocess.run([sys.executable, '-B', '-c', code, str(tmp_path)],
                            capture_output=True, text=True, timeout=500)
    assert result.returncode == 0, result.stdout + '\n' + result.stderr
