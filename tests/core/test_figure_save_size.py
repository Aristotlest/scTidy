"""Figures returned by public scTidy functions save above plotnine's 25-inch limit."""
import pickle
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from plotnine import aes, geom_point, ggplot, theme_bw
from plotnine.exceptions import PlotnineError

import sctidy

from sctidy.core._threads import single_threaded
from sctidy.qc.plotting import plot_qc_scatter


def _figure():
    return ggplot(pd.DataFrame({'x': [1, 2], 'y': [1, 2]}), aes('x', 'y')) + geom_point()


@single_threaded
def _public_figure():
    return _figure()


@single_threaded
def _public_figures():
    return [_figure(), {'not': 'a figure'}], {'a': _figure()}


def _png_size(path):
    from PIL import Image
    with Image.open(path) as image:
        return image.size


def test_plain_plotnine_figure_keeps_the_limit(tmp_path):
    with pytest.raises(PlotnineError, match='exceed 25 inches'):
        _figure().save(tmp_path / 'a.png', width=26, height=6, dpi=10, verbose=False)


def test_public_plot_function_saves_wide_figure(tmp_path):
    table = pd.DataFrame({'nCount_RNA': [500, 900, 1500, 2000], 'nFeature_RNA': [200, 400, 600, 800],
                          'pct_mt': [1., 2., 3., 4.], 'is_outlier': [False, False, True, False]})
    p = plot_qc_scatter(table)
    assert isinstance(p, ggplot) and type(p).__name__ == 'ggplot'
    p.save(tmp_path / 'wide.png', width=26, height=6, dpi=10, verbose=False)
    assert _png_size(tmp_path / 'wide.png') == (260, 60)
    (p + theme_bw()).save(tmp_path / 'added.png', width=6, height=30, dpi=10, verbose=False)
    assert _png_size(tmp_path / 'added.png') == (60, 300)


def test_explicit_limitsize_true_keeps_plotnine_check(tmp_path):
    with pytest.raises(PlotnineError, match='exceed 25 inches'):
        _public_figure().save(tmp_path / 'a.png', width=26, height=6, dpi=10, limitsize=True,
                              verbose=False)


def test_figures_inside_returned_containers(tmp_path):
    (first, other), named = _public_figures()
    assert other == {'not': 'a figure'}
    for index, p in enumerate((first, named['a'])):
        p.save(tmp_path / f'{index}.png', width=30, height=4, dpi=10, verbose=False)


def test_returned_figure_unpickles_in_a_new_session(tmp_path):
    data = pickle.dumps(_public_figure())
    path = tmp_path / 'p.png'
    root = str(Path(sctidy.__file__).resolve().parents[1])     # this checkout, not an installed copy
    code = (f'import pickle, sys; sys.path.insert(0, {root!r}); p = pickle.loads({data!r}); '
            f'p.save({str(path)!r}, width=26, height=6, dpi=10, verbose=False)')
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert _png_size(path) == (260, 60)


def _cells(n=40):
    import anndata as ad
    import numpy as np
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({'nCount_RNA': rng.integers(500, 5000, n), 'nFeature_RNA': rng.integers(200, 2000, n),
                        'pct_mt': rng.random(n) * 10, 'is_outlier': rng.random(n) < .1,
                        'group': pd.Categorical(np.repeat(['a', 'b'], n // 2))},
                       index=[f'c{i}' for i in range(n)])
    return ad.AnnData(rng.poisson(2., (n, 3)).astype(float), obs=obs,
                      var=pd.DataFrame(index=['g1', 'g2', 'g3']))


def test_composition_save_uses_width_and_height(tmp_path):
    from plotnine import theme
    from sctidy.qc.plotting import plot_qc_overview
    p = plot_qc_overview(_cells())                     # a plotnine Beside of five panels
    p.draw()                                           # e.g. shown in a notebook before saving
    p.save(tmp_path / 'own.png', dpi=10)                # plotnine 0.15 alone: KeyError here
    assert _png_size(tmp_path / 'own.png') == (220, 46)
    p.save(tmp_path / 'small.png', width=8, height=3, dpi=10)
    assert _png_size(tmp_path / 'small.png') == (80, 30)
    p.save(tmp_path / 'cm.png', width=25.4, height=12.7, units='cm', dpi=10)
    assert _png_size(tmp_path / 'cm.png') == (100, 50)
    p.save(tmp_path / 'wide.png', width=40, height=5, dpi=10)
    assert _png_size(tmp_path / 'wide.png') == (400, 50)
    (p & theme(figure_size=(6, 2))).save(tmp_path / 'theme.png', dpi=10)   # own size kept
    assert _png_size(tmp_path / 'theme.png') == (60, 20)
    with pytest.raises(PlotnineError, match='both width and height'):
        p.save(tmp_path / 'x.png', width=8, dpi=10)
    with pytest.raises(PlotnineError, match='exceed 25 inches'):
        p.save(tmp_path / 'x.png', width=26, height=6, dpi=10, limitsize=True)


def test_faceted_violin_stack_takes_the_requested_size(tmp_path):
    from plotnine import theme
    from sctidy.plotting.expression_violin import plot_sc_violin, prepare_sc_violin
    table = prepare_sc_violin(_cells(), source='X', features=['g1', 'g2', 'g3'],
                              groupby='group')
    p = plot_sc_violin(table, plot_n_columns=2)        # two rows -> scTidy's own Stack
    p.draw()
    p.save(tmp_path / 'violin.png', width=30, height=4, dpi=10)
    assert _png_size(tmp_path / 'violin.png') == (300, 40)
    (p & theme(figure_size=(5, 4))).save(tmp_path / 'theme.png', dpi=10)
    assert _png_size(tmp_path / 'theme.png') == (50, 40)


def _title_color(plot):
    title = plot.theme.themeables.get('plot_title') if plot.theme is not None else None
    return None if title is None else title.properties.get('color')


@single_threaded
def _public_pair():
    return _figure() | _figure()


def test_composition_plus_figure_size_sizes_every_panel(tmp_path):
    from plotnine import element_text, theme
    p = _public_pair() + theme(figure_size=(12, 6), plot_title=element_text(color='red'))
    first, last = list(p)
    assert all(item.theme.themeables['figure_size'].properties['value'] == (12, 6)
               for item in (first, last))
    # the rest of a + theme still goes to the last plot only (plotnine's + semantics)
    assert _title_color(last) == 'red' and _title_color(first) != 'red'
    figure = p.draw()
    boxes = [ax.get_position() for ax in figure.axes]
    assert len(boxes) == 2
    assert boxes[0].width == pytest.approx(boxes[1].width, rel=1e-6)
    assert boxes[0].height == pytest.approx(boxes[1].height, rel=1e-6)
    p.save(tmp_path / 'pair.png', dpi=10)
    assert _png_size(tmp_path / 'pair.png') == (120, 60)
    # a theme without figure_size keeps plotnine's behaviour (last plot only)
    q = _public_pair() + theme(plot_title=element_text(color='red'))
    first, last = list(q)
    assert _title_color(last) == 'red' and _title_color(first) != 'red'
