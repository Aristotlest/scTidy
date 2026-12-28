"""plot_reference_workflow_flowchart on the Agg backend."""
import matplotlib

matplotlib.use('Agg')

import copy  # noqa: E402

import pytest  # noqa: E402
from plotnine import ggplot, theme  # noqa: E402

from sctidy.plotting.flowchart import (  # noqa: E402
    FOOTER, PANELS, plot_reference_workflow_flowchart,
)


def _drawn(fig):
    drawn = fig.draw(show=False)
    ax, = drawn.axes
    return drawn, [t.get_text() for t in ax.texts]


def test_default_figure_and_texts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fig = plot_reference_workflow_flowchart(show=False)
    assert isinstance(fig, ggplot)
    drawn, texts = _drawn(fig)
    assert drawn.get_size_inches() == pytest.approx((16.0, 10.0))
    for panel in PANELS:
        assert panel['title'] in texts
        assert panel['subtitle'] in texts
        assert panel['num'] in texts
    assert FOOTER in texts
    assert list(tmp_path.iterdir()) == []


def test_theme_figure_size_and_save(tmp_path):
    fig = plot_reference_workflow_flowchart(show=False)
    drawn = (fig + theme(figure_size=(12, 8))).draw(show=False)
    assert drawn.get_size_inches() == pytest.approx((12.0, 8.0))
    for name in ('flow.pdf', 'flow.png'):
        target = tmp_path / name
        plot_reference_workflow_flowchart(show=False, save=target, dpi=72)
        assert target.exists() and target.stat().st_size > 0
    with pytest.raises(ValueError):
        plot_reference_workflow_flowchart(show=False, save=tmp_path / 'flow.txt')
    plot_reference_workflow_flowchart(show=True)


def _panel(num, title, boxes=None, **extra):
    panel = {'num': num, 'title': title, 'subtitle': f'sub {num}',
             'boxes': [('box title', 'box body')] if boxes is None else boxes}
    panel.update(extra)
    return panel


def test_custom_panels_and_footer():
    panels = [_panel('1', 'First'), _panel('2', 'Second', color='sim')]
    original = copy.deepcopy(panels)
    fig = plot_reference_workflow_flowchart(panels=panels, show=False)
    _, texts = _drawn(fig)
    assert 'First' in texts and 'Second' in texts
    assert panels == original

    with pytest.raises(ValueError):
        plot_reference_workflow_flowchart(panels=[_panel(str(i), f'P{i}') for i in range(3)],
                                          show=False)
    with pytest.raises(ValueError):
        plot_reference_workflow_flowchart(panels=[_panel('1', 'A', color='nope'),
                                                  _panel('2', 'B')], show=False)
    missing_boxes = {'num': '1', 'title': 'A', 'subtitle': 's'}
    with pytest.raises(ValueError):
        plot_reference_workflow_flowchart(panels=[missing_boxes, _panel('2', 'B')], show=False)
    with pytest.raises(ValueError):
        plot_reference_workflow_flowchart(panels=[_panel('1', 'A', boxes=[]),
                                                  _panel('2', 'B')], show=False)

    _, texts = _drawn(plot_reference_workflow_flowchart(show=False, footer=''))
    assert '' not in texts
    _, texts = _drawn(plot_reference_workflow_flowchart(show=False, footer='x'))
    assert 'x' in texts
    with pytest.raises(ValueError):
        plot_reference_workflow_flowchart(show=False, footer=123)


def test_figsize_and_font_errors():
    drawn, _ = _drawn(plot_reference_workflow_flowchart(show=False, figsize=(12, 8)))
    assert drawn.get_size_inches() == pytest.approx((12.0, 8.0))
    for kwargs in ({'font_size': 0}, {'title_font_size': -1},
                   {'font_size': float('nan')}, {'font_size': True}):
        with pytest.raises(ValueError):
            plot_reference_workflow_flowchart(show=False, **kwargs)
