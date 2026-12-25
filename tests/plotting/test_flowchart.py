"""plot_reference_workflow_flowchart on the Agg backend."""
import matplotlib

matplotlib.use('Agg')

import copy  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from sctidy.plotting.flowchart import (  # noqa: E402
    FOOTER, PANELS, plot_reference_workflow_flowchart,
)


def _texts(fig):
    return [t.get_text() for t in fig.axes[0].texts]


def test_default_figure_and_texts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fig = plot_reference_workflow_flowchart(show=False)
    try:
        assert isinstance(fig, Figure)
        assert fig.get_size_inches() == pytest.approx((16.0, 10.0))
        texts = _texts(fig)
        for panel in PANELS:
            assert panel['title'] in texts
            assert panel['subtitle'] in texts
            assert panel['num'] in texts
        assert [t.get_text() for t in fig.texts] == [FOOTER]
        assert list(tmp_path.iterdir()) == []
    finally:
        plt.close(fig)


def test_save_and_show(tmp_path):
    for name in ('flow.pdf', 'flow.png'):
        target = tmp_path / name
        fig = plot_reference_workflow_flowchart(show=False, save=target, dpi=72)
        plt.close(fig)
        assert target.exists() and target.stat().st_size > 0
    with pytest.raises(ValueError):
        plot_reference_workflow_flowchart(show=False, save=tmp_path / 'flow.txt')
    fig = plot_reference_workflow_flowchart(show=True)
    plt.close(fig)


def _panel(num, title, boxes=None, **extra):
    panel = {'num': num, 'title': title, 'subtitle': f'sub {num}',
             'boxes': [('box title', 'box body')] if boxes is None else boxes}
    panel.update(extra)
    return panel


def test_custom_panels_and_footer():
    panels = [_panel('1', 'First'), _panel('2', 'Second', color='sim')]
    original = copy.deepcopy(panels)
    fig = plot_reference_workflow_flowchart(panels=panels, show=False)
    try:
        texts = _texts(fig)
        assert 'First' in texts and 'Second' in texts
    finally:
        plt.close(fig)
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

    fig = plot_reference_workflow_flowchart(show=False, footer='')
    try:
        assert list(fig.texts) == []
    finally:
        plt.close(fig)
    fig = plot_reference_workflow_flowchart(show=False, footer='x')
    try:
        assert [t.get_text() for t in fig.texts] == ['x']
    finally:
        plt.close(fig)
    with pytest.raises(ValueError):
        plot_reference_workflow_flowchart(show=False, footer=123)


def test_figsize_and_font_errors():
    fig = plot_reference_workflow_flowchart(show=False, figsize=(12, 8))
    try:
        assert fig.get_size_inches() == pytest.approx((12.0, 8.0))
    finally:
        plt.close(fig)
    for kwargs in ({'font_size': 0}, {'title_font_size': -1},
                   {'font_size': float('nan')}, {'font_size': True}):
        with pytest.raises(ValueError):
            plot_reference_workflow_flowchart(show=False, **kwargs)
