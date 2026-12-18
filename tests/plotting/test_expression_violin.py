"""Synthetic acceptance for the current combined R violin contract."""
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.stats import mannwhitneyu
from pandas.testing import assert_frame_equal
from sctidy.plotting.expression_violin import plot_expression_violin as violin, prepare_bulk_violin
from sctidy.core.tidy_object import sctidy_object


def fixture():
    x = pd.DataFrame([[1, 2, 4, 7, 4, 9, 12, 13, 20], [0]*9],
                     index=['FREM1', 'Constant'], columns=[f's{i}' for i in range(1, 10)])
    meta = pd.DataFrame({'sample_id': x.columns, 'groups_': np.repeat(['OA', 'Early_RA', 'Late_RA'], 3),
                         'nested': [{'a': [i]} for i in range(9)]})
    return x, meta


PAIRS = [('Early_RA', 'OA'), ('Late_RA', 'OA'), ('Late_RA', 'Early_RA')]


def test_documented_bulk_default_and_explicit_transform():
    # R default log_transform=TRUE: linear (TPM-like) input gets log2(x+1).
    x, meta = fixture()
    default = violin(x, ['FREM1'], groupby='groups_', sample_metadata=meta, comparisons=PAIRS)
    logged = violin(x, ['FREM1'], groupby='groups_', sample_metadata=meta, comparisons=PAIRS,
                    log_transform=True, random_seed=42)
    plain = violin(x, ['FREM1'], groupby='groups_', sample_metadata=meta, comparisons=PAIRS, log_transform=False)
    np.testing.assert_array_equal(default['df'].value, np.log2(x.loc['FREM1'] + 1))
    assert_frame_equal(default['df'], logged['df'])
    np.testing.assert_array_equal(plain['df'].value, x.loc['FREM1'])
    assert default['plot'].labels.y == 'log2(TPM + 1)' and plain['plot'].labels.y == 'Expression'
    np.testing.assert_array_equal(plain['stats'].p_value, default['stats'].p_value)
    np.testing.assert_array_equal(plain['stats'].fdr, default['stats'].fdr)
    assert prepare_bulk_violin(x, meta, ['FREM1'], PAIRS)['log_transform'] is True
    # Ignored for cells, as in R (never applied to Seurat expression).
    a = cells()
    for flag in (True, False):
        r = violin(a, ['FREM1'], groupby='groups_', source='X', log_transform=flag)
        np.testing.assert_array_equal(r['df'].loc[r['df'].feature.eq('FREM1'), 'value'], a.X[:, 0])


def bulk(**kwargs):
    x, m = fixture()
    return violin(x, ['FREM1', 'Constant', 'Missing'], groupby='groups_', sample_metadata=m,
                  comparisons=PAIRS, **kwargs)


def test_multiple_pairs_full_bh_and_actual_endpoints(tmp_path):
    from matplotlib import pyplot as plt
    state = np.random.get_state()
    result = bulk(group_order=['OA', 'Early_RA', 'Late_RA'], plot_n_columns=1, log_transform=True)
    tab, frame, p = result['stats'], result['df'], result['plot']
    assert len(tab) == 9 and len(frame) == 27
    assert frame.group.cat.categories.tolist() == ['OA', 'Early_RA', 'Late_RA']
    x, meta = fixture()
    raw = []
    for a, b in PAIRS:
        raw.append(mannwhitneyu(np.log2(x.loc['FREM1', meta.groups_.eq(a).to_numpy()]+1),
                               np.log2(x.loc['FREM1', meta.groups_.eq(b).to_numpy()]+1),
                               alternative='two-sided', method='asymptotic', use_continuity=True).pvalue)
    np.testing.assert_allclose(tab.p_value[:3], raw)
    order = np.argsort(raw)
    q = np.empty(3)
    q[order] = np.minimum.accumulate((np.array(raw)[order]*9/np.arange(1, 4))[::-1])[::-1].clip(max=1)
    np.testing.assert_allclose(tab.fdr[:3], q)
    assert tab.p_value[3:].isna().all() and tab.fdr[3:].isna().all()
    # R stats carry label_x only; bracket ends are computed in the plot.
    assert 'xmin' not in tab and tab.label_x.tolist() == [1.5, 2, 2.5]*3
    assert tab.label_y[:3].nunique() == 3
    fig = p.draw()
    assert len(fig.axes) == 3
    bracket = p.layers[4].data
    np.testing.assert_allclose(bracket.x, [2, 3, 3]*3)
    np.testing.assert_allclose(bracket.xend, [1, 1, 2]*3)
    file = tmp_path/'bulk.png'
    p.save(file, width=7, height=10, dpi=90, verbose=False)
    assert file.stat().st_size > 1000
    plt.close('all')
    now = np.random.get_state()
    assert state[0] == now[0] and np.array_equal(state[1], now[1]) and state[2:] == now[2:]


def test_reversed_pairs_order_palette_and_detachment():
    x, meta = fixture()
    base = violin(x, ['FREM1'], groupby='groups_', sample_metadata=meta, comparisons=PAIRS)
    changed = violin(x, ['FREM1'], groupby='groups_', sample_metadata=meta.iloc[::-1],
                     comparisons=[p[::-1] for p in PAIRS], group_order=['Late_RA', 'absent'],
                     color_values={'OA': 'red', 'Early_RA': 'blue', 'Late_RA': 'green', 'extra': 'gray'})
    # R 4.6 asymptotic two-sided p = 2 * min(p, 1 - p) depends on the side of z at the last bit.
    np.testing.assert_allclose(base['stats'].p_value, changed['stats'].p_value, rtol=1e-12)
    np.testing.assert_allclose(base['stats'].fdr, changed['stats'].fdr, rtol=1e-12)
    assert changed['df'].group.cat.categories.tolist() == ['Late_RA', 'OA', 'Early_RA']
    changed['sample_metadata'].loc[0, 'nested']['a'].append(99)
    assert meta.loc[0, 'nested'] == {'a': [0]}
    np.testing.assert_array_equal(base['df'].value[:9], np.log2(x.loc['FREM1'] + 1))   # default log2(x+1)
    unnamed = prepare_bulk_violin(x, meta, ['FREM1'], PAIRS, group_order=['Late_RA'],
                                 color_values=['red', 'blue', 'green'])
    assert unnamed['palette'] == {'Late_RA': 'red', 'Early_RA': 'blue', 'OA': 'green'}
    selected = violin(x, ['FREM1'], groupby='groups_', sample_metadata=meta, comparisons=[PAIRS[0]])
    assert set(selected['df'].group) == {'OA', 'Early_RA'}
    thin = x.copy(); thin.iloc[0, :2] = np.nan
    r = violin(thin, ['FREM1'], groupby='groups_', sample_metadata=meta, comparisons=[PAIRS[0]])
    assert r['stats'].testability.tolist() == ['insufficient_samples'] and r['stats'].p_value.isna().all()


def test_cell_saved_bottom_facets_repeat_group_labels(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    from matplotlib.text import Text
    from matplotlib import pyplot as plt

    a = cells()
    a.var_names = ['g1', 'g2']
    a.obs['groups_'] = np.repeat(['A', 'B', 'C'], 3)
    result = violin(a, ['g1', 'g2'], groupby='groups_', source='X', group_order=['B', 'A', 'C'],
                    comparisons=[('A', 'B')], plot_n_columns=2)
    p = result['plot']
    p.draw()
    saved = []
    original_savefig = Figure.savefig

    def capture(figure, *args, **kwargs):
        original_savefig(figure, *args, **kwargs)
        saved.append(figure)

    monkeypatch.setattr(Figure, 'savefig', capture)
    filename = tmp_path/'cell-violin.png'
    p.save(filename, width=10, height=5, dpi=90, verbose=False)
    assert filename.stat().st_size > 1000
    # Inspect the actual saved figure: plotnine saves a deepcopy after draw.
    fig = saved[-1]
    texts = [text.get_text() for text in fig.findobj(Text)]
    # R labs(x = NULL): no x title; the internal x column never leaks.
    assert '_x' not in texts and 'Group' not in texts
    assert {'g1', 'g2', 'Exp_g1', 'Exp_g2'} <= set(texts)        # per-feature titles and y labels
    assert len(fig.axes) == 2
    for ax in fig.axes:
        labels = ax.get_xticklabels()
        assert [text.get_text() for text in labels] == ['B', 'A', 'C']
        assert all(text.get_visible() for text in labels)
        renderer = fig.canvas.get_renderer()
        assert all(fig.bbox.contains(*text.get_window_extent(renderer).get_points().mean(axis=0))
                   for text in labels)
    plt.close('all')


def cells():
    x, meta = fixture()
    obs = pd.DataFrame({'groups_': meta.groups_.to_numpy(), 'score': np.arange(9, dtype=float),
                        'nested': [{'a': [i]} for i in range(9)]}, index=x.columns)
    a = AnnData(x.T.to_numpy(dtype=float), obs=obs, var=pd.DataFrame(index=x.index))
    a.layers['shift'] = a.X + 10
    a.raw = a[:, ::-1].copy()
    return a


def test_sources_facade_no_tests_and_nested_copy(tmp_path):
    from matplotlib import pyplot as plt
    a = cells()
    for obj in [a, sctidy_object(a)]:
        for source in ['X', 'raw', 'layer:shift']:
            r = violin(obj, ['FREM1', 'Constant'], groupby='groups_', source=source, group_order=['Late_RA'], plot_n_columns=2)
            assert r['stats'].empty
            expected = a.X[:, 0] + (10 if source == 'layer:shift' else 0)
            np.testing.assert_array_equal(r['df'].value[:9], expected)
            assert r['df'].cell_id[:9].tolist() == a.obs_names.tolist()
            fig = r['plot'].draw(); assert len(fig.axes) == 2
            r['plot'].save(tmp_path/f'{source.replace(":", "_")}.png', width=8, height=4, verbose=False)
            plt.close('all')
    r = violin(a, ['score'], groupby='groups_', source='obs', comparisons=[('OA', 'Late_RA')])
    np.testing.assert_array_equal(r['df'].value, a.obs.score)
    r['df'].loc[0, 'obs:nested']['a'].append(99)
    assert a.obs.iloc[0]['nested'] == {'a': [0]}
    a.X[0, 0] = np.nan
    r = violin(a, ['FREM1'], groupby='groups_', source='X')
    assert r['df'].value.isna().sum() == 1 and len(r['df']) == 9
    # R 4.6 wilcox.test: constant input with both n < 50 takes the exact branch, p = 1.
    assert (violin(a, ['Constant'], groupby='groups_', source='X', comparisons=[('OA', 'Late_RA')])['stats'].p_value == 1.0).all()


@pytest.mark.parametrize('kwargs', [
    {'plot_n_columns': 0}, {'plot_n_columns': True}, {'plot_n_columns': 1.2},
    {'plot_n_columns': 2**31}, {'point_size': np.inf}, {'point_size': True},
    {'p_value_label_offset': -1}, {'random_seed': -1}, {'random_seed': True},
    {'random_seed': 2**31}, {'group_order': []}, {'group_order': ['OA', 'OA']},
    {'color_values': ['red']}, {'color_values': {'OA': 'red'}},
    {'color_values': {'OA': 'red', 'Early_RA': 'blue', 'Late_RA': 'green', 'extra': 'bad-color'}},
])
def test_invalid_style(kwargs):
    with pytest.raises(ValueError):
        bulk(**kwargs)
    with pytest.raises(ValueError):
        violin(cells(), ['FREM1'], groupby='groups_', source='X', **kwargs)


@pytest.mark.parametrize('pairs', [None, [], [('OA', 'OA')], [('OA', 'Late_RA'), ('Late_RA', 'OA')], [('OA', 'absent')]])
def test_invalid_pairs(pairs):
    x, meta = fixture()
    with pytest.raises(ValueError):
        violin(x, ['FREM1'], groupby='groups_', sample_metadata=meta, comparisons=pairs)
    if pairs is not None:
        with pytest.raises(ValueError):
            violin(cells(), ['FREM1'], groupby='groups_', source='X', comparisons=pairs)


def test_explicit_structure_and_alignment():
    x, m = fixture()
    ref = violin(x, ['FREM1'], groupby='groups_', sample_metadata=m, comparisons=PAIRS)
    for obj, kwargs in [(x.to_numpy(), {'row_names': x.index, 'sample_names': x.columns}),
                        (x.rename_axis('gene').reset_index(), {'gene_column': 'gene'})]:
        r = violin(obj, ['FREM1'], groupby='groups_', sample_metadata=m, comparisons=PAIRS, **kwargs)
        assert_frame_equal(r['stats'], ref['stats'])
    for obj, meta, opts in [(x.to_numpy(), m, {}), (x, m.iloc[:-1], {}),
                            (x, pd.concat([m, m.iloc[:1]]), {}),
                            (x.astype(complex), m, {}), (x, m, {'gene_column': True})]:
        with pytest.raises(ValueError):
            violin(obj, ['FREM1'], groupby='groups_', sample_metadata=meta, comparisons=PAIRS, **opts)
    with pytest.raises(ValueError):
        violin(cells(), ['FREM1'], groupby='groups_')
    a = cells(); a.X[:3, 0] = np.nan
    with pytest.raises(ValueError):
        violin(a, ['FREM1'], groupby='groups_', source='X', comparisons=[('OA', 'Late_RA')])


def test_cell_r_auto_threshold_and_per_feature_bh():
    a = AnnData(np.arange(80, dtype=float).reshape(40, 2),
                obs=pd.DataFrame({'groups_': ['A']*20+['B']*20}, index=[f'c{i}' for i in range(40)]),
                var=pd.DataFrame(index=['g1', 'g2']))
    r = violin(a, ['g1', 'g2'], groupby='groups_', source='X', comparisons=[('A', 'B')])
    expected = mannwhitneyu(a.X[:20, 0], a.X[20:, 0], method='exact').pvalue
    np.testing.assert_allclose(r['stats'].p_value, expected, rtol=1e-12, atol=0)
    np.testing.assert_array_equal(r['stats'].p_value, r['stats'].fdr)


def test_palette_changes_fill_only_and_native_plot_does_not_test(monkeypatch):
    from sctidy.plotting import expression_violin as module
    x, m = fixture()
    a = violin(x, ['FREM1'], groupby='groups_', sample_metadata=m, comparisons=PAIRS)
    b = violin(x, ['FREM1'], groupby='groups_', sample_metadata=m, comparisons=PAIRS,
               color_values=['red', 'green', 'blue'])
    assert_frame_equal(a['stats'], b['stats'])
    assert_frame_equal(a['df'], b['df'])
    table = module.prepare_sc_violin(cells(), source='X', features=['FREM1'], groupby='groups_')
    def forbidden(*args, **kwargs):
        raise AssertionError('plotting must not compute tests')
    monkeypatch.setattr(module, 'compare_sc_violin_groups', forbidden)
    module.plot_sc_violin(table)
    assert violin(cells(), ['FREM1'], groupby='groups_', source='X')['stats'].empty


@pytest.mark.parametrize('mode', ['bulk'])
def test_repeated_draw_resized_save_preserves_facet_order_and_viewport(mode, tmp_path, monkeypatch):
    from matplotlib import pyplot as plt
    from matplotlib.text import Text
    names = [f's{i}' for i in range(12)]
    groups = np.repeat(['A', 'B', 'C'], 4)
    x = np.array([[0, 0, 1, 2, 1, 2, 3, 4, 5, 6, 7, 8],
                  [8, 7, 6, 5, 4, 3, 2, 1, 2, 2, 3, 3], [0]*12], dtype=float)
    pairs = [('A', 'B'), ('A', 'C'), ('B', 'C')]
    order = ['g1', 'g2', 'constant', 'missing'] if mode == 'bulk' else ['g2', 'g1', 'constant']
    if mode == 'bulk':
        r = violin(pd.DataFrame(x, index=['g1', 'g2', 'constant'], columns=names), order, groupby='groups_',
                   sample_metadata=pd.DataFrame({'sample_id': names, 'groups_': groups}),
                   comparisons=pairs, group_order=['C', 'A', 'B'], plot_n_columns=2)
    else:
        a = AnnData(x.T.copy(), obs=pd.DataFrame({'groups_': groups}, index=names),
                    var=pd.DataFrame(index=['g1', 'g2', 'constant']))
        a.layers['twice'] = a.X*2
        r = violin(a, order, groupby='groups_', source='layer:twice', comparisons=pairs,
                   group_order=['C', 'A', 'B'], plot_n_columns=2)
    original_stats, original_df = r['stats'].copy(deep=True), r['df'].copy(deep=True)
    p = r['plot']
    snapshots = []
    draw = type(p).draw

    def checked_draw(self, *, show=False):
        fig = draw(self, show=show)
        fig.canvas.draw()
        assert len(fig.axes) == len(order)
        # R facet_wrap(~facet): the panel label is the feature (or "feature (actual)").
        assert self._build_objs.layout.layout.facet.tolist() == order
        for layer in self.layers:
            if layer._data is not None and 'facet' in layer._data:
                assert isinstance(layer._data.facet.dtype, pd.CategoricalDtype)
                assert layer._data.facet.cat.categories.tolist() == order
                assert layer._data.facet.cat.ordered
        limits = [ax.get_ylim() for ax in fig.axes]
        assert len(set(limits)) > 1  # Independent y scales must survive rebuilding.
        for feature, ax in zip(order, fig.axes):
            assert ax.get_aspect() == 'auto'
            values = r['df'].loc[r['df'].feature.eq(feature), 'value'].dropna()
            if len(values):
                assert ax.get_ylim()[0] < values.min() <= values.max() < ax.get_ylim()[1]
        snapshots.append((fig, limits))
        return fig

    monkeypatch.setattr(type(p), 'draw', checked_draw)
    try:
        first = p.draw()
        second = p.draw()
        assert first is not second
        np.testing.assert_allclose(snapshots[0][1], snapshots[1][1], rtol=0, atol=0)
        for i in range(2):
            path = tmp_path/f'{mode}-{i}.png'
            p.save(path, width=10, height=8, dpi=90, verbose=False)
            saved = snapshots[-1][0]
            assert saved is not first and saved is not second
            np.testing.assert_allclose(saved.get_size_inches(), [10, 8], rtol=0, atol=0)
            np.testing.assert_allclose(snapshots[-1][1], snapshots[0][1], rtol=0, atol=0)
            renderer = saved.canvas.get_renderer()
            viewport = saved.bbox
            for ax in saved.axes:
                tight = ax.get_tightbbox(renderer)
                assert viewport.contains(tight.x0, tight.y0)
                assert viewport.contains(tight.x1, tight.y1)
                assert [t.get_text() for t in ax.get_xticklabels() if t.get_visible()] in ([], ['C', 'A', 'B'])
            strips = [t for t in saved.findobj(Text) if t.get_text() in order]
            assert [t.get_text() for t in strips] == order
            for strip in strips:
                box = strip.get_window_extent(renderer)
                assert viewport.contains(box.x0, box.y0) and viewport.contains(box.x1, box.y1)
                assert not any(box.overlaps(ax.get_window_extent(renderer)) for ax in saved.axes)
            for ax in saved.axes:
                for text in ax.texts:
                    box = text.get_window_extent(renderer)
                    assert viewport.contains(box.x0, box.y0) and viewport.contains(box.x1, box.y1)
                    assert not any(box.overlaps(strip.get_window_extent(renderer)) for strip in strips)
            if mode == 'bulk':
                caption = next(t for t in saved.findobj(Text) if t.get_text().startswith('Each point'))
                cap_box = caption.get_window_extent(renderer)
                assert cap_box.y0 > viewport.y0
                assert cap_box.y1 < min(ax.get_tightbbox(renderer).y0 for ax in saved.axes)
            assert path.stat().st_size > 1000
        assert_frame_equal(r['stats'], original_stats)
        assert_frame_equal(r['df'], original_df)
    finally:
        plt.close('all')


def test_cell_multi_feature_composition_redraw_and_save(tmp_path):
    """R seurat_violin_impl: one ggplot per feature joined by wrap_plots(ncol)."""
    from matplotlib import pyplot as plt
    from plotnine.composition import plot_spacer
    names = [f's{i}' for i in range(12)]
    x = np.array([[0, 0, 1, 2, 1, 2, 3, 4, 5, 6, 7, 8],
                  [8, 7, 6, 5, 4, 3, 2, 1, 2, 2, 3, 3], [0]*12], dtype=float)
    a = AnnData(x.T.copy(), obs=pd.DataFrame({'groups_': np.repeat(['A', 'B', 'C'], 4)}, index=names),
                var=pd.DataFrame(index=['g1', 'g2', 'constant']))
    a.layers['twice'] = a.X*2
    order = ['g2', 'g1', 'constant']
    r = violin(a, order, groupby='groups_', source='layer:twice', comparisons=[('A', 'B'), ('A', 'C'), ('B', 'C')],
               group_order=['C', 'A', 'B'], plot_n_columns=2)
    stats, df = r['stats'].copy(deep=True), r['df'].copy(deep=True)
    rows = r['plot'].items
    assert [len(row.items) for row in rows] == [2, 2] and isinstance(rows[1].items[1], plot_spacer)
    plots = [q for row in rows for q in row.items if not isinstance(q, plot_spacer)]
    assert [q.labels.get('title', None) for q in plots] == order
    try:
        sizes = []
        for i in range(2):
            fig = r['plot'].draw()
            fig.canvas.draw()
            sizes.append([ax.get_ylim() for ax in fig.axes if ax.get_xticklabels()])
            for ax in fig.axes:
                ticks = [t.get_text() for t in ax.get_xticklabels() if t.get_visible()]
                assert ticks in ([], ['C', 'A', 'B'])
            path = tmp_path/f'cell-{i}.png'
            r['plot'].save(path, width=10, height=8, dpi=90, verbose=False)
            assert path.stat().st_size > 1000
        assert sizes[0] == sizes[1] and len(set(sizes[0])) > 1
        assert_frame_equal(r['stats'], stats)
        assert_frame_equal(r['df'], df)
    finally:
        plt.close('all')


def test_bulk_plot_n_columns_none_uses_the_r_default():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = bulk(plot_n_columns=None)
    result['plot'].draw()
