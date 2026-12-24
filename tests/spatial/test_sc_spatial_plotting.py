"""Synthetic numerical, geometry and read-only contracts for spatial plots."""
import tempfile
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.spatial.spatial_plots import prepare_spatial as prepare, plot_spatial as plot
from sctidy.core._adata_utils import _copy_uns
from sctidy.core.tidy_object import sctidy_object


@pytest.fixture
def data():
    obs = pd.DataFrame({'group': pd.Categorical(['b', 'a', 'b', 'a', 'b', 'a'], categories=['a', 'b']),
                        'split': ['s2', 's1', 's2', 's1', 's2', 's1'],
                        'score': [0., 1., 2., 3., 4., 5.],
                        'xx': [0., 1., 2., 0., 1., 2.], 'yy': [0., 0., 0., 1., 1., 1.],
                        'nested': [{'items': [i]} for i in range(6)]}, index=[f'c{i}' for i in range(6)])
    a = ad.AnnData(sparse.csr_matrix(np.array([[0., 10.], [1, 11], [2, 12], [3, 13], [4, 14], [5, 15]])),
                   obs=obs, var=pd.DataFrame(index=['g1', 'g2']))
    a.layers['twice'] = a.X * 2
    a.raw = ad.AnnData(np.column_stack([np.arange(6) + 100, np.arange(6) + 200]),
                      obs=pd.DataFrame(index=a.obs_names), var=pd.DataFrame(index=['g2', 'g1']))
    a.obsm['spatial'] = a.obs[['xx', 'yy']].copy()
    a.uns['model'] = {'nested': [1, {'a': np.array([2., 3.])}]}
    return a


def prep(data, **kwargs):
    return prepare(data, coordinate_key='spatial', **kwargs)


def render(p):
    with tempfile.TemporaryDirectory() as tmp:
        try:
            fig = p.draw()
            fig.canvas.draw()
            assert len(fig.axes) > 0
            path = Path(tmp) / 'spatial.png'
            p.save(path, verbose=False)
            assert path.stat().st_size > 100
            return fig
        finally:
            plt.close('all')


@pytest.mark.parametrize('source,expected', [('X', np.arange(6)), ('layer:twice', np.arange(6)*2),
                                            ('raw', np.arange(6)+200), ('obs', np.arange(6))])
def test_source_oracles(data, source, expected):
    p = prep(data, features='score' if source == 'obs' else 'g1', source=source)
    f = next(iter(p['panels'].values()))['df']
    np.testing.assert_array_equal(f.ColorValue, expected)
    assert f.selected.all() and f.loc[0, 'ColorValue'] == expected[0]
    assert list(f.cell_id) == list(data.obs_names)
    np.testing.assert_array_equal(f[['x', 'y']], data.obsm['spatial'])


def test_coordinate_columns_and_facade(data):
    expected = prep(data, cell_type_column='group')
    facade = sctidy_object(data)
    got = prepare(facade, coordinate_columns=['xx', 'yy'], cell_type_column='group')
    pd.testing.assert_frame_equal(got['panels']['group']['df'], expected['panels']['group']['df'])
    render(plot(got, y_direction='up'))


def test_multifeature_split_common_scale_and_clipping(data):
    p = prep(data, features=['g2', 'g1'], source='X', split_by='split', order=True)
    assert list(p['panels']) == ['g2', 'g1']
    before = _copy_uns(p)
    composition = plot(p, y_direction='down', plot_n_columns=2, expression_range=[1, 4],
                       expression_colors=['black', 'yellow'])
    render(composition)
    assert composition.dims == (1, 2)
    assert [q.labels.title for q in composition.panel_plots] == ['g2', 'g1']
    with pytest.raises(ValueError, match='several features'):     # R ignores title here
        plot(p, y_direction='down', title='Spatial')
    for key in p['panels']:
        pd.testing.assert_frame_equal(p['panels'][key]['df'], before['panels'][key]['df'])
    single = prep(data, features='g1', source='X', split_by='split', order=True)
    q = plot(single, y_direction='up', expression_range=[1, 4])
    fig = render(q)
    scale = q.scales.get_scales('color')
    assert tuple(scale.limits) == (1, 4)
    assert len(fig.axes) == 2
    colors = scale.map([0, 1, 4, 5])
    assert colors[0] == colors[1] and colors[2] == colors[3]
    np.testing.assert_array_equal(q.data.ColorValue, np.arange(6))
    q2 = plot(single, y_direction='up')
    q2.draw()
    try:
        # One scale is trained on the union of both split facets.
        assert q2._build_objs.scales.get_scales('color').final_limits == (0., 5.)
    finally:
        plt.close('all')


def test_palette(data):
    from sctidy.plotting.palettes import sctidy_palette

    p = prep(data, cell_type_column='group', split_by='split')
    q = plot(p, y_direction='up', color_values={'b': '#ff0000'})
    render(q)
    mapped = q.scales.get_scales('color').map(['a', 'b'])
    assert mapped[1] == '#ff0000' and mapped[0] != '#ff0000'
    q2 = plot(p, y_direction='up')
    levels = list(q2.data.ColorValue.cat.categories)
    defaults = sctidy_palette(len(levels), 'topic_regulatory')
    assert list(q2.scales.get_scales('color').map(levels)) == defaults
    assert mapped[0] == defaults[levels.index('a')]
    for bad in ({'z': 'red'}, {'a': 'notacolor'}, ['red'], {'': 'red'}, 'red', []):
        with pytest.raises(ValueError):
            plot(p, y_direction='up', color_values=bad)
    with pytest.warns(UserWarning, match='names not present in plotted categories: unknown'):
        plot(p, y_direction='up', color_values={'a': 'red', 'unknown': 'blue'})
    render(plot(p, y_direction='up', color_values=['blue', 'red']))


def test_sampling_and_rng(data):
    state = np.random.get_state()
    a = prep(data, features='g1', source='X', max_cell_count=3, random_seed=12)
    b = prep(data, features=['g1', 'g2'], source='X', max_cell_count=3, random_seed=12)
    # R: set.seed(12); sample(6, 3) == c(2, 6, 4)
    expected = np.zeros(6, bool)
    expected[[1, 5, 3]] = True
    for panel in [a['panels']['g1'], *b['panels'].values()]:
        np.testing.assert_array_equal(panel['df'].sampled, expected)
        assert panel['df'].sample_order.tolist() == [-1, 0, -1, 2, -1, 1]
        assert len(panel['df']) == 6
    # points are drawn in R's sampled order
    assert plot(a, y_direction='up').data.cell_id.tolist() == ['c1', 'c5', 'c3']
    after = np.random.get_state()
    assert state[0] == after[0] and state[2:] == after[2:]
    np.testing.assert_array_equal(state[1], after[1])


def test_deep_detachment_and_no_mutation(data):
    obs = _copy_uns(data.obs)
    uns = _copy_uns(data.uns)
    raw = data.raw.X.copy()
    x, layer, coords = data.X.copy(), data.layers['twice'].copy(), data.obsm['spatial'].copy()
    p = prep(sctidy_object(data), cell_type_column='group')
    q = plot(p, y_direction='down')
    render(q)
    pd.testing.assert_frame_equal(data.obs, obs)
    pd.testing.assert_frame_equal(data.obsm['spatial'], coords)
    np.testing.assert_array_equal(data.raw.X, raw)
    assert (data.X != x).nnz == 0 and (data.layers['twice'] != layer).nnz == 0
    np.testing.assert_array_equal(data.uns['model']['nested'][1]['a'], uns['model']['nested'][1]['a'])
    p['metadata'].iloc[0]['nested']['items'].append(90)
    p['panels']['group']['df'].iloc[1]['obs:nested']['items'].append(91)
    q.data.iloc[2]['obs:nested']['items'].append(92)
    pd.testing.assert_frame_equal(data.obs, obs)
    assert p['panels']['group']['df'].iloc[0]['obs:nested']['items'] == [0]
    assert p['metadata'].iloc[1]['nested']['items'] == [1]
    assert p['panels']['group']['df'].iloc[2]['obs:nested']['items'] == [2]


def test_invalid_rows_retained(data):
    data.obsm['spatial'].iloc[1, 0] = np.inf
    data.obs.loc['c2', 'score'] = np.nan
    data.obs.loc['c3', 'split'] = None
    data.obs.loc['c4', 'split'] = ''
    p = prep(data, features='score', source='obs', split_by='split')
    f = p['panels']['score']['df']
    # R keeps missing / blank split values (an "NA" and a "" facet); rows only
    # need finite coordinates and values.
    assert list(f.selected) == [True, False, False, True, True, True]
    assert list(f.valid_split) == [True, True, True, False, True, True]
    assert f.Split.cat.categories.tolist() == ['', 's1', 's2']
    assert not f.loc[1, 'valid_coordinates'] and not f.loc[2, 'valid_color']
    assert len(f) == len(data.obs)
    assert f.loc[0, 'ColorValue'] == 0
    q = plot(p, y_direction='up')
    assert list(q.data.cell_id) == ['c0', 'c3', 'c4', 'c5']
    fig = render(q)
    assert len(fig.axes) == 4
    data.X = np.array([[0., 1.], [np.inf, 2.], [np.nan, 3.], [2., 4.], [3., 5.], [4., 6.]])
    f = prep(data, features='g1', source='X')['panels']['g1']['df']
    assert not f.loc[1:2, 'valid_color'].any() and f.loc[0, 'selected']
    data.obs.loc['c0', 'group'] = None
    data.obs['group'] = data.obs.group.astype(object)
    data.obs.loc['c5', 'group'] = ''
    f = prep(data, cell_type_column='group')['panels']['group']['df']
    assert not f.loc[[0, 5], 'selected'].any()


@pytest.mark.parametrize('kwargs', [dict(), dict(coordinate_key='missing'),
    dict(coordinate_key='spatial', coordinate_columns=['xx', 'yy']),
    dict(coordinate_columns=['xx']), dict(coordinate_columns=['xx', 'no']),
    dict(coordinate_key='spatial', features='g1'),
    dict(coordinate_key='spatial', features='g1', source='bad'),
    dict(coordinate_key='spatial', features=['g1', 'g1'], source='X'),
    dict(coordinate_key='spatial', features='nested', source='obs'),
    dict(coordinate_key='spatial', cell_type_column='group', source='X'),
    dict(coordinate_key='spatial', cell_type_column='group', order=1),
    dict(coordinate_key='spatial', cell_type_column='group', max_cell_count=0),
    dict(coordinate_key='spatial', cell_type_column='group', max_cell_count=True),
    dict(coordinate_key='spatial', cell_type_column='group', random_seed=-1),
    dict(coordinate_key='spatial', cell_type_column='group', split_by='no')])
def test_invalid_prepare(data, kwargs):
    with pytest.raises((ValueError, TypeError)):
        prepare(data, **kwargs)


@pytest.mark.parametrize('kwargs', [dict(y_direction='auto'), dict(y_direction='up', point_size=0),
    dict(y_direction='up', point_alpha=0), dict(y_direction='up', point_alpha=1.1),
    dict(y_direction='up', point_size=True), dict(y_direction='up', title=1),
    dict(y_direction='up', plot_n_columns=0), dict(y_direction='up', expression_range=[0, 1]),
    dict(y_direction='up', image=np.zeros((2, 2, 3))),
    dict(y_direction='up', image_extent=(0, 1, 0, 1))])
def test_invalid_plot(data, kwargs):
    p = prep(data, cell_type_column='group')
    with pytest.raises(ValueError):
        plot(p, **kwargs)


@pytest.mark.parametrize('values', [[0, 0], [0, np.inf], [0], ['a', 'b'], [False, True]])
def test_invalid_clipping(data, values):
    with pytest.raises(ValueError):
        plot(prep(data, features='g1', source='X'), y_direction='up', expression_range=values)


def test_empty_and_all_invalid(data):
    with pytest.raises(ValueError, match='(?i)no valid'):
        prep(data[:0].copy(), cell_type_column='group')
    data.obsm['spatial'].iloc[:, :] = np.nan
    with pytest.raises(ValueError, match='No valid'):
        prep(data, cell_type_column='group')


@pytest.mark.parametrize('direction', ['up', 'down'])
def test_image_geometry_orientation(data, direction):
    # Red/green top row, blue/white bottom row, rectangular world extent.
    image = np.array([[[1., 0, 0], [0, 1, 0]], [[0, 0, 1], [1, 1, 1]]])
    before = image.copy()
    p = prep(data, cell_type_column='group')
    q = plot(p, y_direction=direction, image=image, image_extent=(0, 4, 0, 2))
    fig = render(q)
    ax = fig.axes[0]
    artist = ax.images[0]
    np.testing.assert_array_equal(artist.get_array(), image)
    assert artist.origin == 'upper'
    x0, x1, y0, y1 = artist.get_extent()
    assert (x0, x1) == (0, 4)
    assert (y0, y1) == ((0, 2) if direction == 'up' else (-2, 0))
    assert ax.get_xlim() == (0, 4)
    assert ax.get_ylim() == ((0, 2) if direction == 'up' else (-2, 0))
    # Equal physical lengths per coordinate unit, not merely an aspect flag.
    a, b, c = ax.transData.transform([[0, 0], [1, 0], [0, 1]])
    np.testing.assert_allclose(np.linalg.norm(b-a), np.linalg.norm(c-a), rtol=1e-6)
    # Row zero maps to the display top; y=0 is top only in down mode.
    offset = np.asarray(ax.collections[0].get_offsets())
    assert offset[0, 1] == 0
    top = ax.transData.transform([0, y1])[1]
    point = ax.transData.transform(offset[0])[1]
    assert (np.isclose(point, top)) == (direction == 'down')
    np.testing.assert_array_equal(image, before)
    # Numerical raster oracle: center of each quadrant away from all spots.
    rgba = np.asarray(fig.canvas.buffer_rgba())
    height = rgba.shape[0]
    for row, world_y in enumerate(([1.5, .5] if direction == 'up' else [-.5, -1.5])):
        for col, world_x in enumerate([1., 3.]):
            px, py = ax.transData.transform([world_x, world_y])
            np.testing.assert_array_equal(rgba[height - 1 - int(py), int(px), :3], image[row, col] * 255)
    q2 = plot(prep(data, features='g1', source='X', split_by='split'), y_direction=direction,
              image=image, image_extent=(0, 4, 0, 2))
    fig2 = render(q2)
    assert len(fig2.axes) == 2 and all(len(a.images) == 1 for a in fig2.axes), [len(a.images) for a in fig2.axes]


@pytest.mark.parametrize('direction', ['up', 'down'])
@pytest.mark.parametrize('features', [['g1'], ['g1', 'g2']])
def test_repeated_save_raster_and_physical_geometry(data, tmp_path, direction, features):
    from PIL import Image
    from plotnine import ggplot
    image = np.array([[[1., 0, 0], [0, 1, 0]],
                      [[0, 0, 1], [1, 1, 1]]])

    title = 'Unique spatial title' if len(features) == 1 else None

    def make_plot():
        return plot(prep(data, features=features, source='X', split_by='split'),
                    y_direction=direction, title=title,
                    image=image, image_extent=(0, 4, 0, 2), plot_n_columns=2)

    q = make_plot()
    try:
        first = q.draw()
        first.canvas.draw()
        q.draw().canvas.draw()
        for size in [(5, 5), (8, 4)]:
            actual = tmp_path / f'repeated-{size[0]}.png'
            expected = tmp_path / f'fresh-{size[0]}.png'
            q.save(actual, width=size[0], height=size[1], dpi=80, verbose=False)
            make_plot().save(expected, width=size[0], height=size[1], dpi=80,
                             verbose=False)
            with Image.open(actual) as a, Image.open(expected) as b:
                assert a.size == (size[0] * 80, size[1] * 80)
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        # Inspect the figure that is actually saved, after the save renderer
        # has performed layout; a pre-save aspect flag is not an oracle.
        if isinstance(q, ggplot):
            view = q.save_helper(tmp_path / 'geometry.png', width=5, height=5,
                                 dpi=80, verbose=False)
            view.figure.savefig(**view.kwargs)
            fig = view.figure
        else:
            from plotnine import theme
            q += theme(figure_size=(5, 5), dpi=80)
            fig = q.draw()
            fig.savefig(tmp_path / 'geometry.png')
        assert len(fig.axes) == 2 * len(features)
        expected_titles = [title] if title else features
        assert sorted(t.get_text() for t in fig.texts if t.get_text() in expected_titles) == expected_titles
        for ax in fig.axes:
            assert len(ax.images) == 1
            assert len(ax.collections) == 1
            a, b, c = ax.transData.transform([[0, 0], [1, 0], [0, 1]])
            np.testing.assert_allclose(np.linalg.norm(b-a), np.linalg.norm(c-a), rtol=1e-6)
        # Whole-raster equality above includes title and colorbar artists,
        # which are figure-level offsetboxes rather than additional axes.
    finally:
        plt.close('all')


@pytest.fixture
def mapped(data):
    data.obs['library'] = ['left'] * 3 + ['right'] * 3
    data.obsm['spatial'].iloc[3:, :] += 100
    image = np.array([[[1., 0, 0], [0, 1, 0]], [[0, 0, 1], [1, 1, 1]]])
    mapping = {
        'left-hires': dict(library='left', coordinate_unit='pixel', y_direction='up',
                           image=image, image_extent=(0, 4, 0, 2)),
        'right-hires': dict(library='right', coordinate_unit='micrometer', y_direction='down',
                            image=1-image, image_extent=(100, 104, 100, 102)),
        'left-other': dict(library='left', coordinate_unit='pixel', y_direction='down',
                           image=image, image_extent=(0, 4, 0, 2))}
    return mapping


def test_mapping_full_rows_sources_and_detachment(data, mapped):
    before_obs = _copy_uns(data.obs)
    before_xy = data.obsm['spatial'].copy()
    before_x = data.X.copy()
    data.obs.loc['c1', 'score'] = np.nan
    p = prep(sctidy_object(data), library_column='library', image_mapping=mapped,
             features=['score', 'xx'], source='obs', split_by='split')
    assert list(p['image_mapping']) == list(mapped)
    assert len(p['metadata']) == 6
    f = p['panels']['score']['df']
    assert len(f) == 6 and f.loc[0, 'ColorValue'] == 0
    assert np.isnan(f.loc[1, 'ColorValue']) and not f.loc[1, 'selected']
    np.testing.assert_array_equal(f.Library, data.obs.library)
    np.testing.assert_array_equal(f[['x', 'y']], before_xy)
    p['metadata'].iloc[0]['nested']['items'].append(99)
    p['image_mapping']['left-hires']['image'][:] = .5
    assert mapped['left-hires']['image'][0, 0, 0] == 1
    mapped['right-hires']['image'][:] = .25
    assert p['image_mapping']['right-hires']['image'][0, 0, 0] == 0
    assert data.obs.iloc[0]['nested']['items'] == [0]
    pd.testing.assert_frame_equal(data.obs.drop(columns='score'), before_obs.drop(columns='score'))
    pd.testing.assert_frame_equal(data.obsm['spatial'], before_xy)
    assert (data.X != before_x).nnz == 0


@pytest.mark.parametrize('source,expected', [('X', np.arange(6)), ('layer:twice', np.arange(6)*2),
                                            ('raw', np.arange(6)+200)])
def test_mapping_sources_sampling_rng(data, mapped, source, expected):
    state = np.random.get_state()
    p = prep(data, library_column='library', image_mapping=mapped, features=['g1', 'g2'],
             source=source, max_cell_count=4, random_seed=7)
    sample = np.zeros(6, bool)
    sample[[1, 2, 4, 3]] = True                     # R: set.seed(7); sample(6, 4) == c(2, 3, 5, 4)
    np.testing.assert_array_equal(p['panels']['g1']['df'].sampled, sample)
    np.testing.assert_array_equal(p['panels']['g1']['df'].ColorValue, expected)
    np.testing.assert_array_equal(p['panels']['g2']['df'].sampled, sample)
    after = np.random.get_state()
    np.testing.assert_array_equal(state[1], after[1])
    assert state[2:] == after[2:]


def test_mapping_render_geometry_scale_split_and_save(data, mapped, tmp_path):
    p = prep(data, library_column='library', image_mapping=mapped,
             features=['g1', 'g2'], source='X', split_by='split', order=True)
    before = _copy_uns(p)
    q = plot(p, plot_n_columns=3)
    try:
        fig = q.draw()
        fig.canvas.draw()
        assert len(fig.axes) == 12
        for child in [child for row in q for child in row]:
            assert child.data.Library.nunique() == 1
            assert child.scales.get_scales('color').limits in [(0., 5.), (10., 15.)]
        for i, ax in enumerate(fig.axes):
            # Two splits per image, three images per feature.
            registration = list(mapped.values())[(i // 2) % 3]
            xmin, xmax, ymin, ymax = registration['image_extent']
            assert ax.get_xlim() == (xmin, xmax)
            assert ax.get_ylim() == ((ymin, ymax) if registration['y_direction'] == 'up' else (-ymax, -ymin))
            assert len(ax.images) == len(ax.collections) == 1
            np.testing.assert_array_equal(ax.images[0].get_array(), registration['image'])
            a, b, c = ax.transData.transform([[0, 0], [1, 0], [0, 1]])
            np.testing.assert_allclose(np.linalg.norm(b-a), np.linalg.norm(c-a), rtol=1e-6)
        q.draw().canvas.draw()
        from PIL import Image
        for name, obj in [('repeated', q), ('fresh', plot(p, plot_n_columns=3))]:
            obj.save(tmp_path / f'{name}.png', width=9, height=6, dpi=60, verbose=False)
        with Image.open(tmp_path / 'repeated.png') as a, Image.open(tmp_path / 'fresh.png') as b:
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    finally:
        plt.close('all')
    for name in p['panels']:
        pd.testing.assert_frame_equal(p['panels'][name]['df'], before['panels'][name]['df'])


def test_mapping_categorical_palette_and_coordinate_only(data, mapped):
    mapped['left-hires'].pop('image')
    mapped['left-hires'].pop('image_extent')
    p = prep(data, library_column='library', image_mapping=mapped, cell_type_column='group')
    q = plot(p, color_values={'b': 'red'})
    render(q)
    children = [child for row in q for child in row]
    colors = [child.scales.get_scales('color').map(['a', 'b']) for child in children]
    assert colors[0] == colors[1] == colors[2]
    assert colors[0][1] == 'red'
    for args in [dict(y_direction='up'), dict(title=2), dict(image=np.zeros((2, 2, 3))),
                 dict(expression_range=(0, 1)), dict(plot_n_columns=True)]:
        with pytest.raises(ValueError):
            plot(p, **args)


@pytest.mark.parametrize('bad', ['missing-library', 'missing-map', 'uncovered', 'unknown-library',
                                'missing-unit', 'bad-direction', 'missing-extent', 'bad-extent',
                                'unknown-field', 'missing-label', 'empty-label', 'empty-map'])
def test_mapping_invalid_contract(data, mapped, bad):
    args = dict(library_column='library', image_mapping=mapped, cell_type_column='group')
    if bad == 'missing-library': args.pop('library_column')
    elif bad == 'missing-map': args.pop('image_mapping')
    elif bad == 'uncovered': mapped.pop('right-hires')
    elif bad == 'unknown-library': mapped['right-hires']['library'] = 'missing'
    elif bad == 'missing-unit': mapped['right-hires'].pop('coordinate_unit')
    elif bad == 'bad-direction': mapped['right-hires']['y_direction'] = 'auto'
    elif bad == 'missing-extent': mapped['right-hires'].pop('image_extent')
    elif bad == 'bad-extent': mapped['right-hires']['image_extent'] = (1, 0, 0, 1)
    elif bad == 'unknown-field': mapped['right-hires']['scale_factor'] = 2
    elif bad == 'missing-label': data.obs.loc['c0', 'library'] = None
    elif bad == 'empty-label': data.obs.loc['c0', 'library'] = ' '
    elif bad == 'empty-map': args['image_mapping'] = {}
    with pytest.raises(ValueError):
        prep(data, **args)


def test_mapping_constant_feature_and_single_registration(data, mapped):
    data.obs['score'] = 0.
    p = prep(data, library_column='library', image_mapping=mapped, features='score', source='obs')
    render(plot(p))
    one = data[:3].copy()
    p = prep(one, library_column='library', image_mapping={'left-hires': mapped['left-hires']},
             features='g1', source='X')
    from plotnine import ggplot
    q = plot(p)
    assert isinstance(q, ggplot)
    assert set(q.data.Library) == {'left'}
    render(q)


def test_mapping_missing_rows_and_palette_errors(data, mapped):
    data.obsm['spatial'].iloc[1, 0] = np.inf
    data.obs.loc['c4', 'split'] = None
    p = prep(data, library_column='library', image_mapping=mapped,
             cell_type_column='group', split_by='split')
    assert len(p['panels']['group']['df']) == 6
    df = p['panels']['group']['df']
    assert not df.loc[1, 'selected'] and df.loc[4, 'selected'] and not df.loc[4, 'valid_split']
    render(plot(p, color_values=['blue', 'red']))
    for kwargs in [dict(color_values={'missing': 'red'}), dict(color_values=['red']),
                   dict(color_values={'a': 'notacolor'})]:
        with pytest.raises(ValueError):
            plot(p, **kwargs)
    p = prep(data, library_column='library', image_mapping=mapped, features='g1', source='X')
    q = plot(p, expression_range=(1, 4), expression_colors=['black', 'yellow'])
    render(q)
    for child in [child for row in q for child in row]:
        scale = child.scales.get_scales('color')
        assert tuple(scale.limits) == (1, 4)
        assert scale.map([0, 1, 4, 5])[0] == scale.map([0, 1, 4, 5])[1]


def test_mapping_empty_library_feature_rejected(data, mapped):
    data.obs.loc[['c3', 'c4', 'c5'], 'score'] = np.nan
    with pytest.raises(ValueError, match='right-hires'):
        prep(data, library_column='library', image_mapping=mapped, features='score', source='obs')


@pytest.mark.parametrize('image,extent', [(np.zeros((2, 2)), (0, 1, 0, 1)),
    (np.full((2, 2, 3), 2.), (0, 1, 0, 1)), (np.full((2, 2, 3), np.nan), (0, 1, 0, 1)),
    (np.zeros((2, 2, 3)), (1, 0, 0, 1)), (np.zeros((2, 2, 3)), (0, 1, 0, np.inf))])
def test_invalid_image(data, image, extent):
    with pytest.raises(ValueError):
        plot(prep(data, cell_type_column='group'), y_direction='up', image=image, image_extent=extent)


# ---------------------------------------------------------------- native Visium image path
@pytest.fixture
def visium(data):
    data.obsm['spatial'] = np.array([[10., 20], [30, 20], [50, 20], [10, 60], [30, 60], [50, 60]])
    image = np.zeros((8, 12, 3))
    image[:4, :, 0] = 1.                                   # top half red, bottom half black
    data.uns['spatial'] = {'lib': {'images': {'lowres': image, 'hires': np.ones((16, 24, 3))},
                                   'scalefactors': {'tissue_lowres_scalef': .1, 'tissue_hires_scalef': .2,
                                                    'spot_diameter_fullres': 15.}}}
    return data


def test_spatial_legend_defaults_and_object_forwarding(visium):
    options = dict(features='g1', source='X')
    fallback = prep(visium, **options)
    assert plot(fallback, y_direction='up', show=False).theme.getp('legend_position') == 'right'
    options['visium'] = {'library_id': 'lib'}
    obj = sctidy_object(visium)
    default = obj.plot_spatial(**options, show=False)
    assert default.theme.getp('legend_position') == 'top'
    assert plot(default.prepared, legend_position=None, show=False).theme.getp('legend_position') == 'top'
    override = obj.plot_spatial(**options, legend_position='right', show=False)
    assert override.theme.getp('legend_position') == 'right'
    for bad in ('middle', '', 1, ['top']):
        with pytest.raises(ValueError, match="legend_position.*'none'.*hide.*None.*default"):
            plot(default.prepared, legend_position=bad, show=False)


@pytest.mark.parametrize('position', ['right', 'left', 'top', 'bottom', 'none'])
def test_visium_legend_override_on_every_panel(visium, position):
    prepared = prep(visium, features='g1', source='X', split_by='split', visium={'library_id': 'lib'})
    result = plot(prepared, legend_position=position, show=False)
    assert [p.theme.getp('legend_position') for p in result.panel_plots] == [position, position]
    assert [p.theme.getp('legend_position') for row in result for p in row] == [position, position]


@pytest.mark.parametrize('position', [None, 'right', 'left', 'top', 'bottom', 'none'])
def test_visium_mixed_visible_and_hidden_panels_keep_hidden_guides(visium, monkeypatch, position):
    from plotnine import theme
    from sctidy.spatial import spatial_plots

    prepared = prep(visium, features=['g1', 'g2'], source='X', visium={'library_id': 'lib'})
    original = spatial_plots._plot_visium

    # Visium normally shows both guides. Hide one before wrapping the real
    # panels so that plot_spatial applies its output options to a mixed grid.
    def make_one_hidden(prepared, panel, *args, **kwargs):
        result = original(prepared, panel, *args, **kwargs)
        if panel['color_name'] == 'g2':
            result += theme(legend_position='none')
        return result

    monkeypatch.setattr(spatial_plots, '_plot_visium', make_one_hidden)
    options = {} if position is None else {'legend_position': position}
    result = plot(prepared, show=False, **options)
    expected = [position or 'top', 'none']
    assert [p.theme.getp('legend_position') for p in result.panel_plots] == expected
    assert [p.theme.getp('legend_position') for row in result for p in row] == expected


def test_visium_coordinates_spots_image_and_render(visium, tmp_path):
    before = visium.copy()
    image_before = visium.uns['spatial']['lib']['images']['lowres'].copy()
    p = prep(visium, cell_type_column='group', visium={'library_id': 'lib'})
    f = p['panels']['group']['df']
    np.testing.assert_allclose(f[['x', 'y']], visium.obsm['spatial'] * .1)
    assert p['visium']['radius'] == 15 * .1 / 12
    q = plot(p)
    geom = q.layers[0].geom
    assert type(geom).__name__ == 'geom_spatial' and geom.image_extent == (0, 12, -8, 0)
    assert geom.spot_size_npc == pytest.approx(15 * .1 / 12 * 1.6)
    hires = plot(prep(visium, features='g1', source='X', visium={'library_id': 'lib', 'image_scale': 'hires',
                                                              'pt_size_factor': 2.}))
    assert hires.layers[0].geom.image_extent == (0, 24, -16, 0)
    assert hires.layers[0].geom.spot_size_npc == pytest.approx(15 * .2 / 24 * 2.)
    assert hires.theme.getp('legend_position') == 'top' and q.theme.getp('legend_position') == 'right'
    fig = render(q)
    ax = fig.axes[0]
    assert len(ax.images) == 1 and tuple(ax.images[0].get_extent()) == (0, 12, -8, 0)
    spots = ax.collections[0]
    assert type(spots).__name__ == 'EllipseCollection' and spots._units == 'width'
    np.testing.assert_allclose(spots._widths, .75 * geom.spot_size_npc * .5)   # matplotlib stores half widths
    np.testing.assert_allclose(spots.get_offsets(), np.column_stack([f.x, -f.y]))
    assert ax.get_ylim()[0] < -6 < -2 < ax.get_ylim()[1]                       # y reversed
    split = plot(prep(visium, cell_type_column='group', split_by='split', visium={'library_id': 'lib'}))
    assert [s.labels.title for s in split.panel_plots] == ['s2', 's1'] and split.dims == (1, 2)
    split.save(tmp_path / 'split.png', width=6, height=3, dpi=50, verbose=False)
    assert (tmp_path / 'split.png').stat().st_size > 100
    pd.testing.assert_frame_equal(visium.obs, before.obs)
    np.testing.assert_array_equal(visium.uns['spatial']['lib']['images']['lowres'], image_before)


@pytest.mark.parametrize('bad', ['two-libraries', 'unknown-library', 'no-scalefactor', 'bad-scale',
                                 'bad-factor', 'unknown-key', 'columns', 'order', 'mapping',
                                 'nonfinite', 'missing-category', 'blank-split'])
def test_visium_prepare_rejections(visium, bad):
    kw = dict(coordinate_key='spatial', cell_type_column='group', visium={'library_id': 'lib'})
    if bad == 'two-libraries':
        visium.uns['spatial']['other'] = visium.uns['spatial']['lib']
    elif bad == 'unknown-library':
        kw['visium'] = {'library_id': 'nope'}
    elif bad == 'no-scalefactor':
        del visium.uns['spatial']['lib']['scalefactors']['spot_diameter_fullres']
    elif bad == 'bad-scale':
        kw['visium'] = {'library_id': 'lib', 'image_scale': 'fullres'}
    elif bad == 'bad-factor':
        kw['visium'] = {'library_id': 'lib', 'pt_size_factor': 0}
    elif bad == 'unknown-key':
        kw['visium'] = {'library_id': 'lib', 'crop': False}
    elif bad == 'columns':
        kw.pop('coordinate_key'); kw['coordinate_columns'] = ['xx', 'yy']
    elif bad == 'order':
        kw['order'] = True
    elif bad == 'mapping':
        kw.update(library_column='split', image_mapping={'a': {}})
    elif bad == 'nonfinite':
        visium.obsm['spatial'][2, 0] = np.nan
    elif bad == 'missing-category':
        visium.obs.loc['c2', 'group'] = None
    elif bad == 'blank-split':
        visium.obs.loc['c2', 'split'] = ''
        kw['split_by'] = 'split'
    with pytest.raises(ValueError):
        prepare(visium, **kw)


def test_visium_facet_crop_false(visium):
    # Seurat 6.0.1 crop = FALSE: the whole 12 x 8 image fills each panel and spots sit at their
    # image-relative position (axes fraction), whatever the expanded coordinate range.
    f = prep(visium, cell_type_column='group', facet_column='split', visium={'library_id': 'lib'})
    q = plot(f)
    assert [s.labels.title for s in q.panel_plots] == ['s2', 's1']          # facet levels: first appearance
    df = f['panels']['group']['df']
    for panel, level in zip(q.panel_plots, ['s2', 's1']):
        geom = panel.layers[0].geom
        assert geom.crop is False and geom.draw_range == ((0., 12.), (-8., 0.))
        fig = render(panel)
        ax = fig.axes[0]
        assert ax.get_xlim() == pytest.approx((-.6, 12.6)) and ax.get_ylim() == pytest.approx((-8.4, .4))
        assert tuple(ax.images[0].get_extent()) == (0, 1, 0, 1) and ax.images[0].get_transform() == ax.transAxes
        sub = df.loc[df.Split.eq(level).to_numpy()]
        spots = [c for c in ax.collections if type(c).__name__ == 'EllipseCollection'][0]
        np.testing.assert_allclose(spots.get_offsets(), np.column_stack([sub.x / 12, (8 - sub.y) / 8]))
        plt.close(fig)
    # features: expression_range / expression_colors are honoured for one faceted plot only
    g = prep(visium, features='g1', source='X', facet_column='split', visium={'library_id': 'lib'})
    q = plot(g, expression_range=(0, 1), expression_colors=['black', 'white'])
    assert [s.labels.title for s in q.panel_plots] == ['s2', 's1']
    multi = prep(visium, features=['g1', 'g2'], source='X', facet_column='split', visium={'library_id': 'lib'})
    with pytest.raises(ValueError, match='ignored by R'):
        plot(multi, expression_range=(0, 1))
    assert all(s.layers[0].geom.crop for c in plot(multi).panel_plots for s in c.panel_plots)


@pytest.mark.parametrize('kwargs', [dict(y_direction='up'), dict(point_size=2), dict(point_alpha=.5),
                                    dict(image=np.zeros((2, 2, 3)), image_extent=(0, 1, 0, 1))])
def test_visium_plot_rejects_options_r_ignores(visium, kwargs):
    p = prep(visium, cell_type_column='group', visium={'library_id': 'lib'})
    with pytest.raises(ValueError):
        plot(p, **kwargs)
    g = prep(visium, features='g1', source='X', visium={'library_id': 'lib'})
    for extra in [dict(expression_range=(0, 1)), dict(expression_colors=['black', 'white'])]:
        with pytest.raises(ValueError, match='ignored by R'):
            plot(g, **extra)
    s = prep(visium, cell_type_column='group', split_by='split', visium={'library_id': 'lib'})
    with pytest.raises(ValueError, match='filler'):
        plot(s, title='T')


def test_module_imports_without_matplotlib():
    # prepare_spatial needs no plotting stack; the Seurat colour ramp is built on first plot.
    import subprocess
    import sys
    from pathlib import Path
    probe = (
        "import sys, importlib.abc\n"
        "class Deny(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name.split('.')[0] in ('matplotlib', 'plotnine', 'mizani'):\n"
        "            raise ImportError(name)\n"
        "sys.meta_path.insert(0, Deny())\n"
        "import sctidy.spatial.spatial_plots as m\n"
        "assert callable(m.prepare_spatial)\n")
    result = subprocess.run([sys.executable, '-B', '-c', probe], capture_output=True, text=True,
                            cwd=Path(__file__).resolve().parents[2])
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('features', [['g1'], ['g1', 'g2']])
def test_save_above_25_inches(data, tmp_path, features):
    from PIL import Image
    from plotnine.exceptions import PlotnineError
    p = plot(prep(data, features=features, source='X', split_by='split'), y_direction='up',
             plot_n_columns=2)
    try:
        p.save(tmp_path / 'wide.png', width=26, height=6, dpi=10, verbose=False)
        with Image.open(tmp_path / 'wide.png') as image:
            assert image.size == (260, 60)
        with pytest.raises(PlotnineError, match='exceed 25 inches'):
            p.save(tmp_path / 'checked.png', width=26, height=6, dpi=10, limitsize=True,
                   verbose=False)
    finally:
        plt.close('all')
