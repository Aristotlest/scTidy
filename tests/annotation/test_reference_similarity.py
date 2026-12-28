import matplotlib

matplotlib.use('Agg')

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba
from plotnine import ggplot
from scipy import sparse

from sctidy.annotation.reference_similarity import (
    annotate_by_similarity, estimate_reference_similarity, plot_reference_similarity,
    similarity_gene_set_sensitivity,
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


@pytest.fixture
def table():
    return pd.DataFrame([[0.62, -0.13, 0.20], [0.10, 0.31, 0.75]],
                        index=['T', 'B'], columns=['r1', 'r2', 'r3'])


def draw(table, **kwargs):
    plot = plot_reference_similarity(table, show=False, **kwargs)
    assert isinstance(plot, ggplot)
    fig = plot.draw()
    ax, = fig.axes
    return plot, fig, ax


def row_column(ax, x, y):
    """0-based (row from the top, column) of a tile centre."""
    return len(ax.get_yticks()) - round(y), round(x) - 1


def boxes(ax):
    """Tiles outlined by the best-match layer, in row order."""
    return sorted(row_column(ax, *(path.vertices.min(0) + path.vertices.max(0)) / 2)
                  for layer in ax.collections[1:] for path in layer.get_paths())


def texts(ax):
    """Tile texts, row by row from the top."""
    return [t.get_text() for t in sorted(ax.texts, key=lambda t: row_column(ax, *t.get_position()))]


def ticks(ax):
    return ([t.get_text() for t in ax.get_yticklabels()][::-1],
            [t.get_text() for t in ax.get_xticklabels()])


def fill_scale(plot):
    return next(s for s in plot.scales if 'fill' in s.aesthetics)


def tile_colours(ax):
    """{(row, column): RGBA} of the drawn tiles."""
    tiles = ax.collections[0]
    return {row_column(ax, *(path.vertices.min(0) + path.vertices.max(0)) / 2): colour
            for path, colour in zip(tiles.get_paths(), tiles.get_facecolor())}


def test_look(table):
    plot, fig, ax = draw(table)
    assert fill_scale(plot).limits == pytest.approx((-0.8, 0.8))
    # plotnine maps fills through mizani's 256-step cmap palette (same colormap, quantized).
    from mizani.palettes import cmap_pal
    palette = cmap_pal('RdBu_r')
    colours = tile_colours(ax)
    assert len(colours) == table.size
    for (i, j), colour in colours.items():
        expected = to_rgba(palette([(table.iloc[i, j] + 0.8) / 1.6])[0])
        assert colour == pytest.approx(expected, abs=1e-3)
    assert ax.collections[0].get_linewidth()[0] == pytest.approx(0.3)
    assert texts(ax) == ['0.62', '-0.13', '0.20', '0.10', '0.31', '0.75']
    assert {t.get_fontsize() for t in ax.texts} == {7}
    assert {(t.get_rotation(), t.get_fontsize()) for t in ax.get_xticklabels()} == {(90, 8)}
    assert {t.get_fontsize() for t in ax.get_yticklabels()} == {9}
    assert ticks(ax) == (['T', 'B'], ['r1', 'r2', 'r3'])       # first row at the top
    assert 'Similarity' in [t.get_text() for t in fig.findobj(matplotlib.text.Text)]


@pytest.mark.parametrize('values, limit', [([[-0.72, 0.31]], 0.8), ([[0.21, 0.55]], 0.6),
                                           ([[-3.14, 2.0]], 3.2)])
def test_limits_are_symmetric_and_not_capped(values, limit):
    plot, _, _ = draw(pd.DataFrame(values, index=['q'], columns=['a', 'b']))
    assert fill_scale(plot).limits == pytest.approx((-limit, limit))


def test_default_size():
    _, fig, _ = draw(pd.DataFrame(np.zeros((10, 43))), annotate=False)
    assert fig.get_size_inches() == pytest.approx([22, 6.8], abs=0.1)


def test_best_match_box(table):
    _, _, ax = draw(table)
    assert boxes(ax) == [(0, 0), (1, 2)]
    assert ax.collections[1].get_linewidth()[0] == pytest.approx(1.8)
    assert tuple(ax.collections[1].get_edgecolor()[0]) == to_rgba('black')
    _, _, ax = draw(table, highlight_best=False)
    assert boxes(ax) == []


def test_orders_select_and_best_uses_displayed_columns(table):
    _, _, ax = draw(table, query_order=['B', 'T'], reference_order=['r2', 'r1'])
    assert ticks(ax) == (['B', 'T'], ['r2', 'r1'])
    assert texts(ax) == ['0.31', '0.10', '-0.13', '0.62']
    assert boxes(ax) == [(0, 0), (1, 1)]


def test_nan(table):
    table.loc['T', 'r1'] = np.nan
    table.loc['B'] = np.nan
    _, _, ax = draw(table)
    assert texts(ax) == ['-0.13', '0.20']
    assert boxes(ax) == [(0, 2)]
    assert tile_colours(ax)[0, 0] == pytest.approx(to_rgba('lightgrey'))


def test_nullable_missing_value():
    _, _, ax = draw(pd.DataFrame({'a': pd.array([0.5, None], dtype='Float64'), 'b': [1, 2]}))
    assert texts(ax) == ['0.50', '1.00', '2.00']


@pytest.mark.parametrize('value', [0.0, np.nan])
def test_no_range_still_draws(value):
    plot, fig, _ = draw(pd.DataFrame(np.full((2, 3), value)))
    fig.canvas.draw()
    low, high = fill_scale(plot).limits
    assert low == -high < 0


@pytest.mark.parametrize('position', ['left', 'right', 'top', 'bottom', 'none'])
def test_legend_position(table, position):
    plot, fig, _ = draw(table, legend_position=position, title='Heading')
    fig.canvas.draw()
    shown = [t.get_text() for t in fig.findobj(matplotlib.text.Text)]
    assert plot.theme.getp('legend_position') == position
    assert ('Similarity' in shown) is (position != 'none')
    assert plot.labels.title == 'Heading' and 'Heading' in shown


@pytest.mark.parametrize('suffix', ['png', 'pdf'])
def test_save(table, tmp_path, suffix):
    path = tmp_path / f'similarity.{suffix}'
    draw(table, save=path, dpi=50)
    assert path.stat().st_size > 0


def test_input_is_not_modified(table):
    table.loc['T', 'r2'] = np.nan
    before = table.copy(deep=True)
    draw(table, query_order=['B', 'T'], reference_order=['r3', 'r2'])
    pd.testing.assert_frame_equal(table, before)


@pytest.mark.parametrize('bad, message', [
    (pd.DataFrame(), 'empty'),
    (pd.DataFrame(index=['a']), 'empty'),
    (pd.DataFrame([[1.0], [2.0]], index=['a', 'a']), 'duplicate'),
    (pd.DataFrame([[1.0, 2.0]], columns=['a', 'a']), 'duplicate'),
    (pd.DataFrame({'a': ['x']}), 'non-numeric'),
    (pd.DataFrame({'a': [True]}), 'non-numeric'),
    (pd.DataFrame({'a': [np.inf]}), 'infinite'),
    (pd.DataFrame({'a': [-np.inf]}), 'infinite'),
    (np.ones((2, 2)), 'DataFrame'),
])
def test_bad_tables(bad, message):
    with pytest.raises(ValueError, match=message):
        plot_reference_similarity(bad, show=False)


@pytest.mark.parametrize('argument, name', [('query_order', 'T'), ('reference_order', 'r1')])
def test_bad_orders(table, argument, name):
    for order, message in (([name, 'missing'], 'unknown'), ([name, name], 'duplicate'),
                           ([], 'empty'), (name, 'sequence')):
        with pytest.raises(ValueError, match=message):
            plot_reference_similarity(table, show=False, **{argument: order})


@pytest.mark.parametrize('argument', ['highlight_best', 'annotate'])
def test_flags_must_be_bool(table, argument):
    with pytest.raises(ValueError, match=argument):
        plot_reference_similarity(table, show=False, **{argument: 'yes'})


# ------------------------------------------------------------ estimate_reference_similarity
MARKERS = {'R1': ('M1A', 'M1B'), 'R2': ('M2A', 'M2B'), 'R3': ('M3A', 'M3B')}
TECH = ['MT-CO1', 'RPL13A', 'HBG1', 'XIST', 'DDX3Y']
NOISE = ['N1', 'N2', 'N3', 'N4']
GENES = ['M1A', 'M1B', 'M2A', 'M2B', 'M3A', 'M3B'] + NOISE + TECH
QUERY_TYPES = {'T1': 'R1', 'T2': 'R2', 'T3': 'R3', 'T4': 'R1'}
TECH_PROFILE = {
    'MT-CO1': {'R1': 800, 'R2': 2, 'R3': 2},
    'RPL13A': {'R1': 2, 'R2': 800, 'R3': 2},
    'HBG1': {'R1': 2, 'R2': 2, 'R3': 800},
    'XIST': {'R1': 700, 'R2': 1, 'R3': 1},
    'DDX3Y': {'R1': 1, 'R2': 700, 'R3': 1},
}


def _type_profile(ref_type, scale=1.0):
    profile = {}
    for name, (a, b) in MARKERS.items():
        profile[a] = (400 if name == ref_type else 5) * scale
        profile[b] = (400 if name == ref_type else 5) * scale
    for gene in NOISE:
        profile[gene] = 20 * scale
    for gene in TECH:
        profile[gene] = TECH_PROFILE[gene][ref_type] * scale
    return profile


def _counts_matrix(rows, rng):
    data = np.zeros((len(rows), len(GENES)), dtype=np.float32)
    for i, profile in enumerate(rows):
        for j, gene in enumerate(GENES):
            data[i, j] = rng.poisson(max(profile[gene], 0.5))
    return data


@pytest.fixture
def reference():
    rng = np.random.default_rng(7)
    obs_rows = []
    profiles = []
    for ref_type in ('R1', 'R2', 'R3'):
        for dataset in ('D1', 'D2'):
            for donor, n_cells in (('d1', 50), ('d2', 30)):
                obs_rows.append({'cell_type': ref_type, 'dataset': dataset,
                                 'donor': f'{dataset}_{donor}', 'n_cells': n_cells})
                profiles.append(_type_profile(ref_type))
        obs_rows.append({'cell_type': ref_type, 'dataset': 'D1',
                         'donor': 'low', 'n_cells': 5})
        profiles.append(_type_profile(ref_type))
    matrix = _counts_matrix(profiles, rng)
    ref = ad.AnnData(sparse.csr_matrix(matrix))
    ref.obs = pd.DataFrame(obs_rows)
    ref.var_names = GENES
    return ref


@pytest.fixture
def query():
    rng = np.random.default_rng(13)
    obs_rows = []
    profiles = []
    for sample in ('s1', 's2', 's3'):
        for cell_type, ref_type in QUERY_TYPES.items():
            n = 2 if (sample == 's3' and cell_type == 'T4') else 4
            for _ in range(n):
                obs_rows.append({'sample_id': sample, 'celltype': cell_type})
                profiles.append(_type_profile(ref_type, scale=0.5))
    counts = _counts_matrix(profiles, rng)
    data = ad.AnnData(sparse.csr_matrix(np.log1p(counts)))
    data.obs = pd.DataFrame(obs_rows)
    data.var_names = GENES
    data.layers['counts'] = sparse.csr_matrix(counts)
    return data


def _run(data, reference, **kwargs):
    kwargs.setdefault('sample_column', 'sample_id')
    kwargs.setdefault('cell_type_column', 'celltype')
    kwargs.setdefault('source', 'layer:counts')
    kwargs.setdefault('reference_source', 'X')
    kwargs.setdefault('min_query_cells', 1)
    return estimate_reference_similarity(data, reference, **kwargs)


def test_result_keys_tables_and_design(query, reference):
    result = _run(query, reference)
    assert list(result) == ['similarity', 'sample_similarity', 'top_matches', 'sample_consistency',
                            'cons_summary', 'reference_support', 'genes', 'query_profile',
                            'reference_profile', 'sample_profile', 'parameters']
    sim = result['similarity']
    sim_sc = result['sample_similarity']
    assert sim.index.name == 'query_cell_type' and sim.columns.name == 'reference_cell_type'
    assert sim_sc.index.name == 'sample|cell_type' and sim_sc.columns.name == 'reference_cell_type'
    assert list(sim.index) == ['T1', 'T2', 'T3', 'T4']
    assert list(sim.columns) == ['R1', 'R2', 'R3']
    assert sim_sc.shape == (12, 3)
    for table in (sim, sim_sc):
        assert table.to_numpy().min() >= -1 - 1e-12 and table.to_numpy().max() <= 1 + 1e-12
    expected = {'T1': 'R1', 'T2': 'R2', 'T3': 'R3', 'T4': 'R1'}
    top = result['top_matches']
    assert list(top.columns) == ['query_cell_type', 'n_cells', 'top1_type', 'top1_score',
                                 'top2_type', 'top2_score', 'top3_type', 'top3_score',
                                 'top4_type', 'top4_score', 'top5_type', 'top5_score',
                                 'margin_top1_top2', 'top1_n_datasets']
    assert dict(zip(top['query_cell_type'], top['top1_type'])) == expected
    assert dict(zip(top['query_cell_type'], top['n_cells'])) == {'T1': 12, 'T2': 12, 'T3': 12, 'T4': 10}
    assert set(result['sample_consistency'].columns) == {
        'sample', 'query_cell_type', 'n_cells', 'top1_type', 'top1_score', 'top2_type',
        'top2_score', 'matches_pooled_top1', 'pooled_top1_type', 'pooled_top1_rank_in_sample',
        'pooled_top1_score_in_sample'}
    support = result['reference_support']
    assert list(support.index) == ['R1', 'R2', 'R3']
    assert support['n_units'].tolist() == [4, 4, 4]
    assert support['n_datasets'].tolist() == [2, 2, 2]
    assert support['n_cells'].tolist() == [160, 160, 160]
    assert result['parameters'] == {
        'sample_column': 'sample_id', 'cell_type_column': 'celltype',
        'source': 'layer:counts', 'reference_source': 'X',
        'reference_cell_type_column': 'cell_type', 'reference_dataset_column': 'dataset',
        'reference_n_cells_column': 'n_cells', 'min_reference_cells': 20,
        'min_query_cells': 1, 'n_top_genes': 2000, 'exclude_technical_genes': True,
        'query_order': None, 'n_top_matches': 5}
    assert 0 < len(result['genes']) <= 2000
    assert not set(result['genes']) & set(TECH)


def test_similarity_matches_scipy_spearman(query, reference):
    from scipy.stats import spearmanr
    result = _run(query, reference)
    genes = list(result['genes'])
    qp, rp, sim = result['query_profile'], result['reference_profile'], result['similarity']
    for qt in sim.index:
        for rt in sim.columns:
            expected = spearmanr(qp.loc[qt, genes], rp.loc[rt, genes]).statistic
            assert sim.loc[qt, rt] == pytest.approx(expected, abs=1e-10)


def test_technical_gene_filter_and_gene_count(query, reference):
    kept = _run(query, reference, exclude_technical_genes=True)['genes']
    dropped = _run(query, reference, exclude_technical_genes=False)['genes']
    assert not set(kept) & set(TECH)
    assert set(TECH) <= set(dropped)
    assert len(dropped) == len(GENES)
    assert len(_run(query, reference, n_top_genes=3)['genes']) == 3
    assert len(_run(query, reference, n_top_genes=10000)['genes']) == len(kept)


def test_min_cell_filters(query, reference):
    strict_ref = _run(query, reference, min_reference_cells=40)['reference_support']
    assert strict_ref['n_units'].tolist() == [2, 2, 2]
    assert strict_ref['n_cells'].tolist() == [100, 100, 100]
    loose_ref = _run(query, reference, min_reference_cells=25)['reference_support']
    assert loose_ref['n_units'].tolist() == [4, 4, 4]
    filtered = _run(query, reference, min_query_cells=3)
    assert 's3|T4' not in filtered['sample_similarity'].index
    assert 's3|T4' not in set(filtered['sample_consistency']['sample'] + '|'
                              + filtered['sample_consistency']['query_cell_type'])
    assert 'T4' in filtered['similarity'].index
    assert len(filtered['sample_similarity']) == 11


def test_query_order(query, reference):
    base = _run(query, reference)
    ordered = _run(query, reference, query_order=['T4', 'T2'])
    assert list(ordered['similarity'].index) == ['T4', 'T2']
    assert list(ordered['top_matches']['query_cell_type']) == ['T4', 'T2']
    assert list(ordered['query_profile'].index) == ['T4', 'T2']
    assert set(ordered['sample_consistency']['query_cell_type']) == {'T4', 'T2'}
    assert list(ordered['sample_similarity'].index) == list(base['sample_similarity'].index)
    full = _run(query, reference, query_order=['T3', 'T1', 'T4', 'T2'])
    assert list(full['similarity'].index) == ['T3', 'T1', 'T4', 'T2']
    assert full['parameters']['query_order'] == ['T3', 'T1', 'T4', 'T2']
    pd.testing.assert_frame_equal(
        full['similarity'].loc[base['similarity'].index], base['similarity'])
    for bad, message in (('T1', 'sequence'), ([], 'empty'), (['T1', 'X'], 'unknown'),
                         (['T1', 'T1'], 'duplicate')):
        with pytest.raises(ValueError, match=message):
            _run(query, reference, query_order=bad)


def test_missing_sample_and_dataset_columns(query, reference):
    result = _run(query, reference, sample_column=None, reference_dataset_column=None)
    assert set(result['sample_consistency']['sample']) == {'all'}
    assert all(str(index).startswith('all|') for index in result['sample_similarity'].index)
    assert result['reference_support']['n_datasets'].tolist() == [1, 1, 1]
    assert result['parameters']['sample_column'] is None
    assert result['parameters']['reference_dataset_column'] is None


def test_extra_top_matches_and_margin(query, reference):
    result = _run(query, reference, n_top_matches=5)
    top = result['top_matches']
    for rank in (4, 5):
        assert top[f'top{rank}_type'].isna().all() or (top[f'top{rank}_type'] == None).all()
        assert top[f'top{rank}_score'].isna().all()
    sim = result['similarity']
    for _, row in top.iterrows():
        ordered = sim.loc[row['query_cell_type']].sort_values(ascending=False, kind='mergesort')
        assert row['margin_top1_top2'] == pytest.approx(
            round(float(ordered.iloc[0] - ordered.iloc[1]), 3))
        assert row['top1_type'] == ordered.index[0]


def _replace_obs(adata, column, value):
    out = adata.copy()
    out.obs[column] = out.obs[column].astype(object)
    out.obs.loc[out.obs.index[0], column] = value
    return out


def test_validation_errors(query, reference):
    with pytest.raises(TypeError, match='AnnData'):
        estimate_reference_similarity('not-an-object', reference, sample_column='sample_id',
                                      cell_type_column='celltype', source='layer:counts',
                                      reference_source='X')
    with pytest.raises(ValueError, match='cell_type_column'):
        _run(query, reference, cell_type_column='missing')
    with pytest.raises(ValueError, match='sample_column'):
        _run(query, reference, sample_column='missing')
    with pytest.raises(ValueError, match='reference_cell_type_column'):
        _run(query, reference, reference_cell_type_column='missing')
    with pytest.raises(ValueError, match='reference_dataset_column'):
        _run(query, reference, reference_dataset_column='missing')
    with pytest.raises(ValueError, match='reference_n_cells_column'):
        _run(query, reference, reference_n_cells_column='missing')
    duplicate = query.copy()
    duplicate.var_names = [GENES[0]] + GENES[1:-1] + [GENES[0]]
    with pytest.raises(ValueError, match='unique'):
        _run(duplicate, reference)
    with pytest.raises(ValueError, match='reference.var_names'):
        bad_ref = reference.copy()
        bad_ref.var_names = [GENES[0]] + GENES[1:-1] + [GENES[0]]
        _run(query, bad_ref)
    for kwargs, message in (
            ({'min_reference_cells': 0}, 'min_reference_cells'),
            ({'min_reference_cells': True}, 'min_reference_cells'),
            ({'min_query_cells': 1.5}, 'min_query_cells'),
            ({'n_top_genes': '3'}, 'n_top_genes'),
            ({'n_top_matches': 1}, 'n_top_matches'),
            ({'n_top_matches': np.bool_(True)}, 'n_top_matches')):
        with pytest.raises(ValueError, match=message):
            _run(query, reference, **kwargs)
    for value in ('yes', np.bool_(True), 1):
        with pytest.raises(ValueError, match='exclude_technical_genes'):
            _run(query, reference, exclude_technical_genes=value)
    for column in ('celltype', 'sample_id'):
        for bad in (np.nan, ' '):
            with pytest.raises(ValueError, match=column):
                _run(_replace_obs(query, column, bad), reference)
    with pytest.raises(ValueError, match='missing labels'):
        _run(query, _replace_obs(reference, 'cell_type', np.nan))
    for bad_n_cells in (reference.obs['n_cells'].astype(str), pd.Series(True, index=reference.obs.index)):
        bad_ref = reference.copy()
        bad_ref.obs['n_cells'] = bad_n_cells.to_numpy()
        with pytest.raises(ValueError, match='n_cells'):
            _run(query, bad_ref)
    with pytest.raises(ValueError, match='no reference units'):
        _run(query, reference, min_reference_cells=10 ** 6)
    single = reference[reference.obs['cell_type'] == 'R1'].copy()
    with pytest.raises(ValueError, match='two reference cell types'):
        _run(query, single)
    disjoint = reference.copy()
    disjoint.var_names = [f'{gene}_ref' for gene in GENES]
    with pytest.raises(ValueError, match='share no genes'):
        _run(query, disjoint)
    with pytest.raises(ValueError, match='no similarity genes remain'):
        _run(query[:, TECH].copy(), reference[:, TECH].copy())


def test_inputs_are_not_modified(query, reference):
    q_obs = query.obs.copy(deep=True)
    q_x = query.X.toarray().copy()
    q_counts = query.layers['counts'].toarray().copy()
    r_obs = reference.obs.copy(deep=True)
    r_x = reference.X.toarray().copy()
    _run(query, reference)
    pd.testing.assert_frame_equal(query.obs, q_obs)
    np.testing.assert_array_equal(query.X.toarray(), q_x)
    np.testing.assert_array_equal(query.layers['counts'].toarray(), q_counts)
    pd.testing.assert_frame_equal(reference.obs, r_obs)
    np.testing.assert_array_equal(reference.X.toarray(), r_x)


def test_sctidy_object_method_matches_module_function(query, reference):
    from sctidy.core.tidy_dict import sctidy_dict
    from sctidy.core.tidy_object import sctidy_object
    obj = sctidy_object(query.copy())
    obs = obj.obs.copy(deep=True)
    var = obj.var.copy(deep=True)
    x = obj.X.toarray().copy()
    kwargs = dict(sample_column='sample_id', cell_type_column='celltype',
                  source='layer:counts', reference_source='X', min_query_cells=1)
    from_module = estimate_reference_similarity(obj, reference, **kwargs)
    from_method = obj.estimate_reference_similarity(reference, **kwargs)
    assert isinstance(from_module, sctidy_dict)
    assert isinstance(from_method, dict)
    assert list(from_method) == list(from_module)
    for key in from_module:
        if isinstance(from_module[key], pd.DataFrame):
            pd.testing.assert_frame_equal(from_method[key], from_module[key])
        else:
            assert from_method[key] == from_module[key]
    pd.testing.assert_frame_equal(obj.obs, obs)
    pd.testing.assert_frame_equal(obj.var, var)
    np.testing.assert_array_equal(obj.X.toarray(), x)
    plain = _run(query, reference)
    for key in plain:
        if isinstance(plain[key], pd.DataFrame):
            pd.testing.assert_frame_equal(from_method[key], plain[key])
        else:
            assert from_method[key] == plain[key]


# ------------------------------------------------------------ annotate_by_similarity
ANNOTATION_COLUMNS = [
    'query_cell_type', 'n_cells', 'similarity_call', 'call_score', 'top2_ref_type',
    'top2_score', 'margin_top1_top2', 'call_n_datasets', 'call_compartment',
    'call_lodo_confidence', 'call_support_tier', 'n_samples', 'n_samples_top1_agree',
    'sample_agree_frac', 'call_confidence',
]


def _annotation_support(n_datasets=5, types=('R1', 'R2', 'R3'), **extra):
    data = {'n_datasets': list(n_datasets) if hasattr(n_datasets, '__len__') else [n_datasets] * len(types)}
    data.update(extra)
    return pd.DataFrame(data, index=list(types))


def _mini_result(sim, *, agree_rows=None, n_cells=None):
    sim = pd.DataFrame(sim)
    qts = list(sim.index)
    n_cells = n_cells or {q: 10 for q in qts}
    top = pd.DataFrame({'query_cell_type': qts, 'n_cells': [n_cells[q] for q in qts]})
    if agree_rows is None:
        agree_rows = [{'sample': f's{i}', 'query_cell_type': q, 'matches_pooled_top1': True}
                      for q in qts for i in range(2)]
    cons = pd.DataFrame(agree_rows,
                        columns=['sample', 'query_cell_type', 'matches_pooled_top1'])
    return {'similarity': sim, 'sample_consistency': cons, 'top_matches': top}


def _mini_sim(margin, index=('Q',), columns=('A', 'B')):
    rows = [[0.5 + margin, 0.5] for _ in index]
    return pd.DataFrame(rows, index=list(index), columns=list(columns))


def _grade(sim, support, **kwargs):
    out = annotate_by_similarity(_mini_result(sim), support, **kwargs)
    return out['call_confidence'].tolist()


def test_annotation_basic(query, reference):
    result = _run(query, reference)
    support = _annotation_support(
        [5, 5, 5], compartment=['c1', 'c2', 'c3'],
        lodo_confidence=['high', 'high', 'high'],
        support_tier=['validated', 'validated', 'validated'])
    out = annotate_by_similarity(result, support)
    assert list(out.columns) == ANNOTATION_COLUMNS
    sim, cons, top = result['similarity'], result['sample_consistency'], result['top_matches']
    assert list(out['query_cell_type']) == list(sim.index)
    for i, qt in enumerate(sim.index):
        row = out.iloc[i]
        ordered = sim.loc[qt].sort_values(ascending=False, kind='mergesort')
        assert row['similarity_call'] == str(ordered.index[0])
        assert row['top2_ref_type'] == str(ordered.index[1])
        assert row['call_score'] == pytest.approx(round(float(ordered.iloc[0]), 3))
        assert row['top2_score'] == pytest.approx(round(float(ordered.iloc[1]), 3))
        assert row['margin_top1_top2'] == pytest.approx(
            round(float(ordered.iloc[0] - ordered.iloc[1]), 3))
        top_row = top.loc[top['query_cell_type'] == qt].iloc[0]
        assert row['similarity_call'] == top_row['top1_type']
        assert row['call_score'] == pytest.approx(top_row['top1_score'])
        assert row['top2_ref_type'] == top_row['top2_type']
        assert row['top2_score'] == pytest.approx(top_row['top2_score'])
        assert row['margin_top1_top2'] == pytest.approx(top_row['margin_top1_top2'])
        assert row['n_cells'] == int(top_row['n_cells'])
        sub = cons[cons['query_cell_type'] == qt]
        n_samples = len(sub)
        n_agree = int(sub['matches_pooled_top1'].astype(bool).sum())
        assert row['n_samples'] == n_samples
        assert row['n_samples_top1_agree'] == n_agree
        assert row['sample_agree_frac'] == pytest.approx(round(n_agree / n_samples, 2))
    assert set(out['call_confidence']) <= {'strong', 'moderate', 'weak'}
    assert out['query_cell_type'].dtype == object
    for column in ('n_cells', 'call_n_datasets', 'n_samples', 'n_samples_top1_agree'):
        assert pd.api.types.is_integer_dtype(out[column])
    for column in ('call_score', 'top2_score', 'margin_top1_top2', 'sample_agree_frac'):
        assert pd.api.types.is_float_dtype(out[column])
    for column in ('call_compartment', 'call_lodo_confidence', 'call_support_tier'):
        assert out[column].dtype == object


def test_annotation_confidence_rules():
    support = _annotation_support(5, types=('A', 'B'), compartment=['ca', 'cb'],
                                  lodo_confidence=['high', 'high'],
                                  support_tier=['validated', 'validated'])
    # strong boundary: margin exactly strong_margin
    assert _grade(_mini_sim(0.02), support) == ['strong']
    # slightly below strong_margin -> moderate
    assert _grade(pd.DataFrame([[0.60, 0.581]], index=['Q'], columns=['A', 'B']), support) == ['moderate']
    # partial sample agreement -> moderate
    partial = _mini_result(_mini_sim(0.02), agree_rows=[
        {'sample': 's1', 'query_cell_type': 'Q', 'matches_pooled_top1': True},
        {'sample': 's2', 'query_cell_type': 'Q', 'matches_pooled_top1': False},
    ])
    assert annotate_by_similarity(partial, support)['call_confidence'].tolist() == ['moderate']
    # agree fraction exactly min_agree at moderate boundary
    half = _mini_result(_mini_sim(0.01), agree_rows=[
        {'sample': 's1', 'query_cell_type': 'Q', 'matches_pooled_top1': True},
        {'sample': 's2', 'query_cell_type': 'Q', 'matches_pooled_top1': False},
    ])
    assert annotate_by_similarity(half, support)['call_confidence'].tolist() == ['moderate']
    # below moderate margin with partial agreement -> weak
    low = _mini_result(pd.DataFrame([[0.60, 0.595]], index=['Q'], columns=['A', 'B']),
                       agree_rows=[{'sample': 's1', 'query_cell_type': 'Q',
                                    'matches_pooled_top1': True}])
    assert annotate_by_similarity(low, support)['call_confidence'].tolist() == ['weak']
    # agree fraction below min_agree -> weak
    few = _mini_result(_mini_sim(0.02), agree_rows=[
        {'sample': f's{i}', 'query_cell_type': 'Q', 'matches_pooled_top1': i == 0}
        for i in range(3)
    ])
    assert annotate_by_similarity(few, support)['call_confidence'].tolist() == ['weak']
    # n_datasets one below min_datasets -> moderate
    assert _grade(_mini_sim(0.02), _annotation_support(
        4, types=('A', 'B'), lodo_confidence=['high', 'high'],
        support_tier=['validated', 'validated'])) == ['moderate']
    # lodo medium -> moderate
    assert _grade(_mini_sim(0.02), _annotation_support(
        5, types=('A', 'B'), lodo_confidence=['medium', 'high'],
        support_tier=['validated', 'validated'])) == ['moderate']
    # exploratory tier -> moderate
    assert _grade(_mini_sim(0.02), _annotation_support(
        5, types=('A', 'B'), lodo_confidence=['high', 'high'],
        support_tier=['exploratory', 'validated'])) == ['moderate']
    # no consistency rows -> weak and NaN sample_agree_frac
    empty = _mini_result(_mini_sim(0.02), agree_rows=[])
    out = annotate_by_similarity(empty, support)
    assert out['call_confidence'].tolist() == ['weak']
    assert out['n_samples'].tolist() == [0]
    assert out['n_samples_top1_agree'].tolist() == [0]
    assert pd.isna(out['sample_agree_frac'].iloc[0])


def test_annotation_level3_support():
    sim = _mini_sim(0.02, index=('Q1', 'Q2'))
    support = pd.DataFrame({'n_datasets': [5, 5]}, index=['A', 'B'])
    out = annotate_by_similarity(_mini_result(sim), support)
    assert out['call_confidence'].tolist() == ['strong', 'strong']
    for column in ('call_compartment', 'call_lodo_confidence', 'call_support_tier'):
        assert out[column].tolist() == [None, None]
    exploratory = pd.DataFrame({'n_datasets': [2, 2], 'support_tier': ['exploratory', 'exploratory']},
                               index=['A', 'B'])
    out = annotate_by_similarity(_mini_result(sim), exploratory, min_datasets=2)
    assert out['call_confidence'].tolist() == ['moderate', 'moderate']
    validated = exploratory.assign(support_tier=['validated', 'validated'])
    assert annotate_by_similarity(_mini_result(sim), validated,
                                  min_datasets=2)['call_confidence'].tolist() == ['strong', 'strong']


def test_annotation_dataset_column_selection():
    sim = _mini_sim(0.02, index=('Q',))
    result = _mini_result(sim)
    out = annotate_by_similarity(result, pd.DataFrame(
        {'n_datasets': [6, 1], 'datasets_ge20': [2, 2]}, index=['A', 'B']))
    assert out['call_n_datasets'].tolist() == [6]
    out = annotate_by_similarity(result, pd.DataFrame(
        {'datasets_ge20': [7, 1]}, index=['A', 'B']))
    assert out['call_n_datasets'].tolist() == [7]
    out = annotate_by_similarity(result, pd.DataFrame(
        {'n_datasets': [6, 1], 'datasets_ge20': [3, 2]}, index=['A', 'B']),
        dataset_column='datasets_ge20')
    assert out['call_n_datasets'].tolist() == [3]
    with pytest.raises(ValueError, match='dataset_column'):
        annotate_by_similarity(result, pd.DataFrame({'n_datasets': [6, 1]}, index=['A', 'B']),
                               dataset_column='missing')
    with pytest.raises(ValueError, match='n_datasets'):
        annotate_by_similarity(result, pd.DataFrame({'other': [6, 1]}, index=['A', 'B']))


def test_annotation_validation_errors():
    sim = _mini_sim(0.02, index=('Q',))
    result = _mini_result(sim)
    support = pd.DataFrame({'n_datasets': [5, 5]}, index=['A', 'B'])
    with pytest.raises(TypeError, match='result must be a dict'):
        annotate_by_similarity([sim], support)
    for key in ('similarity', 'sample_consistency', 'top_matches'):
        bad = {k: v for k, v in result.items() if k != key}
        with pytest.raises(ValueError, match=key):
            annotate_by_similarity(bad, support)
    one_col = _mini_result(pd.DataFrame([[0.5]], index=['Q'], columns=['A']))
    with pytest.raises(ValueError, match='at least two reference cell types'):
        annotate_by_similarity(one_col, support)
    empty = _mini_result(pd.DataFrame(columns=['A', 'B'], dtype=float))
    with pytest.raises(ValueError, match='empty'):
        annotate_by_similarity(empty, support)
    nan_sim = _mini_result(pd.DataFrame([[np.nan, 0.5]], index=['Q'], columns=['A', 'B']))
    with pytest.raises(ValueError, match='finite'):
        annotate_by_similarity(nan_sim, support)
    strings = _mini_result(pd.DataFrame([['x', 'y']], index=['Q'], columns=['A', 'B']))
    with pytest.raises(ValueError, match='numeric'):
        annotate_by_similarity(strings, support)

    no_cells = _mini_result(sim)
    no_cells['top_matches'] = no_cells['top_matches'].drop(columns=['n_cells'])
    with pytest.raises(ValueError, match='top_matches'):
        annotate_by_similarity(no_cells, support)
    missing_type = _mini_result(sim)
    missing_type['top_matches'] = missing_type['top_matches'].assign(query_cell_type='other')
    with pytest.raises(ValueError, match='Q'):
        annotate_by_similarity(missing_type, support)

    no_col = _mini_result(sim)
    no_col['sample_consistency'] = no_col['sample_consistency'].drop(
        columns=['matches_pooled_top1'])
    with pytest.raises(ValueError, match='sample_consistency'):
        annotate_by_similarity(no_col, support)

    with pytest.raises(ValueError, match='missing reference cell type'):
        annotate_by_similarity(result, pd.DataFrame({'n_datasets': [5]}, index=['B']))
    for bad_values, message in [(['five', '5'], 'numeric'), ([np.nan, 5], 'finite'),
                                ([True, False], 'bool'), ([2.5, 5], 'integer'),
                                ([-1, 5], 'non-negative')]:
        bad_support = pd.DataFrame({'n_datasets': pd.Series(bad_values, index=['A', 'B'])})
        with pytest.raises(ValueError, match=message):
            annotate_by_similarity(result, bad_support)

    for kwargs in ({'strong_margin': 0.01, 'moderate_margin': 0.02},
                   {'moderate_margin': -0.01}, {'strong_margin': -0.01},
                   {'strong_margin': True}, {'moderate_margin': np.nan},
                   {'min_datasets': 0}, {'min_datasets': True},
                   {'min_agree': 1.5}, {'min_agree': -0.1}, {'min_agree': True},
                   {'min_agree': np.nan}):
        with pytest.raises(ValueError):
            annotate_by_similarity(result, support, **kwargs)


def test_annotation_inputs_not_modified(query, reference):
    result = _run(query, reference)
    support = _annotation_support([5, 5, 5], compartment=['c1', 'c2', 'c3'],
                                  lodo_confidence=['high', 'high', 'high'],
                                  support_tier=['validated', 'validated', 'validated'])
    before = {k: result[k].copy(deep=True)
              for k in ('similarity', 'sample_consistency', 'top_matches')}
    support_before = support.copy(deep=True)
    annotate_by_similarity(result, support)
    for key, value in before.items():
        pd.testing.assert_frame_equal(result[key], value)
    pd.testing.assert_frame_equal(support, support_before)


# ------------------------------------------------------------ similarity_gene_set_sensitivity
SENS_COLUMNS = ['query_cell_type', 'n_top_genes', 'top1_type', 'top1_score', 'top2_type',
                'top2_score', 'margin_top1_top2', 'default_top1_type', 'default_top1_rank',
                'same_top1_as_default', 'top1_stable_across_sizes']


def _sens_result(query, reference, n_top_genes=5, exclude_technical_genes=True):
    result = _run(query, reference, n_top_genes=n_top_genes,
                  exclude_technical_genes=exclude_technical_genes)
    return {k: result[k] for k in ('query_profile', 'reference_profile', 'parameters')}


def _sens_expect_genes(ref_prof, shared, n, exclude):
    variances = ref_prof[shared].var(axis=0)
    if exclude:
        variances = variances[[g for g in shared if g not in TECH]]
    return list(variances.sort_values(ascending=False, kind='mergesort').index[:n])


def test_sensitivity_basic(query, reference):
    from sctidy.annotation.reference_similarity import _spearman_rows
    result = _run(query, reference, n_top_genes=5)
    out = similarity_gene_set_sensitivity(result, sizes=(3, 5, 8))
    assert list(out.columns) == SENS_COLUMNS
    qts = list(result['query_profile'].index)
    assert len(qts) == len(set(qts))
    assert len(out) == 3 * len(qts)
    assert list(out['n_top_genes']) == [3] * len(qts) + [5] * len(qts) + [8] * len(qts)
    assert list(out.loc[out['n_top_genes'] == 3, 'query_cell_type']) == [str(q) for q in qts]

    sim = result['similarity']
    base = sim.idxmax(axis=1)
    default_rows = out[out['n_top_genes'] == 5]
    assert list(default_rows['default_top1_type']) == [str(base.loc[q]) for q in qts]
    assert default_rows['same_top1_as_default'].all()
    for qt in qts:
        row = default_rows[default_rows['query_cell_type'] == str(qt)].iloc[0]
        s = sim.loc[qt].sort_values(ascending=False, kind='mergesort')
        assert row['top1_type'] == str(s.index[0])
        assert row['top1_score'] == pytest.approx(round(float(s.iloc[0]), 3))
        assert row['top2_type'] == str(s.index[1])
        assert row['top2_score'] == pytest.approx(round(float(s.iloc[1]), 3))
        assert row['margin_top1_top2'] == pytest.approx(
            round(float(s.iloc[0] - s.iloc[1]), 3))
    for column in ('query_cell_type', 'top1_type', 'top2_type', 'default_top1_type'):
        assert pd.api.types.is_string_dtype(out[column].dtype)
        assert out[column].map(type).eq(str).all()
    for column in ('n_top_genes', 'default_top1_rank'):
        assert str(out[column].dtype) == 'int64'
    for column in ('top1_score', 'top2_score', 'margin_top1_top2'):
        assert str(out[column].dtype) == 'float64'
    for column in ('same_top1_as_default', 'top1_stable_across_sizes'):
        assert str(out[column].dtype) == 'bool'

    expect = _spearman_rows(result['query_profile'], result['reference_profile'],
                            _sens_expect_genes(result['reference_profile'],
                                               list(result['query_profile'].columns), 3, True))
    for qt in qts:
        row = out[(out['n_top_genes'] == 3) & (out['query_cell_type'] == str(qt))].iloc[0]
        assert row['top1_score'] == pytest.approx(round(float(expect.loc[qt].max()), 3))
        assert row['top1_type'] == str(expect.loc[qt].idxmax())
        assert row['top1_stable_across_sizes'] == (
            out[out['query_cell_type'] == str(qt)]['top1_type'].nunique() == 1)


def test_sensitivity_independent_spearman(query, reference):
    from scipy.stats import spearmanr
    result = _sens_result(query, reference, n_top_genes=5)
    out = similarity_gene_set_sensitivity(result, sizes=(3,))
    genes = _sens_expect_genes(result['reference_profile'],
                               list(result['query_profile'].columns), 3, True)
    ref = result['reference_profile']
    query_prof = result['query_profile']
    for qt in query_prof.index:
        scores = {rt: spearmanr(query_prof.loc[qt, genes], ref.loc[rt, genes]).statistic
                  for rt in ref.index}
        best = max(scores, key=scores.get)
        row = out[out['query_cell_type'] == str(qt)].iloc[0]
        assert row['top1_type'] == str(best)
        assert row['top1_score'] == pytest.approx(scores[best], abs=1e-3)


def _sensitivity_small():
    cols = ['H1', 'H2'] + [f'L{i}' for i in range(1, 7)]
    ref = pd.DataFrame([[100, 0, 6, 5, 4, 3, 2, 1], [0, 100, 1, 2, 3, 4, 5, 6]],
                       index=['A', 'B'], columns=cols, dtype=float)
    q = pd.DataFrame([[35, 45, 60, 50, 40, 30, 20, 10]], index=['Q'], columns=cols, dtype=float)
    return {'query_profile': q, 'reference_profile': ref,
            'parameters': {'n_top_genes': 8, 'exclude_technical_genes': True}}


def test_sensitivity_top1_switches_across_sizes():
    result = _sensitivity_small()
    out = similarity_gene_set_sensitivity(result, sizes=(2, 8))
    small = out[out['n_top_genes'] == 2].iloc[0]
    large = out[out['n_top_genes'] == 8].iloc[0]
    assert small['top1_type'] == 'B'
    assert large['top1_type'] == 'A'
    assert small['default_top1_type'] == 'A'
    assert not bool(small['same_top1_as_default'])
    assert int(small['default_top1_rank']) == 2
    assert not bool(small['top1_stable_across_sizes'])
    assert bool(large['same_top1_as_default'])
    assert not bool(large['top1_stable_across_sizes'])

    consistent = similarity_gene_set_sensitivity(result, sizes=(4, 6), default_size=4)
    assert consistent['top1_stable_across_sizes'].all()
    assert consistent['same_top1_as_default'].all()
    assert set(consistent['n_top_genes']) == {4, 6}


def test_sensitivity_exclude_technical_genes(query, reference):
    from scipy.stats import spearmanr
    result = _sens_result(query, reference, n_top_genes=5, exclude_technical_genes=False)
    assert result['parameters']['exclude_technical_genes'] is False
    out = similarity_gene_set_sensitivity(result, sizes=(3,))
    genes = _sens_expect_genes(result['reference_profile'],
                               list(result['query_profile'].columns), 3, False)
    assert any(g in TECH for g in genes)
    ref = result['reference_profile']
    query_prof = result['query_profile']
    for qt in query_prof.index:
        scores = {rt: spearmanr(query_prof.loc[qt, genes], ref.loc[rt, genes]).statistic
                  for rt in ref.index}
        best = max(scores, key=scores.get)
        row = out[out['query_cell_type'] == str(qt)].iloc[0]
        assert row['top1_type'] == str(best)
        assert row['top1_score'] == pytest.approx(scores[best], abs=1e-3)

    q2 = query_prof.copy()
    r2 = ref.copy()
    tech_result = {'query_profile': q2, 'reference_profile': r2,
                   'parameters': {'n_top_genes': 5, 'exclude_technical_genes': True}}
    excluded = similarity_gene_set_sensitivity(tech_result, sizes=(8,))
    included = similarity_gene_set_sensitivity(result, sizes=(8,))
    genes_excl = _sens_expect_genes(r2, list(q2.columns), 8, True)
    genes_incl = _sens_expect_genes(r2, list(q2.columns), 8, False)
    assert genes_excl != genes_incl

    for bad in (np.bool_(True), 1, 0, 'yes'):
        with pytest.raises(ValueError, match='exclude_technical_genes must be bool'):
            similarity_gene_set_sensitivity(tech_result, sizes=(3,),
                                            exclude_technical_genes=bad)
    bad_params = {'query_profile': q2, 'reference_profile': r2,
                  'parameters': {'n_top_genes': 5, 'exclude_technical_genes': 1}}
    with pytest.raises(ValueError, match='exclude_technical_genes must be bool'):
        similarity_gene_set_sensitivity(bad_params, sizes=(3,))


def test_sensitivity_default_size_outside_sizes(query, reference):
    base = _run(query, reference, n_top_genes=5)
    result = {k: base[k] for k in ('query_profile', 'reference_profile', 'parameters')}
    out = similarity_gene_set_sensitivity(result, sizes=(3, 8), default_size=5)
    assert sorted(set(out['n_top_genes'])) == [3, 8]
    assert list(out['n_top_genes']) == [3] * len(result['query_profile']) + \
        [8] * len(result['query_profile'])
    base_top1 = base['similarity'].idxmax(axis=1)
    for qt in result['query_profile'].index:
        rows = out[out['query_cell_type'] == str(qt)]
        assert set(rows['default_top1_type']) == {str(base_top1.loc[qt])}


def test_sensitivity_validation_errors(query, reference):
    result = _sens_result(query, reference, n_top_genes=5)
    for bad in ([], None, 'x', 3):
        with pytest.raises(TypeError, match='result must be a dict'):
            similarity_gene_set_sensitivity(bad)
    for key in ('query_profile', 'reference_profile', 'parameters'):
        broken = dict(result)
        broken.pop(key)
        with pytest.raises(ValueError, match=key):
            similarity_gene_set_sensitivity(broken)
    for key in ('n_top_genes', 'exclude_technical_genes'):
        broken = dict(result)
        broken['parameters'] = {k: v for k, v in result['parameters'].items() if k != key}
        with pytest.raises(ValueError, match=key):
            similarity_gene_set_sensitivity(broken)

    for bad_sizes in (3, 'abc', b'abc', [], (3, 3), (0,), (-1,), (True,), (3.0,),
                      (np.bool_(True),), (np.int64(0),)):
        with pytest.raises(ValueError):
            similarity_gene_set_sensitivity(result, sizes=bad_sizes)
    for bad_default in (0, -1, True, 2.5, '5'):
        with pytest.raises(ValueError):
            similarity_gene_set_sensitivity(result, sizes=(3,), default_size=bad_default)
    bad_n = dict(result)
    bad_n['parameters'] = {'n_top_genes': 0, 'exclude_technical_genes': True}
    with pytest.raises(ValueError):
        similarity_gene_set_sensitivity(bad_n, sizes=(3,))

    good_ref = result['reference_profile']
    good_query = result['query_profile']
    for bad_prof in ({'x': [1]}, pd.DataFrame(),
                     pd.DataFrame([['a', 'b']], index=['Q'], columns=['g1', 'g2']),
                     pd.DataFrame([[True, False]], index=['Q'], columns=['g1', 'g2']),
                     pd.DataFrame([[1 + 1j, 2]], index=['Q'], columns=['g1', 'g2'])):
        broken = dict(result)
        broken['query_profile'] = bad_prof
        with pytest.raises(ValueError):
            similarity_gene_set_sensitivity(broken, sizes=(3,))
    dup_idx = good_query.copy()
    dup_idx.index = ['Q'] * len(dup_idx)
    broken = dict(result)
    broken['query_profile'] = dup_idx
    with pytest.raises(ValueError):
        similarity_gene_set_sensitivity(broken, sizes=(3,))
    dup_col = good_ref.copy()
    dup_col.columns = ['g'] * dup_col.shape[1]
    broken = dict(result)
    broken['reference_profile'] = dup_col
    with pytest.raises(ValueError):
        similarity_gene_set_sensitivity(broken, sizes=(3,))
    one_ref = good_ref.iloc[:1]
    broken = dict(result)
    broken['reference_profile'] = one_ref
    with pytest.raises(ValueError, match='at least two reference cell types'):
        similarity_gene_set_sensitivity(broken, sizes=(3,))
    no_shared = good_query.copy()
    no_shared.columns = [f'other_{g}' for g in no_shared.columns]
    broken = dict(result)
    broken['query_profile'] = no_shared
    with pytest.raises(ValueError, match='share no genes'):
        similarity_gene_set_sensitivity(broken, sizes=(3,))
    tech_only = pd.DataFrame([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                             index=['A', 'B', 'C'], columns=['MT-CO1', 'RPL13A'])
    broken = {'query_profile': tech_only, 'reference_profile': tech_only,
              'parameters': {'n_top_genes': 2, 'exclude_technical_genes': True}}
    with pytest.raises(ValueError, match='no similarity genes remain'):
        similarity_gene_set_sensitivity(broken, sizes=(2,))


def test_sensitivity_inputs_not_modified(query, reference):
    result = _sens_result(query, reference, n_top_genes=5)
    q_before = result['query_profile'].copy(deep=True)
    r_before = result['reference_profile'].copy(deep=True)
    similarity_gene_set_sensitivity(result, sizes=(3, 5, 8))
    pd.testing.assert_frame_equal(result['query_profile'], q_before)
    pd.testing.assert_frame_equal(result['reference_profile'], r_before)


def test_estimate_merges_annotation_and_sensitivity(query, reference):
    base = _run(query, reference)
    base_keys = ['similarity', 'sample_similarity', 'top_matches', 'sample_consistency',
                 'cons_summary', 'reference_support', 'genes', 'query_profile',
                 'reference_profile', 'sample_profile', 'parameters']
    assert list(base) == base_keys
    support = _annotation_support([5, 5, 5], compartment=['c1', 'c2', 'c3'],
                                  lodo_confidence=['high', 'high', 'high'],
                                  support_tier=['validated', 'validated', 'validated'])
    result = _run(query, reference, support=support, sensitivity_sizes=(3, 5))
    assert list(result) == base_keys + ['annotation', 'sensitivity']
    pd.testing.assert_frame_equal(result['annotation'].reset_index(drop=True),
                                  annotate_by_similarity(base, support).reset_index(drop=True))
    pd.testing.assert_frame_equal(
        result['sensitivity'],
        similarity_gene_set_sensitivity(base, sizes=(3, 5)))
    only_support = _run(query, reference, support=support)
    assert list(only_support) == base_keys + ['annotation']
    only_sens = _run(query, reference, sensitivity_sizes=(3, 5))
    assert list(only_sens) == base_keys + ['sensitivity']
    assert list(_run(query, reference)) == base_keys


def test_plot_accepts_result_dict(query, reference):
    result = _run(query, reference)
    before = result['similarity'].copy(deep=True)
    fig = plot_reference_similarity(result, show=False)
    drawn = fig.draw()
    ax, = drawn.axes
    fig2 = plot_reference_similarity(result['similarity'], show=False)
    drawn2 = fig2.draw()
    ax2, = drawn2.axes
    assert [t.get_text() for t in drawn.texts] == ['reference_cell_type', 'query_cell_type']
    assert [t.get_text() for t in drawn2.texts] == ['reference_cell_type', 'query_cell_type']
    assert fig.labels.y == fig2.labels.y == 'query_cell_type'
    assert fig.labels.x == fig2.labels.x == 'reference_cell_type'
    assert len(ax.get_yticklabels()) == len(ax2.get_yticklabels()) == len(result['similarity'])
    assert len(ax.get_xticklabels()) == len(ax2.get_xticklabels()) == result['similarity'].shape[1]
    pd.testing.assert_frame_equal(result['similarity'], before)
    with pytest.raises(ValueError, match='DataFrame'):
        plot_reference_similarity({'other': result['similarity']}, show=False)
    with pytest.raises(ValueError, match='DataFrame'):
        plot_reference_similarity({'similarity': np.ones((2, 2))}, show=False)


CONS_COLUMNS = ['n_samples', 'n_top1_agree', 'worst_pooled_top1_rank',
                'min_pooled_top1_score']


def test_cons_summary_and_sample_profile(query, reference):
    result = _run(query, reference, query_order=['T3', 'T1', 'T4', 'T2'])
    cons, sim = result['sample_consistency'], result['similarity']
    summary = result['cons_summary']
    assert list(summary.columns) == CONS_COLUMNS
    assert summary.index.name == 'query_cell_type'
    assert list(summary.index) == list(sim.index) == ['T3', 'T1', 'T4', 'T2']
    expected = cons.groupby('query_cell_type').agg(
        n_samples=('sample', 'size'), n_top1_agree=('matches_pooled_top1', 'sum'),
        worst_pooled_top1_rank=('pooled_top1_rank_in_sample', 'max'),
        min_pooled_top1_score=('pooled_top1_score_in_sample', 'min')).reindex(sim.index)
    pd.testing.assert_frame_equal(summary, expected)
    assert summary['n_samples'].dtype.kind == 'i'
    assert summary['n_top1_agree'].dtype.kind == 'i'
    assert summary['worst_pooled_top1_rank'].dtype.kind == 'i'
    assert summary['min_pooled_top1_score'].dtype.kind == 'f'
    profile = result['sample_profile']
    assert profile.index.equals(result['sample_similarity'].index)
    assert profile.columns.name == 'gene'
    assert set(result['genes']) <= set(profile.columns)
    assert profile.index.name == 'sample|cell_type'


def test_cons_summary_missing_rows_and_empty(query, reference):
    q2 = query.copy()
    t4 = (q2.obs['celltype'] == 'T4').to_numpy()
    q2.obs.loc[t4, 'sample_id'] = np.repeat([f'x{i}' for i in range(5)], 2)
    result = _run(q2, reference, min_query_cells=3)
    summary = result['cons_summary']
    assert list(summary.index) == list(result['similarity'].index)
    assert list(summary.index) == ['T1', 'T2', 'T3', 'T4']
    assert summary.loc['T1', CONS_COLUMNS].notna().all()
    assert summary.loc['T4', CONS_COLUMNS].isna().all()
    assert summary.loc['T4', 'n_top1_agree'] != summary.loc['T4', 'n_top1_agree']
    empty = _run(q2, reference, min_query_cells=3, query_order=['T4'])
    assert empty['sample_consistency'].empty
    assert list(empty['similarity'].index) == ['T4']
    assert list(empty['cons_summary'].index) == ['T4']
    assert list(empty['cons_summary'].columns) == CONS_COLUMNS
    assert empty['cons_summary'].isna().all().all()


def _reversed_support():
    return _annotation_support([5, 5, 5], types=('R3', 'R1', 'R2'),
                               compartment=['c1', 'c2', 'c3'],
                               lodo_confidence=['high', 'high', 'high'],
                               support_tier=['validated', 'validated', 'validated'])


def test_reference_support_order_and_plot_default_order(query, reference):
    support = _reversed_support()
    result = _run(query, reference, support=support)
    assert list(result['reference_support'].index) == ['R3', 'R1', 'R2']
    assert list(result['annotation']['query_cell_type']) == list(result['similarity'].index)
    fig = plot_reference_similarity(result, show=False)
    ax, = fig.draw().axes
    assert [t.get_text() for t in ax.get_xticklabels()] == ['R3', 'R1', 'R2']
    fig2 = plot_reference_similarity(result, reference_order=['R1', 'R3'], show=False)
    ax2, = fig2.draw().axes
    assert [t.get_text() for t in ax2.get_xticklabels()] == ['R1', 'R3']
    fig3 = plot_reference_similarity(result['similarity'], show=False)
    ax3, = fig3.draw().axes
    assert [t.get_text() for t in ax3.get_xticklabels()] == ['R1', 'R2', 'R3']
    plain = _run(query, reference)
    assert list(plain['reference_support'].index) == ['R1', 'R2', 'R3']


# ------------------------------------------------------------ reference bundles
BUNDLE_ARGS = dict(sample_column='sample_id', cell_type_column='celltype', source='layer:counts',
                   min_query_cells=1)


def _bundle(reference):
    from sctidy.io.reference_io import read_reference
    return read_reference(reference)


def test_bundle_matches_explicit_reference(query, reference):
    bundle = _bundle(reference)
    assert list(bundle) == ['reference', 'support']
    via_bundle = estimate_reference_similarity(query, bundle, sensitivity_sizes=(2, 3),
                                               **BUNDLE_ARGS)
    explicit = estimate_reference_similarity(
        query, bundle['reference'], support=bundle['support'], reference_source='X',
        reference_cell_type_column='cell_type', reference_dataset_column='dataset',
        reference_n_cells_column='n_cells', sensitivity_sizes=(2, 3), **BUNDLE_ARGS)
    assert list(via_bundle) == list(explicit)
    assert list(via_bundle) == ['similarity', 'sample_similarity', 'top_matches',
                                'sample_consistency', 'cons_summary', 'reference_support',
                                'genes', 'query_profile', 'reference_profile', 'sample_profile',
                                'parameters', 'annotation', 'sensitivity']
    for key in ('similarity', 'sample_similarity', 'top_matches', 'sample_consistency',
                'cons_summary', 'reference_support', 'query_profile', 'reference_profile',
                'sample_profile', 'annotation', 'sensitivity'):
        pd.testing.assert_frame_equal(via_bundle[key], explicit[key])
    assert via_bundle['genes'] == explicit['genes']
    assert via_bundle['parameters'] == explicit['parameters']
    assert via_bundle['parameters']['reference_source'] == 'X'


def test_bundle_explicit_support_overrides_the_bundle(query, reference):
    bundle = _bundle(reference)
    support = bundle['support'].iloc[::-1]
    via_bundle = estimate_reference_similarity(query, bundle, support=support, **BUNDLE_ARGS)
    explicit = estimate_reference_similarity(
        query, bundle['reference'], support=support, reference_source='X', **BUNDLE_ARGS)
    assert list(via_bundle['reference_support'].index) == list(support.index)
    pd.testing.assert_frame_equal(via_bundle['reference_support'], explicit['reference_support'])
    pd.testing.assert_frame_equal(via_bundle['annotation'], explicit['annotation'])


@pytest.mark.parametrize('bad', [{}, {'reference': 'not an object'}, {'support': pd.DataFrame()}])
def test_invalid_reference_mapping(query, bad):
    with pytest.raises(ValueError, match='reference'):
        estimate_reference_similarity(query, bad, **BUNDLE_ARGS)
