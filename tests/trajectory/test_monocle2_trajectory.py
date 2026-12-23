from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from sctidy.trajectory.monocle2_trajectory import order_monocle2_cells, _walk, _adjacency


def fixture(y=None, z=None, edges=None):
    if y is None:
        y = [[0, 1, 2], [0, 0, 0]]
    if z is None:
        z = [[-.5, .25, .75, 1.25, 2.5], [0, 0, 0, 0, 0]]
    if edges is None:
        edges = [[0, 1], [1, 2]]
    result = {'Z': np.array(z, dtype=float), 'Y': np.array(y, dtype=float),
              'edges': np.array(edges)}
    ids = [f'c{i}' for i in range(result['Z'].shape[1])]
    metadata = pd.DataFrame({'celltype': ['A'] * len(ids), 'State': [0] * len(ids),
                             'missing': [np.nan] * len(ids)}, index=ids)
    return result, metadata, ids


def run(f=None, **kwargs):
    result, meta, ids = fixture() if f is None else f
    return order_monocle2_cells(result, meta, cell_ids=ids, **kwargs)


def test_linear_predictable_projection_offset_pt_reroot():
    out = run(root_cell='c0')
    np.testing.assert_allclose(out['projections'].x, [-.5, .25, .75, 1.25, 2.5])
    np.testing.assert_allclose(out['cells'].Pseudotime, [0, 1.25, 2.25, 3.25, 5])
    np.testing.assert_allclose(out['cells'].geometric_pseudotime, [0, .75, 1.25, 1.75, 3])
    assert out['cells'].State.nunique() == 1
    assert out['parameters']['distance_offset'] == .5
    assert out['projections'].iloc[0].alpha < 0
    assert out['projections'].iloc[-1].alpha > 1
    reroot = run(root_cell='c4')
    np.testing.assert_allclose(reroot['cells'].Pseudotime, 5 - out['cells'].Pseudotime)
    pd.testing.assert_frame_equal(out['projections'], reroot['projections'])
    pd.testing.assert_frame_equal(out['cell_tree'], reroot['cell_tree'])
    assert reroot['cells'].Pseudotime.min() == 0


def bifurcation():
    return fixture(y=[[-2, 0, 2, 2], [0, 0, 2, -2]],
                   z=[[-1.8, -.8, 0, 1.1, 1.8, 1.1, 1.8], [0, 0, 0, 1.1, 1.8, -1.1, -1.8]],
                   edges=[[0, 1], [1, 2], [1, 3]])


def test_bifurcation_states_and_shared_terminal_lineages():
    out = run(bifurcation(), root_cell='c0')
    cells = out['cells']
    assert cells.loc['c0', 'State'] == cells.loc['c1', 'State']
    assert cells.loc['c4', 'State'] != cells.loc['c6', 'State']
    assert cells.State.nunique() == 3
    membership = out['lineage_membership'].groupby('cell_id').terminal_node.agg(set)
    assert membership['c0'] == {'Y_3', 'Y_4'}
    assert membership['c2'] == {'Y_3', 'Y_4'}
    assert membership['c4'] == {'Y_3'}
    assert membership['c6'] == {'Y_4'}
    assert cells.loc['c4', 'branch'] != cells.loc['c6', 'branch']
    assert len(out['branches']) == 3
    assert cells.loc['c2', 'branch'] == 'junction:Y_2'


def test_multifurcation_and_internal_root():
    f = fixture(y=[[0, -2, 2, 0, 0], [0, 0, 0, 2, -2]],
                z=[[0, -1.8, 1.8, 0, 0], [0, 0, 0, 1.8, -1.8]],
                edges=[[0, 1], [0, 2], [0, 3], [0, 4]])
    out = run(f, root_cell='c0')
    assert out['cells'].State.nunique() == 5
    assert len(out['branches']) == 4
    assert len(out['lineage_membership'].query("cell_id == 'c0'")) == 4
    assert out['cells'].loc['c0', 'Pseudotime'] == 0


def test_source_global_dfs_counter_not_parent_state():
    adjacency = _adjacency(7, [(0, 1), (1, 2), (1, 3), (0, 4), (4, 5), (4, 6)])
    _, states, _, _, _ = _walk(adjacency, 0, lambda a, b: 1.)
    # After returning from node 1's branches, source retains global counter.
    np.testing.assert_array_equal(states, [1, 1, 2, 3, 3, 4, 5])


def test_internal_segment_and_incident_edges_only():
    f = fixture(y=[[0, 2, 4], [0, 0, 0]], z=[[2, 2.2, 0], [5, 0, 0]], edges=[[0, 1], [1, 2]])
    out = run(f, root_cell='c0')
    assert out['projections'].iloc[0].nearest_vertex == 'Y_2'
    assert 0 <= out['projections'].iloc[0].alpha <= 1
    # Nearest vertex 0, but a geometrically closer NONincident edge (2,3)
    # must not be considered.
    f = fixture(y=[[0, -10, -2, 2], [1, 10, 0, 0]],
                z=[[0, -9, 1.5], [0, 9, 0]], edges=[[0, 1], [1, 2], [2, 3]])
    out = run(f, root_cell='c0')
    assert set(out['projections'].iloc[0][['source', 'target']]) == {'Y_1', 'Y_2'}
    assert out['projections'].iloc[0].projection_error > .5


def test_duplicate_vertices_and_duplicate_projections():
    f = fixture(y=[[0, 0, 1], [0, 0, 0]], z=[[0, 0, .5, 1], [0, 0, 0, 0]])
    out = run(f, root_cell='c0')
    assert out['diagnostics']['zero_length_principal_edges'] == 1
    # Midpoint .5 ties to duplicate vertex 0, whose only incident edge is zero.
    assert out['diagnostics']['degenerate_projection_count'] == 3
    assert len(out['cell_tree']) == 3
    assert (out['cell_tree'].length == 0).any()
    assert (out['cell_tree'].ordering_distance > 0).all()
    assert out['cells'].Pseudotime.min() == 0
    f[0]['Z'][:] = 0
    with pytest.raises(ValueError, match='all projections coincide'):
        run(f)


def test_metadata_reorder_collision_na_zero_and_input_immutability():
    result, meta, ids = fixture()
    meta['metadata:State'] = 7
    meta['x'] = 123
    original = deepcopy(result)
    original_meta = meta.copy(deep=True)
    out = order_monocle2_cells(result, meta.iloc[::-1], cell_ids=ids, root_cell='c0')
    pd.testing.assert_frame_equal(meta, original_meta)
    for key in result:
        np.testing.assert_array_equal(result[key], original[key])
    assert out['cells'].index.tolist() == ids
    assert (out['cells']['metadata:metadata:State'] == 0).all()
    assert (out['cells']['metadata:State'] == 7).all()
    assert (out['cells']['metadata:x'] == 123).all()
    assert out['cells'].missing.isna().all()
    pd.testing.assert_frame_equal(out['cells'], order_monocle2_cells(result, meta, cell_ids=ids, root_cell='c0')['cells'])


def test_root_state_uses_initial_ordering_not_metadata():
    f = bifurcation()
    baseline = run(f)
    state = int(baseline['cells'].loc['c4', 'initial_State'])
    out = run(f, root_state=state)
    np.testing.assert_array_equal(out['cells'].State, baseline['cells'].initial_State)
    assert out['cells'].Pseudotime.min() == 0
    assert out['diagnostics']['selected_root_state_cell'] in f[2]
    f[1]['State'] = 9999
    out2 = run(f, root_state=state)
    np.testing.assert_allclose(out['cells'].Pseudotime, out2['cells'].Pseudotime)
    with pytest.raises(ValueError, match='selects no cells'):
        run(f, root_state=9999)
    auto, rev = run(f), run(f, reverse=True)
    assert auto['trajectory_graph']['principal_root'] != rev['trajectory_graph']['principal_root']


def test_edge_direction_permutation_and_coordinate_isometries():
    f = bifurcation()
    before = run(f, root_cell='c0')
    f[0]['edges'] = f[0]['edges'][::-1, ::-1]
    f[0]['Y'] = -f[0]['Y'][::-1]
    f[0]['Z'] = -f[0]['Z'][::-1]
    after = run(f, root_cell='c0')
    np.testing.assert_allclose(before['cells'].Pseudotime, after['cells'].Pseudotime)
    np.testing.assert_array_equal(before['cells'].State, after['cells'].State)
    # Principal-node permutation with remapped edges, away from tie boundaries.
    result, meta, ids = bifurcation()
    permutation = np.array([3, 1, 0, 2])
    inverse = np.argsort(permutation)
    result['Y'] = result['Y'][:, permutation]
    result['edges'] = inverse[result['edges']]
    changed = order_monocle2_cells(result, meta, cell_ids=ids, root_cell='c0')
    np.testing.assert_allclose(before['cells'].Pseudotime, changed['cells'].Pseudotime)
    a = before['cells'].State.to_numpy()
    b = changed['cells'].State.to_numpy()
    np.testing.assert_array_equal(a[:, None] == a, b[:, None] == b)


@pytest.mark.parametrize('field,value', [
    ('Z', [[0, np.inf], [0, 0]]), ('Z', [[0, 1j], [0, 0]]),
    ('Y', [[0, np.nan, 1], [0, 0, 0]]),
    ('edges', [[0, 1.2], [1, 2]]), ('edges', [[0, 1], [1, 0]]),
    ('edges', [[0, 0], [1, 2]]), ('edges', [[0, 1], [1, 3]]),
    ('edges', [[0, 1]]), ('edges', [[0, 1j], [1, 2]])])
def test_invalid_arrays(field, value):
    f = fixture()
    f[0][field] = value
    with pytest.raises(ValueError):
        run(f)


@pytest.mark.parametrize('kwargs', [dict(root_cell='absent'), dict(root_state=0),
    dict(root_state=1.2), dict(root_cell='c0', root_state=1), dict(reverse=1),
    dict(root_cell='c0', reverse=True), dict(max_memory_bytes=1), dict(max_memory_bytes=True)])
def test_invalid_options(kwargs):
    with pytest.raises((ValueError, MemoryError)):
        run(**kwargs)


def test_disconnected_cycle_rejected_even_with_k_minus_one_edges():
    f = fixture(y=[[0, 1, 2, 3], [0, 0, 0, 0]],
                edges=[[0, 1], [1, 2], [2, 0]])
    with pytest.raises(ValueError, match='cycle'):
        run(f)


def test_nearest_vertex_tie_is_explicitly_index_sensitive():
    # A tie between central and terminal vertices is not a numbering invariant.
    f = bifurcation()
    f[0]['Z'][:, 3] = [1., 1.]
    first = run(f, root_cell='c0')
    assert first['projections'].loc['c3', 'nearest_vertex'] == 'Y_2'
    assert first['cells'].loc['c3', 'State'] == first['cells'].loc['c0', 'State']
    assert 'input_index_order' in first['diagnostics']['tie_policy']


def test_explicit_ids_and_metadata_validation():
    result, meta, ids = fixture()
    with pytest.raises(ValueError, match='cell_ids'):
        order_monocle2_cells(result, meta)
    with pytest.raises(ValueError):
        order_monocle2_cells(result, meta, cell_ids=['x'] * len(ids))
    with pytest.raises(ValueError):
        order_monocle2_cells(result, meta.iloc[:-1], cell_ids=ids)
    meta.index = ['c0'] * len(ids)
    with pytest.raises(ValueError):
        order_monocle2_cells(result, meta, cell_ids=ids)
    result, meta, ids = fixture()
    result['cell_ids'] = ids
    assert len(order_monocle2_cells(result, meta)['cells']) == len(ids)


def test_ddrtree_end_to_end_and_real_plot_consumer():
    from sctidy.trajectory.ddrtree import ddrtree
    from sctidy.trajectory.monocle_trajectory_plotting import (
        prepare_monocle_trajectory,
        plot_monocle2_trajectory,
    )
    t = np.linspace(-2, 2, 24)
    x = np.vstack([t, np.sin(t), t*t])
    fitted = ddrtree(x, n_centers=6, max_iter=12, random_seed=7)
    ids = [f'b{i}' for i in range(len(t))]
    meta = pd.DataFrame({'celltype': ['synthetic'] * len(t)}, index=ids)
    original = deepcopy(fitted)
    out = order_monocle2_cells(fitted, meta, cell_ids=ids, root_cell=ids[0])
    assert out['cells'].Pseudotime.min() == 0
    assert len(out['cell_tree']) == len(t)-1
    np.testing.assert_array_equal(fitted['Z'], original['Z'])
    prepared = prepare_monocle_trajectory(out['cells'][['x', 'y']],
        out['cells'].drop(columns=['x', 'y', 'cell_id']), nodes=out['nodes'][['x', 'y']], edges=out['edges'])
    plot = plot_monocle2_trajectory(prepared, 'Pseudotime')
    figure = plot.draw()
    assert len(figure.axes) > 0
    import matplotlib.pyplot as plt
    plt.close(figure)


def _anndata_counts():
    import anndata as ad
    from scipy import sparse
    rng = np.random.default_rng(173)
    genes = [f'gene_{i}' for i in range(160)]
    cells = [f'cell_{i}' for i in range(36)]
    means = np.geomspace(.3, 60, len(genes))[:, None]
    size = 1 / (.12 + 1.5 / means)
    mu = means * np.linspace(.6, 1.8, len(cells))
    counts = rng.negative_binomial(size, size / (size + mu)).T.astype(float)
    obs = pd.DataFrame({'celltype': ['early'] * 18 + ['late'] * 18}, index=cells)
    a = ad.AnnData(sparse.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=genes))
    a.layers['counts'] = a.X.copy()
    return a


M2_OPTIONS = dict(min_expression=.1, min_cells=2, max_variable_genes_for_de_test=100,
                  n_principal_points=7, max_iter=10, root_cell='cell_0', random_seed=42)


def test_run_monocle2_equals_trajectory_input_then_ordering():
    from scipy import sparse
    from sctidy.trajectory.monocle2_trajectory import run_monocle2_trajectory, fit_monocle2_trajectory
    from sctidy.trajectory.inputs import prepare_trajectory_input
    a = _anndata_counts()
    before = a.copy()
    out = run_monocle2_trajectory(a, source='layer:counts', cell_type_column='celltype',
                                  min_cells_expressed=3, min_mean_counts=.1, **M2_OPTIONS)
    prepared = prepare_trajectory_input(a, source='layer:counts', groupby='celltype',
                                        min_cells_expressed=3, min_mean_counts=.1, random_seed=42)
    manual = fit_monocle2_trajectory(
        sparse.csr_matrix(prepared.layers['counts'].T), prepared.obs.copy(),
        gene_ids=list(prepared.var_names), cell_ids=list(prepared.obs_names),
        cell_type_column='celltype', **M2_OPTIONS)
    pd.testing.assert_frame_equal(out['cells'], manual['cells'])
    pd.testing.assert_frame_equal(out['nodes'], manual['nodes'])
    assert list(out['ordering_genes']) == list(manual['ordering_genes'])
    record = out['trajectory_input']
    assert record['source'] == 'layer:counts' and record['sampling']['mode'] == 'keep-all'
    assert (record['n_cells'], record['n_genes']) == prepared.shape and prepared.n_vars < a.n_vars
    # The input AnnData is not modified.
    assert (a.layers['counts'] != before.layers['counts']).nnz == 0
    pd.testing.assert_frame_equal(a.obs, before.obs)
    assert 'sctidy' not in a.uns


def test_run_monocle2_samples_cells_when_asked_and_plots_directly():
    from sctidy.trajectory.monocle2_trajectory import run_monocle2_trajectory
    from sctidy.trajectory.monocle_trajectory_plotting import plot_monocle2_trajectory
    options = dict(M2_OPTIONS, root_cell=None, cell_type_column='celltype')
    out = run_monocle2_trajectory(_anndata_counts(), source='layer:counts', target_cells=30, **options)
    assert len(out['cells']) == out['trajectory_input']['n_cells'] == 30
    assert out['trajectory_input']['sampling']['mode'] != 'keep-all'
    figure = plot_monocle2_trajectory(out, 'State').draw()
    import matplotlib.pyplot as plt
    plt.close(figure)
    with pytest.raises(ValueError):
        run_monocle2_trajectory(_anndata_counts(), source='raw', **options)


def test_reroot_full_trajectory():
    from scipy.sparse import issparse
    from tests.trajectory.test_monocle2_pipeline import synthetic
    from sctidy.trajectory.monocle2_trajectory import fit_monocle2_trajectory
    x, meta = synthetic()
    fit = fit_monocle2_trajectory(x, meta, ordering_genes=x.index[20:60], min_cells=2,
                                   n_principal_points=12, max_iter=3)
    before = deepcopy(fit)
    tree = fit['ddrtree']
    state = int(fit['cells'].initial_State.max())
    raw = order_monocle2_cells(tree, fit['preprocessing']['metadata'], root_state=state)
    out = order_monocle2_cells(fit, root_state=state)

    def assert_same(actual, expected):
        if isinstance(expected, dict):
            assert actual.keys() == expected.keys()
            for key in expected:
                assert_same(actual[key], expected[key])
        elif isinstance(expected, pd.DataFrame):
            pd.testing.assert_frame_equal(actual, expected)
        elif issparse(expected):
            assert (actual != expected).nnz == 0
        elif isinstance(expected, pd.Index):
            pd.testing.assert_index_equal(actual, expected)
        elif isinstance(expected, pd.Series):
            pd.testing.assert_series_equal(actual, expected)
        else:
            np.testing.assert_equal(actual, expected)

    assert_same(fit, before)
    for key in fit.keys() - raw.keys():
        assert_same(out[key], before[key])
    for key in raw:
        if isinstance(raw[key], pd.DataFrame):
            pd.testing.assert_frame_equal(out[key], raw[key])
    for key in ('parameters', 'diagnostics'):
        assert_same(out[key], {**fit[key], **raw[key]})
    assert out['trajectory_graph'] == raw['trajectory_graph'] != fit['trajectory_graph']
    pd.testing.assert_frame_equal(fit['cells'][['x', 'y']], out['cells'][['x', 'y']])
    # As in orderCells, root_state preserves the initial principal DFS State.
    pd.testing.assert_series_equal(fit['cells'].State, out['cells'].State)
    for col in ['Pseudotime', 'cell_tree_State', 'branch', 'parent']:
        assert not fit['cells'][col].equals(out['cells'][col])
    explicit = order_monocle2_cells(fit, meta.assign(new=1), root_state=state)
    assert explicit['cells']['new'].eq(1).all()
    with pytest.raises(ValueError, match='metadata'):
        order_monocle2_cells(tree)
    with pytest.raises(ValueError, match='Z, Y and edges'):
        order_monocle2_cells({'ddrtree': {}})
