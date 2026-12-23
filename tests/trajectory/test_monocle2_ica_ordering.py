import itertools
import numpy as np
import pandas as pd
import pytest
from sctidy.trajectory.monocle2_ica_ordering import order_monocle2_ica_cells as order


def line():
    return pd.DataFrame({'IC1': [0., 1., 2.5, 4., 6.]}, index=list('abcde'))


def branch():
    return pd.DataFrame([[-4,0],[-2,0],[0,0],[2,0],[5,0],[0,1.5],[0,3.5],[0,6]], index=[f'c{i}' for i in range(8)], columns=['IC1','IC2'])


def test_line_root_reverse_and_immutability():
    x = line(); before = x.copy(deep=True)
    meta = pd.DataFrame({'batch': 1}, index=x.index); mb = meta.copy(deep=True)
    a = order(x, meta, root_cell='a')
    b = order(x, root_cell='a', reverse=True)
    np.testing.assert_allclose(a['ordering'].Pseudotime, x.IC1)
    np.testing.assert_allclose(b['ordering'].Pseudotime, 6-x.IC1)
    default = order(x)
    backwards = order(x, reverse=True)
    np.testing.assert_allclose(default['ordering'].Pseudotime + backwards['ordering'].Pseudotime, 6.)
    assert a['ordering'].State.nunique() == 1
    assert a['principal_graph'] is None
    pd.testing.assert_frame_equal(x, before); pd.testing.assert_frame_equal(meta, mb)
    assert len(a['mst_edges']) == len(x)-1


def test_real_pq_branches_lineages():
    for paths in (1, 2):
        a = order(branch(), n_paths=paths)
        assert set(a['ordering'].index) == set(branch().index)
        assert a['ordering'].Pseudotime.min() == 0
        assert {'P', 'Q', 'leaf'} == set(a['pq_nodes']['type'])
        assert len(a['selected_q_nodes']) == paths
        assert a['cell_ordering_tree'].is_tree()
        assert a['ordering'].State.nunique() == (1 if paths == 1 else 3)
        if paths == 2:
            assert len(a['lineages']) == 2
            chains = list(a['lineages'].values())
            assert set(chains[0]) & set(chains[1])


def test_duplicates_keep_zero_edges():
    x = line(); x.loc['b'] = x.loc['a']
    a = order(x)
    assert a['mst'].is_connected()
    assert (a['mst_edges'].weight == 0).any()
    assert len(a['ordering']) == len(x)


def test_validation_budgets_root_state():
    x = branch()
    with pytest.raises(ValueError, match='n_paths'):
        order(x, n_paths=99)
    with pytest.raises(ValueError, match='unknown root_cell'):
        order(x, root_cell='missing')
    with pytest.raises(ValueError, match='previous'):
        order(x, root_state=1)
    with pytest.raises(ValueError, match='permutation budget'):
        order(x, max_permutations=1)
    with pytest.raises(ValueError, match='max_nodes'):
        order(x, max_nodes=2)
    with pytest.raises(MemoryError):
        order(x, max_memory_bytes=1)
    with pytest.raises(ValueError, match='ICA-only'):
        order({'method': 'DDRTree', 'embedding': x})
    a = order(x, n_paths=2)
    b = order(x, n_paths=2, root_state=1, previous=a)
    assert len(b['ordering']) == len(x)


def geometric_fixture(multiple=False):
    # Truth is prescribed by spatial rays, not by any inferred graph. The
    # backbone has 13 cells; separated asymmetric side rays avoid endpoint ties.
    pts = [(float(i), 0.) for i in range(13)]
    ids = [f't{i}' for i in range(13)]
    rays = [('a', 3., [1.2, 2.6, 4.3]),
            ('b', 8., [-1.1, -2.5, -4.2, -6.2])] if multiple else [
                ('a', 5., [1.2, 2.6, 4.3, 6.1])]
    truth = {'t12': ids.copy()}
    for label, anchor, ys in rays:
        cells = [f'{label}{i}' for i in range(len(ys))]
        pts.extend((anchor, y) for y in ys); ids.extend(cells)
        truth[cells[-1]] = [f't{i}' for i in range(int(anchor)+1)] + cells
    return pd.DataFrame(pts, index=ids, columns=['IC1', 'IC2']), truth


def assert_tree_contract(x, r):
    o = r['ordering']
    assert o.index.equals(x.index) and o.index.is_unique
    assert r['cell_ordering_tree'].is_tree()
    assert len(r['cell_ordering_edges']) == len(x)-1
    assert np.isfinite(o.Pseudotime).all() and (o.Pseudotime >= 0).all()
    assert o.loc[r['root_cell'], 'Pseudotime'] == 0
    roots = 0
    for cell, row in o.iterrows():
        if row.parent is None:
            roots += 1
            assert cell == r['root_cell']
        else:
            length = np.linalg.norm(x.loc[cell].to_numpy()-x.loc[row.parent].to_numpy())
            assert row.Pseudotime == pytest.approx(o.loc[row.parent, 'Pseudotime']+length)
    assert roots == 1
    for e in r['cell_ordering_edges'].itertuples():
        assert e.weight == pytest.approx(np.linalg.norm(x.loc[e.source]-x.loc[e.target]))


@pytest.mark.parametrize('multiple,paths', [(False, 2), (True, 3)])
def test_prespecified_geometric_membership(multiple, paths):
    x, truth = geometric_fixture(multiple)
    meta = pd.DataFrame({'batch': [0]*len(x), 'missing': np.nan}, index=x.index)
    before = meta.copy(deep=True)
    r = order(x, meta, n_paths=paths, root_cell='t0')
    assert_tree_contract(x, r)
    pd.testing.assert_frame_equal(meta, before)
    assert set(r['lineages']) == set(truth)
    # Predeclared tolerance: <=5% symmetric membership difference per lineage.
    # These small clean fixtures in fact require zero mismatches.
    for tip, expected in truth.items():
        actual = r['lineages'][tip]
        mismatch = len(set(actual)^set(expected))/len(set(expected))
        assert mismatch <= .05
        assert actual == expected
        assert np.all(np.diff(r['ordering'].loc[expected, 'Pseudotime']) > 0)
    shared = set.intersection(*(set(v) for v in r['lineages'].values()))
    expected_shared = set.intersection(*(set(v) for v in truth.values()))
    assert shared == expected_shared
    # Selecting Q paths is not a request to preserve every terminal ray.
    assert len(r['selected_q_nodes']) == paths
    if multiple:
        # With only two of three Q paths selected, the remaining P must search
        # permutations; a fully extracted Y has no nontrivial P search left.
        with pytest.raises(ValueError, match='permutation budget'):
            order(x, n_paths=2, max_permutations=1)


def test_q_dp_and_p_permutations_exhaustive_oracle():
    from sctidy.trajectory.monocle2_ica_ordering import _orient_levels
    rng = np.random.default_rng(73)
    for count in range(2, 6):
        coords = rng.normal(size=(2*count, 3))
        dist = np.linalg.norm(coords[:, None]-coords[None, :], axis=2)
        levels = [list(range(2*i, 2*i+2)) for i in range(count)]
        def brute(perm):
            costs = []
            for flips in itertools.product((False, True), repeat=count):
                seq = [a[::-1] if f else a for a, f in zip(perm, flips)]
                costs.append(sum(dist[a[-1], b[0]] for a, b in zip(seq[:-1], seq[1:])))
            return min(costs)
        assert _orient_levels(levels, dist)[1] == pytest.approx(brute(levels))
        perms = list(itertools.permutations(levels))
        assert min(_orient_levels(list(p), dist)[1] for p in perms) == pytest.approx(
            min(brute(p) for p in perms))


def test_transform_duplicates_reroot_and_rejections():
    x, _ = geometric_fixture(True)
    base = order(x, n_paths=3, root_cell='t0')
    for scale, shift in [(1e-9, 0.), (1e6, 1e9), (1., -123.)]:
        transformed = x*scale + shift
        r = order(transformed, n_paths=3, root_cell='t0')
        assert r['lineages'] == base['lineages']
        np.testing.assert_allclose(r['ordering'].Pseudotime,
                                   base['ordering'].Pseudotime*scale, rtol=1e-6, atol=1e-14)
    for kwargs in [{'root_cell': 'b3'}, {'root_cell': 't0', 'reverse': True},
                   {'root_state': base['ordering'].loc['b3', 'State'], 'previous': base}]:
        assert_tree_contract(x, order(x, n_paths=3, **kwargs))
    dup = line(); dup.loc['b'] = dup.loc['a']
    r = order(dup, root_cell='a'); assert_tree_contract(dup, r)
    assert (r['cell_ordering_edges'].weight == 0).any()
    bad = x.copy(); bad.index = ['repeat', 'repeat'] + list(x.index[2:])
    with pytest.raises(ValueError, match='unique'):
        order(bad)
    for bad in [x.astype(bool), x.astype(complex), x.assign(IC1=np.nan)]:
        with pytest.raises(ValueError, match='finite real'):
            order(bad)
    with pytest.raises(ValueError, match='metadata'):
        order(x, pd.DataFrame(index=['missing']))
    with pytest.raises(MemoryError):
        order(x, n_paths=3, max_memory_bytes=1)


def test_bounded_multilevel_recursion():
    # A long backbone with asymmetric side rays, including a nested side fork.
    pts = [(float(i), 0.) for i in range(40)]
    pts += [(10., float(y)) for y in range(1, 12)]
    pts += [(10.+float(z), 5.) for z in range(1, 5)]
    x = pd.DataFrame(pts, index=[f'n{i}' for i in range(len(pts))])
    r = order(x, n_paths=3, root_cell='n0')
    assert_tree_contract(x, r)
    assert len(r['pq_nodes'].query('type == "Q"')) >= 3


def test_reroot_saved_ica():
    prior = order(branch(), n_paths=2)
    prior['extra'] = 'kept'
    before = prior['metadata'].copy()
    expected = order(branch(), n_paths=2, previous=prior, root_state=2)
    result = order(prior, root_state=2)
    assert result['extra'] == 'kept'
    pd.testing.assert_frame_equal(result['ordering'], expected['ordering'])
    pd.testing.assert_frame_equal(prior['metadata'], before)
    single = order(prior, n_paths=1)
    assert single['parameters']['n_paths'] == 1
    pd.testing.assert_frame_equal(single['ordering'], order(branch(), n_paths=1)['ordering'])
    prior['embedding'].iloc[0, 0] += 1
    with pytest.raises(ValueError, match='original embedding'):
        order(prior, root_state=2)
    prior['embedding'] = branch()
    prior['mst'].es[0]['weight'] += 1
    with pytest.raises(ValueError, match='original embedding'):
        order(prior, root_state=2)


def test_incomplete_ica_parameters():
    prior = order(branch(), n_paths=2)
    del prior['parameters']
    for broken in (prior, dict(prior, parameters={}), dict(prior, parameters='bad')):
        with pytest.raises(ValueError, match='original embedding'):
            order(broken, root_state=2)
