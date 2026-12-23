import numpy as np
import pandas as pd
import pytest
import anndata as ad
from scipy import sparse

from sctidy.trajectory.paga import run_dpt, run_paga
from sctidy.core.tidy_object import sctidy_object


def graph_data(disconnected=False):
    n = 30
    rows, cols = [], []
    for i in range(n - 1):
        if disconnected and i == 14:
            continue
        rows.extend([i, i + 1]); cols.extend([i + 1, i])
    conn = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    dist = conn.copy()
    obs = pd.DataFrame({'group': pd.Categorical(['a']*10+['b']*10+['c']*10,
                                                 categories=['a','b','c','unused'])},
                       index=[f'cell-{i}' for i in range(n)])
    a = ad.AnnData(X=np.arange(n*4, dtype=float).reshape(n, 4), obs=obs)
    a.uns['neighbors'] = {'distances_key':'distances', 'connectivities_key':'connectivities',
                          'params':{'n_neighbors':3}, 'sctidy_kind':'neighbors'}
    a.obsp['distances'] = dist
    a.obsp['connectivities'] = conn
    a.uns['diffmap_evals'] = np.array([np.nan])
    a.obsm['X_diffmap'] = np.full((n, 2), np.nan)
    return a


def test_native_paga_matches_direct_scanpy_and_preserves_categories():
    import scanpy as sc
    a = graph_data()
    temp = ad.AnnData(X=None, obs=pd.DataFrame(index=a.obs_names))
    temp.obsp['distances'] = a.obsp['distances'].copy()
    temp.obsp['connectivities'] = a.obsp['connectivities'].copy()
    temp.uns['neighbors'] = a.uns['neighbors'].copy()
    temp.obs['group'] = pd.Categorical(a.obs.group.to_numpy(), categories=['a','b','c'])
    sc.tl.paga(temp, groups='group', neighbors_key='neighbors', model='v1.2', use_rna_velocity=False)
    result = run_paga(a, groupby='group', neighbors_key='neighbors')
    np.testing.assert_allclose(result.uns['trajectory_paga']['connectivities'].toarray(), temp.uns['paga']['connectivities'].toarray())
    assert result.uns['trajectory_paga']['category_order'] == ['a','b','c']
    assert list(a.obs.group.cat.categories) == ['a','b','c','unused']
    assert np.isnan(a.obsm['X_diffmap']).all()


def test_native_dpt_shuffled_root_and_unreachable_cells():
    a = graph_data(disconnected=True)
    order = np.random.default_rng(9).permutation(a.n_obs)
    a = a[order].copy()
    root = 'cell-4'
    result = run_dpt(a, root_cell=root, neighbors_key='neighbors', n_components=4, n_dcs=3)
    pt = result.obs['trajectory_dpt_pseudotime']
    assert pt.loc[root] == 0
    assert pt.notna().sum() == 15
    assert pt.isna().sum() == 15
    assert result.uns['trajectory_dpt']['n_cells_unreachable'] == 15
    assert np.isfinite(result.obsm['X_trajectory_dpt']).all()


def test_wrapper_identity_and_validation_are_transactional(monkeypatch):
    a = graph_data()
    obj = sctidy_object(a)
    assert run_paga(obj, groupby='group', neighbors_key='neighbors') is not obj
    assert obj.adata is a and 'trajectory_paga' not in a.uns
    before = a.copy()
    def fail(*args, **kwargs):
        raise RuntimeError('backend failure')
    import scanpy as sc
    monkeypatch.setattr(sc.tl, 'dpt', fail)
    with pytest.raises(RuntimeError, match='backend failure'):
        run_dpt(a, root_cell='cell-8', neighbors_key='neighbors', n_components=4, n_dcs=3, inplace=True)
    assert 'trajectory_dpt' not in a.uns
    assert 'trajectory_dpt_pseudotime' not in a.obs
    np.testing.assert_array_equal(a.X, before.X)


def test_collisions_and_invalid_parameters():
    a = graph_data()
    a.obs['trajectory_dpt_pseudotime'] = 0
    with pytest.raises(ValueError, match='occupied'):
        run_dpt(a, root_cell='cell-1', neighbors_key='neighbors', n_components=4, n_dcs=3)
    del a.obs['trajectory_dpt_pseudotime']
    for n in (True, 3.5, np.nan):
        with pytest.raises((TypeError, ValueError)):
            run_dpt(a, root_cell='cell-1', neighbors_key='neighbors', n_components=n, n_dcs=3)


def test_h5ad_roundtrip(tmp_path):
    out = run_dpt(graph_data(), root_cell='cell-2', neighbors_key='neighbors', n_components=4, n_dcs=3)
    path = tmp_path/'trajectory.h5ad'
    out.write_h5ad(path)
    reread = ad.read_h5ad(path)
    assert reread.uns['trajectory_dpt']['root_cell'] == 'cell-2'
    assert reread.obs['trajectory_dpt_pseudotime'].iloc[2] == 0
    assert run_dpt(reread, root_cell='cell-3').uns['trajectory_dpt']['root_cell'] == 'cell-3'


def test_latest_registry_retains_inputs_and_reserved_output_names():
    a = graph_data()
    run_dpt(a, root_cell='cell-0', neighbors_key='neighbors', n_components=4,
            n_dcs=3, key_added='first', inplace=True)
    run_dpt(a, root_cell='cell-1', neighbors_key='neighbors', n_components=5,
            n_dcs=4, random_seed=17, key_added='second', inplace=True)
    entry = a.uns['sctidy']['trajectory']['run_dpt']
    assert entry == {'root_cell': 'cell-1', 'neighbors_key': 'neighbors',
                     'n_components': 5, 'n_dcs': 4, 'random_state': 17,
                     'key_added': 'second',
                     'output_keys': ['second', 'second_pseudotime',
                                     'second_component', 'X_second']}
    del a.uns['second']
    del a.obsm['X_second']
    del a.obs['second_pseudotime']
    del a.obs['second_component']
    with pytest.raises(ValueError, match='registered'):
        run_dpt(a, root_cell='cell-2', neighbors_key='neighbors', n_components=4,
                n_dcs=3, key_added='second')


def test_graph_reference_collision_and_paga_h5ad(tmp_path):
    a = graph_data()
    a.uns['other_graph'] = {'connectivities_key': 'X_clash', 'distances_key': 'other_dist'}
    a.obsp['X_clash'] = a.obsp['connectivities'].copy()
    with pytest.raises(ValueError, match='graph reference'):
        run_dpt(a, root_cell='cell-2', neighbors_key='neighbors', n_components=4,
                n_dcs=3, key_added='clash')
    out = run_paga(graph_data(), groupby='group', neighbors_key='neighbors')
    path = tmp_path/'paga.h5ad'
    out.write_h5ad(path)
    reread = ad.read_h5ad(path)
    assert list(reread.uns['trajectory_paga']['category_order']) == ['a', 'b', 'c']
    assert reread.uns['sctidy']['trajectory']['run_paga']['key_added'] == 'trajectory_paga'


def test_direct_diffmap_dpt_match_and_alternate_named_graph():
    import scanpy as sc
    a = graph_data(disconnected=True)
    a.uns['alternate'] = {'distances_key': 'alt_dist', 'connectivities_key': 'alt_conn',
                          'params': {'n_neighbors': 3}, 'sctidy_kind': 'neighbors'}
    a.obsp['alt_dist'] = a.obsp['distances'].copy()
    a.obsp['alt_conn'] = a.obsp['connectivities'].copy()
    direct = ad.AnnData(X=None, obs=pd.DataFrame(index=a.obs_names),
                        var=pd.DataFrame(index=['placeholder']))
    direct.obsp['alt_dist'] = a.obsp['alt_dist'].copy()
    direct.obsp['alt_conn'] = a.obsp['alt_conn'].copy()
    direct.uns['alternate'] = a.uns['alternate'].copy()
    direct.uns['iroot'] = 4
    sc.tl.diffmap(direct, n_comps=4, neighbors_key='alternate', random_state=11)
    sc.tl.dpt(direct, n_dcs=3, n_branchings=0, neighbors_key='alternate')
    out = run_dpt(a, root_cell='cell-4', neighbors_key='alternate', n_components=4,
                  n_dcs=3, random_seed=11, key_added='alternate_dpt')
    np.testing.assert_allclose(out.obsm['X_alternate_dpt'], direct.obsm['X_diffmap'])
    np.testing.assert_allclose(out.obs['alternate_dpt_pseudotime'].iloc[:15],
                               direct.obs['dpt_pseudotime'].iloc[:15])
    assert out.obs['alternate_dpt_pseudotime'].iloc[15:].isna().all()


def test_dpt_reroot_saved_map(monkeypatch):
    import scanpy as sc
    a = graph_data()
    first = run_dpt(a, root_cell='cell-1', neighbors_key='neighbors', n_components=4, n_dcs=3)
    expected = run_dpt(a, root_cell='cell-4', neighbors_key='neighbors', n_components=4, n_dcs=3)
    monkeypatch.setattr(sc.tl, 'diffmap', lambda *args, **kwargs: pytest.fail('refitted map'))
    out = run_dpt(first, root_cell='cell-4')
    np.testing.assert_allclose(out.obs['trajectory_dpt_pseudotime'], expected.obs['trajectory_dpt_pseudotime'])
    np.testing.assert_array_equal(first.obsm['X_trajectory_dpt'], out.obsm['X_trajectory_dpt'])
    assert first.uns['trajectory_dpt']['root_cell'] == 'cell-1'
    assert out.uns['trajectory_dpt']['root_cell'] == 'cell-4'


def test_dpt_verify_graph_and_namespace():
    first = run_dpt(graph_data(), root_cell='cell-1', n_components=4, n_dcs=3)
    key = 'trajectory_dpt'
    for graph in ('connectivities', 'distances'):
        a = first.copy()
        a.obsp[graph][0, 1] = a.obsp[graph][1, 0] = 0.5
        with pytest.raises(ValueError, match='fresh namespace'):
            run_dpt(a, root_cell='cell-2')
    a = first.copy()
    a.obs_names = a.obs_names[::-1]
    with pytest.raises(ValueError, match='fresh namespace'):
        run_dpt(a, root_cell='cell-2')
    for slot, name in [('obs', key+'_pseudotime'), ('obs', key+'_component'), ('obsm', 'X_'+key)]:
        a = first.copy()
        del getattr(a, slot)[name]
        with pytest.raises(ValueError, match='incomplete'):
            run_dpt(a, root_cell='cell-2', inplace=True)
        assert name not in getattr(a, slot)
    a = first.copy()
    a.obs[key+'_pseudotime'] = -1.
    with pytest.raises(ValueError, match='replaced'):
        run_dpt(a, root_cell='cell-2')
    a = first.copy()
    del a.uns[key]['graph_fingerprint']
    with pytest.raises(ValueError, match='fresh namespace'):
        run_dpt(a, root_cell='cell-2')
    for name, value in [('X_'+key, {}), ('other', {'connectivities_key': key+'_component'})]:
        a = first.copy()
        a.uns[name] = value
        with pytest.raises(ValueError, match='occupied|conflicts'):
            run_dpt(a, root_cell='cell-2')
    first.uns['sctidy']['trajectory']['other'] = {'output_keys': [key+'_pseudotime']}
    with pytest.raises(ValueError, match='registered'):
        run_dpt(first, root_cell='cell-2')


def test_dpt_explicit_defaults_and_wrapper():
    first = run_dpt(graph_data(), root_cell='cell-1', n_components=11, n_dcs=3, random_seed=17)
    obj = sctidy_object(first)
    assert obj.run_dpt(root_cell='cell-2').adata.uns['trajectory_dpt']['params']['n_dcs'] == 3
    changed = obj.run_dpt(root_cell='cell-2', n_dcs=10)
    assert changed.adata.uns['trajectory_dpt']['params']['n_dcs'] == 10
    for kwargs in ({'random_seed': 42}, {'n_components': 10}):
        with pytest.raises(ValueError, match='fresh namespace'):
            obj.run_dpt(root_cell='cell-2', **kwargs)
