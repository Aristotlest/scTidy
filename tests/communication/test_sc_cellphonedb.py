"""Contract units and genuine local-database CPDB integration tests."""
from tests import _paths
import os
from pathlib import Path
import tempfile
import zipfile

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.communication.cellphonedb import run_cellphonedb_statistical

DB = Path(_paths.setting('SCTIDY_CELLPHONEDB_ZIP') or _paths.MISSING_DIR)


def synthetic():
    """Select direct secreted ligand/receptor edges from the actual public DB."""
    if not DB.is_file():
        pytest.skip('CellPhoneDB v5.0.0 database zip not available (set SCTIDY_CELLPHONEDB_ZIP)')
    with zipfile.ZipFile(DB) as z:
        genes = pd.read_csv(z.open('gene_table.csv'))
        proteins = pd.read_csv(z.open('protein_table.csv'))
        multi = pd.read_csv(z.open('multidata_table.csv')).set_index('id_multidata')
        edges = pd.read_csv(z.open('interaction_table.csv'))
    gp = genes.merge(proteins, left_on='protein_id', right_on='id_protein')
    names = gp.dropna(subset=['hgnc_symbol']).drop_duplicates('protein_multidata_id').set_index('protein_multidata_id')['hgnc_symbol']
    chosen = []
    for row in edges.itertuples():
        a, b = row.multidata_1_id, row.multidata_2_id
        if a in names and b in names and bool(multi.loc[a, 'secreted']) and bool(multi.loc[b, 'receptor']):
            if names[a] != names[b]:
                chosen.append((names[a], names[b]))
        if len(chosen) == 4:
            break
    assert chosen
    symbols = list(dict.fromkeys(x for pair in chosen for x in pair))
    x = np.ones((24, len(symbols)), dtype=np.float32)
    for ligand, receptor in chosen:
        x[:12, symbols.index(ligand)] = 12
        x[12:, symbols.index(receptor)] = 12
    x = np.log1p(x / x.sum(axis=1, keepdims=True) * 1e4)
    a = ad.AnnData(sparse.csr_matrix(x), obs=pd.DataFrame({'group': ['sender']*12 + ['receiver']*12}, index=[f'cell_{i}' for i in range(24)]), var=pd.DataFrame(index=symbols))
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'log1p_normalized'}}}
    return a


def run(a, **kw):
    args = dict(source='X', groupby='group', species='human', counts_data='hgnc_symbol', database_zip=DB, n_permutations=60)
    args.update(kw)
    return run_cellphonedb_statistical(a, **args)


def same_rng(before):
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def unchanged(a, b):
    np.testing.assert_array_equal(a.X.toarray(), b.X.toarray())
    pd.testing.assert_frame_equal(a.obs, b.obs)
    pd.testing.assert_frame_equal(a.var, b.var)
    assert a.uns == b.uns


def test_native_smoke_repeat_input_rng_and_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    a = synthetic(); before = a.copy(); rng = np.random.get_state()
    first = run(a); same_rng(rng); unchanged(a, before)
    second = run(a); same_rng(rng); unchanged(a, before)
    expected = {'deconvoluted', 'deconvoluted_percents', 'means', 'pvalues', 'significant_means', 'CellSign_active_interactions', 'CellSign_active_interactions_deconvoluted'}
    assert expected <= first.keys()
    assert not first['means'].empty
    assert first['gene_coverage']['matched'].all()
    assert first['group_sizes']['n_cells'].tolist() == [12, 12]
    assert first['provenance'].iloc[0]['database_sha256'] == 'b726745421b6c8f091f9b464e1d20fc676908d18a6669a969eb08877f6dff07f'
    for key in first:
        if isinstance(first[key], pd.DataFrame):
            pd.testing.assert_frame_equal(first[key], second[key])
        else:
            # CPDB 5.0.1 returns the DataFrame class as empty CellSign sentinel.
            assert key.startswith('CellSign_')
            assert first[key] is second[key] is pd.DataFrame
    assert not list(tmp_path.iterdir())
    provenance = first['provenance'].iloc[0]
    assert provenance['cellphonedb_version'] == '5.0.1'
    assert provenance['backend'].startswith('sctidy.communication._cellphonedb_native')
    assert provenance['n_jobs'] == 1 and 'threads' not in provenance


def test_no_cellphonedb_runtime_import():
    import subprocess
    import sys
    code = ('import sys, sctidy.communication.cellphonedb, sctidy.communication._cellphonedb_native; '
            'bad = [m for m in sys.modules if m.split(".")[0] in {"cellphonedb", "geosketch", "ktplotspy", '
            '"numpy_groupies", "pycirclize", "Bio"}]; assert not bad, bad')
    subprocess.run([sys.executable, '-B', '-c', code], check=True)


@pytest.mark.parametrize('n_jobs', [2, 3])
def test_threads_above_one_rejected(n_jobs):
    # Only n_jobs=1 is supported in this release.
    with pytest.raises(ValueError, match=f'n_jobs={n_jobs}: multi-threaded'):
        run(synthetic(), n_permutations=61, n_jobs=n_jobs)


def test_native_failure_cleanup_rng(tmp_path, monkeypatch):
    # All-zero expression in one partner removes all usable edges after filtering.
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    a = synthetic()
    a.X = sparse.csr_matrix(np.tile([1.] + [0.]*(a.n_vars-1), (a.n_obs, 1)))
    rng = np.random.get_state(); before = a.copy()
    with pytest.raises(Exception):
        run(a, threshold=1.0)
    same_rng(rng); unchanged(a, before)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('kwargs', [dict(species='mouse'), dict(n_permutations=True), dict(n_permutations=0), dict(n_permutations=50), dict(n_jobs=False), dict(random_seed=-1), dict(random_seed=2**32), dict(threshold=np.nan), dict(p_value_cutoff=0), dict(max_memory_bytes=True), dict(max_memory_bytes=0), dict(max_memory_bytes=1.5), dict(max_memory_bytes=1), dict(source='missing'), dict(counts_data='symbol'), dict(groupby='missing')])
def test_parameter_rejection(kwargs):
    with pytest.raises((ValueError, MemoryError)):
        run(synthetic(), **kwargs)


@pytest.mark.parametrize('token', ['NA', '001', 'a|b', 'a\tb', 'a\nb'])
@pytest.mark.parametrize('axis', ['cell', 'group'])
def test_unsafe_tokens_explicitly_rejected(token, axis):
    a = synthetic()
    if axis == 'cell':
        a.obs_names = [token]*a.n_obs if token == '001' else [token]+list(a.obs_names[1:])
    else:
        a.obs['group'] = [token]*12 + ['receiver']*12
    with pytest.raises(ValueError):
        run(a)


@pytest.mark.parametrize('kind', ['normalized', 'log_normalized', 'counts', 'unknown', None])
def test_scale_rejection(kind):
    a = synthetic(); a.uns['sctidy']['sources']['X']['kind'] = kind
    with pytest.raises(ValueError, match='log1p_normalized'):
        run(a)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -1., 0., True, 1j])
def test_invalid_expression(bad):
    a = synthetic(); a.X = np.full(a.shape, bad)
    with pytest.raises(ValueError, match='expression'):
        run(a)


def test_raw_axis_and_layer_and_wrapper(monkeypatch):
    from sctidy.communication import _cellphonedb_native as method
    from sctidy.core.tidy_object import sctidy_object
    a = synthetic(); full = a.copy(); a.raw = full
    a = a[:, :1].copy()
    a.uns['sctidy']['sources']['raw'] = {'kind': 'log1p_normalized'}
    seen = []
    def stub(**kw):
        seen.append(kw['counts'].var_names.tolist())
        assert kw['debug_seed'] == 42 and kw['separator'] == '|'
        assert kw['meta'].index.tolist() == kw['counts'].obs_names.tolist()
        return {'unexpected_native_key': pd.DataFrame(), 'CellSign_active_interactions': pd.DataFrame()}
    monkeypatch.setattr(method, 'call', stub)
    result = run(sctidy_object(a), source='raw')
    assert seen == [full.var_names.tolist()]
    assert 'unexpected_native_key' in result
    a.layers['chosen'] = a.X.copy(); a.uns['sctidy']['sources']['layer:chosen'] = {'kind': 'log1p_normalized'}
    run(a, source='layer:chosen')
    assert seen[-1] == a.var_names.tolist()


def test_categorical_group_native():
    a = synthetic()
    a.obs['group'] = pd.Categorical(a.obs['group'], categories=['unused', 'receiver', 'sender'])
    before = a.copy()
    result = run(a)
    assert result['group_sizes']['group'].tolist() == ['sender', 'receiver']
    unchanged(a, before)


def test_backend_key_collision_cleanup(tmp_path, monkeypatch):
    from sctidy.communication import _cellphonedb_native as method
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    monkeypatch.setattr(method, 'call', lambda **kw: {'provenance': pd.DataFrame()})
    with pytest.raises(RuntimeError, match='collides'):
        run(synthetic())
    assert not list(tmp_path.iterdir())


def test_backend_mutation_failure_isolation(tmp_path, monkeypatch):
    from sctidy.communication import _cellphonedb_native as method
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    def stub(**kw):
        kw['counts'].X.data[:] = 999
        kw['meta']['cell_type'] = 'mutated'
        np.random.seed(9)
        raise RuntimeError('injected failure')
    monkeypatch.setattr(method, 'call', stub)
    a = synthetic(); before = a.copy(); rng = np.random.get_state()
    with pytest.raises(RuntimeError, match='injected'):
        run(a)
    same_rng(rng); unchanged(a, before)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('which', ['missing_group', 'numeric_group', 'empty_group', 'single_group', 'duplicate_gene', 'duplicate_cell', 'no_match', 'empty_axis'])
def test_axes_groups_matching(which):
    a = synthetic()
    if which == 'missing_group': a.obs.loc[a.obs_names[0], 'group'] = None
    if which == 'numeric_group': a.obs['group'] = [1]*12+[2]*12
    if which == 'empty_group': a.obs.loc[a.obs_names[0], 'group'] = ''
    if which == 'single_group': a.obs['group'] = 'sender'
    if which == 'duplicate_gene': a.var_names = ['same']*a.n_vars
    if which == 'duplicate_cell': a.obs_names = ['same']*a.n_obs
    if which == 'no_match': a.var_names = [f'not_gene_{i}' for i in range(a.n_vars)]
    if which == 'empty_axis': a = a[:, :0].copy()
    with pytest.raises(ValueError): run(a)


@pytest.mark.parametrize('counts', [(12, 12), (1, 3, 8), (2, 5, 9, 1)])
@pytest.mark.parametrize('seed', [0, 1, 2, 7, 42, 123, 2026, 2**32 - 1])
def test_native_shuffle_categorical_integrity_and_object_control(counts, seed):
    from collections import Counter
    from sctidy.communication import _cellphonedb_native as helper
    labels = [f'group_{i}' for i, n in enumerate(counts) for _ in range(n)]
    outputs = []
    rng = np.random.get_state()
    try:
        for categorical in (False, True):
            meta = pd.DataFrame({'cell_type': labels}, index=[f'cell_{i}' for i in range(len(labels))])
            if categorical:
                meta['cell_type'] = pd.Categorical(labels, categories=['unused'] + list(dict.fromkeys(labels)))
            before = meta.copy(deep=True)
            np.random.seed(seed)
            # Deliberately retain the upstream Categorical warning.
            shuffled = helper.shuffle_meta(meta)
            pd.testing.assert_frame_equal(meta, before)
            pd.testing.assert_index_equal(shuffled.index, meta.index)
            assert shuffled is not meta
            assert Counter(shuffled['cell_type']) == Counter(labels)
            assert shuffled['cell_type'].value_counts().reindex(list(dict.fromkeys(labels))).tolist() == list(counts)
            assert shuffled['cell_type'].tolist() != labels
            outputs.append(shuffled['cell_type'].tolist())
        assert outputs[0] == outputs[1]
    finally:
        np.random.set_state(rng)


@pytest.mark.parametrize('dense', [False, True])
def test_memory_mib_boundary_and_prescan_trap(dense, monkeypatch):
    from sctidy.communication import cellphonedb as adapter
    from sctidy.communication import _cellphonedb_native as method
    a = synthetic()
    if dense:
        a.X = a.X.toarray()
    # Unrelated var metadata must not be copied into the backend object.
    a.var['unrelated'] = 'preserve only on original'
    before_var = a.var.copy(deep=True)
    expected = a.n_obs * a.n_vars * max(a.X.dtype.itemsize, 4)
    seen = []
    def stub(**kw):
        backend = kw['counts']
        assert backend.var.empty
        pd.testing.assert_index_equal(backend.var_names, a.var_names)
        seen.append(True)
        return {}
    monkeypatch.setattr(method, 'call', stub)
    result = run(a, max_memory_bytes=expected)
    provenance = result['provenance'].iloc[0]
    assert provenance['estimated_dense_bytes'] == expected
    assert provenance['max_memory_bytes'] == expected
    assert provenance['memory_unit'] == 'bytes'
    run(a, max_memory_bytes=expected + 1)
    assert len(seen) == 2
    pd.testing.assert_frame_equal(a.var, before_var)
    original = adapter.np.isfinite
    def trap(value, *args, **kwargs):
        if isinstance(value, np.ndarray):
            raise AssertionError('expression scanned before memory rejection')
        return original(value, *args, **kwargs)
    monkeypatch.setattr(adapter.np, 'isfinite', trap)
    with pytest.raises(MemoryError, match='bytes'):
        run(a, max_memory_bytes=expected - 1)
    assert len(seen) == 2
