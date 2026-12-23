import importlib.util
import numpy as np
import anndata as ad
import pandas as pd
import pytest
from scipy import sparse
from sctidy.trajectory.cellrank_analysis import run_cellrank_transition, run_cellrank_fate
from tests.trajectory.test_velocity_analysis import model_fixture, model_run, dense


def chain():
    a = ad.AnnData(np.ones((4, 2)), obs=pd.DataFrame(index=['start', 'mid', 'end_A', 'end_B']))
    a.obsp['cellrank_transition'] = sparse.csr_matrix([[.2, .3, .1, .4], [0, .5, .4, .1], [0, 0, 1, 0], [0, 0, 0, 1]])
    return a


STATES = {'A': ['end_A'], 'B': ['end_B']}


def test_fate_analytic_roundtrip_facade(tmp_path):
    if importlib.util.find_spec('cellrank') is None:
        pytest.skip('optional CellRank backend is not installed')
    from sctidy.core.tidy_object import sctidy_object
    a = chain(); a.obs['note'] = pd.Series([pd.NA, 'ok', 'ok', 'ok'], index=a.obs_names, dtype='string')
    out = run_cellrank_fate(a, terminal_states=STATES)
    table = out.obsm['cellrank_fate_probabilities']
    assert list(table.columns) == ['A', 'B'] and table.index.equals(a.obs_names)
    np.testing.assert_allclose(table, [[.425, .575], [.8, .2], [1, 0], [0, 1]], atol=1e-10)
    assert 'cellrank_fate_probabilities' not in a.obsm and 'term_states_fwd' not in out.obs
    changed = run_cellrank_fate(out, terminal_states={'both': ['end_A', 'end_B']})
    np.testing.assert_allclose(changed.obsm['cellrank_fate_probabilities'], 1.)
    assert list(out.obsm['cellrank_fate_probabilities']) == ['A', 'B']
    assert (out.obsp['cellrank_transition'] != changed.obsp['cellrank_transition']).nnz == 0
    run_cellrank_fate(out, terminal_states=STATES, overwrite=True)
    wrapped = sctidy_object(a).run_cellrank_fate(terminal_states=STATES)
    assert isinstance(wrapped, sctidy_object)
    # AnnData requires explicit opt-in for nullable string serialization.
    ad.settings.allow_write_nullable_strings = True
    try:
        out.write_h5ad(tmp_path / 'fate.h5ad')
    finally:
        ad.settings.allow_write_nullable_strings = False
    reload = ad.read_h5ad(tmp_path / 'fate.h5ad')
    assert list(reload.obsm['cellrank_fate_probabilities'].columns) == ['A', 'B']
    assert pd.isna(reload.obs.loc['start', 'note'])
    run_cellrank_fate(reload, terminal_states=STATES)


def test_fate_accepts_the_log1p_normalized_kind_that_normalize_log1p_registers():
    if importlib.util.find_spec('cellrank') is None:
        pytest.skip('optional CellRank backend is not installed')
    a = chain()
    a.uns['sctidy'] = {'sources': {'layer:counts': {'kind': 'counts'},
                                   'layer:lognorm': {'kind': 'log1p_normalized'}}}
    out = run_cellrank_fate(a, terminal_states=STATES)
    np.testing.assert_allclose(out.obsm['cellrank_fate_probabilities'].loc['mid'], [.8, .2], atol=1e-10)
    a.uns['sctidy']['sources']['layer:lognorm']['kind'] = 'made_up'
    with pytest.raises(ValueError, match='unknown source kind'):
        run_cellrank_fate(a, terminal_states=STATES)


@pytest.mark.parametrize('states', [{}, {'A': []}, {'A': ['missing']}, {'A': ['end_A'], 'B': ['end_A']}, {'A': [2]}, {'A': ['end_A', 'end_A']}])
def test_invalid_terminals(states):
    with pytest.raises(ValueError):
        run_cellrank_fate(chain(), terminal_states=states)


def test_no_absorption():
    a = chain(); a.obsp['cellrank_transition'][0] = [1, 0, 0, 0]
    with pytest.raises(ValueError, match='no absorption'):
        run_cellrank_fate(a, terminal_states=STATES)


@pytest.mark.parametrize('value', [-1, np.nan, np.inf, .7])
def test_invalid_transition(value):
    a = chain(); a.obsp['cellrank_transition'][0, 0] = value
    with pytest.raises(ValueError):
        run_cellrank_fate(a, terminal_states=STATES)


@pytest.mark.parametrize('kwargs', [{'inplace': True}, {'inplace': 1}, {'n_jobs': True}, {'overwrite': 1}])
def test_fate_options(kwargs):
    with pytest.raises((ValueError, TypeError)):
        run_cellrank_fate(chain(), terminal_states=STATES, **kwargs)


def test_true_transition_independent_hand_oracle(tmp_path):
    if importlib.util.find_spec('scvelo') is None or importlib.util.find_spec('cellrank') is None:
        pytest.skip('optional scVelo/CellRank backend is not installed')
    from cellrank.kernels import VelocityKernel
    a = model_run(model_fixture())
    out = run_cellrank_transition(a)
    kernel = VelocityKernel(a.copy(), attr='layers', xkey='Ms', vkey='velocity', conn_key='connectivities')
    kernel.compute_transition_matrix(model='deterministic', n_jobs=1, show_progress_bar=False)
    t = dense(out.obsp['cellrank_transition'])
    np.testing.assert_allclose(t, dense(kernel.transition_matrix), atol=1e-12)
    hand = np.zeros_like(t)
    x, v, conn = kernel._xdata, kernel._vdata, kernel.connectivities
    scale = kernel.params['softmax_scale']
    for i in range(a.n_obs):
        js = conn[i].indices
        delta = x[js] - x[i]; delta -= delta.mean(axis=1, keepdims=True)
        vi = v[i] - v[i].mean()
        norms = np.linalg.norm(delta, axis=1) * np.linalg.norm(vi)
        scores = np.divide(delta @ vi, norms, out=np.zeros(len(js)), where=norms != 0)
        weights = np.exp(scale * (scores - scores.max()))
        hand[i, js] = weights / weights.sum()
    np.testing.assert_allclose(t, hand, atol=1e-7)
    np.testing.assert_allclose(t.sum(axis=1), 1, atol=1e-12)
    assert not np.any((t > 0) & ~(dense(a.obsp['connectivities']) > 0))
    assert 'T_fwd' not in out.obsp and 'cellrank_transition' not in a.obsp
    backward = run_cellrank_transition(a, backward=True)
    np.testing.assert_allclose(np.asarray(backward.obsp['cellrank_transition'].sum(axis=1)).ravel(), 1)
    assert 'T_bwd' not in backward.obsp
    with pytest.raises(FileExistsError):
        run_cellrank_transition(out)
    run_cellrank_transition(out, overwrite=True)
    with pytest.raises(ValueError, match='input graph'):
        run_cellrank_transition(a, transition_key='connectivities', overwrite=True)
    broken = a.copy(); broken.obsp['connectivities'][0] = 0
    with pytest.raises(ValueError, match='degenerate'):
        run_cellrank_transition(broken)
    for kw in ({'random_seed': True}, {'backward': 1}, {'inplace': True}, {'n_jobs': 0}):
        with pytest.raises((TypeError, ValueError)):
            run_cellrank_transition(a, **kw)
    out.write_h5ad(tmp_path / 'transition.h5ad')
    assert ad.read_h5ad(tmp_path / 'transition.h5ad').obs_names.equals(a.obs_names)


def test_single_terminal_true_backend():
    if importlib.util.find_spec('cellrank') is None:
        pytest.skip('optional CellRank backend is not installed')
    a = chain()
    # Both absorbing endpoints belong to the same supplied terminal group.
    out = run_cellrank_fate(a, terminal_states={'one': ['end_A', 'end_B']})
    np.testing.assert_allclose(out.obsm['cellrank_fate_probabilities'], 1)


def test_custom_transition_inheritance():
    pytest.importorskip('cellrank')
    from sctidy.core.tidy_object import sctidy_object
    a = chain()
    a.obsp['custom'] = a.obsp['cellrank_transition'].copy()
    first = run_cellrank_fate(a, terminal_states=STATES, transition_key='custom')
    obj = sctidy_object(first)
    for overwrite in (True, False):
        updated = obj.run_cellrank_fate(terminal_states={'both': ['end_A', 'end_B']}, overwrite=overwrite)
        assert updated.adata.uns['sctidy']['analyses']['cellrank_fate']['transition_key'] == 'custom'
    with pytest.raises(FileExistsError):
        run_cellrank_fate(first, terminal_states=STATES, transition_key='cellrank_transition')
    changed = obj.run_cellrank_fate(terminal_states=STATES, transition_key='cellrank_transition', overwrite=True)
    assert changed.adata.uns['sctidy']['analyses']['cellrank_fate']['transition_key'] == 'cellrank_transition'


def test_fate_conflicts_require_explicit_replacement():
    pytest.importorskip('cellrank')
    first = run_cellrank_fate(chain(), terminal_states=STATES)
    key = 'cellrank_fate_probabilities'
    for case in ('array', 'index', 'columns', 'values', 'terminals', 'missing', 'legacy', 'matrix', 'cells'):
        a = first.copy()
        record = a.uns['sctidy']['analyses']['cellrank_fate']
        if case == 'array':
            a.obsm[key] = a.obsm[key].to_numpy()
        elif case == 'index':
            a.obsm[key].index = a.obs_names[::-1]
        elif case == 'columns':
            a.obsm[key].columns = ['A', 'other']
        elif case == 'values':
            a.obsm[key].iloc[0] = [.5, .5]
        elif case == 'terminals':
            record['terminal_states'].loc[0, 'cell_id'] = 'mid'
        elif case == 'missing':
            del record['terminal_states']
        elif case == 'legacy':
            del record['transition_fingerprint']
        elif case == 'matrix':
            a.obsp['cellrank_transition'][0] = [.3, .2, .1, .4]
        else:
            a.obs_names = ['mid', 'start', 'end_A', 'end_B']
        with pytest.raises(FileExistsError, match='overwrite=True'):
            run_cellrank_fate(a, terminal_states=STATES)
        if case in ('matrix', 'legacy'):
            repaired = run_cellrank_fate(a, terminal_states=STATES, overwrite=True)
            run_cellrank_fate(repaired, terminal_states=STATES)
