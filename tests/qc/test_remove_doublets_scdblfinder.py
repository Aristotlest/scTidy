"""remove_doublets_scdblfinder: scDblFinder scoring + removal for one sample or a sample mapping."""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import sctidy as st
from sctidy.qc.doublets import remove_doublets, remove_doublets_scdblfinder, run_scdblfinder
from sctidy.core.tidy_object import sctidy_object


def _sample(name, n=150, seed=0):
    rng = np.random.default_rng(seed)
    counts = sp.csr_matrix(rng.poisson(rng.lognormal(0., 1., (n, 120))).astype(np.float32))
    obs = pd.DataFrame({'sample_id': [name] * n}, index=[f'{name}_c{i:03}' for i in range(n)])
    a = ad.AnnData(counts.copy(), obs=obs,
                   var=pd.DataFrame(index=[f'g{j:03}' for j in range(counts.shape[1])]))
    a.layers['counts'] = counts
    # source=None resolves to 'layer:counts' (preferred over X)
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'}}}
    return a


def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*args, **kw)


def _manual(a, **kw):
    scored = _quiet(run_scdblfinder, a, source='layer:counts', library_column='sample_id', **kw)
    return _quiet(remove_doublets, scored, method='scdblfinder')


def test_single_object_matches_the_manual_chain():
    a = _sample('S1')
    before = a.obs.copy(deep=True)
    got = _quiet(remove_doublets_scdblfinder, a, library_column='sample_id')
    want = _manual(a)
    assert isinstance(got, sctidy_object)
    assert got.adata.obs_names.tolist() == want.obs_names.tolist()
    assert got.adata.n_obs < a.n_obs
    for column in ('scDblFinder_score', 'scDblFinder_class'):
        pd.testing.assert_series_equal(got.adata.obs[column], want.obs[column])
    assert (got.adata.obs['scDblFinder_class'] == 'singlet').all()
    assert 'scdblfinder' in got.adata.uns['sctidy']
    pd.testing.assert_frame_equal(a.obs, before)                    # input untouched


def test_mapping_returns_one_object_per_sample_in_order():
    samples = {'S2': _sample('S2', seed=2), 'S1': sctidy_object(_sample('S1', seed=1))}
    got = _quiet(remove_doublets_scdblfinder, samples, library_column='sample_id', expected_doublet_rate=.05)
    assert list(got) == ['S2', 'S1']
    for name, obj in samples.items():
        a = obj.adata if isinstance(obj, sctidy_object) else obj
        want = _manual(a, expected_doublet_rate=.05)
        assert isinstance(got[name], sctidy_object)
        assert got[name].adata.obs_names.tolist() == want.obs_names.tolist()
        assert {'scDblFinder_score', 'scDblFinder_class'} <= set(got[name].adata.obs)


def test_default_source_is_the_registered_counts_layer():
    a = _sample('S1')
    got = _quiet(remove_doublets_scdblfinder, a, library_column='sample_id', n_iter=1)
    want = _quiet(remove_doublets_scdblfinder, a, library_column='sample_id', source='layer:counts', n_iter=1)
    pd.testing.assert_frame_equal(got.adata.obs, want.adata.obs)
    with pytest.raises(TypeError, match='library_column'):
        remove_doublets_scdblfinder(a)


def test_top_level_export():
    assert st.remove_doublets_scdblfinder is remove_doublets_scdblfinder


@pytest.mark.parametrize('data, kw, error, match', [
    ({}, {}, ValueError, 'empty'),
    ('not data', {}, TypeError, 'AnnData or sctidy_object'),
    (None, {'library_column': 'batch'}, KeyError, "'batch'"),
    (None, {'n_iter': 0}, ValueError, 'n_iter'),
    (None, {'scdblfinder_arguments': {}}, TypeError, 'scdblfinder_arguments'),   # removed
])
def test_invalid_input(data, kw, error, match):
    with pytest.raises(error, match=match):
        remove_doublets_scdblfinder(_sample('S1') if data is None else data, **{'library_column': 'sample_id', **kw})


def test_sc_tidy_dict_method_batch():
    from sctidy.core.tidy_dict import sctidy_dict
    samples = sctidy_dict(S2=sctidy_object(_sample('S2', seed=2)), S1=sctidy_object(_sample('S1', seed=1)))
    got = _quiet(samples.remove_doublets_scdblfinder, source='layer:counts', library_column='sample_id')
    assert type(got) is sctidy_dict and list(got) == ['S2', 'S1']
    for name, obj in got.items():
        assert isinstance(obj, sctidy_object)
        want = _manual(samples[name].adata)
        assert obj.obs_names.equals(want.obs_names)
    assert all(samples[k].n_obs == 150 for k in samples)       # inputs untouched
    picked = got.pick_sub_dict('S1')
    assert list(picked) == ['S1'] and picked['S1'] is got['S1']


def test_scoring_defaults_match_run_scdblfinder():
    import inspect
    from sctidy.core.tidy_dict import sctidy_dict
    base = inspect.signature(run_scdblfinder).parameters
    for fn in (remove_doublets_scdblfinder, sctidy_dict.remove_doublets_scdblfinder):
        params = inspect.signature(fn).parameters
        shared = set(base) - {'data', 'source', 'library_column', 'n_jobs', 'inplace'}
        assert shared <= set(params), shared - set(params)
        assert {k: params[k].default for k in shared} == {k: base[k].default for k in shared}
        assert 'scdblfinder_arguments' not in params


def test_scoring_parameters_are_forwarded():
    a = _sample('S1')
    got = _quiet(remove_doublets_scdblfinder, a, library_column='sample_id', n_iter=2, random_seed=7,
                 n_artificial=200)
    want = _manual(a, n_iter=2, random_seed=7, n_artificial=200)
    assert got.adata.obs_names.tolist() == want.obs_names.tolist()
    pd.testing.assert_series_equal(got.adata.obs['scDblFinder_score'], want.obs['scDblFinder_score'])
    default = _quiet(remove_doublets_scdblfinder, a, library_column='sample_id')   # parameters not ignored
    common = got.adata.obs_names.intersection(default.adata.obs_names)
    assert not np.allclose(got.adata.obs.loc[common, 'scDblFinder_score'],
                           default.adata.obs.loc[common, 'scDblFinder_score'])
