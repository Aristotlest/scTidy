"""sctidy_dict, the sctidy_io boundary decorator and the DataFrame verb methods."""
import json
import pickle

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import sctidy
from sctidy.core import verbs
from sctidy.core._boundary import sctidy_io, to_sctidy, unwrap_sctidy
from sctidy.core.tidy_dict import sctidy_dict
from sctidy.core.tidy_object import sctidy_object


def _adata(n=4):
    return ad.AnnData(np.ones((n, 2)), obs=pd.DataFrame({'g': list('aabb')[:n]}, index=[f'c{i}' for i in range(n)]),
                      var=pd.DataFrame(index=['g1', 'g2']))


# --------------------------------------------------------------------------- sctidy_dict
def test_pick_sub_dict_order_and_type():
    d = sctidy_dict(a=1, b=[2], c=3)
    out = d.pick_sub_dict(['c', 'a'])
    assert type(out) is sctidy_dict and list(out.items()) == [('c', 3), ('a', 1)]
    assert d.pick_sub_dict('b')['b'] is d['b']
    assert list(d.pick_sub_dict(('a', 'a'))) == ['a']


def test_pick_sub_dict_missing_keys():
    d = sctidy_dict(a=1, b=2)
    with pytest.raises(KeyError, match=r"\['x', 'y'\]"):
        d.pick_sub_dict(['a', 'x', 'y'])
    assert d.pick_sub_dict(['a', 'x'], missing='ignore') == {'a': 1}
    with pytest.raises(ValueError, match='missing'):
        d.pick_sub_dict('a', missing='skip')
    with pytest.raises(TypeError):
        d.pick_sub_dict({'a': 1})


def test_drop_sub_dict_order_and_identity():
    d = sctidy_dict(z=[], b=[], a=[], c=[])
    before = list(d.items())
    assert list(d.drop_sub_dict('b')) == ['z', 'a', 'c']
    out = d.drop_sub_dict(['c', 'b', 'c'])
    assert type(out) is sctidy_dict and out is not d
    assert list(out) == ['z', 'a']
    assert all(out[k] is d[k] for k in out)
    assert list(d.items()) == before
    empty = d.drop_sub_dict(tuple(d))
    assert type(empty) is sctidy_dict and not empty
    assert sctidy_dict({b'ab': 1}).drop_sub_dict(b'ab') == {}


def test_drop_sub_dict_missing_keys():
    d = sctidy_dict(a=1, b=2)
    with pytest.raises(KeyError) as exc:
        d.drop_sub_dict(['x', 'a', 'y', 'x'])
    assert exc.value.args[0] == "keys not present: ['x', 'y']; available: ['a', 'b']"
    assert d.drop_sub_dict(['x', 'a'], missing='ignore') == {'b': 2}
    assert d == {'a': 1, 'b': 2}
    with pytest.raises(ValueError, match='missing'):
        d.drop_sub_dict('a', missing='skip')


@pytest.mark.parametrize('keys', [{'a': 1}, {'a'}, frozenset('a'), 42, None])
def test_drop_sub_dict_invalid_keys(keys):
    with pytest.raises(TypeError, match='keys must be'):
        sctidy_dict(a=1).drop_sub_dict(keys)


def test_keys_list_and_dict_keys_behaviour():
    from collections.abc import KeysView
    d = sctidy_dict(S2=2, S1=1)
    keys = d.keys()
    assert keys.list() == ['S2', 'S1'] and type(keys.list()) is list
    assert isinstance(keys, KeysView) and len(keys) == 2 and 'S1' in keys and 'x' not in keys
    assert list(keys) == ['S2', 'S1'] and list(reversed(keys)) == ['S1', 'S2']
    assert keys == {'S1', 'S2'} and keys == {'S1': 0, 'S2': 0}.keys()
    assert keys & {'S1', 'x'} == {'S1'} and keys | {'x'} == {'S1', 'S2', 'x'}
    assert dict(keys.mapping) == {'S2': 2, 'S1': 1}
    with pytest.raises(TypeError):
        keys.mapping['S3'] = 3
    d['S3'] = 3                                   # live view, as dict_keys
    assert keys.list() == ['S2', 'S1', 'S3']
    assert repr(keys) == "sctidy_dict_keys(['S2', 'S1', 'S3'])"
    # dict copies, unpacking, pickle and json are unchanged
    assert dict(d) == {**d} == {'S2': 2, 'S1': 1, 'S3': 3}
    assert pickle.loads(pickle.dumps(d)).keys().list() == ['S2', 'S1', 'S3']
    assert json.loads(json.dumps(d)) == {'S2': 2, 'S1': 1, 'S3': 3}
    assert sctidy_dict().keys().list() == []


def test_sctidydict_is_a_plain_dict():
    d = sctidy_dict(a=1)
    assert isinstance(d, dict) and d == {'a': 1}
    assert json.loads(json.dumps(d)) == {'a': 1}
    assert type(pickle.loads(pickle.dumps(d))) is sctidy_dict
    assert sctidy.sctidy_dict is sctidy_dict


# --------------------------------------------------------------------------- conversion
def test_to_sctidy_converts_recursively_without_copy():
    a, b = _adata(), _adata()
    df = pd.DataFrame({'x': [1]})
    out = to_sctidy({'obj': a, 'nested': {'objs': [b, None], 'table': df}, 'pair': (a, 1)})
    assert type(out) is sctidy_dict and type(out['nested']) is sctidy_dict
    assert isinstance(out['obj'], sctidy_object) and out['obj'].adata is a
    assert isinstance(out['nested']['objs'][0], sctidy_object) and out['nested']['objs'][1] is None
    assert out['nested']['table'] is df
    assert isinstance(out['pair'], tuple) and out['pair'][0].adata is a
    assert to_sctidy(df) is df


def test_unwrap_keeps_unchanged_containers():
    a = _adata(); obj = sctidy_object(a)
    plain = {'x': 1}
    assert unwrap_sctidy(plain) is plain
    seen = {}
    got = unwrap_sctidy({'s1': obj, 'k': [obj]}, seen)
    assert got['s1'] is a and got['k'][0] is a and seen == {id(a): obj}


def test_rewrapping_a_wrapper_shares_the_anndata():
    a = _adata(); obj = sctidy_object(a)
    assert sctidy_object(obj).adata is a


# --------------------------------------------------------------------------- decorator
@sctidy_io
def _demo(data, *, inplace=False):
    assert isinstance(data, ad.AnnData)          # the body only ever sees AnnData
    if inplace:
        data.obs['flag'] = True
        return data
    return {'obj': data[:2].copy(), 'n': data.n_obs, 'parts': {'first': data[:1].copy()}}


def test_boundary_unwraps_inputs_and_wraps_outputs():
    obj = sctidy_object(_adata())
    out = _demo(obj)
    assert type(out) is sctidy_dict and type(out['parts']) is sctidy_dict
    assert isinstance(out['obj'], sctidy_object) and out['obj'].n_obs == 2
    assert isinstance(out['parts']['first'], sctidy_object) and out['n'] == 4
    assert isinstance(_demo(_adata())['obj'], sctidy_object)        # AnnData input works too


def test_boundary_inplace_returns_the_same_wrapper():
    obj = sctidy_object(_adata())
    assert _demo(obj, inplace=True) is obj and obj.obs['flag'].all()


def test_boundary_mapping_input():
    @sctidy_io
    def sizes(samples):
        assert all(isinstance(v, ad.AnnData) for v in samples.values())
        return {k: v for k, v in samples.items()}
    objs = {'s1': sctidy_object(_adata()), 's2': _adata(2)}
    out = sizes(objs)
    assert out['s1'] is objs['s1'] and isinstance(out['s2'], sctidy_object)


def test_calls_from_inside_the_package_pass_through():
    namespace = {'__name__': 'sctidy._probe', '_demo': _demo, 'a': _adata()}
    exec('result = _demo(a)', namespace)
    assert type(namespace['result']) is dict and isinstance(namespace['result']['obj'], ad.AnnData)


def test_package_call_with_a_wrapper_is_converted():
    obj = sctidy_object(_adata())                         # e.g. a sctidy_object method passing self
    namespace = {'__name__': 'sctidy._probe', '_demo': _demo, 'obj': obj}
    exec('result = _demo(obj)\nsame = _demo(obj, inplace=True)', namespace)
    assert isinstance(namespace['result']['obj'], sctidy_object) and namespace['same'] is obj


@sctidy_io(wrap='input')
def _keep_shape(data, *, inplace=False):
    assert isinstance(data, (ad.AnnData, dict))  # the body only ever sees native objects
    if isinstance(data, dict):
        return {k: v[:1].copy() for k, v in data.items()}
    if inplace:
        data.obs['flag'] = True
        return data
    return data[:2].copy()


def test_wrap_input_keeps_native_calls_native():
    a = _adata()
    out = _keep_shape(a)
    assert type(out) is ad.AnnData and out.n_obs == 2
    assert _keep_shape(a, inplace=True) is a
    out = _keep_shape({'s1': _adata(), 's2': _adata(2)})
    assert type(out) is dict and all(type(v) is ad.AnnData for v in out.values())


def test_wrap_input_returns_wrappers_for_sctidy_inputs():
    obj = sctidy_object(_adata())
    out = _keep_shape(obj)
    assert isinstance(out, sctidy_object) and out.n_obs == 2
    assert _keep_shape(obj, inplace=True) is obj and obj.obs['flag'].all()
    samples = sctidy_dict(s1=sctidy_object(_adata()), s2=sctidy_object(_adata(2)))
    out = _keep_shape(samples)
    assert type(out) is sctidy_dict and list(out) == ['s1', 's2']
    assert all(isinstance(v, sctidy_object) and v.n_obs == 1 for v in out.values())
    mixed = _keep_shape({'s1': sctidy_object(_adata()), 's2': _adata(2)})
    assert type(mixed) is sctidy_dict and all(isinstance(v, sctidy_object) for v in mixed.values())


def test_wrap_input_rejects_unknown_modes():
    with pytest.raises(ValueError, match='wrap must be one of'):
        sctidy_io(wrap='never')


def test_caller_scope_skips_the_boundary_frame():
    @sctidy_io
    def env_of_caller(df):
        return verbs._caller_env(1)[0]
    marker = 'caller-local'
    assert env_of_caller(pd.DataFrame())['marker'] == 'caller-local'


# --------------------------------------------------------------------------- DataFrame verbs
def test_f_verbs_match_function_form():
    df = pd.DataFrame({'a': [1, 2, 3, 4], 'g': list('xxyy')})
    pd.testing.assert_frame_equal(df.f_filter('a > 1'), verbs.filter(df, 'a > 1'))
    pd.testing.assert_frame_equal(df.mutate(b='a * 2'), verbs.mutate(df, b='a * 2'))
    pd.testing.assert_frame_equal(df.group_by('g').summarise(m='a.mean()'),
                                  verbs.summarise(df, by='g', m='a.mean()'))
    pd.testing.assert_frame_equal(df.f_rename({'a': 'A'}), verbs.rename(df, {'a': 'A'}))
    assert list(df.columns) == ['a', 'g']                  # input untouched
    assert df.filter(['a']).columns.tolist() == ['a']      # pandas' own filter unchanged


cut = 100   # module global that must NOT win over the caller's local below


def test_f_verbs_resolve_caller_names():
    df = pd.DataFrame({'a': [1, 2, 3, 4]})
    cut = 2
    assert df.f_filter('a > @cut')['a'].tolist() == [3, 4]
    assert [df.f_filter('a > @cut') for _ in range(1)][0].shape == (2, 1)

    def inner():
        cut = 3
        return df.f_filter('a > @cut')
    assert inner()['a'].tolist() == [4]


def test_f_verbs_resolve_names_through_the_boundary():
    @sctidy_io
    def keep_above(df, threshold):
        return df.f_filter('a > @threshold')
    df = pd.DataFrame({'a': [1, 2, 3]})
    assert keep_above(df, 1)['a'].tolist() == [2, 3]


def test_f_verbs_chain_and_cover_every_table_verb():
    from sctidy.core._pandas_methods import PANDAS_NAMES, TABLE_VERBS
    df = pd.DataFrame({'a': [3, 1, 2, 4], 'g': list('xyxy')})
    cut = 1
    out = df.f_filter('a > @cut').arrange('a').f_rename({'a': 'A'}).slice_head(2)
    assert type(out) is pd.DataFrame and out['A'].tolist() == [2, 3]
    assert set(PANDAS_NAMES) == {'filter', 'count', 'rename', 'join'}
    for verb in TABLE_VERBS:
        name = 'f_' + verb if verb in PANDAS_NAMES else verb
        method = getattr(pd.DataFrame, name)
        assert method._sctidy_verb == verb and callable(getattr(verbs, verb))
        if verb not in PANDAS_NAMES:
            assert not hasattr(pd.DataFrame, 'f_' + verb)
    # pandas' own methods are untouched
    assert df.filter(['a']).columns.tolist() == ['a'] and df.count()['a'] == 4
    assert df.rename(columns={'a': 'b'}).columns.tolist() == ['b', 'g']
    assert not hasattr(pd.DataFrame, 'tidy') and not hasattr(pd.Series, 'f_filter')
    assert not hasattr(pd.Series, 'mutate')


# --------------------------------------------------------------------------- h5ad / zarr writing
def test_sc_tidy_dict_in_uns_is_written_by_every_anndata_writer(tmp_path):
    import scanpy as sc
    from sctidy.core import _h5ad_io
    assert _h5ad_io.register() and _h5ad_io.registered()
    nested = sctidy_dict(a=1, b=sctidy_dict(c=[1, 2]), d={'e': sctidy_dict(f='x')})
    obj = sctidy_object(_adata(), validate=False)
    obj.uns['res'] = nested

    def check(back):
        got = back.uns['res']
        assert type(got) is dict and type(got['b']) is dict
        assert got['a'] == 1 and list(got['b']['c']) == [1, 2] and got['d']['e']['f'] == 'x'

    obj.write_h5ad(tmp_path / 'w.h5ad'); check(ad.read_h5ad(tmp_path / 'w.h5ad'))
    assert obj.uns['res'] is nested                          # the object is not changed
    obj.adata.write_h5ad(tmp_path / 'a.h5ad'); check(ad.read_h5ad(tmp_path / 'a.h5ad'))
    obj.adata.write_zarr(tmp_path / 'a.zarr'); check(ad.read_zarr(tmp_path / 'a.zarr'))
    sc.write(tmp_path / 's.h5ad', obj.adata); check(ad.read_h5ad(tmp_path / 's.h5ad'))
    other = _adata(); other.obs_names = [f'x{i}' for i in range(other.n_obs)]
    merged = ad.concat([obj.adata, other], uns_merge='first')
    merged.write_h5ad(tmp_path / 'm.h5ad'); check(ad.read_h5ad(tmp_path / 'm.h5ad'))


def test_h5ad_fallback_when_registry_is_unavailable(tmp_path, monkeypatch):
    from sctidy.core import _h5ad_io
    monkeypatch.setattr(_h5ad_io, 'register', lambda: False)
    obj = sctidy_object(_adata(), validate=False)
    nested = sctidy_dict(a=sctidy_dict(b=1))
    obj.uns['res'] = nested
    obj.write_h5ad(tmp_path / 'f.h5ad')
    assert ad.read_h5ad(tmp_path / 'f.h5ad').uns['res'] == {'a': {'b': 1}}
    assert obj.uns['res'] is nested


def test_sc_tidy_dict_argument_reaches_the_body_as_dict():
    seen = {}

    @sctidy_io
    def body(data, *, options):
        seen['type'] = type(options); seen['inner'] = type(options['inner'])
        return None
    body(_adata(), options=sctidy_dict(inner=sctidy_dict(x=1)))
    assert seen == {'type': dict, 'inner': dict}


def _analysis_input():
    rng = np.random.default_rng(3)
    counts = rng.poisson(4, (40, 12)).astype(float)
    a = ad.AnnData(counts, obs=pd.DataFrame(
        {'cluster': pd.Categorical(np.tile(['a', 'b'], 20)),
         'sample_id': pd.Categorical(np.repeat([f's{i}' for i in range(8)], 5))},
        index=[f'c{i}' for i in range(40)]), var=pd.DataFrame(index=[f'g{i}' for i in range(12)]))
    a.obsm['X_demo'] = rng.normal(size=(40, 2))
    return a


@pytest.mark.parametrize('module,function,options', [
    ('plotting.visualization', 'summarize_expression', dict(source='X', features=['g1'], groupby='cluster')),
    ('stats.sample_analysis', 'summarize_composition', dict(sample_column='sample_id', groupby='cluster')),
], ids=['summarize_expression', 'summarize_composition'])
def test_analysis_tables_accept_wrapper_and_return_the_same_table(module, function, options):
    import importlib
    call = getattr(importlib.import_module(f'sctidy.{module}'), function)
    native = call(_analysis_input(), **options)
    wrapped = call(sctidy_object(_analysis_input()), **options)
    assert type(wrapped) is type(native) and not isinstance(wrapped, sctidy_object)
    pd.testing.assert_frame_equal(wrapped, native)


def test_embedding_plots_accept_wrapper():
    import matplotlib.pyplot as plt
    import sctidy.plotting.visualization as vis
    obj = sctidy_object(_analysis_input())
    for figure in (vis.plot_embedding(obj, reduction='demo', color='cluster'),
                   vis.plot_feature(obj, reduction='demo', source='X', feature='g1')):
        assert not isinstance(figure, (sctidy_object, ad.AnnData))
        plt.close('all')


def test_pseudobulk_de_accepts_wrapper():
    from sctidy.stats.differential_expression import run_pseudobulk_de
    rng = np.random.default_rng(5)
    mu = np.tile(rng.gamma(4, 20, 60), (8, 1)); mu[4:, :10] *= 4
    pb = ad.AnnData(rng.negative_binomial(15, 15 / (15 + mu)).astype(np.int64), obs=pd.DataFrame(
        {'group': ['T'] * 8, 'sample_id': [f's{i}' for i in range(8)],
         'condition': ['control'] * 4 + ['treated'] * 4, 'donor': [f'd{i}' for i in range(8)]},
        index=[f'pb{i}' for i in range(8)]), var=pd.DataFrame(index=[f'g{i:03d}' for i in range(60)]))
    args = dict(source='X', group='T', condition='condition', biological_unit='donor',
                reference='control', contrast='treated')
    native = run_pseudobulk_de(pb.copy(), **args)
    wrapped = run_pseudobulk_de(sctidy_object(pb.copy()), **args)
    assert type(wrapped) is type(native)
    if isinstance(native, pd.DataFrame):
        pd.testing.assert_frame_equal(wrapped, native)
