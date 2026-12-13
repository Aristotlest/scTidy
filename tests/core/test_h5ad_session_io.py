"""h5ad gap filling (sctidy_object/sctidy_dict.write_h5ad, read_h5ad_dict) and session files.

Synthetic data only.
"""
import datetime
import gzip
import json
import os
import pathlib
import subprocess
import sys
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import sctidy as st
from sctidy.core.tidy_dict import sctidy_dict
from sctidy.core.tidy_object import sctidy_object


def _adata(n=4, prefix='c'):
    a = ad.AnnData(np.arange(n * 3, dtype=float).reshape(n, 3),
                   obs=pd.DataFrame({'sample_id': ['s1'] * n}, index=[f'{prefix}{i}' for i in range(n)]),
                   var=pd.DataFrame(index=['g1', 'g2', 'g3']))
    a.layers['counts'] = a.X.copy()
    return a


def _obj(**kw):
    return sctidy_object(_adata(**kw), validate=False)


def _write_quiet(target, path, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        target.write_h5ad(path, **kw)


# --------------------------------------------------------------------------- sctidy_object.write_h5ad
def test_plain_object_writes_without_warnings_and_round_trips(tmp_path):
    obj = _obj()
    obj.uns['note'] = {'a': 1, 'b': [1, 2], 'c': 'x'}
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        obj.write_h5ad(tmp_path / 'o.h5ad')
    back = st.read_sc_object(tmp_path / 'o.h5ad')
    assert type(back) is sctidy_object
    np.testing.assert_array_equal(back.adata.X, obj.adata.X)
    assert back.uns['note']['a'] == 1 and list(back.uns['note']['b']) == [1, 2]


def test_convertible_uns_values_are_written_and_the_object_is_unchanged(tmp_path):
    obj = _obj()
    child = _obj(n=2, prefix='k')
    child.uns['inner'] = (1, 2)
    values = {
        'tup': (1, 2), 'ints': {1: 'a', 2: 'b'}, 'with_none': [1, None], 'nested': [[1], {'k': 2}],
        'series': pd.Series([1.0, 2.0], name='x'), 'date': datetime.date(2026, 12, 8),
        'stamp': pd.Timestamp('2026-12-08 10:00'), 'path': pathlib.Path('/a/b'), 'set': {'b', 'a'},
        'qc': sctidy_dict(x=sctidy_dict(y=1)), 'child': child,
        'table': pd.DataFrame({0: ['x', None], 'flag': [True, None]}),
    }
    for key, value in values.items():
        obj.uns[key] = value
    before = dict(obj.uns)
    with pytest.warns(UserWarning, match='converted form') as record:
        obj.write_h5ad(tmp_path / 'o.h5ad')
    message = ' '.join(str(w.message) for w in record)
    assert "uns['tup']: tuple -> list" in message
    assert all(obj.uns[k] is v for k, v in before.items())          # object untouched
    assert obj.uns['child'] is child and child.uns['inner'] == (1, 2)

    got = ad.read_h5ad(tmp_path / 'o.h5ad').uns
    assert list(got['tup']) == [1, 2]
    assert got['ints'] == {'1': 'a', '2': 'b'}
    assert set(got['with_none']) == {'0', '1'} and got['with_none']['0'] == 1 and got['with_none']['1'] is None
    assert list(got['nested']['0']) == [1] and got['nested']['1'] == {'k': 2}
    assert list(got['series'].columns) == ['x'] and got['series']['x'].tolist() == [1.0, 2.0]
    assert got['date'] == '2026-12-08' and got['stamp'] == '2026-12-08T10:00:00'
    assert got['path'] == '/a/b' and list(got['set']) == ['a', 'b']
    assert got['qc'] == {'x': {'y': 1}}
    assert isinstance(got['child'], ad.AnnData) and list(got['child'].uns['inner']) == [1, 2]
    table = got['table']
    assert list(table.columns) == ['0', 'flag']
    assert table['0'].tolist()[0] == 'x' and pd.isna(table['0'].tolist()[1])
    assert str(table['flag'].dtype) == 'boolean' and pd.isna(table['flag'].iloc[1])


def test_obs_columns_with_mixed_values_are_written_as_strings(tmp_path):
    obj = _obj()
    obj.obs['mixed'] = ['x', 1, None, 'y']
    obj.obs['when'] = pd.to_datetime(['2020-01-01', None, '2021-01-01', '2022-01-01'])
    original = obj.obs.copy()
    with pytest.warns(UserWarning, match=r"obs\['mixed'\]"):
        obj.write_h5ad(tmp_path / 'o.h5ad')
    assert obj.obs.equals(original) and obj.obs['mixed'].dtype == object
    back = ad.read_h5ad(tmp_path / 'o.h5ad').obs
    assert back['mixed'].tolist()[:2] == ['x', '1'] and pd.isna(back['mixed'].iloc[2])
    assert back['when'].iloc[0].startswith('2020-01-01') and pd.isna(back['when'].iloc[1])


def test_unwritable_values_raise_once_and_leave_no_file(tmp_path):
    from plotnine import ggplot
    obj = _obj()
    obj.uns['qc'] = {'plots': {'scatter': ggplot()}, 'raw': b'x'}
    target = tmp_path / 'bad.h5ad'
    with pytest.raises(TypeError) as err:
        obj.write_h5ad(target)
    text = str(err.value)
    assert "uns['qc']['plots']['scatter']: plotnine.ggplot.ggplot" in text
    assert "uns['qc']['raw']: bytes" in text and 'save_session' in text
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('convert', [None, True, False])
def test_write_preserves_string_metadata_in_memory(tmp_path, convert):
    a = _adata()
    a.var['kind'] = ['A', 'A', 'B']
    a.raw = a.copy()
    before = [frame.copy() for frame in (a.obs, a.var, a.raw.var)]
    path = tmp_path / 'o.h5ad'
    options = {} if convert is None else {'convert_strings_to_categoricals': convert}
    sctidy_object(a, validate=False).write_h5ad(path, **options)
    for frame, original in zip((a.obs, a.var, a.raw.var), before, strict=True):
        pd.testing.assert_frame_equal(frame, original)
    back = ad.read_h5ad(path)
    assert isinstance(back.obs.sample_id.dtype, pd.CategoricalDtype) == (convert is True)


def test_converted_metadata_must_not_merge_labels(tmp_path):
    obj = _obj()
    obj.obs['unit'] = np.array([1, '1', 2, '2'], dtype=object)
    target = tmp_path / 'o.h5ad'
    with pytest.raises(TypeError, match='unit.*collide'):
        obj.write_h5ad(target)
    assert not target.exists()
    assert obj.obs.unit.nunique() == 4


@pytest.mark.parametrize('start', [2**53, 2**63])
def test_h5ad_preserves_object_integer_ids(tmp_path, start):
    obj = _obj()
    obj.obs['unit'] = np.array([start, start + 1, None, start], dtype=object)
    path = tmp_path / 'ids.h5ad'
    with pytest.warns(UserWarning, match='unit'):
        obj.write_h5ad(path)
    ids = ad.read_h5ad(path).obs.unit
    assert ids.iloc[:2].tolist() == [start, start + 1] and pd.isna(ids.iloc[2])
    assert obj.obs.unit.dtype == object


@pytest.mark.parametrize('index', [pd.Index([1, '1']), pd.MultiIndex.from_tuples([('a|b', 'c'), ('a', 'b|c')])])
def test_h5ad_index_collisions(tmp_path, index):
    obj = _obj()
    obj.uns['labels'] = pd.DataFrame({'x': [1, 2]}, index=index)
    path = tmp_path / 'collision.h5ad'
    with pytest.raises(TypeError, match='index.*collide'):
        obj.write_h5ad(path)
    assert not path.exists()


def test_h5ad_raw_missing_strings(tmp_path):
    a = _adata()
    a.raw = a.copy()
    a.raw.var['symbol'] = ['A', None, 'C']
    original = a.raw.var
    with pytest.warns(UserWarning, match='raw.var'):
        sctidy_object(a).write_h5ad(tmp_path / 'raw.h5ad')
    back = ad.read_h5ad(tmp_path / 'raw.h5ad')
    assert pd.isna(back.raw.var.symbol.iloc[1])
    assert a.raw.var is original and original.symbol.dtype == object


def test_failed_write_keeps_the_previous_file(tmp_path, monkeypatch):
    obj = _obj()
    target = tmp_path / 'o.h5ad'
    obj.write_h5ad(target)
    before = target.read_bytes()

    def broken(self, filename, **kwargs):
        Path(filename).write_bytes(b'partial')
        raise OSError('disk full')
    monkeypatch.setattr(ad.AnnData, 'write_h5ad', broken)
    with pytest.raises(OSError, match='disk full'):
        obj.write_h5ad(target)
    assert target.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ['o.h5ad']


def test_slash_and_colliding_keys_are_reported(tmp_path):
    obj = _obj()
    obj.uns['res'] = {'a/b': 1, 1: 'x', '1': 'y'}
    with pytest.raises(TypeError) as err:
        obj.write_h5ad(tmp_path / 'o.h5ad')
    assert 'contains "/"' in str(err.value) and "collide as '1'" in str(err.value)


def test_view_is_written_without_becoming_a_copy(tmp_path):
    base = _adata()
    base.uns['t'] = (1, 2)
    view = base[:2]
    obj = sctidy_object(view, validate=False)
    _write_quiet(obj, tmp_path / 'v.h5ad')
    assert obj.adata.is_view
    back = ad.read_h5ad(tmp_path / 'v.h5ad')
    assert back.n_obs == 2 and list(back.uns['t']) == [1, 2]


# --------------------------------------------------------------------------- sctidy_dict.write_h5ad
def test_dict_round_trip_keeps_keys_order_and_types(tmp_path):
    samples = sctidy_dict({'S 2': _obj(prefix='a'), 's/1': _adata(prefix='b'), 'S_2': _obj(prefix='c')})
    samples['S 2'].uns['t'] = (1, 2)
    out = tmp_path / 'samples'
    _write_quiet(samples, out)
    manifest = json.loads((out / 'sctidy_dict.json').read_text())
    assert manifest['format'] == 'sctidy-dict-h5ad' and manifest['keys'] == ['S 2', 's/1', 'S_2']
    assert manifest['files'] == {'S 2': 'S_2.h5ad', 's/1': 's_1.h5ad', 'S_2': 'S_2_2.h5ad'}
    back = st.read_h5ad_dict(out)
    assert type(back) is sctidy_dict and list(back) == ['S 2', 's/1', 'S_2']
    assert all(type(v) is sctidy_object for v in back.values())
    assert list(back['s/1'].obs_names) == ['b0', 'b1', 'b2', 'b3']
    assert list(back['S 2'].uns['t']) == [1, 2]


def test_dict_refuses_to_overwrite_unless_asked(tmp_path):
    samples = sctidy_dict(a=_obj())
    out = tmp_path / 'samples'
    samples.write_h5ad(out)
    (out / 'keep.txt').write_text('mine')
    with pytest.raises(FileExistsError, match='overwrite=True'):
        samples.write_h5ad(out)
    sctidy_dict(a=_obj(n=2)).write_h5ad(out, overwrite=True)
    assert st.read_h5ad_dict(out)['a'].n_obs == 2 and (out / 'keep.txt').read_text() == 'mine'


def test_repeated_dict_overwrite_retires_only_generated_files(tmp_path):
    out = tmp_path / 'samples'
    sctidy_dict(a=_obj()).write_h5ad(out)
    path = out / 'sctidy_dict.json'
    manifest = json.loads(path.read_text())
    (out / 'a.h5ad').rename(out / 'custom.h5ad')
    manifest['files']['a'] = 'custom.h5ad'
    path.write_text(json.dumps(manifest))
    for n in (2, 3):
        sctidy_dict(a=_obj(n=n)).write_h5ad(out, overwrite=True)
        current = json.loads(path.read_text())['files']['a']
        assert sorted(p.name for p in out.glob('*.h5ad')) == [current, 'custom.h5ad']
        assert st.read_h5ad_dict(out)['a'].n_obs == n
        assert ad.read_h5ad(out / 'custom.h5ad').n_obs == 4


def test_dict_overwrite_keeps_backed_input_readable(tmp_path):
    out = tmp_path / 'samples'
    sctidy_dict(a=_obj()).write_h5ad(out)
    a = ad.read_h5ad(out / 'a.h5ad', backed='r')
    try:
        sctidy_dict(a=a).write_h5ad(out, overwrite=True)
        a.file.close()
        assert a.filename == out / 'a.h5ad'
        np.testing.assert_array_equal(a.X[:], st.read_h5ad_dict(out)['a'].adata.X)
    finally:
        a.file.close()


@pytest.mark.parametrize('failure', ['second_file', 'manifest'])
def test_failed_dict_overwrite_keeps_previous_batch(tmp_path, monkeypatch, failure):
    out = tmp_path / 'samples'
    sctidy_dict(a=_obj(n=3), b=_obj(n=4)).write_h5ad(out)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    new = sctidy_dict(a=_obj(n=5), b=_obj(n=6))
    if failure == 'second_file':
        new['b'].obs['_index'] = 1
    else:
        replace = os.replace

        def fail_manifest(src, dst):
            if Path(dst) == out / 'sctidy_dict.json':
                raise OSError('manifest failure')
            return replace(src, dst)
        monkeypatch.setattr(os, 'replace', fail_manifest)
    with pytest.raises((ValueError, OSError), match='reserved|manifest failure'):
        new.write_h5ad(out, overwrite=True)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert [obj.n_obs for obj in st.read_h5ad_dict(out).values()] == [3, 4]


def test_dict_with_other_values_or_unwritable_objects_writes_nothing(tmp_path):
    with pytest.raises(TypeError, match='save_session'):
        sctidy_dict(a=_obj(), plots={'x': 1}).write_h5ad(tmp_path / 'd1')
    with pytest.raises(TypeError, match='keys must be strings'):
        sctidy_dict({1: _obj()}).write_h5ad(tmp_path / 'd2')
    bad = _obj()
    bad.uns['f'] = lambda x: x
    with pytest.raises(TypeError, match=r"\['b'\]\.uns\['f'\]"):
        sctidy_dict(a=_obj(), b=bad).write_h5ad(tmp_path / 'd3')
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(FileNotFoundError):
        sctidy_dict(a=_obj()).write_h5ad(tmp_path / 'missing' / 'd4')


def test_read_h5ad_dict_rejects_bad_manifests(tmp_path):
    with pytest.raises(FileNotFoundError, match='read_sc_object'):
        st.read_h5ad_dict(tmp_path)
    out = tmp_path / 'd'
    sctidy_dict(a=_obj()).write_h5ad(out)
    manifest = json.loads((out / 'sctidy_dict.json').read_text())
    for files in ({'a': '../a.h5ad'}, {'a': 'b.h5ad'}):
        (out / 'sctidy_dict.json').write_text(json.dumps({**manifest, 'files': files}))
        with pytest.raises((ValueError, FileNotFoundError)):
            st.read_h5ad_dict(out)
    (out / 'sctidy_dict.json').write_text(json.dumps({**manifest, 'format_version': 99}))
    with pytest.raises(ValueError, match='update sctidy'):
        st.read_h5ad_dict(out)


# --------------------------------------------------------------------------- save_session / load_session
def _session_objects():
    from plotnine import aes, geom_point, ggplot
    obj = _obj()
    plot = ggplot(obj.obs.assign(x=range(4)), aes('x', 'x')) + geom_point()
    return {'obj': obj, 'qc': sctidy_dict(plots=sctidy_dict(scatter=plot), table=obj.obs.copy()),
            'func': lambda x: x + 1}


@pytest.mark.parametrize('compress', [True, False])
def test_session_round_trip_keeps_types(tmp_path, compress):
    saved = _session_objects()
    path = tmp_path / 'analysis.session'
    st.save_session(saved, path, compress=compress)
    assert (path.read_bytes()[:2] == b'\x1f\x8b') is compress
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        back = st.load_session(path)
    assert type(back['obj']) is sctidy_object and type(back['qc']) is sctidy_dict
    assert type(back['qc']['plots']) is sctidy_dict and back['func'](1) == 2
    np.testing.assert_array_equal(back['obj'].adata.X, saved['obj'].adata.X)
    pd.testing.assert_frame_equal(back['qc']['table'], saved['qc']['table'])
    back['qc']['plots']['scatter'].save(tmp_path / 'p.png', verbose=False)
    assert (tmp_path / 'p.png').stat().st_size > 0


def test_session_loads_in_a_new_process(tmp_path):
    path = tmp_path / 's.session.gz'
    st.save_session(_session_objects(), path)
    code = ('import sys, sctidy as st\n'
            's = st.load_session(sys.argv[1])\n'
            "s['qc']['plots']['scatter'].save(sys.argv[2], verbose=False)\n"
            "print(type(s['obj']).__name__, s['func'](2))")
    # PYTHONPATH: the new process imports this checkout, not an installed sctidy.
    env = {**os.environ, 'MPLBACKEND': 'Agg', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
           'PYTHONPATH': str(Path(__file__).resolve().parents[2])}
    done = subprocess.run([sys.executable, '-B', '-c', code, str(path), str(tmp_path / 'p.png')],
                          capture_output=True, text=True, env=env, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ['sctidy_object', '3']


def test_session_overwrite_and_path_checks(tmp_path):
    path = tmp_path / 's.session.gz'
    st.save_session([1], path)
    with pytest.raises(FileExistsError, match='overwrite=True'):
        st.save_session([2], path)
    assert st.load_session(path) == [1]
    st.save_session([2], path, overwrite=True)
    assert st.load_session(path) == [2]
    with pytest.raises(FileNotFoundError):
        st.save_session(1, tmp_path / 'no' / 'x.gz')
    with pytest.raises(IsADirectoryError):
        st.save_session(1, tmp_path)
    with pytest.raises(TypeError):
        st.save_session(1, tmp_path / 'y.gz', overwrite='yes')
    assert sorted(p.name for p in tmp_path.iterdir()) == ['s.session.gz']


def test_session_without_hard_links_still_refuses_to_overwrite(tmp_path, monkeypatch):
    def no_link(*args):
        raise PermissionError(1, 'hard links not supported')
    monkeypatch.setattr(os, 'link', no_link)
    path = tmp_path / 's.session.gz'
    st.save_session([1], path)
    assert st.load_session(path) == [1]
    with pytest.raises(FileExistsError):
        st.save_session([2], path)
    assert st.load_session(path) == [1]
    assert sorted(p.name for p in tmp_path.iterdir()) == ['s.session.gz']


def test_session_save_failure_leaves_no_file(tmp_path):
    import threading
    path = tmp_path / 's.session.gz'
    with pytest.raises(Exception):
        st.save_session({'lock': threading.Lock()}, path)
    assert list(tmp_path.iterdir()) == []


def test_load_session_rejects_other_files_and_warns_on_version_change(tmp_path):
    import pickle
    h5 = tmp_path / 'o.h5ad'
    _obj().write_h5ad(h5)
    with pytest.raises(ValueError, match='not a sctidy session'):
        st.load_session(h5)
    plain = tmp_path / 'plain.pkl'
    plain.write_bytes(pickle.dumps({'a': 1}))
    with pytest.raises(ValueError, match='not a sctidy session'):
        st.load_session(plain)

    path = tmp_path / 's.session.gz'
    st.save_session({'a': 1}, path)
    with gzip.open(path, 'rb') as stream:
        header = pickle.load(stream)
        payload = stream.read()
    header['versions'] = {**header['versions'], 'anndata': '0.0.1'}
    with gzip.open(path, 'wb') as stream:
        stream.write(pickle.dumps(header))
        stream.write(payload)
    with pytest.warns(UserWarning, match=r'anndata 0\.0\.1 -> '):
        assert st.load_session(path) == {'a': 1}
    header['format_version'] = 99
    with gzip.open(path, 'wb') as stream:
        stream.write(pickle.dumps(header))
        stream.write(payload)
    with pytest.raises(ValueError, match='update sctidy'):
        st.load_session(path)


def test_session_saved_before_the_package_layout_change_loads(tmp_path):
    # Sessions written by 0.5.3 name classes by their former flat modules (sctidy.sc_tidy_object).
    import pickle
    path = tmp_path / 'old.session.gz'
    st.save_session({'a': 1}, path)
    with gzip.open(path, 'rb') as stream:
        header = pickle.load(stream)
    obj = _obj()
    payload = pickle.dumps({'obj': obj}, protocol=2)              # unframed GLOBAL opcodes
    current = b'csctidy.core.tidy_object\nsctidy_object\n'
    assert current in payload
    payload = payload.replace(current, b'csctidy.sc_tidy_object\nsctidy_object\n')
    assert b'sctidy.core.tidy_object' not in payload
    with gzip.open(path, 'wb') as stream:
        stream.write(pickle.dumps(header))
        stream.write(payload)
    loaded = st.load_session(path)['obj']
    assert type(loaded) is sctidy_object
    assert loaded.adata.shape == obj.adata.shape


def _rewrite_session_payload(path, payload):
    import pickle
    with gzip.open(path, 'rb') as stream:
        header = pickle.load(stream)
    with gzip.open(path, 'wb') as stream:
        stream.write(pickle.dumps(header))
        stream.write(payload)


def test_session_with_a_lambda_using_a_former_module_loads(tmp_path):
    # cloudpickle stores a module global of a by-value function as subimport('<module>').
    import cloudpickle
    from sctidy.core import verbs
    namespace = {'__name__': '__main__', 'tv': verbs}
    exec('f = lambda: tv.filter', namespace)
    payload = cloudpickle.dumps({'f': namespace['f']}, protocol=2)     # BINUNICODE: 4-byte lengths
    current = b'X\x11\x00\x00\x00sctidy.core.verbs'
    assert current in payload and b'subimport' in payload
    payload = payload.replace(current, b'X\x0c\x00\x00\x00sctidy.verbs')
    path = tmp_path / 'old.session.gz'
    st.save_session({'a': 1}, path)
    _rewrite_session_payload(path, payload)
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)                 # no former-path warning
        loaded = st.load_session(path)
    assert loaded['f']() is verbs.filter


def test_session_naming_a_function_moved_out_of_its_former_module_loads(tmp_path):
    import functools
    import pickle
    from sctidy.clustering.snn_clusters import _resolutions
    payload = pickle.dumps({'f': functools.partial(_resolutions, [0.5])}, protocol=2)
    current = b'csctidy.clustering.snn_clusters\n_resolutions\n'
    assert current in payload
    payload = payload.replace(current, b'csctidy.sc_snn_clustering\n_resolutions\n')
    path = tmp_path / 'old.session.gz'
    st.save_session({'a': 1}, path)
    _rewrite_session_payload(path, payload)
    assert st.load_session(path)['f'].func is _resolutions
