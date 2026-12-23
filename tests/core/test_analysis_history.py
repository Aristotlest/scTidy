"""Analysis history: outermost-only recording, storage, copy-on-write and toggle."""
import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.core import history
from sctidy.core._threads import single_threaded
from sctidy.core.history import clear_session_history, get_history, session_history, set_history_recording
from sctidy.core.tidy_object import sctidy_object


@pytest.fixture(autouse=True)
def recording():
    previous = set_history_recording(True)
    clear_session_history()
    yield
    set_history_recording(previous)
    clear_session_history()


def _adata(n_obs=12, n_vars=8):
    rng = np.random.default_rng(3)
    counts = rng.poisson(2.0, (n_obs, n_vars)).astype(float) + 1
    counts[::2, :3] += 20  # planted group 'a' markers
    a = ad.AnnData(sparse.csr_matrix(counts),
                   obs=pd.DataFrame({'group': pd.Categorical(['a', 'b'] * (n_obs // 2))},
                                    index=[f'c{i}' for i in range(n_obs)]),
                   var=pd.DataFrame(index=[f'G{i}' for i in range(n_vars)]))
    a.layers['counts'] = a.X.copy()
    return a


@single_threaded
def inner_step(adata, *, scale=1.0):
    out = adata.copy()
    out.obs['inner'] = scale
    return out


@single_threaded
def outer_step(adata, *, scale=2.0, label='x'):
    return inner_step(adata, scale=scale)


@single_threaded
def failing_step(adata, *, value=1):
    raise RuntimeError('boom')


@single_threaded
def dict_step(adata, *, n=3):
    return {'object': adata.copy(), 'table': pd.DataFrame({'n': [n]}), 'same': adata}


@single_threaded
def table_step(adata, *, n=3):
    frame = pd.DataFrame({'n': [n]})
    frame.attrs['note'] = 'kept'
    return frame


@single_threaded
def identity_step(adata, *, flag=False):
    return adata


@single_threaded
def inplace_step(adata, *, value=1, inplace=False):
    target = adata if inplace else adata.copy()
    target.obs['value'] = value
    return None if inplace else target


@single_threaded
def data_step(adata, matrix, frame, *, genes, fn, big, nested, text):
    return adata.copy()


@single_threaded
def mixed_step(adata, *, mode='a', size=3, weights=(1.0, 2.0), fn=len, table=None):
    return {'object': adata.copy(), 'nothing': None, 'mixed': [1, 'a', None, 2.5],
            'array': np.arange(4)}


def test_outermost_only_and_nonmutating():
    a = _adata()
    a.uns['sctidy'] = {'schema_version': '1.0', 'history': {}}
    before = json.dumps(a.uns['sctidy'], sort_keys=True)
    out = outer_step(a, scale=3.0)
    table = get_history(out)
    assert list(table['function']) == ['outer_step']
    assert table.loc[0, 'params'] == {'adata': '<AnnData 12×8>', 'scale': 3.0}
    assert table.loc[0, 'step'] == 1 and table.loc[0, 'timestamp'].endswith('Z')
    assert json.dumps(a.uns['sctidy'], sort_keys=True) == before
    assert list(session_history()['function']) == ['outer_step']


def test_history_chains_from_input_and_input_is_unchanged():
    a = _adata()
    first = outer_step(a)
    first_uns = json.dumps(first.uns['sctidy'], sort_keys=True)
    second = inner_step(first, scale=5.0)
    assert list(get_history(second)['function']) == ['outer_step', 'inner_step']
    assert sorted(second.uns['sctidy']['history']) == ['0001', '0002']
    assert json.dumps(first.uns['sctidy'], sort_keys=True) == first_uns
    assert get_history(a).empty and 'sctidy' not in a.uns


def test_shared_uns_containers_are_not_mutated():
    a = _adata()
    a.uns['sctidy'] = {'history': {}, 'other': {'k': 1}}

    @single_threaded
    def shallow(adata):
        out = ad.AnnData(adata.X, obs=adata.obs.copy(), var=adata.var.copy())
        out.uns = adata.uns  # deliberately share the whole mapping
        return out

    out = shallow(a)
    assert a.uns['sctidy'] == {'history': {}, 'other': {'k': 1}}
    assert list(get_history(out)['function']) == ['test_shared_uns_containers_are_not_mutated.<locals>.shallow']


def test_failed_call_not_recorded():
    a = _adata()
    with pytest.raises(RuntimeError, match='boom'):
        failing_step(a, value=2)
    assert session_history().empty
    assert 'sctidy' not in a.uns


def test_facade_records_once_under_facade_name():
    obj = sctidy_object(_adata())
    out = obj.normalize_log1p(source='layer:counts')
    table = get_history(out)
    assert list(table['function']) == ['sctidy_object.normalize_log1p']
    assert table.loc[0, 'module'] == 'sctidy.core.tidy_object'
    assert table.loc[0, 'params'] == {'source': 'layer:counts'}
    # route=None resolved from the default workflow, recorded with the workflow's name
    assert table.loc[0, 'defaults'] == {'route': 'seurat', 'inplace': False, 'layer': 'lognorm', 'overwrite': False,
                                        'set_x': False, 'target_sum': 10000.0, 'workflow': 'sctidy'}
    versions = table.loc[0, 'versions']
    assert versions['sctidy'] and versions['anndata'] == ad.__version__ and 'scanpy' in versions
    assert 'history' not in obj.adata.uns.get('sctidy', {})
    assert len(session_history()) == 1


def test_noninplace_input_deep_unchanged_and_inplace_appends():
    obj = sctidy_object(_adata())
    first = obj.normalize_log1p(source='layer:counts')
    snapshot = json.dumps(first.adata.uns['sctidy'], sort_keys=True, default=str)
    second = first.normalize_log1p(source='layer:counts', layer='lognorm2')
    assert json.dumps(first.adata.uns['sctidy'], sort_keys=True, default=str) == snapshot
    assert len(get_history(second)) == 2
    returned = first.normalize_log1p(source='layer:counts', layer='lognorm3', inplace=True)
    assert returned is first
    table = get_history(first)
    assert list(table['step']) == [1, 2]
    assert table.loc[1, 'params'] == {'inplace': True, 'layer': 'lognorm3', 'source': 'layer:counts'}


def test_inplace_module_function_appends_to_input():
    a = _adata()
    assert inplace_step(a, value=4, inplace=True) is None
    assert list(get_history(a)['function']) == ['inplace_step']


def test_returned_input_without_inplace_is_not_written():
    a = _adata()
    assert identity_step(a, flag=True) is a
    assert 'sctidy' not in a.uns
    assert list(session_history()['function']) == ['identity_step']


def test_dict_result_objects_get_history_tables_untouched():
    a = _adata()
    result = dict_step(a, n=5)
    assert list(get_history(result['object'])['function']) == ['dict_step']
    assert 'sctidy' not in result['same'].uns  # the input itself, not inplace
    assert result['table'].attrs == {}
    frame = table_step(a)
    assert frame.attrs == {'note': 'kept'}
    log = session_history()
    assert list(log['function']) == ['dict_step', 'table_step']
    assert log.loc[1, 'output'] == '<DataFrame 1×1>'


def test_data_keyword_preserves_recorded_adata_key():
    from sctidy.core.single_cell import fetch_data
    fetch_data(data=_adata(), obs_columns=['group'])
    params = session_history().iloc[-1]['params']
    assert params['adata'] == '<AnnData 12×8>'
    assert 'data' not in params


def test_dataframe_result_of_real_function_attrs_unchanged():
    from sctidy.annotation.markers import find_all_markers
    from sctidy.pp.scanpy_workflow import normalize_log1p
    set_history_recording(False)
    lognorm = normalize_log1p(_adata(), source='layer:counts')
    set_history_recording(True)
    expected = find_all_markers(lognorm, source='layer:lognorm', groupby='group').attrs
    markers = find_all_markers(lognorm, source='layer:lognorm', groupby='group')
    assert markers.attrs == expected
    assert 'history' not in lognorm.uns.get('sctidy', {})


def test_toggle_off_writes_nothing():
    a = _adata()
    assert set_history_recording(False) is True
    out = outer_step(a)
    sctidy_object(a).normalize_log1p(source='layer:counts', inplace=True)
    assert 'history' not in out.uns.get('sctidy', {})
    assert 'history' not in a.uns.get('sctidy', {})
    assert session_history().empty
    assert set_history_recording(True) is False
    with pytest.raises(TypeError):
        set_history_recording(1)


def test_params_never_store_data_and_entries_are_bounded():
    a = _adata()
    matrix = np.ones((500, 400))
    frame = pd.DataFrame(np.ones((300, 3)))
    out = data_step(a, matrix, frame, genes=[f'g{i}' for i in range(10000)], fn=np.mean,
                    big={f'k{i}': i for i in range(5000)}, nested={'x': [1, 2], 'y': {'z': np.ones(9)}},
                    text='t' * 100000)
    entry = out.uns['sctidy']['history']['0001']
    params = json.loads(entry['params'])
    assert params['matrix'] == '<ndarray shape=(500, 400) dtype=float64>'
    assert params['frame'] == '<DataFrame 300×3>'
    assert params['genes'] == '<list len=10000>'
    assert params['big'] == '<dict len=5000>'
    assert params['fn'].startswith('<callable ')
    assert params['nested'] == {'x': [1, 2], 'y': {'z': '<ndarray shape=(9,) dtype=float64>'}}
    assert len(params['text']) < 300
    assert all(isinstance(v, (str, int)) for v in entry.values())
    assert sum(len(str(v)) for v in entry.values()) < 6000
    huge = data_step(a, matrix, frame, genes=[], fn=None, big={},
                     nested={f'k{i}': 'v' * 150 for i in range(50)}, text='')
    assert len(huge.uns['sctidy']['history']['0001']['params']) <= history.MAX_PARAMS_CHARS


def test_scalar_summaries():
    assert history._summarise(np.float32(1.5)) == 1.5
    assert history._summarise(np.bool_(True)) is True
    assert history._summarise((1, 'a', None)) == [1, 'a', None]
    assert history._summarise(sparse.csr_matrix((3, 4))).startswith('<csr_matrix shape=(3, 4)')
    assert history._summarise(sctidy_object(_adata())) == '<sctidy_object 12×8>'
    assert history._summarise(pd.Series([1, 2])) == '<Series len=2>'
    assert history._summarise(object()) == '<object>'


def test_h5ad_round_trip_preserves_history(tmp_path):
    a = inner_step(outer_step(_adata()), scale=4.0)
    path = tmp_path / 'history.h5ad'
    a.write_h5ad(path)
    back = ad.read_h5ad(path)
    left, right = get_history(a), get_history(back)
    pd.testing.assert_frame_equal(left, right)
    from sctidy.io.object_io import read_sc_object
    loaded = read_sc_object(path)
    assert list(get_history(loaded)['function']) == ['outer_step', 'inner_step', 'read_sc_object']


def test_get_history_rejects_non_objects():
    with pytest.raises(TypeError):
        get_history(pd.DataFrame())
    assert list(get_history(_adata()).columns) == ['step', 'function', 'module', 'input', 'output',
                                                    'params', 'defaults', 'versions', 'timestamp']


def test_session_log_is_bounded():
    a = _adata()
    for _ in range(history.SESSION_LIMIT + 5):
        table_step(a)
    log = session_history()
    assert len(log) == history.SESSION_LIMIT
    assert log['step'].iloc[-1] == history.SESSION_LIMIT + 5
    clear_session_history()
    assert session_history().empty


def test_history_only_record_is_not_a_registration():
    out = outer_step(_adata())
    assert sctidy_object(out).validate()['registered'] is False


def test_object_history_facade():
    out = sctidy_object(_adata()).normalize_log1p(source='layer:counts')
    pd.testing.assert_frame_equal(out.get_history(), get_history(out))
    assert 'sctidy_object.get_history' not in set(session_history()['function'])


def test_output_and_defaults_round_trip_through_plain_h5ad(tmp_path):
    result = mixed_step(_adata(), size=5)
    out = result['object']
    entry = out.uns['sctidy']['history']['0001']
    assert all(isinstance(v, (str, int)) for v in entry.values())
    assert json.loads(entry['output']) == {'array': '<ndarray shape=(4,) dtype=int64>',
                                           'mixed': [1, 'a', None, 2.5], 'nothing': None,
                                           'object': '<AnnData 12×8>'}
    # Explicit non-default values in params; scalar/short defaults in defaults; callables omitted.
    assert json.loads(entry['params']) == {'adata': '<AnnData 12×8>', 'size': 5}
    assert json.loads(entry['defaults']) == {'mode': 'a', 'table': None, 'weights': [1.0, 2.0]}
    before = get_history(out)
    path = tmp_path / 'mixed.h5ad'
    out.write_h5ad(path)
    back = ad.read_h5ad(path)
    after = get_history(back)
    pd.testing.assert_frame_equal(before, after)
    stored = back.uns['sctidy']['history']['0001']
    assert all(isinstance(v, (str, int, np.integer)) for v in stored.values())
    assert after.loc[0, 'output']['mixed'] == [1, 'a', None, 2.5]


def test_older_non_json_output_is_read_consistently():
    a = _adata()
    a.uns['sctidy'] = {'history': {
        '0001': {'step': 1, 'function': 'f', 'output': '<AnnData 2×2>'},
        '0002': {'step': 2, 'function': 'g', 'output': np.array([1, 2])},
        '0003': {'step': 3, 'function': 'h', 'output': {'x': None}}}}
    table = get_history(a)
    assert list(table['output']) == ['<AnnData 2×2>', [1, 2], {'x': None}]
    assert list(table['defaults']) == [{}, {}, {}]


@pytest.mark.parametrize('inplace', [False, True])
def test_input_summary_is_taken_before_the_call(inplace):
    # An inplace filter shrinks the object it records into; 'input' still shows its size before.
    a = ad.AnnData(X=np.ones((10, 4)), obs=pd.DataFrame({'v': np.arange(10.)}, index=[f'c{i}' for i in range(10)]),
                   var=pd.DataFrame(index=[f'g{i}' for i in range(4)]))
    out = sctidy_object(a).filter_qc(method='fixed', thresholds={'v': (None, 5)}, batch_column=None,
                                     inplace=inplace)
    row = get_history(out).iloc[-1]
    assert '10' in str(row['input']) and '10' not in str(row['output'])
