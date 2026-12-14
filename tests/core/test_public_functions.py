"""``load_all_functions`` binds every public scTidy function and class in a namespace."""
import builtins

import pandas as pd
import pytest

import sctidy
from sctidy.core import public_functions


@pytest.fixture(scope='module')
def loaded():
    namespace = {}
    table = public_functions.load_all_functions(namespace)
    return namespace, table


def test_top_level_export_is_the_module_function():
    assert sctidy.load_all_functions is public_functions.load_all_functions
    assert 'load_all_functions' in sctidy.__all__


def test_submodule_functions_become_bare_names(loaded):
    from sctidy.clustering.subcluster import find_subclusters, rerun_subclustering
    from sctidy.communication.cellchat import import_cellchat_db
    from sctidy.core.verbs import case_when, col
    from sctidy.io.object_io import read_sc_object
    namespace, _ = loaded
    for value in (rerun_subclustering, find_subclusters, import_cellchat_db, case_when,
                  read_sc_object, sctidy.sctidy_object):
        assert namespace[value.__name__] is value
    assert namespace['col'] is col                       # module-level object listed in __all__
    assert callable(namespace['rerun_subclustering'].params)


def test_table_lists_every_name_once_per_module(loaded):
    namespace, table = loaded
    assert list(table.columns) == ['name', 'module', 'kind', 'loaded', 'reason']
    assert isinstance(table.index, pd.RangeIndex)
    assert not table.duplicated(['name', 'module']).any()
    assert not any(part.startswith('_') for module in table['module'] for part in module.split('.'))
    assert set(table['kind']) <= {'function', 'class', 'object'}
    assert table.attrs['skipped_modules'] == {}
    bound = set(table.loc[table['loaded'], 'name'])
    assert bound == set(namespace)
    assert (table['loaded'] == (table['reason'] == '')).all()


def test_ambiguous_names_and_builtins_are_left_out(loaded):
    namespace, table = loaded
    rows = table.set_index(['name', 'module'])
    assert 'subset' not in namespace
    assert set(table.loc[table['name'] == 'subset', 'module']) == {'sctidy.core.single_cell',
                                                                   'sctidy.core.verbs'}
    assert 'more than one module' in rows.loc[('subset', 'sctidy.core.verbs'), 'reason']
    assert 'filter' not in namespace
    assert 'builtin' in rows.loc[('filter', 'sctidy.core.verbs'), 'reason']
    assert not any(hasattr(builtins, name) for name in namespace)


def test_existing_names_are_not_overwritten(capsys):
    from sctidy.core.verbs import mutate
    namespace = {'case_when': 'mine', 'mutate': mutate}
    table = public_functions.load_all_functions(namespace)
    assert namespace['case_when'] == 'mine'
    assert namespace['mutate'] is mutate
    row = table.set_index('name').loc['case_when']
    assert not row['loaded'] and 'already used' in row['reason']
    assert table.set_index('name').loc['mutate', 'loaded']
    out = capsys.readouterr().out
    assert 'scTidy functions and classes loaded' in out
    assert 'not loaded: case_when' in out


def test_missing_optional_dependency_skips_the_module(monkeypatch, capsys):
    real = public_functions.importlib.import_module

    def fake(name, *args, **kwargs):
        if name == 'sctidy.trajectory.monocle2_trajectory':
            raise ModuleNotFoundError("No module named 'optional_backend'")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(public_functions.importlib, 'import_module', fake)
    namespace = {}
    table = public_functions.load_all_functions(namespace)
    assert set(table.attrs['skipped_modules']) == {'sctidy.trajectory.monocle2_trajectory'}
    assert 'sctidy.trajectory.monocle2_trajectory' not in set(table['module'])
    assert 'case_when' in namespace
    assert 'module not imported: sctidy.trajectory.monocle2_trajectory' in capsys.readouterr().out


def test_namespace_must_be_a_dict():
    with pytest.raises(TypeError, match='namespace must be a dict'):
        public_functions.load_all_functions(['not', 'a', 'dict'])
