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
    from sctidy.clustering.subcluster import find_subclusters
    from sctidy.workflows.samples_workflow import rerun_subclustering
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
    assert list(table.columns) == ['name', 'module', 'kind', 'loaded', 'reason', 'note']
    assert isinstance(table.index, pd.RangeIndex)
    assert not table.duplicated(['name', 'module']).any()
    assert not any(part.startswith('_') for module in table['module'] for part in module.split('.'))
    assert set(table['kind']) <= {'function', 'class', 'object'}
    assert table.attrs['skipped_modules'] == {}
    bound = set(table.loc[table['loaded'], 'name'])
    assert bound == set(namespace)
    assert (table['loaded'] == (table['reason'] == '')).all()


def test_filter_masks_the_builtin_and_subset_is_the_verb(loaded, capsys):
    from sctidy.core import verbs
    from sctidy.core.single_cell import subset_by_ids
    namespace, table = loaded
    assert namespace['filter'] is verbs.filter
    assert namespace['subset'] is verbs.subset
    assert namespace['subset_by_ids'] is subset_by_ids
    row = table.set_index('name').loc['filter']
    assert row['loaded'] and 'builtins.filter' in row['note']
    assert (table.loc[table['name'] != 'filter', 'note'] == '').all()
    assert [name for name in namespace if hasattr(builtins, name)] == ['filter']
    public_functions.load_all_functions({})
    assert 'masks builtin: filter (the Python builtin is builtins.filter)' in capsys.readouterr().out


def test_builtin_style_filter_call_names_the_builtin():
    from sctidy.core.verbs import filter
    for first in (lambda value: value > 1, None):
        with pytest.raises(TypeError, match='builtins.filter'):
            filter(first, [0, 1, 2])


def test_old_single_cell_subset_name_warns_and_resolves():
    from sctidy.core import single_cell
    assert 'subset' not in vars(single_cell)
    with pytest.warns(FutureWarning, match='subset_by_ids'):
        from sctidy.core.single_cell import subset
    assert subset is single_cell.subset_by_ids
    with pytest.raises(AttributeError):
        single_cell.not_a_function


def test_names_defined_twice_are_left_out(monkeypatch):
    from sctidy.core import records, verbs

    def mutate(data):
        return data
    mutate.__module__ = records.__name__
    monkeypatch.setattr(records, 'mutate', mutate, raising=False)
    namespace = {}
    table = public_functions.load_all_functions(namespace)
    assert 'mutate' not in namespace
    rows = table[table['name'] == 'mutate']
    assert set(rows['module']) == {'sctidy.core.records', 'sctidy.core.verbs'}
    assert not rows['loaded'].any()
    assert rows['reason'].str.contains('more than one module').all()
    assert namespace['case_when'] is verbs.case_when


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


def test_old_accessor_methods_removed():
    """Verify that embedding and expression methods have been removed."""
    from sctidy.core.tidy_object import sctidy_object
    import anndata as ad
    import numpy as np

    # Create minimal test object
    adata = ad.AnnData(X=np.array([[1, 2], [3, 4]]))
    adata.obsm['X_pca'] = np.array([[0.1, 0.2], [0.3, 0.4]])
    adata.uns = {'sctidy': {
        'schema_version': '1.0',
        'sources': {'X': {'kind': 'counts'}},
        'reductions': {'pca': 'X_pca'},
        'defaults': {'source': 'X'}
    }}
    obj = sctidy_object(adata)

    # Verify old methods don't exist
    assert not hasattr(obj, 'embedding') or not callable(getattr(obj, 'embedding', None))
    assert not hasattr(obj, 'expression') or not callable(getattr(obj, 'expression', None))

    # Verify new methods do exist
    assert hasattr(obj, 'get_embedding') and callable(obj.get_embedding)
    assert hasattr(obj, 'get_expression') and callable(obj.get_expression)
