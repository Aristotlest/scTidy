"""params(function) and function.params(): parameter tables of every public function and method.

Synthetic checks only; nothing is computed on data.
"""
import ast
import importlib
import inspect
import json
import pickle
import warnings
from importlib.machinery import SourceFileLoader
from pathlib import Path

import pandas as pd
import pytest

import sctidy as st
from sctidy.core.function_params import _descriptions, _example, params
from sctidy.core.tidy_dict import sctidy_dict
from sctidy.core.tidy_object import sctidy_object

ROOT = Path(__file__).resolve().parents[2]


def _public_callables():
    """(label, callable) for every public function and public class method in the manifest."""
    manifest = json.loads((ROOT / 'docs/api_manifest.json').read_text())
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for module_name, entry in manifest.items():
            if any(part.startswith('_') for part in module_name.split('.')):
                continue
            try:
                module = importlib.import_module(f'sctidy.{module_name}')
            except ModuleNotFoundError as error:     # optional backend absent (CI closure)
                if (error.name or 'sctidy').split('.')[0] == 'sctidy':
                    raise
                continue
            for name, signature in entry['public'].items():
                value = getattr(module, name)
                if isinstance(signature, dict) and 'methods' in signature:
                    out += [(f'{module_name}.{name}.{method}', getattr(value, method))
                            for method in signature['methods']]
                elif isinstance(signature, str) or 'alias' in signature:
                    out.append((f'{module_name}.{name}', value))
    return out


def test_every_public_function_and_method_has_params():
    callables = _public_callables()
    assert len(callables) > 300
    for label, function in callables:
        table = function.params()
        names = [key for key in inspect.signature(function).parameters]
        if names[:1] == ['self']:
            names = names[1:]
        assert [key.lstrip('*') for key in table['parameter']] == names, label
        assert table['description'].str.len().gt(0).all(), (label, list(table['parameter'][table['description'] == '']))


def test_find_clusters_table_and_workflow_columns():
    table = st.find_clusters.params()
    assert type(table).__name__ == 'params_table' and isinstance(table, pd.DataFrame)
    assert list(table.columns) == ['parameter', 'default', 'required', 'sctidy', 'seurat_default',
                                   'scanpy_default', 'description']
    rows = table.set_index('parameter')
    assert rows.loc['data', 'required'] and rows.loc['data', 'default'] is None
    assert rows.loc['random_seed', 'default'] == 0 and not rows.loc['random_seed', 'required']
    assert rows.loc['route', ['sctidy', 'seurat_default', 'scanpy_default']].tolist() == ['seurat', 'seurat', 'scanpy']
    assert rows.loc['cluster_method', ['sctidy', 'seurat_default', 'scanpy_default']].tolist() == ['leiden', 'louvain', None]
    assert rows.loc['leiden_method', ['sctidy', 'seurat_default', 'scanpy_default']].tolist() == ['igraph', None, None]
    assert rows.loc['graph_key', 'sctidy'] is None
    # Defaults keep their Python type (no float upcast).
    assert st.run_pca.params('n_comps')['default'].iloc[0] == 30
    assert type(st.run_pca.params('n_comps')['default'].iloc[0]) is int
    # A function the profiles do not touch has no workflow columns.
    assert list(st.tidy_records.params().columns) == ['parameter', 'default', 'required', 'description']


def test_parameter_selection_and_errors():
    one = st.find_clusters.params('leiden_method')
    assert one['parameter'].tolist() == ['leiden_method'] and list(one.index) == [0]
    two = st.find_clusters.params(['route', 'cluster_method'])
    assert two['parameter'].tolist() == ['route', 'cluster_method']
    with pytest.raises(KeyError, match="no parameter 'nope'"):
        st.find_clusters.params('nope')
    from sctidy.core import verbs
    assert verbs.mutate.params('columns')['parameter'].tolist() == ['**columns']


def test_method_forms_leave_out_self():
    a = sctidy_object.run_pca.params()
    assert 'self' not in a['parameter'].tolist() and a['parameter'].iloc[0] == 'source'
    import anndata as ad
    import numpy as np
    obj = sctidy_object(ad.AnnData(np.ones((3, 2))))
    pd.testing.assert_frame_equal(obj.run_pca.params(), a)
    assert obj.run_pca.params('route')['sctidy'].iloc[0] == 'seurat'
    assert sctidy_dict.map.params()['parameter'].tolist() == ['function', '*args', '**kwargs']
    frame = pd.DataFrame({'x': [1]})
    verb = frame.f_filter.params()
    assert verb['parameter'].iloc[0] == '*conditions' and verb.attrs['function'] == 'DataFrame.f_filter'
    assert frame.peek.params()['parameter'].tolist()[0] == 'n'


def test_lookup_by_name():
    expected = st.run_pca.params()
    for name in ('run_pca', 'sctidy.run_pca', 'pp.dimensionality.run_pca', 'sctidy.pp.dimensionality.run_pca'):
        pd.testing.assert_frame_equal(params(name), expected)
    pd.testing.assert_frame_equal(params('sctidy_object.run_pca'), sctidy_object.run_pca.params())
    with pytest.raises(KeyError, match='no scTidy function'):
        params('not_a_function')
    with pytest.raises(TypeError):
        params(sctidy_object)
    with pytest.raises(TypeError):
        params(3)


def test_descriptions_parser():
    doc = """Summary.

    Parameters
    ----------
    a, b : int
        Two at once.
    c : required
        Plain.
    first, second,
    third
        Wrapped list.
    **kwargs : default None
        Passed on.

    Returns
    -------
    x : int
        Not a parameter.
    """
    out = _descriptions(inspect.cleandoc(doc))
    assert out['a'] == out['b'] == 'int. Two at once.'
    assert out['c'] == 'Plain.'
    assert out['first'] == out['third'] == 'Wrapped list.'
    assert out['kwargs'] == out['**kwargs'] == 'Passed on.'
    assert 'x' not in out


def test_display_shows_signature_and_full_descriptions():
    table = st.find_clusters.params()
    text = repr(table)
    assert '\nfind_clusters(data, *, route=None' in text
    for line in table['description']:
        assert ' '.join(line.split()[-3:]) in ' '.join(text.split())   # wrapped, never cut
    assert "'seurat'" in text and "'scanpy'" in text
    html = table._repr_html_()
    assert table['description'].iloc[2][-40:].replace("'", '&#x27;') in html or table['description'].iloc[2][-40:] in html
    # Derived tables are plain DataFrames.
    assert type(table[table['required']]) is pd.DataFrame


def _doctest_code(function):
    """The prompt-free code of the docstring Examples section of ``function``."""
    doc = inspect.getdoc(getattr(function, '__func__', function)) or ''
    section = doc.split('\nExamples\n--------\n', 1)[1]
    return '\n'.join(line.strip()[4:] for line in section.splitlines()
                     if line.strip().startswith(('>>>', '...')))


def test_every_public_function_and_method_has_a_runnable_example():
    for label, function in _public_callables():
        example = function.params().attrs['example']
        assert example, label
        # Layout only: the code is the docstring example, statement for statement.
        assert ast.dump(ast.parse(example)) == ast.dump(ast.parse(_doctest_code(function))), label
        assert '>>>' not in example, label


def test_example_layout():
    doc = """Summary.

    Parameters
    ----------
    x : required
        Input.

    Examples
    --------
    >>> from mod import f
    >>> result = f(data, source='layer:counts', sample_column='sample', cell_type_column='cell_type', n=3)
    >>> out = g(a,
    ...         b=1)
    >>> short = f(x)   # a note
    >>> fig = obj.prepare(source='layer:lognorm', cell_type_column='seurat_louvain_res_0_5', n=100).plot()
    """
    assert _example(inspect.cleandoc(doc)) == (
        "from mod import f\n"
        "result = f(\n    data,\n    source='layer:counts',\n    sample_column='sample',\n"
        "    cell_type_column='cell_type',\n    n=3,\n)\n"
        "out = g(a,\n        b=1)\n"
        "short = f(x)   # a note\n"
        "fig = obj.prepare(\n    source='layer:lognorm',\n    cell_type_column='seurat_louvain_res_0_5',\n"
        "    n=100,\n).plot()")
    assert _example('Summary only.') == ''


def test_display_shows_the_example():
    table = st.run_pca.params('n_comps')
    example = table.attrs['example']
    assert 'run_pca(' in example
    text = repr(table)
    assert text.startswith('Example:\n    ' + example.splitlines()[0])
    assert text.index(example.splitlines()[-1]) < text.index('run_pca(data') < text.index('n_comps:')
    html = table._repr_html_()
    assert html.startswith('<p><b>Example</b></p><pre>')
    assert html.index('<b>Example</b>') < html.index('<pre>run_pca(') < html.index('<table')
    assert 'mask_var=&#x27;highly_variable&#x27;' in html
    # The selection keeps the whole example; a derived table drops the display.
    assert st.run_pca.params().attrs['example'] == example


def test_attribute_and_import_hook_keep_modules_ordinary():
    from sctidy.pp import dimensionality
    assert type(dimensionality.__loader__) is SourceFileLoader
    assert 'def run_pca' in inspect.getsource(st.run_pca)
    assert pickle.loads(pickle.dumps(st.run_pca)) is st.run_pca
    assert 'params of run_pca' in repr(st.run_pca.params)
    assert st.params.params()['parameter'].tolist() == ['function', 'parameter']
