"""Method chaining on sctidy_object / sctidy_dict: method forms of same-type module functions,
``pipe`` / ``map``, in-chain ``peek`` / ``glimpse`` and static return types. Synthetic only."""
import ast
import contextlib
import importlib
import inspect
import io
import re
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from tests import _package

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.core.object_display import glimpse
from sctidy.core.tidy_dict import sctidy_dict
from sctidy.core.tidy_object import sctidy_object

ROOT = Path(__file__).resolve().parents[2]

#: Method forms added for chaining: method name -> module of the delegated function.
FORWARDED = {
    'standardize_column_names': 'core.column_names', 'add_gene_positions': 'core.gene_positions',
    'add_monocle2_custom_group': 'trajectory.monocle2_differential',
    'add_monocle2_trajectory_to_anndata': 'trajectory.monocle2_ext_anndata',
    'map_umap_to_monocle3': 'trajectory.monocle3_trajectory', 'run_monocle3_trajectory': 'trajectory.monocle3_trajectory',
    'annotate_clusters': 'annotation.manual_labels',
    'annotate_subclusters_by_similarity': 'workflows.subcluster_annotation', 'run_infercnv': 'annotation.cnv', 'score_cnv': 'annotation.cnv',
    'score_ithgex': 'annotation.cnv', 'score_ithcna': 'annotation.cnv', 'run_fastmnn': 'integration.fastmnn',
    'build_milo_nhoods': 'stats.milo', 'add_qc_metrics': 'qc.metrics', 'run_singler': 'annotation.singler',
    'run_slingshot': 'trajectory.slingshot', 'set_metadata': 'core.single_cell',
    'map_annotations': 'core.single_cell', 'build_spatial_neighbors': 'spatial.analysis',
    'build_banksy_matrix': 'spatial.banksy', 'build_niche_assay': 'spatial.niche',
    'add_ucell_score': 'pp.ucell_scoring', 'run_diffusion_map': 'pp.dimensionality',
}

#: Method forms not recognised by the same-type guard below: the module function returns a result
#: dict (``estimate_maturity``) or a new wrapper built from another object
#: (``build_maturity_reference``); signatures and argument forwarding are still checked.
FORWARDED_OTHER = {
    'estimate_reference_similarity': 'annotation.reference_similarity',
    'estimate_maturity': 'stats.maturity',
    'sample_clock_sensitivity': 'stats.maturity',
    'build_maturity_reference': 'stats.maturity_reference',
    'build_state_reference': 'annotation.state_reference',
    'harmonize_author_labels': 'annotation.label_harmonization',
    'annotate_celltype_subclusters': 'workflows.subcluster_annotation',
    'stratify_pseudotime_composition_bins': 'trajectory.pseudotime_composition',
    'compare_pseudotime_composition_conditions': 'trajectory.pseudotime_composition',
}
FORWARDED_METHODS = {**FORWARDED, **FORWARDED_OTHER}

#: Public functions that take an object first and return the same type but deliberately have no
#: method form; reach them with ``obj.pipe(f, ...)`` (or the dict method).
NO_METHOD = {
    'run_samples_integration': 'merges a {sample_id: object} dict; sctidy_dict.run_samples_integration',
}


def _adata():
    rng = np.random.default_rng(11)
    counts = rng.poisson(2, (40, 12)).astype(np.float32)
    counts[:20, :3] += 8
    a = ad.AnnData(sparse.csr_matrix(counts))
    a.obs_names = [f'c{i}' for i in range(40)]
    a.var_names = [f'G{i}' for i in range(10)] + ['MT-CO1', 'RPL13A']
    a.layers['counts'] = a.X.copy()
    a.layers['lognorm'] = sparse.csr_matrix(np.log1p(counts))
    a.obs['cluster'] = pd.Categorical(np.repeat(['0', '1'], 20))
    a.obs['sample'] = np.tile(['s1', 's2'], 20)
    return a


def _obj():
    return sctidy_object(_adata())


# ------------------------------------------------------------------ method forms
def _delegate(name):
    return getattr(importlib.import_module(f'sctidy.{FORWARDED_METHODS[name]}'), name)


@pytest.mark.parametrize('name', sorted(FORWARDED_METHODS))
def test_method_form_has_the_function_signature(name):
    function = list(inspect.signature(_delegate(name)).parameters.values())[1:]
    method = list(inspect.signature(getattr(sctidy_object, name)).parameters.values())[1:]
    assert [(p.name, p.kind, p.default) for p in method] == \
        [(p.name, p.kind, p.default) for p in function]


@pytest.mark.parametrize('name', sorted(FORWARDED_METHODS))
def test_method_form_forwards_every_argument_unchanged(name):
    obj = _obj()
    params = list(inspect.signature(_delegate(name)).parameters.values())[1:]
    sentinels = {p.name: object() for p in params}
    args = [sentinels[p.name] for p in params if p.kind is p.POSITIONAL_OR_KEYWORD]
    kwargs = {p.name: sentinels[p.name] for p in params if p.kind is p.KEYWORD_ONLY}
    module = importlib.import_module(f'sctidy.{FORWARDED_METHODS[name]}')
    with patch.object(module, name, return_value=obj) as backend:
        assert getattr(obj, name)(*args, **kwargs) is obj
    assert backend.call_args.args == (obj, *args)
    assert backend.call_args.kwargs == kwargs


def test_method_forms_record_the_module_function_in_methods_text():
    from sctidy.core.history import _delegate as history_delegate
    for name in FORWARDED_METHODS:
        assert history_delegate('sctidy.core.tidy_object', f'sctidy_object.{name}') == name


def _run(obj, name):
    calls = {
        'set_metadata': lambda o: o.set_metadata(
            pd.DataFrame({'obs_id': o.obs_names, 'label': ['x'] * o.n_obs}), columns=['label']),
        'map_annotations': lambda o: o.map_annotations(groupby='cluster',
                                                       mapping={'0': 'T', '1': 'B'}, column='ct'),
        'annotate_clusters': lambda o: o.annotate_clusters('cluster', {'0': 'T', '1': 'B'}),
        'add_qc_metrics': lambda o: o.add_qc_metrics(source='layer:counts', species='human'),
        'score_ithgex': lambda o: o.score_ithgex(groupby='cluster', source='layer:lognorm'),
        'run_diffusion_map': lambda o: o.run_diffusion_map(source='layer:lognorm', n_comps=3),
        'standardize_column_names': lambda o: o.standardize_column_names(),
    }
    return calls[name](obj)


@pytest.mark.parametrize('name', ['set_metadata', 'map_annotations', 'annotate_clusters',
                                  'add_qc_metrics', 'score_ithgex', 'run_diffusion_map',
                                  'standardize_column_names'])
def test_real_method_forms_return_a_new_object_and_keep_the_input(name):
    obj = _obj()
    before = (obj.obs.copy(), obj.var.copy(), set(obj.obsm), set(obj.layers))
    out = _run(obj, name)
    assert type(out) is sctidy_object and out is not obj and out.adata is not obj.adata
    pd.testing.assert_frame_equal(obj.obs, before[0])
    pd.testing.assert_frame_equal(obj.var, before[1])
    assert (set(obj.obsm), set(obj.layers)) == before[2:]
    if name != 'standardize_column_names':      # an import-time tidy step; records no history
        assert out.get_history()['function'].iloc[-1] == f'sctidy_object.{name}'


def test_method_forms_chain():
    out = (_obj().add_qc_metrics(source='layer:counts', species='human')
           .map_annotations(groupby='cluster', mapping={'0': 'T', '1': 'B'}, column='ct')
           .filter("ct == 'T'")
           .score_ithgex(groupby='sample', source='layer:lognorm'))
    assert type(out) is sctidy_object and out.n_obs == 20 and 'ithgex' in out.obs


# ------------------------------------------------------------------ inventory guard
_SAME_TYPE = re.compile(
    r'^(AnnData or sctidy_object )?(Same (supported )?type|(A new )?[Oo]bject of (the input type'
    r'|``data``.s type)|Query object of the input type|AnnData \(copy unless|AnnData (\(or|or) '
    r'``?sctidy_object|renamed copy of the same type|the updated object of the same kind)')


def _same_type_functions():
    """{name: module} of public functions documented to return the type of their first argument."""
    found = {}
    for path in _package.source_files(private=False):
        if _package.module_name(path) in ('core.tidy_object', 'core.tidy_dict', 'core.verbs'):
            continue
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.FunctionDef) or node.name.startswith('_'):
                continue
            first = (node.args.posonlyargs + node.args.args)[:1]
            if not first or first[0].arg not in ('data', 'adata'):
                continue
            doc = ast.get_docstring(node) or ''
            match = re.search(r'Returns\n-+\n(.*?)(\n\n|\Z)', doc, re.S)
            text = ' '.join(match.group(1).split()) if match else ''
            if _SAME_TYPE.match(text):
                found[node.name] = _package.module_name(path)
    return found


def test_every_same_type_function_has_a_method_form():
    same = _same_type_functions()
    assert set(FORWARDED) <= set(same)          # the guard recognises every forwarded function
    missing = sorted(name for name in same if not hasattr(sctidy_object, name) and name not in NO_METHOD)
    assert not missing, (f'add sctidy_object methods (or list them in NO_METHOD with a reason) '
                         f'for: {missing}')


# ------------------------------------------------------------------ pipe and map
def test_pipe_passes_the_object_and_returns_the_result():
    obj = _obj()
    assert obj.pipe(lambda o, a, *, b: (o, a, b), 1, b=2) == (obj, 1, 2)
    from sctidy.core.single_cell import set_metadata
    out = obj.pipe(set_metadata, pd.DataFrame({'obs_id': obj.obs_names, 'v': 1}), columns=['v'])
    assert type(out) is sctidy_object and 'v' in out.obs and 'v' not in obj.obs
    assert out.get_history()['function'].iloc[-1] == 'set_metadata'   # recorded once, by the function


def test_pipe_and_map_resolve_at_names_in_the_caller_scope():
    from sctidy.core import verbs
    cut = 1
    obj = _obj().mutate(n='cluster.cat.codes')
    assert obj.pipe(verbs.filter, 'n >= @cut').n_obs == 20
    samples = sctidy_dict(a=obj, b=obj)
    assert [v.n_obs for v in samples.map(verbs.filter, 'n >= @cut').values()] == [20, 20]


def test_map_runs_on_every_value_and_keeps_keys_and_order():
    from sctidy.qc.metrics import add_qc_metrics
    samples = sctidy_dict(s2=_obj(), s1=_obj())
    out = samples.map(add_qc_metrics, source='layer:counts', species='human')
    assert type(out) is sctidy_dict and list(out) == ['s2', 's1']
    assert all(type(v) is sctidy_object and 'pct_mt' in v.obs for v in out.values())
    assert all('pct_mt' not in v.obs for v in samples.values())
    native = sctidy_dict(x=_adata()).map(lambda a: a.copy())
    assert type(native['x']) is sctidy_object          # AnnData results are wrapped
    assert sctidy_dict(x=1, y=2).map(lambda v, k: v * k, 10) == {'x': 10, 'y': 20}
    with pytest.raises(TypeError, match='callable'):
        samples.map('add_qc_metrics')


# ------------------------------------------------------------------ peek / glimpse in chains
def _printed(call):
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        result = call()
    return result, stream.getvalue()


def test_object_peek_and_glimpse_return_self():
    obj = _obj()
    result, text = _printed(lambda: obj.peek(3))
    assert result is obj and text.startswith('shape: (40, 2)') and '# 37 more rows' in text
    result, text = _printed(lambda: obj.glimpse(max_items=2))
    assert result is obj and 'n_obs=40 n_vars=12' in text
    result, _ = _printed(lambda: obj.filter("cluster == '0'").peek(2).glimpse().filter("sample == 's1'"))
    assert type(result) is sctidy_object and result.n_obs == 10


def test_glimpse_returns_its_input_and_prints_numpy_numbers_as_values():
    frame = pd.DataFrame({'n': np.arange(3), 'x': np.array([0.1, 0.5, 2.0], dtype=np.float32)})
    result, text = _printed(lambda: glimpse(frame))
    assert result is frame
    assert 'values=[0, 1, 2]' in text and 'values=[0.1, 0.5, 2.0]' in text and 'np.' not in text
    array = np.array([np.longdouble(1) / 3])
    result, text = _printed(lambda: glimpse(array))
    assert result is array and 'values=[0.333' in text


# ------------------------------------------------------------------ static return types
@pytest.mark.skipif(shutil.which('mypy', path=str(Path(sys.executable).parent)) is None,
                    reason='mypy is not installed in this environment')
def test_chains_keep_the_sctidy_object_type_for_type_checkers(tmp_path):
    probe = tmp_path / 'probe.py'
    probe.write_text('import anndata\n'
                     'from sctidy.core.tidy_object import sctidy_object\n'
                     'obj = sctidy_object(anndata.AnnData())\n'
                     "reveal_type(obj.filter('a').normalize_log1p(source='X').run_pca(source='X'))\n"
                     "reveal_type(obj.run_fastmnn(batch_column='b').peek().glimpse())\n"
                     "reveal_type(obj.find_all_markers(groupby='g'))\n")
    completed = subprocess.run(
        [sys.executable, '-m', 'mypy', '--follow-imports=silent', '--ignore-missing-imports',
         '--no-incremental', '--cache-dir', str(tmp_path / 'cache'), str(probe)],
        cwd=tmp_path, env={'MYPYPATH': str(ROOT), 'PATH': str(Path(sys.executable).parent)},
        capture_output=True, text=True, timeout=600)
    revealed = re.findall(r'Revealed type is "([^"]+)"', completed.stdout)
    assert revealed[:2] == ['sctidy.core.tidy_object.sctidy_object'] * 2, completed.stdout
    assert revealed[2] == 'Any'          # terminal methods stay unannotated


def test_glimpse_returns_a_series_itself_not_its_array():
    series = pd.Series([1, None, 3], dtype='Int64')
    result, _ = _printed(lambda: glimpse(series))
    assert result is series
