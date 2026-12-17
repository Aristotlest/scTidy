"""Methods text: determinism, versions, fallback and in-repository citations only."""
import ast
import re
from pathlib import Path

from tests import _package

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import sctidy

from sctidy.core import _methods_registry as registry
from sctidy.core._threads import single_threaded
from sctidy.core.history import (
    _delegate,
    clear_session_history,
    get_history,
    methods_text,
    session_history,
    set_history_recording,
)
from sctidy.core.tidy_object import sctidy_object

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def recording():
    previous = set_history_recording(True)
    clear_session_history()
    yield
    set_history_recording(previous)
    clear_session_history()


def _adata():
    rng = np.random.default_rng(5)
    counts = rng.poisson(3.0, (10, 6)).astype(float) + 1
    a = ad.AnnData(counts, obs=pd.DataFrame(index=[f'c{i}' for i in range(10)]),
                   var=pd.DataFrame(index=[f'G{i}' for i in range(6)]))
    a.layers['counts'] = a.X.copy()
    return a


@single_threaded
def unregistered_step(adata, *, alpha=0.5, label='none'):
    return adata.copy()


def _pipeline():
    obj = sctidy_object(_adata()).normalize_log1p(source='layer:counts', target_sum=1000.0,
                                                  route='scanpy')
    return sctidy_object(unregistered_step(obj.adata, alpha=0.25))


def test_repeated_steps_keep_first_order_and_distinct_parameters():
    steps = [{'function': 'custom_step', 'params': {'alpha': i}} for i in (3, 1, 2)]
    cited = {'function': 'run_scdblfinder'}
    expected = registry.compose([steps[0], cited, *steps[1:]])
    assert expected.count('custom_step') == 3
    assert registry.compose([steps[0], cited, *steps, cited] * 100) == expected


def test_sample_history_distinguishes_counts_from_design_and_inference():
    from sctidy.stats.sample_analysis import aggregate_pseudobulk, summarize_composition
    a = _adata()
    a.obs['library'] = ['one', 'two'] * 5
    a.obs['kind'] = 'T'
    summarize_composition(a, sample_column='library', groupby='kind', denominator='labeled')
    pb = aggregate_pseudobulk(a, sample_column='library', groupby='kind', source='layer:counts')
    text = methods_text(pb)
    assert 'Counts were summed by sample and group' in text
    assert 'biological unit' not in text and 'min_cells=1' in text
    assert "sample_column='library'" in text and "missing='error'" in text
    log = methods_text(session=True)
    assert 'Cell proportions' in log and "denominator='labeled'" in log
    design = registry.compose([{'function': 'build_pseudobulk_design',
                                'params': {'biological_unit': 'subject'}}])
    assert 'design matrix' in design and "biological_unit='subject'" in design
    assert 'Counts were' not in design and 'tested' not in design
    da = registry.compose([{'function': 'run_sample_differential_abundance',
                            'defaults': {'denominator': 'all', 'alpha': 0.05}}])
    assert 'HC3' in da and "denominator='all'" in da and 'alpha=0.05' in da
    for function, params in [('run_sample_differential_abundance', {}),
                             ('run_pseudobulk_de', {'method': 'edger_qlf'}),
                             ('run_pseudobulk_de', {'method': 'deseq2'})]:
        text = registry.compose([{'function': function, 'params': dict(params, leave_one_out=True)}])
        assert 'leave_one_out=True' in text


def test_deterministic_and_versioned():
    import scanpy
    first, second = _pipeline(), _pipeline()
    assert (first.adata.uns['sctidy']['history']['0001']['timestamp']
            != '') and first.methods_text() == methods_text(first)
    text = methods_text(first)
    assert text == methods_text(second) == methods_text(first)
    assert f'scTidy {sctidy.__version__}' in text and f'AnnData {ad.__version__}' in text
    assert f'Scanpy {scanpy.__version__}' in text
    assert "with target_sum=1000 and route='scanpy'." in text and 'target_sum=1000.0' not in text and 'source=' not in text
    assert re.search(r'\d{4}-\d{2}-\d{2}T', text) is None
    assert text.rstrip().splitlines()[-1] == 'No literature references are registered for the recorded steps.'


def test_fallback_sentence_for_unregistered_function():
    text = methods_text(_pipeline())
    assert 'The scTidy function unregistered_step was applied with alpha=0.25.' in text


def test_session_mode_and_argument_errors():
    _pipeline()
    text = methods_text(session=True)
    assert 'normalize_log1p' in text and 'unregistered_step' in text
    assert list(session_history()['function']) == ['sctidy_object.normalize_log1p', 'unregistered_step']
    with pytest.raises(ValueError):
        methods_text()
    with pytest.raises(ValueError):
        methods_text(_pipeline(), session=True)
    with pytest.raises(TypeError):
        methods_text(_adata(), session=1)
    assert methods_text(_adata()).startswith('No analysis steps are recorded.')


def test_registered_citations_are_numbered_once():
    entries = [
        {'function': 'run_scdblfinder', 'params': {}, 'versions': {'sctidy': '0.1.0'}},
        {'function': 'sctidy_object.find_all_markers', 'params': {'route': 'seurat'}, 'versions': {}},
        {'function': 'find_clusters', 'params': {'route': 'seurat'}, 'versions': {}},
        {'function': 'sctidy_object.find_all_markers', 'params': {'route': 'scanpy'},
         'versions': {'scanpy': '9.9'}},
    ]
    text = registry.compose(entries)
    body, refs = text.split('\nReferences\n')
    assert '[1]' in body and '[2]' in body
    assert body.count('[2]') == 2
    assert 'Scanpy rank_genes_groups' in body and 'Scanpy 9.9' in body
    listed = re.findall(r'^\[(\d+)\] ', refs, flags=re.M)
    assert listed == ['1', '2']
    assert 'scDblFinder' in refs and 'doi:10.1038/s41587-023-01767-y' in refs


def test_every_reference_comes_from_an_in_repository_file():
    for key, (text, source) in registry.REFERENCES.items():
        path = ROOT / source
        assert path.is_file(), (key, source)
        content = ' '.join(path.read_text(encoding='utf-8', errors='replace').split())
        identifiers = re.findall(r'10\.\d{4,}/[^\s>)]+', text) + re.findall(r'PMC\d+', text)
        tokens = [i.rstrip('.') for i in identifiers] + [re.split(r'[\s,]', text)[0]]
        for token in tokens:
            assert token in content, (key, token, source)
        # The full text (whitespace-normalised) must appear in its source file.
        assert ' '.join(text.split()) in content, (key, source)
    for category, (_, _, references) in registry.TEMPLATES.items():
        assert set(references) <= set(registry.REFERENCES), category



def test_no_doi_without_registered_reference():
    text = registry.compose([{'function': name, 'params': {}, 'versions': {}}
                             for name in sorted(registry.CATEGORY)]
                            # backend-dependent template (edgeR QL references)
                            + [{'function': 'run_pseudobulk_de', 'params': {'method': 'edger_qlf'},
                                'versions': {}},
                               # vendored DecontX template (Yang et al. 2020)
                               {'function': 'remove_ambient_rna', 'params': {'method': 'decontx'},
                                'versions': {}}])
    body, refs = text.split('\nReferences\n')
    assert 'doi' not in body.lower()
    numbered = re.findall(r'^\[\d+\] (.*)\.$', refs, flags=re.M)
    assert sorted(numbered) == sorted(t for t, _ in registry.REFERENCES.values())


def test_milo_da_methods_state_the_solver_used():
    defaults = {'model_contrasts': None, 'solver': 'pydeseq2', 'reml': True, 'max_iter': 50,
                'tol': 1e-5}

    def body(params):
        entry = {'function': 'run_milo_da', 'params': params, 'defaults': defaults, 'versions': {}}
        return registry.compose([entry]).split('\nReferences\n')

    edger_body, edger_refs = body({'design': '~ condition', 'solver': 'edger'})
    assert 'edgeR 5.0.0 quasi-likelihood pipeline as run by miloR 2.10.0' in edger_body
    assert 'PyDESeq2' not in edger_body and 'reml' not in edger_body and 'max_iter' not in edger_body
    assert "solver='edger'" in edger_body
    for key in registry.MILO_DA_EDGER[2]:
        assert registry.REFERENCES[key][0] in edger_refs
    default_body, default_refs = body({'design': '~ condition'})
    assert registry.TEMPLATES['milo_da'][0] in default_body
    assert 'edgeR' not in default_body and 'reml=True' in default_body
    # a mixed model ignores the solver: the mixed-model sentence is kept
    mixed_body, _ = body({'design': '~ condition + (1 | donor)', 'solver': 'edger'})
    assert registry.TEMPLATES['milo_da'][0] in mixed_body


def _public_names():
    names = set()
    for path in _package.source_files():
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                names.add(node.name)
            elif isinstance(node, ast.ClassDef) and node.name == 'sctidy_object':
                names.update(f'sctidy_object.{m.name}' for m in node.body if isinstance(m, ast.FunctionDef))
    return names


def test_registry_names_exist():
    missing = set(registry.CATEGORY) - _public_names()
    assert not missing
    assert set(registry.CATEGORY.values()) <= set(registry.TEMPLATES)


def test_defaults_are_stated_facade_named_by_module_function_and_source_omitted():
    obj = sctidy_object(_adata()).normalize_log1p(source='layer:counts')
    text = methods_text(obj)
    # The default route is the Seurat route: the port is named, the target_sum default stated.
    assert 'native port of Seurat 6.0.1 LogNormalize (scTidy normalize_log1p) with target_sum=10000 [1].' in text
    assert 'NormalizeData' not in text and 'source=' not in text and 'layer=' not in text
    assert list(get_history(obj)['function']) == ['sctidy_object.normalize_log1p']


def test_key_parameters_use_explicit_value_over_default():
    entry = {'function': 'run_pca', 'call': 'run_pca', 'versions': {},
             'params': {'n_comps': 12, 'mask_var': 'highly_variable', 'key_added': 'pca2'},
             'defaults': {'random_seed': 0, 'overwrite': False, 'inplace': False, 'source': 'X'}}
    text = registry.compose([entry])
    assert 'with n_comps=12, random_seed=0 and mask_var=\'highly_variable\' [1].' in text
    assert 'key_added' not in text and 'overwrite' not in text


PLUMBING = ['source', 'layer', 'key_added', 'overwrite', 'inplace', 'copy', 'set_x', 'output_dir',
            'output_h5ad', 'output_path', 'verbose', 'show', 'progress', 'neighbors_key',
            'reference_source', 'counts_layer', 'n_jobs', 'cache_dir', 'metadata_file']


def test_plumbing_parameters_are_omitted_but_kept_in_history():
    assert all(registry.is_plumbing(name) for name in PLUMBING)
    assert not any(registry.is_plumbing(name) for name in
                   ('batch_key', 'batch_column', 'n_comps', 'random_seed', 'resolution', 'route'))
    params = {name: 'x' for name in PLUMBING}
    params['resolution'] = 0.5
    text = registry.compose([{'function': 'find_clusters',
                              'params': dict({name: 'x' for name in PLUMBING},
                                             route='scanpy', resolutions=[0.5]),
                              'defaults': {'random_seed': 0}, 'versions': {}}])
    body = text.split('\nReferences\n')[0]
    assert "with cluster_method='leiden', resolutions=[0.5], random_seed=0 and route='scanpy'." in body
    assert not any(f'{name}=' in body for name in PLUMBING)
    fallback = registry.compose([{'function': 'other', 'params': params, 'versions': {}}])
    assert 'The scTidy function other was applied with resolution=0.5.' in fallback
    storage_only = registry.compose([{'function': 'other', 'params': {'source': 'X'}, 'versions': {}}])
    assert 'The scTidy function other was applied.' in storage_only
    assert 'The scTidy function other was applied with default parameters.' in registry.compose(
        [{'function': 'other', 'params': {'adata': '<AnnData 2×2>'}, 'versions': {}}])


def _signatures():
    names = {}
    for path in _package.source_files():
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in tree.body:
            functions = [node] if isinstance(node, ast.FunctionDef) else (
                [m for m in node.body if isinstance(m, ast.FunctionDef)]
                if isinstance(node, ast.ClassDef) and node.name == 'sctidy_object' else [])
            for function in functions:
                key = function.name if function is node else f'sctidy_object.{function.name}'
                names[key] = {a.arg for a in function.args.args + function.args.kwonlyargs}
    return names


def test_key_parameters_exist_and_are_methodological():
    signatures = _signatures()
    members = {**registry._MEMBERS, 'markers': registry.MARKER_FUNCTIONS}
    assert set(registry.KEY_PARAMETERS) <= set(members)
    for category, keys in registry.KEY_PARAMETERS.items():
        available = set().union(*(signatures.get(m, set()) for m in members[category]))
        assert set(keys) <= available, (category, set(keys) - available)
        assert not any(registry.is_plumbing(k) for k in keys), category


def test_result_affecting_parameters_exist_and_are_execution_parameters():
    signatures = _signatures()
    members = {**registry._MEMBERS, 'markers': registry.MARKER_FUNCTIONS}
    assert set(registry.RESULT_AFFECTING) <= set(members)
    for category, keys in registry.RESULT_AFFECTING.items():
        available = set().union(*(signatures.get(m, set()) for m in members[category]))
        assert set(keys) <= available, (category, set(keys) - available)
        # Methodological parameters belong in KEY_PARAMETERS instead.
        assert all(registry.is_plumbing(k) for k in keys), category
        assert not set(keys) & set(registry.KEY_PARAMETERS.get(category, ())), category
    shown = registry._parameters({'chunk_size': 13, 'n_jobs': 1}, {}, ('chunk_size',))
    assert shown == ['chunk_size=13']
    assert registry._parameters({'chunk_size': 13}, {}, ()) == []


def test_facades_resolve_to_module_functions_of_the_same_category():
    for name, category in registry.CATEGORY.items():
        if name.startswith('sctidy_object.'):
            delegate = _delegate('sctidy.core.tidy_object', name)
            assert delegate is not None and '.' not in delegate, name
            assert registry.CATEGORY.get(delegate) == category, (name, delegate)
    assert _delegate('sctidy.core.tidy_object', 'sctidy_object.find_all_markers') == 'find_all_markers'
    # set_idents forwards to the free function (batch 2a); methods without a
    # module-function import still resolve to None.
    assert _delegate('sctidy.core.tidy_object', 'sctidy_object.set_idents') == 'set_idents'
    assert _delegate('sctidy.core.tidy_object', 'sctidy_object.set_default_source') is None


# ---------------------------------------------------------------- batch H1 (2026-11-30)
# Flavour-dependent implementation attribution, literal formatting, references.

SEURAT_DOIS = ('doi:10.1038/s41587-023-01767-y',)  # one Seurat edition (Hao et al., 2024)
VERSIONS = {'sctidy': '0.1.0', 'anndata': '0.12.0', 'scanpy': '9.9', 'scikit-misc': '7.7'}


def _one(function, params, defaults=None, versions=VERSIONS):
    entry = {'function': function, 'params': params, 'defaults': defaults or {},
             'versions': dict(versions)}
    body, refs = registry.compose([entry]).split('\nReferences\n')
    return body.split('\n\n')[1].strip(), refs


def _cites_seurat(refs):
    return all(doi in refs for doi in SEURAT_DOIS)


@pytest.mark.parametrize('function, opening, port', [
    ('normalize_log1p', registry.TEMPLATES['normalisation'][0],
     'with a native port of Seurat 6.0.1 LogNormalize'),
    ('sctidy_object.normalize_log1p', registry.TEMPLATES['normalisation'][0],
     'with a native port of Seurat 6.0.1 LogNormalize'),
    ('scale_data', registry.TEMPLATES['scaling'][0],
     'with a native port of Seurat 6.0.1 ScaleData'),
    ('sctidy_object.scale_data', registry.TEMPLATES['scaling'][0],
     'with a native port of Seurat 6.0.1 ScaleData'),
])
def test_seurat_flavour_names_the_seurat_port_not_scanpy(function, opening, port):
    seurat, refs = _one(function, {'route': 'seurat'})
    assert seurat.startswith(f'{opening} {port} (scTidy ')
    assert 'Scanpy' not in seurat and _cites_seurat(refs)
    # Scanpy flavour, explicit or recorded default: sentence unchanged, no citation.
    for params, defaults in (({'route': 'scanpy'}, {}), ({}, {'route': 'scanpy'}), ({}, {})):
        scanpy_text, scanpy_refs = _one(function, params, defaults)
        assert scanpy_text.startswith(f'{opening} (scTidy ') and '; Scanpy 9.9)' in scanpy_text
        assert 'Seurat' not in scanpy_text and 'doi' not in scanpy_refs


def test_hvg_names_scanpy_and_scikit_misc_for_seurat_vst_and_the_consensus_port():
    opening = registry.TEMPLATES['hvg'][0]
    stuart = registry.REFERENCES['seurat_stuart2019'][0] + '.'
    v3, refs = _one('select_highly_variable', {'route': 'seurat', 'n_top_genes': 20})
    assert v3.startswith(f'{opening} with the Seurat vst method '
                         '(scTidy select_highly_variable; Scanpy 9.9, scikit-misc 7.7) ')
    assert v3.endswith(' [1, 2].')
    # Scanpy's seurat_v3 flavour implements Seurat v3 vst: it cites the vst publication
    # (Stuart et al. 2019) and Scanpy, not the Seurat edition of the ported functions.
    assert f'[1] {stuart}' in refs
    assert '[2] ' + registry.REFERENCES['scanpy_wolf2018'][0] + '.' in refs
    assert not _cites_seurat(refs)
    dispersion, refs = _one('select_highly_variable', {'route': 'scanpy', 'n_top_genes': 20})
    assert dispersion.startswith(f'{opening} (scTidy select_highly_variable; Scanpy 9.9) ')
    assert 'scikit-misc' not in dispersion  # recorded for both flavours, used by seurat_v3 only
    assert registry.REFERENCES['scanpy_wolf2018'][0] + '.' in refs and stuart not in refs
    consensus, refs = _one('sctidy_object.select_highly_variable',
                           {'route': 'seurat', 'n_top_genes': 20, 'batch_column': 'b',
                            'batch_combine': 'seurat'})
    assert consensus.startswith(registry.HVG_SEURAT_CONSENSUS[0] + ' (scTidy ')
    assert 'Seurat 6.0.1 FindVariableFeatures split-layer consensus' in consensus
    assert 'Scanpy 9.9, scikit-misc 7.7' in consensus and _cites_seurat(refs) and stuart in refs



def test_pca_and_neighbours_always_name_scanpy():
    pca, refs = _one('run_pca', {'n_comps': 5})
    assert pca == ('Principal component analysis was performed (scTidy run_pca; Scanpy 9.9) '
                   'with n_comps=5 [1].')
    assert registry.REFERENCES['scanpy_wolf2018'][0] + '.' in refs
    knn, _ = _one('build_neighbors', {'route': 'scanpy', 'reduction': 'pca'})
    assert knn.startswith(registry.TEMPLATES['neighbours'][0] + ' (scTidy build_neighbors; Scanpy 9.9)')


def test_marker_method_selects_seurat_port_or_scanpy():
    seurat, refs = _one('sctidy_object.find_all_markers', {'route': 'seurat'})
    assert 'port of Seurat FindAllMarkers' in seurat and 'Scanpy' not in seurat and _cites_seurat(refs)
    scanpy_text, refs = _one('find_all_markers', {'route': 'scanpy'})
    assert 'Scanpy rank_genes_groups' in scanpy_text and '; Scanpy 9.9)' in scanpy_text
    assert 'doi' not in refs


def test_harmony_backend_and_cluster_method_select_the_opening():
    native, _ = _one('run_harmony', {'batch_column': 'b', 'backend': 'harmony_r'})
    assert native.startswith(registry.HARMONY_R[0] + ' (scTidy run_harmony)')
    assert 'harmonypy' not in native and "backend='harmony_r'" in native
    vendored, _ = _one('sctidy_object.run_harmony', {'batch_column': 'b'}, {'backend': 'harmonypy'})
    assert vendored.startswith(registry.TEMPLATES['harmony'][0])
    louvain, _ = _one('find_clusters', {'route': 'scanpy', 'resolutions': [0.5],
                                         'cluster_method': 'louvain'})
    assert louvain.startswith(registry.TEMPLATES['louvain'][0]) and 'Leiden' not in louvain
    leiden, _ = _one('find_clusters', {'route': 'scanpy', 'resolutions': [0.5]},
                     {'cluster_method': 'leiden'})
    assert leiden.startswith(registry.TEMPLATES['leiden'][0] + ' (scTidy find_clusters; Scanpy 9.9)')
    seurat, refs = _one('sctidy_object.find_clusters', {'route': 'seurat', 'resolutions': [0.8]},
                        {'cluster_method': 'louvain'})
    assert seurat.startswith(registry.TEMPLATES['snn_clusters'][0]) and _cites_seurat(refs)
    seurat_leiden, _ = _one('find_clusters', {'route': 'seurat', 'cluster_method': 'leiden'})
    assert seurat_leiden.startswith(registry.SNN_CLUSTERS_LEIDEN_IGRAPH[0])
    leidenbase, _ = _one('find_clusters', {'route': 'seurat', 'cluster_method': 'leiden',
                                           'leiden_method': 'leidenbase'})
    assert leidenbase.startswith(registry.SNN_CLUSTERS_LEIDEN[0])
    snn, refs = _one('build_neighbors', {'route': 'seurat', 'reduction': 'pca'})
    assert snn.startswith(registry.TEMPLATES['snn'][0]) and _cites_seurat(refs)


def test_recorded_seurat_flavour_calls_render_the_port_and_keep_stored_values():
    import scanpy
    obj = sctidy_object(_adata()).normalize_log1p(source='layer:counts', route='seurat')
    scaled = sctidy_object(scale_data_call(obj.adata))
    history = get_history(scaled)
    assert history['defaults'].iloc[0]['target_sum'] == 10000.0  # stored value unchanged
    assert isinstance(history['defaults'].iloc[0]['target_sum'], float)
    assert history['versions'].iloc[0]['scanpy'] == scanpy.__version__  # recorded, not stated
    text = methods_text(scaled)
    body, refs = text.split('\nReferences\n')
    assert 'Scanpy' not in body
    # An explicit route argument is stated; only route arguments left None follow the workflow.
    assert ('log1p-transformed with a native port of Seurat 6.0.1 LogNormalize '
            "(scTidy normalize_log1p) with target_sum=10000 and route='seurat' [1].") in body
    assert ('scaled per gene with a native port of Seurat 6.0.1 ScaleData (scTidy scale_data) '
            "with zero_center=True, max_value=10, vars_to_regress=['pct'] and route='seurat' [1].") in body
    assert _cites_seurat(refs)


def scale_data_call(adata):
    from sctidy.pp.scanpy_workflow import scale_data
    adata.obs['pct'] = np.linspace(0.0, 1.0, adata.n_obs)
    return scale_data(adata, source='layer:lognorm', route='seurat', max_value=10,
                      vars_to_regress=['pct'], allow_dense=True)


@pytest.mark.parametrize('value, text', [
    (True, 'True'), (False, 'False'), (None, 'None'), ('x', "'x'"), (['pct_mt'], "['pct_mt']"),
    (0.06666666666666667, '0.0666667'), (10000.0, '10000'), (0.5, '0.5'), (1e-05, '1e-05'),
    (123456789, '123456789'), (2 ** 40, '1099511627776'), (-3, '-3'), (1234567.0, '1.23457e+06'),
    ([0.1, True, None, 'a'], "[0.1, True, None, 'a']"),
    ({'b': 1.5, 'a': [False]}, "{'a': [False], 'b': 1.5}"),
])
def test_parameter_values_render_as_python_literals(value, text):
    assert registry._value(value) == text


def test_rendered_parameters_use_one_literal_style():
    body, _ = _one('scale_data', {'route': 'seurat', 'vars_to_regress': ['pct_mt'], 'max_value': 10},
                   {'zero_center': True})
    assert "zero_center=True, max_value=10, vars_to_regress=['pct_mt'] and route='seurat'" in body
    body, _ = _one('build_neighbors', {'route': 'seurat', 'dims': 30},
                   {'prune_snn': 0.06666666666666667, 'n_neighbors': 20})
    assert 'dims=30, n_neighbors=20, prune_snn=0.0666667' in body
    # Route defaults recorded as None are stated with the value that ran.
    body, _ = _one('build_neighbors', {'route': 'seurat', 'dims': 30, 'n_neighbors': 20},
                   {'prune_snn': None, 'random_seed': None})
    assert "dims=30, n_neighbors=20, prune_snn=0.0666667, nn_method='annoy' and route='seurat'" in body
    body, _ = _one('find_clusters', {'route': 'seurat', 'resolutions': [0.5], 'random_seed': 1},
                   {'cluster_method': None})
    assert "cluster_method='louvain', resolutions=[0.5], random_seed=1 and route='seurat'" in body
    body, _ = _one('find_clusters', {'route': 'scanpy'}, {'cluster_method': None, 'resolutions': None})
    assert "cluster_method='leiden', resolutions=1" in body
    body, _ = _one('build_neighbors', {'route': 'scanpy', 'reduction': 'pca'},
                   {'n_neighbors': None, 'random_seed': None})
    assert "reduction='pca', n_neighbors=15, random_seed=0 and route='scanpy'" in body
    for token in ('true', 'false', 'null', '"'):
        assert token not in body


def test_route_defaults_match_the_functions():
    from sctidy.pp import dimensionality
    from sctidy.clustering import graph_clusters
    defaults = registry.ROUTE_DEFAULTS
    for category, route in (('neighbours', 'scanpy'), ('snn', 'seurat')):
        assert defaults[category]['n_neighbors'] == dimensionality._NEIGHBOR_DEFAULTS[route][0]
    method, _, resolution = graph_clusters._CLUSTER_DEFAULTS['scanpy']
    assert (defaults['leiden']['cluster_method'], defaults['leiden']['resolutions']) == (method, resolution)
    # Seurat route: the resolution is fixed; cluster_method comes from the workflow and is recorded
    # since 0.5.0, so a recorded None is from an older release, where it meant Louvain.
    assert graph_clusters._CLUSTER_DEFAULTS['seurat'][2] == defaults['snn_clusters']['resolutions']
    assert graph_clusters._CLUSTER_DEFAULTS['seurat'][0] is None
    assert defaults['snn_clusters']['cluster_method'] == 'louvain'


def test_scdblfinder_and_seurat_reference_strings():
    assert registry.REFERENCES['scdblfinder'][0] == (
        'Germain P-L, Lun A, Garcia Meixide C, et al. Doublet identification in single-cell '
        'sequencing data using scDblFinder. F1000Research 10:979 (2022). '
        'doi:10.12688/f1000research.73600.2')
    assert registry.REFERENCES['seurat_hao2024'][0] == (
        'Hao Y, Stuart T, Kowalski MH, et al. Dictionary learning for integrative, multimodal '
        'and scalable single-cell analysis. Nat Biotechnol 42, 293-304 (2024). '
        'doi:10.1038/s41587-023-01767-y')
    assert registry.SEURAT == ('seurat_hao2024',)  # one Seurat edition in the generated text
    text = registry.compose([{'function': 'run_scdblfinder', 'params': {}, 'versions': {}},
                             {'function': 'find_clusters', 'params': {'route': 'seurat'},
                              'versions': {}}])
    refs = text.split('\nReferences\n')[1]
    assert '[1] ' + registry.REFERENCES['scdblfinder'][0] + '.' in refs
    assert '[2] ' + registry.REFERENCES['seurat_hao2024'][0] + '.' in refs
    assert 'PMC9204188' not in refs and '10.1101/2020.10.12.335331' not in refs


# ---------------------------------------------------------------- batch H1b (2026-11-30)

FULL_REFERENCES = {
    'seurat_stuart2019': 'Stuart T, Butler A, Hoffman P, et al. Comprehensive integration of single-cell '
                         'data. Cell 177:1888-1902.e21 (2019). doi:10.1016/j.cell.2019.05.031',
    'harmony_korsunsky2019': 'Korsunsky I, Millard N, Fan J, et al. Fast, sensitive and accurate '
                             'integration of single-cell data with Harmony. Nat Methods 16:1289-1296 '
                             '(2019). doi:10.1038/s41592-019-0619-0',
    # batch H1c: formerly abridged entries
    'nichenet': 'Browaeys R, Saelens W, Saeys Y. NicheNet: modeling intercellular communication by '
                'linking ligands to target genes. Nat Methods 17:159-162 (2020). '
                'doi:10.1038/s41592-019-0667-5',
    'mnn': 'Haghverdi L, Lun ATL, Morgan MD, et al. Batch effects in single-cell RNA-sequencing data '
           'are corrected by matching mutual nearest neighbors. Nat Biotechnol 36:421-427 (2018). '
           'doi:10.1038/nbt.4091',
    'tmm': 'Robinson MD, Oshlack A. A scaling normalization method for differential expression '
           'analysis of RNA-seq data. Genome Biol 11:R25 (2010). doi:10.1186/gb-2010-11-3-r25',
    'ddrtree': 'Mao Q, Wang L, Goodison S, et al. Dimensionality reduction via graph structure '
               'learning. Proceedings of the 21st ACM SIGKDD International Conference on Knowledge '
               'Discovery and Data Mining, 765-774 (2015). doi:10.1145/2783258.2783309',
    'destiny': 'Angerer P, Haghverdi L, B\u00fcttner M, et al. destiny: diffusion maps for large-scale '
               'single-cell data in R. Bioinformatics 32:1241-1243 (2016). '
               'doi:10.1093/bioinformatics/btv715',
}


@pytest.mark.parametrize('key', sorted(FULL_REFERENCES))
def test_full_reference_strings(key):
    assert registry.REFERENCES[key][0] == FULL_REFERENCES[key]


def test_seurat_steps_print_the_full_seurat_references():
    _, refs = _one('find_clusters', {'route': 'seurat'})
    for i, key in enumerate(registry.SEURAT, 1):
        assert f'[{i}] {registry.REFERENCES[key][0]}.' in refs


@pytest.mark.parametrize('function, params', [
    ('run_harmony', {'batch_column': 'b'}),
    ('run_harmony', {'batch_column': 'b', 'backend': 'harmonypy'}),
    ('run_harmony', {'batch_column': 'b', 'backend': 'harmony_r'}),
    ('sctidy_object.run_harmony', {'batch_column': 'b', 'backend': 'harmony_r'}),
])
def test_harmony_steps_cite_korsunsky_2019_for_both_backends(function, params):
    text, refs = _one(function, params)
    assert text.endswith(' [1].')
    assert refs.strip() == f"[1] {FULL_REFERENCES['harmony_korsunsky2019']}."


# ---------------------------------------------------------------- 2026-12-08: per-sample steps
def test_identical_per_sample_steps_are_described_once():
    entry = {'function': 'run_scdblfinder', 'versions': {}, 'params': {'library_column': 'sample_id'},
             'defaults': {'n_features': 1352, 'random_seed': 42}}
    removal = {'function': 'remove_doublets', 'versions': {}, 'params': {'method': 'scdblfinder'}}
    text = registry.compose([entry, removal] * 3)
    assert text.count('Doublets were scored per capture library') == 1
    assert text.count('Predicted doublets were removed') == 1
    other = {**entry, 'params': {'library_column': 'sample_id', 'n_features': 500}}
    assert registry.compose([entry, other]).count('Doublets were scored') == 2


def test_remove_ambient_rna_cites_soupx_and_omits_raw_and_sample_dicts():
    params = {'data': {'A': '<sctidy_object 5×4>', 'B': '<sctidy_object 6×4>'},
              'raw': 'data/{sample}/outs/raw_feature_bc_matrix'}
    text, refs = _one('remove_ambient_rna', params)
    assert text.startswith('Ambient RNA was removed per sample with an independent implementation '
                           'of the SoupX method')
    assert 'raw=' not in text and 'data ' not in text and 'values)' not in text
    assert text.endswith(' [1].') and refs.strip() == f"[1] {registry.REFERENCES['soupx'][0]}."
    fixed, _ = _one('remove_ambient_rna', {**params, 'contamination': 0.1})
    assert 'for the given contamination fraction' in fixed and 'contamination=0.1' in fixed


def test_remove_ambient_rna_decontx_cites_decontx_without_soupx_settings():
    defaults = {'method': 'soupx', 'soup_range': (0, 100), 'contamination': None,
                'round_to_int': True, 'random_seed': 42}
    text, refs = _one('remove_ambient_rna', {'method': 'decontx'}, defaults)
    assert text.startswith('Ambient RNA was removed per sample with DecontX (vendored '
                           'decontX-python 0.3.0')
    assert "method='decontx'" in text and 'soup_range' not in text and 'SoupX' not in text
    assert refs.strip() == f"[1] {registry.REFERENCES['decontx_yang2020'][0]}."


def test_load_samples_states_the_effective_seurat_filters():
    defaults = {'matrix': 'filtered', 'min_cells': None, 'min_features': None, 'species': 'human'}
    entry = {'function': 'load_samples', 'versions': {}, 'defaults': defaults,
             'params': {'sample_paths': {'A': 'data/A'}, 'platform': '10x_chromium'}}
    text = registry.compose([entry])
    assert 'read as Seurat Read10X does and filtered as CreateSeuratObject does' in text
    assert "platform='10x_chromium', matrix='filtered', min_cells=3, min_features=200" in text
    assert 'sample_paths' not in text
    raw = registry.compose([{**entry, 'params': {**entry['params'], 'matrix': 'raw'}}])
    assert 'min_cells=0, min_features=0' in raw
    spatial = registry.compose([{**entry, 'params': {'platform': 'visium'}}])
    assert 'reader of its platform' in spatial and 'min_cells=3' not in spatial
