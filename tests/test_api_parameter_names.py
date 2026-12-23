"""Bounded seven-parameter signature contract; no legacy keyword aliases."""
import ast
import importlib
import inspect

from tests import _package

import numpy as np
import pytest


CASES = [
    ('pp.scanpy_workflow', 'normalize_log1p', 'set_X', 'set_x', False,
     (None,), {'source': 'X'}),
    ('trajectory.monocle2_clustering', 'cluster_monocle2_cells', 'explicitCluster',
     'explicit_cluster', False, (), {}),
    ('trajectory._monocle3_mnn', 'reduced_mnn', 'X', 'x', inspect.Parameter.empty,
     (), {'batch': ['a']}),
    ('trajectory.ddrtree', 'ddrtree', 'lambda_', 'lambda_value', None, (None,), {}),
    ('regulon.elastic_net', 'select_pyscenic_elastic_net', 'Cs', 'cs',
     (.01, .1, 1., 10.), (None, None), {}),
    ('communication.cellchat', 'infer_cellchat_communication', 'Kh', 'kh', .5, (None,),
     {'source': 'X', 'groupby': 'group', 'species': 'human', 'resource': None}),
    ('trajectory.monocle2_trajectory', 'fit_monocle2_trajectory', 'lambda_', 'lambda_value',
     None, (None, None), {}),
]


@pytest.mark.parametrize('module,name,old,new,default,args,kwargs', CASES)
def test_canonical_signature_and_reject_legacy(module, name, old, new, default, args, kwargs):
    function = getattr(importlib.import_module('sctidy.' + module), name)
    signature = inspect.signature(function)
    assert old not in signature.parameters
    assert signature.parameters[new].default == default
    assert all(p.kind != inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())
    signature.bind(*args, **kwargs, **{new: default})
    # Supply all other required arguments, so TypeError proves old-keyword rejection.
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{old}'"):
        function(*args, **kwargs, **{old: default})


@pytest.mark.parametrize('module,alias,name', [
    ('trajectory.ddrtree', 'DDRTree', 'ddrtree'),
    ('regulon.elastic_net', 'SelectPyscenicElasticNet', 'select_pyscenic_elastic_net'),
    ('communication.cellchat', 'run_cellchat', 'infer_cellchat_communication'),
])
def test_removed_alias_absent(module, alias, name):
    loaded = importlib.import_module('sctidy.' + module)
    assert callable(getattr(loaded, name))
    assert not hasattr(loaded, alias)


def test_reduced_mnn_x_keyword_executes_without_mutation():
    from sctidy.trajectory._monocle3_mnn import reduced_mnn
    x = np.array([[0., 1.], [2., 3.]])
    before = x.copy()
    result = reduced_mnn(x=x, batch=['a', 'a'])
    np.testing.assert_array_equal(result['corrected'], before)
    np.testing.assert_array_equal(x, before)
    assert result['merges'] == []


@pytest.mark.parametrize('module,name', [
    ('annotation.annotated_heatmap', 'plot_annotated_heatmap'),
    ('core.single_cell', 'get_metadata'),
    ('core.single_cell', 'get_features'),
    ('core.single_cell', 'get_embedding'),
    ('core.single_cell', 'get_expression'),
    ('core.single_cell', 'fetch_data'),
    ('core.single_cell', 'subset_by_ids'),
    ('core.single_cell', 'set_metadata'),
    ('core.single_cell', 'map_annotations'),
    ('plotting.embedding_plotting', 'prepare_umap'),
    ('plotting.visualization', 'summarize_expression'),
    ('plotting.visualization', 'plot_embedding'),
    ('plotting.visualization', 'plot_feature'),
    ('spatial.sct', 'sctransform_glmgampoi'),
    ('spatial.sct', 'sctransform_v2'),
    ('spatial.sct', 'sctransform_glmgampoi_offset'),
    ('spatial.sct', 'sctransform_nb_offset'),
    ('spatial.sct', 'sctransform_nb'),
    ('spatial.sct', 'sctransform_nb_theta_given'),
    ('stats.differential_expression', 'run_pseudobulk_de'),
    ('stats.pseudobulk_design', 'run_pseudobulk_design_de'),
    ('stats.sample_analysis', 'summarize_composition'),
    ('stats.sample_analysis', 'aggregate_pseudobulk'),
    ('stats.sample_density', 'sketch_data'),
    ('stats.sample_density', 'sketch_data_by_group'),
    ('stats.sample_density', 'quick_cor_test'),
    ('stats.sample_density', 'run_pls'),
    ('stats.sample_density', 'find_sm_nn'),
    ('stats.sample_density', 'find_mm_nn'),
    ('stats.sample_density', 'generate_sample_object'),
    ('stats.sample_density', 'prepare_sample_object'),
    ('stats.sample_differential_abundance', 'run_sample_differential_abundance'),
    ('trajectory.differential_expression', 'run_trajectory_de'),
])
def test_first_object_parameter_is_data(module, name):
    function = getattr(importlib.import_module('sctidy.' + module), name)
    signature = inspect.signature(function)
    assert next(iter(signature.parameters)) == 'data'
    assert 'adata' not in signature.parameters
    signature.bind_partial(data=None)
    with pytest.raises(TypeError, match="unexpected keyword argument 'adata'"):
        function(adata=None)


# Naming batch 4 (2026-11-30): retired public parameter names, checked in public
# signatures. Record keys that mirrored them are checked separately (RETIRED_RECORD_KEYS).
RETIRED = {
    'seed_use', 'cores', 'threads', 'num_workers', 'pvalue_cutoff', 'qvalue_cutoff',
    'q_value_threshold', 'qvalue_threshold', 'qval_thresh', 'partition_qval', 'padj_cutoff',
    'p_val_adj_threshold', 'pvalue', 'fdr', 'max_fdr', 'rho_max_fdr', 'marker_fdr',
    'motif_similarity_fdr', 'npcs', 'nstart', 'ncells', 'ncenter', 'niters', 'n_iterations',
    'num_iter', 'maxiter', 'iter_max', 'nboot', 'nfolds', 'nclust', 'num_clusters',
    'harmony_nclust', 'ndist', 'nmads', 'num_paths', 'num_dim', 'iterations',
    'permutation_num', 'batch_key', 'capture_key', 'cluster_key', 'clusters_column',
    'condition_key', 'donor_key', 'label_key', 'library_key', 'pair_key', 'sample_key',
    'symbol_column', 'geneset',
    # naming batch 5
    'gene_set_direction', 'lfc_cutoff', 'fold_change_threshold', 'tune_thresh', 'min_size',
    'max_size', 'min_gs_size', 'max_gs_size', 'minimum_cells_per_group', 'normalization',
    'norm_method', 'top_n_genes', 'num', 'resolution_parameter', 'max_dense_gb',
    'max_dense_elements', 'final_min_log2fc', 'partition_q_value_cutoff',
    # CellChat selection thresholds (2026-12-01)
    'thresh_p', 'thresh_fc', 'thresh_pc',
    # naming batch 7 (2026-12-01): bulk sample column and abbreviated names
    'sample_id_column', 'batch_var', 'celltype', 'min_expr', 'pseudo_expr', 'relative_expr',
    'expr_matrix', 'thr_p',
    # synonym parameters unified (2026-12-17)
    'memory_budget_mb', 'max_working_bytes', 'variable_feature_count', 'n_variable_features',
    'variable_features_n', 'regress_variables', 'pseudo_expression', 'epochs',
}


def _public_signatures():
    import ast
    from pathlib import Path
    for path in _package.source_files(private=False):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and not node.name.startswith('_'):
                members = [(f'{node.name}.{item.name}', item) for item in node.body
                           if isinstance(item, ast.FunctionDef)
                           and (not item.name.startswith('_') or item.name == '__init__')]
            elif isinstance(node, ast.FunctionDef) and not node.name.startswith('_'):
                members = [(node.name, node)]
            else:
                continue
            for name, function in members:
                args = function.args
                names = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
                yield f'{_package.module_name(path)}.{name}', names


def test_no_retired_parameter_names_in_public_signatures():
    offenders = [(name, param) for name, params in _public_signatures()
                 for param in params if param in RETIRED]
    assert offenders == []


# Naming batch 5 output contract: R-mirror statistic columns are renamed in scTidy
# tables. These exact strings must not reappear as output column / record keys.
RETIRED_OUTPUT_NAMES = {'p_val', 'p_val_adj', 'p_adjust', 'pvalue', 'qvalue', 'pval', 'padj',
                        'padj_cutoff', 'p_val_adj_threshold', 'max_pval', 'minimump_p_val',
                        # naming batch 5, vendor-wrapper renames
                        'p_Traj', 'adj_pval', 'p_fdr', 'PValue', 'FDR', 'LogProb', 'pt_pvalue',
                        'p_enrichment', 'p_depletion', 'q_enrichment', 'q_depletion',
                        'p_two', 'p_mes_epi_greater', 'p_epi_mes_greater', 'p_cutoff',
                        'failed_qval', 'qval_source', 'qval', 'min_cell_q',
                        # naming batch 5, A-category effect columns (B/ES/NES stay legal:
                        # gseapy res2d input and pySCENIC cistarget fields keep them)
                        'logFC', 'AveExpr', 'FoldChange', 'baseMean', 'log2FoldChange', 'lfcSE',
                        'avg_log2FC', 'avg_logFC', 'enrichmentScore', 'RichFactor',
                        'FoldEnrichment', 'oddsRatio', 'zScore',
                        # naming batch 5, follow-up (scran stems are f-string built, checked
                        # in tests/annotation/test_score_markers_oracle.py)
                        'beta_Traj', 'Pathway', 'pvalue_cutoff', 'qvalue_cutoff', 'min_gs_size',
                        'max_gs_size', 'ligand_receptor_lfc_avg', 'p_val_ligand', 'p_adj_ligand',
                        'p_val_receptor', 'p_adj_receptor',
                        # worker counts are n_jobs in records too
                        'threads'}
# gsea_plotting keeps ``fdr`` and ``nes``.
# (module, literal) pairs allowed to keep a retired name:
# - sc_ambient_rna: cleanroom SoupX SPEC names used inside the port; renamed to
#   fdr/min_cell_fdr at the public return by _PUBLIC_COLUMNS (tests/qc/test_ambient_rna_auto.py).
# - fgsea_gsea: the clusterProfiler GSEA port builds its table under gseaResult names;
#   renamed at the public return by GSEA_PUBLIC_COLUMNS (tests/stats/test_cp_gsea_r_oracle.py).
RETIRED_NAME_EXCEPTIONS = {('qc/ambient_rna.py', 'qval'), ('qc/ambient_rna.py', 'min_cell_q'),
                           ('stats/fgsea_gsea.py', 'enrichmentScore')}
# - sc_nichenet: the nichenetr port computes under nichenetr names; renamed at the public
#   return by _PUBLIC_COLUMNS (tests/communication/test_sc_nichenet_r_oracle.py maps them back).
RETIRED_NAME_EXCEPTIONS |= {('communication/nichenet.py', name) for name in (
    'p_val_ligand', 'p_adj_ligand', 'p_val_receptor', 'p_adj_receptor', 'ligand_receptor_lfc_avg')}
# - fastq_resources: _RENAMED_PLAN_FIELDS lists the retired plan fields only to reject old plans
#   with a clear error (tests/fastq/test_fastq_resource_limits.py::test_renamed_plan_fields_give_clear_error).
RETIRED_NAME_EXCEPTIONS |= {('fastq/resources.py', 'cores'), ('fastq/resources.py', 'threads')}


def _string_columns_and_record_keys(path):
    """Yield (where, literal) for DataFrame columns and dict/update keys in a module."""
    import ast
    from pathlib import Path
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, str):
            yield path, node.value.value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == 'update':
            # Record keys passed as keywords, e.g. ``attrs.update(failed_fdr=...)``.
            for kw in node.keywords:
                if kw.arg is not None:
                    yield path, kw.arg
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in ('update', 'DataFrame') and node.args \
                and isinstance(node.args[0], ast.Dict):
            for key in node.args[0].keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    yield path, key.value
        elif isinstance(node, ast.Assign) and isinstance(node.value, (ast.List, ast.Tuple)):
            # Column-name list/tuple constants such as _FGSEA_COLUMNS.
            for item in node.value.elts:
                if isinstance(item, ast.Constant) and isinstance(item.value, str):
                    yield path, item.value


# Record-key renames (2026-12-01, user-approved): parameter/provenance record keys that
# mirrored a retired public parameter now use the public name. Backend-mirrored keys
# (CellChat nboot, seurat_umap seed_use, Scanpy uns['hvg'] batch_key, mfuzz maxiter,
# qc nmads, fastmnn ndist, singler tune_thresh, sctransform ncells, leiden n_iterations)
# are intentionally kept and therefore not listed.
RETIRED_RECORD_KEYS = {
    'ncenter', 'sample_key', 'condition_key', 'donor_key', 'label_key', 'pair_key',
    'capture_key', 'cluster_key', 'clusters_column', 'library_key', 'fold_change_threshold',
    'num_paths', 'num_dim', 'norm_method', 'qval_thresh', 'npcs', 'niters', 'nstart',
    'iter_max', 'nfolds', 'num_workers', 'max_fdr', 'minimum_cells_per_group',
    'lfc_cutoff', 'geneset', 'celltype_key', 'partition_qval',
    'thresh_p', 'thresh_fc', 'thresh_pc',
    'sample_id_column', 'batch_var', 'min_expr', 'pseudo_expr', 'relative_expr', 'expr_matrix',
    'thr_p',
    'num_clusters', 'num_iter', 'resolution_parameter',
}


def _record_keys(path):
    """Yield string keys of dict literals and keyword names of dict(...)/.update(...)."""
    import ast
    from pathlib import Path
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key in node.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    yield key.value
        elif isinstance(node, ast.Call) and (
                isinstance(node.func, ast.Name) and node.func.id == 'dict'
                or isinstance(node.func, ast.Attribute) and node.func.attr == 'update'):
            for kw in node.keywords:
                if kw.arg is not None:
                    yield kw.arg


def test_no_retired_record_keys():
    from pathlib import Path
    offenders = sorted({(_package.relpath(path), key) for path in _package.source_files(private=False)
                        for key in _record_keys(path) if key in RETIRED_RECORD_KEYS})
    assert offenders == []


def test_no_retired_statistic_names_in_outputs_or_records():
    from pathlib import Path
    # Modules that legitimately carry R text or vendor keys verbatim (private modules are
    # not scanned).
    skip = {'stats/differential_expression.py', 'communication/cellphonedb.py'}
    offenders = []
    for path in _package.source_files(private=False):
        if _package.relpath(path) in skip:
            continue
        for where, literal in _string_columns_and_record_keys(path):
            if (_package.relpath(where), literal) in RETIRED_NAME_EXCEPTIONS:
                continue
            if literal in RETIRED_OUTPUT_NAMES:
                offenders.append((_package.relpath(where), literal))
    assert offenders == []


def test_reexported_cellchat_selection_uses_project_names():
    # select_cellchat_resource lives in a private module but is a public entry via sc_cellchat.
    import inspect
    from sctidy.communication.cellchat import select_cellchat_resource
    params = set(inspect.signature(select_cellchat_resource).parameters)
    assert {'min_pct', 'log_fc_cutoff', 'p_value_cutoff'} <= params
    assert not params & RETIRED


# Methods whose signature differs from the same-named function on purpose.
METHOD_SIGNATURE_EXCEPTIONS = {
    ('sctidy_object', 'predict_cell_labels'): 'the object is the query; reference is the argument',
    ('sctidy_object', 'find_transfer_anchors'): 'the object is the query; reference is the argument',
    ('sctidy_object', 'learn_monocle3_graph'): 'reduction is required for object input',
    ('sctidy_object', 'plot_clustree_overlay'): 'prepare + plot; plot options via **plot_options',
    ('sctidy_object', 'methods_text'): 'describes the object; session=True is function-only',
    ('sctidy_object', 'get_embedding'):
        'the method accepts a registered reduction name or an obsm key; the function requires the key',
    **{('sctidy_object', name): 'prepare + plot: the prepare parameters and the plot options'
       for name in ('plot_umap', 'plot_dotplot', 'plot_sc_violin', 'plot_spatial',
                    'plot_cell_type_percentage', 'plot_clustree')},
}


def _constants(tree):
    """Module-level names bound to constant expressions (e.g. ``_R_QC_COLUMNS = (...)``)."""
    names = {'__builtins__': {}, 'float': float, 'np': np}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                names[node.targets[0].id] = eval(compile(ast.Expression(node.value), '<constant>', 'eval'),
                                                 dict(names))
            except Exception:
                pass
    return names


def _signature(node, constants):
    """{name: default text or None} for a FunctionDef (AST only; no imports)."""
    def text(value):
        try:                         # constant expressions such as ``1024 ** 3`` or module constants
            return repr(eval(compile(ast.Expression(value), '<default>', 'eval'), dict(constants)))
        except Exception:            # other names compare as source text
            return ast.unparse(value)
    args = node.args
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    names = {a.arg: (None if d is None else text(d)) for a, d in zip(positional, defaults)}
    names.update({a.arg: (None if d is None else text(d))
                  for a, d in zip(args.kwonlyargs, args.kw_defaults)})
    return names


def _forwarders():
    """(class, method node, module, function name) for methods that import a same-named function."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / 'sctidy'
    for module, cls in (('core/tidy_object', 'sctidy_object'), ('core/tidy_dict', 'sctidy_dict')):
        tree = ast.parse((root / f'{module}.py').read_text(encoding='utf-8'))
        constants = _constants(tree)
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        for method in klass.body:
            if not isinstance(method, ast.FunctionDef) or method.name.startswith('_'):
                continue
            for node in ast.walk(method):
                if (isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('sctidy.')
                        and any(a.name == method.name and a.asname is None for a in node.names)):
                    yield cls, method, constants, node.module, root


def test_methods_match_their_functions():
    # A method that forwards to the same-named function takes its parameters and defaults
    # (the data argument is the object itself; ``inplace`` may be added).
    drift, seen = [], set()
    for cls, method, constants, module, root in _forwarders():
        path = root.joinpath(*module.split('.')[1:]).with_suffix('.py')
        if not path.exists():
            path = root.joinpath(*module.split('.')[1:], '__init__.py')
        tree = ast.parse(path.read_text(encoding='utf-8'))
        function = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == method.name), None)
        if function is None:            # re-exported from another module
            continue
        mine, theirs = _signature(method, constants), _signature(function, _constants(tree))
        mine.pop(next(iter(mine))), theirs.pop(next(iter(theirs)))     # self / data
        mine.pop('inplace', None), theirs.pop('inplace', None)
        if mine != theirs:
            seen.add((cls, method.name))
            if (cls, method.name) not in METHOD_SIGNATURE_EXCEPTIONS:
                drift.append(f'{cls}.{method.name}: {sorted(set(mine.items()) ^ set(theirs.items()))}')
    assert not drift, drift
    assert seen == set(METHOD_SIGNATURE_EXCEPTIONS), 'stale exception entries'


def test_direct_method_calls_forward_every_named_option():
    from scripts import forwarder_sync
    assert forwarder_sync.main() == 0


def test_forwarder_patch_preserves_method_contract(tmp_path):
    from scripts.forwarder_sync import generate
    (tmp_path / 'sctidy').mkdir()
    (tmp_path / 'sctidy' / 'example.py').write_text(
        'def run(data, *, x, y, added=3): pass\n')
    source = '''class Example:
    @decorator
    def run(self, *, x, y) -> 'Example':
        """Preserve this."""
        from sctidy.example import run
        return run(self, x=y, y=x)

    def custom(self):
        return self.data
'''
    updated, checked = generate(source, 'Example', tmp_path)
    assert checked == ['run']
    assert "@decorator\n    def run(self, *, x, y, added=3) -> 'Example':" in updated
    assert '"""Preserve this."""' in updated and 'return self.data' in updated
    call = ast.parse(updated).body[0].body[0].body[-1].value
    assert ast.unparse(call) == 'run(self, x=x, y=y, added=added)'
    assert generate(updated, 'Example', tmp_path) == (updated, checked)
