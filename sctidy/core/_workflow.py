"""Workflow profiles: route defaults chosen once per object (private).

A profile is stored in ``uns['sctidy']['defaults']['workflow']`` by
``sc_workflow.set_workflow``; routed functions resolve their route arguments that
were left ``None`` from it. An argument passed explicitly always wins; an object
without a profile uses ``'sctidy'``.

* ``'sctidy'``: Seurat route; ``find_clusters`` runs Seurat Leiden on the weighted
  SNN graph (``cluster_method='leiden'``, ``leiden_method='igraph'``).
* ``'seurat_default'``: Seurat route with Seurat's own defaults (Louvain,
  algorithm 1; Leiden, if requested, with ``leiden_method='leidenbase'``).
* ``'scanpy_default'``: Scanpy route (``route='scanpy'``;
  clustering with igraph Leiden).

The resolved values and the profile name are written to the call's history
``defaults`` (``history._record`` calls :func:`recorded`), so Methods text
states what ran.

The readers (``read_sc_object``/``read_sc_objects``) set a profile for objects
that carry processing results (:func:`infer_workflow`).
"""
import json
import re
from collections.abc import Mapping

import pandas as pd

WORKFLOWS = {
    'sctidy': dict(route='seurat', cluster_method='leiden', leiden_method='igraph'),
    'seurat_default': dict(route='seurat', cluster_method='louvain', leiden_method='leidenbase'),
    'scanpy_default': dict(route='scanpy', cluster_method='leiden', leiden_method=None),
}
DEFAULT_WORKFLOW = 'sctidy'

#: Functions whose ``route`` argument ('seurat' or 'scanpy') follows the profile when None.
ROUTED = frozenset({
    'normalize_log1p', 'select_highly_variable', 'scale_data', 'run_samples_integration',
    'build_neighbors', 'find_clusters', 'find_all_markers', 'run_samples_clustering',
    'find_subclusters', 'run_pca', 'rerun_subclustering',
})
#: Route -> ``regress_variables`` of ``run_samples_integration`` left None.
INTEGRATION_REGRESSION = {'seurat': ('pct_mt',), 'scanpy': ()}
#: Functions whose Seurat-route clustering defaults come from the profile.
CLUSTERING = ('find_clusters', 'run_samples_clustering', 'find_subclusters', 'rerun_subclustering')


def _adata(data):
    adata = getattr(data, 'adata', data)
    return adata if hasattr(adata, 'uns') else None


def check_workflow(workflow):
    if not isinstance(workflow, str) or workflow not in WORKFLOWS:
        raise ValueError(f'workflow must be one of {list(WORKFLOWS)}, not {workflow!r}')
    return workflow


def stored_workflow(data):
    """Profile stored on ``data`` (AnnData or sctidy_object), or None.

    For a mapping of samples: the profile its samples share (a sample without one
    counts as ``'sctidy'``), None when no sample stores one; mixed profiles raise.
    """
    if isinstance(data, Mapping) and _adata(data) is None:
        return _shared_workflow(data)
    adata = _adata(data)
    if adata is None:
        return None
    root = adata.uns.get('sctidy')
    defaults = root.get('defaults') if isinstance(root, Mapping) else None
    value = defaults.get('workflow') if isinstance(defaults, Mapping) else None
    return None if value is None else check_workflow(value)


def _shared_workflow(samples):
    stored = {name: stored_workflow(value) for name, value in samples.items()}
    if all(value is None for value in stored.values()):
        return None
    active = {name: DEFAULT_WORKFLOW if value is None else value for name, value in stored.items()}
    if len(set(active.values())) > 1:
        raise ValueError(f'samples use different workflows ({active}); '
                         'call set_workflow on the sample mapping first')
    return next(iter(active.values()))


def workflow_of(data):
    """Active profile of ``data``: the stored one, else ``'sctidy'``."""
    stored = stored_workflow(data)
    return DEFAULT_WORKFLOW if stored is None else stored


def route(data, value):
    """Route argument: ``value`` if given (the caller validates it), else the profile's route."""
    return WORKFLOWS[workflow_of(data)]['route'] if value is None else value


def seurat_clustering(data, cluster_method, leiden_method):
    """(cluster_method, leiden_method) of the Seurat route for ``data``'s profile.

    A Scanpy profile running the Seurat route (route passed explicitly) uses the
    ``'sctidy'`` profile's choice. ``leiden_method`` stays None unless the method
    is Leiden.
    """
    profile = WORKFLOWS[workflow_of(data)]
    if profile['route'] != 'seurat':
        profile = WORKFLOWS[DEFAULT_WORKFLOW]
    cluster_method = profile['cluster_method'] if cluster_method is None else cluster_method
    if cluster_method == 'leiden' and leiden_method is None:
        leiden_method = profile['leiden_method']
    return cluster_method, leiden_method


def recorded(function, data, arguments):
    """History defaults filled by the profile for a call of ``function`` (name without facade).

    ``arguments`` are the bound call arguments. Returns ``{}`` when the call
    passed every route argument itself, else the resolved values plus
    ``workflow``.
    """
    function = function.removeprefix('sctidy_object.')
    if function not in ROUTED:
        return {}
    try:
        workflow = workflow_of(data)
    except ValueError:
        return {}
    filled = {}
    value = arguments.get('route')
    resolved = WORKFLOWS[workflow]['route'] if value is None else value
    if value is None:
        filled['route'] = resolved
    if function in CLUSTERING and resolved == 'seurat':
        given_method, given_leiden = arguments.get('cluster_method'), arguments.get('leiden_method')
        cluster_method, leiden_method = seurat_clustering(data, given_method, given_leiden)
        if given_method is None:
            filled['cluster_method'] = cluster_method
        if given_leiden is None and leiden_method is not None:
            filled['leiden_method'] = leiden_method
    if function in ('run_samples_integration', 'rerun_subclustering') \
            and arguments.get('regress_variables') is None:
        filled['regress_variables'] = list(INTEGRATION_REGRESSION.get(resolved, ()))
    if function == 'select_highly_variable' and arguments.get('batch_combine') is None \
            and arguments.get('batch_column') is not None:
        filled['batch_combine'] = resolved
    return {**filled, 'workflow': workflow} if filled else {}


# --- Profile of a freshly read object -------------------------------------------------------------

#: Seurat clustering columns as Seurat writes them (``RNA_snn_res.0.8``; ``.`` -> ``_`` kept).
_SEURAT_CLUSTER_COLUMN = re.compile(r'_snn_res[._][0-9]')
#: Seurat command-log entries (``obj@commands`` names before the first ``.``) that process data.
_SEURAT_COMMANDS = frozenset({
    'NormalizeData', 'SCTransform', 'FindVariableFeatures', 'ScaleData', 'RunPCA', 'RunHarmony',
    'IntegrateLayers', 'FindIntegrationAnchors', 'IntegrateData', 'FindNeighbors', 'FindClusters',
    'RunUMAP', 'RunTSNE'})


def _first(value):
    while isinstance(value, (list, tuple)) and value:
        value = value[0]
    return None if isinstance(value, (list, tuple)) else value


def seurat_findclusters_params(commands):
    """Parameters (parsed JSON) of the logged ``FindClusters``, or None.

    ``commands`` is the imported Seurat command log
    (``uns['sctidy']['import']['commands']``). Seurat keeps one entry per command
    name, so this is the last ``FindClusters`` call only.
    """
    if not isinstance(commands, pd.DataFrame) or 'name' not in commands or commands.empty:
        return None
    rows = commands[commands['name'].astype(str).str.split('.').str[0] == 'FindClusters']
    if rows.empty or 'params_json' not in rows:
        return None
    try:
        params = json.loads(str(rows['params_json'].iloc[-1]))
    except ValueError:
        return None
    return params if isinstance(params, Mapping) else None


def seurat_algorithm(params):
    """``FindClusters`` algorithm number of logged ``params`` (Seurat default 1), or None if unreadable."""
    algorithm = _first(params.get('algorithm'))
    try:
        return 1 if algorithm is None else int(algorithm)
    except (TypeError, ValueError):
        return None


def _seurat_findclusters(commands):
    """(algorithm, leiden_method) of the last logged ``FindClusters``, or None."""
    params = seurat_findclusters_params(commands)
    algorithm = None if params is None else seurat_algorithm(params)
    if algorithm is None:
        return None
    return algorithm, _first(params.get('leiden_method')) or 'leidenbase'


def _seurat_evidence(adata, root):
    found = []
    columns = [c for c in adata.obs.columns if isinstance(c, str) and _SEURAT_CLUSTER_COLUMN.search(c)]
    if columns:
        found.append('Seurat clustering columns (' + ', '.join(columns[:3])
                     + (', ...' if len(columns) > 3 else '') + ')')
    elif 'seurat_clusters' in adata.obs:
        found.append("obs['seurat_clusters']")
    records = root.get('cluster_columns') if isinstance(root.get('cluster_columns'), Mapping) else {}
    imported = [k for k, r in records.items() if isinstance(r, Mapping) and r.get('source') == 'seurat'
                and str(r.get('imported_from', '')).find('_snn_res') >= 0]
    if imported and not columns:
        found.append('imported Seurat clustering columns (' + ', '.join(imported[:3]) + ')')
    record = root.get('import') if isinstance(root.get('import'), Mapping) else {}
    graphs = record.get('graphs') if isinstance(record.get('graphs'), Mapping) else {}
    if graphs:
        found.append('Seurat graphs (' + ', '.join(list(graphs)[:3]) + ')')
    commands = record.get('commands')
    if isinstance(commands, pd.DataFrame) and 'name' in commands:
        logged = sorted({str(n).split('.')[0] for n in commands['name']} & _SEURAT_COMMANDS)
        if logged:
            found.append('Seurat command log (' + ', '.join(logged) + ')')
    return found, _seurat_findclusters(commands)


def _scanpy_evidence(adata):
    found = []
    uns = adata.uns

    def has_params(key):
        return isinstance(uns.get(key), Mapping) and 'params' in uns[key]

    if has_params('neighbors'):
        found.append("uns['neighbors']")
    clusters = [k for k in ('leiden', 'louvain') if k in adata.obs and has_params(k)]
    if clusters:
        found.append('Scanpy clustering (' + ', '.join(clusters) + ')')
    if has_params('rank_genes_groups'):
        found.append("uns['rank_genes_groups']")
    if isinstance(uns.get('log1p'), Mapping):
        found.append("uns['log1p']")
    if isinstance(uns.get('hvg'), Mapping) and 'flavor' in uns['hvg']:
        found.append("uns['hvg']")
    return found


def _sctidy_profile(root):
    """Profile for an object processed by scTidy before profiles existed, or None."""
    history = root.get('history')
    if not isinstance(history, Mapping):
        return None
    # Only routed processing steps reveal a route; reader or plotting steps do not.
    steps = {str(r.get('function', '')).split('.')[-1] for r in history.values() if isinstance(r, Mapping)}
    if not steps & ROUTED:
        return None
    records = root.get('cluster_columns') if isinstance(root.get('cluster_columns'), Mapping) else {}
    made = {r.get('source') for r in records.values() if isinstance(r, Mapping)
            and 'imported' not in str(r.get('implementation', ''))}
    return 'scanpy_default' if made == {'scanpy'} else DEFAULT_WORKFLOW


def infer_workflow(adata):
    """Profile for a freshly read AnnData from its processing results.

    Returns ``(workflow, source, evidence)``; ``workflow`` is None when nothing is
    set. ``source``: ``'stored'`` (a profile saved by scTidy, kept), ``'sctidy'``
    (scTidy history without a profile), ``'seurat'`` or ``'scanpy'`` (results of
    that toolkit), ``'conflict'`` (both), ``'invalid'`` (unknown stored name) or
    ``'none'`` (no processing results).
    """
    root = adata.uns.get('sctidy')
    root = root if isinstance(root, Mapping) else {}
    defaults = root.get('defaults') if isinstance(root.get('defaults'), Mapping) else {}
    stored = defaults.get('workflow')
    if stored is not None:
        if isinstance(stored, str) and stored in WORKFLOWS:
            return stored, 'stored', 'workflow saved with the object'
        return None, 'invalid', f'stored workflow {stored!r} is not one of {list(WORKFLOWS)}'
    profile = _sctidy_profile(root)
    if profile is not None:
        return profile, 'sctidy', 'scTidy analysis history'
    seurat, findclusters = _seurat_evidence(adata, root)
    scanpy = _scanpy_evidence(adata)
    if seurat and scanpy:
        return None, 'conflict', '; '.join(seurat + scanpy)
    if seurat:
        workflow = 'seurat_default'
        if findclusters is not None:
            algorithm, leiden_method = findclusters
            if algorithm == 4 and leiden_method == 'igraph':
                workflow = DEFAULT_WORKFLOW
            seurat.append(f'FindClusters algorithm {algorithm}'
                          + (f", leiden_method '{leiden_method}'" if algorithm == 4 else ''))
        return workflow, 'seurat', '; '.join(seurat)
    if scanpy:
        return 'scanpy_default', 'scanpy', '; '.join(scanpy)
    return None, 'none', 'no processing results found'
