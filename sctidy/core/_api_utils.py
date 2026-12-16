"""Internal helpers for a transitional, inspectable scientific Python API."""
from functools import wraps

from sctidy._utils.typing import Function


def reduction_names(adata):
    """User-facing reduction name -> obsm key.

    Storage stays ``obsm['X_<name>']``; the user-facing name is ``<name>`` in
    lowercase ('umap', 'pca', 'harmony'). Registered ``uns['sctidy']
    ['reductions']`` entries take precedence. Other obsm keys (e.g. 'spatial')
    are exposed under their lowercased key.
    """
    names = {}
    for key in adata.obsm.keys():
        if not isinstance(key, str):
            continue
        name = key[2:] if key.startswith('X_') and len(key) > 2 else key
        names.setdefault(name.lower(), set()).add(key)
    record = adata.uns.get('sctidy', {}) if hasattr(adata, 'uns') else {}
    registered = record.get('reductions', {}) if isinstance(record, dict) else {}
    for name, entry in (registered.items() if isinstance(registered, dict) else ()):
        key = entry.get('key') if isinstance(entry, dict) else entry
        if not isinstance(name, str) or not isinstance(key, str):
            continue
        physical = key if key in adata.obsm else (f'X_{key}' if f'X_{key}' in adata.obsm else None)
        if physical is not None:
            names[name.lower()] = {physical}
    return names


def resolve_reduction(adata, reduction, *, param='reduction'):
    """Return the obsm key for a user-facing reduction name such as 'umap'.

    Storage keys ('X_umap') and non-lowercase names ('UMAP') are rejected with
    the name to use instead.
    """
    if not isinstance(reduction, str) or not reduction.strip():
        raise TypeError(f'{param} must be a nonempty reduction name such as {"umap"!r}')
    if reduction.startswith('X_') and len(reduction) > 2:
        raise ValueError(f'use {param}={reduction[2:].lower()!r}, not the storage key '
                         f'{reduction!r} (obsm keys are X_<reduction>)')
    if reduction != reduction.lower():
        raise ValueError(f'use {param}={reduction.lower()!r}; reduction names are lowercase')
    names = reduction_names(adata)
    keys = names.get(reduction)
    if not keys:
        raise KeyError(f'unknown {param} {reduction!r}; available: {sorted(names)}')
    if len(keys) > 1:
        raise ValueError(f'{param}={reduction!r} matches several obsm keys {sorted(keys)}; '
                         "register the intended one in uns['sctidy']['reductions']")
    return next(iter(keys))


def data_type_of(data):
    """'bulk' or 'single_cell' from ``uns['sctidy']['data_type']`` (default single_cell)."""
    adata = getattr(data, '_adata', data)
    uns = getattr(adata, 'uns', None)
    record = uns.get('sctidy') if uns is not None else None
    value = record.get('data_type') if isinstance(record, dict) else None
    return value or 'single_cell'


def require_single_cell(data, function):
    """Reject bulk (samples x genes) objects in single-cell-only functions."""
    if data_type_of(data) == 'bulk':
        raise ValueError(
            f'{function}() is a single-cell method and received a bulk object '
            "(uns['sctidy']['data_type'] == 'bulk'); bulk samples are not cells. "
            'Use the bulk functions (e.g. run_bulk_limma) or the tidy verbs instead.')


def single_cell_only(function: Function) -> Function:
    """Decorator: the first argument (or ``adata=``/``data=``) must not be bulk."""
    @wraps(function)
    def wrapper(*args, **kwargs):
        data = args[0] if args else kwargs.get('adata', kwargs.get('data'))
        if data is not None:
            require_single_cell(data, function.__name__)
        return function(*args, **kwargs)
    return wrapper


# Spatial readers set obs['observation_unit']; spots and bins hold several cells.
NON_CELL_UNITS = ('spot', 'square_bin')


def require_cells(data, function):
    """Reject spatial spots/bins in methods that model single cells (doublets, ambient RNA)."""
    adata = getattr(data, '_adata', getattr(data, 'adata', data))
    obs = getattr(adata, 'obs', None)
    if obs is None or 'observation_unit' not in obs:
        return
    found = sorted(set(map(str, obs['observation_unit'].unique())) & set(NON_CELL_UNITS))
    if found:
        raise ValueError(
            f"{function}() models single cells and received spatial {'/'.join(found)} observations "
            "(obs['observation_unit']); spots and bins are not cells, so doublet and ambient-RNA "
            'removal do not apply. Skip this step for spatial data (docs/ROUTES.md).')


def cells_only(function: Function) -> Function:
    """Decorator: the first argument (or ``adata=``/``data=``) must hold cells, not spots/bins."""
    @wraps(function)
    def wrapper(*args, **kwargs):
        data = args[0] if args else kwargs.get('adata', kwargs.get('data'))
        if data is not None:
            require_cells(data, function.__name__)
        return function(*args, **kwargs)
    return wrapper


def accepts_sctidy_object(function: Function) -> Function:
    """Decorator: an AnnData-native function also takes a sctidy_object ``data``.

    The wrapped AnnData is processed. An AnnData result comes back wrapped: the
    same wrapper when the function edited its input in place, otherwise a new
    ``sctidy_object``. Other results (tables, dicts) are returned unchanged.
    """
    @wraps(function)
    def wrapper(*args, **kwargs):
        from sctidy.core.tidy_object import sctidy_object
        data = args[0] if args else kwargs.get('data')
        if not isinstance(data, sctidy_object):
            return function(*args, **kwargs)
        inner = data.adata
        if args:
            args = (inner,) + args[1:]
        else:
            kwargs['data'] = inner
        result = function(*args, **kwargs)
        if result is inner:
            return data
        import anndata as ad
        return sctidy_object(result) if isinstance(result, ad.AnnData) else result
    return wrapper


def format_resolution(resolution):
    """Resolution token used in cluster column names: 1 -> '1_0', 0.8 -> '0_8'."""
    import numpy as np
    return np.format_float_positional(float(resolution), trim='0').replace('.', '_')


#: Seurat ``FindClusters`` algorithm number -> name token (source 'seurat').
SEURAT_CLUSTER_ALGORITHMS = {1: 'louvain', 2: 'louvain_mlr', 3: 'slm', 4: 'leiden'}


def cluster_column(source, algorithm, resolution, prefix=None):
    """Cluster label column ``[{prefix}_]{source}_{algorithm}_res_{r}``.

    For example ``seurat_louvain_res_0_8``, ``scanpy_leiden_res_1_0`` or, with
    ``prefix='harmony'``, ``harmony_seurat_louvain_res_0_8``.
    """
    name = f'{source}_{algorithm}_res_{format_resolution(resolution)}'
    return name if prefix is None else f'{prefix}_{name}'


def reduction_name_of(adata, obsm_key):
    """User-facing reduction name stored at ``obsm_key`` ('X_harmony' -> 'harmony'), else None.

    Uses :func:`reduction_names`; a name registered in ``uns['sctidy']
    ['reductions']`` wins over the name derived from the key. None when the
    key is absent or the name is ambiguous.
    """
    if not isinstance(obsm_key, str) or obsm_key not in adata.obsm:
        return None
    names = reduction_names(adata)
    matches = sorted(name for name, keys in names.items() if keys == {obsm_key})
    if len(matches) > 1:
        record = adata.uns.get('sctidy', {})
        registered = record.get('reductions', {}) if isinstance(record, dict) else {}
        registered = {name.lower() for name in registered if isinstance(name, str)} \
            if isinstance(registered, dict) else set()
        matches = [name for name in matches if name in registered]
    return matches[0] if len(matches) == 1 else None


def graph_reduction(adata, graph_key):
    """obsm key a graph was built on, from its recorded config, else None.

    scanpy-route graphs: ``uns[graph_key]['params']['use_rep']``. Seurat-route
    SNN/kNN graphs: ``uns['sctidy']['snn_clustering']['build_snn_graph']`` when
    its ``snn_key`` or ``nn_key`` is ``graph_key`` (that record keeps the latest
    call only).
    """
    if not isinstance(graph_key, str):
        return None
    info = adata.uns.get(graph_key)
    params = info.get('params') if isinstance(info, dict) else None
    if isinstance(params, dict) and isinstance(params.get('use_rep'), str):
        return params['use_rep']
    root = adata.uns.get('sctidy', {})
    snn = root.get('snn_clustering', {}) if isinstance(root, dict) else {}
    config = snn.get('build_snn_graph') if isinstance(snn, dict) else None
    if isinstance(config, dict) and graph_key in (config.get('snn_key'), config.get('nn_key')) \
            and isinstance(config.get('use_rep'), str):
        return config['use_rep']
    return None


def snn_graph_type(adata, graph_key):
    """'snn' / 'nn' for the graphs build_snn_graph wrote (latest call record), else 'unknown'."""
    root = adata.uns.get('sctidy', {})
    snn = root.get('snn_clustering', {}) if isinstance(root, dict) else {}
    config = snn.get('build_snn_graph') if isinstance(snn, dict) else None
    if isinstance(config, dict) and isinstance(graph_key, str):
        if config.get('snn_key') == graph_key:
            return 'snn'
        if config.get('nn_key') == graph_key:
            return 'nn'
    return 'unknown'


def neighbors_graph_type(adata, neighbors_key):
    """``'{method}_connectivities'`` for a scanpy neighbors dict (method default 'umap'), else 'unknown'."""
    info = adata.uns.get(neighbors_key) if isinstance(neighbors_key, str) else None
    if not isinstance(info, dict):
        return 'unknown'
    params = info.get('params')
    method = params.get('method', 'umap') if isinstance(params, dict) else 'umap'
    return f'{method}_connectivities' if isinstance(method, str) and method else 'unknown'


def cluster_collision_error(adata, column, *, graph_key, use_rep, prefix=None):
    """ValueError for an existing cluster column with the same name.

    ``graph_key``/``use_rep`` describe the new run (the graph it clusters and
    the obsm key that graph was built on, None if unknown); ``prefix`` is the
    run's ``cluster_prefix``. The message lists the existing column's recorded
    graph (``uns['sctidy']['cluster_columns'][column]``) with the reduction
    recorded at clustering time (``use_rep``; for records without that field,
    the reduction the graph's current config names), and the new run's graph
    and reduction. A
    ``cluster_prefix`` value is suggested only when it is the new run's
    reduction name, differs from the existing column's reduction and the
    prefixed name is free; graph keys are never suggested.
    """
    def describe(graph, rep, built):
        name = reduction_name_of(adata, rep)
        return name, (f'graph {graph!r}, reduction unknown' if name is None
                      else f'graph {graph!r} ({built} {name!r})')

    root = adata.uns.get('sctidy', {})
    registry = root.get('cluster_columns', {}) if isinstance(root, dict) else {}
    record = registry.get(column) if isinstance(registry, dict) else None
    if isinstance(record, dict):
        old_graph = record.get('graph_key', 'unknown')
        if 'use_rep' in record:
            old_name, old_text = describe(old_graph, record['use_rep'], 'built on')
        else:
            # Older records keep the graph key only; use the graph's current config.
            old_name, old_text = describe(old_graph, graph_reduction(adata, old_graph), 'now built on')
    else:
        old_name, old_text = None, 'no cluster_columns record'
    new_name, new_text = describe(graph_key, use_rep, 'on reduction')
    base = column[len(prefix) + 1:] if prefix is not None and column.startswith(prefix + '_') else column
    head = (f'cluster column {column!r} already exists (existing column: {old_text}; '
            f'this run: {new_text})')
    if new_name is not None and new_name != old_name and f'{new_name}_{base}' not in adata.obs:
        return ValueError(f'{head}; pass overwrite=True to replace it, or '
                          f'cluster_prefix={new_name!r} to keep both (-> {new_name}_{base})')
    return ValueError(f'{head}; pass overwrite=True or choose a cluster_prefix')


def record_cluster_columns(root, entries):
    """Return a copy of ``uns['sctidy']`` with per-column cluster records added.

    ``uns['sctidy']['cluster_columns'][column]`` holds ``source``, ``algorithm``,
    ``implementation``, ``graph_key``, ``graph_type`` (``'snn'``, ``'nn'``,
    ``'umap_connectivities'``, ``'gauss_connectivities'`` or ``'unknown'``),
    ``use_rep`` (obsm key the graph was built on when the column was made, None
    if unknown), ``resolution`` and ``random_seed`` (plus optional fields such
    as ``prefix`` or import ``status``).
    """
    root = dict(root or {})
    registry = dict(root.get('cluster_columns', {}) or {})
    for column, entry in entries.items():
        registry[column] = dict(entry)
    root['cluster_columns'] = registry
    return root


def parse_resolution(token):
    """Inverse of :func:`format_resolution`; None unless ``token`` is canonical."""
    import re
    if not isinstance(token, str) or re.fullmatch(r'[0-9]+_[0-9]+', token) is None:
        return None
    return float(token.replace('_', '.'))


ASSAYS = ('RNA', 'Spatial')


def qc_assay(data):
    """Assay token for Seurat-style QC names (``nCount_<assay>``).

    ``'Spatial'`` when ``uns['sctidy']['assay'] == 'Spatial'`` (written by the
    spatial readers and by Seurat import of a Spatial assay), otherwise ``'RNA'``.
    """
    adata = getattr(data, '_adata', data)
    uns = getattr(adata, 'uns', None)
    record = uns.get('sctidy') if uns is not None else None
    value = record.get('assay') if isinstance(record, dict) else None
    return 'Spatial' if value == 'Spatial' else 'RNA'


def _renamed_names(assay='RNA'):
    names = {'total_counts': f'nCount_{assay}', 'n_genes_by_counts': f'nFeature_{assay}',
             'pct_counts_mt': 'pct_mt', 'pct_counts_ribo': 'pct_rb', 'pct_counts_hb': 'pct_hb',
             'pct_counts_mt_unknown': 'pct_mt_unknown', 'pct_counts_ribo_unknown': 'pct_rb_unknown',
             'pct_counts_hb_unknown': 'pct_hb_unknown', 'percent.mt': 'pct_mt',
             'percent.rb': 'pct_rb', 'percent.ribo': 'pct_rb', 'percent.hb': 'pct_hb',
             'S.Score': 'S_Score', 'G2M.Score': 'G2M_Score', 'orig.ident': 'orig_ident', 'pct.1': 'pct_1', 'pct.2': 'pct_2', 'gene': 'gene_id',
             'cell': 'cell_id',
             'P.Value': 'P_Value', 'adj.P.Val': 'adj_P_Val', 'p.adjust': 'p_adjust'}
    return names


def renamed_column_error(name, assay='RNA', where='obs'):
    """KeyError naming the canonical replacement of a known old column name, else None.

    The returned error also subclasses ValueError so existing missing-column
    handlers keep working. Old names are never accepted as aliases.
    """
    new = _renamed_names(assay).get(name) if isinstance(name, str) else None
    if new is None:
        return None
    return RenamedColumnError(f'{name!r} was renamed to {new!r} ({where} column); read with '
                              'rename_columns=True or use column_names.standardize_column_names()')


class RenamedColumnError(KeyError, ValueError):
    """A requested column uses a pre-2026-11-25 name; the message gives the new one."""

    def __str__(self):
        return str(self.args[0]) if self.args else ''


# R-mirror statistic columns retired in scTidy tables (no aliases), by table family.
RETIRED_STAT_COLUMNS = {'p_val': 'p_value', 'p_val_adj': 'adjusted_p_value',  # Seurat markers
                        'avg_log2FC': 'avg_log2_fc', 'avg_logFC': 'avg_log_fc'}
RETIRED_ENRICHMENT_COLUMNS = {'pvalue': 'p_value', 'p_adjust': 'adjusted_p_value',
                              'p.adjust': 'adjusted_p_value', 'qvalue': 'q_value',
                              # clusterProfiler structural columns (2026-12-01 wrapper renames)
                              'ID': 'term_id', 'Description': 'term_description',
                              'setSize': 'gene_set_size',
                              'enrichmentScore': 'enrichment_score', 'NES': 'nes'}  # clusterProfiler


def check_retired_stat_columns(table, where, retired=None):
    """ValueError naming the scTidy column when ``table`` still uses a retired R-mirror name."""
    for old, new in (RETIRED_STAT_COLUMNS if retired is None else retired).items():
        if old in table.columns and new not in table.columns:
            raise ValueError(f'{where}: column {old!r} was renamed to {new!r}; rename it explicitly '
                             '(tables exported from R keep the old name)')


def check_renamed(names, assay='RNA', where='obs'):
    """Raise :class:`RenamedColumnError` for the first known old name in ``names``."""
    for name in ([names] if isinstance(names, str) else names):
        error = renamed_column_error(name, assay, where)
        if error is not None:
            raise error


def nonempty_strings(values, name, *, unique=False):
    """Validated list of nonempty strings (sequence, not a bare string); ``unique`` rejects duplicates."""
    if isinstance(values, (str, bytes)):
        raise ValueError(f'{name} must be a sequence of nonempty strings')
    try:
        result = list(values)
    except TypeError as exc:
        raise ValueError(f'{name} must be a sequence of nonempty strings') from exc
    if not result or any(not isinstance(x, str) or not x.strip() for x in result):
        raise ValueError(f'{name} must contain nonempty strings')
    if unique and len(set(result)) != len(result):
        raise ValueError(f'{name} must be unique')
    return result


def is_name_sequence(value):
    """True for an ordered list-like of names: list, tuple, 1-d ``numpy`` array, ``pandas``
    Index / Series / Categorical, dict keys/values views, ``s.unique`` (no parentheses) and any
    other ``Sequence``; False for a bare string, bytes, set, dict and other unordered or scalar
    values. Only the container is checked; callers validate the items."""
    from collections.abc import KeysView, Sequence, ValuesView
    if isinstance(value, (str, bytes)):
        return False
    if isinstance(value, (Sequence, KeysView, ValuesView)):
        return True
    import sys
    np = sys.modules.get('numpy')
    if np is not None and isinstance(value, np.ndarray):
        return value.ndim == 1
    pd = sys.modules.get('pandas')
    if pd is not None and isinstance(value, (pd.Index, pd.Series, pd.Categorical)):
        return not isinstance(value, pd.MultiIndex)
    return False
