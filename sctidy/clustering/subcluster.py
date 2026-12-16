"""Subclustering of selected groups.

find_subclusters labels the selected cells in the whole object (Seurat
FindSubCluster); rerun_subclustering returns the reprocessed selected cells only.
See docs/SUBCLUSTER_WORKFLOW.md for scientific and ownership boundaries.
"""
from collections.abc import Sequence
import numbers
import warnings
import numpy as np
import pandas as pd

import anndata as ad
from sctidy.pp import dimensionality as _dim
from sctidy.clustering import graph_clusters as _gc
from sctidy.pp import scanpy_workflow as _prep
from sctidy.integration.harmony import run_harmony as _harmony
from sctidy.core._adata_utils import _copy_uns
from sctidy._utils.checks import _mapping
from sctidy.clustering.scanpy_clustering import _name
from sctidy.core.single_cell import subset_by_ids, _shared_copy, _writable
from sctidy.core._threads import single_threaded
from sctidy._utils.typing import Data
from sctidy.core._adata_utils import _detach


def _label(value):
    if isinstance(value, str) and value.strip():
        return ('str', value)
    if isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value):
        return ('numeric', value)
    raise ValueError('group labels must be nonblank strings or finite non-bool numbers')


def _selection(data, groupby, groups):
    from sctidy.core.tidy_object import sctidy_object
    wrapped = isinstance(data, sctidy_object)
    a = data.adata if wrapped else data
    _writable(a, True)          # validation only; find_subclusters checks inplace writes itself
    root = _mapping(a.uns.get('sctidy', {}), 'sctidy')
    for name in ('defaults', 'reductions', 'sources', 'dimensionality', 'subcluster'):
        _mapping(root.get(name, {}), name)
    if not isinstance(groupby, str) or groupby not in a.obs:
        raise ValueError('groupby must explicitly name an existing obs column')
    from sctidy.core._api_utils import is_name_sequence
    if not is_name_sequence(groups) or len(groups) == 0:
        raise ValueError('groups must be a nonempty sequence')
    wanted = [_label(v) for v in groups]
    if len(set(wanted)) != len(wanted):
        raise ValueError('groups must be unique')
    labels = [None if pd.api.types.is_scalar(v) and pd.isna(v) else _label(v) for v in a.obs[groupby]]
    if not set(wanted).issubset(set(labels)):
        raise ValueError('requested groups must all occur in groupby')
    ids = a.obs_names[[v in wanted for v in labels]]
    return a, ids, wrapped


def _outputs(a, names):
    if len(names) != len(set(names)):
        raise ValueError('output names collide')
    root = _mapping(a.uns.get('sctidy', {}), 'sctidy')
    # Protect declared future slots too, including identities and registry sources.
    def referenced(value):
        if isinstance(value, str):
            return value in names or value in ['layer:' + n for n in names]
        if isinstance(value, dict):
            return any(k in names or referenced(v) for k, v in value.items())
        if isinstance(value, (tuple, list)):
            return any(referenced(v) for v in value)
        return False
    if referenced(root):
        raise ValueError('output name is already referenced by a registry')
    for name in names:
        for axis in ('obs', 'var', 'uns', 'obsm', 'varm', 'obsp', 'varp', 'layers'):
            if name in getattr(a, axis):
                raise ValueError(f'output name {name!r} collides with inherited {axis}')


def _resolutions(prefix, resolutions):
    _name(prefix, 'cluster_prefix')
    if isinstance(resolutions, (str, bytes)) or not isinstance(resolutions, Sequence):
        raise ValueError('resolutions must be a nonempty sequence')
    values = [_prep._positive_real(v, 'resolution') for v in resolutions]
    from sctidy.core._api_utils import cluster_column
    keys = [cluster_column('scanpy', 'leiden', v, prefix=prefix) for v in values]
    # Resolutions equal to 12 significant digits stay rejected (pre-2026-11-25 rule).
    if not values or len(set(keys)) != len(keys) or len({format(v, '.12g') for v in values}) != len(values):
        raise ValueError('resolutions must be nonempty with unique formatted names')
    return values, keys


def _finish(child, wrapped, *, mode, groupby, groups, parent_n_obs, seed, **config):
    _detach(child)  # backend native copies can alias pandas cells deep in uns.
    child.uns.setdefault('sctidy', {})['subcluster'] = dict(
        mode=mode, groupby=groupby, groups=list(groups), parent_n_obs=parent_n_obs,
        child_n_obs=child.n_obs, cell_ids=child.obs_names.to_numpy(copy=True),
        random_state=seed, parent_modified=False, **config)
    if wrapped:
        from sctidy.core.tidy_object import sctidy_object
        return sctidy_object(child)
    return child


@single_threaded
def find_subclusters(data: Data, *, groupby, groups, resolutions, route=None, cluster_method=None,
                     leiden_method=None, graph_key=None, cluster_prefix='subcluster',
                     random_seed=0, overwrite=False, inplace=False) -> Data:
    """Subcluster selected groups on the existing graph and label them in the whole object.

    Port of Seurat ``FindSubCluster``: the selected groups (one joint target
    population) are clustered on the exact induced subgraph of an existing graph
    with ``find_clusters``; no graph, reduction or UMAP is recomputed. Every
    returned column covers all cells: selected cells get ``<target>_<k>``
    (``<target>`` is the group label, or the labels joined by ``'+'`` for several
    groups), all other cells keep their ``groupby`` label.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object (same type returned).
    groupby : required
        Existing obs column holding group labels.
    groups : required
        Nonempty sequence of unique labels (nonblank strings or finite numbers) that all occur in
        ``groupby``; at least two cells must be selected.
    resolutions : required
        Positive number or nonempty sequence of unique positive numbers.
    route : default None
        ``'seurat'`` (Seurat ``FindClusters`` port on an SNN graph in ``obsp``) or ``'scanpy'``
        (Scanpy partition on a neighbours graph); ``None`` follows the object's workflow
        (``set_workflow``): ``'scanpy'`` under ``'scanpy_default'``, else ``'seurat'``.
    cluster_method : default None
        Algorithm of the route, as in ``find_clusters``; ``None`` follows the workflow
        (``'leiden'`` under ``'sctidy'``, ``'louvain'`` under ``'seurat_default'``, Scanpy
        ``'leiden'`` under ``'scanpy_default'``).
    leiden_method : default None
        ``route='seurat'``, ``cluster_method='leiden'`` only: ``'igraph'`` or ``'leidenbase'``;
        ``None`` follows the workflow.
    graph_key : default None
        Graph to cluster: an ``obsp`` SNN graph (``'seurat'``) or a Scanpy neighbours key
        (``'scanpy'``, validated over all cells); ``None`` uses ``'snn'`` or ``'neighbors'``.
    cluster_prefix : default 'subcluster'
        Prefix of the label columns ``<cluster_prefix>_<route>_<cluster_method>_res_<r>``.
    random_seed : default 0
        Integer seed shared by all resolutions (Seurat ``FindClusters`` ``random.seed``, which
        ``FindSubCluster`` leaves at 0).
    overwrite : default False
        Allow replacing existing columns with the same name.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    Object of the input type with all cells, one categorical label column per resolution,
    per-column records in ``uns['sctidy']['cluster_columns']`` (with ``subcluster_of``) and the
    call record in ``uns['sctidy']['subcluster']``. A subcluster label that already names another
    ``groupby`` group raises.

    Examples
    --------
    >>> from sctidy.clustering.subcluster import find_subclusters
    >>> adata = find_subclusters(adata, groupby='seurat_leiden_igraph_res_0_5', groups=['3'], resolutions=[0.3, 0.5])
    """
    from sctidy.core import _workflow
    from sctidy.core._api_utils import record_cluster_columns
    a, ids, wrapped = _selection(data, groupby, groups)
    _prep._bool(overwrite, 'overwrite'); _prep._bool(inplace, 'inplace')
    if inplace:
        _writable(a, False)     # inplace=True on a view or backed object is rejected
    resolved = _dim._route(_workflow.route(a, route), 'find_subclusters')
    if resolved == 'seurat':
        cluster_method, leiden_method = _workflow.seurat_clustering(a, cluster_method, leiden_method)
    elif leiden_method is not None:
        raise ValueError("find_subclusters: leiden_method applies to route='seurat' only")
    graph_key = _gc._CLUSTER_DEFAULTS[resolved][1] if graph_key is None else graph_key
    if resolved == 'scanpy':
        _dim._graphs(a, graph_key)  # the full graph, including nonselected cells
    elif not isinstance(graph_key, str) or graph_key not in a.obsp:
        raise ValueError(f'graph_key {graph_key!r} is not an obsp graph')
    if len(ids) < 2:
        raise ValueError('find_subclusters requires at least two selected cells')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='subset inherits', category=UserWarning)
        child = subset_by_ids(a, obs_ids=ids)
    # Drop inherited obs columns so every column find_clusters writes is detected, including
    # names that already exist on the parent.
    child.obs = child.obs.iloc[:, :0]
    child = _gc.find_clusters(child, route=resolved, cluster_method=cluster_method,
                               leiden_method=leiden_method, graph_key=graph_key,
                               resolutions=resolutions,
                               random_seed=random_seed, cluster_prefix=cluster_prefix,
                               overwrite=True, inplace=True)
    keys = list(child.obs.columns)
    existing = [k for k in keys if k in a.obs]
    if existing and not overwrite:
        raise ValueError(f'columns {existing} already exist; pass overwrite=True or another '
                         'cluster_prefix')
    target = '+'.join(str(g) for g in groups)
    parent = a.obs[groupby]
    order = (list(parent.cat.categories) if isinstance(parent.dtype, pd.CategoricalDtype)
             else list(pd.unique(parent.dropna())))
    wanted = {_label(g) for g in groups}
    selected = a.obs_names.isin(ids)
    labels = pd.Series([None if pd.api.types.is_scalar(v) and pd.isna(v) else str(v) for v in parent],
                       index=a.obs_names, dtype=object)
    columns, records = {}, {}
    child_records = child.uns['sctidy'].get('cluster_columns', {})
    for key in keys:
        sub = child.obs[key]
        names = [f'{target}_{k}' for k in sub.cat.categories]
        others = set(labels[~selected].dropna())
        clash = sorted(set(names) & others)
        if clash:
            raise ValueError(f'subcluster labels {clash} already name other {groupby!r} groups')
        values = labels.copy()
        values.loc[child.obs_names] = [f'{target}_{k}' for k in sub.astype(str)]
        categories, placed = [], False
        for level in order:
            try:
                is_target = _label(level) in wanted
            except ValueError:
                is_target = False
            if is_target:
                if not placed:
                    categories += names
                    placed = True
            else:
                categories.append(str(level))
        columns[key] = pd.Categorical(values, categories=list(dict.fromkeys(categories)))
        records[key] = {**dict(child_records.get(key, {})),
                        'subcluster_of': {'groupby': groupby, 'groups': list(groups)}}
    out = a if inplace else _detach(_shared_copy(a))     # only obs/uns are written
    for key, value in columns.items():
        out.obs[key] = value
    root = record_cluster_columns(out.uns.get('sctidy', {}), records)
    root['subcluster'] = dict(
        mode='direct', groupby=groupby, groups=list(groups), target_label=target,
        n_selected=int(len(ids)), route=resolved, cluster_method=cluster_method,
        leiden_method=leiden_method, graph_key=graph_key, cluster_keys=keys,
        random_seed=random_seed, graph_semantics='exact_induced_parent_graph')
    out.uns['sctidy'] = root
    if wrapped:
        from sctidy.core.tidy_object import sctidy_object
        return data if inplace else sctidy_object(out)
    return out


@single_threaded
def rerun_subclustering(data, *, groupby, groups, counts_source, resolutions,
                       n_top_genes, n_comps, n_neighbors, output_prefix='subcluster',
                       target_sum=10000.0, scale=False, allow_dense=False,
                       max_dense_bytes=20_000_000_000, integration_method='none', batch_column=None,
                       harmony_n_clusters=None, min_dist=0.5, spread=1.0, random_seed=42,
                       hvg_route='scanpy'):
    """Reprocess explicit subset counts through lognorm/HVG/PCA/[Harmony]/graph.

    Scaling is optional and never regresses metadata. Local HVG statistics use
    the output prefix, preserving inherited HVG flags and statistics. Output namespace must be entirely unused across all slots.
    Single-batch Harmony requests raise; choose integration_method='none'.
    Label columns are ``{output_prefix}_scanpy_leiden_res_{r}``; the other
    output slots keep ``{output_prefix}_<slot>`` names (``_pca``, ``_umap``, ...).

    hvg_route='scanpy' (default) ranks log-normalized dispersion. 'seurat'
    ranks clipped standardized variance of the selected subset's raw counts
    (loess span 0.3), the algorithm of Seurat FindVariableFeatures("vst");
    it requires scikit-misc and no fallback is attempted.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object (same type returned).
    groupby : required
        Existing obs column holding group labels.
    groups : required
        Nonempty sequence of unique labels that all occur in ``groupby``; at least four cells must
        be selected.
    counts_source : required
        Integer count source (``'X'``, ``'layer:<key>'`` or ``'raw'`` with the main var axis);
        sources registered as non-counts are rejected.
    resolutions : required
        Nonempty sequence of positive resolutions with unique formatted names.
    n_top_genes : required
        Integer number of HVGs in [2, n_vars].
    n_comps : required
        Positive integer PCs, below ``min(n_selected_cells, n_top_genes)``.
    n_neighbors : required
        Integer in [2, n_selected_cells-1].
    output_prefix : default 'subcluster'
        Prefix for every output slot and label column.
    target_sum : default 10000.0
        Library-size target for ``normalize_log1p``.
    scale : default False
        Bool; scale the HVGs (``scale_data``) before PCA.
    allow_dense : default False
        Bool forwarded to ``scale_data`` (used only when ``scale=True``).
    max_dense_bytes : default 20_000_000_000
        Dense-memory limit in bytes forwarded to ``scale_data`` (used only when ``scale=True``).
    integration_method : default 'none'
        ``'none'`` or ``'harmony'`` (run ``run_harmony`` on the subset PCA).
    batch_column : default None
        Obs column with at least two batches among selected cells; required for, and only allowed
        with, ``'harmony'``.
    harmony_n_clusters : default None
        ``n_clusters`` forwarded to ``run_harmony``; only allowed with ``'harmony'``.
    min_dist : default 0.5
        UMAP ``min_dist``.
    spread : default 1.0
        UMAP ``spread``.
    random_seed : default 42
        Integer seed in [0, 2**32-1] shared by PCA, Harmony, graph, clustering and UMAP.
    hvg_route : default 'scanpy'
        ``'scanpy'`` (log-normalised dispersion) or ``'seurat'`` (Seurat ``vst`` on subset raw
        counts; requires scikit-misc, no fallback).

    Returns
    -------
    Child object of the input type with fresh local layers, HVG columns, PCA (and Harmony), graph,
    label columns, UMAP and the subcluster record.

    Examples
    --------
    >>> from sctidy.clustering.subcluster import rerun_subclustering
    >>> adata = rerun_subclustering(adata, groupby='celltype', groups=['T cell'], counts_source='layer:counts', resolutions=[0.3, 0.5], n_top_genes=2000, n_comps=30, n_neighbors=15)
    """
    a, ids, wrapped = _selection(data, groupby, groups)
    seed = _prep._positive_int(random_seed, 'random_seed', minimum=0, maximum=2**32-1)
    _name(output_prefix, 'output_prefix')
    values, keys = _resolutions(output_prefix, resolutions)
    _prep._bool(scale, 'scale'); _prep._bool(allow_dense, 'allow_dense')
    if integration_method not in ('none', 'harmony'):
        raise ValueError("integration_method must be 'none' or 'harmony'")
    if integration_method == 'none' and (batch_column is not None or harmony_n_clusters is not None):
        raise ValueError('batch_column/harmony_n_clusters require integration_method=harmony')
    if integration_method == 'harmony':
        if not isinstance(batch_column, str) or batch_column not in a.obs:
            raise ValueError('Harmony requires explicit batch_column')
        from sctidy.integration.harmony import _batch
        _batch(a.obs.loc[ids, batch_column])  # validates >=2 observed batches
    if hvg_route not in ('scanpy', 'seurat'):
        raise ValueError("hvg_route must be 'scanpy' or 'seurat'; no automatic fallback")
    if len(ids) < 4:
        raise ValueError('rerun requires at least four selected cells for UMAP')
    _prep._positive_int(n_top_genes, 'n_top_genes', minimum=2, maximum=a.n_vars)
    _prep._positive_int(n_comps, 'n_comps', maximum=min(len(ids), n_top_genes)-1)
    _prep._positive_int(n_neighbors, 'n_neighbors', minimum=2, maximum=len(ids)-1)
    _prep._same_axis(a, counts_source)
    from sctidy.core._adata_utils import _counts
    _counts(a, counts_source)
    # Reject declared non-count sources even if their numeric values are integers.
    source_info = a.uns.get('sctidy', {}).get('sources', {}).get(counts_source, {})
    if isinstance(source_info, dict) and source_info.get('kind', 'counts') != 'counts':
        raise ValueError('counts_source is registered as non-counts')
    log = output_prefix + '_lognorm'
    scaled = output_prefix + '_scaled'
    pca = output_prefix + '_pca'
    harmony = 'X_' + output_prefix + '_harmony'
    neighbors = output_prefix + '_neighbors'
    umap = output_prefix + '_umap'
    names = keys + [log, pca, 'X_'+pca, neighbors, neighbors+'_distances',
                    neighbors+'_connectivities', umap, 'X_'+umap]
    if hvg_route == 'scanpy':
        hvg_columns = ['highly_variable', 'means', 'dispersions', 'dispersions_norm']
    else:
        hvg_columns = ['highly_variable', 'means', 'variances', 'variances_norm',
                       'highly_variable_rank', 'highly_variable_nbatches']
    mask = output_prefix + '_highly_variable'
    hvg_key = output_prefix + '_hvg'
    names += [hvg_key] + [output_prefix + '_' + k for k in hvg_columns]
    if scale: names.append(scaled)
    if integration_method == 'harmony': names.append(harmony)
    _outputs(a, names)
    child = _detach(subset_by_ids(a, obs_ids=ids))
    child = _prep.normalize_log1p(child, source=counts_source, target_sum=target_sum,
        layer=log, set_x=False, route='scanpy', inplace=True)
    # Isolate the native HVG family, then install namespaced flags/statistics.
    # This preserves inherited parent flags instead of silently deleting them.
    hvg = ad.AnnData(X=None, obs=pd.DataFrame(index=child.obs_names),
                     var=pd.DataFrame(index=child.var_names))
    if hvg_route == 'scanpy':
        hvg.layers[log] = child.layers[log]
        hvg_source = 'layer:' + log
    else:
        # vst-equivalent: raw counts of the selected subset only.
        sub_counts, _ = _counts(child, counts_source)
        hvg.layers['counts'] = sub_counts
        hvg_source = 'layer:counts'
    hvg = _prep.select_highly_variable(hvg, source=hvg_source, route=hvg_route,
        n_top_genes=n_top_genes, batch_column=None, inplace=True)
    for key in hvg.var:
        child.var[output_prefix + '_' + key] = hvg.var[key].copy()
    child.uns[hvg_key] = _copy_uns(hvg.uns['hvg'])
    config = _copy_uns(hvg.uns['sctidy']['scanpy_workflow']['select_highly_variable'])
    config.update(mask_var=mask, hvg_key=hvg_key, output_prefix=output_prefix)
    child.uns['sctidy']['scanpy_workflow']['select_highly_variable'] = config
    source = 'layer:' + log
    if scale:
        child = _prep.scale_data(child, source=source, layer=scaled, mask_var=mask,
            allow_dense=allow_dense, max_dense_bytes=max_dense_bytes, route='scanpy', inplace=True)
        source = 'layer:' + scaled
    child = _dim.run_pca(child, source=source, route='scanpy', n_comps=n_comps,
        mask_var=mask, key_added=pca, random_seed=seed, inplace=True)
    rep = 'X_' + pca
    if integration_method == 'harmony':
        # Public APIs take the lowercase reduction name of obsm['X_<name>'].
        child = _harmony(child, batch_column=batch_column, reduction=rep[2:].lower(),
            key_added=harmony, n_clusters=harmony_n_clusters, random_seed=seed, inplace=True)
        rep = harmony
    child = _dim._build_scanpy_neighbors(child, reduction=rep[2:].lower(), n_neighbors=n_neighbors,
        key_added=neighbors, random_seed=seed, inplace=True)
    child = _gc._cluster_scanpy_resolutions(child, neighbors_key=neighbors,
        resolutions=values, cluster_prefix=output_prefix, random_seed=seed, inplace=True)
    child = _dim.run_scanpy_umap(child, neighbors_key=neighbors, key_added=umap,
        min_dist=min_dist, spread=spread, random_seed=seed, inplace=True)
    return _finish(child, wrapped, mode='rerun', groupby=groupby, groups=groups,
        parent_n_obs=a.n_obs, seed=seed, counts_source=counts_source,
        integration_method=integration_method, batch_column=batch_column,
        cluster_keys=keys, neighbors_key=neighbors, use_rep=rep,
        embedding_semantics='fresh_local_umap_other_embeddings_inherited',
        graph_semantics='fresh_local_neighbors', scaled=bool(scale))
