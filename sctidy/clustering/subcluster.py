"""Subclustering of selected groups.

find_subclusters labels the selected cells in the whole object (Seurat
FindSubCluster). rerun_subclustering, which reintegrates and reclusters the selected
cells as a new object, is in sctidy.workflows.samples_workflow (it reuses the sample workflow).
See docs/SUBCLUSTER_WORKFLOW.md for scientific and ownership boundaries.
"""
import numbers
import warnings
import numpy as np
import pandas as pd

from sctidy.pp import dimensionality as _dim
from sctidy.clustering import graph_clusters as _gc
from sctidy.pp import scanpy_workflow as _prep
from sctidy.core import _workflow
from sctidy.core import _registry
from sctidy.core.single_cell import subset_by_ids, _shared_copy, _writable
from sctidy.core._threads import single_threaded
from sctidy._utils.typing import Data
from sctidy.core._adata_utils import _detach
from sctidy.core._idents import identity_values, record_idents, resolve_groupby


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
    _registry.root(a, strict=True)
    for name in (_registry.DEFAULTS, _registry.REDUCTIONS, _registry.SOURCES, _registry.DIMENSIONALITY,
                 _registry.SUBCLUSTER):
        _registry.section(a, name, strict=True)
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


def _finish(child, wrapped, *, mode, groupby, groups, parent_n_obs, seed, **config):
    _detach(child)  # backend native copies can alias pandas cells deep in uns.
    _registry.set_field(child, _registry.SUBCLUSTER, dict(
        mode=mode, groupby=groupby, groups=list(groups), parent_n_obs=parent_n_obs,
        child_n_obs=child.n_obs, cell_ids=child.obs_names.to_numpy(copy=True),
        random_state=seed, parent_modified=False, **config))
    if wrapped:
        from sctidy.core.tidy_object import sctidy_object
        return sctidy_object(child)
    return child


def _stability_selection(labels, columns, resolutions, *, caller):
    """Pick the resolution column in the centre of the pairwise ARI stability matrix."""
    if len(columns) < 3:
        raise ValueError(f'{caller}: default_resolution="stability" requires at least three '
                         f'resolution columns, got {len(columns)}')
    from sklearn.metrics import adjusted_rand_score
    arrays = [labels[c].astype(str).to_numpy() for c in columns]
    n = len(columns)
    ari = pd.DataFrame(np.eye(n), index=columns, columns=columns)
    for i in range(n):
        for j in range(i + 1, n):
            value = adjusted_rand_score(arrays[i], arrays[j])
            ari.iloc[i, j] = ari.iloc[j, i] = value
    med = [np.median([ari.iloc[i, j] for j in range(n) if j != i]) for i in range(n)]
    best = 0
    for i in range(1, n):
        if med[i] >= med[best]:
            best = i
    selected = columns[best]
    if labels[selected].dropna().astype(str).nunique() < 2:
        raise ValueError(f'{caller}: the stability-selected resolution column {selected!r} has '
                         'fewer than two clusters')
    record = {'method': 'stability', 'selected': selected,
              'selected_resolution': float(resolutions[best]), 'n_resolutions': int(len(columns)),
              'median_ari': {c: round(float(med[i]), 4) for i, c in enumerate(columns)},
              'ari_matrix': ari.round(4)}
    return selected, float(resolutions[best]), record


@single_threaded
def find_subclusters(data: Data, *, groupby=None, groups, resolutions, route=None, cluster_method=None,
                     leiden_method=None, graph_key=None, cluster_prefix='subcluster',
                     random_seed=0, overwrite=False, default_resolution=None, inplace=False) -> Data:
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
    groupby : default None
        Existing obs column holding group labels. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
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
    default_resolution : default None
        Active identity to set on the returned object: ``None`` leaves it unchanged, a positive
        number selects the resolution column matching that resolution (within 1e-10), and
        ``'stability'`` selects the stability-centre column (highest median pairwise adjusted Rand
        index among the resolution columns; ties go to the later column; needs at least three
        resolution columns and at least two clusters). Recorded in
        ``uns['sctidy']['subcluster']['resolution_selection']``.
    inplace : default False
        Modify ``data`` instead of returning a copy.

    Returns
    -------
    Object of the input type with all cells, one categorical label column per resolution,
    per-column records in ``uns['sctidy']['cluster_columns']`` (with ``subcluster_of``) and the
    call record in ``uns['sctidy']['subcluster']``. When ``default_resolution`` is given, the
    selected column also becomes the active identity (``uns['sctidy']['defaults']['idents']``) and
    the selection is recorded in ``uns['sctidy']['subcluster']['resolution_selection']``. A
    subcluster label that already names another ``groupby`` group raises.

    Examples
    --------
    >>> from sctidy.clustering.subcluster import find_subclusters
    >>> adata = find_subclusters(adata, groupby='seurat_leiden_igraph_res_0_5', groups=['3'], resolutions=[0.3, 0.5])
    """
    groupby = resolve_groupby(data, groupby, caller='find_subclusters')
    from sctidy.core._api_utils import record_cluster_columns
    a, ids, wrapped = _selection(data, groupby, groups)
    _prep._bool(overwrite, 'overwrite'); _prep._bool(inplace, 'inplace')
    if default_resolution is not None and default_resolution != 'stability':
        if (isinstance(default_resolution, str) or isinstance(default_resolution, (bool, np.bool_))
                or not isinstance(default_resolution, numbers.Real)
                or not np.isfinite(default_resolution) or default_resolution <= 0):
            raise ValueError("default_resolution must be None, a positive number or 'stability'")
        default_resolution = float(default_resolution)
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
    child_resolutions = _registry.section(child, _registry.CLUSTER_COLUMNS)
    resolution_values = [float(child_resolutions[k]['resolution']) for k in keys]
    selected_column = None
    selection_record = None
    if default_resolution == 'stability':
        selected_column, _, selection_record = _stability_selection(
            child.obs[keys], keys, resolution_values, caller='find_subclusters')
    elif default_resolution is not None:
        matches = [k for k, v in zip(keys, resolution_values)
                   if abs(v - default_resolution) <= 1e-10]
        if len(matches) != 1:
            raise ValueError(f'find_subclusters: default_resolution {default_resolution!r} '
                             'does not match any resolution')
        selected_column = matches[0]
        selection_record = {'method': 'resolution', 'selected': selected_column,
                            'selected_resolution': float(default_resolution),
                            'n_resolutions': len(keys)}
    target = '+'.join(str(g) for g in groups)
    parent = a.obs[groupby]
    order = (list(parent.cat.categories) if isinstance(parent.dtype, pd.CategoricalDtype)
             else list(pd.unique(parent.dropna())))
    wanted = {_label(g) for g in groups}
    selected = a.obs_names.isin(ids)
    labels = pd.Series([None if pd.api.types.is_scalar(v) and pd.isna(v) else str(v) for v in parent],
                       index=a.obs_names, dtype=object)
    columns, records = {}, {}
    child_records = _registry.section(child, _registry.CLUSTER_COLUMNS)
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
    root = record_cluster_columns(dict(_registry.root(out)), records)
    subcluster_record = dict(
        mode='direct', groupby=groupby, groups=list(groups), target_label=target,
        n_selected=int(len(ids)), route=resolved, cluster_method=cluster_method,
        leiden_method=leiden_method, graph_key=graph_key, cluster_keys=keys,
        random_seed=random_seed, graph_semantics='exact_induced_parent_graph',
        idents=selected_column)
    if default_resolution is not None:
        subcluster_record['resolution_selection'] = selection_record
    root[_registry.SUBCLUSTER] = subcluster_record
    _registry.update_root(out, root)
    if selected_column is not None:
        # Same effect as ``workflows.samples_workflow.set_idents(out, selected_column, inplace=True)``
        # (validated categorical identity plus ``defaults.idents``), without an upward import.
        record_idents(out, selected_column, identity_values(out.obs, selected_column))
    if wrapped:
        from sctidy.core.tidy_object import sctidy_object
        return data if inplace else sctidy_object(out)
    return out
