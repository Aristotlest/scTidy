"""Slingshot lineages and pseudotime with a vendored pyslingshot 0.2.0 backend.

Thin, validated adapter over ``sctidy._vendor.slingshot`` (pinned upstream
pyslingshot 0.2.0 ``Slingshot``, declared MIT) and its principal-curve
dependency ``sctidy._vendor.pcurvepy2`` (pinned pcurvepy2 0.2.1; the
distribution ships a GPL-3.0 licence text). See their NOTICE and
SOURCE_MANIFEST.json files. The external pyslingshot/pcurvepy2 packages,
matplotlib, seaborn, tqdm and networkx are not imported at runtime; the
installed packages are test oracles only. Numerics are those of upstream
``Slingshot.fit``: a minimum spanning tree over cluster centres
(Mahalanobis-type distances), lineages from the start cluster to the leaves,
weighted principal curves with shrinkage towards branch averages, per-lineage
pseudotime and cell weights, and upstream ``unified_pseudotime``.

scTidy conventions are applied here only (the vendored copy keeps upstream
names): ``data``/``groupby``/``reduction`` parameters, ``inplace=False`` and
``overwrite=False`` defaults, validation before computation, snake_case
storage keys and h5ad-safe storage. Upstream fitting has no random
component, so there is no ``random_seed``. At a cluster with three or more
child curves, upstream averages the curves in the iteration order of a ``set``
of curve objects (memory-address order), which varies between runs; the
vendored copy averages them in lineage order instead, so scTidy fits are
deterministic. Plots are not vendored.
See docs/SLINGSHOT.md.
"""
import numbers
import re

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core.single_cell import _validate
from sctidy.core._api_utils import resolve_reduction
from sctidy.core._threads import single_threaded
from sctidy.core.single_cell import _finish_write as _finish
from sctidy.core._idents import resolve_groupby
from sctidy.core._artifacts import record_pseudotime

__all__ = ['run_slingshot']

BACKEND = 'vendored pyslingshot 0.2.0 (Slingshot) with vendored pcurvepy2 0.2.1'
_KIND = 'slingshot'
_KEY = re.compile(r'[a-z][a-z0-9_]*')


def _object(data, inplace):
    from sctidy.core.tidy_object import sctidy_object
    if type(inplace) is not bool:
        raise TypeError('inplace must be Python bool')
    wrapped = isinstance(data, sctidy_object)
    a = data.adata if wrapped else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _validate(a)
    if a.isbacked:
        raise ValueError('backed AnnData is unsupported; explicitly call to_memory() first')
    if inplace and a.is_view:
        raise ValueError('view inplace writes rejected')
    return a, wrapped


def _storage_keys(key_added):
    """Output slots of :func:`run_slingshot` for ``key_added``."""
    return {'pseudotime': f'{key_added}_pseudotime', 'weights': f'{key_added}_weights',
            'unified_pseudotime': f'{key_added}_unified_pseudotime', 'uns': key_added}


def _labels(a, groupby):
    if not isinstance(groupby, str) or groupby not in a.obs.columns:
        raise ValueError('groupby must name an existing obs column')
    column = a.obs[groupby]
    if column.isna().any():
        raise ValueError(f'obs[{groupby!r}] must not contain missing values')
    if pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column):
        raise ValueError(f'obs[{groupby!r}] must hold cluster labels as strings (categorical or '
                         'object), not numbers or booleans')
    labels = column.astype('category') if not isinstance(column.dtype, pd.CategoricalDtype) else column
    labels = labels.cat.remove_unused_categories()
    if not all(isinstance(v, str) and v for v in labels.cat.categories):
        raise ValueError(f'obs[{groupby!r}] labels must be nonempty strings')
    return labels


def _cluster_list(value, used, name):
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        raise TypeError(f'{name} must be a cluster label (str) or a list of labels')
    if len(set(value)) != len(value):
        raise ValueError(f'{name} contains duplicate labels')
    missing = [v for v in value if v not in used]
    if missing:
        raise ValueError(f'{name} labels {missing} are not clusters with cells in groupby')
    return list(value)


@single_threaded
def run_slingshot(data, *, groupby=None, reduction, start_cluster=None, end_clusters=None,
                  n_epochs=10, approx_points=None, key_added='slingshot', overwrite=False,
                  inplace=False):
    """Infer Slingshot lineages, per-lineage pseudotime and cell weights (pyslingshot 0.2.0 ``fit``).

    Cluster centres are connected by a minimum spanning tree on the distances
    ``d^T (S_i + S_j)^-1 d`` between centres (``S`` are the cluster
    covariances); end clusters are excluded from the tree and attached as
    leaves to their nearest cluster. Each path from the start cluster to a leaf
    is a lineage. Principal curves initialised on the cluster-centre paths are
    refitted for ``n_epochs`` epochs with soft cell weights and shrunk towards
    the average curve of the lineages that share a branch. Branch curves are
    averaged in lineage order, so fits are deterministic (upstream uses a
    memory-address order at clusters with three or more child curves; see
    docs/SLINGSHOT.md).

    Parameters
    ----------
    data : AnnData or sctidy_object
        Cells with cluster labels and a low-dimensional embedding.
    groupby : str
        obs column of cluster labels (nonempty strings, no missing values).
        Unused categories are dropped. Every cluster needs a nonsingular
        covariance in the embedding, i.e. more cells than embedding
        dimensions.
    reduction : str
        Embedding to fit in ('umap' reads ``obsm['X_umap']``, 'pca' reads
        ``obsm['X_pca']``); dense, finite, real, at least two columns. Upstream
        is designed for low-dimensional embeddings. Values are used as float64.
    start_cluster : str or None
        Root cluster of the tree. None uses the first cluster in category order
        (upstream ``start_node=0``); it must then not be an end cluster.
    end_clusters : str, list of str or None
        Clusters forced to be leaves (upstream ``end_nodes``).
    n_epochs : int, default 10
        Number of fitting epochs (upstream ``fit(num_epochs)``), at least 1.
    approx_points : int or None
        Number of points each principal curve is resampled to. None (upstream
        default) uses 150 when there are more than 150 cells and no
        resampling otherwise; 0 disables resampling; otherwise at least 2.
    key_added : str, default 'slingshot'
        Storage key (see Returns).
    overwrite : bool, default False
        Replace existing outputs under ``key_added``.
    inplace : bool, default False
        Write into ``data`` and return it; otherwise return a new object.

    Returns
    -------
    AnnData or sctidy_object
        Same type as ``data`` with ``obsm[f'{key_added}_pseudotime']`` and
        ``obsm[f'{key_added}_weights']`` (float64 cells x lineages; upstream
        curve pseudotimes and ``cell_weights``; every cell has a pseudotime on
        every lineage, also where its weight is 0),
        ``obs[f'{key_added}_unified_pseudotime']`` (upstream
        ``unified_pseudotime``: each cell takes the pseudotime of the last
        lineage containing its cluster; recorded as the default pseudotime
        column, ``uns['sctidy']['defaults']['pseudotime']``) and ``uns[key_added]`` with
        ``lineage_names``, ``lineages`` (cluster labels from the start
        cluster), ``curves`` (per lineage, cells' projections onto the curve
        ordered along it), ``curve_order`` (cell positions of those rows),
        ``mst_edges``, ``branch_clusters``, ``cluster_order`` and the
        parameters.

    Examples
    --------
    >>> from sctidy.trajectory.slingshot import run_slingshot
    >>> slingshot_adata = run_slingshot(adata, groupby='celltype', reduction='umap', start_cluster='HSC')
    """
    groupby = resolve_groupby(data, groupby, caller='run_slingshot')
    from sctidy._vendor.slingshot import Slingshot

    a, wrapped = _object(data, inplace)
    if not isinstance(key_added, str) or not _KEY.fullmatch(key_added):
        raise ValueError(f'key_added must be a lowercase snake_case name such as {"slingshot"!r}')
    if type(overwrite) is not bool:
        raise TypeError('overwrite must be Python bool')
    labels = _labels(a, groupby)
    use_rep = resolve_reduction(a, reduction)
    rep = a.obsm[use_rep]
    if isinstance(rep, pd.DataFrame) or sparse.issparse(rep):
        raise ValueError(f'obsm[{use_rep!r}] must be a dense array')
    rep = np.asarray(rep)
    if (rep.ndim != 2 or rep.shape[0] != a.n_obs or rep.shape[1] < 2
            or rep.dtype.kind not in 'iuf' or not np.isfinite(rep).all()):
        raise ValueError(f'obsm[{use_rep!r}] must be a finite real 2-D array with at least two columns')
    if (isinstance(n_epochs, (bool, np.bool_)) or not isinstance(n_epochs, numbers.Integral)
            or n_epochs < 1):
        raise ValueError('n_epochs must be a positive integer')
    if approx_points is not None and (
            isinstance(approx_points, (bool, np.bool_)) or not isinstance(approx_points, numbers.Integral)
            or approx_points < 0 or approx_points == 1):
        raise ValueError('approx_points must be None, 0 or an integer >= 2')

    used = list(labels.cat.categories)
    if len(used) < 2:
        raise ValueError(f'obs[{groupby!r}] must contain at least two clusters')
    ends = [] if end_clusters is None else _cluster_list(end_clusters, used, 'end_clusters')
    if start_cluster is None:
        start = used[0]
        if start in ends:
            raise ValueError(f'the first cluster {start!r} is an end cluster; pass start_cluster')
    else:
        if not isinstance(start_cluster, str):
            raise TypeError('start_cluster must be a cluster label (str) or None')
        if start_cluster not in used:
            raise ValueError(f'start_cluster {start_cluster!r} is not a cluster with cells in groupby')
        if start_cluster in ends:
            raise ValueError('start_cluster cannot be an end cluster')
        start = start_cluster
    ends = [c for c in used if c in ends]  # category order
    # Upstream maps the nearest non-end cluster of an end cluster with an index
    # into the cluster list with end clusters removed, and assumes sorted end
    # indices. End clusters therefore get the last indices, where both are exact.
    order = [c for c in used if c not in ends] + ends
    position = {c: i for i, c in enumerate(order)}
    codes = np.array([position[c] for c in labels.to_numpy()], dtype=np.int64)

    x = np.array(rep, dtype=np.float64)
    n_dims = x.shape[1]
    for code, name in enumerate(order):
        members = x[codes == code]
        if members.shape[0] <= n_dims:
            raise ValueError(f'cluster {name!r} has {members.shape[0]} cells; Slingshot needs more cells '
                             f'than embedding dimensions ({n_dims}) per cluster')
        if np.linalg.matrix_rank(np.cov(members.T)) < n_dims:
            raise ValueError(f'cluster {name!r} has a singular covariance in obsm[{use_rep!r}]')

    stored = _storage_keys(key_added)
    if key_added == groupby or stored['unified_pseudotime'] == groupby:
        raise ValueError('key_added must differ from groupby')
    if not overwrite:
        taken = ([f'uns[{key_added!r}]'] if key_added in a.uns else []) + \
                [f'obsm[{k!r}]' for k in (stored['pseudotime'], stored['weights']) if k in a.obsm] + \
                ([f'obs[{stored["unified_pseudotime"]!r}]']
                 if stored['unified_pseudotime'] in a.obs.columns else [])
        if taken:
            raise ValueError(f'{", ".join(taken)} exist; use overwrite=True or another key_added')
    if stored['pseudotime'] == use_rep or stored['weights'] == use_rep:
        raise ValueError('key_added would overwrite the input reduction')

    onehot = np.zeros((a.n_obs, len(order)))
    onehot[np.arange(a.n_obs), codes] = 1.0
    sling = Slingshot(x, onehot, start_node=position[start],
                      end_nodes=[position[c] for c in ends],
                      approx_points=None if approx_points is None else int(approx_points))
    with np.errstate(divide='ignore', invalid='ignore'):
        # Cells equidistant from all lineages give 0/0 weights; upstream sets them to 1.
        sling.fit(num_epochs=int(n_epochs))

    names = [f'lineage_{i + 1}' for i in range(len(sling.lineages))]
    pseudotime = np.column_stack([np.asarray(c.pseudotimes_interp, dtype=np.float64)
                                  for c in sling.curves])
    weights = np.asarray(sling.cell_weights, dtype=np.float64).copy()
    unified = np.asarray(sling.unified_pseudotime, dtype=np.float64).copy()
    tree = sling.tree
    if approx_points is None:
        effective = 150 if a.n_obs > 150 else 0
    else:
        effective = int(approx_points)
    name = use_rep[2:].lower() if use_rep.startswith('X_') and len(use_rep) > 2 else use_rep
    record = {
        'sctidy_kind': _KIND, 'groupby': groupby, 'reduction': name, 'use_rep': use_rep,
        'start_cluster': start, 'end_clusters': list(ends), 'n_epochs': int(n_epochs),
        'approx_points': effective, 'cluster_order': list(order),
        'lineage_names': names,
        'lineages': {n: [order[int(k)] for k in lin] for n, lin in zip(names, sling.lineages)},
        'branch_clusters': [order[int(k)] for k in sling.branch_clusters],
        'mst_edges': [[order[int(p)], order[int(c)]] for p in range(len(order)) for c in tree[p]],
        'curves': {n: np.asarray(c.points_interp, dtype=np.float64)[c.order].copy()
                   for n, c in zip(names, sling.curves)},
        'curve_order': {n: np.asarray(c.order, dtype=np.int64).copy()
                        for n, c in zip(names, sling.curves)},
        'storage': dict(stored), 'backend': BACKEND,
    }

    def write(target):
        target.obsm[stored['pseudotime']] = pseudotime
        target.obsm[stored['weights']] = weights
        target.obs[stored['unified_pseudotime']] = unified
        target.uns[key_added] = record
        # Unified pseudotime is the default for pseudotime_column=None consumers.
        record_pseudotime(target, stored['unified_pseudotime'])
    return _finish(data, a, wrapped, inplace, write)
