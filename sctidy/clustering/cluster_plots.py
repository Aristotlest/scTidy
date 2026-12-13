"""Read-only transitions between adjacent clustering partitions on an explicit embedding.

The plotted overlay is ``sc_clustree_plotting.prepare_clustree_overlay`` /
``plot_clustree_overlay`` (R ``plot_clustree_overlay.R`` parity).

Arrows are partition intersections, never lineage or pseudotime. No clustering,
identity selection, plotting configuration or file output is performed here.
"""
from typing import NamedTuple
import numbers
import numpy as np
import pandas as pd
from sctidy._utils.checks import _bool_flag, _column, _strings
from sctidy._utils._leave_one_out import _audit, _effect_changes
from sctidy._utils.tidy_table import _rows_by_code
from sctidy.core.single_cell import _validate
from sctidy.core._api_utils import resolve_reduction, parse_resolution
from sctidy.core._threads import single_threaded

__all__ = ['ClusterTransitions', 'summarize_cluster_transitions']


class ClusterTransitions(NamedTuple):
    """``NamedTuple`` returned by ``summarize_cluster_transitions`` (manifest entry: kind
    ``NamedTuple``, fields ``nodes: pd.DataFrame``, ``edges: pd.DataFrame``).

    - Standard ``NamedTuple`` access: ``.nodes``, ``.edges``, tuple unpacking.

    Examples
    --------
    >>> from sctidy.clustering.cluster_plots import ClusterTransitions
    >>> transitions = ClusterTransitions(nodes=nodes, edges=edges)
    """
    nodes: pd.DataFrame
    edges: pd.DataFrame


def _input(data, prefix, reduction, dims):
    from sctidy.core.tidy_object import sctidy_object
    a = data.adata if isinstance(data, sctidy_object) else data
    _validate(a)
    if a.isbacked:
        raise ValueError('backed input requires explicit to_memory()')
    if not a.n_obs:
        raise ValueError('at least one cell is required')
    for value, name in ((prefix, 'prefix'),):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{name} must be a nonempty string')
    if (not isinstance(dims, (tuple, list, np.ndarray)) or len(dims) != 2
            or any(isinstance(d, (bool, np.bool_)) or not isinstance(d, numbers.Integral) or d < 0 for d in dims)
            or dims[0] == dims[1]):
        raise ValueError('dims must contain exactly two distinct zero-based integers')
    use_rep = resolve_reduction(a, reduction)
    rep = a.obsm[use_rep]
    if isinstance(rep, pd.DataFrame):
        if not rep.index.equals(a.obs_names) or not rep.columns.is_unique or 'obs_id' in rep.columns:
            raise ValueError('embedding DataFrame axes must align exactly and have unique non-obs_id columns')
        rep = rep.to_numpy()
    if (not isinstance(rep, np.ndarray) or rep.ndim != 2 or rep.shape[0] != a.n_obs
            or rep.dtype.kind not in 'iuf' or max(dims) >= rep.shape[1]):
        raise ValueError('embedding must be real numeric 2D with matching cells and selected dimensions')
    xy = np.asarray(rep[:, list(dims)], dtype=float)
    if not np.isfinite(xy).all():
        raise ValueError('selected embedding dimensions must be finite')
    columns = []
    for col in a.obs.columns:
        if not col.startswith(prefix):
            continue
        # scTidy resolution token only (scanpy_leiden_res_0_8 -> 0.8); other suffixes are ignored.
        resolution = parse_resolution(col[len(prefix):])
        if resolution is None:
            continue
        if not np.isfinite(resolution):
            raise ValueError('resolution suffix must be finite')
        columns.append((resolution, col))
    columns.sort()
    if len(columns) < 2 or len({r for r, _ in columns}) != len(columns):
        raise ValueError('at least two unique numeric resolutions are required')
    return a, xy, columns


def _overlaps(major, minor, width, *, memberships=False):
    """Observed intersections in major/minor order, with optional cell-to-edge codes."""
    # One integer per cell. Never allocate the cross product of two partitions.
    keys = major.astype(np.int64, copy=False) * width + minor
    if memberships:
        pairs, inverse, counts = np.unique(keys, return_counts=True, return_inverse=True)
    else:
        pairs, counts = np.unique(keys, return_counts=True)
        inverse = None
    return zip(pairs // width, pairs % width, counts, strict=True), inverse


def _partition(labels):
    """Dense codes in first-observed order, preserving mixed object label types."""
    if labels.dtype != object:
        codes, levels = pd.factorize(labels, sort=False)
        raw = list(levels)
    else:
        keys, raw = {}, []
        codes = np.empty(len(labels), dtype=np.intp)
        for i, label in enumerate(labels):
            key = (type(label), label)
            if not isinstance(label, (str, numbers.Real, np.bool_)):
                raise ValueError('cluster labels must be scalar strings or real numbers')
            if key not in keys:
                keys[key] = len(raw)
                raw.append(label)
            codes[i] = keys[key]
    for label in raw:
        if not isinstance(label, (str, numbers.Real, np.bool_)):
            raise ValueError('cluster labels must be scalar strings or real numbers')
        if isinstance(label, numbers.Real) and not np.isfinite(label):
            raise ValueError('numeric cluster labels must be finite')
    return codes, raw


def _sample_support(samples, rows, counts_by_unit=None):
    codes, names = samples
    observed, counts = np.unique(codes[rows], return_counts=True)
    if counts_by_unit is not None:
        row = np.zeros(len(names), dtype=np.int64)
        row[observed] = counts
        counts_by_unit.append(row)
    maximum = counts.max()
    leaders = observed[counts == maximum]
    return len(observed), maximum / len(rows), names[leaders[0]] if len(leaders) == 1 else pd.NA


def _edge_deletions(result, names, node_counts, edge_counts, sample_column):
    """Hold partitions fixed and subtract each unit's contribution on the observed edge axis."""
    nodes, edges = result
    remaining = nodes.n_cells.to_numpy()[:, None] - np.asarray(node_counts)
    shared = edges.n_shared.to_numpy()[:, None] - np.asarray(edge_counts)
    blocks = []
    for measure, endpoint in [('outgoing', 'source'), ('incoming', 'target')]:
        denominator = remaining[edges[endpoint].to_numpy()].ravel()
        values = np.divide(shared.ravel(), denominator,
                           out=np.full(denominator.size, np.nan), where=denominator > 0)
        block = edges[['source', 'target']].iloc[np.repeat(np.arange(len(edges)), len(names))].copy()
        block['measure'] = measure
        block['omitted_unit'] = np.tile(names, len(edges))
        block['n_units_remaining'] = len(names) - 1
        block['n_shared_remaining'] = shared.ravel()
        block['denominator_remaining'] = denominator
        block['full_effect'] = np.repeat(edges[measure + '_proportion'].to_numpy(), len(names))
        block['full_status'] = 'ok'
        block['effect_without_unit'] = values
        block['status'] = np.where(denominator > 0, 'ok', 'empty_' + endpoint)
        blocks.append(block)
    return _effect_changes(pd.concat(blocks, ignore_index=True), sample_column,
                           'transition_proportion', signed=False)


@single_threaded
def summarize_cluster_transitions(data, *, prefix='scanpy_leiden_res_', reduction='umap', dims=(0, 1),
                                  sample_column=None, leave_one_out=False):
    """Return observed nodes and unfiltered same-cell edges between adjacent resolutions.

    Columns are ``<prefix><r>`` with the scTidy resolution token ``r``
    (``scanpy_leiden_res_0_8`` -> 0.8); they sort numerically and other prefixed
    annotations are ignored. The default prefix matches the scTidy scanpy
    Leiden route; pass e.g. ``'seurat_leiden_igraph_res_'`` for ``find_clusters(route='seurat')``
    under the ``'sctidy'`` workflow.
    Raw cluster labels retain their identity (including numeric versus string labels).
    Node IDs are local integers; source/target IDs refer to nodes.node_id.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object`` with at least one cell.
    prefix : default 'scanpy_leiden_res_'
        Prefix of the clustering columns; e.g. ``'seurat_leiden_igraph_res_'`` for
        ``find_clusters(route='seurat')`` output under the ``'sctidy'`` workflow. Columns without a
        resolution token are ignored.
    reduction : default 'umap'
        Embedding in ``obsm`` (resolved like other scTidy reductions) used for node positions.
    dims : default (0, 1)
        Two distinct zero-based embedding dimensions; values must be finite.
    sample_column : default None
        Optional obs column of complete, nonblank string sample or donor IDs.
    leave_one_out : default False
        Require ``sample_column`` and subtract each unit from fixed intersections and their source
        and target sizes.

    Returns
    -------
    ``ClusterTransitions`` with ``nodes`` (``node_id``, ``column``, ``resolution``, ``cluster``,
    ``label``, ``n_cells``, ``x``, ``y``) and ``edges`` (``source``, ``target``, ``n_shared``,
    ``outgoing_proportion``, ``incoming_proportion``). With ``sample_column``, both tables include
    ``n_samples``, ``max_sample_fraction`` and ``top_sample`` (missing for ties). With
    ``leave_one_out=True``, a dict holds this object under ``result`` and a ``leave_one_out`` table
    with both proportions per observed edge and omitted unit.

    Examples
    --------
    >>> from sctidy.clustering.cluster_plots import summarize_cluster_transitions
    >>> transitions = summarize_cluster_transitions(adata, prefix='seurat_leiden_igraph_res_', reduction='umap')
    """
    leave_one_out = _bool_flag(leave_one_out, 'leave_one_out')
    if leave_one_out and sample_column is None:
        raise ValueError('leave_one_out requires sample_column')
    a, xy, columns = _input(data, prefix, reduction, dims)
    node_counts = [] if leave_one_out else None
    edge_counts = [] if leave_one_out else None
    samples = None
    support_columns = []
    if sample_column is not None:
        sample = _column(a.obs, sample_column)
        _strings(sample, sample_column)
        samples = pd.factorize(sample, sort=False)
        support_columns = ['n_samples', 'max_sample_fraction', 'top_sample']
    nodes, edges = [], []
    previous, previous_offset = None, 0
    for resolution, column in columns:
        labels = a.obs[column]
        if labels.isna().any():
            raise ValueError(f'missing cluster assignments in {column}')
        codes, raw = _partition(labels)
        offset = len(nodes)
        for label, rows in zip(raw, _rows_by_code(codes, len(raw)), strict=True):
            # Scale before summation to avoid overflow for large finite coordinates.
            mean = (xy[rows] / len(rows)).sum(axis=0)
            support = _sample_support(samples, rows, node_counts) if samples is not None else ()
            nodes.append((len(nodes), column, resolution, label, str(label), len(rows), *mean, *support))
        if previous is not None:
            pairs, inverse = _overlaps(previous, codes, len(raw), memberships=samples is not None)
            if samples is not None:
                edge_rows = _rows_by_code(inverse, int(inverse.max()) + 1)
            for i, (source, target, count) in enumerate(pairs):
                s, t = previous_offset + int(source), offset + int(target)
                support = _sample_support(samples, edge_rows[i], edge_counts) if samples is not None else ()
                edges.append((s, t, int(count), count / nodes[s][5], count / nodes[t][5], *support))
        previous, previous_offset = codes, offset
    node_table = pd.DataFrame(nodes, columns=['node_id', 'column', 'resolution', 'cluster',
                                              'label', 'n_cells', 'x', 'y', *support_columns])
    edge_table = pd.DataFrame(edges, columns=['source', 'target', 'n_shared',
                                              'outgoing_proportion', 'incoming_proportion', *support_columns])
    if samples is not None:
        node_table.attrs['sample_column'] = edge_table.attrs['sample_column'] = sample_column
    result = ClusterTransitions(node_table, edge_table)
    if not leave_one_out:
        return result
    table = _edge_deletions(result, samples[1], node_counts, edge_counts, sample_column)
    _audit(table, 'summarize_cluster_transitions', source='obs',
           parameters=dict(prefix=prefix, reduction=reduction, dims=list(dims),
                           partitions=[name for _, name in columns]),
           support=dict(n_cells=a.n_obs, n_nodes=len(nodes), n_edges=len(edges)),
           limitation='Fixed partitions and observed intersections. Clustering is not repeated.')
    return {'result': result, 'leave_one_out': table}
