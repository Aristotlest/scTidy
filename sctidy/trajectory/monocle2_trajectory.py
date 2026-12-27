"""Independent mathematical reimplementation of Monocle2 DDRTree ordering.

Reference: cole-trapnell-lab/monocle-release, R/order_cells.R
(Artistic-2.0), extract_ddrtree_ordering/select_root_cell/orderCells/project2MST.
The native end-to-end entry adds preprocessing and DDRTree fitting via separate
modules, including fixed-size categorical NB screening. No R runtime or BEAM.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sctidy.core._threads import single_threaded
from sctidy.core import _registry
from sctidy.core._boundary import sctidy_io
from sctidy.core._idents import resolve_groupby

__all__ = ["fit_monocle2_trajectory", "order_monocle2_cells", "run_monocle2_trajectory"]


def _ids(values, name):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of unique nonempty string IDs")
    index = pd.Index(values)
    if (not index.is_unique or index.hasnans or
            any(not isinstance(v, str) or not v.strip() for v in index)):
        raise ValueError(f"{name} must contain unique non-blank string IDs")
    return index


def _real_matrix(value, name):
    raw = np.asarray(value)
    if raw.ndim != 2 or raw.dtype.kind not in 'iuf' or np.iscomplexobj(raw):
        raise ValueError(f"{name} must be a finite real numeric matrix")
    return raw


def _dist(a, b):
    result = cdist(a, b, metric='euclidean')
    if not np.isfinite(result).all():
        raise ValueError("nonfinite geometric distances; rescale coordinates")
    return result


def _adjacency(n, edges):
    adjacency = [[] for _ in range(n)]
    for i, j in edges:
        adjacency[i].append(int(j))
        adjacency[j].append(int(i))
    return [sorted(neighbors) for neighbors in adjacency]


def _validate_tree(raw, k):
    edges = _real_matrix(raw, 'edges')
    if (edges.shape != (k - 1, 2) or not np.isfinite(edges).all() or
            np.any(edges != np.floor(edges)) or np.any(edges < 0) or np.any(edges >= k)):
        raise ValueError("edges must be a (K-1, 2) integer-valued, zero-based tree edge list")
    edges = np.sort(edges.astype(np.int64, copy=True), axis=1)
    edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
    parent = list(range(k))

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for i, j in edges:
        a, b = find(i), find(j)
        if a == b:
            raise ValueError("principal tree contains a cycle, self-loop or duplicate edge")
        parent[a] = b
    if len({find(i) for i in range(k)}) != 1:
        raise ValueError("principal tree is disconnected")
    return edges


def _dense_mst(distances):
    """igraph Prim on the complete distance graph, as monocle's
    minimum.spanning.tree(graph.adjacency(dp, weighted = TRUE)).

    The igraph heap fixes which of several exactly equal weights wins (for
    example cells projected onto the same principal point, all separated by the
    min-nonzero offset), so the same C routine is used instead of a re-derived
    Prim. Explicit zero weights remain real edges (graph.adjacency would drop
    them and could disconnect the graph).
    """
    import igraph as ig
    n = len(distances)
    if n < 2:
        return np.empty((0, 2), dtype=int)
    graph = ig.Graph.Full(n)
    # Full() numbers edges (i, j), i < j, in row order: the triu order.
    pairs = np.column_stack(np.triu_indices(n, 1))
    weights = distances[pairs[:, 0], pairs[:, 1]]
    if not np.isfinite(weights).all():
        raise ValueError("nonfinite distances")
    selected = graph.spanning_tree(weights=weights.tolist(), return_tree=False)
    del graph, weights
    edges = np.sort(pairs[selected], axis=1)
    if len(edges) != n - 1:
        raise ValueError("distance graph is disconnected")
    return edges[np.lexsort((edges[:, 1], edges[:, 0]))]


def _walk(adjacency, root, edge_length, origin=0.0):
    """Source DFS uses a global State counter, not parent's State + 1."""
    n = len(adjacency)
    parents = np.full(n, -1, dtype=int)
    pt = np.zeros(n)
    pt[int(root)] = origin
    states = np.ones(n, dtype=int)
    depth = np.zeros(n, dtype=int)
    counter = 1
    order = []
    stack = [(int(root), -1)]
    while stack:
        v, p = stack.pop()
        parents[v] = p
        if p >= 0:
            pt[v] = pt[p] + edge_length(v, p)
            depth[v] = depth[p] + 1
            if len(adjacency[p]) > 2:
                counter += 1
        states[v] = counter
        order.append(v)
        stack.extend((j, v) for j in reversed(adjacency[v]) if j != p)
    if not np.isfinite(pt).all():
        raise ValueError("nonfinite cumulative pseudotime; rescale coordinates")
    return pt, states, parents, depth, order


def _diameter(adjacency, edge_length):
    """igraph get.diameter(weighted tree) as used by monocle select_root_cell.

    igraph_diameter_dijkstra scans sources in vertex order, seeds each source
    at distance 1.0 (subtracted only at the end) and keeps the first source
    whose farthest distance is strictly larger; it returns the path source ->
    farthest vertex. The 1.0 seed changes rounding, so near-ties between the two
    diameter ends follow it. In a tree every eccentricity is attained at an
    endpoint of one diameter (a, b), so max(d(a, v), d(b, v)) locates the
    near-maximal sources in three O(n) sweeps; only those are re-walked from
    themselves with igraph's accumulation. Exact farthest-vertex ties take the
    lowest index.
    """
    a = int(np.argmax(_walk(adjacency, 0, edge_length)[0]))
    from_a = _walk(adjacency, a, edge_length)[0]
    b = int(np.argmax(from_a))
    approx = np.maximum(from_a, _walk(adjacency, b, edge_length)[0])
    top = float(approx.max())
    best, source, walk = -np.inf, None, None
    for v in np.flatnonzero(approx >= top - 1e-9 * max(abs(top), 1.0)):
        current = _walk(adjacency, int(v), edge_length, origin=1.0)
        if current[0].max() > best:
            best, source, walk = float(current[0].max()), int(v), current
    distances, parents = walk[0], walk[2]
    target = int(np.flatnonzero(distances == distances.max())[0])
    path = [target]
    while path[-1] != source:
        path.append(int(parents[path[-1]]))
    return list(reversed(path))


def _project(z, y, adjacency):
    nearest = np.argmin(_dist(z, y), axis=1)
    points = np.empty_like(z)
    source = np.empty(len(z), dtype=int)
    target = np.empty(len(z), dtype=int)
    alpha = np.empty(len(z))
    errors = np.empty(len(z))
    degenerate = 0
    for c, v in enumerate(nearest):
        candidates = []
        for neighbor in adjacency[v]:
            a, b = sorted((int(v), neighbor))
            vector = y[b] - y[a]
            denom = float(vector @ vector)
            if not np.isfinite(denom):
                raise ValueError("nonfinite projection arithmetic; rescale coordinates")
            if denom == 0:
                # Source's leaf-line projector divides by zero. Explicit extension.
                t = 0.0
            else:
                t = float((z[c] - y[a]) @ vector / denom)
                if len(adjacency[v]) != 1:
                    t = float(np.clip(t, 0, 1))
            p = y[a] + t * vector
            error = float(np.linalg.norm(z[c] - p))
            candidates.append((error, neighbor, a, b, t, p, denom == 0))
        selected = min(candidates, key=lambda item: (item[0], item[1]))
        errors[c], _, source[c], target[c], alpha[c], points[c], zero = selected
        degenerate += int(zero)
    if not np.isfinite(points).all() or not np.isfinite(errors).all():
        raise ValueError("nonfinite projection arithmetic; rescale coordinates")
    return nearest, points, source, target, alpha, errors, degenerate


def _topology(adjacency, root, edges, node_ids):
    _, _, parents, depth, order = _walk(adjacency, root, lambda a, b: 0.)
    terminals = [v for v in order if v != root and len(adjacency[v]) == 1]
    descendants = [set() for _ in adjacency]
    for v in reversed(order):
        if v in terminals:
            descendants[v].add(v)
        if parents[v] >= 0:
            descendants[parents[v]].update(descendants[v])
    segments = {}
    node_segments = {}
    rows = []
    for v in order:
        p = int(parents[v])
        if p < 0:
            continue
        if p == root or len(adjacency[p]) != 2:
            segment = f'segment_{len(rows) + 1}'
            rows.append({'branch': segment, 'start': node_ids[p], 'end': node_ids[v]})
        else:
            segment = node_segments[p]
            rows[int(segment.split('_')[-1]) - 1]['end'] = node_ids[v]
        node_segments[v] = segment
        segments[tuple(sorted((v, p)))] = segment
    return parents, depth, descendants, segments, pd.DataFrame(rows), terminals


@sctidy_io
@single_threaded
def fit_monocle2_trajectory(counts, metadata, *, ordering_genes=None,
                            gene_ids=None, cell_ids=None, min_expression=0.1, min_cells=10,
                            lower_detection_limit=0.5, dispersion_min_cells=1,
                            remove_outliers=True, count_mode='integer',
                            relative_expression=True, pseudocount=1., scaling=True,
                            dimensions=2, n_principal_points=None, max_iter=20,
                            sigma=1e-3, lambda_value=None, gamma=10., tol=1e-3,
                            random_seed=42, root_cell=None, root_state=None,
                            reverse=False, max_memory_bytes=1024**3,
                            cell_type_column='celltype', mean_expression_cutoff=0.1,
                            dispersion_threshold_multiplier=1.,
                            max_variable_genes_for_de_test=2000,
                            adjusted_p_value_cutoff=0.05, normalization_method='log',
                            residual_formula=None, asympt_disp=None, extra_pois=None):
    """Native counts -> explicit or automatic genes -> DDRTree -> ordering.

    Automatic selection is fixed-size categorical NB DE, not BEAM. No
    fallback backend or file writing. The
    memory budget applies separately to each stage (estimate, not RSS limit).
    The returned preprocessing counts stay sparse when supplied sparse.

    Parameters
    ----------
    counts : required
        Raw counts: genes x cells DataFrame, or SciPy sparse matrix with explicit
        ``gene_ids``/``cell_ids``. Passed to ``prepare_monocle2``.
    metadata : required
        Cell metadata DataFrame indexed by barcodes that exactly match the count columns.
    ordering_genes : default None
        Explicit ordering-gene IDs (skips differential testing). ``None`` selects genes
        automatically with ``select_monocle2_ordering_genes``.
    gene_ids : default None
        Gene IDs for sparse ``counts``; not allowed with a DataFrame.
    cell_ids : default None
        Cell IDs for sparse ``counts``; not allowed with a DataFrame.
    min_expression : default 0.1
        Detection threshold (``count > min_expression``) for gene filtering; see
        ``prepare_monocle2``.
    min_cells : default 10
        Genes detected in fewer cells are removed.
    lower_detection_limit : default 0.5
        Rounded-count detection threshold used for dispersion-fit eligibility.
    dispersion_min_cells : default 1
        A gene is eligible for dispersion fitting when its rounded-count detection count exceeds
        this value.
    remove_outliers : default True
        If true, Cook's-distance outlier genes are removed and the dispersion trend refitted.
    count_mode : default 'integer'
        ``'integer'`` or ``'rounded_reference'`` (accepts non-integer counts, rounded for size
        factors and dispersion). Also passed to the automatic DE step.
    relative_expression : default True
        If true, divide by size factors before transformation (and in the automatic DE response).
    pseudocount : default 1.0
        Pseudocount added before the log transform.
    scaling : default True
        If true, centre and scale each ordering gene (sample SD).
    dimensions : default 2
        Number of DDRTree reduced dimensions (integer from 1 to the smaller expression-matrix
        axis).
    n_principal_points : default None
        Number of DDRTree principal points (integer from 2 to the number of cells); ``None`` uses
        ``calculate_monocle2_n_centers(n_cells)``.
    max_iter : default 20
        Maximum DDRTree iterations.
    sigma : default 0.001
        DDRTree entropy (soft-assignment bandwidth) scale.
    lambda_value : default None
        DDRTree tree-length penalty; ``None`` uses the DDRTree default (``5 * N``).
    gamma : default 10.0
        DDRTree soft-clustering weight.
    tol : default 0.001
        DDRTree relative objective-change tolerance.
    random_seed : default 42
        Integer seed for DDRTree center initialisation.
    root_cell : default None
        Barcode used as the cell-tree root; see ``order_monocle2_cells``.
    root_state : default None
        Positive integer State from the initial ordering used to choose the root; mutually
        exclusive with ``root_cell``.
    reverse : default False
        If true, use the other end of the principal-graph diameter as root (automatic root only).
    max_memory_bytes : default 1024 ** 3
        Positive integer byte budget applied to each stage's memory estimate (preprocessing,
        DDRTree, ordering); exceeded budgets raise ``MemoryError``.
    cell_type_column : default 'celltype'
        Metadata column of categorical groups for automatic DE; also used for
        ``summary['n_cell_types']`` when present.
    mean_expression_cutoff : default 0.1
        Automatic selection: minimum mean expression for highly variable genes.
    dispersion_threshold_multiplier : default 1.0
        Automatic selection: genes need empirical dispersion >= multiplier x fitted trend.
    max_variable_genes_for_de_test : default 2000
        Automatic selection: maximum number of HVGs (highest empirical dispersion) passed to the DE
        test.
    adjusted_p_value_cutoff : default 0.05
        Automatic selection: genes with BH q below this value are selected.
    normalization_method : default 'log'
        Expression transform. ``'log'`` with no ``residual_formula`` keeps the ``prepare_monocle2``
        log path; other values (``'none'``, ``'VST'``, ``'vstExprs'``) route through
        ``prepare_monocle2_expression``.
    residual_formula : default None
        Optional metadata formula whose effects are regressed out via
        ``prepare_monocle2_expression`` before DDRTree.
    asympt_disp : default None
        VST dispersion-trend intercept; ``None`` takes ``asymptDisp`` from the fitted dispersion
        trend when available.
    extra_pois : default None
        VST dispersion-trend slope; ``None`` takes ``extraPois`` from the fitted dispersion trend
        when available.

    Returns
    -------
    dict with all keys of ``order_monocle2_cells``, plus ``feature_stats``, ``size_factors``,
    ``ordering_genes``, ``dispersion_fit``, ``preprocessing`` (the ``prepare_monocle2`` result),
    ``ddrtree`` (the fit), ``ordering_selection``, ``differential_test`` and
    ``highly_variable_genes`` (the last three ``None`` when ``ordering_genes`` is given) and
    ``summary`` (``n_cells``, ``n_genes``, ``n_cell_types``, ``n_ordering_genes``).

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_trajectory import fit_monocle2_trajectory
    >>> trajectory = fit_monocle2_trajectory(counts_df, metadata, ordering_genes=ordering_genes, root_state='1')
    """
    from sctidy.trajectory.monocle2_preprocessing import prepare_monocle2, calculate_monocle2_n_centers
    from sctidy.trajectory.ddrtree import ddrtree, _memory_estimate, _integer

    selection = None
    if ordering_genes is None:
        from sctidy.trajectory.monocle2_differential import select_monocle2_ordering_genes
        statistics = prepare_monocle2(
            counts, metadata, ordering_genes=None, gene_ids=gene_ids, cell_ids=cell_ids,
            min_expression=min_expression, min_cells=min_cells, lower_detection_limit=lower_detection_limit,
            dispersion_min_cells=dispersion_min_cells, remove_outliers=remove_outliers,
            count_mode=count_mode, relative_expression=relative_expression, pseudocount=pseudocount,
            scaling=scaling, max_memory_bytes=max_memory_bytes)
        selection = select_monocle2_ordering_genes(
            statistics, cell_type_column=cell_type_column,
            mean_expression_cutoff=mean_expression_cutoff,
            dispersion_threshold_multiplier=dispersion_threshold_multiplier,
            max_variable_genes_for_de_test=max_variable_genes_for_de_test,
            adjusted_p_value_cutoff=adjusted_p_value_cutoff,
            relative_expression=relative_expression, count_mode=count_mode)
        ordering_genes = selection['ordering_genes']
    prepared = prepare_monocle2(
        counts, metadata,
        ordering_genes=None if normalization_method != 'log' or residual_formula is not None else ordering_genes,
        gene_ids=gene_ids, cell_ids=cell_ids, min_expression=min_expression, min_cells=min_cells,
        lower_detection_limit=lower_detection_limit, dispersion_min_cells=dispersion_min_cells,
        remove_outliers=remove_outliers, count_mode=count_mode,
        relative_expression=relative_expression, pseudocount=pseudocount, scaling=scaling,
        max_memory_bytes=max_memory_bytes)
    if normalization_method != 'log' or residual_formula is not None:
        from sctidy.trajectory.monocle2_reduction import prepare_monocle2_expression
        trend = prepared['dispersion_fit'].get('coefficients') or {}
        from scipy import sparse
        transform_input = prepared['counts']
        if not sparse.issparse(transform_input):
            transform_input = pd.DataFrame(transform_input, index=prepared['gene_ids'],
                                           columns=prepared['cell_ids'])
        transformed = prepare_monocle2_expression(
            transform_input, prepared['metadata'],
            gene_ids=prepared['gene_ids'] if sparse.issparse(transform_input) else None,
            cell_ids=prepared['cell_ids'] if sparse.issparse(transform_input) else None,
            genes=ordering_genes,
            size_factors=prepared['size_factors'], normalization_method=normalization_method,
            residual_formula=residual_formula, relative_expression=relative_expression,
            pseudocount=pseudocount, scaling=scaling, max_memory_bytes=max_memory_bytes,
            asympt_disp=asympt_disp if asympt_disp is not None else trend.get('asymptDisp'),
            extra_pois=extra_pois if extra_pois is not None else trend.get('extraPois'))
        prepared.update(expression=transformed['expression'],
                        ordering_genes=transformed['expression'].index.tolist(),
                        requested_ordering_genes=list(ordering_genes),
                        diagnostics=transformed['diagnostics'],
                        reduction_preparation=transformed)
    expression = prepared['expression']
    d, n = expression.shape
    dimensions = _integer(dimensions, 'dimensions', 1, min(d, n))
    k = calculate_monocle2_n_centers(n) if n_principal_points is None else _integer(n_principal_points, 'n_principal_points', 2, n)
    fit_memory = _memory_estimate(d, n, k, dimensions)
    order_memory = 96*n*n + 256*n*k + 128*k*k + 64*dimensions*(n+k) + 256*(n+k)
    if max(fit_memory, order_memory) > max_memory_bytes:
        raise MemoryError(f'DDRTree/ordering estimated memory {max(fit_memory, order_memory)} bytes exceeds max_memory_bytes={max_memory_bytes}')
    fitted = ddrtree(expression.to_numpy(), dimensions=dimensions, n_centers=k,
                     max_iter=max_iter, sigma=sigma, lambda_value=lambda_value, gamma=gamma,
                     tol=tol, random_seed=random_seed, max_memory_bytes=max_memory_bytes)
    fitted['cell_ids'] = prepared['cell_ids'].tolist()
    result = order_monocle2_cells(fitted, prepared['metadata'], root_cell=root_cell,
                                  root_state=root_state, reverse=reverse,
                                  max_memory_bytes=max_memory_bytes)
    result.update(feature_stats=prepared['feature_stats'], size_factors=prepared['size_factors'],
                  ordering_genes=prepared['ordering_genes'], dispersion_fit=prepared['dispersion_fit'],
                  preprocessing=prepared, ddrtree=fitted,
                  ordering_selection=selection,
                  differential_test=None if selection is None else selection['differential_test'],
                  highly_variable_genes=None if selection is None else selection['highly_variable_genes'])
    # R fit_monocle2_trajectory summary (unique() counts NA as one cell type).
    result['summary'] = dict(n_cells=len(prepared['cell_ids']), n_genes=len(prepared['gene_ids']),
                             n_cell_types=int(prepared['metadata'][cell_type_column].nunique(dropna=False))
                             if cell_type_column in prepared['metadata'] else None,
                             n_ordering_genes=len(prepared['ordering_genes']))
    result['parameters'].update(n_principal_points=k, dimensions=dimensions,
                                random_seed=random_seed)
    result['diagnostics'].update(backend='native_DDRTree_joint_optimization',
                                 preprocessing=prepared['diagnostics'],
                                 estimated_ddrtree_memory_bytes=fit_memory)
    return result


@sctidy_io
@single_threaded
def run_monocle2_trajectory(data, *, source=None, cell_type_column=None, target_cells=None,
                            fraction=None, balance_samples=False, sample_column=None, rng='numpy',
                            min_cells_expressed=20, min_mean_counts=0.1, ordering_genes=None,
                            min_expression=0.1, min_cells=10, lower_detection_limit=0.5,
                            dispersion_min_cells=1, remove_outliers=True, count_mode='integer',
                            relative_expression=True, pseudocount=1., scaling=True,
                            dimensions=2, n_principal_points=None, max_iter=20, sigma=1e-3,
                            lambda_value=None, gamma=10., tol=1e-3, random_seed=42, root_cell=None,
                            root_state=None, reverse=False, max_memory_bytes=1024**3,
                            mean_expression_cutoff=0.1, dispersion_threshold_multiplier=1.,
                            max_variable_genes_for_de_test=2000, adjusted_p_value_cutoff=0.05,
                            normalization_method='log', residual_formula=None, asympt_disp=None,
                            extra_pois=None):
    """Monocle 2 trajectory from an AnnData count source: trajectory input, then ordering.

    Runs ``prepare_trajectory_input`` (optional stratified cell sampling, then the gene
    pre-filter) and passes the selected genes x cells counts and ``obs`` to
    ``fit_monocle2_trajectory``; the result equals that manual chain with the same arguments.
    As in r_scripts ``build_trajectory_input_from_seurat`` -> ``run_monocle_trajectory``, the
    gene pre-filter is on by default and Monocle 2's own ``min_expression``/``min_cells``
    filter is applied after it. Cells are not sampled unless ``target_cells`` or ``fraction``
    is given. ``data`` is not modified and nothing is saved. The result can be passed directly
    to ``prepare_monocle_trajectory`` or the Monocle plot functions.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` with raw counts in ``source``; ``obs`` is the cell metadata.
    source : default None
        Count matrix: ``'X'`` or ``'layer:<name>'``. ``None`` picks the source registered as raw
        counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only
        counts source (the object default from ``set_default_source`` chooses among several); it
        raises when there is none.
    cell_type_column : default None
        ``obs`` column of cell groups: strata for cell sampling (``prepare_trajectory_input``
        ``groupby``) and the groups of the automatic ordering-gene test. ``None`` uses the active
        identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters``
        or ``run_samples_clustering``) and raises when none is recorded.
    target_cells : default None
        Cells to keep, forwarded to ``downsample_cells``; ``None`` with ``fraction=None`` keeps all
        cells (R ``build_trajectory_input_from_seurat`` uses 6000).
    fraction : default None
        Forwarded to ``downsample_cells``.
    balance_samples : default False
        Forwarded to ``downsample_cells``; requires ``target_cells``.
    sample_column : default None
        Forwarded to ``downsample_cells``.
    rng : default 'numpy'
        Forwarded to ``downsample_cells``: ``'numpy'`` or ``'r'``.
    min_cells_expressed : default 20
        Gene pre-filter: genes need counts > 0 in at least this many cells (R default 20);
        forwarded to ``build_trajectory_input``.
    min_mean_counts : default 0.1
        Gene pre-filter: minimum mean count (R default 0.1); forwarded to
        ``build_trajectory_input``.
    ordering_genes : default None
        Explicit ordering-gene IDs (skips differential testing). ``None`` selects genes
        automatically with ``select_monocle2_ordering_genes``.
    min_expression : default 0.1
        Detection threshold (``count > min_expression``) for gene filtering; see
        ``prepare_monocle2``.
    min_cells : default 10
        Genes detected in fewer cells are removed.
    lower_detection_limit : default 0.5
        Rounded-count detection threshold used for dispersion-fit eligibility.
    dispersion_min_cells : default 1
        A gene is eligible for dispersion fitting when its rounded-count detection count exceeds
        this value.
    remove_outliers : default True
        If true, Cook's-distance outlier genes are removed and the dispersion trend refitted.
    count_mode : default 'integer'
        ``'integer'`` or ``'rounded_reference'`` (accepts non-integer counts, rounded for size
        factors and dispersion). Also passed to the automatic DE step.
    relative_expression : default True
        If true, divide by size factors before transformation (and in the automatic DE response).
    pseudocount : default 1.0
        Pseudocount added before the log transform.
    scaling : default True
        If true, centre and scale each ordering gene (sample SD).
    dimensions : default 2
        Number of DDRTree reduced dimensions (integer from 1 to the smaller expression-matrix
        axis).
    n_principal_points : default None
        Number of DDRTree principal points (integer from 2 to the number of cells); ``None`` uses
        ``calculate_monocle2_n_centers(n_cells)``.
    max_iter : default 20
        Maximum DDRTree iterations.
    sigma : default 0.001
        DDRTree entropy (soft-assignment bandwidth) scale.
    lambda_value : default None
        DDRTree tree-length penalty; ``None`` uses the DDRTree default (``5 * N``).
    gamma : default 10.0
        DDRTree soft-clustering weight.
    tol : default 0.001
        DDRTree relative objective-change tolerance.
    random_seed : default 42
        Integer seed for both cell sampling (``downsample_cells``) and DDRTree center
        initialisation.
    root_cell : default None
        Barcode used as the cell-tree root; see ``order_monocle2_cells``.
    root_state : default None
        Positive integer State from the initial ordering used to choose the root; mutually
        exclusive with ``root_cell``.
    reverse : default False
        If true, use the other end of the principal-graph diameter as root (automatic root only).
    max_memory_bytes : default 1024 ** 3
        Positive integer byte budget applied to each stage's memory estimate (preprocessing,
        DDRTree, ordering); exceeded budgets raise ``MemoryError``.
    mean_expression_cutoff : default 0.1
        Automatic selection: minimum mean expression for highly variable genes.
    dispersion_threshold_multiplier : default 1.0
        Automatic selection: genes need empirical dispersion >= multiplier x fitted trend.
    max_variable_genes_for_de_test : default 2000
        Automatic selection: maximum number of HVGs (highest empirical dispersion) passed to the DE
        test.
    adjusted_p_value_cutoff : default 0.05
        Automatic selection: genes with BH q below this value are selected.
    normalization_method : default 'log'
        Expression transform. ``'log'`` with no ``residual_formula`` keeps the ``prepare_monocle2``
        log path; other values (``'none'``, ``'VST'``, ``'vstExprs'``) route through
        ``prepare_monocle2_expression``.
    residual_formula : default None
        Optional metadata formula whose effects are regressed out via
        ``prepare_monocle2_expression`` before DDRTree.
    asympt_disp : default None
        VST dispersion-trend intercept; ``None`` takes ``asymptDisp`` from the fitted dispersion
        trend when available.
    extra_pois : default None
        VST dispersion-trend slope; ``None`` takes ``extraPois`` from the fitted dispersion trend
        when available.

    Returns
    -------
    dict with every key of ``fit_monocle2_trajectory``, plus ``trajectory_input`` (``source``,
    ``sampling`` and ``gene_filter`` records, ``n_cells``, ``n_genes`` of the prepared counts).

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_trajectory import run_monocle2_trajectory
    >>> trajectory = run_monocle2_trajectory(adata, source='layer:counts', cell_type_column='celltype', root_state=1)
    """
    cell_type_column = resolve_groupby(data, cell_type_column, name='cell_type_column',
                                       caller='run_monocle2_trajectory')
    import warnings
    from scipy import sparse
    from sctidy.trajectory.inputs import prepare_trajectory_input, _adata, _matrix
    from sctidy.core._sources import COUNTS, resolve_source

    source = resolve_source(_adata(data)[0], source, COUNTS)
    with warnings.catch_warnings():
        # Only the counts and obs of the intermediate subset are used; its inherited
        # embeddings/graphs are discarded, so the subset reassessment warning does not apply.
        warnings.filterwarnings('ignore', message='subset inherits representations and induced graphs;',
                                category=UserWarning)
        prepared = prepare_trajectory_input(
            data, source=source, groupby=cell_type_column, target_cells=target_cells,
            fraction=fraction, balance_samples=balance_samples, sample_column=sample_column,
            random_seed=random_seed, min_cells_expressed=min_cells_expressed,
            min_mean_counts=min_mean_counts, rng=rng)
    adata, _ = _adata(prepared)
    matrix = _matrix(adata, source)
    gene_ids = adata.var_names.astype(str).tolist()
    cell_ids = adata.obs_names.astype(str).tolist()
    if sparse.issparse(matrix):
        counts = sparse.csr_matrix(matrix.T)
        id_options = dict(gene_ids=gene_ids, cell_ids=cell_ids)
    else:
        counts = pd.DataFrame(np.asarray(matrix).T, index=gene_ids, columns=cell_ids)
        id_options = {}
    metadata = adata.obs.copy(deep=True)
    metadata.index = pd.Index(cell_ids)
    result = fit_monocle2_trajectory(
        counts, metadata, **id_options, ordering_genes=ordering_genes,
        min_expression=min_expression, min_cells=min_cells,
        lower_detection_limit=lower_detection_limit, dispersion_min_cells=dispersion_min_cells,
        remove_outliers=remove_outliers, count_mode=count_mode,
        relative_expression=relative_expression, pseudocount=pseudocount,
        scaling=scaling, dimensions=dimensions, n_principal_points=n_principal_points,
        max_iter=max_iter, sigma=sigma, lambda_value=lambda_value, gamma=gamma, tol=tol,
        random_seed=random_seed, root_cell=root_cell, root_state=root_state, reverse=reverse,
        max_memory_bytes=max_memory_bytes, cell_type_column=cell_type_column,
        mean_expression_cutoff=mean_expression_cutoff,
        dispersion_threshold_multiplier=dispersion_threshold_multiplier,
        max_variable_genes_for_de_test=max_variable_genes_for_de_test,
        adjusted_p_value_cutoff=adjusted_p_value_cutoff,
        normalization_method=normalization_method, residual_formula=residual_formula,
        asympt_disp=asympt_disp, extra_pois=extra_pois)
    result['trajectory_input'] = {
        'source': source,
        'sampling': dict(_registry.section(adata, _registry.SAMPLING)),
        'gene_filter': dict(_registry.section(adata, _registry.TRAJECTORY_INPUT)),
        'n_cells': int(adata.n_obs),
        'n_genes': int(adata.n_vars),
    }
    return result


def _merge_ordering(trajectory, ordered):
    """Overlay newly computed ordering fields without writing into the previous fit."""
    if trajectory is None:
        return ordered
    for key in ('parameters', 'diagnostics'):
        ordered[key] = {**trajectory.get(key, {}), **ordered[key]}
    return {**trajectory, **ordered}


@sctidy_io
@single_threaded
def order_monocle2_cells(ddrtree_result, metadata=None, *, cell_ids=None,
                         root_cell=None, root_state=None, reverse=False,
                         max_memory_bytes=1024**3):
    """Order a fitted DDRTree result without fitting or saving anything.

    Z is dimensions x cells, Y dimensions x principal vertices; edges is an
    explicit zero-based tree edge list (not stree's squared weights). cell_ids
    is required here or in ddrtree_result and describes Z's column order.
    Metadata is matched by barcode. Return a named dict of inspectable tables.

    State reproduces principal-DFS nearest-vertex mapping from orderCells;
    cell_tree_State exposes the separate projected-cell DFS partition.
    See docs/MONOCLE2_PYTHON_CORE.md for intentional root/tie/zero-edge policies.

    Parameters
    ----------
    ddrtree_result : required
        Mapping with ``Z`` (dimensions x cells), ``Y`` (dimensions x principal points) and
        ``edges`` (K-1 x 2 zero-based tree edges), or a complete ``fit_monocle2_trajectory`` /
        ``run_monocle2_trajectory`` result with the fitted tree under ``ddrtree``.
    metadata : default None
        Required for raw DDRTree; defaults to ``preprocessing['metadata']`` for a complete
        trajectory. DataFrame indexed by unique barcodes exactly matching ``cell_ids`` (any order);
        original columns that collide with generated ones are renamed to ``metadata:<name>``.
    cell_ids : default None
        Barcodes in ``Z`` column order; required here or as ``ddrtree_result['cell_ids']`` (both
        must agree if given).
    root_cell : default None
        Existing barcode used as the exact cell-tree root (pseudotime 0); its nearest principal
        point roots the principal graph. Cannot be combined with ``root_state``.
    root_state : default None
        Positive integer State from this call's initial (default) ordering used to choose the root,
        as in Monocle 2 ``select_root_cell``.
    reverse : default False
        Boolean; if true, use the other endpoint of the principal-graph diameter. Only allowed with
        automatic root selection.
    max_memory_bytes : default 1024 ** 3
        Positive integer byte budget for the ordering memory estimate; exceeded budgets raise
        ``MemoryError``.

    Returns
    -------
    dict with ``cells`` (metadata plus ``cell_id``, coordinates, ``Pseudotime``, ``State``,
    ``initial_State``, ``cell_tree_State``, ``branch``, ``projection_error``, ``parent``,
    ``geometric_pseudotime``), ``nodes``, ``edges``, ``projections``, ``cell_tree``, ``branches``,
    ``lineage_membership``, ``trajectory_graph``, ``parameters`` and ``diagnostics``. For a
    complete trajectory, returns a new complete dict with ordering replaced, parameters and
    diagnostics merged, and all other fields (including preprocessing, DDRTree, tests and summary)
    retained without refitting or mutating the input.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_trajectory import order_monocle2_cells
    >>> ordered = order_monocle2_cells(ddrtree_result, metadata, cell_ids=cell_ids)
    >>> traj = order_monocle2_cells(traj, root_state=3)
    """
    trajectory = None
    if isinstance(ddrtree_result, Mapping) and 'ddrtree' in ddrtree_result:
        trajectory = ddrtree_result
        ddrtree_result = trajectory['ddrtree']
        preprocessing = trajectory.get('preprocessing')
        if metadata is None and isinstance(preprocessing, Mapping):
            metadata = preprocessing.get('metadata')
    if not isinstance(ddrtree_result, Mapping) or not {'Z', 'Y', 'edges'} <= ddrtree_result.keys():
        raise ValueError("ddrtree_result requires Z, Y and edges")
    if not isinstance(reverse, (bool, np.bool_)):
        raise ValueError("reverse must be boolean")
    if root_cell is not None and root_state is not None:
        raise ValueError("supply root_cell or root_state, not both")
    if reverse and (root_cell is not None or root_state is not None):
        raise ValueError("reverse only applies to automatic root selection")
    if (isinstance(max_memory_bytes, (bool, np.bool_)) or
            not isinstance(max_memory_bytes, (int, np.integer)) or max_memory_bytes < 1):
        raise ValueError("max_memory_bytes must be a positive integer")
    zraw = _real_matrix(ddrtree_result['Z'], 'Z')
    yraw = _real_matrix(ddrtree_result['Y'], 'Y')
    d, n = zraw.shape
    k = yraw.shape[1]
    if d < 1 or n < 2 or k < 2 or yraw.shape[0] != d:
        raise ValueError("Z/Y dimensions must agree; at least two cells and two vertices required")
    # Includes quadratic distance buffers, the complete igraph MST graph and
    # worst-case long lineage table.
    estimated_memory = 96*n*n + 256*n*k + 128*k*k + 64*d*(n+k) + 256*(n+k)
    if estimated_memory > max_memory_bytes:
        raise MemoryError(f"ordering estimated memory {estimated_memory} bytes exceeds max_memory_bytes={max_memory_bytes}")
    if not np.isfinite(zraw).all() or not np.isfinite(yraw).all():
        raise ValueError("Z and Y must be finite real matrices")
    if cell_ids is None:
        cell_ids = ddrtree_result.get('cell_ids')
    if cell_ids is None:
        raise ValueError("cell_ids must explicitly describe Z column order")
    ids = _ids(cell_ids, 'cell_ids')
    if len(ids) != n:
        raise ValueError("cell_ids length must equal Z column count")
    if 'cell_ids' in ddrtree_result and not ids.equals(_ids(ddrtree_result['cell_ids'], 'result cell_ids')):
        raise ValueError("cell_ids conflicts with result cell_ids")
    if not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique:
        raise ValueError("metadata must be a DataFrame with unique columns")
    meta_ids = _ids(metadata.index, 'metadata index')
    if set(meta_ids) != set(ids):
        raise ValueError("metadata barcodes must match cell_ids exactly")
    if root_cell is not None and (not isinstance(root_cell, str) or root_cell not in ids):
        raise ValueError("root_cell must be an existing barcode")
    if root_state is not None and (isinstance(root_state, (bool, np.bool_)) or
            not isinstance(root_state, (int, np.integer)) or root_state < 1):
        raise ValueError("root_state must be a positive integer from initial ordering")
    edges = _validate_tree(ddrtree_result['edges'], k)
    z, y = zraw.T.astype(float, copy=True), yraw.T.astype(float, copy=True)
    adjacency = _adjacency(k, edges)
    lengths = {tuple(e): float(np.linalg.norm(y[e[0]] - y[e[1]])) for e in edges}
    if not np.isfinite(list(lengths.values())).all():
        raise ValueError("nonfinite edge lengths; rescale coordinates")
    length = lambda a, b: lengths[tuple(sorted((a, b)))]
    nearest, points, src, dst, alpha, errors, degenerate = _project(z, y, adjacency)
    distances = _dist(points, points)
    nonzero = distances[distances > 0]
    if not nonzero.size:
        raise ValueError("all projections coincide: source min-nonzero offset is undefined; ordering unassessable")
    offset = float(nonzero.min())
    del nonzero
    distances += offset
    np.fill_diagonal(distances, 0.)
    if not np.isfinite(distances).all():
        raise ValueError("nonfinite offset distances; rescale coordinates")
    cell_edges = _dense_mst(distances)
    cell_adj = _adjacency(n, cell_edges)
    cell_length = lambda a, b: float(distances[a, b])
    principal_diameter = _diameter(adjacency, length)
    initial_node = principal_diameter[0]

    def source_cell_root(node, backwards=False):
        candidates = [i for i in range(n) if nearest[i] == node and len(cell_adj[i]) == 1]
        if candidates:
            return candidates[0], 'first_cell_tree_leaf_at_principal_root'
        path = _diameter(cell_adj, cell_length)
        return (path[-1] if backwards else path[0]), 'cell_tree_weighted_diameter_fallback'

    initial_cell, _ = source_cell_root(initial_node)
    initial_pt = _walk(cell_adj, initial_cell, cell_length)[0]
    initial_states = _walk(adjacency, initial_node, length)[1][nearest]
    selected_state_cell = None
    if root_cell is not None:
        root = int(ids.get_loc(root_cell))
        root_node = int(nearest[root])
        root_strategy = 'explicit_barcode_exact_cell_root'
    elif root_state is not None:
        candidates = np.flatnonzero(initial_states == root_state)
        if not len(candidates):
            raise ValueError("root_state selects no cells in this call's initial ordering")
        local_dp = _dist(z[candidates], z[candidates])
        local_tree = _dense_mst(local_dp)
        local_path = _diameter(_adjacency(len(candidates), local_tree), lambda a, b: float(local_dp[a, b]))
        candidates = candidates[local_path]
        values = initial_pt[candidates]
        choose = np.argmin(values) if initial_states[initial_cell] == root_state else np.argmax(values)
        selected_state_cell = int(candidates[choose])
        root_node = int(nearest[selected_state_cell])
        root, root_strategy = source_cell_root(root_node)
        root_strategy = 'initial_State_local_Z_MST_diameter_then_' + root_strategy
    else:
        root_node = principal_diameter[-1] if reverse else initial_node
        root, root_strategy = source_cell_root(root_node, reverse)
    pt, cell_states, cell_parents, hops, _ = _walk(cell_adj, root, cell_length)
    _, node_states, _, _, _ = _walk(adjacency, root_node, length)
    states = initial_states if root_state is not None else node_states[nearest]
    node_ids = np.array([f'Y_{v + 1}' for v in range(k)])
    parents, depth, descendants, segments, branch_table, terminals = _topology(adjacency, root_node, edges, node_ids)
    branches, membership = [], []
    for c, (a, b, t) in enumerate(zip(src, dst, alpha)):
        # Junction projections belong to every downstream lineage, not one leaf.
        endpoint = int(a) if t == 0 else int(b) if t == 1 else None
        distal = int(a) if depth[a] > depth[b] else int(b)
        member_node = distal if endpoint is None else endpoint
        if endpoint is not None and (endpoint == root_node or len(adjacency[endpoint]) > 2):
            branch = 'junction:' + node_ids[endpoint]
        else:
            branch = segments[tuple(sorted((int(a), int(b))))]
        branches.append(branch)
        membership.extend((ids[c], node_ids[leaf]) for leaf in sorted(descendants[member_node]))
    cells = metadata.loc[ids].copy(deep=True)
    generated = {'cell_id': ids.to_numpy(), 'Pseudotime': pt, 'State': states,
                 'initial_State': initial_states, 'cell_tree_State': cell_states,
                 'branch': branches, 'projection_error': errors,
                 'parent': [None if p < 0 else ids[p] for p in cell_parents],
                 'geometric_pseudotime': np.maximum(0., pt - hops * offset)}
    for axis in range(d):
        generated['x' if axis == 0 else 'y' if axis == 1 else f'dim_{axis+1}'] = z[:, axis]
    renames = {}
    for column in generated:
        if column in cells:
            name = f'metadata:{column}'
            while name in cells or name in generated:
                name = 'metadata:' + name
            cells.rename(columns={column: name}, inplace=True)
            renames[column] = name
    for column, values in generated.items():
        cells[column] = values
    nodes = pd.DataFrame({'degree': [len(a) for a in adjacency], 'State': node_states,
                          'node_type': ['leaf' if len(a) == 1 else 'branch' if len(a) > 2 else 'principal_point' for a in adjacency]},
                         index=pd.Index(node_ids, name='node_id'))
    projections = pd.DataFrame({'nearest_vertex': node_ids[nearest], 'source': node_ids[src],
                                 'target': node_ids[dst], 'alpha': alpha,
                                 'projection_error': errors}, index=ids.copy())
    for axis in range(d):
        name = 'x' if axis == 0 else 'y' if axis == 1 else f'dim_{axis+1}'
        nodes[name] = y[:, axis]
        projections[name] = points[:, axis]
    principal_edges = pd.DataFrame({'source': node_ids[edges[:, 0]], 'target': node_ids[edges[:, 1]],
                                    'length': [length(a, b) for a, b in edges],
                                    'branch': [segments[tuple(e)] for e in edges]})
    cell_tree = pd.DataFrame({'source': ids.to_numpy()[cell_edges[:, 0]],
                              'target': ids.to_numpy()[cell_edges[:, 1]],
                              'length': [max(0., distances[a, b] - offset) for a, b in cell_edges],
                              'ordering_distance': [distances[a, b] for a, b in cell_edges]})
    ordered = {'cells': cells, 'nodes': nodes, 'edges': principal_edges,
            'projections': projections, 'cell_tree': cell_tree, 'branches': branch_table,
            'lineage_membership': pd.DataFrame(membership, columns=['cell_id', 'terminal_node']),
            'trajectory_graph': {'principal_root': node_ids[root_node], 'cell_root': ids[root],
                                 'initial_principal_root': node_ids[initial_node], 'initial_cell_root': ids[initial_cell],
                                 'terminal_nodes': node_ids[terminals].tolist(),
                                 'principal_branch_nodes': node_ids[[len(a) > 2 for a in adjacency]].tolist(),
                                 'principal_components': 1, 'cell_components': 1},
            'parameters': {'root_cell': root_cell, 'root_state': root_state, 'reverse': bool(reverse),
                           'cell_ids': ids.tolist(), 'max_memory_bytes': int(max_memory_bytes),
                           'distance_offset': offset, 'pseudotime_normalized': False},
            'diagnostics': {'algorithm': 'Monocle2_DDRTree_ordering_independent_reimplementation',
                            'root_strategy': root_strategy, 'root_is_biological_claim': False,
                            'selected_root_state_cell': None if selected_state_cell is None else ids[selected_state_cell],
                            'state_semantics': 'principal_DFS_mapped_by_nearest_vertex; initial_states_retained_for_root_state',
                            'cell_tree_state_semantics': 'global_counter_DFS_on_projected_cell_MST',
                            'metadata_renames': renames, 'estimated_memory_bytes': estimated_memory,
                            'zero_length_principal_edges': sum(v == 0 for v in lengths.values()),
                            'degenerate_projection_count': degenerate,
                            'r_strict_equivalence': 'not_claimed',
                            'tie_policy': 'input_index_order; canonical_undirected_edges; igraph_Prim (R minimum.spanning.tree)',
                            'cell_mst_shortcut_risk': 'Euclidean projected-cell MST may connect nearby distinct principal branches',
                            'intentional_deviations': ['exact explicit barcode root', 'igraph get.diameter root rule; exact distance ties take the lowest index',
                                                      'zero-length edges retained; zero-length leaf line projects to endpoint',
                                                      'all-coincident projections rejected; no index-as-cell fallback',
                                                      'root_state cell-tree fallback uses diameter, avoiding source graph-type ambiguity']}}
    return _merge_ordering(trajectory, ordered)
