"""Bounded Monocle2 ICA polygonal reconstruction (PQ tree), not a principal graph.

Independent translation of order_cells.R PQ helpers (Monocle, Artistic-2.0).
Input is a fixed cells x ICA-components DataFrame or an ICA reduction result.
"""
from __future__ import annotations
import hashlib
import itertools
import math
import numpy as np
import pandas as pd
import igraph as ig
from scipy.spatial.distance import pdist, squareform
from sctidy.trajectory.monocle2_trajectory import _merge_ordering
from sctidy.trajectory.monocle2_preprocessing import _ids, _integer, _flag
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

__all__ = ['order_monocle2_ica_cells']


def _orient_levels(levels, dist):
    """Exact Q endpoint DP; private pure kernel exposed for exhaustive audits."""
    if len(levels) <= 1:
        return levels, 0.
    best = None
    # Preserve FF, FR, RF, RR endpoint preference from source.
    for start, end in ((0, 0), (0, 1), (1, 0), (1, 1)):
        costs = [float('inf'), float('inf')]
        costs[start] = 0.
        traces = []
        for a, b in zip(levels[:-1], levels[1:]):
            nxt, trace = [], []
            for direction in (0, 1):
                vals = [costs[k] + dist[a[-1] if k == 0 else a[0],
                                       b[0] if direction == 0 else b[-1]]
                        for k in (0, 1)]
                k = int(np.argmin(vals))
                nxt.append(vals[k]); trace.append(k)
            costs = nxt; traces.append(trace)
        ds = [end]
        for trace in reversed(traces):
            ds.append(trace[ds[-1]])
        ds.reverse()
        candidate = ([a if d == 0 else a[::-1] for a, d in zip(levels, ds)], costs[end])
        if best is None or candidate[1] < best[1]:
            best = candidate
    return best


@sctidy_io
@single_threaded
def order_monocle2_ica_cells(embedding, metadata=None, *, n_paths=None,
        root_cell=None, root_state=None, previous=None, reverse=False,
        max_permutations=100000, max_nodes=2000, max_memory_bytes=1024**3):
    """Build explicit complete-distance MST -> PQ tree -> cell ordering tree.

    P permutations are exhaustive; Q child directions use endpoint-cost dynamic
    programming. No greedy fallback. root_cell is a barcode, not a vertex ID.
    root_state requires a prior result and follows source candidate-diameter/PT
    selection. reverse fixes direction explicitly (source orderCells neglected
    forwarding reverse_main_path). Ties retain input order where possible.

    Parameters
    ----------
    embedding : required
        Cells x ICA-components DataFrame, or a ``reduce_monocle2_dimension`` result with
        ``method='ICA'``, or a prior ``ICA_PQ`` result to reuse its embedding and MST and preserve
        extra fields.
    metadata : default None
        Optional cell metadata matching the embedding barcodes; taken from the reduction result
        when ``embedding`` is a dict.
    n_paths : default None
        Number of Q branches (largest diameter first) used to form the ordering; must not exceed
        the Q branches constructed. ``None`` inherits the saved path count or uses 1; explicit
        ``1`` selects one path. For a changed or unverifiable MST or coordinates, pass the original
        embedding to refit.
    root_cell : default None
        Barcode used as root; the reconstructed cell tree is rerooted at it. Cannot be combined
        with ``root_state``.
    root_state : default None
        State value from ``previous`` used to choose the root as in Monocle 2 (candidate diameter
        and pseudotime). Requires ``previous``.
    previous : default None
        Earlier result dict of this function (needs ``ordering``), used with ``root_state``;
        defaults to the supplied ``ICA_PQ`` result.
    reverse : default False
        If true, reverse the main-path direction; with an explicit root, start from the farthest
        endpoint instead.
    max_permutations : default 100000
        Total budget of P-node permutations; exceeding it raises.
    max_nodes : default 2000
        Maximum number of cells accepted (at least 2).
    max_memory_bytes : default 1024 ** 3
        Positive integer byte budget for the working-memory estimate; exceeded budgets raise
        ``MemoryError``.

    Returns
    -------
    dict with ``method`` (``'ICA_PQ'``), ``embedding``, ``metadata``, ``ordering``
    (``original_id``, ``State``, ``Pseudotime``, ``parent``), ``root_cell``, ``mst``,
    ``mst_edges``, ``cell_ordering_tree``, ``cell_ordering_edges``, ``pq_nodes``, ``pq_root``,
    ``selected_q_nodes``, ``branch_orderings``, ``lineages``, ``principal_graph`` (``None``),
    ``parameters`` and ``diagnostics``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_ica_ordering import order_monocle2_ica_cells
    >>> ica_ordering = order_monocle2_ica_cells(ica_reduction, root_cell='AAACCTGAGCATCATC-1')
    """
    prior = None
    if isinstance(embedding, dict):
        if embedding.get('method') == 'ICA_PQ':
            prior = embedding
            if not isinstance(prior.get('parameters'), dict) or 'n_paths' not in prior['parameters']:
                raise ValueError('incomplete ICA parameters; recompute from the original embedding')
            if previous is None:
                previous = prior
        elif embedding.get('method') != 'ICA':
            raise ValueError('PQ ordering is ICA-only, not DDRTree/PCA/tSNE')
        if metadata is None:
            metadata = embedding.get('metadata')
        embedding = embedding.get('embedding')
    if not isinstance(embedding, pd.DataFrame):
        raise ValueError('embedding must be a cells x ICA components DataFrame')
    ids = _ids(embedding.index, 'embedding cells')
    x = embedding.to_numpy()
    n = len(ids)
    if n_paths is None:
        n_paths = prior['parameters']['n_paths'] if prior is not None else 1
    paths = _integer(n_paths, 'n_paths', 1)
    limit = _integer(max_permutations, 'max_permutations', 1)
    nodes = _integer(max_nodes, 'max_nodes', 2)
    budget = _integer(max_memory_bytes, 'max_memory_bytes', 1)
    rev = _flag(reverse, 'reverse')
    if n < 2 or n > nodes:
        raise ValueError('require 2 <= n_cells <= max_nodes')
    if x.shape[1] < 1 or x.dtype.kind not in 'iuf' or not np.isfinite(x).all():
        raise ValueError('embedding must be finite real nonboolean')
    # Includes dense distances, explicit Python/igraph complete edges, PQ/DP.
    estimate = 256*n*n + 1024**2
    if estimate > budget:
        raise MemoryError(f'estimated PQ working memory {estimate} exceeds budget {budget}')
    if metadata is None:
        meta = pd.DataFrame(index=ids)
    elif not isinstance(metadata, pd.DataFrame) or not metadata.columns.is_unique or set(_ids(metadata.index, 'metadata cells')) != set(ids):
        raise ValueError('metadata must match embedding barcodes with unique columns')
    else:
        meta = metadata.loc[ids].copy(deep=True)
    dist = squareform(pdist(x.astype(float)))
    if not np.isfinite(dist).all():
        raise ValueError('distance overflow')
    if prior is not None:
        mst = prior.get('mst')
        stale = 'stale ICA MST; recompute from the original embedding'
        if (not isinstance(mst, ig.Graph) or mst.is_directed() or not mst.is_tree()
                or 'name' not in mst.vs.attributes() or mst.vs['name'] != list(ids)
                or 'weight' not in mst.es.attributes()):
            raise ValueError(stale)
        mst = mst.copy()
    else:
        pairs = list(itertools.combinations(range(n), 2))
        complete = ig.Graph(n=n, edges=pairs, directed=False)
        complete.vs['name'] = list(ids)
        complete.es['weight'] = [float(dist[i, j]) for i, j in pairs]
        mst = complete.spanning_tree(weights='weight')
        del complete, pairs
    digest = hashlib.sha256(np.asarray(x, dtype='<f8').tobytes())
    digest.update(np.asarray(mst.get_edgelist(), dtype='<i8').tobytes())
    digest.update(np.asarray(mst.es['weight'], dtype='<f8').tobytes())
    fingerprint = digest.hexdigest()
    if prior is not None and prior.get('mst_fingerprint') != fingerprint:
        raise ValueError(stale)
    if root_cell is not None and root_state is not None:
        raise ValueError('provide root_cell or root_state, not both')
    if root_state is not None:
        if not isinstance(previous, dict) or 'ordering' not in previous:
            raise ValueError('root_state requires previous ordering result')
        old = previous['ordering'].reindex(ids)
        if old[['State', 'Pseudotime']].isna().any().any():
            raise ValueError('previous ordering must contain all current barcodes')
        candidates = np.flatnonzero(np.asarray(old.State == root_state))
        if not len(candidates):
            raise ValueError('unknown root_state')
        if len(candidates) > 1:
            # Source constructs a fresh complete-distance MST of candidate cells.
            cg = ig.Graph.Full(len(candidates))
            cg.es['weight'] = [dist[candidates[e.source], candidates[e.target]] for e in cg.es]
            candidates = candidates[cg.spanning_tree(weights='weight').get_diameter(weights='weight')]
        prior_root = previous.get('root_cell')
        keep_root = prior_root in ids and old.loc[prior_root, 'State'] == root_state
        pt = old.iloc[candidates].Pseudotime.to_numpy()
        root_cell = ids[candidates[np.argmin(pt) if keep_root else np.argmax(pt)]]
    if root_cell is not None and root_cell not in ids:
        raise ValueError('unknown root_cell barcode')
    requested_root = root_cell is not None or root_state is not None
    if root_cell is None:
        diam = mst.get_diameter(weights='weight')
        root_cell = ids[diam[0]]  # Reverse reconstructed main path once, not twice.
    root_index = ids.get_loc(root_cell)
    pq = []
    work = 0

    def new(kind, children=None, cell=None, diameter=None):
        idx = len(pq)
        if idx >= 4*nodes:
            raise ValueError('PQ node budget exceeded')
        pq.append(dict(node=idx, type=kind, children=children or [], cell=cell,
                       diam_path_len=diameter))
        return idx

    def build(g, root=None):
        q = new('Q')
        if root is None:
            diameter = g.get_diameter(weights=None)
        else:
            # Source chooses maximum number of vertices, not weighted distance.
            shortest = g.get_shortest_paths(root, to=list(range(g.vcount())), weights=None)
            diameter = max(shortest, key=len)
        pq[q]['diam_path_len'] = len(diameter)
        decisive = [v for v in diameter if g.degree(v) > 2]
        if decisive and not (g.degree(diameter[0]) == 1 and g.degree(diameter[-1]) == 1):
            diameter = diameter[diameter.index(decisive[0]):diameter.index(decisive[-1])+1]
        remaining = g.copy()
        remaining.delete_vertices(diameter)
        for v in diameter:
            cell = g.vs[v]['original']
            if g.degree(v) > 2:
                p = new('P')
                pq[q]['children'].append(p)
                pq[p]['children'].append(new('leaf', cell=cell))
                for neighbor in sorted(g.neighbors(v)):
                    original = g.vs[neighbor]['original']
                    if original not in remaining.vs['original']:
                        continue
                    r = remaining.vs['original'].index(original)
                    component = remaining.subcomponent(r)
                    sub = remaining.induced_subgraph(component)
                    child = build(sub) if sub.ecount() else new('leaf', cell=original)
                    pq[p]['children'].append(child)
            else:
                pq[q]['children'].append(new('leaf', cell=cell))
        return q

    mst.vs['original'] = list(range(n))
    try:
        top = build(mst, root_index)
    except RecursionError as exc:
        raise ValueError('PQ recursion depth exceeded; reduce input node count') from exc

    def directions(levels):
        return _orient_levels(levels, dist)

    qnodes = [i for i, p in enumerate(pq) if p['type'] == 'Q']
    selected = sorted(qnodes, key=lambda i: -pq[i]['diam_path_len'])[:paths]
    if paths > len(qnodes):
        raise ValueError('n_paths exceeds Q branches constructed by PQ algorithm')
    parent = {c: i for i, p in enumerate(pq) for c in p['children']}
    selected_set = set(selected)
    if top not in selected_set:
        raise ValueError('source PQ branch selection excludes main Q root; unsupported topology')
    branch_children = {i: [] for i in selected}
    for child in selected:
        if child == top:
            continue
        p = parent.get(child)
        ancestor = parent.get(p)
        if p is None or pq[p]['type'] != 'P' or ancestor not in selected_set:
            raise ValueError('source PQ selection has disconnected nested branches; unsupported topology')
        branch_children[ancestor].append(child)

    def extract(node):
        nonlocal work
        p = pq[node]
        if p['type'] == 'leaf':
            return [p['cell']]
        levels = [extract(c) for c in p['children'] if c not in selected_set]
        if not levels:
            raise ValueError('empty source PQ branch')
        if p['type'] == 'P':
            count = math.factorial(len(levels))
            if work + count > limit:
                raise ValueError(f'P-node permutation budget exceeded: need {work+count}, max_permutations={limit}')
            work += count
            best = None
            for perm in itertools.permutations(levels):
                candidate = directions(list(perm))
                if best is None or candidate[1] < best[1]:
                    best = candidate
            levels = best[0]
        else:
            levels = directions(levels)[0]
        return [cell for level in levels for cell in level]

    try:
        branch_orders = {q: extract(q) for q in selected}
    except RecursionError as exc:
        raise ValueError('PQ ordering recursion depth exceeded') from exc
    edges = []
    vertex_order = []

    def connect(q, backwards=False):
        order = branch_orders[q]
        vertex_order.extend(order)
        directed = order[::-1] if backwards else order
        edges.extend(zip(directed[:-1], directed[1:]))
        for child in branch_children[q]:
            co = branch_orders[child]
            hd = dist[co[0], order]; td = dist[co[-1], order]
            backward = td.min() < hd.min()
            anchor = order[int(np.argmin(td if backward else hd))]
            child_root = connect(child, backward)
            edges.append((anchor, child_root))
        return directed[0]

    # For an explicit barcode, source uses it to construct the backbone; it need
    # not remain the polygonal endpoint. Reroot the reconstructed cell tree below
    # to make the public barcode entry unambiguous, without replacing PQ ordering.
    start = connect(top, rev)
    if len(vertex_order) != n or len(set(vertex_order)) != n or len(edges) != n-1:
        raise ValueError('source PQ reconstruction did not cover each barcode once')
    graph = ig.Graph(n=n, edges=edges, directed=False)
    graph.vs['name'] = list(ids)
    if not graph.is_tree():
        raise ValueError('source PQ reconstruction is not a tree')
    # Root defaults to source reconstructed endpoint; explicit root/state is a
    # documented reroot extension. reverse with explicit root uses the opposite
    # farthest endpoint of this cell-ordering tree.
    children = {i: [] for i in range(n)}
    for a, b in edges:
        children[a].append(b)
    # Source forward direction already has a unique root. Explicit barcode
    # requests are handled by orienting the same undirected ordering tree.
    if requested_root:
        start = root_index
        if rev:
            graph.es['weight'] = [dist[e.source, e.target] for e in graph.es]
            dd = graph.distances(start, weights='weight')[0]
            start = int(np.argmax(dd))
        children = {i: [] for i in range(n)}
        queue = [(start, -1)]
        for a, prev in queue:
            for b in sorted(graph.neighbors(a), key=lambda v: vertex_order.index(v)):
                if b != prev:
                    children[a].append(b); queue.append((b, a))
    state = np.zeros(n, dtype=int)
    time = np.zeros(n)
    parents = [None]*n
    current_state = 1
    stack = [(start, False)]
    directed_edges = []
    while stack:
        a, new_state = stack.pop()
        if new_state:
            current_state += 1
        state[a] = current_state
        cs = children[a]
        assignments = []
        for b in cs:
            parents[b] = ids[a]
            time[b] = time[a] + dist[a, b]
            directed_edges.append((a, b))
            assignments.append((b, len(cs) > 1))
        stack.extend(reversed(assignments))
    ordering = pd.DataFrame({'original_id': ids, 'State': state,
        'Pseudotime': time, 'parent': parents}, index=ids)
    if np.any(state == 0):
        raise ValueError('cell ordering traversal failed coverage')
    cell_tree = ig.Graph(n=n, edges=directed_edges, directed=True)
    cell_tree.vs['name'] = list(ids)
    cell_tree.es['weight'] = [dist[a, b] for a, b in directed_edges]
    mst_edges = pd.DataFrame([(ids[e.source], ids[e.target], e['weight']) for e in mst.es], columns=['source', 'target', 'weight'])
    ordering_edges = pd.DataFrame([(ids[a], ids[b], dist[a, b]) for a, b in directed_edges], columns=['source', 'target', 'weight'])
    lineages = {}
    for tip in [v for v in range(n) if not children[v]]:
        chain = [ids[tip]]
        while parents[ids.get_loc(chain[-1])] is not None:
            chain.append(parents[ids.get_loc(chain[-1])])
        lineages[ids[tip]] = chain[::-1]
    for col in ('State', 'Pseudotime'):
        meta[col] = ordering[col]
    ordered = dict(method='ICA_PQ', embedding=embedding.copy(deep=True), metadata=meta,
        ordering=ordering, root_cell=ids[start], mst=mst, mst_edges=mst_edges, mst_fingerprint=fingerprint,
        cell_ordering_tree=cell_tree, cell_ordering_edges=ordering_edges,
        pq_nodes=pd.DataFrame(pq), pq_root=top, selected_q_nodes=selected,
        branch_orderings={q: list(ids[order]) for q, order in branch_orders.items()},
        lineages=lineages, principal_graph=None,
        parameters=dict(n_paths=paths, reverse=rev, max_permutations=limit, max_nodes=nodes),
        diagnostics=dict(estimated_memory_bytes=estimate, permutations_evaluated=work,
            zero_distance_edges_preserved=True, root_policy='explicit barcode reroots PQ cell tree; default source endpoint',
            reverse_policy='forwarded to main path (source orderCells omission fixed)',
            tie_policy='input order where possible; cross-igraph ties not bitwise guaranteed',
            source='Monocle2 order_cells.R PQ helpers', n_jobs=1))
    return _merge_ordering(prior, ordered)
