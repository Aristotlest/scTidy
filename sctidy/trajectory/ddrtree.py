"""Native DDRTree joint reverse-graph embedding (features x observations).

Mathematical reimplementation of the DDRTree alternating updates; not a fixed
PCA plus MST. See docs/DDRTREE.md for objective, provenance and differences from
CRAN's convergence diagnostic. No R runtime or trajectory-ordering dependency.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import linalg, sparse
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io


def _integer(value, name, minimum, maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f'{name} must be an integer')
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f'{name} is out of range')
    return int(value)


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f'{name} must be finite and positive')
    try:
        value = float(value)
    except (ValueError, TypeError):
        raise ValueError(f'{name} must be finite and positive') from None
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return value


def _sqdist(a, b):
    # cdist accumulates coordinate differences, avoiding cancellation of O(offset²)
    # terms. This changes no input/projection centering semantics.
    distances = cdist(a.T, b.T, metric='sqeuclidean')
    if not np.isfinite(distances).all():
        raise ValueError('squared distances overflowed; rescale input')
    return distances


def _memory_estimate(d, n, k, dimensions):
    """Conservative concurrent float64 buffers plus workspace (not an RSS cap)."""
    return 8 * (8*d*n + 6*d*d + 12*k*k + 10*n*k +
                4*d*k + 8*dimensions*(d+n+k)) + 1024**2


def _tree(y):
    """Dense Prim MST with explicit zero-weight edges (including duplicates)."""
    distances = _sqdist(y, y)
    k = y.shape[1]
    chosen = np.zeros(k, dtype=bool)
    best = np.full(k, np.inf)
    parent = np.full(k, -1, dtype=int)
    best[0] = 0.0
    edges = []
    for _ in range(k):
        node = int(np.argmin(np.where(chosen, np.inf, best)))
        chosen[node] = True
        if parent[node] >= 0:
            edges.append((int(parent[node]), node))
        update = (~chosen) & (distances[node] < best)
        best[update] = distances[node, update]
        parent[update] = node
    adjacency = np.zeros((k, k))
    for a, b in edges:
        adjacency[a, b] = adjacency[b, a] = 1.0
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    return np.asarray(edges, dtype=int), laplacian, distances


def _assign(z, y, sigma):
    from sctidy._utils._matrix import _block_rows
    n, k = z.shape[1], y.shape[1]
    r = np.empty((n, k))
    costs = np.empty(n)
    step = _block_rows(k, buffers=3)
    for start in range(0, n, step):
        rows = slice(start, start + step)
        logits = _sqdist(z[:, rows], y)
        minimum = logits.min(axis=1)
        with np.errstate(over='ignore'):
            logits -= minimum[:, None]
            logits /= -sigma
        normalizer = logsumexp(logits, axis=1)
        logits -= normalizer[:, None]
        np.exp(logits, out=r[rows])
        costs[rows] = minimum - sigma * normalizer
    return r, float(costs.sum())


def _basis(c, dimensions):
    _, vectors = linalg.eigh((c + c.T) / 2,
                            subset_by_index=[c.shape[0]-dimensions, c.shape[0]-1])
    w = vectors[:, ::-1].copy()
    # Resolve eigenvector signs, not rotations inside repeated eigenspaces.
    for j in range(dimensions):
        if w[np.argmax(np.abs(w[:, j])), j] < 0:
            w[:, j] *= -1
    return w


def _solve_spd(a, b, name):
    """Reject ill-conditioned systems rather than silently regularizing them."""
    if not np.isfinite(a).all():
        raise ValueError(f'{name} is non-finite; rescale lambda_/gamma/input')
    factor = linalg.cho_factor(a)
    pocon = linalg.get_lapack_funcs('pocon', (factor[0],))
    rcond, info = pocon(factor[0], linalg.norm(a, 1), uplo='U')
    if info != 0 or not np.isfinite(rcond) or rcond < 1e-12:
        raise ValueError(f'{name} is ill-conditioned (rcond={rcond:.3g}); '
                         'rescale input or adjust gamma/lambda_/sigma')
    return linalg.cho_solve(factor, b)


def _update(x, r, laplacian, dimensions, lambda_, gamma):
    """Joint W/Z/Y minimizer for fixed R and tree; no N x N Q allocation."""
    g = np.diag(r.sum(axis=0))
    # Ratios can overflow even when every public scalar is positive and finite.
    with np.errstate(over='ignore', invalid='ignore'):
        a = g + (lambda_ / gamma) * laplacian
        system = ((gamma + 1) / gamma) * a - r.T @ r
    if gamma > 1e12:
        raise ValueError('gamma is too large for a reliable joint solve; reduce gamma')
    try:
        t = _solve_spd(system, r.T, 'DDRTree joint system').T
        c = (x + (x @ t) @ r.T) / (gamma + 1)
        w = _basis(c @ x.T, dimensions)
        z = w.T @ c
        y = _solve_spd(a, (z @ r).T, 'DDRTree center system').T
    except linalg.LinAlgError as exc:
        raise ValueError('DDRTree update is not positive definite; rescale input '
                         'or adjust gamma/lambda_/sigma') from exc
    if not all(np.isfinite(v).all() for v in (w, z, y)):
        raise ValueError('DDRTree update produced non-finite values; rescale input')
    return w, z, y


@sctidy_io
@single_threaded
def ddrtree(x, *, dimensions=2, n_centers=None, max_iter=20, sigma=1e-3,
            lambda_value=None, gamma=10.0, tol=1e-3, random_seed=42,
            initial_centers=None, max_memory_bytes=1024**3):
    """Fit the DDRTree joint projection / principal-tree objective.

    Parameters
    ----------
    x : array or scipy sparse matrix, shape (features, observations)
        Finite real-valued, already preprocessed input. No implicit centering,
        normalization, log transformation or gene selection is performed.
    n_centers : int or None
        Number of principal points. None uses one point per observation, as in
        DDRTree. Dense N x K assignments and K x K systems can be expensive.
    lambda_value, gamma, sigma : positive float
        Tree, soft-clustering and entropy scales. Default lambda_value=5*N.
    initial_centers : array, optional, shape (dimensions, n_centers)
        Explicit initial Y in the initial orthogonal projection coordinates.
        Useful for controlled independent comparisons; copied, never modified.
    max_memory_bytes : positive int, default 1073741824 (1 GiB)
        Conservative dense-buffer estimate checked before sparse densification
        or float copying; a larger estimate raises ``MemoryError``. Raise explicitly to allow
        larger fits; not an RSS cap.
    dimensions : default 2
        Number of reduced dimensions d (integer between 1 and the smaller matrix axis).
    max_iter : default 20
        Maximum number of completed joint updates (integer >= 1). Reaching it returns
        ``converged=False``.
    tol : default 0.001
        Positive relative objective-change tolerance, ``abs(delta)/max(1, abs(previous)) < tol``.
    random_seed : default 42
        Integer seed (0 to 2**32-1) for the k-means++ initialisation of centers when K < N.

    Returns
    -------
    dict
        W (D x d), Z (d x N), Y (d x K), R (N x K), edges (K-1 x 2),
        stree (K x K CSR squared edge lengths), adjacency (binary CSR, retains
        zero-length edges), objective_vals (initial plus each completed update),
        converged, n_iter and parameters. No pseudotime or State is inferred.

    Examples
    --------
    >>> from sctidy.trajectory.ddrtree import ddrtree
    >>> ddrtree_result = ddrtree(expression_matrix, dimensions=2, random_seed=42)
    """
    # Inspect shape before float copies, sparse densification or quadratic buffers.
    raw = x if sparse.issparse(x) else np.asarray(x)
    if raw.ndim != 2 or min(raw.shape) < 2:
        raise ValueError('x must be a finite feature x observation matrix with both axes >= 2')
    if np.iscomplexobj(raw):
        raise ValueError('x must be real-valued')
    dimensions = _integer(dimensions, 'dimensions', 1, min(raw.shape))
    max_iter = _integer(max_iter, 'max_iter', 1)
    random_seed = _integer(random_seed, 'random_seed', 0, 2**32-1)
    k = raw.shape[1] if n_centers is None else _integer(n_centers, 'n_centers', 2, raw.shape[1])
    max_memory_bytes = _integer(max_memory_bytes, 'max_memory_bytes', 1)
    estimated_memory = _memory_estimate(*raw.shape, k, dimensions)
    if estimated_memory > max_memory_bytes:
        raise MemoryError(f'DDRTree estimated memory {estimated_memory} bytes exceeds '
                         f'max_memory_bytes={max_memory_bytes}; reduce features/n_centers '
                         'or explicitly raise the budget')
    x = np.array(raw.toarray() if sparse.issparse(raw) else raw, dtype=float, copy=True)
    if not np.isfinite(x).all():
        raise ValueError('x must be a finite feature x observation matrix with both axes >= 2')
    sigma = _positive(sigma, 'sigma')
    gamma = _positive(gamma, 'gamma')
    lambda_value = _positive(5*x.shape[1] if lambda_value is None else lambda_value, 'lambda_value')
    tol = _positive(tol, 'tol')
    if np.linalg.norm(x - x[:, :1]) == 0:
        raise ValueError('x has no variation across observations')
    w = _basis(x @ x.T, dimensions)
    z = w.T @ x
    if initial_centers is not None:
        if np.iscomplexobj(initial_centers):
            raise ValueError('initial_centers must be real-valued')
        y = np.array(initial_centers, dtype=float, copy=True)
        if y.shape != (dimensions, k) or not np.isfinite(y).all():
            raise ValueError('initial_centers must have shape (dimensions, n_centers) and be finite')
    elif k == x.shape[1]:
        y = z.copy()
    else:
        if np.unique(z.T, axis=0).shape[0] < k:
            raise ValueError('n_centers exceeds distinct initial projected observations')
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            try:
                km = KMeans(n_clusters=k, n_init=10, random_state=random_seed).fit(z.T)
            except ConvergenceWarning as exc:
                raise ValueError('KMeans initialization failed to form distinct centers; '
                                 'rescale input or reduce n_centers') from exc
        if km.n_iter_ >= km.max_iter or np.unique(km.labels_).size != k:
            raise ValueError('KMeans initialization did not converge with all centers; '
                             'rescale input or reduce n_centers')
        y = km.cluster_centers_.T

    def evaluate(w, z, y):
        edges, laplacian, distances = _tree(y)
        r, soft_cost = _assign(z, y, sigma)
        objective = (np.sum((x - w @ z)**2) +
                     lambda_value * np.sum(y * (y @ laplacian)) + gamma * soft_cost)
        if not np.isfinite(objective):
            raise ValueError('non-finite objective; rescale input')
        return edges, laplacian, distances, r, float(objective)

    edges, laplacian, distances, r, value = evaluate(w, z, y)
    history = [value]
    converged = False
    for iteration in range(1, max_iter + 1):
        w, z, y = _update(x, r, laplacian, dimensions, lambda_value, gamma)
        edges, laplacian, distances, r, value = evaluate(w, z, y)
        history.append(value)
        change = value - history[-2]
        scale = max(1.0, abs(history[-2]))
        if change > 1e-8 * scale:
            raise RuntimeError('DDRTree objective increased beyond numerical tolerance')
        if abs(change) / scale < tol:
            converged = True
            break
    a, b = edges.T
    rows, cols = np.r_[a, b], np.r_[b, a]
    adjacency = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(k, k))
    stree = sparse.csr_matrix((distances[rows, cols], (rows, cols)), shape=(k, k))
    return {'W': w, 'Z': z, 'Y': y, 'R': r, 'edges': edges,
            'stree': stree, 'adjacency': adjacency,
            'objective_vals': np.asarray(history), 'converged': converged,
            'n_iter': iteration,
            'parameters': {'dimensions': dimensions, 'n_centers': k, 'max_iter': max_iter,
                           'sigma': sigma, 'lambda_': lambda_value, 'gamma': gamma,
                           'tol': tol, 'random_seed': random_seed,
                           'max_memory_bytes': max_memory_bytes},
            'diagnostics': {'algorithm': 'DDRTree', 'objective': 'frobenius_entropy_tree',
                            'r_numerical_equivalence': 'not_validated',
                            'input_centered_automatically': False,
                            'estimated_memory_bytes': estimated_memory}}
