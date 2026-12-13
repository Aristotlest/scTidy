"""Exact Euclidean neighbors shared by integration and label transfer."""
import numpy as np
from scipy.spatial.distance import cdist

_KNN_BLOCK = 2 ** 22


def _knn_workspace(n_data, n_query):
    """Number of float64 slots for distances, partition and single-row tie handling."""
    return 2 * min(n_data * n_query, max(n_data, _KNN_BLOCK)) + 5 * n_data


def _knn(data, query, k):
    """Exact Euclidean kNN; ties broken by data row order (blockwise, same result
    as a full stable argsort of every query row)."""
    n = len(query)
    indices = np.empty((n, k), dtype=np.intp)
    distances = np.empty((n, k))
    step = max(1, _KNN_BLOCK // max(1, len(data)))
    for start in range(0, n, step):
        block = cdist(query[start:start + step], data)
        kth = np.partition(block, k - 1, axis=1)[:, k - 1].copy()
        for row in range(len(block)):
            candidates = np.flatnonzero(block[row] <= kth[row])
            order = candidates[np.argsort(block[row, candidates], kind='stable')][:k]
            indices[start + row] = order
            distances[start + row] = block[row, order]
    return indices, distances
