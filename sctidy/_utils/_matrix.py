"""Bounded conversions shared by expression and spatial analyses."""
import numpy as np
from scipy import sparse


def _block_rows(width, *, buffers=1, budget=16 * 1024**2):
    """Row count for a bounded float64 working block, with a one-row minimum."""
    return max(1, budget // (max(1, int(width)) * 8 * buffers))


def _dense_values(matrix):
    """Densify a selected block without folding duplicate integers in a narrow dtype."""
    if not sparse.issparse(matrix):
        return np.asarray(matrix)
    if matrix.dtype.kind in 'iu' and not getattr(matrix, 'has_canonical_format', False):
        # Promote before any operation that coalesces entries. Avoid touching caller buffers.
        coo = matrix.tocoo(copy=False)
        values = coo.data
        dtype = np.uint64 if values.dtype.kind == 'u' else np.int64
        bound = np.iinfo(dtype)
        if values.size and (int(values.max()) * values.size > bound.max
                            or int(values.min()) * values.size < bound.min):
            # Only extreme integer ranges need exact per-coordinate Python sums.
            sums = {}
            for i, j, v in zip(coo.row, coo.col, values, strict=True):
                sums[i, j] = sums.get((i, j), 0) + int(v)
            if any(v < bound.min or v > bound.max for v in sums.values()):
                raise OverflowError('duplicate sparse entries exceed the 64-bit integer range')
            out = np.zeros(matrix.shape, dtype=dtype)
            for key, value in sums.items():
                out[key] = value
            return out
        matrix = matrix.astype(dtype, copy=False)
    return matrix.toarray()
