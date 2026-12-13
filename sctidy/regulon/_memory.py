"""Metadata-only estimates of known dense workspaces, not a hard RSS limit."""
import math
import numbers

import numpy as np
import pandas as pd
from scipy import sparse


def dense_bytes(shape, itemsize):
    """Use Python integers so large shapes cannot silently wrap."""
    if not isinstance(shape, (tuple, list)) or len(shape) != 2:
        raise TypeError("shape must contain two dimensions")
    values = []
    for value in (*shape, itemsize):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
            raise TypeError("dimensions and itemsize must be non-boolean integers")
        if value < 0:
            raise ValueError("dimensions and itemsize must be nonnegative")
        values.append(int(value))
    if values[-1] == 0:
        raise ValueError("itemsize must be positive")
    return math.prod(values)


def expression_preflight(expression, stage, memory_budget_mb, *, edges=0,
                         regulons=0, mask_dropouts=True):
    """Check an optional MiB budget before conversions or native backend imports.

    Includes resident input, two promoted dense copies (interleave/detachment),
    float64 validation and two boolean temporaries. GRN adds two predictor
    copies and a float32 estimator workspace. CTX adds three float64 expression
    workspaces and three three-column edge buffers; unmasked correlations add
    two per-gene float64 vectors. AUC adds three float64 expression and
    three uint32 rank workspaces, plus four float64 cell-by-regulon arrays.
    Membership row count is a conservative upper bound on regulon count.
    These are conservative known-array allowances, not backend RSS bounds:
    ranking resources, model objects, scheduler and backend extras are unbounded.
    None skips estimation entirely and preserves existing validation/behavior.
    Sparse inputs remain unsupported; their dense equivalent is checked without
    densification. Dtypes/shape only are inspected; values and attrs are untouched.
    """
    if memory_budget_mb is None:
        return None
    if isinstance(memory_budget_mb, (bool, np.bool_)) or not isinstance(memory_budget_mb, numbers.Real):
        raise TypeError("memory_budget_mb must be a non-boolean finite positive real number")
    if not math.isfinite(memory_budget_mb) or memory_budget_mb <= 0:
        raise ValueError("memory_budget_mb must be finite and positive")
    budget = float(memory_budget_mb) * 2**20
    if not math.isfinite(budget):
        raise ValueError("memory_budget_mb is too large to represent in bytes")
    if stage not in ('grn', 'ctx', 'auc'):
        raise ValueError("stage must be grn, ctx or auc")
    is_sparse = sparse.issparse(expression)
    if is_sparse:
        dtypes = [expression.dtype]
    elif isinstance(expression, pd.DataFrame):
        dtypes = list(expression.dtypes)
    else:
        raise TypeError("expression must be a dense pandas DataFrame")
    if any(not isinstance(d, np.dtype) or d.kind not in 'iuf' for d in dtypes):
        raise TypeError("expression requires dense NumPy real numeric dtypes, not bool/object/complex/extension")
    rows, genes = map(int, expression.shape)
    promoted = np.result_type(*dtypes) if dtypes else np.dtype('float64')
    resident = (dense_bytes(expression.shape, promoted.itemsize) if is_sparse
                else rows * sum(int(d.itemsize) for d in dtypes))
    arrays = [(expression.shape, promoted.itemsize, 2),
              (expression.shape, 8, 1), (expression.shape, 1, 2)]
    if stage == 'grn':
        arrays += [(expression.shape, promoted.itemsize, 2), (expression.shape, 4, 1)]
    elif stage == 'ctx':
        arrays += [(expression.shape, 8, 3), ((edges, 3), 8, 3)]
        if not mask_dropouts:
            arrays += [((genes, 1), 8, 2)]
    else:
        arrays += [(expression.shape, 8, 3), (expression.shape, 4, 3),
                   ((rows, regulons), 8, 4)]
    estimate = resident + sum(dense_bytes(shape, size) * count for shape, size, count in arrays)
    if estimate > budget:
        raise MemoryError(f"{stage}: estimated known dense working arrays {estimate / 2**20:.6g} MiB "
                          f"({estimate} bytes) exceed memory_budget_mb={memory_budget_mb} MiB; "
                          "backend extra allocations are additional; this is not a hard RSS bound")
    if is_sparse:
        raise TypeError("expression must remain a dense pandas DataFrame; sparse inputs are unsupported")
    return estimate
