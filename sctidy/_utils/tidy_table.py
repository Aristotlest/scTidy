"""Table (pandas/NumPy) helpers shared by ``single_cell``, the tidy verbs and table-input modules.

Table operations (filter, select, mutate, rename, arrange, distinct, join, ...)
are the tidy verbs in ``sctidy.core.verbs``, which accept DataFrames directly. The
helpers here detach pandas buffers and object cells where practical; pandas
deep copies do not recursively isolate arbitrary nested/custom Python objects.
"""
from collections import Counter
import copy

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype


def _duplicate_names(names):
    """Return each duplicated name once, in sorted order for diagnostics."""
    return sorted(name for name, count in Counter(names).items() if count > 1)


def _rows_by_code(codes, n_groups):
    """Stable row positions for validated integer codes in [0, n_groups)."""
    if n_groups <= 4:
        return [np.flatnonzero(codes == i) for i in range(n_groups)]
    sizes = np.bincount(codes, minlength=n_groups)
    return np.split(np.argsort(codes, kind='stable'), np.cumsum(sizes)[:-1])


def _library_rows(labels):
    """Index complete library labels in first-observed order."""
    codes, levels = pd.factorize(labels, sort=False)
    return dict(zip(levels, _rows_by_code(codes, len(levels)), strict=True))


def _metadata_columns(frame):
    if not frame.columns.is_unique:
        raise ValueError('duplicate column names')
    if any(not isinstance(c, str) or not c for c in frame.columns):
        raise ValueError('column names must be nonempty strings')


def _copy_metadata(frame):
    """Detach object cells as well as pandas buffers, without touching matrices.

    pandas deep copies (including copy.deepcopy(DataFrame)) do not recursively
    copy Python objects in cells. Keep extension/categorical dtypes intact.
    This is for ordinary metadata; arbitrary custom deepcopy implementations
    are not an isolation or side-effect guarantee.
    """
    _metadata_columns(frame)
    result = frame.copy(deep=True)
    for name in frame.columns:
        if pd.api.types.is_object_dtype(frame[name].dtype):
            try:
                values = [copy.deepcopy(value) for value in frame[name]]
            except Exception as exc:
                raise TypeError(f'cannot deepcopy metadata column {name!r}') from exc
            result[name] = pd.Series(values, index=frame.index, dtype=object)
    return result


# Table ID and real-number checks shared by table-input analysis and plotting modules
# (formerly sc_regulon_io._ids / _numeric; moved unchanged).
def _table_ids(values, name):
    idx = pd.Index(values)
    if not len(idx) or not idx.is_unique or any(not isinstance(x, str) or not x.strip() for x in idx):
        raise ValueError(f'{name} must contain unique nonblank string IDs')
    return idx


def _real_values(values, name, nonnegative=False):
    if not is_numeric_dtype(values.dtype) or is_bool_dtype(values.dtype) or is_complex_dtype(values.dtype):
        raise TypeError(f'{name} must have a real numeric dtype (not bool or strings)')
    a = values.to_numpy(dtype=float, na_value=np.nan, copy=True)
    if np.isinf(a).any() or (nonnegative and (a < 0).any()):
        raise ValueError(f'{name} must be finite or NA' + (' and nonnegative' if nonnegative else ''))
    return a
