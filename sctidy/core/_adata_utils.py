"""Private AnnData helpers shared by analysis modules of several domains (core layer).

Each helper was moved here verbatim from the domain module that first defined it; callers
import it from here. Error types and messages are unchanged.
"""
from copy import deepcopy
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core.tidy_object import sctidy_object
from sctidy.core.single_cell import (
    _detach_target_metadata,
    _ids,
    _shared_copy,
    _source,
    _validate,
    get_expression,
)
from sctidy._utils.tidy_table import _metadata_columns as _columns, _copy_metadata
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES


def _memory_only(adata):
    if adata.isbacked:
        raise ValueError('backed input unsupported; call .to_memory() explicitly')
    # Type inspection only: never coerce, inspect values, or compute lazy arrays.
    matrices = [adata.X, *adata.layers.values(), *adata.obsm.values(),
                *adata.obsp.values(), *adata.varm.values(), *adata.varp.values()]
    if adata.raw is not None:
        matrices.extend([adata.raw.X, *adata.raw.varm.values()])
    if any(x is not None and not isinstance(x, (np.ndarray, pd.DataFrame))
           and not sparse.issparse(x) for x in matrices):
        raise ValueError('lazy/unsupported arrays rejected; materialize explicitly')


def _native_adata(value):
    a = value.adata if isinstance(value, sctidy_object) else value
    _validate(a)
    if a.isbacked:
        raise ValueError('backed AnnData is unsupported; call .to_memory() explicitly')
    if not a.n_obs or not a.n_vars:
        raise ValueError('empty objects are unsupported')
    return a


def _object(data, inplace):
    from sctidy.core.tidy_object import sctidy_object
    if type(inplace) is not bool:
        raise TypeError('inplace must be Python bool')
    wrapped = isinstance(data, sctidy_object)
    adata = data.adata if wrapped else data
    import anndata as ad
    if not isinstance(adata, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _validate(adata)
    if adata.isbacked:
        raise ValueError('backed writes rejected; explicitly call to_memory() first')
    if inplace and adata.is_view:
        raise ValueError('view inplace writes rejected')
    return adata, wrapped


def _source_axis(a, source):
    if source == 'X':
        matrix, axis = a.X, a.var_names
    elif source == 'raw' and a.raw is not None:
        matrix, axis = a.raw.X, a.raw.var_names
    elif isinstance(source, str) and source.startswith('layer:') and source[6:] in a.layers:
        matrix, axis = a.layers[source[6:]], a.var_names
    else:
        raise ValueError('source must be X, existing layer:<key>, or existing raw')
    _ids(axis, 'source feature IDs')
    if not (isinstance(matrix, np.ndarray) or sparse.isspmatrix_csr(matrix) or sparse.isspmatrix_csc(matrix)):
        raise TypeError('source storage must be ndarray or CSR/CSC matrix')
    if matrix.dtype.kind not in 'iuf':
        raise TypeError('source dtype must be real numeric, not bool/complex/object')
    return axis


def _dense(a, source, features, obs_ids=None):
    x = get_expression(a, source=source, feature_ids=features, obs_ids=obs_ids,
                       order='request', copy=True).matrix
    entries = x.data if sparse.issparse(x) else x
    if not np.isfinite(entries).all():
        raise ValueError('selected expression contains nonfinite values')
    from sctidy._utils._matrix import _dense_values
    x = _dense_values(x)
    x = np.array(x, dtype=np.float64, copy=True)
    if not np.isfinite(x).all():
        raise ValueError('float64 expression contains nonfinite values')
    return x


def _same_axis(adata, source):
    _, var = _source(adata, source)
    if not var.index.equals(adata.var_names):
        raise ValueError('source feature IDs and order must exactly match main var (raw is not reindexed)')


def _log_matrix(adata, source):
    matrix, _ = _source(adata, source)
    if not (isinstance(matrix, np.ndarray) or sparse.issparse(matrix)):
        raise TypeError('source must be numpy dense or scipy sparse')
    if matrix.dtype.kind not in 'iuf':
        raise ValueError('source must contain real non-bool numeric values')
    # Cast BEFORE summing duplicates, only on a copy. Then validate the logical
    # values (not the storage fragments); never exp/densify the entire matrix.
    result = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
    result.sum_duplicates()
    if not np.isfinite(result.data).all() or (result.data < 0).any():
        raise ValueError('seurat source must be finite nonnegative natural-log1p normalized values')
    return result


_COUNT_KERNEL = []


def _float_count_kernel():
    """One pass over float counts: (any value not finite/nonnegative/whole/< 2**63, max)."""
    if not _COUNT_KERNEL:
        kernel = None
        try:
            import math
            import numba

            @numba.njit(cache=False)
            def kernel(values):
                bad = False
                top = 0.0
                for i in range(values.size):
                    v = float(values[i])
                    # NaN fails v >= 0; +inf fails the 2**63 bound.
                    if not (v >= 0.0) or v >= 9.223372036854775808e18 or v != math.floor(v):
                        bad = True
                        break
                    if v > top:
                        top = v
                return bad, top
        except ImportError:
            kernel = None
        _COUNT_KERNEL.append(kernel)
    return _COUNT_KERNEL[0]


def _count_values_bad_and_max(values):
    """Same decision as the elementwise numpy checks below, without full-size temporaries."""
    if values.dtype.kind in 'iu':
        if not values.size:
            return False, 0
        top = values.max()
        bad = bool(values.min() < 0) if values.dtype.kind == 'i' else bool(int(top) >= 2**63)
        return bad, int(top)
    kernel = _float_count_kernel() if values.dtype in (np.float32, np.float64) else None
    if kernel is not None:
        bad, top = kernel(values)
        return bool(bad), int(top)
    bad = bool(not np.isfinite(values).all() or (values < 0).any()
               or (values != np.floor(values)).any() or (values >= 2**63).any())
    return bad, (int(values.max()) if values.size and not bad else 0)


def _count_source(adata, source):
    """Declared count matrix and its var, after the source/metadata/type checks of ``_counts``
    (values are not validated here)."""
    if adata.isbacked:
        raise ValueError('backed data require explicit to_memory()')
    if source == 'X':
        matrix, var = adata.X, adata.var
    elif source == 'raw' and adata.raw is not None:
        matrix, var = adata.raw.X, adata.raw.var
    elif isinstance(source, str) and source.startswith('layer:') and source[6:] in adata.layers:
        matrix, var = adata.layers[source[6:]], adata.var
    else:
        raise ValueError("source must be 'X', an existing 'layer:<key>', or available 'raw'")
    _ids(var.index, 'source var_names')
    _columns(var)
    if not (isinstance(matrix, np.ndarray) or sparse.issparse(matrix)):
        raise TypeError('counts must be dense numpy or scipy sparse')
    return matrix, var


def _counts(adata, source, *, copy=True):
    """Validated counts as CSR int64 plus a var copy.

    ``copy=False`` lets an int64 CSR source share its arrays with the result; the caller
    must then treat the matrix as read-only.
    """
    matrix, var = _count_source(adata, source)
    # COO exposes stored entries even for noncanonical CSR/CSC duplicates. Validate
    # before summing duplicates or casting, so neither can overflow silently.
    # CSR/CSC/COO ``.data`` already holds exactly those stored entries.
    if sparse.issparse(matrix):
        values = matrix.data if matrix.format in ('csr', 'csc', 'coo') else matrix.tocoo(copy=True).data
    else:
        values = matrix.ravel()
    _validate_count_range(values)
    return sparse.csr_matrix(matrix.astype(np.int64, copy=copy)), _copy_metadata(var)


def _validate_count_range(values):
    """Check stored values and bound their sum before any integer cast or coalescing."""
    if values.dtype.kind not in 'iuf':
        raise ValueError('counts must be real integer-valued numbers, not bool/complex')
    bad, top = _count_values_bad_and_max(values)
    if bad:
        raise ValueError('counts must be finite nonnegative integers representable in int64')
    # Conservative, explicit bound: total of all stored counts, not just one
    # output entry. Python integers avoid overflow; duplicate sparse entries count.
    limit = int(np.iinfo(np.int64).max)
    # Exact fast path: size * max <= limit already bounds the total; otherwise sum exactly.
    if values.size and int(values.size) * top > limit and sum(map(int, values)) > limit:
        raise ValueError('int64 overflow bound: total stored counts exceeds int64 max (conservative)')


def _selected_csr_columns(matrix):
    """Stored columns of a ``scale_data(mask_var=...)``-layout CSR, else None.

    That layout is a float64 CSR in which every row stores the same strictly
    increasing, nonempty set of columns. Consumers that formerly received the
    dense scaled layer use this to recover its exact dense equivalent; any
    other sparse matrix keeps that consumer's sparse handling.
    """
    if (not sparse.issparse(matrix) or matrix.format != 'csr' or matrix.dtype != np.float64
            or matrix.ndim != 2):
        return None
    n_obs, n_cols = matrix.shape
    indptr, indices = matrix.indptr, matrix.indices
    if n_obs < 1 or indptr.shape != (n_obs + 1,):
        return None
    k = int(indptr[1]) - int(indptr[0])
    if (k < 1 or int(indptr[0]) != 0 or indices.shape != (n_obs * k,)
            or matrix.data.shape != (n_obs * k,)
            or not np.array_equal(indptr, np.arange(n_obs + 1, dtype=np.int64) * k)):
        return None
    columns = np.asarray(indices[:k], dtype=np.int64)
    if columns[0] < 0 or columns[-1] >= n_cols or (k > 1 and not (np.diff(columns) > 0).all()):
        return None
    rows = indices.reshape(n_obs, k)
    step = max(1, (1 << 22) // k)
    for start in range(0, n_obs, step):
        if not (rows[start:start + step] == columns).all():
            return None
    return columns


def _selected_csr_dense(matrix, columns, features, order='C'):
    """Exact dense float64 ``matrix[:, features]`` of a ``_selected_csr_columns`` CSR.

    ``columns`` are its stored columns; requested features without stored
    entries are +0.0 and ``features=None`` means all columns. Only the
    requested columns are allocated. Unlike scipy's ``toarray()``, which adds
    stored values into zeros and so turns a stored -0.0 into +0.0, the stored
    bits are copied, reproducing the former dense scaled layer exactly.
    """
    n_obs = matrix.shape[0]
    features = np.arange(matrix.shape[1]) if features is None else features
    features = np.asarray(features, dtype=np.int64)
    out = np.zeros((n_obs, features.shape[0]), dtype=np.float64, order=order)
    if features.shape[0] == 0:
        return out
    block = matrix.data.reshape(n_obs, columns.shape[0])
    pos = np.minimum(np.searchsorted(columns, features), columns.shape[0] - 1)
    present = columns[pos] == features
    target, take = np.flatnonzero(present), pos[present]
    step = max(1, (1 << 22) // n_obs)
    for start in range(0, target.shape[0], step):
        out[:, target[start:start + step]] = block[:, take[start:start + step]]
    return out


def _target(adata, copy):
    """``adata`` itself (``copy=False``) or a new AnnData sharing its matrices read-only.

    Callers write whole slots (``target.layers[name] = value``), never into shared arrays.
    """
    if not copy:
        return adata
    result = _shared_copy(adata)
    _detach_target_metadata(result)
    result.obs = _copy_metadata(adata.obs)
    return result


def _copy_uns(value, memo=None):
    """Copy ordinary metadata, including pandas object cells, locally."""
    if memo is None:
        memo = {}
    if id(value) in memo:
        return memo[id(value)]
    if isinstance(value, (pd.DataFrame, pd.Series)):
        result = value.copy(deep=True)
        memo[id(value)] = result
        if isinstance(value, pd.DataFrame):
            for column in range(value.shape[1]):
                if value.dtypes.iloc[column] == object:
                    for row in range(len(value)):
                        result.iat[row, column] = _copy_uns(value.iat[row, column], memo)
        elif value.dtype == object:
            for row in range(len(value)):
                result.iat[row] = _copy_uns(value.iat[row], memo)
        result.attrs = _copy_uns(value.attrs, memo)
        return result
    if isinstance(value, dict):
        result = {}
        memo[id(value)] = result
        for key, item in value.items():
            result[deepcopy(key, memo)] = _copy_uns(item, memo)
        return result
    if isinstance(value, list):
        result = []
        memo[id(value)] = result
        result.extend(_copy_uns(item, memo) for item in value)
        return result
    if isinstance(value, tuple):
        items = [_copy_uns(item, memo) for item in value]
        # A tuple may have been reached again through a mutable child.
        if id(value) not in memo:
            memo[id(value)] = tuple(items)
        return memo[id(value)]
    if isinstance(value, np.ndarray) and value.dtype.hasobject:
        result = value.copy()
        memo[id(value)] = result
        for index in np.ndindex(value.shape):
            result[index] = _copy_uns(value[index], memo)
        return result
    return deepcopy(value, memo)


def _detach(a):
    a.obs = _copy_uns(a.obs)
    a.var = _copy_uns(a.var)
    if a.raw is not None:
        frame = _copy_uns(a.raw.var)
        for key in frame:
            a.raw.var[key] = frame[key]
    for axis in ('obsm', 'varm'):
        for key, value in list(getattr(a, axis).items()):
            if isinstance(value, pd.DataFrame):
                getattr(a, axis)[key] = _copy_uns(value)
    a.uns = _copy_uns(a.uns)
    return a


def _candidate(a):
    """Detach ordinary metadata, restoring aligned frames from the actual input."""
    result = _detach(a.copy())
    # AnnData native copying can lose DataFrame attrs in aligned mappings.
    for axis in ('obsm', 'varm'):
        for key, value in getattr(a, axis).items():
            if isinstance(value, pd.DataFrame):
                getattr(result, axis)[key] = _copy_uns(value)
    if a.raw is not None:
        result.raw.var.attrs = _copy_uns(a.raw.var.attrs)
        for key, value in a.raw.varm.items():
            result.raw.varm[key] = _copy_uns(value)
    return result


def _downstream_keys(adata, *, change='X', key=None, exclude=()):
    """Inspect existing native slots, not registry-only declarations or raw."""
    affected = set()
    broad = change in ('X', 'filter')
    reps = set()
    if change == 'hvg':
        for name, info in adata.uns.items():
            if not isinstance(info, dict) or not isinstance(info.get('params'), dict):
                continue
            params = info['params']
            if (info.get('sctidy_kind') == 'pca' or 'variance_ratio' in info) and (
                    params.get('mask_var') == 'highly_variable' or params.get('use_highly_variable') is True):
                if 'X_' + name in adata.obsm:
                    reps.add('X_' + name)
                    affected.add(('obsm', 'X_' + name))
    if broad:
        for name, value in adata.obsm.items():
            if getattr(value, 'dtype', None) is not None and value.dtype.kind in 'iuf':
                reps.add(name)
            elif isinstance(value, pd.DataFrame) and all(pd.api.types.is_numeric_dtype(t) for t in value.dtypes):
                reps.add(name)
    elif change == 'representation':
        reps.add(key)
    if broad:
        affected.update(('obsm', name) for name in reps)
        affected.update(('obsp', name) for name in adata.obsp)
    graphs = set()
    partitions = set()
    for name, info in adata.uns.items():
        if not isinstance(info, dict):
            continue
        params = info.get('params', {})
        if not isinstance(params, dict):
            continue
        refs = [info.get('distances_key'), info.get('connectivities_key')]
        if any(isinstance(ref, str) and ref in adata.obsp for ref in refs):
            if broad or (change == 'graph' and name == key) or params.get('use_rep') in reps:
                graphs.add(name)
                if change != 'graph' or name != key:
                    affected.add(('uns', name))
                    affected.update(('obsp', ref) for ref in refs if isinstance(ref, str) and ref in adata.obsp)
    if change == 'graph':
        graphs.add(key)
    for name, info in adata.uns.items():
        if not isinstance(info, dict) or not isinstance(info.get('params', {}), dict):
            continue
        params = info.get('params', {})
        graph = params.get('neighbors_key', 'neighbors')
        kind = info.get('sctidy_kind')
        if (kind == 'umap' or ('a' in params and 'b' in params)) and (broad or graph in graphs):
            if 'X_' + name in adata.obsm:
                affected.add(('obsm', 'X_' + name))
        if (kind in ('leiden', 'louvain') or all(p in params for p in ('resolution', 'n_iterations'))) and (broad or graph in graphs):
            if name in adata.obs:
                partitions.add(name)
                affected.update({('obs', name), ('uns', name)})
    for name, info in adata.uns.items():
        if not isinstance(info, dict) or not isinstance(info.get('params', {}), dict):
            continue
        params = info.get('params', {})
        if 'names' in info and 'scores' in info and (broad or params.get('groupby') in partitions or
                (change == 'partition' and params.get('groupby') == key)):
            affected.add(('uns', name))
    return sorted(affected - set(exclude))


def _warn_downstream(adata, *, change='X', key=None, exclude=(), context=''):
    keys = _downstream_keys(adata, change=change, key=key, exclude=exclude)
    if keys:
        slots = ', '.join(f'{axis}[{name!r}]' for axis, name in keys)
        warnings.warn(f'Existing downstream results retained, not recomputed; reassess {slots}. {context}',
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
