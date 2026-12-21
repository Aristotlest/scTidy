"""Let anndata's h5ad/zarr writers store ``sctidy_dict`` like a plain ``dict`` (private).

anndata picks a writer by the exact value type, so a ``sctidy_dict`` stored in
``uns`` (``obj.uns['qc'] = qc``) would raise ``IORegistryError`` in
``write_h5ad``/``write_zarr``/``sc.write``. :func:`register` adds ``sctidy_dict``
to anndata's IO registry with the ``dict`` encoding and writer, so the file is
identical to one written from a plain dict and reads back as a plain dict.

The registry is anndata-internal (``anndata._io.specs.registry._REGISTRY``; no
public API in anndata 0.12). If it is missing or changed, :func:`register`
warns once and returns False; ``sctidy_object.write_h5ad`` still works, because
it writes a checked copy of ``uns`` in which every ``sctidy_dict`` is a ``dict``
(:func:`plan_h5ad`).
"""
import sys
import warnings

_state = None          # None: not tried; True: registered; False: unavailable


def registered():
    """True once sctidy_dict is registered with anndata's writers."""
    return _state is True


def register():
    """Register sctidy_dict with anndata's h5ad and zarr writers (idempotent).

    Does nothing until anndata is imported. Returns True when registered.
    """
    global _state
    if _state is not None:
        return _state
    if 'anndata' not in sys.modules:
        return False
    try:
        from anndata._io.specs import methods
        from anndata._io.specs.registry import _REGISTRY
        from anndata.compat import H5Group, ZarrGroup
        from sctidy.core.tidy_dict import sctidy_dict
        spec = _REGISTRY.write_specs[dict]
        for group in (H5Group, ZarrGroup):
            if (group, dict, frozenset()) not in _REGISTRY.write:
                raise LookupError(f'no dict writer for {group.__name__}')
            if (group, sctidy_dict, frozenset()) not in _REGISTRY.write:
                _REGISTRY.register_write(group, sctidy_dict, spec)(methods.write_mapping)
    except Exception as exc:   # anndata internals moved: fall back, never break import
        _state = False
        warnings.warn(f'could not register sctidy_dict with the anndata writers ({type(exc).__name__}: '
                      f'{exc}); sctidy_object.write_h5ad converts sctidy_dict values in uns to dict, '
                      'other writers need dict values', UserWarning, stacklevel=2)
        return False
    _state = True
    return True


# ---------------------------------------------------------------------------
# Writable copies of uns/obs/var and atomic h5ad writes (private)
# ---------------------------------------------------------------------------
#
# anndata writes a fixed set of value types and fails half-way for anything else,
# leaving a partial file behind. ``plan_h5ad`` checks an AnnData before writing:
# values with an unambiguous h5ad form are replaced in a temporary copy (the
# object itself is never modified), values with none are reported together in one
# TypeError, and ``write_atomic`` writes to a temporary file that replaces the
# target only after a complete write.

_LEAF_SCALARS = (str, bool, int, float)
_MAX_LISTED = 12


class H5adPlan:
    """Temporary attribute swaps that make an AnnData writable, plus conversion notes."""

    def __init__(self):
        self.swaps = []        # (owner, attribute, writable value)
        self.notes = []        # 'uns['x']: tuple -> list'
        self.errors = []       # 'uns['x']: plotnine.ggplot.ggplot'

    def applied(self):
        """Context manager: swap the writable values in, restore the originals afterwards."""
        from contextlib import contextmanager

        @contextmanager
        def swap():
            done = []
            try:
                for owner, attr, value in self.swaps:
                    done.append((owner, attr, getattr(owner, attr)))
                    setattr(owner, attr, value)
                yield
            finally:
                for owner, attr, old in reversed(done):
                    setattr(owner, attr, old)
        return swap()


def _registry_types():
    try:
        from anndata._io.specs.registry import _REGISTRY
        from anndata.compat import H5Group
        return {t if isinstance(t, type) else t[0] for g, t, _ in _REGISTRY.write if g is H5Group}
    except Exception:          # anndata internals moved: accept only the basic types below
        return set()


def _qualname(value):
    kind = type(value)
    return kind.__name__ if kind.__module__ == 'builtins' else f'{kind.__module__}.{kind.__qualname__}'


def _str_key(key, path, keys, plan):
    if isinstance(key, str):
        name = key
    elif isinstance(key, (bool, int, float)) or _is_np_scalar(key):
        name = str(key)
        plan.notes.append(f'{path}: key {key!r} -> {name!r}')
    else:
        plan.errors.append(f'{path}: key {key!r} ({_qualname(key)}) is not a string')
        return None
    if '/' in name:
        plan.errors.append(f'{path}: key {name!r} contains "/", which h5ad does not allow')
        return None
    if name in keys:
        plan.errors.append(f'{path}: keys collide as {name!r} after conversion to str')
        return None
    return name


def _is_np_scalar(value):
    import numpy as np
    return isinstance(value, np.generic)


def _scalar_kind(value):
    import numpy as np
    if isinstance(value, (bool, np.bool_)):
        return 'bool'
    if isinstance(value, (str, np.str_)):
        return 'str'
    if isinstance(value, (int, float, np.integer, np.floating)):
        return 'num'
    return None


def _clean_frame(frame, path, plan):
    """Writable copy of a DataFrame (or the frame itself when nothing needs changing)."""
    import numpy as np
    import pandas as pd
    from pandas.api import types as pdt
    out = None

    def frame_copy():
        nonlocal out
        if out is None:
            out = frame.copy(deep=False)
        return out

    def flat(index):
        if isinstance(index, pd.MultiIndex):
            return pd.Index(['|'.join(map(str, t)) for t in index], name=None), 'MultiIndex -> "a|b" strings'
        if isinstance(index, pd.DatetimeIndex) or isinstance(index, (pd.TimedeltaIndex, pd.PeriodIndex)):
            return index.astype(str), f'{index.dtype} -> str'
        if index.dtype == object and not all(isinstance(v, str) for v in index):
            return index.map(str), 'object -> str'
        return None, None

    new, note = flat(frame.index)
    if new is not None:
        if len(new.unique()) < len(frame.index.unique()):
            plan.errors.append(f'{path}.index: labels collide after conversion to str')
            return frame
        frame_copy().index = new
        plan.notes.append(f'{path}.index: {note}')
    if isinstance(frame.columns, pd.MultiIndex) or not all(isinstance(c, str) for c in frame.columns):
        names = (['|'.join(map(str, t)) for t in frame.columns] if isinstance(frame.columns, pd.MultiIndex)
                 else [str(c) for c in frame.columns])
        if len(set(names)) != len(names):
            plan.errors.append(f'{path}: column names collide after conversion to str: {names!r}')
            return frame
        frame_copy().columns = names
        plan.notes.append(f'{path}.columns: -> str')
    for position, column in enumerate(frame.columns):
        values = frame.iloc[:, position]
        name = (frame_copy().columns[position] if out is not None else column)
        where = f'{path}[{name!r}]'
        dtype = values.dtype
        if isinstance(dtype, pd.CategoricalDtype):
            cats = dtype.categories
            if cats.dtype == object and not all(isinstance(c, str) for c in cats):
                labels = [str(c) for c in cats]
                if len(set(labels)) != len(labels):
                    plan.errors.append(f'{where}: categories collide after conversion to str')
                    continue
                frame_copy().isetitem(position, values.cat.rename_categories(labels))
                plan.notes.append(f'{where}: categories -> str')
            continue
        if pdt.is_bool_dtype(dtype) and not pdt.is_extension_array_dtype(dtype):
            continue
        if pdt.is_numeric_dtype(dtype) and not pdt.is_extension_array_dtype(dtype):
            continue
        if str(dtype) in ('Int8', 'Int16', 'Int32', 'Int64', 'UInt8', 'UInt16', 'UInt32', 'UInt64', 'boolean'):
            continue
        if str(dtype) in ('Float32', 'Float64'):
            frame_copy().isetitem(position, values.astype(float))
            plan.notes.append(f'{where}: {dtype} -> float (missing -> NaN)')
            continue
        raw = list(values)
        if dtype == object and all(isinstance(v, str) for v in raw):
            continue                                   # plain strings: anndata writes them
        gone = np.asarray(pd.isna(values), dtype=bool)
        kinds = {_scalar_kind(v) for v, na in zip(raw, gone) if not na}
        if kinds == {'bool'}:
            frame_copy().isetitem(position, pd.array([None if na else bool(v) for v, na in zip(raw, gone)],
                                                     dtype='boolean'))
            plan.notes.append(f'{where}: {dtype} -> nullable boolean')
            continue
        if dtype == object and kinds == {'num'}:
            present = [v for v, na in zip(raw, gone) if not na]
            integers = [int(v) for v in present if isinstance(v, (int, np.integer))]
            if len(integers) == len(present):
                lo, hi = min(integers), max(integers)
                target = 'UInt64' if hi > np.iinfo(np.int64).max else 'Int64'
                bounds = np.iinfo(target.lower())
                if lo < bounds.min or hi > bounds.max:
                    plan.errors.append(f'{where}: integers cannot be represented losslessly in 64 bits')
                    continue
                frame_copy().isetitem(position, pd.array(values.to_numpy(), dtype=target))
                plan.notes.append(f'{where}: object -> {target}')
                continue
            if any(abs(v) > 2**53 and (abs(v).bit_length() > 1023 or int(float(v)) != v) for v in integers):
                plan.errors.append(f'{where}: mixed numeric values lose integer precision as float')
                continue
            frame_copy().isetitem(position, np.array([np.nan if na else float(v) for v, na in zip(raw, gone)]))
            plan.notes.append(f'{where}: object -> float (missing -> NaN)')
            continue
        labels = [None if na else _text(v) for v, na in zip(raw, gone)]
        # Mixed object columns can contain distinct IDs such as 1 and "1".
        if dtype == object:
            seen = {}
            for value, label in zip(raw, labels):
                if label is None:
                    continue
                kind = _scalar_kind(value) or type(value)
                if seen.setdefault(label, kind) != kind:
                    plan.errors.append(f'{where}: values collide after conversion to str')
                    break
        frame_copy().isetitem(position, pd.Categorical(labels))
        plan.notes.append(f'{where}: {dtype} -> categorical of strings (missing kept)')
    return frame if out is None else out


def _text(value):
    import datetime as _dt
    if isinstance(value, (_dt.datetime, _dt.date, _dt.time)):
        return value.isoformat()
    return str(value)


def _clean(value, path, plan, writable):
    """Writable form of one uns value, recording notes and errors in ``plan``."""
    import datetime as _dt
    import numpy as np
    import pandas as pd
    from pathlib import PurePath
    adata_cls = getattr(sys.modules.get('anndata'), 'AnnData', None)
    wrapper_cls = getattr(sys.modules.get('sctidy.core.tidy_object'), 'sctidy_object', None)

    if value is None or isinstance(value, _LEAF_SCALARS) or isinstance(value, (np.number, np.bool_, np.str_)):
        return value
    if isinstance(value, dict):
        out, changed = {}, type(value) is not dict
        for key, item in value.items():
            name = _str_key(key, path, out, plan)
            if name is None:
                continue
            new = _clean(item, f'{path}[{name!r}]', plan, writable)
            changed = changed or name is not key or new is not item
            out[name] = new
        return out if changed else value
    if wrapper_cls is not None and isinstance(value, wrapper_cls):
        value = value.adata
    if adata_cls is not None and isinstance(value, adata_cls):
        _plan_adata(value, path, plan, writable)
        return value
    if isinstance(value, pd.DataFrame):
        return _clean_frame(value, path, plan)
    if isinstance(value, pd.Series):
        name = 'value' if value.name is None else str(value.name)
        plan.notes.append(f'{path}: Series -> one-column DataFrame {name!r}')
        return _clean_frame(value.to_frame(name), path, plan)
    if isinstance(value, pd.Index) and not isinstance(value, pd.MultiIndex):
        plan.notes.append(f'{path}: Index -> list')
        return _clean(value.tolist(), path, plan, writable)
    if isinstance(value, (pd.Timestamp, _dt.datetime, _dt.date, _dt.time)):
        plan.notes.append(f'{path}: {_qualname(value)} -> ISO string')
        return value.isoformat()
    if isinstance(value, (np.datetime64, np.timedelta64, pd.Timedelta)):
        plan.notes.append(f'{path}: {_qualname(value)} -> string')
        return str(value)
    if isinstance(value, PurePath):
        plan.notes.append(f'{path}: path -> string')
        return str(value)
    if isinstance(value, (set, frozenset)):
        plan.notes.append(f'{path}: {type(value).__name__} -> sorted list')
        return _clean(sorted(value, key=lambda v: (type(v).__name__, str(v))), path, plan, writable)
    if isinstance(value, np.ndarray):
        if value.dtype.kind in 'Mm':
            plan.notes.append(f'{path}: {value.dtype} array -> string array')
            return value.astype(str)
        if value.dtype.kind != 'O' or all(isinstance(v, str) for v in value.flat):
            return value
        if value.ndim != 1:
            plan.errors.append(f'{path}: {value.ndim}-D object array with non-string values')
            return value
        plan.notes.append(f'{path}: object array -> list')
        return _clean(value.tolist(), path, plan, writable)
    if isinstance(value, (list, tuple)):
        if isinstance(value, tuple):
            plan.notes.append(f'{path}: tuple -> list')
        # Scalars only (anndata stores them as one array; mixed str/number become strings, as
        # anndata always did); None, containers or arrays as items -> dict keyed by position.
        if all(_scalar_kind(v) is not None for v in value):
            return list(value) if isinstance(value, tuple) else value
        plan.notes.append(f'{path}: list with None or nested items -> dict keyed "0", "1", ...')
        return {str(i): _clean(v, f'{path}[{i}]', plan, writable) for i, v in enumerate(value)}
    if type(value) in writable:
        return value
    import scipy.sparse as sp
    if sp.issparse(value) or isinstance(value, pd.Categorical):
        return value
    plan.errors.append(f'{path}: {_qualname(value)}')
    return value


def _plan_adata(adata, label, plan, writable):
    """Add the swaps that make ``adata``'s uns/obs/var writable (recursing into nested AnnData)."""
    uns = adata.uns
    clean = _clean(dict(uns), f'{label}.uns' if label else 'uns', plan, writable)
    if clean is not uns and any(clean.get(k) is not uns.get(k) for k in set(clean) | set(uns)):
        plan.swaps.append((adata, 'uns', clean))
    for attr in ('obs', 'var'):
        frame = getattr(adata, attr)
        new = _clean_frame(frame, f'{label}.{attr}' if label else attr, plan)
        if new is not frame:
            plan.swaps.append((adata, attr, new))
    if adata.raw is not None:
        frame = adata.raw.var
        new = _clean_frame(frame, f'{label}.raw.var' if label else 'raw.var', plan)
        if new is not frame:
            # Raw.var is read-only. Swap its backing table for the write only.
            plan.swaps.append((adata.raw, '_var', new))


def plan_h5ad(adata, label=''):
    """``H5adPlan`` for writing ``adata``; raises TypeError listing every unwritable value."""
    register()
    plan = H5adPlan()
    _plan_adata(adata, label, plan, _registry_types())
    if plan.errors:
        shown = plan.errors[:_MAX_LISTED]
        more = len(plan.errors) - len(shown)
        raise TypeError('cannot write to h5ad; no h5ad form for: ' + '; '.join(shown)
                        + (f'; and {more} more' if more else '')
                        + '. Nothing was written. Remove these entries (save figures with .save(...)), '
                          'or keep the whole object with sctidy.save_session.')
    return plan


def warn_conversions(plan, stacklevel=3):
    if not plan.notes:
        return
    shown = plan.notes[:_MAX_LISTED]
    more = len(plan.notes) - len(shown)
    warnings.warn('h5ad stores some values in a converted form (they read back as the converted type): '
                  + '; '.join(shown) + (f'; and {more} more' if more else ''),
                  UserWarning, stacklevel=stacklevel)


def write_atomic(adata, filename, plan, **kwargs):
    """Write ``adata`` to ``filename`` through a temporary file in the same directory."""
    from copy import copy
    import os
    import secrets
    from pathlib import Path
    import pandas as pd

    convert = kwargs.pop('convert_strings_to_categoricals', False)

    def write(path):
        with plan.applied():
            # AnnData converts string columns in place. Detach only the tables
            # on a shallow owner so the expression matrices stay shared.
            out = copy(adata)
            if convert:
                out._obs = pd.DataFrame(adata.obs, copy=False)
                out._var = pd.DataFrame(adata.var, copy=False)
                if adata.raw is not None:
                    out._raw = copy(adata.raw)
                    out._raw._var = pd.DataFrame(adata.raw.var, copy=False)
                out.strings_to_categoricals()
                if out.raw is not None:
                    out.strings_to_categoricals(out.raw.var)
            if convert or plan.swaps:
                # The file's baseline must describe the converted metadata.
                from sctidy.core import _native
                out._uns = dict(adata.uns)
                _native.refresh(out)
            if adata.isbacked:
                out.file = copy(adata.file)
            out.write_h5ad(path, convert_strings_to_categoricals=False, **kwargs)

    dest = Path(filename)
    if adata.isbacked:                  # the target may be the backing file: write in place
        write(dest)
        return
    tmp = dest.with_name(f'.{dest.name}.{secrets.token_hex(6)}.tmp.h5ad')
    try:
        write(tmp)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()


# ---------------------------------------------------------------------------
# Update obs, var, uns and obsm of an existing h5ad file (private)
# ---------------------------------------------------------------------------
#
# ``update_metadata`` first checks that everything it does not write (cell and
# feature names, X, layers, varm, obsp, varp and raw) equals the object, so the
# file never pairs new metadata with old matrices. Differences in obs, var, uns
# and obsm are detected automatically.
#
# When only obs/var/uns changed, a new file is written next to the old one:
# every other element is copied with HDF5 object copy (stored chunks are copied
# without decompressing), obs, var and uns are written fresh, and the new file
# replaces the old one. The file does not grow with repeated updates, and a
# failed write leaves it as it was.
#
# When obsm also changed, the changes are applied in place: the new metadata
# and the changed obsm keys are first written under temporary names, the old
# elements are moved into a backup group, and the temporary elements are moved
# into place. Any failure rolls the file back to the backup; if the in-place
# update cannot be completed safely, the atomic whole-file rewrite above is
# used instead. Matrices such as X, layers and obsp are never rewritten.

_CHUNK_BYTES = 1 << 26
_METADATA = ('obs', 'var', 'uns')
_SLOT_NAMES = ('layers', 'varm', 'obsp', 'varp')
_OBSM = 'obsm'


def _stream_sum(array, index=False):
    """Adler-32 of ``array`` (NumPy array or h5py dataset), read in row chunks.

    Sparse index arrays are summed as int64 values: their dtype may differ between memory and file.
    """
    import zlib
    import numpy as np
    dtype = np.dtype('int64') if index else np.dtype(array.dtype).newbyteorder('=')
    shape = tuple(array.shape)
    if not shape:
        return zlib.adler32(np.asarray(array[()], dtype=dtype).reshape(-1).view(np.uint8))
    row = max(1, int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize)
    step = max(1, _CHUNK_BYTES // row)
    value = 1
    for start in range(0, shape[0], step):
        block = np.ascontiguousarray(np.asarray(array[start:start + step], dtype=dtype))
        value = zlib.adler32(block.reshape(-1).view(np.uint8), value)
    return value


def _memory_summary(value, label):
    """Comparable summary of one in-memory element (matrix, array or table)."""
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    from sctidy.core import _native
    if sp.issparse(value):
        matrix = value if value.format in ('csr', 'csc') else sp.csr_matrix(value)
        return ('sparse', matrix.format, str(np.dtype(matrix.dtype).newbyteorder('=')),
                [int(n) for n in matrix.shape], int(matrix.nnz), _stream_sum(matrix.data),
                _stream_sum(matrix.indices, index=True), _stream_sum(matrix.indptr, index=True))
    if isinstance(value, pd.DataFrame):
        return ('table', [int(n) for n in value.shape], [str(c) for c in value.columns],
                _native._index_hash(value.index), _native._frame_hash(value))
    if isinstance(value, np.ndarray):
        if value.dtype.kind in 'OSUT':
            hashed = pd.util.hash_array(np.asarray(value, dtype=object).ravel())
            return ('text', [int(n) for n in value.shape], _stream_sum(hashed))
        return ('dense', str(np.dtype(value.dtype).newbyteorder('=')), [int(n) for n in value.shape],
                _stream_sum(value))
    raise ValueError(f'{label} is a {_qualname(value)}, which update_h5ad cannot compare with the '
                     'file; use write_h5ad')


def _file_summary(element, label):
    """Summary of one h5ad element, comparable with ``_memory_summary``."""
    import h5py
    import numpy as np
    from anndata.io import read_elem
    encoding = element.attrs.get('encoding-type')
    if isinstance(element, h5py.Group):
        if encoding in ('csr_matrix', 'csc_matrix'):
            data = element['data']
            return ('sparse', encoding[:3], str(np.dtype(data.dtype).newbyteorder('=')),
                    [int(n) for n in element.attrs['shape']], int(data.shape[0]), _stream_sum(data),
                    _stream_sum(element['indices'], index=True),
                    _stream_sum(element['indptr'], index=True))
        if encoding != 'dataframe':
            raise ValueError(f'{label} in the file is stored as {encoding!r}, which update_h5ad '
                             'cannot compare; use write_h5ad')
    elif element.dtype.kind not in 'OSU' and encoding != 'string-array':
        return ('dense', str(np.dtype(element.dtype).newbyteorder('=')), [int(n) for n in element.shape],
                _stream_sum(element))
    return _memory_summary(read_elem(element), label)


def _file_shape(element):
    import h5py
    if isinstance(element, h5py.Group):
        if 'shape' in element.attrs:
            return [int(n) for n in element.attrs['shape']]
        index = element.attrs.get('_index')
        if index is not None and index in element:
            return [int(element[index].shape[0])]
        return None
    return [int(n) for n in element.shape]


def _memory_shape(value):
    shape = getattr(value, 'shape', None)
    if shape is None:
        return None
    shape = [int(n) for n in shape]
    import pandas as pd
    return shape[:1] if isinstance(value, pd.DataFrame) else shape


def _file_names(group):
    import numpy as np
    from anndata.io import read_elem
    return np.asarray(read_elem(group[group.attrs['_index']]), dtype=object)


def _unchanged_problems(f, adata, check_matrices):
    """What in file ``f`` differs from ``adata`` outside obs, var, uns and obsm (empty if nothing)."""
    import numpy as np
    problems = []
    for axis, names in (('obs', adata.obs_names), ('var', adata.var_names)):
        if axis not in f:
            problems.append(f'the file has no {axis}')
            continue
        stored = _file_names(f[axis])
        what = 'cells' if axis == 'obs' else 'features'
        if len(stored) != len(names):
            problems.append(f'{len(stored)} {what} in the file, {len(names)} in the object')
        elif not np.array_equal(stored, np.asarray(names, dtype=object)):
            problems.append(f'{what} names or their order differ')
    if problems:
        return problems

    def compare(label, element, value):
        if check_matrices:
            if _file_summary(element, label) != _memory_summary(value, label):
                problems.append(f'{label} differs')
        elif _file_shape(element) != _memory_shape(value):
            problems.append(f'{label} shape differs')

    def compare_slot(label, group, mapping):
        stored = set(group) if group is not None else set()
        held = set(mapping)
        for key in sorted(stored - held):
            problems.append(f'{label}[{key!r}] is in the file, not in the object')
        for key in sorted(held - stored):
            problems.append(f'{label}[{key!r}] is in the object, not in the file')
        for key in sorted(stored & held):
            compare(f'{label}[{key!r}]', group[key], mapping[key])

    if ('X' in f) != (adata.X is not None):
        problems.append('X is in only one of the file and the object')
    elif adata.X is not None:
        compare('X', f['X'], adata.X)
    for name in _SLOT_NAMES:
        compare_slot(name, f[name] if name in f else None, getattr(adata, name))
    raw = adata.raw
    if ('raw' in f) != (raw is not None):
        problems.append('raw is in only one of the file and the object')
    elif raw is not None:
        group = f['raw']
        compare('raw.X', group['X'], raw.X)
        stored = _file_names(group['var'])
        if not np.array_equal(stored, np.asarray(raw.var_names, dtype=object)):
            problems.append('raw feature names or their order differ')
        elif _file_summary(group['var'], 'raw.var') != _memory_summary(raw.var, 'raw.var'):
            problems.append('raw.var differs')
        compare_slot('raw.varm', group['varm'] if 'varm' in group else None, raw.varm)
    return problems


def _obsm_differences(f, adata, check_matrices):
    """``(write, delete)``: sorted obsm keys to write from ``adata`` and keys to delete from the file.

    With ``check_matrices=False`` common keys are compared by shape only, so a same-shape change
    of values is not detected.
    """
    group = f[_OBSM] if _OBSM in f else None
    stored = set(group) if group is not None else set()
    held = set(adata.obsm)
    write = sorted(held - stored)
    delete = sorted(stored - held)
    for key in sorted(stored & held):
        element = group[key]
        label = f'{_OBSM}[{key!r}]'
        if check_matrices:
            if _file_summary(element, label) != _memory_summary(adata.obsm[key], label):
                write.append(key)
        elif _file_shape(element) != _memory_shape(adata.obsm[key]):
            write.append(key)
    return sorted(write), delete


def _metadata_options(f):
    """Compression of the file's cell names, reused for new metadata."""
    names = f['obs'][f['obs'].attrs['_index']]
    return ({'compression': names.compression, 'compression_opts': names.compression_opts}
            if names.compression else {})


def _element_options(element, value, default):
    """Dataset options for replacing ``element`` with ``value``: keeps its compression and flags."""
    import h5py
    import numpy as np
    if (isinstance(element, h5py.Dataset) and isinstance(value, np.ndarray) and element.compression
            and value.ndim > 0):
        options = {'compression': element.compression, 'compression_opts': element.compression_opts}
        for name in ('shuffle', 'fletcher32', 'scaleoffset'):
            flag = getattr(element, name)
            if flag:
                options[name] = flag
        chunks = element.chunks
        if chunks is not None and len(chunks) == value.ndim and all(
                c <= s for c, s in zip(chunks, value.shape)):
            options['chunks'] = chunks
        return options
    return dict(default)


class _InPlaceFailed(Exception):
    """The in-place update failed and was rolled back; the file can be rewritten whole."""


def _update_in_place(dest, out, options, obsm_write, obsm_delete):
    """Update obs, var, uns and obsm of ``dest`` in place; roll back on any failure.

    Phase one writes every new element under a temporary name (no visible change). Phase two moves
    the replaced or deleted elements into a backup group and moves the temporary elements into
    place. On an error the moves are undone, temporary elements and the backup group are removed,
    and ``_InPlaceFailed`` is raised; the caller then falls back to the atomic whole-file rewrite.
    """
    import secrets
    import h5py
    from anndata.io import write_elem
    token = secrets.token_hex(6)
    values = {'obs': out.obs, 'var': out.var, 'uns': dict(out.uns)}
    with h5py.File(dest, 'r+') as f:
        temp = {}           # (kind, key) -> temporary name
        placed = []         # (kind, key) moved from a temporary name into place
        backed_up = []      # (kind, key, backup name)
        backup_name = f'__sctidy_backup_{token}'
        created_obsm = False
        try:
            for key in _METADATA:
                name = f'__sctidy_new_{token}_{key}'
                temp[('root', key)] = name
                write_elem(f, name, values[key], dataset_kwargs=options)
            group = f[_OBSM] if _OBSM in f else None
            if obsm_write:
                if group is None:
                    group = f.create_group(_OBSM)
                    group.attrs['encoding-type'] = 'dict'
                    group.attrs['encoding-version'] = '0.1.0'
                    created_obsm = True
                for i, key in enumerate(obsm_write):
                    options_key = (_element_options(group[key], out.obsm[key], options)
                                   if key in group else dict(options))
                    name = f'__sctidy_new_{token}_obsm_{i}'
                    temp[(_OBSM, key)] = name
                    write_elem(group, name, out.obsm[key], dataset_kwargs=options_key)
            f.create_group(backup_name)
            for key in _METADATA:
                if key in f:
                    f.move(f'/{key}', f'/{backup_name}/{key}')
                    backed_up.append(('root', key, key))
            for i, key in enumerate(sorted((set(obsm_write) | set(obsm_delete)) & set(group or ()))):
                bname = f'obsm_{i}'
                f.move(f'/{_OBSM}/{key}', f'/{backup_name}/{bname}')
                backed_up.append((_OBSM, key, bname))
            for key in _METADATA:
                f.move(f'/{temp[("root", key)]}', f'/{key}')
                placed.append(('root', key))
            for key in obsm_write:
                f.move(f'/{_OBSM}/{temp[(_OBSM, key)]}', f'/{_OBSM}/{key}')
                placed.append((_OBSM, key))
        except Exception as exc:
            rolled_back = True
            try:
                for kind, key in reversed(placed):
                    path = f'/{key}' if kind == 'root' else f'/{_OBSM}/{key}'
                    if path in f:
                        del f[path]
                for kind, key, bname in reversed(backed_up):
                    target = f'/{key}' if kind == 'root' else f'/{_OBSM}/{key}'
                    f.move(f'/{backup_name}/{bname}', target)
                if backup_name in f:
                    del f[backup_name]
                for (kind, _), name in temp.items():
                    holder = f if kind == 'root' else (f[_OBSM] if _OBSM in f else None)
                    if holder is not None and name in holder:
                        del holder[name]
                if created_obsm and _OBSM in f and not len(f[_OBSM]):
                    del f[_OBSM]
                f.flush()
            except Exception as rollback_exc:
                rolled_back = False
                warnings.warn(f'in-place update failed and rollback also failed: {rollback_exc}; '
                              f'file may be in an inconsistent state', UserWarning, stacklevel=4)
            if rolled_back:
                raise _InPlaceFailed(str(exc)) from exc
            # Rollback failed; original file may be corrupted
            raise RuntimeError(f'in-place update failed and rollback also failed; file may be corrupted. '
                               f'Original error: {exc}') from exc
        else:
            del f[backup_name]
            f.flush()


def _rewrite_file(dest, out, options, obsm_write=(), obsm_delete=()):
    """Write a new h5ad next to ``dest`` and replace ``dest`` atomically."""
    import os
    import secrets
    import shutil
    import h5py
    from anndata.io import write_elem
    tmp = dest.with_name(f'.{dest.name}.{secrets.token_hex(6)}.tmp.h5ad')
    values = {'obs': out.obs, 'var': out.var, 'uns': dict(out.uns)}
    try:
        with h5py.File(dest, 'r') as f:
            with h5py.File(tmp, 'w') as g:
                for name, value in f.attrs.items():
                    g.attrs[name] = value
                changed_obsm = bool(obsm_write or obsm_delete)
                for key in f:
                    if key in _METADATA:
                        continue
                    if key == _OBSM and changed_obsm:
                        group = g.create_group(_OBSM)
                        for attr, value in f[_OBSM].attrs.items():
                            group.attrs[attr] = value
                        for sub in f[_OBSM]:
                            if sub in obsm_write or sub in obsm_delete:
                                continue
                            f[_OBSM].copy(f[_OBSM][sub], group, name=sub)
                        for sub in obsm_write:
                            options_sub = (_element_options(f[_OBSM][sub], out.obsm[sub], options)
                                           if sub in f[_OBSM] else dict(options))
                            write_elem(group, sub, out.obsm[sub], dataset_kwargs=options_sub)
                        continue
                    f.copy(f[key], g, name=key)
                # If the file had no obsm group but we have new keys to write, create it now
                if changed_obsm and _OBSM not in f and obsm_write:
                    group = g.create_group(_OBSM)
                    group.attrs['encoding-type'] = 'dict'
                    group.attrs['encoding-version'] = '0.1.0'
                    for sub in obsm_write:
                        write_elem(group, sub, out.obsm[sub], dataset_kwargs=dict(options))
                for key in _METADATA:
                    write_elem(g, key, values[key], dataset_kwargs=options)
        shutil.copymode(dest, tmp)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def update_metadata(adata, filename, *, check_matrices=True):
    """Update obs, var, uns and obsm of the h5ad ``filename``; everything else must equal ``adata``."""
    from copy import copy
    from pathlib import Path
    import h5py
    from sctidy.core import _native
    if type(check_matrices) is not bool:
        raise TypeError('check_matrices must be True or False')
    path = Path(filename)
    if not path.is_file():
        raise FileNotFoundError(f'{path} does not exist; update_h5ad changes an existing file '
                                '(use write_h5ad to create one)')
    if adata.isbacked:
        raise ValueError('update_h5ad needs an in-memory object; a backed object writes to its file '
                         'with write_h5ad')
    dest = path.resolve()                # through a symlink, replace its target
    with _native.saved(adata):           # the file records native edits; the object is restored
        plan = plan_h5ad(adata)          # TypeError before anything is written
        if adata.is_view and plan.swaps:
            adata = adata.copy()
            plan = plan_h5ad(adata)
        warn_conversions(plan)
        with plan.applied():
            out = copy(adata)
            if plan.swaps:                # the file's baseline must describe the converted metadata
                out._uns = dict(adata.uns)
                _native.refresh(out)
            with h5py.File(dest, 'r') as f:
                if f.attrs.get('encoding-type') != 'anndata':
                    raise ValueError(f'{path} is not an AnnData h5ad file')
                problems = _unchanged_problems(f, out, check_matrices)
                if problems:
                    raise ValueError(
                        f'{path} does not hold the data of this object outside obs, var, uns and '
                        'obsm: '
                        + '; '.join(problems[:_MAX_LISTED])
                        + (f'; and {len(problems) - _MAX_LISTED} more'
                           if len(problems) > _MAX_LISTED else '')
                        + '. Nothing was written. Use write_h5ad to write the whole object.')
                obsm_write, obsm_delete = _obsm_differences(f, out, check_matrices)
                options = _metadata_options(f)
            if obsm_write or obsm_delete:
                try:
                    _update_in_place(dest, out, options, obsm_write, obsm_delete)
                except _InPlaceFailed:
                    _rewrite_file(dest, out, options, obsm_write, obsm_delete)
            else:
                _rewrite_file(dest, out, options)


# ---------------------------------------------------------------------------
# {key: object} dict <-> directory of h5ad files plus a JSON manifest
# ---------------------------------------------------------------------------
DICT_MANIFEST = 'sctidy_dict.json'
DICT_FORMAT = 'sctidy-dict-h5ad'
DICT_FORMAT_VERSION = 1


def _file_stem(key, used):
    import re
    stem = re.sub(r'[^A-Za-z0-9._-]+', '_', key).lstrip('.') or '_'
    name, n = stem, 1
    while name.lower() in used:
        n += 1
        name = f'{stem}_{n}'
    used.add(name.lower())
    return name + '.h5ad'


def write_dict(objects, directory, *, overwrite=False, **kwargs):
    """Write a ``{str: sctidy_object | AnnData}`` dict as one h5ad per key plus a manifest."""
    import json
    import os
    import secrets
    from pathlib import Path
    import anndata as ad
    from sctidy import __version__
    from sctidy.core.tidy_object import sctidy_object
    if not isinstance(overwrite, bool):
        raise TypeError('overwrite must be True or False')
    if not objects:
        raise ValueError('nothing to write: the dict is empty')
    bad_keys = [k for k in objects if not isinstance(k, str)]
    if bad_keys:
        raise TypeError(f'keys must be strings (they become file names); got {bad_keys!r}')
    bad = {k: _qualname(v) for k, v in objects.items() if not isinstance(v, (sctidy_object, ad.AnnData))}
    if bad:
        raise TypeError('write_h5ad needs a dict whose values are all sctidy_object or AnnData; other '
                        f'values: {bad!r}. Use sctidy.save_session to keep mixed results (plots, tables, '
                        'nested dicts) together.')
    target = Path(directory)
    if target.exists() and not target.is_dir():
        raise NotADirectoryError(f'{target} exists and is not a directory')
    if not target.parent.is_dir():
        raise FileNotFoundError(f'parent directory {target.parent} does not exist')
    used = set()
    files = {k: _file_stem(k, used) for k in objects}
    existing = [n for n in [DICT_MANIFEST, *files.values()] if (target / n).exists()]
    if existing and not overwrite:
        raise FileExistsError(f'{target} already holds {existing!r}; pass overwrite=True to replace them')
    adatas = {k: (v.adata if isinstance(v, sctidy_object) else v) for k, v in objects.items()}
    plans, errors = {}, []
    for key, adata in adatas.items():          # check every object before writing any file
        try:
            plans[key] = plan_h5ad(adata, label=f'[{key!r}]')
        except TypeError as exc:
            errors.append(str(exc).split('. Nothing was written.')[0].removeprefix(
                'cannot write to h5ad; no h5ad form for: '))
    if errors:
        raise TypeError('cannot write to h5ad; no h5ad form for: ' + '; '.join(errors)
                        + '. Nothing was written. Remove these entries (save figures with .save(...)), '
                          'or keep the whole dict with sctidy.save_session.')
    notes = H5adPlan()
    for plan in plans.values():
        notes.notes += plan.notes
    warn_conversions(notes, stacklevel=4)
    # Never replace a file referenced by the live manifest. Publish the whole
    # batch by swapping the manifest only after every new file is complete.
    retire = []
    if (target / DICT_MANIFEST).exists():
        import re
        _, previous = read_dict_manifest(target)
        # Retire only files named by this writer for the same key. Preserve
        # custom filenames and any file still backing an input object.
        backed = {a.filename.resolve() for a in adatas.values() if a.isbacked}
        old_used = set()
        for key, path in previous.items():
            stem = _file_stem(key, old_used).removesuffix('.h5ad')
            if (key in files and re.fullmatch(re.escape(stem) + r'(?:\.[0-9a-f]{16})?\.h5ad', path.name)
                    and path.resolve() not in backed):
                retire.append(path)
    if existing:
        batch = secrets.token_hex(8)
        files = {key: f'{Path(name).stem}.{batch}.h5ad' for key, name in files.items()}
        if any((target / name).exists() for name in files.values()):
            raise FileExistsError('batch file already exists')
    target.mkdir(exist_ok=True)
    manifest = {'format': DICT_FORMAT, 'format_version': DICT_FORMAT_VERSION,
                'sctidy_version': __version__, 'type': type(objects).__name__,
                'keys': list(files), 'files': files}
    tmp = target / f'.{DICT_MANIFEST}.{secrets.token_hex(6)}.tmp'
    pending = []
    try:
        tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        for key, adata in adatas.items():
            plan = plans[key]
            if adata.is_view and plan.swaps:
                adata = adata.copy()
                plan = plan_h5ad(adata, label=f'[{key!r}]')
            path = target / files[key]
            pending.append(path)
            write_atomic(adata, path, plan, **kwargs)
        os.replace(tmp, target / DICT_MANIFEST)
    finally:
        # The temporary manifest disappears at commit, even on interruption.
        if tmp.exists():
            tmp.unlink()
            for path in pending:
                path.unlink(missing_ok=True)
    for path in retire:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            warnings.warn(f'new batch saved, could not remove previous file: {exc}', stacklevel=3)


def read_dict_manifest(directory):
    """``(keys, {key: Path})`` from a directory written by ``write_dict``."""
    import json
    from pathlib import Path
    root = Path(directory)
    path = root / DICT_MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f'{path} not found; read_h5ad_dict reads a directory written by '
                                'sctidy_dict.write_h5ad (use read_sc_object for one .h5ad file)')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(manifest, dict) or manifest.get('format') != DICT_FORMAT:
        raise ValueError(f'{path} is not a sctidy_dict h5ad manifest')
    version = manifest.get('format_version')
    if not isinstance(version, int) or version > DICT_FORMAT_VERSION:
        raise ValueError(f'{path} has format_version {version!r}; this sctidy reads up to '
                         f'{DICT_FORMAT_VERSION} (update sctidy)')
    keys, files = manifest.get('keys'), manifest.get('files')
    if (not isinstance(keys, list) or not isinstance(files, dict) or set(keys) != set(files)
            or len(set(keys)) != len(keys)):
        raise ValueError(f'{path}: keys and files do not match')
    out = {}
    for key in keys:
        name = files[key]
        if (not isinstance(name, str) or Path(name).name != name or name in ('.', '..')
                or not name.endswith('.h5ad')):
            raise ValueError(f'{path}: invalid file name {name!r} for key {key!r}')
        if not (root / name).is_file():
            raise FileNotFoundError(f'{root / name} (key {key!r}) is missing')
        out[key] = root / name
    return keys, out
