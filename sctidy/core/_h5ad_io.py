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
