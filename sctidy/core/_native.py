"""Native AnnData/Scanpy operations on a ``sctidy_object``.

``obj.adata`` (and the AnnData slot properties such as ``obj.X``) accessed from
code outside the ``sctidy`` package hands the wrapped AnnData to the user:

* :func:`expose` makes its matrices (and shared ``uns`` arrays) writable. Read-only slot aliases (0.5.0
  slot-level sharing, ``single_cell._shared_copy``) that no other object holds
  any more are made writable in place (no copy); a slot whose buffer another
  object still holds is copied, so a native in-place edit never reaches another
  object. The AnnData is marked as exposed, and ``_shared_copy`` copies (rather
  than aliases) the slots of an exposed AnnData, so later results do not share
  buffers the user can still write through.
* A fingerprint of the data (shapes, names, checksums of every matrix, hashes
  of obs/var columns and of the top-level ``uns`` entries) is stored as JSON in
  ``uns['sctidy']['native_baseline']`` (not for views, which writing ``uns``
  would turn into copies, nor for backed objects). The next scTidy step on the
  object (and ``write_h5ad``, the metadata verbs, ``get_history``/``methods_text``)
  compares the data with it; a difference is recorded as one history step
  ``untracked_modification`` listing what changed. The step is stored in the
  result of that call (in the object itself only for inplace calls), so the
  inputs of a non-inplace call stay unchanged. Parameter blocks that Scanpy
  wrote to ``uns`` since the baseline are added to that step and checked
  against the data.

:func:`run_native` (``sctidy_object.native``) runs a function on the AnnData
and records its full name, parameters and package versions.

Checksums are Adler-32 of the raw buffers: they detect edits with very high
probability, not with certainty.
"""
import contextlib
import gc
import json
import sys
import types
import weakref
import zlib
from collections.abc import Mapping
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import sparse

BASELINE = 'native_baseline'
UNTRACKED = 'untracked_modification'
_EXPOSED = '_sctidy_exposed'
_UNS_EXPOSED = '_sctidy_uns_exposed'
# id -> weak reference of AnnData objects adopted by ``adopt`` (not stored in the object, so its
# pickle, copy and attributes stay exactly as the user made them).
_ADOPTED = {}
_MAX_CHANGES = 40
_SLOTS = ('layers', 'obsm', 'varm', 'obsp', 'varp')
# Parameters that only control output/display of a native function.
_NATIVE_PLUMBING = frozenset({'copy', 'inplace', 'verbose', 'show', 'save', 'ax', 'return_info',
                              'return_fig', 'block'})


def _history():
    from sctidy.core import history
    return history


# ------------------------------------------------------------------ unsharing

def _counts(holder, key):
    """Reference counts of ``holder[key]`` and of its ``.base`` (0 without base)."""
    value = holder[key]
    base = value.base if isinstance(value, np.ndarray) else None
    return sys.getrefcount(value), (sys.getrefcount(base) if base is not None else 0)


def _calibrate():
    """Counts of a value held only by its holder (and, for a view, a base held only by it)."""
    owner = np.zeros(2)
    holder = {'k': owner}
    del owner
    alone = _counts(holder, 'k')[0]
    source = np.zeros(2)
    view = source.view()
    del source
    holder = {'k': view}
    del view
    return alone, _counts(holder, 'k')[1]


_ALONE, _BASE_ALONE = _calibrate()


def _alone(holder, key):
    value, base = _counts(holder, key)
    return value <= _ALONE and base <= _BASE_ALONE


def _held_elsewhere(holder, key, state):
    """True when another object still holds ``holder[key]`` or its buffer."""
    if _alone(holder, key):
        return False
    if not state['collected']:          # released objects may wait for the cycle collector
        gc.collect()
        state['collected'] = True
    return not _alone(holder, key)


def _free_array(holder, key, state):
    if _held_elsewhere(holder, key, state):
        holder[key] = np.array(holder[key], copy=True)
        return
    value = holder[key]
    if not value.flags.writeable:
        try:
            value.flags.writeable = True
        except ValueError:              # the buffer's owner is itself read-only
            holder[key] = np.array(value, copy=True)


def _free(holder, key, state):
    value = holder[key]
    if type(value) is np.ndarray:
        del value
        _free_array(holder, key, state)
    elif sparse.issparse(value) and value.format in ('csr', 'csc'):
        del value
        if _held_elsewhere(holder, key, state):
            holder[key] = holder[key].copy()
            return
        parts = vars(holder[key])
        for part in ('data', 'indices', 'indptr'):
            if type(parts.get(part)) is np.ndarray:
                _free_array(parts, part, state)


def _uns_holders(mapping, share_bytes=None):
    """Arrays in nested ``uns`` dicts that ``single_cell._uns_copy`` may share: read-only
    aliases, and the writable arrays large enough to have been aliased by a derived object."""
    if share_bytes is None:
        from sctidy.core.single_cell import _UNS_SHARE_BYTES as share_bytes
    for key, value in list(mapping.items()):
        if isinstance(value, Mapping):
            yield from _uns_holders(value, share_bytes)
        elif type(value) is np.ndarray and value.dtype != object and (
                (not value.flags.writeable and value.base is not None)
                or value.nbytes >= share_bytes):
            yield mapping, key


def _holders(adata):
    yield from _uns_holders(adata.uns)
    if vars(adata).get('_X') is not None:
        yield vars(adata), '_X'
    for name in _SLOTS:
        mapping = getattr(adata, name)._data
        for key in list(mapping):
            yield mapping, key
    raw = adata.raw
    if raw is not None:
        if vars(raw).get('_X') is not None:
            yield vars(raw), '_X'
        mapping = raw.varm._data
        for key in list(mapping):
            yield mapping, key


def _release(adata):
    state = {'collected': False}
    for holder, key in list(_holders(adata)):
        _free(holder, key, state)


def is_exposed(adata):
    return bool(vars(adata).get(_EXPOSED))


def expose(adata, release=True):
    """Store the data baseline and, with ``release``, make ``adata``'s matrices writable.

    ``release=False`` (metadata properties such as ``obj.obs``) leaves shared matrices shared.
    """
    if is_exposed(adata):
        return
    history = _history()
    if release:
        try:
            if not adata.is_view and not adata.isbacked:
                _release(adata)
        except Exception as exc:   # never break access; shared slots then stay read-only
            history._last_error = exc
        vars(adata)[_EXPOSED] = True
    if adata.is_view or adata.isbacked:
        return                       # writing uns would turn a view into a copy; backed X is on disk
    if history._enabled:
        try:
            text = _baseline_text(adata)
            if text is None:
                _set_baseline(adata, _dumps(fingerprint(adata)))
            elif (old := _parse(text)) is not None and old['v'] < 3:
                _upgrade_baseline(old, fingerprint(adata))
                _set_baseline(adata, _dumps(old))
        except Exception as exc:
            history._last_error = exc


def is_uns_exposed(adata):
    """True when user code can write into ``adata.uns`` (``expose`` or ``expose_uns``)."""
    return is_exposed(adata) or bool(vars(adata).get(_UNS_EXPOSED))


def expose_uns(adata, unshare=True):
    """``obj.uns`` from user code: ``expose(adata, False)``, and ``uns`` arrays shared with
    another scTidy object are copied first (and not shared with objects derived later), since
    the user can write into them in place. ``unshare=False`` (``obj.uns = ...``, which replaces
    the whole dict) only marks ``uns`` as user-held: the arrays about to be dropped are not
    copied."""
    if not is_uns_exposed(adata) and not adata.is_view and not adata.isbacked:
        if unshare:
            try:
                state = {'collected': False}
                for holder, key in list(_uns_holders(adata.uns)):
                    _free(holder, key, state)
            except Exception as exc:   # never break access; shared arrays then stay read-only
                _history()._last_error = exc
        vars(adata)[_UNS_EXPOSED] = True
    expose(adata, False)


def adopt(adata):
    """Mark an AnnData the user passed to ``sctidy_object`` (and still holds) as externally held.

    Nothing in it changes (no copy, no writability change, no ``uns`` entry). ``_shared_copy``
    then copies rather than aliases its matrices, so an in-place edit through the user's handle
    never reaches a derived object. The mark is kept here, not in ``adata``.
    """
    key = id(adata)
    _ADOPTED[key] = weakref.ref(adata, lambda _, key=key: _ADOPTED.pop(key, None))


def is_external(adata):
    """True for an AnnData that user code can write through (exposed or adopted)."""
    ref = _ADOPTED.get(id(adata))
    return is_exposed(adata) or (ref is not None and ref() is adata)


# ---------------------------------------------------------------- fingerprint

def _adler(buffer):
    return zlib.adler32(np.ascontiguousarray(buffer).reshape(-1).view(np.uint8))


def _array_sum(value):
    if value.dtype.hasobject or value.dtype.kind in 'US':   # strings: dtype may change on h5ad
        try:
            hashed = pd.util.hash_array(np.asarray(value, dtype=object).ravel())
            return ['object', list(value.shape), _adler(hashed)]
        except TypeError:
            return ['object', list(value.shape), zlib.adler32(repr(value.tolist()).encode())]
    return [str(value.dtype), list(value.shape), _adler(value)]


def _value_sum(value):
    """Checksum summary of a slot value (matrix, table or other)."""
    if isinstance(value, np.ndarray):
        return _array_sum(np.asarray(value))
    if sparse.issparse(value):
        matrix = value if value.format in ('csr', 'csc') else sparse.csr_matrix(value)
        return [matrix.format, str(matrix.dtype), list(matrix.shape), int(matrix.nnz),
                _array_sum(matrix.data)[2], _array_sum(matrix.indices)[2],
                _array_sum(matrix.indptr)[2]]
    if isinstance(value, pd.DataFrame):
        return ['DataFrame', list(value.shape), [str(c) for c in value.columns],
                _frame_hash(value)]
    return [type(value).__name__, list(getattr(value, 'shape', ()) or ())]


def _series_hash(series):
    try:
        hashed = pd.util.hash_pandas_object(series, index=False).to_numpy()
        digest = _adler(np.ascontiguousarray(hashed))
    except (TypeError, ValueError):
        digest = zlib.adler32(repr(series.tolist()).encode())
    if isinstance(series.dtype, pd.CategoricalDtype):
        return [digest, _index_hash(series.cat.categories), bool(series.cat.ordered)]
    return digest


def _frame_hash(frame):
    return [_series_hash(frame.iloc[:, i]) for i in range(frame.shape[1])]


def _index_hash(index):
    return _adler(np.ascontiguousarray(pd.util.hash_array(np.asarray(index.astype(str), dtype=object))))


def _canon(value, depth=0):
    """JSON form of a ``uns`` value that survives an h5ad round trip (lists vs arrays,
    NumPy scalars, key order)."""
    if depth > 6:
        return f'<{type(value).__name__}>'
    if isinstance(value, Mapping):
        return {str(k): _canon(v, depth + 1) for k, v in sorted(value.items(), key=lambda i: str(i[0]))}
    if isinstance(value, np.generic):
        return _canon(value.item(), depth)
    if isinstance(value, np.ndarray):
        if value.dtype.names:            # record array, e.g. rank_genes_groups names
            return {str(f): _canon(np.asarray(value[f]), depth + 1) for f in value.dtype.names}
        # h5ad reads a list of strings as an object array.
        if value.size <= 10000 and (not value.dtype.hasobject or
                                    all(isinstance(item, str) for item in value.flat)):
            return _canon(value.tolist(), depth)
        return ['<array>'] + _value_sum(value)
    if isinstance(value, (list, tuple)):
        return [_canon(v, depth + 1) for v in value]
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    if isinstance(value, (pd.DataFrame,)) or sparse.issparse(value):
        return ['<table>'] + _value_sum(value)
    return f'<{type(value).__name__}>'


def _uns_hash(value):
    text = json.dumps(_canon(value), sort_keys=True, default=str, ensure_ascii=False)
    return zlib.adler32(text.encode())


def fingerprint(adata):
    """Data fingerprint of ``adata`` (JSON-compatible dict)."""
    registry = adata.uns.get('sctidy')
    out = {
        'v': 3,
        'shape': [int(adata.n_obs), int(adata.n_vars)],
        'obs_names': _index_hash(adata.obs_names),
        'var_names': _index_hash(adata.var_names),
        'X': None if adata.X is None else _value_sum(adata.X),
        'obs': {str(c): _series_hash(adata.obs[c]) for c in adata.obs.columns},
        'var': {str(c): _series_hash(adata.var[c]) for c in adata.var.columns},
        'uns': {str(k): _uns_hash(v) for k, v in adata.uns.items() if k != 'sctidy'},
        # Track the scientific records separately. Including the fingerprint or
        # the log that stores its changes would make history report itself.
        'registry': {str(k): _uns_hash(v) for k, v in registry.items()
                     if k not in (BASELINE, 'history')} if isinstance(registry, Mapping) else {},
        'raw': None,
    }
    for name in _SLOTS:
        out[name] = {str(k): _value_sum(v) for k, v in getattr(adata, name).items()}
    raw = adata.raw
    if raw is not None:
        out['raw'] = {'X': _value_sum(raw.X), 'var_names': _index_hash(raw.var_names),
                      'var': {str(c): _series_hash(raw.var[c]) for c in raw.var.columns},
                      'varm': {str(k): _value_sum(v) for k, v in raw.varm.items()}}
    return out


def _dumps(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


# ------------------------------------------------------------------- baseline

def _record(adata):
    try:
        record = adata.uns.get('sctidy')
    except Exception:
        return None
    return record


def _baseline_text(adata):
    record = _record(adata)
    if isinstance(record, Mapping):
        value = record.get(BASELINE)
        return value if isinstance(value, str) else None
    return None


def _set_baseline(adata, text):
    record = _record(adata)
    if record is None:
        record = {}
    elif not isinstance(record, dict):
        return                       # unexpected layout: leave it untouched
    record = dict(record)            # copy-on-write, as history._write
    record[BASELINE] = text
    adata.uns['sctidy'] = record


def strip(adata):
    """Remove the baseline from a newly created object (its data is not the baseline's)."""
    record = _record(adata)
    if isinstance(record, dict) and BASELINE in record:
        record = {k: v for k, v in record.items() if k != BASELINE}
        if record:
            adata.uns['sctidy'] = record
        else:
            del adata.uns['sctidy']


def rebaseline(adata):
    """New baseline for an exposed AnnData whose data scTidy replaced (no-op otherwise)."""
    if not is_exposed(adata) or adata.is_view or adata.isbacked:
        return
    history = _history()
    if not history._enabled:
        return
    try:
        _set_baseline(adata, _dumps(fingerprint(adata)))
    except Exception as exc:
        history._last_error = exc


def refresh(adata):
    """Re-take the baseline after scTidy changed ``adata`` in place."""
    if _baseline_text(adata) is None:
        return
    history = _history()
    try:
        _set_baseline(adata, _dumps(fingerprint(adata)))
    except Exception as exc:
        history._last_error = exc


def after_record(adata, own):
    """Baseline handling for an object a recorded call wrote to."""
    if own:
        refresh(adata)
    else:
        strip(adata)


def _parse(text):
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) and value.get('v') in (1, 2, 3) else None


def _upgrade_baseline(old, new):
    """Keep earlier pending changes and initialize only fields not tracked before v3."""
    if old['v'] == 1:
        _upgrade_categories(old, new)
    old['registry'] = new['registry']
    old['v'] = 3


def _upgrade_categories(old, new):
    """Add category state to a v1 baseline without losing pending value edits."""
    pairs = [(old['obs'], new['obs']), (old['var'], new['var'])]
    if old.get('raw') and new.get('raw'):
        pairs.append((old['raw']['var'], new['raw']['var']))
    for before, after in pairs:
        for key, digest in after.items():
            if isinstance(digest, list) and key in before:
                before[key] = [before[key], *digest[1:]]
    old['v'] = 2


def _detect(adata):
    """``(entry, new_text)`` for a changed ``adata``, ``(None, None)`` when unchanged or untracked."""
    if getattr(adata, 'is_view', False):
        return None, None
    text = _baseline_text(adata)
    if text is None:
        return None, None
    new = fingerprint(adata)
    new_text = _dumps(new)
    if new_text == text:
        return None, None
    old = _parse(text)
    if old is not None and old['v'] < 3:
        _upgrade_baseline(old, new)
        if _dumps(old) == new_text:
            return None, new_text
    entry = _untracked_entry(adata, old, json.loads(new_text))
    return entry, new_text


def detect(adata):
    """The ``untracked_modification`` entry for ``adata``'s changes since its baseline, or None.

    Nothing is written: the entry is stored with the next recorded result (``carry``), so the
    inputs of a non-inplace call stay unchanged.
    """
    history = _history()
    if not history._enabled:
        return None
    try:
        return _detect(adata)[0]
    except Exception as exc:     # history must never break an analysis call
        history._last_error = exc
        return None


def carry(target, source, entry):
    """Store ``entry`` (``detect(source)`` before the change) as a step of ``target``.

    ``target``'s history becomes ``source``'s history plus ``entry``; ``target`` is ``source``
    for inplace work, else a new result (its uns mapping is detached from ``source``'s first).
    """
    if entry is None:
        return
    history = _history()
    try:
        history._write(target, history._history_of(source), entry,
                       shared=None if target is source else [source._uns])
    except Exception as exc:
        history._last_error = exc


@contextlib.contextmanager
def saved(adata):
    """Within the block ``adata``'s history includes the pending step and its baseline is current.

    Used by ``write_h5ad``: the file records the native edits; the object is restored afterwards
    (``uns['sctidy']`` is replaced, never modified, so the original mapping is put back).
    """
    history = _history()
    try:
        entry, new_text = _detect(adata) if history._enabled else (None, None)
    except Exception as exc:
        history._last_error = exc
        entry = new_text = None
    if new_text is None:
        yield
        return
    had = 'sctidy' in adata.uns
    old = adata.uns.get('sctidy')
    try:
        if entry is not None:
            history._write(adata, history._history_of(adata), entry, shared=None)
        _set_baseline(adata, new_text)
        yield
    finally:
        if had:
            adata.uns['sctidy'] = old
        else:
            adata.uns.pop('sctidy', None)


def pending(adata):
    """The step the next recorded call would store now (as a stored-history row), or an empty list."""
    history = _history()
    try:
        entry, _ = _detect(adata)
    except Exception as exc:
        history._last_error = exc
        return []
    if entry is None:
        return []
    return [{'step': history._next_step(history._history_of(adata)), **entry}]


# ---------------------------------------------------------------------- diffs

def _keyed_changes(label, old, new, contents=True):
    old, new = old or {}, new or {}
    name = (lambda k: f'{label}[{k!r}]') if label in _SLOTS + ('uns',) else (lambda k: f'{label} {k!r}')
    out = [f'{name(k)} added' for k in new if k not in old]
    out += [f'{name(k)} removed' for k in old if k not in new]
    if contents:
        out += [f'{name(k)} changed' for k in new if k in old and new[k] != old[k]]
    return out


def _diff(old, new):
    """Readable change list and the ``uns`` keys added or changed."""
    if old is None:
        return ['data changed (the stored baseline could not be read)'], list(new.get('uns', {}))
    changes = []
    same_shape = old.get('shape') == new.get('shape')
    if not same_shape:
        (a, b), (c, d) = old.get('shape', [0, 0]), new.get('shape', [0, 0])
        changes.append(f'shape {a}×{b} -> {c}×{d}')
    else:
        if old.get('obs_names') != new.get('obs_names'):
            changes.append('cell names changed')
        if old.get('var_names') != new.get('var_names'):
            changes.append('feature names changed')
    if (old.get('X') is None) != (new.get('X') is None):
        changes.append('X added' if old.get('X') is None else 'X removed')
    elif same_shape and old.get('X') != new.get('X'):
        changes.append('X changed')
    for name in _SLOTS:
        changes += _keyed_changes(name, old.get(name), new.get(name), contents=same_shape)
    changes += _keyed_changes('obs column', old.get('obs'), new.get('obs'), contents=same_shape)
    changes += _keyed_changes('var column', old.get('var'), new.get('var'), contents=same_shape)
    old_raw, new_raw = old.get('raw'), new.get('raw')
    if (old_raw is None) != (new_raw is None):
        changes.append('raw added' if old_raw is None else 'raw removed')
    elif old_raw is not None and old_raw != new_raw:
        changes.append('raw changed')
    uns_old, uns_new = old.get('uns') or {}, new.get('uns') or {}
    changes += _keyed_changes('uns', uns_old, uns_new)
    changes += _keyed_changes("uns['sctidy']", old.get('registry'), new.get('registry'))
    touched = [k for k in uns_new if uns_old.get(k) != uns_new[k]]
    return changes, touched


# ---------------------------------------------- Scanpy parameter blocks in uns

_SCANPY_BY_KEY = {
    'pca': 'scanpy.pp.pca', 'neighbors': 'scanpy.pp.neighbors', 'leiden': 'scanpy.tl.leiden',
    'louvain': 'scanpy.tl.louvain', 'umap': 'scanpy.tl.umap', 'tsne': 'scanpy.tl.tsne',
    'rank_genes_groups': 'scanpy.tl.rank_genes_groups', 'draw_graph': 'scanpy.tl.draw_graph',
    'log1p': 'scanpy.pp.log1p', 'hvg': 'scanpy.pp.highly_variable_genes',
    'paga': 'scanpy.tl.paga',
}


def _identify(key, block):
    """``(function, params)`` of a Scanpy parameter block in ``uns[key]``, else None."""
    if not isinstance(block, Mapping):
        return None
    if key in ('log1p', 'hvg'):
        return _SCANPY_BY_KEY[key], dict(block)
    if key.endswith('_density_params'):
        return 'scanpy.tl.embedding_density', dict(block)
    params = block.get('params')
    if not isinstance(params, Mapping):
        return None
    names = set(params)
    if _SCANPY_BY_KEY.get(key):
        function = _SCANPY_BY_KEY[key]
    elif {'n_neighbors', 'method'} <= names:
        function = 'scanpy.pp.neighbors'
    elif 'resolution' in names:
        function = 'scanpy.tl.leiden' if 'n_iterations' in names else 'scanpy.tl.louvain'
    elif 'zero_center' in names:
        function = 'scanpy.pp.pca'
    elif {'a', 'b'} <= names:
        function = 'scanpy.tl.umap'
    elif 'perplexity' in names:
        function = 'scanpy.tl.tsne'
    elif {'groupby', 'reference'} <= names:
        function = 'scanpy.tl.rank_genes_groups'
    elif 'layout' in names:
        function = 'scanpy.tl.draw_graph'
    else:
        function = None
    return function, dict(params)


def _check_pca(adata, key, params, block):
    obsm_key, varm_key = ('X_pca', 'PCs') if key == 'pca' else (key, key)
    checks, issues, verified = [], [], set()
    if obsm_key not in adata.obsm:
        return checks, [f"obsm[{obsm_key!r}] is missing"], verified
    n = adata.obsm[obsm_key].shape[1]
    checks.append(f"obsm[{obsm_key!r}] holds {n} components")
    variance = block.get('variance_ratio')
    if variance is not None and len(np.ravel(variance)) != n:
        issues.append(f"{len(np.ravel(variance))} variance ratios for {n} components")
    loadings = adata.varm[varm_key] if varm_key in adata.varm else None
    if loadings is not None and np.shape(loadings)[1] != n:
        issues.append(f"varm[{varm_key!r}] holds {np.shape(loadings)[1]} components")
    mask = params.get('mask_var')
    column = mask if isinstance(mask, str) else ('highly_variable' if params.get('use_highly_variable')
                                                 else None)
    if column is not None:
        if column not in adata.var:
            issues.append(f"var column {column!r} is missing")
        elif loadings is not None:
            selected = np.asarray(adata.var[column], dtype=bool)
            outside = np.asarray(loadings)[~selected]
            if outside.size and np.any(outside != 0):
                issues.append(f"genes outside var[{column!r}] have non-zero loadings")
            else:
                checks.append(f"loadings are restricted to var[{column!r}] "
                              f"({int(selected.sum())} genes)")
                verified |= {'mask_var', 'use_highly_variable'}
    return checks, issues, verified


def _check_neighbors(adata, key, params, block):
    checks, issues, verified = [], [], set()
    keys = (block.get('connectivities_key', 'connectivities'), block.get('distances_key', 'distances'))
    missing = [k for k in keys if k not in adata.obsp]
    if missing:
        return checks, [f"obsp[{k!r}] is missing" for k in missing], verified
    checks.append(f"graphs obsp[{keys[0]!r}] and obsp[{keys[1]!r}] are present")
    use_rep, n_pcs = params.get('use_rep'), params.get('n_pcs')
    rep = use_rep if use_rep is not None else ('X_pca' if 'X_pca' in adata.obsm else None)
    if use_rep not in (None, 'X') and use_rep not in adata.obsm:
        issues.append(f"use_rep obsm[{use_rep!r}] is missing")
    elif n_pcs is None and use_rep not in (None, 'X'):
        checks.append(f"use_rep obsm[{use_rep!r}] is present")
        verified.add('use_rep')
    elif n_pcs is not None and rep in adata.obsm:
        width = adata.obsm[rep].shape[1]
        if int(n_pcs) > width:
            issues.append(f"n_pcs={n_pcs} exceeds the {width} columns of obsm[{rep!r}]")
        else:
            checks.append(f"n_pcs={n_pcs} fits obsm[{rep!r}] ({width} columns)")
            verified |= {'n_pcs', 'use_rep'}
    k = params.get('n_neighbors')
    distances = adata.obsp[keys[1]]
    if (k is not None and sparse.issparse(distances) and distances.format == 'csr'
            and params.get('method', 'umap') in ('umap', 'gauss') and adata.n_obs > int(k)):
        per_row = np.diff(distances.indptr)
        if per_row.size and int(per_row.max()) == int(k) - 1:
            checks.append(f"each cell has at most {int(k) - 1} stored neighbour distances")
            verified.add('n_neighbors')
        else:
            issues.append(f"stored distances have up to {int(per_row.max()) if per_row.size else 0} "
                          f"neighbours per cell; n_neighbors={k} implies {int(k) - 1}")
    return checks, issues, verified


def _check_clusters(adata, key, params, block):
    if key not in adata.obs:
        return [], [f"obs column {key!r} is missing"], set()
    n = adata.obs[key].nunique(dropna=True)
    return [f"obs column {key!r} holds {n} clusters"], [], set()


def _check_embedding(obsm_key):
    def check(adata, key, params, block):
        if obsm_key not in adata.obsm:
            return [], [f"obsm[{obsm_key!r}] is missing"], set()
        return [f"obsm[{obsm_key!r}] is present"], [], {'layout'}
    return check


def _check_rank_genes(adata, key, params, block):
    groupby = params.get('groupby')
    if groupby not in adata.obs:
        return [], [f"groupby column {groupby!r} is missing from obs"], set()
    levels = {str(v) for v in pd.unique(adata.obs[groupby].dropna())}
    checks, issues, verified = [f"groupby column {groupby!r} is present"], [], {'groupby'}
    names = block.get('names')
    groups = getattr(getattr(names, 'dtype', None), 'names', None)
    if groups:
        unknown = sorted(set(map(str, groups)) - levels)
        if unknown:
            issues.append(f"groups {unknown[:5]} are not levels of {groupby!r}")
        else:
            checks.append(f"{len(groups)} tested groups are levels of {groupby!r}")
    reference = params.get('reference')
    if reference not in (None, 'rest') and str(reference) not in levels:
        issues.append(f"reference {reference!r} is not a level of {groupby!r}")
    elif reference is not None:
        verified.add('reference')
    return checks, issues, verified


def _check_hvg(adata, key, params, block):
    if 'highly_variable' not in adata.var:
        return [], ["var column 'highly_variable' is missing"], set()
    n = int(np.asarray(adata.var['highly_variable'], dtype=bool).sum())
    return [f"var['highly_variable'] marks {n} genes"], [], set()


_CHECKS = {
    'scanpy.pp.pca': _check_pca,
    'scanpy.pp.neighbors': _check_neighbors,
    'scanpy.tl.leiden': _check_clusters,
    'scanpy.tl.louvain': _check_clusters,
    'scanpy.tl.umap': lambda a, k, p, b: _check_embedding('X_umap' if k == 'umap' else k)(a, k, p, b),
    'scanpy.tl.tsne': lambda a, k, p, b: _check_embedding('X_tsne' if k == 'tsne' else k)(a, k, p, b),
    'scanpy.tl.draw_graph': lambda a, k, p, b: _check_embedding(f"X_draw_graph_{p.get('layout')}")(a, k, p, b),
    'scanpy.tl.rank_genes_groups': _check_rank_genes,
    'scanpy.pp.highly_variable_genes': _check_hvg,
}


def _scanpy_block(adata, key):
    found = _identify(key, adata.uns.get(key))
    if found is None:
        return None
    function, params = found
    history = _history()
    summary = history._summarise(history._jsonable(params))
    block = adata.uns.get(key)
    check = _CHECKS.get(function)
    checks, issues, verified = ([], [], set()) if check is None else check(adata, key, params, block)
    status = 'inconsistent' if issues else ('consistent' if checks else 'unverifiable')
    unverified = sorted(n for n in params if n not in verified)
    return {'uns_key': key, 'function': function, 'params': summary, 'status': status,
            'checks': checks, 'issues': issues, 'unverified': unverified}


def _installed(name):
    module = sys.modules.get(name)
    version = getattr(module, '__version__', None)
    if version is None:
        version = _history()._distribution_version(name)
    return None if version is None else str(version)


def _untracked_entry(adata, old, new):
    changes, touched = _diff(old, new)
    blocks = [b for b in (_scanpy_block(adata, k) for k in touched) if b is not None]
    if not changes and not blocks:
        return None
    if len(changes) > _MAX_CHANGES:
        changes = changes[:_MAX_CHANGES] + [_further(len(changes) - _MAX_CHANGES)]
    history = _history()
    from sctidy import __version__
    versions = {'sctidy': __version__}
    for name in ('anndata',) + (('scanpy',) if any(b['function'] and b['function'].startswith('scanpy')
                                                    for b in blocks) else ()):
        version = _installed(name)
        if version is not None:
            versions[name] = version
    summary = history._summarise(adata)
    return {
        'function': UNTRACKED,
        'module': '',
        'input': summary,
        'output': history._params_json(summary),
        'params': json.dumps({'changes': changes, 'scanpy': blocks}, sort_keys=True,
                             ensure_ascii=False, default=str),
        'defaults': '{}',
        'versions': json.dumps(versions, sort_keys=True),
        'timestamp': _now(),
    }


def _further(n):
    return f'{n} further change' + ('' if n == 1 else 's')


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')


# --------------------------------------------------------------- native calls

def public_name(function):
    """Public dotted name of ``function`` (``scanpy.pp.scale``), else ``module.qualname``."""
    module = getattr(function, '__module__', None) or ''
    name = getattr(function, '__name__', None)
    qualname = getattr(function, '__qualname__', None) or name or type(function).__name__
    root = module.split('.')[0]
    package = sys.modules.get(root)
    if package is not None and name:
        if vars(package).get(name) is function:
            return f'{root}.{name}'
        submodules = sorted(((k, v) for k, v in vars(package).items()
                             if not k.startswith('_') and isinstance(v, types.ModuleType)),
                            key=lambda item: (len(item[0]), item[0]))
        for attr, submodule in submodules:
            if vars(submodule).get(name) is function:
                return f'{root}.{attr}.{name}'
    return f'{module}.{qualname}' if module else qualname


def run_native(obj, function, args, kwargs, inplace):
    """Implementation of ``sctidy_object.native``."""
    if not callable(function):
        raise TypeError('function must be callable, e.g. scanpy.pp.scale')
    if not isinstance(inplace, bool):
        raise TypeError('inplace must be bool')
    module = getattr(function, '__module__', None) or ''
    if module == 'sctidy' or module.startswith('sctidy.'):
        raise ValueError('native() runs functions from other packages; call scTidy functions '
                         'directly so that they are recorded with their own parameters')
    import anndata as ad
    from sctidy.core._threads import single_thread
    name = public_name(function)
    source = obj._adata
    history = _history()
    untracked = detect(source)          # edits made before this call, stored with its result
    base = history._history_of(source)
    before = history._summarise(source) if history._enabled else None   # inplace may change it
    if inplace:
        expose(source)                  # writable slots; the baseline catches a failed call
        target = source
    else:
        target = source.copy()
    with single_thread():
        out = function(target, *args, **kwargs)
    if out is None:
        out = target
    elif not isinstance(out, ad.AnnData):
        raise TypeError(f'{name} returned {type(out).__name__}; native() needs a function that '
                        f'modifies the AnnData in place or returns one (read results from obj.adata '
                        f'directly)')
    if out.is_view:                     # e.g. ``lambda a: a[:100]``: keep an actual AnnData
        out = out.copy()
    if untracked is not None and history._enabled:
        try:
            history._write(out, base, untracked, shared=None)
            base = history._history_of(out)
        except Exception as exc:
            history._last_error = exc
    history._record_native(function, name, args, kwargs, source, out, base, before)
    if inplace:
        obj._adata = out
        if out is not source:
            strip(out)
        refresh(out)
        return obj
    strip(out)
    return type(obj)(out)


# --------------------------------------------------------------- Methods text

def _format(params, names):
    from sctidy.core._methods_registry import _value
    shown = []
    for name in names:
        text = _value(params[name])
        shown.append(f'{name}={text if len(text) <= 80 else text[:80] + "..."}')
    return shown


def _join(items):
    from sctidy.core._methods_registry import _join as join
    return join(items)


def native_sentence(entry):
    """``(sentence, references)`` for a ``native()`` step."""
    function = str(entry.get('function', ''))
    root = str(entry.get('module') or function).split('.')[0]
    versions = entry.get('versions') if isinstance(entry.get('versions'), dict) else {}
    params = entry.get('params') if isinstance(entry.get('params'), dict) else {}
    defaults = entry.get('defaults') if isinstance(entry.get('defaults'), dict) else {}
    version = versions.get(root) or versions.get(_history()._BACKENDS.get(root, root))
    from sctidy.core._methods_registry import PACKAGE_NAMES
    tool = f' ({PACKAGE_NAMES.get(root, root)} {version})' if version else ''
    explicit = [n for n in sorted(params) if n not in _NATIVE_PLUMBING]
    rest = [n for n in sorted(defaults) if n not in _NATIVE_PLUMBING and n not in params]
    sentence = f'The function {function}{tool} was applied through scTidy native()'
    if explicit:
        sentence += ' with ' + _join(_format(params, explicit))
        if rest:
            sentence += '; the other parameters had their default values (' + \
                        ', '.join(_format(defaults, rest)) + ')'
    elif rest:
        sentence += ' with default parameters (' + ', '.join(_format(defaults, rest)) + ')'
    references = ('scanpy_wolf2018',) if root == 'scanpy' else ()
    return sentence, references


def untracked_sentences(entry):
    """``(sentences, references)`` for an ``untracked_modification`` step."""
    params = entry.get('params') if isinstance(entry.get('params'), dict) else {}
    versions = entry.get('versions') if isinstance(entry.get('versions'), dict) else {}
    changes = [str(c) for c in params.get('changes') or []]
    shown = changes[:8] + ([_further(len(changes) - 8)] if len(changes) > 8 else [])
    sentences = ['The AnnData object was then modified outside scTidy; the operation and its '
                 'parameters were not recorded' + (f' (detected changes: {"; ".join(shown)})'
                                                    if shown else '') + '.']
    references = []
    for block in params.get('scanpy') or []:
        if not isinstance(block, dict):
            continue
        function = block.get('function')
        values = block.get('params') if isinstance(block.get('params'), dict) else {}
        names = [n for n in sorted(values) if n not in _NATIVE_PLUMBING]
        where = f"uns[{block.get('uns_key')!r}]"
        text = (f'Parameters stored by Scanpy in {where} indicate {function}' if function
                else f'Parameters were stored in {where}')
        if names:
            text += ' with ' + _join(_format(values, names))
        status = block.get('status')
        if status == 'consistent':
            text += ' (consistent with the data: ' + '; '.join(block.get('checks') or []) + ')'
            unverified = [n for n in block.get('unverified') or [] if n in names]
            if unverified:
                text += f'; {_join(unverified)} could not be verified from the data'
        elif status == 'inconsistent':
            text += ' (inconsistent with the data: ' + '; '.join(block.get('issues') or []) + ')'
        else:
            text += '; these parameters could not be verified from the data'
        if function and str(function).startswith('scanpy') and 'scanpy_wolf2018' not in references:
            references.append('scanpy_wolf2018')
        sentences.append(text + '.')
    if references and versions.get('scanpy'):
        sentences.append(f'Scanpy {versions["scanpy"]} was installed when the change was detected; '
                         f'the version that made it was not recorded.')
    return sentences, tuple(references)
