"""Bounded, stdout-only inspection of native objects; imports only stdlib."""
from collections.abc import Mapping as _Mapping
from contextlib import contextmanager as _contextmanager
from contextvars import ContextVar as _ContextVar
import datetime as _datetime
from functools import partial as _partial
import inspect as _inspect
import itertools as _itertools
import sys as _sys
from threading import RLock as _RLock
import types as _types
import unicodedata as _unicodedata
import weakref as _weakref

__all__ = ['glimpse', 'peek']


def _type_name(obj):
    cls = type(obj)
    module = type.__getattribute__(cls, '__module__')
    name = type.__getattribute__(cls, '__qualname__')
    return name if module == 'builtins' else module + '.' + name


def _loaded(obj, module, name):
    package = _sys.modules.get(module)
    cls = getattr(package, name, None) if package is not None else None
    return isinstance(cls, type) and issubclass(type(obj), cls)


def _clip(text, width):
    # Escape control characters so a value cannot introduce extra terminal lines.
    text = ''.join(c if c.isprintable() else ascii(c)[1:-1] for c in text)
    return text if len(text) <= width else text[:width - 3] + '...'


def _preview(obj, count, width, depth=0, seen=()):
    kind = type(obj)
    if kind is str:
        return _clip(repr(obj[:width]) + ('...' if len(obj) > width else ''), width)
    if kind is bytes:
        return _clip(repr(obj[:width]) + ('...' if len(obj) > width else ''), width)
    if obj is None or kind in (bool, float, complex):
        return repr(obj)
    if kind is int:
        return repr(obj) if obj.bit_length() <= width * 3 else '<int: large magnitude>'
    if kind in (_datetime.date, _datetime.datetime, _datetime.time, _datetime.timedelta):
        return _clip(repr(obj), width)
    pd = _sys.modules.get('pandas')
    if pd is not None:
        if obj is pd.NA:
            return '<NA>'
        if obj is pd.NaT:
            return 'NaT'
        if kind in (pd.Timestamp, pd.Timedelta):
            return _clip(repr(obj), width)
    if _loaded(obj, 'numpy', 'generic'):
        if _loaded(obj, 'numpy', 'str_'):
            return _preview(str(obj[:width]), count, width)
        if _loaded(obj, 'numpy', 'bytes_'):
            return _preview(bytes(obj[:width]), count, width)
        if obj.dtype.kind in 'biufc':      # numpy number: its value (0, 0.1), not np.int64(0)
            return _clip(str(obj), width)
        if obj.dtype.kind in 'mM':
            return _clip(repr(obj), width)
        return '<' + _type_name(obj) + '>'
    if kind in (dict, list, tuple, set, frozenset, range):
        if id(obj) in seen:
            return '<cycle>'
        if depth >= 3:
            return '<' + kind.__name__ + ' len=' + str(len(obj)) + '>'
        if kind is range:
            return _clip(repr(obj), width)
        opening, closing = ('{', '}') if kind in (dict, set, frozenset) else ('[', ']') if kind is list else ('(', ')')
        pieces = []
        source = obj.items() if kind is dict else obj
        for value in _itertools.islice(source, count):
            if kind is dict:
                key, value = value
                text = _preview(key, count, width, depth + 1, seen + (id(obj),)) + ': '
            else:
                text = ''
            text += _preview(value, count, width, depth + 1, seen + (id(obj),))
            pieces.append(text)
            if sum(map(len, pieces)) >= width:
                break
        if len(obj) > len(pieces):
            pieces.append('...')
        return _clip(opening + ', '.join(pieces) + closing, width)
    return '<' + _type_name(obj) + '>'


def _values(obj, count, width):
    size = len(obj)
    values = [_preview(obj[i], count, width) for i in range(min(size, count))]
    if size > count:
        values.append('...')
    return _clip('[' + ', '.join(values) + ']', width)


def _dtype(dtype, count, width):
    if _loaded(dtype, 'pandas', 'CategoricalDtype'):
        categories = dtype.categories
        return ('category ordered=' + str(dtype.ordered) + ' categories=' +
                ('None' if categories is None else _values(categories, count, width)))
    return _clip(str(dtype), width)


def _table_lines(obj, count, columns, width, values=True, prefix=''):
    yield prefix + 'shape=' + str(obj.shape)
    yield prefix + 'index=' + _type_name(obj.index) + '; columns=' + _type_name(obj.columns)
    for position in range(min(len(obj.columns), columns)):
        series = obj.iloc[:, position]
        # Separate dtype from values: long labels/values cannot hide the dtype.
        yield (prefix + '[' + str(position) + '] ' + _preview(obj.columns[position], count, max(10, width // 3)) +
               ' dtype=' + _dtype(series.dtype, count, width))
        if values:
            yield prefix + '  values=' + _values(series.array, count, width)
    if len(obj.columns) > columns:
        yield prefix + '... columns omitted'


def _signature(obj, count, width):
    try:
        signature = _inspect.signature(obj, follow_wrapped=False, eval_str=False)
    except (ValueError, TypeError):
        return '(signature unavailable)'
    parts = []
    for param in _itertools.islice(signature.parameters.values(), count):
        prefix = '*' if param.kind is param.VAR_POSITIONAL else '**' if param.kind is param.VAR_KEYWORD else ''
        text = prefix + param.name + ':' + param.kind.name
        if param.default is not param.empty:
            text += '=' + _preview(param.default, count, width)
        parts.append(text)
    if len(signature.parameters) > count:
        parts.append('...')
    return _clip('(' + ', '.join(parts) + ')', width)


def glimpse(obj, *, max_items=5, max_columns=20, width=100):
    """Print a bounded native-object summary to current stdout and return the input.

    No display hooks, scientific imports, mutation, saving, or iterator consumption.
    A ``sctidy_object`` is summarised through its AnnData. Unknown objects receive only a type
    summary; third-party coverage is finite.

    Parameters
    ----------
    obj : required
        Object to summarise.
    max_items : default 5
        Positive integer: maximum values/items previewed per column or container.
    max_columns : default 20
        Positive integer: maximum columns or mapping keys listed.
    width : default 100
        Integer >= 40: maximum characters per printed line.

    Returns
    -------
    The input ``obj`` itself (not a copy); the summary is printed.

    Examples
    --------
    >>> from sctidy.core.object_display import glimpse
    >>> glimpse(obj, max_items=3)
    """
    for name, value in (('max_items', max_items), ('max_columns', max_columns), ('width', width)):
        if type(value) is not int:
            raise TypeError(name + ' must be a positive integer (not bool)')
        if value < (40 if name == 'width' else 1):
            raise ValueError(name + (' must be >= 40' if name == 'width' else ' must be positive'))

    def emit(text):
        print(_clip(text, width))

    given = obj                      # returned unchanged, so calls chain (like R's glimpse)
    emit('type=' + _type_name(obj))
    if _loaded(obj, 'sctidy.core.tidy_object', 'sctidy_object'):
        obj = obj.adata  # summarise the wrapped AnnData
        emit('adata type=' + _type_name(obj))
    if _loaded(obj, 'anndata', 'AnnData'):
        emit('n_obs=' + str(obj.n_obs) + ' n_vars=' + str(obj.n_vars) + ' shape=' + str(obj.shape))
        emit('isbacked=' + str(obj.isbacked) + ' is_view=' + str(obj.is_view))
        for name in ('obs', 'var'):
            emit(name + ':')
            for line in _table_lines(getattr(obj, name), max_items, max_columns, width, values=False, prefix='  '):
                emit(line)
        for name in ('layers', 'obsm'):
            mapping = getattr(obj, name)
            keys = list(_itertools.islice(mapping.keys(), max_columns))
            emit(name + ' keys=' + _preview(keys, max_columns, width) + (' ...' if len(mapping) > max_columns else ''))
    elif _loaded(obj, 'scipy.sparse', 'spmatrix') or _loaded(obj, 'scipy.sparse', 'sparray'):
        emit('shape=' + str(obj.shape) + ' dtype=' + str(obj.dtype))
        emit('format=' + obj.format + ' nnz=' + str(obj.nnz))
    elif _loaded(obj, 'pandas', 'DataFrame'):
        for line in _table_lines(obj, max_items, max_columns, width):
            emit(line)
    elif (_loaded(obj, 'pandas', 'Series') or _loaded(obj, 'pandas', 'Index') or
          _loaded(obj, 'pandas', 'Categorical') or
          _loaded(obj, 'pandas.api.extensions', 'ExtensionArray')):
        emit('shape=' + str(obj.shape) + ' length=' + str(len(obj)))
        if _loaded(obj, 'pandas', 'Series') or _loaded(obj, 'pandas', 'Index'):
            emit('name=' + _preview(obj.name, max_items, width))
        if _loaded(obj, 'pandas', 'MultiIndex'):
            emit('names=' + _preview(list(obj.names[:max_columns]), max_columns, width))
            for level in range(min(obj.nlevels, max_columns)):
                emit('level[' + str(level) + '] dtype=' + _dtype(obj.levels[level].dtype, max_items, width))
        emit('dtype=' + _dtype(obj.dtype, max_items, width))
        data = obj.array if _loaded(obj, 'pandas', 'Series') else obj
        emit('values=' + _values(data, max_items, width))
    elif _loaded(obj, 'numpy', 'ndarray'):
        emit('shape=' + str(obj.shape) + ' dtype=' + str(obj.dtype))
        # Convert only a few flat offsets into coordinates. Never flatten/copy data.
        values = []
        np = _sys.modules['numpy']
        masked = _loaded(obj, 'numpy.ma', 'MaskedArray')
        for offset in range(min(obj.size, max_items)):
            index = np.unravel_index(offset, obj.shape) if obj.ndim else ()
            value = obj[index]
            values.append('<masked>' if masked and value is np.ma.masked else _preview(value, max_items, width))
        if obj.size > max_items:
            values.append('...')
        emit('values=[' + ', '.join(values) + ']')
    elif type(obj) in (_types.FunctionType, _types.BuiltinFunctionType):
        emit('name=' + obj.__module__ + '.' + obj.__qualname__ if obj.__module__ else 'name=' + obj.__qualname__)
        emit('signature=' + _signature(obj, max_items, width))
    else:
        if type(obj) in (dict, list, tuple, set, frozenset, range, str, bytes):
            emit('length=' + str(len(obj)))
        emit('value=' + _preview(obj, max_items, width))
    _note_shown(given)
    return given


#: ``pandas.api.types.infer_dtype`` result -> Python type name, for object columns.
_INFERRED = {'string': 'str', 'integer': 'int', 'floating': 'float', 'boolean': 'bool',
             'complex': 'complex', 'decimal': 'Decimal', 'date': 'date', 'datetime': 'datetime',
             'datetime64': 'datetime', 'timedelta': 'timedelta', 'timedelta64': 'timedelta',
             'time': 'time', 'bytes': 'bytes'}


def _python_types(values):
    """``int | str``-style union of the Python types of the non-missing values ('object' if none)."""
    pd = _sys.modules['pandas']
    kept = [v for v in values if not (v is None or (pd.api.types.is_scalar(v) and bool(pd.isna(v))))]
    names = list(dict.fromkeys(type(v).__name__ for v in kept))
    if not names:
        return 'object'
    return ' | '.join(names) if len(names) <= 3 else 'object'


def _dtype_name(dtype, values=None):
    """Python type of a column shown under its name (``str``, ``int``, ``float``, ``bool`` ...)."""
    if _loaded(dtype, 'pandas', 'CategoricalDtype'):
        inner = _dtype_name(dtype.categories.dtype, dtype.categories)
        return 'category[' + inner + (', ordered]' if dtype.ordered else ']')
    kind = getattr(dtype, 'kind', 'O')
    if kind == 'b':
        return 'bool'
    if kind in 'iu':
        return 'int'
    if kind == 'f':
        return 'float'
    if kind == 'c':
        return 'complex'
    if kind == 'M':
        return 'datetime'
    if kind == 'm':
        return 'timedelta'
    if _loaded(dtype, 'pandas', 'StringDtype'):
        return 'str'
    if kind == 'O' and values is not None:
        inferred = _sys.modules['pandas'].api.types.infer_dtype(values, skipna=True)
        return _INFERRED.get(inferred) or _python_types(values)
    return 'object' if kind == 'O' else _clip(str(dtype), 16)


def _cells(series, shown, cell):
    """Display strings of the first ``shown`` values; missing values print as ``null``."""
    if not shown:
        return []
    pd = _sys.modules['pandas']
    missing = [v is None or (pd.api.types.is_scalar(v) and bool(pd.isna(v))) for v in series]
    if _loaded(series.dtype, 'pandas', 'CategoricalDtype'):
        series = series.astype(object)   # to_string would append a Categories footer
    text = series.to_string(index=False, header=False, na_rep='null').split('\n')[:shown]
    return [_clip('null' if gone else v.strip(), cell) for v, gone in zip(text, missing)]


def _display_width(text):
    """Terminal columns of ``text``: wide (e.g. CJK) characters count 2, combining marks 0."""
    return sum(0 if _unicodedata.combining(c) else 2 if _unicodedata.east_asian_width(c) in 'WF' else 1
               for c in text)


def _pad(text, size):
    return text + ' ' * (size - _display_width(text))


def _box_chars():
    """Box-drawing characters, or ASCII when stdout cannot encode them."""
    fancy = dict(h='\u2500', v='\u2502', sep='\u2506', tl='\u250c', tm='\u252c', tr='\u2510',
                 ml='\u255e', mm='\u256a', mr='\u2561', hh='\u2550', bl='\u2514', bm='\u2534',
                 br='\u2518', dots='\u2026')
    encoding = getattr(_sys.stdout, 'encoding', None)
    if not encoding:            # text buffers (StringIO, notebook capture) accept any character
        return fancy
    try:
        ''.join(fancy.values()).encode(encoding)
        return fancy
    except (LookupError, UnicodeEncodeError):
        return dict(h='-', v='|', sep='|', tl='+', tm='+', tr='+', ml='+', mm='+', mr='+', hh='=',
                    bl='+', bm='+', br='+', dots='...')


# Shared by peek, glimpse and plotting. IPython compiles each top-level statement
# separately. Remember the stack's code objects so a wrapped call is covered, but
# a later statement (e.g. ``df.peek(); df``) still displays the same object.
class _ShownHandle:
    __slots__ = ('token', '__weakref__')


_shown = _ContextVar('_sctidy_shown', default=None)
_context_guard = _ContextVar('_sctidy_shown_guard')
# Context copies carry only a handle, not the records. In particular, clearing
# the owner releases strong fallback references and pending draw frames even
# if a copied context lives on without ever calling a display helper.
_shown_records = _weakref.WeakKeyDictionary()
_handle_cells = _weakref.WeakKeyDictionary()
_display_lock = _RLock()


def _owned_shown():
    handle = _shown.get()
    if handle is None:
        return None
    token = handle.token
    if token is None:
        _shown.set(None)
        return None
    # A token can only be reset in the exact context that created it.
    try:
        _context_guard.reset(token)
    except (ValueError, RuntimeError):
        _shown.set(None)
        return None
    handle.token = _context_guard.set(None)
    return handle


def _shown_entries():
    handle = _owned_shown()
    return _shown_records.get(handle, ()) if handle is not None else ()


def _cell_key():
    try:
        count = getattr(_display_shell(), 'execution_count', None)
        return count if type(count) is int else None
    except Exception:
        return None


def _drop_stale_clear_callbacks(shell):
    """Remove pre-reload ``post_run_cell`` clear hooks bound to an old module."""
    callbacks = getattr(getattr(shell, 'events', None), 'callbacks', None)
    if not isinstance(callbacks, dict):
        return
    registered = callbacks.get('post_run_cell')
    if not isinstance(registered, list):
        return
    registered[:] = [cb for cb in registered if not (
        getattr(cb, '__name__', None) == '_clear_shown'
        and getattr(cb, '__module__', None) == __name__
        and cb is not _clear_shown)]


def _release_handle(handle):
    handle.token = None
    _shown_records.pop(handle, None)
    _handle_cells.pop(handle, None)


def _clear_shown(*_):
    pending = []
    with _display_lock:
        # Top-level ``await`` cells run in a Task with a copied context, so the
        # post_run_cell callback cannot own their handles. Match them by cell.
        key = _cell_key()
        foreign = [h for h, cell in list(_handle_cells.items())
                   if key is not None and cell == key]
        handle = _owned_shown()
        _shown.set(None)
        for owned in ([handle] if handle is not None else []) + foreign:
            entries = _shown_records.get(owned, ())
            pending.extend(entry for entry in entries if entry[2] == _PENDING_KIND)
            if owned is handle and owned.token is not None:
                _context_guard.reset(owned.token)
            _release_handle(owned)
    # Deferred plotnine displays whose cell ended without a displayhook (e.g.
    # ``fig = plot_umap(..., show=True)``) still show once.
    for _, _, _, display in _pending_displays(pending):
        display()


def _writable_shown_marker(value):
    # Use only ordinary attribute assignment, with no user setter or custom
    # descriptor to probe. Never write a test marker into the user's state.
    cls = type(value)
    marker = _inspect.getattr_static(cls, '_sctidy_shown_codes', None)
    custom_setter = _inspect.getattr_static(cls, '__setattr__') is not object.__setattr__
    if type(marker) is _types.MemberDescriptorType:
        # A custom setter is permitted when it delegates to the slot descriptor;
        # no setter is invoked here (the fallback record is held externally).
        return (marker.__name__ == '_sctidy_shown_codes'
                and marker.__objclass__ in type.__getattribute__(cls, '__mro__'))
    if custom_setter:
        return False
    missing = object()
    if any(_inspect.getattr_static(type(marker), method, missing) is not missing
           for method in ('__set__', '__delete__')):
        return False
    namespace = _inspect.getattr_static(value, '__dict__', None)
    return type(namespace) is _types.GetSetDescriptorType


_PENDING_KIND = 'plotnine-pending'


class _GroupMember:
    """One named plot of a returned dict whose plots share a single pending display."""
    __slots__ = ('group', 'key', 'copied')

    def __init__(self, group, key, copied=False):
        self.group = group      # (names in display order, show callback taking {name: plot})
        self.key = key
        self.copied = copied    # a later copy, e.g. with an appended theme


def _contained_ids(value):
    """Ids of ``value`` and everything nested in its mappings, lists and tuples."""
    visited, stack = {}, [value]
    while stack:
        item = stack.pop()
        if id(item) not in visited:
            visited[id(item)] = item    # keeps temporary containers alive, so ids stay unique
            stack.extend(_plot_children(item))
    return visited


def _group_targets(entries, contained):
    """Choose the plots one group displays: ({name: plot}, whether the cell value holds them).

    Copies follow their original in ``entries``. Plots found in the cell value win, then
    copies (``result['name'] + theme(...)``), then every plot of the group.
    """
    versions = {}
    for ref, _, _, member in entries:
        target = ref()
        if target is not None:
            versions.setdefault(member.key, []).append((target, member.copied))
    held = {key: [t for t, _ in items if id(t) in contained] for key, items in versions.items()}
    # A copy that owns a figure is a leftover of an explicit draw or save.
    copies = {key: [t for t, copied in items if copied and 'figure' not in getattr(t, '__dict__', ())]
              for key, items in versions.items()}
    originals = {key: [t for t, copied in items if not copied] for key, items in versions.items()}
    for choice in (held, copies, originals):
        chosen = {key: choice[key][-1] for key in entries[0][3].group[0] if choice.get(key)}
        if chosen:
            return chosen, choice is held
    return {}, False


def _pending_displays(entries, value=None):
    """[(plots, codes, held, display)] with one item per single plot or group of plots."""
    displays, seen, groups = [], set(), {}
    for entry in entries:
        ref, codes, _, show = entry
        if isinstance(show, _GroupMember):
            key = id(show.group)
            if key not in groups:
                groups[key] = []
                displays.append(groups[key])
            groups[key].append(entry)
            continue
        target = ref()
        if target is not None and id(target) not in seen:
            seen.add(id(target))
            displays.append(((target,), codes, False, _partial(show, target)))
    contained = _contained_ids(value) if groups and value is not None else {}
    out = []
    for item in displays:
        if isinstance(item, list):
            chosen, held = _group_targets(item, contained)
            if not chosen:
                continue
            item = (tuple(chosen.values()), item[0][1], held, _partial(item[0][3].group[1], chosen))
        out.append(item)
    return out


def _remember_shown(value, codes, kind, completed=None):
    try:
        ref = _weakref.ref(value)
    except TypeError:
        # Preserve the fallback for writable objects without putting display
        # state in their slots, __dict__, copies or pickle state. A strong
        # reference prevents id reuse and is released at statement/cell cleanup.
        if not _writable_shown_marker(value):
            return
        def ref():
            return value

    handle = _owned_shown()
    if handle is None:
        handle = _ShownHandle()
        handle.token = _context_guard.set(None)
        _shown.set(handle)
    with _display_lock:
        if handle not in _handle_cells:
            key = _cell_key()
            if key is not None:
                _handle_cells[handle] = key
        entries = _shown_records.get(handle, ())
        _shown_records[handle] = (*entries, (ref, codes, kind, completed))


_private_copies = _ContextVar('_sctidy_private_copies', default=False)


@_contextmanager
def _untracked_copies():
    """Copies made here (e.g. to save a plot) never take over the display of their source."""
    token = _private_copies.set(True)
    try:
        yield
    finally:
        _private_copies.reset(token)


def _inherit_shown(source, target):
    """Only copies made *after* a plot was shown inherit its statement scope.

    A pending display is moved to the copy, so an expression such as
    ``plot_umap(...) + theme(figure_size=(10, 10))`` shows the final object.
    A plot of a group keeps its own record too: the group chooses what to show.
    """
    if _private_copies.get():
        return target
    inherited = []
    try:
        handle = _owned_shown()
        if handle is None:
            return target
        with _display_lock:
            entries = _shown_records.get(handle, ())
            remaining, found_shown = [], False
            for entry in entries:
                ref, codes, kind, extra = entry
                if ref() is source and kind == _PENDING_KIND:
                    if not isinstance(extra, _GroupMember):
                        inherited.append((codes, kind, extra))
                        continue
                    inherited.append((codes, kind, _GroupMember(extra.group, extra.key, True)))
                if ref() is source and kind == 'plotnine' and not found_shown:
                    found_shown = True
                    inherited.append((codes, kind, None))
                remaining.append(entry)
            if not inherited:
                return target
            _shown_records[handle] = tuple(remaining)
        for codes, kind, extra in inherited:
            _remember_shown(target, codes, kind, extra)
    except Exception:
        pass
    return target


def _plot_children(value):
    """Only traverse mapping values and list/tuple items, never arbitrary iterators."""
    if isinstance(value, _Mapping):
        return value.values()
    if isinstance(value, (tuple, list)):
        return value
    return ()


def _printed_here(result, code):
    """Allow direct peek/glimpse results, but only shown plots in nested containers."""
    entries = _shown_entries()
    if not entries:
        return False
    visited = {}

    def noted(value, *, plots_only):
        return value is not None and any(
            code in codes and kind != _PENDING_KIND
            and (not plots_only or kind != 'text') and ref() is value
            and (completed is None or completed())
            for ref, codes, kind, completed in entries)

    def printed_plot(value):
        if noted(value, plots_only=True):
            return True
        # A provisional False rejects cycles. Keep the object alive too: custom
        # mappings may yield temporary containers whose ids could be reused.
        key = id(value)
        if key in visited:
            return visited[key][1]
        visited[key] = (value, False)
        nonempty = False
        for item in _plot_children(value):
            if not printed_plot(item):
                return False
            nonempty = True
        visited[key] = (value, nonempty)
        return nonempty

    if noted(result, plots_only=False):
        return True
    # Historically a flat tuple/list of peek results also skips the displayhook.
    if type(result) in (tuple, list) and result and all(
        not isinstance(item, (_Mapping, tuple, list)) and noted(item, plots_only=False)
        for item in result
    ):
        return True
    return printed_plot(result)


def _pending_entries():
    """Remove and return the pending plotnine displays of the current context."""
    handle = _owned_shown()
    if handle is None:
        return ()
    with _display_lock:
        entries = _shown_records.get(handle, ())
        pending = tuple(e for e in entries if e[2] == _PENDING_KIND)
        if pending:
            _shown_records[handle] = tuple(e for e in entries if e[2] != _PENDING_KIND)
    return pending


def _resolve_pending(result, code):
    """Show pending plotnine results once, including appended themes on copies."""
    pending = _pending_entries()
    if not pending:
        return
    for plots, codes, held, display in _pending_displays(pending, result):
        display()
        # Only a display produced by this statement suppresses the cell value; for a
        # group, so does a display of the very plots the cell value holds.
        if held or code in codes:
            for plot in plots:
                _remember_shown(plot, codes | {code}, 'plotnine')


def _suppressing_call(self, result=None):
    """Skip the cell value only if it or all its items were already shown."""
    if _shown.get() is not None and result is not None:
        try:
            code = _sys._getframe(1).f_code
            _resolve_pending(result, code)
            printed = _printed_here(result, code)
        except Exception:  # Empty, mixed or unreadable containers display normally.
            printed = False
        _clear_shown()
        if printed:
            return None
    return self._sctidy_display_call(result)


def _display_shell():
    try:
        ipython = _sys.modules.get('IPython')
        if ipython is not None:
            return ipython.get_ipython()
    except Exception:
        pass
    return None


def _active_displayhook():
    try:
        return getattr(_display_shell(), 'displayhook', None)
    except Exception:
        return None


def _install_display_hook():
    """Install the display guard once per IPython shell; True when active."""
    shell = _display_shell()
    hook = getattr(shell, 'displayhook', None)
    if hook is None:
        return False
    with _display_lock:
        cls = type(hook)
        # Upgrade a hook installed by an older module version; reloading
        # this module rebinds its helpers, so the marker alone is stale.
        current = (getattr(cls, '_sctidy_shown_hook', False)
                   and getattr(cls, '__call__', None) is _suppressing_call)
        # A pre-shared peek-only hook keeps working against the reloaded
        # globals; do not wrap it a second time.
        legacy_peek = (getattr(cls, '_sctidy_peek_hook', False)
                       and not getattr(cls, '_sctidy_shown_hook', False))
        if not (current or legacy_peek):
            original_call = getattr(cls, '_sctidy_display_call', None) or cls.__call__
            # Swap the hook's class for a subclass once; all references then use the same guard.
            hook.__class__ = type(cls.__name__, (cls,), {
                '_sctidy_shown_hook': True, '_sctidy_display_call': original_call,
                '__call__': _suppressing_call, '__module__': cls.__module__,
                '__qualname__': cls.__qualname__})
            _drop_stale_clear_callbacks(shell)
            shell.events.register('post_run_cell', _clear_shown)
    return True


def _caller_codes():
    codes, frame = set(), _sys._getframe(2)
    while frame is not None and len(codes) < 100:
        codes.add(frame.f_code)
        frame = frame.f_back
    return frozenset(codes)


def _note_shown(data, *, plotnine=False, figure=False, completed=None):
    """Remember a display for this IPython statement, optionally pending completion."""
    try:
        if not _install_display_hook():
            return
        kind = 'plotnine' if plotnine else 'figure' if figure else 'text'
        _remember_shown(data, _caller_codes(), kind, completed)
    except Exception:   # display nicety only (e.g. an object without weak references): never break the caller
        pass


def _note_pending_plot(data, show):
    """Defer a plotnine show until the cell value (and appended themes) is known.

    A mapping of named plots is one display group: ``show`` receives ``{name: plot}``
    once, holding every plot or only those the cell value uses. The mapping itself is
    not tracked, because the public wrappers return a converted copy of it.
    """
    try:
        if not _install_display_hook():
            show(data)
            return
        codes = _caller_codes()
        if not isinstance(data, _Mapping):
            _remember_shown(data, codes, _PENDING_KIND, show)
            return
        group = (tuple(data), show)
        for name, plot in data.items():
            _remember_shown(plot, codes, _PENDING_KIND, _GroupMember(group, name))
    except Exception:
        # Without usable display tracking, keep the immediate show semantics.
        show(data)


def peek(obj, n=10, *, max_columns=20, width=100):
    """Print the first ``n`` rows of a DataFrame as a polars-style table; return the input.

    Display only: no mutation or saving. A Series is shown as one column. In IPython/Jupyter the
    returned object is not displayed again when it is the cell's value (only the table shows), nor
    a tuple of peek results such as ``a.peek(), b.peek()``.

    Parameters
    ----------
    obj : required
        pandas DataFrame or Series.
    n : default 10
        Positive integer: number of leading rows shown.
    max_columns : default 20
        Positive integer: maximum columns shown (fewer if they do not fit in ``width``).
    width : default 100
        Integer >= 40: maximum characters per printed line.

    Returns
    -------
    The input ``obj`` itself (pandas DataFrame or Series, not a copy); the table is printed.

    Examples
    --------
    >>> from sctidy.core.object_display import peek
    >>> peek(df, 5)
    >>> obj.metadata.peek(5)   # same output, as a DataFrame method
    """
    for name, value in (('n', n), ('max_columns', max_columns), ('width', width)):
        if type(value) is not int:
            raise TypeError(name + ' must be a positive integer (not bool)')
        if value < (40 if name == 'width' else 1):
            raise ValueError(name + (' must be >= 40' if name == 'width' else ' must be positive'))
    data = obj                       # returned unchanged, so calls chain
    if _loaded(obj, 'pandas', 'Series'):
        obj = obj.to_frame(name=0 if obj.name is None else obj.name)
    elif not _loaded(obj, 'pandas', 'DataFrame'):
        raise TypeError('peek shows a pandas DataFrame or Series; got ' + _type_name(obj) +
                        ' (use glimpse for other objects, or pass e.g. adata.obs)')
    pd = _sys.modules['pandas']
    box = _box_chars()
    n_rows, n_cols = obj.shape
    head = obj.iloc[:n]
    shown = len(head)
    more_rows = n_rows > shown
    cell = max(10, width // 3)

    def column(label, dtype, values):
        return (label, dtype, values, max([_display_width(label), len(dtype), 3]
                                          + [_display_width(v) for v in values]))

    columns = []
    index = obj.index
    default_index = (isinstance(index, pd.RangeIndex) and index.start == 0 and index.step == 1
                     and index.name is None)
    if not default_index:   # meaningful row labels (e.g. cell IDs) are shown as the first column
        labels = head.index.to_series(index=range(shown))
        name = '' if index.name is None else _clip(str(index.name), cell)
        columns.append(column(name, _dtype_name(index.dtype, index[:n]), _cells(labels, shown, cell)))
    # Room for the frame borders and, when columns are cut, one ellipsis column.
    used = 1 + sum(size + 3 for *_, size in columns)
    reserve = len(box['dots']) + 3
    limit = min(n_cols, max_columns)
    for position in range(limit):
        series = head.iloc[:, position]
        candidate = column(_clip(str(obj.columns[position]), cell),
                           _dtype_name(obj.dtypes.iloc[position], obj.iloc[:, position]),
                           _cells(series, shown, cell))
        last = position == n_cols - 1
        if columns and used + candidate[3] + 3 + (0 if last else reserve) > width:
            break
        columns.append(candidate)
        used += candidate[3] + 3
    n_data = len(columns) - (0 if default_index else 1)
    cut_columns = n_data < n_cols
    if cut_columns:
        dots = box['dots']
        columns.append((dots, '', [dots] * shown, len(dots)))

    def line(left, mid, right, fill):
        return left + mid.join(fill * (size + 2) for *_, size in columns) + right

    def row(texts):
        return box['v'] + box['sep'].join(' ' + _pad(t, size) + ' '
                                          for t, (*_, size) in zip(texts, columns)) + box['v']

    print('shape: (' + str(n_rows) + ', ' + str(n_cols) + ')')
    print(line(box['tl'], box['tm'], box['tr'], box['h']))
    print(row([label for label, *_ in columns]))
    print(row(['---' if dtype else '' for _, dtype, *_ in columns]))
    print(row([dtype for _, dtype, *_ in columns]))
    print(line(box['ml'], box['mm'], box['mr'], box['hh']))
    for r in range(shown):
        print(row([values[r] for _, _, values, _ in columns]))
    if more_rows:
        print(row([box['dots']] * len(columns)))
    print(line(box['bl'], box['bm'], box['br'], box['h']))
    if more_rows:
        print('# ' + str(n_rows - shown) + ' more rows')
    if cut_columns:
        rest = [str(c) for c in obj.columns[n_data:n_data + max_columns]]
        more = ', '.join(rest) + (', ...' if n_cols - n_data > max_columns else '')
        print(_clip('# ' + str(n_cols - n_data) + ' more columns: ' + more, width))
    _note_shown(data)
    return data
