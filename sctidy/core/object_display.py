"""Bounded, stdout-only inspection of native objects; imports only stdlib."""
import datetime as _datetime
import inspect as _inspect
import itertools as _itertools
import sys as _sys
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
_shown = []


def _clear_shown(*_):
    _shown.clear()


def _printed_here(value, code):
    """``value`` was already displayed in the statement whose code object is ``code``."""
    if value is None:
        return False
    if any(ref is not None and ref() is value and code in codes for ref, codes in _shown):
        return True
    # Plotnine ``+`` deep-copies the plot, so a derived plot carries the marker instead.
    try:
        codes = object.__getattribute__(value, '_sctidy_shown_codes')
    except Exception:
        return False
    return isinstance(codes, frozenset) and code in codes


def _suppressing_call(self, result=None):
    """Display hook: skip the cell value if it or all items of a tuple/list were already shown."""
    if _shown and result is not None:
        code = _sys._getframe(1).f_code
        items = result if type(result) in (tuple, list) and result else (result,)
        printed = all(_printed_here(item, code) for item in items)
        _clear_shown()
        if printed:
            return None
    return self._sctidy_display_call(result)


def _note_shown(data):
    """In IPython, remember ``data`` so the display hook does not show it again (same statement)."""
    ipython = _sys.modules.get('IPython')
    if ipython is None:
        return
    try:
        shell = ipython.get_ipython()
        hook = getattr(shell, 'displayhook', None)
        if hook is None:
            return
        try:
            ref = _weakref.ref(data)
        except TypeError:
            ref = None
        cls = type(hook)
        # Older releases installed this same wrapper under the peek-specific marker.
        # Keep recognizing it so autoreload in a live kernel never wraps the wrapper.
        if not (getattr(cls, '_sctidy_shown_hook', False) or
                getattr(cls, '_sctidy_peek_hook', False)):
            # Swap the hook's class for a subclass once; all references then use the same guard.
            hook.__class__ = type(cls.__name__, (cls,), {
                '_sctidy_shown_hook': True, '_sctidy_display_call': cls.__call__,
                '__call__': _suppressing_call, '__module__': cls.__module__,
                '__qualname__': cls.__qualname__})
            shell.events.register('post_run_cell', _clear_shown)
        codes, frame = set(), _sys._getframe(1)
        while frame is not None and len(codes) < 100:
            codes.add(frame.f_code)
            frame = frame.f_back
        shown = frozenset(codes)
        _shown.append((ref, shown))
        # Plotnine ``+`` deep-copies the plot (e.g. ``plot + theme(...)``); the copied
        # attribute keeps the statement scope while the weakref identity is lost.
        try:
            object.__setattr__(data, '_sctidy_shown_codes', shown)
        except Exception:
            pass
    except Exception:   # display nicety only (e.g. an object without weak references): never break the caller
        pass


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
