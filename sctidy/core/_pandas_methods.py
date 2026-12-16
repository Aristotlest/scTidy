"""Attach ``peek`` (``df.peek()``) and the table verbs of ``sctidy.core.verbs`` to pandas.

``df.<verb>(...)`` is ``sctidy.core.verbs.<verb>(df, ...)`` for the verbs that take a
table (``df.mutate``, ``df.arrange``, ``df.summarise`` ...). The four verbs whose
names pandas already uses for something else get an ``f_`` prefix instead:
``df.f_filter``, ``df.f_count``, ``df.f_rename``, ``df.f_join`` (pandas' own
``filter``/``count``/``rename``/``join`` are untouched). ``@name`` resolves in
the caller's scope as with the function form. Each returns a new DataFrame
(``group_by`` a ``GroupedFrame``), so calls chain:
``df.f_filter('x > @cut').arrange('x')``.
``df.colnames`` and ``df.rownames`` are read-only properties giving the column
and row names as lists (``obj.metadata.colnames``); ``df.type`` is the class name
(``'DataFrame'``) and ``df.shape`` is pandas' own ``(rows, columns)`` tuple. A
column named ``type`` is then read with ``df['type']``.
``s.levels`` lists a column's categories (R ``levels``; sorted unique values for a
non-categorical column). ``Series.unique`` keeps pandas' call (``s.unique()`` is unchanged) and also works without
parentheses as the unique values, a read-only list stand-in (``len``, indexing, ``==``,
``in``): ``list(s.unique)`` and ``s.unique.list`` give a list (order of appearance, missing
values kept), so ``obj.metadata.celltype.unique.list`` reads
like R ``unique(obj$celltype)``. This is the one pandas attribute sctidy wraps.

Registered once pandas is loaded: at ``import sctidy`` when pandas is already
imported, otherwise on the first top-level ``sctidy`` name or sctidy_object use.
Apart from ``Series.unique`` (wrapped, call unchanged), an existing attribute of the
same name on pandas (from pandas itself or another package) is never replaced.
"""
import sys
import warnings

_registered = False

#: Verbs of ``sctidy.core.verbs`` that take a table first, attached as DataFrame methods.
TABLE_VERBS = ('filter', 'arrange', 'select', 'mutate', 'count', 'group_by', 'summarise', 'distinct',
               'rename', 'slice_head', 'slice_sample', 'join', 'separate', 'unite', 'bind_rows',
               'pivot_longer', 'pivot_wider', 'set_group_order')
#: Verbs whose names pandas.DataFrame already uses; attached as ``f_<verb>`` instead (fixed list,
#: so the method names do not depend on the installed pandas version).
PANDAS_NAMES = ('filter', 'count', 'rename', 'join')
PREFIX = 'f_'


def method_name(verb):
    """DataFrame method name of ``verb``: ``f_<verb>`` for the pandas names, else ``verb``."""
    return PREFIX + verb if verb in PANDAS_NAMES else verb


def _peek(self, n=10, *, max_columns=20, width=100):
    """Print the first ``n`` rows with a type row under the header; return ``self`` (sctidy ``peek``)."""
    from sctidy.core.object_display import peek
    return peek(self, n=n, max_columns=max_columns, width=width)


def _forwarder(verb):
    def method(self, /, *args, **kwargs):
        from sctidy.core import verbs
        return getattr(verbs, verb)(self, *args, **kwargs)
    name = method_name(verb)
    method.__name__ = method.__qualname__ = name
    method.__doc__ = (f'``df.{name}(...)`` is ``sctidy.core.verbs.{verb}(df, ...)``; '
                      f'see ``help(sctidy.core.verbs.{verb})``.')
    method._sctidy_verb = verb
    return method


#: DataFrame method name -> method; all share one code object.
VERB_METHODS = {method_name(verb): _forwarder(verb) for verb in TABLE_VERBS}

#: Read-only DataFrame properties: ``df.colnames`` / ``df.rownames`` (lists, like R).
NAME_PROPERTIES = ('colnames', 'rownames')


def _name_property(name):
    def get(self):
        from sctidy.core import verbs
        return getattr(verbs, name)(self)
    return property(get, doc=f'``df.{name}`` is ``sctidy.core.verbs.{name}(df)``: a list (read only).')


def _type(self):
    return type(self).__name__


def _levels(self):
    import pandas as pd
    values = self.cat.categories if isinstance(self.dtype, pd.CategoricalDtype) else pd.Categorical(self).categories
    return values.tolist()


#: ``s.levels``: categories as a list (R ``levels(factor(x))``; read only).
LEVELS_PROPERTY = property(_levels, doc=(
    '``s.levels``: a categorical column\'s categories in their order (unused ones included), '
    'otherwise the sorted unique non-missing values, as a ``list`` (R ``levels(factor(x))``; '
    'read only).'))

#: ``df.type``: the class name, like ``sctidy_object.type`` / ``sctidy_dict.type`` (read only).
TYPE_PROPERTY = property(_type, doc="``df.type`` is the class name, ``'DataFrame'`` (read only).")

PROPERTIES = {**{name: _name_property(name) for name in NAME_PROPERTIES}, 'type': TYPE_PROPERTY}


class _UniqueValues:
    """``s.unique`` without parentheses: the unique values of ``s``; calling it is pandas' own
    ``Series.unique``."""
    __slots__ = ('_series', '_function')

    def __init__(self, series, function):
        self._series = series
        self._function = function

    def __call__(self, *args, **kwargs):
        return self._function(self._series, *args, **kwargs)

    @property
    def list(self):
        """The unique values as a ``list`` of Python scalars, in order of appearance."""
        values = self._function(self._series)
        return values.tolist() if hasattr(values, 'tolist') else list(values)

    # A read-only list stand-in: len, indexing, slicing, ==, in, reversed, index, count.
    def __iter__(self):
        return iter(self.list)

    def __len__(self):
        return len(self.list)

    def __getitem__(self, index):
        return self.list[index]

    def __contains__(self, value):
        return value in self.list

    def __reversed__(self):
        return reversed(self.list)

    def index(self, value, *args):
        return self.list.index(value, *args)

    def count(self, value):
        return self.list.count(value)

    def __eq__(self, other):
        from collections.abc import Sequence
        if isinstance(other, _UniqueValues):
            return self.list == other.list
        if isinstance(other, Sequence) and not isinstance(other, (str, bytes)):
            return self.list == list(other)
        return NotImplemented

    __hash__ = None

    def __repr__(self):
        return repr(self.list)

    @property
    def __doc__(self):
        return self._function.__doc__

    @property
    def __wrapped__(self):                       # inspect.signature(s.unique) is pandas' signature
        return self._function.__get__(self._series)


def _register_sequence():
    from collections.abc import Sequence
    Sequence.register(_UniqueValues)              # accepted wherever a name sequence is


_register_sequence()


class _UniqueDescriptor:
    """Class attribute replacing ``pandas.Series.unique``; ``Series.unique`` itself stays pandas'."""

    def __init__(self, function):
        self.function = function

    def __get__(self, series, cls=None):
        if series is None:
            return self.function
        return _UniqueValues(series, self.function)


def _wrap_unique(pd):
    """Install :class:`_UniqueDescriptor` on ``pd.Series`` (once); False if ``unique`` is not pandas'."""
    current = pd.Series.__dict__.get('unique')
    if isinstance(current, _UniqueDescriptor):
        return True
    if not (callable(current) and getattr(current, '__module__', '').startswith('pandas.')):
        return False
    pd.Series.unique = _UniqueDescriptor(current)
    return True


def _attach(cls, name, value):
    """Set ``cls.name = value`` unless another attribute already has that name; True if it is ours."""
    current = getattr(cls, name, None)
    if current is None:
        setattr(cls, name, value)
        return True
    return current is value


def register():
    """Add ``peek`` (DataFrame, Series) and the table verbs (DataFrame) once pandas is imported."""
    global _registered
    if _registered:
        return
    pd = sys.modules.get('pandas')
    if pd is None:
        return
    _registered = True
    for cls in (pd.DataFrame, pd.Series):
        if not _attach(cls, 'peek', _peek):
            warnings.warn(f'pandas.{cls.__name__} already has a peek attribute; sctidy did not replace it '
                          '(use sctidy.core.object_display.peek(df) instead)', UserWarning, stacklevel=2)
    if not _wrap_unique(pd):
        warnings.warn('pandas.Series.unique is not pandas\' own; sctidy did not wrap it '
                      '(use list(s.unique()) instead of s.unique.list)', UserWarning, stacklevel=2)
    from sctidy.core.function_params import _attach_function
    for method in (_peek, *VERB_METHODS.values()):
        _attach_function(method)                                        # df.f_filter.params()
    from sctidy.core._boundary import PASSTHROUGH_CODES
    PASSTHROUGH_CODES.add(next(iter(VERB_METHODS.values())).__code__)   # skipped by _caller_env
    taken = [name for name, method in {**VERB_METHODS, **PROPERTIES}.items()
             if not _attach(pd.DataFrame, name, method)]
    if not _attach(pd.Series, 'levels', LEVELS_PROPERTY):
        taken.append('Series.levels')
    if taken:
        warnings.warn(f'pandas.DataFrame already has {", ".join(taken)}; sctidy did not replace them '
                      '(use the sctidy.core.verbs functions instead)', UserWarning, stacklevel=2)
