"""DataFrame core of the tidy verbs (private; the public API is ``sctidy.core.verbs``).

Everything here works on pandas tables only and never imports AnnData or
SciPy: caller scope for ``@name``, column selectors, deferred ``col``
expressions, NA-aware conditions, mutate, the grouping engine, row order,
value functions (case_when, recode, coalesce, str_c, n) and the table
verbs (slice, distinct, rename, join). ``sctidy.core.verbs`` adds the object
(AnnData) side and the public signatures.
"""
import copy
import difflib
import keyword
import operator
import re
import sys
import warnings

import numpy as np
import pandas as pd
from pandas.errors import UndefinedVariableError

from sctidy.core._boundary import PASSTHROUGH_CODES as _PASSTHROUGH_CODES
from sctidy._utils.tidy_table import _copy_metadata

_MAX_GROUP_PRODUCT = 10_000_000


# --------------------------------------------------------------------------- #
# Caller scope for ``@var``
# --------------------------------------------------------------------------- #
_TRANSPARENT = frozenset({'<lambda>', '<genexpr>', '<listcomp>', '<setcomp>', '<dictcomp>'})


def _is_pipeline_stage(frame):
    code = frame.f_code
    return (code.co_name == '<lambda>' and code.co_argcount == 1
            and code.co_varnames[0].startswith('_pipeline_value_'))


def _lexical_parent(frame):
    """Frame that defines ``frame``'s code object (its lexical scope), if on the stack."""
    code, back = frame.f_code, frame.f_back
    while back is not None:
        if code in back.f_code.co_consts:
            return back
        back = back.f_back
    return frame.f_back if _is_pipeline_stage(frame) else None


class _Env(tuple):
    """(locals, globals, shadowed): ``shadowed`` holds local names of enclosing
    function frames of the same module that are not visible to ``@name``."""

    __slots__ = ()

    def __new__(cls, local, global_, shadowed=frozenset()):
        return super().__new__(cls, (local, global_, frozenset(shadowed)))


def _caller_env(depth):
    """Scope used for ``@name`` in the frame ``depth`` levels above the caller.

    Lambda, generator-expression and comprehension frames (including the
    ``>>>`` stage lambdas) are transparent: locals of their lexical parents are
    merged underneath. Local names of other function frames of the same module
    further up the stack are recorded so that an ``@name`` that would silently
    fall back to a module global can be reported as ambiguous. Pass-through
    forwarding frames (DataFrame verb methods, boundary wrappers) are skipped.
    """
    frame = sys._getframe(depth + 1)
    while frame.f_code in _PASSTHROUGH_CODES and frame.f_back is not None:
        frame = frame.f_back
    chain = []
    try:
        while True:
            chain.append(frame)
            if frame.f_code.co_name in _TRANSPARENT or _is_pipeline_stage(frame):
                parent = _lexical_parent(frame)
                if parent is not None:
                    frame = parent
                    continue
            break
        local = {}
        for item in reversed(chain):
            local.update(item.f_locals)
        globals_ = chain[0].f_globals
        shadowed = set()
        outer = chain[-1].f_back
        while outer is not None:
            if outer.f_globals is globals_ and outer.f_locals is not globals_:
                shadowed.update(outer.f_code.co_varnames)
                shadowed.update(outer.f_code.co_cellvars)
            outer = outer.f_back
        return _Env(local, dict(globals_), shadowed)
    finally:
        del frame, chain


# --------------------------------------------------------------------------- #
# Names, suggestions and selectors
# --------------------------------------------------------------------------- #
def _unknown(name, candidates, label):
    pool = [str(x) for x in candidates]
    lowered = {x.lower(): x for x in pool}
    hints = [lowered[name.lower()]] if isinstance(name, str) and name.lower() in lowered else []
    if isinstance(name, str):
        hints += [x for x in difflib.get_close_matches(name, pool, n=3, cutoff=0.6) if x not in hints]
    message = f'unknown {label} {name!r}'
    if hints:
        message += '; did you mean ' + ', '.join(repr(x) for x in hints[:3]) + '?'
    return message


class _Selector:
    """Lazy column selector resolved against a table's column names."""

    _KINDS = ('contains', 'starts_with', 'ends_with', 'matches', 'everything')

    def __init__(self, kind, patterns=(), ignore_case=True, *, _label=None):
        if kind not in self._KINDS:
            raise ValueError(f'unknown selector kind {kind!r}')
        if not isinstance(ignore_case, bool):
            raise TypeError('ignore_case must be bool')
        patterns = tuple(patterns)
        label = _label or (kind if kind == 'everything' else 'col_' + kind)
        if kind != 'everything':
            if not patterns:
                raise ValueError(f'{label}() needs at least one pattern')
            if any(not isinstance(p, str) or not p for p in patterns):
                raise TypeError(f'{label}() patterns must be nonempty strings')
        flags = re.IGNORECASE if ignore_case else 0
        self.kind, self.patterns, self.ignore_case = kind, patterns, ignore_case
        self._regex = [re.compile(p, flags) for p in patterns] if kind == 'matches' else None

    def _hit(self, column, i):
        name = str(column)
        if self.kind == 'matches':
            return self._regex[i].search(name) is not None
        pattern = self.patterns[i]
        if self.ignore_case:
            name, pattern = name.casefold(), pattern.casefold()
        if self.kind == 'contains':
            return pattern in name
        if self.kind == 'starts_with':
            return name.startswith(pattern)
        return name.endswith(pattern)

    def resolve(self, columns):
        """Matched names: pattern order, then table order; de-duplicated."""
        columns = list(columns)
        if self.kind == 'everything':
            return columns
        out = []
        for i in range(len(self.patterns)):
            out.extend(c for c in columns if self._hit(c, i))
        return list(dict.fromkeys(out))

    def __repr__(self):
        if self.kind == 'everything':
            args = ''
        elif len(self.patterns) == 1:
            args = repr(self.patterns[0])
        else:
            args = repr(list(self.patterns))
        if self.kind != 'everything' and not self.ignore_case:
            args += ', ignore_case=False'
        # Public constructors are col_contains/col_starts_with/... and everything().
        name = self.kind if self.kind == 'everything' else 'col_' + self.kind
        return f'{name}({args})'



def _spec_list(value, label):
    """One R ``c(...)`` argument: a single spec or one list/tuple/Index of specs, as a tuple."""
    if isinstance(value, (list, tuple, pd.Index)):
        specs = tuple(value)
        nested = [v for v in specs if isinstance(v, (list, tuple, pd.Index))]
        if nested:
            raise TypeError(f'{label} takes one flat list, not nested lists')
        return specs
    return (value,)


def _flatten(specs):
    for spec in specs:
        if isinstance(spec, (list, tuple, pd.Index)):
            yield from spec
        else:
            yield spec


def _resolve(columns, specs, label):
    columns = pd.Index(columns)
    out = []
    for spec in _flatten(specs):
        if isinstance(spec, _Selector):
            out.extend(spec.resolve(columns))
        elif isinstance(spec, str):
            if spec not in columns:
                raise KeyError(_unknown(spec, columns, label))
            out.append(spec)
        else:
            raise TypeError(f'{label} must be names or selectors, not {type(spec).__name__}')
    return list(dict.fromkeys(out))


def _column(frame, key):
    if not isinstance(key, str):
        raise TypeError('obj[...] takes one metadata column name; use fetch()/subset() otherwise')
    if key not in frame.columns:
        raise KeyError(_unknown(key, frame.columns, 'metadata column'))
    return _copy_metadata(frame[[key]])[key]


# --------------------------------------------------------------------------- #
# Deferred column expressions (``col``)
# --------------------------------------------------------------------------- #
class _UnknownColumn(KeyError):
    pass


class _Context:
    """Table an expression is evaluated on; ``na_aware`` for filter conditions.

    ``whole`` is the ungrouped table when ``frame`` is one group of it (grouped
    mutate/summarise); value functions that validate against all values use it.
    """
    __slots__ = ('frame', 'na_aware', 'whole')

    def __init__(self, frame, na_aware, whole=None):
        self.frame = frame
        self.na_aware = na_aware
        self.whole = frame if whole is None else whole


def _operand(value, context):
    return value._run(context) if isinstance(value, _ColumnExpression) else value


def _text(value):
    return value._text if isinstance(value, _ColumnExpression) else repr(value)


def _na_propagated(result, operands):
    """Comparison result set to NA wherever an expression operand is missing."""
    if not isinstance(result, pd.Series):
        return result
    missing = None
    for value in operands:
        if isinstance(value, pd.Series) and len(value) == len(result):
            flags = value.isna().to_numpy(dtype=bool)
            missing = flags if missing is None else missing | flags
    if missing is None or not missing.any():
        return result
    result = result.astype('boolean')
    result[missing] = pd.NA
    return result


_UFUNC_COMPARISONS = frozenset({'equal', 'not_equal', 'less', 'less_equal', 'greater', 'greater_equal'})


def _binary(symbol, function, *, reflected=False, comparison=False):
    def method(self, other):
        left, right = (other, self) if reflected else (self, other)

        def run(context):
            a, b = _operand(left, context), _operand(right, context)
            result = function(a, b)
            if comparison and context.na_aware:
                result = _na_propagated(result, [value for value, source in ((a, left), (b, right))
                                                 if isinstance(source, _ColumnExpression)])
            return result
        return _ColumnExpression(run, f'({_text(left)} {symbol} {_text(right)})')
    return method


def _unary(symbol, function):
    def method(self):
        return _ColumnExpression(lambda context: function(self._run(context)), f'{symbol}{self._text}')
    return method


class _ColumnExpression:
    """Deferred expression on table columns, built from ``col``.

    Operators, attribute access, indexing, method calls and numpy ufuncs are
    recorded and evaluated later on the table a verb passes in.
    """
    __slots__ = ('_run', '_text')
    __hash__ = None                 # ``==`` builds an expression
    __pandas_priority__ = 5000      # pandas defers to the reflected operators

    def __init__(self, run, text):
        self._run = run
        self._text = text

    def __repr__(self):
        return self._text

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)

        def run(context):
            target = self._run(context)
            if (name == 'isin' and context.na_aware and isinstance(target, pd.Series)
                    and not isinstance(target, _NASeries)):
                target = _NASeries(target)
            return getattr(target, name)
        return _ColumnExpression(run, f'{self._text}.{name}')

    def __getitem__(self, key):
        return _ColumnExpression(lambda context: self._run(context)[_operand(key, context)],
                                 f'{self._text}[{_text(key)}]')

    def __call__(self, *args, **kwargs):
        def run(context):
            return self._run(context)(*[_operand(a, context) for a in args],
                                      **{k: _operand(v, context) for k, v in kwargs.items()})
        shown = [_text(a) for a in args] + [f'{k}={_text(v)}' for k, v in kwargs.items()]
        return _ColumnExpression(run, f'{self._text}({", ".join(shown)})')

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != '__call__' or 'out' in kwargs:
            return NotImplemented
        comparison = ufunc.__name__ in _UFUNC_COMPARISONS

        def run(context):
            values = [_operand(x, context) for x in inputs]
            result = ufunc(*values, **kwargs)
            if comparison and context.na_aware:
                result = _na_propagated(result, [v for v, x in zip(values, inputs)
                                                 if isinstance(x, _ColumnExpression)])
            return result
        return _ColumnExpression(run, f'np.{ufunc.__name__}({", ".join(_text(x) for x in inputs)})')

    def __bool__(self):
        raise TypeError(f'{self._text}: a col expression has no truth value; combine conditions '
                        'with & | ~ (not and/or/not) and parenthesise comparisons')

    def __iter__(self):
        raise TypeError(f'{self._text}: a col expression is not iterable')

    def __contains__(self, item):
        raise TypeError(f'{self._text}: use .isin([...]) instead of `in`')

    __eq__ = _binary('==', operator.eq, comparison=True)
    __ne__ = _binary('!=', operator.ne, comparison=True)
    __lt__ = _binary('<', operator.lt, comparison=True)
    __le__ = _binary('<=', operator.le, comparison=True)
    __gt__ = _binary('>', operator.gt, comparison=True)
    __ge__ = _binary('>=', operator.ge, comparison=True)
    __add__ = _binary('+', operator.add)
    __radd__ = _binary('+', operator.add, reflected=True)
    __sub__ = _binary('-', operator.sub)
    __rsub__ = _binary('-', operator.sub, reflected=True)
    __mul__ = _binary('*', operator.mul)
    __rmul__ = _binary('*', operator.mul, reflected=True)
    __truediv__ = _binary('/', operator.truediv)
    __rtruediv__ = _binary('/', operator.truediv, reflected=True)
    __floordiv__ = _binary('//', operator.floordiv)
    __rfloordiv__ = _binary('//', operator.floordiv, reflected=True)
    __mod__ = _binary('%', operator.mod)
    __rmod__ = _binary('%', operator.mod, reflected=True)
    __pow__ = _binary('**', operator.pow)
    __rpow__ = _binary('**', operator.pow, reflected=True)
    __and__ = _binary('&', operator.and_)
    __rand__ = _binary('&', operator.and_, reflected=True)
    __or__ = _binary('|', operator.or_)
    __ror__ = _binary('|', operator.or_, reflected=True)
    __xor__ = _binary('^', operator.xor)
    __rxor__ = _binary('^', operator.xor, reflected=True)
    __invert__ = _unary('~', operator.invert)
    __neg__ = _unary('-', operator.neg)
    __pos__ = _unary('+', operator.pos)
    __abs__ = _unary('abs', abs)


def _column_expression(name):
    if not isinstance(name, str) or not name:
        raise TypeError(f'col takes one non-empty column name, not {type(name).__name__}')

    def run(context):
        frame = context.frame
        if name not in frame.columns:
            raise _UnknownColumn(_unknown(name, frame.columns, 'column'))
        values = frame[name]
        if isinstance(values, pd.DataFrame):
            raise ValueError(f'column {name!r} is duplicated')
        values = values.copy(deep=True)          # methods cannot write back into the table
        return _NASeries(values) if context.na_aware else values
    shown = f'col.{name}' if name.isidentifier() and not keyword.iskeyword(name) else f'col[{name!r}]'
    return _ColumnExpression(run, shown)


class _ColumnReference:
    """``col.name``, ``col('name')`` or ``col['name']``: a deferred column."""
    __slots__ = ()

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(f"{name}: use col({name!r}) for names starting with '_'")
        return _column_expression(name)

    def __getitem__(self, name):
        return _column_expression(name)

    def __call__(self, name):
        return _column_expression(name)

    def __repr__(self):
        return 'col'




def _literal(value):
    if isinstance(value, (_ColumnExpression, _ColumnReference, _Selector)):
        raise TypeError('lit() takes a plain value, not a column expression or selector')
    return _ColumnExpression(lambda context: value, f'lit({_text(value)})')


def _no_reference(value, what):
    if isinstance(value, _ColumnReference):
        raise TypeError(f'{what}: col needs a column, e.g. col.cell_type or col("pct.1")')


def _evaluate_expression(expression, frame, what, *, na_aware=False, whole=None):
    try:
        return expression._run(_Context(frame, na_aware, whole))
    except _UnknownColumn as exc:
        raise KeyError(f'{exc.args[0]} in {what}') from None


# --------------------------------------------------------------------------- #
# Expressions and conditions
# --------------------------------------------------------------------------- #
def _check_ambiguous(expression, env, what):
    local, global_, shadowed = env
    for name in dict.fromkeys(re.findall(r'@([A-Za-z_]\w*)', expression)):
        if name not in local and name in global_ and name in shadowed:
            raise NameError(
                f'{what} {expression!r}: ambiguous @{name}: it resolves only to the module '
                f'global {name!r}, while an enclosing function defines a local {name!r} that '
                f'is not visible here. Pass the value explicitly (e.g. as an argument) or '
                f'rename one of them.')


class _NASeries(pd.Series):
    """Series whose ``isin`` is NA where the value is missing.

    ``DataFrame.eval`` rewrites ``x == 'a'``/``x != 'a'`` (string or list
    operands) and ``in``/``not in`` into ``isin``; plain ``~isin`` would let
    missing values pass ``!=``. Results of other operations are plain Series.
    """

    @property
    def _constructor(self):
        return pd.Series

    @property
    def _constructor_expanddim(self):
        return pd.DataFrame

    def isin(self, values):
        result = pd.Series.isin(self, values)
        missing = self.isna().to_numpy()
        if missing.any():
            result = result.astype('boolean')
            result[missing] = pd.NA
        return result


def _na_resolvers(frame):
    try:
        columns = frame._get_cleaned_column_resolvers()
    except AttributeError:      # pragma: no cover - pandas internals moved
        columns = {name: frame[name] for name in frame.columns
                   if isinstance(name, str) and name.isidentifier()}
    return ({name: _NASeries(value) for name, value in columns.items()},)


def _evaluate(frame, expression, env, what, *, propagate_na=False):
    local, global_, _ = env
    _check_ambiguous(expression, env, what)
    extra = {'resolvers': _na_resolvers(frame)} if propagate_na else {}
    try:
        return frame.eval(expression, engine='python', local_dict=local, global_dict=global_, **extra)
    except UndefinedVariableError as exc:
        text = str(exc)
        found = re.search(r"'([^']+)'", text)
        name = found.group(1) if found else text
        if 'local variable' in text:
            raise NameError(f'{what} {expression!r}: @{name} is not defined in the calling scope') from exc
        raise KeyError(_unknown(name, frame.columns, 'column') + f' in {what} {expression!r}') from exc


def _is_boolish(values):
    return all(isinstance(x, (bool, np.bool_)) for x in values if not pd.isna(x))


def _as_mask(result, index, what):
    """Boolean ndarray aligned to ``index``; NA -> False."""
    n = len(index)
    if isinstance(result, (bool, np.bool_)):
        return np.full(n, bool(result))
    if isinstance(result, pd.DataFrame):
        raise TypeError(f'{what} must give one boolean value per row, not a DataFrame')
    if isinstance(result, pd.Series):
        if not result.index.equals(index):
            if not result.index.is_unique or len(result) != n or not result.index.isin(index).all():
                raise ValueError(f'{what} returned a Series whose index is not aligned with the rows')
            result = result.reindex(index)
        values = result
    else:
        values = pd.Series(np.asarray(result) if not isinstance(result, pd.api.extensions.ExtensionArray)
                           else result)
        if values.ndim != 1 or len(values) != n:
            raise ValueError(f'{what} must have length {n}')
    dtype = values.dtype
    if dtype == bool:
        return values.to_numpy(dtype=bool)
    if dtype != object and pd.api.types.is_bool_dtype(dtype):
        return values.to_numpy(dtype=bool, na_value=False)
    if dtype == object and _is_boolish(values):
        return np.array([False if pd.isna(x) else bool(x) for x in values], dtype=bool)
    raise TypeError(f'{what} must be boolean, got dtype {dtype}')


def _nullable_view(frame):
    """Columns as nullable dtypes so comparisons with a missing value give NA.

    Returns (view, guarded): ``guarded`` lists ordered categorical columns that
    contain NA, and datetime-like columns with NaT; they keep their dtype
    (level-order/time comparisons) and rows where a referenced one is missing
    are dropped after evaluation.
    """
    view = frame.copy(deep=False)
    guarded = []
    for i, name in enumerate(frame.columns):
        column = frame.iloc[:, i]
        dtype = column.dtype
        if isinstance(dtype, pd.CategoricalDtype):
            if not column.isna().any():
                continue
            if dtype.ordered:
                guarded.append(name)
                continue
            if pd.api.types.is_integer_dtype(dtype.categories.dtype):   # NA cannot be cast to int64
                converted = column.astype(object).convert_dtypes()        # nullable Int64
            else:
                converted = column.astype(dtype.categories.dtype).convert_dtypes(convert_integer=False)
        elif dtype == object or (pd.api.types.is_float_dtype(dtype)
                                 and not isinstance(dtype, pd.api.extensions.ExtensionDtype)):
            converted = column.convert_dtypes(convert_integer=False)
        elif pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_timedelta64_dtype(dtype):
            if column.isna().any():
                guarded.append(name)   # NaT != x is True in pandas
            continue
        else:
            continue
        view.isetitem(i, converted)
    return view, guarded


def _references(expression, name):
    if not isinstance(name, str):
        return False
    return (f'`{name}`' in expression
            or re.search(r'(?<![\w@.\'"])' + re.escape(name) + r'(?!\w)', expression) is not None)


def _condition(frame, condition, env, label='condition'):
    if isinstance(condition, str):
        if not condition.strip():
            raise ValueError(f'{label} cannot be an empty string')
        view, guarded = _nullable_view(frame)
        what = f'{label} {condition!r}'
        mask = _as_mask(_evaluate(view, condition, env, label, propagate_na=True), frame.index, what)
        for name in guarded:
            if _references(condition, name):
                mask &= frame[name].notna().to_numpy()
        return mask
    _no_reference(condition, label)
    if isinstance(condition, _ColumnExpression):
        view, _ = _nullable_view(frame)
        what = f'{label} {condition!r}'
        return _as_mask(_evaluate_expression(condition, view, what, na_aware=True), frame.index, what)
    if isinstance(condition, (pd.Series, np.ndarray, pd.api.extensions.ExtensionArray)):
        return _as_mask(condition, frame.index, f'{label} boolean vector')
    if callable(condition):
        result = condition(frame.copy(deep=True))
        what = f'{label} callable'
    else:
        raise TypeError(f'{label} must be a query string, boolean Series/array or callable, '
                        f'not {type(condition).__name__}')
    return _as_mask(result, frame.index, what)


def _conditions(frame, conditions, env):
    mask = np.ones(len(frame), dtype=bool)
    for condition in conditions:
        mask &= _condition(frame, condition, env)
    return mask


def _detached(frame):
    """Deep copy including Python objects in cells when column names allow it."""
    if frame.columns.is_unique and all(isinstance(c, str) and c for c in frame.columns):
        return _copy_metadata(frame)
    return frame.copy(deep=True)


def _mutate_value(candidate, value, env, what, whole=None):
    """One mutate value evaluated on ``candidate`` (the table or one group of it)."""
    if isinstance(value, str):
        return _evaluate(candidate, value, env, what)
    if isinstance(value, _ColumnExpression):
        return _evaluate_expression(value, candidate, what, whole=whole)
    if callable(value):
        return value(candidate.copy(deep=True))
    return value


def _grouped_value(candidate, value, env, what, rows_by_group):
    """Evaluate ``value`` per group and assemble one column in row order."""
    pieces = []
    for rows in rows_by_group:
        part = candidate.iloc[rows]
        result = _mutate_value(part, value, env, what, whole=candidate)
        if isinstance(result, pd.DataFrame):
            raise TypeError(f'{what} must produce one column, not a DataFrame')
        if isinstance(result, pd.Series):
            if not result.index.equals(part.index):
                raise ValueError(f'{what}: a grouped Series result must keep the group rows')
            result = result.reset_index(drop=True)
        elif pd.api.types.is_scalar(result) or result is None:
            result = pd.Series([result] * len(rows), dtype=object if result is None else None)
        else:
            array = result if isinstance(result, pd.api.extensions.ExtensionArray) else np.asarray(result)
            if getattr(array, 'ndim', 1) != 1 or len(array) != len(rows):
                raise ValueError(f'{what} must give a scalar or one value per row of each group')
            result = pd.Series(array)
        result.index = rows
        pieces.append(result)
    column = pd.concat(pieces) if len(pieces) > 1 else pieces[0]
    column = column.sort_index()
    column.index = candidate.index
    return column


def _own_values(values):
    """Copy of a 1-D column value detached from the caller (object cells deep-copied)."""
    if not (isinstance(values, np.ndarray) and values.dtype == object):
        return values.copy()
    result = np.empty(len(values), dtype=object)
    try:
        for i, value in enumerate(values):
            result[i] = copy.deepcopy(value)
    except Exception as exc:
        raise TypeError('cannot deepcopy object values') from exc
    return result


def _mutated(frame, columns, env, by=None):
    """Sequentially evaluated new columns on a detached frame.

    With ``by`` (grouping columns), each value is evaluated within each group
    (dplyr ``.by``); the row order and index are unchanged.
    """
    candidate = _detached(frame)
    n = len(candidate)
    rows_by_group = None
    if by is not None:
        by_columns = _group_columns(candidate, [by])
        if not by_columns:
            raise ValueError('by= needs at least one column')
        clashes = [name for name in columns if name in by_columns]
        if clashes:
            raise ValueError(f'mutate() cannot overwrite grouping columns: {clashes}')
        rows_by_group = _group_rows(candidate, by_columns) or None    # empty table: no groups
    for name, value in columns.items():
        what = f'mutate({name}=...)'
        if not name:
            raise ValueError('mutate() column names must be nonempty')
        _no_reference(value, what)
        if rows_by_group is None:
            value = _mutate_value(candidate, value, env, what)
        elif isinstance(value, (str, _ColumnExpression)) or callable(value):
            value = _grouped_value(candidate, value, env, what, rows_by_group)
        if isinstance(value, pd.DataFrame):
            raise TypeError(f'{what} must produce one column, not a DataFrame')
        if isinstance(value, pd.Series):
            if not value.index.equals(candidate.index):
                if (not value.index.is_unique or len(value) != n
                        or not value.index.isin(candidate.index).all()):
                    raise ValueError(f'{what}: Series index is not aligned with the cells')
                value = value.reindex(candidate.index)
            candidate[name] = _own_values(value.to_numpy() if not isinstance(value.dtype, pd.api.extensions.ExtensionDtype) else value.array)
        elif pd.api.types.is_scalar(value) or value is None:
            candidate[name] = value
        else:
            array = value if isinstance(value, (pd.api.extensions.ExtensionArray, pd.Index)) else np.asarray(value)
            if getattr(array, 'ndim', 1) != 1 or len(array) != n:
                raise ValueError(f'{what} must be a scalar or have length {n}')
            candidate[name] = _own_values(array.array if isinstance(array, pd.Index) else array)
    return candidate


# --------------------------------------------------------------------------- #
# Grouping engine (shared by count, group_by and summarise)
# --------------------------------------------------------------------------- #
def _categorical(series):
    if isinstance(series.dtype, pd.CategoricalDtype):
        return series.array
    try:
        return pd.Categorical(series)
    except TypeError:
        return pd.Categorical(series, categories=pd.unique(series.dropna()))


def _key_column(series, cat, codes):
    k = len(cat.categories)
    fill = np.where(codes == k, -1, codes)
    if isinstance(series.dtype, pd.CategoricalDtype):
        return pd.Series(pd.Categorical.from_codes(fill, dtype=series.dtype), name=series.name)
    values = pd.Series(pd.Categorical.from_codes(fill, categories=cat.categories), name=series.name)
    for dtype in (series.dtype, object):
        try:
            return values.astype(dtype)
        except (TypeError, ValueError):
            continue
    return values


def _expanded_groups(stacked, cats, categorical):
    """dplyr ``.drop = FALSE`` grouping (nested, column by column).

    Within each parent combination, a categorical column expands to all of its
    levels (plus NA only where NA is observed); a non-categorical column keeps
    only the values observed in that parent, and an empty parent gets one NA
    row. This matches ``dplyr::count(..., .drop = FALSE)``.
    """
    n, width = stacked.shape
    keys, members, total = [], [], [0]

    def expand(rows, j, prefix):
        if j == width:
            total[0] += 1
            if total[0] > _MAX_GROUP_PRODUCT:
                raise ValueError(f'drop_unused=False would create more than {_MAX_GROUP_PRODUCT} '
                                 'groups; keep drop_unused=True')
            keys.append(prefix)
            members.append(rows)
            return
        k = len(cats[j].categories)
        code = stacked[rows, j]
        if categorical[j]:
            values = list(range(k))
            if (code == k).any():
                values.append(k)
        else:
            values = np.unique(code).tolist() if len(rows) else [k]
        order = np.argsort(code, kind='stable')
        present, starts = np.unique(code[order], return_index=True)
        split = dict(zip(present.tolist(), np.split(rows[order], starts[1:])))
        for value in values:
            expand(split.get(value, rows[:0]), j + 1, prefix + (value,))

    expand(np.arange(n), 0, ())
    inverse = np.empty(n, dtype=np.intp)
    for g, rows in enumerate(members):
        inverse[rows] = g
    return np.asarray(keys, dtype=np.int64).reshape(-1, width), inverse


def _group_indices(codes):
    """First row per key and row-to-key indices in lexicographic key order."""
    # Stable sorting keeps the first representative. Compare one column at a
    # time so temporary storage is linear in rows even for wide composite keys.
    order = np.lexsort(codes[::-1])
    starts = np.zeros(len(order), dtype=bool)
    starts[:1] = True
    for code in codes:
        values = code[order]
        starts[1:] |= values[1:] != values[:-1]
    inverse = np.empty_like(order)
    inverse[order] = np.cumsum(starts) - 1
    return order[starts], inverse


def _groups(frame, columns, drop_unused):
    """Return (keys table, row -> group inverse, group sizes, code matrix)."""
    n = len(frame)
    if not columns:
        inverse = np.zeros(n, dtype=np.intp)
        return pd.DataFrame(index=pd.RangeIndex(1)), inverse, np.array([n]), np.zeros((1, 0), dtype=np.int64)
    cats, codes = [], []
    for name in columns:
        cat = _categorical(frame[name])
        code = np.asarray(cat.codes, dtype=np.int64)
        codes.append(np.where(code < 0, len(cat.categories), code))   # NA sorts last
        cats.append(cat)
    if drop_unused:
        first, inverse = _group_indices(codes)
        keys = np.column_stack([code[first] for code in codes])
    else:
        keys, inverse = _expanded_groups(np.stack(codes, axis=1), cats, [
            isinstance(frame[name].dtype, pd.CategoricalDtype) for name in columns])
    sizes = np.bincount(inverse, minlength=len(keys))
    table = pd.concat([_key_column(frame[name], cat, keys[:, j])
                       for j, (name, cat) in enumerate(zip(columns, cats))], axis=1)
    return table, inverse, sizes, keys


def _group_columns(frame, columns):
    return _resolve(frame.columns, columns, 'grouping column')


def _first_groups(frame, columns):
    """First position and dense row codes in order of group appearance."""
    if not columns:
        return np.arange(min(len(frame), 1)), np.zeros(len(frame), dtype=np.intp)
    first, inverse = _group_indices([_categorical(frame[c]).codes for c in columns])
    appearance = np.argsort(first)
    rank = np.empty_like(appearance)
    rank[appearance] = np.arange(len(first))
    return first[appearance], rank[inverse]


def _group_rows(frame, columns):
    """Row positions of each observed group, groups in order of first appearance."""
    first, codes = _first_groups(frame, columns)
    if not len(first):
        return []
    order = np.argsort(codes, kind='stable')
    return np.split(order, np.cumsum(np.bincount(codes))[:-1])


def _count(frame, columns, prop, sort, name, drop_unused):
    for flag, value in (('prop', prop), ('sort', sort), ('drop_unused', drop_unused)):
        if not isinstance(value, bool):
            raise TypeError(f'{flag} must be bool')
    if not isinstance(name, str) or not name:
        raise ValueError('name must be a nonempty string')
    columns = _group_columns(frame, columns)
    if name in columns:
        raise ValueError(f'count column name {name!r} collides with a grouping column; pass name=')
    if prop and ('prop' in columns or name == 'prop'):
        raise ValueError("'prop' collides with a grouping/count column")
    result, _, sizes, keys = _groups(frame, columns, drop_unused)
    result[name] = sizes.astype(np.int64, copy=False)
    if prop:
        if keys.shape[1] <= 1:
            denominator = np.full(len(sizes), sizes.sum(), dtype=float)
        else:
            # Both observed and expanded keys are contiguous within a parent.
            parent = np.zeros(len(keys), dtype=np.intp)
            parent[1:] = np.cumsum(np.any(keys[1:, :-1] != keys[:-1, :-1], axis=1))
            denominator = np.bincount(parent, weights=sizes)[parent]
        with np.errstate(invalid='ignore', divide='ignore'):
            result['prop'] = sizes / denominator
    if sort:
        result = result.sort_values(name, ascending=False, kind='stable')
    return result.reset_index(drop=True)


def _scalar(value, what):
    if isinstance(value, (pd.Series, pd.DataFrame, pd.Index, np.ndarray, list, tuple, dict, set)):
        if isinstance(value, np.ndarray) and value.ndim == 0:
            return value.item()
        raise ValueError(f'{what} must reduce each group to one value')
    return value


def _summarise(frame, columns, drop_unused, aggregations, env):
    if not aggregations:
        raise ValueError('summarise() needs at least one name=aggregation')
    table, inverse, sizes, _ = _groups(frame, columns, drop_unused)
    clashes = [k for k in aggregations if k in columns]
    if clashes:
        raise ValueError(f'summary names collide with grouping columns: {clashes}')
    specs = {}
    for out, spec in aggregations.items():
        _no_reference(spec, f'summarise({out}=...)')
        if isinstance(spec, tuple):
            if (len(spec) != 2 or not isinstance(spec[0], str)
                    or isinstance(spec[1], (_ColumnExpression, _ColumnReference))
                    or not (isinstance(spec[1], str) or callable(spec[1]))):
                raise TypeError(f'{out}=: tuple aggregations are (column, function name or callable)')
            if spec[0] not in frame.columns:
                raise KeyError(_unknown(spec[0], frame.columns, 'column'))
        elif not (isinstance(spec, str) or callable(spec)):
            raise TypeError(f'{out}=: use a (column, function) tuple, callable, expression string or col expression')
        specs[out] = spec
    order = np.argsort(inverse, kind='stable')
    ends = np.cumsum(sizes)
    values = {out: [] for out in specs}
    for g in range(len(sizes)):
        sub = frame.iloc[order[ends[g] - sizes[g]:ends[g]]]
        for out, spec in specs.items():
            what = f'summarise({out}=...)'
            if isinstance(spec, tuple):
                value = sub[spec[0]].agg(spec[1])
            elif isinstance(spec, str):
                value = _evaluate(sub, spec, env, what)
            elif isinstance(spec, _ColumnExpression):
                value = _evaluate_expression(spec, sub, what, whole=frame)
            else:
                value = spec(sub.copy(deep=True))
            values[out].append(_scalar(value, what))
    result = table.copy()
    for out, column in values.items():
        result[out] = pd.Series(column, index=result.index, dtype=None if column else float)
    return result.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Row order (arrange / desc)
# --------------------------------------------------------------------------- #
class _Descending:
    """Sort key wrapped by ``desc``."""
    __slots__ = ('key',)

    def __init__(self, key):
        self.key = key

    def __repr__(self):
        return f'desc({self.key!r})'


def _check_sort_key(key):
    _no_reference(key, 'arrange()')
    if isinstance(key, _Descending):
        return
    if isinstance(key, str):
        if not key:
            raise ValueError('arrange() column names must be nonempty')
        return
    if not isinstance(key, _ColumnExpression):
        raise TypeError('arrange() keys must be column names, col expressions or desc(...), '
                        f'not {type(key).__name__}')


def _sort_values(frame, key, what):
    n = len(frame)
    if isinstance(key, str):
        if key not in frame.columns:
            raise KeyError(_unknown(key, frame.columns, 'column'))
        values = frame[key]
        if isinstance(values, pd.DataFrame):
            raise ValueError(f'column {key!r} is duplicated')
        return values
    values = _evaluate_expression(key, frame, what)
    if isinstance(values, pd.DataFrame):
        raise TypeError(f'{what} must give one value per row, not a DataFrame')
    if isinstance(values, pd.Series):
        if not values.index.equals(frame.index):
            if (not values.index.is_unique or len(values) != n
                    or not values.index.isin(frame.index).all()):
                raise ValueError(f'{what}: Series index is not aligned with the rows')
            values = values.reindex(frame.index)
        return values
    if pd.api.types.is_scalar(values) or values is None:
        return pd.Series([values] * n, index=frame.index, dtype=object if values is None else None)
    values = pd.Series(values if isinstance(values, pd.api.extensions.ExtensionArray)
                       else np.asarray(values))
    if values.ndim != 1 or len(values) != n:
        raise ValueError(f'{what} must have length {n}')
    return values


def _sort_codes(values, descending, what, na_position='last'):
    """Integer ranks in sort order; missing values (NA/NaN/NaT) rank last or first."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        # Level order for ordered and unordered categoricals (R factor levels).
        codes = values.cat.codes.to_numpy(dtype=np.int64)
        n_levels = len(values.cat.categories)
    else:
        if values.dtype == object and pd.api.types.infer_dtype(values, skipna=True) in ('mixed', 'mixed-integer'):
            raise TypeError(f'{what}: column mixes value types that have no common order')
        try:
            codes, uniques = pd.factorize(values, sort=True)
        except TypeError as exc:
            raise TypeError(f'{what}: values cannot be ordered ({exc})') from None
        codes = np.asarray(codes, dtype=np.int64)
        n_levels = len(uniques)
    missing = codes < 0
    if descending:
        codes = n_levels - 1 - codes
    codes[missing] = n_levels if na_position == 'last' else -1
    return codes


def _check_na_position(na_position):
    if na_position not in ('last', 'first'):
        raise ValueError(f"na_position must be 'last' or 'first', not {na_position!r}")


def _arrange_order(frame, keys, na_position='last'):
    """Stable row order by the keys (dplyr ``arrange``)."""
    _check_na_position(na_position)
    ranks = []
    for key in _flatten(keys):
        _check_sort_key(key)
        descending = isinstance(key, _Descending)
        inner = key.key if descending else key
        what = f'arrange({key!r})'
        ranks.append(_sort_codes(_sort_values(frame, inner, what), descending, what, na_position))
    if not ranks:
        return np.arange(len(frame))
    return np.lexsort(ranks[::-1])     # last lexsort key is the primary one; lexsort is stable


# --------------------------------------------------------------------------- #
# Value functions (case_when, recode, coalesce, str_c, n)
# --------------------------------------------------------------------------- #
_ARRAYS = (pd.Series, np.ndarray, pd.api.extensions.ExtensionArray, pd.Index)
_NUMBER_INFERRED = frozenset({'integer', 'floating', 'mixed-integer-float', 'decimal'})


def _is_missing_scalar(value):
    return value is None or (pd.api.types.is_scalar(value) and bool(pd.isna(value)))


def _check_value(value, what):
    """A value argument: scalar, None, col expression or one-column array."""
    _no_reference(value, what)
    if isinstance(value, (_ColumnExpression, *_ARRAYS)) or pd.api.types.is_scalar(value) or value is None:
        if isinstance(value, np.ndarray) and value.ndim != 1:
            raise ValueError(f'{what} must be one-dimensional')
        return value
    raise TypeError(f'{what} must be a scalar, a col expression or one value per row, '
                    f'not {type(value).__name__}')


def _aligned(value, index, what):
    """``value`` as a Series on ``index`` (scalars are broadcast)."""
    n = len(index)
    if isinstance(value, pd.Series):
        if not value.index.equals(index):
            if not value.index.is_unique or len(value) != n or not value.index.isin(index).all():
                raise ValueError(f'{what}: Series index is not aligned with the rows')
            value = value.reindex(index)
        return pd.Series(value.array, index=index)
    if pd.api.types.is_scalar(value) or value is None:
        return pd.Series([value] * n, index=index, dtype=object if _is_missing_scalar(value) else None)
    array = value.array if isinstance(value, pd.Index) else value
    if not isinstance(array, pd.api.extensions.ExtensionArray):
        array = np.asarray(array)
    if getattr(array, 'ndim', 1) != 1 or len(array) != n:
        raise ValueError(f'{what} must be a scalar or have length {n}')
    return pd.Series(array, index=index)


def _kind(values):
    """Value family of a Series or scalar: string/number/bool/datetime/timedelta/other; None if all missing."""
    if not isinstance(values, pd.Series):
        if _is_missing_scalar(values):
            return None
        if isinstance(values, str):
            return 'string'
        if isinstance(values, (bool, np.bool_)):
            return 'bool'
        if isinstance(values, (int, float, np.number)):
            return 'number'
        if isinstance(values, (pd.Timestamp, np.datetime64)) or hasattr(values, 'tzinfo') and hasattr(values, 'year'):
            return 'datetime'
        if isinstance(values, (pd.Timedelta, np.timedelta64)):
            return 'timedelta'
        return 'other'
    dtype = values.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        categories = pd.Series(dtype.categories)
        return _kind(categories) if len(categories) else None
    if pd.api.types.is_bool_dtype(dtype) and dtype != object:
        return 'bool'
    if pd.api.types.is_numeric_dtype(dtype) and dtype != object:
        return 'number'
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return 'datetime'
    if pd.api.types.is_timedelta64_dtype(dtype):
        return 'timedelta'
    if pd.api.types.is_string_dtype(dtype) and dtype != object:
        return 'string'
    inferred = pd.api.types.infer_dtype(values, skipna=True)
    if inferred == 'empty':
        return None
    if inferred == 'string':
        return 'string'
    if inferred == 'boolean':
        return 'bool'
    if inferred in _NUMBER_INFERRED:
        return 'number'
    if inferred in ('datetime', 'datetime64', 'date'):
        return 'datetime'
    if inferred in ('timedelta', 'timedelta64'):
        return 'timedelta'
    return 'other'


def _common_kind(labelled, what):
    """Shared value family of (label, value) pairs; mixing families is an error."""
    kinds = {}
    for label, value in labelled:
        kind = _kind(value)
        if kind is not None:
            kinds.setdefault(kind, label)
    if len(kinds) > 1:
        shown = ', '.join(f'{label} is {kind}' for kind, label in kinds.items())
        raise TypeError(f'{what}: values have incompatible types ({shown}); convert them explicitly')
    return next(iter(kinds), None)


def _levels_of(series):
    return list(series.cat.categories) if isinstance(series.dtype, pd.CategoricalDtype) else None


def _is_literal(raw):
    return not isinstance(raw, (_ColumnExpression, *_ARRAYS))


def _combine(pieces, raws, chosen, index, kind, literal_levels):
    """Row-wise pick ``pieces[chosen[i]][i]`` (-1 = missing) with one result dtype.

    ``raws`` are the arguments the pieces came from. A string result is
    categorical when a piece is categorical, or when ``literal_levels`` and a
    literal string is given; levels are, in argument order, the literal, the
    piece's levels, or the values the piece contributes.
    """
    out = np.empty(len(index), dtype=object)
    out[:] = None
    for i, piece in enumerate(pieces):
        rows = chosen == i
        if rows.any():
            out[rows] = piece.to_numpy(dtype=object)[rows]
    out[pd.isna(out)] = None
    real = [i for i, raw in enumerate(raws) if not (_is_literal(raw) and _is_missing_scalar(raw))]
    dtypes = [pieces[i].dtype for i in real]
    result = pd.Series(out, index=index, dtype=object)
    if kind == 'string':
        categorical = [isinstance(p.dtype, pd.CategoricalDtype) for p in pieces]
        string_literal = literal_levels and any(_is_literal(r) and isinstance(r, str) for r in raws)
        if not (any(categorical) or string_literal):
            return result
        if dtypes and all(isinstance(d, pd.CategoricalDtype) and d == dtypes[0] for d in dtypes):
            return pd.Series(pd.Categorical(out, dtype=dtypes[0]), index=index)
        levels = []
        for i, (piece, raw) in enumerate(zip(pieces, raws)):
            if _is_literal(raw):
                if not _is_missing_scalar(raw):
                    levels.append(raw)
            elif categorical[i]:
                levels.extend(piece.cat.categories)
            else:
                levels.extend(piece[(chosen == i) & piece.notna().to_numpy()].tolist())
        return pd.Series(pd.Categorical(out, categories=list(dict.fromkeys(levels))), index=index)
    if kind is None:
        return result
    if kind == 'bool':
        return result.astype('boolean') if result.isna().any() else result.astype(bool)
    extension = [d for d in dtypes if isinstance(d, pd.api.extensions.ExtensionDtype)]
    if kind == 'number' and extension and len(extension) == len(dtypes) and all(d == extension[0] for d in extension):
        try:
            return result.astype(extension[0])
        except (TypeError, ValueError):
            pass
    return result.infer_objects()


def _expression_text(name, args, kwargs=()):
    shown = [_text(a) for a in args] + [f'{k}={_text(v)}' for k, v in kwargs]
    return f'{name}({", ".join(shown)})'


def _case_when(cases, default, env):
    """``verbs.case_when``; ``env`` resolves ``@name`` in query-string conditions."""
    if not cases:
        raise ValueError('case_when() needs at least one (condition, value) case')
    checked = []
    for i, case in enumerate(cases, start=1):
        if not isinstance(case, tuple) or len(case) != 2:
            raise TypeError(f'case_when() case {i} must be a (condition, value) tuple, '
                            "e.g. (tv.col.score > 5, 'high')")
        condition, value = case
        label = f'case_when() case {i} condition'
        _no_reference(condition, label)
        if isinstance(condition, str) and not condition.strip():
            raise ValueError(f'{label} cannot be an empty string')
        if not (isinstance(condition, (str, _ColumnExpression, *_ARRAYS)) or callable(condition)):
            raise TypeError(f'{label} must be a query string, col expression, boolean vector or callable, '
                            f'not {type(condition).__name__}')
        checked.append((condition, _check_value(value, f'case_when() case {i} value')))
    default = _check_value(default, 'case_when() default')

    def run(context):
        frame = context.frame
        n = len(frame)
        chosen = np.full(n, len(checked), dtype=np.intp)
        open_rows = np.ones(n, dtype=bool)
        for i, (condition, _) in enumerate(checked, start=1):
            mask = _condition(frame, condition, env, f'case_when() case {i} condition')
            chosen[mask & open_rows] = i - 1
            open_rows &= ~mask
        raws = [v for _, v in checked] + [default]
        labels = [f'case {i} value' for i in range(1, len(checked) + 1)] + ['default']
        pieces = [_aligned(_operand(raw, context), frame.index, f'case_when() {label}')
                  for raw, label in zip(raws, labels)]
        kind = _common_kind([(label, raw if _is_literal(raw) else piece)
                             for label, raw, piece in zip(labels, raws, pieces)], 'case_when()')
        return _combine(pieces, raws, chosen, frame.index, kind, True)

    shown = [f'({_text(c) if not isinstance(c, str) else repr(c)}, {_text(v)})' for c, v in checked]
    if default is not None:
        shown.append(f'default={_text(default)}')
    return _ColumnExpression(run, f'case_when({", ".join(shown)})')


def _coalesce(values):
    """``verbs.coalesce``."""
    if not values:
        raise ValueError('coalesce() needs at least one value')
    checked = [_check_value(v, f'coalesce() value {i}') for i, v in enumerate(values, start=1)]

    def run(context):
        index = context.frame.index
        pieces = [_aligned(_operand(v, context), index, f'coalesce() value {i}')
                  for i, v in enumerate(checked, start=1)]
        kind = _common_kind([(f'value {i}', v if _is_literal(v) else p)
                             for i, (v, p) in enumerate(zip(checked, pieces), start=1)], 'coalesce()')
        chosen = np.full(len(index), -1, dtype=np.intp)
        for i in reversed(range(len(pieces))):
            chosen[pieces[i].notna().to_numpy()] = i
        return _combine(pieces, checked, chosen, index, kind, False)
    return _ColumnExpression(run, _expression_text('coalesce', checked))


def _as_text(series):
    values = series.astype(object) if isinstance(series.dtype, pd.CategoricalDtype) else series
    return [None if _is_missing_scalar(x) else x if isinstance(x, str) else str(x) for x in values]


def _str_c(values, sep):
    """``verbs.str_c``."""
    if not values:
        raise ValueError('str_c() needs at least one value')
    if not isinstance(sep, str):
        raise TypeError('sep must be a string')
    checked = [_check_value(v, f'str_c() value {i}') for i, v in enumerate(values, start=1)]

    def run(context):
        index = context.frame.index
        parts = [_as_text(_aligned(_operand(v, context), index, f'str_c() value {i}'))
                 for i, v in enumerate(checked, start=1)]
        joined = [None if any(p is None for p in row) else sep.join(row) for row in zip(*parts)]
        return pd.Series(joined, index=index, dtype=object)
    return _ColumnExpression(run, _expression_text('str_c', checked, [('sep', sep)] if sep else []))


def _row_match(kind, x, patterns, ignore_case):
    """``verbs.row_contains`` etc.: per-row text test with the column-selector rules."""
    name = 'row_' + kind
    # Same pattern validation and matching rules as the column selectors.
    selector = _Selector(kind, patterns, ignore_case, _label=name)
    checked = _check_value(x, f'{name}() x')

    def run(context):
        index = context.frame.index
        texts = _as_text(_aligned(_operand(checked, context), index, f'{name}() x'))
        hits = [pd.NA if text is None else
                any(selector._hit(text, i) for i in range(len(selector.patterns)))
                for text in texts]
        return pd.Series(hits, index=index, dtype='boolean')
    options = [] if ignore_case else [('ignore_case', False)]
    return _ColumnExpression(run, _expression_text(name, [checked, *selector.patterns], options))


def _recode(x, mapping, unmatched, check_keys):
    """``verbs.recode``."""
    if not isinstance(x, _ColumnExpression):
        _no_reference(x, 'recode()')
        raise TypeError('recode() takes a col expression, e.g. tv.recode(tv.col.cluster, {"0": "T"})')
    if not isinstance(mapping, dict) or not mapping:
        raise TypeError('recode() mapping must be a nonempty dict {old: new}')
    for key, value in mapping.items():
        if _is_missing_scalar(key):
            raise ValueError('recode() cannot map missing values; use coalesce() to fill them')
        if not (pd.api.types.is_scalar(value) or value is None):
            raise TypeError(f'recode() mapping value for {key!r} must be a scalar or None')
    if unmatched not in ('keep', 'na', 'error'):
        raise ValueError(f"unmatched must be 'keep', 'na' or 'error', not {unmatched!r}")
    if not isinstance(check_keys, bool):
        raise TypeError('check_keys must be bool')
    keys = list(mapping)
    text = _expression_text('recode', [x, mapping], [('unmatched', unmatched)] if unmatched != 'keep' else [])

    def present(values):
        pool = values.cat.categories if isinstance(values.dtype, pd.CategoricalDtype) else values.dropna()
        try:
            return set(pd.unique(pool))
        except TypeError:
            raise TypeError(f'{text}: column values must be hashable') from None

    def run(context):
        values = x._run(context)
        if not isinstance(values, pd.Series):
            raise TypeError(f'{text}: {x!r} must give a column, not {type(values).__name__}')
        values = pd.Series(values.array, index=values.index)
        if check_keys:
            pool = values if context.whole is context.frame else x._run(_Context(context.whole, context.na_aware))
            seen = present(pd.Series(pool.array))
            missing = [k for k in keys if k not in seen]
            if missing:
                message = f'{text}: keys not found in {x!r}: {missing}'
                strings = [str(v) for v in seen if isinstance(v, str)]
                hints = [h for k in missing if isinstance(k, str)
                         for h in difflib.get_close_matches(k, strings, n=1, cutoff=0.6)]
                if hints:
                    message += '; did you mean ' + ', '.join(repr(h) for h in dict.fromkeys(hints)) + '?'
                raise KeyError(message + '; pass check_keys=False to allow them')
        observed = values.dropna()
        unknown = observed[~observed.isin(keys)] if unmatched == 'error' else observed[:0]
        if len(unknown):
            shown = list(dict.fromkeys(unknown.tolist()))
            raise ValueError(f"{text}: values without a mapping (unmatched='error'): {shown[:5]}"
                             + (' ...' if len(shown) > 5 else ''))
        if isinstance(values.dtype, pd.CategoricalDtype):
            old = list(values.cat.categories)
            labels = [mapping[c] if c in mapping else (c if unmatched == 'keep' else None) for c in old]
            labels = [None if _is_missing_scalar(v) else v for v in labels]
            _common_kind([(repr(v), v) for v in labels], text)
            levels = list(dict.fromkeys(v for v in labels if v is not None))
            position = {v: i for i, v in enumerate(levels)}
            table = np.array([position[v] if v is not None else -1 for v in labels] + [-1], dtype=np.int64)
            codes = values.cat.codes.to_numpy(dtype=np.int64)
            result = pd.Categorical.from_codes(table[codes], categories=levels, ordered=values.cat.ordered)
            return pd.Series(result, index=values.index)
        matched = values.isin(keys).to_numpy()
        out = values.to_numpy(dtype=object).copy()
        lookup = values[matched].map(mapping).to_numpy(dtype=object)
        out[matched] = lookup
        if unmatched == 'na':
            out[~matched] = None
        out[pd.isna(out)] = None
        result = pd.Series(out, index=values.index, dtype=object)
        kind = _common_kind([('result', result)], text)
        if kind == 'string' or kind is None:
            return result
        if kind == 'number' and isinstance(values.dtype, pd.api.extensions.ExtensionDtype) \
                and _kind(values) == 'number':
            try:
                return result.astype(values.dtype)
            except (TypeError, ValueError):
                pass
        if kind == 'bool':
            return result.astype('boolean') if result.isna().any() else result.astype(bool)
        return result.infer_objects()
    return _ColumnExpression(run, text)


def _n():
    """``verbs.n``."""
    return _ColumnExpression(lambda context: len(context.frame), 'n()')


# --------------------------------------------------------------------------- #
# Table verbs on DataFrames (slice, distinct, rename, join)
# --------------------------------------------------------------------------- #
def _by_columns(frame, by, what):
    if by is None:
        return []
    columns = _group_columns(frame, [by])
    if not columns:
        raise ValueError(f'{what}: by= names no columns')
    return columns


def _slice_count(size, n, prop, replace):
    count = n if prop is None else int(np.floor(prop * size + 1e-12))
    return count if replace else min(count, size)


def _check_slice_size(n, prop, what, replace=False):
    if n is not None and prop is not None:
        raise ValueError(f'{what}: pass n= or prop=, not both')
    if prop is None:
        n = 1 if n is None else n
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
            raise ValueError(f'{what}: n must be a nonnegative integer')
        return int(n), None
    if isinstance(prop, bool) or not isinstance(prop, (int, float, np.number)) or not np.isfinite(prop) \
            or prop < 0 or (prop > 1 and not replace):
        limit = 'a nonnegative number' if replace else 'between 0 and 1'
        raise ValueError(f'{what}: prop must be {limit}')
    return None, float(prop)


def _slice_head_positions(frame, n, prop, by, order_by, na_position='last'):
    """Row positions of the first n (or prop) rows per group, groups in first-appearance order."""
    n, prop = _check_slice_size(n, prop, 'slice_head()')
    columns = _by_columns(frame, by, 'slice_head()')
    keys = [] if order_by is None else (list(order_by) if isinstance(order_by, list) else [order_by])
    order = _arrange_order(frame, keys, na_position)
    groups = _group_rows(frame, columns) if columns else [np.arange(len(frame))]
    rank = np.empty(len(frame), dtype=np.intp)
    rank[order] = np.arange(len(frame))
    picked = []
    for rows in groups:
        rows = rows[np.argsort(rank[rows], kind='stable')]
        picked.append(rows[:_slice_count(len(rows), n, prop, False)])
    return np.concatenate(picked) if picked else np.arange(0)


def _slice_sample_positions(frame, n, prop, by, replace, random_seed):
    if not isinstance(replace, bool):
        raise TypeError('replace must be bool')
    if isinstance(random_seed, bool) or not isinstance(random_seed, (int, np.integer)) or random_seed < 0:
        raise ValueError('random_seed must be a nonnegative integer')
    n, prop = _check_slice_size(n, prop, 'slice_sample()', replace)
    columns = _by_columns(frame, by, 'slice_sample()')
    groups = _group_rows(frame, columns) if columns else [np.arange(len(frame))]
    rng = np.random.default_rng(int(random_seed))
    picked = []
    for rows in groups:
        size = _slice_count(len(rows), n, prop, replace)
        if size and not len(rows):
            continue
        picked.append(rng.choice(rows, size=size, replace=replace))
    return np.concatenate(picked).astype(np.intp) if picked else np.arange(0)


def _distinct_mask(frame, columns, keep):
    if keep not in ('first', 'last', False):
        raise ValueError("keep must be 'first', 'last' or False")
    names = _resolve(frame.columns, columns, 'column') if columns else list(frame.columns)
    if not names:
        raise ValueError('distinct() needs at least one column')
    try:
        return ~frame.duplicated(names, keep=keep).to_numpy()
    except TypeError:
        raise TypeError('distinct(): column values must be hashable (no lists or dicts)') from None


def _renamed_columns(columns, mapping):
    """New column list for {old: new}; validates names and uniqueness."""
    if not isinstance(mapping, dict) or not mapping:
        raise TypeError("rename() takes mapping={'old': 'new'}")
    for old, new in mapping.items():
        if not isinstance(old, str) or not isinstance(new, str) or not old or not new:
            raise TypeError('rename() mapping must map nonempty column names to nonempty names')
        if old not in columns:
            raise KeyError(_unknown(old, columns, 'column'))
    names = [mapping.get(c, c) for c in columns]
    duplicated = sorted({c for c in names if names.count(c) > 1})
    if duplicated:
        raise ValueError(f'rename() would create duplicate columns: {duplicated}')
    return names


_JOINS = ('left', 'inner', 'full', 'semi', 'anti')
_RELATIONSHIPS = ('many-to-one', 'one-to-one', 'one-to-many', 'many-to-many')


def _join_keys(by, x, y):
    if isinstance(by, str):
        pairs = [(by, by)]
    elif isinstance(by, dict):
        pairs = list(by.items())
    elif isinstance(by, (list, tuple)):
        pairs = [(k, k) for k in by]
    else:
        raise TypeError("by must be a column name, a list of names or {'x_column': 'y_column'}")
    if not pairs:
        raise ValueError('join() needs at least one key column')
    for left, right in pairs:
        if not isinstance(left, str) or not isinstance(right, str) or not left or not right:
            raise TypeError('join() key columns must be nonempty names')
        if left not in x.columns:
            raise KeyError(_unknown(left, x.columns, 'column') + ' in x')
        if right not in y.columns:
            raise KeyError(_unknown(right, y.columns, 'column') + ' in y')
    if len({p[0] for p in pairs}) != len(pairs) or len({p[1] for p in pairs}) != len(pairs):
        raise ValueError('join() key columns must be distinct')
    return pairs


def _key_codes(x, y, pairs):
    """Joint integer key per row of x and y; -1 where any key part is missing."""
    parts = []
    for left, right in pairs:
        a, b = x[left], y[right]
        kind_a, kind_b = _kind(a), _kind(b)
        if kind_a is not None and kind_b is not None and kind_a != kind_b:
            raise TypeError(f'join() key {left!r}: x is {kind_a} ({a.dtype}) but y {right!r} is '
                            f'{kind_b} ({b.dtype}); convert one side explicitly')
        values = pd.concat([pd.Series(a.astype(object).array), pd.Series(b.astype(object).array)],
                           ignore_index=True)
        codes, _ = pd.factorize(values, use_na_sentinel=True)
        parts.append(codes)
    if len(parts) == 1:
        joint = parts[0]
    else:
        _, joint = _group_indices(parts)
        for codes in parts:
            joint[codes < 0] = -1
    return joint[:len(x)], joint[len(x):]


def _duplicated_keys(frame, columns, codes):
    seen = pd.Series(codes)
    dup = seen.duplicated(keep=False).to_numpy() & (codes >= 0)
    rows = frame.loc[dup, columns].drop_duplicates()
    return [tuple(r) if len(r) > 1 else r[0] for r in rows.itertuples(index=False)][:5]


def _take(series, positions):
    """Values at ``positions``; -1 gives NA (extension dtypes such as category are kept)."""
    values = series.array
    if isinstance(values, pd.arrays.NumpyExtensionArray):
        values = values.to_numpy()
    return pd.Series(pd.api.extensions.take(values, np.asarray(positions, dtype=np.intp),
                                            allow_fill=True))


def _join_frames(x, y, by, how, relationship, suffix):
    if not isinstance(y, pd.DataFrame):
        raise TypeError(f'join() y must be a pandas DataFrame, not {type(y).__name__}')
    if how not in _JOINS:
        raise ValueError(f'how must be one of {list(_JOINS)}, not {how!r}')
    if relationship not in _RELATIONSHIPS:
        raise ValueError(f'relationship must be one of {list(_RELATIONSHIPS)}, not {relationship!r}')
    for name, frame in (('x', x), ('y', y)):
        if not frame.columns.is_unique:
            raise ValueError(f'join() {name} has duplicated column names')
    pairs = _join_keys(by, x, y)
    left_keys, right_keys = [p[0] for p in pairs], [p[1] for p in pairs]
    xcode, ycode = _key_codes(x, y, pairs)
    if how not in ('semi', 'anti'):
        if relationship in ('many-to-one', 'one-to-one'):
            dup = _duplicated_keys(y, right_keys, ycode)
            if dup:
                raise ValueError(f"join(relationship={relationship!r}): y has duplicated keys {dup}; "
                                 "each x row may match at most one y row. Fix y or pass "
                                 "relationship='many-to-many'")
        if relationship in ('one-to-many', 'one-to-one'):
            dup = _duplicated_keys(x, left_keys, xcode)
            if dup:
                raise ValueError(f'join(relationship={relationship!r}): x has duplicated keys {dup}')
    order = np.argsort(ycode, kind='stable')
    ysorted = ycode[order]
    lo = np.searchsorted(ysorted, xcode, 'left')
    hi = np.searchsorted(ysorted, xcode, 'right')
    count = np.where(xcode >= 0, hi - lo, 0)
    if how == 'semi':
        return _detached(x.iloc[np.flatnonzero(count > 0)])
    if how == 'anti':
        return _detached(x.iloc[np.flatnonzero(count == 0)])
    others = [c for c in y.columns if c not in right_keys]
    clashes = [c for c in others if c in x.columns]
    xnames, ynames = list(x.columns), others
    if clashes:
        if suffix is None:
            raise ValueError(f'join(): x and y both have columns {clashes}; drop or rename one side, '
                             "or pass suffix=('_x', '_y')")
        if (not isinstance(suffix, tuple) or len(suffix) != 2 or not all(isinstance(s, str) for s in suffix)
                or suffix[0] == suffix[1]):
            raise TypeError("suffix must be a tuple of two different strings, e.g. ('_x', '_y')")
        xnames = [c + suffix[0] if c in clashes else c for c in x.columns]
        ynames = [c + suffix[1] if c in clashes else c for c in others]
        names = xnames + ynames
        duplicated = sorted({c for c in names if names.count(c) > 1})
        if duplicated:
            raise ValueError(f'join(): suffix creates duplicate columns {duplicated}')
    elif suffix is not None and not (isinstance(suffix, tuple) and len(suffix) == 2):
        raise TypeError("suffix must be a tuple of two different strings, e.g. ('_x', '_y')")
    reps = count if how == 'inner' else np.maximum(count, 1)
    xtake = np.repeat(np.arange(len(x)), reps)
    starts = np.repeat(lo, reps)
    within = np.arange(int(reps.sum())) - np.repeat(np.cumsum(reps) - reps, reps)
    has = np.repeat(count > 0, reps)
    ytake = np.where(has, order[np.clip(starts + within, 0, max(len(order) - 1, 0))] if len(order) else -1, -1)
    if how == 'full':
        matched = np.zeros(len(y), dtype=bool)
        matched[ytake[ytake >= 0]] = True
        extra = np.flatnonzero(~matched)
        xtake = np.concatenate([xtake, np.full(len(extra), -1)])
        ytake = np.concatenate([ytake, extra])
    columns = {}
    for name, new in zip(x.columns, xnames):
        columns[new] = _take(x[name], xtake)
    if how == 'full' and (xtake < 0).any():
        fill = xtake < 0
        for left, right in pairs:
            key = columns[left]
            extra = _take(y[right], ytake)
            if isinstance(key.dtype, pd.CategoricalDtype) or isinstance(extra.dtype, pd.CategoricalDtype):
                values = key.astype(object).where(~fill, extra.astype(object))
                levels = list(dict.fromkeys([*(_levels_of(key) or key.dropna().tolist()),
                                             *(_levels_of(extra) or []), *values.dropna().tolist()]))
                columns[left] = pd.Series(pd.Categorical(values, categories=levels))
            else:
                columns[left] = key.astype(object).where(~fill, extra.astype(object)).infer_objects()
    for name, new in zip(others, ynames):
        columns[new] = _take(y[name], ytake)
    result = pd.DataFrame(columns)
    if how != 'full':
        result.index = x.index[xtake]
    return _detached(result)


# --------------------------------------------------------------------------- #
# Reshaping (bind_rows, pivot_longer, pivot_wider)
# --------------------------------------------------------------------------- #
def _check_name(name, what):
    if not isinstance(name, str) or not name:
        raise TypeError(f'{what} must be a nonempty string')
    return name


def _nullable(series):
    """``series`` in a dtype that can hold NA: NumPy int -> Int*, bool -> boolean."""
    dtype = series.dtype
    if isinstance(dtype, np.dtype) and (pd.api.types.is_integer_dtype(dtype) or dtype == bool):
        return pd.Series(pd.array(series.to_numpy()), index=series.index, name=series.name)
    return series


def _all_missing(n, like):
    """``n`` missing values in the dtype of ``like`` (made nullable first)."""
    return pd.Series(pd.array([None] * n, dtype=_nullable(like.iloc[:0]).dtype))


def _stack(pieces, sizes, labels, what):
    """Pieces stacked vertically into one Series (``None``: the piece is all missing).

    Value families must agree (strings, numbers, booleans, ...). Categorical
    pieces keep their levels: equal dtypes stay as they are, otherwise the
    levels are united in order (ordered categoricals must have equal levels).
    Integer and boolean columns become nullable when missing values are added.
    """
    present = [(label, piece) for label, piece in zip(labels, pieces) if piece is not None]
    kind = _common_kind(present, what)
    dtypes = [piece.dtype for _, piece in present]
    categorical = [isinstance(d, pd.CategoricalDtype) for d in dtypes]
    if any(categorical):
        if all(categorical) and all(d == dtypes[0] for d in dtypes) and len(present) == len(pieces):
            return pd.Series(pd.concat([p for _, p in present], ignore_index=True).array)
        ordered = [d for d in dtypes if isinstance(d, pd.CategoricalDtype) and d.ordered]
        if ordered and not all(isinstance(d, pd.CategoricalDtype) and d == ordered[0] for d in dtypes):
            raise TypeError(f'{what}: ordered categoricals must have the same levels to be combined')
        levels = []
        for _, piece in present:
            if isinstance(piece.dtype, pd.CategoricalDtype):
                levels.extend(piece.cat.categories)
            else:
                levels.extend(pd.unique(piece.dropna()))
        values = np.concatenate([np.full(size, None, dtype=object) if piece is None
                                 else piece.astype(object).to_numpy()
                                 for piece, size in zip(pieces, sizes)])
        values[pd.isna(values)] = None
        dtype = pd.CategoricalDtype(list(dict.fromkeys(levels)), ordered=bool(ordered))
        return pd.Series(pd.Categorical(values, dtype=dtype))
    absent = len(present) < len(pieces)
    first = present[0][1]
    parts = [(_all_missing(size, first) if piece is None
              else _nullable(piece) if absent else piece).reset_index(drop=True)
             for piece, size in zip(pieces, sizes)]
    with warnings.catch_warnings():
        # all-NA pieces: pandas warns that their dtype will matter in the future
        warnings.simplefilter('ignore', FutureWarning)
        result = pd.concat(parts, ignore_index=True)
    if result.dtype == object and kind in ('number', 'datetime', 'timedelta'):
        result = result.infer_objects()
    elif result.dtype == object and kind == 'bool':
        result = result.astype('boolean')
    return result


def _bind_rows(tables, id_column, ignore_index):
    if len(tables) == 1 and isinstance(tables[0], (dict, list, tuple)):
        tables = tables[0]
    if isinstance(tables, dict):
        labels = list(tables)
        if any(not isinstance(label, str) or not label for label in labels):
            raise TypeError('bind_rows(): dict keys (table ids) must be nonempty strings')
        frames = list(tables.values())
    else:
        frames = list(tables)
        labels = [str(i) for i in range(1, len(frames) + 1)]
    if not frames:
        raise ValueError('bind_rows() needs at least one table')
    for i, frame in enumerate(frames):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f'bind_rows() takes pandas DataFrames; table {labels[i]} is '
                            f'{type(frame).__name__} (use obj.meta for cell metadata)')
        if not frame.columns.is_unique:
            raise ValueError(f'bind_rows(): table {labels[i]} has duplicate column names')
    if not isinstance(ignore_index, (bool, np.bool_)):
        raise TypeError('ignore_index must be bool')
    columns = list(dict.fromkeys(c for frame in frames for c in frame.columns))
    if id_column is not None:
        _check_name(id_column, 'id_column')
        if id_column in columns:
            raise ValueError(f'bind_rows(): id_column {id_column!r} is already a column')
    sizes = [len(frame) for frame in frames]
    if ignore_index:
        index = pd.RangeIndex(sum(sizes))
    else:
        index = frames[0].index.append([frame.index for frame in frames[1:]])
        if not index.is_unique:
            repeated = list(dict.fromkeys(index[index.duplicated()]))[:5]
            raise ValueError(f'bind_rows(): row labels repeat across tables (e.g. {repeated}); pass '
                             'ignore_index=True for a new RangeIndex, or make the labels unique '
                             'first (for cell IDs, e.g. prefix them with the sample)')
    data = {}
    if id_column is not None:
        data[id_column] = pd.Categorical(np.repeat(np.array(labels, dtype=object), sizes),
                                         categories=list(dict.fromkeys(labels)))
    for column in columns:
        pieces = [frame[column] if column in frame.columns else None for frame in frames]
        data[column] = _stack(pieces, sizes, [f'table {label}' for label in labels],
                              f'bind_rows() column {column!r}').array
    return _detached(pd.DataFrame(data, index=index))


def _pivot_longer(frame, columns, names_to, values_to, index_to, drop_na):
    if not columns:
        raise TypeError('pivot_longer() needs the columns to pivot (names or selectors)')
    names = _resolve(frame.columns, columns, 'column')
    if not names:
        raise ValueError('pivot_longer(): the selection matches no columns')
    ids = [c for c in frame.columns if c not in names]
    new = [_check_name(names_to, 'names_to'), _check_name(values_to, 'values_to')]
    if index_to is not None:
        new.insert(0, _check_name(index_to, 'index_to'))
    clash = [c for c in new if c in ids]
    if len(set(new)) != len(new) or clash:
        raise ValueError(f'pivot_longer(): new column names {new} must be distinct and not '
                         f'existing columns (clash: {clash})')
    if not isinstance(drop_na, (bool, np.bool_)):
        raise TypeError('drop_na must be bool')
    n, k = len(frame), len(names)
    rows = np.repeat(np.arange(n), k)
    which = np.tile(np.arange(k), n)
    stacked = _stack([frame[c] for c in names], [n] * k, [f'column {c!r}' for c in names],
                     'pivot_longer() values')
    values = stacked.iloc[which * n + rows].reset_index(drop=True)
    data = {}
    if index_to is not None:
        data[index_to] = frame.index.take(rows)
    for column in ids:
        data[column] = frame[column].iloc[rows].array
    data[names_to] = pd.Categorical.from_codes(which, categories=names)
    data[values_to] = values.array
    result = pd.DataFrame(data)
    if drop_na:
        result = result.loc[values.notna().to_numpy()].reset_index(drop=True)
    return _detached(result)


def _order_codes(series):
    """Integer codes giving the column order: level order for categoricals, else first appearance."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        return series.cat.codes.to_numpy()
    codes, _ = pd.factorize(series, sort=False)
    return codes


def _pivot_wider(frame, names_from, values_from, id_columns, values_fill, names_sep):
    names = _resolve(frame.columns, [names_from], 'names_from column')
    values = _resolve(frame.columns, [values_from], 'values_from column')
    if not names or not values:
        raise ValueError('pivot_wider() needs names_from and values_from columns')
    if set(names) & set(values):
        raise ValueError('pivot_wider(): names_from and values_from must be different columns')
    used = set(names) | set(values)
    if id_columns is None:
        ids = [c for c in frame.columns if c not in used]
    else:
        ids = _resolve(frame.columns, [id_columns], 'id column')
        if set(ids) & used:
            raise ValueError('pivot_wider(): id_columns must not include names_from/values_from columns')
    if not isinstance(names_sep, str):
        raise TypeError('names_sep must be a string')
    missing = frame[names].isna().any(axis=1).to_numpy()
    if missing.any():
        raise ValueError(f'pivot_wider(): names_from has missing values in {int(missing.sum())} rows; '
                         'fill or drop them first (e.g. with coalesce or filter)')
    if isinstance(values_fill, dict):
        unknown = [k for k in values_fill if k not in values]
        if unknown:
            raise KeyError(f'pivot_wider(): values_fill keys {unknown} are not values_from columns')
        fills = {v: values_fill.get(v) for v in values}
    else:
        fills = {v: values_fill for v in values}
    n = len(frame)
    first, combo_of_row = _group_indices([_order_codes(frame[c]) for c in names])
    labels = [names_sep.join(str(frame[c].iloc[row]) for c in names) for row in first]
    starts, group_of_row = _first_groups(frame, ids)
    n_groups, n_combos = len(starts), len(first)
    cell = group_of_row * n_combos + combo_of_row
    take = np.full(n_groups * n_combos, -1, dtype=np.intp)
    take[cell] = np.arange(n)
    if np.count_nonzero(take >= 0) != n:
        counts = np.bincount(cell)
        bad = np.flatnonzero(counts > 1)[:5]
        shown = [(tuple(frame[ids].iloc[starts[b // n_combos]]) if ids else (), labels[b % n_combos])
                 for b in bad]
        raise ValueError(f'pivot_wider(): several rows share an id/name combination, e.g. {shown}; '
                         'add id columns or summarise first (summarise(..., by=[...]))')
    take = take.reshape(n_groups, n_combos)
    data = {}
    has_missing = take.size > n
    for column in ids:
        data[column] = frame[column].iloc[starts].array
    for v in values:
        source = original = frame[v]
        fill = fills[v]
        if fill is not None:
            _common_kind([(f'values_from {v!r}', source), ('values_fill', fill)], 'pivot_wider()')
        if has_missing:
            source = _nullable(source)
        for j, label in enumerate(labels):
            name = label if len(values) == 1 else f'{v}{names_sep}{label}'
            if name in data:
                raise ValueError(f'pivot_wider(): new column {name!r} clashes with another column; '
                                 'use names_sep or rename first')
            column = _take(source, take[:, j])
            if fill is not None and column.isna().any():
                if isinstance(column.dtype, pd.CategoricalDtype) and fill not in column.cat.categories:
                    column = column.cat.add_categories([fill])
                column = column.fillna(fill)
            if fill is not None and isinstance(original.dtype, np.dtype) and not column.isna().any():
                try:
                    column = column.astype(original.dtype)    # e.g. counts filled with 0 stay int
                except (TypeError, ValueError):
                    pass
            data[name] = column.array
    return _detached(pd.DataFrame(data))


# --------------------------------------------------------------------------- #
# Splitting and joining text columns (separate, unite)
# --------------------------------------------------------------------------- #
_TOO_FEW = ('error', 'align_start')
_TOO_MANY = ('error', 'drop', 'merge')


def _flag(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f'{name} must be bool')
    return bool(value)


def _assemble(frame, position, new, drop):
    """Columns of ``frame`` without ``drop``, with ``new`` ({name: values}) inserted
    before the column at ``position``; row index unchanged."""
    data = {}
    for i, name in enumerate(frame.columns):
        if i == position:
            data.update(new)
        if name not in drop:
            data[name] = frame.iloc[:, i].array
    if position >= len(frame.columns):
        data.update(new)
    return _detached(pd.DataFrame(data, index=frame.index))


def _example(values):
    shown = ', '.join(repr(v) for v in values[:3])
    return f"{len(values)} value{'s' if len(values) != 1 else ''} (e.g. {shown})"


def _split_values(values, sep, n, too_few, too_many):
    """Pieces (lists of length ``n``, None-padded) of the distinct ``values``."""
    pieces, few, many = [], [], []
    for value in values:
        parts = value.split(sep, n - 1) if too_many == 'merge' else value.split(sep)
        if len(parts) > n:
            if too_many == 'error':
                many.append(value)
                continue
            parts = parts[:n]
        if len(parts) < n:
            if too_few == 'error':
                few.append(value)
                continue
            parts = parts + [None] * (n - len(parts))
        pieces.append(parts)
    if many:
        raise ValueError(f'separate(): {_example(many)} split into more than {n} pieces at {sep!r}; '
                         "use too_many='drop' or too_many='merge', or more names in into=")
    if few:
        raise ValueError(f'separate(): {_example(few)} split into fewer than {n} pieces at {sep!r}; '
                         "use too_few='align_start' to fill the missing pieces with NA")
    return pieces


def _separate(frame, column, into, sep, too_few, too_many, remove):
    """``verbs.separate`` on a DataFrame."""
    _check_name(column, 'separate() column')
    if column not in frame.columns:
        raise KeyError(_unknown(column, frame.columns, 'column'))
    if isinstance(into, str) or not isinstance(into, (list, tuple)) or not into:
        raise TypeError('into must be a nonempty list of new column names (None skips a piece)')
    names = [_check_name(name, 'into names') if name is not None else None for name in into]
    kept = [name for name in names if name is not None]
    if not kept:
        raise ValueError('into must name at least one column')
    if len(set(kept)) != len(kept):
        raise ValueError(f'into names must be distinct: {kept}')
    if not isinstance(sep, str) or not sep:
        raise TypeError('sep must be a nonempty string (matched literally)')
    if too_few not in _TOO_FEW:
        raise ValueError(f'too_few must be one of {_TOO_FEW}')
    if too_many not in _TOO_MANY:
        raise ValueError(f'too_many must be one of {_TOO_MANY}')
    remove = _flag(remove, 'remove')
    clash = [name for name in kept if name in frame.columns and not (remove and name == column)]
    if clash:
        raise ValueError(f'separate() into names are already columns: {clash}')

    series = frame[column]
    categorical = isinstance(series.dtype, pd.CategoricalDtype)
    if categorical:
        codes = series.cat.codes.to_numpy()
        used = np.unique(codes[codes >= 0])
        distinct = [series.cat.categories[c] for c in used]
        lookup = np.full(len(series.cat.categories) + 1, -1, dtype=np.intp)   # last: NA
        lookup[used] = np.arange(len(used))
        codes = lookup[codes]
    else:
        codes, distinct = pd.factorize(series, use_na_sentinel=True)
        distinct = list(distinct)
    bad = [v for v in distinct if not isinstance(v, str)]
    if bad:
        raise TypeError(f'separate() needs a text column; {column!r} holds {type(bad[0]).__name__} '
                        'values (convert with mutate first)')
    pieces = _split_values(distinct, sep, len(names), too_few, too_many)

    new = {}
    for j, name in enumerate(names):
        if name is None:
            continue
        values = [p[j] for p in pieces]
        if categorical:
            levels = list(dict.fromkeys(v for v in values if v is not None))
            position = {level: k for k, level in enumerate(levels)}
            mapped = np.array([position.get(v, -1) for v in values] + [-1], dtype=np.intp)
            new[name] = pd.Categorical.from_codes(mapped[codes], categories=levels)
        else:
            new[name] = np.array(values + [None], dtype=object)[codes]
    position = list(frame.columns).index(column) + (0 if remove else 1)
    return _assemble(frame, position, new, {column} if remove else set())


def _unite(frame, column, columns, sep, remove, skip_na):
    """``verbs.unite`` on a DataFrame."""
    _check_name(column, 'unite() column')
    if not isinstance(sep, str):
        raise TypeError('sep must be a string')
    remove, skip_na = _flag(remove, 'remove'), _flag(skip_na, 'skip_na')
    names = _resolve(frame.columns, columns, 'column')
    if not names:
        raise TypeError('unite() needs at least one column to join')
    if column in frame.columns and not (remove and column in names):
        raise ValueError(f'unite() column {column!r} already exists')
    parts = [_as_text(frame[name]) for name in names]
    if skip_na:
        joined = [sep.join(p for p in row if p is not None) if any(p is not None for p in row) else None
                  for row in zip(*parts)]
    else:
        joined = [None if any(p is None for p in row) else sep.join(row) for row in zip(*parts)]
    position = min(list(frame.columns).index(name) for name in names)
    return _assemble(frame, position, {column: np.array(joined, dtype=object)},
                     set(names) if remove else set())
