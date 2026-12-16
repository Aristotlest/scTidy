"""Parameters of any scTidy function or method as a table: ``params(function)`` / ``function.params()``.

``params`` lists the parameters of a function with their defaults, whether they are required,
the values the workflow profiles (``set_workflow``) fill in for route arguments left ``None``,
the description from the docstring and, when printed, the documented usage example. Every public function and every public method of a
scTidy class carries the same query as an attribute, so ``st.find_clusters.params()``,
``obj.run_pca.params('route')`` and ``df.f_filter.params()`` work without importing this module.
Nothing is computed and nothing is recorded in the analysis history.

The attribute is added when a ``sctidy`` submodule is imported (:func:`_install` puts a hook on
the import system for ``sctidy.*`` source modules only); it is a plain function attribute, so
bound methods forward it.
"""
import sys

__all__ = ['params']

#: Column order of the returned table (workflow columns only for routed functions).
_COLUMNS = ('parameter', 'default', 'required')
_VARIADIC = {'VAR_POSITIONAL': '*', 'VAR_KEYWORD': '**'}


def params(function, parameter=None):
    """Parameters of a scTidy function or method as a table, with defaults and descriptions.

    ``function`` is the function or method itself (``st.find_clusters``,
    ``sctidy_object.run_pca``, ``obj.run_pca``) or its name (``'find_clusters'``,
    ``'pp.dimensionality.run_pca'``, ``'sctidy_object.run_pca'``). The ``self`` of a method is
    left out. For the functions whose route follows the workflow profile (``set_workflow``),
    one column per profile gives the value a parameter left ``None`` takes under that profile.
    ``function.params(...)`` is the same call.

    Parameters
    ----------
    function : required
        The function or method (``st.find_clusters``, ``sctidy_object.run_pca``, ``obj.run_pca``,
        ``df.f_filter``) or its name: a top-level name (``'find_clusters'``), ``'module.function'``
        (``'pp.dimensionality.run_pca'``, optionally with ``sctidy.`` in front; the 0.5.3 module
        names such as ``'dimensionality.run_pca'`` resolve as well) or ``'sctidy_object.method'``.
        A class or a non-callable raises ``TypeError``; an unknown name raises ``KeyError``.
    parameter : default None
        A parameter name or a list of names to keep, in that order (``'**kwargs'`` or ``'kwargs'``
        for starred parameters); ``None`` keeps all. An unknown name raises ``KeyError`` listing
        the parameters.

    Returns
    -------
    ``pandas.DataFrame`` (subclass ``params_table``; filtering it gives a plain DataFrame) with one
    row per parameter in signature order and a ``RangeIndex``: ``parameter``
    (``*args``/``**kwargs`` written with stars), ``default`` (the default object; ``None`` when
    required or starred), ``required`` (bool), then ``sctidy``, ``seurat_default`` and
    ``scanpy_default`` for the routed functions (the value the profile fills in for the parameter
    left ``None``; ``None`` where the profile sets nothing; ``batch_combine`` as filled when
    ``batch_column`` is given), and ``description``. ``attrs['function']``, ``attrs['signature']``
    and ``attrs['example']`` hold the name, the signature and the example code (``''`` when the
    docstring has none).

    Examples
    --------
    >>> from sctidy.core.function_params import params
    >>> table = params('find_clusters', ['route', 'cluster_method'])   # same as st.find_clusters.params([...])
    """
    import inspect
    import pandas as pd
    target, name, drop_first = _resolve(function)
    signature = inspect.signature(target)
    entries = list(signature.parameters.values())
    if drop_first and entries:
        entries = entries[1:]
    doc = inspect.getdoc(target) or ''
    described = _descriptions(doc)
    workflow = _workflow_values(name)
    rows = []
    for entry in entries:
        kind = entry.kind.name
        label = _VARIADIC.get(kind, '') + entry.name
        required = entry.default is inspect.Parameter.empty and kind not in _VARIADIC
        row = {'parameter': label, 'default': None if required or kind in _VARIADIC else entry.default,
               'required': required}
        for profile, values in workflow.items():
            row[profile] = values.get(entry.name)
        row['description'] = described.get(entry.name, described.get(label, ''))
        rows.append(row)
    columns = [*_COLUMNS, *workflow, 'description']
    table = pd.DataFrame({column: pd.Series([row[column] for row in rows],
                                            dtype=bool if column == 'required' else object)
                          for column in columns})
    if parameter is not None:
        wanted = [parameter] if isinstance(parameter, str) else list(parameter)
        index = {key: i for i, key in enumerate(table['parameter'])}
        index.update({key.lstrip('*'): i for key, i in list(index.items())})
        missing = [key for key in wanted if key not in index]
        if missing:
            raise KeyError(f'{name} has no parameter {", ".join(map(repr, missing))}; '
                           f'parameters: {list(table["parameter"])}')
        table = table.iloc[[index[key] for key in wanted]]
    result = _params_table(table.reset_index(drop=True))
    result.attrs['function'] = name
    result.attrs['signature'] = _signature_text(name, entries)
    result.attrs['example'] = _example(doc)
    return result


# ------------------------------------------------------------------------------------- resolution
def _resolve(function):
    """(callable to inspect, display name, drop the first parameter) for ``function``."""
    import types
    if isinstance(function, str):
        function = _lookup(function)
    if isinstance(function, types.MethodType):          # obj.run_pca, df.f_filter
        return _resolve_plain(function.__func__, bound=True)
    if isinstance(function, (classmethod, staticmethod)):
        return _resolve_plain(function.__func__, bound=isinstance(function, classmethod))
    if not callable(function) or isinstance(function, type):
        raise TypeError(f'params() takes a function or method, not {type(function).__name__}')
    return _resolve_plain(function, bound=False)


def _resolve_plain(function, bound):
    verb = getattr(function, '_sctidy_verb', None)
    if verb is not None:                                 # df.f_<verb>: the verb without its data
        from sctidy.core import verbs
        target = getattr(verbs, verb)
        return target, f'DataFrame.{function.__name__}', True
    import inspect
    qualname = getattr(function, '__qualname__', getattr(function, '__name__', repr(function)))
    in_class = '.' in qualname and '<locals>' not in qualname.rsplit('.', 1)[0]
    first = next(iter(inspect.signature(function).parameters), None)
    # A method taken from its class (or attached to one, as df.peek) leaves out self/cls.
    return function, qualname, bound or first == 'self' or (in_class and first == 'cls')


def _lookup(name):
    """The function or method named ``name`` (top-level, ``module.function`` or ``Class.method``)."""
    from importlib import import_module
    import sctidy
    path = name.removeprefix('sctidy.')
    if path in sctidy._LAZY_EXPORTS:
        return getattr(sctidy, path)
    head, _, tail = path.rpartition('.')
    if head:
        if head in sctidy._LAZY_EXPORTS:                 # sctidy_object.run_pca
            owner = getattr(sctidy, head)
        else:
            from sctidy._utils.former_paths import MODULES, NAMES   # 0.5.3 names ('sc_qc.filter_qc')
            module = f'sctidy.{head}'
            module = NAMES.get(f'{module}:{tail}') or MODULES.get(module, module)
            try:
                owner = import_module(module)
            except ImportError:
                owner = None
        value = vars(owner).get(tail) if owner is not None and hasattr(owner, '__dict__') else None
        if value is not None and callable(getattr(owner, tail, None)):
            return value if isinstance(value, (classmethod, staticmethod)) else getattr(owner, tail)
    raise KeyError(f'no scTidy function named {name!r}; pass the function itself, a top-level name '
                   "such as 'find_clusters', 'module.function' or 'sctidy_object.method'")


# ------------------------------------------------------------------------------------- content
def _descriptions(doc):
    """{parameter name: description} from the numpydoc ``Parameters`` section of ``doc``.

    A line ``a, b : type`` describes several parameters; a type that is not the generated
    ``required`` / ``default ...`` note is kept in front of the description. Starred names
    (``**kwargs``) are also reachable without stars.
    """
    import re
    lines = []
    for line in doc.splitlines():                       # a name list wrapped after a comma
        if lines and lines[-1] and not lines[-1][0].isspace() and lines[-1].rstrip().endswith(','):
            lines[-1] = lines[-1].rstrip() + ' ' + line.strip()
        else:
            lines.append(line)
    out, names, text, inside = {}, [], [], False

    def close():
        for key in names:
            out[key] = ' '.join(text)

    for i, line in enumerate(lines):
        if not inside:
            if line.strip() == 'Parameters' and i + 1 < len(lines) and set(lines[i + 1].strip()) == {'-'}:
                inside = 'header'
            continue
        if inside == 'header':
            inside = True
            continue
        if line and not line[0].isspace():
            if i + 1 < len(lines) and lines[i + 1].strip() and set(lines[i + 1].strip()) == {'-'}:
                break                                    # next section
            match = re.match(r'(\**\w+(?:\s*,\s*\**\w+)*)\s*(?::\s*(.*))?$', line)
            if match:
                close()
                names = [key.strip() for key in match.group(1).split(',')]
                kind = (match.group(2) or '').strip()
                text = [] if not kind or re.match(r'(required|default\b)', kind) else [kind + '.']
                continue
        if names and line.strip():
            text.append(line.strip())
    close()
    for key in list(out):
        out.setdefault(key.lstrip('*'), out[key])
    return out


def _example(doc):
    """The ``Examples`` section of ``doc`` as runnable code ('' when there is none).

    Doctest prompts (``>>>``, ``...``) are removed and a call longer than ``_EXAMPLE_WIDTH``
    is laid out one argument per line.
    """
    lines = doc.splitlines()
    start = next((i + 2 for i, line in enumerate(lines[:-1])
                  if line.strip() == 'Examples' and set(lines[i + 1].strip()) == {'-'}), None)
    if start is None:
        return ''
    body = []
    for i in range(start, len(lines)):
        line = lines[i]
        if (line and not line[0].isspace() and i + 1 < len(lines)
                and lines[i + 1].strip() and set(lines[i + 1].strip()) == {'-'}):
            break                                        # next section
        body.append(line)
    code = []
    for line in body:
        stripped = line.strip()
        if stripped.startswith('>>>') or stripped.startswith('...'):
            code.append(stripped[4:] if len(stripped) > 3 else '')
        elif stripped:
            code.append('# ' + stripped)                 # printed output: kept as a comment
    while code and not code[-1].strip():
        code.pop()
    return '\n'.join(_statements(code)).strip('\n')


def _statements(code):
    """``code`` lines grouped into statements; a statement written over several lines is
    joined into one line when that is a valid statement (then laid out by :func:`_wrap_call`)."""
    import ast
    out, buffer = [], []
    for line in code:
        buffer.append(line)
        text = '\n'.join(buffer)
        try:
            ast.parse(text)
        except SyntaxError:
            continue
        if len(buffer) > 1:
            joined = ' '.join(part.strip() for part in buffer)
            joined = joined.replace('( ', '(').replace(' )', ')')
            try:
                same = ast.dump(ast.parse(joined)) == ast.dump(ast.parse(text))
            except SyntaxError:
                same = False
            wrapped = _wrap_call(joined) if same else text
            out.append(wrapped if wrapped != joined else text)
        else:
            out.append(_wrap_call(text))
        buffer = []
    if buffer:
        out.append('\n'.join(buffer))
    return out


_EXAMPLE_WIDTH = 96


def _wrap_call(line):
    """``line`` with a too-long call written one argument per line (unchanged otherwise)."""
    import ast
    if len(line) <= _EXAMPLE_WIDTH:
        return line
    code, _, comment = line.partition('   #')            # a trailing comment goes on top
    if comment.strip() and len(code.rstrip()) <= _EXAMPLE_WIDTH:
        return f'#{comment}'.rstrip() + '\n' + code.rstrip()
    try:
        tree = ast.parse(code.strip())
    except SyntaxError:
        return line
    if len(tree.body) != 1:
        return line
    node = tree.body[0]
    call = getattr(node, 'value', None)
    while (isinstance(call, ast.Call) and not (call.args or call.keywords)   # f(...).plot()
           and isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Call)):
        call = call.func.value
    if not isinstance(call, ast.Call) or not (call.args or call.keywords):
        return line
    text = code.strip()
    pieces = [ast.get_source_segment(text, arg) for arg in call.args]
    pieces += [(f'{kw.arg}=' if kw.arg else '**') + ast.get_source_segment(text, kw.value)
               for kw in call.keywords]
    if any(piece is None for piece in pieces):
        return line
    head = text[:call.func.end_col_offset]           # 'obj = obj.run_pca'
    tail = text[call.end_col_offset:] if call.end_lineno == 1 else ''
    lines = [f'#{comment}'.rstrip()] if comment.strip() else []
    lines.append(head + '(')
    lines += [f'    {piece},' for piece in pieces]
    lines.append(')' + tail)
    return '\n'.join(lines)


def _workflow_values(name):
    """{profile: {parameter: value}} that each workflow profile fills for ``name``, or {}."""
    from types import SimpleNamespace
    from sctidy.core import _workflow
    function = name.rsplit('.', 1)[-1]
    if function not in _workflow.ROUTED:
        return {}
    out = {}
    for profile in _workflow.WORKFLOWS:
        data = SimpleNamespace(uns={'sctidy': {'defaults': {'workflow': profile}}})
        filled = _workflow.recorded(function, data, {'batch_column': 'set'})
        filled.pop('workflow', None)
        out[profile] = filled
    return out


def _signature_text(name, entries):
    # Type annotations serve editors; the table shows names and defaults only.
    import inspect
    plain = [entry.replace(annotation=inspect.Parameter.empty) for entry in entries]
    return f'{name}{inspect.Signature(plain)}'


def _table_class():
    import pandas as pd

    class params_table(pd.DataFrame):
        """The table ``params`` returns; printing shows every description in full."""

        @property
        def _constructor(self):
            return pd.DataFrame

        def __repr__(self):
            import textwrap
            summary = self.drop(columns='description').astype(object)
            summary['default'] = [('' if required else repr(value))
                                  for value, required in zip(self['default'], self['required'])]
            for column in summary.columns[3:]:              # workflow columns: blank = not set
                summary[column] = summary[column].map(lambda value: '' if value is None else repr(value))
            with pd.option_context('display.max_rows', None, 'display.max_columns', None,
                                   'display.width', 200, 'display.max_colwidth', 40):
                body = pd.DataFrame.__repr__(summary)
            lines = []
            if self.attrs.get('example'):
                lines += ['Example:', textwrap.indent(self.attrs['example'], '    '), '']
            lines += [self.attrs.get('signature', ''), '', body, '']
            for label, text in zip(self['parameter'], self['description']):
                lines.append(f'{label}:')
                lines += textwrap.wrap(text or '(no description)', width=96,
                                       initial_indent='    ', subsequent_indent='    ')
            return '\n'.join(lines).strip('\n')

        def _repr_html_(self):
            from html import escape
            with pd.option_context('display.max_rows', None, 'display.max_columns', None,
                                   'display.max_colwidth', None):
                table = pd.DataFrame._repr_html_(self)
            parts = []
            if self.attrs.get('example'):
                parts.append(f'<p><b>Example</b></p><pre>{escape(self.attrs["example"])}</pre>')
            if self.attrs.get('signature'):
                parts.append(f'<pre>{escape(self.attrs["signature"])}</pre>')
            parts.append(table)
            return ''.join(parts)

    params_table.__module__ = __name__
    return params_table


_TABLE = None


def _params_table(frame):
    global _TABLE
    if _TABLE is None:
        _TABLE = _table_class()
    return _TABLE(frame)


# ------------------------------------------------------------------------------------- attribute
class _params_method:
    """``function.params(parameter=None)``: :func:`params` of the function it is attached to."""
    __slots__ = ('_function',)

    def __init__(self, function):
        self._function = function

    def __call__(self, parameter=None):
        return params(self._function, parameter)

    def __repr__(self):
        name = getattr(self._function, '__qualname__', self._function)
        return f'<params of {name}; call it: .params() or .params(<parameter>)>'


def _attach_function(function):
    """Give ``function`` a ``params`` attribute bound to it (kept if already bound to it)."""
    import types
    if not isinstance(function, types.FunctionType):
        return
    current = function.__dict__.get('params')
    if isinstance(current, _params_method) and current._function is function:
        return
    if current is not None and not isinstance(current, _params_method):
        return                                           # an attribute of its own: left alone
    function.params = _params_method(function)


def _attach_module(module):
    """Attach ``params`` to the public functions and public class methods of ``module``."""
    import types
    for key, value in list(vars(module).items()):
        if key.startswith('_'):
            continue
        if isinstance(value, types.FunctionType) and str(getattr(value, '__module__', '')).startswith('sctidy'):
            _attach_function(value)
        elif isinstance(value, type) and value.__module__ == module.__name__:
            # Public methods inherited from private scTidy bases (``_PlotMethods.plot_*``) too.
            owners = [cls for cls in value.__mro__
                      if cls is value or (cls.__name__.startswith('_')
                                          and str(cls.__module__).startswith('sctidy'))]
            for owner in owners:
                for member_name, member in vars(owner).items():
                    if member_name.startswith('_'):
                        continue
                    if isinstance(member, (classmethod, staticmethod)):
                        member = member.__func__
                    _attach_function(member)


def _exec_and_attach(exec_module, module):
    exec_module(module)
    try:
        _attach_module(module)
    except Exception:                                    # never break an import over a help attribute
        pass


class _Finder:
    """Meta path finder: ``sctidy.*`` source modules get ``params`` attributes once executed."""

    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if not fullname.startswith('sctidy.') or path is None:
            return None
        from functools import partial
        from importlib.machinery import PathFinder, SourceFileLoader
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or type(spec.loader) is not SourceFileLoader:
            return None                                  # let the normal finders handle it
        spec.loader.exec_module = partial(_exec_and_attach, spec.loader.exec_module)
        return spec

    @staticmethod
    def invalidate_caches():
        pass


def _install():
    """Put the finder on ``sys.meta_path`` (once) and cover modules imported before it."""
    if not any(isinstance(finder, _Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    for key, module in list(sys.modules.items()):
        if key.startswith('sctidy.') and module is not None:
            _attach_module(module)
