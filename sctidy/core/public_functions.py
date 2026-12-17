"""Load every public scTidy function and class into a namespace: ``load_all_functions(globals())``.

``import sctidy as st`` exposes the mainline functions only; the rest live in the submodules
(``sctidy.workflows.samples_workflow.rerun_subclustering``, ``sctidy.core.verbs.case_when``, ...).
``load_all_functions`` imports every public submodule once and binds its public names in the
given namespace, so a notebook can call any of them by its bare name.

A public submodule is one whose dotted path below ``sctidy`` has no part starting with an
underscore. Its public names are the functions and classes it defines, those it re-exports from a
private scTidy module, and the names in its ``__all__``. The submodules are looked up by name at
call time (``importlib``); this module imports nothing above ``core`` (docs/MODULE_LAYERS.md).
"""
import builtins
import importlib
import inspect
import pkgutil

__all__ = ['load_all_functions']

#: Tidy verbs named after dplyr that are bound over the Python builtin of the same name, as
#: ``library(dplyr)`` masks ``stats::filter`` in R; the builtin stays ``builtins.<name>``.
_MASK_BUILTINS = frozenset({'filter'})


def _private(dotted):
    return any(part.startswith('_') for part in dotted.split('.')[1:])


def _public_names(module):
    """[(name, object)] of the public names of one public submodule, in definition order."""
    exported = set(getattr(module, '__all__', ()))
    names = []
    for name, value in vars(module).items():
        if name.startswith('_'):
            continue
        owner = str(getattr(value, '__module__', None) or '')
        defined = (inspect.isfunction(value) or inspect.isclass(value)) and (
            owner == module.__name__ or (owner.startswith('sctidy.') and _private(owner)))
        if defined or name in exported:
            names.append((name, value))
    return names


def load_all_functions(namespace):
    """Binds every public scTidy function and class in ``namespace`` (normally ``globals()``).

    Parameters
    ----------
    namespace : required
        Dict the names are written to, normally ``globals()`` of the notebook or script; anything
        else raises ``TypeError``.

    Returns
    -------
    ``pandas.DataFrame`` with one row per public name and submodule and a ``RangeIndex``: ``name``,
    ``module`` (the public submodule it was found in; a name re-exported by several submodules is
    listed under the first), ``kind`` (``'function'``, ``'class'`` or ``'object'``), ``loaded``
    (bool: bound in ``namespace``), ``reason`` (why the name was not loaded; empty when loaded) and
    ``note`` (for ``filter``, the builtin it masks; otherwise empty). ``attrs['skipped_modules']``
    maps each submodule that could not be imported to its error.

    Examples
    --------
    >>> from sctidy.core.public_functions import load_all_functions
    >>> functions = load_all_functions(globals())   # same as st.load_all_functions(globals())
    """
    if not isinstance(namespace, dict):
        raise TypeError('namespace must be a dict such as globals(); got '
                        f'{type(namespace).__name__}')
    import pandas as pd
    import sctidy

    found, skipped_modules = {}, {}           # name -> [(module, object)], one per distinct object
    for info in pkgutil.walk_packages(sctidy.__path__, 'sctidy.',
                                      onerror=lambda name: skipped_modules.setdefault(name, 'import failed')):
        if _private(info.name):
            continue
        try:
            module = importlib.import_module(info.name)
        except ImportError as error:           # optional dependency of a feature group missing
            skipped_modules[info.name] = f'{type(error).__name__}: {error}'
            continue
        for name, value in _public_names(module):
            entries = found.setdefault(name, [])
            if not any(value is seen for _, seen in entries):
                entries.append((module.__name__, value))

    rows = []
    for name, entries in found.items():
        paths = ' and '.join(f'{module}.{name}' for module, _ in entries)
        value = entries[0][1]
        note = ''
        if len(entries) > 1:
            reason = f'defined in more than one module: {paths}'
        elif hasattr(builtins, name) and name not in _MASK_BUILTINS:
            reason = f'would hide the Python builtin {name}; use {paths}'
        elif name in namespace and namespace[name] is not value:
            reason = f'name already used in this namespace; use {paths}'
        else:
            namespace[name] = value
            reason = ''
            if hasattr(builtins, name):
                note = f'masks the Python builtin {name}; the builtin is builtins.{name}'
        for module, item in entries:
            kind = ('class' if inspect.isclass(item) else 'function' if callable(item) else 'object')
            rows.append((name, module, kind, not reason, reason, note))
    table = pd.DataFrame(rows, columns=['name', 'module', 'kind', 'loaded', 'reason', 'note'])
    table.attrs['skipped_modules'] = dict(skipped_modules)

    names = table.drop_duplicates('name')
    lines = [f'{int(names["loaded"].sum())} scTidy functions and classes loaded']
    lines += [f'  masks builtin: {row.name} (the Python builtin is builtins.{row.name})'
              for row in names.itertuples() if row.note]
    lines += [f'  not loaded: {row.name} ({row.reason})'
              for row in names.itertuples() if not row.loaded]
    lines += [f'  module not imported: {module} ({error})' for module, error in skipped_modules.items()]
    print('\n'.join(lines))
    return table
