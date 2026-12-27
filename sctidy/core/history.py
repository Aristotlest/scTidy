"""Analysis history, session log and Methods text for scTidy calls.

Every public scTidy entry point is wrapped by :func:`sctidy.core._threads.single_threaded`,
which reports the outermost successful call here. One history entry is
recorded per outermost call: nested internal calls are not recorded, a
``sctidy_object`` facade that delegates to a module function is recorded once
under the facade name, and calls that raise are never recorded.

Storage
-------
The entry is written to ``uns['sctidy']['history']`` of

* each distinct AnnData/sctidy_object the call returns (directly or as a value
  of a returned dict), and
* the input object when the call was explicitly ``inplace=True``.

The input object is never modified by a call that was not ``inplace=True``;
containers are replaced (copy-on-write), never mutated in place, so returned
copies that share ``uns`` sub-dicts with the input do not leak entries into
the input. History is a dict keyed by zero-padded step (``'0001'``, ...) whose
values hold only strings and integers (``output``, ``params``, ``defaults`` and
``versions`` as JSON strings), so it round-trips through plain
``write_h5ad``/``read_h5ad``.

Every recorded top-level call, including calls that return only tables, is
also kept in a bounded in-memory session log (:func:`session_history`).
Returned DataFrames are never modified.

Parameters are summarised, never copied: scalars are stored as-is, short
containers of scalars are kept, arrays, matrices, tables and objects are
replaced by shape/type summaries. ``params`` stores only explicitly passed
values that differ from the signature default; ``defaults`` stores the
effective values of the remaining parameters whose defaults are scalars or
short containers of scalars. A deprecated alias value that a function declares
(``_record_aliases``) is recorded as its canonical value.
"""
import ast
import functools
import importlib.metadata as _metadata
import inspect
import json
import os
from sctidy._utils.paths import PACKAGE_DIR
import sys
import threading
from collections import deque
from datetime import datetime, timezone
from types import SimpleNamespace

from sctidy.core import _registry as registry
from sctidy.core import _workflow

__all__ = ['get_history', 'session_history', 'clear_session_history',
           'set_history_recording', 'methods_text']

SESSION_LIMIT = 1000
MAX_ITEMS = 50
MAX_STRING = 200
MAX_PARAMS_CHARS = 4000
_COLUMNS = ['step', 'function', 'module', 'input', 'output', 'params', 'defaults', 'versions',
            'timestamp']

# Preserve the serialized input key for steps recorded before the data parameter rename.
_ADATA_INPUT_STEPS = {
    'plot_annotated_heatmap', 'fetch_data', 'subset_by_ids', 'set_metadata', 'map_annotations',
    'prepare_umap', 'summarize_expression', 'plot_embedding', 'plot_feature',
    'sctransform_glmgampoi', 'sctransform_v2', 'sctransform_glmgampoi_offset',
    'sctransform_nb_offset', 'sctransform_nb', 'sctransform_nb_theta_given',
    'run_pseudobulk_de', 'run_pseudobulk_design_de', 'summarize_composition',
    'aggregate_pseudobulk', 'sketch_data', 'sketch_data_by_group', 'quick_cor_test', 'run_pls',
    'find_sm_nn', 'find_mm_nn', 'generate_sample_object', 'prepare_sample_object',
    'run_sample_differential_abundance', 'run_trajectory_de',
}

_local = threading.local()
_lock = threading.Lock()
_session = deque(maxlen=SESSION_LIMIT)
_session_counter = 0
_enabled = True
_last_error = None

# Import name -> distribution name of the scientific backends whose versions
# are recorded when a function's code imports them.
_BACKENDS = {
    'anndata': 'anndata', 'numpy': 'numpy', 'scipy': 'scipy', 'pandas': 'pandas',
    'scanpy': 'scanpy', 'sklearn': 'scikit-learn', 'statsmodels': 'statsmodels',
    'patsy': 'patsy', 'igraph': 'igraph', 'umap': 'umap-learn', 'numba': 'numba',
    'scvelo': 'scvelo', 'cellrank': 'cellrank', 'gseapy': 'gseapy',
    'pydeseq2': 'pydeseq2', 'xgboost': 'xgboost', 'networkx': 'networkx',
    'skmisc': 'scikit-misc', 'pyarrow': 'pyarrow', 'h5py': 'h5py',
    'matplotlib': 'matplotlib', 'plotnine': 'plotnine',
    'leidenalg': 'leidenalg', 'louvain': 'louvain',
}
_PACKAGE_DIR = PACKAGE_DIR


# ---------------------------------------------------------------- recording

def _enter_call():
    """Increase the per-thread call depth; True for the outermost call."""
    depth = getattr(_local, 'depth', 0)
    _local.depth = depth + 1
    return depth == 0


def _leave_call():
    _local.depth -= 1


def _native_pending(args, kwargs):
    """``[(adata, entry)]``: native AnnData edits of the arguments since their baselines
    (sctidy.core._native). Read before a call and stored with its recorded result; nothing is written."""
    global _last_error
    if not _enabled:
        return []
    try:
        from sctidy.core import _native
        types = _object_types()
        seen, found = [], []
        for value in (*args, *kwargs.values()):
            adata = _adata_of(value, types)
            if adata is not None and not any(adata is s for s in seen):
                seen.append(adata)
                entry = _native.detect(adata)
                if entry is not None:
                    found.append((adata, entry))
        return found
    except Exception as exc:  # history must never break an analysis call
        _last_error = exc
        return []


def _input_summary(function, args, kwargs):
    """Summary of a call's first object argument, read before the call (an inplace call may
    change it); None when recording is off or nothing can be summarised."""
    global _last_error
    if not _enabled:
        return None
    try:
        bound = _signature(function).bind(*args, **kwargs)
    except TypeError:
        return None
    try:
        types = _object_types()
        for name, value in bound.arguments.items():
            value = _canonical_value(function, name, value)
            if _adata_of(value, types) is not None:
                return _summarise(value)
    except Exception as exc:  # history must never break an analysis call
        _last_error = exc
    return None


def _record_call(function, args, kwargs, result, pending=(), input_summary=None):
    """Record a successful outermost call; never raises, never alters ``result``.

    ``pending`` (``_native_pending`` before the call) is stored first in each result's history;
    ``input_summary`` (``_input_summary`` before the call) is the recorded input.
    """
    global _last_error
    if not _enabled:
        return
    try:
        _record(function, args, kwargs, result, pending, input_summary)
    except Exception as exc:  # history must never break an analysis call
        _last_error = exc


def _record_aliases(**aliases):
    """Decorator declaring deprecated parameter values recorded as their canonical value.

    ``aliases`` maps a parameter name to ``{deprecated: canonical}``; apply it
    below ``single_threaded`` (``functools.wraps`` keeps the declaration).
    """
    def declare(function):
        function._sctidy_value_aliases = {name: dict(mapping) for name, mapping in aliases.items()}
        return function
    return declare


def _canonical_value(function, name, value):
    mapping = getattr(function, '_sctidy_value_aliases', {}).get(name)
    if mapping and isinstance(value, str) and value in mapping:
        return mapping[value]
    return value


def set_history_recording(enabled):
    """Enable (default) or disable history recording for this process.

    While disabled nothing is written to objects or to the session log.
    Returns the previous setting.

    Parameters
    ----------
    enabled : required
        Bool; ``True`` enables, ``False`` disables recording.

    Returns
    -------
    ``bool``, the previous setting.

    Examples
    --------
    >>> from sctidy.core.history import set_history_recording
    >>> previous = set_history_recording(False)
    """
    global _enabled
    if not isinstance(enabled, bool):
        raise TypeError('enabled must be bool')
    previous, _enabled = _enabled, enabled
    return previous


def _object_types():
    adata_cls = getattr(sys.modules.get('anndata'), 'AnnData', None)
    wrapper_cls = getattr(sys.modules.get('sctidy.core.tidy_object'), 'sctidy_object', None)
    return adata_cls, wrapper_cls


def _adata_of(value, types):
    adata_cls, wrapper_cls = types
    if adata_cls is not None and isinstance(value, adata_cls):
        return value
    if wrapper_cls is not None and isinstance(value, wrapper_cls):
        return value.adata
    return None


@functools.lru_cache(maxsize=None)
def _signature(function):
    return inspect.signature(function)


def _is_default(value, default):
    if default is inspect.Parameter.empty:
        return False
    if value is default:
        return True
    scalar = (bool, int, float, str, bytes, type(None))
    if type(value) is type(default) and isinstance(value, scalar):
        return value == default
    if type(value) is type(default) and isinstance(value, (tuple, frozenset)):
        try:
            return all(isinstance(v, scalar) for v in value) and bool(value == default)
        except Exception:
            return False
    return False


def _record(function, args, kwargs, result, pending=(), input_summary=None):
    global _session_counter
    signature = _signature(function)
    try:
        bound = signature.bind(*args, **kwargs)
    except TypeError:
        return
    types = _object_types()
    params, defaults, primary, inputs = {}, {}, None, []
    for name, parameter in signature.parameters.items():
        if name in bound.arguments or name == 'self' or parameter.default is inspect.Parameter.empty:
            continue
        if parameter.kind in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL):
            continue
        summary = _summarise(parameter.default)
        if _plain(summary) and not (isinstance(summary, str) and summary.startswith('<')):
            defaults[name] = summary
    for name, value in bound.arguments.items():
        parameter = signature.parameters[name]
        value = _canonical_value(function, name, value)
        adata = _adata_of(value, types)
        if adata is not None:
            inputs.append(adata)
            if primary is None:
                primary = value
            if name == 'self':
                continue
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            for key, item in value.items():
                params[str(key)] = _summarise(item)
        elif parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            if value:
                params[name] = _summarise(list(value))
        elif not _is_default(value, parameter.default):
            key = ('adata' if name == 'data' and function.__qualname__ in _ADATA_INPUT_STEPS
                   and function.__module__.startswith('sctidy.') else name)
            params[key] = _summarise(value)
        elif parameter.default is not inspect.Parameter.empty:
            summary = _summarise(value)  # explicitly passed default value
            if _plain(summary) and not (isinstance(summary, str) and summary.startswith('<')):
                defaults[name] = summary
    # Route arguments left None were filled from the object's workflow (sctidy.core._workflow).
    # A sample mapping (no AnnData argument) resolves from its samples' shared workflow.
    routed = primary if primary is not None else bound.arguments.get('data')
    defaults.update(_workflow.recorded(function.__qualname__, routed, bound.arguments))
    inplace = bound.arguments.get('inplace', signature.parameters['inplace'].default
                                  if 'inplace' in signature.parameters else False)
    entry = {
        'function': function.__qualname__,
        'module': function.__module__,
        'input': (input_summary if input_summary is not None
                  else _summarise(primary) if primary is not None else ''),
        'output': _params_json(_summarise(result)),
        'params': _params_json(params),
        'defaults': _params_json(defaults),
        'versions': _versions_json(function),
        'timestamp': datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
    }
    with _lock:
        _session_counter += 1
        _session.append({'step': _session_counter, **entry})

    input_ids = {id(a) for a in inputs}
    input_uns = [a._uns for a in inputs]
    targets = []

    def add(data, own):
        if data is None or getattr(data, 'is_view', False):
            return
        if any(data is t for t, _ in targets):
            return
        if not own and id(data) in input_ids:
            return  # returned input object of a call that was not inplace
        targets.append((data, own))

    if _adata_of(result, types) is not None:
        add(_adata_of(result, types), False)
    elif isinstance(result, dict):
        for value in result.values():
            add(_adata_of(value, types), False)
    primary_adata = _adata_of(primary, types) if primary is not None else None
    if inplace is True and primary_adata is not None:
        add(primary_adata, True)
    from sctidy.core import _native
    for adata, own in targets:
        source = adata if own or primary_adata is None else primary_adata
        base, shared = _history_of(source), None if own else input_uns
        untracked = next((e for a, e in pending if a is source), None)
        if untracked is not None:  # native edits of the input made before this call
            _write(adata, base, untracked, shared)
            base, shared = _history_of(adata), None
        _write(adata, base, entry, shared)
        _native.after_record(adata, own)


def _record_native(function, name, args, kwargs, source, result, base, input_summary=None):
    """Record ``sctidy_object.native(function, ...)``: ``function(source_copy, *args, **kwargs)``
    gave ``result``, whose history is ``base`` plus this step. Explicit arguments go to
    ``params``, the other defaults to ``defaults``."""
    global _session_counter, _last_error
    if not _enabled:
        return
    try:
        params, defaults = {}, {}
        try:
            signature = inspect.signature(function)
            bound = signature.bind(source, *args, **kwargs)
        except (TypeError, ValueError):
            signature = None
        if signature is None:
            if args:
                params['args'] = _summarise(list(args))
            params.update({str(k): _summarise(v) for k, v in kwargs.items()})
        else:
            first = next(iter(signature.parameters))
            for pname, parameter in signature.parameters.items():
                if pname == first:
                    continue
                if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                    params.update({str(k): _summarise(v)
                                   for k, v in bound.arguments.get(pname, {}).items()})
                elif parameter.kind is inspect.Parameter.VAR_POSITIONAL:
                    if bound.arguments.get(pname):
                        params[pname] = _summarise(list(bound.arguments[pname]))
                elif pname in bound.arguments:
                    params[pname] = _summarise(bound.arguments[pname])
                elif parameter.default is not inspect.Parameter.empty:
                    summary = _summarise(parameter.default)
                    if _plain(summary) and not (isinstance(summary, str) and summary.startswith('<')):
                        defaults[pname] = summary
        from sctidy import __version__
        versions = {'sctidy': __version__}
        root = (getattr(function, '__module__', None) or '').split('.')[0]
        for package in dict.fromkeys(('anndata', root)):
            if not package:
                continue
            distribution = _BACKENDS.get(package, package)
            version = _distribution_version(distribution) or getattr(sys.modules.get(package),
                                                                     '__version__', None)
            if version is not None:
                versions[distribution] = str(version)
        entry = {
            'function': name,
            'module': getattr(function, '__module__', None) or '',
            'input': input_summary if input_summary is not None else _summarise(source),
            'output': _params_json(_summarise(result)),
            'params': _params_json(params),
            'defaults': _params_json(defaults),
            'versions': json.dumps(versions, sort_keys=True),
            'timestamp': datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
            'native': True,          # Methods text: sctidy.core._native.native_sentence
        }
        with _lock:
            _session_counter += 1
            _session.append({'step': _session_counter, **entry})
        _write(result, base, entry, shared=None)
    except Exception as exc:  # history must never break an analysis call
        _last_error = exc


def _history_of(adata):
    if not isinstance(registry.root(adata), dict):
        return {}
    history = registry.section(adata, registry.HISTORY)
    return history if isinstance(history, dict) else {}


def _next_step(history):
    steps = [int(k) for k in history if isinstance(k, str) and k.isdigit()]
    return max(steps, default=0) + 1


def _write(adata, base, entry, shared):
    uns = adata._uns
    if shared is not None and any(uns is u for u in shared):
        uns = dict(uns)  # the result shares the input's uns mapping; detach it
        adata.uns = uns
    # Bind the registry to the backing mapping: assigning through a view's
    # public .uns proxy would materialize the view and emit a warning.
    target = SimpleNamespace(uns=uns)
    if not isinstance(registry.root(target), dict):
        return  # History also skips non-dict mappings accepted by the registry.
    step = _next_step(base)
    history = dict(base)
    history[f'{step:04d}'] = {'step': step, **entry}
    # Replace history as a whole: only a malformed root should skip the write.
    registry.set_field(target, registry.HISTORY, history, on_malformed='skip')


# ------------------------------------------------------------ summarisation

def _summarise(value, depth=0):
    """JSON-compatible, data-free summary of a parameter or result value."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value if len(value) <= MAX_STRING else value[:MAX_STRING] + f'...<str len={len(value)}>'
    if isinstance(value, int):
        return value if abs(value) < 2 ** 63 else f'<int bits={value.bit_length()}>'
    if isinstance(value, float):
        return value
    np = sys.modules.get('numpy')
    if np is not None:
        if isinstance(value, np.ndarray):
            return f'<ndarray shape={tuple(value.shape)} dtype={value.dtype}>'
        if isinstance(value, np.generic):
            item = value.item()
            if isinstance(item, (bool, int, float, str)) or item is None:
                return _summarise(item, depth)
            return f'<{type(value).__name__}>'
    types = _object_types()
    adata = _adata_of(value, types)
    if adata is not None:
        return f'<{type(value).__name__} {adata.n_obs}×{adata.n_vars}>'
    pd = sys.modules.get('pandas')
    if pd is not None:
        if isinstance(value, pd.DataFrame):
            return f'<DataFrame {value.shape[0]}×{value.shape[1]}>'
        if isinstance(value, (pd.Series, pd.Index)):
            return f'<{type(value).__name__} len={len(value)}>'
    sparse = sys.modules.get('scipy.sparse')
    if sparse is not None and sparse.issparse(value):
        return f'<{type(value).__name__} shape={tuple(value.shape)} dtype={value.dtype}>'
    if isinstance(value, (list, tuple, set, frozenset)):
        kind = 'list' if isinstance(value, (list, tuple)) else 'set'
        if depth >= 2 or len(value) > MAX_ITEMS:
            return f'<{kind} len={len(value)}>'
        items = list(value) if kind == 'list' else sorted(value, key=repr)
        out = [_summarise(v, depth + 1) for v in items]
        return out if all(_plain(v) for v in out) else f'<{kind} len={len(value)}>'
    if isinstance(value, dict):
        if depth >= 2 or len(value) > MAX_ITEMS:
            return f'<dict len={len(value)}>'
        out = {}
        for key, item in value.items():
            if not isinstance(key, (str, int, float, bool)) and key is not None:
                return f'<dict len={len(value)}>'
            out[str(key)] = _summarise(item, depth + 1)
        return out
    if callable(value):
        return f'<callable {getattr(value, "__qualname__", getattr(value, "__name__", type(value).__name__))}>'
    return f'<{type(value).__name__}>'


def _plain(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, list):
        return all(_plain(v) for v in value)
    if isinstance(value, dict):
        return all(_plain(v) for v in value.values())
    return False


def _params_json(params):
    """Bounded JSON text of a summarised value (dict for params/defaults)."""
    text = json.dumps(params, sort_keys=True, ensure_ascii=False, default=str)
    if len(text) <= MAX_PARAMS_CHARS:
        return text
    if not isinstance(params, dict):
        return json.dumps(f'<{type(params).__name__} truncated>')
    reduced = {}
    for key, value in params.items():
        item = json.dumps(value, ensure_ascii=False, default=str)
        reduced[key] = value if len(item) <= MAX_STRING else f'<{type(value).__name__} truncated>'
    text = json.dumps(reduced, sort_keys=True, ensure_ascii=False, default=str)
    if len(text) <= MAX_PARAMS_CHARS:
        return text
    keys = sorted(reduced)[:MAX_ITEMS]
    return json.dumps({'_truncated': len(params), 'keys': [k[:MAX_STRING] for k in keys]},
                      sort_keys=True, ensure_ascii=False)[:MAX_PARAMS_CHARS]


# ----------------------------------------------------------------- versions

@functools.lru_cache(maxsize=None)
def _distribution_version(name):
    try:
        return _metadata.version(name)
    except Exception:
        return None


@functools.lru_cache(maxsize=None)
def _module_tree(path):
    try:
        with open(path, encoding='utf-8') as handle:
            return ast.parse(handle.read())
    except (OSError, SyntaxError, ValueError):
        return None


def _imported(nodes, package_module=None):
    """Top-level names and sctidy submodules imported by ``nodes``."""
    names, submodules = set(), set()
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split('.')[0])
                if alias.name.startswith('sctidy.'):
                    submodules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level and package_module:
                base = package_module.rsplit('.', node.level)[0]
                module = base + ('.' + node.module if node.module else '')
            else:
                module = node.module or ''
            names.add(module.split('.')[0])
            if module.startswith('sctidy.'):
                submodules.add(module)
            elif module == 'sctidy':
                submodules.update(f'sctidy.{a.name}' for a in node.names)
        elif isinstance(node, ast.Call):
            # String-named lazy imports, e.g. _require_backend('scanpy', 'umap').
            callee = getattr(node.func, 'id', getattr(node.func, 'attr', ''))
            if callee in ('_require_backend', 'import_module'):
                names.update(a.value.split('.')[0] for a in node.args
                             if isinstance(a, ast.Constant) and isinstance(a.value, str))
    return names, submodules


def _module_path(module):
    if not module.startswith('sctidy.'):
        return None
    path = os.path.join(_PACKAGE_DIR, *module.split('.')[1:]) + '.py'
    return path if os.path.isfile(path) else None


def _top_level_imports(tree):
    nodes = []
    for statement in tree.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        nodes.extend(ast.walk(statement))
    return nodes


def _find_def(tree, name, line):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            if first == line or node.lineno == line:
                return node
    return None


@functools.lru_cache(maxsize=None)
def _backend_distributions(function):
    """Distribution names of the scientific backends imported by ``function``'s code."""
    target = inspect.unwrap(function)
    module = getattr(target, '__module__', '') or ''
    tree = _module_tree(_module_path(module)) if module.startswith('sctidy.') else None
    names = {'anndata'}
    if tree is not None:
        top, _ = _imported(_top_level_imports(tree), module)
        names |= top
        code = getattr(target, '__code__', None)
        node = _find_def(tree, target.__name__, code.co_firstlineno) if code is not None else None
        if node is not None:
            body, lazy = _imported(ast.walk(node), module)
            names |= body
            for submodule in lazy:  # facades import their module function lazily
                sub_tree = _module_tree(_module_path(submodule)) if _module_path(submodule) else None
                if sub_tree is not None:
                    names |= _imported(ast.walk(sub_tree), submodule)[0]
    return tuple(sorted({_BACKENDS[n] for n in names if n in _BACKENDS}))


def _versions_json(function):
    from sctidy import __version__
    versions = {'sctidy': __version__}
    for name in _backend_distributions(function):
        version = _distribution_version(name)
        if version is not None:
            versions[name] = version
    return json.dumps(versions, sort_keys=True)


# --------------------------------------------------------------- public API

def _require_adata(data):
    adata = _adata_of(data, _object_types())
    if adata is None:
        raise TypeError('data must be an AnnData or sctidy_object')
    return adata


def _loads(text):
    try:
        return json.loads(text) if isinstance(text, str) else {}
    except ValueError:
        return {}


def _jsonable(value):
    """Plain Python form of values coerced by h5ad (arrays, numpy scalars)."""
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _loads_output(value):
    """Decode a stored output summary; older entries stored it without JSON."""
    if value is None:
        return None
    if not isinstance(value, str):
        value = json.dumps(_jsonable(value), sort_keys=True, ensure_ascii=False, default=str)
    try:
        return json.loads(value)
    except ValueError:
        return value  # older plain-string summary such as '<AnnData 3×2>'


def _frame(rows):
    import pandas as pd
    records = []
    for row in rows:
        record = {c: row.get(c) for c in _COLUMNS}
        record['step'] = int(record['step']) if record['step'] is not None else None
        record['params'] = _loads(record['params'])
        record['defaults'] = _loads(record['defaults'])
        record['versions'] = _loads(record['versions'])
        record['output'] = _loads_output(record['output'])
        for column in ('function', 'module', 'input', 'timestamp'):
            record[column] = '' if record[column] is None else str(record[column])
        records.append(record)
    return pd.DataFrame.from_records(records, columns=_COLUMNS)


def _stored_entries(adata):
    history = _history_of(adata)
    keys = sorted((k for k in history if isinstance(k, str) and k.isdigit()), key=int)
    rows = []
    for key in keys:
        value = history[key]
        if isinstance(value, dict):
            rows.append({**value, 'step': value.get('step', int(key))})
    return rows


def get_history(data):
    """Return the recorded analysis history of ``data`` as a DataFrame (one row per step).

    Columns: ``step``, ``function`` (the called name, e.g. a facade method),
    ``module``, ``input``, ``output`` (decoded summary), ``params`` (dict of
    explicit non-default parameters), ``defaults`` (dict of effective default
    values), ``versions`` (dict of package versions) and ``timestamp``
    (UTC ISO 8601). ``data`` is not modified.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object``.

    Returns
    -------
    ``pandas.DataFrame``, one row per step, with columns ``step``, ``function`` (called name, e.g.
    a facade method), ``module``, ``input``, ``output`` (decoded summary), ``params`` (dict of
    explicit non-default parameters), ``defaults`` (dict of effective default values), ``versions``
    (dict of package versions) and ``timestamp`` (UTC ISO 8601).

    Examples
    --------
    >>> from sctidy.core.history import get_history
    >>> history = get_history(obj)
    """
    adata = _require_adata(data)
    from sctidy.core._native import pending
    return _frame(_stored_entries(adata) + pending(adata))


def session_history():
    """Return the bounded in-memory log of recorded top-level calls of this process.

    Returns
    -------
    ``pandas.DataFrame`` with the columns of ``get_history``.

    Examples
    --------
    >>> from sctidy.core.history import session_history
    >>> log = session_history()
    """
    with _lock:
        rows = list(_session)
    return _frame(rows)


def clear_session_history():
    """Empty the in-memory session log; object histories are unaffected.

    Returns
    -------
    ``None``.

    Examples
    --------
    >>> from sctidy.core.history import clear_session_history
    >>> clear_session_history()
    """
    global _session_counter
    with _lock:
        _session.clear()
        _session_counter = 0


def methods_text(data=None, *, session=False):
    """Return an English Methods paragraph block with a References section.

    ``data`` (AnnData/sctidy_object) describes its stored history;
    ``session=True`` (with ``data=None``) describes the session log instead.
    The text depends only on the recorded steps (functions, parameters and
    versions), never on timestamps.

    Parameters
    ----------
    data : default None
        ``AnnData`` or ``sctidy_object`` whose stored history is described; required unless
        ``session=True``.
    session : default False
        Bool; ``True`` (with ``data=None``) describes the session log instead.

    Returns
    -------
    ``str`` Methods text.

    Examples
    --------
    >>> from sctidy.core.history import methods_text
    >>> text = methods_text(obj)
    """
    if not isinstance(session, bool):
        raise TypeError('session must be bool')
    if session:
        if data is not None:
            raise ValueError('pass either data or session=True, not both')
        with _lock:
            rows = list(_session)
        species = None
    else:
        if data is None:
            raise ValueError('data is required unless session=True')
        adata = _require_adata(data)
        from sctidy.core._native import pending
        rows = _stored_entries(adata) + pending(adata)
        from sctidy.core._species import recorded_species
        species = recorded_species(adata)
    from sctidy.core._methods_registry import compose
    return compose([{**row, 'call': _methods_name(row),
                     'params': _loads(row.get('params')),
                     'defaults': _loads(row.get('defaults')),
                     'versions': _loads(row.get('versions'))} for row in rows], species=species)


#: Facade modules as recorded before the subpackage layout (histories saved by 0.5.x).
_FORMER_FACADE_MODULES = {'sctidy.sc_tidy_object': 'sctidy.core.tidy_object',
                          'sctidy.sc_tidy_dict': 'sctidy.core.tidy_dict'}


@functools.lru_cache(maxsize=None)
def _delegate(module, qualname):
    """Public module function a facade method delegates to, read from its source.

    The method body's ``from sctidy.<module> import <name>`` imports are matched
    with its calls; the call assigned to ``result`` wins, else the first call.
    Returns None when the method does not delegate to a public module function.
    """
    if '.' not in qualname:
        return None
    module = _FORMER_FACADE_MODULES.get(module, module)
    path = _module_path(module) if isinstance(module, str) else None
    tree = _module_tree(path) if path else None
    if tree is None:
        return None
    owner, _, method = qualname.rpartition('.')
    node = None
    for statement in tree.body:
        if isinstance(statement, ast.ClassDef) and statement.name == owner:
            node = next((item for item in statement.body
                         if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                         and item.name == method), None)
    if node is None:
        return None
    imported = {}
    for item in ast.walk(node):
        if isinstance(item, ast.ImportFrom) and (item.module or '').startswith('sctidy') and not item.level:
            for alias in item.names:
                if not alias.name.startswith('_'):
                    imported[alias.asname or alias.name] = alias.name
    calls, preferred = [], None
    for item in ast.walk(node):
        if isinstance(item, ast.Call) and isinstance(item.func, ast.Name) and item.func.id in imported:
            calls.append((item.lineno, item.col_offset, imported[item.func.id]))
        if (isinstance(item, ast.Assign) and isinstance(item.value, ast.Call)
                and isinstance(item.value.func, ast.Name) and item.value.func.id in imported
                and any(isinstance(t, ast.Name) and t.id == 'result' for t in item.targets)):
            preferred = imported[item.value.func.id]
    if preferred is not None:
        return preferred
    return min(calls)[2] if calls else None


def _methods_name(row):
    """Name used in Methods prose: the delegated module function of a facade call."""
    function = str(row.get('function') or '')
    try:
        return _delegate(row.get('module'), function) or function
    except Exception:
        return function
