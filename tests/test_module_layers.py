"""Import direction between the scTidy subpackages (static AST check, no imports executed).

Every module lives in a subpackage of ``sctidy``; each subpackage has a level in ``LEVELS``.
A module may import (at module level or inside a function) only from its own subpackage
or from a subpackage of a lower level, so the subpackages form an acyclic graph:

    0  _utils                 dependency-free helpers (checks, typing, tables, package paths)
    1  _r                     ports of R numerical routines
    2  core, _kernels         sctidy_object / sctidy_dict, tidy verbs, history, metadata; shared kernels
    3  pp, plotting, integration
    4  qc, stats, clustering, annotation, trajectory, spatial
    5  io, regulon
    6  fastq, communication, workflows

The one exception is ``FACADE``: methods of ``sctidy_object`` / ``sctidy_dict`` forward to the
analysis functions and import them inside the method body, so these two modules may import
any subpackage lazily. Imports under ``if TYPE_CHECKING:`` never run and are not counted.
See docs/MODULE_LAYERS.md.
"""
import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / 'sctidy'

LEVELS = {
    '_utils': 0,
    '_r': 1, 'resources': 1,
    'core': 2, '_kernels': 2,
    'pp': 3, 'plotting': 3, 'integration': 3,
    'qc': 4, 'stats': 4, 'clustering': 4, 'annotation': 4, 'trajectory': 4, 'spatial': 4,
    'io': 5, 'regulon': 5,
    'fastq': 6, 'communication': 6, 'workflows': 6,
}
FACADE = {'core.tidy_object', 'core.tidy_dict'}   # may import any subpackage inside a method


def _modules():
    """{dotted module name below sctidy: path} of every module in a listed subpackage."""
    return {'.'.join(p.relative_to(PACKAGE).with_suffix('').parts): p
            for p in sorted(PACKAGE.rglob('*.py'))
            if p.relative_to(PACKAGE).parts[0] in LEVELS and '__pycache__' not in p.parts}


def _imports(path):
    """{(imported subpackage, lazy)} of one file; lazy = inside a function body."""
    found = set()

    def walk(node, lazy):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.If) and getattr(child.test, 'id', None) == 'TYPE_CHECKING':
                continue                     # read by type checkers only, never executed
            inner = lazy or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            if isinstance(child, ast.ImportFrom):
                assert child.level == 0, f'{path}: use absolute sctidy imports'
                parts = (child.module or '').split('.')
                if parts[0] == 'sctidy':
                    names = parts[1:2] or [a.name for a in child.names]
                    found.update((name, lazy) for name in names)
            elif isinstance(child, ast.Import):
                found.update((a.name.split('.')[1], lazy) for a in child.names
                             if a.name.startswith('sctidy.'))
            walk(child, inner)

    walk(ast.parse(path.read_text(encoding='utf-8')), False)
    return found


def test_every_module_is_in_a_listed_subpackage():
    top = sorted(p.name for p in PACKAGE.glob('*.py') if p.name != '__init__.py')
    assert top == [], f'modules outside the subpackages: {top}'
    packages = sorted(p.name for p in PACKAGE.iterdir()
                      if p.is_dir() and (p / '__init__.py').exists() and p.name != '_vendor')
    assert packages == sorted(LEVELS)


def test_imports_point_to_the_same_or_a_lower_level():
    violations = []
    for module, path in _modules().items():
        package = module.split('.')[0]
        for target, lazy in _imports(path):
            if target not in LEVELS or target == package or LEVELS[target] < LEVELS[package]:
                continue
            if lazy and module in FACADE:
                continue
            violations.append(f"{module} -> {target}{' (lazy)' if lazy else ''}")
    assert not violations, 'upward or same-level imports:\n' + '\n'.join(sorted(violations))


# Vendored ports may use the shared numerical layers below them, never an analysis subpackage.
VENDOR_MAY_IMPORT = {'_utils', '_r', '_kernels', '_vendor'}


def test_vendored_code_imports_only_the_numerical_layers():
    violations = []
    for path in sorted((PACKAGE / '_vendor').rglob('*.py')):
        if '__pycache__' in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            # Vendored packages keep their relative imports (level > 0, inside the package).
            names = ([node.module or ''] if isinstance(node, ast.ImportFrom) and not node.level
                     else [a.name for a in node.names] if isinstance(node, ast.Import) else [])
            for name in names:
                parts = name.split('.')
                if parts[0] == 'sctidy' and len(parts) > 1 and parts[1] not in VENDOR_MAY_IMPORT:
                    violations.append(f'{path.relative_to(PACKAGE)}:{node.lineno} -> {name}')
    assert not violations, 'vendored code imports an analysis subpackage:\n' + '\n'.join(violations)


def test_facade_does_not_import_upward_at_module_level():
    for module in FACADE:
        path = PACKAGE.joinpath(*module.split('.')).with_suffix('.py')
        upward = {t for t, lazy in _imports(path)
                  if not lazy and t in LEVELS and LEVELS[t] > LEVELS['core']}
        assert not upward, f'{module} imports {sorted(upward)} at module level'


def test_test_directories_mirror_the_subpackages():
    tests = Path(__file__).resolve().parent
    directories = sorted(p.name for p in tests.iterdir() if (p / '__init__.py').is_file())
    assert set(directories) <= set(LEVELS), sorted(set(directories) - set(LEVELS))


# Documented public entry points that keep a name defined in a private module.
PUBLIC_REEXPORTS = {
    ('communication.cellchat', 'import_cellchat_db'),
    ('communication.cellchat', 'select_cellchat_resource'),
    ('io.object_io', 'standardize_column_names'),
    ('io.object_io', 'ColumnsRenamedWarning'),
    ('pp.cell_cycle', 'CC_GENES_2019_MOUSE'),
}


def _module_level_imports(path):
    """{bound name: source module below sctidy} of the module-level `from sctidy... import`s."""
    bound = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('sctidy.'):
            for alias in node.names:
                bound[alias.asname or alias.name] = node.module.removeprefix('sctidy.')
    return bound


def test_names_are_imported_from_the_module_that_defines_them():
    """No import reaches a helper through a module that only imported it (no re-export chains)."""
    modules = _modules()
    bound = {name: _module_level_imports(path) for name, path in modules.items()}
    roots = [PACKAGE, PACKAGE.parent / 'tests', PACKAGE.parent / 'scripts', PACKAGE.parent / 'examples']
    chained = []
    for path in (p for root in roots for p in sorted(root.rglob('*.py')) if '__pycache__' not in p.parts):
        if '_vendor' in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('sctidy.'):
                source = node.module.removeprefix('sctidy.')
                for alias in node.names:
                    if alias.name in bound.get(source, {}) and (source, alias.name) not in PUBLIC_REEXPORTS:
                        chained.append(f'{path.relative_to(PACKAGE.parent)}:{node.lineno} {source}.{alias.name}'
                                       f' -> {bound[source][alias.name]}')
    assert not chained, chained

