"""Generate reviewable patches for direct method delegates from function definitions."""
import ast
import difflib
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
# The graph method requires a reduction. The history method excludes session mode.
MANUAL = {
    'learn_monocle3_graph', 'methods_text',
    # Best-effort wrappers: **kwargs forwards to another function; **removed rejects
    # former doublet arguments, so the method signatures cannot be generated from the
    # module function alone.
    'infer_cellchat_native', 'run_samples_integration',
}
# Module-specific spellings already used by the wrappers.
LOCAL_DEFAULTS = {
    'np.inf': "float('inf')", '-np.inf': "float('-inf')", '1024 ** 3': '1073741824',
}


def _options(function, tree):
    """Translate module-local defaults without importing or executing package code."""
    args = function.args
    if (not args.args or args.posonlyargs or args.vararg or args.kwarg
            or len(args.defaults) == len(args.args)):
        raise ValueError(f'{function.name} needs a manual forwarding contract')
    args.args[0] = ast.arg(arg='self')
    constants = {node.targets[0].id: node.value for node in tree.body
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    for defaults in (args.defaults, args.kw_defaults):
        for i, value in enumerate(defaults):
            if value is None:
                continue
            if isinstance(value, ast.Name) and value.id in constants:
                defaults[i] = ast.Constant(value=ast.literal_eval(constants[value.id]))
            elif ast.unparse(value) in LOCAL_DEFAULTS:
                defaults[i] = ast.parse(LOCAL_DEFAULTS[ast.unparse(value)], mode='eval').body
            elif any(isinstance(n, ast.Name) for n in ast.walk(value)):
                raise ValueError(f'{function.name} needs a local default for {ast.unparse(value)}')
    return args


def generate(source, cls, root=ROOT):
    """Return updated source and the methods checked. Preserve custom method bodies."""
    lines = source.splitlines(keepends=True)
    klass = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == cls)
    checked = []
    for method in reversed(klass.body):
        if not isinstance(method, ast.FunctionDef) or method.name in MANUAL:
            continue
        if len(method.body) != 3 or ast.get_docstring(method) is None:
            continue
        doc, imp, ret = method.body
        if not (isinstance(imp, ast.ImportFrom) and (imp.module or '').startswith('sctidy.')
                and len(imp.names) == 1 and imp.names[0].name == method.name and not imp.names[0].asname
                and isinstance(ret, ast.Return) and isinstance(ret.value, ast.Call)
                and ast.unparse(ret.value.func) == method.name
                and [ast.unparse(a) for a in ret.value.args] == ['self']):
            continue
        path = root.joinpath(*imp.module.split('.')).with_suffix('.py')
        tree = ast.parse(path.read_text(encoding='utf-8'))
        target = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == method.name)
        args = _options(target, tree)
        checked.append(method.name)
        names = [a.arg for a in args.args[1:] + args.kwonlyargs]
        actual = {kw.arg: ast.unparse(kw.value) for kw in ret.value.keywords}
        if actual != {name: name for name in names}:
            pairs = ''.join(f',\n            {name}={name}' for name in names)
            lines[ret.lineno - 1:ret.end_lineno] = [f'        return {method.name}(self{pairs})\n']
        if ast.unparse(args) != ast.unparse(method.args):
            result = f' -> {ast.unparse(method.returns)}' if method.returns else ''
            lines[method.lineno - 1:doc.lineno - 1] = [
                f'    def {method.name}({ast.unparse(args)}){result}:\n']
    updated = ''.join(lines)
    compile(updated, '<generated methods>', 'exec')
    return updated, checked


def main():
    changed = False
    for kind in ('object', 'dict'):
        path = f'sctidy/core/tidy_{kind}.py'
        source = (ROOT / path).read_text(encoding='utf-8')
        updated, checked = generate(source, f'sctidy_{kind}')
        print(f'{path} checked {len(checked)} direct methods', file=sys.stderr)
        if updated != source:
            changed = True
            sys.stdout.writelines(difflib.unified_diff(
                source.splitlines(True), updated.splitlines(True), f'a/{path}', f'b/{path}'))
    return int(changed)


if __name__ == '__main__':
    sys.exit(main())
