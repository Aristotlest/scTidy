"""df.peek(): sctidy attaches object_display.peek to pandas DataFrame/Series without eager imports."""
import contextlib
import io
import subprocess
import sys
import unittest
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def run(code):
    done = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


class PandasPeekMethodTests(unittest.TestCase):
    def test_same_output_as_function(self):
        import sctidy  # noqa: F401  (pandas already imported -> registered at import)
        from sctidy.core.object_display import peek
        df = pd.DataFrame({'a': [1, 2, 3], 'b': ['x', 'y', None], 'c': pd.Categorical(['u', 'v', 'u'])})
        for args, kwargs in [((), {}), ((2,), {}), ((), {'n': 1, 'width': 40})]:
            method, function = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(method):
                self.assertIs(df.peek(*args, **kwargs), df)
            with contextlib.redirect_stdout(function):
                peek(df, n=args[0] if args else kwargs.get('n', 10), width=kwargs.get('width', 100))
            self.assertEqual(method.getvalue(), function.getvalue())
            self.assertIn('int', method.getvalue())
        series = io.StringIO()
        with contextlib.redirect_stdout(series):
            self.assertIsInstance(df['b'].peek(), pd.Series)
        self.assertIn('str', series.getvalue())
        with self.assertRaises(ValueError):
            df.peek(0)

    def test_registration_order_and_light_root_import(self):
        # pandas loaded before sctidy: available right after import
        self.assertEqual(run('import pandas as pd, sctidy; print(hasattr(pd.DataFrame, "peek"))'), 'True')
        # sctidy first: the root import stays light and registers on first top-level use
        out = run('import sys, sctidy\n'
                  'print("pandas" in sys.modules, "anndata" in sys.modules)\n'
                  'import pandas as pd\n'
                  'sctidy.load_samples\n'
                  'print(hasattr(pd.DataFrame, "peek"), hasattr(pd.Series, "peek"), hasattr(pd.DataFrame, "f_filter"))')
        self.assertEqual(out.splitlines(), ['False False', 'True True True'])
        # sctidy_object use registers it too
        out = run('import pandas as pd\nfrom sctidy.core.tidy_object import sctidy_object\n'
                  'print(hasattr(pd.DataFrame, "peek"))')
        self.assertEqual(out, 'True')

    def test_existing_attribute_not_replaced(self):
        out = run('import warnings\nimport pandas as pd\npd.DataFrame.peek = lambda self: "other"\n'
                  'with warnings.catch_warnings(record=True) as w:\n'
                  '    warnings.simplefilter("always")\n'
                  '    import sctidy\n'
                  'print(pd.DataFrame().peek(), any("already has a peek" in str(x.message) for x in w))')
        self.assertEqual(out, 'other True')

    def test_existing_f_verb_not_replaced(self):
        out = run('import warnings\nimport pandas as pd\npd.DataFrame.f_filter = lambda self, *a: "other"\n'
                  'with warnings.catch_warnings(record=True) as w:\n'
                  '    warnings.simplefilter("always")\n'
                  '    import sctidy\n'
                  'df = pd.DataFrame({"a": [1, 2]})\n'
                  'print(df.f_filter("a > 1"), len(df.arrange("a")),\n'
                  '      any("already has f_filter" in str(x.message) for x in w))')
        self.assertEqual(out, 'other 2 True')


class PeekChainAndNameTests(unittest.TestCase):
    def test_peek_returns_input_and_positional_n(self):
        import sctidy  # noqa: F401
        from sctidy.core.object_display import peek
        df = pd.DataFrame({'a': [3, 1, 2], 'g': list('xyx')})
        one, two = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(one):
            out = df.peek(2).arrange('a').peek(1)
        self.assertIsInstance(out, pd.DataFrame)
        self.assertEqual(out['a'].tolist(), [1, 2, 3])
        self.assertEqual(one.getvalue().count('shape: (3, 2)'), 2)
        with contextlib.redirect_stdout(two):
            self.assertIs(peek(df, 2), df)
        self.assertIn('# 1 more rows', two.getvalue())

    def test_colnames_and_rownames(self):
        import sctidy  # noqa: F401
        from sctidy.core import verbs
        df = pd.DataFrame({'sample_id': ['s1', 's2'], 'nCount_RNA': [5, 6]}, index=['c1', 'c2'])
        self.assertEqual(df.colnames, ['sample_id', 'nCount_RNA'])
        self.assertEqual(df.rownames, ['c1', 'c2'])
        self.assertEqual(verbs.colnames(df), df.colnames)
        self.assertEqual(verbs.rownames(df), df.rownames)
        self.assertIsInstance(df.colnames, list)
        with self.assertRaises(AttributeError):
            df.colnames = ['x', 'y']
        with self.assertRaises(TypeError):
            verbs.colnames(df['sample_id'])
        self.assertFalse(hasattr(pd.Series, 'colnames'))

    def test_type_and_shape_properties(self):
        import anndata as ad
        import numpy as np
        import sctidy  # noqa: F401
        from sctidy.core.tidy_dict import sctidy_dict
        from sctidy.core.tidy_object import sctidy_object
        a = ad.AnnData(np.ones((3, 2)), obs=pd.DataFrame({'type': ['x', 'y', 'x']}, index=['c1', 'c2', 'c3']))
        obj = sctidy_object(a, validate=False)
        samples = sctidy_dict(S1=obj)
        self.assertEqual((obj.type, samples.type, obj.metadata.type), ('sctidy_object', 'sctidy_dict', 'DataFrame'))
        self.assertEqual(obj.shape, (3, 2))
        self.assertEqual(obj.metadata.shape, (3, 1))
        self.assertIsInstance(obj.metadata.shape, tuple)
        for value in (obj, samples, pd.DataFrame({'a': [1]})):
            with self.assertRaises(AttributeError):
                value.type = 'other'
        self.assertEqual(samples, {'S1': obj})            # still a plain dict
        self.assertNotIn('type', samples)
        self.assertFalse(hasattr(pd.Series, 'type'))
        # a column named 'type' is still reachable by name and in verb expressions
        self.assertEqual(obj.metadata['type'].tolist(), ['x', 'y', 'x'])
        self.assertEqual(obj.metadata.f_filter("type == 'x'").rownames, ['c1', 'c3'])
        self.assertEqual(obj.metadata.mutate(is_x="type == 'x'")['is_x'].tolist(), [True, False, True])
        self.assertEqual(obj.filter("type == 'y'").shape, (1, 2))

    def test_colnames_through_sc_tidy_dict_metadata(self):
        import anndata as ad
        import numpy as np
        from sctidy.core.tidy_dict import sctidy_dict
        from sctidy.core.tidy_object import sctidy_object
        a = ad.AnnData(np.ones((2, 1)), obs=pd.DataFrame({'sample_id': ['S1', 'S1']}, index=['c1', 'c2']))
        cleaned = sctidy_dict(CC_1=sctidy_object(a, validate=False))
        self.assertEqual(cleaned.get('CC_1').metadata.colnames, ['sample_id'])
        self.assertEqual(cleaned.get('CC_1').metadata.rownames, ['c1', 'c2'])


class PeekJupyterDisplayTests(unittest.TestCase):
    """In IPython the frame peek returns is not displayed again under the printed table."""

    def test_ipython_shows_only_the_peek_table(self):
        code = r"""
import contextlib, io
from IPython.testing.globalipapp import start_ipython
ip = start_ipython()
ip.run_cell("import numpy as np, anndata as ad, pandas as pd, sctidy; df = pd.DataFrame({'a': [1, 2]}); "
            "obj = sctidy.sctidy_object(ad.AnnData(np.ones((2, 2), dtype='float32'), obs=df.set_index(df['a'].astype(str))))")
shown = []
ip.displayhook.write_format_data = lambda data, md=None: shown.append(1)
cases = ["df.peek()", "from sctidy.core.object_display import peek\npeek(df, 1)", "df['a'].peek()",
         "def f(x):\n    return x.peek()\nf(df)", "df.peek()\ndf", "df.peek().mutate(b='a + 1')", "df",
         "df.peek(), df['a'].peek()", "[df.peek(), df.peek(1)]", "df.peek(), df.shape",
         "obj.peek(1)", "obj.peek(1)\nobj"]
for code in cases:
    shown.clear(); out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ip.run_cell(code)
    print(int('shape:' in out.getvalue()), len(shown))
for name in ('df', 'obj'):
    assert '_sctidy_shown_codes' not in vars(ip.user_ns[name])
ip.run_cell('from sctidy.core.object_display import glimpse').raise_error()
shown.clear()
with contextlib.redirect_stdout(io.StringIO()):
    ip.run_cell('glimpse(df)').raise_error()
assert not shown and '_sctidy_shown_codes' not in vars(ip.user_ns['df'])
for expr in ('[[df.peek()]]', '((glimpse(df),),)', '[df.peek(), (glimpse(df),)]',
             '(glimpse(df), [df.peek(), 1])'):
    shown.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        ip.run_cell(expr).raise_error()
    assert len(shown) == 1, expr
"""
        done = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        rows = [line for line in done.stdout.splitlines() if line[:1] in '01' and len(line) == 3]
        # (table printed, cell value displayed): peek alone -> table only; a later `df`, a chain
        # ending in another frame, and plain `df` are still displayed. A tuple or list of peek
        # results shows only the tables; one with another value is displayed. sctidy_object.peek
        # shows only its table, and a later `obj` is displayed.
        self.assertEqual(rows, ['1 0', '1 0', '1 0', '1 0', '1 1', '1 1', '0 1',
                                '1 0', '1 0', '1 1', '1 0', '1 1'])

    def test_legacy_peek_hook_is_not_wrapped_again(self):
        code = r"""
import importlib
from IPython.testing.globalipapp import start_ipython
ip = start_ipython()
ip.run_cell('import pandas as pd, sctidy; df = pd.DataFrame({"a": [1]}); df.peek()').raise_error()
# Keep the installed wrapper and callback, but simulate the marker from before plotting shared it.
legacy = type(ip.displayhook)
legacy._sctidy_peek_hook = True
del legacy._sctidy_shown_hook
from sctidy.core import object_display
importlib.reload(object_display)
shown = []
ip.displayhook.write_format_data = lambda data, md=None: shown.append(data)
ip.run_cell('df.peek()').raise_error()
assert not shown
ip.run_cell('1 + 1').raise_error()
assert type(ip.displayhook) is legacy
print('ordinary', len(shown))
"""
        done = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT,
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('ordinary 1', done.stdout)

    def test_plain_python_unaffected(self):
        from sctidy.core.object_display import peek
        df = pd.DataFrame({'a': [1]})
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIs(peek(df), df)
        # peek never imports IPython itself
        last = run('import pandas as pd, sctidy, sys\n'
                   'pd.DataFrame({"a": [1]}).peek()\n'
                   'print("IPython" in sys.modules)').splitlines()[-1]
        self.assertEqual(last, 'False')


if __name__ == '__main__':
    unittest.main()
