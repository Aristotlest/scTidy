"""Synthetic regressions for missing-color validation before Axes creation."""
import importlib
from pathlib import Path
import pickle
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class InvalidMissingColorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.ad = importlib.import_module('anndata')
            cls.np = importlib.import_module('numpy')
            importlib.import_module('pandas')
            importlib.import_module('scipy.sparse')
            cls.mpl = importlib.import_module('matplotlib')
        except ImportError as exc:
            raise unittest.SkipTest(f'Plot dependencies unavailable: {exc}') from exc
        cls.mpl.use('Agg')  # Test-only; implementation must not change rcParams.
        cls.plt = importlib.import_module('matplotlib.pyplot')
        cls.v = importlib.import_module('sctidy.plotting.visualization')

    def setUp(self):
        self.existing = set(self.plt.get_fignums())
        self.a = self.ad.AnnData(self.np.array([[0.], [self.np.nan], [2.]]))
        self.a.obsm['rep'] = self.np.arange(6, dtype=float).reshape(3, 2)
        self.a.obs['numeric'] = [0., self.np.nan, 2.]
        self.a.obs['discrete'] = ['a', None, 'b']
        self.a.obs['group'] = ['a', 'a', 'b']
        self.a.obs['all_missing'] = self.np.nan
        self.a.layers['saved'] = self.a.X.copy()
        self.a.raw = self.a.copy()

    def tearDown(self):
        for number in set(self.plt.get_fignums()) - self.existing:
            self.plt.close(number)

    def _calls(self):
        for color in (None, 'numeric', 'discrete', 'all_missing'):
            yield f'embedding {color!r}', self.v.plot_embedding, dict(color=color)
        for source in ('X', 'layer:saved', 'raw'):
            yield f'feature {source}', self.v.plot_feature, dict(source=source, feature='0')

    def _assert_rejected(self, na_color, ax=None):
        before_figures = self.plt.get_fignums()
        before_data = pickle.dumps(self.a)
        before_rc = dict(self.mpl.rcParams)
        before_collections = tuple(ax.collections) if ax is not None else ()
        before_offsets = [artist.get_offsets().copy() for artist in before_collections]
        for name, plot, options in self._calls():
            with self.subTest(plot=name, na_color=na_color, provided_axes=ax is not None):
                with self.assertRaises(ValueError):
                    plot(self.a, reduction='rep', na_color=na_color, ax=ax, **options)
                self.assertEqual(self.plt.get_fignums(), before_figures)
                if ax is not None:
                    self.assertEqual(tuple(ax.collections), before_collections)
                    for artist, offsets in zip(ax.collections, before_offsets):
                        self.np.testing.assert_array_equal(artist.get_offsets(), offsets)
                self.assertEqual(pickle.dumps(self.a), before_data)
                self.assertEqual(dict(self.mpl.rcParams), before_rc)

    def test_explicit_none_rejected_before_new_figure(self):
        self._assert_rejected(None)

    def test_explicit_none_preserves_provided_axes_collections(self):
        _, ax = self.plt.subplots()
        ax.scatter([9.], [8.], color='red')
        self._assert_rejected(None, ax=ax)

    def test_other_invalid_color_still_rejected_before_new_figure(self):
        self._assert_rejected('not-a-color')

    def test_other_invalid_color_preserves_provided_axes_collections(self):
        _, ax = self.plt.subplots()
        ax.scatter([9.], [8.], color='red')
        self._assert_rejected('not-a-color', ax=ax)

    def test_transparent_color_string_remains_valid(self):
        for name, plot, options in self._calls():
            with self.subTest(plot=name):
                figure = plot(self.a, reduction='rep', na_color='none', **options)
                ax, = figure.draw(show=False).axes
                self.assertEqual(len(ax.collections), 1)


if __name__ == '__main__':
    unittest.main()
