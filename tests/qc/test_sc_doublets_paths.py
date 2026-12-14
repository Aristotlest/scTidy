"""Validation, atomicity, and removal path coverage; synthetic only."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd

from tests.qc.test_sc_doublets import synthetic
from sctidy.qc.doublets import run_scrublet, remove_doublets, _labels, _object, _per_library
from sctidy.core.tidy_object import sctidy_object


class DoubletPathTests(unittest.TestCase):
    def test_input_validation(self):
        a = synthetic(4)
        base = dict(source='X', library_column='library')
        for opts in [dict(overwrite=1), dict(n_prin_comps=True),
                     dict(min_cells=0), dict(random_seed=-1), dict(random_seed=2**32), dict(n_neighbors=0),
                     dict(sim_doublet_ratio=0), dict(sim_doublet_ratio=True),
                     dict(expected_doublet_rate=True), dict(expected_doublet_rate=1),
                     dict(threshold=-1), dict(threshold=float('nan')),
                     dict(library_column=''), dict(library_column='absent'),
                     dict(inplace=1), dict(expected_doublet_rate={'bad': .1})]:
            with self.subTest(opts=opts), self.assertRaises((TypeError, ValueError)):
                run_scrublet(a, **(base | opts))
        for labels in [['a', 1], [''], [True], [None], [1.5]]:
            with self.assertRaises(ValueError):
                _labels(labels, 'test')
        np.testing.assert_array_equal(_labels([1, 2.0], 'test'), [1, 2])
        with self.assertRaises(TypeError):
            _object(object(), False)
        with self.assertRaises(ValueError):
            _object(a[:2], True)
        with self.assertRaises(ValueError):
            _per_library(.0, [], 'rate')
        for root in [{'scrublet': 'bad'}, {'scrublet': {}}]:
            b = a.copy()
            b.uns['sctidy'].update(root)
            with self.assertRaises(ValueError):
                run_scrublet(b, **base)
        b = a.copy()
        b.obs['scrublet_score'] = 0
        with self.assertRaises(ValueError):
            run_scrublet(b, **base)
        b.obs['scrublet_class'] = 'L'
        for col in ['scrublet_class', 'scrublet_score']:
            with self.assertRaises(ValueError):
                run_scrublet(b, source='X', library_column=col, overwrite=True)
        with self.assertRaises(ValueError):
            run_scrublet(a[:, :0].copy(), **base)
        a.uns.pop('sctidy')
        with self.assertWarnsRegex(UserWarning, 'provenance is unknown'):
            run_scrublet(a, **base)

    def test_integer_libraries_empty_and_metadata(self):
        a = synthetic(4, [1, 1, 2, 2])
        b = run_scrublet(a, source='raw', library_column='library', threshold={1: None, 2: .2})
        self.assertEqual(b.uns['sctidy']['scrublet']['cells'].library.dtype.kind, 'i')
        a.varm['frame'] = pd.DataFrame({'x': range(a.n_vars)}, index=a.var_names)
        raw = a.raw.to_adata()
        raw.varm['frame'] = a.varm['frame'].copy()
        a.raw = raw
        b = run_scrublet(a, source='X', library_column='library')
        self.assertIsNot(b.varm['frame'], a.varm['frame'])
        self.assertIsNot(b.raw.varm['frame'], a.raw.varm['frame'])
        self.assertIs(run_scrublet(a, source='X', library_column='library', inplace=True).adata, a)
        w = sctidy_object(synthetic(4))
        self.assertIs(run_scrublet(w, source='X', library_column='library', inplace=True), w)
        empty = synthetic(4)[:0].copy()
        self.assertEqual(run_scrublet(empty, source='X', library_column='library').n_obs, 0)

    def test_backend_validation(self):
        a = synthetic()
        original = __import__('sctidy._vendor.scrublet', fromlist=['Scrublet']).Scrublet.scrub_doublets
        for which in ('shape', 'nan', 'range', 'call_shape', 'call_dtype', 'threshold', 'disagree'):
            def invalid(backend, **kwargs):
                scores, calls = original(backend, **kwargs)
                if which == 'shape': return scores[:1], calls
                if which == 'nan': return scores * np.nan, calls
                if which == 'range': return scores + 2, calls
                if which == 'call_shape': return scores, np.array([False])
                if which == 'call_dtype': return scores, np.zeros(len(scores), dtype=int)
                if which == 'threshold': backend.threshold_ = np.nan
                if which == 'disagree': calls = ~(scores > backend.threshold_)
                return scores, calls
            with self.subTest(which=which), patch('sctidy._vendor.scrublet.Scrublet.scrub_doublets', invalid):
                with self.assertRaises(ValueError):
                    run_scrublet(a, source='X', library_column='library', n_prin_comps=10)

    def test_removal_validation_and_inplace(self):
        a = synthetic(4)
        with self.assertRaises(ValueError):
            remove_doublets(a)
        with self.assertRaises(ValueError):
            remove_doublets(a, unassessed='invalid')
        b = run_scrublet(a, source='X', library_column='library')
        def bad(change):
            c = b.copy()
            change(c)
            with self.assertRaises(ValueError): remove_doublets(c)
        bad(lambda c: c.uns['sctidy']['scrublet'].update(cells=None))
        bad(lambda c: c.uns['sctidy']['scrublet'].update(score_column='bad'))
        bad(lambda c: c.obs.__setitem__('scrublet_class', ['bad'] * 4))
        bad(lambda c: c.obs.__setitem__('scrublet_class', ['singlet'] * 4))
        bad(lambda c: c.obs.__setitem__('scrublet_score', ['bad'] * 4))
        for value, cls in [(np.inf, None), (np.nan, 'singlet'), (2., None)]:
            c = b.copy()
            c.obs['scrublet_score'] = value
            c.obs['scrublet_class'] = pd.Categorical([cls] * 4, categories=['singlet', 'doublet'])
            rec = c.uns['sctidy']['scrublet']['cells']
            rec['score'] = value
            rec['class'] = c.obs['scrublet_class'].array.copy()
            with self.assertRaises(ValueError): remove_doublets(c)
        b.uns['sctidy']['qc_filter'] = {'test': 1}
        b.obsm['frame'] = pd.DataFrame({'x': range(4)}, index=b.obs_names)
        raw = b.raw.to_adata()
        raw.var['symbol'] = raw.var_names.astype(str)
        raw.varm['frame'] = pd.DataFrame({'x': range(raw.n_vars)}, index=raw.var_names)
        b.raw = raw
        self.assertIs(remove_doublets(b, inplace=True), b)
        self.assertEqual(b.uns['sctidy']['qc_filter'], {'test': 1})
        w = sctidy_object(b)
        self.assertIs(remove_doublets(w, inplace=True), w)
        self.assertIsInstance(remove_doublets(w), sctidy_object)
