"""Per-sample steps issue each distinct warning once; the inherited-results warning is conditional."""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from sctidy._utils.sample_warnings import _once_per_sample
from sctidy.qc.doublets import remove_doublets, remove_doublets_scdblfinder, run_scdblfinder
from tests.qc.test_remove_doublets_scdblfinder import _sample


def _messages(record):
    return [str(w.message) for w in record]


def test_once_per_sample_merges_and_keeps_results():
    def step(name, value):
        warnings.warn('same message', UserWarning)
        if name == 'B':
            warnings.warn('only B', RuntimeWarning)
        return value * 2
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        out = _once_per_sample([('A', 1), ('B', 2), ('C', 3)], step)
    assert out == {'A': 2, 'B': 4, 'C': 6}
    assert _messages(record) == ['same message [samples: A, B, C]', 'only B [samples: B]']
    assert [w.category for w in record] == [UserWarning, RuntimeWarning]


def test_once_per_sample_reports_collected_warnings_when_a_step_raises():
    def step(name, value):
        warnings.warn('seen', UserWarning)
        if name == 'B':
            raise ValueError('boom')
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        with pytest.raises(ValueError, match='boom'):
            _once_per_sample([('A', 1), ('B', 2)], step)
    assert _messages(record) == ['seen [samples: A, B]']


def test_scdblfinder_mapping_warns_once_and_not_about_absent_results():
    samples = {'S1': _sample('S1', seed=1), 'S2': _sample('S2', seed=2)}
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        remove_doublets_scdblfinder(samples, library_column='sample_id')
    texts = _messages(record)
    rate = [t for t in texts if '10x heuristic' in t]
    assert len(rate) == 1 and rate[0].endswith('[samples: S1, S2]')
    assert not any('downstream results' in t or 'inherits induced graphs' in t for t in texts)


def test_remove_doublets_names_existing_graphs():
    a = _sample('S1')
    a.obsm['X_pca'] = np.zeros((a.n_obs, 2))
    a.obsp['connectivities'] = sp.identity(a.n_obs, format='csr')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        scored = run_scdblfinder(a, source='layer:counts', library_column='sample_id',
                                 expected_doublet_rate=.1)
    assert (scored.obs['scDblFinder_class'] == 'doublet').any()
    with pytest.warns(UserWarning, match=r"reassess .*obsp\['connectivities'\]"):
        remove_doublets(scored, method='scdblfinder')
