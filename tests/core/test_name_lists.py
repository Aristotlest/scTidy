"""Lists of names in and out: is_name_sequence for name parameters, s.unique as a list stand-in,
obj.colnames / obj.rownames, samples.names and s.levels."""
from collections.abc import Sequence

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import sctidy  # noqa: F401  (registers the pandas extensions)
from sctidy.core._api_utils import is_name_sequence
from sctidy.core._pandas_methods import register
from sctidy.core.tidy_dict import sctidy_dict
from sctidy.core.tidy_object import sctidy_object

register()

ORDERED = {
    'list': ['A', 'B'], 'tuple': ('A', 'B'), 'ndarray': np.array(['A', 'B']),
    'Index': pd.Index(['A', 'B']), 'Series': pd.Series(['A', 'B'], index=[5, 7]),
    'Categorical': pd.Categorical(['A', 'B']), 'keys': sctidy_dict(A=1, B=2).keys(),
    'dict_keys': {'A': 1, 'B': 2}.keys(), 'unique': pd.Series(['A', 'B', 'A']).unique,
}
REJECTED = {'str': 'A', 'bytes': b'A', 'set': {'A', 'B'}, 'dict': {'A': 1}, 'None': None, 'int': 1,
            'generator': (x for x in 'AB'), '2d': np.array([['A', 'B']]),
            'MultiIndex': pd.MultiIndex.from_tuples([('A', 'B')])}


@pytest.mark.parametrize('label', ORDERED)
def test_is_name_sequence_accepts_ordered(label):
    assert is_name_sequence(ORDERED[label])


@pytest.mark.parametrize('label', REJECTED)
def test_is_name_sequence_rejects_unordered_and_scalars(label):
    assert not is_name_sequence(REJECTED[label])


@pytest.mark.parametrize('label', ORDERED)
def test_name_validators_take_every_ordered_form(label):
    from sctidy.annotation.annotated_heatmap import _names as heatmap_names
    from sctidy.plotting.dotplot import _listed
    from sctidy.plotting.visualization import _requests
    from sctidy.qc.filtering import _names as filter_names
    from sctidy.stats.maturity import _gene_list
    value = ORDERED[label]
    assert filter_names(value, 'qc_columns') == ['A', 'B']
    assert heatmap_names(value, 'features') == ['A', 'B']
    assert _listed(value, 'features') == ['A', 'B']
    assert list(_requests(value, 'features')) == ['A', 'B']
    assert _gene_list(value, 'stage') == [('A', '+'), ('B', '+')]


@pytest.mark.parametrize('label', ['str', 'set', 'dict', 'generator'])
def test_name_validators_keep_rejecting(label):
    from sctidy.qc.filtering import _names as filter_names
    from sctidy.plotting.dotplot import _listed
    with pytest.raises(TypeError):
        filter_names(REJECTED[label], 'qc_columns')
    with pytest.raises(ValueError):
        _listed(REJECTED[label], 'features')


def test_unique_is_a_read_only_list_stand_in():
    u = pd.Series(['T', 'B', 'T', 'NK']).unique
    assert isinstance(u, Sequence)
    assert len(u) == 3 and u[0] == 'T' and u[-1] == 'NK' and u[:2] == ['T', 'B']
    assert u == ['T', 'B', 'NK'] and u == ('T', 'B', 'NK') and u != ['T']
    assert u.index('B') == 1 and u.count('T') == 1 and list(reversed(u)) == ['NK', 'B', 'T']
    assert not pd.Series([], dtype=object).unique and bool(u)
    with pytest.raises(TypeError):
        hash(u)


def test_object_colnames_rownames_and_dict_names():
    adata = ad.AnnData(np.ones((3, 2), dtype=np.float32))
    adata.obs_names = ['c1', 'c2', 'c3']
    adata.var_names = ['G1', 'G2']
    obj = sctidy_object(adata)
    assert obj.colnames == ['c1', 'c2', 'c3'] and obj.rownames == ['G1', 'G2']
    assert type(obj.colnames) is list and obj.colnames is not obj.colnames
    with pytest.raises(AttributeError):
        obj.colnames = ['x']
    samples = sctidy_dict(S2=1, S1=2)
    assert samples.names == ['S2', 'S1'] == samples.keys().list()
    with pytest.raises(AttributeError):
        samples.names = ['x']


def test_series_levels():
    categorical = pd.Series(pd.Categorical(['T', 'B', 'T'], categories=['T', 'B', 'NK']))
    assert categorical.levels == ['T', 'B', 'NK']                 # category order, unused kept
    assert pd.Series(['b', 'a', None, 'b']).levels == ['a', 'b']  # sorted, missing dropped
    assert pd.Series([3, 1, 3]).levels == [1, 3] and type(pd.Series([3, 1]).levels[0]) is int
    assert pd.Series([], dtype=object).levels == []
    assert 'levels' not in pd.DataFrame.__dict__
