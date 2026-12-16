"""s.unique without parentheses: list(s.unique) and s.unique.list; s.unique() stays pandas'."""
import inspect

import numpy as np
import pandas as pd
import pytest

import sctidy  # noqa: F401
from sctidy.core._pandas_methods import _UniqueDescriptor, register


@pytest.fixture(autouse=True)
def _registered():
    register()


def _cases():
    return [pd.Series(['T', 'B', 'T', None, 'NK'], name='celltype'),
            pd.Series(['T', 'B', 'T', None, 'NK']).astype('category'),
            pd.Series([3, 1, 3, 2]),
            pd.Series([1.5, np.nan, 1.5]),
            pd.Series(pd.to_datetime(['2020-01-01', '2020-01-02', '2020-01-01'])),
            pd.Series([], dtype=object)]


def _same(got, expected):
    return len(got) == len(expected) and all(
        (pd.isna(a) and pd.isna(b)) if pd.isna(a) or pd.isna(b) else a == b for a, b in zip(got, expected))


@pytest.mark.parametrize('series', _cases())
def test_unique_list_matches_pandas(series):
    native = pd.Series.__dict__['unique'].function(series)
    called = series.unique()
    assert type(called) is type(native)
    expected = native.tolist()
    assert _same(called.tolist(), expected)
    for got in (series.unique.list, list(series.unique)):
        assert type(got) is list and _same(got, expected)
    assert repr(series.unique) == repr(expected)


def test_metadata_column_and_scalar_types():
    meta = pd.DataFrame({'celltype': pd.Categorical(['T', 'B', 'T'])})
    assert meta.celltype.unique.list == ['T', 'B']
    assert 'B' in meta.celltype.unique
    assert type(pd.Series([3, 1, 3]).unique.list[0]) is int


def test_pandas_call_and_class_attribute_unchanged():
    series = pd.Series(['a', 'b', 'a'])
    assert isinstance(pd.Series.__dict__['unique'], _UniqueDescriptor)
    assert pd.Series.unique.__module__.startswith('pandas.')       # class access: pandas' function
    np.testing.assert_array_equal(pd.Series.unique(series), np.array(['a', 'b'], dtype=object))
    assert inspect.signature(series.unique) == inspect.signature(pd.Series.unique.__get__(series))
    assert series.unique.__doc__ == pd.Series.unique.__doc__
    assert pd.Series.__dict__['unique'] is (register() or pd.Series.__dict__['unique'])   # idempotent
    # Index.unique and the pandas groupby/value_counts paths are untouched.
    assert pd.Index(['a', 'a']).unique().tolist() == ['a']
    assert series.value_counts().to_dict() == {'a': 2, 'b': 1}
