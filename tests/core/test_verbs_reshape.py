"""Reshaping verbs on DataFrames: bind_rows, pivot_longer, pivot_wider; dplyr/tidyr
oracles plus dtype, index and error rules."""
import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from tests import _paths
from sctidy.core import verbs as tv
from sctidy.core.tidy_object import sctidy_object


def tables():
    a = pd.DataFrame({'x': [1, 2], 'label': ['p', None], 'flag': [True, False]}, index=['c1', 'c2'])
    b = pd.DataFrame({'x': [3.5], 'extra': ['z']}, index=['c3'])
    return a, b


def expression():
    return pd.DataFrame({'CD3E': [1.0, 0.0, np.nan], 'MS4A1': [0.0, 2.0, 1.0], 'ct': ['T', 'B', 'B']},
                        index=['c1', 'c2', 'c3'])


def counts():
    return pd.DataFrame({'sample': ['s1', 's1', 's2', 's3'], 'cl': ['b', 'a', 'b', 'c'],
                         'n': [3, 4, 5, 1], 'm': [1.0, 2.0, 3.0, 4.0]})


R_CODE = r'''
suppressMessages({library(dplyr); library(tidyr)})
a <- data.frame(x = c(1L, 2L), label = c("p", NA), flag = c(TRUE, FALSE), stringsAsFactors = FALSE)
b <- data.frame(x = 3.5, extra = "z", stringsAsFactors = FALSE)
bound <- bind_rows(list(s1 = a, s2 = b), .id = "sample")
e <- data.frame(id = c("c1", "c2", "c3"), CD3E = c(1, 0, NA), MS4A1 = c(0, 2, 1),
                ct = c("T", "B", "B"), stringsAsFactors = FALSE)
long <- pivot_longer(e, c(CD3E, MS4A1), names_to = "gene", values_to = "expr")
long_drop <- pivot_longer(e, c(CD3E, MS4A1), names_to = "gene", values_to = "expr",
                          values_drop_na = TRUE)
cnt <- data.frame(sample = c("s1", "s1", "s2", "s3"), cl = c("b", "a", "b", "c"),
                  n = c(3L, 4L, 5L, 1L), m = c(1, 2, 3, 4), stringsAsFactors = FALSE)
wide <- pivot_wider(cnt, id_cols = sample, names_from = cl, values_from = n)
wide_fill <- pivot_wider(cnt, id_cols = sample, names_from = cl, values_from = n, values_fill = 0L)
wide_two <- pivot_wider(cnt, names_from = cl, values_from = c(n, m))
back <- pivot_wider(long, names_from = gene, values_from = expr)
out <- list(bound = as.data.frame(bound), long = as.data.frame(long),
            long_drop = as.data.frame(long_drop), wide = as.data.frame(wide),
            wide_fill = as.data.frame(wide_fill), wide_two_names = names(wide_two),
            wide_two = as.data.frame(wide_two), back = as.data.frame(back))
cat(jsonlite::toJSON(out, dataframe = "columns", na = "null", digits = NA))
'''


@pytest.fixture(scope='module')
def r_oracle():
    # Reference R environment (R 4.6.2: dplyr 1.2.1, tidyr 1.3.2, jsonlite 2.0.0).
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', '-e', R_CODE],
                          capture_output=True, text=True, timeout=300, env=_paths.r_env())
    if proc.returncode:
        pytest.skip(f'dplyr/tidyr/jsonlite unavailable: {proc.stderr.strip()[-300:]}')
    return json.loads(proc.stdout)


def _values(series):
    values = series.astype(object).where(series.notna(), None).tolist()
    return [float(v) if isinstance(v, (float, np.floating)) else
            bool(v) if isinstance(v, np.bool_) else
            int(v) if isinstance(v, np.integer) else v for v in values]


def _assert_frame(result, expected):
    assert list(result.columns) == list(expected)
    for column in result.columns:
        assert _values(result[column]) == expected[column], column


# --------------------------------------------------------------------------- #
# oracles
# --------------------------------------------------------------------------- #
def test_bind_rows_matches_dplyr(r_oracle):
    a, b = tables()
    result = tv.bind_rows({'s1': a, 's2': b}, id_column='sample')
    _assert_frame(result, r_oracle['bound'])
    assert result.index.tolist() == ['c1', 'c2', 'c3']


@pytest.mark.parametrize('key,drop_na', [('long', False), ('long_drop', True)])
def test_pivot_longer_matches_tidyr(r_oracle, key, drop_na):
    result = tv.pivot_longer(expression(), ['CD3E', 'MS4A1'], names_to='gene', values_to='expr',
                             index_to='id', drop_na=drop_na)
    _assert_frame(result, r_oracle[key])
    assert result.index.equals(pd.RangeIndex(len(result)))


@pytest.mark.parametrize('key,kwargs', [
    ('wide', {}), ('wide_fill', {'values_fill': 0})])
def test_pivot_wider_matches_tidyr(r_oracle, key, kwargs):
    _assert_frame(tv.pivot_wider(counts(), 'cl', 'n', id_columns='sample', **kwargs), r_oracle[key])


def test_pivot_wider_several_values_and_round_trip(r_oracle):
    two = tv.pivot_wider(counts(), 'cl', ['n', 'm'])
    assert list(two.columns) == r_oracle['wide_two_names']
    _assert_frame(two, r_oracle['wide_two'])
    long = tv.pivot_longer(expression(), ['CD3E', 'MS4A1'], names_to='gene', values_to='expr', index_to='id')
    _assert_frame(tv.pivot_wider(long, 'gene', 'expr'), r_oracle['back'])


# --------------------------------------------------------------------------- #
# bind_rows rules
# --------------------------------------------------------------------------- #
def test_bind_rows_dtypes_ids_and_levels():
    a, b = tables()
    result = tv.bind_rows(a, b, id_column='part')
    assert list(result.part.cat.categories) == ['1', '2']
    assert str(result.flag.dtype) == 'boolean' and result.x.dtype == float
    assert str(tv.bind_rows(a, b[['extra']]).x.dtype) == 'Int64'
    assert tv.bind_rows([a, a.iloc[:1].rename(index={'c1': 'c9'})]).x.dtype == np.int64
    left = pd.DataFrame({'ct': pd.Categorical(['T'], categories=['B', 'T'])}, index=['a'])
    right = pd.DataFrame({'ct': pd.Categorical(['NK'])}, index=['b'])
    assert list(tv.bind_rows(left, right).ct.cat.categories) == ['B', 'T', 'NK']
    text = pd.DataFrame({'ct': ['ILC']}, index=['c'])
    assert list(tv.bind_rows(left, text).ct.cat.categories) == ['B', 'T', 'ILC']
    same = tv.bind_rows(left, left.rename(index={'a': 'z'}))
    assert same.ct.dtype == left.ct.dtype


def test_bind_rows_errors():
    a, b = tables()
    with pytest.raises(ValueError, match='ignore_index=True'):
        tv.bind_rows(a, a)
    assert tv.bind_rows(a, a, ignore_index=True).index.equals(pd.RangeIndex(4))
    with pytest.raises(TypeError, match='incompatible types'):
        tv.bind_rows(a, pd.DataFrame({'x': ['s']}, index=['q']))
    ordered = pd.DataFrame({'g': pd.Categorical(['lo'], categories=['lo', 'hi'], ordered=True)}, index=['o1'])
    other = pd.DataFrame({'g': pd.Categorical(['mid'], ordered=True)}, index=['o2'])
    with pytest.raises(TypeError, match='ordered categoricals'):
        tv.bind_rows(ordered, other)
    with pytest.raises(ValueError, match='already a column'):
        tv.bind_rows(a, b, id_column='x')
    with pytest.raises(TypeError, match='obj.meta'):
        tv.bind_rows(a, a.to_numpy())
    with pytest.raises(ValueError, match='at least one'):
        tv.bind_rows()


def test_bind_rows_detaches_object_cells():
    a = pd.DataFrame({'payload': [{'v': [1]}]}, index=['r'])
    result = tv.bind_rows(a)
    result.payload.iloc[0]['v'].append(2)
    assert a.payload.iloc[0] == {'v': [1]}


# --------------------------------------------------------------------------- #
# pivot rules
# --------------------------------------------------------------------------- #
def test_pivot_longer_names_selectors_and_errors():
    e = expression()
    long = tv.pivot_longer(e, tv.col_matches('^[A-Z0-9]+$', ignore_case=False), names_to='gene')
    assert list(long.gene.cat.categories) == ['CD3E', 'MS4A1']
    assert list(long.columns) == ['ct', 'gene', 'value']
    with pytest.raises(ValueError, match='distinct and not existing'):
        tv.pivot_longer(e, 'CD3E', names_to='ct')
    with pytest.raises(TypeError, match='incompatible types'):
        tv.pivot_longer(e, ['CD3E', 'ct'])
    with pytest.raises(TypeError, match='columns to pivot'):
        tv.pivot_longer(e, [])
    with pytest.raises(TypeError):   # R c(...): one list, not separate names
        tv.pivot_longer(e, 'CD3E', 'MS4A1')
    with pytest.raises(KeyError):
        tv.pivot_longer(e, 'CD3')


def test_wider_preserves_first_id_with_missing_values_and_multiple_names():
    frame = pd.DataFrame({'id': ['b', None, 'a', 'b', None],
                          'key': pd.Categorical(['Z', 'A', 'Z', 'A', 'Z'], categories=['A', 'Z']),
                          'part': [2, 1, 2, 1, 2], 'n': [4, 7, 2, 8, 3]})
    result = tv.pivot_wider(frame, ['key', 'part'], 'n', values_fill=0)
    expected = pd.DataFrame({'id': ['b', None, 'a'], 'A_1': [8, 7, 0], 'Z_2': [4, 3, 2]})
    pd.testing.assert_frame_equal(result, expected)
    empty = tv.pivot_wider(frame.iloc[:0], ['key', 'part'], 'n')
    assert empty.empty and list(empty) == ['id']


def test_pivot_wider_order_fill_and_errors():
    c = counts().assign(cl=pd.Categorical(counts().cl, categories=['c', 'b', 'a', 'unused']))
    wide = tv.pivot_wider(c, 'cl', 'n', id_columns='sample', values_fill=0)
    assert list(wide.columns) == ['sample', 'c', 'b', 'a']          # level order, observed only
    assert wide.dtypes.drop('sample').eq(np.int64).all()
    by_dict = tv.pivot_wider(counts(), 'cl', ['n', 'm'], values_fill={'n': 0})
    assert _values(by_dict.n_a) == [4, 0, 0] and by_dict.m_a.isna().sum() == 2
    nested = tv.pivot_wider(counts(), ['sample', 'cl'], 'n', id_columns=[], names_sep='.')
    assert list(nested.columns) == ['s1.b', 's1.a', 's2.b', 's3.c']
    with pytest.raises(ValueError, match='summarise first'):
        tv.pivot_wider(counts(), 'sample', 'n', id_columns=[])
    with pytest.raises(ValueError, match='missing values'):
        tv.pivot_wider(counts().assign(cl=['a', None, 'b', 'c']), 'cl', 'n', id_columns='sample')
    with pytest.raises(TypeError, match='incompatible types'):
        tv.pivot_wider(counts(), 'cl', 'n', id_columns='sample', values_fill='none')
    with pytest.raises(ValueError, match='different columns'):
        tv.pivot_wider(counts(), 'cl', 'cl')


def test_reshape_rejects_objects():
    import anndata as ad
    obj = sctidy_object(ad.AnnData(np.ones((2, 1)), obs=pd.DataFrame({'g': ['a', 'b']}, index=['c1', 'c2'])))
    with pytest.raises(TypeError, match='obj.meta'):
        tv.pivot_longer(obj, 'g')
    with pytest.raises(TypeError, match='obj.meta'):
        tv.pivot_wider(obj, 'g', 'g')
    long = tv.pivot_longer(tv.fetch(obj, 'g'), 'g', index_to='cell')
    assert long.cell.tolist() == ['c1', 'c2']
