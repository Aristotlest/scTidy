"""DataFrame tidy functions: case_when, recode, coalesce, str_c, n, slice_head,
slice_sample, distinct, rename, join, mutate/summarise ``by=``, arrange
``na_position`` and ``drop_levels``; dplyr/stringr oracles plus object rules."""
import json
import subprocess
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from tests import _paths
from sctidy.core import verbs as tv
from sctidy.core.tidy_object import sctidy_object

CUTOFF = 4.0    # module global for the @name test


def frame():
    """Same design as test_verbs_semantics.nested_frame (unused levels, missing values)."""
    return pd.DataFrame({
        'donor': pd.Categorical(['d1', 'd1', 'd1', 'd2', 'd2', None], categories=['d1', 'd2', 'd3']),
        'sample': ['s1', 's1', 's2', 's3', 's3', 's9'],
        'celltype': pd.Categorical(['T', 'B', 'T', 'T', None, 'B'], categories=['B', 'T', 'NK']),
        'score': [1.0, np.nan, 3.0, np.nan, 5.0, 6.0],
        'label': ['a', None, 'b', 'a', 'c', None],
    }, index=[f'c{i}' for i in range(6)])


def sites():
    return pd.DataFrame({'label': ['a', 'b', None], 'site': ['A', 'B', 'Z']})


R_CODE = r'''
suppressMessages({library(dplyr); library(stringr)})
d <- data.frame(
  donor = factor(c("d1","d1","d1","d2","d2", NA), levels=c("d1","d2","d3")),
  sample = c("s1","s1","s2","s3","s3","s9"),
  celltype = factor(c("T","B","T","T",NA,"B"), levels=c("B","T","NK")),
  score = c(1, NA, 3, NA, 5, 6),
  label = c("a", NA, "b", "a", "c", NA),
  stringsAsFactors = FALSE)
d$id <- paste0("c", 0:5)
y <- data.frame(label = c("a", "b", NA), site = c("A", "B", "Z"), stringsAsFactors = FALSE)
emit <- function(x) {
  x <- as.data.frame(x)
  for (col in names(x)) if (is.factor(x[[col]])) x[[col]] <- as.character(x[[col]])
  x
}
by_donor <- mutate(d, n = n(), m = mean(score, na.rm = TRUE), .by = donor)
out <- list(
  case_when = with(d, case_when(score > 4 ~ "high", score > 2 ~ "mid", label == "a" ~ "a_lab",
                                .default = "other")),
  case_when_na = with(d, case_when(score > 2 ~ "x")),
  case_when_keep = with(d, case_when(score > 4 ~ "high", .default = label)),
  coalesce_text = with(d, coalesce(label, sample)),
  coalesce_number = with(d, coalesce(score, 0)),
  str_c = with(d, str_c(sample, label, sep = "_")),
  slice_max = slice_max(d, score, n = 1, with_ties = FALSE, by = donor)$id,
  slice_min2 = slice_min(d, score, n = 2, with_ties = FALSE)$id,
  slice_head = slice_head(d, n = 1, by = sample)$id,
  distinct = distinct(d, sample, .keep_all = TRUE)$id,
  distinct2 = distinct(d, donor, celltype, .keep_all = TRUE)$id,
  left = emit(left_join(d, y, by = "label", na_matches = "never",
                        relationship = "many-to-one")[c("id", "site")]),
  inner = emit(inner_join(d, y, by = "label", na_matches = "never")[c("id", "site")]),
  full = emit(full_join(d, y, by = "label", na_matches = "never")[c("id", "label", "site")]),
  semi = semi_join(d, y, by = "label", na_matches = "never")$id,
  anti = anti_join(d, y, by = "label", na_matches = "never")$id,
  mutate_by_n = by_donor$n,
  mutate_by_mean = by_donor$m,
  summarise_by = emit(summarise(d, n = n(), total = sum(score, na.rm = TRUE), .by = sample)))
if ("replace_values" %in% getNamespaceExports("dplyr"))
  out$replace_values <- with(d, replace_values(label, "a" ~ "A", "b" ~ "B"))
if ("recode_values" %in% getNamespaceExports("dplyr"))
  out$recode_values <- with(d, recode_values(label, "a" ~ "A", "b" ~ "B"))
cat(jsonlite::toJSON(out, dataframe = "columns", na = "null", digits = NA))
'''


@pytest.fixture(scope='module')
def r_oracle():
    # Reference R environment (R 4.6.2: dplyr 1.2.1, stringr 1.6.0, jsonlite 2.0.0).
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', '-e', R_CODE],
                          capture_output=True, text=True, timeout=300, env=_paths.r_env())
    if proc.returncode:
        pytest.skip(f'dplyr/stringr/jsonlite unavailable: {proc.stderr.strip()[-300:]}')
    return json.loads(proc.stdout)


def _values(series):
    values = series.astype(object).where(series.notna(), None).tolist()
    return [float(v) if isinstance(v, (float, np.floating)) else
            int(v) if isinstance(v, np.integer) else v for v in values]


def _mutated_column(**value):
    return tv.mutate(frame(), **value)[next(iter(value))]


# --------------------------------------------------------------------------- #
# dplyr / stringr oracles
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('key,value', [
    ('case_when', lambda: tv.case_when(('score > 4', 'high'), (tv.col.score > 2, 'mid'),
                                       ('label == "a"', 'a_lab'), default='other')),
    ('case_when_na', lambda: tv.case_when(('score > 2', 'x'))),
    ('case_when_keep', lambda: tv.case_when(('score > 4', 'high'), default=tv.col.label)),
    ('coalesce_text', lambda: tv.coalesce(tv.col.label, tv.col.sample)),
    ('coalesce_number', lambda: tv.coalesce(tv.col.score, 0)),
    ('str_c', lambda: tv.str_c(tv.col.sample, tv.col.label, sep='_')),
    ('replace_values', lambda: tv.recode(tv.col.label, {'a': 'A', 'b': 'B'})),
    ('recode_values', lambda: tv.recode(tv.col.label, {'a': 'A', 'b': 'B'}, unmatched='na')),
])
def test_value_functions_match_dplyr(r_oracle, key, value):
    if key in ('replace_values', 'recode_values') and key not in r_oracle:
        pytest.skip(f'installed dplyr does not export {key}')
    assert _values(_mutated_column(v=value())) == r_oracle[key]


@pytest.mark.parametrize('key,call', [
    ('slice_max', lambda d: tv.slice_head(d, 1, order_by=tv.desc('score'), by='donor')),
    ('slice_min2', lambda d: tv.slice_head(d, 2, order_by='score')),
    ('slice_head', lambda d: tv.slice_head(d, 1, by='sample')),
    ('distinct', lambda d: tv.distinct(d, 'sample')),
    ('distinct2', lambda d: tv.distinct(d, 'donor', 'celltype')),
    ('semi', lambda d: tv.join(d, sites(), by='label', how='semi')),
    ('anti', lambda d: tv.join(d, sites(), by='label', how='anti')),
])
def test_row_verbs_match_dplyr(r_oracle, key, call):
    assert call(frame()).index.tolist() == r_oracle[key]


@pytest.mark.parametrize('how', ['left', 'inner'])
def test_left_inner_join_match_dplyr(r_oracle, how):
    result = tv.join(frame(), sites(), by='label', how=how)
    assert result.index.tolist() == r_oracle[how]['id']
    assert _values(result.site) == r_oracle[how]['site']


def test_full_join_matches_dplyr(r_oracle):
    d = frame().rename_axis('id').reset_index()
    result = tv.join(d, sites(), by='label', how='full')
    assert result.index.equals(pd.RangeIndex(len(result)))
    for column in ('id', 'label', 'site'):
        assert _values(result[column]) == r_oracle['full'][column]


def test_grouped_mutate_and_summarise_match_dplyr(r_oracle):
    result = tv.mutate(frame(), n=tv.n(), m=lambda t: t.score.mean(), by='donor')
    assert result.index.tolist() == frame().index.tolist()
    assert result.n.tolist() == r_oracle['mutate_by_n']
    assert _values(result.m) == r_oracle['mutate_by_mean']
    summary = tv.summarise(frame(), by='sample', n=tv.n(), total=lambda t: t.score.sum())
    for column in ('sample', 'n', 'total'):
        assert _values(summary[column]) == r_oracle['summarise_by'][column]


# --------------------------------------------------------------------------- #
# case_when / recode / coalesce / str_c / n
# --------------------------------------------------------------------------- #
def test_case_when_levels_scope_and_filter_use():
    cutoff = 2.0
    result = _mutated_column(v=tv.case_when(('score > @cutoff', 'hi'), ('score <= @cutoff', 'lo'),
                                            default='none'))
    assert list(result.cat.categories) == ['hi', 'lo', 'none']
    assert _values(result) == ['lo', 'none', 'hi', 'none', 'hi', 'hi']
    assert tv.mutate(frame(), v=tv.case_when(('score > @CUTOFF', 1))).v.tolist()[4:] == [1.0, 1.0]
    kept = tv.filter(frame(), tv.case_when(('label == "a"', True), default=False))
    assert kept.index.tolist() == ['c0', 'c3']


def test_case_when_keeps_shared_categorical_dtype_and_rejects_mixed_types():
    result = _mutated_column(v=tv.case_when(('score > 4', tv.col.celltype), default=tv.col.celltype))
    assert result.dtype == frame().celltype.dtype
    with pytest.raises(TypeError, match='incompatible types'):
        tv.mutate(frame(), v=tv.case_when(('score > 4', 'high'), default=0))


def test_recode_categorical_levels_and_errors():
    merged = _mutated_column(v=tv.recode(tv.col.celltype, {'B': 'X', 'NK': 'T'}))
    assert list(merged.cat.categories) == ['X', 'T']
    assert _values(merged) == ['T', 'X', 'T', 'T', None, 'X']
    ordered = frame().assign(ct=frame().celltype.cat.as_ordered())
    renamed = tv.mutate(ordered, v=tv.recode(tv.col.ct, {'B': 'X'})).v
    assert renamed.dtype.ordered and list(renamed.cat.categories) == ['X', 'T', 'NK']
    assert _values(_mutated_column(v=tv.recode(tv.col.label, {'a': None}))) == \
        [None, None, 'b', None, 'c', None]
    with pytest.raises(KeyError, match="did you mean 'b'"):
        tv.mutate(frame(), v=tv.recode(tv.col.label, {'bb': 'x'}))
    assert _values(_mutated_column(v=tv.recode(tv.col.label, {'A': 'x'}, check_keys=False))) == \
        _values(frame().label)
    with pytest.raises(ValueError, match="unmatched='error'"):
        tv.mutate(frame(), v=tv.recode(tv.col.label, {'a': 'A'}, unmatched='error'))
    with pytest.raises(ValueError, match='coalesce'):
        tv.mutate(frame(), v=tv.recode(tv.col.label, {None: 'A'}))


def test_coalesce_dtypes_str_c_and_n():
    filled = _mutated_column(v=tv.coalesce(tv.col.celltype, 'ZZ'))
    assert list(filled.cat.categories) == ['B', 'T', 'NK', 'ZZ']
    assert _mutated_column(v=tv.coalesce(tv.col.label, tv.col.sample)).dtype == object
    assert _mutated_column(v=tv.str_c(tv.col.sample, '-', tv.col.score)).dtype == object
    assert tv.summarise(frame(), n=tv.n())['n'].tolist() == [6]
    assert tv.summarise(tv.group_by(frame(), 'donor'), n=tv.n())['n'].tolist() == [3, 2, 1]


# --------------------------------------------------------------------------- #
# slice / distinct / rename / arrange / mutate by
# --------------------------------------------------------------------------- #
def test_slice_head_sizes_and_grouped_input():
    d = frame()
    assert tv.slice_head(d).index.tolist() == ['c0']
    assert tv.slice_head(d, prop=0.5).index.tolist() == ['c0', 'c1', 'c2']
    assert tv.slice_head(d, prop=0.4, by='donor').index.tolist() == ['c0']
    assert tv.slice_head(tv.group_by(d, 'sample'), 1).index.tolist() == ['c0', 'c2', 'c3', 'c5']
    with pytest.raises(ValueError, match='not both'):
        tv.slice_head(tv.group_by(d, 'sample'), 1, by='donor')
    with pytest.raises(ValueError, match='n= or prop='):
        tv.slice_head(d, 1, prop=0.5)
    with pytest.raises(ValueError, match='nonnegative integer'):
        tv.slice_head(d, 1.5)


def test_slice_sample_is_reproducible_and_bounded():
    d = frame()
    first = tv.slice_sample(d, 3, random_seed=7)
    assert first.index.equals(tv.slice_sample(d, 3, random_seed=7).index)
    assert first.index.is_unique and len(first) == 3
    assert len(tv.slice_sample(d, 10)) == 6
    assert len(tv.slice_sample(d, prop=2, replace=True)) == 12
    per_donor = tv.slice_sample(d, 1, by='donor', random_seed=1)
    assert sorted(per_donor.donor.astype(object).where(per_donor.donor.notna(), 'NA')) == ['NA', 'd1', 'd2']
    with pytest.raises(ValueError, match='between 0 and 1'):
        tv.slice_sample(d, prop=1.5)


def test_distinct_keep_options_keep_all_columns():
    d = frame()
    assert tv.distinct(d, 'donor', keep='last').index.tolist() == ['c2', 'c4', 'c5']
    assert tv.distinct(d, 'sample', keep=False).index.tolist() == ['c2', 'c5']
    assert list(tv.distinct(d, 'sample').columns) == list(d.columns)
    assert len(tv.distinct(d)) == 6


def test_rename_and_arrange_na_position():
    d = frame()
    assert list(tv.rename(d, {'score': 'value'}).columns) == ['donor', 'sample', 'celltype', 'value', 'label']
    with pytest.raises(ValueError, match='duplicate'):
        tv.rename(d, {'score': 'label'})
    with pytest.raises(KeyError):
        tv.rename(d, {'scor': 'x'})
    assert tv.arrange(d, 'score', na_position='first').index.tolist() == ['c1', 'c3', 'c0', 'c2', 'c4', 'c5']
    assert tv.arrange(d, tv.desc('score'), na_position='first').index.tolist() == \
        ['c1', 'c3', 'c5', 'c4', 'c2', 'c0']
    with pytest.raises(ValueError):
        tv.arrange(d, 'score', na_position='middle')


def test_mutate_by_rules():
    d = frame()
    ranked = tv.mutate(d, rank=lambda t: t.score.rank(), by=['donor'])
    assert _values(ranked['rank']) == [1.0, None, 2.0, None, 1.0, 1.0]
    with pytest.raises(ValueError, match='grouping columns'):
        tv.mutate(d, donor='x', by='donor')
    assert tv.mutate(d.iloc[:0], k=tv.n(), by='donor').shape == (0, 6)
    with pytest.raises(ValueError, match='not both'):
        tv.summarise(tv.group_by(d, 'donor'), by='sample', n=tv.n())


def test_filter_drop_levels_frame():
    d = frame()
    kept = tv.filter(d, 'donor == "d1"', drop_levels=True)
    assert list(kept.donor.cat.categories) == ['d1']
    assert list(kept.celltype.cat.categories) == ['B', 'T']
    assert list(tv.filter(d, 'donor == "d1"').donor.cat.categories) == ['d1', 'd2', 'd3']
    with pytest.raises(TypeError, match='drop_levels'):
        tv.filter(d, 'donor == "d1"', drop_levels='yes')


# --------------------------------------------------------------------------- #
# join contracts
# --------------------------------------------------------------------------- #
def test_composite_join_preserves_order_and_never_matches_partial_keys():
    left = pd.DataFrame({'sample': ['b', None, 'a', 'b', 'a'],
                         'kind': pd.Categorical(['T', 'T', None, 'T', 'B'])},
                        index=['c2', 'c5', 'c1', 'c4', 'c3'])
    right = pd.DataFrame({'library': ['a', 'a', None, 'b', 'b'],
                          'kind': ['B', None, 'T', 'T', 'B'], 'score': [2, 3, 4, 5, 6]})
    by = {'sample': 'library', 'kind': 'kind'}
    joined = tv.join(left, right, by=by, how='left')
    assert joined.index.equals(left.index)
    np.testing.assert_allclose(joined.score, [5, np.nan, np.nan, 5, 2])
    pd.testing.assert_frame_equal(tv.join(left, right, by=by, how='anti'), left.iloc[[1, 2]])
    assert tv.join(left.iloc[:0], right.iloc[:0], by=by, how='inner').empty


def test_join_keys_relationship_and_collisions():
    d = frame()
    left = tv.join(d, sites(), by='label')
    assert left.index.equals(d.index) and _values(left.site) == ['A', None, 'B', 'A', None, None]
    by_dict = tv.join(d, sites().rename(columns={'label': 'lab'}), by={'label': 'lab'})
    assert list(by_dict.columns) == list(d.columns) + ['site']
    with pytest.raises(TypeError, match='convert one side'):
        tv.join(d, pd.DataFrame({'score': ['1'], 'k': [1]}), by='score')
    with pytest.raises(ValueError, match='suffix'):
        tv.join(d, pd.DataFrame({'label': ['a'], 'sample': ['x']}), by='label')
    suffixed = tv.join(d, pd.DataFrame({'label': ['a'], 'sample': ['x']}), by='label', suffix=('_x', '_y'))
    assert {'sample_x', 'sample_y'} <= set(suffixed.columns)
    with pytest.raises(ValueError, match='duplicated keys'):
        tv.join(d, pd.DataFrame({'label': ['a', 'a'], 'site': ['A', 'B']}), by='label')
    with pytest.raises(ValueError, match='x has duplicated keys'):
        tv.join(d, sites(), by='label', relationship='one-to-one')
    many = tv.join(d, pd.DataFrame({'label': ['a', 'a'], 'site': ['A', 'B']}), by='label',
                   how='inner', relationship='many-to-many')
    assert many.index.tolist() == ['c0', 'c0', 'c3', 'c3']
    keyed = tv.join(d, pd.DataFrame({'celltype': ['T'], 'kind': ['t']}), by='celltype')
    assert keyed.celltype.dtype == d.celltype.dtype
    with pytest.raises(ValueError, match='how must be'):
        tv.join(d, sites(), by='label', how='outer')


# --------------------------------------------------------------------------- #
# objects
# --------------------------------------------------------------------------- #
@pytest.fixture
def obj():
    adata = ad.AnnData(np.arange(12, dtype=float).reshape(6, 2), obs=frame())
    adata.uns['celltype_colors'] = ['#000001', '#000002', '#000003']
    adata.uns['donor_colors'] = np.array(['#100000', '#200000', '#300000'], dtype=object)
    return sctidy_object(adata).set_idents('celltype')


def _quiet(call):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        return call()


def test_object_drop_levels_trims_palettes(obj):
    kept = _quiet(lambda: obj.filter('donor == "d1"', drop_levels=True))
    assert list(kept.meta.donor.cat.categories) == ['d1']
    assert list(kept._adata.uns['donor_colors']) == ['#100000']
    assert list(kept._adata.uns['celltype_colors']) == ['#000001', '#000002']
    full = _quiet(lambda: tv.filter(obj, 'donor == "d1"'))
    assert list(full.meta.donor.cat.categories) == ['d1', 'd2', 'd3']
    assert len(full._adata.uns['donor_colors']) == 3
    sub = _quiet(lambda: tv.subset(obj, cells='donor == "d2"', drop_levels=True))
    assert list(sub.meta.celltype.cat.categories) == ['T']


def test_object_slices_keep_cell_order(obj):
    top = _quiet(lambda: obj.slice_head(1, order_by=tv.desc('score'), by='donor'))
    assert top.meta.index.tolist() == ['c2', 'c4', 'c5']
    sampled = _quiet(lambda: tv.slice_sample(obj, 4, random_seed=2))
    assert sampled.meta.index.tolist() == sorted(sampled.meta.index.tolist())
    with pytest.raises(ValueError, match='duplicate cells'):
        obj.slice_sample(2, replace=True)
    assert _quiet(lambda: obj.distinct('sample')).meta.index.tolist() == ['c0', 'c2', 'c3', 'c5']
    with pytest.raises(ValueError, match='no cells'):
        obj.slice_head(0)


def test_object_rename_moves_idents_and_palette(obj):
    renamed = obj.rename({'celltype': 'cell_type'})
    assert renamed._adata.uns['sctidy']['defaults']['idents'] == 'cell_type'
    assert 'cell_type_colors' in renamed._adata.uns and 'celltype_colors' not in renamed._adata.uns
    assert renamed.idents.tolist()[:2] == ['T', 'B']
    assert obj._adata.uns['sctidy']['defaults']['idents'] == 'celltype'
    assert 'celltype_colors' in obj._adata.uns
    same = tv.rename(obj, {'score': 'value'}, inplace=True)
    assert same is obj and 'value' in obj.meta


def test_object_join_adds_columns_only(obj):
    joined = obj.join(sites(), by='label')
    assert joined.meta.index.equals(obj.meta.index)
    assert _values(joined.meta.site) == ['A', None, 'B', 'A', None, None]
    assert np.shares_memory(joined._adata.X, obj._adata.X) and not joined._adata.X.flags.writeable
    with pytest.raises(ValueError, match="how='left' only"):
        tv.join(obj, sites(), by='label', how='inner')
    with pytest.raises(ValueError, match="relationship must be"):
        tv.join(obj, sites(), by='label', relationship='many-to-many')


def test_object_mutate_summarise_by_and_arrange(obj):
    assert obj.mutate(k=tv.n(), by='donor').meta.k.tolist() == [3, 3, 3, 2, 2, 1]
    assert obj.summarise(by='sample', n=tv.n())['n'].tolist() == [2, 1, 2, 1]
    assert obj.arrange('score', na_position='first').meta.index.tolist()[:2] == ['c1', 'c3']
