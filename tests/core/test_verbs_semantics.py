"""Tidy-verb semantics: dplyr parity for count/filter NA handling, @name scope,
idents protection, metadata-only copies, subset colours and warnings."""
import json
import subprocess
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from tests import _paths
from sctidy.core import verbs as tv
from sctidy.core.tidy_object import sctidy_object

THRESHOLD = 2.0     # module global used by the @name ambiguity test


def nested_frame():
    """Nested donor/sample design with unused levels and missing values."""
    return pd.DataFrame({
        'donor': pd.Categorical(['d1', 'd1', 'd1', 'd2', 'd2', None], categories=['d1', 'd2', 'd3']),
        'sample': ['s1', 's1', 's2', 's3', 's3', 's9'],
        'celltype': pd.Categorical(['T', 'B', 'T', 'T', None, 'B'], categories=['B', 'T', 'NK']),
        'score': [1.0, np.nan, 3.0, np.nan, 5.0, 6.0],
        'label': ['a', None, 'b', 'a', 'c', None],
    }, index=[f'c{i}' for i in range(6)])


R_FRAME = '''
suppressMessages(library(dplyr))
d <- data.frame(
  donor = factor(c("d1","d1","d1","d2","d2", NA), levels=c("d1","d2","d3")),
  sample = c("s1","s1","s2","s3","s3","s9"),
  celltype = factor(c("T","B","T","T",NA,"B"), levels=c("B","T","NK")),
  score = c(1, NA, 3, NA, 5, 6),
  label = c("a", NA, "b", "a", "c", NA),
  stringsAsFactors = FALSE)
rn <- paste0("c", 0:5)
da <- d
da$id <- rn
s <- data.frame(id = paste0("s", 0:6), x = c("b", "B", "a", "A", "_x", "\u00e9", NA),
                v = c(2, NaN, 1, NA, 3, NaN, 2), stringsAsFactors = FALSE)
emit <- function(x) {
  x <- as.data.frame(x)
  for (col in names(x)) if (is.factor(x[[col]])) x[[col]] <- as.character(x[[col]])
  x
}
out <- list(
  count_ds = emit(count(d, donor, sample, .drop = FALSE)),
  count_dsc = emit(count(d, donor, sample, celltype, .drop = FALSE)),
  count_sc = emit(count(d, sample, celltype, .drop = FALSE)),
  count_dc = emit(count(d, donor, celltype, .drop = FALSE)),
  filter_score_ne = rn[which(with(d, score != 3))],
  filter_label_ne = rn[which(with(d, label != "a"))],
  filter_celltype_ne = rn[which(with(d, celltype != "T"))],
  filter_and = rn[which(with(d, score > 0 & label != "b"))],
  filter_or_isna = rn[which(with(d, is.na(score) | score > 4))],
  arrange_score = arrange(da, score)$id,
  arrange_desc_score = arrange(da, desc(score))$id,
  arrange_celltype_desc_label = arrange(da, celltype, desc(label))$id,
  arrange_desc_celltype = arrange(da, desc(celltype))$id,
  arrange_donor_sample = arrange(da, donor, sample)$id,
  arrange_neg_score = arrange(da, -score)$id,
  arrange_nchar_score = arrange(da, nchar(label), score)$id,
  arrange_strings = arrange(s, x)$id,
  arrange_desc_strings = arrange(s, desc(x))$id,
  arrange_nan = arrange(s, v)$id,
  arrange_desc_nan = arrange(s, desc(v))$id)
cat(jsonlite::toJSON(out, dataframe = "columns", na = "null", digits = NA))
'''


@pytest.fixture(scope='module')
def dplyr():
    # Reference R environment (R 4.6.2: dplyr 1.2.1, jsonlite 2.0.0).
    proc = subprocess.run([_paths.RSCRIPT, '--vanilla', '-e', R_FRAME],
                          capture_output=True, text=True, timeout=300,
                          env=_paths.r_env())
    if proc.returncode:
        pytest.skip(f'dplyr/jsonlite unavailable: {proc.stderr.strip()[-300:]}')
    return json.loads(proc.stdout)


def _as_records(frame):
    out = {}
    for column in frame.columns:
        values = frame[column].astype(object).where(frame[column].notna(), None).tolist()
        out[column] = [int(v) if isinstance(v, (np.integer,)) else v for v in values]
    return out


@pytest.mark.parametrize('key,columns', [
    ('count_ds', ['donor', 'sample']),
    ('count_dsc', ['donor', 'sample', 'celltype']),
    ('count_sc', ['sample', 'celltype']),
    ('count_dc', ['donor', 'celltype']),
])
def test_count_drop_unused_false_matches_dplyr(dplyr, key, columns):
    frame = nested_frame()
    out = tv.count(frame, *columns, drop_unused=False)
    expected = {k: v for k, v in dplyr[key].items()}
    assert _as_records(out) == expected
    grouped = tv.group_by(frame, *columns, drop_unused=False).count()
    pd.testing.assert_frame_equal(grouped, out)


@pytest.mark.parametrize('drop_unused', [True, False])
def test_count_proportions_follow_parent_before_sorting(drop_unused):
    frame = nested_frame()
    out = tv.count(frame, 'donor', 'sample', 'celltype', prop=True, sort=True,
                   drop_unused=drop_unused)
    totals = out.groupby(['donor', 'sample'], observed=True, dropna=False)['n'].transform('sum')
    np.testing.assert_allclose(out.prop, out.n / totals.replace(0, np.nan), equal_nan=True)
    assert out.n.sum() == len(frame)
    if not drop_unused:
        assert out.loc[out.donor == 'd3', 'prop'].isna().all()
    else:
        assert tv.count(frame.iloc[:0], 'donor', 'celltype', prop=True).empty


def test_count_drop_unused_false_keeps_categorical_dtypes_and_nested_samples():
    frame = nested_frame()
    out = tv.count(frame, 'donor', 'sample', drop_unused=False)
    assert isinstance(out['donor'].dtype, pd.CategoricalDtype)
    assert out['donor'].cat.categories.tolist() == ['d1', 'd2', 'd3']
    # samples are never crossed with donors they do not belong to
    pairs = set(zip(out['donor'].astype(object), out['sample']))
    assert ('d1', 's3') not in pairs and ('d2', 's1') not in pairs
    summary = tv.group_by(frame, 'donor', 'celltype', drop_unused=False).summarise(n=('score', 'size'))
    assert len(summary) == 13


@pytest.mark.parametrize('key,condition', [
    ('filter_score_ne', 'score != 3'),
    ('filter_label_ne', 'label != "a"'),
    ('filter_celltype_ne', 'celltype != "T"'),
    ('filter_and', 'score > 0 and label != "b"'),
    ('filter_or_isna', 'score.isna() | (score > 4)'),
])
def test_filter_na_never_passes_matches_dplyr(dplyr, key, condition):
    frame = nested_frame()
    assert tv.filter(frame, condition).index.tolist() == dplyr[key]
    obj = sctidy_object(ad.AnnData(np.zeros((6, 1)), obs=frame.copy()))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        assert obj.filter(condition).meta.index.tolist() == dplyr[key]


def test_filter_na_variants_without_r():
    frame = nested_frame()
    frame['ordered'] = pd.Categorical(['lo', 'hi', None, 'lo', 'hi', 'lo'],
                                      categories=['lo', 'hi'], ordered=True)
    frame['when'] = pd.to_datetime(['2024-01-01', None, '2024-01-03', '2024-01-04', None, '2024-01-06'])
    assert tv.filter(frame, 'label not in ["a"]').index.tolist() == ['c2', 'c4']
    assert tv.filter(frame, 'ordered != "lo"').index.tolist() == ['c1', 'c4']
    assert tv.filter(frame, 'ordered > "lo"').index.tolist() == ['c1', 'c4']
    day = pd.Timestamp('2024-01-01')
    assert tv.filter(frame, 'when != @day').index.tolist() == ['c2', 'c3', 'c5']
    # dtypes of the returned rows are the original ones
    out = tv.filter(frame, 'label != "a"')
    assert out['score'].dtype == float and out['label'].dtype == object
    # a boolean Series is accepted as a condition (aligned by index; NA drops)
    mask = pd.Series([True, pd.NA, False, True, True, False], index=frame.index, dtype='boolean')
    assert tv.filter(frame, mask).index.tolist() == ['c0', 'c3', 'c4']
    assert tv.filter(frame, mask.iloc[::-1]).index.tolist() == ['c0', 'c3', 'c4']


def test_at_name_in_genexpr_lambda_and_comprehension():
    frame = nested_frame()
    limit = 4.0
    sizes = [len(tv.filter(frame, 'score > @limit')) for _ in range(2)]
    assert sizes == [2, 2]
    assert list(len(tv.filter(frame, 'score > @limit')) for _ in range(1)) == [2]
    assert {k: len(tv.filter(frame, 'score > @limit')) for k in 'a'} == {'a': 2}
    run = lambda: tv.filter(frame, 'score > @limit')   # noqa: E731
    assert len(run()) == 2
    assert len(list(map(lambda _: tv.filter(frame, 'score > @limit'), [0]))[0]) == 2


def _helper_filter(frame):
    return tv.filter(frame, 'score > @THRESHOLD')


def test_at_name_ambiguous_global_raises():
    frame = nested_frame()
    assert len(_helper_filter(frame)) == 3              # global only: fine

    def outer():
        THRESHOLD = 5.0                                 # noqa: F841 (shadowing local)
        return _helper_filter(frame)
    with pytest.raises(NameError, match='ambiguous @THRESHOLD'):
        outer()


def idents_object():
    obs = pd.DataFrame({'cluster': pd.Categorical(['0', '1', '0', '2']), 'sample': list('aabb')},
                       index=[f'c{i}' for i in range(4)])
    obj = sctidy_object(ad.AnnData(np.arange(8, dtype=float).reshape(4, 2), obs=obs))
    return obj.set_idents('cluster')


def test_select_and_mutate_protect_registered_idents():
    obj = idents_object()
    with pytest.raises(ValueError, match="drop the registered idents column 'cluster'.*set_idents"):
        obj.select('sample')
    with pytest.raises(ValueError, match="drop the registered idents column"):
        tv.select(obj, 'sample')
    with pytest.raises(ValueError, match='non-categorical.*set_idents'):
        obj.mutate(cluster=lambda d: d['sample'] + 'x')
    with pytest.raises(ValueError, match='non-categorical'):
        obj.mutate(cluster='sample', inplace=True)
    assert obj.meta['cluster'].dtype == 'category'
    # keeping it, or switching idents first, works
    assert obj.select('cluster').meta.columns.tolist() == ['cluster']
    other = obj.set_idents('sample')
    assert other.select('sample').meta.columns.tolist() == ['sample']


def test_metadata_verbs_share_matrices_and_detach_metadata():
    a = ad.AnnData(sparse.random(5, 4, density=.5, format='csr', random_state=0),
                   obs=pd.DataFrame({'x': range(5), 'payload': [{'v': [i]} for i in range(5)]},
                                    index=[f'c{i}' for i in range(5)]),
                   var=pd.DataFrame({'g': list('abcd')}, index=list('ABCD')))
    a.layers['counts'] = a.X.copy()
    a.obsm['X_umap'] = np.zeros((5, 2))
    a.obsp['distances'] = sparse.identity(5, format='csr')
    a.uns['note'] = {'k': [1]}
    obj = sctidy_object(a.copy())       # passed directly: results share its matrices
    a = obj._adata                      # (a held AnnData is copied: test_tidy_verbs.py)
    before_obs = a.obs.copy(deep=True)
    for result in (obj.select('x'), obj.mutate(y='x * 2'), tv.mutate(obj, y='x + 1'),
                   obj.select_features('g')):
        out = result._adata             # internal state: reading .adata unshares
        # Matrices are read-only aliases of the input's (slot-level sharing).
        for mine, theirs in ((out.X, a.X), (out.layers['counts'], a.layers['counts']),
                             (out.obsp['distances'], a.obsp['distances'])):
            assert np.shares_memory(mine.data, theirs.data) and not mine.data.flags.writeable
        assert np.shares_memory(out.obsm['X_umap'], a.obsm['X_umap'])
        assert not out.obsm['X_umap'].flags.writeable and a.obsm['X_umap'].flags.writeable
        out.obs['new'] = 1
        out.var['new'] = 1
        out.uns['note']['k'].append(2)
    pd.testing.assert_frame_equal(a.obs, before_obs)
    assert 'new' not in a.var and a.uns['note'] == {'k': [1]}
    mutated = obj.mutate(y='x * 2')
    mutated.meta['payload'].iloc[0]['v'].append(9)
    assert a.obs['payload'].iloc[0] == {'v': [0]}


def test_subset_restores_category_colours_and_warns_at_call_site():
    obs = pd.DataFrame({'cluster': pd.Categorical(['a', 'b', 'a', 'c'], categories=['a', 'b', 'c']),
                        'other': pd.Categorical(['x', 'y', 'x', 'y'])},
                       index=[f'c{i}' for i in range(4)])
    a = ad.AnnData(np.ones((4, 2)), obs=obs)
    a.uns['cluster_colors'] = ['#111111', '#222222', '#333333']
    a.uns['other_colors'] = ['#aaaaaa']            # mismatched length: left as AnnData leaves it
    obj = sctidy_object(a)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = obj.filter('cluster == "a"')
    assert out.meta['cluster'].cat.categories.tolist() == ['a', 'b', 'c']
    assert list(out.adata.uns['cluster_colors']) == ['#111111', '#222222', '#333333']
    reassess = [w for w in caught if 'subset inherits representations' in str(w.message)]
    assert reassess and all(w.filename == __file__ for w in reassess)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        tv.subset(obj, cells=['c0', 'c1'])
    assert [w.filename for w in caught if 'subset inherits' in str(w.message)] == [__file__]


def test_tables_path_does_not_import_anndata_or_scipy():
    code = ('import sys\nimport pandas as pd\nfrom sctidy.core import verbs\n'
            'f = pd.DataFrame({"x": [1, None], "s": ["a", None]})\n'
            'verbs.filter(f, "x != 2"); verbs.select(f, "x"); verbs.mutate(f, y="x + 1")\n'
            'verbs.count(f, "s"); verbs.group_by(f, "s").summarise(n=("x", "size"))\n'
            'bad = [m for m in ("anndata", "scipy") if m in sys.modules]\n'
            'assert not bad, bad\n')
    import os
    import sys
    from pathlib import Path
    root = str(Path(__file__).resolve().parents[2])
    subprocess.run([sys.executable, '-B', '-c', code], check=True,
                   env={**os.environ, 'PYTHONPATH': root})


# ------------------------------------------------------- col expressions ---
COL_CONDITIONS = {
    'filter_score_ne': tv.col.score != 3,
    'filter_label_ne': tv.col.label != 'a',
    'filter_celltype_ne': tv.col.celltype != 'T',
    'filter_and': (tv.col.score > 0) & (tv.col.label != 'b'),
    'filter_or_isna': tv.col.score.isna() | (tv.col.score > 4),
}


@pytest.mark.parametrize('key', sorted(COL_CONDITIONS))
def test_col_filter_na_matches_dplyr(dplyr, key):
    frame = nested_frame()
    assert tv.filter(frame, COL_CONDITIONS[key]).index.tolist() == dplyr[key]
    obj = sctidy_object(ad.AnnData(np.zeros((6, 1)), obs=frame.copy()))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        assert obj.filter(COL_CONDITIONS[key]).meta.index.tolist() == dplyr[key]


def test_col_matches_string_conditions_and_na_variants():
    col = tv.col
    frame = nested_frame()
    frame['ordered'] = pd.Categorical(['lo', 'hi', None, 'lo', 'hi', 'lo'],
                                      categories=['lo', 'hi'], ordered=True)
    frame['when'] = pd.to_datetime(['2024-01-01', None, '2024-01-03', '2024-01-04', None, '2024-01-06'])
    frame['pct.1'] = [.1, .2, .3, .4, .5, .6]
    before = frame.copy(deep=True)
    day = pd.Timestamp('2024-01-01')
    pairs = [('label not in ["a"]', ~col.label.isin(['a'])),
             ('ordered != "lo"', col.ordered != 'lo'),
             ('ordered > "lo"', col.ordered > 'lo'),
             ('when != @day', col.when != day),
             ('score > 2', 2 < col.score),
             ('label.str.contains("a")', col.label.str.contains('a')),
             ('`pct.1` > 0.35', col('pct.1') > .35),
             ('`pct.1` > 0.35', col['pct.1'] > .35)]
    for text, expression in pairs:
        assert tv.filter(frame, expression).index.tolist() == tv.filter(frame, text).index.tolist(), text
    # Comparisons with a missing value are NA; isna() still sees the missing rows.
    assert tv.filter(frame, ~(col.label == 'a')).index.tolist() == ['c2', 'c4']
    assert tv.filter(frame, col.label.str.upper().isin(['A'])).index.tolist() == ['c0', 'c3']
    assert tv.filter(frame, col.ordered.isna()).index.tolist() == ['c2']
    assert tv.filter(frame, col.when.isna()).index.tolist() == ['c1', 'c4']
    assert tv.filter(frame, np.log(col.score) > 1).index.tolist() == ['c2', 'c4', 'c5']
    out = tv.filter(frame, col.label != 'a')
    assert out['score'].dtype == float and out['label'].dtype == object
    pd.testing.assert_frame_equal(frame, before)


def test_col_mutate_summarise_and_subset():
    col = tv.col
    frame = nested_frame()
    out = tv.mutate(frame, double=col.score * 2, plus=col.double + 1, flag=col.score > 2)
    np.testing.assert_array_equal(out['plus'], frame['score'] * 2 + 1)
    assert out['flag'].tolist() == [False, False, True, False, True, True]   # pandas values, as strings
    pd.testing.assert_frame_equal(out, tv.mutate(frame, double='score * 2', plus='double + 1',
                                                 flag='score > 2'))
    summary = tv.group_by(frame, 'sample').summarise(top=col.score.max(), n_a=(col.label == 'a').sum())
    expected = tv.group_by(frame, 'sample').summarise(top=('score', 'max'),
                                                      n_a=lambda d: (d['label'] == 'a').sum())
    pd.testing.assert_frame_equal(summary, expected)
    assert tv.summarise(frame, m=col.score.mean()).loc[0, 'm'] == pytest.approx(15 / 4)
    obj = sctidy_object(ad.AnnData(np.zeros((6, 2)), obs=frame.copy(),
                                  var=pd.DataFrame({'kind': ['a', None]}, index=['g1', 'g2'])))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        sub = obj.subset(cells=col.sample == 's1', features=col.kind != 'b')
        assert sub.meta.index.tolist() == ['c0', 'c1'] and list(sub._adata.var_names) == ['g1']
        assert tv.mutate(obj, double=col.score * 2).meta['double'].tolist()[:1] == [2.0]


def test_col_errors_name_the_expression():
    col = tv.col
    frame = nested_frame()
    with pytest.raises(KeyError, match=r"unknown column 'scor'.*col\.scor > 1"):
        tv.filter(frame, col.scor > 1)
    with pytest.raises(TypeError, match='col needs a column'):
        tv.filter(frame, col)
    with pytest.raises(TypeError, match='col needs a column'):
        tv.mutate(frame, x=col)
    with pytest.raises(TypeError, match='no truth value'):
        tv.filter(frame, (col.score > 1) and (col.score < 5))
    with pytest.raises(TypeError, match='isin'):
        'a' in col.label
    with pytest.raises(TypeError, match='not iterable'):
        list(col.label)
    with pytest.raises(TypeError, match='tuple aggregations'):
        tv.summarise(frame, m=('score', col.score))
    with pytest.raises(TypeError, match='must be boolean'):
        tv.filter(frame, col.score + 1)
    with pytest.raises(TypeError, match='non-empty column name'):
        col('')
    with pytest.raises(AttributeError):
        col._private
    assert repr(col['pct.1'] >= 2) == "(col['pct.1'] >= 2)"
    assert repr(col.label.str.contains('a', case=False)) == "col.label.str.contains('a', case=False)"


def test_col_in_pipeline():
    from sctidy.core.pipeline import exec_pipeline
    source = '''
from sctidy.core import verbs as tv
for col in ["unrelated"]:          # a loop variable does not shadow tv.col
    pass
result = frame >>> tv.filter(tv.col.score > 2) >>> tv.count("sample")
'''
    frame = nested_frame()
    ns = exec_pipeline(source, {'frame': frame}, 'tidy_col.pyp')
    expected = tv.count(tv.filter(frame, 'score > 2'), 'sample')
    pd.testing.assert_frame_equal(ns['result'], expected)


# ---------------------------------------------------------------- arrange ---
def strings_frame():
    return pd.DataFrame({'x': ['b', 'B', 'a', 'A', '_x', '\u00e9', None],
                         'v': [2, np.nan, 1, np.nan, 3, np.nan, 2]},
                        index=[f's{i}' for i in range(7)])


ARRANGE_KEYS = {
    'arrange_score': (nested_frame, ('score',)),
    'arrange_desc_score': (nested_frame, (tv.desc('score'),)),
    'arrange_celltype_desc_label': (nested_frame, ('celltype', tv.desc('label'))),
    'arrange_desc_celltype': (nested_frame, (tv.desc('celltype'),)),
    'arrange_donor_sample': (nested_frame, ('donor', 'sample')),
    'arrange_neg_score': (nested_frame, (-tv.col.score,)),
    'arrange_nchar_score': (nested_frame, (tv.col.label.str.len(), 'score')),
    'arrange_strings': (strings_frame, ('x',)),
    'arrange_desc_strings': (strings_frame, (tv.desc('x'),)),
    'arrange_nan': (strings_frame, ('v',)),
    'arrange_desc_nan': (strings_frame, (tv.desc('v'),)),
}


@pytest.mark.parametrize('key', sorted(ARRANGE_KEYS))
def test_arrange_matches_dplyr(dplyr, key):
    make, keys = ARRANGE_KEYS[key]
    frame = make()
    before = frame.copy(deep=True)
    out = tv.arrange(frame, *keys)
    assert out.index.tolist() == dplyr[key]
    pd.testing.assert_frame_equal(out, before.loc[dplyr[key]])
    pd.testing.assert_frame_equal(frame, before)
    # string spellings stay usable for every dtype after reordering
    assert out.dtypes.equals(before.dtypes)


def test_arrange_object_reorders_cells_and_matrices():
    obs = nested_frame()
    adata = ad.AnnData(np.arange(12, dtype=float).reshape(6, 2), obs=obs.copy())
    adata.layers['counts'] = sparse.csr_matrix(adata.X * 10)
    adata.obsm['X_umap'] = np.arange(12, dtype=float).reshape(6, 2) + .5
    adata.obsp['distances'] = sparse.csr_matrix(np.arange(36, dtype=float).reshape(6, 6))
    adata.uns['celltype_colors'] = ['#111111', '#222222', '#333333']
    obj = sctidy_object(adata)
    order = ['c5', 'c4', 'c2', 'c0', 'c1', 'c3']
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        out = obj.arrange(tv.desc('score'))
    position = [obs.index.get_loc(cell) for cell in order]
    assert out.meta.index.tolist() == order
    np.testing.assert_array_equal(out._adata.X, adata.X[position])
    np.testing.assert_array_equal(out._adata.layers['counts'].toarray(), adata.layers['counts'].toarray()[position])
    np.testing.assert_array_equal(out._adata.obsm['X_umap'], adata.obsm['X_umap'][position])
    np.testing.assert_array_equal(out._adata.obsp['distances'].toarray(),
                                  adata.obsp['distances'].toarray()[np.ix_(position, position)])
    assert list(out.meta['celltype'].cat.categories) == ['B', 'T', 'NK']      # unused level kept
    assert list(out.meta['donor'].cat.categories) == ['d1', 'd2', 'd3']
    assert out._adata.uns['celltype_colors'] == ['#111111', '#222222', '#333333']
    assert adata.obs_names.tolist() == obs.index.tolist()                    # input untouched
    assert tv.arrange(adata, tv.desc('score')).meta.index.tolist() == order  # AnnData input
    same = obj.arrange('sample', inplace=True)
    assert same is obj and obj._adata is not adata and obj.meta.index.tolist() == obs.index.tolist()
    from sctidy.core.pipeline import exec_pipeline
    ns = exec_pipeline('result = obj >>> tv.arrange(tv.desc(tv.col.score))', {'obj': obj, 'tv': tv},
                       'tidy_arrange.pyp')
    assert ns['result'].meta.index.tolist() == order


def test_arrange_errors():
    frame = nested_frame()
    with pytest.raises(KeyError, match="unknown column 'scor'"):
        tv.arrange(frame, 'scor')
    with pytest.raises(TypeError, match='desc\\(desc'):
        tv.desc(tv.desc('score'))
    with pytest.raises(TypeError, match='Selector'):
        tv.arrange(frame, tv.col_contains('s'))
    with pytest.raises(TypeError, match='col needs a column'):
        tv.arrange(frame, tv.col)
    with pytest.raises(TypeError, match='no common order'):
        tv.arrange(frame.assign(mixed=[1, 'a', 2, 3, 4, 5]), 'mixed')
    with pytest.raises(TypeError, match='not supported for DataFrame'):
        tv.arrange(frame, 'score', inplace=True)
    with pytest.raises(ValueError, match='length 6'):
        tv.arrange(frame, tv.col.score.to_numpy()[:3])
    assert tv.arrange(frame).index.tolist() == frame.index.tolist()
