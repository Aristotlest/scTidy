"""Tidy verbs (dplyr/Seurat-style) on sctidy_object metadata: synthetic, pure Python."""
import json
from pathlib import Path
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.core import verbs as tv
from sctidy.core.pipeline import exec_pipeline
from sctidy.core.tidy_object import sctidy_object
from sctidy.core.verbs import col_contains, col_ends_with, col_matches, col_starts_with, everything

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.filterwarnings('ignore:subset inherits representations:UserWarning')
MODULE_CUTOFF = 250.0


def make_adata():
    obs = pd.DataFrame({
        'sample': ['s1', 's1', 's2', 's2', 's2', 's1'],
        'celltype': pd.Categorical(['T', 'B', 'T', 'T', None, 'NK'],
                                   categories=['B', 'T', 'NK', 'unused'], ordered=True),
        'nCount_RNA': [100., 200., np.nan, 400., 500., 600.],
        'percent.mt': [1., 2., 3., 4., 5., 6.],
        'is_doublet': pd.array([False, None, False, True, False, False], dtype='boolean'),
        'note': [{'k': [1]}, None, 'x', 'y', 'z', 'w'],
    }, index=[f'c{i}' for i in range(6)])
    var = pd.DataFrame({'gene_symbol': ['CD3E', 'MS4A1', 'NKG7', 'GNLY'],
                        'highly_variable': [True, False, True, False],
                        'mt_fraction': [0., 0., .1, .2]},
                       index=['CD3E', 'MS4A1', 'NKG7', 'GNLY'])
    x = np.arange(24, dtype=float).reshape(6, 4)
    a = ad.AnnData(x, obs=obs, var=var)
    a.layers['counts'] = sparse.csr_matrix(x * 10)
    a.obsm['X_umap'] = np.arange(12, dtype=float).reshape(6, 2) + .5
    a.obsm['X_pca'] = np.arange(18, dtype=float).reshape(6, 3) - 1
    a.obsp['distances'] = sparse.identity(6, format='csr')
    a.uns['sctidy'] = {'schema_version': '1.0', 'sources': {'X': {'kind': 'log1p_normalized'}},
                       'reductions': {'tsne_custom': {'key': 'X_pca', 'source': 'unknown'}},
                       'defaults': {'source': 'X'}}
    a.uns['keep'] = {'v': 1}
    return a


def snapshot(a):
    return (a.obs.copy(deep=True), a.var.copy(deep=True), a.X.copy(),
            {k: v.copy() for k, v in a.obsm.items()}, a.shape)


def assert_unchanged(a, snap):
    obs, var, x, obsm, shape = snap
    pd.testing.assert_frame_equal(a.obs, obs)
    pd.testing.assert_frame_equal(a.var, var)
    np.testing.assert_array_equal(a.X, x)
    assert a.shape == shape and set(a.obsm) == set(obsm)
    for k, v in obsm.items():
        np.testing.assert_array_equal(a.obsm[k], v)


@pytest.fixture
def a():
    return make_adata()


@pytest.fixture
def obj(a):
    return sctidy_object(a)


# ----------------------------------------------------------------- access ---
def test_metadata_alias_and_column_access(obj, a):
    assert obj.metadata is a.obs and obj.metadata is obj.meta
    col = obj['nCount_RNA']
    assert col.name == 'nCount_RNA' and col.index.equals(a.obs_names)
    col.iloc[0] = -1
    assert a.obs['nCount_RNA'].iloc[0] == 100.
    assert obj['celltype'].cat.categories.tolist() == ['B', 'T', 'NK', 'unused']
    obj['note'].iloc[0]['k'].append(2)
    assert a.obs['note'].iloc[0] == {'k': [1]}
    with pytest.raises(KeyError, match="did you mean 'nCount_RNA'"):
        obj['nCount_RN']
    with pytest.raises(KeyError, match="did you mean 'sample'"):
        obj['Sample']
    with pytest.raises(TypeError):
        obj[0]
    with pytest.raises(TypeError):
        iter(obj)


# -------------------------------------------------------------- selectors ---
def test_selectors_resolve_like_tidyselect():
    cols = ['nCount_RNA', 'nFeature_RNA', 'percent.mt', 'sample', 'Sample_type']
    assert col_starts_with('n').resolve(cols) == ['nCount_RNA', 'nFeature_RNA']
    assert col_starts_with('N', ignore_case=False).resolve(cols) == []
    assert col_contains('rna').resolve(cols) == ['nCount_RNA', 'nFeature_RNA']
    assert col_contains('rna', ignore_case=False).resolve(cols) == []
    assert col_ends_with('.MT').resolve(cols) == ['percent.mt']
    assert col_matches(r'^n.*_RNA$').resolve(cols) == ['nCount_RNA', 'nFeature_RNA']
    assert col_matches(r'\.').resolve(cols) == ['percent.mt']   # regex, not literal
    assert col_contains('.').resolve(cols) == ['percent.mt']    # literal
    # Order: by pattern, then table order; de-duplicated.
    assert col_starts_with(['s', 'n']).resolve(cols) == ['sample', 'Sample_type', 'nCount_RNA', 'nFeature_RNA']
    assert col_contains(('rna', 'mt')).resolve(cols) == ['nCount_RNA', 'nFeature_RNA', 'percent.mt']
    assert everything().resolve(cols) == cols
    assert repr(col_contains('a', ignore_case=False)) == "col_contains('a', ignore_case=False)"
    assert repr(col_ends_with(['_a', '_b'])) == "col_ends_with(['_a', '_b'])"
    with pytest.raises(ValueError):
        col_contains([])
    # R c(...) is one list argument; separate positional patterns are not accepted.
    with pytest.raises(TypeError):
        col_starts_with('s', 'n')
    with pytest.raises(TypeError, match='flat list'):
        col_matches(['a', ['b']])
    with pytest.raises(TypeError):
        col_starts_with('')
    with pytest.raises(TypeError):
        col_ends_with('x', ignore_case='yes')
    import re
    with pytest.raises(re.error):
        col_matches('(')


# ----------------------------------------------------------------- select ---
def test_select_keeps_only_obs_columns(obj, a):
    snap = snapshot(a)
    out = obj.select('sample', col_starts_with('nc'))
    assert isinstance(out, sctidy_object) and out is not obj and out.adata is not a
    assert out.meta.columns.tolist() == ['sample', 'nCount_RNA']
    assert out.adata.shape == a.shape
    pd.testing.assert_frame_equal(out.features, a.var)
    np.testing.assert_array_equal(out.adata.X, a.X)
    assert set(out.adata.obsm) == {'X_umap', 'X_pca'} and 'distances' in out.adata.obsp
    assert out.adata.uns['keep'] == {'v': 1}
    assert_unchanged(a, snap)
    # Lists are flattened; order follows the request; duplicates are removed.
    assert obj.select(['percent.mt', 'sample'], 'sample').meta.columns.tolist() == ['percent.mt', 'sample']
    # everything() after a name moves it to the front (dplyr relocate idiom).
    assert obj.select('note', everything()).meta.columns.tolist()[:2] == ['note', 'sample']


def test_select_drop_mechanism_and_errors(obj, a):
    assert obj.select(drop='note').meta.columns.tolist() == [
        'sample', 'celltype', 'nCount_RNA', 'percent.mt', 'is_doublet']
    assert obj.select(drop=[col_contains('mt'), 'note']).meta.columns.tolist() == [
        'sample', 'celltype', 'nCount_RNA', 'is_doublet']
    assert obj.select(everything(), drop=col_starts_with('n')).meta.columns.tolist() == [
        'sample', 'celltype', 'percent.mt', 'is_doublet']  # nCount_RNA and note dropped
    assert obj.select(col_starts_with(['n', 's']), drop='note').meta.columns.tolist() == ['nCount_RNA', 'sample']
    assert obj.select(col_starts_with('zzz')).meta.columns.tolist() == []
    with pytest.raises(KeyError, match="did you mean 'celltype'"):
        obj.select('cell_type')
    with pytest.raises(KeyError, match="did you mean 'percent.mt'"):
        obj.select(drop='percent_mt')
    with pytest.raises(TypeError, match='at least one'):
        obj.select()
    with pytest.raises(TypeError):
        obj.select(3)
    with pytest.raises(TypeError, match='inplace'):
        obj.select('sample', inplace='yes')


def test_select_inplace_returns_self(obj, a):
    assert obj.select('sample', inplace=True) is obj
    assert obj.adata is a and a.obs.columns.tolist() == ['sample']


def test_select_features(obj, a):
    out = obj.select_features(col_contains('symbol'), 'highly_variable')
    assert out.features.columns.tolist() == ['gene_symbol', 'highly_variable']
    assert a.var.shape[1] == 3 and out.meta.shape[1] == a.obs.shape[1]
    assert out.adata.var_names.equals(a.var_names)
    assert obj.select_features(drop=col_ends_with('fraction')).features.columns.tolist() == [
        'gene_symbol', 'highly_variable']
    with pytest.raises(KeyError, match="did you mean 'gene_symbol'"):
        obj.select_features('gene_symbols')
    assert tv.select_features(obj, 'gene_symbol', inplace=True) is obj
    assert a.var.columns.tolist() == ['gene_symbol']


# ----------------------------------------------------------------- filter ---
def test_filter_query_na_categorical_and_warning(obj, a):
    snap = snapshot(a)
    with pytest.warns(UserWarning, match='reassessment'):
        out = obj.filter('nCount_RNA > 150')
    # NaN nCount_RNA (c2) is dropped, as in dplyr.
    assert out.meta.index.tolist() == ['c1', 'c3', 'c4', 'c5']
    assert out.adata.shape == (4, 4)
    np.testing.assert_array_equal(out.adata.X, a.X[[1, 3, 4, 5]])
    np.testing.assert_array_equal(out.adata.obsm['X_umap'], a.obsm['X_umap'][[1, 3, 4, 5]])
    cat = out.meta['celltype']
    assert cat.cat.categories.tolist() == ['B', 'T', 'NK', 'unused'] and cat.cat.ordered
    assert_unchanged(a, snap)
    # Categorical comparison: NA celltype (c4) is not == 'T' and not kept.
    assert obj.filter("celltype == 'T'").meta.index.tolist() == ['c0', 'c2', 'c3']
    assert obj.filter("celltype in ['B', 'NK']").meta.index.tolist() == ['c1', 'c5']
    assert obj.filter("sample not in ['s1']").meta.index.tolist() == ['c2', 'c3', 'c4']
    # Nullable boolean NA (c1) is dropped.
    assert obj.filter('is_doublet == False').meta.index.tolist() == ['c0', 'c2', 'c4', 'c5']
    assert obj.filter('`percent.mt` < 3').meta.index.tolist() == ['c0', 'c1']
    # Multiple conditions are ANDed; strings and callables mix.
    out = obj.filter("sample == 's1'", lambda m: m['percent.mt'] > 1.5)
    assert out.meta.index.tolist() == ['c1', 'c5']
    # Callables receive a detached copy.
    def bad(m):
        m['sample'] = 'changed'
        return m['percent.mt'] > 0
    obj.filter(bad)
    assert a.obs['sample'].iloc[0] == 's1'


def test_filter_at_variables_resolve_in_caller_scope(obj):
    cutoff = 450.
    assert obj.filter('nCount_RNA > @cutoff').meta.index.tolist() == ['c4', 'c5']
    assert obj.filter('nCount_RNA < @MODULE_CUTOFF').meta.index.tolist() == ['c0', 'c1']
    keep = ['s2']
    assert tv.filter(obj, 'sample in @keep').meta.index.tolist() == ['c2', 'c3', 'c4']

    def nested():
        local_cut = 550.
        return obj.filter('nCount_RNA > @local_cut')
    assert nested().meta.index.tolist() == ['c5']
    with pytest.raises(NameError, match='@not_defined_anywhere'):
        obj.filter('nCount_RNA > @not_defined_anywhere')


def test_filter_errors(obj, a):
    snap = snapshot(a)
    with pytest.raises(KeyError, match="did you mean 'nCount_RNA'"):
        obj.filter('nCount_RN > 1')
    with pytest.raises(TypeError, match='boolean'):
        obj.filter('nCount_RNA + 1')
    with pytest.raises(TypeError, match='boolean'):
        obj.filter(lambda m: m['sample'])
    with pytest.raises(ValueError, match='length'):
        obj.filter(lambda m: [True, False])
    with pytest.raises(ValueError, match='aligned'):
        obj.filter(lambda m: pd.Series(True, index=list('abcdef')))
    with pytest.raises(ValueError, match='no cells'):
        obj.filter('nCount_RNA > 1e9')
    with pytest.raises(TypeError):
        obj.filter(1)
    with pytest.raises(ValueError):
        obj.filter('   ')
    assert_unchanged(a, snap)


def test_filter_inplace_rebinds_wrapper(obj, a):
    snap = snapshot(a)
    assert obj.filter("sample == 's2'", inplace=True) is obj
    assert obj.adata.n_obs == 3 and obj.adata is not a
    assert obj.meta['celltype'].cat.categories.tolist() == ['B', 'T', 'NK', 'unused']
    # The AnnData originally wrapped is not sliced (wrapper rebinding, as filter_qc).
    assert_unchanged(a, snap)


def test_filter_aligned_series_mask(obj):
    mask = pd.Series([True, False, True, False, True, False], index=[f'c{i}' for i in range(6)])[::-1]
    assert obj.filter(lambda m: mask).meta.index.tolist() == ['c0', 'c2', 'c4']


# ----------------------------------------------------------------- subset ---
def test_subset_cells_and_features(obj, a):
    snap = snapshot(a)
    out = obj.subset(cells="sample == 's1'", features=['NKG7', 'CD3E'])
    assert out.meta.index.tolist() == ['c0', 'c1', 'c5']
    assert out.adata.var_names.tolist() == ['CD3E', 'NKG7']     # original order
    np.testing.assert_array_equal(out.adata.X, a.X[np.ix_([0, 1, 5], [0, 2])])
    assert out.adata.layers['counts'].shape == (3, 2)
    assert obj.subset(cells=['c3', 'c0']).meta.index.tolist() == ['c0', 'c3']
    assert obj.subset(cells=np.array([True, False] * 3)).meta.index.tolist() == ['c0', 'c2', 'c4']
    assert obj.subset(cells=lambda m: m['percent.mt'] >= 5).meta.index.tolist() == ['c4', 'c5']
    assert obj.subset(features=col_starts_with('N')).adata.var_names.tolist() == ['NKG7']
    assert obj.subset(features='highly_variable').adata.var_names.tolist() == ['CD3E', 'NKG7']
    assert obj.subset(features='mt_fraction > 0').adata.var_names.tolist() == ['NKG7', 'GNLY']
    assert obj.subset(features=[True, False, False, True]).adata.var_names.tolist() == ['CD3E', 'GNLY']
    out = obj.subset()
    assert out.adata.shape == a.shape and out.adata is not a
    assert_unchanged(a, snap)
    with pytest.raises(KeyError, match="did you mean 'CD3E'"):
        obj.subset(features=['CD3e'])
    with pytest.raises(KeyError, match="did you mean 'c1'"):
        obj.subset(cells=['c1', 'c11'])
    with pytest.raises(TypeError):
        obj.subset(cells=[1, 2])
    with pytest.raises(ValueError, match='no features'):
        obj.subset(features=col_starts_with('zzz'))
    threshold = 0.15
    assert obj.subset(features='mt_fraction > @threshold').adata.var_names.tolist() == ['GNLY']
    assert obj.subset(cells=['c0', 'c1'], inplace=True) is obj and obj.adata.n_obs == 2
    assert_unchanged(a, snap)


@pytest.mark.parametrize('cells', [
    "sample == 's1'", ['c5', 'c0', 'c1', 'c5'], np.array([True, True, False, False, False, True]),
    col_matches('^c[015]$'), lambda m: m['sample'] == 's1',
])
def test_subset_invert_cells(obj, cells):
    out = obj.subset(cells=cells, invert=True)
    assert out.meta.index.tolist() == ['c2', 'c3', 'c4']
    assert out.adata.var_names.equals(obj.adata.var_names)


@pytest.mark.parametrize('features', [
    'highly_variable', ['NKG7', 'CD3E', 'NKG7'], [True, False, True, False],
])
def test_subset_invert_features(obj, features):
    out = tv.subset(obj, features=features, invert=True)
    assert out.adata.var_names.tolist() == ['MS4A1', 'GNLY']
    assert out.meta.index.equals(obj.meta.index)


def test_subset_invert_both_axes_and_entry_points(obj, a):
    snap = snapshot(a)
    sample = 's1'
    options = dict(cells='sample == @sample', features=['CD3E', 'NKG7'], invert=True)
    for out in (obj.subset(**options), tv.subset(obj, **options), tv.subset(a, **options)):
        assert isinstance(out, sctidy_object) and out is not obj
        assert out.meta.index.tolist() == ['c2', 'c3', 'c4']
        assert out.adata.var_names.tolist() == ['MS4A1', 'GNLY']
        np.testing.assert_array_equal(out.adata.X, a.X[np.ix_([2, 3, 4], [1, 3])])
        assert out.adata.uns['keep'] == a.uns['keep']
    assert_unchanged(a, snap)


def test_subset_invert_defaults_to_false(obj):
    options = dict(cells=['c5', 'c1'], features='highly_variable')
    default = obj.subset(**options).adata
    explicit = obj.subset(**options, invert=False).adata
    pd.testing.assert_frame_equal(default.obs, explicit.obs)
    pd.testing.assert_frame_equal(default.var, explicit.var)
    np.testing.assert_array_equal(default.X, explicit.X)


@pytest.mark.parametrize('cells', ["sample == 'absent'", [], [False] * 6, col_starts_with('zzz')])
def test_subset_invert_no_matches(obj, cells):
    with pytest.raises(ValueError, match='no cells selected'):
        obj.subset(cells=cells, invert=False)
    out = obj.subset(cells=cells, invert=True)
    assert out.meta.index.equals(obj.meta.index)
    np.testing.assert_array_equal(out.adata.X, obj.adata.X)


def test_subset_invert_boundaries(obj):
    assert obj.subset(features=[], invert=True).adata.var_names.equals(obj.adata.var_names)
    with pytest.raises(ValueError, match='no cells selected'):
        obj.subset(cells=everything(), invert=True)
    with pytest.raises(ValueError, match='no features selected'):
        tv.subset(obj, features=everything(), invert=True)
    with pytest.raises(ValueError, match='no cells or features selected'):
        obj.subset(invert=True)
    with pytest.raises(KeyError, match='c11'):
        obj.subset(cells=['c1', 'c11'], invert=True)
    with pytest.raises(KeyError, match='CD3e'):
        tv.subset(obj, cells=everything(), features=['CD3e'], invert=True)
    with pytest.raises(KeyError, match='unknown_column'):
        obj.subset(cells='unknown_column > 0', invert=True)
    with pytest.raises(TypeError, match='invert must be bool'):
        tv.subset(obj, cells=['c0'], invert=1)


def test_subset_invert_inplace_and_drop_levels(obj):
    with pytest.warns(UserWarning, match='subset inherits representations'):
        out = obj.subset(cells="celltype == 'T'", invert=np.bool_(True), drop_levels=True, inplace=True)
    assert out is obj
    assert obj.meta.index.tolist() == ['c1', 'c4', 'c5']  # NA did not match, so it stays
    assert obj['celltype'].cat.categories.tolist() == ['B', 'NK']


# ----------------------------------------------------------------- mutate ---
def test_mutate_expressions_callables_scalars_arrays(obj, a):
    snap = snapshot(a)
    offset = 10
    out = obj.mutate(log_n='log(nCount_RNA)', double='nCount_RNA * 2', plus='double + @offset',
                     tag="'fixed'", flag=lambda m: m['sample'] == 's1', batch=1,
                     arr=np.arange(6), cat=pd.Categorical(list('xyxyxy'), categories=['y', 'x']),
                     centered='nCount_RNA - nCount_RNA.mean()')
    m = out.meta
    np.testing.assert_allclose(m['log_n'], np.log(a.obs['nCount_RNA']))
    np.testing.assert_allclose(m['plus'], a.obs['nCount_RNA'] * 2 + 10)
    assert (m['tag'] == 'fixed').all() and (m['batch'] == 1).all()
    assert m['flag'].tolist() == [True, True, False, False, False, True]
    assert m['arr'].tolist() == list(range(6))
    assert m['cat'].cat.categories.tolist() == ['y', 'x']
    np.testing.assert_allclose(m['centered'], a.obs['nCount_RNA'] - a.obs['nCount_RNA'].mean())
    assert out.adata.shape == a.shape
    assert_unchanged(a, snap)
    # Replace an existing column; Series aligned by index, not position.
    shuffled = pd.Series([5., 4, 3, 2, 1, 0], index=[f'c{i}' for i in range(6)])[::-1]
    out = obj.mutate(percent_mt=shuffled, **{'percent.mt': shuffled})
    assert out.meta['percent.mt'].tolist() == [5., 4, 3, 2, 1, 0]
    assert out.meta.columns.tolist()[-1] == 'percent_mt'


def test_mutate_errors_and_inplace(obj, a):
    snap = snapshot(a)
    with pytest.raises(ValueError, match='aligned'):
        obj.mutate(x=pd.Series(range(6), index=list('abcdef')))
    with pytest.raises(ValueError, match='length 6'):
        obj.mutate(x=[1, 2])
    with pytest.raises(KeyError, match="did you mean 'sample'"):
        obj.mutate(x='sampel + 1')
    with pytest.raises(KeyError):          # bare strings are expressions, quote literals
        obj.mutate(x='fixed')
    with pytest.raises(TypeError, match='DataFrame'):
        obj.mutate(x=lambda m: m)
    with pytest.raises(TypeError, match='inplace'):
        obj.mutate(x=1, inplace=None)
    assert_unchanged(a, snap)
    assert obj.mutate(x='`percent.mt` * 100', inplace=True) is obj
    assert a.obs['x'].tolist() == [100., 200, 300, 400, 500, 600]


# ------------------------------------------------------------------ fetch ---
def test_fetch_metadata_genes_and_embeddings(obj, a):
    snap = snapshot(a)
    out = obj.fetch(['sample', 'NKG7', 'umap_1', 'umap_2', 'celltype', 'pca_3', 'tsne_custom_1'])
    assert out.columns.tolist() == ['sample', 'NKG7', 'umap_1', 'umap_2', 'celltype', 'pca_3', 'tsne_custom_1']
    assert out.index.equals(a.obs_names)
    np.testing.assert_array_equal(out['NKG7'], a.X[:, 2])
    np.testing.assert_array_equal(out['umap_1'], a.obsm['X_umap'][:, 0])
    np.testing.assert_array_equal(out['umap_2'], a.obsm['X_umap'][:, 1])
    np.testing.assert_array_equal(out['pca_3'], a.obsm['X_pca'][:, 2])
    np.testing.assert_array_equal(out['tsne_custom_1'], a.obsm['X_pca'][:, 0])
    assert out['celltype'].cat.categories.tolist() == ['B', 'T', 'NK', 'unused']
    counts = obj.fetch('CD3E', layer='counts')
    np.testing.assert_array_equal(counts['CD3E'], a.X[:, 0] * 10)
    np.testing.assert_array_equal(obj.fetch('CD3E', source='layer:counts')['CD3E'], a.X[:, 0] * 10)
    sel = obj.fetch([col_starts_with('nC'), col_ends_with('7'), 'NKG7'])   # overlaps de-duplicated
    assert sel.columns.tolist() == ['nCount_RNA', 'NKG7']
    assert_unchanged(a, snap)


def test_fetch_ambiguity_and_errors(a):
    a.obs['NKG7'] = 1.0
    a.obs['umap_1'] = 0.0
    obj = sctidy_object(a)
    with pytest.raises(ValueError, match="ambiguous.*'obs:NKG7', 'feature:NKG7'"):
        obj.fetch('NKG7')
    with pytest.raises(ValueError, match="'obs:umap_1', 'embedding:umap_1'"):
        obj.fetch('umap_1')
    out = obj.fetch(['obs:NKG7', 'feature:CD3E', 'embedding:umap_1'])
    assert out.columns.tolist() == ['NKG7', 'CD3E', 'umap_1']
    assert (out['NKG7'] == 1.0).all()
    np.testing.assert_array_equal(out['umap_1'], a.obsm['X_umap'][:, 0])
    # Embedding names are lowercase <reduction>_<k>; no case folding or Seurat PC_ alias.
    with pytest.raises(ValueError, match="use 'umap_2'"):
        obj.fetch('UMAP_2')
    with pytest.raises(ValueError, match="use 'umap_2'"):
        obj.fetch('X_umap_2')
    with pytest.raises(KeyError):
        obj.fetch('PC_1')
    with pytest.raises(ValueError, match='duplicate'):
        obj.fetch(['obs:NKG7', 'feature:NKG7'])
    with pytest.raises(KeyError, match="did you mean 'MS4A1'"):
        obj.fetch('MS4A2')
    with pytest.raises(KeyError, match='feature'):
        obj.fetch('feature:sample')
    with pytest.raises(ValueError, match='outside 1..2'):
        obj.fetch('umap_3')
    with pytest.raises(ValueError, match='max_values'):
        obj.fetch(['feature:NKG7', 'CD3E'], max_values=6)
    with pytest.raises(ValueError, match='either source= or layer='):
        obj.fetch('CD3E', source='X', layer='counts')
    with pytest.raises(ValueError, match='at least one'):
        obj.fetch([])
    with pytest.raises(TypeError):   # R c(...): one list, not separate names
        obj.fetch('CD3E', 'NKG7')
    with pytest.raises(TypeError, match='flat list'):
        obj.fetch(['CD3E', ['NKG7']])
    a.uns['sctidy']['defaults'] = {}
    with pytest.raises(ValueError, match='no expression source') as info:
        sctidy_object(a).fetch('CD3E')
    message = str(info.value)
    assert "'X'" in message and "'layer:counts'" in message
    assert "obj.fetch('CD3E', source='layer:counts')" in message
    assert "obj = obj.set_default_source('layer:counts')" in message
    assert sctidy_object(a).fetch('sample').shape == (6, 1)   # metadata needs no source


def test_fetch_raw_and_ambiguous_embedding_keys(a):
    a.raw = a.copy()
    obj = sctidy_object(a[:, ['CD3E', 'NKG7']].copy())
    np.testing.assert_array_equal(obj.fetch('GNLY', source='raw')['GNLY'], a.X[:, 3])
    with pytest.raises(KeyError):
        obj.fetch('GNLY', source='X')
    b = make_adata()
    b.obsm['X_UMAP'] = np.zeros((6, 2))
    with pytest.raises(ValueError, match='several embeddings'):
        sctidy_object(b).fetch('umap_1')
    b.uns['sctidy']['reductions']['umap'] = 'X_UMAP'          # registered names take precedence
    assert (sctidy_object(b).fetch('umap_1')['umap_1'] == 0).all()


# ------------------------------------------------------------------ count ---
def test_count_prop_sort_na_and_unused_levels(obj, a):
    out = obj.count('sample', 'celltype', prop=True)
    assert out.columns.tolist() == ['sample', 'celltype', 'n', 'prop']
    assert out['sample'].tolist() == ['s1', 's1', 's1', 's2', 's2']
    assert out['celltype'].astype(object).where(out['celltype'].notna(), None).tolist() == [
        'B', 'T', 'NK', 'T', None]                              # NA counted, sorted last
    assert out['n'].tolist() == [1, 1, 1, 2, 1]
    np.testing.assert_allclose(out['prop'], [1 / 3, 1 / 3, 1 / 3, 2 / 3, 1 / 3])
    np.testing.assert_allclose(out.groupby('sample')['prop'].sum(), [1., 1.])
    assert out['celltype'].dtype == a.obs['celltype'].dtype      # levels and ordered flag kept
    single = obj.count('celltype', prop=True, sort=True, name='cells')
    assert single['cells'].tolist() == [3, 1, 1, 1]
    assert single['celltype'].iloc[0] == 'T'
    np.testing.assert_allclose(single['prop'].sum(), 1.)
    full = obj.count('sample', 'celltype', drop_unused=False)
    assert len(full) == 2 * 4 + 1                                # levels x samples + observed NA
    assert full.loc[(full['sample'] == 's2') & (full['celltype'] == 'unused'), 'n'].tolist() == [0]
    total = obj.count()
    assert total.to_dict('list') == {'n': [6]}
    with pytest.raises(ValueError, match='collides'):
        obj.count('sample', name='sample')
    with pytest.raises(KeyError, match="did you mean 'celltype'"):
        obj.count('cell_type')
    with pytest.raises(TypeError):
        obj.count('sample', prop=1)


def test_count_prop_empty_parent_is_nan():
    frame = pd.DataFrame({'sample': pd.Categorical(['a', 'a'], categories=['a', 'b']),
                          'type': ['x', 'y']})
    out = tv.count(frame, 'sample', 'type', prop=True, drop_unused=False)
    # dplyr: a non-factor column keeps observed values; an empty parent gets one NA row.
    assert out['n'].tolist() == [1, 1, 0]
    assert out['type'].iloc[:2].tolist() == ['x', 'y'] and pd.isna(out['type'].iloc[2])
    assert out['prop'].iloc[:2].tolist() == [.5, .5] and out['prop'].iloc[2:].isna().all()


# ------------------------------------------------------- group/summarise ---
def test_group_by_summarise(obj, a):
    grouped = obj.group_by('sample')
    assert grouped.groups == ['sample'] and 'GroupedFrame' in repr(grouped)
    scale = 2
    out = grouped.summarise(mean_n=('nCount_RNA', 'mean'), cells=('sample', 'size'),
                            top=lambda d: d['percent.mt'].max(), scaled='nCount_RNA.sum() * @scale')
    assert out.to_dict('list') == {'sample': ['s1', 's2'], 'mean_n': [300., 450.], 'cells': [3, 3],
                                   'top': [6., 5.], 'scaled': [1800., 1800.]}
    assert grouped.summarise(m=('percent.mt', 'median'))['m'].tolist() == [2., 4.]
    assert not hasattr(grouped, 'summarize')
    pd.testing.assert_frame_equal(grouped.count(prop=True), obj.count('sample', prop=True))
    by_type = obj.group_by('celltype', drop_unused=False).summarise(n=('sample', 'size'),
                                                                   mean=('percent.mt', 'mean'))
    assert by_type['n'].tolist() == [1, 3, 1, 0, 1]
    assert np.isnan(by_type['mean'].iloc[3])
    assert by_type['celltype'].dtype == a.obs['celltype'].dtype
    one = obj.summarise(total=('nCount_RNA', 'sum'), cells=lambda d: len(d))
    assert one.to_dict('list') == {'total': [1800.], 'cells': [6]}
    assert obj.summarise(x=('percent.mt', 'max'))['x'].tolist() == [6.]
    assert not hasattr(obj, 'summarize')
    assert grouped.ungroup().shape == a.obs.shape
    with pytest.raises(ValueError, match='one value'):
        grouped.summarise(bad=lambda d: d['percent.mt'])
    with pytest.raises(ValueError, match='collide'):
        grouped.summarise(sample=('percent.mt', 'max'))
    with pytest.raises(KeyError, match="did you mean 'percent.mt'"):
        grouped.summarise(x=('percent_mt', 'mean'))
    with pytest.raises(TypeError):
        grouped.summarise(x=3)
    with pytest.raises(ValueError, match='at least one'):
        grouped.summarise()
    with pytest.raises(ValueError):
        obj.group_by()
    a.obs['sample'] = 'changed'          # the grouped view is detached
    assert grouped.count()['sample'].tolist() == ['s1', 's2']


# ------------------------------------------------- DataFrame and AnnData ---
def test_dataframe_inputs(a):
    frame = a.obs.copy()
    before = frame.copy(deep=True)
    cutoff = 300
    out = tv.filter(frame, 'nCount_RNA > @cutoff')
    assert isinstance(out, pd.DataFrame) and out.index.tolist() == ['c3', 'c4', 'c5']
    assert out['celltype'].cat.categories.tolist() == ['B', 'T', 'NK', 'unused']
    assert tv.select(frame, col_starts_with('n'), 'sample').columns.tolist() == ['nCount_RNA', 'note', 'sample']
    assert tv.select(frame, drop=everything()).shape == (6, 0)
    mutated = tv.mutate(frame, y='`percent.mt` * @cutoff')
    assert mutated['y'].iloc[0] == 300.
    assert tv.count(frame, 'sample')['n'].tolist() == [3, 3]
    assert tv.summarise(frame, m=('percent.mt', 'mean'))['m'].tolist() == [3.5]
    assert tv.summarise(tv.group_by(frame, 'sample'), m=('percent.mt', 'max'))['m'].tolist() == [6., 5.]
    pd.testing.assert_frame_equal(frame, before)
    for verb, args in ((tv.filter, ('nCount_RNA > 1',)), (tv.select, ('sample',))):
        with pytest.raises(TypeError, match='DataFrame'):
            verb(frame, *args, inplace=True)
    with pytest.raises(TypeError, match='DataFrame'):
        tv.mutate(frame, x=1, inplace=True)
    for verb in (tv.fetch, tv.subset, tv.select_features):
        with pytest.raises(TypeError, match='sctidy_object or AnnData'):
            verb(frame, 'sample')


def test_anndata_inputs_are_wrapped_without_mutation(a):
    snap = snapshot(a)
    out = tv.filter(a, "sample == 's1'")
    assert isinstance(out, sctidy_object) and out.adata.n_obs == 3
    assert isinstance(tv.select(a, 'sample'), sctidy_object)
    assert tv.mutate(a, z=1).meta['z'].tolist() == [1] * 6
    assert tv.fetch(a, 'CD3E').shape == (6, 1)
    assert tv.subset(a, features=['GNLY']).adata.n_vars == 1
    assert tv.count(a, 'sample')['n'].tolist() == [3, 3]
    assert tv.group_by(a, 'sample').count()['n'].tolist() == [3, 3]
    assert_unchanged(a, snap)
    with pytest.raises(TypeError, match='wrap the AnnData'):
        tv.select(a, 'sample', inplace=True)
    with pytest.raises(TypeError, match='sctidy_object or AnnData'):
        tv.filter([1, 2], 'x')


def test_function_and_method_forms_agree(obj):
    pd.testing.assert_frame_equal(tv.select(obj, 'sample').meta, obj.select('sample').meta)
    pd.testing.assert_frame_equal(tv.fetch(obj, 'umap_1'), obj.fetch('umap_1'))
    pd.testing.assert_frame_equal(tv.count(obj, 'sample', prop=True), obj.count('sample', prop=True))
    assert not hasattr(tv, 'summarize')


# --------------------------------------------------------------- pipeline ---
def test_pipeline_composition_and_at_variables(obj, a):
    snap = snapshot(a)
    source = '''
from sctidy.core.verbs import filter, mutate, count, select, group_by, summarise, fetch, col_starts_with
threshold = 150
result = obj >>> filter("nCount_RNA > @threshold", "celltype in ['T', 'NK']") >>> count("sample")
mutated = obj >>> mutate(depth="nCount_RNA / 100") >>> select("depth", col_starts_with("s"))
summary = obj >>> group_by("sample") >>> summarise(mean=("percent.mt", "mean"))
fetched = obj >>> fetch(["CD3E", "umap_1"], layer="counts")
placeholder = ["sample"] >>> select(obj, _)

def inner(data):
    local_cut = 450
    return data >>> filter("nCount_RNA > @local_cut") >>> count("sample", name="cells")
inner_result = inner(obj)
'''
    ns = exec_pipeline(source, {'obj': obj}, 'tidy_verbs.pyp')
    assert ns['result'].to_dict('list') == {'sample': ['s1', 's2'], 'n': [1, 1]}
    assert ns['mutated'].meta.columns.tolist() == ['depth', 'sample']
    assert ns['summary'].to_dict('list') == {'sample': ['s1', 's2'], 'mean': [3., 4.]}
    np.testing.assert_array_equal(ns['fetched']['CD3E'], a.X[:, 0] * 10)
    assert ns['placeholder'].meta.columns.tolist() == ['sample']
    assert ns['inner_result'].to_dict('list') == {'sample': ['s1', 's2'], 'cells': [1, 1]}
    assert ns['filter'] is tv.filter
    assert_unchanged(a, snap)


def test_pipeline_undefined_variable_reports_name(obj):
    source = 'out = obj >>> filter("nCount_RNA > @missing_value")\n'
    with pytest.raises(NameError, match='@missing_value'):
        exec_pipeline(source, {'obj': obj, 'filter': tv.filter}, 'tidy_missing.pyp')


def test_module_prefixed_pipeline_keeps_builtins(obj, a):
    snap = snapshot(a)
    source = '''
from sctidy.core import verbs as tv
threshold = 150
result = obj >>> tv.filter("nCount_RNA > @threshold") >>> tv.count("sample")
builtin = list(filter(lambda v: v > 0, [1, -2, 3]))
'''
    ns = exec_pipeline(source, {'obj': obj}, 'tidy_prefixed.pyp')
    expected = tv.count(tv.filter(obj, 'nCount_RNA > 150'), 'sample')
    assert ns['result'].to_dict('list') == expected.to_dict('list')
    assert ns['builtin'] == [1, 3]
    assert_unchanged(a, snap)


def test_star_import_exports_only_public_names():
    import builtins
    ns = {}
    exec('from sctidy.core.verbs import *', ns)
    exported = {name for name in ns if name != '__builtins__'}
    assert exported == set(tv.__all__)
    assert not exported & {'np', 'pd', 're', 'sys', 'difflib', 'UndefinedVariableError'}
    assert all(not name.startswith('_') for name in exported)
    # Only `filter` collides with a builtin; documented in TIDY_VERBS.md.
    assert {name for name in exported if hasattr(builtins, name)} == {'filter'}
    manifest = json.loads((ROOT / 'docs/api_manifest.json').read_text())
    # `col` is a module-level object, not a def/class, so the AST manifest does not list it.
    assert set(tv.__all__) == set(manifest['core.verbs']['public']) | {'col'}


# -------------------------------------------------------------- inventory ---
def test_manifest_records_verbs_and_methods():
    from scripts.source_inventory import inventory
    current = inventory()
    manifest = json.loads((ROOT / 'docs/api_manifest.json').read_text())
    assert current['core.verbs'] == manifest['core.verbs']
    assert current['core.tidy_object'] == manifest['core.tidy_object']
    public = current['core.verbs']['public']
    for name in ('filter', 'arrange', 'desc', 'select', 'select_features', 'mutate', 'subset',
                 'fetch', 'count', 'group_by', 'summarise', 'col_contains', 'col_starts_with', 'col_ends_with', 'col_matches', 'row_contains', 'row_starts_with', 'row_ends_with', 'row_matches',
                 'everything', 'Selector', 'GroupedFrame', 'case_when', 'recode', 'coalesce', 'str_c',
                 'n', 'distinct', 'rename', 'slice_head', 'slice_sample', 'join', 'separate', 'unite',
                 'bind_rows', 'pivot_longer', 'pivot_wider'):
        assert name in public
    assert 'summarize' not in public
    methods = current['core.tidy_object']['public']['sctidy_object']
    assert 'metadata' in methods['props']
    for name in ('filter', 'arrange', 'select', 'select_features', 'mutate', 'subset', 'fetch',
                 'count', 'group_by', 'summarise', 'distinct', 'rename', 'slice_head', 'slice_sample',
                 'join', 'separate', 'unite'):
        assert name in methods['methods']
    assert 'TIDY_VERBS.md' in (ROOT / 'README.md').read_text()
    assert 'TIDY_VERBS.md' in (ROOT / 'docs/API_REFERENCE.md').read_text()


# ------------------------------------------------------------ row matchers ---
def test_row_matchers_follow_selector_rules():
    frame = pd.DataFrame({'gene': ['MT-CO1', 'mt-nd1', 'RPL3', None, 'ACTB'],
                          'kind': pd.Categorical(['a', 'b', 'a', 'b', 'a']),
                          'n': [10, 20, 30, 40, 50]})
    before = frame.copy()
    hit = tv.mutate(frame, mt=tv.row_starts_with(tv.col.gene, 'mt-'))['mt']
    assert str(hit.dtype) == 'boolean'
    assert hit.tolist()[:3] == [True, True, False] and hit.isna().tolist()[3]
    strict = tv.mutate(frame, mt=tv.row_starts_with(tv.col.gene, 'MT-', ignore_case=False))['mt']
    assert strict.tolist()[:3] == [True, False, False]
    # Several patterns combine with OR; literal for contains, regex for matches.
    assert tv.filter(frame, tv.row_contains(tv.col.gene, 'co', 'rpl'))['gene'].tolist() == ['MT-CO1', 'RPL3']
    assert tv.filter(frame, tv.row_contains(tv.col.gene, '.'))['gene'].tolist() == []
    assert tv.filter(frame, tv.row_matches(tv.col.gene, r'\d$'))['gene'].tolist() == ['MT-CO1', 'mt-nd1', 'RPL3']
    assert tv.filter(frame, tv.row_ends_with(tv.col.gene, 'b'))['gene'].tolist() == ['ACTB']
    # Missing values are dropped by filter, also under negation.
    assert None not in tv.filter(frame, ~tv.row_contains(tv.col.gene, 'mt'))['gene'].tolist()
    # Categorical and numeric values are compared as text.
    assert tv.filter(frame, tv.row_contains(tv.col.kind, 'b'))['n'].tolist() == [20, 40]
    assert tv.filter(frame, tv.row_starts_with(tv.col.n, '4', '5'))['n'].tolist() == [40, 50]
    pd.testing.assert_frame_equal(frame, before)
    assert repr(tv.row_contains(tv.col.gene, 'mt', ignore_case=False)) == \
        "row_contains(col.gene, 'mt', ignore_case=False)"
    with pytest.raises(ValueError, match='row_contains'):
        tv.row_contains(tv.col.gene)
    with pytest.raises(TypeError, match='row_ends_with'):
        tv.row_ends_with(tv.col.gene, '')
    with pytest.raises(TypeError):
        tv.row_matches(tv.col.gene, 'x', ignore_case='yes')
    with pytest.raises(TypeError):
        tv.row_contains(tv.col, 'x')


# ------------------------------------------------ review fixes (0.5.0) ---
def test_metadata_verbs_keep_raw_and_share_matrices_read_only(a):
    a.raw = a.copy()
    obj = sctidy_object(a.copy())           # passed directly: no outside handle, so shared
    source = obj._adata
    before = source.X.copy()
    for result in (obj.mutate(z=1), obj.select('sample'), obj.rename({'sample': 'donor'}),
                   obj.unite('sc', 'sample', 'celltype', remove=False),
                   obj.set_group_order('sample', ['s2', 's1'])):
        out = result._adata                 # internal state: reading .adata unshares
        assert out.raw is not None and out.raw.shape == a.raw.shape
        assert np.shares_memory(out.X, source.X) and not out.X.flags.writeable
        assert not out.layers['counts'].data.flags.writeable
        with pytest.raises(ValueError, match='read-only'):
            out.X[0, 0] = -1
    np.testing.assert_array_equal(source.X, before)
    assert source.X.flags.writeable


def test_verbs_on_a_held_anndata_do_not_share_its_matrices(a):
    # sctidy_object(a) while the caller keeps ``a``: an in-place edit through ``a`` must not
    # reach a derived object, so results copy instead of aliasing a's matrices.
    import pickle
    state = pickle.dumps(a)
    obj = sctidy_object(a)
    assert pickle.dumps(a) == state and not any('sctidy' in k for k in vars(a))   # a is untouched
    result = obj.mutate(z=1)._adata
    assert not np.shares_memory(result.X, a.X)
    before = result.X.copy()
    a.X[0, 0] = 999
    np.testing.assert_array_equal(result.X, before)
    assert a.X.flags.writeable


def test_integer_categorical_with_missing_value_keeps_conditions_working(a):
    a.obs['cluster'] = pd.Categorical([0, 1, 2, np.nan, 1, 0])
    obj = sctidy_object(a)
    assert obj.filter("sample == 's1'").adata.obs_names.tolist() == ['c0', 'c1', 'c5']
    assert obj.filter('cluster == 1').adata.obs_names.tolist() == ['c1', 'c4']
    assert obj.filter('cluster != 1').adata.obs_names.tolist() == ['c0', 'c2', 'c5']
    assert isinstance(obj.filter("sample == 's1'").adata.obs['cluster'].dtype, pd.CategoricalDtype)


@pytest.mark.parametrize('inplace', [True, False])
@pytest.mark.parametrize('array', [True, False])
def test_set_group_order_preserves_matching_palette(obj, inplace, array):
    colors = ['blue', 'red', 'black', 'green']
    obj.uns['celltype_colors'] = np.array(colors) if array else colors.copy()
    out = obj.set_group_order('celltype', ['NK', 'T', 'B'], inplace=inplace)
    assert list(out.uns['celltype_colors']) == ['black', 'red', 'blue']
    if not inplace:
        assert list(obj.uns['celltype_colors']) == colors
    with pytest.warns(UserWarning, match='become NA'):
        out = out.set_group_order('celltype', ['B', 'NK'], drop_unlisted=True, inplace=inplace)
    assert list(out.uns['celltype_colors']) == ['blue', 'black']


def test_set_group_order_method_and_r_text_of_numbers(obj, a):
    result = obj.set_group_order('sample', ['s2', 's1'])
    assert list(result.adata.obs['sample'].cat.categories) == ['s2', 's1']
    assert list(a.obs['sample']) == ['s1', 's1', 's2', 's2', 's2', 's1']
    assert obj.set_group_order('sample', ['s2', 's1'], inplace=True) is obj
    frame = pd.DataFrame({'dose': [1.0, 2.0, 0.5, 1.0]})
    ordered = tv.set_group_order(frame, 'dose', ['2', '1', '0.5'])     # R as.character(1) is '1'
    assert list(ordered['dose'].cat.categories) == ['2', '1', '0.5']
    assert ordered['dose'].tolist() == ['1', '2', '0.5', '1']
