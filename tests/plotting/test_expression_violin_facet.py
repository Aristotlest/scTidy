"""Synthetic acceptance for facet_column / facet_n_columns (R faceted_violin)."""
import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from pandas.testing import assert_frame_equal
from scipy.stats import mannwhitneyu

from sctidy.plotting.expression_violin import (
    plot_expression_violin as violin,
    prepare_bulk_violin,
    prepare_sc_violin,
    compare_sc_violin_groups,
)

PAIRS = [('A', 'B'), ('B', 'C')]


@pytest.fixture(autouse=True)
def _quiet_plotnine():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield


def _bh_reference(p, n):
    # Independent BH with explicit n (R p.adjust(..., n=n)); NA stays NA.
    p = np.asarray(p, dtype=float)
    out = np.full(p.size, np.nan)
    idx = np.flatnonzero(np.isfinite(p))
    order = idx[np.argsort(p[idx], kind='mergesort')]
    ranked = p[order] * n / np.arange(1, order.size + 1)
    out[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1)
    return out


def cell_adata():
    rng = np.random.default_rng(7)
    n = 66
    batch = np.repeat(['b1', 'b2', 'b3'], 22)
    groups = np.tile(['A', 'B', 'C'], 22).astype(object)
    # b3 holds only one C cell -> insufficient_samples for B-C in b3.
    b3 = batch == 'b3'
    groups[np.flatnonzero(b3 & (groups == 'C'))[1:]] = 'A'
    obs = pd.DataFrame({'groups_': groups,
                        'batch': pd.Categorical(batch, categories=['b0', 'b3', 'b1', 'b2', 'bX'])},
                       index=[f'c{i}' for i in range(n)])
    x = rng.normal(5, 2, (n, 3))
    x[b3, 2] = np.nan  # G3 has no finite values in b3: empty panel must remain.
    adata = AnnData(x, obs=obs)
    adata.var_names = ['G1', 'G2', 'G3']
    return adata


def test_violin_facet_cell_stats_bh_n_and_empty_panel():
    adata = cell_adata()
    obs_before = adata.obs.copy(deep=True)
    x_before = adata.X.copy()
    res = violin(adata, ['G1', 'G2', 'G3'], groupby='groups_', comparisons=PAIRS, source='X',
                 facet_column='batch', facet_n_columns=2)
    stats, df = res['stats'], res['df']
    assert set(res) == {'plot', 'stats', 'df'}
    # Categorical levels intersected with observed labels, in category order.
    facets = ['b3', 'b1', 'b2']
    assert df.facet_value.cat.categories.tolist() == facets
    assert stats.facet_value.cat.categories.tolist() == facets
    assert len(stats) == 3 * len(facets) * len(PAIRS)
    assert stats.attrs['bh_n'] == 3 * len(facets) * len(PAIRS)
    assert {'feature', 'facet_value', 'group1', 'group2', 'n_group1', 'n_group2', 'p_value',
            'fdr', 'testability', 'label', 'label_x', 'label_y'} <= set(stats)
    # Testability states follow R: one C cell in b3, G3 has no finite b3 values.
    row = stats.loc[stats.feature.eq('G1') & stats.facet_value.eq('b3') & stats.group2.eq('C')].iloc[0]
    assert row.testability == 'insufficient_samples' and row.label == 'insufficient_samples; test NA'
    assert stats.loc[stats.feature.eq('G3') & stats.facet_value.eq('b3'), 'testability'].eq(
        'insufficient_samples').all()
    # Cell p-values: R wilcox.test auto exact (n<50, no ties) per feature x facet.
    sub = df.loc[df.feature.eq('G2') & df.facet_value.eq('b1') & df.selected]
    a = sub.loc[sub.group.eq('A'), 'value'].to_numpy()
    b = sub.loc[sub.group.eq('B'), 'value'].to_numpy()
    expected = mannwhitneyu(a, b, alternative='two-sided', method='exact').pvalue
    got = stats.loc[stats.feature.eq('G2') & stats.facet_value.eq('b1') & stats.group1.eq('A'), 'p_value']
    np.testing.assert_allclose(got, expected)
    # Facet-level BH: n = features x facets x comparisons, NA hypotheses counted.
    n = 3 * 3 * 2
    np.testing.assert_allclose(stats.fdr, _bh_reference(stats.p_value, n), equal_nan=True)
    assert stats.p_value.isna().any()
    assert not np.allclose(_bh_reference(stats.p_value, n),
                           _bh_reference(stats.p_value, int(stats.p_value.notna().sum())), equal_nan=True)
    # Plot is constructible; each feature keeps every facet panel (drop=False).
    fig = res['plot'].draw()
    assert len(fig.axes) == 3 * len(facets)
    strips = {t.get_text() for t in fig.findobj(lambda o: hasattr(o, 'get_text')) if 'batch = ' in t.get_text()}
    assert strips == {f'batch = {f}' for f in facets}
    # Non-mutating.
    assert_frame_equal(adata.obs, obs_before)
    np.testing.assert_array_equal(adata.X, x_before)


def test_violin_facet_cell_functions_compose_and_object_column_order():
    adata = cell_adata()
    adata.obs['site'] = np.where(np.arange(adata.n_obs) % 2, 'knee', 'hip')
    adata.obs.loc[adata.obs_names[0], 'site'] = 'knee'  # first appearance: knee
    table = prepare_sc_violin(adata, source='X', features=['G1'], groupby='groups_',
                                  facet_column='site')
    assert table.attrs['facet_column'] == 'site'
    assert table.facet_value.cat.categories.tolist() == ['knee', 'hip']
    assert 'facet_value' in table and not any(c == 'obs:facet_value' for c in table)
    stats = compare_sc_violin_groups(table, comparisons=[('A', 'B')])
    assert stats.attrs['bh_n'] == 1 * 2 * 1
    assert stats.facet_value.astype(str).tolist() == ['knee', 'hip']


def test_violin_facet_cell_without_comparisons_returns_empty_facet_stats():
    res = violin(cell_adata(), ['G1'], groupby='groups_', source='X', facet_column='batch')
    assert res['stats'].empty and 'facet_value' in res['stats']
    assert len(res['plot'].draw().axes) == 3


def bulk_inputs():
    x = pd.DataFrame([[1, 2, 4, 7, 4, 9, 12, 13, 20, 5, 6, 8],
                      [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8]],
                     index=['FREM1', 'CD3E'], columns=[f's{i}' for i in range(12)], dtype=float)
    groups = ['OA', 'RA'] * 6
    site = ['knee'] * 6 + ['hip'] * 4 + ['ankle'] * 2
    # ankle samples are both OA -> RA absent there; metadata rows shuffled.
    groups[10], groups[11] = 'OA', 'OA'
    meta = pd.DataFrame({'sample_id': x.columns, 'groups_': groups, 'site': site,
                         'nested': [{'k': i} for i in range(12)]})
    return x, meta.iloc[::-1].reset_index(drop=True)


def test_violin_facet_bulk_aligns_sample_metadata_and_bh_n():
    x, meta = bulk_inputs()
    meta_before = meta.copy(deep=True)
    res = violin(x, ['FREM1', 'CD3E', 'Missing'], groupby='groups_', sample_metadata=meta, comparisons=[('OA', 'RA')],
                 facet_column='site', facet_n_columns=3, log_transform=True)
    stats, df = res['stats'], res['df']
    assert set(res) == {'plot', 'stats', 'df', 'sample_metadata'}
    by_sample = dict(zip(meta.sample_id, meta.site))
    assert df.facet_value.astype(str).tolist() == df.sample_id.map(by_sample).tolist()
    # First appearance follows expression sample order (s0 knee), not metadata row order.
    assert df.facet_value.cat.categories.tolist() == ['knee', 'hip', 'ankle']
    assert len(stats) == 3 * 3 * 1 and stats.attrs['bh_n'] == 9
    assert stats.loc[stats.feature.eq('Missing'), 'testability'].eq('missing_gene').all()
    assert stats.loc[stats.feature.eq('Missing'), 'gene_id'].isna().all()
    assert stats.loc[stats.feature.eq('FREM1'), 'gene_id'].eq('FREM1').all()
    ankle = stats.loc[stats.feature.eq('FREM1') & stats.facet_value.eq('ankle')].iloc[0]
    assert ankle.testability == 'insufficient_samples' and ankle.n_group2 == 0
    # Bulk p: asymptotic with continuity on log2(x+1) within the facet.
    knee = [s for s in x.columns if by_sample[s] == 'knee']
    g = dict(zip(meta.sample_id, meta.groups_))
    vals = np.log2(x.loc['FREM1', knee] + 1)
    expected = mannwhitneyu(vals[[g[s] == 'OA' for s in knee]], vals[[g[s] == 'RA' for s in knee]],
                            alternative='two-sided', method='asymptotic', use_continuity=True).pvalue
    np.testing.assert_allclose(stats.loc[stats.feature.eq('FREM1') & stats.facet_value.eq('knee'), 'p_value'],
                               expected)
    np.testing.assert_allclose(stats.fdr, _bh_reference(stats.p_value, 3 * 3 * 1), equal_nan=True)
    assert stats.label.loc[stats.testability.eq('tested')].str.startswith('BH=').all()
    assert res['plot'].draw() is not None
    assert_frame_equal(meta, meta_before)


def test_violin_facet_bulk_allows_absent_comparison_group():
    x, meta = bulk_inputs()
    meta = meta.assign(groups_=meta.groups_.replace({'RA': 'OA'}))
    meta.loc[meta.sample_id.eq('s0'), 'groups_'] = 'Ctrl'
    with pytest.raises(ValueError, match='both comparison groups'):
        violin(x, ['FREM1'], groupby='groups_', sample_metadata=meta, comparisons=[('OA', 'RA')])
    res = violin(x, ['FREM1'], groupby='groups_', sample_metadata=meta, comparisons=[('OA', 'RA')], facet_column='site')
    stats = res['stats']
    assert stats.testability.eq('insufficient_samples').all() and stats.fdr.isna().all()
    assert stats.n_group2.eq(0).all() and stats.label_x.eq(1.5).all()
    assert res['plot'].draw() is not None


def test_violin_facet_n_columns_applied_and_validated():
    adata = cell_adata()
    one = violin(adata, ['G1'], groupby='groups_', comparisons=PAIRS, source='X', facet_column='batch', facet_n_columns=1)
    assert one['plot'].facet._ncol == 1
    default = violin(adata, ['G1'], groupby='groups_', comparisons=PAIRS, source='X', facet_column='batch')
    assert default['plot'].facet._ncol is None
    fig = one['plot'].draw()
    xs = {round(ax.get_position().x0, 3) for ax in fig.axes}
    assert len(xs) == 1 and len(fig.axes) == 3
    x, meta = bulk_inputs()
    bulk = violin(x, ['FREM1'], groupby='groups_', sample_metadata=meta, comparisons=[('OA', 'RA')],
                  facet_column='site', facet_n_columns=2)
    assert bulk['plot'].facet._ncol == 2
    for bad in (0, -1, 1.5, True, '2', np.iinfo(np.int32).max + 1):
        with pytest.raises(ValueError, match='facet_n_columns'):
            violin(adata, ['G1'], groupby='groups_', source='X', facet_column='batch', facet_n_columns=bad)
        with pytest.raises(ValueError, match='facet_n_columns'):
            violin(x, ['FREM1'], groupby='groups_', sample_metadata=meta, comparisons=[('OA', 'RA')],
                   facet_column='site', facet_n_columns=bad)


def test_violin_facet_composite_redraw_and_save_are_stable(tmp_path):
    p = violin(cell_adata(), ['G1', 'G2'], groupby='groups_', comparisons=PAIRS, source='X',
               facet_column='batch', facet_n_columns=1)['plot']

    def boxes(fig):
        fig.canvas.draw()
        return [tuple(np.round(ax.get_position().bounds, 3)) for ax in fig.axes]

    p.draw()  # unrendered first draw must not corrupt later layouts
    first = boxes(p.draw())
    p.save(tmp_path / 'facet.png')
    assert (tmp_path / 'facet.png').stat().st_size > 0
    assert boxes(p.draw()) == first
    assert len(first) == 2 * 3


def test_violin_facet_none_matches_existing_behavior():
    adata = cell_adata()
    base = violin(adata, ['G1', 'G2'], groupby='groups_', comparisons=PAIRS, source='X')
    same = violin(adata, ['G1', 'G2'], groupby='groups_', comparisons=PAIRS, source='X', facet_column=None,
                  facet_n_columns=None)
    assert_frame_equal(base['stats'], same['stats'])
    assert_frame_equal(base['df'], same['df'])
    assert 'facet_value' not in same['df'] and 'facet_value' not in same['stats']
    assert 'facet_column' not in same['df'].attrs
    x, meta = bulk_inputs()
    kw = dict(sample_metadata=meta, comparisons=[('OA', 'RA')])
    b0 = violin(x, ['FREM1', 'Missing'], groupby='groups_', **kw)
    b1 = violin(x, ['FREM1', 'Missing'], groupby='groups_', facet_column=None, facet_n_columns=None, **kw)
    for key in ('stats', 'df', 'sample_metadata'):
        assert_frame_equal(b0[key], b1[key])
    prepared = prepare_bulk_violin(x, meta, ['FREM1'], [('OA', 'RA')])
    assert set(prepared) == {'stats', 'df', 'sample_metadata', 'palette', 'log_transform',
                             'point_size', 'plot_n_columns', 'random_seed'}
    assert b0['stats'].label.str.startswith(('P=', 'Gene not found')).all()


@pytest.mark.parametrize('column, values, message', [
    ('absent', None, 'not found'),
    ('batch', ['b1', None] * 33, 'nonmissing and nonblank'),
    ('batch', ['b1', np.nan] * 33, 'nonmissing and nonblank'),
    ('batch', ['b1', '  '] * 33, 'nonmissing and nonblank'),
    ('batch', [{'a': 1}, 'b1'] * 33, 'categorical scalar'),
    ('batch', [['b1'], 'b1'] * 33, 'categorical scalar'),
])
def test_violin_facet_column_validation_errors(column, values, message):
    adata = cell_adata()
    if values is not None:
        adata.obs['batch'] = pd.Series(values, index=adata.obs_names, dtype=object)
    with pytest.raises(ValueError, match=message):
        violin(adata, ['G1'], groupby='groups_', source='X', facet_column=column)
    x, meta = bulk_inputs()
    if values is not None:
        meta = meta.assign(site=pd.Series(values[:len(meta)], dtype=object))
        column = 'site'
    with pytest.raises(ValueError, match=message):
        violin(x, ['FREM1'], groupby='groups_', sample_metadata=meta, comparisons=[('OA', 'RA')], facet_column=column)


@pytest.mark.parametrize('bad', ['', '   ', 3, ['batch'], True])
def test_violin_facet_column_name_validation(bad):
    with pytest.raises(ValueError, match='facet_column must be None or one nonempty'):
        violin(cell_adata(), ['G1'], groupby='groups_', source='X', facet_column=bad)
    x, meta = bulk_inputs()
    with pytest.raises(ValueError, match='facet_column must be None or one nonempty'):
        violin(x, ['FREM1'], groupby='groups_', sample_metadata=meta, comparisons=[('OA', 'RA')], facet_column=bad)


def test_violin_facet_column_numeric_labels_are_categorical_strings():
    x, meta = bulk_inputs()
    meta = meta.assign(batch=meta.sample_id.str[1:].astype(int) % 2 + 1)
    res = violin(x, ['FREM1'], groupby='groups_', sample_metadata=meta, comparisons=[('OA', 'RA')], facet_column='batch')
    assert res['df'].facet_value.cat.categories.tolist() == ['1', '2']
