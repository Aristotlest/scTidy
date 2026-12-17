"""facet_column / facet_n_columns sync for QC plots (R run_qc_report.R)."""
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sctidy.qc.plotting import (
    prepare_qc_plots as prepare,
    plot_qc_scatter as scatter,
    plot_qc_metrics as metrics,
)


def source():
    x = np.arange(24, dtype=float)
    return pd.DataFrame({'nCount_RNA': x * 10 + 1, 'nFeature_RNA': x + 1, 'pct_mt': x / 2,
                         'batch': ['A'] * 12 + ['B'] * 12,
                         'tissue': (['lung', 'gut', 'skin'] * 8),
                         'cond': pd.Categorical(['ctl', 'trt'] * 12, categories=['trt', 'unused', 'ctl'])},
                        index=[f'c{i}' for i in range(24)])


def flags():
    return pd.DataFrame({'cell_id': ['c8', 'c9', 'c10', 'c11', 'c20', 'c21', 'c22', 'c23'],
                         'is_outlier': [True] * 8})


def table():
    return prepare(source(), flags())


def test_qc_scatter_facet_column_panels_levels_and_counts():
    t = table(); before = t.copy(deep=True)
    p = scatter(t, facet_column='tissue')
    assert list(p.data['_plot_facet'].cat.categories) == ['lung', 'gut', 'skin']
    counts = p.data.groupby(['_stage', '_plot_facet'], observed=True).size()
    expected_after = t.loc[~t.is_outlier].tissue.value_counts()
    for lv in ['lung', 'gut', 'skin']:
        assert counts[('Before filtering', lv)] == 8
        assert counts[('After filtering', lv)] == expected_after[lv]
    # Labels stay aligned with the source cell per row.
    assert (p.data['_plot_facet'].astype(str) == p.data['tissue']).all()
    p.draw()
    assert len(p.layout.layout) == 6  # 3 facet rows x 2 stage columns
    assert_frame_equal(t, before)


def test_qc_scatter_factor_levels_drop_unused():
    p = scatter(table(), facet_column='cond')
    assert list(p.data['_plot_facet'].cat.categories) == ['trt', 'ctl']


def test_qc_scatter_facet_none_regression():
    t = table()
    p0, p1 = scatter(t), scatter(t, facet_column=None)
    assert '_plot_facet' not in p0.data
    assert_frame_equal(p0.data, p1.data)
    assert p0.data.groupby('_stage', observed=True).size().tolist() == [24, 16]
    assert type(p0.facet).__name__ == 'facet_wrap' and list(p0.facet.vars) == ['_stage']


@pytest.mark.parametrize('plot_type,batch,panel_vars,panels', [
    ('violin', None, ['_plot_facet'], 3),
    ('violin', 'batch', ['_batch', '_plot_facet'], 6),
    ('density', None, ['metric', '_plot_facet'], 9),
    ('density', 'batch', ['metric', '_batch', '_plot_facet'], 18)])
def test_qc_metrics_facet_column_panel_columns(plot_type, batch, panel_vars, panels):
    t = table(); before = t.copy(deep=True)
    p = metrics(t, plot_type=plot_type, batch_column=batch, facet_column='tissue', facet_n_columns=3, random_seed=0)
    assert len(p.data) == 72
    assert list(p.facet.vars) == panel_vars
    assert p.facet.free == {'x': True, 'y': True} and p.facet._ncol == 3
    sub = p.data.loc[p.data.metric.eq('pct_mt')]
    assert sub['_plot_facet'].astype(str).tolist() == t.tissue.tolist()
    p.draw()
    assert len(p.layout.layout) == panels
    assert p.layout.layout['COL'].max() <= 3
    assert_frame_equal(t, before)


@pytest.mark.parametrize('plot_type,batch', [('violin', None), ('violin', 'batch'), ('density', None), ('density', 'batch')])
def test_qc_metrics_facet_none_regression(plot_type, batch):
    t = table()
    p0 = metrics(t, plot_type=plot_type, batch_column=batch, random_seed=0)
    p1 = metrics(t, plot_type=plot_type, batch_column=batch, random_seed=0, facet_column=None)
    assert '_plot_facet' not in p0.data
    assert_frame_equal(p0.data, p1.data)
    assert type(p0.facet).__name__ == type(p1.facet).__name__


def test_qc_metrics_facet_n_columns_effect_and_invalid():
    t = table()
    for ncol in (1, 2):
        p = metrics(t, plot_type='density', batch_column=None, facet_n_columns=ncol)
        p.draw()
        assert p.layout.layout['COL'].max() == ncol
    for bad in (0, -1, 1.5, True, '2'):
        with pytest.raises(ValueError):
            metrics(t, batch_column=None, facet_n_columns=bad)
        with pytest.raises(ValueError):
            metrics(t, batch_column=None, facet_column='tissue', facet_n_columns=bad)


@pytest.mark.parametrize('fn', [scatter, metrics])
def test_qc_facet_column_validation_errors(fn):
    t = table()
    bad = t.copy()
    bad['with_na'] = ['a'] * 23 + [None]
    bad['blank'] = ['a'] * 23 + ['  ']
    bad['nonscalar'] = [[i] for i in range(24)]
    for column in ['missing', '', '   ', 3, ['tissue'], 'with_na', 'blank', 'nonscalar']:
        with pytest.raises(ValueError):
            fn(bad, facet_column=column)
