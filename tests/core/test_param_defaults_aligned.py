"""Defaults aligned on 2026-12-17: QC batch_column='sample_id' and source=None via the registry.

Synthetic data only. QC functions now default to batch_column='sample_id' (None pools all cells);
run_infercnv / score_ithgex take the registered log1p source; aggregate_pseudobulk,
run_pseudobulk_de, run_pseudobulk_design_de and run_trajectory_de take registered sources;
remove_doublets_scdblfinder needs library_column.
"""
import inspect
import re
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sctidy.annotation.cnv import run_infercnv, score_ithgex  # noqa: E402
from sctidy.core.tidy_dict import sctidy_dict  # noqa: E402
from sctidy.core.tidy_object import sctidy_object  # noqa: E402
from sctidy.qc.doublets import remove_doublets_scdblfinder  # noqa: E402
from sctidy.qc.filtering import (filter_qc, filter_qc_mad, preview_qc_mad,  # noqa: E402
                                 run_qc_list, run_qc_report)
from sctidy.qc.flags import flag_sc_qc  # noqa: E402
from sctidy.qc.metrics import preview_qc  # noqa: E402
from sctidy.qc.plotting import plot_qc_metrics, plot_qc_overview, prepare_qc_plots  # noqa: E402
from sctidy.stats.differential_expression import run_pseudobulk_de  # noqa: E402
from sctidy.stats.pseudobulk_design import build_pseudobulk_design, run_pseudobulk_design_de  # noqa: E402
from sctidy.stats.sample_analysis import aggregate_pseudobulk  # noqa: E402
from sctidy.trajectory.differential_expression import run_trajectory_de  # noqa: E402

QC = ['nFeature_RNA', 'nCount_RNA', 'pct_mt']
MISSING = re.escape("the obs column 'sample_id' is missing; pass batch_column=None for one batch "
                    "or the obs column that labels samples")


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return function(*args, **kwargs)


def _equal(x, y):
    x, y = getattr(x, 'adata', x), getattr(y, 'adata', y)     # sctidy_object -> AnnData
    if type(x).__module__.startswith(('plotnine', 'sctidy.core._figures')):
        assert type(x) is type(y)                       # figures: compare their plotted data
        if isinstance(getattr(x, 'data', None), pd.DataFrame):
            pd.testing.assert_frame_equal(x.data, y.data)
    elif isinstance(x, ad.AnnData):
        assert x.obs_names.tolist() == y.obs_names.tolist()
        pd.testing.assert_frame_equal(x.obs, y.obs)
    elif isinstance(x, (pd.DataFrame, pd.Series)):
        (pd.testing.assert_frame_equal if isinstance(x, pd.DataFrame) else pd.testing.assert_series_equal)(x, y)
    elif isinstance(x, dict):
        assert x.keys() == y.keys()
        for k in x:
            _equal(x[k], y[k])
    elif sparse.issparse(x):
        np.testing.assert_array_equal(x.toarray(), y.toarray())
    elif isinstance(x, np.ndarray):
        np.testing.assert_array_equal(x, y)
    else:
        assert x == y


def _cells(n=80, seed=1, sample=True):
    """Two samples with different QC scales, plus a few outliers per sample."""
    rng = np.random.default_rng(seed)
    s = np.repeat(['s1', 's2'], n // 2)
    scale = np.where(s == 's1', 1.0, 3.0)
    obs = pd.DataFrame({'nFeature_RNA': rng.normal(800, 60, n) * scale,
                        'nCount_RNA': rng.normal(2000, 150, n) * scale,
                        'pct_mt': rng.uniform(1, 5, n)}, index=[f'c{i}' for i in range(n)])
    obs.iloc[[0, n // 2], 0] *= 4                   # one outlier per sample
    if sample:
        obs['sample_id'] = s
    counts = sparse.csr_matrix(rng.poisson(2, (n, 6)).astype(float))
    a = ad.AnnData(counts, obs=obs, var=pd.DataFrame(index=[f'g{j}' for j in range(6)]))
    a.layers['counts'] = counts.copy()
    return a


# ---------------------------------------------------------------- QC batch_column

QC_CALLS = {
    'filter_qc': lambda a, **kw: filter_qc(a, qc_columns=QC, **kw),
    'filter_qc_mad': lambda a, **kw: filter_qc_mad(a, qc_columns=QC, **kw),
    'flag_sc_qc': lambda a, **kw: flag_sc_qc(a, qc_columns=QC, **kw),
    'preview_qc': lambda a, **kw: preview_qc(a, qc_columns=QC, **kw),
    'preview_qc_mad': lambda a, **kw: preview_qc_mad(a, qc_columns=QC, **kw),
    'run_qc_report': lambda a, **kw: run_qc_report(a, qc_columns=QC, **kw),
}
QC_DEFAULTED = ['filter_qc', 'filter_qc_mad', 'flag_sc_qc', 'preview_qc', 'plot_qc_metrics',
                'plot_qc_overview']


@pytest.mark.parametrize('function', [filter_qc, filter_qc_mad, flag_sc_qc, preview_qc,
                                      plot_qc_metrics, plot_qc_overview])
def test_qc_signature_defaults(function):
    assert inspect.signature(function).parameters['batch_column'].default == 'sample_id'
    method = getattr(sctidy_object, function.__name__, None)
    if method is not None:          # mirror methods take the same default
        assert inspect.signature(method).parameters['batch_column'].default == 'sample_id'


def test_run_qc_list_keeps_none():
    assert inspect.signature(run_qc_list).parameters['batch_column'].default is None


@pytest.mark.parametrize('name', sorted(QC_CALLS))
def test_qc_default_equals_explicit_sample_id(name):
    call = QC_CALLS[name]
    a = _cells()
    _equal(_quiet(call, a), _quiet(call, a, batch_column='sample_id'))


@pytest.mark.parametrize('name', ['filter_qc', 'filter_qc_mad', 'flag_sc_qc', 'preview_qc'])
def test_qc_default_is_per_sample_not_pooled(name):
    a = _cells()
    per_sample, pooled = _quiet(QC_CALLS[name], a), _quiet(QC_CALLS[name], a, batch_column=None)
    with pytest.raises(AssertionError):
        _equal(per_sample, pooled)


@pytest.mark.parametrize('name', sorted(QC_CALLS))
def test_qc_missing_sample_id_message(name):
    a = _cells(sample=False)
    before = a.obs.copy()
    with pytest.raises(ValueError, match=MISSING):
        _quiet(QC_CALLS[name], a)
    pd.testing.assert_frame_equal(a.obs, before)


@pytest.mark.parametrize('name', sorted(QC_CALLS))
def test_qc_none_pools_all_cells(name):
    a = _cells(sample=False)
    b = _cells()
    del b.obs['sample_id']
    _equal(_quiet(QC_CALLS[name], a, batch_column=None), _quiet(QC_CALLS[name], b, batch_column=None))


def test_qc_fixed_method_also_reads_sample_id():
    a = _cells(sample=False)
    thresholds = {'nFeature_RNA': (100, 5000)}
    with pytest.raises(ValueError, match=MISSING):
        _quiet(filter_qc, a, method='fixed', thresholds=thresholds)
    out = _quiet(filter_qc, a, method='fixed', thresholds=thresholds, batch_column=None)
    assert out.n_obs < a.n_obs


def test_qc_plots_default_and_missing_sample_id():
    a = _cells()
    for function, data in ((plot_qc_metrics, prepare_qc_plots(a.obs)), (plot_qc_overview, a)):
        fig_default, fig_explicit = (_quiet(function, data), _quiet(function, data, batch_column='sample_id'))
        fig_pooled = _quiet(function, data, batch_column=None)
        _equal(fig_default, fig_explicit)
        assert fig_pooled is not None
    bare = _cells(sample=False)
    for function, data in ((plot_qc_metrics, prepare_qc_plots(bare.obs)), (plot_qc_overview, bare)):
        with pytest.raises(ValueError, match=MISSING):
            _quiet(function, data)
        assert _quiet(function, data, batch_column=None) is not None


def test_object_methods_take_the_default():
    a = _cells()
    obj = sctidy_object(a.copy())
    _equal(_quiet(obj.filter_qc, qc_columns=QC), _quiet(filter_qc, a, qc_columns=QC, batch_column='sample_id'))
    _equal(_quiet(obj.flag_sc_qc, qc_columns=QC), _quiet(flag_sc_qc, a, qc_columns=QC, batch_column='sample_id'))


# ---------------------------------------------------------------- CNV source=None

def _cnv(registry=True, n=32, seed=0):
    rng = np.random.default_rng(seed)
    g = 120
    chromosome = np.repeat(['chr1', 'chr2', 'chr3'], g // 3)
    var = pd.DataFrame({'chromosome': chromosome, 'start': np.tile(np.arange(g // 3) * 1000 + 1, 3)},
                       index=[f'g{i}' for i in range(g)])
    var['end'] = var['start'] + 500
    counts = rng.poisson(2, (n, g)).astype(float)
    log1p = np.log1p(counts)
    obs = pd.DataFrame({'cell_type': np.array(['T', 'tumor'] * (n // 2)),
                        'patient': np.where(np.arange(n) < n // 2, 'p1', 'p2')},
                       index=[f'c{i}' for i in range(n)])
    a = ad.AnnData(sparse.csr_matrix(counts), obs=obs, var=var)
    a.layers['counts'] = a.X.copy()
    a.layers['lognorm'] = sparse.csr_matrix(log1p)
    if registry:
        a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'},
                                       'layer:lognorm': {'kind': 'log1p_normalized'}}}
    return a


def _cnv_run(a, **kw):
    return _quiet(run_infercnv, a, reference_column='cell_type', reference_categories='T',
                  window_size=10, step=5, **kw)


def test_infercnv_and_ithgex_default_to_registered_log1p():
    for function in (run_infercnv, score_ithgex):
        assert inspect.signature(function).parameters['source'].default is None
        assert inspect.signature(getattr(sctidy_object, function.__name__)).parameters['source'].default is None
    a = _cnv()
    got, want = _cnv_run(a), _cnv_run(a, source='layer:lognorm')
    np.testing.assert_array_equal(got.obsm['X_cnv'].toarray(), want.obsm['X_cnv'].toarray())
    with pytest.raises(AssertionError):     # counts in X give another profile
        np.testing.assert_array_equal(got.obsm['X_cnv'].toarray(), _cnv_run(a, source='X').obsm['X_cnv'].toarray())
    pd.testing.assert_series_equal(score_ithgex(a, groupby='patient').obs['ithgex'],
                                   score_ithgex(a, groupby='patient', source='layer:lognorm').obs['ithgex'])


def test_infercnv_and_ithgex_need_a_registered_log1p_source():
    a = _cnv(registry=False)
    for call in (lambda: _cnv_run(a), lambda: score_ithgex(a, groupby='patient')):
        with pytest.raises(ValueError, match="kind='log1p_normalized'"):
            call()
    assert 'X_cnv' in _cnv_run(a, source='layer:lognorm').obsm


# ---------------------------------------------------------------- scDblFinder wrapper

def test_remove_doublets_scdblfinder_signature():
    for function in (remove_doublets_scdblfinder, sctidy_dict.remove_doublets_scdblfinder):
        params = inspect.signature(function).parameters
        assert params['source'].default is None
        assert params['library_column'].default is inspect.Parameter.empty
    with pytest.raises(TypeError, match='library_column'):
        remove_doublets_scdblfinder(_cells())


# ---------------------------------------------------------------- pseudobulk and trajectory DE

def _cell_counts(n_per=30, seed=7):
    """Cells of two groups from eight samples (four control, four treated)."""
    rng = np.random.default_rng(seed)
    samples = [f's{i}' for i in range(8)]
    rows, obs = [], []
    for i, s in enumerate(samples):
        mu = np.full(40, 3.0)
        if i >= 4:
            mu[:6] *= 3
        rows.append(rng.poisson(mu, (n_per, 40)))
        obs += [(s, 'T' if k % 2 else 'B') for k in range(n_per)]
    counts = sparse.csr_matrix(np.vstack(rows).astype(np.int64))
    obs = pd.DataFrame(obs, columns=['sample_id', 'group'], index=[f'c{i}' for i in range(len(obs))])
    a = ad.AnnData(counts, obs=obs, var=pd.DataFrame(index=[f'g{j:02d}' for j in range(40)]))
    a.layers['counts'] = counts.copy()
    a.X = sparse.csr_matrix(np.log1p(counts.toarray()))     # X holds log1p, counts in the layer
    a.uns['sctidy'] = {'sources': {'layer:counts': {'kind': 'counts'}, 'X': {'kind': 'log1p_normalized'}}}
    return a


def _pb(a=None, **kw):
    return aggregate_pseudobulk(_cell_counts() if a is None else a, sample_column='sample_id',
                                groupby='group', **kw)


def _annotate(pb):
    pb.obs['condition'] = np.where(pb.obs['sample_id'].astype(str).str[1:].astype(int) >= 4, 'treated', 'control')
    pb.obs['donor'] = pb.obs['sample_id'].astype(str)
    return pb


def test_aggregate_pseudobulk_default_and_output_registry():
    a = _cell_counts()
    got, want = _pb(a), _pb(a, source='layer:counts')
    np.testing.assert_array_equal(got.X.toarray(), want.X.toarray())
    pd.testing.assert_frame_equal(got.obs, want.obs)
    assert got.uns['sctidy']['sources'] == {'X': {'kind': 'counts'}}
    assert got.uns['sctidy']['value_type'] == 'counts'
    b = a.copy()
    b.uns['sctidy'] = {'sources': {}}
    with pytest.raises(ValueError, match="kind='counts'"):
        _pb(b)


def test_pseudobulk_de_default_reads_registered_counts():
    pb = _annotate(_pb())
    args = dict(group='T', condition='condition', biological_unit='donor', reference='control',
                contrast='treated')
    got = _quiet(run_pseudobulk_de, pb, **args)
    want = _quiet(run_pseudobulk_de, pb, source='X', **args)
    pd.testing.assert_frame_equal(got, want)
    assert got.attrs['source'] == 'X'
    bare = pb.copy()
    del bare.uns['sctidy']['sources']
    with pytest.raises(ValueError, match="kind='counts'"):
        _quiet(run_pseudobulk_de, bare, **args)


def test_pseudobulk_design_de_default_reads_registered_counts():
    pb = _annotate(_pb())
    sub = pb[pb.obs['group'] == 'T']
    design = build_pseudobulk_design(sub.obs, condition='condition', biological_unit='donor',
                                     design_mode='independent',
                                     categorical_references={'condition': 'control'})['design_matrix']
    contrast = pd.Series({c: float(c != design.columns[0]) for c in design.columns})
    args = dict(group='T', condition='condition', biological_unit='donor', design_mode='independent',
                design=design, contrast=contrast)
    got = _quiet(run_pseudobulk_design_de, pb, **args)
    want = _quiet(run_pseudobulk_design_de, pb, source='X', **args)
    pd.testing.assert_frame_equal(got, want)


def _trajectory(registry=True, seed=5):
    rng = np.random.default_rng(seed)
    n, g = 60, 12
    pt = rng.uniform(0, 4, n)
    mu = np.exp(rng.normal(2.5, 0.5, g)[:, None] + rng.normal(0, 0.2, g)[:, None] * pt[None])
    counts = rng.poisson(mu).astype(float).T
    a = ad.AnnData(counts.copy(), obs=pd.DataFrame({'pt': pt}, index=[f'c{i}' for i in range(n)]),
                   var=pd.DataFrame(index=[f'g{i}' for i in range(g)]))
    a.layers['counts'] = counts
    a.layers['lognorm'] = np.log1p(counts / counts.sum(1, keepdims=True) * 1e4)
    if registry:
        a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'},
                                       'layer:lognorm': {'kind': 'log1p_normalized'}}}
    return a


def test_trajectory_de_defaults_read_the_registry():
    params = inspect.signature(run_trajectory_de).parameters
    assert params['counts_source'].default is None and params['data_source'].default is None
    a = _trajectory()
    got = run_trajectory_de(a, trajectory_column='pt')
    want = run_trajectory_de(a, trajectory_column='pt', counts_source='layer:counts', data_source='layer:lognorm')
    pd.testing.assert_frame_equal(got, want)
    bare = _trajectory(registry=False)
    with pytest.raises(ValueError, match="kind='counts'"):
        run_trajectory_de(bare, trajectory_column='pt', data_source='layer:lognorm')
    with pytest.raises(ValueError, match="kind='log1p_normalized'"):
        run_trajectory_de(bare, trajectory_column='pt', counts_source='layer:counts')
