"""run_qc_report per-sample overviews; one-row plot_qc_overview with a cut pct_mt axis."""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from plotnine import geom_vline, ggplot
from plotnine.composition import Compose

from sctidy.qc.filtering import run_qc_report
from sctidy.qc.plotting import _sqrt_breaks, plot_qc_overview
from sctidy.core.tidy_object import sctidy_object


def _adata(n_per=200, high_mt_sample=None):
    rng = np.random.default_rng(1)
    ids = ['S2', 'S1', 'S3']                      # unsorted on purpose: keys follow R level order
    n = n_per * len(ids)
    pct = rng.gamma(2., 2., n)
    pct[rng.choice(n, 30, replace=False)] = rng.uniform(30., 80., 30)
    obs = pd.DataFrame({'sample_id': np.repeat(ids, n_per),
                        'nCount_RNA': rng.lognormal(8., .6, n).round(),
                        'nFeature_RNA': rng.lognormal(7., .4, n).round(),
                        'pct_mt': pct}, index=[f'c{i}' for i in range(n)])
    if high_mt_sample is not None:
        obs.loc[obs.sample_id == high_mt_sample, 'pct_mt'] = 60.
    return ad.AnnData(sp.csr_matrix((n, 3), dtype=np.float32), obs=obs)


def _report(a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return run_qc_report(a, **kw)


def _panels(fig):
    """The panels of the one-row overview, left to right."""
    return [fig] if isinstance(fig, ggplot) else [fig[i] for i in range(len(fig))]


def _vlines(panel):
    return sorted(float(v) for l in panel.layers if isinstance(l.geom, geom_vline)
                  for v in l.geom.data['x'])


def _xlim(panel):
    return tuple(panel.coordinates.limits.x)


def test_plot_keys_and_per_sample_dicts():
    a = _adata()
    plots = _report(a)['plots']
    assert list(plots) == ['scatter', 'violin', 'density', 'before', 'after']
    for stage in ('before', 'after'):
        assert list(plots[stage]) == ['all', 'S1', 'S2', 'S3']
        assert all(isinstance(fig, Compose) for fig in plots[stage].values())


def test_each_sample_uses_its_own_cutoffs_and_shared_axes():
    a = _adata()
    qc = _report(a)
    thr, kept = qc['thresholds'], qc['obj_filtered'].adata
    for sid in ('S1', 'S2', 'S3'):
        before, after = (_panels(qc['plots'][k][sid]) for k in ('before', 'after'))
        upper = float(thr.loc[(thr.metric == 'pct_mt') & (thr.batch == sid), 'upper'].iloc[0])
        mt_before = before[2]
        assert mt_before.labels.title == 'pct_mt (raw scale)'
        assert mt_before.labels.subtitle.startswith(f'cutoff none to {upper:.4g}\n')
        np.testing.assert_allclose(_vlines(mt_before), [upper], rtol=1e-12)    # raw units
        # before and after of one sample share every distribution axis, including the pct_mt cut
        assert [_xlim(p) for p in before[:3]] == [_xlim(p) for p in after[:3]]
        n_before = int((a.obs.sample_id == sid).sum())
        n_after = int((kept.obs.sample_id == sid).sum())
        assert before[3].labels.title == f'{sid}: before QC ({n_before} cells)'
        assert after[3].labels.title == f'{sid}: after QC ({n_after} cells)'


def test_pct_mt_axis_is_cut_to_the_bulk_of_cells():
    a = _adata()
    # Pooled cells (batch_column=None): the axis cut is checked on all cells together.
    mt = a.obs['pct_mt'].to_numpy()
    panel = _panels(plot_qc_overview(a, batch_column=None, thresholds={'pct_mt': (None, 20.)}))[2]
    q1, q3 = np.quantile(mt, [.25, .75])
    want = max(q3 + 3. * (q3 - q1), 20.)
    lo = mt.min()
    np.testing.assert_allclose(_xlim(panel), (lo, want + .05 * (want - lo)), rtol=1e-12)
    assert _xlim(panel)[1] < mt.max()                       # the 30 high cells are beyond the axis
    beyond = int((mt > _xlim(panel)[1]).sum())
    assert panel.labels.x == f'pct_mt (axis cut at {_xlim(panel)[1]:.4g}; {beyond} cells beyond)'
    np.testing.assert_allclose(_vlines(panel), [20.], rtol=1e-12)
    hist = next(l for l in panel.layers if type(l.geom).__name__ == 'geom_histogram')
    np.testing.assert_allclose(hist.stat.params['binwidth'], (_xlim(panel)[1] - lo) / 50, rtol=1e-12)
    # A cutoff beyond the bulk stays visible; a short-tailed column is not cut.
    far = _panels(plot_qc_overview(a, batch_column=None, thresholds={'pct_mt': (None, 70.)}))[2]
    assert _xlim(far)[1] >= 70.
    # Without the sqrt axis the long pct_mt tail is still cut; raw_limits={} shows the full range.
    raw = _panels(plot_qc_overview(a, batch_column=None, sqrt_columns=None))[2]
    assert _xlim(raw) == _xlim(_panels(plot_qc_overview(a, batch_column=None))[2])
    full = _panels(plot_qc_overview(a, batch_column=None, raw_limits={}))[2]
    assert full.labels.x == 'pct_mt' and full.coordinates.limits.x is None


def test_no_batch_column_keys_by_sample_name_with_fixed_thresholds():
    a = _adata()
    qc = _report(a, sample_name='donorA', batch_column=None, fixed_thresholds={'pct_mt': (None, 20.)})
    assert list(qc['plots']['before']) == ['all', 'donorA']
    mt = _panels(qc['plots']['after']['donorA'])[0]
    np.testing.assert_allclose(_vlines(mt), [20.], rtol=1e-12)
    assert mt.labels.subtitle.startswith('cutoff none to 20\noutside 0 of ')


def test_sample_without_cells_after_qc_is_none():
    a = _adata(high_mt_sample='S3')
    qc = _report(a, fixed_thresholds={'pct_mt': (None, 50.)})
    assert qc['plots']['after']['S3'] is None
    assert qc['plots']['after']['S1'] is not None
    assert qc['plots']['after']['all'] is not None
    assert qc['plots']['before']['S3'] is not None


def test_scatter_sqrt_axis_ticks_are_raw_values_and_can_be_turned_off():
    a = _adata()
    fit = _panels(plot_qc_overview(a, thresholds={'pct_mt': (None, 20.)}))[4]
    assert fit.labels.y == 'pct_mt (sqrt axis)'
    scale = next(s for s in fit.scales if 'y' in s.aesthetics)
    assert list(scale.labels) == [f'{b ** 2:g}' for b in scale.breaks]
    raw = _panels(plot_qc_overview(a, thresholds={'pct_mt': (None, 20.)}, sqrt_columns=None))[4]
    assert raw.labels.y == 'pct_mt'


def test_negative_column_keeps_raw_scale():
    a = _adata()
    a.obs['pct_mt'] = a.obs['pct_mt'] - 1.
    panels = _panels(plot_qc_overview(a, thresholds={'pct_mt': (None, 20.)}))
    # raw scatter axis (no sqrt with negative values); the distribution still cuts the long tail
    assert panels[4].labels.y == 'pct_mt'
    assert panels[2].labels.x.startswith('pct_mt (axis cut at ')
    assert _panels(plot_qc_overview(a, raw_limits={}))[2].labels.x == 'pct_mt'
    np.testing.assert_allclose(_vlines(panels[2]), [20.], rtol=1e-12)


@pytest.mark.parametrize('hi', [np.sqrt(15.), np.sqrt(80.), np.sqrt(100.), 30.])
def test_sqrt_breaks_are_spread_out(hi):
    pos, labels = _sqrt_breaks(0., hi)
    assert len(pos) >= 3
    assert np.all(np.diff(pos) >= .1 * hi - 1e-12)
    np.testing.assert_allclose(np.square(pos), [float(l) for l in labels], rtol=1e-12)


def test_layout_one_row_grey_scatters_and_fit():
    from plotnine import geom_abline, geom_hline, geom_point
    a = _adata()
    panels = _panels(plot_qc_overview(a, thresholds={'pct_mt': (None, 20.)}, title='S1: QC'))
    assert len(panels) == 5
    assert [p.labels.title for p in panels[:4]] == ['nFeature_RNA (raw scale)', 'nCount_RNA (raw scale)',
                                                    'pct_mt (raw scale)', f'S1: QC ({a.n_obs} cells)']
    assert panels[4].labels.subtitle.startswith(f'linear fit on the drawn axes, n = {a.n_obs}\n')
    for p in panels[3:]:
        point = next(l for l in p.layers if isinstance(l.geom, geom_point))
        assert point.geom.aes_params['color'] == '#9E9E9E' and 'color' not in point.mapping
    first, second = panels[3:]
    assert not any(isinstance(l.geom, geom_abline) for l in first.layers)
    fit = next(l for l in second.layers if isinstance(l.geom, geom_abline))
    x = np.log10(a.obs['nCount_RNA'].to_numpy() + 1.)
    y = np.sqrt(a.obs['pct_mt'].to_numpy())
    slope, intercept = np.polyfit(x, y, 1)
    np.testing.assert_allclose([fit.geom.data['slope'][0], fit.geom.data['intercept'][0]],
                               [slope, intercept], rtol=1e-10)
    r = np.corrcoef(x, y)[0, 1]
    assert f'Pearson r = {r:.3f}' in second.labels.subtitle
    assert f'n = {a.n_obs}' in second.labels.subtitle
    hline = next(l for l in second.layers if isinstance(l.geom, geom_hline))
    assert hline.geom.aes_params['color'] == '#E64B35'


def test_pooled_scatter_cutoffs_use_batch_colours():
    from plotnine import geom_hline, geom_vline
    qc = _report(_adata())
    panels = _panels(qc['plots']['before']['all'])
    for panel in (panels[2], panels[4]):              # pct_mt density and pct_mt scatter
        lines = [l for l in panel.layers if isinstance(l.geom, (geom_vline, geom_hline))]
        assert lines and all(l.mapping.get('color') == 'batch' for l in lines)


@pytest.mark.parametrize('wrap', [False, True])
def test_obj_filtered_is_sctidyobject_and_keeps_doublet_columns(wrap):
    a = _adata()
    rng = np.random.default_rng(2)
    a.obs['scDblFinder_score'] = rng.uniform(0., 1., a.n_obs)
    a.obs['scDblFinder_class'] = pd.Categorical(
        np.where(a.obs['scDblFinder_score'] > .9, 'doublet', 'singlet'), categories=['singlet', 'doublet'])
    qc = _report(sctidy_object(a) if wrap else a)
    kept = qc['obj_filtered']
    assert isinstance(kept, sctidy_object)
    obs = kept.adata.obs
    assert {'scDblFinder_score', 'scDblFinder_class'} <= set(obs.columns)
    pd.testing.assert_series_equal(obs['scDblFinder_score'], a.obs.loc[obs.index, 'scDblFinder_score'])
    assert list(obs['scDblFinder_class'].cat.categories) == ['singlet', 'doublet']
    assert 0 < kept.adata.n_obs < a.n_obs


def test_sample_named_all_is_rejected():
    a = _adata()
    a.obs['sample_id'] = a.obs['sample_id'].replace({'S1': 'all'})
    with pytest.raises(ValueError, match="'all'"):
        _report(a)
