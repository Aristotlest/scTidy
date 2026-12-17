"""QC plots cut the x axis of long-tailed metrics (display only; synthetic data).

A few cells with very high nCount/nFeature must not squeeze the other cells into a narrow strip:
the overview and the density plot end the axis at max(Q3 + 3 IQR, cutoffs) plus 5% and say how
many cells lie beyond it. With batches, every density panel has its own x axis and the batches
of one metric share its range.
"""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sctidy.qc.filtering import run_qc_report
from sctidy.qc.plotting import (_tail_limits, plot_qc_metrics, plot_qc_overview,
                                prepare_qc_plots)


def _obs(n=400, seed=5, prefix='RNA'):
    rng = np.random.default_rng(seed)
    counts = rng.lognormal(8., .3, n).round()
    counts[:6] *= 40                                    # long right tail
    return pd.DataFrame({'sample_id': np.where(np.arange(n) % 2, 'B', 'A'),
                         f'nCount_{prefix}': counts,
                         f'nFeature_{prefix}': rng.normal(1500., 100., n).round(),
                         'pct_mt': rng.gamma(2., 1., n),
                         'flat': 3.},
                        index=[f'c{i}' for i in range(n)])


def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*args, **kw)


def _cut(v):
    q1, q3 = np.quantile(v, [.25, .75])
    want = q3 + 3. * (q3 - q1)
    return v.min(), want + .05 * (want - v.min())


def test_tail_limits_cut_long_tails_only():
    obs = _obs()
    lim = _tail_limits(obs, ['nCount_RNA', 'nFeature_RNA', 'flat', 'missing'])
    assert list(lim) == ['nCount_RNA']
    np.testing.assert_allclose(lim['nCount_RNA'], _cut(obs.nCount_RNA.to_numpy()), rtol=1e-12)
    # keep: always cut (sqrt columns); a constant column has no range and is skipped
    assert list(_tail_limits(obs, ['nFeature_RNA', 'flat'], keep=('nFeature_RNA', 'flat'))) == \
        ['nFeature_RNA']
    # a cutoff beyond the bulk stays inside the range
    far = _tail_limits(obs, ['nCount_RNA'], {'nCount_RNA': (None, 9e4)})
    assert far['nCount_RNA'][1] > 9e4


@pytest.mark.parametrize('batch', [None, 'sample_id'])
def test_density_auto_limits(batch):
    obs = _obs()
    t = prepare_qc_plots(obs)
    p = _quiet(plot_qc_metrics, t, qc_columns=['nCount_RNA', 'nFeature_RNA'], plot_type='density',
               batch_column=batch, raw_limits='auto')
    assert len(p.data) == 2 * len(obs)                  # plot data stays R's long table
    lo, hi = _cut(obs.nCount_RNA.to_numpy())
    beyond = int((obs.nCount_RNA > hi).sum())
    assert beyond == 6
    assert p.labels.caption == (f'x axis cut for long tails: nCount_RNA at {lo:.4g} to {hi:.4g} '
                                f'({beyond} cells beyond)')
    _quiet(p.draw)
    layout = p.layout.layout
    ranges = {}
    for row in layout.itertuples():
        ranges.setdefault(str(row.metric), []).append(
            tuple(p.layout.panel_params[row.PANEL - 1].x.limits))
    count, feature = ranges['nCount_RNA'], ranges['nFeature_RNA']
    assert len(set(count)) == 1 and len(set(feature)) == 1     # one x range per metric
    assert count[0][1] < obs.nCount_RNA.max() / 5               # the tail is off the axis
    assert feature[0][1] < 3000                                 # not squeezed by nCount
    if batch is not None:
        assert len(layout) == 4
        assert layout.groupby('metric', observed=True).ROW.nunique().eq(1).all()
        assert layout.groupby('_batch', observed=True).COL.nunique().eq(1).all()


def test_density_default_full_range_and_argument_checks():
    t = prepare_qc_plots(_obs())
    p = plot_qc_metrics(t, qc_columns=['nCount_RNA'], plot_type='density')
    assert p.labels.caption is None
    with pytest.raises(ValueError, match="plot_type='density' only"):
        plot_qc_metrics(t, plot_type='violin', raw_limits='auto')
    with pytest.raises(ValueError, match='min < max'):
        plot_qc_metrics(t, plot_type='density', raw_limits={'nCount_RNA': (5, 1)})
    with pytest.raises(ValueError, match='dict'):
        plot_qc_metrics(t, plot_type='density', raw_limits='full')


def test_overview_cuts_long_tailed_counts():
    obs = _obs()
    a = ad.AnnData(sp.csr_matrix((len(obs), 2), dtype=np.float32), obs=obs)
    panels = _quiet(plot_qc_overview, a)
    count = panels[1]
    lo, hi = _cut(obs.nCount_RNA.to_numpy())
    np.testing.assert_allclose(count.coordinates.limits.x, (lo, hi), rtol=1e-12)
    assert count.labels.x == f'nCount_RNA (axis cut at {hi:.4g}; 6 cells beyond)'
    assert panels[0].coordinates.limits.x is None          # nFeature has no long tail


def test_spatial_report_cuts_density_and_overview():
    obs = _obs(prefix='Spatial').drop(columns='flat')
    a = ad.AnnData(sp.csr_matrix((len(obs), 2), dtype=np.float32), obs=obs)
    a.uns['sctidy'] = {'assay': 'Spatial'}
    qc = _quiet(run_qc_report, a)
    density = qc['plots']['density']
    assert len(density.data) == 2 * len(obs)
    assert density.labels.caption.startswith('x axis cut for long tails: nCount_Spatial at ')
    overview = qc['plots']['before']['all']
    assert overview[1].labels.x.startswith('nCount_Spatial (axis cut at ')
    # display only: the cells kept follow the MAD flags, not the axis
    assert qc['obj_filtered'].adata.n_obs == int((~qc['qc_table'].is_outlier.astype(bool)).sum())
