"""run_scdblfinder: platform-aware doublet rate band (R dbr.sd) and the doublet_rate_sd override."""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sctidy.qc._scdblfinder import _threshold
from sctidy.qc.doublets import remove_doublets_scdblfinder, run_scdblfinder


def _sample(platform=None, n=150, seed=0):
    rng = np.random.default_rng(seed)
    counts = sp.csr_matrix(rng.poisson(rng.lognormal(0., 1., (n, 120))).astype(np.float32))
    obs = pd.DataFrame({'sample_id': ['S1'] * n}, index=[f'c{i:03}' for i in range(n)])
    a = ad.AnnData(counts.copy(), obs=obs, var=pd.DataFrame(index=[f'g{j:03}' for j in range(120)]))
    a.layers['counts'] = counts
    if platform is not None:
        a.uns['sctidy'] = {'import': {'platform': platform}}
    return a


def _run(a, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        out = run_scdblfinder(a, source='layer:counts', library_column='sample_id', **kw)
    return out, [w for w in caught if 'no platform recorded' in str(w.message)]


def _config(out):
    return out.uns['sctidy']['scdblfinder']['config']


def _rate_sds(out):
    libraries = out.uns['sctidy']['scdblfinder']['libraries'].values()
    return sorted({lib['threshold_diagnostics']['rate_sd'] for lib in libraries})


def test_10x_platform_uses_r_default_band_silently(capsys):
    out, warned = _run(_sample('10x_chromium'))
    config = _config(out)
    assert not warned and 'data-driven' not in capsys.readouterr().out
    assert config['rate_sd_mode'] == 'r_default' and config['rate_sd'] == -1.
    assert config['platform'] == '10x_chromium'
    rate = .008 * 150 / 1000
    assert _rate_sds(out) == [pytest.approx(.5 * rate + .025)]


def test_other_platform_is_data_driven_and_printed(capsys):
    out, warned = _run(_sample('other_single_cell'))
    config = _config(out)
    printed = capsys.readouterr().out
    assert not warned
    assert "platform 'other_single_cell' is not 10x Chromium" in printed and 'dbr.sd = 1' in printed
    assert config['rate_sd_mode'] == 'data_driven_non_10x' and config['rate_sd'] == 1.
    assert _rate_sds(out) == [1.]


def test_no_platform_warns_once_and_keeps_heuristic():
    out, warned = _run(_sample())
    assert len(warned) == 1
    assert _config(out)['rate_sd_mode'] == 'r_default' and _config(out)['platform'] == ''


def test_explicit_rate_on_other_platform_keeps_r_default(capsys):
    out, warned = _run(_sample('other_single_cell'), expected_doublet_rate=.05)
    assert not warned and 'data-driven' not in capsys.readouterr().out
    assert _config(out)['rate_sd_mode'] == 'r_default'
    assert _rate_sds(out) == [pytest.approx(.5 * .05 + .025)]


def test_explicit_rate_sd_overrides_platform():
    out, warned = _run(_sample(), doublet_rate_sd=.3)
    assert not warned
    assert _config(out)['rate_sd_mode'] == 'explicit' and _config(out)['rate_sd'] == .3
    assert _rate_sds(out) == [.3]


@pytest.mark.parametrize('bad', [0, -.1, 1.5, True, 'x', np.nan])
def test_invalid_rate_sd_raises(bad):
    with pytest.raises(ValueError, match='doublet_rate_sd'):
        run_scdblfinder(_sample('10x_chromium'), source='layer:counts', library_column='sample_id',
                        doublet_rate_sd=bad)


def test_threshold_sd_override_sets_band():
    scores = np.array([.1, .2, .5, .9, .95]); include = np.ones(5, bool)
    _, default = _threshold(scores, 3, .1, include)
    _, wide = _threshold(scores, 3, .1, include, sd=1.)
    assert default['rate_sd'] == pytest.approx(.5 * .1 + .025)
    assert wide['rate_sd'] == 1.
    assert wide['expected_lower'] == 0. and wide['expected_upper'] == 3.


def test_remove_doublets_scdblfinder_forwards_rate_sd():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        got = remove_doublets_scdblfinder(_sample(), source='layer:counts', library_column='sample_id',
                                          doublet_rate_sd=.4)
    assert got.adata.uns['sctidy']['scdblfinder']['config']['rate_sd'] == .4
