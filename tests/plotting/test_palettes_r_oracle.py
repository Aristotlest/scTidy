"""R oracle: sctidy.plotting.palettes vs scales, viridisLite, RColorBrewer and grDevices.

Every comparison is exact, colour by colour:
- hue_pal vs scales::hue_pal()(n) for n = 1..20 and non-default h/c/l/h.start/direction;
- sctidy_palette(n, option) vs viridisLite::viridis(n, option) for all eight options
  and n = 1, 2, 3, 5, 10, 50, 256, 300;
- every RColorBrewer palette vs scales::pal_brewer(palette)(n) for n = 1, 2, 3, 5, max;
- every grDevices::hcl.pals() palette vs grDevices::hcl.colors(n, palette) for n = 5, 10
  (through the hcl: prefix), plus bare-name collision priority.
"""
from tests import _paths
import json
import os
import subprocess

import pytest

from sctidy.plotting._palette_data import BREWER_TABLES
from sctidy.plotting._rplot_scales import R_HCL_PALS
from sctidy.plotting.palettes import hue_pal, sctidy_palette

RSCRIPT = _paths.RSCRIPT
pytestmark = pytest.mark.skipif(not os.path.exists(RSCRIPT), reason='reference Rscript missing')

VIRIDIS_OPTIONS = ('viridis', 'plasma', 'magma', 'inferno', 'cividis', 'rocket', 'mako', 'turbo')
VIRIDIS_N = (1, 2, 3, 5, 10, 50, 256, 300)
HUE_CUSTOM = [
    {'n': 5, 'h': [0, 360], 'c': 50, 'l': 50, 'h_start': 30, 'direction': -1},
    {'n': 7, 'h': [30, 90], 'c': 80, 'l': 70, 'h_start': 0, 'direction': 1},
    {'n': 4, 'h': [15, 375], 'c': 120, 'l': 40, 'h_start': 45, 'direction': -1},
    {'n': 6, 'h': [15, 375], 'c': 100, 'l': 60, 'h_start': 0, 'direction': 1},
    {'n': 3, 'h': [300, 60], 'c': 100, 'l': 65, 'h_start': 0, 'direction': 1},
]


def _run_r(tmp_path):
    inputs = {
        'hue_custom': HUE_CUSTOM,
        'viridis': {'n': list(VIRIDIS_N), 'options': list(VIRIDIS_OPTIONS)},
        'brewer': {name: [1, 2, 3, 5, max(table)] for name, table in BREWER_TABLES.items()},
        'hcl': {name: [5, 10] for name in R_HCL_PALS},
    }
    (tmp_path / 'in.json').write_text(json.dumps(inputs))
    script = r'''
d <- jsonlite::fromJSON("in.json", simplifyVector = FALSE)
out <- list()
out$hue_default <- lapply(1:20, function(n) scales::hue_pal()(n))
out$hue_custom <- lapply(d$hue_custom, function(p) {
  scales::hue_pal(h = unlist(p$h), c = p$c, l = p$l,
                  h.start = p$h_start, direction = p$direction)(p$n)
})
out$viridis <- lapply(unlist(d$viridis$options), function(opt) {
  ns <- unlist(d$viridis$n)
  setNames(lapply(ns, function(n) substr(viridisLite::viridis(n, option = opt), 1, 7)),
           as.character(ns))
})
names(out$viridis) <- unlist(d$viridis$options)
out$brewer <- lapply(names(d$brewer), function(nm) {
  ns <- unlist(d$brewer[[nm]])
  setNames(lapply(ns, function(n) suppressWarnings(scales::pal_brewer(palette = nm)(n))),
           as.character(ns))
})
names(out$brewer) <- names(d$brewer)
out$hcl <- lapply(names(d$hcl), function(nm) {
  ns <- unlist(d$hcl[[nm]])
  setNames(lapply(ns, function(n) grDevices::hcl.colors(n, palette = nm)),
           as.character(ns))
})
names(out$hcl) <- names(d$hcl)
out$versions <- list(R = as.character(getRversion()),
                     scales = as.character(packageVersion("scales")),
                     viridisLite = as.character(packageVersion("viridisLite")),
                     RColorBrewer = as.character(packageVersion("RColorBrewer")))
writeLines(jsonlite::toJSON(out, auto_unbox = FALSE), "out.json")
'''
    (tmp_path / 'oracle.R').write_text(script)
    proc = subprocess.run([RSCRIPT, '--vanilla', 'oracle.R'], cwd=tmp_path,
                          capture_output=True, text=True,
                          env=dict(os.environ, LC_ALL='C', LANG='C'))
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads((tmp_path / 'out.json').read_text())


@pytest.fixture(scope='module')
def r_palettes(tmp_path_factory):
    return _run_r(tmp_path_factory.mktemp('palettes_r'))


def test_hue_pal_matches_scales(r_palettes):
    for n in range(1, 21):
        assert hue_pal(n) == r_palettes['hue_default'][n - 1]
    for params, want in zip(HUE_CUSTOM, r_palettes['hue_custom']):
        got = hue_pal(params['n'], c=params['c'], l=params['l'], h=tuple(params['h']),
                      h_start=params['h_start'], direction=params['direction'])
        assert got == want
        assert sctidy_palette(params['n'], 'hue', c=params['c'], l=params['l'],
                              h=tuple(params['h']), h_start=params['h_start'],
                              direction=params['direction']) == want


def test_viridis_family_matches_viridisLite(r_palettes):
    for opt in VIRIDIS_OPTIONS:
        for n in VIRIDIS_N:
            assert sctidy_palette(n, opt) == r_palettes['viridis'][opt][str(n)]
            assert sctidy_palette(n, opt, rev=True) == r_palettes['viridis'][opt][str(n)][::-1]


def test_brewer_matches_scales_pal_brewer(r_palettes):
    for name in BREWER_TABLES:
        for n, want in r_palettes['brewer'][name].items():
            assert sctidy_palette(int(n), name) == want


def test_hcl_matches_grdevices(r_palettes):
    for name in R_HCL_PALS:
        for n, want in r_palettes['hcl'][name].items():
            assert sctidy_palette(int(n), 'hcl:' + name) == want
            assert sctidy_palette(int(n), 'hcl:' + name, rev=True) == want[::-1]


def test_name_collision_priority_matches_r(r_palettes):
    shadowed_viridis = {'cividis', 'inferno', 'mako', 'plasma', 'rocket', 'viridis'}
    for name in R_HCL_PALS:
        low = name.lower()
        if low in shadowed_viridis:
            assert sctidy_palette(5, name) == r_palettes['viridis'][low]['5']
            assert sctidy_palette(5, name) == sctidy_palette(5, 'viridis:' + low)
        elif low in {k.lower() for k in BREWER_TABLES}:
            assert sctidy_palette(5, name) == r_palettes['brewer'][name]['5']
            assert sctidy_palette(5, name) == sctidy_palette(5, 'brewer:' + name)
        else:
            assert sctidy_palette(5, name) == r_palettes['hcl'][name]['5']
