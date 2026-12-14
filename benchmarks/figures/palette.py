"""Shared colours for the scTidy manuscript figures (Figs. 1-5) and the figures of docs/BENCHMARKS.md.

Scripts run with ``python -I`` (script directory not on sys.path), so each figure script loads this file
explicitly via ``sys.path.insert(0, str(Path(__file__).parent))``.

- SCTIDY / R: the two sides of every comparison (Figs. 2-4); SCTIDY is also the tidy-core accent in Fig. 1
  and the accent bar in Fig. 5.
- DOMAIN: Okabe-Ito hues (colour-blind safe) for the three module domains of Fig. 1 (used only there).
  ``*_LIGHT`` are box fills.
"""
INK, INK2, GRID = '#191919', '#666666', '#e3e3e3'
FILL, EDGE = '#f5f5f5', '#9a9a9a'

SCTIDY, SCTIDY_LIGHT, SCTIDY_PALE = '#257de0', '#9fc3ef', '#e3eefc'
R, R_BAND = '#6b6b6b', '#dedede'

SINGLE_CELL, SINGLE_CELL_LIGHT = '#009e73', '#e0f3ec'   # Okabe-Ito bluish green
SPATIAL, SPATIAL_LIGHT = '#e69f00', '#fcf0d6'           # Okabe-Ito orange
DOWNSTREAM, DOWNSTREAM_LIGHT = '#cc79a7', '#f7e6ef'     # Okabe-Ito reddish purple
DOMAIN = {'single-cell': (SINGLE_CELL, SINGLE_CELL_LIGHT), 'spatial': (SPATIAL, SPATIAL_LIGHT),
          'downstream': (DOWNSTREAM, DOWNSTREAM_LIGHT)}


def frame(a, labelsize=None, lw=0.8):
    """Boxed axes in the style of the decontX-python validation figure: all four spines in INK, outward ticks."""
    for sp in a.spines.values():
        sp.set_visible(True)
        sp.set_color(INK)
        sp.set_linewidth(lw)
    kw = {} if labelsize is None else {'labelsize': labelsize}
    a.tick_params(which='major', direction='out', colors=INK, labelcolor=INK, length=3, width=lw, **kw)
    a.tick_params(which='minor', direction='out', colors=INK, length=1.8, width=lw * 0.8)
