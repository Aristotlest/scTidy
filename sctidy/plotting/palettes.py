"""R-compatible colour palettes for categorical and sequential use.

Use :func:`preview_palette` to display generated or supplied colours in a
notebook or terminal. The generators return lists of uppercase ``#RRGGBB`` strings:

- :func:`hue_pal`: ``scales::hue_pal()(n)`` (default ``h = c(0, 360) + 15``,
  ``c = 100``, ``l = 65``, ``h.start = 0``, ``direction = 1``), using farver's
  polar-Luv ("hcl") encoding, with the same arithmetic for non-default
  parameters.
- :func:`sctidy_palette`: one entry point for the mainstream palettes:

  * ``hue`` (aliases ``ggplot``, ``ggplot2``, ``scales``);
  * ``topic_regulatory`` (15 recorded anchor colours; deterministic equally spaced linear sRGB
    interpolation when more than 15 colours are requested);
  * the viridisLite family (``viridis``, ``plasma``, ``magma``, ``inferno``,
    ``cividis``, ``rocket``, ``mako``, ``turbo``), reproducing
    ``viridisLite::viridis(n, option)`` exactly: the 256-colour map is
    converted to CIE Lab with grDevices' ``convertColor`` rules, each channel
    is interpolated with ``stats::splinefun(method = "fmm")`` (third divided
    difference end conditions) over 256 knots and converted back to sRGB;
  * all ``RColorBrewer::brewer.pal.info`` names with the
    ``scales::pal_brewer`` rules (``brewer.pal(n, name)`` for every ``n``;
    ``n = 1, 2`` are the first ``n`` colours of the 3-colour palette);
  * all ``grDevices::hcl.pals()`` names via
    :func:`sctidy.plotting._rplot_scales.r_hcl_pal_colors` (exact and unique
    prefix matching as in ``grDevices``);
  * the matplotlib categorical palettes ``tab10``, ``tab20``, ``tab20b``,
    ``tab20c``;
  * fixed-size journal, scientific-tool and design-system styles:
    ``npg`` (alias ``nature``), ``nrc``, ``aaas`` (alias ``science``),
    ``cell``, ``lancet``, ``nejm``, ``jama``, ``bmj``, ``jco``, ``d3``,
    ``ucscgb``, ``igv``, ``cosmic``, ``uchicago`` and ``material``. The
    journal/tool sets reproduce the public ggsci colour tables; ``cell`` is a
    ScTidy-defined Cell Press-inspired set (not an official Cell Press table)
    and ``material`` is the 19-hue Material Design 500 categorical set. They
    can also be forced with the ``style:`` prefix (for example
    ``'style:npg'``).

Name collisions resolve in the order hue aliases, viridis family,
RColorBrewer, named styles, ``topic_regulatory``, matplotlib, ``hcl.pals``. A
palette can be forced with the case-insensitive prefixes ``viridis:``,
``brewer:``, ``style:`` and ``hcl:`` (for example ``'hcl:Spectral'`` selects
``grDevices::hcl.colors(n, "Spectral")`` while ``'Spectral'`` is the
RColorBrewer palette); :func:`palettes` lists the canonical names, including
namespaced ``hcl:`` entries for shadowed ``hcl.pals`` names. Fixed-size
palettes (RColorBrewer, named styles and ``tab*``) raise ``ValueError`` when
``n`` exceeds their number of colours; hue, viridis, ``hcl.pals`` and
``topic_regulatory`` accept any ``n >= 0``. The named
``topic_regulatory`` palette returns the first ``n`` of its 15 recorded anchors
for ``n <= 15``. For ``n > 15`` it samples ``n`` equally spaced positions by
linear interpolation of the sRGB channels across all 15 anchors. ``rev=True``
reverses the final list for every family.

Checked against the reference R environment by
tests/plotting/test_palettes_r_oracle.py.
"""
import contextvars
import html
import numbers
import os
import re
from contextlib import contextmanager
from itertools import batched

import numpy as np

from sctidy.plotting._palette_data import (
    BREWER_TABLES,
    STYLE_PALETTE_ALIASES,
    STYLE_PALETTES,
    TAB_COLORS,
    TOPIC_REGULATORY_PALETTE,
    VIRIDIS_TABLES,
)
from sctidy.plotting._rplot_scales import (
    R_HCL_PALS,
    R_PLASMA_256,
    R_VIRIDIS_256,
    _hcl_charmatch,
    _hcl_fx,
    _r_hcl,
    r_hcl_pal_colors,
)

__all__ = ['hue_pal', 'sctidy_palette', 'palettes', 'preview_palette', 'get_colors',
           'set_default_palette', 'get_default_palette', 'reset_default_palette', 'palette_context',
           'resolve_categorical_palette', 'category_colors']

_HUE_ALIASES = ('hue', 'ggplot', 'ggplot2', 'scales')
_STYLE_NAMES = {name.lower(): name for name in STYLE_PALETTES}
_STYLE_ALIASES = {alias.lower(): target for alias, target in STYLE_PALETTE_ALIASES.items()}
_TOPIC_ALIASES = ('topic_regulatory', 'topic')
_VIRIDIS_OPTIONS = ('viridis', 'plasma', 'magma', 'inferno', 'cividis', 'rocket', 'mako', 'turbo')
_VIRIDIS_TABLES = {
    'viridis': tuple(R_VIRIDIS_256),
    'plasma': tuple(R_PLASMA_256),
    **VIRIDIS_TABLES,
}
_BREWER_NAMES = {name.lower(): name for name in BREWER_TABLES}
_HCL_NAMES = {_hcl_fx(name): name for name in R_HCL_PALS}
_HCL_SHADOWED = sorted(name for name in R_HCL_PALS
                       if name.lower() in _VIRIDIS_OPTIONS or name.lower() in _BREWER_NAMES)


def _validate_n(n):
    """Non-negative integer (bools rejected); 0 is allowed."""
    if isinstance(n, bool) or not isinstance(n, numbers.Integral):
        raise TypeError(f'n must be an integer, got {type(n).__name__}')
    n = int(n)
    if n < 0:
        raise ValueError(f'n must be a non-negative integer, got {n}')
    return n


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f'{name} must be a real number, got {type(value).__name__}')
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f'{name} must be finite')
    return value


def hue_pal(n, *, c=100, l=65, h=(15, 375), h_start=0, direction=1):
    """``scales::hue_pal(h, c, l, h.start, direction)(n)``.

    Parameters
    ----------
    n : required
        Non-negative integer number of colours; ``0`` returns ``[]``.
    c : default 100
        Non-negative chroma passed to farver's HCL encoding.
    l : default 65
        Luminance in ``[0, 100]``.
    h : default (15, 375)
        Two-element hue range in degrees (``c(0, 360) + 15``). When ``(h[1] - h[0]) % 360 < 1``,
        the upper bound is reduced by ``360 / n`` as in ``scales``.
    h_start : default 0
        Rotation in degrees added to every hue before wrapping modulo 360.
    direction : default 1
        ``1`` for the default order, ``-1`` to reverse the colours.

    Returns
    -------
    ``list`` of ``n`` uppercase ``#RRGGBB`` strings.

    Examples
    --------
    >>> from sctidy.plotting.palettes import hue_pal
    >>> colors = hue_pal(5)
    >>> colors = hue_pal(6, c=50, l=50, h=(0, 360), h_start=30, direction=-1)
    """
    n = _validate_n(n)
    c = _number(c, 'c')
    l = _number(l, 'l')
    if c < 0:
        raise ValueError('c must be non-negative')
    if not 0 <= l <= 100:
        raise ValueError('l must be between 0 and 100')
    if isinstance(h, (str, bytes)) or not hasattr(h, '__len__') or len(h) != 2:
        raise ValueError('h must be a sequence of two numbers')
    h0, h1 = (_number(v, 'h') for v in h)
    h_start = _number(h_start, 'h_start')
    if isinstance(direction, bool) or direction not in (1, -1):
        raise ValueError('direction must be 1 or -1')
    if n == 0:
        return []
    if (h1 - h0) % 360 < 1:                 # R: (diff(h) %% 360) < 1
        h1 = h1 - 360. / n
    if n == 1:
        hues = [h0]
    else:                                   # R seq(h[1], h[2], length.out = n)
        step = (h1 - h0) / (n - 1)
        hues = [h0] + [h0 + k * step for k in range(1, n - 1)] + [h1]
    hues = [(x + h_start) % 360. for x in hues]
    cols = list(_r_hcl(hues, c=c, l=l))
    return cols[::-1] if direction == -1 else cols


# --- viridisLite::viridis (grDevices::colorRamp space = "Lab", spline) ------
# Constants from R's grDevices convertColor (sRGB <-> XYZ <-> Lab, D65).
_CONVERT_M = np.array([
    [0.41682134188531705, 0.21492350440961661, 0.019538500400874251],
    [0.35657671707797467, 0.71315343415594934, 0.11885890569265833],
    [0.17980765358608541, 0.071923061434434166, 0.94698697555338329],
])
_CONVERT_M_INV = np.linalg.inv(_CONVERT_M)
_WHITE_XYZ = np.array([0.3137 / 0.3291, 1.0, (1.0 - 0.3137 - 0.3291) / 0.3291])
_LAB_EPS = 216. / 24389.
_LAB_KAPPA = 24389. / 27.


def _srgb_to_lab(rgb):
    """grDevices::convertColor(from = "sRGB", to = "Lab") for (k, 3) rgb in 0..1."""
    lin = np.where(rgb < 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    r = (lin @ _CONVERT_M) / _WHITE_XYZ
    f = np.where(r <= _LAB_EPS, (_LAB_KAPPA * r + 16.) / 116., np.cbrt(r))
    return np.stack([116. * f[:, 1] - 16.,
                     500. * (f[:, 0] - f[:, 1]),
                     200. * (f[:, 1] - f[:, 2])], axis=1)


def _lab_to_srgb(lab):
    """Inverse of :func:`_srgb_to_lab`; grDevices convertColor trims to 5 digits."""
    L = lab[:, 0]
    yr = np.where(L < _LAB_KAPPA * _LAB_EPS, L / _LAB_KAPPA, ((L + 16.) / 116.) ** 3)
    fy = (np.where(yr <= _LAB_EPS, _LAB_KAPPA * yr, L) + 16.) / 116.
    fx = lab[:, 1] / 500. + fy
    fz = fy - lab[:, 2] / 200.
    fx3, fz3 = fx ** 3, fz ** 3
    xr = np.where(fx3 <= _LAB_EPS, (116. * fx - 16.) / _LAB_KAPPA, fx3)
    zr = np.where(fz3 <= _LAB_EPS, (116. * fz - 16.) / _LAB_KAPPA, fz3)
    xyz = np.stack([xr * _WHITE_XYZ[0], yr * _WHITE_XYZ[1], zr * _WHITE_XYZ[2]], axis=1)
    lin = xyz @ _CONVERT_M_INV
    out = np.where(lin <= 0.0031308, 12.92 * lin,
                   1.055 * np.where(lin > 0, lin, 0) ** (1. / 2.4) - 0.055)
    return np.round(np.clip(out, 0., 1.), 5)


def _seq_0_1(n):
    """R ``seq(0, 1, length.out = n)`` arithmetic."""
    if n == 1:
        return np.array([0.])
    if n == 2:
        return np.array([0., 1.])
    step = 1. / (n - 1)
    return np.array([0.] + [k * step for k in range(1, n - 1)] + [1.])


def _dd3(xs, ys):
    """Third divided difference of four knots."""
    f = np.diff(ys) / np.diff(xs)
    g = np.diff(f) / (xs[2:] - xs[:-2])
    return (g[1] - g[0]) / (xs[3] - xs[0])


def _spline_coef(x, y):
    """Cubic spline second derivatives and polynomial coefficients.

    Matches ``stats::splinefun(x, y, method = "fmm")``: continuous first and
    second derivatives with the FMM end conditions (third derivative on the
    first/last interval equals the third divided difference of the first/last
    four knots).
    """
    n = len(x)
    h = np.diff(x)
    A = np.zeros((n, n))
    rhs = np.zeros(n)
    for i in range(1, n - 1):
        A[i, i - 1] = h[i - 1]
        A[i, i] = 2. * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]
        rhs[i] = 6. * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    A[0, 0] = -1.
    A[0, 1] = 1.
    rhs[0] = 6. * h[0] * _dd3(x[:4], y[:4])
    A[n - 1, n - 2] = -1.
    A[n - 1, n - 1] = 1.
    rhs[n - 1] = 6. * h[n - 2] * _dd3(x[n - 4:], y[n - 4:])
    M = np.linalg.solve(A, rhs)
    b = np.diff(y) / h - h * (2. * M[:-1] + M[1:]) / 6.
    c = M[:-1] / 2.
    d = (M[1:] - M[:-1]) / (6. * h)
    return x, y, b, c, d


def _spline_eval(coef, xs):
    x, y, b, c, d = coef
    xs = np.asarray(xs, dtype=float)
    idx = np.clip(np.searchsorted(x, xs, side='right') - 1, 0, len(x) - 2)
    t = xs - x[idx]
    return y[idx] + t * (b[idx] + t * (c[idx] + t * d[idx]))


def _viridis_colors(n, option):
    """``viridisLite::viridis(n, option = option)`` (default begin = 0, end = 1)."""
    if n == 0:
        return []
    table = _VIRIDIS_TABLES[option]
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in table], dtype=float) / 255.
    lab = _srgb_to_lab(rgb)
    x = _seq_0_1(len(table))
    xs = _seq_0_1(n)
    vals = np.stack([_spline_eval(_spline_coef(x, lab[:, ch]), xs) for ch in range(3)], axis=1)
    out = np.round(_lab_to_srgb(vals) * 255.)
    return ['#%02X%02X%02X' % tuple(int(v) for v in row) for row in out]


def _brewer_colors(n, name):
    """``scales::pal_brewer(palette = name)(n)`` (error above maxcolors)."""
    table = BREWER_TABLES[name]
    max_n = max(table)
    if n > max_n:
        raise ValueError(f'palette {name!r} has at most {max_n} colours (requested n={n})')
    if n < 3:
        return list(table[3][:n])
    return list(table[n])


def _tab_colors(n, name):
    colors = TAB_COLORS[name]
    if n > len(colors):
        raise ValueError(f'palette {name!r} has at most {len(colors)} colours (requested n={n})')
    return list(colors[:n])


def _style_colors(n, name):
    colors = STYLE_PALETTES[name]
    if n > len(colors):
        raise ValueError(f'palette {name!r} has at most {len(colors)} colours (requested n={n})')
    return list(colors[:n])


def _unknown_palette(palette):
    return ValueError(f'unknown palette {palette!r}; available palettes: '
                      + ', '.join(palettes()))


def _resolve_palette(n, palette, kwargs):
    """Return the colour list for a validated n and palette name."""
    key = palette.strip()
    low = key.lower()
    forced = None
    for prefix in ('hcl:', 'brewer:', 'viridis:', 'style:'):
        if low.startswith(prefix):
            forced = prefix[:-1]
            key = key[len(prefix):].strip()
            low = key.lower()
            break

    def _no_kwargs(family):
        if kwargs:
            names = ', '.join(sorted(kwargs))
            raise TypeError(f'unexpected keyword argument(s) for {family} palette: {names}')

    def _style_name(name_low):
        canonical = _STYLE_ALIASES.get(name_low, name_low)
        if canonical in _STYLE_NAMES:
            return _STYLE_NAMES[canonical]
        return None

    def _resolve_style(name_low):
        name = _style_name(name_low)
        if name is None:
            raise _unknown_palette(palette)
        _no_kwargs('style')
        return _style_colors(n, name)

    if forced == 'hcl' or (forced is None and low not in _HUE_ALIASES
                           and low not in _VIRIDIS_OPTIONS and low not in _BREWER_NAMES
                           and _style_name(low) is None
                           and _hcl_fx(key) in _HCL_NAMES):
        _no_kwargs('hcl.pals')
        name = _HCL_NAMES.get(_hcl_fx(key))
        if name is None:
            try:
                name = _hcl_charmatch(key)
            except ValueError:
                raise _unknown_palette(palette) from None
        return r_hcl_pal_colors(n, name)
    if forced in ('hcl', 'brewer', 'viridis', 'style'):
        if forced == 'viridis' and low in _VIRIDIS_OPTIONS:
            _no_kwargs('viridis')
            return _viridis_colors(n, low)
        if forced == 'brewer' and low in _BREWER_NAMES:
            _no_kwargs('RColorBrewer')
            return _brewer_colors(n, _BREWER_NAMES[low])
        if forced == 'style':
            return _resolve_style(low)
        raise _unknown_palette(palette)
    if low in _HUE_ALIASES:
        return hue_pal(n, **kwargs)
    if low in _VIRIDIS_OPTIONS:
        _no_kwargs('viridis')
        return _viridis_colors(n, low)
    if low in _BREWER_NAMES:
        _no_kwargs('RColorBrewer')
        return _brewer_colors(n, _BREWER_NAMES[low])
    if _style_name(low) is not None:
        return _resolve_style(low)
    if low in _TOPIC_ALIASES:
        _no_kwargs('topic_regulatory')
        return _topic_regulatory_colors(n)
    if low in TAB_COLORS:
        _no_kwargs('matplotlib')
        return _tab_colors(n, low)
    # grDevices hcl.pals accepts unique prefixes (charmatch).
    try:
        hcl_name = _hcl_charmatch(key)
    except ValueError:
        raise _unknown_palette(palette) from None
    _no_kwargs('hcl.pals')
    return r_hcl_pal_colors(n, hcl_name)


def _topic_regulatory_colors(n):
    """Return anchor colours or their deterministic equally spaced sRGB interpolation."""
    anchors = TOPIC_REGULATORY_PALETTE
    if n <= len(anchors):
        return list(anchors[:n])
    rgb = np.asarray([[int(color[i:i + 2], 16) for i in (1, 3, 5)]
                      for color in anchors], dtype=float) / 255.0
    positions = np.linspace(0.0, 1.0, n)
    knots = np.linspace(0.0, 1.0, len(anchors))
    channels = np.column_stack([np.interp(positions, knots, rgb[:, channel])
                                for channel in range(3)])
    return ['#' + ''.join(f'{int(np.rint(255 * value)):02X}' for value in row)
            for row in channels]


def sctidy_palette(n, palette='hue', *, rev=False, **kwargs):
    """Generate ``n`` colours from a mainstream R/Python palette.

    Parameters
    ----------
    n : required
        Non-negative integer number of colours; ``0`` returns ``[]``.
    palette : default 'hue'
        Palette name: ``'hue'`` (aliases ``'ggplot'``, ``'ggplot2'``, ``'scales'``);
        ``'topic_regulatory'`` (alias ``'topic'``; first ``n`` of 15 anchors for ``n <= 15``,
        equally spaced linear sRGB interpolation above 15); viridisLite options ``'viridis'``,
        ``'plasma'``, ``'magma'``, ``'inferno'``, ``'cividis'``, ``'rocket'``, ``'mako'``,
        ``'turbo'``; any RColorBrewer palette (``'Set1'``, ``'Blues'``, ``'Spectral'``, ...);
        fixed-size named styles ``'npg'`` (alias ``'nature'``), ``'nrc'``, ``'aaas'`` (alias
        ``'science'``), ``'cell'``, ``'lancet'``, ``'nejm'``, ``'jama'``, ``'bmj'``, ``'jco'``,
        ``'d3'``, ``'ucscgb'``, ``'igv'``, ``'cosmic'``, ``'uchicago'``, ``'material'`` (also with
        the ``'style:'`` prefix; each accepts at most its own number of colours and raises
        ``ValueError`` above it); any ``grDevices::hcl.pals()`` palette (``'Dark 3'``,
        ``'Red-Blue'``, ...); or matplotlib ``'tab10'``, ``'tab20'``, ``'tab20b'``, ``'tab20c'``.
    rev : default False
        Bool; reverse the returned list for any family.
    **kwargs
        Hue palette only: passed to ``hue_pal`` (``c``, ``l``, ``h``, ``h_start``, ``direction``).
        Other families reject keyword arguments.

    Returns
    -------
    ``list`` of ``n`` uppercase ``#RRGGBB`` strings.

    Examples
    --------
    >>> from sctidy.plotting.palettes import sctidy_palette
    >>> colors = sctidy_palette(8, 'Set1')
    >>> viridis = sctidy_palette(50, 'viridis', rev=True)
    >>> hcl = sctidy_palette(7, 'hcl:Spectral')
    """
    if not isinstance(palette, str):
        raise TypeError(f'palette must be a string, got {type(palette).__name__}')
    if not isinstance(rev, bool):
        raise TypeError('rev must be a bool')
    n = _validate_n(n)
    cols = _resolve_palette(n, palette, kwargs)
    if n == 0:
        return []
    cols = list(cols)
    if rev:
        cols.reverse()
    return cols


def palettes():
    """Names of all palettes accepted by :func:`sctidy_palette` (sorted).

    Includes the namespaced ``hcl:<name>`` entries for ``hcl.pals`` palettes
    whose bare names are shadowed by the viridis family or RColorBrewer.

    Returns
    -------
    sorted ``list`` of unique palette names (aliases such as ``'ggplot'`` are not listed).

    Examples
    --------
    >>> from sctidy.plotting.palettes import palettes
    >>> names = palettes()
    """
    names = {'hue', *_VIRIDIS_OPTIONS, *TAB_COLORS, 'topic_regulatory', *_STYLE_NAMES.values(),
             *_BREWER_NAMES.values()}
    shadowed = set(_HCL_SHADOWED)
    names.update(name for name in R_HCL_PALS if name not in shadowed)
    names.update(f'hcl:{name}' for name in _HCL_SHADOWED)
    return sorted(names)


class _PalettePreview:
    """Display the same colours as notebook or terminal swatches."""

    def __init__(self, colors):
        self.colors = colors

    def __repr__(self):
        return f'_PalettePreview({self.colors!r})'

    def _repr_html_(self):
        swatches = []
        for color in self.colors:
            code = html.escape(color)
            swatches.append(
                f'<span role="img" title="{code}" aria-label="{code}" '
                f'style="background-color:{code};width:24px;height:24px;flex:none;'
                'box-sizing:border-box;border:1px solid #808080;overflow:hidden;'
                f'color:transparent;font-size:1px">{code}</span>'
            )
        return ('<div class="sctidy-palette" style="display:flex;flex-wrap:wrap;gap:4px">'
                + ' '.join(swatches) + '</div>')

    def __str__(self):
        if os.environ.get('NO_COLOR'):
            return ' '.join(self.colors)
        blocks = []
        for color in self.colors:
            r, g, b = bytes.fromhex(color[1:])
            blocks.append(f'\x1b[48;2;{r};{g};{b}m  \x1b[0m')
        return '\n'.join(' '.join(row) for row in batched(blocks, 32))


def preview_palette(n, palette=None, *, rev=False, **kwargs):
    """Display HTML swatches in notebooks or print ANSI blocks in rows of 32.

    Set ``NO_COLOR`` to a non-empty value for space-separated hex codes.

    Parameters
    ----------
    n : required
        Non-negative integer colour count, a single ``#RRGGBB`` string or an iterable of such
        strings. Zero gives an empty preview.
    palette : default None
        Palette name accepted by ``sctidy_palette`` (including the named styles such as ``'npg'``,
        ``'nature'``, ``'cell'``, ``'lancet'``, ``'material'``). Defaults to ``'hue'`` for counts.
        ``'topic_regulatory'`` expands above 15 by equally spaced linear sRGB interpolation;
        fixed-size palettes raise above their maximum. Leave as ``None`` for supplied colours.
    rev : default False
        Reverse the display order without changing the input.
    **kwargs
        For hue generation only, pass ``c``, ``l``, ``h``, ``h_start`` or ``direction`` to
        ``hue_pal``.

    Returns
    -------
    A preview object whose ``.colors`` is a list of uppercase ``#RRGGBB`` strings in display order.

    Examples
    --------
    >>> from sctidy.plotting.palettes import hue_pal, preview_palette
    >>> print(preview_palette(10, 'viridis'))
    >>> preview_palette(hue_pal(8))
    """
    if isinstance(n, numbers.Integral) and not isinstance(n, bool):
        return _PalettePreview(sctidy_palette(int(n), palette or 'hue', rev=rev, **kwargs))

    if palette is not None or kwargs:
        raise TypeError('palette and palette options require an integer n')
    if not isinstance(rev, bool):
        raise TypeError('rev must be a bool')
    try:
        values = (n,) if isinstance(n, str) else iter(n)
    except TypeError:
        raise TypeError('n must be an integer, a hex colour or an iterable of hex colours') from None
    colors = []
    for index, color in enumerate(values):
        if not isinstance(color, str) or not re.fullmatch(r'#[0-9A-Fa-f]{6}', color):
            raise ValueError(f'invalid colour {color!r} at position {index}: expected #RRGGBB')
        colors.append(color.upper())
    if rev:
        colors.reverse()
    return _PalettePreview(colors)


def _category_levels(data, column):
    """Observed non-missing labels of ``column`` in the same order plot functions use.

    Reuses the shared ``_labels`` resolver: an ordered categorical keeps its
    ``categories`` order (observed labels only); every other discrete column
    (plain string, unordered categorical, boolean) is ordered by
    ``icu_numeric_sort``, the ``stringr::str_sort(numeric=TRUE)`` equivalent that
    ``plot_umap`` uses. Continuous numeric columns are rejected and missing
    values are skipped.
    """
    import anndata as ad
    import pandas as pd
    from sctidy.plotting.visualization import _labels, _obs_column
    from sctidy.plotting._rplot_scales import icu_numeric_sort
    from sctidy.core.tidy_object import sctidy_object
    adata = data.adata if isinstance(data, sctidy_object) else data
    if not isinstance(adata, ad.AnnData):
        raise TypeError('data must be an AnnData or sctidy_object')
    series = _obs_column(adata, column)
    try:
        labels, levels = _labels(series, allow_bool=True)
    except ValueError as exc:
        raise TypeError(f'{column!r} must be a discrete (string/categorical/boolean) column, not '
                        'continuous; colour a continuous variable with '
                        'plot_umap(features=...) or expression_colors') from exc
    present = labels.notna()
    if isinstance(series.dtype, pd.CategoricalDtype) and series.cat.ordered:
        observed = set(labels[present])
        return [v for v in levels if v in observed]
    return icu_numeric_sort(dict.fromkeys(labels[present]))


def get_colors(data, column, *, palette='hue', rev=False, levels=None):
    """Map the categories of an ``obs`` column to ``sctidy_palette`` colours.

    Resolves the labels of ``column`` in the same order the plotting functions
    use (ordered categoricals keep their ``categories``; plain string columns use
    the ``stringr::str_sort(numeric=TRUE)`` order of ``plot_umap``), skips missing
    values, and assigns ``sctidy_palette(len(labels), palette, rev=rev)`` colours
    in that order. The ``dict`` keeps insertion order and can be passed straight to
    a plotting function's ``color_values=``. Continuous numeric columns are
    rejected (colour them with ``plot_umap(features=...)`` or ``expression_colors``).
    A finite palette (e.g. ``'Set1'``) raises the usual ``ValueError`` when labels
    outnumber it. ``levels`` pins a full ordered label set so the colours
    stay fixed across data subsets.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` holding the column in ``obs``.
    column : required
        Name of a discrete ``obs`` column (string, categorical or boolean).
    palette : default 'hue'
        Palette name passed to ``sctidy_palette``. The default is ``'hue'``; this helper does not
        follow ``set_default_palette`` (pass ``palette=get_default_palette()`` or use
        ``category_colors`` for the global default). ``'topic_regulatory'`` is the first ``n`` of
        15 anchors, then equally spaced linear sRGB interpolation for ``n > 15``. Fixed-size
        palettes raise above their maximum.
    rev : default False
        Bool; reverse the palette before assigning colours.
    levels : default None
        Optional complete ordered label sequence (unique, non-missing, non-empty). Colours follow
        this order and the full set is returned even when the data holds only a subset; every
        observed non-missing label must appear in it, otherwise ``ValueError``.

    Returns
    -------
    ``dict`` mapping each label to an uppercase ``#RRGGBB`` string, in assignment order.

    Examples
    --------
    >>> from sctidy.plotting.palettes import get_colors
    >>> colors = get_colors(adata, 'celltype', palette='Set1')
    """
    if levels is not None:
        if isinstance(levels, str):
            levels = [levels]
        levels = list(levels)
        if (not levels or not all(isinstance(v, str) for v in levels) or any(v == '' for v in levels)
                or len(set(levels)) != len(levels)):
            raise ValueError('levels must be a non-empty sequence of unique, non-missing, non-empty strings')
        observed = _category_levels(data, column)
        unknown = [v for v in observed if v not in set(levels)]
        if unknown:
            raise ValueError('observed labels missing from levels: ' + ', '.join(map(repr, unknown)))
        keys = levels
    else:
        keys = _category_levels(data, column)
    colors = sctidy_palette(len(keys), palette, rev=rev)
    return dict(zip(keys, colors))


# --- Global default categorical palette (context-local) -------------------------------
_DEFAULT_CATEGORICAL_PALETTE = 'hue'
_CURRENT_PALETTE = contextvars.ContextVar('sctidy_default_palette',
                                          default=(_DEFAULT_CATEGORICAL_PALETTE, False))


def set_default_palette(name='hue', *, reverse=False):
    """Set the global default palette for discrete (categorical) plot colours.

    The value is stored in a :class:`contextvars.ContextVar`, so it is local to
    the current thread and to each ``asyncio`` task; child threads and tasks
    start from the default ``'hue'`` unless they set it again.
    Continuous gradients (viridis/expression/heatmaps/pseudotime/time) and
    semantic colours (signature early/late weights, regulon positive/negative,
    ``coolwarm`` diverging scales, fixed status colours) never read this value;
    see the module docstring for the exact list of functions that do.

    Parameters
    ----------
    name : default 'hue'
        Palette name accepted by ``sctidy_palette`` (case-insensitive, including aliases such as
        ``'ggplot'``, ``'nature'``, ``'science'``, ``'Set1'``, ``'viridis'`` and the named styles
        ``'npg'``, ``'cell'``, ``'lancet'``, ...). Unknown names raise ``ValueError``.
    reverse : default False
        Bool; reverse every default categorical palette generated afterwards.

    Returns
    -------
    ``None``. Read the current value with ``get_default_palette``.

    Examples
    --------
    >>> from sctidy.plotting.palettes import set_default_palette, get_default_palette
    >>> set_default_palette('Set2')
    >>> name = get_default_palette()
    """
    if not isinstance(name, str):
        raise TypeError(f'palette name must be a string, got {type(name).__name__}')
    if not isinstance(reverse, bool):
        raise TypeError('reverse must be a bool')
    sctidy_palette(1, name)                       # validates aliases and namespaced prefixes
    _CURRENT_PALETTE.set((name, reverse))


def get_default_palette():
    """Name of the current global default categorical palette (default ``'hue'``).

    Returns
    -------
    ``str``. The name passed to the last ``set_default_palette`` in this context, or ``'hue'``.

    Examples
    --------
    >>> from sctidy.plotting.palettes import get_default_palette
    >>> name = get_default_palette()
    """
    return _CURRENT_PALETTE.get()[0]


def reset_default_palette():
    """Restore the global default categorical palette to ``'hue'``.

    Returns
    -------
    ``None``.

    Examples
    --------
    >>> from sctidy.plotting.palettes import reset_default_palette
    >>> reset_default_palette()
    """
    _CURRENT_PALETTE.set((_DEFAULT_CATEGORICAL_PALETTE, False))


@contextmanager
def palette_context(name, *, reverse=False):
    """Temporarily override the global default categorical palette.

    On exit (including when the body raises) the previous name and reverse flag
    of the current context are restored.

    Parameters
    ----------
    name : required
        Palette name accepted by ``sctidy_palette`` (including aliases and named styles such as
        ``'nature'``, ``'cell'``, ``'topic_regulatory'``).
    reverse : default False
        Bool; reverse the default categorical palette inside the context.

    Returns
    -------
    ``None`` (context manager; use with ``with``).

    Examples
    --------
    >>> from sctidy.plotting.palettes import get_default_palette, palette_context
    >>> with palette_context('Set2'):
    ...     name = get_default_palette()
    """
    if not isinstance(name, str):
        raise TypeError(f'palette name must be a string, got {type(name).__name__}')
    if not isinstance(reverse, bool):
        raise TypeError('reverse must be a bool')
    sctidy_palette(1, name)
    token = _CURRENT_PALETTE.set((name, reverse))
    try:
        yield
    finally:
        _CURRENT_PALETTE.reset(token)


def resolve_categorical_palette(n, palette=None):
    """Colours for ``n`` discrete categories: explicit palette or the global default.

    Every plotting function that colours discrete groups resolves its default
    colours here. An explicit ``palette`` (a name accepted by
    :func:`sctidy_palette`, or a sequence of colours) always wins over the
    global default set by :func:`set_default_palette`.

    Parameters
    ----------
    n : required
        Non-negative integer number of colours.
    palette : default None
        Palette name accepted by ``sctidy_palette``, an explicit colour sequence, or ``None`` for
        the global default.

    Returns
    -------
    ``list`` of ``n`` uppercase ``#RRGGBB`` strings.

    Examples
    --------
    >>> from sctidy.plotting.palettes import resolve_categorical_palette
    >>> colors = resolve_categorical_palette(4, 'Set2')
    """
    if palette is None:
        name, reverse = _CURRENT_PALETTE.get()
        return sctidy_palette(n, name, rev=reverse)
    if isinstance(palette, str):
        return sctidy_palette(n, palette)
    values = list(palette)
    n = _validate_n(n)
    if len(values) < n:
        raise ValueError(f'palette needs at least {n} colours, got {len(values)}')
    return values[:n]


def category_colors(levels, palette=None):
    """Map ``levels`` to colours in order, using the global default when ``palette`` is ``None``.

    The order of ``levels`` is kept exactly as given (callers keep the existing
    category/factor ordering rules), so the same level set yields the same
    level -> colour mapping in every plotting function that resolves its
    default colours here.

    Parameters
    ----------
    levels : required
        Ordered sequence of category labels.
    palette : default None
        Palette name, colour sequence or ``None`` for the global default.

    Returns
    -------
    ``dict`` mapping each level to an uppercase ``#RRGGBB`` string, in ``levels`` order.

    Examples
    --------
    >>> from sctidy.plotting.palettes import category_colors
    >>> colors = category_colors(['B', 'T'], 'Set2')
    """
    levels = list(levels)
    return dict(zip(levels, resolve_categorical_palette(len(levels), palette)))
