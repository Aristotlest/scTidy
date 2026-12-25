"""Build scTidy logo lockups (SVG + PNG), v9 design, P1 palette.

Design: sharp-cornered black hexagon with a thin light rim. Emblem: two
interlocked rounded hexagon rings, each split vertically into two colours --
left ring Python (blue | yellow), right ring R (grey | blue). Wordmark
"scTidy" in white (dark ink on light backgrounds) with an aqua i-dot.
Emblem + wordmark form one group, centred in the hexagon.

Rebuilds every file in this folder: python3 build_logo.py
(matplotlib + Pillow; wordmark font DejaVu Sans Bold, the font the
approved previews were rendered with).
"""
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "path"
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, PathPatch
from matplotlib.path import Path as MPath
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

BLACK = "#000000"
WHITE = "#FFFFFF"
WORD_DARK = "#14171C"
DARK_BG = "#0F1B2D"

# P1 palette (steel azure / golden / royal / silver)
PAL = dict(pyblue="#3F8FD6", pyyellow="#FFD23F", rblue="#2E63E6",
           rgrey="#C9CFD8", aqua="#45E0CE")

FONT = "DejaVu Sans"
PROP = FontProperties(family=FONT, weight="bold")
WORD = "scT\u0131dy"


def hex_pts(cx, cy, R):
    ang = np.deg2rad(np.arange(90, 450, 60))
    return np.c_[cx + R * np.cos(ang), cy + R * np.sin(ang)]


def rounded_poly_path(pts, r):
    n = len(pts)
    verts, codes = [], []
    for i in range(n):
        V = np.asarray(pts[i], float)
        A = np.asarray(pts[i - 1], float)
        B = np.asarray(pts[(i + 1) % n], float)
        dA = (A - V) / np.linalg.norm(A - V)
        dB = (B - V) / np.linalg.norm(B - V)
        P1, P2 = V + dA * r, V + dB * r
        verts.append(P1); codes.append(MPath.MOVETO if i == 0 else MPath.LINETO)
        verts.extend([V, P2]); codes.extend([MPath.CURVE3, MPath.CURVE3])
    verts.append(verts[0]); codes.append(MPath.CLOSEPOLY)
    return MPath(verts, codes)


def ppu(ax):
    fig = ax.figure
    p0 = ax.transData.transform((0, 0)); p1 = ax.transData.transform((1, 0))
    return (p1[0] - p0[0]) * 72.0 / fig.dpi


def _metrics(size):
    xh = TextPath((0, 0), "x", size=size, prop=PROP).get_extents()
    ch = TextPath((0, 0), "T", size=size, prop=PROP).get_extents()
    return xh.ymax, ch.ymax


def wordmark(ax, x, baseline, size, color_main, color_dot, ha="center", zorder=8):
    t = ax.text(x, baseline, WORD, fontfamily=FONT, fontweight="bold", fontsize=size,
                color=color_main, ha=ha, va="baseline", zorder=zorder)
    fig = ax.figure
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()

    def layout_width(s):
        tt = ax.text(0, 0, s, fontfamily=FONT, fontweight="bold", fontsize=size)
        w = tt.get_window_extent(renderer=ren).width
        tt.remove()
        return w

    x0, y0 = ax.transData.transform((x, baseline))
    x_start = x0 - layout_width(WORD) / 2 if ha == "center" else x0
    xi = x_start + layout_width("scT") + layout_width("\u0131") / 2
    inv = ax.transData.inverted()
    dx, _ = inv.transform((xi, y0))
    pt = 1.0 / ppu(ax)
    xh, ch = _metrics(size)
    ax.add_patch(Circle((dx, baseline + 1.36 * xh * pt), 0.20 * xh * pt,
                        facecolor=color_dot, edgecolor="none", zorder=zorder + 1))
    return t


def hexagon(ax, cx, cy, R, zorder=1):
    ax.add_patch(Polygon(hex_pts(cx, cy, R), closed=True, facecolor=BLACK,
                         edgecolor=(1, 1, 1, 0.55), lw=0.0115 * R * ppu(ax),
                         joinstyle="miter", zorder=zorder))


def split_ring(ax, cx, cy, r, lw_pt, c_left, c_right, zorder=5):
    """One rounded hexagon ring, split vertically: left half c_left, right c_right."""
    path = rounded_poly_path(hex_pts(cx, cy, r), 0.09 * r)
    big = 2 * r
    for x0, c in ((cx - big, c_left), (cx, c_right)):
        clip = MPath([(x0, cy - big), (x0 + big, cy - big),
                      (x0 + big, cy + big), (x0, cy + big), (x0, cy - big)])
        p = PathPatch(path, facecolor="none", edgecolor=c, lw=lw_pt,
                      joinstyle="round", capstyle="round", zorder=zorder)
        p.set_clip_path(clip, ax.transData)
        ax.add_patch(p)


def interlocked_rings(ax, cx, cy, r, dx, lw_pt, cL, cR, bg=BLACK, zorder=5):
    """Two pointy-top hexagon rings linked like chain links.

    Left ring over at the top crossing, right ring over at the bottom
    crossing. cL / cR are (left_half, right_half) colour pairs.
    """
    split_ring(ax, cx - dx, cy, r, lw_pt, cL[0], cL[1], zorder=zorder)
    split_ring(ax, cx + dx, cy, r, lw_pt, cR[0], cR[1], zorder=zorder)
    t_c = dx / (0.866 * r)
    lw_data = lw_pt / ppu(ax)
    dt = 1.25 * lw_data / r
    # top crossing: left ring over right ring; sits on left ring's right half
    V0 = np.array([cx - dx, cy + r]); V1 = np.array([cx - dx + 0.866 * r, cy + 0.5 * r])
    a, b = V0 + (t_c - dt) * (V1 - V0), V0 + (t_c + dt) * (V1 - V0)
    ax.plot([a[0], b[0]], [a[1], b[1]], color=bg, lw=lw_pt * 2.2, solid_capstyle="butt",
            zorder=zorder + 0.1)
    ax.plot([a[0], b[0]], [a[1], b[1]], color=cL[1], lw=lw_pt, solid_capstyle="butt",
            zorder=zorder + 0.2)
    # bottom crossing: right ring over left ring; sits on right ring's left half
    V0 = np.array([cx + dx, cy - r]); V1 = np.array([cx + dx - 0.866 * r, cy - 0.5 * r])
    a, b = V0 + (t_c - dt) * (V1 - V0), V0 + (t_c + dt) * (V1 - V0)
    ax.plot([a[0], b[0]], [a[1], b[1]], color=bg, lw=lw_pt * 2.2, solid_capstyle="butt",
            zorder=zorder + 0.1)
    ax.plot([a[0], b[0]], [a[1], b[1]], color=cR[0], lw=lw_pt, solid_capstyle="butt",
            zorder=zorder + 0.2)


def motif(ax, cx, cy, s, pal=PAL, lw_scale=1.0):
    """Left ring Python (blue | yellow), right ring R (grey | blue)."""
    r = 0.20 * s
    dx = 0.10 * s
    lw_pt = 0.029 * s * lw_scale * ppu(ax)
    cL = (pal["pyblue"], pal["pyyellow"])
    cR = (pal["rgrey"], pal["rblue"])
    interlocked_rings(ax, cx, cy, r, dx, lw_pt, cL, cR)


def sticker(ax, cx, cy, R, pal=PAL, gap=0.20, em=1.20, ws=1.12):
    """Emblem + wordmark as one group: tight gap, group centred on (cx, cy)."""
    hexagon(ax, cx, cy, R)
    r = 0.20 * em * R
    size = ws * R * ppu(ax) / 3.7125
    pt = 1.0 / ppu(ax)
    tp = TextPath((0, 0), WORD, size=size, prop=PROP).get_extents()
    word_h = tp.height * pt
    H = 2 * r + gap * R + word_h
    y_e = cy + H / 2 - r
    baseline = cy + H / 2 - 2 * r - gap * R - tp.ymax * pt
    motif(ax, cx, y_e, em * R, pal)
    wordmark(ax, cx, baseline, size, WHITE, pal["aqua"])


def canvas(w, h, xlim, ylim, bg=None):
    fig = plt.figure(figsize=(w, h), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_aspect("equal"); ax.axis("off")
    if bg:
        fig.patch.set_facecolor(bg); ax.set_facecolor(bg)
    else:
        fig.patch.set_alpha(0.0); ax.set_facecolor("none")
    return fig, ax


def save(fig, name, transparent=True):
    fig.savefig(HERE / f"{name}.png", dpi=300, transparent=transparent)
    fig.savefig(HERE / f"{name}.svg", transparent=transparent)
    plt.close(fig)


def hex_sticker(name="sctidy_hex"):
    fig, ax = canvas(4.2, 4.2, (-1.12, 1.12), (-1.12, 1.12))
    sticker(ax, 0, 0, 1.0)
    save(fig, name)


def mark(name="sctidy_mark", em=1.5):
    R = 0.5
    pad = 0.06
    half = R + pad
    fig, ax = canvas(2 * half, 2 * half, (-half, half), (-half, half))
    hexagon(ax, 0, 0, R)
    motif(ax, 0, 0, em * R)
    save(fig, name)


def mark_small(name="sctidy_mark_small", em=1.55, lw_scale=1.35):
    """Simplified mark for small sizes (favicon): thicker rings, no rim line."""
    R = 0.5
    pad = 0.06
    half = R + pad
    fig, ax = canvas(2 * half, 2 * half, (-half, half), (-half, half))
    ax.add_patch(Polygon(hex_pts(0, 0, R), closed=True, facecolor=BLACK,
                         edgecolor="none", zorder=1))
    motif(ax, 0, 0, em * R, lw_scale=lw_scale)
    save(fig, name)


def horizontal(name="sctidy_horizontal", dark=False, bg=None):
    fig, ax = canvas(6.4, 1.9, (-0.05, 3.15), (-0.475, 0.475), bg=bg)
    R = 0.44
    cx = 0.06 + R * 0.866
    hexagon(ax, cx, 0, R)
    motif(ax, cx, 0, 1.5 * R)
    size = 0.40 * ppu(ax) / 0.72
    xh, ch = _metrics(size)
    baseline = -ch * 0.5 / ppu(ax)
    wordmark(ax, cx + R * 0.866 + 0.22, baseline, size,
             WHITE if dark else WORD_DARK, PAL["aqua"], ha="left")
    save(fig, name)


def wordmark_only(name="sctidy_wordmark", color=WORD_DARK):
    fig, ax = canvas(6.4, 1.9, (-0.05, 3.15), (-0.475, 0.475))
    size = 0.40 * ppu(ax) / 0.72
    xh, ch = _metrics(size)
    baseline = -ch * 0.5 / ppu(ax)
    wordmark(ax, 0.05, baseline, size, color, PAL["aqua"], ha="left")
    save(fig, name)


def favicons():
    from PIL import Image
    im = Image.open(HERE / "sctidy_mark_small.png").convert("RGBA")
    for px in (32, 64, 128, 256, 512):
        im.resize((px, px), Image.LANCZOS).save(HERE / f"sctidy_favicon_{px}.png")


def preview_sheet():
    from PIL import Image
    fig = plt.figure(figsize=(11, 7.6), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    def show(im, rect, title=None, bg="#FFFFFF"):
        c = Image.new("RGBA", im.size, bg); c.alpha_composite(im)
        ax = fig.add_axes(rect); ax.axis("off"); ax.imshow(c)
        if title:
            ax.set_title(title, fontsize=8, color="#666", pad=4)

    def load(n):
        return Image.open(HERE / f"{n}.png").convert("RGBA")

    show(load("sctidy_hex"), [0.02, 0.42, 0.34, 0.50], "hex sticker")
    show(load("sctidy_wordmark"), [0.02, 0.04, 0.34, 0.11], "wordmark")
    show(load("sctidy_horizontal_dark"), [0.40, 0.67, 0.57, 0.246],
         "horizontal (dark)", bg=DARK_BG)
    show(load("sctidy_horizontal"), [0.40, 0.39, 0.57, 0.246], "horizontal (light)")
    show(load("sctidy_mark"), [0.40, 0.02, 0.24, 0.33], "mark")
    ms = load("sctidy_mark_small")
    show(ms.resize((128, 128), Image.LANCZOS), [0.68, 0.10, 0.10, 0.145], "128 px")
    show(ms.resize((64, 64), Image.LANCZOS), [0.80, 0.13, 0.06, 0.087], "64 px")
    fig.savefig(HERE / "preview_sheet.png", facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    hex_sticker()
    mark()
    mark_small()
    horizontal()
    horizontal(name="sctidy_horizontal_dark", dark=True)
    wordmark_only()
    favicons()
    preview_sheet()
    print("done")
