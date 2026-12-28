"""Method-level four-panel workflow flowchart for the reference workflow.

Draws a generic flowchart (reference harmonisation and timepoints, reference annotation
levels 1 -> 2 -> 3, maturity estimation and reference similarity); the wording does not
refer to a particular query dataset or sample set. The ggplot is returned undrawn unless
``show=True``, and written only when ``save`` is given.
"""
from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Real
import textwrap

from sctidy.core._threads import single_threaded

__all__ = ['plot_reference_workflow_flowchart']

COLORS = {
    "time": dict(fc="#fdf0e3", ec="#c9772a", tc="#7a4415"),
    "ref": dict(fc="#e8f1fb", ec="#2f6fb0", tc="#1b4a7a"),
    "annot": dict(fc="#eaf5ea", ec="#3f8f4f", tc="#22562e"),
    "mat": dict(fc="#e8f6f7", ec="#2f8c96", tc="#16545b"),
    "sim": dict(fc="#eef0fa", ec="#5b61b0", tc="#2f3480"),
}
INK = "#1c1c1c"
ARROW = "#404040"

PANELS = [
    dict(
        num="1",
        title="Reference harmonisation and timepoints",
        subtitle="from public datasets to donor × cell-type pseudobulk with age in PF days",
        color="time",
        boxes=[
            ("Public fetal kidney single-cell datasets",
             "Author cell labels and author-stated ages; raw or normalised count matrices; "
             "sources such as droplet, plate and microwell single-cell or single-nucleus RNA-seq."),
            ("Per-dataset processing and normalisation (scTidy default workflow)",
             "Each dataset on its own: QC and scDblFinder doublets → LogNormalize (within that dataset) "
             "→ highly variable genes → scaling (regress %MT) → PCA → Harmony across libraries in that "
             "dataset → clustering. No cross-dataset normalisation or expression batch correction."),
            ("Harmonise time to post-fertilisation (PF) days",
             "Gestational age → GA − 14 days; Carnegie stage midpoints; dataset-specific author rules; "
             "restore raw counts where only normalised values are published. Each donor gets one numeric age."),
            ("Reference pseudobulk: raw counts, per-dataset log1p(CPM)",
             "Sum raw counts per donor × cell type (genes measured in all datasets). Normalised per "
             "dataset × cell type at comparison: log1p(CPM) on its own library → equal-weight mean across "
             "datasets = consensus profile. Units ≥ 20 cells form the reference; dataset is the batch in validation."),
        ],
    ),
    dict(
        num="2",
        title="Reference annotation: level 1 → level 2 → level 3",
        subtitle="hierarchical labels from author labels, marker trees and published state markers",
        color="annot",
        boxes=[
            ("Level 1 — compartment",
             "Four compartments: nephric, stroma, endothelium, blood. Author labels harmonised to "
             "compartments; label transfer (MetaNeighbor) to datasets without labels, validated "
             "leave-one-dataset-out; clusters gated by compartment markers."),
            ("Level 2 — fine type inside each compartment",
             "scTidy default integration and clustering per compartment; classic marker sets scored per "
             "dataset; cluster label = best leaf passing the marker margin; neighbour-smoothed cell "
             "refinement kept only where its markers replicate in the cells' own counts."),
            ("Level 2 — gate, confidence and roll-up",
             "A label needs ≥ 2 datasets with ≥ 20 cells; clusters without compartment markers stay "
             "unassigned. Confidence from marker replication and author-label agreement. Level 1 = roll-up of level 2."),
            ("Level 3 — author-named sub-states",
             "Published state markers and author differential expression (e.g. podocyte precursor vs "
             "mature, adult podocyte states) → directional gene sets scored per cell with UCell; used "
             "for annotation only, not as maturity-model variables."),
        ],
    ),
    dict(
        num="3",
        title="Maturity estimation: query vs reference comparison",
        subtitle="scTidy estimate_maturity — per-cell-type age clock on PF-day age",
        color="mat",
        boxes=[
            ("Reference: donor × cell-type pseudobulk with PF-day age",
             "Each unit is normalised to log1p(CPM) on its own library size over genes passing an "
             "expression filter; one age clock is fitted per reference cell type from the donor × "
             "cell-type units of that type across all reference datasets."),
            ("Age clock: elastic net on genes",
             "Elastic-net regression (l1_ratio 0.5) of PF-day age on genes; genes standardised; penalty "
             "chosen by cross-validation over reference datasets; non-zero weights define 'late' (+) and "
             "'early' (−) signatures."),
            ("Query: sample × cell-type pseudobulk",
             "Query cell types mapped to reference types; cells of a sample × mapped cell type are pooled "
             "into one pseudobulk and normalised to log1p(CPM) on its own library (query and reference "
             "units separately); units below minimum cells or coverage are dropped."),
            ("Scoring: maturity index and predicted age",
             "UCell score of each signature on gene ranks, z-scored against matched random gene sets → "
             "index = z(late) − z(early) → clock prediction in PF days with a 90% conformal interval "
             "from held-out errors."),
            ("Validation: leave-one-dataset-out comparison",
             "Clock fitted on n − 1 datasets predicts the held-out dataset; MAE compared with the "
             "baseline (training mean age) → supported / weak / not estimable. Whole-sample age pools "
             "the mapped cell types."),
        ],
    ),
    dict(
        num="4",
        title="Reference similarity: query vs reference comparison",
        subtitle="scTidy reference similarity — Spearman correlation on a reference-defined gene set",
        color="sim",
        boxes=[
            ("Gene set: shared, non-technical, variable genes",
             "Intersect query and reference genes → drop technical genes (mitochondrial MT-, ribosomal "
             "RP[SL], sex-linked, haemoglobin) → keep the top 2,000 genes by variance across reference "
             "consensus profiles."),
            ("Reference consensus profile per cell type",
             "Each dataset × cell-type pseudobulk is normalised to log1p(CPM) on its own library → "
             "equal-weight mean over datasets → one consensus expression profile per reference cell "
             "type on the 2,000 similarity genes."),
            ("Query profile",
             "Pooled pseudobulk per query cell type (optionally per sample × cell type), log1p(CPM) on "
             "its own library, restricted to the same 2,000 similarity genes."),
            ("Compare: Spearman correlation",
             "Spearman correlation over the 2,000 genes between every query profile and every reference "
             "consensus profile → query cell type × reference cell type similarity matrix."),
            ("Annotation",
             "Top-1 reference type is the similarity call; margin to top-2, number of supporting "
             "datasets, sample agreement and clock confidence grade the call. The heatmap shows the "
             "full similarity matrix."),
        ],
    ),
]

FOOTER = (
    "Both algorithms compare query pseudobulk profiles with reference cell-type profiles on the same normalised scale:\n"
    "log1p(CPM) per profile, each profile normalised on its own library (no joint scaling across datasets); "
    "similarity names the closest reference type; maturity fits an age clock (PF days) to that reference type."
)

def _wrap(text, chars):
    return textwrap.wrap(text, max(10, chars))


def _box_lines(title, body, w_pt, fs, tfs):
    inner = w_pt - 16.0
    tl = _wrap(title, int(inner / (tfs * 0.57)))
    bl = _wrap(body, int(inner / (fs * 0.53)))
    return tl, bl


def _box_need(title, body, w_pt, fs, tfs):
    tl, bl = _box_lines(title, body, w_pt, fs, tfs)
    return 5.0 + len(tl) * tfs * 1.28 + 1.5 + len(bl) * fs * 1.32 + 5.0, tl, bl


def _draw_box(ax, x, y, w, h, title, body, st, fs, tfs, pt_w, pt_h, aspect):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.008",
            linewidth=1.3, edgecolor=st["ec"], facecolor=st["fc"],
            mutation_aspect=aspect, zorder=1,
        )
    )
    tl, bl = _box_lines(title, body, w * pt_w, fs, tfs)
    y_pt = (y + h) * pt_h - 5.0
    for line in tl:
        ax.text(x + 8.0 / pt_w, y_pt / pt_h, line, ha="left", va="top",
                fontsize=tfs, fontweight="bold", color=st["tc"], zorder=3)
        y_pt -= tfs * 1.28
    y_pt -= 1.5
    for line in bl:
        ax.text(x + 8.0 / pt_w, y_pt / pt_h, line, ha="left", va="top",
                fontsize=fs, color=INK, zorder=3)
        y_pt -= fs * 1.32


def _arrow(ax, x, y_top, y_bot):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(
        (x, y_top), (x, y_bot), arrowstyle="-|>", mutation_scale=13,
        linewidth=1.4, color=ARROW, shrinkA=0, shrinkB=0, zorder=2,
    ))


def _draw_panel(ax, x0, y0, w, h, panel, fs, tfs, pt_w, pt_h, aspect):
    from matplotlib.patches import Circle
    st = COLORS[panel["color"]]
    badge_r = 0.0105
    cx, cy = x0 + 0.012, y0 + h - 0.024
    ax.add_patch(Circle((cx, cy), badge_r, transform=ax.transData,
                        facecolor=st["ec"], edgecolor="none", zorder=3))
    ax.text(cx, cy - 0.001, panel["num"], ha="center", va="center", fontsize=12.5,
            fontweight="bold", color="white", zorder=4)
    ax.text(x0 + 0.030, y0 + h - 0.012, panel["title"], ha="left", va="top",
            fontsize=13.2, fontweight="bold", color=st["tc"], zorder=3)
    ax.text(x0 + 0.030, y0 + h - 0.038, panel["subtitle"], ha="left", va="top",
            fontsize=9.3, style="italic", color="#555555", zorder=3)

    title_h = 40.0
    top_pt = (y0 + h) * pt_h - title_h
    bot_pt = y0 * pt_h
    avail = top_pt - bot_pt

    bx = x0 + 0.006
    bw = w - 0.012
    bw_pt = bw * pt_w
    boxes = panel["boxes"]
    n = len(boxes)

    gap = 16.0
    cur_fs, cur_tfs = fs, tfs
    while True:
        needs = [_box_need(t, b, bw_pt, cur_fs, cur_tfs) for t, b in boxes]
        total = sum(nn[0] for nn in needs) + gap * (n - 1)
        if total <= avail or cur_fs <= 7.0:
            break
        cur_fs -= 0.2
        cur_tfs = cur_fs + 1.0
    if total < avail:
        extra = (avail - total) / n
        heights = [nn[0] + extra for nn in needs]
        gap = 16.0
        leftover = avail - sum(heights) - gap * (n - 1)
        if leftover > 0:
            heights = [hh + leftover / n for hh in heights]
    else:
        heights = [nn[0] for nn in needs]
        gap = max(6.0, (avail - sum(heights)) / max(n - 1, 1))
        if sum(heights) + gap * (n - 1) > avail:
            heights = [hh * avail / (sum(heights) + gap * (n - 1)) for hh in heights]

    y_pt = top_pt
    for i, ((title, body), hh) in enumerate(zip(boxes, heights)):
        y = (y_pt - hh) / pt_h
        _draw_box(ax, bx, y, bw, hh / pt_h, title, body, st, cur_fs, cur_tfs,
                  pt_w, pt_h, aspect)
        y_pt -= hh
        if i < n - 1:
            _arrow(ax, bx + bw / 2.0, (y_pt - 1.5) / pt_h, (y_pt - gap + 1.5) / pt_h)
            y_pt -= gap


def _positive_finite(name, value):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not isfinite(float(value)) or value <= 0):
        raise ValueError(f'{name} must be a positive finite number')
    return float(value)


def _validated_panels(panels):
    if panels is None:
        return [dict(panel, boxes=[tuple(box) for box in panel['boxes']])
                for panel in PANELS]
    if isinstance(panels, (str, bytes)) or not isinstance(panels, Sequence):
        raise ValueError('panels must be a sequence of panel mappings')
    if len(panels) not in (2, 4, 6):
        raise ValueError('panels must contain 2, 4 or 6 panels')
    names = ('time', 'ref', 'annot', 'mat', 'sim')
    validated = []
    for i, panel in enumerate(panels):
        if not isinstance(panel, Mapping):
            raise ValueError(f'panels[{i}] must be a mapping')
        entry = {}
        for key in ('num', 'title', 'subtitle'):
            if key not in panel or not isinstance(panel[key], str):
                raise ValueError(f'panels[{i}] needs a {key!r} string')
            entry[key] = panel[key]
        if 'boxes' not in panel:
            raise ValueError(f'panels[{i}] needs a \'boxes\' sequence')
        boxes = panel['boxes']
        if isinstance(boxes, (str, bytes)) or not isinstance(boxes, Sequence) or not len(boxes):
            raise ValueError(f'panels[{i}][\'boxes\'] must be a nonempty sequence')
        clean_boxes = []
        for box in boxes:
            if (isinstance(box, (str, bytes)) or not isinstance(box, Sequence)
                    or len(box) != 2 or not all(isinstance(part, str) for part in box)):
                raise ValueError(f'panels[{i}][\'boxes\'] items must be (title, body) strings')
            clean_boxes.append((box[0], box[1]))
        entry['boxes'] = clean_boxes
        color = panel.get('color', names[i % len(names)])
        if not isinstance(color, str) or color not in COLORS:
            raise ValueError(f'panels[{i}] has an unknown color: {color!r}')
        entry['color'] = color
        validated.append(entry)
    return validated


def _draw_flowchart(ax, figsize, *, panels, footer, font_size, title_font_size):
    """Lay out all panels for a figure of ``figsize`` inches; ``ax`` fills the figure."""
    pt_w, pt_h = figsize[0] * 72.0, figsize[1] * 72.0
    aspect = figsize[0] / figsize[1]
    rows = len(panels) // 2
    margin_x, col_gap, top, footer_h, row_gap = 0.014, 0.026, 0.985, 0.044, 0.022
    w = (1 - 2 * margin_x - col_gap) / 2
    h = (top - footer_h - row_gap * (rows - 1)) / rows
    for index, panel in enumerate(panels):
        r, c = divmod(index, 2)
        x0 = margin_x + c * (w + col_gap)
        y0 = top - (r + 1) * h - r * row_gap
        _draw_panel(ax, x0, y0, w, h, panel, font_size, title_font_size, pt_w, pt_h, aspect)
    if footer:
        ax.text(0.5, 0.006, footer, ha="center", va="bottom", fontsize=8.4,
                color="#444444", linespacing=1.35)


@single_threaded
def plot_reference_workflow_flowchart(*, panels=None, figsize=(16.0, 10.0), font_size=9.4,
                                      title_font_size=10.4, footer=None, show=True, save=None,
                                      dpi=300):
    """Generic four-panel method flowchart of the reference workflow.

    Panels describe the method at a general level: reference harmonisation and timepoints,
    reference annotation levels 1 -> 2 -> 3, maturity estimation, and reference similarity.
    No wording refers to a specific query dataset or sample set.

    Parameters
    ----------
    panels : default None
        Sequence of 2, 4 or 6 panel mappings to draw in a two-column layout, or ``None`` for the
        default four method panels. Each mapping needs string ``num``, ``title`` and ``subtitle``,
        a nonempty ``boxes`` sequence of ``(title, body)`` string pairs and an optional ``color``
        in ``time``/``ref``/``annot``/``mat``/``sim`` (default cycle ``time``, ``ref``, ``annot``,
        ``mat``, ``sim``); invalid input raises ``ValueError``. Never modified.
    figsize : default (16.0, 10.0)
        Positive finite ``(width, height)`` tuple in inches; all positions scale with it.
    font_size : default 9.4
        Positive finite base body font size; box text shrinks automatically so the content fits.
    title_font_size : default 10.4
        Positive finite base box-title font size.
    footer : default None
        Footer string drawn at the bottom; ``None`` draws the default footer, ``''`` draws none;
        other types raise ``ValueError``.
    show : default True
        Display once after optional export.
    save : default None
        Matplotlib image path (PDF, PNG, SVG); ``None`` skips export.
    dpi : default 300
        Positive finite export resolution in dots per inch.

    Returns
    -------
    plotnine ``ggplot`` that accepts ``+ theme(...)``. Rounded boxes and wrapped text have no
    plotnine geom, so one layer draws them with Matplotlib and re-wraps the text to the final
    ``figure_size``.

    Examples
    --------
    >>> from sctidy.plotting.flowchart import plot_reference_workflow_flowchart
    >>> fig = plot_reference_workflow_flowchart(show=False, save='flowchart.pdf')
    """
    panels = _validated_panels(panels)
    if footer is None:
        footer = FOOTER
    elif not isinstance(footer, str):
        raise ValueError('footer must be a string or None')
    font_size = _positive_finite('font_size', font_size)
    title_font_size = _positive_finite('title_font_size', title_font_size)

    from functools import partial

    import pandas as pd
    from plotnine import aes, coord_cartesian, ggplot, theme, theme_void

    from sctidy.plotting._patch_geoms import geom_sized_layout
    from sctidy.plotting._plotnine_compat import _plot_output_options
    finish = _plot_output_options(None, True, 'none', figsize, show, save, dpi,
                                  add_title=False, create_parents=True)
    painter = partial(_draw_flowchart, panels=panels, footer=footer, font_size=font_size,
                      title_font_size=title_font_size)
    plot = (ggplot(pd.DataFrame(dict(x=[0.0, 1.0], y=[0.0, 1.0])), aes('x', 'y'))
            + geom_sized_layout(painter=painter)
            + coord_cartesian(xlim=(0, 1), ylim=(0, 1), expand=False)
            + theme_void() + theme(figure_size=(16.0, 10.0), plot_margin=0))
    return finish(plot)
