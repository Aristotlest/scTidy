"""Figure 4: speed-up, memory and agreement of the PBMC3k route on nested subsets of the 1.3 million-cell mouse brain data.

usage: python -I -B fig4_scaling.py SCALING_RESULTS_DIR OUT_PREFIX SCTIDY_VERSION [--dpi N] [--formats pdf,png,tif]
SCALING_RESULTS_DIR: results/ of a scaling rerun (scaling_table.csv, stage_seconds.csv, seed_baseline_n*.csv,
leiden_sctidy.csv); for release 0.6.1 this is docs/benchmark_results/v0.6.1/scaling. --dpi sets the PNG/TIFF
resolution (default 600, the manuscript figure); tif requires png. scTidy runs the workflow 'seurat_default' (Louvain) against R; the extra igraph Leiden clustering of
the default workflow 'sctidy' is timed separately on the same graph (leiden_sctidy.csv) and shown as the last row of D,
relative to scTidy's own Louvain. Speed is shown as the ratio of R to scTidy compute time (fold); no absolute times.
Single-threaded on both sides; one seed per size, plus a second seed of each side at 10k, 100k and 200k cells.
"""
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42  # embed TrueType (editable text) in the PDF
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

RES = [round(0.1 * i, 1) for i in range(1, 10)]
R_VERSION = 'R 4.6.2, Seurat 6.0.1'

sys.path.insert(0, str(Path(__file__).resolve().parent))
from palette import INK, INK2, GRID, SCTIDY as PY, R, frame  # noqa: E402  (shared with Figs. 1-3, 5)
FS = 8.0   # smallest text at final size (>= 8 pt); ticks, labels, legends, annotations
FL = 10.0  # panel letters
STAGES = [('read', 'Read'), ('doublets_pctmt', 'scDblFinder + QC'), ('normalize', 'LogNormalize'), ('hvg', 'Variable features'),
          ('scale', 'ScaleData'), ('pca', 'PCA'), ('snn', 'SNN graph'), ('louvain', 'Louvain (9 resolutions)'),
          ('umap', 'UMAP'), ('markers', 'FindAllMarkers')]


def rows(p):
    out = list(csv.DictReader(open(p)))
    for r in out:  # the evidence tables spell the scTidy route 'ScTidy' (0.5.0) or 'scTidy' (0.6.x)
        if r.get('route') == 'ScTidy':
            r['route'] = 'scTidy'
    return out


def style(a):
    frame(a, labelsize=FS)


def tag(a, s, dx=40):
    """Uppercase bold panel letter above the top-left corner of the axes, dx points left of the y axis."""
    a.annotate(s, xy=(0, 1), xycoords='axes fraction', xytext=(-dx, 6), textcoords='offset points', fontsize=FL,
               fontweight='bold', color=INK, ha='left', va='bottom')


def cells_axis(a):
    a.set_xscale('log')
    a.set_xticks([1e4, 2.5e4, 5e4, 1e5, 2e5]); a.set_xticklabels(['10', '25', '50', '100', '200'])
    a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_xlabel('Cells in subset (thousands)', fontsize=FS, color=INK)


def fold(q):
    """Speed label for an R/scTidy time ratio q (>1: scTidy faster)."""
    k = q if q >= 1 else 1 / q
    return f"{k:.0f}× {'faster' if q >= 1 else 'slower'}" if k >= 10 else f"{k:.1f}× {'faster' if q >= 1 else 'slower'}"


def main(d, out, version, dpi=600, formats=('pdf', 'png', 'tif')):
    d = Path(d)
    tab = rows(d / 'scaling_table.csv')
    st = rows(d / 'stage_seconds.csv')
    sizes = sorted({int(r['cells_subset']) for r in tab})
    get = lambda route, col: np.array([float(next(r[col] for r in tab if r['route'] == route and int(r['cells_subset']) == n))
                                       for n in sizes])
    n = np.array(sizes, float)
    W, H = 170/25.4, 6.0  # 170 mm wide, 152 mm high
    fig = plt.figure(figsize=(W, H))
    iy = lambda inch: 1 - inch / H  # figure fraction from inches below the top edge
    gs = fig.add_gridspec(2, 3, left=0.09, right=0.985, top=iy(0.55), bottom=iy(5.5), hspace=0.5, wspace=0.5)

    # shared key: the two implementations and their versions
    fig.legend(handles=[Line2D([], [], marker='s', ls='', ms=4.0, color=R, label=R_VERSION),
                        Line2D([], [], marker='o', ls='', ms=4.0, color=PY, label=f'scTidy {version}')],
               loc='upper center', bbox_to_anchor=(0.5, 1 - 0.04 / H), ncol=2, frameon=False, fontsize=FS,
               handletextpad=0.3, columnspacing=2.0)

    # a: whole-workflow speed-up over R
    a = fig.add_subplot(gs[0, 0])
    sp = get('R', 'total_compute_s') / get('scTidy', 'total_compute_s')
    a.axhline(1, color=INK2, lw=0.8, ls='--', zorder=0)
    a.plot(n, sp, 'o-', color=PY, ms=3.6, lw=1.2, zorder=3)
    for k, (x, y) in enumerate(zip(n, sp)):  # alternate above-left / below-right: both sides of a rising line are free
        up = k % 2 == 0
        a.annotate(f'{y:.1f}×', (x, y), xytext=(-2, 4) if up else (3, -4), textcoords='offset points',
                   ha='right' if up else 'left', va='bottom' if up else 'top', fontsize=FS, color=INK)
    cells_axis(a); a.set_xlim(4.4e3, 2.9e5)
    a.set_ylim(0.8, max(2.0, sp.max() * 1.25))
    a.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.2))
    a.set_ylabel('Speed-up over R (fold)', fontsize=FS, color=INK)
    a.text(0.97, 0.05, 'R = 1', transform=a.transAxes, ha='right', va='bottom', fontsize=FS, color=INK2)
    style(a); tag(a, 'A')

    # b: peak memory
    a = fig.add_subplot(gs[0, 1])
    for route, c, mk in (('R', R, 's'), ('scTidy', PY, 'o')):
        m = get(route, 'peak_rss_gib_external')
        a.plot(n, m, mk + '-', color=c, ms=3.6, lw=1.2)
        a.text(n[-1] * 1.17, m[-1], f'{m[-1]:.0f}', fontsize=FS, color=c, va='center')
    a.set_yscale('log'); cells_axis(a); a.set_xlim(8e3, 3.3e5)
    a.set_yticks([2, 5, 10, 20, 40]); a.set_yticklabels(['2', '5', '10', '20', '40'])
    a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_ylabel('Peak memory (GiB)', fontsize=FS, color=INK)
    style(a); tag(a, 'B')

    # c, e: agreement with R against the R seed-to-seed baseline
    base = {}
    for f in sorted(d.glob('seed_baseline_n*.csv')):
        for r in rows(f):
            base.setdefault(int(r['cells_subset']), {})[r['comparison']] = r
    bs = sorted(base)
    for col, ylab, letter, pos in [('ari_res0.5', 'ARI, resolutions 0.1–0.9', 'C', gs[0, 2]),
                                   ('cell_set_jaccard', 'Retained-cell Jaccard', 'E', gs[1, 2])]:
        a = fig.add_subplot(pos)
        for j, m in enumerate(bs):
            b = base[m]
            if col == 'ari_res0.5':  # all nine resolutions: median (marker) and range (line); per resolution in Fig. S2
                cols = [f'ari_res{r}' for r in RES]
                rr = [float(b['R1_vs_R2'][c]) for c in cols]
                pr = [float(b[k][c]) for k in ('R1_vs_Py1', 'R2_vs_Py2') for c in cols]
                for x0, v, c, mk, ms in ((j - 0.14, rr, R, 's', 4.0), (j + 0.14, pr, PY, 'o', 3.8)):
                    a.plot([x0, x0], [min(v), max(v)], color=c, lw=1.0, alpha=0.55, solid_capstyle='butt', zorder=1)
                    a.plot([x0], [np.median(v)], mk, ms=ms, color=c, zorder=3)
                continue
            rr = float(b['R1_vs_R2'][col]); pr = [float(b['R1_vs_Py1'][col]), float(b['R2_vs_Py2'][col])]
            a.plot([j - 0.12], [rr], 's', ms=4.0, color=R)
            a.plot([j + 0.12] * 2, pr, 'o', ms=3.6, color=PY)
        a.set_xticks(range(len(bs))); a.set_xticklabels([f'{m // 1000}k' for m in bs]); a.set_xlim(-0.6, len(bs) - 0.4)
        a.set_xlabel('Cells in subset (categorical)', fontsize=FS, color=INK)
        a.set_ylabel(ylab, fontsize=FS, color=INK)
        if col == 'ari_res0.5':
            a.set_ylim(0.3, 1.0); a.set_yticks([0.4, 0.6, 0.8, 1.0])
            a.plot([], [], 's', ms=4.0, color=R, label='R vs R (2 seeds):\nmedian, range')
            a.plot([], [], 'o', ms=3.8, color=PY, label='scTidy vs R\n(same seed)')
        else:
            a.set_ylim(0.96, 0.99); a.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.01))
            a.plot([], [], 's', ms=4.0, color=R, label='R vs R (2 seeds)')
            a.plot([], [], 'o', ms=3.6, color=PY, label='scTidy vs R\n(same seed)')
        a.legend(frameon=False, fontsize=FS, loc='lower left', handletextpad=0.2, borderaxespad=0.2)  # empty lower band
        style(a); tag(a, letter)

    # d: per-stage speed-up at the largest size
    p0 = gs[1, 0].get_position(fig)
    a = fig.add_axes([1.56 / W, p0.y0, 2.2 / W, p0.height])  # stage names on the left, fold labels on the right; fixed inches keep the tick labels inside the 170 mm page
    top = sizes[-1]
    sec = {(r['route'], r['stage']): float(r['seconds']) for r in st if int(r['cells_subset']) == top}
    assert {s for _, s in sec} == {s for s, _ in STAGES}
    for i, (s, lab) in enumerate(STAGES):
        q = sec[('R', s)] / sec[('scTidy', s)]   # >1: scTidy faster
        a.plot([1, q], [i, i], color=GRID, lw=2.2, solid_capstyle='round', zorder=0)
        a.plot([q], [i], 'o', ms=4.0, color=PY, zorder=3)
        a.text(1.03, i, fold(q), transform=a.get_yaxis_transform(), fontsize=FS,
               color=INK if q >= 1 else INK2, va='center', ha='left')
    a.text(1.03, -1.05, 'scTidy', transform=a.get_yaxis_transform(), fontsize=FS, color=INK, va='center', ha='left',
           fontweight='bold')
    # last row: igraph Leiden of the default workflow 'sctidy' against scTidy's Louvain (timed outside total_compute)
    lt = [r for r in rows(d / 'leiden_sctidy.csv') if int(r['cells_subset']) == top and r['run'] == 'py']
    assert len(lt) == 1
    i = len(STAGES)
    q = sec[('scTidy', 'louvain')] / float(lt[0]['leiden_s'])
    a.axhline(i - 0.5, color=GRID, lw=0.6, zorder=0)
    a.plot([q], [i], 'o', ms=4.0, color=PY, mfc='white', mew=1.0, zorder=3)
    a.text(1.03, i, f'{q:.1f}× vs Louvain', transform=a.get_yaxis_transform(), fontsize=FS, color=INK2,
           va='center', ha='left')
    a.set_yticks(range(len(STAGES) + 1))
    a.set_yticklabels([lab for _, lab in STAGES] + ['Leiden, default workflow'], fontsize=FS)
    a.set_ylim(len(STAGES) + 0.6, -0.6); a.tick_params(axis='y', length=0)
    a.set_xscale('log'); a.set_xlim(0.4, 60)
    a.set_xticks([0.5, 1, 2, 5, 10, 20, 50]); a.set_xticklabels(['0.5', '1', '2', '5', '10', '20', '50'])
    a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_xlabel(f'Speed-up over R at {top // 1000}k cells (fold)', fontsize=FS, color=INK)
    for x in (2, 5, 10, 20, 50):
        a.axvline(x, color=GRID, lw=0.5, zorder=0)
    a.axvline(1, color=INK2, lw=0.8, ls='--', zorder=0)
    style(a); tag(a, 'D', dx=108)

    for ext in ('pdf', 'png'):  # PDF vector + PNG at dpi (600 dpi at 170 mm width for the manuscript)
        if ext in formats:
            fig.savefig(f'{out}.{ext}', dpi=dpi if ext == 'png' else None)
    if 'tif' in formats:
        from PIL import Image  # TIFF for submission: RGB on white, LZW
        img = Image.open(f'{out}.png').convert('RGBA')
        tif = Image.new('RGB', img.size, 'white'); tif.paste(img, mask=img.getchannel('A'))
        tif.save(f'{out}.tif', dpi=(dpi, dpi), compression='tiff_lzw')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument('results_dir'); ap.add_argument('out_prefix'); ap.add_argument('sctidy_version')
    ap.add_argument('--dpi', type=int, default=600)
    ap.add_argument('--formats', default='pdf,png,tif')
    o = ap.parse_args()
    main(o.results_dir, o.out_prefix, o.sctidy_version, o.dpi, tuple(o.formats.split(',')))
