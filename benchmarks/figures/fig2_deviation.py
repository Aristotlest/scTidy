"""Figure 2: per-module observed deviation from the R/Python reference as a fraction of the stated tolerance.

usage: python -I -B fig2_deviation.py ATTRIBUTED_TSV OUT_PREFIX [--dpi N] [--formats pdf,png]
ATTRIBUTED_TSV for release 0.6.1: docs/benchmark_results/v0.6.1/reference_deviation.tsv (harvest of the 0.6.1 full
suite). --dpi sets the PNG resolution (default 600, the manuscript figure).
History of the input:
Input (0.5.0, 2026-12-11): evidence/paper/fig2_v050_20261211/fig2_summary_attributed_v050.tsv (v2 harvest from the
0.5.0 full suite, same filter; rows mapped to their 0.3.3 labels through row_v033). Before:
evidence/paper/figure_checks/fig2_summary_attributed_v2.tsv (round 6: v2 harvest at tag v0.3.3 with call
sites, filtered to asserted reference comparisons in test files, attribute_fig2_v2.py; earlier:
fig2_summary_attributed_v033.tsv and fig2_summary_attributed.tsv). Rows with display == 'not_shown' (9) are listed
in the legend note.
Fraction of tolerance (harvest_plugin.py): for each assert_allclose / np.allclose call, max over elements of
|actual - desired| / (atol + rtol * |desired|); a module's points are the max and median of these per-call values.
PARTIAL (column `partial`): rows where part of the reference comparison is a plain assertion that the harvest does
not record; a section sign follows the label. (The round-5 double-dagger rows, whose points came from non-reference
checks, are no longer needed: such records are removed by the filter.)
"""
import csv, sys, math
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42  # embed TrueType (editable text) in the PDF
import matplotlib.pyplot as plt
import matplotlib.transforms, matplotlib.ticker
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from palette import INK, INK2, GRID, SCTIDY as DOT, SCTIDY_LIGHT, frame  # noqa: E402  (shared with Figs. 1, 3-5)

SHORT = {  # 0.3.3 row index (column row_v033 from 0.5.0 on) -> short label
    0: 'limma (bulk_limma)', 1: 'edgeR filterByExpr', 2: 'Vendored limma', 3: 'edgeR TMM / TMMwsp',
    4: 'DESeq2 poscounts size factors', 5: 'DESeq2 dispersion trend/prior', 6: 'DESeq2 Wald route',
    7: 'GSVA', 8: 'edgeR QL (pseudobulk, Milo)', 9: 'Milo DA (edgeR)', 10: 'Preranked GSEA (fgsea)',
    11: 'clusterProfiler GSEA', 12: 'qvalue, smooth.spline', 13: 'Over-representation', 14: 'Regulon GO/KEGG',
    15: 'FindAllMarkers (wilcox)', 16: 'FindAllMarkers t/LR, FindConservedMarkers', 17: 'scran scoreMarkers',
    18: 'HVG (vst)', 19: 'LogNormalize', 20: 'HVG split-layer consensus', 21: 'ScaleData', 22: 'Cell-cycle scoring',
    23: 'SNN graph + clustering', 24: 'Anchor label transfer', 25: 'SingleR', 26: 'UMAP (structural)',
    27: 'QC report', 28: 'split_by_ident', 29: 'hclust', 30: 'Plots (data layer)', 31: 'Script helpers',
    32: 'Seurat 6 sample-level', 33: 'NicheNet prior .rds reader', 34: 'UCell', 35: 'Vendored pyUCell', 36: 'emptyDrops cell calling',
    37: 'SoupX (clean-room)', 38: 'scDblFinder stages', 39: 'scDblFinder pipeline stages', 40: 'scDblFinder doublet sampling',
    42: 'Scrublet', 43: 'Harmony (harmonypy)', 44: 'Harmony R port', 45: 'Fuzzy c-means', 46: 'fastMNN + KMKNN',
    47: 'Seurat CCA/RPCA integration', 48: 'pySCENIC GRN/cisTarget/AUCell', 49: 'Regulon analysis', 50: 'AUCell thresholds',
    51: 'Elastic net (glmnet)', 54: 'CellPhoneDB', 55: 'CellChat core', 56: 'CellChat DB selection',
    57: 'BuildNicheAssay + kmeans', 58: 'NicheNet', 59: 'SCTransform (sctransform)', 60: 'glmGamPoi + nlminb',
    61: 'SCTransform facade', 62: 'RCTD', 63: 'Monocle 2', 64: 'Monocle 3', 65: 'DDRTree', 66: 'GAM (cs, REML)',
}
SECTION_SHORT = {'Bulk and enrichment': 'Bulk and enrichment',
                 'Single-cell preprocessing, clustering and markers': 'Preprocessing, clustering, markers',
                 'Scoring, ambient RNA, doublets and integration': 'Scoring, ambient RNA, doublets, integration',
                 'Regulons, communication and spatial': 'Regulons, communication, spatial',
                 'Trajectories and GAM': 'Trajectories and GAM'}
XMIN = 5e-15   # axis floor; all observed nonzero fractions lie above it (asserted); zeros go to the exact strip

# Rows added to VALIDATION.md after 0.3.3 (no row_v033), labelled by module.
NEW_SHORT = {'Scanpy ingest label transfer (`run_scanpy_label_transfer`)': 'Scanpy ingest label transfer',
             "Ambient RNA (vendored DecontX, `method='decontx'`)": 'DecontX (vendored)'}


def num(s):
    return None if s in ('', 'None', 'nan') else float(s)


def main(tsv, out, dpi=600, formats=('pdf', 'png')):
    rows = list(csv.DictReader(open(tsv), delimiter='\t'))
    items = []
    for i, r in enumerate(rows):
        if r['display'] == 'not_shown':
            continue
        mx, md = num(r['max_frac_tol']), num(r['median_frac_tol'])
        assert (r['display'] == 'point') == bool(mx), (i, r['display'], mx)
        part = r['partial'] == 'True'
        old = r.get('row_v033', str(i))
        short = SHORT[int(old)] if old not in ('', 'None') else NEW_SHORT[r['module']]
        items.append(dict(i=i, sec=r['section'], label=short + (' §' if part else ''),
                          mx=mx, md=md, disp=r['display']))
    assert len(items) == sum(r['display'] != 'not_shown' for r in rows), len(items)
    secs = list(dict.fromkeys(x['sec'] for x in items))
    # order: sections as in the table; within a section by max fraction (exact-only first)
    ordered = []
    for s in secs:
        g = [x for x in items if x['sec'] == s]
        g.sort(key=lambda x: -1 if not x['mx'] else x['mx'])
        ordered.append((s, g))
    n = sum(len(g) for _, g in ordered) + len(ordered)
    # Frontiers: 180 mm wide, <= 230 mm high, all text >= 8 pt at final size
    W, H, TOP, BOT = 7.09, 9.0, 0.56, 0.44   # inches
    FS = 8.0
    ROW = (H - TOP - BOT) / n
    fig = plt.figure(figsize=(W, H))
    b, h = BOT / H, ROW * n / H
    ax0 = fig.add_axes([0.395, b, 0.085, h])   # no-difference strip
    ax = fig.add_axes([0.49, b, 0.495, h])
    y = 0; ticks, labels, heads = [], [], []
    for s, g in ordered:
        heads.append((y, SECTION_SHORT[s])); y += 1
        for x in g:
            yy = y; ticks.append(yy); labels.append(x['label'])
            if x['disp'] == 'zero':             # every recorded difference is 0
                ax0.plot([0.5], [yy], marker='s', ms=4.0, color=INK2, ls='none')
            elif x['disp'] == 'exact_outcome':  # exact equality assertion, no numeric record
                ax0.plot([0.5], [yy], marker='s', ms=3.6, mfc='white', mec=INK2, mew=1.0, ls='none')
            else:
                md = x['md'] if x['md'] and x['md'] > 0 else None
                if md is not None:
                    ax.plot([md, x['mx']], [yy, yy], color=SCTIDY_LIGHT, lw=1.2, solid_capstyle='round', zorder=1)
                    ax.plot([md], [yy], marker='o', ms=3.4, mfc='white', mec=DOT, mew=1.0, ls='none', zorder=2)
                elif x['md'] == 0:   # median exactly 0: open triangle at the axis floor
                    ax.plot([XMIN * 1.5], [yy], marker='<', ms=3.6, mfc='white', mec=DOT, mew=0.9, ls='none',
                            zorder=2, clip_on=False)
                ax.plot([x['mx']], [yy], marker='o', ms=4.0, color=DOT, ls='none', zorder=3)
            y += 1
    assert min(v for x in items for v in (x['mx'], x['md']) if v) > XMIN
    assert all(not x['mx'] for x in items if x['disp'] != 'point')
    for a in (ax0, ax):
        a.set_ylim(y - 0.5, -0.5)
        frame(a)
        a.tick_params(axis='y', length=0)
        for yy in ticks:
            a.axhline(yy, color=GRID, lw=0.4, zorder=0)
    ax0.set_xlim(0, 1); ax0.set_xticks([0.5]); ax0.set_xticklabels(['no\ndifference'], fontsize=FS, color=INK2,
                                                         linespacing=1.0)
    ax0.set_yticks(ticks); ax0.set_yticklabels(labels, fontsize=FS, color=INK)
    ax0.tick_params(axis='y', pad=2.5)
    for yy, hd in heads:
        ax0.text(0.008, yy, hd, fontsize=FS, fontweight='bold', color=INK, va='center', ha='left',
                 transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, ax0.transData))
    ax.set_yticks([])
    ax.set_xscale('log'); ax.set_xlim(XMIN, 3.0)
    ax.axvline(1.0, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=1)
    xt = [10.0 ** k for k in range(-14, 1, 2)]
    # plain labels (no mathtext superscripts, which matplotlib draws at 70 % size)
    ax.set_xticks(xt); ax.set_xticklabels([f'1e{k}' for k in range(-14, 0, 2)] + ['1'], fontsize=FS)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.tick_params(axis='x', pad=2)
    ax.set_xlabel('|scTidy − reference| / (atol + rtol × |reference|)', fontsize=FS, color=INK, labelpad=2)
    hs = [ax.plot([], [], marker='o', ms=4.0, color=DOT, ls='none', label='largest fraction of tolerance')[0],
          ax.plot([], [], marker='o', ms=3.4, mfc='white', mec=DOT, mew=1.0, ls='none', label='median fraction of tolerance')[0],
          ax.plot([], [], marker='<', ms=3.6, mfc='white', mec=DOT, mew=0.9, ls='none', label='median 0 (axis floor)')[0],
          ax.plot([], [], color=INK, lw=0.9, ls=(0, (3, 2)), label='stated tolerance (= 1)')[0],
          ax.plot([], [], marker='s', ms=4.0, color=INK2, ls='none', label='all recorded differences 0')[0],
          ax.plot([], [], marker='s', ms=3.6, mfc='white', mec=INK2, mew=1.0, ls='none',
                  label='exact equality check (set, order or bitwise)')[0],
          ax.plot([], [], marker='$§$', ms=6.0, color=INK2, ls='none',
                  label='some reference checks not recorded')[0]]
    fig.legend(handles=hs, loc='center left', bbox_to_anchor=(0.0, 1 - 0.5 * TOP / H), ncol=3, frameon=False,
               fontsize=FS, handletextpad=0.35, columnspacing=1.2, handlelength=1.5, labelspacing=0.25,
               borderaxespad=0.0, borderpad=0.2)
    for ext in formats:  # PDF vector + PNG at dpi (600 dpi at 180 mm width for the manuscript)
        fig.savefig(f'{out}.{ext}', dpi=dpi if ext == 'png' else None)
    print('rows', len(ticks))


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument('attributed_tsv'); ap.add_argument('out_prefix')
    ap.add_argument('--dpi', type=int, default=600)
    ap.add_argument('--formats', default='pdf,png')
    o = ap.parse_args()
    main(o.attributed_tsv, o.out_prefix, o.dpi, tuple(o.formats.split(',')))
