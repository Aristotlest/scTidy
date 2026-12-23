"""Figure 3: end-to-end agreement of scTidy with the R workflows on public data (release-code rerun).

usage: python -I -B fig3_e2e.py RERUN_DIR PAIRS_TSV OUT_PREFIX [--dpi N] [--formats pdf,png] [--ari-only]
RERUN_DIR: directory with d1_full, d2_full_v2, d3_full and doublet_truth, each holding the evaluation.json of the
  end-to-end benchmark; for release 0.6.1 this is docs/benchmark_results/v0.6.1/e2e (workflow 'seurat_default').
PAIRS_TSV: pair-level ARI of every run pair at every resolution (docs/benchmark_results/v0.6.1/e2e/pair_ari.tsv).
--dpi sets the PNG resolution (default 600, the manuscript figure); --ari-only draws panels A-C and their legend.
Panels A-C compare like with like and are the comparison rule B was fixed for before the runs: scTidy's Seurat route
builds its SNN graph with Seurat's Annoy search, as R's default workflow does. Rule B (median scTidy-vs-R ARI at
resolution 0.5 at least the minimum ARI over the 105 pairs of the 15 R runs) is drawn at 0.5 and asserted against
evaluation.json. The exact-kNN comparison (scTidy nn_method='rann' vs R nn.method='rann') is Figure S1
(figS1_exact_knn.py).
"""
import json, sys
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42  # embed TrueType (editable text) in the PDF
import matplotlib.pyplot as plt
import matplotlib.ticker, matplotlib.transforms
sys.path.insert(0, str(Path(__file__).resolve().parent))
from palette import INK, INK2, GRID, SCTIDY as PY, R, R_BAND as RBAND, frame  # noqa: E402
FS = 8.0   # smallest text at final size (Frontiers: >= 8 pt); ticks, labels, legends, annotations
FT, FL = 8.5, 10.0  # panel titles, panel letters
RGROUPS = ('R_main', 'R_rann', 'R_exactpca')  # the 15 R runs of rule B


def load(d, name):
    return json.loads((d / name / 'evaluation.json').read_text())


def style(a):
    frame(a, labelsize=FS)


def tag(a, s, dx=34):
    """Uppercase bold panel letter above the top-left corner of the axes, dx points left of the y axis."""
    a.annotate(s, xy=(0, 1), xycoords='axes fraction', xytext=(-dx, 4), textcoords='offset points', fontsize=FL,
               fontweight='bold', color=INK, ha='left', va='bottom')


def pair_stats(pt, ds, ga, gb):
    """min/median/max ARI per resolution over pairs between configuration groups ga and gb (seed-to-seed if equal)."""
    t = pt[pt.dataset == ds]
    g = lambda s: s.str.rsplit('_s', n=1).str[0]
    A, B = g(t.run_a), g(t.run_b)
    t = t[((A == ga) & (B == gb)) | ((A == gb) & (B == ga))]
    out = t.groupby('resolution').ari.agg(['min', 'median', 'max', 'size'])
    assert (out['size'] == (10 if ga == gb else 25)).all(), (ds, ga, gb)
    return out


def ari_panel(a, ev, pt, ds, title, n_note):
    res = sorted(ev['clustering'], key=float)
    for r in res:  # rule B (pre-specified, against the default R workflow) at every resolution
        c = ev['clustering'][r]
        assert c['ari_Py_vs_R_main']['median'] >= c['ari_R_reference']['min'], (title, r)
    py, rr = pair_stats(pt, ds, 'Py', 'R_main'), pair_stats(pt, ds, 'R_main', 'R_main')
    for r in res:  # cross-check pair table against evaluation.json
        assert abs(py.loc[float(r), 'median'] - ev['clustering'][r]['ari_Py_vs_R_main']['median']) < 1e-12
    b = ev['criterion_B_primary']  # rule B, drawn at the primary resolution only (where it is defined)
    t = pt[pt.dataset == ds]; g = lambda s: s.str.rsplit('_s', n=1).str[0]
    rref = t[g(t.run_a).isin(RGROUPS) & g(t.run_b).isin(RGROUPS) & (t.resolution == 0.5)].ari
    assert len(rref) == 105 and abs(rref.min() - b['threshold']) < 1e-12, ds
    assert b['passed'] and not b['floor_used'] and abs(b['median_ari_Py_vs_R_main'] - py.loc[0.5, 'median']) < 1e-12
    x = list(py.index)
    a.fill_between(x, rr['min'], rr['max'], color=RBAND, lw=0, zorder=0)
    a.plot([0.5 - 0.06, 0.5 + 0.06], [b['threshold']] * 2, color=INK, lw=1.3, zorder=5, solid_capstyle='butt')
    a.plot(x, rr['median'], color=R, lw=1.2, zorder=1)
    a.errorbar(x, py['median'], yerr=[py['median'] - py['min'], py['max'] - py['median']],
               fmt='o', ms=3.6, color=PY, ecolor=PY, elinewidth=0.9, capsize=0, zorder=3)
    a.axvline(0.5, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=0)
    a.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    a.set_xlabel('Clustering resolution', fontsize=FS, color=INK)
    a.set_title(f'{title},\n{n_note}', fontsize=FT, color=INK, pad=4, loc='center', linespacing=1.15)
    lo = min(rr['min'].min(), py['min'].min(), b['threshold'])
    a.set_ylim(max(0.0, lo - 0.03), 1.005)
    style(a)


def main(d, pairs, out, dpi=600, formats=('pdf', 'png'), ari_only=False):
    d = Path(d)
    pt = pd.read_csv(pairs, sep='\t')
    d1, d2, d3 = load(d, 'd1_full'), load(d, 'd2_full_v2'), load(d, 'd3_full')
    dt = load(d, 'doublet_truth')
    assert d1['criterion_B_primary']['passed'] and d2['criterion_B_primary']['passed'] and d3['criterion_B_primary']['passed']

    W, H = (170/25.4, 3.15) if ari_only else (170/25.4, 7.3)  # 170 mm wide, 185 mm high (80 mm for A-C only)
    fig = plt.figure(figsize=(W, H))
    iy = lambda inch: 1 - inch / H  # figure fraction from inches below the top edge
    gs = fig.add_gridspec(1, 3, left=0.085, right=0.985, top=iy(0.98), bottom=iy(2.75), wspace=0.40)
    # bottom: D (left, both rows) beside E (top right) and F (bottom right)
    gb = fig.add_gridspec(2, 2, left=1.81 / W, right=0.985, top=iy(3.55), bottom=iy(6.85), wspace=0.42, hspace=0.62,
                          width_ratios=[1.0, 1.42])
    # a-c: ARI against R across resolutions
    size = lambda ev, unit: f"{(ev.get('n_cells') or ev['n_spots'])['Py_s1']:,} {unit}"  # scTidy seed 1
    for k, (ev, ds, ttl, note) in enumerate([(d1, 'PBMC3k', 'PBMC3k', size(d1, 'cells')),
                                             (d2, 'ifnb', 'ifnb', size(d2, 'cells')),
                                             (d3, 'Visium', 'Visium mouse brain', size(d3, 'spots'))]):
        a = fig.add_subplot(gs[0, k]); ari_panel(a, ev, pt, ds, ttl, note); tag(a, 'ABC'[k])
        if k == 0:
            a.set_ylabel('Adjusted Rand index', fontsize=FS, color=INK)
    band = plt.Rectangle((0, 0), 1, 1, color=RBAND, lw=0)
    hs = [plt.Line2D([], [], marker='o', ms=3.6, color=PY, lw=0.9),
          (band, plt.Line2D([], [], color=R, lw=1.2)),
          plt.Line2D([], [], color=INK2, lw=0.6, ls=(0, (2, 2))),
          plt.Line2D([], [], color=INK, lw=1.3)]
    labs = ['scTidy vs R, default workflows (median, range; 25 pairs)',
            'R vs R, default workflow, seed to seed (10 pairs)',
            'primary resolution 0.5',
            'rule B threshold: minimum of 105 R–R pairs']
    fig.legend(hs, labs, loc='upper left', bbox_to_anchor=(0.01, 0.995), ncol=2, frameon=False, fontsize=FS,
               handletextpad=0.5, columnspacing=1.4, handlelength=1.8, labelspacing=0.35, borderaxespad=0.0)

    if ari_only:
        save(fig, out, dpi, formats)
        return

    # d: free-run agreement, scTidy-R vs R-R
    a = fig.add_subplot(gb[:, 0])
    metrics = [('Doublet\ncalls (κ)', lambda e: (e['doublets']['kappa_R_within'], e['doublets']['kappa_Py_vs_R'])),
               ('PCA (canon.\ncorrelation)', lambda e: (e['pca_cancor30']['R_within'], e['pca_cancor30']['Py_vs_R'])),
               ('Top-50 markers\n(Jaccard)', lambda e: (e['markers_free_run_res05']['top50_jaccard_R_within'],
                                                       e['markers_free_run_res05']['top50_jaccard_Py_vs_R'])),
               ('Marker log FC\n(Spearman)', lambda e: (e['markers_free_run_res05']['logfc_spearman_R_within'],
                                                       e['markers_free_run_res05']['logfc_spearman_Py_vs_R']))]
    # metric names at a fixed offset (points) left of the dataset tick labels, independent of the axes width
    lab_tr = matplotlib.transforms.offset_copy(
        matplotlib.transforms.blended_transform_factory(a.transAxes, a.transData), fig=fig, x=-48, units='points')
    y, yt, yl = 0, [], []
    for k, (m, f) in enumerate(metrics):
        if k:  # thin separator between metric groups
            a.axhline(y - 0.8, color=GRID, lw=0.5, zorder=0)
        a.text(0, y + 0.5, m, transform=lab_tr, fontsize=FS, color=INK, fontweight='bold', va='center',
               ha='right', linespacing=1.1)
        for ds, ev in (('PBMC3k', d1), ('ifnb', d2)):
            rr, pr = f(ev)
            for s, c, off in ((rr, R, -0.17), (pr, PY, 0.17)):
                a.plot([s['min'], s['max']], [y + off] * 2, color=c, lw=0.9, alpha=0.6, solid_capstyle='round')
                a.plot([s['median']], [y + off], 'o', ms=3.4, color=c)
            yt.append(y); yl.append(ds); y += 1
        y += 0.6
    a.set_yticks(yt); a.set_yticklabels(yl, fontsize=FS); a.set_ylim(y - 0.9, -0.7)
    a.set_xlim(0.7, 1.005); a.set_xticks([0.7, 0.8, 0.9, 1.0])
    a.set_xlabel('Agreement between runs', fontsize=FS, color=INK)
    a.tick_params(axis='y', length=0)
    style(a)
    tag(a, 'D', dx=125)  # left of the metric names
    a.set_title('Free-run agreement', fontsize=FT, color=INK, pad=4, loc='center')
    a.plot([], [], 'o', ms=3.4, color=PY, label='scTidy vs R'); a.plot([], [], 'o', ms=3.4, color=R, label='R vs R')
    # legend in the empty lower-left corner (the marker log FC rows lie at 0.99-1.0)
    a.legend(loc='lower left', bbox_to_anchor=(0.0, 0.0), frameon=False, fontsize=FS, handletextpad=0.2,
             borderaxespad=0.4)

    # e: doublet detection against demuxlet labels
    a = fig.add_subplot(gb[0, 1])
    xt, xl = [], []
    x = 0
    for lib, lname in (('ctrl', 'ctrl'), ('stim', 'stim')):
        L = dt['libraries'][lib]
        for met, mname in (('auroc', 'AUROC'), ('auprc', 'AUPRC')):
            for side, c, off in (('R', R, -0.16), ('Py', PY, 0.16)):
                v = L[side][met]['values']; assert len(v) == 5
                a.plot([x + off + (j - 2) * 0.04 for j in range(5)], v, 'o', ms=2.6, color=c, alpha=0.85, mew=0)
                a.plot([x + off - 0.11, x + off + 0.11], [L[side][met]['median']] * 2, color=c, lw=1.1)
            xt.append(x); xl.append(f'{mname}\n{lname}'); x += 1
    a.set_xticks(xt); a.set_xticklabels(xl, fontsize=FS)
    a.set_xlim(-0.6, x - 0.4); a.set_ylim(0.6, 1.0)
    a.set_ylabel('Score against\ndemuxlet doublets', fontsize=FS, color=INK, linespacing=1.15)
    a.set_title('ifnb doublet detection', fontsize=FT, color=INK, pad=4, loc='center')
    style(a); tag(a, 'E', dx=46)
    a.plot([], [], 'o', ms=2.6, color=PY, label='scTidy (5 seeds)'); a.plot([], [], 'o', ms=2.6, color=R, label='R (5 seeds)')
    # legend in the empty band between the AUROC (~0.93) and AUPRC (~0.69) values
    a.legend(loc='center', bbox_to_anchor=(0.5, 0.52), frameon=False, fontsize=FS, handletextpad=0.2, borderaxespad=0.2)

    # f: RCTD weights, maximum |scTidy - R| against the rule D tolerance
    a = fig.add_subplot(gb[1, 1])
    dbl = d3['rctd_doublet']['Py_vs_R']; full = d3['rctd_full_report_only']['Py_vs_R']
    assert d3['criterion_D']['passed']
    vals = [('doublet mode', dbl['max_abs']['max']), ('full mode', full['max_abs']['max'])]
    for i, (lab, v) in enumerate(vals):
        a.plot([i], [v], 'o', ms=4.4, color=PY)
        a.text(i, v * 8, f'{v:.1e}', fontsize=FS, color=INK, va='bottom', ha='center')  # plain e-notation, no superscripts
    a.axhline(8e-4, color=INK, lw=0.9, ls=(0, (3, 2)))
    a.text(1.45, 8e-4 * 2.2, 'rule D tolerance (8e-4)', fontsize=FS, color=INK, ha='right', va='bottom')
    a.set_yscale('log'); a.set_ylim(1e-15, 1e-1)
    a.set_yticks([1e-15, 1e-12, 1e-9, 1e-6, 1e-3]); a.set_yticklabels(['1e-15', '1e-12', '1e-9', '1e-6', '1e-3'])
    a.set_xticks([0, 1]); a.set_xticklabels([v[0].replace(' ', '\n') for v in vals], fontsize=FS); a.set_xlim(-0.5, 1.5)
    a.set_ylabel('Max |scTidy − R|\nweight', fontsize=FS, color=INK, linespacing=1.15)
    a.set_title('Visium RCTD (5 seeds)', fontsize=FT, color=INK, pad=4, loc='center')
    agree = all(dbl[k]['min'] == 1.0 for k in ('spot_class_agree', 'first_type_agree', 'argmax_agree'))
    assert agree
    sg = d3['rctd_sigma']; assert all(sg[f'Py_s{i}'] == sg[f'R_s{i}'] for i in range(1, 6))
    a.text(0.5, 0.79, 'same σ, spot class, first and second\ntype for every spot in every seed', transform=a.transAxes,
           fontsize=FS, color=INK2, ha='center', va='top', linespacing=1.15)
    style(a); a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); tag(a, 'F', dx=46)

    save(fig, out, dpi, formats)


def save(fig, out, dpi, formats):
    for ext in formats:  # PDF vector + PNG at dpi (600 dpi at 170 mm width for the manuscript)
        fig.savefig(f'{out}.{ext}', dpi=dpi if ext == 'png' else None)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument('rerun_dir'); ap.add_argument('pairs_tsv'); ap.add_argument('out_prefix')
    ap.add_argument('--dpi', type=int, default=600)
    ap.add_argument('--formats', default='pdf,png')
    ap.add_argument('--ari-only', action='store_true')
    o = ap.parse_args()
    main(o.rerun_dir, o.pairs_tsv, o.out_prefix, o.dpi, tuple(o.formats.split(',')), o.ari_only)
