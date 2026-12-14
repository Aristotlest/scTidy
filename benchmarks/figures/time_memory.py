"""Compute time and peak memory of the PBMC3k route on nested subsets (docs/images/scaling.png).

usage: python -I -B benchmarks/figures/time_memory.py docs/benchmark_results/v0.6.1/scaling/scaling_table.csv \
    docs/images/scaling.png

The table is the scaling_table.csv written by benchmarks/e2e/scaling/evaluate.py (one row per subset size and
route; total_compute_s excludes package imports, peak_rss_gib_external is the maximum resident memory).
Both sides single-threaded; scTidy 0.6.1 under set_workflow('seurat_default'), R 4.6.2 with Seurat 6.0.1.
"""
import csv
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

sys.path.insert(0, str(Path(__file__).resolve().parent))
from palette import INK, INK2, SCTIDY, R  # noqa: E402  (shared with the benchmark figures)
FS = 8.5

src, out = sys.argv[1:3]
rows = list(csv.DictReader(open(src)))
side = {k: sorted((int(r['cells_subset']), float(r['total_compute_s']) / 60, float(r['peak_rss_gib_external']))
                  for r in rows if r['route'].lower() == k.lower()) for k in ('R', 'scTidy')}
cells = [c for c, _, _ in side['R']]
assert cells == [c for c, _, _ in side['scTidy']]

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), dpi=200)
for a, j, ylabel, ticks, fmt in ((axes[0], 1, 'Compute time (min)', [2, 5, 10, 20, 50], '{:.0f}'),
                                 (axes[1], 2, 'Peak memory (GiB)', [2, 5, 10, 20, 40], '{:.1f}')):
    for k, col, mk, lab in (('R', R, 's', 'R 4.6.2 + Seurat 6.0.1'), ('scTidy', SCTIDY, 'o', 'scTidy 0.6.1')):
        y = [v[j] for v in side[k]]
        a.plot(cells, y, color=col, marker=mk, ms=4.5, lw=1.6, label=lab)
        a.annotate(fmt.format(y[-1]), (cells[-1], y[-1]), xytext=(6, 0), textcoords='offset points',
                   va='center', fontsize=FS, color=col)
    a.set_xscale('log'); a.set_yscale('log'); a.set_yticks(ticks)
    a.set_xticks(cells); a.set_xticklabels([f'{c // 1000}k' for c in cells])
    a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlim(cells[0] / 1.35, cells[-1] * 1.9)
    a.set_xlabel('Cells in subset', fontsize=FS, color=INK); a.set_ylabel(ylabel, fontsize=FS, color=INK)
    a.tick_params(labelsize=FS, colors=INK, direction='out', length=3)
    a.grid(True, which='major', color='#e3e3e3', lw=0.6); a.set_axisbelow(True)
    for sp in a.spines.values():
        sp.set_color(INK); sp.set_linewidth(0.8)
# speed-up R / scTidy under each size
for (c, tr, _), (_, tp, _) in zip(side['R'], side['scTidy']):
    axes[0].annotate(f'{tr / tp:.1f}×', (c, tp), xytext=(0, -11), textcoords='offset points', ha='center',
                     va='top', fontsize=FS - 0.5, color=SCTIDY)
axes[0].set_ylim(min(v[1] for v in side['scTidy']) / 2.4, None)
axes[0].legend(frameon=False, fontsize=FS, loc='upper left', handlelength=1.6)
axes[0].set_title('Time (labels: times as fast as R)', fontsize=FS, color=INK2, loc='left')
axes[1].set_title('Memory', fontsize=FS, color=INK2, loc='left')
fig.tight_layout(w_pad=2.0)
fig.savefig(out, dpi=200, facecolor='white')
for k in ('R', 'scTidy'):
    print(k, [(c, round(t, 1), round(m, 2)) for c, t, m in side[k]])
