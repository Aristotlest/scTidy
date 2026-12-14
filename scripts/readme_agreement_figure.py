"""README figure: agreement of scTidy with the reference implementations (docs/images/agreement.png).

usage: python -I -B scripts/readme_agreement_figure.py docs/e2e_ari_v0.6.1.tsv docs/reference_results_v0.6.1.tsv \
    docs/REFERENCE_RESULTS.md docs/images/agreement.png

Top: complete workflows on public data (benchmarks/e2e). ARI between scTidy and R clusterings at nine resolutions
(median and range over 5 x 5 seed pairs) against the agreement between R seeds (band: range over 10 pairs) and the
lowest ARI over the 105 pairs of 15 R runs that differ in seed, neighbour search or PCA solver (dashed).
Bottom: the 71 reference comparisons of the test suite. Each point is the largest observed error of one comparison
as a fraction of its test tolerance (1 = at the limit); comparisons whose recorded differences are all zero are
drawn at 'identical'. Sections are read from the headings of docs/REFERENCE_RESULTS.md.
"""
import csv
import re
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

INK, INK2, GRID = '#191919', '#666666', '#e3e3e3'
SCTIDY, R, R_BAND = '#257de0', '#6b6b6b', '#dedede'
FS = 8.5

ari_tsv, ref_tsv, ref_md, out = sys.argv[1:5]
ari = list(csv.DictReader(open(ari_tsv), delimiter='\t'))
ref = list(csv.DictReader(open(ref_tsv), delimiter='\t'))

# section of each comparison, from the '### ' headings above the release tables
section, sec_of = None, {}
for line in open(ref_md).read().splitlines():
    if line.startswith('### '):
        section = line[4:].strip()
    elif section and line.startswith('| ['):
        sec_of[re.match(r'\| \[(.+?)\]\(', line).group(1)] = section
SHORT = {'Bulk and enrichment': 'Bulk DE and enrichment',
         'Single-cell preprocessing, clustering and markers': 'Preprocessing, clustering, markers',
         'Scoring, ambient RNA, doublets and integration': 'Ambient RNA, doublets, integration',
         'Regulons, communication and spatial': 'Regulons, communication, spatial',
         'Trajectories and GAM': 'Trajectories and GAM'}

fig = plt.figure(figsize=(7.6, 5.4), dpi=200)
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.62, wspace=0.28)


def frame(a):
    for sp in a.spines.values():
        sp.set_color(INK); sp.set_linewidth(0.8)
    a.tick_params(labelsize=FS, colors=INK, direction='out', length=3)


TITLES = {'PBMC3k': 'PBMC3k (2,700 cells)', 'ifnb': 'ifnb (2 conditions, Harmony)',
          'Visium': 'Visium mouse brain (SCT)'}
for k, ds in enumerate(('PBMC3k', 'ifnb', 'Visium')):
    a = fig.add_subplot(gs[0, k])
    d = [r for r in ari if r['dataset'] == ds]
    x = [float(r['resolution']) for r in d]
    f = lambda c: np.array([float(r[c]) for r in d])
    a.fill_between(x, f('r_seeds_min'), f('r_seeds_max'), color=R_BAND, lw=0, label='R vs R (seeds)')
    a.plot(x, f('r_seeds_median'), color=R, lw=1.1)
    a.plot(x, f('r_runs_lowest'), color=INK, lw=0.9, ls=(0, (3, 2)), label='lowest of 15 R runs')
    med = f('sctidy_r_median')
    a.errorbar(x, med, yerr=[med - f('sctidy_r_min'), f('sctidy_r_max') - med], fmt='o', ms=3.4,
               color=SCTIDY, elinewidth=0.9, capsize=0, label='scTidy vs R', zorder=3)
    a.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    lo = min(f('r_runs_lowest').min(), f('sctidy_r_min').min(), f('r_seeds_min').min())
    a.set_ylim(max(0.0, lo - 0.04), 1.005)
    a.set_title(TITLES[ds], fontsize=FS, color=INK)
    a.set_xlabel('Clustering resolution', fontsize=FS, color=INK)
    if k == 0:
        a.set_ylabel('Adjusted Rand index', fontsize=FS, color=INK)
    a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
    frame(a)
handles, labels = fig.axes[0].get_legend_handles_labels()
order = [labels.index(s) for s in ('scTidy vs R', 'R vs R (seeds)', 'lowest of 15 R runs')]
fig.legend([handles[i] for i in order], [labels[i] for i in order], loc='upper center', ncol=3, frameon=False,
           fontsize=FS, bbox_to_anchor=(0.5, 0.985))
fig.text(0.5, 1.035, 'Complete workflows on public data: scTidy vs R 4.6.2 with Seurat 6.0.1', fontsize=FS + 0.5,
         fontweight='bold', color=INK, va='top', ha='center')

# bottom: reference comparisons
a = fig.add_subplot(gs[1, :])
secs = list(SHORT)
ZERO = 1e-8  # drawing position of 'identical'
rng = np.random.default_rng(0)
n_drawn = 0
for i, s in enumerate(secs):
    rows = [r for r in ref if sec_of.get(r['comparison']) == s]
    pts = [ZERO if r['result'] == 'Zero difference' else float(r['max_fraction_of_tolerance'])
           for r in rows if r['result'] in ('Zero difference', 'Within tolerance')]
    y = i + rng.uniform(-0.18, 0.18, len(pts))
    a.scatter(pts, y, s=16, color=SCTIDY, edgecolor='white', lw=0.4, zorder=3)
    n_drawn += len(pts)
assert len(sec_of) == len(ref) == 71, (len(sec_of), len(ref))
a.set_xscale('log')
a.set_xlim(ZERO / 3, 3)
a.axvline(1, color=INK, lw=1.0)
a.text(0.8, -0.38, 'test tolerance', fontsize=FS - 0.5, color=INK, va='top', ha='right')
a.axvspan(ZERO / 3, ZERO * 3, color='#f2f2f2', lw=0, zorder=0)
ticks = [ZERO, 1e-6, 1e-4, 1e-2, 1]
a.set_xticks(ticks); a.set_xticklabels(['identical', '1e-6', '1e-4', '0.01', '1'])
a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
a.set_yticks(range(len(secs))); a.set_yticklabels([SHORT[s] for s in secs])
a.set_ylim(len(secs) - 0.5, -0.5)
a.set_xlabel('Largest observed difference as a fraction of the test tolerance', fontsize=FS, color=INK)
a.grid(True, axis='x', color=GRID, lw=0.6); a.set_axisbelow(True)
frame(a)
counts = {k: sum(r['result'] == k for r in ref) for k in ('Within tolerance', 'Zero difference', 'Equality check',
                                                           'No summary', 'Seed benchmark')}
a.set_title(f'Reference comparisons in the tests: largest difference in each ({n_drawn} of 71 with numerical records)',
            fontsize=FS + 0.5, fontweight='bold', color=INK, loc='center', x=0.38)
fig.savefig(out, dpi=200, facecolor='white', bbox_inches='tight', pad_inches=0.08)
print('points', n_drawn, counts)
