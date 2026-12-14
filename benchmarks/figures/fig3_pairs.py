"""Pair-level ARI for Figure 3A-C and Figure S1: every pair among the 15 R labelings and the scTidy labelings
(5 with the default Annoy kNN, 'Py'; 5 with exact kNN, 'Py_rann', when the run wrote rann_res_* columns), per resolution.

usage: python -I -B fig3_pairs.py RERUN_DIR OUT_TSV
RERUN_DIR: output directory of the D1-D3 runs of benchmarks/e2e (d1_full, d2_full_v2, d3_full, each with
r_s1..r_s5 and py_s1..py_s5 label tables); the release 0.6.1 result is docs/benchmark_results/v0.6.1/e2e/pair_ari.tsv.
Same pairing and cell intersection as benchmarks/e2e/*_evaluate.py (each pair scored on the cells both runs kept).
"""
import sys, itertools
from pathlib import Path
import pandas as pd
from sklearn.metrics import adjusted_rand_score

RES = [f'{r / 10:.1f}' for r in range(1, 10)]
SETS = {'d1_full': 'PBMC3k', 'd2_full_v2': 'ifnb', 'd3_full': 'Visium'}


def labelings(d):
    runs = {}
    spatial = (d / 'r_s1' / 'spots.csv').is_file()          # Visium: spots.csv, SCT assay
    f, idx, main = ('spots.csv', 'spot', 'SCT_snn_res.') if spatial else ('cells.csv', 'cell', 'RNA_snn_res.')
    for s in range(1, 6):
        r = pd.read_csv(d / f'r_s{s}' / f, index_col=idx)
        for tag, pre in (('R_main', main), ('R_rann', 'rann_snn_res.'), ('R_exactpca', 'ex_snn_res.')):
            runs[f'{tag}_s{s}'] = r[[pre + x for x in RES]].set_axis(RES, axis=1).astype(str)
        p = pd.read_csv(d / f'py_s{s}' / f, index_col=idx)
        runs[f'Py_s{s}'] = p[[f'res_{x}' for x in RES]].set_axis(RES, axis=1).astype(str)
        if f'rann_res_{RES[0]}' in p:
            runs[f'Py_rann_s{s}'] = p[[f'rann_res_{x}' for x in RES]].set_axis(RES, axis=1).astype(str)
    return runs


def main(rerun, out):
    rows = []
    for name, ds in SETS.items():
        runs = labelings(Path(rerun) / name)
        for a, b in itertools.combinations(sorted(runs), 2):
            common = runs[a].index.intersection(runs[b].index)
            for x in RES:
                rows.append(dict(dataset=ds, run_a=a, run_b=b, resolution=float(x), n_common=len(common),
                                 ari=adjusted_rand_score(runs[a].loc[common, x], runs[b].loc[common, x])))
    pd.DataFrame(rows).to_csv(out, sep='\t', index=False)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
