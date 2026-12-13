"""Linux peak RSS and elapsed time on fixed synthetic data. Run each case separately."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path.cwd()))
from sctidy.annotation.markers import summarize_marker_consistency  # noqa: E402
from sctidy.clustering.cluster_plots import summarize_cluster_transitions  # noqa: E402
from sctidy.stats.sample_analysis import summarize_composition  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['composition', 'markers', 'transitions'])
    parser.add_argument('--cells', type=int, default=1_000_000)
    parser.add_argument('--leave-one-out', action='store_true')
    args = parser.parse_args()
    if args.leave_one_out and args.case == 'composition':
        parser.error('composition has no deletion option')
    if not sys.platform.startswith('linux') or args.cells < 10_000:
        parser.error('requires Linux and at least 10000 cells')
    n = args.cells
    rng = np.random.default_rng(42)
    donor = rng.integers(0, 40, n, dtype=np.int32)
    leaf = rng.integers(0, 64, n, dtype=np.int32)
    obs = pd.DataFrame(index=pd.Index(np.arange(n).astype(str)))
    obs['donor'] = pd.Categorical.from_codes(donor, [f'd{i}' for i in range(40)])
    for number, col in [(16, 'r0_1'), (64, 'r0_2')]:
        obs[col] = pd.Categorical.from_codes(leaf % number, [f'k{i}' for i in range(number)])
    matrix = sparse.csr_matrix((n, 1024), dtype=np.float32)
    if args.case == 'markers':
        # One entry per cell in each disjoint block of 128 genes.
        columns = rng.integers(0, 128, (n, 8), dtype=np.int32)
        columns += np.arange(8, dtype=np.int32) * 128
        matrix = sparse.csr_matrix((np.ones(8*n, dtype=np.float32), columns.ravel(),
                                    np.arange(0, 8*n+1, 8, dtype=np.int32)), shape=matrix.shape)
    a = ad.AnnData(matrix, obs=obs)
    opts = {'leave_one_out': True} if args.leave_one_out else {}
    if args.case == 'transitions':
        a.obsm['X_umap'] = rng.normal(size=(n, 2)).astype(np.float32)
    if args.case == 'markers':
        pairs = pd.DataFrame({'cluster': [f'k{i}' for i in range(16)],
                              'gene_id': [str(i) for i in range(16)]})
    start = perf_counter()
    if args.case == 'composition':
        result = summarize_composition(a, sample_column='donor', groupby='r0_1')
        tables = [result]
    elif args.case == 'transitions':
        result = summarize_cluster_transitions(a, prefix='r', sample_column='donor', **opts)
        tables = list(result['result'] if opts else result)
    else:
        result = summarize_marker_consistency(a, source='X', groupby='r0_1',
                                              sample_column='donor', markers=pairs, **opts)
        tables = [result['detail'], result['summary']]
    seconds = perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    # Direct counts in the generating arrays, independent of scTidy's grouping.
    counts = np.zeros((40, 64), dtype=np.int64)
    np.add.at(counts, (donor, leaf), 1)
    totals = counts.sum(axis=1)
    coarse = counts.reshape(40, 4, 16).sum(axis=1)
    if args.case == 'composition':
        for row in result.itertuples():
            i, j = int(row.sample_id[1:]), int(row.group[1:])
            assert row.n_cells == coarse[i, j] and row.proportion == coarse[i, j] / totals[i]
        assert len(result) == 640
    elif args.case == 'transitions':
        nodes, edges = tables
        assert len(edges) == 64 and len(nodes) == 80
        for row in edges.itertuples():
            j = int(nodes.loc[row.target, 'cluster'][1:])
            k = int(nodes.loc[row.source, 'cluster'][1:])
            assert k == j % 16 and row.n_shared == counts[:, j].sum()
            assert row.outgoing_proportion == row.n_shared / coarse[:, k].sum()
            assert row.incoming_proportion == 1
        if opts:
            for row in result['leave_one_out'].itertuples():
                i = int(row.omitted_unit[1:])
                j = int(nodes.loc[row.target, 'cluster'][1:])
                k = j % 16
                left = counts[:, j].sum() - counts[i, j]
                size = coarse[:, k].sum() - coarse[i, k]
                assert row.effect_without_unit == (left / size if row.measure == 'outgoing' else 1.)
    else:
        expected = {}
        for j in range(16):
            detected = columns[:, 0] == j
            inside = detected & (leaf % 16 == j)
            hits = np.bincount(donor[inside], minlength=40)
            bg = np.bincount(donor[detected], minlength=40) - hits
            expected[str(j)] = hits / coarse[:, j] - bg / (totals - coarse[:, j])
        assert len(tables[0]) == 640
        for row in tables[0].itertuples():
            assert row.pct_difference == expected[row.gene_id][int(row.sample_id[1:])]
        if opts:
            want = [np.delete(expected[r.gene_id], int(r.omitted_unit[1:])).mean()
                    for r in result['leave_one_out'].itertuples()]
            np.testing.assert_allclose(result['leave_one_out'].effect_without_unit, want, atol=1e-15)
    digest = hashlib.sha256()
    for table in tables:
        digest.update(table.to_csv(index=True).encode())
    print(json.dumps(dict(case=args.case, n_cells=n, seconds=round(seconds, 4),
                          peak_rss_mib=round(peak, 2), sha256=digest.hexdigest(),
                          leave_one_out=args.leave_one_out, checked=True)))


if __name__ == '__main__':
    main()
