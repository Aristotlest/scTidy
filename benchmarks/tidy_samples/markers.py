"""Compare marker consistency across checkouts using the same synthetic inputs."""
import gc
import hashlib
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path.cwd()))
from sctidy.annotation.markers import summarize_marker_consistency  # noqa: E402


def main():
    rng = np.random.default_rng(42)
    n = 24_000
    obs = pd.DataFrame({
        'donor': [f'd{i}' for i in rng.integers(0, 16, n)],
        'kind': [f'k{i}' for i in rng.integers(0, 12, n)],
    }, index=[f'c{i}' for i in range(n)])
    matrix = sparse.random(n, 512, density=0.04, format='csr', rng=rng)
    data = ad.AnnData(matrix, obs=obs)
    pairs = pd.DataFrame({'cluster': [f'k{i % 12}' for i in range(48)],
                          'gene_id': [str(i % 32) for i in range(48)]})

    def run():
        return summarize_marker_consistency(
            data, source='X', groupby='kind', sample_column='donor', markers=pairs)

    for name, table in run().items():
        digest = hashlib.sha256(table.to_csv(index=True).encode()).hexdigest()
        print(name, table.shape, digest, flush=True)
    times = []
    for _ in range(5):
        gc.collect()
        start = perf_counter()
        run()
        times.append(1000 * (perf_counter() - start))
    print('median ms', round(median(times), 3), 'runs', times)


if __name__ == '__main__':
    main()
