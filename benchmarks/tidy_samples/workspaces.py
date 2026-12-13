"""Compare peak RSS on Linux. Run in fresh processes from each checkout."""
import argparse
import hashlib
from pathlib import Path
import resource
import sys
from time import perf_counter

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path.cwd()))
from sctidy.annotation.anchor_transfer import _neighbors  # noqa: E402
from sctidy.stats.sample_density import project_cell_embeddings  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['neighbors', 'projection'])
    parser.add_argument('--cells', type=int, required=True)
    args = parser.parse_args()
    if args.cells < 128 or not sys.platform.startswith('linux'):
        parser.error('requires Linux and at least 128 cells')
    rng = np.random.default_rng(42)
    n = args.cells
    if args.case == 'neighbors':
        x = rng.normal(size=(n, 12))
        x[1] = x[0]
        start = perf_counter()
        ids, distances = _neighbors(x, x, 15)
        elapsed = perf_counter() - start
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        for i in (0, 1, n // 2, n - 1):
            d = np.linalg.norm(x - x[i], axis=1)
            expected = np.argsort(d, kind='stable')[:15]
            np.testing.assert_array_equal(ids[i], expected)
            np.testing.assert_allclose(distances[i], d[expected], atol=1e-13)
        result = ids
        print('index bytes retained', (ids if ids.base is None else ids.base).nbytes)
    else:
        # One nonzero per row, with known column means and sample variances.
        cols = np.arange(n) % 128
        matrix = sparse.csr_matrix((np.ones(n), cols, np.arange(n+1)), shape=(n, 128))
        query = ad.AnnData(matrix)
        ref = query[:128].copy()
        load = pd.DataFrame(rng.normal(size=(128, 5)), index=query.var_names)
        start = perf_counter()
        projected = project_cell_embeddings(query, ref, query_source='X', reference_source='X',
                                            loadings=load)
        elapsed = perf_counter() - start
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        result = projected.to_numpy()
        expected = np.minimum((np.eye(128) - 1 / 128) * np.sqrt(128), 10) @ load.to_numpy()
        for start in range(0, n, 4096):
            np.testing.assert_allclose(result[start:start+4096], expected[cols[start:start+4096]],
                                       atol=1e-12, rtol=1e-12)
    print(args.case, n, 'seconds', round(elapsed, 4), 'peak MiB', round(peak, 2),
          'sha256', hashlib.sha256(np.ascontiguousarray(result)).hexdigest())


if __name__ == '__main__':
    main()
