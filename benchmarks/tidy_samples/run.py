"""Synthetic public API timings. Run from the checkout under test."""
import gc
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import tracemalloc
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path.cwd()))
from sctidy.core import verbs
from sctidy.core.single_cell import fetch_data
from sctidy.stats.sample_analysis import aggregate_pseudobulk
from sctidy.stats.sample_differential_abundance import run_sample_differential_abundance


def digest(result):
    """Compare returned values and labels across runs, excluding timestamps."""
    h = hashlib.sha256()
    if isinstance(result, ad.AnnData):
        matrix = result.X.sorted_indices()
        for array in (matrix.indptr, matrix.indices, matrix.data):
            h.update(array.tobytes())
        frames = [result.obs, result.var, result.uns['sctidy']['pseudobulk']['support']]
    elif isinstance(result, dict):
        frames = [result[name] for name in ('cells', 'nodes', 'edges', 'resolutions')]
    elif isinstance(result, tuple):
        frames = [result.nodes, result.edges]
    else:
        frames = [result]
    for frame in frames:
        h.update(repr(list(frame.columns)).encode())
        h.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    return h.hexdigest()


def measure(name, call, *, trace=False):
    checksum = digest(call())
    times = []
    for _ in range(5):
        gc.collect()
        start = perf_counter()
        result = call()
        times.append((perf_counter() - start) * 1000)
        del result
    row = dict(case=name, median_ms=round(median(times), 3), sha256=checksum)
    if trace or name in ('aggregate_pseudobulk', 'summarize_expression'):
        gc.collect()
        tracemalloc.start()
        result = call()
        row['peak_mib'] = round(tracemalloc.get_traced_memory()[1] / 2**20, 2)
        tracemalloc.stop()
        if digest(result) != checksum:
            raise AssertionError(f'{name} differed between warmup and memory measurement')
    print(json.dumps(row), flush=True)


def main():
    rng = np.random.default_rng(42)
    n, width, k = 96000, 2048, 20
    samples = pd.DataFrame({'sample_id': [f's{i}' for i in range(40)],
                            'condition': ['A', 'B'] * 20, 'donor': [f'd{i}' for i in range(40)]})
    obs = pd.DataFrame({
        'sample': pd.Categorical(rng.choice(samples.sample_id, n)),
        'kind': pd.Categorical(rng.choice([f'g{i}' for i in range(80)], n)),
    }, index=[f'c{i}' for i in range(n)])
    x = sparse.csr_matrix((rng.integers(1, 5, n*k), rng.integers(width, size=n*k),
                           np.arange(0, (n+1)*k, k)), shape=(n, width))
    x.sum_duplicates()
    a = ad.AnnData(x, obs=obs)
    long = pd.DataFrame({'id': np.repeat(np.arange(12000), 8),
                         'label': np.tile(list('abcdefgh'), 12000), 'n': np.arange(n)})
    measure('count', lambda: verbs.count(obs, 'sample', 'kind', prop=True))
    measure('pivot_wider', lambda: verbs.pivot_wider(long, 'label', 'n'))
    lookup = obs.drop_duplicates().reset_index(drop=True)
    lookup['group_id'] = np.arange(len(lookup))
    measure('join', lambda: verbs.join(obs, lookup, by=['sample', 'kind'], how='left'))
    measure('aggregate_pseudobulk', lambda: aggregate_pseudobulk(
        a, sample_column='sample', groupby='kind', source='X'))
    measure('run_sample_differential_abundance', lambda: run_sample_differential_abundance(
        a, sample_column='sample', groupby='kind', samples=samples, condition='condition',
        biological_unit='donor', reference='A', contrast='B'))
    wide = ad.AnnData(np.ones((2048, 256), dtype=np.int32))
    with warnings.catch_warnings():
        # Historical pandas column insertion emits a warning per fragmented column.
        warnings.simplefilter('ignore', pd.errors.PerformanceWarning)
        measure('fetch_data', lambda: fetch_data(wide, feature_ids=wide.var_names.tolist(), source='X'))


if __name__ == '__main__':
    main()
