"""Fixed synthetic checks of per-library and grouped public calls."""
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from run import measure
from sctidy.plotting.visualization import summarize_expression
from sctidy.qc.doublets import run_scrublet
from sctidy.spatial.neighborhood_statistics import spatial_neighborhood_enrichment
from sctidy.trajectory.inputs import downsample_cells


def main():
    rng = np.random.default_rng(42)
    n = 12000
    obs = pd.DataFrame({
        'library': [f'L{i % 120}' for i in range(n)],
        'slide': np.repeat(['A', 'B'], n // 2),
        'label': rng.integers(20, size=n),
        'stratum': rng.integers(8, size=n),
    }, index=[f'c{i:05}' for i in range(n)])
    a = ad.AnnData(sparse.csr_matrix(np.ones((n, 1), dtype=np.int64)), obs=obs)
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}}}
    measure('downsample_cells', lambda: downsample_cells(
        a, groupby='library', target_cells=2400, random_seed=42).obs)
    # Each library is deliberately below the scoring cutoff.
    measure('scrublet_eligibility', lambda: run_scrublet(
        a, source='X', library_column='library', min_cells=101).obs)
    slide = sparse.diags([np.ones(n // 2 - abs(i)) for i in (-3, -1, 1, 3)],
                         offsets=[-3, -1, 1, 3])
    a.obsp['graph'] = sparse.block_diag([slide, slide], format='csr')
    measure('spatial_neighborhood_enrichment', lambda: spatial_neighborhood_enrichment(
        a, graph_key='graph', library_column='slide', annotation_column='label',
        exchangeability_strata='stratum', n_permutations=25, random_seed=42))
    a.obs['group'] = pd.Categorical(a.obs.label.astype(str))
    measure('summarize_expression', lambda: summarize_expression(
        a, source='X', features=['0'], groupby='group', sample_column='library'))


if __name__ == '__main__':
    main()
