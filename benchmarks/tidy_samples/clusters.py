"""Adjacent cluster splits with a fixed embedding and no clustering backend."""
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from run import measure
from sctidy.clustering.cluster_plots import summarize_cluster_transitions
from sctidy.clustering.clustree_plotting import prepare_clustree_overlay


def main():
    rng = np.random.default_rng(42)
    n = 24000
    leaf = rng.integers(0, 128, size=n)
    obs = pd.DataFrame(index=[f'c{i}' for i in range(n)])
    for level, divisor in enumerate((8, 4, 2, 1), start=1):
        obs[f'r0_{level}'] = pd.Categorical((leaf // divisor).astype(str))
    data = ad.AnnData(sparse.csr_matrix((n, 1)), obs=obs)
    data.obsm['X_umap'] = rng.normal(size=(n, 2))
    measure('summarize_cluster_transitions',
            lambda: summarize_cluster_transitions(data, prefix='r'), trace=True)
    measure('prepare_clustree_overlay',
            lambda: prepare_clustree_overlay(data, prefix='r'), trace=True)


if __name__ == '__main__':
    main()
