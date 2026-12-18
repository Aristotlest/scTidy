"""Tiny synthetic platform fixture and linear workflow, no persistent outputs."""
from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sctidy.io.spatial_io import read_stereoseq
from sctidy.core.tidy_object import sctidy_object
from sctidy.qc.flags import flag_sc_qc
from sctidy.workflows.samples_workflow import run_samples_clustering
from sctidy.spatial.analysis import (
    build_spatial_neighbors,
    spatial_autocorrelation,
    summarize_spatial_neighborhoods,
)
from sctidy.spatial.spatial_plots import prepare_spatial, plot_spatial


def synthetic_platform_input():
    """Use the real GEM reader; declared lattice coordinates, not micrometers."""
    rng = np.random.default_rng(7)
    rows = []
    for i in range(36):
        for j in range(24):
            count = int(rng.poisson(2 + 3 * ((i < 18) == (j < 12))))
            if count:
                rows.append((f'toy{j:02d}', f'Toy{j:02d}', i % 6, i // 6, count))
    with tempfile.TemporaryDirectory(prefix='sctidy-spatial-analysis-') as folder:
        path = Path(folder) / 'synthetic.gem'
        pd.DataFrame(rows, columns=['geneID', 'geneName', 'x', 'y', 'MIDCount']).to_csv(path, sep='\t', index=False)
        return read_stereoseq(path, sample_id='toy_slide', bin_size=1,
                             origin='synthetic lattice origin', y_direction='down')


def main():
    import matplotlib
    matplotlib.use('Agg')
    a = synthetic_platform_input()
    counts = a.layers['counts'].copy()
    for name in ('mt', 'ribo', 'hb'):
        a.var['qc_' + name] = pd.array([pd.NA] * a.n_vars, dtype='boolean')
    obj = sctidy_object(a).calculate_qc(source='layer:counts')
    obj = flag_sc_qc(obj, method='fixed', thresholds={'nFeature_Spatial': (1, None)})
    obj = obj.normalize_log1p(source='layer:counts')
    obj = obj.select_highly_variable(source='layer:lognorm', route='scanpy', n_top_genes=16)
    obj = obj.run_pca(source='layer:lognorm', n_comps=6, mask_var='highly_variable')
    obj = run_samples_clustering(obj, route='scanpy', reduction='pca', dims=6, resolutions=[0.5],
                                 n_neighbors=6, random_seed=7)
    # Caller-provided toy labels, not inferred cell types or spatial domains.
    obj.adata.obs['caller_label'] = np.where(obj.adata.obsm['spatial'][:, 1] < 3, 'toy_A', 'toy_B')
    # library_column defaults to the column read_stereoseq records ('library_id').
    obj = build_spatial_neighbors(obj, coordinate_key='spatial',
                                  key_added='spatial_local', units='input lattice coordinate', k=4)
    stats = spatial_autocorrelation(obj, source='layer:lognorm', graph_key='spatial_local_connectivities',
        features=['Toy00', 'Toy12'], n_permutations=49, random_seed=7)
    neighborhoods = summarize_spatial_neighborhoods(obj, graph_key='spatial_local_connectivities',
        annotation_column='caller_label')
    p = plot_spatial(prepare_spatial(obj, coordinate_key='spatial',
        features=['Toy00'], source='layer:lognorm'), y_direction='down')
    figure = p.draw()
    assert figure.axes and (counts != obj.adata.layers['counts']).nnz == 0
    assert (counts != obj.adata.X).nnz == 0
    print(stats.to_string(index=False))
    print('Neighborhood rows:', len(neighborhoods['neighborhoods']), '; counts and raw X preserved; no saved output')
    return obj, stats, neighborhoods, p


if __name__ == '__main__':
    main()
