# SPDX-License-Identifier: GPL-3.0-or-later
"""Reproducibility-guarantee experiment (paper growth item 5): run the D1 PBMC3k scTidy route (+ UMAP) under one
condition and write sha256 digests of every output.
scTidy 0.5.0 API: workflow 'seurat_default' (Seurat route, Annoy SNN graph, Louvain) as d1_full_py.py; UMAP is
run_seurat_umap (Seurat RunUMAP defaults; the first runs used the Scanpy UMAP).
usage: run_route.py DATA OUT_JSON CONDITION [REPEATS]
Conditions are applied before the route: 'plain', 'trigger' (fastmath np.sum compiled for common signatures and the
CellRank velocity kernel run first), others are set by the caller's environment (threads, cache dir, hash seed)."""
import sys, json, hashlib, importlib.util, os
from pathlib import Path
if sys.argv[1:2] in (['-h'], ['--help']) or not 3 <= len(sys.argv) - 1 <= 4:  # usage guard (repository copy)
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np, pandas as pd
spec = importlib.util.spec_from_file_location('d1', str(Path(__file__).resolve().parents[1] / 'd1_pbmc3k' / 'd1_full_py.py'))
d1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(d1)


def h(x):
    if hasattr(x, 'toarray'): x = x.toarray()
    if isinstance(x, pd.DataFrame):
        return hashlib.sha256(pd.util.hash_pandas_object(x, index=True).values.tobytes()).hexdigest()[:20]
    return hashlib.sha256(np.ascontiguousarray(np.asarray(x)).tobytes()).hexdigest()[:20]


def scaled_dense(x):
    # Exact dense equivalent of a scale_data(mask_var=...) CSR layer (every row stores the same selected columns):
    # stored bits are copied, so a stored -0.0 is kept (toarray() would make it +0.0); other input as before.
    if hasattr(x, 'indptr') and x.shape[0] and x.indptr[1] > 0:
        n, k = x.shape[0], int(x.indptr[1])
        cols = x.indices[:k]
        if x.nnz == n * k and np.array_equal(x.indptr, np.arange(n + 1) * k) and (x.indices.reshape(n, k) == cols).all():
            out = np.zeros(x.shape, dtype=np.float64)
            out[:, cols] = x.data.reshape(n, k)
            return out
    return x


def trigger():
    import numba
    for a in (np.ones(7), np.ones((3, 4)), np.ones((5, 6))[:, 1:4], np.ones(9, dtype=np.float32)):
        numba.njit(fastmath=True)(lambda v: np.sum(v))(a)
        numba.njit(fastmath=True)(lambda v: v.sum())(a)
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tests' / 'trajectory'))
    from test_velocity_analysis import model_fixture, model_run
    from cellrank.kernels import VelocityKernel
    a = model_run(model_fixture())
    VelocityKernel(a, attr='layers', xkey='Ms', vkey='velocity', conn_key='connectivities').compute_transition_matrix(
        model='deterministic', n_jobs=1, show_progress_bar=False)


def route(D, seed=1):
    from sctidy.qc.doublets import run_scdblfinder, remove_doublets
    from sctidy.qc.metrics import add_qc_metrics
    from sctidy.pp.scanpy_workflow import normalize_log1p, select_highly_variable, scale_data
    from sctidy.workflows.samples_workflow import set_workflow
    from sctidy.pp.dimensionality import run_pca
    from sctidy.pp.snn_graph import run_seurat_umap
    from sctidy.pp.dimensionality import build_neighbors
    from sctidy.clustering.graph_clusters import find_clusters
    from sctidy.annotation.markers import find_all_markers
    out = {}
    a = set_workflow(d1.read_input(D), 'seurat_default')
    a = run_scdblfinder(a, source='layer:counts', library_column='sample', n_components=50, min_cells=100, random_seed=seed)
    out['doublet_score'] = h(a.obs['scDblFinder_score'].to_numpy())
    a = remove_doublets(a, method='scdblfinder', unassessed='keep')
    a = add_qc_metrics(a, source='layer:counts', species='human')
    a = normalize_log1p(a, source='layer:counts', target_sum=1e4, layer='lognorm')
    out['lognorm'] = h(a.layers['lognorm'])
    a = select_highly_variable(a, source='layer:counts', n_top_genes=2000)
    out['hvg'] = h(a.var['highly_variable'].to_numpy()); out['hvg_var_norm'] = h(a.var['variances_norm'].to_numpy())
    a = scale_data(a, source='layer:lognorm', layer='scaled', vars_to_regress=['pct_mt'],
                   max_value=10, mask_var='highly_variable', allow_dense=True, max_dense_bytes=8_000_000_000)
    out['scaled'] = h(scaled_dense(a.layers['scaled']))
    a = run_pca(a, source='layer:scaled', n_comps=50, mask_var='highly_variable', key_added='pca', random_seed=seed)
    out['pca'] = h(a.obsm['X_pca']); out['loadings'] = h(a.varm['PCs'])
    a = build_neighbors(a, reduction='pca', dims=30, n_neighbors=20)
    a = find_clusters(a, resolutions=d1.RES, random_seed=seed)
    out['clusters'] = h(a.obs[[c for c in a.obs.columns if c.startswith('seurat_louvain_res_')]].astype(str))
    mk = find_all_markers(a, source='layer:lognorm', groupby='seurat_louvain_res_0_5', logfc_threshold=0.1, min_pct=0.1,
                          only_pos=True, max_cells_per_ident=2000, random_seed=42)
    out['markers'] = h(mk.reset_index(drop=True))
    a = run_seurat_umap(a, reduction='pca', dims=30, n_neighbors=30, min_dist=0.3, random_seed=seed)
    out['umap'] = h(a.obsm['X_umap'])
    return out


if __name__ == '__main__':
    D, OUT, cond = sys.argv[1], sys.argv[2], sys.argv[3]
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    from pathlib import Path
    if cond == 'trigger':
        trigger()
    runs = [route(Path(D)) for _ in range(reps)]
    mods = {}
    for name, m in sorted(sys.modules.items()):
        f = getattr(m, '__file__', None)
        if name.startswith('sctidy') and f:
            mods[name] = hashlib.sha256(open(f, 'rb').read()).hexdigest()[:20]
    # The caller's runner script records the environment of each condition; no env values are dumped here.
    json.dump(dict(condition=cond, label=os.environ.get('INV_LABEL', cond), runs=runs, sctidy_modules=mods),
              open(OUT, 'w'), indent=1)
