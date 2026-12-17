# BANKSY spatial features (vendored pybanksy 1.3.5)

`spatial_banksy.build_banksy_matrix` wraps a pinned copy of the BANKSY feature-construction closure of pybanksy 1.3.5 (`sctidy/_vendor/banksy`, GPL-3.0; LICENSE, NOTICE and SOURCE_MANIFEST.json with original and vendored SHA-256 hashes and every extraction change are shipped with it). The vendored code keeps upstream names and numerics; it only uses relative imports, drops imports and functions outside the closure (plotting, Leiden clustering) and rejects plot flags with `NotImplementedError`. External pybanksy (`banksy`, `banksy_utils`), scanpy, leidenalg, igraph, umap, matplotlib and seaborn are not imported at runtime. scTidy conventions are applied only in the adapter, which runs the vendored `initialize_banksy` and `generate_banksy_matrix` on an isolated temporary AnnData and discards their console output.

```python
build_banksy_matrix(data, *, source=None, coordinate_key='spatial', lambda_value, n_neighbors=15,
                    nbr_weight_decay='scaled_gaussian', max_m=1)
```

## Input contract

- Expression is chosen with `source` (`X`, `raw`, `layer:<key>`); `source=None` takes the one source registered as natural-log1p normalized (`layer:lognorm` after `normalize_log1p`), as the other log1p consumers do. BANKSY expects normalised (for example log-normalised) expression of selected features (for example highly variable genes); nothing is normalised or selected here. Subset first, e.g. `data[:, data.var['highly_variable']]` (views are read, not written). Values must be finite real numbers.
- The selected matrix is densified as upstream, and the result has `(max_m + 2) * n_features` dense float64 columns; memory is about `n_obs * n_features * (max_m + 2) * 8` bytes plus upstream intermediates, so restrict features before calling.
- Coordinates: `coordinate_key` (default `'spatial'`, where the scTidy spatial readers store coordinates, as in the other spatial functions) names an `obsm` entry with exactly two finite numeric columns (x, y). All cells form one coordinate frame: there is no per-library graph, so offset or split multi-sample data before calling.
- `n_obs` must exceed `n_neighbors * (max_m + 1)` (the order-m graph uses `n_neighbors * (m + 1)` neighbours, as upstream).
- `nbr_weight_decay='ranked'` requires `max_m=0` (upstream fails with a shape error otherwise). Coincident coordinates that give non-finite weights (zero median nearest-neighbour distance under `scaled_gaussian`, zero distances under the reciprocal decays) are rejected.
- The computation is deterministic (exact ball-tree kNN), so there is no `random_seed`; there is no parallel stage, so there is no `n_jobs`.

## Outputs

A new object of the input type (AnnData or sctidy_object); the input is never modified, so there is no `inplace`, `overwrite` or `key_added` (as for other derived objects such as `aggregate_pseudobulk`). Nothing is saved.

| Slot | Content |
| --- | --- |
| `X` | dense float64 cells x `(max_m + 2) * n_features`: z-scored own expression scaled by sqrt(1 - lambda), then neighbour blocks m = 0..max_m z-scored and scaled so that they share lambda with weights halving per order (2/3 and 1/3 for `max_m=1`), as upstream `concatenate_all` |
| `var_names` | upstream names: `<feature>`, `<feature>_nbr_<m>` |
| `var` | upstream `is_nbr`, `k` (m; -1 for own expression) plus `feature` (source feature ID) |
| `obs` | copy of the input obs |
| `obsm[coordinate_key]` | float64 copy of the coordinates |
| `uns['banksy']` | `source`, `coordinate_key`, `lambda_value`, `n_neighbors`, `nbr_weight_decay`, `max_m`, `n_features`, `backend` |
| `uns['sctidy']['history']` | the call (methods text: BANKSY template with `lambda_value`, `n_neighbors`, `nbr_weight_decay`, `max_m`) |

Constant features give zero columns (upstream 0/0 z-score with `nan_to_num`). All outputs round-trip through `write_h5ad`/`read_h5ad`.

## Downstream chain (existing scTidy functions)

Upstream PCA, UMAP, Leiden/mclust and plotting are not vendored. Use:

```python
from sctidy.spatial.banksy import build_banksy_matrix
from sctidy.pp.dimensionality import run_pca, build_neighbors
from sctidy.clustering.graph_clusters import find_clusters
from sctidy.annotation.label_transfer import transfer_cell_labels

b = build_banksy_matrix(hvg, source='X', coordinate_key='spatial', lambda_value=0.8)
b = run_pca(b, source='X', n_comps=20)
b = build_neighbors(b, route='scanpy', reduction='pca', n_neighbors=15)
b = find_clusters(b, route='scanpy', resolutions=0.5, cluster_prefix='banksy')
# or: b = run_samples_clustering(b, route='scanpy', reduction='pca', resolutions=(...))
labelled = transfer_cell_labels(adata, b, columns=['banksy_scanpy_leiden_res_0_5'])
```

`lambda_value` has no default and must be chosen for the task (the upstream 1.3.5 README cell-typing example uses 0.2). scTidy PCA is centred arpack PCA on the whole BANKSY matrix and the graph is the scTidy kNN graph, so clusters are not expected to equal upstream `pca_umap` + `run_Leiden_partition` results.

## Upstream to scTidy mapping

| pybanksy 1.3.5 | scTidy |
| --- | --- |
| `initialize_banksy(...)` + `generate_banksy_matrix(...)` | `build_banksy_matrix(data, ...)` |
| `adata.X` | `source='X'`; also `source='raw'`, `source='layer:<key>'` |
| `coord_keys=(x, y, obsm_key)` (only `obsm_key` used without plots) | `coordinate_key=obsm_key` |
| `num_neighbours` / `k_geom` | `n_neighbors` |
| `lambda_list` (several lambdas, returns a dict) | one `lambda_value` per call |
| `nbr_weight_decay`, `max_m` | unchanged |
| `plt_edge_hist`, `plt_nbr_weights`, `plt_agf_angles`, `plt_theta`, `plot_std` | not supported (vendored code raises `NotImplementedError`) |
| `variance_balance` | not exposed; upstream default `False` used (see below) |
| `save_matrix`, `verbose` | no autosave; upstream output discarded |
| returned `banksy_dict` (weights, intermediate matrices) | not returned; parameters in `uns['banksy']` |
| `banksy_matrix.var` `is_nbr`, `k` | kept, plus `feature` |
| `banksy_matrix.obsm[coord_keys[2]]` | `obsm[coordinate_key]` |
| `pca_umap`, `run_Leiden_partition`, `run_mclust_partition`, plotting | `run_pca`, `build_neighbors`, `find_clusters` (`route='scanpy'`) / `run_samples_clustering(route='scanpy')`, scTidy plotting |

## Upstream behaviour kept

- `generate_banksy_matrix` passes `variance_balance` positionally into the `center` parameter of `create_nbr_matrix`. With the default `variance_balance=False` the AGF block is computed without neighbourhood mean-centring and PCA variance balancing never runs through this path. scTidy keeps this exact behaviour and does not expose the flag.
- `ranked` decay with `max_m > 0` is unsupported upstream and rejected up front.

## Validation

`tests/spatial/test_banksy_vendor.py` compares the vendored path with the installed pybanksy 1.3.5 on identical synthetic data: neighbour weight graphs (all decays, `max_m` 0-2) are exactly equal, and BANKSY matrices (dense/CSR/CSC/float32 input, AGF on and off, lambda 0, 0.2, 0.5, 0.8, 1) have maximum absolute difference 0. It also checks the runtime import closure, vendored file hashes, non-mutation, validation errors, h5ad round-trip, history/methods text and the chain into scTidy PCA/Leiden. Synthetic only, not a biological validation.

## Reference

Singhal V, Chou N, Lee J, et al. BANKSY unifies cell typing and tissue domain segmentation for scalable spatial omics data analysis. Nat Genet 56, 431-441 (2024). doi:10.1038/s41588-024-01664-3

The Methods text cites this reference for `build_banksy_matrix` (`_methods_registry.REFERENCES['banksy_singhal2024']`).
