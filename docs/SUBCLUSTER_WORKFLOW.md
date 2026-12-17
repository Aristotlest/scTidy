# Subclustering: `find_subclusters` and `rerun_subclustering`

Two functions, two return shapes, matching the R scripts:

- `find_subclusters` clusters the selected groups again on the existing graph and returns the **whole object** with new label columns (Seurat `FindSubCluster`).
- `rerun_subclustering` takes the selected cells as a new object and processes them again as the samples were (normalisation, HVG, scaling, PCA, Harmony, graph, clustering, UMAP of their own) and returns **the subset only**; it lives in `sctidy.workflows.samples_workflow` because it calls the sample workflow. `transfer_cell_labels` maps its labels back to the parent.

Both take explicit `groupby` and non-empty `groups`; `find_subclusters` also needs `resolutions`, `rerun_subclustering` builds the `run_samples_clustering` grid when they are not given. Several groups are merged into one target cell set and clustered together, in the parent's order. String and numeric labels are not coerced (`1` and `'1'` are different groups); bool, blank, missing and absent groups are rejected, and missing values in `groupby` are never selected. Neither function picks cell types or resolutions. `sctidy_object.find_subclusters` and `sctidy_object.rerun_subclustering` delegate to these functions; AnnData in gives AnnData out, a wrapper in gives a wrapper out.

## find_subclusters

```python
from sctidy.clustering.subcluster import find_subclusters
adata = find_subclusters(adata, groupby='seurat_clusters', groups=['3'], resolutions=[0.3, 0.6])
# adata.obs['subcluster_seurat_leiden_igraph_res_0_3']: '3_1', '3_2', ... for cluster 3; other cells keep their label
```

`find_subclusters(data, *, groupby, groups, resolutions, route=None, cluster_method=None, leiden_method=None, graph_key=None, cluster_prefix='subcluster', random_seed=0, overwrite=False, inplace=False)`.

The selected cells are cut from the existing graph as the exact induced subgraph, and `find_clusters` runs once on it for all resolutions. No graph is rebuilt and the embedding is not recomputed. `route`, `cluster_method` and `leiden_method` follow the workflow profile like `find_clusters`: under the default `'sctidy'` profile this is the Seurat SNN graph (`graph_key='snn'`) with igraph Leiden; `'seurat_default'` uses Louvain; `route='scanpy'` uses the Scanpy neighbors graph (`graph_key='neighbors'`) with Scanpy Leiden. On the Seurat route this is `FindSubCluster`: `FindClusters` on `graph[cells, cells]` with seed 0, labels pasted as `<cluster>_<sub>`. `graph_key` names a different existing graph; the full graph, including unselected cells, is validated first.

Each resolution writes one categorical column named like `find_clusters` (`<cluster_prefix>_<route>_<method>_res_<r>`). Selected cells get `<target>_<k>`, where the target is the group label, or the selected labels joined by `+` when several groups are clustered together; all other cells keep their `groupby` label. In the categories the subclusters take the place of the target group. A subcluster label that already names another group raises. Existing columns raise unless `overwrite=True`. The function returns a copy by default; `inplace=True` writes into the input. `uns['sctidy']['cluster_columns']` records each column with `subcluster_of`, and `uns['sctidy']['subcluster']` records the groups, the number of selected cells, the route, the graph and the seed.

At least two cells must be selected and the induced graph must have edges. Isolated cells stay isolated; no edges are added.

## rerun_subclustering

```python
from sctidy.workflows.samples_workflow import rerun_subclustering
from sctidy.annotation.label_transfer import transfer_cell_labels
sub = rerun_subclustering(adata, groupby='celltype', groups=['PT'], resolutions=[0.5, 0.6])
# sub.obsm['X_umap'] is the UMAP of the PT cells alone; labels in sub.obs['seurat_leiden_igraph_res_0_5'], ...
adata = transfer_cell_labels(adata, sub, columns=['seurat_leiden_igraph_res_0_5'],
                             output_column='PT_sub', fallback_column='celltype')
```

The selected cells are taken out of the parent without its processing results: the normalised and scaled layers, HVG columns, PCA, Harmony, UMAP and other embeddings, graphs, loadings and the cluster columns registered in `uns['sctidy']['cluster_columns']` (other than `groupby`) are removed, with their records. Counts and other layers, obs/var metadata, `raw`, `obsm['spatial']`, the workflow, the source registry and the history stay. The cells then run through the sample workflow:

1. `run_samples_integration`: normalisation into `layers['lognorm']`, HVGs, scaling into `layers['scaled']`, PCA with `n_comps=min(50, n_cells - 1, n_hvg - 1)`, and R harmony with Seurat HarmonyIntegration settings across `batch_column` into `obsm['X_pca_harmony']`. With one batch among the selected cells Harmony is skipped with a warning and `X_pca_harmony` is a copy of `X_pca`.
2. `run_samples_clustering` on `X_pca_harmony` (`dims` leading dimensions): graph, one label column per resolution, `obsm['X_umap']` and the active identity.

Every argument left `None` follows the workflow (`set_workflow`) as in those two functions. Under the default `'sctidy'` workflow this is the Seurat route: LogNormalize, Seurat vst HVGs (split-layer consensus across `batch_column`), ScaleData regressing `pct_mt`, SNN graph, igraph Leiden and Seurat RunUMAP; `'seurat_default'` clusters with Louvain; `'scanpy_default'` uses the Scanpy route (dispersion HVGs on the log data, `scale` without regression, Scanpy neighbours, Leiden and UMAP). HVGs, PCs, the graph and the UMAP therefore describe the selected cells only, and the child is processed like its parent. `batch_column=None` uses the batch column the parent was integrated with (`run_samples_integration` record), else `'sample_id'`; `source=None` uses the counts source of that record, else the registered raw-counts source.

Outputs keep the standard names, so plotting, markers and `rerun_umap` work on the child as on any integrated object. A label column that already exists in the child, for example when `groupby` is itself a cluster column with the same name, raises; pass `cluster_prefix`. At least four cells must be selected.

## What is kept

The parent is never modified, and the child shares no mutable metadata with it. `uns['sctidy']['subcluster']` records `groupby`, `groups`, cell IDs, the route, counts source, batch column, Harmony status, label columns and seed; `uns['sctidy']['workflows']` holds the `run_samples_integration` and `run_samples_clustering` records of the child.

R `run_seurat_subclustering` also reprocesses the subset from counts and integrates it by sample, with fixed choices of its own: vst on all selected cells without a per-sample consensus, ScaleData without regression, `dims = 1:20`, resolutions 0.1-0.5 and Leiden (algorithm 4). `rerun_subclustering` uses the choices of the sample workflow instead, so the child matches the parent's processing; pass `regress_variables=[]`, `dims=20` or `resolutions` to change them. R `find_seurat_subclusters` calls `FindNeighbors` on the whole object and then `FindSubCluster`; `find_subclusters` takes the graph already on the object and does not rebuild it.
