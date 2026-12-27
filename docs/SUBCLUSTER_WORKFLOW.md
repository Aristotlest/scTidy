# Subclustering: `find_subclusters` and `rerun_subclustering`

Two functions, two return shapes, matching the R scripts:

- `find_subclusters` clusters the selected groups again on the existing graph and returns the **whole object** with new label columns (Seurat `FindSubCluster`).
- `rerun_subclustering` takes the selected cells as a new object and processes them again as the samples were (normalisation, HVG, scaling, PCA, Harmony, graph, clustering, UMAP of their own) and returns **the subset only**; it lives in `sctidy.workflows.samples_workflow` because it calls the sample workflow. `transfer_cell_labels` maps its labels back to the parent.

Both take explicit `groupby` and non-empty `groups`; `find_subclusters` also needs `resolutions`, `rerun_subclustering` builds the `run_samples_clustering` grid when they are not given. Several groups are merged into one target cell set and clustered together, in the parent's order. String and numeric labels are not coerced (`1` and `'1'` are different groups); bool, blank, missing and absent groups are rejected, and missing values in `groupby` are never selected. Neither function picks cell types; resolutions are the caller's grid, and `default_resolution='stability'` only chooses the active identity among the resolutions already computed. `annotate_subclusters_by_similarity` runs the full level-3 workflow (subclustering, reference similarity against state-level reference profiles and state calls) and writes the result columns back onto the object. `sctidy_object.find_subclusters`, `sctidy_object.rerun_subclustering` and `sctidy_object.annotate_subclusters_by_similarity` delegate to these functions; AnnData in gives AnnData out, a wrapper in gives a wrapper out.

## find_subclusters

```python
from sctidy.clustering.subcluster import find_subclusters
adata = find_subclusters(adata, groupby='seurat_clusters', groups=['3'], resolutions=[0.3, 0.6])
# adata.obs['subcluster_seurat_leiden_igraph_res_0_3']: '3_1', '3_2', ... for cluster 3; other cells keep their label
```

`find_subclusters(data, *, groupby, groups, resolutions, route=None, cluster_method=None, leiden_method=None, graph_key=None, cluster_prefix='subcluster', random_seed=0, overwrite=False, default_resolution=None, inplace=False)`.

The selected cells are cut from the existing graph as the exact induced subgraph, and `find_clusters` runs once on it for all resolutions. No graph is rebuilt and the embedding is not recomputed. `route`, `cluster_method` and `leiden_method` follow the workflow profile like `find_clusters`: under the default `'sctidy'` profile this is the Seurat SNN graph (`graph_key='snn'`) with igraph Leiden; `'seurat_default'` uses Louvain; `route='scanpy'` uses the Scanpy neighbors graph (`graph_key='neighbors'`) with Scanpy Leiden. On the Seurat route this is `FindSubCluster`: `FindClusters` on `graph[cells, cells]` with seed 0, labels pasted as `<cluster>_<sub>`. `graph_key` names a different existing graph; the full graph, including unselected cells, is validated first.

`default_resolution` sets the active identity (`uns['sctidy']['defaults']['idents']`): `None` leaves it unchanged, a positive number selects the resolution column matching that resolution (within 1e-10) and `'stability'` selects the stability-centre column, the resolution with the highest median pairwise adjusted Rand index among the resolution columns (ties go to the later column; at least three resolution columns and at least two clusters are required). The choice is recorded in `uns['sctidy']['subcluster']['resolution_selection']` (`method`, `selected`, `selected_resolution`, `n_resolutions`, and for stability `median_ari` and the `ari_matrix`).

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

## annotate_subclusters_by_similarity

```python
from sctidy.workflows.subcluster_annotation import annotate_subclusters_by_similarity
adata = annotate_subclusters_by_similarity(
    adata, groupby='celltype', groups=['Podocyte'], reference=state_reference, support=support)
# adata.obs['Podocyte_state']: state call per Podocyte cell ('uncertain' when weak); NaN elsewhere
# adata.obs['Podocyte_state_subcluster']: subcluster labels at the stability-centre resolution
# adata.obs['Podocyte_state_score']: per-cell score (similarity margin between the called and runner-up state)
```

This is the level-3 workflow: the target cell types are subclustered on their own (`rerun_subclustering` with `default_resolution='stability'` unless `resolutions` or another `default_resolution` is given), each subcluster is scored against the state-level reference profiles with `estimate_reference_similarity`, and the subcluster calls come from `annotate_by_similarity`. Each cell inherits the call of its subcluster; a weak call becomes `'uncertain'`. The score is the margin between the called state and the runner-up state for that cell.

The function returns a copy of the input by default (`inplace=True` writes into the input and returns it) with three new obs columns: `<target>_state`, `<target>_state_subcluster` and `<target>_state_score` (the target is the group label, or the labels joined by `+`). Cells outside the target get missing values. The names can be changed with `state_column`, `subcluster_column` and `score_column`. `uns['sctidy']['subcluster_annotation']` records the groupby, groups, columns, selected resolution and its `resolution_selection` record, the per-resolution summary and ARI matrix, the subcluster annotation table, the state list and the parameters. Nothing is written to disk; save the object explicitly.

## What is kept

The parent is never modified, and the child shares no mutable metadata with it. `uns['sctidy']['subcluster']` records `groupby`, `groups`, cell IDs, the route, counts source, batch column, Harmony status, label columns and seed; `uns['sctidy']['workflows']` holds the `run_samples_integration` and `run_samples_clustering` records of the child.

R `run_seurat_subclustering` also reprocesses the subset from counts and integrates it by sample, with fixed choices of its own: vst on all selected cells without a per-sample consensus, ScaleData without regression, `dims = 1:20`, resolutions 0.1-0.5 and Leiden (algorithm 4). `rerun_subclustering` uses the choices of the sample workflow instead, so the child matches the parent's processing; pass `vars_to_regress=[]`, `dims=20` or `resolutions` to change them. R `find_seurat_subclusters` calls `FindNeighbors` on the whole object and then `FindSubCluster`; `find_subclusters` takes the graph already on the object and does not rebuild it.

## annotate_celltype_subclusters

`annotate_celltype_subclusters(adata, *, groupby=None, celltypes=None, invert=False, reference, support, ...)` (`sctidy.workflows.subcluster_annotation`, top-level export and `sctidy_object` method) runs `annotate_subclusters_by_similarity` once per selected cell type label (all labels when `celltypes` is `None`; the complement of `celltypes` when `invert=True`) and returns one `sctidy_dict` `{celltype: sctidy_object}` followed by the aggregate tables `summary`, `annotations`, `resolution_summary`, `resolution_ari` and `cell_states`. Each object holds only that cell type's cells, the original obs columns plus `<ct>_state`, `<ct>_state_subcluster` and `<ct>_state_score`, and its own `uns['sctidy']['subcluster_annotation']` record (`similarity` for the selected resolution, `similarities` per resolution column, `annotations`, `selected_column`, `resolution_summary`, `ari_matrix`, `parameters`, ...). The aggregate tables are assembled inside the function from the per-celltype records (`summary` one row per cell type, `annotations` and `resolution_summary` concatenated with a leading `celltype` column, `resolution_ari` long table of every resolution pair, `cell_states` one row per input cell indexed by `cell_id`); a selected cell type label equal to one of those keys raises `ValueError`. The input is never modified. Nothing is written to disk.
## plot_subcluster_similarity

`plot_subcluster_similarity(result, *, celltypes=None, reference_types=None, ncol=None, ...)` (`sctidy.workflows.subcluster_annotation`, top-level export) takes the `sctidy_dict` returned by `annotate_celltype_subclusters` (the aggregate table entries are ignored) and draws each object's `uns['sctidy']['subcluster_annotation']['similarity']` matrix as one heatmap panel per cell type. Columns default to the reference types called or ranked second in that object's `annotations[selected_column]` (ordered by column maximum); rows are the selected-resolution subclusters. Returns a `matplotlib.figure.Figure`; no file is written unless `save` is given.
