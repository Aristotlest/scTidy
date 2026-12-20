# Sample integration and clustering workflow

`sctidy.workflows.samples_workflow` provides two one-call wrappers: `run_samples_integration`, whose
`route='seurat'` route mirrors the R helper `run_seurat_integration()` (`run_seurat_integration.R`,
Seurat 6.0.1) and whose `route='scanpy'` route uses the Scanpy preprocessing defaults, and `run_samples_clustering`, whose
`route='seurat'` route mirrors `run_seurat_clustering()` (`run_seurat_clustering.R`) and whose
`route='scanpy'` route is the one-step scanpy route (private `sc_clustering._run_clustering`). Each wrapper only calls existing public scTidy functions with fixed
arguments; no step is reimplemented, so the numerical behaviour and validation status of every step is
that of the underlying function (see [VALIDATION.md](VALIDATION.md)). The wrappers themselves have not
been compared end to end with the R scripts.

The Python name `run_seurat_integration` is already used by the Seurat 6.0.1 `IntegrateLayers`
CCA/RPCA port ([SEURAT_INTEGRATION.md](SEURAT_INTEGRATION.md)); the R integration helper therefore maps
to `run_samples_integration`.

```python
from sctidy.qc.doublets import remove_doublets_scdblfinder
from sctidy.workflows.samples_workflow import run_samples_integration, run_samples_clustering

cleaned = remove_doublets_scdblfinder({'s1': a1, 's2': a2}, library_column='sample_id')   # sctidy_dict
adata = run_samples_integration(cleaned, source='layer:counts')
adata = run_samples_clustering(adata, reduction='pca_harmony', dims=30, default_resolution=0.5)
# Scanpy route: scanpy neighbours, Leiden and UMAP
adata = run_samples_clustering(adata, route='scanpy', dims=30, default_resolution=0.5)
```

With `source=None`, all samples must resolve to the same counts source.
After merging, the validated counts used for normalization are recorded
on the result so `aggregate_pseudobulk` can find them. An explicit source
registered as a different kind in any input is excluded from that automatic
registration. Keep counts outside the `lognorm` and `scaled` output layers.
Repeated slide IDs are renamed in both `uns['spatial']` and the recorded
library column, including when that column has been renamed.

## `run_samples_integration`

| Step | R script | scTidy call |
|---|---|---|
| merge | `merge(add.cell.ids = names)` | mapping input is concatenated; cell names become `<sample>_<cell>` with more than one sample; the key is written to `batch_column` |
| `pct_mt` (only if absent) | `PercentageFeatureSet(pattern = mitochondrial_pattern)` | 100 x matched / total counts of `source` (Python `re.search`; NaN at zero totals); the pattern follows the recorded species (`^MT-` human, `^mt-` mouse; see `set_species`) |
| normalisation | `NormalizeData` | `normalize_log1p(route='seurat', target_sum=1e4)` into `layers['lognorm']` |
| variable features | `FindVariableFeatures('vst', nfeatures)` on split layers | `select_highly_variable(route='seurat', n_top_genes=n_top_genes)` on counts; with several batches `batch_column` and `batch_combine='seurat'` (split-layer consensus) |
| exclusion | `setdiff(VariableFeatures, exclude_genes)` | genes in `exclude_genes` are unmarked in `var['highly_variable']` |
| cell cycle (off by default) | `CellCycleScoring` with `cc.genes.updated.2019` (mouse: its MGI one-to-one orthologs, `CC_GENES_2019_MOUSE`) | `score_cell_cycle(source='layer:lognorm')` split by batch when there are several; fewer than 5 matched S or G2M genes warn and skip; `S_Score`, `G2M_Score` are added to the regression |
| scaling | `ScaleData(vars.to.regress, features = VariableFeatures)` | `scale_data(route='seurat', vars_to_regress=..., mask_var='highly_variable', max_value=10)` into `layers['scaled']`; missing regression variables warn and are dropped |
| PCA | `RunPCA(npcs = min(50, n_cells - 1, n_hvg - 1), seed.use)` | `run_pca(source='layer:scaled', mask_var='highly_variable', n_comps=...)` |
| Harmony | `IntegrateLayers(HarmonyIntegration, lambda)` | `run_harmony(backend='harmony_r', lamb=harmony_lambda, max_iter_kmeans=20, epsilon_cluster=1e-5, epsilon_harmony=1e-2)` into `obsm['X_pca_harmony']` |
| single batch | warning, `harmony` copied from `pca` | warning, `obsm['X_pca_harmony']` is a copy of `obsm['X_pca']` |

Differences from the R script:

- PCA uses scTidy `run_pca` (an exact decomposition), not irlba; PCs agree up to sign and solver
  tolerance, not bitwise.
- Harmony reads the PCA embedding directly; the R script's layer splitting and `JoinLayers`
  bookkeeping have no AnnData equivalent.
- Cell-cycle score columns are named `S_Score`/`G2M_Score` (R `S.Score`/`G2M.Score`).
- There is no `mitochondrial_pattern` argument: the pattern follows the species recorded on the
  samples (`set_species`; `load_samples` records it), which must agree across samples.
- The R script's optional scDblFinder step is not part of the wrapper (removed 2026-12-07): call
  `remove_doublets_scdblfinder` on the samples first and pass its `sctidy_dict`. The former
  `run_doublet_detection`, `min_cells_for_doublet` and `scdblfinder_arguments` raise `TypeError`.
- Nothing is saved and no plots are drawn.

### `route='scanpy'`

The table above is the Seurat route (`route='seurat'`, Seurat 6.0.1). `route='scanpy'` swaps three
steps for the Scanpy defaults and keeps the rest (merge, `pct_mt`, exclusion, PCA, Harmony):

| Step | `route='scanpy'` |
|---|---|
| normalisation | `normalize_log1p(route='scanpy', target_sum=1e4)`: Scanpy `normalize_total` + `log1p` |
| variable features | `select_highly_variable(route='scanpy')` on `layer:lognorm` (Scanpy's dispersion rule); with several batches Scanpy's per-batch rule (`batch_combine='scanpy'`) |
| scaling | `scale_data(route='scanpy', max_value=10)`: Scanpy `scale`, no regression |

`vars_to_regress` then defaults to none, and regression variables or `run_cell_cycle=True` with
`route='scanpy'` raise. `route=None` (default) follows the workflow (`set_workflow`; for a sample
mapping, the workflow its samples share), so one profile choice routes the whole chain:

```python
from sctidy import load_samples

WORKFLOW = 'scanpy_default'        # or 'sctidy' (default), 'seurat_default'
integrated = (load_samples(paths, platform='10x_chromium')
              .set_workflow(WORKFLOW)
              .remove_doublets_scdblfinder(library_column='sample_id')
              .run_qc_report()['obj_filtered']
              .run_samples_integration(source='layer:counts'))
clustered = integrated.run_samples_clustering(reduction='pca_harmony', dims=30,
                                              default_resolution=0.5)
```

Harmony is the same R harmony port on both routes (Scanpy itself has no Harmony default;
`sc.external.pp.harmony_integrate` wraps harmonypy).

## `run_samples_clustering`

The Python name was `run_seurat_clustering` up to scTidy 0.3.3; it was renamed (2026-12-08) when
the Scanpy route was added, and the old name was removed.

### `route='seurat'` (default)

`build_neighbors(route='seurat', reduction, dims, n_neighbors=min(20, n_cells - 1))`,
`find_clusters(route='seurat', random_seed)` over every resolution and `run_seurat_umap(n_neighbors=min(30, n_cells - 1),
min_dist=umap_min_dist, random_seed)`. Dimensions beyond the reduction width are dropped with a warning
and fewer than two remaining raise, as in R. The resolution grid is built from
`resolution_start`/`resolution_end`/`resolution_step` exactly like the R script (rounded to 12 digits);
`resolutions=` gives an explicit list instead.

`cluster_method` selects the Seurat `FindClusters` algorithm: `'louvain'` (algorithm 1, as in
the R script), `'louvain_mlr'` (2), `'slm'` (3) or `'leiden'` (4, Seurat `RunLeiden`;
`leiden_method='igraph'`: weighted SNN, columns `seurat_leiden_igraph_res_<r>`; or
`'leidenbase'`, Seurat's own default, which needs leidenalg). `method`, `cluster_method` and
`leiden_method` left `None` follow the workflow profile (`set_workflow`): `'sctidy'` (default) runs
Leiden with `leiden_method='igraph'`, `'seurat_default'` runs Louvain as the R script does, and
`'scanpy_default'` takes the scanpy route. Label columns use the `find_clusters(route='seurat')` names
`[<cluster_prefix>_]seurat_<cluster_method>_res_<r>` (e.g. `seurat_leiden_igraph_res_0_5`) rather than R
`RNA_snn_res.0.5`. AnnData has no Seurat `Idents`; the active
identity is stored as the scTidy default (`uns['sctidy']['defaults']['idents']`, see
`sctidy_object.set_idents`). As after `FindClusters` it is the last resolution, or the
`default_resolution` column; a `default_resolution` that matches no resolution warns, as in R.

The kNN search is Seurat's Annoy search (`nn.method = 'annoy'`, the same neighbours as Seurat); UMAP coordinates are computed with umap-learn
and are not bitwise uwot output.

### `route='scanpy'`

The private `sc_clustering._run_clustering` on the leading `dims` columns of the same reduction (`n_pcs=dims`
after the same width check): scanpy neighbours (`n_neighbors`, default `min(15, n_cells - 1)`) in
`obsp['connectivities']`/`obsp['distances']`, the `cluster_method` partition for every resolution,
and scanpy UMAP (`umap_min_dist` default 0.5, `spread` default 1.0) in `obsm['X_umap']`.
`cluster_method` is `'leiden'` (default, igraph Leiden), `'leiden_leidenalg'` (scanpy's own default
Leiden flavor, leidenalg), `'louvain'` (igraph multilevel Louvain, resolution and seed honoured) or
`'louvain_vtraag'` (scanpy's own default Louvain flavor, the `louvain` package). Label columns are
`[<cluster_prefix>_]scanpy_<cluster_method>_res_<r>`. The
result equals a direct `_run_clustering` call with the same arguments (tested). The seed is
`random_seed=42`, and the active identity is set as in the Seurat route (last resolution or
`default_resolution`) without an extra identity column. `run_clustering` was public until
2026-12-09; for other graph or UMAP keys call `build_neighbors`, `find_clusters` (both
`route='scanpy'`) and `run_scanpy_umap` directly. `n_neighbors` and `spread` apply to this
route only and raise with `route='seurat'`; `cluster_method` names valid for one route only raise
on the other route.

## Another UMAP layout without reclustering

`random_seed` of `run_samples_clustering` seeds the graph, the clustering and the UMAP together, so
rerunning the workflow with another seed for a different UMAP layout can also change the cluster
labels. `rerun_umap(data, random_seed=7)` (also `obj.rerun_umap(...)` and, per sample,
`samples.rerun_umap(...)`) recomputes only the UMAP: it finds the call that wrote
`obsm['X_<umap_key>']` in the analysis history (`run_samples_clustering` of either route,
`run_seurat_umap`, `run_scanpy_umap` or an earlier `rerun_umap`) and repeats it on the same input
(the reduction for the Seurat route, the scanpy neighbour graph for the Scanpy route) with the
recorded arguments, changing only `random_seed` and, when given, `min_dist`/`spread`. Graphs and
labels are not touched. With the recorded seed it reproduces the UMAP; with seed 7 it gives the
UMAP that `run_samples_clustering(..., random_seed=7)` would give (tested for both routes).
`key_added='umap_seed7'` keeps both layouts. It raises when no recorded call wrote the UMAP (for
example one imported with a Seurat object), when another function wrote it last, or when the
reduction or graph was rebuilt after it; `run_seurat_umap` or `run_scanpy_umap` with explicit
arguments then apply.

## Records

Both functions are non-mutating by default (`inplace=False`), return the input type, and record their
configuration in `uns['sctidy']['workflows'][<function>]`. Each call is one analysis-history step, so
`methods_text()` describes the wrapper with its key parameters.
