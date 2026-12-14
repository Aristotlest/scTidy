# What scTidy adds for everyday analysis

scTidy ports Seurat, Bioconductor and Scanpy methods with tested agreement
([BENCHMARKS](BENCHMARKS.md)). On top of the ports it adds functions that are
not part of Seurat or Scanpy: they do in one call what usually takes a loop,
a helper script or a second package, and they record what they did. This page
lists them by task. Every function is also a method of `sctidy_object` (one
sample) or `sctidy_dict` (`{sample_id: object}`), so the calls chain.

The column "Usually" describes common practice in Seurat 6 and Scanpy; it is
not a list of everything those packages can do.

## Many samples as one dict

| Task | scTidy | Usually |
| --- | --- | --- |
| Find and read all samples | `st.find_sample_paths("data", platform="10x_chromium").load_samples(...)` → `{sample_id: object}` | a loop over folders with `Read10X` + `CreateSeuratObject`, or `sc.read_10x_mtx` |
| Score and remove doublets per sample | `samples.remove_doublets_scdblfinder()` | scDblFinder through a `SingleCellExperiment` conversion, per sample |
| QC with per-sample MAD thresholds, tables and before/after plots | `samples.run_qc_report()` → dict with `obj_filtered`, `thresholds`, `summary_table`, `plots` | thresholds computed by hand (e.g. `scater::isOutlier`), then `subset` and separate plots |
| Ambient RNA per sample (SoupX) | `filtered.remove_ambient_rna(raw)` | `SoupChannel` + `autoEstCont` + `adjustCounts` per sample in R |
| Merge, normalise, variable genes, scale, PCA, Harmony | `filtered.run_samples_integration()` | `merge`, `NormalizeData`, `FindVariableFeatures`, `ScaleData`, `RunPCA`, `RunHarmony` |
| Keep sex-linked genes out of the variable genes | `run_samples_integration(exclude_sex_genes=True)`; the list is `st.sex_genes()` (chrY genes plus `XIST`/`TSIX`; `species="mouse"`) | a gene list collected and removed by hand |
| Neighbour graph, clusters at resolutions 0.1-0.9, UMAP | `integrated.run_samples_clustering(reduction="pca_harmony", dims=30)` | `FindNeighbors`, `FindClusters` in a loop, `RunUMAP` |
| One step's record from every sample as a table | `clustered.tidy_records("qc_filter.thresholds")` | collected from each object by hand |
| Save and reload all samples | `filtered.write_h5ad("out/filtered")`, `st.read_h5ad_dict("out/filtered")` | one file per object, written and read in a loop |

The calls are the same for one sample and for many; see the
[quick start](../README.md#run-it).

## Seurat or Scanpy defaults with one switch

`obj.set_workflow("seurat_default")` or `"scanpy_default"` makes every routed
function (variable genes, neighbours, clustering, markers, ...) follow the
defaults of that package; `"sctidy"` is the default. `st.params("find_clusters")`
shows each parameter with its description and the value it takes under each
workflow.

## Expression sources found for you

Functions that need raw counts or log-normalised values take `source=None` and
read the kind of each matrix from the object: `"layer:counts"` (else `X`) for
counts, and the one log1p layer for normalised values (`"layer:lognorm"` after
`normalize_log1p`, `"layer:data"` from a Seurat RDS). Several candidates or none
raise an error that says what to pass. See
[Expression sources](../README.md#expression-sources-sourcenone).

## Clusters, markers and labels

| Task | scTidy | Usually |
| --- | --- | --- |
| Choose a resolution | `clustered.plot_clustree()` (clustering tree, as R `clustree`); `clustered.plot_clustree_overlay(...)` on the UMAP | the R package clustree; Scanpy has no built-in clustering tree |
| Markers with filtering, top genes and plot data | `clustered.find_all_cluster_markers(groupby=...)` → `all_markers`, `top_markers`, `dot_plot`, `heatmap`, optional per-sample consistency | `FindAllMarkers`, then filtering, `top_n` and plot input by hand |
| Name clusters and keep the reasons | `clustered.annotate_cells_manual(groupby=..., mapping={...}, column="cell_type", evidence={...})` | `RenameIdents` or a dict mapped onto `obs` |
| Re-analyse selected clusters | `clustered.rerun_subclustering(groupby=..., groups=[...], ...)` | `subset` and the whole workflow again |
| Order groups in every plot | `obj.set_group_order("cell_type", [...])` | factor levels or categories set by hand |

`annotate_cells_manual` writes the label column and stores the mapping table and
the evidence for each group in the object. Groups left out of `mapping` become
`"Uncertain"` (or NA, or keep their label, or raise), so no cluster is labelled
silently:

```python
annotated = clustered.annotate_cells_manual(
    groupby="seurat_leiden_igraph_res_0_5",
    mapping={"0": "T cell", "1": "B cell", "2": "Monocyte"},
    evidence={"0": "CD3E, IL7R", "1": "MS4A1, CD79A", "2": "LYZ, CD14"},
    column="cell_type",
)
annotated.plot_cell_type_percentage(groupby="sample_id", cell_type_column="cell_type")
```

## Plots as data first

Each plot has a `prepare_*` function that returns the plotted table, and a
`plot_*` method that draws it: `prepare_dotplot` / `plot_dotplot`,
`prepare_sc_violin`, `prepare_umap`, `prepare_cell_type_percentage`,
`prepare_clustree`. The table can be checked or exported before drawing, and
`obj.plot_dotplot(...)` does both steps. `plot_qc_overview` and
`plot_cell_type_percentage` reproduce common R figure scripts.

## Metadata like dplyr

`filter`, `mutate`, `select`, `arrange`, `count`, `group_by` + `summarise`,
`join`, `separate`, `unite`, `slice_sample` and `peek` work on cell metadata, with
the cells following:

```python
obj.filter("nCount_RNA > 1000").count("sample_id", "cell_type", prop=True)
```

In R this needs the tidyseurat package; in Scanpy, pandas calls on `adata.obs`
and a separate subset of the AnnData. See the
[R → scTidy cheat sheet](TIDY_VERBS.md).

## A record of every step

| Task | scTidy |
| --- | --- |
| Methods paragraph with versions and references | `st.methods_text(obj)` or `st.methods_text(session=True)` |
| Every call with its parameters as a table | `obj.get_history()` |
| Where each cell went (kept, QC, doublet) | `obj.summarize_cell_retention(sample_column="sample_id")` |
| Record a Scanpy call in the same history | `obj.native(sc.pp.scale, max_value=10)` |

Seurat keeps a command log in `obj@commands`; neither Seurat nor Scanpy writes
a Methods paragraph from it. See [ANALYSIS_HISTORY](ANALYSIS_HISTORY.md).

## Reading and convenience

| Task | scTidy |
| --- | --- |
| Read a Seurat `.rds`/`.RData` in Python | `st.read_sc_object("pbmc.rds")` (converted through a local Rscript and cached as h5ad) |
| Rename Ensembl IDs to symbols offline | `st.convert_gene_ids_to_symbol(obj, species="human")` |
| Use every function by its bare name | `st.load_all_functions(globals())` |
| Save any Python object for later | `st.save_session(results, "work.session.gz")`, `st.load_session(...)` |
