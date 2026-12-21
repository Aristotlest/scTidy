# What scTidy adds for everyday analysis

scTidy ports Seurat, Bioconductor and Scanpy methods with tested agreement
([BENCHMARKS](BENCHMARKS.md)). On top of the ports it adds functions that are
not part of Seurat or Scanpy: they do in one call what usually takes a loop,
a helper script or a second package, and they record what they did. This page
lists them by task. Most functions are also methods of `sctidy_object` (one
sample) or `sctidy_dict` (`{sample_id: object}`), so the calls chain. The
examples use `import sctidy as st` for the functions at the package root and
bare names for the rest, which `st.load_all_functions(globals())` makes
available.

The column "Usually" describes common practice in Seurat 6 and Scanpy; it is
not a list of everything those packages can do. Ported methods (Harmony,
SingleR, Monocle, CellChat, limma, DESeq2, ...) are listed in
[FUNCTIONS](FUNCTIONS.md), not here.

## Many samples as one dict

| Task | scTidy | Usually |
| --- | --- | --- |
| Find and read all samples | `st.find_sample_paths("data", platform="10x_chromium").load_samples(...)` → `{sample_id: object}` | a loop over folders with `Read10X` + `CreateSeuratObject`, or `sc.read_10x_mtx` |
| Read several Seurat files into one dict | `st.read_sc_objects({"ctrl": "ctrl.rds", "treat": "treat.rds"})` | `readRDS` in a loop; in Python, one conversion per file |
| Score and remove doublets per sample | `samples.remove_doublets_scdblfinder(library_column='sample_id')` | scDblFinder through a `SingleCellExperiment` conversion, per sample |
| QC with per-sample MAD thresholds, tables and before/after plots | `samples.run_qc_report()` → dict with `obj_filtered`, `thresholds`, `summary_table`, `plots` | thresholds computed by hand (e.g. `scater::isOutlier`), then `subset` and separate plots |
| The same MAD filter on every sample, without the report | `run_qc_list(samples)`; a sample that would lose every cell is named after all samples are tried | a loop around `isOutlier` + `subset` |
| Ambient RNA per sample (SoupX) | `filtered.remove_ambient_rna(raw)` | `SoupChannel` + `autoEstCont` + `adjustCounts` per sample in R |
| Merge, normalise, variable genes, scale, PCA, Harmony | `filtered.run_samples_integration()` | `merge`, `NormalizeData`, `FindVariableFeatures`, `ScaleData`, `RunPCA`, `RunHarmony` |
| Keep sex-linked genes out of the variable genes | `run_samples_integration(exclude_sex_genes=True)`; the list is `st.sex_genes()` (chrY genes plus `XIST`/`TSIX`; `species="mouse"`) | a gene list collected and removed by hand |
| Neighbour graph, clusters at resolutions 0.1-0.9, UMAP | `integrated.run_samples_clustering(reduction="pca_harmony", dims=30)` | `FindNeighbors`, `FindClusters` in a loop, `RunUMAP` |
| Any per-sample step, then keep chaining | `samples.map(st.normalize_log1p)`; `samples.pick_sub_dict(["s1", "s2"])` | `lapply` or a dict comprehension |
| Remove cells already used in subset objects | `subtract_cells_from_samples(samples, subsets)`; unmatched subset cell names are reported | `setdiff` on cell names by hand |
| One step's record from every sample as a table | `clustered.tidy_records("qc_filter.thresholds")` | collected from each object by hand |
| Save and reload all samples | `filtered.write_h5ad("out/filtered")`, `st.read_h5ad_dict("out/filtered")` | one file per object, written and read in a loop |
| Cell Ranger for many samples | `st.run_omics_workflow_batch(st.find_fastq_paths("fastq", platform="10x_chromium"), platform="10x_chromium", output_dir="out", run=True, ...)`; every sample is planned before any run starts, and `run=False` only plans | a shell loop over `cellranger count` |
| RNA velocity layers for all samples | `obj.add_velocity_layers_from_loom(st.find_loom_paths("velocyto"))` | one `scv.read` per loom, barcodes matched to the object by hand |
| RNA velocity on several datasets | `run_velocity_batch({"d1": obj1, "d2": obj2})` → `{dataset_id: result}` | scVelo in a loop |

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

## QC you can look at before cells go

| Task | scTidy | Usually |
| --- | --- | --- |
| See what a filter would remove, without removing it | `obj.preview_qc(batch_column="sample_id")` (MAD) or `preview_qc(method="fixed", thresholds={...})` → thresholds and counts per batch | thresholds computed and cells counted by hand |
| Mark failing cells first, remove them in a separate step | `obj.flag_sc_qc(...)` adds `qc_flag` / `qc_review`; `.filter_flagged_cells()` removes only those | `subset` at once |
| QC distributions with the cutoffs, and scatters, in one row | `obj.plot_qc_overview(batch_column="sample_id")` | `VlnPlot` and `FeatureScatter`, or `sc.pl.violin` and `sc.pl.scatter`, with cutoff lines added by hand |
| Before/after scatter of a filter | `plot_qc_scatter(table, facet_column=...)` | two plots made separately |
| QC failures and doublets per sample and cell type | `obj.summarize_celltype_qc(sample_column="sample_id", cell_type_column="cell_type")` | counted by hand |
| Where each cell went (kept, QC, doublet) | `obj.summarize_cell_retention(sample_column="sample_id")` | counted by hand |
| Mark rarely detected genes without dropping them | `obj.mark_low_expression(min_cells=3)` adds a `var` column | `min.cells` in `CreateSeuratObject` or `sc.pp.filter_genes`, which remove the genes |
| List input problems before the analysis | `obj.check_sc_input(sample_column="sample_id")` → a table of issues; the object is not changed | found when a later step fails |
| Check the object and its registry | `obj.validate()` | not available |

## Clusters, markers and labels

| Task | scTidy | Usually |
| --- | --- | --- |
| Choose a resolution | `clustered.plot_clustree()` (clustering tree, as R `clustree`); `clustered.plot_clustree_overlay(...)` on the UMAP | the R package clustree; Scanpy has no built-in clustering tree |
| The clustering tree as tables | `clustered.summarize_cluster_transitions(prefix="seurat_leiden_igraph_res_")` → nodes and cell-sharing edges between adjacent resolutions | computed inside clustree, in R |
| Markers with filtering, top genes and plot data | `clustered.find_all_cluster_markers(groupby=...)` → `all_markers`, `top_markers`, `dot_plot`, `heatmap`, optional per-sample consistency | `FindAllMarkers`, then filtering, `top_n` and plot input by hand |
| Filter a marker table as a common R script does | `filter_all_markers(markers)`: drops Ensembl IDs, `MT-`/`RPL`/`RPS`/`HSP` genes and `MALAT1`, then applies p-value, fold-change and detection cutoffs and ranks by a marker score | `dplyr::filter` by hand |
| Is each marker seen in every sample? | `summarize_marker_consistency(obj, groupby="cell_type", sample_column="sample_id", markers=markers)` → detection direction per sample | not available |
| Compare two marker tables (e.g. with a reference study) | `compare_marker_sets(query, reference, background=genes)` | overlaps counted by hand |
| Name clusters and keep the reasons | `clustered.annotate_cells_manual(groupby=..., mapping={...}, column="cell_type", evidence={...})` | `RenameIdents` or a dict mapped onto `obs` |
| Re-analyse selected clusters | `clustered.rerun_subclustering(groupby=..., groups=[...], ...)` | `subset` and the whole workflow again |
| Copy labels from a subset back to the full object | `transfer_annotations(full, subset, columns=["cell_type"])`; cells outside the subset are handled explicitly | `AddMetaData` or `obs` assignment with the cell names matched by hand |
| A new UMAP seed without repeating the arguments | `obj.rerun_umap(random_seed=1)` reuses the recorded input and settings; graphs and clusters are not touched | `RunUMAP` or `sc.tl.umap` again with every argument |
| Order groups in every plot | `obj.set_group_order("cell_type", [...])` | factor levels or categories set by hand |

`annotate_cells_manual` writes the label column and stores the mapping table and
the evidence for each group in the object. Groups left out of `mapping` keep
their label, so a partial mapping can merge subtypes into main types;
`unmapped="uncertain"`, `"na"` or `"error"` mark, blank or refuse them instead:

```python
annotated = clustered.annotate_cells_manual(
    groupby="seurat_leiden_igraph_res_0_5",
    mapping={"0": "T cell", "1": "B cell", "2": "Monocyte"},
    evidence={"0": "CD3E, IL7R", "1": "MS4A1, CD79A", "2": "LYZ, CD14"},
    column="cell_type",
)
annotated.plot_cell_type_percentage(groupby="sample_id", cell_type_column="cell_type")
```

## Genes and IDs, offline

| Task | scTidy | Usually |
| --- | --- | --- |
| Rename Ensembl IDs to symbols | `st.convert_gene_ids_to_symbol(obj, species="human")` (version suffixes `.N` are dropped) | biomaRt or a downloaded table, joined by hand |
| Convert IDs between SYMBOL, ENSEMBL, ENTREZID and UNIPROT | `map_gene_ids(ids, from_type="ENSEMBL", to_type="SYMBOL")`, as clusterProfiler `bitr` | `bitr` in R; an online query in Python |
| Annotate the genes of an object | `obj.annotate_sc_features(...)` from the bundled species snapshot | biomaRt or AnnotationDbi |
| Gene symbols in an enrichment table | `add_enrichment_gene_symbols(table)` | `setReadable` in clusterProfiler |
| Chromosome and position of each gene | `obj.add_gene_positions(gtf="genes.gtf", gtf_key=...)`, then `st.genes_on_chromosomes(obj, ["chrY"])` | a GTF parsed by hand |
| Sex-linked genes | `st.sex_genes()`; `species="mouse"` | a list kept by hand |

The ID tables are local SQLite snapshots with their source versions, so the
result does not change with a web service ([GENE_ANNOTATION_DB](GENE_ANNOTATION_DB.md)).

## Samples, not just cells

| Task | scTidy | Usually |
| --- | --- | --- |
| Cell counts and proportions per sample and group | `obj.summarize_composition(sample_column="sample_id", groupby="cell_type")` → every sample × group, zeros included; `plot_composition(table)` | `table()` or `pd.crosstab` |
| Check a design before pseudobulk testing | `check_sample_design(samples, condition=..., biological_unit="donor", ...)` → rank, replication and confounding diagnostics | `model.matrix` inspected by hand |
| Design matrix from a sample table | `st.build_pseudobulk_design(samples, ...)` → `design_matrix` and `column_mapping` | `model.matrix` |
| Label transfer checked on held-out donors | `evaluate_reference_mapping(...)` | not available |
| Pseudotime trends with samples as replicates | `run_monocle2_sample_pseudotime_test(...)` | not available |
| Is a Monocle 2 trajectory stable? | `assess_monocle2_trajectory_stability(...)`, `diagnose_monocle2_trajectory(...)` | not available |

## Plots as data first

Each plot has a `prepare_*` function that returns the plotted table, and a
`plot_*` method that draws it: `prepare_dotplot` / `plot_dotplot`,
`prepare_sc_violin`, `prepare_umap`, `prepare_cell_type_percentage`,
`prepare_clustree`. The table can be checked or exported before drawing, and
`obj.plot_dotplot(...)` does both steps. A prepared table carries its plot
functions as methods (`prepare_umap(obj, ...).plot_umap()`).

| Task | scTidy | Usually |
| --- | --- | --- |
| Violin plot with its statistics and data | `obj.plot_expression_violin(["CD3E"], groupby="cell_type", comparisons=[("T cell", "B cell")])` → `plot`, `stats`, `df` | `VlnPlot` plus a separate test |
| Group means and percent expressing, then a plot | `obj.summarize_expression(...)`, `plot_expression_summary(table, feature="CD3E")` | `AverageExpression` / `DotPlot` data by hand |
| Correlation of two gene scores | `plot_gene_score_correlation(result)` | ggplot with a fitted line |
| Cell-type proportions per sample | `obj.plot_cell_type_percentage(groupby="sample_id", cell_type_column="cell_type")` | a ggplot script |

`plot_qc_overview` and `plot_cell_type_percentage` reproduce common R figure
scripts.

## Metadata like dplyr

`filter`, `mutate`, `select`, `arrange`, `count`, `group_by` + `summarise`,
`join`, `separate`, `unite`, `rename`, `distinct`, `slice_head`,
`slice_sample`, `bind_rows`, `pivot_longer` and `pivot_wider` work on cell
metadata, with the cells following:

```python
obj.filter("nCount_RNA > 1000").count("sample_id", "cell_type", prop=True)
```

The helpers `case_when`, `recode`, `coalesce`, `str_c` and the column selectors
`col_starts_with`, `col_ends_with`, `col_contains`, `col_matches` and
`everything` are used inside these verbs. `peek` and `glimpse` print a short
view and return the object, so they can sit in the middle of a chain;
`obj.pipe(f, ...)` passes the object to any function. A `>>>` pipe is an
optional form (`enable_pipeline()` in Jupyter).

`standardize_column_names(obj)` renames imported columns to one scheme
(`percent.mt` → `pct_mt`, `RNA_snn_res.0.5` → `seurat_louvain_res_0_5`,
`total_counts` → `nCount_RNA`), so Seurat and Scanpy objects use the same
names; the readers apply it by default.

In R the verbs need the tidyseurat package; in Scanpy, pandas calls on
`adata.obs` and a separate subset of the AnnData. See the
[R → scTidy cheat sheet](TIDY_VERBS.md).

## A record of every step

| Task | scTidy |
| --- | --- |
| Methods paragraph with versions and references | `st.methods_text(obj)` or `st.methods_text(session=True)` |
| Every call with its parameters as a table | `obj.get_history()` |
| Every call of this Python session | `st.session_history()`; `st.set_history_recording(False)`, `st.clear_session_history()` |
| A stored analysis result (e.g. RNA velocity) back as a copy | `obj.results("velocity")` |
| Record a Scanpy call in the same history | `obj.native(sc.pp.scale, max_value=10)` |

Seurat keeps a command log in `obj@commands`; neither Seurat nor Scanpy writes
a Methods paragraph from it. See [ANALYSIS_HISTORY](ANALYSIS_HISTORY.md).

## Reading and convenience

| Task | scTidy |
| --- | --- |
| Read a Seurat `.rds`/`.RData` in Python | `st.read_sc_object("pbmc.rds")` (converted through a local Rscript and cached as h5ad) |
| Build an object from a matrix and tables | `create_sc_object(counts, obs=cells, var=genes)` |
| STARsolo counts with spliced/unspliced layers | `st.read_starsolo_velocity("starsolo/s1", sample_id="s1")` (the directory holding `Solo.out`) |
| Plan, or run, Cell Ranger for one sample | `st.fastq_to_object("s1", "fastq/s1", "refdata", "out")`; memory and threads from `resolve_fastq_resources()` |
| Cell names back to bare barcodes | `obj.rename_cells_to_barcode()`, `obj.remove_cell_prefix()` |
| Down-sample cells per group, balanced across samples | `obj.downsample_cells(groupby="cell_type", target_cells=500, balance_samples=True, sample_column="sample_id")` |
| Use every function by its bare name | `st.load_all_functions(globals())` |
| Save changed labels or embeddings without rewriting the matrices | `obj.update_h5ad("annotated.h5ad")` (updates `obs`, `var`, `uns` and `obsm` after checking `X`, layers and the other matrices equal the object; changed `obsm` keys are replaced in place) |
| Save any Python object for later | `st.save_session(results, "work.session.gz")`, `st.load_session(...)` |
