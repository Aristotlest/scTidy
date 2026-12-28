# Python API parameter decisions

`plot_umap`, `plot_dotplot`, `plot_sc_violin`, `plot_spatial`, `plot_clustree_overlay`, `plot_clustree`, `plot_composition`, `plot_cell_type_percentage` and `plot_qc_overview` display once by default. Use `show=False` to suppress display and `save='figure.png'` to export one file before display. The original plotnine object remains editable. `figsize=(width, height)` sets the whole figure in inches, including QC panels. `dpi=300` applies only to export. Without an override QC uses 4.4 inches per panel plus one inch for a batch legend and a height of 4.6 inches.

`axis_labels=False` hides axis titles, tick text and tick marks. The clustree resolution axis still requires `show_axis=True`. `legend_position` accepts right, left, top, bottom or none and moves only visible guides, including the last QC batch guide. `plot_spatial(legend_position=None)` keeps continuous Visium legends at the top and categorical or fallback legends on the right. Explicit `'right'` moves visible Visium legends to the right. UMAP retains its top legend default. `title` adds one heading above the whole multi-panel UMAP without replacing feature titles. For violins it applies to single panels only. See [FUNCTIONS.md](FUNCTIONS.md) for individual signatures and other plotting modules.


`plot_embedding`, `plot_feature`, `plot_cellrank_result`, `plot_annotated_heatmap` and `plot_cellphonedb_interactions` display once after optional export. Use `show=False` to suppress display. `save` takes an image path except for CellRank, which writes `terminal_states.png` and `fate_probabilities.png` in a directory. CellRank displays its two plots as one combined figure; ending a cell with one entry of the returned dict displays only that entry. `dpi` defaults to 300 for export. `figsize` overrides the default in inches. `axis_labels=False` hides axis text and ticks. `legend_position` accepts right, left, top, bottom or none where a legend or colorbar exists. `title` accepts text or, for CellRank, titles keyed by figure name. Embedding `color_values` supports partial categorical mappings or ordered colors. Feature `expression_colors` overrides `cmap` and `expression_range` clips only the display.

## Scope and status

This is a dated decision log. Its first audit (2026-11-24) read the `*.py` files in the `sctidy/` package with Python AST (excluding `__init__.py`): 154 modules and 467 top-level non-underscore functions at that time, one row per function with its parameter names and the status of each parameter; the counts and rows are not regenerated. Current signatures are in [FUNCTIONS.md](FUNCTIONS.md) and `docs/api_manifest.json`. Only `FunctionDef` / `AsyncFunctionDef` inside `module.body` are checked; class methods, nested functions, imported symbols and repeated aliases are not expanded. Private modules are still listed, but their non-underscore functions do not become stable public API because of this. Modules with no matching function are also listed explicitly. No scientific module was imported or executed, so signatures created by dynamic decorators are not proven.

| Status | Definition |
| --- | --- |
| K | Keep: the current name is kept. This is the default status and does not mean a per-function review of scientific equivalence was done. |
| R | Renamed: the seven parameters below and the parameters unified in API batch 2 have been renamed. This does not mean their scientific meaning was merged. |
| B | Blocked: there is a clear difference in role, unit or scientific scale, so mechanical merging is not allowed. The current signature is unchanged. |
| U | Unresolved: the relation between the candidate names still needs a per-function review of input type, axis, statistical unit and compatibility. The current signature is unchanged. |

**B/U do not mean "already unified", and they do not mean a rename or an added alias.** Status priority is: exact function/parameter match R -> B name set -> U name set -> default K. The status is an automatic rule-based classification, not an inference of scientific equivalence from names.

## Scientific reasons why candidates cannot be merged mechanically, and the automatic rules

The name sets below match exact parameter names. Names not listed default to K. Candidates that do not exist in a current signature are not added. The B/U reasons describe the review boundary; they do not claim that every function has the same implementation.

| Candidate parameter name set | Status | Scientific reason / contract to check |
| --- | --- | --- |
| `random_seed`, `seed`, `random_state`, `rng` | U | Integer seeds, RandomState and Generator differ in type, local/global RNG, random-stream consumption and how the seed is passed to the backend. A rename must not change reproducibility. |
| `groupby`, `group_column` | U | This may be an obs column, a data frame column or a grouping rule. Check category levels, grouping axis, NA handling and test design. |
| `sample`, `samples`, `sample_metadata` | U | A single sample identifier, a set of samples and an index-aligned metadata table are not the same object. Independent replicates and weights at patient/sample/cell level are not interchangeable; avoid pseudoreplication. |
| `features`, `feature_ids`, `genes` | U | Features can include non-gene modalities. Gene symbols, stable IDs, positional indices and signature mappings differ; order, one-to-many mapping, duplicates and missing-value rules must be protected. |
| `n_components`, `n_comps`, `num_dim` | U | The output embedding dimension, the number of input dimensions used and algorithm-specific latent dimensions need not be the same. Check axis, bounds, defaults and backend meaning. |
| `library`, `library_column`, `library_id`, `library_key` | U | An experimental library identifier, a metadata column name and a spatial library key may differ. Do not confuse technical libraries with biological replicates. |
| `output_dir`, `path` | B | An output directory and an input/output file path differ in role, overwrite behavior and file-system side effects. Do not read every path as an output directory. |
| `memory_mb`, `memory_bytes`, `memory_gb`, `memory_budget_mb`, `max_memory_bytes`, `max_dense_bytes`, `max_dense_gb`, `bam_sort_memory_gb` | B | They differ in unit (MB/GB/bytes), decimal/binary convention, total budget vs per-thread budget, and dense-conversion limits. Merging needs explicit conversion and a review of resource meaning. |
| `count_mode`, `expression_scale`, `input_scale`, `expression_transform` | B | The molecule/read counting mode is not the same concept as the expression scale or transform (counts/TPM/log/scale). Switching implicitly changes distribution assumptions, effect sizes and statistical tests. |
| `source`, `layer`, `assay`, `raw`, `expression_source`, `counts_source` | B | Expression source selection, AnnData layers, assays and the raw snapshot have different axes and data scales. Do not infer the expression source or apply an automatic transform from the name alone. |
| `overwrite`, `inplace`, `copy` | B | Overwriting a file/field, modifying the input object in place and copying the object are different side-effect switches. They are not interchangeable and are not simple negations of each other. |
| `n_jobs`, `threads`, `cores`, `num_workers` | U | Processes, threads, backend workers and the BLAS parallel budget differ. Review nested parallelism and resource limits. |

All other parameters marked K are only kept as they are. This includes object roles such as reference/query and target/source; it does not mean they are treated as synonyms.

## The seven renamed parameters (R)

Based on the rename scope already recorded in [API_CONVENTIONS.md](API_CONVENTIONS.md), the following current parameters are matched exactly. Generation checks that they really exist; it does not modify source code.

| Function | Old parameter -> current parameter |
| --- | --- |
| `scanpy_workflow.normalize_log1p` | `set_X` → `set_x` |
| `monocle2_clustering.cluster_monocle2_cells` | `explicitCluster` → `explicit_cluster` |
| `_monocle3_mnn.reduced_mnn` | `X` → `x` |
| `ddrtree.ddrtree` | `lambda_` → `lambda_value` |
| `sc_regulon_elastic_net.select_pyscenic_elastic_net` | `Cs` → `cs` |
| `sc_cellchat.infer_cellchat_communication` | `Kh` → `kh` |
| `monocle2_trajectory.fit_monocle2_trajectory` | `lambda_` → `lambda_value` |

R only means the parameter identifier was renamed. Defaults, algorithms, return types and random streams did not change in this batch. The old names are not runtime keyword aliases for these functions. The existing metadata keys `set_X`, `explicitCluster`, `lambda_`, `Cs` and `Kh` are kept; they are not parameter aliases. The class method `sctidy_object.normalize_log1p(set_X=...)` is outside the scope of this list and keeps its own facade contract.

## Kept third-party / algorithm terms

Upstream terms or algorithm meanings are not rewritten just to make word forms consistent: `assay`, `layer`, `raw` (expression container/source), `kcdf`, `mx_diff`, `abs_rnk` (GSVA), `perplexity`, `early_exaggeration` (t-SNE), `min_dist`, `spread` (UMAP), `theta`, `lamb`, `sigma`, `nclust` (only for the vendored harmonypy and the private `_harmony_r` backend interface; the public `run_harmony` now uses `n_clusters`), `epsilon_harmony`, `epsilon_cluster` (Harmony-related), `nboot`, `hill_n` (CellChat-related), `residual_model_formula_str`, `expression_family` (Monocle-related). Names among these that hit a B/U rule are still marked B/U, not forced to K. `cs`, `kh` and `lambda_value` are marked R by the exact list above; this does not imply that same-named parameters in other functions were also renamed.

## Fix batch 1 (2026-11-24): merge, rename and default-value decisions

The package is not released yet, so no compatibility aliases are kept: old names are removed directly. Calling an old name raises `ImportError`/`AttributeError`, and an old keyword raises `TypeError`.

**Module-level aliases.** All 68 module-level aliases listed by the audit (PascalCase and R-style names, such as `calculate_qc = calculate_qc`, `fgseaMultilevel`, `DDRTree`, `run_cellchat`) were deleted. The thin Seurat-style methods on `sctidy_object` (`obj.calculate_qc(...)` and so on) are kept, and the snake_case methods that duplicated them were deleted. `sctidy_object.summarize`/`GroupedFrame.summarize`/`verbs.summarize` were deleted; only `summarise` is kept. Lowercase aliases that were not in the audit list and were not handled: `monocle2_beam.beam` (the name matching R `BEAM`) and the private modules' `_velocity_backend.run_velocity` and `_gam_cs.contract_eigen`.

**Merges and renames.**

| Old entry point | Current entry point |
| --- | --- |
| `read_seurat_object`, `read_omics_object` | `object_io.read_sc_object(path, *, platform='auto', ...)`. Seurat-only parameters default to None = Seurat defaults (`counts_layer='counts'`, `x='counts'`, `reductions=True`, `feature_policy='strict'`, `timeout=120`); passing them explicitly for a non-Seurat R object raises an error. For spatial platforms use `platform='auto'` (default) or the platform name |
| `read_seurat_objects` | `object_io.read_sc_objects` (signature unchanged) |
| `r_object_bridge.read_r_adata` | private `_read_r_adata` (not public API) |
| `convert_bulk_gene_ids_to_symbol`, `convert_anndata_gene_ids_to_symbol` | `gene_annotation_db.convert_gene_ids_to_symbol`: DataFrame -> `{'bulk_data','mapping'}`; AnnData/sctidy_object -> object of the same type |
| `paired_differential_expression.run_paired_pseudobulk_de` | `differential_expression.run_pseudobulk_de(..., design_mode='subject_fixed_effect')`. This mode does not accept extra covariates. The default `design_mode='independent'` is value-for-value identical to the original independent design |
| `run_bulk_limma_counts` and `run_bulk_limma(reference=, contrast=)` | `bulk_limma.run_bulk_limma(counts, samples, comparisons, *, condition, biological_unit, ...)` |
| `sc_markers.plot_marker_dotplot`, `visualization.plot_expression_dotplot` | `sc_dotplot.prepare_dotplot` → `plot_dotplot` |
| `sc_cluster_visualization.plot_clustree_overlay` and the direct-from-data plotting form of `sc_clustree_plotting` | `sc_clustree_plotting.prepare_clustree_overlay(data, *, prefix, reduction, components)` -> `plot_clustree_overlay(prepared, ...)` |
| `sc_regulon_heatmap.prepare_pyscenic_auc_heatmap` / its `plot_pyscenic_auc` | `sc_regulon_auc_plotting.prepare_pyscenic_auc` + `plot_pyscenic_auc` |
| `monocle3_trajectory.learn_monocle3_graph_anndata` / `order_monocle3_cells_anndata` | `learn_monocle3_graph(data, *, reduction=None, ...)` / `order_monocle3_cells` in the same module (accept an embedding DataFrame or AnnData/sctidy_object) |
| `spatial_fastq.execute_visium_hd_workflow` | `spatial_fastq.execute_visium_workflow(plan, *, platform, ...)` |
| `tidy_table.select_columns` / `filter_rows` | `verbs.select` / `verbs.filter` (also accept a pandas DataFrame) |
| `tidy_table.rename_columns(table, mapping)` | `verbs.rename(data, mapping)` (2026-12-01) |
| `tidy_table.mutate_columns(table, **columns)` | `verbs.mutate(data, **columns)` (2026-12-01; the error text for a misaligned Series is different) |
| `tidy_table.arrange_rows(table, *columns, ascending=, na_position=)` | `verbs.arrange(data, *keys, na_position=)`; for descending order use `desc(key)` (2026-12-01) |
| `tidy_table.distinct_rows(table, *columns, keep=)` | `verbs.distinct(data, *columns, keep=)` (2026-12-01) |
| `scanpy_workflow.calculate_qc` | `scanpy_workflow.calculate_scanpy_qc` (avoids the same name as `sc_qc.calculate_qc`; behavior unchanged) |

**Reduction naming.** User parameters use lowercase reduction names: `reduction='umap'`/`'pca'` (`_api_utils.resolve_reduction`; storage is still `obsm['X_umap']`). `'X_umap'` and `'UMAP'` raise an error that suggests the lowercase name; there is no guessing. Embedding column names in `fetch` are `umap_1`/`umap_2` (starting at 1); `UMAP_1`/`X_umap_1` raise an error. There is no `PC_k` shortcut name.

**Species convention.** User values accept only `'human'`/`'mouse'`. `'hsa'`, `'mmu'`, `'mm'`, `'mm10'`, `'Homo sapiens'` and similar raise `ValueError` and state the value to pass. `target_species` (formerly `species_conversion='hsa2mmu'/'mmu2hsa'`) is `None` or the other species. Species is recorded once on the object (`uns['sctidy']['species']`, written by `set_species`, `load_samples` and, when known, `read_sc_object`). Functions that take an object resolve it in this order: an explicit `species=`; the recorded species; the Ensembl gene-ID prefixes of `var_names` or `var['gene_ids'|'gene_id'|'original_id']` (`ENSG` human, `ENSMUSG` mouse; both present raises); otherwise they raise and name `set_species`. There is no default species and no guess from symbol case. An explicit value that contradicts the record or the Ensembl IDs raises. Functions given a table or ID list (`convert_gene_ids`, `map_gene_ids`, `sex_genes`, ORA, `add_enrichment_gene_symbols`, `annotate_pyscenic_regulons_go_kegg`, `import_cellchat_db`, the NicheNet prior loaders) require `species`. The species-dependent gene patterns (mitochondrial `^MT-`/`^mt-`, haemoglobin, ribosomal), Ensembl prefixes and resource codes live in one profile in `core/_species.py`. Internal resource keys (KEGG `hsa`/`mmu`, taxon ID, genome version) are mapped in one place by `_species.species_info`/`kegg_code`.

**bulk limma defaults.** `filter_method='filter_by_expr'` (edgeR `filterByExpr` defaults: `min_count=10`, `min_total_count=15`, `large_n=10`, `min_prop=0.7`). `'cpm'` requires explicit `min_cpm` and `min_samples`; passing them together with `filter_by_expr` raises an error. `tmm_reference_sample=None` (the reference sample is chosen automatically after filtering); `tmm_method='TMM'`, `trim_lfc=0.3`, `trim_sum=0.05`; `log2_fc_cutoff=log2(1.5)`, `p_value_cutoff=0.05`, `p_value_column='fdr'` (changed from `'adj.P.Val'` to `'adj_P_Val'` on 2026-11-25, then to `'fdr'` on 2026-12-01; see Naming batch below). The contrast name is the expression text (`'B - A'`), and multiple contrasts share one weighted fit. The continuous-expression entry point defaults to `log_transform=True`; the explicit-design entry point defaults to `False`. See [BULK_LIMMA.md](BULK_LIMMA.md) for details.

**Test resource paths.** Production code and tests contain no machine-specific absolute paths. `tests/_paths.py` resolves, in order: environment variables (`SCTIDY_RSCRIPT`, `SCTIDY_R_LIBS`, `SCTIDY_R_SCRIPTS_DIR`, `SCTIDY_VALIDATION_DIR`, `SCTIDY_LIMMA_REFERENCE_ROOT`, `SCTIDY_NICHENET_SOURCE_DIR`; other keys are `SCTIDY_<KEY>`) -> the git-ignored `tests/local_paths.toml`. `SCTIDY_RSCRIPT` is the only R reference environment (R 4.6.2 baseline). There is no longer a legacy Rscript variable, and there is no fallback to an Rscript next to `sys.executable` or on `PATH`. Only when `SCTIDY_R_LIBS` is not configured does it default to `<prefix>/lib/R/library` of the reference Rscript. A missing resource resolves to a path that does not exist (`MISSING_RSCRIPT` for Rscript), and the existing `skipif`/conftest Rscript guards skip the test instead of failing it.

## API batch 2 (2026-11-24): function renames, parameter unification and return forms

The package is not released yet, so again no compatibility aliases are kept: old function names raise `ImportError`/`AttributeError`, and old keywords raise `TypeError`. Except where noted below, only names changed; defaults, algorithms, random streams and numeric results did not change. Tolerances of all tests with numeric tolerances (including R oracles) are unchanged.

### Function renames

| Old name | New name | Note |
| --- | --- | --- |
| `sc_regulon_pseudotime.analyze_pyscenic_pseudotime` | `analyze_pyscenic_pseudotime_by_sample` | Sample-level unit of analysis; both exist side by side |
| `sc_regulon_pseudotime.analyze_pyscenic_pseudotime_r` | `analyze_pyscenic_pseudotime_by_cell` | Cell-level; a replica of R `analyze_pyscenic_pseudotime.R` (R oracle unchanged) |
| `sc_regulon_annotation.annotate_pyscenic_regulons_clusterprofiler` | `annotate_pyscenic_regulons_go_kegg` | The name describes the result, not the R package |
| `sc_regulon_auc_plotting.plot_pyscenic_auc_ggplot` | `plot_pyscenic_auc` | `_ggplot` removed; no other public `*_ggplot` names remain |
| `sc_regulon_module_plotting.plot_pyscenic_modules_ggplot` | `plot_pyscenic_modules` | Same as above |
| `sc_markers.find_markers` | `find_cluster_markers` -> now `find_all_markers(route='scanpy')` | One-vs-rest for all groups; merged into `find_all_markers` on 2026-11-25, see "Merging the two marker methods" below |
| `sctidy_object.FindMarkers` | `sctidy_object.FindClusterMarkers` -> now `sctidy_object.find_all_markers(route='scanpy')` | The original method ran one-vs-rest for all groups, while Seurat `FindMarkers` compares two identities, so it was renamed; merged on 2026-11-25 |
| `fastq_workflow.plan_fastq_workflow` / `execute_fastq_workflow` | `plan_cellranger_workflow` / `execute_cellranger_workflow` | |
| `fastq_workflow.run_cellranger_count` | `run_cellranger_workflow` | |
| `expression_violin.test_seurat_violin_comparisons` | `compare_sc_violin_groups` | No longer starts with `test_`; the alias workaround in the test module was deleted |
| `monocle2_smooth.test_monocle2_design` | `run_monocle2_design_test` | Same as above |
| `monocle2_smooth.test_monocle2_models` | `run_monocle2_model_tests` | Same as above |
| `monocle3_clustering.cluster_cells` | `monocle3_cluster_cells` | Prefix added for the Monocle3 port (REPORT A3) |
| `monocle3_models.fit_models` / `coefficient_table` / `evaluate_fits` / `compare_models` / `model_predictions` | `monocle3_fit_models` / `monocle3_coefficient_table` / `monocle3_evaluate_fits` / `monocle3_compare_models` / `monocle3_model_predictions` | |
| `monocle3_graph_test.graph_test` / `graph_weights` / `spatial_statistic` | `monocle3_graph_test` / `monocle3_graph_weights` / `monocle3_spatial_statistic` | |
| `monocle3_preprocessing.preprocess_cds` / `reduce_dimension` | `monocle3_preprocess_cds` / `monocle3_reduce_dimension` | |
| `monocle3_alignment.align_cds` | `monocle3_align_cds` | |
| `monocle3_gene_modules.find_gene_modules` / `aggregate_gene_expression` | `monocle3_find_gene_modules` / `monocle3_aggregate_gene_expression` | |
| `monocle2_differential.differential_gene_test` | `monocle2_differential_gene_test` | Monocle2 port |
| `monocle2_preprocessing.cal_ncenter` | `monocle2_cal_ncenter` | |
| `monocle2_smooth.fit_fixed_size_nb_glm` | `monocle2_fit_fixed_size_nb_glm` | |
| `gsva_analysis.compare_gsva_scores` | `compare_score_conditions` | Condition vs reference, with an explicit biological unit. `compare_gsva_groups` (a replica of the `~0 + group` design of R `compare_gsva_scores`) keeps its name; the docstring explains the difference between the two |
| `monocle2_beam.beam` | deleted | Lowercase alias; use `monocle2_branch_test` |
| `_api_utils.accept_legacy_keywords` and `run_velocity` of the then-private velocity backend | deleted | Private and with no callers (the backend snapshot has not been in the package since U1) |

The methods of `sctidy_object` kept their R-style CamelCase names until 0.4.0 (`PreprocessCDS`, `ClusterCells` and so on); see the 2026-12-08 renaming entry. `scanpy_workflow.calculate_qc` has been renamed to `calculate_scanpy_qc`, and no old name remains. The `eigen` alias inside the private `_gam_cs` was deleted in U1 (2026-11-26); internal code calls `eigen` directly.

### Parameter unification

| Concept | Old name | New name | Functions involved (plus same-named `sctidy_object` methods) |
| --- | --- | --- | --- |
| First parameter | `object` | `data` | `add_qc_metrics`, `add_ucell_score`, `annotate_clusters`, `add_monocle2_custom_group`, `map_umap_to_monocle3`, `plot_expression_violin` (the 6 in REPORT §7) |
| First parameter | `object` | `query` | `run_seurat_label_transfer(reference, reference_label_column, query, ...)`: the first parameter is reference, and `query` is symmetric with `reference` |
| First parameter | `target` | `data` | `transfer_cell_labels` (accepts AnnData/sctidy_object) |
| First parameter | `adata` | `data` | Public functions use `data` even for AnnData-only inputs. Each function documents its accepted types. |
| First parameter | `pb` | `data` | `run_pseudobulk_de`, `run_pseudobulk_design_de`: originally renamed to `adata`, now `data` for pseudobulk input. |
| Random seed | `seed`, `random_state`, `seed_use` | `random_seed` | All public functions and methods (now 90 places); defaults unchanged per function. When wrapping scanpy/sklearn/harmonypy/scVelo, `random_state=random_seed` is still passed internally. The clean-room SoupX `correct_ambient_counts` defaults to 0, and results are value-for-value identical |
| Sample column | `sample_key` | `sample_column` | `summarize_composition`, `aggregate_pseudobulk`, `check_sample_design`, `run_sample_differential_abundance`, `summarize_celltype_qc`, `build_pseudobulk_design`, `run_pseudobulk_de`, `run_pseudobulk_design_de` |
| Cell-type column | `celltype_key` | `cell_type_column` | `summarize_celltype_qc` |
| Group column | `group_column`, `group_key` | `groupby` | `run_bulk_limma_expression`, `prepare_bulk_violin`, `prepare_sc_violin`, `plot_expression_violin`, `correlate_gene_scores`, `calculate_gene_score_correlation`, `compare_gsva_groups`, `compare_monocle2_smooth_groups`, `prepare_cell_type_percentage`, `score_ucell_bulk`; `group_key`: `build_pseudobulk_design`, `run_pseudobulk_de`, `run_pseudobulk_design_de` |
| Reduction | `use_rep`, `basis`, `embedding_key` | `reduction` | `use_rep`: `build_neighbors`, `run_clustering`, `run_harmony`, `build_snn_graph`, `summarize_cluster_transitions`; `basis`: `prepare_umap`, `plot_rna_velocity`, `plot_embedding`, `plot_feature`; `embedding_key`: `monocle3_align_cds`, `monocle3_reduce_dimension`, `monocle3_cluster_cells`, `monocle3_graph_test`, `monocle3_graph_weights` |
| Reduction list | `use_reps` | `reductions` | `find_mm_nn` (moved out in U1; added back to `sctidy/sc_sample_density` on 2026-11-28 with the Seurat 6.0.1 port) |
| NormalizeData | `set_X` | `set_x` | `sctidy_object.normalize_log1p` (the top-level `normalize_log1p` was renamed earlier) |
| Marker filtering | `marker_test_min_pct`, `marker_test_logfc_threshold`, `pvalue_adj_threshold`, `top_markers_per_group`, `max_cells_per_group` | `min_pct`, `logfc_threshold`, `p_val_adj_threshold`, `top_n`, `max_cells_per_ident` | The former `find_cluster_markers` / `FindClusterMarkers` (now `find_all_markers(route='scanpy')`) adopt the Seurat-style names of `find_all_markers` / `filter_all_markers` |

**Reduction value rules.** User values are lowercase reduction names (`'umap'`, `'pca'`, `'pca_harmony'`, `'monocle3_umap'` and so on), which read `obsm['X_<reduction>']`. A lowercase obsm key without the `X_` prefix is also accepted and read as is. `'X_umap'` or a non-lowercase value raises `ValueError` and suggests the canonical form; an empty value or a non-string raises `TypeError`. All of this reuses `_api_utils.resolve_reduction`. **Behavior change:** an unknown reduction name now raises `KeyError("unknown reduction ...; available: [...]")` (some functions raised `ValueError` before); the related tests were updated. `run_clustering` defaults to `reduction='pca_harmony'`.

**Coordinate columns and axis labels.** Unified to lowercase `<reduction>_<n>`: the `prepare_umap` data frame changes `Dim_1/Dim_2` -> `umap_1/umap_2` (following the reduction); in `run_pls`, `PLS_k` -> `pls_k` and the projection `pPLS_k` -> `proj_pls_k`; plot axes were updated to match. R oracle tests map Seurat column names inside the tests; the package does not map them.

**Return forms.** `summarize_marker_consistency` changed from a `(detail, summary)` tuple to `{'detail': ..., 'summary': ...}`. An AST scan of public functions found no other function that returns a bare tuple. `summarize_cluster_transitions` returns the named tuple `ClusterTransitions(nodes, edges)` (field access, not a bare tuple), which is kept.

`leave_one_out=False` preserves the default results of `summarize_marker_consistency`, `run_sample_differential_abundance` and `run_pseudobulk_de`. Enabling it adds a `leave_one_out` table to the marker dict or wraps the original statistics table as `result` alongside `leave_one_out`. The [unit and effect definitions](SAMPLE_INFERENCE.md#leave-one-unit-out) differ by analysis.

`compare_score_conditions` and `compare_spatial_neighborhoods` add `leave_one_out` to their existing dicts. With a sample column, `summarize_cluster_transitions` puts its original named tuple under `result` alongside the deletion table. All six tables carry a [JSON-compatible audit record](SAMPLE_INFERENCE.md#export-a-diagnostic-record).

**sctidy_object facade.** Delegating methods now pass `self` (unwrapped/rewrapped by `accepts_sctidy_object`) instead of `self._adata` plus manual rewrapping; results are unchanged. `preprocess_monocle3_cds`, `align_monocle3_cds`, `reduce_monocle3_dimension`, `cluster_monocle3_cells`, `AddModuleScore`, `build_snn_graph`, `find_snn_clusters`, `CellCycleScoring`, `FindAllMarkers` and `FindTransferAnchors` now have explicit signatures (`**kwargs` removed); `calculate_gene_score_correlation` exposes `facet_column`. `set_idents`/`set_default_source` are the object's own methods, not delegations. `plot_clustree_overlay(**plot_options)` keeps keyword pass-through: it forwards downstream plot options.

**Record keys unchanged.** Metadata keys already written to uns/attrs (such as `random_state`, `seed`, `use_rep`, `sample_key`, `group_key`, `seed_use`, `set_X`) are kept as they are, so that existing result structures do not change. Exception: `parameters['groupby']` for gene scoring and `attrs['groupby']` in violin results follow the parameter rename.

### Kept non-canonical names

| Name | Location | Reason |
| --- | --- | --- |
| `group_column` + `group_value` | `trajectory_sample_statistics` | A (column, value) filter pair that analyzes only one group; not a grouping variable |
| `rng='numpy'/'r'` | `downsample_cells`, `prepare_trajectory_input` and methods | A string that selects the sampling algorithm (NumPy or the R replica), not a seed; the seed is `random_seed` |
| `coordinate_key` | `prepare_spatial`, `build_spatial_neighbors`, `run_rctd`, `find_spatially_variable_features` | Spatial coordinates (`obsm['spatial']` and so on), not a reduction |
| `organism`, `tissue` | `plan_stereoseq_workflow` | Verbatim text of the SAW 8.3 CLI options `--organism`/`--tissue` (a single token), not the `'human'`/`'mouse'` species convention |
| `UMAP_1`/`UMAP_2` CSV columns | `map_umap_to_monocle3` | Reads a CSV exported from an external Seurat session; the column names are set by that file |
| `Component 1/2` axis labels | monocle2 trajectory plots | Match the labels of R monocle2 `plot_cell_trajectory` |
| `sc_qc.calculate_qc` | `sc_qc` | A different method from `scanpy_workflow.calculate_scanpy_qc` |

### Merging the two marker methods (2026-11-25, user decision)

User decision: the two marker functions do the same job (one-vs-rest cluster markers for all groups), so they were merged into one function, with a parameter to select the algorithm. Each algorithm keeps its own original behavior and its own defaults. The earlier note on "defaults not unified" is void.

- The single entry point is `sc_markers.find_all_markers(data, *, source, groupby, route='seurat', ...)`, with the facade `sctidy_object.find_all_markers(route=...)` (explicit signature, same parameters). `find_cluster_markers` and `sctidy_object.FindClusterMarkers` were deleted with no alias (not released).
- `method='seurat'`: the former `find_all_markers` (a replica of Seurat 5.4 `FindAllMarkers` + presto); results are bit-for-bit unchanged and the Seurat oracle tests were not changed. `method='scanpy'`: the former `find_cluster_markers` algorithm (Scanpy `rank_genes_groups` Wilcoxon, no tie correction, Scanpy log2FC, filtering after ranking); values unchanged. `tests/annotation/test_marker_methods.py` compares both methods value by value (difference 0) against `tests/data/marker_methods_reference.json`, which was generated from the implementations before the merge.
- Parameters whose defaults differ default to `None` and are resolved per method to each method's original default. A parameter that belongs to only one method raises `ValueError` if passed explicitly under the other method. Shared parameter names: `logfc_threshold`, `min_pct`, `max_cells_per_ident`, `random_seed`, `min_cells_group`, `sample_column`, `gene_symbol_column`. The `min_cells` of the former Scanpy route was renamed to the shared name `min_cells_group` (same threshold; when a group has too few cells, seurat skips it with a warning and scanpy raises an error).

| Parameter | `method='seurat'` | `method='scanpy'` |
| --- | --- | --- |
| `min_pct` | 0.01 (pre-filter before testing) | 0.1 (filter after ranking) |
| `logfc_threshold` | 0.1 (pre-filter before testing) | 0.1 (filter after ranking) |
| `random_seed` | 1 (R `set.seed`+`sample`) | 42 (NumPy `default_rng`) |
| `min_cells_group` | 3; skip the group if too few | 3; raise an error if too few |
| `max_cells_per_ident` | None | None |
| `features` | None (all) | not applicable |
| `min_diff_pct` / `only_pos` / `return_thresh` / `pseudocount` / `base` | -inf / False / 0.01 / 1.0 / 2.0 | not applicable |
| `groups` | not applicable | None (all) |
| `p_val_adj_threshold` / `final_min_log2fc` / `final_min_pct_in_group` / `final_min_pct_difference` | not applicable (same-named parameters of `filter_all_markers`: 0.05 / 0.25 / 0.1 / 0.1) | 0.05 / 0.25 / 0.1 / 0.1 |
| `exclude_qc_genes` / `exclude_ensembl` / `top_n` | not applicable (`filter_all_markers`: True / True / None) | True / False / None |
| `sample_column` / `gene_symbol_column` | None | None |

- Output: both methods return the columns `p_value, avg_log2FC, pct_1, pct_2, adjusted_p_value, cluster, gene_id` (Seurat `pct.1/pct.2/gene` had the dots removed and were unified to `gene_id` on 2026-11-25; Seurat `p_val/p_val_adj` were changed to `p_value/adjusted_p_value` on 2026-12-01, see the output column unification in batch 5), and `attrs['method']` records the method. The original scanpy columns `group/feature/log2fc/pvalue/pvalue_adj/pct_in_group/pct_out_group` were renamed to the columns above; the values keep their own definitions. After them, `score, pct_difference, marker_score, n_cells_group, n_cells_out_group` are appended. `avg_log2FC`, `p_value` and `adjusted_p_value` are computed by different algorithms in the two methods and are not interchangeable (`adjusted_p_value` is Bonferroni in seurat and BH in scanpy).
- `sample_column` appends `n_samples_group`/`n_samples_out_group` (the number of samples with at least one cell in/out of the group) for both methods; it does not change the test or the p-values. When scanpy is not given `sample_column`, it no longer outputs these two columns filled with NA. `gene_symbol_column` appends `gene_symbol` for both methods; scanpy also matches QC names by symbol.
- `filter_all_markers` is only for `method='seurat'` output; a table with `attrs['method'] == 'scanpy'` raises `ValueError` directly (its thresholds were already applied after ranking).
- The `markers` input of `summarize_marker_consistency` now reads the `cluster`/`gene_id` columns, and the key columns of `detail`/`summary` were changed to `cluster`/`gene_id` to match.
- See `docs/MARKERS.md` for the comparison table.

## NicheNet (2026-11-25)

New: `communication/nichenet.py` (port of nichenetr 2.2.1.1), `communication/nichenet_prior.py` (prior download/conversion/loading) and the private
`io/_rds_reader.py`; the facade `sctidy_object.run_nichenet` has the same parameters as `run_nichenet`. See `docs/NICHENET.md` for details.

- The object entry point's first parameter is `data`, and all other parameters are keyword-only. The expression source must be given explicitly as `source=` (registered as
  `log1p_normalized`), the group column is `groupby`, and the species is `species` (normalized by `_species`; only human/mouse accepted).
- nichenetr names kept (K): `receiver`, `sender`, `senders_oi`, `receivers_oi`, `condition_oi`,
  `condition_reference`, `geneset`, `background_expressed_genes`, `ligand_target_matrix`,
  `potential_ligands`, `lr_network`, `lr_network_filtered`, `weighted_networks_lr_sig`,
  `expression_pct`, `lfc_cutoff`, `top_n_targets`, `cutoff_visualization`, `prioritizing_weights`,
  `scenario`, `pct`, `cutoff`, `n`. R's `condition_colname` is unified to scTidy's existing `condition_column`;
  `top_n_ligands` corresponds to R `top_n_ligands`. nichenetr's Seurat `assay_oi` is replaced by `source`.
- `prior` (the dict returned by `load_nichenet_prior`) and `cache_dir` are new parameters. When `prior` is not given, it is loaded only from the cache;
  there is no implicit download. The `overwrite` of `download_nichenet_prior(overwrite=False)` only controls rebuilding the local conversion cache (B).
- There is no random step, so there is no `random_seed`. The `path` of `_rds_reader.read_rds(path)` is marked B by the automatic rule (read-only input file).

## Naming batch (2026-11-25)

Only names changed; numeric results are bit-for-bit unchanged. Rules: output tables and obs/var output columns contain no `.` (`.` -> `_`). The cell ID column is
`cell_id` and the gene ID column is `gene_id` (`gene_symbol` is kept). Input column names and AnnData index names are unchanged. Old names are not aliases:
looking up a known old name raises `RenamedColumnError` (which is both a `KeyError` and a `ValueError`), with a message like
`'pct.1' was renamed to 'pct_1' (obs column)` (shared implementation: `_api_utils.check_renamed` /
`renamed_column_error`).

**Assay rule.** `qc_assay(data)` is `Spatial` when `uns['sctidy']['assay'] == 'Spatial'` (written by the spatial readers and by Seurat Spatial assay
import), and `RNA` otherwise. The QC count columns are `nCount_{assay}` / `nFeature_{assay}`.

| Category | Old name | New name | Modules involved |
|---|---|---|---|
| QC obs | `total_counts`, `n_genes_by_counts` | `nCount_{assay}`, `nFeature_{assay}` | `sc_qc.calculate_qc`, `sc_qc_filter`, `sc_qc_flags` |
| QC obs | `pct_counts_mt/ribo/hb` (and `_unknown`) | `pct_mt/pct_rb/pct_hb` (and `_unknown`) | Same as above |
| QC record | `total_counts_formula`, `n_genes_formula` | `nCount_formula`, `nFeature_formula`; `qc['assay']` is also recorded | `sc_qc` |
| scanpy QC | `qc:total_counts`, `qc:n_genes_by_counts`, `qc:pct_counts_{mt,ribo,hb}` | `qc:nCount_{assay}`, `qc:nFeature_{assay}`, `qc:pct_{mt,rb,hb}`; unknown qc_var -> `qc:pct_{name}` | `scanpy_workflow.calculate_scanpy_qc` (`qc:total_counts_{name}`, `qc:pct_counts_in_top_{N}_genes` and var metrics unchanged) |
| QC unchanged | — | `add_qc_metrics` output unchanged | `sc_qc` |
| Seurat import | `.` in meta.data / feature metadata columns | `_`; fixed names `percent.mt` -> `pct_mt`, `orig.ident` -> `orig_ident`; a conflict raises ValueError; the mapping is recorded in `uns['sctidy']['import']['renamed_columns'] = {'obs': ..., 'var': ...}` | `r_object_bridge` |
| Sample column default | `sample_column`/`batch_column`/`groupby`/`identity_column='orig.ident'` | `'sample_id'` (not copied automatically from `orig_ident`) | `sc_qc_filter`, `sc_sample_split`, `sc_composition_plotting`, `sc_embedding_plotting`, `sc_spatial_plotting`, `sc_regulon_{conditions,elastic_net,pseudotime,specificity}`, `sc_tidy_object` |
| Sample split output | `orig.ident` | `orig_ident` (`SEURAT_OUTPUT_COLUMNS`) | `sc_sample_split` |
| Cluster column | `{graph}_res.{r}`, `seurat_clusters` | `{graph_key}_res_{r}` (`format_resolution`: 0.8 -> `0_8`, 1 -> `1_0`); `seurat_clusters` is no longer written; an existing column raises an error unless `overwrite=True`; `find_snn_clusters` sets idents to the last column | `sc_snn_clustering`, `sc_tidy_object` |
| Cluster column | `leiden` (`key_added=None`), `leiden_{r}` | `leiden_res_{r}`; an explicit `key_added` is used as given | `dimensionality.cluster_leiden`, `sc_clustering.run_clustering` (`{cluster_prefix}_res_{r}`), `sc_subcluster` |
| clustree prefix | `RNA_snn_res.`, `leiden_` | `snn_res_`, `leiden_res_`; the suffix is parsed by `parse_resolution` (`[0-9]+_[0-9]+`) | `sc_clustree_plotting`, `sc_cluster_visualization` |
| markers | `pct.1`, `pct.2`, `gene` | `pct_1`, `pct_2`, `gene_id`; column order `p_value, avg_log2FC, pct_1, pct_2, adjusted_p_value, cluster, gene_id` (`p_val`/`p_val_adj` renamed on 2026-12-01) | `sc_markers`, `sc_annotation`, `overrepresentation`, `sc_nichenet` |
| score_markers | `self.average`, `other.average`, `self.detected`, `other.detected`, `mean.*`, `min.*`, `median.*`, `max.*`, `rank.*` | `self_average`, `other_average`, `self_detected`, `other_detected`, `mean_*`, `min_*`, `median_*`, `max_*`, `rank_*` | `sc_markers.score_markers` |
| trajectory DE | `gene_ID`, `pct.1`, `pct.2` | `gene_id`, `pct_1`, `pct_2` | `trajectory_differential_expression` |
| monocle2 statistics | `gene` (index of statistics / test tables) | `gene_id` | `monocle2_models` |
| CellChat evidence | `features`, `pct.1`, `pct.2`, `pvalues.adj` | `gene_id`, `pct_1`, `pct_2`, `pvalues_adj` | `_cellchat_native` |
| NicheNet | DE table `gene`, `pct.1`, `pct.2`; merge suffixes `.x/.y` | `gene_id`, `pct_1`, `pct_2`; `_x/_y` | `sc_nichenet` |
| ambient RNA | markers / evidence table `gene` | `gene_id` | `sc_ambient_rna` |
| expression violin | statistics table `gene` | `gene_id` | `expression_violin` |
| bulk limma | `gene`, `P.Value`, `adj.P.Val` | `gene_id`, `p_value`, `fdr` (changed again from `P_Value`/`adj_P_Val` on 2026-12-01, see the output column unification in batch 5); `p_value_column` accepts only `'fdr'`/`'p_value'`; old values (`adj.P.Val`, `P.Value`, `adj_P_Val`, `P_Value`) raise an error that suggests the new name | `bulk_limma`, `gsva_analysis`, `monocle2_ext_sample` |
| Up/down column | `DEGs` column with values `UP`/`DN`/`nonsig` | `regulation` column with values `up`/`down`/`not_significant`; filtered-out genes stay NA | `bulk_limma` |
| Enrichment | `pvalue`, `p.adjust`, `qvalue` | `p_value`, `adjusted_p_value`, `q_value` (was `p_adjust` in Naming batch 2, changed again on 2026-12-01, see the output column unification in batch 5) | `_ora_stats`, `_ora_go`, `fgsea_gsea`, `sc_regulon_annotation`, `gsea_plotting` |
| Doublets | `scrublet.score/class`, `scDblFinder.score/class` | `scrublet_score/class`, `scDblFinder_score/class` | `sc_doublets`, `sc_annotation`, `sc_qc_flags`, `sc_tidy_object` |
| Cell cycle | `S.Score`, `G2M.Score` | `S_Score`, `G2M_Score` (`Phase` unchanged) | `sc_cell_cycle` |
| anchor transfer | `predicted.id`, `predicted.label`, `prediction.rejected`, `prediction.score.{c}`, `prediction.score.max`, `prediction.score.margin` | `predicted_id`, `predicted_label`, `prediction_rejected`, `prediction_score_{c}`, `prediction_score_max`, `prediction_score_margin` | `sc_anchor_transfer` |
| Internal facet column | `.plot_facet` | `plot_facet` | `sc_dotplot`, `sc_composition_plotting` |
| Cell ID column | `cell`, `barcode`, `backend_cell` | `cell_id`, `backend_cell_id` | `sc_qc_plotting` (qc_table), `sc_qc_filter` (report table), `gene_score_correlation`, `cellrank_analysis` (terminal_states), `sc_cellphonedb` (id_mapping) |

**Deliberately not changed.** Dotted literals that are R/external inputs or configuration (R oracle scripts and fixtures; the clusterProfiler input table
schema: `gsea_plotting` originally read the caller-supplied `p.adjust`, required `p_adjust` from Naming batch 2, and requires `p_value`/`adjusted_p_value` from 2026-12-01; old names raise an error that suggests the new name); tables in `monocle2`/dotplot/CellPhoneDB that are named `feature`/`gene`
and mean feature labels (not gene ID output columns); EMT scoring input columns; anchor transfer's
`reference_cell`/`query_cell`; the duplicate-detection rule for the `.12g` float format.

**FASTQ memory tiers** (`fastq_resources`, by total memory in GiB):

| Total memory | Tier | Budget | Cores |
|---|---|---|---|
| < 28 | ValueError | — | — |
| 28 to < 56 | `32 GB class` | `min(floor(total - 8), 24)` | 4 |
| ≥ 56 | `64 GB class (auto ceiling)` | `min(floor(total - 8), 56)`; `reason` explains when the ceiling is hit | 8 |

A manual `memory_gb` must be ≥ 20; there is no upper limit. Measured 32 GB is the practical minimum configuration; notes on 16 GB PCs and WSL2 are in
[FASTQ_RESOURCES.md](FASTQ_RESOURCES.md).

## Naming batch 2 (2026-11-25)

Only names changed; cluster labels, QC values and table contents are unchanged. The rules for cluster columns, clustree prefixes and Seurat import in the previous section are replaced by this section.

**Cluster column rule.** `[{cluster_prefix}_]{source}_{algorithm}_res_{r}`, where `r` comes from `format_resolution` (0.8 -> `0_8`, 1 -> `1_0`). An explicit `key_added` is used as given. If a column with the same name already exists, an error is raised (unless `overwrite=True`), and the message suggests `cluster_prefix` (from Naming batch 3 the suggested value comes from the reduction name, see the next section). Each column is recorded in `uns['sctidy']['cluster_columns'][column]`: `source`, `algorithm`, `implementation`, `graph_key`, `resolution`, `random_seed` (and optionally `prefix` and the import `status`). The graph key goes only into the record, not into the column name.

**Default algorithms.** Seurat `FindClusters` defaults to Louvain (algorithm 1); the scTidy scanpy route defaults to Leiden. scTidy scanpy Louvain is igraph multilevel (`community_multilevel`, with weights and resolution; `random_seed` determines the result; single-threaded). It is not the vtraag `louvain` package, and labels may differ from scanpy's default flavor.

| Category | Old name | New name | Modules involved |
|---|---|---|---|
| Seurat route | `snn_res_{r}` (`cluster_prefix` is the graph prefix) | algorithm 1/2/3 -> `seurat_louvain_res_{r}` / `seurat_louvain_mlr_res_{r}` / `seurat_slm_res_{r}`; `cluster_prefix=None` is an optional extra prefix; idents are set to the last column; `seurat_clusters` is not written | `sc_snn_clustering.find_snn_clusters`, `sctidy_object.find_snn_clusters` |
| scanpy Leiden | `leiden_res_{r}`, `{cluster_prefix}_res_{r}` | `scanpy_leiden_res_{r}` (`cluster_prefix='harmony'` -> `harmony_scanpy_leiden_res_{r}`) | `dimensionality.cluster_leiden`, `cluster_leiden_multiresolution` (`prefix=` -> `cluster_prefix=None`, new `cluster_method`), `sc_clustering.run_clustering` (`cluster_prefix` defaults to None) |
| scanpy Louvain (new) | — | `scanpy_louvain_res_{r}`; selected with `cluster_method='louvain'` | `dimensionality.cluster_louvain`, `run_clustering`, `cluster_leiden_multiresolution`, `sctidy_object.run_clustering` |
| Subclustering | `{cluster_prefix}_res_{r}`, `{output_prefix}_res_{r}` | `{cluster_prefix}_scanpy_leiden_res_{r}` (default `subcluster_scanpy_leiden_res_{r}`), `{output_prefix}_scanpy_leiden_res_{r}` | `sc_subcluster` |
| clustree prefix | `snn_res_`, `leiden_res_` | `seurat_louvain_res_` (`prepare_clustree_overlay`/`plot_clustree_overlay`; `seurat_leiden_igraph_res_` since 2026-12-10), `scanpy_leiden_res_` (`summarize_cluster_transitions`) | `sc_clustree_plotting`, `sc_cluster_visualization`, `sc_tidy_object` |
| Monocle | — | unchanged | — |

**Column name standardization on read (`rename_columns=True`).** `read_sc_object` (all formats and the bulk `samples=` table) and `read_sc_objects` gain the keyword-only parameter `rename_columns=True`. New public `column_names.standardize_column_names(data, *, default_assay=None)` (AnnData/sctidy_object/DataFrame; returns a copy) and `column_names.ColumnsRenamedWarning(UserWarning)` (also importable from `object_io`). The former unconditional renaming on Seurat import is now controlled by this parameter.

| Rule | Old name | New name | Status |
|---|---|---|---|
| 1 dots | any `a.b`; `percent.mt`, `percent.rb`/`percent.ribo`, `percent.hb`, `orig.ident`, `S.Score`, `G2M.Score`, `P.Value`, `adj.P.Val`, `pct.1`/`pct.2`, `p.adjust` | `a_b`; `pct_mt`, `pct_rb`, `pct_hb`, `orig_ident`, `S_Score`, `G2M_Score`, `P_Value`, `adj_P_Val`, `pct_1`/`pct_2`, `p_adjust` | renamed |
| 2 Seurat clusters | `{graph}_snn_res.{r}` | `seurat_louvain_res_{r}`; with several graphs, non-default assays get a prefix (`RNA_snn_res.0.5` -> `RNA_seurat_louvain_res_0_5`); if the default assay is unknown and there are several graphs, all get a prefix; `seurat_clusters` is kept (not renamed) | inferred (Seurat default algorithm 1; same in 5.4.0 and 6.0.0) |
| 3 scanpy clusters | `leiden`, `louvain` (`uns[key]['params']['resolution']`) | `scanpy_{algorithm}_res_{r}`; `uns[key]` and `uns[key_colors]` move with it; without a resolution the column is kept with a warning; other `key_added` names are unchanged | renamed |
| 4 scanpy QC (obs) | `total_counts`, `n_genes_by_counts`, `pct_counts_{mt,ribo,hb}`; old-style `n_counts`, `n_genes` | `nCount_{assay}`, `nFeature_{assay}`, `pct_{mt,rb,hb}`; old-style names are renamed only when the check agrees and the target does not exist | verified / unverified; on disagreement, not renamed and a warning is issued |
| 5 cell cycle/doublets | `S_score`, `G2M_score`, `phase`, `doublet_score`, boolean `predicted_doublet` | `S_Score`, `G2M_Score`, `Phase`, `scrublet_score`, `scrublet_class` (`singlet`/`doublet`, same as `sc_doublets`) | renamed |
| 6 not changed | user columns, `log1p_*`, `total_counts_mt`, `pct_counts_in_top_N_genes`, gene-level var QC, uns results, obsm/obsp/layers keys | — | — |

The rule 4 check recomputes from `layers['counts']` or an integer X; `pct_*` is recomputed when var has boolean `mt`/`ribo`/`hb` flags and counts are available. Bulk objects use only rule 1. If the target name already exists (or two columns map to the same name), an error is raised that lists both columns. Each read emits one `ColumnsRenamedWarning` that lists old -> new and the status (including not renamed and the reason), and includes `'.' -> '_'; cluster columns -> {source}_{algorithm}_res_{r}` and a hint about `rename_columns=False`; there is no warning when nothing changed. The mapping is recorded in `uns['sctidy']['import']['renamed_columns']` (`obs`, `var` and the new `status`, `not_renamed`) or in the DataFrame `attrs['renamed_columns']`; Seurat import also records `import['default_assay']`. `rename_columns=False` changes no names (from Naming batch 3 it only does `.` -> `_`, see the next section). Analysis functions stay strict: an old name raises an error that gives the canonical name and suggests `standardize_column_names`. The clusterProfiler result table in `gsea_plotting` now requires `p_adjust` and no longer accepts `p.adjust`.

**Sample column in output tables.** The `sample` column in output tables was renamed to `sample_id` (input parameters such as `sample_column` are unchanged):

| Output table | Functions involved |
|---|---|
| Sample-level AUC summary | `sc_regulon_specificity.summarize_pyscenic_auc(level='sample')`; the consumer `sc_regulon_plotting.plot_pyscenic_sample_diagnostics` (an old `sample` column raises an error with a hint) |
| Pseudotime sample table | `sc_regulon_pseudotime.analyze_pyscenic_pseudotime_by_sample(level='sample')`, `summarize_pyscenic_pseudotime(level='sample')`, the per-sample profile of `analyze_pyscenic_pseudotime_r` |
| QC report summary | `sc_qc_filter.run_qc_report` (the `sample_name` parameter is kept) |
| QC audit | the batch summary of `sc_qc_flags.filter_flagged_cells`; `cells`/`summary` of `summarize_cell_retention` |
| Cell-type QC support table | `sc_annotation.summarize_celltype_qc` (`sample_id, celltype, n_cells, ...`) |
| Marker per-sample consistency detail | `sc_markers.summarize_marker_consistency` (`cluster, gene_id, sample_id, ...`) |
| Composition sample support | `sample_support` returned by `sc_pseudotime_composition.select_pseudotime_composition_bins` and others |

The `sample` column that `sc_sample_split.split_by_ident` writes to the child object's obs (matching R `obj$sample`) is obs metadata, not an output table, and was not changed in this batch.

## Naming batch 3 (2026-11-26)

Cluster labels, QC values and the column-name rules themselves are unchanged. This section changes the meaning of `rename_columns=False`, the text of the cluster name-collision hint and the handling of paired QC columns, and adds a graph-type record. The statement in the previous section that `rename_columns=False` changes no names is replaced by this section.

**A. `rename_columns=False` applies only the syntax rule.** This applies to `read_sc_object`, `read_sc_objects` and every read that goes through `column_names._rename_read`/`_rename_reads` (including the bulk `samples=` table). Every `.` in obs/var column names becomes `_`. The fixed QC names of rule 1 are not used (`percent.mt` -> `percent_mt`, not `pct_mt`), and rules 2–5 (clusters, scanpy QC, cell cycle/Scrublet) and C below are not applied. Name collisions raise an error under rule 7 (for example when `a.b` and `a_b` both exist), and the error no longer suggests using `rename_columns=False`; under `True`, collisions caused purely by `.` -> `_` also no longer give this hint. When something changes, the same `ColumnsRenamedWarning` is emitted (first line `'.' -> '_' only (rename_columns=False)`), and the mapping is recorded in `uns['sctidy']['import']['renamed_columns']` (status `renamed`); there is no warning when nothing changes. The behavior of `True` is unchanged.

**B. The cluster name-collision hint follows the naming rule.** `cluster_prefix` describes what is different about this run (such as `harmony_seurat_louvain_res_0_8`); the graph key goes only into uns, not into the column name. `_api_utils.cluster_collision_error(adata, column, *, graph_key, use_rep, prefix=None)` is called the same way in both routes (`sc_snn_clustering.find_snn_clusters`; `dimensionality.cluster_leiden_multiresolution` and `sc_clustering.run_clustering`). The reduction that this run's graph is built on is taken from the graph configuration (scanpy route: `uns[neighbors_key]['params']['use_rep']`, and `run_clustering` uses this run's `reduction`; Seurat route: `use_rep` in `uns['sctidy']['snn_clustering']['build_snn_graph']`, only when its `snn_key`/`nn_key` is this graph; the record keeps only the most recent call). It is then converted to a lowercase reduction name by `reduction_names` (names registered in `uns['sctidy']['reductions']` take priority). The message lists the graph recorded for the existing column (`uns['sctidy']['cluster_columns'][column]['graph_key']`) and its reduction, as well as this run's graph and reduction. For the existing column, the reduction is taken first from the `use_rep` recorded for that column (frozen at clustering time, see correction E below; the message says `built on 'pca'`). Only when the record lacks this field (old records) does it fall back to the reduction given by the graph's current configuration (the message says `now built on`). `cluster_prefix='<reduction name>'` is suggested only when this run's reduction name is available, differs from the existing column, and the prefixed column name does not exist yet; otherwise the message only says `pass overwrite=True or choose a cluster_prefix`. A value derived from the graph key is never suggested. Column names and labels are unchanged.

**C. Paired QC columns that map to the same canonical name.** `percent.mt` + `pct_counts_mt` (-> `pct_mt`), `percent.rb`/`percent.ribo` + `pct_counts_ribo` (-> `pct_rb`), `percent.hb` + `pct_counts_hb` (-> `pct_hb`), an existing `nCount_{assay}` + `total_counts`, an existing `nFeature_{assay}` + `n_genes_by_counts`. When both columns exist and the scanpy column would be renamed to the target name (the counts check passes or cannot be run):

| Case | Handling |
|---|---|
| Values agree (same as `_same`: rtol 1e-5, atol 1e-6, NaN equal) | Keep the column that already has the target name, otherwise keep the Seurat column, under the target name; delete the scanpy column; uns status `merged`; the warning states that both columns existed, the values agreed and they were merged into the target name; when the counts check can run and passes, the kept column is `verified` |
| Values disagree | `ValueError`: the maximum absolute difference; possible causes (computed on normalized/log X, genes filtered between the two computations, different gene-set definitions); how to fix (delete or rename one of the columns first, or read with `rename_columns=False`) |
| The scanpy column fails the counts check | Keep the original name under the original rule; this is not a paired conflict |

Several Seurat-side columns for the same target (such as `percent.mt` and `pct_mt` both existing) still raise an error under rule 7. Handling of the old-style `n_counts`/`n_genes` is unchanged. Not applicable under `rename_columns=False`.

**D. Graph-type record and warning.** Each `uns['sctidy']['cluster_columns'][column]` gains `graph_type`; column names are unchanged:

| Route | `graph_type` |
|---|---|
| Seurat (`find_snn_clusters`) | `key_added` in the `build_snn_graph` record (most recent call) -> `'snn'`, and its binary kNN graph `key_added + '_nn'` -> `'nn'`; anything else (including graphs not in that record) -> `'unknown'`. Seurat import does not convert graphs, so imported graphs have no source record |
| scanpy (`cluster_leiden`/`cluster_louvain`/`run_clustering`/`cluster_leiden_multiresolution`) | `f"{method}_connectivities"`, where `method` is taken from `uns[neighbors_key]['params']['method']` (`'umap'` if missing) |
| Imported columns (rule 2 / rule 3) | Seurat `{graph}_snn_res.{r}` -> `'snn'` (status is still `inferred`); scanpy `leiden`/`louvain` use the neighbors dict for the recorded `neighbors_key`, `'unknown'` if missing |

`find_snn_clusters` emits one `UserWarning` per call when `graph_type != 'snn'` (`skip_file_prefixes` points to the caller), stating the actual graph type and `graph_key`. When `cluster_prefix` is not passed, it suggests a marking prefix (`'nn'` -> `nn_seurat_louvain_res_0_8`; for `'unknown'` it suggests a prefix that states the graph type). It does not raise an error and does not change labels or column names. Seurat-route columns are based on the SNN graph by default; scanpy-route columns are based on the UMAP-weighted connectivities. The graph type is recorded in uns, not in the column name.

**E. Cluster column records freeze the reduction (correction).** The `build_snn_graph` record keeps only the most recent call. So after building an SNN graph on `pca` and clustering, then building a graph on `harmony` with `key_added='hsnn'`, the reduction of the existing column can no longer be obtained from the graph configuration. Therefore each new `cluster_columns` record (`find_snn_clusters`; `cluster_leiden`/`cluster_louvain`/`cluster_leiden_multiresolution`; `run_clustering`) writes `use_rep` at clustering time: the obsm key given by `graph_reduction(adata, graph_key)` (such as `'X_pca'`), or None if unknown. Imported Seurat cluster columns have `use_rep=None` (the import record has no reduction); imported scanpy cluster columns take `params['use_rep']` from their neighbors dict, or None if missing. The collision message uses this field first; the suggestion rule is unchanged. Column names, labels and other record fields are unchanged.

New internal `_api_utils` functions: `reduction_name_of`, `graph_reduction`, `snn_graph_type`, `neighbors_graph_type`. `docs/PYTHON_R_API_INVENTORY.md` and `docs/api_manifest.json` were regenerated by `scripts/source_inventory.py`.

## Plot size batch (2026-11-26)

Convention: analysis functions do not accept size parameters. Plot functions return a figure object, and the size is set when displaying or saving (plotnine `theme(figure_size=...)` / `save(width=, height=)`; Matplotlib `set_size_inches`). Figures that size themselves from their content (`plot_annotated_heatmap`, `plot_cellphonedb_interactions`) are unchanged and can be overridden afterwards. plotnine plot functions and `save(width=, height=)` of the spatial composition plot already followed the convention and were not changed. See [COMMON_API_SEMANTICS.md](COMMON_API_SEMANTICS.md#figure-size) for the full convention.

Before this, only three Matplotlib plot functions had size parameters. All three had all size parameters removed and keep the original default size internally (branch a). They were deleted directly with no alias (pre-release); old parameter names are rejected with TypeError.

| Function (and sctidy_object facade) | Old parameters | New parameters | Branch | Default creation size (inches) |
| --- | --- | --- | --- | --- |
| `velocity_analysis.plot_rna_velocity` (`plot_rna_velocity`) | `figure_width=8.0`, `figure_height=8.0` | `figsize=None` (optional override; plotnine since 2026-12-29, also `+ theme(figure_size=...)`) | (a) | 8×8 |
| `velocity_analysis.plot_velocity_result` (`plot_velocity_result`) | `umap_figure_width=10.0`, `umap_figure_height=8.0`, `figure_width=8.0`, `figure_height=8.0` | none; plotnine since 2026-12-29: `+ theme(figure_size=(w, h))` on an entry (`& theme(...)` for all embedding panels) | (a) | embedding 10×8; stream 8×8 |
| `cellrank_analysis.plot_cellrank_result` (`plot_cellrank_result`) | `figure_width=10.0`, `figure_height=8.0`, `fate_figure_width=10.0`, `fate_figure_height=8.0` | `figsize=None` (plotnine; `+ theme(figure_size=...)` on an entry) | (a) | each entry 10×8 |

Evidence (synthetic test fixtures, Agg, 80 dpi; each figure was drawn directly at 6×4 and 12×9 with the old size parameters, then drawn at the default size and resized to the same size with `set_size_inches`; the saved PNGs were compared and inspected visually; the velocity figures were later migrated to plotnine on 2026-12-29 and are resized with `+ theme(figure_size=...)` instead):

- The two velocity functions are plotnine plots since 2026-12-29: resize with `+ theme(figure_size=(w, h))` on a returned ggplot, a dict entry or the `plot_velocity_result` embedding composition as a whole (`& theme(...)` for every embedding panel); the following records the earlier Matplotlib sizing evidence. Both velocity functions display once by default after optional saving. Use `show=False` for editable figures. `plot_rna_velocity` accepts a file for a single name and a directory for a sequence (`<column>.png`). `plot_velocity_result` requires a directory (`embedding.png`, `stream.png`). The default dimensions remain unchanged.
- The two plots of `plot_cellrank_result` are plotnine compositions since 2026-12-28 (resize with `+ theme(figure_size=...)`); the following records the earlier Matplotlib version. The original implementation called `tight_layout` at creation. When shrunk to 6×4 afterwards, panel titles and x-axis labels were cut off the canvas, and colorbar ticks overlapped the y-axis labels of the neighboring panel (about 12% of pixels differed; about 5% at 12×9). After switching to `layout='constrained'` at creation (recomputed at every draw/save) and removing `tight_layout`, both figures at 6×4 and 12×9 resized afterwards with `set_size_inches` give PNGs identical pixel for pixel to figures created directly at that size (also with `bbox_inches='tight'`). Titles, axis labels and ticks are all inside the canvas, and no text overlaps across panels. The 10×8 default figures differ from the old `tight_layout` version in about 4.6–4.7% of pixels: panel width 0.192->0.203 and height 0.880->0.908 (figure fraction), smaller outer margins, and the right colorbar slightly further right. Scatter coordinates and color values are unchanged.

When `tests/trajectory/test_velocity_plotting_batch.py` compares with the py_scripts oracle, the plotnine plots are drawn at the default size and then with the oracle's figure sizes appended as `theme(figure_size=...)`, and coordinates, line segments, arrows, colours, sizes and figure size are compared. `tests/trajectory/test_cellrank_plotting.py` appends `theme(figure_size=...)` with the oracle's figure sizes (6×3 and 7×4), compares coordinates, point areas and drawn colours, and checks that no text leaves the canvas after resizing. Old parameter names are all rejected with TypeError. `docs/PYTHON_R_API_INVENTORY.md` and `docs/api_manifest.json` were regenerated by `scripts/source_inventory.py`.

## History batch (2026-11-26)

No existing public signature, default or scientific computation changed; a record layer and read-only facades were added. See [ANALYSIS_HISTORY.md](ANALYSIS_HISTORY.md) for the full behavior.

| New | Signature | Decision |
| --- | --- | --- |
| `history.get_history` | `get_history(data)` | Accepts AnnData/sctidy_object and returns a DataFrame (columns `step, function, module, input, output, params, defaults, versions, timestamp`); params/defaults/versions are parsed into dicts and output is decoded into summary values; function keeps the actual called name (`sctidy_object.<Method>` for facades); other types raise TypeError |
| `history.session_history` / `clear_session_history` | no parameters | A bounded (1000) in-process session log, including calls that only return tables; clear also resets the step counter |
| `history.set_history_recording` | `set_history_recording(enabled)` | Accepts only bool (otherwise TypeError) and returns the old value; a process-level switch (applies to all threads, not per thread), on by default; when off, neither the object nor the session log is written |
| `history.methods_text` | `methods_text(data=None, *, session=False)` | Exactly one of `data` and `session=True` must be given (ValueError); non-bool `session` raises TypeError; returns a deterministic English str without timestamps |
| `sctidy_object.get_history` / `methods_text` | `(self)` | Equivalent to `get_history(obj)` / `methods_text(obj)` respectively; no `single_threaded` added; they do not record themselves |

- Recording point: the wrapper of `_threads.single_threaded`, only for the outermost successful call (a separate thread-local depth counter). Thread-limit semantics, `functools.wraps`, signatures and `skip_file_prefixes` behavior are unchanged. A facade is recorded once as `sctidy_object.<Method>`; failed calls are not recorded.
- Writing: to the returned independent object (including object values in a returned dict); to the input only when `inplace=True`. Non-inplace calls do not modify the input (even when they return the input itself); the record uses copy-on-write replacement, and a shared `uns` is detached first. This is the only extra write that public functions make to returned objects. DataFrames (including `attrs`) are not changed.
- Storage: `uns['sctidy']['history']`, keys `'0001'`…, values only str/int. `output`, `params`, `defaults` and `versions` are all JSON strings (sort_keys, limit 4000 characters), so a plain anndata `write_h5ad`/`read_h5ad` round trip is lossless (`step` may be read back as a NumPy integer), and no scTidy-specific save/read function is needed. Older non-JSON output is decoded to the same value on read. A record that contains only history is not treated as a registration.
- params stores only explicit arguments that differ from the signature default. `defaults` stores the actual values of the remaining parameters whose defaults are scalars or short scalar containers (including explicitly passed values that equal the default). Both are summarized by the rules in [ANALYSIS_HISTORY.md](ANALYSIS_HISTORY.md#what-is-recorded); data is never stored; JSON limit 4000 characters. versions reads, via `importlib.metadata`, the backends imported by the recorded function's module, without extra imports.
- Methods text: facade calls are named after the public module function they delegate to (resolved from the lazy import and call in the facade source, not a hand-written mapping; for example `NormalizeData` -> `normalize_log1p`). Each template declares its key parameters in `_methods_registry.KEY_PARAMETERS`, and their actual values are always written (the explicit value first, otherwise the recorded default; a `None` default is not written); other explicit methodological parameters follow. Storage/IO/execution parameters (`source`, `layer`, `key_added`, `overwrite`, `inplace`, `copy`, `set_x`, output paths/directories, `verbose`/`show`/`progress`, storage keys, thread and memory limits and so on) are defined in one place by `_methods_registry.PLUMBING_NAMES`/`PLUMBING_SUFFIXES`; they are not written into the text but are kept in history.
- Methods references use only entries that already exist in files in the repository, and the source file is recorded in `_methods_registry.REFERENCES`. A method without an in-repository reference is named without a citation; no DOI is generated.
- h5ad files with history, or objects from two runs of the same call, are no longer byte-for-byte equal (timestamps, facade and function names). Tests that compare objects from two runs (`tests/test_common_api_semantics.py`, `tests/qc/test_qc_composition.py`, `tests/io/test_seurat_h5ad_roundtrip.py`) drop history (or the `read_sc_object` step added by the public reader) when comparing, and also assert the recorded function names; other fields are not loosened.
- `docs/PYTHON_R_API_INVENTORY.md` and `docs/api_manifest.json` were regenerated by `scripts/source_inventory.py` (including the private module function `_methods_registry.is_plumbing` added by the acceptance fix; public signatures unchanged). The per-module AST parameter list below was not regenerated in this batch.

## Version unification U1 (2026-11-26)

Baseline = the legacy R environment: R 4.4.3 / Seurat 5.4.0 / Bioconductor 3.20. Ports that exist only for Seurat 6 were kept in the repository-local, unpackaged `internal/seurat6/` until the Seurat 6 update (update 2026-11-28: the baseline changed to R 4.6.2 / Seurat 6.0.1, these ports were added back to `sctidy/`, the staging directory `internal/seurat6/` was deleted, backup at `backups/pre-delete-internal-seurat6-20261128/`). This batch does not change any numeric result of the code that stays in `sctidy/`; pre-U1 file backups are in `validation/backup-unify1-20261126/`.

| Item | Decision |
| --- | --- |
| Seurat-6-only ports | `sc_sample_density`, `_scslide_core`, `_kernel_pls`, `trajectory_differential_expression`, `_glmgampoi_122`, `sc_annotated_heatmap`, `_destiny_diffmap` and `dimensionality.run_diffusion_map` moved out of the package (with tests, fixtures, docs and licenses); `_r_random`, `_r_hclust`, `_rplot_scales` are kept (used by other modules); the R RNG tests moved to `tests/_r/test_r_random.py` |
| Research GAM | The Poisson / joint-smooth research fitters moved to `internal/research-gam/`; the package keeps only the Gaussian single `cs` smooth (`_gam_cs`) |
| Historical snapshots | The scDblFinder development-v3 simulation, the velocity backend snapshot and its tests, ordered-validation `load_validation`, the spatial SCT source byte comparison, `_legacy_source` and the py_scripts flat-loader tests moved to `internal/legacy/` |
| Unused private names | Deleted `_GRAPH_OPTIONS`, `_cal_ncenter`, `_GSEA_COLUMNS` and the `eigen` alias of `_gam_cs` |
| `fastq_resources.resolve_fastq_resources` | Deleted the `samtools_threads` / `samtools_memory_mb` parameters and return fields; passing them raises `TypeError` |
| Dependency declarations | Deleted the `cellphonedb` extra (and its reference in `all`) and `requirements/cellphonedb.txt`; deleted the `mssm==1.2.5` pin |
| GO snapshot build | The private `gene_annotation_db._build_go_annotation_db` moved to the development script `scripts/build_go_annotation_db.py` (function body unchanged; not in the wheel) |
| `get_metadata` / `get_features` / `get_embedding` / `fetch_data` / `summarize_composition` | Removed the single-choice `format` argument. These functions always return pandas tables. |
| `auc_mtx` key, old `celltype` schema | Kept: the original R scripts (`plot_pyscenic_auc_ggplot.R`, `analyze_pyscenic_modules.R`, `integrate_pyscenic_evidence.R`) accept them too, and they may come from external R results, not only old scTidy output |
| scDblFinder recorded version | `_scdblfinder.VERSION` = `'scDblFinder-1.28.0-port'` (since 2026-11-27; before that `'scDblFinder-1.20.2-port'`, earlier `'sctidy-style-3.0-development'`); written to `uns['sctidy']['scdblfinder']['algorithm_version']`; `remove_doublets` recognizes its own records by this value; objects scored before U1 or by the 1.20.2 port must be rescored |
| SoupX oracle | Switched to SoupX 1.6.2 in the legacy Rscript and legacy R library |

## Version unification U2 (2026-11-26)

Only one validated implementation is kept for each algorithm/helper function. Pre-U2 file backups are in `validation/backup-unify2-20261126/`; the per-call-site old/new comparison scripts and results are in `validation/unify2-tools/` (`probe_families.py`, `probe_dist_vs_r.py`).

| Item | Canonical implementation | Call sites switched / independent implementations kept |
| --- | --- | --- |
| Benjamini–Hochberg | New private module `_r_stats.p_adjust(p, method, n=None)` / `p_adjust_bh`: in the form of R `p.adjust` (NA kept; default n = number of non-NA values; `n=` can be set explicitly; `n <= 1` returns the input unchanged; `n` smaller than the number of non-NA values raises an error), all 8 methods; BY uses `_r_stats.r_sum` | `fgsea_gsea` (the former `_p_adjust` and `_ld_sum`), `expression_violin._r_bh`, `sc_cell_calling._bh` (the call families are all tested Monte Carlo p-values with no NaN), `sc_ambient_rna._bh` (the old behavior where any NaN makes the whole family NaN is kept at the call site), `monocle2_differential._bh` and its users `monocle2_smooth` / `monocle2_models` / `monocle3_models` / `monocle3_graph_test` (p-values all come from `chi2.sf` or are already filtered to finite values); difference from the old implementations ≤ 2.2e-16. Kept: `spatial_analysis._bh_full` (deliberately uses the full family length as n); the `p*m/i` operation order and pi0 of the qvalue package are handled by the private module `_qvalue` (a replica of qvalue 2.46, which replaced `fgsea_gsea._qvalue` on 2026-11-27); library calls to scipy `false_discovery_control` / statsmodels `multipletests` / gseapy are not hand-written copies and were not changed |
| R `quantile(type = 7)` | `_r_stats.r_quantile7(values, probs)` (vectorized; formerly `sc_cell_cycle._r_quantile7`; empty input not handled) | `sc_cell_cycle`, `expression_violin`, `sc_aucell_thresholds`, `sc_nichenet` (empty input -> NaN is kept at the call site); difference 0 |
| R `mean` | `_r_stats.r_mean`: long-double sequential sum / n, then one residual correction when the result is finite (summary.c); empty input -> NaN | `sc_qc_filter`, `gene_score_correlation`, `sc_dotplot`, `_seurat_louvain` (empty input or non-finite values -> NaN is kept at the call site), and the formerly non-R-exact `sc_aucell_thresholds._mean` (long-double pairwise sum, no finiteness check) and `sc_nichenet._r_mean` (float64 pairwise sum). Kept: `sc_dotplot._r_sum` (returns an extended-precision scalar for later long-double arithmetic), `sc_regulon_specificity._mean` and `sc_expression_comparison._mean` (scale first to prevent overflow; not replicas of R `mean`) |
| NA rule of R `dist` | `_r_hclust.r_dist(..., allow_na=False)`; with `allow_na=True`, euclidean / maximum / manhattan / minkowski follow R distance.c: NA columns are skipped pair by pair, and the sum is scaled by `count/ncol` (maximum is not scaled); no usable column -> NA -> error | `sc_regulon_pseudotime._r_dist` (formerly scipy `pdist` + hand-written NA scaling) now uses `r_dist(..., allow_na=True)`; non-finite bins are treated as NA, and no common finite bin raises the original error message; scipy `linkage` + custom leaf order unchanged; `monocle2_heatmap` clustering unchanged. On random matrices with NA/ties, the new distance agrees bit for bit with R 4.4.3 `dist` (the old implementation differed by ≤ 1.8e-15, and linkage occasionally differed with ties) |
| Identical small helpers | `sc_qc_filter._r_levels`; `_api_utils.nonempty_strings` (formerly `expression_violin._label_list` and `monocle2_plotting._strings`, identical word for word); `tidy_table._metadata_columns` (`single_cell._columns` now re-exports it) | Kept: `sc_trajectory_input._r_levels` (R split/table semantics) and validator variants such as `_positive_int` / `_integer` |
| `single_cell._table` | Removed the private `format` argument and `_check_format` | The output type is fixed. |
| GAM R references | Regenerated with env1119 R 4.4.3 / mgcv 1.9-4 (`Rscript --vanilla`) from the original inputs and settings, and written in place: `tests/data/gam_cs_native_r_reference.json` (the archived exporter `reproduce_native_reml.py` run unchanged; version header written by R), `tests/fixtures/gam/run-20261112-k-range/oracle/reference.csv` and `.../run-20261112-weighted-isolation/reference.csv` (direct output of the archived `reference.R`). Old/new differences: native fit ≤ 5.2e-9, EDF ≤ 9.1e-8, λ relative ≤ 4.9e-8; weighted fit ≤ 1.0e-8, λ relative ≤ 7.7e-7; k-range fit ≤ 9.9e-3 (relative ≤ 6.3e-5, the k = 99 uneven case), λ relative ≤ 5.4e-5; mp and convergence all identical; test tolerances unchanged | Later, U3 used `tests/fixtures/gam/exporters/export_gam_references.py` + `gam_cs_refit.R` (inputs passed to R as raw float64 binary) on the same R 4.4.3 / mgcv 1.9-4 to regenerate `gam_contract_matrix.json`, `gam_cs_r_reference.json`, `gam_cs_k25_r_reference.json`, `gam_cs_k20_fixed_penalty_r_reference.json`, `gam_high_k_r_reference.json` (`gam_cs_r_reference.json` was previously fitted with an R 4.5.3 / mgcv 1.9-5 research library, and the other four with R 4.5.3 / mgcv 1.9-4). U4 regenerated the k-range `reference.csv` with the same binary input path (`regen_k_range_reference.py`), removing a 1 ulp parsing offset by `read.csv` in x for 8 uneven_1 cases. Not recaptured: `gam_*_reduction_r_reference.npz`, `gam_long_ddot_r_reference.npz`, `run-20261111-contract/*-dsymv-step*.npz` are captures of OpenBLAS 0.3.33 arithmetic, not mgcv output; recapturing them would change the bit-level targets, so it is a scientific decision |

## Naming batch 4 (2026-11-30)

Public parameter names were unified across the whole package. Only parameter names changed: defaults, value ranges, validation, numeric results and random streams are unchanged. No old-name aliases are kept; old keywords raise `TypeError` directly. Record keys already written to `uns`/`attrs`/history, DataFrame output columns, plan/resource return fields, CLI flags, private helper parameters and the frozen snapshots in `benchmarks/` are all unchanged. This section replaces the U-status notes above for seeds, threads, `num_dim` and `library_key` (these names no longer exist in public signatures).

**Rules**

| Role | Canonical name | Note |
| --- | --- | --- |
| Random seed | `random_seed` | Same as API batch 2. A separate seed of the backend itself is kept as its own prefixed parameter (the enrichit engine seed of `run_fgsea_gsea` -> `enrichit_seed`). |
| Parallelism | `n_jobs` | Same as scikit-learn/Scanpy; formerly `cores`/`threads`/`num_workers`. Vendor CLI flags (`--localcores`, `--threads-num`) are unchanged. The returned `resources['cores']` and the plan/record field `cores` were renamed to `n_jobs` on 2026-12-01 (see "Record key `cores` -> `n_jobs`" below). |
| Significance cutoff | `p_value_cutoff`, `adjusted_p_value_cutoff`, `q_value_cutoff`, `fdr_cutoff` | Named with the full statistic name + `_cutoff`. Names with a target keep their prefix (`partition_q_value_cutoff`, `rho_fdr_cutoff`, `marker_fdr_cutoff`, `motif_similarity_fdr_cutoff`). Cutoffs that are not p/q/FDR, such as `threshold` and `logfc_threshold`, are not in this batch. |
| Counts | `n_<plural noun>`; iteration limit `max_iter` | Same as `n_neighbors`, `n_comps`, `n_top_genes`. |
| obs / table column names | `*_column` | Same as `sample_column`, `batch_column`, `gene_column`. AnnData slot keys (keys of `obsm`/`obsp`/`uns`, such as `coordinate_key`, `neighbors_key`, `key_added`) stay `*_key`. |
| Gene symbol column / gene set | `gene_symbol_column`, `gene_set` | The `geneset` of NicheNet `run_nichenet` is a direction mode `'DE'/'up'/'down'`, not a set of genes, so it was renamed to `regulation` (consistent with the `up`/`down` values of the bulk limma output column `regulation`; the values `'DE'`/`'up'`/`'down'` and the default `'DE'` are unchanged). The `geneset` of `predict_ligand_activities`/`get_weighted_ligand_target_links` is a set of genes, so it was renamed to `gene_set`. |

**Rename table (public functions and `sctidy_object` methods)**

| Old name | New name | Functions |
| --- | --- | --- |
| `seed_use` | `random_seed` | `run_sctransform`, `sctidy_object.run_sctransform` |
| `seed` (enrichit engine seed) | `enrichit_seed` | `run_fgsea_gsea` |
| `cores` | `n_jobs` | `resolve_fastq_resources`, `plan_cellranger_workflow`, `run_cellranger_workflow`, `fastq_to_object`, `plan_starsolo_workflow`, `run_starsolo`, `plan_visium_workflow`, `plan_visium_hd_workflow` (and the run entry points that forward to them) |
| `threads` | `n_jobs` | `run_gsva`, `run_preranked_gsea`, `run_cellphonedb_statistical`, `plan_stereoseq_workflow` |
| `num_workers` | `n_jobs` | `run_pyscenic_grn`, `run_pyscenic_aucell`, `run_pyscenic_cistarget` |
| `pvalue_cutoff` | `p_value_cutoff` | `run_fgsea_gsea`, `annotate_pyscenic_regulons_go_kegg` |
| `pvalue` | `p_value_cutoff` | `run_cellphonedb_statistical` |
| `qvalue_cutoff` / `qvalue_threshold` / `q_value_threshold` / `qval_thresh` | `q_value_cutoff` | `annotate_pyscenic_regulons_go_kegg` / `learn_monocle3_graph` / `run_monocle2_model_tests` / `compute_monocle3_partitions` |
| `partition_qval` | `partition_q_value_cutoff` | `monocle3_cluster_cells`, `monocle3_find_gene_modules` |
| `padj_cutoff` / `p_val_adj_threshold` | `adjusted_p_value_cutoff` (from 2026-12-01 this also applies to the `parameters`/`attrs` record keys that both write) | `compare_marker_sets` / `find_all_markers`, `filter_all_markers` |
| `fdr` / `max_fdr` | `fdr_cutoff` | `select_droplet_cells` / `analyze_pyscenic_pseudotime_by_cell` |
| `rho_max_fdr`, `marker_fdr` | `rho_fdr_cutoff`, `marker_fdr_cutoff` | `auto_estimate_ambient_contamination` |
| `motif_similarity_fdr` | `motif_similarity_fdr_cutoff` | `run_pyscenic_cistarget` |
| `npcs`, `ncells`, `nboot`, `nfolds`, `ndist`, `nstart` | `n_pcs`, `n_cells`, `n_boot`, `n_folds`, `n_dist`, `n_start` | anchor transfer, `run_sctransform`, `infer_cellchat_communication`, `select_pyscenic_elastic_net`, `run_fastmnn`, `build_niche_assay` |
| `ncenter` | `n_centers` | `ddrtree` |
| `nclust` / `num_clusters` / `harmony_nclust` | `n_clusters` / `n_clusters` / `harmony_n_clusters` | `run_harmony` / monocle2 clustering and heatmaps / `rerun_subclustering` (until 2026-12-17) |
| `num_dim` | `n_dims` | monocle2/monocle3 dimensionality reduction and preprocessing |
| `niters` / `num_iter` / `n_iterations` | `n_iter` | `call_droplet_cells` / `monocle3_cluster_cells` / `run_scdblfinder` |
| `maxiter` / `iter_max` | `max_iter` | `run_mfuzz` / `build_niche_assay` |
| `nmads` | `n_mads` | QC preview/filtering/flagging, `split_by_ident` |
| `num_paths` | `n_paths` | `order_monocle2_ica_cells` |
| `permutation_num` / `iterations` | `n_permutations` | `run_preranked_gsea` / `run_cellphonedb_statistical` |
| `batch_key`, `capture_key`, `cluster_key`, `clusters_column`, `condition_key`, `donor_key`, `label_key`, `library_key`, `pair_key`, `sample_key` | the matching `*_column` (`clusters_column` -> `cluster_column`) | `select_highly_variable`, ambient RNA, `run_scdblfinder`, monocle2 sample tests, reference mapping, spatial SCT, sample design/differential abundance |
| `symbol_column` | `gene_symbol_column` | `add_enrichment_gene_symbols`, `check_sc_input` |
| `geneset` | `gene_set` / `regulation` | See above |

**Kept names**: `alpha` (DESeq2 significance level, glmnet mixing parameter, plot transparency; three different meanings, all original software terms); `n_comps`/`n_components`/`n_dims` are not merged (output dimension, number of dimensions used and backend latent dimension differ); `output_key`/`result_key`/`key_added` and the AnnData slot `*_key`; R parameter names are quoted by their original R names in descriptive text; `_methods_registry.KEY_PARAMETERS` has been updated to the new names.

`docs/PYTHON_R_API_INVENTORY.md` and `docs/api_manifest.json` were regenerated by `scripts/source_inventory.py`. In the per-module list below, renamed parameters are marked [R] (that list does not include the four later-added modules `monocle2_ext_sample`, `sc_fastmnn`, `sc_sctransform`, `spatial_niche`).

## Naming batch 5 (2026-11-30)

Continues batch 4: no old-name aliases are kept, and old keywords raise `TypeError` directly. Defaults, value ranges and numeric results are unchanged (see below for the unit conversion of `max_dense_bytes`). This section replaces the K marking of `lfc_cutoff` in the NicheNet section above and the `max_dense_gb` entry in the "candidates" table.

**Parameter renames**

| Old name | New name | Functions |
| --- | --- | --- |
| `lfc_cutoff` | `log2_fc_cutoff` | `run_nichenet`, `sctidy_object.run_nichenet` |
| `logfc_threshold` | `log2_fc_cutoff` | `run_trajectory_de` (this function only; the `logfc_threshold` of `find_all_markers`/`find_conserved_markers` takes its log base from the `base` parameter, has the same name as in Seurat, and is kept) |
| `fold_change_threshold` | `fold_change_cutoff` | `compare_monocle2_groups`, `compare_monocle2_states`, `identify_monocle2_branch_genes`, `prepare_monocle2_branch_volcano` |
| `tune_thresh` | `tune_threshold` | `run_singler` |
| `min_size`/`max_size`, `min_gs_size`/`max_gs_size` | `min_gene_set_size`/`max_gene_set_size` | `fgsea_multilevel`, `run_fgsea_gsea`, `run_gsva`, `enrich_gene_sets`, `run_preranked_gsea`, `annotate_pyscenic_regulons` (consistent with the existing `run_overrepresentation_analysis`) |
| `minimum_cells_per_group` | `min_cells_per_group` | `infer_cellchat_communication` |
| `normalization` / `norm_method` | `normalization_method` | `summarize_state_expression`, `summarize_celltype_state_expression`, `generate_sample_object` / `prepare_monocle2_expression`, `fit_monocle2_trajectory`, `monocle3_preprocess_cds`, `monocle3_aggregate_gene_expression` (consistent with the existing `find_transfer_anchors`, `run_seurat_integration`) |
| `top_n_genes` | `top_n` | `run_overrepresentation_analysis` |
| `num` | `n_grid_points` | `calculate_monocle2_abcs`, `calculate_monocle2_ilrs`, `prepare_monocle2_pseudotime_heatmap`, `prepare_monocle2_branched_heatmap` |
| `resolution_parameter` | `resolution` | `cluster_monocle2_cells` |
| `max_dense_gb=1.0` | `max_dense_bytes=20_000_000_000` | `scale_data`, `sctidy_object.scale_data`, `rerun_subclustering`, `run_samples_integration` (compares `dense_bytes > max_dense_bytes`; the original limit `1.0 * 1e9` was raised to 20 GB on 2026-12-08 so that ordinary datasets scale without an explicit budget) |
| `max_dense_elements=100000000` | `max_dense_bytes=800_000_000` | `run_rctd` (converted at 8 bytes per float64 element; equivalent to the original element limit) |

Record keys that were already written follow the public parameter renames (2026-12-01, see "Record keys" below). The earlier exceptions (2026-12-01, see "Record keys" below): `parameters['padj_cutoff']` of `compare_marker_sets` -> `adjusted_p_value_cutoff`, the attrs key `p_val_adj_threshold` of `filter_all_markers` -> `adjusted_p_value_cutoff`, the `gsea_plotting` curve attrs keys `pvalue`/`p_adjust` -> `p_value`/`adjusted_p_value`. Backend call keywords (gseapy `min_size`, enrichit `min_gs_size` and so on) are unchanged.

**Monocle significance cutoff parameters**: the `q_value_cutoff` of `run_monocle2_model_tests` -> `fdr_cutoff` (applies to BH values); the `q_value_cutoff` of `learn_monocle3_graph` and `sctidy_object.learn_monocle3_graph` -> `adjusted_p_value_cutoff` (on 2026-12-01 the loop-closure link test changed from BH to Holm, consistent with R `connect_tips`/`compute_partitions`, see below); the `q_value_cutoff` of `compute_monocle3_partitions` -> `adjusted_p_value_cutoff`, and the `partition_q_value_cutoff` of `cluster_monocle3_cells`, `find_monocle3_gene_modules` and `sctidy_object.cluster_monocle3_cells` -> `partition_adjusted_p_value_cutoff` (applies to Holm values). The record fields `qval_thresh` and `partition_qval` were renamed to `adjusted_p_value_cutoff` and `partition_adjusted_p_value_cutoff` (see "Record keys" below).

**learn_monocle3_graph loop-closure test aligned with R (2026-12-01, user approved)**: R 1.4.26/1.4.27 `learn_graph` -> `connect_tips` -> `compute_partitions` applies `stats::p.adjust` with the default Holm method to the K×K link p-value matrix. scTidy used BH before and now uses Holm. The matrix contains only principal nodes that have cells (R factor levels); nodes without cells take no part in the test or in loop closure. The neighbor count limit changed to R's `min(k, n_cells - 2)` (formerly `max(5, min(k, n_cells - 1))`). R fixes the cutoff at 0.05 in `connect_tips`; scTidy exposes it as `adjusted_p_value_cutoff` (default 0.05). Deviations kept and recorded: cell assignment uses the final principal nodes (R uses the initial kmeans labels, whose medoids move during optimization); neighbors are exact Euclidean (R depends on `nn_control`); zero-variance/NaN links get p = 1 (R gives 0, which counts as significant). `tests/trajectory/test_monocle3_r_oracle.py::test_loop_closure_link_matrix_matches_compute_partitions` checks the Holm matrix against R `compute_partitions` (rtol 1e-10).

**Record keys (user approved)**: the Harmony record `nclust`/`effective_nclust` -> `n_clusters`/`effective_n_clusters` (values unchanged; when not specified, `n_clusters='backend_default'`).

**Record keys named the same as public parameters (2026-12-01, user approved)**: keys in parameter/provenance records that copied old public parameter names were renamed to the current public names. Values are unchanged, and the old keys are not kept: `ncenter`->`n_centers` (DDRTree); `sample_key`->`sample_column` (differential expression, pseudobulk, sample analysis, monocle2 sample extension); `condition_key`->`condition_column`; `donor_key`/`label_key`->`donor_column`/`label_column`; `pair_key`->`pair_column`; `capture_key`/`cluster_key`->`capture_column`/`cluster_column` (SoupX record); `clusters_column`->`cluster_column`, `n_iterations`->`n_iter` (scDblFinder config); `library_key`->`library_column` (sctransform metadata); `fold_change_threshold`->`fold_change_cutoff` (monocle2 differential/BEAM/volcano); `num_paths`->`n_paths`; `num_dim`->`n_dims` (monocle3 UMAP); `norm_method`/`normalization`->`normalization_method` (monocle2/monocle3, expression comparison, sample object); `qval_thresh`/`partition_qval`->`adjusted_p_value_cutoff`/`partition_adjusted_p_value_cutoff` (monocle3 Holm cutoffs); `summarize_celltype_qc` attrs `sample_key`/`celltype_key`->`sample_column`/`cell_type_column`; NicheNet `lfc_cutoff`/`geneset`->`log2_fc_cutoff`/`regulation`; `npcs`->`n_pcs` (anchor transfer); `niters`->`n_iter` (cell calling); CellPhoneDB `iterations`/`pvalue`->`n_permutations`/`p_value_cutoff`; spatial niche `nstart`/`iter_max`->`n_start`/`max_iter`; `nfolds`->`n_folds`; `num_workers`->`n_jobs`; `max_fdr`->`fdr_cutoff`; `minimum_cells_per_group`->`min_cells_per_group` (CellChat). Keys that copy backend fields are kept: CellChat `nboot`/`Kh`, seurat_umap `seed_use`, `batch_key` in Scanpy `uns['hvg']`, mfuzz `maxiter`, qc `nmads`, fastmnn `ndist`, singler `tune_thresh`, sctransform `ncells`, leiden `n_iterations`. Private function parameters and backend call keywords (such as `r_kmeans(nstart=, iter_max=)`) are unchanged. Checked by `tests/test_api_parameter_names.py::test_no_retired_record_keys`.

**DataFrame functions, first batch (2026-12-01, user approved)**: `sctidy.core.verbs` adds the value functions `case_when`, `recode`, `coalesce`, `str_c`, `n` and the table functions `slice_head`, `slice_sample`, `distinct`, `rename`, `join` (the function forms accept sctidy_object/AnnData/DataFrame, with same-named `sctidy_object` methods). `filter`/`subset` gain `drop_levels=False`, `arrange` gains `na_position='last'`, and `mutate`/`summarise` gain `by=None`. Defaults and behavior of existing parameters are unchanged; `mutate` also copies arrays/Series passed in by the caller (object cells are deep-copied, as in the former `mutate_columns`). `rename_columns`, `mutate_columns`, `arrange_rows` and `distinct_rows` of `tidy_table` were deleted with no aliases (see the "Deleted functions" table above for the mapping). The pure pandas implementation moved to the private `core/_tidy_frame.py`; the public names live only in `verbs`. Deliberate differences from dplyr: `slice_head(order_by=)` merges `slice_max`/`slice_min` (`with_ties = FALSE`); `join` defaults to `relationship='many-to-one'` and checks it, NA keys do not match, key types must match, and non-key columns with the same name require `suffix`; `recode` checks for keys that do not exist; `case_when`/`coalesce` raise an error on mixed value types, and string results are categorical (levels in case order); `slice_sample` uses `random_seed` (NumPy `default_rng`).

**DataFrame functions, second batch (2026-12-01, user requested)**: `sctidy.core.verbs` adds `bind_rows`, `pivot_longer`, `pivot_wider`. They accept only DataFrames (an object raises `TypeError` with a hint to use `obj.meta`/`fetch`) and have no `sctidy_object` methods. Parameter names follow tidyr's `names_to`/`values_to`/`names_from`/`values_from`/`values_fill`/`names_sep`; `.id` -> `id_column`, `id_cols` -> `id_columns`, `values_drop_na` -> `drop_na`, plus new `index_to` (keeps the original row names) and `ignore_index`. Deliberate differences from dplyr/tidyr: `bind_rows` raises an error when column value types differ (no conversion to object/character), row names must be unique (otherwise an error with a hint to use `ignore_index=True`), and ordered categoricals with different levels raise an error; the result of `pivot_longer` has a `RangeIndex`, and `names_to` is categorical; in `pivot_wider`, new columns from a categorical `names_from` follow the level order (only levels that occur, like tidyr `names_sort = TRUE`), several `names_from` columns follow column-by-column nested order (tidyr uses the order in which combinations first appear), duplicate combinations raise an error directly (tidyr warns and creates a list column), missing values in `names_from` raise an error, the type of `values_fill` must match the column, and integer columns with no NA after filling stay `int64`.

**DataFrame functions, third batch (2026-12-01, user requested)**: `sctidy.core.verbs` adds `separate` and `unite` (the function forms accept sctidy_object/AnnData/DataFrame, with same-named `sctidy_object` methods that act on obs). `separate` is designed after tidyr `separate_wider_delim`: `sep` matches literally (not a regular expression; the old tidyr `separate` defaults to the regex `[^[:alnum:]]+`), the values and default (`'error'`) of `too_few`/`too_many` are the same as in tidyr, `names` -> `into` (`None` skips a piece), and `cols_remove` -> `remove`. Categorical columns split into categoricals (levels in the original level order), and with `remove=False` the new columns follow right after the original column (tidyr puts the original column last). `unite` renames `col` -> `column` and `na.rm` -> `skip_na`. Deliberate differences from tidyr: missing values give NA by default (tidyr writes the string `"NA"`), and with `skip_na=True` an all-missing row gives NA (tidyr gives `""`); a new column name that clashes with an existing column not being united raises an error. Removing the registered idents column on an object raises an error.

**Record key `threads` -> `n_jobs` (2026-12-01, user approved)**: the plan field `threads` of `plan_stereoseq_workflow` (the replay check in `execute_stereoseq_workflow` updated to match), `provenance['threads']` of `run_cellphonedb_statistical`, and `threads=1` in the diagnostics of `reduce_monocle2_dimension` and `order_monocle2_ica_cells` were unified to `n_jobs`; values unchanged. Vendor CLI flags (SAW `--threads-num`), backend call keywords (gseapy `threads=`, `_cellphonedb_native.call(threads=)`), `_vendor_env.vendor_env(threads=)` and the STARsolo plan field `index_threads` (the number of extra samtools `-@` threads) are unchanged.

**Record key `cores` -> `n_jobs` (2026-12-01, user approved)**: `cores` in the dict returned by `resolve_fastq_resources`, the plan field `cores` of Cell Ranger (`plan_cellranger_workflow`), STARsolo (`plan_starsolo_workflow`/`run_starsolo`) and Space Ranger (`plan_visium_workflow`, `plan_visium_hd_workflow`), and `uns['sctidy']['fastq_workflow']['cores']` written by `fastq_to_object` (Cell Ranger and STARsolo) were unified to `n_jobs`. Values are unchanged, and the plan replay checks (Cell Ranger canonical rebuild, `_resources_match` for Space Ranger/SAW) now read `n_jobs`. `available_cpus` and vendor CLI flags (`--localcores`, `--runThreadN`, `--threads-num`) are unchanged. No alias is kept: previously saved plans or h5ad records that contain `cores` cannot be replayed directly; the plan must be regenerated. With `run=True`, if `execute_cellranger_workflow`, `execute_visium_workflow` and `execute_stereoseq_workflow` find `cores`/`threads` still in the plan or in `resources`, they raise `ValueError` and name the plan function to call (instead of the former `KeyError: 'n_jobs'`).

**Output column unification (scTidy-native tables)**. Statistic columns are unified as: raw p-value `p_value`; a corrected value that is always BH `fdr`; `adjusted_p_value` when the correction method depends on the method/parameters (it does not claim to be an FDR); Storey q-value `q_value`. The Monocle family, the limma family, pseudobulk DESeq2/edgeR QL, and, from 2026-12-01 (user approved), the Seurat marker, clusterProfiler and fgsea tables that mirror R are all renamed this way (see below). From 2026-12-01 (user approved class A), effect columns use snake_case at the public boundary (see "Class A effect columns" below). `t`, `stat`, `F`, `LR`, `pct_1`, `pct_2` and `log2err` keep their names. The only places that still keep R names are verbatim R warning/message texts (such as the failure message of `qvalue::qvalue()`). (The `gsea_plotting` curve attrs keys `pvalue`/`p_adjust` -> `p_value`/`adjusted_p_value`, the `compare_marker_sets` parameter record key `padj_cutoff` -> `adjusted_p_value_cutoff` and the `filter_all_markers` attrs key `p_val_adj_threshold` -> `adjusted_p_value_cutoff` were renamed on 2026-12-01, see "Record keys" in batch 5.) Old column names exported from R are not aliases: the downstream entry points of `find_all_markers` (`filter_all_markers`, `compare_marker_sets`, `run_overrepresentation_analysis`, `process_table_to_ic`, `prepare_preranked_gsea_curve`) raise an error on `p_val`/`p_val_adj`/`pvalue`/`p.adjust`/`p_adjust`/`qvalue` and give the new column name.

| Function | Old column -> new column |
| --- | --- |
| `enrich_gene_sets` | `pvalue`, `padj` -> `p_value`, `fdr` |
| `annotate_pyscenic_regulons` | `pvalue`, `padj` -> `p_value`, `fdr` |
| `spatial_autocorrelation` | `n`, `moran_I`, `pvalue`, `pvalue_adj` -> `n_obs`, `morans_I`, `p_value`, `fdr` |
| `compare_score_conditions` (GSVA) | `p_adj` -> `fdr` (`effect` is a score difference, not a logFC, and is kept) |
| `compare_gsva_groups` | `Direction` (UP/DN) + `Significant` -> `regulation` (`up`/`down`/`not_significant`, consistent with `bulk_limma`) |
| `trajectory_sample_statistics` | `q_value` → `fdr` |
| `feature_cv` | `n_observations` → `n_obs` |
| `summarize_celltype_qc` | `celltype` -> `cell_type` (attrs keys `sample_key`/`celltype_key` were renamed to `sample_column`/`cell_type_column` on 2026-12-01) |
| `run_monocle2_sample_pseudotime_test` | `sample` → `sample_id` |
| `compare_marker_sets` input | `group, feature, padj, fraction_in, fraction_out, log2fc` -> `cluster, gene_id, adjusted_p_value, pct_1, pct_2, avg_log2FC` (the output of `find_all_markers(route='seurat')` can be passed directly; the support-table reason `padj_not_below_cutoff` -> `adjusted_p_value_not_below_cutoff`) |
| `find_all_markers` (seurat/scanpy), `filter_all_markers` | `p_val`, `p_val_adj` -> `p_value`, `adjusted_p_value` (Bonferroni for seurat, BH for scanpy) |
| `find_conserved_markers` | `L_p_val`, `L_p_val_adj`, `max_pval`, `minimump_p_val` -> `L_p_value`, `L_adjusted_p_value`, `max_p_value`, `minimump_p_value` |
| `run_overrepresentation_analysis`, `annotate_pyscenic_regulons_go_kegg`, `run_fgsea_gsea` (clusterProfiler `GSEA`) | `pvalue`, `p_adjust`, `qvalue` -> `p_value`, `adjusted_p_value` (method follows `p_adjust_method`, default BH), `q_value`; `run_overrepresentation_analysis` defaults to `adjusted_p_value_column='adjusted_p_value'` |
| `fgsea_multilevel` | `pval`, `padj` -> `p_value`, `fdr` (fgsea is always BH) |
| Monocle2 `run_monocle2_differential_gene_test`, `compare_monocle2_groups`/`_states`, `identify_monocle2_branch_genes`, `run_monocle2_branch_test`, the BEAM extension, the smooth between-group test, `prepare_monocle2_branch_volcano` | `pval`, `qval` -> `p_value`, `fdr` (BH; FAIL rows get 1 following the monocle convention); `qval_all_branch_points` -> `fdr_all_branch_points`; `plot_qval`, `neg_log10_qval` -> `plot_fdr`, `neg_log10_fdr` (the volcano y-axis label is still R's `-log10 q-value`) |
| `run_monocle2_model_tests`, `run_monocle3_graph_test`, the `fit_monocle3_models` family | `q_value` -> `fdr` (BH; R `graph_test` is BH, R `coefficient_table`/`compare_models` use the Holm default and scTidy keeps BH for this family) |
| `links` of `compute_monocle3_partitions` | `pvalue`, `qvalue` -> `p_value`, `adjusted_p_value` (Holm, the default method of R `p.adjust`) |
| The limma family: `run_bulk_limma`, `run_bulk_limma_expression`, `run_bulk_limma_design`, `compare_gsva_groups`, `run_monocle2_sample_pseudotime_test` | `P_Value`, `adj_P_Val` -> `p_value`, `fdr` (BH, topTable `adjust.method="BH"`); the `p_value_column` values `'adj_P_Val'`/`'P_Value'` -> `'fdr'` (default)/`'p_value'`, and the volcano y-axis/subtitle show `fdr`/`p_value` to match; `standardize_column_names` still only removes dots mechanically for external tables (`P.Value` -> `P_Value`) and does no semantic renaming |
| `run_pseudobulk_de`, `run_pseudobulk_design_de` (`deseq2` and `edger_qlf`) | `pvalue`, `padj` -> `p_value`, `fdr` (BH); the internal result keys of the built-in DESeq2 port keep the R names `pvalue`/`padj` and are mapped only in the output table |
| `trajectory_differential_expression` | `p_Traj`, `adj_pval` -> `p_value`, `fdr` (BH); the `_glmgampoi_122` port keeps the R names internally |
| `expression_violin` statistics table | `p_fdr` -> `fdr` (BH); the label text on the plot is still R's `p_fdr = ...` |
| `sc_cell_calling` (DropletUtils `emptyDrops`) | `LogProb`, `PValue`, `FDR` -> `log_prob`, `p_value`, `fdr`; `Total`/`Tested`/`Retained`/`Limited` and the parameter key `pvalue_floor` are unchanged |
| `interactions` of `sc_cellchat` | `pvalue` -> `p_value` |
| `sc_regulon_pseudotime` | `pt_pvalue` → `pt_p_value` |
| `spatial_neighborhood_enrichment` | `p_enrichment`, `p_depletion`, `q_enrichment`, `q_depletion` -> `enrichment_p_value`, `depletion_p_value`, `enrichment_fdr`, `depletion_fdr` |
| `score_emt_ks` | `p_two`, `p_mes_epi_greater`, `p_epi_mes_greater` -> `two_sided_p_value`, `mes_epi_greater_p_value`, `epi_mes_greater_p_value`; parameter record key `p_cutoff` -> `p_value_cutoff` |
| Monocle2 differential/BEAM attrs | `failed_qval`, `qval_source` -> `failed_fdr`, `fdr_source` |
| `find_all_markers` (seurat/scanpy), `find_conserved_markers` attrs | correction-method record key `p_adjust` -> `p_adjust_method` (value unchanged, such as `'bonferroni'`) |
| `auto_estimate_ambient_contamination` (SoupX cleanroom) | `markers.qval`, `evidence.min_cell_q` -> `fdr`, `min_cell_fdr` (both BH); the cleanroom port keeps the SPEC names internally and renames only at the public return |

**Vendor wrapping principle (2026-12-01, user approved)**: inside integration packages/port modules, and in comparisons with R oracles, vendor names are kept. Only at the return boundary of public functions does one mapping constant rename them to scTidy's unified names (precedents: `sc_milo.RESULT_COLUMNS`, `sc_ambient_rna._PUBLIC_COLUMNS`). Oracle tests map scTidy names back to vendor names before comparing. Renames follow statistical meaning, not the vendor's literal name.

**Extended to enrichment integration packages (2026-12-01, user approved class B: structure/description columns)**:

| Public function | Mapping constant | Vendor name -> scTidy name |
| --- | --- | --- |
| `full_results` of `run_overrepresentation_analysis`, `annotate_pyscenic_regulons_go_kegg` | `sctidy.stats._ora_stats.PUBLIC_COLUMNS` | `ID`->`term_id`, `Description`->`term_description`, `GeneRatio`->`gene_ratio`, `BgRatio`->`bg_ratio`, `geneID`->`genes`, `Count`->`overlap`, `SetSize`->`gene_set_size`, `DESize`->`query_size`, `UniverseSize`->`background_size`, `ONTOLOGY`->`ontology` |
| `regulon_annotation` of `annotate_pyscenic_regulons_go_kegg` | Same as above | `GeneRatio`->`gene_ratio`, `BgRatio`->`bg_ratio` |
| `run_fgsea_gsea` | `fgsea_gsea.GSEA_PUBLIC_COLUMNS` | `ID`->`term_id` (also the index), `Description`->`term_description`, `setSize`->`gene_set_size` |
| `fgsea_multilevel` | `fgsea_gsea.FGSEA_PUBLIC_COLUMNS` | `pathway`->`term_id`, `size`->`gene_set_size`, `leadingEdge`->`leading_edge_genes` (a gene list; clusterProfiler's `leading_edge` is `tags=..%` text, so the two do not mean the same thing) |
| `prepare_preranked_gsea_curve(result_format='clusterprofiler')` input | — | Accepts `term_id`/`term_description`; `ID`/`Description`/`setSize` raise an error and give the new name (`RETIRED_ENRICHMENT_COLUMNS`, not aliases) |

`Count` does not become `count` (it would be shadowed by the `DataFrame.count` method), which aligns it with `overlap`/`*_size` of `enrich_gene_sets`. Not changed: class C Seurat/Monocle obs metadata (including cell cycle `S_Score`/`G2M_Score`/`Phase`); class D vendor input file fields (GEM/GEF `geneID`, the pySCENIC cistarget exchange format). The native gseapy res2d input columns (`Term/ES/NES/NOM p-val/FDR q-val`) are external object inputs and are not changed.

**Class A effect columns (2026-12-01, user approved)**: mechanical snake_case by statistical meaning; defaults and values unchanged; no aliases. Port internals and comparisons with R oracles still use vendor names (oracle tests convert back through the mapping constants).

| Source | Public functions | Vendor name -> scTidy name |
| --- | --- | --- |
| DESeq2 / edgeR QL | `run_pseudobulk_differential_expression`, `run_pseudobulk_design` (`differential_expression._STATS`, `_DESEQ2_KEYS`) | `baseMean`->`base_mean`, `log2FoldChange`->`log2_fold_change`, `lfcSE`->`lfc_se`; `stat` unchanged; the attrs `columns` key updated to match |
| limma | `run_bulk_limma*`, `compare_gsva_groups`, `compare_score_conditions`, Monocle2 sample-level `statistics` | `logFC`->`log_fc`, `AveExpr`->`ave_expr`, `B`->`log_odds`, `FoldChange`->`fold_change`; `t`, `F` unchanged |
| Seurat marker | `find_all_markers`, `find_conserved_markers`, `filter_all_markers`, `run_trajectory_de` and downstream entry points (`compare_marker_sets`, the default `log2_fc_column` of `run_overrepresentation_analysis`, NicheNet) | `avg_log2FC`->`avg_log2_fc`, `avg_logFC`->`avg_log_fc`, `avg_log{base}FC`->`avg_log{base}_fc`, `L_avg_log2FC`->`L_avg_log2_fc`; `compare_marker_sets` reason flag `missing_avg_log2_fc` |
| fgsea | `fgsea_multilevel` (`FGSEA_PUBLIC_COLUMNS`) | `ES`->`es`, `NES`->`nes` |
| clusterProfiler GSEA | `run_fgsea_gsea` (`GSEA_PUBLIC_COLUMNS`), `prepare_preranked_gsea_curve(result_format='clusterprofiler')` input | `enrichmentScore`->`enrichment_score`, `NES`->`nes`; warning text updated to match |
| clusterProfiler ORA | `full_results` of `run_overrepresentation_analysis`, `annotate_pyscenic_regulons_go_kegg` (`_ora_stats.PUBLIC_COLUMNS`) | `RichFactor`->`rich_factor`, `FoldEnrichment`->`fold_enrichment`, `oddsRatio`->`odds_ratio`, `zScore`->`z_score` |

Old names used as input raise an error that gives the new name (`_api_utils.RETIRED_STAT_COLUMNS` adds `avg_log2FC`/`avg_logFC`, and `RETIRED_ENRICHMENT_COLUMNS` adds `enrichmentScore`/`NES`); they are not aliases. Kept: `t`, `stat`, `LR` (a value of `test=`, not a column), `log2err`, the `bulk_limma` volcano subtitle text `FoldChange ≥`, gseapy res2d input columns, pySCENIC cistarget `NES`, CellChat native `logFC`, Milo (already `log_fc`), NicheNet `avg_ligand`/`avg_receptor` (mean expression in `expression` mode, `avg_log2_fc` in DE mode, following the nichenetr structure).

**Class A follow-up (2026-12-01, user approved)**: same wrapping principle; port internals and comparisons with R oracles still use vendor names.

| Public function | Mapping | Vendor name -> scTidy name |
| --- | --- | --- |
| `score_markers` (scran) | `sc_markers._SCORE_EFFECT_PUBLIC` | `logFC.cohen`->`log_fc_cohen`, `AUC`->`auc`, `logFC.detected`->`log_fc_detected` (prefixes `mean_/min_/median_/max_/rank_` unchanged, such as `mean_log_fc_cohen`, `rank_auc`); `self_average` and similar unchanged |
| Monocle2 sample-level `statistics`, `trajectory_sample_statistics` | — | `F`->`f_statistic` (consistent with `run_trajectory_de` and Milo) |
| `run_trajectory_de` | `trajectory_differential_expression._R_TO_PUBLIC` | `beta_Traj`->`beta_trajectory` (other `beta_<covariate>` names are kept, including user column names); with `complete_results=True`, `lfc`->`log2_fold_change` (glmGamPoi `Beta %*% contrast / log(2)`, log2 scale, checked against the source) |
| `process_table_to_ic`, `generate_prioritization_tables` (NicheNet) | `sc_nichenet._PUBLIC_COLUMNS` | `p_val_ligand`->`ligand_p_value`, `p_adj_ligand`->`ligand_adjusted_p_value`, `p_val_receptor`->`receptor_p_value`, `p_adj_receptor`->`receptor_adjusted_p_value` (Bonferroni, so not called `fdr`), `ligand_receptor_lfc_avg`->`ligand_receptor_avg_log2_fc`; `generate_prioritization_tables` raises an error with the new name when it reads old nichenetr names |
| `compare_gsva_groups` | — | `Pathway`→`term_id` |
| `enrich_gene_sets`, `annotate_regulons_gene_sets` | — | `term`->`term_id` (consistent with ORA/GSEA/fgsea) |
| `annotate_pyscenic_regulons_go_kegg` attrs (record keys) | — | `pvalue_cutoff`/`qvalue_cutoff`->`p_value_cutoff`/`q_value_cutoff` |
| `run_fgsea_gsea` attrs (record keys) | — | `pvalue_cutoff`->`p_value_cutoff`, `min_gs_size`/`max_gs_size`->`min_gene_set_size`/`max_gene_set_size` |


**Function renames (Monocle; verb first, `<verb>_monocle{2,3}_<object>`, consistent with `cluster_monocle2_cells`, `reduce_monocle2_dimension`)**

| Old name | New name |
| --- | --- |
| `monocle3_cluster_cells` | `cluster_monocle3_cells` |
| `monocle3_preprocess_cds` | `preprocess_monocle3_cds` |
| `monocle3_reduce_dimension` | `reduce_monocle3_dimension` |
| `monocle3_align_cds` | `align_monocle3_cds` |
| `monocle3_find_gene_modules` | `find_monocle3_gene_modules` |
| `monocle3_aggregate_gene_expression` | `aggregate_monocle3_gene_expression` |
| `monocle3_graph_test` | `run_monocle3_graph_test` |
| `monocle3_graph_weights` | `compute_monocle3_graph_weights` |
| `monocle3_spatial_statistic` | `compute_monocle3_spatial_statistic` |
| `monocle3_fit_models` | `fit_monocle3_models` |
| `monocle3_coefficient_table` | `get_monocle3_coefficient_table` |
| `monocle3_evaluate_fits` | `evaluate_monocle3_fits` |
| `monocle3_compare_models` | `compare_monocle3_models` |
| `monocle3_model_predictions` | `predict_monocle3_models` |
| `monocle2_branch_test` | `run_monocle2_branch_test` |
| `monocle2_differential_gene_test` | `run_monocle2_differential_gene_test` |
| `monocle2_cal_ncenter` | `calculate_monocle2_n_centers` |
| `monocle2_fit_fixed_size_nb_glm` | `fit_monocle2_fixed_size_nb_glm` |

No old function-name aliases are kept. The `_methods_registry` method keys (`monocle3_preprocess`, `monocle3_clusters` and so on) are record keys and stay unchanged; only the function names they map to were updated. Module names (including `trajectory/monocle3_graph_test.py`) are unchanged. The R-style method names of `sctidy_object` (`cluster_monocle3_cells`, `preprocess_monocle3_cds` and so on) are unchanged.

**Marker parameters**: `final_min_log2fc` of `find_all_markers`/`filter_all_markers`/`sctidy_object.find_all_markers` -> `final_min_log2_fc` (word split consistent with `final_min_pct_in_group`). The other parameters with the same names as in Seurat `FindAllMarkers` (`logfc_threshold`, `return_thresh`, `min_cells_group`, `min_pct`) are kept.

**Bug fix**: when `filter_all_markers` gets a table that has only `avg_logFC` (Seurat v3 natural log), the original R script used it as log2 without conversion. It now divides by `ln 2` before writing `avg_log2FC`, so that `final_min_log2_fc` and `marker_score` are on the log2 scale stated in the documentation.

**Kept**: `group_column` of `trajectory_sample_statistics` (a subset-filter column used together with `group_value`; already follows `*_column`); the Seurat-named parameters of `find_all_markers`; `feature_id` in generic var-level tables; `sc_markers` outputs and R-mirroring columns.

### Per-sample QC overviews and a square-root `pct_mt` axis (2026-12-07, user request)

- Rule: `run_qc_report(...)['plots']['overview_before']` and `['overview_after']` are now `{sample_id: figure}` dicts, one `plot_qc_overview` per `batch_column` level (keys as `str`; one entry keyed `sample_name` when `batch_column=None`), each drawn with that sample's own cutoffs, with before and after of a sample on shared axes; `overview_after[sample_id]` is `None` when QC leaves the sample without cells. The former pooled figures (R `overview_before`/`overview_after`) move to `overview_before_all`/`overview_after_all`. Code that used `plots['overview_before']` as one figure switches to `plots['overview_before_all']`. Superseded the same day by the shorter keys below.
- Rule: `plot_qc_overview` gains `sqrt_columns=('pct_mt',)`: these columns are drawn on a square-root axis with raw-value ticks (histogram/density, scatter axes and the colour bar), so a few cells with high `pct_mt` no longer squeeze the bulk of cells against zero. Display only: cutoffs, filtering and subtitles stay on the raw scale. Columns in `log_columns`, absent columns and columns with negative values keep their scale; `sqrt_columns=None` restores the R raw-scale drawing.
- Rule: the `plot_qc_overview` figure has three rows: (1) the metric distributions on the decision/display scale, (2) the same distributions on the raw scale (`<metric> (raw scale)`), for reading cutoffs in raw units before a manual `obj.subset(cells="nFeature_RNA > 200")`, and (3) grey scatters `scatter_x` vs `scatter_y` and `scatter_x` vs `color_column`, the latter with a least-squares line on the drawn axes and Pearson r / Spearman rho. The first scatter is no longer coloured by `color_column`. Cutoff lines in the scatters use the colours of the distribution panels (red, or one colour per batch).

### `build_neighbors` and `find_clusters` serve both routes; `calculate_scanpy_qc` removed (2026-12-09, user request)

- Rule: a step that both routes have gets one public function with a `method` argument
  (`'scanpy'` or `'seurat'`; since the 2026-12-09 entry above it defaults to `'seurat'`). `build_neighbors(route=)` replaces the former
  `build_neighbors` (Scanpy) and `build_snn_graph` (Seurat `FindNeighbors`);
  `find_clusters(route=, cluster_method=)` replaces `cluster_leiden`, `cluster_louvain`,
  `cluster_leiden_multiresolution` (Scanpy) and `find_snn_clusters` (Seurat `FindClusters`). Both live in
  `dimensionality`, with `sctidy_object` methods of the same names; `sctidy_object.find_clusters`
  sets the last column as active identity, as Seurat `FindClusters` does.
- Shared parameter names: `dims` (former Scanpy `n_pcs`, Seurat `n_dims`), `n_neighbors` (former
  Seurat `k_param`), `graph_key` (former Scanpy `neighbors_key`), `resolutions` (a number or a
  sequence), `cluster_method` (Seurat `algorithm=1..4` becomes `'louvain'`, `'louvain_mlr'`, `'slm'`,
  `'leiden'`, the names already used in the column names and in `run_samples_clustering`).
  Route defaults are those of each tool (`n_neighbors` 15 vs 20, resolution 1.0 vs 0.8,
  `cluster_method` `'leiden'` vs `'louvain'`, graph `'neighbors'` vs `'snn'`). Arguments of one route
  (`prune_snn`, `modularity_function`, `n_start`, `n_iter`, `group_singletons` for Seurat;
  `random_seed` of `build_neighbors` for Scanpy) raise with the other `method`.
- `scanpy_workflow.calculate_scanpy_qc` is removed: `sc_qc.calculate_qc` is the QC step of both
  routes. A `pct_top` metric was considered and not added.
- Old names are removed, not aliased. Unchanged: outputs, column names, stored record keys
  (`uns['sctidy']['snn_clustering']['build_snn_graph'/'find_snn_clusters']`,
  `uns['sctidy']['dimensionality']['leiden_multiresolution']`, the per-column `function` field) and
  the algorithms. History records `build_neighbors`/`find_clusters` with `method`, and the Methods
  registry picks the Scanpy or Seurat sentence from it.

### `read_sc_object` caches an RDS as a same-name `.h5ad` (2026-12-09, user request)

- Rule: an `.rds` is read through R once; `read_sc_object(..., cache_h5ad=True)` (default) writes
  `<stem>.h5ad` (in the working directory since 2026-12-14, see Location) and later reads load that file. This is a deliberate exception, requested by
  the user, to "import does not save": on the measured object R (start-up, `readRDS`, export) took about
  37 s of a 49 s read, the `.h5ad` read about 3 s.
- The cached file is trusted only through its stored key (RDS absolute path, size, mtime, the reader
  options that change the import, scTidy version); anything else re-reads through R and rewrites it. A
  same-name `.h5ad` without the key is neither read nor overwritten. Renaming runs after the cache.
  R-import warnings are replayed on cache hits. `cache_h5ad=False` restores the previous behaviour.
- Scope: `.rds` in `read_sc_object` only; RData/rda and `read_sc_objects` are unchanged.
- RData/rda (2026-12-14, user request): an `.RData`/`.rda` file holds one R object by default, as an
  `.rds` does, so it is cached the same way; `object_name` is part of its key. `read_sc_objects` is
  still not cached.
- Location (2026-12-14, user request): the cache is written to the current working directory
  (`<cwd>/<stem>.h5ad`) instead of next to the RDS, so data directories stay unchanged and may be
  read-only. A cache written next to an RDS by an earlier version is no longer looked up; the first
  read re-reads through R and writes the working-directory cache.

### HVG flavor values renamed to `'seurat'`/`'scanpy'` (2026-12-09, user request)

- Rule: `select_highly_variable(route=)` names the route, like every other route parameter:
  `'seurat'` (default) is Seurat `FindVariableFeatures` vst on counts, run as Scanpy's
  `flavor='seurat_v3'`; `'scanpy'` is Scanpy's default dispersion rule on log-normalised values,
  run as Scanpy's `flavor='seurat'`. `rerun_subclustering(hvg_route=)` took the same two values (removed 2026-12-17).
- The old values were Scanpy's internal names: `'seurat_v3'` (vst) and `'seurat'` (dispersion).
  Keeping them made `'seurat'` mean the scanpy route. `'seurat_v3'` now raises `ValueError` naming
  `'seurat'`; there is no alias.
- Old `flavor='seurat'` calls now run vst instead of dispersion; pass `flavor='scanpy'` for the old
  result. `rerun_subclustering` kept its dispersion default under the new name
  (`hvg_route='scanpy'`) until 2026-12-17, when it began to follow the workflow profile.
- `uns['hvg']` records the user value as `flavor` and the Scanpy value as `scanpy_flavor`.
  `methods_text` reads the route from the history key `route` (see the 2026-12-10 entry below).

### Route parameters default to the Seurat route (2026-12-09, user request)

- Rule: every parameter that switches a step between the Seurat and the scanpy route defaults to
  the Seurat route, as `run_samples_clustering(route=)` and `find_all_markers(route=)` already did:
  `normalize_log1p(route='seurat')` (was `'scanpy'`), `scale_data(route='seurat')` (was
  `'scanpy'`), `select_highly_variable(route='seurat', batch_combine='seurat')` (flavor was
  required, batch_combine `'scanpy'`; see the HVG rename entry below), `build_neighbors(route='seurat')` and
  `find_clusters(route='seurat')` (was required). The `sctidy_object` methods follow. The scanpy
  route is chosen by passing `'scanpy'` (for HVG: `flavor='scanpy'`, Scanpy's dispersion rule, with
  `batch_combine='scanpy'` when `batch_column` is given). docs/ROUTES.md lists both routes per step.
- The former `'scanpy'` defaults were not a methodological choice: the functions began as Scanpy
  wrappers and the Seurat flavors were added later without changing the default.
- Calls that relied on the old defaults now give Seurat-route results. Internal callers keep their
  results by passing the former flavor explicitly: the SoupX quick clustering
  (`sc_ambient_workflow`) and, until 2026-12-17, `rerun_subclustering` call `normalize_log1p`/`scale_data` with
  `flavor='scanpy'`. `batch_combine` is ignored without `batch_column`; with one, `'seurat'` requires
  `flavor='seurat'`. `scale_data` keeps `max_value=None` (no clipping) for both flavors; pass
  `max_value=10` for the ScaleData clip, as `run_samples_integration` does.
- Since the workflow-profile entry (2026-12-10) these route parameters default to `None` and the
  Seurat route comes from the `'sctidy'` profile.

### `read_sc_object(data_type=)` renamed to `platform=` (2026-12-09, user request)

- Rule: the reader's platform argument uses the same name and values as `load_samples` and
  `run_omics_workflow` (`'10x_chromium'`, `'visium'`, `'visium_hd'`, `'stereoseq'`), plus `'auto'` and
  `'bulk'`. `'10x_chromium'` replaces `'single_cell'` and selects the single-cell reader for every
  single-cell format (h5ad, 10x H5/MTX, MTX, CSV/TSV, RDS/RData).
- Default changes from `'single_cell'` to `'auto'`. Auto still uses only directory signatures and
  file extensions: Visium/Visium HD directories and `.gef`/`.gem[.gz]` go to the spatial readers; every
  other input is read by format as `'10x_chromium'`. A bare 10x matrix, which auto used to refuse, is
  now read as single-cell: spatial 10x output is recognized by its directory, so an isolated matrix is
  read the same way `load_samples(platform='10x_chromium')` reads it. Bulk tables still need
  `platform='bulk'`.
- No alias: `data_type=` raises a TypeError and `platform='single_cell'` a ValueError, both naming the
  new spelling. `create_sc_object(data_type='single_cell'|'bulk')` and the stored
  `uns['sctidy']['data_type']` are a data kind, not a platform, and are unchanged.

### `run_clustering` made private; shared plotting functions lose `seurat` (2026-12-09, user request)

- `sc_clustering.run_clustering` becomes the private `_run_clustering`, and
  `sctidy_object.run_clustering` is removed. `run_samples_clustering(route=)` is the one-step
  entry of both routes; `method='scanpy'` already called this function, so its results are
  unchanged. Options only the former public function had (`neighbors_key`, `umap_key`,
  `identity_column`) are reached by calling the single steps (`build_neighbors`,
  `cluster_leiden_multiresolution`, `run_scanpy_umap`).
- Plotting functions shared by the Seurat and scanpy routes drop `seurat`:
  `prepare_umap`, `prepare_dotplot`, `prepare_spatial`, `prepare_cell_type_percentage`,
  `prepare_sc_violin`, `plot_sc_violin`, `compare_sc_violin_groups` (with their `sctidy_object`
  methods). `prepare_sc_violin` pairs with `prepare_bulk_violin`. Old names are removed, not
  aliased; plot data pickled under an old `prepared_by` name loads under the new name
  (`plot_data._FORMER_NAMES`).

### `run_umap` renamed to `run_scanpy_umap` (2026-12-09, user request)

- Seurat and scanpy are parallel routes: shared functions keep generic names, and a function that
  belongs to one route carries the route name. `run_scanpy_umap` (Scanpy `tl.umap` on an existing
  neighbors graph) and `run_seurat_umap` (Seurat `RunUMAP` from `obsm[reduction][:, :dims]`) are
  not merged under a `method` argument: their inputs differ (graph key vs reduction and dims), most
  `run_seurat_umap` arguments have no scanpy counterpart, and the defaults differ (`min_dist` 0.5 vs
  0.3, seed 0 vs 42).
- The old name is removed, not aliased, as for `run_samples_clustering`; this applies to
  `dimensionality.run_umap` and `sctidy_object.run_umap`.
- Unchanged: the stored record key `uns['sctidy']['dimensionality']['run_umap']` (objects saved
  before the rename keep working) and the outputs. As with the earlier renames, the Methods registry
  lists current names only.

### `run_seurat_clustering` renamed to `run_samples_clustering` with `method` (2026-12-08, user request)

- `run_samples_clustering(data, *, route='seurat', ...)` replaces `run_seurat_clustering`, named in
  line with `run_samples_integration`. The old name is removed, not aliased (user decision; it was
  public in 0.3.3).
- `method='seurat'` is the former function unchanged (same defaults, outputs and labels).
  `method='scanpy'` calls `sc_clustering.run_clustering` on a private copy with `n_pcs=dims`; no step
  is reimplemented and the result equals a direct `run_clustering` call with the same arguments.
- Shared arguments keep the Seurat names (`dims`, the resolution grid, `default_resolution`,
  `umap_min_dist`). Defaults that differ by route are `None` in the signature and resolved per
  route: `umap_min_dist` 0.3 / 0.5. `n_neighbors` (15), `spread` (1.0) and `cluster_method`
  ('leiden') belong to the scanpy route and raise with `method='seurat'` instead of being ignored
  (`cluster_method` was extended to both routes the same day, see below).
- Both routes use `random_seed=42` (user decision); `run_clustering` itself keeps its default 0.
- Both routes set the active identity the same way (last resolution or `default_resolution`; a
  value matching none warns) and record `method` in
  `uns['sctidy']['workflows']['run_samples_clustering']`. `run_clustering` refuses to rerun while
  one of its own label columns is the active identity; with `overwrite=True` the wrapper clears that
  stale identity on its private copy first.
- `run_clustering` and `sctidy_object.run_clustering` are unchanged.

### `cluster_method` on both `run_samples_clustering` routes (2026-12-08, user request)

- `cluster_method` applies to both routes; `None` resolves to the route default. `method='seurat'`:
  `'louvain'` (default, as in the R script), `'louvain_mlr'`, `'slm'`, `'leiden'`, mapped to
  `find_snn_clusters(algorithm=1..4)`. `method='scanpy'`: `'leiden'` (default), `'leiden_leidenalg'`,
  `'louvain'`, `'louvain_vtraag'`. A name valid for one route only raises on the other route
  (`'leiden'` exists on both and means each route's own Leiden). Columns are
  `seurat_<cluster_method>_res_<r>` and `scanpy_<cluster_method>_res_<r>`.
- `find_snn_clusters(algorithm=4)` is new: Seurat `RunLeiden` with the default
  `leiden_method='leidenbase'`. Seurat passes the SNN graph to leidenbase as a directed graph without
  edge weights, so the port does the same with leidenalg (the C++ code leidenbase wraps); seed 0 is
  treated as 1 as in leidenbase. Labels equal Seurat 6.0.1 on the oracle fixture (12/12 cases), and
  weighted Leiden would differ on the hard dataset. `modularity_function=2` raises with algorithm 4.
- The scanpy route gained scanpy's own default flavors as new names, leaving `'leiden'`/`'louvain'`
  (igraph) unchanged: `cluster_leiden(flavor='leidenalg')` (leidenalg RBConfiguration, weighted,
  directed, `n_iterations=-1`) and `cluster_louvain(flavor='vtraag')` (louvain package,
  RBConfiguration, unweighted, directed). Both equal a direct `sc.tl.leiden()` / `sc.tl.louvain()` call
  with scanpy defaults (tested); their seed must be at most 2**31-1 (C int). `cluster_leiden_multiresolution`
  and `run_clustering` take the same four `cluster_method` names. scanpy's `flavor='rapids'` (GPU,
  deprecated in scanpy) is not exposed.
- Dependencies (user authorisation): `leidenalg==0.10.2` and `louvain==0.8.2` joined the `scanpy`
  extra. louvain is source-only on PyPI and imports `pkg_resources`, absent from setuptools 84; scTidy
  imports it under a minimal stand-in that is removed afterwards instead of pinning an older
  setuptools.

### `leiden_method` for Seurat-route Leiden (2026-12-10, user request)

- `find_clusters`, `sctidy_object.find_clusters`, `run_samples_clustering` and its object method take
  `leiden_method` (Seurat's own argument name), valid only with `method='seurat'` and
  `cluster_method='leiden'`; any other use raises. `'igraph'` (default for `None`) ports Seurat's
  `RunLeiden(leiden_method = "igraph")`: igraph `cluster_leiden` on the weighted undirected SNN graph,
  modularity objective. `'leidenbase'` keeps the previous unweighted leidenalg port (Seurat's
  default). Columns: `seurat_leiden_igraph_res_<r>` for igraph, `seurat_leiden_res_<r>` unchanged for
  leidenbase, so results of the two never share a name.
- Labels equal Seurat's for the same graph and seed: python-igraph is given a generator replaying R's
  `set.seed` stream as R igraph consumes it (R igraph: 30-bit `get()` = `unif_rand() * 2^30`, two
  draws per 32-bit integer; python-igraph: 32-bit `getrandbits`). The igraph C sources of the two
  bindings (R igraph 2.3.4 / C core 0.10.17, python-igraph 0.11.9 / 0.10.16) have identical
  `random.c` and shuffle code, and Leiden differs only for `n_iterations < 0`, which Seurat does not
  use. Checked on the oracle fixture (6 cases x 2 datasets) and on PBMC3k (4 seeds x 3 resolutions).
- `cluster_method=None` still means Louvain on the Seurat route in this step; the route default is
  revisited together with the workflow profiles (next entry).

### Workflow profiles: `set_workflow` chooses the route defaults per object (2026-12-10, user request)

- `sc_workflow.set_workflow(data, workflow, *, inplace=False)` and `get_workflow(data)` (also on
  `sctidy_object`, `sctidy_dict` and top-level `sctidy`) store/read
  `uns['sctidy']['defaults']['workflow']`. Three profiles: `'sctidy'` (default; Seurat route,
  `find_clusters`/`run_samples_clustering` on the Seurat route use `cluster_method='leiden'`,
  `leiden_method='igraph'`), `'seurat_default'` (Seurat route with Seurat's `FindClusters` defaults:
  Louvain, algorithm 1; Leiden with `leiden_method='leidenbase'`) and `'scanpy_default'` (scanpy
  route). Precedence: explicit argument > object profile > `'sctidy'`.
- Route parameters default to `None`: `normalize_log1p`, `scale_data`, `select_highly_variable`
  (`flavor`; `batch_combine=None` follows `flavor`), `build_neighbors`, `find_clusters`,
  `find_all_markers`, `run_samples_clustering` (`method`), with the `sctidy_object` methods.
  `cluster_method`/`leiden_method` already defaulted to `None`; on the Seurat route they now come
  from the profile. A Seurat route passed explicitly under `'scanpy_default'` uses the `'sctidy'`
  clustering choice.
- Behaviour change: default Seurat-route clustering is Leiden on the weighted SNN graph (columns
  `seurat_leiden_igraph_res_<r>`), not Louvain. Reason: Leiden guarantees connected communities,
  which Louvain does not (Traag et al. 2019), and igraph Leiden keeps the SNN edge weights that
  Seurat's default leidenbase backend drops. Seurat's own defaults remain one call away
  (`set_workflow(obj, 'seurat_default')` or `cluster_method='louvain'`); the Seurat reproduction of
  every algorithm is unchanged. The clustree overlay default prefix follows:
  `prepare_clustree_overlay`/`plot_clustree_overlay(prefix='seurat_leiden_igraph_res_')`.
- Provenance: history `defaults` record the values the profile filled in plus `workflow`; a call that
  passed every route argument records no `workflow`. `methods_text` adds one sentence naming the
  profile and does not describe `set_workflow` as a step. `run_samples_integration` carries a profile
  shared by all samples to the merged object; samples with different profiles raise.
- Readers (user request, same day): `read_sc_object(workflow=None)` and `read_sc_objects(workflow=None)`
  set the profile of a read object. Explicit `workflow=` > profile saved with the object > inference
  from the processing results the object carries (not from the file format): scTidy history ->
  `'sctidy'` (`'scanpy_default'` when all scTidy clustering used the Scanpy route); Seurat
  clustering columns, graphs or command log -> `'seurat_default'` (`'sctidy'` when the logged
  `FindClusters` used algorithm 4 with `leiden_method = "igraph"`); Scanpy neighbours/clustering/
  markers/log1p/HVG results -> `'scanpy_default'`; both -> none, with a warning; raw counts -> none.
  Recorded in `uns['sctidy']['import']['workflow']` with the evidence; one `UserWarning` per read.
- Internal callers that must not move with the profile pin the route: `sc_nichenet` calls
  `find_all_markers(route='seurat')`; the SoupX quick clustering already
  passes its flavor and calls the Louvain port directly (`rerun_subclustering` follows the profile since 2026-12-17).

### Native AnnData/Scanpy work on a `sctidy_object` (2026-12-11, user request)

- Rule: `obj.adata` and the forwarded matrix properties (`X`, `layers`, `obsm`, `varm`, `obsp`, `varp`, `raw`) accessed from code outside the `sctidy` package make the matrices writable: a read-only shared slot is made writable in place when reference counts show no other holder (after one `gc.collect()`), else copied; the AnnData is marked, and `_shared_copy` copies the slots of a marked AnnData instead of aliasing them. Access from inside the package (the caller's module name starts with `sctidy`) is unchanged, so the 84 internal `.adata` uses keep slot sharing. `obj.obs`/`obj.var`/`obj.uns` do not unshare.
- Rule: the same access stores a data fingerprint in `uns['sctidy']['native_baseline']`; the next scTidy call (outermost `single_threaded` call, metadata verbs, `write_h5ad`, `native`) records differences as a history step `untracked_modification` stored in that call's result (in the object only for inplace calls; `write_h5ad` writes it to the file and restores the object), so non-inplace calls keep their inputs unchanged, with Scanpy `uns` parameter blocks checked against the data (consistent / inconsistent / not verifiable). `get_history`/`methods_text` show a pending step without writing it. Results drop the fingerprint; in-place scTidy calls re-take it. Views and backed objects get no fingerprint. `native_baseline` is bookkeeping (`validate()['registered']`; not listed by `tidy_records`).
- Rule: `obj.native(function, *args, inplace=False, **kwargs)` runs a non-scTidy AnnData function (on a copy unless `inplace=True`) and records its public name, explicit parameters, all plain defaults and package versions; the Methods text lists every parameter. Its `inplace` keyword is scTidy's (a Scanpy `inplace=False` call returns a table, which `native` rejects).
- Considered and not taken: changing the 84 internal `.adata` uses to `._adata` (large diff, and new internal code would silently reintroduce the problem); a context manager that marks internal access (same diff, wrong when a user callback runs inside scTidy); a proxy around the AnnData (cannot intercept `X -= mean` on the arrays without the rejected copy-on-write wrapping, and breaks `isinstance(x, AnnData)` in Scanpy); not detecting native edits at all (Methods text would silently omit steps).

### Slot-level sharing for non-inplace results (2026-12-10, user request)

- Rule: the `_target` helpers of `scanpy_workflow`, `sc_snn_clustering` and `monocle3_preprocessing` (normalization, HVG, scaling, PCA, neighbours, clustering, UMAP, integration, trajectory and Monocle3 entry points) no longer deep-copy the input. With `inplace=False` the result shares the input's matrices (X, layers, obsm, varm, obsp, varp, raw.X; NumPy arrays and canonical CSR/CSC) as read-only aliases and copies obs, var, raw.var and uns. A step adds or replaces whole slots, so the input is unchanged and stays writable; an in-place write into a shared matrix of the result raises `ValueError: assignment destination is read-only`. `obj.copy()` / `AnnData.copy()` give writable matrices. Views, other matrix types and non-canonical sparse matrices are copied as before.
- Extended the same day (user request) to the remaining writers that copied the whole object for `inplace=False` and only add or replace slots: `sc_qc.calculate_qc`, `calculate_gene_qc`, `flag_sc_qc`, `run_scrublet`, `run_scdblfinder`, `annotate_sc_features`, `add_module_score`, `score_cell_cycle`, `add_ucell_score`, `add_gene_positions`, `convert_gene_ids_to_symbol` (AnnData path), and `single_cell._finish_write` (CNV, Milo, Slingshot). The `inplace` defaults stay `False`: with shared matrices the default no longer costs a copy of the counts, and `True` would give up the non-mutating contract.
- Why: deep copies dominated the memory and time of the main line. Measured on synthetic 50,000 cells x 1,000 genes (CSR, density 0.1), extra memory kept by a step vs the former deep copy: HVG 1.6 vs 135.7 MiB, scaling 382.6 vs 516.7 MiB, PCA 20.4 vs 536.2 MiB; peak extra memory of the PCA step 429 vs 924 MiB and of normalization 145 vs 221 MiB.
- A copy-on-write AnnData (an AnnData subclass or view tracking writes) was considered and not taken: AnnData exposes the arrays directly, so a write through `result.X[...] = v` cannot be intercepted without wrapping every array type; read-only aliases make such writes fail loudly instead of silently changing the input.
- Rule: do not write into the input's matrices in place while results that share them are in use; such a write is visible through those results.

### `params`: parameter tables of every function and method (2026-12-10, user request)

- Rule: new public `sctidy.core.function_params.params(function, parameter=None)`, exported as `st.params`. It returns one row per parameter (`parameter`, `default`, `required`, the value each workflow profile fills in for routed functions, `description` from the docstring). Every public function and public class method carries the same query as `function.params(parameter=None)`, so `st.find_clusters.params()`, `obj.run_pca.params('route')` and `df.f_filter.params()` work.
- Name: `params` was chosen over `options`, `help` (shadows the builtin `help`) and `details` (vague). The workflow-dependent values that a former `options()` idea was meant to show are the profile columns of this table.
- How: `import sctidy` puts a finder on `sys.meta_path` for `sctidy.*` source modules; after a module runs, its public functions and the public methods of its classes get a `params` attribute (a small callable bound to the function; bound methods forward function attributes). Modules keep their `SourceFileLoader`; a function with its own `params` attribute is left alone. Classes do not get the attribute (an instance would see it).

### `load_all_functions`: every public function by its bare name (2026-12-14, user request)

- Rule: new public `sctidy.core.public_functions.load_all_functions(namespace)`, exported as `st.load_all_functions`. `functions = st.load_all_functions(globals())` imports every public submodule and binds its public functions and classes (defined there, re-exported from a private module, or in `__all__`) in the namespace; it prints the count and every name it left out and returns one row per name and module (`name`, `module`, `kind`, `loaded`, `reason`).
- Left out: a name two submodules define differently, a name that would hide a Python builtin other than `filter`, and a name the namespace already binds to another object; a submodule whose optional dependency is missing is skipped and listed. Nothing is overwritten silently.
- `filter` (same day, user approved): kept as `filter`, not renamed `Filter` (CapWords marks classes; methods `obj.filter`/`df.f_filter` and dplyr use `filter`). `load_all_functions` binds it over the builtin and says so, as `library(dplyr)` masks `stats::filter`; the table's `note` column records it. `filter(function_or_None, ...)` raises `TypeError` naming `builtins.filter`.
- `subset` (same day, user approved): `sctidy.core.single_cell.subset` is renamed `subset_by_ids`. Both subsets act on single-cell objects, so `sc_subset`/`df_subset` would not describe the difference; the difference is exact IDs (`subset_by_ids`, the primitive the verbs and four analysis modules call) versus Seurat-style conditions, ID lists or masks (`sctidy.core.verbs.subset`, `obj.subset`). The old name resolves through the module `__getattr__` with a `FutureWarning` for one cycle; as it is not a module attribute, `load_all_functions` binds `subset` to the verb without a clash.
- Not taken: a top-level `sctidy/api.py` for `from sctidy.api import *`. Every module sits in a layered subpackage (`tests/test_module_layers.py`), a star import overwrites existing names and builtins without notice, and it would load the whole package on import. The root stays the mainline (`import sctidy` loads no scientific stack).

### `plot_umap(count_size=)`: size of the count block (2026-12-14, user request)

- Rule: `plot_umap` and `sctidy_object.plot_umap` take `count_size=3.2`, the text size of the count/percent block at the top left (ggplot2 mm units, as `geom_text(size=)` and the `label_size` of `plot_clustree_overlay`). The default is the size used so far, so existing figures do not change; R `plot_umap.R` hard-codes `size = 5` and has no such parameter. It must be positive and finite. Name: `count_size` pairs with `count_position` and `show_counts`.

### `plot_dotplot` font sizes (2026-12-14, user request)

- Rule: `plot_dotplot` and `sctidy_object.plot_dotplot` take `x_axis_text_size=12`, `y_axis_text_size=12` and `strip_text_size=11.7`, font sizes in points of the x-axis feature labels, the y-axis group labels and the facet strips (feature-group strips on top and, with `facet_column`, the row strips). The defaults are the sizes used so far (strips: `theme_sctidy(base_size=13)` gives 0.9 x 13), so existing figures do not change. Each must be positive and finite. Names follow `x_axis_text_angle`; one `strip_text_size` covers top and side strips because a dot plot has at most one strip of each kind.

### `plot_cell_type_percentage` font sizes and label angle (2026-12-14, user request)

- Rule: `plot_cell_type_percentage` and `sctidy_object.plot_cell_type_percentage` take `y_axis_title_size=13`, `y_axis_text_size=11.7`, `x_axis_text_size=12` (points), `x_axis_text_angle=30` (degrees; 0 centres the labels) and `value_size=3` (the percentage/count labels on the bars, ggplot2 mm units as `geom_text(size=)`, like `count_size` of `plot_umap`). The defaults are the values used so far, so existing figures do not change. Names follow `plot_dotplot`; `value_size` pairs with `show_value`. Sizes must be positive and finite, the angle finite.

### Counts layers holding log-normalized values are reconstructed (2026-12-14, user request)

- Rule: when an R import (Seurat, SingleCellExperiment; `read_sc_object`, `read_sc_objects`) finds non-integer values in the counts layer, it tries natural log (Seurat LogNormalize), log2 and log10 of `1 + counts / total * scale factor`. Each cell's `b**v - 1` divided by its smallest nonzero value must be an integer (0.01 + 1e-5 x value tolerance, for float32-stored values) and `smallest * total` must be the same for every cell (relative 1e-3); the first base that passes gives the raw counts. Raw integer counts are read as before (the check runs only after the integer check fails).
- After a reconstruction: `layers['data']` is kept when it equals log1p(counts / total * scale factor) of the reconstructed counts, else recomputed (a typical broken object normalized the stored values a second time); `obs['nCount_<assay>']` gets the reconstructed totals, the former values move to `nCount_<assay>_stored`; the sources record `reconstructed_from`, `uns['sctidy']['import']['counts_reconstructed']` the formula, base, scale factor and checks; one UserWarning says all this and that scale.data, reductions, graphs and clusters are the object's own.
- Assumption: LogNormalize does not change when a cell's counts are multiplied by a constant, so the smallest count of each cell being 1 cannot be tested from the values; it holds for cells with a few hundred UMIs or more. Stated in the warning and the import record.
- Not reconstructed (raise as before, naming why): SCTransform corrected counts and Pearson residuals (depth replaced, rounded and clipped), scaled or centred values, batch-corrected values, other pseudocounts that do not reduce to the form above, non-integer ambient-corrected counts. h5ad, 10x and delimited inputs are unchanged (the user limited the scope to R objects with LogNormalize, log2 and log10).

### `source=None` in the counts and log1p functions; `run_samples_integration(exclude_sex_genes=)` (2026-12-14, user request)

- Rule: one resolver (`sctidy.core._sources.resolve_source`) serves every function with `source=None`. A function declares the kind it needs. For raw counts it takes `'layer:counts'`, else `X`, else the only source registered as `kind='counts'`. For natural-log1p values it takes the only such layer, else the only such source. Only sources present in the object count. With several candidates the object default (`set_default_source`) chooses if it is one of them; otherwise, or with no candidate, the call raises and says what to pass. The loaders' default (`X` or `'layer:counts'`) is a counts source, so it never picks a log1p source by accident.
- Counts: `calculate_qc`, `calculate_gene_qc`, `calculate_qc_metrics`, `add_qc_metrics`, `normalize_log1p`, `mark_low_expression`, `run_scrublet`, `run_scdblfinder`, `run_sctransform`, `split_by_ident`, `run_samples_integration`. For a dict, `run_samples_integration` resolves each sample, because merging keeps the registries only under `uns['sctidy']['samples']`, and different answers raise. Log1p: the marker functions, `add_module_score`, `score_cell_cycle` and `scale_data` (Seurat `data`), `run_seurat_integration`, the `run_singler` query, CellChat, CellPhoneDB, NicheNet, `prepare_dotplot` with `input_scale='log1p'` (linear input needs an explicit source), `prepare_sc_violin` (metadata features still need `'obs'`), `plot_feature` and gene features of `prepare_umap`. `select_highly_variable` follows its route: counts for Seurat vst, log1p for the Scanpy dispersion rule.
- Kept explicit: inputs of another kind or with a choice to make. These are `run_pca`, `run_diffusion_map` and `plot_annotated_heatmap` (scaled data); `summarize_expression` and the state-expression summaries (linear scale); `add_ucell_score` (default `'X'`); and the ambient-RNA, droplet, trajectory, pseudobulk, spatial and reference-mapping functions. Changed 2026-12-17: `run_infercnv` and `score_ithgex` take the log1p source, `aggregate_pseudobulk`, `run_pseudobulk_de`, `run_pseudobulk_design_de` and `run_trajectory_de` the registry as well (entry "Parameter defaults aligned"); the spatial functions changed the same day (their own entry).
- Only the marker functions reject an explicit source registered as the other kind, as before. The counts QC functions keep their own kind checks, and CellChat, CellPhoneDB and NicheNet keep requiring a registered log1p source. Calls with an explicit source give the same results as before.
- `exclude_sex_genes`: `False` (default) or `True`; the species comes from the object (changed 2026-12-17: the string values and the human default were removed). The genes are those of `sex_genes()`: chrY genes plus `XIST`/`TSIX`, from the 10x GRCh38/GRCm39 2024-A references; names and Ensembl IDs are both matched to `var_names`. They are removed from the variable features after selection, as `exclude_genes` and the R script's `exclude_genes`, so fewer than `variable_feature_count` remain; `select_highly_variable(exclude_genes=)` instead masks before the selection. No match warns. The record gains `sex_genes` and `n_sex_genes_excluded`. Removing these genes from the PCA input is the common treatment of donor sex in integration. Regressing a sex covariate was not added.

### `find_all_markers(source=None)`: the log1p source from the registry (2026-12-14, user request)

- Rule: `find_all_markers`, `find_all_cluster_markers` and their `sctidy_object` methods take `source=None`, which resolves to the one source registered as `kind='log1p_normalized'` in `uns['sctidy']['sources']`. scTidy writes that entry in two places only: `normalize_log1p` (its output layer, default `'layer:lognorm'`) and the Seurat/R reader, for `layers['data']` when the values reproduce `log1p(counts / total * scale.factor)` of the counts (otherwise the layer stays `kind='unknown'`). A layer is preferred over `X` holding the same normalization (`set_x=True`, or an import with `x='data'`). No registered source, or several layers (for example an imported `data` and a later `lognorm`), raise and say what to pass; there is no guess from the values.
- Rule: an explicit `source` registered as `kind='counts'` raises (the loaders register `X` and `layers['counts']` as counts, so the usual mistakes `source='X'` and `'layer:counts'` are caught). Before, both ran and returned fold changes and p-values of raw counts. An explicit source with no entry or another kind is used as given, as before (plain AnnData from elsewhere has no registry). The resolved source is recorded in `attrs['source']` as before.
- Why the registry and not a value test: counts, LogNormalize and other transforms cannot be told apart reliably from values alone, while the registry entry is written only after the normalization was run or verified. The other marker functions (`find_conserved_markers`, `score_markers`, `summarize_marker_consistency`) followed the same day (entry above).

### `prepare_clustree` / `plot_clustree`: the clustree tree (2026-12-14, user request)

- Rule: `prepare_clustree(data, *, prefix, resolutions, prop_filter=0.1, count_filter=0)` and `plot_clustree(prepared, ...)` port `clustree::clustree` (clustree 0.5.1, ggraph 2.2.2, igraph 2.3.4) with its defaults: layout `'tree'`, `use_core_edges=True`, edge colour = count (viridis), edge alpha = in_prop, node colour = resolution, node size = cell count (`node_size_range=(4, 15)`), cluster numbers in the nodes, `theme_graph`. `sctidy_object.prepare_clustree` and the one-step `sctidy_object.plot_clustree` (prepare arguments then plot arguments, written out) wrap them.
- `prop_filter` and `count_filter` are prepare arguments, not plot arguments as in `plot_clustree_overlay`: clustree filters edges before choosing core edges and computing the layout, so they change node positions. Defaults are clustree's (0.1 and 0), not the overlay's 0.05.
- Layout: python-igraph `layout_reingold_tilford(mode='out')` on the core edges, flipped as `layout_as_tree(flip.y = TRUE)`, plus ggraph's per-component x shift. Against R `clustree(return = 'layout'/'graph')` on three synthetic clusterings with `prop_filter` 0.1 and 0: node names, sizes, edges, counts, in_prop and core flags equal, coordinates within 4e-15.
- Drawing: nodes use `fill` (edges use `colour` for the count scale; plotnine has no separate edge scales), sized so a point has ggplot2's `shape = 19` diameter; ggraph `end_cap`/`start_cap` (1.5 x mean node size points at the arrow end, 0.1 at the other) and the open grid arrowheads (`edge_width` x 5 points, 30 degrees) are computed from the final axes transform when the figure is drawn, so both keep their page size for any figure size or aspect. `show_axis=True` raises when filtered edges leave a node without a parent (tree depth then differs from resolution; R mislabels or errors).
- Not ported: node colour/size/alpha from metadata aggregates (`node_colour = 'gene'`, `node_colour_aggr`), `node_label`, `scale_node_text`, `layout = 'sugiyama'`, sc3 stability, `return = 'graph'/'layout'` (the prepared dict holds the graph and layout). Column naming, `resolutions` and missing-assignment rules are those of `prepare_clustree_overlay`.

### `prepare_clustree_overlay(resolutions=)` (2026-12-14, user request)

- Rule: `prepare_clustree_overlay`, `sctidy_object.prepare_clustree_overlay` and `sctidy_object.plot_clustree_overlay` take `resolutions=None`, one number or a sequence of unique numbers. Only the `<prefix><r>` columns whose resolution token parses to one of them are used; edges then join each kept resolution to the next kept one, which is what `clustree::clustree_overlay` draws when given only those columns. One resolution is allowed and gives nodes without edges. A value with no column raises and lists the available resolutions. `None` keeps every matching column and the former rule of at least two, so existing figures do not change.
- The selection is a data choice, so it belongs to the prepare step (prefix, reduction and library are chosen there too); `plot_clustree_overlay(prepared, ...)` is unchanged. Name: `resolutions`, as in `find_clusters(resolutions=)`.
- Rule (2026-12-14, user request): fixed colours. The palette (hcl `Dark 3` for the overlay, ggplot2 hue for `plot_clustree`) is spread over every matching `<prefix><r>` column, and each selected resolution takes its slot there, so a resolution has the same colour in any selection and figures of different selections compare directly. The colours are the `color` column of `prepared['resolutions']` (editable; a table without it falls back to the palette over the listed resolutions). This departs from R run on the selected columns only, which recolours them; with `resolutions=None` nothing changes, so the R oracles are unaffected.

### `remove_ambient_rna` on a `sctidy_dict` (2026-12-08, user request)

- Rule: `remove_ambient_rna(data, raw, ...)` (new module `sctidy.workflows.ambient_workflow`, top-level `st.remove_ambient_rna`) replaces the helper defined in README quick start 3. It accepts one object or a `{sample_id: object}` mapping and processes every sample separately (one profile and one `rho` per sample), returning a `sctidy_dict` in input order. It only composes `estimate_ambient_profile`, `auto_estimate_ambient_contamination`, `correct_ambient_counts` and the quick clustering of the README (Seurat LogNormalize, 2000 Seurat HVGs, `max_value=10` scaling, 30 PCs, SNN, Louvain 0.5); the clean-room module is unchanged.
- Rule: `raw` is a `{sample_id: path or object}` mapping, a path template with `{sample}`, or (one sample) one path/object. Paths are 10x `raw_feature_bc_matrix` directories read with `load_10x_samples(min_cells=0, min_features=0)`; the raw genes are aligned to the cell genes by name.
- Rule: no silent fallback. An unavailable automatic estimate raises (the caller supplies `contamination` for that sample); a low-support estimate (< 10 evidence pairs) warns. A second call on a corrected object raises unless `overwrite=True`.
- Rule: the corrected counts replace `source` (default `layers['counts']`), and also `X` (or `layers['counts']` for `source='X'`) when that held the same matrix, so no uncorrected counts are left under another name. Existing nCount/nFeature/pct_* columns are recomputed (`recompute_qc=True`). Other layers, embeddings and graphs are left alone (run them after correction). Each object records `obs['ambient_removed_fraction']` and `uns['sctidy']['ambient_rna']`.
- Rule (2026-12-08, user request): no per-sample constant in `obs`. `rho` is one value per sample, so the former `obs['ambient_rho']` (same value in every cell) is dropped; `obs['ambient_removed_fraction']` = (counts before - after) / counts before per cell (0 for zero-count cells), whose count-weighted mean is the record's `removed_fraction`. `rho`, its interval and support stay in `uns['sctidy']['ambient_rna']`; `overwrite=True` also deletes an old `ambient_rho` column. Cell number is unchanged by design (counts correction, not filtering).
- Rule (2026-12-08, user request): `run_samples_integration` on a mapping of several samples keeps each sample's `uns['sctidy']` under `uns['sctidy']['samples'][sample_id]` (`ad.concat` drops `uns`); a one-sample mapping keeps its `uns` as before.
- Rule (2026-12-08, user request): `find_10x_sample_paths(..., matrix='filtered'|'raw')` (default `'filtered'`) returns one kind per call under the same sample IDs. Kind = deepest `raw`/`filtered` word in the folder path below the sample (Cell Ranger v3 `*_feature_bc_matrix`, v2 `*_gene_bc_matrices`), else `data_directory` named exactly `raw`/`filtered`; in the prefixed layout the word in the file prefix, removed from the sample ID. Unlabelled matrices count as filtered (previous behaviour kept). A sample with only the other kind raises naming it instead of being dropped or substituted. `matrix_subdirectory` now defaults to `None` (= `'<matrix>_feature_bc_matrix'`).
- Rule: `load_10x_samples(..., matrix='filtered'|'raw')`; `min_cells`/`min_features` default to `None` = 3/200 for filtered (unchanged) and 0/0 for raw; raw with nonzero values raises; `'raw'` on a directory named as filtered raises, and filtering a directory named as raw raises (pointing to `matrix='raw'`), while the previous `min_cells=0, min_features=0` read of a raw directory still works and is recorded as raw. `uns['sctidy']['import']` records `matrix`, `min_cells`, `min_features`. `remove_ambient_rna` reads raw paths with `matrix='raw'` and rejects raw objects read from a directory named as filtered or with nonzero filters (they lack the empty droplets or rare genes), naming the correct call; the record's `raw` field keeps the object's source path.
- Rule: `sctidy_dict.remove_ambient_rna(raw, ...)` is the method form (same keywords and defaults, delegating to the function), like `sctidy_dict.remove_doublets_scdblfinder`.
- Defaults follow the README helper (`round_to_int=True`, `random_seed=42`, resolution 0.5), not the R helper's 0.8; the R helper's read-from-`outs` and post-correction `CreateSeuratObject` filtering stay with `load_10x_samples`/QC.

### h5ad as the main format, plus session files (2026-12-08, user request)

- Rule: h5ad stays the storage format for data. `sctidy_object.write_h5ad(filename, **kwargs)` checks `uns`, `obs` and `var` first and writes a converted copy (the object is not changed): values with an unambiguous h5ad form are converted and listed in one `UserWarning` (non-string keys, tuples, sets, lists holding `None` or containers -> dict keyed by position, Series, dates, paths, DataFrame columns of mixed objects or missing values); values with no h5ad form (figures, bytes, functions, other objects) raise one `TypeError` listing every location before anything is written. Writes go to a temporary file renamed over the target only when complete (backed objects are written in place).
- Rule: `sctidy_dict.write_h5ad(directory, *, overwrite=False, **kwargs)` writes a dict of objects as one h5ad per key plus `sctidy_dict.json` (keys in order, file per key, format version); `read_h5ad_dict(directory)` (`sctidy.io.object_io`, also `st.read_h5ad_dict`) reads it back as a `sctidy_dict` of `sctidy_object`. Keys must be strings; other values raise and point to `save_session`; existing targets need `overwrite=True`, and no file is ever deleted.
- Rule: `save_session(objects, path, *, overwrite=False, compress=True)` / `load_session(path)` (`sctidy.io.session_io`, also `st.save_session`/`st.load_session`) save and load any object, including plotnine figures, as R `save`/`load` do. The payload is pickled with `cloudpickle` (stdlib `pickle`, `dill` and `joblib` failed on the `run_qc_report` plots); `cloudpickle` is not declared in `pyproject.toml` but installed with the pinned `joblib`. A header records format version, time and package versions; `load_session` warns on version differences. Documented as a trusted, short-term checkpoint for the same environment, not an archive. `overwrite=False` by default, as for the other scTidy writers.

### One-row QC overview with a cut `pct_mt` axis (2026-12-08, user request)

- Rule: `plot_qc_overview` (and so `run_qc_report(...)['plots']['before'|'after']`) is one row of panels: `<metric> (raw scale)` for each QC metric, then the `scatter_x` vs `scatter_y` scatter (titled `<sample>: before|after QC (n cells)`) and the linear-fit scatter. With the defaults: nFeature_RNA, nCount_RNA, pct_mt, QC scatter, linear fit, five panels. The former first row (distributions on log10(x + 1) / square-root axes) is dropped; this supersedes the three-row rule above. Scatter axes keep log10(x + 1) for `log_columns` and the square-root axis for `sqrt_columns`.
- Rule: the raw `pct_mt` panel (every `sqrt_columns` entry) has its x axis cut at max(Q3 + 3 IQR, finite cutoffs) plus 5% of the range, never beyond the data and cutoffs; histogram bins cover the drawn range, the density uses all cells, and the x label states the cut and the number of cells beyond it. Display only. New `raw_limits=None` lets `run_qc_report` share the cut between the before and after figure of a sample (computed on the before cells, as `metric_limits`).
- Rule: the fit subtitle is `linear fit on the drawn axes, n = <n>` / `Pearson r = ..., Spearman ρ = ...`, so it fits the narrower panel.

### scTidy types at the function boundary, `sctidy_dict` and `df.f_<verb>` (2026-12-07, user request)

- Rule (target convention, rolled out module by module): public functions take and return scTidy types at the call boundary and compute on native objects inside. The `sctidy.core._boundary.sctidy_io` decorator replaces every `sctidy_object` argument (also inside dict/list/tuple arguments) by its AnnData, then converts the result: AnnData -> `sctidy_object` (no copy; the same wrapper when the function edited the caller's object in place), `dict` -> `sctidy_dict`, recursively through dict values and list/tuple items. DataFrames, figures and other values are unchanged. A call from inside the `sctidy` package that passes no `sctidy_object` is not converted, so internal code keeps working on AnnData and plain dicts.
- Rule: `sctidy_dict` (`sctidy.sctidy_dict`, module `sctidy.core.tidy_dict`) is a plain `dict` subclass with `pick_sub_dict(keys, *, missing='error')`: one key or a list of keys, result in the order given as a `sctidy_dict`; missing keys raise `KeyError` listing them, `missing='ignore'` skips them.
- `drop_sub_dict(keys, *, missing='error')` uses the same key validation and missing-key policy as `pick_sub_dict`. It excludes each requested key once and returns a new `sctidy_dict` in original insertion order, sharing retained values with the unchanged input.
- Rule: DataFrames stay native pandas (no DataFrame subclass). Besides `df.peek()`, sctidy attaches the table verbs of `sctidy.core.verbs` to `pandas.DataFrame` as methods (`df.mutate(...)` is `verbs.mutate(df, ...)`). Only the four verbs whose names pandas already uses carry an `f_` prefix: `f_filter`, `f_count`, `f_rename`, `f_join` (user decision 2026-12-07, replacing first a `df.tidy` namespace and then an `f_` prefix on every verb); the list is fixed so method names do not depend on the pandas version. Each returns a new DataFrame, so calls chain (`df.f_filter(...).arrange(...)`). `@name` resolves in the caller's scope as with the function form: the forwarding and boundary wrapper frames are skipped. An existing pandas attribute of the same name is never replaced (a `UserWarning` names it).
- Rule: `sctidy_object(obj)` with a `sctidy_object` shares its AnnData (no copy unless `copy=True`).
- Pilot (2026-12-07): `run_scrublet`, `run_scdblfinder`, `remove_doublets`, `remove_doublets_scdblfinder` and `run_qc_report` carry `sctidy_io`, so they return `sctidy_object` (and `sctidy_dict` for dict results) for AnnData input too; `inplace=True` on an AnnData edits that AnnData and returns a wrapper of it (`result.adata is adata`). `load_10x_samples` returns a `sctidy_dict`. `sctidy_object` gains `copy()` and `write_h5ad(filename, **kwargs)` so AnnData-style code on the results keeps working. Other modules follow in later batches.
- Batch 2 (2026-12-07, user request): every public function documented as returning a `dict` (134 more, in 77 modules: workflow plans, QC/ambient reports, markers, label transfer, trajectories, regulons, communication, spatial, bulk) carries `sctidy_io`, so its dict results are `sctidy_dict` and AnnData results `sctidy_object`. `find_10x_sample_paths` returns a `sctidy_dict`. Not converted: `exec_pipeline` (returns the caller's own namespace), `fastq_to_h5ad` (documented to return native AnnData) and `get_history` (DataFrame). `sctidy_dict` gains `remove_doublets_scdblfinder(...)` (method form of `remove_doublets_scdblfinder(samples, ...)`) for batch doublet removal.
- Rule: at the boundary a `sctidy_dict` argument reaches the function body as a plain `dict` (like `sctidy_object` -> AnnData), so anything the body stores in `uns` stays writable by anndata's h5ad/zarr writers, which know only `dict`. Writing: sctidy registers `sctidy_dict` with anndata's h5ad and zarr writers using the `dict` encoding and writer (`sctidy.core._h5ad_io`, done when `sctidy_object` is imported), so `sctidy_dict` values a user stores in `uns` are written by `obj.write_h5ad`, `adata.write_h5ad`, `write_zarr` and `scanpy.write`, and read back as plain `dict`. The registry is anndata-internal (no public API in the pinned anndata 0.12.0); if registration fails, one `UserWarning` is emitted and `sctidy_object.write_h5ad` falls back to converting those values to `dict` (`sctidy.core._boundary.plain_dicts`) for the write. Chosen over the fallback alone because the fallback left `adata.write_h5ad`, `write_zarr`, `sc.write` and concatenated objects raising `IORegistryError`.
- Rule: dict-typed inputs are checked with `isinstance(x, dict)`, so a `sctidy_dict` is accepted wherever a dict is (`run_velocity_batch(datasets, output_h5ad)`, `prepare_velocity_input(barcode_map)`, `run_cellrank_fate(terminal_states)` previously required `type(x) is dict`).

### `run_samples_integration` without doublet removal; `run_qc_report` on a sample dict (2026-12-07, user request)

- Rule: `run_sample_integration` is renamed `run_samples_integration` (user decision) and no longer removes doublets: `run_doublet_detection`, `min_cells_for_doublet` and `scdblfinder_arguments` are removed. Passing one of them raises `TypeError` naming `remove_doublets_scdblfinder`; other unknown keywords raise `TypeError` as before. Doublets are removed once, per sample, by `remove_doublets_scdblfinder`, whose `sctidy_dict` (or the QC-filtered `sctidy_dict` of `run_qc_report`) is passed in. The workflow record is `uns['sctidy']['workflows']['run_samples_integration']`, without `run_doublet_detection`/`doublets_removed`. The old name is not kept as an alias (the function was not on PyPI under a stable contract; user decision to update GitHub and PyPI together later).
- Rule: `run_qc_report(data)` accepts a mapping `{sample_id: object}` such as the `sctidy_dict` from `remove_doublets_scdblfinder` (option A, user decision). Each sample runs `filter_qc_mad` with the given options; `batch_column` is required, must exist in every sample, and a label may not occur in two samples, so the per-sample bounds equal those of the merged object with `batch_column`. `obj_filtered` is a `sctidy_dict` `{sample_id: sctidy_object}` (input order); `outlier_cells` a `sctidy_dict` `{sample_id: [cell IDs]}` because barcodes may repeat across samples; `summary_table` has one row per sample; `qc_table`, `thresholds` and `batch_summary_table` are stacked per-sample tables; `metric_summary_table` counts all cells; the pooled (`'all'`, `scatter`, `violin`, `density`) and per-sample plots are drawn from the samples' `obs` only (expression matrices are never concatenated). Verified on synthetic data against `run_qc_report(ad.concat(...), batch_column='sample_id')`: identical kept cells, thresholds (exact), metric and per-sample summaries, and plot keys. A sample emptied by QC raises `ValueError` naming it, as in `run_qc_list`. Single-object input is unchanged (the body was split into helpers without changing the computation).

### `remove_doublets_scdblfinder` for one sample or a sample mapping (2026-12-07, user request)

- Rule: `remove_doublets_scdblfinder(data, *, source='layer:counts', library_column='sample_id', unassessed='keep', expected_doublet_rate=None, cluster_column=None, n_features=1352, n_components=20, n_artificial=None, n_iter=3, min_cells=30, random_seed=42, overwrite=False)` equals `remove_doublets(run_scdblfinder(data, source=source, library_column=library_column, <scoring parameters>), method='scdblfinder', unassessed=unassessed)`. A mapping `{sample_id: object}` is processed entry by entry (input order kept) and returns a `sctidy_dict` `{sample_id: sctidy_object}`; a single object returns a `sctidy_object`. `sctidy_dict.remove_doublets_scdblfinder(...)` is the method form. The default `source='layer:counts'` matches the counts layer written by `load_10x_samples`. Changed 2026-12-17 (entry "Parameter defaults aligned"): `source=None` (registered counts) and `library_column` required.
- Renamed from `remove_doublets_scdblfinder` before release (user decision 2026-12-07): the name says which backend runs and that cells are removed. `run_scDblFinder` was rejected because it differs from the scoring-only `run_scdblfinder` only by case, and `run_*` functions in sctidy score without removing cells.
- The `run_scdblfinder` scoring parameters are explicit keyword arguments with the same defaults (scDblFinder 1.28.0 port defaults), replacing the earlier `scdblfinder_arguments` dict, so `help()` shows every default (user request). `n_jobs` (only 1 supported) and `inplace` are not exposed. `run_samples_integration` (then `run_sample_integration`) later dropped its doublet step entirely (see above).

### Shorter QC overview keys and a sctidy_object `obj_filtered` (2026-12-07, user request)

- Rule: `run_qc_report(...)['plots']` keys are `scatter`, `violin`, `density`, `before`, `after`. `before`/`after` are dicts whose `'all'` entry is the pooled figure (R `overview_before`/`overview_after`), followed by one entry per sample as above; `overview_before`/`overview_after`/`overview_before_all`/`overview_after_all` are removed (`plots['overview_before_all']` -> `plots['before']['all']`, `plots['overview_after'][sid]` -> `plots['after'][sid]`). A sample named `'all'` raises `ValueError` rather than overwriting the pooled figure.
- Rule: `run_qc_report(...)['obj_filtered']` is a `sctidy_object` for one object (wrapping the filtered AnnData without a copy), also for AnnData input, and a `sctidy_dict` for a `{sample_id: object}` mapping; use `.adata` for the AnnData. All `obs` columns survive filtering, including `scDblFinder_score`/`scDblFinder_class` from `run_scdblfinder`. `filter_qc_mad` still returns the input type.

### `add_velocity_layers_from_loom`: velocyto loom input for data not processed by scTidy (2026-12-07, user request)

- Rule: `velocity_loom.add_velocity_layers_from_loom(data, loom_files, *, sample_column='sample_id', gene_attribute='Gene', var_column=None, layers=('spliced', 'unspliced', 'ambiguous'), min_cell_fraction=0.9, overwrite=False)` (and `sctidy_object.add_velocity_layers_from_loom`) reads existing velocyto loom files and adds integer sparse splice layers to an object whose counts, QC, clustering and UMAP were made elsewhere. This partly reverses the earlier "no loom" decision: reading loom is back, running velocyto stays removed (`backend='velocyto'` still raises). Reason: data that did not start from FASTQ in scTidy (velocyto on Cell Ranger output, shared or public looms) must be usable for velocity.
- Rule: it only adds layers; X, obs, var, embeddings, graphs and other layers are unchanged, unlike `prepare_velocity_input` (which writes the target counts to X and marks inherited results for reassessment). Intended place: after QC/clustering/UMAP, directly before `run_velocity`.
- Rule: cells are matched per sample by bare barcode (sample name removed, last run of >= 6 `ACGTN`, no `-<n>` suffix; velocyto `prefix:BARCODEx` parsed), so Seurat-merge, `anndata.concat(index_unique='_')`, STARsolo and plain names all work without a `barcode_map`. Genes by symbol with R `make.unique` duplicates, or by Ensembl accession with versions dropped. Missing cells/genes are zero, recorded and warned; below `min_cell_fraction` per sample raises. Read with h5py (an anndata dependency) in row windows; loompy is not needed. Not a top-level `st.` export (velocity is an optional branch, like `prepare_velocity_input`).

### `.type` on sctidy_object, sctidy_dict and DataFrame; `.shape` tuples (2026-12-07, user request)

- Rule: `sctidy_object.type`, `sctidy_dict.type` and (after `import sctidy`) `pandas.DataFrame.type` are read-only properties returning the class name as a string (`'sctidy_object'`, `'sctidy_dict'`, `'DataFrame'`; a subclass gives its own name). A string rather than the class object, so it prints readably; `type(x)` still gives the class. There is no `sctidy_dataframe`: tables stay native pandas, and the property is attached like `colnames` (never replacing an existing attribute). `df.type` shadows attribute reads of a column named `type`; use `df['type']` (verb expressions such as `filter("type == 'x'")` still see the column). Assigning `df.type = value` raises `AttributeError`, except that pandas' own `__setattr__` assigns an existing `type` column, as for any column name.
- Rule: `.shape` is not redefined: pandas' `DataFrame.shape` is already the `(rows, columns)` tuple and `sctidy_object.shape` already forwards AnnData's `(cells, features)` tuple. `sctidy_dict` gets no `shape` (use `len`). `Series` gets no `type` property.

### `s.unique` without parentheses gives the unique values (2026-12-16, user request)

- Rule: after `import sctidy`, `pandas.Series.unique` is wrapped so that `s.unique()` is unchanged (same call, arguments, return type and value) while `s.unique` without parentheses also acts as the unique values: `list(s.unique)` and `s.unique.list` give a `list` of Python scalars in order of appearance, missing values kept (`obj.metadata.celltype.unique.list`, like R `unique(obj$celltype)`); `x in s.unique` works and the repr shows the list. Class access `pd.Series.unique` still returns pandas' function. This is the only pandas attribute sctidy wraps rather than leaves alone; if `Series.unique` is not pandas' own (another package replaced it) it is left alone with a `UserWarning`. Rejected: `list(x).unique` (Python's built-in `list` accepts no new attributes) and `s.list.unique` (pandas already uses `Series.list` for pyarrow list columns). `Index.unique` and DataFrames are unchanged.
- Rule (2026-12-16, follow-up): list shortcuts are read-only properties without parentheses: `obj.colnames` / `obj.rownames` (cell / feature IDs, Seurat `colnames(obj)` / `rownames(obj)`), `samples.names` (R `names(obj.list)`), `s.levels` (a categorical column's categories in order with unused ones kept, otherwise the sorted unique non-missing values; R `levels(factor(x))`; pandas has no `Series.levels`, so nothing is replaced). `keys().list()` stays the one method form, next to `dict.keys()`. `s.unique` without parentheses is a read-only list stand-in (`len`, indexing, slicing, `==` against sequences, `in`, `index`, `count`, empty is false, registered as `collections.abc.Sequence`, unhashable).
- Rule: name-list parameters use one container test, `sctidy.core._api_utils.is_name_sequence`: ordered list-likes are accepted (list, tuple, 1-d ndarray, Index, Series values, Categorical, dict keys/values views, `s.unique`, any `Sequence`); str/bytes, set, dict, generators, MultiIndex and 2-d arrays are not. Applied to the user-facing name validators of `qc.filtering`, `plotting.visualization`, `plotting.dotplot`, `annotation.annotated_heatmap`, `clustering.subcluster` (`groups`), `pp.features` (`qc_feature_sets`) and `stats.maturity`; their messages and item checks are unchanged. Reason: `features=markers['gene'][:10]` (a Series) and `samples.keys()` were rejected by some entry points and accepted by others.
- Rule: `sctidy_dict.keys()` returns a live keys view (a `collections.abc.KeysView`: `len`, iteration, `in`, set operations, `reversed`, `.mapping`, as `dict_keys`) with `.list()` giving the keys as a `list` (`samples.keys().list()`). The built-in `dict_keys` type cannot be extended, hence the own view; `dict`, `**` unpacking, `json` and `pickle` do not call `keys()` on a dict subclass and are unchanged.

### `peek` returns its input; `colnames` / `rownames` (2026-12-07, user request)

- Rule: `peek(obj, n=10, *, max_columns=20, width=100)` (and `df.peek(n)`) prints the table and returns the input itself (the same pandas DataFrame or Series, not a copy, not `df.head(n)`), so it can sit inside a chain (`df.peek().mutate(...).peek(5)`); it previously returned `None`. A Series input is returned as the Series. `n` is now also positional in the function form (`peek(df, 5)`), as it already was in the method form. In IPython/Jupyter the returned frame is not displayed again under the printed table (user request 2026-12-07): on first use, `peek` swaps the shell display hook's class for a subclass that skips the value when it is the object `peek` just returned and the display comes from the same top-level statement (code object on the stack at the `peek` call); the record is cleared after each cell (`post_run_cell`). Since 2026-12-14 (user request) every object printed in the cell is recorded, so a tuple or list whose items were all printed by `peek` in that statement (`a.peek(), b.peek()`) is skipped too, and `sctidy_object.peek` records the object it returns, not only the printed `obs` frame. A chain ending in another verb, or `df` on a later line, is still displayed. Rejected: returning `None` (breaks chaining) and a DataFrame subclass with a silent repr (DataFrames stay native pandas). Outside IPython nothing is installed; any failure leaves the display unchanged.
- Rule: `verbs.colnames(df)` / `verbs.rownames(df)` return the column / index labels as a `list` (R `colnames`/`rownames`); pandas DataFrames also get read-only properties `df.colnames` / `df.rownames` (no parentheses, e.g. `samples.get('S1').metadata.colnames`). pandas has no attributes of these names, so no `f_` prefix; an existing attribute is never replaced. Non-DataFrame input raises `TypeError`.

### `peek` prints a polars-style table (2026-12-07, user request)

- Rule: `peek` output follows the polars/tidypolars `head()` print: `shape: (rows, columns)`, a box-drawn frame, column names, a `---` rule, a type row with Python type names rather than polars dtypes (user request): `str`, `int`, `float`, `bool`, `complex`, `datetime`, `timedelta`, `date`, `category[<level type>]` / `category[<level type>, ordered]`, and for object columns the Python types of the values (`list`, `int | str`; `object` beyond three types or when all missing), `null` for missing values and `…` for cut rows/columns, with `# N more rows` / `# N more columns: ...` footers. It replaces the earlier tibble-like `# DataFrame: r x c` header and `<chr>/<dbl>` tags. A named or non-default index is shown as the first column (pandas row labels such as cell IDs carry information that polars has no equivalent for). Plain stdout text only; polars is not required. Signature unchanged.

### `df.peek()` as a pandas method (2026-12-07, user request)

- Rule: `sctidy` attaches `object_display.peek` to `pandas.DataFrame` and `pandas.Series` as `peek(n=10, *, max_columns=20, width=100)`, so `obj.metadata.peek()` works. To keep `import sctidy` free of the scientific stack, it is attached once pandas is loaded: at import when pandas is already imported, otherwise on the first top-level `sctidy` name or `sctidy_object` use. An existing `peek` attribute on pandas is never replaced (a `UserWarning` is emitted instead). Output is identical to `peek(df, ...)`.

### `load_10x_samples` returns sctidy_objects by default (2026-12-07, user request)

- Rule: `object_io.load_10x_samples` gains `return_type='object'` (default), returning `{sample_id: sctidy_object}`; `return_type='anndata'` returns `{sample_id: AnnData}` as before. Reading, filtering and QC columns are unchanged; only the container differs. Code that slices or concatenates the result uses `obj.adata` or `return_type='anndata'`.

### Ensembl version suffixes stripped before every ID conversion (2026-12-07, user request)

- Rule: an Ensembl ID such as `ENSG00000129824.16` loses its `.16` version suffix before any ID conversion or matching. `convert_gene_ids`, `sc_features.annotate_sc_features` and `sctidy_object.annotate_sc_features` now default to `strip_ensembl_version=True` (previously `False`, where a versioned ID found no match in the unversioned OrgDb snapshot); `False` remains for exact versioned lookup. The original IDs are kept in the output. `convert_gene_ids_to_symbol`, `map_gene_ids` and `gene_positions.add_gene_positions` already stripped versions; `gene_positions.sex_genes(gene_key='gene_id')` returns unversioned IDs.

### ORA default output column `gene_symbols` (2026-12-01, user request)

The result of `run_overrepresentation_analysis` now adds a `gene_symbols` column after `genes` by default. Its content is the offline ENTREZID->SYMBOL annotation from `add_enrichment_gene_symbols(out, species=species)`; no new switch parameter was added. `add_enrichment_gene_symbols` stays a separate function. In other tables that contain gene IDs (`enrich_gene_sets`, `run_fgsea_gsea`, `run_preranked_gsea`), the IDs come from the user and their type is not fixed, so they are not converted by default; `annotate_pyscenic_regulons_go_kegg` already outputs symbols. This column is dropped before R oracle comparisons.

### New `map_gene_ids` and UniProt cross-references (2026-12-01, user request)

- New public function `gene_annotation_db.map_gene_ids(ids, *, from_type, to_type, species='human', db_path=None)`, covering SYMBOL ↔ ENSEMBL ↔ ENTREZID ↔ UNIPROT. It outputs a long table `from_id`/`to_id`. An unmapped ID keeps one row with a missing `to_id`, and one `UserWarning` is emitted (confirmed by the user).
- ENSEMBL input always has a trailing `.version` suffix removed before lookup (user request); `from_id` keeps the original input.
- UNIPROT covers only reviewed (Swiss-Prot) entries. The source is the official UniProt `idmapping_selected.tab.gz` (release 2026_04); the file and its sha256 are recorded in `annotations/uniprot_idmapping.sources.json`.
- Many-to-many control (user approved option 1): all directions go through Entrez GeneID, and the function deduplicates targets per input ID, so intermediate Entrez combinations do not multiply rows. No `collapse=` or "representative mapping" parameter was added. Merging recipes (collapsing with `/`, `validate='many_to_one'`) are written in GENE_ANNOTATION_DB.md.
- `build_gene_annotation_db` adds the optional `uniprot_path`, `uniprot_reviewed_path`, `uniprot_version` (all three must be given together). The content of the original `mapping` table is unchanged; a row-by-row comparison for human/mouse showed it is identical to the table before the rebuild.

### R-style values changed to Python style (2026-12-01, user approved)

Public parameter values and text in records/plots no longer use R's dotted spelling or the `TRUE`/`NA`/`NULL` literals. Old values are not kept and raise an error. Private R ports (`_r_hclust.r_hclust` and others) and R oracles still use R names, mapped inside the tests.

- Hierarchical clustering: `'ward.D2'` -> `'ward'` (same as SciPy `ward`), `'ward.D'` -> `'ward_d'`; the others, `single/complete/average/mcquitty/median/centroid`, are unchanged. This affects `hclust_method` of `prepare_monocle2_pseudotime_heatmap`/`prepare_monocle2_branched_heatmap` (default `'ward'`), `row_hclust_method` of `analyze_pyscenic_modules`/`prepare_pyscenic_auc`/`analyze_pyscenic_pseudotime_by_cell`, and `column_hclust_method` of `prepare_pyscenic_modules_heatmap`. The name mapping is in `_r_hclust.LINKAGE_METHODS`/`r_linkage_name`.
- monocle3 spatial autocorrelation `alternative`: `'two.sided'` -> `'two-sided'` (SciPy spelling).
- anchor transfer `weight_reduction` and `weight_embeddings` keys: `'rpca.ref'` -> `'rpca_ref'`.
- Text on plots: the outlier legend in QC plots, boolean annotations in annotated heatmaps and boolean coloring labels in trajectory plots `TRUE/FALSE` -> `True/False`; missing values in correlation plot labels `NA` -> `nan`; p-value/numeric labels in violin plots `NA/NaN/Inf/-Inf` -> `nan/inf/-inf`.
- Record values: `'NULL'`/`'NA'` -> `None` for fastMNN `prop_k`/`merge_order`/`min_batch_skip`/`batch_size` of each merge, all unset values in sctransform records (`n_genes`, `variable_features_n` and so on) and Seurat integration `k_filter` (anndata 0.12 can write these to h5ad); elastic net `lambda_choice`/`enet_lambda_choice` `'lambda.1se'/'lambda.min'` -> `'lambda_1se'/'lambda_min'`; monocle2 differential test table `family` `'negbinomial.size'` -> `'negbinomial_size'`; spatial SCT categorical design record `coding` `'contr.treatment'` -> `'contr_treatment'`.
- Kept: old column-name mappings when reading R/Seurat data, parsing of R output (such as `r_object_bridge` reading `TRUE`), private `as.character` comparisons, `~` in plotnine/patsy formulas, and `@` in query strings (see the 2026-12-01 user decision: `~ @ / $` are not changed).

### dotplot clipping parameters and pseudotime default column (2026-12-01, user approved)

- `col_min`/`col_max` of `prepare_dotplot` (Seurat `col.min`/`col.max`, which clip the scaled average expression before coloring) -> `scale_min`/`scale_max`. This matches the names of similar clipping parameters in the monocle2 heatmaps and avoids confusion with the `col_*` column selectors; the `attrs` record keys were updated to match. Old names are not kept.
- The default of `pseudotime_column` in `run_monocle2_design_test`, `fit_monocle2_gene_trends` and `compare_monocle2_smooth_groups` changed from `'pseudotime'` to `'Pseudotime'`, consistent with the monocle2 ordering output column and the other 8 defaults. The `pseudotime` column in long-table outputs (part of a fixed schema with `gene_id`, `group`, `fitted_mean`) is unchanged.

### bulk sample column and abbreviated parameters spelled out in full (2026-12-01, user approved)

Old names are not kept and raise an error; `parameters`/`attrs`/record keys follow the public names.

- bulk sample metadata ID column: `sample_id_column` -> `sample_column`, default `'samples_'` -> `'sample_id'` (consistent with the standard sample column of `fastq_to_object`, pseudobulk and others). This affects `run_bulk_limma_expression`, `prepare_bulk_violin`, `plot_expression_violin`, `compare_gsva_groups`, `score_ucell_bulk`; the `sample_scores` output column `samples_` of `score_ucell_bulk` was also renamed to `sample_id`. The `groupby` default `'groups_'` is unchanged. R oracle tests still pass a `samples_` column to R, and the Python side passes `sample_column='samples_'` explicitly.
- spatial SCT (`sctransform_glmgampoi`, `sctransform_v2`, `sctransform_glmgampoi_offset`, `sctransform_nb_theta_given`): `batch_var` -> `batch_column`; the batch design dict key and the `uns` record key `batch_var` -> `batch_column`.
- monocle2: `min_expr` -> `min_expression`, `pseudo_expr` -> `pseudo_expression`, `relative_expr` -> `relative_expression`, `expr_matrix` -> `expression_matrix` (including the `parameters` record keys).
- `explore_aucell_thresholds`: `thr_p` -> `threshold_p_value` (AUCell `thrP`; `attrs` key updated to match).
- `sc_nichenet.get_expressed_genes`: parameter `celltype` -> `cell_type`. `celltype` in data columns/values (such as example obs column names or the old R schema) is unchanged.

### CellChat selection cutoffs (2026-12-01, user approved)

In `select_cellchat_resource` (re-exported from `sc_cellchat`), names copied from CellChat were renamed to project names, the `provenance` keys were updated to match, and the old names are not kept: `thresh_p` -> `p_value_cutoff` (raw p, not adjusted p), `thresh_fc` -> `log_fc_cutoff`, `thresh_pc` -> `min_pct`. The logFC of CellChat 2.2.0 `identifyOverExpressedGenes` is a difference of `log(mean(expm1(x))+1)`, which is a natural log, so `log2_fc_cutoff` is not used; the cutoff values correspond directly to R `thresh.fc`.

### Result record keys named the same as public parameters (2026-12-01, user approved)

The record keys below still used retired parameter names and were renamed to the matching public parameter names; the old keys are not kept: `diagnostics['num_clusters']` -> `n_clusters` in the monocle2 heatmaps (`prepare_monocle2_pseudotime_heatmap`, `prepare_monocle2_branched_heatmap`) (the private `_prepare` parameter updated to match); `parameters['num_iter']` -> `n_iter` in the `monocle3_cluster_cells` record; `parameters['resolution_parameter']` -> `resolution` in the `cluster_monocle2_cells` record. All three were added to `RETIRED_RECORD_KEYS`.

## Monocle entry names (2026-12-04)

The one-call trajectory entries of Monocle 2 and Monocle 3 now share the `run_<engine>_trajectory` name and both take an AnnData / `sctidy_object`:

| Old | New | Meaning |
| --- | --- | --- |
| `monocle2_trajectory.run_monocle2_trajectory(counts, metadata, ...)` | `monocle2_trajectory.fit_monocle2_trajectory(counts, metadata, ...)` | Monocle 2 on a genes x cells count matrix plus metadata (unchanged behaviour and parameters). |
| — (new) | `monocle2_trajectory.run_monocle2_trajectory(data, *, source, ...)` | `prepare_trajectory_input` then `fit_monocle2_trajectory`; counterpart of `monocle3_trajectory.run_monocle3_trajectory(data, *, source, ...)`. |

No alias is kept for the old meaning of `run_monocle2_trajectory`: a call with a count matrix and metadata now fails at the `source` keyword.

**Monocle 3 count source renamed `counts_layer` -> `source` (2026-12-04, user request).** This is the compatibility review that `API_CONVENTIONS.md` leaves open for expression sources. In `preprocess_monocle3_cds`, `run_monocle3_trajectory`, `run_monocle3_graph_test`, `fit_monocle3_models`, `aggregate_monocle3_gene_expression` and `sctidy_object.preprocess_monocle3_cds` the parameter only ever chose which same-axis matrix of the AnnData holds the raw counts, which is the single "choose the expression source" concept. It now takes `'X'` or `'layer:<key>'`, as Monocle 2 does (`counts_layer='counts'` becomes `source='layer:counts'`); `'raw'` is rejected because raw has its own feature axis, and a bare layer name is rejected rather than guessed. The record keys follow the parameter (`uns['monocle3_preprocessing']['source']`, `parameters['source']` of the trajectory result, the `source` key of the `fit_monocle3_models` dict). The count checks (nonnegative integers, positive libraries) are unchanged. No alias is kept. The Seurat import parameter `counts_layer` of `read_sc_object` / `read_sc_objects` names a layer inside the Seurat object, a different concept, and is not renamed.

**Pseudotime column named `Pseudotime` everywhere (2026-12-04, user request).** The 2026-12-01 change above set the `pseudotime_column` defaults to `'Pseudotime'`, but the DDRTree ordering output (`order_monocle2_cells` / `fit_monocle2_trajectory` / `run_monocle2_trajectory` `cells`) still wrote `pseudotime`, so a DDRTree result passed to `fit_monocle2_gene_trends` with defaults failed (seen in `examples/monocle2_heatmap_example.py`). Every column that holds pseudotime itself is now `Pseudotime`, matching `State`, the ICA ordering output and R Monocle 2 `pData`: the Monocle 2 `cells` table; the gene-trend `predictions` / `observations` long tables (the 12-01 note kept them lowercase; they now follow); the per-gene `detect_monocle2_bifurcation_points` table; heatmap `column_metadata`; the `monocle2_ext_qc` table and `monocle2_ext_sample` units; the `sc_pseudotime_composition` cell tables and the composition-plot marker table; the Monocle 3 ordering DataFrame (`order_monocle3_cells(...)['pseudotime']['Pseudotime']`) and the `prepare_monocle_trajectory` / `plot_monocle3_trajectory` colour column (`color_column='Pseudotime'`). Unchanged: compound names (`monocle3_pseudotime`, `beam_pseudotime`, `geometric_pseudotime`, `mean_pseudotime`, `{key_added}_pseudotime`, `pseudotime_min`/`pseudotime_max`), the `pseudotime_column` parameter name, result-dict keys (`'pseudotime'` of the Monocle 3 ordering dict, slingshot storage keys), and pySCENIC evidence labels. No alias column is written.

## Subpackage layout (2026-12-12, user approved)

The flat package and its five layers (next section) were replaced by subpackages with an import level each (`_utils` -> `_r` -> `core`, `_kernels` -> `pp`, `plotting`, `integration` -> `qc`, `stats`, `clustering`, `annotation`, `trajectory`, `spatial` -> `io`, `regulon` -> `fastq`, `communication`, `workflows`; see [MODULE_LAYERS.md](MODULE_LAYERS.md)). Module paths changed (for example `sctidy.sc_qc` is `sctidy.qc.metrics`, `sctidy.dimensionality` is `sctidy.pp.dimensionality`); the top-level `sctidy` names are unchanged. The 0.5.3 module paths still import, as aliases of the new modules with a FutureWarning, and `load_session` and `params` resolve them (table in `sctidy._utils.former_paths`; added after review the same day, replacing the first plan of keeping no alias). Two pieces of code moved: Leiden/Louvain and `find_clusters` from `dimensionality` to `clustering.graph_clusters`, and Seurat FindClusters from `sc_snn_clustering` (now `pp.snn_graph`) to `clustering.snn_clusters`. Results and stored record keys are unchanged; histories saved before the change still resolve facade methods in methods text.

The tests follow the same layout: `tests/<subpackage>/` holds the tests of that subpackage, cross-package contract tests stay in `tests/`, and `tests` became a package (helpers import as `from tests import _paths`).

## Module layers and shared helpers (2026-12-08, user approved)

The package is organised in five layers by import direction (see [MODULE_LAYERS.md](MODULE_LAYERS.md), enforced by `tests/test_module_layers.py`): core (types, tables, IO, shared R numerics) -> analysis and plotting -> single cell -> spatial. `sctidy_object` and `sctidy_dict` stay in core as the object shared by single cell and spatial and keep all their methods; the methods load higher layers lazily.

Step 1a moved private helpers that made lower layers import from higher ones. Each body is moved verbatim and the old module re-exports the name, so behaviour and old private imports are unchanged:

| Helper | From | To |
| --- | --- | --- |
| `_RRandom` (R Mersenne-Twister / Inversion RNG) | `sc_cell_cycle` | `_r_random` |
| `_sd`, `_signif`, `_seq_len_out`, `_dnorm`, `_bw_nrd0`, `_bin_dist`, `_approx` (R `density` numerics) | `sc_aucell_thresholds` | `_r_stats` |
| `_source` (expression source parser) | `scanpy_workflow` | `single_cell` |
| `_ids`, `_numeric` (table ID / numeric checks) | `sc_regulon_io` | `tidy_table` as `_table_ids`, `_real_values` |
| `_predictor_matrix`, `_batch_design` (SCT design) | `spatial_sct` | `_sct_glmgampoi_design` |

`sample_analysis`, `_glmgampoi_overdisp`, `_glmgampoi_122` and the `_sct_*` modules are assigned to analysis: they are platform-independent models used by both single cell and spatial.

Step 1b merged private helpers whose arguments and body were identical in several modules (checked on the AST). Each module now imports the shared copy under its old private name; error types, messages and return values are unchanged (`tests/test_shared_checks.py`):

| Shared helper | Replaces the identical copies in |
| --- | --- |
| `_checks._python_bool` | `_bool` of sc_ambient_workflow, sc_cnv, sc_milo, sc_snn_clustering |
| `_checks._positive_integral` | `_positive_int` of sc_cnv, sc_nichenet, sc_regulon_heatmap, ucell_scoring |
| `_checks._positive_python_int` | `_positive_int` of gsva_analysis, preranked_gsea |
| `_checks._integral_at_least` | `_int` of fgsea_gsea, sc_sctransform |
| `_checks._bool_flag` / `_checks._r_logical_flag` | `_flag` of sc_sample_density, sc_sctransform / pseudotime_composition_plotting, sc_regulon_evidence |
| `_checks._whole_number` | `_whole` of sc_regulon_auc_plotting, sc_regulon_module_plotting |
| `_checks._source_spec` / `_checks._is_source_name` | `_source` of sc_cnv, spatial_banksy / `_source_name` of sc_input, sc_qc |
| `_checks._warn_user` | `_warn` of _fastmnn_core, sc_ambient_workflow, sc_seurat_integration, sc_workflow |
| `single_cell._writable_object`, `single_cell._finish_write` | `_object` of sc_cnv, ucell_scoring; `_finish` of sc_cnv, sc_milo, sc_slingshot |
| `fastq_resources._reference_bytes` | fastq_workflow, spatial_fastq |
| `_deseq2_size_factors._libm`, `spatial_banksy._coordinates` | _deseq2_dispersion; spatial_niche |

Same-named checks that differ in behaviour were not merged, because merging would change accepted inputs or exception types: `_ids` (8 versions: empty input, blank strings, uniqueness and return type differ), `_real` (14), `_bool` (5: `np.bool_` acceptance, TypeError vs ValueError, return value), `_positive_int` (8, incl. `minimum`/`maximum` variants), `_strings` (5). Instead of merging them, their shared input contract is tested (see the 2026-12-08 scalar-check entry).

Output shape rule for later steps (not yet applied to every function): one object in -> the same object type out; a `sctidy_dict` of samples in -> a `sctidy_dict` with the same keys and order; several results -> one `sctidy_dict` keyed by result name (samples inside each result); DataFrames and figures are returned as they are.

### Step 2, spatial batch (2026-12-08)

`sctransform_glmgampoi`, `sctransform_v2`, `sctransform_glmgampoi_offset`, `sctransform_nb`, `sctransform_nb_offset`, `sctransform_nb_theta_given`, `read_visium`, `read_visium_hd`, `read_stereoseq`, `import_visium_result`, `import_visium_hd_result`, `import_stereoseq_result`, `execute_visium_workflow`, `execute_stereoseq_workflow` and `run_stereoseq_workflow` carry `sctidy_io`, like the rest of the spatial readers and FASTQ entries. A user call with AnnData or `sctidy_object` input returns a `sctidy_object` (plans: `sctidy_dict`); calls from inside the package are unchanged. AnnData attributes are forwarded, but slicing an object needs `obj.adata[...]` (or `subset`), and `execute_*_workflow(plan, run=False)` returns an equal `sctidy_dict`, no longer the same dict object.

### Step 2, single-cell and core batch (2026-12-08): shape-preserving boundary

`sctidy_io(wrap='input')` keeps the shape of the input: a call whose arguments hold a `sctidy_object` or `sctidy_dict` gets scTidy types back (`inplace=True` returns the same wrapper; a `sctidy_dict` of samples keeps its keys and order), and an all-native call (AnnData, plain dict, DataFrame, paths) gets the native result back, from any caller. It is used where the AnnData -> AnnData contract is public and native consumers (Scanpy, AnnData-only functions) rely on it: `single_cell.get_metadata`, `get_features`, `get_embedding`, `get_expression`, `fetch_data`, `subset`, `set_metadata`, `map_annotations`, `transfer_annotations`; `fastq_workflow.execute_cellranger_workflow`, `fastq_to_h5ad`; `sample_analysis.aggregate_pseudobulk`; `sc_sample_density.generate_sample_object`; `sc_workflow.run_samples_integration`, `run_samples_clustering`; `sc_annotation.annotate_cells_manual`, `annotate_clusters`; `column_names.standardize_column_names`. These now all accept `sctidy_object` input (the `single_cell` accessors previously rejected it). With `sctidy_dict` input, `execute_cellranger_workflow(plan, run=False)` returns an equal `sctidy_dict`, not the same object. The default `wrap='always'` (readers, spatial, doublets, QC) is unchanged.

## Prepared plot data with plot methods (2026-12-08, user approved)

`prepare_*(...).plot_*()` is the chained form of `plot_*(prepare_*(...))` for every `prepare_*` that has a plot function. A user call returns a `sctidy_plot_dict` (a `sctidy_dict`) for dict results or a `sctidy_plot_table` (a `pandas.DataFrame`) for table results (`sctidy.core.plot_data`, core layer). The values are unchanged: same keys, columns, index, dtypes and `attrs`, and `plot_*(prepared)` works as before. The data name the `prepare_*` that made them (`prepared_by`) and have one method per plot function that draws them; any other `plot_*` method raises `TypeError` naming the right one, rather than drawing data of another plot. Calls from inside the package get the native result (as with `sctidy_io`), so internal code that prepares and draws (QC report, nested UMAP feature panels) is unchanged.

- Table selection, copies and arithmetic give a plain `DataFrame` (`_constructor`), so plot methods appear only on the prepared table itself.
- No generic `.plot()` (2026-12-08, user decision): figures are drawn by the specific method name, so `.plot` on a prepared table stays pandas' plot accessor and no "default plot" order is implied when a `prepare_*` has several plot functions (`prepare_qc_plots`, `prepare_monocle_trajectory`). `native()` returns the plain dict or DataFrame.
- `prepare_ligand_target_visualization` is not chained: it returns targets x ligands and `plot_nichenet_ligand_target_heatmap` draws ligands x targets, so chaining would need a silent transpose.
- Object-level `prepare_*` are also `sctidy_object` methods (`prepare_umap`, `prepare_dotplot`, `prepare_sc_violin`, `prepare_spatial`, `prepare_clustree_overlay`, `prepare_cell_type_percentage` on `obs`), returning the same plot data.
- Prepare functions that build analysis input rather than a figure (`prepare_trajectory_input`, `prepare_velocity_input`, `prepare_monocle2*`, `prepare_sample_object`, `prepare_monocle2_knn_graph`) are unchanged.

## Analysis results as plot data; object plot and workflow methods (2026-12-08, user approved)

- Analysis functions whose result a plot function draws as it is return plot data on a user call, exactly like `prepare_*`: `run_mfuzz` (`plot_mfuzz_clusters`), `correlate_gene_scores` and `calculate_gene_score_correlation` (`plot_gene_score_correlation`), `infer_cellchat_communication` (`plot_cellchat_communication_dotplot`), `tidy_cellphonedb_interactions` (`plot_cellphonedb_interactions`), `run_nichenet` (`plot_nichenet_ligand_target_heatmap`), `summarize_expression` (`plot_expression_summary`), `summarize_composition` (`plot_composition`). The registry is `sctidy.core.plot_data._PLOTS`; the producer carries `@plot_data` above `sctidy_io`.
- Three results are plot data in one form only (`_WHEN`): `summarize_expression` without `sample_column` (the per-group table `plot_expression_summary` draws; per-sample summaries stay plain DataFrames), `summarize_pyscenic_auc` with `level='sample'` (the table `plot_pyscenic_sample_diagnostics` reads; `level='group'` stays a plain DataFrame), and `learn_monocle3_graph` on a DataFrame (the graph dict; on an AnnData/`sctidy_object` the result is the object with the graph in `uns`, unchanged).
- `sctidy_io` looks through the `plot_data` wrapper to the real caller (`_boundary._TRANSPARENT_CODE`), so `learn_monocle3_graph(adata, ...)` from user code still returns a `sctidy_object`.
- Plots drawn straight from the object are `sctidy_object` methods: `plot_embedding`, `plot_feature`, `plot_qc_overview`, `plot_expression_violin`, `plot_annotated_heatmap` (with the existing `plot_velocity_result`, `plot_cellrank_result`). `summarize_expression`, `summarize_composition` are object methods returning plot data; the object methods `run_nichenet` and `calculate_gene_score_correlation` also return plot data.
- `plot_mfuzz_fpc` (draws a parameter scan, not a result) and `plot_monocle2_gene_trends` (draws raw expression plus metadata, three inputs) stay functions.
- The single-cell workflow chains end to end: `sctidy_dict.run_qc_report`, `sctidy_dict.run_samples_integration` and `sctidy_object.run_samples_clustering` delegate to the functions of the same name (results identical, checked on synthetic data: cluster labels and UMAP equal to the function form). README Quick start and Fig 1 show the chain; the `>>>` pipe is the optional form.

## Step records as tables: `tidy_records` (2026-12-09, user approved)

- Rule: `records.tidy_records(data, path=None, *, keys=None)` (core layer; also `sctidy_dict.tidy_records`, `sctidy_object.tidy_records`, top-level `st.tidy_records`) reads one record of `uns['sctidy']`, named by one dotted path, from every sample into one DataFrame. User choices: the name `tidy_records` (it reshapes stored records, like `tidy_cellphonedb_interactions`; `summarize_*` computes statistics and `summarise` aggregates `obs` rows); `sample_id` as the first column, not the index (as `summary_table` and `count`); one path per call.
- Rule: the value at the path gives the rows: a dict of scalars one row per sample (lists, arrays, nested dicts only when named in `keys`); a dict of dicts one row per entry (`key` column); a DataFrame its rows, a non-default row index (cell barcodes) becoming the first column; a scalar one column. A field one sample lacks is NA; a sample without the record, a `keys` name no sample has and a list path raise. No per-step column lists are kept, so new steps need no change.
- Rule: on a merged object the records kept per sample (`uns['sctidy']['samples']`, written by `run_samples_integration`) are read when any sample has the path's first part, else the merged object's own record (`cluster_columns`, `integration`) is read without `sample_id`. `path=None` lists the records (`path`, `kind`, `level`, `n_samples`).
- Rule: read-only and not recorded (no `single_threaded`, like `get_history`), so reading records does not add steps to the history or Methods text.
- Tables computed from `obs` (`count`, `summarise`, `summarize_composition`), tables a function returns (`run_qc_report()['summary_table']`), the history (`get_history`) and cell retention across steps (`summarize_cell_retention`, now also top-level) stay separate.

## FASTQ batches: find, compute, load (2026-12-09, user request)

- Rule: `fastq_workflow.find_fastq_paths(fastq_directory, *, platform, pattern=None)` returns a `sctidy_dict` `{sample_id: fastq_dir}`, like `find_sample_paths` for matrices. The sample ID is the Illumina FASTQ prefix (`<sample>_S<n>_L<nnn>_R1/R2_<nnn>.fastq[.gz]`), not the folder name, because Cell Ranger and Space Ranger select files by `--sample`; the root and its direct subdirectories are scanned, I1/I2 reads are ignored, unpaired R1/R2 lanes and a sample found in two folders raise. `stereoseq` raises (SAW takes explicit `fastq_r1`/`fastq_r2` lists per sample).
- Rule: `run_omics_workflow_batch` accepts that dict as `samples` (a `str`/`Path` value means `{'fastq_dir': value}`; a shared `fastq_dir` as well raises). Its result gains `sample_paths`, a `sctidy_dict` `{sample_id: path}` of the successful samples (Cell Ranger run directory, Space Ranger `outs`, SAW GEF), `None` when planned, so `load_samples(runs['sample_paths'], platform=...)` continues the matrix workflow; `remove_ambient_rna('auto')` finds the Cell Ranger raw matrix of each run.

## Lowercase class and method names, scTidy display name (0.4.0, 2026-12-08, user request)

- Rule: the classes are `sctidy_object` and `sctidy_dict` (formerly `ScTidyObject`, `ScTidyDict`); `obj.type` returns `'sctidy_object'` / `'sctidy_dict'`. Not `sctidy.object`/`sctidy.dict`: `object` and `dict` would shadow the builtins on `from sctidy import *` and read as submodules.
- Rule: every CamelCase method of `sctidy_object` (73) is renamed to the snake_case name of the module function it delegates to, so `obj.f(...)` is `f(obj, ...)`. Where the name is not a plain case change: `AlignCDS` → `align_monocle3_cds`, `CellCycleScoring` → `score_cell_cycle`, `ClusterCells` → `cluster_monocle3_cells`, `FindClustersSNN` → `find_snn_clusters`, `FindNeighbors` → `build_neighbors`, `FindNeighborsSNN` → `build_snn_graph`, `FindVariableFeatures` → `select_highly_variable`, `History` → `get_history`, `IntegrateLayers` → `run_seurat_integration`, `NormalizeData` → `normalize_log1p`, `PlotSeuratClustreeOverlay` → `plot_clustree_overlay`, `PreprocessCDS` → `preprocess_monocle3_cds`, `ReduceDimension` → `reduce_monocle3_dimension`, `SCTransform` → `run_sctransform`; `SetIdents`/`SetDefaultSource` → `set_idents`/`set_default_source`. History entries now name `sctidy_object.<snake_name>`.
- Rule: the display name is scTidy. The import and distribution name `sctidy`, `SCTIDY_*` environment variables, the repository path and GitHub URL, vendored upstream files, benchmark logs/snapshots and clean-room provenance records are unchanged.
- No compatibility aliases (user decision: no saved sessions to keep): `ScTidyObject`, `ScTidyDict` and the CamelCase methods raise `ImportError`/`AttributeError`. Sessions pickled by 0.3.x name the old classes and do not load in 0.4.0. Seurat function names in text that refers to the R function (for example "Seurat FindAllMarkers", Methods text) are kept.
- The manuscript (describing 0.3.3) is updated with the next released version.

## Step 2, analysis and plotting batch; scalar-check contract (2026-12-08, user approved)

- Rule: `run_pseudobulk_de`, `run_pseudobulk_design_de`, `summarize_composition`, `summarize_expression`, `plot_embedding` and `plot_feature` accept a `sctidy_object` (`@sctidy_io(wrap='input')`); they raised `TypeError: expected native AnnData` before. Their tables and figures are returned unwrapped, and a native call is unchanged. Found by calling every public function whose first parameter is `data`/`adata` with an AnnData and with its wrapper and comparing the errors; the other functions already unwrap the object themselves.
- Rule: same-named scalar checks are not merged (their wording, exception type and range options differ). `tests/test_check_helper_contract.py` instead holds every module-level `_bool`, `_positive_int` and `_real` to one input contract: NumPy scalars are accepted like Python ones, `bool` is never a number, NaN/inf are never real, returned values are Python scalars; the list of copies may only shrink (new code uses `sctidy._utils.checks`). The contract found two copies that rejected NumPy scalars, now fixed: `gene_positions._bool` (`np.bool_` for `overwrite`/`inplace`) and `trajectory_sample_statistics._positive_int` (`np.int64` for `spline_df`, `min_donors`, `min_cells`, `min_cells_per_donor`, `max_dense_bytes`).

## Multi-platform readers, one naming convention (0.4.0, 2026-12-08, user request)

- Rule: `run_omics_workflow(platform=...)` names the platform: `'10x_chromium'` (formerly `'single_cell'`), `'visium'`, `'visium_hd'`, `'stereoseq'`. The former name raises a `ValueError` naming the new one; there is no alias. `object_io.PLATFORMS` is the one list shared by the FASTQ entry and the readers.
- Rule: `object_io.load_samples(sample_paths, *, platform, ...)` and `object_io.find_sample_paths(data_directory, *, platform, ...)` replace `load_10x_samples`, `find_10x_sample_paths` and `spatial_io.read_visium_list` (removed, no aliases; the R file names `load_10x_samples.R`/`find_10x_sample_paths.R` stay the parity reference). `platform` is required and never inferred. `'10x_chromium'` accepts a matrix directory, a 10x `.h5`, a Cell Ranger run/`outs` directory or a STARsolo run/`Solo.out` directory; the spatial platforms call `read_visium`/`read_visium_hd`/`read_stereoseq` with `reader_options` (shared by all samples, `tissue_only=True` by default as R `filter.matrix = TRUE`). 10x-only arguments (`matrix='raw'`, `min_cells`, `min_features`, `layout`, ...) raise on spatial platforms instead of being ignored. `find_sample_paths(platform='stereoseq')` raises (one GEF/GEM file per sample).
- Rule (user choice: symbols + `var['gene_ids']`): every 10x read (`load_samples`, `fastq_to_object`, `run_omics_workflow`, `read_starsolo_velocity`, `read_visium`, `read_visium_hd`, raw paths of `remove_ambient_rna`) goes through one reader with Seurat `Read10X`/`CreateSeuratObject` naming: var names are the symbols (`NA`/blank -> ID, R `make.unique`, `_` -> `-`), the IDs are in `var['gene_ids']`, only Gene Expression is kept when several feature types are present (no warning). Stereo-seq uses the same rule on `gene_name`. Downstream symbol lookups (`^MT-` QC, cell cycle, gene sets, plotting) therefore work on FASTQ and spatial results too: before, their var names were IDs and `pct_mt` was 0.
- Rule: single-cell cell names are the barcodes, with the sample in `obs['sample_id']` (formerly `<sample_id>:<barcode>` for FASTQ results); STARsolo barcodes get the Cell Ranger GEM suffix `-1` and keep the STARsolo value in `obs['original_barcode']`, so both backends name a cell alike. Spatial spot/bin names stay `<sample_id>:<barcode>`.
- Rule: `fastq_workflow.import_cellranger_result` is removed; `load_samples({sample: run_dir}, platform='10x_chromium', matrix='filtered'|'raw')` reads the same run with the same names.
- Rule: a raw path of `remove_ambient_rna` may now also be a `.h5` or a run directory. (A `raw='auto'` lookup added in this batch was removed before release, see "Ambient RNA: raw droplets passed explicitly" below.)

### Sample merge takes the union of genes (2026-12-08, user request)

- Rule: `run_samples_integration` (and every mapping input through `sc_workflow._merge_samples`) merges samples as Seurat `merge` + `JoinLayers` in `r_scripts/run_seurat_integration.R`: the genes are the union over samples in the first sample's order followed by the genes new in each later sample, and a gene a sample lacks has zero counts in that sample's cells. Feature metadata (`var`) comes from the first sample holding each gene. Before, samples had to have identical `var_names` and a `ValueError` was raised; per-sample `min_cells` filtering in `load_samples` (default 3, as `CreateSeuratObject(min.cells = 3)`) made that fail on real data. Duplicated `var_names` within one sample still raise. R check: `tests/io/test_load_10x_samples.py::test_sample_merge_matches_seurat_merge` (gene order, cell names and counts equal).

## Ambient RNA: raw droplets passed explicitly (2026-12-09, user request)

- Rule: `remove_ambient_rna(data, raw)` takes the raw droplets as an explicit input, normally the `sctidy_dict` of `load_samples(find_sample_paths(..., matrix='raw'), platform='10x_chromium', matrix='raw')`, or a `{sample_id: path or object}` dict or a `{sample}` path template. The unreleased `raw='auto'` (raw matrix looked up from the import record) is removed without an alias; `'auto'` is now read as a path and raises `FileNotFoundError` (for several samples a `ValueError` naming `load_samples(..., matrix='raw')`). Reason (user): a hidden lookup adds understanding cost; the second load shows which droplets SoupX uses. `fastq_workflow` still records `raw_counts_path` as provenance.

## Path dicts chain into `load_samples` (2026-12-09, user request)

- Rule: `sctidy_dict.load_samples(*, platform, matrix='filtered', ...)` is the method form of `object_io.load_samples` with the same keywords and defaults, so `find_sample_paths(...)` and `run_omics_workflow_batch(...)['sample_paths']` chain: `st.find_sample_paths('data', platform=p).load_samples(platform=p)`. `platform` stays required in both calls; the path dict does not carry it (a stored platform would be lost by `pick_sub_dict` or a hand-made dict, and the platform is never inferred).

## `summarize_cell_retention` reads scDblFinder and merged objects (2026-12-09)

- Rule: the doublet stage is read from the `scdblfinder` audit as well as `scrublet` (with both, the one with a recorded `removal`; else a `multiple_doublet_audits` conflict). Before, only `scrublet` was read, so cells removed by `remove_doublets_scdblfinder` were left out of the counted universe and every cell was `not_scored`.
- Rule: a merged object (`uns['sctidy']['samples']` from `run_samples_integration`) is counted per sample: each sample's audits, with cell IDs renamed `<sample_id>_<barcode>` as the merge did (unchanged for one sample, which merges to a plain object), against the cells whose `obs[sample_column]` (default `sample_id`) is that sample. Before, the merged object's own `uns` was read and every cell was `unknown`/`not_scored`. A sample without a record gives a `sample_without_record` conflict and stays unknown; audits on the merged object itself are reported (`post_merge_audit_not_combined`), not combined.
- Rule: stage transitions are verified in any order (doublets before QC, as in the scTidy chain, or after). A present cell gets `qc_status='pass'` from a recorded `keep=True` when the obs flag columns of `flag_sc_qc` are absent (`run_qc_report` records keep per cell but writes no flags). A removed cell's sample comes from the audit's own sample column or from the column the step declared it grouped by (`qc_filter` `batch` with `config.batch_column`, doublet `library` with `config.library_column` equal to `sample_column`); otherwise it stays `unknown`.

## `remove_ambient_rna(method='soupx'|'decontx')`: vendored DecontX (2026-12-09, user request)

- Rule: `remove_ambient_rna` and `sctidy_dict.remove_ambient_rna` gain `method='soupx'` (default, unchanged results) or `'decontx'`, and `decontx_arguments=None` (`max_iter` 500, `delta` (10, 10), `estimate_delta` True, `convergence` 0.001: the decontX-python and R decontX defaults; the seed is `random_seed`). `raw` becomes `raw=None`: required for SoupX (a clear `ValueError` otherwise), optional for DecontX.
- Rule: DecontX is decontX-python 0.3.0 (MIT, commit 867e59d), vendored as `sctidy/_vendor/decontx` (model and numba kernels only; the upstream AnnData wrapper is replaced by the scTidy adapter). Changes: numba `cache=False`; no global `np.random.seed` (theta keeps `beta.rvs(random_state=seed)`, results unchanged); the unrounded native counts are also returned. Its upstream validation against R decontX 1.10.0 (hgmm 10k mixture) is cited, not repeated (user: cite the performance comparison it provides); scTidy asserts the upstream golden simulation result and the ground-truth recovery thresholds of the upstream tests.
- Rule: per sample, DecontX runs on the same clusters as SoupX (`cluster_column` or the quick clustering; labels 1..K in sorted order as upstream). With `raw`, every raw droplet that is not a cell forms the fixed ambient profile, as R decontX `background` (celda's `.checkBackground` removes the cell barcodes, no UMI window); then one cluster is allowed, as in R. `contamination`, `soup_range` and `estimate_arguments` raise with DecontX; `decontx_arguments` raises with SoupX.
- Rule: DecontX writes the per-cell estimate to `obs['ambient_contamination']` (dropped on `overwrite=True` with SoupX) besides `obs['ambient_removed_fraction']`; `round_to_int=True` rounds to the nearest integer (as upstream and R), `False` keeps fractional counts. The record's `method` is now the algorithm (`'soupx'`/`'decontx'`); SoupX keeps its former value in `correction='subtraction'`. QC percentages are recomputed from the corrected matrix with the `add_qc_metrics` patterns directly, so fractional counts work too (integer results unchanged).
- Rule: the Methods text states DecontX with its reference (Yang et al. 2020) and omits the SoupX-only settings; `method` is a key parameter of the step.

## One route argument: `route=` (2026-12-10, user request)

- Rule: the functions that run on both routes and follow the workflow profile take one argument, `route='seurat'|'scanpy'|None`, in place of `flavor=` (`normalize_log1p`, `select_highly_variable`, `scale_data`, `run_samples_integration`) and `method=` (`build_neighbors`, `find_clusters`, `find_all_markers`, `run_samples_clustering`), on the module functions and the `sctidy_object`/`sctidy_dict` methods. `None` follows the workflow, as before.
- Reason: `method=` names an algorithm choice elsewhere (`remove_ambient_rna(method='soupx')`, `preview_qc(method='mad')`) and `flavor=` collides with Scanpy's own `flavor` (Scanpy `flavor='seurat'` is the dispersion rule, scTidy's Seurat route is vst); the profile already calls the choice its route.
- Rule: no aliases: `flavor=`/`method=` on these functions raise `TypeError`. History rows, step records (`uns['sctidy'][...]`, the `sources` registry, `uns['sctidy']['workflows'][...]`) and the marker table `attrs` record `route`; history written before the rename is not translated.
- Unchanged: `batch_combine`, `cluster_method`, `leiden_method`, and every `method=` that selects an algorithm.

## Subclustering: whole object or subset, no `mode=` (2026-12-10, user approved)

- Rule: `find_subclusters` clusters the selected groups on the existing graph and returns the whole object (a copy by default, `inplace=True` writes in place). Selected cells get `<target>_<k>`; other cells keep their `groupby` label, as Seurat `FindSubCluster`. `route`, `cluster_method` and `leiden_method` follow the workflow profile like `find_clusters`; `graph_key` replaces `neighbors_key`; the seed default is 0 (FindSubCluster).
- Rule: `rerun_subclustering` reprocesses the subset and returns the subset only; labels go back with `transfer_cell_labels`. `hvg_flavor=` is renamed `hvg_route=` (superseded on 2026-12-17, below).
- Removed without alias: `run_subcluster_workflow(mode=...)` and its `sctidy_object` method. Two functions whose return shapes differ replace one entry whose return shape depended on `mode`.
- Reason: the R scripts return the whole object from the direct route and the subset from the rerun route; a direct subclustering that returns only the subset needs an extra step to bring the labels back.

## Seurat-route PCA and neighbours: faster and closer to R (2026-12-10, user approved)

- Rule: `run_pca` takes `route=` and follows the workflow profile. `route='seurat'` runs Scanpy `pp.pca(svd_solver='covariance_eigh')`, an exact eigendecomposition of the feature covariance matrix; `route='scanpy'` keeps `svd_solver='arpack'`. Both are exact; on 171,458 cells x 2,000 features `covariance_eigh` took 10.6 s against 97.6 s for arpack (one thread), with scores equal to a relative 3.5e-8. Seurat `RunPCA` itself uses irlba.
- Rule: `build_neighbors(route='seurat')` takes `nn_method='annoy'|'rann'` (Seurat `nn.method`), default `'annoy'`. `'annoy'` runs Annoy 1.17.3, the version RcppAnnoy bundles, built with RcppAnnoy's floating-point behaviour (no AVX path, no FMA contraction, no fast-math, single-threaded tree building; `sctidy._vendor.annoy_seurat`), 50 trees, `search.k = -1`, querying every cell by vector as Seurat `AnnoySearch`. On 171,458 cells (30 PCs, k = 20) its neighbour matrix equals Seurat 5.4.0 `FindNeighbors(nn.method = 'annoy')` row for row, in 39.8 s against 46.6 s in R and 104 s for the former exact search. `'rann'` keeps the exact search (Seurat `nn.method = 'rann'`).
- Consequence: under the `'sctidy'` and `'seurat_default'` profiles the SNN graph, and so the clusters, now equal Seurat's default `FindNeighbors` instead of its `'rann'` option; pass `nn_method='rann'` for the former graph. The Scrublet Annoy build is unchanged.

## One-step object plots (2026-12-10, user request)

- Rule: `sctidy_object.plot_umap`, `plot_dotplot`, `plot_sc_violin`, `plot_spatial` and `plot_cell_type_percentage` run the object's `prepare_*` and the module's `plot_*` in one call and return the figure (as `plot_clustree_overlay` already did). Their arguments are those of the `prepare_*` method followed by those of the `plot_*` function, written out (no `**plot_options`); a test pins the signature to both, so an argument added to either side has to be added to the method.
- Unchanged: the `prepare_*` functions and methods, `plot_*(prepared)` and `prepared.plot_*()`; use `prepare_*` when the plot data are needed.
- Rule (same day, user approved): the returned figure stays the figure (not a dict) and carries the data it was drawn from as `figure.prepared`, the `prepare_*` result as plot data (`figure.prepared.plot_*()` redraws it). plotnine copies a figure on `+`, so the attribute is kept by `fig + theme_bw()`; for that, `copy.deepcopy` of a `sctidy_plot_table` now keeps the plot table (as pickling already did), while `.copy()` still gives a plain `DataFrame`. Each `+` copies the prepared data once (about 6 ms for 300,000 cells).

## `annotate_cells_manual(unmapped='original')` by default (2026-12-14, user request)

- Rule: groups of `groupby` absent from `mapping` keep their own label in the output column, so a partial mapping (e.g. subtypes to main types) leaves the other groups unchanged. `'uncertain'` (write `uncertain_label`), `'na'` and `'error'` remain available; missing group labels stay NA. Applies to the function and the `sctidy_object` method.

## `run_metaneighbor` (2026-12-15, user request)

- Rule: tools that exist in Python are wrapped and, where the licence allows, vendored rather than re-implemented. `run_metaneighbor(data, *, study_column, label_column, source=None, features=None, fast_version=True, one_vs_best=False, symmetric_output=True, node_degree_normalization=True, top_hits_threshold=0.95, max_dense_bytes=4294967296)` adapts the vendored pyMN `MetaNeighborUS`/`topHits`/`variableGenes` and returns one dict.
- Names: upstream `study_col`/`ct_col` become `study_column`/`label_column`; `var_genes` becomes `features` (`None` = `variableGenes`, a boolean var column, or a list of IDs); `threshold` of `topHits` becomes `top_hits_threshold`; the other upstream names are kept. `save_uns` is not exposed: results are returned, never written to the input.
- Defaults: `fast_version=True` (upstream `False`) because the exact network is quadratic in cells and `one_vs_best` needs the fast version. `source=None` resolves to the registered counts, the matrix upstream's protocol passes to `variableGenes`; AUROCs do not depend on per-cell monotone normalization. `max_dense_bytes` uses the common 4 GiB default.

## `train_celltypist` / `run_celltypist` (2026-12-16, user request)

- Rule: CellTypist exists in Python (MIT), so it is vendored (`sctidy/_vendor/celltypist`, 1.7.1) and wrapped, not re-implemented. Training and prediction are two functions because a model is a reusable object (it can be written with `model.write` and applied to many queries); `run_celltypist` mirrors `run_singler` (`return_type`, `key_added`, `overwrite`, `inplace`, obs/obsm/uns outputs).
- Names: upstream `X`/`labels`/`genes` become `reference`/`label_column`/`source` (+ `features` for a gene subset); `p_thres` becomes `p_threshold`; `over_clustering` becomes `groupby` (an obs column; `None` runs upstream's over-clustering); `filename`, `transpose_input`, `gene_file`, `cell_file`, `use_GPU`, `date`, `url`, `source`, `version` and `**kwargs` are not exposed. Other upstream names (`C`, `solver`, `max_iter`, `use_SGD`, `alpha`, `mini_batch`, `batch_number`, `batch_size`, `epochs`, `balance_cell_type`, `feature_selection`, `top_genes`, `with_mean`, `check_expression`, `mode`, `majority_voting`, `min_prop`, `n_jobs`, `details`) are kept with upstream defaults.
- Defaults: `random_state=0` (upstream unseeded) so training is reproducible; the global NumPy RNG used by upstream mini-batch sampling is seeded and restored. `check_expression=True` checks every cell rather than the first. `max_dense_bytes=4294967296` bounds the densified reference that `with_mean=True` creates. Prediction raises outside [0, 9.22] and warns when cells are not CP10k over the given genes.

## SCT anchor transfer: `normalization_method='SCT'`, `sct_key` (2026-12-16, user request)

- Rule: Azimuth (R only, GPL-3) is a wrapper whose mapping core is Seurat `FindTransferAnchors(normalization.method = "SCT", k.filter = NA)` + `TransferData`, so it is ported into the existing anchor-transfer functions instead of adding a separate Azimuth entry point. `find_transfer_anchors` and `run_seurat_label_transfer` gain `normalization_method='SCT'` (pcaproject only) and `sct_key='sct'` (the reference `run_sctransform` record, named like its `key_added`). Azimuth's supervised PCA, Annoy reference index and app are not ported (MappingScore and the UMAP projection were added on 2026-12-17, see below).
- `reference_source` changes from required to `None` because the SCT reference is read from its SCT record; LogNormalize still raises without it. With SCT, `expression_scale='counts'` declares that `query_source` holds raw UMI counts, and `k_filter` must be `None` in `find_transfer_anchors` (Seurat forces `k.filter=NA`); `run_seurat_label_transfer` does not use its `k_filter=200` default with SCT.

## `consensus_labels` (2026-12-17, user request)

- Rule: one generic function rather than a fixed "CellTypist + Seurat" rule: any number of prediction columns and any label tree, so the same call serves two or more methods and any annotation depth. It reads `obs` columns written by `run_singler`, `run_celltypist`, `run_seurat_label_transfer` or any other source and follows their output conventions (`return_type`, `key_added`, `overwrite`, `inplace`, record under `uns['sctidy']['annotation']`).
- Names: `columns` (prediction columns), `hierarchy` (mapping label -> ancestors root first, or a level DataFrame coarse to fine), `min_agree` (`None` = all non-missing predictions), `abstain` (labels that count as no prediction, e.g. `'Unassigned'`). Statuses: `agree`, `majority`, `ancestor`, `conflict`, `none`.
- Defaults: `min_agree=None` (unanimity with fallback to the common ancestor), because on the fetal-kidney leave-one-dataset-out benchmark this raised hierarchy-consistent labels from 0.71 (CellTypist alone) to 0.81 (CellTypist + Seurat LogNormalize). Labels missing from the hierarchy raise instead of being dropped silently.

## `mapping_score`, `map_query`; `run_seurat_label_transfer(mapping_score=, umap_key=)` (2026-12-17, user request)

- Rule: Seurat's own functions are mirrored, not Azimuth's wrapper: `mapping_score` = `MappingScore`, `map_query` = `MapQuery` (IntegrateEmbeddings + ProjectUMAP). Both read a pcaproject anchor set from `find_transfer_anchors`; rpca/cca raise NotImplementedError as Seurat has no pcaproject(.l2) there. `mapping_score` returns one `Series`; `map_query` returns a dict (`embedding`, `umap` with a reference, `provenance`).
- Names: Seurat names with `.` replaced and ScTidy's existing terms: `kanchors` -> `k_weight` (it is FindWeights' k, as `k_weight` in TransferData), `ndim` -> `n_dims`, `ksmooth` -> `k_smooth`, `ksnn` -> `k_snn`, `snn.prune` -> `snn_prune`, `subtract.first.nn` -> `subtract_first_nn`; ProjectUMAP `k.param` -> `n_neighbors`, `annoy.metric` -> `metric`; `umap_key` names the reference obsm, `random_seed` as in `run_seurat_umap`.
- Defaults: Seurat's, except `n_dims=None` (all anchor dims) because Seurat's `ndim=50` errors when the anchor set has fewer dims (scTidy's default `n_pcs` is 30). `run_seurat_label_transfer` gains `mapping_score=False` and `umap_key=None`, so existing calls are unchanged; the obsm keys are fixed (`X_ref_pca`, `X_ref_umap`, Seurat `ref.pca`/`ref.umap`) and need `overwrite=True` to replace.
- Exactness: mapping scores and the corrected embedding equal Seurat 6.0.1 with exact neighbours; the UMAP projection follows ProjectUMAP/umap_transform in umap-learn and is documented as not reproducing uwot coordinates.

## Spatial functions: `source=None` and `coordinate_key='spatial'` (2026-12-17, user request)

- Rule: the spatial functions use the same resolver as the other `source=None` functions (`sctidy.core._sources.resolve_source`, entry of 2026-12-14). Raw counts: `run_rctd` / `run_rctd_list` (`reference_source`, `spatial_source`; `run_rctd_list` resolves each slice from its own registry) and the six `sctransform_*` kernels in `sctidy.spatial.sct`. Natural-log1p values: `spatial_autocorrelation`, `find_spatially_variable_features`, `build_banksy_matrix` and gene features of `prepare_spatial` (and `sctidy_object.plot_spatial`). This replaces "spatial functions kept explicit" in that entry. Explicit sources are used as before, with the same results.
- Why log1p for Moran I and the mark variogram although Seurat's `FindSpatiallyVariableFeatures` reads `scale.data`: both statistics are invariant to shifting a feature and multiplying it by a positive constant, so per-feature scaled values without clipping or regression give the same values (checked: Moran I max difference 3.3e-16 with identical permutation p-values, mark variogram 4.4e-16 with identical ranks). scTidy registers no scaled kind, and Seurat's `scale.max=10` clipping is the only difference. BANKSY expects normalised expression; `SpatialFeaturePlot` plots `data`.
- Rule: `coordinate_key` defaults to `'spatial'` (where `read_visium`, `read_visium_hd`, `read_stereoseq` and scanpy store coordinates) in `build_spatial_neighbors`, `find_spatially_variable_features`, `build_banksy_matrix`, `build_niche_assay`, `run_rctd` and `run_rctd_list`; `prepare_spatial` uses `obsm['spatial']` when neither `coordinate_key` nor `coordinate_columns` is given. Units, libraries and graph keys stay explicit.

## `run_singler(de_method='wilcox')` (2026-12-17, user request)

- Rule: the existing `de_method` parameter accepts `'wilcox'`, ported from SingleR 2.16.0 `.get_genes_by_de` and the scran_markers/scran_blocks/topicks headers that scrapper 1.8.0 `scoreMarkers` calls, verified bit for bit against R. No new parameter; `de_n=None` means SingleR's wilcox default of 10. The record `method` becomes `singler_2.16.0_wilcox_v1` and `de_method` records the choice. `de_method='t'` (Cohen's d) stays unported.

## `rerun_subclustering` reuses the sample workflow (2026-12-17, user request)

- Rule: `rerun_subclustering` takes the selected cells as a new object without the parent's processing results (normalised and scaled layers, HVG columns, PCA, Harmony, UMAP and other embeddings except `spatial`, graphs, registered cluster columns other than `groupby`, and their records) and runs `run_samples_integration` and then `run_samples_clustering` on `X_pca_harmony`. Routes, clustering method, Leiden backend, HVG route, regression and UMAP follow the workflow profile, as in those functions; Harmony runs across `batch_column` when the selection has more than one batch. Results use the standard names (`X_pca`, `X_pca_harmony`, `X_umap`, unprefixed label columns), so `rerun_umap` and the plots work on the child.
- Parameters take the names and defaults of the two functions (`source`, `route`, `batch_column`, `variable_feature_count`, `regress_variables`, `dims=30`, `resolutions` or the `resolution_*` grid, `cluster_method`, `leiden_method`, `cluster_prefix`, `umap_min_dist`, `n_neighbors`, `spread`, ...). Removed without alias: `counts_source`, `n_top_genes`, `n_comps`, `output_prefix`, `target_sum`, `scale`, `allow_dense`, `integration_method`, `harmony_n_clusters`, `min_dist`, `hvg_route`. `batch_column=None` uses the parent's integration batch column, else `'sample_id'`; `source=None` uses the parent's integration counts source.
- Rule: the function moves from `sctidy.clustering.subcluster` to `sctidy.workflows.samples_workflow` (no alias): it calls the sample workflow, and `clustering` may not import the higher `workflows` level (docs/MODULE_LAYERS.md). `sctidy_object.rerun_subclustering` is unchanged.
- Reason: the previous chain recomputed into `subcluster_*` slots while the child kept the parent's `X_umap`, so plots showed the parent layout; integration was off and the HVG route was fixed to `'scanpy'` whatever the workflow. A subset reanalysis should match the parent's processing.

## `sctidy_object.update_h5ad` (2026-12-14, user request)

- Rule: `update_h5ad(filename, *, check_matrices=True)` rewrites only `obs`, `var` and `uns` of an existing h5ad file and returns `None`. It first checks, read-only, that the file holds the same cells and genes in the same order and the same `X`, `layers`, `obsm`, `varm`, `obsp`, `varp` and `raw` (keys, shapes and streamed checksums; shapes only with `check_matrices=False`); any difference raises `ValueError` listing it, and unwritable metadata raises `TypeError` as in `write_h5ad`, both before anything is written. A new file is then written in the same directory (other elements copied with HDF5 object copy, stored chunks not decompressed; metadata written with the file's compression; file mode kept) and replaces the old one, so the file does not grow with repeated updates. Chosen over rewriting the three groups inside the file, which grew it by their size on every call because HDF5 does not reuse freed space across sessions. Explicit save only; `sctidy_dict` has no counterpart.

## Species recorded on the object (2026-12-17, user request)

- Rule: `set_species(data, 'human'|'mouse')` (function and `sctidy_object`/`sctidy_dict` methods) records the species in `uns['sctidy']['species']`; `get_species` reads it. `load_samples(species=None)` records it on every sample from `species=` or the Ensembl gene IDs and raises when neither gives it; `read_sc_object(species=None)` records it when known, `split_by_ident` on every sample it returns. Subsetting and saving keep it; `run_samples_integration` carries it to the merged object, and samples with different species, or some with and some without a record, raise.
- Resolution for functions taking an object: explicit `species=` → record → Ensembl prefixes (`ENSG`/`ENSMUSG`, also in `gene_ids`, `gene_id`, `original_id`) → error naming `set_species`. It runs only when a species-dependent step runs (for example `run_samples_integration` needs it only to compute `pct_mt`, for the default cell-cycle lists or for `exclude_sex_genes=True`).
- Removed: the `DEFAULT_SPECIES` human default and the mouse-like warning heuristic; `mitochondrial_pattern=` of `run_samples_integration` and `rerun_subclustering` (raises `TypeError` naming `set_species`; the pattern follows the species: `^MT-` or `^mt-`); string values of `exclude_sex_genes` (bool only). `run_samples_integration` records `species` in its configuration.
- Cell cycle: mouse objects get `CC_GENES_2019_MOUSE`, the 43 S and 54 G2/M genes of `CC_GENES_2019` mapped through MGI one-to-one mouse–human orthologs (`HOM_MouseHumanSequence.rpt`; no gene dropped), frozen in `sctidy/pp/_cell_cycle_mouse_data.py` by `scripts/build_mouse_cell_cycle_genes.py` with the report's date and SHA-256.
- Why: a silent human default gave empty mitochondrial fractions and cell-cycle scores on mouse data unless every call repeated the species or a pattern; one record removes the repetition and the error.

## Parameter defaults aligned (2026-12-17, user request)

- Rule: `filter_qc`, `filter_qc_mad`, `flag_sc_qc`, `preview_qc`, `plot_qc_metrics` and `plot_qc_overview` (and the `sctidy_object` methods `filter_qc`, `flag_sc_qc`, `preview_qc`, `plot_qc_overview`) default to `batch_column='sample_id'`; `None` still means one pooled batch. A missing column raises "the obs column 'sample_id' is missing; pass batch_column=None for one batch or the obs column that labels samples" (also in `preview_qc_mad` and `run_qc_report`). Why: `preview_qc_mad` and `run_qc_report` already defaulted to `'sample_id'`, so default calls showed per-sample thresholds but `filter_qc` and `flag_sc_qc` applied pooled ones. Internal calls keep their behaviour: `split_by_ident` filters each split sample with `batch_column=None` and the per-sample overviews of `run_qc_report` pass `batch_column=None` (one sample each). With `method='fixed'` the bounds do not depend on the batch; only the per-batch summary does.
- Rule: `run_qc_list` keeps `batch_column=None`. Why: it filters each sample of the mapping separately, so the bounds are already per sample.
- Rule: `run_infercnv` and `score_ithgex` default to `source=None`, the one source registered as `kind='log1p_normalized'` (`'layer:lognorm'` after `normalize_log1p`). Why: infercnvpy expects log-normalised expression, while `X` holds raw counts as loaded, so the old default `'X'` read counts unless the user changed `X`. Explicit sources are unchanged; neither function records its source.
- Rule: `remove_doublets_scdblfinder` (function and `sctidy_dict` method): `source=None` is passed to `run_scdblfinder`, which takes the registered counts of each object; `library_column` is required. Why: `run_scrublet` and `run_scdblfinder` require `library_column` because a sample is not assumed to be one capture library, and the shortcut should not assume it either; `source` follows the same resolver as the scoring function. For a mapping each object must hold the given column.
- Rule: `infer_cellchat_native(source=None)` uses `selection['provenance']['source']`, resolved before anything reads the matrix; an explicit source that differs still raises. Why: the source had to repeat the one recorded in the selection.
- Rule: `aggregate_pseudobulk`, `run_pseudobulk_de` and `run_pseudobulk_design_de` default to `source=None`, the registered raw-counts source; `aggregate_pseudobulk` registers its output `X` as `kind='counts'` in `uns['sctidy']['sources']`. `run_trajectory_de` defaults to `counts_source=None` (registered counts) and `data_source=None` (registered log1p source). Why: the same resolver as the other counts/log1p functions; the pseudobulk registration lets the DE functions find the summed counts without repeating `source='X'`. The resolved source is recorded where it was before (`attrs['source']` of the DE tables, `uns['sctidy']['pseudobulk']['source']`).

## Grouping defaults read the active identity (2026-12-17, user request)

- Rule: grouping parameters of functions that group the cells of one object by identity default to `None`, which takes the active identity `uns['sctidy']['defaults']['idents']` (`core/_idents.resolve_groupby`). An explicit column is used as given and validated as before. `None` raises when no active identity is recorded, or when the recorded column is not in `obs`; the message names the parameter and says to pass it or call `set_idents` (`find_clusters` and `run_samples_clustering` set it). The resolved column is what the function records in its provenance.
- Changed (`groupby` unless noted; the `sctidy_object` methods of the same name follow): `find_all_markers`, `find_conserved_markers`, `score_markers`, `summarize_marker_consistency`, `find_all_cluster_markers`, `find_subclusters`, `rerun_subclustering`, `select_cellchat_resource`, `infer_cellchat_communication`, `run_cellphonedb_statistical`, `get_expressed_genes`, `run_nichenet`, `generate_info_tables`, `map_annotations`, `annotate_cells_manual`, `summarize_celltype_qc` (`cell_type_column`), `prepare_dotplot` (`cell_type_column`; also the `plot_dotplot` method), `prepare_sc_violin` (also the `plot_sc_violin` method), `summarize_expression`, `build_niche_assay`, `annotate_milo_nhoods`, `summarize_composition`, `aggregate_pseudobulk`, `run_sample_differential_abundance`, `summarize_celltype_state_expression` (`cell_type_column`), `downsample_cells`, `build_trajectory_input`, `prepare_trajectory_input`, `run_paga`, `run_slingshot`, `prepare_pyscenic_auc` (`cell_type_column`; reads the `data` argument), `run_monocle2_trajectory` and `run_monocle3_trajectory` (`cell_type_column`, formerly `'celltype'`). Sample, batch and library columns (`sample_column` of `summarize_composition`, `aggregate_pseudobulk`, `summarize_celltype_qc`, ...) stay required.
- Rule: `infer_cellchat_native(groupby=None)` uses `selection['provenance']['groupby']`, like `source=None`; an explicit value that differs still raises. Why: the selection fixes the grouping.
- Rule: `set_idents(data, column, *, levels=None, ordered=None, inplace=False)` and `get_idents(data)` are functions in `sctidy.workflows.samples_workflow` (AnnData or `sctidy_object`); the `sctidy_object.set_idents` method forwards to the function and `sctidy_object.get_idents` is new. `get_idents` returns the column name, or `None` when nothing is recorded or the column is gone; the `idents` property still returns the labels. The free `find_clusters` now makes its last column the active identity (as the method did), so `find_clusters` on AnnData and on `sctidy_object` give the same record; the input object is not changed unless `inplace=True`.
- Not changed, `None` already has a meaning: `prepare_umap` / `prepare_spatial` (`cell_type_column` or `features`, exactly one), `estimate_maturity` (all cells one type), `run_scdblfinder` / `remove_doublets_scdblfinder` (random-pair simulation), `correct_ambient_counts` (no per-cluster aggregation), `remove_ambient_rna` (clusters each sample), `calculate_gene_score_correlation` / `quick_cor_test` (one group), `run_singler` (per-cell annotation) and `run_celltypist` (upstream over-clustering).
- Not changed, positional: `annotate_clusters(data, cluster_column, ...)`, `plot_expression_violin`, `prepare_pyscenic_auc_by_group`.
- Not changed, table input (no object to read the identity from): `analyze_pyscenic_conditions`, `select_pyscenic_elastic_net`, `analyze_pyscenic_pseudotime_by_sample`, `summarize_pyscenic_pseudotime`, `analyze_pyscenic_pseudotime_by_cell`, `summarize_pyscenic_auc`, `analyze_pyscenic_modules` (AUC and metadata tables), `run_monocle2_differential_gene_test`, `compare_monocle2_groups`, `select_monocle2_ordering_genes`, `fit_monocle2_trajectory`, `compare_monocle2_smooth_groups` (count/metadata tables), `prepare_cell_type_percentage` (metadata table), `prepare_bulk_violin`, `score_ucell_bulk`, `run_bulk_limma_expression`, `compare_gsva_groups`, `run_pseudobulk_de`, `build_pseudobulk_design`, `run_pseudobulk_design_de` (bulk or sample-level groups), `run_overrepresentation_analysis` (marker table). The pseudotime-composition functions (`select_pseudotime_composition_bins`, `compare_pseudotime_composition_bin_sensitivity`, `apply_pseudotime_composition_bins`) also accept a metadata DataFrame, so they keep `groupby` required for one rule across inputs.
- Not changed, the grouping is not the cell identity: `score_cnv`, `score_ithgex`, `score_ithcna` (CNV clusters or samples), `generate_sample_object` (sample column), `auto_estimate_ambient_contamination` (clusters for SoupX, like the other ambient functions), `run_metaneighbor`, `evaluate_reference_mapping` and the reference `label_column` of `run_singler`, `train_celltypist`, `predict_cell_labels`, `fit_reference_mapping`, `run_rctd`, `run_rctd_list` (labels of a reference or of each study, not the active identity of the query).
- Why: Seurat functions default `group.by`/`ident` to `Idents(object)`; scTidy records the same active identity, but every grouping function still required the column, so the most common argument was repeated on every call.

## Remaining sources, expression scale and table species (2026-12-17, user request)

- Rule: `source=None` (and the named source parameters below) goes through `resolve_source`, like batch 1: the explicit value is used as given; `None` takes the registered source of the kind the method expects, the object default (`set_default_source`) chooses among several candidates, and none raises.
- Changed, log1p (`kind='log1p_normalized'`): `get_expressed_genes`, `generate_info_tables` (NicheNet), `select_cellchat_resource`, `run_singler` `reference_source` (resolved on the reference object; also the `sctidy_object` method), `fit_reference_mapping`, `map_query_labels`, `evaluate_reference_mapping`, `sketch_data`, `sketch_data_by_group` (read only for `'LeverageScore'`, so `'Uniform'` resolves nothing), `quick_cor_test`, `project_cell_embeddings` (`query_source` on the query, `reference_source` on the reference) and `prepare_sample_object`.
- Changed, counts (`kind='counts'`): `build_trajectory_input`, `prepare_trajectory_input`, `run_monocle2_trajectory`, `preprocess_monocle3_cds`, `run_monocle3_trajectory`, `aggregate_monocle3_gene_expression` (and the `sctidy_object` methods of the same name), `run_monocle3_graph_test` (default `expression_transform='log10'`; with `'identity'` the values are tested as given, so `None` raises and asks for an explicit source), and the called-cell ambient functions `estimate_ambient_contamination`, `auto_estimate_ambient_contamination` and `correct_ambient_counts` (resolved on `cells`).
- Kept explicit, scaled input: `run_pca`, the diffusion map, heatmaps and `run_pls`. Linear summaries: `summarize_expression`, `summarize_state_expression`, `summarize_celltype_state_expression` (declared `expression_scale='linear_nonnegative'`). Raw droplets: `estimate_ambient_profile`, `call_droplet_cells`. Velocity layers (`run_velocity`, CellRank `'layer:Ms'`), `get_expression` and `feature_cv` (any scale the user chooses).
- Kept, several scales by design: `fit_monocle3_models` (gaussian/binomial families take non-count responses) and `trajectory_sample_statistics` (`response_scale` and a table mode).
- Kept, `source` is not a matrix: `calculate_monocle2_abcs`, `calculate_monocle2_ilrs`, `prepare_monocle2_pseudotime_heatmap`, `prepare_monocle2_branched_heatmap` (a result object or table).
- Rule: `expression_scale=None` in `fit_reference_mapping`, `map_query_labels` and `evaluate_reference_mapping` is read from the registered kind of the resolved source: `log1p_normalized` gives `'log_normalized'`. A source registered as raw counts raises (these functions accept no counts scale and do not normalize; the message points to `normalize_log1p`), and an unregistered source or another kind raises and asks for `expression_scale='log_normalized'`. An explicit value is checked as before.
- Removed: `expression_scale` of `find_transfer_anchors` (function and `sctidy_object` method) and `run_seurat_label_transfer`. Why: it could only be `'LogNormalize'` with `normalization_method='LogNormalize'` and `'counts'` with `'SCT'`, so it carried no information beyond `normalization_method`; it is derived internally and still recorded in the anchor-set provenance. Passing it raises `TypeError`.
- Rule: marker and DE tables computed from an object set `attrs['species']` from `uns['sctidy']['species']` (`core/_species.tag_table_species`); nothing is set and nothing raises when the object records none. Tagged: `find_all_markers`, `find_conserved_markers`, `score_markers` (each table), `summarize_marker_consistency` (`detail`, `summary`), `find_all_cluster_markers` (every table, tagged after the merge/groupby steps that drop `attrs`), `run_pseudobulk_de`, `run_pseudobulk_design_de`, `run_trajectory_de`. `aggregate_pseudobulk` copies the species to the pseudobulk object so its DE tables carry it.
- Rule: table consumers resolve `species=None` from `table.attrs['species']` (`core/_species.table_species`): explicit → attrs → error (or `None` where another fallback follows). An explicit species that contradicts the attrs raises, as `resolve_species` does for an object record. Changed: `run_overrepresentation_analysis` (its result records the species in `attrs['species']`), `add_enrichment_gene_symbols`, and the DataFrame path of `convert_gene_ids_to_symbol` (attrs before the Ensembl prefixes).
- Not changed: `annotate_pyscenic_regulons_go_kegg` (regulon tables come from pySCENIC files; no scTidy producer sets the attrs), `plot_preranked_gsea_gene` (the ranking it reads carries no attrs), `convert_gene_ids` / `map_gene_ids` / `sex_genes` (ID lists, not tables).
- Why: the source registry already says which matrix holds counts or log1p values, and the object records the species; requiring both again on every call repeated what the object already knows. `attrs` are kept by `copy`, column selection and `iloc`, so the tag survives the usual filtering of a marker table before ORA.

## Spatial, bulk and violin defaults follow the records (2026-12-17, user request)

- Rule: the spatial library column is recorded on the object, `uns['sctidy']['spatial']['library_column']` (`core/_library.py`). Writers: `read_visium`, `read_visium_hd`, `read_stereoseq` (and `read_sc_object`/`load_samples` through them) record `'library_id'`, the column they write. Propagation: subsetting and saving keep `uns`; `run_samples_integration` (`_merge_samples`) records the column on the merged object when every sample records the same one (the libraries are already made unique); `split_by_sample` (`keep_metadata_columns`) and `split_by_ident` drop the record from a child whose `obs` no longer holds the column; `subtract_cells_from_samples(rebuild_from_counts=True)` keeps it when the column is kept. Single-cell objects record none.
- Rule: `library_column=None` goes through `resolve_library_column(data, value, *, caller)`: an explicit column is used as given; `None` takes the recorded column when it is in `obs`; otherwise it raises, names the parameter and says to pass it. Changed: `build_spatial_neighbors` (also the `sctidy_object` method), `spatial_autocorrelation`, `summarize_spatial_neighborhoods`, `spatial_neighborhood_enrichment`, `find_spatially_variable_features`, `run_rctd`, `run_rctd_list` (resolved per slice). The resolved column is what the result records (`uns[key_added]`, `attrs['analysis']`, `fit['library_column']`).
- Not changed, `None` already has a meaning: the `sctransform_*` kernels of `spatial/sct.py` (`library_column` stays required; an explicit `None` fits one pooled library), `build_niche_assay` (`None` pools neighbours across libraries), `prepare_spatial` (`None` registers no image). Not changed, a choice rather than a record: `library` of `find_spatially_variable_features` and `run_rctd`. Not changed, capture libraries of single-cell data: `library_column` of `run_scrublet`, `run_scdblfinder`, `remove_doublets_scdblfinder`, `call_droplet_cells` (required by design).
- Rule: `annotation_column=None` in `summarize_spatial_neighborhoods` and `spatial_neighborhood_enrichment` takes the active identity (`resolve_groupby(name='annotation_column')`), as in the grouping batch. Not changed in `sctidy/spatial`: `prepare_spatial` `cell_type_column` (`None` selects the feature mode; exactly one of `cell_type_column`/`features`), `split_by`/`facet_column` (optional splits), `exchangeability_strata` (optional), `build_niche_assay` `groupby` (already the active identity), `run_rctd`/`run_rctd_list` `cell_type_column` (labels of the reference, not the active identity), `compare_spatial_neighborhoods` (table input).
- Rule: `plot_expression_violin` routes a bulk object (`uns['sctidy']['data_type'] == 'bulk'`) to the bulk (sample-level) branch: `obs` is the sample metadata and `obs_names` the sample IDs; `source=None` takes the source registered with the `value_type` (`'layer:counts'` for counts, else `'X'`); `sample_metadata`, `gene_column`, `sample_column`, `row_names` and `sample_names` must stay `None`. `prepare_sc_violin`, `compare_sc_violin_groups` and `plot_sc_violin` reject bulk objects with a message that points to `plot_expression_violin` / `prepare_bulk_violin`. `prepare_bulk_violin` stays table-only (its R defaults `'groups_'`/`'sample_id'` kept). Why: a bulk object passed to the cell branch was treated as cells.
- Rule: `log_transform` of `plot_expression_violin` defaults to `None`. Bulk tables: `None` is `True` (R default, unchanged). Bulk objects: inferred from the registered `value_type` of the source: `counts`, `tpm`, `fpkm` → `True` (y title `log2(<value type> + 1)`); `log_expression` → `False` (an explicit `True` raises); `protein` (stored both as linear intensities and as log values) or an unregistered source raises and asks for an explicit value. Cells: ignored, as in R. `None` default rather than `True` with `None` meaning infer: one spelling for "use what the input says", and a table keeps the R behaviour. `gene_column` and `sample_column` also default to `None` (R's `0` and `'sample_id'` for tables) so they can be rejected for objects.
- Rule: `groupby` of `plot_expression_violin` (still positional-or-keyword) defaults to `None`: cells take the active identity (`resolve_groupby`); bulk objects and bulk tables have no active identity and raise asking for `groupby`. This replaces the earlier "Not changed, positional" note for `plot_expression_violin`. Why: R's default `'groups_'` is a column name that scTidy objects do not have.
- Rule: `run_bulk_limma`, `run_bulk_limma_expression`, `run_bulk_limma_design` and `run_bulk_deseq2` tag every `df` table with the species recorded on a bulk object input (`tag_table_species`); DataFrame input is not tagged. `set_species` works on bulk objects (no single-cell check), and `aggregate_pseudobulk` already copies the species, so ORA and `convert_gene_ids_to_symbol` read the species from bulk DE tables as from marker tables.

## Synonym parameters unified (2026-12-17, user request)

Rule: parameters that name the same quantity with the same unit and meaning take one name. No aliases are kept.

Renamed:
- `memory_budget_mb` (MiB) and `max_working_bytes` -> `max_memory_bytes` (integer bytes): `score_emt_signed_z`, `score_emt_ks`, `expression_preflight`, `run_pyscenic_grn`, `run_pyscenic_aucell`, `run_pyscenic_cistarget`, `infer_cellchat_communication`, `infer_cellchat_native`, `select_cellchat_resource`, `run_cellphonedb_statistical`, `compare_score_conditions`, `run_mfuzz`, `spatial_neighborhood_enrichment`. MiB defaults became bytes (`512` -> `512 * 1024 ** 2`); `None` keeps its meaning. Every budget overflow now raises `MemoryError`; `ddrtree`, `prepare_monocle2` and the monocle2 trajectory functions raised `ValueError` before. CellPhoneDB provenance: `estimated_dense_mb` -> `estimated_dense_bytes`, `memory_budget_mb` -> `max_memory_bytes`, `memory_unit` `'bytes'`; `run_mfuzz` diagnostics `memory_budget_mb` -> `max_memory_bytes`.
- `variable_feature_count` (`run_samples_integration`, `rerun_subclustering`), `n_variable_features` (`remove_ambient_rna`) and `variable_features_n` (`run_sctransform`) -> `n_top_genes`, the name of `select_highly_variable`, which the first two call directly. In `run_sctransform`, `None` still selects by `variable_features_rv_th`. The `remove_ambient_rna` record key follows (`n_variable_features` -> `n_top_genes`).
- `regress_variables` (`run_samples_integration`, `rerun_subclustering`) -> `vars_to_regress`, the name of the `scale_data` argument it is passed to and the record key already written. The workflow behaviour is unchanged: `None` takes the route default (`pct_mt` on the Seurat route) and missing columns warn and are dropped (`missing_regress_variables` in the record).
- `tolerance` (`fit_monocle3_simpleppt`, `learn_monocle3_graph`) -> `tol`, as in `ddrtree` and the other solvers. The output value `stop_reason='tolerance'` is unchanged.
- `pseudo_expression` (`prepare_monocle2`, `prepare_monocle2_expression`, `fit_monocle2_trajectory`, `run_monocle2_trajectory`) -> `pseudocount`, the constant added to the (size-factor scaled) expression; record key renamed too.
- `epochs` (`train_celltypist`) -> `n_epochs`, as in `run_slingshot`, `run_seurat_umap` and the UMAP functions.
- `alpha` (`plot_embedding`, `plot_feature`) -> `point_alpha`, as in `plot_spatial` and `plot_umap`.
- Values: `on_error='raise'` (`run_omics_workflow_batch`) -> `'error'`, the value every other policy uses for "stop with an exception". `unmapped='original'` (`annotate_cells_manual`) -> `'keep'`, as in `map_annotations(unmapped='keep')`, `transfer_cell_labels(unmatched='keep')` and `recode(unmatched='keep')`.

Kept different:
- `max_dense_bytes`: a cap on one dense conversion, not a working-memory budget. FASTQ `*_gb` resource parameters: aligner/sorter resource requests in GiB passed to external tools.
- `plot_maturity(n_top_genes)`: number of genes to plot, a display count; it already has the target name and is a different concept from HVG selection, recorded here only so it is not merged by search.
- Record keys `n_variable_features` (realised HVG count in the `run_samples_integration` record) and `variable_features_n` (Seurat `variable.features.n` in the `run_sctransform` record, mirroring R like `ncells`).
- Other `alpha` parameters (significance level, elastic-net mixing, SGD regularisation, FastICA, ggplot layer arguments) and other `tolerance` uses (private kernels, vendored RCTD `fit`).
- `annotate_clusters(unmatched_value='original')`: the value mirrors R `annotate_clusters.R` (`unmatched_value = "original"`), and any other string is a literal replacement label, so `'keep'` would collide with a user label. `get_expression(order='original')`: stored axis order, a different concept.
- Colour arguments: `cmap` (matplotlib colormap), `palette` (category mapping), `colors` (ggplot gradient stops) and `expression_range` / `limits` (value clipping vs heatmap break limits) are different inputs; no exact synonyms.
- `key_added`: values follow each backend's storage convention (`X_` prefix for `obsm` embeddings, none for layers/uns); not a parameter-name synonym.

## Artifact defaults read object records (2026-12-18, user request)

- Rule: a parameter that names an artifact the object produced (an embedding, a neighbour graph, a pseudotime column) reads a record when left `None` (`core/_artifacts.py`). An explicit value is used as given and validated as before. `None` raises when nothing is recorded or the recorded target no longer exists; the message names the parameter, the record and how to set it.
- Rule, default reduction: `uns['sctidy']['defaults']['reduction']` holds a user-facing reduction name (`'pca'`, `'pca_harmony'`, ...). Writers: `run_pca` records its name only when no reduction or `'pca'` is recorded, so re-running PCA does not replace an integrated embedding; `run_harmony`, `run_fastmnn`, `run_seurat_integration` and `run_samples_integration` (both the Harmony path and the single-batch copy into `X_pca_harmony`) record their integrated embedding. A key without one unique user-facing name drops the record, so `None` raises instead of falling back to an older embedding. There is no `set_default_reduction`; the writers set it. Changed: `build_neighbors(reduction=None)` (function and `sctidy_object` method). `validate(strict=True)` now accepts a default reduction that resolves to one `obsm` key, not only a name in `uns['sctidy']['reductions']`; `sctidy_object.embedding()` already read the record.
- Rule, neighbour graph: `neighbors_key=None` takes the one graph built by `build_neighbors(route='scanpy')` (`uns[<key>]` with `sctidy_kind` `'neighbors'` and both `obsp` graphs present), and raises when the object holds none or several. It is read from the graphs themselves, not from a stored name, so it cannot go stale. Seurat SNN graphs are not considered. Changed: `run_scanpy_umap`, `run_paga`, `run_dpt`, `build_milo_nhoods` (and the `sctidy_object` methods).
- Rule, pseudotime column: `uns['sctidy']['defaults']['pseudotime']`. Writers: `run_dpt` (`<key_added>_pseudotime`), `run_slingshot` (`<key_added>_unified_pseudotime`), `order_monocle3_cells` on an object and therefore `run_monocle3_trajectory` (`monocle3_pseudotime`; with `add_pseudotime=False` the column is dropped and the earlier record restored), `add_monocle2_trajectory_to_anndata` (`<key_added>_pseudotime`). The last writer wins, as for the active identity. Changed: `select_pseudotime_composition_bins`, `compare_pseudotime_composition_bin_sensitivity`, `apply_pseudotime_composition_bins` and `trajectory_sample_statistics` for AnnData/`sctidy_object` input (the trio's methods follow). A metadata DataFrame has no record: `None` raises there and the column must be passed. The resolved column is what the results record.
- Rule, records follow the data: `split_by_sample` (`keep_metadata_columns`) and `split_by_ident` drop a pseudotime record whose column is not kept (next to the library-column record); the obs verbs (`select`, `separate`, `unite`, `join`, `mutate`) drop a record whose column they remove, and `rename` moves it with the column; `rerun_subclustering`'s fresh child drops the parent's embeddings and with them the reduction record. Subsetting keeps columns and embeddings, so the records stay valid; the `run_samples_integration` merge rebuilds `uns['sctidy']` without per-sample defaults.
- Rule: `plot_embedding` and `plot_feature` default to `reduction='umap'`, a plain default (not a record).
- Kept explicit: `run_slingshot` `reduction`. Slingshot is designed for low-dimensional embeddings and every cluster needs more cells than embedding dimensions; the recorded default is PCA or an integrated PCA-like embedding with 30–50 columns, so reading it would change the input space and often fail. The choice of embedding (usually UMAP) stays with the user.
- Kept explicit: `find_sm_nn` `reduction` (Seurat `FindsmNN` port). It finds landmark neighbours in the embedding of the sample-density pipeline, whose own caller passes the PLS embedding; the default reduction of the object is a different embedding.
- Not changed, `None` already has a meaning: `build_milo_nhoods(reduction=None)` uses the reduction the neighbour graph was built on (`params['use_rep']`). Not changed, result-table columns: the `'Pseudotime'` defaults of the Monocle 2 table functions name a column of their own result tables, not an object record.
- Not implemented: global `n_jobs` / memory settings. Thread and memory limits stay per-call arguments (`n_jobs`, `max_dense_bytes`, ...); a process-wide setting would change results and resource use far from the call that relies on it.
- Why: the object already knows which embedding it was integrated on, which graph it holds and which pseudotime it computed; requiring them on every call repeated that knowledge and let a stale or mistyped key slip in.

## UMAP feature source auto-detection (2026-12-19, user request)

- Rule: `prepare_umap` and `plot_umap` (`sctidy.plotting.embedding_plotting` and the `sctidy_object` methods) keep `source=None` as "resolve the source from the data": the registered natural-log1p source is resolved by `resolve_source`; a feature on its feature axis is a gene, else a numeric non-boolean real `obs` column resolves to `'obs'`. `resolve_feature_source` in `core/_sources.py` holds the rule. Explicit `source` is returned unchanged and applies to every feature panel; with `source=None` each panel resolves independently.
- Rule, conflicts: a name both on the resolved expression feature axis and as a numeric non-boolean real `obs` column uses the expression source and warns (categorical, boolean or complex `obs` columns do not warn); pass `source='obs'` to plot the metadata column. A duplicate `obs` column name does not prevent the gene lookup; it raises when obs is needed. When several expression sources are registered without a usable default, the ambiguity error is raised if the feature is on a candidate feature axis (the candidates the error names), so a same-named `obs` column is not chosen silently; a feature on no candidate axis may resolve to a numeric `obs` column. With no expression source registered, a feature in `var_names` or `raw.var_names` raises the missing-source error instead of falling back to a same-named `obs` column.
- Rule, errors: `_require_numeric_obs` gives one message for an explicit `source='obs'` and an auto-detected obs column (`obs feature ... must be numeric non-boolean real (got dtype)`); a string or categorical column adds a hint to pass `cell_type_column`, a boolean or complex column does not (neither is accepted as categorical labels). Complex `obs` columns are rejected; no real/imag/abs conversion is provided. An unknown feature raises.
- The resolved source is stored as `'source'` in the continuous prepared result; the docstrings and `docs/FUNCTIONS.md` (generated sections via `scripts/docstring_sync.py`) describe the same rule.

## First object parameter (2026-12-23, user approved)

Public functions use `data` for the first object parameter, including functions that accept only AnnData. See each function's documentation for accepted types. The 34 listed definitions comprise 33 public functions and the local `add` helper in `core/history.py`, which is not a public API. Private modules and other private functions are unchanged.

`adata=` is not a runtime alias. Defaults, algorithms, random streams, history keys, return types and result structures are unchanged.

## Selection complements (2026-12-23, user approved)

`get_expression` and `prepare_velocity_input` invert `obs_ids` and `feature_ids`;
`run_trajectory_de` inverts `cells` and `features`. `fetch_data`, `feature_cv`,
`summarize_state_expression` and `summarize_celltype_state_expression` invert only
`feature_ids`; `trajectory_sample_statistics` inverts `features` (including table columns).
All eight functions and their methods add keyword-only `invert=False`. As in `subset`,
`True` complements each supplied axis independently in source order before budgets,
alignment or filtering. Omitted axes stay whole; empty selections exclude nothing and
repeated exclusions count once. Unknown IDs remain errors. No supplied selection or
an empty complement raises `ValueError`.

## Current parameters per module (AST)

Each row is one function. Parameters are listed in source order. `/` is the positional-only separator and a bare `*` is the keyword-only separator; `*args` / `**kwargs` keep their prefixes. Separators are not parameters and have no status. Functions without parameters are recorded as "no parameters". This table records full parameter names without expanding defaults or annotations, and does not change the original signatures.

### `core/_api_utils.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_api_utils.reduction_names` | `adata` [K] |
| `_api_utils.resolve_reduction` | `adata` [K], `reduction` [K], `*`, `param` [K] |
| `_api_utils.data_type_of` | `data` [K] |
| `_api_utils.require_single_cell` | `data` [K], `function` [K] |
| `_api_utils.single_cell_only` | `function` [K] |
| `_api_utils.accepts_sctidy_object` | `function` [K] |
| `_api_utils.nonempty_strings` | `values` [K], `name` [K], `*`, `unique` [K] |

### `communication/_cellchat_native.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_cellchat_native.import_cellchat_db` | `*`, `species` [K], `metadata` [K], `tables` [K], `directory` [K] |
| `_cellchat_native.select_cellchat_resource` | `data` [K], `*`, `database` [K], `source` [B], `groupby` [U], `species` [K], `min_pct` [K], `log_fc_cutoff` [K], `p_value_cutoff` [K], `only_pos` [K], `variable_both` [K], `do_fast` [K], `design` [K], `max_memory_bytes` [B] |

### `communication/_cellphonedb_native.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_cellphonedb_native.extract_dataframes_from_db` | `cpdb_file_path` [K] |
| `_cellphonedb_native.get_interactions_genes_complex` | `cpdb_file_path` [K] |
| `_cellphonedb_native.counts_preprocessor` | `counts` [K], `meta` [K] |
| `_cellphonedb_native.get_involved_complex_composition_from_protein` | `proteins` [K], `complex_compositions` [K] |
| `_cellphonedb_native.map_complex_to_protein_row_ids` | `complex_composition` [K], `counts` [K] |
| `_cellphonedb_native.get_significant_means` | `real_mean_analysis` [K], `result_percent` [K], `min_significant_mean` [K] |
| `_cellphonedb_native.shuffle_meta` | `meta` [K] |
| `_cellphonedb_native.build_clusters` | `meta` [K], `counts` [K], `complex_to_protein_row_ids` [K], `skip_percent` [K] |
| `_cellphonedb_native.filter_counts_by_interactions` | `counts` [K], `interactions` [K] |
| `_cellphonedb_native.filter_empty_cluster_counts` | `counts` [K] |
| `_cellphonedb_native.get_cluster_combinations` | `cluster_names` [K] |
| `_cellphonedb_native.build_result_matrix` | `interactions` [K], `cluster_combinations` [K], `separator` [K] |
| `_cellphonedb_native.mean_analysis` | `interactions` [K], `clusters` [K], `cluster_combinations` [K], `separator` [K] |
| `_cellphonedb_native.percent_analysis` | `clusters` [K], `threshold` [K], `interactions` [K], `cluster_combinations` [K], `separator` [K] |
| `_cellphonedb_native.shuffled_greater_than_real` | `shuffled_mean_analysis` [K], `real_mean_analysis` [K] |
| `_cellphonedb_native.shuffled_analysis` | `iterations` [K], `meta` [K], `counts` [K], `interactions` [K], `cluster_combinations` [K], `complex_to_protein_ids` [K], `real_mean_analysis` [K], `threads` [U], `separator` [K] |
| `_cellphonedb_native.build_percent_result` | `real_mean_analysis` [K], `real_percents_analysis` [K], `statistical_mean_analysis` [K], `interactions` [K], `cluster_combinations` [K], `base_result` [K], `separator` [K] |
| `_cellphonedb_native.interacting_pair_build` | `interactions` [K] |
| `_cellphonedb_native.build_significant_means` | `real_mean_analysis` [K], `result_percent` [K], `min_significant_mean` [K] |
| `_cellphonedb_native.filter_interactions_by_counts` | `interactions` [K], `counts` [K], `complex_composition` [K] |
| `_cellphonedb_native.get_involved_complex_from_counts` | `counts` [K], `complex_composition` [K] |
| `_cellphonedb_native.prefilters` | `interactions` [K], `counts` [K], `complexes` [K], `complex_compositions` [K] |
| `_cellphonedb_native.add_multidata_and_means_to_counts` | `counts` [K], `genes` [U], `counts_data` [K] |
| `_cellphonedb_native.deconvolute_interaction_component` | `interactions` [K], `suffix` [K], `counts_data` [K] |
| `_cellphonedb_native.deconvolute_complex_interaction_component` | `complex_compositions` [K], `genes_filtered` [K], `interactions` [K], `suffix` [K], `counts_data` [K] |
| `_cellphonedb_native.deconvoluted_complex_result_build` | `clusters_means` [K], `clusters_percents` [K], `interactions` [K], `complex_compositions` [K], `counts` [K], `genes` [U], `counts_data` [K] |
| `_cellphonedb_native.build_results` | `interactions` [K], `interactions_original` [K], `counts_relations` [K], `real_mean_analysis` [K], `result_percent` [K], `clusters_means` [K], `clusters_percents` [K], `complex_compositions` [K], `counts` [K], `genes` [U], `result_precision` [K], `pvalue` [K], `counts_data` [K], `separator` [K] |
| `_cellphonedb_native.call` | `*`, `cpdb_file_path` [K], `meta` [K], `counts` [K], `counts_data` [K], `iterations` [K], `threshold` [K], `threads` [U], `debug_seed` [K], `result_precision` [K], `pvalue` [K], `separator` [K] |

### `regulon/_ctxcore_native.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_ctxcore_native.derive_rank_cutoff` | `auc_threshold` [K], `total_genes` [K], `rank_threshold` [K] |
| `_ctxcore_native.rcc2d` | `rankings` [K], `weights` [K], `rank_threshold` [K] |
| `_ctxcore_native.recovery` | `rnk` [K], `total_genes` [K], `weights` [K], `rank_threshold` [K], `auc_threshold` [K], `no_auc` [K] |
| `_ctxcore_native.weighted_auc1d` | `ranking` [K], `weights` [K], `rank_cutoff` [K], `max_auc` [K] |
| `_ctxcore_native.auc2d` | `rankings` [K], `weights` [K], `rank_cutoff` [K], `max_auc` [K] |
| `_ctxcore_native.aucs` | `rnk` [K], `total_genes` [K], `weights` [K], `auc_threshold` [K] |
| `_ctxcore_native.leading_edge` | `rcc` [K], `avg2stdrcc` [K], `ranking` [K], `genes` [U], `weights` [K] |
| `_ctxcore_native.is_feather_v1_or_v2` | `path` [B] |
| `_ctxcore_native.get_ct_db_type_from_ct_db_filename` | `path` [B] |

### `pp/_destiny_diffmap.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_destiny_diffmap.find_dm_k` | `n` [K], `min_k` [K], `small` [K], `big` [K] |
| `_destiny_diffmap.n_local_columns` | `k` [K] |
| `_destiny_diffmap.knn_graph` | `x` [K], `metric` [K], `k` [K] |
| `_destiny_diffmap.diffusion_map` | `x` [K], `*`, `metric` [K], `distance` [K], `n_eigs` [K], `random_state` [U] |

### `stats/_fgsea_core.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_fgsea_core.mt_new` | `seed` [U] |
| `_fgsea_core.mt_next` | `st` [K] |
| `_fgsea_core.combination` | `a` [K], `b` [K], `k` [K], `st` [K], `kind` [K] |
| `_fgsea_core.gsea_stat_cumulative` | `stats` [K], `selected` [K], `score_type` [K] |
| `_fgsea_core.gsea_stat_cumulative_batch` | `stats` [K], `scores` [K], `sizes` [K], `iterations` [K], `seed` [U], `score_type` [K] |
| `_fgsea_core.es_ruler_extend` | `ranks` [K], `sample_size` [K], `k` [K], `es` [K], `seed` [U], `eps` [K], `kind` [K], `moves_scale` [K] |
| `_fgsea_core.es_ruler_pvalue` | `ruler` [K], `es` [K], `sign` [K] |
| `_fgsea_core.fgsea_multilevel_cpp` | `enrichment_scores` [K], `ranks` [K], `pathway_size` [K], `sample_size` [K], `seed` [U], `eps` [K], `sign` [K] |
| `_fgsea_core.enrichit_signed_es` | `ranks` [K], `sample` [K] |
| `_fgsea_core.enrichit_gsea_multilevel_cpp` | `ranks` [K], `gene_sets` [K], `sample_size` [K], `seed` [U], `eps` [K], `n_perm_simple` [K], `score_type` [K] |

### `_r/gam_cs.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_gam_cs.fit_cs` | `x` [K], `y` [K], `*`, `k` [K], `weights` [K] |
| `_gam_cs.fma` | `x` [K], `y` [K], `z` [K] |
| `_gam_cs.short_dot` | `x` [K], `y` [K] |
| `_gam_cs.eigen` | `a` [K] |
| `_gam_cs.short_symv` | `alpha` [K], `a` [K], `x` [K], `lower` [K] |
| `_gam_cs.daxpy` | `x` [K], `y` [K], `a` [K] |
| `_gam_cs.dsyr2` | `alpha` [K], `x` [K], `y` [K], `a` [K], `lower` [K] |
| `_gam_cs.reduction` | `a` [K], `*`, `block_size` [K] |

### `_gam_joint.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_gam_joint.fit_gam_cs` | `x` [K], `y` [K], `*`, `k` [K], `weights` [K], `terms` [K] |

### `_gam_poisson.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_gam_poisson.fit_poisson_cs` | `x` [K], `y` [K], `k` [K], `lam` [K], `*`, `weights` [K] |

### `_gam_poisson_weights.py`

No top-level public (non-underscore) functions.

### `_kernels/glmgampoi_122.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_glmgampoi_122.r_df_log` | `x` [K], `m` [K], `n` [K] |
| `_glmgampoi_122.nmmin` | `fn` [K], `start` [K], `maxit` [K], `abstol` [K], `reltol` [K], `alpha` [K], `beta` [K], `gamma` [K] |
| `_glmgampoi_122.linpack_qr` | `a` [K] |
| `_glmgampoi_122.linpack_qty` | `qr` [K], `qraux` [K], `y` [K], `k` [K] |
| `_glmgampoi_122.linpack_qy` | `qr` [K], `qraux` [K], `y` [K], `k` [K] |
| `_glmgampoi_122.contrast_rotation` | `contrast` [K] |
| `_glmgampoi_122.ns_basis` | `x` [K], `knots` [K] |
| `_glmgampoi_122.lm_fit_coef` | `design` [K], `y` [K] |
| `_glmgampoi_122.weighted_median` | `x` [K], `w` [K], `interpolate` [K] |
| `_glmgampoi_122.loc_median_fit` | `x` [K], `y` [K], `npoints` [K] |
| `_glmgampoi_122.variance_prior` | `s2` [K], `df` [K], `covariate` [K], `abundance_trend` [K] |
| `_glmgampoi_122.overdispersion_shrinkage` | `disp_est` [K], `gene_means` [K], `df` [K], `ql_disp_trend` [K], `npoints` [K] |
| `_glmgampoi_122.overdispersion_mle` | `Y` [K], `Mu` [K], `X` [K] |
| `_glmgampoi_122.gp_deviance_sum` | `y` [K], `mu` [K], `theta` [K] |
| `_glmgampoi_122.lte_n_equal_rows` | `X` [K], `n` [K], `tol` [K] |
| `_glmgampoi_122.get_row_groups` | `X` [K], `tol` [K] |
| `_glmgampoi_122.estimate_betas_roughly` | `Y` [K], `X` [K], `ridge` [K] |
| `_glmgampoi_122.fisher_scoring` | `Y` [K], `X` [K], `thetas` [K], `beta_init` [K], `ridge` [K], `tol` [K], `max_rel_mu_change` [K], `max_iter` [K] |
| `_glmgampoi_122.fit_one_group` | `Y` [K], `thetas` [K], `beta_start` [K], `tol` [K], `max_iter` [K] |
| `_glmgampoi_122.fit_groupwise` | `Y` [K], `X` [K], `thetas` [K], `groups` [K], `beta_mat_init` [K] |
| `_glmgampoi_122.glm_gp` | `Y` [K], `X` [K] |
| `_glmgampoi_122.test_de_contrast` | `fit` [K], `Y` [K], `coef_index` [K], `max_lfc` [K] |
| `_glmgampoi_122.p_adjust_bh` | `p` [K] |

### `_r/glmnet_binomial.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_glmnet_binomial.fit_glmnet_binomial` | `x` [K], `y` [K], `w` [K], `alpha` [K], `nlam` [K], `lambda_user` [K], `flmin` [K], `thresh` [K], `intr` [K], `isd` [K], `max_passes` [K], `cl_lower` [K], `cl_upper` [K], `penalty_factor` [K] |
| `_glmnet_binomial.cv_glmnet_binomial` | `x` [K], `y` [K], `w` [K], `foldid` [K], `nfolds` [K], `seed` [U], `prob_min` [K], `**kwargs` [K] |

### `_r/glmnet_irls.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_glmnet_irls.binomial_null_deviance` | `y` [K], `w` [K], `intercept` [K], `pmin` [K] |
| `_glmnet_irls.binomial_deviance` | `y` [K], `w` [K], `prob` [K], `pmin` [K] |
| `_glmnet_irls.irls_wls_binomial` | `x` [K], `y` [K], `w` [K], `alpha` [K], `lam` [K], `penalty` [K], `cl_lower` [K], `cl_upper` [K], `intr` [K], `thresh` [K], `max_irls` [K], `max_cd` [K], `exmx` [K], `pmin` [K], `beta_init` [K], `intercept_init` [K] |

### `regulon/_grn_native.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_grn_native.to_tf_matrix` | `expression_matrix` [K], `gene_names` [K], `tf_names` [K] |
| `_grn_native.clean` | `tf_matrix` [K], `tf_matrix_gene_names` [K], `target_gene_name` [K] |
| `_grn_native.fit_model` | `regressor_type` [K], `regressor_kwargs` [K], `tf_matrix` [K], `target_gene_expression` [K], `early_stop_window_length` [K], `seed` [U] |
| `_grn_native.to_feature_importances` | `regressor_type` [K], `regressor_kwargs` [K], `trained_regressor` [K] |
| `_grn_native.infer_partial_network` | `regressor_type` [K], `regressor_kwargs` [K], `tf_matrix` [K], `tf_matrix_gene_names` [K], `target_gene_name` [K], `target_gene_expression` [K], `early_stop_window_length` [K], `seed` [U], `max_retries` [K] |
| `_grn_native.infer_network` | `expression_matrix` [K], `gene_names` [K], `tf_names` [K], `*`, `method` [K], `seed` [U], `n_jobs` [U] |

### `_utils/icu_han_order.py`

No top-level public (non-underscore) functions.

### `_r/kernel_pls.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_kernel_pls.kernel_pls` | `x` [K], `y` [K], `ncomp` [K] |
| `_kernel_pls.pls_r2_rmsep` | `y` [K], `fitted` [K] |

### `core/_mgi_homology.py`

No top-level public (non-underscore) functions.

### `trajectory/_monocle3_core.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_monocle3_core.search_nn_matrix` | `data` [K], `query` [K], `k` [K], `nn_control` [K] |
| `_monocle3_core.pnorm_over_mat` | `num` [K], `var` [K] |

### `trajectory/_monocle3_mnn.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_monocle3_mnn.reduced_mnn` | `x` [R], `batch` [K], `*`, `k` [K], `ndist` [K], `batch_order` [K] |

### `stats/_ora_data.py`

No top-level public (non-underscore) functions.

### `stats/_ora_go.py`

No top-level public (non-underscore) functions.

### `stats/_ora_stats.py`

No top-level public (non-underscore) functions.

### `plotting/_plotnine_compat.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_plotnine_compat.stacked_plots` | `plots` [K] |
| `_plotnine_compat.free_facet_wrap` | `*args` [K], `**kwargs` [K] |
| `_plotnine_compat.free_facet_grid` | `*args` [K], `**kwargs` [K] |

### `regulon/_pyscenic_native.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_pyscenic_native.empty_enrichment` | no parameters |
| `_pyscenic_native.create_rankings` | `ex_mtx` [K], `seed` [U] |
| `_pyscenic_native.aucell` | `exp_mtx` [K], `signatures` [K], `auc_threshold` [K], `noweights` [K], `normalize` [K], `seed` [U] |
| `_pyscenic_native.load_motif_annotations` | `fname` [K], `motif_similarity_fdr` [K], `orthologous_identity_threshold` [K] |
| `_pyscenic_native.masked_rho` | `x` [K], `y` [K], `mask` [K] |
| `_pyscenic_native.masked_rho4pairs` | `mtx` [K], `col_idx_pairs` [K], `mask` [K] |
| `_pyscenic_native.add_correlation` | `adjacencies` [K], `ex_mtx` [K], `rho_threshold` [K], `mask_dropouts` [K] |
| `_pyscenic_native.modules4thr` | `adjacencies` [K], `threshold` [K], `context` [K], `pattern` [K] |
| `_pyscenic_native.modules4top_targets` | `adjacencies` [K], `n` [K], `context` [K] |
| `_pyscenic_native.modules4top_factors` | `adjacencies` [K], `n` [K], `context` [K] |
| `_pyscenic_native.modules_from_adjacencies` | `adjacencies` [K], `ex_mtx` [K], `thresholds` [K], `top_n_targets` [K], `top_n_regulators` [K], `min_genes` [K], `keep_only_activating` [K], `rho_threshold` [K], `rho_mask_dropouts` [K] |
| `_pyscenic_native.module2df` | `db` [K], `module` [K], `motif_annotations` [K], `*`, `rank_threshold` [K], `auc_threshold` [K], `nes_threshold` [K], `weighted_recovery` [K], `filter_for_annotation` [K] |
| `_pyscenic_native.prune2df` | `dbs` [K], `modules` [K], `motif_annotations` [K], `*`, `rank_threshold` [K], `auc_threshold` [K], `nes_threshold` [K], `weighted_recovery` [K], `filter_for_annotation` [K] |
| `_pyscenic_native.df2regulons` | `df` [K] |

### `_r/qvalue.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_qvalue.r_seq` | `from_` [K], `to` [K], `by` [K] |
| `_qvalue.pi0est` | `p` [K], `lambda_` [K], `pi0_method` [K], `smooth_df` [K] |
| `_qvalue.qvalue` | `p` [K], `lambda_` [K], `pi0_method` [K] |
| `_qvalue.calculate_qvalue` | `p` [K] |

### `_r/hclust.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_r_hclust.r_dist` | `x` [K], `method` [K], `p` [K], `allow_na` [K] |
| `_r_hclust.r_hclust` | `distance` [K], `method` [K] |
| `_r_hclust.r_cutree` | `merge` [K], `k` [K] |

### `_r/random.py`

No top-level public (non-underscore) functions.

### `_r/stats.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_r_stats.r_sum` | `values` [K] |
| `_r_stats.r_mean` | `values` [K] |
| `_r_stats.r_quantile7` | `values` [K], `probs` [K] |
| `_r_stats.p_adjust` | `p` [K], `method` [K], `n` [K] |
| `_r_stats.p_adjust_bh` | `p` [K], `n` [K] |
| `_r_stats.r_wilcox_test_p` | `x` [K], `y` [K], `exact` [K], `correct` [K] |

### `io/_rds_reader.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_rds_reader.read_rds` | `path` [B] |
| `_rds_reader.real_is_na` | `values` [K] |
| `_rds_reader.column_to_numpy` | `obj` [K] |
| `_rds_reader.to_pandas` | `obj` [K] |

### `regulon/_memory.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_regulon_memory.dense_bytes` | `shape` [K], `itemsize` [K] |
| `_regulon_memory.expression_preflight` | `expression` [K], `stage` [K], `max_memory_bytes` [B], `*`, `edges` [K], `regulons` [K], `mask_dropouts` [K] |

### `plotting/_rplot_scales.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_rplot_scales.r_rescale` | `x` [K], `to` [K], `_from` [K] |
| `_rplot_scales.scale_color_r_gradientn` | `colors` [K], `**kwargs` [K] |
| `_rplot_scales.r_hue_pal` | `n` [K] |
| `_rplot_scales.r_hcl_colors` | `n` [K], `palette` [K] |
| `_rplot_scales.r_color_ramp_palette` | `colors` [K], `n` [K] |
| `_rplot_scales.icu_numeric_sort` | `labels` [K] |
| `_rplot_scales.r_hcl_pal_colors` | `n` [K], `palette` [K], `rev` [K] |
| `_rplot_scales.r_gradient_n_pal` | `colors` [K], `values` [K] |
| `_rplot_scales.scale_fill_r_gradientn` | `colors` [K], `values` [K], `**kwargs` [K] |
| `_rplot_scales.r_col2hex` | `value` [K] |
| `_rplot_scales.r_seq_length_out` | `start` [K], `stop` [K], `n` [K] |
| `_rplot_scales.r_hue_pal_cl` | `n` [K], `c` [K], `l` [K] |
| `_rplot_scales.r_alpha` | `colours` [K], `alpha` [K] |

### `qc/_scdblfinder.py`

No top-level public (non-underscore) functions.

### `qc/_scdblfinder_cluster.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_scdblfinder_cluster.trim_pools` | `x` [K], `clusters` [K] |
| `_scdblfinder_cluster.draw_pairs` | `pools` [K], `n` [K], `rng` [U] |
| `_scdblfinder_cluster.create_pairs` | `x` [K], `parents` [K], `clusters` [K], `rng` [U], `*`, `adjust` [K], `half` [K], `resamp` [K], `fixed_draws` [K] |
| `_scdblfinder_cluster.metacells` | `x` [K], `pools` [K], `rng` [U], `number` [K], `cap` [K], `*`, `fixed_members` [K] |
| `_scdblfinder_cluster.simulate` | `x` [K], `n` [K], `rng` [U], `clusters` [K], `*`, `fixed_members` [K] |
| `_scdblfinder_cluster.origin_exclusions` | `scores` [K], `nreal` [K], `clusters` [K], `origins` [K] |
| `_scdblfinder_cluster.infer_origins` | `indices` [K], `distances` [K], `known` [K] |
| `_scdblfinder_cluster.difficulty` | `values` [K], `nreal` [K], `origins` [K], `*`, `postfit` [K], `active` [K] |
| `_scdblfinder_cluster.expected_fn` | `artificial_ids` [K], `clusters` [K] |

### `annotation/_scran_markers.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_scran_markers.group_stats_and_auc` | `indptr` [K], `indices` [K], `data` [K], `codes` [K], `ncells` [K], `left` [K], `right` [K] |

### `stats/_scslide_core.py`

No top-level public (non-underscore) functions.

### `_kernels/sct_glmgampoi_design.py`

No top-level public (non-underscore) functions.

### `_kernels/sct_glmgampoi_model.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_sct_glmgampoi_model.fit_glmgampoi` | `counts` [K], `design` [K], `*`, `offset` [K], `size_factors` [K], `overdispersion` [K], `overdispersion_shrinkage` [K], `do_cox_reid_adjustment` [K], `gene_ids` [K], `cell_ids` [K], `mean_max_iter` [K], `dispersion_max_iter` [K] |

### `_kernels/sct_glmgampoi_pipeline.py`

No top-level public (non-underscore) functions.

### `_kernels/sct_glmgampoi_shrinkage.py`

No top-level public (non-underscore) functions.

### `_kernels/sct_kernels.py`

No top-level public (non-underscore) functions.

### `_kernels/sct_sampling.py`

No top-level public (non-underscore) functions.

### `_kernels/seurat_louvain.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_seurat_louvain.java_random_state` | `seed` [U] |
| `_seurat_louvain.compute_snn` | `nn_index` [K], `prune` [K] |
| `_seurat_louvain.snn_network` | `snn` [K], `modularity_function` [K] |
| `_seurat_louvain.run_modularity_clustering` | `snn` [K], `*`, `resolution` [K], `algorithm` [K], `modularity_function` [K], `n_start` [K], `n_iter` [K], `random_seed` [U] |
| `_seurat_louvain.group_singletons` | `ids` [K], `snn` [K], `*`, `group_singletons` [K] |

### `_r/smooth_spline.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_smooth_spline.smooth_spline_df` | `x` [K], `y` [K], `df` [K] |
| `_smooth_spline.predict_fitted` | `spline` [K], `x` [K] |

### `core/_species.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `_species.check_species` | `species` [K], `*`, `param` [K] |
| `_species.species_info` | `species` [K] |
| `_species.kegg_code` | `species` [K] |
| `_species.species_from_code` | `code` [K] |
| `_species.feature_names` | `data` [K] |
| `_species.resolve_species` | `species` [K], `data` [K], `*`, `caller` [K], `required` [K], `accepts_species` [K] |
| `_species.require_species` | `species` [K], `ids` [K], `*`, `caller` [K] |
| `_species.samples_species` | `samples` [K], `*`, `caller` [K] |
| `_species.ensembl_species` | `data` [K], `*`, `caller` [K] |
| `_species.qc_patterns` | `species` [K] |
| `_species.mitochondrial_pattern` | `species` [K] |
| `_species.recorded_species` | `data` [K] |
| `_species.record_species` | `data` [K], `species` [K] |

### `stats/bulk_limma.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `bulk_limma.as_expression_matrix` | `expression_data` [K], `gene_column` [K], `log_transform` [K] |
| `bulk_limma.run_bulk_limma` | `counts` [K], `samples` [U], `comparisons` [K], `*`, `condition` [K], `biological_unit` [K], `tmm_reference_sample` [K], `filter_method` [K], `min_cpm` [K], `min_samples` [K], `min_count` [K], `min_total_count` [K], `large_n` [K], `min_prop` [K], `trim_lfc` [K], `trim_sum` [K], `tmm_method` [K], `log2_fc_cutoff` [K], `p_value_cutoff` [K], `p_value_column` [K], `label_log2_fc_up` [K], `label_log2_fc_down` [K] |
| `bulk_limma.run_bulk_limma_expression` | `expression_data` [K], `sample_metadata` [U], `comparisons` [K], `*`, `gene_column` [K], `sample_column` [K], `groupby` [R], `log_transform` [K], `log2_fc_cutoff` [K], `p_value_cutoff` [K], `p_value_column` [K], `label_log2_fc_up` [K], `label_log2_fc_down` [K] |
| `bulk_limma.run_bulk_limma_design` | `expression_data` [K], `design` [K], `contrasts` [K], `*`, `log_transform` [K], `log2_fc_cutoff` [K], `p_value_cutoff` [K], `p_value_column` [K], `label_log2_fc_up` [K], `label_log2_fc_down` [K] |

### `trajectory/cellrank_analysis.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `cellrank_analysis.run_cellrank_transition` | `data` [K], `*`, `expression_source` [B], `velocity_source` [K], `neighbors_key` [K], `backward` [K], `n_jobs` [U], `random_seed` [U], `transition_key` [K], `overwrite` [B], `inplace` [B] |
| `cellrank_analysis.run_cellrank_fate` | `data` [K], `*`, `terminal_states` [K], `transition_key` [K], `n_jobs` [U], `overwrite` [B], `inplace` [B] |
| `cellrank_analysis.plot_cellrank_result` | `data` [K] |

### `trajectory/ddrtree.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `ddrtree.ddrtree` | `x` [K], `*`, `dimensions` [K], `n_centers` [R], `max_iter` [K], `sigma` [K], `lambda_value` [R], `gamma` [K], `tol` [K], `random_seed` [U], `initial_centers` [K], `max_memory_bytes` [B] |

### `stats/differential_expression.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `differential_expression.run_pseudobulk_de` | `data` [R], `*`, `source` [B], `group` [K], `condition` [K], `biological_unit` [K], `reference` [K], `contrast` [K], `design_mode` [K], `sample_column` [R], `groupby` [R], `categorical_covariates` [K], `numeric_covariates` [K], `min_count` [K], `min_samples` [K], `alpha` [K], `max_values` [K], `method` [K], `robust` [K], `leave_one_out` [K] |

### `pp/dimensionality.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `dimensionality.run_pca` | `data` [R], `*`, `source` [B], `route` [K], `n_comps` [U], `mask_var` [K], `key_added` [K], `random_seed` [R], `overwrite` [B], `inplace` [B] |
| `dimensionality.build_neighbors` | `data` [R], `*`, `route` [K], `reduction` [R], `dims` [K], `n_neighbors` [K], `key_added` [K], `prune_snn` [K], `nn_method` [K], `random_seed` [R], `overwrite` [B], `inplace` [B] |
| `dimensionality.run_scanpy_umap` | `data` [R], `*`, `neighbors_key` [K], `key_added` [K], `min_dist` [K], `spread` [K], `n_components` [U], `random_seed` [R], `overwrite` [B], `inplace` [B] |
| `dimensionality.find_clusters` | `data` [R], `*`, `route` [K], `cluster_method` [K], `graph_key` [K], `resolutions` [K], `random_seed` [R], `cluster_prefix` [K], `modularity_function` [K], `n_start` [K], `n_iter` [K], `group_singletons` [K], `leiden_method` [K] (added 2026-12-10), `overwrite` [B], `inplace` [B] |
| `dimensionality.run_diffusion_map` | `data` [R], `*`, `source` [B], `mask_var` [K], `n_comps` [U], `metric` [K], `distance_matrix` [K], `weight_by_var` [K], `key_added` [K], `random_seed` [R], `overwrite` [B], `inplace` [B] |

### `pp/emt_scoring.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `emt_scoring.score_emt_signed_z` | `expression` [K], `signature` [K], `*`, `expression_scale` [B], `max_memory_bytes` [B] |
| `emt_scoring.score_emt_ks` | `expression` [K], `signature` [K], `*`, `observation_unit` [K], `expression_scale` [B], `ks_method` [K], `max_memory_bytes` [B] |

### `plotting/expression_violin.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `expression_violin.prepare_bulk_violin` | `expression_data` [K], `sample_metadata` [U], `features` [U], `comparisons` [K], `*`, `gene_column` [K], `sample_column` [K], `groupby` [R], `log_transform` [K], `feature_aliases` [K], `point_size` [K], `plot_n_columns` [K], `p_value_label_offset` [K], `random_seed` [U], `color_values` [K], `row_names` [K], `sample_names` [K], `group_order` [K], `facet_column` [K], `facet_n_columns` [K] |
| `expression_violin.plot_bulk_violin` | `prepared` [K] |
| `expression_violin.prepare_sc_violin` | `data` [R], `*`, `source` [B], `features` [U], `groupby` [R], `group_order` [K], `facet_column` [K] |
| `expression_violin.compare_sc_violin_groups` | `table` [K], `*`, `comparisons` [K] |
| `expression_violin.plot_sc_violin` | `table` [K], `*`, `stats` [K], `point_size` [K], `plot_n_columns` [K], `p_value_label_offset` [K], `random_seed` [U], `color_values` [K], `facet_n_columns` [K], `title` [K], `axis_labels` [K], `legend_position` [K], `figsize` [K], `show` [K], `save` [K], `dpi` [K] |
| `expression_violin.plot_expression_violin` | `data` [R], `features` [U], `groupby` [R], `comparisons` [K], `*`, `sample_metadata` [U], `source` [B], `group_order` [K], `plot_n_columns` [K], `point_size` [K], `p_value_label_offset` [K], `random_seed` [U], `color_values` [K], `gene_column` [K], `sample_column` [K], `log_transform` [K], `feature_aliases` [K], `row_names` [K], `sample_names` [K], `facet_column` [K], `facet_n_columns` [K] |

### `fastq/resources.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `fastq_resources.resolve_fastq_resources` | `*`, `memory_gb` [B], `total_memory_gb` [K], `n_jobs` [R], `bam_sort_memory_gb` [B], `reference_index_bytes` [K] |

### `fastq/omics_workflow.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `fastq_workflow.run_omics_workflow` | `*`, `platform` [K], `sample_id` [K], `output_dir` [B], `run` [K], `return_result` [K], `reader_options` [K], `**kwargs` [K] |
| `fastq_workflow.find_fastq_paths` | `fastq_directory` [K], `*`, `platform` [K], `pattern` [K] |
| `fastq_workflow.run_omics_workflow_batch` | `samples` [K], `*`, `platform` [K], `output_dir` [B], `run` [K], `return_result` [K], `on_error` [K], `reader_options` [K], `**kwargs` [K] |
| `fastq_workflow.plan_cellranger_workflow` | `sample_id` [K], `fastq_dir` [K], `transcriptome` [K], `output_dir` [K], `*`, `cellranger` [K], `n_jobs` [R], `memory_gb` [K], `include_introns` [K], `chemistry` [K], `total_memory_gb` [K] |
| `fastq_workflow.execute_cellranger_workflow` | `plan` [K], `*`, `run` [K] |
| `fastq_workflow.fastq_to_h5ad` | `sample_id` [K], `fastq_dir` [K], `transcriptome` [K], `output_dir` [B], `*`, `output_h5ad` [K], `backend` [K], `run` [K], `**kwargs` [K] |
| `fastq_workflow.run_cellranger_workflow` | `sample_id` [K], `fastq_dir` [K], `transcriptome` [K], `output_dir` [K], `*`, `cellranger` [K], `n_jobs` [R], `memory_gb` [K], `include_introns` [K], `chemistry` [K], `total_memory_gb` [K], `run` [K] |
| `fastq_workflow.fastq_to_object` | `sample_id` [K], `fastq_dir` [K], `transcriptome` [K], `output_dir` [B], `*`, `backend` [K], `cellranger` [K], `samtools` [K], `n_jobs` [R], `memory_gb` [B], `include_introns` [K], `chemistry` [K], `output_h5ad` [K], `run` [K], `star` [K], `starsolo_genome_dir` [K], `starsolo_whitelist` [K], `starsolo_chemistry` [K], `starsolo_strand` [K], `bam_sort_memory_gb` [B], `total_memory_gb` [K] |

### `pp/feature_statistics.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `feature_statistics.feature_cv` | `data` [K], `*`, `source` [B], `feature_ids` [U], `max_values` [K], `invert` [K] |

### `stats/fgsea_gsea.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `fgsea_gsea.fgsea_multilevel` | `stats` [K], `gene_sets` [K], `*`, `sample_size` [K], `min_gene_set_size` [R], `max_gene_set_size` [R], `eps` [K], `score_type` [K], `gsea_param` [K], `n_perm_simple` [K], `random_seed` [U] |
| `fgsea_gsea.run_fgsea_gsea` | `ranking` [K], `*`, `gene_sets` [K], `term_names` [K], `exponent` [K], `min_gene_set_size` [R], `max_gene_set_size` [R], `eps` [K], `p_value_cutoff` [R], `p_adjust_method` [K], `random_seed` [U], `enrichit_seed` [R], `sample_size` [K], `n_perm_simple` [K], `score_type` [K], `report_na` [K] |

### `core/gene_annotation_db.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `gene_annotation_db.build_gene_annotation_db` | `source_path` [K], `db_path` [K], `*`, `species` [K], `source_version` [K], `overwrite` [B], `uniprot_path` [K], `uniprot_reviewed_path` [K], `uniprot_version` [K] |
| `gene_annotation_db.map_gene_ids` | `ids` [K], `*`, `from_type` [K], `to_type` [K], `species` [K], `db_path` [K] |
| `gene_annotation_db.convert_gene_ids` | `ids` [K], `*`, `db_path` [K], `species` [K], `from_type` [K], `strip_ensembl_version` [K], `target_species` [K], `orthology_db_path` [K] |
| `gene_annotation_db.convert_gene_ids_to_symbol` | `data` [K], `*`, `species` [K], `gene_column` [K], `from_type` [K], `ambiguous` [K], `db_path` [K], `inplace` [B], `reference_policy` [K] |
| `gene_annotation_db.build_gene_homology_db` | `homology_path` [K], `crossrefs_path` [K], `phenotype_path` [K], `db_path` [K], `*`, `manifest_path` [K], `overwrite` [B] |
| `gene_positions.add_gene_positions` | `data` [K], `*`, `gtf` [K], `gtf_key` [K], `gene_column` [K], `overwrite` [B], `inplace` [B] |
| `gene_positions.genes_on_chromosomes` | `data` [K], `chromosomes` [K], `*`, `column` [K] |
| `gene_positions.sex_genes` | `*`, `species` [K], `gtf` [K], `gene_key` [K] |

### `stats/gene_score_correlation.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `gene_score_correlation.correlate_gene_scores` | `cell_scores` [K], `*`, `score_names` [K], `groupby` [R], `sample_column` [K], `correlation_method` [K], `facet_column` [K] |
| `gene_score_correlation.calculate_gene_score_correlation` | `data` [K], `gene_vec1` [K], `gene_vec2` [K], `*`, `score_names` [K], `source` [B], `groupby` [R], `sample_column` [K], `correlation_method` [K], `max_rank` [K], `facet_column` [K] |

### `stats/gene_score_correlation_plotting.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `gene_score_correlation_plotting.plot_gene_score_correlation` | `result` [K], `*`, `sample_level` [K], `plot_n_columns` [K] |

### `stats/gsea_plotting.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `gsea_plotting.prepare_preranked_gsea_curve` | `ranking` [K], `*`, `gene_sets` [K], `gene_set_id` [K], `weight` [K], `gsea_result` [K], `result_format` [K] |
| `gsea_plotting.plot_preranked_gsea_gene` | `curve` [K], `*`, `gene_set_id` [K], `gene_id` [K], `gene_label` [K], `gene_symbol` [K], `species` [K], `show_pvalue` [K], `symbol_map` [K] |

### `stats/gsva_analysis.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `gsva_analysis.run_gsva` | `expression` [K], `*`, `gene_sets` [K], `kcdf` [K], `weight` [K], `mx_diff` [K], `abs_rnk` [K], `min_gene_set_size` [R], `max_gene_set_size` [R], `random_seed` [R], `n_jobs` [R], `duplicate_genes` [K] |
| `gsva_analysis.compare_gsva_groups` | `gsva_scores` [K], `sample_metadata` [U], `comparisons` [K], `*`, `adjusted_p_value_cutoff` [K], `sample_column` [K], `groupby` [R], `pathway_column` [K] |
| `gsva_analysis.compare_score_conditions` | `scores` [K], `*`, `sample_metadata` [K], `condition` [K], `biological_unit` [K], `reference` [K], `contrast` [K], `design` [K], `descriptive` [K], `max_memory_bytes` [K], `leave_one_out` [K] |

### `annotation/marker_similarity.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `marker_similarity.compare_marker_sets` | `query` [K], `reference` [K], `*`, `background` [K], `adjusted_p_value_cutoff` [R], `min_fraction` [K], `top_n` [K] |

### `trajectory/monocle2_beam.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle2_beam.build_monocle2_branch_dataset` | `trajectory` [K], `counts` [K], `*`, `size_factors` [K], `gene_ids` [K], `cell_ids` [K], `branch_point` [K], `branch_states` [K], `branch_labels` [K], `progenitor_method` [K], `stretch` [K], `count_mode` [B] |
| `monocle2_beam.run_monocle2_branch_test` | `branch_dataset` [K], `*`, `dispersion_function` [K], `df` [K], `grid_points` [K], `max_iter` [K], `tol` [K] |
| `monocle2_beam.identify_monocle2_branch_genes` | `trajectory` [K], `counts` [K], `*`, `state_values` [K], `dispersion_function` [K], `size_factors` [K], `gene_ids` [K], `cell_ids` [K], `branch_point` [K], `fold_change_cutoff` [R], `adjusted_p_value_cutoff` [K], `pseudocount` [K], `group_names` [K], `count_mode` [B], `genes` [U], `state_column` [K], `gene_detection_minimum_expression` [K] |

### `trajectory/monocle2_branch_metrics.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle2_branch_metrics.calculate_monocle2_abcs` | `source` [B], `*`, `n_grid_points` [R], `grid` [K], `mode` [K], `branches` [K], `dispersion_function` [K] |
| `monocle2_branch_metrics.calculate_monocle2_ilrs` | `source` [B], `*`, `n_grid_points` [R], `grid` [K], `limit` [K], `mode` [K], `branches` [K], `output_type` [K], `ancestor_anchor` [K], `dispersion_function` [K] |
| `monocle2_branch_metrics.detect_monocle2_bifurcation_points` | `ilrs` [K], `*`, `threshold` [K], `detect_all` [K], `return_cross_point` [K], `ancestor_anchor` [K] |

### `trajectory/monocle2_clustering.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle2_clustering.prepare_monocle2_knn_graph` | `embedding` [K], `metadata` [K], `*`, `cell_ids` [K], `k` [K], `weight` [K], `neighbors` [K], `max_memory_bytes` [B] |
| `monocle2_clustering.cluster_monocle2_cells` | `embedding` [K], `metadata` [K], `*`, `method` [K], `cell_ids` [K], `k` [K], `weight` [K], `louvain_iter` [K], `resolution` [R], `random_seed` [R], `explicit_cluster` [R], `principal_result` [K], `counts` [K], `ordering_genes` [K], `n_clusters` [R], `max_memory_bytes` [B], `ddrtree_options` [K], `graph_result` [K] |

### `trajectory/monocle2_differential.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle2_differential.run_monocle2_differential_gene_test` | `counts` [K], `metadata` [K], `*`, `cell_type_column` [K], `size_factors` [K], `dispersion_function` [K], `gene_ids` [K], `cell_ids` [K], `relative_expression` [K], `count_mode` [K] |
| `monocle2_differential.compare_monocle2_groups` | `counts` [K], `metadata` [K], `*`, `group_1` [K], `group_2` [K], `size_factors` [K], `dispersion_function` [K], `cell_type_column` [K], `state_column` [K], `group_1_name` [K], `group_2_name` [K], `fold_change_cutoff` [R], `adjusted_p_value_cutoff` [K], `pseudocount` [K], `gene_ids` [K], `cell_ids` [K], `relative_expression` [K], `count_mode` [B] |
| `monocle2_differential.compare_monocle2_states` | `counts` [K], `metadata` [K], `*`, `state_values` [K], `size_factors` [K], `dispersion_function` [K], `genes` [U], `state_column` [K], `fold_change_cutoff` [R], `gene_detection_minimum_expression` [K], `adjusted_p_value_cutoff` [K], `group_1_name` [K], `group_2_name` [K], `pseudocount` [K], `gene_ids` [K], `cell_ids` [K], `relative_expression` [K], `count_mode` [B] |
| `monocle2_differential.add_monocle2_custom_group` | `data` [R], `state_to_group` [K], `*`, `output_column` [K], `default_group_label` [K], `state_column` [K], `overwrite` [B], `inplace` [B] |
| `monocle2_differential.select_monocle2_ordering_genes` | `prepared` [K], `*`, `cell_type_column` [K], `mean_expression_cutoff` [K], `dispersion_threshold_multiplier` [K], `max_variable_genes_for_de_test` [K], `adjusted_p_value_cutoff` [K], `relative_expression` [K], `count_mode` [B] |

### `trajectory/monocle2_heatmap.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle2_heatmap.prepare_monocle2_pseudotime_heatmap` | `source` [B], `metadata` [K], `*`, `genes` [U], `size_factors` [K], `dispersion_function` [K], `gene_ids` [K], `cell_ids` [K], `n_grid_points` [R], `grid` [K], `df` [K], `relative_expression` [K], `count_mode` [B], `pseudocount` [K], `scale_min` [K], `scale_max` [K], `cluster_rows` [K], `n_clusters` [R], `hclust_method` [K], `symbols` [K] |
| `monocle2_heatmap.prepare_monocle2_branched_heatmap` | `source` [B], `*`, `genes` [U], `dispersion_function` [K], `n_grid_points` [R], `grid` [K], `mode` [K], `branches` [K], `ancestor_anchor` [K], `pseudocount` [K], `scale_min` [K], `scale_max` [K], `cluster_rows` [K], `n_clusters` [R], `hclust_method` [K], `symbols` [K] |
| `monocle2_heatmap.plot_monocle2_heatmap` | `prepared` [K], `*`, `show_gene_names` [K] |

### `trajectory/monocle2_ica_ordering.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle2_ica_ordering.order_monocle2_ica_cells` | `embedding` [K], `metadata` [K], `*`, `n_paths` [R], `root_cell` [K], `root_state` [K], `previous` [K], `reverse` [K], `max_permutations` [K], `max_nodes` [K], `max_memory_bytes` [B] |

### `trajectory/monocle2_models.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle2_models.fit_monocle2_models` | `expression` [K], `metadata` [K], `formula` [K], `*`, `family` [K], `size` [K], `dispersion_function` [K], `size_factors` [K], `relative_expression` [K], `trials` [K], `censor_limit` [K], `gene_ids` [K], `cell_ids` [K], `allow_extrapolation` [K], `max_iter` [K], `tol` [K], `max_dense_bytes` [B] |
| `monocle2_models.predict_monocle2_models` | `result` [K], `newdata` [K], `*`, `response_type` [K], `max_dense_bytes` [B] |
| `monocle2_models.run_monocle2_model_tests` | `expression` [K], `metadata` [K], `full_formula` [K], `reduced_formula` [K], `*`, `return_detail` [K], `fdr_cutoff` [R], `**kwargs` [K] |

### `trajectory/monocle2_plotting.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle2_plotting.plot_monocle2_gene_trends` | `expression` [K], `cell_metadata` [K], `feature_metadata` [K], `gene_ids` [K], `state_values` [K], `*`, `color_column` [K], `trend_mode` [K], `free_y_scale` [K], `point_size` [K], `point_alpha` [K], `smooth_method` [K], `gam_k` [K], `line_width` [K], `show_curve_outline` [K], `show_point_legend` [K], `point_colors` [K], `line_colors` [K], `overall_curve_color` [K], `cell_id_column` [K], `pseudotime_column` [K], `state_column` [K], `gene_name_column` [K], `gam_weight_column` [K], `facet_column` [K] |

### `trajectory/monocle2_preprocessing.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle2_preprocessing.calculate_monocle2_n_centers` | `n_cells` [K] |
| `monocle2_preprocessing.select_monocle2_hvgs` | `feature_stats` [K], `*`, `mean_expression_cutoff` [K], `dispersion_threshold_multiplier` [K], `relax_if_fewer_than` [K] |
| `monocle2_preprocessing.prepare_monocle2` | `counts` [K], `metadata` [K], `*`, `ordering_genes` [K], `gene_ids` [K], `cell_ids` [K], `min_expression` [K], `min_cells` [K], `lower_detection_limit` [K], `dispersion_min_cells` [K], `remove_outliers` [K], `count_mode` [B], `relative_expression` [K], `pseudocount` [K], `scaling` [K], `max_memory_bytes` [B] |

### `trajectory/monocle2_reduction.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle2_reduction.variance_stabilize_monocle2_expression` | `expression` [K], `*`, `asympt_disp` [K], `extra_pois` [K], `size_factors` [K], `expression_matrix` [K], `round_vals` [K], `genes` [U], `gene_ids` [K], `cell_ids` [K], `max_memory_bytes` [B] |
| `monocle2_reduction.prepare_monocle2_expression` | `expression` [K], `metadata` [K], `*`, `size_factors` [K], `normalization_method` [R], `asympt_disp` [K], `extra_pois` [K], `relative_expression` [K], `pseudocount` [K], `residual_formula` [K], `scaling` [K], `round_vals` [K], `genes` [U], `gene_ids` [K], `cell_ids` [K], `max_memory_bytes` [B] |
| `monocle2_reduction.reduce_monocle2_dimension` | `prepared` [K], `*`, `method` [K], `n_components` [U], `random_seed` [R], `n_dims` [R], `algorithm` [K], `fun` [K], `alpha` [K], `row_norm` [K], `max_iter` [K], `tol` [K], `perplexity` [K], `tsne_init` [K], `learning_rate` [K], `early_exaggeration` [K], `max_memory_bytes` [B] |

### `trajectory/monocle2_smooth.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle2_smooth.fit_monocle2_fixed_size_nb_glm` | `design` [K], `response` [K], `size` [K], `*`, `max_iter` [K], `tol` [K] |
| `monocle2_smooth.run_monocle2_design_test` | `counts` [K], `metadata` [K], `*`, `condition_column` [K], `size_factors` [K], `dispersion_function` [K], `test` [K], `batch_column` [K], `numeric_covariates` [K], `pseudotime_column` [K], `df` [K], `gene_ids` [K], `cell_ids` [K], `relative_expression` [K], `count_mode` [K], `max_iter` [K], `tol` [K], `max_memory_bytes` [K] |
| `monocle2_smooth.fit_monocle2_gene_trends` | `counts` [K], `metadata` [K], `*`, `size_factors` [K], `dispersion_function` [K], `gene_ids` [K], `cell_ids` [K], `pseudotime_column` [K], `relative_expression` [K], `count_mode` [B], `df` [K], `grid_points` [K], `max_iter` [K], `tol` [K] |
| `monocle2_smooth.compare_monocle2_smooth_groups` | `counts` [K], `metadata` [K], `*`, `groupby` [R], `size_factors` [K], `dispersion_function` [K], `test` [K], `gene_ids` [K], `cell_ids` [K], `pseudotime_column` [K], `relative_expression` [K], `count_mode` [B], `df` [K], `grid_points` [K], `max_iter` [K], `tol` [K] |

### `trajectory/monocle2_trajectory.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle2_trajectory.fit_monocle2_trajectory` | `counts` [K], `metadata` [K], `*`, `ordering_genes` [K], `gene_ids` [K], `cell_ids` [K], `min_expression` [K], `min_cells` [K], `lower_detection_limit` [K], `dispersion_min_cells` [K], `remove_outliers` [K], `count_mode` [B], `relative_expression` [K], `pseudocount` [K], `scaling` [K], `dimensions` [K], `n_principal_points` [K], `max_iter` [K], `sigma` [K], `lambda_value` [R], `gamma` [K], `tol` [K], `random_seed` [U], `root_cell` [K], `root_state` [K], `reverse` [K], `max_memory_bytes` [B], `cell_type_column` [K], `mean_expression_cutoff` [K], `dispersion_threshold_multiplier` [K], `max_variable_genes_for_de_test` [K], `adjusted_p_value_cutoff` [K], `normalization_method` [R], `residual_formula` [K], `asympt_disp` [K], `extra_pois` [K] |
| `monocle2_trajectory.run_monocle2_trajectory` | `data` [K], `*`, `source` [B], `cell_type_column` [K], `target_cells` [K], `fraction` [K], `balance_samples` [K], `sample_column` [K], `rng` [U], `min_cells_expressed` [K], `min_mean_counts` [K], `ordering_genes` [K], `min_expression` [K], `min_cells` [K], `lower_detection_limit` [K], `dispersion_min_cells` [K], `remove_outliers` [K], `count_mode` [B], `relative_expression` [K], `pseudocount` [K], `scaling` [K], `dimensions` [K], `n_principal_points` [K], `max_iter` [K], `sigma` [K], `lambda_value` [R], `gamma` [K], `tol` [K], `random_seed` [U], `root_cell` [K], `root_state` [K], `reverse` [K], `max_memory_bytes` [B], `mean_expression_cutoff` [K], `dispersion_threshold_multiplier` [K], `max_variable_genes_for_de_test` [K], `adjusted_p_value_cutoff` [K], `normalization_method` [R], `residual_formula` [K], `asympt_disp` [K], `extra_pois` [K] |
| `monocle2_trajectory.order_monocle2_cells` | `ddrtree_result` [K], `metadata` [K], `*`, `cell_ids` [K], `root_cell` [K], `root_state` [K], `reverse` [K], `max_memory_bytes` [B] |

### `trajectory/monocle2_volcano_plotting.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle2_volcano_plotting.prepare_monocle2_branch_volcano` | `differential_result` [K], `group_1_name` [K], `group_2_name` [K], `*`, `highlighted_genes` [K], `fold_change_cutoff` [R], `adjusted_p_value_cutoff` [K], `facet_column` [K] |
| `monocle2_volcano_plotting.plot_monocle2_branch_volcano` | `table` [K] |

### `trajectory/monocle3_alignment.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle3_alignment.align_monocle3_cds` | `data` [R], `*`, `reduction` [R], `alignment_group` [K], `alignment_k` [K], `residual_model_formula_str` [K], `batch_order` [K], `output_key` [K], `result_key` [K], `inplace` [K] |

### `trajectory/monocle3_clustering.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle3_clustering.compute_monocle3_partitions` | `graph` [K], `membership` [K], `*`, `adjusted_p_value_cutoff` [R] |
| `monocle3_clustering.cluster_monocle3_cells` | `data` [R], `*`, `reduction` [R], `k` [K], `cluster_method` [K], `n_iter` [R], `resolution` [K], `partition_adjusted_p_value_cutoff` [R], `weight` [K], `metric` [K], `random_seed` [R], `cluster_column` [K], `partition_column` [K], `result_key` [K], `max_memory_bytes` [K], `inplace` [K] |

### `trajectory/monocle3_gene_modules.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle3_gene_modules.find_monocle3_gene_modules` | `data` [R], `*`, `preprocessing_key` [K], `k` [K], `umap_n_neighbors` [K], `umap_metric` [K], `umap_min_dist` [K], `resolution` [K], `leiden_iter` [K], `partition_adjusted_p_value_cutoff` [R], `random_seed` [R], `inplace` [K], `result_key` [K] |
| `monocle3_gene_modules.aggregate_monocle3_gene_expression` | `data` [R], `gene_groups` [K], `cell_groups` [K], `*`, `source` [B], `size_factor_column` [K], `normalization_method` [R], `pseudocount` [K], `gene_agg_fun` [K], `cell_agg_fun` [K], `scale_agg_values` [K], `min_agg_value` [K], `max_agg_value` [K], `max_dense_bytes` [K] |

### `trajectory/monocle3_graph_test.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle3_graph_test.compute_monocle3_graph_weights` | `data` [R], `*`, `reduction` [R], `neighbor_graph` [K], `k` [K] |
| `monocle3_graph_test.compute_monocle3_spatial_statistic` | `values` [K], `weights` [K], `*`, `method` [K], `alternative` [K] |
| `monocle3_graph_test.run_monocle3_graph_test` | `data` [R], `*`, `source` [B], `reduction` [R], `neighbor_graph` [K], `k` [K], `method` [K], `alternative` [K], `size_factor_column` [K], `expression_transform` [K] |

### `trajectory/monocle3_models.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle3_models.fit_monocle3_models` | `data` [R], `model_formula_str` [K], `*`, `source` [B], `expression_family` [K], `size_factor_column` [K], `use_size_factors` [K], `offset` [K], `nb_size` [K], `inflation_formula_str` [K], `max_iter` [K], `tol` [K] |
| `monocle3_models.get_monocle3_coefficient_table` | `result` [K] |
| `monocle3_models.evaluate_monocle3_fits` | `result` [K] |
| `monocle3_models.compare_monocle3_models` | `full` [K], `reduced` [K] |
| `monocle3_models.predict_monocle3_models` | `result` [K], `newdata` [K], `*`, `offset` [K], `response_type` [K] |

### `trajectory/monocle3_preprocessing.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle3_preprocessing.preprocess_monocle3_cds` | `data` [R], `*`, `source` [B], `method` [K], `n_dims` [R], `normalization_method` [R], `use_genes` [K], `scaling` [K], `random_seed` [R], `output_key` [K], `size_factor_column` [K], `result_key` [K], `inplace` [K] |
| `monocle3_preprocessing.reduce_monocle3_dimension` | `data` [R], `*`, `reduction` [R], `output_key` [K], `result_key` [K], `n_neighbors` [K], `min_dist` [K], `metric` [K], `n_dims` [R], `random_seed` [R], `inplace` [K] |

### `trajectory/monocle3_trajectory.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle3_trajectory.fit_monocle3_simpleppt` | `embedding` [K], `initial_centers` [K], `*`, `max_iter` [K], `tol` [K], `gamma` [K], `sigma` [K] |
| `monocle3_trajectory.map_umap_to_monocle3` | `data` [R], `umap_coordinates_file` [K], `*`, `overwrite` [B], `inplace` [B] |
| `monocle3_trajectory.learn_monocle3_graph` | `data` [K], `*`, `reduction` [K], `partitions` [K], `clusters` [K], `n_centers` [K], `random_seed` [R], `max_iter` [K], `tol` [K], `gamma` [K], `sigma` [K], `close_loop` [K], `prune_graph` [K], `minimal_branch_len` [K], `euclidean_distance_ratio` [K], `geodesic_distance_ratio` [K], `adjusted_p_value_cutoff` [R], `nn_k` [K], `orthogonal_proj_tip` [K], `inplace` [B], `overwrite` [B] |
| `monocle3_trajectory.order_monocle3_cells` | `data` [K], `*`, `root_cells` [K], `root_pr_nodes` [K], `inplace` [B], `overwrite` [B] |
| `monocle3_trajectory.run_monocle3_trajectory` | `data` [K], `*`, `source` [B], `cell_type_column` [K], `root_cell_type_label` [K], `root_cell_ids` [K], `umap_coordinates_file` [K], `n_dims` [K], `n_centers` [K], `n_neighbors` [K], `k` [K], `resolution` [K], `graph_test_k` [K], `adjusted_p_value_cutoff` [K], `add_pseudotime` [K], `random_seed` [K], `inplace` [B], `overwrite` [B] |
| `monocle3_trajectory.plot_monocle3_graph` | `graph` [K], `ordering` [K] |

### `trajectory/monocle_trajectory_plotting.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `monocle_trajectory_plotting.prepare_monocle_trajectory` | `coordinates` [K], `metadata` [K], `*`, `nodes` [K], `edges` [K], `root_nodes` [K] |
| `monocle_trajectory_plotting.plot_monocle2_trajectory` | `prepared` [K], `color_column` [K], `*`, `color_order` [K], `color_values` [K], `facet_column` [K], `facet_order` [K], `point_order` [K], `facet_by_color_column` [K] |
| `monocle_trajectory_plotting.plot_monocle3_trajectory` | `prepared` [K], `color_column` [K], `*`, `facet_column` [K], `facet_n_columns` [K], `color_order` [K], `color_values` [K], `reduction_method` [K], `point_size` [K], `show_trajectory_graph` [K], `trajectory_graph_color` [K], `trajectory_graph_segment_size` [K], `label_cell_groups` [K], `label_leaves` [K], `label_branch_points` [K], `label_principal_points` [K], `graph_label_size` [K], `cluster_column` [K] |
| `monocle_trajectory_plotting.plot_monocle_trajectory` | `prepared` [K], `*`, `method` [K], `color_column` [K], `**kwargs` [K] |

### `communication/nichenet_prior.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `nichenet_prior.download_nichenet_prior` | `*`, `species` [K], `cache_dir` [K], `source_dir` [K], `overwrite` [B] |
| `nichenet_prior.load_nichenet_prior` | `*`, `species` [K], `cache_dir` [K] |

### `core/object_display.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `object_display.glimpse` | `obj` [K], `*`, `max_items` [K], `max_columns` [K], `width` [K] |

### `io/object_io.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `object_io.read_sc_objects` | `paths` [K], `*`, `object_names` [K], `assay` [B], `counts_layer` [K], `data_layer` [K], `scale_layer` [K], `x` [K], `reductions` [K], `feature_policy` [K], `rscript` [K], `timeout` [K] |
| `object_io.create_sc_object` | `counts` [K], `*`, `obs` [K], `var` [K], `obs_ids` [K], `feature_ids` [U], `data_type` [K], `value_type` [K] |
| `object_io.read_sc_object` | `path` [B], `*`, `platform` [K], `format` [K], `object_name` [K], `assay` [B], `source_kind` [K], `rscript` [K], `timeout` [K], `matrix_file` [K], `feature_file` [K], `barcode_file` [K], `metadata_file` [K], `orientation` [K], `metadata_id_column` [K], `counts_layer` [K], `data_layer` [K], `scale_layer` [K], `x` [K], `reductions` [K], `feature_policy` [K], `value_type` [K], `samples` [U], `gene_column` [K], `**platform_options` [K] |

### `stats/overrepresentation.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `overrepresentation.add_enrichment_gene_symbols` | `enrichment_table` [K], `*`, `species` [K], `gene_id_column` [K], `gene_symbol_column` [R] |
| `overrepresentation.enrich_gene_sets` | `gene_list` [K], `*`, `gene_sets` [K], `background` [K], `min_gene_set_size` [R], `max_gene_set_size` [R] |
| `overrepresentation.run_overrepresentation_analysis` | `marker_table` [K], `*`, `pathway_database` [K], `species` [K], `log2_fc_cutoff` [K], `adjusted_p_value_cutoff` [K], `top_n` [R], `ontology` [K], `simplify_go` [K], `simplify_cutoff` [K], `cluster_column` [K], `gene_column` [K], `adjusted_p_value_column` [K], `log2_fc_column` [K], `p_value_cutoff` [K], `q_value_cutoff` [K], `min_gene_set_size` [K], `max_gene_set_size` [K], `universe_genes` [K] |

### `core/pipeline.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `pipeline.compile_pipeline` | `source` [B], `filename` [K] |
| `pipeline.exec_pipeline` | `source` [B], `namespace` [K], `filename` [K] |
| `pipeline.main` | no parameters |

### `core/pipeline_interactive.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `pipeline_interactive.enable_pipeline` | `shell` [K] |
| `pipeline_interactive.disable_pipeline` | `shell` [K] |
| `pipeline_interactive.pipeline_enabled` | `shell` [K] |

### `stats/preranked_gsea.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `preranked_gsea.run_preranked_gsea` | `ranking` [K], `*`, `gene_sets` [K], `min_gene_set_size` [R], `max_gene_set_size` [R], `n_permutations` [R], `weight` [K], `random_seed` [R], `n_jobs` [R] |

### `stats/pseudobulk_design.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `pseudobulk_design.build_pseudobulk_design` | `samples` [U], `*`, `condition` [K], `biological_unit` [K], `design_mode` [K], `categorical_references` [K], `numeric_terms` [K], `interactions` [K], `subject_reference` [K], `sample_column` [R], `groupby` [R] |
| `pseudobulk_design.run_pseudobulk_design_de` | `data` [R], `*`, `source` [B], `group` [K], `condition` [K], `biological_unit` [K], `design_mode` [K], `design` [K], `contrast` [K], `sample_column` [R], `groupby` [R], `min_count` [K], `min_samples` [K], `alpha` [K], `max_values` [K] |

### `trajectory/pseudotime_composition_plotting.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `pseudotime_composition_plotting.plot_monocle2_pseudotime_composition_breakpoints` | `prepared` [K], `*`, `color_column` [K], `pseudotime_column` [K], `max_bins` [K], `color_order` [K], `color_values` [K], `facet_column` [K], `point_order` [K], `facet_by_color_column` [K], `mark_boundary_cells` [K], `marker_merge_distance` [K], `state_column` [K], `binning` [K], `auto_merge` [K], `bin_candidates` [K], `min_cells_candidates` [K], `sample_column` [K] |

### `io/r_object_bridge.py`

No top-level public (non-underscore) functions.

### `core/records.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `records.tidy_records` | `data` [K], `path` [K], `*`, `keys` [K] |

### `annotation/reference_mapping_validation.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `reference_mapping_validation.apply_reference_mapping_rule` | `predictions` [K], `*`, `rule` [K] |
| `reference_mapping_validation.summarize_reference_mapping` | `predictions` [K] |
| `reference_mapping_validation.evaluate_reference_mapping` | `data` [K], `*`, `donor_column` [R], `label_column` [R], `genes` [U], `source` [B], `expression_scale` [B], `n_components` [U], `k` [K], `random_seed` [R], `max_dense_bytes` [B], `train_donors` [K], `calibration_donors` [K], `evaluation_donors` [K], `thresholds` [K], `max_empirical_error` [K], `withheld_label` [K], `batch_size` [K] |

### `stats/sample_analysis.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sample_analysis.summarize_composition` | `data` [R], `*`, `sample_column` [R], `groupby` [U], `samples` [U], `groups` [K], `denominator` [K], `missing` [K] |
| `sample_analysis.aggregate_pseudobulk` | `data` [R], `*`, `sample_column` [R], `groupby` [U], `source` [B], `samples` [U], `groups` [K], `min_cells` [K], `missing` [K] |
| `sample_analysis.check_sample_design` | `samples` [U], `*`, `condition` [K], `biological_unit` [K], `sample_column` [R], `categorical_covariates` [K], `numeric_covariates` [K], `pair_column` [R], `reference` [K] |
| `sample_analysis.calibrate_unit_sensitivity` | `controls` [K], `*`, `scales` [K], `unit_columns` [K] |
| `sample_analysis.summarize_unit_sensitivity` | `results` [K], `*`, `unit_columns` [K], `min_abs_change` [K], `reference` [K] |

### `stats/sample_differential_abundance.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sample_differential_abundance.run_sample_differential_abundance` | `data` [R], `*`, `sample_column` [R], `groupby` [U], `samples` [U], `condition` [K], `biological_unit` [K], `reference` [K], `contrast` [K], `pair_column` [R], `categorical_covariates` [K], `numeric_covariates` [K], `groups` [K], `denominator` [K], `missing` [K], `alpha` [K], `leave_one_out` [K] |

### `qc/ambient_rna.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_ambient_rna.estimate_ambient_profile` | `raw` [B], `*`, `source` [B], `capture_column` [R], `raw_unfiltered` [K], `counts_source` [B], `called_cells` [K], `soup_range` [K] |
| `sc_ambient_rna.estimate_ambient_contamination` | `cells` [K], `*`, `profile` [K], `negative_gene_sets` [K], `cell_mask` [K], `source` [B], `capture_column` [R], `counts_source` [B] |
| `sc_ambient_rna.auto_estimate_ambient_contamination` | `cells` [K], `*`, `profile` [K], `source` [B], `capture_column` [R], `cluster_column` [R], `counts_source` [B], `tfidf_min` [K], `soup_quantile` [K], `max_markers` [K], `marker_fdr_cutoff` [R], `expression_cut` [K], `maximum_contamination` [K], `rho_fdr_cutoff` [R], `prior_rho` [K], `prior_sd` [K], `credible_level` [K], `min_cluster_cells` [K], `min_expected` [K], `min_evidence` [K], `max_dense_bytes` [B] |
| `sc_ambient_rna.correct_ambient_counts` | `cells` [K], `*`, `profile` [K], `contamination` [K], `source` [B], `capture_column` [R], `counts_source` [B], `cluster_column` [R], `round_to_int` [K], `random_seed` [R], `max_dense_bytes` [B] |

### `annotation/anchor_transfer.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_anchor_transfer.find_transfer_anchors` | `reference` [K], `query` [K], `*`, `features` [U], `reference_source` [K], `query_source` [K], `normalization_method` [K], `reduction` [K], `expression_scale` [B], `n_pcs` [R], `k_anchor` [K], `k_score` [K], `k_filter` [K], `l2_norm` [K], `nn_method` [K], `approx_pca` [K], `sct_key` [K], `max_dense_bytes` [B] |
| `sc_anchor_transfer.run_seurat_label_transfer` | `reference` [K], `reference_label_column` [K], `query` [K], `*`, `features` [U], `reference_source` [K], `query_source` [K], `expression_scale` [B], `normalization_method` [K], `sct_key` [K], `return_type` [K], `metadata_prefix` [K], `overwrite` [B], `min_prediction_score` [K], `min_score_margin` [K], `rejection_label` [K], `inplace` [B], `n_pcs` [R], `k_anchor` [K], `k_score` [K], `k_filter` [K], `k_weight` [K], `sd_weight` [K], `max_dense_bytes` [B], `reduction` [K], `weight_reduction` [K] |
| `sc_anchor_transfer.transfer_anchor_labels` | `anchor_set` [K], `reference_labels` [K], `*`, `k_weight` [K], `sd_weight` [K], `weight_reduction` [K], `l2_norm` [K], `max_dense_bytes` [B] |

### `annotation/annotated_heatmap.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_annotated_heatmap.plot_annotated_heatmap` | `data` [R], `*`, `features` [U], `sort_by` [K], `source` [B], `annotation_columns` [K], `annotation_colors` [K], `limits` [K], `colors` [K], `cluster_rows` [K], `cluster_columns` [K], `show_column_names` [K], `row_font_size` [K] |

### `annotation/manual_labels.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_annotation.annotate_clusters` | `data` [R], `cluster_column` [K], `cluster_annotations` [K], `*`, `annotation_column` [K], `unmatched_value` [K], `overwrite` [B], `inplace` [B] |
| `sc_annotation.annotate_cells_manual` | `data` [K], `*`, `groupby` [U], `mapping` [K], `column` [K], `evidence` [K], `unmapped` [K], `uncertain_label` [K], `overwrite` [B], `inplace` [B] |
| `sc_annotation.summarize_celltype_qc` | `data` [K], `*`, `sample_column` [R], `cell_type_column` [R], `qc_flag_column` [K], `qc_review_column` [K], `qc_missing_column` [K], `doublet_column` [K], `missing` [K] |

### `annotation/label_transfer.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_annotation_transfer.transfer_cell_labels` | `data` [K], `source` [B], `*`, `columns` [K], `overwrite` [B], `unmatched` [K], `source_only` [K], `missing_labels` [K], `inplace` [B], `output_column` [K], `fallback_column` [K] |

### `annotation/aucell_thresholds.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_aucell_thresholds.explore_aucell_thresholds` | `auc` [K], `*`, `random_seed` [R], `threshold_p_value` [K], `smallest_pop_percent` [K], `dens_adjust` [K] |

### `qc/cell_calling.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_cell_calling.call_droplet_cells` | `data` [K], `*`, `raw_droplets` [K], `source` [B], `library_column` [U], `lower` [K], `retain` [K], `null_model` [K], `n_iter` [R], `random_seed` [R], `batch_size` [K], `test_ambient` [K] |
| `sc_cell_calling.select_droplet_cells` | `result` [K], `*`, `fdr_cutoff` [R] |

### `pp/cell_cycle.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_cell_cycle.add_module_score` | `data` [K], `*`, `source` [B], `features` [U], `pool` [K], `n_bins` [K], `n_ctrl` [K], `random_seed` [R], `split_column` [K], `overwrite` [B], `inplace` [B] |
| `sc_cell_cycle.score_cell_cycle` | `data` [K], `*`, `source` [B], `species` [K], `s_genes` [K], `g2m_genes` [K], `n_ctrl` [K], `n_bins` [K], `random_seed` [R], `split_column` [K], `overwrite` [B], `inplace` [B] |

### `communication/cellchat.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_cellchat.validate_resource` | `resource` [K] |
| `sc_cellchat.infer_cellchat_communication` | `data` [K], `*`, `source` [B], `groupby` [U], `species` [K], `resource` [K], `n_boot` [R], `random_seed` [R], `aggregator` [K], `kh` [R], `hill_n` [K], `threshold` [K], `max_memory_bytes` [B], `population_size` [K], `min_cells_per_group` [R] |
| `sc_cellchat.infer_cellchat_native` | `data` [K], `*`, `selection` [K], `source` [B], `groupby` [U], `species` [K], `**kwargs` [K] |
| `sc_cellchat.summarize_cellchat_pathways` | `result` [K] |
| `sc_cellchat.summarize_cellchat_network` | `result` [K] |

### `communication/cellphonedb.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_cellphonedb.run_cellphonedb_statistical` | `data` [K], `*`, `source` [B], `groupby` [U], `species` [K], `counts_data` [K], `database_zip` [K], `n_permutations` [R], `threshold` [K], `p_value_cutoff` [R], `n_jobs` [R], `random_seed` [R], `max_memory_bytes` [B] |
| `sc_cellphonedb.tidy_cellphonedb_interactions` | `significant_means` [K], `*`, `separator` [K] |
| `sc_cellphonedb.plot_cellphonedb_interactions` | `interactions` [K], `*`, `top_n` [K], `ax` [K] (returns a plotnine `ggplot`; with `ax`, draws with Matplotlib and returns that `Axes`) |

### `clustering/cluster_plots.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_cluster_visualization.summarize_cluster_transitions` | `data` [K], `*`, `prefix` [K], `reduction` [R], `dims` [K], `sample_column` [K], `leave_one_out` [K] |

### `clustering/scanpy_clustering.py`

No top-level public (non-underscore) functions (since 2026-12-09; `run_clustering` became `_run_clustering`, reached through `run_samples_clustering(route='scanpy')`).

### `clustering/clustree_plotting.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_clustree_plotting.prepare_clustree_overlay` | `data` [K], `*`, `prefix` [K], `reduction` [K], `components` [K], `library_column` [U], `resolutions` [K] |
| `sc_clustree_plotting.plot_clustree_overlay` | `prepared` [K], `*`, `point_alpha` [K], `point_size` [K], `prop_filter` [K], `label_nodes` [K], `label_size` [K], `node_size_range` [K], `edge_width` [K], `title` [K], `base_size` [K], `stretch` [K], `axis_labels` [K], `legend_position` [K], `figsize` [K], `show` [K], `save` [K], `dpi` [K] |
| `sc_clustree_plotting.prepare_clustree` | `data` [K], `*`, `prefix` [K], `resolutions` [K], `prop_filter` [K], `count_filter` [K] |
| `sc_clustree_plotting.plot_clustree` | `prepared` [K], `*`, `node_size_range` [K], `node_text_size` [K], `edge_width` [K], `edge_arrow` [K], `edge_arrow_ends` [K], `highlight_core` [K], `show_axis` [K], `title` [K], `base_size` [K], `axis_labels` [K], `legend_position` [K], `figsize` [K], `show` [K], `save` [K], `dpi` [K] |

### `stats/composition_plotting.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_composition_plotting.prepare_cell_type_percentage` | `metadata` [K], `groupby` [R], `cell_type_column` [K], `*`, `group_order` [K], `cell_type_order` [K], `facet_column` [K] |
| `sc_composition_plotting.plot_cell_type_percentage` | `prepared` [K], `*`, `color_values` [K], `show_value` [K], `show_line` [K], `bar_width` [K], `legend_position` [K], `title` [K], `y_axis_title_size` [K], `y_axis_text_size` [K], `x_axis_text_size` [K], `x_axis_text_angle` [K], `value_size` [K], `axis_labels` [K], `figsize` [K], `show` [K], `save` [K], `dpi` [K] |

### `plotting/dotplot.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_dotplot.prepare_dotplot` | `data` [R], `*`, `source` [B], `cell_type_column` [K], `features` [U], `additional_features` [K], `group_order` [K], `input_scale` [B], `scale` [K], `scale_min` [K], `scale_max` [K], `sort_by_percent` [K], `facet_column` [K], `feature_label` [K] |
| `sc_dotplot.plot_dotplot` | `table` [K], `*`, `point_size` [K], `legend_position` [K], `x_axis_text_angle` [K], `x_axis_text_size` [K], `y_axis_text_size` [K], `strip_text_size` [K], `title` [K], `color_values` [K], `axis_labels` [K], `figsize` [K], `show` [K], `save` [K], `dpi` [K] |

### `qc/doublets.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_doublets.run_scrublet` | `data` [K], `*`, `source` [B], `library_column` [U], `n_prin_comps` [K], `n_neighbors` [K], `sim_doublet_ratio` [K], `expected_doublet_rate` [K], `threshold` [K], `min_cells` [K], `random_seed` [R], `overwrite` [B], `inplace` [B] |
| `sc_doublets.run_scdblfinder` | `data` [K], `*`, `source` [B], `library_column` [U], `expected_doublet_rate` [K], `cluster_column` [R], `n_features` [K], `n_components` [U], `n_artificial` [K], `n_iter` [R], `min_cells` [K], `random_seed` [R], `n_jobs` [U], `overwrite` [B], `inplace` [B] |
| `sc_doublets.remove_doublets` | `data` [K], `*`, `method` [K], `unassessed` [K], `inplace` [B] |

### `plotting/embedding_plotting.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_embedding_plotting.prepare_umap` | `data` [R], `*`, `reduction` [R], `cell_type_column` [K], `features` [U], `source` [B], `split_by` [K], `split_levels` [K], `filter_unassigned` [K], `order` [K], `facet_column` [K] |
| `sc_embedding_plotting.plot_umap` | `prepared` [K], `*`, `point_size` [K], `point_alpha` [K], `color_values` [K], `expression_range` [K], `expression_colors` [K], `label_repel` [K], `show_counts` [K], `count_position` [K], `count_size` [K], `axis_labels` [K], `facet_n_columns` [K], `legend_position` [K], `plot_n_columns` [K], `title` [K], `figsize` [K], `show` [K], `save` [K], `dpi` [K] |

### `stats/expression_comparison.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_expression_comparison.summarize_celltype_state_expression` | `data` [K], `*`, `source` [B], `group_1` [K], `group_2` [K], `cell_type_column` [K], `state_column` [K], `sample_column` [K], `expression_scale` [B], `normalization_method` [R], `size_factor_column` [K], `pseudocount` [K], `feature_ids` [U], `max_values` [K], `invert` [K] |
| `sc_expression_comparison.summarize_state_expression` | `data` [K], `*`, `source` [B], `state_values` [K], `state_column` [K], `sample_column` [K], `expression_scale` [B], `normalization_method` [R], `size_factor_column` [K], `pseudocount` [K], `feature_ids` [U], `max_values` [K], `invert` [K] |

### `pp/features.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_features.annotate_sc_features` | `data` [K], `*`, `species` [K], `from_type` [K], `strip_ensembl_version` [K], `qc_feature_sets` [K], `overwrite` [B], `inplace` [B] |

### `io/input_checks.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_input.check_sc_input` | `data` [K], `*`, `source` [B], `sample_column` [K], `library_column` [U], `gene_symbol_column` [R], `species` [K], `cell_calling` [K] |

### `integration/harmony.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_integration.run_harmony` | `data` [K], `*`, `batch_column` [K], `reduction` [R], `key_added` [K], `random_seed` [R], `theta` [K], `lamb` [K], `sigma` [K], `n_clusters` [R], `max_iter_harmony` [K], `max_iter_kmeans` [K], `epsilon_harmony` [K], `epsilon_cluster` [K], `backend` [K], `overwrite` [B], `inplace` [B] |

### `annotation/ingest_transfer.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_ingest_transfer.run_scanpy_label_transfer` | `reference` [K], `reference_label_column` [K], `query` [K], `*`, `query_source` [K], `neighbors_key` [K], `embedding_method` [K], `n_neighbors` [K], `metadata_prefix` [K], `overwrite` [B], `random_seed` [R], `inplace` [B] |

### `annotation/label_prediction.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_label_prediction.predict_cell_labels` | `reference` [K], `query` [K], `*`, `label_column` [K], `reference_source` [K], `query_source` [K], `same_scale` [K], `scale_description` [K], `features` [U], `n_components` [U], `n_neighbors` [K], `min_support` [K], `max_dense_bytes` [B], `random_seed` [R], `min_score_margin` [K] |
| `sc_label_prediction.apply_cell_label_prediction` | `data` [K], `predictions` [K], `*`, `prefix` [K], `overwrite` [B], `inplace` [B] |
| `sc_label_prediction.fit_reference_mapping` | `reference` [K], `*`, `label_column` [R], `source` [B], `genes` [U], `expression_scale` [B], `n_components` [U], `random_seed` [R], `max_dense_bytes` [B] |
| `sc_label_prediction.map_query_labels` | `query` [K], `*`, `reference_model` [K], `source` [B], `expression_scale` [B], `k` [K], `min_support` [K], `max_distance` [K], `batch_size` [K], `max_dense_bytes` [B] |

### `annotation/markers.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_markers.find_all_markers` | `data` [R], `*`, `source` [B], `groupby` [U], `route` [K], `features` [U], `groups` [K], `logfc_threshold` [K], `min_pct` [K], `min_diff_pct` [K], `only_pos` [K], `max_cells_per_ident` [K], `random_seed` [U], `min_cells_group` [K], `return_thresh` [K], `pseudocount` [K], `base` [K], `adjusted_p_value_cutoff` [R], `final_min_log2_fc` [R], `final_min_pct_in_group` [K], `final_min_pct_difference` [K], `exclude_qc_genes` [K], `exclude_ensembl` [K], `top_n` [K], `sample_column` [K], `gene_symbol_column` [K] |
| `sc_markers.filter_all_markers` | `markers` [K], `*`, `adjusted_p_value_cutoff` [R], `final_min_log2_fc` [R], `final_min_pct_in_group` [K], `final_min_pct_difference` [K], `exclude_ensembl` [K], `exclude_qc_genes` [K], `qc_gene_pattern` [K], `qc_gene_names` [K], `top_n` [K] |
| `sc_markers.score_markers` | `data` [R], `*`, `source` [B], `groupby` [U], `features` [U] |
| `sc_markers.summarize_marker_consistency` | `data` [R], `*`, `source` [B], `groupby` [U], `sample_column` [K], `markers` [K], `min_cells` [K], `leave_one_out` [K] |

### `communication/nichenet.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_nichenet.predict_ligand_activities` | `gene_set` [R], `*`, `background_expressed_genes` [K], `ligand_target_matrix` [K], `potential_ligands` [K] |
| `sc_nichenet.get_weighted_ligand_target_links` | `ligand` [K], `*`, `gene_set` [R], `ligand_target_matrix` [K], `n` [K] |
| `sc_nichenet.prepare_ligand_target_visualization` | `ligand_target_df` [K], `*`, `ligand_target_matrix` [K], `cutoff` [K] |
| `sc_nichenet.get_weighted_ligand_receptor_links` | `best_upstream_ligands` [K], `*`, `expressed_receptors` [K], `lr_network` [K], `weighted_networks_lr_sig` [K] |
| `sc_nichenet.get_expressed_genes` | `data` [K], `*`, `source` [B], `groupby` [U], `cell_type` [K], `pct` [K] |
| `sc_nichenet.run_nichenet` | `data` [K], `*`, `source` [B], `groupby` [U], `receiver` [K], `condition_column` [K], `condition_oi` [K], `condition_reference` [K], `sender` [K], `species` [K], `prior` [K], `cache_dir` [K], `expression_pct` [K], `log2_fc_cutoff` [R], `regulation` [R], `filter_top_ligands` [K], `top_n_ligands` [K], `top_n_targets` [K], `cutoff_visualization` [K] |
| `sc_nichenet.process_table_to_ic` | `table` [K], `*`, `table_type` [K], `lr_network` [K], `senders_oi` [K], `receivers_oi` [K] |
| `sc_nichenet.generate_info_tables` | `data` [K], `*`, `source` [B], `groupby` [U], `senders_oi` [K], `receivers_oi` [K], `lr_network_filtered` [K], `condition_column` [K], `condition_oi` [K], `condition_reference` [K], `scenario` [K] |
| `sc_nichenet.generate_prioritization_tables` | `sender_receiver_info` [K], `*`, `sender_receiver_de` [K], `ligand_activities` [K], `lr_condition_de` [K], `prioritizing_weights` [K], `scenario` [K] |
| `sc_nichenet.plot_nichenet_ligand_target_heatmap` | `result_or_tables` [K], `*`, `color` [K], `legend_title` [K], `x_label` [K], `y_label` [K] |

### `trajectory/pseudotime_composition.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_pseudotime_composition.select_pseudotime_composition_bins` | `data` [K], `*`, `pseudotime_column` [K], `groupby` [U], `sample_column` [K], `bin_candidates` [K], `min_cells_candidates` [K], `max_bins` [K], `auto_merge` [K], `group_order` [K] |
| `sc_pseudotime_composition.compare_pseudotime_composition_bin_sensitivity` | `data` [K], `*`, `pseudotime_column` [K], `groupby` [U], `sample_column` [K], `bin_candidates` [K], `min_cells_values` [K], `max_bins` [K], `auto_merge` [K], `group_order` [K] |
| `sc_pseudotime_composition.apply_pseudotime_composition_bins` | `data` [K], `*`, `binning` [K], `pseudotime_column` [K], `groupby` [U], `sample_column` [K], `group_order` [K] |

### `qc/metrics.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_qc.calculate_qc` | `data` [K], `*`, `source` [B], `overwrite` [B], `inplace` [B] |
| `sc_qc.calculate_gene_qc` | `data` [K], `*`, `source` [B], `overwrite` [B], `inplace` [B] |
| `sc_qc.calculate_qc_metrics` | `data` [K], `*`, `source` [B], `overwrite` [B], `inplace` [B] |
| `sc_qc.preview_qc` | `data` [K], `*`, `method` [K], `thresholds` [K], `qc_columns` [K], `batch_column` [K], `n_mads` [R], `directions` [K], `log_columns` [K], `min_cells` [K], `missing` [K] |
| `sc_qc.add_qc_metrics` | `data` [R], `*`, `source` [B], `species` [K], `mitochondrial_column` [K], `hemoglobin_column` [K], `ribosomal_column` [K], `preserve_existing_mitochondrial` [K], `overwrite` [B], `inplace` [B] |

### `qc/filtering.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_qc_filter.filter_qc` | `data` [K], `*`, `method` [K], `thresholds` [K], `qc_columns` [K], `batch_column` [K], `n_mads` [R], `directions` [K], `log_columns` [K], `min_cells` [K], `missing` [K], `overwrite` [B], `inplace` [B], `return_type` [K] |
| `sc_qc_filter.preview_qc_mad` | `data` [K], `*`, `qc_columns` [K], `batch_column` [K], `n_mads` [R], `directions` [K], `log_columns` [K] |
| `sc_qc_filter.filter_qc_mad` | `data` [K], `*`, `qc_columns` [K], `batch_column` [K], `n_mads` [R], `directions` [K], `log_columns` [K], `return_table` [K], `overwrite` [B], `inplace` [B] |
| `sc_qc_filter.run_qc_report` | `data` [K], `*`, `sample_name` [K], `qc_columns` [K], `batch_column` [K], `n_mads` [R], `directions` [K], `log_columns` [K], `scatter_x` [K], `scatter_y` [K], `facet_column` [K], `overwrite` [B] |

### `qc/flags.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_qc_flags.flag_sc_qc` | `data` [K], `*`, `method` [K], `thresholds` [K], `qc_columns` [K], `batch_column` [K], `n_mads` [R], `directions` [K], `log_columns` [K], `min_cells` [K], `missing` [K], `review_metrics` [K], `overwrite` [B], `inplace` [B] |
| `sc_qc_flags.filter_flagged_cells` | `data` [K], `*`, `flag_column` [K], `review_column` [K], `exclude_review` [K], `sample_column` [K], `overwrite` [B], `inplace` [B] |
| `sc_qc_flags.summarize_cell_retention` | `data` [K], `*`, `sample_column` [K] |

### `qc/plotting.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_qc_plotting.prepare_qc_plots` | `metadata` [K], `qc_table` [K] |
| `sc_qc_plotting.plot_qc_scatter` | `table` [K], `*`, `x` [K], `y` [K], `point_size` [K], `point_alpha` [K], `facet_column` [K] |
| `sc_qc_plotting.plot_qc_metrics` | `table` [K], `*`, `qc_columns` [K], `batch_column` [K], `plot_type` [K], `facet_n_columns` [K], `point_size` [K], `point_alpha` [K], `random_seed` [R], `facet_column` [K] |

### `regulon/annotation.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_regulon_annotation.read_pyscenic_regulons` | `path` [B], `*`, `format` [K], `max_file_bytes` [K], `max_field_bytes` [K], `max_ast_nodes` [K], `max_ast_depth` [K], `max_edges` [K] |
| `sc_regulon_annotation.annotate_pyscenic_regulons` | `targets` [K], `*`, `gene_sets` [K], `background` [K], `regulon_names` [K], `min_target_genes` [K], `min_gene_set_size` [R], `max_gene_set_size` [R] |
| `sc_regulon_annotation.annotate_pyscenic_regulons_go_kegg` | `regulons` [K], `*`, `regulon_names` [K], `species` [K], `enrichment_type` [K], `p_value_cutoff` [R], `q_value_cutoff` [R], `top_n_terms` [K], `min_target_genes` [K], `gene_id_type` [K], `apply_cutoffs` [K] |

### `regulon/auc_plotting.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_regulon_auc_plotting.prepare_pyscenic_auc` | `activity_result` [K], `data` [K], `*`, `cell_type_column` [K], `top_n` [K], `regulon_names` [K], `group_order` [K], `scale_rows` [K], `cluster_rows` [K], `row_cluster_k` [K], `cluster_number` [K], `row_distance_method` [K], `row_hclust_method` [K], `max_plot_entries` [K], `facet_column` [K] |
| `sc_regulon_auc_plotting.plot_pyscenic_auc` | `prepared` [K], `*`, `legend_limits` [K], `color_palette` [K], `show_row_names` [K], `row_name_size` [K], `group_label_size` [K] |

### `regulon/cistarget.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_regulon_cistarget.run_pyscenic_cistarget` | `expression` [K], `adjacency` [K], `*`, `ranking_paths` [K], `motif_annotations_path` [K], `expression_scale` [B], `rank_threshold` [K], `auc_threshold` [K], `nes_threshold` [K], `min_genes` [K], `thresholds` [K], `top_n_targets` [K], `top_n_regulators` [K], `rho_threshold` [K], `mask_dropouts` [K], `keep_only_activating` [K], `motif_similarity_fdr_cutoff` [R], `orthologous_identity_threshold` [K], `weighted_recovery` [K], `n_jobs` [R], `max_memory_bytes` [B] |
| `sc_regulon_cistarget.finalize_pyscenic_regulons` | `motif_enrichment` [K] |

### `regulon/conditions.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_regulon_conditions.analyze_pyscenic_conditions` | `auc` [K], `metadata` [K], `*`, `sample_design` [K], `genotype_levels` [K], `treatment_levels` [K], `cell_type_column` [K], `sample_column` [K], `min_cells_per_sample_group` [K], `module_table` [K], `cell_policy` [K] |

### `regulon/elastic_net.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_regulon_elastic_net.select_pyscenic_elastic_net` | `auc` [K], `metadata` [K], `*`, `cell_type_column` [K], `sample_column` [K], `alpha` [K], `n_folds` [R], `n_repeats` [K], `cs` [R], `selection_rule` [K], `min_selection_frequency` [K], `random_seed` [U], `class_balance` [K], `max_iter` [K], `tol` [K], `cell_policy` [K], `backend` [K] |

### `regulon/evidence.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_regulon_evidence.integrate_pyscenic_evidence` | `table` [K], `pseudotime` [K], `*`, `hc_min_gap` [K], `hc_require_candidate` [K], `hc_require_module` [K], `pseudotime_require_dynamic` [K] |

### `regulon/group_plotting.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_regulon_group_plotting.prepare_pyscenic_auc_by_group` | `auc` [K], `metadata` [K], `cell_type_column` [K], `regulon_names` [K], `*`, `thresholds` [K], `group_order` [K], `facet_column` [K] |
| `sc_regulon_group_plotting.plot_pyscenic_auc_by_group` | `prepared` [K], `*`, `warning_label` [K] |

### `regulon/inference.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_regulon_inference.run_pyscenic_aucell` | `expression` [K], `regulons` [K], `*`, `expression_scale` [B], `auc_threshold` [K], `noweights` [K], `normalize` [K], `random_seed` [U], `n_jobs` [R], `max_memory_bytes` [B] |
| `sc_regulon_inference.run_pyscenic_grn` | `expression` [K], `*`, `tf_names` [K], `expression_scale` [B], `method` [K], `random_seed` [U], `n_jobs` [R], `max_memory_bytes` [B] |

### `regulon/regulon_io.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_regulon_io.binarize_pyscenic_activity` | `auc` [K], `thresholds` [K], `*`, `missing_threshold` [K] |

### `regulon/module_plotting.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_regulon_module_plotting.prepare_pyscenic_modules_heatmap` | `module_result` [K], `*`, `regulon_names` [K], `group_order` [K], `cluster_number` [K], `cluster_columns` [K], `column_distance_method` [K], `column_hclust_method` [K], `max_plot_entries` [K] |
| `sc_regulon_module_plotting.plot_pyscenic_modules` | `table` [K], `*`, `show_row_names` [K], `legend_limits` [K], `color_palette` [K], `row_name_size` [K], `group_label_size` [K] |

### `regulon/plotting.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_regulon_plotting.plot_pyscenic_sample_diagnostics` | `sample_summary` [K], `*`, `regulon_names` [K], `cell_groups` [K], `sample_order` [K], `sample_metadata` [U], `condition_columns` [K], `show_mean_line` [K], `point_size` [K], `facet_scales` [K], `facet_column` [K] |

### `regulon/pseudotime.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_regulon_pseudotime.analyze_pyscenic_pseudotime_by_sample` | `auc` [K], `metadata` [K], `*`, `cell_type_column` [K], `state_column` [K], `pseudotime_column` [K], `sample_column` [K], `level` [K], `min_cells_for_association` [K], `min_abs_rho` [K], `min_samples` [K], `min_pt_coverage` [K], `n_coverage_bins` [K], `min_covered_bins` [K], `min_shared_pt_coverage` [K], `min_shared_bins` [K], `cell_policy` [K] |
| `sc_regulon_pseudotime.summarize_pyscenic_pseudotime` | `auc` [K], `metadata` [K], `*`, `cell_type_column` [K], `state_column` [K], `pseudotime_column` [K], `sample_column` [K], `level` [K], `binning` [K], `n_bins` [K], `min_cells_per_bin` [K], `group_weighting` [K], `cell_policy` [K] |
| `sc_regulon_pseudotime.analyze_pyscenic_pseudotime_by_cell` | `auc` [K], `metadata` [K], `*`, `cell_type_column` [K], `state_column` [K], `pseudotime_column` [K], `sample_column` [K], `min_cells_for_association` [K], `min_cells_per_bin` [K], `min_pt_range` [K], `min_abs_rho` [K], `fdr_cutoff` [R], `row_cluster_k` [K], `row_distance_method` [K], `row_hclust_method` [K], `cell_policy` [K] |

### `regulon/resources.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_regulon_resources.create_resource_db` | `db_path` [K] |
| `sc_regulon_resources.register_resources` | `db_path` [K], `resources` [K] |
| `sc_regulon_resources.query_resources` | `db_path` [K], `*`, `species` [K], `assembly` [K], `resource_kind` [K], `verify_hash` [K], `limit` [K] |

### `regulon/specificity.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_regulon_specificity.summarize_pyscenic_auc` | `auc` [K], `metadata` [K], `*`, `cell_type_column` [K], `sample_column` [K], `level` [K], `min_cells_per_sample_group` [K], `cell_policy` [K] |
| `sc_regulon_specificity.analyze_pyscenic_modules` | `auc` [K], `metadata` [K], `*`, `cell_type_column` [K], `sample_column` [K], `min_cells_per_sample_group` [K], `row_cluster_k` [K], `row_distance_method` [K], `row_hclust_method` [K], `cell_policy` [K], `leaf_order` [K] |
| `sc_regulon_specificity.select_pyscenic_candidates` | `table` [K], `*`, `min_delta_auc` [K], `min_rss` [K], `min_consistency` [K], `min_comparable_samples` [K], `min_nearest_group_gap` [K], `group_specificity` [K] |

### `stats/sample_density.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_sample_density.normalize_chi_squared` | `counts` [K] |
| `sc_sample_density.sketch_data` | `data` [R], `*`, `source` [B], `n_cells` [K], `method` [K], `features` [U], `layer_column` [K], `random_seed` [R] |
| `sc_sample_density.sketch_data_by_group` | `data` [R], `*`, `source` [B], `groupby` [U], `n_cells` [K], `method` [K], `features` [U], `layer_column` [K], `min_cells_per_group` [K], `random_seed` [R] |
| `sc_sample_density.quick_cor_test` | `data` [R], `*`, `source` [B], `response` [K], `groupby` [U], `cor_cutoff` [K], `top_prop` [K], `min_pct` [K], `min_cells` [K] |
| `sc_sample_density.run_pls` | `data` [R], `*`, `source` [B], `response` [K], `features` [U], `n_comps` [U], `method` [K] |
| `sc_sample_density.project_cell_embeddings` | `query` [K], `reference` [K], `*`, `query_source` [K], `reference_source` [K], `loadings` [K], `n_comps` [U] |
| `sc_sample_density.find_sm_nn` | `data` [R], `*`, `reduction` [R], `landmarks` [K], `dims` [K], `k_nn` [K], `l2_norm` [K] |
| `sc_sample_density.find_mm_nn` | `data` [R], `*`, `reductions` [K], `landmarks` [K], `dims` [K], `k_nn` [K], `knn_range` [K], `l2_norm` [K], `fix_wnn_weights` [K] |
| `sc_sample_density.generate_sample_object` | `data` [R], `*`, `neighbors` [K], `groupby` [U], `k_nn` [K], `normalization_method` [R], `scale_factor` [K], `rename_column` [K], `add_metadata` [K], `cells` [K] |
| `sc_sample_density.prepare_sample_object` | `data` [R], `*`, `source` [B], `response` [K], `variable_features` [K], `modality` [K], `reduction` [R], `n_dims` [K], `add_hvg` [K], `groupby_cor_test` [K], `sketch_training` [K], `groupby_sketch` [K], `n_cells_per_group` [K], `training_sketch_method` [K], `n_cells_landmark` [K], `landmark_sketch_method` [K], `n_comps` [U], `k_nn` [K], `knn_range` [K], `l2_norm` [K], `fix_wnn_weights` [K], `training_cells` [K], `landmark_cells` [K] |

### `qc/sample_split.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_sample_split.split_by_sample` | `data` [K], `*`, `sample_column` [K], `missing` [K], `keep_metadata_columns` [K] |
| `sc_sample_split.rename_cells_to_barcode` | `data` [K] |
| `sc_sample_split.remove_cell_prefix` | `data` [K], `*`, `prefix` [K], `identity_column` [K] |
| `sc_sample_split.split_by_ident` | `data` [K], `*`, `source` [B], `identity_column` [K], `species` [K], `keep_metadata_columns` [K], `preserve_existing_mitochondrial` [K], `run_qc` [K], `qc_columns` [K], `n_mads` [R], `directions` [K], `log_columns` [K], `return_qc_report` [K] |

### `pp/snn_graph.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_snn_clustering.run_seurat_umap` | `data` [K], `*`, `reduction` [K], `dims` [K], `n_neighbors` [K], `n_components` [U], `metric` [K], `n_epochs` [K], `learning_rate` [K], `min_dist` [K], `spread` [K], `set_op_mix_ratio` [K], `local_connectivity` [K], `repulsion_strength` [K], `negative_sample_rate` [K], `a` [K], `b` [K], `random_seed` [K], `reduction_name` [K], `overwrite` [B], `inplace` [B] |

### `spatial/spatial_plots.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_spatial_plotting.prepare_spatial` | `data` [R], `*`, `coordinate_key` [K], `coordinate_columns` [K], `cell_type_column` [K], `features` [U], `source` [B], `split_by` [K], `max_cell_count` [K], `random_seed` [R], `order` [K], `library_column` [U], `image_mapping` [K], `facet_column` [K], `visium` [K] |
| `sc_spatial_plotting.plot_spatial` | `prepared` [K], `*`, `y_direction` [K], `point_size` [K], `point_alpha` [K], `color_values` [K], `expression_range` [K], `expression_colors` [K], `plot_n_columns` [K], `title` [K], `image` [K], `image_extent` [K], `axis_labels` [K], `legend_position` [K], `figsize` [K], `show` [K], `save` [K], `dpi` [K] |

### `clustering/subcluster.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_subcluster.find_subclusters` | `data` [K], `*`, `groupby` [U], `groups` [K], `resolutions` [K], `route` [K], `cluster_method` [K], `leiden_method` [K], `graph_key` [K], `cluster_prefix` [K], `random_seed` [R], `overwrite` [K], `inplace` [K] |
| `sc_workflow.rerun_subclustering` (in `workflows/samples_workflow.py` since 2026-12-17) | `data` [K], `*`, `groupby` [U], `groups` [K], `resolutions` [K], `source` [B], `route` [K], `batch_column` [K], `n_top_genes` [K], `exclude_genes` [K], `exclude_sex_genes` [K], `run_cell_cycle` [K], `s_genes` [K], `g2m_genes` [K], `vars_to_regress` [K], `harmony_lambda` [K], `dims` [K], `resolution_start` [K], `resolution_end` [K], `resolution_step` [K], `cluster_method` [K], `leiden_method` [K], `cluster_prefix` [K], `default_resolution` [K], `umap_min_dist` [K], `n_neighbors` [K], `spread` [K], `random_seed` [R], `max_dense_bytes` [R] |

### `core/tidy_object.py`

No top-level public (non-underscore) functions.

### `trajectory/paga.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_trajectory.run_paga` | `data` [K], `*`, `groupby` [U], `neighbors_key` [K], `key_added` [K], `inplace` [B] |
| `sc_trajectory.run_dpt` | `data` [K], `*`, `root_cell` [K], `neighbors_key` [K], `n_components` [U], `n_dcs` [K], `random_seed` [R], `key_added` [K], `inplace` [B] |

### `trajectory/inputs.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `sc_trajectory_input.downsample_cells` | `data` [K], `*`, `groupby` [U], `target_cells` [K], `fraction` [K], `balance_samples` [K], `sample_column` [K], `random_seed` [R], `rng` [U] |
| `sc_trajectory_input.build_trajectory_input` | `data` [K], `*`, `source` [B], `groupby` [U], `min_cells_expressed` [K], `min_mean_counts` [K] |
| `sc_trajectory_input.prepare_trajectory_input` | `data` [K], `*`, `source` [B], `groupby` [U], `target_cells` [K], `fraction` [K], `balance_samples` [K], `sample_column` [K], `random_seed` [R], `min_cells_expressed` [K], `min_mean_counts` [K], `rng` [U] |

### `pp/scanpy_workflow.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `scanpy_workflow.normalize_log1p` | `data` [R], `*`, `source` [B], `target_sum` [K], `layer` [B], `set_x` [R], `route` [K], `overwrite` [B], `inplace` [B] |
| `scanpy_workflow.mark_low_expression` | `data` [R], `*`, `source` [B], `min_cells` [K], `min_counts` [K], `key_added` [K], `overwrite` [B], `inplace` [B] |
| `scanpy_workflow.scale_data` | `data` [R], `*`, `source` [B], `layer` [B], `zero_center` [K], `max_value` [K], `mask_var` [K], `allow_dense` [K], `max_dense_bytes` [R], `route` [K], `vars_to_regress` [K], `overwrite` [B], `inplace` [B] |
| `scanpy_workflow.select_highly_variable` | `data` [R], `*`, `source` [B], `route` [K], `n_top_genes` [K], `batch_column` [R], `n_bins` [K], `span` [K], `batch_combine` [K], `exclude_genes` [K], `overwrite` [B], `inplace` [B] |

### `core/single_cell.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `single_cell.get_metadata` | `data` [R], `*`, `columns` [K] |
| `single_cell.get_features` | `data` [R], `*`, `columns` [K] |
| `single_cell.get_embedding` | `data` [R], `key` [K] |
| `single_cell.get_expression` | `data` [R], `*`, `source` [B], `obs_ids` [K], `feature_ids` [U], `order` [K], `copy` [B], `invert` [K] |
| `single_cell.fetch_data` | `data` [R], `*`, `obs_columns` [K], `feature_ids` [U], `source` [B], `embeddings` [K], `max_values` [K], `invert` [K] |
| `single_cell.subset_by_ids` | `data` [R], `*`, `obs_ids` [K], `feature_ids` [U] |
| `single_cell.set_metadata` | `data` [R], `table` [K], `*`, `columns` [K], `id_column` [K], `overwrite` [B], `allow_partial` [K], `inplace` [B] |
| `single_cell.map_annotations` | `data` [R], `*`, `groupby` [U], `mapping` [K], `column` [K], `overwrite` [B], `unmapped` [K], `inplace` [B] |
| `single_cell.transfer_annotations` | `parent` [K], `child` [K], `*`, `columns` [K], `overwrite` [B], `inplace` [B] |
| `single_cell.set_embedding` | `data` [K], `embedding` [K], `*`, `key` [K], `columns` [K], `overwrite` [B], `inplace` [B] (added 2026-12-21) |

### `spatial/analysis.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `spatial_analysis.build_spatial_neighbors` | `data` [K], `*`, `coordinate_key` [K], `library_column` [U], `key_added` [K], `units` [K], `k` [K], `radius` [K], `overwrite` [B], `inplace` [B] |
| `spatial_analysis.spatial_autocorrelation` | `data` [K], `*`, `source` [B], `graph_key` [K], `library_column` [U], `features` [U], `n_permutations` [K], `random_seed` [R] |
| `spatial_analysis.summarize_spatial_neighborhoods` | `data` [K], `*`, `graph_key` [K], `library_column` [U], `annotation_column` [K] |

### `spatial/deconvolution.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `spatial_deconvolution.run_rctd` | `reference` [K], `spatial` [K], `*`, `cell_type_column` [K], `reference_source` [K], `spatial_source` [K], `coordinate_key` [K], `library_column` [U], `library` [U], `units` [K], `mode` [K], `genes` [U], `gene_cutoff` [K], `fc_cutoff` [K], `gene_cutoff_reg` [K], `fc_cutoff_reg` [K], `random_seed` [R], `max_dense_bytes` [R], `max_multi_types` [K], `confidence_threshold` [K], `doublet_threshold` [K], `cell_type_classes` [K], `return_type` [K], `metadata_prefix` [K], `overwrite` [B], `inplace` [B] |

### `fastq/spatial_fastq.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `spatial_fastq.plan_visium_workflow` | `sample_id` [K], `fastq_dir` [K], `output_dir` [B], `*`, `transcriptome` [K], `slide` [K], `area` [K], `image` [K], `spaceranger` [K], `n_jobs` [R], `slidefile` [K] |
| `spatial_fastq.plan_visium_hd_workflow` | `sample_id` [K], `fastq_dir` [K], `output_dir` [B], `*`, `transcriptome` [K], `slide` [K], `area` [K], `image` [K], `probe_set` [K], `cytaimage` [K], `bin_size` [K], `spaceranger` [K], `n_jobs` [R], `slidefile` [K] |
| `spatial_fastq.import_visium_result` | `outs_dir` [K], `*`, `sample_id` [K], `matrix_file` [K], `**kwargs` [K] |
| `spatial_fastq.import_visium_hd_result` | `outs_dir` [K], `*`, `sample_id` [K], `bin_size` [K], `matrix_file` [K], `**kwargs` [K] |
| `spatial_fastq.execute_visium_workflow` | `plan` [K], `*`, `platform` [K], `run` [K], `matrix_file` [K], `positions_file` [K], `load_images` [K] |
| `spatial_fastq.run_visium_workflow` | `*args` [K], `run` [K], `matrix_file` [K], `positions_file` [K], `load_images` [K], `**kwargs` [K] |
| `spatial_fastq.run_visium_hd_workflow` | `*args` [K], `run` [K], `matrix_file` [K], `positions_file` [K], `load_images` [K], `**kwargs` [K] |
| `spatial_fastq.plan_stereoseq_workflow` | `sample_id` [K], `output_dir` [B], `*`, `saw` [K], `chip_sn` [K], `chip_mask` [K], `fastq_r1` [K], `fastq_r2` [K], `kit_version` [K], `sequencing_type` [K], `organism` [K], `tissue` [K], `reference` [K], `n_jobs` [R], `memory_gb` [B], `total_memory_gb` [K], `rrna_remove` [K], `uniquely_mapped_only` [K], `no_bam` [K], `image` [K], `skip_cellbin` [K], `create_gem` [K], `read_matrix` [K], `bin_size` [K] |
| `spatial_fastq.execute_stereoseq_workflow` | `plan` [K], `*`, `run` [K], `return_result` [K] |
| `spatial_fastq.run_stereoseq_workflow` | `*args` [K], `run` [K], `return_result` [K], `**kwargs` [K] |
| `spatial_fastq.import_stereoseq_result` | `path` [B], `*`, `sample_id` [K], `bin_size` [K], `**kwargs` [K] |

### `io/spatial_io.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `spatial_io.read_visium` | `path` [B], `*`, `sample_id` [K], `library_id` [U], `tissue_only` [K], `matrix_file` [K], `positions_file` [K], `load_images` [K], `image_resolution` [K] |
| `spatial_io.read_visium_hd` | `path` [B], `*`, `sample_id` [K], `bin_size` [K], `library_id` [U], `tissue_only` [K], `matrix_file` [K], `positions_file` [K], `load_images` [K], `image_resolution` [K] |
| `spatial_io.read_stereoseq` | `path` [B], `*`, `sample_id` [K], `bin_size` [K], `library_id` [U], `lattice_pitch` [K], `lattice_pitch_unit` [K], `origin` [K], `y_direction` [K] |

### `spatial/neighborhood_statistics.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `spatial_neighborhood_statistics.spatial_neighborhood_enrichment` | `data` [K], `*`, `graph_key` [K], `library_column` [U], `annotation_column` [K], `n_permutations` [K], `random_seed` [R], `exchangeability_strata` [K], `type_pairs` [K], `missing` [K], `max_memory_bytes` [K] |
| `spatial_neighborhood_statistics.compare_spatial_neighborhoods` | `library_statistics` [K], `*`, `libraries` [K], `patient_column` [K], `sample_column` [K], `condition_column` [K], `reference` [K], `contrast` [K], `design` [K], `library_replicates` [K], `categorical_covariates` [K], `numeric_covariates` [K], `alpha` [K], `leave_one_out` [K] |

### `spatial/sct.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `spatial_sct.sctransform_glmgampoi` | `data` [R], `*`, `source` [B], `library_column` [R], `predictors` [K], `covariates` [K], `random_seed` [R], `min_cells` [K], `n_cells` [K], `n_genes` [K], `theta_regularization` [K], `bw_adjust` [K], `min_variance` [K], `res_clip_range` [K], `scale_factor` [K], `nonreg_predictors` [K], `do_regularize` [K], `exclude_poisson` [K], `residual_type` [K], `return_corrected_umi` [K], `as_is` [K], `do_round` [K], `do_pos` [K], `gmean_eps` [K], `use_geometric_mean` [K], `use_geometric_mean_offset` [K], `fix_intercept` [K], `fix_slope` [K], `batch_column` [K] |
| `spatial_sct.sctransform_v2` | `data` [R], `*`, `source` [B], `library_column` [R], `covariates` [K], `random_seed` [R], `min_cells` [K], `sctransform_version` [K], `n_cells` [K], `n_genes` [K], `theta_regularization` [K], `bw_adjust` [K], `min_variance` [K], `res_clip_range` [K], `scale_factor` [K], `nonreg_predictors` [K], `do_regularize` [K], `exclude_poisson` [K], `residual_type` [K], `return_corrected_umi` [K], `as_is` [K], `do_round` [K], `do_pos` [K], `gmean_eps` [K], `use_geometric_mean` [K], `use_geometric_mean_offset` [K], `fix_intercept` [K], `fix_slope` [K], `batch_column` [K] |
| `spatial_sct.sctransform_glmgampoi_offset` | `data` [R], `*`, `source` [B], `library_column` [R], `covariates` [K], `random_seed` [R], `min_cells` [K], `n_cells` [K], `n_genes` [K], `theta_regularization` [K], `bw_adjust` [K], `min_variance` [K], `res_clip_range` [K], `scale_factor` [K], `nonreg_predictors` [K], `do_regularize` [K], `exclude_poisson` [K], `residual_type` [K], `return_corrected_umi` [K], `as_is` [K], `do_round` [K], `do_pos` [K], `gmean_eps` [K], `use_geometric_mean` [K], `use_geometric_mean_offset` [K], `fix_intercept` [K], `fix_slope` [K], `batch_column` [K] |
| `spatial_sct.sctransform_nb_offset` | `data` [R], `*`, `source` [B], `library_column` [R], `covariates` [K], `random_seed` [R], `min_cells` [K] |
| `spatial_sct.sctransform_nb` | `data` [R], `*`, `source` [B], `library_column` [R], `covariates` [K], `random_seed` [R], `min_cells` [K] |
| `spatial_sct.sctransform_nb_theta_given` | `data` [R], `*`, `source` [B], `library_column` [R], `predictors` [K], `covariates` [K], `random_seed` [R], `theta_given` [K], `min_cells` [K], `n_cells` [K], `n_genes` [K], `theta_regularization` [K], `bw_adjust` [K], `min_variance` [K], `res_clip_range` [K], `scale_factor` [K], `nonreg_predictors` [K], `do_regularize` [K], `exclude_poisson` [K], `residual_type` [K], `return_corrected_umi` [K], `as_is` [K], `do_round` [K], `do_pos` [K], `gmean_eps` [K], `use_geometric_mean` [K], `use_geometric_mean_offset` [K], `fix_intercept` [K], `fix_slope` [K], `batch_column` [K] |

### `spatial/variable_features.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `spatial_variable_features.find_spatially_variable_features` | `data` [K], `*`, `source` [B], `features` [U], `coordinate_key` [K], `library_column` [U], `library` [U], `units` [K], `r_metric` [K], `n_features` [K], `max_pairs` [K] |

### `fastq/starsolo_workflow.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `starsolo_workflow.plan_starsolo_workflow` | `sample_id` [K], `fastq_dir` [K], `genome_dir` [K], `whitelist` [K], `output_dir` [B], `*`, `chemistry` [K], `strand` [K], `star` [K], `samtools` [K], `n_jobs` [R], `memory_gb` [B], `bam_sort_memory_gb` [B], `total_memory_gb` [K] |
| `starsolo_workflow.run_starsolo` | `sample_id` [K], `fastq_dir` [K], `genome_dir` [K], `whitelist` [K], `output_dir` [B], `*`, `chemistry` [K], `strand` [K], `star` [K], `samtools` [K], `n_jobs` [R], `memory_gb` [B], `bam_sort_memory_gb` [B], `total_memory_gb` [K], `run` [K] |
| `starsolo_workflow.read_starsolo_velocity` | `run_dir` [K], `*`, `sample_id` [K], `output_h5ad` [K], `overwrite` [B] |

### `_utils/tidy_table.py`

No top-level public (non-underscore) functions (since 2026-12-01; the former four functions now live in `verbs`).

### `stats/timecourse_analysis.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `timecourse_analysis.run_mfuzz` | `expression` [K], `*`, `n_clusters` [K], `m` [K], `min_membership` [K], `min_std` [R], `random_seed` [R], `error` [K], `max_iter` [R], `max_memory_bytes` [B] |

### `trajectory/differential_expression.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `trajectory_differential_expression.run_trajectory_de` | `data` [R], `*`, `trajectory_column` [K], `counts_source` [B], `data_source` [K], `latent_columns` [K], `cells` [K], `features` [U], `log2_fc_cutoff` [R], `quantile_breaks` [K], `min_pct` [K], `min_count` [K], `pseudocount` [K], `complete_results` [K], `invert` [K] |

### `trajectory/sample_statistics.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `trajectory_sample_statistics.trajectory_sample_statistics` | `data` [K], `metadata` [K], `*`, `source` [B], `response_scale` [K], `pseudotime_column` [K], `donor_column` [K], `sample_column` [K], `features` [U], `numeric_covariates` [K], `categorical_covariates` [K], `branch_column` [K], `branches` [K], `group_column` [U], `group_value` [K], `spline_df` [K], `min_donors` [K], `min_cells` [K], `min_cells_per_donor` [K], `exploratory` [K], `max_dense_bytes` [B], `invert` [K] |

### `pp/ucell_scoring.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `ucell_scoring.add_ucell_score` | `data` [R], `*`, `signatures` [K], `source` [B], `max_rank` [K], `ties_method` [K], `missing_genes` [K], `chunk_size` [K], `w_neg` [K], `suffix` [K], `n_jobs` [U], `overwrite` [B], `inplace` [B], `store_ranks` [K], `ranks` [K] |
| `ucell_scoring.score_ucell_bulk` | `expression` [K], `*`, `signatures` [K], `gene_column` [K], `sample_metadata` [U], `sample_column` [K], `groupby` [R], `max_rank` [K], `ties_method` [K], `missing_genes` [K], `chunk_size` [K], `w_neg` [K], `suffix` [K], `n_jobs` [U], `store_ranks` [K], `ranks` [K], `overwrite` [B] |

### `trajectory/velocity_analysis.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `velocity_analysis.run_velocity` | `data` [K], `*`, `method` [K], `n_jobs` [U], `random_seed` [U], `min_shared_counts` [K], `n_top_genes` [K], `n_pcs` [K], `n_neighbors` [K], `dynamical` [K], `counts_source` [B], `velocity_data` [K], `spliced_source` [K], `unspliced_source` [K], `barcode_map` [K], `cell_policy` [K], `gene_policy` [K], `add_metrics` [K], `overwrite` [B], `inplace` [B] |
| `velocity_analysis.prepare_velocity_input` | `data` [K], `velocity_data` [K], `*`, `source` [B], `spliced_source` [K], `unspliced_source` [K], `obs_ids` [K], `feature_ids` [U], `barcode_map` [K], `cell_policy` [K], `gene_policy` [K], `overwrite` [B], `inplace` [B], `invert` [K] |
| `velocity_analysis.plot_rna_velocity` | `data` [K], `*`, `color` [K], `plot` [K], `reduction` [R], `smooth` [K], `min_mass` [K], `point_size` [K], `point_alpha` [K], `color_values` [K], `expression_colors` [K], `expression_range` [K], `title` [K], `axis_labels` [K], `legend_position` [K], `figsize` [K], `show` [K], `save` [K], `dpi` [K] |
| `velocity_analysis.plot_velocity_result` | `data` [K], `*`, `method` [K], `annotation_column` [K], `smooth` [K], `min_mass` [K], `time_cmap` [K], `point_size` [K], `point_alpha` [K], `title` [K], `axis_labels` [K], `legend_position` [K], `show` [K], `save` [K], `dpi` [K] |
| `velocity_analysis.run_velocity_batch` | `datasets` [K], `*`, `method` [K], `annotation_column` [K], `n_jobs` [U], `random_seed` [U], `min_shared_counts` [K], `n_top_genes` [K], `n_pcs` [K], `n_neighbors` [K], `dynamical` [K], `counts_source` [B], `add_metrics` [K], `overwrite` [B], `output_h5ad` [K] |

### `trajectory/velocity_loom.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `velocity_loom.add_velocity_layers_from_loom` | `data` [K], `loom_files` [K], `*`, `sample_column` [K], `gene_attribute` [K], `var_column` [K], `layers` [K], `min_cell_fraction` [K], `overwrite` [B] |

### `core/verbs.py`

dplyr/Seurat-style metadata verbs (added 2026-11-24, see [TIDY_VERBS.md](TIDY_VERBS.md)). The `sctidy_object` methods with the same names are class methods and are not in this table. In `subset`, `features` is a feature ID/selector/var condition, so by the rules it is still marked U.

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `verbs.col_contains` | `patterns` [K], `*`, `ignore_case` [K] (2026-12-04: one list argument, as R `c(...)`) |
| `verbs.col_starts_with` | `prefixes` [K], `*`, `ignore_case` [K] (2026-12-04: one list argument, as R `c(...)`) |
| `verbs.col_ends_with` | `suffixes` [K], `*`, `ignore_case` [K] (2026-12-04: one list argument, as R `c(...)`) |
| `verbs.col_matches` | `patterns` [K], `*`, `ignore_case` [K] (2026-12-04: one list argument, as R `c(...)`) |
| `verbs.everything` | no parameters |
| `verbs.col` | module-level object (not a function): `col.name` / `col("name")` / `col["name"]`, `name` [K] (added 2026-12-01, column expression) |
| `verbs.case_when` | `*cases` [K], `default` [K] (added 2026-12-01) |
| `verbs.recode` | `x` [K], `/`, `mapping` [K], `*`, `unmatched` [K], `check_keys` [K] (added 2026-12-01) |
| `verbs.coalesce` | `*values` [K] (added 2026-12-01) |
| `verbs.str_c` | `*values` [K], `sep` [K] (added 2026-12-01) |
| `verbs.lit` | `value` [K] (added 2026-12-03; marks a literal value inside a `col` expression, equivalent to quoting a string in a query string) |
| `verbs.n` | no parameters (added 2026-12-01) |
| `verbs.filter` | `data` [K], `/`, `*conditions` [K], `drop_levels` [K], `inplace` [B] |
| `verbs.arrange` | `data` [K], `/`, `*keys` [K], `na_position` [K], `inplace` [B] (added 2026-12-01) |
| `verbs.desc` | `key` [K], `/` (added 2026-12-01) |
| `verbs.select` | `data` [K], `/`, `*columns` [K], `drop` [K], `inplace` [B] |
| `verbs.select_features` | `data` [K], `/`, `*columns` [K], `drop` [K], `inplace` [B] |
| `verbs.mutate` | `data` [K], `/`, `*`, `by` [K], `inplace` [B], `**columns` [K] |
| `verbs.subset` | `data` [K], `/`, `cells` [K], `features` [U], `*`, `drop_levels` [K], `invert` [K], `inplace` [B] |
| `verbs.fetch` | `data` [K], `/`, `variables` [K], `*`, `source` [B], `layer` [B], `max_values` [K] (2026-12-04: one list argument, as R `c(...)`) |
| `verbs.count` | `data` [K], `/`, `*columns` [K], `prop` [K], `sort` [K], `name` [K], `drop_unused` [K] |
| `verbs.group_by` | `data` [K], `/`, `*columns` [K], `drop_unused` [K] |
| `verbs.summarise` | `data` [K], `/`, `*`, `by` [K], `**aggregations` [K] |
| `verbs.slice_head` | `data` [K], `/`, `n` [K], `*`, `prop` [K], `by` [K], `order_by` [K], `inplace` [B] (added 2026-12-01) |
| `verbs.slice_sample` | `data` [K], `/`, `n` [K], `*`, `prop` [K], `by` [K], `replace` [K], `random_seed` [U], `inplace` [B] (added 2026-12-01) |
| `verbs.distinct` | `data` [K], `/`, `*columns` [K], `keep` [K], `inplace` [B] (added 2026-12-01) |
| `verbs.rename` | `data` [K], `/`, `mapping` [K], `*`, `inplace` [B] (added 2026-12-01) |
| `verbs.join` | `data` [K], `y` [K], `/`, `by` [K], `*`, `how` [K], `relationship` [K], `suffix` [K], `inplace` [B] (added 2026-12-01) |
| `verbs.separate` | `data` [K], `/`, `column` [K], `into` [K], `*`, `sep` [K], `too_few` [K], `too_many` [K], `remove` [K], `inplace` [B] (added 2026-12-01) |
| `verbs.unite` | `data` [K], `/`, `column` [K], `*columns` [K], `sep` [K], `remove` [K], `skip_na` [K], `inplace` [B] (added 2026-12-01) |
| `verbs.bind_rows` | `*tables` [K], `id_column` [K], `ignore_index` [K] (added 2026-12-01) |
| `verbs.pivot_longer` | `data` [K], `/`, `columns` [K], `*`, `names_to` [K], `values_to` [K], `index_to` [K], `drop_na` [K] (added 2026-12-01; 2026-12-04: one list argument, as R `c(...)`) |
| `verbs.pivot_wider` | `data` [K], `/`, `names_from` [K], `values_from` [K], `*`, `id_columns` [K], `values_fill` [K], `names_sep` [K] (added 2026-12-01) |

### `plotting/visualization.py`

| Top-level function | All current parameters (status per parameter) |
| --- | --- |
| `visualization.summarize_expression` | `data` [R], `*`, `source` [B], `features` [U], `groupby` [U], `groups` [K], `expression_threshold` [K], `missing_groups` [K] |
| `visualization.plot_embedding` | `data` [R], `*`, `reduction` [R], `color` [K], `components` [K], `palette` [K], `na_color` [K], `point_size` [K], `point_alpha` [K], `ax` [K] |
| `visualization.plot_feature` | `data` [R], `*`, `reduction` [R], `source` [B], `feature` [K], `components` [K], `cmap` [K], `na_color` [K], `point_size` [K], `point_alpha` [K], `ax` [K], `feature_label` [K] |
| `visualization.plot_expression_summary` | `summary` [K], `*`, `feature` [K], `groupby` [U] |
| `visualization.plot_composition` | `summary` [K], `*`, `sample_order` [K], `group_order` [K], `color_values` [K], `title` [K], `legend_position` [K], `axis_labels` [K], `figsize` [K], `show` [K], `save` [K], `dpi` [K] |

## `sctidy_object.update_h5ad` updates `obsm` automatically (2026-12-21, user request)

- Rule: `update_h5ad(filename, *, check_matrices=True)` keeps the same signature and now detects `obs`, `var`, `uns` and `obsm` differences automatically and updates all of them. `X`, layers, `varm`, `obsp`, `varp` and `raw` still must equal the file (checksums with `check_matrices=True`, keys and shapes with `False`); a difference raises `ValueError` before anything is written. With `check_matrices=False`, same-shape value changes in `obsm` are neither detected nor written.
- Implementation: when only `obs`, `var` and `uns` changed, the atomic whole-file rewrite is unchanged. When `obsm` changed, the new metadata and the added/modified `obsm` keys are written under temporary names, old elements are moved into a backup group, and the temporary elements are moved into place; any failure rolls the file back and falls back to the atomic rewrite. Replaced datasets keep their compression and attributes; `X`, layers and `obsp` are never rewritten.
- Reason: previous `update_h5ad` rejected any `obsm` difference, although embedding updates are metadata-sized compared with `X`; copying the whole file for one changed embedding was slow for large compressed h5ad files.

## `single_cell.set_embedding` imports external coordinates (2026-12-21, user request)

- Rule: `set_embedding(data, embedding, *, key='X_umap', columns=None, overwrite=False, inplace=False)` and the corresponding `sctidy_object` method import two finite coordinates per cell without recalculation. `data` accepts AnnData or a wrapper; `key` is the exact `X_`-prefixed `obsm` destination, not a reduction name or a `key_added` suffix.
- Alignment: DataFrame and CSV IDs must cover the cell axis exactly; `columns` explicitly names the ID and both coordinates. Arrays follow observation order. The default CSV header is `cell_id,UMAP_1,UMAP_2`.
- Reason: `overwrite` permits replacement, whereas `inplace` controls object identity. Only a conflicting `umap` registration blocks `X_umap`; overwriting a referenced key warns rather than changing registrations or recomputing results.

## `single_cell.set_embedding` preserves CSV identifiers (2026-12-22, review)

- Rule: read all CSV IDs as literal text, including explicitly mapped IDs. Require unique column names and the header's field count on every record. Only the selected coordinates are converted to numbers. DataFrame IDs must already be strings; compare `cell_id` and `obs_id` by value, not dtype.
- Reason: type inference can erase leading zeros, and implicit index inference or renamed duplicate headers can silently associate coordinates with the wrong cells. Reject masked coordinates and validate a private array copy so an overwrite warning cannot change the values written.

## `single_cell.set_embedding` column selection (2026-12-22, r11 review)

- Rule: `columns` applies only to DataFrame and CSV inputs. A positional ndarray now raises `ValueError` if `columns` is not `None`, rather than silently ignoring it.
- Selection: when neither `columns` nor the `UMAP_1`, `UMAP_2` pair specifies the coordinates, select the two non-ID columns by their original positions in table order. Reconstructing mixed labels such as `None` and `1` can change their types and silently select the wrong column.

## `subset` complements (2026-12-23, user approved)

- Name: `verbs.subset` and `sctidy_object.subset` use keyword-only `invert=False`, following Seurat's `subset(..., invert = FALSE)`. The default keeps the existing selection and error rules.
- Rule: `invert=True` keeps the complement of each supplied selection independently in original axis order. An omitted axis stays intact. Duplicate IDs count once and unknown IDs still raise `KeyError`.
- Boundaries: no matches keep the entire axis. A selection covering an entire axis leaves an empty complement and raises `ValueError`, as does omitting both `cells` and `features` when inverting.
- Manifest: regenerating `docs/api_manifest.json` also synchronized two stale `sctidy_object` defaults with the existing source: `find_conserved_markers` uses `min_diff_pct=float('-inf')` (equivalent to `-np.inf`), and `run_monocle2_trajectory` uses `max_memory_bytes=1073741824` (equivalent to `1024 ** 3`). The inventory checks compare exact signature strings. Neither method's runtime behavior changed.

## Maturity levels, pseudobulk reference builder and reference-similarity heatmap (2026-12-24, user request)

- `estimate_maturity(..., level='cell_type'|'sample'|'both')`: `'cell_type'` keeps the existing sample x cell type units (default); `'sample'` sums all cells of each query sample and each reference donor into one unit (`cell_type` is `'all'`, cells with a missing type count, `cell_type_column`, `reference_cell_type_column` and `cell_type_map` are ignored for the units, and signatures naming a cell type raise `ValueError` unless general or `'all'`); `'both'` returns the cell-type result in the usual keys plus `sample_level` (the whole-sample `estimates`, `signatures`, `calibration` and `validation`) and requires `cell_type_column` (and `reference_cell_type_column` with a reference). The whole-sample age reflects cell composition as well as the maturity of each cell type and must be read beside the cell-type ages; `sample_level` is a fitted clock, not an average of the cell-type ages. `consistency` is `None` at `level='sample'`.
- Pseudobulk reference: `estimate_maturity(reference=...)` accepts the output of `build_maturity_reference` directly (`reference_source=None`); `uns['sctidy']['maturity_reference']['kind'] == 'sctidy_maturity_reference_v1'` marks it, and `obs['n_cells']` (positive integers) is the cell count per unit for `min_cells` instead of the row count. Cell-level reference behaviour and the defaults are unchanged.
- `build_maturity_reference(reference, *, donor_column, age_column=None, donor_ages=None, cell_type_column=None, dataset_column=None, cell_type_map=None, min_cells=20, min_donors=3, species=None, level='cell_type', age_unit='days', source=None)` (`sctidy.stats.maturity_reference`, top-level export and `sctidy_object` method) builds one pseudobulk count row per (dataset, donor, cell type) unit (`level='sample'`: per donor with `cell_type='all'`) with `obs` columns `donor, cell_type, dataset, age, n_cells, total_counts`. Parameter names follow `estimate_maturity` (`*_column`, `age_unit`, `min_cells`, `source`, `cell_type_map`, `species` as in `update_gene_symbols`); `donor_ages` accepts a DataFrame (`donor`, `age`, optional `dataset`) or a `{donor: age}` mapping; `cell_type_map` accepts a global or per-dataset mapping and merges mapped labels by summing counts and cells; `level` names the unit level as in `estimate_maturity`. `obs_names` are `dataset|donor|cell_type`; `uns['sctidy']` registers `X` as counts and stores the parameters and the `datasets`/`summary` tables under `maturity_reference`.
- `plot_maturity(kind='samples')` draws one row per sample: cell-type ages as small points coloured by cell type with deterministic vertical offsets, clipped ages hollow, and the whole-sample clock from `result['sample_level']` (or from `estimates` for a `level='sample'` result) as a large dark point with its horizontal interval; a `level='cell_type'` result shows only the cell-type points (no average is computed).
- `plot_maturity_heatmap(result, *, cell_type_order=None, sample_order=None, annotate=True, show_calibration=True, title=None, axis_labels=True, figsize=None, show=True, save=None, dpi=300)` (`sctidy.stats.maturity_plotting`, top-level export) draws the `estimate_maturity` age estimates as a sample x cell type heatmap, display only. `cell_type_order`/`sample_order` match the `query_order`/`reference_order` naming of `plot_reference_similarity` and reuse the same validation (subset allowed, unknown or duplicate names raise `ValueError`); `annotate` and `show_calibration` are bool switches; `title`, `axis_labels`, `figsize`, `show`, `save` and `dpi` go through `_plot_output` as in the other plotting functions. Its input is an `estimate_maturity` result dict (not an object or table), so it is not a `sctidy_object` method and ends the chain.
- `estimate_reference_similarity(data, reference, *, sample_column=None, cell_type_column=None, source=None, reference_source=None, reference_cell_type_column='cell_type', reference_dataset_column='dataset', reference_n_cells_column='n_cells', min_reference_cells=20, min_query_cells=20, n_top_genes=2000, exclude_technical_genes=True, query_order=None, n_top_matches=5)` (`sctidy.annotation.reference_similarity`, top-level export and `sctidy_object` method) scores a query sample x cell type pseudobulk against a reference pseudobulk with Spearman similarity at the shared high-variance genes and returns a named dict (`similarity`, `sample_similarity`, `top_matches`, `sample_consistency`, `reference_support`, `genes`, `query_profile`, `reference_profile`, `parameters`); it writes no file. `query_order` only accepts a row-order subset, and duplicates, unknown names or an empty list raise `ValueError`.
- `annotate_by_similarity(result, support, *, dataset_column=None, lodo_column='lodo_confidence', tier_column='support_tier', compartment_column='compartment', strong_margin=0.02, moderate_margin=0.01, min_datasets=5, min_agree=0.5)` (`sctidy.annotation.reference_similarity`, top-level export) builds one annotation row per query cell type from the `estimate_reference_similarity` dict: `dataset_column=None` uses `n_datasets` when the support table has it, otherwise `datasets_ge20`, and raises `ValueError` when neither is present. `lodo_confidence`/`support_tier` are optional columns; when missing the output carries `None` and they take no part in the call, and `support_tier='exploratory'` is never `strong` (level3 has no maturity rule). It takes dicts/tables, so it has no `sctidy_object` method, unlike `estimate_reference_similarity`.
- `similarity_gene_set_sensitivity(result, *, sizes=(1000, 2000, 4000), default_size=None, exclude_technical_genes=None)` (`sctidy.annotation.reference_similarity`, top-level export) re-selects the similarity genes and recomputes the top-1 call for each size in `sizes`; `default_size` and `exclude_technical_genes` fall back to the values recorded in `result['parameters']` when left `None`, and `sizes` must be positive integers. It returns a long table (`same_top1_as_default`, `top1_stable_across_sizes` and related columns) and writes no file.
- `plot_reference_similarity(similarity, *, query_order=None, reference_order=None, highlight_best=True, annotate=True, title=None, axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300)` (`sctidy.annotation.reference_similarity`, top-level export) draws a supplied query x reference similarity DataFrame as a native matplotlib heatmap; it computes nothing (no similarity, scaling or implicit reordering; colour limits are symmetric around 0 from the displayed values, rounded outwards to 0.1). It takes a table, not an object, so it ends the chain and has no `sctidy_object` method.

## Maturity condition labels and summary tables in the result (2026-12-26, user request)

- `estimate_maturity(..., level='cell_type', condition=None, ...)` (`sctidy.stats.maturity`, top-level export and `sctidy_object` method): `condition` adds a trailing `condition` column to `estimates` and to `sample_level['estimates']` (`level='both'`) without changing the clocks. `None` uses the sample ids; a `Mapping` or `pandas.Series` `{sample: label}` maps samples to labels (samples missing from the mapping raise `KeyError`); a string names an obs column whose values must be non-missing and unique within each sample (otherwise `ValueError`); other types raise `ValueError`.
- The result dict gains `summary` (inserted before `return`, key order `estimates, signatures, calibration, validation, consistency, [sample_level,] query, summary`): `by_cell_type` (aged units grouped by `cell_type` x `reference_cell_type`: `n_units`, mean/sd/min/max age, mean/sd `index`), `overall` (whole-sample estimates with `sample, condition, n_cells, index, age, age_low, age_high, extrapolated`), `by_condition` (aged units grouped by `condition` x `cell_type` x `reference_cell_type`: `n_samples`, `n_units`, age summary, mean index) and `by_condition_overall` (aged whole-sample rows grouped by `condition`: `n_samples`, summed `n_cells`, age summary, `min_age_low`, `max_age_high`, integer `n_extrapolated`). All four are `None` when no reference is given; `overall` and `by_condition_overall` are `None` at `level='cell_type'`, and at `level='sample'` `overall` is built from `estimates`. Values are rounded to 2 decimals as in the notebook summary.

## Whole-sample clock sensitivity function (2026-12-26, user request)

- `sample_clock_sensitivity(data, *, reference, cell_type_map, exclude=(), condition=None, sample_column=None, cell_type_column=None, source=None, reference_source=None, reference_age_column=None, reference_donor_column=None, reference_batch_column=None, reference_cell_type_column=None, age_unit='days', min_cells=20, min_coverage=0.5, n_bootstrap=200, random_seed=0, key_added='maturity_sensitivity', baseline=None)` (`sctidy.stats.maturity`, top-level export and `sctidy_object` method) restricts the query to cells whose `cell_type_column` label is a key of `cell_type_map` minus `exclude` (unknown `exclude` names and an empty effective map raise `ValueError`; a string `exclude` is rejected) and runs `estimate_maturity(..., level='sample', cell_type_map=None)` on a copy. Returns the `estimate_maturity` dict (including `query` and `summary`) plus `warnings` and `comparison`; `comparison` is `None` without `baseline`, otherwise an inner join on `sample` with the baseline whole-sample estimates (`sample_level['estimates']` when present, otherwise `estimates`, one row per sample) and the sensitivity estimates: `sample, condition, n_cells_all_types, age_all_types, age_low_all_types, age_high_all_types, extrapolated_all_types, n_cells_sensitivity, age_sensitivity, age_low_sensitivity, age_high_sensitivity, extrapolated_sensitivity, delta_age` (sensitivity minus all types, rounded to 2 decimals) and descending age ranks `rank_all_types`, `rank_sensitivity` (int when no age is missing). `exclude` follows the notebook parameter name; `condition` matches `estimate_maturity`.

## Subcluster similarity heatmap plotting function (2026-12-26, user request)

- New `plot_subcluster_similarity(result, *, celltypes=None, reference_types=None, ncol=None, title=None, annotate=True, highlight_best=True, axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300)` (`sctidy.workflows.subcluster_annotation`, top-level export, no `sctidy_object` method) takes the dict returned by `annotate_celltype_subclusters`, draws one panel per cell type, and returns one `matplotlib.figure.Figure`. Default columns per panel are the reference types appearing in that cell type's `similarity_call`/`top2_ref_type` annotations, ordered by decreasing column maximum; `None` falls back to all columns. A shared symmetric colour limit is computed over all displayed panels; the row maximum among displayed columns is boxed.

## Multi-cell-type subcluster annotation and stored similarity matrices (2026-12-26, user request)

- `annotate_subclusters_by_similarity` now stores `similarity` (the selected resolution's subcluster-by-reference DataFrame) and `similarities` (`{column: DataFrame}` for every resolution column) in `uns['sctidy']['subcluster_annotation']` after `annotations` and before `states`; the returned object and other keys are unchanged.
- New `annotate_celltype_subclusters(data, *, groupby=None, celltypes, reference, support, ...)` (`sctidy.workflows.subcluster_annotation`, top-level export and `sctidy_object` method) calls `annotate_subclusters_by_similarity` per cell type with identical options, chains the objects, and returns one dict (`object`, `summary`, `annotations`, `resolution_summary`, `resolution_ari`, `cell_states`, `similarity`, `parameters`). `summary` has columns `celltype`, `n_cells`, `selected_resolution`, `selected_column`, `n_clusters`, `n_clusters_annotated`, `n_strong`, `n_moderate`, `n_weak`, `n_uncertain_cells`, `median_margin`, `max_margin`, `states_called`; `annotations` and `resolution_summary` gain a leading `celltype` column; `resolution_ari` holds upper-triangle pairs including the diagonal; `cell_states` is indexed by `cell_id` with `celltype`, optional `sample_id`, `subcluster`, `state`, `score`; `parameters` records all inputs. Unknown or duplicate `celltypes` and pre-existing output columns raise `ValueError` before any change.

## Similarity result dict merges annotation and sensitivity tables (2026-12-26, user request)

- `estimate_reference_similarity(..., support=None, sensitivity_sizes=None)` (`sctidy.annotation.reference_similarity`, top-level export and `sctidy_object` method): the two new optional keyword arguments append `'annotation'` (result of `annotate_by_similarity(result, support)` with default arguments) and `'sensitivity'` (result of `similarity_gene_set_sensitivity(result, sizes=sensitivity_sizes)`) after the existing nine keys, in that order; with neither given the returned keys are unchanged. The result stays one dict and no file is written.
- `plot_reference_similarity(similarity, ...)` accepts a `Mapping` holding a `'similarity'` DataFrame (the `estimate_reference_similarity` result dict) in place of a DataFrame; it uses that table without modifying the input and raises `ValueError` for other mappings or non-DataFrame values.

## Subcluster cell-type annotation returns one sctidy_object per cell type (2026-12-27, user request)

- `annotate_celltype_subclusters(data, *, groupby=None, celltypes=None, invert=False, reference, support, ...)` (`sctidy.workflows.subcluster_annotation`, top-level export and `sctidy_object` method) now returns a `sctidy_dict` keyed by the selected cell type strings in selection order: each value is a `sctidy_object` holding only that cell type's cells (input order), the original obs columns plus `<ct>_state`, `<ct>_state_subcluster` and `<ct>_state_score`, and its own `uns['sctidy']['subcluster_annotation']` record (with `similarity` for the selected resolution, `similarities` per resolution, `annotations`, `selected_column`, `resolution_summary`, `ari_matrix`, `parameters`, ...). `celltypes=None` keeps every label of `obs[groupby]` in appearance order; `invert=True` keeps the complement of `celltypes` (requires `celltypes`, an empty complement raises `ValueError`). The aggregate keys (`object`, `summary`, `annotations`, `resolution_summary`, `resolution_ari`, `cell_states`, `similarity`, `parameters`) and the `inplace` parameter are removed; `data` is never modified and the caller assembles summary tables from each object's record. Unknown or duplicate `celltypes` and pre-existing output columns raise `ValueError` before any change. The `uns['sctidy']` section is read and written through `sctidy.core._registry` (`SUBCLUSTER_ANNOTATION`).
- `plot_subcluster_similarity(result, ...)` now reads each panel from the `sctidy_object` values of that `sctidy_dict`: `uns['sctidy']['subcluster_annotation']['similarity']` and `['annotations'][selected_column]` (`selected_column` from the same record), which must contain `similarity_call` and `top2_ref_type`. The previous dict-of-tables input is no longer accepted; invalid records raise `ValueError`.

## Reference similarity consensus summary, reference order and maturity extras (2026-12-27, user request)

- `estimate_reference_similarity`: returns `cons_summary` after `sample_consistency` (columns `n_samples`, `n_top1_agree`, `worst_pooled_top1_rank`, `min_pooled_top1_score`, indexed by query cell type in `similarity` row order; NaN rows when `sample_consistency` is empty) and `sample_profile` after `reference_profile` (sample x cell type pseudobulk log1p(CPM) over all shared genes, `index.name='sample|cell_type'`, `columns.name='gene'`). With `support`, `reference_support` rows follow the support index order (listed reference types first, remaining types after); this order is the default `plot_reference_similarity` column order when the result dict is passed and `reference_order` is `None`.
- `estimate_maturity(..., markers=None, mapping_reason=None, similarity=None, support=None, lodo=None, sensitivity_exclude=None)` appends `mapping` (one row per query cell type: `query_cell_type, n_cells, reference_cell_type, mapping_reason, top1_ref_type, top1_score, top2_ref_type, top2_score, mapped_rank, mapped_score, mapped_n_datasets, lodo_confidence, lodo_mae_days, lodo_baseline_mae_days, lodo_spearman`), `markers` (marker gene evidence: `query_cell_type, gene, query_log1p_cpm, top1_ref_type, top1_ref_log1p_cpm, mapped_ref_type, mapped_ref_log1p_cpm`) and `sensitivity` (the `sample_clock_sensitivity` dict with `exclude=sensitivity_exclude` and the current result as `baseline`) after `summary`; each is `None` without its inputs. `markers` requires `similarity`; `similarity` and `support` are also used for the mapping table. The result keys stay one dict and no file is written.

## Subcluster stability selection, level-3 state annotation and plotting additions (2026-12-25, user request)

- `default_resolution` on `find_subclusters` and `rerun_subclustering` (default `None`): a positive number selects the resolution column matching that resolution (within 1e-10) and `'stability'` selects the stability-centre column, the resolution with the highest median pairwise adjusted Rand index among the resolution columns (ties go to the later column; at least three resolution columns and at least two clusters are required). The selected column becomes the active identity (`uns['sctidy']['defaults']['idents']`) and the choice is recorded in `uns['sctidy']['subcluster']['resolution_selection']` (`method` `'stability'` or `'resolution'`, `selected`, `selected_resolution`, `n_resolutions`, and for stability `median_ari` and the `ari_matrix`); `None` leaves the identity as before and writes no selection record. `find_subclusters` gained the parameter; `rerun_subclustering` already had it and now accepts `'stability'`.
- `annotate_subclusters_by_similarity(data, *, groupby=None, groups, reference, support, ..., default_resolution='stability', ..., state_column=None, subcluster_column=None, score_column=None, inplace=False)` (`sctidy.workflows.subcluster_annotation`, top-level export and `sctidy_object` method) is the fixed level-3 workflow: it calls `rerun_subclustering` on the target groups, scores every resolution column with `estimate_reference_similarity` and `annotate_by_similarity`, and writes the default resolution result back to the full object as three obs columns: `<target>_state` (the subcluster's `similarity_call` when `call_confidence` is `strong` or `moderate`, otherwise `'uncertain'`), `<target>_state_subcluster` (the subcluster label) and `<target>_state_score` (per-cell signed margin: rank correlation with the called state minus that with the runner-up state). Non-target cells are missing; the column names may be overridden and must be distinct, nonempty and absent from `obs`. The record `uns['sctidy']['subcluster_annotation']` holds `groupby, groups, target_label, state_column, subcluster_column, score_column, selected_column, selected_resolution, resolution_selection, resolution_summary, ari_matrix, annotations, states, n_cells, n_genes, parameters, reference`. It follows the single-result rule: it returns the object only and writes no file.
- `plot_maturity_by_condition(result, *, condition=None, ncol=3)` (`sctidy.stats.maturity_plotting`, top-level export) draws estimated ages coloured by condition in one facet per cell type with a mean bar per cell type x condition; `condition` accepts `None` (sample id), a mapping or `pandas.Series` of `{sample: condition}` or the name of an existing `estimates` column. It returns one plotnine ggplot object and has no `sctidy_object` method.
- `plot_reference_workflow_flowchart(*, panels=None, figsize=(16.0, 10.0), font_size=9.4, title_font_size=10.4, footer=None, show=True, save=None, dpi=300)` (`sctidy.plotting.flowchart`, top-level export) draws the generic method-level four-panel flowchart in a two-column layout; `panels` accepts 2, 4 or 6 mappings with `num`, `title`, `subtitle`, `boxes` and optional `color`, and `footer` accepts a string (`''` draws none). It returns one matplotlib Figure, writes a file only when `save` is given, and has no `sctidy_object` method.

## Level-3 state pseudobulk reference builder (2026-12-25, user request)

- `build_state_reference(data, *, state_map, dataset_column='dataset', donor_column='donor', label_column='author_label', compartment=None, age_column=None, source=None, min_cells=20, validate=True, n_top_genes=2000, exclude_technical_genes=True, min_datasets_validated=3, min_units_validated=6, min_datasets_exploratory=2, min_units_exploratory=2, lodo_high_donor=1.0, lodo_high_dataset=1.0, lodo_medium_donor=0.75, lodo_medium_dataset=0.5)` (`sctidy.annotation.state_reference`, top-level export and `sctidy_object` method) builds one pseudobulk count row per (dataset, donor, state) unit from `state_map` `{(dataset, author_label): state}`; labels mapped to the same state are merged. Units below `min_cells` or whose donor has no age (`age_column`, one age per (dataset, donor)) are dropped and listed in `excluded` with reason `below_min_cells` or `missing_age`. `obs_names` are `dataset|donor|state`; `uns['sctidy']['state_reference']` records the parameters, states, datasets, summary and support tables. Support tier: `validated` at `min_datasets_validated`/`min_units_validated`, `exploratory` at `min_datasets_exploratory`/`min_units_exploratory`, else `insufficient`. LODO: with `validate=True` each unit is scored against the remaining units with `estimate_reference_similarity` holding out each donor and then each dataset (a fold leaving fewer than two states is listed in `skipped`); per-state accuracy gives `lodo_confidence` `high` at `lodo_high_*`, `medium` at `lodo_medium_*`, else `low`. Returns a dict (`reference`, `support`, `lodo`, `excluded`, `parameters`); it ends the chain as a result dict (no further method) and writes no file.

## Cross-dataset author-label harmonization (2026-12-25, user request)

- `harmonize_author_labels(data, *, dataset_column='dataset', label_column='author_label', parent_column=None, source=None, min_cells=20, max_cells_per_label=500, random_seed=0, features=None, min_auroc=0.8, min_purity=0.8, max_dense_bytes=4294967296)` (`sctidy.annotation.label_harmonization`, top-level export and `sctidy_object` method) proposes unified cross-dataset level-3 states and returns a dict (`mapping`, `clusters`, `matches`, `auroc`, `state_map`, `parameters`) whose `state_map` feeds `build_state_reference`. Missing labels (`pd.isna`, blank, literal `'nan'`/`'None'`) are dropped; dataset labels must be non-empty and free of `'|'`. With `parent_column`, labels are compared only within their dominant parent and labels with dominant-parent fraction below `min_purity` get status `mixed_parent` (no non-missing parent: `missing_parent`); pairs below `min_cells` get `insufficient_cells`. Eligible pairs are subsampled to `max_cells_per_label` cells with one `numpy.random.default_rng(random_seed)` in global sorted `(dataset, label)` order, and each parent group runs `run_metaneighbor(..., symmetric_output=False, one_vs_best=False)`; a dataset with a single eligible label has no within-study contrast (its test row is NaN and its raw train column is a constant 0.5), so both are masked to NaN and its labels stay `single_dataset`. Cross-dataset pairs are scored by the minimum of the non-NaN directions (`n_directions`), and clusters form by deterministic complete-linkage greedy merging in `(-score, a, b)` order requiring every cross-cluster pair at `min_auroc` and at most one label per dataset per cluster; states are named `state_1`, ... by `(-n_datasets, -n_cells, first_name)`. It ends the chain as a result dict and writes no file.
