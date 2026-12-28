# API semantics notes

All plotting functions use the global default categorical palette `hue` (`scales::hue_pal()`, changeable with `set_default_palette`, e.g. `'topic_regulatory'`) by default for discrete group colours, including clusters, states, cell types, samples and batches. Continuous colour scales (including viridis gradients) and semantic colours such as outlier, direction, clipped and significance colours are unchanged. Explicit user-supplied colour values continue to override the defaults.

`plot_umap`, `plot_dotplot`, `plot_sc_violin`, `plot_spatial`, `plot_clustree_overlay`, `plot_clustree`, `plot_composition`, `plot_cell_type_percentage` and `plot_qc_overview` display once by default. Use `show=False` to suppress display and `save='figure.png'` to export one file before display. The original plotnine object remains editable. `figsize=(width, height)` sets the whole figure in inches, including QC panels. `dpi=300` applies only to export. Without an override QC uses 4.4 inches per panel plus one inch for a batch legend and a height of 4.6 inches.

`axis_labels=False` hides axis titles, tick text and tick marks. The clustree resolution axis still requires `show_axis=True`. `legend_position` accepts right, left, top, bottom or none and moves only visible guides, including the last QC batch guide. `plot_spatial(legend_position=None)` keeps continuous Visium legends at the top and categorical or fallback legends on the right. Explicit `'right'` moves visible Visium legends to the right. UMAP retains its top legend default. `title` adds one heading above the whole multi-panel UMAP without replacing feature titles. For violins it applies to single panels only. See [FUNCTIONS.md](FUNCTIONS.md) for individual signatures and other plotting modules.


`plot_embedding`, `plot_feature`, `plot_topic_regulatory_map`, `plot_cellrank_result`, `plot_annotated_heatmap` and `plot_cellphonedb_interactions` display once after optional export. Use `show=False` to suppress display. `save` takes an image path except for CellRank, which writes `terminal_states.png` and `fate_probabilities.png` in a directory. CellRank displays its two plots as one combined figure; ending a cell with one entry of the returned dict displays only that entry. `dpi` defaults to 300 for export. `figsize` overrides the default in inches. `axis_labels=False` hides axis text and ticks. `legend_position` accepts right, left, top, bottom or none where a legend or colorbar exists. `title` accepts text or, for CellRank, titles keyed by figure name. Embedding `color_values` supports partial categorical mappings or ordered colors. Feature `expression_colors` overrides `cmap` and `expression_range` clips only the display.

Cross-cutting behaviour of selected interfaces (defaults, inplace/overwrite, verbs, routes). Public
signatures are defined by the AST-generated [manifest](api_manifest.json); every public function is
documented in [FUNCTIONS.md](FUNCTIONS.md).

Covered interfaces: UCell, manual annotation, exact barcode transfer, and RCTD default to `overwrite=True`; overwrite does not control inplace. New: `sc_annotation.annotate_clusters` (R original/unassigned rule), `monocle2_differential.add_monocle2_custom_group` (State mapping), `monocle3_trajectory.map_umap_to_monocle3` (cell_id/UMAP_1/UMAP_2 CSV) and `sc_qc.add_qc_metrics` (hsa/mm pattern percentages); each has a PascalCase alias for the same function. CSV input takes the intersection by default and follows the input cell order; inplace requires full coverage and keeps other reductions. The facet parameter for UMAP/QC/Monocle3 is `facet_n_columns`; the panel-grid parameter for UMAP/spatial is `plot_n_columns`. The old n_columns compatibility parameter is not kept. The AST [manifest](api_manifest.json) is the authority for public signatures.

For common entry points, per-function checks of source/scale, return type, default copy and inplace identity, overwrite/errors, seed propagation and backend are in [COMMON_API_SEMANTICS.md](COMMON_API_SEMANTICS.md), with actual signatures and a [linear synthetic tutorial](../examples/common_api_semantics_linear.py). That table is a contract for a limited set of entry points; it is not a review of the whole repository API. Public signatures were not changed.

## Tidy verbs on sctidy_object metadata

`sctidy_object.metadata`/`obj["col"]` and dplyr/Seurat-style `filter`, `arrange`, `select`,
`select_features`, `mutate`, `subset`, `fetch`, `count`, `group_by`, `summarise`,
`slice_head`, `slice_sample`, `distinct`, `rename`, `join`, `separate`, `unite` (methods, and pipeline functions
with the `col_*` selectors, the `col` column reference, the `row_*` matchers and the value functions `case_when`,
`recode`, `coalesce`, `str_c`, `n` in `sctidy.core.verbs`). The same functions accept pandas
DataFrames and form the DataFrame toolkit, together with the DataFrame-only `bind_rows`,
`pivot_longer` and `pivot_wider`. Non-mutating
by default; `inplace=True` returns the same wrapper. Semantics (NA handling, `@var`,
`drop=` exclusion, embedding naming, fetch ambiguity, `count(prop=True)`, `by=`,
`drop_levels`, join checks) and the R → scTidy cheat sheet: [TIDY_VERBS.md](TIDY_VERBS.md).

## Native CellChat DB import and bounded selection

`communication.cellchat.import_cellchat_db(*, species, metadata, tables=None, directory=None)`
imports explicit official native tables without downloads or R runtime analysis.
`select_cellchat_resource(data, *, database, source=None, groupby=None, species=None, min_pct=0,
log_fc_cutoff=0, p_value_cutoff=0.05, only_pos=True, variable_both=True, do_fast=False,
design='one-versus-rest', max_memory_bytes=512 * 1024 ** 2)` implements the pinned slow
Wilcoxon branch on declared natural-log1p expression, with gene/LR evidence audits.
`infer_cellchat_native(data, *, selection, source, groupby, species, **kwargs)`
bridges selected native LR/cofactor groups to the existing RNA score path while
scaling by all DB signaling genes. Existing flattened estimator is unchanged.
`flatten_cellchat_db(database, *, pathways=None, genes=None)` turns an imported database
(optionally a few pathways, restricted to the measured genes) into the flattened `resource`
table of `infer_cellchat_communication`, resolving complexes and cofactors the way
`infer_cellchat_native` does.
`communication.cellchat_plotting.plot_cellchat_communication_dotplot(communication_table, ...)`
draws such a long table as source -> target x interaction dots (colour = probability,
area = -log10(p) capped at `max_neg_log10_p`, p = 0 floored at the smallest double);
rows with missing probability or p-value are dropped with a warning. It plots an
existing table and does not infer, filter by significance or save.
Pinned schemas, versions, unsupported branches, budget and source/installed example
boundaries: [CELLCHAT.md](CELLCHAT.md). Not full CellChat compatibility.

## Expression table to matrix

`bulk_limma.as_expression_matrix(expression_data, gene_column=0,
log_transform=False)` ports r_scripts `as_expression_matrix.R`: a gene-ID column
plus finite numeric sample columns become a new genes × samples float DataFrame,
order preserved, optional log2(x+1) on non-negative values. `gene_column` is a
name or **0-based** position (R: 1-based); float/bool gene IDs are rejected.
R oracle (sourcing the original script): relative error ≤4e-16.

## Explicit continuous-expression limma design

`bulk_limma.run_bulk_limma_design(expression_data, design, contrasts, *,
log_transform=False, log2_fc_cutoff=np.log2(1.5), p_value_cutoff=0.05,
p_value_column='fdr')` fits labelled genes × samples continuous expression
with caller-supplied samples × coefficients and coefficients × named comparisons.
Batch/numeric covariates, patient fixed effects and explicit interaction columns
enter one native OLS/contrast/eBayes chain. Exact axes, finite numeric values,
backend QR full rank and positive residual df are required. No inference from
sample names, formula parsing, TMM/voom/filtering, mixed effects, mutation or saving.
One dict returns comparison tables/plots, moderated fit, labelled coefficient
estimates/design/contrasts, residual df and provenance; no expression duplication.
Contract and R limma 4.0.0 synthetic evidence: [BULK_LIMMA.md](BULK_LIMMA.md);
runnable [example](../examples/bulk_limma_design_example.py). Existing limma
entry signatures and semantics are unchanged.

## Native general-design glmGamPoi

SCT `predictors` (glmGamPoi/nb_theta_given) and `nonreg_predictors` (four native
entries) accept explicit pandas categorical columns with deterministic treatment
contrasts, declared category order and first-level reference. Missing/unused or
one-level factors and full/library/sampled rank deficiency reject before fit;
actual schema is stored in `categorical_design` metadata. Categorical regularized
terms require `as_is=True` or `return_corrected_umi=False`, matching pinned R's
rejection of categorical median correction. Numeric-only paths are unchanged.
The four native SCT entries expose `batch_column=None`: an explicit categorical column
activates `~ (log_umi + predictors):batch + batch + 0`, with per-batch free depth
slopes even for offset/v2. Full and sampled library designs are preflighted before
any fit; original source depth, exact IDs and declared levels are preserved.
Fixed-control raw combinations and unsafe regex batch labels are rejected.
Regularization-only local exclusion/slope overrides never alter earlier sampling
or raw fits. One copied AnnData is returned, without default saving. Default R
raw stopping parity and entire upstream compatibility are not claimed. There is
no general formula parser; see [SPATIAL_SCT.md](SPATIAL_SCT.md).


`from _sct_glmgampoi_model import fit_glmgampoi` exposes native glmGamPoi
stages (1.18.0 source, validated against 1.26.0) for genes × cells counts and an explicit full-rank numeric design.
Returns one named dict with coefficients, raw NB alpha, initial/final Mu,
optional NB trend and separate QL shrinkage, axes and failure diagnostics.
`size_factors=False` prevents implicit duplicate depth correction. Formula,
ridge and subsampling are unsupported. Public SCT integration is exposed as
`spatial_sct.sctransform_glmgampoi(adata, *, source, library_column, predictors, covariates, random_seed, min_cells=5, n_cells=None, n_genes=2000, theta_regularization="od_factor", bw_adjust=3, min_variance="umi_median", res_clip_range=None, scale_factor=None, nonreg_predictors=(), do_regularize=True, exclude_poisson=True, residual_type='pearson', return_corrected_umi=True, as_is=False, do_round=True, do_pos=True, gmean_eps=1, use_geometric_mean=True, use_geometric_mean_offset=False, fix_intercept=False, fix_slope=False, batch_column=None)`. All three native entries expose these abundance switches: full-library geometric (positive finite epsilon) or arithmetic gene abundance drives actual density sampling and SCT regularization, never cell exposure. Epsilon is inactive for arithmetic abundance. Geometric offset requires an explicit fix flag and uses source eps=1. Either flag in glmGamPoi selects genuine fixed-Mu CR raw fitting; offset/v2 retain their raw estimator. Requested fixed coefficients replace smoothed values after Poisson replacement. Without smoothing these replacements are inactive. Additional regularized predictors with fix flags are rejected. `sctransform_nb_theta_given(adata, *, source, library_column, predictors, covariates, random_seed, theta_given, ...)` uses the same bounded options and requires an exact gene-keyed numeric Series/mapping (positive finite or +Inf). Its raw NB mean keeps theta fixed without alpha trend/QL; optional SCT regularization subsequently smooths theta. No R/MASS/Poisson failure fallback. See [SPATIAL_SCT.md](SPATIAL_SCT.md). 
All three native glmGamPoi SCT entries expose these options plus distinct numeric `nonreg_predictors`: full-cell fixed-theta NB with regularized logMu offset, separate coefficients/status, not OLS. Residual means combine both predictors; correction target means use regularized coefficients only. All three also accept `do_regularize=True, exclude_poisson=True`: disabling regularization fits all sampled-detection-eligible genes without SCT smoothing and forces effective n_genes=None; disabling exclusion includes Poisson candidates with the source fitted-mean theta cap. v2 overrides exclusion to TRUE and records requested/effective controls separately. See SPATIAL_SCT.md. They also expose `residual_type='pearson', return_corrected_umi=True, as_is=False, do_round=True, do_pos=True`. Deviance/none require explicit correction=False; none skips output layers and rejects OLS/explicit clipping. Correction inverts unclipped Pearson at median or per-cell regularized targets, then optional rounding/nonnegative bounding; signed/fractional derived values are not raw counts. Deviance has an explicit finite Poisson limit where pinned R gives nonfinite values. See SPATIAL_SCT.md for ordering, masks and numerical differences; upstream option coverage remains incomplete.
It returns one copied AnnData through residuals and corrected UMI: `predictors`
are regularized numeric NB latent variables with a free log10-depth slope;
`covariates` enter only post-clipping OLS. Actual uniform cell/inverse-density
gene sampling feeds fitting, followed by full-input eligible-gene regularization
and full-cell outputs. `sctransform_glmgampoi_offset` has the same budgets;
`sctransform_v2` defaults to 2000 for both budgets. Explicit Python None means
all, including v2 (unlike R v2 NULL). Libraries have local SHA256-label/PCG64
seed streams, not bitwise R streams; no runtime R or automatic saving. Corrected UMI uses the median of
every NB latent variable. Contract, coordinate-stable upstream equivalent and
default-R numerical limitations: [SPATIAL_SCT.md](SPATIAL_SCT.md).
The four native glmGamPoi SCT entries take `max_dense_bytes=4294967296` instead of
the former 1,000,000-entry output / 100,000-entry library budgets (48 bytes per
spot-gene entry, checked before fitting; never changes numbers).

## Seurat SCTransform facade

`sc_sctransform.run_sctransform(data, *, source, library_column=None, n_cells=5000,
n_genes=2000, min_cells=5, n_top_genes=3000, variable_features_rv_th=1.3,
clip_range=None, do_correct_umi=True, do_center=True, do_scale=False,
vars_to_regress=None, conserve_memory=False, residual_features=None,
return_only_var_genes=True, random_seed=1448145, key_added='sct',
max_dense_bytes=4294967296, chunk_size=None, inplace=False, overwrite=False)`
reproduces Seurat 6.0.1 `SCTransform(vst.flavor = "v2")` for one counts layer
(sctransform 0.4.3, glmGamPoi 1.26.0 reference), with R-stream step-1 cell/gene
sampling and the Seurat C++ output kernels. It returns one copied AnnData (or
sctidy_object; `inplace=True` returns the input) with `layers['<key>_counts']`
(corrected counts), `layers['<key>_data']` (log1p), `obsm['<key>_scale_data']`
(variable features only by default), `var['<key>_*']` gene attributes and
`uns['sctidy']['sctransform'][key]`. `chunk_size` and `max_dense_bytes` are
execution parameters (bitwise-invariant results). Unsupported Seurat options
and multiple libraries raise. `sctidy_object.run_sctransform(...)` delegates. Details,
rename table and validation: [SPATIAL_SCT.md](SPATIAL_SCT.md).

## Native spatial SCT (explicit nb_offset fallback)

`spatial_sct.sctransform_nb_offset(adata, *, source, library_column, covariates, random_seed, min_cells=5)` returns one independent AnnData, preserving X/counts and metadata, with residual and corrected-UMI layers. Native sctransform 0.4.3 explicit nb_offset-compatible estimator, not glmGamPoi; no R runtime, random subsampling, automatic PCA or saving. `spatial_sct.sctransform_nb(...)` is the bounded free-slope `method='nb'` counterpart: MASS glm.nb-style alternating IRLS/theta.ml with log10(depth), SCT od_factor regularization, and explicit NumPy/IRLS differences. Neither implements glmGamPoi, v2, subsampling or GAM. Full semantics and limits: [SPATIAL_SCT.md](SPATIAL_SCT.md).

## Native RCTD (bounded full/doublet/multi modes)

`spatial_deconvolution.run_rctd` accepts explicit reference/spatial raw-count sources,
reference labels, coordinate key and one capture library.
`run_rctd_list` applies it to several slices that share one reference: it intersects the
slices' features (and any `genes`, in its order) into one gene set, takes one library per
slice (given or inferred when a slice holds exactly one), fits each slice independently with
the same seed, and returns a slice-name -> result dict. Slices are never pooled. It returns one named dict,
never changes inputs, saves files or calls R. Full-mode weights are nonnegative but
not normalized; doublet/multi weights are normalized restricted fits with search
and classification diagnostics. Excluded spots have NA. Official singlet is a
doublet classification, not a separate fitting mode. Search options are
`max_multi_types=4`, `confidence_threshold=5.0`, `doublet_threshold=20.0`.
Regression counts above 1000 per gene/spot are truncated to 1000 inside the non-bulk
likelihood/IRWLS fits exactly as spacexr 2.2.1 (`K_val`); bulk fit, platform factors,
UMI totals and filters use raw counts. `fit` records `count_cap` and `truncated_*`.
`max_dense_bytes=800_000_000` (bytes; 8 per float64 element) bounds only what is densified: the common-gene
filters and bulk use the sparse matrix, and only spots x marker-genes are made dense
(plus the feature-by-type and type-by-type summaries). It is an execution guard:
results are bit-identical for every value that does not raise.
Contract, numerical oracle deviations and runnable example: [SPATIAL_RCTD.md](SPATIAL_RCTD.md).

STARsolo plan/run accept `samtools='samtools'`; the `samtools` argument of `fastq_to_object` is passed through to the STARsolo BAM quickcheck, indexing and idxstats checks. The signature list and `docs/api_manifest.json` are generated with `scripts.source_inventory.inventory()`.

Independent modules. The lists below are generated from local AST definitions and checked by an inspect regression test. Imported functions and classes (such as get_expression in DE, check_sample_design in paired) are not APIs re-exported by that module. Private underscore names and implementation constants such as HVG_COLUMNS are not scientific APIs.

Parameter roles: sample_column selects a column in obs/the sample table, while sample_id is the pseudobulk sample identifier field; groupby is the cell grouping column, while group is one exact group value for DE; features is a display request, while feature_ids selects along the matrix axis; layer is the write target of normalize, while source is the read source; reduction is the neighbors input representation (obsm['X_<reduction>']), while neighbors_key is the input graph configuration for UMAP/Leiden.

## CellPhoneDB statistical (independent interface)

```python
run_cellphonedb_statistical(data, *, source, groupby=None, species, counts_data, database_zip, n_permutations=1000, threshold=0.1, p_value_cutoff=0.05, n_jobs=1, random_seed=42, max_memory_bytes=None)
```

Defined in `sc_cellphonedb`; human only, local database only. source explicitly selects X/layer/raw (raw uses its own gene axis).
An existing `log1p_normalized` registration is required; no normalization is performed. The native return value and the four support tables are kept in full.
Not connected to the facade/pipeline. Statistics are computed in memory by `sctidy.communication._cellphonedb_native`, a native port of CellPhoneDB 5.0.1 (cellphonedb is not imported; oracle tests match bit for bit; this release supports only n_jobs=1). No temporary or final result files are written.
When CPDB 5.0.1 has no active TF, the two empty CellSign results can be the `pd.DataFrame` **class object** as a sentinel rather than an instance.
`max_memory_bytes` is in bytes. It is a lower bound for a single matrix, checked before scanning; it is not a hard RSS limit.
The native uncorrected p-values are not FDR; permuting cell labels is not inference over biological replicates. The categorical shuffle matches the upstream RNG sequence,
and upstream warnings are kept. This does not claim that the full permutation distribution or any biological conclusion has been validated.
`tidy_cellphonedb_interactions(significant_means, *, separator='|')` turns the native wide significant_means table into a long DataFrame of significant interactions (NaN/0 dropped); `plot_cellphonedb_interactions(interactions, *, top_n=20, ax=None, title=None, axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300)` returns a plotnine `ggplot` bar chart of the top_n interactions with the largest mean (the supplied Matplotlib `Axes` when `ax` is given). Both are ports of py_scripts `tidy_significant_interactions` / `plot_cpdb_interactions`; both preserve their input.
See [CELLPHONEDB.md](CELLPHONEDB.md).

## Feature CV (read-only descriptive statistics)

```python
feature_cv(data, *, source, feature_ids=None, max_values=1000000, invert=False)
```

Defined in `feature_statistics`; in-memory AnnData/sctidy_object only; explicit X/layer/raw (raw has its own feature axis). Returns a single table `feature_id/n_observations/n_valid/mean/sd/cv/status`. SciPy variation uses ddof=1 and ignores NA; valid zeros are counted. CV is NaN for zero mean or fewer than two valid values; a negative mean keeps the signed CV and is flagged negative_mean. The budget is checked before any matrix scan/copy; CSR/CSC are densified only one feature at a time within bounds. The object is not modified, and nothing is saved or plotted automatically. Cell-level results only describe heterogeneity; they are not inference over biological replicates. See [FEATURE_STATISTICS.md](FEATURE_STATISTICS.md).

## Basic input check

```python
check_sc_input(data, *, source=None, sample_column=None, library_column=None, gene_symbol_column=None, species=None, cell_calling='unknown')
```

`sc_input` returns a native pandas issue table with fixed columns `severity/check/message/n_affected`. It only reads native AnnData or sctidy_object; it does not infer counts and does not run QC/annotation/doublet detection. `sctidy_object.check_sc_input` forwards to the same implementation. Full issue semantics: [SC_INPUT_CHECK.md](SC_INPUT_CHECK.md).

## Offline gene ID and MGI homology conversion

```python
convert_gene_ids(ids, *, db_path=None, species, from_type='auto', strip_ensembl_version=True, target_species=None, orthology_db_path=None)
map_gene_ids(ids, *, from_type, to_type, species, db_path=None)
build_gene_homology_db(homology_path, crossrefs_path, phenotype_path, db_path, *, manifest_path, overwrite=False)
```

Both are defined in `gene_annotation_db`. `species` is required and always means the input species (`'human'` or `'mouse'`; Ensembl IDs of the other species raise); `target_species` is `None` or the other species, and an error is raised if it equals `species`. By default (same species) the original candidate table and attrs are returned; across species the function returns the target SYMBOL, native SYMBOL, stable identifier, MGI group key and within-group cardinality, keeps duplicate inputs and all candidates, and does not modify AnnData. See [GENE_HOMOLOGY.md](GENE_HOMOLOGY.md). The old public query names were removed with no compatibility aliases. `map_gene_ids` converts between SYMBOL/ENSEMBL/ENTREZID/UNIPROT (via Entrez GeneID; UNIPROT is reviewed/Swiss-Prot only) and returns a long `from_id`/`to_id` table. ENSEMBL input has its `.version` suffix removed before lookup. An unmapped ID keeps one row with a missing `to_id` and gives one warning. See [GENE_ANNOTATION_DB.md](GENE_ANNOTATION_DB.md).

## Gene positions and genes by chromosome

```python
add_gene_positions(data, *, gtf, gtf_key, gene_column=None, overwrite=False, inplace=False)
genes_on_chromosomes(data, chromosomes, *, column='chromosome')
sex_genes(*, species, gtf=None, gene_key='gene_name')
```

- Both are defined in `gene_positions`. `add_gene_positions` reads the `gene` records of a local GTF (plain or gzip; no download, no derivation from transcripts or exons) and writes `var['chromosome']`, `var['start']`, `var['end']`, `var['strand']`, which `run_infercnv` reads directly. Matching is exact on `gtf_key='gene_id'` (Ensembl version suffix ignored) or `'gene_name'`, against `var_names` or `var[gene_column]`. Unmatched genes and genes whose key occurs in more than one record stay missing and are counted in one UserWarning; `uns['gene_positions']` records the GTF path, key and counts. Use the GTF of the reference the counts were made with: on the README PBMC demo (an older 10x reference) the 2024-A GTF leaves 11,065 of 33,538 gene names unmatched.
- `genes_on_chromosomes` returns a plain list of `var_names` on the requested chromosomes, in `var` order; names are compared exactly and an absent chromosome gives a warning listing the available ones. For a mixed-sex integration: `select_highly_variable(..., exclude_genes=genes_on_chromosomes(obj, 'chrY') + ['XIST', 'TSIX'])`.
- `sex_genes` returns chrY genes plus `XIST`/`TSIX` (`Xist`/`Tsix` for mouse) without needing positions in `var`. `gtf=None` (default) uses the built-in lists from 10x refdata-gex-GRCh38-2024-A (GENCODE v44 / Ensembl 110, 139 genes) and refdata-gex-GRCm39-2024-A (GENCODE vM33 / Ensembl 110, 735 genes), regenerated with `scripts/build_sex_gene_list.py` and recorded with file SHA-256 in `sctidy.core._sex_genes_data.SEX_GENE_SOURCES`; a `gtf` path applies the same rule to that file (GENCODE `_PAR_Y` copies skipped). Genes of the list absent from a dataset are ignored by `exclude_genes` with one warning: `select_highly_variable(..., exclude_genes=sex_genes(species='human'))`.

## Feature annotation (basic workflow step 2)

```python
annotate_sc_features(data, *, species=None, from_type='auto', strip_ensembl_version=True, qc_feature_sets=None, overwrite=False, inplace=False)

```

`sc_features` returns AnnData/sctidy_object of the same type as the input; `sctidy_object.annotate_sc_features` forwards to the same implementation. It writes only the five main var columns and the latest provenance. By default it returns an independent copy; inplace keeps the AnnData reference. It uses only the internal SQLite in the module directory, and the species comes from `species=`, the object record (`set_species`) or its Ensembl IDs. IDs come from the original var_names; other columns are not inferred and IDs are not changed. Semantics for ambiguous and many-to-one labels and the 1/0/NA meaning of the float64 QC flags are in [SC_FEATURE_ANNOTATION.md](SC_FEATURE_ANNOTATION.md). Low-level database-building/query maintenance tools: [GENE_ANNOTATION_DB.md](GENE_ANNOTATION_DB.md). The GTF/DataFrame/symbol-column/high-level explicit database path entry points were removed. check_sc_input semantics are unchanged, and no per-cell QC is run.

## UCell scoring

```python
add_ucell_score(data, *, signatures, source='X', max_rank=1500, ties_method='average', missing_genes='impute', chunk_size=500, w_neg=1.0, suffix='_UCell', n_jobs=1, overwrite=True, inplace=False, store_ranks=False, ranks=None)
score_ucell_bulk(expression, *, signatures, gene_column=None, sample_metadata=None, sample_column='sample_id', groupby='groups_', max_rank=1500, ties_method='average', missing_genes='impute', chunk_size=500, w_neg=1.0, suffix='_UCell', n_jobs=1, store_ranks=False, ranks=None, overwrite=True)
```

Thin adapter over a vendored pyUCell 0.8.0 CPU backend. The backend is patched for R UCell parity: zero tie blocks get R frankv ranks when `<= max_rank`, and scores are computed in float64. It validates finite nonnegative expression, exact unique IDs, and `GENE+`/`GENE-` signature semantics; selects `X`, an existing layer, or `raw` (using raw's own feature axis). Scores are written through an isolated temporary AnnData, preserving the selected source and all unrelated metadata. CPU execution uses `device='cpu'`; negative scores are clipped to zero by the upstream backend. Default output is an independent object; `inplace=True` preserves the input container reference. Optional `store_ranks=True` stores an official genes×cells CSR record in `uns['ucell_ranks']`; `ranks=record` explicitly reuses strictly ordered axes and matching ranking metadata, never authenticating expression identity. Both rank paths require `n_jobs=1`, honoring `chunk_size` for official cell-block calls. Bulk returns the unchanged three-table dict unless `store_ranks=True` adds a `ranks` field; never returns AnnData. `overwrite` also controls object rank-storage collisions. See [UCELL_SCORING.md](UCELL_SCORING.md).

## CNV inference (infercnvpy)

```python
run_infercnv(data, *, source='X', reference_column=None, reference_categories=None, reference=None, lfc_clip=3, window_size=100, step=10, dynamic_threshold=1.5, exclude_chromosomes=('chrX', 'chrY'), chunk_size=5000, key_added='cnv', calculate_gene_values=False, n_jobs=1, overwrite=False, inplace=False)
score_cnv(data, *, groupby, reduction='cnv', key_added='cnv_score', overwrite=False, inplace=False)
score_ithgex(data, *, groupby, source='X', key_added='ithgex', overwrite=False, inplace=False)
score_ithcna(data, *, groupby, reduction='cnv', key_added='ithcna', overwrite=False, inplace=False)
```

Defined in `sc_cnv`. Thin adapters over a vendored infercnvpy 0.6.1 backend (`_vendor/infercnvpy`, BSD-3-Clause); the external infercnvpy is a test oracle only and results equal it exactly on identical inputs. Genomic positions must already be in the selected source's var (`chromosome`/`start`/`end`; nothing is downloaded); only `chr*` chromosomes except `chrM` are smoothed. `run_infercnv` writes `obsm['X_<key_added>']` (cells x windows CSR), `uns[key_added]['chr_pos']` (int window offsets) and optionally `layers['<key_added>_gene_values']`; the score functions write one float64 `obs[key_added]` column (per-group value for every cell; ITHGEX/ITHCNA give NaN for groups with < 2 cells). Same-type copy by default, `overwrite=False` rejects collisions, h5ad round-trip safe, `n_jobs=1` only. The noise threshold is per `chunk_size` cell chunk, as upstream. Upstream-to-scTidy name mapping: [CNV_INFERENCE.md](CNV_INFERENCE.md).

## BANKSY spatial features (pybanksy)

```python
build_banksy_matrix(data, *, source, coordinate_key, lambda_value, n_neighbors=15, nbr_weight_decay='scaled_gaussian', max_m=1)
```

Defined in `spatial_banksy`. Thin adapter over a vendored pybanksy 1.3.5 feature-construction closure (`_vendor/banksy`, GPL-3.0); the external pybanksy is a test oracle only and results equal it exactly on identical inputs. Builds the BANKSY matrix (z-scored own expression and distance-weighted neighbour/AGF blocks up to `max_m`, mixed by `lambda_value`) from explicit `source` expression and 2-D `obsm[coordinate_key]` coordinates, and returns a new object of the input type (cells x `(max_m + 2) * n_features` dense float64 `X`, upstream var names and `is_nbr`/`k` plus `feature`, copied obs and coordinates, `uns['banksy']`). The input is never modified; h5ad round-trip safe; no autosave. Chain with `run_pca(..., source='X')`, `build_neighbors` and `find_clusters` (both `route='scanpy'`)/`run_samples_clustering(route='scanpy')`, then `transfer_cell_labels`. Upstream-to-scTidy mapping: [BANKSY.md](BANKSY.md).

## Spatial niches (Seurat BuildNicheAssay port)

`spatial_niche.build_niche_assay(data, *, coordinate_key, groupby, library_column=None, n_neighbors=20, n_niches=4, n_start=30, max_iter=10, random_seed=1, key_added='niches', overwrite=False, inplace=False)` ports Seurat 6.0.1 `BuildNicheAssay(fov, group.by = groupby, neighbors.k = n_neighbors, niches.k = n_niches)`: label counts over the `n_neighbors` nearest cells in `obsm[coordinate_key]` (exact Euclidean kNN, self included; Seurat's `k.param <- n - 1` rule with its warning for small libraries), Seurat sparse `ScaleData` per label column (`scale.max = 10`), and R `kmeans(nstart = 30)` (Hartigan-Wong, exact port of R 4.6.2 `kmns.f`, in `sctidy/_r/kmeans.py`) on R's `set.seed(random_seed)` stream. Writes `obs[key_added]` (categorical `'1'..n_niches`), `obsm[key_added + '_counts']`, `obsm[key_added + '_scaled']` and `uns[key_added]` (labels, k-means centres, withinss, totss, betweenss, size, iter, ifault, `n_neighbors_used`, parameters). `library_column` (scTidy extension) restricts neighbours to each library and clusters all cells jointly. Default returns a detached object of the input type; `inplace=True` writes into the input; existing destinations require `overwrite=True`. Validated against live Seurat 6.0.1 / R 4.6.2 (`tests/spatial/test_spatial_niche_r_oracle.py`: 4 configurations with Seurat's Annoy search and with an exact RANN search, and 7 `kmeans` configurations; all outputs identical, maximum difference 0). Seurat's default neighbour search (Annoy) is approximate in general; scTidy's is exact. Details: [SPATIAL_NICHE.md](SPATIAL_NICHE.md).

## Milo neighbourhood differential abundance (pertpy)

```python
build_milo_nhoods(data, *, neighbors_key=None, reduction=None, prop=0.1, random_seed=0, key_added='nhoods', overwrite=False, inplace=False)
run_milo_da(data, *, sample_column, design, nhoods_key='nhoods', model_contrasts=None, solver='pydeseq2', reml=True, max_iter=50, tol=1e-05)
annotate_milo_nhoods(data, *, groupby=None, nhoods_key='nhoods')
annotate_milo_nhoods_continuous(data, *, value_column, nhoods_key='nhoods')
```

Defined in `sc_milo`. Thin adapters over a vendored pertpy 1.4.0 Milo closure (`_vendor/milo`, MIT); the external pertpy is a test oracle only and results equal it on identical inputs (maximum difference 0 on the synthetic oracle tests). `build_milo_nhoods` samples `round(n_obs * prop)` index cells with `random_seed`, refines them on the reduction of an existing neighbours result and writes `obsm[key_added]` (CSR cells x neighbourhoods), bool `obs['<key>_index_cell']`/`obs['<key>_sampled_cell']`, float `obs['<key>_kth_distance']` (NaN for non-index cells) and `uns[key_added]`; same-type copy by default, `overwrite=False` rejects collisions, h5ad round-trip safe. `run_milo_da` never writes into `data` and returns `{'results': DataFrame, 'counts': AnnData}`: one row per neighbourhood with `index_cell`, `kth_distance`, `log_fc`, `log_cpm`, `p_value`, `fdr`, `spatial_fdr` (`solver='pydeseq2'`, default: PyDESeq2 likelihood-ratio path, included in `sctidy[all]`), the same plus `f_statistic` for `solver='edger'` (R miloR 2.10.0 `testNhoods` defaults reproduced on the vendored pure-Python edgeR 5.0.0 port: TMM, estimateDisp, glmQLFit(robust=TRUE, legacy=TRUE), QL F-test; needs `formulaic`, no R; agreement with R miloR in [MILO.md](MILO.md)), or `log_fc`, `log_cpm`, `se`, `t_value`, `p_value`, `<column>_variance`, `dispersion`, `log_likelihood`, `converged`, `spatial_fdr` for designs with `(1 | column)` random intercepts (negative binomial mixed model, needs `formulaic`), plus the samples x neighbourhoods count AnnData. The annotation functions return tables indexed like the DA results. Plots, neighbourhood graphs/groups and neighbourhood marker tests are not vendored. Upstream-to-scTidy mapping: [MILO.md](MILO.md).

## Slingshot lineages and pseudotime (pyslingshot)

```python
run_slingshot(data, *, groupby=None, reduction, start_cluster=None, end_clusters=None, n_epochs=10, approx_points=None, key_added='slingshot', overwrite=False, inplace=False)
```

Defined in `sc_slingshot`. Thin adapter over a vendored pyslingshot 0.2.0 `Slingshot` closure (`_vendor/slingshot`, declared MIT) with its vendored pcurvepy2 0.2.1 principal curves (`_vendor/pcurvepy2`, GPL-3.0); the external packages are test oracles only and results equal them exactly on identical inputs (maximum difference 0 on the synthetic oracle tests). Fits a cluster minimum spanning tree on the `reduction` embedding with `groupby` clusters, lineages from `start_cluster` (default: first category) to the leaves, optional forced `end_clusters`, and weighted principal curves with shrinkage for `n_epochs` epochs. Writes float64 `obsm['<key>_pseudotime']` and `obsm['<key>_weights']` (cells x lineages), `obs['<key>_unified_pseudotime']` (upstream `unified_pseudotime`: last lineage containing the cell's cluster) and `uns[key_added]` (labelled lineages, tree edges, branch clusters, curves, cluster numbering, parameters). Same-type copy by default, `overwrite=False` rejects collisions, h5ad round-trip safe, no random component (no `random_seed`). At clusters with three or more child curves upstream averages in a memory-address order that varies between runs; the vendored copy uses lineage order, so all fits are deterministic. Plots and pickle IO are not vendored. Upstream-to-scTidy mapping, the run-to-run variation and the kept end-cluster indexing quirk (avoided by the adapter's cluster numbering): [SLINGSHOT.md](SLINGSHOT.md).

## Seurat module score / cell-cycle scoring

```python
add_module_score(data, *, source, features, pool=None, n_bins=24, n_ctrl=100, random_seed=1, split_column=None, overwrite=False, inplace=False)
score_cell_cycle(data, *, source, s_genes=None, g2m_genes=None, n_ctrl=None, n_bins=24, random_seed=1, split_column=None, overwrite=False, inplace=False)
```

`sc_cell_cycle` ports Seurat 6.0.1 `AddModuleScore` / `CellCycleScoring` as `add_module_score` / `score_cell_cycle` (`sctidy_object` wrappers `AddModuleScore`, `CellCycleScoring`). Control genes are drawn with an exact port of R's default Mersenne-Twister + Rejection `sample()` stream, so with the same `random_seed` and gene order the scores match Seurat. Expression bins follow `ggplot2::cut_number` on sequentially accumulated gene means. `split_column` scores each group separately while continuing one RNG stream, as Seurat does for `split.by`. `s_genes`/`g2m_genes` default to `CC_GENES_2019` (human symbols). `Phase` is `G1` when both scores are negative, otherwise the larger of S/G2M, with `Undecided` for ties. Default output is an independent copy, existing columns require `overwrite=True`, and the audit is in `uns['sctidy']['module_score'][<function>]`. Agreement with Seurat is checked against the R 4.6.2 fixture in `benchmarks/seurat_cell_cycle/`; it does not cover other Seurat versions or a different R `RNGkind`.

## Seurat SNN graph and Louvain/SLM clustering

```python
build_neighbors(data, *, route=None, reduction=None, dims=None, n_neighbors=None, key_added=None, prune_snn=None, nn_method=None, random_seed=None, overwrite=False, inplace=False)   # route='seurat'
find_clusters(data, *, route=None, cluster_method=None, graph_key=None, resolutions=None, random_seed=0, cluster_prefix=None, modularity_function=None, n_start=None, n_iter=None, group_singletons=None, leiden_method=None, overwrite=False, inplace=False)   # route='seurat'
run_seurat_umap(data, *, reduction='pca', dims=None, n_neighbors=30, n_components=2, metric='cosine', n_epochs=None, learning_rate=1.0, min_dist=0.3, spread=1.0, set_op_mix_ratio=1.0, local_connectivity=1, repulsion_strength=1.0, negative_sample_rate=5, a=None, b=None, random_seed=42, reduction_name='umap', overwrite=False, inplace=False)
```

`sc_snn_clustering` ports Seurat 6.0.1 `FindNeighbors` (the SNN step) and `FindClusters` for algorithms 1, 2, 3 and 4. The public entries are `dimensionality.build_neighbors(route='seurat')` and `dimensionality.find_clusters(route='seurat')` (`sctidy_object` wrappers of the same names); `route=None` follows the object's workflow profile (`set_workflow`; Seurat route unless `'scanpy_default'`) and the same functions serve the Scanpy route with `route='scanpy'`. `build_snn_graph`, `find_snn_clusters` and `cluster_leiden`/`cluster_louvain`/`cluster_leiden_multiresolution` were public until 2026-12-09.

- **`build_neighbors(route='seurat')`** finds neighbours on `obsm['X_<reduction>'][:, :dims]` (`n_neighbors` default 20, Seurat `k.param`), with the cell itself included as in Seurat. `nn_method='annoy'` (default, Seurat's `nn.method`) runs Seurat's Annoy search (Annoy 1.17.3 built like RcppAnnoy, 50 trees, `search.k = -1`) and returns Seurat's neighbours; `nn_method='rann'` finds exact Euclidean neighbours, as Seurat `nn.method='rann'`. It computes `ComputeSNN` weights `v/(2k-v)` and prunes those below `prune_snn` (default 1/15). Results are written to `obsp[key_added]` (SNN) and `obsp[key_added + '_nn']` (binary kNN).
- **`find_clusters(route='seurat')`** is an exact port of Seurat's C++ ModularityOptimizer: the Java `Random` stream, visiting order, tie rules, `n_start`/`n_iter`, and the `orderClustersByNNodes` renumbering. It is followed by `GroupSingletons`, which reproduces R's `set.seed(1)` tie sampling.
  - One categorical column `[{cluster_prefix}_]seurat_{cluster_method}_res_{r}` is written per resolution (`cluster_method` `'louvain'` = algorithm 1, `'louvain_mlr'` = 2, `'slm'` = 3, `'leiden'` = 4; `None` follows the workflow profile: Leiden with `leiden_method='igraph'` under `'sctidy'`, Louvain under `'seurat_default'`; for example `seurat_leiden_igraph_res_0_8`, `seurat_louvain_res_0_8`); the graph key is recorded in `uns['sctidy']['cluster_columns']`, not in the name. The `sctidy_object` wrapper sets idents to the last column; no `seurat_clusters` column is written. An existing column raises unless `overwrite=True` (the message suggests `cluster_prefix`). Seurat `FindClusters` defaults to algorithm 1 (Louvain). Levels are in numeric order. Seurat's metadata column uses character-sorted levels once singletons are merged; the labels themselves are identical.
  - Leiden (`cluster_method='leiden'`, algorithm 4) follows Seurat `RunLeiden`. With `leiden_method='igraph'` (the scTidy default) it is igraph `cluster_leiden` on the weighted undirected SNN graph (`graph_from_adjacency_matrix(weighted=TRUE, diag=FALSE, mode='lower')`: the strict lower triangle in column-major order), modularity objective, `beta=0.01`, `n_iter` iterations. python-igraph is given a generator that replays R's `set.seed(random_seed)` stream exactly as R igraph consumes it (two 30-bit draws per 32-bit integer), seed <= 0 becomes 1, clusters are renumbered by size as `RunLeiden` does, then `GroupSingletons`; columns `seurat_leiden_igraph_res_<r>`. With `leiden_method='leidenbase'` (Seurat's own default) it is the SNN graph as a directed igraph graph without weights (Seurat passes `edge_weights=NULL`), `RBConfigurationVertexPartition` optimised with leidenalg (the code leidenbase wraps; `n_iter` iterations, seed 0 treated as 1), labels from 1, then `GroupSingletons`. `modularity_function` must be 1 and `n_start` does not apply. Needs leidenalg (`scanpy` extra). The scanpy route's own Leiden is `find_clusters(route='scanpy')` (one-step: `run_samples_clustering(route='scanpy')`).
- **Validation:** checked against the reference-R fixture in `benchmarks/seurat_snn_louvain/` (Seurat 6.0.1, RANN 2.6.3, R 4.6.2; regenerated 2026-11-30 with identical values). SNN weights match bitwise, and labels are identical across 19 cases per dataset on 2 datasets, plus a GroupSingletons tie case. Leiden (`leiden_exporter.R`, leidenbase 0.1.37): identical labels for resolutions 0.3/0.8/1.5 and seeds 0/7 on both datasets; on the harder dataset weighted Leiden would differ, so the fixture confirms that weights are unused. Leiden with `leiden_method='igraph'` (igraph 2.3.4): identical final labels for the same 6 cases on both datasets.
- **`run_seurat_umap`** takes Seurat 6.0.1 `RunUMAP(reduction=, dims=)` arguments and defaults (`umap.method='uwot'`), with R's `.` replaced by `_`. Defaults: cosine metric, 30 neighbours, `min_dist` 0.3, spectral initialisation, `random_seed` 42 (R `seed.use`); `n_epochs=None` gives 500 epochs for ≤10000 cells and 200 above, the same rule in uwot and umap-learn. The graph is built from `obsm[reduction][:, :dims]`, as Seurat does, not from a precomputed scanpy neighbour graph (that route is `dimensionality.run_scanpy_umap` / `sctidy_object.run_scanpy_umap`). Output: `obsm['X_' + reduction_name]`, `uns[reduction_name]['params']` (a, b) and a record in `uns['sctidy']['snn_clustering']['run_seurat_umap']`.
  - Computed with umap-learn, so coordinates are not uwot's. uwot uses Annoy approximate neighbours for cosine; umap-learn uses exact neighbours below 4096 cells and NN-descent above, and the RNG and SGD details differ.
  - Validation (`tests/pp/test_seurat_umap.py`): on a synthetic 4-cluster embedding, trustworthiness is 0.955 vs Seurat's 0.954 and silhouette 0.920 vs 0.921. The 15-nearest-neighbour overlap between Python and Seurat (0.63) is within Seurat's own seed-42 vs seed-7 overlap (0.62).

## EMT scoring (explicit caller-supplied signature)

```python
score_emt_signed_z(expression, signature, *, expression_scale, max_memory_bytes=512 * 1024 ** 2)
score_emt_ks(expression, signature, *, observation_unit, expression_scale, ks_method, max_memory_bytes=512 * 1024 ** 2)
```

Defined in `emt_scoring`. It accepts only a gene × observation DataFrame and a local signature given explicitly by the caller; there is no default gene set. signed-z applies log2(x+1) to linear non-negative input, standardizes across samples with ddof=1, and computes signed contributions aligned by gene key, with a shared denominator of valid genes; a constant contribution gives NA. KS does not transform the input; the six fields come directly from SciPy, and scoring follows the CDF direction, a strict .05, the original priority and positive ties. Returns statistics/support/parameters (signed-z also has contributions); nothing is saved, plotted or written back. The byte budget is an up-front estimate, not a hard RSS limit. The requested method, SciPy version and real warnings are kept; the result does not claim that an algorithm succeeded when it did not, or value-by-value equivalence with R. It is not causal evidence for EMT, origin or lineage. See [EMT_SCORING.md](EMT_SCORING.md) and the executed synthetic notebook `notebooks/emt_scoring_validation.ipynb`.

## Marker similarity (independent descriptive interface)

```python
compare_marker_sets(query, reference, *, background, adjusted_p_value_cutoff=0.01, min_fraction=0.25, top_n=10)
```

Defined in `marker_similarity`. Canonical columns are `cluster/gene_id/adjusted_p_value/pct_1/pct_2/avg_log2_fc` (the output columns of `find_all_markers(route='seurat')`). The background must be the shared tested genes declared explicitly by the caller; columns are not guessed and ORA is not forced. Returns statistics/support/parameters/diagnostics; groups that are empty after filtering and signed FC are kept. Each component is rounded to 3 decimals, then the mean is rounded to 3 decimals. No p-values, no automatic annotation, no saving/plots. The up-front input/pairs/MiB estimates are a budget, not a hard RSS limit. Formulas, NA reasons, stable top selection, the fixed denominator and numeric tolerances are in [MARKER_SIMILARITY.md](MARKER_SIMILARITY.md).

## Local ORA

`overrepresentation.enrich_gene_sets` uses local gene sets and a mandatory tested-gene background; IDs match exactly, without mapping or online lookup. It returns every size-eligible term and BH-adjusts the full eligible family including zero-overlap terms. See [OVERREPRESENTATION.md](OVERREPRESENTATION.md).

## Preranked GSEA

```python
run_preranked_gsea(ranking, *, gene_sets, min_gene_set_size=15, max_gene_set_size=500, n_permutations=1000, weight=1.0, random_seed=42, n_jobs=1)
```

Returns GSEApy's native pandas result table; `n_jobs`: only 1 is supported in this release. The ranking is a pandas Series with unique, non-empty string IDs and finite real non-boolean values; numeric object Series are converted to float64. Sorting is stable and tied scores warn. Gene sets are local mappings or GMT files with exact ID matching. Unsafe powered values and positive-weight terms with zero total hit weight are rejected before backend execution. Seed accepts the unsigned 64-bit range. Full numerical and input contract: [PRERANKED_GSEA.md](PRERANKED_GSEA.md).

### fgsea / clusterProfiler-compatible GSEA

```python
from sctidy.stats.fgsea_gsea import fgsea_multilevel, run_fgsea_gsea
fgsea_multilevel(stats, gene_sets, *, sample_size=101, min_gene_set_size=1, max_gene_set_size=None, eps=1e-50,
                 score_type='std', gsea_param=1.0, n_perm_simple=1000, random_seed=1)
run_fgsea_gsea(ranking, *, gene_sets, term_names=None, exponent=1.0, min_gene_set_size=10,
               max_gene_set_size=500, eps=1e-10, p_value_cutoff=0.05, p_adjust_method='BH', random_seed=1,
               enrichit_seed=False, sample_size=101, n_perm_simple=1000, score_type='std', report_na=False)
```

`fgsea_multilevel` ports `fgsea::fgseaMultilevel` (fgsea 1.40.0) and returns the fgsea table (`term_id/p_value/fdr/log2err/es/nes/gene_set_size/leading_edge_genes`; fgsea `pathway`/`pval`/`padj`/`size`/`leadingEdge`, renamed at the public boundary by `FGSEA_PUBLIC_COLUMNS`; `padj` is always BH; ordered by term ID). As in fgsea 1.40, `abs(stats)^gsea_param` is scaled to integer weights summing to about 2^30 before scoring (stats that sum to zero raise `ValueError`), and the multilevel stage compares enrichment scores exactly and breaks ties with per-gene random hashes. `random_seed` is the R `set.seed` value immediately before the call: R's Mersenne-Twister stream supplies `sample.int` seeds, the C++ kernels use `boost::mt19937` with fgsea's `uid_wrapper` and an explicit Fisher-Yates shuffle, and the single-pathway permutation branch reproduces BiocParallel `SerialParam`'s L'Ecuyer-CMRG worker stream. Oracle for this function: `benchmarks/fgsea_multilevel/exporter.R` (R 4.6.2, fgsea 1.40.0, BiocParallel 1.48.0); ES/NES/sizes/leading edges are identical and p/padj/log2err agree within relative 1e-10. `run_fgsea_gsea` ports `clusterProfiler::GSEA` (clusterProfiler 4.22.0), the engine behind `gseKEGG`/`gseGO` in `run_preranked_gsea.R`, which now runs `enrichit::gsea_gson` (enrichit 0.2.7, multilevel method). The enrichit kernel is ported separately from fgsea: `std::mt19937` with libstdc++ `uniform_int_distribution`, twice as many accepted moves per level, the raw `eps`, a single RNG stream across gene-set size groups, and libstdc++ `std::sort` ordering of each level. `enrichit_seed=False` draws the engine seed with `sample.int(1e9, 1)` after `set.seed(random_seed)`; `enrichit_seed=True` uses 12345 and an integer is passed through; the value used is stored in `attrs['sctidy']['seed']`. An unsorted ranking is sorted decreasingly with a warning. Rows whose p-value cannot be estimated (for example an all-positive ranking) are NA; with a cutoff they are dropped with a warning unless `report_na=True`. Output: `term_id`, `term_description`, `gene_set_size` (clusterProfiler `ID`/`Description`/`setSize`, renamed by `GSEA_PUBLIC_COLUMNS`; rows are indexed by `term_id`), `p_value` (clusterProfiler `pvalue`), `adjusted_p_value` (`p.adjust`, method `p_adjust_method`), `q_value` (`qvalue`; `qvalue::qvalue` 2.46 port in `sctidy._r.qvalue`, NA when it fails), both cutoffs, order by decreasing `|nes|` (by p-value when every nes is NA), `rank`, `leading_edge`, `core_enrichment` and `log2err`. Oracle: `benchmarks/cp_gsea/exporter.R` (R 4.6.2, clusterProfiler 4.22.0, enrichit 0.2.7, qvalue 2.46.0; `tests/stats/test_cp_gsea_r_oracle.py`): 6 kernel variants and 7 full `GSEA()` tables, string columns identical, numeric columns within relative 1e-10, warnings identical. Gene-set retrieval (KEGG/GO, SYMBOL→ENTREZID) is not part of this function. The GSEApy method above remains separate and is not fgsea-equivalent.

### Bounded offline GSEA curve plotting

```python
from sctidy.stats.gsea_plotting import prepare_preranked_gsea_curve, plot_preranked_gsea_gene
prepare_preranked_gsea_curve(ranking, *, gene_sets, gene_set_id, weight=1.0,
                              gsea_result=None, result_format='gseapy')
plot_preranked_gsea_gene(curve, *, gene_set_id, gene_id=None, gene_label=None,
                         gene_symbol=None, species=None, show_pvalue=False, symbol_map=None)
```

This is an **offline bounded implementation**, not a full automatic adapter for `clusterProfiler`/`gseaResult`. `curve` is a full-ranking DataFrame (`gene_id/rank/rank_metric/running_es/is_hit`), and `curve.attrs['gene_set_id']` must match the exact pathway ID. prepare reuses the existing GSEApy Rust kernel with a stable decreasing ranking and zero permutations. It does not compute NES/FDR/p-value; the kernel placeholder must not be used as a statistical result. It does not modify the input ranking, gene sets, result table or their attrs, does not go online and does not save.

- `gsea_result=None` keeps the original behaviour of a call without a result table and adds no significance attrs. `result_format` must be valid whether or not a table is given; only `'gseapy'` (default) or `'clusterprofiler'` is supported, and the format is not guessed.
- The optional `gsea_result` accepts only a pandas DataFrame. `'gseapy'` uses the exact native res2d columns `Term/ES/NES/NOM p-val/FDR q-val`; `'clusterprofiler'` uses the scTidy `run_fgsea_gsea` public columns `term_id/enrichment_score/nes/p_value/adjusted_p_value` (R-exported `ID`/`pvalue`/`p.adjust` must be renamed explicitly by the caller; the old names `ID`/`Description`/`setSize`/`pvalue`/`p.adjust`/`p_adjust` are not accepted, and the error gives the new column names), with optional `term_description` (if given, the selected row must be a non-empty string). R S4 objects are not converted, and the index or description is not used in place of the ID. The exact pathway ID must select exactly one row; missing columns, duplicated columns, no match or a duplicated selected ID raise a clear error. Only the selected row is checked; the IDs/statistics of other rows do not have to be valid.
- The selected ES/NES must be finite real numbers, not bool; numeric strings are not accepted. raw p and adjusted p must also be finite, not bool, and in `[0,1]`; NA/inf are rejected. The result ES must match the curve ES within `rtol=1e-7, atol=1e-9`, otherwise it is rejected. This check only catches obvious inconsistencies and **cannot verify that the full ranking is the same**; the caller must still use the same ranking, gene sets and weight, and is responsible for the external statistical source and its scientific suitability.
- Binding only adds the scalars `nes/fdr/pvalue`, `description` when present, and `statistics_source` (`result_format`, the exact `schema` used, the caller-supplied source boundary and the `es_check` tolerance). It does not store the whole result table/expression matrix and does not inherit any of its attrs. The existing `backend/nperm=0` describes only the curve kernel and **does not give the number of permutations of the external statistics**; the external inference method, permutations and provenance are not guessed or invented.

```python
import pandas as pd
from sctidy.stats.preranked_gsea import run_preranked_gsea

# Synthetic plumbing example only; 40 permutations are not scientific evidence.
ranking = pd.Series([5., 4., 3., 2., 1., -1., -2., -3., -4., -5.],
                    index=[str(i) for i in range(10)])
gene_sets = {'positive': ['0', '1', '3'], 'negative': ['7', '8', '9']}
result = run_preranked_gsea(ranking, gene_sets=gene_sets, min_gene_set_size=3,
                           max_gene_set_size=4, n_permutations=40, random_seed=17)
curve = prepare_preranked_gsea_curve(ranking, gene_sets=gene_sets,
                                    gene_set_id='positive', gsea_result=result)
p = plot_preranked_gsea_gene(curve, gene_set_id='positive', show_pvalue=True)
figure = p.draw()  # Caller manages figure lifetime; no attrs editing is needed.
```

- `gene_id` stays an exact-ID marker in any namespace; `gene_label` only changes the display text. `gene_symbol` and `gene_id` are mutually exclusive. When `symbol_map` is given (SYMBOL → ENTREZID string or list, equivalent to the result of R `AnnotationDbi::mapIds(multiVals = "list")`, for example exported from org.Hs.eg.db/org.Mm.eg.db), only that mapping is used: a symbol not among its keys is R's "not in the annotation database". Otherwise the project's built-in offline SQLite `gene_annotation_db` is used to look up ENTREZID→SYMBOL on the current ranking (the built-in snapshot can be newer than the OrgDb in the R environment; pass an R-exported `symbol_map` when versions must match). After matching the SYMBOL, the original exact ENTREZID is kept. A SYMBOL string is never used directly as an ID; namespace/species are not guessed, versions are not stripped, and case or species is not converted. `species` (`'human'`/`'mouse'`) is required for a `gene_symbol` looked up in the built-in database. Symbol/Ensembl rankings must be converted explicitly by the caller first, or use the exact `gene_id`.
- The marker position is the 1-based rank in the full ranking, whether or not the gene belongs to the pathway. Warning texts are the same as in R: "Gene symbol is not in the annotation database: ...", "Gene is absent from the ranked list: ..." (neither draws a marker), "Symbol maps to multiple ranked ENTREZIDs; all positions are marked: ..." (all are marked). Returns a plotnine `Stack` (since 2026-11-22; the three gseaplot2 panels of R patchwork: running ES, hits + rank colour band, ranked metric + red dashed marker; `plot.items` are three ggplots; equal heights, the patchwork heights c(1.5, .5, 1) and fractional hjust are not reproduced). `plot.gene_marker` is a separate DataFrame (R attribute columns `gene_symbol/entrez_id/rank/statistic/in_pathway`; before 2026-11-22 it was `gene_id`), or `None` when there is no valid marker. For SYMBOL markers the DataFrame attrs keep the query provenance (database path, version, species and so on); exact-ID markers do not get an invented symbol.
- Plot statistics are taken only from `curve.attrs['nes']`, `['fdr']` or `['adjusted_p_value']`, and optional `['p_value']`: they can be bound by prepare above or given explicitly by the caller. If any statistics field is given, both NES and adjusted p are required; `show_pvalue=True` also requires raw `p_value`, and a missing value raises a clear `ValueError`. The old keys `pvalue`/`p_adjust` raise an error that gives the new key names. Statistics must be finite real numbers, not bool; p/FDR must be in `[0,1]`, and if both `fdr/adjusted_p_value` are given they must agree. Statistics are never derived from ES, data columns, defaults or the curve shape. `show_pvalue=False` allows no statistics at all and does not show raw p. An optional non-empty string `description` is used as the title; description alone does not require statistics.
- `plot.gsea_statistics` keeps the statistics fields actually given, and `plot.gsea_stat_label` keeps the text actually shown (R format: "NES = %.3f"; FDR/p below 0.001 are shown as "< 0.001", otherwise with 3 decimals; `None` without statistics). The attrs are a provenance boundary that the caller declares and must keep consistent with this pathway/ranking; this function does not verify the external inference process. It does not import R objects, does not implement enrichment inference, and does not promise pixel equivalence. Consistency of the plot data with R is checked by `tests/test_gsea_gene_trends_r_oracle.py` (see the 2026-11-22 section of R_PLOT_MIGRATION.md).

## Ordered timecourse fuzzy c-means

```python
run_mfuzz(expression, *, n_clusters, m=None, min_membership=0.6, min_std=0.0, random_seed=123, error=1e-5, max_iter=1000, max_memory_bytes=512 * 1024 ** 2)
```

Defined in `timecourse_analysis`; takes a standalone genes × ordered timepoints DataFrame. Standardizes with the sample SD (ddof=1) and uses the established scikit-fuzzy 0.5.0 cmeans; m=None uses the Schwämmle–Jensen formula. Returns a single named dict that keeps the expression and soft membership of all non-constant genes, plus the strict-threshold argmax core, a table of excluded constant genes and diagnostics. The standard FPC is sum(u²)/N; the incorrect formula of the reference is deliberately not used. NA/inf/bool/complex are rejected; zeros and negative values are allowed. No DE, time weighting, automatic choice of C, plotting, saving or write-back. The resource estimate is made before the dense copy, in bytes, and is not a hard RSS limit; reaching the iteration limit gives an explicit warning and convergence is not certified. See [TIMECOURSE.md](TIMECOURSE.md).

Also, `calculate_fpc(membership)` is defined in `timecourse_analysis`: Bezdek FPC = sum(u²)/N; rows must sum to 1; 1/c is the lower bound, and values are not compared across c. `timecourse_plotting.plot_mfuzz_clusters` draws faceted standardized profiles of the core genes coloured by membership (label `Cluster k (n = core genes)`; empty clusters are kept). `timecourse_plotting.plot_mfuzz_fpc` clusters for each of 2..max_cluster_count and gives an FPC scan table and plot (dashed lines mark 1/c and the maximum; the maximum by itself is not a basis for choosing C). The plotting functions return an undrawn ggplot and do not write files.

## GSVA

```python
run_gsva(expression, *, gene_sets, kcdf='Gaussian', weight=1.0, mx_diff=True, abs_rnk=False, min_gene_set_size=15, max_gene_set_size=1000, random_seed=42, n_jobs=1, duplicate_genes='error')
```

Runs GSEApy 1.3.2's native GSVA on a genes-by-samples DataFrame and returns a copy of the long `Name`/`Term`/`ES` result table. Exact IDs, local dict/GMT sets, Gaussian continuous expression, and Poisson nonnegative integer counts are supported. Negative inputs are rejected. There is no AnnData write, save or download. `duplicate_genes='first'` keeps the first row per ID with a warning, as in R. Rows with constant values are discarded with a warning, as in R GSVA. Rows are fed in reverse so that tie-breaking equals R `colRanks(ties.method="last")`. Agreement with R run_gsva.R (GSVA 3.0.0) is within 1e-12 for Gaussian, Poisson without ties, exact ties, constant rows and duplicates; Poisson near-ties are a boundary. Full contract: [GSVA.md](GSVA.md).

### GSVA multi-group comparison

```python
compare_gsva_groups(gsva_scores, sample_metadata, comparisons, *, adjusted_p_value_cutoff=0.05, sample_column='sample_id', groupby='groups_', pathway_column=0)
```

Defined in `gsva_analysis` as a port of R `compare_score_conditions`. It fits `~0 + group` with variance pooled across all groups and uses `makeContrasts`-style linear contrasts. The model is `lmFit → contrasts_fit → eBayes`, and each table is sorted by B as in `topTable(sort.by="B")`. Each table carries log_fc/ave_expr/t/p_value/fdr/log_odds plus term_id/regulation (R Pathway; R Direction/Significant folded into `regulation`). Agreement with R limma 3.62.2 is rtol 1e-10, with identical row order. Returns `{df, fit, design, contrasts, sample_metadata}`. See [GSVA.md](GSVA.md).

### GSVA continuous score comparison

```python
compare_score_conditions(scores, *, sample_metadata, condition, biological_unit, reference, contrast, design, descriptive=False, max_memory_bytes=512 * 1024 ** 2, leave_one_out=False)
```

Defined in `gsva_analysis`. Takes explicit signed continuous scores (pathways × samples), with independent biological replicates or a fixed effect for complete subject pairing, and estimates the contrast − reference difference on the original score scale. Uses `lm_fit → contrasts_fit → e_bayes` from the vendored limma port `sctidy._vendor.limma` (replacing inmoose). With an NA mask, fits on complete subsets are merged and a single shared prior is estimated once; mature BH is applied over the finite p-values of a single contrast family. All pathways are kept, and constants follow the actual statistics. With local NA (unequal residual df), the prior has been checked once against R limma 3.62.2 and agrees. A single dict contains `statistics/support/design/parameters`; no saving or database. The explicit descriptive mode keeps descriptive values with NA inference; by default a condition with a single sample is rejected. See [GSVA.md](GSVA.md).

## Exact cell-label transfer

```python
transfer_cell_labels(data, source, *, columns, overwrite=True, unmatched='keep', source_only='error', missing_labels='error', inplace=False, output_column=None, fallback_column=None)
```

`sc_annotation_transfer` transfers selected labels by exact shared barcode only; AnnData and sctidy_object may be mixed, and the return type follows target. Wrapper method `sctidy_object.transfer_cell_labels` lazily delegates. Default is an independent copy; inplace commits only target.obs after preparation. Policies, missing values, categorical behavior and ordinary metadata isolation are documented in [ANNOTATION_TRANSFER.md](ANNOTATION_TRANSFER.md). No prediction, ID rewrite, registry or save behavior.

## calculate_qc (basic workflow step 3)

```python
# sc_qc module; shared by the Scanpy and Seurat routes
calculate_qc(data, *, source, overwrite=False, inplace=False)
```

AnnData input returns AnnData, and wrapper input returns a wrapper; `sctidy_object.calculate_qc` imports the same implementation locally. By default a full independent copy is returned; explicit inplace returns the same object. source is required and the default is not changed. It writes only obs columns nCount_<assay>/nFeature_<assay> (int64; assay is RNA, or Spatial when `uns['sctidy']['assay']=='Spatial'`) and pct_mt/pct_rb/pct_hb with the matching _unknown columns (float64, 0–100); no per-feature QC is written. The three var flag types of the selected source support bool/numeric 1/0/NA; raw only looks at raw.var. When some features are unknown, the confirmed percentage is a lower bound; when all are NA, the confirmed percentage is NA; with zero total, all percentages are NA. The latest-only `uns['sctidy']['qc']` stores the formula and per-set feature counts; overwriting replaces only the eight columns and the record. A missing/unknown source gives a single warning; explicit non-counts are rejected. backed/lazy/inplace views are rejected. The full error, copy, NA and registry contract and directly runnable synthetic examples are in [CALCULATE_QC.md](CALCULATE_QC.md). preview_qc and plotting are not implemented. The Scanpy version is the separate `scanpy_workflow.calculate_scanpy_qc`; the two are not aliases of each other. filter_qc is a separate module; see the next section.

## filter_qc (basic workflow step 4)

```python
filter_qc(data, *, method='mad', thresholds=None, qc_columns=None, batch_column='sample_id', n_mads=4, directions=None, log_columns=None, min_cells=3, missing='drop', overwrite=False, inplace=False)
```

Independent `sc_qc_filter` module; returns the same type for AnnData/sctidy_object, and the wrapper method imports and forwards locally. By default it returns an independent filtered subset. In inplace mode the wrapper replaces `_adata`, and native AnnData keeps its identity using AnnData `_inplace_subset_obs` (a private API dependency). It only reads obs and does not recompute QC/reductions/graphs. All features are kept; raw has its own axis and its features are not trimmed. fixed/MAD, missing values, per-cell audit, h5ad constraints and runnable examples are in [FILTER_QC.md](FILTER_QC.md). These are descriptive filtering rules, not a statistical test or a doublet call. preview_qc/doublet/normalize are not implemented, and the old Scanpy API is unchanged.

### R run_qc_report entry points

```python
preview_qc_mad(data, *, qc_columns=None, batch_column='sample_id', n_mads=4, directions=None, log_columns=None, min_diff='auto')
filter_qc_mad(data, *, qc_columns=None, batch_column='sample_id', n_mads=4, directions=None, log_columns=None, return_table=True, fixed_thresholds=None, overwrite=False, inplace=False, min_diff='auto')
run_qc_report(data, *, sample_name='sample', qc_columns=None, batch_column='sample_id', n_mads=4, directions=None, log_columns=None, scatter_x=None, scatter_y=None, facet_column=None, fixed_thresholds=None, overwrite=False, min_diff='auto')
```

`sc_qc_filter` reproduces the R preview (returns a DataFrame, does not print), filter (`{'obj_filtered', 'qc_table', 'outlier_cells'}` or an object) and report (a dict with the same keys as the R list, including plotnine plots). The engine is the scuttle MAD rule of filter_qc (C log10, R order of operations, removal of batches that are entirely missing). No files are written and there is no verbose printing. `None` defaults follow the assay: R's `nFeature_RNA`/`nCount_RNA`/`pct_mt` for RNA, `nFeature_Spatial`/`nCount_Spatial` for spatial spots (no `pct_mt` filtering unless selected). The R defect where `removed_fraction` is always 1/total is not reproduced. R oracle scope and differences: [FILTER_QC.md](FILTER_QC.md#r-run_qc_reportr-entry-point).

## Trajectory input

`downsample_cells(data, *, groupby, target_cells=None, fraction=None, balance_samples=False, sample_column=None, random_seed=42, rng='numpy')` (`rng='r'` reproduces the R script's RNG stream), `build_trajectory_input(data, *, source=None, groupby, min_cells_expressed=20, min_mean_counts=0.1)` and `prepare_trajectory_input(...)` return independent AnnData/sctidy_object subsets. Sampling semantics, strict same-axis count validation, sparse handling and registry behavior (including latest sampling configuration) are documented in [TRAJECTORY_INPUT.md](TRAJECTORY_INPUT.md). Wrapper forwards are `downsample_cells`, `build_trajectory_input` and `prepare_trajectory_input`.

## Pseudotime composition

```python
select_pseudotime_composition_bins(data, *, pseudotime_column=None, groupby, sample_column=None, bin_candidates=None, min_cells_candidates=None, max_bins=40, auto_merge=True, group_order=None)
compare_pseudotime_composition_bin_sensitivity(data, *, pseudotime_column=None, groupby, sample_column=None, bin_candidates=None, min_cells_values=(10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40), max_bins=40, auto_merge=True, group_order=None)
apply_pseudotime_composition_bins(data, *, binning, pseudotime_column=None, groupby, sample_column=None, group_order=None)
```

Read-only descriptive categorical composition segmentation for supplied continuous pseudotime; supports DataFrame, AnnData and sctidy_object. sctidy_object exposes the same methods in CamelCase and snake_case. The complete objective, deterministic tie rules, support gate, replay contract and resource limits are in [PSEUDOTIME_COMPOSITION.md](PSEUDOTIME_COMPOSITION.md). This is not Monocle State/branch inference or a biological-optimum/significance claim.

## Graph trajectory

`run_paga(data, *, groupby=None, neighbors_key=None, key_added='trajectory_paga', inplace=False)` and `run_dpt(data, *, root_cell, neighbors_key=None, n_components=None, n_dcs=None, random_seed=None, key_added='trajectory_dpt', inplace=False)` use native Scanpy PAGA and diffusion pseudotime on an existing graph (`neighbors_key=None` takes the one `build_neighbors(route='scanpy')` graph). Calling `run_dpt` again with a new `root_cell` reuses the saved diffusion map in that namespace on the unchanged graph. Full graph, root, disconnected-cell, and output contracts: [TRAJECTORY.md](TRAJECTORY.md). `sctidy_object.run_paga`/`run_dpt` are wrapper forwards.

### Reordering fitted Monocle trajectories

```python
order_monocle2_cells(ddrtree_result, metadata=None, *, cell_ids=None, root_cell=None, root_state=None, reverse=False, max_memory_bytes=1024 ** 3)
order_monocle3_cells(data, *, root_cells=None, root_pr_nodes=None, inplace=False, overwrite=False)
```

`traj = order_monocle2_cells(traj, root_state=3)` preserves the complete fit and uses its stored metadata. Raw DDRTree inputs still require metadata and return only ordering results. `obj = order_monocle3_cells(obj, root_pr_nodes=['Y_1'])` replaces the ordering and root parameters on a copy without relearning the graph. See [FUNCTIONS.md](FUNCTIONS.md) for the full contracts.

## Monocle2 group/state comparison (compare_monocle2_groups.R)

```python
compare_monocle2_groups(counts, metadata, *, group_1, group_2, size_factors, dispersion_function, cell_type_column='celltype', state_column='State', group_1_name=None, group_2_name=None, fold_change_cutoff=1.5, adjusted_p_value_cutoff=0.05, pseudocount=0.1, gene_ids=None, cell_ids=None, relative_expression=True, count_mode='integer')
compare_monocle2_states(counts, metadata, *, state_values, size_factors, dispersion_function, genes=None, state_column='State', fold_change_cutoff=1.5, gene_detection_minimum_expression=0.2, adjusted_p_value_cutoff=0.01, group_1_name=None, group_2_name=None, pseudocount=0.1, gene_ids=None, cell_ids=None, relative_expression=True, count_mode='integer')
identify_monocle2_branch_genes(trajectory, counts=None, *, state_values, ..., genes=None, state_column='State', gene_detection_minimum_expression=0.2)
prepare_monocle2_branch_volcano(table, *, ..., facet_column=None)
```

`compare_monocle2_groups` (monocle2_differential) returns one dict keyed like the R list: `differential_result`, `significant_genes`, `group_info`, `subset_cell_ids` (replaces the R `cds_subset` object), `comparison`, `parameters`. `compare_monocle2_states` (new) and `identify_monocle2_branch_genes` (monocle2_beam) return the flat R table `gene/mean_group1/mean_group2/log2_fc/fdr/preferred_group/significant/color_group`. Groups/states are matched with R `as.character` equality; failed fits follow the monocle FAIL convention (p_value=fdr=1, R p_value=fdr=1, listed in attrs); BH is restricted to the selected `genes` when given. All are pure Python, non-mutating and never save. Parity with the unmodified R script (monocle 2.34.0 / VGAM 1.1.14, tight epsilon) and the default-epsilon gap are documented in [MONOCLE2_PYTHON_CORE.md](MONOCLE2_PYTHON_CORE.md#function-level-port-of-compare_monocle2_groupsr-monocle2-groups-2026-11-22).

## Object facade and import

### `sc_tidy_object`

```python
sctidy_object(adata, *, copy=False, validate='basic')
```

Thin wrapper. `.adata` is the only native AnnData; `.meta`/`.features` are references to the native obs/var; `.idents` returns an independent categorical Series.

| Member | Contract |
|---|---|
| `validate(strict=False)` | Returns `{'cells', 'features', 'registered'}`; basic checks the basic AnnData/registry structure; strict also checks registered sources, reductions, defaults and the physical matrices/categorical identity columns. `validate=False` at construction skips wrapper validation (type, backed and basic structure checks still run) |
| `expression(source=None, obs_ids=None, feature_ids=None, copy=True)` | Delegates to `single_cell.get_expression`; returns the native `Expression` NamedTuple; the matrix can be sparse |
| `embedding(name=None)` | Returns a native pandas DataFrame for the registered reduction/default or an explicit obsm key |
| `results(kind, name=None)` | Takes the value from `uns['sctidy']['analyses']` and returns a deepcopy |
| `set_idents(column, *, levels=None, ordered=None, inplace=False)` | Converts/registers an obs categorical identity column; by default copies the full AnnData and returns a new wrapper; `inplace=True` modifies and returns itself |
| `set_default_source(source, *, inplace=False)` | source must exist physically as X/raw/layer; missing registry entries are unknown and semantics are not inferred; by default an independent copy, inplace mode returns itself |
| `get_history()` | Same as `history.get_history(obj)`: returns the analysis history as a pandas DataFrame (one row per step); read-only, does not record itself |
| `tidy_records(path=None, *, keys=None)` | Same as `records.tidy_records(obj, ...)`: one step record from `uns['sctidy']` as a DataFrame (`sample_id` column; on a merged object the records kept per sample); read-only, does not record itself |
| `methods_text()` | Same as `history.methods_text(obj)`: returns deterministic English Methods text as str; read-only, does not record itself |
| `native(function, /, *args, inplace=False, **kwargs)` | Runs a non-scTidy AnnData function (Scanpy) on a copy (or in place) and records its public name, explicit parameters, defaults and versions; non-AnnData returns raise TypeError. `obj.adata` from user code is writable (shared matrices unshared first) and its edits are recorded at the next step as `untracked_modification`; see [ANALYSIS_HISTORY.md](ANALYSIS_HISTORY.md) |
| `repr(obj)` / `_repr_html_()` | The first line stays `sctidy_object(cells=…, features=…)`, followed by compact lines for metadata, layers, reductions, clusters, sources, defaults and the last 3 history steps; HTML is an inline table after html.escape, with no external CSS/JS |

`run_velocity(...)` lazily imports the real scVelo and returns a new sctidy_object; `inplace=True` is always rejected. `run_cellrank_transition` and `run_cellrank_fate` are thin facades for separate computations and are also copy-only. See [VELOCITY_ANALYSIS.md](VELOCITY_ANALYSIS.md) and [CELLRANK.md](CELLRANK.md).

### `history`

```python
get_history(data)
session_history()
clear_session_history()
set_history_recording(enabled)
methods_text(data=None, *, session=False)
```

Each successful outermost call of a `single_threaded` public entry point records one step (a facade is recorded once under the facade name; failures are not recorded). The step is written to `uns['sctidy']['history']` of the returned independent object (including objects in a returned dict), and to the input only when `inplace=True`. Non-inplace calls never modify the input, and DataFrame results are not changed. params stores only a data-free summary of non-default values; versions come from `importlib.metadata`; the history survives an h5ad round trip. `get_history` raises TypeError for anything that is not AnnData/sctidy_object; `set_history_recording` accepts only bool and returns the old value (a process-level switch, on by default); `methods_text` needs exactly one of `data` or `session=True`. See [ANALYSIS_HISTORY.md](ANALYSIS_HISTORY.md).

### `records`

```python
tidy_records(data, path=None, *, keys=None)
```

Reads one step record (`uns['sctidy'][<step>]`, dotted path such as `'ambient_rna'` or `'qc_filter.thresholds'`) from every sample of a `{sample_id: object}` dict, one object, or the per-sample records of a merged object, into one DataFrame with a `sample_id` column. A dict of scalars gives one row per sample, a dict of dicts one row per entry (`key`), a table its rows; `path=None` lists the records. Also `sctidy_dict.tidy_records` and `sctidy_object.tidy_records`. Read-only; not recorded in the history.

### `object_io`

```python
read_sc_object(path, *, platform='auto', format='auto', object_name=None, assay=None, source_kind=None, rscript=None, timeout=None, matrix_file=None, feature_file=None, barcode_file=None, metadata_file=None, orientation=None, metadata_id_column='obs_id', counts_layer=None, data_layer=None, scale_layer=None, x=None, reductions=None, feature_policy=None, value_type=None, samples=None, gene_column=None, **platform_options)
create_sc_object(counts, *, obs=None, var=None, obs_ids=None, feature_ids=None)
read_sc_objects(paths, *, object_names=None, assay=None, counts_layer='counts', data_layer=None, scale_layer=None, x='counts', reductions=True, feature_policy='strict', rscript=None, timeout=120)
```

`read_sc_objects` is the Seurat batch entry point and returns a single `dict[str, sctidy_object]`. It accepts a single trusted RDS/RData path, a name→path mapping, or a sequence of paths without stem collisions. Objects inside multiple files are named `file_alias::object_name`, and `object_names` selects the final keys explicitly. It does not merge, does not split layers, does not run in parallel and does not save. Any failure raises for the whole call; objects are converted one by one, but the result dict holds the total memory. Naming, selection, reporting and deserialization boundaries: [OBJECT_IMPORT.md](OBJECT_IMPORT.md#batch-seurat-entry-point-read_sc_objects).

When `read_sc_object` reads a Seurat object it takes the strict Seurat path (None arguments take the Seurat defaults `counts_layer='counts'`, `x='counts'`, `reductions=True`, `feature_policy='strict'`, `timeout=120`) and reuses the existing R sparse/typed JSON bridge: DefaultAssay, required counts, optional explicit data/scale, and by default all existing embeddings are kept (`reductions=True`). It returns a single sctidy_object. When the exact Seurat reduction `umap` is missing, the single and batch entry points give one UserWarning per object with file/object context and record it in the import report; reading still succeeds, and no reduction is computed. Names are case-sensitive and map unchanged to `X_<name>`; custom names are not guessed; a barcode mismatch still raises. `reductions=False` skips loading and the missing-UMAP notice. For single and batch reads, `feature_policy='strict'` by default requires the same feature set across splits; only an explicit `'union'` uses the zero-filled union Seurat-compatible representation and reports per-layer coverage and missing features. This does not prove that missing measurements are true zeros, and the same-axis constraint for data/scale is not relaxed. Trusted files only. Split counts, scale with a different feature axis and the boundaries of unconverted state are described in [OBJECT_IMPORT.md](OBJECT_IMPORT.md#seurat-input-read_sc_object). The SCE/matrix and historical Seurat behaviour of the old general `read_sc_object` stay compatible; for new Seurat imports the dedicated entry point is recommended.

`read_sc_object` and `create_sc_object` both return `sctidy_object`. Creation accepts only obs×features counts; axis ID and metadata alignment rules are in [OBJECT_IMPORT.md](OBJECT_IMPORT.md). Read parameters/format support, axis orientation and R report boundaries are also in that document. `r_object_bridge._read_r_adata`/`_read_r_object` are private implementations of the bridge module, not public APIs.

## RNA velocity

`velocity_loom.add_velocity_layers_from_loom(data, loom_files, *, sample_column='sample_id', gene_attribute='Gene', var_column=None, layers=('spliced', 'unspliced', 'ambiguous'), min_cell_fraction=0.9, overwrite=False)` adds `spliced`/`unspliced` (and `ambiguous`) integer sparse layers from existing velocyto loom files to an object processed elsewhere, matching cells per sample by bare barcode and genes by symbol or Ensembl accession; X, embeddings and graphs are unchanged. `sctidy_object.add_velocity_layers_from_loom` forwards to it. Details: [VELOCITY_ANALYSIS.md](VELOCITY_ANALYSIS.md).

`velocity_analysis.prepare_velocity_input(data, velocity_data, *, source, spliced_source, unspliced_source, obs_ids=None, feature_ids=None, barcode_map=None, cell_policy='exact', gene_policy='exact', overwrite=False, inplace=False, invert=False)` only does explicit ID alignment and count-layer preparation, and returns a copy of the type of the first input. It does not run a model and does not save. `sctidy_object.prepare_velocity_input` / `prepare_velocity_input` are the matching forwards.

`velocity_analysis.run_velocity(data, *, method='scvelo', n_jobs=1, random_seed=42, min_shared_counts=20, n_top_genes=2000, n_pcs=30, n_neighbors=30, dynamical=False, counts_source='layer:counts', velocity_data=None, spliced_source=None, unspliced_source=None, barcode_map=None, cell_policy='exact', gene_policy='exact', add_metrics=True, overwrite=False, inplace=False)` is a separate CPU stochastic inference entry point. It runs Seurat HVG on a temporary log X of normalized counts, filters genes, outputs log1p X and then runs fresh PCA/neighbors/moments/velocity/velocity graph and, with `add_metrics=True` (default), `velocity_confidence` and `velocity_pseudotime`, so the result goes straight to `plot_velocity_result` once a UMAP exists; n_top_genes=None selects no HVG. With `velocity_data` it first attaches the splice counts with `prepare_velocity_input` (preparation and analysis in one call). It returns only a copy and does not support inplace or dynamical training. Conflicts and exact source semantics: [VELOCITY_ANALYSIS.md](VELOCITY_ANALYSIS.md).

`cellrank_analysis.run_cellrank_transition(data, *, expression_source='layer:Ms', velocity_source='layer:velocity', neighbors_key='neighbors', backward=False, n_jobs=1, random_seed=42, transition_key='cellrank_transition', overwrite=False, inplace=False)` computes a deterministic transition from explicit layers and an existing graph and writes it to obsp; it does not compute fate. `run_cellrank_fate(data, *, terminal_states, transition_key=None, n_jobs=1, overwrite=False, inplace=False)` accepts explicit name→barcode lists and uses the GPCCA direct CPU solver to write a fate DataFrame on the same axis to obsm. Changing terminal sets reuses the saved transition key by default. Changed matrices or keys, conflicting outputs and legacy results without fingerprints require `overwrite=True`. There is no automatic terminal-state inference. See [CELLRANK.md](CELLRANK.md).

`velocity_analysis.run_velocity_batch(datasets, *, method='scvelo', annotation_column=None, n_jobs=1, random_seed=42, min_shared_counts=20, n_top_genes=2000, n_pcs=30, n_neighbors=30, dynamical=False, counts_source='layer:counts', add_metrics=True, overwrite=False, output_h5ad=None)` calls `run_velocity` serially on an explicit dataset_id→object dict and returns `{dataset_id: result}` in the same order. All inputs are validated before running. By default no files are written; only an explicit `output_h5ad` dict writes new h5ad files (existing files are never overwritten).

`velocity_analysis.plot_rna_velocity(data, *, color, plot='stream', reduction='umap', smooth=0.8, min_mass=1.0, point_size=None, point_alpha=None, color_values=None, expression_colors=None, expression_range=None, title=None, axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300)` draws scVelo/Scanpy velocity plots on a copy as plotnine ggplots: a single color returns one ggplot, and a list returns `{color: ggplot}` displayed once as one combined figure (8×8 inches; resize with `+ theme(figure_size=(w, h))` or `figsize`). `plot_velocity_result(data, *, method, annotation_column, smooth=0.8, min_mass=1.0, time_cmap='coolwarm', point_size=None, point_alpha=None, title=None, axis_labels=True, legend_position='right', show=True, save=None, dpi=300)` shows the existing metric panels for scvelo/velovi (the UniTVelo backend was removed; `method='unitvelo'` raises ValueError) plus an annotated stream plot, and returns `{'embedding': composition, 'stream': ggplot}` (10×8 and 8×8 inches; resize with `+ theme(figure_size=(w, h))`, and `& theme(...)` for every embedding panel); metrics are only shown, not computed. `cellrank_analysis.plot_cellrank_result(data, *, title=None, axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300)` draws the terminal-state membership and fate probabilities from run_cellrank_fate and returns `{'terminal_states': composition, 'fate_probabilities': composition}` (plotnine, 10×8 inches each; resize with `+ theme(figure_size=(w, h))`). Size conventions: [COMMON_API_SEMANTICS.md](COMMON_API_SEMANTICS.md#figure-size). The plotnine functions display once by default after optional saving; a dict of plots is displayed once as one combined figure. Use `show=False` for editable figures. `plot_rna_velocity` accepts a file for a single name and a directory for a sequence (`<column>.png`). `plot_velocity_result` requires a directory (`embedding.png`, `stream.png`). CellRank displays both compositions once after optional export. All three preserve input. the sctidy_object methods `plot_rna_velocity`, `plot_velocity_result`, `plot_cellrank_result` (and snake_case) only forward. The py_scripts port mapping and items not ported are in [VELOCITY_ANALYSIS.md](VELOCITY_ANALYSIS.md) and [CELLRANK.md](CELLRANK.md).

scVelo/CellRank are optional dependencies. In the test environment scVelo 0.3.4 and CellRank 2.3.3 can be imported; UniTVelo/VeloVI cannot (the plotting entry points only read their result fields and do not need these two packages). Synthetic numeric validation with real backends used scVelo 0.3.4/CellRank 2.0.7 in a separate virtual environment; that dependency path is not injected into the public API. This is not publication-level validation of biological results.

## Seurat 6 sample-level ports (batch 1)

Native Python ports of four Seurat 6.0.1 functions; R is a test oracle only (no rpy2/Rscript at runtime). Mapping, deviations and boundaries: [SEURAT6_SAMPLE_LEVEL.md](SEURAT6_SAMPLE_LEVEL.md); oracles: `tests/test_seurat6_batch1_r_oracle.py`.

```python
sc_sample_density.normalize_chi_squared(counts)
dimensionality.run_diffusion_map(data, *, source, mask_var=None, n_comps=20, metric='cosine', distance_matrix=None, weight_by_var=True, key_added='diffmap', random_seed=101, overwrite=False, inplace=False)
trajectory_differential_expression.run_trajectory_de(adata, *, trajectory_column, counts_source, data_source, latent_columns=None, cells=None, features=None, log2_fc_cutoff=0.0, quantile_breaks=(1/3, 2/3), min_pct=0.1, min_count=10, pseudocount=1.0, complete_results=False, invert=False)
sc_annotated_heatmap.plot_annotated_heatmap(adata, *, features, sort_by, source, annotation_columns=None, annotation_colors=None, limits=(-2, 0, 2), colors=('#4575b4', 'white', '#d73027'), cluster_rows=False, cluster_columns=False, show_column_names=False, row_font_size=12, title=None, axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300)
```

- `normalize_chi_squared` (R `NormalizeChiSquared`): landmark × sample raw counts → Pearson residuals; DataFrame in → DataFrame out, otherwise dense ndarray; 0/0 → 0; input never modified.
- `run_diffusion_map` (R `RunDiffusionMap`, destiny 3.28.0): not scanpy `tl.diffmap`. Returns AnnData (copy by default) with obsm `X_<key_added>` and uns `<key_added>` (`stdev` = destiny eigenvalues, `sigma`, `features`, `params`); `source` must be given explicitly (Seurat default is `scale.data`).
- `run_trajectory_de` (R `TrajDETest`, glmGamPoi 1.26.0 model): returns one DataFrame indexed by feature, sorted by `p_value` (R `p_Traj`), with `fdr` as R's `adj_pval`, `beta_trajectory` as `beta_Traj` and (with `complete_results=True`) `log2_fold_change` as glmGamPoi `lfc`; overdispersion is the root of glmGamPoi's score (upstream log-likelihood defect not copied).
- `plot_annotated_heatmap` (R `PlotAnnotatedHeatmap`, circlize `colorRamp2` LAB colours, ComplexHeatmap order): returns a matplotlib `Figure`; body axes label `heatmap_body`, annotation axes `annotation:<column>`. The figure size is derived from the row count, annotations and label widths; override it afterwards with `fig.set_size_inches(w, h)`.

## Seurat 6 sample-level ports (batch 2: scSLIDE workflow)

The rest of the scSLIDE sample-level workflow in `sc_sample_density`, all pure Python; private numerics are in `_scslide_core` and the R `set.seed`/`sample` port is in `_r_random`. Every function is non-mutating and never saves. Mapping, measured errors, deviations and boundaries: [SEURAT6_SAMPLE_LEVEL.md](SEURAT6_SAMPLE_LEVEL.md). Oracles: `tests/test_seurat6_batch2_r_oracle.py`.

```python
sc_sample_density.sketch_data(adata, *, source=None, n_cells=5000, method='LeverageScore', features=None, layer_column=None, random_seed=123)
sc_sample_density.sketch_data_by_group(adata, *, source=None, groupby=None, n_cells=1000, method='Uniform', features=None, layer_column=None, min_cells_per_group=10, random_seed=123)
sc_sample_density.quick_cor_test(adata, *, source=None, response, groupby=None, cor_cutoff=None, top_prop=0.01, min_pct=0.1, min_cells=100)
sc_sample_density.run_pls(adata, *, source, response, features=None, n_comps=20, method='plsr')
sc_sample_density.project_cell_embeddings(query, reference, *, query_source=None, reference_source=None, loadings, n_comps=None)
sc_sample_density.find_sm_nn(adata, *, reduction, landmarks, dims=None, k_nn=20, l2_norm=True)
sc_sample_density.find_mm_nn(adata, *, reductions, landmarks, dims=None, k_nn=20, knn_range=200, l2_norm=True, fix_wnn_weights=None)
sc_sample_density.generate_sample_object(data, *, neighbors, groupby, k_nn=5, normalization_method='ChiSquared', scale_factor=10000.0, rename_column=None, add_metadata=True, cells=None)
sc_sample_density.prepare_sample_object(adata, *, source=None, response, variable_features, modality='multi', reduction='pca', n_dims=30, add_hvg=True, groupby_cor_test=None, sketch_training=True, groupby_sketch=None, n_cells_per_group=1000, training_sketch_method='Uniform', n_cells_landmark=2000, landmark_sketch_method='LeverageScore', n_comps=10, k_nn=5, knn_range=200, l2_norm=True, fix_wnn_weights=(0.5, 0.5), training_cells=None, landmark_cells=None)
```

- `sketch_data` / `sketch_data_by_group` (R `SketchData` / `SketchDataByGroup`): return `{'cells', 'leverage_score'}`. `cells` holds the selected obs names in adata order; subset with `adata[result['cells']]`. Uniform selection is identical to R because R's RNG, including `set.seed(seed + group_index + layer_index)`, is reproduced. `n_cells` takes an int, a sequence or a mapping, with R `ncells` semantics.
- `quick_cor_test` (R `QuickCorTest`): returns `{'features', 'features_by_group', 'correlations'}`. `features` is R's `unlist = TRUE` output; `features_by_group` is the `unlist = FALSE` output.
- `run_pls` (R `RunPLS`, `pls.function = 'plsr'`, pls 2.9.0 kernelpls): sparse sources are rejected as in R, except the `scale_data(mask_var=...)` CSR layer, which is read as its exact dense equivalent. Returns a dict with `scores`, `projection` (R feature loadings), `loadings`, `stdev` (R `Xvar`), `x_total_var`, `R2`, `RMSEP` (responses × `(Intercept)`, `1 comps`, …), `response` and `features`. `cppls` / `spls` raise `NotImplementedError`.
- `project_cell_embeddings` (R `ProjectCellEmbeddings`, `scale = TRUE`, LogNormalize): returns a cells × components DataFrame.
- `find_sm_nn` / `find_mm_nn` (R `FindsmNN` / `FindmmNN`): exact kNN. They return `{'indices', 'distances', 'cells', 'landmarks'}`; `find_mm_nn` also returns `weights`, `sigma` and `nearest_dist`. Indices are 0-based landmark positions.
- `generate_sample_object` (R `GenerateSampleObject`): returns samples × landmarks in the input container type (AnnData or `sctidy_object`). On a wrapper, call `obj.generate_sample_object(neighbors=neighbors, groupby='sample')`. `X` holds the normalised values and `layers['counts']` the raw neighbour counts; it also sets `var['landmark']` and `uns['sample_object']`.
- `prepare_sample_object` (R `PrepareSampleObject`): returns `{'training_cells', 'features', 'cor_test_features', 'landmarks', 'pls', 'embedding', 'neighbors'}`. Pass `neighbors` to `generate_sample_object`.

## All local public definitions and returns

### `differential_expression`

```python
run_pseudobulk_de(adata, *, source, group, condition, biological_unit, reference, contrast, design_mode='independent', sample_column='sample_id', groupby='group', categorical_covariates=None, numeric_covariates=None, min_count=10, min_samples=2, alpha=0.05, max_values=1000000, method='deseq2', robust=False, leave_one_out=False)
```

The default call returns a DataFrame for all source features. With `leave_one_out=True`, `result` holds that table and `leave_one_out` holds [unit sensitivity](SAMPLE_INFERENCE.md#leave-one-unit-out). The default `method='deseq2'` runs the built-in native port of DESeq2 1.54.0 (`sctidy._vendor.deseq2`; PyDESeq2 is not imported). `'pydeseq2'` is a deprecated alias (results are bit-for-bit identical; it emits a FutureWarning, and attrs and history record `'deseq2'`). `method='edger_qlf'` uses the native edgeR 5.0.0 quasi-likelihood port instead (filterByExpr(design), TMM, glmQLFit legacy=FALSE, glmQLFTest) and adds a `log_cpm` column; see [EDGER_QL.md](EDGER_QL.md).

### `dimensionality`

```python
run_pca(data, *, source, route=None, n_comps=30, mask_var=None, key_added='pca', random_seed=0, overwrite=False, inplace=False)
```

Native AnnData; an independent copy by default; inplace=True returns the same object, modified in place. Write/overwrite families: see below. The PCA input copies only the features selected by `mask_var` (`mask_var=None` means all features); Scanpy receives a temporary AnnData that holds only the selected features. Loadings of unselected features are exactly 0. The CSR scaled layer written by `scale_data(mask_var=...)` is densified only on the selected columns and goes through Scanpy dense PCA; other sparse sources go through Scanpy sparse PCA. The solver follows the route: `svd_solver='covariance_eigh'` on the Seurat route, `'arpack'` on the scanpy route (`route=None` follows the workflow profile); both are exact.

```python
build_neighbors(data, *, route=None, reduction=None, dims=None, n_neighbors=None, key_added=None, prune_snn=None, nn_method=None, random_seed=None, overwrite=False, inplace=False)
```

Native AnnData; an independent copy by default; inplace=True returns the same object, modified in place. `route` (`'scanpy'` or `'seurat'`; `None` follows the workflow) selects the route; arguments of one route raise on the other. Write/overwrite families: see below and the Seurat SNN section.

```python
run_scanpy_umap(data, *, neighbors_key=None, key_added='umap', min_dist=0.5, spread=1.0, n_components=2, random_seed=0, overwrite=False, inplace=False)
```

Native AnnData; an independent copy by default; inplace=True returns the same object, modified in place. Write/overwrite families: see below.

```python
find_clusters(data, *, route=None, cluster_method=None, graph_key=None, resolutions=None, random_seed=0, cluster_prefix=None, modularity_function=None, n_start=None, n_iter=None, group_singletons=None, leiden_method=None, overwrite=False, inplace=False)
```

Native AnnData; an independent copy by default; inplace=True returns the same object, modified in place. `route` (`'scanpy'` or `'seurat'`; `None` follows the workflow) selects the route; one column `[<cluster_prefix>_]<route>_<cluster_method>_res_<r>` per resolution. Write/overwrite families: see below and the Seurat SNN section.

```python
run_diffusion_map(data, *, source, mask_var=None, n_comps=20, metric='cosine', distance_matrix=None, weight_by_var=True, key_added='diffmap', random_seed=101, overwrite=False, inplace=False)
```

Native AnnData; an independent copy by default; inplace=True returns the same object, modified in place. Native port of Seurat 6 `RunDiffusionMap` (destiny); see [SEURAT6_SAMPLE_LEVEL.md](SEURAT6_SAMPLE_LEVEL.md).

### `object_display`

```python
glimpse(obj, *, max_items=5, max_columns=20, width=100)
peek(obj, *, n=10, max_columns=20, width=100)
```

Returns `None`; prints only to the current stdout. Full contract: see below.

### `pseudobulk_design`

```python
build_pseudobulk_design(samples, *, condition, biological_unit, design_mode, categorical_references, numeric_terms=None, interactions=None, subject_reference=None, sample_column='sample_id', groupby='group')
run_pseudobulk_design_de(adata, *, source, group, condition, biological_unit, design_mode, design, contrast, sample_column='sample_id', groupby='group', min_count=10, min_samples=2, alpha=0.05, max_values=1000000, method='deseq2', robust=False)
```

The builder returns a dict with `design_matrix` and `column_mapping`; the runner returns the eight-column native DataFrame for all source features. Supports an explicit exact sample-ID design matrix and complete named contrasts; multiple conditions, covariates, explicit pairwise interactions, and incomplete subject fixed-effect designs that are estimable and meet the independent support minimum. It is not a mixed model, does not model arbitrary within-subject covariance, and does not provide shrinkage for arbitrary contrasts. See [PSEUDOBULK_DESIGN.md](PSEUDOBULK_DESIGN.md). The old independent/complete-pairing entry points are unchanged. `method='edger_qlf'` uses the edgeR QL port in the same way as `run_pseudobulk_de` (see [EDGER_QL.md](EDGER_QL.md)).

### `pipeline`

```python
compile_pipeline(source: str, filename='<pipeline>')
```

types.CodeType; only compiles trusted source code, does not execute it.

```python
exec_pipeline(source, namespace=None, filename='<pipeline>')
```

dict; executes and returns the passed namespace (same identity; a new one is created when None). It writes to the namespace and is not a sandbox.

```python
main()
```

int CLI status 0/2; sets sys.argv/sys.path/__main__; not a scientific API; execution errors can propagate.

### `pipeline_interactive`

```python
enable_pipeline(shell=None)
```

None; writes the specified shell hooks; enabling again is idempotent.

```python
disable_pipeline(shell=None)
```

None; removes the hooks owned by this shell and keeps third-party changes.

```python
pipeline_enabled(shell=None)
```

bool; only checks the identity of known direct hooks.

### `sample_analysis`

```python
summarize_composition(adata, *, sample_column, groupby=None, samples=None, groups=None, denominator='all', missing='error')
```

pandas.DataFrame; read-only, complete samples × groups.

```python
aggregate_pseudobulk(data, *, sample_column, groupby=None, source=None, samples=None, groups=None, min_cells=1, missing='error')
```

New AnnData or `sctidy_object` matching the input; CSR int64 X and a complete support audit table; the input is not modified.

```python
check_sample_design(samples, *, condition, biological_unit, sample_column='sample_id', categorical_covariates=None, numeric_covariates=None, pair_column=None, reference=None)
```

dict: condition_summary/design_matrix/diagnostics/design_info; descriptive checks only.

```python
calibrate_unit_sensitivity(controls, *, scales, unit_columns=None)
```

Returns one maximum per independent control panel for use as a
[sensitivity reference](SAMPLE_INFERENCE.md#compare-against-control-panels).

```python
summarize_unit_sensitivity(results, *, unit_columns=None, min_abs_change=None, reference=None)
```

Compares named leave-one-unit-out results on their union of unit IDs.
Returns `summary`, `detail` and `events` tables. See the
[cross-analysis example](SAMPLE_INFERENCE.md#compare-deletions-across-analyses).

### `scanpy_workflow`

```python
normalize_log1p(data, *, source, target_sum=10000.0, layer='lognorm', set_x=False, route='scanpy', overwrite=False, inplace=False)
```

Native AnnData; an independent copy by default; inplace=True returns the same object, modified in place. Write/overwrite families: see below.

```python
select_highly_variable(data, *, source, route=None, n_top_genes, batch_column=None, n_bins=20, span=0.3, batch_combine=None, exclude_genes=None, overwrite=False, inplace=False)
```

Native AnnData; an independent copy by default; inplace=True returns the same object, modified in place. Write/overwrite families: see below.

### `single_cell`

`Expression(matrix: Any, obs_ids: pandas.Index, feature_ids: pandas.Index)`: the actual name is Expression (there is no ExpressionResult). It is a public NamedTuple return container, not a new AnnData class.

```python
get_metadata(adata, *, columns=None)
```

Independent pandas.DataFrame with explicit IDs; read-only.

```python
get_features(adata, *, columns=None)
```

Independent pandas.DataFrame with explicit IDs; read-only.

```python
get_embedding(adata, key)
```

Independent pandas.DataFrame with explicit IDs; read-only.

```python
get_expression(adata, *, source, obs_ids=None, feature_ids=None, order='original', copy=True, invert=False)
```

Expression; matrix/obs_ids/feature_ids; can stay sparse; an independent matrix copy by default; copy=False does not guarantee zero copy.

```python
fetch_data(adata, *, obs_columns=None, feature_ids=None, source=None, embeddings=None, max_values=1000000, invert=False)
```

Independent pandas.DataFrame with explicit IDs; read-only.

```python
subset(adata, *, obs_ids=None, feature_ids=None)
```

Independent native AnnData; keeps the source axis order and warns that old representations/graphs/uns need to be re-evaluated.

```python
set_metadata(adata, table, *, columns=None, id_column='obs_id', overwrite=False, allow_partial=False, inplace=False)
```

Native AnnData; an independent copy by default; inplace=True returns the same object, modified in place. Write/overwrite families: see below.

```python
map_annotations(adata, *, groupby=None, mapping, column, overwrite=False, unmapped='error', inplace=False)
```

Native AnnData; an independent copy by default; inplace=True returns the same object, modified in place. Write/overwrite families: see below.

```python
transfer_annotations(parent, child, *, columns, overwrite=False, inplace=False)
```

Native AnnData; an independent copy by default; inplace=True returns the same object, modified in place. Write/overwrite families: see below.

```python
set_embedding(data, embedding, *, key='X_umap', columns=None, overwrite=False, inplace=False)
```

Import finite real coordinates into `obsm[key]` without changing the cell axis. `key` must be a nonempty string starting with `X_`. A nonempty `(n_obs, 2)` ndarray is positional. Returns a copy of the input type (AnnData or `sctidy_object`) by default; `inplace=True` returns the original object and rejects views.

DataFrames and CSV files use unique, case-sensitive column names. The default CSV header is `cell_id,UMAP_1,UMAP_2`. Every record must have the same number of fields as the header. CSV IDs are read as text: `001`, `1`, `True` and `NA` retain their spelling. Numeric and boolean values in a DataFrame ID column are not strings and are rejected.

Use `cell_id` or `obs_id` (if both are present, their strings must match row by row, regardless of dtype), otherwise the unique DataFrame index. IDs must be nonblank strings covering `obs_names` exactly once, without whitespace trimming. Rows are reordered to `obs_names`. A default `RangeIndex` is invalid: supply a `cell_id` column, specify `columns` or pass a positional ndarray. Without the `UMAP_1`/`UMAP_2` pair, exactly two non-ID columns are required, in table order. For DataFrame and CSV inputs, explicit `columns=(id_col, x_col, y_col)` overrides this selection and ignores other ID columns. Passing non-`None` `columns` with an ndarray raises `ValueError`.

Each cell needs two finite real coordinates. Positional arrays are copied before validation and replacement warnings; masked coordinates are rejected.

Only writes to `X_umap` are blocked when the registered `umap` reduction points to another physical key. Registrations and defaults are not changed. Existing keys require `overwrite=True`. Replacement emits a `UserWarning` if a registered reduction or the default reduction references the key, and warns about detected downstream dependencies. Retained results are not recomputed.

### `visualization`

```python
summarize_expression(adata, *, source, features, groupby=None, groups=None, expression_threshold=0.0, missing_groups='error', statistics=None, sample_column=None, nonzero_only=False)
```

pandas.DataFrame; support counts plus statistics columns in the requested order; read-only. The default is still the seven columns of support/mean/threshold fraction. `statistics` can add `median`, `sd`, `min`, `max`, `q25`, `q75`, `sum`; `sample_column` switches to subgroup × sample × gene (one unit per sample, instead of pooling cells of the same group); `nonzero_only=True` computes the numeric statistics only in cells that express the gene (`pct_expressing` is still computed over all valid cells). Zeros are part of the true distribution and are counted by default. If `source='layer:counts'` contains negative or non-integer values, a warning says that the data may already be normalized/log-transformed.

```python
plot_embedding(adata, *, reduction='umap', color=None, components=(0, 1), palette=None, na_color='#bdbdbd', point_size=8.0, point_alpha=0.8, ax=None, color_values=None, title=None, axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300)
```

Native matplotlib.axes.Axes; returns the caller's ax (same identity) or the Axes of a new figure; preserves AnnData and displays once after optional saving.

```python
plot_feature(adata, *, reduction='umap', source=None, feature, components=(0, 1), cmap='viridis', na_color='#bdbdbd', point_size=8.0, point_alpha=0.8, ax=None, feature_label=None, expression_colors=None, expression_range=None, title=None, axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300)
```

Native matplotlib.axes.Axes; returns the caller's ax (same identity) or the Axes of a new figure; preserves AnnData and displays once after optional saving.

### `topic_regulatory_map`

```python
plot_topic_regulatory_map(adata, *, state_column, topics_key='topic_activity', edges, state_topics, cloud_states=None, topic_tags=None, reduction='umap', score_cutoff=0.25, n_top_cells=5000, min_node_distance=None, topic_colors=None, state_colors=None, ring_colors=None, cloud_colors=None, point_size=0.35, point_alpha=0.22, cloud_size=0.45, cloud_alpha=0.14, node_size=175, source_node_size=245, row_titles=None, panel_labels=None, show_legend=True, title=None, figsize=None, show=True, save=None, dpi=300)
```

Native matplotlib Figure with two rows (TAP/TRS) and one column per state; returns a new Figure, preserves AnnData and displays once after optional saving. Topic activity comes only from an obs-aligned DataFrame in obsm and edges from an explicit table; no activity, score or edge is computed here. The palette is recorded in `sctidy.plotting._palette_data` and available as the named palette `'topic_regulatory'` (`sctidy_palette(n, 'topic_regulatory')`, `get_colors(data, column, palette='topic_regulatory')`; 15 exact anchors for up to 15 groups, then equally spaced linear sRGB interpolation above 15).

## pp/dimensionality.py: outputs, validation and write contract

| Full function signature (each returns the same native AnnData or an independent copy) | Native default output | Output with custom `key_added='alt'` |
| --- | --- | --- |
| `run_pca(data, *, source, route=None, n_comps=30, mask_var=None, key_added='pca', random_seed=0, overwrite=False, inplace=False)` | obsm `X_pca`, varm `PCs`, uns `pca` | obsm `X_alt`, varm `alt`, uns `alt` |
| `build_neighbors(data, *, route=None, reduction, dims=None, n_neighbors=None, key_added=None, prune_snn=None, nn_method=None, random_seed=None, overwrite=False, inplace=False)` | `'scanpy'`: uns `neighbors`, obsp `distances`/`connectivities`; `'seurat'`: obsp `snn`/`snn_nn` | `'scanpy'`: uns `alt`, obsp `alt_distances`/`alt_connectivities`; `'seurat'`: obsp `alt`/`alt_nn` |
| `run_scanpy_umap(data, *, neighbors_key, key_added='umap', min_dist=0.5, spread=1.0, n_components=2, random_seed=0, overwrite=False, inplace=False)` | obsm `X_umap`, uns `umap` | obsm `X_alt`, uns `alt` |
| `find_clusters(data, *, route=None, cluster_method=None, graph_key=None, resolutions=None, random_seed=0, cluster_prefix=None, modularity_function=None, n_start=None, n_iter=None, group_singletons=None, leiden_method=None, overwrite=False, inplace=False)` | obs string categorical `<method>_<cluster_method>_res_<r>` per resolution (e.g. `scanpy_leiden_res_1_0`, `seurat_leiden_igraph_res_0_8`) | no `key_added`; `cluster_prefix='alt'` gives `alt_scanpy_leiden_res_1_0` |
| `run_diffusion_map(data, *, source, mask_var=None, n_comps=20, metric='cosine', distance_matrix=None, weight_by_var=True, key_added='diffmap', random_seed=101, overwrite=False, inplace=False)` | obsm `X_diffmap`, uns `diffmap` (`stdev`/`sigma`/`features`/`params`) | obsm `X_alt`, uns `alt` |

In native Scanpy PCA/UMAP a custom key does not get `X_`; this adapter moves the results explicitly so that the mapping in the table holds.
Results can still be consumed by native AnnData/Scanpy; no other data model is introduced.

**Shared inputs, randomness, commit boundary.** All four operations accept only explicit valid AnnData axes and keys; backed objects are rejected, inplace writes to a view are rejected, and `inplace=False` returns an independent object. `random_seed` must be a non-bool integer in the uint32 range, default 0; None or RandomState are not accepted, and bitwise agreement across versions is not promised. By default `inplace=False` returns an independent object; explicit `inplace=True` returns the same object modified in place. Validation and computation are done first in a temporary result and then committed, so a failure leaves no half-written state. Explicit `inplace=True` does not copy the full matrix. The default shares the input's matrices with the result as read-only aliases (slot-level sharing, see COMMON_API_SEMANTICS.md), copies metadata and uns, never densifies a whole sparse matrix, and keeps unrelated matrices, metadata and existing results; this is not a concurrency, memory or disk transaction guarantee. Keys must be non-blank strings without whitespace. The reserved names log1p/hvg/sctidy and the operation-specific pca/neighbors/umap name rules apply; sctidy_kind prevents overwriting across operations, and unlabelled native results must also have a compatible schema. If any key of the output family remains, `overwrite=False` rejects; `overwrite=True` replaces only the family of this operation. Non-canonical graphs referenced by the user are kept with a warning, not silently rewritten. `uns['sctidy']['dimensionality'][operation]` stores only the latest configuration, keeps unknown dict keys and rejects non-dict history nodes; it is not a full audit or automatic invalidation tracking.

**PCA.** `source` is given explicitly as `X` / `layer:<key>` / `raw`; the feature IDs of raw must match the main axis exactly. Input must be a finite, real, non-bool dense/sparse matrix, canonicalized internally to float64. `mask_var=None` selects all features; otherwise it must be an existing non-missing bool var column selecting at least two features. `n_comps` is a positive integer strictly less than `min(n_obs, n_selected_features)`. Centered ARPACK is used, and the full loadings of unselected features are zero. Degenerate input, non-finite values or ARPACK failure are converted to a clear ValueError.

**Neighbors.** `reduction` must correspond to an existing `obsm['X_<reduction>']`; X is not used. The representation must be finite real dense/sparse, aligned on the row axis, with at least 3 cells. `n_neighbors` must satisfy `2 <= n_neighbors < n_obs`; `n_pcs` is None or a positive integer not larger than the representation dimension. Fixed `method='umap'`, `metric='euclidean'`, `knn=True`. The temporary computation object copies only the selected embedding; the default return value still makes a full copy of the AnnData and keeps the source X, and outputs the distance/connectivity graphs and their explicit uns links.

**Graph, UMAP, Leiden.** The graph must be distinct sparse `n_obs × n_obs` distances/connectivities linked by the declared keys, finite and non-negative. connectivities must be symmetric within a 1e-7 tolerance and have at least one positive edge; distances can be all zero; isolated cells are allowed, and no biological validity is claimed. UMAP requires neighbour metadata with method=`umap` and fixes `init='random'`, `densmap=False`, `maxiter=200`. `min_dist` is finite, non-negative and not larger than the finite positive `spread`; `n_components` is a positive integer not larger than `n_obs-2`. The `params.use_rep` of the original neighbors cannot be overwritten, even with copy/overwrite=True. Leiden uses igraph, an undirected weighted graph and 2 iterations; resolution is positive. The output is a complete non-missing string categorical label column; there is no fallback and no guessing of celltype.

Read with `get_embedding(adata, key)` and
`get_metadata(adata, *, columns=None)`; the graph source keys are in
`adata.uns['neighbors']['connectivities_key']` / `distances_key`; graphs are not guessed by name.

## Main errors and warnings matrix

The types come from the source code and shared validators; they are not a promise that holds uniformly across modules. There is no explicit local raise of KeyError, but native pandas/AnnData/backend indexing can still propagate KeyError; there is no promise that all native errors are wrapped as ValueError.

| Module | Main boundaries |
|---|---|
| pipeline | Non-string input to compile gives TypeError; invalid RHS/scope/syntax gives SyntaxError; runtime exceptions from exec propagate unchanged (including KeyError); OSError when the CLI reads a file becomes status 2 |
| pipeline_interactive | No valid shell gives RuntimeError; loading the compiler can give ImportError; the syntax path gives SyntaxError; third-party hooks raise their native exceptions |
| single_cell | Non-AnnData/table/embedding types or deepcopy failure give TypeError; ID/source/missing column/conflict/budget/view/backed give ValueError; subset gives UserWarning |
| sample_analysis | Shared TypeError/ValueError; invalid counts, NA IDs and overflow give ValueError; an insufficient design returns diagnostics and is not treated as an exception |
| scanpy_workflow | Shared TypeError/ValueError; missing Scanpy/skmisc gives ImportError; native LOESS errors from the backend; zero library/stale downstream gives UserWarning |
| dimensionality | TypeError/ValueError, missing backend gives ImportError; PCA-specific ARPACK failure becomes ValueError, other native backend exceptions propagate; warnings for stale downstream/old non-canonical graph references |
| visualization | TypeError/ValueError; missing Matplotlib gives a native ImportError; excluding missing groups gives UserWarning; there is no guarantee that Axes are rolled back after plotting backend exceptions |
| Both DE modules | Shared TypeError/ValueError; the DESeq2 route is the built-in native port and does not need PyDESeq2; native exceptions from the final model such as RuntimeError/KeyError propagate; parametric failure → DESeq2 automatic locfit local trend (ported) with UserWarning |

Representative errors that can be run: `python scripts/validate.py tests --pattern test_validation_tools.py`; propagation of real backend failures and missing-dependency boundaries are also checked by the old DE/dimensionality suites.

## Full current data and operation contracts

The following includes the current general and per-module contracts. Together with the API signatures/source code above, it is the authoritative reference; contracts are not removed just because the README is shorter.

## plotting/visualization.py: read-only summary and display contract

**Read-only boundary.** Does not write uns/obs/var/matrices and does not automatically copy the whole AnnData. Views are supported and not materialized; backed objects are rejected explicitly, with a hint that the caller should use `to_memory()`.
Reuses the strict P1 obs/var ID/columns validation and the existing source helper; source accepts only explicit `X` / `layer:<key>` / `raw`;
raw.var IDs/columns are validated in the same way, and **a different feature axis is allowed**. features is a non-empty sequence of unique exact string IDs (not a bare str), in request order; symbol/species/celltype are not guessed, and duplicate symbols are not aggregated.
Only the selected values are validated; NaN/Inf in unselected features do not affect the request. dense/sparse must be non-bool real; selected Inf is rejected and NaN is kept. For sparse input, columns are selected first, then converted to float and duplicates are merged; the source bytes are not changed.
Summaries/features build an n_obs vector one feature at a time and do not densify the whole expression matrix; for embeddings only the two selected columns are converted to dense.
Negative expression values are valid; there is no implicit log/scale/normalization/clipping, sampling or jitter.

**The authoritative summary has seven columns** `group, feature, n_cells, n_valid, n_missing, mean, pct_expressing`, with exactly one row per group×feature.
source/threshold are determined by the explicit call; attrs only carry convenience information and are not an authoritative source.
groupby must be an obs string column or string categorical (real NA allowed; numeric/mixed labels rejected);
by default any missing group raises an error; with explicit exclude, a warning gives the number of excluded cells.
groups=None keeps unused categories in declared category order, and plain strings in observed order; explicit groups is a sequence of unique non-empty strings that may only take declared/observed labels, in request order.
The output group/feature categoricals are **explicitly ordered=True** to represent output order; this does not claim to inherit the input ordered flag, and the input categories are not modified.
n_cells is the support of the whole group, n_valid is the number of non-NaN values for the feature, and n_missing is the difference; mean uses non-NA values only;
`pct_expressing=100*count(value > expression_threshold)/n_valid`. Implicit zeros are valid and are counted correctly for negative thresholds; NA is never treated as 0.
For all-missing/unused groups the mean and percentage are NaN, while the support stays true (0 for unused); no fake 0 is filled in.
threshold is a finite non-bool real number, and negative values are allowed; **this is only a threshold percentage; for scaled data in particular it must not be called a detection rate or a biological marker conclusion**.
If a float64 sum/mean overflows, a clear error is raised instead of returning Inf; no p-values, DE or marker inference.

**Plotting.** basis must be an exact existing obsm key; `X_` is not added. components are exactly two different 0-based non-bool integers.
embedding accepts a numeric ndarray/sparse, or a DataFrame strictly aligned to the obs index that passes the P1 columns/no obs_id checks; only the two selected coordinates are checked for finiteness, and no cells are dropped.
Axis names are like `X_umap 1`, `X_umap 2`. color is an obs column name only: non-bool real continuous values allow NaN and reject Inf; bool is discrete and labelled True/False;
string object/stringdtype/categorical are discrete; numeric categorical and mixed object are rejected explicitly.
Continuous plots keep the original obs order and all points; NA is grey and not part of the colour bar; the colour bar is labelled with the color column name. An all-NA grey plot does not invent a colour bar range.
In discrete plots the legend shows only observed categories, in declared/observed order; NA appears once as Missing (if that clashes with a real label, <NA> is used and disambiguation continues dynamically).
`palette=None` uses the global default categorical palette (`hue` unless changed with `set_default_palette`). A partial `color_values` mapping overrides only the supplied labels. A `palette` dict must **cover the observed labels exactly, with no extras**; each colour is validated, and the uns palette is never read or written. Continuous plots/plots without color reject palette.
A feature plot reads exactly one feature; the title is the ID and the colour bar is like `geneA (layer:lognorm)`. Zero/constant values work normally; NaN is grey and separate, not in the colour bar; all-NaN builds no colour bar.

The dotplot reuses the same summary: the x axis is the feature request order, and the y axis from top to bottom is the declared/requested group order; colour = mean, without z-score;
**area = `max_size*(pct_expressing/100)`, and 0% means truly zero area**, so a 0% position with valid measurements can have no visible dot.
Groups with no valid values/empty groups are drawn as a grey x, with a single No valid cells legend entry; the 25/50/100% size legend is labelled Fraction above threshold (%);
the colour bar is built only when there are finite means, labelled `Mean (source)`. Call summary separately to check support; no extra table is mixed into the return value.

Matplotlib is imported only when plotting is called; without Matplotlib/Scanpy the module can still be imported and summaries computed.
point_size/max_size are finite positive numbers and alpha is finite in [0,1], all non-bool; na_color is validated explicitly through Matplotlib, and None is rejected (for transparent use the string 'none').
cmap is validated up front. If ax is given it must be a native Axes, and the same object is returned; otherwise exactly one new Figure is created.
The figure is built only after all verifiable inputs and numeric preparation are done, so an input failure leaves no new Figure behind; there is no promise that the caller's Axes are rolled back for arbitrary exceptions during Matplotlib drawing.
show/save are not called, the global backend/rcParams are not changed, and seaborn is not used; the caller manages the Figure lifetime.

## _utils/tidy_table.py: pandas metadata helpers (no public functions)

Only `_metadata_columns` (column-name validation) and `_copy_metadata` (deep copy including object cells) are kept, shared by `single_cell`, `verbs` and the private `_tidy_frame`; AnnData/SciPy are not imported. The old `rename_columns`/`mutate_columns`/`arrange_rows`/`distinct_rows` were removed; use `verbs.rename`/`mutate`/`arrange`/`distinct` instead (all accept a DataFrame; see [TIDY_VERBS.md](TIDY_VERBS.md)).

## core/single_cell.py: AnnData getters / setters contract

| Function | Contract and defaults |
| --- | --- |
| `get_metadata(adata, *, columns=None)` | `obs_id` + the selected obs columns; None means all |
| `get_features(adata, *, columns=None)` | `feature_id` + var columns; symbols may repeat and are not used for matrix indexing |
| `get_embedding(adata, key)` | Explicit obsm key; supports a 2-D ndarray or an aligned pandas DataFrame; array coordinates are named from `key:1`, a DataFrame keeps its column names |
| `get_expression(adata, *, source, obs_ids=None, feature_ids=None, order='original', copy=True, invert=False)` | `invert=True` excludes supplied obs and feature IDs independently in source order. Returns `Expression(matrix, obs_ids, feature_ids)`, not AnnData; source is required: `'X'` / `'layer:<key>'` / `'raw'`. raw uses its own var_names; an independent copy by default, without densifying; `copy=False` does not promise zero copy |
| `fetch_data(adata, *, obs_columns=None, feature_ids=None, source=None, embeddings=None, max_values=1000000, invert=False)` | `invert=True` excludes supplied feature IDs before the budget check. A combined wide table with `obs_id`, `obs:<name>`, `gene:<id>`; ndarray coordinates start at `<obsm key>:1`, DataFrames give `<obsm key>:<original field name>`; obs_columns=None extracts no metadata. Small amounts of expression need an explicit source; cells × selected genes over the budget are rejected before reading/densifying the matrix; without expression no source is needed. embeddings is a sequence of keys; e.g. `scores:T_cell` / `scores:B_cell` keep the field meaning; any collision of final names raises an error rather than overwriting |
| `subset(adata, *, obs_ids=None, feature_ids=None)` | An independent AnnData in the original axis order; keeps full metadata/categorical levels; native layers/obsm/obsp/varm are sliced in sync; the raw gene axis is not filtered with var. Warns that inherited representations, induced graphs and old results in uns need to be re-evaluated; it does **not** delete or recompute them automatically |
| `set_metadata(adata, table, *, columns=None, id_column='obs_id', overwrite=False, allow_partial=False, inplace=False)` | Aligned by ID, commits obs in one step; columns=None writes all non-ID input columns. By default all IDs must be covered and existing columns may not be overwritten; partial writes need allow_partial; unselected cells are untouched, and new columns are NA at unselected positions; NA is really written; all columns are validated before commit |
| `map_annotations(adata, *, groupby, mapping, column, overwrite=False, unmapped='error', inplace=False)` | Explicit cluster → annotation; missing/unmapped is an error by default, `'na'` writes NA, `'keep'` keeps the group value (missing stays NA); it does not keep an old target annotation. A missing mapping key is rejected |
| `transfer_annotations(parent, child, *, columns, overwrite=False, inplace=False)` | Partial backfill from child.obs by ID; unselected parent cells are untouched, and NA in child is also backfilled; internally uses the same safe setter; no clustering |
| `set_embedding(data, embedding, *, key='X_umap', columns=None, overwrite=False, inplace=False)` | Imports finite external 2D coordinates without recomputing or changing the cell axis; DataFrame/CSV IDs exactly cover and align to obs_names; `columns` is only supported for DataFrame/CSV inputs; does not register or alter reductions. |

### Example of meaningful embedding fields

```python
# Assume adata.obsm['scores'] is a DataFrame aligned to obs_names with columns T_cell/B_cell
scores = fetch_data(adata, embeddings=['scores', 'X_umap'])
# obs_id, scores:T_cell, scores:B_cell, X_umap:1, X_umap:2
# get_embedding(adata, 'scores') still returns T_cell / B_cell directly; its API is unchanged.
# If gene:g1 and field g1 of an embedding with key='gene' are both requested, ValueError is raised; nothing is overwritten.
```

### IDs, dtypes and modification boundaries

- IDs on both axes of every object must be unique, non-missing, non-blank strings. Explicit selection rejects empty lists, duplicates and unknown IDs; None means the whole axis. The default is source axis order; only get_expression can explicitly use `order='request'`. Booleans, integers, None or NaN are never coerced to strings to be used as IDs.
- A table ID name that clashes with existing metadata raises a clear error, and combined output also checks for final column-name clashes. Duplicate column names, missing IDs, extra IDs and writing lazy tables are rejected; lazy tables must be collected explicitly by the user. Writes accept a native pandas.DataFrame.
- All get tables are independent results; pandas output keeps the pandas categorical ordered flag, unused levels and nullable dtypes. pandas natively keeps categorical levels, ordered flag, nullable dtype, NA and valid zeros. When writing back to an **existing** categorical column, the target ordered flag is kept and new levels are appended in input category order (first-appearance order for non-categorical input); original levels are not dropped. A new categorical column follows the semantics of the input table. **Existing non-categorical target + categorical input**: a full overwrite reorders by ID and takes the input dtype (keeping unused levels and ordered); a partial write keeps the input levels first, then appends unselected old non-missing values in first-appearance order along the source axis, with the input ordered flag; it cannot just cast, which would turn old values into NA. None/NA at selected positions is really written.
- Plain object/string columns mixing strings and real NA, and all-NA string columns, keep strings and real missing values; missing values are not turned into strings. Numeric NaN stays NaN, nullable masks stay null, valid 0 is unchanged; NA is not dropped on its own. Mixed types that cannot be represented and non-string categorical levels raise an error by default, pointing to the pandas route; recursive copying of arbitrary custom objects is not promised.
- Independence boundary for pandas metadata: obs/var, get output of pandas obsm, fetch output, obs/var/raw.var and pandas obsm of subset, as well as setter input and object cells of the candidate are `deepcopy`'d cell by cell, not only relying on pandas `deep=True`. Index, categorical and nullable dtypes are kept; the expression matrix is not copied/densified extra for this. Nested list/dict or mixed-type plain nested metadata are handled by the existing pandas isolation boundary; pandas deep copy does not recursively guarantee arbitrary custom objects.
- Setters return an independent AnnData by default, so keep the return value; explicit `inplace=True` works in place and returns the same object. `inplace=False`, after the native copy, additionally isolates nested object metadata in obs/var/raw.var and pandas obsm (including unselected columns). Inplace writes to a view are rejected; view + inplace=False copies explicitly. backed writes and expression reads are rejected; call `.to_memory()` explicitly first. Disk files are never loaded/modified implicitly.
- If `deepcopy` of metadata fails, TypeError is raised and the commit is refused. There is no guarantee that any custom object's `__deepcopy__`, external references or arbitrary uns content can be isolated safely, and side effects of custom methods themselves cannot be undone. Failure atomicity is limited to the validate/build/commit boundary of this API; it is not global protection of external AnnData, a disk transaction or a concurrency guarantee. It cannot stop users from modifying `.obs`, counts or layers directly, and does not infer the biological meaning of X/raw. Native results were checked by passing small synthetic data directly to Scanpy `pp.calculate_qc_metrics(..., percent_top=None)`; this is not validation on a real analysis.

## stats/sample_analysis.py: shared sample and grouping contract

- **sample, library and patient are not assumed to be the same.** `sample_column` is an obs column; all non-missing IDs must be non-blank strings, and numbers, bool or NA are not converted to strings. obs_names / var_names follow the strict P1 unique-ID validation.
- `samples=None` only takes obs samples in first-appearance order. Explicit samples accept pandas / pandas.DataFrame (lazy tables are not collected); they must contain a unique non-blank string `sample_id`, cover all obs samples, may additionally declare samples with no cells, and keep the input row order. Pairing is not guessed from covariate values.
- Groups accept only non-empty strings or string categoricals; unused categories are validated too. `groups=None` uses the full categorical category order (including unused), otherwise first appearance. Explicit groups is a sequence of valid strings without duplicates and may only select observed or categorically declared groups; unknown spellings raise an error instead of silently filling 0. Selecting groups does not change the denominator or the sample support range; an empty selection gives an empty composition table, and pseudobulk raises an error because there are no eligible combinations.
- NA in sample IDs is always rejected. `missing='error'` rejects groupby NA by default; `'drop'` only excludes missing group labels, which are still counted in n_total/n_missing. Invalid non-missing values are rejected even with drop.
- Sample covariates that clash with the reserved columns `group/n_cells/n_total/n_labeled/n_missing/denominator_n/proportion/included/pseudobulk_id` are rejected. Alignment by sample ID is safe; pandas/AnnData keep categoricals, nullable dtypes and the P1 isolation boundary for plain nested metadata; the default Tibble dtype limits are the same as P1. None of these modify the input or maintain a new result container.

## stats/sample_analysis.py: composition and design contract

### `summarize_composition`

Signature: `summarize_composition(adata, *, sample_column, groupby, samples=None, groups=None, denominator='all', missing='error')`.

Returns a native pandas.DataFrame with one row per combination of the full sample × selected-group grid, including sample covariates and:
`sample_id, group, n_cells, n_total, n_labeled, n_missing, denominator_n, proportion`.
`n_labeled` is the number of cells with a non-NA label before group selection, and `n_missing=n_total-n_labeled`.
`denominator='all'` divides by the number of all cells in the sample; `'labeled'` divides by the number of all labelled cells and **is not recomputed when groups are selected**.
A sample with no cells has denominator 0 → proportion NA (pandas NaN), not 0; a sample with cells and a positive denominator where a group is not observed → valid proportion 0.
If all labels are missing, the labeled denominator is also NA; with drop + all the proportions can sum to less than 1. No significance test that treats cells as pseudo-replicates is done.

### `aggregate_pseudobulk`

Signature: `aggregate_pseudobulk(data, *, sample_column, groupby=None, source=None, samples=None, groups=None, min_cells=1, missing='error')`.

- `obj.aggregate_pseudobulk(sample_column='sample', groupby='celltype')` returns a new `sctidy_object`; the function returns AnnData for AnnData input. X is the CSR int64 sum of counts, and var is inherited from the selected source axis (raw can have more features). `source=None` resolves registered raw counts; explicit sources are `'X'` / `'layer:<key>'` / `'raw'`; backed objects need an explicit `to_memory()`.
- numpy dense / SciPy sparse only; values must be non-negative, finite integers. Integers stored as float are allowed; bool/complex, log decimals, NaN/Inf/negative values are not. The original sparse stored values (including duplicate entries) are validated first, then cast/summed. The conservative int64 upper bound is **the Python integer sum of all stored counts ≤ int64 max**; even if no single output overflows, a total over the limit is rejected explicitly. Floats beyond the representable int64 range are rejected; precision already lost before float storage cannot be recovered.
- sparse indicator @ counts; toarray is not called on the whole sparse matrix and nothing is densified per group. No averaging/normalization, and no named counts layer is created (in AnnData 0.13 the native layers[None] is a way to access X, not a copy made by this function).
- min_cells is a non-bool positive integer; only combinations with n_cells ≥ min_cells are output. Insufficient/empty combinations do not produce all-zero fake samples. If all combinations are insufficient, a clear error is raised. A real all-zero library with enough cells is kept.
- pb.obs has sample_id/group/n_cells, sample covariates and the total cell count of the sample; obs_names are assigned as stable unique `pb000001` and so on in sample table × groups order, instead of concatenating sample/group strings that can collide.
- The audit path **`pb.uns['sctidy']['pseudobulk']['support']`** is the full support table as a pandas DataFrame, including extra empty samples, unused groups and combinations not included: sample_id/group/n_cells/included/pseudobulk_id/n_total/n_labeled/n_missing and sample covariates. The pseudobulk_id of a combination not included is a real categorical missing value, not an empty string. The audit dict also records source/sample_column/groupby/min_cells/missing.
- An actual h5ad round trip has been checked for missing IDs in the audit, categoricals, nullable Int64 and sparse counts; `ad.settings` is not modified. There is no guarantee that arbitrary metadata can be serialized: kept nested Python objects, user-supplied pandas StringDtype and so on are still limited by the native AnnData writer (in 0.12, writing nullable strings needs the user to choose the matching setting explicitly or to prepare a compatible dtype beforehand); this function does not secretly change settings, drop dtypes or save files.

### `check_sample_design`

Signature: `check_sample_design(samples, *, condition, biological_unit, sample_column='sample_id', categorical_covariates=None, numeric_covariates=None, pair_column=None, reference=None)`.

The input is a sample table, not a cell table. biological_unit must be given explicitly; passing sample_id means the user explicitly declares that the biological replicate is the sample. patient=sample/library is not assumed by default.
NA in any requested ID/design column is rejected; condition/categorical/pair must be non-empty strings or string categories; numeric columns must be given explicitly and be finite non-bool real numbers. Duplicate names in the lists, clashes with condition and reuse across types are rejected.
Factors use only actually observed levels, ordered as R's `factor()` orders them (categoricals in category order, otherwise sorted strings); the first level is the baseline. reference defaults to the first condition level or an explicitly chosen real level.
Design construction, in the column order of R's `model.matrix(~ covariates + pair + condition)`: intercept + categorical covariates and pair fixed effects (added only once if already in the categorical list) + numeric covariates + condition reference dummies last; **no biological_unit fixed effect is added automatically**. With this layout the DESeq2 route reproduces R's `DESeq(design = ~ unit + condition)` and `~ covariates + condition`, whose ridge term (1e-6 on every coefficient) makes estimates depend on the baseline levels.

A plain dict with exactly four fields:

| Field | Content |
| --- | --- |
| `condition_summary` | pandas; n_samples / n_biological_units per condition |
| `design_matrix` | pandas numeric table indexed by sample_id |
| `diagnostics` | pandas issue / severity / message; does not drop rows, aggregate or run DE automatically |
| `design_info` | plain dict: n_samples/n_units/n_columns/rank/residual_df/full_rank/reference |

rank uses `numpy.linalg.matrix_rank`, residual_df = n_samples - rank.
Reports: single condition, fewer than 2 independent units per condition, repeated units, linearly dependent design columns (confounding/rank deficiency, without guessing which effect), residual_df ≤ 0, a pair missing some observed conditions, multiple samples for the same pair × condition, and units across conditions without a declared pair.
A valid but insufficient design keeps all descriptive results; only schema problems/missing values/invalid input raise errors.
**full_rank only describes the constructed design; it is neither a judgment that "DE can be done" nor a complete check of the estimability of the condition effect.** Many cells/many libraries do not add independent biological replicates; the random structure of technical replicates or repeated measures is not inferred.

## pp/scanpy_workflow.py: workflow contract

**Shared write boundary.** source is required: `X` / `layer:<key>` / `raw`; counts are not guessed; IDs/columns on both axes are validated strictly. backed is rejected, inplace on a view is rejected, and the default `inplace=False` makes an independent copy; explicit `inplace=True` returns the same object modified in place. Isolation of plain nested metadata follows the P1 boundary and does not guarantee arbitrary custom objects. A candidate is computed and prepared temporarily, then committed. Explicit `inplace=True` does not copy all layers; the default shares the input's matrices with the result as read-only aliases (slot-level sharing, see COMMON_API_SEMANTICS.md) and copies metadata and uns; whole sparse matrices are not densified. Failure atomicity does not cover memory exhaustion, concurrency, disk or external side effects. counts use the conservative boundary of non-negative finite non-bool/complex integer values whose stored total does not exceed int64 max. No automatic filter/subset; only normalize_log1p(set_x=True) explicitly replaces X. counts/raw and unrelated results are kept, with a warning that old downstream results were not recomputed. `uns['sctidy']['scanpy_workflow'][operation]` records only the latest configuration per operation, keeps unknown dict keys and rejects non-dict history nodes; it is not a full history or automatic audit, and kept unknown old audit keys do not describe the current configuration.

Scanpy is imported on demand; the API was checked against the actual **Scanpy 1.11.3**; this is not a promise of compatibility across all versions.

### `normalize_log1p`

```python
normalize_log1p(data, *, source, target_sum=10000.0, layer='lognorm',
                set_x=False, route='scanpy', overwrite=False, inplace=False)
```

- source must be strict counts; the **set and order of raw feature IDs must match the main var exactly**; a different axis is rejected explicitly, and features are not dropped/reordered.
- `target_sum` is a finite positive real number, not bool; layer is a non-blank string (not None). An existing target layer raises an error by default; even overwrite=True **cannot overwrite the layer that is the source**, to protect counts.
- `set_x` must be bool. `source='X', set_x=True` is always rejected, even with overwrite=True; the user should first save a counts layer, then point source explicitly at that layer.
- `route='scanpy'` (default) explicitly runs `sc.pp.normalize_total(target_sum=...)` on a temporary float CSR, then `sc.pp.log1p(base=None)`, and outputs a CSR float layer. `route='seurat'` reproduces Seurat 6.0.1 `NormalizeData(LogNormalize)` bit for bit: for each cell `log1p(x * (int(target_sum) / library_size))`, using the C library `log1p`; `target_sum` must be an integer value (Seurat C++ truncates scale.factor to an integer). The two differ by only about 1 ulp, but this changes ties and affects rank-based marker p-values such as Wilcoxon. The audit records `route`. The source data/indices/indptr bytes and non-canonical duplicate storage are unchanged.
- The original X is kept by default; a layer-only result is not mislabelled as if X were logged. Only set_x=True replaces the working X and writes the standard `uns['log1p']={'base': None}`; the rest of uns is kept.
- Zero libraries stay zero, give a warning and record the number of `zero_library_cells`; they are not marked NA or removed. Native Scanpy may also emit a zero-count warning at the same time.

### `select_highly_variable`

```python
select_highly_variable(data, *, source, route=None, n_top_genes, batch_column=None,
                       n_bins=20, span=0.3, batch_combine=None, exclude_genes=None,
                       overwrite=False, inplace=False)
```

- Marks only, does not subset; raw must also share exactly the same axis as the main var. `route` is only `'seurat'` (default, Seurat vst; Scanpy's `flavor='seurat_v3'`) / `'scanpy'` (Scanpy's dispersion rule, Scanpy's `flavor='seurat'`), with no automatic switching.
- scanpy: **the user explicitly declares that source is non-negative, finite, natural-log log1p normalized data**. The interface only checks real numeric values; it cannot prove that normalization really happened, and normalization cannot be judged from integers/decimals. Sparse duplicates are first copied, converted to float and canonicalized, then the logical values are validated; dense exp is not done on the whole matrix. Native Scanpy runs expm1 on the sparse stored values.
- seurat: strict counts validation and a real call to skmisc LOESS. Missing `skmisc` gives a clear ImportError and is not installed automatically; numeric LOESS failures raise unchanged, and the flavor is not switched.
- `n_top_genes` is a positive non-bool integer ≤ n_vars, `n_bins` is a non-bool integer ≥2, and `span` is finite, non-bool and in (0,1]; both flavors validate these explicit parameters.
- If batch_key is given it must be a valid obs column name whose values are non-missing, non-blank strings or a string categorical; numeric batches are rejected. Unused levels are removed in a temporary copy, are not treated as empty batches, and the original obs categories are not changed.
- `batch_combine` decides how the per-batch selections are combined when batch_key is given. `'scanpy'` is the original Scanpy rule. `'seurat'` (default; only with `route='seurat'`, ignored without batch_key) reproduces `FindVariableFeatures` + `.GetConsensusFeatures` on Seurat 5+/6 split layers: each batch takes its top n_top_genes by vst standardized variance in decreasing order, then features are sorted by the number of batches that selected them (decreasing), the median within-batch rank (increasing) and the byte order of feature names (C locale), and the top n_top_genes are taken. In this case `highly_variable_nbatches` is the number of selecting batches and `highly_variable_rank` is the 0-based consensus rank (NaN if not selected); `highly_variable_intersection` is not written; `means`/`variances`/`variances_norm` are still Scanpy's batch summaries. For features whose standardized variances are mathematically identical, Seurat orders by last-digit rounding noise and scTidy by input order, which can swap adjacent ranks.
- `exclude_genes` (a gene ID or a list of `var_names`, e.g. chrY genes plus `XIST`/`TSIX` when integrating samples of both sexes) are masked before the computation, as if the genes had been removed from the matrix: the `n_top_genes` are chosen among the remaining genes, and mean bins (`'scanpy'`), vst ranks and per-batch counts are computed without them. Masked genes get `highly_variable=False`, NaN statistics and ranks, and `highly_variable_nbatches=0`. Absent IDs are ignored with a UserWarning; `n_top_genes` larger than the remaining genes raises ValueError. `uns['hvg']` records `exclude_genes` and the `excluded_genes` actually present. This differs from `run_samples_integration(exclude_genes=...)`, which unmarks genes after the selection without refilling.
- Writes the standard HVG var columns, following the actual Scanpy output; `uns['hvg']` records flavor/source/batch_combine and the parameters of this call.
- **Reserved field names (HVG family)**: `highly_variable`, `means`, `dispersions`, `dispersions_norm`, `variances`, `variances_norm`, `highly_variable_rank`, `highly_variable_nbatches`, `highly_variable_intersection`.
  If any field of the family or uns['hvg'] already exists, overwrite=False still rejects, even if the other flavor would not produce that field this time; overwrite=True first clears the old family in the candidate and then writes the new results, so old statistics cannot mislead. Other real var metadata are not deleted blindly.

### `scale_data`

```python
scale_data(data, *, source, layer='scaled', zero_center=True, max_value=None,
           mask_var=None, allow_dense=False, max_dense_bytes=20_000_000_000,
           route='scanpy', vars_to_regress=None, overwrite=False, inplace=False)
```

- `route='scanpy'` (default) calls `sc.pp.scale`. It does no regression, clips both tails at `max_value`, and rejects constant features that produce nonfinite values.
- `route='seurat'` mirrors Seurat `ScaleData`:
  - `vars_to_regress` (obs column names) are regressed out first as OLS residuals with an intercept. Numeric/bool columns enter as-is, string/categorical columns are treatment-coded (strings use sorted levels), and aliased columns are dropped. The rank is recorded as `regression_rank`.
  - Features are then centred and divided by the sd with n-1.
  - Constant features become 0.
  - Only the **upper** tail is clipped at `max_value`; pass `max_value=10` for the Seurat default.
- `vars_to_regress` without `route='seurat'`, an unknown column, or missing values all raise. Agreement with Seurat 6.0.1 is checked against the R 4.6.2 fixture in `benchmarks/seurat_scale_data/` (atol 1e-10).
- Layer storage: `mask_var=None` writes a dense float64 layer over all features. With `mask_var` only the selected features are scaled and the layer is a float64 `scipy.sparse.csr_matrix` that stores every selected value in every row (exact zeros included) and has no stored entries for unselected features; its dense equivalent is bitwise the former dense layer with 0 for unselected features (`layer.toarray()`; scipy writes a stored `-0.0` as `+0.0`, which can only occur for dense sources holding `-0.0`). The latest config records `layer_format` (`'dense'` or `'csr_selected'`).
- `max_dense_bytes` (bytes) bounds the allocations actually made (recorded as `dense_bytes`): the dense work array over the selected features plus the output layer (dense over all features, or the CSR data/indices/indptr).
- scTidy consumers of a scaled layer (`run_pca`, `run_diffusion_map`, `run_pls`, `add_module_score`/`score_cell_cycle`, `plot_annotated_heatmap`, getters/plots) give bitwise the same results for the CSR layer as for the former dense layer. `get_expression` keeps the stored format, so it returns a CSR slice of this layer.

## stats/expression_comparison.py: descriptive expression comparison

Full interfaces: `summarize_celltype_state_expression(data, *, source, group_1, group_2, cell_type_column, state_column, sample_column, expression_scale, normalization, size_factor_column, pseudocount, feature_ids=None, max_values=1000000, invert=False)` and `summarize_state_expression(data, *, source, state_values, state_column, sample_column, expression_scale, normalization, size_factor_column, pseudocount, feature_ids=None, max_values=1000000, invert=False)`. Both accept only native AnnData/sctidy_object, read `X`, `layer:<key>` or `raw` explicitly, and align by the feature IDs of the selected source through `get_expression`; subset results keep the original feature order of that source and are not merged by symbols.

Only the caller-declared `linear_nonnegative` scale is supported, with `normalization_method='none'` (size_factor_column must be None) or an explicit `size_factor` (the factors of all input cells must be finite positive real numbers). No log back-transformation, automatic library scaling, detection filtering or implicit standardization. Comparison labels keep the distinction between string/numeric/boolean types; missing selection labels do not match and are diagnosed. expression must be real, finite and non-negative; the input object is not modified.

`statistics` holds the group means weighted over the selected cells and `log2((mean_1+pseudocount)/(mean_2+pseudocount))`, with direction group_1/group_2. The sample table is computed separately from the cells of each observed sample×group; sample means are not averaged into a pooled mean. `sample_column=None` states explicitly that sample labels are unknown. The number of samples does not prove independent biological replicates. The result has exactly five tables: statistics, sample_statistics, group_info, diagnostics, parameters; no p/q-values, significance or Monocle inference. With pseudocount=0, NaN for zeros on both sides and positive/negative infinity for a zero on one side are kept, with effect_status given. max_values limits the total number of scalars in the pooled and actual sample/group/feature output tables; it is not an input-matrix budget.

For condition inference across independent samples, reuse [aggregate_pseudobulk](#aggregate_pseudobulk), [check_sample_design](#check_sample_design) and [run_pseudobulk_de](#differential_expressionpy-independent-pseudobulk-de-contract). A two-state comparison within the same subjects should be assessed as a real complete paired design with `run_pseudobulk_de(..., design_mode='subject_fixed_effect')` (see [paired design](#paired-pseudobulk-de-design-design_modesubject_fixed_effect)). The fitted contrast/reference coefficient direction there differs from the descriptive group_1/group_2 effect here. They are sample-level count models and are not equivalent to Monocle2 `differentialGeneTest`/`branchTest` or Monocle3 `run_monocle3_graph_test`; branch and trajectory-dependence tests and the original R plotting interfaces are still not implemented.

## stats/differential_expression.py: independent pseudobulk DE contract

Full signature: `run_pseudobulk_de(adata, *, source, group, condition, biological_unit, reference, contrast, design_mode='independent', sample_column='sample_id', groupby='group', categorical_covariates=None, numeric_covariates=None, min_count=10, min_samples=2, alpha=0.05, max_values=1000000, method='deseq2', robust=False, leave_one_out=False)`. `design_mode='independent'` (default) has one sample per biological unit; `'subject_fixed_effect'` is the complete paired design, see the next section. Scanpy and the pipeline are not needed. Small pseudobulk only; source must be the raw counts declared by the user.

Reads native AnnData only; supports views and rejects backed objects. Reuses the strict P1 IDs/columns and P2 counts validation (non-bool/complex, finite, non-negative integers, conservative int64 total bound). raw can have a different axis. Only the counts of the exactly selected obs['group'] are validated, so NaN in other groups has no effect; groups are not selected or merged automatically. sample_id must be valid and unique within the group, and biological_unit must be unique among the samples actually included for the selected group. The two observed conditions must be exactly reference/contrast, each with at least two units. Missing conditions, a third condition, repeated units and pairing are not supported. Explicit covariates have no missing values, and the check_sample_design numeric matrix must have full rank with residual_df>0; no unit fixed effect is added automatically. Clashes between interface roles and sample_id are rejected; formulas/interactions are not accepted.

min_count/min_samples/max_values are non-bool positive integers; min_samples is not larger than the number of samples in the group; genes are kept if at least min_samples samples have counts>=min_count. If everything is filtered out, or any sample library is all zero before or after filtering, the call is rejected; samples are not dropped automatically. Before going dense, `n_samples*n_source_features<=max_values` is checked; the budget is not a total memory limit, and cell expression is not expanded. alpha is a non-bool finite value in (0,1).

The DESeq2 route (`method='deseq2'`; the deprecated alias `'pydeseq2'` gives the same results and emits a FutureWarning) calls the built-in native port of DESeq2 1.54.0, `sctidy/_vendor/deseq2` (LGPL (>=3), with LICENSE, NOTICE and SOURCE_MANIFEST.json recording the SHA-256 of the R source files read; the R `optim` L-BFGS-B driver is ported from R 4.6.2, GPL (>=2); the local dispersion trend is ported from locfit 1.5-9.12, GPL (>=2)). PyDESeq2 is not imported at runtime and R is not needed. Fixed `DESeq(test="Wald", fitType="parametric", sfType="poscounts", betaPrior=FALSE, minReplicatesForReplace=7, useT=FALSE, minmu=0.5)` and `results(contrast=<numeric>, alpha, cooksCutoff default, independentFiltering=TRUE, pAdjustMethod="BH")`, with a numeric design matrix as the design: poscounts size factors (`sctidy/_kernels/deseq2_size_factors.py`: all genes except all-zero genes take part; the non-zero geometric mean is `exp(sum(log(x[x>0]))/n)`; per-sample median ratios are then normalized to a geometric mean of 1); gene-wise dispersion (moments/rough initial values, `fitDisp` line search and `fitDispGrid` grid fallback); the parametric trend uses only non-all-zero genes with `dispGeneEst > 100*minDisp`, R `glm.fit` Gamma(identity) IRLS starting from `c(0.1, 1)`; the prior variance is `max(varLogDispEsts - trigamma((m-p)/2), 0.25)` when the residual degrees of freedom m-p>3 (`varLogDispEsts` uses R `mad`), the DESeq2 KL simulation when m-p≤3 (`set.seed(2)`, bit-for-bit identical R Mersenne-Twister/Inversion), and `varLogDispEsts` when m=p; MAP dispersion and the dispersion outlier rule; `fitNbinomGLMs` IRLS, where rows that do not converge or whose coefficients go out of bounds switch to R `optim(method="L-BFGS-B")` as in DESeq2; Cook's distances, outlier replacement and refit with ≥7 replicates; the Cook cutoff, independent filtering and BH of `results`. The two-group Cook heuristic (keep a gene when ≥3 samples have counts above the outlier; DESeq2 results.R enables it only for design formulas with a single two-level factor) is enabled only for independent designs without covariates; it is off for paired designs, designs with covariates and `run_pseudobulk_design_de` (DESeq2 behaviour for explicit design matrices). PyDESeq2 0.5.4 always enables this heuristic, so results on these designs can differ from older results. When the DESeq2 parametric fit fails, it switches automatically to `fitType="local"` as DESeq2 does (`localDispersionFit`: for genes with `dispGeneEst >= 10*minDisp`, `locfit(log(disp) ~ log(baseMean), weights=baseMean)`, with locfit defaults nn 0.7, quadratic, tricube, adaptive tree cut 0.8; `dispFit = exp(predict())`, re-evaluated on the new baseMean during the Cook refit). This path is ported (`sctidy/_vendor/deseq2/_locfit.py`, bit-for-bit identical to R locfit) and emits a UserWarning with the DESeq2 message. LFC = contrast/reference; no formula interpolation, no shrinkage, no dropping rows by significance, no filling of NA. attrs record `method='deseq2'` (alias calls also record `'deseq2'`), `backend` ('native DESeq2 1.54.0 port (sctidy._vendor.deseq2)'), `backend_version='1.54.0'`, `cooks_two_group_heuristic`, `size_factors_fit_type='poscounts'`, `size_factors_rule`, `alpha`, `dispersion_trend` (type ∈ parametric/local; parametric includes coefficients; local includes `requested`/`deseq2_type='local'`/`parametric_error` and the `locfit` fit), `dispersion_prior` (variance, rule ∈ mad/simulation/no_residual_df, var_log_disp_ests) and `dispersion_rule`. Agreement with R DESeq2 1.54.0: on the full pipeline with synthetic data (including L-BFGS-B rows, Cook replacement refit, MAP outliers, a zero-contrast group and the two-group heuristic), every per-gene quantity agrees within rtol 1e-10; on the test machine the measured results are bit-for-bit identical, and the genes selected by padj<alpha are the same (`tests/stats/test_deseq2_native.py`). Backend exceptions propagate unchanged, without extra retries.

Returns eight columns `feature_id, base_mean, log2_fold_change, lfc_se, stat, p_value, fdr, passed_filter`, one row per source feature in unchanged order; the six statistics of features that were not fitted are real NaN, and Cook/independent-filtering NA are kept. BH covers only the genes testable/passing independent filtering in the backend for the current group+contrast, not across groups. attrs are only a convenience, not a permanent audit. Two replicates is only a hard minimum; it does not guarantee scientific validity or statistical adequacy.

`method`: `'deseq2'` (default, the native DESeq2 1.54.0 port above; `'pydeseq2'` is a deprecated alias with bit-for-bit identical results that emits a FutureWarning, and attrs/history record `'deseq2'`) or `'edger_qlf'`. The latter runs the native edgeR 5.0.0 quasi-likelihood port (`sctidy/_vendor/edger`, GPL (>=2)) on the same validation, design and contrast: filterByExpr(design, min.count=min_count; min_samples/alpha are not used), keep.lib.sizes=FALSE, TMM, glmQLFit(legacy=FALSE, robust), glmQLFTest. log2_fold_change = edgeR logFC, stat = QL F, p_value = QL F p-value, fdr = BH over the features that passed filtering, lfc_se = NaN, base_mean = mean of counts divided by the TMM effective library size relative to its geometric mean; the extra column `log_cpm` = AveLogCPM. `robust` may be True only with `method='edger_qlf'`. attrs record method, backend, filtering, normalization, norm_factors, robust, dispersion, average_ql_dispersion, df_prior, and do not include the DESeq2-route-specific size_factors_fit_type/size_factors_rule/alpha/backend_version/cooks_two_group_heuristic/dispersion_*. Numeric agreement with R edgeR 5.0.0: see [EDGER_QL.md](EDGER_QL.md).

## Paired pseudobulk DE design (design_mode='subject_fixed_effect')

Call: `run_pseudobulk_de(adata, *, source, group, condition, biological_unit, reference, contrast, design_mode='subject_fixed_effect', ...)`; this mode accepts no extra covariates. The old separate paired module and entry point were merged and removed.

- **Complete pairing is required**: after one `obs.group` is selected, the `obs.sample_id` of the actual samples must be unique, non-missing, non-empty strings, and the explicit biological_unit column must hold valid subject strings. Repeated subjects are expected for pairing; checks of pairing completeness and uniqueness per subject×condition apply only to the samples actually included for the selected group. There must be exactly two observed conditions, exactly reference/contrast, exactly one sample per subject per condition, and at least two complete independent subjects. Missing pairs, technical replicates of the same subject and condition, a third condition and NA/invalid IDs are all rejected; nothing is dropped, merged or filled in automatically. Role clashes among condition/biological_unit/group/sample_id are rejected, and `biological_unit='sample_id'` explicitly cannot form pairs. Subjects are not guessed from cell counts or column names.
- **Fixed model**: `subject_fixed_effect + condition`; safe internal `unit/condition` columns are used to call `check_sample_design(..., biological_unit='unit', pair_column='unit')`. Pairing is checked strictly beforehand, and repeated_biological_units in the diagnostics is not rejected mechanically. The numeric design matrix has full rank, `n_samples=2*n_pairs`, `residual_df=n_pairs-1>0`; the numeric contrast takes only the condition dummy, **log2FC = contrast/reference**. No string formula is used; punctuation, formula characters and special Unicode in user column names/subject levels are not parsed and do not collide with internal column names. No extra covariates, interactions, time series or causal interpretation across subjects. The interface cannot confirm the independence declared by the caller; two pairs is only a hard minimum, not a guarantee of power/scientific validity.
- **Read-only and matrix**: explicit `X` / `layer:<key>` / `raw`; raw may have a different feature axis. Strict finite, non-negative, non-bool integer counts and the conservative int64 overflow bound. Only values of the selected group are validated, so NaN outside the group does not affect it. Views are supported, backed is rejected (call to_memory explicitly). No whole-AnnData copy, no slot is written, no autosave. metadata/dtypes/unused categories/plain nested data are unchanged, with the same boundary as the existing helpers (no guarantee for arbitrary custom objects).
- **Filtering and budget**: min_count/min_samples/max_values are non-bool positive integers, and alpha is a finite non-bool real in `(0,1)`; a gene is fitted only if at least min_samples samples have counts≥min_count. Zero libraries before/after filtering and complete filtering are rejected. max_values is checked on actual samples of the group × all source features before going dense; it is not a total memory limit.
- **Backend and return**: the built-in native DESeq2 1.54.0 port (as above; PyDESeq2 is not imported), with fixed poscounts, Cook replacement refit (≥7 replicates), explicit alpha, default Cook cutoff, independentFiltering=TRUE and a numeric contrast; the paired design does not enable the two-group Cook heuristic (attrs `cooks_two_group_heuristic=False`). No shrinkage, no filling of NA, no dropping of returned rows by significance. dispersion trend/prior and the attrs `dispersion_trend`/`dispersion_prior`/`dispersion_rule` are as above (when the parametric fit fails, it switches automatically to the ported locfit local trend as DESeq2 does, with a warning); final backend exceptions propagate unchanged, and the adapter has no extra fallback.
  Returns a native pandas DataFrame with exactly eight columns `feature_id, base_mean, log2_fold_change, lfc_se, stat, p_value, fdr, passed_filter`, in the order of all source features; the six statistics of unfitted features are real NaN, and Cook/independent-filtering NA are kept unchanged. FDR covers only the testable and independently filtered set of the backend for this group/contrast, not across groups. attrs contain the direction, sample-to-subject mapping, n_pairs, design_matrix and model/scope; they are only a convenience, not a permanent audit or a new class.

## object_display: lightweight read-only inspection

`glimpse(obj, *, max_items=5, max_columns=20, width=100)` serves the purpose of R glimpse: it prints a bounded column-wise summary (AnnData, DataFrame, arrays, containers) and, like R, returns the input unchanged, so it can sit inside a chain; NumPy numbers print as their values.
`peek(df, *, n=10, max_columns=20, width=100)` accepts only DataFrame/Series and prints the first n rows as a polars-style table (like polars/tidypolars `head()`): `shape: (rows, columns)`, a box-drawn frame, column names, a `---` rule and a type row with Python type names (`str`, `int`, `float`, `bool`, `datetime`, `category[str]`, `int | str`, ...); missing values print as `null`, and a named index (e.g. cell IDs) is the first column. It returns the input unchanged and does not modify it.
Both are also `sctidy_object` methods that return the object: `obj.peek(5)` shows the cell metadata and `obj.glimpse()` the AnnData summary, e.g. `obj.filter('n_genes > 200').peek(5).run_pca(...)`. In IPython/Jupyter a returned object is not displayed a second time.
After `import sctidy`, the same output is available as a pandas method: `df.peek(5)`, `obj.metadata.peek()` (DataFrame and Series; an existing pandas `peek` attribute is not replaced).
The output is plain text (Unicode box characters, ASCII on terminals that cannot encode them) that works in terminals and notebooks; it does not depend on HTML, rich, polars or Jupyter.

- Arguments must be positive Python `int`; bool/non-integers are rejected (TypeError); non-positive values or width < 40 raise ValueError.
  Each line has at most width characters (not terminal font display cells); long strings/lines are truncated.
  max_items limits each value preview; max_columns limits table columns, MultiIndex levels and AnnData keys.
  Built-in containers are explored at most three levels deep; circular references are detected and there is no unbounded recursion; set previews do not guarantee order.
- A native pandas DataFrame shows the row/column shape and index/column types, and for each position the column name, actual dtype and a few values;
  duplicate column names, MultiIndex and empty rows/columns are supported. Series/Index/Categorical/ExtensionArray also keep the actual dtype;
  category shows ordered and a bounded preview of categories; NA, None, NaT and valid 0 are not merged.
  No full-column NA counts or statistical inference, and no Tibble compatibility.
- NumPy ndarray (including 0-D, multi-dimensional, non-contiguous, masked) shows the real type, shape, dtype and a few values by coordinate,
  without flatten/ravel of the whole block; masked values are shown as `<masked>`.
  SciPy sparse matrix/array shows only shape, dtype, format and nnz; it is not densified and the full repr is not taken.
- AnnData shows n_obs/n_vars, shape, isbacked/is_view, a limited number of obs/var column names and dtypes,
  and a limited number of layers/obsm keys. X/raw/layer values are not accessed, and backed expression data are not read or computed.
- Supports dict/list/tuple/set/frozenset/range/string, numbers, bool, None, date/time, and plain and built-in functions.
  Functions show their real name and a bounded parameter signature (parameter kinds/defaults; annotations are not evaluated); when the signature cannot be obtained this is stated explicitly.
  generators/iterators are not consumed, and next is not called. Unknown custom objects get only a type summary; their repr/properties are not called;
  coverage of all third-party types is not promised. repr is used only for value previews of restricted built-in/date-time/NumPy scalar values.
- Imports use only the standard library; type dispatch only looks at pandas/numpy/scipy.sparse/anndata already loaded in sys.modules.
  When the user passes native scientific objects, the matching packages are naturally already loaded; plain objects do not require scientific dependencies to be installed.
  It does not modify the input or the global pandas/NumPy options, does not register display hooks, and does not save or transfer data automatically.

### FASTQ upstream (single-sample 10x GEX)

- `run_cellranger_workflow(sample_id, fastq_dir, transcriptome, output_dir, *, cellranger='cellranger', n_jobs=None, memory_gb=None, include_introns=True, chemistry='auto', total_memory_gb=None, run=False)`: returns a stage plan/result dict with run_dir, BAM, filtered H5/MTX paths, steps and tools. Dry-run by default.
- `plan_cellranger_workflow(sample_id, fastq_dir, transcriptome, output_dir, *, cellranger='cellranger', n_jobs=None, memory_gb=None, include_introns=True, chemistry='auto', total_memory_gb=None)` / `execute_cellranger_workflow(plan, *, run=False)`: Cell Ranger count only (fixed `--create-bam true`); velocyto is no longer planned or run, and `gtf`, `repeat_mask`, `velocyto`, `samtools`, `samtools_threads`, `samtools_memory_mb` were removed.
- `fastq_to_object(sample_id, fastq_dir, transcriptome, output_dir, *, backend=None, cellranger='cellranger', samtools='samtools', n_jobs=None, memory_gb=None, include_introns=True, chemistry='auto', output_h5ad=None, run=False, star='STAR', starsolo_genome_dir=None, starsolo_whitelist=None, starsolo_chemistry=None, starsolo_strand='Forward', bam_sort_memory_gb=None, total_memory_gb=None)`: `backend` must be given explicitly as `'cellranger'` (expression counts only), `'starsolo'` (counts + spliced/unspliced/ambiguous) or `'both'`. The `None` in the signature is only a sentinel; a missing/unknown value raises a `ValueError` that lists the options, and `'velocyto'` raises a `ValueError` saying it was removed and STARsolo should be used instead. both runs in sequence after a complete pre-check and returns `{'cellranger': obj, 'starsolo': obj}`; it saves only with an explicit output_h5ad, and both requires two separate paths.
- `import_cellranger_result` was removed in 0.4.0: read existing Cell Ranger or STARsolo runs with `object_io.load_samples({sample_id: run_dir}, platform='10x_chromium', matrix='filtered'|'raw')`, which names cells and genes as the FASTQ backends do (barcodes; Seurat feature names with IDs in `var['gene_ids']`).
- `fastq_to_h5ad(sample_id, fastq_dir, transcriptome, output_dir, *, output_h5ad, backend=None, run=False, **kwargs)`: a thin wrapper of `fastq_to_object`; `output_h5ad` and `backend` are required; `run=True` returns native AnnData (a dict for both).
- Removed: `run_velocity_quantification`, `merge_cellranger_velocity`, `read_cellranger_velocity` (the Cell Ranger + velocyto-run route); use the STARsolo backend or `starsolo_workflow.read_starsolo_velocity` instead. Existing velocyto loom files made elsewhere are read with `velocity_loom.add_velocity_layers_from_loom`.
- Vendor subprocesses (Cell Ranger, Space Ranger, SAW, STARsolo/samtools) get only a minimal allowlisted environment when they run (see the "Vendor subprocess environment and log cleanup" section of [FASTQ_WORKFLOW.md](FASTQ_WORKFLOW.md)). In SAW `stereo_log` and Martian `_log`/`<sample_id>.mri.tgz`, the `[environ]` values are replaced with `<redacted by scTidy>` after the run ends (success or failure), and the lines are kept; the returned plan gets a `log_redaction` entry (paths and counts only).

The above are upstream counting interfaces for 10x Gene Expression; arbitrary bare BAM or other protocols are not supported, and QC, normalization or velocity models are not run. See [FASTQ_WORKFLOW.md](FASTQ_WORKFLOW.md).

New STARsolo entry points (fastq/starsolo_workflow.py): `plan_starsolo_workflow(sample_id, fastq_dir, genome_dir, whitelist, output_dir, *, chemistry=None, strand="Forward", star="STAR", n_jobs=2, memory_gb=64, bam_sort_memory_gb=4)`; `run_starsolo` takes the same parameters plus `run=False`; `read_starsolo_velocity(run_dir, *, sample_id, output_h5ad=None, overwrite=False)` returns a sctidy_object. The reader targets Gene/filtered, prefers Velocyto/filtered and falls back to raw only when that directory does not exist, and aligns strictly by gene/cell IDs. The unified entry point adds backend/star/starsolo_genome_dir/starsolo_whitelist/starsolo_chemistry/starsolo_strand/bam_sort_memory_gb; the both pre-check, return and save contracts are in [FASTQ_WORKFLOW.md](FASTQ_WORKFLOW.md). The STAR index must be compatible with the binary being run; the tool does not rebuild the reference automatically.


## Generated API inventory

The canonical public signatures are generated from `scripts.source_inventory.inventory()` and stored in `docs/api_manifest.json`. STARsolo accepts `samtools` for BAM indexing; `fastq_to_object` forwards its top-level `samtools` value to that backend.

## Scrublet doublets (thin wrapper over the official package, separate scoring/removal)

`sc_doublets.run_scrublet` and `sctidy_object.run_scrublet`:
`source` and `library_column` must be given explicitly; official Scrublet is called per capture library; a copy by default, explicit inplace.
Outputs `scrublet_score` / `scrublet_class`; the record is in `uns['sctidy']['scrublet']`.
If the automatic threshold fails, the finite scores are kept and the class is NA; small libraries and zero counts do not get invented classes.
`remove_doublets` and the wrapper method `remove_doublets` are the separate removal entry point,
with `unassessed='keep'/'drop'/'error'`, default keep. Scoring should be run after QC and before normalization.
The default `expected_doublet_rate=0.1` is a fixed prior, not estimated from library size; `n_prin_comps=30`,
`min_cells=30`, `random_seed=42`. Full signatures are in the generated inventory; parameters and RNG boundaries are in
[SCRUBLET.md](SCRUBLET.md). The old scDblFinder implementation and documentation are kept for history and are not the current public scoring entry point.

## Basic mainline additions and recovery contracts

See [BASIC_MAINLINE.md](BASIC_MAINLINE.md) and the executable
[synthetic notebook](../examples/basic_mainline_workflow.ipynb) for gene QC,
independent QC flags, explicit filtering, unique-cell retention, low-expression
flags, optional scaling, multiple Leiden resolutions, marker support and manual
annotation evidence. Exact current signatures are generated from actual source
in `api_manifest.json`; `scripts/source_inventory.py` is authoritative.

## Method chaining

Every `sctidy_object` method that transforms the object returns a `sctidy_object` (a new one by default, the same one with `inplace=True`) and is annotated `-> sctidy_object`, so chains keep their type in IDEs and type checkers; methods that return tables, dicts or figures end a chain. Module functions that take an object and return the same type also have a method form with the same name and parameters (`obj.run_fastmnn(...)` is `run_fastmnn(obj, ...)`); `tests/core/test_object_chaining.py` fails when a new such function has none. Any other function joins a chain with `obj.pipe(function, *args, **kwargs)`, and `samples.map(function, *args, **kwargs)` runs a function on every value of a `{sample_id: object}` `sctidy_dict` and returns a new `sctidy_dict` with the same keys. `pipe` and `map` record nothing themselves (each scTidy function records its own history step), and `@name` in verb conditions resolves in the caller's scope.

## Optional Harmony integration (task3)

`sc_integration.run_harmony` and the wrapper method
`sctidy_object.run_harmony`: native AnnData or wrapper, copy by default, explicit
`inplace=True`, exact output obsm key. Corrects a supplied embedding only.
Full signature, bounds, ownership policy and provenance: [HARMONY_INTEGRATION.md](HARMONY_INTEGRATION.md).

## Seurat CCA/RPCA integration (batch 7)

`sc_seurat_integration.run_seurat_integration` and the wrapper method
`sctidy_object.run_seurat_integration`: native port of Seurat 6.0.1
`IntegrateLayers(method = CCAIntegration / RPCAIntegration)` for LogNormalize
data in exact mode (exact SVD and exact Euclidean neighbours instead of
irlba/Annoy). `source` is the explicit log-normalized expression, `batch_column`
defines the layers (first-appearance order), `reduction` is the embedding to
correct; CCA uses the joint Seurat-style `scale.data`, RPCA rescales and runs PCA
per batch as Seurat does. Writes `obsm['X_integrated_cca'|'X_integrated_rpca']`
and a JSON-safe record under
`uns['sctidy']['integration']['run_seurat_integration']`; copy by default,
`inplace=True`/`overwrite=True` explicit, no autosave. SCT is not supported.
Details, rename table, oracle tolerances and limits:
[SEURAT_INTEGRATION.md](SEURAT_INTEGRATION.md).

## SingleR single-reference annotation (batch 8)

`sc_singler.run_singler(data, reference, *, label_column, source=None,
reference_source=None, ...)`: native port of SingleR 2.16.0 `SingleR()`
(`trainSingleR` + `classifySingleR`) for one reference with classic or
Wilcoxon (`de_method='wilcox'`, pairwise AUC) markers:
scaled-rank Spearman scores, per-label quantile, fine-tuning, `pruneScores`
and cluster mode (`groupby` = R `clusters`). Both sources are explicit
log-expression. Writes obs `<key>_labels`, `<key>_pruned_labels`,
`<key>_delta_next`, obsm `<key>_scores` and a record under
`uns['sctidy']['annotation']['run_singler'][key]`; `return_type` is
`'query'`, `'predictions'` or `'both'`; copy by default,
`inplace=True`/`overwrite=True` explicit, no autosave. `de_method='t'`,
`aggr_ref=True` and `features` (R `restrict`) raise
`NotImplementedError`. Rename table, reproduced behaviour, oracle and limits:
[SINGLER.md](SINGLER.md).

## MetaNeighbor label replicability (pyMN)

`run_metaneighbor(data, *, study_column, label_column, source=None, features=None, ...)`
(`sctidy.annotation.metaneighbor`; also a `sctidy_object` method): thin adapter over the
vendored pyMN (gillislab commit 6a2ef10, MIT) `MetaNeighborUS`, `topHits` and
`variableGenes`. Scores every `study|label` group against every other by neighbour voting
over the chosen features (default: `variableGenes`) and returns one dict with the one-vs-all
AUROCs, optional one-vs-best AUROCs, the `topHits` table, the features, the parameters and
diagnostics. Never modifies the input or corrects batches. Results equal the installed pyMN
on the synthetic oracle tests. [METANEIGHBOR.md](METANEIGHBOR.md).

## CellTypist cell annotation (vendored CellTypist 1.7.1)

`train_celltypist(reference, *, label_column, source=None, features=None, ...)` and
`run_celltypist(data, model, *, source=None, mode='best match', majority_voting=False, groupby=None, ...)`
(`sctidy.annotation.celltypist`; also `sctidy_object` methods): thin adapters over the vendored
CellTypist 1.7.1 (Teichmann Lab, MIT) `train` and `annotate`. Training returns a CellTypist
`Model`; prediction writes obs `<key>_labels`, `<key>_conf_score` (and `<key>_over_clustering`,
`<key>_majority_voting`), obsm `<key>_probabilities` and a record under
`uns['sctidy']['annotation']['run_celltypist'][key]`; `return_type` is `'query'`,
`'predictions'` or `'both'`; copy by default, no autosave. Both inputs are log1p CP10k and are
checked for every cell. Results equal the installed celltypist on the synthetic oracle tests.
[CELLTYPIST.md](CELLTYPIST.md).

`consensus_labels(data, columns, *, hierarchy, min_agree=None, abstain=None, ...)`
(`sctidy.annotation.consensus`; also a `sctidy_object` method) combines prediction columns of
several annotation methods with a label hierarchy: a label all methods give is kept, otherwise
the lowest common ancestor of the predictions is used, and no label when they share none
(`min_agree` relaxes "all" to a number of methods). Writes obs `<key>_label`, `<key>_status`,
`<key>_n_agree`, `<key>_n_voters`, `<key>_depth` and a record under
`uns['sctidy']['annotation']['consensus_labels'][key]`; copy by default, no autosave.
[CONSENSUS_LABELS.md](CONSENSUS_LABELS.md).

`mapping_score(anchor_set, *, k_weight=50, n_dims=None, k_smooth=100, k_snn=20, ...)` and
`map_query(anchor_set, reference=None, *, umap_key='X_umap', k_weight=50, ...)`
(`sctidy.annotation.anchor_transfer`) take a pcaproject `find_transfer_anchors` result.
`mapping_score` is Seurat 6.0.1 `MappingScore` (a `Series` in 0..1; low = query cell poorly
represented by the reference), equal to R with exact neighbours. `map_query` returns MapQuery's
anchor-corrected query embedding (`ref.pca`, equal to R) and, with a reference holding a UMAP,
the query projected onto that UMAP (ProjectUMAP algorithm in umap-learn; not uwot coordinates).
`run_seurat_label_transfer(..., mapping_score=True, umap_key='X_umap')` writes
`<prefix>mapping_score`, `obsm['X_ref_pca']` and `obsm['X_ref_umap']`.
[ANCHOR_TRANSFER.md](ANCHOR_TRANSFER.md).

`estimate_maturity(data, *, signatures=None, reference=None, ...)` (`sctidy.stats.maturity`;
also a `sctidy_object` method) scores query sample x cell type pseudobulks with stage gene
signatures (UCell z against expression-matched random sets; a ranking index) and, with a
reference of known donor ages, predicts age with a per-cell-type elastic-net clock whose error
and 90% conformal interval come from leave-one-dataset-out refits. `level` selects cell-type
units, whole-sample units or both (`sample_level`: a fitted clock, not an average of cell-type
ages; the whole-sample age reflects cell composition as well as cell-type maturity). `condition` labels the experiment per sample for the returned tables and `summary` (`None` uses the sample ids, a mapping or `Series` maps samples to labels, or an obs column name; it does not affect the clocks), and `summary` is part of the returned dict (`by_cell_type`, `overall`, `by_condition`, `by_condition_overall`; `None` without a reference).
Optional `markers`, `mapping_reason`, `similarity`, `support`, `lodo` and `sensitivity_exclude` append `mapping` (one row per query cell type: reference mapping, top-1/top-2 match, mapped rank and score, dataset support, LODO metrics), `markers` (marker gene evidence in query and reference pseudobulks) and `sensitivity` (the `sample_clock_sensitivity` dict for `sensitivity_exclude`) after `summary`; `None` without the needed inputs.
`sample_clock_sensitivity(data, *, reference, cell_type_map, exclude=(), ...)` (`sctidy.stats.maturity`; also a `sctidy_object` method) refits the whole-sample clock (`level='sample'`) on the cells whose type is a key of `cell_type_map` minus `exclude`, returning the `estimate_maturity` dict of that subset plus `warnings` and a `comparison` table against a `baseline` result (`delta_age`, descending age ranks); no file is written.
`build_maturity_reference` builds the per-(dataset, donor, cell type) pseudobulk reference that
`estimate_maturity` accepts directly. `plot_maturity` draws the calibration, estimates,
per-sample ages (`kind='samples'`: cell-type ages beside the whole-sample age) or clock genes.
`plot_maturity_heatmap(result, *, cell_type_order=None, sample_order=None, annotate=True, show_calibration=True, title=None, axis_labels=True, figsize=None, show=True, save=None, dpi=300)` (`sctidy.stats.maturity_plotting`, top-level export) draws the `estimate_maturity` age estimates as a sample x cell type heatmap with calibrated intervals and cell counts per tile; display only.
`plot_maturity_by_condition(result, *, condition=None, ncol=3)` (`sctidy.stats.maturity_plotting`, top-level export) draws the estimated age of each query unit coloured by experimental condition in one facet per cell type (free y-axis) with a bar at each cell type x condition mean; `condition=None` uses the sample id, a mapping or `pandas.Series` maps samples to conditions, and a string names an existing `estimates` column. Display only; returns one plotnine ggplot object.
`plot_reference_workflow_flowchart(*, panels=None, figsize=(16.0, 10.0), font_size=9.4, title_font_size=10.4, footer=None, show=True, save=None, dpi=300)` (`sctidy.plotting.flowchart`, top-level export) draws the generic four-panel method flowchart (reference harmonisation and timepoints, annotation level 1 -> 2 -> 3, maturity estimation, reference similarity) in a two-column layout; `panels` replaces the default panels and `save` exports the figure. It takes no object and has no `sctidy_object` method.
`plot_reference_similarity(dataframe, ...)` (`sctidy.annotation.reference_similarity`) draws a
supplied query x reference similarity table (or an `estimate_reference_similarity` result dict) as an annotated heatmap; it computes nothing. With a result dict and no `reference_order`, columns follow the `reference_support` row order of that dict when the reference types overlap the similarity columns.
`estimate_reference_similarity(data, reference, ...)` (`sctidy.annotation.reference_similarity`;
also a `sctidy_object` method) builds a pseudobulk reference from `reference_cell_type_column`,
`reference_dataset_column` and `reference_n_cells_column` (keeping units with at least
`min_reference_cells` cells) and a query sample x cell type pseudobulk, and scores them with
Spearman similarity (`n_top_genes`, `exclude_technical_genes`, `query_order`). It returns a named
dict (`similarity`, `sample_similarity`, `top_matches`, `sample_consistency`, `cons_summary`,
`reference_support`, `genes`, `query_profile`, `reference_profile`, `sample_profile`,
`parameters`); `cons_summary` summarises per query cell type how many samples were scored, how often the pooled top-1 call matched the sample-level call, the worst pooled top-1 rank and the lowest pooled top-1 score in a sample (NaN rows when no sample-level table exists), and `sample_profile` is the sample x cell type pseudobulk profile; when `support` is given its rows follow the support index order and `reference_support` keeps that order, which `plot_reference_similarity` uses as the default column order. Optional `support` appends the `annotate_by_similarity` `annotation` table and `sensitivity_sizes` appends the `similarity_gene_set_sensitivity` `sensitivity` table; it writes no file and `plot_reference_similarity` also accepts this result dict.
`annotate_by_similarity(result, support, ...)` turns that dict into one annotation row per query
cell type (`call_confidence` is `strong`, `moderate` or `weak`; `lodo_confidence` and
`support_tier` columns take part in the call when present, and `support_tier='exploratory'` is
never `strong`); it takes tables and has no `sctidy_object` method.
`similarity_gene_set_sensitivity(result, ...)` recomputes the top-1 call at each of `sizes`
similarity gene-set sizes and returns a long table (`same_top1_as_default`,
`top1_stable_across_sizes` and friends); it writes no file.
`build_state_reference(data, *, state_map, ...)` (`sctidy.annotation.state_reference`; also a
`sctidy_object` method) sums a multi-dataset single-cell reference into one pseudobulk count
row per (dataset, donor, state) unit from a `{(dataset, author_label): state}` map, grades each
state (`validated`, `exploratory`, `insufficient`) and, with `validate=True`, scores every unit
against the remaining units leaving out each donor and then each dataset to give
`lodo_confidence`; it returns a dict (`reference`, `support`, `lodo`, `excluded`,
`parameters`) and writes no file.
`harmonize_author_labels(data, *, dataset_column='dataset', label_column='author_label', ...)`
(`sctidy.annotation.label_harmonization`; also a `sctidy_object` method) proposes unified
cross-dataset level-3 states: eligible `(dataset, label)` pairs (by `min_cells` and optional
dominant-parent purity) are compared only within their parent group with asymmetric
MetaNeighbor, scored by the minimum of the two available directions, and merged by
deterministic complete-linkage clustering into `state_1`, `state_2`, ...; it returns a dict
(`mapping`, `clusters`, `matches`, `auroc`, `state_map`, `parameters`) whose `state_map` feeds
`build_state_reference`, and writes no file.
Ages
describe transcriptome resemblance to the reference; study offsets dominate the error.
Fetal-kidney validation and method choice: [MATURITY.md](MATURITY.md).

## fastMNN batch correction (batches 9, 11)

`sc_fastmnn.run_fastmnn(data, *, batch_column, source=None, reduction=None,
features=None, k=20, prop_k=None, cos_norm=True, n_dist=3, n_comps=50,
weights=None, merge_order=None, auto_merge=False, min_batch_skip=0,
correct_all=False, get_variance=False, nn_method='kmknn',
key_added='X_fastmnn', ...)`: native
port of batchelor 1.30.0 `fastMNN(x, batch)` (with `source`: explicit
log-expression, cosine normalization, multi-batch PCA, MNN correction) or
`reducedMNN(x, batch)` (with `reduction`, e.g. `'pca'`) in exact mode (exact
SVD instead of irlba; exact Euclidean neighbours). `nn_method` is R `BNPARAM`:
`'kmknn'` (default) ports R's default `KmknnParam()` including its order of
exactly tied neighbours; `'exhaustive'` = `ExhaustiveParam()` (ties by lower
index). The two differ only when distances are exactly tied. Writes obsm
`key_added`, varm `<key>_rotation` (record for
`source='raw'`) and a record with merge order, MNN pairs, `batch_size`,
`skipped` and `lost_var` under
`uns['sctidy']['integration']['run_fastmnn'][key]`; copy by default,
`inplace=True`/`overwrite=True` explicit, no autosave. Rename table, tie rule,
oracle and limits: [FASTMNN.md](FASTMNN.md).

## Scanpy clustering route (task4)

The former `run_clustering` / `sctidy_object.run_clustering` became the private
`sc_clustering._run_clustering` on 2026-12-09; its public entry is
`run_samples_clustering(route='scanpy')`. Contract and Seurat scientific differences:
[CLUSTERING_WORKFLOW.md](CLUSTERING_WORKFLOW.md).

## Clustering resolution overlay (task5)

`sc_cluster_visualization` provides read-only `ClusterTransitions(nodes, edges)` (a native NamedTuple of pandas tables) and a native plotnine ggplot; it does not cluster, does not choose a resolution and does not change identity. Full parameters, table columns, the incoming denominator and differences from R are in [CLUSTREE_OVERLAY.md](CLUSTREE_OVERLAY.md).

```python
summarize_cluster_transitions(data, *, prefix='scanpy_leiden_res_', reduction='umap', dims=(0, 1), sample_column=None, leave_one_out=False)
```

`sctidy_object.summarize_cluster_transitions` is a thin forward with the same parameters; pass `sample_column='donor'` to see observed donor counts, the largest donor share and a unique leading donor on each node and edge. For plotting use `prepare_clustree_overlay` followed by `plot_clustree_overlay`. The default scanpy-route columns `scanpy_leiden_res_<r>` correspond to overlay `prefix='scanpy_leiden_res_'`; the Seurat route uses `seurat_leiden_igraph_res_` under the `'sctidy'` workflow and `seurat_louvain_res_` under `'seurat_default'`. The plot keeps only `incoming_proportion > prop_filter`, and the denominator is the original target size. Adjacent partitions may split and merge; arrows do not represent trajectories.

### Task6 marker-to-manual-annotation workflow

See [MARKER_ANNOTATION_WORKFLOW.md](MARKER_ANNOTATION_WORKFLOW.md) and the linear synthetic notebook.
`sc_markers.find_all_markers(data, *, source, groupby, route=None, features=None, groups=None, logfc_threshold=0.1, min_pct=None, min_diff_pct=None, only_pos=None, max_cells_per_ident=None, random_seed=None, min_cells_group=3, return_thresh=None, pseudocount=None, base=None, test=None, adjusted_p_value_cutoff=None, final_min_log2_fc=None, final_min_pct_in_group=None, final_min_pct_difference=None, exclude_qc_genes=None, exclude_ensembl=None, top_n=None, sample_column=None, gene_symbol_column=None)` (wrapper `sctidy_object.find_all_markers`, same parameters) runs one-vs-rest markers with one of two distinct algorithms; `None` resolves to each method's own default, and a parameter that belongs only to the other method raises `ValueError`. Both return the columns `p_value, avg_log2_fc, pct_1, pct_2, adjusted_p_value, cluster, gene_id` (Seurat `p_val, pct.1, pct.2, p_val_adj, gene`) and record `attrs['route']`, but `avg_log2_fc`, `p_value` and `adjusted_p_value` (Bonferroni for Seurat, BH for Scanpy) are computed differently per method and are not interchangeable. The comparison table with all per-method defaults is in [MARKERS.md](MARKERS.md).

`route='seurat'` (default) is a Seurat 6.0.1 `FindAllMarkers` port; `test` selects `test.use`: `'wilcox'` (default, presto 1.1.0 ranking), `'t'` (Welch two-sample `t.test`, Seurat `DiffTTest`) or `'LR'` (binomial GLM likelihood-ratio test of the expression of one feature, Seurat `LRDETest` without latent variables; the identity is the response). Identities are taken in categorical (observed) or sorted order, one vs all other cells; `pct_1/pct_2` (R `pct.1/pct.2`) use R `round(x, 3)`; `avg_log2_fc` uses all group cells before downsampling; prefilters `min_pct=0.01`, `min_diff_pct=-inf`, `logfc_threshold=0.1` (signed with `only_pos=True`); `max_cells_per_ident` downsamples with R `set.seed(random_seed)` + `sample` (default seed 1); rows sorted by `p_value`, then `-|pct_1-pct_2|`; `adjusted_p_value` is Bonferroni over all source features; `p_value >= return_thresh` (0.01) and NaN p values dropped; `pseudocount=1.0`, `base=2.0`; identities below `min_cells_group` are skipped with a warning, and an identity whose test fails in Seurat (for `'t'`, data essentially constant) is skipped with a warning as `FindAllMarkers` does. `attrs['test']` records the test. Validation: Wilcoxon against a pinned Seurat 6.0.1 / presto 1.1.0 fixture (R 4.6.2; `benchmarks/seurat_find_all_markers`, `tests/annotation/test_sc_find_all_markers_oracle.py`: identical rows and order, relative error < 1e-12); `'t'`/`'LR'` against live Seurat 6.0.1 / lmtest 0.9-40 on synthetic data (`tests/annotation/test_seurat_marker_tests_r_oracle.py`, 5 configurations: identical genes, clusters and order, `p_value` relative error ≤ 2.7e-14 (`t`) and ≤ 2.6e-12 (`LR`), `pct` identical). `features`, `min_diff_pct`, `only_pos`, `return_thresh`, `pseudocount`, `base` and `test` are Seurat-only. Details: [MARKERS.md](MARKERS.md).

`route='scanpy'` is Scanpy `rank_genes_groups` Wilcoxon one-vs-rest without tie correction, BH over all source features and Scanpy log2FC (expm1 of group means); thresholds apply after ranking (`min_pct=0.1`, `logfc_threshold=0.1`, `adjusted_p_value_cutoff=0.05`, `final_min_log2_fc=0.25`, `final_min_pct_in_group=0.1`, `final_min_pct_difference=0.1`, `exclude_qc_genes=True`, `exclude_ensembl=False`, `top_n=None`; all Scanpy-only except the first two, like `groups`). A selected group or rest below `min_cells_group` raises. `random_seed=42` reaches the optional NumPy subsampling and Scanpy. Extra columns `score, pct_difference, marker_score, n_cells_group, n_cells_out_group`. `gene_symbol_column` matches QC names on symbols while retaining feature IDs.

For either method, `sample_column` appends `n_samples_group`/`n_samples_out_group` (samples with at least one cell in the group and in the rest) without changing the test, and `gene_symbol_column` appends `gene_symbol`. Cell-level tests; not replicate-aware inference. `tests/annotation/test_marker_methods.py` checks both methods value for value against the pre-merge implementations.

`sc_markers.find_conserved_markers(data, *, source, groupby, group, grouping_column, reference=None, test='wilcox', features=None, logfc_threshold=0.1, min_pct=0.01, min_diff_pct=-inf, only_pos=False, max_cells_per_ident=None, random_seed=1, min_cells_group=3, pseudocount=1.0, base=2.0, gene_symbol_column=None)` ports Seurat 6.0.1 `FindConservedMarkers(ident.1 = group, ident.2 = reference, grouping.var = grouping_column)` with the default `meta.method = metap::minimump` (metap 1.14; formula reimplemented, metap is not a dependency). Levels of `grouping_column` are visited in R `names(sort(table(...)))` order; within each level `group` (one label or a list of labels) is compared with `reference` (default: all other labels) by the Seurat `FindMarkers` route of `find_all_markers` (`test` = `'wilcox'`, `'t'` or `'LR'`); a level in which either side is absent or below `min_cells_group` is skipped with Seurat's warning. Output: one row per feature kept in every tested level (order of the first table), `gene_id`, then per level `<level>_p_value`, `<level>_avg_log2_fc`, `<level>_pct_1`, `<level>_pct_2`, `<level>_adjusted_p_value`, then `max_p_value` and `minimump_p_value` (Seurat `max_pval`/`minimump_p_val`; `1 - (1 - min p)^m`, NaN with fewer than two valid p values), sorted stably by `minimump_p_value`; with a single tested level the combined columns are omitted and Seurat's warning is issued. `attrs` records `tested_levels` and `skipped_levels`. Returns a new DataFrame. Validated against live Seurat 6.0.1 / metap 1.14 (`tests/annotation/test_seurat_marker_tests_r_oracle.py`, 6 configurations: identical genes, order, levels and warnings; relative error ≤ 1.5e-12). Details: [MARKERS.md](MARKERS.md).

`sc_markers.filter_all_markers(markers, *, adjusted_p_value_cutoff=0.05, final_min_log2_fc=0.25, final_min_pct_in_group=0.1, final_min_pct_difference=0.1, exclude_ensembl=True, exclude_qc_genes=True, qc_gene_pattern=r'^(?:MT-|RPL|RPS|HSP(?!G))', qc_gene_names=('MALAT1',), top_n=None)` reproduces the post-filter block of `find_all_cluster_markers.R` on a `find_all_markers(route='seurat')` table (a `route='scanpy'` table raises `ValueError`; extra columns are carried along): drops Ensembl IDs (`^ENSG\d+(\.\d+)?$`) and QC genes, keeps rows with non-NA statistics passing strict thresholds (`adjusted_p_value <`, `avg_log2_fc >`, `pct_1 >`, `pct_1 - pct_2 >`), adds `marker_score = avg_log2_fc * (pct.1 - pct.2) * pct.1`, and sorts by cluster, then `marker_score` and `avg_log2_fc` descending (ties keep input order). `top_n` keeps the first `top_n` rows per cluster, matching `slice_max(with_ties=FALSE)`. Returns a new DataFrame; the input is not modified. Validated only on a synthetic table against the R block re-run in R 4.6.2 / dplyr 1.2.1 / stringr 1.6.0 (`tests/annotation/test_marker_post_filter_r_oracle.py`: identical rows and order for full and top-3 outputs); not run on a Seurat object or real data.

`sc_markers.find_all_cluster_markers(data, *, source, groupby, ...)` (wrapper `sctidy_object.find_all_cluster_markers`) runs the whole `find_all_cluster_markers.R` script in one call and returns its eleven list elements as one dict: `all_markers`, `top_markers`, `plot_markers`, `dot_plot` (`prepare_dotplot` data, draw with `.plot_dotplot()`), `heatmap` (the DoHeatmap genes x cells matrix in drawn order, clipped to [-2.5, 2.5], with `cell_group`), `score_markers`/`top_score_markers` and `score_markers_status`, `sample_consistency`/`sample_consistency_status` and `robust_markers`. Marker testing is `find_all_markers(route='seurat', only_pos=True)` with the script's defaults (`min_pct=0.1`, `max_cells_per_ident=2000`, `random_seed=42`); scran `scoreMarkers` and sample consistency stay off unless `compute_score_markers` / `compute_sample_consistency` is set, as in R. Rendered figures, R's legacy aliases (`topNum_markers`, `top_markers4plot`, `dot_`, `hm_`) and plot sizes are not returned. Validation: the unchanged R function on a Seurat 6.0.1 object, 3 cases (`tests/annotation/test_find_all_cluster_markers_r_oracle.py`): every table matches in rows and order, DotPlot data and the heatmap matrix match.

`sc_markers.score_markers(data, *, source, groupby, features=None)` ports scran 1.34 `scoreMarkers` with defaults (no block/pairings, `lfc=0`): pairwise Cohen's d, AUC and `logFC.detected` per unordered group pair, reversed for the opposite direction, summarised per group as `mean/min/median/max/rank` plus `self/other.average` and `self/other.detected`. Returns `{group: DataFrame}` in categorical (observed) or sorted group order, with scran columns renamed (`self.average`→`self_average`, `logFC.cohen`→`log_fc_cohen`, `AUC`→`auc`, `logFC.detected`→`log_fc_detected`, e.g. `mean_log_fc_cohen`, `rank_auc`); `features` acts as `subset.row`. Validated against scran 1.42.0 / scuttle 1.24.0 in R 4.6.2 (`benchmarks/score_markers`, 2 cases / 7 group tables: identical ranks and NaN/Inf patterns, relative error < 1e-13). Cell-level descriptive effect sizes; not replicate-aware inference.
`summarize_marker_consistency` takes explicit `source`, `groupby`, `sample_column`, `markers` (a table with `cluster` and `gene_id` columns) and `min_cells=3`. It returns `detail` and `summary` DataFrames. Set `leave_one_out=True` to add [unit sensitivity](SAMPLE_INFERENCE.md#leave-one-unit-out) for these same marker pairs.
Dot plots use the single entry `sc_dotplot.prepare_dotplot(data, *, source, cell_type_column, features=None, additional_features=None, group_order=None, input_scale='log1p', scale=True, scale_min=0, scale_max=2.5, sort_by_percent=True, facet_column=None, feature_label=None)` followed by `plot_dotplot(table, ...)` (or `table.plot_dotplot(...)`, see `sctidy.core.plot_data`), which returns a native plotnine ggplot (the earlier `plot_marker_dotplot` and `plot_expression_dotplot` were removed). `feature_label='gene_label'` explicitly selects existing source-var display text without changing the table's exact feature IDs. The same optional keyword is available on `visualization.plot_feature`; raw labels come exclusively from raw.var. Missing/blank text falls back to IDs, duplicate text receives ` [ID]`, absent columns/non-string values raise. No automatic annotation, symbol aggregation or user-column overwrite. Existing matplotlib APIs remain separate. See [SC_FEATURE_ANNOTATION.md](SC_FEATURE_ANNOTATION.md) and [linear synthetic example](../examples/feature_labels_linear.py).
`annotate_cells_manual` retains its existing contract and now rejects output to active identities or an occupied annotation registry without explicit overwrite. Existing composition and expression summaries are reused.

## Subclustering (7.1)

`find_subclusters` clusters the selected groups again on the existing graph and returns the whole object with new label columns (Seurat `FindSubCluster`); route and clustering method follow the workflow profile. `rerun_subclustering` takes the selected cells as a new object and runs `run_samples_integration` and `run_samples_clustering` on them (HVG, PCA, Harmony across samples, graph, clusters and UMAP of their own; routes follow the workflow profile) and returns the subset (module `sctidy.workflows.samples_workflow`, as it calls the sample workflow); `transfer_cell_labels` maps its labels back. Both accept `default_resolution='stability'` to set the active identity to the stability-centre column (highest median pairwise adjusted Rand index among the resolution columns; ties go to the later column; at least three resolution columns and at least two clusters are required) and record the choice in `uns['sctidy']['subcluster']['resolution_selection']`. `annotate_subclusters_by_similarity` composes `rerun_subclustering`, `estimate_reference_similarity` and `annotate_by_similarity` for level-3 state annotation: it annotates every resolution column against a reference state table and writes the default resolution result back to the full object as `<target>_state`, `<target>_state_subcluster` and `<target>_state_score` obs columns plus `uns['sctidy']['subcluster_annotation']`; no file is written. See [SUBCLUSTER_WORKFLOW.md](SUBCLUSTER_WORKFLOW.md). For 7.2 see [SPLIT_BY_SAMPLE.md](SPLIT_BY_SAMPLE.md). The signatures below are generated from the actual AST.

```python
find_subclusters(data, *, groupby=None, groups, resolutions, route=None, cluster_method=None, leiden_method=None, graph_key=None, cluster_prefix='subcluster', random_seed=0, overwrite=False, default_resolution=None, inplace=False)
rerun_subclustering(data, *, groupby=None, groups, resolutions=None, source=None, route=None, batch_column=None, n_top_genes=2000, exclude_genes=None, exclude_sex_genes=False, run_cell_cycle=False, s_genes=None, g2m_genes=None, vars_to_regress=None, harmony_lambda=1.0, dims=30, resolution_start=0.1, resolution_end=0.9, resolution_step=0.1, cluster_method=None, leiden_method=None, cluster_prefix=None, default_resolution=None, umap_min_dist=None, n_neighbors=None, spread=None, random_seed=42, max_dense_bytes=20_000_000_000)
annotate_subclusters_by_similarity(data, *, groupby=None, groups, reference, support, resolutions=None, source=None, route=None, batch_column=None, n_top_genes=2000, exclude_genes=None, exclude_sex_genes=False, run_cell_cycle=False, s_genes=None, g2m_genes=None, vars_to_regress=None, harmony_lambda=1.0, dims=30, resolution_start=0.1, resolution_end=0.9, resolution_step=0.1, cluster_method=None, leiden_method=None, cluster_prefix=None, default_resolution='stability', umap_min_dist=None, n_neighbors=None, spread=None, random_seed=42, max_dense_bytes=20_000_000_000, sample_column=None, reference_source=None, reference_cell_type_column='cell_type', reference_dataset_column='dataset', reference_n_cells_column='n_cells', min_reference_cells=20, min_query_cells=20, exclude_technical_genes=True, n_top_matches=5, dataset_column=None, lodo_column='lodo_confidence', tier_column='support_tier', compartment_column='compartment', strong_margin=0.02, moderate_margin=0.01, min_datasets=5, min_agree=0.5, state_column=None, subcluster_column=None, score_column=None, inplace=False)
annotate_celltype_subclusters(*, groupby=None, celltypes=None, invert=False, reference, support, resolutions=None, source=None, route=None, batch_column=None, n_top_genes=2000, exclude_genes=None, exclude_sex_genes=False, run_cell_cycle=False, s_genes=None, g2m_genes=None, vars_to_regress=None, harmony_lambda=1.0, dims=30, resolution_start=0.1, resolution_end=0.9, resolution_step=0.1, cluster_method=None, leiden_method=None, cluster_prefix=None, default_resolution='stability', umap_min_dist=None, n_neighbors=None, spread=None, random_seed=42, max_dense_bytes=20000000000, sample_column=None, reference_source=None, reference_cell_type_column='cell_type', reference_dataset_column='dataset', reference_n_cells_column='n_cells', min_reference_cells=20, min_query_cells=20, exclude_technical_genes=True, n_top_matches=5, dataset_column=None, lodo_column='lodo_confidence', tier_column='support_tier', compartment_column='compartment', strong_margin=0.02, moderate_margin=0.01, min_datasets=5, min_agree=0.5)
plot_subcluster_similarity(result, *, celltypes=None, reference_types=None, ncol=None, title=None, annotate=True, highlight_best=True, axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300)
```

`sctidy_object.find_subclusters`, `sctidy_object.rerun_subclustering` and `sctidy_object.annotate_subclusters_by_similarity` delegate. `annotate_celltype_subclusters` runs `annotate_subclusters_by_similarity` for each selected cell type in one call and returns one `sctidy_dict` `{celltype: sctidy_object}`: each value holds only that cell type's cells, the original obs columns plus `<ct>_state`, `<ct>_state_subcluster` and `<ct>_state_score`, and its `uns['sctidy']['subcluster_annotation']` record (with `similarity`, `similarities`, `annotations`, `selected_column`, ...); `celltypes=None` selects every label, `invert=True` the complement; `sctidy_object.annotate_celltype_subclusters` delegates. `plot_subcluster_similarity(result, ...)` draws one subcluster-by-reference heatmap panel per cell type from that `sctidy_dict` (the `similarity` matrix and annotation table of each object's record), with related reference columns only, a shared symmetric colour scale and the row maximum highlighted.

### 7.2 Split into a list by sample

```python
split_by_sample(data, *, sample_column, missing='error')
```

Returns a real Python list; `sctidy_object.split_by_sample` is a thin forward. Sample order, missing-value policy and inherited integration semantics are in [SPLIT_BY_SAMPLE.md](SPLIT_BY_SAMPLE.md).

```python
split_by_ident(data, *, source=None, identity_column='sample_id', species=None, keep_metadata_columns=None, preserve_existing_mitochondrial=False, run_qc=False, qc_columns=('nFeature_RNA', 'nCount_RNA', 'pct_mt'), n_mads=4, directions=('both', 'both', 'higher'), log_columns=('nFeature_RNA', 'nCount_RNA'), return_qc_report=False)
rename_cells_to_barcode(data)
remove_cell_prefix(data, *, prefix=None, identity_column='sample_id')
# sctidy_object thin wrappers: split_by_ident / rename_cells_to_barcode / remove_cell_prefix
```

`split_by_ident` reproduces the R `split_seurat_by_ident` composition, including per-sample MAD QC filtering with `run_qc=True`. It returns `{sample_id: child}` (or `{'objects', 'qc_reports'}` with `return_qc_report=True`), and every child has its cells renamed to barcodes, QC percentages added, and metadata cropped. The two renaming functions return copies. See [SPLIT_BY_SAMPLE.md](SPLIT_BY_SAMPLE.md#r-split_seurat_by_ident-composition).

## Latest mutation style

The 13 mutation entrypoints in single_cell, scanpy_workflow and dimensionality accept only `inplace=False`: default independent copy, `inplace=True` identity. Old `copy=` calls raise TypeError. Constructor, read accessors and backend copy arguments are unchanged. sctidy_object now forwards NormalizeData, mark_low_expression, FindVariableFeatures, ScaleData, RunPCA, FindNeighbors, RunUMAP and FindAllMarkers with explicit backend arguments; FindAllMarkers returns a DataFrame. calculate_qc still uses the newer sc_qc backend.

## Regulon AUC / hierarchical clustering (Module6 batch1)

Four independent native DataFrame APIs (no AnnData facade):

```python
binarize_pyscenic_activity(auc, thresholds, *, missing_threshold='error')
summarize_pyscenic_auc(auc, metadata, *, cell_type_column='celltype', sample_column='sample_id', level='group', min_cells_per_sample_group=1, cell_policy='exact')
analyze_pyscenic_modules(auc, metadata, *, cell_type_column='celltype', sample_column='sample_id', min_cells_per_sample_group=1, row_cluster_k=None, row_distance_method='euclidean', row_hclust_method='complete', cell_policy='exact', leaf_order='lexical')
select_pyscenic_candidates(table, *, min_delta_auc=0, min_rss=None, min_consistency=None, min_comparable_samples=2, min_nearest_group_gap=None, group_specificity='above_rest')
```

`binarize_pyscenic_activity` resides in `sc_regulon_io`, the others in `sc_regulon_specificity`. AUC input is a cells x regulons AUC DataFrame (e.g. from `run_pyscenic_aucell`); the former pySCENIC AUCell file reader was removed and no file reader replaces it.

`sc_aucell_thresholds.explore_aucell_thresholds(auc, *, random_seed=1, threshold_p_value=0.01, smallest_pop_percent=0.25, dens_adjust=2.0)` ports AUCell 1.28 `AUCell_exploreThresholds(plotHist=FALSE)` (R script `read_pyscenic_regulon_activity(method='binary')`) on a cells x regulons AUC DataFrame: ks.test normality check, hist low-bin rules, `density(adjust=2, cut=0)` minima, mixtools 2.0 `normalmixEM` k=2/3 (ECM, random starts/restarts) and the AUCell candidate selection (`minimumDens` preferred). Random numbers follow R `set.seed(seed)` in regulon order. Returns `{'selected': DataFrame[threshold, method, comment], 'candidates': DataFrame[regulon, method, threshold, n_cells]}`; all-zero regulons warn and get NaN. Use `binarize_pyscenic_activity(auc, result['selected']['threshold'], missing_threshold='na')`. Validated against AUCell 1.36.0 / mixtools 2.0.0.1 in R 4.6.2 (`benchmarks/aucell_thresholds`, 3 cases incl. exact KS for < 100 cells: identical methods/comments/candidate rows, thresholds rel. error < 1e-13, identical final RNG position). Thresholds are descriptive score cut-offs, not activity tests. Exact barcode alignment, sample-balanced means, complete sample grid, cell-weighted observed-cell RSS, global HC (not high confidence), candidate support and input contracts: [REGULON_ANALYSIS.md](REGULON_ANALYSIS.md). Complete synthetic direct-call notebook: [regulon_activity_workflow.ipynb](../examples/regulon_activity_workflow.ipynb). No training/PT/tier/condition/ORA/enet or autosave is included.

## Regulon pseudotime / evidence (Module6 batch2)

```python
analyze_pyscenic_pseudotime_by_sample(auc, metadata, *, cell_type_column='celltype', state_column='State', pseudotime_column='Pseudotime', sample_column='sample_id', level='state', min_cells_for_association=20, min_abs_rho=0.3, min_samples=2, min_pt_coverage=0.5, n_coverage_bins=4, min_covered_bins=3, min_shared_pt_coverage=0.5, min_shared_bins=3, cell_policy='exact')
summarize_pyscenic_pseudotime(auc, metadata, *, cell_type_column='celltype', state_column='State', pseudotime_column='Pseudotime', sample_column='sample_id', level='sample', binning='equal_width', n_bins=4, min_cells_per_bin=20, group_weighting='sample_balanced', cell_policy='exact')
integrate_pyscenic_evidence(table, pseudotime=None, *, hc_min_gap=0, hc_require_candidate=True, hc_require_module=True, pseudotime_require_dynamic=True)
analyze_pyscenic_pseudotime_by_cell(auc, metadata, *, cell_type_column='celltype', state_column='State', pseudotime_column='Pseudotime', sample_column='sample_id', min_cells_for_association=20, min_cells_per_bin=20, min_pt_range=0.0, min_abs_rho=0.3, fdr_cutoff=0.05, row_cluster_k=None, row_distance_method='euclidean', row_hclust_method='complete', cell_policy='exact')
```

First two and `analyze_pyscenic_pseudotime_by_cell`: `sc_regulon_pseudotime`; integration: `sc_regulon_evidence`. `analyze_pyscenic_pseudotime_by_cell` replicates the R cell-level analysis (Spearman p-values on raw cells, one global BH FDR, adaptive-bin profiles, local trajectory HC) and returns a dict with six keys; its p-values and FDR are exploratory because cells are not biological replicates. Native DataFrames only; no Scanpy dependency or facade. All-adequate-sample coverage/effect prioritization, complete State evidence, schemas, configurable descriptive defaults, actual-coordinate curves and scientific limits: [REGULON_PSEUDOTIME.md](REGULON_PSEUDOTIME.md). The first two functions have no local trajectory HC or nonmonotonic inference; `analyze_pyscenic_pseudotime_by_cell` provides local trajectory HC and cell-level FDR. `integrate_pyscenic_evidence` is an R port (oracle: `tests/regulon/test_regulon_evidence_r_oracle.py`): it takes the native `select_pyscenic_candidates` table and the `analyze_pyscenic_pseudotime_by_cell` dict/`association_df`, and returns a dict `integrated_df` / `tier1_regulons` / `tier2_regulons` / `settings` with R's HC rule (eligible, candidate, module, `nearest_group_gap > hc_min_gap`), any-State pseudotime summary and tiers.

## Regulon target edges / reused local ORA (Module6 batch3)

```python
read_pyscenic_regulons(path, *, format='ctx', max_file_bytes=67108864, max_field_bytes=4194304, max_ast_nodes=200000, max_ast_depth=16, max_edges=1000000)
annotate_pyscenic_regulons(targets, *, gene_sets, background, regulon_names=None, min_target_genes=5, min_gene_set_size=10, max_gene_set_size=500)
```

Both are independent native DataFrame APIs in `sc_regulon_annotation`, without aliases or AnnData facade. Reader uses explicit local UTF-8-sig ctx/ctx_flat/flat, bounded nonexecuting literals and occurrence-preserving edges; it never changes csv.field_size_limit. Annotation requires exact-ID local Mapping and tested background (all edges must belong), ignores weights, reuses the existing ORA backend and retains all size-eligible terms including zero overlap in each regulon's BH family. Untested placeholders have nullable counts and NaN statistics, unlike tested p=1 rows. It never rewrites candidate/evidence tiers, maps IDs, downloads or saves. Full schemas, safety budgets and limitations, namespace/universe responsibility, source differences and runnable example: [REGULON_ANNOTATION.md](REGULON_ANNOTATION.md), [synthetic notebook](../examples/regulon_annotation_workflow.ipynb).

## clusterProfiler-compatible regulon annotation (R `annotate_pyscenic_regulons`)

```python
annotate_pyscenic_regulons_go_kegg(regulons, *, regulon_names=None, species, enrichment_type=('GO_BP', 'KEGG'), p_value_cutoff=0.05, q_value_cutoff=0.2, top_n_terms=3, min_target_genes=5, gene_id_type='SYMBOL', apply_cutoffs=True)
```

Port of the project R function (clusterProfiler 4.22.0 `enrichGO`/`bitr`+`enrichKEGG`, enrichit 0.2.7). `regulons` is a `regulon -> targets` Mapping or a `read_pyscenic_regulons` edge table. Returns `{'regulon_annotation', 'regulon_summary', 'full_results'}` with the R column names. GO is offline (OrgDb 3.24.6 / GO.db 3.24.0 snapshot plus the same-release `annotations/go_3.24_keys.sqlite` key table; SYMBOL/ENSEMBL targets are mapped to Entrez IDs as clusterProfiler 4.22 does, including its hybrid key space when some targets do not map); KEGG is live REST and raises on download failure. `apply_cutoffs=True` (default, current R) applies enrichit `get_enriched` filtering before `top_n_terms`; `False` reproduces the previous R behaviour, whose unfiltered `@result` ignored the cutoffs. Details and oracle: [REGULON_ANNOTATION.md](REGULON_ANNOTATION.md).

## Standalone AUCell (Module6 batch4)

```python
run_pyscenic_aucell(expression, regulons, *, expression_scale, auc_threshold=0.05, noweights=False, normalize=False, random_seed=42, n_jobs=1)
```

`sc_regulon_inference` accepts dense cells-by-genes expression and an exact four-column final-membership table (`regulon`, `tf`, `target`, `weight`). It calls the in-package pySCENIC 0.12.1/ctxcore 0.2.0 AUCell port, validates >=80% target coverage, and returns detached continuous float64 cells-by-regulons scores in explicit input order. No raw CTX conversion, preprocessing, ID mapping, AnnData facade, activity thresholds or exports. `auc_threshold` is a recovery-rank fraction, not an activity threshold. Contract, memory/weight provenance and optional-dependency constraints: [REGULON_INFERENCE.md](REGULON_INFERENCE.md). Implementation tests do not imply biological validation.

## Standalone GRN (Module6 batch5)

```python
run_pyscenic_grn(expression, *, tf_names, expression_scale, method='grnboost2', random_seed=42, n_jobs=1)
```

Dense cells-by-genes input and explicit unique exact TF IDs; in-package Arboreto 0.1.6 GRNBoost2/GENIE3 port only (no Dask, no environment variable), no preprocessing or sign/causality claims. Returns detached canonical `TF,target,importance` edges. `n_jobs`: only 1 is supported in this release; process-global RNG restoration (not thread-concurrent safe). Missing/constant TFs warn with counts; invalid/empty TF intersections fail. Contract and bounded-runtime limitations: [REGULON_INFERENCE.md](REGULON_INFERENCE.md); example: [regulon_grn_workflow.ipynb](../examples/regulon_grn_workflow.ipynb).



## Native cisTarget (Module6 batch6)

`sc_regulon_cistarget.run_pyscenic_cistarget(expression, adjacency, *, ranking_paths, motif_annotations_path, expression_scale, rank_threshold=5000, auc_threshold=0.01, nes_threshold=3.0, min_genes=5, thresholds=(0.75, 0.9), top_n_targets=(50,), top_n_regulators=(5, 10, 50), rho_threshold=0.03, mask_dropouts=True, keep_only_activating=True, motif_similarity_fdr_cutoff=0.001, orthologous_identity_threshold=0.0, weighted_recovery=False, n_jobs=1)` returns one native typed CTX DataFrame. `finalize_pyscenic_regulons(motif_enrichment)` returns exactly `regulon, tf, target, weight`. Both are independent functions; no implicit GRN/AUC, saving, downloads or environment changes. In-package pySCENIC/ctxcore port; pyarrow reads the Feather rankings. Full input/resource, scale, weight and lifecycle limits: [REGULON_INFERENCE.md](REGULON_INFERENCE.md).

## Spatial neighborhood statistics (priority batch2)

`spatial_neighborhood_statistics.spatial_neighborhood_enrichment(data, *, graph_key, library_column=None, annotation_column=None, n_permutations, random_seed, exchangeability_strata=None, type_pairs=None, missing='fixed', max_memory_bytes=256 * 1024 ** 2)` returns one per-library/pair DataFrame: undirected counts, conditional random-labeling moments, residual fractions, plus-one enrichment/depletion tails and per-library/per-tail BH. The fixed-graph null does **not** preserve tissue label autocorrelation.

`compare_spatial_neighborhoods(library_statistics, *, libraries, patient_column, sample_column, condition_column, reference, contrast, design, library_replicates='error', categorical_covariates=None, numeric_covariates=None, alpha=0.05, leave_one_out=False)` returns named `library_effects`, `patient_effects`, `inference` tables. Explicit slice aggregation precedes independent-patient or complete-paired difference-score OLS HC3 t inference; no spot/edge pseudoreplication or random-effects claim. Exact null, missing/zero/absent semantics, family and metadata contracts: [SPATIAL_NEIGHBORHOOD_STATISTICS.md](SPATIAL_NEIGHBORHOOD_STATISTICS.md). With `leave_one_out=True`, a fourth table compares patient-level coefficients after omitting all slices from each patient.

## Reference mapping validation (priority batch4)

`reference_mapping_validation.evaluate_reference_mapping` reuses frozen reference-only PCA+kNN with explicit pairwise-disjoint training/calibration/evaluation donors, fixed genes/rank/k/seed/resource bound and optional leave-one-type-out truth. Calibration searches only caller thresholds for maximum macro-donor coverage under an empirical accepted-error constraint; evaluation donors never fit or calibrate. `apply_reference_mapping_rule` applies an available rule separately; `summarize_reference_mapping` returns descriptive donor/class/confusion and macro-donor tables. No calibrated probability, distribution-free bound, batch correction, p-values or automatic persistence. Exact signatures and contracts: [REFERENCE_MAPPING_VALIDATION.md](REFERENCE_MAPPING_VALIDATION.md); runnable example: [annotation/reference_mapping_validation.py](../examples/reference_mapping_validation.py).

## Regulon reference-resource registry

`sc_regulon_resources` exposes `create_resource_db(db_path)`, `register_resources(db_path, resources)` and `query_resources(db_path, *, species=None, assembly=None, resource_kind=None, verify_hash=False, limit=None)`. This explicit SQLite registry stores resource metadata and file digests only; it does not download/select resources or store analysis results, and it is not connected to an inference facade. Species/assembly, source provenance, verification semantics, schema and limitations: [REGULON_RESOURCES.md](REGULON_RESOURCES.md).


## Patient-aware trajectory statistics

`trajectory_sample_statistics.trajectory_sample_statistics` provides explicit continuous-score Gaussian OLS with frozen pseudotime splines, covariates and biological donor-cluster CR1 inference. Branch main effects are nuisance; joint spline interactions test trend differences. Cell-weighted, conditional on estimated pseudotime; not NB/VGAM or a trajectory-uncertainty model. Full contract: [TRAJECTORY_SAMPLE_STATISTICS.md](TRAJECTORY_SAMPLE_STATISTICS.md).

## Plotting colour defaults

All plotting functions use the global default categorical palette (`hue` unless changed with `set_default_palette`, e.g. `'topic_regulatory'`) for automatically assigned discrete/group colours. `set_default_palette`, `sctidy_palette`, `preview_palette` and `palette_context` also accept fixed-length journal, scientific-tool and design-system styles: `npg` (`nature`), `nrc`, `aaas` (`science`), `cell`, `lancet`, `nejm`, `jama`, `bmj`, `jco`, `d3`, `ucscgb`, `igv`, `cosmic`, `uchicago` and `material`; they may also be forced with the `style:` prefix and raise `ValueError` when more colours are requested than the style defines. `cell` is a ScTidy-defined colour set, not an official Cell Press table. Continuous colormaps (including viridis) and semantic/special-purpose colours (outlier, up/down/NS, clipped, frozen/NS, grey backgrounds and similar) are unchanged. Explicit user-provided colour mappings and palettes continue to take precedence.

