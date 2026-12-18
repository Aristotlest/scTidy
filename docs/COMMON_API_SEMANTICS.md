# Semantics of common functions (sequential optimization batch 5)

Limited scope: common IO (single object and Seurat batch reading), create, offline annotation, cell/gene QC, filtering, normalize/HVG, PCA/neighbors/UMAP/Leiden and markers. This is not an audit of every public API, and it does not include ScaleData, spatial platforms or resource scheduling. There are 18 entry points in total (`run_clustering` was made private on 2026-12-09; its public entry is `run_samples_clustering(route='scanpy')`); the actual signatures are listed at the end. The manifest is still the inventory of public interfaces; there are no new public functions, so the manifest does not need to be rewritten.

## Shared boundaries

- One call returns one assignable result. A single object is not wrapped in a dict; only real batch reading returns a named dict. Nothing is saved automatically, and the tutorial writes no research artifacts.
- `source` explicitly selects `X`, `layer:<key>` or `raw`; `X`/`raw` do not automatically mean counts. A numeric check cannot prove the biological source, the normalization or the species.
- `create_sc_object` and all readers return `sctidy_object`. `annotate_sc_features`, the three `sc_qc` entry points and `filter_qc` accept native objects or wrappers and keep the return type. The free functions of `scanpy_workflow` and `dimensionality` listed below accept native AnnData; their wrapper methods only forward. `find_all_markers` accepts both and returns only a native DataFrame.
- Writing entry points default to `inplace=False` and return an independent object, protecting counts, axes and ordinary metadata. The QC metric and flag, doublet scoring, feature marking, module/cell-cycle/UCell scoring, gene position, gene ID renaming, normalization, HVG, scaling, PCA, neighbour, clustering, UMAP, integration, CNV, Milo neighbourhood, trajectory (including Slingshot) and Monocle3 entry points, as well as the metadata-only steps (`set_idents`, `set_default_source`, `set_workflow`, `standardize_column_names`, `rename_cells_to_barcode`, `remove_cell_prefix`), share the input's unchanged matrices (X, layers, obsm, varm, obsp, varp, raw.X; NumPy, CSR, CSC) with the result as read-only aliases and copy only metadata and uns: the result gets new slots instead of a copy of every matrix, an in-place write into a shared matrix of the result raises `ValueError: assignment destination is read-only`, and the input stays writable. Call `obj.copy()` (or `AnnData.copy()`) for writable matrices; do not write into the input's matrices in place while results that share them are in use. Other entry points still deep-copy, which costs memory and does not guarantee isolation of arbitrary custom objects. An explicit in-place write returns the same input object. The filter_qc wrapper keeps its identity, but its internal `.adata` is **replaced** by the subset; a previously held `.adata` reference does not become the subset. The other listed wrapper methods keep the identity of the internal AnnData in place.
- In-place writes on views are rejected; backed/lazy objects are rejected as each implementation specifies, and the user must materialize them explicitly. Nothing is committed before ordinary validation/candidate construction errors are ruled out. This is not a transactional guarantee against concurrency, OOM or arbitrary side effects of external backends.
- Analysis history is the only extra write on the returned object: each successful outermost call appends one step to `uns['sctidy']['history']` of the returned independent object (and of the input when `inplace=True`). A non-inplace call never modifies the input (also when it returns the input itself), and DataFrame results are not changed. Objects from two runs differ in history (timestamp, facade name), so remove history or use `set_history_recording(False)` when comparing results. See [ANALYSIS_HISTORY.md](ANALYSIS_HISTORY.md).
- A seed **does not apply** to deterministic functions, and no uniform parameter is invented. The `random_seed` of PCA/neighbors/UMAP/Leiden is a non-bool integer in `[0, 2**32-1]`. For markers it is a non-bool non-negative integer (the adapter has no explicit upper bound; the constraints of the NumPy/Scanpy backend it is passed to still apply). A fixed seed only promises reproducibility for a given input in the current version/environment, not bit-identical results across versions or platforms. Changing the seed only checks that the backend really receives it; the output is not required to change.

## Per-function semantics table

`Native transform` = accepts only AnnData; returns a new AnnData by default and the same AnnData in place. The matching wrapper returns a new wrapper by default and self in place. `Same-type transform` = accepts AnnData/wrapper; returns an independent copy of the same type by default and the input in place. Each row below records source, return/identity, overwrite and errors, and the actual backend.

| Function | Input/source/scale | Return and identity | overwrite / error boundaries | seed and backend |
| --- | --- | --- | --- | --- |
| `object_io.create_sc_object` | Non-negative integer counts, cells×features; sparse/ndarray needs explicit IDs for both axes; a DataFrame brings its own axes; metadata is aligned by ID | One new wrapper; X/counts physically independent, metadata copied; no inplace | No overwrite; empty axes, duplicate/empty IDs, wrong axes, non-integer/non-finite/negative counts are rejected | Not applicable; AnnData/SciPy/pandas |
| `object_io.read_sc_object` | Explicit/auto format; H5AD keeps its existing semantics; named table/MTX needs the correct orientation; source_kind can declare counts/unknown; platform selects auto (default)/10x_chromium/visium/visium_hd/stereoseq/bulk (the load_samples platforms plus auto and bulk); auto sends Visium/HD directories and .gef/.gem to the spatial readers and reads every other input by format as 10x_chromium; a Seurat object in a trusted RDS/RData goes through the Seurat path (counts required, x=counts/data/scale, strict by default, union explicit) | One new wrapper; files are not overwritten; no inplace | No overwrite; ambiguous directories, wrong axes, format mismatches and conflicting counts declarations are rejected; arbitrary H5AD uns is not guaranteed lossless. In the 10x path X and counts are independent copies, as in create | Not applicable; AnnData/Scanpy 10x/SciPy; the R branch calls the existing bridge when needed |
| `object_io.read_sc_objects` | path/sequence/named mapping; selects the final object_names; no merge | One named dict whose values are independent wrappers; a single RData file uses object names, multiple files use `alias::object`; a single RDS uses the alias; no inplace | No overwrite; key collisions within a batch or selecting a missing object are rejected; a failure raises and returns no partial dict; R errors become a RuntimeError with context | Not applicable; calls the existing R bridge sequentially |
| `sc_features.annotate_sc_features` | Queries the bundled SQLite with the original var_names; species is 'human' or 'mouse', taken when omitted from the object record (`set_species`) or its Ensembl IDs, else an error; matrices and IDs/raw are not changed | Same-type transform; the thin method `sctidy_object.annotate_sc_features` forwards | Existing five output columns or feature_annotation need overwrite; wrong species/options/unknown custom IDs are rejected; unmapped features keep NA/the old ID label; no network access | Not applicable; local SQLite/convert_gene_ids; no guess from symbol case |
| `sc_qc.calculate_qc` | Explicit counts source; raw may have its own feature axis and uses its own var flags; count sums/detected counts and percentages on 0–100 | Same-type transform; writes eight obs metrics and the latest qc config; no expression is written | Output columns/existing records need overwrite; unknown provenance warns, known non-counts are rejected; percentages of zero-library cells are NA, and unknown flags are not assumed to be non-members | Not applicable; SciPy/NumPy; not the old scanpy_workflow.calculate_qc |
| `sc_qc.calculate_gene_qc` | Explicit counts; must share the main var axis (raw is not reordered); per-gene statistics | Same-type transform; `sctidy_object.calculate_gene_qc` forwards directly | Output/record conflicts need overwrite; wrong axes/invalid counts are rejected | Not applicable; SciPy/NumPy |
| `sc_qc.calculate_qc_metrics` | Same as above; combines cell and gene QC on the main var axis | A single object of the same type, not a dict of duplicated large objects; `sctidy_object.calculate_qc_metrics` forwards directly | Both kinds of candidates are completed before commit; any conflict needs overwrite, and errors leave no partial writes | Not applicable; reuses the two functions above |
| `sc_qc_filter.filter_qc` | Existing obs metrics, QC is not computed; fixed inclusive bounds, None means unbounded; or explicit MAD/batch/directions/log10p1 | Same-type subset; all features and the independent raw axis are kept; in-place wrapper replaces adata, native keeps its identity | An existing filter record needs overwrite; invalid metrics/thresholds/missing policies are rejected; a warning is issued only when cells are removed and specific old graphs/results are inherited; graphs are only induced subgraphs and are not recomputed | Not applicable; NumPy/pandas/AnnData |
| `scanpy_workflow.normalize_log1p` | Explicit non-negative integer counts on the same axis; natural log1p after normalize_total(target_sum=10000); the target layer defaults to lognorm; raw is not set automatically | Native transform; X unchanged by default; the wrapper `NormalizeData(set_x=...)` corresponds to the function's `set_x` | An existing target layer needs overwrite; the target must not equal source; source=X with set_x=True is rejected; zero libraries keep zeros and warn | Not applicable; Scanpy pp.normalize_total/log1p |
| `scanpy_workflow.select_highly_variable` | Explicit flavor: seurat (default, vst) is counts and needs skmisc; scanpy (dispersion) is user-declared natural log1p; raw must match the main axis exactly | Native transform; writes only var/uns, no subset; FindVariableFeatures forwards directly | HVG column/uns conflicts need overwrite; no automatic fallback; n_top_genes does not guarantee an exact number under ties | Not applicable; Scanpy pp.highly_variable_genes; vst/skmisc |
| `dimensionality.run_pca` | Explicit finite numeric source on the same axis, may be centered and contain negatives; mask_var=None uses all features, no automatic HVG; n_comps < min(cells,selected features) | Native transform; obsm X_pca, varm PCs, uns pca (custom keys follow the implementation) | Output family conflicts need overwrite; named ownership/structure protection is kept; degenerate data is not patched; overwriting prompts re-evaluation downstream | uint32 range; only the features selected by mask are copied and passed to Scanpy pp.pca (centered; `covariance_eigh` on the Seurat route, `arpack` on the scanpy route); the CSR layer of `scale_data(mask_var=...)` is densified on the selected columns |
| `dimensionality.build_neighbors` | Required `method` (`'scanpy'`/`'seurat'`, no default); reduction (reads obsm['X_<reduction>'], X is forbidden; `None` reads the default reduction recorded by `run_pca` or the integration functions); `'scanpy'`: Euclidean UMAP kNN, n_neighbors ∈[2,n_obs-1]; `'seurat'`: Seurat's Annoy kNN (`nn_method='annoy'`, or exact `'rann'`) + pruned SNN (Seurat FindNeighbors); explicit dims possible; arguments of one route raise on the other | Native transform; `'scanpy'`: uns config and two obsp graphs; `'seurat'`: obsp SNN and kNN graphs; expression unchanged | Output family needs overwrite; graphs of other owners/non-canonical unsafe graphs are not overwritten blindly | `'scanpy'` only, uint32 range (`'seurat'` takes no seed; Annoy uses its fixed seed, as Seurat); passed to Scanpy pp.neighbors, umap backend; exact graphs on small samples may not change with the seed; for n_obs ≥ 8192 Scanpy's own PyNNDescentTransformer parameters are used, and only its csr_array output is converted to csr_matrix (to avoid the missing getnnz in scipy 1.15); the neighbor algorithm is unchanged |
| `dimensionality.run_scanpy_umap` | neighbors_key of an existing valid graph (`None` takes the one `build_neighbors(route='scanpy')` graph and raises on none or several); PCA is not required; no automatic graph building | Native transform; obsm X_umap/uns umap | family needs overwrite; min_dist>spread, invalid graphs and conflicts with outputs of the original representation are rejected | uint32 range; passed to Scanpy tl.umap/umap with fixed init_pos=random/maxiter=200 |
| `dimensionality.find_clusters` | Required `method` (`'scanpy'`/`'seurat'`, no default); explicit or route-default graph (`'neighbors'`/`'snn'`) and one or more unique positive resolutions; the graph is not rebuilt; this is not cell-type annotation | A native object with one obs categorical column per resolution (`[prefix_]<method>_<cluster_method>_res_<r>`); the `sctidy_object.find_clusters` wrapper also sets the last column as active identity; committed after all resolutions are completed | Existing columns need overwrite; invalid graphs/resolutions and arguments of the other route are rejected | `'scanpy'`: uint32 range, passed to Scanpy tl.leiden (flavor=igraph, directed=False/use_weights=True/n_iterations=2) or igraph Louvain with the same seed for every resolution; `'seurat'`: signed 32-bit, Java `Random` stream of the Seurat ModularityOptimizer port |
| `sc_markers.find_all_markers(route='scanpy')` | Explicit user-declared natural log1p source on the same axis; explicit groupby/optional groups; sample_column only supports counting and does not introduce a biological-replicate model | Native DataFrame (accepts AnnData/wrapper), Seurat column names; read-only, no inplace; `FindAllMarkers(route='scanpy')` returns a table with the same meaning | No overwrite; fewer than min_cells_group/no groups/no markers passing raise ValueError; filtering by the configuration after BH, scientific default thresholds unchanged | Non-negative integer, default 42, no adapter upper bound; default_rng is used for optional per-group downsampling; passed to Scanpy rank_genes_groups Wilcoxon/BH/tie_correct=False; without downsampling the test is deterministic. `route='seurat'` is a different algorithm (see MARKERS.md) |

## Figure size

Package-wide convention (2026-11-26; not limited to the 19 entry points above):

- Analysis functions accept no figure size parameter.
- Plotting functions return a figure object (plotnine `ggplot`, or Matplotlib `Figure` / `Axes` / a named dict of these); they do not show or save.
- Size is set by the caller when showing or saving: for plotnine use `p + theme(figure_size=(w, h))` or `p.save(path, width=w, height=h)`; for Matplotlib use `fig.set_size_inches(w, h)` (`ax.figure.set_size_inches(w, h)` when Axes is returned), or set it before saving.
- Saving has no 25-inch limit: a plotnine figure returned by a scTidy function saves at any `width`/`height` (plotnine's own default, `limitsize=True`, refuses more than 25 inches); pass `limitsize=True` to keep that check. A returned composition (several panels) also takes `width`, `height` and `units` in `save`, like a single ggplot; plotnine's own compositions ignore them. Figures combined later by the user (`p1 | p2`) are plain plotnine objects: use `limitsize=False` and `& theme(figure_size=(w, h))` there.
- Matplotlib figures whose size is set automatically from content can still be overridden afterwards: `sc_annotated_heatmap.plot_annotated_heatmap` (height follows the number of rows and annotation bars) and `sc_cellphonedb.plot_cellphonedb_interactions` (height follows the number of pairs shown; you can also pass an `ax` of your own size).
- If a multi-panel Matplotlib figure must re-layout after resizing, it uses constrained layout at creation (recomputed on every draw/save) and does not call `tight_layout` at creation; for example `cellrank_analysis.plot_cellrank_result`. No exceptions: no plotting function accepts a size parameter.

Parameter changes and validation evidence are in [API_PARAMETER_DECISIONS.md](API_PARAMETER_DECISIONS.md#plot-size-batch-2026-11-26).

## Runnable tutorial and validation scope

The [linear synthetic tutorial](../examples/common_api_semantics_linear.py) assigns step by step: small sparse counts → explicit offline SQLite → QC/fixed filter → normalize/HVG → PCA → neighbors/UMAP/Leiden → markers. Parameters are written in place; there is no shared parameter block, automatic saving or online query. The synthetic library is only metadata, and markers are a cell-level exploration that does not pretend to be inference over independent biological replicates. raw is not created automatically; the behaviour of an independent raw axis is covered separately by contract tests.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg python -B examples/common_api_semantics_linear.py
```

`tests/test_common_api_semantics.py` adds checks for real facade/default-copy/inplace identity, forwarding of signatures/explicit parameters, a changed seed reaching the real backend, reproducible marker downsampling, no mutation on raw/source wrong-axis errors, and consistency with the limited manifest. Existing designated tests cover reproducibility of the actual chain with a fixed seed, overwrite of each output family, error paths and isolation of ordinary metadata. This is not a whole-repository review; readers rely on the existing IO regressions, and R/Cell Ranger or research objects are not rerun.

## Actual signatures (extracted from the current definitions; contract tests guard against drift)


### object_io

```python
create_sc_object(counts, *, obs=None, var=None, obs_ids=None, feature_ids=None)
read_sc_object(path, *, platform='auto', format='auto', object_name=None, assay=None, source_kind=None, rscript=None, timeout=None, matrix_file=None, feature_file=None, barcode_file=None, metadata_file=None, orientation=None, metadata_id_column='obs_id', counts_layer=None, data_layer=None, scale_layer=None, x=None, reductions=None, feature_policy=None, value_type=None, samples=None, gene_column=None, **platform_options)
read_sc_objects(paths, *, object_names=None, assay=None, counts_layer='counts', data_layer=None, scale_layer=None, x='counts', reductions=True, feature_policy='strict', rscript=None, timeout=120)
```

### sc_features

```python
annotate_sc_features(data, *, species=None, from_type='auto', strip_ensembl_version=True, qc_feature_sets=None, overwrite=False, inplace=False)
```

### sc_qc

```python
calculate_qc(data, *, source, overwrite=False, inplace=False)
calculate_gene_qc(data, *, source, overwrite=False, inplace=False)
calculate_qc_metrics(data, *, source, overwrite=False, inplace=False)
```

### sc_qc_filter

```python
filter_qc(data, *, method='mad', thresholds=None, qc_columns=None, batch_column='sample_id', n_mads=4, directions=None, log_columns=None, min_cells=3, missing='drop', overwrite=False, inplace=False)
```

### scanpy_workflow

```python
normalize_log1p(data, *, source, target_sum=10000.0, layer='lognorm', set_x=False, route='scanpy', overwrite=False, inplace=False)
select_highly_variable(data, *, source, route='seurat', n_top_genes, batch_column=None, n_bins=20, span=0.3, batch_combine='seurat', overwrite=False, inplace=False)
```

### dimensionality

```python
run_pca(data, *, source, n_comps=30, mask_var=None, key_added='pca', random_seed=0, overwrite=False, inplace=False)
build_neighbors(data, *, method, reduction, dims=None, n_neighbors=None, key_added=None, prune_snn=None, random_seed=None, overwrite=False, inplace=False)
run_scanpy_umap(data, *, neighbors_key, key_added='umap', min_dist=0.5, spread=1.0, n_components=2, random_seed=0, overwrite=False, inplace=False)
find_clusters(data, *, method, cluster_method=None, graph_key=None, resolutions=None, random_seed=0, cluster_prefix=None, modularity_function=None, n_start=None, n_iter=None, group_singletons=None, overwrite=False, inplace=False)
```

### sc_markers

```python
find_all_markers(data, *, source, groupby=None, route='seurat', features=None, groups=None, logfc_threshold=0.1, min_pct=None, min_diff_pct=None, only_pos=None, max_cells_per_ident=None, random_seed=None, min_cells_group=3, return_thresh=None, pseudocount=None, base=None, adjusted_p_value_cutoff=None, final_min_log2_fc=None, final_min_pct_in_group=None, final_min_pct_difference=None, exclude_qc_genes=None, exclude_ensembl=None, top_n=None, sample_column=None, gene_symbol_column=None)
```

