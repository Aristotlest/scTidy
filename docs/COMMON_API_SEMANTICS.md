# Semantics of common functions (sequential optimization batch 5)

All plotting functions use the global default categorical palette `hue` (`scales::hue_pal()`, changeable with `set_default_palette`) for default discrete group colours, including cluster, state, cell type, sample, batch and facet groups. Continuous colour scales (including viridis gradients) and semantic colours (outlier, up/down/NS, clipped and frozen labels) are unchanged. Explicit colour arguments keep their existing override behavior.

`plot_umap`, `plot_dotplot`, `plot_sc_violin`, `plot_spatial`, `plot_clustree_overlay`, `plot_clustree`, `plot_composition`, `plot_cell_type_percentage` and `plot_qc_overview` display once by default. Use `show=False` to suppress display and `save='figure.png'` to export one file before display. The original plotnine object remains editable. `figsize=(width, height)` sets the whole figure in inches, including QC panels. `dpi=300` applies only to export. Without an override QC uses 4.4 inches per panel plus one inch for a batch legend and a height of 4.6 inches.

`axis_labels=False` hides axis titles, tick text and tick marks. The clustree resolution axis still requires `show_axis=True`. `legend_position` accepts right, left, top, bottom or none and moves only visible guides, including the last QC batch guide. `plot_spatial(legend_position=None)` keeps continuous Visium legends at the top and categorical or fallback legends on the right. Explicit `'right'` moves visible Visium legends to the right. UMAP retains its top legend default. `title` adds one heading above the whole multi-panel UMAP without replacing feature titles. For violins it applies to single panels only. See [FUNCTIONS.md](FUNCTIONS.md) for individual signatures and other plotting modules.


`plot_embedding`, `plot_feature`, `plot_topic_regulatory_map`, `plot_cellrank_result`, `plot_annotated_heatmap` and `plot_cellphonedb_interactions` display once after optional export. Use `show=False` to suppress display. `save` takes an image path except for CellRank, which writes `terminal_states.png` and `fate_probabilities.png` in a directory. CellRank displays its two plots as one combined figure; ending a cell with one entry of the returned dict displays only that entry. `dpi` defaults to 300 for export. `figsize` overrides the default in inches. `axis_labels=False` hides axis text and ticks. `legend_position` accepts right, left, top, bottom or none where a legend or colorbar exists. `title` accepts text or, for CellRank, titles keyed by figure name. Embedding `color_values` supports partial categorical mappings or ordered colors. Feature `expression_colors` overrides `cmap` and `expression_range` clips only the display.

The table and signatures below cover 16 module functions: common IO (single object and Seurat batch reading), creation, offline annotation, cell/gene QC, filtering, normalization/HVG, PCA/neighbors/UMAP/Leiden, markers and external embedding import. This is not an audit of every public API. The full [API manifest](api_manifest.json) includes both `single_cell.set_embedding` and its `sctidy_object` method.

## Shared boundaries

- One call returns one assignable result. A single object is not wrapped in a dict; only real batch reading returns a named dict. Nothing is saved automatically, and the tutorial writes no research artifacts.
- `source` explicitly selects `X`, `layer:<key>` or `raw`; `X`/`raw` do not automatically mean counts. A numeric check cannot prove the biological source, the normalization or the species.
- `create_sc_object` and all readers return `sctidy_object`. `annotate_sc_features`, the three `sc_qc` entry points, `filter_qc` and `set_embedding` accept native objects or wrappers and keep the return type. The free functions of `scanpy_workflow` and `dimensionality` listed below accept native AnnData; their wrapper methods only forward. `find_all_markers` accepts both and returns only a native DataFrame.
- Writing entry points default to `inplace=False` and return an independent object, protecting counts, axes and ordinary metadata. The QC metric and flag, doublet scoring, feature marking, module/cell-cycle/UCell scoring, gene position, gene ID renaming, normalization, HVG, scaling, PCA, neighbour, clustering, UMAP, external embedding import, integration, CNV, Milo neighbourhood, trajectory (including Slingshot) and Monocle3 entry points, as well as the metadata-only steps (`set_idents`, `set_default_source`, `set_workflow`, `standardize_column_names`, `rename_cells_to_barcode`, `remove_cell_prefix`), share the input's unchanged matrices (X, layers, obsm, varm, obsp, varp, raw.X; NumPy, CSR, CSC) with the result as read-only aliases and copy only metadata and uns: the result gets new slots instead of a copy of every matrix, an in-place write into a shared matrix of the result raises `ValueError: assignment destination is read-only`, and the input stays writable. Call `obj.copy()` (or `AnnData.copy()`) for writable matrices; do not write into the input's matrices in place while results that share them are in use. Other entry points still deep-copy, which costs memory and does not guarantee isolation of arbitrary custom objects. An explicit in-place write returns the same input object. The filter_qc wrapper keeps its identity, but its internal `.adata` is **replaced** by the subset; a previously held `.adata` reference does not become the subset. The other listed wrapper methods keep the identity of the internal AnnData in place.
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
| `single_cell.set_embedding` | Finite real coordinates from a DataFrame, CSV path or positional `(n_obs, 2)` ndarray | Same-type transform; writes `obsm[key]` without changing the cell axis | `columns` is for DataFrame/CSV only (non-`None` raises `ValueError` for ndarrays); `key` must start with `X_`; existing keys require `overwrite=True`; no in-place writes to views | No seed or recomputation |

### External embedding import

DataFrames and CSV files use unique, case-sensitive column names. The default CSV header is `cell_id,UMAP_1,UMAP_2`. Every record must have the same number of fields as the header. CSV IDs are read as text: `001`, `1`, `True` and `NA` retain their spelling. Numeric and boolean values in a DataFrame ID column are not strings and are rejected.

Use `cell_id` or `obs_id` (if both are present, their strings must match row by row, regardless of dtype), otherwise the unique DataFrame index. IDs must be nonblank strings covering `obs_names` exactly once, without whitespace trimming. Rows are reordered to `obs_names`. A default `RangeIndex` is invalid: supply a `cell_id` column, specify `columns` or pass a positional ndarray. Without the `UMAP_1`/`UMAP_2` pair, exactly two non-ID columns are required, in table order. For DataFrame and CSV inputs, explicit `columns=(id_col, x_col, y_col)` overrides this selection and ignores other ID columns. Passing non-`None` `columns` with an ndarray raises `ValueError`.

Each cell needs two finite real coordinates. Positional arrays are copied before validation and replacement warnings; masked coordinates are rejected.

Only writes to `X_umap` are blocked when the registered `umap` reduction points to another physical key. Registrations and defaults are not changed. Existing keys require `overwrite=True`. Replacement emits a `UserWarning` if a registered reduction or the default reduction references the key, and warns about detected downstream dependencies. Retained results are not recomputed.

## Figure size

Package-wide convention (2026-11-26; not limited to the functions above):

- Analysis functions accept no figure size parameter.
- Both velocity functions return plotnine plots and display once by default after optional saving; a dict of plots (`plot_velocity_result` and multi-colour `plot_rna_velocity`) is displayed once as one combined figure. Use `show=False` for editable figures. `plot_rna_velocity` accepts a file for a single name and a directory for a sequence (`<column>.png`). `plot_velocity_result` requires a directory (`embedding.png`, `stream.png`).
- Size is set by the caller when showing or saving: for plotnine use `p + theme(figure_size=(w, h))` or `p.save(path, width=w, height=h)`; for Matplotlib use `fig.set_size_inches(w, h)` (`ax.figure.set_size_inches(w, h)` when Axes is returned), or set it before saving.
- Saving has no 25-inch limit: a plotnine figure returned by a scTidy function saves at any `width`/`height` (plotnine's own default, `limitsize=True`, refuses more than 25 inches); pass `limitsize=True` to keep that check. A returned composition (several panels) also takes `width`, `height` and `units` in `save`, like a single ggplot; plotnine's own compositions ignore them. Figures combined later by the user (`p1 | p2`) are plain plotnine objects: use `limitsize=False` and `& theme(figure_size=(w, h))` there.
- Matplotlib figures whose size is set automatically from content can still be overridden afterwards: `sc_annotated_heatmap.plot_annotated_heatmap` (height follows the number of rows and annotation bars). `communication.cellphonedb.plot_cellphonedb_interactions` (height follows the number of pairs shown) returns a ggplot, so use `figsize` or `+ theme(figure_size=(w, h))`; with a supplied `ax` it returns that Matplotlib `Axes` and keeps its size.
- `plot_topic_regulatory_map` returns one plotnine `ggplot` with an explicit `figsize=None` default (14.5 x 8.2 inches) because its fixed panel grid and bottom legend boxes do not adapt to arbitrary sizes; resize with `+ theme(figure_size=(w, h))`, which keeps the legend geometry relative to the original layout.
- If a multi-panel Matplotlib figure must re-layout after resizing, it uses constrained layout at creation (recomputed on every draw/save) and does not call `tight_layout` at creation; plotnine compositions recompute their layout on every draw. `plot_rna_velocity` also accepts an explicit `figsize` in inches (default 8 x 8); the `plot_velocity_result` entries default to 10 x 8 (embedding composition) and 8 x 8 (stream) inches and take `+ theme(figure_size=(w, h))` (use `& theme(...)` for other theme elements of every embedding panel).

Parameter changes and validation evidence are in [API_PARAMETER_DECISIONS.md](API_PARAMETER_DECISIONS.md#plot-size-batch-2026-11-26).

## Saving and reading results

Nothing is saved automatically. Save each result explicitly according to its type, and read it back with the matching reader:

| Result | Save | Read back |
| --- | --- | --- |
| `sctidy_object` (including results of any number of completed steps; `layers`, `obsm`, `uns` and the `uns['sctidy']` registry are kept) | `obj.write_h5ad(path)` | `st.read_sc_object(path)` |
| `sctidy_dict` of `sctidy_object`/AnnData values (e.g. `load_samples` output) | `d.write_h5ad(directory)` | `st.read_h5ad_dict(directory)` |
| Table (`DataFrame`, `sctidy_plot_table`) | pandas method, e.g. `table.to_csv(path)` | `pd.read_csv(path)` |
| Plot (plotnine `ggplot` or composition) | `p.save(path, width=, height=, dpi=)` or the `save=` argument (`show=False` to skip display) | — |
| Reference bundle | `st.write_reference(directory)` | `st.read_reference(directory)` |
| Other intermediate objects (models, nested dicts, lists, several results together) | `st.save_session(obj, path)` | `st.load_session(path)` |

`read_sc_object` reads a saved `sctidy_object` with its registry and analysis results restored, so a multi-step result (for example after `run_velocity`) is read with the same function as an input file. `write_h5ad` writes the wrapped AnnData with its checks and conversions; `update_h5ad` rewrites only changed metadata/`obsm` of an existing file. Session files are for the same environment and your own files only; h5ad files are for data that must last. Function examples in [FUNCTIONS.md](FUNCTIONS.md) show the call itself and do not repeat these save/read steps.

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

### single_cell

```python
set_embedding(data, embedding, *, key='X_umap', columns=None, overwrite=False, inplace=False)
```

## Default discrete palette

Across plotting functions, automatically assigned discrete/group colours default to `hue` (`scales::hue_pal()`, changeable with `set_default_palette`). Continuous colour maps (including viridis) and semantic/special-purpose colours (outlier, up/down/NS, clipped, frozen/NS and grey backgrounds) are unchanged. Explicit user-provided colours remain effective.

By default plots and the standalone `sctidy_palette`/`get_colors` helpers all use `'hue'`. `set_default_palette('topic_regulatory')` restores the article palette: for up to 15 groups the first `n` anchors in order, and for more groups `n` equally spaced colours by linear interpolation of sRGB channels across all 15 anchors. To pin colours independently of the global default, supply `sctidy_palette(n, 'hue')`, `sctidy_palette(n, 'topic_regulatory')` or `sctidy_palette(n, 'Dark 3')` in category order where a colour sequence is accepted.

