# Changelog

## 0.11.0

### Added

- `set_default_palette(name='hue', *, reverse=False)`, `get_default_palette()`,
  `reset_default_palette()` and `palette_context(name, *, reverse=False)`
  (`sctidy.plotting.palettes`, top-level export): one entry point for the default discrete
  categorical palette of every included plotting function. The value lives in a
  `contextvars.ContextVar`, so it is local to the current thread and asyncio task; an unknown
  name raises `ValueError` and a non-bool `reverse` raises `TypeError` immediately. Default
  colour resolution now goes through `resolve_categorical_palette(n, palette=None)` /
  `category_colors(levels, palette=None)`: `palette=None` uses the global default, an explicit
  `color_values`/`palette`/`cols` argument still wins, and level ordering (categorical order,
  factor/character order, first appearance) is untouched, so one level set keeps one
  level -> colour mapping across plots. Included: `plot_umap` and `sctidy_object.plot_umap`,
  `plot_embedding`, `plot_composition`, the bulk/SC expression violins,
  `plot_cell_type_percentage`, all discrete `plot_spatial` panels, `plot_clustree`,
  `plot_clustree_overlay`, `plot_qc_overview` batch colours, `plot_annotated_heatmap`
  categorical annotation bars, the PySCENIC diagnostics/AUC-by-group plots, the monocle2/3
  trajectory plots and the RNA-velocity categorical colour columns. Excluded: continuous
  gradients and ramps (feature/expression viridis, numeric annotation bars, expression,
  pseudotime, time and density scales), semantic fixed colours (signature early/late weights,
  regulon positive/negative and `coolwarm` diverging scales, significance/status colours, the
  `topic_regulatory` article palette of `plot_topic_regulatory_map`) and the raw helpers
  `sctidy_palette`, `preview_palette` and `get_colors`, which keep their `'hue'` default.

- Minimal external inputs across the public API: `source=None` resolves from the source
  registry in counts functions (`layer:counts`, else `X`, else the only counts source; the
  object default from `set_default_source` chooses among several) and log1p functions (the
  only registered log1p source), covering `get_expression`, `feature_cv`, `summarize_expression`,
  both `summarize_*_state_expression` functions, `run_pca`, `predict_cell_labels`,
  `run_scanpy_label_transfer`, `find_transfer_anchors`, `run_seurat_label_transfer`,
  `fit_monocle3_models` (count families), `trajectory_sample_statistics` and
  `prepare_velocity_input`; `run_diffusion_map`, `run_pls` and `plot_annotated_heatmap` use
  `layers['scaled']` only and raise when it is absent (`resolve_scaled_source`).
  `sample_column=None` uses `uns['sctidy']['defaults']['sample']`, else the only recognised
  sample column (`sample_id`, `sample`, `orig.ident`, `orig_ident`), and raises when there is
  none or several (`resolve_sample_column`); the two `summarize_*_state_expression` functions
  keep sample counts unknown with the `sample_labels_unknown` diagnostic instead of raising;
  `sctidy_object.set_default_sample(column, *, inplace=False)` records the default.
  `groupby=None`/`cell_type_column=None` use the active identity (`resolve_groupby`);
  `run_pseudobulk_de` and `run_pseudobulk_design_de` fall back to `group` when no active
  identity is recorded (`resolve_pseudobulk_groupby`); `generate_sample_object` resolves the
  sample column; `prepare_pyscenic_auc_by_group` accepts `AnnData`/`sctidy_object` metadata
  with `cell_type_column=None` (`regulon_names` is required); `run_rctd`/`run_rctd_list`
  resolve `cell_type_column` from the reference identity.

- `read_sc_object` on `.h5ad` registers an unregistered integer `layers['counts']` as
  `layer:counts` (kind `counts`, default source when unset; existing registrations and
  defaults are kept; non-integer counts warn and are not registered) and records a unique
  recognised sample column as `uns['sctidy']['defaults']['sample']`.

### Changed

- The global default categorical palette is now `'hue'` (`scales::hue_pal()`): the default of
  `set_default_palette()`, `get_default_palette()`, `reset_default_palette()` and the
  `contextvars.ContextVar` start from `'hue'`, matching `sctidy_palette` and `get_colors`.
  Discrete plots without an explicit `color_values`/`palette` now draw hue colours until
  `set_default_palette` is called; `set_default_palette('topic_regulatory')` still selects the
  unchanged 15-anchor article palette. `topic_regulatory` keeps its colours and gains the
  alias `'topic'`.

- `sctidy_palette`, `preview_palette`, `set_default_palette`, `palette_context` and `palettes()`
  accept fixed-size journal/scientific-tool/design styles: `'npg'` (alias `'nature'`), `'nrc'`,
  `'aaas'` (alias `'science'`), `'cell'` (ScTidy-defined Cell Press-inspired set, not an official
  colour table), `'lancet'`, `'nejm'`, `'jama'`, `'bmj'`, `'jco'`, `'d3'`, `'ucscgb'`, `'igv'`,
  `'cosmic'`, `'uchicago'` and `'material'` (Material Design 500 hues), or the `'style:'` prefix.
  They raise `ValueError` above their colour count like RColorBrewer/`tab*`.

- `source`, `sample_column`, `groupby` and `cell_type_column` default to `None` (resolved
  from the registry, metadata or active identity) where they used to be required keyword
  arguments; explicit values keep their previous behaviour. `prepare_velocity_input` still
  requires explicit `spliced_source` and `unspliced_source` (`None` raises because the
  registry has no spliced/unspliced kind). Resolving `source=None` on an object without a
  registered source now raises `ValueError` rather than `TypeError` for a missing argument.

- `plot_reference_similarity`, `plot_annotated_heatmap`, `plot_subcluster_similarity` and
  `plot_maturity_heatmap` are now implemented with plotnine and return a `ggplot` object that
  accepts a caller-appended `+ theme(...)` (for example `theme(figure_size=(10, 10))`) and
  displays once in a notebook. The similarity/annotation heatmaps share a new internal
  builder (`sctidy/plotting/_similarity_heatmap.py`). `plot_annotated_heatmap(save=...)` and
  the other `save=` arguments create missing parent directories and raise `ValueError` when
  the file cannot be written. Drawn content (tiles, labels, annotation bars, dendrograms,
  panels and ordering) is unchanged; continuous fills are quantised through mizani's
  `scale_fill_cmap` palette (256 levels), which differs from the previous continuous
  matplotlib colour mapping by less than 0.02 in RGBA.

- `plot_embedding`, `plot_feature`, `plot_topic_regulatory_map` and
  `plot_reference_workflow_flowchart` are now implemented with plotnine and return a `ggplot`
  object that accepts a caller-appended `+ theme(...)` (for example `theme(figure_size=(10, 10))`)
  and displays once in a notebook. `plot_topic_regulatory_map` returns one faceted ggplot
  (rows TAP, TRS and, with `show_legend`, the topic legend; one column per state);
  `plot_reference_workflow_flowchart` returns one ggplot whose default `figure_size` is
  `(16, 10)`. Curved arrows, T-bars, rounded boxes, wrapped box text and nested legend boxes
  have no plotnine geom, so private geoms/layers (`sctidy/plotting/_patch_geoms.py`) draw them
  with Matplotlib inside the ggplot pipeline, and the flowchart re-wraps text to the final
  `figure_size` so `+ theme(figure_size=...)` still applies. `plot_embedding`/`plot_feature`
  keep the `ax=` argument as a Matplotlib exception that draws the same points on the given
  `Axes` and returns it; otherwise they return the ggplot. `show=False`/`save=`/`dpi=` and
  missing-parent-directory creation through `save=` are unchanged; drawn content is unchanged.

- `plot_cellphonedb_interactions` is now implemented with plotnine and returns a `ggplot` that
  accepts `+ theme(...)` and displays once in a notebook; code that used the returned `Axes`
  (for example `.figure`) should pass its own `ax=`, which is still drawn with Matplotlib and
  returned. Ranking, bar order, labels, default size and parameters are unchanged. Without `ax`,
  `save=` now writes the exact `figsize` instead of cropping to the drawn content.

- `plot_cellrank_result` is now implemented with plotnine. It still returns a dict with
  `terminal_states` and `fate_probabilities`, but each entry is a plotnine composition instead
  of a Matplotlib `Figure` (use `result['terminal_states'] + theme(figure_size=(w, h))` instead
  of `set_size_inches`, and `& theme(...)` for other theme elements). A notebook displays the
  dict once as one combined figure, or only the entry a cell ends with. Points, per-panel colour
  limits, default size and parameters are unchanged; `save=` writes the exact `figsize` instead
  of cropping to the drawn content.

- `plot_rna_velocity` and `plot_velocity_result` are now implemented with plotnine. Their
  velocity drawings are still produced off-screen by scVelo/scanpy and then redrawn as
  plotnine layers, so streams, grids, embedding arrows, text labels, colour limits, point sizes
  and alpha match the previous figures. `plot_rna_velocity` returns one `ggplot` for a single
  colour name or a dict colour -> `ggplot` for a list/tuple (use `+ theme(figure_size=(w, h))`
  instead of `set_size_inches`); `plot_velocity_result` returns a dict with `embedding` (a
  plotnine composition of one panel per metric, 10×8 inches) and `stream` (ggplot, 8×8 inches),
  and a notebook displays the dict once as one combined figure. `save=` writes the exact
  `figsize` instead of cropping to the drawn content; default sizes and parameters are
  unchanged.

### Fixed

- Plotnine plots drawn with the default `show=True` in a notebook now apply a
  caller-appended `+ theme(...)` (for example `theme(figure_size=(10, 10))`) and still
  display once: the display is deferred until the cell value is known, so the theme
  appended to the returned `ggplot` (or to a copy of it) is part of the drawn figure.
  This covers every plotnine plotting function, including `plot_umap` and
  `plot_composition`.

## 0.10.0

### Added

- `estimate_reference_similarity` result gains `cons_summary` (per query cell type sample
  consistency counts and worst pooled top-1 rank/score) and `sample_profile` (sample x cell
  type pseudobulk profile); with `support`, `reference_support` keeps the support row order and
  `plot_reference_similarity` uses it as the default column order for result dicts.
- `estimate_maturity(..., markers=None, mapping_reason=None, similarity=None, support=None,
  lodo=None, sensitivity_exclude=None)` appends `mapping` (query-to-reference mapping table),
  `markers` (marker gene evidence) and `sensitivity` (the `sample_clock_sensitivity` result
  for `sensitivity_exclude`) to the returned dict after `summary`.
- `plot_subcluster_similarity(result, *, celltypes=None, reference_types=None, ncol=None, ...)`
  (`sctidy.workflows.subcluster_annotation`, top-level export): multi-panel heatmap of
  subcluster-by-reference similarity from the `sctidy_dict` returned by
  `annotate_celltype_subclusters` (each object's
  `uns['sctidy']['subcluster_annotation']` record), one panel per cell type, related
  reference columns only, shared symmetric colour scale and highlighted row maximum;
  returns one Figure and writes nothing unless `save` is given.
- `annotate_celltype_subclusters(data, *, groupby=None, celltypes=None, invert=False, reference, support, ...)`
  (`sctidy.workflows.subcluster_annotation`, top-level export and `sctidy_object` method):
  runs `annotate_subclusters_by_similarity` for each selected cell type and returns a
  `sctidy_dict` `{celltype: sctidy_object}` followed by the aggregate tables `summary`,
  `annotations`, `resolution_summary`, `resolution_ari` and `cell_states`; each object holds
  that cell type's cells, the three `<ct>_state*` obs columns and its own
  `uns['sctidy']['subcluster_annotation']` record. `celltypes=None` selects every label and
  `invert=True` the complement; `inplace` is removed and a selected cell type label equal to
  one of the five aggregate keys raises `ValueError`. `plot_subcluster_similarity` accepts
  the full result (aggregate table entries are ignored).
  `annotate_subclusters_by_similarity` now records `similarity` and `similarities` in
  `uns['sctidy']['subcluster_annotation']`.
- `estimate_maturity(..., celltypes=None, min_reference_cells=None, ...)` and
  `sample_clock_sensitivity(..., min_reference_cells=None, ...)`: `celltypes` keeps only the
  given query cell types (`cell_type_column` labels, both levels); `min_reference_cells`
  sets the reference unit threshold independently of the query `min_cells` (`None` uses
  `min_cells`). At `level='both'` the whole-sample clock (`sample_level`) and the
  `sensitivity` refit now use the cells retained at the cell-type level (cells of units
  dropped by `min_cells` were previously kept in the whole-sample units).
- `estimate_reference_similarity(..., support=None, sensitivity_sizes=None)`: optional
  `support` appends the `annotate_by_similarity` `annotation` table and
  `sensitivity_sizes` appends the `similarity_gene_set_sensitivity` `sensitivity` table
  to the returned dict; `plot_reference_similarity` also accepts that result dict.
- `sample_clock_sensitivity(data, *, reference, cell_type_map, exclude=(), ...)`
  (`sctidy.stats.maturity`, top-level export and `sctidy_object` method): refits the
  whole-sample maturity clock (`level='sample'`) without one or more query cell types,
  returning the `estimate_maturity` dict of the kept-cell subset plus `warnings` and an
  optional `baseline` `comparison` table (`delta_age`, descending age ranks). No file is
  written.
- `estimate_maturity(..., condition=None, ...)` and result `summary`: `condition` adds a
  sample-level experimental label column (`None` uses the sample ids, a mapping or
  `pandas.Series` maps samples, or an obs column name unique within each sample) to
  `estimates` and `sample_level['estimates']` without changing the clocks, and the
  returned dict gains `summary` (`by_cell_type`, `overall`, `by_condition`,
  `by_condition_overall`; all `None` without a reference).
- `harmonize_author_labels(data, *, dataset_column='dataset', label_column='author_label',
  parent_column=None, source=None, min_cells=20, max_cells_per_label=500, random_seed=0,
  features=None, min_auroc=0.8, min_purity=0.8, max_dense_bytes=4294967296)`
  (`sctidy.annotation.label_harmonization`, top-level export and `sctidy_object` method):
  proposes unified cross-dataset level-3 states for author labels. Each `(dataset, label)`
  pair is filtered by `min_cells` and optional dominant-parent purity, compared only within
  its parent group with asymmetric MetaNeighbor (`symmetric_output=False`), scored by the
  minimum of the two available directions (a dataset with a single eligible label is masked
  to NaN), and merged by deterministic complete-linkage clustering into `state_1`, `state_2`,
  ...; returns a dict (`mapping`, `clusters`, `matches`, `auroc`, `state_map`, `parameters`)
  whose `state_map` feeds `build_state_reference`. No file is written.
- `build_state_reference(data, *, state_map, dataset_column='dataset', donor_column='donor',
  label_column='author_label', compartment=None, age_column=None, source=None, min_cells=20,
  validate=True, n_top_genes=2000, exclude_technical_genes=True, min_datasets_validated=3,
  min_units_validated=6, min_datasets_exploratory=2, min_units_exploratory=2,
  lodo_high_donor=1.0, lodo_high_dataset=1.0, lodo_medium_donor=0.75,
  lodo_medium_dataset=0.5)` (`sctidy.annotation.state_reference`, top-level export and
  `sctidy_object` method): builds a level-3 state pseudobulk reference by summing cells into
  one count row per (dataset, donor, state) unit from a `{(dataset, author_label): state}` map,
  grades each state (`validated` / `exploratory` / `insufficient`) and, with `validate=True`,
  scores every unit against the remaining units leaving out donors and then datasets
  (`lodo_confidence`). Returns a dict (`reference`, `support`, `lodo`, `excluded`,
  `parameters`); no file is written and the input is unchanged.
- `annotate_subclusters_by_similarity(data, *, groupby=None, groups, reference, support, ...,
  default_resolution='stability', ..., state_column=None, subcluster_column=None,
  score_column=None, inplace=False)` (`sctidy.workflows.subcluster_annotation`, top-level export
  and `sctidy_object` method): level-3 state annotation of a target cell type from subcluster
  similarity. The selected cells are reclustered with `rerun_subclustering`, every resolution
  column is scored with `estimate_reference_similarity` and called with
  `annotate_by_similarity`, and the default resolution result is written back to the full
  object as `<target>_state`, `<target>_state_subcluster` and `<target>_state_score` obs columns
  plus `uns['sctidy']['subcluster_annotation']` (selected resolution, resolution summary,
  pairwise ARI matrix, per-resolution annotation tables, parameters, reference states). No file
  is written.
- `default_resolution='stability'` on `find_subclusters` (new parameter, default `None`) and
  `rerun_subclustering`: selects the stability-centre column (highest median pairwise adjusted
  Rand index among the resolution columns; ties go to the later column), sets it as the active
  identity and records the choice in `uns['sctidy']['subcluster']['resolution_selection']`.
- `plot_maturity_by_condition(result, *, condition=None, ncol=3)`
  (`sctidy.stats.maturity_plotting`, top-level export): estimated ages coloured by experimental
  condition in one facet per cell type with a mean bar per cell type x condition group.
- `plot_reference_workflow_flowchart(*, panels=None, figsize=(16.0, 10.0), font_size=9.4,
  title_font_size=10.4, footer=None, show=True, save=None, dpi=300)`
  (`sctidy.plotting.flowchart`, top-level export): generic method-level four-panel flowchart
  (reference harmonisation and timepoints, annotation level 1 -> 2 -> 3, maturity estimation,
  reference similarity) in a two-column layout; custom panels and footer are accepted.
- `plot_maturity_heatmap(result, *, cell_type_order=None, sample_order=None, annotate=True,
  show_calibration=True, title=None, axis_labels=True, figsize=None, show=True, save=None,
  dpi=300)` (`sctidy.stats.maturity_plotting`, top-level export) draws the `estimate_maturity`
  age estimates as a sample x cell type heatmap with calibrated intervals and cell counts per
  tile, the whole-sample row and the reference-clock note column when present; display only,
  writes a file only when `save` is given.
- `estimate_reference_similarity(data, reference, *, sample_column=None, cell_type_column=None,
  source=None, reference_source=None, reference_cell_type_column='cell_type',
  reference_dataset_column='dataset', reference_n_cells_column='n_cells',
  min_reference_cells=20, min_query_cells=20, n_top_genes=2000,
  exclude_technical_genes=True, query_order=None, n_top_matches=5)`
  (`sctidy.annotation.reference_similarity`, top-level export and `sctidy_object` method) scores
  query sample x cell type pseudobulks against a reference pseudobulk with Spearman similarity
  and returns a named dict (`similarity`, `sample_similarity`, `top_matches`,
  `sample_consistency`, `reference_support`, `genes`, profiles and `parameters`); no file is
  written.
- `annotate_by_similarity(result, support, *, dataset_column=None,
  lodo_column='lodo_confidence', tier_column='support_tier', compartment_column='compartment',
  strong_margin=0.02, moderate_margin=0.01, min_datasets=5, min_agree=0.5)`
  (`sctidy.annotation.reference_similarity`, top-level export) turns the similarity dict into one
  annotation row per query cell type with `strong`/`moderate`/`weak` call confidence; optional
  `lodo_confidence`/`support_tier` columns refine the call and `support_tier='exploratory'` is
  never `strong`.
- `similarity_gene_set_sensitivity(result, *, sizes=(1000, 2000, 4000), default_size=None,
  exclude_technical_genes=None)` (`sctidy.annotation.reference_similarity`, top-level export)
  recomputes the top-1 call at each of `sizes` similarity gene-set sizes and returns a long table
  with `same_top1_as_default` and `top1_stable_across_sizes`; no file is written.

## 0.9.0

### Added

- `sctidy.plotting.palettes`: R-compatible colour palettes returning a Python list of `n`
  `#RRGGBB` colours. `hue_pal(n, c=100, l=65, h=(15, 375), h_start=0, direction=1)` reproduces
  `scales::hue_pal()(n)`; `sctidy_palette(n, palette='hue', rev=False, **kwargs)` covers the hue
  palette, the viridisLite family (`viridis`, `plasma`, `magma`, `inferno`, `cividis`, `rocket`,
  `mako`, `turbo`), all RColorBrewer palettes, all `grDevices::hcl.pals()` palettes and matplotlib
  `tab10`/`tab20`/`tab20b`/`tab20c`, with `viridis:`/`brewer:`/`hcl:` prefixes to disambiguate
  shadowed names; `palettes()` lists every accepted name. Colours are checked against R in
  `tests/plotting/test_palettes_r_oracle.py`.
- `preview_palette` displays HTML swatches in notebooks and ANSI true-colour blocks in
  terminals, with plain hex codes when `NO_COLOR` is non-empty.
- `sctidy.resources`: manifest-driven resource layer (`fetch_resource`, `resolve_resource`,
  `list_resources`, `resource_status`, `verify_resource`, `prune_cache` and `python -m
  sctidy.resources`). Bundled gene aliases and the GO 3.24 annotation snapshot are verified
  offline; NicheNet priors download on demand with checksum verification into a unified cache
  (`$SCTIDY_CACHE_DIR`, default `~/.cache/sctidy`); license-gated databases are never fetched
  automatically. `download_nichenet_prior` and the GO annotation search path now use the
  resource layer, and the GO snapshot ships in the package data directory.
- `estimate_maturity(..., level='cell_type'|'sample'|'both')`: `'sample'` fits one whole-sample
  clock (all cell types summed per query sample and reference donor), `'both'` returns the
  cell-type result plus `sample_level` (the whole-sample `estimates`, `signatures`,
  `calibration` and `validation`; the `query` object also gets `<key>_sample_*` obs columns).
  The whole-sample age reflects cell composition as well as cell-type maturity and must be read
  beside the cell-type ages; `sample_level` is a fitted clock, not an average of cell-type ages.
- `build_maturity_reference(reference, *, donor_column, age_column=None, donor_ages=None,
  cell_type_column=None, dataset_column=None, cell_type_map=None, min_cells=20, min_donors=3,
  species=None, level='cell_type', age_unit='days', source=None)`
  (`sctidy.stats.maturity_reference`, top-level export and `sctidy_object` method) builds the
  per-(dataset, donor, cell type) pseudobulk count reference (or per-donor units at
  `level='sample'`) with donor ages; `estimate_maturity(reference=...)` accepts it directly and
  uses its `obs['n_cells']` for `min_cells`.
- `plot_maturity(kind='samples')` draws one row per sample with the cell-type ages and the
  whole-sample clock and interval.
- `plot_reference_similarity(similarity, *, query_order=None, reference_order=None,
  highlight_best=True, annotate=True, title=None, axis_labels=True, legend_position='right',
  figsize=None, show=True, save=None, dpi=300)` (`sctidy.annotation.reference_similarity`,
  top-level export) draws a supplied query x reference similarity table as an annotated
  heatmap; it computes nothing.

### Changed

- Default discrete palette of the plotting functions: automatically assigned group colours
  (clusters, states, cell types, samples, batches and facet groups) now follow
  `sctidy_palette(n, 'topic_regulatory')` in place of the previous R hue, `hcl.colors` and
  `tab20` defaults, through `get_colors` as well. Continuous colour maps and semantic colours are
  unchanged, and explicit colour arguments keep precedence. Plots that do not pass colours
  explicitly can differ in colour from earlier releases.

## 0.8.0

Object records replace repeated arguments: the species, the active identity, the default
reduction, neighbour graph and pseudotime column are stored on the object and read when a
parameter is left `None`, and `prepare_umap`/`plot_umap` resolve a numeric `obs` feature when
`source=None`. The species is recorded once on the object and read by every species-dependent
function. Breaking: there is no default species any more; objects whose species is not recorded
and cannot be read from Ensembl gene IDs raise until `set_species` is called. Several other
breaking default changes are listed under Changed; explicit arguments give the same results as
before.

### Added

- `set_species(data, 'human'|'mouse')` and `get_species(data)` (functions in
  `sctidy.workflows.samples_workflow`, `sctidy_object` and `sctidy_dict` methods) record and read
  `uns['sctidy']['species']`. Subsetting and saving keep it; `run_samples_integration` carries it
  to the merged object (samples must agree).
- `load_samples(species=None)` records the species on every sample, from `species=` or the
  Ensembl gene IDs (`ENSG` human, `ENSMUSG` mouse), and raises when neither gives it.
  `read_sc_object(species=None)` records it when known, and `split_by_ident` on every sample it
  returns.
- `CC_GENES_2019_MOUSE`: `cc.genes.updated.2019` mapped through MGI one-to-one mouse–human
  orthologs (43 S, 54 G2/M genes), with source date and SHA-256 in
  `CC_GENES_2019_MOUSE_SOURCE`; `score_cell_cycle` and `run_samples_integration(run_cell_cycle=True)`
  use it for mouse objects.
- `methods_text` states the recorded species.
- `set_idents(data, column, *, levels=None, ordered=None, inplace=False)` and `get_idents(data)`
  (functions in `sctidy.workflows.samples_workflow`) record and read the active identity
  `uns['sctidy']['defaults']['idents']` on AnnData or `sctidy_object`; the
  `sctidy_object.set_idents` method forwards to the function, and `sctidy_object.get_idents` is
  new.

### Changed

- Artifact parameters read object records when left `None` (`core/_artifacts.py`). Breaking:
  the defaults below were required before.
  - `build_neighbors(reduction=None)` reads the default reduction
    `uns['sctidy']['defaults']['reduction']`, recorded by `run_pca` (only when no reduction or
    `'pca'` is recorded) and by `run_harmony`, `run_fastmnn`, `run_seurat_integration` and
    `run_samples_integration` (their integrated embedding). `validate(strict=True)` accepts it.
  - `neighbors_key=None` in `run_scanpy_umap`, `run_paga`, `run_dpt` and `build_milo_nhoods`
    takes the one graph built by `build_neighbors(route='scanpy')` and raises when there is none
    or several.
  - `pseudotime_column=None` in `select_pseudotime_composition_bins`,
    `compare_pseudotime_composition_bin_sensitivity`, `apply_pseudotime_composition_bins` and
    `trajectory_sample_statistics` (object input; DataFrame input still needs it) reads
    `uns['sctidy']['defaults']['pseudotime']`, recorded by `run_dpt`, `run_slingshot`,
    `order_monocle3_cells` / `run_monocle3_trajectory` and `add_monocle2_trajectory_to_anndata`.
  - The records follow the data: `split_by_sample` / `split_by_ident`, the obs verbs and
    `rerun_subclustering` drop a record whose target is gone; `rename` moves the pseudotime record.
  - `run_slingshot` and `find_sm_nn` keep `reduction` required; see
    `docs/API_PARAMETER_DECISIONS.md`.
- `plot_embedding` and `plot_feature` default to `reduction='umap'`.
- Spatial objects record their library column: the spatial readers write
  `uns['sctidy']['spatial']['library_column'] = 'library_id'`, kept by subsetting, saving and
  `run_samples_integration` (when every sample records it) and dropped by `split_by_sample` /
  `split_by_ident` when the column is not kept. `library_column` now defaults to `None`, which
  reads this record, in `build_spatial_neighbors`, `spatial_autocorrelation`,
  `summarize_spatial_neighborhoods`, `spatial_neighborhood_enrichment`,
  `find_spatially_variable_features`, `run_rctd` and `run_rctd_list` (per slice); it raises when
  nothing is recorded (single-cell objects). The SCT kernels, `build_niche_assay` and
  `prepare_spatial` keep their meaning of `None`.
- `annotation_column` of `summarize_spatial_neighborhoods` and `spatial_neighborhood_enrichment`
  defaults to `None`, the active identity.
- `plot_expression_violin` draws a bulk object (`read_sc_object(platform='bulk')`,
  `create_sc_object(data_type='bulk')`, `aggregate_pseudobulk`) as a sample-level bulk violin
  (before, it was drawn as cells); `source` and `log_transform` follow its `value_type`
  (`protein` needs an explicit `log_transform`). Breaking: `groupby` defaults to `None` (the
  active identity for cells; required for bulk objects and tables, no `'groups_'` default), and
  `gene_column`, `sample_column` and `log_transform` default to `None` (unchanged results for
  tables). `prepare_sc_violin`, `compare_sc_violin_groups` and `plot_sc_violin` reject bulk
  objects.
- `run_bulk_limma`, `run_bulk_limma_expression`, `run_bulk_limma_design` and `run_bulk_deseq2`
  record the species of a bulk object input in `attrs['species']` of their tables, which
  `run_overrepresentation_analysis` reads.
- Spatial functions pick their expression source and coordinates when not given. `source=None`
  uses the source registry like the other scTidy functions: raw counts (`layer:counts`, else
  `X`) for `run_rctd` / `run_rctd_list` (`reference_source`, `spatial_source`, resolved per
  slice) and the `sctransform_*` kernels of `sctidy.spatial.sct`; the registered log1p layer
  (`layer:lognorm` after `normalize_log1p`) for `spatial_autocorrelation`,
  `find_spatially_variable_features`, `build_banksy_matrix` and gene features of
  `prepare_spatial` / `plot_spatial` (before, these raised without a source). Moran I and the
  mark variogram do not change under per-feature shifting and scaling, so log1p values give
  the same results as Seurat's default `scale.data` without clipping. `coordinate_key` defaults
  to `'spatial'` (where the spatial readers store coordinates) in `build_spatial_neighbors`,
  `find_spatially_variable_features`, `build_banksy_matrix`, `build_niche_assay`, `run_rctd`
  and `run_rctd_list`, and `prepare_spatial` uses `obsm['spatial']` when neither
  `coordinate_key` nor `coordinate_columns` is given. Calls with explicit arguments give the
  same results as before.
- Functions taking an object (`add_qc_metrics`, `annotate_sc_features`, `split_by_ident`,
  `remove_ambient_rna`, `score_cell_cycle`, `convert_gene_ids_to_symbol`, `update_gene_symbols`,
  CellChat, CellPhoneDB, NicheNet, ...) default to `species=None`: explicit value, else the
  record, else the Ensembl IDs, else an error. Before, they silently used human and only warned
  on mouse-like names. An explicit species that contradicts the record or the Ensembl IDs raises.
- Functions given IDs or a file require `species`: `convert_gene_ids`, `map_gene_ids`,
  `sex_genes`, `annotate_pyscenic_regulons_go_kegg`, `import_cellchat_db`,
  `download_nichenet_prior`, `load_nichenet_prior`.
- `run_samples_integration` and `rerun_subclustering`: `mitochondrial_pattern` is removed
  (`TypeError` naming `set_species`); `pct_mt` uses `^MT-` or `^mt-` by species.
  `exclude_sex_genes` takes only `True`/`False`.
- `filter_qc` and the QC functions computing a missing `pct_mt` use the species' pattern.
- `filter_qc`, `filter_qc_mad`, `flag_sc_qc`, `preview_qc`, `plot_qc_metrics` and
  `plot_qc_overview` (and their `sctidy_object` methods) default to `batch_column='sample_id'`,
  as `preview_qc_mad` and `run_qc_report` already did, so a default call applies the per-sample
  bounds the previews show. Before, they pooled all cells into one batch; `batch_column=None`
  still does. A missing column raises: "the obs column 'sample_id' is missing; pass
  batch_column=None for one batch or the obs column that labels samples". `run_qc_list` keeps
  `None` (it filters each sample separately).
- `run_infercnv` and `score_ithgex` default to `source=None`, the registered log1p source
  (`layer:lognorm` after `normalize_log1p`); before, they read `X`.
- `remove_doublets_scdblfinder` (function and `sctidy_dict` method): `source=None` takes the
  registered raw counts of each object (before, `'layer:counts'`), and `library_column` is
  required, as in `run_scrublet` and `run_scdblfinder` (before, `'sample_id'`). Pass
  `library_column='sample_id'` for `load_samples` output with one library per sample.
- `infer_cellchat_native`: `source=None` (default) uses the source recorded in the selection;
  an explicit source that differs still raises.
- `aggregate_pseudobulk`, `run_pseudobulk_de` and `run_pseudobulk_design_de` default to
  `source=None`, the registered raw-counts source; `aggregate_pseudobulk` registers its output
  `X` as counts, so the DE functions find it. `run_trajectory_de` defaults to
  `counts_source=None` (registered counts) and `data_source=None` (registered log1p source).
  Explicit sources give the same results as before.
- Grouping parameters default to the active identity (`set_idents`; set by `find_clusters`
  and `run_samples_clustering`). `groupby=None` (or `cell_type_column=None`) is the new default
  of the marker functions (`find_all_markers`, `find_conserved_markers`, `score_markers`,
  `summarize_marker_consistency`, `find_all_cluster_markers`), `find_subclusters`,
  `rerun_subclustering`, CellChat (`select_cellchat_resource`, `infer_cellchat_communication`),
  `run_cellphonedb_statistical`, NicheNet (`get_expressed_genes`, `run_nichenet`,
  `generate_info_tables`), `map_annotations`, `annotate_cells_manual`, `summarize_celltype_qc`,
  `prepare_dotplot`, `prepare_sc_violin`, `summarize_expression`, `build_niche_assay`,
  `annotate_milo_nhoods`, `summarize_composition`, `aggregate_pseudobulk`,
  `run_sample_differential_abundance`, `summarize_celltype_state_expression`, the trajectory
  inputs (`downsample_cells`, `build_trajectory_input`, `prepare_trajectory_input`), `run_paga`,
  `run_slingshot`, `prepare_pyscenic_auc` and the `sctidy_object` methods of the same name
  (and `plot_dotplot` / `plot_sc_violin`). Without a recorded identity they raise and name the
  parameter. `run_monocle2_trajectory` and `run_monocle3_trajectory` change
  `cell_type_column='celltype'` to `None`: pass `cell_type_column='celltype'` for the old
  behaviour. `infer_cellchat_native(groupby=None)` uses the selection's groupby. Explicit
  columns give the same results as before.
- The free `find_clusters` makes its last column the active identity, as the
  `sctidy_object.find_clusters` method already did.
- Marker and DE tables computed from an object with a recorded species carry it in
  `attrs['species']` (`find_all_markers`, `find_conserved_markers`, `score_markers`,
  `summarize_marker_consistency`, `find_all_cluster_markers`, `run_pseudobulk_de`,
  `run_pseudobulk_design_de`, `run_trajectory_de`); `aggregate_pseudobulk` copies the species
  to the pseudobulk object. `run_overrepresentation_analysis` and `add_enrichment_gene_symbols`
  default to `species=None`, read from the table's `attrs['species']` (the ORA result records
  it too); they raise when it is absent, and an explicit species that contradicts it raises.
  `convert_gene_ids_to_symbol` reads it from a DataFrame input as well.
- More expression sources default to `None` and use the source registry. The registered log1p
  source: `get_expressed_genes`, `generate_info_tables`, `select_cellchat_resource`,
  `run_singler(reference_source=None)` (resolved on the reference), `fit_reference_mapping`,
  `map_query_labels`, `evaluate_reference_mapping`, `sketch_data`, `sketch_data_by_group`,
  `quick_cor_test`, `project_cell_embeddings` (`query_source`, `reference_source`) and
  `prepare_sample_object`. The registered raw counts: `build_trajectory_input`,
  `prepare_trajectory_input`, `run_monocle2_trajectory`, `preprocess_monocle3_cds`,
  `run_monocle3_trajectory`, `run_monocle3_graph_test` (`expression_transform='identity'`
  still needs an explicit source), `aggregate_monocle3_gene_expression` and the called-cell
  ambient functions `estimate_ambient_contamination`, `auto_estimate_ambient_contamination` and
  `correct_ambient_counts`. Before, these raised without a source; explicit sources give the
  same results as before.
- `fit_reference_mapping`, `map_query_labels` and `evaluate_reference_mapping` default to
  `expression_scale=None`, read from the registered kind of the source (`'log_normalized'` for
  a log1p source); a counts or unregistered source raises and asks for the value.
- `prepare_umap` and `plot_umap` (and their `sctidy_object` methods) detect the source of a
  feature when `source=None`: a name on the resolved expression source's feature axis is a gene
  (and wins over a same-named numeric `obs` column, with a warning); otherwise a numeric
  non-boolean real `obs` column is read, also when no expression source is registered and the
  name is not in `var_names`/`raw.var_names`. Each feature panel resolves independently; an
  explicit `source` applies to all panels. Without a usable default among several registered
  sources the ambiguity error is kept when the feature is on a candidate axis. Non-real or
  non-numeric `obs` columns, duplicate `obs` columns needed for obs and unknown features raise
  `ValueError`; the resolved source is stored as `'source'` in the prepared result.
- Synonym parameters take one name (no aliases): `memory_budget_mb` (MiB) -> `max_memory_bytes`
  (bytes; defaults `512 * 1024 ** 2`) in EMT scoring, pySCENIC, CellChat, CellPhoneDB,
  `compare_score_conditions`, `run_mfuzz` and `spatial_neighborhood_enrichment`; every memory
  budget overflow raises `MemoryError` (the DDRTree/monocle2 functions raised `ValueError`).
  `variable_feature_count`, `n_variable_features` and `variable_features_n` -> `n_top_genes`;
  `regress_variables` -> `vars_to_regress`; `tolerance` -> `tol` (monocle3 SimplePPT);
  `pseudo_expression` -> `pseudocount` (monocle2); `epochs` -> `n_epochs` (`train_celltypist`);
  `alpha` -> `point_alpha` (`plot_embedding`, `plot_feature`); `on_error='raise'` -> `'error'`;
  `annotate_cells_manual(unmapped='original')` -> `'keep'`. See
  `docs/API_PARAMETER_DECISIONS.md`, "Synonym parameters unified".

### Removed

- The `DEFAULT_SPECIES` human default and the mouse-like warning heuristic.
- `expression_scale` of `find_transfer_anchors` (function and `sctidy_object` method) and
  `run_seurat_label_transfer`: `normalization_method` fixes the input scale (LogNormalize data,
  or raw UMI query counts for SCT), so the argument repeated it; passing it raises `TypeError`.
  The anchor-set provenance still records `expression_scale`.

## 0.7.1

Spatial QC defaults use the Spatial assay's metrics (`nFeature_Spatial`/`nCount_Spatial`; spots
are no longer filtered on `pct_mt` unless selected). `rerun_subclustering` reanalyses the
selected cells with the sample workflow and has new parameters (several old ones are removed;
see Changed). QC plots of long-tailed metrics and the sizing of returned compositions change
display only. RNA QC results are unchanged.

### Changed

- Spatial QC: `run_qc_report`, `filter_qc_mad`, `preview_qc_mad`, `run_qc_list` and
  `sctidy_dict.run_qc_report` now take their defaults from the object's assay (`qc_columns`,
  `directions`, `log_columns`, `scatter_x`, `scatter_y` default to `None`). RNA objects keep R's
  `nFeature_RNA`/`nCount_RNA`/`pct_mt`. Spatial objects use `nFeature_Spatial`/`nCount_Spatial`,
  which are computed from the counts when absent; before, the report computed and filtered
  `nCount_RNA`/`nFeature_RNA`, which spatial QC does not use. Spots are no longer removed on `pct_mt` by
  default (select it in `qc_columns` or `fixed_thresholds` to filter on it); the spatial report
  still shows its distribution. `nCount_RNA` on a Spatial object (or `nCount_Spatial` on RNA)
  raises with the name to use. With explicit `qc_columns`, `directions=None` gives `'both'` for
  count metrics and `'higher'` otherwise, and `log_columns=None` the count metrics. Fixed: `run_qc_report` with
  `fixed_thresholds` on some of the metrics (e.g. only `pct_mt`) no longer fails with
  `missing QC metric column`; the scatter metrics are computed as well. `flag_sc_qc`,
  `filter_qc` and `preview_qc` (functions and methods) use the same defaults: on a Spatial object
  `qc_columns=None` now means `nFeature_Spatial`/`nCount_Spatial` only, so spots are no longer
  flagged or removed on `pct_mt` unless it is listed; RNA objects are unchanged.
- `rerun_subclustering` (function and `sctidy_object` method) reanalyses the selected cells as a
  new object. The child no longer keeps the parent's layers, HVG columns, PCA, Harmony, UMAP,
  graphs or cluster columns (other than `groupby`); it runs `run_samples_integration` and
  `run_samples_clustering` on `X_pca_harmony`, so HVGs, regression, Harmony across
  `batch_column` (multi-batch selections), graph, clusters and UMAP are its own and the HVG,
  clustering and UMAP routes follow `set_workflow`. Results use the standard names (`X_pca`,
  `X_pca_harmony`, `X_umap`, unprefixed label columns such as `seurat_leiden_igraph_res_0_5`)
  and `rerun_umap` works on the child. Before, the child kept the parent's `X_umap`, so plots
  showed the parent's layout, Harmony was off by default and HVGs always used the Scanpy
  dispersion route. Parameters now follow the two workflow functions (`source`, `route`,
  `batch_column`, `variable_feature_count`, `regress_variables`, `dims=30`, `resolutions` or the
  `resolution_*` grid, `cluster_prefix`, `umap_min_dist`, ...); `counts_source`, `n_top_genes`,
  `n_comps`, `output_prefix`, `target_sum`, `scale`, `allow_dense`, `integration_method`,
  `harmony_n_clusters`, `min_dist` and `hvg_route` are removed without alias, and `resolutions`
  is optional. The function moves from `sctidy.clustering.subcluster` to
  `sctidy.workflows.samples_workflow` (`from sctidy.workflows.samples_workflow import
  rerun_subclustering`); the method `sctidy_object.rerun_subclustering` is unchanged.
- QC plots with long-tailed metrics (`run_qc_report`, `plot_qc_overview`, `plot_qc_metrics`):
  a few cells with very high `nCount`/`nFeature` (RNA or Spatial) no longer squeeze the other
  cells into a narrow strip. When values lie beyond Q3 + 3 IQR (and the cutoffs) plus 5%, the
  x axis of that metric ends there; the density still uses all cells, and the x label (overview)
  or caption (density plot) gives the number of cells beyond the axis. Previously only `pct_mt`
  was cut in the overview. `plot_qc_metrics(raw_limits=None)` keeps the full range unless
  `raw_limits='auto'` or explicit `{metric: (min, max)}` is given; `run_qc_report` passes the
  overview ranges. With `batch_column`, the density plot gives every panel its own x axis
  (metric rows x batch columns, one x range per metric); before, all metrics of a batch column
  shared one x axis. Display only: thresholds, flags and filtered cells are unchanged.
- Compositions returned by scTidy plot functions (multi-feature `plot_umap`, `plot_sc_violin`,
  `plot_qc_overview`, ...): `p + theme(figure_size=(w, h))` now sizes every panel; plotnine
  applied the size to the last panel only, so panels were laid out for different sizes (e.g.
  `plot_umap(features=['Wt1', 'Plk1']) + theme(figure_size=(12, 6))` drew one square and one
  rectangular panel). Other theme settings added with `+` still go to the last panel; use `&`
  for all panels.

## 0.7.0

Annotation release: CellTypist, SCT (Azimuth-style) anchor transfer with mapping scores and
UMAP projection, SingleR Wilcoxon markers, hierarchical label consensus and MetaNeighbor.
One default changes: `annotate_cells_manual` keeps the labels of groups absent from `mapping`
(see Changed). Other existing calls give the same results.

### Added

- `mapping_score(anchor_set, ...)` and `map_query(anchor_set, reference=None, ...)`
  (`sctidy.annotation.anchor_transfer`): Seurat 6.0.1 `MappingScore` (per query cell, 0..1) and
  `MapQuery` (anchor-corrected query embedding `ref.pca`, and the query projected onto the
  reference's existing UMAP). Mapping scores and the corrected embedding equal R with exact
  neighbours; the UMAP projection runs umap-learn's transform (not uwot coordinates).
  `run_seurat_label_transfer` gains `mapping_score=False` and `umap_key=None`, writing
  `<prefix>mapping_score`, `obsm['X_ref_pca']` and `obsm['X_ref_umap']` as Azimuth does.
- `consensus_labels(data, columns, *, hierarchy, min_agree=None, abstain=None, ...)`
  (`sctidy.annotation.consensus`, also a `sctidy_object` method): combines label predictions
  of several methods with a label hierarchy. Labels all methods give are kept; otherwise the
  lowest common ancestor of the predictions is used (status `agree` / `ancestor` / `conflict`,
  `majority` with `min_agree`), with the number of supporting methods and the label depth.
  See docs/CONSENSUS_LABELS.md.
- `run_singler(..., de_method='wilcox')`: SingleR 2.16.0's Wilcoxon markers, i.e. the
  `scrapper::scoreMarkers(all.pairwise = de.n)` AUC path of `.get_genes_by_de` (scran_markers
  0.4.0, single block, scran_blocks variable weights): for each label pair the `de_n` (default
  10) genes with the largest AUC above 0.5. Markers, labels and scores equal R SingleR 2.16.0;
  pairwise AUCs equal scrapper 1.8.0 bit for bit. `de_method='t'` still raises.
- SCT anchor transfer, the Azimuth mapping path: `find_transfer_anchors(...,
  normalization_method='SCT')` and `run_seurat_label_transfer(..., normalization_method='SCT')`
  (pcaproject; new `sct_key`). The reference `run_sctransform` scale.data is PCA'd, the query's
  raw counts become Pearson residuals under the reference SCT model (Seurat
  `FetchResiduals_reference`) and are projected onto the reference PCs; anchors and prediction
  scores then follow the LogNormalize path. Equal to Seurat 6.0.1 `FindTransferAnchors(
  normalization.method = "SCT")` + `TransferData` in exact mode. `reference_source` now defaults
  to `None` (still required for LogNormalize). See docs/ANCHOR_TRANSFER.md ("SCT").
- `sctidy_object.update_h5ad(filename, *, check_matrices=True)`: rewrites only `obs`, `var`
  and `uns` of an existing `.h5ad` file after checking that its cells, genes, `X`, layers,
  embeddings, graphs and `raw` equal the object, so saving new annotations does not recompress
  the matrices (stored chunks are copied into a new file that replaces the old one).
- `train_celltypist` and `run_celltypist` (`sctidy.annotation.celltypist`, also `sctidy_object`
  methods): CellTypist 1.7.1 (Teichmann Lab, MIT), vendored in `sctidy/_vendor/celltypist`.
  `train_celltypist` fits a logistic-regression model on a labelled log1p CP10k reference
  (optionally on given features, SGD, mini-batch or feature selection; seeded by default);
  `run_celltypist` writes labels, confidence, per-label probabilities and optional majority
  voting (over a given clustering or upstream's over-clustering). Results equal the installed
  celltypist; upstream's import-time logging setup, global warning filters and model-folder
  creation are not reproduced. Upstream's over-clustering graph is built through scTidy's
  neighbour shim, so majority voting also works for queries of 8192 cells or more, where
  upstream fails under scanpy 1.11 with scipy 1.15 (`csr_array` has no `getnnz`). See
  docs/CELLTYPIST.md.
- `run_metaneighbor` (`sctidy.annotation.metaneighbor`, also a `sctidy_object` method): scores
  how well cell-type labels replicate across studies with unsupervised MetaNeighbor
  (`MetaNeighborUS`, `topHits`, `variableGenes`) from pyMN (gillislab, commit 6a2ef10, MIT),
  vendored unchanged in `sctidy/_vendor/pymn` apart from a NumPy/SciPy stand-in for bottleneck.
  Returns one dict (`auroc`, `auroc_one_vs_best`, `top_hits`, `features`, `parameters`,
  `diagnostics`); the input is not modified. See docs/METANEIGHBOR.md.

### Changed

- Saving plots: a plotnine figure returned by a scTidy plot function saves above 25 inches (`p.save(path, width=26, height=6)` no longer raises `PlotnineError: Dimensions ... exceed 25 inches`); `limitsize=True` keeps plotnine's check. A returned composition (`plot_qc_overview`, multi-feature `plot_umap`/`plot_sc_violin`, ...) now uses `width`, `height` and `units` in `save`; before, plotnine ignored them and saved the default size. Such a composition can also be saved after it was drawn or shown (plotnine 0.15 raised a `KeyError` in its layout engine). Multi-row `plot_sc_violin`/`plot_bulk_violin` figures now keep a size or theme added with `&`. Drawn content is unchanged.
- `methods_text`: the Seurat-route variable-gene step (`select_highly_variable(route='seurat')`, which runs Scanpy's `flavor='seurat_v3'`) now names the Seurat vst method and cites its publication (Stuart et al. 2019) as well as Scanpy; the batch consensus (`batch_combine='seurat'`) and `run_samples_integration` add the same reference. Previously the step cited Scanpy only. Only the generated text changes; selected genes are unchanged.
- `annotate_cells_manual` (function and `sctidy_object` method): groups absent from `mapping`
  now keep their label by default (`unmapped='original'`; previously `'uncertain'`, which wrote
  `uncertain_label`). Pass `unmapped='uncertain'` for the previous result.

## 0.6.2

No result changes for existing calls. One public function is renamed; its old name still works
with a FutureWarning.

### Deprecated

- `sctidy.core.single_cell.subset` is renamed `subset_by_ids`. The old name is deprecated:
  `from sctidy.core.single_cell import subset` and `single_cell.subset` still return the same
  function, with a FutureWarning naming `subset_by_ids`, and will be removed in a later version.
  Replace `subset(adata, obs_ids=..., feature_ids=...)` with
  `subset_by_ids(adata, obs_ids=..., feature_ids=...)`; arguments and results are unchanged.
  The Seurat-style `sctidy.core.verbs.subset` and `obj.subset` keep their names.

### Added

- `run_samples_integration(exclude_sex_genes=False)` (and the `sctidy_dict` method):
  `True`/`'human'` or `'mouse'` also removes the built-in sex-linked genes of `sex_genes` (all
  chrY genes plus `XIST`/`TSIX`; names and Ensembl IDs) from the variable features, as
  `exclude_genes` does. The default keeps the former result.
- `st.load_all_functions(globals())` binds every public function and class of the submodules
  by its bare name (`rerun_subclustering`, `case_when`, ...), prints what it did not bind and
  returns one row per name and module. Existing variables are never overwritten. The tidy verb
  `filter` is bound over the Python builtin, as `library(dplyr)` masks `stats::filter` in R,
  and the printout says so; the builtin stays `builtins.filter`. See
  [FUNCTIONS.md](docs/FUNCTIONS.md#sctidycorepublic_functions).
- `read_sc_object` caches `.RData` and `.rda` reads as it caches `.rds` reads; for these files
  `object_name` is part of the cache key.
- `plot_umap(count_size=3.2)` and `obj.plot_umap(count_size=...)` set the text size of the
  count/percent block at the top left (ggplot2 mm units, as `geom_text(size=)`). The default is
  the former size, so existing figures do not change.
- `plot_dotplot` and `obj.plot_dotplot` take `x_axis_text_size=12`, `y_axis_text_size=12` and
  `strip_text_size=11.7`, the font sizes (points) of the x-axis labels, the y-axis labels and the
  facet strips. The defaults are the former sizes.
- `plot_cell_type_percentage` and `obj.plot_cell_type_percentage` take `y_axis_title_size=13`,
  `y_axis_text_size=11.7`, `x_axis_text_size=12`, `x_axis_text_angle=30` and `value_size=3`
  (the labels on the bars, ggplot2 mm units). The defaults are the former values.
- `read_sc_object` and `read_sc_objects` read an R object whose counts layer holds log-normalized
  values (Seurat LogNormalize, or log2/log10 of `1 + counts / total * scale factor`) instead of
  raising: the raw counts are reconstructed exactly after two checks, `layers['data']` and
  `obs['nCount_<assay>']` are rebuilt from them, and a warning and
  `uns['sctidy']['import']['counts_reconstructed']` record it. Objects with raw counts are read as
  before; other non-integer counts still raise, now with the reason.
- `prepare_clustree_overlay`, `obj.prepare_clustree_overlay` and `obj.plot_clustree_overlay`
  take `resolutions`, one or several resolutions to draw (`resolutions=[0.4, 0.8]`) instead of
  every `<prefix><r>` column; edges join each drawn resolution to the next drawn one, and one
  resolution draws its cluster nodes without edges. The default draws all of them, as before.
  A resolution keeps its colour in every selection (the palette is spread over all matching
  columns), so figures of different selections can be compared side by side; the same holds for
  `plot_clustree`.
- `plot_clustree` draws the clustree tree, as `clustree::clustree(obj, prefix = 'RNA_snn_res.')`
  in R: one row of nodes per resolution (size = cells), edges coloured by the number of shared
  cells with alpha = incoming proportion, on the same tree layout as R. Use
  `obj.plot_clustree(prefix='seurat_louvain_res_')`, or `prepare_clustree` then `plot_clustree`;
  `resolutions`, `prop_filter` (0.1) and `count_filter` (0) select columns and edges as in R.

### Changed

- `find_all_markers` and `find_all_cluster_markers` (and the object methods) no longer need
  `source`: by default they use the one source registered as log1p-normalized, which is
  `layers['lognorm']` after `normalize_log1p` and `layers['data']` for a Seurat object whose
  `data` layer is LogNormalize of its counts. Passing a source registered as raw counts (`'X'` or
  `'layer:counts'` as loaded) now raises instead of testing raw counts.
- `source` is optional (default `None`) in more functions and their object methods; `None`
  takes the source from `uns['sctidy']['sources']`. Raw counts (`'layer:counts'`, else `X`):
  `calculate_qc`, `calculate_gene_qc`, `calculate_qc_metrics`, `add_qc_metrics`,
  `normalize_log1p`, `mark_low_expression`, `run_scrublet`, `run_scdblfinder`,
  `run_sctransform`, `split_by_ident` and `run_samples_integration` (for a dict, every sample
  must resolve to the same source). The one natural-log1p source (`'layer:lognorm'` after
  `normalize_log1p`, `'layer:data'` for a Seurat object): `find_conserved_markers`,
  `score_markers`, `summarize_marker_consistency`, `add_module_score`, `score_cell_cycle`,
  `scale_data`, `run_seurat_integration`, `run_singler` (query), `infer_cellchat_communication`,
  `run_cellphonedb_statistical`, `run_nichenet`, `prepare_dotplot`/`plot_dotplot`
  (`input_scale='log1p'`), `prepare_sc_violin`/`plot_sc_violin`, `plot_feature` and gene
  features of `prepare_umap`/`plot_umap`. `select_highly_variable` takes counts on the Seurat
  route and the log1p source on the Scanpy route. With several candidates the object default
  (`set_default_source`) chooses; otherwise, and when there is none, the call raises. Explicit
  sources behave as before, and results with an explicit source are unchanged.
- The `.h5ad` cache of `read_sc_object` is written to the current working directory instead of
  next to the R file. Caches written next to the R file by earlier versions are not read.
- `filter(function, iterable)`, the builtin's call form, raises a TypeError naming
  `builtins.filter` instead of a generic type error.

### Fixed

- In Jupyter, `a.peek(), b.peek()` on one line and `obj.peek()` on a `sctidy_object` showed the
  value again under the printed tables; now only the tables show.

## 0.6.1

### Correctness and performance

- Promote duplicate integer entries before dense conversion in expression
  fetches, spatial summaries, chi-squared normalization and trajectory contrasts.
- Exclude constant decimal features from Moran tests and spatial variability
  ranks. Within a library, Moran tests use the same permutation sequence
  for all features. Seeded tails can change from earlier versions.
- Match control panels on recorded designs and target availability. Rebuild
  calibration references from fresh deletion tables.
- Share bounded exact neighbor search between label transfer and integration.
  Block projection and trajectory workspaces, batch spatial queries and
  compute unmasked regulon correlations only along requested edges.

### Added

- `calibrate_unit_sensitivity` builds a reference from independent control
  panels. Passing it to `summarize_unit_sensitivity` adds a scaled joint
  change and a rank against panel maxima while preserving the original
  events. See [control panels](docs/SAMPLE_INFERENCE.md#compare-against-control-panels).
- [Synthetic donor stress tests](docs/CAPABILITY_EVIDENCE.md#donor-stress-tests)
  cover unequal cell counts, rare populations, batch overlap and matched
  perturbations across marker and pathway panels.
- `summarize_unit_sensitivity` identifies units with direction reversals
  or lost cluster proportions in multiple analyses. It distinguishes
  unavailable comparisons from missing units and counts distinct
  source functions. See [the example](docs/SAMPLE_INFERENCE.md#compare-deletions-across-analyses).
- `summarize_cluster_transitions`, `compare_score_conditions` and
  `compare_spatial_neighborhoods` support `leave_one_out=True`. All six
  deletion diagnostics carry an [exportable record](docs/SAMPLE_INFERENCE.md#export-a-diagnostic-record)
  in `leave_one_out.attrs["audit"]`.
- [Million-cell benchmark](benchmarks/tidy_samples/million.py) for sample
  composition, marker consistency and fixed cluster intersections.
- `leave_one_out=True` reports sensitivity to each biological unit in
  `run_sample_differential_abundance` and `run_pseudobulk_de`, including
  complete pairs. `summarize_marker_consistency` supports the same option
  for fixed markers and explicit sample IDs. See the
  [effect definitions and failure states](docs/SAMPLE_INFERENCE.md#leave-one-unit-out).
- `summarize_cluster_transitions(sample_column="donor")` adds the number of
  donors, largest donor fraction and unique leading donor to nodes and edges.
  The default tables retain their original columns. See the
  [sample support example](docs/CLUSTREE_OVERLAY.md#sample-support-for-splits-and-merges).
- `flatten_cellchat_db(database, pathways=None, genes=None)` in
  `sctidy.communication.cellchat` turns an imported CellChatDB into the one-row-per-interaction
  ligand-receptor table of `validate_resource` (complexes resolved to their subunits, cofactors
  kept to the measured genes). `infer_cellchat_native` builds its rows with the same code.
- `monocle2_dispersion_function(prepared)` in `sctidy.trajectory.monocle2_preprocessing`
  returns the fitted Monocle 2 dispersion trend of `prepare_monocle2` as a picklable callable,
  for the `dispersion_function=` arguments of the Monocle 2 functions.
  `select_monocle2_ordering_genes` uses it instead of its own closure.

### Changed

- `summarize_marker_consistency` counts detections by sample from the
  requested sparse columns and reuses cluster totals across genes.
- `run_pseudobulk_de` and `run_pseudobulk_design_de` share count validation,
  filtering and backend dispatch. Both now apply the `min_samples` upper
  bound only for DESeq2.
- Remove `format='pandas'` from calls to `fetch_data`, `summarize_composition`
  and `sctidy_object.summarize_composition`. These functions always return tables.
- Sample composition, pseudobulk and differential abundance reuse sample and
  group information. Analysis history records denominator and filtering choices.
- Grouped expression summaries, cell sampling and spatial permutations reuse
  row positions or edge counts. The [performance record](docs/CAPABILITY_EVIDENCE.md)
  gives synthetic benchmarks, output checks and measurement limits.

### Fixes

- `project_cell_embeddings` accepts `sctidy_object` inputs like the other functions of
  `sctidy.stats.sample_density`; it raised `TypeError: expected native AnnData`.
- Sparse-to-dense conversion in UCell ranking, reference mapping and bulk object
  creation sums duplicate integer coordinates without narrow integer overflow.
- H5AD saves check `raw.var`, store integer columns with missing values as nullable
  integers, and stop when string conversion would merge index labels or lose integer
  precision. Saved files carry the history baseline of the converted metadata.
- The history fingerprint records category sets and order (baseline version 2);
  version 1 baselines are upgraded without losing pending edits.
- Bulk input to `create_sc_object` and the delimited matrix readers reject empty or missing IDs
  and rows whose field count differs from the header.
- `run_samples_integration` stops when a sample lacks the requested layer, omits other
  layers missing from any sample with a warning, and rejects conflicting `gene_ids`
  for shared gene names. Seurat variable feature selection reports a batch without
  genes of positive variance instead of crashing in LOESS.

## 0.6.0

Modules move into subpackages with an import level each (for example `sctidy.sc_qc` is
`sctidy.qc.metrics`; see [docs/MODULE_LAYERS.md](docs/MODULE_LAYERS.md)). The top-level `sctidy`
names are unchanged, and the module paths of 0.5.3 still import, with a FutureWarning. Results
change only through the fixes below to `filter_qc` defaults, `quick_cor_test(min_pct=...)` and
`sctidy_object.expression`.

### Fixes

- The flat module paths of 0.5.3 and earlier keep working after the move into subpackages:
  `import sctidy.verbs`, `from sctidy import history` or
  `from sctidy.pipeline_interactive import enable_pipeline` import an alias of the new module
  (`sctidy.core.verbs`, ...) with a FutureWarning naming it, and `params('dimensionality.run_pca')`
  resolves the former dotted name. The former paths will be removed in a later version.
- `load_session` reads sessions saved by 0.5.3 and earlier, whose classes are named by the
  former flat module paths (for example `sctidy.sc_tidy_object`), including functions saved by
  value that use a former module (`tv = sctidy.verbs`) and the helpers that moved to another
  module than their former one.
- `remove_ambient_rna(method='decontx')` raises when cell barcodes are missing from the raw
  droplets (for example prefixed by a merge) instead of counting the cells as background.
  A one-entry `raw` mapping whose key differs from the object's `sample_id` now raises.
- `run_omics_workflow_batch` gives each Space Ranger and SAW sample its own output root
  `<output_dir>/<sample_id>`; the second sample of a Visium batch previously failed because
  the root already existed.
- Merging spatial samples keeps every slide's `uns['spatial']` library. A library ID that an
  earlier sample already uses (two slides read as `'spatial'`) takes the sample name, with a
  warning, and `obs['library_id']` follows.
- `plan_starsolo_workflow` rejects FASTQ paths containing `,`, which STAR reads as a file
  separator.
- `load_samples` reads a sample folder whose name ends in `_raw` or `_filtered` (for example
  `Tumor_raw`) as that sample instead of as a raw-droplet matrix, under any sample ID; only the
  vendor names (`raw_feature_bc_matrix`, Cell Ranger multi `sample_raw_feature_bc_matrix`,
  STARsolo `raw`) label a folder passed directly.
- `filter_qc` defaults (`'both'` direction, log scale) apply to the `nCount_*` and
  `nFeature_*` columns of every assay, as documented, not only RNA and Spatial.
- `quick_cor_test(min_pct=...)` ignores explicitly stored zeros of sparse matrices, matching
  the dense result.
- Large `uns` arrays shared with derived results are unshared when the owner's `uns` is
  accessed from user code, so editing them no longer changes earlier results. Assigning
  `obj.uns = {...}` does not copy the arrays it replaces.
- History records the `input` summary before the call; an inplace step recorded its output
  size as the input.
- `sctidy_object.expression` returns cells and features in the requested order, as
  documented.
- `flag_sc_qc(overwrite=True)` drops only its own flag columns and those of the recorded
  previous runs, including the per-sample runs of merged samples; other `qc_flag_*` columns,
  such as user annotations, are kept.
- The `select_highly_variable` docstring describes `exclude_genes` as implemented: genes are
  masked before the computation and the `n_top_genes` are refilled from the remaining genes.

### Internal

- The table of former module paths is `sctidy._utils.former_paths` (dependency-free layer), so
  the import alias, `params` and `load_session` share it.
- `test_nlminb_matches_r_bitwise` accepts message 3 or 5 for gradient-only fits that end on a
  bound: R reads an uninitialised value there (`DD7DGB`), and its message changed between R
  processes under pytest-xdist. All other fields are still compared bitwise.
- The inmoose oracle test in `tests/stats/test_gsva_score_comparison.py` restores scTidy's
  `df.type` after importing inmoose, whose DataFrame accessor of that name otherwise replaced
  it for the later tests of the same process.
- `scripts/source_inventory.py` shows module paths (`stats/overrepresentation.py`) in
  `docs/PYTHON_R_API_INVENTORY.md`, which is regenerated for the subpackage layout.
- The DESeq2 numerical helpers moved from `sctidy.stats` to `sctidy._kernels`; vendored code
  imports only the numerical layers, checked by `tests/test_module_layers.py`.

## 0.5.3

Lower memory use for steps that change only metadata; no function or parameter changed.

### Results that can change

- `set_idents`, `set_default_source`, `set_workflow`, `standardize_column_names`,
  `rename_cells_to_barcode` and `remove_cell_prefix` (default `inplace=False`) no longer
  copy every matrix. Like the other non-inplace steps (`docs/COMMON_API_SEMANTICS.md`),
  the result shares the input's unchanged matrices (X, layers, obsm, varm, obsp, varp,
  raw.X) read-only and copies obs, var and uns. On a 100,000 × 20,000 sparse object with
  a counts layer, the peak new allocation of `set_idents` and `set_workflow` drops from
  about 640 MiB to under 10 MiB. Values, history and the Methods text are unchanged.
  When such a step returns a plain AnnData, an in-place write into one of its shared
  matrices now raises `ValueError: assignment destination is read-only`; call
  `.copy()` first. Through `obj.adata` from user code the matrix is copied on access,
  as before. An AnnData the caller still holds (`sctidy_object(adata)`) is still copied,
  never aliased.

### Tests and docs

- CI installs the `doublets` and `gsea` extras that some tests need, skips the R and
  fixture-machine-bound checks it cannot run, and runs the fast subset in parallel with
  pytest-xdist (about 10 instead of 15 minutes per run).
- ruff also checks unused imports and variables in the package (F401, F841, F811).
- `docs/README.md` lists every documentation page by topic; `docs/API_REFERENCE.md` is
  titled "API semantics notes" and points to the manifest and `docs/FUNCTIONS.md` for
  signatures.
- Every notebook that runs from bundled synthetic data was re-executed with 0.5.3.

## 0.5.2

Editor support; no function, parameter or result changed at runtime.

### IDEs and type checkers

- `import sctidy as st` also exports the entry points that have no object method: the
  spatial readers (`read_visium`, `read_visium_hd`, `read_stereoseq`), the FASTQ and
  spatial `plan_*`/`run_*_workflow`/`import_*_result` functions, `read_sc_objects`,
  `read_starsolo_velocity`, pseudobulk and bulk differential expression
  (`aggregate_pseudobulk`, `run_pseudobulk_de`, `build_pseudobulk_design`,
  `run_pseudobulk_design_de`, `run_bulk_deseq2`, `run_bulk_limma*`), gene ID conversion
  (`convert_gene_ids`, `convert_gene_ids_to_symbol`) and the session history
  (`session_history`, `clear_session_history`, `set_history_recording`). They load lazily
  like the other top-level names.
- Editors now see the top-level names (`st.normalize_log1p`, `from sctidy import
  sctidy_object`): `sctidy/__init__.py` lists them in a `TYPE_CHECKING` block, which
  static tools read and the runtime skips, so `import sctidy` stays light.
- Decorated functions keep their parameters in editors that use jedi (Spyder,
  pylsp-based editors): `@sctidy_io` and the other decorators are typed to return the
  function they wrap.
- Results are typed as what a call from user code returns. Functions that return their
  input's type (`normalize_log1p`, `run_pca`, `build_neighbors`, `find_clusters`,
  `calculate_qc` and 38 more) take and return the same type variable: a `sctidy_object`
  input gives a `sctidy_object`, an AnnData input an AnnData. Readers and importers
  return `sctidy_object`; `plan_*`/`run_*_workflow`, `read_sc_objects`, bulk DE and
  `build_pseudobulk_design` return `sctidy_dict`. Before, VS Code (Pylance) typed many of
  these results as AnnData and marked valid calls such as
  `st.normalize_log1p(obj, source='counts').find_clusters()` as errors.
  `convert_gene_ids_to_symbol`, `learn_monocle3_graph` and `order_monocle3_cells`, whose
  result type depends on the input, are typed `Any`. `docs/FUNCTIONS.md` shows the
  `Data` annotation in the signatures of the same-type functions; `help()` and
  `inspect.signature` show the annotations, while `st.<function>.params()` tables show
  names and defaults as before.
- New test `tests/test_static_typing.py`: jedi completes every top-level name and shows
  each public function's runtime parameters; pyright (if installed) types no public
  result as AnnData and reports no error in a typical session.

## 0.5.1

Fixes and safety changes; no public function or parameter was removed or renamed.

### Results that can change

- **Scrublet scores.** The bundled Annoy extension used by `run_scrublet` is no longer
  compiled with `-march=native`. The 0.5.0 Linux wheel contained AVX-512 instructions,
  so it could fail on CPUs without AVX-512, and Annoy's approximate neighbours depend on
  the instruction set (scalar, AVX and AVX-512 distance sums differ in the last bits).
  The 0.5.1 build uses the baseline instruction set of the architecture and gives the
  same neighbours on every CPU of that architecture. Scrublet scores and calls can
  therefore differ slightly from 0.5.0 on the same input. The build variant and compiler
  flags are recorded in `uns['sctidy']['scrublet']['annoy_build']`;
  `SCTIDY_ANNOY_NATIVE=1` restores `-march=native` for a local source build. The
  upstream oracle tests now run upstream Scrublet on the same bundled Annoy build and
  require identical results. See `docs/SCRUBLET.md`.

### Fixes

- `sctidy_object(adata)` of an AnnData the caller still holds no longer shares that
  AnnData's matrices read-only with later results: the first non-inplace step copies
  them, so a later in-place edit through `adata` cannot reach a result. Passing a
  temporary (`sctidy_object(sc.read_h5ad(path))`) and chaining scTidy results share
  unchanged matrices as before.
- `obj.meta`, `obj.metadata` and `obj.features` edited from user code are recorded as an
  `untracked_modification` history step, like `obj.obs` and `obj.var`.
- `obj.native(f, inplace=True)` with a function that returns a view stores an actual
  AnnData (the view is copied). The docs state that a function returning a new AnnData
  leaves earlier `obj.adata` handles on the old data.
- `sctidy_dict` inplace methods (`run_seurat_umap`, `rerun_umap`) compute every sample
  first and only then write the results back, so a sample that fails leaves all samples
  unchanged.
- Monocle 2 extensions (`run_monocle2_beam_all_branch_points`,
  `assess_monocle2_trajectory_stability`, `diagnose_monocle2_trajectory`,
  `run_monocle2_sample_pseudotime_test`) run in the single-thread scope like the rest of
  the release; `n_jobs` accepts only 1 (0.5.0 accepted up to the CPU count and started
  joblib processes).
- Monocle 2 ID validation rejects whitespace-only gene and cell IDs.
- `sctidy.sc_spatial_plotting` imports without matplotlib (`prepare_spatial` does not
  need it).

### Performance

- 118 module-level numba kernels (fGSEA, SingleR, knncolle KMKNN, Seurat Louvain, R
  k-means, glmnet IRLS, scran markers, CellPhoneDB, edgeR) are compiled with
  `cache=True`, so a new process loads them from numba's cache instead of recompiling
  (e.g. the edgeR dispersion tests: 10.3 s cold, 0.8 s with the cache). DESeq2 and
  glmGamPoi-style kernels bind C functions through ctypes, which numba cannot cache;
  they are still compiled once per process. See `docs/DESIGN.md` "Numba kernels".
- Large NumPy arrays in nested `uns` dicts (at least 1 MiB, e.g. spatial images) are
  shared read-only between a result and its input instead of deep-copied on every
  non-inplace step; `obj.adata` makes them writable (copying when another object still
  holds them).

### Tests and docs

- New checks: object/dict methods take the same parameters and defaults as the
  functions they forward to (documented exceptions listed in the test); every public
  function with an `n_jobs` parameter is single-threaded; the release wheel's Annoy
  build is `portable` (`scripts/check_wheel.py`).
- README: the validation claim now points to `docs/VALIDATION.md`, which lists each
  comparison and its tolerance.
- Example notebooks and scripts follow the 0.5.0 API. Ten notebooks and two scripts
  under `examples/` and `notebooks/` still used the pre-0.5.0 `method=`/`flavor=`
  arguments (now `route=`), the removed `run_subcluster_workflow` (now
  `find_subclusters` / `rerun_subclustering`) or spatial gene IDs where the readers
  now name features by gene symbol, and stopped with an error. Notebooks whose text
  describes Louvain clustering pass `cluster_method='louvain'`, since the default
  `sctidy` workflow clusters with Leiden. Every notebook that runs from bundled
  synthetic data was re-executed with 0.5.1 and saved with its outputs (the FASTQ and
  CellPhoneDB validation notebooks need local inputs and keep their saved outputs).
  A new test checks every scTidy call in every notebook against the current signatures.
