# R root plotting migration — bounded implementation notes

Engineering release packaging remains paused. A local GAM module/license wheel smoke check was performed; no install/publication or release acceptance is claimed.
All execution uses `python` and synthetic data.

## Current implemented paths

- Historical `plot_bulk_violin.R` mapping is superseded by current root `plot_expression_violin.R` → `expression_violin.plot_expression_violin` (see current batch below).
- `plot_monocle2_gene_trends.R` → `monocle2_plotting.plot_monocle2_gene_trends`: explicit feature×cell expression, exported metadata and feature names; no trajectory inference. Returns the plotnine ggplot itself (2026-11-22; previously a dict `plot/df/missing_gene_ids`): plot data in `.data`, absent genes warn "These genes were not found: ..." like R. Overall and by-State plots with R's layers, colours, sorted gene facets and loess/gam curves, verified against the unchanged R script (see the 2026-11-22 parity section below). LOESS remains the default (span 0.75). `smooth_method='gam'` uses the native `_r/gam_cs.py` Gaussian cubic-shrinkage spline (`k=10`) with REML; it does not invoke R. The GAM contract has passed R/mgcv synthetic parity (original run R 4.5.3/mgcv 1.9-5; frozen test references R 4.4.3/mgcv 1.9-4) across repeated/uneven/scaled/grouped fixtures, but is intentionally scoped to Gaussian identity, one-dimensional smooths and independent group fits. Requires 10 distinct finite pseudotimes per GAM group; LOESS requires 8 (Python raises instead of R's silently missing curve). Zero expression remains observed, nonfinite rows are omitted, and input tables are not mutated. GPL provenance and backend boundary: `licenses/gam/NOTICE.md`.
- `plot_pyscenic_sample_diagnostics.R` → `sc_regulon_plotting.plot_pyscenic_sample_diagnostics`: consumes `summarize_pyscenic_auc(..., level='sample')`, returns a native ggplot. Aggregation is explicitly outside the plotter (R aggregates cells itself); rows with NA mean_auc (no valid cells, never created by R) are dropped, effective zeros stay zero, support columns are retained. Panels, the sample axis and condition legends use R/ggplot2 discrete order (present categories, else C-locale sorted labels), `regulon_names`/`cell_groups` only filter, and the R title, subtitle, theme sizes, gray50 per-row dashed line, `hue_pal` colours and pch 16/17/15/3/7/8 shapes are reproduced (see the 2026-11-22 R parity section). Optional conditions use a unique sample-indexed metadata table, preventing a many-to-many condition join. No condition inference or candidate reranking.
- `plot_preranked_gsea_gene.R` → `gsea_plotting.prepare_preranked_gsea_curve` then `plot_preranked_gsea_gene`: prepare uses the existing active `gseapy.gse.prerank_rs` Rust kernel with zero permutations (the curve equals `DOSE` gseaScores); NES/p/FDR/Description come only from a bound result table (`gsea_result=..., result_format='clusterprofiler'` for `as.data.frame(gseaResult)`), never from the kernel. The plot reproduces the R wrapper's three `enrichplot::gseaplot2` panels as a plotnine `Stack` (2026-11-22; previously one faceted ggplot), the NES/FDR(/p) label text, and SYMBOL markers on every matching ranked ENTREZID (members or not); see the 2026-11-22 parity section below. SYMBOL→ENTREZID mapping uses a caller-supplied `symbol_map` (e.g. exported from org.Hs.eg.db/org.Mm.eg.db) or the shipped offline OrgDb snapshot; no R runtime. Exact `gene_id` markers and display-only `gene_label` remain Python extensions. Original ranking, gene set and weight must be supplied unchanged.

Examples: `examples/r_plot_migration.py` (linear, synthetic, three real `.draw()` calls; no files written).
Runtime verified: plotnine 0.15.1, scikit-misc 0.5.2, GSEApy 1.3.2. No dependency installs or changes to the environment.

## Actual verification

```
MPLBACKEND=Agg python -B -m pytest -q --tb=short -p no:cacheprovider \
 tests/trajectory/test_monocle2_plotting.py tests/regulon/test_sc_regulon_plotting.py \
 tests/plotting/test_bulk_plotting.py tests/regulon/test_sc_regulon_specificity.py \
 tests/stats/test_gsea_plotting.py tests/stats/test_preranked_gsea.py
```

31 passed, 10 subtests passed; no skips. Warnings: Matplotlib/Pyparsing deprecations and an intentional tied-ranking warning. Examples separately executed with runpy: all three plots rendered. Numerical checks cover true LOESS of a linear function, hand-computed positive/negative running-ES curves, ES agreement with the existing GSEA runner, stable tied ranks, non-member gene marking, equal-sample reference means, NA/0 distinction and source-data immutability. Rendering is synthetic; no real user data were run and no pixel-identical R comparison was performed.

## Module summary heatmap — implemented bounded path

`plot_pyscenic_modules_ggplot.R` → `sc_regulon_module_plotting.prepare_pyscenic_modules_heatmap` then `plot_pyscenic_modules`.
Consumes the `analyze_pyscenic_modules()` result (the dict, as R's list, or its long `df`). Native columns map as follows: mean_auc/mean_auc_z/rss/delta_auc/module/row_order/hc_tree_eligible correspond to R hc_mean_auc/hc_mean_z/hc_rss/hc_delta_auc/hc_module/hc_row_order/hc_eligible. No module inference, re-z-scoring, row clustering or module renumbering in preparation/plotting. The tiles are regulon x group summaries, NOT module averages or cell-level tiles. All analysis rows and support columns remain in the prepared table, including ineligible rows; selected marks drawn rows (R returns drawn rows only: `table.loc[table.selected]`). Module identity is retained as native module rather than duplicated into hc_global.

Explicit regulon/module filters preserve global row_order. group_order only reorders groups (all `cell_group` categories, unused ones included, as R `levels`). Optional column clustering is R `hclust(dist(t(m), method), method)` over the drawn regulon x drawn-group mean_auc_z matrix through `_r/hclust.py` (all R distance and linkage methods, R leaf order); undrawn groups keep their order after the clustered ones; incomplete/nonfinite matrices are rejected; group_order is ignored with R's warning. `color_palette` (default `'coolwarm'`) accepts R HCL palette names and R colour vectors; the fill is R's Lab gradient with `values = c(0, .5, 1)` for 3 colours. No automatic file output.

Verification: module tests plus cell heatmap and existing specificity tests: 23 passed, 4 subtests passed; synthetic real draw/save, labels, filtering, column-tree oracle, legend/input/RNG invariants, invalid keys and resource bound. Example: examples/pyscenic_modules_heatmap.py. No real data or full-suite acceptance.

## Expression dotplot and violin — bounded native implementations

- `plot_dotplot.R` → `sc_dotplot.prepare_dotplot` then `plot_dotplot`. Current semantics (2026-11-22) follow the unchanged R wrapper and Seurat 5.4.0 `DotPlot` and are verified by the R oracle below. avg_exp = R `mean(expm1(x))` (long-double sum plus correction pass, so constant genes stay constant); pct_exp = count(x > 0) / n * 100 over finite values (n_valid/n_missing retained). Colour = log1p(avg_exp), standardized per feature by R `scale()` (sample SD; constant → NaN) over retained groups, or over retained group × facet combinations with facet_column, then clipped to scale_min (default 0) / scale_max 2.5 (R wrapper col.min/col.max). Like Seurat, a single retained group/combination skips scaling with a warning (colour = log1p(avg_exp)); fewer than five warns. group_order filters before calculation and warns about dropped groups; without it string groups follow R `factor()` C-locale sorting, categoricals their categories. Features are de-duplicated by R `unique()`; named panels plus additional_features add a final panel named `''` (R's unnamed list element, previously 'Additional features'); a gene in two panels is rejected (R duplicated factor levels). sort_by_percent ranks by the maximum pct_exp within each panel over the displayed rows, stable ties. Plot: `scale_radius(range = c(0, dot_scale))` over the observed pct_exp range, lightgrey→blue gradient interpolated in CIE Lab like `scales::colour_ramp` over the observed colour range (NA grey50), legend titles 'Percent Expressed'/'Average Expression', axis titles hidden (R `element_blank()`), `facet_grid(~feature.groups, free_x)`, or with facet_column `facet_wrap(~.plot_facet)` / `facet_grid(.plot_facet ~ feature.groups)` (Python layout column `plot_facet`). Explicit X/raw/layer source; no assay switching; dot.min/scale.min/scale.max are not exposed by the R wrapper.
- Historical `plot_sc_violin.R` → now-consolidated `expression_violin.prepare_sc_violin`, optional `compare_sc_violin_groups`, then `plot_sc_violin` (current source is `plot_expression_violin.R`; current semantics below supersede this historical batch). Native expression source values are unchanged. Returns full cell x feature rows with cell IDs, prefixed original obs metadata and selected flags for finite/nonempty-group observations. Trimmed group labels are lexically ordered. Native plotnine width-scaled trimmed violin, narrow boxplot, median points, seeded jitter, per-feature free-y facets and optional precomputed comparison brackets. R uses patchwork and per-feature Exp_* axes; Python uses facets and a shared Expression label. Gene features only, not metadata-as-features. Optional SciPy two-sided rank-sum tests use auto exact/asymptotic selection (R auto thresholds may differ), BH separately within each feature over requested comparisons; no automatic tests in plotting and no biological-replicate inference from cells. Original data/metadata and global RNG preserved. Density kernel/bandwidth defaults are plotnine's, not claimed numerically identical to R. Local free-facet scale preservation handles plotnine 0.15.1 draw-then-save without global monkeypatching.

Examples: examples/seurat_dotplot.py, examples/seurat_violin.py. New tests cover expm1/mean/log1p/sample-SD oracles, percent/supports, dense/sparse/layer equivalence, group filtering before scaling, feature selection, NA/0/constant handling, Wilcoxon/BH oracle, source immutability, multiple feature panels, annotations and actual draw/save. Combined new + regulon plotting/calculation tests: 32 passed, 4 subtests passed. This is synthetic bounded verification, not a real-data or whole-project acceptance.

## Existing-coordinate UMAP — bounded native implementation

`plot_umap.R` → `sc_embedding_plotting.prepare_umap` then `plot_umap`. Never fits a UMAP. Current semantics (2026-11-22) follow the unchanged R script and are verified by the R oracle below. Missing/empty categories become 'unassigned' or are excluded (filter_unassigned); levels are `stringr::str_sort(unique(x), numeric = TRUE)` (ICU 75.1 root collation, reproduced exactly for printable ASCII and CJK Unified Ideographs URO + Ext-A, where Han characters follow R's radical-stroke order from the bundled table `_utils/icu_han_order.py` generated by R, not codepoint order; any other character, e.g. full-width forms, accented Latin or Greek, sorts by codepoint after ASCII/Han with one UserWarning because R may order it differently). Cells with nonfinite coordinates or values stay in df with selected=False, are counted in `n_invalid`, and are not drawn; plot_umap warns once with the number of removed cells (R drops them with a message; previously Python rejected nonfinite coordinates). Split panels follow split_levels, facet_column levels, else first appearance; order=TRUE draws low to high (stable). Categorical colours: default `scales::hue_pal()` over the drawn levels; named color_values override a hue palette over all levels; unnamed take the first n. Continuous: `viridis_pal()(256)` or expression_colors in R's Lab `colour_ramp` with `scales::rescale` arithmetic; expression_range sets limits with squish; NA grey50. label_repel now defaults True as in R: bold black median labels per panel (adjustText instead of ggrepel; repel layer data are the medians, draw-time positions are not compared), skipped when reduction == 'spatial'. show_counts draws one multi-line text block per panel — one `'%s: %.2f%% %.2fk'` line per category in category order, joined with newlines — at x = max(<reduction>_1) - count_position and y = max(<reduction>_2) of the drawn cells (whole plot, as in R), left-aligned and top-anchored with lineheight 1.2. Axis titles are the obsm DataFrame's first two column names (R `colnames(Embeddings)`), else `<reduction>_1/2`; axis_labels=False hides them. Multiple features: one titled panel per feature, rows of plot_n_columns (default min(4, n)); facet_column is kept for every feature panel, so panels follow the facet column's levels (categorical levels, else first appearance as in the single-feature path) — deliberate deviation (2026-11-22): R's recursion drops facet_column and its panels fall back to first appearance. The deviation is asserted against R's own values in `test_documented_umap_deviations` (R value, Python value, reason). With `source=None` Python resolves each feature panel independently (a feature on the resolved expression feature axis is a gene, otherwise a numeric non-boolean real obs column, as R FetchData resolves gene vs metadata); an explicit `source` applies to all panels. Example: examples/seurat_umap.py.

R oracle (2026-11-22): `tests/plotting/test_seurat_umap_dotplot_r_oracle.py` sources the unchanged `plot_umap.R` and `plot_dotplot.R` in the legacy R environment (Seurat 5.4.0, ggplot2 4.0.1, `LC_ALL=C`) on a fixed-seed synthetic Seurat object with a stored UMAP (never recomputed) and compares `ggplot_build()` output with the built plotnine figure: drawn cells and order, x/y, colour (exact hex), size, alpha, label layers, PANEL layout, per-panel axis labels, scale limits, legend/axis titles, legend position, DotPlot avg.exp/pct.exp/avg.exp.scaled/feature.groups, plus R error branches. Floats rtol 1e-10. Helpers in `plotting/_rplot_scales.py` (Lab colour ramp, viridis 256, hue palette, ICU numeric sort) are checked against R in the same file. Not compared: pixels, ggrepel final label positions, theme font sizes (Python converts ggplot text mm to points; theme text sizes 14/16 are not ported), patchwork vs plotnine composition geometry.

Historical boundaries of the first batch (superseded where they conflict with the paragraphs above): ggrepel placement is not reproduced; no deprecated `colors` alias or assay/layer selection. Continuous missing values remain in full df but are not selected.

Final combined regression (dotplot, violin, UMAP, regulon plots/calculation, existing visualization): 96 passed, 78 subtests passed. The four linear example plots were actually drawn and saved into temporary directories, then removed. Warnings were Matplotlib/Pyparsing deprecations and existing visualization masked-value warnings; no real datasets or full-suite run.

## AUC group boxplots and branch volcano

- `read_pyscenic_regulon_activity.R::plot_pyscenic_auc_by_group` → `sc_regulon_group_plotting.prepare_pyscenic_auc_by_group` then `plot_pyscenic_auc_by_group`. Native cells x regulons table and barcode-indexed metadata, intersection in metadata order (matching R overlap policy); full prefixed metadata retained. Per-regulon boxplots, optional SAVED threshold line/number, and narrow-distribution warning: zero/no finite range or 5–95% / full range < 0.3. No threshold estimation or binarization; finite 0 remains 0 and NA remains NA. Categorical group order retained; requested groups prioritized and unrequested groups appended. Diagnostics include finite and grouped supports. R uses Seurat/activity_result; Python uses explicit tables and thresholds. Returns a named plot dict.
- `compare_monocle2_groups.R::plot_monocle2_branch_volcano` → `monocle2_volcano_plotting.prepare_monocle2_branch_volcano` then `plot_monocle2_branch_volcano`. Consumes existing log2_fc/fdr/color_group/significant; no model/refit/inference. Original q preserved; display-only NA→1 and 0→float64 tiny (R double.xmin). Existing significance flags are not recomputed; label criterion uses strict abs(log2_fc)>log2(fold_change_cutoff). Highlight genes supersede ordinary labels. Real adjustText repulsion, not pixel-identical ggrepel. Palette groups explicitly validated instead of silently mapping unknown categories to NA. Positive FC stays group1/group2. Optional `facet_column` reproduces the R facet_wrap (droplevels for categoricals, otherwise first-appearance order); empty tables are accepted as in R; layer parity is checked by `tests/trajectory/test_monocle2_groups_r_oracle.py`. adjustText 1.4.0 added ONLY to sctidy after dry-run showed no existing dependency changes; pip check passed.

Example: examples/remaining_summary_plots.py; tests/test_remaining_summary_plots.py. All three example plots passed actual draw/save; full-NA AUC renders with diagnostic warning. Combined plotting regression: 99 passed, 78 subtests passed, no skips; synthetic data only, not full-suite acceptance. Global function/parameter renaming is deliberately deferred until remaining function migration is complete, per the latest requested sequence.

## QC scatter and metric plots — implemented

`run_qc_report.R` plotting entries → `sc_qc_plotting.prepare_qc_plots`, `plot_qc_scatter`, `plot_qc_metrics`. Consumes existing barcode-indexed metadata and saved cell/is_outlier flags; no QC estimation, normalization or actual cell removal. A left alignment preserves metadata order and every original metadata field; missing/NA flags default False like R, duplicate barcodes rejected. Unlike R coercion, saved flags must be bool/nullable bool. Scatter compares before/after in fixed shared-axis facets rather than patchwork. Violin preserves R's metrics-on-x with optional free-y batch panels; batch panels follow ggplot2 order (factor levels, otherwise sorted; character in code-point order = R LC_COLLATE=C), verified with prepared data and panel layout against R in tests/qc/test_seurat_qc_report_r_oracle.py. Density uses free metric facets or metric-row x batch-column grid; grid axis-sharing follows facet_grid. Fixed original values, 0 and NA retained; Inf rejected rather than hidden. Seeded jitter preserves global RNG. Density backend is plotnine, not a claim of identical R KDE. No automatic saving.

Tests: barcode/order/default flags/input invariance; exact before/after counts; all four metric display branches; panel counts; real draw/save including same-object multi-free-scale renders. Example examples/seurat_qc_plots.py rendered scatter (2 panels), violin (2), density (6) and saved PNGs; temporary images cleaned. Combined synthetic regression: 105 passed, 78 subtests passed. Not a full-suite or real-data acceptance. Global function/parameter renaming remains deferred.

## Monocle trajectory display — R plot-data parity, 2026-11-22

`run_monocle_trajectory.R` plot entries → `monocle_trajectory_plotting.prepare_monocle_trajectory` (explicit barcode-indexed coordinates, optional saved principal nodes/edges and Monocle3 `root_nodes`), `plot_monocle2_trajectory`, `plot_monocle3_trajectory`, `plot_monocle_trajectory` and `pseudotime_composition_plotting.plot_monocle2_pseudotime_composition_breakpoints`. No Monocle preprocessing, DDRTree/UMAP, clustering or graph learning runs inside the plot functions. Verified by `tests/trajectory/test_monocle_trajectory_r_oracle.py` (unchanged R script sourced in the legacy R environment, `LC_ALL=C`, synthetic fixed-seed data; R `ggplot_build()` layer data vs built plotnine layers: x/y/xend/yend, colour/fill, size, stroke, linetype, label, PANEL, facet layout, panel ranges, colour limits, drawn y labels, axis titles; strings/order/NA/colours exact, floats rtol 1e-10; text sizes compared as ggplot mm × 72.27/25.4). Faceted layers are compared in within-panel draw order (plotnine groups facet data by panel).

- Monocle2 (`plot_cell_trajectory` layers): black MST segments (0.75), cells (1.5), branch points (5, black) with white index labels (size 4); `Component 1/2`; `theme_bw`, blank axis titles, legend on top. `color_order`/`facet_order` set factor levels, `color_values` uses `scale_color_manual` (named values by name, unnamed by position, R's "Insufficient values in manual scale" error). Stacked celltype layout: levels from `facet_order` (observed only), else observed factor levels, else first appearance; grey85 background, focal cells, global `coord_cartesian(expand = FALSE)`, one title per level, legend none, returned as a vertical stack. `facet_column` uses `facet_grid(facet ~ .)`; `point_order` validates with R's message and reorders draw order. Removed Python-only parameters: `point_size`, `show_trajectory_graph`, `trajectory_graph_color`, `trajectory_graph_segment_size`.
- Monocle3 (`plot_cells` layers): black under-layer (1.5 × size, stroke size/2), coloured cells, graph segments, then branch/leaf/root (or principal-point) markers and labels with monocle3 colours/sizes; roots are labelled by default in `root_pr_nodes` order; branch/leaf labels exclude roots. `color_column = "pseudotime"` (Python `'Pseudotime'`) uses plasma (viridis option C) with Inf (unreachable) cells in grey50 and forces `label_cell_groups = FALSE`. Cell-group labels are global medians per colour level (or per cluster/colour pair with `cluster_column`), computed before faceting; ggrepel placement is a draw-time boundary. `color_values` are named by `color_order` when long enough; a missing `facet_column` only warns; `facet_wrap(ncol = facet_n_columns)`; `UMAP 1/2` (from `reduction_method`), legend on top, grey80 panel border.
- Breakpoint plot: see `docs/PSEUDOTIME_COMPOSITION.md`.

Documented R deviations (verified, not copied; asserted in the oracle):
1. `run_monocle_trajectory.R` L573–600: each stacked celltype panel adds focal cells with `factor(cell_type, levels = cell_type_levels)` to a plot whose colour scale keeps ggplot's default `drop = TRUE`, so every panel trains on its single level and paints it with the first palette colour (or the first unnamed `color_values` entry). Python keeps one colour per cell type across panels. Minimal R: `d <- data.frame(x = 1, y = 1, g = factor("B", levels = c("A", "B", "C"))); unique(ggplot_build(ggplot(d, aes(x, y, colour = g)) + geom_point())$data[[1]]$colour)` returns `"#F8766D"`, not B's `"#00BA38"`.
2. `run_monocle_trajectory.R` L1753–1754: the `is.null(monocle3::pseudotime(cds))` check is unreachable, because `monocle3::pseudotime()` itself errors first ("No pseudotime calculated for reduction_method = UMAP. Please first run order_cells with reduction_method = UMAP."). Python raises the wrapper's intended "Pseudotime was not found. Run order_cells() first." Minimal R: `monocle3::pseudotime(new_cell_data_set(matrix(1:4, 2, dimnames = list(c("g1", "g2"), c("c1", "c2"))), gene_metadata = data.frame(gene_short_name = c("g1", "g2"), row.names = c("g1", "g2"))))`.

Boundaries: the R Seurat-label override (`seurat_object`) has no Python object; pass labels in metadata. ggrepel/`check_overlap`/`vjust` text placement and patchwork heights are draw-time options, not compared.

## Cell-type composition percentage — implemented (R plot-data parity, 2026-11-22)

`plot_cell_type_percentage.R` → `sc_composition_plotting.prepare_cell_type_percentage` then `plot_cell_type_percentage`. Current semantics follow the unchanged R script (ggplot2 4.0.1) and are verified by `tests/stats/test_cell_type_percentage_r_oracle.py` (10 plot cases, 14 error cases; R `ggplot_build()` layer data, PANEL layout, fill legend, y scale, per-panel x labels, titles and legend position; strings/order/NA/colours exact, floats rtol 1e-10). Labels are compared as strings (R `as.character`); missing or `''` labels raise, whitespace-only labels are valid categories. Levels are first appearance with `group_order`/`cell_type_order` moved first; requested names that are not observed are ignored (R `intersect`/`setdiff`; previously Python raised) and duplicates raise. Table rows follow `tidyr::complete()` order (code-point/C-locale sorted groups × cell types; per facet only the facet's observed groups); percentage = `100 * n / sum(n)` within group (or facet × group). Plot: `geom_col` with black outline and `position_stack(reverse = TRUE)`; boundary segments (linewidth 0.4) from R's long-double cumulative boundaries, only when `show_line` and more than one group; labels `'%.1f%% (n=%d)'` (faceted: newline before `(n=`) for percentage > 0 centred with `position_stack(vjust = .5)`, size 3 mm; `scale_fill_manual` over all cell-type levels with legend 'Cell Type' reversed; y 0–100, 25% breaks, `%` labels, no expansion; R theme sizes (axis title 14 bold, axis text 14 black, no x title, no vertical/minor grid); `facet_wrap(~.plot_facet)` (Python column `plot_facet`). Colours follow R `.resolve_cell_type_colors()`: default `scales::hue_pal()` over all levels; named values override matching levels (unmatched names warn, no match raises); unnamed values need at least one per level. Error messages follow R. The R script and the Python API expose only the canonical function and the `color_values` argument (no `colors` alias). R defect asserted, not copied: a 100% stack whose long-double cumsum ends at 100.00000000000001 is censored by R `limits = c(0, 100)` (bar segment not drawn); Python squishes it to 100. Style-only: plotnine/matplotlib rendering, not pixels.

## Clustree overlay — R plot-data parity, 2026-11-22

`plot_clustree_overlay.R` → `sc_clustree_plotting.prepare_clustree_overlay` / `plot_clustree_overlay` (signatures unchanged; `components` zero-based). It follows the R code: clusters in R `sort(unique(as.matrix()))` order (numeric if every column is numeric, else code point, with `format()` padding of integer columns), `r<res>C<cluster>` node names with R number formatting, `expand.grid` edge order, strict `incoming_proportion > prop_filter`, per-resolution node/edge layers from high to low, edges coloured by source resolution, `hcl.colors(n, 'Dark 3')`, `<REDUCTION> <dim>` axis titles and R's restyled `theme_classic`. R oracle `tests/clustering/test_clustree_overlay_r_oracle.py` (unchanged script, clustree 0.5.1, Seurat 5.4.0, ggplot2 4.0.1, `LC_ALL=C`): 6 cases compare `ggplot_build()` layer data, arrows, scale limits, labels, coord, panel ranges and theme items (exact strings/colours, floats rtol 1e-10); 18 R error branches also raise; the old implementation fails all 6. R bug not copied: clustree relabels edge source levels positionally, mis-colouring edges once a lower resolution has no kept edge. ggrepel placement and pixels are not compared. Details: `docs/CLUSTREE_OVERLAY.md`.

Historical (separate `sc_cluster_visualization` implementation): `plot_clustree_overlay.R` is covered by `sc_cluster_visualization.summarize_cluster_transitions` and `plot_clustree_overlay`: explicit embedding, numerically sorted resolution columns, node means, adjacent-partition overlap edges, incoming-proportion filtering, node labels and optional equal coordinates. It does not claim lineage or pseudotime and does not call the R `clustree` package. The Python entry name remains to be unified with the R name after all migration batches.

Latest focused regression for Monocle trajectory, new composition, existing composition and clustree: 17 passed, 35 subtests passed; synthetic data only. Monocle plots and composition plots were actually drawn and saved during tests; temporary images were cleaned. Spatial remains intentionally skipped by user request.

## Additional implemented options (latest focused batch)

- Monocle3 `label_cell_groups=True`: per-category coordinate medians, computed separately within each facet; numeric coloring rejects group labels. This is a documented Python placement policy, not pixel-identical Monocle layout. Linear example: `examples/monocle3_trajectory.py`.
- Clustree `color_values`: complete resolution-label-to-color mapping, validated before rendering. `node_size_range` accepts two positive ordered sizes and scales the square root of rescaled support. Scalar/nested/reversed/zero ranges are rejected. Existing Python defaults remain unchanged until API unification.
- Dotplot accepts named feature panels, preserves panel/feature insertion order, rejects duplicate features across panels, and uses the existing local free-facet scale-copy fix for actual draw-then-save. (2026-11-22: additional_features with named panels now form R's unnamed `''` panel.)
- UMAP categorical labels use actual adjustText at category medians; continuous feature sequences produce a named mapping of individually prepared panels and a native vertical composition. This is vertical composition, not an R patchwork layout-equivalence claim. (2026-11-22: label_repel defaults True like R; feature panels are arranged in rows of plot_n_columns.)
- Breakpoints return component plots and `combined_plot`, replay only the explicit selector specification, merge duplicate boundary-cell labels, and label observed PT once on the trajectory. The composition axis remains Proportion. Full cell metadata remain in `cell_groups`.

Verification: 33 passed, 31 subtests passed across dotplot, embedding, clustree display options, Monocle trajectories, breakpoints and existing cluster visualization. Additional tempfile ad-hoc execution exercised multi-feature split UMAP draw/save, the Monocle3 example and clustree size/palette oracle (exit 0). Synthetic data only. Earlier unsupported-option notes above describe historical batches and are superseded for these specific options; no claim of full R parity or whole-project acceptance.

## R root functions updated on 2026-11-10

- `plot_dotplot.R`: `sort_by_percent` is now implemented. It ranks by the maximum `pct_exp` over retained groups, with stable ties and independent named-panel order. The Python input is `features={panel: [genes]}`; unlike R's optional alias, Python has one canonical `cell_type_column`.
- `plot_sc_violin.R`: `prepare_sc_violin(..., group_order=...)` orders requested observed groups first and leaves other observed groups afterward. Plot layout uses canonical `plot_n_columns` (default NULL, at most three).
- `plot_bulk_violin.R`: Python arguments now match `feature_n_columns` and `random_seed`; default seed 42. A dedicated `RandomState` avoids mutating global NumPy RNG state.
- `plot_monocle2_gene_trends.R`: `color_column` is a legend title over State-mapped points ("<color_column> (points)" as in R). `smooth_method='gam'` is supported only through the scoped `_r/gam_cs.py` backend; it is not a generic mgcv replacement. (2026-11-22: R plot-data parity, see below.)

Verification: focused migration suite after GAM integration: 43 passed, 10 subtests passed; the expanded GAM/R oracle matrix is 36/36. Five original-R reference fixtures are frozen under tests/data/gam_cs_r_reference.json and exercised without R by tests/_r/test_gam_cs.py. Monocle2 LOESS remains covered and GAM is exercised by actual draw/save tests. Synthetic data only; no production dataset was run.

GAM function contract (2026-11-22 update: the function now returns the plot itself; the former keys map to `plot` → return value, `df` → `plot.data`, `missing_gene_ids` → the "These genes were not found" warning): original selected cell metadata remain in the plot data. Prediction uses R's 80-point `seq(range(x))` grid per gene/group. Nonfinite rows are omitted before fitting, valid zeros are retained, and constant response/insufficient unique x/nonconvergence fail explicitly rather than silently falling back to LOESS. The wrapper deliberately draws no confidence band (matching the R wrapper's se=FALSE); backend SE is independently checked against original R. Default colours, outline layer and facets follow R (see the 2026-11-22 parity section); the second ggnewscale curve legend is not drawn. Source-runtime integration is accepted within this scope; a local wheel contents smoke check passed for the GAM modules/notices; no wheel installation/publication or real user data acceptance was performed.

Precision caveat: preserve binary-float inputs when interchanging reference data (`pd.read_csv(..., float_precision='round_trip')`). Default pandas CSV parsing can change the final bits of x and rotate cs near-null eigenvectors. The frozen fixtures preserve the actual passed inputs, not rounded or re-parsed approximations; cross-BLAS/platform bitwise equivalence is not claimed.

## Preranked GSEA gene plot and Monocle2 gene trends — R plot-data parity, 2026-11-22

`plot_preranked_gsea_gene.R` → `gsea_plotting.plot_preranked_gsea_gene` and
`plot_monocle2_gene_trends.R` → `monocle2_plotting.plot_monocle2_gene_trends`.
Verified by `tests/test_gsea_gene_trends_r_oracle.py`, which sources both R
scripts unchanged in the legacy R environment (R 4.4.3, ggplot2 4.0.1, enrichplot 1.26.6,
clusterProfiler 4.14.6, DOSE 4.0.1, org.Hs.eg.db/org.Mm.eg.db 3.20.0, monocle
2.34.0, mgcv 1.9-4, patchwork 1.3.2; `LC_ALL=C`) on fixed-seed synthetic data
and compares `ggplot_build()` layer data with the built plotnine figures (not
pixels). Strings/order/NA/colours exact; floats rtol 1e-10 unless noted.

GSEA (12 plot cases + 5 R error branches): R runs a real `clusterProfiler::GSEA`
(TERM2GENE, real ENTREZIDs from org.Hs/Mm, `keytype` set to ENTREZID; plus edited
result copies for label-format edges). Python receives the same geneList, gene
set, exponent and `as.data.frame()` table, and the SYMBOL→ENTREZID list that R's
`AnnotationDbi::mapIds(multiVals = "list")` returned (`symbol_map`). Compared per
panel: (1) running ES line x/y (absolute floor 1e-12 × max|ES| for the
analytically-zero last point), colour #2a78d6, linewidth 1, title =
Description, y title "Running Enrichment Score", no x title, the NES/FDR(/p)
label (text, colour #243447, white fill, alpha .92, size 3.3, bold, lineheight
1.05); (2) hit lineranges (hits 0–1, others 0–0, black) and enrichplot's rank
colour band (`findInterval` over 9 breaks, Brewer Blues/Reds, alpha .9); (3)
ranked-metric segments (grey), red dashed marker lines (linewidth .4) and marker
text (size 3), with "Rank in Ordered Dataset"/"Ranked List Metric"; x/y panel
ranges (including the c(.05, .25) y expansion with a marker), the `gene_marker`
table (gene_symbol, entrez_id, rank, statistic, in_pathway) and the three R
warning texts. Cases cover pathway members/non-members, ranks 1 and N, a
symbol with two ranked ENTREZIDs (HBD), a symbol absent from the OrgDb, a
symbol in the OrgDb but unranked, exponent 0.5, NES/FDR/p formatting edges
("< 0.001", rounding) and a mouse result. Without `symbol_map`, the shipped
offline snapshot (a newer OrgDb release than 3.20.0) reproduced R's marker for
the tested symbols; other symbols can differ between OrgDb releases, so pass
the R-derived mapping when release-exact parity matters.

Gene trends (9 plot cases + 10 R error branches): overall/by-State, LOESS/GAM,
custom named/unnamed palettes, `free_y_scale=FALSE`, no outline, duplicated
gene_ids, one-state by_state warning, missing gene, nonfinite pseudotime and
expression, and `facet_column`. Compared: points (row order within panel,
x/y/size/alpha, exact colours: default `hue_pal(c = 100, l = 60)` at alpha .9),
curve layers (white outline linewidth + .8; by-State `hue_pal(c = 150, l = 45)`
or user colours; overall `overall_curve_color`), PANEL layout with C-locale
sorted genes and facet values, colour-scale name/limits/values, free y, panel
ranges, axis titles, legend position top and bold strips. LOESS (cloess via
scikit-misc, identical algorithm) matches at rtol 1e-10 (observed max relative
difference ~7e-13). GAM: mgcv REML vs the native `_gam_cs` port is not bitwise;
the grid x matches at rtol 1e-10 and the fitted curve is asserted within
1e-5 × the R curve range per group (the predeclared acceptance limit of
ALGORITHMIC_REPLACEMENT_GAM.md); observed max normalized difference 2.5e-8.

Deliberate boundaries: patchwork heights c(1.5, .5, 1), `clip = "off"`, plot
margins and fractional text justification (R hjust 1.08/vjust 1.12 on the
label, edge-aware marker hjust) are not reproduced — plotnine stacks equal
heights and matplotlib alignment is left/center/right/top (the oracle asserts
the bucketed alignment). By-State plots draw the curve colours exactly, but
R's second ggnewscale legend "<color_column> (curves)" is absent (asserted in
`test_trend_documented_deviations`); Python splits the by-State curves into one
layer per State. No R bug was found in either script; R's label text "FDR = <
0.001" is reproduced as written.

API changes (2026-11-22): `plot_monocle2_gene_trends` returns the plotnine
ggplot (previously dict `plot`/`df`/`missing_gene_ids`), accepts duplicated
gene_ids/state_values like R, sorts gene panels like R and uses R's default
colours and messages. `plot_preranked_gsea_gene` returns a 3-panel plotnine
`Stack` (previously one faceted ggplot) with attributes `gene_marker`
(column `entrez_id`, previously `gene_id`), `gsea_statistics` and
`gsea_stat_label` (R "%.3f" format, e.g. "NES = 1.250"); new keyword
`symbol_map`; warnings use R's texts.

## Root inventory requiring incremental follow-up

Static scan includes root `.R` files defining plot functions, not just filenames beginning `plot_`. Local helper `plot_one` is not a standalone migration target.

- `plot_cell_type_percentage.R`: plot_cell_type_percentage (check existing composition implementation first)
- `plot_clustree_overlay.R`: plot_clustree_overlay (R plot-data parity 2026-11-22, see above)
- `plot_spatial.R`: plot_spatial (R plot-data parity 2026-11-22, see above)
- `run_monocle_trajectory.R`: plot_monocle2_trajectory, plot_monocle2_pseudotime_composition_breakpoints, plot_monocle3_trajectory, plot_monocle_trajectory (R plot-data parity 2026-11-22, see above)

These are inventory entries, not completion claims. Check each source's scientific semantics and existing implementation before adding code.

## Spatial plotting — R plot-data parity, 2026-11-22

`plot_spatial.R` → `sc_spatial_plotting.prepare_spatial` / `plot_spatial`. Both R branches are covered. The metadata-coordinate branch has R `set.seed`/`sample` sampling (default 200000 cells, seed 42), first-appearance colour levels, `hue_pal`/named/unnamed colours, viridis-256 or Lab `colour_ramp` gradients (censor, or squish with `expression_range`), `geom_point(size / 5)`, `facet_wrap` with an NA panel, `theme_void` and per-feature wrapping. The native Seurat image branch is reached through the new `visium=` preparation argument (one AnnData Visium library): `SpatialDimPlot`/`SpatialFeaturePlot` scale factors, y reversal, image viewport, spot radius × `pt_size_factor`, `SpatialColors(100)`, legend placement and split panels, and with `facet_column` Seurat 6.0.1's crop = FALSE whole-image panels (shared palette / feature limits). Options R silently ignores or breaks on that path raise ValueError. R oracle `tests/spatial/test_seurat_spatial_r_oracle.py` (unchanged script, Seurat 6.0.1 in the R 4.6.2 reference environment with synthetic VisiumV2 slices incl. a non-square image, `LC_ALL=C`): 36 cases compared per patchwork sub-plot (exact strings/colours/order, floats rtol 1e-10), 7 rejected-option checks against R, 14 error branches. R bugs not copied: native-path `title` with `split_by`/`facet_column` lands on an undrawn patchwork filler; `''`/NA character categories become drawn levels. Not covered: scattermore rendering, non-Visium Seurat images, several images, pixels. Details: `docs/SPATIAL_PLOTTING.md`.

Historical, superseded where it conflicts with the paragraph above. The earlier spatial-skip statement and inventory above are historical. This
batch implements only `plot_spatial.R` via independent
`sc_spatial_plotting.prepare_spatial` → `plot_spatial`.
AnnData/sctidy_object, explicit x/y coordinate selection and X/raw/layer/obs
feature sources, categorical palettes, multiple continuous features, split
facets, local seeded sampling, stable draw order, display-only squish and full
nested obs detachment are supported. Invalid rows remain flagged in metadata,
not drawn. A caller-supplied in-memory RGB/RGBA image plus explicit extent and
y direction is rendered by a local per-plot geom with equal-unit coordinates.
No Seurat image-slot inference, scale conversion, multi-library registration,
native Seurat full equivalence, default saving or deprecated aliases.

Details: `docs/SPATIAL_PLOTTING.md`; linear synthetic example:
`examples/seurat_spatial.py`; tests: `tests/spatial/test_sc_spatial_plotting.py`.
Focused spatial + existing embedding/dotplot regression: **59 passed**, no
skips, including actual draw/save with temporary cleanup and numerical
source/barcode/RNG/deep-copy/scale/geometry/orientation oracles. This is not
real-data validation.
The violin implementation is unchanged.


## Combined expression violin — R plot-data parity, 2026-11-22

`plot_expression_violin.R` (public wrapper, `seurat_violin_impl`,
`bulk_violin_impl`, `faceted_violin`) → `expression_violin.plot_expression_violin`
plus the explicit `prepare_*`/`compare_sc_violin_groups`/`plot_*` steps.
Retired modules `bulk_plotting.py`/`sc_violin.py` stay retired (no shims).
Current semantics follow the unchanged R code (Seurat 5.4.0, ggplot2 4.0.1) and
are verified by `tests/plotting/test_expression_violin_r_oracle.py`: 13 plot cases
(5 Seurat, 3 faceted Seurat, 3 bulk, 2 faceted bulk), 18 error cases, number
formatting, default palettes and an oracle-discrimination check. Compared per
ggplot (each patchwork subplot): violin density/scaled/violinwidth including
ggplot2 4.0 quantile rows, boxplot five-number summaries/notches/outliers,
median points, bracket segments, p-value texts, PANEL layout, strip labels,
per-panel x labels and y range, fill mapping, titles/axis labels/captions,
legend position, plus the stats table column by column. Strings/order/NA/
colours exact; floats rtol 1e-10 (FFT densities also absolute 1e-12 × group
max). Jitter layers are excluded (R RNG stream).

- Density: native port of ggplot2 4.0.1 `StatYdensity` (nrd0 bandwidth, R
  `density()` FFT with n = 512, trim, groups with < 2 values dropped; cells
  `scale = "width"`, bulk `"area"`), not plotnine's KDE. Discrete x is drawn
  on positions 1..k with R's 0.6 expansion.
- Seurat: one ggplot per feature (title = feature when several) composed in
  rows of `plot_n_columns` (default `min(n, 3)`) instead of one faceted ggplot;
  y title `Exp_<feature>`, no x title; layers violin → jitter (grey30) →
  black boxplot (width .04) → white median → brackets/texts. Brackets at
  `max + i * 0.08 * range`; labels `"p_fdr = <signif(., 3)>"`. Default fill
  `scales::hue_pal()` over groups that keep a violin. stats columns are now
  R's `feature, group1, group2, p_value, fdr, label` (n1/n2 removed; `fdr` is
  R's `p_fdr`, and the label text keeps `"p_fdr = ..."`); BH is
  R `p.adjust(method = "fdr")` per feature, excluding NaN p (constant data)
  from n.
- Bulk: layers violin → boxplot → jitter → text → bracket segments;
  `facet_wrap(~facet, ncol, scales = "free_y", drop = FALSE)` over requested
  feature labels (missing genes keep a panel with "Gene not found"); labels
  `"P=<format.pval(2)>; BH=<format.pval(2)>"`, "Constant; test NA" or
  "Insufficient samples; test NA"; y title `log2(TPM + 1)` when transformed,
  else `Expression`; R caption. stats keep `label_x` only (xmin/xmax removed).
  Default fill `colorRampPalette(c("#4C78A8", "#E45756", "#59A14F"))` over the
  comparison groups in comparison order.
- Faceted (`facet_column`): per feature an inner `facet_wrap` with
  `"<column> = <level>"` strips (theme_bw grey85/grey20), brackets drawn only
  where both groups are present, labels `"BH=<signif(., 3)>"`, default fill
  `hcl.colors(n, "Dark 3")`; bulk outer columns default `min(n, 5)`.
- `plotting/_rplot_scales.py` gains `r_hcl_colors` (grDevices `hcl.colors`, "Dark 3")
  and `r_color_ramp_palette` (grDevices `colorRampPalette`), both R-verified.
- Bulk `log_transform` defaults to TRUE as in R (2026-11-22; previously Python
  kept False): log2(x+1) and y title `log2(TPM + 1)`, so bulk input is expected
  on a linear scale such as TPM and already-log data must pass
  `log_transform=False`. The oracle's default bulk cases (`bulk_log`,
  `bulk_facet`, `bulk_negative_log`) omit it on both sides. As in R it is
  ignored for AnnData cells (previously Python raised for a truthy value).
  Since 2026-12-17 the signature default is `None` (`True` for tables; bulk
  objects follow their `value_type`), and `groupby` defaults to `None` (the
  active identity for cells; required for bulk) instead of R's `'groups_'`.
- Style-only differences: jitter positions; plotnine/matplotlib font and line
  units; patchwork vs plotnine composition geometry; y-title vertical
  justification expressed as plotnine `va`.
- R observations (reproduced, not fixed): a Seurat comparison with NaN p is
  labelled `"p_fdr = NaN"`; a one-cell group keeps its x slot but has no
  violin or fill; a faceted comparison whose group is absent in a facet gets
  an NA (dropped) bracket.
- Not covered by the oracle: R package-availability errors, Seurat
  assay/slot resolution (Python uses an explicit `source`), whole-feature
  constant Seurat y-range fallback, "No non-missing observations" error.

Details: `docs/EXPRESSION_VIOLIN.md`. Synthetic data only; no real-data,
pixel or full-suite claim.

### Current root plot-function inventory

Scan covers anchored `<- function`, `= function`, and `local({` forms, including
files not prefixed `plot_`. Function names alone do not prove full migration.
The current exact public root entries are:

- `compare_monocle2_groups.R:633` — `plot_monocle2_branch_volcano`
- `plot_expression_violin.R:31` — `plot_expression_violin`
- `plot_monocle2_gene_trends.R:31` — `plot_monocle2_gene_trends`
- `plot_preranked_gsea_gene.R:15` — `plot_preranked_gsea_gene`
- `plot_pyscenic_auc_ggplot.R:90` — `plot_pyscenic_auc`
- `plot_pyscenic_modules_ggplot.R:118` — `plot_pyscenic_modules`
- `plot_pyscenic_sample_diagnostics.R:102` — `plot_pyscenic_sample_diagnostics`
- `plot_cell_type_percentage.R:110` — `plot_cell_type_percentage`
- `plot_clustree_overlay.R:29` — `plot_clustree_overlay`
- `plot_dotplot.R:41` — `plot_dotplot`
- `plot_spatial.R:110` — `plot_spatial`
- `plot_umap.R:128` — `plot_umap`
- `read_pyscenic_regulon_activity.R:286` — `plot_pyscenic_auc_by_group`
- `run_monocle_trajectory.R:417` — `plot_monocle2_trajectory`
- `run_monocle_trajectory.R:1506` — `plot_monocle2_pseudotime_composition_breakpoints`
- `run_monocle_trajectory.R:1722` — `plot_monocle3_trajectory`
- `run_monocle_trajectory.R:2097` — `plot_monocle_trajectory`
- `run_qc_report.R:259` — `plot_qc_scatter`
- `run_qc_report.R:344` — `plot_qc_metrics`

`seurat_violin_impl` and `bulk_violin_impl` in the combined R local closure are
private helpers, not exported migration targets. Nested/indented `plot_one`
helpers likewise are not public entries. The R script and the Python API expose
only the canonical `plot_cell_type_percentage` and its `color_values` argument. Earlier follow-up inventory and spatial-skip statements are
historical; the spatial implementation and its validation came earlier. Existing exact
implementations remain mapped above; this inventory is not a full parity claim.

## pySCENIC plots — R parity batch (2026-11-22)

Oracle: `tests/regulon/test_pyscenic_plots_r_oracle.py` sources the unchanged
`plot_pyscenic_auc_ggplot.R`, `plot_pyscenic_modules_ggplot.R` and
`plot_pyscenic_sample_diagnostics.R` (R 4.4.3, Seurat 5.4.0, ggplot2 4.0.1,
`LC_ALL=C`) on fixed-seed synthetic inputs and compares returned df/p$data,
ggplot_build layer data, panel layout, per-panel axis labels, fill/colour/shape
scales, labels and warning/error messages (strings exact, floats rtol 1e-10).
It also checks all 115 `hcl.pals()` x `hcl.colors(11)` and the 657
`colors()` against `_rplot_scales`. Against the pre-change modules 43 of its 50
tests fail.

| R behaviour | Python before | Python now |
| --- | --- | --- |
| AUC/modules: `dist`/`hclust` with 6 distances x 8 linkages | SciPy, euclidean/complete only | `_r_hclust` exact ports, all methods |
| AUC: row mean/SD via `rowMeans`/`sd` (long double); constant row SD 0 | pandas, constant row SD ~1e-17 gave noise z | R arithmetic, constant row -> 0 |
| AUC/modules: palette `coolwarm`, `hcl.pals()` name, or colour vector via `col2rgb` | coolwarm/matplotlib colours; HCL names rejected | R resolution, `hcl.colors` port, R colour table |
| `scale_fill_gradientn` (Lab ramp, `values = c(0,.5,1)` for 3 colours; AUC only when `scale_rows`) | mizani RGB ramp, no `values` | `scale_fill_r_gradientn` |
| AUC: `geom_raster`, na.value grey50 | `geom_tile`, NA #BDBDBD | `geom_raster`, grey50 |
| AUC: annotation valid unless NA or `""` | blank/whitespace rejected | R `nzchar` |
| AUC: `row_cluster_k` ignored when `cluster_rows = FALSE` | error | ignored |
| AUC/modules: R warning and error texts | generic texts | R texts (correct argument names) |
| modules: all-ineligible `regulon_names` errors without warning | warned, then errored | R order |
| modules: groups = `levels(cell_group)`; undrawn groups after clustered ones | observed only; undrawn group broke clustering | R |
| modules: `color_palette` default `"coolwarm"` | `None` | `'coolwarm'` (None now rejected as in R) |
| sample: panels/axis/legends sorted (`dplyr`/ggplot2 discrete, C locale); filters do not reorder | first appearance or request order | R order; `sample_order` stays a Python-only selector |
| sample: no rows for (regulon, group, sample) without valid cells | NA rows kept | dropped |
| sample: dashed `geom_hline` per row, colour gray50, linewidth 0.4 | one row per panel, `gray` (#BEBEBE) | R |
| sample: title/subtitle, axis.text.x size 9, strip.text size 9 | different title, caption | R title; subtitle (see defect 2) |
| sample: colour `hue_pal`, shapes pch 16/17/15/3/7/8 (max 6) | plotnine defaults | R colours; pch mapped to matplotlib markers |

R defects not copied (asserted in the oracle):
1. `plot_pyscenic_auc_ggplot.R:119/148/194/202` name non-existent arguments:
   `plot_pyscenic_auc_ggplot(list(auc_matrix = m), s, cell_type_column = "ct", scale_rows = "yes")`
   stops with "`scale_row` must be TRUE or FALSE."; non-Seurat input says
   `seurat_obj`, a non-list/AUC-less input says `pyscenic_res`. Python names
   `scale_rows`, `data` and `activity_result`.
2. `plot_pyscenic_sample_diagnostics.R:304` keeps "dashed line = group mean
   across samples" in the subtitle when `show_mean_line = FALSE` draws no line:
   `plot_pyscenic_sample_diagnostics(list(auc_matrix = m), s, cell_type_column = "ct", sample_column = "sample", show_mean_line = FALSE)$labels$subtitle`.
   Python drops that clause when no line is drawn.

Boundaries (not compared): draw-time text placement (rotated label
justification), legend/strip pixel geometry, the pch 7 glyph (matplotlib `X`),
the collation of non-C locales (R sorts with the session locale; Python
reproduces `LC_ALL=C`), semi-transparent palette colours (rejected), NA AUC
(Python extension, R errors), and the native two-step module API (R list
`plot`/`df` = `plot_pyscenic_modules(prepare(...))` and
`prepare(...).loc[selected]`).

