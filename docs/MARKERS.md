# Cluster markers: `find_all_markers(route=...)`

`sc_markers.find_all_markers(data, *, source, groupby, route='seurat', ...)` (facade `sctidy_object.find_all_markers`) runs one-vs-rest cluster markers with one of two distinct algorithms. Both return the columns `p_value, avg_log2_fc, pct_1, pct_2, adjusted_p_value, cluster, gene_id` (Seurat `p_val`/`p_val_adj` renamed to the scTidy statistic names, `pct.1`/`pct.2` with dots replaced and `gene_id` for the feature identifier). `adjusted_p_value` is Bonferroni over all features for `route='seurat'` and BH for `route='scanpy'`, hence the method-neutral name, and `attrs['route']` records the method, but each method keeps its own definitions of these values. On the same data the two methods give different p-values and log2FC; results are not interchangeable. Choose one method per analysis and report it.

| | `route='seurat'` (default) | `route='scanpy'` |
| --- | --- | --- |
| Test / backend | `test='wilcox'` (default): presto `wilcoxauc` Wilcoxon rank-sum, as in Seurat `FindAllMarkers(test.use='wilcox')`; `test='t'`: Seurat `DiffTTest`; `test='LR'`: Seurat `LRDETest` (see below) | Scanpy `rank_genes_groups(method='wilcoxon', reference='rest')` |
| Tie correction | Yes (normal approximation with continuity and tie correction) | None (`tie_correct=False`) |
| p-value adjustment | Bonferroni over all source features | Benjamini-Hochberg over all source features |
| log2FC definition | Seurat `avg_log2FC` (scTidy `avg_log2_fc`): `log2((sum(expm1(x_group)) + 1) / n_group) - log2((sum(expm1(x_rest)) + 1) / n_rest)` | Scanpy: `log2((expm1(mean(x_group)) + 1e-9) / (expm1(mean(x_rest)) + 1e-9))`, i.e. expm1 of the group means of log1p values |
| Detection rate | `pct_1`/`pct_2` rounded with R `round(x, 3)` | Unrounded fraction of cells > 0 |
| Filter timing | Pre: `min_pct` (max of both pcts), `min_diff_pct`, `logfc_threshold` filter features before the test, then `return_thresh` on `p_value`. The `find_all_cluster_markers.R` final filters are a separate step, `filter_all_markers` | Post: every threshold is applied to the ranked table after the test (`adjusted_p_value < adjusted_p_value_cutoff`, `avg_log2_fc > final_min_log2_fc` and `> logfc_threshold`, `pct_1 > min_pct` and `> final_min_pct_in_group`, `pct_1 - pct_2 > final_min_pct_difference`) |
| Direction | Both directions unless `only_pos=True` | Positive markers only |
| `min_pct` | 0.01 | 0.1 |
| `logfc_threshold` | 0.1 | 0.1 |
| `random_seed` | 1 (R `set.seed` + `sample` stream for `max_cells_per_ident`) | 42 (NumPy `default_rng` for `max_cells_per_ident`) |
| `min_cells_group` = 3 | Smaller identity is skipped with a warning, as Seurat does | Smaller selected group or rest raises `ValueError` |
| QC / Ensembl exclusion | In `filter_all_markers`: `exclude_qc_genes=True` (`^(?:MT-\|RPL\|RPS\|HSP(?!G))`, `MALAT1`; HSPG2 kept), `exclude_ensembl=True`, on `gene_id` | Built in: `exclude_qc_genes=True` (`MT-/mt-/RPL/Rpl/RPS/Rps/HSP/Hsp`, HSPG*/Hspg* kept, `MALAT1/Malat1`; on symbols with `gene_symbol_column`), `exclude_ensembl=False` |
| Method-only parameters | `features`, `min_diff_pct=-inf`, `only_pos=False`, `return_thresh=0.01`, `pseudocount=1.0`, `base=2.0`, `test='wilcox'` | `groups`, `adjusted_p_value_cutoff=0.05`, `final_min_log2_fc=0.25`, `final_min_pct_in_group=0.1`, `final_min_pct_difference=0.1`, `exclude_qc_genes=True`, `exclude_ensembl=False`, `top_n=None` |
| Output extras | With `filter_all_markers`: `marker_score` | `score` (Wilcoxon z), `pct_difference`, `marker_score`, `n_cells_group`, `n_cells_out_group` |
| Sample support (`sample_column`) | `n_samples_group`/`n_samples_out_group` over all cells of each side | Same columns over the retained cells (after optional subsampling) |
| `gene_symbol_column` | Appends `gene_symbol` | Appends `gene_symbol` and matches QC names on symbols |
| Validation | Wilcoxon: pinned Seurat 6.0.1 / presto 1.1.0 fixture (R 4.6.2; `tests/annotation/test_sc_find_all_markers_oracle.py`); `t`/`LR`: live Seurat 6.0.1 oracle (`tests/annotation/test_seurat_marker_tests_r_oracle.py`); R post-filter oracle (`tests/annotation/test_marker_post_filter_r_oracle.py`) | Synthetic behaviour tests; not a Seurat port |
| When to use | Reproducing Seurat `FindAllMarkers` / `find_all_cluster_markers.R`, or comparing with Seurat analyses | Python-native exploratory ranking with built-in post-ranking filters and symbol-aware QC exclusion |

Defaults shown are what `None` resolves to for each method; `logfc_threshold` and `min_cells_group` have the same default for both. Passing a parameter that belongs only to the other method raises `ValueError`. Shared parameters: `source`, `groupby`, `logfc_threshold`, `min_pct`, `max_cells_per_ident`, `random_seed`, `min_cells_group`, `sample_column`, `gene_symbol_column`.

`n_samples_group`/`n_samples_out_group` count samples with at least one cell in the group and in the rest. They are coverage descriptors only and never change the test or the p-values.

`filter_all_markers` applies to `route='seurat'` output and raises `ValueError` on a `route='scanpy'` table (`attrs['route'] == 'scanpy'`), whose thresholds are already applied after ranking. `marker_score = avg_log2_fc * (pct_1 - pct_2) * pct_1` has the same formula in both routes but inherits each method's own log2FC and detection definitions. `summarize_marker_consistency` accepts either table through its `cluster` and `gene_id` columns.

Set `leave_one_out=True` in `summarize_marker_consistency` to compare detection differences on fixed markers. Each eligible `sample_column` value receives equal weight. See [unit sensitivity](SAMPLE_INFERENCE.md#leave-one-unit-out).

`find_all_cluster_markers` runs the whole R script in one call (Seurat route, the script's filters, optional scran `scoreMarkers` and sample consistency, DotPlot and DoHeatmap data) and returns its eleven list elements in one dict; see API_REFERENCE.md.

Both methods require an explicitly declared natural-log1p normalized `source`, never modify the input, and are cell-level tests. Cells are not independent biological replicates; neither method is a sample-level condition DE test.

`tests/annotation/test_marker_methods.py` checks both methods value for value against the implementations that existed before they were merged into one function (`tests/data/marker_methods_reference.json`).

## Seurat `t` and `LR` tests

The replicated version is Seurat 6.0.1 (R 4.6.2, lmtest 0.9-40). `test` only exists for `route='seurat'`; the prefilters, fold change, detection rates, `max_cells_per_ident` downsampling, ordering, Bonferroni adjustment and `return_thresh` are the same as for the Wilcoxon test, only the p value changes. With `test='t'` or `'LR'`, `FindAllMarkers` runs one `FindMarkers` call per identity (Seurat's presto shortcut is Wilcoxon-only), which is what the port does.

- `test='t'` (Seurat `DiffTTest`): per feature `t.test(x = cells.1, y = cells.2)$p.value`, the Welch two-sample test of R `stats::t.test.default` on the log-normalised values (R's two-pass long-double `mean`/`var`, Welch-Satterthwaite degrees of freedom, `2 * pt(-|t|, df)` following R `nmath/pt.c`). A feature that is zero in all tested cells gives `p_val = NaN`, as in R, and is then dropped by `p_val < return_thresh`. A constant nonzero feature makes R's `t.test` stop with "data are essentially constant"; `FindAllMarkers` catches the error and skips the whole identity, and the port does the same with a `UserWarning`.
- `test='LR'` (Seurat `LRDETest`, no latent variables): per feature `glm(group ~ GENE, binomial)` against `glm(group ~ 1, binomial)` with `lmtest::lrtest`, i.e. `pchisq(2 * |logLik1 - logLik0|, df = 1, lower.tail = FALSE)`; the response is 1 for the rest cells (`Group2`). The port reimplements R 4.6.2 `glm.fit` (IRLS from `mustart = (y + 0.5) / 2`, logit clamps at `|eta| > 30`, deviance convergence `1e-8`, at most 25 iterations; non-convergence is not an error, as in R). A feature constant over the tested cells is aliased in R's pivoting QR, so both models coincide and `p_val = 1`.
- Deviation: Seurat's `latent.vars` covariates for `LR` are not supported.

Agreement with live Seurat 6.0.1 on synthetic data (five `FindAllMarkers` configurations, including `only_pos`, downsampling, `min_pct = 0`, all-zero and quasi-separated features): genes, clusters and row order identical; `p_value`/`adjusted_p_value` (Seurat `p_val`/`p_val_adj`) maximum relative difference 2.7e-14 (`t`) and 2.6e-12 (`LR`); `avg_log2_fc` 7.4e-14 (summation order of R `rowSums`); `pct_1`/`pct_2` identical.

## Conserved markers: `find_conserved_markers`

`sc_markers.find_conserved_markers(data, *, source, groupby, group, grouping_column, reference=None, test='wilcox', features=None, logfc_threshold=0.1, min_pct=0.01, min_diff_pct=-inf, only_pos=False, max_cells_per_ident=None, random_seed=1, min_cells_group=3, pseudocount=1.0, base=2.0, gene_symbol_column=None)` ports Seurat 6.0.1 `FindConservedMarkers(object, ident.1 = group, ident.2 = reference, grouping.var = grouping_column)` with its default `meta.method = metap::minimump`.

- Within each level of `grouping_column`, the `group` cells (one or several `groupby` labels) are compared with the `reference` cells of that level, or with all other cells of the level when `reference=None`, using the same Seurat `FindMarkers` port and `test` choices as above. There is no `return_thresh`.
- Levels are visited in R's `names(sort(table(grouping)))` order: ascending cell count, ties in level order (categorical categories including unused ones, otherwise sorted strings).
- A level is skipped with R's warning if a `group` label is absent from it, if it has fewer than `min_cells_group` `group` cells, or if a `reference` label is absent. A level with no other cells, a reference side below `min_cells_group`, or a `t` test on constant data raises `ValueError`, because the R function stops there.
- Only features returned for every tested level are kept, in the order of the first tested level.
- Output columns: `gene_id`, then per level `L` the block `L_p_value, L_avg_log2_fc, L_pct_1, L_pct_2, L_adjusted_p_value` (Seurat's `L_p_val`, `L_pct.1`, `L_pct.2`, `L_p_val_adj`), then `max_p_value` (row maximum of the level p values; Seurat `max_pval`) and `minimump_p_value` (Seurat `minimump_p_val`).
- `minimump_p_value` is `pbeta(min p, 1, k) = 1 - (1 - min p)^k` over the `k` non-missing level p values (metap 1.14 `wilkinsonp(p, r = 1)`; reimplemented in Python, no R at run time). It is NaN when fewer than two p values are valid; metap returns `NA` there.
- Rows are ordered by `minimump_p_value` (stable, NaN last). With only one tested level the two combined columns are omitted and R's warning "Only a single group was tested" is issued.
- Deviations from R: the cell identities are matched as (label, level) pairs rather than R's pasted `paste(ident, level, sep = "_")` strings, so labels containing `_` cannot collide. Missing values in `groupby`/`grouping_column` are rejected. A level whose prefilters leave no feature gives an empty result with a warning.

Agreement with live Seurat 6.0.1 / metap 1.14 (six configurations: Wilcoxon, `t` with a reference and two `group` labels, `LR` with downsampling, an unused factor level and a missing identity, a single tested level, `min_pct = 0`): genes, row order, tested levels and skip warnings identical; maximum relative differences: per-level p values 1.5e-12, `max_p_value` 1.3e-12, `minimump_p_value` 3.5e-14, `avg_log2FC` 3.3e-14; detection rates identical.

## References

Hao Y, Stuart T, Kowalski MH, et al. Dictionary learning for integrative, multimodal and scalable single-cell analysis. Nat Biotechnol 42, 293-304 (2024). doi:10.1038/s41587-023-01767-y

Wolf FA, Angerer P, Theis FJ. SCANPY: large-scale single-cell gene expression data analysis. Genome Biology 19, 15 (2018). doi:10.1186/s13059-017-1382-0

Dewey M (2026). metap: Meta-Analysis of Significance Values. R package version 1.14. https://CRAN.R-project.org/package=metap

Seurat 6.0.1 sources relied on: `R/differential_expression.R` (`FindAllMarkers`, `FindConservedMarkers`, `FindMarkers.default`, `PerformDE`, `DiffTTest`, `LRDETest`). R 4.6.2 sources: `stats::t.test.default`, `nmath/pt.c`, `stats::glm.fit`, `stats/src/family.c`, `nmath/dbinom.c`, `main/summary.c` (mean). lmtest 0.9-40 `lrtest.default`; metap 1.14 `minimump`, `wilkinsonp`.

See also [MARKER_ANNOTATION_WORKFLOW.md](MARKER_ANNOTATION_WORKFLOW.md) and [MARKER_SIMILARITY.md](MARKER_SIMILARITY.md).
