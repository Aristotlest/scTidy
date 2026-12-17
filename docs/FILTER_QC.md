# filter_qc: descriptive cell filtering

This module implements only filter_qc. It does not implement preview_qc, doublet detection or normalize, and does not port the old Scanpy API. It applies fixed-threshold or MAD rules to QC metrics that the user provides explicitly. This is descriptive QC, not a formal statistical test, a quality probability or a doublet call; the results should not be read as significance.

## API

```text
filter_qc(data, *, method='mad', thresholds=None, qc_columns=None,
          batch_column='sample_id', n_mads=4, directions=None, log_columns=None,
          min_cells=3, missing='drop', overwrite=False, inplace=False,
          return_type='object', min_diff='auto')
```

Import `filter_qc` from `sc_qc_filter`; the object method is `obj.filter_qc(...)`.

Native AnnData input returns AnnData, and sctidy_object input returns sctidy_object. `sctidy_object.filter_qc` forwards to the same implementation through a local import. By default an independent subset is returned; `inplace=True` returns the original input. In-place mode on the wrapper replaces `_adata` with the prepared subset. Native AnnData keeps its object identity and updates the cell axis through AnnData `_inplace_subset_obs(mask)`. This in-place path depends on a private AnnData API and must be checked continuously by targeted compatibility tests. Ordinary parameters, the candidate object and the report are all completed before the in-place commit. There is no promise of transactional rollback for exceptions from arbitrary resources or custom objects.

Filtering reads only obs. It does not read expression matrix values, does not load backed/lazy data, and does not compute QC, dimensionality reduction or graphs. Backed/lazy objects are rejected by default. In-place views are rejected; non-in-place views produce an independent result. All original features are kept. X/layers select only cell rows, obsm/obsp are subset on the cell axis, varm/varp stay complete, and raw selects only cells without trimming raw features. obs/var categorical levels and ordinary nested metadata are kept and isolated. Old graphs become induced graphs, and inherited uns analysis results should be re-evaluated; a filtering call that removes cells from an object holding such results issues one UserWarning naming them. Keeping zero cells is a valid output.

## Rules

`method='fixed'` requires a non-empty `thresholds={metric: (lower, upper)}`. The metric order is kept. A bound may be None on one side but not on both. Bounds must be finite real and non-bool, and lower must not be greater than upper. Both ends are inclusive: only values strictly less than lower or greater than upper are outliers. fixed requires `qc_columns`, `directions` and `log_columns` all to be None. `n_mads` and `min_cells` are still checked for type/range but do not affect fixed-threshold decisions; both apply only to MAD. The optional batch is used only to summarize by actual batch; all batches use the same fixed rule.

`method='mad'` requires `thresholds=None`. The default metrics are `nFeature_RNA`, `nCount_RNA` and `pct_mt`; for spatial spots (`uns['sctidy']['assay'] == 'Spatial'`) they are `nFeature_Spatial` and `nCount_Spatial` only, as in the R entry points below (`flag_sc_qc` uses the same defaults). A count name of the other assay that obs lacks raises and names the assay's metrics. Batches come from `batch_column`, by default `'sample_id'`, so the default bounds are per sample, the same as `preview_qc_mad` and `run_qc_report` show; a missing column raises and names it (pass `batch_column=None` for one pooled batch or the column that labels the samples). No other column is used. If a requested metric is missing and is an old name from before 2026-11-25 (for example `total_counts`), the error message gives the new name (for example `nCount_RNA`); old names are not aliases. Explicit qc_columns must be a non-empty sequence of unique strings. The selected obs metrics must be real numeric, not bool/complex. NaN is missing; positive and negative infinity are rejected. By default the first two count metrics use `both` and the others use `higher`. directions may be a single scalar or a dict that covers all metrics exactly. log_columns by default applies log10(x+1) only to the selected count metrics; explicit values must be a subset of the selected metrics. A transformed column with non-missing values <= -1 is rejected. The transform is R `log10(x + 1)`: the C library log10 is called element by element (bit-identical to R; numpy vectorized log10/log1p differs in the last digit and would flip cells that lie exactly on the threshold). flag_sc_qc uses the same transform and bound function.

MAD is computed separately for each batch and each metric on non-missing values. If the number of valid values is less than `min_cells`, an explicit error is raised; the batch is not dropped silently and there is no fallback to a pooled cutoff. The evaluated bounds are median ± `nmads * (1.4826 * median(abs(x - median)))` (same order of operations as R `nmads * mad()`), using one side or both sides according to direction. Values strictly beyond a bound are outliers; values on the bound are kept. On the log scale the raw cutoff is back-transformed with `10**t - 1` and may overflow to infinity; disabled bounds are recorded as infinity. MAD=0 gets no epsilon and no pooling: the real collapsed cutoff is recorded and a sensitivity warning is issued.

`min_diff` sets a minimum distance of a bound from the median, on the evaluation scale, as scuttle `isOutlier(min.diff)`: the bounds are median ± `max(min_diff, nmads * 1.4826 * MAD)`. The default `'auto'` uses 1 percentage point for `pct_mt` (when it is selected) and nothing for the other metrics. This is an intentional deviation from the scuttle default (`min.diff=NA`): in single-nucleus data most nuclei have `pct_mt` near 0, the MAD is about 0 and the plain upper cutoff falls to 0-0.2 %, which removed 16 % of the nuclei of a fetal-kidney snRNA study (up to 47 % in samples with MAD = 0). On seven single-cell kidney studies the floor left the fraction removed by `pct_mt` unchanged to one decimal (0.9-9.5 %), while on that snRNA study it fell from 17.2 % to 0.2 %. `min_diff=None` keeps the plain MAD bounds (the scuttle default, used by the R comparisons); a dict `{metric: value}` (finite, >= 0, selected metrics only) sets it per metric. Each widened bound is marked `min_diff_applied` in the thresholds table, a batch whose bound was widened does not count towards the MAD=0 warning, and one UserWarning per metric gives the number of batches (merged across samples for a sample dict). The bounds, strict comparison and removal of missing values were cross-checked against R `run_qc_report.R` (scuttle::isOutlier) with and without batch, on log and raw scales, and on cells exactly at the threshold and 1 ulp beyond it, and they agree (see the next section). ±Inf in non-log metrics, which R allows, is rejected here.

`missing='drop'` (default) excludes missing values with the reason `missing:metric`. `keep` does not exclude because of missingness but records the missing reason fully. `error` fails before committing as soon as a missing value is found. Missing values are never counted as outliers, never filled with zero, and the original metrics are not modified. A cell is excluded if any valid metric exceeds its lower/upper bound.

## Report and metadata

The latest report is written to `result.adata.uns['sctidy']['qc_filter']` with schema 1. If a record exists, `overwrite=True` is required; a non-dict sctidy root is rejected even with overwrite. Other root/sources/defaults/qc/uns keys are kept, and no redundant `qc_pass` obs column is written. The report contains:

- `config`: the actual options, saveable to h5ad, plus n_before/n_kept/n_removed; None is not written.
- `thresholds`: one row per metric and batch. It stores the native batch value, metric, raw/log10p1 scale, direction, valid/missing n, the evaluated median/MAD/bounds, the raw bounds, `min_diff` (0 when none) and `min_diff_applied` (the bound is median ± min_diff). For fixed, median/MAD are NaN. `config['min_diff']` stores the resolved `{metric: value}` for MAD.
- `cells`: the index is all original cell IDs (named cell_id). It stores the original batch/metric values, keep, outlier for valid values, has_missing and semicolon-joined reasons, and includes checkable per-metric lower/upper/missing flags.
- `summary`: before/kept/removed for each observed batch. Without grouping the batch value is `all_cells`. Real batch values are not converted to strings; unused category levels are kept only in obs and do not enter summary.

If a selected percentage metric has a matching `pct_{mt,rb,hb}_unknown` with positive values, one notice is issued: the confirmed-member percentage is a lower bound because unknown counts are not excluded automatically, and you can set a separate fixed threshold on the unknown metric. calculate_qc, annotation or inference of the metric source are never called automatically. Duplicate, blank or invalid-type input column names and metric/report column conflicts are all rejected explicitly. Report metrics are always stored as prefixed fields so they do not overwrite control columns.

## Synthetic example

A complete runnable example: create small synthetic counts, specify a fixed rule explicitly, and check the thresholds, the removed cells and the summary. It does not access the reference database or real data.

```python
import numpy as np
import pandas as pd
from anndata import AnnData
from sctidy.qc.filtering import filter_qc

x = np.array([[1, 2], [2, 3], [0, 1]], dtype=np.int32)
a = AnnData(x, obs=pd.DataFrame({'nFeature_RNA': [2, 2, 1],
                                 'nCount_RNA': [3, 5, 1]},
                                index=['c1', 'c2', 'c3']))
r = filter_qc(a, method='fixed', thresholds={'nCount_RNA': (2, None)})
assert r.n_obs == 2
assert r.obs_names.tolist() == ['c1', 'c2']
report = r.uns['sctidy']['qc_filter']
assert report['cells'].loc['c3', 'keep'] == False
assert report['thresholds'].loc[0, 'raw_lower'] == 2
assert report['summary']['removed'].sum() == 1
```

## R run_qc_report.R entry point

```text
preview_qc_mad(data, *, qc_columns=None, batch_column='sample_id', n_mads=4, directions=None,
                  log_columns=None, min_diff='auto')
filter_qc_mad(data, *, qc_columns=None, batch_column='sample_id', n_mads=4, directions=None, log_columns=None,
                 return_table=True, fixed_thresholds=None, overwrite=False, inplace=False, min_diff='auto')
run_qc_report(data, *, sample_name='sample', qc_columns=None, batch_column='sample_id', n_mads=4,
                     directions=None, log_columns=None, scatter_x=None, scatter_y=None,
                     facet_column=None, fixed_thresholds=None, overwrite=False, min_diff='auto')
```

`None` defaults follow the object's assay (`uns['sctidy']['assay']`):

| Assay | `qc_columns` | `directions` | `log_columns` | `scatter_x`, `scatter_y` |
| --- | --- | --- | --- | --- |
| RNA (R defaults) | `nFeature_RNA`, `nCount_RNA`, `pct_mt` | `both`, `both`, `higher` | `nFeature_RNA`, `nCount_RNA` | `nCount_RNA`, `nFeature_RNA` |
| Spatial | `nFeature_Spatial`, `nCount_Spatial` | `both`, `both` | `nFeature_Spatial`, `nCount_Spatial` | `nCount_Spatial`, `nFeature_Spatial` |

A spot pools several cells, so its mitochondrial fraction follows the tissue region rather than marking a damaged cell; spatial spots are therefore not removed on `pct_mt` unless it is selected in `qc_columns` or `fixed_thresholds`. The `run_qc_report` overviews still show the `pct_mt` distribution of spots (no cutoff) and the `pct_mt` scatter. With explicit `qc_columns`, `directions=None` uses `both` for `nCount_*`/`nFeature_*` and `higher` for the other metrics, and `log_columns=None` the `nCount_*`/`nFeature_*` metrics among them. A count name of the other assay that obs lacks (`nCount_RNA` on a Spatial object, or `nCount_Spatial` on RNA) raises and names the assay's metrics; a `{sample_id: object}` mapping whose samples mix RNA and Spatial raises.

All three live in `sc_qc_filter`. Their defaults are the same as R except for `min_diff='auto'` (the `pct_mt` floor described above; `min_diff=None` reproduces R) and naming (R preview/report default to `batch_column='orig.ident'`, Python uses `'sample_id'`, also for `filter_qc_mad`, and never copies `orig_ident` to `sample_id` automatically). They read existing obs metrics; the R script itself does not compute them. When `qc_columns` (or the `run_qc_report` scatter axes) include `nCount_<assay>`, `nFeature_<assay>` or `pct_mt` and obs lacks them (for example a processed AnnData from a public repository), they are computed from the registered raw counts: the per-cell count sum, the number of detected genes, and the percentage of counts in genes whose feature ID (or, when no ID matches, gene-symbol column) starts with `MT-`, or `mt-` when only those exist. With neither kind or both, or without a registered counts source, the step raises and names the call to make (`add_qc_metrics(source=..., species=...)`). The step prints what it computed (one line for a mapping); the result keeps the columns and records them, the counts source and, for `pct_mt`, the species, pattern and number of genes in `uns['sctidy']['qc_filter']['config']['computed_qc_columns']`. The input is unchanged, except with `filter_qc_mad(inplace=True)`, which keeps them. Other metrics (`pct_rb`, `pct_hb`) are never computed here. The decision engine is `filter_qc(method='mad', missing='drop')`, but without min_cells: when a metric is fully missing in a batch, those cells are removed (R: scuttle missing→TRUE) and no error is raised. `directions` of length 1 is recycled (a string counts as length 1). Duplicate `log_columns` (R would take the log repeatedly) and column names that clash with qc_table (`cell_id`, `is_outlier`, `outlier_*`, `missing_*`) are rejected explicitly.

- `preview_qc_mad` returns a DataFrame instead of printing. One row per metric × batch (batches in order of first appearance; `all_cells` without batch), with columns metric, direction, scale (`log10(x+1)`/`raw`), batch, min/median/mean/max (non-missing original values; mean uses R's long-double algorithm), lower/upper (R display scale: `10^t - 1` for log metrics, ±inf on a disabled side), lower_n/upper_n (Int64), missing, eval_lower/eval_upper. A fully missing batch gives NaN/NA, matching the NA that R prints.
- `filter_qc_mad` returns `{'obj_filtered', 'qc_table', 'outlier_cells'}` by default; `return_table=False` returns only the object. The qc_table columns are cell_id (R: `cell`), the QC columns (including the batch column, de-duplicated), `outlier_<m>` (beyond the MAD bound or missing), `missing_<m>` and `is_outlier`, in input row order; outlier_cells is a list. The object carries a `uns['sctidy']['qc_filter']` audit (an existing one needs `overwrite=True`). An error is raised when all cells are removed (R Seurat subset reports No cells found). With `inplace=True` the decision is made read-only first and then committed.
- `run_qc_report` returns a dict with the same keys as the R list: sample_name, params (qc_cols, batch_col, nmads, directions as given or resolved, log_cols, fixed_thresholds, min_diff: the resolved `{metric: value}`, `None` with fixed thresholds), obj_filtered (a `sctidy_object` for one object, AnnData included; a `sctidy_dict` for a `{sample_id: object}` mapping; all obs columns kept), qc_table, outlier_cells, summary_table, metric_summary_table (n_outliers including missing, missing_cells, valid_cells, valid_outliers, fraction; counts are int), batch_summary_table (None without batch; factors in level order, characters in C/code-point order, numbers ascending, as in dplyr group_by), plots (plotnine: scatter/violin/density, generated by `sc_qc_plotting`, and `before`/`after` dicts of `plot_qc_overview` figures: `'all'` pooled as in R plus one per sample). The input is unchanged. R's `verbose` printing and the output_directory/prefix/save_plot/save_table/size parameters are not provided (no implicit file writing); when needed, call preview_qc_mad explicitly and save the results yourself.
- Known differences from R: R `summary_table$removed_fraction` is always `1/total_cells`, because inside the tibble `length(outlier_cells)` refers to the just-created one-row column. Python outputs `outlier_cells / total_cells` (consistent with R's batch summary). The long table for the violin/density plots is metric-major (R pivot_longer is cell-major); the cell order within each metric is the same, so the plots do not differ. For character batches the facet order of the plots is code-point order, which equals ggplot2's ordering in R under `LC_COLLATE=C` (other locales may differ). The density plot gives every panel its own x axis (R's `facet_grid(metric ~ batch)` shares x down a batch column, so small-valued metrics are squeezed); the batches of one metric share its x range. Metrics with a long tail (values beyond max(Q3 + 3 IQR, cutoffs) plus 5%, often nCount/nFeature) have their x axis cut there in the density plot and the before/after overviews; the curves use all cells, and the caption or x label gives the number of cells beyond the axis. This is display only.

R oracle: `tests/qc/test_seurat_qc_report_r_oracle.py` (legacy Rscript --vanilla, sources the unmodified script; the synthetic Seurat object contains MT-/RPS/RPL genes, zero-count cells, a fully missing batch, and cells exactly on the threshold).
