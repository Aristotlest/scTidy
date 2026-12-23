# Marker similarity

```python
from sctidy.annotation.marker_similarity import compare_marker_sets
result = compare_marker_sets(query, reference, background=common_tested_genes,
                             adjusted_p_value_cutoff=0.01, min_fraction=0.25, top_n=10,
                             min_shared_genes=3)
```

This is a **descriptive similarity** between two marker tables. It does not annotate cells automatically, does not return p values/FDR, and does not make inferences about patients, cell replicates or origin. It does not call ORA, does not modify the input, does not save files and does not plot.

## Input and background

Both sides are pandas DataFrames. The required canonical columns are `cluster, gene_id, adjusted_p_value, pct_1, pct_2, avg_log2_fc`, the same names as the output columns of `find_all_markers(route='seurat')`, so that output can be passed in directly. Extra metadata does not enter the calculation and is not modified. Column names are never guessed. Tables from other sources must be renamed explicitly to the column names above by the caller. The two methods define the values differently (see [MARKERS.md](MARKERS.md)), so state which method was used when comparing. If you pass only a top-truncated table, you must disclose it; it cannot be called a complete marker set.

`cluster/gene_id` are non-empty strings; literal `NA` and `001` are kept as they are. A duplicate `cluster×gene_id` on either side is rejected immediately (even if it would be filtered out later). Numeric fields must be real numbers; adjusted_p_value/pct_1/pct_2 are in [0,1], and avg_log2_fc allows negative values and a valid 0. bool, complex, Inf and numeric strings are rejected. Rows with numeric NA are excluded, the support table gives the reason field by field, and nothing is filled with 0.

`background` must be given explicitly as a finite collection with a length, containing the **genes that could be tested in both marker runs**. IDs are non-empty strings; duplicates are removed; matching is exact, with no case or species conversion. A single string, a dict or a generator without a length is rejected. The caller is responsible for the source of the background; the function cannot verify the real tested-gene source. The union of markers is never presented as the background, and the background is not used as a denominator for inference. The background restriction is applied first, then filtering by strict `p_val_adj < adjusted_p_value_cutoff` and `pct_1 > min_fraction`; no extra positive-FC filter is added.

## Definitions and limits

Every original query group × reference group pair is output, and groups that are empty after filtering are kept. Queries are in order of first appearance. Within each query, rows are sorted by composite descending with NA last, and ties keep the order of first appearance of the reference. An empty input table (zero original groups) gives a zero-row Cartesian result that still has the fixed columns.

- `jaccard_raw = intersection / union`. One side empty or a zero intersection is a valid 0; both sides empty is NaN with `jaccard_reason=both_empty`.
- `spearman` uses SciPy `spearmanr`, first matching the avg_log2_fc of common genes by gene_id key; `weighted_raw = spearman × common/min(query_size,reference_size)`. When common < `min_shared_genes` (default 3, must be a positive integer), `weighted` is 0 and `spearman` is NaN with reason `shared_below_minimum`; this must not be read as support for zero correlation. When the FC of common genes is constant on either side, `spearman` is NaN and `weighted` is 0 (R `cor()` gives NA for a constant vector, and the helper keeps 0), with reason `constant_common_log2fc`. Other non-finite rho values become 0 with reason `nonfinite_correlation`. Real negative and zero correlations are kept.
- `top_match_raw`: sorted by `abs(pct_1-pct_2)` descending; ties keep the original input order of each side (stable), and the first top_n are taken. The size of the intersection of the two top sets is divided by the **fixed top_n**, not by the actual set size. Default 10; an empty set gives 0.
- `jaccard/weighted/top_match` are each rounded to 3 digits first, and then the mean of the three is rounded to 3 digits to give `composite_score`. If any term is NA, composite is NA; NA values are not dropped before taking the mean.

`composite_score` is an equal-weight ranking heuristic, not a calibrated probability or an inferential statistic. Report `jaccard`, `weighted` and `top_match` alongside it.

Rounding uses NumPy ties-to-even; the three raw terms are provided for audit. The reference is lines 3–77 of `r_scripts/havent_revised/marker_similarity_.R`. Its formulas are kept, but the behaviour for keeping empty groups and for invalid values is explicitly corrected. No R oracle was run, and there is no claim of bit-identical R/Python results. Non-tie primitive tests use an absolute tolerance of 1e-12. Rounding to 3 digits may differ by 0.001 between implementations near decimal half values/floating-point neighbours (including composite); check against the raw values, and do not use this tolerance to hide a change of definition.

## Return value

A plain named dict:

- `statistics`: pair, the size of each side, intersection/union, top_intersection, spearman, the reasons of the two components, the three raw terms, the three rounded terms and composite_score. intersection is also the common support count, so no duplicate column is added.
- `support`: for each original input row, side, row_position (0-based position, not the original index), cluster, gene_id, in_background, included and reason. Several exclusion reasons are joined by semicolons.
- `parameters`: the actual thresholds, top_n, min_shared_genes, the de-duplicated background size and the unverified source declaration, the formulas, directions and rounding rules.
- `diagnostics`: raw/background/filtered counts from group_counts, pairs, estimated_working_mib and a note on the budget.

## Scale and validation

Suitable only for small marker tables. Combined input is at most 1,000,000 rows; the background is at most 1,000,000 input IDs; the Cartesian product is at most 100,000 pairs. Inputs over the limits are rejected before results are copied/built. Additional estimate: deep memory of the canonical columns × 4 + 512 bytes per input row + 2048 bytes per pair, which must not exceed 512 MiB (1 MiB=2²⁰ bytes). This is an up-front estimate of working/output memory, **not a hard RSS limit**. It does not cover unrelated metadata, the interpreter, SciPy internal overhead or all Python object overhead; the original tables are already allocated by the caller. It cannot be relied on for strict memory isolation.

Synthetic tests: `tests/annotation/test_marker_similarity.py`. They include a direct oracle from mature SciPy, known worked examples, strict boundaries/NA/background counts, empty groups, constant/negative/zero correlation, feature reordering, stable top, the fixed denominator, rounding and sorting, rejection of invalid input, the up-front budget, unchanged input/no IO, and two incremental inventory checks.

Notebook: `notebooks/marker_similarity_validation.ipynb`, linear synthetic validation only, actually executed with the main interpreter. The real signature for EMT signed-z, and the signature/direction/ties/finite-sample semantics of EMT KS, are still separate open gaps. They are not implemented in this function, and using this function does not need to wait for them.
