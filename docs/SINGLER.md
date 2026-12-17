# Native SingleR 2.16.0 single-reference annotation (batch 8)

```python
from sctidy.annotation.singler import run_singler

run_singler(data, reference, *, label_column, source=None, reference_source=None,
            groupby=None, de_method='classic', de_n=None, quantile=0.8,
            fine_tune=True, tune_threshold=0.05, prune=True, aggr_ref=False,
            features=None, return_type='query', key_added='singler',
            overwrite=False, inplace=False, max_dense_bytes=268435456)
```

A native Python port of the single-reference path of Bioconductor SingleR
2.16.0, i.e. `SingleR(test, ref, labels, de.method = "classic" | "wilcox", ...)` =
`trainSingleR()` + `classifySingleR()`, including classic marker choice
(`getClassicMarkers`), Wilcoxon (AUC) marker choice (scrapper 1.8.0
`scoreMarkers`), Spearman scores from scaled ranks, the per-label
quantile, fine-tuning, `pruneScores` and cluster mode (`clusters=`). The
arithmetic is taken from the installed R code and from the C++ libraries that
SingleR calls through assorthead 1.8.0 (singlepp 3.2.0,
singler_classic_markers 0.2.0, scran_markers 0.4.0, scran_blocks 0.1.4,
topicks 0.2.2, quickstats 0.2.1,
tatami_stats 3.1.0, scran_aggregate 0.4.1). No R runtime is used; R is only
the test oracle. Licences and ported files: `licenses/singler/NOTICE.md`.

Reference: Aran D, Looney AP, Liu L, et al. Reference-based analysis of lung
single-cell sequencing reveals a transitional profibrotic macrophage. Nat
Immunol 20, 163-172 (2019). doi:10.1038/s41590-018-0276-y

## Inputs

* `data` (query) and `reference`: AnnData or `sctidy_object`, in memory.
* `source` / `reference_source`: `'X'`, `'raw'` or `'layer:<key>'`, always
  explicit. Both must already be log-expression values (for example
  log-normalised counts), as SingleR expects. Dense or CSR/CSC storage.
* `label_column`: reference obs column; strings or integers (integers become
  their decimal strings, as R `as.character`). Missing labels drop those
  reference cells, as `trainSingleR` does.
* `groupby`: optional query obs column used as R `clusters`. The query
  log-expression is summed per group (`scrapper::aggregateAcrossCells`, sums
  in cell order) and each group is annotated once; cells receive their group's
  labels and scores. Group order: categorical levels (unused levels dropped)
  or sorted values, as R's factor conversion.

## Upstream -> scTidy names

| SingleR 2.16.0 | scTidy | Notes |
| --- | --- | --- |
| `test` | `data` + `source` | explicit log-expression matrix |
| `ref` | `reference` + `reference_source` | explicit log-expression matrix |
| `labels` | `label_column` | reference obs column |
| `clusters` | `groupby` | query obs column |
| `de.method` | `de_method` | `'classic'` or `'wilcox'` (`'t'` not ported) |
| `de.n` | `de_n` | `None` = `round(500 * (2/3)^log2(n_labels))` (classic) or 10 (wilcox) |
| `quantile` | `quantile` | |
| `fine.tune` | `fine_tune` | |
| `tune.thresh` | `tune_threshold` | |
| `prune` | `prune` | `pruneScores` defaults: `nmads = 3`, `min.diff.med = -Inf`, `min.diff.next = 0` |
| `aggr.ref` | `aggr_ref` | only `False` |
| `restrict` | `features` | not ported (must be `None`) |
| `num.threads`, `BNPARAM`, `BPPARAM` | - | single-threaded; singlepp's own exact neighbour search is replaced by exhaustive distances (same order statistics) |
| result `scores` | obsm `<key>_scores`; predictions `scores.<label>` | initial (non-fine-tuned) scores, columns in label order |
| result `labels` | obs `<key>_labels`; predictions `labels` | |
| result `delta.next` | obs `<key>_delta_next`; predictions `delta_next` | |
| result `pruned.labels` | obs `<key>_pruned_labels`; predictions `pruned_labels` | NaN where R has `NA` |
| `metadata(result)$de.genes` | record `markers` (`label`, `versus`, `rank`, `gene`) and `n_markers` | `n_markers[i, j]` = number of genes up in label i versus j |
| `metadata(result)$common.genes` | record `marker_genes` | marker union in query gene order |

## Outputs

`return_type='query'` (default) returns the query, copied unless
`inplace=True`, with:

* obs `<key>_labels` (categorical over the label order),
  `<key>_pruned_labels` (only with `prune=True`; NaN = pruned) and
  `<key>_delta_next` (float; NaN for a single-label reference);
* obsm `<key>_scores`: cells x labels DataFrame of the initial scores;
* `uns['sctidy']['annotation']['run_singler'][key]`: an h5ad-safe record with
  `method` (`singler_2.16.0_classic_v1` or `singler_2.16.0_wilcox_v1`), `singler_version`, every parameter,
  `de_n_used`, `label_order`, `label_sizes`, reference-cell and gene counts,
  `marker_genes`, the `n_markers` matrix and, when it has at most 50 000 rows,
  the `markers` table (`markers_stored` says whether it was kept). Cluster
  mode adds `groupby` and `group_order`.

`'predictions'` returns one DataFrame (rows = cells, or groups with
`groupby`) with `labels`, `pruned_labels`, `delta_next` and
`scores.<label>`; nothing is written. `'both'` returns
`{'query': ..., 'predictions': ...}`. Existing outputs under `key_added`
require `overwrite=True` (stale owned columns are replaced). Neither input is
otherwise modified and nothing is saved.

## Reproduced behaviour

* **Genes.** The query is restricted to reference genes; reference genes with
  a missing value in any reference cell are dropped (`check.missing = TRUE`);
  the common genes keep the query order. "no common genes between 'test' and
  'ref'" is raised as in R.
* **Labels.** `sort(unique(labels))` in the C locale (Python code-point order).
* **Classic markers.** Per-label medians (quickstats: even counts give
  `upper + (lower - upper) * 0.5`); for each ordered pair the genes with the
  largest strictly positive median difference, ties broken by reference row
  order, `de_n` per pair (`std::round` of the default formula, halves away
  from zero). Diagonal pairs are empty.
* **Wilcoxon markers** (`de_method='wilcox'`). As `.get_genes_by_de`, which
  calls `scrapper::scoreMarkers(ref, labels, all.pairwise = de.n,
  compute.auc = TRUE, top.index.only = TRUE)` (scran_markers
  `score_markers_best`, one block, threshold 0): for each gene and ordered
  label pair the AUC of label i over label j, from the sorted non-zero values
  with zeros counted as one tied block and ties scored 0.5
  (`compute_pairwise_auc`). The U statistic is exact; it is divided as the
  single-block weighted mean does, `(U / (n_i n_j / (w_i w_j))) / (w_i w_j)`
  with scran_blocks variable weights `w = min(n / 1000, 1)`, so every AUC is
  bit-identical to scrapper. Each pair keeps the `de_n` (default 10) genes
  with the largest AUC strictly above 0.5, ties broken by reference row order
  (topicks queue, `keep_ties = false`).
* **Scores.** The marker union (sorted by query position) is converted to
  scaled ranks per cell (tied values share their mean rank; centred; scaled
  by `0.5 / sqrt(sum of squares)`, or all zero for a constant vector). The
  Spearman correlation with each reference cell is `1 - 2 * L2`, clamped to
  [-1, 1], with L2 summed in marker order. Each label's score is the
  correlation at quantile `quantile` of its reference cells, from
  `(n - 1) * (1 - quantile)` with singlepp's interpolation.
* **Labels without fine-tuning.** First maximum; `delta.next` = top score
  minus the best other score.
* **Fine-tuning.** Labels within `tune_threshold` of the top score stay in use;
  scores are recomputed on the insertion-ordered union of the markers between
  the labels in use until the set stops shrinking or one label is left;
  `delta.next` comes from the last round. Stored scores stay the initial ones.
* **Pruning.** `delta` = assigned score minus the row median of the scores
  (quickstats median); per label among cells with `delta.next >= 0`, cells
  with `delta < median - 3 * mad` are pruned (R `median`/`mad`, constant
  1.4826). Cells whose keep flag is NA (single-label reference) are not
  pruned, as R ignores NA in the subassignment.

## Not ported (raise)

* `de_method='t'` (`NotImplementedError`): Cohen's d markers of
  `scrapper::scoreMarkers` are not ported (`sctidy/annotation/_scran_markers.py`
  ports scran 1.34 `scoreMarkers`, a different code base).
* `aggr_ref=True` (`NotImplementedError`): `aggregateReference` uses scrapper
  k-means, which is not R `kmeans`.
* `features` / R `restrict` (`NotImplementedError`).
* Multiple references (`combineRecomputedResults`), celldex downloads, and
  `check.missing` options other than R's defaults. scTidy is stricter: an
  infinite reference value or a non-finite query value in a marker gene raises.

## Precision and validation

`tests/annotation/test_singler_r_oracle.py` runs the real `SingleR()` (R 4.6.2,
SingleR 2.16.0, `LC_COLLATE=C`) on fixed-seed synthetic data with seven
labels (one with three cells, one with a single cell) in 13 configurations:
default, `de_n=7`, no fine-tuning, character and factor `clusters`, tied
log-count data, multi-round fine-tuning (`tune_threshold=0.3`, `quantile=0.55`),
`quantile=1` and `0`, missing labels plus a reference gene with NaN plus
query-only genes in shuffled order, `de_n=0`, a single-label reference and
`dgCMatrix` input. Markers per label pair (sets and order), marker union,
labels, pruned labels and cluster names match exactly in all configurations;
pruning is active in the default and tied-data cases. For dense R input,
scores and `delta.next` are bit-identical. For `dgCMatrix` input singlepp uses
an algebraically equal sparse L2 formula; the difference is at most
1e-13 absolute (observed 2.6e-15). A separate check confirms the default
marker number against `getClassicMarkers` for 2 to 14 labels.

`de_method='wilcox'` is checked in seven further configurations (default
`de_n`, `de_n=25`, tied log counts with `de_n=40`, `dgCMatrix` input, the
missing-label/NaN-gene/shuffled-query case, character clusters without
fine-tuning, and three labels of 1100, 1001 and 40 cells so that both weight
branches are used): markers, labels and pruned labels identical, dense scores
and `delta.next` bit-identical. Every pairwise AUC of the continuous, tied and
large-label data equals `scrapper::scoreMarkers(all.pairwise = TRUE)` bit for
bit.

Real-data feasibility (ifnb, GSE96583 batch 2): reference = all 12 315 ctrl
demuxlet singlets with their published labels (8 types), query = 2000 stim
singlets drawn with `numpy.random.default_rng(20261129)` without replacement,
12 472 Ensembl genes detected in at least 10 used cells, log1p(count / total *
1e4). Python 28.6 s single-threaded; R `SingleR` 41.5 s on dense and 22.3 s
on `dgCMatrix` input. Against R on dense input: identical markers, labels and
pruned labels (16 pruned), score and `delta.next` differences 0; against
`dgCMatrix` input: identical discrete outputs, differences at most 8.2e-15.
Labels agree with the published stim annotation for 89.2% of the query cells.

Locale: R sorts labels and cluster names with the session collation. Outside
the C locale (for example `en_US.UTF-8`), labels differing only in case or
punctuation can be ordered differently from scTidy's code-point order. This
changes the column order and, through the label order, the tie-breaking and
the summation order of fine-tuning; it does not affect the underlying method.

Runtime: scores are computed from all reference distances (O(query x
reference x markers)); singlepp prunes the search for speed but returns the
same order statistics. Fine-tuning reference ranks are cached per label set
within `max_dense_bytes / 4`. `max_dense_bytes` bounds the dense marker
matrices (`8 * markers * (query cells + 2 * query units + 2 * reference
cells)`) and the median chunks; it changes memory use only, never results.
