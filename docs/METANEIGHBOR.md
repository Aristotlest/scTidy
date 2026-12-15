# MetaNeighbor label replicability (vendored pyMN)

## Reference

Crow M, Paul A, Ballouz S, Huang ZJ, Gillis J. Characterizing the replicability of cell types defined by single cell RNA-sequencing data using MetaNeighbor. Nat Commun 9, 884 (2018). doi:10.1038/s41467-018-03282-0

scTidy runs pyMN, the Gillis lab's Python implementation of MetaNeighbor, not the R/Bioconductor package.

## Overview

`run_metaneighbor` asks, for labelled cells from several studies (datasets or batches), how well each label in one study picks out a label in another. It wraps `MetaNeighborUS` (unsupervised MetaNeighbor), `topHits` and `variableGenes` from a pinned copy of pyMN:

- upstream https://github.com/gillislab/pyMN, distribution pyMetaNeighbor 1.0.0 (not on PyPI; the PyPI package named `pymn` is unrelated), commit `6a2ef103b759d8f2a70a4b9fe6db330035ebdbb6`, MIT;
- vendored in `sctidy/_vendor/pymn` with LICENSE, NOTICE and SOURCE_MANIFEST.json (SHA-256 of the archive, the original files, the vendored files and every change);
- numerical code unchanged. The modules import `_vendor/pymn/_bottleneck.py` (NumPy/SciPy versions of the four bottleneck functions used: `rankdata`, `nanrankdata`, `nansum`, `median`) instead of the bottleneck package. Supervised MetaNeighbor, trained models, cluster splitting/meta-clusters (networkx) and plotting (matplotlib, seaborn, upsetplot) are not vendored;
- none of pymn, bottleneck, networkx, matplotlib, seaborn or upsetplot is imported at runtime. An installed pyMN is a test oracle only.

MetaNeighbor scores labels. It does not correct batch effects, integrate an embedding or assign labels. Because the comparison is made inside each test study, it needs no batch correction and suits data in which biology and study are confounded.

```python
run_metaneighbor(data, *, study_column, label_column, source=None, features=None,
                 fast_version=True, one_vs_best=False, symmetric_output=True,
                 node_degree_normalization=True, top_hits_threshold=0.95,
                 max_dense_bytes=4294967296)
```

## Input contract

- **Data.** One AnnData or sctidy_object in memory holding all studies on a shared feature axis (concatenate first). Backed AnnData is rejected. The input is never modified.
- **Studies and labels.** `study_column` and `label_column` are different obs columns with nonblank string values (categorical or object; numbers, booleans and missing values are rejected). At least two studies are needed. Study IDs must not contain `'|'`, which separates study and label in the output (`'study|label'`).
- **Expression.** `source` is `'X'`, `'raw'` or `'layer:<key>'`; `None` takes the registered counts (`'layer:counts'`, else `X`). Values must be finite, real and stored as ndarray or CSR/CSC.
  - `MetaNeighborUS` ranks features within each cell, so counts, normalized counts and log1p values give the same AUROCs for the same features.
  - The source matters only when `features=None`. Then `variableGenes` runs on it, as upstream does on the matrix it is given.
- **Features.**
  - `None` uses `variableGenes`: within each study, genes in the top quartile of variance inside each of 10 median-expression bins; then the genes selected in every study.
  - A string names a boolean var column; it cannot be combined with `'raw'`.
  - A list gives unique feature IDs of the source axis; every ID must exist.
  - At least three features are needed. Upstream warns below five, and the paper recommends hundreds.
- **Versions.**
  - `fast_version=True` (scTidy default) votes with cell-to-centroid correlations and scales linearly with cells. Cells constant over the features are dropped by upstream; `diagnostics['n_constant_cells']` counts them.
  - `fast_version=False` (upstream default) builds the exact cell-by-cell Spearman network, with memory quadratic in the number of cells.
  - `one_vs_best=True` needs the fast version.
- **Memory.** `max_dense_bytes` bounds an estimate of the dense working copies: 3 × cells × features × 8 bytes, plus 3 × cells² × 8 bytes for the exact version. The check runs before any dense matrix is built; with `features=None` it runs after variable-gene selection.
- **Threads.** Runs single-threaded (`@single_threaded`). There is no random component.

## Outputs

One dict:

| Key | Content |
| --- | --- |
| `auroc` | DataFrame of `'study|label'` groups × groups, one-vs-all AUROCs. With `symmetric_output=True` (default) it is the mean of both directions. With `False`, rows are test groups and columns train groups. |
| `auroc_one_vs_best` | `None` unless `one_vs_best=True`. Otherwise a DataFrame (rows test groups, columns train groups) in which each train group is scored only against its best and second-best match in each test study, AUROC of best vs second best; other entries are NaN. |
| `top_hits` | `topHits` table: `group_1`, `group_2`, the split `study_1`, `label_1`, `study_2` and `label_2`, `mean_auroc` (rounded to 2 decimals, as upstream) and `match_type` (`'Reciprocal_top_hit'` or `'Above_<threshold>'`). |
| `features` | Feature IDs used. |
| `parameters` | Arguments as resolved (including `source`), the matrix orientation and the interpretation. |
| `diagnostics` | `group_sizes` (study, label, n_cells), `n_cells`, `n_features`, `n_constant_cells` and how they were handled, `estimated_dense_bytes`, `backend`. |

## Interpretation

- AUROC near 1: the train label ranks the test label's cells above the other cells of the test study, so the labels describe the same population.
- AUROC near 0.5: no replicable signal.
- One-vs-all AUROCs can be high for any pair of broadly related labels. One-vs-best asks whether a label matches its best partner clearly better than its runner-up, so it separates closely related subtypes.
- Small groups give noisy AUROCs; read them with `diagnostics['group_sizes']`.
- Labels that differ only in technology-specific features (for example, nuclear vs whole-cell transcripts) can score lower for technical reasons.

## Validation

`tests/annotation/test_metaneighbor_vendor.py` (synthetic data only):

- **Agreement with the installed pyMN.** AUROCs agree to 1e-12 for all of these: fast, exact, one-vs-best, asymmetric and without node-degree normalization; sparse and dense input; given features; a constant cell. `topHits` tables are identical. On the current environment the differences are exactly zero.
- **Behaviour.**
  - Matching types are reciprocal top hits.
  - Counts and log1p-normalized input give the same AUROCs, as does sparse vs dense storage.
  - `source=None` resolves to `layer:counts`.
  - The object method equals the function, and the input is not mutated.
  - Each validation error is raised before any computation, and backed input is rejected.
- **Provenance.**
  - The vendored files match SOURCE_MANIFEST.json.
  - The originals match the installed distribution RECORD.
  - Changed files differ from upstream only in the bottleneck import line.
  - A subprocess run imports none of the excluded packages.
