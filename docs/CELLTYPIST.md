# CellTypist cell annotation (vendored CellTypist 1.7.1)

## Reference

Domínguez Conde C, Xu C, Jarvis LB, et al. Cross-tissue immune cell analysis reveals tissue-specific features in humans. Science 376, eabl5197 (2022). doi:10.1126/science.abl5197

## Overview

CellTypist annotates cells with one-vs-rest logistic regression. A model is trained on a labelled reference: every gene is scaled with a StandardScaler fitted on the reference, values are clipped at 10, and one binary classifier is fitted per label. A query cell is scaled with the reference's means and standard deviations over the genes it shares with the model. Each label then gets a decision score and a sigmoid probability.

scTidy wraps a pinned copy of the upstream code:

- upstream https://github.com/Teichlab/celltypist, PyPI wheel `celltypist-1.7.1-py3-none-any.whl` (SHA-256 `3953f96a…1101`), MIT, Copyright (c) 2020 Teichmann Lab;
- vendored in `sctidy/_vendor/celltypist` with LICENSE, NOTICE and SOURCE_MANIFEST.json. The manifest records SHA-256 of the wheel, the original files, the vendored files and every change;
- what is kept: training (`train.py`), prediction and majority voting (`classifier.py`, `annotate.py`), the `Model` class and download helpers (`models.py`) and `logger.py`. The numerical code is unchanged;
- what is not vendored: plots (`plot.py`), the command line (click) and the example data and ortholog tables (`samples.py`, `data/samples`);
- import side effects are removed. Upstream configures the root logger, installs process-wide warning filters and creates `~/.celltypist` when imported; the vendored copy does none of this. `requests` and matplotlib are imported only when a model is downloaded or plotted;
- the external celltypist, click and openpyxl are never imported. An installed celltypist is only the test oracle.

```python
train_celltypist(reference, *, label_column, source=None, features=None, check_expression=True,
                 with_mean=True, C=1.0, solver=None, max_iter=None, use_SGD=False, alpha=0.0001,
                 mini_batch=False, batch_number=100, batch_size=1000, n_epochs=10,
                 balance_cell_type=False, feature_selection=False, top_genes=300,
                 random_state=0, n_jobs=None, details='', max_dense_bytes=4294967296)
run_celltypist(data, model, *, source=None, mode='best match', p_threshold=0.5,
               majority_voting=False, groupby=None, min_prop=0.0, return_type='query',
               key_added='celltypist', overwrite=False, inplace=False)
```

Both functions are also `sctidy_object` methods (`ref.train_celltypist(...)`, `obj.run_celltypist(model, ...)`).

## Input contract

- **Expression.** Both reference and query are natural-log1p expression normalized to 10000 counts per cell. These are the `normalize_log1p` defaults, which write `layer:lognorm`. `source=None` picks the one source registered as log1p-normalized.
  - Training checks every cell: `sum(expm1(x))` over all genes must be 10000 ± 1. Upstream checks only the first cell. Turn the check off with `check_expression=False`.
  - Prediction raises if any value lies outside [0, 9.22], the range upstream accepts. It warns if any cell's `sum(expm1(x))` is not 10000 ± 1; upstream warns for the first cell only. The warning fires when the query has already been restricted to a subset of genes. Pass all genes; the model picks its own.
- **Labels.** `label_column` holds strings or integers. Reference cells with a missing label are dropped. At least two labels are needed.
- **Features.** By default training uses every gene of the source. Upstream drops genes that are zero in all reference cells. `features` (a boolean var column or a list of gene IDs) restricts training to, for example, highly variable genes, as CellTypist's cross-dataset tutorial does. The expression check still runs on all genes.
- **Gene IDs.** Query and model must use the same IDs, for example symbols on both sides. Query genes missing from the model are ignored. Model genes missing from the query drop out of the decision function; upstream does the same. `uns[...]['n_features_used']` records the overlap.
- **Models.** `model` may be:
  - the result of `train_celltypist`;
  - an upstream `celltypist.models.Model`;
  - a `.pkl` path;
  - a built-in model name such as `'Immune_All_Low.pkl'`. A built-in model is downloaded into `~/.celltypist` (or `$CELLTYPIST_FOLDER`) the first time, which needs network access.

  The caller's model object is never changed. Upstream edits the classifier while predicting and restores it afterwards; scTidy predicts with a copy.
- **Memory.** `with_mean=True`, the upstream default, centres genes and therefore densifies a sparse reference. `max_dense_bytes` (default 4 GiB) bounds the dense matrix and its scaled copy, 2 × cells × genes × itemsize, before anything is built. To stay under it, restrict `features`, downsample cells, or set `with_mean=False`.
- **Randomness.** `random_state=0` is passed to scikit-learn; it matters for the `sag`/`saga` solvers and SGD. Upstream mini-batch SGD samples cells with NumPy's global RNG, so scTidy seeds it for the call and restores its state afterwards. `random_state=None` keeps upstream's unseeded behaviour. Over-clustering for majority voting uses scanpy's fixed seeds.
- **Threads.** Runs inside `@single_threaded` (BLAS/OpenMP limited to one thread). `n_jobs` passes to scikit-learn's one-vs-rest fits.

## Majority voting

With `majority_voting=True`, each cluster is relabelled with its most frequent predicted label. Clusters whose top label covers less than `min_prop` of their cells become `'Heterogeneous'`.

- With `groupby`, the given obs column (for example the scTidy clustering) defines the clusters.
- Without it, upstream's over-clustering runs on a temporary copy of the query: 2500 HVGs, scaling, 50 PCs, 10 neighbours, then Leiden (igraph, 2 iterations). The resolution is 5, 10, 15, 20, 25 or 30 for fewer than 5k, 20k, 40k, 100k, 200k or more cells. scTidy builds that neighbour graph with upstream's steps but through its scanpy neighbour shim, which hands back pynndescent distances as `csr_matrix`: from 8192 cells scanpy uses pynndescent, and scanpy 1.11 with scipy 1.15 cannot read its `csr_array` graph (`getnnz`), so upstream CellTypist fails there.
- With 50 query cells or fewer, upstream skips voting. scTidy warns and records `majority_voting=False`.

## Outputs

`train_celltypist` returns the vendored `Model`:

| Attribute | Content |
| --- | --- |
| `cell_types` | Labels. |
| `features` | Genes. |
| `classifier` | The scikit-learn estimator. |
| `scaler` | The StandardScaler fitted on the reference. |
| `description` | Model metadata. |

`model.write(path)` saves the model as a pickle, the CellTypist model format; `Model.load` reads it back. Load only models you trust.

`run_celltypist` with `return_type='query'` returns a copy of the query (or writes into it with `inplace=True`) with:

| Slot | Content |
| --- | --- |
| obs `<key>_labels` | Predicted label. In `'prob match'` mode, every label with probability above `p_threshold` joined by `'|'`, or `'Unassigned'`. |
| obs `<key>_conf_score` | Largest probability, as upstream `to_adata()` writes it. |
| obs `<key>_over_clustering`, `<key>_majority_voting` | Present only with majority voting. |
| obsm `<key>_probabilities` | Cells × labels sigmoid probabilities. The decision score is their logit. |
| uns `['sctidy']['annotation']['run_celltypist'][key]` | Version, source, mode, thresholds, voting settings (`groupby` or the over-clustering resolution), label order, model and query gene counts, cells off CP10k and the model description. |

`return_type='predictions'` returns one DataFrame (rows = cells) with `labels`, `conf_score`, `over_clustering`/`majority_voting` and `prob.<label>`. `'both'` returns `{'query', 'predictions'}`. Existing outputs with the same key need `overwrite=True`. Nothing is saved.

## Interpretation

- **Probabilities are one-vs-rest, not a distribution.** They do not sum to 1, and several labels can be confident at once. `'prob match'` uses this to flag mixed or novel cells.
- **Labels the reference lacks.** A query cell type absent from the reference still receives the closest label. Low `conf_score` or `'Unassigned'` in `'prob match'` mode point to such cells.
- **Cross-dataset use.** CellTypist was designed for cross-dataset transfer. Batch effects between reference and query are not corrected. Training on highly variable genes and on several datasets makes models more robust.

## Validation

All tests in `tests/annotation/test_celltypist_vendor.py` use synthetic data.

**Agreement with installed celltypist 1.7.1.** Coefficients, intercepts and scaler statistics agree to 1e-12, on sparse and dense input, for:

- logistic regression with default settings;
- `with_mean=False`;
- `saga` with a custom `C`;
- SGD;
- mini-batch SGD with balanced sampling;
- feature selection;
- training on a gene subset, given as a list or a var column.

Prediction agrees for best-match and prob-match labels, probabilities and confidence (to 1e-12), and for majority voting with given clusters and with upstream over-clustering. An upstream model, a `.pkl` round trip and partial gene overlap give the same result, and the model is unchanged afterwards.

**Behaviour.**

- The object method equals the function.
- The inputs are not mutated.
- Output columns and the uns record are checked, as are `return_type`, `overwrite`, `inplace` and a second key.
- Missing labels are dropped.
- A seeded mini-batch fit restores the global RNG.
- A small query warns and skips majority voting.
- A gene-subset query warns.
- Counts are rejected by both functions.
- Argument and model errors are raised before computation.

**Provenance.**

- The vendored files match SOURCE_MANIFEST.json.
- The originals match the installed wheel's RECORD.
- Every line that differs from upstream is pinned in the test.
- A subprocess run imports none of celltypist, click, openpyxl or requests. It leaves warning filters and the root logger unchanged and creates no model folder.
