# Milo neighbourhood differential abundance (vendored pertpy 1.4.0)

`sc_milo` wraps a pinned copy of the Milo closure of pertpy 1.4.0 (`sctidy/_vendor/milo`, MIT; LICENSE, NOTICE and SOURCE_MANIFEST.json with original and vendored SHA-256 hashes and every extraction change are shipped with it). The vendored code keeps upstream names and numerics. `_milo_glmm.py` (negative binomial mixed model) and `_types.py` are byte-identical. `_milo.py` is trimmed to neighbourhood construction, counting, DA testing, spatial FDR and annotation. Its imports are relative, `logger` calls become `warnings.warn`, and MuData is replaced by a small dict-backed shim. The upstream `solver='edger'` branch, which calls R edgeR/limma through rpy2, runs the same calls on scTidy's pure-Python port of edgeR 5.0.0 (`sctidy/_vendor/edger`, docs/EDGER_QL.md). External pertpy, mudata, scanpy, scverse_misc, fast_array_utils, matplotlib, seaborn and rpy2 are not imported at runtime. scTidy conventions are applied only in the adapters, which run the vendored methods on an isolated temporary AnnData.

```python
build_milo_nhoods(data, *, neighbors_key=None, reduction=None, prop=0.1, random_seed=0,
                  key_added='nhoods', overwrite=False, inplace=False)
run_milo_da(data, *, sample_column, design, nhoods_key='nhoods', model_contrasts=None,
            solver='pydeseq2', reml=True, max_iter=50, tol=1e-05)
annotate_milo_nhoods(data, *, groupby=None, nhoods_key='nhoods')
annotate_milo_nhoods_continuous(data, *, value_column, nhoods_key='nhoods')
```

## Input contract

- **Neighbours.** `neighbors_key` names an existing scTidy/Scanpy neighbours result in `uns`, for example `build_neighbors(..., route='scanpy', reduction='pca')`. `neighbors_key=None` takes the one graph built by `build_neighbors(route='scanpy')` and raises when the object holds none or several. Its distance and connectivity graphs are validated as in `find_clusters(route='scanpy')`. Every cell needs at least one neighbour.
- **Reduction.** `reduction=None` takes the reduction recorded in the neighbours parameters (`params['use_rep']`). Nothing is guessed: upstream falls back to `X_pca` with a warning, scTidy raises instead. An explicit `reduction` must resolve to the same obsm key. The reduction must be a dense, finite, real array.
- **Sampling.** `prop` is in (0, 1], and `round(n_obs * prop)` candidate index cells are drawn. `random_seed` is a non-negative integer. The same seed draws the same cells as upstream `seed`, but scTidy uses a local `random.Random(seed)`, so the global `random` state is not changed.
- **Samples.**
  - `sample_column` holds biological replicate IDs as nonempty strings with no missing values.
  - Unused categories of a categorical sample column are dropped. They would be zero-count samples, which upstream cannot match to covariates.
  - The design must leave residual degrees of freedom (upstream check). Replicates are required.
- **Design.**
  - `design` is a formula string starting with `~`. Terms are obs columns joined by `+` or `*`. Random intercepts are written `(1 | column)`, as in R Milo. `+ 0` drops the intercept.
  - Every term must be an obs column with no missing values and one value per sample. This is checked before computing; upstream detects it later or fails with a KeyError.
  - Terms such as `a:b` or `C(x)` are rejected, because upstream finds covariates by splitting on `+`/`*` only.
- **Test target.** Without `model_contrasts`, the last design coefficient is tested (upstream). With `model_contrasts` (R-style, e.g. `'conditionB - conditionA'`), the intercept is dropped, as upstream.
- **Solver.** Without random intercepts, `solver='pydeseq2'` (default) or `solver='edger'`; the mixed model ignores `solver`.
  - `'pydeseq2'` needs `pydeseq2` (included in `sctidy[all]`).
  - `'edger'` reproduces R miloR 2.10.0 `testNhoods` with its defaults on the vendored edgeR 5.0.0 port and needs only `formulaic` (included in `sctidy[all]`); R is not used. With `model_contrasts`, every term must name a design column: a reference level raises `ValueError` ("Failed to build contrast ..."), as limma `makeContrasts` fails in R. The PyDESeq2 path instead gives reference levels weight zero (upstream).
  - The mixed model needs only `formulaic`. Building neighbourhoods and annotation need only core dependencies.
- **Subsetting.** Upstream `subset_samples` is not exposed: pertpy 1.1.0 deprecated it as "buggy in edge cases" and scheduled its removal. Subset cells to the samples of interest before `build_milo_nhoods`.
- **Annotation inputs.**
  - `groupby` (categorical annotation) must be non-numeric with no missing labels.
  - `value_column` (continuous annotation) must be finite, real and numeric, not boolean.
- **Threads.** Runs single-threaded (`@single_threaded`). The PyDESeq2 `DeseqDataSet` runs with `n_cpus=1`; upstream uses every core, and the values do not depend on it.

## Outputs

`build_milo_nhoods` returns an object of the input type: a copy by default, or `data` itself with `inplace=True`. `overwrite=False` rejects existing outputs under `key_added`.

| Slot | Content |
| --- | --- |
| `obsm[key_added]` | CSR cells x neighbourhoods, 1 for member cells (index cell plus its graph neighbours). Columns are ordered by index-cell position; dtype is that of the connectivities. |
| `obs['<key>_index_cell']` | bool, refined index cells (one per neighbourhood); upstream `nhood_ixs_refined` (int) |
| `obs['<key>_sampled_cell']` | bool, randomly sampled candidates; upstream `nhood_ixs_random` (int) |
| `obs['<key>_kth_distance']` | float, the largest kNN distance of each index cell; NaN for other cells (upstream stores 0) |
| `uns[key_added]` | `sctidy_kind='milo_nhoods'`, `neighbors_key`, `reduction`, `use_rep`, `prop`, `random_seed`, `n_sampled`, `n_nhoods`, `backend` |

`run_milo_da` does not modify `data`. It returns one named dict:

| Key | Content |
| --- | --- |
| `results` | DataFrame, one row per neighbourhood (index `'0'`, `'1'`, ..., the column order of `obsm[nhoods_key]`). PyDESeq2 path columns: `index_cell`, `kth_distance`, `log_fc`, `log_cpm`, `p_value`, `fdr`, `spatial_fdr`. edgeR path columns: `index_cell`, `kth_distance`, `log_fc`, `log_cpm`, `f_statistic`, `p_value`, `fdr`, `spatial_fdr`. Mixed-model columns: `index_cell`, `kth_distance`, `log_fc`, `log_cpm`, `se`, `t_value`, `p_value`, `<column>_variance` per random intercept, `dispersion`, `log_likelihood`, `converged` (nullable boolean), `spatial_fdr`. |
| `counts` | AnnData of samples x neighbourhoods cell counts (CSR; dtype of the neighbourhood matrix). `obs` holds the sample covariates and the sample column; `var` holds `index_cell` and `kth_distance`. All samples with cells are included. |

A dict is returned because the count table is part of the result: it is the input of the test, it is needed to inspect or re-test abundances, and it carries the analysis history. The DA statistics stay a plain DataFrame and are not duplicated into the count AnnData. Neighbourhoods without cells in the tested samples get NaN statistics and `spatial_fdr` 1 (upstream fills NaN with 1).

`annotate_milo_nhoods` returns `{'annotation', 'fractions'}`:
- `annotation`: the most frequent label and its fraction, as columns `annotation` and `annotation_fraction`. Ties go to the first label in column order (`idxmax`).
- `fractions`: neighbourhoods x labels fractions, with columns in `pandas.get_dummies` order, unused categories included.

`annotate_milo_nhoods_continuous` returns a DataFrame with column `mean`. Both tables use the index of the DA results.

All outputs round-trip through `write_h5ad`/`read_h5ad`. Nothing is saved, and every call is recorded in the analysis history.

## Upstream to scTidy mapping

| pertpy 1.4.0 | scTidy |
| --- | --- |
| `Milo.load(adata)` (MuData) | not needed; AnnData or sctidy_object |
| `make_nhoods(data, neighbors_key=None/'key', prop, seed, copy)` | `build_milo_nhoods(data, neighbors_key=..., prop, random_seed, inplace, key_added, overwrite)` |
| graph `obsp['connectivities']` / `obsp['<key>_connectivities']` | graphs named by `uns[neighbors_key]` (`connectivities_key`, `distances_key`) |
| `uns[neighbors_key]['params']['use_rep']` (fallback `X_pca`) | `reduction=None` uses it (no fallback) or explicit `reduction` |
| `obsm['nhoods']` | `obsm[key_added]` |
| `obs['nhood_ixs_refined']`, `obs['nhood_ixs_random']` (int) | `obs['<key>_index_cell']`, `obs['<key>_sampled_cell']` (bool) |
| `obs['nhood_kth_distance']` (0 for non-index cells) | `obs['<key>_kth_distance']` (NaN for non-index cells) |
| `uns['nhood_neighbors_key']` | `uns[key_added]['neighbors_key']` |
| `count_nhoods(mdata, sample_col)` + `da_nhoods(mdata, design, ...)` | `run_milo_da(data, sample_column=..., design=...)` |
| `mdata['milo']` (samples x nhoods) | `result['counts']` |
| `mdata['milo'].var` `index_cell`, `kth_distance` | `results` `index_cell`, `kth_distance` (also `counts.var`) |
| `logFC` | `log_fc` |
| `logCPM` | `log_cpm` |
| `F` (edgeR path) | `f_statistic` |
| `PValue` | `p_value` |
| `FDR` (PyDESeq2 and edgeR paths) | `fdr` |
| `SpatialFDR` | `spatial_fdr` |
| `SE`, `tvalue` (mixed model) | `se`, `t_value` |
| `<variable>_variance` | `<variable>_variance` (unchanged) |
| `Dispersion`, `Logliklihood`, `Converged` | `dispersion`, `log_likelihood`, `converged` |
| `uns['da_nhoods_columns']`, `uns['sample_col']` | not stored (history records the call) |
| `subset_samples` (deprecated upstream) | not exposed; subset cells first |
| `add_intercept=False` | write `+ 0` in `design` |
| `solver='edger'` (R edgeR via rpy2) | `solver='edger'` (vendored pure-Python edgeR 5.0.0 port; no R) |
| `reml`, `max_iter`, `tol` | unchanged |
| `feature_key` | not needed |
| `annotate_nhoods(mdata, anno_col)` → `var['nhood_annotation']`, `var['nhood_annotation_frac']`, `varm['frac_annotation']` + `uns['annotation_labels']` | `annotate_milo_nhoods(data, groupby=...)` → `annotation['annotation']`, `annotation['annotation_fraction']`, `fractions` (labels as columns) |
| `annotate_nhoods_continuous(mdata, anno_col)` → `var['nhood_<anno_col>']` | `annotate_milo_nhoods_continuous(data, value_column=...)` → column `mean` |
| `de_nhoods`, `find_nhood_group_markers`, `build_nhood_graph`, `group_nhoods`, `annotate_cells_from_nhoods`, `add_nhood_expression`, `plot_*` | not vendored |

## Upstream behaviour kept

- **Refinement uses every column.** Index cells are refined on all columns of `obsm[use_rep]`, even when the graph was built on fewer components (`n_pcs`).
- **Ties in refinement.** Refinement distances are rounded like `sklearn.metrics.pairwise.euclidean_distances`, so float32 for float32 reductions. Ties resolve as upstream.
- **pydeseq2 solver.**
  - Counts are TMM-normalised as in edgeR, and dispersions come from PyDESeq2 (genewise, trend, prior, MAP).
  - The test is a negative binomial likelihood-ratio test, with the fold change from a refit with `prior_count` 0.125.
  - Upstream notes that this "comes close to the quasi-likelihood F-test of edgeR without reproducing it exactly", so results are not those of R miloR.
- **edgeR solver.** As upstream and R miloR 2.10.0 `testNhoods` with its defaults:
  - `DGEList(counts, lib.size = colSums(counts))`, TMM factors (`_tmm_factors`, the vendored port of `calcNormFactors`);
  - `estimateDisp(y, design)` (common, trended and tagwise dispersions);
  - `glmQLFit(y, design, robust=TRUE, legacy=TRUE)` at the trended dispersion;
  - `glmQLFTest` of the last coefficient, or of the `model_contrasts` contrast, including the Poisson bound of legacy fits; `fdr` is BH (`topTags(sort.by="none")`), `log_cpm` is edgeR's AveLogCPM at the common dispersion and `f_statistic` the QL F statistic.
  - The design matrix is built by formulaic (`PandasMaterializer`) on the sample covariates with non-numeric columns as categories, which gives the columns and values of R `model.matrix` for these formulas (checked against R in the validation below).
- **Mixed model.**
  - It uses `log(library size)` offsets (no TMM) and reports no plain `fdr` column; only `spatial_fdr` is computed.
  - Neighbourhoods where a group has no cells get NaN fold changes, with an upstream warning.
  - Non-converged fits are reported in `converged`.
- **Spatial FDR.** It is a weighted Benjamini-Hochberg adjustment with weights 1 / kth distance, computed over the tested neighbourhoods. A kth distance of 0 (infinite weight) gets weight 0 here (upstream pertpy) but weight 1 in R miloR `graphSpatialFDR`; this cannot occur with distinct cells.
- **Covariate order.** Upstream collects covariates through a `set`, so their order depends on the hash seed. The design formula and the results do not depend on it.

## Environment note

pertpy 1.4.0 declares `scipy>=1.16`, and its `_nb_irls` calls `scipy.linalg.solve` on a stack of matrices, which scipy 1.16 supports. The sctidy environment has scipy 1.15.2, where that call raises `ValueError: Input a needs to be a square matrix`. The installed pertpy itself therefore cannot run the pydeseq2 path in this environment.

The vendored copy routes that one call through `_solve`:
- with scipy>=1.16 it calls `scipy.linalg.solve` unchanged;
- with an older scipy it solves each matrix of the stack separately with the same arguments.

The oracle tests give the installed pertpy the same shim. Equality with the batched scipy 1.16 call itself is not tested here.

## Validation

`tests/stats/test_milo_vendor.py` compares the vendored path with the installed pertpy 1.4.0, using the unmodified `pertpy/tools/_milo.py` imported directly, on identical synthetic data (eight samples, two conditions, four donors). The comparison checks:
- neighbourhood matrices, index cells, sampled cells and kth distances, which are identical for several `prop`/seed pairs;
- count matrices;
- DA results:
  - PyDESeq2 path: designs `~ condition`, `~ batch + condition` and `~ age + condition`, with and without `model_contrasts`;
  - mixed model `~ condition + (1 | donor)`: REML and ML, with a contrast, and `~ batch + condition + (1 | donor)` with `max_iter=2`, where most fits do not converge;
- both annotations.

The maximum absolute difference over all compared columns is 0 (tolerance 1e-10, leaving headroom for CPU-dependent last bits).

The tests also check:
- that formulaic's `PandasMaterializer` builds the same design matrix (columns and values) as `formulaic_contrasts.FormulaicContrasts`;
- an isolated (`-I`) run that rejects pertpy, mudata, scanpy, scverse_misc, fast_array_utils, matplotlib, seaborn, rpy2 and, for the mixed model, formulaic_contrasts;
- vendored file hashes;
- non-mutation, validation errors, overwrite and inplace, sctidy_object passthrough, h5ad round-trip, history and Methods text.

`tests/stats/test_milo_edger_oracle.py` compares `solver='edger'` with R miloR 2.10.0 `testNhoods` (edgeR 5.0.0, limma 4.0.0; R oracle environment from `tests/_paths.py`). The same counts, neighbourhood membership, index cells and kth distances are loaded into an R `Milo` object (`nhoodDistances` holds, per index cell, a 1 x k matrix whose kth smallest positive entry is the scTidy kth distance, `x@.k = k`), and `testNhoods(design, design.df)` runs with its defaults. Designs: `~ condition`, `~ batch + condition`, `~ age + condition`, and with `model_contrasts` `~ condition` (`conditionB - conditionA`) and `~ batch + condition` (`batchb2 - batchb1`); for contrasts the R design is the intercept-free formula that pertpy fits (`+ 0`). `logFC`, `logCPM`, `F`, `PValue`, `FDR` and `SpatialFDR` agree within relative 1e-6; the largest relative difference is 3.0e-11 (F, `~ age + condition`), all others are below 1.3e-11. The edgeR internals are validated separately in `tests/stats/test_edger_estimate_disp.py` (docs/EDGER_QL.md).

All of this is synthetic; it is not a biological validation. Only the edgeR solver is compared with R miloR; the PyDESeq2 path and the mixed model are compared with pertpy.

## Reference

Dann E, Henderson NC, Teichmann SA, Morgan MD, Marioni JC. Differential abundance testing on single-cell data using k-nearest neighbor graphs. Nat Biotechnol 40, 245-253 (2022). doi:10.1038/s41587-021-01033-z

The Methods text cites this reference for the Milo functions (`_methods_registry.REFERENCES['milo_dann2022']`). Metadata verified with Crossref (`https://api.crossref.org/works/10.1038/s41587-021-01033-z`) on 2026-11-28.
