# Pure Python scDblFinder-style doublet scoring — S5

```python
run_scdblfinder(data, *, source, library_column, expected_doublet_rate=None,
    cluster_column=None, n_features=1352, n_components=20, n_artificial=None,
    n_iter=3, min_cells=30, random_seed=42, n_jobs=1, overwrite=False, inplace=False)
remove_doublets(data, *, method='auto', unassessed='keep', inplace=False)
```

`run_scdblfinder` and the `sctidy_object.run_scdblfinder` wrapper
are the public scDblFinder-style entry (`n_jobs`: only 1 is supported in this
release); Scrublet (`run_scrublet`) remains a
separate public backend. Source and independent capture-library columns are
explicit. Default copy, inplace, original ID/axis, NA/unassessed, local RNG and
h5ad contracts are retained. Removal is separate. No R/rpy2/Rscript runtime, GPU
or silent training-error fallback.

## Dual doublet backends and removal

scTidy exposes two independent public doublet backends that write to distinct
columns and distinct `uns['sctidy']` records:

| Backend | Entry | score / class columns | record key |
| --- | --- | --- | --- |
| Scrublet | `run_scrublet` | `scrublet_score` / `scrublet_class` | `scrublet` |
| scDblFinder | `run_scdblfinder` | `scDblFinder_score` / `scDblFinder_class` | `scdblfinder` |

`remove_doublets(method=...)` selects the backend record to act on:

- `method='scrublet'` / `'scdblfinder'` removes that backend's own aligned
  doublet calls after re-verifying scores and classes against its stored audit.
- `method='auto'` (default) uses the single record present. If **both** records
  exist it raises and requires an explicit `method`, so a mixed object can never
  be filtered by the wrong backend silently.

`run_seurat_integration.R` calls scDblFinder per sample (with scater PCA dims),
so `run_scdblfinder` is the entry that mirrors the R workflow; Scrublet is an
additional native option, not the R path.

## S5 mechanism and limitations

- Default `cluster_column=None` is the unchanged S5 random-pair simulation,
  **not clustered mode**. Explicit `cluster_column` implements a selected
  scDblFinder 1.28.0 cluster simulation path: per-cluster trimming, heterotypic
  quotas with ceiling/remainder behavior, `createDoublets` size adjustment,
  shared half/resamp draws, metacell/triplet provenance, and first-fit
  origin-recognizability exclusion. Synthetic fixed-module assertions cover
  adjustment, imbalanced pair draws/dedup, metacell/triplet members/counts,
  active postfit difficulty and threshold cost mechanics.
- **R recycling reproduced (createDoublets).** In R, `x[, adj[,1]] * adj$factor`
  multiplies a genes x m matrix by a length-m factor vector, which R recycles in
  column-major order: entry (gene g, adjusted pair j) uses
  `factor[(j*G + g) mod m]`, not the pair's own factor. Each adjusted column is
  then rescaled to the summed parent library size. `create_pairs` computes
  exactly this (both 1.20.2 and 1.28.0 behave this way), and adjusted doublets
  stay at their own positions as in 1.28.0. Verified against injected R draws
  (`cluster-oracle/exporter_create.R`, pre-Poisson means and final counts equal
  at 1e-12). It is reproduced as R computes it, not re-derived as a per-pair
  scaling.
- Cluster mode requires at least two nonempty post-trimming clusters and
  raises an explicit error for one-cluster/trimmed-to-one-cluster inputs; it
  never silently falls back to random simulation. It also raises if origin
  filtering removes every artificial sample. Actual artificial count may
  differ from requested count because pair deduplication and metacell/triplet
  blocks are recorded in the audit. These are implemented API behaviors, not a
  claim that every stable-R edge case or full scoring trajectory is equivalent.
- Select genes by raw abundance (cluster pseudobulk rank interleaving when
  supplied), before simulation, selected-gene QC, cxds and centered sparse PCA.
- **Size-dependent PCA input (1.28.0 `.defaultProcessing`).** R sets
  `doNorm <- ncol(e) <= 50000`, where `e` holds the real cells plus the
  artificial doublets of the library. With the default artificial count
  (`min(25000, max(1500, ceil(.8 n)))`) the branch flips at about 27.8k real
  cells. When `doNorm` is TRUE the PCA input is scDblFinder's own
  `logNormCounts` (`log2(1 + x/sf)`, centred size factors); when FALSE it is
  the raw counts. Either matrix goes to `scater::calculatePCA` with all
  features, centred and unscaled. scTidy applies the same rule to its merged
  row count (constant `_DONORM_MAX_CELLS = 50000`, `<=`) and passes raw
  counts as float CSR to the same centred, unscaled sparse PCA. The audit
  records `pca_processing` (`doNorm`, `merged_cells`, rule string).
  `cxds`, library size and the other kNN-table covariates use raw counts in
  both branches, as in R.
- Default artificial count per library is
  `min(25000,max(1500,ceil(.8*nvalid),10*nclusters**2))`, with cluster term zero
  when no clusters are supplied. In random mode, requested artificial count is
  exact. In explicit cluster mode, requested and actual artificial counts can
  differ through quota ceiling, pair deduplication and metacell/triplet additions.
  The default random simulation halves and Poisson-resamples the same quarter
  subset; random parents use the library 5–95% pool.
- cxds uses merged marginals, real-only exclusive-pair observations, stable
  density-dependent binarization and up to500 genes; see formula tests.
- Exact Euclidean KNN with deterministic distance/index ties (1.28.0
  `.evaluateKNN` builds an exact index, `BNPARAM=NULL`), nearest-real distance,
  ratio grid; selected-gene library size, detected features, nAbove2, cxds and
  up to 19 PC covariates. Random-mode feature selection ranks genes by integer
  totals with a stable tie order, as R `order(decreasing=TRUE)` does.
- **R recycling reproduced (kNN `weighted`).** R computes
  `sqrt(max(k)-seq_len(max(k))) * 1/knn$distance`, multiplying an n x K distance
  matrix by a length-K vector; R recycles it column-major, so entry (i, j) uses
  `v[(j*n + i) mod K]` instead of the column's own rank weight. `_knn_features`
  reproduces this and matches R's kNN table to 1e-10 given R's PCA.
- scDblFinder 1.28.0 training: SD `.5*raw_rate+.025`; prior importance starts
  at 1 and halves each iteration (`decayDbr`, 1, .5, .25); threshold cost
  `importance*prop.dev^2 + 2(1-s)FNR + 2s*FPR`; original real inclusion
  denominator for iterative FPR.
- **Threshold search: R `optimize()` (Brent).** Every threshold (each training
  iteration and the final call) is `optimize(totfn, c(0, 1))$minimum` with the
  default `tol = .Machine$double.eps^0.25`, as in `.optimThreshold`. scTidy
  uses a private exact port of R 4.6.2 `Brent_fmin`
  (`src/library/stats/src/optimize.c`, including the `do_fmin` rule that maps
  NaN/Inf costs to `DBL_MAX`) and evaluates the cost in R's operation order, so
  it evaluates the same thresholds as R and returns R's value for the same
  scores. Because the cost is a step function of the threshold, Brent can stop
  on a local plateau rather than the global minimum; this is R's behaviour and
  is reproduced, not corrected. The earlier exhaustive breakpoint search is
  removed. The threshold diagnostics record the rule string (`search`) and the
  number of cost evaluations. Train real exclusion strictly
  `score>threshold`, public final calls `score>=threshold`. If real exclusions
  exceed 1/3, keep the top `floor(min(.5, .2/importance)*nreal)` reals.
  Unidentifiable artificial cutoff 0.2 in random mode, 0 with clusters.
  Dynamic re-entry is allowed.
- Five-fold local stratified CV and the final fit both use subsample .75
  (1.28.0 passes it to the final `xgboost()`), eta .3, max_depth 4. Actual
  training errors propagate. **Intentional difference:** when an iteration
  excludes no cell, R evaluates `preds[-w, ]` with an empty `w`, which selects
  zero rows; the fit errors, R warns "A training iteration failed" and keeps
  the previous scores. scTidy trains on all cells in that case. In explicit cluster mode,
  generated IDs are `dbl.`, `artMetaDbl.` and `artTriplet.`; the default public
  `propRandom=0` path therefore has zero random-origin homotypic FN allowance.
  The nonzero `rDbl.` allowance branch is implemented and tested against R
  `.optimThreshold` with eFN>0 (`stage-oracle/exporter_efn.R`,
  `test_product_homotypic_allowance_matches_r`: product `expected_fn` and
  `_threshold` FNR/FPR/cost equal R at abs 1e-12), but is not exercised by
  default cluster simulation. Fold RNG and sparse PCA (ARPACK vs irlba) differ
  numerically from R; the threshold search itself matches R for identical scores. Constant classifier output is unassessed, not silently
  called singlet.
- Audit persists schemas, seeds, actual CV/final rounds/parameters, exclusions,
  threshold/rate diagnostics; frozen benchmark worker exports safe JSON.
  Frozen S5 did not serialize per-cell masks/intermediate scores.

Without `expected_doublet_rate` the platform recorded on import
(`uns['sctidy']['import']['platform']`) decides: 10x Chromium uses the native
heuristic `.008*n_original_library_cells/1000` with R's default band
`dbr.sd = 0.5*rate + 0.025`; any other recorded platform makes the threshold
data-driven (`doublet_rate_sd=1`, R `dbr.sd = 1`, as scDblFinder advises when
the rate is unknown) and prints that choice; no recorded platform keeps the
10x heuristic and warns. `doublet_rate_sd` sets R's `dbr.sd` explicitly
(0 < sd <= 1). The config records `rate_sd`, `rate_sd_mode` and `platform`. **Intentional deviation:** every expected
rate must lie strictly between 0 and 1, including a rate computed by this 10x
heuristic. A library of 125000 or more cells therefore raises and needs an
explicit rate, whereas R uses the heuristic value without a range check (only
the upper end of its expected band is capped at 1). This is a deliberate
guard, not a change of the scoring rules. Scores are not calibrated probabilities.
Species/HTO/donor reference assays miss some biological doublets. No truth-derived
rate or threshold, dataset-specific switch or species predictor is used.

## Evidence and scientific status

### Stage oracles against real scDblFinder 1.28.0

`benchmarks/scdblfinder/stage-oracle/` validates the deterministic stages
against the installed R package (R 4.6.2, scDblFinder 1.28.0, xgboost
3.4.2.1, BiocNeighbors 2.8.0) on fixed inputs, so differences are
numeric/algorithmic, not sampling:

- **CXDS**: Python `_cxds` reproduces R `cxds2` per-cell scores to `1e-9` on a
  fixed merged real+artificial counts matrix (same `whichDbls`/`ntop`).
- **Threshold cost**: the cost `importance*prop.dev^2 + 2(1-stringency)FNR +
  2 stringency FPR` matches R `.optimThreshold` pointwise to `1e-12` across a
  common threshold grid, for five `(dbr, stringency, importance)` cases.
- **Threshold search** (`exporter_brent.R`, `tests/qc/test_scdblfinder_donorm.py`):
  `_brent_fmin` reproduces every abscissa R `optimize()` evaluates, bitwise,
  for unimodal, multimodal, piecewise-constant, constant and NaN-valued
  functions. The product `_threshold` returns R's `optimize()` threshold
  bitwise on all stage-oracle inputs (five single-cluster cases, two eFN>0
  cases, the three training iterations and the final call of the pipeline
  oracle, and a toy table).
- **Size branch** (`exporter_donorm.R`): on deterministic 50001- and
  50000-column matrices, R's traced `.defaultProcessing` uses raw counts
  (no `logNormCounts` call) and log-normalised counts respectively; scTidy
  takes the same branch, and its PC standard deviations and scores agree with
  irlba to about `1e-13` relative.
- **Pipeline stages** (`exporter_pipeline.R`,
  `tests/qc/test_scdblfinder_pipeline_oracle.py`): one native random-mode
  `scDblFinder()` run, traced in memory, feeds each Python stage R's own
  input. Feature selection (random and explicit clusters) is identical;
  logNormCounts is equal to 1e-12, and lsizes/nfeatures/nAbove2 exactly;
  kNN features on R's PCA are equal to 1e-10; PCA components correlate
  >= .999 with irlba. For each of the three training iterations, the
  corrected rate, dbr.sd, importance, xgboost parameters and the exact
  excluded training set (given R's scores and threshold) equal R, and the
  Python threshold equals R's bitwise. The fixture excludes cells in
  every iteration and raised no training-fallback warning.
- **createDoublets** (`cluster-oracle/exporter_create.R`): see the recycling
  note above.

`tests/qc/test_scdblfinder_stage_oracle.py` and
`tests/qc/test_scdblfinder_pipeline_oracle.py` run these checks and skip cleanly
when the fixture has not been generated. The regeneration commands are in that
benchmark's `README.md`.

### Full-pipeline comparison with scDblFinder 1.28.0

`benchmarks/scdblfinder/r128-comparison/` runs native R `scDblFinder()`
1.28.0 and `run_scdblfinder()` on three synthetic scenarios (1500-3000 cells,
3-8 types, 5-10% planted heterotypic doublets), five seeds per side, in random
and explicit-cluster mode. Acceptance criteria were fixed before the runs and
use R's own seed-to-seed spread as the reference. All six scenario x mode
combinations pass: the median Python-R Spearman and kappa are at or above the
minimum R-R values (kappa Py-R 0.847-0.997 versus R-R minimum 0.829-0.997),
mean AUROC is within 0.002 of R (0.997-1.000 on both sides), and no R run hit
the training-fallback warning. These scenarios separate doublets almost
perfectly, so the comparison shows agreement with R, not accuracy on hard real
data. Full table: `benchmarks/scdblfinder/r128-comparison/README.md`.

The development benchmark records (final report and all reserved outcomes;
not distributed) report a material hm12k AP gap at two seeds and clinech native recall around.22.
Experimental; no universal qualification or unseen-study equivalence claim.
Earlier versions of this page are historical, not the current mechanism specification. GPL3 attribution remains
[NOTICE](../licenses/scdblfinder/NOTICE.md).

## Experimental release boundary

This is a usable **scDblFinder-style experimental tool**, not certified equivalent
or superior to R scDblFinder and not a universal replacement. The default
`cluster_column=None` path follows the scDblFinder 1.28.0 stages listed
above; the archived S5 exact-score regression (seeds 42 and 17) applied to
the earlier 1.20.2-aligned port and no longer holds after the 1.28.0 training
changes. Explicit cluster mode has fixed-module oracle coverage (sampling,
createDoublets) and public training/H5AD smoke coverage, not exhaustive R
cluster parity. R/Python
random streams differ; PCA, KNN, training and threshold paths are not guaranteed
cross-language identical. No universal score, call, AP or performance equivalence
is claimed. Evidence focuses on
human/mouse captures; there is no all-species or all-platform guarantee. AP measures
ranking; native precision/recall/F1 depend on the operating threshold. Scores are
not calibrated doublet probabilities. Capture libraries are simulation units;
a donor or patient column is not a substitute for a capture-library column.

B1/B2/B3 failed the v3 promotion gates; the ensemble is exploratory and
unpromotable because its seed/timing protocol deviated. V4 C1 was rejected
(26/27 completed; complete-seed AP/group and rank-stability failures). Experiment
implementations live under `benchmarks/scdblfinder/experiments/`, not production
routing. C1 and its diagnostic implementation remain in the external v4 frozen
sources. Historical source snapshots/results are retained outside the package
(`internal/legacy/`, not distributed). Private experiment flags are not public API.
The scoring record stores `algorithm_version='scDblFinder-1.28.0-port'`
(`uns['sctidy']['scdblfinder']['algorithm_version']`), naming the reproduced
scDblFinder 1.28.0 reference; `remove_doublets(method='scdblfinder')` accepts only
records with this label, so records written by the earlier 1.20.2 port must be
rescored before removal.

Historical R scores with unverified training must not support accuracy claims;
see the baseline correction in the development benchmark records (not distributed).
Historical (1.20.2 port): the guarded stable 1.20.2 comparator used three actual CV/final Booster receipts
with isolated compatible R xgboost. The hm12k ranking gap remains material and
old holdouts are consumed development data. No new generalization evidence is
claimed.

Real-data comparison with native R scDblFinder 1.28.0 (R 4.6.2): on the 16
Xi & Li (2021) datasets with experimentally annotated doublets, seeds 1-5 per
side, package defaults, scTidy met the prespecified criteria on all 16 datasets
(median Py-R Spearman and kappa within R's own seed-to-seed spread; mean AUROC
difference -0.005 to +0.003). See `benchmarks/scdblfinder/r128-real/`. This is
agreement with R on development data, not new generalization evidence.

Unassessed scores/classes remain actual NA. Review them explicitly before removal:
`unassessed='keep'` retains them (default), `'drop'` discards them, and `'error'`
raises if any occur. The existing API spells the raise policy **`'error'`**, not
`'raise'`. Detection neither filters cells nor saves files. Removal is an explicit
separate operation; old graphs/representations require reassessment afterward.

## Local module loading

Tests use `python -B` with
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` (add `MPLBACKEND=Agg` for plot tests).
`sc_doublets`, `_scdblfinder` and `_scdblfinder_cluster` are modules of the
`sctidy` package (`pip install .`); packaging/wheel coverage is in
`tests/test_wheel_packaging.py`. From the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B \
  -c 'from sctidy.qc.doublets import run_scdblfinder, run_scrublet, remove_doublets; print("imports OK")'
```

### Linear synthetic example

The following code creates every input, scores without modifying it, reviews the
result, then explicitly removes called doublets. No output is saved implicitly.

```python
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from sctidy.qc.doublets import run_scdblfinder, remove_doublets

rng = np.random.default_rng(908)
means = np.full((72, 40), 0.25)
means[:36, :12] = 4
means[36:, 12:24] = 4
counts = sparse.csr_matrix(rng.poisson(means).astype(np.int32))
adata = ad.AnnData(
    counts,
    obs=pd.DataFrame({'capture': ['cap1'] * 72, 'original_tag': range(72)},
                     index=[f'cell{i}' for i in range(72)]),
    var=pd.DataFrame({'symbol': [f'SYN{i}' for i in range(40)]},
                     index=[f'feature{i}' for i in range(40)]),
)
adata.layers['counts'] = counts.copy()
scored = run_scdblfinder(
    adata, source='layer:counts', library_column='capture',
    expected_doublet_rate=0.08, n_features=30, n_components=5,
    n_artificial=80, n_iter=2, random_seed=42, n_jobs=1,
)
print(scored.obs[['scDblFinder_score', 'scDblFinder_class']].head())
print('unassessed:', scored.obs['scDblFinder_score'].isna().sum())
clean = remove_doublets(scored, unassessed='keep')
print('input/scored/retained:', adata.n_obs, scored.n_obs, clean.n_obs)
```

sctidy_object's `run_scdblfinder` forwards to `run_scdblfinder` to it with identical parameters. `inplace=True` is an
explicit opt-in. The existing `>>>` compiler can execute
`result = adata >>> run_scdblfinder(source='layer:counts', library_column='capture', expected_doublet_rate=.08)`;
in notebooks enable the existing interactive pipeline in a separate cell first.
No R is required for import or default scoring. Source `X`, `layer:<name>`, or
`raw` must be explicit; a numeric count check does not establish provenance.

Release QA records, exact fixtures, observed dependency versions and the
corresponding commands are kept with the local validation artefacts (not
distributed); reference versions and tolerances are listed in
[VALIDATION.md](VALIDATION.md).
