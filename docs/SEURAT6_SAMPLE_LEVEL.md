# Seurat 6 sample-level ports (batches 1 and 2)

Batch 1 (four functions) is described first; the batch 2 scSLIDE workflow
ports follow in [Batch 2](#batch-2-scslide-workflow).

Native Python ports of four Seurat 6.0.1 functions used by the scSLIDE
sample-level workflow. R is used only as a test oracle
(`tests/test_seurat6_batch1_r_oracle.py`); production code has no rpy2 or
Rscript calls. Oracle environment: `Rscript
--vanilla` with `LC_ALL=C`: R 4.6.2, Seurat 6.0.1, SeuratObject 5.4.0,
destiny 3.28.0, glmGamPoi 1.26.0, ComplexHeatmap 2.30.0, circlize 0.4.18,
colorspace 2.1.4 and scales 1.4.0. All oracle data are fixed-seed synthetic.
The ports were written from the Seurat 6.0.0 / destiny 3.24.0 / glmGamPoi
1.22.0 / ComplexHeatmap 2.26.1 sources and first accepted under R 4.5.3; the
same oracles pass unchanged under the versions above (2026-11-28).
The oracle tests skip only when that Rscript or Seurat >= 6 is unavailable.

## Mapping

| Python | Seurat 6.0.1 | Return |
| --- | --- | --- |
| `sc_sample_density.normalize_chi_squared(counts)` | `NormalizeChiSquared.default` | DataFrame (for DataFrame input) or dense float64 ndarray |
| `dimensionality.run_diffusion_map(data, *, source, mask_var=None, n_comps=20, metric='cosine', distance_matrix=None, weight_by_var=True, key_added='diffmap', random_seed=101, overwrite=False, inplace=False)` | `RunDiffusionMap` (Seurat → StdAssay/PrepDR5 → default → `destiny::DiffusionMap`) | AnnData (copy unless `inplace=True`) |
| `trajectory_differential_expression.run_trajectory_de(adata, *, trajectory_column, counts_source, data_source, latent_columns=None, cells=None, features=None, log2_fc_cutoff=0.0, quantile_breaks=(1/3, 2/3), min_pct=0.1, min_count=10, pseudocount=1.0, complete_results=False, invert=False)` | `TrajDETest` (Seurat → Assay/StdAssay → default; internal `filterByExpr`; `FoldChange`; glmGamPoi `glm_gp` + `test_de`) | one DataFrame |
| `sc_annotated_heatmap.plot_annotated_heatmap(adata, *, features, sort_by, source, annotation_columns=None, annotation_colors=None, limits=(-2, 0, 2), colors=('#4575b4', 'white', '#d73027'), cluster_rows=False, cluster_columns=False, show_column_names=False, row_font_size=12)` | `PlotAnnotatedHeatmap` + `.scslide_build_heatmap_annotation` (ComplexHeatmap/circlize) | matplotlib `Figure` |

Parameter mapping:

- `run_diffusion_map`: `source` = Seurat `layer` (Seurat default `scale.data`; pass it explicitly); `mask_var` = `features` as a bool var column (Seurat default `VariableFeatures`, e.g. `mask_var='highly_variable'`); `n_comps` = `ncomp`; `metric`, `distance_matrix` (= `distance.matrix`), `weight_by_var` (= `weight.by.var`), `random_seed` (= `seed.use`). Output: obsm `X_<key_added>` (`DC_` embeddings) and uns `<key_added>` with `stdev` (raw destiny eigenvalues, which Seurat stores as `stdev`), `sigma` (local kernel widths), `features` and `params`.
- `run_trajectory_de`: `trajectory_column` = `traj.var`; `counts_source` = the `counts` layer that TrajDETest always uses; `data_source` = the `data` layer that `FoldChange` reads; `latent_columns` = `latent.vars`; `cells` = `samples`; `quantile_breaks` = `prob.break.point`; `min_pct` = `min.pct` (passed as `filterByExpr(min.prop)`); `min_count` = `min.count`; `pseudocount` = `pseudocount.use`; `complete_results` = `complete.results`. With `invert=True`, `cells` and `features` independently exclude IDs in observation and source feature order before filtering. Empty lists keep all; omitting both or excluding an entire axis raises `ValueError`.
- `plot_annotated_heatmap`: `sort_by` = `sort.by`; `annotation_columns` = `anno.var`; `annotation_colors` = `anno.colors`; `limits` = `hm.limit`; `colors` = `hm.colors`; `source` = `layer` (Seurat default `scale.data`); the other names map directly.

## Numerical parity (measured by the oracle)

Measured on the oracle data; the JSON is at `validation/seurat6-batch1-logs/oracle_measured_errors.json`.

| Port | Cases | Measured max error | Test tolerance |
| --- | --- | --- | --- |
| `normalize_chi_squared` | matrix with an empty landmark and an empty sample; non-count error message | abs 4.9e-15, rel 4.5e-14; message identical | rtol 1e-12 |
| `run_diffusion_map` | cosine, euclidean, `dist`-object distance matrix, `weight.by.var=FALSE` (90 cells, complete graph), cosine on 1100 cells (sparse kNN path) | eigenvalues rel ≤ 8.2e-15; sign-aligned embeddings ≤ 1.8e-11 (small) and 5.6e-10 (1100 cells) relative to the column maximum | 1e-6 |
| scanpy `tl.diffmap` (discriminating) | cosine case | eigenvalue rel error 2.04 | must exceed 1e-2 |
| `run_trajectory_de` vs R with corrected log-likelihood | no latent; numeric + categorical latent; `logfc.threshold=0.3`; `samples` subset; `complete.results=TRUE` | gene sets and order identical in all 5 cases; `avg_log2_fc` ≤ 1.3e-14; `pct_1`/`pct_2` and `df1` exact; beta ≤ 4.0e-9; `f_statistic` 2.4e-7; `df2` 2.1e-9; `p_value`/`fdr` ≤ 3.2e-5 relative | exact (1e-10) for sets/order/fc/pct; 1e-6 beta/F/df2/lfc; 1e-4 p/fdr |
| `run_trajectory_de` vs unmodified R | same 5 cases | gene sets, `avg_log2_fc` and pct identical; p up to 7.9x relative, order differs (see deviation 1) | asserted to differ (> 1e-2) |
| `plot_annotated_heatmap` | A: single sort key, missing and duplicated features, NA body cell, numeric annotation with NA; B: two sort keys, custom named colours, bool and factor annotations, blank string, custom limits/colours; C: row + column clustering; D: positional colours, reversed two-break limits, three sort keys | rows, columns, every body hex (1392 cells) and every annotation hex identical | exact |
| RGB-interpolated ramp (discriminating) | case A body | 74.2 % of cells differ from R | must exceed 50 % |

The `p_value` target of 1e-6 (R `p_Traj`) is **not** met: against the corrected R the
measured maximum relative error is 3.2e-5. The beta fits agree to ~1e-9, so
the residual comes from the overdispersion: glmGamPoi stops `nlminb` at its
relative-function tolerance, while the port solves the score equation to
machine precision.

The figure test checks that the RGBA arrays of the `heatmap_body` and
`annotation:<column>` images equal the helper's colours exactly.

## Deviations from R (documented and asserted where R behaviour is a defect)

1. **glmGamPoi overdispersion log-likelihood defect (not copied; present in 1.22.0 and 1.26.0).**
   `conventional_loglikelihood_fast` computes the Cox-Reid term from
   `sum(log(diag(U)))` of a *pivoted* LU and floors non-positive pivots at
   1e-50. The result is wrong whenever the LU pivots (for example, an
   intercept plus a covariate with values above 1, which is the usual
   `~ Traj` design). `conventional_score_function_fast` (trace of
   `inv_sympd`) is correct, so `nlminb` is given an objective and a gradient
   that disagree, and it stops at points that are neither optimum. The
   oracle measures this inconsistency: the numerical gradient of the upstream
   ll is -22.72 where the score is -22.39; after the fix, the numerical
   gradient is -22.38535 against a score of -22.38533.
   The port returns the root of glmGamPoi's own score equation. The test
   patch (`GLMGAMPOI_LL_FIX_R`) changes only the log-determinant, to
   `log|det b|`.
2. `run_diffusion_map`:
   - Dense distance matrices: a dense base-R distance matrix fails inside destiny (`no slot of name "p" for this object of class "dsyMatrix"`). Python accepts a dense ndarray or a DataFrame labelled by `obs_names`.
   - `n_comps=1`: R fails with `non-conformable arguments`, because `diag(sqrt(x))` of a scalar is an identity matrix. Python returns the weighted first component.
   - Zero-variance feature warning: R emits it only with `verbose=TRUE`; Python always emits it.
   - Duplicate cells are rejected, because destiny silently drops duplicated rows, which misaligns Seurat's cell names.
   - `metric='l2'` is rejected, because knn.covertree does not support it and R fails.
   - Eigenvector signs are normalised so that each component's largest-magnitude entry is positive. R's signs are arbitrary.
3. `run_trajectory_de`:
   - `counts_source` must contain finite, non-negative whole numbers.
   - Missing values in latent columns are rejected. R's `model.matrix` would drop rows and then fail.
   - String latent columns use C-locale level order.
   - R's `...` is swallowed by `TrajDETest.default`; the port accepts no extra keywords.
4. `plot_annotated_heatmap`:
   - Returns a matplotlib Figure rather than a ComplexHeatmap object. Order and colours are identical; the grid layout, legend placement and annotation borders are not.
   - `sort_by` and `annotation_columns` must be `obs` columns. R `FetchData` can also fetch features and reductions.
   - Unknown keys in an `annotation_colors` mapping are rejected; R silently ignores them. A positional sequence must have one entry per column.
   - Semi-transparent colours are rejected; R's `col2rgb` drops alpha silently.
   - Clustering requires a source without NaN.
   - R's `...` passthrough to `Heatmap` is not supported.

## Boundaries (not ported or not verified)

- glmGamPoi fallbacks are not ported and raise `ValueError`: BFGS `optim` when ridge Fisher scoring does not converge, and `optimize` when the group-wise Newton fails. They did not occur in the oracle data.
- Overdispersion near zero, where the likelihood is flat, can differ between `nlminb` and the score root. Probes found 1e-16 vs 7e-7, which has no visible effect on p. One probe gene, a single non-zero count among zeros, gave 50.5 vs 10.6 against the corrected R. These cases are not in the oracle data set.
- Diffusion map:
  - Above 3000 cells, ARPACK (`eigsh`, tol 0) replaces the dense solver, and agreement is limited by RSpectra's tolerance.
  - Above 1001 cells, kNN uses exact brute force. Tie order among equidistant neighbours may differ from the cover tree.
- Heatmap:
  - Strings sort in C-locale byte order, matching R only under `LC_ALL=C`; in other locales R uses locale collation.
  - Dendrogram reordering uses R's long-double `mean`/`rowMeans`. Exact ties between subtree weights follow `sort.list` (stable); ties below 1 ulp are not verified.
- None of the four ports has been run on real research data; all parity claims refer to synthetic oracle data.


# Batch 2: scSLIDE workflow

These are pure-Python ports of the rest of the scSLIDE sample-level workflow. They live in `sc_sample_density` (public), with `_scslide_core` holding the private numerics, `_kernel_pls` the clean-room kernel PLS solver and `_r_random` the R RNG.

- The oracle tests are in `tests/test_seurat6_batch2_r_oracle.py` and run unmodified Seurat 6.0.1 in the same R (pls 2.9.0, RANN 2.6.3, irlba 2.4.1).
- The pure-Python tests are in `tests/test_seurat6_batch2.py`.
- The `test_trajectory_de` function from batch 1 is now `trajectory_differential_expression.run_trajectory_de`. There is no alias.
- No production code calls R.

## Mapping (batch 2)

| Python | Seurat 6.0.1 | Return |
| --- | --- | --- |
| `sketch_data(adata, *, source=None, n_cells=5000, method='LeverageScore', features=None, layer_column=None, random_seed=123)` | `SketchData` (+ `LeverageScore.StdAssay/default`) | `{'cells', 'leverage_score'}` |
| `sketch_data_by_group(adata, *, source=None, groupby=None, n_cells=1000, method='Uniform', features=None, layer_column=None, min_cells_per_group=10, random_seed=123)` | `SketchDataByGroup` | `{'cells', 'leverage_score'}` |
| `quick_cor_test(adata, *, source=None, response, groupby=None, cor_cutoff=None, top_prop=0.01, min_pct=0.1, min_cells=100)` | `QuickCorTest` (`GroupStats`, `GroupCrossprod`, `CorFromCrossprod`) | `{'features', 'features_by_group', 'correlations'}` |
| `run_pls(adata, *, source, response, features=None, n_comps=20, method='plsr')` | `RunPLS` (`plsr` → `pls::kernelpls.fit`, `pls::R2`, `pls::RMSEP`; clean-room solver `_kernel_pls`) | dict (`scores`, `projection`, `loadings`, `stdev`, `x_total_var`, `R2`, `RMSEP`, `response`, `features`) |
| `project_cell_embeddings(query, reference, *, query_source=None, reference_source=None, loadings, n_comps=None)` | `ProjectCellEmbeddings` (`scale = TRUE`, LogNormalize) | DataFrame |
| `find_sm_nn(adata, *, reduction, landmarks, dims=None, k_nn=20, l2_norm=True)` | `FindsmNN` (`nn.method = 'rann'`) | `{'indices', 'distances', 'cells', 'landmarks'}` |
| `find_mm_nn(adata, *, reductions, landmarks, dims=None, k_nn=20, knn_range=200, l2_norm=True, fix_wnn_weights=None)` | `FindmmNN` (`FindModalityWeights` + `MultiModalNN`) | same keys + `weights`, `sigma`, `nearest_dist` |
| `generate_sample_object(adata, *, neighbors, groupby, k_nn=5, normalization_method='ChiSquared', scale_factor=10000.0, rename_column=None, add_metadata=True, cells=None)` | `GenerateSampleObject` | AnnData (samples × landmarks) |
| `prepare_sample_object(adata, *, source=None, response, variable_features, modality='multi', ...)` | `PrepareSampleObject` | dict (`training_cells`, `features`, `cor_test_features`, `landmarks`, `pls`, `embedding`, `neighbors`) |

Parameter mapping:

- `n_cells` = `ncells`; `layer_column` = the obs column that the Seurat v5 assay was split by; `min_cells_per_group` = `min.cells.per.group`.
- `response` = `Y`; `cor_cutoff`/`top_prop`/`min_pct`/`min_cells` map directly.
- `n_comps` = `ncomp`; `method` = `pls.function`.
- `loadings` = `Loadings(reference[[reduction]])[, dims]`.
- `reduction`/`reductions` = `reduction`/`reduction.list`; `dims` = `dims`/`dims.list` minus 1; `k_nn`, `knn_range`, `l2_norm` and `fix_wnn_weights` map directly.
- `neighbors` = the `Neighbor` object `nn.name`; `rename_column` = `rename.group.by`; `add_metadata` = `add.meta.data`; `cells` = `cells.use`.
- `prepare_sample_object` maps its R arguments as follows:
  - `variable_features` = `VariableFeatures(object)`;
  - `reduction`/`n_dims` = `name.reduction.1`/`dims.reduction.1`;
  - `groupby_cor_test` = `group.by.CorTest`;
  - `groupby_sketch` = `group.by.Sketch`;
  - `n_cells_per_group` = `ncells.per.group`;
  - `n_cells_landmark` = `ncells.landmark`;
  - `training_sketch_method`/`landmark_sketch_method` = `*.sketch.method`;
  - `sketch_training` = `sketch.training`.
  - `training_cells`/`landmark_cells` are Python additions. They accept precomputed cell sets, for example R's own sketch.

## Numerical parity (batch 2, measured by the oracle)

The fixed-seed synthetic data are 600 cells × 120 genes, with 7 donors (one of 8 cells), 3 cell types and 2 batches. The leverage large path uses a separate 40 × 8000 sparse matrix. The values below come from the `ORACLE` lines in `validation/seurat6-batch2-logs/` (JSON: `oracle_measured_errors.json`).

| Port | Cases | Measured max error | Test tolerance |
| --- | --- | --- | --- |
| Uniform `sketch_data` / `sketch_data_by_group` | int, named, unnamed-vector and oversize `ncells`; ungrouped; 2 split layers × int / nested list / per-layer `ncells` | selected cells identical in all 8 cases | exact |
| R RNG port | `sample.int`, `sample(prob)` with and without replacement, size 1 | identical to R constants | exact |
| LeverageScore, small path (< 7500 cells, exact SVD vs `irlba`) | 60 features (nv 50, irlba's near-full regime); 119 features (Lanczos regime) | rel 2.8e-14 and 1.5e-6; selected cells identical (both, plus by-group) | rtol 1e-5 |
| LeverageScore, large path (CountSketch + QR + JL) | 8000 cells × 40 features | rel 2.9e-14 | rtol 1e-9 |
| `quick_cor_test` | numeric Y by cell type; categorical Y (2 levels) by cell type; cutoff + top.prop; 3-level Y with cutoff only; `min.cells` skipping | gene lists identical in every case; correlations rel ≤ 2.3e-12 (abs 2.3e-14) | lists exact; rtol 1e-10 |
| ScaleData (training-scale helper) | 60 features | abs 4.4e-16 | rtol 1e-10 |
| `run_pls` (plsr) | scaled single numeric, 2-level categorical, numeric + categorical, 3-level categorical; unscaled dense (`RunPLS.default`) | scores rel ≤ 1.9e-11 (abs ≤ 1.1e-14); projection, stdev, R2 (≤ 5.4e-15) and RMSEP | rtol 1e-8 |
| sklearn `PLSRegression` (discriminating) | unscaled case | default `scale=True` differs; `scale=False` agrees up to sign | must differ at rtol 1e-3 |
| `project_cell_embeddings` | 308 training cells → 600 cells | rel 2.7e-12 (abs 9.8e-15) | rtol 1e-8 |
| `find_sm_nn` | PCA 1:10 with L2 norm, k 10; PLS projection without L2, k 7 | indices identical; distances abs 4.4e-16 | exact / rtol 1e-10 |
| `find_mm_nn`, R `NNHelper` patched to RANN | fixed `c(0.5, 0.5)`, k 5 → 20, knn.range 50; computed weights, k 25, knn.range 500 → 80 | indices identical (100 %); weights 1.2e-15, sigma 5.6e-16, nearest 3.3e-16; squared distance ≤ 6.4e-16 | exact indices; rtol 1e-9 |
| `find_mm_nn` vs **unpatched** R (Annoy) | fixed weights | neighbour-set overlap 0.9998 | > 0.9 |
| `generate_sample_object` | ChiSquared (WNN, 7 donors incl. an 8-cell donor); `cells.use` of 2 donors (5 zero-filled samples); LogNormalize + `scale.factor` + `rename.group.by` + `cells.use`; raw matrix (`return.seurat = FALSE`) from single-modality NN | counts identical; normalised abs 8.9e-16; sample names, landmark names and donor metadata identical | counts exact; rtol 1e-12 |
| `prepare_sample_object` end to end (R `NNHelper` patched to RANN) | multi (fixed weights, LeverageScore landmarks); single; multi with Uniform landmarks and computed weights (k 22) | training cells, gene set and landmarks identical; projection rel 1.6e-11; neighbour indices identical; squared distances ≤ 6.1e-15 | exact sets; rtol 1e-8 |
| Discriminating checks | naive `sample.int` / wrong seed; GSO that also counts landmark cells; QR on reversed rows | all differ from R | asserted |

The WNN distance is `sqrt(clip((1 - affinity) / 2, 0, 1))`. At affinity ≈ 1 the square root turns about 1e-16 of affinity rounding into a 1.05e-8 distance difference: R reports 0 where Python reports 1.05e-8, or the reverse. For that reason the oracle asserts the squared distance (rtol 1e-9, atol 1e-14) and holds the raw distance only to atol 5e-8.

## Deviations from R (batch 2)

1. **Naming.**
   - With a single response, R's `R2`/`RMSEP` row is labelled with the formula variable `Y_mat`. Python uses the response column name, and the oracle asserts both.
   - Layer labels are the values of `layer_column` (for example `b1`), not `data.b1`.
   - `generate_sample_object` keeps the `_LM` row names that GenerateSampleObject creates (whitespace → `_`). Seurat's `CreateSeuratObject` would then turn `_` into `-`; the oracle compares after that mapping. Sample names map `_` → `-` as in `CreateCategoryMatrix`.
2. **Sign convention (`run_pls`, several responses).** The kernel PLS solver is the clean-room `sctidy._r.kernel_pls` (Dayal & MacGregor 1997, algorithm 1; specification and provenance in `docs/cleanroom/kernelpls/`), checked against pls 2.9.0 only as a black box. With several responses the sign of a component's weight vector is not fixed by the method. Python signs each component so that the largest-magnitude entry of `S'w` is positive (S the deflated `X'Y`, w the unit weight vector) and flips `scores`, `projection` and `loadings` of that component together. The oracle aligns signs per component; fitted values, R2 and RMSEP do not depend on the sign. With a single response the rule never flips, and the signs equal R's exactly (asserted).
3. **Explicit inputs.**
   - `LeverageScore` and `prepare_sample_object` need explicit `features` / `variable_features`. Seurat falls back to `VariableFeatures`.
   - Unknown `groupby` columns raise, where R `QuickCorTest` silently uses one group `'all'`.
   - Missing group labels raise in `quick_cor_test`, where R forms an `"NA"` identity. In the sketch functions they are skipped, as in R.
   - Missing responses raise in `quick_cor_test` and `run_pls`, as in R.
4. **Metadata.** R carries the `leverage.score` / `leverage.score.1` columns that `SketchData` wrote into `meta.data` into the sample metadata. The Python sketches never write to `obs`, so those columns are absent (asserted).
5. **Stricter validation.**
   - `knn_range < max(20, k_nn)` raises. R fails only when the per-cell candidate union is smaller than k, and then returns NA neighbours, since `order(...)[1:k]` runs past the end.
   - `cppls`/`spls` raise `NotImplementedError`.
   - `run_pls` raises `TypeError` for sparse input (as R).
6. **Group order.**
   - `quick_cor_test` follows R `Idents`: categories that occur, in category order, otherwise order of first appearance.
   - Sketch groups follow first appearance.
   - Split layers follow first appearance, as in SeuratObject `split()`, even for categoricals.
   - `generate_sample_object` uses factor levels, or the C-locale sort, matching `CreateCategoryMatrix` under `LC_ALL=C`.

No verified R bug was found in the batch 2 functions, so none is copied or patched. The only oracle patch is test-only: it replaces Annoy with RANN (below).

## Boundaries (batch 2)

- **Annoy (approximate NN) is not reproduced.**
  - `find_sm_nn` and `find_mm_nn` use exact Euclidean kNN (cKDTree), equal to R `nn.method = 'rann'`.
  - `FindmmNN` hard-codes `method = "annoy"` in both `FindModalityWeights` and `MultiModalNN`. The oracle therefore replaces `Seurat:::NNHelper` by a `RANN::nn2` wrapper via `assignInNamespace` (test-only; restored afterwards).
  - Against unpatched R the neighbour-set overlap is 0.9998 on the oracle data. Results from default R Annoy runs are not bit-reproducible.
- **irlba.** The small LeverageScore path (< 7500 cells) uses the exact SVD. irlba's Lanczos tolerance limits agreement to about 1e-6 relative (measured 1.5e-6). Selected cells matched in every oracle case, but a near-tie in scores could flip a weighted draw.
- **LINPACK pivoting.** The large LeverageScore path reproduces CountSketch, the dense `base::qr` (LINPACK `dqrdc2`, same sign convention as LAPACK), backsolve and JL with R's RNG streams. Rank-deficient sketches, which R handles by column pivoting, are rejected; as in `LeverageScore.StdAssay`, the call is retried once without zero-variance features. A non-integer `nsketch = 1.1 * n_features` is also rejected.
- **Walker alias sampling.** R's weighted sampling with replacement switches to Walker's alias method when more than 200 entries have `n·p > 0.1`. This is not ported and raises `NotImplementedError`. Among the sketches it is reachable only with `n_cells = 1` in a layer or group of more than 200 cells. JLEmbed and CountSketch never reach it.
- **Neighbour ties.** Equidistant neighbours may be ordered differently from RANN. The oracle uses continuous data without ties.
- **Not ported:**
  - `cppls`, `spls` and `Y.add`;
  - the SCT path of `ProjectCellEmbeddings`, and `scale = FALSE`;
  - `PrepareSampleObject` on split layers (one joined `source` only);
  - BPCells / `IterableMatrix` on-disk methods (not applicable; AnnData holds in-memory or backed matrices).
- **Not reproducible in principle:** default-Annoy neighbours in R; irlba to the last bit.
- None of the batch 2 ports has been run on real research data; all parity claims refer to synthetic oracle data.
