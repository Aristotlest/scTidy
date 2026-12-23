# Patient-aware trajectory statistics (batch5)

## Scope and call

`trajectory_sample_statistics.trajectory_sample_statistics` is a standalone, read-only Gaussian regression interface for continuous expression or regulon scores. It keeps the continuous per-cell pseudotime. It does not compute a mean PT and does not re-estimate DDRTree or the trajectory. The existing Monocle2/3 NB, ZIP, ZINB, BEAM and similar interfaces are unchanged; this is not a replacement for their count likelihoods, for full VGAM, or for a GLMM.

Complete runnable synthetic example: `examples/trajectory_sample_statistics.py`. Input is a cells×features DataFrame (`source='table'`) or AnnData/sctidy_object (explicit `X`, `layer:<name>`, `raw`). raw uses its own feature axis. External metadata must be complete, unique and match barcodes exactly; it is reordered by ID and never matched by position. By default (`invert=False`), `features` keeps the requested order and exact IDs. With `invert=True`, excluded IDs are removed in source order (column order for tables). An empty list keeps all; an omitted list or an empty complement raises `ValueError`.

You must declare `response_scale='continuous_expression'` or `'continuous_score'`. This is the user's statement that the chosen scale suits a Gaussian mean model; it is not a scientific check by the program. Raw counts are not supported, and the data are not silently log-transformed or normalized. Zeros are valid. For scores that are in fact discrete or bounded, the user still has to judge how to interpret means, residuals and effects.

donor_column and sample_column must each be given, and pseudotime_column too for DataFrame input (for AnnData/sctidy_object input `None` reads the recorded pseudotime column, `uns['sctidy']['defaults']['pseudotime']`); these roles may not reuse the same column. A sample is a technical sample/source of observations and is not automatically the same as a biological donor. Each sample ID may map to only one donor; one donor may have several samples. The independent n is the number of donors, not the number of cells or samples. The default `min_donors=6` (it can be set explicitly down to 3, but small-sample reliability is not guaranteed) is not a general standard for sufficient power.

## Exact model and estimand

Uses the established statsmodels OLS, a **cell-weighted** least-squares mean projection. The cluster-robust correction does not change the coefficients and does not make the result patient-balanced; there is no donor-balanced WLS. Donors with different cell numbers contribute differently to the mean fit.

Arbitrary formula execution is not provided. numeric_covariates are explicit continuous additive terms; categorical_covariates are explicit categorical additive terms (observed string levels are sorted, the first is the reference). There are no implicit interactions. The optional group_column/group_value restrict the analysis to one explicit celltype/group. branch_column must be given together with ordered branches (the first is the reference); other branches are explicitly excluded.

Uses the frozen existing `monocle2_smooth.NaturalSplineBasis`: a natural cubic spline is built once on all metadata-valid cells after restriction, default df=3; knots are at quantiles and boundaries are fixed. NA masks of different genes do not re-estimate the basis/levels. Missing or non-finite metadata rejects the whole call; a response NaN is dropped locally for that feature, and inf makes that feature NA. There is no public prediction API, so the basis is never re-estimated on newdata.

Without branch: `Y = intercept + spline(PT) + numeric + categorical + error`.
With branch: also add the branch main effect and `spline(PT):branch`.

- `trend`: joint spline coefficients=0. With branches, this is the trend of the **reference branch**, not the overall trend across all branches.
- `branch_interaction`: all spline×branch coefficients=0. It tests only the difference in trends; the branch main effect is always a nuisance term. This is not BEAM's joint test of main effect + interaction.
- `branch_trend:<level>`: the base spline + interaction coefficients of that branch are jointly zero (the reference is the base). The sign of a single spline coordinate is not interpreted as a slope.

Returns the exact X in `design`, the exact R in `contrasts`, gene-local row IDs in `feature_cells`, `coefficients`, `covariance` and `parameters.spline` (knots/boundary/transform). The large response matrix is not stored again. Multiple results are in one named dict.

## Support, numerical limits and uncertainty

Support, design rank and residual df are recomputed for each feature-local mask. By default at least 20 cells, N>P, and a full-rank design are required; each branch needs at least min_donors eligible donors. Each donor×branch needs at least max(min_cells_per_donor, spline_df+2) cells and a full-rank `[1,spline]` (so enough distinct PT values). The support table contains cells, samples, distinct PT, range, rank and eligible. Branch comparisons also require that, within the intersection of the branch PT ranges, each branch has at least min_donors eligible donors; this avoids fully extrapolated comparisons. It does not guarantee finer distribution overlap or absence of confounding. Each level of a categorical covariate needs at least two donors. Design directions that a single donor could own alone are checked with unit cluster leverage; this is not a proof of identification against all unobserved confounding.

Cell leverage and cluster leverage are pre-checked: thin QR Q, the maximum squared row norm over cells, and the maximum donor `lambda_max(Q_g'Q_g)`; if >=1−1e−8, no inference is made. Constant (including all-zero) responses, numerically deterministic fits, too few donors, unreplicated covariates and rank-deficient designs all keep an NA reason; no significant p is manufactured. The deterministic threshold is residual norm <=1e−10 × centered response norm.

Uses CR1: `V = G/(G-1) * (N-1)/(N-P) * (X'X)^-1 [sum_g s_g s_g'] (X'X)^-1`, `s_g=X_g' residual_g`. It comes from the actual statsmodels `OLS.fit().get_robustcov_results(cov_type='cluster', use_correction=True, df_correction=True, use_t=True)`.

Joint Wald: `F=(R beta)' solve(R V R', R beta)/r`, referred to `F(r,G-1)`. Coefficient t/95% CI use G−1, not the cell residual df. df_num, df_denom, residual_df and covariance_rank are exposed. The cluster score sandwich has rank <=G−1; the rank-deficient full covariance is never inverted. A test is done only when the tested subspace is full rank, r<G, the smallest eigenvalue > largest absolute eigenvalue×1e−10, and > `var(Y)*norm(R (X'X)^-1 R',2)*1e−12`; otherwise the status is `singular_or_insufficient_cluster_test` and p/q are NA. Coefficients have a matching variance floor. The full covariance matrix can be singular while a pre-specified contrast is still estimable; its full inverse is not forced.

`exploratory=True` is an explicit, purely descriptive mode: coefficients and the design matrix can be kept for a single donor (X×beta can describe the training rows), but all inferential p/q/SE/CI are NA and there is no covariance. When the structure does not hold, coefficients are still NA; when a fit exists but support is insufficient, the specific reason is recorded. It is not claimed that ordinary OLS SE removes cell pseudoreplication.

The donor-cluster covariance is **conditional on the supplied estimated pseudotime**. It does not propagate uncertainty from trajectory/root/branch estimation and does not support causal inference. G−1 is a finite-cluster reference, not an exact small-sample test in general. Technical duplicate cells do not increase G; in CR1, (N−1)/(N−P) changes with N, so p is not promised to stay exactly the same after rows are duplicated.

The BH family is **all selected features with status=OK within each named joint term**; failures/NA are not filled with p=1 and do not count in the denominator. Terms are not pooled. Coefficient p values are unadjusted and there is no coefficient q; any extra interpretation strategy must be defined by the user in advance.

## Resources and side effects

Before basis construction or dense gene extraction, the dense workspace estimate for the selected dimensions (default 64 MiB) is checked: X, temporary vectors, selected-feature covariance/coefficients. It is not a hard RSS limit and does not include all overhead from Python objects, the input, or sparse format conversion. Extraction is dense per feature; a sparse source is never fully converted with toarray. backed/lazy is not supported; the input is not changed and nothing is saved automatically.

## Validation limits

Synthetic tests include a three-way numerical check of an independent X/score sandwich, CR1, t/F/CI against statsmodels cov_cluster and the actual robust fit; known trend/null/interaction, confounder adjustment, response sign flip, barcode reordering, independent raw axis, sparse input, valid zeros, support recheck after NA, constant responses, deterministic fits, few clusters, singular covariance, missing branch, insufficient support, single-donor exploratory mode and duplicated technical rows. These are synthetic tests only and do not represent scientific validation on real patient data. No real data, R, installation, network access or saving of analysis results was used.
