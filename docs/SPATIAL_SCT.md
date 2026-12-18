# Native spatial SCT: explicit estimators

Validation reference (2026-11-27): sctransform 0.4.3 and glmGamPoi 1.26.0 in the
R 4.6.2 / Bioconductor 3.24 reference environment. The ports were written from
the sctransform 0.4.2 / glmGamPoi 1.18.0 sources (source line references below
point to those releases) and are now labelled with the validated versions
(`sctransform_version='0.4.3'`; metadata `glmgampoi_reference_version='1.26.0'`;
`'0.4.2'` is rejected with a pointer to the new label). Between the releases,
v2, Poisson and `correct()` outputs are identical; `method='glmGamPoi'`
parameters differ by <= 1.9e-7 relative; the compiled Cox-Reid objective and
score are bit-identical on the 147-row grid; full glmGamPoi design fits differ
by <= 3e-7 absolute in alpha and <= 1e-6 relative in beta/mu; R's sampled cells
and genes are identical. The only behavioural change is the RNG state left after
`vst` (`future.seed=TRUE`), which the native PCG64 streams do not depend on.
All four pinned synthetic fixture directories (public design, sampling,
glmGamPoi stages, Cox-Reid grid) were regenerated under 0.4.3 / 1.26.0 with
the earlier oracle scripts (only the version guard changed).

Called from user code, every public `sctransform_*` entry returns its one copied result as a `sctidy_object` (AnnData input included); "AnnData" below refers to the wrapped object, reachable as `result.adata`.

## Batch implementation partition 1 (private, not a public capability)

`_batch_design` constructs `~ (latent_var):batch + batch + 0`: declared-order
batch intercepts and batch-specific numeric/treatment-factor slopes, without a
global intercept. Missing, unused, one-level and unidentifiable batch designs
fail before fitting. The private `_fit_batch_raw` reuses native full-design CR
and fixed-theta mean fitting. Its `glmGamPoi_offset` batch branch uses zero
offset and fits log-depth interaction slopes, rather than fixing them.
The caller supplies log10 depth computed from the full source before sampling.
A batch-only opt-in resolves float-roundoff objective ties at the Poisson
endpoint; the existing non-batch solver default is unchanged.

Partition 2 adds only private `_regularize_batch`, consuming identical supplied
raw parameters with explicit full gene/cell axes and step-1 IDs. Every coefficient
participates in global-abundance outlier selection; dispersion uses full-cell
global abundance, while each batch coefficient uses support-gene abundance in
that batch's step-1 cells and evaluation abundance in all its cells. The SJ
bandwidth is global. Source batch evaluation is lower-clamped only; uncovered
ksmooth windows retain NA, not extrapolated values. Source regex coefficient
matching and encounter order are preserved. `exclude_poisson` and `fix_slope`
are locally disabled here, not retroactively in sampling/raw fitting.
`fix_intercept=True` is rejected because the source batch design has no global
`(Intercept)`. `od_factor` supports infinite raw theta; nonfinite `log_theta`
transforms fail explicitly rather than silently discarding genes.

Partition 3 adds private `_fit_batch_nonreg` and `_derive_batch`, accepting
identical supplied regularized parameters and exact full-cell/gene axes. The
nonregularized batch design is fitted by the existing fixed-theta NB solver with
the regularized **logMu** as offset (not Mu); infinite theta explicitly uses its
Poisson limit. Nonfinite smoothed coefficients are rejected with no fallback.
Residuals use both designs; correction uses only regularized coefficients and
rebuilds the batch-specific design after median substitution of original numeric
latent metadata, retaining batch membership/levels. It never takes dummy-column
medians. Source factor latent terms reject median correction but allow `as_is`;
nonregularized factor terms remain legal. Source rounding precedes positivity;
correction consumes unclipped Pearson residuals. Deviance at infinite theta is
an explicit mathematical Poisson extension, not parity with source nonfinite
arithmetic. Outputs are private named dictionaries, never automatic AnnData writes.
The caller must isolate libraries and supply full-source depth before selection;
these helpers neither infer libraries nor recompute depth from selected genes.

### Public batch integration (19)

`batch_column=None` is now explicit on `sctransform_glmgampoi`,
`sctransform_glmgampoi_offset`, `sctransform_v2`, and
`sctransform_nb_theta_given`. None preserves the existing nonbatch path. A column
name enables the accepted private chain end-to-end, returning one copied AnnData;
no runtime R, automatic saving, or mutation of input counts/X/raw occurs.
`library_column` isolates fitting populations; `batch_column` is a within-library model
term, never an alias for library pooling. Every full and sampled library design
is preflighted before any library is fitted. Global declared category order and
exact cell/gene IDs are retained; missing/unused/sampled-missing categories and
rank-deficient designs fail without dropping levels.

Batch offset/v2 use **free batch-specific depth slopes and zero offset**, as in
the pinned source branch, not the nonbatch fixed-offset model. Full-source depth
is computed before gene selection. Actual local seeded cell/gene sampling,
eligibility and earlier raw theta rules retain their requested/effective controls;
only the regularization stage locally disables exclusion and slope replacement.
Requested controls and stage-specific effective controls are stored in `uns`,
with raw coefficients/IDs, selected IDs, regularization support and nonreg
coefficients in per-library diagnostics. Models use `theta`, exact source batch
coefficient names, then facade `poisson`/`outlier` flags.

The source's fixed-control raw matrix has incompatible dimensions with a batch
design: public batch calls reject `fix_intercept`, `fix_slope` and geometric
fixed offsets rather than inventing a raw branch. Other source methods remain
unsupported. Batch variable names are ASCII identifiers and batch levels are
nonempty ASCII alphanumeric/underscore literals: Python/R regex equivalence is
not claimed outside this bounded literal subset. Literal overlaps retain source
matching/encounter order. Nonfinite smoothing is an error, not extrapolation or
fallback. Median correction requires float numeric latent metadata; categorical
latent terms need `as_is=True` or correction disabled. Nonreg factors are legal.

Fresh synthetic end-to-end references use identical selected IDs and separate
source-default, tight-stopping, and orthogonal-design tight references. Default
raw parity failures remain recorded; successful converged-reference comparisons
do **not** establish entire upstream compatibility. Residual/corrected errors,
not merely coefficient errors, are retained in the comparison records.
See `examples/spatial_sct_batch_public.py`. Historical nonbatch-only exclusions below
must not be interpreted as exclusions from this explicit batch subset.
No raw-fit default
parity failure from partition 1 is resolved or reclassified by this smoothing test.

## Bounded composition verification (combinations-05)

The public batch integration above supersedes historical nonbatch-only exclusions
below. Three small synthetic compositions are now tested by the portable
`tests/spatial/test_spatial_sct_combinations.py` (fresh fixtures and installed-version R
oracles created in `tmp_path`, no pre-exported reference dependencies):

| Composition | Actual controls |
|---|---|
| Supplied theta, two batches, ordered treatment-factor + numeric regularized terms, factor nonreg | All exact cells/genes; `as_is=True`; includes raw `theta=Inf`; usual floor, rounding and positivity |
| Supplied theta, two batches, numeric regularized/nonreg terms | Actual seeded 36/48 cells and 24/32 genes; `min_variance='model_mean'`, `scale_factor=500`, median target, `do_round=False`, `do_pos=True` |
| Estimated glmGamPoi theta, same batch/factor/numeric/nonreg composition as first row | Full source design, raw CR/trend, SCT smoothing, nonreg and correction end-to-end |

These are **composition tests of existing algorithms**, not newly implemented
estimators. No production numerical code or public signature was changed.
Independent treatment/batch matrices and count-based arithmetic check full-source
depth, fixed-theta/nonreg scores, variance floor, unclipped residuals, clipping +
intercept OLS, and target means excluding nonreg. Median substitution precedes
scale-factor depth overwrite; optional ties-to-even rounding precedes positivity.
Exact axes, sparse/dense equivalence, permutation/key alignment, input
X/counts/raw/metadata preservation and prefit sampled-missing-level errors are
covered. Actual local selected IDs are exported to the R chain; equal R and
NumPy seeds are **not** claimed to select equal cells/genes. R inverse-density
sampling probabilities are checked independently on full-source abundances.

Default R, tightened stopping, and (for estimated glmGamPoi) orthogonal/tight
references are separately retained, with exact nonfinite masks. Frozen numeric
criteria remain `rtol=5e-4, atol=2e-5` for continuous stage values; rounded
correction is checked at `atol=1, rtol=0` (the converged references are actually
identical here). The all-data supplied-theta factor fixture passes even the
default reference; the sampled supplied-theta default fails raw/regularized
parameters and residuals. Original-coordinate glmGamPoi remains discrepant
after tightening. Only the separately
labelled orthogonal/tight glmGamPoi reference passes all continuous stages.
This is **not default upstream numerical parity**, general formula support,
real-data scientific validation or high-throughput acceptance.

Source-illegal batch fixed controls and categorical median correction remain
rejected. Other source-legal combinations outside these three fixtures may be
implemented but remain cross-composition-unvalidated; do not infer that they
are unimplemented. See the directly runnable source-checkout example
`examples/spatial_sct_combinations.py` (no R runtime, no auto-save).

## Fixed-control subset (13)

The native glmGamPoi, offset and v2 entries accept boolean `fix_intercept=False`
and `fix_slope=False`. These are NOT aliases for `glmGamPoi_offset`.
For method glmGamPoi, either flag selects source **fixed Mu**: both raw
coefficients are fixed (intercept from full eligible genes, slope ln(10)), then
CR dispersion is estimated with an intercept-only information adjustment.
There is no mean fit, alpha trend or QL conversion in that raw branch.
Additional regularized predictors with fix flags are rejected before fitting,
as the source's fixed-control coefficient dimensions only cover log_umi.
For offset/v2, the raw estimator remains the accepted offset/CR/trend fit.
When SCT regularization is enabled, requested coefficients are replaced AFTER
smoothing and empirical-Poisson replacement. Without SCT regularization these
post-fit replacements are inactive (explicit effective metadata). v2 still
forces method/Poisson exclusion; it does not force either explicit fix flag.

`use_geometric_mean_offset=True` requires at least one fix flag. Source fixed
intercepts use geometric gene means with **eps=1**, independent of `gmean_eps`
and `use_geometric_mean`. The denominator remains arithmetic mean cell total
of the full eligible-gene matrix; exposures remain original full-source depth.
In offset/v2 it affects the final intercept only with fix_intercept and active
regularization; fix_slope alone does not change that final intercept.

`sctransform_nb_theta_given(adata, *, source, library_column, predictors, covariates,
random_seed, theta_given, ...)` is a distinct source method, NOT a glmGamPoi option.
It shares the native options above (n_cells=None, n_genes=2000 by default).
Supply a numeric Series/mapping with unique exact keys for the full source
feature axis; permutation is aligned explicitly, missing/extra keys fail.
Values must be positive finite or +Inf; bool/string/NA/zero/negative fail before
fitting. Raw NB means use exactly alpha=1/theta, with shrinkage disabled and
no dispersion refit, QL conversion or MASS/Poisson failure fallback. Infinite
theta uses the genuine Poisson limit. **SCT regularization subsequently smooths
theta when enabled**: final theta is not advertised as invariant then.
No-regularization retains source ratio/floor rules, including the 1e-7 floor.
Fix flags affect only post-smoothing replacements in this method. All entries
return one copied AnnData, do not save, and preserve counts/axes/library contracts.
Only this bounded synthetic subset is claimed; batch/categories/formulas and
full upstream compatibility remain incomplete. Example: `examples/sct_fixed_controls.py`.

## Full-library abundance controls (12)

The three native glmGamPoi entries accept `gmean_eps=1`,
`use_geometric_mean=True`, `use_geometric_mean_offset=False`.
Gene abundance is `exp(mean(log(count + eps))) - eps`, including zeros,
computed sparsely over **all cells in the library**, not sampled cells.
`use_geometric_mean=False` substitutes arithmetic gene means. The statistic
actually drives inverse-density gene sampling, SCT regularization x, and the
od_factor transform/inversion; it is never substituted for original cell depth
or glmGamPoi's fitted mean trend. Public sampling diagnostics expose full-axis
`gene_abundance`, density candidate IDs/probabilities (empty if no weighted draw),
and actual selected IDs. Defaults retain the accepted log1p/expm1 path.

Epsilon must be a finite positive real scalar, excluding bool. Zero/negative,
NaN/Inf and numerically nonrepresentable abundance fail before fitting; this is
a bounded native domain, not a claim that R validates identically. Epsilon is
validated but inactive with arithmetic abundance (`gmean_eps_active=False`).
Both requested/effective values are recorded. v2 does **not** override abundance;
its existing Poisson-exclusion override is separate.

Actual pinned 0.4.2 source uses `use_geometric_mean_offset` only inside
`fix_intercept`/`fix_slope` branches; applicability is detailed in subset 13.
Poisson classification/replacement remain arithmetic before an explicitly
requested fixed-intercept replacement. Exposure remains full-source depth,
including ineligible genes. No batch/categories/formula expansion or full
option compatibility is claimed. Example:
`examples/sct_abundance_options.py`. Only synthetic data are validated.

## Residual and correction controls (11)

The three native glmGamPoi entries expose `residual_type='pearson'`,
`return_corrected_umi=True`, `as_is=False`, `do_round=True`, `do_pos=True`.
These affect real native computations; the no-option numerical path is retained.
`deviance` and `none` require explicit `return_corrected_umi=False`; incompatible
correction requests raise before fitting instead of silently omitting a request.
`none` still fits parameters (including optional nonreg), but genuinely skips
residual/correction calculation and creates neither output layer. It rejects OLS
covariates and explicit clipping. Metadata records requested/effective controls,
layer presence and whether the Pearson variance floor actually applies.

Signed NB deviance uses the likelihood ratio (zero-count term is zero); no
Pearson floor is applied. At infinite theta, native deviance explicitly uses the
continuous Poisson limit. **R 0.4.2 and 0.4.3 instead return nonfinite values there**
from Inf*log(Inf/Inf). This is a documented scientific extension, not source
nonfinite parity; genes are neither dropped nor replaced by Pearson. Finite NB
uses equivalent log1p arithmetic. Near y=mu the R subtraction loses precision:
the synthetic oracle retains the strict signed-residual discrepancy (about
9.1e-12 on one fixture) and separately checks squared deviance and signs at the
original 1e-12 arithmetic criterion; it does not claim strict signed parity.
Clipping then intercept/covariate OLS follows the existing facade convention;
no reclip. Correction always uses **unclipped Pearson**, never deviance or OLS.

`as_is=False` median-replaces every numeric regularized latent variable in the
correction target. `as_is=True` retains the per-cell regularized design; it does
not mean returning original counts. `scale_factor` overrides log10 depth AFTER
that choice, preserving other predictors accordingly. Nonreg terms contribute
to the observed mean/residual but never to target means. Optional ties-to-even
rounding occurs BEFORE optional nonnegative bounding. Thus only explicit
`do_round=False` permits fractional derived values, and only `do_pos=False`
permits negatives. The CSR correction layer is float64 derived expression, not
raw counts; original X/count layers/raw/axes remain unchanged. Disabling correction
rejects non-default correction switches and scale_factor. Collisions remain
errors even for disabled output layers. Example: `examples/sct_residual_correct.py`.

## Fit controls (10)

All three native glmGamPoi entries accept boolean `do_regularize=True` and
`exclude_poisson=True` (the latter preserves this facade's existing default,
not R vst's FALSE default). `do_regularize=False` fits every eligible candidate,
forces effective `n_genes=None`, and performs **no SCT smoothing, outlier
replacement, or empirical-Poisson replacement**. Cell sampling remains active;
full-data eligible genes failing sampled detection retain NaN residuals and zero
corrected UMI, with explicit status. Fewer than five genes are allowed here;
positive residual degrees of freedom and full-rank designs remain required.
The accepted glm_gp NB-alpha trend mean refit still occurs, as in the actual R
wrapper; it is distinct from SCT regularization.

With regularization enabled, variance>mean candidate filtering and empirical
Poisson replacement apply only when exclusion is enabled. When exclusion is
FALSE, inverse raw alpha is capped at fitted mean / 1e-4 (including Poisson
alpha=0), before vst's theta floor 1e-7. With exclusion TRUE, infinity is retained
and the full-data moment/raw-theta ratio rule is applied. The unregularized
branch preserves the pinned R singleton-drop quirk: exactly one ratio-hit does
not receive the Inf assignment (`rownames(matrix[mask, ])` becomes NULL).
v2 **overrides** a
requested FALSE exclusion to TRUE, exactly as vst 0.4.2/0.4.3, rather than
rejecting it. Metadata separates `requested_controls` and `effective_controls`;
selection diagnostics include candidate/selected masks and sampled detection.
Smoothing-only controls remain validated but are explicitly inactive when
regularization is disabled. Floors, nonreg mean predictors, clipping, correction
reference, sparse input preservation and copy-only outputs compose unchanged.
See [the executable synthetic example](../examples/sct_fit_options.py).

Validation is synthetic and does not establish complete parity. In one
full-data unregularized free-design fixture the native exact CR optimum is
Poisson alpha=0 whereas the separately labelled orthogonal/tight R reference
returns alpha≈2.42e-7. Strict theta infinity-mask parity still fails (reproduce
with `SCT_REQUIRE_STRICT_THETA_PARITY=1`); this is not an xfail. The separately
labelled scientific criterion compares alpha at the original parameter
`rtol=atol=.03`, and also requires an independently reconstructed initial mean,
full fixed-Mu NB+CR objective, analytic right derivative at zero, finite-difference
check, constrained alpha optimization and prediction/residual/UMI agreement.
The boundary derivative is -0.98839552, predictions differ by <2.9e-10,
residual discrepancy is ≈3.80e-7 and corrected UMI is unchanged on this fixture.
This criterion is a scientific-correctness check, not strict parity.
Default original-coordinate R differences and both infinity-mask
comparisons are retained, not relabelled parity. No numerical
kernel or theta tolerance was changed.
The example resolves the source checkout as adjacent examples do, and is tested
from both the project directory and an unrelated directory with `PYTHONPATH` unset; this is not an installed-
package claim.

## Functional options: bounded first combination subset (08)

The three native `sctransform_glmgampoi`, `sctransform_glmgampoi_offset`, and
`sctransform_v2` entries additionally accept:

| Argument | Implemented values | Scientific effect |
|---|---|---|
| `theta_regularization` | `'od_factor'` (default), `'log_theta'` | Outlier detection and SJ smoothing operate on log10(1+gmean/theta) or log10(theta), with the corresponding inverse transform. |
| `bw_adjust` | positive finite number, default 3 | Multiplies the actual SJ bandwidth for theta and every regularized coefficient. |
| `min_variance` | numeric finite or `-np.inf`; `'umi_median'` (default), `'model_mean'`, `'model_median'` | Pearson variance floor: scalar; (eligible nonzero UMI median/5)^2; per-gene full-cell mean(mu); or median(mu). Model modes use mu, NOT NB variance. |
| `res_clip_range` | ordered numeric pair, infinite bounds allowed; default `None` | Clips residuals before facade OLS; None keeps sqrt(n_library/30), NOT upstream sqrt(n_cells). |
| `scale_factor` | positive finite target depth or `None` | Overrides correction-reference log10 depth; remaining regularized numeric predictors remain at their medians. None preserves median log depth. |

These options affect real fits/derived matrices, not only metadata. Correction
uses the **unclipped floored Pearson residual**, an unfloored reference variance,
then ties-to-even rounding and nonnegative bounding. Clipping is subsequently
applied only to residual output, followed by intercept/covariate OLS without
reclipping. Changing clipping never changes corrected UMI. v2 maps explicit
`min_variance=-np.inf` to `'umi_median'`, exactly its source sentinel override;
other explicit numeric/model floors are retained. Negative finite floors are
valid upstream numeric thresholds (positive model variance dominates them).
All options compose with existing sampling; reference/floors use full cells.
Defaults preserve the previously accepted no-option scientific path.

**Not complete upstream parameter coverage.** Numeric `latent_var_nonreg` is
exposed as `nonreg_predictors`; the literal R keyword is not an alias.
`batch_column`, interactions/general formula expansion, other method backends,
`theta_estimation_fun` and other output-only vst switches remain unexposed.
Abundance and fixed controls are described in subsets 12/13; `theta_given`
only belongs to the explicitly named nb_theta_given entry. Residual/correction
controls above do not complete priority 3 or the upstream parameter space.
The older nb/nb_offset facades do not expose the new options. Private
`fit_glmgampoi` core options remain distinct; its dispersion/shrinkage controls
are not SCT facade arguments and QL posterior is never SCT theta.

Categorical predictors use explicitly declared pandas `Categorical` columns in
`predictors` (glmGamPoi/nb_theta_given) or `nonreg_predictors` (all four native
entries). Treatment coding uses the declared category order, first level as
reference, intercept plus k-1 columns named term+level, matching explicit R
`contr.treatment`; ordered categories also use treatment, not contr.poly. Plain
string/object columns are rejected. Missing values, one-level factors, unused
levels, name collisions and unidentifiable full/library/sampled designs are
rejected before fitting. Libraries retain the full global schema; absent levels
are not dropped. Actual columns, levels, reference and ordering are stored under
`uns[method]['categorical_design']` and survive h5ad. Numeric-only outputs and
metadata follow the existing path.

Pinned R `correct` rejects median correction with categorical regularized
latent_var. Therefore such inputs require `as_is=True` or
`return_corrected_umi=False`, explicitly; no dummy-median correction is invented.
Nonregularized factors remain absent from the correction target. This bounded
support is not general formula or batch-specific estimator compatibility.
See `examples/sct_categorical_design.py`.

`nonreg_predictors=()` optionally names distinct finite numeric or explicitly
categorical obs columns.
A separate full-cell intercept + nonreg design is validated for rank, conditioning
and positive residual df in every library before any fit. Names must be unique
and disjoint from regularized predictors, OLS covariates and reserved schema
names. Constant, missing, nonfinite and dependent columns raise; no term is dropped.
The accepted general numeric-alpha fitter estimates NB coefficients at fixed
`alpha=1/theta` with fitted regularized logMu as offset and shrinkage disabled.
Infinite theta uses the Poisson limit, and ineligible genes retain NaN nonreg
coefficients. This stage uses every cell even when regularized fitting samples.
Coefficients/status live separately under `diagnostics[library]['nonreg']`, with
`nonreg_coefficient_names` in metadata; regularized models keep their schema.
Residual means combine both linear predictors. As pinned `correct()` specifies,
the correction target uses **only regularized coefficients** at median numeric
predictors and selected reference depth; nonreg coefficients enter through the
unclipped residual, with no median nonreg removal. Clipping and facade OLS follow.
Failures raise without fallback or partial output. See `examples/sct_nonreg.py`.
Nonreg validation distinguishes **converged scientific correctness** from optional
**default R numeric parity**. Tests compare tight R (`glm.control(epsilon=1e-12,
maxit=100)`) AND a separate SciPy NB likelihood/score/observed-information optimum
at the original coefficient/residual `rtol=atol=3e-5` and corrected-UMI `atol=1`.
The actual default `get_model_pars_nonreg` outputs and frozen comparisons are
always retained as `default-parity-evidence.json` and `default-stopping.json`;
a successful correctness test does NOT mean default parity passed. Set
`SCT_REQUIRE_DEFAULT_NONREG_PARITY=1` to enforce the original optional default
contract: the sampled free-design fixture still fails 1/60 coefficients (maximum
absolute difference 5.17369676e-5). No tolerance or native solver was changed.
Independent all-gene evidence puts native within 3.67e-8 of the optimum there,
versus default R 5.18e-5, with positive observed information. The default
prediction perturbation is <0.001 unrounded corrected UMI and below each entry's
half-integer boundary distance; all rounded UMI remain identical on these
synthetic fixtures. This fixture-specific boundary check is not a universal
rounding guarantee or a relaxed default coefficient-parity tolerance.
Next subsets remain do_regularize/exclude_poisson, residual types and correction
switches; this is not complete parameter-combination coverage.
Historical fixed-option descriptions below are defaults unless this section
explicitly lists an implemented override.

## Actual upstream sampling (0.4.2 migration, validated on 0.4.3)

`v2` now defaults to `n_cells=2000, n_genes=2000`. Public
`glmgampoi` (free slope and numeric predictors) and `glmgampoi_offset`
default to `n_cells=None, n_genes=2000`, following non-v2 vst defaults.
**Python `None` means all**, including v2; it is deliberately not R v2 NULL,
which upstream changes internally to 2000. Explicit `None, None` preserves
the accepted all-data numerical path. Budgets above availability do not shuffle.
The older nb/nb_offset facades remain all-data only, pending a later subbatch.

Order, inspected in the installed sctransform 0.4.2 `vst/get_model_pars`:

1. Compute cell depth from all selected-source genes, before eligibility.
2. Retain genes detected in at least min_cells full-input cells (integer counts
   make upstream >=0.01 equivalent to >0).
3. Uniformly sample cells **without replacement**, not stratified by depth.
4. Require min_cells detections within selected cells for fitting candidates.
5. Exclude candidates whose **full-cell** variance <= full-cell mean.
6. If needed, sample genes without replacement with weights
   `1 / (density(log10(full-cell geometric mean)) + machine epsilon)`.
   This is inverse-density weighting, not strata. R Gaussian `density`, bw.nrd,
   adjust=1, 512-point grid and linear `approx` are independently implemented.
   All-equal abundances give nonpositive bw.nrd and fail, as upstream does.
7. Fit the actual selected genes on selected cells, preserving draw order;
   smooth selected fits onto **all full-input eligible genes**, then compute
   full-cell residuals/corrected UMI. Full-input reference medians and the
   eligible full-input nonzero UMI floor are retained. Low mean <0.001 is an
   additional regularization Poisson replacement, not an earlier sampling filter.

The named unsigned-32-bit seed drives only local NumPy PCG64. Each library
uses SeedSequence([seed, SHA256(UTF-8 label) words in little-endian order]);
streams are independent of encounter order and do not mutate global RNG.
A standalone pooled fit uses label `pooled`; to reproduce a named-library fit,
retain that label. Streams are **not R bit-identical**; identical seeds need
not select identical IDs. Like upstream positional sample, permutations can
change selected IDs; tied weights are not perturbed or arbitrarily stratified.
Full-data paths retain the accepted exchangeable NB-trend tie policy, which
differs from upstream's input-order ties.

Sampling diagnostics store selected cell/gene IDs, actual/requested budgets,
strategies, RNG and stage order, not a second count matrix. Unselected eligible
genes have no raw fit; only selected fits form regularization support.
All library selections and sampled design rank/conditioning/positive residual
df are checked before fitting. Tiny budgets or insufficient support raise;
no predictor is dropped and no budget is silently enlarged.
Existing bounded output/library entry guards still apply; this is not a scale
or performance promise. Run `examples/sct_sampling.py` for a real small fit.

Historical all-data descriptions below describe explicit `None, None` only;
new default sampling supersedes their old default/seed statements.

## Native general numeric-design glmGamPoi fitting

```python
from sctidy._kernels.sct_glmgampoi_model import fit_glmgampoi
fit = fit_glmgampoi(counts_genes_by_cells, design_cells_by_coefficients,
                   offset=0., size_factors=False,
                   overdispersion=True, overdispersion_shrinkage=True)
```

This exported function independently implements the glmGamPoi scientific
(1.18.0 source, validated against 1.26.0)
stages for a full-rank numeric design, including an explicit intercept, free
log-depth slope and multiple continuous/binary covariates. Supply expanded
numeric columns yourself; formulas/categories, ridge, global dispersion and
subsampling are unsupported. The model is `log(mu)=X beta+offset+log(size_factors)`.
Size factors default to **False**, deliberately differing from upstream implicit
normalization. Positive numeric scalar/cell vectors or explicit `'normed_sum'`
are supported; no automatic depth offset is added to a log-depth design column.
Offsets may be scalar, cell vector or genes × cells matrix. They are not centered
for moment initialization. Explicit size factors are not renormalized.

One named dict contains `beta`, raw NB `alpha`, `theta`, final `mu`,
`initial_alpha/initial_beta/initial_mu`, `alpha_for_mean`, `shrinkage`, axes,
`usable`, `residual_df` and per-gene stage diagnostics. DataFrame counts preserve
gene/cell IDs/order; indexed design must match exactly. Sparse counts remain
unmodified and are densified one gene at a time; returned means are dense.
No R, saving, filtering or fallback estimator is called. Inspect `usable` before
using final parameters. Invalid input, rank deficiency, condition number >1e10
and nonpositive residual df raise. All-zero genes return zero Mu/alpha with
unidentified NaN coefficients and unusable status. Numerical range failures,
mean nonconvergence and dispersion search boundaries remain explicit failures.
Poisson alpha=0 is usable with a boundary status, not interior convergence.

Order is moment alpha → fixed-alpha mean → raw dispersion at **initial Mu** →
optional NB-alpha abundance trend and distinct QL prior/posterior → mean refit
at NB trend (or raw alpha if shrinkage is False). Full-design CR uses
`-0.495*logdet(X' diag(mu/(1+alpha*mu)) X)` and df=`n_cells-rank(X)`.
`overdispersion=False` fits Poisson; a scalar/gene vector supplies fixed alpha.
For those options, explicitly disable shrinkage when a fixed-alpha final fit is
wanted. QL posterior never becomes NB alpha/theta. Prior failures remain visible
in `shrinkage['prior']`; mean usability and prior convergence are separate.
The exact objective derivative differs from upstream's ridged supplied score;
exchangeable abundance ties differ from upstream input-order ties. The bounded
log-alpha search is [1e-16,1e16] plus exact Poisson, with a 257-point bracket mesh;
no throughput or optimizer-status parity is claimed.

The synthetic R reference (glmGamPoi 1.26.0; originally 1.18.0) retains both default deviance stopping and a
single diagnostic run with compiled beta tolerance tightened to 1e-14. Default
R multivariable means exceed the frozen comparison tolerance at some entries;
that limitation is retained rather than widening tolerances. The stricter
compiled reference tests the same fitting stages with improved mean convergence.
Run `examples/glmgampoi_design.py` for a tiny free-slope multivariable example.
The public free-slope integration is available below. Actual upstream cell/gene
sampling is integrated in the public facades; the standalone general fitter
remains deterministic and does not select data. Further option combinations
remain a subsequent batch. Explicit all-data numerical paths are preserved.

## Public free-slope and numeric-predictor SCT

```python
from sctidy.spatial.sct import sctransform_glmgampoi
result = sctransform_glmgampoi(
    adata, source='layer:counts', library_column='library_id',
    predictors=['numeric_condition', 'binary_indicator'],
    covariates=['pct_mt'], random_seed=812,
)
```

`predictors=[]` gives a free log10-depth slope alone. Numeric (including binary)
`obs` predictors enter `log(mu) = intercept + slope*log10(depth) + predictors@beta`.
There is **no depth offset** or implicit size factor. `covariates` are a separate,
explicit post-clipping OLS design, not NB predictors. Predictors correspond to
upstream regularized `latent_var`: every coefficient participates in outlier
selection and SJ/ksmooth smoothing. Separate numeric `latent_var_nonreg` is
available through `nonreg_predictors` as described above; other exclusions include
which upstream fits separately with fixed theta and an offset; it is not OLS.
No formula/category expansion or interacting batch design is inferred.

One copied AnnData contains named `sct_residuals` and sparse `sct_corrected` layers,
with gene-aligned matrices/statuses in `uns['sct_glmgampoi']`. X, source counts,
raw, axes and spatial metadata stay unchanged. Each library is fitted independently;
all libraries undergo rank/conditioning/positive residual-df preflight. The metadata
provides `coefficient_names`, `design_map`, `parameter_columns`, raw parameters,
raw alpha, NB-alpha trend, support, validity and stage statuses. Raw theta is
inverse raw CR alpha; mean coefficients are refitted at NB trend, never QL theta.
Empirical Poisson genes receive the upstream offset replacement, with other
predictor coefficients zero. All-zero/ineligible genes have explicit statuses,
NaN residuals and zero derived UMI; their original counts are retained.
Any attempted numerical fit failure raises without returning a partial result.

This bounded entry defaults to all cells and up to 2000 fitting genes;
explicit None/None selects all. It uses exclude_poisson=True, od_factor,
bw_adjust=3, gmean_eps=1 and umi_median variance floor. Seed now drives the
local sampler described above.
Corrected UMI uses the **unclipped** floored Pearson residual, with every NB
predictor and log10-depth at its own library median, following upstream
`correct(as_is=False)`; target variance is not floored, then ties-to-even rounding
and nonnegative truncation are applied. A binary median can therefore be 0.5.
Residuals are clipped to sqrt(n_library/30), then OLS including intercept is applied
without reclipping; this clipping/OLS is a facade convention, not vst defaults.
No saving, PCA, UMAP, R runtime or alternative NB fallback occurs.
Dense outputs are bounded by `max_dense_bytes` (see the resource note under the fixed-offset entry).

Pinned SCT 0.4.3/glmGamPoi 1.26.0 synthetic public references were used
(regenerated from the 0.4.2/1.18.0 oracle script).
Both default and tight-mean
original-coordinate R outputs fail the frozen tolerance for this fixture.
Source inspection and a QR probe identify the upstream LU objective's negative
pivot floor as an additional coordinate sensitivity. A separately labelled
orthonormal-design, tight-mean reference transforms Beta back before unchanged SCT
regularization and correction; native outputs match that coordinate-stable exact
scientific equivalent. This is **not default upstream numerical parity**. Objective
and score checks are recorded separately; tolerances were not widened.
Run `examples/sct_glmgampoi_design.py` for actual public invocations.

## Versioned native vst v2 (sctransform 0.4.3)

```python
from sctidy.spatial.sct import sctransform_v2
result = sctransform_v2(
    adata, source='layer:counts', library_column='library_id',
    covariates=['pct_mt'], random_seed=812, sctransform_version='0.4.3',
    n_cells=None, n_genes=None,
)
```

One call returns one independent AnnData, without R, saving, PCA or UMAP.
This targets **sctransform::vst(vst.flavor='v2') 0.4.3**, not the Seurat
SCTransform wrapper. Metadata is `uns['sct_v2']`; output layers and preservation
semantics match the explicit entries below. All existing SCT layer/metadata
collisions are rejected in both directions. Old numerical entry outputs stay
unchanged.

The example explicitly opts into all-data fitting using None/None. Omitted
budgets instead use 2000/2000. Positive integer budgets select actual fitting
subsets; **upstream v2 turns NULL n_cells into 2000**, unlike explicit Python
None/all. The required uint32 seed drives only the local sampler, never global
RNG. Unknown versions/scientific options fail; other settings remain fixed.

Actual pinned source inspection and a version-asserted synthetic R v2 oracle
establish that v2 selects glmGamPoi_offset, excludes Poisson genes and changes
the default variance floor to umi_median. It does not assign fix_slope=True;
fit_glmGamPoi_offset itself returns the constant ln(10) slope. With all-cell/
all-gene choices aligned, its scientific path equals the accepted explicit
fixed-offset core below (confirmed by R all.equal for parameters, residuals
and corrected UMI). There is no scientifically justified different estimator
to invent. Native v2 has its own version/options contract, adapter and metadata,
while sharing the accepted native mean/CR-alpha/trend/SCT regularization core.
No ordinary NB or R fallback is allowed; QL posterior is never NB alpha/theta.

Regularization is geometric mean epsilon 1, od_factor, bandwidth adjustment 3,
MAD outliers and empirical-Poisson/low-mean exclusion. Residual floor is
`(median(nonzero eligible UMI)/5)^2`. Corrected UMI follows vst's `correct`
path using the **unclipped floored residual and unfloored target variance**,
not `correct_counts`, whose separate helper recomputes unfloored residuals.
Postprocessing uses this facade's sqrt(n_library/30) clip then intercept plus
explicit covariate OLS (no reclip/scale), not raw vst's default sqrt(n_cells)
clip. Depth comes from the full selected source before eligible-gene filtering.
Libraries fit independently; ineligible genes retain NaN residuals and zero
*derived* corrected counts, without changing original counts or feature axes.

The former entry-count guards were replaced by `max_dense_bytes` (batch 10).
Raw dispersion uses the exact glmGamPoi 1.26.0 port (batch 10c, see "Dispersion
solver" below). This is not
full glmGamPoi, sampling parity, large-scale throughput
or real-data scientific validation. Run `examples/sct_v2.py` directly from the
checkout or any working directory (the example explicitly resolves the checkout
module directory; this is not a packaging claim).

## Dispersion solver (batch 10c)

Every `glmGamPoi_offset` path (`sctransform_glmgampoi_offset`, `sctransform_v2`,
`run_sctransform`, and the fixed-Mu `fix_intercept`/`fix_slope` branch of the
numeric-design fit) estimates the raw Cox-Reid overdispersion with an exact port of
glmGamPoi 1.26.0 `overdispersion_mle(y, mean = Mu)` for the intercept design
(`sctidy/_kernels/glmgampoi_overdisp.py`), i.e. `conventional_overdispersion_mle` as called
inside `glm_gp(~1, offset, size_factors = FALSE)` and by
`sctransform:::fit_overdisp_mle`:

- all-zero counts give alpha = 0, and Mu = 0 is replaced by 1e-6;
- far-left rule: if the Cox-Reid score at alpha = 1e-8 is negative, alpha = 0
  (theta = Inf, status `poisson_boundary`);
- otherwise R's `nlminb` minimises the negative Cox-Reid log-likelihood in
  log(alpha) on [log(1e-16), log(1e16)] from the moment start (0.5 if not positive),
  `iter.max = 200`, with the Hessian; if that does not converge, again without the
  Hessian, then without Hessian and without the Cox-Reid term (glmGamPoi's fallback
  chain). The estimate, iteration count and message are R's.

`nlminb` is a literal port of R 4.6.2 (`nlminb.R`, `port.c`, and the PORT routines
`DRMNHB`/`DRMNGB` with their callees from `portsrc.f`; `sctidy/_r/nlminb.py`). The
three likelihood functions keep the C++ summation order; `make_table_if_small`
reproduces the libstdc++ `unordered_map` iteration order; the special functions are
R nmath `digamma`/`trigamma`/`lgammafn` and the C library `lgamma`. The kernels run
under numba when it is installed and as plain Python otherwise; both are bitwise
identical.

The step-1 raw fit itself follows sctransform 0.4.3 `get_model_pars`: one
`glm_gp(~1, offset = log(10^log10_umi), size_factors = FALSE)` per bin of 500 genes,
in step-1 order. Per bin: moment dispersion (matrixStats 1.5.0 `rowVars`/`rowMeans2`
arithmetic), Newton intercept fit (`fitBeta_one_group`, tol 1e-8), Mu, raw
overdispersion, the `loc_median_fit` dispersion trend of that bin
(`npoints = max(0.1 * bin size, 100)`), and a second Newton fit at the trend. The
fixed-Mu branch builds Mu as R does: `exp(intercept + log(10) * log_umi)` with one
fused multiply-add per entry (R's BLAS `tcrossprod`) and the C library `exp`.

Every stage is bitwise equal to R 4.6.2 / glmGamPoi 1.26.0 / matrixStats 1.5.0 on the
validation data (27 `nlminb` cases, 240 synthetic genes, a two-bin 600-gene
`glm_gp` fit, and all 2,000 Visium step-1 genes; `tests/_kernels/test_glmgampoi_overdisp_exact.py`).
Exactness depends on the C library (`exp`, `log`, `pow`, `lgamma`, `fma`) and the
BLAS `dgemv` used for the Cox-Reid sums rounding as R's do; this holds on the
validation machine (glibc, OpenBLAS) and is not claimed for other platforms. The
`optimize()` fallback of `fitBeta_one_group` (Newton not converged in 100 steps) is
not ported; that case raises.

glmGamPoi is not invariant to cell order (sequential sums, Newton and `nlminb`
stopping rules). On the 16 x 20 synthetic fixture of
`tests/spatial/test_spatial_sct_glmgampoi.py`, R's overdispersions move by up to 1.4e-7
(relative) under a cell permutation; the port reproduces both orders bitwise. Gene
order within a bin does not change the result. scTidy SCT results therefore depend
on cell order, as R's do: on that fixture the Pearson residuals of the two orders
differ by up to 5e-9 (absolute; median 7e-11), and corrected
counts are identical; the permutation tests compare each order with live R on the
same input instead of asserting order invariance.

The diagnostic schema is unchanged. `objective`, `iterations`, `evaluations`,
`nlminb_convergence` and `message` are R's; `stage` names the step of the fallback
chain. The former Decimal solver (`sctidy/_sct_glmgampoi_solver.py`) and the score-root
delegation of batch 10b were removed. `_glmgampoi_122.overdispersion_mle` delegates
one-column designs to the exact port; designs with more columns (TrajDE) keep the
documented score root.

Theta cap: v2 (`exclude_poisson = TRUE`) allows infinite theta, so theta = 1/alpha
without a cap. With `exclude_poisson = FALSE`, theta = min(1/alpha,
rowMeans(Mu)/1e-4) with the final Mu, as before.

Poisson rules after fitting (`get_model_pars`, `reg_model_pars`): theta becomes Inf
where theta_mm/theta_mle = mean^2/(var - mean)/theta < 1e-3. Pinned R selects these
genes with `rownames(model_pars[mask, ])`. With exactly one hit, R drops the matrix
to a vector whose rownames are NULL, and no gene is changed. scTidy reproduces this
in the regularized, unregularized and batch paths: a single hit keeps its finite
theta, two or more hits all become Inf. The facade takes mean and variance from
R's `rowMeans`/`row_var` arithmetic (`_sct_sampling._r_row_stats`). A gene whose
variance equals its mean is therefore Poisson exactly as in R (`row_var - rowMeans`
= -5.6e-17 for gene572 of `beyond_old_budget`). The explicit spatial entries keep
their sum-of-squares variance.

## Seurat SCTransform facade (`sc_sctransform.run_sctransform`, batch 10)

`run_sctransform(data, *, source, library_column=None, ...)` reproduces Seurat 6.0.1
`SCTransform(object, assay, vst.flavor = "v2")` for one counts layer (sctransform
0.4.3, glmGamPoi 1.26.0 as reference). It is also `sctidy_object.run_sctransform`.
Every default was read from the R 4.6.2 sources (`SCTransform.StdAssay`,
`SCTransform.default`, `FetchResidualSCTModel`, `vst`, Seurat `src/sctransform.cpp`):

| Seurat / sctransform argument | scTidy argument | Default |
|---|---|---|
| `ncells` (vst `n_cells = min(ncells, ncol)`) | `n_cells` | 5000 |
| vst `n_genes` | `n_genes` | 2000 |
| vst `min_cells` | `min_cells` | 5 |
| `variable.features.n` | `n_top_genes` | 3000 (`None`: use the threshold) |
| `variable.features.rv.th` | `variable_features_rv_th` | 1.3 |
| `clip.range` | `clip_range` | `None` = ±sqrt(ncol/30) (scale.data); statistics use ±sqrt(ncol) |
| `do.correct.umi` | `do_correct_umi` | True |
| `do.center` / `do.scale` | `do_center` / `do_scale` | True / False |
| `return.only.var.genes` | `return_only_var_genes` | True |
| `seed.use` | `random_seed` | 1448145 |
| `vars.to.regress`, `conserve.memory`, `residual.features` | same names | None / False / None |
| `new.assay.name` | `key_added` | `'sct'` |

Fitting reuses the accepted native v2 estimator (`glmGamPoi_offset`,
`exclude_poisson=TRUE`, `od_factor`, `bw_adjust=3`, `min_variance='umi_median'`).
The output stage reproduces the Seurat C++ kernels exactly:
`SCTResidualStatsAndCorrected` (min variance `(median(counts@x)/5)^2` over the model
genes, residual statistics with clip ±sqrt(ncol), mean `sum/n`, variance
`(sq - sum*sum/n)/(n-1)`, corrected counts `nearbyint(target_mu + r*sqrt(var(target_mu)))`
with `target_log_umi = median(log_umi)`, negatives to 0) and `SCTPearsonResidualMatrix`
(clip, then center by `row_sum * (1/n)`). Like the C++ kernels it uses the first
gene's `log_umi` coefficient when all coefficients are within 1e-12 (first selected
gene for scale.data). VariableFeatures are `sort(residual_variance, decreasing =
TRUE)` (stable: ties keep gene order), top `n` or `>= rv.th`. scale.data holds the
variable features in gene order (`intersect(rownames(counts), VariableFeatures)`),
or every model gene when `return_only_var_genes=False`.

Sampling follows R's stream. `set.seed(random_seed)` (Mersenne-Twister, Inversion,
Rejection), `sample(colnames(umi), n_cells)` when `n_cells < ncol`, step-1 genes
detected in >= `min_cells` sampled cells, Poisson exclusion on the all-cell
`row_var - rowMeans`, then `sample(genes_step1, n_genes, prob = 1/(approx(density(
log10 gmean, bw = "nrd"))$y + eps))`. The row statistics (`row_gmean`, `row_var`,
`rowMeans`), `bw.nrd`, `BinDist`, the kernel ordinates, `approx` and the sequential
sampler are reproduced bitwise. Only R's FFT inside `density()` is not (numpy's
pocketfft rounds differently, about 1e-13 relative in the weights). Each gene draw
is therefore certified: the uniform must lie more than `4*tau + 4*n*2^-53`
(`tau = 1e-10`) from both cumulative boundaries, and the drawn gene may not have a
near-tied weight (relative gap <= 4*tau). Draws that fail the certificate do not
change the result. They only produce a RuntimeWarning and are recorded under
`uns[...]['rng']['certificate']`. On the Visium slice below, 3 of 2,000 draws were
near-tie flagged and all 2,000 sampled genes still matched R. Gene sampling is
active when `n_genes` < number of step-1 candidates; cell sampling is active when
`ncells < ncol`.

Outputs (copy by default; `inplace`, `overwrite`, `key_added`; never saved):
`layers['<key>_counts']` corrected counts (sparse; genes below `min_cells` are
zero, Seurat drops them from the SCT assay), `layers['<key>_data']` = log1p,
`obsm['<key>_scale_data']` (cells x scale features, dense float64; names in the
record), `var['<key>_*']` (`modeled`, `step1`, `detection_rate`, `gmean`,
`amean`, `variance`, `residual_mean`, `residual_variance`, `theta`, `intercept`,
`log_umi` coefficient, `variable`, `variable_rank`), and the JSON/h5ad-safe record
`uns['sctidy']['sctransform'][key]` (versions, parameters, sampled cell and gene
IDs, certificate, min variance, target log UMI, variable and scale features).
With `do_correct_umi=False` the counts layer is the input counts (all genes).

Memory and chunking: residual statistics for all model genes are computed in gene
chunks. `max_dense_bytes` (default 4 GiB) must cover the dense scale.data output
plus `8 * 8 * n_cells` bytes per chunk column; `chunk_size` (genes per chunk,
default as large as the bound allows) is an execution parameter only. Per-gene
sums run sequentially over cells, as in single-threaded Seurat (`Seurat.nthreads`
default 1), so results are bitwise invariant to chunk size (tested).

Not reproduced (these raise): `do_scale=True`, `do_center=False`, `vars_to_regress`,
`conserve_memory=True`, `residual_features`, `reference.SCT.model`, and
`do_correct_umi=False` together with `return_only_var_genes=False`. Multiple
libraries also raise. Multi-layer Seurat ranks VariableFeatures by `table()` and
median rank, with locale-dependent tie order, so `library_column` may name only a
single library. Zero-total cells raise (log10(0) in R).

Validation (live R 4.6.2 oracle, `tests/pp/test_sc_sctransform_r_oracle.py`, opt-in):
seven fixed-seed synthetic configurations: ncol < ncells; ncol > ncells; gene
sampling; `variable.features.n = NULL` with rv.th; exact residual-variance ties;
sparse input with `return.only.var.genes = FALSE`; and 150 x 800 (beyond the old
budgets). Sampled cell and gene sets match exactly. Fed with R's regularized
parameters, the output stage is bitwise equal (log_umi, min variance, residual
mean and variance, scale.data, corrected counts, VariableFeatures order). End to
end, all seven configurations pass rtol 0.03. With the exact glmGamPoi port (batch 10c)
the observed maxima are: theta relative 4.4e-15, intercept relative 1.6e-15, residual
variance relative 1.2e-14, scale.data absolute 9.8e-15, corrected counts 0;
VariableFeatures set and order exact in all seven (batch 10b, score root: theta
7.9e-8, residual variance 2.9e-8).

Real data (Visium mouse brain anterior, 2,695 spots x 32,285 genes; 18,270 model
genes): R `SCTransform(assay = "Spatial")` took 18.3 s with a 2.9 GB peak RSS on a
single thread. On the Python side, the R-stream selection took 3.8 s, and the sampled
cells (2,695) and genes (2,000) were identical to R, as were the gene attributes
(gmean, detection rate, variance) and `log_umi`. The output stage fed with R's
parameters took 4.3 s plus 0.4 s for scale.data at a 2.9 GB peak RSS. It was bitwise
equal to R for residual variance and mean, the 3,000 VariableFeatures in order,
scale.data and corrected counts (0 mismatches). With the exact glmGamPoi port (batch 10c), the complete Python `run_sctransform` of
this slice took 25 s on a single thread (step-1 fit about 5 ms per gene) at a 3.4 GB
peak RSS (batch 10b score root: 267 s; former Decimal solver: about 68 h). Sampled
cells and genes and the 18,270 model genes matched R; 2,633 genes had theta = Inf in
both. Regularized theta differed by at most 9.0e-14 (relative), intercept 6.0e-15,
residual variance 9.4e-14, residual mean 2.0e-13 (absolute) and scale.data 3.5e-13.
The 3,000 VariableFeatures were identical in order, and corrected counts were equal in
all 49.2 million entries. In the raw step-1 fit (2,000 genes; R's `log_umi` from
the min_cells-filtered genes as in that run) all intercepts and all finite raw theta
were bitwise equal to R, and the 78 regularization outliers were the same genes.

## Native fixed-offset glmGamPoi-compatible entry

```python
from sctidy.spatial.sct import sctransform_glmgampoi_offset
result = sctransform_glmgampoi_offset(
    adata, source='layer:counts', library_column='library_id',
    covariates=['pct_mt'], random_seed=812, min_cells=5,
)
```

This explicitly targets `sctransform 0.4.3 method='glmGamPoi_offset'` with
`glmGamPoi 1.26.0`, `exclude_poisson=True`, `fix_slope=True`,
`fix_intercept=False`, geometric means with epsilon 1, `od_factor`
regularization, bandwidth adjustment 3, and `umi_median` residual floor.
The model is **log(mu) = intercept + log(depth)**, not a free log10-depth
slope. It is NOT the upstream `glmGamPoi` free-slope method, general-design
support, or SCTransform v2. Existing `nb` and `nb_offset` estimators are unchanged.
No R is called during analysis; R is used only in synthetic validation.

Source inspection of the actual installed versions established the sequence:
1. Per 500-gene bin, `glm_gp(~ 1, offset = log(10^log10_umi), size_factors = FALSE)`
   exactly as glmGamPoi 1.26.0 runs it: moment dispersion
   (`xim = 1/mean(colMeans2(exp(offset)))`), Newton intercept fit, Mu, raw Cox-Reid
   NB alpha (exact `overdispersion_mle` port, see "Dispersion solver").
2. Local weighted-median **NB-alpha trend** of the bin (glmGamPoi `loc_median_fit`,
   `npoints = max(0.1 * bin size, 100)`) on the first-fit Mu row means; refit the
   intercept at that trend from the first-fit intercept.
3. SCT receives theta = **1/raw alpha** and the trend-refitted intercept, exactly
   the source roles used by `fit_glmGamPoi_offset`. It does not receive inverse
   trend alpha or a QL posterior. SCT applies theta-ratio replacement (<.001),
   theta floor 1e-7, MAD outlier exclusion, SJ bandwidth/normal ksmooth smoothing
   of `log10(1+geometric_mean/theta)` and intercept, and Poisson replacement.
4. Pearson residuals use `max(mu+mu²/theta, (median(nonzero eligible UMI)/5)²)`.
   Corrected UMI uses these *unclipped* residuals, the median log-depth target,
   **unfloored target variance**, ties-to-even rounding and nonnegative bounding.
   Output residuals are clipped at sqrt(n_library/30), then OLS against intercept
   plus explicit numeric covariates; no second clip or variance scaling.

Only `_loc_median_fit` from the private shrinkage module is consumed. Standalone
QL prior/posterior and spline shrinkage remain separate: they are not needed to
compute the trend or SCT output and are not called. No QL-to-NB conversion exists.
Raw CR alpha, the trend and the refitted intercept are bitwise equal to R (see
"Dispersion solver"). `loc_median_fit` orders abundance ties as R's stable `order()`
does. Every port outcome is a value R also returns, so none raises: the far-left
Poisson result (alpha = 0) and the nlminb bounds are usable and flagged
`poisson_boundary`, `lower_boundary` or `upper_boundary`, never interior
convergence. Mean-fit failures still raise; no ordinary NB is substituted.

Returns one independent AnnData with the same source/counts/X/raw, axes and
spatial metadata; no save, PCA or QC. Explicit library/covariate/source/seed
policies and output layers below also apply. Metadata is
`uns['sct_glmgampoi_offset']`: gene-aligned regularized model columns
`theta/intercept/fixed_log10_depth_slope/poisson/outlier`; raw theta and refitted
intercept; raw alpha and NB-alpha trend; detection/eligibility/validity/support;
per-gene initial mean, dispersion and trend-refit diagnostics (without full Mu).
All-zero/ineligible genes have NaN residuals and zero *derived* corrected UMI,
not altered source counts. Eligible empirical Poisson genes use SCT's replacement
rule. A scientific fitting failure raises with gene position/stage and returns
no partial AnnData. All output layer/known SCT metadata collisions are rejected.
The seed drives local sampling when a budget truncates the fitting data;
explicit None/None retains the deterministic all-data numerical path.

Resource guard (batch 10): the former hard budgets (1,000,000 output entries,
100,000 gene-cell entries per library) are removed. `max_dense_bytes`
(default 4 GiB) is charged 48 bytes per spot-gene entry for the dense residual and
corrected layers and their float64 work arrays and is checked before fitting;
`resource_limits` in the metadata records `max_dense_bytes` and
`dense_bytes_charged`. The guard never changes numbers: every input that passed the
old budgets produces bit-identical output (only the check changed). It is not a
wall-time promise: each fitted gene costs two Newton intercept fits and one to
three `nlminb` runs (at most 200 iterations each), and only the step-1 genes are
fitted.
Memory includes the copied AnnData and dense output residuals/corrected temporary
arrays. Counts are accepted sparsely and each fitted gene/mean vector is densified;
the adapter retains initial mean summaries, not a full model Mu in metadata.
Use the bounded synthetic example `examples/sct_glmgampoi.py`.

Actual 16-cell × 20-gene synthetic R oracle (both versions asserted; numbers
measured with the former Decimal solver; the frozen tolerances still pass with the
exact port): raw parameters max absolute difference 2.82e-7, regularized parameters 2.06e-7,
unclipped residuals 8.51e-8, clipped/centered residuals 1.41e-8 and OLS residuals
1.43e-8; corrected UMI was exactly equal for all 320 entries. This dataset does
not establish optimizer parity, boundary-case agreement or real-data validity.

## Existing explicit nb_offset entry

```python
from sctidy.spatial.sct import sctransform_nb_offset
result = sctransform_nb_offset(
    adata, source='layer:counts', library_column='library_id',
    covariates=['pct_mt'], random_seed=812,
)
# PCA can consume the explicit residual layer through dimensionality.run_pca.
```

This is a bounded native Python port of **sctransform 0.4.3's explicitly selected
`method='nb_offset'`, `exclude_poisson=True`, `min_variance='umi_median'`,
`fix_slope=True`**, with Seurat-style residual clipping and second-stage OLS.
It does not use runtime R and is not the default glmGamPoi estimator. In
particular, MASS-compatible alternating GLM/theta.ml estimation is not
Cox–Reid-adjusted glmGamPoi estimation/shrinkage. No scientific equivalence to
historical unversioned SCTransform scripts or all default Seurat workflows is
claimed.

Required explicit choices: counts `source` (`X`, `layer:<name>`, or `raw` with
exactly matching features), `library_column` (obs column or explicit `None` for one
pooled library), `covariates` (numeric obs column list or explicit `[]`), and
unsigned 32-bit `random_seed`. All eligible genes and all cells are fitted; seed is
recorded but **no random subsampling occurs**. Each library is fitted separately,
not treated as a shared batch regressor. Library sizes use the selected counts
source, not an inferred QC column. Spatial coordinates, images and other metadata
are copied unchanged; the algorithm does not use coordinates.

Numerical path: filter genes detected in at least `min_cells=5` spots per library;
fixed depth slope `ln(10)` and natural-log library offset; alternating NB
intercept/theta updates; theta floor 1e-7; empirical Poisson exclusion and
moment/MLE theta ratio threshold .001; binned MAD outlier exclusion; native
R-SJ bandwidth, R-zeroin tolerance and normal-kernel ksmooth (bw_adjust=3);
log10(1+geometric_mean/theta) regularization; Poisson parameter replacement.
The intercept is estimated/smoothed, **not fixed for NB genes**. This matches the
explicit fallback target, not an alternative model fixing both coefficients.

Pearson variance floor is `(median(nonzero eligible UMI)/5)^2`. Corrected UMI
uses the **unclipped, variance-floored** residuals and the median log-depth before
covariate OLS (the `vst(return_corrected_umi=True)` / `correct` path, not the
separate `correct_counts` helper). Counts are rounded ties-to-even and bounded
below at zero. Residuals are clipped to +/-sqrt(n_library/30), then regressed
against intercept + covariates and centered, without variance scaling. They may
exceed the clip after OLS; there is no second clip.

One returned AnnData, always independent, no inplace option or automatic save:
- X, original layers/counts, raw, obs/var, spatial metadata and other contents stay
  unchanged. Copying the input and producing dense residuals has a memory cost.
- `layers['sct_residuals']`: dense centered/regressed residuals for all input genes.
  Ineligible genes have **NaN**, not fabricated valid zero residuals.
- `layers['sct_corrected']`: sparse corrected UMI; ineligible genes are zero in
  this *derived* representation only; original counts remain intact.
- `uns['sct_nb_offset']`: source/choices, per-library model parameters and numerical
  diagnostics, including iteration flags and fitted bandwidth/floor. Parameter
  arrays follow var_names; theta/intercept/log_umi/poisson/outlier columns are
  documented in `parameter_columns`. NA parameters identify unfitted genes.

Reject zero-total spots, nonfinite/negative/fractional counts, missing/invalid
library labels, nonnumeric or missing covariates, rank-deficient designs,
backed data, output collisions and insufficient/nondegenerate expression support
for SJ. There is no silent LogNormalize/Scanpy residual/alternative bandwidth
fallback. Sparse counts are retained; each gene is densified for fitting and final
residuals are dense. Not validated for million-cell memory or runtime.

Use existing QC to calculate explicit-source pct_mt and existing PCA on an
explicit residual source, selecting fitted finite genes first if required. No
QC, feature selection, PCA or spatial-variable-feature workflow is silently run.

## Free-slope NB diagnostics (batch6b)

`sctransform_nb` uses the existing bounded MASS-style free-slope model
`log(mu) = intercept + slope * log10(depth)`. It is not glmGamPoi or v2.
These diagnostics and validity checks do not change the
coefficient updates, regularization or residual calculation. `nb_offset` is unchanged.

`uns['sct_nb']['models'][library]` contains the **regularized** parameters, in
`parameter_columns` order: theta, intercept, slope, poisson, outlier.
`gene_names` records the input feature order. Each library's
`diagnostics['gene']` contains arrays in that same order:

- `detected_cells`, `eligible`: support from that library's selected counts.
- `raw_parameters`: theta/intercept/slope **before** theta-ratio replacement,
  smoothing or Poisson replacement; columns are `raw_parameter_columns`.
  Unattempted fits have NaN parameters.
- `fit_status`: `ineligible`, `poisson_replacement` (no numerical NB fit),
  `converged`, or `iteration_limit`. These describe raw numerical fitting,
  not the smoothed model's goodness of fit. A raw fit with an iteration flag
  remains available and can contribute to smoothing under the existing rules.
- `alternations`: number of NB alternating updates; `max_irls_iterations`:
  maximum iterations over initial Poisson and subsequent fixed-theta GLMs;
  `max_theta_updates`: maximum theta Newton updates over all theta calls.
  `irls_limit`, `theta_limit`, `alternating_limit`, `iteration_limit` are integer
  flags (0/1). Counts and flags are **-1 for unattempted fits**, not convergence.
  The theta loop permits 24 updates and flags its 25th stopping check; the
  other loops permit 25 updates. Flags retain any earlier capped stage even if
  a subsequent stage meets its stopping rule. `iteration_flags` still counts
  raw genes with any limit flag.
- `parameter_valid`: eligible regularized theta is positive (positive infinity
  is valid for Poisson), with finite intercept/slope. False for ineligible genes.
- `regularization_support`: genes actually used in smoothing after the existing
  Poisson/outlier exclusions. This is separate from raw numerical convergence.

Invalid raw/regularized parameters or nonfinite fitted means, residuals or
corrected counts raise explicitly. No partial result or fallback estimator is
returned. Ineligible residuals remain NaN; constant supported genes use the
existing Poisson replacement (theta infinity, slope ln(10)). Numerical stopping
criteria do not certify a global optimum or biological model adequacy.

Independent synthetic coverage includes saturated two-depth Poisson/fixed-theta
NB group-mean MLEs, a separate NB theta likelihood score, source-count Pearson
and corrected-UMI reconstruction, zero/underdetected/constant boundaries, gene
permutation, library isolation, serialization and forced failure/limit reporting.
This is diagnostic/coverage improvement, not a newly implemented SCT estimator.

Synthetic offline R oracle comparisons are numerical and
contract validation, not real-data scientific validation. Licenses/provenance:
`licenses/sctransform/`.

## References

Hafemeister C, Satija R. Normalization and variance stabilization of single-cell RNA-seq data using regularized negative binomial regression. Genome Biol 20, 296 (2019). doi:10.1186/s13059-019-1874-1

Choudhary S, Satija R. Comparison and evaluation of statistical error models for scRNA-seq. Genome Biol 23, 27 (2022). doi:10.1186/s13059-021-02584-9

The Methods text cites both for the SCTransform functions (`_methods_registry.REFERENCES['sct_hafemeister2019']` and `['sct_choudhary2022']`). Metadata verified with Crossref (`https://api.crossref.org/works/10.1186/s13059-019-1874-1`, `https://api.crossref.org/works/10.1186/s13059-021-02584-9`) on 2026-11-29: titles, journal, volumes 20 and 23, articles 296 and 27, issued 2019-12 and 2022-01-18, and the authors above.
