# Sample-level differential cell-type abundance

`run_sample_differential_abundance` estimates one proportion per declared sample and cell type, then fits
`arcsin(sqrt(proportion)) ~ condition + declared covariates` by `statsmodels.OLS` with HC3 covariance.
The reported coefficient is on the transformed scale and is **contrast minus reference**; it must not be
back-transformed as a probability difference. Raw group means and their descriptive difference are reported
separately. Cells are never treated as independent trials.

With `leave_one_out=True`, `result` holds the original table. The
[`leave_one_out` table](SAMPLE_INFERENCE.md#leave-one-unit-out) shows
how each included subject affects the transformed coefficient. Each refit
uses the original denominator and declared groups and rebuilds the design
and HC3 covariance after removing the subject's samples.

The proportion is marginal relative to the chosen denominator: `all` includes cells with missing labels,
whereas `labeled` excludes them. It is not absolute cell abundance, and this is not a joint compositional
model across all cell types. Selecting `groups` only selects the tested family and never changes denominators.
Observed zero support is a valid zero; an empty denominator is undefined, excluded, and recorded in
`result.attrs['analysis']['excluded_samples']`. No pseudocount is used.

```python
from sctidy.stats.sample_differential_abundance import run_sample_differential_abundance
result = run_sample_differential_abundance(
    adata, sample_column="sample", groupby="cell_type", samples=sample_metadata,
    condition="condition", biological_unit="donor", reference="control",
    contrast="treated", denominator="labeled", groups=["T", "B"],
    categorical_covariates=["batch"], numeric_covariates=["age"])
```

The metadata table must have unique exact `sample_id`s and cover every observed AnnData sample. Independent
units must occur once. For a paired design, `pair_column` must identify complete reference/contrast observations,
with one observation per pair-condition; incomplete pairs, technical repeats, missing covariates, rank
confounding, insufficient residual degrees of freedom, and undefined HC3 uncertainty are errors. Constant
proportions remain explicit `status` values rather than fabricated p-values. BH is applied only over the
declared groups with an evaluable fit, and the family is recorded in the result attributes.

Inference uses two-sided Student t tails and confidence intervals with `n_samples - design_rank`
residual degrees of freedom, with no empirical-Bayes moderation. HC3 is heteroskedasticity-robust, not a
cluster-robust covariance estimator. Pairing is represented by subject fixed effects; the supported repeated
structure is exactly two observations per independent subject. It does not support arbitrary longitudinal
correlation, random slopes, or extra technical libraries. Small-sample HC3/t calibration is approximate;
two units per arm or two pairs are only validation floors, not assurances of calibration or power. In paired
models, subject-constant covariates are aliased with subject fixed effects and are rejected rather than dropped.

The returned table contains transformed `coefficient`, `standard_error`, `ci_low`, `ci_high`, `p_value`,
`fdr`, per-group `status`, sample/unit counts, and residual df. Constant responses, all-zero/all-one groups,
and numerically zero residual variance have NA inference statistics and explicit statuses. The BH family
excludes such unevaluable groups; changing the declared group family can change FDR, but not a group's
coefficient, standard error, raw proportions, or unadjusted p-value. `alpha` controls CI coverage (1-alpha),
not filtering. Categories declared but unused are retained as all-zero groups. Covariates must be explicitly
typed by the caller; categorical dummy references are sorted observed labels and recorded in attrs. Missing
requested metadata are errors even on empty-denominator samples. Only input `sample_id` values determine
alignment, never row order or the metadata index. Input objects are not modified and no results are saved.
Unique declared subjects cannot establish actual biological independence: disguised technical libraries with
fabricated unique subject IDs cannot be detected from these inputs. Result attrs are convenience metadata,
not a persistent audit trail. Runnable synthetic example: `examples/sample_differential_abundance.py`.

This is a bounded propeller-style transformed-proportion analysis, not a full propeller replication. It does
not infer capture efficiency, total abundance, or a causal effect; biological replication, sampling design,
and denominator suitability remain the user's responsibility.
