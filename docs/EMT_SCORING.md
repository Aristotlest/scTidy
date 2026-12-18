# EMT expression-pattern scoring

This module has only two standalone public functions. It is not connected to the facade/pipeline, does not bundle or download signatures, does not write back to the input, does not save research results automatically, and does not plot.

```python
score_emt_signed_z(expression, signature, *, expression_scale, max_memory_bytes=512 * 1024 ** 2)
score_emt_ks(expression, signature, *, observation_unit, expression_scale, ks_method,
             max_memory_bytes=512 * 1024 ** 2)
```

## Input and responsibilities

`expression` must be a **gene × observation pandas DataFrame**. It is not implicitly converted to AnnData/sparse objects. IDs on both axes must be unique, non-empty strings. Matching is by exact key: case is not changed, axes are not guessed and duplicates are not aggregated. The whole matrix must be a finite, non-negative, real numeric dtype; bool/complex/NA/NaN/Inf are rejected, and a valid 0 is not missing.

`signature` must be read locally and explicitly by the caller as a DataFrame. It must be non-empty, and each gene may appear only once (duplicates within the same class are also rejected). signed-z uses `gene,sign`, where sign is only a real non-boolean -1/+1. KS uses `gene,class`, where class is only Epi/Mes. Epi/Mes is not inferred from sign. Extra columns do not enter the calculation or the returned support tables. The caller must record the true origin, version, species and gene namespace of the signature in the analysis record, and confirm that they match the expression. The API only checks structure; it cannot certify the biological authority of a signature.

`max_memory_bytes` is a positive integer budget in bytes that can be overridden (default `512 * 1024 ** 2`). Before the numeric scan and the copying of work arrays, it estimates the overhead of a scan workspace of at most 1024 rows, the matched signature arrays, the result table and the support tables; going over the budget raises MemoryError. The full input is scanned in chunks, with no unbounded copy of the whole matrix. The estimate is not a hard RSS limit and does not include the existing input or all internal overhead of Python/pandas/BLAS/SciPy.

## signed-z: standardization across samples

Only `expression_scale="linear_nonnegative"` is accepted. At least two **samples** are needed, and `y=log2(x+1)` is computed exactly once. Treating cells as independent samples is not supported.

For each measured signature gene g:

- `sd_g = SD(y_g., ddof=1)`; `z_gs=(y_gs-mean(y_g.))/sd_g`.
- sign is joined by gene key; `contribution_gs=sign_g*z_gs`. sign is never multiplied by row position.
- Only non-constant genes with `sd_g>0` are effective; no arbitrary epsilon is used to drop low-variance genes.
- `score_s=sum_effective(contribution_gs)/n_effective`.
- `positive_contribution` and `negative_contribution` sum the **signed** contributions of positive and negative sign respectively. Both are divided by the same `n_effective`, and the two add up to the score. They are not divided by the size of each side, they are not independent enrichments, and they do not mean Mes−Epi by default.

Missing genes get status=missing; they are not filled with expression 0 and do not enter the denominator. If no signature gene is measured, an error is raised. Constant genes (including all-0) get status=constant; their contribution is NA, they do not contribute 0 and do not enter the denominator. If all genes are constant, every sample's score and both side contributions are NA, n_effective=0, and status=all_constant. When the total denominator is >0 but one sign side has no effective genes, that side's contribution is 0. A score of 0 from expression 0, from 0 after standardization, or from positive and negative contributions cancelling out is valid.

Returns a plain dict:

- `statistics`: observation, score, n_effective, status, n_positive/n_negative, positive_contribution/negative_contribution.
- `support`: gene, sign, present, status; keeps the original signature order and explicit reasons for missing/constant.
- `contributions`: measured signature genes × samples; constant rows are NA, and no rows are invented for missing genes.
- `parameters`: the declared scale, transform, ddof, denominator definition, sample unit and memory estimate.

The set of samples determines the standardization. Changing the cohort requires recomputing; scores from different cohorts must not be treated as one shared absolute scale. The legacy R mismatch between the genes/gene fields and the misplaced sweep are corrected. Matching the formula does not mean an R oracle has proven it value by value.

## KS: two gene distributions within one observation

You must specify `observation_unit="sample"|"cell"`, `expression_scale="linear_nonnegative"|"log_nonnegative"` and `ks_method="exact"|"asymp"|"auto"` explicitly. The function does not transform the scale, and method is passed unchanged to `scipy.stats.ks_2samp`. Each observation needs at least 1 measured Epi gene and 1 measured Mes gene; the two sides may differ in size. If one side has no support, an error is raised.

`statistics` has six native SciPy fields:

| Field | SciPy call |
|---|---|
| D_two / two_sided_p_value | KS(Mes,Epi,two-sided) |
| D_mes_epi_greater / mes_epi_greater_p_value | KS(Mes,Epi,greater) |
| D_epi_mes_greater / epi_mes_greater_p_value | KS(Epi,Mes,greater) |

**greater refers to the CDF, not to higher expression**: `D_me=sup(F_mes−F_epi)`, `D_em=sup(F_epi−F_mes)`. When Mes expression is higher overall, F_epi is larger, D_em is larger, and the final score tends to be positive.

The legacy branch priority is kept strictly:

1. If `p_me < .05`, score=`-D_me`, branch=mes_cdf_greater_significant.
2. Otherwise, if `p_em < .05`, score=`+D_em`, branch=epi_cdf_greater_significant.
3. Otherwise, if `D_em >= D_me`, score=`+D_em`, branch=nonsignificant_positive_or_tie.
4. Otherwise score=`-D_me`, branch=nonsignificant_negative.

Exactly .05 does not enter a significant branch. When both conditions hold, the first branch wins. Equal D values give the positive score, and all-0 is a valid score=0. A non-zero score from a non-significant branch does not mean statistical significance.

It also returns observation, score, branch, n_epi/n_mes, mean_epi/mean_mes, ties and scipy_warnings. mean is only an expression summary on the input scale, not an enrichment. ties means there are repeated values in the two vectors combined. support keeps gene/class/present/status (effective or missing). parameters keeps the SciPy version, `method_requested`, scale/unit, the fixed threshold and the resource estimate. SciPy does not expose which algorithm was actually used, so `algorithm_used="not exposed by scipy"`; the requested method is never treated as a confirmed successful path. Captured warnings are recorded per observation and re-issued with their original category, so the caller's own warning filters still apply.

exact is a computation under the null hypothesis of continuous distributions; it is not a tie-aware permutation oracle. The auto switch, the fallback and warning when exact fails, the R version and ties handling can all affect p and the final branch. This implementation is explicitly a **SciPy-backed descriptive score**, with no claim of value-by-value equivalence to R.

## Validation and interpretation

`tests/pp/test_emt_scoring.py` uses artificial IDs/values. It covers hand-computed log2 and ddof=1, the shared denominator, no support/constant/0, invariance of input and signature, reordering and rejection paths. The six KS fields are compared directly with SciPy (a wiring oracle, not a proof of an independent p algorithm), and D is checked independently with the empirical CDF. It also tests unequal signature sizes, real non-significant small-sample vectors, artificial statistics for strict .05/priority/positive tie, and **narrow mock warning pass-through** (it does not claim that a real fallback has happened).

`notebooks/emt_scoring_validation.ipynb` is an executed linear synthetic example. Its signature table contains only algorithm demonstration labels, not a real EMT signature. It includes both functions, how to read support/contributions, and invariance checks. No real data is used and there are no research conclusions.

This is expression-pattern scoring. It is **not evidence of EMT occurring, of origin, of lineage conversion or of CAF origin**. The KS p within one observation is not a test between patient groups, and genes are not guaranteed to be independent; cells cannot be treated as patient biological replicates. The two estimators cannot be swapped with GSVA/UCell either. The intersection of measured genes and the signature is only the support range; no matched-null background or control-gene sampling is invented.
