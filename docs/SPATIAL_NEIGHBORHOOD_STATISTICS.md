# Spatial neighborhood statistics

In `compare_spatial_neighborhoods`, set `leave_one_out=True` to add a
[`leave_one_out` table](SAMPLE_INFERENCE.md#leave-one-unit-out). Each
deletion removes one patient's libraries across both conditions. The
patient design, covariates and HC3 fit are rebuilt on the same library
effects. A missing patient effect can become estimable when that patient
is omitted. The change and reversal flag then remain missing because the
full estimate was unavailable. Library permutations are held fixed.

This module provides two read-only functions whose results can be assigned independently. They do not modify AnnData, the global RNG or metadata, and do not save automatically.
They accept native AnnData or sctidy_object. The tests use only synthetic data and cannot replace validation on research data.
Complete linear example: [`examples/spatial_neighborhood_statistics.py`](../examples/spatial_neighborhood_statistics.py).

## Within-library enrichment / avoidance

```python
from sctidy.spatial.neighborhood_statistics import spatial_neighborhood_enrichment
edge_statistics = spatial_neighborhood_enrichment(
    adata, graph_key='spatial_connectivities', library_column='library_id',
    annotation_column='cell_type', n_permutations=999, random_seed=42,
    exchangeability_strata=['region'], type_pairs=[('T', 'B'), ('T', 'T')],
    missing='fixed', max_memory_bytes=256 * 1024 ** 2,
)
```

**The null hypothesis is conditional random labeling, not a spatial null that keeps the autocorrelation of tissue labels.**
The observed graph, each library, optional explicit exchangeability strata and the label counts of each block are fixed; non-missing labels are permuted uniformly at random within each block.
Positions with missing labels are fixed (or rejected with `missing='error'`) and do not enter the permutation; the non-missing labels of isolates do take part in the permutation.
Random labeling **does not keep tissue label autocorrelation**, so it cannot test "extra mutual attraction beyond the same tissue-label autocorrelation background".
Stratification only constrains the declared blocks; it does not automatically correct for continuous spatial autocorrelation, graph choice or annotation uncertainty.

Reuses `spatial_analysis._graph`: the graph must be sparse, real, finite, non-negative binary and strictly symmetric.
Edges across libraries are forbidden; duplicate sparse entries must still be binary after merging; explicit zeros are not edges.
Binary self-loops are first checked as weights and then ignored, and each undirected non-self-loop edge is counted once.
The existing graph module is not modified. There is no expression source parameter, because only the graph and annotations are used.

The fixed usable edge total is "the number of within-library non-self-loop undirected edges whose two ends both have non-missing labels", including edges of all types that were not requested.
The denominator never changes because of a particular pair, a particular permutation or a type filter.
The number 0 is a valid type. Unused categorical levels do not create tests automatically; absent types can be requested explicitly through `type_pairs`.
By default unordered pairs (including same-type pairs) are generated from all observed non-missing types; explicit reversed duplicate pairs are rejected.
String and finite real labels are allowed; missing, complex and non-scalar labels cannot be requested types.

The result has one row per library per requested pair, containing:

- `observed_count`, `n_graph_edges` (number of edges including those with missing endpoints), `usable_edge_total`;
- `null_mean`, `null_sd` (population SD of the B Monte Carlo draws, ddof=0);
- `effect = observed_count - null_mean`;
- `edge_fraction_residual = effect / usable_edge_total`, in the range [-1,1], for later patient-level summaries;
- `z = effect / null_sd`, only when `status='ok'`;
- `enrichment_p_value=(1 + # permuted >= observed)/(B+1)`;
- `depletion_p_value=(1 + # permuted <= observed)/(B+1)`, including ties;
- `enrichment_fdr`, `depletion_fdr`: BH with all requested pairs as the family, **separately for each library and each tail**;
- `status`: `ok`, `zero_null_sd`, `absent_type`, `no_usable_edges`.

B must be a positive integer. With zero SD, z is NA, and infinite significance is never produced; the tails can still be computed.
With no edges or an absent type, the count/null moments may be real 0 and the tails 1, but z and the interpretable residual fraction are NA.
With edges and an observation equal to the null, a residual of 0 is a real 0 (including the case of zero null variance).
An absent type is not interpreted as a comparable interaction effect. Inference covers only the requested family and is not corrected across libraries.
`attrs['analysis']` records the null, denominator, strata, seed, B, family and ordering semantics.

Libraries are sorted by type name/string key, observations by exact obs ID, and strata are processed in order of first appearance in that order.
So in the same runtime environment, reordering observations with fixed IDs, graph and parameters does not change the results; changing IDs, adding libraries or changing strata
can change the random number stream. All pairs share each permutation, so a subset of pairs does not change the RNG plan; there is no promise of bit-identical results across NumPy versions.

Before copying the graph and allocating the pair/permutation workspace, the workspace preflight checks
`128*n_obs + 96*graph.nnz + 128*n_pairs <= max_memory_bytes`; the pair term is also checked before all pairs are generated.
This is a conservative estimate of the numeric workspace, not a hard RSS limit (it does not include Python objects, the input or the output metadata overhead).
Only one permutation vector is kept at a time, with online Welford moments/tail counts, and there are no B×cells, B×pairs
or cells×cells dense buffers. The output is necessarily libraries×pairs.
When the full set of unordered pairs fits within twice the requested family size,
each permutation counts the edges once using triangular integer indices. This
costs about O(B * (cells + edges + pairs)) per library. Smaller requests use
direct comparisons with O(B * (cells + edges * pairs)) work, avoiding an
allocation proportional to the square of the number of possible labels.
High-cost runs are not authorized automatically; for large analyses the caller must control B, the pairs and the graph size.

## From library residuals to patient inference

```python
from sctidy.spatial.neighborhood_statistics import compare_spatial_neighborhoods
result = compare_spatial_neighborhoods(
    edge_statistics, libraries=library_metadata,
    patient_column='patient_id', sample_column='sample_id', condition_column='condition',
    reference='control', contrast='treated', design='independent',
    library_replicates='equal', categorical_covariates=['batch'],
    numeric_covariates=['age'], alpha=0.05,
)
library_effects = result['library_effects']
patient_effects = result['patient_effects']
inference = result['inference']
```

`library_metadata` must be a separate DataFrame with the literal column name `library` and the declared sample, patient and condition columns.
All IDs/conditions are non-empty strings, and these four column roles must be different.
patient/sample/condition may use custom field names such as `donor_id`, `specimen_id` or `treatment`.
`library_effects` keeps these original field names and labels, and `inference.attrs['analysis']` records the declared role field names.
To avoid statistic columns being overwritten or getting automatic suffixes during merge, the three role field names must not use the reserved names
`type_a`, `type_b`, `status`, `observed_count`, `null_mean`, `usable_edge_total`,
`edge_fraction_residual`. A conflict is rejected before the merge with a `ValueError` that lists the conflicts and the reserved names; nothing is renamed automatically.
The existing behaviour of the literal field names `patient`, `sample` and `condition` is unchanged.
Both source tables reject duplicate column names; enrichment likewise rejects any duplicate `obs` column names before annotation selection and graph processing.
One row per library; a duplicate mapping is rejected even if it is identical. All libraries must match the statistics table exactly, and every pair must cover all libraries completely.
A sample may explicitly contain several libraries/slices, but must not span patients or conditions. Several libraries (including several samples) within a patient/condition are rejected by default;
`library_replicates='equal'` must be given explicitly to allow them as a declared technical/slice structure with an equal-weight mean.
Fake independent donor IDs cannot be detected from metadata; the caller is responsible for the true identity of biological replicates.

First the bounded residual fraction of each library is taken; then, for each patient-condition, **the libraries are averaged with equal weight**. There is no implicit weighting by cells, edges,
area or number of samples. If any library is undefined, that patient/condition effect is NA, and slices are not omitted silently.
If any patient effect is NA, the inference for that pair is marked `undefined_patient_effect`, and the patient is not removed.
The raw counts and the graph/annotation null are conditional evidence; edges or cells cannot be treated as patient replicates.

`design='independent'` requires each patient to be in only one condition, with at least 2 patients per condition.
The model is intercept + contrast indicator + optional categorical treatment dummies (the first level in sorted order is the baseline)
and numeric covariates, fitted with mature statsmodels OLS `cov_type='HC3', use_t=True`; t uses the n-rank residual df.
Covariates must be identical within a patient/condition; contradictory covariates are not averaged first.
Rank deficient/confounded designs, insufficient residual degrees of freedom and unit leverage are rejected directly.

`design='paired'` requires both conditions to be present for each patient, with at least 2 pairs; incomplete pairs are not dropped automatically.
First the contrast-reference residual difference is built within each patient; then OLS HC3 is fitted on **the differences, one row per patient**.
The intercept is the mean paired difference. Numeric covariates are also taken as contrast-reference differences, and the intercept is the difference when the covariate difference is zero.
This is a paired difference-score model. It does not pretend that two correlated condition rows are independent, and it is not a random-effects model.
No spot/slice HC3 is used. Paired categorical covariates are rejected explicitly; a numeric covariate that does not vary within a patient gives a zero column, and the confounded design is rejected.

The output is a named dict with three genuinely distinct tables:
`library_effects` keeps counts, null mean, the denominator, the raw residual and the mapping;
`patient_effects` has the fixed columns `patient`, `condition`, `type_a`, `type_b`, `effect`, `n_libraries`, `status`;
`inference` gives the contrast-reference `coefficient`, `standard_error`, `ci_low`, `ci_high`,
two-sided `p_value`, `fdr`, `n_patients`, `n_model_observations`, `residual_df`, `status`.
The CI is a 1-alpha t CI. The BH family is **all requested pairs (including undefined), within the current single contrast**.
A real constant/zero residual can report an estimated coefficient (including a real 0), but floating-point noise is not treated as uncertainty:
with `zero_residual_variance`, SE/CI/p/FDR are NA. Two replicates/two pairs is only a hard minimum and does not guarantee reliable power.
The error of the Monte Carlo null expectation is not included in the patient HC3; a B/seed sensitivity check is recommended.
This implementation does not provide spatial causality, random effects, complex repeated structures or the batch3 pseudobulk complex design.

## Validation

`tests/spatial/test_spatial_neighborhood_statistics.py`: hand-computed path/triangle/disconnected cases, independent direct-loop
MC tails, an exhaustive triangle, NA/0/unused/strata/graph, sparse budget and reordering, an independent HC3 sandwich/t oracle,
patient slice duplication, independent/paired/covariates/confounding/undefined, and more.
