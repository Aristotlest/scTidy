# Explicit complex-design pseudobulk DE

`pseudobulk_design` is a separate thin adapter layer. Its DESeq2 route (`method='deseq2'`; the deprecated alias `'pydeseq2'` gives the same results and issues a FutureWarning) calls the built-in native DESeq2 1.54.0 port `sctidy._vendor.deseq2` (PyDESeq2 is not imported; see the differential_expression section of [API_REFERENCE.md](API_REFERENCE.md)). `run_pseudobulk_de` (including the paired design `design_mode='subject_fixed_effect'`) is a separate entry point, and this module does not change it. Self-tests use only synthetic data; this is not validation on real research data and not causal evidence.

## API and data boundaries

```python
build_pseudobulk_design(samples, *, condition, biological_unit, design_mode,
    categorical_references, numeric_terms=None, interactions=None,
    subject_reference=None, sample_column='sample_id', groupby='group')

run_pseudobulk_design_de(adata, *, source, group, condition, biological_unit,
    design_mode, design, contrast, sample_column='sample_id', groupby='group',
    min_count=10, min_samples=2, alpha=0.05, max_values=1000000)
```

- `pb` is a native in-memory AnnData of non-negative integer counts already aggregated by sample×group; cells are not treated as replicates. `source` selects `X`, an existing `layer:<key>` or `raw`; `source=None` (default) takes the source registered as raw counts in `uns['sctidy']['sources']` (`aggregate_pseudobulk` registers its `X`) and raises when there is none. The registry is not filled in or changed by the DE functions. A source declaration does not replace validation that the counts are valid. `raw` keeps its own original feature axis.
- `group` is the exact string value of the selected group. `condition`, `biological_unit`, `sample_column` and `groupby` are distinct metadata column names. Within the selected group, sample IDs must be unique, and the role columns must be non-missing, non-empty strings. biological_unit must come from the real experimental design; the interface cannot detect a false declaration that renames technical libraries/cells as "independent subjects".
- `design` is a real, non-bool DataFrame whose **index is the exact sample_id values** (or the explicit sample_column values), not AnnData obs_names or row positions. It must cover all samples of the selected group with no extra samples. The order may differ; rows are aligned internally by ID and none are dropped silently. Column names are unique non-empty strings; punctuation and Unicode are supported, and they are not interpreted as a formula. Columns must not repeat, and values must not be NA/non-finite/complex/strings.
- `contrast` accepts only a named numeric Series/dict, which must name every design column **exactly once, including explicit zeros**. Omitted entries are not filled with zero, positional vectors are not accepted, and there is no fuzzy matching. A positive LFC is `contrast @ log2(coefficients)`. Reversing the whole vector reverses the LFC and the Wald stat, and does not change SE/p/padj.
- `design_mode` must be given explicitly as `independent` or `subject_fixed_effect`. Independent mode forbids repeated biological_unit values. Each observed condition needs at least two different biological units; this is a hard minimum, not sufficient power.

## Builder: bounded encoding, no formula execution

`samples` must already be explicitly selected to a single group, with one row per sample and the four roles above. It returns a named dict with only two different tables: `design_matrix` and `column_mapping`. No copy of the counts is returned.

`categorical_references` is a term→observed reference mapping and must include condition. Every categorical term must be given a reference explicitly; the other **observed** levels are sorted by exact string, independent of input row order or unused categorical levels. `numeric_terms` is an explicit list of column names; the original numeric values are kept, with no centering/standardization. All term main effects are added with an intercept. Constant or collinear terms fail explicitly and are not removed automatically.

`interactions=[('condition', 'batch'), ('condition', 'age')]` supports only the product of two different declared non-subject terms; every encoded column on one side is multiplied by every encoded column on the other. Duplicates/reversed duplicates, unknown terms, self-interactions, subject interactions and higher-order terms are forbidden. Categorical/numeric terms must not conflict with the sample/group/biological_unit roles; subject is added explicitly only by the repeated mode.

Internal column names such as `intercept`, `c0_0`, `n0` and `i0_0_0` avoid collisions with user names. In the mapping, `term/level/reference` keep the original names/levels, and `left/right` of an interaction point to the main-effect encoded columns in the mapping. Do not guess the contrast from positions; check the mapping and then assign weights explicitly. You can bypass the builder and pass in a numeric design that you have validated yourself.

```python
built = build_pseudobulk_design(
    pb.obs.loc[pb.obs['group'].eq('T')], condition='condition',
    biological_unit='donor', design_mode='independent',
    categorical_references={'condition': 'A', 'batch': 'x'},
    interactions=[('condition', 'batch')])
design = built['design_matrix']
# Read column_mapping first: in this declared two-level example i0_0_0 is DID.
contrast = {name: float(name == 'i0_0_0') for name in design.columns}
result = run_pseudobulk_design_de(
    pb, source='X', group='T', condition='condition', biological_unit='donor',
    design_mode='independent', design=design, contrast=contrast)
```

For a builder with A/B/C and reference=A, if the mapping confirms `c0_0=B-A, c0_1=C-A`, then the weights for `C-(A+B)/2` are `c0_0=-0.5, c0_1=1`, with all other columns zero. With interactions, the condition main effect is the condition effect at the reference level of the other categorical term / at numeric term=0; it is not automatically interpreted as a marginal effect.

## Subject fixed effects and incomplete repeated designs

The repeated-mode builder requires `subject_reference` to be an observed subject ID, and adds reference-coded subject main effects. A flag cannot turn an independent design into a claimed subject fixed effect: the runner checks that **every subject indicator is in the supplied design column space** (lstsq reconstruction, rtol/atol=1e-8). So equivalent invertible reparameterizations are allowed, instead of guessing subjects from column names. The contrast must be insensitive to pure subject nuisance shifts; it cannot test the subject differences themselves.

Several rows for the same biological_unit×condition are treated as an unresolved technical/repeated-measurement structure and rejected; they are not aggregated automatically and no single row is picked. At least two subjects must be measured repeatedly under different conditions. Incomplete condition coverage is allowed: **complete pairs are not required, no fake zeros are filled in, and no subjects are dropped**. But all of the following checks must pass:

1. The design has full column rank, residual_df=n_samples-n_columns>0, and the column space contains the intercept.
2. The contrast is finite, non-zero, has the exact length/names, and is estimable in the row space.
3. Each observed condition has at least two different subjects.
4. After removing any **one complete biological_unit**, the design can still estimate the contrast. This is a conservative minimum check of independent support. It rejects pseudo-replication where "the design has full rank overall but the effect is supported by only one subject/a single bridge". It is not jackknife inference or a power estimate. Some incomplete designs that are mathematically estimable but lack independent support are rejected explicitly.

Subject fixed effects are nuisance effects in the negative binomial mean model; they **are not mixed/random effects and do not model arbitrary within-subject covariance**. Residual correlation, time structure, carryover effects, individual slopes or heterogeneous variance are not solved automatically by this. When it does not fit, choose another well-founded method instead of using this interface to claim they are controlled. A subject-level covariate that does not change with condition is collinear with the subject fixed effects and is rejected; a condition fully confounded with subject/batch is rejected as well. The rank decision for ill-conditioned matrices uses NumPy numerical tolerances and does not guarantee stability at every extreme scale; the caller should choose sensible units.

## Backend, results and resources

The runner returns a **single** DataFrame: `feature_id, base_mean, log2_fold_change, lfc_se, stat, p_value, fdr, passed_filter`, in the original source feature order and with the original IDs. Features that fail min_count/min_samples stay in the result, with the six statistics as real missing NaN. Passing the count filter does not mean the backend can test the feature or that it is significant; NA introduced by Cook's/independent filtering is kept. BH covers only the set that the current group/contrast backend can test and that passes independent filtering; it does not span multiple calls.

The existing integer/non-finite/non-negative/int64 overflow validation is reused strictly (including the conservative total upper limit for non-canonical sparse duplicate storage). Both an all-zero original library and an all-zero library after filtering fail. `max_values` is checked as selected samples × **all source features** before the selected counts are accessed/densified; it is not a limit on total process memory/RSS. Only the filtered matrix is made dense and passed to the backend. The design matrix itself is a small dense table provided by the user and is not part of this counts element budget.

Native parameters are fixed: `DESeq(full=<design matrix>, test="Wald", fitType="parametric", sfType="poscounts", betaPrior=FALSE, minReplicatesForReplace=7, useT=FALSE, minmu=0.5)` and `results(contrast=<numeric>, alpha, cooksCutoff default, independentFiltering=TRUE, pAdjustMethod="BH")`; alpha can be set explicitly. poscounts size factors are the same as in `run_pseudobulk_de` (attrs record `size_factors_fit_type='poscounts'` and `size_factors_rule`). An explicit design matrix does not enable DESeq2's two-group Cook heuristic (attrs `cooks_two_group_heuristic=False`; PyDESeq2 0.5.4 always enables it). attrs `backend`/`backend_version` record the native port. The dispersion trend and prior follow DESeq2 1.54.0 rules (the same as `run_pseudobulk_de`: the parametric trend uses only genes with `dispGeneEst > 100*minDisp`; the prior variance uses the MAD rule, or DESeq2's KL simulation when residual degrees of freedom ≤3; attrs record `dispersion_trend`/`dispersion_prior`/`dispersion_rule`). When DESeq2 parametric fails, it switches automatically to the locfit 1.5-9.12 local trend (`fitType="local"`, ported) as DESeq2 does and issues a UserWarning; the adapter does not retry further or hide exceptions. SE/stat/p/padj all come from this native unshrunken contrast, not from a mislabelled coefficient. The port covers `betaPrior=FALSE` and does not include `lfcShrink`; there is no reliable shrinkage guarantee for an arbitrary vector contrast, so **this interface provides no shrinkage parameter**.

The input (including design/contrast) is not changed, the global RNG is not set, and there is no automatic normalize/remove/save, no background task and no new dependency. Size factor estimation inside the backend is a required step of the DE model and is not written back to pb. attrs are only convenience metadata (design, contrast, sample→unit, ranges and so on), not a permanent audit, and contain no duplicated large matrices.

A complete runnable synthetic example: `examples/pseudobulk_design.py`. Numerical tests call R DESeq2 1.54.0 (`DESeq(full=<design matrix>)`, test oracle) on the same counts/design/contrast and compare LFC/SE/stat/p/padj (rtol 1e-10, same selected genes). They cover additive, DID, three conditions (on this synthetic data the parametric trend fails, and the comparison is against the `fitType="local"` that R DESeq2 switches to automatically), incomplete repeated, equivalence with complete paired, reversal, ID reordering and the raw axis. This is only a limited implementation validation for this task.
