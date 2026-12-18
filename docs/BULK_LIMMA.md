# Bulk limma: raw counts and continuous-expression entries

## Entry points and naming (fix batch 1)

Three public model entries remain, one per input kind; the earlier
`run_bulk_limma_counts` and the two-group `reference=`/`contrast=` form of
`run_bulk_limma` were merged into a single raw-count entry, with no aliases.

| Entry | Input | Model |
| --- | --- | --- |
| `run_bulk_limma(counts, samples, comparisons, *, condition, biological_unit, ...)` | raw integer counts (genes x samples DataFrame, or a bulk object with `value_type='counts'`) | filter -> TMM -> voom -> one weighted fit for all contrasts |
| `run_bulk_limma_expression(expression_data, sample_metadata, comparisons, *, groupby='groups_', ...)` | continuous expression (TPM, FPKM, protein, log expression) | builds the group design and contrast matrix, then calls `run_bulk_limma_design` |
| `run_bulk_limma_design(expression_data, design, contrasts, ...)` | continuous expression with an explicit design | one `lm_fit` -> `contrasts_fit` -> `e_bayes` |

Choices made in the merge:

- **Contrast names are the expression text.** `comparisons=['B - A']` gives
  `out['df']['B - A']`, positive log_fc means B over A. Two groups are just the
  one-contrast case; several contrasts share one model. Keys are never
  rewritten (`'B - A'` and `'B-A'` are different keys).
- **Default filter is `filter_method='filter_by_expr'`** (edgeR group-aware
  rule, frozen oracle below). `filter_method='cpm'` needs explicit `min_cpm`
  and `min_samples`; passing those with `filter_by_expr` is an error.
  `tmm_reference_sample=None` (automatic reference after filtering) is the
  default.
- **The expression entry delegates to the design entry.** For the same group
  design and contrast matrix, `run_bulk_limma_expression` and
  `run_bulk_limma_design` return identical tables and coefficients
  (`tests/stats/test_bulk_objects.py::test_expression_entry_is_identical_to_explicit_design`).
  Only the expression entry applies `log2(x+1)` by default
  (`log_transform=True`); the design entry defaults to no transformation.
- **Identifiers and keys.** Samples are matched by exact ID (metadata index for
  `run_bulk_limma`; `sample_column`, default `'sample_id'`, for the
  expression entry; `obs_names` for bulk objects). Group columns are named by
  `condition` (counts) or `groupby` (expression, default `'groups_'`,
  the `run_bulk_limma.R` column name). Every result is one dict with `df`
  (contrast -> table) and `plot` (contrast -> volcano) plus model components.
- **Bulk objects.** A bulk sctidy_object/AnnData (`read_sc_object(...,
  platform='bulk')` or `create_sc_object(..., data_type='bulk')`) can be
  passed directly; its `obs` is the sample table when `samples` /
  `sample_metadata` is None. `run_bulk_limma` requires `value_type='counts'`;
  the expression entry rejects raw counts and requires
  `log_transform=False` for `value_type='log_expression'`. The `df` tables
  computed from a bulk object (also by `run_bulk_deseq2`) record its species
  (`set_species`) in `attrs['species']`, which `run_overrepresentation_analysis`
  reads.

## Explicit continuous design and named numeric contrasts

```python
from sctidy.stats.bulk_limma import run_bulk_limma_design
# expression: genes x samples; design: samples x coefficients;
# contrasts: coefficients x named comparisons, all pandas DataFrames.
result = run_bulk_limma_design(expression, design, contrasts)
table = result['df']['adjusted treatment']
beta = result['coefficients']  # Genes x original design coefficients.
```

`run_bulk_limma_design(expression_data, design, contrasts, *, log_transform=False,
log2_fc_cutoff=np.log2(1.5), p_value_cutoff=0.05,
p_value_column='fdr')` is an actual unweighted continuous-expression
`lm_fit` → `contrasts_fit` → `e_bayes(trend=False, robust=False)` computation,
with one call to each backend for the full model/contrast matrix. No R runtime
bridge, formula framework, TMM, voom, normalization, filtering or count dispatch.
Existing entry signatures and defaults are unchanged; notably this explicit-design
entry defaults to **no transformation**, unlike `run_bulk_limma_expression`.

- All three inputs require unique nonblank string IDs on both axes and finite
  real numeric, non-bool/noncomplex values. Numeric object/string columns are
  rejected rather than coerced. Signed, already transformed expression is valid.
  Optional `log_transform=True` requires nonnegative input and applies `log2(x+1)`.
  Choosing an appropriate expression scale remains the caller's responsibility.
- Sample ID sets must match **exactly**; design rows are reordered to expression
  columns. Coefficient ID sets must match exactly; contrast rows are reordered to
  design columns. No extra/missing rows, positional fallback or name repair.
  Coefficient/comparison names such as `age (centered)`, `condition:context`,
  `treated - control`, Unicode or formula-like text are opaque labels, not parsed
  expressions. Returned design/contrast DataFrames preserve exact aligned labels,
  numeric values and original dtypes in independent copies. Comparison order
  follows the supplied contrast columns; gene order follows expression rows.
- Every contrast column must be nonzero. Contrast columns may be redundant and
  need not sum to zero (a single coefficient or intercept is legitimate). Direction
  is the supplied linear weights; composites are not relabelled as fictitious pairs.
- Full column rank and positive residual df (`n_samples - n_coefficients`) are
  mandatory. Rank uses **the backend's R-style LINPACK QR policy, tolerance 1e-7**:
  a reduced column norm below 1e-7 times its own original norm is negligible.
  This rejects near dependencies that NumPy's default `matrix_rank` may accept;
  it is not a new absolute singular-value cutoff. Policy can depend on column
  order near the boundary, as does the backend. No columns are silently dropped,
  pseudoinverse fit accepted, or aliased contrast reported. Under this full-rank,
  complete-data OLS contract all finite contrast vectors are estimable. Nonfinite
  coefficient/covariance fits reject with a rescaling error. This does not promise
  stability for all extreme scales; center/scale scientific covariates sensibly.
- The caller explicitly encodes batch indicators, centered numeric covariates,
  patient indicators and product interaction columns. Include an intercept plus
  reference-coded indicators, **or** all patient indicators without an intercept,
  avoiding confounding. Patient fixed effects estimate within-patient contrasts;
  they are **not** duplicateCorrelation, a block/GLS correlation model or mixed
  effects. No independence, complete pairing or causal interpretation is inferred
  from sample names or matrix rank. Confounded treatment/batch cannot be rescued
  by a contrast. Interaction columns are fitted by `lm_fit`, not just parsed.
- One named dict (`provenance.schema='bulk_limma_design/1'`) contains `df` and
  `plot` dictionaries keyed by supplied comparison name, native moderated `fit`,
  labelled `coefficients` (genes x original coefficients), aligned `design` and
  `contrasts`, gene-indexed `df_residual` Series, and `provenance` with transform,
  method/rank policy, moderation, FDR scope and fixed-effect scope. No expression
  matrix or duplicate unmoderated fit is returned. `fit` holds contrast estimates,
  sigma, contrast covariance, unscaled SE, posterior variance, t/P/B and df;
  unmoderated contrast SE is `sigma[:, None] * stdev_unscaled`, moderated SE is
  `sqrt(s2_post)[:, None] * stdev_unscaled`. No inputs are mutated or files saved.
- Tables and native plotnine volcanoes reuse the independent continuous-entry
  helpers and its BH/NA/cutoff semantics below. For arbitrary numeric slopes,
  `log_fc` is the linear effect on the input scale and `fold_change=2**log_fc` has a
  fold-change interpretation **only** for an appropriate log2 scale and contrast.
  `ave_expr` is the input/transformed row mean. Plot creation does not render;
  `.draw()` is explicit. Real rendering is exercised in tests and the example.

Runnable synthetic examples for batch + age, patient fixed effects and a product
interaction are in [bulk_limma_design_example.py](../examples/bulk_limma_design_example.py).
Validation uses NumPy least squares/covariance, paired differences and actual
installed **R limma 4.0.0** (R 4.6.2, Bioconductor 3.24) synthetic oracles for all three designs. The R oracle
is test-only, pins its installed version (no silent skip), compares beta, variance,
contrast covariance/unscaled SE, moderated t/P/adjusted P/B, posterior variance,
residual/total/prior df and NA masks. Fixed tolerances: OLS rtol=1e-10/atol=1e-11;
moderation rtol=2e-7/atol=2e-8. This is bounded synthetic numerical evidence,
not real-data validation or equivalence for weights, trends, robust moderation,
rank-deficient, missing-expression or mixed-effect models.
Run backend import-isolation tests first or in a separate fresh process:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
python -B -m pytest -q tests/stats/test_vendor_limma.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
python -B -m pytest -q tests/stats/test_bulk_limma_design.py
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
python -B examples/bulk_limma_design_example.py
```

## Gene-column table to matrix

`as_expression_matrix(expression_data, gene_column=0, log_transform=False)`
ports r_scripts `as_expression_matrix.R` (same validation and log2(x+1)). It
returns a new genes × samples float DataFrame; `gene_column` is a name or
**0-based** position (R uses 1-based, default first column in both). Gene IDs
must be strings or integers (stringified); float/bool IDs are rejected instead
of relying on R `as.character` formatting. Tests: `tests/stats/test_as_expression_matrix.py`
(R oracle sources the original script; relative error ≤4e-16).

## Continuous expression / TPM (independent samples)

```python
import numpy as np
import pandas as pd
from sctidy.stats.bulk_limma import run_bulk_limma_expression

# Synthetic example: each column represents a distinct biological sample.
rng = np.random.default_rng(51)
expression = pd.DataFrame(
    rng.lognormal(2, .7, (100, 9)),
    index=[f"g{i}" for i in range(100)],
    columns=[f"s{i}" for i in range(9)],
)
metadata = pd.DataFrame({"sample_id": expression.columns,
                         "groups_": ["A"] * 3 + ["B"] * 3 + ["C"] * 3})
out = run_bulk_limma_expression(expression, metadata, ["B-A", "(B+C)/2-A"])
table = out["df"]["B-A"]
volcano = out["plot"]["B-A"]
figure = volcano.draw()  # Explicit display/render; the analysis does not save.
```

`run_bulk_limma_expression(expression_data, sample_metadata, comparisons, *,
gene_column=None, sample_column='sample_id', groupby='groups_',
log_transform=True, log2_fc_cutoff=np.log2(1.5), p_value_cutoff=0.05,
p_value_column='fdr', label_log2_fc_up=None, label_log2_fc_down=None)` is **not** a raw-count dispatcher. It accepts
continuous normalized expression such as TPM or already transformed expression;
integer-valued input does not establish that it is TPM. There is no `input_type`
option, normalization, TMM, voom, filterByExpr, or automatic gene removal.
The original `run_bulk_limma` raw-count API and its two-group semantics below
are unchanged.

- Input is a labelled genes × samples DataFrame. IDs are unique nonblank strings.
  Genes use the index by default, or an explicit gene-ID column (name or **0-based**
  integer position); only the remaining columns are samples. A gene-column table's
  incidental row index is ignored. Column names must remain unique even when the
  gene column is removed. No silent ID coercion or name repair.
- All metadata sample IDs are validated for uniqueness/nonmissingness **before**
  extra rows are ignored. Every expression sample must match; metadata is reordered
  to expression columns, indexed by sample ID, and all metadata columns are retained.
- The caller explicitly assumes independent biological units. There is no extra
  biological-unit parameter and no inference/check of pairing, pseudoreplicates,
  batches or covariates. **At least two samples in every group** is a conservative
  restriction beyond the reference R wrapper; it does not establish independence
  or sufficient power. Do not use repeated measurements with this entry.
- Values must be finite real numeric, never bool/complex. `log_transform=True`
  requires nonnegative values and applies `log2(x+1)`; `False` permits signed,
  already transformed values and leaves their scale unchanged. The caller is
  responsible for an appropriate continuous/log expression scale.
- The design has no intercept, one indicator column per observed group, in fixed
  lexicographic order (not categorical-level or encounter order). Full rank and
  positive residual degrees of freedom are checked. Unused categorical levels
  are ignored. Group names must match ASCII `[A-Za-z_][A-Za-z0-9_]*` and not be
  Python keywords. Unlike R `make.names`/`makeContrasts`, dots are not accepted,
  leading underscores are allowed, and no names are transformed; invalid or
  colliding input names are rejected rather than repaired.
- `comparisons` is a nonempty ordered sequence of unique nonblank strings (keys
  preserve their exact text). The bounded AST parser accepts names, finite real
  scalar literals, unary signs, addition/subtraction, scalar multiplication and
  division by a nonzero scalar, and parentheses. Unknown names, nonlinear terms,
  group-containing denominators, calls, attributes, indexing, powers, booleans,
  nonfinite arithmetic, nonzero constant terms and zero contrasts are errors.
  Limits: 4096 characters and 256 AST nodes per expression. No `eval` is used.
  Distinct strings representing the same vector are allowed; uniqueness concerns
  supplied strings, not linear independence of contrast columns.
- All contrast columns enter the **same** `lm_fit`, `contrasts_fit`, then
  `e_bayes(trend=False, robust=False)` invocation; there is no per-comparison
  refitting. Shared variance moderation is retained. Positive log_fc follows the
  contrast weights, e.g. B minus A; a composite is not assigned a fictitious pair.
- Return is one dict: `df` and `plot` dictionaries keyed by contrast string,
  `fit`, labelled `design` and `contrasts` DataFrames, and `sample_metadata`.
  No expression matrix is included, and no files are saved or inputs mutated.
  Each full table retains original gene order and columns
  `gene_id/log_fc/ave_expr/t/p_value/fdr/log_odds/fold_change/regulation`.
  `log_odds` uses the backend's genuine `lods` (currently supported); if absent it is NA,
  never an invented statistic. `fold_change=2**log_fc` can overflow to infinity for
  extreme effects without changing fitted statistics.
- BH is separate per contrast over **all** input genes, including NA hypotheses
  in its denominator. NA p-values remain NA. `regulation` uses the selected `p_value` or
  `fdr` with strict `p < cutoff`, positive `log_fc >= log2_fc_cutoff` for `up`,
  negative `log_fc <= -log2_fc_cutoff` for `down`; zero log_fc and missing statistics
  are `not_significant` even at a zero effect threshold.
- Tables are computed before plots. Volcanoes are native plotnine objects, with
  contrast text as title, selected-p axis and cutoff guides. Only exact p=0 is
  floored to the smallest normal float **for plotting**; positive p and statistical
  columns are unchanged, NA stays NA and is omitted from points. No labels,
  ggrepel, random placement or unused seed option is implemented. Plot construction
  does not call draw/show/save; tests explicitly perform real `.draw()` calls.

Validation uses synthetic three-group OLS algebra, reverse/composite contrasts,
sample permutations, log/signed scales, full-family NA BH and exact-zero plotting,
input/security errors, nonmutation and actual figure rendering. These are not
R numerical parity or real biological validation. Run backend import-isolation
checks first in a joint process (the historical vendor test asserts Matplotlib
has never been imported), or run the suites in separate fresh processes:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
python -B -m pytest -q \
  tests/stats/test_vendor_limma.py tests/stats/test_bulk_limma.py tests/stats/test_bulk_limma_expression.py
```

## Raw counts: one shared model

```python
import numpy as np
import pandas as pd
from sctidy.stats.bulk_limma import run_bulk_limma

rng = np.random.default_rng(76251)
counts = pd.DataFrame(rng.negative_binomial(30, .2, (180, 9)),
                      index=[f"g{i}" for i in range(180)],
                      columns=[f"s{i}" for i in range(9)])
samples = pd.DataFrame({"condition": ["A"]*3 + ["B"]*3 + ["C"]*3,
                        "donor": [f"u{i}" for i in range(9)]}, index=counts.columns)
out = run_bulk_limma(
    counts, samples, ["B - A", "A - B", "(B + C)/2 - A"],
    condition="condition", biological_unit="donor",
)
table = out["df"]["(B + C)/2 - A"]
```

`run_bulk_limma(counts, samples=None, comparisons=None, *, condition,
biological_unit, tmm_reference_sample=None, filter_method='filter_by_expr',
min_cpm=None, min_samples=None, min_count=10, min_total_count=15, large_n=10,
min_prop=0.7, trim_lfc=0.3, trim_sum=0.05, tmm_method='TMM', log2_fc_cutoff=np.log2(1.5),
p_value_cutoff=0.05, p_value_column='fdr', label_log2_fc_up=None,
label_log2_fc_down=None)` is the only raw-count entry; a two-group analysis is
`comparisons=['B - A']`.

- Counts use the same exact-integer, nonnegative, non-bool/noncomplex validation
  and total-sum bound below. Metadata index must match sample columns **exactly**;
  extra/missing IDs are errors, and metadata is copied and reordered. Condition
  and biological-unit columns must be distinct and contain nonblank strings.
  Biological units are globally unique, with **at least two observed groups and
  at least two samples per group**. Independence is a caller assertion, not a
  consequence of unique IDs; paired, repeated or covariate-adjusted models are
  outside this entry.
- Design columns are observed groups in fixed lexicographic order; unused
  categorical levels are ignored. Group names and the safe bounded linear
  `comparisons` grammar are exactly those described for continuous expression
  above. Contrast keys preserve the supplied text. Positive log_fc follows the
  actual contrast weights, including reverse and composite contrasts.
- Filtering occurs **once across all samples**, using original libraries and
  all aligned group labels. The default is group-aware `filter_by_expr`, not
  the old API's explicit CPM default. Alternatively use `filter_method='cpm'`
  with explicit `min_cpm` and `min_samples`; supplying these with `filter_by_expr`
  is an error. Other filtering and normalization parameters retain the existing
  counts semantics documented below.
- Retained library sizes are recomputed, then one TMM/TMMwsp normalization and
  one voom transformation use the full multi-group design. Voom internally
  estimates its trend using a preliminary fit; one downstream weighted
  `lm_fit`, one full-matrix `contrasts_fit` and one `e_bayes` handle all requested
  contrasts together. There are **no separately fitted two-group results to
  concatenate**. Including another group can change voom weights and moderation;
  a multi-group pairwise contrast need not equal a two-group-only analysis.
- One dict returns exactly `df`, `plot`, `fit`, `weighted_fit`, `voom`, `design`,
  `contrasts`, `sample_metadata`, `libraries`, `filter`, `normalization`,
  `fdr_scope`. No extra counts copy or file output; `plot` holds one volcano
  per contrast (drawn only when the caller renders it).
  Native backend fit/voom components are retained. Each contrast table has
  `gene_id/passed_filter/log_fc/ave_expr/t/p_value/fdr/log_odds/fold_change/regulation`, in
  original gene order; filtered-out rows retain true NA statistics, including NA
  (never `not_significant`) in log_odds, fold_change and regulation. log_odds is the backend `lods`,
  `fold_change=2**log_fc`, and regulation follows `p_value_column`, `p_value_cutoff` and
  `log2_fc_cutoff` as in `run_bulk_limma_expression`.
- BH is separate per contrast over **all retained genes**, including retained
  NA hypotheses in the denominator. Filtered-out genes do not enter the family.
  NA p-values remain NA, including an entirely NA contrast. Input is unchanged.

Synthetic validation covers three-group weighted least-squares coefficients,
residual variances and contrast standard errors, a unit-weight OLS oracle,
reverse/composite contrasts, sample/metadata reordering, categorical levels,
shared backend call counts, filtering, NA BH, nonmutation and invalid
inputs. This does not establish full-chain R numerical parity or biological
validity. Backend import-isolation tests run before plot-drawing suites:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
python -B -m pytest -q \
  tests/stats/test_vendor_limma.py tests/stats/test_bulk_limma_counts.py \
  tests/stats/test_bulk_limma.py tests/stats/test_expression_filter.py \
  tests/_r/test_gam_tmm_extensions.py tests/stats/test_bulk_limma_expression.py
```

## Raw counts: expression filtering and internal TMM

Pass `tmm_reference_sample=None` (the default) for automatic reference selection after filtering, or a sample ID to fix it; `tmm_method='TMMwsp'` selects singleton-pairing normalization. Returned diagnostics report the method and chosen reference. See [VALIDATION.md](VALIDATION.md) (TMM / TMMwsp row); these are factor-level synthetic comparisons, not full edgeR/limma equivalence.

```python
from sctidy.stats.bulk_limma import run_bulk_limma
# default: group-aware filter_by_expr
out = run_bulk_limma(counts, samples, ["treated - control"], condition="condition",
                     biological_unit="donor", min_count=10, min_total_count=15,
                     large_n=10, min_prop=0.7)
# explicit CPM rule and a fixed TMM reference
out = run_bulk_limma(counts, samples, ["treated - control"], condition="condition",
                     biological_unit="donor", filter_method="cpm", min_cpm=1, min_samples=2,
                     tmm_reference_sample="sample_control_1")
result = out["df"]["treated - control"]
```

Do not supply `min_cpm` or `min_samples` with `filter_by_expr`; the rules are
alternatives, not consecutive filters. `out['filter']` records the chosen rule
and its parameters. No data or results are saved automatically.

`counts` is a gene × sample DataFrame of finite nonnegative integer counts,
with unique nonempty string axes; bool/complex/fractional values are rejected.
Each value and the total sum must be below 2**53. Sample metadata IDs must
match exactly; metadata is copied and reordered to count columns. There must
be at least two groups, each with at least two independent biological units;
units must be globally unique. Pairing, technical repeats and covariates are
not silently inferred. Zero libraries (before or after filtering) are errors.

## Scientific contract

- `_vendor.tmm.filter_by_cpm(counts, min_cpm=..., min_samples=...)` computes
  CPM using original column sums and requires CPM >= min_cpm in at least
  min_samples samples. Parameters are explicit. This is **not filterByExpr**.
- `_vendor.expression_filter.filter_by_expr(counts, group=...)` implements the
  group-input rule of edgeR `filterByExpr`: CPM cutoff is
  `min_count / median(original_library_sizes) * 1e6`; required sample support is
  the smallest group size. Above `large_n`, support becomes
  `large_n + (smallest_group_size-large_n)*min_prop`, and it is then capped at
  `max_n_samples` (default 40, edgeR >= 5.0 `max.n.samples`; `np.inf` disables
  the cap, which reproduces edgeR < 5.0). Total counts must also
  reach `min_total_count`. Support is counted across all samples, not required
  separately in every group. Bulk uses its aligned condition labels.
  No custom library sizes or arbitrary design matrices are supported.
  Standalone filtering returns a named boolean Series, including all-False;
  the bulk wrapper requires at least two retained genes.
- At least two genes must remain for the bulk chain. Recompute retained
  library sizes, then run `_vendor.tmm.tmm_normalization` with a named
  reference sample or explicit automatic selection (`None`). Select ordinary
  TMM or TMMwsp through `tmm_method`.
- Ordinary TMM uses only shared positive features: M is the log2 ratio of
  library-normalized proportions; A is their mean log2 proportion. A must
  exceed -1e10. M and A are separately trimmed by average-tie rank bounds
  floor(n*trim)+1 through n-floor(n*trim), inclusive. The retained intersection
  receives inverse delta-method binomial variance weights. Count=1 is valid;
  single-sided positive features are excluded, never paired (not TMMwsp).
- All |M| < 1e-6 yields a raw factor of 1 with a diagnostic. No common positive
  expression, no eligible A, empty trimming intersection, nonpositive variance
  or invalid factors raise errors, rather than silently using unity. This is
  an intentional difference from edgeR fallback behavior.
- Factors are geometrically centered. Effective library sizes = retained
  library sizes × factors. Raw retained counts are **not divided** by factors.
  Voom receives effective library sizes only; normalize_method='none', plot=False.
- Accepted internal `_vendor.limma` performs voom, observation-level weighted
  lm_fit, contrast [-1,+1] and e_bayes(trend=False, robust=False). Positive
  log_fc follows the contrast weights. No duplicated implementation of that chain.
- All input gene rows and their order are retained in `df`; filtered-out rows
  have NA statistics. BH family is all retained genes. Backend NA p-values use
  1 internally for the family denominator, then are restored to NA.

## Returns

A named dict with `df` (one contrast-keyed DataFrame), `fit`, `weighted_fit`,
`voom`, `design`, `sample_metadata`, `libraries`, `filter`, `normalization`,
`fdr_scope`. Statistics are gene_id, passed_filter, log_fc, ave_expr, t, p_value,
fdr, log_odds, fold_change, regulation (log_odds, fold_change and regulation are NA for filtered-out
genes; cutoffs are `log2_fc_cutoff`, `p_value_cutoff`, `p_value_column`).
`normalization.diagnostics` records reference, rank-trim parameters,
shared counts, used counts, singleton exclusions and raw log2 factors.
Standalone TMM returns named Series `norm_factors`, `library_sizes`,
`effective_library_sizes`, plus `diagnostics`.

## Provenance, evidence and limitations

New TMM code is independently authored from Robinson & Oshlack (2010),
Genome Biology 11:R25, doi:10.1186/gb-2010-11-3-r25. The public edgeR
RELEASE_3_20 source is a static mathematical/behavior reference only. Exact
hash and differences are in `_vendor/tmm.MANIFEST.json`. No conorm source
was read, imported or copied; no package installation is needed.
MIT covers the newly authored TMM file only, not separately vendored limma.
No root license is changed. Existing limma combined-distribution license
review remains a release gate.

Validation uses explicit hand arithmetic, independent scalar-rank oracles,
sparse/extreme synthetic counts, WLS normal equations, BH arithmetic, reverse
contrast, sample permutation and external backend blocking. No R/edgeR
runtime oracle was performed in the original implementation batch; subsequent TMM-only R comparisons are documented separately. No real-data analysis or full-chain numerical R parity,
arbitrary-design filterByExpr equivalence, paired/GLS fit, quality weights or
plotting is claimed. The group-input filter has a frozen original edgeR 5.0.0
oracle (R 4.6.2, Bioconductor 3.24): 36 synthetic cases (balanced/unbalanced
groups, large groups, depth differences, low counts, two parameter sets, and
2 x 60 / 55 + 70 sample groups with genes whose support lies between the
`max_n_samples` cap and the uncapped rule). The 24 earlier cases give the same
masks as edgeR 4.4.2. The reproduction script below is kept in the
repository-local archive `internal/docs-history/docs/validation/` and is not part
of the distributed source tree:

```bash
python internal/docs-history/docs/validation/reproduce_expression_filter_edger5.py \
  --rscript /path/to/Rscript-with-edgeR-5 --output /path/to/new-reference.json
```

Daily tests use `tests/data/filter_by_expr_edger.json` without an R dependency.
The filter implementation has separate GPL-3.0-only provenance in
`_vendor/NOTICE-expression-filter`; it does not change the MIT declaration
on the independently authored TMM implementation or establish full-chain parity.

## Full-chain R oracle (run_bulk_limma.R; R 4.6.2 / limma 4.0.0 / edgeR 5.0.0, 2026-11-27)

`tests/stats/test_bulk_limma_r_oracle.py` sources `r_scripts/run_bulk_limma.R` in the reference R environment (R 4.6.2, limma 4.0.0, edgeR 5.0.0) on synthetic data. The data have three groups (4/4/3 samples), metadata in a different order from the counts, and extra metadata rows. The contrasts are `trtA - ctrl`, `trtB - ctrl` and `(trtA + trtB)/2 - ctrl`. The R and Python results agree as follows:

- `run_bulk_limma_expression` with `log_transform=True` and `False` (the latter on signed, already-transformed input):
  - log_fc, ave_expr, t, p_value, fdr, log_odds and fold_change within rtol 1e-10;
  - regulation labels (R `UP`/`DN`/`nonsig` mapped to `up`/`down`/`not_significant`), gene order, design columns and the contrast matrix identical.
- `run_bulk_limma` (multi-group), which runs filterByExpr, then TMM, then voom (R oracle uses R `p_value_column="P.Value"`, Python `'p_value'`):
  - the set of retained genes is identical;
  - log_fc, ave_expr, t, p_value, fdr, log_odds and fold_change agree within rtol 1e-10;
  - regulation labels are identical (after the same value mapping) on retained genes, and log_odds, fold_change and regulation are NA on filtered-out genes.
- `run_bulk_limma` with one two-group contrast and the default `fdr` and cutoffs: same agreement.

**Volcano (`out["plot"]`, all three comparison entry points):** these follow the `run_bulk_limma.R` plot code.
- P values are floored at the smallest normal double, as in R `pmax(p, .Machine$double.xmin)`.
- A simple contrast has exactly two nonzero weights, +1 and -1. Its title is `"A vs B"` and its legend names are `"A-high"` / `"B-high"`. Any other contrast uses the contrast text as the title and `"Positive contrast"` / `"Negative contrast"` as legend names.
- Legend entries are formatted as `"name  (n = k)"`. The subtitle is `"FoldChange ≥ x  |  column < cutoff"`.
- `label_log2_fc_up` / `label_log2_fc_down` label significant genes with `log_fc >= up` or `log_fc <= -down`.

`test_counts_volcano_matches_r` (for `p_value_column` `p_value` and `fdr`; R `P.Value`/`adj.P.Val`) compares the following with R ggplot objects: title, subtitle, y label, legend labels with counts, and the labelled gene set.

**voom span:** limma 4.0.0 `voom` defaults to `adaptive.span = TRUE` (changed in limma 3.65.4); the lowess span is `chooseLowessSpan(n_genes, small.n = 50, min.span = 0.3)`. `stats/bulk_limma.py` now calls the vendored `voom` with `adaptive_span=True`, matching `run_bulk_limma.R` under limma 4.0.0. Earlier scTidy versions followed limma 3.62.2 (`span = 0.5, adaptive.span = FALSE`); compared with those versions, count-path voom weights, t, P and log_fc change (in a synthetic comparison, maximum relative differences were about 2e-3 in weights and 7e-3 in P). The `filterByExpr` rule now follows edgeR 5.0.0, including the `max_n_samples = 40` cap; it only changes results when the smallest group has more than about 52 samples.

**Remaining differences from R:**
- Python count tables keep every input gene; filtered genes are NA and marked by `passed_filter`. R returns only the retained genes.
- Count tables carry log_odds, fold_change and regulation (cutoffs `log2_fc_cutoff`, `p_value_cutoff`, `p_value_column`). Filtered-out genes have NA in these three columns, never `not_significant`, and are not drawn in the volcano.
- Volcano label positions: R uses ggrepel, Python uses plotnine `adjust_text`, so positions differ. Only the set of labelled genes is compared.
- Group names must be Python identifiers.
- A design with covariates or pairing is available only through `run_bulk_limma_design`. The R script itself supports only `~0 + group`.

## Naming batch (2026-11-25)

Result columns follow the package naming rules (no dots, `gene_id` for the
gene identifier). R limma/`run_bulk_limma.R` names map as follows; values are
unchanged except for the `regulation` labels, which map 1:1.

| R / previous name | Current name |
|---|---|
| `gene` | `gene_id` |
| `P.Value` / `P_Value` | `p_value` |
| `adj.P.Val` / `adj_P_Val` | `fdr` |
| `DEGs` | `regulation` |
| `UP` / `DN` / `nonsig` (values) | `up` / `down` / `not_significant` |
| `logFC` | `log_fc` |
| `AveExpr` | `ave_expr` |
| `B` | `log_odds` |
| `FoldChange` | `fold_change` |

`t` is unchanged; the volcano subtitle text `FoldChange ≥ x` is display text, not a column. `p_value_column`
accepts `'fdr'` (default) or `'p_value'`; the old spellings raise a
`ValueError` naming the new value (no alias). Genes removed by the expression
filter keep NA in `regulation`. The volcano colours, legend order
(`down`, `not_significant`, `up`) and legend text are unchanged.
