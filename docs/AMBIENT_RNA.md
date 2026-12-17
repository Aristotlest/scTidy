# Ambient RNA estimation and correction (clean-room implementation)

`sctidy.qc.ambient_rna` estimates per-capture ambient ("soup") profiles,
contamination fractions (known-negative Poisson estimate or an automatic
marker-based estimate) and subtracts ambient counts. It is an independent
**clean-room reimplementation** (GPL-3.0-or-later) of the method of Young &
Behjati, *GigaScience* 2020; 9(12):giaa151 (SoupX). It was written from the
paper, the prose of the SoupX 1.6.2 help pages, the scTidy contract tests and
black-box runs of exported SoupX functions; no SoupX source code was read or
copied. Specification, main-session decisions and the implementer's provenance
log are in [docs/cleanroom/soupx/](cleanroom/soupx/). Production is
Python/NumPy/SciPy/pandas; no R subprocess, multinomial, soupOnly or CellBender.
See the [subtraction example](../examples/ambient_rna_correction.py) and the
[automatic example](../examples/ambient_rna_auto.py).

## Inputs and outputs

All APIs accept AnnData or the existing sctidy_object unwrap. Pass `source='X'`,
`'layer:<key>'`, or `'raw'` explicitly. `raw` here selects AnnData.raw; it does
**not** declare unfiltered droplets. Sources must be registered as `counts` in
`uns['sctidy']['sources'][source]['kind']`, or explicitly declared original counts
using `counts_source=True`. A registered non-count source is always rejected.
Numeric integer checks cannot prove biological count provenance: the declaration
is the user's responsibility. Backed objects require explicit `to_memory()`.

```python
from sctidy.qc.ambient_rna import (
    estimate_ambient_profile, estimate_ambient_contamination,
    correct_ambient_counts,
)
profile = estimate_ambient_profile(
    raw, source='X', counts_source=True, capture_column='capture',
    raw_unfiltered=True, called_cells=cells.obs_names,
)
result = correct_ambient_counts(
    cells, profile=profile, contamination=0.1,
    source='X', counts_source=True, capture_column='capture',
    cluster_column='cluster',
)
# Explicit user action only; no layer is written by the module.
cells.layers['ambient_corrected'] = result['corrected_counts']
```

For a Cell Ranger or STARsolo run, read both matrices with one convention through
`object_io.load_samples(platform='10x_chromium')` (`matrix='raw'` for all droplets,
`matrix='filtered'` for the called cells; a `fastq_to_object` or `run_omics_workflow`
result is named the same way). Obs names are the barcodes (STARsolo barcodes get the
Cell Ranger suffix `-1`), the `sample_id` column is the capture, var names are the
Seurat feature names with the IDs in `var['gene_ids']`, counts are registered as
`counts`, and only Gene Expression features are kept, so the provenance checks below
hold without renaming. `run_samples_integration` prefixes barcodes with the sample ID
when samples are merged.

```python
from sctidy.io.object_io import load_samples
cells = load_samples({'S1': 'runs/S1'}, platform='10x_chromium')['S1']
droplets = load_samples({'S1': 'runs/S1'}, platform='10x_chromium', matrix='raw')['S1']
profile = estimate_ambient_profile(
    droplets, source='layer:counts', capture_column='sample_id',
    raw_unfiltered=True, called_cells=cells.adata.obs_names,
)
```

Raw must contain the full original unfiltered droplet universe, retaining empty
droplets. The profile pools only droplets with strict `lower < UMI < upper`,
default `(0,100)`, independently per capture. No capture pooling occurs.
`called_cells` optionally excludes explicit barcode IDs (deviation 10; unknown
barcodes raise `ValueError`). Omitting it includes
called cells if they satisfy the UMI bounds. Zero-total ambient pools fail.

`profile` returns full gene × capture probabilities (including zero-profile
genes), pool counters, raw barcode/capture membership and SHA256 count-row
fingerprints, plus parameters. This metadata scales with raw barcode count,
not raw dense matrix size. Barcodes and gene IDs must be globally unique,
nonempty strings; repeated barcode sequences across captures must be prefixed
before analysis. Source/capture IDs are preserved, not renamed internally.

Cells must be an exact original-count subset of raw, with the same capture for
each barcode and exactly the same complete selected-source gene set. Gene order
may differ and is label-aligned. Counts for each cell are compared using a
canonical full-gene-axis fingerprint. Missing genes, including zero-profile
genes, are rejected. A differently indexed AnnData.raw uses its own full gene
axis: output dimensions follow the selected source, so assigning to a smaller
main gene-axis layer is not possible without an explicit user decision.

`contamination` accepts a finite scalar `0 <= rho < 1`, an exactly ordered
cell-indexed pandas Series, or the per-capture result of
`estimate_ambient_contamination`. No clipping occurs. Values above 0.5 produce
one warning per API call; these values require careful biological justification.
Zero rho is valid. Booleans are not numeric contamination fractions.

## Known-negative estimation

Provide a nonempty dict of gene-set names to explicit gene IDs, and `cell_mask`,
a Boolean pandas DataFrame with exactly the cells' barcode order and dict column
order. True declares biological non-expression of that set in that cell.
Unknown IDs, missing/non-Boolean masks and duplicate selected gene/cell pairs
across overlapping sets fail. The global per-capture Poisson estimate is
`sum(observed negative counts) / sum(cell UMI * ambient negative fraction)`.
Every capture requires positive identifiable expected support; an unsupported
selected set fails. Zero observed counts with positive expectation yields rho=0.
A rho outside `[0,1)` fails, never clips. No confidence interval is provided;
this is not SoupX's profile-likelihood interval and not universal inference.

## Automatic estimation

```python
from sctidy.qc.ambient_rna import auto_estimate_ambient_contamination
estimation = auto_estimate_ambient_contamination(
    cells, profile=profile, source='X', counts_source=True,
    capture_column='capture', cluster_column='cluster',
)
# Inspect support BEFORE correction; no fallback is supplied for unavailable rho.
assert estimation['estimates']['supported'].all()
corrected = correct_ambient_counts(
    cells, profile=profile, contamination=estimation, source='X',
    counts_source=True, capture_column='capture', cluster_column='cluster',
)
```

The single result dict contains distinct `estimates` (capture-indexed rho,
`rho_low`, `rho_high`, status, supported, marker/evidence counts, low_support),
`markers` (capture/gene/own cluster, TF-IDF, detection frequencies, BH `fdr`,
ambient probability/threshold, deterministic rank, Boolean selected), `evidence`
(capture/gene/target cluster, observed/expected, raw ratio/rank, minimum cell
BH value `min_cell_fdr`, Boolean eligible, exclusion reason, fitted posterior shape/rate),
`params`, and the detached existing `profile` provenance. The cleanroom port
keeps the SoupX SPEC names `qval`/`min_cell_q` internally; they are renamed to
`fdr`/`min_cell_fdr` at the public return. No count matrix is
returned by estimation or modified. Numeric labels are rejected, not coerced;
string `'0'` is a valid capture/cluster label. Keys must name distinct columns.
Counts, full gene set, original raw membership and row fingerprints are checked
using the same validation path as known-negative estimation and correction.

For a correction of only selected captures, either fit that exact original-count
cell subset, or pass this exact container shape (no captures silently dropped):

```python
capture_ids = list(cells_subset.obs['capture'].unique())
contamination_subset = {
    'estimates': estimation['estimates'].loc[capture_ids].copy(),
    'profile': estimation['profile'],
}
# Pass contamination_subset to correct_ambient_counts(cells_subset, ...).
```

### Method (evaluated independently inside each capture)

Identical cluster labels in different captures never share observations or priors.

1. **Markers.** Binarise counts `> expression_cut` (default .9), count detections
   per cluster, `tf = detections / cluster_cells`,
   `idf = log(capture_cells / total_detected_cells)`, `tfidf = tf * idf`.
   Zero-detection genes score 0, not NaN. Hypergeometric upper tails
   `P[X >= detections]` are BH-adjusted across all genes per cluster; only
   `q < marker_fdr_cutoff` (default .01) compete. Each gene keeps its most specific
   significant cluster. Ties use lexical gene/cluster IDs; rank starts at 1 and
   is TF-IDF order before ambient filtering.
2. **Filters and cap.** A marker is used only if `tfidf > tfidf_min` (1.0) and its
   ambient probability is `> quantile(profile, soup_quantile)` (.90, linear /
   R type-7). Both comparisons are **strict** (see deviations). Of the genes
   passing both filters, at most `max_markers` (100) are used, in TF-IDF rank
   order; `selected` flags them and `n_markers` counts them. The `markers` table
   itself lists every candidate. Equal-probability profiles may yield no markers;
   there is no hidden threshold relaxation. Small synthetic channels may need
   explicit lower TF-IDF/quantile thresholds (the example shows this).
3. **Non-expressing clusters.** For each selected gene, test each cell against a
   Poisson mean `UMI * profile * maximum_contamination` (.8) with `P[X >= observed]`,
   BH across cells for that gene; exclude a cluster if **any** cell q-value is
   `< rho_fdr_cutoff` (.2). The gene's own marker cluster is always excluded.
   `min_cluster_cells=1`, `min_expected=1.0` (exposure at rho=1, passes with `>=`)
   and `min_evidence=1` are explicit support gates; no observed-count minimum is
   imposed, so an observed zero remains usable evidence.
4. **Likelihood and prior.** Each eligible gene/cluster pair contributes
   `observed ~ Poisson(rho * expected)`, `expected = cluster_UMI * ambient_prob`.
   The Gamma prior has **mode** `prior_rho=.05` and SD `prior_sd=.10`:
   rate `(m + sqrt(m*m + 4*s*s))/(2*s*s)`, shape `1 + m*rate`; the conjugate
   posterior is shape `shape+observed`, rate `rate+expected`. Mode zero gives an
   exponential prior; SD must be positive.
5. **Posterior mixture.** The equal-weight arithmetic mean of the pair posterior
   densities (a mixture, not a product of independent evidence) is maximised on
   `[0, maximum_contamination]` with 1001 grid probes plus bounded refinement of
   the best interior probe; a boundary mode is returned exactly. The reported
   interval (`credible_level`, default .95) is the equal-tailed interval of the
   truncated mixture, from the analytic Gamma CDF.

### Deliberate deviations and black-box findings

Each item is asserted by the listed test (`tests/qc/test_ambient_rna_cleanroom.py`
unless noted; R-backed checks are in `tests/qc/test_ambient_rna_soupx_r_oracle.py`).
Decision numbers refer to [DECISIONS.md](cleanroom/soupx/DECISIONS.md).

| # | Behaviour | SoupX (help/paper/black-box R) | Test |
|---|---|---|---|
| 1 | `prior_rho` is the prior **mode** (D8). | The autoEstCont help describes `priorRho` as the mode of the Gamma prior; the paper and vignette describe it as the mean. scTidy follows the help. | `test_prior_is_parametrised_by_mode_not_mean` |
| 2 | Mode search on `[0, maximum_contamination]`; exact 0 and exact upper boundary are possible (D9). | R reports rho on a 0.001 grid starting at 0.01. | `test_mode_search_has_no_lower_bound_and_boundary_is_exact`; R: `test_rho_grid_and_mode_floor` |
| 3 | Interval is the equal-tailed interval of the truncated posterior mixture (D9). | R summarises the posterior differently (FWHM-type range); not labelled a CI here. | `tests/qc/test_ambient_rna_auto.py::test_analytical_gamma_poisson`, `::test_equal_weight_mixture_analytic_cdf` |
| 4 | tf-idf filter strict `tfidf > tfidf_min` (D10 revised). | Help: "greater than"; black-box R drops a gene whose tf-idf equals `tfidfMin` and keeps it just below. | `test_tfidf_and_quantile_filters_are_strict`; R: `test_tfidf_filter_strict_like_r` |
| 5 | Soup-quantile filter strict `ambient_prob > quantile`. | The help says "at or above". A direct black-box probe of SoupX 1.6.2 (fixture with soup fractions `.001`×4, `.996`, `0`, so every quantile in `[.2,.8]` equals `.001` exactly) gives "no plausible marker genes" for `soupQuantile` .2, .5, .8 and a fit for .19; scTidy agrees on all settings. This **overrides** the DECISIONS #10 revision (`>=`), which rested on an earlier probe in which the tied gene was also a tf-idf marker of other clusters; the blocking contract test (`soup_quantile=1 -> no_markers`) is therefore unchanged. | `test_tfidf_and_quantile_filters_are_strict`; `tests/qc/test_ambient_rna_auto.py::test_endogenous_poisson_exclusion_and_strict_quantile`; R: `test_soup_quantile_filter_strict_like_r` |
| 6 | `max_markers` caps the quantile-filtered markers by tf-idf rank; the `markers` table is not truncated. | Black-box R: `fit$markersUsed` lists every gene with tf-idf > `tfidfMin`, independent of `maxMarkers` and `soupQuantile` (120 genes on the oracle fixture at every setting, which explains the earlier "120 > maxMarkers=100" observation), while R's rho changes with `maxMarkers`. Capping the filtered set by rank reproduces R's rho within 0.0012 over `maxMarkers` ∈ {5,20,100,1000} × `soupQuantile` ∈ {0,.9}. | `test_max_markers_caps_selection_by_rank_not_the_marker_table`; R: `test_max_markers_rule` |
| 7 | A marker's own cluster never contributes evidence (D11). | Extra conservative safeguard, not in the help or paper. | `test_own_marker_cluster_excluded` |
| 8 | `low_support` flags fewer than `LOW_SUPPORT_EVIDENCE = 10` eligible pairs (D6). | Not a SoupX concept. | `test_low_support_constant` |
| 9 | `round_to_int=True` uses a local `numpy.random.default_rng(random_seed)` in CSR order (D13). | R's random stream is not reproduced; only the distribution is compared (O7). | `test_rounding_uses_local_generator_in_csr_order`; R: `test_o7_rounding` |
| 10 | `called_cells` are excluded from the ambient pool. | estimateSoup does not exclude them. | `test_called_cells_are_excluded_from_profile_pool` |
| 11 | Removal that positive-weight genes/cells cannot absorb is reported as `unallocated`, never spread to zero-profile genes. | SoupX's allocation may produce NaN in this edge case. | `test_unsupported_removal_is_unallocated_not_redistributed`, `test_alloc_properties`; `tests/qc/test_sc_ambient_rna.py::test_zero_cells_and_expansion_exhaustion` |

Interface changes from the earlier (removed) port, following the clean-room
specification: `raw_unfiltered` has no default and must be `True`;
`counts_source` defaults to `False` and accepts only a bool; the
`correct_ambient_counts` default `random_seed` (formerly `seed`) is 0 (was 1). Rounded outputs of the
earlier port are not reproduced for any seed.

Uncertainty is **conditional on selected markers, assumed non-expression,
profile and fixed cell totals**. It does not propagate profile/cluster/selection
uncertainty, prove biological non-expression, or turn correlated gene/cluster
pairs into independent replicates. Cell-total plug-in exposure and Gamma-mixture
robust-mode recovery are model-based approximations. Weak markers, homogeneous
captures, dense ambient detection, and endogenous expression below screening
power can make estimates unreliable. Inspect all evidence and thresholds;
`low_support=True` flags fewer than 10 eligible pairs without silently changing
parameters. No claim of real-data calibration; R agreement is reported only for the synthetic oracle fixtures below.

Unavailable rho is NaN with `zero_counts`, `insufficient_clusters`, `no_markers`,
`no_valid_evidence`, or `insufficient_evidence`; `supported=False`.
Correction rejects these statuses and nonfinite rho. No fabricated zero or
arbitrary fixed fraction is substituted. A supported zero is possible when zero
observed contamination evidence and a zero-mode prior yield a boundary mode;
a positive-mode prior may instead yield a small positive posterior mode.
`rho_rank` is deterministic ratio order within each gene/capture, **diagnostic
only**, never an undisclosed eligibility filter. Posterior columns are NaN for
excluded pairs or an unfitted capture. Marker rank is TF-IDF order before ambient
filtering. Boolean flags are actual bool; thresholds accept finite nonnegative
`tfidf_min`, `expression_cut`, `prior_rho`, quantile in [0,1], FDR in (0,1],
credible level in (0,1); integer minima/max_markers/budget must be positive,
`0 <= prior_rho < maximum_contamination < 1`. Booleans are not numbers.

Automatic dense-temporary preflight uses conservative byte estimate
`8*(12*genes*clusters + 12*cells + 12*genes + 12*max_markers*clusters)` per
capture **before aggregate/detection densification**; sparse matrices stay sparse
except cluster summaries and one cell/gene vector. Default budget 64 MiB.
Inputs, sparse copies, returned tables/provenance and overall RSS are not covered.
No global RNG, file saves, R, network, or new dependencies are used.

## Allocation and diagnostics

Subtraction is weighted **capped allocation**, not `max(x - expected, 0)`:
saturate low-capacity genes then redistribute across remaining positive-weight
genes. Zero-probability genes never absorb residual background. If positive
support has insufficient capacity, residual removal is explicitly unallocated,
not redistributed into zero-profile genes (deviation 11).

Clusters are nested within capture. Aggregate target is `sum(rho_i * UMI_i)`,
equivalent to count-weighted cluster rho. Gene removals are expanded back across
cells using expected-soup weights and observed gene capacities. Full-gene removal
is handled directly (relative tolerance `FULL_REMOVAL_TOLERANCE = 1e-9`): when all counts of a cluster gene are
removed, those capacities are removed directly, including cells with zero
individual expected-soup weight. For partial gene removal only positive-weight
cells participate. There is no fallback to simple cell subtraction.

The single result dict contains:

- `corrected_counts`: float CSR, original selected-source axes and order,
  nonnegative and no greater than original counts; original zeros preserved.
- `obs`: detached complete cell metadata copy, without automatic mutation.
- `diagnostics`: per-cell rho, target and actual removal, unrounded removal,
  and signed `target_minus_actual` (not an unallocated claim at cell level).
- `capture_diagnostics`: target, actual, `allocation_unallocated`, and
  `unallocated` computed before rounding. A capture residual includes both
  unsupported cluster removal and unsupported expansion.
- `profile`, `params`: copied profile and provenance/settings.

Cluster expansion does **not** conserve each cell's rho×UMI target: actual cell
removal can be above or below it. Capture residuals are nonnegative up to floating
point tolerance; rounding can change actual removal in either direction.
`round_to_int=True` performs stochastic floor/Bernoulli rounding with a local
seeded NumPy generator, without changing global RNG state. It does not reproduce
R's random-number sequence (deviation 9). Fractional output is the default.

No input counts, layers, raw, metadata, registry or files are written.
No full raw matrix is densified. Cluster submatrices remain sparse; temporary
dense vectors are bounded using `max_dense_bytes` (default 64 MiB, conservative
8-vector allowance based on max(cells, genes)). This is a temporary-vector
budget, **not** a process RSS guarantee: inputs, sparse copies, fingerprints and
returned profile copies consume additional memory. Large dense input was already
allocated by the caller. No performance/scale claims beyond synthetic tests.

## Per-sample workflow: `remove_ambient_rna`

`sctidy.remove_ambient_rna(data, raw, ...)` (module `sctidy.workflows.ambient_workflow`)
runs the three steps above for every sample of a `sctidy_dict` (or for one
object), the way the R helper `remove_ambient_rna_soupx.R` and the SoupX
vignette do: per sample, the profile from its raw droplets, `rho` from
`auto_estimate_ambient_contamination` (or a given value), and the per-cluster
subtraction with stochastic rounding. Clusters come from `cluster_column` or a
quick clustering of the sample (Seurat log-normalisation, 2000 HVGs, 30 PCs,
SNN, Louvain at resolution 0.5). The corrected counts replace the counts source
(and `X` or `layers['counts']` when it held the same matrix), and the existing
QC columns are recomputed. Each object also gets `obs['ambient_removed_fraction']`
(per cell, the share of its counts removed; `rho` itself is one value per
sample and is kept only in the record `uns['sctidy']['ambient_rna']`). Cells are
not removed: SoupX corrects counts, so the cell number is unchanged and cell
filtering stays with QC and doublet removal. `run_samples_integration` keeps
each sample's record under `uns['sctidy']['samples'][sample_id]`. A sample whose automatic estimate is
unavailable raises instead of falling back. A second call on corrected objects
raises unless `overwrite=True`. On a `sctidy_dict` the same call is also
available as the method `samples.remove_ambient_rna(raw, ...)`. The raw droplets are
collected like the cells: `find_sample_paths('data', platform='10x_chromium', matrix='raw')`
returns the `raw_feature_bc_matrix` folder of each sample under the same sample IDs, and
`load_samples(..., platform='10x_chromium', matrix='raw')` reads them without cell or
gene filtering. A dict of paths or a path template with `{sample}` also works; a raw path
may be a matrix directory, a `.h5` file or a run directory. A filtered or
filtered-on-read object passed as `raw` raises.

```python
import sctidy as st
samples = st.load_samples(st.find_sample_paths('data', platform='10x_chromium'),
                          platform='10x_chromium', min_cells=0)
filtered = st.run_qc_report(st.remove_doublets_scdblfinder(samples, library_column='sample_id'))['obj_filtered']
raw = st.load_samples(st.find_sample_paths('data', platform='10x_chromium', matrix='raw'),
                      platform='10x_chromium', matrix='raw')
corrected = filtered.remove_ambient_rna(raw)  # or a dict / path template 'data/{sample}/outs/raw_feature_bc_matrix'
corrected.tidy_records('ambient_rna', keys=['rho', 'rho_low', 'rho_high', 'low_support'])
```

Synthetic check only (tests/workflows/test_sc_ambient_workflow.py, two samples with 6 cell
types and true contamination 0.05 and 0.15): the quick clustering recovers the six
types, the true value lies inside `[rho_low, rho_high]`, the corrected counts never
exceed the input counts, and the removed fraction equals `rho`. The point estimate is
close at 0.05 but low at 0.15 (about 0.10 on this small fixture), the same low bias
SoupX shows on R2 cap1 below. No real-data validation.

### `method='decontx'`: vendored DecontX

`remove_ambient_rna(..., method='decontx')` runs DecontX ([Yang et al., *Genome
Biol* 2020; 21:57](https://doi.org/10.1186/s13059-020-1950-6)) per sample instead
of SoupX. The model is vendored from
[decontX-python](https://github.com/NiRuff/decontX-python) 0.3.0 (MIT; commit
867e59d), a Python port of the R DecontX (celda, now the Bioconductor package
decontX), as `sctidy/_vendor/decontx` (see its `NOTICE`). DecontX models each
cell as a mixture of a native profile of its cluster and an ambient profile,
fitted by EM, and estimates the contamination of every cell rather than one
value per sample. Clusters are the same as for SoupX (`cluster_column` or the
quick clustering). `raw` is optional: when given, every raw droplet that is not
a cell forms the fixed ambient profile (R decontX `background`), and one cluster
is then allowed; without it the ambient profile of a cluster is estimated from
the other clusters. Each count is replaced by its expected native part on the
same sparsity pattern, rounded to the nearest integer unless
`round_to_int=False`. The per-cell estimate is written to
`obs['ambient_contamination']`; the record holds `method='decontx'`, the fitted
`delta`, the mean and median contamination and the background used. Settings:
`decontx_arguments` (`max_iter`, `delta`, `estimate_delta`, `convergence`;
decontX defaults), with `random_seed` as the seed.

```python
corrected = filtered.remove_ambient_rna(method='decontx')        # ambient profile from the cells
corrected = filtered.remove_ambient_rna(raw, method='decontx')   # empty droplets as background
corrected.tidy_records('ambient_rna', keys=['method', 'contamination_mean', 'removed_fraction'])
```

Validation reported by decontX-python (its README; not repeated here): against R
decontX 1.10.0 (R 4.6.1) on the 10x Genomics 10k human/mouse mixture (hgmm 3'
v3.1; 9,588 single-species cells, species as cluster labels, default
parameters), the per-cell contamination differs from R by less than 0.0001 on
average and less than 0.001 at most, and correlates with the observed
cross-species read fraction (r = 0.998 human, r = 1.000 mouse), with the same
slight underestimation in R and Python. Its README compares the methods as
follows (from the author's benchmarking study, as stated there):

| Method | Ambient RNA removed | Precision | Conservativeness |
| --- | --- | --- | --- |
| SoupX | ~65% | High | Very conservative |
| DecontX | ~90% | Medium-High | Balanced |
| CellBender | ~90% | Medium | More aggressive |

scTidy checks (`tests/qc/test_decontx_vendor.py`, synthetic data from the upstream
simulator): the vendored model reproduces the upstream golden per-cell result
(max difference 4e-16 single-threaded; asserted at the upstream tolerance, max
2e-3, mean 2e-4), including through `remove_ambient_rna` with the upstream seed,
and recovers the simulated truth at the upstream thresholds (correlation > 0.95,
mean within 0.03, > 80% of ambient counts removed, > 90% of native counts kept).

When to use it. DecontX tells native from ambient counts by how the clusters
differ: the ambient profile is a mix of all cells, so a cell whose own profile
is close to that mix gives the model little to separate. On synthetic data with
clearly different cell types (the upstream simulator, five types, empty droplets
drawn from the mean profile), the mean contamination is within 0.04 of the truth
without raw droplets and within 0.01 with them. When the types share most of
their expression, it overestimates: on the six-type data of the SoupX tests
(private markers 8% of each profile; truth 0.05 and 0.15) the mean is 0.22 and
0.28 without raw droplets and about 0.46 with them, and the overestimate shrinks
as the markers grow (0.06/0.15 without raw at 40%). With samples of closely related
cell states, use SoupX, which estimates one fraction per sample from marker genes
and reports its interval. `tests/qc/test_decontx_vendor.py` checks the distinct-type
case with raw droplets (mean within 0.03, correlation > 0.95).

## Validation

Local tests (approved Python, no R):
`python -B -m pytest tests/qc/test_sc_ambient_rna.py tests/qc/test_ambient_rna_auto.py tests/qc/test_ambient_rna_cleanroom.py -q`.
The first two files are the scTidy contract; the third asserts every deviation
above plus correction and allocation property tests.

Black-box R oracle (opt-in): `tests/qc/test_ambient_rna_soupx_r_oracle.py` runs
exported SoupX 1.6.2 functions (`SoupChannel`, `setSoupProfile`,
`setClusters`, `calculateContaminationFraction`, `autoEstCont`, `adjustCounts`,
`quickMarkers`) through the driver scripts in `tests/fixtures/soupx_oracle/` on
two synthetic fixtures: R1 (the small contract fixture) and R2 (2 captures ×
5000 empty droplets + 600 cells, 6 clusters × 20 private markers, 2000 genes,
true rho .05/.15). SoupX is not a project dependency. Since version unification
U1 (2026-11-26) the oracle runs with the legacy `Rscript --vanilla` (R 4.4.3,
Seurat 5.4.0, Bioconductor 3.20), whose library holds SoupX 1.6.2; the library is
taken from `SCTIDY_SOUPX_RLIB=<lib>` or, under `SCTIDY_RUN_R_ORACLES=1`, from
`soupx_rlib` in `tests/local_paths.toml`. Without either variable the module is
skipped. Results on 2026-11-24 with the earlier separate SoupX library and the
sctidy Rscript (18 passed, 5 skipped because R1 has one cluster per capture):

| Check | Criterion | R2 result |
|---|---|---|
| O1 profile | max abs ≤ 1e-12 | 2.5e-16 (R1 3.3e-16) |
| O2 manual rho | rel ≤ 1e-6 | 1.9e-11 |
| O3/O4 cell/cluster subtraction | entry and cell total ≤ 1e-3 | 1.7e-13 / 9.1e-13 |
| O5 tf-idf and q-values (241 pairs) | ≤ 1e-10 | 4.9e-15 / 2.2e-17 |
| O6 auto rho, defaults | |py−R| ≤ 0.02, both within 0.035 of truth | cap0 .0438 vs .043 (truth .05); cap1 .1202 vs .123 (truth .15) |
| O7 rounding, 200 seeds | ≤ 1% entries beyond 3 SE; total within 3 SE | py 0.35% / z 1.15; R 0.34% / z 0.53 |

Both implementations are biased low on R2 cap1, consistent with marker and
soup-quantile selection effects. These are synthetic checks only; no
real-data calibration is claimed.
