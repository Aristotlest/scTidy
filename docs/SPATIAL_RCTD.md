# Native RCTD: bounded full, doublet and multi modes

`from spatial_deconvolution import run_rctd` is a native NumPy/SciPy CPU
implementation of the spacexr 2.2.1 full-mode model, not NNLS or label transfer.
There is no runtime R, torch, network, automatic download, save or mutation.
Reference and spatial inputs are native AnnData or sctidy_object.
`reference_source` / `spatial_source` select `X`, `layer:<key>` or `raw`; with `None`
(default) each object's registered raw counts are used (`layer:counts`, else `X`);
`raw` retains its independent feature axis. These must be raw integer counts,
not normalized or residual expression. Total UMI is computed before gene restriction.

## Result replacement

`run_rctd(..., overwrite=True, inplace=False)` follows the current R writer default. False checks collisions before fitting. True replaces current type-weight outputs and known result suffixes (cell_type, max_weight, spot_class, first/second type/class/weight, min_score, singlet_score, conv_all, conv_doublet) under the literal requested prefix. Unrelated columns and other prefixes survive. Historical weights for types absent from the current fit cannot be identified safely and remain untouched. Overwrite permission is independent of inplace mutation.

## Bounded support and scientific semantics

- `mode='full'` (default), `'doublet'`, or `'multi'`. The pinned official spacexr
  `run.RCTD` accepts these three modes, **not singlet**. An independent singlet
  mode is therefore not invented: use doublet and inspect `spot_class='singlet'`.
  This is a source/API boundary, not a missing resource or license restriction.
- Reference population as spacexr 2.2.1 `Reference(min_UMI = 100)`: only cells
  with total UMI >= 100 (all-gene totals, computed before gene restriction) are
  used; cells below, including zero-UMI cells, are dropped, not rejected. If no
  cell reaches 100 UMI, `run_rctd` raises (R `Reference()` stops). At least two
  reference types, and every type needs >=25 such cells (`create.RCTD` ->
  `process_cell_type_info(CELL_MIN = 25)` counts the filtered reference; a type
  left with 0 cells counts as 0), otherwise `ValueError` listing the types below.
  When a type exceeds 10000 qualifying cells, `Reference` downsamples and its
  `droplevels()` removes types without any qualifying cell; `run_rctd` then drops
  them as well (RuntimeWarning; they get no weight column) instead of raising.
  Per-cell counts/UMI of these cells are averaged equally within type
  (`get_cell_type_info`), not pseudobulk fractions. `fit` records
  `reference_min_umi` (100), `reference_cells` (used), `reference_cells_below_min_umi`,
  `reference_cells_per_type` and `reference_dropped_types`.
- Exact feature and barcode IDs; duplicate, empty, missing IDs/labels fail.
  Default common genes follow reference order; explicit genes must all occur in
  both sources (unknown IDs fail rather than being silently removed).
- Explicit single capture library (`library_column`, `library`) and finite n-by-2
  `obsm[coordinate_key]` with declared `units`. Coordinates preserve location
  semantics but are not a spatial-neighbor prior. Libraries are never pooled.
- Official UMI [100, 20000000], total selected counts >=10, marker counts >=3,
  >=10 bulk and regression DE genes. Case-sensitive `mt-` exclusion, natural-log
  FC, strict expression/FC inequalities follow the pinned source.
- Regression markers must be within bulk markers. Regression counts above
  **1000 per gene/spot are truncated to 1000 exactly where spacexr 2.2.1 truncates**
  (`K_val <<- nrow(Q_mat) - 3` = 1000; `Y[Y > K_val] <- K_val`): inside every
  non-bulk likelihood (`calc_Q_all`, hence `calc_log_l_vec`, sigma choice and
  doublet/multi scores) and non-bulk IRWLS input (`solveIRWLS.weights` with
  `!bulk_mode`: sigma-fit, full and restricted per-spot fits). The vendored
  `likelihood` and non-bulk `fit` apply `min(y, 1000)` at the same two places;
  `run_rctd` passes raw counts. The bulk fit (`bulk_mode=TRUE`), platform-effect
  normalisation, spot UMI totals and count filters use untruncated counts, as
  upstream. Counts <=1000 are unaffected (bit-identical to the previous release).
  No warning is emitted; `fit` records `count_cap` (1000), `truncated_entries`
  (fitted spot x regression-gene entries >1000), `truncated_spots` (count) and
  `truncated_genes` (names). Counts 0..100 retain the shipped
  official table path. Counts 101..1000 use bounded, cached on-demand evaluation
  of the pinned `prob_model.R::get_Q` quadrature (N_Y=5000, gamma=0.004,
  |Y|<=20) on the same 439-point lambda grid and natural spline. There is no
  high-entry cardinality restriction, downsampling or NB substitute, and no
  clipping below the upstream cap. Numerical failures raise rather than being
  replaced by floors.
- Platform effects are retained: log-residual bulk composition fit followed by
  per-gene observed/expected bulk correction of cell-type profiles.
- Likelihood is the official heavy-tailed log-effect Poisson mixture, not a
  generic NB or Gaussian lognormal approximation. Precomputed official log
  probabilities use natural cubic splines; the 126 sigma candidates and eight
  local-search epochs are retained. At most 1000 sigma-fit spots are selected.
- IRWLS retains Hessian PSD projection, ridge, spectral scaling and 0.3 damping.
  Each Newton step solves `min 0.5 d'Hd + g'd subject to d >= -w` exactly with a
  primal active-set method (Cholesky solves on the free set, no SciPy optimizer).
  The QP is strictly convex (H is positive definite after the 1e-7 ridge), so its
  minimiser is unique and equals R `quadprog::solve.QP` up to rounding. The
  solution is accepted only after a KKT check (feasibility, free-set gradient
  and active-bound multipliers) with tolerance `1e-9 * max(1, |g|_inf,
  |H|_inf * max(1, |w|_inf))`; any failure (non-positive-definite block,
  iteration limit, failed KKT check) raises. Iterations stop, as in
  `solveIRWLS.weights`, when the L1 norm of the weight change
  (`norm(as.matrix(new - old))`, type "O") is <= the tolerance (0.001 per spot,
  1e-4 bulk). Iteration limits are flagged and warn.
- `random_seed` replays R: it means `set.seed(random_seed)` immediately before
  `Reference()`/`create.RCTD()`/`run.RCTD()`. All draws of that path are taken
  from one port of R's Mersenne-Twister/Inversion/Rejection stream in R's order:
  (i) `Reference` downsampling to 10000 cells per type when a type has more than
  10000 cells with UMI >= 100 (the sampled cells then define the profiles);
  (ii) the discarded `create_downsampled_data(reference, 5)` of `create.RCTD`;
  (iii) `choose_sigma_c`'s `sample()` of min(1000, n) spots with UMI > 300;
  (iv) per `chooseSigma` call, `sample(1:length(X), min(1e6, length(X)))` of the
  spot x regression-gene entries (genes vary fastest within a spot). `fit`
  records `sigma_spots` (R's sampled order), `sigma_entry_sha256` (sha256 of the
  0-based int64 entry indices per epoch) and `reference_downsampled`.
  Assumptions of the replay: types are ordered as Python `sorted()`, which is R's
  factor-level order under C collation (`LC_COLLATE=C`; other locales can order
  levels, and so draws (i)/(ii), differently); sigma-fit candidates follow the
  spatial input order (R's `SpatialRNA` column order). Since batch 22 the replay,
  the >= 25 check and the profiles all use the same `Reference` population
  (UMI >= 100, then optional downsampling), in both branches; inputs that R
  rejects (a type below 25 qualifying cells; no qualifying cell) raise before
  any fit. R's `sample(x, 1)` scalar case for a type with exactly one qualifying
  cell only arises in inputs that then fail the >= 25 check.
- Full weights are **not normalized** and are not automatically calibrated cell
  fractions. Missing types/insufficient markers/poor reference identifiability
  can undermine biological interpretation. This is not biological validation.
- Dense work is bounded by `max_dense_bytes` (default 800_000_000 bytes, i.e. 1e8 float64 elements), applied to
  what is actually densified: selected spots x RCTD-selected (marker) genes, and the
  common-gene x type / type x type summaries. All-common-gene quantities (spot UMI
  filter, bulk profile) are computed on the sparse spatial matrix; sparse reference
  counts remain sparse. The parameter never changes results (bit-identical outputs
  verified before/after the batch-10 change for full, doublet and multi modes). The shipped
  likelihood table is ~43 MB compressed, ~46 MB raw; spline cache uses extra RAM.
  Budget is not a hard process RSS limit. Backed/lazy inputs are unsupported.

## Restricted search modes

Both modes reuse the same raw-count filtering, marker selection, bulk platform
correction and sigma fitting as full. Each spot starts with a genuine full fit;
its weights >0.01 define candidates, **not the final output**. Candidate scores
use 25-iteration unconstrained-total nonnegative IRWLS and the official negative
log likelihood. Final restricted fits use 50 iterations, then normalize to sum
one. No new dependency, runtime R or external scientific reference is used.

- Doublet: if no candidate passes, use the first min(3, n_types); if only one
  passes, add the first other type (official order rules). Evaluate all candidate
  singles and distinct pairs. Select the lowest-score pair; assess whether each
  member occurs in every pair strictly below `min_score + confidence_threshold`.
  `cell_type_classes=None` uses identity classes, matching default `create.RCTD`.
  Doublet alone accepts a complete exact type-to-class mapping of nonempty strings;
  missing/extra keys, NA and nonstring values fail (full/multi reject non-None).
  Classes affect confidence/classification only: profiles and weight columns remain
  original cell types, without aggregation. No mouse-brain hardcoded grouping is used.
  Classify as
  reject, doublet_uncertain, doublet_certain, or singlet using the official rules.
  `confidence_threshold=5` and `doublet_threshold=20` follow **create.RCTD defaults**,
  not helper defaults (10/25). Positive finite thresholds are explicit options.
- Doublet `weights` maps the normalized two-candidate fit onto all type columns.
  It preserves both weights even for singlet/reject classification, just like
  upstream `weights_doublet`. It is not upstream's confusingly named `weights`
  (which holds the initial full fit), and is not a one-hot singlet call. `reject`
  remains a computed rejected fit, not a filtered spot; inspect diagnostics.
- Multi: greedily add the candidate giving the best score improvement, accepting
  improvement >= `doublet_threshold`, up to positive integer `max_multi_types=4`.
  Stop if no remaining improving candidate; no candidates after the initial full
  fit raises explicitly as upstream does. Test confidence by replacing each
  selected type with remaining candidates, using strict `< score + threshold`.
  `weights` maps normalized selected-type fits to type columns; unselected types
  are genuine zero weights. A one-type selection has weight one, but does not
  imply a calibrated biological singlet probability.
- Scores precede normalization. With the exact QP and L1 stopping, candidate fits,
  scores and selections reproduced spacexr on the synthetic and D3 fixtures below;
  selections near cutoffs remain sensitive to rounding, so no all-input equivalence
  is claimed.
  Candidate fit iteration limits are additionally surfaced as `score_converged`
  and contribute to aggregate convergence/warnings (upstream does not expose them).
- Other-library/count-filtered observations retain NA weights and search metadata.
  Selection is not a missing-value imputation. Coordinates do not alter likelihood.

## Return

One named dict: `weights` (all original barcodes x cell types, NA for excluded
spots), `diagnostics` (status/nullable convergence), `profiles` (platform-corrected
bulk-marker x type), `platform` (gene factors), and small `fit` metadata including
sigma history, bulk weights, regression genes and convergence. No input count
matrix is returned or duplicated. Inputs including metadata, zero counts and
categories are unchanged. No facade method or automatic metadata writes.
Restricted-mode diagnostics add initial/final/search convergence; doublet adds
`spot_class`, `first_type`, `second_type`, class flags, scores, candidates and
single/pair score tuples. Doublet `all_pairs` and `all_pairs_class` are boolean
pairs aligned to the final (`first_type`, `second_type`) order: exact type and
class presence in every plausible pair. `first_class`/`second_class` flag class
certainty with exact-type uncertainty (not class labels); classification follows
upstream reject/uncertain/certain ordering and swaps. Same-class alternatives in
plausible pairs lower the corresponding singlet score when class presence is
certain but type presence is not. Singlet uses strict `score - min < penalty`;
classification does not discard either continuous fitted weight.
Multi adds ordered `cell_types`, corresponding boolean `confidence`, and `min_score`.
These tuples are small search metadata, not a second dense expression matrix.
Fit metadata records mode/options, `cell_type_classes` as the actual detached
mapping (including identity), and `class_mapping` as the custom mapping or the
legacy `'identity'` marker. No initial-full weights matrix is returned in restricted modes.

## Multi-slice wrapper

`run_rctd_list(reference, *, cell_type_column, reference_source=None, spatial_objects,
spatial_source=None, coordinate_key='spatial', library_column=None, units, libraries=None, genes=None,
random_seed=42, **kwargs)` mirrors R `run_rctd_list`. Every slice must be a native
AnnData/`sctidy_object` with the same reference columns; names come from the mapping
(a plain sequence is named `slice1` ... `sliceN`). The shared gene set is the
intersection of the slices' features in first-slice order, restricted to `genes` in
that argument's order when given; an empty intersection raises. Each slice takes
exactly one library value, either from `libraries` (keyed by slice name) or inferred
when its `library_column` holds a single distinct nonmissing value
(`library_column=None` takes each slice's recorded library column,
`uns['sctidy']['spatial']['library_column']`). Fits are
independent, use identical `genes` and `random_seed`, and are returned as a
slice-name -> result dict; counts are never pooled and nothing is saved.

## Runnable synthetic example

See `examples/spatial_rctd.py`: constructs raw reference and spatial counts,
declares library/coordinates, runs the real model and assigns one result dict.

## Validation and differences

Same deterministic synthetic counts (50 reference cells, 30 genes, 6 spots,
two types, nonconstant platform effect) were run through installed offline
spacexr 2.2.1 revision `9f5dc33c8060f946c6072a138b70e189636e1435`.
Both estimate sigma 0.21 with history 0.84,0.69,0.61,0.53,0.45,0.37,0.29,0.21.
Maximum absolute full-weight difference is 1.7e-15 (batch 20; 0.000616823 under
the former SciPy SLSQP QP with L2 stopping). Official spline value/first/second
derivative max errors on supported boundary probes were 4.45e-14, 7.11e-15, 2.35e-12.
These are synthetic numerical checks, not all-input equivalence.

Exact QP and stopping (batch 20, `tests/spatial/test_spatial_rctd_exact_r_oracle.py`,
installed spacexr 2.2.1 under R 4.6.2): at fixed sigma 0.21 and 0.60, 30 synthetic
four-type spots give per-spot full weights (`solveIRWLS.weights`) and
`process_bead_doublet` weights within 1e-9 with identical classes and pairs, and
scores within rtol 1e-9; the bulk fit (`decompose_full(bulk_mode = TRUE)`) agrees
within rtol 1e-9. On the D3 Visium mouse-brain inputs at sigma 0.30 the full
weights of 2695 spots differ by at most 9.6e-11 and the doublet weights of 117
spots by 6.3e-15 with identical classes and pairs (former port: 0.72 and 99.1%
pair agreement). The root causes were SLSQP's inexact Newton steps and the L2
instead of L1 stopping norm.

R RNG replay (`random_seed`): an R probe on D3 (seed 1) traced every `sample()`
call and the RNG state at each step of `set.seed` -> `Reference` ->
`create.RCTD` -> `fitBulk` -> `choose_sigma_c`: `Reference` and `fitBulk` draw
nothing, `create.RCTD` draws exactly one `sample()` per type (22 types) and
`choose_sigma_c` then draws one spot sample and one entry sample per epoch, with
no other consumption. With the same seed, `run_rctd` selects the same 1000 spots
in the same order and the same 1e6 entries in all eight epochs (2,448,000 entries
each). The opt-in synthetic end-to-end oracle additionally compares sigma history,
final sigma, profiles and weights, with and without `Reference` downsampling.

Reference population (batch 22, `tests/spatial/test_spatial_rctd_reference_umi_r_oracle.py`,
installed spacexr 2.2.1 under R 4.6.2): a synthetic reference with 11 cells below
100 UMI (three zero-UMI cells; one cell at exactly 100 is kept; one type left with
exactly 25 cells) gives the same `Reference` size and per-type counts and raw
`get_cell_type_info` profiles within rtol 1e-12 (the former all-cell average
differs by more than 1e-2); a type pushed to 24 or 0 qualifying cells and a
reference without any cell at 100 UMI stop R and raise in `run_rctd`. Opt-in:
the same fixture end to end with `set.seed` (full and doublet: identical sigma-fit
spots, sigma history and final sigma, weights atol 1e-9, identical doublet
classes and pairs) and a downsampled reference whose all-low-UMI type R drops by
`droplevels()` (same types, profiles and weights).
The official installed table uses count cap 1000 (1003 rows); like spacexr,
larger regression counts are truncated to 1000 in the non-bulk likelihood/IRWLS
inputs only (see Bounded support above). Counts up
to 100 use the unchanged probability rows. Extension rows 101..1000 are generated
in log space using the pinned finite quadrature, only for observed distinct counts
and requested sigma keys. A 1800-row LRU holds two complete high-count sigma
working sets (900 rows each), avoiding within-sigma eviction even when every high
count occurs. Coefficient and knot buffers are at most 31,550,400 bytes (~30.1 MiB),
plus Python object overhead. Quadrature batches remain 16 grid columns (1,280,128
bytes per 10001-by-16 float64 temporary); several temporaries coexist, so this is
not peak RSS. No all-count/all-sigma eager quadrature or persistent disk cache is
created. Cardinality no longer determines acceptance; cold cost scales with cache
misses. Sigma search can revisit evicted rows, so large heterogeneous inputs can
be slow: a bounded cache is not a throughput or hard RSS guarantee. No full K1000
table is loaded or downloaded (~390 MB installed compressed R resources).
Lambda retains official epsilon clipping to [0.0001,1599.9999], including zero;
this is the original model domain convention, not count clipping. Invalid or
nonfinite lambda, noninteger/negative/nonfinite counts and off-grid sigma fail.
The returned fit records sources, coordinate/library keys, likelihood count range,
high-count entry count (`high_count_entries`: fitted spot x regression-gene
entries >100), truncation counts and extension method. Before this release
`high_count_entries` indexed bulk-ordered columns with common-gene positions:
it counted wrong columns or raised IndexError whenever a regression gene's
common-gene position exceeded the number of bulk markers; it now uses the
regression columns. QP nonfinite steps fail explicitly;
identical/singular profiles retain the PSD/ridge path, not a replacement solver.

Synthetic tests compare regenerated rows 0,1,100,101,102 with the shipped official
table (absolute log-probability tolerance 3e-12); rows 101/200/500/999/1000 at sigma
0.10/0.21/1.00/2.00 and lambda .0001/2/80/200/500/999/1000/1599 are checked against
a separate adaptive finite integral, split at density joins and the narrow Poisson
peak (log probability absolute tolerance .003; log derivatives
absolute 3e-4 plus relative .02 away from the natural endpoint). These tolerances
account for finite quadrature and grid interpolation; they do not assert exact
continuous-integration equality. Analytic derivatives are those of the same
natural cubic log-probability spline used in optimization, checked by finite
differences and the independent integral. The 100/101 boundary also compares
both sides directly with the existing official 101/102 rows, avoiding a density
or derivative discontinuity introduced by switching methods. No R executes in
these extension tests. All 126 official sigma keys additionally exercise finite
spline values and both derivatives at eight representative lambda values for all
five high-count probes. This grid-compatibility check is not an independent oracle
at every sigma. Public synthetic full/doublet/multi exercise actual fits with 30
high entries per input, containing 101/200/500/999/1000; 1001 is fitted as 1000 in
every mode without input mutation. Truncation tests (`tests/spatial/test_spatial_rctd_truncation.py`)
show that internal truncation equals explicit clipping of every non-bulk kernel
input, bit for bit, in full/doublet/multi; that the bulk fit receives the raw
excess (bulk weights and platform factors differ from a fully pre-clipped input);
and, with `SCTIDY_RUN_R_ORACLES=1`, compare an installed spacexr 2.2.1 run on a
six-spot synthetic puck with four entries 1001..2600: sigma equal (0.22),
max weight difference full 2.9e-13, doublet and multi 1.1e-13 (atol 1e-9; under the
former SLSQP/L2 port 0.000618 and 0.000416 at atol .0007/.0008), identical doublet
classes/types and multi selections. The LRU eviction test uses mock rows solely to
check storage policy; numerical and public-fit tests use real quadrature. Cold/warm
benchmark measurements are
numerical synthetic checks, not biological validation or a claim of
realistic whole-slide throughput.
Additional real offline R oracles for doublet/multi use both the two-type fixture
and a 100-cell, 60-gene, six-spot four-type fixture (pure/two/three/four-type
mixtures). Maximum normalized weight errors (batch 20): two-type 8.5e-15 doublet
and 4.7e-16 multi against a live spacexr 2.2.1 run (the previously frozen 5-decimal
values were 3e-5 off R); four-type 4.8e-10 doublet and 2.8e-10 multi against
9-decimal R values (former port: 0.00042, 0.000375, 0.000454). Selected types/order, doublet
classes and multi confidence match on these fixtures. Some 25-iteration candidate
fits do not converge in the four-type fixture, even though final fits do; the
native implementation flags these rather than silently asserting convergence.
A four-way true mixture can still be selected as one type by the official greedy
model on this bounded synthetic fixture; numerical parity is not biological
accuracy.
Sources, GPL scope and resource hashes: `licenses/rctd/NOTICE.md` and
`licenses/rctd/SOURCE-HASHES.json`.
