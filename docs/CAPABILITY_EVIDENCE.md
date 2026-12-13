# scTidy capability and performance record

This record tracks pre-release scTidy changes on synthetic inputs. The sample
workflows compare `37f8ed6` with `8c8b2a7`. The grouped workflows use
`8c8b2a7` as their baseline. The timings compare revisions of scTidy only.

## What can be checked

| Capability | Check | Limit |
| --- | --- | --- |
| Tidy operations on native metadata | [Grouping](../tests/core/test_verbs_semantics.py) and [reshaping](../tests/core/test_verbs_reshape.py) preserve categorical order, missing keys, first-observed identifiers and duplicate detection. | Expanded categories deliberately have a separate execution path. |
| Joint metadata, expression and embedding extraction | [Single-cell tests](../tests/core/test_single_cell.py) check column names, collisions, nested object isolation and the dense value limit. | Expression export is a bounded dense table. |
| One sample-by-group definition for composition and pseudobulk | [Sample tests](../tests/stats/test_sample_analysis.py) distinguish an empty denominator, a measured zero and an excluded profile. Selecting groups leaves denominators unchanged. The full support table survives an h5ad round trip. | A sample label alone establishes no independent biological replication. |
| Sample-level inference | [Abundance tests](../tests/stats/test_sample_differential_abundance.py) compare the regression to statsmodels, including pairs, covariates, exclusions and the declared testing family. | The fitted model uses an arcsine square-root transform and HC3 uncertainty. This is a specific model with design assumptions. |
| Auditable analysis history | [History tests](../tests/core/test_methods_text.py) distinguish count aggregation, design construction, composition and abundance regression. They check effective settings such as the denominator and minimum cell count. | Table-only calls can appear in the session log. The object history alone cannot reconstruct every external edit. |
| Library-level spatial inference | [Neighborhood tests](../tests/spatial/test_spatial_neighborhood_statistics.py) compare direct edge counting with indexed counting under stratified permutations. Missing labels stay fixed. | Changing the requested pairs changes the multiple-testing family. Raw counts and unadjusted tail probabilities can be compared across requests. |
| Expression summaries with sample support | `summarize_expression` reports cell counts, valid measurements and missing values alongside each statistic. It stores row positions once per observed combination. | A group-only summary retains unused categories. A sample-by-group summary reports observed combinations only. |

## Donor sensitivity

Use [leave-one-unit-out diagnostics](SAMPLE_INFERENCE.md#leave-one-unit-out)
to identify the units that change an effect's size or reverse its sign.
The same columns track the original estimate, the estimate without that
unit, their difference and the reason an estimate is missing. The estimates
have different scales across analyses and should be interpreted separately.

In the [synthetic marker check](../tests/stats/test_leave_one_out.py),
three eligible donors have within-donor detection differences of 1,
-0.25 and -0.25. A fourth has no background cells. The equal-weight mean
is 1/6. Omitting the first donor changes it to -0.25, omitting either of
the next two changes it to 0.375, and omitting the fourth leaves it at 1/6.
The marker pairs stay fixed. This example measures sensitivity after
marker selection and provides no independent validation of marker discovery.

The same tests compare each abundance deletion against a fresh call on
the remaining samples and cells, retaining the declared group levels.
They compare one donor deletion for each of independent DESeq2 and paired
edgeR QL against a separate public call. These reruns test row selection
and refitting. Both calls use the same native backend. Separate tests
use stub fits to isolate design and filtering failures.

### Marker counting benchmark

With 24,000 synthetic cells, 16 donors, 12 clusters, 512 genes, 4% CSR
density and 48 marker pairs spanning 32 genes, the default
`summarize_marker_consistency` took **3,236.855 ms** at `8c4be2f` and
**29.671 ms** after indexing detections by gene and counting by sample
(about 109x on this input). Both CSV digests matched for 768 detail rows
and 48 summary rows, including column labels and indices. The digests
exclude table attributes. This measurement covers the default summary
only. It excludes marker discovery, model refits and data preparation.

Run the same [benchmark](../benchmarks/tidy_samples/markers.py) in each
tree with the pinned Python environment. The seed is 42. Each process
makes one warm-up call for the digests and times five calls, reporting
the median with garbage collection outside the timed interval.

```bash
script="$PWD/benchmarks/tidy_samples/markers.py"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
baseline=$(mktemp -d)
git archive 8c4be2f sctidy | tar -x -C "$baseline"
(cd "$baseline" && python -B "$script")
python -B "$script"
```

### Regression and packaging

On the same synthetic fixtures, all six default result tables matched
`8c4be2f` by SHA-256 of CSV with index, as did the sets of attribute
names. This covers DESeq2 and edgeR QL for independent, paired and
explicit additive designs. The explicit design uses a unit contrast on
`c0_0`. The comparison excludes attribute values.

The following focused run exited 0 with 392 tests and 109 subtests
passing, 23 R comparisons skipped and 54 warnings. Warnings included
DESeq2 local dispersion fallback, plotting and marker checks, sparse
matrix updates, count provenance and dependency deprecations.

```bash
export PATH=/home/ayh/.conda/envs/sctidy/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export SCTIDY_SKIP_R_ORACLES=1 SCTIDY_RUN_NETWORK_TESTS=0
isolated=$(mktemp -d)
export SCTIDY_VALIDATION_DIR="$isolated/no-external-data"
export SCTIDY_R_SCRIPTS_DIR="$isolated/no-r-scripts"
python -B -m pytest -q -p no:cacheprovider --tb=short -rs -n 4 --dist worksteal \
  tests/stats/test_{leave_one_out,sample_analysis,sample_differential_abundance,differential_expression,paired_differential_expression,edger_ql_port,pseudobulk_design}.py \
  tests/annotation/test_{task6_marker_annotation,marker_methods,seurat_marker_tests_niche_contract}.py \
  tests/core/test_methods_text.py \
  tests/test_{api_mutation_style,api_parameter_names,module_layers,functions_doc_sync,ci_selection,common_api_semantics,wheel_packaging}.py
python -B scripts/docstring_sync.py --check
python -B -m ruff check sctidy tests benchmarks/tidy_samples/markers.py
```

The docstring and Ruff checks exited 0. A clean source copy built with
`python -B -m pip wheel --no-index --no-build-isolation --no-deps -w ../out .`.
`python -B scripts/check_wheel.py` on the resulting CPython 3.12 Linux
wheel verified 310 Python modules in 533 files. A separate process in
the unpacked wheel directory ran both native Annoy indexes and the three
diagnostic entry points on synthetic inputs, using edgeR QL for DE.
Both the wheel check and the execution check exited 0.

## Cross-analysis donor sensitivity

The [synthetic test](../tests/stats/test_joint_sensitivity.py) constructs
one donor, `c`, whose deletion reverses a marker mean from 1/6 to -0.25
and a pathway contrast from 1.5 to -1. The same deletion removes an
outgoing cluster proportion while its source survives. The incoming
denominator disappears and the comparison is unavailable. The report
flags three distinct functions. Donor `d` appears only in the pathway
comparison, so its cross-method flag is missing. Repeated calls to one
function count once toward the number of distinct methods.

The [summary](SAMPLE_INFERENCE.md#compare-deletions-across-analyses)
does not combine effect sizes or p-values. Shared sensitivity can reflect
shared data and processing. A larger target family creates more chances
for a reversal, so inspect the comparison counts and original effects.

The focused run below exited 0 with 171 passes, 64 subtests, no skips
and 57 warnings from plotting dependencies and the count provenance
check. The nine new tests are included in these counts.

```bash
export PATH=/home/ayh/.conda/envs/sctidy/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export SCTIDY_SKIP_R_ORACLES=1 SCTIDY_RUN_NETWORK_TESTS=0
isolated=$(mktemp -d)
export SCTIDY_VALIDATION_DIR="$isolated/no-external-data"
export SCTIDY_R_SCRIPTS_DIR="$isolated/no-r-scripts"
python -B -m pytest -q -p no:cacheprovider --tb=short -rs -n 4 --dist worksteal \
  tests/stats/test_joint_sensitivity.py \
  tests/stats/test_unit_sensitivity.py \
  tests/stats/test_leave_one_out.py \
  tests/stats/test_sample_analysis.py \
  tests/test_{api_mutation_style,api_parameter_names,module_layers,functions_doc_sync,ci_selection,common_api_semantics,wheel_packaging}.py \
  tests/core/test_analysis_history.py
python -B scripts/docstring_sync.py --check
python -B -m ruff check sctidy tests
```

Docstring synchronization, Ruff and the isolated wheel build and check
described above exited 0. Outside the checkout the unpacked Linux wheel
ran all six diagnostics, then combined them for six synthetic donors
and 36 unit-by-analysis records. The audit with all six inputs survived
a strict JSON round trip.

## Donor stress tests

The [benchmark](../benchmarks/tidy_samples/sensitivity.py) checks two
separate questions. Does removing a donor give the same effect as direct
recalculation? Can a sign reversal identify a deliberately perturbed donor?
The answer to the first question does not guarantee the second.

### Fixed cases

- **Uneven cell counts.** Seven donors have a target minus background
  detection difference of 0.1 and one has a difference of -0.5. Replicating
  the latter donor's cells 1, 10 and 100 times gives pooled differences
  of 0.025, -0.253 and -0.461. The donor mean stays at 0.025. The eight
  deletion estimates are unchanged. This checks weighting with fixed
  eligibility and identical duplicated cells.
- **Rare populations.** Among 8,000 cells from eight donors, the target
  has 2, 3, 6 or 24 cells, with at most three per donor. At a minimum of
  three target and three background cells, 0, 1, 2 or 8 donors qualify.
  Respectively 8, 1, 0 or 0 deletions leave no eligible donor. An available
  mean with one remaining donor gives no estimate of between-donor spread.
- **Batch overlap.** The abundance model rejects complete condition and
  batch confounding. With six controls and two treated donors in batch X
  and four treated donors in batch Y, deleting either treated donor from
  X produces unit leverage. The other ten estimates agree with the direct
  within-X contrast on the arcsine square-root scale. A balanced design
  permits all 12 deletions.

### Matched perturbations

Each of two seeds generates 100 independent draws. Each draw contains
four control and four treated donors with 32 target and 32 background
cells per donor. Background detection probability is 0.50. The first
marker has target probability 0.42. The first pathway has a treated
shift of -0.25 on scores drawn with Gaussian noise of SD 0.35. The
extra 15 markers and 15 pathways have no systematic difference.

For each draw, use the same scores and detections for a matched control
and a perturbation. Pick one treated donor at random. Set its first
marker to detected in every target and no background cell and add 2 to
its first pathway score. Compare the first target alone with all 16
targets per method. Score comparisons use descriptive means. A joint
flag requires a reversal in both methods for the same donor. The two
reversals can concern unrelated targets. The filtered policy additionally
requires absolute changes of at least 0.05 in the marker difference and
0.25 in the pathway contrast. Both policies use the same underlying calls.

| Targets per method | Policy | Hit / 200 | Miss / 200 | Sole hit / 200 | New hit / 200 | Other flags / 1,400 | Control flags / 1,600 | Controls with any flag / 200 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | default | 113 | 87 | 113 | 113 | 12 | 3 | 3 |
| 1 | filtered | 113 | 87 | 113 | 113 | 0 | 0 | 0 |
| 16 | default | 180 | 20 | 0 | 59 | 924 | 1008 | 199 |
| 16 | filtered | 119 | 81 | 119 | 118 | 0 | 1 | 1 |

A hit includes the perturbed donor. A sole hit flags only that donor.
A new hit excludes cases where the same donor was already flagged in the
matched control. Other flags count unperturbed donors in perturbed draws.
Control flags count donor appearances across unmodified draws.

The default rule flagged the perturbed donor in 180 large-panel draws,
but never alone. In 121 of these hits it already flagged that donor in
the matched control. The illustrative thresholds yielded 119 sole hits
and missed 81 perturbations. These thresholds depend on the score scale,
number of donors and panel size. They are not package defaults or a
calibrated error control procedure. A control flag can reflect a genuine
reversal without any artificial perturbation. The table describes these
specific draws and cannot establish clinical or biological accuracy.

### Reproduce the checks

The benchmark emits JSON to stdout. All simulated full and reduced effects
were checked against direct means after explicit deletion, and the joint
flags were checked against those means. The two benchmark processes exited
0. The [CI cases](../tests/stats/test_sensitivity_stress.py) use three
draws twice to check repeatability and include all fixed cases.

The focused regression exited 0 in 28.68 seconds with 109 tests and 73
subtests passing, no failures and no skips. The 67 warnings comprised
56 plotting dependency deprecations, seven limma zero-variance adjustments,
one absent plotting feature, two scaling warnings for few groups and one
sparse matrix structure change. Ruff passed on the three Python files below.

```bash
export PATH=/home/ayh/.conda/envs/sctidy/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export SCTIDY_SKIP_R_ORACLES=1 SCTIDY_RUN_NETWORK_TESTS=0
isolated=$(mktemp -d)
export SCTIDY_VALIDATION_DIR="$isolated/no-external-data"
export SCTIDY_R_SCRIPTS_DIR="$isolated/no-r-scripts"
python -B -m benchmarks.tidy_samples.sensitivity --trials 100 --seed 42
python -B -m benchmarks.tidy_samples.sensitivity --trials 100 --seed 2026
python -B -m pytest -q -p no:cacheprovider -n 4 --dist worksteal -rs --tb=short \
  tests/stats/test_{sensitivity_stress,joint_sensitivity,unit_sensitivity,leave_one_out,sample_analysis,sample_differential_abundance,gsva_score_comparison}.py \
  tests/annotation/test_task6_marker_annotation.py \
  tests/test_ci_selection.py
python -B -m ruff check tests/ci_selection.py tests/stats/test_sensitivity_stress.py benchmarks/tidy_samples/sensitivity.py
```

### Held-out control panels

The [optional reference](SAMPLE_INFERENCE.md#compare-against-control-panels)
uses the same two analysis scales as the earlier fixed thresholds.
For seeds 137 and 859, each panel size has 199 calibration draws from
`default_rng([seed, 1])` and 100 held-out pairs from `default_rng(seed)`.
Both panel sizes use the same underlying draws within each stream. Each
reference is reused for its 100 evaluation pairs. The control and
perturbation in each pair share their original data. Neither enters
calibration. All three policies use identical evaluation draws.

The reference policy selects `reference_tail <= 0.05`. For these two
methods, the joint change is the smaller of the two largest scaled
reversals for that donor, one per method. A missing reversal contributes
zero. The benchmark verifies every calibration maximum against explicit
deletions and every held-out tail against direct counting. Both processes
exited 0. Hit and control counts use the definitions above.

| Targets per method | Policy | Hit / 200 | Miss / 200 | Sole hit / 200 | New hit / 200 | Other flags / 1,400 | Control flags / 1,600 | Controls with any flag / 200 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | default | 125 | 75 | 125 | 125 | 1 | 4 | 4 |
| 1 | filtered | 124 | 76 | 124 | 124 | 0 | 0 | 0 |
| 1 | reference | 125 | 75 | 125 | 125 | 1 | 4 | 4 |
| 16 | default | 184 | 16 | 1 | 62 | 876 | 1001 | 200 |
| 16 | filtered | 129 | 71 | 128 | 129 | 2 | 1 | 1 |
| 16 | reference | 133 | 67 | 124 | 132 | 14 | 14 | 14 |

With 16 targets per method, the reference reduced flagged control draws
from 200 to 14 and increased sole hits from 1 to 124 relative to the
default. The fixed thresholds gave 128 sole hits and one flagged control.
The reference found four more planted donors than the fixed thresholds
and flagged 12 more unperturbed donors in perturbed draws. With one
target, the reference and default gave identical counts.

The observed 14/200 control rate is 7% at the illustrative 0.05 cutoff.
The two references account for 6 and 8 flagged draws respectively. These
draws share calibration data within each seed. The observed rate need
not equal the cutoff. This exercise assumes the same data-generating
process for calibration and unperturbed evaluation. It cannot establish
performance under a different design or justify automatic donor removal.

The focused regression passed 185 tests and 73 subtests in 33.59 seconds
with no failures or skips. The 68 warnings included 56 plotting dependency
deprecations, seven limma zero-variance adjustments, one absent feature,
two scaling warnings, one sparse edit and one unknown count provenance.
The docstring check and Ruff passed. The Linux CPython 3.12 wheel passed
the contents check (533 files, 310 Python modules). A separate import
from the extracted wheel reproduced the three-method fixture's reference
maximum of 2.5, joint change of 3.5 and tail of 0.5.

Run from the checkout using the offline environment above. The build used
a temporary copy of the tracked package and build inputs.

```bash
python -B -m benchmarks.tidy_samples.sensitivity --trials 100 --controls 199 --seed 137
python -B -m benchmarks.tidy_samples.sensitivity --trials 100 --controls 199 --seed 859
python -B -m pytest -q -p no:cacheprovider -rs --tb=short -n 4 --dist worksteal \
  tests/stats/test_{sensitivity_stress,joint_sensitivity,unit_sensitivity,leave_one_out,sample_analysis,sample_differential_abundance,gsva_score_comparison}.py \
  tests/annotation/test_task6_marker_annotation.py tests/test_ci_selection.py \
  tests/test_{functions_doc_sync,api_parameter_names,api_mutation_style,common_api_semantics,module_layers}.py
python -B scripts/docstring_sync.py --check
python -B -m ruff check sctidy tests benchmarks/tidy_samples/sensitivity.py
mkdir -p "$isolated/src" "$isolated/dist"
git ls-files -z -- sctidy setup.py pyproject.toml README.md LICENSE NOTICE.md licenses | \
  tar -cf - --null -T - | tar -xf - -C "$isolated/src"
python -B -m pip wheel --no-index --no-build-isolation --no-deps -w "$isolated/dist" "$isolated/src"
python -B scripts/check_wheel.py "$isolated"/dist/sctidy-*.whl
```

### Sensitivity to the control distribution

[Five synthetic scenarios](../benchmarks/tidy_samples/panel_stability.py)
use seed 317 and three separate random streams for 199 calibration panels,
100 held-out pairs and the identities of the perturbed donors. All scenarios
use 16 targets per method, the scales above and the same 0.05 review
threshold. The benchmark checks full and reduced effects by direct
recalculation and checks every tail by counting the control maxima.

| Change from the eight-donor simulation | Planted donors flagged | Exactly correct sets / 100 | Other donor flags | Controls with any flag / 100 |
| --- | ---: | ---: | ---: | ---: |
| None | 52/100 | 47 | 8 | 9 |
| 16 donors split evenly | 18/100 | 18 | 4 | 3 |
| Duplicate the first eight targets in both methods before perturbation | 59/100 | 55 | 6 | 9 |
| Double score noise SD from 0.35 to 0.70 only during evaluation | 57/100 | 46 | 24 | 20 |
| Perturb two treated donors in each draw | 4/200 | 1 | 5 | 9 |

The denominator for exact recovery is the number of perturbed panels.
An exact recovery includes every perturbed donor and no others. Under
the two-donor change, the other perturbed donor can preserve the sign
after either deletion. A lack of reversals cannot rule out joint influence.
Higher evaluation noise increased the frequency of flagged controls even
with identical labels, support and design. These matched scenarios share
random streams and the calibration panels within each scenario are reused.
They illustrate specific failure modes, without estimating population accuracy.

```bash
for scenario in baseline more_units correlated noise_shift two_units
do
  python -B -m benchmarks.tidy_samples.panel_stability "$scenario"
done
```

### Bounded working memory

[Workspace checks](../benchmarks/tidy_samples/workspaces.py) compare
`a337006` with the blockwise implementation on Linux. Each row uses
fresh Python processes, seed 42, one BLAS thread and synthetic data.
Peak RSS includes imports, inputs and outputs. These are single runs
on a shared host. Timing is illustrative and includes only the call.

| Case | Previous peak MiB | Current peak MiB | Previous seconds | Current seconds |
| --- | ---: | ---: | ---: | ---: |
| Exact 15-neighbor index, 4,096 points in 12 dimensions | 478.86 | 286.80 | 1.1387 | 0.2795 |
| Project 100,000 cells onto five components | 566.24 | 296.22 | 0.4395 | 0.3491 |
| Project 1,000,000 cells onto five components | 3328.56 | 439.28 | 2.4331 | 1.4077 |

The neighbor indices and the two projected arrays each had identical
SHA-256 digests across revisions. The index retained 491,520 bytes instead
of 134,217,728. Four rows, including tied neighbors, were also checked
against a full stable sort. The projection fixture has one nonzero entry
per row over 128 features and an identity reference. All projected rows
were checked against the analytical result. Peak memory depends on input
density and dimensions. Exact neighbor search still needs quadratic time.

The independent `million markers --leave-one-out` checks used 257.90 MiB
at 100,000 cells and 508.79 MiB at 1,000,000 cells. Both passed the direct
count checks described below.

```bash
base=$(mktemp -d)
git archive a337006 sctidy | tar -xf - -C "$base"
script="$PWD/benchmarks/tidy_samples/workspaces.py"
for checkout in "$base" "$PWD"
do
  (cd "$checkout" && python -B "$script" neighbors --cells 4096)
  (cd "$checkout" && python -B "$script" projection --cells 100000)
  (cd "$checkout" && python -B "$script" projection --cells 1000000)
done
python -B -m benchmarks.tidy_samples.million markers --leave-one-out --cells 100000
python -B -m benchmarks.tidy_samples.million markers --leave-one-out --cells 1000000
```

## Million-cell checks and diagnostic records

The [Linux benchmark](../benchmarks/tidy_samples/million.py) uses seed
42, one million synthetic cells, 40 donors, 16 coarse groups and 64 fine
groups. Marker input has 1,024 features and eight stored values per cell
in a float32 CSR matrix. It tests 16 marker pairs. The other two tasks
use metadata, with a fixed two-dimensional embedding for the transitions.
They do not read a dense expression matrix.

| Task | Median seconds | Maximum process peak RSS (MiB) |
| --- | ---: | ---: |
| Sample composition | 0.3674 | 375.46 |
| Marker consistency | 0.5128 | 508.95 |
| Cluster transitions with sample support | 0.6869 | 428.95 |
| Marker consistency with unit deletion | 0.5217 | 508.76 |
| Cluster transitions with unit deletion | 0.6891 | 429.58 |

Each row uses three sequential fresh processes. Elapsed time covers the
public call. Linux peak RSS is read immediately after the call and includes
imports and input creation. These figures apply to these workloads on
this host. They exclude file loading, clustering, marker discovery and
model fitting. All fifteen runs passed independent checks against counts
in the generating arrays. For each task the SHA-256 digest of the original
tables, including indices and column names in CSV form, matched the
`a4251b4` baseline. The optional tables were checked against direct
subtraction of unit counts for both edge directions and explicit deletion
of each eligible unit for marker means.

```bash
export PATH=/home/ayh/.conda/envs/sctidy/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
for args in composition markers transitions "markers --leave-one-out" "transitions --leave-one-out"
do
    for run in 1 2 3
    do
        python -B benchmarks/tidy_samples/million.py $args
    done
done
```

The [cross-module tests](../tests/stats/test_unit_sensitivity.py) compare
score differences with independent calls on reduced score matrices and
spatial coefficients with calls after removing all patient slices. They
also check empty cluster denominators and missing paired scores.
[Diagnostic records](SAMPLE_INFERENCE.md#export-a-diagnostic-record)
capture the source, unit definition, settings, support, exclusions and
interpretation limits for six analyses. A fixed score or annotation can
itself depend on the original cohort. These checks do not remove that
dependence.

The following focused suites exited 0. The first passed 467 tests and 131
subtests with 23 R comparisons skipped and 75 warnings. The second passed
29 tests with 15 warnings. Warnings included dependency deprecations, plot
and count provenance checks, sparse edits, zero variance adjustment, a
DESeq2 local dispersion fit and a pandas assignment warning.

```bash
export SCTIDY_SKIP_R_ORACLES=1 SCTIDY_RUN_NETWORK_TESTS=0
isolated=$(mktemp -d)
export SCTIDY_VALIDATION_DIR="$isolated/no-external-data"
export SCTIDY_R_SCRIPTS_DIR="$isolated/no-r-scripts"
python -B -m pytest -q -p no:cacheprovider --tb=short -rs -n 4 --dist worksteal \
  tests/stats/test_{leave_one_out,sample_analysis,sample_differential_abundance,differential_expression,paired_differential_expression,edger_ql_port,pseudobulk_design}.py \
  tests/annotation/test_{task6_marker_annotation,marker_methods,seurat_marker_tests_niche_contract}.py \
  tests/core/test_methods_text.py \
  tests/test_{api_mutation_style,api_parameter_names,module_layers,functions_doc_sync,ci_selection,common_api_semantics,wheel_packaging}.py \
  tests/stats/test_unit_sensitivity.py \
  tests/stats/test_gsva_score_comparison.py \
  tests/spatial/test_spatial_neighborhood_statistics.py \
  tests/clustering/test_sc_cluster_visualization.py
python -B -m pytest -q -p no:cacheprovider -rs --tb=short \
  tests/core/test_analysis_history.py tests/core/test_sc_tidy_object.py
python -B scripts/docstring_sync.py --check
python -B -m ruff check sctidy tests benchmarks/tidy_samples/million.py
```

The last two checks and the isolated wheel build and check described
above exited 0. A process outside the checkout loaded the unpacked wheel
(310 Python modules, 533 files), exercised both Annoy extensions, ran
all six diagnostic calls and round-tripped all six records through strict
JSON. No study data or network calls were needed.

## Sample workflows

Run [the benchmark](../benchmarks/tidy_samples/run.py) from the root of the
checkout being measured with the pinned Python 3.12 environment. Use the
same absolute script path for both trees. The script imports the package
from the working directory. It calls each public function once to obtain a
checksum, then reports the median of five timed calls. Input preparation and
garbage collection are outside the timed interval.

```bash
script="$PWD/benchmarks/tidy_samples/run.py"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -B "$script"
baseline=$(mktemp -d)
git archive 37f8ed6 sctidy | tar -x -C "$baseline"
(cd "$baseline" && python -B "$script")
```

| Public call | Baseline ms | Refactored ms | Ratio |
| --- | ---: | ---: | ---: |
| `count` with within-sample proportions | 88.326 | 11.647 | 7.58x |
| `pivot_wider` | 140.334 | 15.029 | 9.34x |
| `join` on sample and group | 126.709 | 43.053 | 2.94x |
| `aggregate_pseudobulk` | 81.165 | 69.301 | 1.17x |
| `run_sample_differential_abundance` | 148.215 | 80.974 | 1.83x |
| `fetch_data` | 52.639 | 14.944 | 3.52x |

Seed 42, 96,000 cells, 40 samples, 80 groups and 2,048 features.
The CSR input uses 20 sampled entries per row before duplicate summation.
Reshaping uses 12,000 IDs with eight labels each. The left join attaches
one ID per distinct sample and group pair. Extraction uses a separate
2,048 by 256 dense int32 input. The SHA-256 digests agreed across both trees
for all six cases. The digest covers table values, indices and column labels,
plus sorted CSR arrays and the support table for pseudobulk. It excludes
timestamps, table attributes and history text. Contract tests cover metadata.

In an additional traced call, peak allocations during pseudobulk aggregation
fell from 46.57 MiB to 23.19 MiB. This measures allocations visible to
`tracemalloc` after input construction. Process RSS, untracked native
allocations and end-to-end workflow memory were outside the measurement.
Runtime depends on hardware, sparsity and group cardinality.

## Maintenance and API migration

Remove `format='pandas'` from `fetch_data`, `summarize_composition` and
`sctidy_object.summarize_composition`. Each has one table representation.
Plotting remains available on composition results. Source selection, sample
identity and denominator policy remain explicit.

Observed groups, reshaping and composite joins share a stable integer sort.
Proportions use contiguous parent groups before any display sorting.
Pseudobulk uses the same cell-to-support mapping as composition
and reads validated int64 CSR buffers without copying them. The result owns
its counts. Abundance regression aligns the table to the retained samples
once for all groups. The statistical backend is unchanged.

## Sample workflow regression at `8c8b2a7`

Use the project Python environment and point both `SCTIDY_RSCRIPT` and
`SCTIDY_R_LIBS` to the same reference environment. The following commands
use Bash and the single-thread settings above.

```bash
python -B -m pytest -q --tb=short -rs \
  tests/core/test_{tidy_verbs,verbs_*,single_cell,methods_text,analysis_history,native_adata,object_chaining,function_params}.py \
  tests/stats/test_{sample_analysis,sample_differential_abundance,pseudobulk_design}.py \
  tests/test_{functions_doc_sync,common_api_semantics,api_parameter_names,wheel_packaging,end_to_end}.py \
  -k 'not test_real_direct_backend'
python -B -m pytest -q tests/stats/test_pseudobulk_design.py::test_real_direct_backend
```

The scoped run gave 558 passes, two skips, five deselections and 23 warnings.
The missing dplyr exports were
`replace_values` and `recode_values`. All five separately attempted DESeq2
comparisons stopped at the reference version check (installed 1.46.0,
required 1.54.0). No claim of DESeq2 agreement follows from this run.

## Grouped workflows

The second comparison uses revision `8c8b2a7` as its baseline. Run
[`grouped.py`](../benchmarks/tidy_samples/grouped.py) with the same Python
environment and thread limits in both checkouts. Both need the same built
Scrublet Annoy extension, which a source-only Git archive omits.

```bash
script="$PWD/benchmarks/tidy_samples/grouped.py"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
baseline=$(mktemp -d)
git archive 8c8b2a7 sctidy | tar -x -C "$baseline"
annoy=sctidy/_vendor/scrublet/_annoy
cp "$annoy"/*.so "$baseline/$annoy/"
python -B "$script"
(cd "$baseline" && python -B "$script")
```

| Public call | Baseline ms | Refactored ms | Ratio |
| --- | ---: | ---: | ---: |
| `downsample_cells` | 153.454 | 16.897 | 9.08x |
| `run_scrublet` eligibility only | 68.615 | 47.555 | 1.44x |
| `spatial_neighborhood_enrichment` | 275.542 | 35.384 | 7.79x |
| `summarize_expression` | 164.684 | 37.599 | 4.38x |

For each of the four calls the digest matched across the two trees. Timings
are medians of five calls using seed 42. The synthetic input has 12,000
observations and one constant feature. Sampling selects 2,400 cells across
120 libraries. Every library has 100 cells and the eligibility threshold is
101, so no doublet scoring ran in this timing. The checksums for these two
calls cover the returned observation tables, including their ordered IDs.

The spatial case has two separate graphs, 20 labels, eight strata and 25
permutations per library. It evaluates all 210 unordered pairs. The
[spatial tests](../tests/spatial/test_spatial_neighborhood_statistics.py)
also check sparse requests and omitted labels against direct counts. The
expression case groups by label and library. Replacing repeated masks with
row positions reduced peak traced allocations from 30.58 to 1.89 MiB for
this input. Both checksums cover the returned tables.

## Package coverage

Static inspection covered 309 tracked Python files under `sctidy/`. The
[synthetic CI selection](../tests/ci_selection.py) spans all public package
directories. Test location identifies the suite, not line coverage.

| Area | Change or review scope |
| --- | --- |
| `_utils`, `core`, `io` | Shared stable row indexing and duplicate-name diagnostics |
| `qc`, `integration`, `trajectory`, `pp` | Reuse positions for libraries, batches, partitions and expression bins |
| `spatial` | Conditional permutation counts and library indexing |
| `plotting`, `regulon` | Row positions for observed groups with caller-specific rules for empty groups |
| `annotation`, `communication` | Reuse feature and label membership lookups |
| `workflows` | Compare mixed sparse and dense inputs in row blocks |
| `stats` | Sample and group support, pseudobulk and differential abundance in the first comparison |
| `clustering` | Adjacent partition summaries, optional sample support and clustree overlay preparation (third comparison below) |
| `fastq`, `_kernels`, `_r`, `_vendor` | Source inspection and applicable synthetic checks. No backend edits or timing claims |

These are workload-specific comparisons. They do not measure overall
package speed, real-data accuracy or external vendor execution.

## Offline regression after the grouped workflow changes

Run in Bash with the scTidy Python 3.12 environment, the in-place Annoy
extension and pytest-xdist 3.8.0. The temporary paths keep local reference
data and external R scripts out of these checks.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export SCTIDY_SKIP_R_ORACLES=1 SCTIDY_RUN_NETWORK_TESTS=0
isolated=$(mktemp -d)
export SCTIDY_VALIDATION_DIR="$isolated/no-external-data"
export SCTIDY_R_SCRIPTS_DIR="$isolated/no-r-scripts"
python -B -m pytest -q -n 4 --dist worksteal --tb=short -p no:cacheprovider \
  $(python -B tests/ci_selection.py)
python -B -m pytest -q -p no:cacheprovider --tb=short -rs \
  tests/integration/test_internal_harmony.py tests/stats/test_preranked_gsea.py \
  tests/test_ci_selection.py tests/test_wheel_packaging.py
slow=$(python -B -c 'from tests.ci_selection import CI_EXCLUDED, SLOW
print(" ".join(f for f, reason in CI_EXCLUDED.items() if reason == SLOW))')
python -B -m pytest -q -n 8 --dist worksteal --tb=short -p no:cacheprovider $slow
```

The 267-file CI selection passed with 5,661 tests, 1,557 subtests, 182 skips
and 719 warnings in 196.50 seconds. The skips involved R, external references
or online checks. The selection excludes 67 slower files, 53 R-only files,
two optional backend files and one network file.

The second command exercises both optional backend files (harmonypy 0.0.10
and gseapy 1.3.2) and repeats two CI checks for test selection and packaging.
It passed with 22 tests, six subtests and 15 warnings. Counts from overlapping
runs are reported separately.

The 67 slower files passed with 2,412 tests, 156 subtests, 129 skips and
495 warnings in 392.68 seconds. Of the skips, 126 concerned R or reference
outputs and three concerned cases outside the tested method's scope.
All three commands exited with status 0. Together they selected 336 of the
390 test files. The 53 R-only files and the network file were outside these
runs.

The final checkout reproduced all ten baseline digests. The locally built
Linux CPython 3.12 wheel passed `scripts/check_wheel.py` with 309 Python
modules. Imports of scTidy, the object wrapper, QC and the Scrublet Annoy
extension succeeded from the unpacked wheel outside the checkout.

## Cluster splits and merges

[Sample support](CLUSTREE_OVERLAY.md#sample-support-for-splits-and-merges)
distinguishes branches with equal cell counts and different donor composition.
Pass `sample_column="donor"` to `summarize_cluster_transitions`. The node and
edge tables report distinct contributing IDs, the largest fraction of cells
from one ID and the leading ID when unique. The edge denominator is the
intersection size. The existing incoming and outgoing proportions still
use destination and source sizes. These are descriptive checks and do not
establish replication, stability or lineage.

Both APIs now count observed intersections of adjacent partitions using
integer codes. The overlay no longer retains a cell mask per cluster or
scans every cell for every possible edge. Its destination-first order and
the summary's source-first order are separately [tested](../tests/clustering/test_sc_cluster_visualization.py).

The [benchmark](../benchmarks/tidy_samples/clusters.py) uses 24,000 synthetic
cells, seed 42, a fixed embedding and four nested partitions with 16, 32,
64 and 128 observed clusters. Timings cover the default table calculations
only. They exclude clustering, plotting and the optional sample summaries.
The baseline is `19641f3`. Both output digests matched for the nodes and
edges and, for the overlay, the cell and resolution tables.

| Call | Baseline ms | New ms | Ratio | Peak traced MiB, before and after |
| --- | ---: | ---: | ---: | ---: |
| `summarize_cluster_transitions` | 122.652 | 17.990 | 6.82x | 2.23 to 1.52 |
| `prepare_clustree_overlay` | 318.388 | 26.328 | 12.09x | 8.45 to 3.48 |

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
script="$PWD/benchmarks/tidy_samples/clusters.py"
baseline=$(mktemp -d)
git archive 19641f3 sctidy | tar -x -C "$baseline"
(cd "$baseline" && python -B "$script")
python -B "$script"
```

With the local R 4.4.3, Seurat 5.4.0 and clustree 0.5.1, the following
focused run exited 0 with 213 passes, 84 subtests and 134 warnings.
It includes 27 tests in the clustree reference file. Its R comparisons
cover plot data and specifications. Independent hand counts cover the new
sample columns. Set `SCTIDY_RSCRIPT`, `SCTIDY_R_LIBS` and
`SCTIDY_R_SCRIPTS_DIR` as described in [validation](VALIDATION.md).

```bash
SCTIDY_SKIP_R_ORACLES=0 SCTIDY_RUN_NETWORK_TESTS=0 python -B -m pytest \
  -q -n 4 --dist loadfile -p no:cacheprovider --tb=short tests/clustering \
  tests/test_{functions_doc_sync,api_parameter_names,wheel_packaging,sc_native_missing_plots,common_api_semantics,ci_selection}.py
```

### Separate R compatibility check

The remaining 52 R-only files were exercised with the designated local
R 4.4.3 environment. The reference versions in [VALIDATION.md](VALIDATION.md)
use R 4.6.2. The initial command exited 1 after 773 passes, 136 skips,
60 failures, 156 setup errors and 216 warnings. No tolerances were changed.

```bash
export SCTIDY_SKIP_R_ORACLES=0 SCTIDY_RUN_R_ORACLES=0 SCTIDY_RUN_NETWORK_TESTS=0
files=$(python -B -c 'from tests.ci_selection import CI_EXCLUDED, R_ONLY
print(" ".join(f for f, reason in CI_EXCLUDED.items()
               if reason == R_ONLY and "clustree_overlay" not in f))')
python -B -m pytest -q -n 6 --dist loadfile -p no:cacheprovider --tb=short $files
python -B -m pytest -q --tb=short -p no:cacheprovider tests/_r/test_kernel_pls_r_oracle.py
```

- Version or provenance checks accounted for 30 failures and 136 setup
  errors. Examples include Seurat 5.4.0 vs 6.0.1 and edgeR 4.4.2 vs 5.0.0.
- SingleR 2.8.0 rejected the marker configuration during setup for 14 tests.
- Six setup errors affected the missing R package `pls`. After installing
  `pls` 2.9-0 alone, the second command passed all six tests without warnings.
  The 52-file run was not repeated after installation.
- The other 30 failures cover limma counts and volcano plots (3), violin
  statistics (3), GSEA panel positions (12), QC (3), spatial panels (7)
  and character ordering (2). Running these same cases in a separate source
  archive of `19641f3` gave 30 failures and 146 warnings, with identical
  failure messages for all 30 cases. This reproduces the differences before
  the clustering changes. Their cause remains open.

The online KEGG test requires clusterProfiler 4.22.0. The local version was
4.14.6 and the network test stayed disabled.
