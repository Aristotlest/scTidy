# scTidy capability and performance record

This is an engineering record for the pre-release sample workflows. All new
measurements use synthetic inputs. The comparison is against scTidy revision
`37f8ed6`. It does not establish superiority over another toolkit.

## What can be checked

| Capability | Check | Limit |
| --- | --- | --- |
| Tidy operations on native metadata | [Grouping](../tests/core/test_verbs_semantics.py) and [reshaping](../tests/core/test_verbs_reshape.py) preserve categorical order, missing keys, first-observed identifiers and duplicate detection. | Expanded categories deliberately have a separate execution path. |
| Joint metadata, expression and embedding extraction | [Single-cell tests](../tests/core/test_single_cell.py) check column names, collisions, nested object isolation and the dense value limit. | Expression export is a bounded dense table. |
| One sample-by-group definition for composition and pseudobulk | [Sample tests](../tests/stats/test_sample_analysis.py) distinguish an empty denominator, a measured zero and an excluded profile. Selecting groups leaves denominators unchanged. The full support table survives an h5ad round trip. | A sample label alone establishes no independent biological replication. |
| Sample-level inference | [Abundance tests](../tests/stats/test_sample_differential_abundance.py) compare the regression to statsmodels, including pairs, covariates, exclusions and the declared testing family. | The fitted model uses an arcsine square-root transform and HC3 uncertainty. This is a specific model with design assumptions. |
| Auditable analysis history | [History tests](../tests/core/test_methods_text.py) distinguish count aggregation, design construction, composition and abundance regression. They check effective settings such as the denominator and minimum cell count. | Table-only calls can appear in the session log. The object history alone cannot reconstruct every external edit. |

## Reproduction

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

## Regression scope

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

## Package coverage

Static inspection covered 309 tracked Python files under `sctidy/` at the
baseline revision. The six measured public calls cover `core` and `stats`.
In other modules, candidate loops include row selection in
[`qc/doublets.py`](../sctidy/qc/doublets.py),
[`spatial/neighborhood_statistics.py`](../sctidy/spatial/neighborhood_statistics.py),
[`integration/fastmnn.py`](../sctidy/integration/fastmnn.py) and
[`trajectory/monocle3_trajectory.py`](../sctidy/trajectory/monocle3_trajectory.py).
These locations need workload-specific profiling before drawing conclusions
about their cost. No package-wide speedup has been measured.
