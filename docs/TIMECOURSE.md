# Fuzzy c-means for ordered time-course data

```python
from sctidy.stats.timecourse_analysis import run_mfuzz
result = run_mfuzz(expression, n_clusters=3, m=None, random_seed=123,
                   min_membership=0.6, max_memory_bytes=512 * 1024 ** 2)
```

`expression` is a standalone pandas DataFrame with genes as rows and ordered timepoints as columns. Each timepoint is one column. The input column order is used exactly as given: columns are not sorted by name and not weighted by time interval. IDs must be non-empty, non-missing and unique; MultiIndex is not accepted. Biological replicates must be aggregated upstream, explicitly and according to the design, keeping sample support. This function does not treat replicate samples as new timepoints, and it does not provide DE, paired modeling or causal inference.

Zeros and negative values are valid observations. NA/inf, bool, complex and non-numeric columns are rejected; nothing is imputed and missing values are not turned into zero. Rows whose sample SD (ddof=1) is not greater than `min_std` are explicitly excluded; `min_std=0` (the default) excludes only constant rows (including all-zero rows). Kept rows are standardized as `(x - mean(x))/sd(x, ddof=1)`. At least two timepoints are required, and `2 <= n_clusters < number of kept genes`.

## Method and differences from the reference

Uses the established `skfuzzy.cluster.cmeans` from `scikit-fuzzy==0.5.0`. It is not k-means and not a custom optimizer. It does not scan for or select a best C. `m=None` uses the Schwämmle–Jensen formula from the supplied R reference (N is the number of genes after exclusion, D is the number of timepoints):

```text
m = 1 + (1418/N + 22.05) * D^(-2)
      + (12.33/N + 0.243) * D^(-0.0406 * log(N) - 0.1134)
```

m must be finite and > 1. Floating-point overflow/underflow (including underflow of the backend membership power) raises an error; m is never silently clipped or replaced. The standard FPC is `sum(u**2)/N`, with range `[1/C, 1]`; **the R code at :288–297 uses `mean(max(u))/(C-1)`, which is not the standard FPC, and this is not carried over**. The implementation keeps the expression and the full soft membership of all kept genes, not just the core genes. Value-by-value or label agreement with R/e1071 is not guaranteed. Cluster labels are 1-based IDs in backend order and carry no identity guarantee across seeds.

## One named dict

| key | contents |
|---|---|
| `expression` | float64 table of all kept genes on the original scale, genes × ordered timepoints |
| `standardized` | table on the same axes, standardized by sample SD |
| `membership` | full soft membership, genes × C, columns are 1-based clusters |
| `clusters` | per gene `cluster/membership/is_core` |
| `centers` | centers in the standardized space, C × ordered timepoints |
| `core_genes` | `cluster/membership` table of genes whose argmax cluster membership is **strictly >** min_membership |
| `cluster_summary` | per cluster `cluster/n_genes/n_core_genes` |
| `excluded_features` | excluded feature IDs and `reason` (`constant` or `sd <= min_std`) |
| `parameters` | `cluster_count/min_std/min_membership/fuzzifier/random_seed` |
| `diagnostics` | m and its source, standard FPC, seed, iterations, converged, objective history, backend version, axes and resource estimate |

Ties in argmax always take the first backend cluster. The threshold must be finite in `[0,1]`; there is no automatic gene filtering. Membership must be finite, in `[0,1]`, and sum to 1 for each gene; otherwise an error is raised.

## Resources, reproducibility and convergence limits

`random_seed` is an integer in `[0, 2**32-1]`. It is passed to the backend, and the same seed reproduces the same input. The backend uses the NumPy global RNG; its state before the call is restored on both success and error. Python `random` is not used. Concurrent threads must not consume the NumPy global RNG at the same time. This function does not modify the input, does not create temporary files, and does not automatically save, plot or write back to AnnData; `inplace` does not apply.

`max_memory_bytes=512 * 1024 ** 2` is in bytes and can be overridden. Before dense conversion/copying, it estimates from the unfiltered size the float64 arrays, the FCM distance/membership workspace, the outputs and the objective history: `8*(12*N*D + 24*N*C + 6*C*D + 4*maxiter + 12*N)` bytes. This is a reasonable conservative array estimate, not a hard RSS limit. It does not include pandas labels, the interpreter or dependency overhead, and it does not promise to prevent OOM.

`error=1e-5` and `max_iter=1000` (backend `maxiter`) are passed through unchanged. The backend does not return the final stopping difference. When `iterations == max_iter`, it conservatively sets `converged=False` and `convergence_status='iteration_limit_unverified'` and emits a RuntimeWarning (even if the last iteration happens to meet the tolerance, success is not certified). Other native numerical problems raise errors directly; no fake success is returned.

Synthetic linear example: `notebooks/timecourse_validation.ipynb`. This validates the software and numerical contract, not real biological results.
