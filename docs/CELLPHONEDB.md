# CellPhoneDB standalone statistical interface

```python
from sctidy.communication.cellphonedb import run_cellphonedb_statistical
result = run_cellphonedb_statistical(
    adata, source="X", groupby="cell_type", species="human",
    counts_data="hgnc_symbol", database_zip="/absolute/local/cellphonedb.zip",
    n_permutations=1000, threshold=0.1, p_value_cutoff=0.05, n_jobs=1, random_seed=42,
    max_memory_bytes=None,
)
result["means"]
result["provenance"]
```

Returns one named dict; it is not forced into a single table. It is not connected to the facade/pipeline yet; the public signature and internal imports have been registered incrementally in the API manifest.
The statistical method is a direct port of CellPhoneDB 5.0.1 `cpdb_statistical_analysis_method` and its helpers
(`sctidy/communication/_cellphonedb_native.py`, MIT; source and modifications are described in `NOTICE.md` and `licenses/cellphonedb/`).
At runtime `cellphonedb` is no longer imported, and geosketch, fbpca, ktplotspy, pyCirclize, biopython and numpy-groupies are not needed.
Not ported: subsampling (geosketch), score_interactions, active TF/CellSign analysis, writing result files. The parameter validation, TSV fidelity checks and dense-memory lower-bound estimate
follow the original Python processing script `cellphonedb_process.py`.
No normalization/log1p/sampling, ID case conversion, Ensembl version stripping or ortholog mapping is done.
CellPhoneDB is not CellChat; the order of a group pair is not a pathway or causal direction.

## Input and scale

- Accepts in-memory AnnData or sctidy_object. source is required: `X`, `layer:<key>` or `raw`.
- Reuses the `adata.uns['sctidy']['sources'][source]['kind']` registry interface and requires
  `log1p_normalized` (the value used by the existing object tests). The caller registers it only when the data really is non-negative log1p
  normalized expression; registration is a declaration, not proof by numerical validation.
  `normalized`, `log_normalized`, `counts` or an unknown registration are never guessed to be equivalent.
- raw uses its own var axis; non-raw sources use the main var axis. Barcodes and gene IDs must be unique, non-empty literal strings.
  groupby must be a string column or string categorical column with no missing or empty values; numbers are not converted to strings automatically. Requiring at least two groups is a limit of the adapter's scope.
- The first batch supports only human; mouse is rejected explicitly. `counts_data` is required and must be `ensembl/gene_name/hgnc_symbol`.
  It is matched exactly against the local database gene_table; zero matches raise an error, and the match status of all input genes is returned in `gene_coverage`.
- Barcodes/groups that contain `|`, tab, newline, or look purely numeric (such as `001`), or that pandas default TSV inference cannot keep faithfully
  (such as `NA`), are rejected explicitly. A reversible mapping covering all native results is not yet implemented, so labels are never changed silently.
  `id_mapping` is therefore an identity mapping as given; gene IDs do not pass through the metadata TSV.
- Empty axes, all-zero, non-finite, negative, bool/complex expression, and backed/lazy matrices are rejected.

## Parameters, memory and files

`random_seed=42, n_jobs=1` are the defaults. This version supports only `n_jobs=1`; other values (including bool) raise ValueError
(see the Threading section of [DESIGN.md](DESIGN.md)). Integer parameters reject bool. The single-thread path of CPDB 5.0.1 `shuffled_analysis` uses
`round(iterations/100, 0)` as the progress step, so fewer than 51 iterations always fail. To stay consistent with the upstream contract, the entry point keeps rejecting them explicitly
and does not change iterations silently. The notebook smoke test uses 60 iterations; this is a compatibility test and is not enough to infer significance reliably.
The permutation RNG matches upstream: after `np.random.seed(debug_seed)`, each iteration runs a global
`np.random.shuffle` on a copy of `cell_type.values`. The port keeps the joblib chunked path internally (the parent process snapshots the global RNG state per chunk, and workers
reproduce the same sequence with `RandomState.set_state`, giving results bit-identical to single-thread), but the public entry point of this version allows only `n_jobs=1`,
so that path is not enabled through the public API; parallelism is planned for a later version. Group means use a numba kernel with sequential float32 accumulation,
giving the same results as single-thread numpy-groupies (`NUMBA_NUM_THREADS=1`). Native CPDB converts the labels to a pandas
Categorical, shuffles them with NumPy and issues a warning that "Categorical shuffle is not guaranteed to be correct"; the port keeps this behaviour and warning.
`shuffle_meta` (ported from `cpdb_statistical_analysis_helper.shuffle_meta`) copies the metadata
and then runs `np.random.shuffle` on `cell_type.values`. For group sizes `(12,12)`, `(1,3,8)`,
`(2,5,9,1)`, with seeds `0,1,2,7,42,123,2026,2**32-1` respectively,
48 independent calls were made on categorical input with unused categories and on an object control. In every call the label multiset/group counts were kept,
the original input was unchanged and the label order changed; for the same seed the categorical and object outputs were identical.
These small-sample regressions did not reproduce label corruption. They do not prove uniformity of the full permutation distribution and cannot be extrapolated to other dependency versions.
Neither the warning itself nor seed reproducibility is taken on its own as evidence of statistical correctness.
The ported backend is called with `debug_seed=random_seed`; subsampling, score_interactions and debug output are outside the port's scope. A finally block restores the NumPy global RNG; synchronous calls give no
isolation guarantee against concurrent threads modifying the global RNG.

Sparse input stays sparse up to the backend boundary; the ported backend densifies it with upstream `to_df().T`.
`max_memory_bytes=None` applies no limit. The unit is **bytes**, as in every other `max_memory_bytes`
parameter. When a positive integer is given, after shape/dtype are known and before the
`np.isfinite`/sign scan of the expression matrix and the backend densification, the function compares
`cells × genes × max(input dtype bytes, 4)`; a value equal to the budget is allowed to continue.
`provenance.estimated_dense_bytes` uses bytes like `max_memory_bytes`, and `memory_unit` states this explicitly.
This is a lower bound for a single matrix, not peak RSS or a hard limit; the backend and isolation copies may need more memory.
The isolated AnnData passes only the selected gene axis and does not deep-copy unrelated var columns; the backend reads counts only through `to_df().T`.

The database must be an explicit local read-only ZIP; there is no lookup, download, rebuild or overwrite. Validation uses the local v5.0.0 `cellphonedb.zip`, SHA256
`b726745421b6c8f091f9b464e1d20fc676908d18a6669a969eb08877f6dff07f`.
The directory name does not prove the release source of the database. The database source and license have not been verified, and this does not authorize redistribution.
The CellPhoneDB 5.0.1 code is MIT, and its original LICENSE text is stored in `licenses/cellphonedb/LICENSE`. The license of the database ZIP is separate from the code license and must still be verified by the user.

The ported backend computes entirely in memory and creates no temporary directory or result file. output_dir is not accepted, and final results are not saved automatically. The original AnnData, obs/var/uns and the selected matrix are not modified.

## Return value and scientific limits

All keys actually returned by the backend (including keys added in the future) are kept as they are, and DataFrames are not truncated.
Common keys: `means`, `pvalues`, `significant_means`, `deconvoluted`, `deconvoluted_percents`,
`CellSign_active_interactions`, `CellSign_active_interactions_deconvoluted`.
**In CPDB 5.0.1, when no active TF is given, the two empty CellSign results are actually the `pd.DataFrame` class object,
not an empty DataFrame instance. The port keeps this behaviour (checked by the oracle test) and does not invent empty tables.** Check `isinstance(value, pd.DataFrame)` before use.
Four supporting tables are also returned: `provenance`, `group_sizes`, `id_mapping` and `gene_coverage`; a name clash with a native key raises an error.
For a long significance table and bar plot, see the helpers below; the full native tables are still returned as they are.

pvalues are the native uncorrected permutation p values, not FDR. The statistical unit is the permutation of cell labels, not independent biological replicates.
The synthetic smoke test and the oracle can only support that the ported statistics match upstream and that the adapter contract holds. They cannot validate real biological conclusions, database completeness or the CellSign analysis.

## Validation

Use only the main environment:

```bash
python -m pytest tests/communication/test_sc_cellphonedb.py tests/communication/test_cellphonedb_native_oracle.py -q
```

`tests/communication/test_cellphonedb_native_oracle.py` runs the installed CellPhoneDB 5.0.1 in a subprocess
(`NUMBA_NUM_THREADS=1`, `threads=1`, used only as a test oracle) and compares it with the port on the same synthetic input:
45 interactions from the real v5.0.0 database (≥10 involve complexes, one of which is missing a subunit), one all-zero gene and two decoy genes.
Two cases, `symbols_4groups` (hgnc_symbol, 120 permutations) and `ensembl_3groups` (ensembl, 77 permutations,
threshold 0.25, pvalue 0.2); the port runs with n_jobs=1 (n_jobs=2 is asserted to raise ValueError). `means`, `pvalues`, `significant_means`,
`deconvoluted` and `deconvoluted_percents` are exactly equal with `check_exact=True` (maximum absolute difference 0),
and both CellSign keys are the `pd.DataFrame` class object. The test is skipped when cellphonedb is not installed or there is no database ZIP
(it can be given with `SCTIDY_CELLPHONEDB_ZIP`).

`notebooks/cellphonedb_validation.ipynb` builds synthetic data linearly, picks direct secreted ligand/receptor edges from the real database,
uses 12 cells per group, runs 60 permutations and repeats the seed. No remote research data or official fixtures are used.
The saved outputs come from a local run with the CellPhoneDB v5.0.0 database (`SCTIDY_CELLPHONEDB_ZIP`);
to rerun it, set that variable to your copy of `cellphonedb.zip`.
The stubs in the unit tests are used only for boundary/error injection and do not replace validation of the native implementation.

## Tidying and plotting significant interactions (py_scripts port)

```python
from sctidy.communication.cellphonedb import tidy_cellphonedb_interactions, plot_cellphonedb_interactions
long = tidy_cellphonedb_interactions(result["significant_means"], separator="|")
plot = plot_cellphonedb_interactions(long, top_n=20)
```

`tidy_cellphonedb_interactions` ports `tidy_significant_interactions`. Columns `cell_a|cell_b` that contain the separator are melted into `cell_pair`/`means`; the other columns are kept in front in their original order. `interacting_pair` is restored as a column only when it is in the index. `means` goes through `pd.to_numeric(errors='coerce')`; non-numeric values, NaN (not significant) and 0 are dropped. Rows are in melt order (cell pair first) and the index is reset. If the input already has `cell_pair`/`means` columns, an explicit error is raised (the old function would produce duplicate columns or a pandas error). A new DataFrame is returned and the input is not changed.

`plot_cellphonedb_interactions` ports `plot_cpdb_interactions`. For each interacting_pair it takes the maximum significant mean across cell pairs, applies pandas `nlargest(top_n)` and draws a horizontal bar plot (largest at the top). It returns a plotnine `ggplot` that accepts `+ theme(...)` (the old function returned `(figure, ax)`). When an existing Matplotlib `ax` is passed in, the same bars are drawn on it and that `Axes` is returned. It displays once by default and accepts show=False and save="pairs.png". When no `ax` is given, the figure height follows the number of pairs (width 9 inches, height `max(3, 0.35 × number of pairs)`); override it with `figsize=(w, h)` or afterwards with `+ theme(figure_size=(w, h))`. `save` writes the file before anything is appended, so use `figsize` to size that file. Bar length is a descriptive mean expression, not a test statistic or FDR.

`validate_cpdb_adata` is not ported: `run_cellphonedb_statistical` already covers all of its checks (unique non-empty IDs, non-missing labels, at least two groups, finite non-negative not-all-zero expression, counts_data values) and is stricter (explicit source scale registration, TSV fidelity). The synthetic validation `tests/communication/test_sc_cellphonedb_tidy.py` imports the original py_scripts functions by path and compares the long table (equal column by column and row by row) and the bar labels, widths and figure size on the same synthetic wide table.
