# scTidy design and data contracts

This page summarises the design principles and the data contracts that scTidy functions follow. Module-specific behaviour is documented in the individual pages under `docs/`.

## Design philosophy

`sctidy_object` draws inspiration from the tidyverse in R: consistent data semantics, predictable verbs, and composable workflows. It adapts these principles to single-cell analysis in Python while retaining native `AnnData` as its sole data container. Rather than introducing a new storage format or reimplementing established algorithms, `sctidy_object` provides a lightweight semantic interface to `AnnData` and the Scanpy ecosystem.

### Clear semantics on native data

Expression representations, cell metadata, feature metadata, embeddings, and analytical results have distinct, documented roles. A small, versioned registry records their locations and meanings without duplicating underlying data. Expression may reside in `.X` or named layers in `.layers`; layers share cell and feature axes and do not represent separate modalities. Existing data remain native, and missing provenance is treated as unknown rather than inferred.

### Predictable, verb-oriented operations

Workflows follow the Seurat order of steps, but every name is Python-style `snake_case`: an object method has the name of the module function it delegates to, and both share the same implementation. Important choices, including expression sources and grouping, are explicit. This naming convention is a design direction, not a claim that every method is implemented; consult the API documentation for actual availability.

### Non-mutating operations by default

Data-modifying methods return an independent `sctidy_object` by default; explicit `inplace=True` modifies the current object. Return types follow purpose: data transformations return objects, accessors return native structures, statistical summaries return tables, and plotting returns native plotting objects. This is not strict immutability: native data remain writable through the escape hatch, and large copies carry an explicit memory cost.

### Native interoperability and an explicit escape hatch

`sctidy_object` is a thin wrapper, not a replacement for `AnnData`; `.adata` exposes the underlying native object for compatible tools. Existing `.h5ad` files require neither mandatory restructuring nor fabricated provenance. External tools may modify native data without updating the registry. Validation can detect inconsistencies, but does not silently repair them or guarantee detection of every change. Interoperability depends on each tool's actual input requirements, not a blanket compatibility promise.

### A human-first interface

The interface is designed for experimental biologists and R/Seurat users moving to Python. Clear errors, explicit defaults, and lightweight validation help users understand their data and operations without hiding scientific choices or introducing unnecessary abstractions.

> `sctidy_object` is not a replacement for `AnnData` or Scanpy. It is a lightweight, opt-in semantic contract built on top of them.

## Threading

This release runs single-threaded. Each public function and each computing `sctidy_object` method runs inside `sctidy.core._threads.single_thread()`, which, for the duration of the call:

- limits BLAS and OpenMP thread pools (OpenBLAS, MKL, BLIS, libgomp/libomp and others detected by threadpoolctl) to one thread, including runtimes that are first loaded during the call;
- sets numba's thread count to 1;
- sets torch intra-op threads to 1 if torch is already imported (scTidy never imports torch for this).

The caller's settings are restored when the call returns or raises. Nested calls do not re-apply or restore limits; only the outermost call does. The tidy verbs (`verbs`, `_tidy_frame`, `tidy_table`), the pipeline compiler and simple accessors are not wrapped because they do no numerical work and must stay importable without scipy.

Worker parameters that already existed (now all named `n_jobs` after naming batch 4; formerly also `num_workers`/`threads`, in scDblFinder, velocity, CellRank, UCell, pySCENIC GRN/AUCell/cisTarget, CellPhoneDB, preranked GSEA, GSVA and the Monocle 2 extensions (multi-branch-point BEAM, trajectory stability; parallel in 0.5.0, single-threaded since 0.5.1)) keep their default of 1 and reject any other value with `ValueError`. A test checks that every public function with an `n_jobs` parameter is wrapped in the single-thread scope. Third-party calls that take a worker or thread argument receive 1 explicitly. Default-path numerical results are the same as before.

`scipy.optimize.linprog(method='highs')` is called without a `threads` option. HiGHS fixes its thread configuration at the first LP call in a process, and passing a thread option later can make subsequent solves fail; the separation checks in the Monocle 2 and glmGamPoi-style models therefore rely on the solver default, and a regression test runs the first LP inside the single-thread scope.

External vendor executables (Cell Ranger, STAR, Space Ranger, SAW) run as separate processes and keep their own core settings (`--localcores`, `--runThreadN`, `--threads-num`), resolved by `resolve_fastq_resources`; see [FASTQ_RESOURCES.md](FASTQ_RESOURCES.md).

Parallel execution is planned for a later release. Internal parallel paths (joblib in the GRN and CellPhoneDB ports and the Monocle 2 extensions, the vendored pyUCell chunk executor) are kept but are not reachable from the public API in this release.

## Numba kernels

Module-level numba kernels that use only Python and NumPy are compiled with `cache=True` (fGSEA, SingleR, knncolle KMKNN neighbour search, Seurat Louvain, R k-means, glmnet IRLS, scran markers, CellPhoneDB, edgeR): the first call in a new process loads the machine code from numba's cache instead of recompiling. Kernels built in factories or bound to C functions through ctypes (DESeq2, glmGamPoi-style overdispersion, R nmath RNG) cannot be cached by numba and are compiled once per process. Numba invalidates a cache entry when the file that defines the kernel changes, not when a kernel it calls from another file changes (e.g. edgeR `_kernels` calls `_ql_weights`): after editing a kernel, remove the `__pycache__/*.nbi`/`*.nbc` files or set `NUMBA_CACHE_DIR` to a new directory. Installed releases are not affected (every file is new).

## Data contracts that must not be broken

- AnnData is the current native single-cell container; optional future MultiOmics support will use MuData. The optional facade does not replace the standard containers, and no custom exceptions are added.
- obs/var are the authoritative metadata. Public tables are native pandas.DataFrame by default; no Tibble or custom wrapper container is added, and no second copy of the data is maintained.
- IDs must be unique, non-missing, non-blank strings; a symbol does not replace the feature ID.
- sample, library and patient are not treated as the same thing automatically; the biological unit is declared by the user.
- X does not automatically mean counts. raw does not automatically mean raw counts and may have a different feature axis.
- source explicitly selects X/layer/raw; the layer write target and source are not mixed.
- NA, a real zero and an unobserved combination are different; do not fill in fake zeros or turn missing values into strings.
- Sparse matrices are not made fully dense by default; the budgets of fetch/DE are not total memory limits.
- HVG only marks features; it does not delete them.
- get is read-only; set states its ID alignment, overwrite and partial-write policy explicitly.
- A write operation with inplace=True returns the same AnnData; inplace=False (default) returns an independent object. Results built through the shared `_target` helpers and the other non-inplace writers that only add or replace slots (QC, doublets, scoring, gene annotation, `_finish_write`, and the metadata-only steps such as `set_idents`, `set_workflow`, `standardize_column_names` and cell renaming) keep the input's unchanged matrices as read-only aliases (slot-level sharing; see COMMON_API_SEMANTICS.md) and copy metadata and uns. The copy behaviour of constructors and read-only accessors is unchanged.
- In-place writes on views are rejected; backed objects should be converted with an explicit to_memory, and implicit disk loading/writing is forbidden.
- subset returns a copy; the raw feature axis follows the AnnData exception.
- Inherited graphs are induced subgraphs, and old uns results are not automatically valid; the caller must re-evaluate them.
- Isolation of ordinary nested metadata is not a guarantee for arbitrary custom objects or for all of uns.
- A failure at the validation/candidate commit boundary leaves no partial writes. There is no promise of rollback for out-of-memory, concurrency, disk transactions or side effects of malicious objects.
- Native objects can be modified directly by the user. There is no global protection, comprehensive automatic audit or automatic invalidation tracking.

## Table interface

- pandas is the default table foundation. Lightweight tidy functions accept/return native DataFrames and work with the existing `>>>`; no separate wrapper container is built.
- DataFrame table operations are unified in `sctidy.core.verbs` (which accepts both sctidy_object/AnnData and pandas DataFrame): filter/select/mutate/arrange/distinct/rename/slice_head/slice_sample/count/group_by/summarise/join/separate/unite and the value functions case_when/recode/coalesce/str_c/n. The pure pandas core is in the private `core/_tidy_frame.py`; the object side and public signatures are in `core/verbs.py`. Only the commonly used, clearly defined parts of dplyr are taken, and they are made stricter where mistakes are easy (join checks many-to-one by default, NA keys do not match, key types must match; recode checks for keys that do not exist; mixed value types raise an error). `_utils/tidy_table.py` keeps only shared metadata copy/validation helpers. bind_rows, pivot_longer and pivot_wider accept only DataFrames (when binding, value types must match and row names must be unique; pivot_wider raises an error on duplicate combinations); for objects, take `obj.meta` or `fetch` first.
- AnnData, sparse matrices, Scanpy and the DESeq2/edgeR ports keep native scientific computation; matrices are not made fully dense or fully copied just for table style.
- Table operations must state the semantics of ID alignment, NA versus a real 0, categorical levels, row order, NA in groups and unobserved combinations. join must state how key cardinality, unmatched items and row-count inflation are checked and handled. Writes must fill back explicitly by ID; there is no implicit write-back.
- tidypyrs will not be introduced or kept as a required project dependency, and no type conversions are written specially for it.
- `get_metadata`, `get_features`, `get_embedding`, `fetch_data` and `summarize_composition` return pandas tables. Omit the former `format` argument. Convert other table types to a native pandas DataFrame before writing.
- The project does not depend on or import tidypyrs, polars or pyarrow directly, and provides no compatibility conversion. Optional internal use of pyarrow by third-party dependencies is not a direct dependency of this project.
- Each tidy operation returns an independent DataFrame and keeps the index, row order and pandas dtypes; ordinary object metadata is deep-copied cell by cell on a best-effort basis. pandas `deep=True` itself does not recursively copy arbitrary nested custom objects, and this API likewise does not promise recursive isolation of such objects.

## Limits of inference and display

- Composition is descriptive only; cells are not treated as independent replicates.
- A full_rank design is not a complete proof of statistical adequacy or of effect estimability.
- Independent DE rejects repeated subjects; paired DE requires exactly one sample per subject per condition.
- Two replicates/two pairs is only a hard minimum; it does not guarantee power, causality or real scientific applicability.
- DE keeps all source features, real NA from unfitted features, and NA from Cook's/independent filtering.
- BH is applied only to the set that the current group/contrast backend can test and that passes independent filtering; it is not applied across groups.
- When the parametric trend of the DESeq2 port fails, it switches automatically to `fitType="local"` as DESeq2 does (locfit 1.5-9.12 local trend, ported, `sctidy/_vendor/deseq2/_locfit.py`) and issues a UserWarning; the adapter does not retry further.
- attrs and the latest uns configuration are only conveniences; they are not a permanent audit trail.
- UMAP is an exploratory display and Leiden is a graph partition; neither annotates cell types automatically.
- The fraction above an expression threshold is not a biological detection rate or a marker inference.
- Plotting does not show/save and does not change the production backend/rcParams; the caller manages the Figure.

## Interactive contract

- Enabling must be done in a cell of its own, and only then can >>> be typed; finish with an explicit disable.
- The RHS must be a call. By default the upstream value is the first argument; a single direct _ can set its position.
- Native >>, strings and comments keep their original meaning; trusted source code is evaluated once, in order.
- Disabling restores in place the guards it can recognize as its own, keeps third-party elements, and does not restore an old list snapshot.
- Wrappers that third parties keep only delegate to the original function after disabling.
- The pipeline_enabled check inspects the identity of the direct hook; it does not prove the behaviour of all extensions/front ends.
- shell_futures=False creates a new compiler and does not support >>>.
- In a cell that contains >>>, the pipeline takes precedence; such a cell cannot also rely on doctest prompt stripping.
- Limits of IPython's native Unicode separator integrity detection are not fixed by this adapter.
- No general compatibility promise is made for Positron, arbitrary extensions or custom compilers.
