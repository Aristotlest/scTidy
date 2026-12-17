# CNV inference (vendored infercnvpy 0.6.1)

`sc_cnv` wraps a pinned copy of infercnvpy 0.6.1 (`sctidy/_vendor/infercnvpy`, BSD-3-Clause; LICENSE, NOTICE and SOURCE_MANIFEST.json with original SHA-256 hashes and every extraction change are shipped with it). The vendored code keeps upstream names and numerics; it only uses relative imports, `warnings` instead of `scanpy.logging`, and a serial loop instead of `tqdm`'s `process_map`. External infercnvpy, scanpy and tqdm are not imported at runtime. scTidy conventions are applied only in the adapter, which runs the vendored function on an isolated temporary AnnData and writes renamed outputs.

## Input contract

- Expression is chosen with `source` (`X`, `raw`, `layer:<key>`); infercnvpy expects log-normalised expression, so `source=None` (the default of `run_infercnv` and `score_ithgex`) reads the one source registered as natural-log1p normalized (`'layer:lognorm'` after `normalize_log1p`) and raises when there is none. Values must be finite; storage (dense/CSR/CSC) is kept.
- The var table of that source (`raw.var` for `raw`) must contain `chromosome`, `start`, `end`. Missing chromosome means "no position" (skipped with a warning). Only chromosomes named `chr*` other than `chrM` are smoothed; `exclude_chromosomes` defaults to `chrX`, `chrY`. No BioMart/GTF lookup.
- Reference: either `reference_column` + `reference_categories` (several categories use upstream's bounded min/max difference), or an explicit `reference` array on the source feature axis, or neither (mean of all cells, with upstream's warning).
- `dynamic_threshold` is applied per cell chunk of `chunk_size` cells, so `chunk_size` can change the result exactly as in upstream. `chunk_size` is therefore listed in `_methods_registry.RESULT_AFFECTING` and the Methods text states its effective value (default 5000), like the key parameters.

## Outputs

| Function | Writes (returned same-type object) |
| --- | --- |
| `run_infercnv` | `obsm['X_<key_added>']` cells x windows CSR (usable as `reduction=key_added`); `uns[key_added] = {'chr_pos': {chromosome: first window index}}`; with `calculate_gene_values=True`, `layers['<key_added>_gene_values']` (float, NaN for genes outside every window; requires main var axis, so `source='raw'` needs identical raw/main var names) |
| `score_cnv` | `obs[key_added]` (default `cnv_score`): mean absolute CNV value of the cell's group |
| `score_ithcna` | `obs[key_added]` (default `ithcna`): IQR of cell-cell Pearson correlations of CNV profiles in the group (Wu et al. 2021) |
| `score_ithgex` | `obs[key_added]` (default `ithgex`): IQR of cell-cell Pearson correlations of expression in the group; densifies each group |

`inplace=False` returns an independent object; `inplace=True` returns the input. `overwrite=False` rejects any existing output of the family before computation; `overwrite=True` replaces the whole family (a stale gene-value layer is removed when `calculate_gene_values=False`). All outputs round-trip through `write_h5ad`/`read_h5ad`. Only `n_jobs=1` is supported. No sctidy_object facade methods are added (same as UCell); the functions accept and return `sctidy_object` directly.

## Upstream to scTidy mapping

| infercnvpy 0.6.1 | scTidy |
| --- | --- |
| `tl.infercnv(adata, ...)` | `run_infercnv(data, ...)` |
| `layer=None` (X) / `layer='<key>'` | `source='X'` / `source='layer:<key>'`; also `source='raw'`; the default `source=None` reads the registered log1p source (`'layer:lognorm'` after `normalize_log1p`) |
| `reference_key`, `reference_cat` | `reference_column`, `reference_categories` |
| `chunksize` | `chunk_size` |
| `n_jobs=None` (all cores, process pool) | `n_jobs=1` only (serial) |
| `inplace=True`; `inplace=False` returns `(chr_pos, matrix, gene_values)` | `inplace=False` default; always returns the same container type |
| no collision control | `overwrite=False` |
| `layers['gene_values_<key_added>']` | `layers['<key_added>_gene_values']` |
| `obsm['X_<key_added>']`, `uns[key_added]['chr_pos']` (NumPy ints) | unchanged keys; `chr_pos` values plain `int` |
| `tl.cnv_score(adata, groupby='cnv_leiden', use_rep='cnv', obs_key=...)` | `score_cnv(data, groupby=<required>, reduction='cnv')`; deprecated `obs_key` dropped |
| `tl.ithgex(adata, groupby, use_raw=..., layer=...)` | `score_ithgex(data, groupby=..., source=None)` (registered log1p source; `'X'` as upstream) |
| `tl.ithcna(adata, groupby, use_rep='X_cnv')` | `score_ithcna(data, groupby=..., reduction='cnv')` |
| score `inplace=False` returns a per-group dict; `inplace=True` fails for groups with one cell | always `obs[key_added]` per cell; groups with < 2 cells get NaN in ITHGEX/ITHCNA |

Not included: copykat, `tl.pca/umap/tsne/leiden`, `pp.neighbors`, plotting, `io` and datasets.

Validation: `tests/annotation/test_infercnv_vendor.py` compares every output with the installed infercnvpy 0.6.1 on synthetic data (dense/CSR/CSC, single/multiple/array/mean reference, chunk sizes below the cell count, gene values, `layer`/`raw` sources); synthetic only, not a biological validation.
