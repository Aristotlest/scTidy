# CellRank: separate transition and explicit terminal fate

Both entry points accept AnnData / sctidy_object and return a new object of the same type; `inplace=True` is always rejected. The sctidy_object methods run_cellrank_transition / run_cellrank_fate and their snake_case forms only forward the call. The compute entry points have no file/path cache, no saving, no figures, no UMAP, no automatic terminal-state inference and no automatic rebuild of the neighbor graph. For plotting see `plot_cellrank_result` below.

```python
run_cellrank_transition(data, *, expression_source='layer:Ms', velocity_source='layer:velocity',
                       neighbors_key='neighbors', backward=False, n_jobs=1, random_seed=42,
                       transition_key='cellrank_transition', overwrite=False, inplace=False)
run_cellrank_fate(data, *, terminal_states, transition_key='cellrank_transition',
                 n_jobs=1, overwrite=False, inplace=False)
```

## Transition

Requires two existing layers on the same axes (expression non-negative; velocity may be negative), finite real values, and neighbors metadata (params, connectivities_key and distances_key must be valid). The graph must be on the same cell axis, finite, non-negative and have no all-zero rows. A degenerate velocity-correlation row or a non-stochastic backend matrix raises a clear error; nothing is filled with zeros. It calls the real `VelocityKernel(attr='layers', xkey=..., vkey=..., conn_key=..., backward=...)` and `compute_transition_matrix(model='deterministic', similarity='correlation', ...)`. By the native default it uses the velocity_genes mask that belongs to vkey (if present); all other behavior follows the tested CellRank 2.0.7. random_seed is validated and limited to a global RNG scope, but the deterministic model is not Monte Carlo, so the seed is not claimed to be a parameter of a random model. backward uses the native default transpose.

Output is `obsp[transition_key]`, checked for row sums of 1, finite and non-negative values, and neighbor support; no hidden T_fwd/T_bwd is written. transition_key may not overwrite any input graph, even with overwrite=True. By default an existing output or an existing cellrank_transition analysis record is a conflict; overwrite replaces only the selected output and this analysis record. The audit records direction, sources, the real softmax_scale/version, shape, and whether source velocity provenance exists; the presence of provenance does not prove scientific correctness.

## Fate

terminal_states is a required plain dict, name -> non-empty barcode list. Names must be non-empty with no slash; barcodes must be known strings, unique within a set and not overlapping between sets; integer positions are not accepted. A single terminal label is allowed (when it is mathematically valid); n_states is not inferred automatically or defaulted from cell counts. It calls `PrecomputedKernel(adata, obsp_key=transition_key)` -> `GPCCA.set_terminal_states(states=...)` -> `compute_fate_probabilities(solver='direct', use_petsc=False, n_jobs=..., show_progress_bar=False)`; GPCCA.fit is not needed. In this version `n_jobs` in both entry points supports only 1; other values raise ValueError.

It first checks that transition rows are stochastic, and uses backward reachability to reject transient closed classes that cannot reach any terminal state; absorption probabilities are never faked. The result `obsm['cellrank_fate_probabilities']` is a pandas DataFrame on the original obs index, with columns in the input order of terminal names. Native GPCCA term_states/lineages side effects happen only on a temporary copy and do not overwrite user data with the same names. By default an output/analysis conflict raises an error; overwrite=True replaces it explicitly. Terminal sets are written to the audit as a two-column DataFrame, which keeps the names through h5ad. User-provided terminal definitions are a scientific choice, not a default automatic inference.

Example: `examples/cellrank_workflow.ipynb`. In a private environment, a real four-state analytic oracle gives [0.425,0.575] and [0.8,0.2], with unit rows for terminal cells; an 80×40 real public velocity output was compared with hand-computed correlation/softmax and an independent backend. Validation is synthetic CPU only; it does not certify biological fate, automatic terminal inference, memory scale on large data, or dynamical-model training. CellRank is BSD-3-Clause; its dependency pygpcca 1.0.4 is LGPLv3+. This does not mean all dependencies share one license, and it is not a legal conclusion about proprietary use. Dependencies are listed in [DEPENDENCIES.md](DEPENDENCIES.md).


## Plotting (port of py_scripts `plot_cellrank_result`)

```python
plot_cellrank_result(data, *, title=None, axis_labels=True, legend_position='right', figsize=None, show=True, save=None, dpi=300)
```

Reads the output of `run_cellrank_fate` (`obsm['cellrank_fate_probabilities']` and `uns['sctidy']['analyses']['cellrank_fate']['terminal_states']`; also works after an h5ad round trip) and a finite `obsm['X_umap']` (shape n_obs×2). Returns `{'terminal_states': ..., 'fate_probabilities': ...}`, two plotnine compositions: one panel per terminal state (in fate column order), at most three columns, viridis scatter + colorbar with its own colour limits per panel, same layout as the old script. The terminal-state panels show 0/1 membership in the user-provided barcode sets (this replaces the native `term_states_fwd_memberships` the old script read). They are not GPCCA macrostate soft memberships, and no terminal inference is done. Panel titles use the state names; the old script used only index numbers. It displays once, as one figure with `terminal_states` above `fate_probabilities`, after optional directory export and preserves the input; `sctidy_object.plot_cellrank_result` / `plot_cellrank_result` only forward the call.

Each entry is 10×8 inches by default (`figsize` changes both; the combined display stacks them, so it is 10×16). `figure_width`/`figure_height`/`fate_figure_width`/`fate_figure_height`, which existed before 2026-11-26, were removed. To show or resize one entry, end a cell with it:

```python
result = plot_cellrank_result(fate_adata, show=False)
result['terminal_states'] + theme(figure_size=(10, 10))        # only this entry, 10×10 inches
result['fate_probabilities'] & theme(text=element_text(size=8))  # other theme elements: every panel
```

`+ theme(figure_size=...)` sizes the whole entry, while other elements added with `+` reach only the last cell of the grid; use `&` for those. The layout is recomputed on every draw/save. Panel frames and spacing differ slightly from the old Matplotlib script; scatter coordinates, point size and colour mapping are unchanged. `save=` writes `terminal_states.png` and `fate_probabilities.png` at exactly `figsize` × `dpi` pixels (the former Matplotlib version trimmed the outer margins).

Not ported: reading results from seurat_input/work_dir paths; the old `annotation_column` (the old function only checked that it existed and never used it); `run_cellrank_method` (automatic n_states/terminal inference and path cache, which conflicts with the explicit terminal contract above); and `export_cell_results` (only a file writer that wrote TSV by `cr_`/`fate_` column names; scTidy fate results are already a native DataFrame in `obsm`). Synthetic validation is in `tests/trajectory/test_cellrank_plotting.py`: on the same memberships/fate input it compares the number of panels, scatter coordinates, color values and figure size with the path-imported py_scripts function.
