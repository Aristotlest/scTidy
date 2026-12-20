# Analysis history and Methods text

scTidy records which public functions produced an object, with their
non-default parameters and the package versions in use, and can draft a
Methods paragraph from that record. Source: [core/history.py](../sctidy/core/history.py);
templates and references: [core/_methods_registry.py](../sctidy/core/_methods_registry.py).

```python
from sctidy.core.history import (get_history, session_history, clear_session_history,
                            set_history_recording, methods_text)

obj = sctidy_object(adata).normalize_log1p(source='layer:counts')
obj.get_history()              # same table as get_history(obj), one row per step
print(obj.methods_text())   # same text as methods_text(obj)
session_history()          # every recorded top-level call of this Python process
```

## Checking a manuscript draft

Use the final object's history to check the order and frequency of calls.
Methods prose groups identical scTidy sentences at their first occurrence.
Native edits can recur. A sentence count therefore cannot establish the
number of samples or biological replicates.

```python
steps = obj.get_history()
print(steps[["step", "function", "params", "versions"]].to_string(index=False))
print(steps["function"].value_counts(sort=False))
print(obj.methods_text())
```

Check the sample design separately and review any untracked edits before
using the draft. A session log can include calls on unrelated objects.

## What is recorded

- Every public entry point decorated with `sctidy.core._threads.single_threaded`
  reports its call. Only the **outermost successful** call is recorded:
  functions called internally by another public function are not recorded, a
  `sctidy_object` facade method is recorded once under its facade name
  (e.g. `sctidy_object.normalize_log1p`), and a call that raises records nothing.
- One entry holds `step`, `function` (the qualified name that was called, e.g.
  `sctidy_object.normalize_log1p`), `module`, `input` and `output` summaries,
  `params`, `defaults`, `versions` and `timestamp` (UTC ISO 8601, millisecond
  precision, `Z` suffix).
- `params` holds only arguments bound to a value different from the signature
  default. Values are summarised and never copied: scalars are kept; lists,
  tuples, sets and dicts with at most 50 items are kept (nested at most two
  levels), larger ones become `<list len=N>` / `<dict len=N>`; strings are cut
  to 200 characters; arrays and sparse matrices become shape and dtype,
  AnnData and `sctidy_object` become `<AnnData n_obs×n_vars>`, DataFrames and
  Series their shape, callables `<callable name>`, other objects `<TypeName>`.
  The JSON text of `params` is bounded to 4000 characters.
- `defaults` holds the effective values of the remaining signature parameters
  (not passed, or passed with the default value) whose defaults are scalars or
  short containers of scalars, summarised by the same rules and bounded the
  same way; parameters without a default, `*args`/`**kwargs` and defaults such
  as callables are omitted. For example `NormalizeData(source='layer:counts')`
  stores `target_sum=10000.0` here.
- A deprecated alias value is recorded as its canonical value: `run_pseudobulk_de`
  and `run_pseudobulk_design_de` called with `method='pydeseq2'` (deprecated
  alias, same computation) store `method='deseq2'` in `defaults`, exactly as a
  call with `method='deseq2'` or the default.
- `output` is the summary of the returned value by the same rules (a returned
  dict keeps its keys with each value summarised).
- `versions` holds the scTidy version, AnnData, and the installed versions of
  the scientific backends imported by the module of the recorded function
  (read with `importlib.metadata`; nothing is imported for this).

## Where it is stored

- `uns['sctidy']['history']` of each distinct AnnData/`sctidy_object` the call
  returns, including objects returned as values of a result dict. The new
  history is the history of the primary input followed by the new entry.
- The input object only when the call was explicitly `inplace=True`; the entry
  is then appended to the input's own history.
- A call that is not `inplace=True` never modifies its input, also when it
  returns the input object itself (that return is not written to). The record
  is replaced copy-on-write, so returned copies that share `uns` containers
  with the input do not leak entries back into the input.
- Returned DataFrames and other tables are never modified (`attrs` unchanged).
- The history is a dict keyed `'0001'`, `'0002'`, ... whose values contain only
  strings and integers: `output`, `params`, `defaults` and `versions` are JSON
  strings (sorted keys, bounded to 4000 characters). It therefore round-trips
  losslessly through plain anndata `write_h5ad` / `read_h5ad` (`step` may read
  back as a NumPy integer); no scTidy-specific save or read function is
  needed. `get_history` decodes the JSON: `params`, `defaults` and `versions`
  become dicts and `output` its decoded summary. Entries written before
  `output` was stored as JSON are decoded to the same values.
- A history-only `uns['sctidy']` record does not count as a scTidy
  registration (`sctidy_object.validate()['registered']`).

## Session log and switch

- `session_history()` returns the last 1000 recorded top-level calls of the
  process, including calls that return only tables; `clear_session_history()`
  empties it and restarts its step counter.
- `set_history_recording(False)` turns recording off for the whole process,
  i.e. for all threads, not per thread (nothing is written to objects or to
  the session log), and returns the previous setting; recording is on by default. A failure inside the recorder
  never changes the result of the analysis call.

## Methods text

`methods_text(data)` (or `sctidy_object.methods_text()`) composes deterministic
English text from the stored history; `methods_text(session=True)` uses the
session log instead. Exactly one of the two sources must be given.

- An opening sentence names the scTidy and AnnData versions, followed by one
  sentence per step in order: a registered method description, the function
  name, the versions of the backends recorded for that step, and its
  parameters. Unregistered functions get a generic sentence. Timestamps are
  not included.
- The method description and the backends it names follow the flavour that
  actually ran, read from the step's recorded (explicit or default)
  `flavor`/`backend`/`method` parameter. A flavour that runs a native port
  names the port and cites its references, and does not name the backend of
  the default flavour even though that backend's version is recorded (the
  `versions` field lists what the function's code imports, not what a given
  flavour used):

  | Function (category) | Flavour | What runs | Text names |
  | --- | --- | --- | --- |
  | `normalize_log1p` | `route='seurat'` (default) | native port of Seurat 6.0.1 `LogNormalize` | Seurat 6.0.1 port, Seurat references |
  | | `route='scanpy'` | `scanpy.pp.normalize_total` + `log1p` | Scanpy |
  | `scale_data` | `route='seurat'` (default) | native port of Seurat 6.0.1 `ScaleData` | Seurat 6.0.1 port, Seurat references |
  | | `route='scanpy'` | `scanpy.pp.scale` | Scanpy |
  | `select_highly_variable` | `route='seurat'` (default) | `scanpy.pp.highly_variable_genes(flavor='seurat_v3')` (vst) with scikit-misc LOESS | Seurat vst method, Scanpy, scikit-misc; cites Stuart et al. 2019 and Scanpy |
  | | `route='scanpy'` | `scanpy.pp.highly_variable_genes(flavor='seurat')` (dispersion) | Scanpy |
  | | `batch_combine='seurat'` (default) with `batch_column` | per-batch Scanpy vst + native port of the Seurat 6.0.1 split-layer consensus | vst method, consensus port, Scanpy, scikit-misc; cites Stuart et al. 2019, Scanpy and Seurat 6 |
  | `run_pca` | (no flavour) | Scanpy | Scanpy |
  | `build_neighbors` | `route='scanpy'` / `'seurat'` | Scanpy `pp.neighbors` / port of Seurat `FindNeighbors` | Scanpy / Seurat references |
  | `find_all_markers` | `route='seurat'` (default) / `'scanpy'` | port of Seurat `FindAllMarkers` / Scanpy `rank_genes_groups` | Seurat port / Scanpy |
  | `run_harmony` | `backend='harmonypy'` (default) / `'harmony_r'` | vendored harmonypy 0.0.10 / native port of R harmony 2.1.0 | as run |
  | `find_clusters` | `route='scanpy'`: `cluster_method='leiden'` (default) / `'louvain'` | Scanpy/igraph Leiden / igraph multilevel Louvain | as run |
  | | `route='seurat'`: `cluster_method='louvain'` (default) / `'leiden'` | port of Seurat `FindClusters` / Seurat `RunLeiden` (leidenalg) | Seurat references |

  `run_pseudobulk_de` (`method`) and `run_milo_da` (`solver`) select their
  sentence the same way.
- Parameter values are written as Python literals in one style: `True`,
  `False`, `None`, quoted strings (`'x'`), lists (`['pct_mt']`) and dicts
  with sorted keys. Floats are shown with at most 6 significant digits
  (`target_sum=10000.0` is shown as `target_sum=10000`, `prune_snn` 1/15 as
  `0.0666667`, `1e-05` stays `1e-05`); integers are shown unchanged. This is
  rendering only: the values stored in the history (`params`, `defaults`,
  `versions`) keep their full precision and JSON form.
- Facade calls are described by the public module function they delegate to
  (read from the facade's source, e.g. `sctidy_object.normalize_log1p` ->
  `normalize_log1p`); `get_history` keeps the name that was called.
- Each registered method declares its key parameters
  (`_methods_registry.KEY_PARAMETERS`); they are always stated with their
  effective value, the explicit value if one was passed, else the recorded
  default (a `None` default, which means "not set", is not stated). Other
  explicitly passed methodological parameters follow. Data summaries are
  omitted.
- Storage, input/output and execution parameters (`source`, `layer`,
  `key_added`, `overwrite`, `inplace`, `copy`, `set_x`, output paths and
  directories, `verbose`/`show`/`progress`, storage keys, threads and memory
  limits; `_methods_registry.PLUMBING_NAMES` and `PLUMBING_SUFFIXES`) are
  not stated in the text but stay in the history.
- Exception: an execution parameter that changes the numerical result of a
  method is listed for that method in `_methods_registry.RESULT_AFFECTING`
  (for example `chunk_size` of `run_infercnv`, whose dynamic threshold is
  applied per chunk of cells) and is stated with its effective value like a
  key parameter. `KEY_PARAMETERS` itself stays free of plumbing names.
- References are listed in a final `References` section, numbered by first
  use. Every reference text is copied from a file of this repository, and that
  file is recorded next to it in the registry; methods without an
  in-repository reference are named without a citation. No DOI is generated.
  The scDblFinder reference is the F1000Research 2022 article
  (doi:10.12688/f1000research.73600.2), recorded in
  `licenses/scdblfinder/NOTICE.md`. The Seurat steps cite one edition, Hao et
  al. 2024 (doi:10.1038/s41587-023-01767-y: Seurat 6.0.1), recorded in
  `docs/MARKERS.md`, so the generated text and the manuscript use the same
  Seurat reference; the 2019 integration paper is cited for the anchor-based
  integration step, whose method it introduces. The Harmony reference
  (Korsunsky et al. 2019, cited for both `run_harmony` backends) and the Scanpy
  reference (Wolf et al. 2018, cited for the HVG and PCA steps) are given in
  full and recorded in `licenses/harmony-r/NOTICE.md` and `docs/MARKERS.md`.
- The text is a draft. Check it against the analysis actually reported and add
  study-specific design details (samples, replicates, analyst-chosen
  thresholds) that a call log cannot capture.

## Native AnnData/Scanpy work

`obj.adata` is the wrapped AnnData itself. Code can use it with AnnData or
Scanpy directly, keep the edits in `obj`, and continue with scTidy:

```python
import scanpy as sc
a = obj.adata
sc.pp.scale(a, max_value=10)          # edits obj in place
sc.pp.pca(a, n_comps=30)
obj = obj.build_neighbors(reduction='pca', dims=30)   # continues from the edited data
```

- Writable matrices: accessed from code outside the `sctidy` package,
  `obj.adata` and the matrix properties `obj.X`, `obj.layers`, `obj.obsm`,
  `obj.varm`, `obj.obsp`, `obj.varp` and `obj.raw` make the object's matrices
  writable. A read-only matrix shared with an earlier result (slot-level
  sharing, see API_PARAMETER_DECISIONS.md) is made writable without a copy
  when no other object still holds it, and is copied otherwise, so an edit
  never reaches another object. Later results made from this object copy its
  matrices instead of sharing them, because the user may still write through
  `a`. Access from inside scTidy does none of this.
- Detected edits: the same access stores a fingerprint of the data in
  `uns['sctidy']['native_baseline']` (JSON: shapes, cell and feature names,
  Adler-32 checksums of every matrix, hashes of the obs/var columns and of the
  top-level `uns` entries). Version 3 also fingerprints each entry under
  `uns['sctidy']`, including species, sources, defaults and spatial records.
  It excludes `history` and `native_baseline` so recording a step does not
  trigger another step. Older fingerprints retain pending data changes on
  upgrade. Changes to previously untracked records can only be detected
  from the first new baseline onward. `obj.obs`, `obj.var` and `obj.uns` store it
  without unsharing matrices. The next scTidy call on the object (and
  `write_h5ad`, the metadata verbs, `obj.native`) compares the data with the
  fingerprint and records any difference as one history step
  `untracked_modification` before its own step. The step is stored in the
  call's result (in the object itself only for an in-place call), so a
  non-inplace call leaves its input unchanged; `get_history` and
  `methods_text` show such a pending step without writing it, and
  `write_h5ad` stores it in the file only. Views and backed objects get no
  fingerprint (writing `uns` would turn a view into a copy). The step's
  `params` lists the changes (`X changed`, `obsm['X_pca'] added`,
  `obs column 'leiden' added`, `shape 300×80 -> 250×80`, ...) and the
  parameter blocks that Scanpy wrote to `uns` since the fingerprint.
- Scanpy parameters: blocks such as `uns['pca']['params']`,
  `uns['neighbors']['params']`, `uns['leiden']['params']`,
  `uns['umap']['params']`, `uns['rank_genes_groups']['params']`,
  `uns['log1p']` and `uns['hvg']` are named after their Scanpy function and
  checked against the data: the PCA width and the restriction of the loadings
  to `mask_var`; the neighbour graphs, `use_rep`/`n_pcs` and the number of
  stored neighbours per cell (`n_neighbors - 1`); the cluster column; the
  embedding; the `groupby` column and tested groups. Each block is marked
  consistent, inconsistent (with the reason) or not verifiable; parameters no
  check covers (e.g. `resolution`, `random_state`) are listed as not
  verifiable. The installed Scanpy version is reported as installed at
  detection, not as the version that made the change.
- Operations that store no parameters (`normalize_total`, `scale`,
  `regress_out`, `combat`, `filter_cells`, ...) appear only through the
  changed slots. Use `obj.native` to record them completely.
- Re-wrapping keeps detection: `sctidy_object(sc.pp.scale(obj.adata, copy=True))`
  carries the fingerprint in `uns`, and so does an `.h5ad` file written after
  the access.
- Steps made by scTidy itself are never reported: a result does not carry the
  fingerprint of its input, and an in-place scTidy call takes a new one.

`obj.native(function, *args, inplace=False, **kwargs)` records a native call
instead:

```python
obj = obj.native(sc.pp.scale, max_value=10)
obj = obj.native(sc.tl.umap, min_dist=0.3)
```

The function runs on a copy of the AnnData (the matrices are duplicated for
the call) or, with `inplace=True`, on the wrapped AnnData. It may modify its
input and return None or return an AnnData (`copy=True`); any other return
value raises `TypeError`, and scTidy functions are rejected (they record
themselves). The step stores the public name (`scanpy.pp.scale`), the
explicitly passed parameters in `params`, every other parameter with a
plain default in `defaults`, and the versions of scTidy, AnnData and the
function's package. The Methods text names the function with all parameters,
e.g. "The function scanpy.pp.scale (Scanpy 1.11.3) was applied through scTidy
native() with max_value=10; the other parameters had their default values
(mask_obs=None, obsm=None, zero_center=True)", and cites Scanpy.

## Limits

- Only calls through public decorated entry points and `obj.native` are
  recorded with their parameters. Edits through `obj.adata` are recorded as
  `untracked_modification` steps (what changed, plus Scanpy parameter blocks);
  edits of an AnnData that was never accessed through a `sctidy_object`, and
  edits through `obj.meta`/`obj.features`, are not detected. Checksums detect
  changes with very high probability, not with certainty.
- The history describes how an object was produced; it does not prove that
  the object was not modified afterwards.
- Objects produced by separate runs differ in their history (timestamps,
  facade vs function name). Compare them with recording turned off or without
  `uns['sctidy']['history']`.
