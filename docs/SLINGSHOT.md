# Slingshot lineages and pseudotime (vendored pyslingshot 0.2.0)

## Reference

Street K, Risso D, Fletcher RB, Das D, Ngai J, Yosef N, Purdom E, Dudoit S. Slingshot: cell lineage and pseudotime inference for single-cell transcriptomics. BMC Genomics 19, 477 (2018). doi:10.1186/s12864-018-4772-0

The Methods text cites this reference for `run_slingshot` (`_methods_registry.REFERENCES['slingshot_street2018']`). Metadata verified with Crossref (`https://api.crossref.org/works/10.1186/s12864-018-4772-0`) on 2026-11-29: title, journal, volume 19, issue 1, article 477, published 2018-06-19, and the eight authors above. scTidy runs the Python re-implementation pyslingshot, not the R/Bioconductor package of this paper; results are not those of R slingshot.

## Overview

`sc_slingshot` wraps pinned copies of:
- pyslingshot 0.2.0 (`sctidy/_vendor/slingshot`): `slingshot.py`, `lineage.py`, `util.py`. The distribution declares MIT in its metadata but ships no licence text; the MIT text in the vendored LICENSE names the upstream author and is marked as not an upstream file.
- pcurvepy2 0.2.1 (`sctidy/_vendor/pcurvepy2`): `pcurve.py`, the principal curves used by pyslingshot. The distribution ships a GPL-3.0 licence file while its metadata says MIT; scTidy treats it as GPL-3.0, which is compatible with scTidy's GPL-3.0-or-later.

Each directory has the upstream LICENSE handling described above, a NOTICE, the upstream METADATA (`UPSTREAM-METADATA`) and a SOURCE_MANIFEST.json with the SHA-256 hashes of the originals (checked against the wheel RECORD), of the vendored files and of the licence, plus every change. `lineage.py`, `util.py` and `pcurve.py` are byte-identical. `slingshot.py` changes only imports and non-numerical plumbing (see [Vendored changes](#vendored-changes)). `plotter.py` is not vendored. The external pyslingshot, pcurvepy2, matplotlib, seaborn, tqdm and networkx are not imported at runtime; the installed packages are test oracles only.

```python
run_slingshot(data, *, groupby=None, reduction, start_cluster=None, end_clusters=None, n_epochs=10,
              approx_points=None, key_added='slingshot', overwrite=False, inplace=False)
```

## Input contract

- **Data.** AnnData or sctidy_object, in memory (backed AnnData is rejected). The input is never modified unless `inplace=True`.
- **Clusters.** `groupby` names an obs column of cluster labels: nonempty strings (categorical or object), no missing values, not numeric or boolean. Unused categories are dropped. At least two clusters are needed.
- **Embedding.** `reduction` is a reduction name resolved by `resolve_reduction` (`'umap'` reads `obsm['X_umap']`); storage keys such as `'X_umap'` are rejected. The embedding must be dense, finite and real with at least two columns. Values are used as float64 (float32 input is upcast, as the oracle tests do for upstream). Upstream is designed for low-dimensional embeddings such as UMAP or a few PCs.
- **Covariances.** Every cluster needs more cells than embedding dimensions and a full-rank covariance, because the tree distances invert cluster covariance sums. This is checked before computing; upstream would fail later or produce NaN distances.
- **Start and end clusters.**
  - `start_cluster` is a cluster label. `None` takes the first cluster in category order (upstream `start_node=0`).
  - `end_clusters` is a label or a list of unique labels (upstream `end_nodes`).
  - The start cluster cannot be an end cluster.
- **Fit.** `n_epochs` is an integer of at least 1 (upstream `fit(num_epochs)`). `approx_points` is `None` (upstream default: 150 when there are more than 150 cells, otherwise no resampling), `0` (no resampling) or an integer of at least 2.
- **Storage.** `key_added` is lowercase snake_case and must differ from `groupby`. `overwrite=False` rejects existing outputs under `key_added`; outputs must not overwrite the input reduction.
- **Threads and randomness.** Runs single-threaded (`@single_threaded`). Upstream fitting has no random component (the PCA computed in `PrincipalCurve.fit` is unused when initial pseudotimes exist), so there is no `random_seed`. Fits are deterministic, including multifurcating trees; see [Run-to-run variation at multifurcations](#run-to-run-variation-at-multifurcations).

## Outputs

`run_slingshot` returns an object of the input type: a detached copy by default, or `data` itself with `inplace=True`.

| Slot | Content |
| --- | --- |
| `obsm['<key>_pseudotime']` | float64 cells x lineages; upstream `curves[i].pseudotimes_interp`. Every cell has a pseudotime on every lineage, also where its weight is 0. |
| `obsm['<key>_weights']` | float64 cells x lineages in [0, 1]; upstream `cell_weights`. |
| `obs['<key>_unified_pseudotime']` | float64; upstream `unified_pseudotime`: each cell takes the pseudotime of the last lineage that contains its cluster. |
| `uns['<key>']['lineage_names']` | `lineage_1`, `lineage_2`, ... in upstream lineage order (column order of the obsm arrays). |
| `uns['<key>']['lineages']` | dict lineage name -> cluster labels from the start cluster to the leaf. |
| `uns['<key>']['mst_edges']` | `[parent, child]` label pairs of the cluster tree (upstream `tree`), end clusters included. |
| `uns['<key>']['branch_clusters']` | labels of clusters with more than one child (upstream `branch_clusters`). |
| `uns['<key>']['curves']` | dict lineage name -> float64 array of the cells' projections on the curve, ordered along it (upstream `points_interp[order]`). |
| `uns['<key>']['curve_order']` | dict lineage name -> int64 cell positions of the rows of `curves` (upstream `order`). |
| `uns['<key>']['cluster_order']` | cluster label of each upstream cluster index (see [Cluster numbering](#cluster-numbering)). |
| `uns['<key>']` parameters | `sctidy_kind='slingshot'`, `groupby`, `reduction`, `use_rep`, `start_cluster`, `end_clusters` (category order), `n_epochs`, `approx_points` (effective value), `storage`, `backend`. |

All entries are h5ad-safe. After `read_h5ad`, lists come back as numpy arrays (an empty `end_clusters` as an empty float64 array).

## Upstream to scTidy mapping

| Upstream (pyslingshot 0.2.0) | scTidy |
| --- | --- |
| `Slingshot(data, cluster_labels_onehot, ...)` (array path) | `run_slingshot(data, groupby=..., reduction=...)`; scTidy builds the one-hot matrix from `groupby` and the array from the reduction |
| `Slingshot(adata, celltype_key=..., obsm_key=...)` | `groupby=...`, `reduction=...` (name, not obsm key) |
| `start_node` (int index) | `start_cluster` (label) |
| `end_nodes` (int indices) | `end_clusters` (labels) |
| `approx_points` | `approx_points` |
| `fit(num_epochs)` | `n_epochs` |
| `fit(debug_axes)`, `is_debugging`, `SlingshotPlotter`, `plotter` | not available (plots not vendored; `debug_axes` raises `NotImplementedError`) |
| `load_params`, `save_params` (pickle) | not available; use `write_h5ad` |
| `lineages`, `tree`, `branch_clusters` | `uns[key]['lineages']`, `['mst_edges']`, `['branch_clusters']` with labels |
| `curves[i].pseudotimes_interp` | `obsm['<key>_pseudotime'][:, i]` |
| `curves[i].points_interp[curves[i].order]`, `curves[i].order` | `uns[key]['curves']`, `uns[key]['curve_order']` |
| `cell_weights` | `obsm['<key>_weights']` |
| `unified_pseudotime` | `obs['<key>_unified_pseudotime']` |
| `list_lineages` | `uns[key]['lineages']` |
| (none) | `key_added`, `overwrite`, `inplace` (scTidy storage) |

## Cluster numbering

Upstream attaches each end cluster to its nearest non-end cluster with `int(np.argmin(np.delete(dists[end], end_nodes)))`. That is an index into the cluster list with end clusters removed, used as a full cluster index; the index mapping also assumes sorted end indices. With end clusters in the middle of the numbering an end cluster can be attached to the wrong cluster: with clusters `k0`..`k6` numbered in order, `end_nodes=[4, 6]` attaches `k6` to the end cluster `k4` instead of `k5`.

The vendored code keeps this. The adapter numbers non-end clusters first (category order) and end clusters last (category order). Then the reduced list is a prefix of the full list and both indices are exact, so each end cluster is attached to its nearest non-end cluster. The numbering is stored in `uns[key]['cluster_order']`. It does not change any other result: without end clusters it is the category order, as in upstream's AnnData path for sorted labels.

## Upstream behaviour kept

- **Tree.** A minimum spanning tree (scipy) on `d^T (S_i + S_j)^-1 d` between cluster centres, end clusters excluded and attached afterwards as leaves. Lineages are the paths from the start cluster to the leaves.
- **Weights.** Soft weights from distance percentile ranks (`1 - rank^2`, normalised per cell), with upstream's reassignment rules (rank < 0.5 gives weight 1; weak assignments far from all lineages are removed). Cells equidistant from all lineages give 0/0 and get weight 1 (upstream); the adapter silences only the corresponding NumPy divide warning.
- **Last epoch.** The returned weights are computed at the start of the last epoch, before that epoch's curve refit and shrinkage.
- **Pseudotime origin.** Pseudotime is shifted to start at 0 among cells with positive weight after each refit, but not again after the final shrinkage, so the minimum can differ slightly from 0.
- **All cells on all lineages.** Every cell is projected onto every lineage curve; use the weights to decide membership.
- **Unified pseudotime.** Not a weighted average (as in R slingshot's `slingAvgPseudotime`): a cell in clusters shared by several lineages takes the value of the last such lineage.
- **Not R slingshot.** pyslingshot re-implements the method in Python with its own principal-curve fitting (pcurvepy2, per-dimension `scipy` `UnivariateSpline` smoothing splines), no `extend`/`stretch` options at the Slingshot level and no `omega` outgroup; results are not those of R slingshot.

## Run-to-run variation at multifurcations

Upstream `avg_curves` collects the curves of each branch cluster in a Python `set` of `PrincipalCurve` objects. Such a set iterates in memory-address order, which changes from run to run. The order does not matter mathematically, but `avg_branch_curves` averages the curves with `mean`, whose floating-point rounding depends on the order once three or more curves are averaged. This happens at a cluster with three or more child curves in the tree (a lineage curve or the average curve of a downstream branch counts as one child each).

- One epoch: pseudotimes differ by rounding only (about 2e-12 in the test data); weights are identical.
- Several epochs: the rounding changes the order of tied projections and crosses thresholds in the weight rules, so differences grow. In the multifurcating test case (three children at one cluster, three epochs) repeated runs of the vendored code, which is identical to upstream here, differed by up to 1.7 in pseudotime and 0.34 in weight.
- Binary trees (at most two children per cluster, as in a simple bifurcation) are exactly reproducible: the mean of two values does not depend on their order.

A seed cannot fix this, because the order comes from memory addresses, not from a random generator. The vendored copy therefore keeps the branch curves in an insertion-ordered dict (lineage order) instead of a `set`. The averaging is mathematically unchanged and the result is one of the outcomes upstream can produce, but it is the same on every run. Binary trees give results identical to upstream; multifurcating trees equal upstream run with the same (lineage) order, which the oracle test enforces with a test-only ordered set.

## Vendored changes

`slingshot.py` (all other Python files byte-identical):
- relative import of the vendored `PrincipalCurve`;
- the matplotlib `Axes` import is only used for type hints and moved under `TYPE_CHECKING`;
- `tqdm` progress bar removed (`for epoch in range(num_epochs)`);
- `SlingshotPlotter` import removed (`self.plotter = None`); `debug_axes` raises `NotImplementedError`;
- pickle-based `load_params`/`save_params` removed;
- `avg_curves` collects branch curves in an insertion-ordered dict instead of a `set` (deterministic lineage order; see above);
- NumPy note: `construct_mst` stores a 1 x 1 matrix in a scalar array slot, which NumPy >= 1.25 (including the environment's 2.2.6) deprecates with a DeprecationWarning. The vendored copy stores element `[0, 0]`, the same value. The installed upstream still runs on NumPy 2 with that warning, so the oracle tests need no shim. No other NumPy 2 incompatibility was found.

networkx is used only by upstream `plotter.py`, which is not vendored, so no replacement was needed.

## Validation

`tests/trajectory/test_slingshot_vendor.py` compares `run_slingshot` with the installed pyslingshot 0.2.0 / pcurvepy2 0.2.1 on synthetic embeddings, using the adapter's float64 inputs and cluster numbering:
- linear (default start, start at the other end), bifurcating (without and with end clusters) and a two-branch tree with end clusters inside the category order, also with a 3-D float32 embedding and an unused category;
- `approx_points` `None` with more and fewer than 150 cells, `0`, `20` and `60`;
- upstream's own AnnData entry point;
- lineages, tree edges, branch clusters, curves, curve orders, per-lineage pseudotime, weights and unified pseudotime.

All compared values are exactly equal (maximum absolute difference 0): the code and inputs are identical. For the multifurcating case both the vendored module and the installed pyslingshot get the same test-only insertion-ordered replacement for the branch-curve `set` (see above); binary-tree cases run without any shim. A separate test checks that, within one epoch, the set order changes pseudotimes only by rounding (at most 1e-9; observed about 2e-12) and leaves weights unchanged. A direct comparison of the vendored and installed `PrincipalCurve` (weighted fit, resampling, projection with stretch) is also exact.

The tests also check:
- end-cluster attachment by the adapter, and the upstream mis-attachment with end clusters in the middle of the numbering;
- an isolated (`-I`) run that rejects pyslingshot, pcurvepy2, matplotlib, seaborn, tqdm and networkx;
- vendored file hashes against the manifests and the installed wheel RECORD;
- non-mutation, validation errors, overwrite and inplace, sctidy_object passthrough, h5ad round-trip, history and Methods text.

All of this is synthetic; it is not a biological validation and not a comparison with R slingshot.
