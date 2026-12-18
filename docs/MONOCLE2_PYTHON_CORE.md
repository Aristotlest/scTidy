# Python Monocle2: native preprocessing, DDRTree and ordering

Currently supported: **counts -> preprocessing -> explicit or automatic NB ordering genes -> true jointly optimized DDRTree -> ordering**,
and ordering an already fitted DDRTree directly. There is no old PCA + KMeans + MST prototype, no compatibility alias,
no algorithm fallback and no `business_equivalence=True`. The old DE entry point supports a fixed-size categorical group `~celltype` versus `~1`; a new bounded covariate design entry point is described at the end.
Arbitrary formulas and full R CellDataSet are not accepted. The separate `trajectory/monocle2_beam.py` supports BEAM after source-style branch construction (see the end); `trajectory/monocle2_smooth.py` provides validated fixed-size NB natural spline trend / between-group tests, which are not the existing Gaussian GAM plotting.
The end-to-end entry point only calls the existing `trajectory/ddrtree.py` and `order_monocle2_cells()` algorithms and does not modify them.
Stability, QC, AnnData write-back, BEAM at multiple branch points and the sample-level pseudotime trend test are scTidy extensions, outside the port scope; see [MONOCLE2_EXTENSIONS.md](MONOCLE2_EXTENSIONS.md).

## From an AnnData count source: `run_monocle2_trajectory`

```python
from sctidy.trajectory.monocle2_trajectory import run_monocle2_trajectory
result = run_monocle2_trajectory(adata, source='layer:counts', cell_type_column='celltype', root_state=1)
fig = plot_monocle2_trajectory(result, 'State')   # sctidy.trajectory.monocle_trajectory_plotting
```

`run_monocle2_trajectory` joins data preparation and analysis, as R `build_trajectory_input_from_seurat` followed by
`run_monocle_trajectory(engine = "monocle2")` does: `prepare_trajectory_input` (see
[TRAJECTORY_INPUT.md](TRAJECTORY_INPUT.md)), then `fit_monocle2_trajectory` below on the prepared counts
(genes x cells; sparse input stays sparse) with `obs` as metadata. The gene pre-filter is on by default
(`min_cells_expressed=20`, `min_mean_counts=0.1`, the R defaults); no cells are sampled unless `target_cells` or
`fraction` is given (R samples 6000 cells; for R's cell selection pass `rng='r'`, `random_seed=123`,
`target_cells=6000`). One `random_seed` seeds both the sampling and DDRTree. `cell_type_column` gives the sampling
strata and the groups of the automatic ordering-gene test. The result is the `fit_monocle2_trajectory` dict plus a
`trajectory_input` record (source, sampling and gene-filter records, prepared shape); it equals the manual chain.
The input is not modified and nothing is saved. Plot functions take the result directly (prepared internally with
`prepare_monocle_trajectory(result)`).

## Native end-to-end entry point

```python
from sctidy.trajectory.monocle2_trajectory import fit_monocle2_trajectory
result = fit_monocle2_trajectory(
    counts, metadata, ordering_genes=["gene_a", "gene_b", "gene_c"],
    min_expression=0.1, min_cells=10, root_cell="barcode",
    n_principal_points=None, random_seed=42, max_memory_bytes=1024**3,
)
```

- counts is a **gene × cell DataFrame**, or scipy sparse with explicit `gene_ids/cell_ids`.
  A DataFrame already carries IDs, so giving them again is not accepted; IDs must be unique non-empty strings.
- metadata is matched exactly by barcode set and then reordered; existing NA, 0 and State follow the protection rules of the ordering layer.
- By default only finite non-negative integer real counts are accepted; NA/Inf/complex/bool/negative values are rejected.
  Non-integers are allowed only with explicit `count_mode='rounded_reference'`: following R, ties-to-even rounding
  is used for size factors and dispersion; detection and the final log still use the original counts, with no hidden global rounding.
- Any zero-library cell in the input or after filtering/rounding raises an error; size factor=1 is never invented.
- Detection is `counts > min_expression` (strictly greater); genes with detected-cell count `>= min_cells` are kept.
  If ordering genes do not exist or were filtered out, an error is raised directly; there is no silent fallback to all genes.
- `ordering_genes=None` calls the real categorical NB DE automatic selection layer (see below); an explicit list skips DE completely,
  does not require a group column and does not check unused DE parameters. A given list only defines the set; the source expression row order is kept (R setOrderingFilter semantics).

### Preprocessing math checked against the source

1. Detection filtering comes first; then with L the per-cell total of rounded counts,
   `size_factor = L / exp(mean(log(L)))` (not an arbitrary total/median substitute).
2. Dispersion candidates must satisfy `sum(round(counts) > lower_detection_limit) > dispersion_min_cells`,
   with defaults 0.5 and 1; these are real, active source parameters, different from the detection threshold of the R wrapper script.
3. Let x be rounded counts / size_factor, mu=rowMean(x), and var the **population variance ddof=0**;
   `disp=max(0,(var - mean(1/size_factor)*mu)/mu²)`. Zero means are not divided by zero and keep the actual statistic 0;
   empirical/fit values for genes that do not meet the candidate condition are true NA, so unavailable is never mistaken for 0.
4. The trend is `asymptDisp + extraPois / mu`. It is an independent implementation of **Gamma(identity) Fisher scoring**,
   not OLS, LOESS or another NB model; initial values `[1e-6,1]`; only genes whose empirical/current-trend ratio
   is in `(1e-6,10000)` are used; intercept lower bound 1e-6; the slope must be positive; the outer loop stops on change of log coefficients.
   Zero empirical values stay in the statistics table but do not enter the positive-response Gamma fit.
5. Default `remove_outliers=True`: Cook's distance is computed from the Gamma GLM Pearson dispersion / leverage;
   candidate genes with distance above `4/number of candidate genes`, or not in the last valid fit set, are removed and the fit is redone with the same algorithm.
   The original empirical table does not drop outlier genes; `dispersion_fit_used/outlier/cooks_distance` make this traceable.
6. When the fit fails because of few/degenerate genes, no positive slope or similar, `dispersion_fit.status='unavailable'` with a reason and
   an NA trend; **the model is not switched**. DDRTree with given genes does not depend on the trend and can continue; the HVG function raises an error when the trend is entirely unavailable.
   The iteration convergence flag is also returned explicitly; bitwise agreement with full R glm boundary behavior is not claimed.
7. The default reduceDimension transform is selected-gene raw counts / size_factor, `log2(x+pseudocount)` (default 1);
   non-finite / zero-variance rows are removed with their reasons recorded; then each gene is centered and divided by the **sample SD ddof=1**.
   `scaling=False` neither centers nor scales. Non-finite rows produced by `pseudocount=0` are explicitly removed and recorded.
   Only the needed negbin default log path is implemented; it does not pretend to support VST, other families or residual formulas.
8. Python `relative_expression=False` explicitly disables size-factor division; the upstream
   `reduceDimension()` that was read does not pass this parameter to normalize_expr_data, so in R this parameter is in fact ignored.
   The default True path agrees; the non-default path is an intentional extension that forwards the flag correctly, and strict R equivalence is not claimed.
9. For n<100 the default is one principal point per cell; for n>=100 it uses
   `round(200*log(n)/(log(n)+log(100)))`, matching `cal_ncenter` and the calling branch.
   There is only one public override parameter, `n_principal_points`; no ncenter synonym entry point is created.

### Sparse input, budgets and return values

Sparse counts stay sparse for filtering, totals, means and second moments; **they are densified only for the selected-gene transform**.
Before that, the transform buffer budget is checked; right before the real DDRTree call, its buffer estimate and the quadratic memory estimate of ordering are checked again.
Budgets are per-stage allocation estimates, not a hard process RSS limit, and this is not a promise of large-scale sparse DDRTree.
The input is not modified, and matrices or other files are not saved automatically.

Returns the existing `cells/nodes/edges/...`, plus `feature_stats` (all original genes, with filter status),
`size_factors`, the actual `ordering_genes`, `dispersion_fit` coefficients and diagnostics, the real `ddrtree` fit result,
and the full `preprocessing` named dict (filtered counts, IDs, metadata, selected-gene expression,
requested list, removal reasons, detection statistics and parameters). The backend diagnostics always describe the actual joint optimization; an alternative model cannot be chosen.
The behavior for keeping old metadata columns and State is described below.

### Explicit HVG tool (not DE; used by the automatic selection layer)

```python
from sctidy.trajectory.monocle2_preprocessing import prepare_monocle2, select_monocle2_hvgs
prepared = prepare_monocle2(counts, metadata, ordering_genes=known_genes)
hvgs = select_monocle2_hvgs(
    prepared['feature_stats'], mean_expression_cutoff=0.1,
    dispersion_threshold_multiplier=1, relax_if_fewer_than=50,
)
```

The condition is mean >= cutoff and empirical >= multiplier × fit. By default there is no relaxation;
only explicit `relax_if_fewer_than=50` mimics the one-time "halve both thresholds" of the project R wrapper script, and the effective thresholds and a relaxed flag are returned.
It does no differential testing itself and gives no p/q values. The automatic selection layer computes the real NB likelihood/LRT/BH separately.

### Categorical group NB DE and automatic selection

```python
from sctidy.trajectory.monocle2_differential import run_monocle2_differential_gene_test, select_monocle2_ordering_genes
stats = prepare_monocle2(counts, metadata, ordering_genes=None, min_cells=2)
selection = select_monocle2_ordering_genes(
    stats, cell_type_column='celltype', mean_expression_cutoff=0.1,
    dispersion_threshold_multiplier=1, max_variable_genes_for_de_test=2000,
    adjusted_p_value_cutoff=0.05)
result = fit_monocle2_trajectory(
    counts, metadata, ordering_genes=None, cell_type_column='celltype',
    min_cells=2, max_variable_genes_for_de_test=2000, random_seed=42)
# Standalone single-test API: sf is a barcode-indexed Series; trend accepts a scalar raw-rounded mean.
de = run_monocle2_differential_gene_test(counts, metadata, cell_type_column='celltype',
    size_factors=stats['size_factors'], dispersion_function=trend)
```

- Metadata and size factors are aligned by barcode; labels are never guessed by position. NA groups are rejected, and no cells are removed.
  String labels are treated as categorical; numbers must be an explicit pandas categorical, and unobserved categories do not count toward df.
- Checked first-hand in upstream `diff_test_helper` L25–42 and `calculate_NB_dispersion_hint` L558–574:
  alpha = `disp_func(mean(round(raw)))`; not the normalized mean, empirical dispersion or a maximum.
  The response is y=`round(raw/size_factor)` (relative_expression=True), otherwise y=`round(raw)`.
  Note that the rounded/raw order in preprocessing itself is different from this and must not be swapped for raw+offset.
  NumPy rint and R round both use ties-to-even; non-integers require explicit rounded_reference.
- The size r=1/alpha is fixed and shared by both models. The score of a single group is
  `r*sum(y-mu)/(mu*(r+mu))`, so the MLE for a positive mean is the arithmetic mean of y in that group; a zero-mean group reaches the boundary supremum as mu->0.
  The null is the overall mean. Comparing by NB log-likelihood, the combinatorial terms cancel,
  `LR=2*(logL_full-logL_null)`, df=actual number of groups−1, and p uses the chi-square survival function.
  This proof only applies to an equal-weight fixed-size categorical intercept model; general formulas/offset/IRLS/estimated size are not supported.
- Only an all-zero response gives LR=0, p=1 directly. When raw_rounded_mean=0 but the response is non-zero, the source hint is NULL, so the Poisson-limit likelihood with the VGAM default size=Inf is used and marked `source_default_size_infinite` (this is not a fallback for user alpha≤0). For an all-zero response the two models have the same supremum,
  and dispersion/size are not made up (both NA). A constant response gives LR=0. The alpha=0 Poisson limit for positive raw values is
  **not supported**; when alpha≤0, non-finite or no hint can be computed, p/q/LR stay NA with a short reason, and the algorithm is not switched.
  Only a tiny negative rounding error in LR may be clipped to 0; non-finite or clearly negative values cannot be evaluated.
- The returned DataFrame is indexed by gene_id and includes all tested candidate rows with LR/df/p_value/fdr/mean/
  raw_rounded_mean/dispersion/size/reason. BH is applied only over the full candidate set with successful finite p;
  failed NA rows do not take part but are kept. Significant genes are never filtered before correction. This is trajectory ordering selection, not patient-level research inference.
- Automatic selection: HVGs follow the row order of the original feature table; with fewer than 50, both thresholds are halved only once, with a warning and the effective values recorded.
  No HVG is an explicit failure; above the cap, genes are sorted by decreasing empirical dispersion with stable ties and the top cap genes are taken;
  the cap does not change the original HVG table. Genes with q < cutoff are selected; if none is significant, the **first 1000 in original HVG order** are taken.
  With a single group or when all tests are unavailable, a warning is given and all HVGs are used (the DE table stays NA); success is not falsely reported.
  An unavailable trend is an explicit failure; no usable genes after the transform or too few dimensions still raise clear errors in the original entry point.
- The `fit_monocle2_trajectory` result also contains `summary`, named as in R: `n_cells`, `n_genes`, `n_cell_types`
  (R `length(unique())`, NA counts as one type), `n_ordering_genes`. The R oracle
  (`tests/trajectory/test_monocle_trajectory_r_oracle.py`, monocle `diff_test_helper` epsilon 0.1->1e-12)
  checks HVG order, DE gene order, q values (rtol 1e-10), the ordering gene set and summary;
  the q differences at the R default epsilon=0.1 remain a documented limit and are not emulated.
- The runner returns the full original feature_stats, the full candidate differential_test, highly_variable_genes,
  ordering_selection (candidates/effective thresholds/policy/parameters), the actual ordering_genes and the existing cells/nodes/edges/seed.
  In explicit mode DE/HVG/selection are None; NA/0 in the original metadata are kept. No automatic saving.
  To freeze the preprocessing math, the automatic path first runs statistics-only and then calls the original transform with the selected genes (statistics are computed twice; no separate fit is created).

### Comparison evidence and explicit differences

The upstream DESCRIPTION 2.9.0
declares Artistic-2.0, and the license was read; this is an independent mathematical rewrite and the large framework was not copied. Reference SHA256:
- differential-expression: `7de1471c29da36134e91b354f17cd90138ce39baae044e2d22d32c2ae443f871`
- expr-models: `f2721efa86d01e07077be1e8a551e4977f4d51ceceff26243d33305683ba3a7d`
- project R wrapper script: `d754a0dc453bbef1f631caab18c45af5309ba14883970538cbe520e74daa5a7b`

With R 4.4.3 / VGAM 1.1.14, comparing 24 groupings covering 2/3 groups, relative TRUE/FALSE, half-even/zero groups/all-zero:
the maximum absolute difference between the analytic LR and VGAM with tightened epsilon=1e-10 is 3.92e-10.
Directly calling the real upstream helper (epsilon=.1) also compared responses/hints/BH: maximum p difference 0.018415, q difference 0.027622;
these come from the loose upstream iteration stopping rule, not from the same exact numerical result. Full VGAM equivalence is not claimed, and selection near thresholds may differ.
Python BH agrees with R p.adjust on the same p arrays for four full candidate sets. Boundary zero groups use the analytic supremum;
this does not reproduce the iterative behavior of finite log-link parameters, and the chi-square approximation is not guaranteed to be exactly calibrated for small samples or boundaries.

### Preprocessing references, license and validation scope

The Artistic-2.0 license and source file hashes were read first; then the math was rewritten independently, without copying large blocks of R.
Public references: `cole-trapnell-lab/monocle-release/master/R/{utils,expr_models,CellDataSet,methods-CellDataSet}.R`
and the order_cells reference. The upstream DESCRIPTION is 2.9.0,
while the comparison run in isolation used the original functions of monocle **2.34.0**; these two are not called one version.
The LICENSE URL of the public repository returns 404; the license statement was read from DESCRIPTION, and the full license text was read from the local R share/licenses/Artistic-2.0
with the evidence saved; no dependencies were installed or modified because of this.

`tests/trajectory/test_monocle2_preprocessing.py` covers independent hand calculations, sparse agreement, unchanged input, detection and filter alignment,
gene/cell permutations, invalid counts/IDs, real NA/0, explicit non-integers, budgets, HVG thresholds and real DDRTree/plotnine.draw.
An R synthetic fixture compared the original size factors, empirical values, Gamma/Cook, the final estimateDispersions trend and
summaries of log2/sample-SD scaling; no expression matrix files were saved. This is not a full R/VGAM equivalence validation.
You can run `examples/monocle2_trajectory_example.py`; no real research data, no automatic saving, no production R dependency.

## Entry point and input

```python
from sctidy.trajectory.monocle2_trajectory import order_monocle2_cells
result = order_monocle2_cells(
    ddrtree_result, metadata, cell_ids=barcodes_in_Z_column_order,
    root_cell="barcode",  # or root_state=integer State from the first ordering; the two are mutually exclusive
    reverse=False, max_memory_bytes=1024**3,
)
```

- `ddrtree_result` is a mapping containing `Z` (dimensions × cells), `Y` (dimensions × principal points) and
  `edges` (K−1 × 2, zero-based integer endpoints). It can consume the return value of the standalone `ddrtree()` directly.
  Only these three fields are needed; the squared distances in `stree` are not read to guess connections.
- **cell_ids must be given explicitly**, as a parameter or as a field of the same name in the result; if given in both places they must agree.
  Their order describes the Z columns; barcodes are never inferred from the metadata order.
- metadata is a DataFrame indexed by unique non-empty string barcodes; the barcode set must match exactly, and reordering is allowed.
  No rows are dropped, NA or 0 are not filtered, and the input is not modified. The output cell order is always the Z column order.
- Z/Y must be finite real values with consistent axes, at least two cells and two principal points; one and more dimensions are supported.
  Non-integer edges, negative endpoints, out-of-range values, duplicate edges, self-loops, cycles and non-trees are all rejected.
- The dense projection/cell distance matrix and the potential N×K lineage long table have a conservative memory pre-check and raise an error when over budget.
  This is an allocation estimate, not a hard RSS limit, and not a sparse/scalable ordering implementation.

## Source behavior that was read (do not replace it with arbitrary principal-point shortest paths)

Reference: public `cole-trapnell-lab/monocle-release/master/R/order_cells.R`:
`extract_ddrtree_ordering` L898, `select_root_cell` L961, `orderCells` L1063,
`project2MST` L1584, segment helper L1677.
SHA256 of the order_cells reference script:
`3b928527e1678242c6c111ca0d21e1f836f4b3a8b705631148e8024d4dc238c5`.
The DESCRIPTION of the same upstream master declares Version 2.9.0, License Artistic-2.0; the math was rewritten independently,
without vendoring or translating large blocks of the R implementation. The source bytes of the changing master are fixed by this hash; coverage of all Monocle2 versions is not claimed.

1. The nearest principal vertex uses the Euclidean distance from Z to Y; ties take the first index.
2. For each cell only the incident edges of the nearest vertex are checked. When the nearest vertex is a leaf, the cell is projected onto the **infinite line**,
   allowing alpha < 0 or > 1; for internal principal points the segment is truncated. Several projections at the same distance pick the first by neighbor index.
3. Euclidean distances are computed for all pairs of projected points P; the smallest **non-zero** distance is the offset,
   the offset is added to all off-diagonal distances, and then an MST is built on this complete cell graph.
   The real distance between coincident projections is still 0, but their ordering distance is the offset.
4. `extract_ddrtree_ordering` does a DFS on the input tree, and pseudotime accumulates parent edge distances.
   The global State counter starts at 1 and is increased by 1 for the currently visited node when the parent node has undirected degree > 2;
   **it is not one State per principal point, nor parent_state + 1**, and the global counter is not reset on backtracking.
5. **Graph switching in orderCells**: first the principal graph is ordered; after project2MST it switches to the cell MST,
   picks the first leaf cell corresponding to the nearest vertex of the principal root, uses a cell-graph diameter fallback if needed,
   and extracts the cell pseudotime again. On the first call, however, the final `State` takes **the State of the principal-graph ordering mapped through the nearest vertex**,
   not the State of the cell MST DFS; then the principal graph is restored. When root_state is given, the existing State is not rewritten.
   So in the source, not "all final fields come from the same cell graph".
6. The source choice for root_state uses the local Z-space MST diameter path of the existing State candidates.
   If the old root is in that State, the smallest old PT on the path is taken, otherwise the largest old PT, which is then mapped to a principal point.

## root / reroot and explicit deviations

- `root_cell` sets exactly the root of this **cell MST**, and that barcode gets PT=0; for the principal graph State / branch, its nearest
  principal vertex is the principal root. This is an intentional extension, since R does not expose an explicit root_cell, and it does not claim to be the biological starting point.
- With no root given, one endpoint of the principal graph's **diameter weighted by Euclidean edge length** is used, followed by the leaf-cell mapping strategy above;
  `reverse=True` selects the other principal-graph endpoint rather than `max(pt)-pt`. The diameter reproduces igraph `get.diameter`
  (monocle select_root_cell): source vertices are scanned in vertex order, Dijkstra accumulates from 1.0 (subtracted again at the end),
  the source vertex is replaced only when the eccentricity is strictly larger, and the path is source -> farthest point (ties take the smaller index).
  The graph root, the actual cell root and the strategy are all recorded. In some degenerate cases reverse can land on the same cell root, so biological reversal cannot be guaranteed.
- `root_state` is always based on **the default initial ordering of this call** and does not read the old State in metadata.
  After the root is chosen, this initial State is kept, with initial_State for traceability. To avoid ambiguous semantics, reverse cannot be used with an explicit root.
- To reroot, just call again on the same DDRTree result, without refitting; the implementation recomputes projections/MST and provides no cache object.
- The source fallback `cells_mapped_to_graph_root <- root_cell_idx`, which uses a principal-point index as a cell index, is not reproduced;
  when no leaf matches, the weighted cell diameter is used explicitly. The source fallback for root_state is ambiguous between cell-graph and principal-graph indices;
  this implementation also uses the explicit cell diameter instead of faking strict agreement.
- Undirected edge endpoints/row order are normalized; DFS neighbor indices are sorted; the cell MST directly calls python-igraph Prim
  (`Graph.Full(n).spanning_tree`, the same C routine as monocle `minimum.spanning.tree(graph.adjacency(...))`).
  Equal weights (for example projections onto the same principal point, all with the min-nonzero offset) are decided by the igraph heap; explicit zero-weight edges are kept as real edges.
  The R oracle (`tests/trajectory/test_monocle_trajectory_r_oracle.py`, 2026-11-22) feeds the R Z/Y/MST into
  `order_monocle2_cells`; Pseudotime (rtol 1e-10), State, root cell and branch points agree fully with R;
  end to end they also agree at the R number of DDRTree iterations (see DDRTREE.md). Renumbering nodes/cells at **equal-distance boundaries** can change projections, the MST and
  State boundaries, so unconditional permutation invariance is not promised; non-tie fixtures are compared by partition rather than by number.
- Zero-length principal edges stay connected. Source leaf line projection would divide by zero on a zero-length edge; here the point is explicitly projected to the endpoint with alpha=0, and the count is reported.
  The local root_state MST also keeps zero edges, unlike R adjacency, which drops zero-weight connections automatically.
- **If all projections coincide, the result is reported as not evaluable directly**: the source min(nonzero) is empty and degenerate; no epsilon or PT order is invented.

## Output contract: one named dict of multiple results, no automatic saving

- `cells`: the original metadata columns, plus `cell_id`, Z coordinates x/y (extra dimensions dim_3…),
  `Pseudotime`, `State`, `initial_State`, `cell_tree_State`, `branch`, `parent`,
  `projection_error`, `geometric_pseudotime`. State follows the source two-graph rule above; cell_tree_State is explicitly the DFS counter of the final cell graph.
- When metadata conflicts with generated fields, the original column is moved to `metadata:<column name>`; further conflicts keep adding the prefix,
  and `diagnostics.metadata_renames` records the mapping. Original NA, 0 and categorical columns are not overwritten and lost.
- `nodes` / `edges`: the **principal graph**, node IDs `Y_1…`, coordinates, degree, type, State recomputed from this call's principal root;
  edge source/target, real Euclidean length, branch segment. With root_state, nodes.State can differ from the kept initial State in cells.
- `projections`: barcode index, nearest_vertex, normalized source/target, **alpha without loss**,
  projected coordinates and perpendicular distance. alpha describes source->target and can be outside [0,1] under linear extension.
- `cell_tree`: source/target barcodes of the **projected cell MST**, real `length`,
  `ordering_distance=length+offset`. pseudotime accumulates the ordering distance along this tree;
  geometric_pseudotime is the sum of real lengths along the same path, never a principal-graph geodesic.
  PT is not normalized and keeps path units; the offset is added once for each edge passed, and can also affect cell ranks.
- `branches`: maximal segments of the principal graph with root/branch/leaf endpoints; branch identifies start/end;
  `cells.branch` is the topological segment where the projection lies; exact hits on the root/branch points use `junction:Y_*`.
  It is not an alias for terminal lineage, State or BEAM.
- `lineage_membership`: cell_id / terminal_node long table, based on **the far-end subtree of the principal-graph edge where the projection lies**;
  the root and branch points belong to all downstream terminal lineages, and a shared trunk can appear in several rows. This is membership, not copied expression data.
- `trajectory_graph`: roots of both graphs, the initial root, principal-graph branch points and terminals, connected components.
- `parameters` / `diagnostics`: root parameters, actual strategy, offset, memory estimate, degenerate counts, metadata renames,
  tie policy, known deviations and `r_strict_equivalence='not_claimed'`.

**The source algorithm risk must be kept**: the Euclidean projected cell MST can cross between spatially close neighboring principal-graph branches, creating shortcuts the principal graph does not have.
So the principal-graph branch/lineage and the cell pseudotime path do not always agree. This is an explicitly documented risk of the source method,
not a reason to "fix" PT by changing it to principal-point shortest paths; a separate fixture with close neighboring branches checks this case.

## Validation and downstream use

`tests/trajectory/test_monocle2_trajectory.py` rewrites the old four invalid tests; there is also a separate analytic fixture
`tests/trajectory/test_monocle2_ordering_reference.py`. Coverage: straight line/bifurcation/multifurcation, leaf extension/internal segments/incident limits,
duplicate nodes and projections, explicit root/initial State reroot, direction/non-tie node transforms, metadata reordering/conflicts and unchanged input,
invalid trees and values, memory budget, a real independent DDRTree synthetic end-to-end run and one existing plot.draw().

The runnable example `examples/monocle2_ordering_example.py` saves no files; it explicitly builds
`prepare_monocle_trajectory(coordinates, metadata, nodes=..., edges=...)` and then uses the existing plotting functions.
Passing the dedicated tests does not mean full strict R equivalence or a complete Monocle2.
The historical prototype notes in `docs/DDRTREE.md` cannot be used as instructions for the new API.
This module is inside the `sctidy` package (`pip install .`); no packaging or dependency changes are needed.

## Fixed-size NB natural spline trend and group models (new separate module)

```python
from sctidy.trajectory.monocle2_smooth import fit_monocle2_gene_trends, compare_monocle2_smooth_groups
# raw: gene × barcode DataFrame; metadata: barcode index, with pseudotime/group.
common = dict(size_factors=sf, dispersion_function=dispersion_trend, df=3)
trends = fit_monocle2_gene_trends(raw, metadata, **common)
overall = compare_monocle2_smooth_groups(raw, metadata, groupby='group',
                                       test='overall', **common)
interaction = compare_monocle2_smooth_groups(raw, metadata, groupby='group',
                                           test='interaction', **common)
# The user chooses outputs/saving; the interface writes no files and does not filter genes before BH.
stats = interaction['statistics']
selected = stats.loc[stats.fdr < .05]
```

### Three tests that must not be confused

- Trend: full `~sm.ns(PT,df=3)`, reduced `~1`.
- Overall group difference `test='overall'` (default): full `~sm.ns(PT,df=3)*group`,
  reduced `~sm.ns(PT,df=3)`; tests the group main effect and the interaction together.
- Interaction only `test='interaction'`: the same full, reduced `~sm.ns(PT,df=3)+group`;
  allows a constant log-scale group offset and tests only the curve-shape interaction. It is not an alias for the overall group difference.
- df is public and effective; default 3. All groups use **the same frozen** spline basis built on the pooled PT;
  knots are not chosen separately per group while claiming nesting. The real rank of the design matrices decides the LRT df, and column-space nesting of reduced is checked.
  Rank deficiency does not silently drop columns; too few cells/coverage, zero test df and non-nesting all keep NA/reason.

### Source model and numerical implementation

VGAM 1.1.14 `sm.ns` was actually read in the legacy R environment: the internal knots are df−1 type-7 quantiles,
each boundary is repeated 4 times to build a cubic B-spline; after dropping the first column, the full QR of the boundary second-derivative constraints gives the natural spline null space.
`NaturalSplineBasis` is an independent mathematical rewrite; coordinates and boundary predictions for df=1/3/4 were compared with an R fixture.
Duplicate knots/knots touching the boundary and fewer than df+1 distinct PT are explicitly not evaluable; no other smoother is used instead.
This is not an mgcv penalized/shrinkage GAM, and not a test wrapper around the existing Gaussian GAM/LOESS.

`fit_monocle2_fixed_size_nb_glm(X, y, size)` is the shared kernel for the next batch: unpenalized log link, fixed size,
Newton + backtracking with the full NB log likelihood, score and observed information;
QR orthogonalization of the design matrix only improves coordinate scaling and does not change the statistical model. There is no finite parameter upper bound and no clipping of fitted means;
both the score and the Newton step on the predicted linear scale are checked, so that a score tending to zero at the boundary is not misreported as a finite MLE.
Returns iterations, score norm, convergence flag, coefficients, training fitted values and the full loglik; on failure no fake coefficients are returned.

The response strictly follows the previous batch, `round(raw/size_factor)`; only `relative_expression=False` gives `round(raw)`;
it is not raw count + offset. The dispersion hint is strictly `dispersion_function(mean(round(raw)))`,
and per gene r=1/alpha is fixed and shared by full/reduced. alpha≤0 (including 0), non-finite values or an unavailable hint stay NA;
size=1 is not guessed and there is no switch to Poisson. Only when the raw-rounded mean=0 but the normalized response is non-zero is the source default size=Inf used,
recorded as `source_default_size_infinite`; the standalone kernel explicitly supports this Poisson limit.
For an all-zero response full/reduced have the same supremum, LR=0/p=1, prediction 0, size/alpha stay NA,
and `converged=False` does not falsely claim a finite-coefficient MLE. In group models, when one group is zero-only while other groups are non-zero,
the status is `zero_only_group_boundary` and LR/p/q are NA; the group and zero observations are not deleted, and the boundary chi-square is not treated as a normal success.
A constant positive response can be fitted. A negative LR within subtraction roundoff (`64*eps*(1+abs(full_LL)+abs(reduced_LL))`, as in the design test; for example identical groups) is set to 0 (p = 1, as R `lrtest`); a materially negative LR stays NA with `invalid_likelihood_ratio`.

### Input, output and plotnine

A count DataFrame carries its own IDs; a sparse matrix needs explicit unique string `gene_ids/cell_ids` and is densified gene by gene;
complex/bool/negative/NA/Inf values are rejected before any sparse float cast or duplicate summation.
Decimals are allowed only with explicit `count_mode='rounded_reference'`, NumPy/R ties-to-even.
metadata and a strictly positive sf Series are matched exactly by barcode set and reordered; the input is not modified;
missing PT/group/sf/counts are rejected, and cells with missing covariates are not silently removed; NA/0 in unrelated metadata are kept as they are.
Groups are strings or explicit categoricals; unused categories do not count as groups; numeric group labels are not secretly used as a slope.

Returns a named dict:
- `statistics`: all input genes, mean/raw_rounded_mean/dispersion/size/LR/df/p_value/fdr/reason,
  full/reduced convergence and loglik. BH is done after all successful finite p values; failed NA rows are kept.
- `predictions`: `gene_id/Pseudotime/group/fitted_mean` long table, the NB full-model predictions of this run,
  only within the training range; group predictions are further limited to each group's actual observed coverage. No extrapolation or confidence intervals.
- `observations`: `gene_id/cell_id/Pseudotime/group/raw_count/response` long table; real zeros are not removed.
- `models`: full/reduced parameters and diagnostics per gene; `basis`: frozen knots/boundary/QR transform;
  `design`: the actual full/reduced matrices and barcode order; `parameters/diagnostics` state the model and policies.

`examples/monocle2_smooth_example.py` runs both interfaces on synthetic counts/PT/groups,
uses `geom_point` plus `geom_line(data=result['predictions'])` to **actually draw** two figures and then closes them;
it does not use `geom_smooth` to refit a Gaussian and pass it off as the NB curve, and it does not save automatically.
Parameters can be taken directly from the trajectory result, without building another workflow:

```python
p = trajectory['preprocessing']
coef = trajectory['dispersion_fit']['coefficients']  # check status=='ok' first
dispersion_trend = lambda mean: coef['asymptDisp'] + coef['extraPois']/mean
raw = p['counts']  # if it is an ndarray, build a DataFrame with the IDs below first
# Sparse path; the DataFrame path does not pass IDs again.
r = fit_monocle2_gene_trends(raw, trajectory['cells'],
    gene_ids=p['gene_ids'], cell_ids=p['cell_ids'],
    size_factors=trajectory['size_factors'], dispersion_function=dispersion_trend)
```

### Validation scope, license and limits for the next batch

Synthetic data only; R 4.4.3/VGAM 1.1.14
was used offline as a reference, with no production R dependency. Maximum error of df=1/3/4 basis / boundary prediction is about 1.8e−15;
in tight-tolerance epsilon=1e−12 VGAM comparisons covering nonlinear trends, two groups without / with interaction and unequal coverage,
the maximum LR error is about 1.1e−12 and the maximum difference in training fitted mean is 4.83e−7. The original epsilon=.1 was compared separately:
maximum LR difference 0.04471, maximum interaction p difference 0.010805; strict VGAM/mgcv equivalence is not claimed.
The upstream fit_model_helper fallback that switches family after failure is not reproduced; this interface gives explicit NA on failure.

Independent mathematical rewrite, without vendoring the R framework. The full Artistic-2.0 text was read; reference URLs:
- https://github.com/cole-trapnell-lab/monocle-release/blob/master/R/differential_expression.R
- https://github.com/cole-trapnell-lab/monocle-release/blob/master/R/expr_models.R
- https://github.com/cole-trapnell-lab/monocle-release/blob/master/R/BEAM.R (only as a reference for the next batch's interface)
- https://cran.r-project.org/src/contrib/Archive/VGAM/VGAM_1.1-14.tar.gz (the actual functions were read from the installed package)

SHA256 of the local sources read: differential `7de1471c29da36134e91b354f17cd90138ce39baae044e2d22d32c2ae443f871`,
expr `f2721efa86d01e07077be1e8a551e4977f4d51ceceff26243d33305683ba3a7d`,
BEAM `5e856ded8359608aa45e6adc05c3107d0ea6dd138d4fe340638603747f96906a`.
The actual `sm.ns` printout (including runtime bytecode addresses of the package, so not a stable upstream file hash) is kept in local validation evidence (not shipped with the package);
the semantic source is also stored as a body hash with the bytecode removed, see SOURCES.md.
Here **BEAM is not implemented**, nor branch selection / progenitor duplication / reweighting, arbitrary formulas, patient random effects or a full CellDataSet.
Chi-square and BH are cell-level model inference and are not guaranteed to be exactly calibrated for small samples, boundaries or tests after trajectory selection.

## BEAM follow-up batch: source-style branch construction + NB natural spline LRT

"BEAM is not implemented" in the previous section refers to the smooth batch; this section is the later separate follow-up implementation, which did not modify any smooth, DDRTree, ordering or DE algorithm.

```python
from sctidy.trajectory.monocle2_beam import build_monocle2_branch_dataset, run_monocle2_branch_test
# trajectory is an existing order_monocle2_cells or fit_monocle2_trajectory result
branch_data = build_monocle2_branch_dataset(
    trajectory, counts, size_factors=size_factors,
    branch_point="Y_3", progenitor_method="duplicate",
    branch_labels=["fate_A", "fate_B"], stretch=True,
)
statistics = run_monocle2_branch_test(branch_data, dispersion_function=lambda mean: a + b / mean)
predictions = statistics.attrs["beam_details"]["predictions"]
```

- `run_monocle2_branch_test` (the counterpart of R `BEAM`) is the only test implementation. It returns a DataFrame for all genes,
  with LR/df/p_value/fdr, hint, the loglik of both models, convergence and a short reason; models, designs and predictions are in explicit attrs.
  No S4, no automatic saving, no trajectory refit and no automatic re-rooting. Call the explicit dataset entry point first to avoid hidden duplication.
- A runner result can be passed directly to the dataset: when counts are omitted, the **detection-filtered** counts, IDs and sf in preprocessing are used.
  When raw counts are passed explicitly, all given rows are tested, including undetected genes; this module does no extra detection/filtering.
  dispersion_function must be given explicitly; when the runner fit succeeded, asymptDisp and extraPois can be taken from
  `trajectory['dispersion_fit']['coefficients']` to form `a+b/mean`;
  the original per-gene alpha is not reused. A failed trend cannot be replaced by a fake default alpha.
- branch_point accepts a **1-based ordinal or node ID** local to this implementation; the lookup table is
  `branch_data['topology']['branch_points']`, and the numbering is not claimed to match R or another fit.
  It is **mutually exclusive** with branch_states; when both are omitted, ordinal 1 is used. The branch direction follows the existing principal_root.
- Point mode removes the junction, finds the two components that do not contain the root, and adds the root->junction path to each.
  Progenitors are the intersection of the cell sets of the two paths, **including cells whose nearest_vertex maps to the junction**;
  projected cell_tree or lineage_membership shortcuts are not used in place of the source principal-tree membership.
  A three-way downstream branching is explicitly rejected, and the third branch is not merged into another; in point mode each downstream component may contain deeper branches.
- branch_states mode takes, for each State in original cell order, the first terminal leaf mapped to degree one,
  takes the root path as in the source, selects only the nearest_vertex cells of that path, and actually checks that the two different leaves share the same binary branch point.
  Unknown State, a single branch, non-terminal State and three-way branching are all rejected. The labels order corresponds one-to-one to the selected paths; labels are not guessed from expression/categories.
- Upstream, the root is the first principal leaf mapped within the State that contains the root cell. This implementation checks that it equals the existing
  principal_root and that the root is a leaf; otherwise it is explicitly rejected. If the ordering layer kept the initial State, this limit can be triggered.
- duplicate splits into blocks by path 1, path 2; each block first has all progenitors, then the non-shared cells of that branch. raw, sf and all metadata are copied,
  with an `original_cell_id` mapping and unit `beam_weight`; repeated original barcodes are not treated as biological replicates. When a generated ID conflicts with an original barcode, a prefix is added.
  sequential_split assigns shared cells alternately after a stable sort by PT, and **also** copies the lowest-PT root to the second branch;
  it is not a random half and not copying only the junction.
- stretch anchor=max(common PT); the maximum PT of the two paths are M_i, and the common M=max(M_i):
  distal PT=(PT-anchor)*(M-anchor)/(M_i-anchor)+anchor, then the PT of all selected cells is multiplied by 100/M.
  **The root PT is not subtracted**; a non-zero start does not become zero. The original `Pseudotime` is kept untouched, and the model reads only `beam_pseudotime`.
  No progenitors, no terminal-branch cells, M_i<=anchor and non-finite values are explicitly rejected. The original State / root are not changed.
- Returns a native named dict: CSR counts, full metadata, size_factors, gene_ids/cell_ids,
  original_cell_mapping, topology (paths / branch points / progenitors), parameters (actual parameters / anchor / maxima) and diagnostics.
  Input metadata columns named Branch, original_cell_id, beam_pseudotime or beam_weight are renamed with a metadata: prefix and recorded.
- After construction it calls the validated public smooth group interface, **full ~sm.ns(PT,df=3)*Branch, reduced ~sm.ns(PT,df=3)**,
  which includes the Branch main effect + interaction, never interaction-only. response=round(raw/sf),
  and per gene hint=dispersion_function(mean(round(duplicated raw))). BH comes before significance filtering.
  The all-zero boundary of the shared kernel returns LR=0/p=1 and records the reason; genes that cannot be fitted keep NA and a reason.
- `identify_monocle2_branch_genes(..., state_values=[s1,s2], branch_point=...)` returns
  gene/mean_group1/mean_group2/log2_fc/fdr/preferred_group/significant/color_group.
  The raw/sf means and pseudocount of the original cells describe the two selected States; q comes from an independent branch-point duplicate BEAM;
  the two sources are deliberately separate, and State is not silently turned into the BEAM path choice. Defaults are pseudocount=.1, FC=1.5, q=.01, with strict inequalities.
  Since 2026-11-22 this is ported from the R code of `compare_monocle2_groups.R`: `state_column` is matched by R `as.character` equality;
  when `genes` is given, the branch dataset is first restricted to these rows (unique, present, in requested order), and BH is done only within this subset;
  fit failures (`run_monocle2_branch_test` itself still gives NA) are recorded in this wrapper as fdr=1 by the monocle FAIL convention (R qval=1),
  and the failed genes and reasons are in attrs `failed_genes`/`failure_reasons`. See the R comparison section at the end.
- Independent mathematical rewrite; source BEAM.R SHA256
  `5e856ded8359608aa45e6adc05c3107d0ea6dd138d4fe340638603747f96906a`,
  https://github.com/cole-trapnell-lab/monocle-release/blob/master/R/BEAM.R , Artistic-2.0.
  The R framework was not ported, and calABCs/calILRs / heatmaps / arbitrary formulas / patient-level inference are not extended here.

### Measurements and limits

The comparison ran the actual
`monocle::buildBranchCellDataSet`, changing only `nei` to `.nei` in a local copy of the function.
For the four combinations duplicate/sequential_split × stretch on/off, counts, barcodes, original IDs, Branch and State agree fully;
PT tolerance 1e-13, sf CSV serialization tolerance 1e-14. Forward and reverse State paths were also tested.
The original call to the actual `branchTest` failed because of igraph's deprecated nei; after injecting the compatible builder through a local environment it succeeded,
and its p/q agree fully with the default VGAM comparison. Between VGAM epsilon=1e-12 and Python, the maximum loglik difference of the full/reduced models is
6.83e-13, the maximum LR difference 1.68e-13, and the maximum p/q difference 2.66e-14; at the source default epsilon=.1 the maximum p difference is .05160 and
the maximum q difference .01676, recorded separately; **value-by-value R equivalence at the default tolerance is not claimed**.
The existing dedicated tests and 164 regression tests from earlier batches passed; synthetic raw -> existing ordering output -> real branch construction -> NB -> plotnine draw
is in `examples/monocle2_beam_example.py`.
Duplication is part of the source model construction, not independent biological replication; LR/BH after pseudotime selection do not automatically gain a patient/sample-level causal interpretation.

## Branch descriptors, dynamic heatmaps and hierarchical modules (branch extensions follow-up batch)

The new modules `trajectory/monocle2_branch_metrics.py` and `trajectory/monocle2_heatmap.py` use the existing NB models separately;
smooth/BEAM/DDRTree/order/DE/GAM were not modified, and S4 or arbitrary formula/family were not extended.
This section is **descriptors and visualization**, not a new significance test; genes must be given explicitly by the caller,
and no significant set is chosen from non-existent p values or automatic thresholds. No interface saves files.

```python
from sctidy.trajectory.monocle2_branch_metrics import (
    calculate_monocle2_abcs, calculate_monocle2_ilrs,
    detect_monocle2_bifurcation_points,
)
from sctidy.trajectory.monocle2_heatmap import (
    prepare_monocle2_pseudotime_heatmap, prepare_monocle2_branched_heatmap,
    plot_monocle2_heatmap,
)
# statistics is an existing run_monocle2_branch_test(branch_data, dispersion_function=...) DataFrame.
# All three entry points can reuse statistics or statistics.attrs['beam_details'] without refitting.
abc = calculate_monocle2_abcs(statistics, n_grid_points=5000)
ilrs = calculate_monocle2_ilrs(statistics, n_grid_points=100, limit=3)
# anchor must be in beam_pseudotime model units, not the original PT or a column number.
m = branch_data['metadata']
anchor = m.loc[m.original_cell_id.isin(
    branch_data['topology']['common_ancestor_cells']), 'beam_pseudotime'].max()
times = detect_monocle2_bifurcation_points(ilrs, threshold=.1,
    return_cross_point=False, detect_all=True, ancestor_anchor=anchor)
branched = prepare_monocle2_branched_heatmap(statistics, genes=selected_gene_ids,
    ancestor_anchor=anchor, n_clusters=6)
p = plot_monocle2_heatmap(branched)
# p.draw() is the caller's choice; prepare does not plot and plot does not save.

# You can also pass branch_data + dispersion_function, or reuse an earlier ungrouped trend result.
pt = prepare_monocle2_pseudotime_heatmap(trend_result, genes=selected_gene_ids)
# Raw counts path:
pt = prepare_monocle2_pseudotime_heatmap(counts, metadata,
    genes=selected_gene_ids, size_factors=sf, dispersion_function=trend,
    relative_expression=True, count_mode='integer', n_grid_points=100)
```

### Both branches must use the same real PT grid; reference extrapolation is an explicit choice

- Default `mode='observed'`: the shared observed coverage `[max(min_i), min(max_i)]`;
  both branches are predicted on **the same** grid, and evenly spaced grids of each branch are not subtracted by position. A strictly increasing
  numeric `grid` can be given to override the default num; 0 is a valid PT and is not lost for being falsy. No positive shared coverage raises an error.
- `mode='reference'`: explicitly mimics the `0..max(PT)` grid of R quantification,
  starting at 0 even when the observed minimum>0; the frozen natural spline is **extended linearly in its basis** using the boundary derivatives,
  and the mean is then obtained through the NB log-link exp, not by extending the mean linearly. The range and the out-of-range direction of each branch are recorded in diagnostics.
  The internal prediction helper of the new module rebuilds the existing basis parameters and does not change the existing `NaturalSplineBasis.transform` default of refusing extrapolation.
- `branches=[original second label, original first label]` can swap the order; the original group coding is still used in the design matrix, and the sign corresponds strictly to the labels.
  The default order follows the model `group_levels`, not inferred from gene expression or alphabetical order.
- A prediction long table with `gene_id/group/Pseudotime/fitted_mean` is also accepted as explicit curve input:
  piecewise linear interpolation within the shared coverage, NA kept, duplicate gene/branch/PT rejected; this is not refitting NB.
  Reference extrapolation accepts only real models/basis; natural boundaries cannot be invented from a long table.
- `calculate_monocle2_abcs()` returns a DataFrame: `signed_abc` is the round(3) trapezoidal integral of A−B;
  `signed_abc_unrounded` keeps the unrounded value, and `signed_abc_pt_units` is always the integral in real PT units.
  **R ABC is not an absolute area**; R fixes `100/(num-1)`; reference uses a total width of 100, observed uses the real dx.
  `absolute_abc` is an extra, explicitly named "trapezoidal area of the sampled absolute difference", not calABCs; when a zero crossing lies inside a grid interval
  it is a grid approximation, not the analytic absolute area. A non-uniform reference grid uses the real intervals rescaled to a total width of 100; this is not claimed to be an original R non-uniform interface.
- `calculate_monocle2_ilrs()` returns a named dict: `raw_ilr=log2((A+1)/(B+1))`,
  `clipped_ilr=clip(raw, ±limit)`, `branch_a/branch_b`, `raw_divergence=A−B`,
  `normalized_divergence`, `normalized_ilr`, `diagnostics`. All are geneID×PT matrices.
  In the source, the denominator of the normalized ILR is actually rowMax(abs(log2((A+.1)/(B+.1)))), while the numerator is the clipped ILR;
  this implementation keeps these different pseudocount semantics as they are. An all-zero/all-missing denominator stays NA; it is not divided by 0 to fake a 0.
- `output_type='after_bifurcation'` takes the subset where the actual `grid >= ancestor_anchor`; dataset input can take the anchor automatically
  from the model PT of common_ancestor_cells, while reusing details requires an explicit anchor.
  The source R mixes indices of the original cds and the duplicated cds, and `[, bif_index:100] <- whole_matrix` does not subset correctly;
  **this bug is deliberately not copied**, and column numbers are not presented as observed PT.

### The bifurcation point is not the first threshold crossing

`detect_monocle2_bifurcation_points()` defaults to `return_cross_point=True, detect_all=True, threshold=.1`.
Input is an ILR result dict (the clipped values are used) or a gene × numeric real PT DataFrame.

1. Find the maximum abs(ILR) of the whole row; tied peaks take the **earliest** one, marked tied_peak.
2. Find the **last** interval with `x[i]*x[i+1]<=0` and i before the peak.
   When returning the crossing, the **left-end grid PT** of that interval is taken, as in the source; no interpolated zero-crossing time is invented.
3. Threshold mode looks only in that crossing->peak segment for the earliest `abs(ILR)>threshold`,
   not the first threshold crossing over the whole trajectory; when the threshold is not reached and detect_all=True, the peak is reported and marked fallback.
   When a value only equals the threshold without strictly exceeding it, the source takes max of an empty set and gets −Inf; this implementation returns NA/reason.
4. No pre-peak crossing (including all zeros, a peak at the start, or the same sign throughout) gives NA; the source `all(empty)` here also excludes it.
   With partial NA, R max/if raise an error; this implementation keeps NA/reason for that gene without affecting other genes; all-missing likewise.
5. Returns the actual `Pseudotime` and a separate `direction` (cross mode sign(sum of whole row), threshold mode sign(sum of segment)),
   plus `peak_time/cross_time/tied_peak/reason`. `signed_source_index` only helps check the signed 1-based column index of R;
   the actual time never encodes the branch in its sign, so PT=0 does not conflict with branch direction.
   The source Inf for no threshold crossing with detect_all=False is converted to an unavailable NA; no finite bifurcation point is faked.
   ancestor_anchor can be given to cut off the progenitor interval first and then run the whole algorithm.

### Heatmaps: compute first, real hierarchical clustering, then plotnine plotting

prepare returns `matrix` (already in tree leaf order), `long_data`, `gene_modules` (geneID as the unique key),
`row_order/column_metadata/diagnostics`, and also `smoothed_matrix/transformed_matrix/linkage/row_distance`.

- NB trends use fixed size, the frozen natural spline and log link; the counts path first selects sparse rows by genes,
  then densifies gene by gene; response/hint are not replaced with another Gaussian smoother or raw+offset. The source default is relative_expression=True;
  the pseudotime counts path explicitly supports False, the unit is recorded as normalized/raw, and the input is not changed.
- The default normalization is **log10(predicted mean + 1)**, row-centered and divided by the **sample SD ddof=1**,
  clipped to [-3,3]; `pseudocount/scale_min/scale_max` take effect explicitly.
  The source VST was read but is **not implemented**; a fake VST is not accepted and there is no silent fallback; general family/VST are not implemented yet.
- allmissing, partial missing, zero and constant (including constant within numerical precision) each get a reason in row_diagnostics;
  NaN is not filled with 0 and passed off as a valid dynamic row. Failed rows do not affect other genes; when no row is usable, prepare still returns a traceable empty result, and plot raises a clear error.
- The distance is strictly clipped row Pearson `(1-cor)/2`; the default ward.D2 corresponds to the SciPy Ward squared-distance update;
  complete/average/single are supported; the module uses real linkage + cut_tree rather than grouping by maximum expression.
  n_clusters is capped at the number of valid genes; equivalent rotations / distance ties of R/SciPy trees do not guarantee the same leaf order.
  cluster_rows=False keeps the input genes order and does not fake modules (module NA).
- geneIDs must be unique; symbols are an optional geneID-indexed Series that may repeat, with missing values falling back to the ID;
  symbols are not used as matrix keys, so duplicate symbols do not lose genes.
- The branched matrix follows the actual source `A[::-1] + B`: left side from the A terminal branch -> progenitors, right half progenitors -> B terminal branch;
  **the source actually keeps the shared progenitor curve on both sides**, rather than joining a single ancestor copy or averaging the curves first.
  column_metadata stores branch/PT/region for each column; Pre-branch is computed from the real PT<=anchor;
  the source annotation, which uses floor(ancestorPT) as a column count, has off-by-one / non-100-scale problems, and this is explicitly corrected here.
- plot returns a real plotnine `geom_tile` figure, with horizontal lines between modules, branch / progenitor boundaries and real branch/PT axis labels;
  it does not copy the R pheatmap renderer or dendrogram layout. No automatic saving; draw is controlled by the caller.

### Comparison evidence, R default fit differences and limits

The comparison script `reference.R` actually ran the specified source
calABCs/calILRs/detectBifurcationPoint and both heatmaps; a local builder copy only changed nei to .nei,
and the real results of genSmoothCurves/pheatmap were captured through a local environment, with no changes to the shared R namespace.
`compare.py` uses the R curves as independent input to check post-processing: ABC round3 agrees fully, the maximum ILR difference is about 8.44e-15,
normalized/divergence maximum difference about 1.14e-13; maximum difference of both row scales 4.27e-14, hclust heights within 1.34e-15,
and cutree pairwise membership agrees. For bifurcation points, 5 source cases × 4 parameter combinations give the same signed indices, with the actual PT mapped separately.
This does not mean the NB fits are identical: `compare_models.py` actually re-estimates the models from the Python NB and compares with the source VGAM default
loose tolerance epsilon=.1: maximum ILR difference .13053, maximum ABC difference 127.494 (cumulative, with reference width 100),
maximum branched row z-score difference .08809; the numerical differences are explicitly kept, and full R equivalence is not claimed.

Reference file SHA256: BEAM `5e856ded8359608aa45e6adc05c3107d0ea6dd138d4fe340638603747f96906a`;
plotting `a13f5c0667e9b4e369ef3d9aa48668c8024bd428fdf4b3852408d42c6ee42ed8`;
installed vstExprs `20dc4513551743c06742a7493c7c28decf2a59d189bf9ea970342af7e08223b5`.
Independent mathematical rewrite under the Artistic-2.0 license that was already read; the full R framework is not ported.
The examples `examples/monocle2_branch_metrics_example.py` and
`examples/monocle2_heatmap_example.py` chain the existing trajectory/BEAM, ABC/ILR/bifurcation points and both plots.

## General formula model follow-up batch (separate module; the historical algorithms above are unchanged)

`trajectory/monocle2_models.py` provides `fit_monocle2_models`, `predict_monocle2_models` and
`run_monocle2_model_tests`, instead of dressing up the fixed `~group` interface of the old DE as arbitrary formulas.
This section extends the scope notes of the earlier batches; it does not change old interfaces, S4, dependencies or the existing plotting algorithms.

```python
from sctidy.trajectory.monocle2_models import fit_monocle2_models, predict_monocle2_models, run_monocle2_model_tests
fit = fit_monocle2_models(expression, metadata,
    '~ ns(pt,df=3)*branch+batch+nuisance', family='nb_fixed', size=4,
    relative_expression=False)
prediction = predict_monocle2_models(fit, newdata)
table = run_monocle2_model_tests(expression, metadata,
    '~ ns(pt,df=3)*branch+batch+nuisance', '~ ns(pt,df=3)+branch+batch+nuisance',
    family='nb_fixed', size=4, relative_expression=False)
```

### Formulas, indexing, memory and results

- One-sided Python/patsy formulas, supporting intercept, `0`/`-1` to remove the intercept, continuous/categorical covariates and `+ : *`.
  Numeric categories need explicit `C(code)` or pandas categorical; invalid column names need explicit `Q("column name")`.
  Only existing columns, `C()`, `Q()` and `ns(column,df=positive integer)` are allowed; the formula is passed to patsy only after AST validation,
  and arbitrary attributes, indexing, external functions, open globals, `I()`, random effects and R expressions are rejected.
  This is not a compatibility layer for arbitrary R formulas; R `sm.ns` corresponds to the explicit `ns` here, which is not a penalized GAM.
- `ns` reuses the validated VGAM natural spline basis; the training DesignInfo freezes knots, boundaries and categorical levels.
  Prediction outside the boundary is rejected by default; only `allow_extrapolation=True` extends linearly with the boundary first derivative.
  The old smooth defaults and algorithm are unchanged; prediction does not re-estimate the basis, does not turn unknown categories into the baseline and does not silently drop NA.
  Retained unused categorical levels can cause rank deficiency; this returns an explicit failure rather than hiding dropped columns.
- Input is a gene×cell DataFrame or sparse + explicit IDs; the ID sets of metadata/size_factors/trials must match exactly,
  are reordered to the original cell order, and the input is not modified. Both dense and sparse reject bool, complex and non-finite values; the original sparse dtype/data
  are checked before float conversion, and finiteness is checked again after canonicalization, so that a lost imaginary part or bool converted to 0/1 is not accepted by mistake.
  Sparse matrices are densified gene by gene only, and no all-gene training fitted matrix is kept.
  `max_dense_bytes` checks the single gene, design, coefficient table and explicit prediction output; it is a per-stage allocation budget, not a hard RSS limit,
  and large predictions should be split into batches by the caller. Each model keeps only coefficients and diagnostics.
- fit returns a named dict `models/coefficients/statistics/design/metadata/parameters`;
  design contains the frozen DesignInfo, the original design matrix and rank. prediction is a DataFrame in original gene order × newdata sample order;
  `response_type='link'` explicitly requests the linear predictor; failed genes are still NA.
- test gives one row per gene with LR/df/p/q, full/reduced loglik, parameter counts and failure reasons; rank, column-space nesting and
  a positive rank difference are checked before fitting. `return_detail=True` explicitly returns the full/reduced fits.
  BH is computed over all successful candidates before the optional `fdr_cutoff` is applied; failed genes are not dropped by default.
  The input accepts only one shared family/response; NB and Poisson, or different response models, cannot be mixed into one LRT.

### Supported families and source response semantics

| family | Fitted response/link | Nuisance and boundaries |
|---|---|---|
| `nb_fixed` | `round(raw/sf)` / log; relative_expression=False gives round(raw) | needs an explicit positive finite size or dispersion_function; hint at mean(round(raw)); family is not changed |
| `nb_estimated` | same as NB; independent ML size per gene and per hypothesis | profile log(size) search in [-12,18]; hitting the search bound or the Poisson limit gives NA/reason, no fake finite size is returned |
| `gaussian` | original values / identity; no round, no sf | sigma²=RSS/n (ML, not REML); zero residuals are a boundary failure |
| `binomial` | binary, or integer successes in the expression matrix plus explicit cell-indexed trials / logit | returns probability; counts are not thresholded, no round, no sf; LP checks complete/quasi-separation |
| `poisson` | explicit non-negative integer raw / log; no automatic round, no sf | an intentional extension; equivalence with the arbitrary-family path of the source helper is not claimed |
| `tobit` | left-censored Gaussian ML of log10(original expression) | needs an explicit finite log10 censor_limit; raw<=10^limit (including 0) is censored; stable logcdf |

The Gaussian/Tobit sigma and the estimated NB size each take one nuisance parameter, estimated by ML separately under H0/H1;
the LRT df is the difference in parameter counts (equal nuisance counts cancel); sigma/size are not fixed and shared.
Tobit zeros do not take log0; the source helper takes log10(0) directly and gets -Inf, while here they map to an explicit finite detection limit,
so only a reference that chooses the same detection limit and correct censoring flags can be compared.
The Tobit response is `10**latent_log10_location`, not the mean of censored observations and not the lognormal arithmetic mean;
sigma is on the log10 scale. Returning probabilities for binomial intentionally corrects the clearly unreasonable `10**pred` branch of the source responseMatrix.
The source fallback that switches family after failure is not reproduced; all-zero, all-censored, all-constant zero sigma, separation and infinite size profiles
keep NA/diagnostics, without faking precision or switching models. All-zero responses for fixed NB/Poisson are handled before the dispersion hint is called,
recording `all_zero_boundary` and `boundary_loglik=0` (both hypotheses have the same supremum 0), but there is no finite-coefficient MLE,
so this interface still keeps LRT/p/q as NA; alpha/size are not invented. Gaussian/Tobit zero sigma is not converted to p=1.
When the hint of a non-zero gene raises ValueError/ArithmeticError (including division by zero, overflow) or returns an invalid scalar/NaN/Inf,
only that gene becomes `invalid_dispersion_hint`, NA/reason, and the other successful candidates still get full BH; no default size is provided,
and SyntaxError, TypeError, RuntimeError or KeyboardInterrupt are not swallowed.
There are no standard errors/random effects/guarantees of independent patient replicates.
Cell-level chi-square/BH, after trajectory selection and at boundaries, do not automatically gain exact calibration or an interpretation as biological replicates.

### References and execution evidence

The comparison script `reference.R` actually called
VGAM, glm, lm and survival::survreg Gaussian left-censored MLE; `check_reference.py` compares tight-tolerance
loglik, fitted values, LR, df and BH, and lists the epsilon=.1 differences separately. No real data, no production R runtime dependency.
The sources are the local expr_models/differential_expression references (Artistic-2.0), with independent math and calls to established small tools;
the VGAM framework was not copied. The example `examples/monocle2_models_example.py` goes multi-covariate + pseudotime branch group
model -> predict -> plotnine.draw, without building a new workflow or saving the fit or figures automatically.

## VST, covariate residualization and non-trajectory representations (reduction batch)

`trajectory/monocle2_reduction.py` provides three entry points (no R/S4 runtime dependency):

```python
from sctidy.trajectory.monocle2_reduction import (
    variance_stabilize_monocle2_expression,
    prepare_monocle2_expression, reduce_monocle2_dimension,
)
p = prepare_monocle2_expression(
    counts, metadata, size_factors=size_factors, genes=ordering_genes,
    normalization_method='VST', asympt_disp=0.2, extra_pois=0.8,
    residual_formula='~C(batch)+continuous_covariate', scaling=True,
)
r = reduce_monocle2_dimension(p, method='ICA', random_seed=42, max_iter=1000)
# r['embedding']: cells x components; no principal graph.
```

counts are a genes x cells DataFrame, or sparse with explicit gene_ids/cell_ids; bool, complex,
object, NA and negative values are rejected; finite non-negative fractional counts are allowed (no implicit rounding). The original counts/metadata are not modified.
The metadata barcode set must be exactly the same and is reordered to the expression column order; only the explicitly selected genes are densified,
keeping the source gene order. The budget is a conservative estimate of working arrays, not a hard RSS limit; SVD/backend temporary allocations can raise the peak.
size factors/dispersion are not estimated automatically: fitted values must be passed. normalization_method is only the NB count-scale
log/none/VST(vstExprs); it is not a dispatcher for Tobit/binomial/gaussian.

VST uses the full source formula `log2((1+b+2*a*q+2*sqrt(a*q*(1+b+a*q)))/(4*a))`,
a=asympt_disp>0, b=extra_pois>=0; an asinh that differs by a constant is not passed off as the same values.
The standalone VST by default does raw/sf followed by ties-to-even round; the `expression_matrix=True` path does no sf and no round,
and rejects an extra sf; VST inside prepare does not round by default. log=log2((raw/sf or raw)+pseudocount),
none=raw/sf+pseudocount. Default pseudocount=1; explicit None gives 1 for log and 0 otherwise.
VST ignores pseudo/relative and none ignores relative, as in the source; Python log respects relative, while
the actual installed reduceDimension does not forward this flag to normalize_expr_data, which is an explicit source quirk.

The stage order is normalization, initial zero-variance filtering, residualization, optional row sample-SD (ddof=1) scaling, non-finite filtering;
`dropped_genes` keeps the reasons. Non-finite values from normalization are marked early to avoid NA contaminating the design, and VST overflow is rejected directly.
Residualization shares the safe design builder of the general models (C/Q/ns, addition/subtraction/interactions, continuous covariates) and does not call family fits.
It returns `Y-beta_nonintercept@X_nonintercept.T`, keeping only the column actually named Intercept; a formula without intercept removes all columns,
so the first variable is not dropped by mistake. Rank-deficient/NA/saturated designs raise an error directly; the source practice of filling NA beta with 0 is not copied. scaling=True centers again;
to keep the intercept level for inspection, use scaling=False. Returns design, coefficients, original IDs, parameters and diagnostics.

ICA uses the established sklearn FastICA, explicitly whitening by 1/n after sample-SD gene standardization; the source row.norm default is True
and can be overridden; parallel/deflation, logcosh/exp, alpha, max_iter/tol and seed can be overridden.
A dense exact SVD replaces the source irlba; requests above the numerical rank are rejected rather than reducing the dimension / switching to PCA.
W is k x k, K/A are genes x k, and S is k x cells; strictly following the installed reduceDimension,
S=W@K.T@FM is computed, **not** the helper scores after centering and standardization. Also returned are helper_scores, center, gene_scale and
reconstruction_mixing (helper_scores@mixing.T is the rank-k reconstruction of the standardized centered input).
The source A=K@inv(W) is kept separately and must not be used as the helper reconstruction. Component signs/permutation are not fixed; non-convergence is explicit,
converged=False/warnings, never a PCA fallback. Default seed 42, source set.seed 2016; both are recorded explicitly.

PCA is an explicit auxiliary representation and is not claimed to be the separate upstream PCA reduceDimension branch; sample-SD standardization/full SVD.
The standardized PCA before tSNE actually uses n_dims=min(requested,min(shape)-1), and the actual number is returned in diagnostics.
sklearn TSNE and Rtsne are not bitwise equivalent in initialization, learning-rate definition and early exaggeration/stopping;
the seed is passed to the backend, n_jobs=1; perplexity is not silently lowered; 0<perplexity<=(n_cells-1)/3 and max_iter>=250 are required.
Representation results have principal_graph=None and cannot be used for DDRTree ordering/BEAM.
SimplePPT/L1-graph/SGL-tree appear in the R parameters but have no body branch, so they are explicitly rejected; DDRTree uses the original entry point.

The old `fit_monocle2_trajectory` only adds opt-in forwarding of normalization_method/residual_formula/asympt_disp/extra_pois;
the default log/no-residual path is unchanged, and the real DDRTree/ordering algorithm was not modified.
Opt-in first runs the old statistics-only step and then the new transform, so that pre-filtering with the old log does not wrongly remove VST genes.
Without explicit VST coefficients it tries the real coefficients of the old dispersion_fit; when that fit failed, no substitute is faked.

**ICA PQ ordering was not implemented in this batch** (superseded: `order_monocle2_ica_cells` was added
on 2026-11-13, see "Residual numerical-variance correction and bounded ICA PQ" below): there was no order_monocle2_ica_cells and no equivalence claim for num_paths/root/reverse/State/lineage,
and no arbitrary MST geodesic is used in its place. Zero edges from duplicate coordinates / PQ non-convex paths and the corresponding R topology
validation all belong to this unfinished scope; there is no fake implementation that silently breaks the graph. The example only plots ICA/PCA/tSNE representations and the actual DDRTree ordering.
Comparison evidence: synthetic comparisons against the actual installed R VST/normalize/
limma/source ICA helper/Rtsne, full related regression tests and plotnine.draw. Artistic-2.0 source citations
and SHA256 are in source-sha256.json; the math is implemented independently, calling the sklearn/scipy/patsy already in the environment, without copying the framework
or changing dependencies, and bitwise R equivalence is not claimed for the new non-convex backends.



## Residual numerical-variance correction and bounded ICA PQ (2026-11-13)

Before sample-SD scaling, residualization now identifies numerical constants
using a floating-point backward-error bound: 8 * machine epsilon * maximum
design dimension * max(input magnitude, absolute fitted-effects bound). Such
genes are dropped as zero_residual_variance; an all-removed error explicitly
names numerically_constant. This is scale-aware, not an absolute 1e-8 cutoff.
scaling=False retains the interpretable intercept and does not apply this filter.

The new monocle2_ica_ordering.order_monocle2_ica_cells accepts a fixed cells x
ICA-components DataFrame or an ICA reduction result. It builds an explicit
complete-distance MST (including zero edges), recursive Q/P/leaf decomposition,
exhaustive P permutations and Q-direction dynamic programming, then selects
num_paths by diam_path_len and reconnects branches. It returns original barcode
ordering, State/Pseudotime/parent, metadata, MST and ordering edges, PQ nodes,
selected branches and shared-trunk root-to-tip lineages. principal_graph is None.
It is not DDRTree, BEAM, or a principal-tree substitute.

max_permutations, max_nodes and max_memory_bytes fail explicitly; no greedy
fallback. Unknown root barcodes fail. root_state requires previous ordering.
Explicit root_cell reroots the reconstructed cell tree; this is a documented
extension beyond the source backbone-root hint. reverse reverses the main
polygonal path once, fixing the source orderCells omission; it does not silently
alter default forward direction. Ties are input-stable where possible, not
bitwise guaranteed across igraph implementations. Unsupported disconnected
Q-branch selection fails, rather than claiming general multi-branch support.

Validation status: genuine R line and branch num_paths=1 default-forward
comparisons passed (complete IDs, State partitions, Euclidean cumulative PT).
R num_paths=2 hit repeatable node stack overflow in source helper reconstruction
after local-only modern-igraph spelling/root-parent compatibility changes.
Further retries stopped. Therefore multi-path ICA source equivalence is NOT
accepted or claimed; the module remains provisional. Python mathematical branch/zero-edge tests and plotnine.draw
synthetic example are separate evidence, not substitutes for that R check.

### ICA PQ business/mathematical validation follow-up

The follow-up uses scientific correctness and PQ identity, not R vertex/State
numbers, tie order, floating-point bits, or a particular random local solution.
Asymmetric synthetic Y (`n_paths=2`) and multi-branch comb (`n_paths=3`)
have externally prescribed root-to-tip barcode memberships. The predeclared
per-lineage symmetric membership difference tolerance is 5%; observed difference
is 0% on every lineage. Shared trunks, exact endpoint sets, strictly increasing
within-branch PT, finite nonnegative PT and Euclidean edge accumulation are
checked separately from the inferred graph's connectivity/acyclicity. Additional
checks cover duplicate coordinates/zero edges, invalid barcodes, input immutability,
root/reverse/reroot, scale/translation, nested recursion and explicit budgets.
An exhaustive independent 2–5-block oracle enumerates Q directions and P child
permutations and agrees with the endpoint DP's minimum connector costs.

`n_paths` counts selected Q nodes ranked by source diameter vertex count,
**not terminal tips**: insufficient selected paths can polygonalize an unselected
side branch. No promise of preserving every spatial ray at arbitrary `n_paths`
is made. The nested recursion probe is bounded, not arbitrary-depth support.
The only algorithm edit in this follow-up extracts the unchanged Q-direction DP
into a private pure kernel for exhaustive auditing; no PCA/geodesic or greedy
replacement is introduced. The example always executes `plotnine.draw()` and
saves nothing unless the user explicitly supplies `--output-dir`.

The full requested `tests/test_ddrtree*.py tests/test_monocle*.py` run passed
380 tests without filtering/skips. This is business/mathematical evidence on
synthetic data. Historical R single-path evidence remains
separate; R multi-path equivalence remains unverified. This section does not
supersede that limitation or claim a complete R Monocle2 package.

## Explicit cell clustering (installed Monocle 2.34 semantics)

`monocle2_clustering.prepare_monocle2_knn_graph(embedding, metadata, k=50,
weight=False)` accepts cells-by-dimensions numeric DataFrames, arrays with
explicit string `cell_ids`, or named reduction results with `embedding` and
`metadata`. Metadata must match barcodes exactly; output aligns to embedding
order and retains original columns and categorical levels (including unobserved
levels). IDs cannot be NA/duplicated. No counts are read for graph clustering.

`cluster_monocle2_cells(reduced, method='leiden', k=5, random_seed=19,
louvain_iter=3)` returns a named dict with `cells`, `graph`, `edges`,
`embedding`, `parameters`, `diagnostics`, and cached `neighbors`.
`cluster_monocle2_cells(graph_result=prepared_graph, ...)` reuses the neighbor
search, revalidating the cached IDs/neighbors and reconstructing source links
rather than trusting a potentially mutated external graph. Cached k/weight take
precedence and are recorded as actual parameters. Existing `Cluster` is protected:
set `explicit_cluster=True` to replace it. Neither `celltype` nor `State` is changed.
Clustering is opt-in and is not injected into trajectory or BEAM runners.

The graph is an **undirected multigraph**, not a simplified neighbor union.
Each row's k neighbors produces k edges; mutual neighbors retain two parallel
edges. Require 1 <= k <= n-2. Self is removed by row ID, safe for duplicates.
Zero-distance neighbors remain edges. `weight=False` gives ones. `weight=True`
uses u/(2k-u) for nonzero shared-neighbor count u, but **u=0 keeps initial 1**,
then all weights are divided by their maximum. This surprising installed C++
behavior is deliberate, named `source_zero_overlap_one`; it is NOT corrected
mathematical Jaccard. Fixed zero-based `neighbors` can be supplied to the graph
preparer for oracle/reproducible graph use. Output edge table retains original
candidate endpoint order even though igraph canonicalizes undirected endpoints.

KNN uses scipy cKDTree, one query row at a time, with distance then original-row
ordering of ties. RANN tie choices may differ. No dense n-by-n distance matrix is
constructed. `max_memory_bytes` checks a conservative graph working estimate,
not a hard process RSS cap; all-tied data may require quadratic time but only
linear per-row distance workspace. Finite real nonboolean input is required;
rescale extreme coordinates if distances overflow.

Louvain uses graph weights, repeats community_multilevel `louvain_iter` times
and keeps maximum weighted modularity. Leiden uses igraph's C CPM backend,
**ignores edge weights**, and uses unit node sizes, source resolution default .1,
and n_iterations=louvain_iter. `diagnostics.objective` names the actual objective.
Leiden `quality` is raw CPM Q = 2*internal_edges - resolution*sum(nc*(nc-1));
`modularity` is separately computed true unweighted modularity. Do not interpret
CPM quality as modularity. Optimization runs in a fresh Python interpreter using
`random.Random(seed)` as igraph RNG, never overwriting the user's global igraph
RNG (even custom generators), Python random or numpy random streams. This costs
process startup/graph serialization and has a 300-second partition timeout;
there is no fallback. Backend version is reported. Graph/objective equivalence
does not imply identical labels or optima across R/Python libraries or versions.
Only leiden, louvain and DDRTree are supported; densityPeak is not implemented.

DDRTree reuse: `cluster_monocle2_cells(method='DDRTree',
principal_result=trajectory_result, metadata=meta)` accepts the existing named
trajectory result or a native fit with `cell_ids`. It maps cells to their nearest
principal vertex, first-index ties, never to State/KMeans. Actual fit parameters
are returned and not silently relabeled as gamma=100. Fit overrides during reuse
are rejected. `graph=None` here (not a fake neighbor graph); native fit is returned
under `principal_result`.

Counts fit: `cluster_monocle2_cells(method='DDRTree', counts=counts,
metadata=meta, ordering_genes=genes, n_clusters=3,
ddrtree_options={'max_iter':20})` calls existing prepare_monocle2 and real DDRTree
with dimensions=2, gamma=100 and n_centers=n_clusters (calculate_monocle2_n_centers if None).
No ordering/State workflow is invoked. Options are limited to max_iter, sigma,
lambda_value, tol, not gamma/ncenter overrides. Original counts, metadata and caller
ordering genes are not modified. Selected preparation/fit/actual parameters are
returned. This entry uses existing default log preprocessing; callers needing
other fitted representations can explicitly reuse an existing principal fit.

`examples/monocle2_clustering_example.py` executes synthetic counts -> log
normalization -> PCA -> cached graph -> Leiden and two plotnine.draw calls,
checking original celltype/State/counts remain unchanged. Real R fixed-neighbor
jaccard_coeff full-edge checks, repeated igraph Louvain, leidenbase source CPM,
and source nearest-principal formula checks are separate from Python tests.
DDRTree R evidence here reuses native fitted coordinates with the source mapping
formula; it is not a claim of identical independently refitted R random solutions.
No real scientific dataset, R/S4 bridge, whole-repository validation, or full
Monocle R package migration is claimed. Earlier provisional ICA multi-path
limitations above remain unresolved and are not hidden by clustering completion.

## Bounded covariate design NB LRT (monocle2-design-04)

```python
from sctidy.trajectory.monocle2_smooth import run_monocle2_design_test
common = dict(condition_column='condition', batch_column='batch',
    numeric_covariates=['age'], size_factors=sf, dispersion_function=trend)
adjusted = run_monocle2_design_test(counts, metadata, test='condition', **common)
interaction = run_monocle2_design_test(counts, metadata, test='interaction',
    pseudotime_column='Pseudotime', df=3, **common)
# One test returns one all-gene DataFrame; no automatic filtering, saving or trajectory recomputation.
```

This is an explicit-parameter API. It does not parse formulas and does not call the general formula models or R. batch can be omitted and numeric_covariates
can be empty; condition/batch must be non-missing strings or explicit categoricals; numeric categories are not secretly treated as continuous variables,
and unused categories do not create columns. numeric_covariates must be finite real non-boolean columns; categoricals are rejected,
and strings are not converted to numbers. Selected columns must all differ. Unused celltype/State/NA are not validated or rewritten.

Let N=[intercept, batch treatment dummies, numeric covariates], C the condition treatment dummies,
and B the NaturalSplineBasis built once on the pooled PT (default df=3). The two exactly defined nested tests are:

| test | full | reduced | theoretical df (actual rank difference is checked) |
|---|---|---|---|
| condition | [N,C] | N | observed condition levels−1 |
| interaction | [N,B,C,B:C] | [N,B,C] | spline df × (observed condition levels−1) |

The condition test does not read PT; the interaction reduced model keeps the condition main effect and the shared spline, so it does not mislabel
the overall condition difference as an interaction. full/reduced share the knots/range/QR of B and do not fit separate bases.
`attrs['design']` records both actual matrices, column order, barcodes, rank, observed levels and the frozen basis;
`attrs['provenance']` records the model, response, hint, size, BH, optimizer parameters and memory budget semantics, without storing all-gene fitted values again.

Structural errors raise ValueError directly: confounding/rank deficiency, non-nesting, non-finite design, no positive test df,
full model without residual df; for condition, at least 2 cells per observed level; for interaction, at least df+1
distinct PT values and cells>df+1 per condition, and the PT ranges of the groups must have a shared intersection of positive length. These are only minimum support requirements
and do not guarantee power or biological identifiability. counts/sf/metadata are aligned exactly by barcode; no cells are dropped, NA filled or categories added.

Each gene reuses the existing fixed-size NB Newton/QR optimizer; full/reduced share
`alpha=dispersion_function(mean(round(raw)))` and the `round(raw/sf)` response; relative_expression=False
gives round(raw). Decimals need explicit count_mode='rounded_reference', ties-to-even. When the raw-rounded mean=0
but the response is non-zero, the source NULL hint corresponds to size=Inf, reason=`source_default_size_infinite`; an explicit alpha=0
is still not supported and cannot be used to switch family. All-zero, zero-only factor levels, non-convergence/degenerate information and similar keep NA LR/p/q
with a reason, without automatic p=1 (this deliberately differs from the all-zero policy of the old analytic categorical/smooth tests).
LR is computed only when both fits succeed; a negative LR is clipped to 0 only within `64*eps*(1+abs(full_LL)+abs(reduced_LL))`;
more negative or non-finite values stay NA. df is the actual rank difference; BH runs over the full set of successful finite-p candidates, and failed genes are not removed.
The chi-square approximation and tests after trajectory selection are not guaranteed to be exactly calibrated; cells are not independent sample/patient replicates, and no claim about count-based pseudoreplication is made.

The default max_memory_bytes=512 MiB is an **incremental working-array estimate**, including the input copy, design/SVD/QR/Newton
workspace, metadata and result rows; it is not a hard RSS limit. A pre-check over budget raises MemoryError; sparse counts stay CSR,
are densified gene by gene only, and no genes×cells dense table or all-gene observation/prediction long table is built. The input is unchanged and nothing is saved automatically.

The self-contained `tests/trajectory/test_monocle2_design.py` uses seed=404; the R oracle is generated inside pytest tmp_path
and does not read fixtures exported for validation. Real legacy R environment monocle 2.34.0 / VGAM 1.1.14: checks the actual helper
response/hint, sm.ns, model matrices, fixed-size nested fits, coordinate-identical beta, predictions and
LL/LR/df/p/BH. tight epsilon=1e-12 and the original epsilon=.1 are listed separately; the optimizer tolerance is not changed to accommodate early stopping.
Tolerances fixed in advance: matrix 3e-13, LL/LR 2e-8, p/BH abs 2e-9 + rel 2e-7, prediction/beta abs 3e-6
+ rel 3e-7; independent score/loglik/BFGS, analytic categorical degeneracy, natural spline nesting, reversal/permutation/sparse/non-mutation and others are tested separately.
In the new tests a missing R is a failure, not a skip. The existing offline fixture tests of the old smooth batch are historical evidence and are not a dependency of the new tests.

The example `examples/monocle2_design_example.py` runs from an outside cwd; it explicitly bootstraps the source checkout,
so it is not evidence for an installed distribution and does not install the whole package.
This entry point does not change DDRTree, ordering, BEAM, CellChat, limma, SCT or the old categorical/smooth algorithms.

Sources follow the Monocle differential_expression.R/expr_models.R of the earlier sections (reference DESCRIPTION 2.9.0,
Artistic-2.0) and the actual installed function definitions (2.34.0); the two versions are not called one. VGAM 1.1.14 GPL-3 is used only as an
isolated oracle and a reference for mathematical semantics; the new code builds the matrices independently and reuses the existing mathematical kernels, without copying the VGAM framework.
This time the actual installed helper/sm.ns/version/license were read again; logs and the related source hashes are kept in local validation evidence (not shipped with the package).

## Function-level port of compare_monocle2_groups.R (monocle2-groups, 2026-11-22)

The five functions of the source R script `compare_monocle2_groups.R` are ported from the **R code** (not the comments), and run in pure Python:

| R function | Python | Returns |
|---|---|---|
| `compare_monocle2_groups` | `monocle2_differential.compare_monocle2_groups` | dict: `differential_result`, `significant_genes`, `group_info`, `subset_cell_ids`, `comparison`, `parameters` |
| `compare_monocle2_states` | `monocle2_differential.compare_monocle2_states` (new) | flat DataFrame: gene/mean_group1/mean_group2/log2_fc/fdr/preferred_group/significant/color_group |
| `identify_monocle2_branch_genes` | `monocle2_beam.identify_monocle2_branch_genes` | same flat table as above |
| `plot_monocle2_branch_volcano` | `monocle2_volcano_plotting.prepare_…`/`plot_…` | prepared table / plotnine object |
| `add_monocle2_custom_group` | `monocle2_differential.add_monocle2_custom_group` | new AnnData |

- All tests are the same fixed-size NB categorical LRT as `differentialGeneTest`: response=round(raw/sf),
  hint=dispersion_function(mean(round(raw))), BH only over OK rows; FAIL rows get p_value=fdr=1 (monocle convention pval=qval=1).
- groups: the two groups (celltype, State) are matched by R `as.character` equality; the subset keeps the original cell order;
  default group name `<celltype>_State<state>`; means are raw/sf averages, log2_fc=log2((m1+pc)/(m2+pc));
  `significant_genes` is stably sorted by (fdr, -|log2_fc|). The R `cds_subset` S4 object is replaced by `subset_cell_ids`;
  the `use_for_ordering` and `gene_short_name` fData columns are not reproduced.
- states: selection only by State; the subset is the block of group-1 cells followed by the group-2 block; `genes` first takes the unique genes that exist,
  and BH is within this subset; row order is the genes order; default name `State_<s>`, q=.01; detectGenes only annotates and does not filter, so it does not affect the result.
- volcano prepared table: plot_fdr=pmax(ifelse(is.na(q),1,q), .Machine$double.xmin); labeled rows are
  significant & |fc|>log2(FC) and not in highlight; highlight takes only existing genes; new `facet_column`;
  facet levels use droplevels for a factor, otherwise order of first appearance. An empty table is no longer rejected (R does not reject it).
- custom group: State is mapped with `as.character`; unmapped States keep the original State label when `default_group_label=None`, otherwise take `default_group_label` (same as the original R script); keys and labels must be non-empty strings.
- Unsupported R options (verbose messages, cores, the sparse S4 input path) are not exposed; invalid input raises ValueError.

**R oracle**: `tests/trajectory/test_monocle2_groups_r_oracle.py` (skipped when Rscript is missing) **sources the original script unmodified** in the legacy R environment
monocle 2.34.0 / VGAM 1.1.14, with only an in-session `.nei` adaptation for igraph `nei`
(needed by buildBranchCellDataSet). Synthetic 56 cells × 8 genes, fixed seed, sf, `DISPERSION=.15+1.2/q`;
the Python side shuffles metadata rows to test barcode alignment. The tight run changes the 8 occurrences of `epsilon = 0.1` in `diff_test_helper`
to 1e-12 (asserting 8 replacements and 0 remaining): p/q tolerance abs 2e-7 + rel 1e-7 (same level as the BEAM oracle; observed maximum
3.6e-12), means/FC rel 1e-12, strings/order/NA/logicals exact. The source default epsilon=.1 only records the gap
(maximum q .0458) and is not asserted; at that default the order of `significant_genes` for g_cross differs from R (with cutoff=1,
q sorting is affected by early-stopping error). Volcano layers (labels, highlight, hline, x labels, palette, facet levels),
custom group and 31 R error branches (all ValueError in Python) are compared exactly (`tests/trajectory/test_monocle2_groups_r_oracle.py`).
Not covered: ggrepel pixel layout, verbose output, multiple cores, the R sparse matrix path.
