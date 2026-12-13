# Clustering resolution overlay

`sctidy.clustering.cluster_plots` reads AnnData or sctidy_object without changing any slot,
registry, identity or graph. It never clusters or chooses a best resolution.
Use `summarize_cluster_transitions(data, *, prefix='scanpy_leiden_res_', reduction='umap',
dims=(0, 1), sample_column=None, leave_one_out=False)` to obtain `ClusterTransitions(nodes, edges)`, a native NamedTuple
of pandas DataFrames. `plot_clustree_overlay` returns a native plotnine ggplot;
tables are independently accessible and the plot does not return a result wrapper.
sctidy_object exposes `summarize_cluster_transitions` and `plot_clustree_overlay` thin methods.

With `sample_column='donor', leave_one_out=True`, access the original
object under `result` and the deletion table under `leave_one_out`.
Each observed edge has two rows per donor. The outgoing denominator is
the remaining source size and the incoming denominator is the remaining
target size. A lost edge has proportion zero if its denominator survives.
An empty denominator yields NA with `empty_source` or `empty_target`.
These [diagnostics](SAMPLE_INFERENCE.md#leave-one-unit-out) hold the
assignments fixed. They do not measure reclustering stability.

`run_samples_clustering(route='scanpy')` produces `scanpy_leiden_res_0_2`; the overlay prefix
includes `_res_`: `scanpy_leiden_res_` (Seurat route: `seurat_leiden_igraph_res_` under the `'sctidy'` workflow, `seurat_louvain_res_` under `'seurat_default'`). Only canonical resolution tokens
(`[0-9]+_[0-9]+`, parsed back by `_api_utils.parse_resolution`, `0_8` -> 0.8)
are used and sorted numerically. Equivalent suffixes such as `0_1` and `0_10` are
rejected. Other nonnumeric suffixes such as `selected` are
ignored; active identity is never used to discover partitions. At least two
resolution columns are required. There is no automatic subset/discovery mode.

Cells must have unique nonblank string IDs. A DataFrame embedding must have
exactly the same cell index in the same order and unique columns without
`obs_id`. Other embeddings must be real numeric arrays with the correct row
count. `dims` contains two distinct zero-based integers; only selected dimensions
must be finite. Empty or backed inputs are rejected (materialize explicitly).
Missing cluster labels are rejected, never dropped or assigned a fake cluster.
Labels may be strings or finite real numbers. Numeric and string labels remain
separate even when their display text matches. Unused categorical levels do not
create nodes. No positional join against an independently ordered cell table occurs.

Nodes contain `node_id`, source `column`, numeric `resolution`, raw `cluster`,
string `label`, `n_cells`, and mean original embedding `x/y`. Local integer node
IDs avoid ambiguous concatenated identifiers; they are meaningful within that
returned table, not persistent cluster IDs. Edges contain `source` and `target`
node IDs, `n_shared`, `outgoing_proportion = n_shared / source.n_cells` and
`incoming_proportion = n_shared / target.n_cells`. Only observed intersections
between adjacent sorted resolutions appear. Neither partitions nor transitions
need be nested: splits and merges are both possible.

## Sample support for splits and merges

```python
from sctidy.clustering.cluster_plots import summarize_cluster_transitions

transitions = summarize_cluster_transitions(adata, sample_column="donor")
single_donor = transitions.edges.query("n_samples == 1")
```

Use a column of complete, nonblank string IDs. Both tables record its name
in `attrs["sample_column"]`. The default omits the three extra columns.

| Column | Meaning |
| --- | --- |
| `n_samples` | Number of distinct IDs among cells of this node or intersection |
| `max_sample_fraction` | Largest ID count divided by `n_cells` for nodes or `n_shared` for edges |
| `top_sample` | ID contributing the most cells, missing when several IDs tie |

For example, two branches can each contain 20 cells. If the first branch
has 20 cells from a single donor and the second has five from each of four
donors, the largest fractions are 1 and 0.25. The second has no unique
leader. Neither fraction adjusts for the total cells captured per donor.
Use donor IDs when counting donors. Library IDs measure library support.
These counts alone establish neither independent replication nor significance.

Each pair of adjacent partitions is counted using observed intersections.
The summary preserves first-observed label order and lists edges by source.
The plot preparation below sorts clusters by R conventions and lists edges
by target. Node IDs are local to each result.

Arrows describe common cells in different partitions, **not lineage, trajectory,
pseudotime or biological progression**. Embedding means are descriptive and may
lie outside dense regions of a nonlinear embedding. Proportions are not tests,
confidence, stability estimates or support for a best resolution.

See [the linear synthetic notebook](../examples/clustree_overlay_workflow.ipynb)
for an explicit task4 run followed by summarization and plotting.

## R plot-data parity: `sc_clustree_plotting` (2026-11-22)

`sctidy.clustering.clustree_plotting.prepare_clustree_overlay` / `plot_clustree_overlay`
is the R-parity entry for `plot_clustree_overlay.R` (which calls
`clustree::clustree_overlay`, clustree 0.5.1, then restyles). It follows the R
code, not its comments; signatures are unchanged (`components` stays zero-based,
R `dims` is one-based; `reduction='umap'` reads `obsm['X_umap']`).

- Clusters per resolution follow R `sort(unique(as.matrix(...)))`: numeric
  sort when every matched column is numeric, otherwise code-point order of
  the R strings (`'10' < '2'`, `'A' < 'a'`); integer columns mixed with
  character columns are `format()`-padded (`' 1'`). Double columns mixed with
  character columns, logical columns and categories other than strings or
  integers raise.
- Node names are `r<resolution>C<cluster>` with R `as.character()` number
  formatting (`r1e-04C0`, `r1e+05C0`). Edges are adjacent resolutions in
  `expand.grid(from, to)` order with `n > 0`; drawing keeps
  `incoming_proportion > prop_filter` (strict; exact ties are dropped).
- Layers: grey75 background cells; then, from the highest resolution down,
  that resolution's nodes (fill = resolution, size = cell count, black
  outline) and the edges into it (colour = source resolution, alpha =
  incoming proportion, open arrow, length `edge_width * 5` pt); node-name
  labels last. Colours are `hcl.colors(n, 'Dark 3')`; axis titles are
  `<REDUCTION> <dim>`; `stretch=False` gives `coord_equal`; theme is R's
  restyled `theme_classic` (white panel/plot, grey70 axis lines/ticks, plain
  title, legend right).

R oracle: `tests/clustering/test_clustree_overlay_r_oracle.py` sources the unchanged
script in the legacy R environment (Seurat 5.4.0, clustree 0.5.1, ggplot2 4.0.1, `LC_ALL=C`)
on fixed-seed synthetic data with a stored embedding. Six cases (default;
all display options + dims; numeric columns with exponent suffixes; mixed
integer/character columns; exact `prop_filter` ties; no remaining edges)
compare `ggplot_build()` per layer: x, y, xend, yend, colour, fill, size,
alpha, shape, stroke, linewidth, label, plus geoms, arrows, scale limits,
labels, coord/ratio, panel ranges, legend position and restyled theme items.
Strings/order/NA/colours are exact, floats rtol 1e-10. 18 R error branches
also raise in Python, and `as.character()` number formatting is checked
against R. The pre-change implementation fails all six cases.

R bug, not copied: clustree 0.5.1 relabels edge source levels positionally
(`levels(edges$from_r) <- levels(nodes$r)`), so when a lower resolution keeps
no edge after filtering, later edges take the wrong resolution colour. Python
colours edges by their true source resolution; the oracle checks that this is
the only difference in that case.

Style-only differences: ggrepel label placement is not reproduced (layer data
are the node centroids; plotnine `geom_label` is drawn at them); fonts and
pixels are not compared. Not covered: missing-package errors.
