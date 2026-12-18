# Pseudotime composition segmentation

`sc_pseudotime_composition` is a read-only Python implementation of the reference categorical-composition calculation. It accepts a pandas DataFrame (barcode index), AnnData, or sctidy_object and requires string/categorical group columns and a pseudotime column; for AnnData/sctidy_object input `pseudotime_column=None` reads the column recorded in `uns['sctidy']['defaults']['pseudotime']` (by `run_dpt`, `run_slingshot`, `order_monocle3_cells`/`run_monocle3_trajectory` or `add_monocle2_trajectory_to_anndata`), while DataFrame input needs it explicitly. Continuous pseudotime may come from DPT or caller data; this module does not infer a trajectory, orient pseudotime, or claim Monocle State/branch equivalence. The separate Monocle-specific differential/branch tests remain unimplemented.

```python
from sctidy.trajectory.pseudotime_composition import (
    select_pseudotime_composition_bins,
    compare_pseudotime_composition_bin_sensitivity,
    apply_pseudotime_composition_bins,
)

result = select_pseudotime_composition_bins(
    metadata, pseudotime_column='dpt_pseudotime', groupby='celltype',
    sample_column='sample', bin_candidates=[10, 12], min_cells_candidates=[10, 20],
)
```

Usable cells have finite real numeric pseudotime and nonmissing, nonblank string group. All rows and original metadata remain in `cell_groups` in input order; excluded rows receive nullable missing bin IDs. Group levels are observed labels, ordered by optional `group_order` then lexically. Sample support is descriptive only: missing sample labels do not exclude cells or alter selection; every bin/sample pair is present, including zero counts, and denominators count labeled cells only. IDs preserve Python scalar type, so integer `1` and string `'1'` remain distinct.

## Algorithm and limits

The reference default seed grid is 10 through `min(40, max_bins)`, or 1 through that upper bound when it is below 10; support thresholds default to 10 through 40. Explicit grids are sorted/deduplicated and are not clipped by `max_bins`. At each seed count, equal-count targets `floor(j*N/k)` move to the end of a tied pseudotime block; repeated cuts coalesce. Cells are ordered by pseudotime then barcode, independent of input row order. Every initial seed must meet requested support before optimization. If enabled, exact contiguous dynamic programming then requires final support 1 and uses the reference traversal and strict-improvement tie handling. `auto_merge=False` scores the unmerged seed partition with the same objective.

For S final segments, C observed groups, N usable cells, and segment/group counts `n_sc`, the objective is `-2 * sum(n_sc * log(n_sc / n_s)) + (S*C - 1) * log(N)`, with zero terms omitted. Candidates are selected by score ascending, final segment count ascending, requested seed count descending, then support ascending. Scores are descriptive and grid-limited, not p-values, FDR, or biological-optimum claims. A zero pseudotime span yields no recommendation.

To bound accidental allocations, each explicit grid is limited to 10,000 values, the candidate cross-product to 100,000, feasible seed counts to 256, estimated DP work to 20,000,000 units, and usable-cell-by-group dimensions to 50,000,000. Reduce grids or categories when a limit is exceeded. The implementation is deterministic and does not use or mutate caller RNG state.

## Results and replay

The plain mapping contains candidate, region, complete composition, boundary, full-cell metadata, assignment, and optional sample-support DataFrames, along with configuration, diagnostics, selection and a reusable `binning` mapping. A no-recommendation result has `binning=None`, NA candidate score/segment fields, and complete unassigned cell metadata. Composition rows include zero counts for every observed group in every region. Boundaries are numeric midpoints between neighboring observed extrema and report total variation between adjacent complete compositions.

`apply_pseudotime_composition_bins` replays a specification after validating its version, source cell IDs/pseudotime/groups (including excluded rows), `auto_merge` mode, cuts recomputed under that mode, initial support and barcode-linked assignments. Input row reordering is allowed. It rejects changed source identity and corrupted/inconsistent specifications. It does not save data or mutate input objects.

The sensitivity function defaults to the integer values 10 through 40 (as a tuple in the Python signature, equivalent to `range(10, 41)`) and reuses the selector without changing the scoring contract. It mirrors R `compare_monocle2_composition_bin_sensitivity` (L1309–1334): `min_cells_values` must be positive integers (R's message), and the result is R's named dict `resolution_summary` (candidate table), `breakpoint_table`, `type_location_summary`, `selector_result` (the full selector result), `status`, `recommendation_available`, `diagnostics` and `interpretation`. This replaces the earlier selector-shaped return (`candidate_table`, ...); read `result['selector_result']` for those keys. Verified by `tests/trajectory/test_monocle_trajectory_r_oracle.py` (feasible and no-feasible cases, status, interpretation, candidate scores, breakpoint bins, errors).

## Breakpoint plot

`pseudotime_composition_plotting.plot_monocle2_pseudotime_composition_breakpoints(prepared, *, ...)` follows R `plot_monocle2_pseudotime_composition_breakpoints` (L1506–1676) on prepared DDRTree coordinates (`prepare_monocle_trajectory`): R parameter names and defaults (`color_column='celltype'`, `pseudotime_column='Pseudotime'`, `max_bins=40`, `facet_by_color_column=False`, `mark_boundary_cells=True`, `marker_merge_distance=0.03`, `state_column='State'`, `auto_merge`, `bin_candidates`, `min_cells_candidates`, `sample_column`) and R validation messages. `binning=None` runs the selector and raises R's "Automatic composition segmentation unavailable (status): reason" when nothing is recommended; a supplied `binning` is replayed and cannot be combined with candidate grids. It returns R's six keys: `combined_plot`, `trajectory_plot`, `composition_plot`, `composition_table` (R's 14 columns), `boundary_table` (core columns plus non-empty `marker_*`/`draw_group` columns; the former `marker_table` and `axis_spearman` keys were removed) and `cell_groups` (`cell_id`, `composition_bin`, `composition_group_label`, then metadata). Boundary marker cells are the nearest cell by |pseudotime − breakpoint| with R radix (byte-order) cell-ID ties, merged by greedy complete linkage on range-normalized coordinates; the composition plot uses percent y labels (`format(x * 100, trim = TRUE)`), dashed grey30 cut lines, and a reversed x axis when Spearman(Component 1, pseudotime) < 0. The R oracle compares all three tables and the built trajectory/composition layers for automatic, styled (colour order/values, facet, merged markers) and replayed binning. Boundaries: equal stack heights (no patchwork `heights = c(1.2, 1)`), `check_overlap`/`vjust` text placement, and R `abbreviate()` legend labels for names over 18 characters.

The API is independent of graph trajectory inference. See [TRAJECTORY.md](TRAJECTORY.md) for DPT/PAGA and [API_REFERENCE.md](API_REFERENCE.md) for signatures.
