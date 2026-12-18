# Combined expression violin

```python
from sctidy.plotting.expression_violin import plot_expression_violin
result = plot_expression_violin(
    data=adata, features=['G1', 'G2'], source='X', groupby='condition',
    comparisons=[('control', 'treated')], plot_n_columns=2,
    color_values={'control': '#4C78A8', 'treated': '#E45756'},
)
# Explicit caller action only:
fig = result['plot'].draw()
```

The single module ports `r_scripts/plot_expression_violin.R` (public wrapper,
`seurat_violin_impl`, `bulk_violin_impl`, `faceted_violin`); it does not
dispatch to retired modules. `bulk_plotting` and `sc_violin` import
paths are intentionally retired, without compatibility shims. Local callers and
tests now import from `expression_violin`. This follows the current preference
for a combined standalone implementation, `object`, `plot_n_columns`, and
`color_values`, rather than legacy R aliases or wrappers. Preparation/testing/
plotting entry points are available in this same module for explicit workflows.

## Inputs and scientific boundaries

- Native AnnData and sctidy_object: explicit `source='X'`, `'raw'`,
  `'layer:<key>'`, or `'obs'` for numeric metadata features. Source values are
  unchanged. Sparse gene selection never densifies the entire source matrix.
  Finite zero is an observation; NA stays in the full table with selected=False.
  Original metadata are retained under `obs:` prefixes with nested values
  detached from the input. Trimmed groups sort by code point by default (R
  `factor()` under `LC_ALL=C`; R in another locale may order differently);
  `group_order` prioritizes observed groups, appending other observed groups.
- AnnData comparisons are optional. Explicit comparisons run two-sided unpaired
  **cell-level** rank-sum tests (R `wilcox.test(value ~ cluster)` defaults:
  R 4.6.2: exact when both groups < 50, using the conditional permutation
  distribution when values are tied; otherwise asymptotic with tie/continuity
  corrections and `2 * min(p, 1 - p)`; the first factor level is x). Constant
  pooled values give p = 1 on the exact branch (R 4.4 gave NaN) and NaN on the
  asymptotic branch; NaN is excluded from the BH n by R `p.adjust(method = "fdr")`;
  BH runs separately within each feature. stats columns are `feature, group1,
  group2, p_value, fdr, label` (R has no `feature` column for one feature),
  where `fdr` is R's `p_fdr`; labels keep R's text `"p_fdr = <signif(fdr, 3)>"`
  (NaN prints `"p_fdr = NaN"`, as in R).
  These are descriptive cell-level results, **not biological/patient replicate
  inference**. p-values and BH match R at rtol 1e-10 on the synthetic oracle.
- `groupby=None` (2026-12-17; R's default `'groups_'` is no longer assumed)
  uses the active identity for cells (`uns['sctidy']['defaults']['idents']`)
  and raises without one; bulk objects and bulk tables require `groupby`.
- Bulk objects (`uns['sctidy']['data_type'] == 'bulk'`: `read_sc_object(
  platform='bulk')`, `create_sc_object(data_type='bulk')`,
  `aggregate_pseudobulk`) take the bulk branch, one point per sample: `obs` is
  the sample metadata, `obs_names` the sample IDs (returned in an `obs_id`
  column of `sample_metadata`), and `groupby`/`facet_column` are `obs`
  columns. `source=None` takes the source registered with the `value_type`
  (`'layer:counts'` for counts, else `'X'`). `sample_metadata`, `gene_column`,
  `sample_column`, `row_names` and `sample_names` must stay `None`.
  `prepare_sc_violin`, `compare_sc_violin_groups` and `plot_sc_violin` reject
  bulk objects and point here; `prepare_bulk_violin` stays table-only.
- Bulk accepts numeric gene-by-sample DataFrames (string row/column IDs),
  gene-column tables (`gene_column` name or zero-based index), or ndarrays with
  explicit `row_names` and `sample_names`. Detection is structural, not based on
  numeric distributions. Metadata must have unique sample IDs, every expression
  sample must match, and metadata are aligned to expression-column order. Extra
  metadata rows are allowed; complete fields of selected samples are preserved
  and nested values detached.
- Bulk requires one or more unique unordered two-group pairs. Display uses only
  their group union. `group_order` only reorders; it never changes tests. Missing
  groups fail before rendering. Aliases are explicit requested-to-actual maps,
  applied only if the requested symbol is absent; duplicate actual genes fail.
  Missing genes retain rows, panels, and NA tests.
- Bulk tests are two-sided unpaired asymptotic rank sum with tie/continuity
  correction (R `exact = FALSE, correct = TRUE`). Missing genes, fewer than two
  finite samples in either group, and pooled constant expression yield true NA,
  never p=1. BH uses **all requested features × comparisons**, including
  unavailable tests, as its family size. Labels follow R printing:
  `"P=<format.pval(p, 2)>; BH=<format.pval(q, 2)>"`, otherwise
  "Gene not found", "Constant; test NA" or "Insufficient samples; test NA".
  stats carry `label_x`/`label_y` (bracket endpoints are drawn from the group
  positions; the former `xmin`/`xmax` columns were removed).
- **Bulk `log_transform=True` by default, as in R** (changed 2026-11-22; it
  was `False`): bulk values get log2(x+1), negatives are rejected and the y
  title is `log2(TPM + 1)`. Bulk input is therefore expected on a linear scale
  such as TPM; already-log data must pass `log_transform=False` explicitly
  (y title `Expression`). No normalization or scale inference for tables. For a
  bulk object `log_transform=None` (the signature default since 2026-12-17)
  follows the registered `value_type` of the source: `counts`, `tpm`, `fpkm`
  get log2(x+1) (y title `log2(<value type> + 1)`), `log_expression` gets none
  (`True` raises), and `protein` (stored linear or log) or an unregistered
  source raises until `log_transform` is given. As in R the option is ignored
  for single-cell AnnData/sctidy_object: cells never receive it.

Both branches return a named dict with `plot`, `stats`, `df`; bulk additionally
returns `sample_metadata`. `prepare_bulk_violin` computes data/tests without
rendering. `prepare_sc_violin` computes only data;
`compare_sc_violin_groups` explicitly computes tests; `plot_sc_violin`
only uses supplied stats. The unified entry runs AnnData tests only if
`comparisons` is supplied. All file output is caller-controlled.

## Presentation (R plot-data parity)

Plot data and specification follow the unchanged `plot_expression_violin.R`
(ggplot2 4.0.1) and are checked against `ggplot2::ggplot_build()` in
`tests/plotting/test_expression_violin_r_oracle.py` (13 plot cases, 18 error cases;
strings/order/NA/colours exact, floats rtol 1e-10, densities also absolute
1e-12 × group max; jitter excluded). Pixels are not compared.

- Violins use a native port of ggplot2 4.0.1 `StatYdensity` (nrd0 bandwidth,
  R `density()` FFT with n = 512, trim, groups with < 2 values dropped; cells
  width-scaled, bulk area-scaled), not plotnine's KDE. Boxplots use plotnine's
  stat_boxplot, whose summaries/outliers match R on the oracle.
- Cells (R `seurat_violin_impl`): one ggplot per feature, composed in rows of
  `plot_n_columns` (default `min(n, 3)`); feature title only with several
  features; y title `Exp_<feature>`, no x title; violin → grey30 jitter →
  black boxplot (width .04) → white median point → brackets (main and two
  ticks) at `max + i * 0.08 * range` and labels at `+ range * offset`.
  Default fill is `scales::hue_pal()` over the groups that keep a violin.
- Bulk (R `bulk_violin_impl`): `facet_wrap(~facet, ncol = plot_n_columns,
  scales = "free_y", drop = FALSE)` over requested feature labels; violin →
  boxplot → jitter → text → bracket segments; y expansion (.05, .15); theme_bw
  10 with 25° x text; y title `log2(TPM + 1)` when transformed, else
  `Expression`; R caption. Default fill is
  `colorRampPalette(c("#4C78A8", "#E45756", "#59A14F"))` over the comparison
  groups in comparison order.
- Faceted (R `faceted_violin`, `facet_column`): one plot per feature with an
  inner `facet_wrap(~facet_value, ncol = facet_n_columns, drop = FALSE)`,
  `"<column> = <level>"` strips (grey85 fill, grey20 border), brackets only
  where both groups are present, labels `"BH=<signif(q, 3)>"` and default fill
  `hcl.colors(n, "Dark 3")` over all groups; bulk outer columns default
  `min(n, 5)`.

Named `color_values` override matching groups (extras allowed and validated,
R `apply_colors`); unnamed sequences follow final group order. For cells the
palette is resolved against the first feature's groups and applied to every
feature plot, as in R. Colors affect categorical violin fill only, not
expression, tests, labels or point colors. `point_size` and
`p_value_label_offset` must be finite, nonnegative non-booleans;
`plot_n_columns` is a positive 32-bit integer; `random_seed` is an integer in
[0, 2^31-1]. Local RNG preserves global state.

Style-only differences from R: jitter positions (R RNG stream); plotnine /
matplotlib font and line units; patchwork vs plotnine composition geometry;
the y-title justification is expressed through plotnine `va`. R behaviours
reproduced rather than fixed: a one-cell group keeps its x slot without a
violin or fill; a faceted comparison with a group absent from a facet has no
bracket. Not covered by the oracle: R package-availability errors, Seurat
assay/slot resolution (Python requires an explicit `source`), the
whole-feature constant Seurat y-range fallback, and the "No non-missing
observations" error.

Close caller-owned figures after use. Linear synthetic example:
`examples/expression_violin.py` (no file side effects).

Validation is synthetic and scoped (oracle above plus the focused violin
tests). No real-data acceptance, pixel parity, release/license clearance,
install or publication claim.
