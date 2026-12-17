# Native spatial plotting (R plot-data parity, 2026-11-22)

`sc_spatial_plotting.prepare_spatial` accepts AnnData or sctidy_object;
`plot_spatial` consumes the prepared dictionary and returns a plotnine
plot or native composition. Preparation does not draw, and neither function
reads/saves files, normalizes values, infers coordinates, or updates an object.

```python
from sctidy.spatial.spatial_plots import prepare_spatial, plot_spatial
prepared = prepare_spatial(
    adata, coordinate_key='spatial', features=['GeneA', 'GeneB'], source='X',
    split_by='sample', max_cell_count=200000, random_seed=42, order=True)
plot = plot_spatial(prepared, y_direction='down', plot_n_columns=2)
# Explicit optional actions: plot.draw(); plot.save(caller_selected_path)
```

## Explicit inputs and retained evidence

- Choose at most one: `coordinate_key` (first two obsm columns are x/y), or
  `coordinate_columns=['x_column', 'y_column']` in obs; with neither, `obsm['spatial']`
  (where the scTidy spatial readers store coordinates) is used. No axis orientation
  is inferred. Barcode order must exactly match obs; there is no
  position-only join of independently indexed tables.
- Choose `cell_type_column` for discrete obs labels, OR one/many `features`.
  Continuous features read `source='X'`, `'raw'`, `'layer:<key>'`, or `'obs'`;
  `source=None` takes the one source registered as natural-log1p normalized
  (Seurat `SpatialFeaturePlot` plots the log-normalized `data` layer).
  Raw uses its own feature index/order. One feature column is materialized at a
  time; the entire expression matrix is not densified.
- `metadata` is a detached full obs copy, including nested object cells.
  `panels[name]['df']` has prefixed `obs:` columns, cell_id, x/y, ColorValue,
  sampled, valid_coordinates, valid_color, valid_split, selected. Each feature
  retains every input row in barcode order, including invalid/unsampled rows.
- NA/Inf coordinates or continuous colors, and missing/empty categorical
  labels, are never plotted (R drops them). Rows with a missing split label
  stay selected and are drawn in a final "NA" facet; a blank `''` split label
  is its own facet (R `facet_wrap`). Finite zero is valid. Categorical labels must be
  strings, not inferred numeric classes. Empty inputs or any feature with no
  selected observations raise ValueError. Invalid arguments fail explicitly.
- Sampling reproduces R `set.seed(seed); sample(cells, max_cell_count)` (Python `random_seed`)
  exactly (MT19937 seeding and R 3.6+ rejection sampling, ported; the global
  NumPy stream is untouched). Defaults follow the R script: `random_seed=42`,
  `max_cell_count=200000`; `None` disables sampling. Sampling happens among
  all barcodes *before* validity filtering, so drawn counts may be below the
  cap. `sample_order` holds the R sample position (-1 if not drawn); points
  are drawn in that order. All feature panels use the same sample.
- Categorical colour levels follow first appearance in R's sampled order
  (R `factor(x, levels = unique(x))`), also for declared categoricals. Split
  facets follow categorical levels, otherwise code-point sorted labels (R
  `facet_wrap` under `LC_ALL=C`). `order=True` stably draws low continuous
  values first, high values on top (`base::order`); prepared tables stay unchanged. No
  expression transform is applied.

## Display (metadata-coordinate path)

This is R's branch for objects without a Seurat image. Categorical
`color_values` accepts an unnamed sequence (first n colours, at least one per
category) or a partial mapping; missing mapping entries keep `scales::hue_pal`
defaults. Unmatched names warn and zero matches error with R's message text.
Colours are hex or the R colour names that matplotlib renders identically;
other names are rejected. Continuous colours are `viridis_pal()(256)` or
`expression_colors` (at least two), interpolated with R's Lab `colour_ramp`.
Limits are the data range (censor), or `expression_range=(low, high)` with
squish; values and positions never change. Each feature has its own scale,
shared across its split facets. Points are `geom_point(size = point_size / 5,
alpha = point_alpha)` (R's non-scattermore branch); `coord_fixed()`,
`theme_void()`, legend right, one `facet_wrap(~Split)` with ggplot2's
`wrap_dims` layout. The title is `title` or the column/feature name.
`y_direction` is required (`'up'` matches R; `'down'` reverses y).

Several features give one plot per feature, titled by the feature, wrapped in
rows of `plot_n_columns` (default `min(4, n)`). The result is a plotnine
composition with `.panel_plots` and `.dims`; short rows are padded with
`plot_spacer`. `title` with several features raises, because R ignores it.

## Native Seurat image path (`visium=`)

`prepare_spatial(adata, coordinate_key='spatial', visium={'library_id':
..., 'image_scale': 'lowres' | 'hires', 'pt_size_factor': 1.6}, ...)` mirrors
R's branch that calls Seurat 6.0.1 `SpatialDimPlot` / `SpatialFeaturePlot`
(crop = TRUE; crop = FALSE with `facet_column`, below) for one AnnData Visium library in `uns['spatial']`. Spot
coordinates are the obsm full-resolution `(col, row)` pixels times
`tissue_<scale>_scalef` (`GetTissueCoordinates(scale=)`). Each plot then has:

- y reversed, `coord_fixed()`, the library image spanning x `[0, width]` and
  y `[-height, 0]` (Seurat's image viewport), and spots drawn above it;
- spot diameter `Radius * pt_size_factor` in panel npc, where `Radius =
  spot_diameter_fullres * scalef / max(image dims)`; the grid `pch = 21`
  diameter (0.75 x size x viewport width) was measured in R;
- categorical fill from `hue_pal` (factors: over all categories, limits =
  present levels; character columns: sorted present labels) or `color_values`
  resolved over the sampled categories, NA grey50, legend right;
- continuous fill from `SpatialColors(100)` over that plot's (min, max),
  legend on top;
- the axis, ticks, text, panel background and grid blanked (Seurat `NoAxes`).

With `split_by`, one plot per split value in first-appearance order (missing
splits are not drawn), titled by the value and wrapped without a column count.
Several features give one composition per feature, as in R.

`facet_column` with one plot makes R call Seurat with crop = FALSE. Seurat
6.0.1's `GeomSpatial` then maps spots and image through the unexpanded image
range, so each panel shows the whole image with the spots at their
image-relative positions (also for non-square images). Python draws the same:

- one plot per facet level present among the sampled spots, in facet-level
  order (factor levels, else first appearance), titled by the level;
- panel range x `[0, width]`, y `[-height, 0]` with the default 5% expansion
  (`coord_fixed(xlim, ylim)`), image and spots placed in that unexpanded range;
- categories share one named palette over all sampled categories
  (`color_values`, else `hue_pal`), limits = the levels present in the panel;
- features share limits (`expression_range`, else the range of the sampled
  finite values) on `viridis_pal()(256)` or `expression_colors` with squish,
  legend on top.

With several features R forwards the facet column only as `split_by`, so those
plots are ordinary crop = TRUE split plots (first-appearance order), and
`expression_range`/`expression_colors` are ignored there (rejected in Python).

Rejected on this path, because R silently ignores them or produces a broken
plot: `y_direction`, `image`, `image_extent`, a non-default `point_size` /
`point_alpha`, `expression_range` / `expression_colors` (unless one faceted
plot), `order`, a `title` with `split_by` or `facet_column`
(it lands on an undrawn patchwork filler), and missing or blank sampled
categories (R draws them as `''`/NA levels). Coordinates must be finite and
exactly one library must be present; `library_column`/`image_mapping` cannot
be combined with `visium`.

## One explicitly registered image (Python extension)

Supply `image` as an in-memory RGB/RGBA ndarray (uint8 or finite floats in [0,1])
and `image_extent=(xmin,xmax,ymin,ymax)` with increasing finite bounds. The
extent is the caller's registration in the **same coordinate units** as spots
and defines the viewport. `y_direction` is mandatory even without an image:
`'up'` makes greater y higher; `'down'` makes greater y lower. Image row zero is
the screen top: ymax in up mode, ymin in down mode. No implicit image flip,
Seurat scale factor, crop conversion or pixel-to-spot alignment is performed.

A per-plot local plotnine geom draws a clipped Matplotlib AxesImage below
points, with coord_fixed and no global monkeypatch. The same image/extent is
repeated in split panels: use this only when every split shares registration.
Tests draw a known 2×2 RGB image, check rendered quadrant colors, extent,
transformed spot locations, physical equal-unit aspect, both y directions,
split replication and draw-then-save. The image buffer is copied.

## Explicit multi-library / multi-image preparation

The same two public functions support multiple slices without another plotting
framework. Specify `library_column` and `image_mapping` together. Mapping keys
are unique image IDs (panel order follows insertion order); each specification
names exactly one observed library. All observed libraries must be covered.
Several image IDs may name the same library, for example separate registered
histology images. They repeat that library's spots, not concatenate images.
Library IDs must be nonmissing, nonblank strings; unused categorical library
levels need not have mappings. Image IDs are not inferred from `uns['spatial']`.

```python
registrations = {
    'slice-A-hires': {
        'library': 'A', 'coordinate_unit': 'pixel', 'y_direction': 'down',
        'image': image_A, 'image_extent': (0, 2000, 0, 1000)},
    'slice-B-hires': {
        'library': 'B', 'coordinate_unit': 'micrometer', 'y_direction': 'up',
        'image': image_B, 'image_extent': (100, 500, 200, 800)},
}
prepared = prepare_spatial(
    adata, coordinate_key='spatial', library_column='library',
    image_mapping=registrations, features=['GeneA', 'GeneB'], source='X',
    split_by='condition', random_seed=42, order=True)
figure = plot_spatial(prepared, plot_n_columns=2)
```

`coordinate_unit` is a required declaration, not a unit conversion. Each extent
must already be registered to its library's x/y coordinates in that unit.
Directions may differ across images. Image row zero remains screen top. Omit
both `image` and `image_extent` for an explicitly mapped coordinate-only panel.
Do not pass global `y_direction`, `image` or `image_extent` to mapped plotting;
conflicting global overrides are rejected. No library spaces are overlaid,
translated, rescaled or treated as one common spatial coordinate system.

Preparation retains **one** full metadata table and one full table per feature,
adding a `Library` column. Raster arrays and extents are detached from caller
buffers. The prepared `image_mapping` holds the explicit registrations, not
copies of counts or per-image expression matrices. Counts/layers/raw/uns/obs
are not modified. NA and valid zero keep the single-image validity semantics.
Sampling uses a single global input-barcode cap and local seed, shared across
all features and images; it is **not** a per-library cap. A library/feature left
without any selected valid row raises an error naming its image and feature
rather than silently dropping the slice. Increase the cap or disable sampling.

Plotting reuses the single-image plotter, isolating each image on its own axes;
`split_by` facets are nested within each image's plot. A registration repeats
only across splits of its own library. Composition order is feature then image.
`plot_n_columns` controls composition columns; within-image split facets use plotnine's automatic layout.
Categorical levels follow first appearance over all selected rows and are shared across libraries. Continuous
scales share each feature's selected-data range across all libraries/splits,
unless `expression_range` supplies a common explicit clipping range. This is
color comparability, not spatial registration or joint biological inference.
Returned values remain one named preparation dict and one native plotnine plot
or composition, respectively. Neither function draws/saves automatically.

## R oracle and remaining limits

`tests/spatial/test_seurat_spatial_r_oracle.py` sources the unchanged
`plot_spatial.R` in the R 4.6.2 reference environment (Seurat 6.0.1,
`LC_ALL=C`) on fixed-seed synthetic data: a metadata-only Seurat object, and
VisiumV2 slices read with `Read10X_Image` from synthetic lowres/hires PNGs
(48 x 48, 96 x 96, and a non-square 48 x 80 lowres image) and scale factors.
For 13 fallback and 23 native cases (categorical with missing/blank labels,
factors, named/unnamed colours, genes/scores, order, expression_range with a
custom gradient, several features with `ncol`, facet/split columns with NA, a
constant feature, `pt.size.factor`, hires, and eight crop = FALSE facet cases
on square and non-square images) it
compares `ggplot_build()` per patchwork sub-plot with the built plotnine
figure: geoms, per-panel x/y/colour/fill/alpha, scale limits and mapped
colours, titles and legend titles, facet layout and labels, coord ratio,
y transform, panel ranges, legend position and blanked theme elements; on the
native path also spot size in npc, `crop`, image dimensions and the image
viewport (for crop = FALSE relative to the range the geom actually maps). Strings/order/NA/logicals/colours are exact, floats rtol 1e-10.
R's sampler, SpatialColors, viridis, hue and `wrap_dims` are checked directly.
Rejected options are checked against R to show that R ignores or breaks them,
and 14 R error branches also raise in Python. The pre-change implementation
fails every compared case.

Not covered: scattermore rendering (R uses it when installed; Python follows
the `geom_point` branch), Seurat image types other than VisiumV2, several
images per Seurat object, `image.alpha`, crop = FALSE without `facet_column`,
and pixels. The image
path takes one AnnData `uns['spatial']` library; there is no Seurat image-slot
discovery, automatic multi-library registration, scalebar, tissue masking,
assay selection, or forwarding of arbitrary R arguments. No deprecated
`colors` alias. External images for the extension path must be loaded by the
caller. Synthetic tests do not establish real tissue registration.

Example: `examples/seurat_spatial.py`. `multi_image_example()` returns a named
dict with the synthetic input, preparation, continuous composition and
categorical composition. The legacy `main()` retains its existing return
contract. Run from the checkout with
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg python -B examples/seurat_spatial.py`.
Only direct script execution explicitly draws/saves all three examples into a
temporary directory, removes that directory and closes figures. Nothing is
automatically persisted by the preparation or plotting functions.
