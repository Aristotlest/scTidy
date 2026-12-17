# Native anchor label transfer: bounded Seurat 6.0.1 branch

`sc_anchor_transfer` implements actual reciprocal anchors, shared-neighbor
anchor scoring and anchor-weighted categorical transfer. It is separate from
the unchanged `sc_label_prediction` reference-PCA uniform-kNN baseline.
This is **not** a full replacement of Seurat.

## Exact supported contract

- Native in-memory AnnData or sctidy_object; explicitly selected `X`, `raw`, or
  `layer:<key>` sources already containing nonnegative LogNormalize expression
  in matching units. No normalization, HVG selection or counts inference.
- Explicit unique features present in both sources, or `features=None` to use
  reference `var['highly_variable']` (boolean, no missing values), in var order
  and intersected with both sources. Missing/empty HVGs error; no HVGs are computed.
  This follows Seurat's ordered intersection; a boolean mask cannot reconstruct
  an external Seurat ranking. Arrange var or supply ordered features explicitly.
  Zero-variance features
  and numerically deficient requested dimensions reject rather than silently
  dropping genes or reducing rank. Cells are canonicalized by ID internally.
- `normalization_method='LogNormalize'`, `reduction='pcaproject'|'rpca'|'cca'`,
  scale TRUE, PCA/CCA computed afresh, dims 1..npcs (see "rpca and cca" below).
  `reduction='jpca'` raises Seurat 6.0.1's own validation error. Declared **exact mode** uses
  `approx_pca=False` (Seurat `approx.pca=FALSE`, full `prcomp`) and
  `nn_method='exact'` (Euclidean, RANN eps=0 oracle).
- Anchor search defaults to L2-normalized projected PCs; `l2_norm=False` is
  available. Default `k_anchor=5`, `k_score=30`, `k_filter=None` (upstream default
  `k.filter=NA`, so the filtering stage is explicitly disabled, not emulated).
  Both datasets must contain at least max(k_anchor,k_score)+1 cells.
- Integer `k_filter` enables Seurat FilterAnchors before scoring. TopDimFeatures
  uses balanced positive/negative PC loadings, features.per.dim=100 and
  max.features=200 (strictly exclusive, raised to twice the PC count if larger),
  with R ties-to-even rounding. Filter neighbors search query expression from
  reference expression in row-L2-normalized, unscaled LogNormalize space.
  If k_filter exceeds query size, filtering is disabled with a warning; if it
  exceeds reference size, all anchors are retained with a warning, as in R.
- Transfer defaults to **unnormalized** projected query PCs, k_weight=50,
  sd_weight=1. The caller supplies an exact-reference-ID-indexed categorical
  Series (homogeneous strings or integers). Full class scores are reported,
  not calibrated probabilities or OOD scores.
- No R production bridge, hidden fallback, mutation, autosave, registry update,
  or expression retention in the anchor result. Lower-level functions do not
  write metadata; the wrapper below explicitly applies prediction metadata.

## SCT (`normalization_method='SCT'`): the Azimuth mapping path

Azimuth 0.5.1 `RunAzimuth` maps a query with Seurat `FindTransferAnchors(normalization.method
= "SCT", reference.reduction = "refDR", k.filter = NA, n.trees = 20)` and `TransferData(k.weight
= 50)`. The scTidy port reproduces that Seurat 6.0.1 branch for `reduction='pcaproject'`:

- Reference: a `run_sctransform` result (`sct_key`, default `'sct'`: record in
  `uns['sctidy']['sctransform']`, model columns `var['<key>_theta' | '_intercept' | '_log_umi' |
  '_residual_mean']`, scale.data in `obsm['<key>_scale_data']`). `reference_source` must be
  `None`. `features=None` takes the record's variable features (residual-variance order)
  present in the query and in scale.data, as Seurat's `intersect(VariableFeatures, query
  features)` followed by `intersect(features, rownames(scale.data))`. Requested features
  outside scale.data raise (Seurat would recompute their residuals with `GetResidual`; run
  `run_sctransform(..., return_only_var_genes=False)` to keep every model gene). The reference
  PCA is a full PCA (`prcomp`) of those scale.data columns; no ScaleData step.
- Query: raw UMI counts (`query_source`, nonnegative integers; `normalization_method='SCT'`
  fixes this scale, so there is no separate scale argument).
  `FetchResiduals_reference`: `log_umi = log10(total counts over all genes of the source)`,
  `mu = exp(intercept + slope * log_umi)`, variance `mu + mu^2 / theta` floored at 0.04
  (Seurat evaluates `min_variance = 'umi_median'` with a fixed median of 1, not the
  reference's value), Pearson residuals clipped at `+/- sqrt(query cells)`, minus the
  reference residual mean, then clipped at the reference clip range (`sct.clip.range`).
  The residuals are multiplied by the reference loadings without rescaling (the SCT
  branch of `ProjectCellEmbeddings`). Zero-total query cells raise (log10(0)).
- Anchors, scores and `transfer_anchor_labels` are the pcaproject path above. Seurat sets
  `k.filter = NA` whenever it recomputes SCT residuals, so `k_filter` must be `None`;
  `run_seurat_label_transfer` ignores its `k_filter=200` default under SCT.
- Exact mode as elsewhere: full PCA instead of irlba, exact neighbours instead of Annoy
  (Azimuth's reference `refdr.annoy.neighbors` index is cosine Annoy, `k.param = 31`; on unit
  vectors the exact Euclidean order is the cosine order). Provenance method
  `seurat_6.0.1_sct_pcaproject_exact_v1` records `sct_key`, the clip ranges and the query
  min variance.
- Not ported from Azimuth: supervised PCA (`spca`, needs a WNN graph), the Annoy reference
  index, `MappingScore`, `IntegrateEmbeddings`/UMAP projection, gene-name conversion,
  `AzimuthReference` objects and the Shiny app. SCT with `rpca`/`cca` (which SCTransforms the
  query) is not implemented.

The Azimuth R package itself could not be installed into the reference R 4.6.2 library
(hdf5r needs the HDF5 high-level library, absent from that environment; Signac 1.x fails to
compile against Rcpp 1.1.2), so the oracle runs the Seurat calls RunAzimuth makes.

## Metadata application wrapper

`run_seurat_label_transfer(reference, reference_label_column, object, ...)` reuses the exact backend described here. Sources and LogNormalize scale remain explicit; features default to existing reference HVGs. `return_type='query'|'predictions'|'both'` selects one result; both returns a named dict. Defaults are `metadata_prefix='Transfer_'`, `overwrite=True`, `inplace=False`. Optional inclusive `min_prediction_score` and `min_score_margin` thresholds produce rejection/label columns without altering raw class scores. Nonfinite scores reject when thresholds are requested. False rejects collisions before anchor computation. True replaces only fixed prediction fields and the literal prefix's `prediction_score_` namespace (fixed fields `predicted_id`, `predicted_label`, `prediction_rejected`, `prediction_score_max`, `prediction_score_margin`; Seurat `predicted.id`/`prediction.score.*` with dots replaced); unrelated metadata survives. No automatic save occurs. This wrapper adds metadata application; the lower-level functions remain read-only.

## Mapping score and query mapping (`mapping_score`, `map_query`)

Both take a `reduction='pcaproject'` anchor set (LogNormalize or SCT), as Seurat does: its
MappingScore reads `pcaproject.l2` and MapQuery integrates `pcaproject`.

- `mapping_score(anchor_set)` ports Seurat 6.0.1 `MappingScore.AnchorSet` /
  `MappingScore.default` with exact neighbours (`nn.method='rann'`). On the L2-normalized
  pcaproject embedding (dims `1..n_dims`): forward `FindWeights` of the query cells over
  the unique query anchor cells (`k_weight`, sd 1) projects them into the reference; the
  reverse `FindWeights` (anchors deduplicated by reference cell, first row kept; every
  anchor row sharing the selected anchor's query cell is expanded, a row reached twice
  keeps its later value as Eigen `setFromTriplets` with `dup = last` does) projects them
  back. `ComputeSNN` on the first `k_snn` query neighbours and `ScoreHelper` then give the
  ratio of transition probabilities to the back-projected cell's neighbours versus the
  original `k_smooth` neighbours, clipped at 1. As in R, the query neighbours are found on
  all pcaproject.l2 dimensions and the corrected cells in dims `1..n_dims`. Seurat's
  default `ndim=50` fails when fewer dims exist; `n_dims=None` uses all `n_pcs`.
- `map_query(anchor_set, reference)` ports MapQuery's `IntegrateEmbeddings` (`ref.pca`):
  query pcaproject minus `W^T (query anchor - reference anchor)` with TransferData's
  weights on unnormalized pcaproject (MapQuery reuses them). `ProjectUMAP` is followed in
  its algorithm: the `n_neighbors` (30) nearest reference PCA cells of each corrected
  query cell (cosine: Euclidean distance of unit vectors, Annoy's angular distance),
  fuzzy memberships, initialization at the weighted mean of the neighbours' reference
  UMAP coordinates and UMAP's transform optimisation with the reference fixed. It runs in
  umap-learn 0.5.9.post2 (`smooth_knn_dist`, `compute_membership_strengths`,
  `init_graph_transform`, `optimize_layout_euclidean`; single-threaded, seeded), not
  uwot `umap_transform`, so coordinates are not R's. `a`/`b` come from the reference
  UMAP's `uns[...]['params']` (scanpy / `run_seurat_umap`). The reference UMAP does not
  have to be built from the anchor PCA; Seurat likewise searches neighbours in
  `reference.reduction` and only places them with the UMAP model.
- `run_seurat_label_transfer(..., mapping_score=True, umap_key='X_umap')` adds
  `<prefix>mapping_score` and `obsm['X_ref_pca']` / `obsm['X_ref_umap']`, the outputs
  Azimuth adds.

`tests/annotation/test_anchor_mapping.py` compares `mapping_score` with R
`MappingScore(nn.method='rann')` on three settings (including `ndim` below the anchor
dims and `subtract.first.nn=FALSE`; maximum difference about 2e-15) and the corrected
embedding with MapQuery's `ref.pca` (FindWeights traced to rann; about 3e-13), on
synthetic data with a query population absent from the reference. The UMAP projection
is tested for reproducibility and for landing query cells next to their reference
population.

## rpca and cca (`reduction=`, `weight_reduction=`)

- `rpca`: reference and query are each ScaleData'd with their own statistics and
  PCA'd independently. ReciprocalProject gives `rpca.ref` (reference PCs plus
  query projected on reference loadings) and `rpca.query` (reference projected on
  query loadings plus query PCs). With `l2_norm=True`, columns are divided by the
  sd over all cells and rows are L2-normalized for the anchor search, and the
  `rpca.ref` weighting space is the sd-scaled (not L2) embedding, as in R.
  AA/BB/BA neighbors use `rpca.ref`; AB uses `rpca.query`. FilterAnchors uses
  reference PCA loadings. Extra outputs: `reciprocal` (query PCA, query loadings
  and both reciprocal projections).
- `cca`: each dataset is scaled on its own; every cell is standardized over
  features (n-1); CCA is the exact SVD of the cross product (R `RunCCA` uses
  irlba with seed 42). Columns are signed so the first input reference cell is
  nonnegative, embeddings are not L2-normalized in the `cca` weighting space,
  and filter loadings are `ProjectDim` loadings (combined scale.data x CCVs).
  Fewer than 50 features warns as in R.
- `weight_embeddings` lists the spaces TransferData may weight on:
  pcaproject -> `pcaproject`; rpca -> `pcaproject` (reference-statistics
  projection, R default) or `rpca_ref` (Seurat `rpca.ref`); cca -> `cca` only. As in R, `cca` with
  the default `weight_reduction` fails with "Specified weight_reduction
  (pcaproject) is not present"; pass `weight_reduction='cca'`.
- Anchor rows follow R's order (reference cells in input order, then
  reciprocal rank). FindWeights truncates at k_weight anchors across duplicated
  query cells, so the row order changes weights, not only display.
- `run_seurat_label_transfer(..., reduction='pcaproject', weight_reduction=None)`
  forwards `reduction` to FindTransferAnchors and `weight_reduction`
  (None -> `pcaproject`) to transfer, like the R wrapper.

## Computation and provenance

1. Reference feature means and sample SD (ddof=1); ScaleData center/scale with
   upper-only clip at 10. Full PCA centers the scaled reference again (important
   when clipping activates), then uses singular-value-weighted cell embeddings.
2. Query uses reference means/SD and upper-only clipping, then multiplies by
   reference loadings. It does **not** subtract the second PCA center.
3. Exact AA/BB (self included) and AB/BA neighbors; reciprocal top-k_anchor
   pairs, ordered as upstream's reciprocal-rank-first R matrix traversal.
4. k_score neighborhoods combine within-dataset and opposite-dataset neighbors.
   Count shared members, rescale using R type-7 1% and 90% quantiles, clip [0,1].
   Equal quantiles reject because upstream scores become undefined.
5. FindWeights searches unique query-side anchor cells in raw projected PCs.
   Compute `affinity = 1 - distance / kth_distance`. Expand each query anchor
   cell to its anchors in anchor-table order; truncate to **k_weight anchors**,
   not k_weight unique cells. This seemingly unusual behavior is in upstream
   FindWeightsC and is essential when multiple reference anchors share a query.
6. Raw anchor weight is `1-exp(-affinity*anchor_score/(2/sd_weight)^2)`;
   column-normalize; multiply transposed weights by anchor reference-label
   indicators to obtain every class score. Classes follow first occurrence in
   canonical reference-cell order; score ties choose first class, like upstream
   which.max. Zero bandwidth or zero total weight rejects (no fabricated result).

One call returns one named dict. Anchor output contains the anchor table,
reference/query embeddings, loadings, feature statistics and provenance; no
large expression copies survive. Transfer output contains predictions, full
class scores, sparse anchor-by-query weights, anchor index and provenance.
Columns of weights match original query order, rows match anchor-table order.
Feature/cell IDs and all chosen parameters remain available for audit.
sctidy_object.find_transfer_anchors(reference, **parameters) uses self as query;
transfer is a separate function because it needs no mutable query object.

Exact search evaluates distances in query blocks and retains only selected
neighbors. It still takes quadratic time for a self-query. The CCA reduction
also needs a dense cross-product. The `max_dense_bytes` check estimates
allocations before materialization and weighting. Peak RSS can differ.
Distance ties use canonical cell order, but RANN/Annoy tie order is not portable;
no identical tied-anchor claim is made. Full SVD has sign/basis freedom; tests
align signs only on fixtures with distinct singular values. No RNG is used by
native exact mode. Seurat approximate PCA and Annoy have RNG/backend effects.

Python uses exact methods instead of R's default approximations, so results are close to R but not bit-identical: full PCA and exact
neighbors replace R's default approx.pca=TRUE and nn.method='annoy'.
`run_seurat_label_transfer` defaults to `features=None`, `k_filter=200`, matching
the R wrapper; `find_transfer_anchors` keeps its disabled-filter default.
Sources and LogNormalize scale must still be explicit.

## Explicitly not implemented

SCT with `rpca`/`cca`, LSI (`lsiproject`), integrated
or custom embeddings, supplied reference reductions/neighbors, mapping.score.k (MappingScore
recomputes the query neighbours, as Seurat does without it), MappingScore/MapQuery on
rpca/cca anchor sets, bitwise uwot UMAP coordinates,
project.query=TRUE, arbitrary dims, scale=FALSE, custom feature means/SD,
Annoy (`nn.method='annoy'`), randomized irlba (`approx.pca=TRUE`), custom
max.features/features.per.dim, continuous/feature transfer,
weight reductions `pca`, `lsi`, `lsiproject`, `l2_norm=True` with `rpca_ref`
and custom reductions, bridge
sets, prediction assays and persistence. Named unsupported
options in the API raise NotImplementedError; unknown kwargs raise TypeError.
These are not silently mapped to another estimator.

## Synthetic validation

`tests/annotation/test_sc_anchor_transfer.py` requires the prescribed R environment with
Seurat **6.0.1**, RANN **2.6.3** and RcppAnnoy **0.0.23** under R 4.6.2 (all asserted, no
skip; both oracle tests set `R_LIBS_USER` to the reference R library). It invokes actual high-level
FindTransferAnchors, compares scaling, reference loadings/PCs, projected PCs,
ordered anchors and scores. It compares exact-mode normalized weights and full
class scores with actual TransferData: because TransferData does not expose
nn.method, a test-only trace explicitly sets FindWeights's method to RANN.
A separate direct exact FindWeights comparison is retained. An unmodified
Annoy TransferData diagnostic is exported separately, not mistaken for exact
output; on this fixture it has the same weight support as the exact path and
differs by at most 7.6e-8 (Annoy float32 distances), asserted as <1e-6. Fixed tolerances: scaling 2e-12; PCA/projection 2e-10; anchors exact;
anchor scores 1e-12; exact weights/full class scores 2e-10. No tolerance is
relaxed to absorb approximate-backend differences.

Hand-derived weighting tests cover duplicate-anchor expansion and truncation;
other tests cover ID permutations, raw/layer/dense/CSR/CSC, nonmutation,
missing genes, rank, exact ties, uncovered queries and unsupported branches.
Only synthetic data are used. Lower-level calls do not write metadata;
the wrapper applies metadata to an independent query by default.

`tests/annotation/test_sc_anchor_transfer_rpca_cca.py` (100 reference / 120 query cells
with unsorted names, 60 genes) runs the actual R wrapper and FindTransferAnchors
for rpca (default and `rpca_ref` weights) and cca (`weight_reduction='cca'`),
with and without k.filter=20 and l2.norm. Exact mode in R: a trace sets
FindTransferAnchors/FindWeights to RANN and approx.pca=FALSE, and a trace on
`RunCCA.default` replaces irlba with base `svd` (call count asserted). Results:
anchor pairs and row order identical; scores atol 1e-12; CCA embeddings and
loadings 1e-10 / 1e-9 without sign alignment; rpca embeddings 1e-10 after PC
sign alignment; predicted.id (Python `predicted_id`) identical and class scores atol 1e-10. The R
error texts for cca with default weighting and for jpca are asserted. Diagnostic
only: R's default irlba CCA gives the same anchors on this fixture and differs
from the exact SVD by 1.5e-6 in the embeddings.

`tests/annotation/test_sc_anchor_transfer_filter.py` adds two 240-reference/630-query,
260-gene synthetic scenarios: k.filter=200 with explicit features and with
features=NULL. Both actually remove anchors and exercise max.features=200.
It compares TopDimFeatures sets, filtered-anchor Jaccard, anchor scores,
prediction labels and maximum prediction.score.max (Python `prediction_score_max`) difference against exact
Seurat/RANN, plus label agreement against default approximate PCA/Annoy.

`tests/annotation/test_sc_anchor_transfer_sct.py` (360 reference / 180 query cells, 240
genes, Poisson counts from three programs) runs Seurat 6.0.1 `SCTransform(vst.flavor = "v2",
variable.features.n = 120)`, `FindTransferAnchors(normalization.method = "SCT", npcs = 12,
approx.pca = FALSE, nn.method = 'rann', eps = 0, k.filter = NA)` and `TransferData(k.weight =
50)` with FindWeights traced to RANN. With R's own SCT model injected into the record layout:
selected features identical, reference and projected query PCs atol 1e-10 after sign
alignment, `FetchResiduals_reference` residuals atol 1e-12, all 492 anchors and their order
identical, scores atol 1e-12, class scores atol 1e-10, labels identical (observed differences
~1e-12 / 1e-15). End to end with scTidy's `run_sctransform`: variable features identical,
labels identical, `prediction_score_max` atol 1e-8 (observed 1e-15). Contract tests cover the
residual formula by hand (Poisson `theta = Inf`, variance floor, both clips), provenance,
query-order invariance, nonmutation, the `k_filter` rule, the object method and validation.

Run the external-cwd example with an installed/editable scTidy (no PYTHONPATH):

```bash
cd /tmp
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
 python -B \
 examples/anchor_transfer_example.py
```

Pinned source, license and file hashes: `licenses/seurat/NOTICE.md` and
`licenses/seurat/SOURCE-HASHES.json`. Next extensions require separate source
inspection, oracle and acceptance: no silent expansion of supported branches.

## Seurat 6.0.1 alignment (2026-11-28)

The port was written against Seurat 5.4.0 and re-validated against Seurat 6.0.1 (R 4.6.2,
SeuratObject 5.4.0). A deparse diff over the call closure of FindTransferAnchors and
TransferData (140 Seurat functions) found 40 changed functions. FindTransferAnchors,
TransferData, FilterAnchors, FindAnchorPairs, FindNN, ProjectDim, ReciprocalProject and
TopDimFeatures are unchanged. The changes on the exact LogNormalize path are threading
arguments and C++ re-implementations (Standardize, ComputeSNN, FindWeightsC,
ScoreAnchors via CountAnchorSharedNeighbors, the ScaleData fast path). The unchanged
oracle tests pass with their original tolerances. Two behavioural changes do not affect
exact mode:

- Seurat 6.0.1 `RunCCA.default` switches from irlba to RSpectra (tol 1e-10) when the
  number of reference cells times the number of query cells is at least 1e6. scTidy
  always uses an exact SVD, and the cca oracle replaces R's solver with base `svd`.
- `RunPCA.default` additionally caps npcs at nrow-1.

The provenance method IDs changed from `seurat_5.4.0_...` to `seurat_6.0.1_...`.

