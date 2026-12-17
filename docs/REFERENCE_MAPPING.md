# Bounded reference mapping / label prediction

`sc_label_prediction.fit_reference_mapping` fits one reference-only centered PCA;
`sc_label_prediction.map_query_labels` projects queries into that frozen basis and
predicts labels by uniform Euclidean kNN. This adds reusable fit/map capability to
the existing label-prediction module, not a new biological prediction method.
These read-only functions return named dictionaries and accept native AnnData or
sctidy_object. There is no writer, persistence, download, normalization, integration,
UMAP or batch correction. Existing `transfer_cell_labels` remains **exact shared
barcode copying**, not inference; `sc_annotation_transfer` is unchanged.

## Difference from the existing one-shot API

`predict_cell_labels` and `apply_cell_label_prediction` keep their existing contracts
(see `LABEL_PREDICTION.md`); the one-shot call does not construct a frozen model.
Both APIs use reference-only centered PCA and uniform Euclidean kNN, but their
explicit policies are intentionally not interchangeable:

- One-shot accepts homogeneous nonblank string or non-bool integer labels, sorts
  classes and reference cell IDs, and resolves vote ties by sorted class order
  without automatically rejecting them. Frozen fit/map preserves label dtypes,
  uses first-observed class order and original reference row order, and rejects
  vote ties.
- One-shot can select the shared feature intersection when `features=None` and
  requires `same_scale=True` plus a nonblank scale description. Frozen fit/map
  requires explicit ordered `genes`, all fitted genes in each query, and declared
  nonnegative `log_normalized` expression.
- One-shot retains its explained-variance-based numerical rank test and existing
  resource estimate. Frozen fit/map retains the singular-value rank test below,
  separate fit/map memory guards, batched projection and optional nearest-distance
  rejection. Neither API silently clips the requested rank.
- One-shot returns its existing five-column table with provenance for explicit
  metadata application. Frozen fit/map returns the model/result dictionaries below;
  they are not inputs to the existing one-shot apply function.

Choose the API deliberately; this consolidation changes organization, not either
API's validation, selection, ranking or tie policies.

## Explicit input contract

Both calls read `source` (`X`, `layer:<key>`, or `raw`) and the declaration
`expression_scale='log_normalized'`. `source=None` takes the source registered as
natural-log1p normalized in `uns['sctidy']['sources']` (`'layer:lognorm'` after
`normalize_log1p`), and `expression_scale=None` takes `'log_normalized'` from that
registered kind; a source registered as counts, or not registered, raises and asks for
the value. The declaration (explicit or registered) is an assumption, not a scale
verified from values. Reference and query must
already have scientifically comparable log-normalization, units and gene identity.
Do not pass counts or independently standardized values. This core performs no
normalization or scaling. Nonnegative finite real selected values are required;
unselected expression is not scanned. Counts and all input metadata stay unchanged.

Fit requires `label_column` and a nonempty unique ordered `genes` sequence. Gene names
are exact, case-sensitive IDs, with no symbol alias guessing. Query must contain
**every fitted gene** on its selected source axis; columns are reordered by name.
Extra query/raw genes are ignored. The basis never changes to a query intersection.
Duplicate IDs on native or selected raw axes, missing genes/labels, backed/empty
objects and unsupported arrays are rejected. Labels must be hashable scalars and
have at least two observed classes; unused categorical levels remain preserved.
Labels are not coerced to strings. Valid integer zero is not a missing sentinel.

## Fitting and model

Defaults: `n_components=20`, `random_seed=0`, `max_dense_bytes=268435456` (256 MiB).
Choose an explicit smaller component count for small datasets. The requested count
must be <= min(reference cells - 1, selected genes) and every retained singular
value must exceed `eps * max(n_cells, n_genes) * largest_singular_value`.
Zero variation or degenerate requested dimensions are rejected, not silently
clipped. PCA uses sklearn `PCA(svd_solver='full', random_state=random_seed)`, centered,
unscaled, unwhitened, fit only on reference. Full SVD is deterministic without
random sampling; seed is validated and recorded, not a promise of bitwise
cross-platform numerical identity.

The dict contains `kind`, `genes`, `mean`, `components`, `explained_variance`,
`reference_embedding`, `reference_labels`, `label_codes`, `classes`, detached full
reference `obs`, and `params`. No dense reference expression is retained. Treat it
as a trusted fitted model, not an untrusted deserialization schema. Do not edit
internal arrays between calls. Mapping does not mutate the model.

## Mapping, ties and rejection

Defaults: `k=15`, `min_support=None`, `max_distance=None`, `batch_size=256`,
`max_dense_bytes=268435456`. `k` must be an integer in [1, reference rows].
Booleans are not valid integers, seeds, thresholds or memory limits. Seed is in
[0, 2**32 - 1]; component counts, batches and memory limits are positive integers.
`min_support` is optional in [0, 1]; `max_distance` is optional finite nonnegative.
Equality at either threshold is accepted, unless the vote is tied.

For each query the k smallest PCA Euclidean distances vote equally, **including
zero-distance neighbors**. Equal geometric distances use reference row order,
including ties at the k boundary. This makes row-order dependence explicit.
Vote ties are always rejected; their candidate is the first tied class in reference
class occurrence order. `support` is top votes/k; `margin` is (top - runner-up)/k
(zero for vote ties). `max_distance` rejects when the **nearest** reference distance
exceeds the threshold. Reasons have precedence `vote_tie`, `low_support`,
`max_distance`, `accepted`. No candidate is erased by rejection.

The result dict contains:

- `predictions`: query-indexed DataFrame, original query order, with
  `candidate_label`, `predicted_label` (real NA if rejected), `accepted`, `support`,
  `margin`, `nearest_distance`, `reason`. Categorical levels/order and nonstring
  label values are preserved; rejected NumPy integer labels use object dtype to
  avoid float coercion, and nullable/categorical types remain supported.
- `query_embedding`: query PCA coordinates, not UMAP or a corrected expression.
- `obs`: full detached original query metadata, with no predictions written into it.
- `genes` and `params`: fitted gene order and explicit mapping/reference settings.

Ordinary nested metadata, including DataFrame object cells and attrs, is copied
using the existing recursive helper. Arbitrary user-defined deepcopy behavior is
not a security/isolation guarantee. Nothing is implicitly saved or applied.

## Bounded work and limitations

Before conversion, a conservative float64 working-array estimate is checked
against `max_dense_bytes`. Fit includes selected expression, SVD workspace estimates,
components and coordinates; query includes selected expression, batch working
arrays, embeddings and reference-length neighbor work. This is an allocation guard,
**not a process RSS hard cap**: metadata, sparse structures, Python/sklearn/BLAS
internal overhead are not comprehensively bounded. Dense selected reference
expression is required; oversized requests fail rather than silently selecting
another method. Sparse raw is sliced to fitted genes before any dense conversion.
Query projection is batched; neighbor search uses sklearn public APIs one query
at a time, with one reference-length distance/index vector, not a full
query-by-reference dense matrix. All reference neighbors are requested per row to
resolve k-boundary ties deterministically. This favors transparency over large-atlas
throughput; CPU cost remains proportional to query x reference x components.

Support, margin and distances are **not calibrated probabilities**. A distance
threshold is an explicit geometric rule, not calibrated out-of-distribution
recognition. Dataset shift, missing reference cell types, annotation errors,
reference imbalance and preprocessing/batch differences can produce confident
wrong labels. Distances in retained PCA dimensions ignore discarded variation.
Synthetic tests establish implementation contracts, not biological accuracy.
No real-data validation or atlas performance claim is made.

See `examples/reference_mapping.py` for an executable linear synthetic example.
This implementation uses existing numpy/scipy/pandas/sklearn public APIs; no
algorithm source is downloaded or vendored. The existing whole-wheel ambient
GPL2/GPL3 release boundary remains unresolved: a successful technical build is
**not legal clearance** to release the wheel.
