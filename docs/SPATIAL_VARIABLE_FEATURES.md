# Single-library native markvariogram

`spatial_variable_features.find_spatially_variable_features` computes the
translation-corrected, normalized mark variogram used by Seurat 5.4.0's
`FindSpatiallyVariableFeatures(selection.method='markvariogram')` ranking.
This is not Moran I, an arbitrary semivariance summary, or a fitted variogram.
No runtime R, normalization, SCT, RCTD, graph construction, plotting or saving.

## Contract

`source='X'`, `'layer:<name>'` or `'raw'`; raw has its own feature axis. `source=None`
takes the one source registered as natural-log1p normalized (`layer:lognorm` after
`normalize_log1p`). Seurat's default is `scale.data`; the normalized mark variogram
does not change when a feature is shifted or multiplied by a positive constant, so
log1p values rank as per-feature scaled values without clipping or regression do.
`coordinate_key` defaults to `'spatial'`.
Input is AnnData or sctidy_object. `features` are nonempty unique exact source IDs.
`coordinate_key` names a finite real n×2 obsm matrix; `library_column` must be
complete (`None` takes the recorded library column,
`uns['sctidy']['spatial']['library_column']`). `library` selects exactly one slice; all other libraries are ignored,
not pooled, including their expression values. At least three selected points,
noncoincident locations, and a positive finite rectangular bounding box are
required. `units` is mandatory and descriptive; no conversion or inference.
Coordinate columns use identical units and Euclidean geometry. Scale/rotate
coordinates deliberately: the rectangular window is axis aligned.

Output is ONE detached native DataFrame in requested feature order:
`feature_id, library, n_obs, r_metric, r_requested, r_used, status, rank,
spatially_variable`. Smaller metrics rank first (stable input-order ties).
`n_features=2000` marks at most that many valid features, not a significance
threshold; zero selects none. There are no p-values or biological-replicate
claims. Zero expression remains zero. Constants and nonfinite marks are
retained with NA metric/rank/flag and explicit status, with one RuntimeWarning.
No missing values are imputed or observations silently deleted. Finite signed
scaled expression is permitted. Numeric overflow is also an undefined row.
Counts, raw, obs/var metadata, coordinates and uns are never written.

## Exact observed algorithm and boundaries

For the bounding rectangle W, use the spatstat default
`rmax=min(shortside(W)/4,sqrt(1000*area(W)/(pi*n)))` and 513 radii from 0 to
rmax. Ordered distinct close pairs within rmax have distance d and translation
weight `min(100,area(W)/((width-|dx|)*(height-|dy|)))`.
The curve is the ratio of two Gaussian-smoothed weighted distance sums:

`gamma(r) = sum K_h(r-d_ij)*w_ij*(m_i-m_j)^2/2 /
            (var_population(m)*sum K_h(r-d_ij)*w_ij)`.

To match actual default spatstat, sums are evaluated with R density.default's
linear mass binning, extended FFT grid, nonnegative clipping and linear
interpolation, not exact unbinned KDE. Bandwidth is R nrd0 on **ordered** pair
distances, ignoring weights. The same bandwidth is used in both sums. Seurat's
dataframe mark recursion uses population variance (not the sample variance in
the outer markvario call). `r_metric=5.0` selects the nearest grid point;
nonnegative real values are accepted, and values outside support clamp to the
endpoint as Seurat does. Inspect `r_used` and attrs, especially when units differ.

Only the translation curve used by ComputeRMetric is evaluated. Isotropic
curves, binning/x.cuts/y.cuts, multi-slice pooling, polygons, alternate smoothing,
permutations, and mutation of AnnData are outside this bounded API. Sparse
expression is handled feature-by-feature; not globally densified. Coordinate
pairs can be quadratic: `max_pairs=2000000` bounds ordered close pairs and is
checked before allocating pair arrays, but is not a total process memory limit.
No pairs in default range raises ValueError rather than inventing a score.

**Numerical difference:** when the selected smoothed denominator is at most
`100 * machine_epsilon * max(denominator_curve)`, return NA with
`status='insufficient_density'`. In essentially empty distance tails, R and
NumPy FFT roundoff produce different ratios of tiny numbers (even different
NA/Inf locations); those are not reliable variogram estimates. Supported grid
and irregular-coordinate R comparisons are covered by the R oracle tests. This
explicit guard is not a replacement smoothing method.

The current environment has no scikit-gstat, GSTools or Squidpy installation;
NumPy/SciPy do not expose this spatstat markvario pipeline as a thin wrapper. A minimal
algorithm adaptation therefore uses existing NumPy FFT and SciPy cKDTree
primitives. Source versions, licenses and actual installed-source hashes:
[licenses/markvariogram](../licenses/markvariogram/NOTICE.md). New derived module
is GPL-2.0-or-later. This is a numerical implementation, not a claim of general
Seurat object compatibility or scientific validation on real samples.

## Executable synthetic example

```python
import anndata as ad
import numpy as np
from scipy import sparse
from sctidy.spatial.variable_features import find_spatially_variable_features

xy = np.array([(x, y) for y in range(9) for x in range(9)], dtype=float)
a = ad.AnnData(sparse.csr_matrix(np.column_stack([xy[:, 0], xy.sum(1) % 2])))
a.var_names = ['gradient', 'checker']
a.obs['library'] = 'slice1'
a.obsm['spatial'] = xy
result = find_spatially_variable_features(
    a, source='X', features=['gradient', 'checker'], coordinate_key='spatial',
    library_column='library', library='slice1', units='synthetic grid step',
    r_metric=1, n_features=1,
)
assert result['rank'].tolist() == [1, 2]
assert result.spatially_variable.tolist() == [True, False]
```

Implementation validation uses synthetic grid/irregular coordinates, genuine
local Seurat/spatstat offline R oracles, sparse/dense comparisons, missing/zero
and nonmutation tests. Real research-data validation is separate.
