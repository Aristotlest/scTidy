# Spatial niches: `build_niche_assay`

`spatial_niche.build_niche_assay(data, *, coordinate_key='spatial', groupby, library_column=None, n_neighbors=20, n_niches=4, n_start=30, max_iter=10, random_seed=1, key_added='niches', overwrite=False, inplace=False)` ports Seurat 6.0.1 `BuildNicheAssay(object, fov, group.by, neighbors.k, niches.k)`. Each cell is described by the cell-type (label) composition of its spatial neighbourhood, and the cells are clustered into niches with k-means.

## Algorithm (Seurat 6.0.1, R 4.6.2)

1. Labels are taken from `obs[groupby]`. Columns follow R's `sort(unique(labels))`: the present categories in category order for a categorical, otherwise sorted strings (C-locale order).
2. Neighbourhoods use the `n_neighbors` nearest cells in `obsm[coordinate_key]` (exactly two finite columns), Euclidean, with the cell itself included. This is `FindNeighbors(coords, k.param = neighbors.k, compute.SNN = FALSE)$nn`.
   - When a library has fewer cells than `n_neighbors`, Seurat's rule `k.param <- n - 1` applies, with its warning.
   - The label counts are `nn %*% onehot` and are stored as `obsm[key_added + '_counts']` (int64, cells x labels).
3. Every label column is centred and scaled over all cells with Seurat's sparse `ScaleData` arithmetic (`FastSparseRowScale`, `src/data_manipulation.cpp`):
   - `mean = sum / n` and `sigma = sqrt((sumsq - sum^2 / n) / (n - 1))`;
   - each value is `(x - mean) * (1 / sigma)`, clipped above at `scale.max = 10`;
   - a column with zero variance stays 0.
   - The counts are integers, so the result is bit-identical to Seurat's. It is stored as `obsm[key_added + '_scaled']`.
4. The scaled matrix is clustered with R `kmeans(x, centers = n_niches, nstart = 30, iter.max = 10)` (Hartigan-Wong). The port (`sctidy/_r/kmeans.py`) translates R 4.6.2 `kmns.f` (AS 136) and the `stats::kmeans` wrapper:
   - initial centres are rows of `unique(x)` drawn with `sample.int` on R's Mersenne-Twister stream after `set.seed(random_seed)`, one draw per start;
   - the start with the smallest `sum(withinss)` is kept;
   - R's errors (empty cluster, more centres than distinct points) become `ValueError`;
   - R's warnings ("did not converge in N iterations", Quick-TRANSfer step limit) become `UserWarning`.

Seurat does not seed `kmeans` inside `BuildNicheAssay`; it uses the session RNG. `random_seed=s` therefore equals `set.seed(s); BuildNicheAssay(...)` in R.

## Outputs and conventions

The default returns a detached object of the input type (AnnData or `sctidy_object`); `inplace=True` writes into and returns the input. Existing destinations require `overwrite=True`. Written:

- `obs[key_added]`: categorical niche `'1'..str(n_niches)` (R's integer cluster as a string category);
- `obsm[key_added + '_counts']` and `obsm[key_added + '_scaled']`: label columns in the order of `uns[key_added]['groups']`;
- `uns[key_added]`: `groups`, k-means `centers` (niches x labels), `withinss`, `tot_withinss`, `totss`, `betweenss`, `size`, `iter`, `ifault`, `n_neighbors_used` and all parameters (h5ad-serialisable).

## Multiple libraries (scTidy extension)

Seurat builds niches for one FOV at a time. With `library_column`:

- neighbours are searched within each library only, so tissue sections never share neighbours even when their coordinate frames overlap;
- scaling and k-means then run once over all cells, so niche labels are comparable across libraries.

`n_neighbors_used` is recorded per library. Without `library_column` all cells are treated as one FOV, which is the Seurat behaviour. For per-section niches as in Seurat, call the function on each library separately.

## Deviations and limits

- Neighbour search is exact (`scipy.spatial.cKDTree`). Seurat's default uses an Annoy index (`n.trees = 50`), which is approximate in general.
  - On the synthetic oracle data Annoy returned the exact neighbours, and every output matched.
  - On other data, rare Annoy misses can change counts. Ties at the `n_neighbors`-th distance (coincident cells) are broken by cKDTree order.
- `n_niches` must be at least 2. R switches `kmeans` to MacQueen for one centre, and that path is not ported.
- The niche clusters describe local composition only. They are not tested for significance and do not account for replicate structure.

## Validation

`tests/spatial/test_spatial_niche_r_oracle.py` runs unmodified Seurat 6.0.1 / R 4.6.2 on synthetic data. It covers four `BuildNicheAssay` configurations (default; `k = 10` with 6 niches; a factor with an unused level; 15 cells with `k = 20`), both with Seurat's Annoy search and with an exact RANN search swapped in for the test.

The following are identical, with maximum difference 0:

- cell order, label columns and neighbour counts;
- scaled values (bit-identical);
- niche labels;
- warnings.

`r_kmeans` is compared with R `kmeans` in seven configurations: `nstart` 1/5/8/10/30, `k = 2`, duplicate rows, and `iter.max = 1` with non-convergence warnings. Clusters, sizes, iterations, `ifault` and warnings are identical. Centres, `withinss`, `tot.withinss`, `totss` and `betweenss` match with maximum difference 0.

Contract tests: `tests/annotation/test_seurat_marker_tests_niche_contract.py`.

## Reference

Hao Y, Stuart T, Kowalski MH, et al. Dictionary learning for integrative, multimodal and scalable single-cell analysis. Nat Biotechnol 42, 293-304 (2024). doi:10.1038/s41587-023-01767-y

Hartigan JA, Wong MA. Algorithm AS 136: A K-Means Clustering Algorithm. Applied Statistics 28(1), 100 (1979). doi:10.2307/2346830

Sources relied on: Seurat 6.0.1 `R/utilities.R` (`BuildNicheAssay`), `R/clustering.R` (`FindNeighbors.default`, `NNHelper`), `R/preprocessing.R` (`ScaleData.default`), `src/data_manipulation.cpp` (`FastSparseRowScale`); R 4.6.2 `src/library/stats/R/kmeans.R` and `src/library/stats/src/kmns.f`.
