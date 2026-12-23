# Feature CV: descriptive statistics on an explicit source

```python
from sctidy.pp.feature_statistics import feature_cv
result = feature_cv(adata, source='layer:counts', feature_ids=['gene_b', 'gene_a'])
result[['feature_id', 'n_valid', 'mean', 'sd', 'cv', 'status']]
```

`feature_cv(data, *, source, feature_ids=None, max_values=1000000, invert=False)` accepts only in-memory AnnData or sctidy_object. `source` is required and uses the same `X`, `layer:<key>`, `raw` semantics as `single_cell.get_expression`. raw uses its own feature axis and is not truncated to the main var. The whole object is not copied, and the get_expression path, which may copy the matrix early, is not called.

Returns a single pandas DataFrame with fixed columns: `feature_id/n_obs/n_valid/mean/sd/cv/status`. Without feature_ids the source order is kept; with `invert=False` and feature_ids the requested order is kept. Source or requested feature IDs must be unique, non-empty strings; unknown IDs always raise an error. With `invert=True`, `feature_ids` excludes IDs in source order before checking `max_values`. An empty list keeps all; omitting the list or excluding all features raises `ValueError`. The input matrix is obs × feature, and statistics are computed along obs.

- `mean` uses NumPy nanmean, `sd` uses nanstd(ddof=1), and `cv` uses SciPy stats.variation(ddof=1, nan_policy='omit'); no custom CV estimator is implemented.
- True NaN values are ignored; valid 0 values (including implicit sparse 0) count toward `n_valid`. All-NA features are kept.
- status, in priority order, is `all_missing`, `insufficient_observations` (fewer than 2 valid values), `zero_mean`, `negative_mean` or `ok`. For the first three, CV is NaN; mean and sd are kept where each is defined. A positive constant gives CV=0.
- Signed values that cancel out to zero also return zero_mean. A negative mean keeps a signed CV and no absolute value is taken. `negative_mean` does not mean invalid input, but such features should not be ranked as a non-negative dispersion metric.
- bool, complex, non-numeric dtypes, Inf in the selected values, and statistical outputs that overflow or are otherwise non-finite are rejected; NaN is never converted to 0.

Before reading values, slicing or copying the matrix, the function checks that the selected `n_obs * n_features <= max_values` and checks the original dtype. max_values is a non-negative integer element budget, not a hard RSS guarantee. Only dense ndarray and CSR/CSC are supported; backed objects are rejected (the caller should run to_memory explicitly). For sparse input only the selected columns are copied, duplicates are merged in a local float64 copy (to avoid overflow when adding small integers), and only one feature is densified at a time; the whole matrix is never converted with toarray. Extreme values that cannot be represented in the float64 backend raise an error; there is no claim that the numerically stable algorithm covers every extreme value.

The function does not normalize, log-transform, aggregate, save, plot or write back to the object automatically, and adds no facade/pipeline method. The source matrix, metadata, raw and layers are not modified. When cells are the obs, the results describe cell heterogeneity, and `n_observations` **is not the number of biological replicates**. No condition effects are inferred, and no bulk or spatial analysis is done.

Synthetic validation is in `tests/pp/test_feature_statistics.py` and the linearly executed `notebooks/feature_cv_validation.ipynb`; no real data is used.
