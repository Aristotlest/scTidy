# Descriptive expression comparison

This module computes pooled cell-weighted means on an explicit linear scale, a descriptive log2 fold change, and optional sample×group means. It does not fit a model, does not produce p/q values, does not apply detection filtering, and is not equivalent to Monocle inference.

## Runnable example

```python
import anndata as ad
import numpy as np
import pandas as pd
from sctidy.stats.expression_comparison import summarize_celltype_state_expression

adata = ad.AnnData(
    X=np.array([[2, 0], [8, 4], [3, 2], [9, 0]], dtype=np.int64),
    obs=pd.DataFrame({
        'celltype': ['T', 'T', 'T', 'T'],
        'State': [0, 0, 1, 1],
        'donor': ['A', 'A', 'B', 'B'],
        'Size_Factor': [1, 2, 1, 3],
    }, index=['c1', 'c2', 'c3', 'c4']),
    var=pd.DataFrame(index=['gene_a', 'gene_b']),
)
result = summarize_celltype_state_expression(
    adata, source='X', group_1=('T', 0), group_2=('T', 1),
    cell_type_column='celltype', state_column='State', sample_column='donor',
    expression_scale='linear_nonnegative', normalization_method='size_factor',
    size_factor_column='Size_Factor', pseudocount=0.1,
)
result['statistics']
```

The normalized expression of the first group is `[2,4]` and `[0,2]`, and of the second group `[3,3]` and `[2,0]`. So the pooled means are 3/3 and 1/1, and both descriptive effects are 0. The pooled mean is weighted by the number of selected cells. `sample_statistics` is a separate descriptive table for each observed sample×group; it is not an input for inference.

## Semantics and limits

`source` must be given explicitly as `X`, an existing `layer:<key>`, or `raw`. Both functions reject unknown IDs. By default, duplicate or empty requests are errors. With `invert=True`, `feature_ids` excludes IDs before calculating `max_values`; an empty list keeps all. Omitting the list or excluding all features raises `ValueError`. Output follows the feature-axis order of the selected source; symbols are not merged. `expression_scale` accepts only `linear_nonnegative`. `normalization_method='none'` requires `size_factor_column=None`. `size_factor` requires an explicit column, and the factors of all input cells must be finite, positive, real and non-bool. Log data is never back-transformed automatically, and library size is never estimated.

`group_1`/`group_2` are two `(celltype, State)` scalar values; `state_values` are two different State values. Strings, bool and finite real numbers are supported, and type identity is kept, so the number `0`, the string `'0'` and the boolean `False` are different labels. Cells with a missing state or cell type do not match and are counted in the diagnostics. Sample labels may be missing: such a cell still enters the pooled mean, but no sample-mean row is invented for it. `sample_column=None` means sample information is unknown. The number of samples is not a certification of the number of independent donors.

All selected expression entries must be finite, non-negative, real, non-bool numbers. For sparse data, duplicate entries are normalized only after the raw stored entries are validated, and the full cells×features matrix is never converted to dense. The five returned tables are `statistics`, `sample_statistics`, `group_info`, `diagnostics` and `parameters`. With `pseudocount=0`, the effect is NaN when both group means are zero (`undefined_both_zero`); when only one group is zero it is positive/negative infinity with a status. There is no epsilon floor.

`max_values` is a positive-integer cap on the total number of scalar fields in the returned tables. It counts the pooled feature table and the sample×group×feature table for observed combinations. It is not a cap on the size of the input sparse matrix.

If the goal is sample-level inference between conditions, first build a [pseudobulk](API_REFERENCE.md#aggregate_pseudobulk) explicitly, check the independent units and the design, then call the existing `run_pseudobulk_de`. For two states within the same subjects, consider the fully paired `run_pseudobulk_de(..., design_mode='subject_fixed_effect')`. It estimates a sample-level count condition effect, and its contrast/reference direction differs from the group_1/group_2 descriptive effect here. Monocle2 differentialGeneTest, branchTest/BEAM, Monocle3 run_monocle3_graph_test and the original R plotting interfaces are not in this implementation.
