"""Linear synthetic combined violin example; no file output."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from anndata import AnnData
from sctidy.plotting.expression_violin import plot_expression_violin

expression = pd.DataFrame(
    [[1, 2, 4, 7, 4, 9, 12, 13, 20], [0]*9],
    index=['FREM1', 'Constant'], columns=[f's{i}' for i in range(1, 10)],
)
metadata = pd.DataFrame({'sample_id': expression.columns,
                         'groups_': np.repeat(['OA', 'Early_RA', 'Late_RA'], 3)})
pairs = [('Early_RA', 'OA'), ('Late_RA', 'OA'), ('Late_RA', 'Early_RA')]
# Linear (TPM-like) input: log_transform=True is the R default, shown explicitly;
# already-log data would pass log_transform=False. Each point is one bulk sample.
bulk_result = plot_expression_violin(
    expression, ['FREM1', 'Constant', 'Missing'], groupby='groups_', sample_metadata=metadata,
    comparisons=pairs, log_transform=True, group_order=['OA', 'Early_RA', 'Late_RA'],
    plot_n_columns=1, color_values=['#4C78A8', '#E45756', '#59A14F'],
)
adata = AnnData(
    expression.T.to_numpy(dtype=float),
    obs=pd.DataFrame({'groups_': metadata.groups_.to_numpy()}, index=expression.columns),
    var=pd.DataFrame(index=expression.index),
)
# Values are unchanged; comparisons are optional and cell-level, not patient inference.
cell_result = plot_expression_violin(
    adata, ['FREM1', 'Constant'], groupby='groups_', source='X', comparisons=[('OA', 'Late_RA')],
    plot_n_columns=2, point_size=.5,
)
