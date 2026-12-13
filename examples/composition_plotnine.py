"""Minimal synthetic workflow: summarize cells, then plot the returned table."""
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sctidy.stats.sample_analysis import summarize_composition
from sctidy.plotting.visualization import plot_composition

obs = pd.DataFrame({
    'sample': ['s1', 's1', 's1', 's2', 's2'],
    'cell_type': ['T', 'T', 'B', 'T', 'B'],
}, index=[f'cell_{i}' for i in range(5)])
adata = ad.AnnData(np.zeros((len(obs), 1)), obs=obs,
                   var=pd.DataFrame(index=['placeholder']))
summary = summarize_composition(
    adata, sample_column='sample', groupby='cell_type', groups=['T'],
    denominator='all',
)
summary
plot = plot_composition(
    summary, sample_order=['s1', 's2'], group_order=['T'],
    color_values={'T': '#0072B2'}, title='Selected cell-type composition',
)
plot
