"""Synthetic read-only anchor transfer; works outside the project directory."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anndata as ad
import numpy as np
import pandas as pd
from sctidy.annotation.anchor_transfer import find_transfer_anchors, transfer_anchor_labels

rng = np.random.default_rng(712)
features = [f'g{i:02}' for i in range(16)]
reference = ad.AnnData(np.log1p(rng.poisson(rng.uniform(1,12,(44,16)))),
    obs=pd.DataFrame(index=[f'r{i:03}' for i in range(44)]),
    var=pd.DataFrame(index=features))
query = ad.AnnData(np.log1p(rng.poisson(rng.uniform(1,12,(37,16)))),
    obs=pd.DataFrame(index=[f'q{i:03}' for i in range(37)]),
    var=pd.DataFrame(index=features))
anchors = find_transfer_anchors(reference, query, features=features,
    reference_source='X', query_source='X',
    n_pcs=6, k_anchor=4, k_score=9)
labels = pd.Series(['A','B','C','A']*11, index=reference.obs_names)
result = transfer_anchor_labels(anchors, labels, k_weight=8)
assert np.allclose(result['class_scores'].sum(axis=1), 1)
assert query.obs.empty and not query.uns
print(f"{len(anchors['anchors'])} anchors; {len(result['predictions'])} query cells")
print(result['predictions'].head())
