"""Prepare display values without changing marker inference or ranking."""
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core._adata_utils import _log_matrix, _same_axis
from sctidy._utils._matrix import _dense_values


def _heatmap_data(a, *, source, scaled_source, features, groupby, facet_column):
    """DoHeatmap input of find_all_cluster_markers.R as data (features x cells, drawn order)."""
    from sctidy.core.single_cell import _source
    from sctidy.pp.scanpy_workflow import _seurat_scale
    from sctidy.core._adata_utils import _selected_csr_columns
    positions = pd.Index(a.var_names).get_indexer(features)
    values = None
    if scaled_source is not None:
        _same_axis(a, scaled_source)
        matrix, _ = _source(a, scaled_source)
        stored = _selected_csr_columns(matrix) if sparse.issparse(matrix) else None
        if stored is None or np.isin(positions, stored).all():
            values = _dense_values(matrix[:, positions])
    rescaled = values is None
    if rescaled:
        # Seurat ScaleData(features = plot features): centre, sd (n - 1), clip at 10.
        values, _ = _seurat_scale(_log_matrix(a, source)[:, positions].toarray(), None, True, 10.0)
    values = np.clip(np.asarray(values, dtype=float), -2.5, 2.5)        # DoHeatmap disp.min/max
    labels = a.obs[groupby]
    if isinstance(labels.dtype, pd.CategoricalDtype):
        present = set(labels.astype(object))
        levels = [c for c in labels.cat.categories if c in present]
    else:
        labels = labels.astype(str)
        levels = sorted(pd.unique(labels))
    rank = {level: i for i, level in enumerate(levels)}
    keys = [np.array([rank[v] for v in labels.astype(object)])]
    facet = None
    if facet_column is not None:
        facet = a.obs[facet_column]
        facet_levels = (facet.cat.remove_unused_categories().cat.categories.tolist()
                        if isinstance(facet.dtype, pd.CategoricalDtype)
                        else list(pd.unique(facet.astype(str))))
        facet = pd.Categorical(facet.astype(object).astype(str) if not isinstance(
            facet.dtype, pd.CategoricalDtype) else facet.astype(object), categories=facet_levels)
        keys.insert(0, facet.codes)
    order = np.lexsort(keys)
    cells = pd.Index(a.obs_names[order], name='cell_id')
    out = dict(matrix=pd.DataFrame(values[order].T, index=pd.Index(features, name='gene_id'),
                                   columns=cells),
               cell_group=pd.Series(pd.Categorical(labels.astype(object).to_numpy()[order],
                                                   categories=levels), index=cells, name='cell_group'))
    if facet is not None:
        out['plot_facet'] = pd.Series(facet[order], index=cells, name='plot_facet')
    out['matrix'].attrs.update(source=scaled_source if not rescaled else source,
                               scaling='Seurat ScaleData of the plot features' if rescaled
                               else 'given scaled_source', display_limits=(-2.5, 2.5))
    return out
