"""Scanpy route of reference label transfer: ``scanpy.tl.ingest`` (kNN label voting in the reference PCA).

The Seurat route is ``sc_anchor_transfer.run_seurat_label_transfer``. Scanpy runs the projection,
the neighbour search and the vote; this module validates inputs, hands scanpy only the selected query
matrix and the reference PCA/graph/UMAP, and writes the owned outputs to a query copy.
"""
import contextlib

import anndata as ad
import numpy as np
import pandas as pd

from sctidy.core._boundary import sctidy_io
from sctidy.core._threads import single_threaded
from sctidy.core._adata_utils import _candidate, _native_adata as _native
from sctidy.annotation.label_prediction import _labels
from sctidy.core.single_cell import _source
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from sctidy.core.tidy_object import sctidy_object

__all__ = ['run_scanpy_label_transfer']
_EMBEDDINGS = ('pca', 'umap')


@contextlib.contextmanager
def _pynndescent_search_trees():
    """Run scanpy 1.11 ingest on pynndescent >= 0.7.

    Ingest rebuilds the reference search index with ``NNDescent.n_search_trees`` trees. pynndescent
    0.7 deprecated that argument and stores ``None``, which makes ingest fail; 0.5 stored the
    default 1. The index is given ``n_search_trees=1`` again for this call only. The neighbour
    search stays pynndescent's approximate search, which can return other neighbours than 0.5 for
    a few cells.
    """
    import pynndescent
    original = pynndescent.NNDescent

    class NNDescent(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.n_search_trees is None:
                self.n_search_trees = 1
    pynndescent.NNDescent = NNDescent
    try:
        yield
    finally:
        pynndescent.NNDescent = original


def _embedding_methods(value):
    methods = (value,) if isinstance(value, str) else tuple(value)
    if not methods or any(m not in _EMBEDDINGS for m in methods) or len(set(methods)) != len(methods):
        raise ValueError("embedding_method must be 'pca', 'umap' or a sequence of both without repeats")
    return methods


def _reference_view(a, label, neighbors_key, methods):
    """Reference for ingest, with the query projected onto the reference PCA.

    Scanpy's ingest uses the query's own ``obsm[use_rep]`` when the reference graph records
    ``use_rep``; the graph is therefore handed over with ``n_pcs`` instead, so that the query is
    always projected onto the reference loadings (the first ``n_pcs`` components the graph used).
    """
    if neighbors_key not in a.uns or 'params' not in a.uns[neighbors_key]:
        raise ValueError(f'reference has no neighbors graph uns[{neighbors_key!r}]; '
                         "run build_neighbors(route='scanpy', reduction='pca') on it")
    native = a.uns[neighbors_key]
    params = dict(native['params'])
    if params.get('use_rep', 'X_pca') != 'X_pca':
        raise ValueError(f"reference graph {neighbors_key!r} uses {params['use_rep']!r}; ingest projects "
                         "the query onto the reference PCA, so the graph must be built on reduction='pca'")
    missing = [name for name, present in (("uns['pca']", 'pca' in a.uns), ("varm['PCs']", 'PCs' in a.varm),
                                          ("obsm['X_pca']", 'X_pca' in a.obsm)) if not present]
    if missing:
        raise ValueError(f'reference PCA is incomplete: missing {missing}; run run_pca on the reference')
    if 'umap' in methods and ('X_umap' not in a.obsm or 'umap' not in a.uns):
        raise ValueError("embedding_method 'umap' requires the reference UMAP (obsm['X_umap'], uns['umap'])")
    params.pop('use_rep', None)
    params['n_pcs'] = int(params.get('n_pcs') or a.obsm['X_pca'].shape[1])
    distances_key = native.get('distances_key', 'distances')
    connectivities_key = native.get('connectivities_key', 'connectivities')
    var = pd.DataFrame(index=a.var_names)
    if 'highly_variable' in a.var:
        var['highly_variable'] = a.var['highly_variable'].to_numpy()
    view = ad.AnnData(obs=a.obs[[label]].copy(), var=var)
    view.obsm['X_pca'] = a.obsm['X_pca']
    view.varm['PCs'] = a.varm['PCs']
    view.uns['pca'] = a.uns['pca']
    view.uns[neighbors_key] = {'params': params, 'distances_key': distances_key,
                               'connectivities_key': connectivities_key}
    view.obsp[distances_key] = a.obsp[distances_key]
    view.obsp[connectivities_key] = a.obsp[connectivities_key]
    if 'umap' in methods:
        view.obsm['X_umap'] = a.obsm['X_umap']
        view.uns['umap'] = a.uns['umap']
    return view, params['n_pcs']


@sctidy_io
@single_threaded
def run_scanpy_label_transfer(reference, reference_label_column, query, *, query_source=None,
                              neighbors_key='neighbors', embedding_method=('pca', 'umap'),
                              n_neighbors=None, metadata_prefix='Transfer_', overwrite=True,
                              random_seed=0, inplace=False) -> 'sctidy_object':
    """Scanpy ingest label transfer; the scanpy route next to ``run_seurat_label_transfer``.

    The query (``query_source``, same features in the same order as the reference, on the scale
    the reference PCA was computed from) is centred on its own feature means, as scanpy does, and
    projected onto the reference PCA loadings. Its ``n_neighbors`` nearest reference cells are found
    in the PCA space the reference graph used, and each query cell gets the most frequent reference
    label. Optional embeddings are the projected PCA and the UMAP transform onto the reference UMAP.
    Neither input is mutated unless ``inplace=True``.

    Parameters
    ----------
    reference : required
        Reference AnnData or ``sctidy_object`` with ``run_pca`` output (``obsm['X_pca']``,
        ``varm['PCs']``, ``uns['pca']``), a graph from ``build_neighbors(route='scanpy',
        reduction='pca')`` and, for ``'umap'``, ``run_scanpy_umap`` output.
    reference_label_column : required
        Reference ``obs`` column with labels (non-blank strings or integers).
    query : required
        Query AnnData or ``sctidy_object`` with the reference features in the same order.
    query_source : default None
        ``'X'``, ``'layer:<key>'`` or ``'raw'``, on the scale the reference PCA was computed from
        (for example both ``'layer:lognorm'``). ``None`` picks the one source registered as
        natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
        ``normalize_log1p``); among several the object default (``set_default_source``) chooses,
        otherwise it raises, as it does when there is none. Resolved on the query.
    neighbors_key : default 'neighbors'
        Reference ``uns`` key of the scanpy graph; its ``n_neighbors`` and PCA dimensions are used.
    embedding_method : default ('pca', 'umap')
        ``'pca'``, ``'umap'`` or both: embeddings to map onto the reference.
    n_neighbors : default None
        Neighbours for the vote; ``None`` uses the reference graph's ``n_neighbors``.
    metadata_prefix : default 'Transfer_'
        Non-blank prefix of the written ``obs`` column.
    overwrite : default True
        Python bool; required to replace existing outputs.
    random_seed : default 0
        Integer seed of the UMAP transform.
    inplace : default False
        Python bool; write into ``query`` instead of a copy.

    Returns
    -------
    Query object of the input type with ``obs['<prefix>predicted_id']`` and the mapped embeddings.

    Examples
    --------
    >>> from sctidy.annotation.ingest_transfer import run_scanpy_label_transfer
    >>> adata = run_scanpy_label_transfer(ref, 'celltype', adata, query_source='layer:lognorm')
    """
    from sctidy.core.tidy_object import _mapping, _record, sctidy_object
    for name, value in (('overwrite', overwrite), ('inplace', inplace)):
        if type(value) is not bool:
            raise TypeError(f'{name} must be Python bool')
    if not isinstance(metadata_prefix, str) or not metadata_prefix.strip():
        raise ValueError('metadata_prefix must be nonblank')
    methods = _embedding_methods(embedding_method)
    if n_neighbors is not None and (isinstance(n_neighbors, (bool, np.bool_))
                                    or not isinstance(n_neighbors, (int, np.integer)) or n_neighbors < 1):
        raise ValueError('n_neighbors must be None or a positive integer')
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, (int, np.integer)):
        raise TypeError('random_seed must be an integer')
    a, b = _native(reference), _native(query)
    if reference_label_column not in a.obs:
        raise ValueError('unknown reference_label_column')
    _labels(a.obs[reference_label_column])
    if not a.var_names.equals(b.var_names):
        raise ValueError('query features must equal the reference features in the same order; '
                         'subset the query to reference.var_names first')
    from sctidy.core._sources import LOG1P, resolve_source
    query_source = resolve_source(b, query_source, LOG1P)
    matrix, _ = _source(b, query_source)
    view, _ = _reference_view(a, reference_label_column, neighbors_key, methods)
    column = metadata_prefix + 'predicted_id'
    embeddings = {m: f'X_{m}_ingest' for m in methods}
    if inplace and b.is_view:
        raise ValueError('inplace view writes are unsupported')
    taken = ([column] if column in b.obs else []) + [k for k in embeddings.values() if k in b.obsm]
    if taken and not overwrite:
        raise ValueError(f'transfer output already exists ({taken}); use overwrite=True')
    if _mapping(_record(b), 'defaults').get('idents') == column:
        raise ValueError('transfer output cannot overwrite active identities')
    from sctidy._utils.checks import _require_backend
    sc = _require_backend('scanpy')
    # Only the selected matrix and the cell/feature IDs reach scanpy: no query embedding is used.
    work = ad.AnnData(X=matrix, obs=pd.DataFrame(index=b.obs_names), var=pd.DataFrame(index=b.var_names))
    kwargs = {} if n_neighbors is None else {'k': int(n_neighbors)}
    with _pynndescent_search_trees():
        mapped = sc.tl.ingest(work, view, obs=reference_label_column, embedding_method=list(methods),
                              labeling_method='knn', neighbors_key=neighbors_key, inplace=False,
                              random_state=int(random_seed), **kwargs)
    target = b if inplace else _candidate(b)
    # Categorical with the reference categories, as scanpy returns it.
    target.obs[column] = mapped.obs[reference_label_column].values
    for method, key in embeddings.items():
        target.obsm[key] = np.asarray(mapped.obsm[f'X_{method}'])
    if inplace:
        return query
    return sctidy_object(target) if isinstance(query, sctidy_object) else target
