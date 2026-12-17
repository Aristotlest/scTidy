"""Gene-loading UMAP/Leiden modules and sparse expression aggregation.

Modified from pinned Bio-Babel cluster_genes.py; see licenses/monocle3.
No kmeans approximation, no cell pseudotime aggregation or regulon inference.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.trajectory.monocle3_preprocessing import (
    _prepare,
    _collision,
    _source_matrix,
    reduce_monocle3_dimension,
)
from sctidy.trajectory.monocle3_clustering import cluster_monocle3_cells
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

__all__ = ['find_monocle3_gene_modules', 'aggregate_monocle3_gene_expression']


@single_threaded
def find_monocle3_gene_modules(data, *, preprocessing_key='monocle3_preprocessing',
                      k=20, umap_n_neighbors=15, umap_metric='cosine',
                      umap_min_dist=.1, resolution=None, leiden_iter=1,
                      partition_adjusted_p_value_cutoff=.05, random_seed=2016, inplace=False,
                      result_key='monocle3_gene_modules'):
    """UMAP on V*sdev followed by gene kNN/CPM Leiden and partitions.

    Default returns a DataFrame (selected retained genes only). inplace=True
    additionally stores a detached table in uns; existing result is not replaced.
    Seed reaches UMAP, its transform RNG, and isolated Leiden worker.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` with a ``preprocess_monocle3_cds`` result.
    preprocessing_key : default 'monocle3_preprocessing'
        ``uns`` key of the preprocessing model (loadings, explained variance, feature IDs).
    k : default 20
        Gene kNN size for Leiden; must be below the retained gene count.
    umap_n_neighbors : default 15
        UMAP neighbor count on genes; must be below the retained gene count.
    umap_metric : default 'cosine'
        UMAP distance metric.
    umap_min_dist : default 0.1
        UMAP ``min_dist``.
    resolution : default None
        Leiden CPM resolution; ``None`` uses the ``cluster_monocle3_cells`` default (0.0001).
    leiden_iter : default 1
        Number of Leiden iterations.
    partition_adjusted_p_value_cutoff : default 0.05
        Holm-adjusted p-value threshold for supermodule (partition) links.
    random_seed : default 2016
        Seed for UMAP, its transform and the Leiden worker.
    inplace : default False
        If ``True``, also store a detached copy of the table in ``data.uns[result_key]`` (existing
        key raises an error).
    result_key : default 'monocle3_gene_modules'
        ``uns`` key used when ``inplace=True``.

    Returns
    -------
    DataFrame indexed by gene with ``id``, ``module``, ``supermodule``, ``dim_1``, ``dim_2``; seed,
    algorithm and parameters in ``attrs``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_gene_modules import find_monocle3_gene_modules
    >>> modules = find_monocle3_gene_modules(adata, resolution=0.01)
    """
    a = _prepare(data, inplace)
    model = a.uns[preprocessing_key]
    ids = pd.Index(model['feature_ids'])
    loadings = np.asarray(model['loadings'])*np.sqrt(np.asarray(model['explained_variance']))[None, :]
    keep = ids.isin(a.var_names); ids = ids[keep]; loadings = loadings[keep]
    if len(ids) < 5 or not np.isfinite(loadings).all():
        raise ValueError('need >=5 retained genes with finite loadings')
    import anndata as ad
    genes = ad.AnnData(sparse.csr_matrix((len(ids), 1)), obs=pd.DataFrame(index=ids))
    genes.obsm['X_gene_loadings'] = loadings
    genes = reduce_monocle3_dimension(genes, reduction='gene_loadings',
        n_neighbors=umap_n_neighbors, metric=umap_metric, min_dist=umap_min_dist, random_seed=random_seed)
    genes = cluster_monocle3_cells(genes, reduction='monocle3_umap', k=k, random_seed=random_seed,
        resolution=resolution, n_iter=leiden_iter, partition_adjusted_p_value_cutoff=partition_adjusted_p_value_cutoff)
    xy = genes.obsm['X_monocle3_umap']
    table = pd.DataFrame(dict(id=ids, module=genes.obs['monocle3_clusters'].to_numpy(),
        supermodule=genes.obs['monocle3_partitions'].to_numpy(), dim_1=xy[:, 0], dim_2=xy[:, 1]), index=ids)
    table.attrs.update(seed=random_seed, algorithm='V*sdev -> umap-learn -> exact kNN -> CPM Leiden',
        preprocessing_key=preprocessing_key, parameters=genes.uns['monocle3_clustering']['parameters'])
    if inplace:
        _collision(a, uns=[result_key])
        a.uns[result_key] = table.copy(deep=True)
    return table


def _indicator(mapping, ids, name):
    if not isinstance(mapping, pd.Series) or not mapping.index.is_unique or mapping.isna().any():
        raise ValueError(name+' must be a unique ID-indexed nonmissing Series')
    if not mapping.index.isin(ids).all() or not len(mapping):
        raise ValueError(name+' contains unknown IDs or is empty')
    codes, levels = pd.factorize(mapping, sort=False)
    positions = ids.get_indexer(mapping.index)
    mat = sparse.csr_matrix((np.ones(len(codes)), (codes, positions)), shape=(len(levels), len(ids)))
    return mat, pd.Index(levels), np.bincount(codes, minlength=len(levels))


@sctidy_io
@single_threaded
def aggregate_monocle3_gene_expression(data, gene_groups, cell_groups, *, source=None,
                              size_factor_column='monocle3_size_factor', normalization_method='log',
                              pseudocount=1., gene_agg_fun='sum', cell_agg_fun='mean',
                              scale_agg_values=True, min_agg_value=-3., max_agg_value=3.,
                              max_dense_bytes=256*1024**2):
    """Sparse module x group aggregation, returning named native tables.

    Groups are unique ID-indexed Series; explicit subsets allowed, no aliases.
    log uses log10(count/SF+pseudocount) (R normalized_counts); implicit zeros are analytically included
    for arbitrary positive pseudocount. Scaling is row sample z-score across
    cell groups, clipped to the stated limits; constant rows become NA.
    Only final module x group result is densified under an explicit budget.
    Support reports gene/cell counts, not biological replicate counts.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    gene_groups : required
        Unique gene-ID-indexed Series of group labels (no NA, all IDs in ``var_names``); may be a
        subset of genes.
    cell_groups : required
        Unique cell-ID-indexed Series of group labels (no NA, all IDs in ``obs_names``); may be a
        subset of cells.
    source : default None
        Finite nonnegative counts, ``'X'`` or ``'layer:<key>'`` (``raw`` unsupported). ``None``
        picks the source registered as raw counts in ``uns['sctidy']['sources']``:
        ``'layer:counts'``, else ``X``, else the only counts source (the object default from
        ``set_default_source`` chooses among several); it raises when there is none.
    size_factor_column : default 'monocle3_size_factor'
        ``obs`` column of positive size factors (unused for ``normalization_method='none'``).
    normalization_method : default 'log'
        ``'log'`` (``log10(count/SF + pseudocount)``, as R ``normalized_counts``), ``'size_only'``
        (count/SF) or ``'none'``.
    pseudocount : default 1.0
        Positive pseudocount for ``'log'``; implicit zeros are included analytically.
    gene_agg_fun : default 'sum'
        Aggregation over genes in a group: ``'sum'`` or ``'mean'``.
    cell_agg_fun : default 'mean'
        Aggregation over cells in a group: ``'sum'`` or ``'mean'``.
    scale_agg_values : default True
        Bool; z-score each row across cell groups (sample SD) and clip; constant rows and
        single-group inputs become NA.
    min_agg_value : default -3.0
        Lower clipping bound for scaled values.
    max_agg_value : default 3.0
        Upper clipping bound for scaled values (must be >= ``min_agg_value``).
    max_dense_bytes : default 256 * 1024 ** 2
        Upper bound on the dense output size; exceeding it raises ``MemoryError``.

    Returns
    -------
    dict with ``expression`` (scaled or unscaled DataFrame, gene groups x cell groups),
    ``unscaled``, ``gene_support`` (``n_genes`` per gene group), ``cell_support`` (``n_cells`` per
    cell group), ``parameters``.

    Examples
    --------
    >>> from sctidy.trajectory.monocle3_gene_modules import aggregate_monocle3_gene_expression
    >>> module_scores = aggregate_monocle3_gene_expression(adata, gene_modules, cell_groups, source='layer:counts')
    """
    a = _prepare(data, False)
    if normalization_method not in ('log', 'size_only', 'none') or gene_agg_fun not in ('sum', 'mean') or cell_agg_fun not in ('sum', 'mean'):
        raise ValueError('unsupported normalization or aggregation')
    if not np.isfinite(pseudocount) or pseudocount <= 0:
        raise ValueError('pseudocount must be positive finite')
    if type(scale_agg_values) is not bool or not np.isfinite([min_agg_value, max_agg_value]).all() or min_agg_value > max_agg_value:
        raise ValueError('invalid scaling options')
    G, gl, ng = _indicator(gene_groups, a.var_names, 'gene_groups')
    C, cl, nc = _indicator(cell_groups, a.obs_names, 'cell_groups')
    if 8*len(gl)*len(cl) > max_dense_bytes:
        raise MemoryError('aggregated output exceeds max_dense_bytes')
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(a, source, COUNTS)
    x = sparse.csr_matrix(_source_matrix(a, source), dtype=float, copy=True)
    x.sum_duplicates(); x.eliminate_zeros()
    if not np.isfinite(x.data).all() or np.any(x.data < 0):
        raise ValueError('expression must be finite nonnegative')
    if normalization_method != 'none':
        sf = a.obs[size_factor_column].to_numpy(dtype=float)
        if not np.isfinite(sf).all() or np.any(sf <= 0):
            raise ValueError('size factors must be positive finite')
        x = (sparse.diags(1/sf)@x).tocsr()
    baseline = 0.
    if normalization_method == 'log':
        baseline = np.log10(pseudocount)           # R aggregate_gene_expression -> normalized_counts: log10
        x.data = np.log10(x.data+pseudocount)-baseline
    values = (G@x.T@C.T).toarray()+baseline*ng[:, None]*nc[None, :]
    if gene_agg_fun == 'mean':
        values /= ng[:, None]
    if cell_agg_fun == 'mean':
        values /= nc[None, :]
    raw = pd.DataFrame(values.copy(), index=gl, columns=cl)
    if scale_agg_values:
        sd = values.std(axis=1, ddof=1) if values.shape[1] > 1 else np.full(len(gl), np.nan)
        with np.errstate(invalid='ignore', divide='ignore'):
            values = (values-values.mean(axis=1, keepdims=True))/sd[:, None]
        values = np.clip(values, min_agg_value, max_agg_value)
    return dict(expression=pd.DataFrame(values, index=gl, columns=cl), unscaled=raw,
                gene_support=pd.Series(ng, index=gl, name='n_genes'),
                cell_support=pd.Series(nc, index=cl, name='n_cells'),
                parameters=dict(normalization_method=normalization_method, pseudocount=pseudocount,
                    gene_agg_fun=gene_agg_fun, cell_agg_fun=cell_agg_fun,
                    scale_agg_values=scale_agg_values, support_unit='features and cells, not replicates'))
