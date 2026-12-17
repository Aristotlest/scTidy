"""Per-sample ambient RNA correction in one call (``remove_ambient_rna``).

``method='soupx'`` (default) composes the clean-room SoupX steps of
:mod:`sctidy.qc.ambient_rna` (``estimate_ambient_profile``,
``auto_estimate_ambient_contamination``, ``correct_ambient_counts``) with a quick
per-sample Seurat-style clustering, as the R helper ``remove_ambient_rna_soupx.R``
and the SoupX vignette do. ``method='decontx'`` runs the vendored DecontX model
(:mod:`sctidy._vendor.decontx`, decontX-python 0.3.0) on each sample with the
same clusters. Nothing is reimplemented here; see docs/AMBIENT_RNA.md.
"""
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core._api_utils import require_cells
from sctidy.core._boundary import sctidy_io
from sctidy.core._species import qc_patterns, resolve_species
from sctidy.core._threads import single_threaded
from sctidy._utils.checks import _python_bool as _bool, _warn_user as _warn

__all__ = ['remove_ambient_rna']

_RECORD = 'ambient_rna'
_REMOVED_COLUMN = 'ambient_removed_fraction'
_OLD_RHO_COLUMN = 'ambient_rho'          # written by earlier versions; dropped on overwrite
_CONTAMINATION_COLUMN = 'ambient_contamination'   # per-cell DecontX estimate
_METHODS = ('soupx', 'decontx')
# DecontX settings (decontX-python / celda defaults); the seed is random_seed.
_DECONTX_DEFAULTS = {'max_iter': 500, 'delta': (10.0, 10.0), 'estimate_delta': True,
                     'convergence': 0.001}
_QC_PERCENT = ('pct_mt', 'pct_hb', 'pct_rb')


def _rho(value, label):
    from sctidy.qc.ambient_rna import _finite_real
    rho = _finite_real(value, label)
    if not 0 <= rho < 1:
        raise ValueError(f'{label} must satisfy 0 <= rho < 1')
    return rho


def _raw_spec(raw, sample):
    """The raw-droplet entry for one sample: a Path (matrix, H5 or run directory) or an AnnData."""
    import anndata as ad
    from sctidy.core.tidy_object import sctidy_object
    if isinstance(raw, Mapping):
        if sample not in raw:
            raise KeyError(f'raw has no entry for sample {sample!r}')
        raw = raw[sample]
    elif isinstance(raw, str) and '{sample}' in raw:
        raw = raw.replace('{sample}', sample)
    if isinstance(raw, sctidy_object):
        raw = raw.adata
    if isinstance(raw, ad.AnnData):
        return raw
    if isinstance(raw, (str, Path)):
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f'sample {sample!r}: raw droplet path {path} not found')
        return path
    raise TypeError(f'sample {sample!r}: raw must be a path, AnnData or sctidy_object')


def _raw_counts(spec, sample, genes, source, counts_source):
    """(csr droplets x genes in ``genes`` order, barcodes) of the raw droplets."""
    from sctidy.io.object_io import _read_10x_sample
    from sctidy.qc.ambient_rna import _source_matrix, _unwrap
    if isinstance(spec, Path):
        # Same reader and names as load_samples / fastq_to_object, so raw and cells pair.
        adata = _read_10x_sample(spec, sample, matrix='raw')
        csr, raw_genes = _source_matrix(adata, 'layer:counts', False)
    else:
        adata = _unwrap(spec, 'raw')
        _check_unfiltered(adata, sample)
        csr, raw_genes = _source_matrix(adata, source, counts_source)
    where = raw_genes.get_indexer(genes)
    if (where < 0).any():
        missing = list(genes[where < 0][:5])
        raise ValueError(f'sample {sample!r}: {int((where < 0).sum())} cell genes are absent from the '
                         f'raw droplets (e.g. {missing}); read both with the same feature names')
    return csr[:, where], adata.obs_names


def _check_unfiltered(adata, sample):
    """Raise when a raw object from load_samples holds called cells or filtered droplets."""
    record = adata.uns.get('sctidy', {})
    record = record.get('import', {}) if isinstance(record, Mapping) else {}
    if not isinstance(record, Mapping) or record.get('format') not in ('10x-mtx', '10x-h5'):
        return
    fix = "read them with load_samples(..., platform='10x_chromium', matrix='raw')"
    if record.get('matrix') == 'filtered':
        raise ValueError(f'sample {sample!r}: raw holds the filtered (called-cell) matrix, which has '
                         f'no empty droplets for the ambient profile; {fix}')
    used = {k: record[k] for k in ('min_cells', 'min_features') if k in record and record[k] != 0}
    if used:
        settings = ', '.join(f'{k}={v}' for k, v in used.items())
        raise ValueError(f'sample {sample!r}: the raw droplets were read with {settings}, which drops '
                         f'the empty droplets and rare genes the ambient profile needs; {fix}')


def _raw_source(spec):
    """Where the raw droplets came from, for the record: a path, or 'object'."""
    if isinstance(spec, Path):
        from sctidy.io.object_io import _vendor_matrix
        return str(_vendor_matrix(spec, 'raw')[0])
    record = spec.uns.get('sctidy', {})
    record = record.get('import', {}) if isinstance(record, Mapping) else {}
    path = record.get('path') if isinstance(record, Mapping) else None
    return str(path) if isinstance(path, str) else 'object'


def _bare(csr, obs_names, var_names, obs=None):
    """Private AnnData with ``csr`` registered as counts in X and layers['counts']."""
    import anndata as ad
    a = ad.AnnData(csr, obs=pd.DataFrame(obs or {}, index=pd.Index(obs_names)),
                   var=pd.DataFrame(index=pd.Index(var_names)))
    a.layers['counts'] = csr
    a.uns['sctidy'] = {'sources': {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'}},
                       'defaults': {'source': 'layer:counts'}, 'schema_version': '1.0'}
    return a


def _quick_clusters(csr, obs_names, var_names, resolution, dims, n_features, seed):
    """README / SoupX-vignette clustering: LogNormalize, HVG, scale, PCA, SNN, Louvain."""
    from sctidy.pp.dimensionality import run_pca
    from sctidy.pp.scanpy_workflow import normalize_log1p, scale_data, select_highly_variable
    from sctidy.pp.snn_graph import _build_snn_graph
    from sctidy.clustering.snn_clusters import _find_snn_clusters
    a = _bare(csr, obs_names, var_names)
    a = normalize_log1p(a, source='layer:counts', layer='lognorm', route='scanpy')
    a = select_highly_variable(a, source='layer:lognorm', route='scanpy',
                               n_top_genes=min(n_features, a.n_vars))
    n_hvg = int(a.var['highly_variable'].sum())
    n_comps = min(dims, a.n_obs - 1, n_hvg - 1)
    if n_comps < 2:
        raise ValueError('too few cells or variable genes for the quick clustering; pass cluster_column')
    a = scale_data(a, source='layer:lognorm', mask_var='highly_variable', allow_dense=True, max_value=10,
                   route='scanpy')
    a = run_pca(a, source='layer:scaled', route='seurat', mask_var='highly_variable', n_comps=n_comps,
                random_seed=seed)
    a = _build_snn_graph(a, reduction='pca', n_dims=n_comps)
    a = _find_snn_clusters(a, resolutions=resolution, random_seed=seed)
    column = [c for c in a.obs.columns if c.startswith('seurat_louvain_res_')][-1]
    return a.obs[column].astype(str).to_numpy(dtype=object), n_comps


def _percentages(matrix, adata, species):
    """pct_mt / pct_hb / pct_rb of ``matrix`` with the add_qc_metrics gene patterns.

    Computed here so that fractional corrected counts (``round_to_int=False``) work too;
    on integer counts the values equal ``add_qc_metrics``.
    """
    import re
    species = resolve_species(species, adata, caller='remove_ambient_rna')
    patterns = qc_patterns(species)
    genes = adata.var_names
    totals = np.asarray(matrix.sum(axis=1), dtype=float).ravel()
    out = {}
    for column, pattern in zip(_QC_PERCENT, patterns):
        mask = np.array([bool(re.search(pattern, gene)) for gene in genes], dtype=bool)
        numerator = np.asarray(matrix[:, mask].sum(axis=1), dtype=float).ravel()
        value = np.full(matrix.shape[0], np.nan)
        np.divide(100. * numerator, totals, out=value, where=totals != 0)
        out[column] = value
    return out


def _same_matrix(x, y):
    if x is y:
        return True
    if x is None or y is None or x.shape != y.shape:
        return False
    if sparse.issparse(x) and sparse.issparse(y):
        return (sparse.csr_matrix(x) != sparse.csr_matrix(y)).nnz == 0
    if not sparse.issparse(x) and not sparse.issparse(y):
        return np.array_equal(x, y)
    # Compare mixed storage in row blocks, bounded to 8 MiB of dense
    # conversion per block (or one row for very wide inputs).
    matrix, dense = (x, y) if sparse.issparse(x) else (y, x)
    matrix = matrix.tocsr()
    step = max(1, (8 << 20) // max(1, matrix.shape[1] * matrix.dtype.itemsize))
    return all(np.array_equal(matrix[i:i + step].toarray(), dense[i:i + step])
               for i in range(0, matrix.shape[0], step))


def _as_input_type(corrected, original, round_to_int):
    dtype = np.dtype(original.dtype)
    if not round_to_int and dtype.kind in 'iub':
        dtype = np.dtype(np.float64)
    out = corrected.astype(dtype)
    return out if sparse.issparse(original) else out.toarray()


def _clusters(adata, sample, csr, barcodes, genes, cluster_column, cluster_resolution,
              cluster_dims, n_variable_features, random_seed):
    """(labels as str array, n_comps or None, origin) of one sample."""
    if cluster_column is None:
        clusters, n_comps = _quick_clusters(csr, barcodes, genes, cluster_resolution, cluster_dims,
                                            n_variable_features, random_seed)
        return clusters, n_comps, 'quick_clustering'
    if cluster_column not in adata.obs:
        raise KeyError(f'sample {sample!r}: obs column {cluster_column!r} not found')
    labels = adata.obs[cluster_column]
    if labels.isna().any():
        raise ValueError(f'sample {sample!r}: obs[{cluster_column!r}] has missing labels')
    return labels.astype(str).to_numpy(dtype=object), None, cluster_column


def _one(adata, sample, raw, *, method, source, counts_source, cluster_column, contamination,
         cluster_resolution, cluster_dims, n_variable_features, round_to_int, random_seed,
         soup_range, recompute_qc, species, estimate_arguments, decontx_arguments, overwrite):
    from sctidy.qc.ambient_rna import _source_matrix
    if adata.isbacked:
        raise ValueError(f'sample {sample!r}: backed input unsupported; call .to_memory() first')
    if adata.n_obs < 2:
        raise ValueError(f'sample {sample!r} has fewer than two cells')
    root = adata.uns.get('sctidy', {})
    if isinstance(root, Mapping) and _RECORD in root and not overwrite:
        raise ValueError(f'sample {sample!r} already carries an ambient RNA correction record '
                         f"(uns['sctidy'][{_RECORD!r}]); pass overwrite=True only if {source} "
                         'holds uncorrected counts again')
    present = [c for c in (_REMOVED_COLUMN, _OLD_RHO_COLUMN, _CONTAMINATION_COLUMN)
               if c in adata.obs]
    if not overwrite and present:
        raise ValueError(f'sample {sample!r}: obs[{present[0]!r}] exists; pass overwrite=True')
    csr, genes = _source_matrix(adata, source, counts_source)
    barcodes = adata.obs_names
    spec = None if raw is None else _raw_spec(raw, sample)
    raw_csr, raw_barcodes = (None, None) if spec is None else \
        _raw_counts(spec, sample, genes, source, counts_source)
    clusters, n_comps, cluster_origin = _clusters(adata, sample, csr, barcodes, genes,
                                                  cluster_column, cluster_resolution, cluster_dims,
                                                  n_variable_features, random_seed)
    run = _soupx if method == 'soupx' else _decontx
    matrix, record, per_cell = run(sample, csr, barcodes, genes, clusters, spec, raw_csr,
                                   raw_barcodes, contamination=contamination,
                                   round_to_int=round_to_int, random_seed=random_seed,
                                   soup_range=soup_range, estimate_arguments=estimate_arguments,
                                   decontx_arguments=decontx_arguments)
    record = dict(method=method, source=source, raw=None if spec is None else _raw_source(spec),
                  clusters=cluster_origin, n_clusters=int(len(set(clusters))),
                  round_to_int=round_to_int, random_seed=int(random_seed), **record)
    if cluster_column is None:
        record.update(cluster_resolution=float(cluster_resolution), n_pcs=int(n_comps),
                      n_variable_features=int(n_variable_features))
    total = float(csr.sum())
    record['removed_fraction'] = float((total - matrix.sum()) / total) if total > 0 else 0.0
    return _finish(adata, csr, matrix, record, per_cell, source=source, round_to_int=round_to_int,
                   recompute_qc=recompute_qc, species=species)


def _soupx(sample, csr, barcodes, genes, clusters, spec, raw_csr, raw_barcodes, *, contamination,
           round_to_int, random_seed, soup_range, estimate_arguments, decontx_arguments):
    """SoupX: (corrected csr, record fields, per-cell obs columns)."""
    from sctidy.qc.ambient_rna import (
        auto_estimate_ambient_contamination,
        correct_ambient_counts,
        estimate_ambient_profile,
    )
    capture = {'capture': [sample] * len(raw_barcodes)}
    raw_a = _bare(raw_csr, raw_barcodes, genes, capture)
    cells = _bare(csr, barcodes, genes, {'capture': [sample] * len(barcodes), 'cluster': clusters})
    common = dict(source='X', capture_column='capture')
    profile = estimate_ambient_profile(raw_a, raw_unfiltered=True, called_cells=list(barcodes),
                                       soup_range=soup_range, **common)
    record = dict(correction='subtraction',
                  soup_range=[float(v) for v in profile['params']['soup_range']],
                  n_ambient_droplets=int(profile['counters']['n_droplets'].iloc[0]))
    if contamination is None:
        estimate = auto_estimate_ambient_contamination(cells, profile=profile, cluster_column='cluster',
                                                       **common, **estimate_arguments)
        row = estimate['estimates'].iloc[0]
        if not (bool(row['supported']) and row['status'] == 'estimated' and np.isfinite(row['rho'])):
            raise ValueError(f'sample {sample!r}: automatic contamination estimate unavailable '
                             f"(status {row['status']!r}); pass contamination={{{sample!r}: value}} "
                             'or a cluster_column with clearer clusters')
        if bool(row['low_support']):
            _warn(f"Sample {sample}: contamination estimate rho = {row['rho']:.3g} rests on "
                  f"{int(row['n_evidence'])} marker x cluster pairs only (low support); check it.")
        record.update(estimated=True, rho=float(row['rho']), rho_low=float(row['rho_low']),
                      rho_high=float(row['rho_high']), n_markers=int(row['n_markers']),
                      n_evidence=int(row['n_evidence']), low_support=bool(row['low_support']))
        used = estimate
    else:
        rho = contamination
        record.update(estimated=False, rho=rho)
        used = rho
    corrected = correct_ambient_counts(cells, profile=profile, contamination=used,
                                       cluster_column='cluster', round_to_int=round_to_int,
                                       random_seed=random_seed, **common)
    record['unallocated'] = float(corrected['capture_diagnostics']['unallocated'].iloc[0])
    return corrected['corrected_counts'], record, {}


def _decontx(sample, csr, barcodes, genes, clusters, spec, raw_csr, raw_barcodes, *, contamination,
             round_to_int, random_seed, soup_range, estimate_arguments, decontx_arguments):
    """DecontX (vendored decontX-python 0.3.0): (corrected csr, record fields, per-cell columns)."""
    from sctidy._vendor.decontx import DecontXModel, __version__
    levels = pd.unique(pd.Series(clusters, dtype=object))
    if len(levels) < 2 and raw_csr is None:
        # As R decontX: one cluster only with a background (then the ambient profile is given).
        raise ValueError(f'sample {sample!r}: DecontX needs at least two clusters without raw '
                         'droplets; pass a cluster_column, a higher cluster_resolution or raw')
    # Labels 1..K in sorted order, as decontX-python _process_cluster_labels (np.unique).
    z = np.unique(np.asarray(clusters, dtype=str), return_inverse=True)[1].ravel() + 1
    background = None
    record = {}
    if raw_csr is not None:
        # As celda decontX(background=): the raw droplets that are not called cells. Every cell
        # must be among the raw droplets, else mismatched barcodes (e.g. a sample prefix) would
        # put the cells themselves into the background.
        absent = ~pd.Index(barcodes).isin(raw_barcodes)
        if absent.any():
            raise ValueError(f'sample {sample!r}: {int(absent.sum())} of {len(barcodes)} cell '
                             'barcodes are absent from the raw droplets (e.g. '
                             f'{barcodes[absent][0]!r}); cell and raw barcodes must match')
        empty = ~pd.Index(raw_barcodes).isin(barcodes)
        background = raw_csr[np.flatnonzero(empty)]
        if background.sum() <= 0:
            raise ValueError(f'sample {sample!r}: the raw droplets other than the cells hold no '
                             'counts; pass raw=None to estimate the ambient profile from the cells')
        record['n_background_droplets'] = int(empty.sum())
    model = DecontXModel(max_iter=decontx_arguments['max_iter'],
                         delta=list(decontx_arguments['delta']),
                         estimate_delta=decontx_arguments['estimate_delta'],
                         convergence=decontx_arguments['convergence'], seed=int(random_seed),
                         verbose=False)
    result = model.fit_transform(csr, z.astype(np.int32), X_background=background)
    values = result['native_data'] if not round_to_int else np.round(result['native_data'])
    matrix = sparse.csr_matrix((np.asarray(values, dtype=np.float64), csr.indices.copy(),
                                csr.indptr.copy()), shape=csr.shape)
    matrix.eliminate_zeros()
    contamination_per_cell = np.asarray(result['contamination'], dtype=float)
    record.update(background='raw droplets' if background is not None else 'cells',
                  max_iter=int(decontx_arguments['max_iter']),
                  convergence=float(decontx_arguments['convergence']),
                  delta_prior=[float(v) for v in decontx_arguments['delta']],
                  estimate_delta=bool(decontx_arguments['estimate_delta']),
                  delta=[float(v) for v in result['delta']],
                  contamination_mean=float(contamination_per_cell.mean()),
                  contamination_median=float(np.median(contamination_per_cell)),
                  backend=f'decontX-python {__version__} (vendored)')
    return matrix, record, {_CONTAMINATION_COLUMN: contamination_per_cell}


def _finish(adata, csr, matrix, record, per_cell, *, source, round_to_int, recompute_qc, species):
    """Copy of ``adata`` with the corrected counts, per-cell columns, QC and the record."""
    from sctidy.core.tidy_object import sctidy_object
    out = adata.copy()
    key = source[6:] if source.startswith('layer:') else None
    original = out.layers[key] if key is not None else out.X
    # The source is replaced; X and layers['counts'] too when they hold the same raw matrix, so no
    # uncorrected copy of the counts is left behind under another name.
    replaced = []
    new = _as_input_type(matrix, original, round_to_int)
    if key is None:
        out.X = new
        replaced.append('X')
        if 'counts' in adata.layers and _same_matrix(adata.X, adata.layers['counts']):
            out.layers['counts'] = new.copy()
            replaced.append("layers['counts']")
    else:
        out.layers[key] = new
        replaced.append(f'layers[{key!r}]')
        if _same_matrix(adata.X, adata.layers[key]):
            out.X = new.copy()
            replaced.append('X')
    record['replaced'] = replaced
    # rho is one value per sample (kept in the record); per cell, the share of its counts removed.
    before = np.asarray(csr.sum(axis=1), dtype=float).ravel()
    after = np.asarray(matrix.sum(axis=1), dtype=float).ravel()
    with np.errstate(invalid='ignore', divide='ignore'):
        out.obs[_REMOVED_COLUMN] = np.where(before > 0, (before - after) / before, 0.0)
    if _OLD_RHO_COLUMN in out.obs:
        del out.obs[_OLD_RHO_COLUMN]
    if _CONTAMINATION_COLUMN in out.obs and _CONTAMINATION_COLUMN not in per_cell:
        del out.obs[_CONTAMINATION_COLUMN]          # an earlier DecontX run, replaced by overwrite
    for column, values in per_cell.items():
        out.obs[column] = values
    if recompute_qc:
        updated = []
        if 'nCount_RNA' in out.obs:
            out.obs['nCount_RNA'] = np.asarray(matrix.sum(axis=1), dtype=float).ravel()
            updated.append('nCount_RNA')
        if 'nFeature_RNA' in out.obs:
            out.obs['nFeature_RNA'] = np.diff(matrix.tocsr().indptr).astype(np.int64)
            updated.append('nFeature_RNA')
        present = [c for c in _QC_PERCENT if c in out.obs]
        if present:
            fresh = _percentages(sparse.csr_matrix(matrix), out, species)
            for column in present:
                out.obs[column] = fresh[column]
            updated += present
        record['qc_recomputed'] = updated
    reg = dict(out.uns.get('sctidy', {}))
    reg[_RECORD] = record
    out.uns['sctidy'] = reg
    return sctidy_object(out, validate=False)


def _decontx_arguments(value, method):
    """Validated DecontX settings: the defaults updated with ``value``."""
    if value is None:
        return dict(_DECONTX_DEFAULTS)
    if not isinstance(value, Mapping):
        raise TypeError('decontx_arguments must be None or a dict')
    if method != 'decontx':
        raise ValueError("decontx_arguments applies to method='decontx'")
    unknown = sorted(set(value) - set(_DECONTX_DEFAULTS))
    if unknown:
        raise ValueError(f'decontx_arguments: unknown keys {unknown}; allowed: '
                         f'{sorted(_DECONTX_DEFAULTS)} (the seed is random_seed)')
    from sctidy.qc.ambient_rna import _finite_real, _positive_int
    out = {**_DECONTX_DEFAULTS, **value}
    out['max_iter'] = _positive_int(out['max_iter'], "decontx_arguments['max_iter']")
    out['convergence'] = _finite_real(out['convergence'], "decontx_arguments['convergence']")
    if out['convergence'] <= 0:
        raise ValueError("decontx_arguments['convergence'] must be > 0")
    delta = out['delta']
    if isinstance(delta, (str, bytes)) or not hasattr(delta, '__len__') or len(delta) != 2:
        raise ValueError("decontx_arguments['delta'] must be two positive numbers")
    delta = tuple(_finite_real(v, "decontx_arguments['delta']") for v in delta)
    if min(delta) <= 0:
        raise ValueError("decontx_arguments['delta'] must be two positive numbers")
    out['delta'] = delta
    _bool(out['estimate_delta'], "decontx_arguments['estimate_delta']")
    return out


@sctidy_io
@single_threaded
def remove_ambient_rna(data, raw=None, *, method='soupx', source='layer:counts', counts_source=False,
                       cluster_column=None, contamination=None, cluster_resolution=0.5,
                       cluster_dims=30, n_variable_features=2000, round_to_int=True,
                       random_seed=42, soup_range=(0, 100), recompute_qc=True,
                       species=None, estimate_arguments=None, decontx_arguments=None,
                       overwrite=False):
    """Remove ambient RNA from the counts of one sample or of every sample in a dict (SoupX).

    For each sample: the ambient profile is estimated from the low-count droplets of its raw
    (unfiltered) matrix, the contamination fraction ``rho`` is estimated automatically from
    cluster marker genes (unless ``contamination`` is given), and ``rho * N`` ambient counts
    are subtracted from every cell. Clusters come from ``cluster_column`` or a quick clustering
    of the sample. Inputs are not modified.

    Parameters
    ----------
    data : required
        ``sctidy_object``/``AnnData`` of the called cells of one sample (one 10x run), or a
        non-empty mapping ``{sample_id: object}`` such as a ``sctidy_dict``; each sample is
        processed separately and the key is its sample ID. Barcodes must be the raw-matrix barcodes
        and the counts in ``source`` the uncorrected raw counts.
    raw : default None
        Raw (unfiltered) droplets of each sample, usually the ``sctidy_dict`` of
        ``find_sample_paths(..., matrix='raw').load_samples(platform='10x_chromium',
        matrix='raw')`` with the same sample IDs as ``data``. Also accepted: a mapping
        ``{sample_id: path or object}``, a path template containing ``{sample}`` (e.g.
        ``'data/{sample}/outs/raw_feature_bc_matrix'``), or for one sample one path or object. A
        path is a 10x raw matrix directory or ``.h5``, or a Cell Ranger or STARsolo run directory,
        read as ``load_samples(platform='10x_chromium', matrix='raw')``; an object must hold the
        counts in ``source`` (a filtered or cell-filtered one raises). Must contain every cell
        barcode and every gene of the cells. Required for ``method='soupx'``; optional for
        ``'decontx'``, which then uses the raw droplets that are not cells as the ambient
        background (celda ``decontX(background=)``) and otherwise estimates it from the other
        clusters.
    method : default 'soupx'
        ``'soupx'``: clean-room SoupX (ambient profile from the empty droplets, one contamination
        fraction ``rho`` per sample from cluster marker genes, per-cluster subtraction).
        ``'decontx'``: the vendored DecontX model (decontX-python 0.3.0, port of the R DecontX of
        celda, now the Bioconductor package decontX; Yang et al. 2020), a Bayesian mixture fitted
        per sample on the same clusters that estimates the contamination of every cell and removes
        the expected ambient counts of each entry. DecontX separates native from ambient counts by
        the expression differences between clusters; when the clusters differ little, it
        overestimates the contamination, and SoupX is the better choice (docs/AMBIENT_RNA.md).
    source : default 'layer:counts'
        Raw UMI counts of the cells: ``'X'`` or ``'layer:<key>'``; it is replaced by the corrected
        counts (``X`` too when it holds the same matrix as the layer).
    counts_source : default False
        Python bool. Declares ``source`` as raw UMI counts when it is not registered as counts.
    cluster_column : default None
        Obs column of cluster labels used for marker selection and the per-cluster subtraction
        (SoupX) or as the cell populations of the mixture model (DecontX; at least two unless
        ``raw`` is given, as R decontX). ``None`` clusters each sample quickly (log-normalize,
        ``n_variable_features`` Seurat HVGs, scale with ``max_value=10``, ``cluster_dims`` PCs, SNN
        graph, Louvain at ``cluster_resolution``).
    contamination : default None
        ``None`` estimates ``rho`` per sample (``auto_estimate_ambient_contamination``); a sample
        whose estimate is unavailable raises. A number in [0, 1) sets ``rho`` for every sample; a
        mapping ``{sample_id: rho}`` sets it per sample (all samples). SoupX only.
    cluster_resolution : default 0.5
        Positive resolution of the quick clustering.
    cluster_dims : default 30
        Integer >= 2: principal components of the quick clustering (capped by the data size).
    n_variable_features : default 2000
        Integer >= 2: highly variable genes of the quick clustering.
    round_to_int : default True
        Python bool. ``True`` rounds the corrected counts to integers (needed by count-based steps
        such as doublet detection or SCTransform): stochastically for SoupX, to the nearest integer
        for DecontX (as decontX-python and celda). ``False`` keeps the fractional values.
    random_seed : default 42
        Non-negative integer seeding the quick clustering and the stochastic rounding (SoupX) or
        the DecontX initialisation.
    soup_range : default (0, 100)
        ``(lower, upper)``: droplets with ``lower < total counts < upper`` form the ambient pool.
        SoupX only.
    recompute_qc : default True
        Python bool. Recomputes existing ``nCount_RNA``, ``nFeature_RNA``, ``pct_mt``, ``pct_hb``
        and ``pct_rb`` columns from the corrected counts.
    species : default None
        ``'human'`` or ``'mouse'``: gene patterns of the recomputed percentage columns. ``None``
        uses the species recorded on each sample (or its Ensembl gene IDs); it is needed only when
        percentage columns are recomputed and raises then when unknown.
    estimate_arguments : default None
        Optional dict of extra arguments for ``auto_estimate_ambient_contamination`` (e.g.
        ``{'tfidf_min': 1.0, 'soup_quantile': 0.9}``). SoupX only.
    decontx_arguments : default None
        Optional dict of DecontX settings (``method='decontx'`` only): ``max_iter`` (500),
        ``delta`` (``(10.0, 10.0)``, Beta prior of the native and contaminated shares),
        ``estimate_delta`` (``True``) and ``convergence`` (0.001), the decontX-python and celda
        defaults.
    overwrite : default False
        Python bool. ``False`` raises when a sample already carries an ambient RNA record or an
        ``ambient_removed_fraction``, ``ambient_contamination`` (or older ``ambient_rho``) column;
        ``True`` replaces them.

    Returns
    -------
    ``sctidy_object`` for one sample, or ``sctidy_dict`` ``{sample_id: sctidy_object}`` in input
    order, with corrected counts, ``obs['ambient_removed_fraction']`` (per cell, the share of its
    counts removed) and the record ``uns['sctidy']['ambient_rna']`` (``method``, clusters used,
    removed fraction; for SoupX the sample's ``rho`` with its interval and support when estimated,
    which is one value per sample and so not repeated in ``obs``; for DecontX the fitted ``delta``,
    the mean and median contamination and the background used, with the per-cell estimate in
    ``obs['ambient_contamination']``).

    Examples
    --------
    >>> from sctidy.io.object_io import find_sample_paths, load_samples
    >>> from sctidy.workflows.ambient_workflow import remove_ambient_rna
    >>> raw_paths = find_sample_paths('data', platform='10x_chromium', matrix='raw')
    >>> raw = load_samples(raw_paths, platform='10x_chromium', matrix='raw')
    >>> corrected = remove_ambient_rna(filtered, raw)
    """
    import anndata as ad
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.core.tidy_dict import sctidy_dict
    for name, value in (('counts_source', counts_source), ('round_to_int', round_to_int),
                        ('recompute_qc', recompute_qc), ('overwrite', overwrite)):
        _bool(value, name)
    if not isinstance(source, str) or not (source == 'X' or (source.startswith('layer:') and len(source) > 6)):
        raise ValueError("source must be 'X' or 'layer:<key>'")
    if cluster_column is not None and (not isinstance(cluster_column, str) or not cluster_column):
        raise ValueError('cluster_column must be None or an obs column name')
    from sctidy.qc.ambient_rna import _finite_real, _positive_int
    resolution = _finite_real(cluster_resolution, 'cluster_resolution')
    if resolution <= 0:
        raise ValueError('cluster_resolution must be > 0')
    dims = _positive_int(cluster_dims, 'cluster_dims')
    n_features = _positive_int(n_variable_features, 'n_variable_features')
    if dims < 2 or n_features < 2:
        raise ValueError('cluster_dims and n_variable_features must be >= 2')
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, (int, np.integer)) \
            or not 0 <= random_seed <= 2 ** 31 - 1:
        raise ValueError('random_seed must be an integer in [0, 2**31 - 1]')
    if method not in _METHODS:
        raise ValueError(f"method must be one of {list(_METHODS)}, not {method!r}")
    decontx_arguments = _decontx_arguments(decontx_arguments, method)
    if method == 'soupx' and raw is None:
        raise ValueError("method='soupx' needs the raw droplets of each sample (raw=, e.g. "
                         "load_samples(..., matrix='raw')); method='decontx' can run without them")
    if method == 'decontx':
        if contamination is not None:
            raise ValueError("contamination applies to method='soupx'; DecontX estimates the "
                             'contamination of every cell')
        if estimate_arguments:
            raise ValueError("estimate_arguments applies to method='soupx'; use decontx_arguments")
        if tuple(soup_range) != (0, 100):
            raise ValueError("soup_range applies to method='soupx'; with raw, DecontX uses every "
                             'raw droplet that is not a cell as the background')
    if estimate_arguments is None:
        estimate_arguments = {}
    if not isinstance(estimate_arguments, Mapping):
        raise TypeError('estimate_arguments must be None or a dict')
    reserved = {'cells', 'profile', 'source', 'capture_column', 'cluster_column', 'counts_source'}
    clash = sorted(reserved & set(estimate_arguments))
    if clash:
        raise ValueError(f'estimate_arguments cannot set {clash}')

    mapping = isinstance(data, Mapping)
    if mapping:
        if not data:
            raise ValueError('data mapping is empty')
        samples = list(data)
        if any(not isinstance(s, str) or not s.strip() for s in samples):
            raise ValueError('sample IDs (mapping keys) must be nonblank strings')
        objects = dict(data)
        if isinstance(raw, (str, Path, ad.AnnData, sctidy_object)) and \
                not (isinstance(raw, str) and '{sample}' in raw):
            raise ValueError("for several samples raw must be a mapping (e.g. the sctidy_dict of "
                             "load_samples(..., matrix='raw')) or a path template with '{sample}'")
    else:
        if isinstance(data, Mapping):
            raise TypeError('data must be AnnData, sctidy_object or a mapping of them')
        adata = data.adata if isinstance(data, sctidy_object) else data
        sample = 'sample'
        if isinstance(adata, ad.AnnData) and 'sample_id' in adata.obs:
            levels = pd.unique(adata.obs['sample_id'].astype(str))
            if len(levels) > 1:
                raise ValueError('data holds several sample_id values; pass a {sample_id: object} '
                                 'dict with one raw matrix per sample')
            sample = str(levels[0])
        elif isinstance(raw, Mapping) and len(raw) == 1:
            # Without obs['sample_id'] the one raw key names the sample; with it, the key must
            # match (_raw_spec raises otherwise) so another sample's droplets are never used.
            sample = next(iter(raw))
        samples, objects = [sample], {sample: data}
    for obj in objects.values():
        require_cells(obj, 'remove_ambient_rna')
    if contamination is None:
        rhos = dict.fromkeys(samples)
    elif isinstance(contamination, Mapping):
        missing = [s for s in samples if s not in contamination]
        if missing:
            raise KeyError(f'contamination has no value for samples {missing}')
        rhos = {s: _rho(contamination[s], f'contamination[{s!r}]') for s in samples}
    else:
        value = _rho(contamination, 'contamination')
        rhos = dict.fromkeys(samples, value)

    out = {}
    for sample in samples:
        value = objects[sample]
        adata = value.adata if isinstance(value, sctidy_object) else value
        if not isinstance(adata, ad.AnnData):
            raise TypeError(f'sample {sample!r} must be AnnData or sctidy_object')
        out[sample] = _one(adata, sample, raw, method=method, source=source,
                           counts_source=counts_source,
                           cluster_column=cluster_column, contamination=rhos[sample],
                           cluster_resolution=resolution, cluster_dims=dims,
                           n_variable_features=n_features, round_to_int=round_to_int,
                           random_seed=int(random_seed), soup_range=soup_range,
                           recompute_qc=recompute_qc, species=species,
                           estimate_arguments=dict(estimate_arguments),
                           decontx_arguments=decontx_arguments, overwrite=overwrite)
    if mapping:
        return sctidy_dict(out)
    return out[samples[0]]
