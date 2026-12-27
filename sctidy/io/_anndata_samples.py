"""``load_samples`` for one AnnData (in memory or ``.h5ad``) that holds several samples.

Processed public data usually arrive as one AnnData with a sample column instead of one Cell
Ranger folder per sample. This route finds the raw counts, the sample column, the gene symbols
and (with ``platform='auto'``) the platform, then builds the same per-sample objects as the 10x
route of ``load_samples``: Read10X gene naming, ``min_features`` then ``min_cells`` filtering,
``nCount_RNA``/``nFeature_RNA`` and the counts registry. Each decision is recorded in
``uns['sctidy']['import']`` and printed once; ambiguous inputs raise with the candidates.
"""
import re
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core.gene_annotation_db import _SYMBOL_COLUMNS
from sctidy.core import _registry
from sctidy.core._adata_utils import _validate_count_range
from sctidy.core._sources import COUNTS, registered_kind, resolve_source, sources_of_kind
from sctidy.core._species import recorded_species, record_species

SINGLE_CELL_PLATFORMS = ('10x_chromium', 'other_single_cell')

_ENSEMBL = re.compile(r'^ENS[A-Z]*G\d{6,}(\.\d+)?$')
# Obs column names that may label a sample, library or donor (lower case; '.' matches '_',
# so Seurat's orig.ident is found as orig_ident).
_SPLIT_NAMES = ('sample_id', 'sample', 'samples', 'library_id', 'library', 'orig_ident', 'gsm',
                'geo_accession', 'channel', 'run', 'batch', 'donor_id', 'donor', 'individual',
                'patient_id', 'patient')
_ID_COLUMNS = ('gene_ids', 'gene_id', 'ensembl_id', 'feature_id', 'gene_ensembl_id')
_TYPE_COLUMNS = ('feature_types', 'feature_type')
_MODALITY_TYPES = {'Gene Expression', 'Antibody Capture', 'CRISPR Guide Capture',
                   'Multiplexing Capture', 'Custom', 'Peaks'}   # 10x feature types
_QC_COLUMNS = ('nCount_RNA', 'nFeature_RNA', 'pct_mt', 'pct_hb', 'pct_rb')
_SPATIAL_ASSAYS = ('visium', 'slide-seq', 'stereo-seq', 'xenium', 'merfish', 'cosmx', 'spatial')


def _is_anndata_input(value):
    """True for AnnData, sctidy_object or a path to an ``.h5ad`` file."""
    if isinstance(value, ad.AnnData) or hasattr(value, 'adata'):
        return True
    return isinstance(value, (str, Path)) and str(value).lower().endswith('.h5ad')


def _integer_counts(matrix):
    """Validate all stored entries before filtering cells or coalescing sparse duplicates."""
    if sparse.issparse(matrix):
        values = matrix.data if matrix.format in ('csr', 'csc', 'coo') else matrix.tocoo().data
    else:
        values = np.asarray(matrix).ravel(order='K')
    try:
        _validate_count_range(values)
    except ValueError:
        return False
    return True


def _find_counts(a):
    """Return counts, var and source label from the highest-priority unambiguous match.

    Order: the registered counts source, ``layers['counts']``, other layers named like counts or
    UMIs, ``raw``, then ``X``.
    """
    # A conflict in the registry must not fall through to layer iteration order.
    tiers = []
    if sources_of_kind(a, COUNTS):
        tiers.append([resolve_source(a, None, COUNTS)])
    tiers.extend([['layer:counts'],
                  [f'layer:{k}' for k in a.layers if re.search(r'count|umi|raw', k, re.I)],
                  ['raw'], ['X']])
    tried = {}
    for tier in tiers:
        matches = {}
        for source in tier:
            if source in tried:
                continue
            if source.startswith('layer:'):
                matrix = a.layers.get(source[6:])
            elif source == 'raw':
                matrix = a.raw.X if a.raw is not None else None
            else:
                matrix = a.X
            if matrix is not None:
                kind = registered_kind(a, source)
                if kind not in (None, 'unknown', COUNTS):
                    tried[source] = f'{source} registered as {kind}'
                elif _integer_counts(matrix):
                    matches[source] = matrix
                else:
                    tried[source] = source
        if len(matches) > 1:
            raise ValueError(f"ambiguous counts layers: {', '.join(sorted(matches))}; "
                             "register the intended counts source or provide layers['counts']")
        if matches:
            source, matrix = next(iter(matches.items()))
            var = (a.raw.var if source == 'raw' else a.var).copy()
            if source == 'raw':
                # raw.var often lacks the symbol/ID columns of var. Keep them for shared genes.
                extra = [c for c in a.var.columns if c not in var.columns]
                if extra:
                    var = var.join(a.var[extra], how='left')
            return sparse.csr_matrix(matrix), var, source
    checked = ', '.join(tried.values()) or 'no candidate matrices'
    raise ValueError(f'no raw integer counts found (checked {checked}); load_samples '
                     'needs the unnormalized counts, e.g. in layers["counts"], raw or X')


def _gene_names(var, gene_symbol_column, feature_type_column, gene_expression_name):
    """(kept gene positions, var with gene_ids [+ feature_type], description) by Read10X rules."""
    from sctidy.io.object_io import _r_make_unique
    index = var.index.astype(str)
    ensembl_index = np.mean([bool(_ENSEMBL.match(g)) for g in index]) >= 0.5
    if gene_symbol_column is None and ensembl_index:
        from sctidy.core.gene_annotation_db import _detect_symbol_column
        gene_symbol_column = _detect_symbol_column(var)
    if gene_symbol_column is not None:
        if gene_symbol_column not in var:
            raise ValueError(f'gene_symbol_column {gene_symbol_column!r} is not a var column')
        id_column = None
        ids = list(index)
        symbols = var[gene_symbol_column].astype('string').fillna('').astype(str).tolist()
        described = f'symbols from var[{gene_symbol_column!r}], IDs in var["gene_ids"]'
    else:
        id_column = next((c for c in _ID_COLUMNS if c in var), None)
        ids = var[id_column].astype(str).tolist() if id_column else list(index)
        symbols = list(index)
        described = 'var_names' + (f', IDs from var[{id_column!r}]' if id_column else '')
        if ensembl_index:
            warnings.warn('load_samples: var_names are Ensembl IDs and no gene-symbol column was '
                          f'found (looked for {", ".join(_SYMBOL_COLUMNS)}); the IDs are kept. '
                          'Pass gene_symbol_column=, or convert later with convert_gene_ids_to_symbol',
                          UserWarning, stacklevel=4)
            described = 'Ensembl IDs kept (no symbol column)'
    symbols = [i if s in ('NA', '', 'nan', '<NA>') else s for s, i in zip(symbols, ids)]   # Read10X
    symbols = _r_make_unique(symbols)
    keep = np.arange(len(ids))
    type_column = feature_type_column or next((c for c in _TYPE_COLUMNS if c in var), None)
    types = None
    if type_column is not None:
        if type_column not in var:
            raise ValueError(f'feature_type column {type_column!r} is not a var column')
        types = var[type_column].astype(str).to_numpy()
        levels = sorted(set(types))
        if (feature_type_column is None and gene_expression_name not in levels
                and not set(levels) & _MODALITY_TYPES):
            # CELLxGENE-style var['feature_type'] holds gene biotypes, not 10x feature types
            described += f'; var[{type_column!r}] holds gene biotypes, not feature types (all kept)'
            types, levels = None, []
        if levels:
            if gene_expression_name not in levels:
                raise ValueError(f'var[{type_column!r}] holds {", ".join(levels)} without '
                                 f'{gene_expression_name!r}')
            keep = np.flatnonzero(types == gene_expression_name)
            described += f'; {gene_expression_name} features only'
    names = [symbols[i].replace('_', '-') for i in keep]        # CreateSeuratObject
    if len(set(names)) != len(names):
        raise ValueError('feature names are not unique after replacing "_" by "-"')
    out = pd.DataFrame({'gene_ids': [ids[i] for i in keep]}, index=pd.Index(names))
    if types is not None:
        out['feature_type'] = types[keep]
    return keep, out, described


def _nested(obs, fine, coarse):
    return bool((obs.groupby(fine, observed=True)[coarse].nunique() <= 1).all())


def _split_column(obs, split_by):
    """(column or None, description). The finest sample-like column nested in all others."""
    if split_by is not None:
        if not isinstance(split_by, str) or split_by not in obs:
            raise ValueError(f'split_by {split_by!r} is not an obs column')
        if obs[split_by].isna().any():
            raise ValueError(f'obs[{split_by!r}] has missing values')
        return split_by, f'obs[{split_by!r}] (argument)'
    lower = {}
    for column in obs.columns:
        lower.setdefault(str(column).lower().replace('.', '_'), column)
    candidates = []
    for name in _SPLIT_NAMES:
        column = lower.get(name)
        if column is None or column in candidates or obs[column].isna().any():
            continue
        if obs[column].nunique() <= max(1, obs.shape[0] // 10):
            candidates.append(column)
    if not candidates:
        return None, 'one sample (no sample-like obs column)'
    finest = [c for c in candidates if all(_nested(obs, c, other) for other in candidates if other != c)]
    if not finest:
        listing = ', '.join(f'{c} ({obs[c].nunique()} levels)' for c in candidates)
        raise ValueError(f'several sample-like obs columns do not nest in one another: {listing}; '
                         'pass split_by=<the column that labels capture libraries>')
    column = finest[0]
    others = [c for c in candidates if c != column]
    return column, f'obs[{column!r}] (auto' + (f'; nested in {", ".join(others)})' if others else ')')


def _platform(platform, obs, sample_ids, labels):
    """{sample_id: platform} and its description."""
    if platform in SINGLE_CELL_PLATFORMS:
        return {s: platform for s in sample_ids}, f'{platform} (argument)'
    if platform != 'auto':
        raise ValueError('for AnnData input platform must be one of '
                         f"{('auto',) + SINGLE_CELL_PLATFORMS}; got {platform!r}")
    if 'assay' not in obs:
        raise ValueError("platform='auto' reads the assay recorded in obs['assay'] (CELLxGENE "
                         "schema), which is absent; pass platform='10x_chromium' or "
                         "'other_single_cell'")
    out = {}
    for sample_id in sample_ids:
        assay = obs.loc[labels == sample_id, 'assay'].astype('string').str.strip()
        if assay.isna().any() or assay.eq('').any():
            raise ValueError(f'sample {sample_id}: obs["assay"] has missing or blank values; '
                             'pass platform explicitly')
        values = sorted(set(assay))
        if len(values) != 1:
            raise ValueError(f'sample {sample_id}: obs["assay"] holds several assays: {values}')
        value = values[0].lower()
        if any(word in value for word in _SPATIAL_ASSAYS):
            raise ValueError(f'sample {sample_id}: assay {values[0]!r} is spatial; load_samples '
                             'reads spatial data from the vendor output folders')
        out[sample_id] = '10x_chromium' if value.startswith('10x') else 'other_single_cell'
    return out, 'from obs["assay"]: ' + ', '.join(sorted(set(out.values())))


def _load_anndata_samples(data, *, platform, matrix, min_cells, min_features, gene_expression_name,
                         sample_column, split_by, gene_symbol_column):
    """{sample_id: AnnData} with the 10x-route layout; see ``load_samples``."""
    import numbers
    if matrix != 'filtered':
        raise ValueError("AnnData input holds called cells; only matrix='filtered' applies")
    path = None
    if isinstance(data, (str, Path)):
        path = Path(data)
        if not path.is_file():
            raise ValueError(f'path not found: {path}')
        a = ad.read_h5ad(path)
    else:
        a = getattr(data, 'adata', data)
        if not isinstance(a, ad.AnnData):
            raise TypeError('sample_paths must be AnnData, sctidy_object, an .h5ad path or paths')
    if a.isbacked:
        a = a.to_memory()
    min_cells = 3 if min_cells is None else min_cells
    min_features = 200 if min_features is None else min_features
    for name, value in (('min_cells', min_cells), ('min_features', min_features)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
                or not np.isfinite(value) or value < 0):
            raise ValueError(f'{name} must be one finite non-negative number')
    x, var, counts_source = _find_counts(a)
    species = recorded_species(a)
    keep, var, gene_text = _gene_names(var, gene_symbol_column, None, gene_expression_name)
    x = x[:, keep]
    column, split_text = _split_column(a.obs, split_by)
    if column is None:
        fallback = path.stem if path is not None else 'sample'
        labels = pd.Series(fallback, index=a.obs_names)
        warnings.warn('load_samples: no sample-like obs column was found, so all cells form one '
                      f'sample {fallback!r}; pass split_by= if the data hold several capture '
                      'libraries (doublet scoring and QC run per sample)', UserWarning, stacklevel=3)
    else:
        labels = a.obs[column].astype(str)
    if (labels.str.strip() == '').any():
        raise ValueError('sample labels must be nonblank')
    levels = a.obs[column].cat.categories if column and isinstance(a.obs[column].dtype,
                                                                    pd.CategoricalDtype) else None
    sample_ids = ([str(v) for v in levels if (labels == str(v)).any()] if levels is not None
                  else list(dict.fromkeys(labels)))
    platforms, platform_text = _platform(platform, a.obs, sample_ids, labels.to_numpy())
    if sample_column in a.obs and sample_column != column:
        if not (a.obs[sample_column].astype(str).to_numpy() == labels.to_numpy()).all():
            raise ValueError(f'obs already has a {sample_column!r} column that differs from the '
                             f'sample labels; pass sample_column=<another name>')
    replaced = [c for c in _QC_COLUMNS if c in a.obs]
    if replaced:
        warnings.warn(f'load_samples: obs columns {", ".join(replaced)} are recomputed from the '
                      'counts', UserWarning, stacklevel=3)
    obs_all = a.obs.drop(columns=replaced)
    out = {}
    for sample_id in sample_ids:
        rows = np.flatnonzero(labels.to_numpy() == sample_id)
        xs = x[rows]
        detected = xs.copy()
        detected.data = (detected.data > 0).astype(np.int64)
        cells = np.arange(xs.shape[0])
        if min_features > 0:                                   # SeuratObject: cells first
            cells = np.flatnonzero(np.asarray(detected.sum(axis=1)).ravel() >= min_features)
            xs, detected = xs[cells], detected[cells]
        genes = np.arange(xs.shape[1])
        if min_cells > 0:
            genes = np.flatnonzero(np.asarray(detected.sum(axis=0)).ravel() >= min_cells)
            xs, detected = xs[:, genes], detected[:, genes]
        if xs.shape[0] == 0:
            raise ValueError(f'sample {sample_id} has no cells left after min_features = {min_features}')
        obs = obs_all.iloc[rows[cells]].copy()
        if not obs.index.is_unique:
            raise ValueError(f'sample {sample_id}: cell names (obs_names) are not unique')
        for name in obs.columns:
            if isinstance(obs[name].dtype, pd.CategoricalDtype):
                obs[name] = obs[name].cat.remove_unused_categories()
        obs[sample_column] = sample_id
        obs['nCount_RNA'] = np.asarray(xs.sum(axis=1), dtype=float).ravel()
        obs['nFeature_RNA'] = np.asarray(detected.sum(axis=1)).ravel().astype(np.int64)
        one = ad.AnnData(sparse.csr_matrix(xs), obs=obs, var=var.iloc[genes].copy())
        one.layers['counts'] = one.X.copy()
        _registry.update_root(one, {
            _registry.SOURCES: {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'}},
            _registry.DEFAULTS: {'source': 'layer:counts'}, 'schema_version': _registry.SCHEMA_VERSION,
            _registry.IMPORT: {'format': 'h5ad' if path is not None else 'anndata',
                               'path': str(path.resolve()) if path is not None else None,
                               'platform': platforms[sample_id], 'platform_detection': platform_text,
                               'split_by': column, 'counts_source': counts_source, 'gene_names': gene_text,
                               'recomputed_obs_columns': replaced, 'matrix': 'filtered',
                               'min_cells': min_cells, 'min_features': min_features}})
        if species is not None:
            record_species(one, species)
        out[sample_id] = one
    n_cells = sum(o.n_obs for o in out.values())
    print(f'load_samples: {len(out)} samples, {n_cells} cells\n'
          f'  samples : {split_text}\n  counts  : {counts_source}\n  genes   : {gene_text}\n'
          f'  platform: {platform_text}', flush=True)
    return out
