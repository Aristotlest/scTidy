"""Safe, non-persisting velocity analysis facade for native AnnData."""
from __future__ import annotations

import warnings
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from contextlib import contextmanager
import random
from importlib.metadata import version

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.core._api_utils import single_cell_only
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import require_single_thread, single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core import _registry


def _model_int(value, name, minimum=1, maximum=None):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < minimum or (maximum is not None and value > maximum)):
        raise ValueError(f'{name} must be an integer in [{minimum}, {maximum or "unbounded"}]')
    return int(value)


def _model_input(data, overwrite, inplace):
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.core.single_cell import _validate, _ids
    from sctidy._utils.tidy_table import _metadata_columns as _columns
    for name, flag in (('overwrite', overwrite), ('inplace', inplace)):
        if not isinstance(flag, (bool, np.bool_)):
            raise TypeError(f'{name} must be bool')
    if inplace:
        raise ValueError('inplace=True is unsupported; model outputs are copy-only')
    a = data.adata if isinstance(data, sctidy_object) else data
    _validate(a)
    if a.isbacked:
        raise ValueError('backed inputs are unsupported')
    if a.raw is not None:
        _ids(a.raw.var_names, 'raw feature IDs')
        _columns(a.raw.var)
    reg = _preparation_registry(a)
    for section in ('analyses', 'defaults', 'reductions'):
        for key, entry in reg.get(section, {}).items():
            if not isinstance(key, str):
                raise ValueError('registry keys must be strings')
            if section == 'analyses' and not isinstance(entry, dict):
                raise ValueError(f'malformed analysis registry entry {key!r}')
            if section == 'reductions' and not isinstance(entry, (str, dict)):
                raise ValueError(f'malformed reduction registry entry {key!r}')
            if section == 'defaults' and not isinstance(entry, str):
                raise ValueError(f'malformed default registry entry {key!r}')
    for key, entry in reg.get('sources', {}).items():
        kind = entry.get('kind', 'unknown')
        if not isinstance(kind, str) or kind not in ('counts', 'processed', 'normalized', 'log1p_normalized', 'lognorm', 'scaled', 'unknown'):
            raise ValueError(f'unknown source kind for {key!r}')
        if 'source' in entry and not isinstance(entry['source'], str):
            raise ValueError(f'malformed nested source annotation for {key!r}')
    return a


def _model_copy(a, features=None):
    from sctidy._utils.tidy_table import _copy_metadata
    b = a.copy() if features is None else a[:, features].copy()
    b.obs, b.var = _copy_metadata(b.obs), _copy_metadata(b.var)
    b.uns = _preparation_metadata(a.uns)
    if b.raw is not None:
        raw = b.raw.to_adata()
        raw.var = _copy_metadata(raw.var)
        b.raw = raw
    for slot in ('obsm', 'varm'):
        for key, val in list(getattr(b, slot).items()):
            if isinstance(val, pd.DataFrame):
                getattr(b, slot)[key] = _preparation_metadata(val)
    return b


def _model_return(data, result):
    from sctidy.core.tidy_object import sctidy_object
    return sctidy_object(result) if isinstance(data, sctidy_object) else result


@contextmanager
def _model_scope(seed, n_jobs):
    import scanpy as sc
    from threadpoolctl import threadpool_limits
    state, py_state, jobs = np.random.get_state(), random.getstate(), sc.settings.n_jobs
    try:
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        sc.settings.n_jobs = n_jobs
        with threadpool_limits(limits=n_jobs):
            yield
    finally:
        np.random.set_state(state)
        random.setstate(py_state)
        sc.settings.n_jobs = jobs


def _model_registry(result):
    reg = dict(_registry.root(result))
    reg.setdefault('schema_version', _registry.SCHEMA_VERSION)
    for key in (_registry.SOURCES, _registry.REDUCTIONS, _registry.DEFAULTS, _registry.ANALYSES):
        reg.setdefault(key, {})
    _registry.update_root(result, reg)
    return dict(_registry.root(result))


def _model_inherited(a):
    return pd.DataFrame([(f'{slot}:{key}', 'requires_reassessment')
                         for slot in ('obsm', 'varm', 'obsp', 'varp', 'uns')
                         for key in getattr(a, slot) if not (slot == 'uns' and key == _registry.ROOT)],
                        columns=['key', 'status'])


@single_threaded
@single_cell_only
def run_velocity(data, *, method='scvelo', n_jobs=1, random_seed=42,
                 min_shared_counts=20, n_top_genes=2000, n_pcs=30,
                 n_neighbors=30, dynamical=False, counts_source='layer:counts',
                 velocity_data=None, spliced_source=None, unspliced_source=None,
                 barcode_map=None, cell_policy='exact', gene_policy='exact',
                 add_metrics=True, overwrite=False, inplace=False):
    """Fit CPU stochastic scVelo on a detached copy; never save, plot or train dynamics.

    Seurat HVGs are selected on a logged temporary copy of normalized X. Output X
    is logged once after selection; splice layers are normalized, backups are counts.
    ``n_jobs``: only 1 is supported in this release.

    With ``velocity_data`` the splice counts are first attached by ``prepare_velocity_input``
    (``counts_source`` is then the target count matrix it copies to X); the result equals
    ``run_velocity(prepare_velocity_input(data, velocity_data, source=counts_source, ...),
    counts_source='X')``. ``add_metrics`` computes ``velocity_confidence`` and
    ``velocity_pseudotime`` after the velocity graph, as py_scripts ``run_rna_velocity``
    does, so the result can be passed directly to ``plot_velocity_result``.

    Parameters
    ----------
    data : required
        In-memory single-cell AnnData or ``sctidy_object`` with ``spliced``/``unspliced`` count
        layers.
    method : default 'scvelo'
        Only ``'scvelo'`` (stochastic) is supported; other values raise ``NotImplementedError``.
    n_jobs : default 1
        Only ``1`` is supported in this release.
    random_seed : default 42
        Integer in [0, 2**32 - 1] for NumPy/Python RNG, PCA and neighbors.
    min_shared_counts : default 20
        Integer >= 0 passed to scVelo ``filter_and_normalize``.
    n_top_genes : default 2000
        Integer >= 2 number of Seurat-flavor HVGs (must not exceed genes left after filtering);
        ``None`` skips HVG selection.
    n_pcs : default 30
        Number of principal components; must be smaller than retained cells and genes.
    n_neighbors : default 30
        Neighbor count (integer >= 2, smaller than the number of cells) for neighbors and moments.
    dynamical : default False
        Only ``False``; ``True`` raises ``NotImplementedError``.
    counts_source : default 'layer:counts'
        ``'X'`` or ``'layer:<key>'`` holding raw integer counts written (filtered, normalized,
        log1p) to output X; cannot be a spliced/unspliced or model output layer.
    velocity_data : default None
        Optional donor AnnData or ``sctidy_object`` with the splice counts; when given,
        ``prepare_velocity_input`` runs first. ``None`` expects ``spliced``/``unspliced`` layers in
        ``data``.
    spliced_source : default None
        Donor spliced counts (``'X'`` or ``'layer:<key>'``); required with ``velocity_data``,
        otherwise must be ``None``.
    unspliced_source : default None
        Donor unspliced counts (``'X'`` or ``'layer:<key>'``); required with ``velocity_data``,
        otherwise must be ``None``.
    barcode_map : default None
        Passed to ``prepare_velocity_input``; only with ``velocity_data``.
    cell_policy : default 'exact'
        Passed to ``prepare_velocity_input`` (``'exact'`` or ``'intersection'``); only with
        ``velocity_data``.
    gene_policy : default 'exact'
        Passed to ``prepare_velocity_input`` (``'exact'`` or ``'intersection'``); only with
        ``velocity_data``.
    add_metrics : default True
        Bool; compute ``velocity_confidence`` (with ``velocity_length``,
        ``velocity_confidence_transition``) and ``velocity_pseudotime`` (with ``root_cells``,
        ``end_points``) in ``obs``.
    overwrite : default False
        Bool; allow replacing existing velocity, PCA, neighbors, HVG and related output namespaces
        in the returned copy (the input is never modified). A processed object that already has
        ``X_pca``/neighbors needs ``overwrite=True``; the velocity PCA and graph are computed on
        the retained genes and replace them in the copy.
    inplace : default False
        Must be ``False``; ``True`` raises an error (copy-only).

    Returns
    -------
    AnnData (or ``sctidy_object``) restricted to the retained genes, with log1p X, layers ``Ms``,
    ``Mu``, ``velocity``, ``variance_velocity``, normalized ``spliced``/``unspliced`` and raw
    ``spliced_counts``/``unspliced_counts``, ``obsm['X_pca']``, neighbors graphs,
    ``uns['velocity_graph']``, the ``add_metrics`` columns in ``obs``, and a record in
    ``uns['sctidy']['analyses']['velocity']``.

    Examples
    --------
    >>> from sctidy.trajectory.velocity_analysis import run_velocity
    >>> velocity_adata = run_velocity(adata, method='scvelo', counts_source='layer:counts', overwrite=True)
    """
    if not isinstance(add_metrics, (bool, np.bool_)):
        raise TypeError('add_metrics must be bool')
    if velocity_data is not None:
        if spliced_source is None or unspliced_source is None:
            raise ValueError('velocity_data requires spliced_source and unspliced_source')
        if inplace is not False:
            raise ValueError('inplace=True is not supported; run_velocity is copy-only')
        data = prepare_velocity_input(
            data, velocity_data, source=counts_source, spliced_source=spliced_source,
            unspliced_source=unspliced_source, barcode_map=barcode_map, cell_policy=cell_policy,
            gene_policy=gene_policy, overwrite=overwrite, inplace=False)
        counts_source = 'X'
    elif any(value is not None for value in (spliced_source, unspliced_source, barcode_map)) \
            or cell_policy != 'exact' or gene_policy != 'exact':
        raise ValueError('spliced_source, unspliced_source, barcode_map, cell_policy and '
                         'gene_policy apply only with velocity_data')
    a = _model_input(data, overwrite, inplace)
    if not isinstance(dynamical, (bool, np.bool_)):
        raise TypeError('dynamical must be bool')
    if dynamical:
        raise NotImplementedError('dynamical training is outside this interface')
    if method != 'scvelo':
        raise NotImplementedError('only method=scvelo stochastic is supported')
    n_jobs = require_single_thread(n_jobs, 'n_jobs')
    seed = _model_int(random_seed, 'random_seed', 0, 2**32 - 1)
    threshold = _model_int(min_shared_counts, 'min_shared_counts', 0)
    if n_top_genes is not None:
        n_top_genes = _model_int(n_top_genes, 'n_top_genes', 2)
    n_pcs = _model_int(n_pcs, 'n_pcs')
    n_neighbors = _model_int(n_neighbors, 'n_neighbors', 2)
    if a.n_obs < 3 or a.n_vars < 2 or n_neighbors >= a.n_obs:
        raise ValueError('requires >=3 cells, >=2 genes and n_neighbors < n_obs')
    outputs = {'layers': ('Ms', 'Mu', 'velocity', 'variance_velocity', 'spliced_counts', 'unspliced_counts'),
               'obsm': ('X_pca',), 'varm': ('PCs',),
               'uns': ('pca', 'neighbors', 'velocity_graph', 'velocity_graph_neg', 'velocity_params', 'hvg', 'log1p'),
               'obsp': ('connectivities', 'distances')}
    conflicts = [f'{slot}:{key}' for slot, keys in outputs.items() for key in keys if key in getattr(a, slot)]
    var_keys = [k for k in a.var if k.startswith(('velocity_', 'fit_')) or k in
                ('highly_variable', 'means', 'dispersions', 'dispersions_norm', 'n_counts', 'gene_count_corr')]
    obs_keys = [k for k in a.obs if k.startswith(('velocity_', 'initial_size'))
                or k in ('n_counts', 'root_cells', 'end_points')]
    reg = _preparation_registry(a)
    if conflicts or var_keys or obs_keys or 'velocity' in reg.get('analyses', {}):
        if not overwrite:
            raise FileExistsError('the input already has velocity/PCA/neighbors/HVG outputs ('
                                  + ', '.join((conflicts + var_keys + obs_keys)[:6]) + '); set overwrite=True to '
                                  'replace them in the returned copy (the input is never modified)')
    if not isinstance(counts_source, str):
        raise TypeError('counts_source must be an explicit string')
    if counts_source in {'layer:' + k for k in outputs['layers']} | {'layer:spliced', 'layer:unspliced'}:
        raise ValueError('counts_source overlaps a normalized or model output layer')
    rows, cols = np.arange(a.n_obs), np.arange(a.n_vars)
    matrices = {}
    for label, source in (('X', counts_source), ('spliced', 'layer:spliced'), ('unspliced', 'layer:unspliced')):
        entry = reg.get('sources', {}).get(source, {})
        if entry.get('kind', 'unknown') not in ('counts', 'unknown'):
            raise ValueError(f'{source} is explicitly registered as processed, not counts')
        matrices[label] = _preparation_counts(_preparation_source(a, source), rows, cols, f'{source} integer counts')
    try:
        import scvelo as scv
        import scanpy as sc
    except ImportError as exc:
        raise RuntimeError('scvelo and scanpy optional backends are required; see docs/DEPENDENCIES.md') from exc
    from sctidy.pp.dimensionality import _scanpy_neighbors
    # No inherited metadata participates in scientific computation.
    work = ad.AnnData(X=matrices['X'].copy(), obs=pd.DataFrame(index=a.obs_names.copy()),
                      var=pd.DataFrame(index=a.var_names.copy()))
    for key in ('spliced', 'unspliced'):
        work.layers[key] = matrices[key].copy()
        work.layers[key + '_counts'] = matrices[key].copy()
    with _model_scope(seed, n_jobs):
        scv.pp.filter_and_normalize(work, min_shared_counts=threshold,
                                    layers_normalize=['spliced', 'unspliced'], use_initial_size=False)
        if work.n_vars < 2:
            raise ValueError('min_shared_counts filtering retained fewer than two genes')
        if n_top_genes is not None:
            if n_top_genes > work.n_vars:
                raise ValueError('n_top_genes exceeds genes retained by min_shared_counts')
            temp = ad.AnnData(X=work.X.copy(), var=pd.DataFrame(index=work.var_names.copy()))
            sc.pp.log1p(temp)
            sc.pp.highly_variable_genes(temp, flavor='seurat', n_top_genes=n_top_genes)
            for key in ('highly_variable', 'means', 'dispersions', 'dispersions_norm'):
                work.var[key] = temp.var[key].copy()
            work = work[:, temp.var['highly_variable'].to_numpy()].copy()
        if not 0 < n_pcs < min(work.shape):
            raise ValueError('n_pcs must be strictly smaller than retained cells and genes')
        sc.pp.log1p(work)
        sc.pp.pca(work, n_comps=n_pcs, random_state=seed, mask_var=None)
        _scanpy_neighbors(sc, work, n_neighbors=n_neighbors, n_pcs=n_pcs,
                          use_rep='X_pca', random_state=seed, method='umap')
        scv.pp.moments(work, n_pcs=n_pcs, n_neighbors=n_neighbors)
        scv.tl.velocity(work, mode='stochastic')
        scv.tl.velocity_graph(work, n_jobs=n_jobs, show_progress_bar=False)
        if add_metrics:
            scv.tl.velocity_confidence(work)
            scv.tl.velocity_pseudotime(work)
    for key in ('Ms', 'Mu', 'velocity'):
        values = work.layers[key]
        if not np.isfinite(values.data if sparse.issparse(values) else values).all():
            raise ValueError(f'scvelo returned nonfinite {key}; inspect input/model suitability')
    result = _model_copy(a, work.var_names)
    for slot, keys in outputs.items():
        for key in keys:
            getattr(result, slot).pop(key, None)
    result.var.drop(columns=var_keys, inplace=True)
    result.obs.drop(columns=obs_keys, inplace=True)
    result.X = work.X.copy()
    for slot in ('layers', 'obsm', 'varm', 'obsp', 'uns'):
        for key, value in getattr(work, slot).items():
            getattr(result, slot)[key] = _preparation_metadata(value)
    for key in work.var:
        result.var[key] = work.var[key].copy()
    for key in work.obs:
        result.obs[key] = work.obs[key].copy()
    _model_registry(result)
    sources = dict(_registry.section(result, _registry.SOURCES))
    for key, kind in (('X', 'processed'), ('layer:spliced', 'normalized'),
                      ('layer:unspliced', 'normalized'), ('layer:spliced_counts', 'counts'),
                      ('layer:unspliced_counts', 'counts'), ('layer:Ms', 'processed'),
                      ('layer:Mu', 'processed'), ('layer:velocity', 'processed')):
        origin = ('layer:unspliced' if key in ('layer:unspliced', 'layer:unspliced_counts', 'layer:Mu')
                  else 'layer:spliced' if key in ('layer:spliced', 'layer:spliced_counts', 'layer:Ms')
                  else counts_source)
        sources[key] = {'kind': kind, 'operation': 'run_velocity', 'source': origin}
    sources['layer:variance_velocity'] = {'kind': 'processed', 'operation': 'run_velocity',
                                             'source': 'layer:spliced,layer:unspliced'}
    analyses = dict(_registry.section(result, _registry.ANALYSES))
    analyses['velocity'] = {
        'method': 'scvelo_stochastic', 'counts_source': counts_source,
        'source_kind': reg.get(_registry.SOURCES, {}).get(counts_source, {}).get('kind', 'unknown'),
        'input_shape': np.asarray(a.shape), 'output_shape': np.asarray(result.shape),
        'filtered_features': a.n_vars - result.n_vars, 'random_seed': seed, 'n_jobs': n_jobs,
        'min_shared_counts': threshold, 'n_top_genes': 'none' if n_top_genes is None else n_top_genes,
        'n_pcs': n_pcs, 'n_neighbors': n_neighbors, 'graph_key': 'uns:velocity_graph',
        'metrics': ['velocity_confidence', 'velocity_pseudotime'] if add_metrics else [],
        'preprocessing': 'filter shared counts; per-cell median normalization; temporary log1p X Seurat HVG; subset; log1p X; PCA; neighbors; moments',
        'hvg_input': 'temporary natural-log1p normalized X; seurat internally expm1 for dispersion',
        'scvelo_version': version('scvelo'), 'scanpy_version': version('scanpy'),
        'inherited_status': _model_inherited(a), 'inplace': False,
        'validation_boundary': 'numerical counts and backend outputs, not biological validity'}
    _registry.update_root(result, {_registry.SOURCES: sources, _registry.ANALYSES: analyses})
    return _model_return(data, result)


def _preparation_source(adata, source):
    """Resolve without slicing: sparse slicing may consolidate duplicate entries."""
    if not isinstance(source, str):
        raise TypeError('source must be an explicit string')
    if source == 'X':
        matrix = adata.X
    elif source.startswith('layer:') and source[6:] in adata.layers:
        matrix = adata.layers[source[6:]]
    else:
        raise ValueError("source must be X or an existing layer:<key>; raw is unsupported")
    if matrix is None:
        raise ValueError('selected source matrix is absent')
    return matrix


def _preparation_counts(matrix, rows, columns, label):
    """Validate effective selection BEFORE canonicalization; never densify.

    Counts are bounded per coordinate by int64, not by a global total. Sparse
    duplicate sums use Python integers only for duplicate groups, avoiding both
    int64 overflow and float rounding. Integer-valued floats are accepted as the
    exact stored value, strictly below 2**63; no lost upstream precision is inferred.
    """
    dtype = matrix.dtype
    if dtype.kind not in 'iuf':
        raise ValueError(f'{label}: original dtype must be real numeric, not bool/complex/object')

    def validate(values):
        if (not np.isfinite(values).all() or (values < 0).any()
                or (dtype.kind == 'f' and not np.equal(values, np.floor(values)).all())):
            raise ValueError(f'{label}: counts must be finite nonnegative integers')
        # Float comparison to int64.max would round the bound UP to 2**63.
        if dtype.kind == 'f':
            outside = (values >= 2**63).any()
        else:
            outside = (values > np.iinfo(np.int64).max).any()
        if outside:
            raise ValueError(f'{label}: counts exceed supported int64 range')

    if not sparse.issparse(matrix):
        selected = np.asarray(matrix)[np.ix_(rows, columns)].copy()
        validate(selected)
        return selected
    # COO conversion preserves original stored duplicates for CSR/CSC/COO.
    coo = matrix.tocoo(copy=True)
    row_lookup = np.full(matrix.shape[0], -1, dtype=np.intp)
    col_lookup = np.full(matrix.shape[1], -1, dtype=np.intp)
    row_lookup[rows] = np.arange(len(rows))
    col_lookup[columns] = np.arange(len(columns))
    r, c = row_lookup[coo.row], col_lookup[coo.col]
    keep = (r >= 0) & (c >= 0)
    values, r, c = coo.data[keep], r[keep], c[keep]
    validate(values)
    order = np.lexsort((c, r))
    values, r, c = values[order].astype(np.int64), r[order], c[order]
    if len(values):
        starts = np.r_[0, np.flatnonzero((r[1:] != r[:-1]) | (c[1:] != c[:-1])) + 1]
        ends = np.r_[starts[1:], len(values)]
        sums = values[starts].copy()
        for i in np.flatnonzero(ends - starts > 1):
            total = sum(int(v) for v in values[starts[i]:ends[i]])
            if total > np.iinfo(np.int64).max:
                raise ValueError(f'{label}: duplicate count sum exceeds int64 range')
            sums[i] = total
        values, r, c = sums, r[starts], c[starts]
    return sparse.csr_matrix((values, (r, c)), shape=(len(rows), len(columns)))


def _preparation_metadata(value):
    """Detach ordinary nested metadata, including object cells inside uns frames."""
    from copy import deepcopy
    from sctidy._utils.tidy_table import _copy_metadata
    if isinstance(value, pd.DataFrame):
        return _copy_metadata(value)
    if isinstance(value, dict):
        return {key: _preparation_metadata(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_preparation_metadata(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_preparation_metadata(item) for item in value)
    if isinstance(value, np.ndarray) and value.dtype.kind == 'O':
        result = value.copy()
        for index in np.ndindex(value.shape):
            result[index] = _preparation_metadata(value[index])
        return result
    return deepcopy(value)


def _preparation_registry(adata):
    registry = _registry.root(adata, strict=True)
    for key in (_registry.SOURCES, _registry.ANALYSES, _registry.REDUCTIONS, _registry.DEFAULTS):
        _registry.section(adata, key, strict=True)
    if 'schema_version' in registry and registry['schema_version'] != _registry.SCHEMA_VERSION:
        raise ValueError('unsupported sctidy schema_version')
    if any(not isinstance(value, dict) for value in registry.get(_registry.SOURCES, {}).values()):
        raise ValueError('source annotations must be dicts')
    return registry


@single_threaded
@single_cell_only
def prepare_velocity_input(data, velocity_data, *, source=None, spliced_source=None,
                           unspliced_source=None, obs_ids=None, feature_ids=None,
                           barcode_map=None, cell_policy='exact', gene_policy='exact',
                           overwrite=False, inplace=False, invert=False):
    """Attach ID-aligned splice counts on a detached target copy; never fit a model.

    X is explicitly replaced by the selected TARGET counts, without normalization.
    Sources are X or layer:<key>, never raw. Validation covers effective selected
    cells/features only (original dtypes and pre-consolidation stored entries).
    Target original order is authoritative; donor extras are allowed. Barcode maps
    are dicts from original donor IDs to target IDs; unmapped IDs are unchanged.
    Inherited graphs/results remain present but require scientific reassessment.

    Parameters
    ----------
    data : required
        Target AnnData or ``sctidy_object``.
    velocity_data : required
        Donor AnnData or ``sctidy_object`` holding the splice counts.
    source : default None
        Target count matrix copied to X: ``'X'`` or ``'layer:<key>'`` (``raw`` unsupported).
        ``None`` picks the source registered as raw counts in ``uns['sctidy']['sources']``:
        ``'layer:counts'``, else ``X``, else the only counts source (the object default from
        ``set_default_source`` chooses among several); it raises when there is none.
    spliced_source : default None
        Donor spliced counts: ``'X'`` or ``'layer:<key>'``. Must be given: ``None`` raises, because
        the registry has no spliced/unspliced kind and layers are not guessed.
    unspliced_source : default None
        Donor unspliced counts: ``'X'`` or ``'layer:<key>'``. Must be given: ``None`` raises,
        because the registry has no spliced/unspliced kind and layers are not guessed.
    obs_ids : default None
        Optional target cell IDs to keep; ``None`` uses all target cells.
    feature_ids : default None
        Optional target feature IDs to keep; ``None`` uses all target features.
    barcode_map : default None
        Plain dict mapping donor cell IDs to target cell IDs; unmapped donor IDs are used
        unchanged.
    cell_policy : default 'exact'
        ``'exact'`` (every requested target cell must exist in the donor) or ``'intersection'``
        (drop unmatched cells).
    gene_policy : default 'exact'
        ``'exact'`` or ``'intersection'``, as for cells.
    overwrite : default False
        Bool; allow replacing existing ``spliced``/``unspliced`` layers and the preparation record.
    inplace : default False
        Must be ``False``; ``True`` raises an error.
    invert : default False
        Keep the complement of each supplied selection in original order: ``obs_ids`` and
        ``feature_ids`` independently on the target axes. Empty lists and all-false masks keep all;
        repeated exclusions count once. Selecting an entire axis or supplying no selection raises
        ``ValueError``.

    Returns
    -------
    AnnData (or ``sctidy_object`` when ``data`` is one) with aligned cells/features, counts in X,
    ``spliced``/``unspliced`` layers, and a record (alignment counts, cell/feature support, barcode
    mapping, inherited-status table) in ``uns['sctidy']['analyses']['prepare_velocity_input']``.

    Examples
    --------
    >>> from sctidy.trajectory.velocity_analysis import prepare_velocity_input
    >>> velocity_input = prepare_velocity_input(adata, loom_adata, source='layer:counts', spliced_source='layer:spliced', unspliced_source='layer:unspliced')
    """
    from sctidy.core.single_cell import _validate, _ids, _select, _validate_invert, subset_by_ids
    from sctidy._utils.tidy_table import _metadata_columns as _columns
    from sctidy.core.tidy_object import sctidy_object
    for label, flag in (('overwrite', overwrite), ('inplace', inplace)):
        if not isinstance(flag, (bool, np.bool_)):
            raise TypeError(f'{label} must be bool')
    if inplace:
        raise ValueError('inplace=True is unsupported: preparation may change shape')
    for label, policy in (('cell_policy', cell_policy), ('gene_policy', gene_policy)):
        if not isinstance(policy, str) or policy not in ('exact', 'intersection'):
            raise ValueError(f'{label} must be exact or intersection')
    target = data.adata if isinstance(data, sctidy_object) else data
    donor = velocity_data.adata if isinstance(velocity_data, sctidy_object) else velocity_data
    for a in (target, donor):
        _validate(a)
        if a.isbacked:
            raise ValueError('backed inputs are unsupported; explicitly use to_memory()')
        if a.raw is not None:
            _ids(a.raw.var_names, 'raw feature IDs')
            _columns(a.raw.var)
        _preparation_registry(a)
    registry = _preparation_registry(target)
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(target, source, COUNTS)
    for label, value in (('spliced_source', spliced_source), ('unspliced_source', unspliced_source)):
        if value is None:
            raise ValueError(f'{label}=None cannot be resolved: the source registry has no spliced/unspliced '
                             f"kind and layers are not guessed; pass {label} explicitly, e.g. "
                             f"'layer:{label.removesuffix('_source')}'")
    target_matrix = _preparation_source(target, source)
    splice_matrix = _preparation_source(donor, spliced_source)
    unsplice_matrix = _preparation_source(donor, unspliced_source)
    _validate_invert(invert, obs_ids, feature_ids)
    rows = _select(target.obs_names, obs_ids, 'obs_ids', invert=invert)
    cols = _select(target.var_names, feature_ids, 'feature_ids', invert=invert)
    requested_rows, requested_cols = rows.copy(), cols.copy()
    if barcode_map is None:
        barcode_map = {}
    if not isinstance(barcode_map, dict):
        raise TypeError('barcode_map must be a dict of donor ID -> target ID')
    _ids(barcode_map.keys(), 'barcode_map donor IDs')
    _ids(barcode_map.values(), 'barcode_map target IDs')
    if (not pd.Index(list(barcode_map)).isin(donor.obs_names).all()
            or not pd.Index(list(barcode_map.values())).isin(target.obs_names).all()):
        raise ValueError('barcode_map contains unknown donor or target IDs')
    mapped = pd.Index([barcode_map.get(name, name) for name in donor.obs_names])
    if not mapped.is_unique:
        raise ValueError('barcode_map collides across mapped and unmapped donor IDs')
    row_present = target.obs_names[rows].isin(mapped)
    col_present = target.var_names[cols].isin(donor.var_names)
    for policy, present, label in ((cell_policy, row_present, 'cells'),
                                   (gene_policy, col_present, 'features')):
        if policy == 'exact' and not present.all():
            raise ValueError(f'exact policy: donor is missing requested target {label}')
    rows, cols = rows[row_present], cols[col_present]
    if not len(rows) or not len(cols):
        raise ValueError('alignment retained no cells or no features')
    if not overwrite and (any(k in target.layers for k in ('spliced', 'unspliced'))
                          or 'prepare_velocity_input' in registry.get('analyses', {})):
        raise FileExistsError('preparation output exists; set overwrite=True explicitly')
    donor_rows = mapped.get_indexer(target.obs_names[rows])
    donor_cols = donor.var_names.get_indexer(target.var_names[cols])
    # Validate all three matrices before target subsetting can consolidate storage.
    counts = _preparation_counts(target_matrix, rows, cols, 'target source')
    spliced = _preparation_counts(splice_matrix, donor_rows, donor_cols, 'spliced source')
    unspliced = _preparation_counts(unsplice_matrix, donor_rows, donor_cols, 'unspliced source')
    result = subset_by_ids(target, obs_ids=target.obs_names[rows], feature_ids=target.var_names[cols])
    result.uns = _preparation_metadata(target.uns)
    for slot in ('obsm', 'varm'):
        for key, value in list(getattr(result, slot).items()):
            if isinstance(value, pd.DataFrame):
                getattr(result, slot)[key] = _preparation_metadata(value)
    result.X = counts
    result.layers['spliced'], result.layers['unspliced'] = spliced, unspliced
    affected = []
    reason = 'inherited, not recomputed after cell/feature alignment, source-to-X and splice attachment'
    for slot in ('obsm', 'varm', 'obsp', 'varp', 'uns'):
        for key in getattr(target, slot):
            if slot != 'uns' or key != _registry.ROOT:
                affected.append((f'{slot}:{key}', 'requires_reassessment', reason))
    for key in target.layers:
        if key not in ('spliced', 'unspliced'):
            status = 'requires_reassessment' if key in ('Ms', 'Mu') or 'velocity' in key else 'inherited'
            affected.append((f'layer:{key}', status, 'retained target layer; moments/velocity are not revalidated'))
    for kind in (_registry.SOURCES, _registry.REDUCTIONS, _registry.ANALYSES):
        for key in registry.get(kind, {}):
            affected.append((f'sctidy.{kind}:{key}', 'requires_reassessment', reason))
    reg = dict(_registry.root(result))
    reg.setdefault('schema_version', _registry.SCHEMA_VERSION)
    sources = dict(_registry.section(result, _registry.SOURCES))
    previous = {name: _preparation_metadata(sources[name])
                for name in ('X', 'layer:spliced', 'layer:unspliced') if name in sources}
    for name, origin, owner in (('X', source, 'target'),
                                ('layer:spliced', spliced_source, 'donor'),
                                ('layer:unspliced', unspliced_source, 'donor')):
        sources[name] = {'kind': 'counts', 'source': origin, 'input_object': owner,
                         'validation_scope': 'effective selected cells/features; original stored entries',
                         'operation': 'prepare_velocity_input'}
    support = pd.DataFrame({'target_id': target.obs_names[rows].tolist(),
                            'donor_original_id': donor.obs_names[donor_rows].tolist(),
                            'donor_mapped_id': mapped[donor_rows].tolist()})
    mapping = pd.DataFrame({'donor_original_id': donor.obs_names.tolist(),
                           'donor_mapped_id': mapped.tolist(),
                           'explicitly_mapped': [name in barcode_map for name in donor.obs_names],
                           'retained': np.isin(np.arange(donor.n_obs), donor_rows)})
    record = {
        'source': source, 'spliced_source': spliced_source, 'unspliced_source': unspliced_source,
        'source_to_X': 'selected target counts copied to X without normalization',
        'original_X_status': ('inherited selected counts' if source == 'X'
                              else 'replaced by explicit target source; original annotations inherited, not revalidated'),
        'target_shape': np.asarray(target.shape, dtype=np.int64),
        'donor_shape': np.asarray(donor.shape, dtype=np.int64),
        'output_shape': np.asarray(result.shape, dtype=np.int64),
        'cell_policy': cell_policy, 'gene_policy': gene_policy,
        'overwrite': bool(overwrite), 'inplace': False,
        'counts_validation_scope': 'effective retained cells/features only; original dtype and stored entries before consolidation',
        'count_range': 'each stored value and consolidated coordinate <= int64.max; exact Python integer duplicate sums',
        'model_computed': False, 'training_performed': False,
        'alignment': {'requested_cells': len(requested_rows), 'requested_features': len(requested_cols),
                      'retained_cells': len(rows), 'retained_features': len(cols),
                      'lost_cells': len(requested_rows) - len(rows),
                      'lost_features': len(requested_cols) - len(cols),
                      'unrequested_target_cells': target.n_obs - len(requested_rows),
                      'unrequested_target_features': target.n_vars - len(requested_cols),
                      'unused_donor_cells': donor.n_obs - len(rows),
                      'unused_donor_features': donor.n_vars - len(cols)},
        'cell_support': support, 'barcode_mapping': mapping,
        'feature_support': pd.DataFrame({'target_id': target.var_names[cols].tolist(),
                                         'donor_id': donor.var_names[donor_cols].tolist()}),
        'inherited_status': pd.DataFrame(affected, columns=['key', 'status', 'reason']),
        'previous_source_annotations': previous,
    }
    analyses = dict(_registry.section(result, _registry.ANALYSES))
    analyses['prepare_velocity_input'] = record
    reg[_registry.SOURCES] = sources
    reg[_registry.ANALYSES] = analyses
    _registry.update_root(result, reg)
    warnings.warn('prepare_velocity_input only aligns counts; inherited embeddings, graphs, moments, '
                  'analyses and source annotations require reassessment, not revalidation.',
                  UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    return sctidy_object(result) if isinstance(data, sctidy_object) else result


# ---------------------------------------------------------------------------
# Batch runs and plotting (ported from py_scripts velocity_workflow.py and
# plot_rna_velocity.py; no path cache, loom, R bridge or automatic saving).
# ---------------------------------------------------------------------------

_VELOCITY_METHODS = {'scvelo': 'scVelo', 'velovi': 'VeloVI'}
_VELOCITY_PLOTS = ('stream', 'grid', 'embedding', 'umap')
# Default creation sizes (inches).
_VELOCITY_FIGSIZE = (8.0, 8.0)
_VELOCITY_RESULT_FIGSIZE = (10.0, 8.0)


def _plot_real(value, name, *, positive):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value) or (value <= 0 if positive else value < 0)):
        raise ValueError(f'{name} must be a finite {"positive" if positive else "nonnegative"} number')
    return float(value)


def _plot_adata(data):
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.core.single_cell import _validate
    a = data.adata if isinstance(data, sctidy_object) else data
    _validate(a)
    if a.isbacked:
        raise ValueError('backed inputs are unsupported; explicitly use to_memory()')
    return a


def _plot_basis(a, reduction):
    """scVelo/Scanpy basis name and obsm key for a lowercase reduction name."""
    from sctidy.core._api_utils import resolve_reduction
    key = resolve_reduction(a, reduction)
    return (key[2:] if key.startswith('X_') else key), key


def _plot_velocity_input(a, embedding_key):
    """Minimum fields used by scVelo plotting (py_scripts validate_velocity_input)."""
    if embedding_key not in a.obsm:
        raise ValueError(f'input lacks obsm[{embedding_key!r}]')
    embedding = np.asarray(a.obsm[embedding_key])
    if (embedding.ndim != 2 or embedding.shape[0] != a.n_obs or embedding.shape[1] < 2
            or embedding.dtype.kind not in 'iuf'):
        raise ValueError(f'{embedding_key!r} requires aligned cells and at least two real dimensions')
    if not np.isfinite(embedding).all():
        raise ValueError(f'{embedding_key!r} must be finite')
    if 'velocity' not in a.layers:
        raise ValueError("input lacks layers['velocity']; run velocity first")
    graph = a.uns.get('velocity_graph', a.obsp.get('velocity_graph'))
    if graph is None:
        raise ValueError('input lacks velocity_graph; run velocity_graph first')
    if getattr(graph, 'shape', None) != (a.n_obs, a.n_obs):
        raise ValueError('velocity_graph must be aligned with all cells')


def _plot_work_copy(a):
    """Detached plotting copy; scVelo/Scanpy write velocity_<basis> and palettes."""
    work = a.copy()
    for key in ('velocity_graph', 'velocity_graph_neg'):
        # scVelo reads the graph from uns; mirror an obsp-only graph on the copy.
        if key not in work.uns and key in work.obsp:
            work.uns[key] = work.obsp[key]
    return work


def _plot_colors(a, color):
    colors = [color] if isinstance(color, str) else color
    if isinstance(colors, (bytes, dict)) or not isinstance(colors, (list, tuple, pd.Index)):
        raise TypeError('color must be an obs column name or a list/tuple of names')
    colors = list(colors)
    if not colors or any(not isinstance(c, str) or not c.strip() for c in colors):
        raise ValueError('color must contain at least one nonblank obs column name')
    if len(set(colors)) != len(colors):
        raise ValueError('color must not contain duplicates')
    missing = [c for c in colors if c not in a.obs.columns]
    if missing:
        raise ValueError(f'requested color fields are absent from obs: {missing}')
    return colors


def _velocity_style_options(point_size, point_alpha, axis_labels, legend_position, show):
    options = {}
    if point_size is not None:
        options['size'] = _plot_real(point_size, 'point_size', positive=False)
    if point_alpha is not None:
        options['alpha'] = _plot_real(point_alpha, 'point_alpha', positive=True)
        if options['alpha'] > 1:
            raise ValueError('point_alpha must be at most 1')
    if not isinstance(axis_labels, bool) or not isinstance(show, bool):
        raise ValueError('axis_labels and show must be boolean')
    if not isinstance(legend_position, str) or legend_position not in (
            'left', 'right', 'top', 'bottom', 'none'):
        raise ValueError('invalid legend_position')
    return options


def _velocity_titles(title, names, *, result=False):
    if title is None:
        return {}
    if isinstance(title, str) and (result or len(names) == 1):
        return dict.fromkeys(names, title)
    if (isinstance(title, Mapping) and not set(title).difference(names)
            and all(isinstance(v, str) for v in title.values())):
        return dict(title)
    raise ValueError('title must provide strings for requested plots only')


def _velocity_color_options(work, column, values=None, cmap=None, limits=None):
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    from sctidy.plotting.palettes import _category_levels, category_colors
    from sctidy.plotting.visualization import _labels

    series = work.obs[column]
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        if values is not None:
            raise ValueError('color_values requires categorical color')
        options = {}
        if cmap is not None:
            if isinstance(cmap, (list, tuple, np.ndarray)):
                if len(cmap) < 2:
                    raise ValueError('expression_colors requires at least two colors')
                cmap = LinearSegmentedColormap.from_list('expression', list(cmap))
            try:
                options['color_map'] = colormaps.get_cmap(cmap)
            except TypeError as exc:
                raise ValueError('invalid expression_colors') from exc
        if limits is not None:
            if (not isinstance(limits, (tuple, list, np.ndarray)) or len(limits) != 2
                    or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real)
                           or not np.isfinite(v) for v in limits)
                    or limits[0] >= limits[1]):
                raise ValueError('expression_range must be a finite increasing pair')
            options.update(vmin=limits[0], vmax=limits[1])
        return options

    if cmap is not None or limits is not None:
        raise ValueError('expression_colors and expression_range require continuous color')
    palette = category_colors(_category_levels(work, column))
    if isinstance(values, Mapping):
        palette.update({k: values[k] for k in palette if k in values})
    elif values is not None:
        if not isinstance(values, (tuple, list, np.ndarray, pd.Index)) or len(values) != len(palette):
            raise ValueError('color_values must match the category count')
        palette = dict(zip(palette, values))
    labels, _ = _labels(series, allow_bool=True)
    work.obs[column] = pd.Categorical(labels, categories=list(palette), ordered=True)
    colors = [to_hex(v) for v in palette.values()]
    work.uns[f'{column}_colors'] = colors
    return {'palette': colors}


def _velocity_save_target(save, dpi, names, *, directory):
    """Validate ``save``/``dpi`` with the messages of the former Matplotlib velocity plots."""
    from matplotlib.backend_bases import FigureCanvasBase
    if save is None:
        return 300
    dpi = _plot_real(dpi, 'dpi', positive=True)
    if not isinstance(save, (str, Path)) or not str(save).strip() or '\x00' in str(save):
        raise ValueError('save requires a nonblank path')
    path = Path(save)
    if directory:
        if (not path.is_dir() and (path.exists() or path.suffix)) or any(
                Path(k).name != k or '\\' in k or '\x00' in k for k in names):
            raise ValueError('save requires a directory and valid plot names')
    elif path.suffix[1:].lower() not in FigureCanvasBase.get_supported_filetypes() or path.is_dir():
        raise ValueError('save requires a supported image file extension')
    return dpi


def _velocity_axes(figsize):
    """Off-screen Axes for scVelo/Scanpy: the figure is never registered with pyplot."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    figure = Figure(figsize=figsize, layout='constrained')
    FigureCanvasAgg(figure)
    return figure.add_subplot()


def _velocity_draw(work, color, plot, basis_name, figsize, smooth, min_mass, options, title=None):
    """Run the scVelo/Scanpy plot of ``plot`` off screen and return its Axes.

    Colorbars are always disabled here (plotnine draws its own); pyplot colorbars would
    otherwise open a global figure.
    """
    import scvelo as scv
    ax = _velocity_axes(figsize)
    kwargs = dict(options, basis=basis_name, color=color, ax=ax, show=False)
    if title is not None:
        kwargs['title'] = title
    if plot == 'umap':
        import scanpy as sc
        sc.pl.embedding(work, colorbar_loc=None, **kwargs)
    elif plot == 'stream':
        scv.pl.velocity_embedding_stream(work, smooth=smooth, min_mass=min_mass, colorbar=False, **kwargs)
    elif plot == 'grid':
        scv.pl.velocity_embedding_grid(work, smooth=smooth, min_mass=min_mass, colorbar=False, **kwargs)
    else:
        scv.pl.velocity_embedding(work, colorbar=False, **kwargs)
    return ax


def _velocity_categories(rgba, palette, n):
    """Category of each drawn colour (RGB match against the palette), or None if uniform."""
    from matplotlib.colors import to_rgb
    rgba = np.asarray(rgba, dtype=float).reshape(-1, 4)
    if len(rgba) != n:
        return None
    lookup = {tuple(np.round(to_rgb(v), 4)): k for k, v in palette.items()}
    return pd.Categorical([lookup.get(tuple(np.round(c[:3], 4))) for c in rgba], categories=list(palette))


def _velocity_ggplot(ax, work, column, figsize, title):
    """Rebuild the off-screen scVelo/Scanpy Axes ``ax`` as a plotnine ggplot.

    Points (PathCollection offsets, sizes, alpha and colours), stream lines (LineCollection
    segments with their widths), stream arrow heads (FancyArrowPatch) and quiver arrows
    (offsets plus U/V in data units) are redrawn with geom_point and geom_segment; on-data
    category labels become geom_text. Sizes in points are converted to plotnine units.
    """
    from matplotlib.collections import LineCollection, PathCollection
    from matplotlib.colors import to_hex
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.quiver import Quiver
    from mizani.bounds import squish
    from plotnine import (aes, arrow, coord_fixed, element_blank, element_text, geom_point,
                          geom_segment, geom_text, ggplot, guide_legend, guides, labs,
                          scale_color_gradientn, scale_color_manual, scale_size_identity, theme)
    from sctidy.plotting._plotnine_compat import theme_sctidy

    factor = np.sqrt(np.pi)  # plotnine SIZE_FACTOR: points per plotnine size unit
    series = work.obs[column]
    continuous = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    palette = None if continuous else dict(zip(
        series.cat.categories, work.uns.get(f'{column}_colors', [])))
    scale = None

    def colours(collection, n):
        """(mapped values or None, constant colour or None) of a drawn collection."""
        nonlocal scale
        values = collection.get_array()
        if continuous and values is not None and len(values) == n:
            if scale is None:
                cmap = collection.get_cmap()
                scale = scale_color_gradientn(
                    colors=[to_hex(cmap(v)) for v in np.linspace(0, 1, 256)],
                    limits=collection.get_clim(), oob=squish, name='')
            return np.asarray(values, dtype=float), None
        face = collection.get_facecolor()
        if palette and (mapped := _velocity_categories(face, palette, n)) is not None:
            return mapped, None
        face = np.asarray(face).reshape(-1, 4)
        return None, to_hex(face[0][:3]) if len(face) else 'black'

    layers = []
    width = figsize[0] * ax.get_position().width
    for collection in sorted(ax.collections, key=lambda c: c.get_zorder()):
        if isinstance(collection, Quiver):
            offsets = np.asarray(collection.get_offsets(), dtype=float)
            u = np.ma.filled(np.ma.asarray(collection.U, dtype=float), np.nan).ravel()
            v = np.ma.filled(np.ma.asarray(collection.V, dtype=float), np.nan).ravel()
            shift = 1 / (collection.scale or 1)
            frame = pd.DataFrame({'x': offsets[:, 0], 'y': offsets[:, 1],
                                  'xend': offsets[:, 0] + u * shift, 'yend': offsets[:, 1] + v * shift})
            values, constant = colours(collection, len(frame))
            shaft = collection.width * width  # inches; quiver widths are fractions of the axes width
            head = arrow(length=collection.headlength * shaft, type='closed',
                         angle=float(np.degrees(np.arctan(collection.headwidth / 2 / collection.headlength))))
            style = dict(size=shaft * 72 / factor, arrow=head, inherit_aes=False)
            if values is None:
                layers.append(geom_segment(aes('x', 'y', xend='xend', yend='yend'), frame.dropna(),
                                           color=constant, **style))
            else:
                frame['value'] = values
                layers.append(geom_segment(aes('x', 'y', xend='xend', yend='yend', color='value'),
                                           frame.dropna(subset=['xend', 'yend']), **style))
        elif isinstance(collection, LineCollection):
            rows = []
            widths = np.broadcast_to(collection.get_linewidths(), (len(collection.get_segments()),))
            for line, lw in zip(collection.get_segments(), widths):
                line = np.asarray(line, dtype=float)
                rows.extend((*a, *b, lw) for a, b in zip(line[:-1], line[1:]))
            if rows:
                frame = pd.DataFrame(rows, columns=['x', 'y', 'xend', 'yend', 'lw'])
                frame['lw'] /= factor
                edge = np.asarray(collection.get_edgecolor()).reshape(-1, 4)
                layers.append(geom_segment(aes('x', 'y', xend='xend', yend='yend', size='lw'), frame,
                                           color=to_hex(edge[0][:3]) if len(edge) else 'black',
                                           inherit_aes=False, show_legend=False))
        elif isinstance(collection, PathCollection):
            offsets = np.asarray(collection.get_offsets(), dtype=float).reshape(-1, 2)
            if not len(offsets):
                continue  # legend proxies
            frame = pd.DataFrame({'x': offsets[:, 0], 'y': offsets[:, 1]})
            sizes = np.broadcast_to(collection.get_sizes(), (len(frame),))
            frame['s'] = np.sqrt(sizes / np.pi)
            face = np.asarray(collection.get_facecolor()).reshape(-1, 4)
            alpha = collection.get_alpha()
            alpha = float(alpha if alpha is not None else (face[0, 3] if len(face) else 1))
            values, constant = colours(collection, len(frame))
            style = dict(alpha=alpha, stroke=0, inherit_aes=False)
            if values is None:
                layers.append(geom_point(aes('x', 'y', size='s'), frame, color=constant,
                                         show_legend=False, **style))
            else:
                frame['value'] = values
                layers.append(geom_point(aes('x', 'y', size='s', color='value'), frame, **style))
    for patch in ax.patches:
        if not isinstance(patch, FancyArrowPatch) or patch._posA_posB is None:
            continue
        (x, y), (xend, yend) = patch._posA_posB
        style = patch.get_arrowstyle()
        length = getattr(style, 'head_length', .4) * patch.get_mutation_scale() / 72
        angle = np.degrees(np.arctan(getattr(style, 'head_width', .2) / getattr(style, 'head_length', .4)))
        colour = to_hex(patch.get_edgecolor()[:3])
        layers.append(geom_segment(aes('x', 'y', xend='xend', yend='yend'),
                                   pd.DataFrame({'x': [x], 'y': [y], 'xend': [xend], 'yend': [yend]}),
                                   size=patch.get_linewidth() / factor, color=colour,
                                   arrow=arrow(length=length, angle=float(angle), type='closed'),
                                   inherit_aes=False))
    labels = [t for t in ax.texts if t.get_text().strip()]
    for text in labels:
        x, y = text.get_position()
        layers.append(geom_text(aes('x', 'y', label='label'),
                                pd.DataFrame({'x': [x], 'y': [y], 'label': [text.get_text()]}),
                                size=text.get_fontsize(), fontweight=text.get_fontweight(),
                                color=to_hex(text.get_color()), ha=text.get_ha(), inherit_aes=False))

    plot = ggplot() + layers
    plot += scale if scale is not None else scale_color_manual(
        values=palette or {}, limits=list(palette or {}), drop=False, na_value='lightgrey', name='')
    plot += scale_size_identity()
    if palette:
        # On-data labels replace the legend, as in scVelo; otherwise keep opaque legend keys.
        plot += guides(color='none' if labels else guide_legend(override_aes={'alpha': 1, 'size': 3}))
    plot += coord_fixed(ratio=1, xlim=ax.get_xlim(), ylim=ax.get_ylim(), expand=False)
    plot += labs(x=ax.get_xlabel(), y=ax.get_ylabel(), title=ax.get_title() if title is None else title)
    plot += theme_sctidy(frame=False) + theme(
        figure_size=figsize, plot_title=element_text(size=13, weight='semibold', ha='center'),
        legend_title=element_blank())  # scVelo/Scanpy legends and colorbars carry no title
    if not len(ax.get_xticks()):
        plot += theme(axis_text=element_blank(), axis_ticks=element_blank())
    return plot


@sctidy_io
@single_threaded
def plot_rna_velocity(data, *, color, plot='stream', reduction='umap', smooth=0.8, min_mass=1.0,
                      point_size=None, point_alpha=None, color_values=None, expression_colors=None, expression_range=None,
                      title=None, axis_labels=True, legend_position='right', figsize=None, show=True,
                      save=None, dpi=300):
    """Draw scVelo velocity plots on a detached copy as plotnine plots without mutating input.

    ``plot`` is stream, grid, embedding (scVelo arrows) or umap (plain Scanpy
    embedding of ``reduction``). Requires layers['velocity'], an aligned
    velocity_graph (uns or obsp) and finite obsm['X_<reduction>']; ``color`` must be
    obs columns. scVelo computes ``velocity_<reduction>`` on the copy when absent.
    scVelo/Scanpy draw on an off-screen Matplotlib figure that is never registered with
    pyplot; its points, stream lines, arrows and on-data labels are redrawn with plotnine
    (geom_point, geom_segment, geom_text).

    Returns one ggplot for a single color name, or a dict color->ggplot for a
    list/tuple of colors; the dict is displayed once as one combined figure. Plots
    default to 8 x 8 inches; ``+ theme(figure_size=(w, h))`` resizes a returned ggplot.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object`` with velocity results.
    color : required
        ``obs`` column name, or list/tuple of unique column names (one plot each).
    plot : default 'stream'
        ``'stream'``, ``'grid'``, ``'embedding'`` (scVelo arrows) or ``'umap'`` (plain Scanpy
        embedding).
    reduction : default 'umap'
        Reduction name of the embedding (``obsm['X_<reduction>']``).
    smooth : default 0.8
        Nonnegative smoothing passed to scVelo stream/grid plots.
    min_mass : default 1.0
        Nonnegative minimum mass passed to scVelo stream/grid plots.
    point_size : default None
        Nonnegative point size, or backend default.
    point_alpha : default None
        Point opacity in (0, 1], or backend default.
    color_values : default None
        Category mapping or ordered colors. Missing labels use the default categorical palette (see
        ``set_default_palette``).
    expression_colors : default None
        Continuous colormap name, object or sequence of at least two colors.
    expression_range : default None
        Increasing finite limits for continuous colors.
    title : default None
        Single title or mapping keyed by color.
    axis_labels : default True
        Keep axis labels and ticks.
    legend_position : default 'right'
        Legend location (right, left, top, bottom or none). None as a string hides colorbars too.
    figsize : default None
        Positive (width, height) in inches, default (8, 8).
    show : default True
        Display once after optional export.
    save : default None
        Image path for one column name or directory for a sequence (one PNG per column).
    dpi : default 300
        Positive resolution used only when saving.

    Returns
    -------
    plotnine ggplot for a single colour name, or dict colour -> ggplot for a list/tuple (accepts
    ``+ theme(figure_size=...)``).

    Examples
    --------
    >>> from plotnine import theme
    >>> from sctidy.trajectory.velocity_analysis import plot_rna_velocity
    >>> plot_rna_velocity(velocity_adata, color='celltype', show=False) + theme(figure_size=(10, 10))
    >>> plots = velocity_obj.plot_rna_velocity(color=['celltype', 'velocity_pseudotime'], save='velocity')
    """
    a = _plot_adata(data)
    if not isinstance(plot, str) or plot not in _VELOCITY_PLOTS:
        raise ValueError(f'plot must be one of: {", ".join(_VELOCITY_PLOTS)}')
    basis_name, embedding_key = _plot_basis(a, reduction)
    smooth = _plot_real(smooth, 'smooth', positive=False)
    min_mass = _plot_real(min_mass, 'min_mass', positive=False)
    _plot_velocity_input(a, embedding_key)
    colors = _plot_colors(a, color)
    try:
        import scvelo  # noqa: F401
    except ImportError as exc:
        raise RuntimeError('scvelo optional backend is required; see docs/DEPENDENCIES.md') from exc
    work = _plot_work_copy(a)
    options = _velocity_style_options(point_size, point_alpha, axis_labels, legend_position, show)
    titles = _velocity_titles(title, colors)
    if figsize is None:
        figsize = _VELOCITY_FIGSIZE
    if not isinstance(figsize, tuple) or len(figsize) != 2:
        raise ValueError('figsize must be a positive pair')
    figsize = tuple(_plot_real(v, 'figsize', positive=True) for v in figsize)
    single = isinstance(color, str)
    dpi = _velocity_save_target(save, dpi, colors, directory=not single)
    from sctidy.plotting._plotnine_compat import _plot_output_options
    finish = _plot_output_options(None, axis_labels, legend_position, figsize, show, save, dpi,
                                  add_title=False, create_parents=True,
                                  panels=() if single else tuple(colors))
    plots = {}
    for column in colors:
        style = _velocity_color_options(work, column, color_values, expression_colors, expression_range)
        ax = _velocity_draw(work, column, plot, basis_name, figsize, smooth, min_mass, {**options, **style})
        plots[column] = _velocity_ggplot(ax, work, column, figsize, titles.get(column))
    return finish(plots[color]) if single else finish(plots)


@sctidy_io
@single_threaded
def plot_velocity_result(data, *, method, annotation_column, smooth=0.8, min_mass=1.0,
                         time_cmap='coolwarm',
                         point_size=None, point_alpha=None, title=None, axis_labels=True, legend_position='right', show=True,
                         save=None, dpi=300):
    """Method-specific UMAP metric panels plus an annotation stream plot.

    Ported from py_scripts ``plot_velocity_result`` for an in-memory result
    (no path layout, h5ad loading, external Seurat UMAP or R bridge). Panels:
    scvelo -> annotation, velocity_pseudotime, velocity_confidence (both
    required in obs); velovi -> annotation, latent_time (required). The
    UniTVelo backend was removed: method='unitvelo' raises ValueError. Metrics are displayed, never computed. For velovi the velocity
    layer is densified (float32) and velocity_umap recomputed on the copy, as in
    the source. ``time_cmap`` colors the continuous panels only; no global
    settings change. Returns {'embedding': composition, 'stream': ggplot}: the
    embedding entry places one plotnine panel per metric side by side (each with its
    own colour scale), 10 x 8 inches; the stream entry is 8 x 8 inches. The dict is
    displayed once as one figure. ``+ theme(figure_size=(w, h))`` resizes an entry (the
    whole composition for embedding); use ``& theme(...)`` for other theme elements of
    every embedding panel.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object`` with velocity results.
    method : required
        ``'scvelo'`` or ``'velovi'`` (case-insensitive); ``'unitvelo'`` raises an error (backend
        removed).
    annotation_column : required
        ``obs`` column used for the annotation panel and the stream plot colour.
    smooth : default 0.8
        Nonnegative smoothing passed to the stream plot.
    min_mass : default 1.0
        Nonnegative minimum mass passed to the stream plot.
    time_cmap : default 'coolwarm'
        Matplotlib colormap name or ``Colormap`` for the continuous panels.
    point_size : default None
        Nonnegative point size, or backend default.
    point_alpha : default None
        Point opacity in (0, 1], or backend default.
    title : default None
        Shared title or mapping keyed by embedding and stream.
    axis_labels : default True
        Keep axis labels and ticks.
    legend_position : default 'right'
        Legend location (right, left, top, bottom or none). None as a string hides colorbars too.
    show : default True
        Display once after optional export.
    save : default None
        Directory for embedding.png and stream.png. File paths are rejected.
    dpi : default 300
        Positive resolution used only when saving.

    Returns
    -------
    dict with ``embedding`` (plotnine composition, 10 x 8 inches) and ``stream`` (ggplot, 8 x 8
    inches).

    Examples
    --------
    >>> from plotnine import theme
    >>> from sctidy.trajectory.velocity_analysis import plot_velocity_result
    >>> plots = plot_velocity_result(velocity_adata, method='scvelo', annotation_column='celltype')
    >>> plots['stream'] + theme(figure_size=(10, 10))
    >>> plots = velocity_obj.plot_velocity_result(method='scvelo', annotation_column='celltype', show=False, save='velocity')
    """
    from matplotlib import colormaps
    from matplotlib.colors import Colormap
    a = _plot_adata(data)
    if isinstance(method, str) and method.lower() == 'unitvelo':
        raise ValueError("the UniTVelo backend was removed from scTidy; method must be scvelo or velovi")
    if not isinstance(method, str) or method.lower() not in _VELOCITY_METHODS:
        raise ValueError('method must be scvelo or velovi')
    label = _VELOCITY_METHODS[method.lower()]
    if not isinstance(annotation_column, str) or not annotation_column.strip():
        raise ValueError('annotation_column must be a nonblank obs column name')
    if not isinstance(time_cmap, (str, Colormap)):
        raise TypeError('time_cmap must be a Matplotlib colormap name or a Colormap')
    cmap = colormaps.get_cmap(time_cmap)
    smooth = _plot_real(smooth, 'smooth', positive=False)
    min_mass = _plot_real(min_mass, 'min_mass', positive=False)
    _plot_velocity_input(a, 'X_umap')
    if annotation_column not in a.obs:
        raise ValueError(f'{label} result lacks obs[{annotation_column!r}]')
    if label == 'scVelo':
        metrics = ['velocity_pseudotime', 'velocity_confidence']
        missing = [k for k in metrics if k not in a.obs]
        if missing:
            raise ValueError(f'scVelo result lacks obs fields: {missing}; compute them explicitly '
                             '(e.g. scvelo.tl.velocity_confidence / velocity_pseudotime)')
        titles = ['scVelo annotation', 'scVelo pseudotime', 'scVelo confidence']
    else:
        if 'latent_time' not in a.obs:
            raise ValueError("VeloVI result lacks obs['latent_time']")
        metrics = ['latent_time']
        titles = ['VeloVI annotation', 'VeloVI latent time']
    try:
        import scanpy  # noqa: F401
        import scvelo as scv
    except ImportError as exc:
        raise RuntimeError('scvelo and scanpy optional backends are required; see docs/DEPENDENCIES.md') from exc
    work = _plot_work_copy(a)
    if label == 'VeloVI':
        if sparse.issparse(work.layers['velocity']):
            work.layers['velocity'] = work.layers['velocity'].toarray().astype('float32')
        scv.tl.velocity_embedding(work, basis='umap')
        projected = np.asarray(work.obsm['velocity_umap'])
        if projected.shape != (work.n_obs, 2) or not np.isfinite(projected).all():
            raise ValueError('velocity projection onto X_umap is invalid; check for a degenerate layout')
    options = _velocity_style_options(point_size, point_alpha, axis_labels, legend_position, show)
    names = ('embedding', 'stream')
    custom = _velocity_titles(title, names, result=True)
    dpi = _velocity_save_target(save, dpi, names, directory=True)
    from sctidy.plotting._plotnine_compat import _panel_grid, _plot_output_options
    finish = _plot_output_options(custom or None, axis_labels, legend_position, None, show, save, dpi,
                                  add_title=True, panels=names)
    style = _velocity_color_options(work, annotation_column)
    panels = []
    for column, heading in zip([annotation_column, *metrics], titles):
        extra = style if column == annotation_column else {'color_map': cmap}
        ax = _velocity_draw(work, column, 'umap', 'umap', _VELOCITY_RESULT_FIGSIZE, smooth, min_mass,
                            {**options, **extra}, title=heading)
        panels.append(_velocity_ggplot(ax, work, column, _VELOCITY_RESULT_FIGSIZE, None))
    ax = _velocity_draw(work, annotation_column, 'stream', 'umap', _VELOCITY_FIGSIZE, smooth, min_mass,
                        {**options, **style})
    stream = _velocity_ggplot(ax, work, annotation_column, _VELOCITY_FIGSIZE, None)
    return finish({'embedding': _panel_grid(panels, ncol=len(panels)), 'stream': stream})




def _batch_write_h5ad(adata, destination):
    import os
    import tempfile
    fd, tmp = tempfile.mkstemp(suffix='.h5ad', dir=destination.parent)
    os.close(fd)
    try:
        adata.write_h5ad(tmp)
        os.link(tmp, destination)  # atomic no-overwrite publication
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


@sctidy_io
@single_threaded
def run_velocity_batch(datasets, *, method='scvelo', annotation_column=None, n_jobs=1,
                       random_seed=42, min_shared_counts=20, n_top_genes=2000, n_pcs=30,
                       n_neighbors=30, dynamical=False, counts_source='layer:counts',
                       add_metrics=True, overwrite=False, output_h5ad=None):
    """Run ``run_velocity`` sequentially on explicit datasets; return {dataset_id: result}.

    ``datasets`` is a nonempty dict of dataset_id -> AnnData/sctidy_object that
    already carry spliced/unspliced layers; results keep its order and input
    container types. Every dataset (and the optional ``annotation_column``,
    which must be nonmissing and nonblank in each one) is validated before any
    model runs. No parallelism across datasets; ``n_jobs``: only 1 is supported
    in this release; it is forwarded to each run_velocity call unchanged.
    Nothing is written unless ``output_h5ad`` maps dataset IDs to new ``.h5ad`` paths; existing files are never replaced
    (``overwrite`` only forwards run_velocity's field-overwrite switch). On
    failure the original exception is re-raised with the dataset ID noted;
    files already written for earlier datasets remain.

    Parameters
    ----------
    datasets : required
        Nonempty dict of nonblank dataset ID -> distinct AnnData/``sctidy_object``, each with
        ``spliced``/``unspliced`` layers.
    method : default 'scvelo'
        Forwarded to ``run_velocity``.
    annotation_column : default None
        Optional ``obs`` column that must exist with no missing or blank labels in every dataset
        (validation only).
    n_jobs : default 1
        Only ``1`` is supported; forwarded to ``run_velocity``.
    random_seed : default 42
        Forwarded to ``run_velocity``.
    min_shared_counts : default 20
        Forwarded to ``run_velocity``.
    n_top_genes : default 2000
        Forwarded to ``run_velocity``.
    n_pcs : default 30
        Forwarded to ``run_velocity``.
    n_neighbors : default 30
        Forwarded to ``run_velocity``.
    dynamical : default False
        Forwarded to ``run_velocity`` (only ``False`` supported).
    counts_source : default 'layer:counts'
        Forwarded to ``run_velocity``.
    add_metrics : default True
        Forwarded to ``run_velocity``: compute ``velocity_confidence`` and ``velocity_pseudotime``
        in each result.
    overwrite : default False
        Forwarded to ``run_velocity`` (field overwrite); existing files are never replaced.
    output_h5ad : default None
        Optional dict of dataset ID -> new ``.h5ad`` path (existing directory, file must not exist,
        distinct paths); results are written atomically. ``None`` writes nothing.

    Returns
    -------
    dict of dataset ID -> result (AnnData or ``sctidy_object``, matching each input), in input
    order.

    Examples
    --------
    >>> from sctidy.trajectory.velocity_analysis import run_velocity_batch
    >>> velocity_results = run_velocity_batch({'donor1': adata_donor1, 'donor2': adata_donor2}, annotation_column='celltype')
    """
    from pathlib import Path
    from sctidy.core.tidy_object import sctidy_object
    if not isinstance(datasets, dict) or not datasets:
        raise TypeError('datasets must be a nonempty dict of dataset_id -> AnnData/sctidy_object')
    for key, value in datasets.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError('dataset IDs must be nonblank strings')
        if not isinstance(value, (ad.AnnData, sctidy_object)):
            raise TypeError(f'dataset {key!r} must be AnnData or sctidy_object')
    if len({id(v.adata if isinstance(v, sctidy_object) else v) for v in datasets.values()}) != len(datasets):
        raise ValueError('datasets must be distinct objects')
    n_jobs = require_single_thread(n_jobs, 'n_jobs')
    if annotation_column is not None and (not isinstance(annotation_column, str)
                                          or not annotation_column.strip()):
        raise ValueError('annotation_column must be None or a nonblank obs column name')
    destinations = {}
    if output_h5ad is not None:
        if not isinstance(output_h5ad, dict) or not output_h5ad:
            raise TypeError('output_h5ad must be None or a nonempty dict of dataset_id -> path')
        unknown = [k for k in output_h5ad if k not in datasets]
        if unknown:
            raise ValueError(f'output_h5ad has unknown dataset IDs: {unknown}')
        for key, path in output_h5ad.items():
            if not isinstance(path, (str, Path)):
                raise TypeError('output_h5ad paths must be str or pathlib.Path')
            dest = Path(path).expanduser().resolve()
            if dest.suffix != '.h5ad':
                raise ValueError('output_h5ad paths must end with .h5ad')
            if not dest.parent.is_dir():
                raise FileNotFoundError(f'output directory does not exist: {dest.parent}')
            if dest.exists():
                raise FileExistsError(f'output exists and is never replaced: {dest}')
            destinations[key] = dest
        if len(set(destinations.values())) != len(destinations):
            raise ValueError('output_h5ad paths must be distinct')
    for key, value in datasets.items():
        a = _model_input(value, overwrite, False)
        if not {'spliced', 'unspliced'}.issubset(a.layers):
            raise ValueError(f'dataset {key!r} lacks spliced/unspliced layers')
        if annotation_column is not None:
            if annotation_column not in a.obs:
                raise ValueError(f'dataset {key!r} lacks obs[{annotation_column!r}]')
            labels = a.obs[annotation_column]
            if labels.isna().any() or labels.astype(str).str.strip().eq('').any():
                raise ValueError(f'dataset {key!r}: obs[{annotation_column!r}] has missing or blank labels')
    results = {}
    for key, value in datasets.items():
        try:
            result = run_velocity(value, method=method, n_jobs=n_jobs, random_seed=random_seed,
                                  min_shared_counts=min_shared_counts, n_top_genes=n_top_genes,
                                  n_pcs=n_pcs, n_neighbors=n_neighbors, dynamical=dynamical,
                                  counts_source=counts_source, add_metrics=add_metrics,
                                  overwrite=overwrite, inplace=False)
            source = value.adata if isinstance(value, sctidy_object) else value
            out = result.adata if isinstance(result, sctidy_object) else result
            if not out.obs_names.equals(source.obs_names):
                raise ValueError('result cells differ from the input dataset')
            if key in destinations:
                _batch_write_h5ad(out, destinations[key])
        except Exception as exc:
            exc.add_note(f'run_velocity_batch stopped at dataset {key!r}; no results were returned')
            raise
        results[key] = result
    return results
