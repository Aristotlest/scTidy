"""Seurat 6.0.1 ``SCTransform(vst.flavor = "v2")`` facade over the native SCT v2 estimator.

Native Python reproduction of ``SCTransform.StdAssay`` / ``SCTransform.default``
(Seurat 6.0.1, sctransform 0.4.3, glmGamPoi 1.26.0 as reference) for one
counts layer. The scientific model fit reuses the accepted native v2 estimator
(``sctidy._kernels.sct_glmgampoi_pipeline._fit_library_v2``); this module adds

* R-stream step-1 selection (``set.seed(seed.use)``, ``sample()``) via
  ``sctidy._kernels.sct_sampling._select_r``;
* the Seurat C++ output stage (``SCTResidualStatsAndCorrected`` and
  ``SCTPearsonResidualMatrix``) computed in gene chunks bounded by
  ``max_dense_bytes``; chunking never changes numbers (per-gene sums run
  sequentially over cells, as in single-threaded Seurat);
* Seurat's residual-variance ranking (stable decreasing sort) for variable
  features and the ``scale.data`` of those features only.

No R runtime, no automatic saving. See docs/SPATIAL_SCT.md ("Seurat SCTransform facade").
"""
import math
import numbers

import numpy as np
from scipy import sparse

from sctidy.core._threads import single_threaded
from sctidy._utils.checks import (
    _bool_flag as _flag,
    _integral_at_least as _int,
)

__all__ = ['run_sctransform']

SEURAT_VERSION = '6.0.1'
SCTRANSFORM_VERSION = '0.4.3'
GLMGAMPOI_VERSION = '1.26.0'
_LN10 = math.log(10)
# Dense float64 arrays alive per gene chunk in the output stage (y, mu, variance,
# residual, clipped/corrected temporaries); used only to size chunks.
_CHUNK_ARRAYS = 8
_VAR_SUFFIXES = ('modeled', 'step1', 'detection_rate', 'gmean', 'amean', 'variance',
                 'residual_mean', 'residual_variance', 'theta', 'intercept', 'log_umi',
                 'variable', 'variable_rank')


def _r_median(values):
    """R ``median``: middle element or the correctly rounded midpoint (long double mean)."""
    from fractions import Fraction
    s = np.sort(np.asarray(values, dtype=float))
    n = len(s)
    if n % 2:
        return float(s[n//2])
    return float((Fraction(float(s[n//2-1]))+Fraction(float(s[n//2])))/2)


def _libm(values, fn):
    from sctidy._kernels.sct_sampling import _r_unique_map
    return _r_unique_map(np.asarray(values, dtype=float), fn)


def _model_arrays(intercept, slope, log_umi):
    """exp(intercept) and the cell factor exp(first_slope * log_umi) when every slope
    is within 1e-12 of the first (Seurat C++ common-slope path); else None."""
    exp_intercept = _libm(intercept, math.exp)
    first = float(slope[0]) if len(slope) else 0.
    common = bool(np.all(np.abs(slope-first) <= 1e-12))
    cell_factor = _libm(first*log_umi, math.exp) if common else None
    return exp_intercept, first, cell_factor


def _block_residuals(y, exp_intercept, slope, log_umi, cell_factor, theta, min_var):
    """Seurat C++ Pearson residual for a dense cells x genes block (unclipped)."""
    if cell_factor is not None:
        mu = cell_factor[:, None]*exp_intercept[None, :]
    else:
        mu = exp_intercept[None, :]*_libm(log_umi[:, None]*slope[None, :], math.exp)
    variance = mu.copy()
    finite = np.isfinite(theta)
    if finite.any():
        m = mu[:, finite]
        variance[:, finite] = m+(m*m/theta[finite])
    variance[variance < min_var] = min_var
    return (y-mu)/np.sqrt(variance)


def _sequential_sums(block):
    """Per-column sums of a cells x genes block, accumulated cell by cell."""
    total = np.zeros(block.shape[1])
    squares = np.zeros(block.shape[1])
    for row in block:
        total += row
        squares += row*row
    return total, squares


def _output_stage(counts, theta, intercept, slope, log_umi, target_log_umi, min_var, stat_clip,
                  compute_corrected, chunk):
    """SCTResidualStatsAndCorrected over model genes (columns of a cells x genes CSC)."""
    n, g = counts.shape
    exp_intercept, first, cell_factor = _model_arrays(intercept, slope, log_umi)
    if cell_factor is not None:
        target_mu = exp_intercept*math.exp(first*target_log_umi)
    else:
        target_mu = exp_intercept*_libm(slope*target_log_umi, math.exp)
    target_var = target_mu.copy()
    finite = np.isfinite(theta)
    target_var[finite] = target_mu[finite]+(target_mu[finite]*target_mu[finite]/theta[finite])
    target_sd = np.sqrt(target_var)
    mean = np.empty(g); variance = np.empty(g)
    pieces = []
    for start in range(0, g, chunk):
        stop = min(g, start+chunk)
        y = counts[:, start:stop].toarray()
        residual = _block_residuals(y, exp_intercept[start:stop], slope[start:stop], log_umi,
                                    cell_factor, theta[start:stop], min_var)
        clipped = np.clip(residual, stat_clip[0], stat_clip[1])
        total, squares = _sequential_sums(clipped)
        mean[start:stop] = total/float(n)
        variance[start:stop] = (squares-total*total/float(n))/float(n-1)
        if compute_corrected:
            corrected = np.rint(target_mu[start:stop][None, :]+residual*target_sd[start:stop][None, :])
            corrected[corrected < 0] = 0.
            if not np.isfinite(corrected).all():
                raise ValueError('nonfinite corrected counts')
            pieces.append(sparse.csc_matrix(corrected))
    corrected = sparse.hstack(pieces, format='csc') if compute_corrected else None
    return mean, variance, corrected


def _scale_stage(counts, theta, intercept, slope, log_umi, min_var, clip, do_center, chunk, out):
    """SCTPearsonResidualMatrix for the selected genes (columns of a cells x k CSC).

    The common-slope reference is the first selected gene, as in the C++ kernel."""
    n, k = counts.shape
    exp_intercept, _, cell_factor = _model_arrays(intercept, slope, log_umi)
    inv = 1.0/float(n)
    for start in range(0, k, chunk):
        stop = min(k, start+chunk)
        y = counts[:, start:stop].toarray()
        block = np.clip(_block_residuals(y, exp_intercept[start:stop], slope[start:stop], log_umi,
                                         cell_factor, theta[start:stop], min_var), clip[0], clip[1])
        if do_center:
            total, _ = _sequential_sums(block)
            block -= (total*inv)[None, :]
        out[:, start:stop] = block
    return out


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    return value


def _variable_features(rv, n, threshold):
    """Seurat ``sort(feature.variance, decreasing = TRUE)``: stable, NA dropped."""
    ok = np.flatnonzero(np.isfinite(rv))
    order = ok[np.argsort(-rv[ok], kind='stable')]
    if n is None:
        return order[rv[order] >= threshold]
    return order[:min(n, len(order))]


@single_threaded
def run_sctransform(data, *, source=None, library_column=None, n_cells=5000, n_genes=2000, min_cells=5,
                    variable_features_n=3000, variable_features_rv_th=1.3, clip_range=None,
                    do_correct_umi=True, do_center=True, do_scale=False, vars_to_regress=None,
                    conserve_memory=False, residual_features=None, return_only_var_genes=True,
                    random_seed=1448145, key_added='sct', max_dense_bytes=4294967296,
                    chunk_size=None, inplace=False, overwrite=False):
    """Seurat 6.0.1 ``SCTransform(object, assay, vst.flavor = "v2")`` for one counts layer.

    Defaults are Seurat's: ``n_cells=5000`` (vst ``n_cells = min(ncells, ncol)``),
    vst ``n_genes=2000`` and ``min_cells=5``, ``variable_features_n=3000``
    (``None`` selects residual variance >= ``variable_features_rv_th``),
    ``clip_range=None`` (scale.data clip ``±sqrt(ncol/30)``; statistics use
    ``±sqrt(ncol)``), ``do_correct_umi=True``, ``do_center=True``,
    ``do_scale=False``, ``return_only_var_genes=True``, ``random_seed=1448145``.
    Cell and gene step-1 samples follow R's ``set.seed(random_seed)`` stream; the
    density-weighted gene draw is certified against FFT rounding (recorded).
    ``do_scale=True``, ``vars_to_regress``, ``conserve_memory=True`` and
    ``residual_features`` are not reproduced and raise. ``library_column``, if
    given, must hold exactly one library (multi-layer SCTransform is not ported).

    Writes ``layers['<key>_counts']`` (corrected counts, sparse; unmodeled genes
    zero), ``layers['<key>_data']`` (log1p of those counts, sparse),
    ``obsm['<key>_scale_data']`` (cells x scale features, dense) with the feature
    names in the record, ``var`` columns ``<key>_*`` and a JSON-safe record in
    ``uns['sctidy']['sctransform'][key]``. ``max_dense_bytes`` bounds dense
    allocations (the scale.data output plus one gene chunk); ``chunk_size``
    (genes per chunk) is an execution parameter that never changes numbers.
    Returns one detached copy unless ``inplace=True``; never saves.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` with at least 3 cells. The return type matches the input.
    source : default None
        Counts source (``'X'``, ``'raw'`` or ``'layer:<key>'``) whose feature axis exactly matches
        main ``var``; cannot be an output layer of the same key. ``None`` picks the source
        registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``,
        else the only counts source (the object default from ``set_default_source`` chooses among
        several); it raises when there is none.
    library_column : default None
        Optional complete obs column; it must contain exactly one library (multi-layer SCTransform
        is not ported).
    n_cells : default 5000
        Integer >= 1: number of cells sampled for step-1 model fitting (``min(n_cells, number of
        cells)``).
    n_genes : default 2000
        Integer >= 1: number of genes sampled for step-1 fitting, or ``None`` for no gene
        subsampling.
    min_cells : default 5
        Integer >= 1: genes detected in fewer cells are not modelled (NaN attributes, zero
        corrected counts).
    variable_features_n : default 3000
        Integer >= 1: number of variable features by residual variance, or ``None`` to select by
        ``variable_features_rv_th``.
    variable_features_rv_th : default 1.3
        Finite residual-variance threshold used when ``variable_features_n=None``.
    clip_range : default None
        Two real bounds for clipping the scale.data residuals; ``None`` uses ``+/- sqrt(n_cells /
        30)`` (statistics always use ``+/- sqrt(n_cells)``).
    do_correct_umi : default True
        Bool. ``True`` writes corrected counts; ``False`` stores the input counts in
        ``<key>_counts`` (only with ``return_only_var_genes=True``).
    do_center : default True
        Must be ``True``; ``False`` is not reproduced and raises.
    do_scale : default False
        Must be ``False``; ``True`` is not reproduced and raises.
    vars_to_regress : default None
        Must be ``None``; regression is not reproduced.
    conserve_memory : default False
        Must be ``False``; memory is bounded instead by ``max_dense_bytes`` and chunking.
    residual_features : default None
        Must be ``None``; not reproduced.
    return_only_var_genes : default True
        Bool. ``True`` stores scale.data for the variable features only; ``False`` for all modelled
        genes.
    random_seed : default 1448145
        Integer in [0, 2**31): R ``set.seed`` value for step-1 cell and gene sampling.
    key_added : default 'sct'
        Nonblank prefix without whitespace or ``/`` for the output names.
    max_dense_bytes : default 4294967296
        Positive integer limit on dense allocations (scale.data output plus one gene chunk);
        exceeding it raises.
    chunk_size : default None
        Positive integer number of genes per output chunk, or ``None`` to derive it from
        ``max_dense_bytes``. Results do not depend on it.
    inplace : default False
        Bool. ``True`` writes into the input and returns it.
    overwrite : default False
        Bool. Required if any output layer, obsm entry, var column or record for ``key_added``
        exists.

    Returns
    -------
    Same type as ``data`` with the SCT layers, ``obsm['<key>_scale_data']``, ``var`` columns and
    record.

    Examples
    --------
    >>> from sctidy.pp.sctransform import run_sctransform
    >>> adata = run_sctransform(adata, source='layer:counts', variable_features_n=3000)
    """
    from sctidy.core._adata_utils import _native_adata as _native
    from sctidy.core._adata_utils import _copy_uns
    from sctidy._utils.checks import _mapping
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.core._adata_utils import _counts
    from sctidy.core._adata_utils import _target
    from sctidy.core.single_cell import _writable
    from sctidy._kernels.sct_sampling import _select_r, _r_unique_map
    from sctidy._kernels.sct_glmgampoi_pipeline import _fit_library_v2

    wrapped = isinstance(data, sctidy_object)
    adata = _native(data)
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(adata, source, COUNTS)
    inplace = _flag(inplace, 'inplace'); overwrite = _flag(overwrite, 'overwrite')
    _writable(adata, not inplace)
    do_correct_umi = _flag(do_correct_umi, 'do_correct_umi')
    do_center = _flag(do_center, 'do_center')
    return_only_var_genes = _flag(return_only_var_genes, 'return_only_var_genes')
    if not do_center:
        raise ValueError('do_center=False leaves Seurat\'s deferred-residual path (ScaleData over residuals); '
                         'it is not reproduced')
    if not do_correct_umi and not return_only_var_genes:
        raise ValueError('do_correct_umi=False with return_only_var_genes=False asks Seurat for residuals of '
                         'unmodeled genes; not reproduced')
    if _flag(do_scale, 'do_scale'):
        raise ValueError('do_scale=True (ScaleData over residuals) is not reproduced; use do_scale=False')
    if _flag(conserve_memory, 'conserve_memory'):
        raise ValueError('conserve_memory=True is not reproduced; the default path is already chunked '
                         '(bounded by max_dense_bytes)')
    if vars_to_regress is not None:
        raise ValueError('vars_to_regress is not reproduced (Seurat ScaleData regression); use None')
    if residual_features is not None:
        raise ValueError('residual_features is not reproduced; use None')
    n_cells = _int(n_cells, 'n_cells')
    n_genes = None if n_genes is None else _int(n_genes, 'n_genes')
    min_cells = _int(min_cells, 'min_cells')
    vf_n = None if variable_features_n is None else _int(variable_features_n, 'variable_features_n')
    if (isinstance(variable_features_rv_th, (bool, np.bool_))
            or not isinstance(variable_features_rv_th, numbers.Real)
            or not np.isfinite(variable_features_rv_th)):
        raise ValueError('variable_features_rv_th must be a finite real number')
    random_seed = _int(random_seed, 'random_seed', low=0)
    if random_seed >= 2**31:
        raise ValueError('random_seed must be an R integer (< 2^31)')
    max_dense_bytes = _int(max_dense_bytes, 'max_dense_bytes')
    if chunk_size is not None:
        chunk_size = _int(chunk_size, 'chunk_size')
    if not isinstance(key_added, str) or not key_added.strip() or any(c.isspace() for c in key_added) or '/' in key_added:
        raise ValueError('key_added must be a nonblank key without whitespace or slash')
    key = key_added

    if library_column is not None:
        if not isinstance(library_column, str) or library_column not in adata.obs:
            raise ValueError('library_column must name an obs column or be None')
        labels = adata.obs[library_column]
        if labels.isna().any():
            raise ValueError('library_column must be complete')
        if labels.nunique() != 1:
            raise ValueError('multiple libraries: Seurat 6.0.1 multi-layer SCTransform (per-layer models, '
                             'table()/median-rank VariableFeatures with locale-dependent tie order) is not '
                             'reproduced; run one library at a time')

    counts, var = _counts(adata, source)
    counts.sum_duplicates(); counts.eliminate_zeros()
    if not var.index.equals(adata.var_names):
        raise ValueError('source feature axis must exactly match main var_names')
    n, p = counts.shape
    if n < 3 or p == 0:
        raise ValueError('SCTransform needs at least 3 cells and one gene')
    depth = np.asarray(counts.sum(axis=1)).ravel()
    if (depth <= 0).any():
        raise ValueError('zero-total cells give log10(0) = -Inf in Seurat; filter them explicitly')

    clip = (-math.sqrt(n/30), math.sqrt(n/30)) if clip_range is None else clip_range
    if (not isinstance(clip, (list, tuple, np.ndarray)) or np.shape(clip) != (2,)
            or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real) for v in clip)
            or np.isnan(np.asarray(clip, dtype=float)).any()):
        raise ValueError('clip_range must be None or two real bounds')
    clip = (float(min(clip)), float(max(clip)))
    stat_clip = (-math.sqrt(n), math.sqrt(n))

    # Output collisions before any fitting.
    names = dict(counts=f'{key}_counts', data=f'{key}_data', scale=f'{key}_scale_data')
    root = _mapping(adata.uns.get('sctidy', {}), "uns['sctidy']")
    records = _mapping(root.get('sctransform', {}), "uns['sctidy']['sctransform']")
    var_columns = [f'{key}_{s}' for s in _VAR_SUFFIXES]
    existing = ([names['counts']] if names['counts'] in adata.layers else []) + \
               ([names['data']] if names['data'] in adata.layers else []) + \
               ([names['scale']] if names['scale'] in adata.obsm else []) + \
               [c for c in var_columns if c in adata.var] + ([key] if key in records else [])
    if existing and not overwrite:
        raise ValueError(f'outputs already exist ({", ".join(existing)}); use overwrite=True')
    if source == f'layer:{names["counts"]}' or source == f'layer:{names["data"]}':
        raise ValueError('source cannot be an output layer of the same key')

    # Step 1 selection on R's stream (Seurat passes n_cells = min(ncells, ncol)).
    sel = _select_r(counts, min_cells, min(n_cells, n), n_genes, random_seed)
    certificate = sel['certificate']
    if not certificate['certified']:
        import warnings
        warnings.warn('R-stream gene draw could not be certified against density rounding '
                      f"(min margin {certificate['min_margin']:.3g}, near-tie draws "
                      f"{certificate['near_tie_draws']}); the sampled set may differ from R",
                      RuntimeWarning)

    _, _, pars, diag = _fit_library_v2(counts, min_cells, selection=sel,
                                       theta_regularization='od_factor', bw_adjust=3,
                                       do_regularize=True, exclude_poisson=True,
                                       compute_outputs=False, gmean_eps=1, use_geometric_mean=True,
                                       fix_intercept=False, fix_slope=False,
                                       use_geometric_mean_offset=False,
                                       gene_stats=dict(mean=sel['arithmetic_mean'],
                                                       variance=sel['variance']))
    model = np.flatnonzero(sel['eligible'])
    theta = pars[model, 0].astype(float)
    intercept = pars[model, 1].astype(float)
    slope = pars[model, 2].astype(float)
    if not (np.isfinite(intercept).all() and np.isfinite(slope).all() and np.all((theta > 0) & ~np.isnan(theta))):
        raise ValueError('invalid regularized SCT parameters; no fallback')

    log_umi = _r_unique_map(depth.astype(float), math.log10)
    target_log_umi = _r_median(log_umi)
    model_counts = counts[:, model].tocsc()
    nonzero = model_counts.data[model_counts.data > 0]
    half = _r_median(nonzero)/5                    # R (median(umi@x)/5)^2 == x*x
    min_var = half*half

    k_max = len(model) if not return_only_var_genes else min(len(model), vf_n if vf_n is not None else len(model))
    scale_bytes = 8*n*k_max
    room = max_dense_bytes-scale_bytes
    per_gene = 8*_CHUNK_ARRAYS*n
    chunk = chunk_size if chunk_size is not None else (room//per_gene if room > 0 else 0)
    chunk = min(chunk, max(1, len(model)))
    if chunk < 1 or scale_bytes+per_gene*chunk > max_dense_bytes:
        raise ValueError(f'max_dense_bytes exceeded: scale.data needs {scale_bytes} bytes plus '
                         f'{per_gene} bytes per gene chunk column')

    rmean, rvar, corrected = _output_stage(model_counts, theta, intercept, slope, log_umi, target_log_umi,
                                           min_var, stat_clip, do_correct_umi, chunk)
    order = _variable_features(rvar, vf_n, float(variable_features_rv_th))
    variable_positions = model[order]
    if return_only_var_genes:
        scale_local = np.sort(order)                 # intersect(rownames(counts), VariableFeatures)
    else:
        scale_local = np.arange(len(model))
    scale = np.empty((n, len(scale_local)))
    _scale_stage(model_counts[:, scale_local], theta[scale_local], intercept[scale_local],
                 slope[scale_local], log_umi,
                 min_var, clip, do_center, chunk, scale)

    # Layers: corrected counts on the full gene axis (unmodeled genes zero) or the input counts.
    if do_correct_umi:
        indptr = np.zeros(p+1, dtype=np.int64)
        indptr[model+1] = np.diff(corrected.indptr)
        corrected_full = sparse.csc_matrix((corrected.data, corrected.indices, np.cumsum(indptr)),
                                           shape=(n, p)).tocsr()
    else:
        corrected_full = sparse.csr_matrix(counts, dtype=float)
    corrected_full.sort_indices()
    logged = corrected_full.copy()
    logged.data = _r_unique_map(logged.data, math.log1p)

    gene_names = adata.var_names.to_numpy(dtype=str)
    columns = {}
    def column(values, dtype=float, fill=np.nan):
        out = np.full(p, fill, dtype=dtype)
        out[model] = values
        return out
    step1 = np.zeros(p, dtype=bool); step1[sel['genes']] = True
    variable = np.zeros(p, dtype=bool); variable[variable_positions] = True
    rank = np.zeros(p, dtype=np.int64); rank[variable_positions] = np.arange(1, len(variable_positions)+1)
    columns.update({
        'modeled': column(True, bool, False), 'step1': step1,
        'detection_rate': column(sel['detected'][model]/float(n)),
        'gmean': column(_r_unique_map(_r_unique_map(sel['gene_mean'][model], math.log10),
                                      lambda v: 10.0**v)), 'amean': column(sel['arithmetic_mean'][model]),
        'variance': column(sel['variance'][model]), 'residual_mean': column(rmean),
        'residual_variance': column(rvar), 'theta': column(theta), 'intercept': column(intercept),
        'log_umi': column(slope), 'variable': variable, 'variable_rank': rank})

    cell_names = adata.obs_names.to_numpy(dtype=str)
    record = dict(
        record_version='1.0', function='run_sctransform',
        target=f'Seurat {SEURAT_VERSION} SCTransform(vst.flavor = "v2"), single counts layer',
        seurat_version=SEURAT_VERSION, sctransform_version=SCTRANSFORM_VERSION,
        glmgampoi_reference_version=GLMGAMPOI_VERSION, source=source,
        library_column='' if library_column is None else library_column,
        parameters=dict(ncells=n_cells, n_cells=int(min(n_cells, n)),
                        n_genes=n_genes, min_cells=min_cells,
                        variable_features_n=vf_n,
                        variable_features_rv_th=float(variable_features_rv_th),
                        clip_range=[clip[0], clip[1]], residual_clip_range=[stat_clip[0], stat_clip[1]],
                        do_correct_umi=do_correct_umi, do_center=do_center, do_scale=False,
                        return_only_var_genes=return_only_var_genes, seed_use=random_seed,
                        vst_flavor='v2', method='glmGamPoi_offset', exclude_poisson=True,
                        min_variance='umi_median', theta_regularization='od_factor', bw_adjust=3,
                        gmean_eps=1),
        execution=dict(max_dense_bytes=max_dense_bytes, chunk_size=int(chunk),
                       chunk_note='execution only; results are bitwise invariant to chunk size'),
        rng=dict(stream='R set.seed(seed_use): Mersenne-Twister, Inversion, Rejection',
                 cell_sampling=sel['cell_sampling'], gene_sampling=sel['gene_sampling'],
                 sampled_cells=cell_names[sel['cells']].tolist(),
                 step1_genes=gene_names[sel['genes']].tolist(),
                 certificate=_jsonable(certificate)),
        model=dict(model_str='y ~ log_umi', columns=['theta', '(Intercept)', 'log_umi'],
                   n_model_genes=int(len(model)), min_variance=float(min_var),
                   target_log_umi=float(target_log_umi),
                   estimator='native glmGamPoi_offset (exact glmGamPoi 1.26.0 glm_gp / overdispersion_mle '
                             'and R 4.6.2 nlminb port), sctransform od_factor regularization; '
                             'equal to R within the documented tolerance'),
        variable_features=gene_names[variable_positions].tolist(),
        scale_data_features=gene_names[model[scale_local]].tolist(),
        layers=dict(counts=names['counts'], data=names['data'], scale_data=names['scale']),
        unmodeled='genes detected in fewer than min_cells cells: zero corrected counts, NaN attributes '
                  '(Seurat drops them from the SCT assay)')

    record = _jsonable(record)
    target = _target(adata, not inplace)
    uns = dict(target.uns) if inplace else _copy_uns(adata.uns)
    new_root = _copy_uns(root)
    new_root.setdefault('sctransform', {})
    new_root['sctransform'] = {**_copy_uns(records), key: record}
    uns['sctidy'] = new_root
    target.layers[names['counts']] = corrected_full
    target.layers[names['data']] = logged
    target.obsm[names['scale']] = scale
    var_frame = target.var.copy() if not inplace else target.var
    for suffix, values in columns.items():
        var_frame[f'{key}_{suffix}'] = values
    if not inplace:
        target.var = var_frame
    target.uns = uns
    if inplace:
        return data
    return sctidy_object(target) if wrapped else target
