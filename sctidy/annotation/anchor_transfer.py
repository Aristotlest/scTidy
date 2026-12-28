"""Native Seurat 6.0.1 anchor transfer (exact mode): LogNormalize pcaproject/rpca/cca and
SCT pcaproject (the Azimuth mapping path).

Ported from Seurat 5.4.0; re-validated against Seurat 6.0.1 (R 4.6.2), whose code on this
exact-mode path is unchanged (see docs/ANCHOR_TRANSFER.md, "Seurat 6.0.1 alignment").
The SCT branch ports FindTransferAnchors(normalization.method = "SCT") with the query
normalized by the reference SCT model (FetchResiduals_reference) and projected onto the
reference PCA, as Azimuth 0.5.1 RunAzimuth calls it (docs/ANCHOR_TRANSFER.md, "SCT").

Source-derived semantics; see licenses/seurat/NOTICE.md. No R runtime bridge.
Inputs are explicitly pre-LogNormalized expression, NOT counts or embeddings.
"""
import math
from collections.abc import Mapping

import numpy as np
import pandas as pd
import warnings
from scipy import sparse
from sctidy._utils._neighbors import _knn as _neighbors, _knn_workspace

from sctidy.core import _registry
from sctidy.core._adata_utils import _native_adata as _native
from sctidy.annotation.label_prediction import _labels
from sctidy.core._adata_utils import _source_axis as _source, _dense
from sctidy._utils.checks import _positive_int as _integer
from sctidy.core.single_cell import _ids
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.integration.seurat_integration import _top_dim_features

__all__ = ['find_transfer_anchors', 'transfer_anchor_labels', 'run_seurat_label_transfer',
           'mapping_score', 'map_query']
_REDUCTIONS = ('pcaproject', 'rpca', 'cca')
_METHODS = {r: f'seurat_6.0.1_log_normalize_{r}_exact_v1' for r in _REDUCTIONS}
_METHOD = _METHODS['pcaproject']
_SCT_METHOD = 'seurat_6.0.1_sct_pcaproject_exact_v1'
_ALL_METHODS = frozenset(_METHODS.values()) | {_SCT_METHOD}
# FetchResiduals_reference: min.variance 'umi_median' is evaluated with nz_median = 1.
_SCT_QUERY_MIN_VARIANCE = (1 / 5) ** 2
_SCT_PARAMS = ('theta', 'intercept', 'log_umi', 'residual_mean')


def _scale_stats(z, which):
    mean, sd = z.mean(axis=0), z.std(axis=0, ddof=1)
    if np.any(sd == 0) or not np.isfinite(sd).all():
        raise ValueError(f'zero-variance/nonfinite features in {which}; explicitly remove these features')
    return mean, sd


def _scale(z, mean, sd):
    # Seurat ScaleData(do.scale=TRUE): upper-only clip at scale.max=10.
    return np.minimum((z - mean) / sd, 10.)


def _pca(scaled, d, which):
    # RunPCA(approx=FALSE) -> prcomp, which centers ScaleData output again;
    # projections of other data do NOT subtract this second center.
    center = scaled.mean(axis=0)
    u, singular, vt = np.linalg.svd(scaled - center, full_matrices=False)
    if singular[d-1] <= np.finfo(float).eps * max(scaled.shape) * singular[0]:
        raise ValueError(f'requested PCA dimensions exceed numerical rank ({which})')
    return u[:, :d] * singular[:d], vt[:d].T, center


def _column_sd_unit(ref_part, query_part):
    # ReciprocalProject l2.norm: divide columns by sd over ALL cells, then L2Dim rows.
    stacked = np.vstack([ref_part, query_part])
    stacked = _unit(stacked / stacked.std(axis=0, ddof=1))
    return stacked[:len(ref_part)], stacked[len(ref_part):]


def _unit(x):
    norm = np.linalg.norm(x, axis=1)
    if np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError('zero/nonfinite embedding norm')
    return x / norm[:, None]


def _sct_reference(a, key):
    """Validated run_sctransform record, its scale.data and model columns of the reference."""
    if not isinstance(key, str) or not key:
        raise ValueError('sct_key must be a non-empty string')
    records = _registry.section(a, _registry.SCTRANSFORM)
    record = records.get(key) if isinstance(records, Mapping) else None
    if not isinstance(record, Mapping) or record.get('function') != 'run_sctransform':
        raise ValueError(f"reference has no run_sctransform record {key!r} in uns['sctidy']['sctransform']; "
                         'run run_sctransform on the reference first')
    params = record['parameters']
    if (str(params.get('vst_flavor')) != 'v2' or not bool(params.get('do_center'))
            or bool(params.get('do_scale')) or str(params.get('min_variance')) != 'umi_median'):
        raise ValueError('reference SCT record must be vst.flavor v2 with do_center=True, do_scale=False '
                         "and min_variance='umi_median'")
    clip = [float(v) for v in np.asarray(params['clip_range'], dtype=float).ravel()]
    if len(clip) != 2 or not np.isfinite(clip).all():
        raise ValueError('reference SCT record has an invalid clip_range')
    scale_name = f'{key}_scale_data'
    scale_features = [str(g) for g in np.asarray(record['scale_data_features']).ravel()]
    if scale_name not in a.obsm:
        raise ValueError(f"reference obsm[{scale_name!r}] (SCT scale.data) is missing")
    scale = np.asarray(a.obsm[scale_name])
    if scale.shape != (a.n_obs, len(scale_features)):
        raise ValueError(f'reference obsm[{scale_name!r}] does not match its SCT record')
    columns = [f'{key}_{name}' for name in _SCT_PARAMS]
    missing = [c for c in columns if c not in a.var]
    if missing:
        raise ValueError(f'reference var lacks SCT model columns: {", ".join(missing)}')
    variable = [str(g) for g in np.asarray(record['variable_features']).ravel()]
    return dict(scale=scale, scale_features=scale_features, variable_features=variable,
                clip=(min(clip), max(clip)), columns=columns)


def _sct_query_residuals(counts, log_umi, theta, intercept, slope, residual_mean, clip):
    """FetchResiduals_reference for a dense cells x genes count block (sctransform 0.4.3)."""
    # get_residuals: mu = exp(model_pars[, -1] %*% t(cbind(1, log_umi)))
    mu = np.exp(intercept[None, :] + slope[None, :] * log_umi[:, None])
    with np.errstate(divide='ignore', invalid='ignore'):
        variance = mu + mu ** 2 / theta[None, :]          # theta = Inf -> Poisson variance
    variance[variance < _SCT_QUERY_MIN_VARIANCE] = _SCT_QUERY_MIN_VARIANCE
    residual = (counts - mu) / np.sqrt(variance)
    # res_clip_range default +/- sqrt(ncol(umi)): the QUERY cell count.
    bound = math.sqrt(counts.shape[0])
    residual = np.clip(residual, -bound, bound)
    residual -= residual_mean[None, :]                     # reference residual_mean
    return np.clip(residual, clip[0], clip[1])             # reference sct.clip.range (MinMax)


@sctidy_io
@single_threaded
def find_transfer_anchors(reference, query, *, features=None, reference_source=None,
                          query_source=None, normalization_method='LogNormalize',
                          reduction='pcaproject',
                          n_pcs=30, k_anchor=5, k_score=30, k_filter=None,
                          l2_norm=True, nn_method='exact', approx_pca=False,
                          sct_key='sct', max_dense_bytes=268435456):
    """Return one named dict of anchors, embeddings and necessary provenance.

    Supported declared exact mode: full PCA (Seurat approx.pca=FALSE), exact
    Euclidean neighbors (RANN eps=0 oracle), scale=TRUE, all PCs 1..npcs,
    default disabled filter (Seurat k.filter=NA). features=None selects existing
    reference var['highly_variable'] in var order, intersected with both sources.
    Sources must already contain LogNormalize data using the same units.
    Neither expression nor labels are retained in the result or mutated.

    reduction follows Seurat 6.0.1 FindTransferAnchors:
    - 'pcaproject': query scaled with reference statistics, projected onto reference PCs.
    - 'rpca': each dataset is scaled and PCA'd on its own, then projected reciprocally
      (ReciprocalProject); with l2_norm, columns are sd-scaled before row L2.
    - 'cca': each dataset is scaled on its own; CCA is the exact SVD of the
      cell-standardized cross product (R uses irlba with seed 42). Columns are signed
      so the first input reference cell is nonnegative, as in RunCCA.
    n_pcs is both the number of components and dims (1..npcs). Seurat has no 'jpca'.
    ``weight_embeddings`` holds the query embeddings TransferData may weight on:
    pcaproject -> pcaproject; rpca -> pcaproject, rpca_ref (Seurat rpca.ref); cca -> cca.

    normalization_method='SCT' (reduction='pcaproject' only) is the Azimuth mapping path:
    the reference must carry a ``run_sctransform`` result (``sct_key``); its scale.data
    is PCA'd and the query's raw counts are turned into Pearson residuals with the
    reference SCT model (Seurat FetchResiduals_reference: query min variance 0.04,
    clip at +/-sqrt(query cells), minus the reference residual mean, clip at the
    reference clip range), then projected onto the reference PCs without rescaling.
    Seurat forces k.filter=NA here, so k_filter must stay None.

    Parameters
    ----------
    reference : required
        Reference AnnData or ``sctidy_object`` (in memory).
    query : required
        Query AnnData or ``sctidy_object`` (in memory).
    features : default None
        Ordered unique feature IDs present in both sources; ``None`` uses reference
        ``var['highly_variable']`` (bool, no NA) intersected with both sources.
    reference_source : default None
        ``'X'``, ``'layer:<key>'`` or ``'raw'`` with non-negative LogNormalize values; required for
        LogNormalize. Must be ``None`` for SCT (the reference comes from its SCT record).
    query_source : default None
        Same choices as ``reference_source``, in the same units; for SCT, the query's raw UMI
        counts (library size = total over all genes of this source). For LogNormalize, ``None``
        picks the one source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
        (``'layer:lognorm'`` after ``normalize_log1p``); among several the object default
        (``set_default_source``) chooses, otherwise it raises, as it does when there is none. For
        SCT, ``None`` picks the registered raw counts (``'layer:counts'``, else ``X``).
    normalization_method : default 'LogNormalize'
        ``'LogNormalize'`` or ``'SCT'`` (``reduction='pcaproject'`` only; see above). It also fixes
        the input scale: LogNormalize data in both sources, or raw UMI counts in ``query_source``
        for SCT.
    reduction : default 'pcaproject'
        ``'pcaproject'``, ``'rpca'`` or ``'cca'``; ``'jpca'`` is rejected as in Seurat 6.0.1.
    n_pcs : default 30
        Number of components; dims ``1..n_pcs`` are all used. Upper limit depends on cells,
        features and ``reduction``.
    k_anchor : default 5
        Neighbours used to find reciprocal anchors.
    k_score : default 30
        Neighbours used for anchor scoring.
    k_filter : default None
        Neighbours for anchor filtering in unscaled expression space; ``None`` disables filtering
        (Seurat ``k.filter=NA``).
    l2_norm : default True
        Bool; L2-normalise embeddings before the anchor search.
    nn_method : default 'exact'
        Only ``'exact'`` is implemented (no Annoy).
    approx_pca : default False
        Only ``False`` is implemented (full SVD).
    sct_key : default 'sct'
        ``key_added`` of the reference ``run_sctransform`` result (used only with SCT).
    max_dense_bytes : default 268435456
        Preflight budget for estimated dense working arrays; exceeding it raises before
        materialization (not an RSS guarantee).

    Returns
    -------
    ``dict`` with ``'anchors'`` (DataFrame ``reference_cell``, ``query_cell``, ``score``,
    ``shared_neighbors``), ``'reference_embedding'``, ``'query_embedding'``, ``'loadings'``,
    ``'weight_embeddings'`` (query embeddings available for weighting), ``'feature_statistics'``,
    ``'reciprocal'`` (only for ``rpca``) and ``'provenance'``.

    Examples
    --------
    >>> from sctidy.annotation.anchor_transfer import find_transfer_anchors
    >>> anchor_set = find_transfer_anchors(ref, adata, reference_source='layer:lognorm', query_source='layer:lognorm', n_pcs=30)
    >>> sct_anchors = find_transfer_anchors(ref_sct, adata, normalization_method='SCT', query_source='layer:counts', n_pcs=30)
    """
    if reduction == 'jpca':
        raise ValueError('Seurat 6.0.1 FindTransferAnchors rejects reduction=jpca: '
                         'Please select either pcaproject, rpca, cca, or lsiproject for the reduction parameter.')
    if normalization_method not in ('LogNormalize', 'SCT') or reduction not in _REDUCTIONS:
        raise NotImplementedError('Only LogNormalize with pcaproject/rpca/cca and SCT with pcaproject are implemented; lsiproject and integrated embeddings are unsupported')
    sct = normalization_method == 'SCT'
    if sct and reduction != 'pcaproject':
        raise NotImplementedError('SCT is implemented for reduction=pcaproject only (the Azimuth path); '
                                  'Seurat rpca/cca SCTransform the query and are not reproduced')
    if k_filter is not None:
        if sct:
            raise ValueError('Seurat 6.0.1 forces k.filter=NA when SCT residuals are recomputed; leave k_filter=None')
        k_filter = _integer(k_filter, 'k_filter')
    if nn_method != 'exact' or approx_pca is not False:
        raise NotImplementedError('Only nn_method=exact and approx_pca=False; Annoy and randomized irlba are not implemented')
    if not isinstance(l2_norm, bool):
        raise TypeError('l2_norm must be bool')
    # normalization_method fixes the input scale: LogNormalize data, or raw UMI counts for SCT.
    expression_scale = 'counts' if sct else 'LogNormalize'
    if sct:
        if reference_source is not None:
            raise ValueError('with SCT the reference comes from its run_sctransform record (sct_key); '
                             'reference_source must be None')
    else:
        if reference_source is None:
            raise ValueError('reference_source is required for LogNormalize')
    a, b = _native(reference), _native(query)
    from sctidy.core._sources import COUNTS, LOG1P, resolve_source
    query_source = resolve_source(b, query_source, COUNTS if sct else LOG1P)
    if sct:
        model = _sct_reference(a, sct_key)
        ra = pd.Index(model['scale_features'])
        qa = _source(b, query_source)
    else:
        ra, qa = _source(a, reference_source), _source(b, query_source)
    if features is None and sct:
        # intersect(VariableFeatures(reference SCT), query features), then the scale.data rows.
        features = pd.Index(model['variable_features'])
        features = features[features.isin(qa) & features.isin(ra)]
    elif features is None:
        if 'highly_variable' not in a.var:
            raise ValueError("features=None requires reference var['highly_variable']; supply features or mark HVGs explicitly")
        hvg = a.var['highly_variable']
        if not pd.api.types.is_bool_dtype(hvg.dtype) or hvg.isna().any():
            raise ValueError("reference var['highly_variable'] must be boolean without missing values")
        features = a.var_names[hvg.to_numpy(dtype=bool)]
        features = features[features.isin(ra) & features.isin(qa)]
    if isinstance(features, (str, bytes)):
        raise ValueError('features must be an explicit unique ordered sequence')
    genes = _ids(features, 'features').tolist()
    if not genes or not pd.Index(genes).isin(ra).all() or not pd.Index(genes).isin(qa).all():
        if sct:
            raise ValueError('with SCT all features must be in the reference SCT scale.data and the query source '
                             '(residuals for other genes are not recomputed; rerun run_sctransform with '
                             'return_only_var_genes=False to keep every model gene)')
        raise ValueError('all features must be present in both selected sources')
    nr, nq, p = a.n_obs, b.n_obs, len(genes)
    limit = {'pcaproject': min(nr - 1, p), 'rpca': min(nr - 1, nq - 1, p),
             'cca': min(nr, nq, p - 1)}[reduction]
    d = _integer(n_pcs, 'n_pcs', maximum=limit)
    ka = _integer(k_anchor, 'k_anchor', maximum=min(nr, nq)-1)
    ks = _integer(k_score, 'k_score', maximum=min(nr, nq)-1)
    budget = _integer(max_dense_bytes, 'max_dense_bytes')
    # Four compact neighbor lists share one bounded distance workspace.
    k = max(ka, ks)
    width = max(nr, nq)
    charge = 8 * (12*(nr+nq)*p + 8*min(nr,p)**2 + _knn_workspace(width, width)
                  + 4*(nr+nq)*(k+1) + 8*nr*ka)
    if k_filter is not None and k_filter <= min(nr, nq):
        charge += 8 * (2 * nr * k_filter + nr * ka)
    if reduction == 'rpca':
        charge += 8 * (8*min(nq, p)**2 + 4*(nr+nq)*d)
    elif reduction == 'cca':
        charge += 8 * (4*nr*nq + 4*min(nr, nq)**2)
    if charge > budget:
        raise ValueError(f'max_dense_bytes exceeded before materialization: required {charge}')
    if reduction == 'cca' and p < 50:
        warnings.warn('Fewer than 50 features used as input for CCA.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    rids, qids = sorted(a.obs_names), sorted(b.obs_names)
    extra = {}
    if sct:
        from sctidy.core._adata_utils import _counts
        rows = a.obs_names.get_indexer(rids)
        scaled = np.array(model['scale'][rows][:, ra.get_indexer(genes)], dtype=np.float64)
        if not np.isfinite(scaled).all():
            raise ValueError('reference SCT scale.data contains nonfinite values')
        if np.any(scaled.std(axis=0, ddof=1) == 0):
            raise ValueError('zero-variance features in reference SCT scale.data; explicitly remove these features')
        params = a.var.loc[genes, model['columns']].to_numpy(dtype=float)
        theta, intercept, slope, residual_mean = params.T
        if not (np.isfinite(intercept).all() and np.isfinite(slope).all()
                and np.isfinite(residual_mean).all() and np.all(theta > 0)):
            raise ValueError('reference SCT model parameters are missing or invalid for the selected features')
        counts, cvar = _counts(b, query_source)
        depth = np.asarray(counts.sum(axis=1), dtype=np.float64).ravel()
        if (depth <= 0).any():
            raise ValueError('zero-total query cells give log10(0) = -Inf in Seurat; filter them explicitly')
        qrows = b.obs_names.get_indexer(qids)
        block = counts[qrows][:, cvar.index.get_indexer(genes)].toarray().astype(np.float64)
        query_residuals = _sct_query_residuals(block, np.log10(depth[qrows]), theta, intercept,
                                               slope, residual_mean, model['clip'])
        del counts, block
        statistics = {'theta': theta, 'intercept': intercept, 'log_umi': slope,
                      'residual_mean': residual_mean}
    else:
        x = _dense(a, reference_source, genes, rids)
        y = _dense(b, query_source, genes, qids)
        if (x < 0).any() or (y < 0).any():
            raise ValueError('LogNormalize expression must be nonnegative')
        mean, sd = _scale_stats(x, 'reference')
        scaled = _scale(x, mean, sd)
        statistics = {'mean': mean, 'sd': sd}
    if reduction == 'cca':
        qmean, qsd = _scale_stats(y, 'query')
        scaled_q = _scale(y, qmean, qsd)
        statistics.update(query_mean=qmean, query_sd=qsd)

        def standardize(z):
            # Seurat C++ Standardize: center/scale each cell over features (n-1).
            spread = z.std(axis=1, ddof=1, keepdims=True)
            if np.any(spread == 0) or not np.isfinite(spread).all():
                raise ValueError('constant cell over the selected features; CCA standardization undefined')
            return (z - z.mean(axis=1, keepdims=True)) / spread
        u, singular, vt = np.linalg.svd(standardize(scaled) @ standardize(scaled_q).T, full_matrices=False)
        if singular[d-1] <= np.finfo(float).eps * max(nr, nq) * singular[0]:
            raise ValueError('requested CCA dimensions exceed numerical rank')
        ref, qry = u[:, :d].copy(), vt[:d].T.copy()
        # RunCCA flips each column so the FIRST reference cell (input order) is >= 0.
        first = rids.index(a.obs_names[0])
        flip = np.where(ref[first] < 0, -1., 1.)
        ref, qry = ref * flip, qry * flip
        # ProjectDim(overwrite=TRUE): feature loadings = combined scale.data %*% ccv.
        loadings = scaled.T @ ref + scaled_q.T @ qry
        filter_loadings = loadings
        self_ref, self_query = (_unit(ref), _unit(qry)) if l2_norm else (ref, qry)
        ab_data, ab_query = self_query, self_ref
        weight_embeddings = {'cca': qry}
        prefix = 'CC_'
    else:
        ref, loadings, center = _pca(scaled, d, 'reference')
        statistics['pca_center'] = center
        # SCT (ProjectCellEmbeddings, SCT branch): residuals are projected as they are.
        qry = (query_residuals if sct else _scale(y, mean, sd)) @ loadings
        filter_loadings = loadings
        weight_embeddings = {'pcaproject': qry}
        prefix = 'PC_'
        if reduction == 'pcaproject':
            self_ref, self_query = (_unit(ref), _unit(qry)) if l2_norm else (ref, qry)
            ab_data, ab_query = self_query, self_ref
        else:
            qmean, qsd = _scale_stats(y, 'query')
            scaled_q = _scale(y, qmean, qsd)
            q_pca, q_loadings, q_center = _pca(scaled_q, d, 'query')
            statistics.update(query_mean=qmean, query_sd=qsd, query_pca_center=q_center)
            # ReciprocalProject(do.scale=FALSE, do.center=FALSE, slot='scale.data').
            query_in_ref = scaled_q @ loadings          # rpca.ref query rows
            ref_in_query = scaled @ q_loadings          # rpca.query reference rows
            weight_embeddings['rpca_ref'] = query_in_ref
            if l2_norm:
                ref_space = _column_sd_unit(ref, query_in_ref)
                query_space = _column_sd_unit(ref_in_query, q_pca)
                # ReciprocalProject(l2.norm=TRUE) overwrites rpca.ref with the
                # column-sd-scaled embedding (L2 goes to rpca.ref.l2 only).
                weight_embeddings['rpca_ref'] = query_in_ref / np.r_[ref, query_in_ref].std(axis=0, ddof=1)
            else:
                ref_space, query_space = (ref, query_in_ref), (ref_in_query, q_pca)
            # FindNN: nnaa/nnbb/nnba in rpca.ref; nnab in rpca.query (reduction.2):
            # data = query cells (query PCA), query = reference cells projected there.
            self_ref, self_query = ref_space
            ab_data, ab_query = query_space[1], query_space[0]
            extra['reciprocal'] = dict(
                query_pca=pd.DataFrame(q_pca, index=qids, columns=[f'PC_{i+1}' for i in range(d)]),
                query_loadings=pd.DataFrame(q_loadings, index=genes, columns=[f'PC_{i+1}' for i in range(d)]),
                query_in_reference_pca=pd.DataFrame(query_in_ref, index=qids, columns=[f'PC_{i+1}' for i in range(d)]),
                reference_in_query_pca=pd.DataFrame(ref_in_query, index=rids, columns=[f'PC_{i+1}' for i in range(d)]))
    if not np.isfinite(ref).all() or not np.isfinite(qry).all():
        raise ValueError('nonfinite PCA, CCA or projected embeddings')
    aa, _ = _neighbors(self_ref, self_ref, k+1)
    bb, _ = _neighbors(self_query, self_query, k+1)
    ab, _ = _neighbors(ab_data, ab_query, k)
    ba, _ = _neighbors(self_ref, self_query, k)
    pairs = []
    # Anchor rows follow R: reference cells in INPUT order (FindAnchorPairs loop);
    # FindWeights' k_weight truncation over duplicated query cells depends on it.
    for i in pd.Index(rids).get_indexer(a.obs_names):
        # R which(..., arr.ind=TRUE) traverses reciprocal rank first.
        for rank in range(ka):
            for j in ab[i, :ka]:
                if ba[j, rank] == i:
                    pairs.append((i, j))
    if not pairs:
        raise ValueError('no reciprocal anchors found')
    pairs = np.asarray(pairs, dtype=np.intp)
    if k_filter is not None:
        if k_filter > nq:
            warnings.warn('k.filter is larger than the number of query cells; continuing without anchor filtering', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        elif k_filter > nr:
            warnings.warn('Number of anchor cells is less than k.filter. Retaining all anchors.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        else:
            # TopDimFeatures on the anchor reduction: reference PCA loadings
            # (pcaproject/rpca) or CCA ProjectDim loadings (cca).
            selected = _top_dim_features(filter_loadings)
            # FilterAnchors uses unscaled LogNormalize data, L2Norm rows;
            # unlike embedding _unit, Seurat maps zero rows to zero here.
            def normalized(z):
                z = z[:, selected]
                norms = np.linalg.norm(z, axis=1, keepdims=True)
                return np.divide(z, norms, out=np.zeros_like(z), where=norms != 0)
            neighbors, _ = _neighbors(normalized(y), normalized(x), k_filter)
            keep = np.zeros(len(pairs), dtype=bool)
            step = max(1, 262144 // k_filter)
            for start in range(0, len(pairs), step):
                block = pairs[start:start+step]
                keep[start:start+step] = (neighbors[block[:, 0]] == block[:, 1, None]).any(axis=1)
            pairs = pairs[keep]
            if not len(pairs):
                raise ValueError('no anchors remain after k_filter')
    raw = np.array([len(set(np.r_[aa[i,:ks], ab[i,:ks]+nr]) &
                        set(np.r_[ba[j,:ks], bb[j,:ks]+nr])) for i,j in pairs], dtype=float)
    low, high = np.quantile(raw, [.01, .9], method='linear')
    if high == low:
        raise ValueError('degenerate anchor score quantiles (Seurat yields undefined scores)')
    scores = np.clip((raw-low)/(high-low), 0, 1)
    anchors = pd.DataFrame({'reference_cell': np.asarray(rids)[pairs[:,0]],
                            'query_cell': np.asarray(qids)[pairs[:,1]],
                            'score': scores, 'shared_neighbors': raw})
    cols = [f'{prefix}{i+1}' for i in range(d)]
    # Only low-dimensional and feature-statistic arrays survive, no expression.
    return dict(anchors=anchors,
                reference_embedding=pd.DataFrame(ref, index=rids, columns=cols),
                query_embedding=pd.DataFrame(qry, index=qids, columns=cols),
                loadings=pd.DataFrame(loadings, index=genes, columns=cols),
                weight_embeddings={name: pd.DataFrame(v, index=qids, columns=cols)
                                   for name, v in weight_embeddings.items()},
                feature_statistics=pd.DataFrame(statistics, index=genes),
                **extra,
                provenance=dict(method=_SCT_METHOD if sct else _METHODS[reduction], seurat_version='6.0.1',
                    reduction=reduction, normalization_method=normalization_method,
                    expression_scale=expression_scale, reference_source=reference_source,
                    query_source=query_source, **(dict(sct_key=sct_key,
                        sct_clip_range=list(model['clip']),
                        query_min_variance=_SCT_QUERY_MIN_VARIANCE,
                        query_residual_clip=[-math.sqrt(nq), math.sqrt(nq)],
                        query_library_size='total counts over all query_source genes')
                        if sct else {}),
                    features=genes, n_pcs=d, k_anchor=ka,
                    k_score=ks, k_filter=k_filter, l2_norm=l2_norm, nn_method='exact',
                    approx_pca=False, svd='exact', resource_charge_bytes=charge,
                    query_order=list(b.obs_names), tie_break='canonical_cell_id',
                    score_quantiles=[float(low),float(high)]))


@sctidy_io
@single_threaded
def run_seurat_label_transfer(reference, reference_label_column, query, *,
                              features=None, reference_source=None, query_source=None,
                              normalization_method='LogNormalize',
                              sct_key='sct', return_type='query',
                              metadata_prefix='Transfer_', overwrite=True,
                              min_prediction_score=None, min_score_margin=None,
                              rejection_label='Unassigned', inplace=False,
                              n_pcs=30, k_anchor=5, k_score=30, k_filter=200, k_weight=50,
                              sd_weight=1., max_dense_bytes=268435456,
                              reduction='pcaproject', weight_reduction=None,
                              mapping_score=False, umap_key=None):
    """Compose the exact anchor backend and attach only owned results.

    reduction is 'pcaproject', 'rpca' or 'cca' (exact mode, see
    find_transfer_anchors); 'jpca' is rejected as Seurat 6.0.1 does. weight_reduction
    None means TransferData's default 'pcaproject', which a cca anchor set lacks:
    as in R, cca requires weight_reduction='cca'. normalization_method='SCT' is the
    Azimuth mapping path (reference ``run_sctransform`` model, query raw counts; see
    find_transfer_anchors); Seurat then forces k.filter=NA, so k_filter is not used. Thresholds
    are inclusive; raw predictions/scores survive rejection. Return a query copy,
    predictions DataFrame, or named dict for return_type='query'/'predictions'/'both'.
    mapping_score=True adds ``<prefix>mapping_score`` (Seurat MappingScore, default
    settings); umap_key adds the MapQuery outputs ``obsm['X_ref_pca']`` (anchor-corrected
    embedding) and ``obsm['X_ref_umap']`` (query on the reference UMAP), as Azimuth does.

    Parameters
    ----------
    reference : required
        Reference AnnData or ``sctidy_object`` with LogNormalize expression, or with a
        ``run_sctransform`` result for SCT.
    reference_label_column : required
        Reference ``obs`` column with categorical labels (non-blank strings or integers).
    query : required
        Query AnnData or ``sctidy_object`` with LogNormalize expression (raw counts for SCT).
    features : default None
        As in ``find_transfer_anchors``.
    reference_source : default None
        As in ``find_transfer_anchors`` (required for LogNormalize, ``None`` for SCT).
    query_source : default None
        As in ``find_transfer_anchors``. For LogNormalize, ``None`` picks the one source registered
        as natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
        ``normalize_log1p``); among several the object default (``set_default_source``) chooses,
        otherwise it raises, as it does when there is none. For SCT, ``None`` picks the registered
        raw counts (``'layer:counts'``, else ``X``).
    normalization_method : default 'LogNormalize'
        ``'LogNormalize'`` or ``'SCT'`` (``reduction='pcaproject'`` only). It also fixes the input
        scale (LogNormalize data, or raw UMI query counts for SCT).
    sct_key : default 'sct'
        ``key_added`` of the reference ``run_sctransform`` result (SCT only).
    return_type : default 'query'
        ``'query'`` (annotated query), ``'predictions'`` (table only) or ``'both'``.
    metadata_prefix : default 'Transfer_'
        Non-blank prefix for written ``obs`` columns.
    overwrite : default True
        Python bool; required to replace existing prefixed output columns.
    min_prediction_score : default None
        Optional threshold in [0, 1]; cells with max score below it are rejected.
    min_score_margin : default None
        Optional threshold in [0, 1]; cells whose top-two score difference is below it are
        rejected.
    rejection_label : default 'Unassigned'
        Label for rejected cells; must be non-blank and not an existing class (used only when a
        threshold is set).
    inplace : default False
        Python bool; write into ``query`` (not allowed with ``return_type='predictions'``).
    n_pcs : default 30
        Passed to ``find_transfer_anchors``.
    k_anchor : default 5
        Passed to ``find_transfer_anchors``.
    k_score : default 30
        Passed to ``find_transfer_anchors``.
    k_filter : default 200
        Passed to ``find_transfer_anchors`` (anchor filtering enabled by default here); not used
        with SCT, where Seurat forces ``k.filter=NA``.
    k_weight : default 50
        Passed to ``transfer_anchor_labels``.
    sd_weight : default 1.0
        Passed to ``transfer_anchor_labels``.
    max_dense_bytes : default 268435456
        Passed to both steps as the dense working-array budget.
    reduction : default 'pcaproject'
        Passed to ``find_transfer_anchors``.
    weight_reduction : default None
        Passed to ``transfer_anchor_labels``; ``None`` means ``'pcaproject'`` (so
        ``reduction='cca'`` requires ``weight_reduction='cca'``).
    mapping_score : default False
        Python bool; add ``<prefix>mapping_score`` from ``mapping_score`` with its defaults
        (``reduction='pcaproject'`` only).
    umap_key : default None
        ``obsm`` key of the reference UMAP; writes ``obsm['X_ref_pca']`` and ``obsm['X_ref_umap']``
        from ``map_query`` (with ``k_weight``/``sd_weight``; ``reduction='pcaproject'`` and query
        output only; existing keys need ``overwrite=True``).

    Returns
    -------
    Query object of the input type (``'query'``), the prediction ``DataFrame`` (``'predictions'``),
    or ``dict`` ``{'query', 'predictions'}`` (``'both'``).

    Examples
    --------
    >>> from sctidy.annotation.anchor_transfer import run_seurat_label_transfer
    >>> adata = run_seurat_label_transfer(ref, 'celltype', adata, reference_source='layer:lognorm', query_source='layer:lognorm', min_prediction_score=0.5)
    >>> adata = run_seurat_label_transfer(ref_sct, 'celltype', adata, normalization_method='SCT', query_source='layer:counts')
    >>> adata = run_seurat_label_transfer(ref, 'celltype', adata, reference_source='layer:lognorm', query_source='layer:lognorm', mapping_score=True, umap_key='X_umap')
    """
    from sctidy.annotation.label_prediction import _mapping_threshold
    from sctidy.core._adata_utils import _candidate
    from sctidy.core.tidy_object import sctidy_object, _record, _mapping
    for name, value in (('overwrite', overwrite), ('inplace', inplace), ('mapping_score', mapping_score)):
        if type(value) is not bool:
            raise TypeError(f'{name} must be Python bool')
    if return_type not in ('query', 'predictions', 'both'):
        raise ValueError('return_type must be query, predictions, or both')
    if inplace and return_type == 'predictions':
        raise ValueError('inplace requires query output')
    if (mapping_score or umap_key is not None) and reduction != 'pcaproject':
        raise NotImplementedError("mapping_score and umap_key need reduction='pcaproject'")
    if umap_key is not None and return_type == 'predictions':
        raise ValueError('umap_key writes obsm and requires query output')
    if not isinstance(metadata_prefix, str) or not metadata_prefix.strip():
        raise ValueError('metadata_prefix must be nonblank')
    minimum = _mapping_threshold(min_prediction_score, 'min_prediction_score', 1)
    margin = _mapping_threshold(min_score_margin, 'min_score_margin', 1)
    a, b = _native(reference), _native(query)
    if reference_label_column not in a.obs:
        raise ValueError('unknown reference_label_column')
    labels = a.obs[reference_label_column]
    _labels(labels)
    classes = list(pd.unique(labels))
    enabled = minimum is not None or margin is not None
    if enabled and (not isinstance(rejection_label, str) or not rejection_label.strip() or rejection_label in classes):
        raise ValueError('rejection_label must be nonblank and distinct from classes')
    reserved = ('max', 'margin') if enabled else ('max',)
    if any(str(c) in reserved for c in classes):
        raise ValueError('class score names max/margin collide with reserved result fields')
    fixed = ('predicted_id', 'predicted_label', 'prediction_rejected', 'mapping_score')
    owned = [c for c in b.obs if c in [metadata_prefix + s for s in fixed]
             or c.startswith(metadata_prefix + 'prediction_score_')]
    embeddings = ('X_ref_pca', 'X_ref_umap') if umap_key is not None else ()
    if return_type != 'predictions':
        if inplace and b.is_view:
            raise ValueError('inplace view writes are unsupported')
        if owned and not overwrite:
            raise ValueError('transfer output already exists; use overwrite=True')
        if any(k in b.obsm for k in embeddings) and not overwrite:
            raise ValueError('obsm X_ref_pca/X_ref_umap already exist; use overwrite=True')
    from sctidy.core._sources import COUNTS, LOG1P, resolve_source
    query_source = resolve_source(b, query_source, COUNTS if normalization_method == 'SCT' else LOG1P)
    anchors = find_transfer_anchors(reference, query, features=features,
        reference_source=reference_source, query_source=query_source,
        normalization_method=normalization_method,
        sct_key=sct_key, n_pcs=n_pcs, k_anchor=k_anchor, reduction=reduction, k_score=k_score,
        k_filter=None if normalization_method == 'SCT' else k_filter,
        max_dense_bytes=max_dense_bytes)
    result = transfer_anchor_labels(anchors, labels, k_weight=k_weight, sd_weight=sd_weight,
                                    weight_reduction='pcaproject' if weight_reduction is None else weight_reduction,
                                    max_dense_bytes=max_dense_bytes)
    predictions = result['predictions']
    scores = result['class_scores'].reindex(predictions.index)
    table = pd.DataFrame(index=predictions.index)
    table[metadata_prefix + 'predicted_id'] = predictions.predicted_label
    for c in scores:
        table[metadata_prefix + 'prediction_score_' + str(c)] = scores[c]
    table[metadata_prefix + 'prediction_score_max'] = predictions.prediction_score
    if enabled:
        if scores.shape[1] < 2 or any(not pd.api.types.is_numeric_dtype(t) for t in scores.dtypes):
            raise ValueError('rejection requires numeric class scores for at least two classes')
        ordered = np.sort(scores.to_numpy(dtype=float), axis=1)
        differences = ordered[:, -1] - ordered[:, -2]
        rejected = ~np.isfinite(scores.to_numpy(dtype=float)).all(axis=1)
        rejected |= ~np.isfinite(predictions.prediction_score.to_numpy())
        if minimum is not None:
            rejected |= predictions.prediction_score.to_numpy() < minimum
        if margin is not None:
            rejected |= differences < margin
        table[metadata_prefix + 'prediction_score_margin'] = differences
        table[metadata_prefix + 'prediction_rejected'] = rejected
        table[metadata_prefix + 'predicted_label'] = predictions.predicted_label.where(~rejected, rejection_label)
    if mapping_score:
        table[metadata_prefix + 'mapping_score'] = _mapping_score(
            anchors, max_dense_bytes=max_dense_bytes).reindex(table.index)
    if return_type == 'predictions':
        return table
    mapped = map_query(anchors, reference, umap_key=umap_key, k_weight=k_weight, sd_weight=sd_weight,
                       max_dense_bytes=max_dense_bytes) if embeddings else None
    if _mapping(_record(b), 'defaults').get('idents') in set(owned) | set(table):
        raise ValueError('transfer output cannot overwrite active identities')
    target = _candidate(b)
    target.obs = target.obs.drop(columns=owned)
    for c in table:
        target.obs[c] = table[c].reindex(target.obs_names)
    if mapped is not None:
        for key, part in zip(embeddings, ('embedding', 'umap')):
            target.obsm[key] = mapped[part].loc[target.obs_names].to_numpy()
    if inplace:
        b.obs = target.obs
        for key in embeddings:
            b.obsm[key] = target.obsm[key]
        output = query
    else:
        output = sctidy_object(target) if isinstance(query, sctidy_object) else target
    return output if return_type == 'query' else {'query': output, 'predictions': table}


def _weight_matrix(anchors, query_embedding, k_weight, sd_weight):
    # FindWeights searches UNIQUE query anchor cells, then expands duplicates,
    # truncating to k_weight ANCHORS (not k_weight unique query cells).
    cells = pd.Index(anchors.query_cell.drop_duplicates())
    k = _integer(k_weight, 'k_weight', minimum=2, maximum=len(cells))
    if isinstance(sd_weight, (bool, np.bool_)) or not np.isscalar(sd_weight) or not np.isfinite(sd_weight) or sd_weight <= 0:
        raise ValueError('sd_weight must be finite positive')
    indices, distances = _neighbors(query_embedding.loc[cells].to_numpy(), query_embedding.to_numpy(), k)
    if np.any(distances[:,-1] == 0):
        raise ValueError('zero kth-anchor distance; Seurat weighting is undefined')
    affinity = 1 - distances / distances[:,-1,None]
    rows, cols, values = [], [], []
    from sctidy._utils.tidy_table import _rows_by_code
    groups = _rows_by_code(cells.get_indexer(anchors.query_cell), len(cells))
    score = anchors.score.to_numpy()
    for col in range(len(query_embedding)):
        used = 0
        for rank, cell in enumerate(indices[col]):
            for row in groups[cell]:
                if used == k:
                    break
                value = 1 - np.exp(-affinity[col,rank]*score[row]/(2/sd_weight)**2)
                rows.append(row); cols.append(col); values.append(value)
                used += 1
            if used == k:
                break
    weights = sparse.csc_matrix((values,(rows,cols)), shape=(len(anchors),len(query_embedding)))
    sums = np.asarray(weights.sum(axis=0)).ravel()
    if np.any(sums <= 0) or not np.isfinite(sums).all():
        raise ValueError('uncovered query: zero/nonfinite total anchor weight; no kNN fallback')
    return weights @ sparse.diags(1/sums, format='csc')


@sctidy_io
@single_threaded
def transfer_anchor_labels(anchor_set, reference_labels, *, k_weight=50, sd_weight=1.,
                           weight_reduction='pcaproject', l2_norm=False,
                           max_dense_bytes=268435456):
    """Return full categorical class scores, predictions and sparse weights.

    reference_labels is an ID-indexed Series; numerical/continuous matrices are
    unsupported. Scores sum to one but are NOT calibrated probabilities.
    Weight reduction uses UNNORMALIZED query projected PCs by default, unlike
    the default L2-normalized anchor-search space. No metadata write or save.

    Parameters
    ----------
    anchor_set : required
        Result dict of ``find_transfer_anchors``.
    reference_labels : required
        ``Series`` indexed by reference cell IDs, covering exactly the reference cells, with at
        least two classes.
    k_weight : default 50
        Number of anchors used to weight each query cell (at least 2, at most the number of unique
        query anchor cells).
    sd_weight : default 1.0
        Finite positive bandwidth of the Gaussian weighting kernel.
    weight_reduction : default 'pcaproject'
        Query embedding used for weighting: ``'pcaproject'``, ``'cca'`` or ``'rpca_ref'`` (Seurat
        ``rpca.ref``); must be present in the anchor set.
    l2_norm : default False
        Bool; L2-normalise the weighting embedding (not implemented with ``'rpca_ref'``).
    max_dense_bytes : default 268435456
        Preflight budget for dense working arrays.

    Returns
    -------
    ``dict`` with ``'predictions'`` (``predicted_label``, ``prediction_score``), ``'class_scores'``
    (cells x classes), ``'weights'`` (sparse anchors x query cells), ``'anchor_index'`` and
    ``'provenance'``.

    Examples
    --------
    >>> from sctidy.annotation.anchor_transfer import transfer_anchor_labels
    >>> transfer = transfer_anchor_labels(anchor_set, ref.obs['celltype'], k_weight=50)
    """
    if not isinstance(weight_reduction, str) or weight_reduction in ('pca', 'lsi', 'lsiproject'):
        raise NotImplementedError('weight_reduction pca, lsi, lsiproject and custom/integrated embeddings are not implemented')
    if weight_reduction not in ('pcaproject', 'cca', 'rpca_ref'):
        raise ValueError('weight_reduction must be pcaproject, cca or rpca_ref')
    if not isinstance(l2_norm, bool):
        raise TypeError('l2_norm must be bool')
    if not isinstance(anchor_set, dict) or anchor_set.get('provenance',{}).get('method') not in _ALL_METHODS:
        raise ValueError('expected native find_transfer_anchors result')
    r, anchors = anchor_set['reference_embedding'], anchor_set['anchors']
    available = anchor_set.get('weight_embeddings') or {'pcaproject': anchor_set['query_embedding']}
    if weight_reduction not in available:
        # Seurat ValidateParams_TransferData: reduction absent from the anchorset.
        raise ValueError(f'Specified weight_reduction ({weight_reduction}) is not present in the provided anchor set')
    if l2_norm and weight_reduction == 'rpca_ref':
        raise NotImplementedError('l2_norm=True with weight_reduction=rpca_ref is not implemented')
    q = available[weight_reduction]
    if not isinstance(reference_labels, pd.Series):
        raise TypeError('categorical reference_labels must be an ID-indexed Series; continuous transfer is not implemented')
    _ids(reference_labels.index, 'label cell IDs')
    if set(reference_labels.index) != set(r.index):
        raise ValueError('labels must exactly cover reference cell IDs')
    labels = reference_labels.loc[r.index]
    _labels(labels)
    classes = list(pd.unique(labels))
    if len(classes) < 2:
        raise ValueError('at least two observed classes required')
    if (not anchors.reference_cell.isin(r.index).all() or
            not anchors.query_cell.isin(q.index).all() or
            not np.isfinite(anchors.score).all() or not anchors.score.between(0,1).all()):
        raise ValueError('invalid anchors or scores')
    budget = _integer(max_dense_bytes, 'max_dense_bytes')
    n_cells = anchors.query_cell.nunique()
    k_weight = _integer(k_weight, 'k_weight', minimum=2, maximum=n_cells)
    charge = 8*(_knn_workspace(n_cells, len(q)) + 6*len(q)*k_weight +
                4*len(q)*len(classes) + 6*len(anchors) + 3*q.size)
    if charge > budget:
        raise ValueError(f'max_dense_bytes exceeded before weighting: required {charge}')
    embedding = q if not l2_norm else pd.DataFrame(_unit(q.to_numpy()),index=q.index,columns=q.columns)
    weights = _weight_matrix(anchors, embedding, k_weight, sd_weight)
    codes = pd.Index(classes).get_indexer(labels.loc[anchors.reference_cell])
    indicator = sparse.csr_matrix((np.ones(len(anchors)),(np.arange(len(anchors)),codes)),shape=(len(anchors),len(classes)))
    scores = pd.DataFrame((weights.T @ indicator).toarray(), index=q.index, columns=classes)
    winners = scores.to_numpy().argmax(axis=1)
    predictions = pd.DataFrame({'predicted_label':np.asarray(classes)[winners],
                                'prediction_score':scores.to_numpy().max(axis=1)},index=q.index)
    order = anchor_set['provenance']['query_order']
    ix = q.index.get_indexer(order)
    return dict(predictions=predictions.loc[order], class_scores=scores.loc[order],
                weights=weights[:,ix], anchor_index=anchors.index.copy(),
                provenance=dict(method=anchor_set['provenance']['method'], k_weight=int(k_weight),sd_weight=float(sd_weight),
                    weight_reduction=weight_reduction,l2_norm=l2_norm,
                    calibrated_probabilities=False, classes=classes,query_order=order,
                    reference_order=list(r.index),resource_charge_bytes=charge))


def _pcaproject_set(anchor_set, what):
    if not isinstance(anchor_set, dict) or anchor_set.get('provenance', {}).get('method') not in _ALL_METHODS:
        raise ValueError('expected native find_transfer_anchors result')
    if anchor_set['provenance']['reduction'] != 'pcaproject':
        # MappingScore reads pcaproject.l2 and MapQuery integrates pcaproject;
        # Seurat has neither embedding on rpca/cca anchor sets.
        raise NotImplementedError(f"{what} needs a reduction='pcaproject' anchor set (LogNormalize or SCT)")
    return anchor_set['reference_embedding'], anchor_set['query_embedding'], anchor_set['anchors']


def _reverse_weight_matrix(anchors, reference, query, k):
    # Seurat FindWeights(reverse=TRUE) as MappingScore calls it (sd.weight=1):
    # anchors deduplicated by reference cell (first row kept); each projected
    # query cell takes its k nearest deduplicated reference anchor cells, and
    # FindWeightsC expands each to EVERY anchor row sharing that anchor's query
    # cell (k counts expanded rows; a row reached twice keeps the later value,
    # Eigen setFromTriplets with dup = last).
    keep = ~anchors.reference_cell.duplicated().to_numpy()
    if keep.sum() < k:
        raise ValueError(f'Number of anchor cells is less than k_weight ({keep.sum()} reference anchor cells)')
    indices, distances = _neighbors(reference.loc[anchors.reference_cell.to_numpy()[keep]].to_numpy(), query, k)
    if np.any(distances[:, -1] == 0):
        raise ValueError('zero kth-anchor distance; Seurat weighting is undefined')
    affinity = 1 - distances / distances[:, -1, None]
    from sctidy._utils.tidy_table import _rows_by_code
    cells = pd.Index(anchors.query_cell.drop_duplicates())
    groups = _rows_by_code(cells.get_indexer(anchors.query_cell), len(cells))
    group_of = cells.get_indexer(anchors.query_cell.to_numpy()[keep])
    score = anchors.score.to_numpy()
    rows, cols, values = [], [], []
    for col in range(len(query)):
        used, entry = 0, {}
        for rank, anchor in enumerate(indices[col]):
            for row in groups[group_of[anchor]]:
                if used == k:
                    break
                entry[row] = 1 - np.exp(-affinity[col, rank] * score[row] / 4.)
                used += 1
            if used == k:
                break
        rows.extend(entry)
        cols.extend([col] * len(entry))
        values.extend(entry.values())
    weights = sparse.csc_matrix((values, (rows, cols)), shape=(len(anchors), len(query)))
    sums = np.asarray(weights.sum(axis=0)).ravel()
    if np.any(sums <= 0) or not np.isfinite(sums).all():
        raise ValueError('zero/nonfinite total reverse anchor weight')
    return weights @ sparse.diags(1 / sums, format='csc')


def _score_helper(nn, pca, query_dists, corrected, k_snn, prune, subtract_first_nn):
    # Seurat ComputeSNN + ScoreHelper (src/snn.cpp, src/integration.cpp).
    n, k = nn.shape
    member = sparse.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), nn.ravel())), shape=(n, n))
    bandwidth = np.empty(n)
    step = max(1, 2 ** 20 // (k * k))
    for start in range(0, n, step):
        shared = (member[start:start + step] @ member.T).tocsr()
        shared.sort_indices()
        for local in range(shared.shape[0]):
            i = start + local
            lo, hi = shared.indptr[local], shared.indptr[local + 1]
            s = shared.data[lo:hi]
            value = s / (k + (k - s))
            keep = value >= prune
            neighbors, value = shared.indices[lo:hi][keep], value[keep]
            if not len(value):
                bandwidth[i] = np.nan
                continue
            k_i = min(k_snn, len(value))
            # The k_i smallest edge weights plus every tie of the k_i-th.
            kth = np.sort(value, kind='stable')[k_i - 1]
            d = np.linalg.norm(pca[neighbors[value <= kth]] - pca[i], axis=1)
            bandwidth[i] = np.sort(d)[::-1][:k_i].mean() if len(d) > k_i else d.mean()
    first = query_dists[:, 1] if subtract_first_nn else np.zeros(n)
    bandwidth = bandwidth - first
    scores = np.empty(n)
    step = max(1, 2 ** 22 // max(1, corrected.shape[1] * pca.shape[1]))
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        q_tps = np.exp(-(query_dists - first[:, None]) / bandwidth[:, None]).mean(axis=1)
        for start in range(0, n, step):
            block = slice(start, start + step)
            d = np.linalg.norm(pca[corrected[block]] - pca[block, None, :], axis=2)
            c_tps = np.exp(-(d - first[block, None]) / bandwidth[block, None]).mean(axis=1)
            scores[block] = c_tps / q_tps[block]
    return np.where(scores > 1, 1., scores)


@sctidy_io
@single_threaded
def mapping_score(anchor_set, *, k_weight=50, n_dims=None, k_smooth=100, k_snn=20,
                  snn_prune=0., subtract_first_nn=True, max_dense_bytes=268435456):
    """Seurat 6.0.1 ``MappingScore`` of each query cell (0..1; low = poorly represented).

    The query is projected into the reference through the anchors and projected back;
    the score compares the back-projected cell's neighbours with its original
    neighbourhood (scaled by a local SNN bandwidth). Exact-neighbour port of
    ``MappingScore(anchors, nn.method='rann')`` on the L2-normalized pcaproject
    embedding, so it needs a ``reduction='pcaproject'`` anchor set built with
    ``l2_norm=True`` (LogNormalize or SCT), as Seurat does.

    Parameters
    ----------
    anchor_set : required
        Result dict of ``find_transfer_anchors`` (``reduction='pcaproject'``, ``l2_norm=True``).
    k_weight : default 50
        Anchors used to weight each cell in both projections (Seurat ``kanchors``); at most the
        number of unique query and reference anchor cells.
    n_dims : default None
        Leading dimensions used (Seurat ``ndim``); ``None`` uses all ``n_pcs`` (Seurat's default 50
        fails unless 50 dims exist).
    k_smooth : default 100
        Query neighbours for the transition probabilities (Seurat ``ksmooth``); at most the number
        of query cells.
    k_snn : default 20
        Neighbours for the SNN bandwidth (Seurat ``ksnn``); at most ``k_smooth``.
    snn_prune : default 0.0
        SNN edges below this Jaccard value are dropped (Seurat ``snn.prune``), in [0, 1].
    subtract_first_nn : default True
        Python bool; subtract the distance to the first neighbour (Seurat ``subtract.first.nn``).
    max_dense_bytes : default 268435456
        Preflight budget for dense working arrays.

    Returns
    -------
    ``Series`` ``mapping_score`` indexed by query cell, in query order.

    Examples
    --------
    >>> from sctidy.annotation.anchor_transfer import find_transfer_anchors, mapping_score
    >>> anchors = find_transfer_anchors(ref, adata, reference_source='layer:lognorm', query_source='layer:lognorm')
    >>> adata.obs['mapping_score'] = mapping_score(anchors)
    """
    r, q, anchors = _pcaproject_set(anchor_set, 'mapping_score')
    if anchor_set['provenance'].get('l2_norm') is not True:
        raise NotImplementedError('Seurat MappingScore reads pcaproject.l2; build the anchor set with l2_norm=True')
    if type(subtract_first_nn) is not bool:
        raise TypeError('subtract_first_nn must be Python bool')
    if isinstance(snn_prune, (bool, np.bool_)) or not np.isscalar(snn_prune) or not 0 <= snn_prune <= 1:
        raise ValueError('snn_prune must be a number in [0, 1]')
    d, nq = r.shape[1], len(q)
    n_dims = d if n_dims is None else _integer(n_dims, 'n_dims', minimum=1, maximum=d)
    k_smooth = _integer(k_smooth, 'k_smooth', minimum=2, maximum=nq)
    k_snn = _integer(k_snn, 'k_snn', minimum=1, maximum=k_smooth)
    k_weight = _integer(k_weight, 'k_weight', minimum=2,
                        maximum=min(anchors.query_cell.nunique(), anchors.reference_cell.nunique()))
    budget = _integer(max_dense_bytes, 'max_dense_bytes')
    charge = 8 * (_knn_workspace(nq, nq) + 3 * nq * k_smooth + 6 * nq * k_weight +
                  2 ** 22 + 2 ** 21 + 3 * (r.size + q.size) + 4 * len(anchors) * n_dims)
    if charge > budget:
        raise ValueError(f'max_dense_bytes exceeded before scoring: required {charge}')
    ref_l2 = pd.DataFrame(_unit(r.to_numpy())[:, :n_dims], index=r.index)
    query_full = _unit(q.to_numpy())
    query_l2 = query_full[:, :n_dims]
    forward = _weight_matrix(anchors, pd.DataFrame(query_l2, index=q.index), k_weight, 1.)
    projected = forward.T @ ref_l2.loc[anchors.reference_cell].to_numpy()
    backward = _reverse_weight_matrix(anchors, ref_l2, projected, k_weight)
    rows = q.index.get_indexer(anchors.query_cell)
    corrected = (backward.T @ query_full[rows])[:, :n_dims]
    # Seurat recomputes the query neighbours on ALL pcaproject.l2 dims
    # (FindNeighbors, k = ksmooth); corrected cells are searched in 1..ndim.
    nn, dists = _neighbors(query_full, query_full, k_smooth)
    corrected_nn, _ = _neighbors(query_l2, corrected, k_smooth)
    scores = _score_helper(nn[:, :k_snn], query_l2, dists, corrected_nn, k_snn,
                           float(snn_prune), subtract_first_nn)
    order = anchor_set['provenance']['query_order']
    return pd.Series(scores, index=q.index, name='mapping_score').loc[order]


def _project_umap(reference, umap_key, ref_embedding, query_embedding, n_neighbors, metric,
                  n_epochs, random_seed):
    # Seurat ProjectUMAP -> RunUMAP(Neighbor, reduction.model) -> uwot::umap_transform,
    # here with umap-learn's transform steps on exact neighbours (as UMAP.transform).
    a = _native(reference)
    if not isinstance(umap_key, str) or umap_key not in a.obsm:
        raise ValueError(f'umap_key {umap_key!r} is not in reference.obsm')
    coords = a.obsm[umap_key]
    coords = coords.to_numpy() if isinstance(coords, pd.DataFrame) else np.asarray(coords)
    if coords.ndim != 2 or coords.dtype.kind not in 'iuf' or not np.isfinite(coords).all():
        raise ValueError('reference UMAP must be a finite numeric cells x dims matrix')
    position = pd.Index(a.obs_names).get_indexer(ref_embedding.index)
    if np.any(position < 0):
        raise ValueError('reference must contain every anchor-set reference cell')
    coords = np.ascontiguousarray(coords[position], dtype=np.float32)
    name = umap_key[2:] if umap_key.startswith('X_') else umap_key
    params = (a.uns.get(name) or {}).get('params') or {}
    import umap
    import umap.umap_ as uu
    from umap.layouts import optimize_layout_euclidean
    if params.get('a') is not None and params.get('b') is not None:
        curve_a, curve_b = float(params['a']), float(params['b'])
    else:
        curve_a, curve_b = (float(v) for v in uu.find_ab_params(1.0, 0.3))
        warnings.warn(f"reference.uns[{name!r}]['params'] has no a/b; using Seurat RunUMAP defaults "
                      '(spread 1, min.dist 0.3)', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if metric == 'cosine':
        # Annoy angular distance sqrt(2 - 2 cos) = Euclidean distance of unit vectors.
        data, query = _unit(ref_embedding.to_numpy()), _unit(query_embedding.to_numpy())
    elif metric == 'euclidean':
        data, query = ref_embedding.to_numpy(), query_embedding.to_numpy()
    else:
        raise ValueError("metric must be 'cosine' or 'euclidean'")
    indices, distances = _neighbors(data, query, n_neighbors)
    distances = distances.astype(np.float32)
    sigmas, rhos = uu.smooth_knn_dist(distances, float(n_neighbors), local_connectivity=0.0)
    rows, cols, vals, _ = uu.compute_membership_strengths(indices.astype(np.int32), distances,
                                                           sigmas, rhos, bipartite=True)
    graph = sparse.coo_matrix((vals, (rows, cols)), shape=(len(query), len(data)))
    csr = graph.tocsr()
    csr.eliminate_zeros()
    embedding = uu.init_graph_transform(csr, coords)
    epochs = n_epochs if n_epochs is not None else (100 if len(query) <= 10000 else 30)
    graph.data[graph.data < graph.data.max() / float(epochs)] = 0.
    graph.eliminate_zeros()
    epochs_per_sample = uu.make_epochs_per_sample(graph.data, epochs)
    rng_state = np.random.RandomState(random_seed).randint(
        np.iinfo(np.int32).min + 1, np.iinfo(np.int32).max, 3).astype(np.int64)
    embedding = optimize_layout_euclidean(
        np.ascontiguousarray(embedding, dtype=np.float32), coords.copy(), graph.row, graph.col,
        epochs, len(data), epochs_per_sample, curve_a, curve_b, rng_state, 1.0, 0.25, 5.0,
        parallel=False)
    embedding = np.asarray(embedding, dtype=np.float64)
    if not np.isfinite(embedding).all():
        raise ValueError('UMAP projection produced nonfinite coordinates (disconnected query cells)')
    config = dict(umap_key=umap_key, n_neighbors=n_neighbors, metric=metric, n_epochs=int(epochs),
                  a=curve_a, b=curve_b, random_seed=random_seed, learning_rate=0.25,
                  backend=f'umap-learn {umap.__version__} transform (exact neighbours)')
    return pd.DataFrame(embedding, index=query_embedding.index,
                        columns=[f'refUMAP_{i+1}' for i in range(coords.shape[1])]), config


@sctidy_io
@single_threaded
def map_query(anchor_set, reference=None, *, umap_key='X_umap', k_weight=50, sd_weight=1.,
              n_neighbors=30, metric='cosine', n_epochs=None, random_seed=42,
              max_dense_bytes=268435456):
    """Seurat ``MapQuery``: anchor-corrected query embedding and its reference-UMAP projection.

    ``embedding`` is ``IntegrateEmbeddings`` on the pcaproject anchor set (Seurat's
    ``ref.pca``): each projected query cell minus the weighted query-minus-reference
    anchor differences, with TransferData's weights (unnormalized pcaproject,
    ``k_weight``, ``sd_weight``); exact against Seurat 6.0.1 with exact neighbours.
    With ``reference``, ``umap`` places the query on the reference's existing UMAP
    (``ProjectUMAP``): neighbours of each corrected query cell among the reference
    PCA cells, then UMAP's transform optimisation with the reference fixed. The
    transform runs in umap-learn, not uwot, so coordinates are not R's.

    Parameters
    ----------
    anchor_set : required
        Result dict of ``find_transfer_anchors`` with ``reduction='pcaproject'``.
    reference : default None
        Reference AnnData or ``sctidy_object`` holding the UMAP in ``obsm[umap_key]``; ``None``
        returns only the corrected embedding.
    umap_key : default 'X_umap'
        ``obsm`` key of the reference UMAP; its ``a``/``b`` are read from ``uns[<key without
        X_>]['params']`` (scanpy / ``run_seurat_umap``), else Seurat defaults with a warning.
    k_weight : default 50
        Anchors weighted per query cell (Seurat TransferData ``k.weight``).
    sd_weight : default 1.0
        Finite positive bandwidth of the anchor weighting kernel.
    n_neighbors : default 30
        Reference neighbours per query cell for the projection (Seurat uses the UMAP model's
        ``n_neighbors``, 30 for RunUMAP).
    metric : default 'cosine'
        ``'cosine'`` (Seurat ProjectUMAP's Annoy metric) or ``'euclidean'``.
    n_epochs : default None
        Optimisation epochs; ``None`` gives 100 for up to 10,000 query cells, else 30 (umap-learn's
        transform rule).
    random_seed : default 42
        Seed for the single-threaded, reproducible optimisation.
    max_dense_bytes : default 268435456
        Preflight budget for dense working arrays.

    Returns
    -------
    ``dict`` with ``'embedding'`` (query x dims ``DataFrame``), ``'umap'`` (query x 2, only with
    ``reference``) and ``'provenance'``, in query order.

    Examples
    --------
    >>> from sctidy.annotation.anchor_transfer import find_transfer_anchors, map_query
    >>> anchors = find_transfer_anchors(ref, adata, reference_source='layer:lognorm', query_source='layer:lognorm')
    >>> mapped = map_query(anchors, ref, umap_key='X_umap')
    >>> adata.obsm['X_ref_umap'] = mapped['umap'].loc[adata.obs_names].to_numpy()
    """
    r, q, anchors = _pcaproject_set(anchor_set, 'map_query')
    n_neighbors = _integer(n_neighbors, 'n_neighbors', minimum=2, maximum=len(r))
    if n_epochs is not None:
        n_epochs = _integer(n_epochs, 'n_epochs')
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, (int, np.integer)) \
            or not 0 <= random_seed < 2 ** 32:
        raise ValueError('random_seed must be an integer in [0, 2**32)')
    k_weight = _integer(k_weight, 'k_weight', minimum=2, maximum=anchors.query_cell.nunique())
    budget = _integer(max_dense_bytes, 'max_dense_bytes')
    nq = len(q)
    charge = 8 * (_knn_workspace(anchors.query_cell.nunique(), nq) + 6 * nq * k_weight + 3 * q.size +
                  2 * len(anchors) * q.shape[1] +
                  (0 if reference is None else _knn_workspace(len(r), nq) + 2 * r.size + 4 * nq * n_neighbors))
    if charge > budget:
        raise ValueError(f'max_dense_bytes exceeded before mapping: required {charge}')
    weights = _weight_matrix(anchors, q, k_weight, sd_weight)
    shift = q.loc[anchors.query_cell].to_numpy() - r.loc[anchors.reference_cell].to_numpy()
    embedding = pd.DataFrame(q.to_numpy() - weights.T @ shift, index=q.index, columns=r.columns)
    order = anchor_set['provenance']['query_order']
    provenance = dict(method=anchor_set['provenance']['method'], k_weight=int(k_weight),
                      sd_weight=float(sd_weight), weight_reduction='pcaproject', l2_norm=False,
                      query_order=order, resource_charge_bytes=charge)
    result = dict(embedding=embedding.loc[order])
    if reference is not None:
        umap, config = _project_umap(reference, umap_key, r, embedding, n_neighbors, metric,
                                     n_epochs, int(random_seed))
        result['umap'] = umap.loc[order]
        provenance['umap'] = config
    result['provenance'] = provenance
    return result


_mapping_score = mapping_score
