"""Native batchelor 1.30.0 ``fastMNN`` / ``reducedMNN`` batch correction (exact mode).

Ports ``fastMNN(x, batch = ...)`` (cosine normalization -> ``multiBatchPCA`` ->
``.fast_mnn``) and ``reducedMNN(x, batch = ...)`` (``.fast_mnn`` on an existing
embedding) of batchelor 1.30.0 (R 4.6.2) for one object with a batch column.
Source-derived semantics; see ``sctidy/integration/_fastmnn_core.py``, docs/FASTMNN.md and
licenses/batchelor/NOTICE.md. No R runtime bridge.

Exact mode: the PCA uses an exact SVD (R default ``BSPARAM = IrlbaParam()``;
exact = ``BiocSingular::ExactParam()``). Neighbour searches are exact Euclidean:
``nn_method='kmknn'`` (default) ports R's default ``BNPARAM = KmknnParam()``
including its order of exactly tied distances (k-means tree position;
``sctidy/_r/knncolle_kmknn.py``), ``nn_method='exhaustive'`` matches
``ExhaustiveParam()`` (ties by the lower data index). Both give the same
neighbours and distances unless distances are exactly tied.
"""
import numbers

import numpy as np
import pandas as pd

from sctidy.integration import _fastmnn_core as core
from sctidy.core._api_utils import resolve_reduction
from sctidy.core._artifacts import record_default_reduction
from sctidy.core._threads import single_threaded
from sctidy.core import _registry
from sctidy.core._adata_utils import _native_adata as _native
from sctidy.integration.harmony import _batch, _protected
from sctidy.core._adata_utils import _copy_uns
from sctidy._utils.checks import _mapping
from sctidy.core._adata_utils import _dense, _source_axis as _source
from sctidy._utils.checks import _bool_flag as _bool
from sctidy.core._adata_utils import _target
from sctidy.core.single_cell import _ids, _writable
from sctidy._utils.tidy_table import _metadata_columns as _columns, _rows_by_code

__all__ = ['run_fastmnn']
BATCHELOR_VERSION = core.BATCHELOR_VERSION
_NN_TEXT = {'kmknn': 'exact Euclidean, BiocNeighbors 2.8.0 KmknnParam(); ties in KMKNN index order',
            'exhaustive': 'exact Euclidean, BiocNeighbors 2.8.0 ExhaustiveParam(); ties by lower data index'}
_METHODS = {'expression': f'batchelor_{BATCHELOR_VERSION}_fastmnn_exact_v1',
            'reduction': f'batchelor_{BATCHELOR_VERSION}_reducedmnn_exact_v1'}


def _int(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f'{name} must be a non-bool integer >= {minimum}')
    return int(value)


def _real(value, name, *, positive=True, allow_none=False):
    if value is None and allow_none:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value) \
            or (value <= 0 if positive else value < 0):
        raise ValueError(f'{name} must be a finite {"positive" if positive else "nonnegative"} real'
                         + (' or None' if allow_none else ''))
    return float(value)


def _levels(series):
    """R ``factor(batch)`` levels: categorical levels in order (unused dropped),
    otherwise sorted unique values (C collation; numbers numerically)."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        present = set(series.dropna().tolist())
        return [c for c in series.cat.categories.tolist() if c in present]
    return sorted(pd.unique(series.to_numpy(dtype=object)).tolist())


def _leaf(value, lookup):
    if isinstance(value, (list, tuple)):
        raise TypeError
    if isinstance(value, (bool, np.bool_)):
        raise KeyError(value)
    return lookup[value]


def _merge_tree(merge_order, levels):
    """``.create_tree_predefined``: batch labels, a flat sequence merges
    progressively, nested lists define a tree (binarized as in R)."""
    lookup = {level: i for i, level in enumerate(levels)}

    def convert(node):
        if isinstance(node, (list, tuple)):
            return [convert(child) for child in node]
        return _leaf(node, lookup)
    if isinstance(merge_order, (str, bytes)) or not isinstance(merge_order, (list, tuple)):
        raise ValueError('merge_order must be None or a (nested) sequence of batch labels')
    try:
        tree = core.binarize_tree(convert(merge_order))
    except (KeyError, TypeError):
        raise ValueError("invalid leaf nodes specified in 'merge_order'") from None
    leaves = core.tree_leaves(tree)
    if len(set(leaves)) != len(leaves) or sorted(leaves) != list(range(len(levels))):
        raise ValueError("merge_order must name every batch exactly once (R: invalid leaf nodes "
                         "specified in 'merge_order')")
    return tree


def _tree_text(tree, levels):
    if isinstance(tree, list):
        return '(' + ', '.join(_tree_text(child, levels) for child in tree) + ')'
    return str(levels[tree])


def _representation(adata, reduction):
    use_rep = resolve_reduction(adata, reduction)
    rep = adata.obsm[use_rep]
    if isinstance(rep, pd.DataFrame):
        _columns(rep)
        if not rep.index.equals(adata.obs_names):
            raise ValueError('representation DataFrame must align exactly with obs_names')
        rep = rep.to_numpy(copy=True)
    if not isinstance(rep, np.ndarray) or rep.ndim != 2 or rep.dtype.kind not in 'iuf':
        raise ValueError('representation must be dense 2D real non-bool numeric')
    if rep.shape[0] != adata.n_obs or rep.shape[1] < 1 or not np.isfinite(rep).all():
        raise ValueError('representation must be finite with shape n_obs x positive dim')
    return use_rep, np.array(rep, dtype=np.float64, copy=True)


@single_threaded
def run_fastmnn(data, *, batch_column, source=None, reduction=None, features=None, k=20,
                prop_k=None, cos_norm=True, n_dist=3, n_comps=50, weights=None, merge_order=None,
                auto_merge=False, min_batch_skip=0, correct_all=False, get_variance=False,
                nn_method='kmknn', key_added='X_fastmnn', overwrite=False, inplace=False,
                max_dense_bytes=4294967296):
    """batchelor 1.30.0 ``fastMNN(x, batch)`` or, with ``reduction``, ``reducedMNN``.

    Exactly one input: ``source`` ('X', 'raw' or 'layer:<key>') is the explicit
    log-expression (R ``logcounts``), never counts; or ``reduction`` names an
    existing embedding (e.g. ``'pca'``) that is corrected directly
    (``reducedMNN``: no cosine normalization, no PCA). ``batch_column`` is the
    obs column of R ``batch``; batches are ordered as R ``factor(batch)``
    (categorical levels, else sorted values) and are merged in that order unless
    ``merge_order`` (batch labels; nested lists = tree) or ``auto_merge`` is set.

    ``features=None`` uses the boolean ``var['highly_variable']`` in var order (R
    ``subset.row``; R's own default ``NULL`` = all genes is ``features=var_names``).
    Parameters are the snake_case batchelor arguments with batchelor defaults
    (``n_comps`` = ``d``; ``min_batch_skip=None`` = R ``NA``; ``weights`` as R:
    None, False = cell counts, a batch-label mapping (R named vector) or a nested
    list tree of batch labels). ``nn_method`` is R ``BNPARAM``: ``'kmknn'`` (R
    default ``KmknnParam()``) or ``'exhaustive'`` (``ExhaustiveParam()``); they
    differ only in the order and choice among exactly tied neighbour distances.

    Writes ``obsm[key_added]`` (R ``reducedDim(, "corrected")``, cells in input
    order). With ``source``, the rotation (R ``rowData(, "rotation")``) goes to
    ``varm[key_added + '_rotation']`` (zero rows for unselected genes unless
    ``correct_all``) or, for ``source='raw'``, into the record. A JSON/h5ad-safe
    record (parameters, batch and merge order, per-merge MNN pairs as 0-based obs
    positions, batch.size, skipped, lost.var, optional variance) is written to
    ``uns['sctidy']['integration']['run_fastmnn'][key_added]``. The low-rank
    ``reconstructed`` assay is not materialized (= corrected @ rotation.T).

    Copy by default; ``inplace=True`` writes into and returns the input; existing
    outputs need ``overwrite=True``; nothing is saved. ``restrict``, ``BPPARAM``
    and approximate ``BSPARAM``/``BNPARAM`` (Annoy, HNSW, Vptree) are not ported.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object (same type returned); obs_names must be unique.
    batch_column : required
        Existing obs column (R ``batch``); every batch needs at least two cells.
    source : default None
        Log-expression matrix (``'X'``, ``'raw'`` or ``'layer:<key>'``, R ``logcounts``), never
        counts. Give exactly one of ``source`` and ``reduction``.
    reduction : default None
        Existing embedding name (e.g. ``'pca'``) corrected directly with ``reducedMNN``.
    features : default None
        Unique ordered genes (at least two) present in ``source`` (R ``subset.row``); ``None`` uses
        bool ``var['highly_variable']``. Source mode only.
    k : default 20
        Positive integer number of nearest neighbours for MNN pairs (R ``k``).
    prop_k : default None
        ``None`` or a proportion in (0, 1] of each batch's size used to choose k (R ``prop.k``).
    cos_norm : default True
        Bool; cosine-normalise expression before PCA (R ``cos.norm``). Source mode only.
    n_dist : default 3
        Positive real; tricube bandwidth multiplier on the distance to neighbour ``ceiling(k/2)``
        (R ``n_dist``).
    n_comps : default 50
        Positive integer number of PCs (R ``d``). Source mode only.
    weights : default None
        ``None`` (equal), ``False`` (cell counts), a mapping/Series batch label -> weight, or a
        nested list tree of labels (R ``weights``). Source mode only.
    merge_order : default None
        Batch labels giving the merge order; nested lists form a tree. Cannot be combined with
        ``auto_merge``.
    auto_merge : default False
        Bool; merge the batch pair with most MNN pairs first (R ``auto.merge``).
    min_batch_skip : default 0
        Nonnegative real; merges whose batch-effect magnitude is below it are skipped. ``None``
        disables the check (R ``NA``).
    correct_all : default False
        Bool; also fill rotation rows for genes not in ``features`` (R ``correct.all``). Source
        mode only.
    get_variance : default False
        Bool; record PCA variance explained and total (R ``get.variance``). Source mode only.
    nn_method : default 'kmknn'
        ``'kmknn'`` or ``'exhaustive'`` (R ``BNPARAM``); they differ only among exactly tied
        neighbour distances.
    key_added : default 'X_fastmnn'
        Output obsm key; nonblank, no whitespace or slash, and different from the corrected
        reduction.
    overwrite : default False
        Allow replacing existing outputs.
    inplace : default False
        Modify and return ``data`` instead of an independent copy.
    max_dense_bytes : default 4294967296
        Positive integer memory budget checked before dense matrices are materialised (source
        mode).

    Returns
    -------
    Object of the input type with the corrected embedding in ``obsm[key_added]``, the rotation in
    ``varm[key_added + '_rotation']`` (source mode; stored in the record for ``source='raw'``), and
    a record under ``uns['sctidy']['integration']['run_fastmnn'][key_added]`` (parameters, batch
    and merge order, MNN pairs, lost variance); the corrected embedding becomes the default
    reduction (``uns['sctidy']['defaults']['reduction']``).

    Examples
    --------
    >>> from sctidy.integration.fastmnn import run_fastmnn
    >>> adata = run_fastmnn(adata, batch_column='sample', source='layer:lognorm', k=20, n_comps=50)
    """
    from sctidy.core.tidy_object import sctidy_object
    wrapped = isinstance(data, sctidy_object)
    adata = _native(data)
    for name, value in (('cos_norm', cos_norm), ('auto_merge', auto_merge), ('correct_all', correct_all),
                        ('get_variance', get_variance), ('overwrite', overwrite), ('inplace', inplace)):
        _bool(value, name)
    _writable(adata, not inplace)
    if (source is None) == (reduction is None):
        raise ValueError('give exactly one of source (fastMNN on log-expression) or reduction (reducedMNN)')
    mode = 'expression' if source is not None else 'reduction'
    k = _int(k, 'k')
    prop_k = _real(prop_k, 'prop_k', allow_none=True)
    if prop_k is not None and prop_k > 1:
        raise ValueError('prop_k must be in (0, 1]')
    n_dist = _real(n_dist, 'n_dist')
    if not isinstance(nn_method, str) or nn_method not in core.NN_METHODS:
        raise ValueError(f'nn_method must be one of {core.NN_METHODS}')
    min_batch_skip = _real(min_batch_skip, 'min_batch_skip', positive=False, allow_none=True)
    budget = _int(max_dense_bytes, 'max_dense_bytes')
    if mode == 'reduction':
        changed = [n for n, v, d in (('features', features, None), ('cos_norm', cos_norm, True),
                                     ('n_comps', n_comps, 50), ('weights', weights, None),
                                     ('correct_all', correct_all, False),
                                     ('get_variance', get_variance, False)) if v is not d]
        if changed:
            raise ValueError(f'{changed} only apply to source= (fastMNN); reducedMNN has no PCA step')
    else:
        n_comps = _int(n_comps, 'n_comps')

    if not adata.obs_names.is_unique:
        raise ValueError('obs_names must be unique')
    if not isinstance(batch_column, str) or batch_column not in adata.obs:
        raise ValueError('batch_column must explicitly name an existing obs column')
    series = adata.obs[batch_column]
    _batch(series)
    levels = _levels(series)
    lookup = {level: i for i, level in enumerate(levels)}
    codes = np.array([lookup[v] for v in series.tolist()], dtype=np.intp)
    nb = len(levels)
    cells = _rows_by_code(codes, nb)
    sizes = np.array([len(c) for c in cells])
    if sizes.min() < 2:
        raise ValueError('every batch needs at least two cells (per-batch variances for lost.var)')
    if auto_merge and merge_order is not None:
        raise ValueError('merge_order is ignored by R when auto_merge=True; give only one')
    tree = None if merge_order is None else _merge_tree(merge_order, levels)

    if not isinstance(key_added, str) or not key_added.strip() or any(c.isspace() for c in key_added) \
            or '/' in key_added:
        raise ValueError('key_added must be a nonblank key without whitespace or slash')
    key = key_added
    root = _registry.root(adata, strict=True)
    integration = _registry.section(adata, _registry.INTEGRATION, strict=True)
    records = _mapping(integration.get('run_fastmnn', {}), 'run_fastmnn records')
    rotation_key = f'{key}_rotation'

    use_rep, genes, other, pca = None, None, None, None
    if mode == 'reduction':
        use_rep, x = _representation(adata, reduction)
        if key == use_rep:
            raise ValueError('key_added must differ from the corrected reduction')
    else:
        axis = _source(adata, source)
        if features is None:
            if 'highly_variable' not in adata.var:
                raise ValueError("features=None requires var['highly_variable']; supply features explicitly")
            hvg = adata.var['highly_variable']
            if not pd.api.types.is_bool_dtype(hvg.dtype) or hvg.isna().any():
                raise ValueError("var['highly_variable'] must be boolean without missing values")
            features = adata.var_names[hvg.to_numpy(dtype=bool)]
            features = features[features.isin(axis)]
        if isinstance(features, (str, bytes)):
            raise ValueError('features must be an explicit unique ordered sequence')
        genes = _ids(features, 'features').tolist()
        if len(genes) < 2 or not pd.Index(genes).isin(axis).all():
            raise ValueError('features must contain at least two genes present in source')
        chosen = set(genes)
        other = [g for g in axis if g not in chosen] if correct_all else []
        n = adata.n_obs
        charge = 8 * n * (4 * len(genes) + 3 * len(other) + 4 * min(n, len(genes)) + 6 * n_comps) \
            + 8 * core._KNN_BLOCK * 3
        if charge > budget:
            raise ValueError(f'max_dense_bytes exceeded before materialization: required {charge}')
    in_var = mode == 'expression' and source != 'raw'
    if key in _protected(adata, root) or (mode == 'reduction' and key == use_rep):
        raise ValueError('key_added is a protected source or owned representation')
    exists = [f'obsm {key}'] * (key in adata.obsm) + [f'varm {rotation_key}'] * (in_var and rotation_key in adata.varm) \
        + [f'record {key}'] * (key in records)
    if exists and not overwrite:
        raise ValueError(f'existing output {exists} requires overwrite=True')
    weight_vec = None
    if mode == 'expression':
        weight_vec = core.batch_weights(levels, sizes, weights)
        expr = _dense(adata, source, genes)
        rest = _dense(adata, source, other) if other else None
        if cos_norm:
            # cosineNorm: l2 over subset.row, applied to every corrected gene.
            l2 = np.sqrt(np.sum(expr ** 2, axis=1))
            scale = np.maximum(1e-8, l2)[:, None]
            expr = expr / scale
            if rest is not None:
                rest = rest / scale
        pca = core.multi_batch_pca(expr, codes, nb, n_comps, weight_vec, get_variance=get_variance,
                                   leftovers=rest)
        del expr, rest
        x = pca['pcs']
    corrected, info, lost = core.fast_mnn([x[c] for c in cells], cells, k=k, prop_k=prop_k, ndist=n_dist,
                                          merge_tree=tree, auto_merge=auto_merge,
                                          min_batch_skip=min_batch_skip, nn_method=nn_method)
    if not np.isfinite(corrected).all():
        raise ValueError('nonfinite corrected embedding')

    merges = {}
    for i, m in enumerate(info, 1):
        merges[str(i)] = dict(left=[str(levels[b]) for b in m['left']],
                              right=[str(levels[b]) for b in m['right']],
                              n_pairs=int(len(m['pairs_left'])),
                              pairs_left=[int(v) for v in m['pairs_left']],
                              pairs_right=[int(v) for v in m['pairs_right']],
                              batch_size=None if m['batch_size'] is None else float(m['batch_size']),
                              skipped=bool(m['skipped']))
    config = dict(config_version='1.0', method=_METHODS[mode], batchelor_version=BATCHELOR_VERSION,
                  r_function='fastMNN' if mode == 'expression' else 'reducedMNN', input=mode,
                  batch_column=batch_column, batch_order=[str(v) for v in levels],
                  batch_sizes=[int(v) for v in sizes], key_added=key, k=k,
                  prop_k=prop_k, ndist=n_dist,
                  merge_order=None if tree is None else _tree_text(tree, levels), auto_merge=auto_merge,
                  min_batch_skip=min_batch_skip,
                  nn_method=nn_method, nn=_NN_TEXT[nn_method],
                  merges=merges, lost_var=[[float(v) for v in row] for row in lost])
    rotation = None
    if mode == 'reduction':
        config['use_rep'] = use_rep
    else:
        d = pca['d']
        rotation = pca['rotation']
        config.update(source=source, n_features=len(genes), features=list(genes), cos_norm=cos_norm,
                      n_comps=n_comps, n_comps_used=int(d), weights=[float(w) for w in weight_vec],
                      correct_all=correct_all, get_variance=get_variance, svd='exact (LAPACK dgesdd)',
                      rotation_key=rotation_key if in_var else 'record:rotation')
        if get_variance:
            config['var_explained'] = [float(v) for v in pca['var_explained']]
            config['var_total'] = float(pca['var_total'])
        if correct_all:
            names = list(genes) + list(other)
            rotation = np.vstack([rotation, pca['leftover_rotation']])
        else:
            names = list(genes)
        if in_var:
            full = np.zeros((adata.n_vars, d))
            full[adata.var_names.get_indexer(names)] = rotation
            rotation = full
        else:
            config['rotation'] = [[float(v) for v in row] for row in rotation]
            config['rotation_features'] = names
            rotation = None

    candidate = _copy_uns(root)
    candidate.setdefault(_registry.INTEGRATION, {})['run_fastmnn'] = {**_copy_uns(records), key: config}
    target = _target(adata, not inplace)
    uns = dict(target.uns) if inplace else _copy_uns(adata.uns)
    uns[_registry.ROOT] = candidate
    result = data if inplace else (sctidy_object(target) if wrapped else target)
    target.obsm[key] = corrected
    if rotation is not None:
        target.varm[rotation_key] = rotation
    target.uns = uns
    record_default_reduction(target, key)   # the integrated embedding is the default
    return result
