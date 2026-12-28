"""Bounded reference-only PCA and exact uniform kNN; explicit metadata apply."""
import numbers
from collections.abc import Sequence
from importlib.metadata import version

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from sctidy.core._adata_utils import _native_adata as _native, _candidate
from sctidy.core._adata_utils import _copy_uns
from sctidy.core.tidy_object import sctidy_object, _record, _mapping
from sctidy.core.single_cell import _ids, _validate, set_metadata
from sctidy._utils.tidy_table import _metadata_columns as _columns
from sctidy._utils._matrix import _dense_values
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core._adata_utils import _source_axis as _source, _dense
from sctidy._utils.checks import _positive_int as _integer

_FIELDS = ['winning_label', 'predicted_label', 'vote_support', 'vote_margin', 'assigned']
_KEY = 'sctidy_label_prediction'
_METHOD = 'reference_pca_exact_vote_v1'


def _threshold(value):
    if value is not None and (isinstance(value, (bool, np.bool_)) or
            not isinstance(value, (int, float, np.integer, np.floating)) or
            not np.isfinite(value) or not 0 <= value <= 1):
        raise ValueError('min_support must be None or finite in [0, 1]')
    return None if value is None else float(value)


def _labels(values):
    values = list(values)
    if not values:
        raise ValueError('labels must be nonempty')
    if all(isinstance(x, str) and x.strip() for x in values):
        return 'string', sorted(set(values))
    if all(isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) for x in values):
        return 'integer', sorted(set(int(x) for x in values))
    raise ValueError('labels must be complete homogeneous nonblank strings or non-bool integers')


def _charge(r, q, p, c):
    m = min(r, p)
    return 8 * (8 * (r + q) * p + 8 * m * m + 4 * (r + q) * c + 8 * r + 4 * p + 4 * c)


@single_threaded
def predict_cell_labels(reference, query, *, label_column, reference_source=None,
                        query_source=None, same_scale, scale_description, features=None,
                        n_components=30, n_neighbors=15, min_support=None,
                        max_dense_bytes=268435456, random_seed=42,
                        min_score_margin=None):
    """Return query-ordered votes, not probabilities; neither input is modified.

    min_support and min_score_margin are inclusive vote-fraction thresholds;
    failing either rejects to NA without changing winning_label or raw votes.
    They are not Seurat anchor scores or calibrated probabilities. See
    docs/LABEL_PREDICTION.md for numerical, resource and scientific boundaries.

    Parameters
    ----------
    reference : required
        Reference AnnData or ``sctidy_object`` (in memory).
    query : required
        Query AnnData or ``sctidy_object`` (in memory).
    label_column : required
        Reference ``obs`` column with at least two classes (non-blank strings or integers).
    reference_source : default None
        ``'X'``, ``'layer:<key>'`` or ``'raw'``; real numeric ndarray/CSR/CSC storage. ``None``
        picks the one source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
        (``'layer:lognorm'`` after ``normalize_log1p``); among several the object default
        (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
        Resolved on the reference.
    query_source : default None
        Same choices as ``reference_source``. ``None`` picks the one source registered as
        natural-log1p normalized in ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after
        ``normalize_log1p``); among several the object default (``set_default_source``) chooses,
        otherwise it raises, as it does when there is none. Resolved on the query.
    same_scale : required
        Must be ``True``: caller's declaration that both sources are on the same scale.
    scale_description : required
        Non-blank text describing that scale, stored in provenance.
    features : default None
        Ordered feature IDs present in both sources; ``None`` uses all reference source features
        also in the query source.
    n_components : default 30
        Number of PCA components (at most ``min(n_reference - 1, n_features)``).
    n_neighbors : default 15
        Number of nearest reference cells that vote (at most the number of reference cells).
    min_support : default None
        Optional inclusive threshold in [0, 1] on the winning vote fraction.
    max_dense_bytes : default 268435456
        Preflight budget for dense working arrays; exceeding it raises before materialization.
    random_seed : default 42
        Integer in [0, 2**32 - 1] passed to scikit-learn ``PCA``.
    min_score_margin : default None
        Optional inclusive threshold in [0, 1] on the top-two vote-fraction difference.

    Returns
    -------
    ``DataFrame`` indexed by query ``obs_id`` with ``winning_label``, ``predicted_label``,
    ``vote_support``, ``vote_margin``, ``assigned``; provenance in
    ``attrs['sctidy_label_prediction']``.

    Examples
    --------
    >>> from sctidy.annotation.label_prediction import predict_cell_labels
    >>> predictions = predict_cell_labels(ref, adata, label_column='celltype', reference_source='layer:lognorm', query_source='layer:lognorm', same_scale=True, scale_description='log1p of counts per 10,000', min_support=0.6)
    """
    if same_scale is not True or not isinstance(scale_description, str) or not scale_description.strip():
        raise ValueError('same_scale=True and nonblank scale_description are required')
    a, b = _native(reference), _native(query)
    if not isinstance(label_column, str) or label_column not in a.obs:
        raise ValueError('label_column must name an existing reference obs column')
    domain, classes = _labels(a.obs[label_column])
    if len(classes) < 2:
        raise ValueError('at least two observed classes are required')
    from sctidy.core._sources import LOG1P, resolve_source
    reference_source = resolve_source(a, reference_source, LOG1P)
    query_source = resolve_source(b, query_source, LOG1P)
    ra, qa = _source(a, reference_source), _source(b, query_source)
    if features is None:
        selected = ra[ra.isin(qa)].tolist()
    else:
        if not isinstance(features, (Sequence, pd.Index, np.ndarray)) or isinstance(features, (str, bytes)):
            raise ValueError('features must be an ordered sequence')
        selected = _ids(features, 'features').tolist()
    if not selected or not pd.Index(selected).isin(ra).all() or not pd.Index(selected).isin(qa).all():
        raise ValueError('features must be nonempty and present in both source axes')
    r, q, p = a.n_obs, b.n_obs, len(selected)
    c = _integer(n_components, 'n_components', maximum=min(r - 1, p))
    k = _integer(n_neighbors, 'n_neighbors', maximum=r)
    budget = _integer(max_dense_bytes, 'max_dense_bytes')
    _integer(random_seed, 'random_seed', minimum=0, maximum=2**32 - 1)
    threshold = _threshold(min_support)
    margin_threshold = _mapping_threshold(min_score_margin, 'min_score_margin', 1)
    charge = _charge(r, q, p, c)
    if charge > budget or charge > np.iinfo(np.intp).max:
        raise ValueError(f'max_dense_bytes exceeded before materialization: required {charge}')
    ids = sorted(a.obs_names)
    x, y = _dense(a, reference_source, selected, ids), _dense(b, query_source, selected)
    model = PCA(n_components=c, svd_solver='full', whiten=False,
                random_state=random_seed, copy=True)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        scores = model.fit_transform(x)
        projected = model.transform(y)
    ev = model.explained_variance_
    if (not np.isfinite(ev).all() or not np.isfinite(scores).all() or
            not np.isfinite(projected).all() or not np.isfinite(model.mean_).all() or
            not np.isfinite(model.components_).all() or ev[0] <= 0 or
            np.any(ev <= np.finfo(np.float64).eps * max(r, p) * ev[0])):
        raise ValueError('nonfinite or numerically degenerate reference PCA')
    neighbors = NearestNeighbors(algorithm='brute', metric='euclidean', n_jobs=1).fit(scores)
    codes = {label: i for i, label in enumerate(classes)}
    labels = np.array([codes[v] for v in a.obs.loc[ids, label_column]], dtype=np.intp)
    winners, support, margin = [], [], []
    for row in projected:
        distances, indices = neighbors.kneighbors(row[None, :], n_neighbors=r)
        d, ix = distances[0], indices[0]
        if not np.isfinite(d).all():
            raise ValueError('nonfinite neighbor distances')
        # Sorted reference indices encode canonical cell-ID order, including zeros.
        chosen = ix[np.lexsort((ix, d))[:k]]
        votes = np.bincount(labels[chosen], minlength=len(classes))
        winner = int(np.argmax(votes))
        ranked = np.sort(votes)
        winners.append(classes[winner])
        support.append(float(votes[winner] / k))
        margin.append(float((ranked[-1] - ranked[-2]) / k))
    assigned = np.ones(q, dtype=bool) if threshold is None else np.array(support) >= threshold
    if margin_threshold is not None:
        assigned &= np.array(margin) >= margin_threshold
    dtype = 'string' if domain == 'string' else object
    winning = pd.array(winners, dtype=dtype)
    predicted = pd.array([v if keep else pd.NA for v, keep in zip(winners, assigned)], dtype=dtype)
    result = pd.DataFrame(dict(winning_label=winning, predicted_label=predicted,
                               vote_support=np.array(support, dtype=np.float64),
                               vote_margin=np.array(margin, dtype=np.float64), assigned=assigned),
                          index=pd.Index(b.obs_names, name='obs_id'))
    result.attrs[_KEY] = dict(method=_METHOD, backend='sklearn', backend_version=version('scikit-learn'),
        features=selected, reference_source=reference_source, query_source=query_source,
        same_scale=True, scale_description=scale_description, n_components=c, n_neighbors=k,
        min_support=threshold, max_dense_bytes=budget, random_state=int(random_seed),
        classes=classes, label_domain=domain, resource_charge_bytes=charge)
    result.attrs[_KEY]['min_score_margin'] = margin_threshold
    return result


def _prediction_table(table, a):
    if not isinstance(table, pd.DataFrame):
        raise TypeError('predictions must be a pandas DataFrame')
    if list(table.columns) != _FIELDS or table.index.name != 'obs_id':
        raise ValueError('predictions must have the exact five-column schema and obs_id index')
    ids = _ids(table.index, 'prediction IDs')
    if len(ids) != a.n_obs or not ids.isin(a.obs_names).all():
        raise ValueError('prediction IDs must exactly cover target')
    domain, observed = _labels(table.winning_label)
    provenance = table.attrs.get(_KEY)
    required = {'method', 'backend', 'backend_version', 'features', 'reference_source', 'query_source',
                'same_scale', 'scale_description', 'n_components', 'n_neighbors', 'min_support',
                'max_dense_bytes', 'random_state', 'classes', 'label_domain', 'resource_charge_bytes'}
    if not isinstance(provenance, dict) or set(provenance) not in (required, required | {'min_score_margin'}):
        raise ValueError('malformed prediction provenance')
    z = provenance
    if z['method'] != _METHOD or z['backend'] != 'sklearn' or not isinstance(z['backend_version'], str) or not z['backend_version'].strip():
        raise ValueError('invalid method/backend provenance')
    if z['same_scale'] is not True or not isinstance(z['scale_description'], str) or not z['scale_description'].strip():
        raise ValueError('invalid scale provenance')
    for key in ('reference_source', 'query_source'):
        value = z[key]
        if not isinstance(value, str) or not (value in ('X', 'raw') or (value.startswith('layer:') and value[6:])):
            raise ValueError('invalid source provenance')
    if not isinstance(z['features'], list) or not len(_ids(z['features'], 'provenance features')):
        raise ValueError('invalid feature provenance')
    if not isinstance(z['classes'], list):
        raise ValueError('invalid class provenance')
    class_domain, classes = _labels(z['classes'])
    if class_domain != domain or z['label_domain'] != domain or classes != z['classes'] or len(classes) != len(z['classes']) or len(classes) < 2 or not set(observed).issubset(classes):
        raise ValueError('inconsistent class provenance')
    for key in ('n_components', 'n_neighbors', 'max_dense_bytes', 'resource_charge_bytes'):
        _integer(z[key], key)
    _integer(z['random_state'], 'random_state', 0, 2**32 - 1)
    if z['n_components'] > len(z['features']) or z['resource_charge_bytes'] > z['max_dense_bytes']:
        raise ValueError('inconsistent resource provenance')
    threshold = _threshold(z['min_support'])
    if table.assigned.dtype != np.dtype(bool):
        raise ValueError('assigned must have bool dtype')
    for key in ('vote_support', 'vote_margin'):
        v = table[key]
        if v.dtype != np.dtype('float64') or not np.isfinite(v).all() or not v.between(0, 1).all():
            raise ValueError(f'{key} must be finite float64 in [0,1]')
    if (table.vote_margin > table.vote_support).any():
        raise ValueError('vote_margin exceeds vote_support')
    expected = np.ones(len(table), dtype=bool) if threshold is None else table.vote_support.to_numpy() >= threshold
    margin_threshold = _mapping_threshold(z.get('min_score_margin'), 'min_score_margin', 1)
    if margin_threshold is not None:
        expected &= table.vote_margin.to_numpy() >= margin_threshold
    if not np.array_equal(expected, table.assigned.to_numpy()):
        raise ValueError('assigned is inconsistent with threshold provenance')
    for winner, predicted, keep in zip(table.winning_label, table.predicted_label, table.assigned):
        if keep:
            predicted_domain, _ = _labels([predicted])
            if predicted_domain != domain or predicted != winner:
                raise ValueError('assigned prediction must equal winner in the same label domain')
        elif not pd.api.types.is_scalar(predicted) or not pd.isna(predicted):
            raise ValueError('unassigned prediction must be NA')
    return _copy_uns(table)


@single_threaded
def apply_cell_label_prediction(data, predictions, *, prefix='label_prediction_', overwrite=False, inplace=False):
    """Validate fully, prepare independently, then optionally commit one obs frame.

    Parameters
    ----------
    data : required
        Target AnnData or ``sctidy_object``; prediction IDs must cover its cells exactly.
    predictions : required
        Unmodified result of ``predict_cell_labels`` (including its ``attrs`` provenance).
    prefix : default 'label_prediction_'
        Non-blank prefix for the written columns.
    overwrite : default False
        Bool; required to replace existing destination columns.
    inplace : default False
        Bool; commit the new ``obs`` to ``data`` and return it (views rejected).

    Returns
    -------
    Object of ``data``'s type with the prefixed prediction columns.

    Examples
    --------
    >>> from sctidy.annotation.label_prediction import apply_cell_label_prediction
    >>> adata = apply_cell_label_prediction(adata, predictions, prefix='label_prediction_')
    """
    a = _native(data)
    for name, value in (('overwrite', overwrite), ('inplace', inplace)):
        if not isinstance(value, bool):
            raise TypeError(f'{name} must be bool')
    if inplace and a.is_view:
        raise ValueError('inplace view writes are unsupported')
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError('prefix must be a nonblank string')
    table = _prediction_table(predictions, a)
    names = [prefix + field for field in _FIELDS]
    ident = _mapping(_record(a), 'defaults').get('idents')
    if 'obs_id' in a.obs or any(name in ('obs_id', ident) for name in names):
        raise ValueError('reserved obs_id or active identity destination')
    if not overwrite and any(name in a.obs for name in names):
        raise ValueError('existing destinations require overwrite=True')
    candidate = _candidate(a)
    candidate.obs = _copy_uns(a.obs)
    candidate.var = _copy_uns(a.var)
    table.columns = names
    table.insert(0, 'obs_id', table.index.to_numpy(copy=True))
    # Remove only validated destinations so old categorical constraints cannot
    # coerce the new complete scientific schema during the shared update.
    candidate.obs = candidate.obs.drop(columns=[n for n in names if n in candidate.obs])
    set_metadata(candidate, table, overwrite=False, allow_partial=False, inplace=True)
    candidate.obs = _copy_uns(candidate.obs)
    result = sctidy_object(candidate) if isinstance(data, sctidy_object) else candidate
    if inplace:
        a.obs = candidate.obs
        return data
    return result




# Explicit frozen-reference fit/map API; legacy one-shot policies above are unchanged.
def _mapping_integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _mapping_threshold(value, name, upper=None):
    if value is None:
        return None
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
            or not np.isfinite(value) or value < 0 or (upper is not None and value > upper)):
        raise ValueError(f'{name} must be finite in [0, {upper}]' if upper is not None
                         else f'{name} must be finite and nonnegative')
    return float(value)


def _mapping_guard(limit, *sizes):
    if sum(int(size) for size in sizes) > limit:
        raise ValueError('max_dense_bytes exceeded (conservative working-array bound)')


def _mapping_expression(value, source, genes, expression_scale):
    if expression_scale != 'log_normalized':
        raise ValueError("explicit expression_scale='log_normalized' is required; no normalization is performed")
    a = value.adata if isinstance(value, sctidy_object) else value
    _validate(a)
    if a.isbacked:
        raise ValueError('backed data unsupported; call .to_memory() explicitly')
    if not a.n_obs or not a.n_vars:
        raise ValueError('empty objects unsupported')
    if source == 'X':
        matrix, var = a.X, a.var
    elif source == 'raw' and a.raw is not None:
        matrix, var = a.raw.X, a.raw.var
    elif isinstance(source, str) and source.startswith('layer:') and source[6:] in a.layers:
        matrix, var = a.layers[source[6:]], a.var
    else:
        raise ValueError("source must be X, raw, or an existing layer:<key>")
    axis = _ids(var.index, 'source var_names')
    _columns(var)
    order = axis.get_indexer(genes)
    if (order < 0).any():
        raise ValueError('missing required genes')
    if not isinstance(matrix, np.ndarray) and not sparse.issparse(matrix):
        raise TypeError('expression must be numpy or scipy sparse')
    # Slice genes BEFORE any dense conversion; never densify the full raw axis.
    selected = matrix.tocsr()[:, order] if sparse.issparse(matrix) else matrix[:, order]
    values = selected.data if sparse.issparse(selected) else selected
    if values.dtype.kind not in 'iuf' or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('selected expression must be finite nonnegative real numbers')
    return a, selected


def _mapping_source_scale(a, source, expression_scale, caller):
    """Resolve ``source=None`` (registered log1p source) and ``expression_scale=None`` (its kind)."""
    from sctidy.core._sources import COUNTS, LOG1P, registered_kind, resolve_source
    source = resolve_source(a, source, LOG1P)
    if expression_scale is not None:
        return source, expression_scale
    kind = registered_kind(a, source)
    if kind == LOG1P:
        return source, 'log_normalized'
    if kind == COUNTS:
        raise ValueError(f"{caller}: source {source!r} is registered as raw counts; reference mapping "
                         "needs log-normalized expression and performs no normalization (run "
                         "normalize_log1p and use its layer)")
    state = f'registered as kind={kind!r}' if kind is not None else 'not registered'
    raise ValueError(f"{caller}: expression_scale=None is read from the source registry "
                     f"(uns['sctidy']['sources']), and source {source!r} is {state}; pass "
                     "expression_scale='log_normalized' explicitly if it holds log-normalized values")


def _mapping_dense(matrix):
    return (_dense_values(matrix).astype(np.float64, copy=False) if sparse.issparse(matrix)
            else np.array(matrix, dtype=np.float64, copy=True))


@sctidy_io
@single_threaded
def fit_reference_mapping(reference, *, label_column, source=None, genes, expression_scale=None,
                          n_components=20, random_seed=0, max_dense_bytes=268435456):
    """Fit centered, unscaled full-SVD PCA ONLY on declared reference genes.

    Return a detached dict model, not an AnnData writer or persisted estimator.
    n_components must fit the dimensions and retained nonzero numerical rank.

    Parameters
    ----------
    reference : required
        Reference AnnData or ``sctidy_object`` (in memory, not backed).
    label_column : required
        Reference ``obs`` column with non-missing labels and at least two classes.
    source : default None
        ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite non-negative values. ``None`` picks the
        one source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
        (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose
        ``data`` layer reproduces LogNormalize); among several the object default
        (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
    genes : required
        Non-empty unique gene IDs, all present in the source.
    expression_scale : default None
        Must be ``'log_normalized'``. ``None`` is read from the registered kind of the resolved
        ``source``: ``'log_normalized'`` for a source registered as natural-log1p normalized; a
        source registered as raw counts, with another kind or not registered raises and asks for an
        explicit value (no normalization is performed).
    n_components : default 20
        Number of components; must not exceed ``min(n_cells - 1, n_genes)`` or the numerical rank.
    random_seed : default 0
        Integer in [0, 2**32 - 1] passed to scikit-learn ``PCA``.
    max_dense_bytes : default 268435456
        Conservative working-array budget checked before slicing.

    Returns
    -------
    ``dict`` model with ``kind``, ``genes``, ``mean``, ``components``, ``explained_variance``,
    ``reference_embedding``, ``reference_labels``, ``label_codes``, ``classes``, ``obs`` and
    ``params``.

    Examples
    --------
    >>> from sctidy.annotation.label_prediction import fit_reference_mapping
    >>> reference_model = fit_reference_mapping(ref, label_column='celltype', source='layer:lognorm', genes=list(ref.var_names[ref.var['highly_variable']]), expression_scale='log_normalized', n_components=20)
    """
    genes = _ids(genes, 'genes')
    if not len(genes):
        raise ValueError('genes must be nonempty')
    n_components = _mapping_integer(n_components, 'n_components')
    random_seed = _mapping_integer(random_seed, 'random_seed', 0)
    if random_seed > 2**32 - 1:
        raise ValueError('random_seed must be <= 2**32 - 1')
    limit = _mapping_integer(max_dense_bytes, 'max_dense_bytes')
    # Guard before slicing dense inputs as well as before sparse conversion.
    a = reference.adata if isinstance(reference, sctidy_object) else reference
    _validate(a)
    source, expression_scale = _mapping_source_scale(a, source, expression_scale,
                                                     'fit_reference_mapping')
    n, p = a.n_obs, len(genes)
    _mapping_guard(limit, 8 * (6*n*p + 4*min(n, p)**2 + n*n_components + p*n_components))
    a, matrix = _mapping_expression(reference, source, genes, expression_scale)
    if not isinstance(label_column, str) or label_column not in a.obs:
        raise ValueError('unknown label_column')
    labels = a.obs[label_column]
    if labels.isna().any():
        raise ValueError('missing reference labels')
    try:
        codes, classes = pd.factorize(labels, sort=False)
    except TypeError as exc:
        raise ValueError('labels must be hashable scalar values') from exc
    if len(classes) < 2:
        raise ValueError('at least two observed label classes required')
    if n_components > min(n - 1, p):
        raise ValueError('n_components exceeds centered reference dimensions')
    dense = _mapping_dense(matrix)
    if not np.any(dense != dense[0]):
        raise ValueError('zero variation in selected reference expression')
    pca = PCA(n_components=n_components, svd_solver='full', random_state=random_seed)
    pca.fit(dense)
    tolerance = np.finfo(float).eps * max(n, p) * pca.singular_values_[0]
    if pca.singular_values_[0] == 0 or np.any(pca.singular_values_ <= tolerance):
        raise ValueError('zero variation or degenerate requested PCA dimensions')
    coordinates = pca.transform(dense)
    if not np.isfinite(coordinates).all():
        raise ValueError('nonfinite PCA projection')
    return dict(kind='sctidy_reference_mapping_v1', genes=genes.copy(),
                mean=pca.mean_.copy(), components=pca.components_.copy(),
                explained_variance=pca.explained_variance_.copy(),
                reference_embedding=coordinates.copy(), reference_labels=_copy_uns(labels),
                label_codes=codes.copy(), classes=_copy_uns(pd.Series(classes)),
                obs=_copy_uns(a.obs),
                params=dict(label_column=label_column, source=source, expression_scale=expression_scale,
                            n_components=n_components, seed=random_seed, solver='full', scaling=False,
                            max_dense_bytes=limit))


@sctidy_io
@single_threaded
def map_query_labels(query, *, reference_model, source=None, expression_scale=None, k=15,
                     min_support=None, max_distance=None, batch_size=256,
                     max_dense_bytes=268435456):
    """Project without refitting; uniform voting, ties rejected, row-order distance ties.

    max_distance thresholds the nearest reference distance, not calibrated OOD.
    All k neighbors vote equally, including when one or more distances are zero.

    Parameters
    ----------
    query : required
        Query AnnData or ``sctidy_object`` containing all model genes.
    reference_model : required
        Result dict of ``fit_reference_mapping``.
    source : default None
        ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite non-negative values. ``None`` picks the
        one source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
        (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose
        ``data`` layer reproduces LogNormalize); among several the object default
        (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
    expression_scale : default None
        Must be ``'log_normalized'``. ``None`` is read from the registered kind of the resolved
        ``source``: ``'log_normalized'`` for a source registered as natural-log1p normalized; a
        source registered as raw counts, with another kind or not registered raises and asks for an
        explicit value (no normalization is performed).
    k : default 15
        Number of voting reference neighbours (at most the number of reference cells).
    min_support : default None
        Optional threshold in [0, 1]; winning vote fraction below it gives reason
        ``'low_support'``.
    max_distance : default None
        Optional non-negative threshold on the nearest reference distance; above it gives reason
        ``'max_distance'`` (not calibrated out-of-distribution detection).
    batch_size : default 256
        Number of query cells densified and projected per batch.
    max_dense_bytes : default 268435456
        Conservative working-array budget.

    Returns
    -------
    ``dict`` with ``'predictions'`` (``candidate_label``, ``predicted_label``, ``accepted``,
    ``support``, ``margin``, ``nearest_distance``, ``reason``), ``'query_embedding'``, ``'obs'``,
    ``'genes'`` and ``'params'``.

    Examples
    --------
    >>> from sctidy.annotation.label_prediction import map_query_labels
    >>> mapping = map_query_labels(adata, reference_model=reference_model, source='layer:lognorm', expression_scale='log_normalized', k=15, min_support=0.6)
    """
    m = reference_model
    if not isinstance(m, dict) or m.get('kind') != 'sctidy_reference_mapping_v1':
        raise ValueError('reference_model must be a fitted reference mapping dict')
    k = _mapping_integer(k, 'k')
    batch_size = _mapping_integer(batch_size, 'batch_size')
    limit = _mapping_integer(max_dense_bytes, 'max_dense_bytes')
    min_support = _mapping_threshold(min_support, 'min_support', 1)
    max_distance = _mapping_threshold(max_distance, 'max_distance')
    nref, dims = m['reference_embedding'].shape
    if k > nref:
        raise ValueError('k exceeds reference rows')
    a = query.adata if isinstance(query, sctidy_object) else query
    _validate(a)
    source, expression_scale = _mapping_source_scale(a, source, expression_scale, 'map_query_labels')
    n, p = a.n_obs, len(m['genes'])
    # Include output embedding, selected dense slice, batches and per-row neighbor work.
    _mapping_guard(limit, 8*(n*p + 3*min(n, batch_size)*p + n*dims +
                     4*nref*dims + 8*nref + min(n, batch_size)*dims))
    a, matrix = _mapping_expression(query, source, m['genes'], expression_scale)
    embedding = np.empty((n, dims), dtype=float)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        block = _mapping_dense(matrix[start:stop])
        block -= m['mean']
        embedding[start:stop] = block @ m['components'].T
    if not np.isfinite(embedding).all():
        raise ValueError('nonfinite query projection')
    nn = NearestNeighbors(algorithm='brute', metric='euclidean', n_jobs=1)
    nn.fit(m['reference_embedding'])
    candidates, accepted, supports, margins, nearest, reasons = [], [], [], [], [], []
    codes = m['label_codes']
    for row in embedding:
        # One reference-length vector at a time, never query x reference. Request
        # all neighbors to resolve a k-boundary tie by original reference row.
        distance, index = nn.kneighbors(row.reshape(1, -1), n_neighbors=nref)
        order = np.lexsort((index[0], distance[0]))[:k]
        ids = index[0, order]
        votes = np.bincount(codes[ids], minlength=len(m['classes']))
        ranked = np.sort(votes)[::-1]
        winner = int(np.argmax(votes))
        support = float(ranked[0] / k)
        margin = float((ranked[0] - ranked[1]) / k)
        d = float(distance[0, order[0]])
        reason = ('vote_tie' if ranked[0] == ranked[1] else
                  'low_support' if min_support is not None and support < min_support else
                  'max_distance' if max_distance is not None and d > max_distance else 'accepted')
        candidates.append(winner)
        accepted.append(reason == 'accepted')
        supports.append(support)
        margins.append(margin)
        nearest.append(d)
        reasons.append(reason)
    # Select from the original Series to retain categorical/nullable/mixed types.
    first = [int(np.flatnonzero(codes == code)[0]) for code in candidates]
    candidate = _copy_uns(m['reference_labels'].iloc[first])
    candidate.index = a.obs_names.copy()
    # NumPy integer Series would otherwise turn valid integers into floats on NA.
    predicted = (candidate.astype(object) if candidate.dtype.kind in 'iu'
                 and not isinstance(candidate.dtype, pd.api.extensions.ExtensionDtype)
                 else candidate).where(np.asarray(accepted), pd.NA)
    predictions = pd.DataFrame(index=a.obs_names.copy())
    predictions['candidate_label'] = candidate
    predictions['predicted_label'] = predicted
    predictions['accepted'] = accepted
    predictions['support'] = supports
    predictions['margin'] = margins
    predictions['nearest_distance'] = nearest
    predictions['reason'] = reasons
    return dict(predictions=_copy_uns(predictions), query_embedding=embedding,
                obs=_copy_uns(a.obs), genes=m['genes'].copy(),
                params=dict(source=source, expression_scale=expression_scale, k=k,
                            min_support=min_support, max_distance=max_distance,
                            batch_size=batch_size, max_dense_bytes=limit,
                            distance='euclidean', weights='uniform',
                            distance_ties='reference_row_order', zero_distance='uniform',
                            reference=_copy_uns(m['params'])))
