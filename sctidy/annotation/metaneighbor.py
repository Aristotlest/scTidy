"""MetaNeighbor cell-type replicability across studies with a vendored pyMN backend.

Thin adapter over ``sctidy._vendor.pymn`` (pinned upstream pyMN, gillislab
commit 6a2ef10, MIT; see its NOTICE and SOURCE_MANIFEST.json). The numerics are
those of upstream ``variableGenes``, ``MetaNeighborUS`` and ``topHits``: every
study|label group is scored against every other by neighbour voting on Spearman
correlations over the chosen features, and the AUROC says how well a group's
cells pick out the other group's cells within the test study. MetaNeighbor
compares labels between studies without batch correction; it does not integrate
data or annotate cells.

scTidy conventions are applied here only: ``data``/``*_column``/``source``
parameters, validation before computation, a dense-memory budget, no change to
the input and one returned dict. The external pyMN, bottleneck, matplotlib,
seaborn, upsetplot and networkx are not imported at runtime; an installed pyMN
is a test oracle only. See docs/METANEIGHBOR.md.
"""
import numbers

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy._utils.checks import _positive_integral, _python_bool
from sctidy.core._adata_utils import _source_axis
from sctidy.core._boundary import sctidy_io
from sctidy.core._sources import COUNTS, resolve_source
from sctidy.core._threads import single_threaded
from sctidy.core.single_cell import _validate, get_expression

__all__ = ['run_metaneighbor']

BACKEND = 'vendored pyMN 1.0.0 (gillislab commit 6a2ef10): variableGenes, MetaNeighborUS, topHits'
_TOP_HITS = {'Study_ID|Celltype_1': 'group_1', 'Study_ID|Celltype_2': 'group_2',
             'Mean_AUROC': 'mean_auroc', 'Match_type': 'match_type'}


def _labels(a, column, name):
    if not isinstance(column, str) or column not in a.obs.columns:
        raise ValueError(f'{name} must name an existing obs column')
    values = a.obs[column]
    if values.isna().any():
        raise ValueError(f'obs[{column!r}] must not contain missing values')
    if pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
        raise ValueError(f'obs[{column!r}] must hold labels as strings (categorical or object), '
                         'not numbers or booleans')
    values = values.astype(object).to_numpy()
    if not all(isinstance(v, str) and v.strip() for v in values):
        raise ValueError(f'obs[{column!r}] labels must be nonblank strings')
    return values


def _feature_mask(a, features, source, axis):
    if features is None:
        return None
    if isinstance(features, str):
        if source == 'raw':
            raise ValueError("features as a var column name needs a source on the var axis, not 'raw'")
        if features not in a.var.columns:
            raise ValueError('features must name an existing boolean var column')
        column = a.var[features]
        if not pd.api.types.is_bool_dtype(column) or column.isna().any():
            raise ValueError(f'var[{features!r}] must be boolean without missing values')
        return column.to_numpy(dtype=bool)
    if isinstance(features, (bytes, dict)) or not hasattr(features, '__len__'):
        raise TypeError('features must be None, a boolean var column name or a list of feature IDs')
    features = list(features)
    if not all(isinstance(f, str) and f for f in features):
        raise ValueError('features must be nonempty string feature IDs')
    if len(set(features)) != len(features):
        raise ValueError('features contains duplicate IDs')
    present = set(axis)
    missing = [f for f in features if f not in present]
    if missing:
        raise ValueError(f'{len(missing)} features are not in the source feature axis, '
                         f'e.g. {missing[:5]}')
    return np.asarray(axis.isin(features))


def _finite(matrix):
    values = matrix.data if sparse.issparse(matrix) else matrix
    if not np.isfinite(values).all():
        raise ValueError('selected expression contains nonfinite values')


def _constant_cells(matrix):
    if sparse.issparse(matrix):
        matrix = sparse.csr_matrix(matrix)
        high = matrix.max(axis=1).toarray().ravel()
        low = matrix.min(axis=1).toarray().ravel()
    else:
        high, low = matrix.max(axis=1), matrix.min(axis=1)
    return int(np.sum(high == low))


def _split(groups):
    parts = [str(g).split('|', 1) for g in groups]
    return (np.array([p[0] for p in parts], dtype=object),
            np.array([p[1] for p in parts], dtype=object))


@sctidy_io
@single_threaded
def run_metaneighbor(data, *, study_column, label_column, source=None, features=None,
                     fast_version=True, one_vs_best=False, symmetric_output=True,
                     node_degree_normalization=True, top_hits_threshold=0.95,
                     max_dense_bytes=4294967296):
    """Score how well each cell-type label replicates across studies (unsupervised MetaNeighbor).

    Runs pyMN ``MetaNeighborUS`` on the ``study|label`` groups of one object that holds cells
    from several studies (datasets, batches) on a shared feature axis, then ``topHits``. A high
    AUROC between labels of two studies means their cells resemble each other more than the
    other labels of the test study do. Neither the expression nor the labels are corrected or
    changed; the input is not modified. See docs/METANEIGHBOR.md.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` in memory with all studies concatenated.
    study_column : required
        ``obs`` column of nonblank string study IDs (at least two studies; ``'|'`` not allowed, it
        separates study and label in the output).
    label_column : required
        ``obs`` column of nonblank string cell-type labels, compared across studies.
    source : default None
        Expression: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None`` takes the registered raw
        counts (``'layer:counts'``, else ``X``). MetaNeighborUS ranks the features within each
        cell, so any per-cell monotone normalization gives the same AUROCs; the source matters for
        the variable-gene step (``features=None``), which upstream runs on the matrix it is given.
    features : default None
        ``None`` selects features with pyMN ``variableGenes`` (top quartile of variance within each
        of 10 median-expression bins, in every study, then the intersection). Otherwise a boolean
        ``var`` column name or a list of feature IDs of the source axis (all must exist). At least
        three features are needed; upstream warns below five.
    fast_version : default True
        Bool. ``True`` runs the vectorized approximation (cell-to-centroid correlations; cells
        constant over the features are dropped by upstream). ``False`` builds the exact
        cell-by-cell Spearman network, quadratic in the number of cells. Upstream defaults to
        ``False``; scTidy defaults to the version that scales and allows ``one_vs_best``.
    one_vs_best : default False
        Bool; also compute one-vs-best AUROCs (each train group against its best and second best
        test groups only; other entries are NaN). Needs ``fast_version=True``.
    symmetric_output : default True
        Bool; average the AUROC matrix with its transpose. ``False`` keeps test groups as rows and
        train groups as columns.
    node_degree_normalization : default True
        Bool; normalize votes by node degree, as upstream.
    top_hits_threshold : default 0.95
        Real in [0, 1]; ``topHits`` keeps the best cross-study pairs with AUROC at or above it.
    max_dense_bytes : default 4294967296
        Positive integer bounding the estimated dense working memory before it is allocated.

    Returns
    -------
    ``dict`` with ``'auroc'`` (``DataFrame`` of ``study|label`` groups, one-vs-all AUROCs),
    ``'auroc_one_vs_best'`` (``DataFrame`` or ``None`` when ``one_vs_best=False``), ``'top_hits'``
    (``DataFrame`` with ``group_1``, ``group_2``, ``study_1``, ``label_1``, ``study_2``,
    ``label_2``, ``mean_auroc`` (rounded to 2 decimals as upstream) and ``match_type``
    (``'Reciprocal_top_hit'`` or ``'Above_<threshold>'``)), ``'features'`` (feature IDs used),
    ``'parameters'`` and ``'diagnostics'`` (``group_sizes`` table, cell and feature counts, cells
    constant over the features, the dense-memory estimate and the backend).

    Examples
    --------
    >>> from sctidy.annotation.metaneighbor import run_metaneighbor
    >>> mn = run_metaneighbor(adata, study_column='dataset', label_column='cell_type')
    """
    from sctidy._vendor import pymn

    if not isinstance(data, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _validate(data)
    if data.isbacked:
        raise ValueError('backed AnnData is unsupported; explicitly call to_memory() first')
    if study_column == label_column:
        raise ValueError('study_column and label_column must differ')
    studies = _labels(data, study_column, 'study_column')
    labels = _labels(data, label_column, 'label_column')
    if any('|' in s for s in studies):
        raise ValueError(f"obs[{study_column!r}] study IDs must not contain '|'")
    if len(set(studies)) < 2:
        raise ValueError('MetaNeighbor needs at least two studies')
    fast_version = _python_bool(fast_version, 'fast_version')
    one_vs_best = _python_bool(one_vs_best, 'one_vs_best')
    symmetric_output = _python_bool(symmetric_output, 'symmetric_output')
    node_degree_normalization = _python_bool(node_degree_normalization, 'node_degree_normalization')
    if one_vs_best and not fast_version:
        raise ValueError('one_vs_best needs fast_version=True (as upstream)')
    if (isinstance(top_hits_threshold, (bool, np.bool_)) or
            not isinstance(top_hits_threshold, numbers.Real) or
            not np.isfinite(top_hits_threshold) or not 0 <= top_hits_threshold <= 1):
        raise ValueError('top_hits_threshold must be a finite real in [0, 1]')
    top_hits_threshold = float(top_hits_threshold)
    max_dense_bytes = _positive_integral(max_dense_bytes, 'max_dense_bytes')

    source = resolve_source(data, source, COUNTS)
    axis = _source_axis(data, source)
    mask = _feature_mask(data, features, source, axis)
    n_cells = data.n_obs
    if mask is not None:
        n_features = int(mask.sum())
        if n_features < 3:
            raise ValueError('at least three features are needed')
    else:
        n_features = len(axis)        # upper bound until variableGenes has run
    # Dense copies held at once by upstream (expression, ranks, normalized values; for the
    # exact version also the cell-by-cell network and its ranks).
    estimate = 8 * (3 * n_cells * n_features + (0 if fast_version else 3 * n_cells * n_cells))
    if mask is not None and estimate > max_dense_bytes:
        raise ValueError(f'estimated dense memory {estimate} bytes exceeds max_dense_bytes='
                         f'{max_dense_bytes}; select fewer cells or features, use '
                         'fast_version=True, or raise the budget')

    ids = None if mask is None else list(axis[mask])
    matrix = get_expression(data, source=source, feature_ids=ids, order='original', copy=True).matrix
    _finite(matrix)
    obs = pd.DataFrame({'study': pd.array(studies, dtype=object),
                        'label': pd.array(labels, dtype=object)}, index=data.obs_names.copy())
    inner = ad.AnnData(X=matrix, obs=obs,
                       var=pd.DataFrame(index=pd.Index(axis if mask is None else ids, dtype=object)))
    if mask is None:
        chosen = np.asarray(pymn.variableGenes(inner, study_col='study', return_vect=True), dtype=bool)
        n_features = int(chosen.sum())
        if n_features < 3:
            raise ValueError(f'variableGenes selected {n_features} features shared by all studies; '
                             'at least three are needed (pass features explicitly)')
        estimate = 8 * (3 * n_cells * n_features + (0 if fast_version else 3 * n_cells * n_cells))
        if estimate > max_dense_bytes:
            raise ValueError(f'estimated dense memory {estimate} bytes exceeds max_dense_bytes='
                             f'{max_dense_bytes}; select fewer cells or features, use '
                             'fast_version=True, or raise the budget')
        inner = inner[:, chosen].copy()
    inner.var['highly_variable'] = True
    used = list(inner.var_names)

    options = dict(study_col='study', ct_col='label', var_genes='highly_variable',
                   node_degree_normalization=node_degree_normalization,
                   fast_version=fast_version, save_uns=False)
    # Inputs are finite, so 0/0 only arises for cells constant over the features: upstream
    # turns them into NaN and drops them (fast version); they are counted in diagnostics.
    with np.errstate(divide='ignore', invalid='ignore'):
        auroc = pymn.MetaNeighborUS(inner, symmetric_output=symmetric_output, one_vs_best=False,
                                    **options)
        one_best = None
        if one_vs_best:
            one_best = pymn.MetaNeighborUS(inner, symmetric_output=False, one_vs_best=True,
                                           **options).astype(float)
    hits = pymn.topHits(inner, cell_nv=auroc, save_uns=False, threshold=top_hits_threshold)
    hits = hits.rename(columns=_TOP_HITS).reset_index(drop=True)
    study_1, label_1 = _split(hits['group_1'])
    study_2, label_2 = _split(hits['group_2'])
    for position, (name, values) in enumerate([('study_1', study_1), ('label_1', label_1),
                                               ('study_2', study_2), ('label_2', label_2)]):
        hits.insert(2 + position, name, values)

    sizes = (obs.groupby(['study', 'label'], observed=True).size()
             .rename('n_cells').reset_index())
    return {
        'auroc': auroc,
        'auroc_one_vs_best': one_best,
        'top_hits': hits,
        'features': used,
        'parameters': {
            'study_column': study_column, 'label_column': label_column, 'source': source,
            'features': ('variableGenes' if features is None else
                         f'var[{features!r}]' if isinstance(features, str) else 'list'),
            'fast_version': fast_version, 'one_vs_best': one_vs_best,
            'symmetric_output': symmetric_output,
            'node_degree_normalization': node_degree_normalization,
            'top_hits_threshold': top_hits_threshold, 'max_dense_bytes': int(max_dense_bytes),
            'orientation': ('symmetric (mean of both directions)' if symmetric_output else
                            'rows = test groups, columns = train groups'),
            'interpretation': 'replicability scores between labels; no batch correction or annotation',
        },
        'diagnostics': {
            'group_sizes': sizes, 'n_cells': int(n_cells), 'n_features': len(used),
            'n_constant_cells': _constant_cells(inner.X),
            'constant_cells': ('dropped by the fast version' if fast_version else
                               'kept; their undefined correlations get the lowest network rank'),
            'estimated_dense_bytes': int(estimate), 'backend': BACKEND,
        },
    }
