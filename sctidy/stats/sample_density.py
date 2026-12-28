"""Seurat 6 scSLIDE sample-level workflow (native Python, no R at runtime).

Ports of Seurat 6.0.1: ``NormalizeChiSquared`` (``normalize_chi_squared``),
``SketchData`` / ``SketchDataByGroup`` (``sketch_data`` /
``sketch_data_by_group``), ``QuickCorTest`` (``quick_cor_test``), ``RunPLS``
with ``pls.function = "plsr"`` (``run_pls``), ``ProjectCellEmbeddings``
(LogNormalize, ``scale = TRUE``; ``project_cell_embeddings``), ``FindsmNN``
(``find_sm_nn``), ``FindmmNN`` (``find_mm_nn``), ``GenerateSampleObject``
(``generate_sample_object``) and ``PrepareSampleObject``
(``prepare_sample_object``).  Every function reads its inputs and returns a
new object; nothing is written to the input or to disk.  Mapping, measured
errors, deviations and boundaries: docs/SEURAT6_SAMPLE_LEVEL.md.
"""
from collections.abc import Mapping
import numbers
import re
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy._utils._matrix import _block_rows, _dense_values
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy._utils.checks import _bool_flag as _flag
from sctidy._utils.typing import Data

__all__ = ['normalize_chi_squared', 'sketch_data', 'sketch_data_by_group', 'quick_cor_test',
           'run_pls', 'project_cell_embeddings', 'find_sm_nn', 'find_mm_nn',
           'generate_sample_object', 'prepare_sample_object']


@single_threaded
def normalize_chi_squared(counts):
    """Chi-squared (Pearson residual) normalisation of a raw count table.

    Port of Seurat 6.0.1 ``NormalizeChiSquared.default``::

        E = t(outer(colSums(ct), rowSums(ct)) / sum(ct))
        R = (ct - E) / sqrt(E);  R[is.na(R)] <- 0

    Parameters
    ----------
    counts : pandas.DataFrame, numpy.ndarray or scipy sparse matrix
        Landmark (rows) x sample (columns) raw counts.  Values must be finite,
        non-negative whole numbers (R: ``any(ct < 0) || any(ct != round(ct))``
        raises).  Integer, float or bool-free numeric dtypes are accepted.

    Returns
    -------
    Same container kind, always dense float64: a DataFrame with the input index
    and columns for DataFrame input, otherwise a numpy array (sparse input is
    densified, like R ``as.matrix``).  Entries whose expectation is 0 (empty
    rows/columns or an all-zero table) give 0/0 = NaN in R and are set to 0.

    Notes
    -----
    The input is never modified.  R would fail with an uninformative
    ``missing value where TRUE/FALSE needed`` for NA input; Python rejects
    non-finite values explicitly.

    Examples
    --------
    >>> from sctidy.stats.sample_density import normalize_chi_squared
    >>> residuals = normalize_chi_squared(landmark_counts)
    """
    labels = None
    if isinstance(counts, pd.DataFrame):
        if not all(pd.api.types.is_numeric_dtype(t) and not pd.api.types.is_bool_dtype(t)
                   and not pd.api.types.is_complex_dtype(t)
                   for t in counts.dtypes):
            raise TypeError('counts DataFrame columns must all be non-bool numeric')
        labels = (counts.index.copy(), counts.columns.copy())
        values = counts.to_numpy(dtype=np.float64, copy=True)
    elif sparse.issparse(counts):
        if counts.dtype.kind not in 'iuf':
            raise TypeError('counts must be real non-bool numeric')
        values = _dense_values(counts).astype(np.float64, copy=False)
    elif isinstance(counts, np.ndarray):
        if counts.dtype.kind not in 'iuf':
            raise TypeError('counts must be real non-bool numeric')
        values = np.array(counts, dtype=np.float64, copy=True)
    else:
        raise TypeError('counts must be a pandas DataFrame, numpy ndarray or scipy sparse matrix')
    if values.ndim != 2:
        raise ValueError('counts must be a 2-D landmark x sample matrix')
    if values.size == 0:
        raise ValueError('counts must have at least one row and one column')
    if not np.isfinite(values).all():
        raise ValueError('counts must be finite (NA/NaN/Inf are not raw counts)')
    # Same check and message as Seurat; np.round is half-even, which cannot
    # change the outcome of "x != round(x)" (half-integers fail either way).
    if (values < 0).any() or (values != np.round(values)).any():
        raise ValueError("NormalizeChiSquared() requires raw counts (non-negative whole numbers). "
                         "Please check the 'layer' being used.")
    col_sums = values.sum(axis=0)
    row_sums = values.sum(axis=1)
    total = values.sum()
    with np.errstate(divide='ignore', invalid='ignore'):
        # outer(colSums, rowSums)[j, i] = colSums[j] * rowSums[i]; transposed.
        expected = np.outer(col_sums, row_sums).T / total
        result = (values - expected) / np.sqrt(expected)
    result[np.isnan(result)] = 0.0
    if labels is not None:
        return pd.DataFrame(result, index=labels[0], columns=labels[1])
    return result


# ==========================================================================
# shared validation helpers
# ==========================================================================
_METHODS = ('Uniform', 'LeverageScore')


def _adata(adata):
    from sctidy.core.single_cell import _validate
    _validate(adata)
    return adata


def _log1p_source(adata, source):
    """``source``, or for ``None`` the one source registered as natural-log1p normalized."""
    from sctidy.core._sources import LOG1P, resolve_source
    return resolve_source(adata, source, LOG1P)


def _matrix(adata, source):
    """Cells x features matrix of ``source`` on the main var axis (never copied)."""
    from sctidy.core.single_cell import _source
    from sctidy.core._adata_utils import _same_axis
    _same_axis(adata, source)
    matrix = _source(adata, source)[0]
    if not (isinstance(matrix, np.ndarray) or sparse.issparse(matrix)):
        raise TypeError(f'{source} must be a numpy array or scipy sparse matrix')
    if matrix.ndim != 2 or matrix.dtype.kind not in 'iuf':
        raise ValueError(f'{source} must be a 2-D real non-bool numeric matrix')
    return matrix


def _dense(matrix, rows=None, cols=None):
    """Dense float64 copy of ``matrix[rows][:, cols]``."""
    sub = matrix
    if rows is not None:
        sub = sub[rows]
    if cols is not None:
        sub = sub[:, cols]
    sub = np.asarray(_dense_values(sub), dtype=np.float64)
    if not np.isfinite(sub).all():
        raise ValueError('expression values must be finite')
    return sub


def _int(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{name} must be a non-bool integer >= {minimum}')
    return int(value)


def _real(value, name, low=None, high=None, low_open=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value):
        raise ValueError(f'{name} must be a finite real number')
    value = float(value)
    if low is not None and (value < low or (low_open and value == low)):
        raise ValueError(f'{name} must be {">" if low_open else ">="} {low}')
    if high is not None and value > high:
        raise ValueError(f'{name} must be <= {high}')
    return value


def _names(values, label):
    from sctidy.core.single_cell import _ids
    return _ids(values, label)


def _feature_positions(var_names, features, label='features'):
    features = _names(features, label)
    missing = features.difference(var_names)
    if len(missing):
        raise ValueError(f'{label} not found in var_names: {", ".join(map(str, missing[:5]))}')
    return var_names.get_indexer(features)


def _obs_column(adata, column, label):
    if not isinstance(column, str) or column not in adata.obs.columns:
        raise ValueError(f'{label} must be an existing obs column name')
    return adata.obs[column]


def _c_sorted(values):
    """R ``sort()`` under ``LC_ALL=C`` (byte order) for strings."""
    return sorted(values, key=lambda v: v.encode('utf-8'))


def _factor(series, label, allow_missing=False):
    """R ``as.factor`` levels and per-cell labels (None for missing).

    Categoricals keep their category order (unused categories included, as R
    keeps unused levels); strings are sorted in C-locale order; integer
    columns are sorted numerically and labelled as R ``as.character`` does.
    """
    missing = series.isna().to_numpy()
    if missing.any() and not allow_missing:
        raise ValueError(f'{label} contains missing values')
    if isinstance(series.dtype, pd.CategoricalDtype):
        cats = list(series.cat.categories)
        if not all(isinstance(c, str) for c in cats):
            raise TypeError(f'{label} categories must be strings')
        levels = cats
        labels = np.array([None if m else str(v) for v, m in zip(series.to_numpy(dtype=object), missing)],
                          dtype=object)
    elif pd.api.types.is_bool_dtype(series.dtype):
        raise TypeError(f'{label} must be string, categorical or integer, not bool')
    elif pd.api.types.is_integer_dtype(series.dtype):
        values = series.to_numpy()
        levels = [str(int(v)) for v in sorted({int(v) for v, m in zip(values, missing) if not m})]
        labels = np.array([None if m else str(int(v)) for v, m in zip(values, missing)], dtype=object)
    elif pd.api.types.is_numeric_dtype(series.dtype):
        raise TypeError(f'{label} must be string, categorical or integer (R labels of non-integer '
                        'numeric factors are not reproduced)')
    else:
        values = series.to_numpy(dtype=object)
        if any(not m and not isinstance(v, str) for v, m in zip(values, missing)):
            raise TypeError(f'{label} must be string, categorical or integer')
        labels = np.array([None if m else v for v, m in zip(values, missing)], dtype=object)
        levels = _c_sorted({v for v in labels if v is not None})
    return levels, labels


def _model_matrix(frame, label='response'):
    """R ``model.matrix(~ . + 0, data = frame)``.

    Numeric columns enter as is; the first factor (string or categorical
    column) gets one indicator per level, later factors use treatment
    contrasts (first level dropped).  Factor columns are named
    ``<column><level>`` as in R.
    """
    cols, names = [], []
    first_factor = True
    for name in frame.columns:
        series = frame[name]
        if series.isna().any():
            raise ValueError(f"{label} ('{name}') has NA for {int(series.isna().sum())} cells. "
                             'Please subset to cells with a response first.')
        if pd.api.types.is_bool_dtype(series.dtype):
            raise TypeError(f'{label} column {name!r} is bool; R logical model-matrix coding is not ported')
        if pd.api.types.is_numeric_dtype(series.dtype) and not isinstance(series.dtype, pd.CategoricalDtype):
            cols.append(series.to_numpy(dtype=np.float64))
            names.append(str(name))
            continue
        levels, values = _factor(series, f'{label} column {name!r}')
        use = levels if first_factor else levels[1:]
        if not first_factor and len(levels) < 2:
            raise ValueError(f'{label} column {name!r}: contrasts can be applied only to factors '
                             'with 2 or more levels (R model.matrix error)')
        first_factor = False
        for level in use:
            cols.append((values == level).astype(np.float64))
            names.append(f'{name}{level}')
    return np.column_stack(cols), names


def _response_matrix(adata, response, label='response'):
    """Resolve ``response`` like RunPLS.Seurat / ``.resolve_Y_matrix``."""
    if isinstance(response, str):
        response = [response]
    if isinstance(response, (list, tuple)):
        columns = list(response)
        if not columns or any(not isinstance(c, str) or c not in adata.obs.columns for c in columns):
            raise ValueError(f'{label} names must be existing obs columns')
        if len(set(columns)) != len(columns):
            raise ValueError(f'{label} names must be unique')
        y, names = _model_matrix(adata.obs[columns], label)
    elif isinstance(response, pd.DataFrame):
        if not adata.obs_names.isin(response.index).all() or not response.index.is_unique:
            raise ValueError(f'{label} DataFrame index must be unique and cover all obs_names')
        y, names = _model_matrix(response.loc[adata.obs_names], label)
    elif isinstance(response, np.ndarray):
        if response.dtype.kind not in 'iuf':
            raise TypeError(f'{label} array must be real non-bool numeric')
        y = np.asarray(response, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]
        if y.ndim != 2 or y.shape[0] != adata.n_obs:
            raise ValueError(f'nrow({label}) is {y.shape[0]} but expected {adata.n_obs}')
        if np.isnan(y).any():
            raise ValueError(f'{label} has NA values. Please subset to cells with a response first.')
        names = [f'Y{i + 1}' for i in range(y.shape[1])]
    else:
        raise TypeError(f'{label} must be obs column name(s), a pandas DataFrame or a numeric numpy array')
    if not np.isfinite(y).all():
        raise ValueError(f'{label} must be finite')
    return y, names


def _landmarks(adata, landmarks):
    """Landmark obs names in adata order (Seurat ``Cells(object[[sketch.assay]])``)."""
    if isinstance(landmarks, Mapping) and 'cells' in landmarks:
        landmarks = landmarks['cells']
    names = _names(landmarks, 'landmarks')
    missing = names.difference(adata.obs_names)
    if len(missing):
        raise ValueError(f'landmarks not found in obs_names: {", ".join(map(str, missing[:5]))}')
    mask = adata.obs_names.isin(names)
    return np.flatnonzero(mask)


def _embedding(adata, reduction, dims, label):
    from sctidy.core._api_utils import resolve_reduction
    use_rep = resolve_reduction(adata, reduction, param=label)
    if use_rep not in adata.obsm:
        raise ValueError(f'{label} must be an existing obsm key')
    emb = adata.obsm[use_rep]
    if isinstance(emb, pd.DataFrame):
        if not emb.index.equals(adata.obs_names):
            raise ValueError(f'obsm[{use_rep!r}] DataFrame index must equal obs_names')
        emb = emb.to_numpy()
    if sparse.issparse(emb):
        emb = emb.toarray()
    emb = np.asarray(emb)
    if emb.ndim != 2 or emb.dtype.kind not in 'iuf':
        raise ValueError(f'obsm[{use_rep!r}] must be a 2-D real numeric matrix')
    emb = emb.astype(np.float64)
    if dims is not None:
        if isinstance(dims, (str, bytes)) or not hasattr(dims, '__iter__'):
            raise ValueError('dims must be None or a sequence of 0-based column positions')
        dims = [_int(d, 'dims entry', minimum=0) for d in dims]
        if not dims or max(dims) >= emb.shape[1]:
            raise ValueError(f'dims must be nonempty 0-based positions below {emb.shape[1]}')
        emb = emb[:, dims]
    if not np.isfinite(emb).all():
        raise ValueError(f'obsm[{use_rep!r}] must be finite')
    return emb


# ==========================================================================
# SketchData / SketchDataByGroup
# ==========================================================================
def _layers(adata, layer_column):
    """Seurat split ``data`` layers: [(label, positions in adata order)]."""
    if layer_column is None:
        return [('data', np.arange(adata.n_obs))]
    _, labels = _factor(_obs_column(adata, layer_column, 'layer_column'), 'layer_column')
    out = []
    # SeuratObject split.StdAssay: factor(f, levels = unique(as.character(f))),
    # i.e. layers in order of first appearance, also for categorical input.
    for level in dict.fromkeys(labels):
        pos = np.flatnonzero(labels == level)
        if len(pos):
            out.append((level, pos))
    return out


def _sketch_scores(adata, source, method, features, layers, seed):
    from sctidy.stats._scslide_core import _leverage_with_retry
    if method == 'Uniform':
        if features is not None:
            raise ValueError("features are only used with method='LeverageScore'")
        return np.ones(adata.n_obs)
    if features is None:
        raise ValueError("method='LeverageScore' requires explicit features (Seurat's default is "
                         'VariableFeatures, e.g. the highly variable genes)')
    matrix = _matrix(adata, _log1p_source(adata, source))
    cols = np.sort(_feature_positions(adata.var_names, features))   # LayerData keeps var order
    scores = np.full(adata.n_obs, np.nan)
    for _, pos in layers:
        mat = _dense(matrix, pos, cols).T                   # features x cells, as in R
        scores[pos] = _leverage_with_retry(mat, adata.n_obs, seed)
    return scores


def _method(method):
    if method not in _METHODS:
        raise ValueError(f'method must be one of {_METHODS}')
    return method


def _layer_counts(n_cells, labels):
    """SketchData ``ncells``: scalar, per-layer sequence or {layer: n} mapping."""
    if isinstance(n_cells, Mapping):
        missing = [lab for lab in labels if lab not in n_cells]
        if missing:
            raise ValueError(f'n_cells has no entry for layer(s): {", ".join(missing)}')
        values = [n_cells[lab] for lab in labels]
    elif isinstance(n_cells, (list, tuple, np.ndarray)):
        if len(n_cells) != len(labels):
            raise ValueError('an unnamed n_cells sequence must have one entry per layer')
        values = list(n_cells)
    else:
        values = [n_cells] * len(labels)
    return [_int(v, 'n_cells') for v in values]


@sctidy_io
@single_threaded
def sketch_data(data, *, source=None, n_cells=5000, method='LeverageScore', features=None,
                layer_column=None, random_seed=123):
    """Sketch cells per layer: port of Seurat 6.0.1 ``SketchData``.

    For every layer: ``set.seed(random_seed)``; if the layer has fewer than ``n_cells``
    cells all are kept, otherwise ``sample(cells, n_cells, prob = score)``.
    R's weighted sampler without replacement (``ProbSampleNoReplace`` with its
    heap sort) is reproduced exactly, so ``'Uniform'`` (all scores 1) selects
    the same cells as R.

    Parameters
    ----------
    data : AnnData
        Cells x features object; never modified.
    source : str
        ``'X'``, ``'layer:<key>'`` or ``'raw'`` holding Seurat's ``data`` layer
        (log-normalised expression).  Only read for ``'LeverageScore'``.
    n_cells : int, sequence or mapping
        Cells per layer (R ``ncells``): one int for every layer, a sequence in
        layer order, or ``{layer_label: int}``.
    method : {'LeverageScore', 'Uniform'}
    features : sequence of str or None
        Features for the leverage score (R ``features``; Seurat falls back to
        ``VariableFeatures``, here they must be explicit).  Must be None for
        ``'Uniform'``.  Rows are used in var order, as ``LayerData`` does.
    layer_column : str or None
        obs column that splits the object into Seurat ``data.<level>`` layers,
        ordered by first appearance (as ``split()`` of a Seurat v5 assay).
        ``None`` is a single joined ``data`` layer.
    random_seed : int
        R ``random_seed``.

    Returns
    -------
    dict
        ``cells``: selected obs names in ``data`` order (Seurat's subset
        keeps the object order); ``leverage_score``: Series over all cells
        (1.0 for ``'Uniform'``).  Use ``data[result['cells']]`` to subset.

    Notes
    -----
    Leverage scores for layers with fewer than 7500 cells use the exact SVD
    where R uses ``irlba`` (agreement to about 1e-6 relative, see the doc);
    larger layers use CountSketch + QR + JL with R's random streams.

    Examples
    --------
    >>> from sctidy.stats.sample_density import sketch_data
    >>> sketch = sketch_data(adata, source='layer:lognorm', n_cells=2000, method='LeverageScore', features=hvg_list)
    """
    _adata(data)
    method = _method(method)
    random_seed = _int(random_seed, 'random_seed', minimum=0)
    layers = _layers(data, layer_column)
    counts = _layer_counts(n_cells, [lab for lab, _ in layers])
    scores = _sketch_scores(data, source, method, features, layers, random_seed)
    selected = _select_layers(scores, layers, counts, random_seed)
    return {'cells': data.obs_names[selected].copy(),
            'leverage_score': pd.Series(scores, index=data.obs_names.copy(), name='leverage_score')}


def _select_layers(scores, layers, counts, seed):
    from sctidy._r.random import _RUnif, _sample_prob
    selected = np.zeros(len(scores), dtype=bool)
    for (_, pos), n in zip(layers, counts):
        if len(pos) < n:
            selected[pos] = True
        else:
            selected[pos[_sample_prob(_RUnif(seed), scores[pos], n)]] = True
    return selected


def _group_counts(n_cells, groups):
    """SketchDataByGroup ``ncells`` -> {group: int or {layer: int}}."""
    if isinstance(n_cells, Mapping):
        if not n_cells:
            raise ValueError('n_cells mapping must not be empty')
        nested = any(isinstance(v, Mapping) for v in n_cells.values())
        missing = [g for g in groups if g not in n_cells]
        if nested and missing:
            raise ValueError('If specified as a list, ncells must contain a named entry for every group')
        first = next(iter(n_cells.values()))
        out = {g: (n_cells[g] if g in n_cells else first) for g in groups}
    elif isinstance(n_cells, (list, tuple, np.ndarray)):
        if len(n_cells) == 1:
            out = {g: n_cells[0] for g in groups}
        elif len(n_cells) != len(groups):
            raise ValueError('When ncells is a vector without names, length must match number of groups')
        else:
            out = dict(zip(groups, n_cells))
    else:
        out = {g: n_cells for g in groups}
    for g, v in out.items():
        if isinstance(v, Mapping):
            out[g] = {k: _int(x, 'n_cells') for k, x in v.items()}
        else:
            out[g] = _int(v, 'n_cells')
    return out


@sctidy_io
@single_threaded
def sketch_data_by_group(data, *, source=None, groupby=None, n_cells=1000, method='Uniform',
                         features=None, layer_column=None, min_cells_per_group=10, random_seed=123):
    """Sketch cells within each group: port of Seurat 6.0.1 ``SketchDataByGroup``.

    Groups are the non-missing values of ``groupby`` in order of first
    appearance.  Groups with fewer than ``min_cells_per_group`` cells are kept
    whole.  Otherwise, per layer, ``min(n, cells)`` cells are drawn with
    ``set.seed(random_seed + group_index + layer_index)`` (1-based indices, as R) and
    ``sample(cells, n, prob = score)``; cells with a missing group are never
    selected.  With ``groupby=None`` this is :func:`sketch_data` (R delegates
    to ``SketchData``).

    Parameters
    ----------
    n_cells : int, sequence or mapping
        R ``ncells``.  An int applies to every group; a sequence must have one
        entry per group (first-appearance order) or length 1; a mapping
        ``{group: n}`` fills missing groups with its first value (R named
        vector).  If any mapping value is itself a ``{layer: n}`` mapping, every
        group must be present (R list) and each layer needs an entry.
    method : {'Uniform', 'LeverageScore'}
    features, layer_column, random_seed, source
        As :func:`sketch_data`.
    min_cells_per_group : int
    data : required
        Native AnnData.
    groupby : default None
        ``obs`` column (string, categorical or integer; not bool) defining groups.

    Returns
    -------
    dict with ``cells`` (selected obs names in ``data`` order) and
    ``leverage_score`` (Series over all cells).

    Examples
    --------
    >>> from sctidy.stats.sample_density import sketch_data_by_group
    >>> training = sketch_data_by_group(adata, source='layer:lognorm', groupby='sample', n_cells=500, method='Uniform')
    """
    _adata(data)
    method = _method(method)
    random_seed = _int(random_seed, 'random_seed', minimum=0)
    min_cells_per_group = _int(min_cells_per_group, 'min_cells_per_group', minimum=0)
    if groupby is None:
        return sketch_data(data, source=source, n_cells=n_cells, method=method, features=features,
                           layer_column=layer_column, random_seed=random_seed)
    column = _obs_column(data, groupby, 'groupby')
    if pd.api.types.is_bool_dtype(column.dtype):
        raise TypeError('groupby must be string, categorical or integer, not bool')
    labels = np.array([None if pd.isna(v) else str(v) for v in column.to_numpy(dtype=object)], dtype=object)
    groups = list(dict.fromkeys(v for v in labels if v is not None))
    if not groups:
        raise ValueError('No cells were sampled. Check your grouping variable and ncells parameters.')
    per_group = _group_counts(n_cells, groups)
    layers = _layers(data, layer_column)
    layer_labels = [lab for lab, _ in layers]
    scores = _sketch_scores(data, source, method, features, layers, random_seed)
    from sctidy._r.random import _RUnif, _sample_prob
    selected = np.zeros(data.n_obs, dtype=bool)
    in_layer = np.empty(data.n_obs, dtype=np.int64)
    for li, (_, pos) in enumerate(layers):
        in_layer[pos] = li
    for gi, group in enumerate(groups, start=1):
        gpos = np.flatnonzero(labels == group)
        if len(gpos) < min_cells_per_group:
            selected[gpos] = True
            continue
        n_group = per_group[group]
        for li, layer in enumerate(layer_labels, start=1):
            cells = gpos[in_layer[gpos] == li - 1]
            if not len(cells):
                continue
            if isinstance(n_group, Mapping):
                if layer not in n_group:
                    raise ValueError(f"Please specify ncells for group '{group}' in layer '{layer}'")
                n = n_group[layer]
            else:
                n = n_group
            n = min(n, len(cells))
            if len(cells) <= n:
                selected[cells] = True
            else:
                selected[cells[_sample_prob(_RUnif(random_seed + gi + li), scores[cells], n)]] = True
    return {'cells': data.obs_names[selected].copy(),
            'leverage_score': pd.Series(scores, index=data.obs_names.copy(), name='leverage_score')}


# ==========================================================================
# QuickCorTest
# ==========================================================================
def _r_order_desc(values):
    """R ``order(x, decreasing = TRUE)``: stable, NA last."""
    nan = np.isnan(values)
    key = np.where(nan, np.inf, -values)
    return np.argsort(key, kind='stable')


@sctidy_io
@single_threaded
def quick_cor_test(data, *, source=None, response, groupby=None, cor_cutoff=None, top_prop=0.01,
                   min_pct=0.1, min_cells=100):
    """Genes most correlated with one response: port of Seurat 6.0.1 ``QuickCorTest``.

    Per group with at least ``min_cells`` cells, the response is dummy coded
    (``model.matrix(~ . + 0)``; constant columns dropped), genes detected in
    at least ``min_pct * n`` cells are kept, and Pearson correlations are
    computed from cross-products exactly as Seurat's ``CorFromCrossprod``.
    A single response column keeps the ``ceil(top_prop * n_genes)`` largest
    ``|r|`` (R ``order``: stable, NA last), intersected with ``|r| >=
    cor_cutoff`` when given; several columns take the union of each column's
    selection, sorted by gene position.

    Parameters
    ----------
    source : str
        Seurat ``data`` layer (log-normalised).  "Detected" counts stored
        entries for sparse input (Seurat reuses the dgCMatrix pattern) and
        positive values for dense input.
    response : str
        One obs column (R ``Y``): numeric, string or categorical.  Missing
        values raise.
    groupby : str or None
        obs column of groups, in R ``Idents`` order: categories that occur (in
        category order) for categoricals, otherwise order of first
        appearance.  Missing labels raise (R would form an ``"NA"`` group).
        ``None`` is one group ``'all'``.
        R silently falls back to ``'all'`` for a name that is not a metadata
        column; here an unknown column raises.
    cor_cutoff : float or None
    top_prop : float or None
        In (0, 1]; at least one of ``top_prop`` / ``cor_cutoff`` is required.
    min_pct : float
    min_cells : int
    data : required
        Native AnnData.

    Returns
    -------
    dict
        ``features``: union over groups in group order (R ``unlist = TRUE``);
        ``features_by_group``: ``{group: list or None}`` (None = skipped, R
        ``unlist = FALSE``); ``correlations``: ``{group: DataFrame}``
        (responses x genes passing ``min_pct``; NaN where R reports NA).

    Examples
    --------
    >>> from sctidy.stats.sample_density import quick_cor_test
    >>> cor_res = quick_cor_test(adata, source='layer:lognorm', response='condition', groupby='celltype', top_prop=0.01)
    """
    _adata(data)
    if not isinstance(response, str):
        raise ValueError("When setting 'Y', one and only one variable is allowed.")
    _obs_column(data, response, 'response')
    if cor_cutoff is None and top_prop is None:
        raise ValueError("Must provide at least one of 'top_prop' and 'cor_cutoff'.")
    if cor_cutoff is not None:
        cor_cutoff = _real(cor_cutoff, 'cor_cutoff', low=0)
    if top_prop is not None:
        top_prop = _real(top_prop, 'top_prop', low=0, high=1, low_open=True)
    min_pct = _real(min_pct, 'min_pct', low=0, high=1)
    min_cells = _int(min_cells, 'min_cells', minimum=2)
    matrix = _matrix(data, _log1p_source(data, source))
    y_all, y_names = _model_matrix(data.obs[[response]], 'Y')
    if groupby is None:
        groups = {'all': np.arange(data.n_obs)}
    else:
        column = _obs_column(data, groupby, 'groupby')
        levels, labels = _factor(column, 'groupby')
        # Idents<- + CellsByIdentities: factor levels that occur, otherwise
        # values in order of first appearance (not sorted).
        present = set(labels)
        if isinstance(column.dtype, pd.CategoricalDtype):
            levels = [lev for lev in levels if lev in present]
        else:
            levels = list(dict.fromkeys(labels))
        groups = {level: np.flatnonzero(labels == level) for level in levels}
    var_names = data.var_names
    by_group, correlations = {}, {}
    for group, idx in groups.items():
        by_group[group] = None
        if len(idx) < min_cells:
            continue
        y = y_all[idx]
        keep = np.array([len(np.unique(y[:, j])) > 1 for j in range(y.shape[1])], dtype=bool)
        if not keep.any():
            continue
        y = y[:, keep]
        names = [nm for nm, k in zip(y_names, keep) if k]
        n = len(idx)
        sub = matrix[idx]
        if sparse.issparse(sub):
            sub = sparse.csc_matrix(sub, dtype=np.float64, copy=True)
            sub.sum_duplicates()
            # Cells with a positive value, as the dense branch (stored zeros do not count).
            columns = np.repeat(np.arange(sub.shape[1]), np.diff(sub.indptr))
            nonzero = np.bincount(columns[sub.data > 0], minlength=sub.shape[1])
            total = np.asarray(sub.sum(axis=0)).ravel()
            sumsq = np.asarray(sub.multiply(sub).sum(axis=0)).ravel()
            xy = np.asarray(sub.T @ y)
        else:
            sub = np.asarray(sub, dtype=np.float64)
            nonzero = (sub > 0).sum(axis=0)
            total = sub.sum(axis=0)
            sumsq = (sub * sub).sum(axis=0)
            xy = sub.T @ y
        mean = total / n
        sd = np.sqrt(np.maximum((sumsq - n * mean ** 2) / (n - 1), 0))
        rows = nonzero >= min_pct * n
        y_mean = y.mean(axis=0)
        y_sd = y.std(axis=0, ddof=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            cov = (xy[rows] - n * np.outer(mean[rows], y_mean)) / (n - 1)
            cor = (cov / np.outer(sd[rows], y_sd)).T
        cor[~np.isfinite(cor)] = np.nan
        feats = var_names[rows]
        correlations[group] = pd.DataFrame(cor, index=names, columns=feats.copy())
        absr = np.abs(cor)
        if cor.shape[0] == 1:
            a = absr[0]
            if top_prop is None:
                pick = np.arange(len(a))
            else:
                pick = _r_order_desc(a)[:int(np.ceil(top_prop * len(a)))]
            if cor_cutoff is not None:
                ok = np.zeros(len(a), dtype=bool)
                ok[np.flatnonzero(a >= cor_cutoff)] = True     # NaN comparisons are False
                pick = pick[ok[pick]]
        else:
            chosen = []
            n_top = int(np.ceil(top_prop * cor.shape[1])) if top_prop is not None else None
            for a in absr:
                hit = np.flatnonzero(a >= cor_cutoff) if cor_cutoff is not None else None
                if top_prop is None:
                    chosen.append(hit)
                    continue
                top = _r_order_desc(a)[:n_top]
                chosen.append(top if hit is None else top[np.isin(top, hit)])
            pick = np.unique(np.concatenate(chosen)) if chosen else np.array([], dtype=np.int64)
        by_group[group] = list(feats[pick])
    union = []
    seen = set()
    for genes in by_group.values():
        for g in genes or ():
            if g not in seen:
                seen.add(g)
                union.append(g)
    return {'features': union, 'features_by_group': by_group, 'correlations': correlations}


# ==========================================================================
# RunPLS (pls.function = "plsr", kernelpls)
# ==========================================================================
@sctidy_io
@single_threaded
def run_pls(data, *, source=None, response, features=None, n_comps=20, method='plsr'):
    """Partial least squares reduction: port of Seurat 6.0.1 ``RunPLS`` (``plsr``).

    Fits ``pls::plsr(Y ~ X, ncomp, validation = "none")`` with the default
    ``kernelpls`` algorithm (X and Y centred, not scaled) on the cells x
    features matrix ``source``.  Like Seurat's ``PrepDR5``, requested features
    missing from the source are dropped with a warning and features with zero
    variance (n - 1) are dropped with a warning.

    Parameters
    ----------
    source : str or None, default None
        Seurat's ``scale.data`` equivalent (the scaled matrix).  ``None`` uses
        ``'layer:scaled'`` and raises when that layer is absent.  Must be dense:
        R ``RunPLS`` rejects in-memory sparse matrices.  The CSR layer written
        by ``scale_data(mask_var=...)`` is accepted as its exact dense
        equivalent (only the requested features are densified).
    response : str, sequence of str, pandas.DataFrame or numpy.ndarray
        R ``Y``.  obs column names or a DataFrame (index covering obs_names)
        are coded by ``model.matrix(~ . + 0)``: numeric columns as is, the first
        string/categorical column with one indicator per level, later ones
        with treatment contrasts.  A numeric array (n_obs or n_obs x q) is used
        directly.  Missing values raise.
    features : sequence of str or None
        Seurat ``features`` (default ``VariableFeatures``); ``None`` uses every
        source feature.
    n_comps : int
        Seurat ``ncomp``; capped at ``n_obs`` as Seurat does, then pls requires
        ``n_comps <= min(n_obs - 1, n_features)``.
    method : {'plsr'}
        ``'cppls'`` (``Y.add``) and ``'spls'`` (``eta``) are not ported and
        raise ``NotImplementedError``.
    data : required
        Native AnnData.

    Returns
    -------
    dict
        ``scores`` (cells x ``pls_k``; Seurat cell embeddings),
        ``projection`` (features x ``pls_k``; Seurat feature loadings),
        ``loadings`` (pls X loadings P), ``stdev`` (pls ``Xvar``, Seurat
        ``stdev``), ``x_total_var``, ``R2`` and ``RMSEP`` (responses x
        ``['(Intercept)', '1 comps', ...]``, training estimates as
        ``pls::R2`` / ``pls::RMSEP``), ``response`` (the coded Y as a
        DataFrame) and ``features`` (features used, in request order).

    Notes
    -----
    With one response column the result has R's signs exactly.  With several
    columns the sign of each component's weight vector is not fixed by the
    method; here each component is signed so that the largest-magnitude entry
    of ``S'w`` (S the deflated ``X'Y``, w the unit weight vector) is positive,
    which can flip ``scores``, ``projection`` and ``loadings`` of that component
    together relative to pls (R2/RMSEP and fitted values are unaffected).  The
    kernel PLS solver is a clean-room implementation (sctidy._r.kernel_pls, Dayal
    & MacGregor 1997, algorithm 1) checked against pls 2.9.0 as a black box.

    Examples
    --------
    >>> from sctidy.stats.sample_density import run_pls
    >>> pls_res = run_pls(adata, source='layer:scaled', response='condition', n_comps=10)
    """
    from sctidy._r.kernel_pls import kernel_pls, pls_r2_rmsep
    from sctidy.stats._scslide_core import _row_var
    from sctidy.core._adata_utils import _selected_csr_columns, _selected_csr_dense
    _adata(data)
    if method in ('cppls', 'spls'):
        raise NotImplementedError(f"RunPLS pls.function = '{method}' is not ported; only 'plsr' "
                                  '(kernelpls) is available')
    if method != 'plsr':
        raise ValueError("method must be 'plsr'")
    n_comps = _int(n_comps, 'n_comps')
    from sctidy.core._sources import resolve_scaled_source
    source = resolve_scaled_source(data, source, caller='run_pls')
    matrix = _matrix(data, source)
    scaled_columns = _selected_csr_columns(matrix)
    if sparse.issparse(matrix) and scaled_columns is None:
        raise TypeError('RunPLS does not support sparse in-memory matrices; pass the dense scaled matrix')
    var_names = data.var_names
    if features is None:
        requested = list(var_names)
    else:
        requested = list(_names(features, 'features'))
        absent = [f for f in requested if f not in var_names]
        if absent:
            warnings.warn(f'The following features were not available: {", ".join(absent)}.',
                          UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        requested = [f for f in requested if f in var_names]
    if not requested:
        raise ValueError('features are not found')
    cols = var_names.get_indexer(requested)
    if scaled_columns is None:
        x = _dense(matrix, None, cols)
    else:
        # Same values and F layout as dense ``scaled[:, cols]``.
        x = _dense(_selected_csr_dense(matrix, scaled_columns, cols, order='F'))
    var = _row_var(x.T) if x.shape[0] > 1 else np.zeros(len(cols))
    keep = var > 0
    if not keep.any():
        raise ValueError('None of the requested features have any variance')
    if not keep.all():
        dropped = [f for f, k in zip(requested, keep) if not k]
        warnings.warn(f'The following {len(dropped)} features requested have zero variance; running '
                      f'reduction without them: {", ".join(dropped)}', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    x = x[:, keep]
    used = [f for f, k in zip(requested, keep) if k]
    y, y_names = _response_matrix(data, response, 'Y')
    n_comps = min(n_comps, data.n_obs)
    if n_comps > min(data.n_obs - 1, x.shape[1]):
        raise ValueError('Invalid number of components, ncomp (pls requires ncomp <= '
                         'min(n_obs - 1, n_features))')
    fit = kernel_pls(x, y, n_comps)
    r2, rmsep = pls_r2_rmsep(y, fit['fitted'])
    comps = [f'pls_{i + 1}' for i in range(n_comps)]
    model = ['(Intercept)'] + [f'{i + 1} comps' for i in range(n_comps)]
    obs = data.obs_names.copy()
    return {'scores': pd.DataFrame(fit['scores'], index=obs, columns=comps),
            'projection': pd.DataFrame(fit['projection'], index=pd.Index(used), columns=comps),
            'loadings': pd.DataFrame(fit['loadings'], index=pd.Index(used), columns=comps),
            'stdev': fit['x_var'].copy(),
            'x_total_var': fit['x_total_var'],
            'R2': pd.DataFrame(r2, index=y_names, columns=model),
            'RMSEP': pd.DataFrame(rmsep, index=y_names, columns=model),
            'response': pd.DataFrame(y, index=obs.copy(), columns=y_names),
            'features': used}


@sctidy_io
@single_threaded
def project_cell_embeddings(query, reference, *, query_source=None, reference_source=None, loadings,
                            n_comps=None):
    """Project cells onto feature loadings: Seurat 6.0.1 ``ProjectCellEmbeddings``.

    LogNormalize path with ``scale = TRUE``: features are the loadings rows
    present in the reference; each is centred by the reference mean and
    scaled by the reference standard deviation (n - 1; 0 or NA -> 1), values
    are clipped above at 10 only (``FastSparseRowScaleWithKnownStats``), and
    the projection is ``scaled_query @ loadings[features, :n_comps]``.

    Parameters
    ----------
    query, reference : AnnData
        Cells to project and the training cells (e.g. ``adata`` and
        ``adata[training_cells]``).  Neither is modified.
    query_source, reference_source : str
        Their Seurat ``data`` layers (log-normalised).
    loadings : pandas.DataFrame
        Features x components (``run_pls(...)['projection']``).
    n_comps : int or None
        Leading components to use (R ``dims = 1:ncomp``); None uses all.

    Returns
    -------
    pandas.DataFrame
        query cells x components, columns named as ``loadings``.

    Examples
    --------
    >>> from sctidy.stats.sample_density import project_cell_embeddings
    >>> embedding = project_cell_embeddings(adata, training_adata, query_source='layer:lognorm', reference_source='layer:lognorm', loadings=pls_res['projection'])
    """
    _adata(query)
    _adata(reference)
    query_source = _log1p_source(query, query_source)
    reference_source = _log1p_source(reference, reference_source)
    if not isinstance(loadings, pd.DataFrame) or not loadings.index.is_unique:
        raise TypeError('loadings must be a DataFrame with unique feature index')
    if n_comps is None:
        n_comps = loadings.shape[1]
    n_comps = _int(n_comps, 'n_comps')
    if n_comps > loadings.shape[1]:
        raise ValueError('n_comps exceeds the number of loading columns')
    features = [f for f in loadings.index if f in reference.var_names]
    if not features:
        raise ValueError('no loading features are present in the reference')
    absent = [f for f in features if f not in query.var_names]
    if absent:
        raise ValueError(f'loading features missing from the query: {", ".join(absent[:5])}')
    from sctidy.stats._scslide_core import _row_var, _scale_known
    ref = _matrix(reference, reference_source)
    cols = reference.var_names.get_indexer(features)
    mean = np.empty(len(features))
    sd = np.full(len(features), np.nan)
    width = _block_rows(ref.shape[0], buffers=3)
    for start in range(0, len(cols), width):
        part = slice(start, start + width)
        block = _dense(ref, None, cols[part])
        mean[part] = block.mean(axis=0)
        if ref.shape[0] > 1:
            sd[part] = np.sqrt(_row_var(block.T))
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    mean[~np.isfinite(mean)] = 1.0
    qry = _matrix(query, query_source)
    cols = query.var_names.get_indexer(features)
    load = loadings.loc[features].iloc[:, :n_comps]
    load_values = load.to_numpy(dtype=np.float64)
    projected = np.empty((qry.shape[0], len(load.columns)))
    step = _block_rows(len(cols), buffers=3)
    for start in range(0, len(projected), step):
        part = slice(start, start + step)
        scaled = _scale_known(_dense(qry, part, cols), mean, sd)
        projected[part] = scaled @ load_values
    return pd.DataFrame(projected, index=query.obs_names.copy(), columns=load.columns.copy())


# ==========================================================================
# FindsmNN / FindmmNN
# ==========================================================================
@sctidy_io
@single_threaded
def find_sm_nn(data, *, reduction, landmarks, dims=None, k_nn=20, l2_norm=True):
    """Landmark neighbours of every cell in one embedding: Seurat 6.0.1 ``FindsmNN``.

    Exact Euclidean kNN (as R ``nn.method = 'rann'``) from all cells (query)
    to the landmark cells (reference), after row L2 normalisation when
    ``l2_norm``.  R's default ``nn.method = 'annoy'`` is approximate and is
    not reproduced.

    Parameters
    ----------
    reduction : str
        Reduction name such as ``'pca'`` (R ``reduction``); reads ``obsm['X_pca']``.
    landmarks : sequence of str or dict
        Landmark obs names (or a sketch result dict with ``cells``); used in
        ``data`` order.
    dims : sequence of int or None
        0-based embedding columns (R ``dims`` minus one); None uses all.
    k_nn : int
        Neighbours per cell (> 2).  Like ``FindNeighbors``, if there are fewer
        landmarks than ``k_nn`` it becomes ``n_landmarks - 1`` with a warning.
    l2_norm : bool
    data : required
        Native AnnData.

    Returns
    -------
    dict
        ``indices`` (n_obs x k, 0-based positions in ``landmarks``),
        ``distances``, ``cells`` (obs names, the query), ``landmarks`` (landmark
        obs names in data order).

    Examples
    --------
    >>> from sctidy.stats.sample_density import find_sm_nn
    >>> neighbors = find_sm_nn(adata, reduction='pca', landmarks=landmark_sketch, k_nn=20)
    """
    from sctidy.stats._scslide_core import _knn, _l2norm
    _adata(data)
    k_nn = _int(k_nn, 'k_nn')
    if k_nn <= 2:
        raise ValueError('k.nn must be a integer larger than 1.')
    l2_norm = _flag(l2_norm, 'l2_norm')
    lm = _landmarks(data, landmarks)
    emb = _embedding(data, reduction, dims, 'reduction')
    if len(lm) < k_nn:
        warnings.warn('k.param set larger than number of cells. Setting k.param to number of cells - 1.',
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        k_nn = len(lm) - 1
        if k_nn < 1:
            raise ValueError('at least two landmarks are required')
    if l2_norm:
        emb = _l2norm(emb)
    idx, dist = _knn(emb[lm], emb, k_nn)
    return {'indices': idx, 'distances': dist, 'cells': data.obs_names.copy(),
            'landmarks': data.obs_names[lm].copy()}


@sctidy_io
@single_threaded
def find_mm_nn(data, *, reductions, landmarks, dims=None, k_nn=20, knn_range=200, l2_norm=True,
               fix_wnn_weights=None):
    """Weighted multimodal landmark neighbours: Seurat 6.0.1 ``FindmmNN``.

    ``FindModalityWeights`` (``snn.far.nn = FALSE``, ``sigma.idx = k``) on all
    cells, then ``MultiModalNN`` from all cells (query) to the landmarks, with
    ``k = max(20, k_nn)`` as in R.  R hard-codes Annoy (approximate) for every
    kNN search in both steps; exact kNN is used here (R oracles force RANN).

    Parameters
    ----------
    reductions : sequence of str
        Reduction names, one per modality (R ``reduction.list``; at least two).
    landmarks : sequence of str or dict
        Landmark obs names (used in data order).
    dims : sequence or None
        Per-modality 0-based column positions (None entries use all columns);
        None uses all columns of every modality.
    k_nn : int
        > 2; the result has ``max(20, k_nn)`` neighbours per cell.
    knn_range : int
        Per-modality candidate neighbours; capped at the number of landmarks
        with a warning, and must be at least ``max(20, k_nn)`` (stricter than
        R, which only fails when the candidate union is smaller than k).
    l2_norm : bool
    fix_wnn_weights : sequence of float or None
        One preset weight per modality (R ``fix.wnn.weights``); None computes
        WNN weights.
    data : required
        Native AnnData.

    Returns
    -------
    dict
        ``indices`` / ``distances`` (n_obs x k; indices are 0-based landmark
        positions; distance is ``sqrt(clip((1 - joint_affinity) / 2, 0, 1))``),
        ``cells``, ``landmarks``, and per-modality DataFrames ``weights``,
        ``sigma`` and ``nearest_dist`` (cells x ``reductions``).

    Examples
    --------
    >>> from sctidy.stats.sample_density import find_mm_nn
    >>> neighbors = find_mm_nn(adata, reductions=['pca', 'pls'], landmarks=landmark_sketch, k_nn=20, fix_wnn_weights=[0.5, 0.5])
    """
    from sctidy.stats._scslide_core import _modality_weights, _multimodal_nn
    _adata(data)
    if isinstance(reductions, str) or not isinstance(reductions, (list, tuple)) or len(reductions) < 2:
        raise ValueError('reductions must be a list of at least two reduction names')
    if len(set(reductions)) != len(reductions):
        raise ValueError('reductions must be unique')
    k_nn = _int(k_nn, 'k_nn')
    if k_nn <= 2:
        raise ValueError('k.nn must be a integer larger than 1.')
    knn_range = _int(knn_range, 'knn_range')
    l2_norm = _flag(l2_norm, 'l2_norm')
    if dims is None:
        dims = [None] * len(reductions)
    if not isinstance(dims, (list, tuple)) or len(dims) != len(reductions):
        raise ValueError('dims must be None or one entry per reductions')
    embeddings = [_embedding(data, rep, d, 'reductions entry') for rep, d in zip(reductions, dims)]
    if fix_wnn_weights is not None:
        if (isinstance(fix_wnn_weights, (str, bytes)) or not hasattr(fix_wnn_weights, '__len__')
                or len(fix_wnn_weights) != len(reductions)):
            raise ValueError('Please make sure the fix.wnn.weights is correctly specified! It should have '
                             'the same length as your reduction.list.')
        fix_wnn_weights = [_real(w, 'fix_wnn_weights entry', low=0) for w in fix_wnn_weights]
    k = max(20, k_nn)
    if data.n_obs <= k:
        raise ValueError(f'at least {k + 1} cells are required for the self-query kNN')
    lm = _landmarks(data, landmarks)
    mw = _modality_weights(embeddings, k, l2_norm, fix_wnn_weights)
    if knn_range > len(lm):
        knn_range = len(lm)
        warnings.warn('The number of knn.range is exceeding the number of available landmarks. '
                      f'Resetting it to length(landmarks) = {len(lm)}', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if knn_range < k:
        raise ValueError(f'knn_range ({knn_range}) must be at least max(20, k_nn) = {k}; with fewer '
                         'candidates than k R returns NA neighbours')
    idx, dist = _multimodal_nn([e[lm] for e in embeddings], embeddings, mw['weights'], mw['sigma'],
                               mw['nearest_dist'], k, knn_range, l2_norm)
    obs = data.obs_names
    cols = list(reductions)
    return {'indices': idx, 'distances': dist, 'cells': obs.copy(), 'landmarks': obs[lm].copy(),
            'weights': pd.DataFrame(np.column_stack(mw['weights']), index=obs.copy(), columns=cols),
            'sigma': pd.DataFrame(np.column_stack(mw['sigma']), index=obs.copy(), columns=cols),
            'nearest_dist': pd.DataFrame(np.column_stack(mw['nearest_dist']), index=obs.copy(),
                                         columns=cols)}


# ==========================================================================
# GenerateSampleObject
# ==========================================================================
def _neighbor_result(neighbors):
    if not isinstance(neighbors, Mapping) or not {'indices', 'cells', 'landmarks'} <= set(neighbors):
        raise TypeError("neighbors must be a find_sm_nn / find_mm_nn result with 'indices', 'cells', "
                        "'landmarks'")
    idx = np.asarray(neighbors['indices'])
    cells = pd.Index(neighbors['cells'])
    lms = pd.Index(neighbors['landmarks'])
    if idx.ndim != 2 or idx.shape[0] != len(cells) or idx.dtype.kind not in 'iu':
        raise ValueError('neighbors indices must be an integer (n_cells x k) array')
    if idx.size and (idx.min() < 0 or idx.max() >= len(lms)):
        raise ValueError('neighbors indices must be 0-based landmark positions')
    if not cells.is_unique or not lms.is_unique:
        raise ValueError('neighbors cells and landmarks must be unique')
    return idx, cells, lms


@sctidy_io(wrap='input')
@single_threaded
def generate_sample_object(data: Data, *, neighbors, groupby=None, k_nn=5, normalization_method='ChiSquared',
                           scale_factor=10000.0, rename_column=None, add_metadata=True, cells=None) -> Data:
    """Landmark x sample neighbour counts: port of Seurat 6.0.1 ``GenerateSampleObject``.

    Every non-landmark cell of ``neighbors['cells']`` (optionally restricted
    to ``cells``) contributes one count to each of its first ``k_nn``
    landmarks, summed within its ``groupby`` sample.  Landmark cells never
    count towards their own sample.  Samples without counting cells are
    zero-filled.

    Parameters
    ----------
    data : AnnData
        Source of ``groupby`` / ``rename_column`` / metadata (not modified).
    neighbors : dict
        :func:`find_mm_nn` or :func:`find_sm_nn` result.
    groupby : str or None, default None
        obs column of samples (R ``group.by``); ``None`` uses the default sample
        column (``set_default_sample``) or the only recognised one; cells with missing labels are
        dropped; at least two levels are required.  Levels: categorical order,
        else C-locale sort; integer columns sort numerically.
    k_nn : int
        Leading neighbours used; must not exceed the stored neighbours.
    normalization_method : {'ChiSquared', 'LogNormalize'}
        ``normalize_chi_squared`` of the landmark x sample counts, or
        ``log1p(count / sample_total * scale_factor)`` (0 for empty samples, as
        Seurat's sparse kernel).
    scale_factor : float
        LogNormalize ``scale.factor``.
    rename_column : str or None
        obs column whose landmark values prefix the landmark labels (R
        ``rename.group.by``); default the landmark cell names.
    add_metadata : bool
        Add the obs columns that are constant within every sample (R
        ``find_donor_specific_cols``), one row per sample.
    cells : sequence of str or None
        R ``cells.use``.

    Returns
    -------
    AnnData
        Samples x landmarks.  ``X``: normalised values; ``layers['counts']``:
        raw counts; ``obs_names``: sample labels with ``_`` -> ``-`` (R
        ``CreateCategoryMatrix``); ``var_names``: ``<label>_LM<i>`` with
        whitespace -> ``_`` (GenerateSampleObject's row names;
        ``CreateSeuratObject`` would further turn ``_`` into ``-``);
        ``var['landmark']``: landmark cell names; ``uns['sample_object']``:
        parameters.

    Examples
    --------
    >>> from sctidy.stats.sample_density import generate_sample_object
    >>> sample_obj = generate_sample_object(adata, neighbors=neighbors, groupby='sample', k_nn=5)
    """
    _adata(data)
    idx, nn_cells, lms = _neighbor_result(neighbors)
    k_nn = _int(k_nn, 'k_nn')
    if k_nn > idx.shape[1]:
        raise ValueError(f"k_nn ({k_nn}) exceeds the number of neighbors stored ({idx.shape[1]}).")
    if normalization_method not in ('ChiSquared', 'LogNormalize'):
        raise ValueError("normalization_method must be 'ChiSquared' or 'LogNormalize'")
    scale_factor = _real(scale_factor, 'scale_factor', low=0, low_open=True)
    add_metadata = _flag(add_metadata, 'add_metadata')
    if not nn_cells.isin(data.obs_names).all() or not lms.isin(data.obs_names).all():
        raise ValueError('neighbors cells and landmarks must be obs names of data')
    from sctidy.core._idents import resolve_sample_column
    groupby = resolve_sample_column(data, groupby, name='groupby', caller='generate_sample_object')
    levels, labels = _factor(_obs_column(data, groupby, 'groupby'), 'groupby', allow_missing=True)
    pos = data.obs_names.get_indexer(nn_cells)
    cell_labels = labels[pos]
    valid = np.array([v is not None for v in cell_labels], dtype=bool)
    observed = set(cell_labels[valid])
    levels = [lev for lev in levels if lev in observed]           # empty category columns dropped
    if len(levels) < 2:
        raise ValueError(f"The grouping variable '{groupby}' has fewer than two values among the "
                         'neighbor cells, so no sample-level grouping is possible.')
    counting = ~nn_cells.isin(lms)
    if cells is not None:
        use = _names(cells, 'cells')
        in_use = nn_cells.isin(use)
        if not in_use.any():
            raise ValueError("None of the cells in 'cells' found in the neighbor object.")
        counting &= in_use
    counting &= valid
    n_lm = len(lms)
    counts = np.zeros((n_lm, len(levels)))
    level_pos = {lev: i for i, lev in enumerate(levels)}
    use_rows = np.flatnonzero(counting)
    sample_of = np.array([level_pos[cell_labels[c]] for c in use_rows], dtype=np.int64)
    np.add.at(counts, (idx[use_rows, :k_nn].ravel(), np.repeat(sample_of, k_nn)), 1.0)
    # row labels
    if rename_column is None:
        row_labels = list(lms)
    else:
        col = _obs_column(data, rename_column, 'rename_column')
        values = col.loc[lms].to_numpy(dtype=object)
        row_labels = ['NA' if pd.isna(v) else str(v) for v in values]
    var_names = [re.sub(r'\s', '_', f'{lab}_LM{i + 1}') for i, lab in enumerate(row_labels)]
    sample_names = [lev.replace('_', '-') for lev in levels]
    if len(set(var_names)) != len(var_names) or len(set(sample_names)) != len(sample_names):
        raise ValueError('landmark or sample labels are not unique after renaming')
    if normalization_method == 'ChiSquared':
        norm = normalize_chi_squared(counts)
    else:
        totals = counts.sum(axis=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            norm = np.log1p(counts / totals * scale_factor)
        norm[:, totals == 0] = 0.0
    obs = pd.DataFrame(index=pd.Index(sample_names))
    if add_metadata:
        meta = data.obs.iloc[pos[valid]]
        groups = pd.Series(cell_labels[valid], index=meta.index)
        keep_cols = []
        for name in meta.columns:
            if name == groupby:
                keep_cols.append(name)
                continue
            counts_unique = meta[name].groupby(groups.to_numpy(), sort=False, dropna=False).nunique(dropna=False)
            if (counts_unique == 1).all():
                keep_cols.append(name)
        sub = meta[keep_cols].copy()
        sub.index = [lab.replace('_', '-') for lab in groups]
        sub = sub[~sub.index.duplicated(keep='first')]
        obs = sub.reindex(obs.index)
        for name in obs.columns:
            if isinstance(meta[name].dtype, pd.CategoricalDtype):
                obs[name] = pd.Categorical(obs[name], categories=meta[name].cat.categories)
    var = pd.DataFrame({'landmark': np.asarray(lms, dtype=object)}, index=pd.Index(var_names))
    out = ad.AnnData(X=np.ascontiguousarray(norm.T), obs=obs, var=var)
    out.layers['counts'] = np.ascontiguousarray(counts.T)
    out.uns['sample_object'] = {'groupby': groupby, 'k_nn': k_nn, 'normalization_method': normalization_method,
                                'scale_factor': scale_factor,
                                'rename_column': rename_column if rename_column is not None else ''}
    return out


# ==========================================================================
# PrepareSampleObject
# ==========================================================================
@sctidy_io
@single_threaded
def prepare_sample_object(data, *, source=None, response, variable_features, modality='multi',
                          reduction='pca', n_dims=30, add_hvg=True, groupby_cor_test=None,
                          sketch_training=True, groupby_sketch=None, n_cells_per_group=1000,
                          training_sketch_method='Uniform', n_cells_landmark=2000,
                          landmark_sketch_method='LeverageScore', n_comps=10, k_nn=5, knn_range=200,
                          l2_norm=True, fix_wnn_weights=(0.5, 0.5), training_cells=None,
                          landmark_cells=None):
    """End-to-end landmark preparation: port of Seurat 6.0.1 ``PrepareSampleObject``.

    Steps (R order): training sketch (``sketch_data_by_group``) -> optional
    ``quick_cor_test`` genes added to ``variable_features`` -> landmark sketch
    of the training cells (``sketch_data`` with ``features =
    variable_features``) -> ``ScaleData`` of the training cells on the gene
    union -> ``run_pls`` -> ``project_cell_embeddings`` onto all cells ->
    ``find_mm_nn`` (``'multi'``: ``reduction`` dims + PLS) or ``find_sm_nn``
    (``'single'``: PLS only).  Default seeds are R's (123 for sketching).

    Parameters
    ----------
    source : str
        Seurat ``data`` layer (log-normalised), single joined layer.
    response : str or sequence of str
        obs column(s) (R ``Y``); checked for missing values on all cells.
    variable_features : sequence of str
        Seurat ``VariableFeatures`` (required, nonempty).
    modality : {'multi', 'single'}
    reduction, n_dims : str, int
        Multi-modal first reduction (R ``name.reduction.1``) and ``1:n_dims``;
        ``n_dims`` beyond the embedding width is truncated with a warning.
    add_hvg, groupby_cor_test
        R ``add.hvg`` / ``group.by.CorTest`` (QuickCorTest defaults).
    sketch_training, groupby_sketch, n_cells_per_group, training_sketch_method
        R training sketch arguments.  Without sketching all cells train the
        PLS and its scores are used directly.
    n_cells_landmark, landmark_sketch_method
        R landmark sketch arguments.
    n_comps, k_nn, knn_range, l2_norm, fix_wnn_weights
        As R (``fix_wnn_weights=None`` computes WNN weights).
    training_cells, landmark_cells : sequence of str or None
        Precomputed cell sets that replace the corresponding sketch (e.g. to
        reuse R's sketch); landmarks must be a subset of the training cells.
    data : required
        Native AnnData.

    Returns
    -------
    dict
        ``training_cells``, ``features`` (PLS gene set), ``cor_test_features``,
        ``landmarks``, ``pls`` (:func:`run_pls` result on the training cells),
        ``embedding`` (cells x components: projected PLS, or PLS scores when
        not sketching) and ``neighbors`` (:func:`find_mm_nn` /
        :func:`find_sm_nn` result, input to :func:`generate_sample_object`).

    Examples
    --------
    >>> from sctidy.stats.sample_density import prepare_sample_object
    >>> prep = prepare_sample_object(adata, source='layer:lognorm', response='condition', variable_features=hvg_list, groupby_sketch='sample')
    >>> neighbors = prep['neighbors']
    """
    from sctidy.stats._scslide_core import _scale_rows
    _adata(data)
    if modality not in ('multi', 'single'):
        raise ValueError("modality must be 'multi' or 'single'")
    add_hvg = _flag(add_hvg, 'add_hvg')
    sketch_training = _flag(sketch_training, 'sketch_training')
    n_comps = _int(n_comps, 'n_comps')
    variable = list(_names(variable_features, 'variable_features'))
    if not variable:
        raise ValueError('Please provide variable_features (Seurat VariableFeatures).')
    _feature_positions(data.var_names, variable, 'variable_features')
    _response_matrix(data, response, 'Y')          # missing responses fail before any work
    source = _log1p_source(data, source)
    matrix = _matrix(data, source)
    if modality == 'multi':
        n_dims = _int(n_dims, 'n_dims')
        _embedding(data, reduction, None, 'reduction')
    # training cells
    if training_cells is not None:
        train_pos = _landmarks(data, training_cells)
    elif sketch_training:
        sk = sketch_data_by_group(data, source=source, groupby=groupby_sketch, n_cells=n_cells_per_group,
                                  method=training_sketch_method,
                                  features=variable if training_sketch_method == 'LeverageScore' else None)
        train_pos = data.obs_names.get_indexer(sk['cells'])
    else:
        train_pos = np.arange(data.n_obs)
    training = data[train_pos]
    # gene set
    cor_genes = []
    if add_hvg:
        if not isinstance(response, str):
            raise ValueError("add_hvg=True needs a single response column (QuickCorTest 'Y')")
        cor_genes = quick_cor_test(training, source=source, response=response,
                                   groupby=groupby_cor_test)['features']
    features = list(dict.fromkeys(variable + cor_genes))
    # landmarks
    if landmark_cells is not None:
        lm_names = data.obs_names[_landmarks(data, landmark_cells)]
        if not lm_names.isin(training.obs_names).all():
            raise ValueError('landmark_cells must be a subset of the training cells')
    else:
        lm = sketch_data(training, source=source, n_cells=n_cells_landmark, method=landmark_sketch_method,
                         features=variable if landmark_sketch_method == 'LeverageScore' else None)
        lm_names = lm['cells']
    # ScaleData on the training cells, then PLS
    cols = data.var_names.get_indexer(features)
    scaled = _scale_rows(_dense(matrix, train_pos, cols))
    scaled_obj = ad.AnnData(X=scaled, obs=pd.DataFrame(index=training.obs_names.copy()),
                            var=pd.DataFrame(index=pd.Index(features)))
    y, y_names = _response_matrix(training, response, 'Y')
    pls = run_pls(scaled_obj, source='X', response=pd.DataFrame(y, index=training.obs_names, columns=y_names),
                  features=features, n_comps=n_comps)
    if sketch_training or training_cells is not None:
        embedding = project_cell_embeddings(data, training, query_source=source, reference_source=source,
                                            loadings=pls['projection'], n_comps=pls['projection'].shape[1])
        embedding.columns = [f'proj_pls_{i + 1}' for i in range(embedding.shape[1])]
    else:
        embedding = pls['scores'].copy()
    # neighbours (temporary carrier; data itself is never modified)
    carrier = ad.AnnData(obs=pd.DataFrame(index=data.obs_names.copy()))
    carrier.obsm['pls'] = embedding.to_numpy()
    if modality == 'multi':
        first = _embedding(data, reduction, None, 'reduction')
        if n_dims > first.shape[1]:
            warnings.warn(f'The n_dims specified exceeds the number of components in {reduction}, so '
                          f'switching to 1:{first.shape[1]}', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
            n_dims = first.shape[1]
        carrier.obsm['reduction_1'] = first[:, :n_dims]
        neighbors = find_mm_nn(carrier, reductions=['reduction_1', 'pls'], landmarks=lm_names, k_nn=k_nn,
                               knn_range=knn_range, l2_norm=l2_norm, fix_wnn_weights=fix_wnn_weights)
        neighbors['weights'].columns = [reduction, 'pls']
        neighbors['sigma'].columns = [reduction, 'pls']
        neighbors['nearest_dist'].columns = [reduction, 'pls']
    else:
        neighbors = find_sm_nn(carrier, reduction='pls', landmarks=lm_names, k_nn=k_nn, l2_norm=l2_norm)
    return {'training_cells': training.obs_names.copy(), 'features': pls['features'],
            'cor_test_features': cor_genes, 'landmarks': neighbors['landmarks'], 'pls': pls,
            'embedding': embedding, 'neighbors': neighbors}
