"""Read-only, explicitly linear descriptive expression comparisons.

No hypothesis tests, inferred normalization, plotting, or object transformation.
Selected features retain the declared source's order (not request order).
"""
from numbers import Integral, Real

import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core.single_cell import _select, _validate_invert, get_expression
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core._idents import resolve_groupby


def _key(value, *, missing=False):
    """Supported labels: strings, booleans, finite real numbers; typed families."""
    if value is None or value is pd.NA or value is pd.NaT:
        if missing:
            return None
        raise ValueError('requested labels cannot be missing')
    if isinstance(value, (bool, np.bool_)):
        return ('bool', bool(value))
    if isinstance(value, str):
        return ('string', value)
    if isinstance(value, Real):
        if not np.isfinite(value):
            if missing and np.isnan(value):
                return None
            raise ValueError('labels must be finite')
        return ('number', value)
    raise ValueError('labels must be scalar strings, booleans or finite real numbers')


def _pair(values, name):
    if isinstance(values, (str, bytes)):
        raise ValueError(f'{name} must contain exactly two scalar values')
    try:
        values = list(values)
    except TypeError as exc:
        raise ValueError(f'{name} must contain exactly two scalar values') from exc
    if len(values) != 2:
        raise ValueError(f'{name} must contain exactly two scalar values')
    for v in values:
        _key(v)
    return values


def _real(value, name, *, positive=False):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or (value <= 0 if positive else value < 0)):
        raise ValueError(f'{name} must be finite real nonbool and ' + ('positive' if positive else 'nonnegative'))
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f'{name} is outside float64 range') from exc
    if not np.isfinite(result) or (positive and result <= 0):
        raise ValueError(f'{name} is outside float64 range')
    return result


def _prepare(data, columns):
    import anndata as ad
    from sctidy.core.tidy_object import sctidy_object
    a = data.adata if isinstance(data, sctidy_object) else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    if not a.obs.columns.is_unique:
        raise ValueError('observation columns must be unique')
    names = [c for c in columns if c is not None]
    if len(names) != len(set(names)):
        raise ValueError('requested columns must be distinct')
    for c in names:
        if not isinstance(c, str) or not c.strip() or c not in a.obs:
            raise ValueError('requested columns must be existing nonblank names')
    return a


def _numeric(values):
    if values.dtype.kind not in 'iuf':
        raise ValueError('expression must have real numeric nonbool dtype')
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('selected expression must be finite and nonnegative')


def _mean(matrix, rows):
    # Divide before summation: finite means need not have representable sums.
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        x = matrix[rows]
        if sparse.issparse(x):
            x = x.copy()
            x.data /= len(rows)
            result = np.asarray(x.sum(axis=0)).ravel()
        else:
            result = (x / len(rows)).sum(axis=0)
    if not np.isfinite(result).all():
        raise ValueError('nonfinite expression mean (float64 overflow)')
    return result


def _optional_sample(data, sample_column, used, caller):
    """Resolved sample column, or None (samples unknown) when there is no usable one."""
    if sample_column is not None:
        return sample_column
    from sctidy.core._idents import resolve_sample_column
    try:
        column = resolve_sample_column(data, None, caller=caller)
    except ValueError:
        return None
    return None if column in used else column


def _summarize(a, *, source, masks, labels, cell_type_column, state_column,
               sample_column, expression_scale, normalization, size_factor_column,
               pseudocount, feature_ids, max_values, invert):
    if expression_scale != 'linear_nonnegative':
        raise ValueError("expression_scale must be 'linear_nonnegative'")
    if normalization not in ('none', 'size_factor'):
        raise ValueError("normalization_method must be 'none' or 'size_factor'")
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(a, source, COUNTS)
    pc = _real(pseudocount, 'pseudocount')
    if isinstance(max_values, (bool, np.bool_)) or not isinstance(max_values, Integral) or max_values <= 0:
        raise ValueError('max_values must be a positive nonbool integer')
    if normalization == 'none':
        if size_factor_column is not None:
            raise ValueError('normalization_method none requires size_factor_column=None')
        factors = np.ones(a.n_obs, dtype=np.float64)
    else:
        if size_factor_column is None:
            raise ValueError('size_factor requires an explicit size_factor_column')
        factors = np.array([_real(v, 'size factor', positive=True) for v in a.obs[size_factor_column]], dtype=np.float64)
    if np.any(masks[0] & masks[1]):
        raise ValueError('comparison groups overlap')
    if any(not m.any() for m in masks):
        raise ValueError('both comparison groups must be nonempty')

    sample_keys = ([_key(v, missing=True) for v in a.obs[sample_column]]
                   if sample_column is not None else None)
    support = []
    sample_counts = []
    for g, mask in enumerate(masks):
        observed = {}
        if sample_keys is not None:
            for i in np.flatnonzero(mask):
                k = sample_keys[i]
                if k is not None:
                    observed.setdefault(k, []).append(i)
            for indices in observed.values():
                support.append((g, a.obs[sample_column].iloc[indices[0]], np.array(indices)))
        sample_counts.append(len(observed) if sample_keys is not None else pd.NA)

    # Accessor owns source/axis validation and ordering. First inspect the raw
    # selected matrix so sparse duplicates cannot conceal invalid stored values.
    selected = masks[0] | masks[1]
    axis = get_expression(a, source=source, copy=False)
    _validate_invert(invert, feature_ids)
    if invert:
        feature_index = _select(axis.feature_ids, feature_ids, 'feature_ids', invert=True)
    elif feature_ids is None:
        feature_index = np.arange(len(axis.feature_ids))
    else:
        if isinstance(feature_ids, (str, bytes)):
            raise ValueError('feature_ids must be a sequence, not a string')
        requested = list(feature_ids)
        if not requested or any(not isinstance(v, str) or not v.strip() for v in requested):
            raise ValueError('feature_ids must contain nonempty strings')
        if len(set(requested)) != len(requested):
            raise ValueError('feature_ids must be unique')
        unknown = set(requested).difference(axis.feature_ids)
        if unknown:
            raise ValueError(f'unknown feature_ids: {sorted(unknown)}')
        feature_index = np.flatnonzero(axis.feature_ids.isin(requested))
    features = axis.feature_ids[feature_index]
    raw = axis.matrix[:, feature_index].copy()
    if sparse.issparse(raw):
        rawcoo = raw.tocoo(copy=True)
        keep_raw = selected[rawcoo.row]
        _numeric(rawcoo.data[keep_raw])
    else:
        _numeric(np.asarray(raw)[selected])
    expr = get_expression(a, source=source, feature_ids=list(features), copy=True)
    if not len(features):
        raise ValueError('source must have at least one feature')
    # Footprint in table scalar slots: 5 pooled columns + 5 per-sample columns.
    required = 5 * len(features) * (1 + len(support))
    if required > max_values:
        raise ValueError(f'output requires {required} values, exceeds max_values={max_values}')
    x = expr.matrix
    if sparse.issparse(x):
        coo = x.tocoo(copy=True)
        keep = selected[coo.row]
        # Casting before CSR canonicalization avoids duplicate integer overflow.
        x = sparse.coo_matrix((coo.data[keep].astype(np.float64),
                               (coo.row[keep], coo.col[keep])), shape=x.shape).tocsr()
        row_index = np.repeat(np.arange(a.n_obs), np.diff(x.indptr))
        _numeric(x.data)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            x.data /= factors[row_index]
        if not np.isfinite(x.data).all():
            raise ValueError('nonfinite normalized expression or consolidated sparse values')
    else:
        _numeric(np.asarray(x)[selected])
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            x = np.zeros(x.shape, dtype=np.float64)
            x[selected] = np.asarray(expr.matrix)[selected].astype(np.float64) / factors[selected, None]
        if not np.isfinite(x).all():
            raise ValueError('nonfinite normalized expression')
    means = [_mean(x, np.flatnonzero(m)) for m in masks]
    # logaddexp avoids overflow in mean + pseudocount, even near float64 max.
    with np.errstate(divide='ignore', invalid='ignore'):
        logs = [np.logaddexp(np.log(m), np.log(pc)) / np.log(2.) for m in means]
        effects = logs[0] - logs[1]
    status = np.full(len(features), 'finite', dtype=object)
    if pc == 0:
        both = (means[0] == 0) & (means[1] == 0)
        status[both] = 'undefined_both_zero'
        status[(means[0] > 0) & (means[1] == 0)] = 'positive_infinity'
        status[(means[0] == 0) & (means[1] > 0)] = 'negative_infinity'
    statistics = pd.DataFrame(dict(feature_id=features, mean_group_1=means[0],
        mean_group_2=means[1], log2_fc=effects, effect_status=status))
    rows, sample_ids = [], []
    for g, sample_id, indices in support:
        values = _mean(x, indices)
        for f, value in zip(features, values):
            sample_ids.append(sample_id)
            rows.append((f'group_{g+1}', f, len(indices), value))
    samples = pd.DataFrame(rows, columns=['comparison_group', 'feature_id', 'n_cells', 'mean_expression'])
    samples.insert(0, 'sample_id', pd.Series(sample_ids, dtype=object))
    info = pd.DataFrame({'comparison_group': ['group_1', 'group_2'],
        'cell_type': pd.Series([v[0] for v in labels], dtype=object),
        'state': pd.Series([v[1] for v in labels], dtype=object),
        'n_cells': [int(m.sum()) for m in masks],
        'n_observed_samples': pd.array(sample_counts, dtype='Int64'),
        'inference_scope': ['descriptive_only'] * 2})
    diagnostics = [('inference_not_performed', 1, 'Sample labels do not certify independent biological replication.')]
    for c in [cell_type_column, state_column]:
        if c is not None:
            n = sum(_key(v, missing=True) is None for v in a.obs[c])
            diagnostics.append((f'missing_selector:{c}', n, 'Missing selector labels excluded; never stringified.'))
    if sample_keys is None:
        diagnostics.append(('sample_labels_unknown', int(selected.sum()), 'sample_column=None; sample counts unknown.'))
    else:
        for g, m in enumerate(masks):
            n = sum(sample_keys[i] is None for i in np.flatnonzero(m))
            diagnostics.append((f'missing_sample:group_{g+1}', n, 'Included in pooled mean; excluded from observed sample summaries.'))
    params = dict(source=source, expression_scale=expression_scale, normalization_method=normalization,
        size_factor_column=size_factor_column, pseudocount=pc, cell_type_column=cell_type_column,
        state_column=state_column, sample_column=sample_column, direction='group_1/group_2',
        inference_scope='descriptive_only', feature_order='source',
        pooled_denominator='selected cells per group', sample_denominator='observed cells per sample/group',
        max_values=int(max_values), output_values=required)
    return dict(statistics=statistics, sample_statistics=samples, group_info=info,
        diagnostics=pd.DataFrame(diagnostics, columns=['code', 'count', 'message']),
        parameters=pd.DataFrame({'parameter': list(params), 'value': pd.Series(list(params.values()), dtype=object)}))


@sctidy_io
@single_threaded
def summarize_celltype_state_expression(data, *, source=None, group_1, group_2,
        cell_type_column=None, state_column, sample_column=None, expression_scale,
        normalization_method, size_factor_column, pseudocount, feature_ids=None, max_values=1000000, invert=False):
    """Compare two explicit (cell type, State) intersections descriptively.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    source : default None
        ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite non-negative linear expression.
        ``None`` picks the source registered as raw counts in ``uns['sctidy']['sources']``:
        ``'layer:counts'``, else ``X``, else the only counts source (the object default from
        ``set_default_source`` chooses among several); it raises when there is none.
    group_1 : required
        Two values ``(cell_type, state)`` defining group 1 (strings, booleans or finite numbers;
        typed matching).
    group_2 : required
        Two values ``(cell_type, state)`` defining group 2.
    cell_type_column : default None
        ``obs`` column with cell-type labels. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    state_column : required
        ``obs`` column with state labels.
    sample_column : default None
        ``obs`` column with sample IDs for per-sample means. ``None`` uses the default sample
        column (``uns['sctidy']['defaults']['sample']``, set by ``set_default_sample`` or on
        reading), else the only one of ``sample_id``, ``sample``, ``orig.ident``, ``orig_ident`` in
        ``obs``; when there is none or several, or that column is already used by another role,
        sample counts are unknown (diagnostic ``sample_labels_unknown``).
    expression_scale : required
        Must be ``'linear_nonnegative'``.
    normalization_method : required
        ``'none'`` (requires ``size_factor_column=None``) or ``'size_factor'`` (divide each cell by
        its size factor).
    size_factor_column : required
        ``obs`` column with positive finite size factors, or ``None`` with
        ``normalization_method='none'``.
    pseudocount : required
        Finite non-negative value added to means before ``log2``; with 0, zero means give infinite
        or undefined effects flagged in ``effect_status``.
    feature_ids : default None
        Unique feature IDs to include (kept in source order); ``None`` uses all source features.
    max_values : default 1000000
        Positive integer cap on output table values (5 per feature, plus 5 per feature per
        sample-group); exceeding it raises.
    invert : default False
        Keep the complement of each supplied selection in original order: ``feature_ids`` on the
        source feature axis. Empty lists and all-false masks keep all; repeated exclusions count
        once. Selecting an entire axis or supplying no selection raises ``ValueError``.

    Returns
    -------
    ``dict`` with ``'statistics'`` (``feature_id``, ``mean_group_1``, ``mean_group_2``,
    ``log2_fc``, ``effect_status``), ``'sample_statistics'``, ``'group_info'``, ``'diagnostics'``
    and ``'parameters'`` (all DataFrames).

    Examples
    --------
    >>> from sctidy.stats.expression_comparison import summarize_celltype_state_expression
    >>> comparison = summarize_celltype_state_expression(adata, source='layer:counts', group_1=('T cells', 'tumor'), group_2=('T cells', 'normal'), cell_type_column='celltype', state_column='condition', sample_column='sample', expression_scale='linear_nonnegative', normalization_method='none', size_factor_column=None, pseudocount=1.0)
    """
    cell_type_column = resolve_groupby(data, cell_type_column, name='cell_type_column',
                                       caller='summarize_celltype_state_expression')
    groups = [_pair(group_1, 'group_1'), _pair(group_2, 'group_2')]
    if cell_type_column is None or state_column is None:
        raise ValueError('selector columns are required')
    sample_column = _optional_sample(data, sample_column, (cell_type_column, state_column, size_factor_column),
                                     'summarize_celltype_state_expression')
    a = _prepare(data, [cell_type_column, state_column, sample_column, size_factor_column])
    types = [_key(v, missing=True) for v in a.obs[cell_type_column]]
    states = [_key(v, missing=True) for v in a.obs[state_column]]
    masks = [np.array([t == _key(g[0]) and s == _key(g[1]) for t, s in zip(types, states)]) for g in groups]
    return _summarize(a, source=source, masks=masks, labels=groups,
        cell_type_column=cell_type_column, state_column=state_column, sample_column=sample_column,
        expression_scale=expression_scale, normalization=normalization_method, size_factor_column=size_factor_column,
        pseudocount=pseudocount, feature_ids=feature_ids, max_values=max_values, invert=invert)


@sctidy_io
@single_threaded
def summarize_state_expression(data, *, source=None, state_values, state_column,
        sample_column=None, expression_scale, normalization_method, size_factor_column,
        pseudocount, feature_ids=None, max_values=1000000, invert=False):
    """Compare all cells in two distinct typed States; return five tables only.

    Parameters/scale, weighting, resource bound and zero semantics are identical
    to summarize_celltype_state_expression. No detection filtering or inference.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    source : default None
        ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite non-negative linear expression.
        ``None`` picks the source registered as raw counts in ``uns['sctidy']['sources']``:
        ``'layer:counts'``, else ``X``, else the only counts source (the object default from
        ``set_default_source`` chooses among several); it raises when there is none.
    state_values : required
        Two distinct state values: group 1 and group 2.
    state_column : required
        ``obs`` column with state labels.
    sample_column : default None
        ``obs`` column with sample IDs. ``None`` uses the default sample column
        (``uns['sctidy']['defaults']['sample']``, set by ``set_default_sample`` or on reading),
        else the only one of ``sample_id``, ``sample``, ``orig.ident``, ``orig_ident`` in ``obs``;
        when there is none or several, or that column is already used by another role, sample
        counts are unknown (diagnostic ``sample_labels_unknown``).
    expression_scale : required
        Must be ``'linear_nonnegative'``.
    normalization_method : required
        ``'none'`` or ``'size_factor'``.
    size_factor_column : required
        ``obs`` column with positive size factors, or ``None`` with
        ``normalization_method='none'``.
    pseudocount : required
        Finite non-negative value added to means before ``log2``.
    feature_ids : default None
        Unique feature IDs to include; ``None`` uses all source features.
    max_values : default 1000000
        Positive integer cap on output table values.
    invert : default False
        Keep the complement of each supplied selection in original order: ``feature_ids`` on the
        source feature axis. Empty lists and all-false masks keep all; repeated exclusions count
        once. Selecting an entire axis or supplying no selection raises ``ValueError``.

    Returns
    -------
    ``dict`` with ``'statistics'``, ``'sample_statistics'``, ``'group_info'``, ``'diagnostics'``
    and ``'parameters'``.

    Examples
    --------
    >>> from sctidy.stats.expression_comparison import summarize_state_expression
    >>> comparison = summarize_state_expression(adata, source='layer:counts', state_values=('tumor', 'normal'), state_column='condition', sample_column='sample', expression_scale='linear_nonnegative', normalization_method='none', size_factor_column=None, pseudocount=1.0)
    """
    states = _pair(state_values, 'state_values')
    if _key(states[0]) == _key(states[1]):
        raise ValueError('state_values must be distinct')
    if state_column is None:
        raise ValueError('state_column is required')
    sample_column = _optional_sample(data, sample_column, (state_column, size_factor_column),
                                     'summarize_state_expression')
    a = _prepare(data, [state_column, sample_column, size_factor_column])
    keys = [_key(v, missing=True) for v in a.obs[state_column]]
    masks = [np.array([k == _key(s) for k in keys]) for s in states]
    return _summarize(a, source=source, masks=masks, labels=[(None, s) for s in states],
        cell_type_column=None, state_column=state_column, sample_column=sample_column,
        expression_scale=expression_scale, normalization=normalization_method, size_factor_column=size_factor_column,
        pseudocount=pseudocount, feature_ids=feature_ids, max_values=max_values, invert=invert)
