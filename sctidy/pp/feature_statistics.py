"""Bounded descriptive statistics over explicitly selected feature axes."""
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sctidy.core._threads import single_threaded


@single_threaded
def feature_cv(data, *, source=None, feature_ids=None, max_values=1000000, invert=False):
    """Compute signed sample CV across observations, without mutating data.

    source uses single_cell.get_expression's X/layer:<key>/raw semantics.
    NaNs are omitted; implicit sparse zeros are valid observations.

    Parameters
    ----------
    data : required
        In-memory AnnData or sctidy_object.
    source : default None
        ``'X'``, an existing ``'layer:<key>'``, or ``'raw'`` (raw feature axis). ``None`` picks the
        source registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else
        ``X``, else the only counts source (the object default from ``set_default_source`` chooses
        among several); it raises when there is none.
    feature_ids : default None
        Nonempty unique feature IDs of the source; ``None`` selects all.
    max_values : default 1000000
        Nonnegative integer; raises if ``n_obs * n_selected_features`` exceeds it.
    invert : default False
        Keep the complement of each supplied selection in original order: ``feature_ids`` on the
        source feature axis. Empty lists and all-false masks keep all; repeated exclusions count
        once. Selecting an entire axis or supplying no selection raises ``ValueError``.

    Returns
    -------
    ``pandas.DataFrame`` with columns ``feature_id``, ``n_obs``, ``n_valid``, ``mean``, ``sd``,
    ``cv`` and ``status`` (``'ok'``, ``'negative_mean'``, ``'zero_mean'``,
    ``'insufficient_observations'`` or ``'all_missing'``).

    Examples
    --------
    >>> from sctidy.pp.feature_statistics import feature_cv
    >>> table = feature_cv(adata, source='layer:lognorm', feature_ids=['CD3E', 'MS4A1', 'LYZ'])
    """
    import anndata as ad
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.core.single_cell import _ids, _select, _validate_invert

    a = data.adata if isinstance(data, sctidy_object) else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    if a.isbacked:
        raise ValueError('feature_cv requires in-memory data')
    if isinstance(max_values, (bool, np.bool_)) or not isinstance(max_values, (int, np.integer)) or max_values < 0:
        raise ValueError('max_values must be a nonnegative integer')
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(a, source, COUNTS)
    if source == 'X':
        axis = a.var_names
    elif isinstance(source, str) and source.startswith('layer:') and source[6:] in a.layers:
        axis = a.var_names
    elif source == 'raw' and a.raw is not None:
        axis = a.raw.var_names
    else:
        raise ValueError("source must be 'X', an existing 'layer:<key>', or 'raw'")
    axis = _ids(axis, 'source feature IDs')
    _validate_invert(invert, feature_ids)
    indices = _select(axis, feature_ids, 'feature_ids', 'request', invert=invert)
    selected_ids = axis[indices]
    if a.n_obs * len(indices) > max_values:
        raise ValueError('selected expression exceeds max_values')
    # Defer matrix properties too: AnnData views can materialize sparse selections.
    matrix = a.X if source == 'X' else (a.raw.X if source == 'raw' else a.layers[source[6:]])
    if matrix is None:
        raise ValueError('selected matrix is absent')
    if matrix.dtype.kind not in 'iuf':
        raise ValueError('expression must have real numeric nonbool dtype')
    # Never call get_expression here: its advanced indexing copies before budget checks.
    # Select first, then cast only the bounded subset, before duplicate summation.
    if sparse.issparse(matrix):
        if matrix.format not in ('csr', 'csc'):
            raise ValueError('sparse expression must use CSR or CSC storage')
        selected = matrix[:, indices]
        if np.isinf(selected.data).any():
            raise ValueError('expression contains Inf')
        selected = selected.astype(np.float64, copy=True)
        if np.isinf(selected.data).any():
            raise ValueError('expression contains Inf or exceeds float64 range')
        selected.sum_duplicates()
        if np.isinf(selected.data).any():
            raise ValueError('duplicate sparse entries overflowed')
    else:
        selected = np.asarray(matrix[:, indices], dtype=np.float64)
        if np.isinf(selected).any():
            raise ValueError('expression contains Inf or exceeds float64 range')
    rows = []
    for j, feature_id in enumerate(selected_ids):
        values = selected[:, j].toarray().ravel() if sparse.issparse(selected) else selected[:, j]
        n = int(np.count_nonzero(~np.isnan(values)))
        # Mature estimators only; explicitly gate mathematically undefined cases.
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            mean = float(np.nanmean(values)) if n else np.nan
            sd = float(np.nanstd(values, ddof=1)) if n >= 2 else np.nan
            if n == 0:
                cv, status = np.nan, 'all_missing'
            elif n < 2:
                cv, status = np.nan, 'insufficient_observations'
            elif mean == 0:
                cv, status = np.nan, 'zero_mean'
            else:
                cv = float(stats.variation(values, ddof=1, nan_policy='omit'))
                if not np.isfinite(cv):
                    raise ValueError(f'non-finite CV for feature {feature_id!r}')
                status = 'negative_mean' if mean < 0 else 'ok'
        if n and not np.isfinite(mean):
            raise ValueError(f'non-finite mean for feature {feature_id!r}')
        if n >= 2 and not np.isfinite(sd):
            raise ValueError(f'non-finite sd for feature {feature_id!r}')
        rows.append((feature_id, a.n_obs, n, mean, sd, cv, status))
    return pd.DataFrame(rows, columns=['feature_id', 'n_obs', 'n_valid', 'mean', 'sd', 'cv', 'status'])
