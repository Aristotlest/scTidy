"""dplyr/Seurat-style tidy verbs on cell metadata, as thin pandas/AnnData wrappers.

Function forms take the data as the first positional argument so that they
compose with the ``>>>`` pipeline (``obj >>> filter("celltype == 'T'") >>>
count("sample")``). ``sctidy_object`` exposes the same verbs as methods.

Names follow dplyr. Use the ``sctidy_object`` methods or a module prefix
(``from sctidy.core import verbs as tv``; ``tv.filter(...)``) so that nothing in the
caller's namespace is replaced. ``from sctidy.core.verbs import filter`` (or ``*``)
shadows Python's builtin ``filter``, as ``dplyr::filter`` masks
``stats::filter`` in R; an unqualified ``select`` likewise replaces a
``from numpy import select``. ``__all__`` limits ``*`` imports to the public
verbs, selectors and classes.

Semantics (see docs/TIDY_VERBS.md):

- Expression strings are evaluated with ``DataFrame.eval`` (python engine) on
  the relevant table; ``@name`` resolves ``name`` in the caller's scope,
  including through ``>>>`` pipeline stages.
- NA in a filter condition drops the cell (dplyr behaviour). String conditions
  are evaluated on a nullable-dtype view, so ``x != v`` is NA (dropped) where
  ``x`` is missing, for float, object and categorical columns alike.
- ``col`` builds deferred column expressions (``tv.col.celltype == 'T'``,
  ``tv.col('pct.1') > 0.1``) accepted wherever a condition, mutate value or
  summarise aggregation is; in filter/subset they follow the same NA rules.
- DataFrame-only use (tables path) does not import AnnData or SciPy.
- Results are new objects/tables; ``inplace=True`` (sctidy_object only) modifies
  and returns the same wrapper.
"""
import re
import warnings

import numpy as np
import pandas as pd

from sctidy._utils.tidy_table import _copy_metadata, _duplicate_names
from sctidy.core._artifacts import _rename_obs_records, prune_artifact_records
from sctidy.core._library import prune_library_record
from sctidy.core._tidy_frame import (
    _ColumnReference,
    _Descending,
    _Selector,
    _arrange_order,
    _as_mask,
    _caller_env,
    _check_sort_key,
    _condition,
    _conditions,
    _count,
    _detached,
    _flatten,
    _group_columns,
    _is_boolish,
    _mutated,
    _resolve,
    _summarise,
    _unknown,
    _case_when,
    _coalesce,
    _distinct_mask,
    _join_frames,
    _n,
    _recode,
    _renamed_columns,
    _row_match,
    _slice_head_positions,
    _slice_sample_positions,
    _str_c,
    _bind_rows,
    _pivot_longer,
    _pivot_wider,
    _separate,
    _unite,
    _literal,
    _spec_list,
)

__all__ = ['Selector', 'GroupedFrame', 'col', 'col_contains', 'col_starts_with', 'col_ends_with',
           'col_matches', 'everything', 'row_contains', 'row_starts_with', 'row_ends_with',
           'row_matches', 'desc', 'case_when', 'recode', 'coalesce', 'str_c', 'lit', 'n',
           'filter', 'arrange', 'select', 'select_features', 'mutate', 'subset', 'fetch', 'count',
           'group_by', 'summarise', 'distinct', 'rename', 'slice_head', 'slice_sample', 'join',
           'separate', 'unite', 'bind_rows', 'pivot_longer', 'pivot_wider', 'set_group_order',
           'colnames', 'rownames']

# AnnData-facing helpers are imported lazily so DataFrame-only verbs stay light.


def _sc():
    from sctidy.core import tidy_object as sc_tidy_object
    return sc_tidy_object

_PREFIXES = ('obs:', 'feature:', 'embedding:')


class Selector(_Selector):
    """Lazy column selector resolved against a table's column names.

    Parameters
    ----------
    kind : required
        ``'contains'``, ``'starts_with'``, ``'ends_with'``, ``'matches'`` or ``'everything'``.
    patterns : default ()
        Non-empty string patterns (at least one, except for ``'everything'``); regular expressions
        for ``'matches'``.
    ignore_case : default True
        Bool; case-insensitive matching.

    Examples
    --------
    >>> from sctidy.core.verbs import Selector
    >>> selector = Selector('starts_with', ('pct_',))
    """

    def __init__(self, kind, patterns=(), ignore_case=True):
        super().__init__(kind, patterns, ignore_case)

    def resolve(self, columns):
        """Matched names: pattern order, then table order; de-duplicated.

        Parameters
        ----------
        columns : required
            Column names of a table (any iterable of strings).

        Returns
        -------
        list of matched column names in pattern order, then table order, de-duplicated.

        Examples
        --------
        >>> from sctidy.core.verbs import col_contains
        >>> selector = col_contains('pct')
        >>> columns = selector.resolve(df.columns)
        """
        return super().resolve(columns)


def col_contains(patterns, *, ignore_case=True):
    """Columns whose names contain any literal substring (dplyr ``contains``).

    Parameters
    ----------
    patterns : required
        One non-empty substring or a list of them (R ``c(...)``).
    ignore_case : default True
        Bool; case-insensitive matching.

    Returns
    -------
    ``Selector``.

    Examples
    --------
    >>> from sctidy.core.verbs import col_contains, select
    >>> meta = select(obj, 'sample', col_contains('pct'))
    """
    return Selector('contains', _spec_list(patterns, 'col_contains() patterns'), ignore_case)


def col_starts_with(prefixes, *, ignore_case=True):
    """Columns whose names start with any prefix (dplyr ``starts_with``).

    Parameters
    ----------
    prefixes : required
        One non-empty prefix or a list of them (R ``c(...)``).
    ignore_case : default True
        Bool; case-insensitive matching.

    Returns
    -------
    ``Selector``.

    Examples
    --------
    >>> from sctidy.core.verbs import col_starts_with, select
    >>> meta = select(obj, 'sample', col_starts_with(['pct_', 'n']))
    """
    return Selector('starts_with', _spec_list(prefixes, 'col_starts_with() prefixes'), ignore_case)


def col_ends_with(suffixes, *, ignore_case=True):
    """Columns whose names end with any suffix (dplyr ``ends_with``).

    Parameters
    ----------
    suffixes : required
        One non-empty suffix or a list of them (R ``c(...)``).
    ignore_case : default True
        Bool; case-insensitive matching.

    Returns
    -------
    ``Selector``.

    Examples
    --------
    >>> from sctidy.core.verbs import col_ends_with, select
    >>> meta = select(obj, col_ends_with('_RNA'))
    """
    return Selector('ends_with', _spec_list(suffixes, 'col_ends_with() suffixes'), ignore_case)


def col_matches(patterns, *, ignore_case=True):
    """Columns whose names any regular expression matches (``re.search``; dplyr ``matches``).

    Parameters
    ----------
    patterns : required
        One regular expression or a list of them (R ``c(...)``).
    ignore_case : default True
        Bool; compile with ``re.IGNORECASE``.

    Returns
    -------
    ``Selector``.

    Examples
    --------
    >>> from sctidy.core.verbs import col_matches, select
    >>> meta = select(obj, col_matches(r'^pct_(mt|rb)$'))
    """
    return Selector('matches', _spec_list(patterns, 'col_matches() patterns'), ignore_case)


def everything():
    """All columns in table order (dplyr ``everything``).

    Returns
    -------
    ``Selector`` resolving to every column of the table, in table order.

    Examples
    --------
    >>> from sctidy.core.verbs import everything, select
    >>> meta = select(df, everything(), drop='sample')
    """
    return Selector('everything')

col = _ColumnReference()


# Row-level text tests: the same pattern rules as the col_* selectors, applied to
# each value of ``x`` (stringr ``str_detect`` / ``str_starts`` / ``str_ends``).
# Non-text values are compared as ``str(value)``; a missing value gives NA, which
# ``filter`` drops. Several patterns combine with OR.
def row_contains(x, /, *patterns, ignore_case=True):
    """Per row: does ``x`` contain any literal substring? (boolean, NA where missing).

    Parameters
    ----------
    x : required
        ``col`` expression, scalar or one value per row; non-text values are compared as
        ``str(value)``, categorical values by label.
    *patterns
        One or more non-empty substrings.
    ignore_case : default True
        Bool; case-insensitive matching (as ``col_contains``).

    Returns
    -------
    deferred col expression giving a nullable boolean Series; NA where ``x`` is missing (dropped by
    ``filter``, also under ``~``).

    Examples
    --------
    >>> from sctidy.core.verbs import col, row_contains, filter
    >>> obj = filter(obj, row_contains(col.celltype, 'T cell'))
    """
    return _row_match('contains', x, patterns, ignore_case)


def row_starts_with(x, /, *prefixes, ignore_case=True):
    """Per row: does ``x`` start with any prefix? (boolean, NA where missing).

    Parameters
    ----------
    x : required
        ``col`` expression, scalar or one value per row; non-text values are compared as
        ``str(value)``, categorical values by label.
    *prefixes
        One or more non-empty prefixes.
    ignore_case : default True
        Bool; case-insensitive matching (as ``col_starts_with``).

    Returns
    -------
    deferred col expression giving a nullable boolean Series; NA where ``x`` is missing (dropped by
    ``filter``, also under ``~``).

    Examples
    --------
    >>> from sctidy.core.verbs import col, row_starts_with, filter
    >>> obj = filter(obj, row_starts_with(col.celltype, 'CD4'))
    """
    return _row_match('starts_with', x, prefixes, ignore_case)


def row_ends_with(x, /, *suffixes, ignore_case=True):
    """Per row: does ``x`` end with any suffix? (boolean, NA where missing).

    Parameters
    ----------
    x : required
        ``col`` expression, scalar or one value per row; non-text values are compared as
        ``str(value)``, categorical values by label.
    *suffixes
        One or more non-empty suffixes.
    ignore_case : default True
        Bool; case-insensitive matching (as ``col_ends_with``).

    Returns
    -------
    deferred col expression giving a nullable boolean Series; NA where ``x`` is missing (dropped by
    ``filter``, also under ``~``).

    Examples
    --------
    >>> from sctidy.core.verbs import col, row_ends_with, filter
    >>> obj = filter(obj, row_ends_with(col.celltype, 'T cell'))
    """
    return _row_match('ends_with', x, suffixes, ignore_case)


def row_matches(x, /, *patterns, ignore_case=True):
    """Per row: does any regular expression match ``x`` (``re.search``)? (boolean, NA where missing).

    Parameters
    ----------
    x : required
        ``col`` expression, scalar or one value per row; non-text values are compared as
        ``str(value)``, categorical values by label.
    *patterns
        One or more regular expressions.
    ignore_case : default True
        Bool; case-insensitive matching (as ``col_matches``).

    Returns
    -------
    deferred col expression giving a nullable boolean Series; NA where ``x`` is missing (dropped by
    ``filter``, also under ``~``).

    Examples
    --------
    >>> from sctidy.core.verbs import col, row_matches, filter
    >>> obj = filter(obj, row_matches(col.celltype, r'^CD[48] T'))
    """
    return _row_match('matches', x, patterns, ignore_case)


def desc(key, /):
    """Descending sort key for ``arrange`` (dplyr ``desc``); missing values stay last.

    Parameters
    ----------
    key : required
        Column name or ``col`` expression to sort in descending order; ``desc(desc(...))`` is not
        supported.

    Returns
    -------
    descending sort key.

    Examples
    --------
    >>> from sctidy.core.verbs import arrange, desc
    >>> table = arrange(df, 'sample', desc('nCount_RNA'))
    """
    if isinstance(key, _Descending):
        raise TypeError('desc(desc(...)) is not supported; pass the key itself')
    _check_sort_key(key)
    return _Descending(key)


# --------------------------------------------------------------------------- #
# Value functions (deferred; used in mutate, summarise and filter)
# --------------------------------------------------------------------------- #
def case_when(*cases, default=None):
    """Value of the first true ``(condition, value)`` case per row; ``default`` otherwise.

    Conditions follow the ``filter`` rules: a query string (``@name`` resolves
    here), col expression, boolean vector or callable, and a comparison with
    a missing value is not true. ``default`` is NA unless given;
    ``default=tv.col.x`` keeps ``x`` where no case applies. String results are
    categorical, levels in case order then ``default``.

    Parameters
    ----------
    *cases
        ``(condition, value)`` tuples; condition: query string, ``col`` expression, boolean vector
        or callable; value: scalar, ``col`` expression or vector.
    default : default None
        Value where no case applies (NA when ``None``); e.g. ``col.x`` keeps ``x``.

    Returns
    -------
    deferred column expression.

    Examples
    --------
    >>> from sctidy.core.verbs import case_when, mutate
    >>> obj = mutate(obj, mt_status=case_when(('pct_mt > 20', 'high'), ('pct_mt > 10', 'mid'), default='low'))
    """
    return _case_when(cases, default, _caller_env(1))


def recode(x, /, mapping, *, unmatched='keep', check_keys=True):
    """Replace column values by ``mapping`` ({old: new}; ``None`` sets NA).

    ``unmatched`` decides values without a mapping: keep them (``'keep'``),
    set NA (``'na'``) or raise (``'error'``). Keys found nowhere in the column
    (categorical: not a level) raise unless ``check_keys=False``. Categorical
    columns keep their level order; levels are renamed or merged.

    Parameters
    ----------
    x : required
        ``col`` expression.
    mapping : required
        ``dict`` old -> new; ``None`` as new value sets NA; NA keys raise.
    unmatched : default 'keep'
        Values without a mapping: ``'keep'``, ``'na'`` or ``'error'``.
    check_keys : default True
        Bool; keys found nowhere in the column (categorical: not a level) raise ``KeyError`` with a
        suggestion.

    Returns
    -------
    deferred column expression.

    Examples
    --------
    >>> from sctidy.core.verbs import col, mutate, recode
    >>> obj = mutate(obj, lineage=recode(col.celltype, {'CD4 T cell': 'T cell', 'CD8 T cell': 'T cell'}))
    """
    return _recode(x, mapping, unmatched, check_keys)


def coalesce(*values):
    """First non-missing value per row across col expressions, scalars or vectors.

    Categorical inputs keep their levels and gain the fill values as levels;
    mixing value types (e.g. strings and numbers) raises ``TypeError``.

    Parameters
    ----------
    *values
        ``col`` expressions, scalars or vectors (at least one).

    Returns
    -------
    deferred column expression.

    Examples
    --------
    >>> from sctidy.core.verbs import coalesce, col, mutate
    >>> obj = mutate(obj, label=coalesce(col.celltype, 'unknown'))
    """
    return _coalesce(values)


def str_c(*values, sep=''):
    """Join values row-wise into strings; a missing part gives NA (stringr ``str_c``).

    Parameters
    ----------
    *values
        ``col`` expressions, scalars or vectors; converted with ``str()``.
    sep : default ''
        String between parts.

    Returns
    -------
    deferred column expression (object strings).

    Examples
    --------
    >>> from sctidy.core.verbs import col, mutate, str_c
    >>> obj = mutate(obj, sample_celltype=str_c(col.sample, col.celltype, sep='_'))
    """
    return _str_c(values, sep)


def lit(value):
    """Return ``value`` as a literal inside a tidy expression.

    Bare strings in expression strings are parsed, so ``mutate(batch="A")``
    looks for a column ``A``; ``lit`` marks a plain value instead, and
    ``mutate(batch=lit("A"))`` writes the string. Non-string scalars are
    already literal and pass through ``lit`` unchanged.

    Parameters
    ----------
    value : required
        Plain scalar (or a sequence for ``isin``); column expressions and selectors are rejected.

    Returns
    -------
    deferred column expression.

    Examples
    --------
    >>> from sctidy.core.verbs import lit, mutate
    >>> obj = mutate(obj, batch=lit('A'))
    """
    return _literal(value)


def n():
    """Row count: per group in grouped ``mutate``/``summarise``, else of the table.

    Returns
    -------
    deferred column expression.

    Examples
    --------
    >>> from sctidy.core.verbs import n, summarise
    >>> table = summarise(obj, by='celltype', n_cells=n())
    """
    return _n()


class GroupedFrame:
    """Grouped view of a metadata table (dplyr ``group_by``); read-only.

    Parameters
    ----------
    frame : required
        ``pandas.DataFrame`` to group.
    columns : required
        Grouping column names or selectors (at least one).
    drop_unused : default True
        Bool; ``False`` keeps empty combinations like dplyr ``.drop = FALSE`` (all levels of
        categorical columns).

    Examples
    --------
    >>> from sctidy.core.verbs import GroupedFrame
    >>> grouped = GroupedFrame(df, ['sample', 'celltype'], drop_unused=False)
    """

    def __init__(self, frame, columns, drop_unused=True):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError('GroupedFrame wraps a pandas DataFrame')
        if not isinstance(drop_unused, bool):
            raise TypeError('drop_unused must be bool')
        self._frame = frame.copy(deep=True)
        self._columns = _group_columns(self._frame, columns)
        if not self._columns:
            raise ValueError('group_by() needs at least one column')
        self._drop_unused = drop_unused

    @property
    def groups(self):
        return list(self._columns)

    @property
    def data(self):
        return self._frame.copy(deep=True)

    def summarise(self, /, **aggregations):
        """One row per group; aggregations are (column, func), callables or expressions.

        Parameters
        ----------
        **aggregations
            Output column = ``(column, function)`` pair, callable on the group frame, or expression
            string (as ``summarise``).

        Returns
        -------
        DataFrame with one row per group.

        Examples
        --------
        >>> from sctidy.core.verbs import group_by
        >>> grouped = group_by(df, 'sample')
        >>> table = grouped.summarise(median_mt=('pct_mt', 'median'), mean_counts=('nCount_RNA', 'mean'))
        """
        return _summarise(self._frame, self._columns, self._drop_unused, aggregations, _caller_env(1))


    def count(self, *, prop=False, sort=False, name='n'):
        """count

        Parameters
        ----------
        prop : default False
            Bool; add a ``prop`` column, the proportion within all-but-last grouping columns.
        sort : default False
            Bool; sort by decreasing count.
        name : default 'n'
            Name of the count column.

        Returns
        -------
        DataFrame of counts per group.

        Examples
        --------
        >>> from sctidy.core.verbs import group_by
        >>> grouped = group_by(df, 'sample', 'celltype')
        >>> table = grouped.count(prop=True)
        """
        return _count(self._frame, self._columns, prop, sort, name, self._drop_unused)

    def ungroup(self):
        """Drops the grouping.

        Returns
        -------
        copy of the underlying DataFrame.

        Examples
        --------
        >>> from sctidy.core.verbs import group_by
        >>> grouped = group_by(df, 'sample')
        >>> table = grouped.ungroup()
        """
        return self._frame.copy(deep=True)

    def __repr__(self):
        return (f'GroupedFrame(rows={len(self._frame)}, groups={self._columns!r}, '
                f'drop_unused={self._drop_unused})')


# --------------------------------------------------------------------------- #
# Object-level implementations (shared by sctidy_object methods and functions)
# --------------------------------------------------------------------------- #
def _bool(value, name='inplace'):
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f'{name} must be bool')
    return bool(value)


def _metadata_copy(adata, *, obs=None, var=None):
    """New AnnData sharing X/layers/obsm/obsp/varm/varp/raw matrices read-only with ``adata``.

    Only metadata (obs, var, uns) is copied; non-inplace metadata verbs must not
    duplicate expression matrices or graphs (slot-level sharing, ``_shared_copy``).
    """
    from sctidy.core.single_cell import _shared_copy
    result = _shared_copy(adata)
    result.obs = _copy_metadata(adata.obs) if obs is None else obs
    result.var = _copy_metadata(adata.var) if var is None else var
    return result


def _check_idents(obj, frame, verb):
    """Refuse results that would drop the registered idents column or make it
    non-categorical; the user must change idents first."""
    sc = _sc()
    ident = sc._mapping(sc._record(obj._adata), 'defaults').get('idents')
    if not isinstance(ident, str) or ident not in obj._adata.obs:
        return
    if ident not in frame.columns:
        raise ValueError(f'{verb}() would drop the registered idents column {ident!r}; change '
                         f"idents first, e.g. obj = obj.set_idents('<other column>')")
    if not isinstance(frame[ident].dtype, pd.CategoricalDtype):
        raise ValueError(f'{verb}() would make the registered idents column {ident!r} '
                         f'non-categorical ({frame[ident].dtype}); change idents first with '
                         f"obj.set_idents('<other column>'), or keep {ident!r} categorical")


def _native_pending(obj):
    """``(adata, entry)``: native AnnData edits of ``obj`` before a metadata verb (these verbs are
    not recorded themselves; the edits are stored with the verb's result, sctidy.core._native)."""
    from sctidy.core._native import detect
    return obj._adata, detect(obj._adata)


def _native_commit(pending, target, inplace):
    """Store the pending edits in ``target``; re-take the baseline after an inplace change."""
    from sctidy.core._native import carry, refresh
    source, entry = pending
    carry(target._adata, source, entry)
    if inplace:
        refresh(target._adata)
    return target


def _commit_obs(obj, frame, inplace, verb='mutate', *, palette=None):
    _check_idents(obj, frame, verb)
    pending = _native_pending(obj)
    if inplace:
        obj._adata.obs = frame
        target = obj
    else:
        target = _sc().sctidy_object(_metadata_copy(obj._adata, obs=frame))
    if palette is not None:
        key, colors = palette
        target._adata.uns[key] = colors
    prune_artifact_records(target._adata)   # a dropped pseudotime column leaves no record
    prune_library_record(target._adata)
    return _native_commit(pending, target, inplace)


def _select_frame(frame, columns, drop, label):
    if not columns and drop is None:
        raise TypeError('select() needs at least one column, selector, or drop=')
    keep = _resolve(frame.columns, columns, label) if columns else list(frame.columns)
    if drop is not None:
        drop = [drop] if isinstance(drop, (str, _Selector)) else drop
        removed = set(_resolve(frame.columns, [drop], label))
        keep = [c for c in keep if c not in removed]
    return keep


def _select_object(obj, columns, drop, inplace, axis):
    inplace = _bool(inplace)
    frame = obj._adata.obs if axis == 'obs' else obj._adata.var
    keep = _select_frame(frame, columns, drop, 'metadata column' if axis == 'obs' else 'feature column')
    result = _copy_metadata(frame.loc[:, keep])
    if axis == 'obs':
        return _commit_obs(obj, result, inplace, 'select')
    pending = _native_pending(obj)
    if inplace:
        obj._adata.var = result
        return _native_commit(pending, obj, True)
    return _native_commit(pending, _sc().sctidy_object(_metadata_copy(obj._adata, var=result)), False)


def _drop_levels_frame(frame):
    """Copy of ``frame`` without unused categorical levels; the kept levels keep their order."""
    result = frame.copy(deep=False)
    for i, name in enumerate(frame.columns):
        column = frame.iloc[:, i]
        if isinstance(column.dtype, pd.CategoricalDtype):
            result.isetitem(i, column.cat.remove_unused_categories())
    return result


def _drop_levels_adata(adata):
    """Drop unused obs/var levels in place; trim matching ``uns['<col>_colors']``."""
    for axis in ('obs', 'var'):
        frame = getattr(adata, axis)
        pruned = _drop_levels_frame(frame)
        for name in frame.columns:
            if not isinstance(frame[name].dtype, pd.CategoricalDtype):
                continue
            old, new = list(frame[name].cat.categories), list(pruned[name].cat.categories)
            key = f'{name}_colors'
            if axis == 'obs' and len(new) < len(old) and key in adata.uns:
                colors = adata.uns[key]
                try:
                    if len(colors) == len(old):
                        keep = [old.index(c) for c in new]
                        adata.uns[key] = (colors[keep] if isinstance(colors, np.ndarray)
                                          else [colors[i] for i in keep])
                except TypeError:
                    pass
        setattr(adata, axis, pruned)


def _subset_object(obj, obs_ids, feature_ids, inplace, drop_levels=False):
    from sctidy.core.single_cell import subset_by_ids
    result = subset_by_ids(obj._adata, obs_ids=obs_ids, feature_ids=feature_ids)
    if drop_levels:
        _drop_levels_adata(result)
    if inplace:
        obj._adata = result
        return obj
    return _sc().sctidy_object(result)


def _filter_object(obj, conditions, env, inplace, drop_levels=False):
    inplace = _bool(inplace)
    drop_levels = _bool(drop_levels, 'drop_levels')
    meta = obj._adata.obs
    mask = _conditions(meta, conditions, env)
    if not mask.any():
        raise ValueError('no cells satisfy the filter conditions')
    return _subset_object(obj, meta.index[mask].tolist(), None, inplace, drop_levels)


def _keep_cells(obj, positions, inplace, verb):
    """Subset cells to ``positions`` (kept in the object's cell order)."""
    inplace = _bool(inplace)
    positions = np.asarray(positions, dtype=np.intp)
    if not len(positions):
        raise ValueError(f'{verb}() selects no cells')
    if len(np.unique(positions)) != len(positions):
        raise ValueError(f'{verb}() would repeat cells; an object cannot hold duplicate cells')
    names = obj._adata.obs_names
    return _subset_object(obj, names[np.sort(positions)].tolist(), None, inplace)


def _slice_head_object(obj, n, prop, by, order_by, inplace):
    return _keep_cells(obj, _slice_head_positions(obj._adata.obs, n, prop, by, order_by),
                       inplace, 'slice_head')


def _slice_sample_object(obj, n, prop, by, replace, random_seed, inplace):
    if _bool(replace, 'replace'):
        raise ValueError('slice_sample(replace=True) would repeat cells; an object cannot hold '
                         'duplicate cells (sample obj.meta instead)')
    positions = _slice_sample_positions(obj._adata.obs, n, prop, by, replace, random_seed)
    return _keep_cells(obj, positions, inplace, 'slice_sample')


def _distinct_object(obj, columns, keep, inplace):
    mask = _distinct_mask(obj._adata.obs, columns, keep)
    return _keep_cells(obj, np.flatnonzero(mask), inplace, 'distinct')


def _rename_object(obj, mapping, inplace):
    """Rename obs columns and update live column references and colour palettes."""
    inplace = _bool(inplace)
    pending = _native_pending(obj)
    adata = obj._adata
    names = _renamed_columns(list(adata.obs.columns), mapping)
    frame = _copy_metadata(adata.obs)
    frame.columns = names
    sc = _sc()
    if inplace:
        adata.obs = frame
        target = obj
    else:
        target = sc.sctidy_object(_metadata_copy(adata, obs=frame))
    uns = target._adata.uns
    _rename_obs_records(target._adata, mapping)
    palettes = {old: uns.pop(f'{old}_colors') for old in mapping if f'{old}_colors' in uns}
    for old, colors in palettes.items():
        uns[f'{mapping[old]}_colors'] = colors
    return _native_commit(pending, target, inplace)


def _separate_object(obj, column, into, sep, too_few, too_many, remove, inplace):
    inplace = _bool(inplace)
    frame = _separate(obj._adata.obs, column, into, sep, too_few, too_many, remove)
    return _commit_obs(obj, frame, inplace, 'separate')


def _unite_object(obj, column, columns, sep, remove, skip_na, inplace):
    inplace = _bool(inplace)
    frame = _unite(obj._adata.obs, column, columns, sep, remove, skip_na)
    return _commit_obs(obj, frame, inplace, 'unite')


def _join_object(obj, y, by, relationship, suffix, inplace):
    """Left join a table onto the cell metadata; never adds or drops cells."""
    inplace = _bool(inplace)
    if relationship not in ('many-to-one', 'one-to-one'):
        raise ValueError("join() on an object adds columns to cells and cannot add rows; "
                         "relationship must be 'many-to-one' or 'one-to-one'")
    result = _join_frames(obj._adata.obs, y, by, 'left', relationship, suffix)
    return _commit_obs(obj, result, inplace, 'join')


def _arrange_object(obj, keys, inplace, na_position='last'):
    from sctidy.core.single_cell import _detach_target_metadata, _restore_category_colors, _validate
    inplace = _bool(inplace)
    pending = _native_pending(obj)
    adata = obj._adata
    _validate(adata)
    if adata.isbacked:
        raise ValueError('arrange() reorders the matrices; call to_memory() on a backed AnnData first')
    order = _arrange_order(adata.obs, keys, na_position)
    result = adata[order].copy()
    # Keep complete categorical levels and colours, as single_cell.subset_by_ids does.
    result.obs = _copy_metadata(adata.obs.iloc[order])
    _detach_target_metadata(result)
    _restore_category_colors(adata, result)
    from sctidy.core._native import strip
    strip(result)                     # reordered data: the input's baseline does not apply
    if inplace:
        obj._adata = result
        return _native_commit(pending, obj, False)    # a new AnnData: no baseline to re-take
    return _native_commit(pending, _sc().sctidy_object(result), False)


def _ids_from(spec, index, frame, env, label, *, allow_empty=False):
    """Resolve cells/features: condition, callable, ID list, selector or mask."""
    if spec is None:
        return None
    if isinstance(spec, _Selector):
        ids = spec.resolve(index)
    elif isinstance(spec, str) or callable(spec):
        ids = index[_condition(frame, spec, env, label)].tolist()
    else:
        values = spec if isinstance(spec, (pd.Series, np.ndarray)) else np.asarray(list(spec), dtype=object)
        dtype = values.dtype
        if len(values) and (dtype == bool or pd.api.types.is_bool_dtype(dtype)
                            or (dtype == object and _is_boolish(values) and pd.notna(values).any())):
            ids = index[_as_mask(values, index, f'{label} mask')].tolist()
        else:
            ids = list(values)
            for item in ids:
                if not isinstance(item, str):
                    raise TypeError(f'{label} IDs must be strings, or pass a boolean mask')
                if item not in index:
                    raise KeyError(_unknown(item, index, label))
    if not ids and not allow_empty:
        raise ValueError(f'no {label}s selected')
    return ids


def _complement_ids(index, ids, label):
    if ids is None:
        return None
    kept = index[~index.isin(ids)].tolist()
    if not kept:
        raise ValueError(f'no {label}s selected')
    return kept


def _subset_from_specs(obj, cells, features, env, *, drop_levels, invert, inplace):
    inplace = _bool(inplace)
    drop_levels = _bool(drop_levels, 'drop_levels')
    invert = _bool(invert, 'invert')
    adata = obj._adata
    obs_ids = _ids_from(cells, adata.obs_names, adata.obs, env, 'cell', allow_empty=invert)
    feature_ids = _ids_from(features, adata.var_names, adata.var, env, 'feature', allow_empty=invert)
    if invert:
        if obs_ids is None and feature_ids is None:
            raise ValueError('no cells or features selected to invert')
        obs_ids = _complement_ids(adata.obs_names, obs_ids, 'cell')
        feature_ids = _complement_ids(adata.var_names, feature_ids, 'feature')
    return _subset_object(obj, obs_ids, feature_ids, inplace, drop_levels)


def _reduction_lookup(adata):
    """Lowercase reduction name -> obsm keys (registered names take precedence)."""
    from sctidy.core._api_utils import reduction_names
    return reduction_names(adata)


def _embedding_hit(adata, lookup, name):
    """(obsm key, 0-based column), None, or a ValueError describing a bad match.

    Embedding columns are ``<reduction>_<k>`` with a lowercase reduction name
    (``umap_1``, ``pca_2``); 'UMAP_1' or 'X_umap_1' are rejected with the
    name to use.
    """
    found = re.fullmatch(r'(.+)_(\d+)', name)
    if not found:
        return None
    prefix, component = found.group(1), int(found.group(2))
    keys = lookup.get(prefix)
    if not keys:
        stem = prefix[2:] if prefix.startswith('X_') and len(prefix) > 2 else prefix
        if stem.lower() in lookup:
            return ValueError(f'unknown embedding column {name!r}; use {f"{stem.lower()}_{component}"!r} '
                              '(lowercase <reduction>_<k>)')
        return None
    if len(keys) > 1:
        return ValueError(f'{name!r} matches several embeddings {sorted(keys)}; register the '
                          "intended one in uns['sctidy']['reductions'] (registered names win)")
    key = next(iter(keys))
    width = adata.obsm[key].shape[1]
    if not 1 <= component <= width:
        return ValueError(f'{name!r}: component {component} is outside 1..{width} of obsm[{key!r}]')
    return key, component - 1


def _available_sources(adata):
    sc = _sc()
    names = [n for n in sc._mapping(sc._record(adata), 'sources') if isinstance(n, str)]
    if adata.X is not None:
        names.append('X')
    if adata.raw is not None:
        names.append('raw')
    names += [f'layer:{name}' for name in adata.layers.keys()]
    return list(dict.fromkeys(names))


def _no_source_message(adata, gene):
    sources = _available_sources(adata)
    if not sources:
        return 'features requested but the object has no expression matrix (X, raw or layers)'
    example = next((s for s in sources if s.startswith('layer:')), sources[0])
    return (f'features requested but no expression source is set. Available sources: '
            f'{", ".join(repr(s) for s in sources)}. Choose one per call, e.g. '
            f'obj.fetch({gene!r}, source={example!r}), or set a default with '
            f'obj = obj.set_default_source({example!r})')


def _fetch_object(obj, variables, source, layer, max_values):
    adata = obj._adata
    if layer is not None:
        if source is not None:
            raise ValueError('pass either source= or layer=, not both')
        if not isinstance(layer, str) or not layer:
            raise TypeError('layer must be a nonempty layer name')
        source = f'layer:{layer}'
    if source is None:
        sc = _sc()
        source = sc._mapping(sc._record(adata), 'defaults').get('source')
    if isinstance(max_values, bool) or not isinstance(max_values, (int, np.integer)) or max_values < 0:
        raise ValueError('max_values must be a nonnegative integer')
    features = adata.raw.var_names if source == 'raw' and adata.raw is not None else adata.var_names
    obs_columns = adata.obs.columns
    lookup = _reduction_lookup(adata)
    requested = []
    for spec in _flatten(variables):
        if isinstance(spec, _Selector):
            pool = list(dict.fromkeys([*map(str, obs_columns), *map(str, features)]))
            requested.extend(spec.resolve(pool))
        elif isinstance(spec, str):
            requested.append(spec)
        else:
            raise TypeError(f'fetch() variables must be names or selectors, not {type(spec).__name__}')
    requested = list(dict.fromkeys(requested))
    if not requested:
        raise ValueError('fetch() needs at least one variable')
    plan = []
    for name in requested:
        prefixed = name not in obs_columns and name not in features and name.startswith(_PREFIXES)
        if prefixed:
            kind, name = name.split(':', 1)
            kinds = (kind,)
        else:
            kinds = ('obs', 'feature', 'embedding')
        hits, problem = {}, None
        for kind in kinds:
            if kind == 'obs':
                hit = name in obs_columns
            elif kind == 'feature':
                hit = name in features
            else:
                hit = _embedding_hit(adata, lookup, name)
                if isinstance(hit, ValueError):
                    problem, hit = hit, None
            if hit:
                hits[kind] = hit
        if len(hits) > 1:
            choices = ', '.join(f"'{k}:{name}'" for k in hits)
            raise ValueError(f'{name!r} is ambiguous ({" and ".join(hits)}); disambiguate with {choices}')
        if not hits:
            if problem is not None:
                raise problem
            pool = {'obs': list(obs_columns), 'feature': list(features),
                    'embedding': [f'{n}_1' for n in sorted(lookup)]}
            candidates = [str(x) for k in kinds for x in pool[k]]
            raise KeyError(_unknown(name, candidates, kinds[0] if prefixed else 'variable'))
        kind, hit = next(iter(hits.items()))
        plan.append((name, kind, hit))
    names = [p[0] for p in plan]
    duplicated = _duplicate_names(names)
    if duplicated:
        raise ValueError(f'duplicate output columns: {duplicated}')
    genes = [name for name, kind, _ in plan if kind == 'feature']
    columns = {}
    if genes:
        if source is None:
            raise ValueError(_no_source_message(adata, genes[0]))
        if adata.n_obs * len(genes) > max_values:
            raise ValueError('expression exceeds max_values before densification')
        from sctidy._utils._matrix import _dense_values
        from sctidy.core.single_cell import get_expression
        expression = get_expression(adata, source=source, feature_ids=genes, order='request')
        matrix = _dense_values(expression.matrix)
        for i, gene in enumerate(expression.feature_ids):
            columns[gene] = pd.Series(matrix[:, i], index=adata.obs_names)
    obs = [name for name, kind, _ in plan if kind == 'obs']
    if obs:
        detached = _copy_metadata(adata.obs.loc[:, obs])
        for name in obs:
            columns[name] = detached[name]
    if any(kind == 'embedding' for _, kind, _ in plan):
        from sctidy.core.single_cell import _embedding
    for name, kind, hit in plan:
        if kind == 'embedding':
            key, component = hit
            columns[name] = _embedding(adata, key).iloc[:, component].rename(name)
    result = pd.DataFrame({name: columns[name] for name in names}, index=adata.obs_names.copy())
    return result


# --------------------------------------------------------------------------- #
# Input dispatch for the function forms
# --------------------------------------------------------------------------- #
def _object(data, verb, inplace=False):
    sctidy_object = _sc().sctidy_object
    import anndata as ad
    if isinstance(data, sctidy_object):
        return data
    if isinstance(data, ad.AnnData):
        if _bool(inplace):
            raise TypeError(f'{verb}(inplace=True) needs a sctidy_object; wrap the AnnData explicitly')
        return sctidy_object(data)
    raise TypeError(f'{verb}() expects a sctidy_object or AnnData, not {type(data).__name__}')


def _frame_input(data, verb, inplace=False):
    if isinstance(data, pd.DataFrame):
        if _bool(inplace):
            raise TypeError(f'{verb}(inplace=True) is not supported for DataFrame input')
        return True
    return False


def _meta_frame(data, verb):
    if isinstance(data, pd.DataFrame):
        return data
    return _object(data, verb).meta


# --------------------------------------------------------------------------- #
# Public function forms (pipeline friendly)
# --------------------------------------------------------------------------- #
def filter(data, /, *conditions, drop_levels=False, inplace=False):
    """Keep cells (rows) satisfying all conditions; NA drops the cell.

    ``drop_levels=True`` removes categorical levels no kept row uses.

    Parameters
    ----------
    data : required
        ``sctidy_object``, ``AnnData`` or ``pandas.DataFrame``.
    *conditions
        Query strings, boolean Series/arrays or callables taking the metadata frame and returning
        one boolean per row.
    drop_levels : default False
        Bool; ``True`` removes categorical levels no kept row uses and trims
        ``uns['<column>_colors']`` to the kept levels.
    inplace : default False
        Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

    Returns
    -------
    filtered ``sctidy_object`` (expression and metadata subset), or a detached ``DataFrame`` for
    DataFrame input. Raises if no cell is kept (object input only; DataFrame input may return an
    empty table).

    Examples
    --------
    >>> from sctidy.core.verbs import filter
    >>> obj = filter(obj, 'pct_mt < 20', "celltype != 'Doublet'", drop_levels=True)
    """
    if data is None or callable(data):
        # A builtin-style call, filter(function, iterable), after this filter was bound over it.
        raise TypeError('scTidy filter(data, *conditions) keeps cells or rows of a sctidy_object, '
                        f'AnnData or DataFrame, not {type(data).__name__}; the Python builtin '
                        'filter(function, iterable) is builtins.filter')
    env = _caller_env(1)
    if _frame_input(data, 'filter', inplace):
        result = _detached(data.loc[_conditions(data, conditions, env)])
        return _drop_levels_frame(result) if _bool(drop_levels, 'drop_levels') else result
    return _filter_object(_object(data, 'filter', inplace), conditions, env, inplace, drop_levels)


def arrange(data, /, *keys, na_position='last', inplace=False):
    """Reorder cells (rows) by keys (dplyr ``arrange``); stable, missing values last or first.

    Parameters
    ----------
    data : required
        ``sctidy_object``, ``AnnData`` or ``pandas.DataFrame``.
    *keys
        Column names, ``col`` expressions or ``desc(key)``; earlier keys take precedence. No keys
        keeps the order.
    na_position : default 'last'
        ``'last'`` or ``'first'``: where missing values go.
    inplace : default False
        Bool; ``True`` (sctidy_object only) rebinds the wrapper to the reordered AnnData and
        returns it.

    Returns
    -------
    reordered ``sctidy_object``, or a detached ``DataFrame`` for DataFrame input.

    Examples
    --------
    >>> from sctidy.core.verbs import arrange, desc
    >>> obj = arrange(obj, 'sample', desc('nCount_RNA'))
    """
    if _frame_input(data, 'arrange', inplace):
        return _detached(data.iloc[_arrange_order(data, keys, na_position)])
    return _arrange_object(_object(data, 'arrange', inplace), keys, inplace, na_position)


def select(data, /, *columns, drop=None, inplace=False):
    """Keep chosen cell metadata columns; ``drop=`` excludes names/selectors.

    Parameters
    ----------
    data : required
        ``sctidy_object``, ``AnnData`` or ``pandas.DataFrame``.
    *columns
        Column names, lists of names or selectors to keep; if empty, all columns are kept before
        ``drop``.
    drop : default None
        Name, selector or list of them to exclude.
    inplace : default False
        Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

    Returns
    -------
    ``sctidy_object`` with the selected obs columns (expression matrices are shared, metadata
    copied), or a ``DataFrame`` for DataFrame input.

    Examples
    --------
    >>> from sctidy.core.verbs import select
    >>> obj = select(obj, 'sample', 'celltype', 'pct_mt')
    """
    if _frame_input(data, 'select', inplace):
        return _detached(data.loc[:, _select_frame(data, columns, drop, 'column')])
    return _select_object(_object(data, 'select', inplace), columns, drop, inplace, 'obs')


def select_features(data, /, *columns, drop=None, inplace=False):
    """Keep chosen feature (var) metadata columns.

    Parameters
    ----------
    data : required
        ``sctidy_object`` or ``AnnData``.
    *columns
        var column names or selectors to keep.
    drop : default None
        Name, selector or list of them to exclude.
    inplace : default False
        Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

    Returns
    -------
    ``sctidy_object`` with the selected var columns.

    Examples
    --------
    >>> from sctidy.core.verbs import select_features
    >>> obj = select_features(obj, 'gene_ids', 'highly_variable')
    """
    return _select_object(_object(data, 'select_features', inplace), columns, drop, inplace, 'var')


def mutate(data, /, *, by=None, inplace=False, **columns):
    """Add or replace cell metadata columns (sequential, like dplyr).

    ``by`` evaluates each value within groups of these columns (dplyr ``.by``).

    Parameters
    ----------
    data : required
        ``sctidy_object``, ``AnnData`` or ``pandas.DataFrame``.
    by : default None
        Column name or list (dplyr ``.by``): each value is evaluated within each group; row order
        is kept; grouping columns cannot be overwritten.
    inplace : default False
        Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.
    **columns
        ``name=value``, where value is an expression string, a ``col`` expression or value function
        (``case_when``, ``recode``, ``coalesce``, ``str_c``, ``n``), a callable taking the frame, a
        scalar, an aligned Series or an array of length n_cells.

    Returns
    -------
    ``sctidy_object`` with updated obs, or a new ``DataFrame`` for DataFrame input.

    Examples
    --------
    >>> from sctidy.core.verbs import mutate
    >>> obj = mutate(obj, high_mt='pct_mt > 20')
    """
    env = _caller_env(1)
    if _frame_input(data, 'mutate', inplace):
        return _mutated(data, columns, env, by)
    obj = _object(data, 'mutate', inplace)
    inplace = _bool(inplace)
    return _commit_obs(obj, _mutated(obj.meta, columns, env, by), inplace)


def subset(data, /, cells=None, features=None, *, drop_levels=False, invert=False, inplace=False):
    """Seurat-style subset by cells and/or features; ``drop_levels`` prunes unused levels.

    Parameters
    ----------
    data : required
        ``sctidy_object`` or ``AnnData``.
    cells : default None
        Condition string or callable on obs, list of cell IDs, ``Selector`` on cell names, or
        boolean mask; ``None`` keeps all cells.
    features : default None
        Same forms evaluated against var / feature IDs; ``None`` keeps all features.
    drop_levels : default False
        Bool; as in ``filter``.
    invert : default False
        Bool; ``True`` keeps the complement on each specified axis in original order. No matches
        keep the entire axis. Matching the entire axis or omitting both ``cells`` and ``features``
        raises ``ValueError`` when inverting.
    inplace : default False
        Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

    Returns
    -------
    subset ``sctidy_object``. Raises if nothing is selected.

    Examples
    --------
    >>> from sctidy.core.verbs import subset
    >>> obj = subset(obj, cells="celltype == 'B cell'", features=['CD3E', 'MS4A1', 'CD79A'])
    """
    env = _caller_env(1)
    obj = _object(data, 'subset', inplace)
    return _subset_from_specs(obj, cells, features, env, drop_levels=drop_levels,
                              invert=invert, inplace=inplace)


def fetch(data, /, variables, *, source=None, layer=None, max_values=1000000):
    """Seurat ``FetchData``: metadata, features and embedding columns by cell.

    Parameters
    ----------
    data : required
        ``sctidy_object`` or ``AnnData``.
    variables : required
        One name (optionally prefixed) or selector, or a list of them (R ``c(...)``); selectors
        match obs columns and feature names.
    source : default None
        Expression source for features (``'X'``, ``'raw'``, ``'layer:<name>'``); ``None`` uses the
        registered default source.
    layer : default None
        Shortcut for ``source='layer:<layer>'``; cannot be combined with ``source``.
    max_values : default 1000000
        Maximum n_cells x n_features values densified for feature columns; larger requests raise.

    Returns
    -------
    ``pandas.DataFrame`` indexed by cell, one column per requested variable in request order.

    Examples
    --------
    >>> from sctidy.core.verbs import fetch
    >>> table = fetch(obj, ['celltype', 'CD3E', 'MS4A1'], layer='lognorm')
    """
    return _fetch_object(_object(data, 'fetch'), _spec_list(variables, 'fetch() variables'),
                         source, layer, max_values)


def count(data, /, *columns, prop=False, sort=False, name='n', drop_unused=True):
    """Cells per combination of metadata columns (dplyr ``count``).

    Parameters
    ----------
    data : required
        ``sctidy_object``, ``AnnData``, ``DataFrame`` or ``GroupedFrame`` (then the grouping
        columns are used and ``columns`` must be empty).
    *columns
        Grouping column names or selectors; none gives the total count.
    prop : default False
        Bool; add a ``prop`` column, the proportion within all-but-the-last grouping column (within
        the total for one column).
    sort : default False
        Bool; sort by count, descending.
    name : default 'n'
        Name of the count column.
    drop_unused : default True
        Bool; ``False`` includes empty combinations like dplyr ``.drop = FALSE``.

    Returns
    -------
    ``pandas.DataFrame`` with the grouping columns, the count column and optionally ``prop``.

    Examples
    --------
    >>> from sctidy.core.verbs import count
    >>> table = count(obj, 'sample', 'celltype', prop=True)
    """
    if isinstance(data, GroupedFrame):
        if columns or not drop_unused:
            raise ValueError('grouped count() uses the group_by() columns and drop_unused')
        return data.count(prop=prop, sort=sort, name=name)
    return _count(_meta_frame(data, 'count'), columns, prop, sort, name, drop_unused)


def group_by(data, /, *columns, drop_unused=True):
    """Grouped view for ``summarise``/``count``.

    Parameters
    ----------
    data : required
        ``sctidy_object``, ``AnnData`` or ``DataFrame``.
    *columns
        Grouping column names or selectors (at least one).
    drop_unused : default True
        Bool; as in ``count``.

    Returns
    -------
    ``GroupedFrame``.

    Examples
    --------
    >>> from sctidy.core.verbs import group_by
    >>> grouped = group_by(obj, 'sample', 'celltype')
    """
    return GroupedFrame(_meta_frame(data, 'group_by'), columns, drop_unused)


def summarise(data, /, *, by=None, **aggregations):
    """Summarise metadata: per group for a ``group_by`` result or ``by`` columns.

    Parameters
    ----------
    data : required
        ``sctidy_object``, ``AnnData``, ``DataFrame`` or ``GroupedFrame``.
    by : default None
        Column name or list; same as ``group_by(...).summarise(...)`` with observed groups. Not
        allowed with a ``GroupedFrame``.
    **aggregations
        ``name=spec``, where spec is a ``(column, function name or callable)`` tuple, a callable
        taking the (group) frame, an expression string, or a ``col`` expression / value function
        such as ``n()``; each must reduce to one value. At least one is required.

    Returns
    -------
    ``pandas.DataFrame`` with the grouping columns (if any) and one column per aggregation.

    Examples
    --------
    >>> from sctidy.core.verbs import summarise
    >>> table = summarise(obj, by='sample', median_mt=('pct_mt', 'median'), mean_counts=('nCount_RNA', 'mean'))
    """
    env = _caller_env(1)
    if isinstance(data, GroupedFrame):
        if by is not None:
            raise ValueError('summarise(): pass by= or a group_by() result, not both')
        return _summarise(data._frame, data._columns, data._drop_unused, aggregations, env)
    frame = _meta_frame(data, 'summarise')
    columns = [] if by is None else _group_columns(frame, [by])
    return _summarise(frame, columns, True, aggregations, env)


def _grouped_input(data, by, verb):
    """(frame or object, by) for verbs that also accept a GroupedFrame."""
    if isinstance(data, GroupedFrame):
        if by is not None:
            raise ValueError(f'{verb}(): pass by= or a group_by() result, not both')
        return data._frame, data._columns
    return data, by


def slice_head(data, /, n=None, *, prop=None, by=None, order_by=None, inplace=False):
    """First ``n`` (or ``prop``) rows per group, optionally after ``order_by``.

    ``order_by`` takes ``arrange`` keys (a name, col expression, ``desc(...)``
    or a list); ``slice_head(n=3, order_by=desc('score'), by='cluster')`` is
    dplyr ``slice_max(score, n = 3, with_ties = FALSE, by = cluster)``. Ties
    never add rows. DataFrames come back group by group (groups in order of
    first appearance); objects keep their cell order.

    Parameters
    ----------
    data : required
        ``sctidy_object``, ``AnnData``, ``DataFrame`` or ``GroupedFrame``.
    n : default None
        Nonnegative int rows per group; ``None`` gives 1 when ``prop`` is also ``None``.
    prop : default None
        Fraction in [0, 1] per group, rounded down; not with ``n``.
    by : default None
        Grouping column name or list; not with a ``GroupedFrame``.
    order_by : default None
        ``arrange`` key or list of keys (e.g. ``desc('score')``); missing values last.
    inplace : default False
        Bool; ``True`` (sctidy_object only) rebinds the wrapper and returns it.

    Returns
    -------
    ``sctidy_object`` (raises if no cell is kept) or ``DataFrame``.

    Examples
    --------
    >>> from sctidy.core.verbs import desc, slice_head
    >>> top = slice_head(obj, 100, by='celltype', order_by=desc('nCount_RNA'))
    """
    data, by = _grouped_input(data, by, 'slice_head')
    if _frame_input(data, 'slice_head', inplace):
        return _detached(data.iloc[_slice_head_positions(data, n, prop, by, order_by)])
    return _slice_head_object(_object(data, 'slice_head', inplace), n, prop, by, order_by, inplace)


def slice_sample(data, /, n=None, *, prop=None, by=None, replace=False, random_seed=0, inplace=False):
    """Random ``n`` (or ``prop``) rows per group (NumPy ``default_rng(random_seed)``).

    Without ``replace`` a group gives at most all of its rows. Objects keep
    their cell order and cannot sample with replacement.

    Parameters
    ----------
    data : required
        ``sctidy_object``, ``AnnData``, ``DataFrame`` or ``GroupedFrame``.
    n : default None
        Nonnegative int per group (1 when ``n`` and ``prop`` are ``None``); without ``replace`` at
        most the group size.
    prop : default None
        Fraction per group, rounded down; above 1 only with ``replace``.
    by : default None
        Grouping column name or list.
    replace : default False
        Bool; sample with replacement (DataFrames only; objects raise).
    random_seed : default 0
        Nonnegative int seed.
    inplace : default False
        Bool; ``True`` (sctidy_object only) rebinds the wrapper and returns it.

    Returns
    -------
    ``sctidy_object`` (cell order kept) or ``DataFrame``.

    Examples
    --------
    >>> from sctidy.core.verbs import slice_sample
    >>> obj = slice_sample(obj, 500, by='celltype', random_seed=1)
    """
    data, by = _grouped_input(data, by, 'slice_sample')
    if _frame_input(data, 'slice_sample', inplace):
        return _detached(data.iloc[_slice_sample_positions(data, n, prop, by, replace, random_seed)])
    obj = _object(data, 'slice_sample', inplace)
    return _slice_sample_object(obj, n, prop, by, replace, random_seed, inplace)


def distinct(data, /, *columns, keep='first', inplace=False):
    """Rows whose ``columns`` (default: all) are not repeated; all columns are kept.

    ``keep``: ``'first'`` or ``'last'`` occurrence, or ``False`` to drop every
    repeated row. Missing values compare equal.

    Parameters
    ----------
    data : required
        ``sctidy_object``, ``AnnData`` or ``DataFrame``.
    *columns
        Column names or selectors; none uses all columns.
    keep : default 'first'
        ``'first'``, ``'last'`` or ``False`` (drop every repeated row).
    inplace : default False
        Bool; ``True`` (sctidy_object only) rebinds the wrapper and returns it.

    Returns
    -------
    ``sctidy_object`` or ``DataFrame``.

    Examples
    --------
    >>> from sctidy.core.verbs import distinct
    >>> table = distinct(df, 'sample', 'celltype')
    """
    if _frame_input(data, 'distinct', inplace):
        return _detached(data.loc[_distinct_mask(data, columns, keep)])
    return _distinct_object(_object(data, 'distinct', inplace), columns, keep, inplace)


def rename(data, /, mapping, *, inplace=False):
    """Rename columns with ``mapping={'old': 'new'}``.

    On objects the registered idents, pseudotime and spatial library columns
    and ``uns['<col>_colors']`` follow.

    Parameters
    ----------
    data : required
        ``sctidy_object``, ``AnnData`` or ``DataFrame``.
    mapping : required
        ``dict`` ``{'old': 'new'}`` of non-empty names.
    inplace : default False
        Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

    Returns
    -------
    ``sctidy_object`` or ``DataFrame``.

    Examples
    --------
    >>> from sctidy.core.verbs import rename
    >>> obj = rename(obj, {'seurat_louvain_res_0_5': 'cluster'})
    """
    if _frame_input(data, 'rename', inplace):
        result = _detached(data)
        result.columns = _renamed_columns(list(data.columns), mapping)
        return result
    return _rename_object(_object(data, 'rename', inplace), mapping, inplace)


def _r_text(value):
    """R ``as.character`` of one value: integral doubles drop ``.0``, others keep 15 digits."""
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        return str(int(value)) if float(value).is_integer() and abs(value) < 1e15 else f'{float(value):.15g}'
    return str(value)


def _group_order_frame(frame, column, order, drop_unlisted):
    if not isinstance(column, str) or column not in frame.columns:
        raise ValueError('column must name one existing metadata column')
    if isinstance(order, str) or not hasattr(order, '__iter__'):
        raise TypeError('order must be a sequence of level names')
    order = [_r_text(v) for v in order]
    if not order or len(set(order)) != len(order):
        raise ValueError('order must be a non-empty sequence of unique levels')
    _bool(drop_unlisted, 'drop_unlisted')
    raw = frame[column]
    missing = raw.isna().to_numpy()
    values = pd.Series([None if m else _r_text(v) for v, m in zip(raw.astype(object), missing)],
                       index=frame.index, dtype=object)
    values[missing] = None
    present = list(dict.fromkeys(values[~missing]))
    present_set, ordered = set(present), set(order)
    absent = [v for v in order if v not in present_set]
    if absent:
        warnings.warn('Levels not present in the data: ' + ', '.join(absent), UserWarning, stacklevel=3)
    unlisted = [v for v in present if v not in ordered]
    if unlisted:
        text = 'Values not in order: ' + ', '.join(unlisted)
        if not drop_unlisted:
            raise ValueError(text + '. Add them to order or set drop_unlisted=True.')
        warnings.warn(text + '; these cells become NA.', UserWarning, stacklevel=3)
    levels = [v for v in order if v in present_set]
    result = _detached(frame)
    result[column] = pd.Categorical(values, categories=levels)
    return result


def set_group_order(data, /, column, order, *, drop_unlisted=False, inplace=False):
    """Set the category order of one cell metadata column (r_scripts ``set_seurat_group_order``).

    Values are compared as text (R ``as.character``) and the column becomes an unordered
    categorical whose categories follow ``order``; plots and facets then use that order.

    Parameters
    ----------
    data : required
        ``sctidy_object``, ``AnnData`` or ``pandas.DataFrame``.
    column : required
        Name of an existing metadata column.
    order : required
        Non-empty sequence of unique level names in the desired order.
    drop_unlisted : default False
        Bool; values present in the data but not in ``order`` raise ``ValueError`` (``False``), or
        warn and become NA (``True``). Listed levels absent from the data warn and are not kept as
        empty categories.
    inplace : default False
        Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

    Returns
    -------
    ``sctidy_object`` with the reordered column, or a new ``DataFrame`` for DataFrame input.

    Examples
    --------
    >>> from sctidy.core.verbs import set_group_order
    >>> obj = set_group_order(obj, 'celltype', ['B cell', 'T cell', 'Macrophage'])
    """
    if _frame_input(data, 'set_group_order', inplace):
        return _group_order_frame(data, column, order, drop_unlisted)
    obj = _object(data, 'set_group_order', inplace)
    inplace = _bool(inplace)
    frame = _group_order_frame(obj.meta, column, order, drop_unlisted)
    old = obj._adata.obs[column]
    key = f'{column}_colors'
    colors = obj._adata.uns.get(key)
    palette = None
    if (isinstance(old.dtype, pd.CategoricalDtype) and isinstance(colors, (list, tuple, np.ndarray))
            and np.ndim(colors) == 1 and len(colors) == len(old.cat.categories)):
        positions = {_r_text(label): i for i, label in enumerate(old.cat.categories)}
        keep = [positions[label] for label in frame[column].cat.categories]
        palette = (key, colors[keep] if isinstance(colors, np.ndarray) else [colors[i] for i in keep])
    return _commit_obs(obj, frame, inplace, 'set_group_order', palette=palette)


def join(data, y, /, by, *, how='left', relationship='many-to-one', suffix=None, inplace=False):
    """Join table ``y`` onto ``data`` by key columns.

    ``by``: a name, a list of names, or ``{'x_column': 'y_column'}``. ``how``:
    ``'left'``, ``'inner'``, ``'full'``, ``'semi'`` or ``'anti'``. Missing keys
    never match. ``relationship`` is checked (default: each row matches at
    most one row of ``y``). Key types must agree (e.g. not strings against
    integers). Shared non-key columns raise unless ``suffix=('_x', '_y')``.
    Left/inner/semi/anti keep the row index of ``data``; full gives a new
    RangeIndex. Objects take ``how='left'`` only and gain columns, never cells.

    Parameters
    ----------
    data : required
        ``sctidy_object``, ``AnnData`` or ``DataFrame``.
    y : required
        ``pandas.DataFrame``.
    by : required
        Key name, list of names or ``dict`` ``{x_column: y_column}``.
    how : default 'left'
        ``'left'``, ``'inner'``, ``'full'``, ``'semi'`` or ``'anti'``; objects: ``'left'`` only.
    relationship : default 'many-to-one'
        Checked key multiplicity: ``'many-to-one'``, ``'one-to-one'``, ``'one-to-many'`` or
        ``'many-to-many'``; objects: the first two only.
    suffix : default None
        ``(x_suffix, y_suffix)`` for shared non-key columns.
    inplace : default False
        Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

    Returns
    -------
    ``sctidy_object`` with added obs columns (cells unchanged) or ``DataFrame``.

    Examples
    --------
    >>> from sctidy.core.verbs import join
    >>> obj = join(obj, sample_info, by='sample')
    """
    if _frame_input(data, 'join', inplace):
        return _join_frames(data, y, by, how, relationship, suffix)
    obj = _object(data, 'join', inplace)
    if how != 'left':
        raise ValueError(f"join() on an object supports how='left' only (got {how!r}); "
                         'filter cells with semi/anti results via obj.meta if needed')
    return _join_object(obj, y, by, relationship, suffix, inplace)


def separate(data, /, column, into, *, sep='_', too_few='error', too_many='error', remove=True,
             inplace=False):
    """Split text ``column`` at the literal ``sep`` into the columns ``into``.

    tidyr ``separate_wider_delim``. ``into`` lists the new names; ``None``
    skips a piece. A value with fewer pieces raises unless
    ``too_few='align_start'`` (missing pieces are NA); more pieces raise unless
    ``too_many='drop'`` (extra pieces dropped) or ``'merge'`` (kept in the last
    column). Missing values give NA in every new column. A categorical column
    gives categorical columns (levels in the order of the original levels);
    other columns give strings. The new columns take the place of ``column``
    (after it with ``remove=False``).

    Parameters
    ----------
    data : required
        ``sctidy_object``, ``AnnData`` or ``DataFrame``.
    column : required
        Text (string or categorical) column to split.
    into : required
        List of new column names; ``None`` skips a piece.
    sep : default '_'
        Nonempty separator, matched literally.
    too_few : default 'error'
        ``'error'`` or ``'align_start'`` (missing pieces are NA).
    too_many : default 'error'
        ``'error'``, ``'drop'`` (extra pieces dropped) or ``'merge'`` (rest kept in the last
        column).
    remove : default True
        Bool; drop ``column``.
    inplace : default False
        Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

    Returns
    -------
    ``sctidy_object`` or ``DataFrame``.

    Examples
    --------
    >>> from sctidy.core.verbs import separate
    >>> obj = separate(obj, 'sample', ['patient', 'timepoint'], sep='_', remove=False)
    """
    if _frame_input(data, 'separate', inplace):
        return _separate(data, column, into, sep, too_few, too_many, remove)
    return _separate_object(_object(data, 'separate', inplace), column, into, sep, too_few,
                            too_many, remove, inplace)


def unite(data, /, column, *columns, sep='_', remove=True, skip_na=False, inplace=False):
    """Join ``columns`` (names or selectors) into the text column ``column``.

    tidyr ``unite``. Values are converted to text and joined with ``sep``. A
    missing value gives NA (tidyr writes ``"NA"``); ``skip_na=True`` joins the
    remaining values and gives NA only when all are missing. The new column
    takes the place of the leftmost joined column; ``remove=False`` keeps the
    joined columns.

    Parameters
    ----------
    data : required
        ``sctidy_object``, ``AnnData`` or ``DataFrame``.
    column : required
        Name of the new column; may reuse a joined column's name when ``remove=True``.
    *columns
        Column names or selectors to join (at least one).
    sep : default '_'
        Separator string.
    remove : default True
        Bool; drop the joined columns.
    skip_na : default False
        Bool; join the values present instead of giving NA (NA when all are missing).
    inplace : default False
        Bool; ``True`` (sctidy_object only) modifies and returns the same wrapper.

    Returns
    -------
    ``sctidy_object`` or ``DataFrame``.

    Examples
    --------
    >>> from sctidy.core.verbs import unite
    >>> obj = unite(obj, 'sample_celltype', 'sample', 'celltype', remove=False)
    """
    if _frame_input(data, 'unite', inplace):
        return _unite(data, column, columns, sep, remove, skip_na)
    return _unite_object(_object(data, 'unite', inplace), column, columns, sep, remove, skip_na,
                         inplace)


# --------------------------------------------------------------------------- #
# Reshaping (DataFrames only)
# --------------------------------------------------------------------------- #
def _table_only(data, verb):
    if isinstance(data, pd.DataFrame):
        return data
    hint = 'use obj.meta or fetch(...)' if hasattr(data, '_adata') or hasattr(data, 'obs') else \
        'pass a pandas DataFrame'
    raise TypeError(f'{verb}() works on pandas DataFrames, not {type(data).__name__}; {hint}')


def bind_rows(*tables, id_column=None, ignore_index=False):
    """Stack tables by column name (dplyr ``bind_rows``).

    ``tables``: DataFrames, or one list or dict of them. Columns are united in
    order of appearance; a column missing from a table is NA there (integer and
    boolean columns become nullable). Value types must agree per column;
    categorical levels are united. ``id_column`` adds a categorical column
    holding the dict key (or ``'1'``, ``'2'``, ...) of each row's table. Row
    labels are kept and must not repeat; ``ignore_index=True`` gives a new
    RangeIndex.

    Parameters
    ----------
    *tables
        DataFrames, or one list or dict of DataFrames.
    id_column : default None
        Name of a new first categorical column naming the source (dict keys, else ``'1'``, ``'2'``,
        …).
    ignore_index : default False
        Bool; ``True`` gives a new ``RangeIndex`` instead of keeping (unique) row labels.

    Returns
    -------
    ``DataFrame``.

    Examples
    --------
    >>> from sctidy.core.verbs import bind_rows
    >>> table = bind_rows({'ctrl': ctrl_df, 'treated': treated_df}, id_column='condition')
    """
    return _bind_rows(tables, id_column, ignore_index)


def pivot_longer(data, /, columns, *, names_to='name', values_to='value', index_to=None,
                 drop_na=False):
    """Turn ``columns`` into rows (tidyr ``pivot_longer``).

    Each input row gives one row per pivoted column, in input order: the other
    columns repeated, ``names_to`` (categorical, levels in column order) and
    ``values_to``. Pivoted columns must share a value type. The result has a new
    RangeIndex; ``index_to='cell'`` keeps the input row labels in that column.
    ``drop_na=True`` drops rows whose value is missing.

    Parameters
    ----------
    data : required
        ``DataFrame``.
    columns : required
        One column name or selector, or a list of them (R ``c(...)``); at least one column.
    names_to : default 'name'
        New column holding the former column names.
    values_to : default 'value'
        New column holding the values.
    index_to : default None
        Name of a column keeping the original row labels; the result always has a ``RangeIndex``.
    drop_na : default False
        Bool; drop rows whose value is missing.

    Returns
    -------
    ``DataFrame``.

    Examples
    --------
    >>> from sctidy.core.verbs import pivot_longer
    >>> long_table = pivot_longer(expr_table, ['CD3E', 'MS4A1'], names_to='gene', values_to='expression', index_to='cell')
    """
    return _pivot_longer(_table_only(data, 'pivot_longer'),
                         _spec_list(columns, 'pivot_longer() columns'), names_to, values_to,
                         index_to, drop_na)


def pivot_wider(data, /, names_from, values_from, *, id_columns=None, values_fill=None, names_sep='_'):
    """Turn the values of ``names_from`` into columns (tidyr ``pivot_wider``).

    One row per combination of ``id_columns`` (default: all other columns), in
    order of first appearance. New columns follow the level order of a
    categorical ``names_from``, else first appearance; several ``values_from``
    columns give ``<value><names_sep><name>``. Missing combinations are NA, or
    ``values_fill`` (a scalar or ``{values_column: scalar}``). Repeated id/name
    combinations and missing names raise; summarise first.

    Parameters
    ----------
    data : required
        ``DataFrame``.
    names_from : required
        Column name or list of names giving the new column names.
    values_from : required
        Column name or list; several give ``<value>_<name>`` columns.
    id_columns : default None
        Columns identifying a row; default all other columns.
    values_fill : default None
        Scalar or ``{value_column: fill}`` for absent combinations; type must match.
    names_sep : default '_'
        Separator for joined names.

    Returns
    -------
    ``DataFrame`` with a ``RangeIndex``.

    Examples
    --------
    >>> from sctidy.core.verbs import pivot_wider
    >>> wide_table = pivot_wider(long_table, 'gene', 'expression', id_columns=['cell'])
    """
    return _pivot_wider(_table_only(data, 'pivot_wider'), names_from, values_from, id_columns,
                        values_fill, names_sep)


def colnames(data, /):
    """Column names of a table as a list (R ``colnames``).

    Parameters
    ----------
    data : required
        pandas DataFrame.

    Returns
    -------
    ``list`` of the column labels, in column order.

    Examples
    --------
    >>> from sctidy.core.verbs import colnames
    >>> names = colnames(obj.metadata)
    """
    return _table_only(data, 'colnames').columns.tolist()


def rownames(data, /):
    """Row names (index labels) of a table as a list (R ``rownames``).

    Parameters
    ----------
    data : required
        pandas DataFrame.

    Returns
    -------
    ``list`` of the index labels, in row order (cell IDs for ``obj.metadata``).

    Examples
    --------
    >>> from sctidy.core.verbs import rownames
    >>> cells = rownames(obj.metadata)
    """
    return _table_only(data, 'rownames').index.tolist()
