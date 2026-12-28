"""Explicit, ID-aligned access to native AnnData (independent P1 script).

No pipeline activation is needed. Scientific dependencies are local to this
module, not imported by the standard-library pipeline compiler.
"""
from collections.abc import Mapping
import csv
import os
from pathlib import Path
from sctidy._utils.paths import PACKAGE_DIR
from sctidy._utils.typing import Data
from typing import NamedTuple, Any
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy._utils.tidy_table import _copy_metadata
from sctidy._utils.tidy_table import _metadata_columns as _columns
from sctidy.core._api_utils import is_name_sequence
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core._idents import resolve_groupby
from sctidy.core import _registry


class Expression(NamedTuple):
    """NamedTuple returned by ``get_expression``: the selected matrix together with its row and column
    IDs.

    Returns
    -------
    the ``Expression`` tuple itself; fields are read by name (``matrix``, ``obs_ids``,
    ``feature_ids``) or by tuple unpacking.

    Examples
    --------
    >>> from sctidy.core.single_cell import Expression
    >>> expression = Expression(matrix=adata.layers['lognorm'], obs_ids=adata.obs_names, feature_ids=adata.var_names)
    """
    matrix: Any
    obs_ids: pd.Index
    feature_ids: pd.Index


def _ids(values, label):
    if isinstance(values, (str, bytes)):
        raise ValueError(f'{label} must be a sequence, not a string')
    values = list(values)
    if any(not isinstance(x, str) or not x.strip() for x in values):
        raise ValueError(f'{label} must contain nonmissing, nonempty string IDs')
    result = pd.Index(values)
    if not result.is_unique:
        raise ValueError(f'{label} must be unique')
    return result


def _validate(adata):
    if not isinstance(adata, ad.AnnData):
        raise TypeError('expected native AnnData')
    _ids(adata.obs_names, 'obs_names')
    _ids(adata.var_names, 'var_names')
    _columns(adata.obs)
    _columns(adata.var)


# Expression source selector shared by analysis, plotting and spatial modules (formerly
# scanpy_workflow._source; moved unchanged).
def _source(adata, source):
    if source == 'X':
        matrix, var = adata.X, adata.var
    elif source == 'raw' and adata.raw is not None:
        matrix, var = adata.raw.X, adata.raw.var
    elif isinstance(source, str) and source.startswith('layer:') and source[6:] in adata.layers:
        matrix, var = adata.layers[source[6:]], adata.var
    else:
        raise ValueError("source must be 'X', an existing 'layer:<key>', or available 'raw'")
    _ids(var.index, 'source var_names')
    _columns(var)
    return matrix, var


def _validate_invert(invert, *selections):
    if not isinstance(invert, (bool, np.bool_)):
        raise TypeError('invert must be bool')
    if invert and all(selection is None for selection in selections):
        raise ValueError('no selection provided to invert')


def _exclusions(index, requested, label):
    """Resolve a boolean mask or repeated exclusions without changing ordinary ID checks."""
    if isinstance(requested, (str, bytes)):
        return requested
    values = list(requested)
    if values and all(isinstance(v, (bool, np.bool_)) for v in values):
        from sctidy.core._tidy_frame import _as_mask
        mask = requested if isinstance(requested, pd.Series) else values
        return index[_as_mask(mask, index, f'{label} mask')].tolist()
    if all(isinstance(v, str) for v in values):
        return list(dict.fromkeys(values))
    return values


def _complement_positions(index, wanted, label):
    positions = np.flatnonzero(~index.isin(wanted))
    if not len(positions):
        raise ValueError(f'{label} cannot be empty after inversion')
    return positions


def _select(index, requested, label, order='original', *, invert=False):
    if order not in ('original', 'request'):
        raise ValueError("order must be 'original' or 'request'")
    if requested is None:
        return np.arange(len(index))
    if invert:
        requested = _exclusions(index, requested, label)
    wanted = _ids(requested, label)
    if not invert and len(wanted) == 0:
        raise ValueError(f'{label} cannot be empty')
    if not wanted.isin(index).all():
        raise ValueError(f'unknown {label}: {wanted[~wanted.isin(index)].tolist()}')
    if invert:
        return _complement_positions(index, wanted, label)
    return (np.flatnonzero(index.isin(wanted)) if order == 'original'
            else index.get_indexer(wanted))


def _names(columns, available):
    if columns is None:
        return list(available)
    result = _ids(columns, 'columns').tolist()
    if not pd.Index(result).isin(available).all():
        raise ValueError('unknown columns')
    return result


def _detach_target_metadata(target):
    """Detach native-copy metadata, including raw.var, not arbitrary uns objects."""
    target.var = _copy_metadata(target.var)
    if target.raw is not None:
        # Raw.var has no public setter. Replace its detached columns in-place;
        # do not rebuild Raw or copy/densify its expression matrix again.
        frame = _copy_metadata(target.raw.var)
        for name in frame.columns:
            target.raw.var[name] = frame[name]
    for key, value in list(target.obsm.items()):
        if isinstance(value, pd.DataFrame):
            target.obsm[key] = _copy_metadata(value)


def _readonly_alias(value):
    """A read-only alias of a NumPy array or SciPy CSR/CSC matrix (same memory), else None.

    The alias shares the buffers of ``value`` and cannot be written through, so an in-place
    write raises instead of changing ``value``; ``value`` itself stays writable and untouched
    (format checks run on the alias, so no cached flag is added to ``value``). A matrix that
    is not in canonical format (sorted indices, no duplicates) gives None: scipy may sort
    such a matrix in place, so it has to be copied.
    """
    def frozen(array):
        out = array.view()
        out.flags.writeable = False
        return out

    if type(value) is np.ndarray:
        return frozen(value)
    if sparse.issparse(value) and value.format in ('csr', 'csc'):
        from copy import copy
        out = copy(value)                      # new matrix object, same buffers and shape
        out.data, out.indices, out.indptr = (frozen(value.data), frozen(value.indices),
                                             frozen(value.indptr))
        return out if out.has_canonical_format else None
    return None


# uns arrays at least this large (e.g. spatial images) are shared read-only; smaller ones are copied.
_UNS_SHARE_BYTES = 1 << 20


def _uns_copy(uns, share):
    """``deepcopy(uns)``; with ``share``, large numeric NumPy arrays in nested dicts are read-only aliases."""
    from copy import deepcopy
    memo = {}

    def walk(mapping):
        for value in mapping.values():
            if isinstance(value, Mapping):
                walk(value)
            elif (type(value) is np.ndarray and value.dtype != object
                  and value.nbytes >= _UNS_SHARE_BYTES):
                memo[id(value)] = _readonly_alias(value)

    if share:
        walk(uns)
    return deepcopy(uns, memo)


def _shared_copy(adata):
    """New AnnData that shares the matrices of ``adata`` read-only (slot-level sharing).

    X, layers, obsm, varm, obsp, varp and raw.X arrays (NumPy, CSR, CSC) are read-only
    aliases of the input's; a function then replaces whole slots instead of copying every
    matrix. Everything else is copied as ``AnnData.copy`` copies it: obs, var, raw.var and
    other slot values (e.g. DataFrame obsm entries) with ``.copy()``, uns with
    ``deepcopy``, except numeric arrays of at least 1 MiB in nested uns dicts (e.g. spatial
    images), which are read-only aliases as well. A view (whose arrays are subsets) is copied in full. An AnnData handed to user
    code (``sctidy_object.adata``, see ``sctidy.core._native``) or wrapped from the user's own AnnData
    (``sctidy_object(adata)``) has every slot copied instead, since the user can still write
    through it. The native-edit baseline is not carried over.
    """
    from sctidy.core._native import is_external, is_uns_exposed, strip
    if adata.is_view:
        result = adata.copy()
        strip(result)
        return result
    exposed = is_external(adata)

    def share(value):
        alias = None if exposed else _readonly_alias(value)
        return value.copy() if alias is None else alias

    def slots(mapping):
        return {key: share(value) for key, value in mapping.items()}

    result = ad.AnnData(
        X=None if adata.X is None else share(adata.X), obs=adata.obs.copy(), var=adata.var.copy(),
        uns=_uns_copy(adata.uns, not (exposed or is_uns_exposed(adata))), obsm=slots(adata.obsm), varm=slots(adata.varm),
        obsp=slots(adata.obsp), varp=slots(adata.varp), layers=slots(adata.layers))
    if adata.raw is not None:
        raw = adata.raw
        result.raw = ad.AnnData(X=share(raw.X), var=raw.var.copy(), varm=slots(raw.varm),
                                obs=pd.DataFrame(index=adata.obs_names))
    strip(result)
    return result


def _table(frame):
    """Return detached native pandas metadata."""
    _columns(frame)
    return _copy_metadata(frame)


def _axis_table(adata, axis, columns):
    _validate(adata)
    frame, id_name = (adata.obs, 'obs_id') if axis == 'obs' else (adata.var, 'feature_id')
    if id_name in frame.columns:
        raise ValueError(f'metadata collides with reserved {id_name}')
    result = frame.loc[:, _names(columns, frame.columns)].copy(deep=True)
    result.insert(0, id_name, frame.index.to_numpy(copy=True))
    return _table(result.reset_index(drop=True))


@sctidy_io(wrap='input')
def get_metadata(data, *, columns=None):
    """Returns cell metadata as a detached DataFrame with an ``obs_id`` first column and a default
    integer index.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``; ``obs`` must not contain a column named ``obs_id``.
    columns : default None
        Unique existing obs column names; ``None`` returns all.

    Returns
    -------
    ``pandas.DataFrame`` with ``obs_id`` plus the requested columns.

    Examples
    --------
    >>> from sctidy.core.single_cell import get_metadata
    >>> table = get_metadata(adata, columns=['sample', 'celltype'])
    """
    return _axis_table(data, 'obs', columns)


@sctidy_io(wrap='input')
def get_features(data, *, columns=None):
    """Returns feature metadata as a detached DataFrame with a ``feature_id`` first column and a
    default integer index.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``; ``var`` must not contain a column named ``feature_id``.
    columns : default None
        Unique existing var column names; ``None`` returns all.

    Returns
    -------
    ``pandas.DataFrame`` with ``feature_id`` plus the requested columns.

    Examples
    --------
    >>> from sctidy.core.single_cell import get_features
    >>> table = get_features(adata, columns=['highly_variable'])
    """
    return _axis_table(data, 'var', columns)


def _embedding(adata, key):
    if not isinstance(key, str) or key not in adata.obsm:
        raise ValueError('provide an existing explicit obsm key')
    value = adata.obsm[key]
    if isinstance(value, pd.DataFrame):
        _columns(value)
        if not value.index.equals(adata.obs_names):
            raise ValueError('embedding index is not aligned with obs_names')
        result = _copy_metadata(value)
    elif isinstance(value, np.ndarray) and value.ndim == 2:
        result = pd.DataFrame(value.copy(), index=adata.obs_names,
                              columns=[f'{key}:{i + 1}' for i in range(value.shape[1])])
    else:
        raise TypeError('obsm embedding must be a two-dimensional ndarray or pandas DataFrame')
    if 'obs_id' in result.columns:
        raise ValueError('embedding column collides with obs_id')
    return result


@sctidy_io(wrap='input')
def get_embedding(data, key):
    """Returns an obsm embedding as a table aligned to obs IDs. ndarray columns are named ``<key>:1``,
    ``<key>:2``, ...; DataFrame embeddings keep their column names and must be indexed by
    obs_names.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    key : required
        Exact existing obsm key (e.g. ``'X_umap'``) holding a 2-D ndarray or DataFrame.

    Returns
    -------
    ``pandas.DataFrame`` with ``obs_id`` followed by the embedding columns.

    Examples
    --------
    >>> from sctidy.core.single_cell import get_embedding
    >>> table = get_embedding(adata, 'X_umap')
    """
    _validate(data)
    result = _embedding(data, key)
    result.insert(0, 'obs_id', data.obs_names.to_numpy(copy=True))
    return _table(result.reset_index(drop=True))


@sctidy_io(wrap='input')
def get_expression(data, *, source=None, obs_ids=None, feature_ids=None,
                   order='original', copy=True, invert=False):
    """Return matrix + axes; never infer biological meaning or gene symbols.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    source : default None
        ``'X'``, an existing ``'layer:<key>'``, or ``'raw'`` (uses the raw feature axis). ``None``
        picks the source registered as raw counts in ``uns['sctidy']['sources']``:
        ``'layer:counts'``, else ``X``, else the only counts source (the object default from
        ``set_default_source`` chooses among several); it raises when there is none.
    obs_ids : default None
        Nonempty unique existing obs IDs; ``None`` selects all.
    feature_ids : default None
        Nonempty unique existing feature IDs of the source; ``None`` selects all.
    order : default 'original'
        ``'original'`` (stored axis order) or ``'request'`` (order of the given IDs).
    copy : default True
        Copy the selected matrix.
    invert : default False
        Keep the complement of each supplied selection in original order: ``obs_ids`` and
        ``feature_ids`` independently on the observation and source feature axes. Empty lists and
        all-false masks keep all; repeated exclusions count once. Selecting an entire axis or
        supplying no selection raises ``ValueError``.

    Returns
    -------
    ``Expression(matrix, obs_ids, feature_ids)`` NamedTuple.

    Examples
    --------
    >>> from sctidy.core.single_cell import get_expression
    >>> expression = get_expression(adata, source='layer:lognorm', feature_ids=['CD3E', 'MS4A1', 'LYZ'], order='request')
    """
    _validate(data)
    if data.isbacked:
        raise ValueError('expression access requires explicit data.to_memory() for backed data')
    if source is None:
        from sctidy.core._sources import COUNTS, resolve_source
        source = resolve_source(data, None, COUNTS)
    if source == 'X':
        matrix, features = data.X, data.var_names
    elif isinstance(source, str) and source.startswith('layer:') and source[6:] in data.layers:
        matrix, features = data.layers[source[6:]], data.var_names
    elif source == 'raw':
        if data.raw is None:
            raise ValueError('raw is absent')
        matrix, features = data.raw.X, data.raw.var_names
    else:
        raise ValueError("source must be 'X', an existing 'layer:<key>', or 'raw'")
    if matrix is None:
        raise ValueError('selected matrix is absent')
    _ids(features, 'source feature IDs')
    _validate_invert(invert, obs_ids, feature_ids)
    oi = _select(data.obs_names, obs_ids, 'obs_ids', order, invert=invert)
    fi = _select(features, feature_ids, 'feature_ids', order, invert=invert)
    # Two-axis advanced indexing retains sparse storage, never calls toarray().
    selected = matrix[np.ix_(oi, fi)]
    if copy:
        selected = selected.copy()
    return Expression(selected, data.obs_names[oi].copy(), features[fi].copy())


@sctidy_io(wrap='input')
@single_threaded
def fetch_data(data, *, obs_columns=None, feature_ids=None, source=None,
               embeddings=None, max_values=1000000, invert=False):
    """Combine explicitly requested columns; obs_columns=None selects no metadata.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    obs_columns : default None
        Obs columns to include as ``obs:<name>``; ``None`` includes no metadata.
    feature_ids : default None
        Nonempty unique feature IDs to include as ``gene:<id>``; requires ``source``.
    source : default None
        Expression source for ``feature_ids`` (``'X'``, ``'layer:<key>'`` or ``'raw'``).
    embeddings : default None
        Unique obsm keys whose columns are added.
    max_values : default 1000000
        Nonnegative integer; raises if ``n_obs`` times the retained feature count exceeds it,
        before densification.
    invert : default False
        Keep the complement of each supplied selection in original order: ``feature_ids`` on the
        source feature axis. Empty lists and all-false masks keep all; repeated exclusions count
        once. Selecting an entire axis or supplying no selection raises ``ValueError``.

    Returns
    -------
    ``pandas.DataFrame`` with ``obs_id`` followed by the requested columns.

    Examples
    --------
    >>> from sctidy.core.single_cell import fetch_data
    >>> table = fetch_data(adata, obs_columns=['celltype'], feature_ids=['CD3E', 'MS4A1'], source='layer:lognorm', embeddings=['X_umap'])
    """
    _validate(data)
    if 'obs_id' in data.obs.columns:
        raise ValueError('metadata collides with reserved obs_id')
    _validate_invert(invert, feature_ids)
    # Build once so hundreds of features do not fragment a DataFrame.
    result = {'obs_id': data.obs_names.to_numpy()}
    for name in _names([] if obs_columns is None else obs_columns, data.obs.columns):
        result[f'obs:{name}'] = data.obs[name].array
    if feature_ids is not None:
        if invert:
            axis = data.raw.var_names if source == 'raw' and data.raw is not None else data.var_names
            wanted = axis[_select(axis, feature_ids, 'feature_ids', invert=True)]
        else:
            wanted = _ids(feature_ids, 'feature_ids')
        if not len(wanted):
            raise ValueError('feature_ids cannot be empty')
        if source is None:
            raise ValueError('expression requires explicit source')
        if isinstance(max_values, bool) or not isinstance(max_values, (int, np.integer)) or max_values < 0:
            raise ValueError('max_values must be a nonnegative integer')
        if data.n_obs * len(wanted) > max_values:
            raise ValueError('expression exceeds max_values before densification')
        expression = get_expression(data, source=source, feature_ids=wanted)
        from sctidy._utils._matrix import _dense_values
        values = _dense_values(expression.matrix)
        for i, name in enumerate(expression.feature_ids):
            result[f'gene:{name}'] = values[:, i]
    if embeddings is not None:
        keys = _ids(embeddings, 'embeddings')
        for key in keys:
            value = _embedding(data, key)
            for i in range(value.shape[1]):
                # DataFrame fields carry meaning; ndarray names are already
                # generated by _embedding, so must not be prefixed twice.
                name = (f'{key}:{value.columns[i]}'
                        if isinstance(data.obsm[key], pd.DataFrame) else value.columns[i])
                if name in result:
                    raise ValueError(f'output column collision: {name}')
                result[name] = value.iloc[:, i].array
    return _table(pd.DataFrame(result, copy=False))


@sctidy_io(wrap='input')
@single_threaded
def subset_by_ids(data, *, obs_ids=None, feature_ids=None):
    """Returns an independent AnnData restricted to the given IDs, keeping complete categorical levels
    and their colour palettes. Emits a warning that inherited representations, induced graphs and
    uns results are retained, not recomputed; raw keeps its own feature axis. It takes exact IDs
    only; the Seurat-style ``subset`` (``sctidy.core.verbs.subset``, ``obj.subset``) takes
    conditions, ID lists or masks. Named ``subset`` up to 0.6.1; the old name still resolves here
    with a ``FutureWarning``.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    obs_ids : default None
        Nonempty unique existing obs IDs; ``None`` keeps all (original order).
    feature_ids : default None
        Nonempty unique existing var IDs; ``None`` keeps all (original order).

    Returns
    -------
    New object of the input type (``AnnData`` or ``sctidy_object``).

    Examples
    --------
    >>> from sctidy.core.single_cell import subset_by_ids
    >>> t_cells = subset_by_ids(adata, obs_ids=adata.obs_names[adata.obs['celltype'] == 'T cell'])
    """
    _validate(data)
    oi = _select(data.obs_names, obs_ids, 'obs_ids')
    fi = _select(data.var_names, feature_ids, 'feature_ids')
    result = data[oi, fi].copy()
    # AnnData's slicing can prune unused categories. Retain complete scientific
    # metadata (levels, ordered flags and nullable dtypes) from the source axes.
    result.obs = _copy_metadata(data.obs.iloc[oi])
    result.var = _copy_metadata(data.var.iloc[fi])
    _detach_target_metadata(result)
    _restore_category_colors(data, result)
    warnings.warn('subset inherits representations and induced graphs; uns results are retained '
                  'and require reassessment, not recomputed. raw retains its own feature axis.',
                  UserWarning, skip_file_prefixes=(_PACKAGE_PREFIX,))
    return result


_PACKAGE_PREFIX = PACKAGE_DIR + os.sep


def _restore_category_colors(source, result):
    """Keep ``uns['<col>_colors']`` aligned with the retained (complete) levels.

    AnnData slicing prunes unused categories and trims their colour lists;
    subset restores the full levels, so the source palette is restored for
    every categorical obs column whose palette matched its level count.
    """
    for name in source.obs.columns:
        key = f'{name}_colors'
        if key not in source.uns or not isinstance(source.obs[name].dtype, pd.CategoricalDtype):
            continue
        colors = source.uns[key]
        try:
            n_colors = len(colors)
        except TypeError:
            continue
        if n_colors == len(source.obs[name].cat.categories):
            result.uns[key] = (colors.copy() if isinstance(colors, np.ndarray) else list(colors))


def _input_table(table):
    if not isinstance(table, pd.DataFrame):
        raise TypeError('table must be a pandas.DataFrame; explicitly convert other table types')
    result = _copy_metadata(table)
    _columns(result)
    return result


def _writable(adata, copy):
    _validate(adata)
    if adata.isbacked:
        raise ValueError('backed writes rejected; explicitly call to_memory() first')
    if adata.is_view and not copy:
        raise ValueError('view writes require copy=True')


def _updated_column(old, incoming, index):
    """Build a detached complete column, preserving target categorical semantics."""
    if old is not None and isinstance(old.dtype, pd.CategoricalDtype):
        categories = old.cat.categories.tolist()
        additions = (incoming.cat.categories.tolist() if isinstance(incoming.dtype, pd.CategoricalDtype)
                     else incoming.dropna().tolist())
        for value in additions:
            if value not in categories:
                categories.append(value)
        result = old.cat.set_categories(categories).copy(deep=True)
        incoming = pd.Series(pd.Categorical(incoming, categories=categories,
                                            ordered=old.cat.ordered), index=incoming.index)
        result.loc[incoming.index] = incoming
        return result
    if old is None:
        if len(incoming) < len(index) and isinstance(incoming.dtype, np.dtype) and incoming.dtype.kind in 'iu':
            # A missing row would upcast NumPy integers to float64 and round long IDs.
            incoming = incoming.astype('UInt64' if incoming.dtype.kind == 'u' else 'Int64')
        return incoming.reindex(index)
    if isinstance(incoming.dtype, pd.CategoricalDtype):
        if len(incoming) == len(index):
            # Full coverage: incoming levels (including unused) and ordered
            # flag are authoritative, regardless of the old non-cat dtype.
            return incoming.reindex(index)
        categories = incoming.cat.categories.tolist()
        for value in old.loc[~old.index.isin(incoming.index)].dropna():
            if value not in categories:
                categories.append(value)
        values = old.astype(object).copy(deep=True)
        values.loc[incoming.index] = incoming.astype(object)
        return pd.Series(pd.Categorical(values, categories=categories,
                                        ordered=incoming.cat.ordered), index=index)
    result = old.copy(deep=True)
    result.loc[incoming.index] = incoming
    return result


@sctidy_io(wrap='input')
@single_threaded
def set_metadata(data, table, *, columns=None, id_column='obs_id', overwrite=False,
                 allow_partial=False, inplace=False):
    """Validate every column, then commit one new obs frame (ID-aligned, atomic).

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` (backed objects rejected; views require ``inplace=False``).
    table : required
        ``pandas.DataFrame`` containing ``id_column`` with unique IDs that all exist in obs_names.
    columns : default None
        Table columns to write; ``None`` writes all except ``id_column``.
    id_column : default 'obs_id'
        Nonempty name of the ID column in ``table``; must not be an obs column.
    overwrite : default False
        Allow replacing existing obs columns.
    allow_partial : default False
        Allow a table covering only some cells; uncovered cells keep old values or get missing
        values.
    inplace : default False
        Modify ``adata`` instead of returning a copy.

    Returns
    -------
    Object of the input type (``AnnData`` or ``sctidy_object``) with updated ``obs`` (a copy unless
    ``inplace=True``).

    Examples
    --------
    >>> from sctidy.core.single_cell import set_metadata
    >>> adata = set_metadata(adata, annotation_table, columns=['cell_label'], id_column='obs_id')
    """
    if not isinstance(inplace, (bool, np.bool_)):
        raise TypeError('inplace must be bool')
    copy = not inplace
    _writable(data, copy)
    if not isinstance(id_column, str) or not id_column:
        raise ValueError('id_column must be a nonempty string')
    if id_column in data.obs.columns:
        raise ValueError(f'metadata collides with ID column {id_column}')
    frame = _input_table(table)
    if id_column not in frame:
        raise ValueError('missing ID column')
    ids = _ids(frame[id_column], id_column)
    if not len(ids):
        raise ValueError('ID table cannot be empty')
    if not ids.isin(data.obs_names).all():
        raise ValueError('table contains extra IDs')
    if not allow_partial and (len(ids) != data.n_obs):
        raise ValueError('full ID coverage required unless allow_partial=True')
    names = _names(columns, frame.columns.drop(id_column))
    if not overwrite and any(name in data.obs for name in names):
        raise ValueError('existing columns require overwrite=True')
    frame.index = ids
    candidate = _copy_metadata(data.obs)
    for name in names:
        candidate[name] = _updated_column(candidate[name] if name in candidate else None,
                                          frame[name], candidate.index)
    # No mutation of data (including copy=False) occurs before this point.
    target = data.copy() if copy else data
    if copy:
        _detach_target_metadata(target)
    target.obs = candidate
    return target


@sctidy_io(wrap='input')
@single_threaded
def map_annotations(data, *, groupby=None, mapping, column, overwrite=False,
                    unmapped='error', inplace=False):
    """Maps group labels (e.g. cluster IDs) to annotations through a dict and writes them to a new obs
    column via ``set_metadata``.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    groupby : default None
        Existing obs column whose values are looked up. ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    mapping : required
        Mapping from group value to annotation; missing-value (NA) keys are not allowed (groups
        absent from the mapping follow ``unmapped``).
    column : required
        Nonempty output obs column name other than ``obs_id``.
    overwrite : default False
        Allow replacing an existing column.
    unmapped : default 'error'
        Policy for unmapped or missing groups: ``'error'``, ``'na'`` (missing value) or ``'keep'``
        (keep the original value; missing stays missing).
    inplace : default False
        Modify ``adata`` instead of returning a copy.

    Returns
    -------
    Object of the input type (``AnnData`` or ``sctidy_object``) with the annotation column (a copy
    unless ``inplace=True``).

    Examples
    --------
    >>> from sctidy.core.single_cell import map_annotations
    >>> adata = map_annotations(adata, groupby='seurat_louvain_res_0_5', mapping={'0': 'T cell', '1': 'B cell', '2': 'Monocyte'}, column='celltype_manual', unmapped='na')
    """
    groupby = resolve_groupby(data, groupby, caller='map_annotations')
    if not isinstance(inplace, (bool, np.bool_)):
        raise TypeError('inplace must be bool')
    copy = not inplace
    _writable(data, copy)
    if not isinstance(groupby, str) or groupby not in data.obs:
        raise ValueError('unknown groupby column')
    if not isinstance(column, str) or not column or column == 'obs_id':
        raise ValueError('annotation column must be a nonempty non-ID name')
    if not isinstance(mapping, Mapping):
        raise TypeError('mapping must be a mapping')
    if unmapped not in ('error', 'na', 'keep'):
        raise ValueError("unmapped must be 'error', 'na', or 'keep'")
    if any(pd.isna(k) for k in mapping):
        raise ValueError('missing mapping keys are not supported; use unmapped policy')
    values = []
    for value in data.obs[groupby]:
        if not pd.isna(value) and value in mapping:
            values.append(mapping[value])
        elif unmapped == 'error':
            raise ValueError('unmapped or missing group')
        else:
            values.append(pd.NA if unmapped == 'na' or pd.isna(value) else value)
    return set_metadata(data, pd.DataFrame({'obs_id': data.obs_names, column: values}),
                        columns=[column], overwrite=overwrite, inplace=not (copy))


@sctidy_io(wrap='input')
@single_threaded
def transfer_annotations(parent, child, *, columns, overwrite=False, inplace=False):
    """Copies obs columns from a child (e.g. a subset) back to the parent by cell ID; parent cells
    absent from the child are handled as in ``set_metadata(allow_partial=True)``.

    Parameters
    ----------
    parent : required
        AnnData or ``sctidy_object`` receiving the columns.
    child : required
        AnnData or ``sctidy_object`` whose obs IDs are a subset of the parent's.
    columns : required
        Unique existing child obs columns to transfer.
    overwrite : default False
        Allow replacing existing parent columns.
    inplace : default False
        Modify ``parent`` instead of returning a copy.

    Returns
    -------
    Parent of the input type (``AnnData`` or ``sctidy_object``) with the transferred columns (a
    copy unless ``inplace=True``).

    Examples
    --------
    >>> from sctidy.core.single_cell import transfer_annotations
    >>> adata = transfer_annotations(adata, t_cells, columns=['subcluster_scanpy_leiden_res_0_5'])
    """
    if not isinstance(inplace, (bool, np.bool_)):
        raise TypeError('inplace must be bool')
    copy = not inplace
    _validate(child)
    names = _names(columns, child.obs.columns)
    table = get_metadata(child, columns=names)
    return set_metadata(parent, table, columns=names, overwrite=overwrite,
                        allow_partial=True, inplace=not (copy))


def _read_embedding_csv(path):
    """Read literal text fields once, without inferring an index or renaming headers."""
    try:
        with Path(path).open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.reader(handle, strict=True)
            header = next(reader, None)
            if not header or (len(header) == 1 and not header[0].strip()):
                raise ValueError('embedding CSV must not be empty or start with a blank line')
            rows = []
            for row in reader:
                if len(row) != len(header):
                    raise ValueError(f'embedding CSV line {reader.line_num} has {len(row)} fields; '
                                     f'expected {len(header)}')
                rows.append(row)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ValueError(f'cannot read embedding CSV {str(path)!r}: {exc}') from exc
    return pd.DataFrame(rows, columns=header)


def _validate_embedding_positions(positions, n_columns):
    """Reject missing labels (-1) before iloc can interpret them as the last column."""
    if len(positions) != 2 or any(i < 0 or i >= n_columns for i in positions):
        raise ValueError('embedding must have exactly two coordinate columns')


def _embedding_frame(frame, obs_names, columns, *, from_csv=False):
    if not frame.shape[0]:
        raise ValueError('embedding input must not be empty')
    if not frame.columns.is_unique:
        raise ValueError('embedding column names must be unique')
    if columns is not None:
        id_col, x_col, y_col = columns
        for col in columns:
            if col not in frame.columns:
                raise ValueError(f'embedding column {col!r} is absent')
        ids = _ids(frame[id_col], 'embedding cell IDs')
        positions = frame.columns.get_indexer([x_col, y_col])
    else:
        id_cols = [c for c in ('cell_id', 'obs_id') if c in frame.columns]
        if not id_cols and not all(isinstance(x, str) for x in frame.index):
            raise ValueError('embedding requires a string index; provide columns=(id_col, x_col, y_col), '
                             'a cell_id column, or a positional ndarray')
        ids = _ids(frame[id_cols[0]] if id_cols else frame.index, 'embedding cell IDs')
        if len(id_cols) == 2 and not ids.equals(_ids(frame['obs_id'], 'embedding obs_id')):
            raise ValueError("'cell_id' and 'obs_id' columns must agree")
        if {'UMAP_1', 'UMAP_2'}.issubset(frame.columns):
            positions = frame.columns.get_indexer(['UMAP_1', 'UMAP_2'])
        else:
            # Rebuilding an index from mixed labels (e.g. None and 1) can change their types.
            excluded = set(id_cols)
            positions = [i for i, label in enumerate(frame.columns) if label not in excluded]
    _validate_embedding_positions(positions, frame.shape[1])
    missing = obs_names.difference(ids).tolist()
    extra = ids.difference(obs_names).tolist()
    if missing or extra:
        raise ValueError(f'embedding IDs must exactly match obs_names; missing={missing[:5]}, extra={extra[:5]}')
    # Select by position so pandas does not treat boolean column labels as a mask.
    selected = frame.iloc[:, positions]
    if not from_csv and any(dtype.kind not in 'iuf' for dtype in selected.dtypes):
        raise ValueError('embedding coordinates must be numeric real values')
    try:
        coords = selected.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError('embedding coordinates must be numeric') from exc
    return coords[ids.get_indexer(obs_names)]


def _check_embedding_destination(adata, key, overwrite):
    """Check the UMAP alias and warn about retained references before replacement."""
    from sctidy.core._adata_utils import _warn_downstream

    reductions = _registry.section(adata, _registry.REDUCTIONS)
    if not isinstance(reductions, Mapping):
        reductions = {}

    def physical(entry):
        name = entry.get('key') if isinstance(entry, Mapping) else entry
        if not isinstance(name, str):
            return None
        return name if name in adata.obsm or name.startswith('X_') else f'X_{name}'

    if key == 'X_umap' and 'umap' in reductions:
        registered = physical(reductions['umap'])
        if registered is not None and registered != key:
            raise ValueError(f"registered 'umap' reduction uses {registered!r}, not target key {key!r}")
    if key not in adata.obsm:
        return
    if not overwrite:
        raise ValueError(f'obsm key {key!r} already exists; pass overwrite=True to replace it')

    defaults = _registry.section(adata, _registry.DEFAULTS)
    default = defaults.get('reduction') if isinstance(defaults, Mapping) else None
    if isinstance(default, str):
        default = reductions.get(default, default)
    if key == physical(default) or any(key == physical(entry) for entry in reductions.values()):
        warnings.warn(f'overwriting registered embedding {key!r}; downstream results or registration '
                      'information may be invalid', UserWarning, skip_file_prefixes=(_PACKAGE_PREFIX,))
    _warn_downstream(adata, change='representation', key=key)


@sctidy_io(wrap='input')
@single_threaded
def set_embedding(data: Data, embedding, *, key='X_umap', columns=None, overwrite=False, inplace=False) -> Data:
    """Import finite two-dimensional coordinates into ``obsm`` without recomputing them.

    DataFrames and CSV files use unique, exact, case-sensitive column names.
    The default CSV header is ``cell_id,UMAP_1,UMAP_2``. Each record must match
    the header width. CSV IDs are literal text, including ``001`` and ``True``.
    Use ``cell_id`` or ``obs_id`` (both must agree row by row regardless of dtype),
    otherwise the unique index. A RangeIndex is not an ID: provide a ``cell_id``
    column, specify ``columns`` or pass a positional ndarray. IDs must be unique,
    nonblank strings covering ``obs_names`` exactly, without numeric coercion or
    whitespace trimming. Rows are reordered to ``obs_names``. Without the pair
    ``UMAP_1``, ``UMAP_2``, exactly two non-ID columns are required. Explicit
    ``columns=(id_col, x_col, y_col)`` overrides all automatic selection.
    Positional arrays are copied before checking finiteness and warning about
    replacement. Masked coordinates are rejected.

    Only ``X_umap`` conflicts with a registered ``umap`` pointing elsewhere.
    Registrations are unchanged. Replacing a key referenced by a reduction or the
    default reduction warns, as do detected downstream dependencies.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` to update.
    embedding : required
        DataFrame, CSV path, or ``(n_obs, 2)`` numeric ndarray.
    key : default 'X_umap'
        Destination ``obsm`` key; must start with ``X_``.
    columns : default None
        For DataFrame and CSV inputs only: ``(id_col, x_col, y_col)`` overrides automatic
        selection. A non-``None`` value raises ``ValueError`` for ndarray inputs.
    overwrite : default False
        Replace an existing destination key; registered-key replacement warns.
    inplace : default False
        Modify and return the input; views are rejected.

    Returns
    -------
    Object of the input type with the imported embedding (copy unless ``inplace=True``).

    Examples
    --------
    >>> from sctidy.core.single_cell import set_embedding
    >>> adata = set_embedding(adata, embedding_table)
    """
    if not isinstance(key, str):
        raise TypeError('key must be a string')
    if not key or not key.startswith('X_'):
        raise ValueError("key must be a nonempty string starting with 'X_'")
    if not isinstance(overwrite, (bool, np.bool_)):
        raise TypeError('overwrite must be bool')
    if not isinstance(inplace, (bool, np.bool_)):
        raise TypeError('inplace must be bool')
    overwrite, inplace = bool(overwrite), bool(inplace)
    if columns is not None:
        if isinstance(embedding, np.ndarray):
            raise ValueError('columns is only supported for DataFrame and CSV inputs, not ndarray inputs')
        if not is_name_sequence(columns) or len(columns) != 3:
            raise ValueError('columns must be a three-item (id_col, x_col, y_col) sequence')
        if any(not isinstance(c, str) or not c.strip() for c in columns) or len(set(columns)) != 3:
            raise ValueError('columns must contain three distinct nonempty strings')
    a, wrapped = _writable_object(data, inplace)
    if isinstance(embedding, (str, Path)):
        coords = _embedding_frame(_read_embedding_csv(embedding), a.obs_names, columns, from_csv=True)
    elif isinstance(embedding, pd.DataFrame):
        coords = _embedding_frame(embedding, a.obs_names, columns)
    elif isinstance(embedding, np.ndarray):
        if embedding.ndim != 2 or embedding.shape[1:] != (2,) or embedding.shape[0] == 0:
            raise ValueError('embedding array must be nonempty with shape (n_obs, 2)')
        if embedding.dtype.kind not in 'iuf':
            raise ValueError('embedding array must contain real numeric values')
        if embedding.shape[0] != a.n_obs:
            raise ValueError(f'embedding has {embedding.shape[0]} rows; expected {a.n_obs}')
        if np.ma.is_masked(embedding):
            raise ValueError('embedding array must not contain masked coordinates')
        coords = np.array(embedding, dtype=np.float64, copy=True)
    else:
        raise TypeError('embedding must be a DataFrame, CSV path, or numpy.ndarray')
    if not np.isfinite(coords).all():
        raise ValueError('embedding coordinates must all be finite')
    _check_embedding_destination(a, key, overwrite)

    def write(target):
        target.obsm[key] = coords

    return _finish_write(data, a, wrapped, inplace, write)


def _writable_object(data, inplace):
    from sctidy.core.tidy_object import sctidy_object
    if type(inplace) is not bool:
        raise TypeError('inplace must be Python bool')
    wrapped = isinstance(data, sctidy_object)
    a = data.adata if wrapped else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _validate(a)
    if a.isbacked:
        raise ValueError('backed writes rejected; explicitly call to_memory() first')
    if inplace and a.is_view:
        raise ValueError('view inplace writes rejected')
    return a, wrapped


def _finish_write(data, a, wrapped, inplace, write):
    """Write results into the input (inplace) or a detached same-type copy."""
    from sctidy.core.tidy_object import sctidy_object
    target = a if inplace else _shared_copy(a)          # matrices shared read-only
    if not inplace:
        _detach_target_metadata(target)
        target.obs = _copy_metadata(a.obs)
    write(target)
    if wrapped:
        return data if inplace else sctidy_object(target, validate=False)
    return target


def _csr_index_dtype(nnz, n_cols):
    """CSR index dtype for ``nnz`` stored entries over ``n_cols`` columns (scipy's rule)."""
    return np.int32 if max(int(nnz), int(n_cols)) <= np.iinfo(np.int32).max else np.int64


def _csr_selected(block, columns, n_cols):
    """CSR over ``n_cols`` columns storing ``block`` (cells x selected) at ``columns``.

    Every value of ``block`` is stored, exact zeros and -0.0 included, so
    ``toarray()`` reproduces a dense matrix holding ``block`` at ``columns`` and
    +0.0 elsewhere bit for bit; unselected columns have no stored entries.
    """
    n_obs, k = block.shape
    dtype = _csr_index_dtype(n_obs * k, n_cols)
    data = np.ascontiguousarray(block, dtype=np.float64).reshape(-1)
    indices = np.tile(np.asarray(columns, dtype=dtype), n_obs)
    indptr = np.arange(n_obs + 1, dtype=dtype) * dtype(k)
    return sparse.csr_matrix((data, indices, indptr), shape=(n_obs, n_cols), copy=False)


def __getattr__(name):
    # ``subset`` was renamed ``subset_by_ids`` after 0.6.1; the old name resolves for one more
    # cycle. It is not a module attribute, so it never clashes with ``sctidy.core.verbs.subset``.
    if name == 'subset':
        warnings.warn('sctidy.core.single_cell.subset is now subset_by_ids (exact IDs only); use '
                      'subset_by_ids, or sctidy.core.verbs.subset / obj.subset for conditions. The '
                      'old name will be removed in a later version.', FutureWarning, stacklevel=2)
        return subset_by_ids
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
