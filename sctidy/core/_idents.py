"""Active identity: the obs column that groups cells by identity when a function gets ``groupby=None``.

The object records it in ``uns['sctidy']['defaults']['idents']``. ``set_idents``
writes it, ``find_clusters`` and ``run_samples_clustering`` set it to their last
or chosen cluster column, and the R import records the Seurat ``Idents``.
Functions that group the cells of one object by identity resolve ``None`` with
:func:`resolve_groupby`; an explicit column is always used as given.
"""
from collections.abc import Mapping

import pandas as pd


def _adata(data):
    for name in ('_adata', 'adata'):
        value = getattr(data, name, None)
        if value is not None and hasattr(value, 'uns') and hasattr(value, 'obs'):
            return value
    return data if hasattr(data, 'uns') and hasattr(data, 'obs') else None


def active_ident(data):
    """Column recorded as the active identity of an AnnData/sctidy_object, or None.

    A recorded column that is no longer in ``obs`` (or a malformed record) gives None.
    """
    adata = _adata(data)
    if adata is None:
        return None
    root = adata.uns.get('sctidy')
    defaults = root.get('defaults') if isinstance(root, Mapping) else None
    column = defaults.get('idents') if isinstance(defaults, Mapping) else None
    return column if isinstance(column, str) and column in adata.obs else None


def resolve_groupby(data, groupby, *, name='groupby', caller):
    """Return ``groupby``, or for ``None`` the active identity column of ``data``.

    ``data`` is AnnData or sctidy_object. An explicit value is returned unchanged
    (the caller validates it). ``None`` takes ``uns['sctidy']['defaults']['idents']``
    when that column is in ``obs`` and raises otherwise, naming the parameter.
    """
    if groupby is not None:
        return groupby
    column = active_ident(data)
    if column is not None:
        return column
    adata = _adata(data)
    recorded = None
    if adata is not None:
        root = adata.uns.get('sctidy')
        defaults = root.get('defaults') if isinstance(root, Mapping) else None
        recorded = defaults.get('idents') if isinstance(defaults, Mapping) else None
    reason = (f"the active identity {recorded!r} is not an obs column" if recorded is not None
              else 'no active identity is recorded')
    raise ValueError(f"{caller}: {name}=None uses the active identity "
                     f"(uns['sctidy']['defaults']['idents']), but {reason}; pass {name} "
                     "explicitly or set the active identity with set_idents (find_clusters and "
                     "run_samples_clustering set it)")


def identity_values(obs, column, *, levels=None, ordered=None):
    """Validated categorical identity labels of ``obs[column]`` (checks of ``set_idents``)."""
    if ordered is not None and not isinstance(ordered, bool):
        raise TypeError('ordered must be bool or None')
    if column not in obs:
        raise ValueError(f'unknown metadata column {column!r}')
    s = obs[column]
    if levels is not None:
        if isinstance(levels, str):
            raise TypeError('levels must be a sequence of categories, not a string')
        cats = list(levels)
        if (len(cats) != len(set(cats)) or not cats
                or any(pd.isna(x) or (isinstance(x, str) and not x.strip()) for x in cats)):
            raise ValueError('levels must be nonempty, unique, nonmissing categories')
        if not all(isinstance(x, str) for x in cats):
            raise TypeError('levels must use homogeneous string categories')
    elif isinstance(s.dtype, pd.CategoricalDtype):
        cats = list(s.cat.categories)
    else:
        vals = s.dropna().tolist()
        if any(not isinstance(x, str) for x in vals):
            raise TypeError('identity labels must be strings; convert explicitly')
        if any(not x.strip() for x in vals):
            raise ValueError('identity labels cannot be empty or whitespace')
        cats = list(dict.fromkeys(vals))
    if any(isinstance(x, str) and not x.strip() for x in cats):
        raise ValueError('identity labels cannot be empty or whitespace')
    missing = set(s.dropna().tolist()).difference(cats)
    if missing:
        raise ValueError(f'levels omit observed labels: {sorted(missing)}')
    isord = ordered if ordered is not None else (
        s.cat.ordered if isinstance(s.dtype, pd.CategoricalDtype) else False)
    result = pd.Series(pd.Categorical(s, categories=cats, ordered=isord), index=s.index, name=s.name)
    if result.isna().sum() > s.isna().sum():
        raise ValueError('identity levels would discard observed labels')
    return result


def record_idents(adata, column, values):
    """Write ``values`` to ``obs[column]`` and record ``column`` as the active identity (in place)."""
    root = adata.uns.get('sctidy', {})
    if not root and 'sctidy' not in adata.uns:
        root = {}
    if not isinstance(root, dict):
        raise ValueError('uns[sctidy] must be a mapping')
    if 'defaults' in root and not isinstance(root.get('defaults'), dict):
        raise ValueError("uns[sctidy]['defaults'] must be a mapping")
    # Copy the root and defaults: a result may share nested uns dicts with its input.
    root = dict(root)
    for key in ('sources', 'reductions'):
        root.setdefault(key, {})
    root.setdefault('schema_version', '1.0')
    root['defaults'] = {**root.get('defaults', {}), 'idents': column}
    adata.uns['sctidy'] = root
    adata.obs[column] = values
