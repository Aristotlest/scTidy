"""Active identity: the obs column that groups cells by identity when a function gets ``groupby=None``.

The object records it in ``uns['sctidy']['defaults']['idents']``. ``set_idents``
writes it, ``find_clusters`` and ``run_samples_clustering`` set it to their last
or chosen cluster column, and the R import records the Seurat ``Idents``.
Functions that group the cells of one object by identity resolve ``None`` with
:func:`resolve_groupby`; an explicit column is always used as given.
"""
import pandas as pd

from sctidy.core import _registry as registry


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
    column = registry.string(adata, 'idents', section=registry.DEFAULTS)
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
    if adata is None:
        raise ValueError(f"{caller}: {name}=None reads the active identity of an AnnData or "
                         f"sctidy_object, but got {type(data).__name__}; pass {name} explicitly")
    recorded = registry.field(adata, 'idents', section=registry.DEFAULTS)
    reason = (f"the active identity {recorded!r} is not an obs column" if recorded is not None
              else 'no active identity is recorded')
    raise ValueError(f"{caller}: {name}=None uses the active identity "
                     f"(uns['sctidy']['defaults']['idents']), but {reason}; pass {name} "
                     "explicitly or set the active identity with set_idents (find_clusters and "
                     "run_samples_clustering set it)")


#: obs names recognised as the sample column; readers rename ``orig.ident`` to ``orig_ident``.
SAMPLE_CANDIDATES = ('sample_id', 'sample', 'orig.ident', 'orig_ident')


def sample_candidates(data):
    """Recognised sample column names in ``obs`` (or in a metadata DataFrame), in fixed order."""
    adata = _adata(data)
    frame = data if isinstance(data, pd.DataFrame) else None if adata is None else adata.obs
    return [] if frame is None else [c for c in SAMPLE_CANDIDATES if c in frame]


def default_sample(data):
    """Recorded default sample column when it is still in ``obs``, else None."""
    adata = _adata(data)
    if adata is None:
        return None
    column = registry.string(adata, 'sample', section=registry.DEFAULTS)
    return column if column is not None and column in adata.obs else None


def resolve_sample_column(data, sample_column, *, name='sample_column', caller):
    """Return ``sample_column``, or for ``None`` the sample column of ``data``.

    An explicit value is returned unchanged (the caller validates it). ``None``
    takes ``uns['sctidy']['defaults']['sample']`` when that column is in ``obs``,
    else the only ``SAMPLE_CANDIDATES`` column; several or none raise. A metadata
    DataFrame has no recorded default, so only its column names are used.
    """
    if sample_column is not None:
        return sample_column
    column = default_sample(data)
    if column is not None:
        return column
    found = sample_candidates(data)
    if len(found) == 1:
        return found[0]
    where = 'the metadata table' if isinstance(data, pd.DataFrame) else 'obs'
    if found:
        reason = f"{where} has several sample columns ({', '.join(found)})"
    else:
        reason = f"{where} has none of {', '.join(SAMPLE_CANDIDATES)}"
    raise ValueError(f"{caller}: {name}=None uses the default sample column "
                     f"(uns['sctidy']['defaults']['sample']) or the only recognised one, but "
                     f"no usable default is recorded and {reason}; pass {name} explicitly or "
                     "record it with set_default_sample")


def resolve_pseudobulk_groupby(data, groupby, *, caller):
    """``resolve_groupby``, falling back to the ``group`` column ``aggregate_pseudobulk`` writes."""
    try:
        return resolve_groupby(data, groupby, caller=caller)
    except ValueError:
        if 'group' in _adata(data).obs:
            return 'group'
        raise


def record_default_sample(adata):
    """Reader hook: record the only recognised sample column unless a default exists (in place)."""
    adata = _adata(adata)
    if adata is None or registry.field(adata, 'sample', section=registry.DEFAULTS) is not None:
        return
    found = sample_candidates(adata)
    if len(found) == 1:
        registry.set_field(adata, 'sample', found[0], section=registry.DEFAULTS, on_malformed='skip')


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
    root = registry.root(adata, strict=True)
    if not isinstance(root, dict):
        raise ValueError('uns[sctidy] must be a mapping')
    defaults = registry.section(adata, registry.DEFAULTS, strict=True)
    if not isinstance(defaults, dict):
        raise ValueError("uns[sctidy]['defaults'] must be a mapping")
    initial = {
        registry.SOURCES: {}, registry.REDUCTIONS: {}, 'schema_version': registry.SCHEMA_VERSION,
    }
    updates = {key: value for key, value in initial.items() if key not in root}
    updates[registry.DEFAULTS] = {**defaults, 'idents': column}
    registry.update_root(adata, updates)
    adata.obs[column] = values
