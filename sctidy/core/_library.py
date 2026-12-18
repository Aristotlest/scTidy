"""Spatial library column: the obs column that separates libraries (tissue sections) when a function gets ``library_column=None``.

The object records it in ``uns['sctidy']['spatial']['library_column']``. The
spatial readers (``read_visium``, ``read_visium_hd``, ``read_stereoseq``, and
``read_sc_object``/``load_samples`` through them) write ``obs['library_id']`` and
record that column. Subsetting and saving keep the record;
``run_samples_integration`` carries it to the merged object when every sample
records the same column, and ``split_by_sample`` / ``split_by_ident`` drop it
from a sample whose ``obs`` no longer holds the column. Single-cell objects
record none. Spatial functions that separate libraries resolve ``None`` with
:func:`resolve_library_column`; an explicit column is always used as given.
"""
from collections.abc import Mapping

READER_COLUMN = 'library_id'


def _adata(data):
    for name in ('_adata', 'adata'):
        value = getattr(data, name, None)
        if value is not None and hasattr(value, 'uns') and hasattr(value, 'obs'):
            return value
    return data if hasattr(data, 'uns') and hasattr(data, 'obs') else None


def _record(adata):
    root = adata.uns.get('sctidy') if adata is not None else None
    spatial = root.get('spatial') if isinstance(root, Mapping) else None
    column = spatial.get('library_column') if isinstance(spatial, Mapping) else None
    return column if isinstance(column, str) else None


def recorded_library_column(data):
    """Library column recorded on an AnnData/sctidy_object, or None.

    A recorded column that is no longer in ``obs`` (or a malformed record) gives None.
    """
    adata = _adata(data)
    column = _record(adata)
    return column if column is not None and column in adata.obs else None


def record_library_column(adata, column):
    """Record ``column`` in ``uns['sctidy']['spatial']['library_column']`` (the uns root is copied)."""
    root = adata.uns.get('sctidy')
    root = dict(root) if isinstance(root, Mapping) else {}
    spatial = root.get('spatial')
    root['spatial'] = {**(spatial if isinstance(spatial, Mapping) else {}), 'library_column': column}
    adata.uns['sctidy'] = root


def prune_library_record(adata):
    """Drop the library-column record when its column is no longer in ``obs`` (the uns root is copied)."""
    column = _record(adata)
    if column is None or column in adata.obs:
        return
    root = dict(adata.uns['sctidy'])
    spatial = {k: v for k, v in root['spatial'].items() if k != 'library_column'}
    if spatial:
        root['spatial'] = spatial
    else:
        del root['spatial']
    adata.uns['sctidy'] = root


def shared_library_column(parts):
    """The library column recorded on every AnnData of ``parts`` (and present in each obs), else None."""
    found = {recorded_library_column(part) for part in parts}
    return found.pop() if len(found) == 1 else None


def resolve_library_column(data, library_column, *, caller, name='library_column'):
    """Return ``library_column``, or for ``None`` the library column recorded on ``data``.

    ``data`` is AnnData or sctidy_object. An explicit value is returned unchanged
    (the caller validates it). ``None`` takes ``uns['sctidy']['spatial']['library_column']``
    when that column is in ``obs`` and raises otherwise, naming the parameter.
    """
    if library_column is not None:
        return library_column
    column = recorded_library_column(data)
    if column is not None:
        return column
    recorded = _record(_adata(data))
    reason = (f"the recorded library column {recorded!r} is not an obs column" if recorded is not None
              else 'no library column is recorded (the spatial readers record '
                   f"{READER_COLUMN!r}; single-cell objects record none)")
    raise ValueError(f"{caller}: {name}=None uses the library column recorded on the object "
                     f"(uns['sctidy']['spatial']['library_column']), but {reason}; pass {name} "
                     "explicitly, the obs column that labels libraries or tissue sections")
