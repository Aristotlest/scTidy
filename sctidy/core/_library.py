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
from sctidy.core import _registry as registry

READER_COLUMN = 'library_id'


def _adata(data):
    for name in ('_adata', 'adata'):
        value = getattr(data, name, None)
        if value is not None and hasattr(value, 'uns') and hasattr(value, 'obs'):
            return value
    return data if hasattr(data, 'uns') and hasattr(data, 'obs') else None


def _record(adata):
    return registry.string(adata, 'library_column', section=registry.SPATIAL)


def recorded_library_column(data):
    """Library column recorded on an AnnData/sctidy_object, or None.

    A recorded column that is no longer in ``obs`` (or a malformed record) gives None.
    """
    adata = _adata(data)
    column = _record(adata)
    return column if column is not None and column in adata.obs else None


def record_library_column(adata, column):
    """Record ``column`` in ``uns['sctidy']['spatial']['library_column']`` (the uns root is copied)."""
    registry.set_field(adata, 'library_column', column, section=registry.SPATIAL)


def prune_library_record(adata):
    """Drop the library-column record when its column is no longer in ``obs`` (the uns root is copied)."""
    column = _record(adata)
    if column is None or column in adata.obs:
        return
    registry.drop_field(adata, 'library_column', section=registry.SPATIAL, drop_empty_section=True)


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
