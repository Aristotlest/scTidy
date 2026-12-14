"""Pick an expression source from the source registry when a function gets ``source=None``.

Loaders register ``X`` and ``layers['counts']`` as ``kind='counts'``;
``normalize_log1p`` registers its output layer (and ``X`` with ``set_x=True``)
as ``kind='log1p_normalized'``; the Seurat reader registers ``layers['data']`` as
``log1p_normalized`` when it reproduces LogNormalize. The registry lives in
``uns['sctidy']['sources']`` and the object default in
``uns['sctidy']['defaults']['source']`` (``sctidy_object.set_default_source``).
"""

from collections.abc import Mapping

COUNTS = 'counts'
LOG1P = 'log1p_normalized'

_WHAT = {COUNTS: 'raw counts', LOG1P: 'natural-log1p normalized values'}
_HINT = {COUNTS: "'layer:counts' as loaded",
         LOG1P: "'layer:lognorm' after normalize_log1p, 'layer:data' for a Seurat object"}


def _registry(adata):
    uns = getattr(adata, 'uns', None)
    root = uns.get('sctidy') if isinstance(uns, Mapping) else None
    if not isinstance(root, Mapping):
        return {}, None
    sources = root.get('sources')
    defaults = root.get('defaults')
    sources = sources if isinstance(sources, Mapping) else {}
    default = defaults.get('source') if isinstance(defaults, Mapping) else None
    return sources, default


def _present(adata, key):
    if key == 'X':
        return adata.X is not None
    if key == 'raw':
        return adata.raw is not None
    return isinstance(key, str) and key.startswith('layer:') and key[6:] in adata.layers


def registered_kind(adata, source):
    """Registered ``kind`` of ``source``, or ``None`` when it is not registered."""
    entry = _registry(adata)[0].get(source)
    return entry.get('kind') if isinstance(entry, Mapping) else None


def sources_of_kind(adata, kind):
    """Present sources registered as ``kind``, in registry order."""
    sources = _registry(adata)[0]
    return [k for k, e in sources.items()
            if isinstance(e, Mapping) and e.get('kind') == kind and _present(adata, k)]


def resolve_source(adata, source, kind, *, strict=False):
    """Return ``source``, or for ``None`` the one present source registered as ``kind``.

    ``adata`` is AnnData or sctidy_object. Explicit sources are returned unchanged unless
    ``strict`` (below) rejects them.
    ``kind`` is ``'counts'`` or ``'log1p_normalized'``. For ``None``: counts take
    ``layer:counts``, else ``X``, else the only counts source; log1p values take the
    only such layer, else the only such source. Among several candidates the object
    default (``set_default_source``) is taken when it is one of them; otherwise
    several candidates, or none, raise.
    With ``strict=True`` an explicit source registered as the other kind raises.
    """
    if kind not in _WHAT:
        raise ValueError(f'unknown source kind {kind!r}')
    if source is not None and not strict:
        return source
    adata = getattr(adata, 'adata', adata)        # sctidy_object -> AnnData
    if not hasattr(adata, 'layers'):
        if source is None:
            raise TypeError('source=None needs AnnData or sctidy_object input to read the registry')
        return source
    found = sources_of_kind(adata, kind)
    if source is not None:
        other = LOG1P if kind == COUNTS else COUNTS
        if strict and registered_kind(adata, source) == other:
            hint = f" (registered {kind} source: {', '.join(found)})" if found else ''
            raise ValueError(f'source {source!r} is registered as {_WHAT[other]}; this function needs '
                             f'{_WHAT[kind]}{hint}')
        return source
    if kind == COUNTS:
        for key in ('layer:counts', 'X'):
            if key in found:
                return key
        pick = found
    else:
        pick = [k for k in found if k.startswith('layer:')] or found
    if len(pick) == 1:
        return pick[0]
    if not pick:
        raise ValueError(f"source=None needs a source registered as kind={kind!r} ({_WHAT[kind]}) in "
                         f"uns['sctidy']['sources'] and there is none; pass source explicitly "
                         f"({_HINT[kind]})")
    default = _registry(adata)[1]
    if default in pick:          # set_default_source chooses among several
        return default
    raise ValueError(f"several sources are registered as kind={kind!r} ({', '.join(pick)}); pass "
                     f"source explicitly or choose one with sctidy_object.set_default_source")
