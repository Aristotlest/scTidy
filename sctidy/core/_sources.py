"""Pick an expression source from the source registry when a function gets ``source=None``.

Loaders register ``X`` and ``layers['counts']`` as ``kind='counts'``;
``normalize_log1p`` registers its output layer (and ``X`` with ``set_x=True``)
as ``kind='log1p_normalized'``; the Seurat reader registers ``layers['data']`` as
``log1p_normalized`` when it reproduces LogNormalize. The registry lives in
``uns['sctidy']['sources']`` and the object default in
``uns['sctidy']['defaults']['source']`` (``sctidy_object.set_default_source``).
"""

from collections.abc import Mapping
import warnings

import pandas as pd

from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core import _registry as registry

COUNTS = 'counts'
LOG1P = 'log1p_normalized'

_WHAT = {COUNTS: 'raw counts', LOG1P: 'natural-log1p normalized values'}
_HINT = {COUNTS: "'layer:counts' as loaded",
         LOG1P: "'layer:lognorm' after normalize_log1p, 'layer:data' for a Seurat object"}


def _registry(adata):
    sources = registry.section(adata, registry.SOURCES)
    default = registry.field(adata, 'source', section=registry.DEFAULTS)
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


def resolve_scaled_source(adata, source, *, caller):
    """Return ``source``, or for ``None`` ``'layer:scaled'`` (the ``scale_data`` output layer).

    Never falls back to counts or log1p values: that would change what the result means.
    """
    if source is not None:
        return source
    adata = getattr(adata, 'adata', adata)
    if 'scaled' in getattr(adata, 'layers', ()):
        return 'layer:scaled'
    raise ValueError(f"{caller}: source=None uses layers['scaled'], which is absent; run scale_data "
                     "first or pass source explicitly (e.g. 'layer:scaled' or 'layer:lognorm')")


def _feature_axis(adata, source):
    if source == 'raw':
        return adata.raw.var_names if adata.raw is not None else None
    return adata.var_names


def _numeric_obs_column(series):
    if isinstance(series, pd.DataFrame):
        return False
    if pd.api.types.is_bool_dtype(series.dtype) or pd.api.types.is_complex_dtype(series.dtype):
        return False
    return bool(pd.api.types.is_numeric_dtype(series.dtype))


def _require_numeric_obs(series, feature):
    """Raise a uniform ValueError unless ``series`` is a real numeric obs column."""
    if isinstance(series, pd.DataFrame):
        raise ValueError(f'obs has duplicate columns named {feature!r}; cannot use an ambiguous '
                         f'obs column as a continuous feature')
    if _numeric_obs_column(series):
        return
    dtype = series.dtype
    hint = ''
    if not pd.api.types.is_numeric_dtype(dtype):
        hint = f"; pass cell_type_column={feature!r} for categorical colouring"
    raise ValueError(f'obs feature {feature!r} must be numeric non-boolean real (got {dtype}){hint}')


def resolve_feature_source(adata, feature, source=None):
    """Return the source to read one feature from when ``source=None``.

    Explicit sources are returned unchanged. For ``None`` the registered
    natural-log1p source is resolved as by ``resolve_source``. A feature found
    on that source's feature axis is a gene feature (and wins a name also
    present as a numeric non-boolean real ``obs`` column, with a warning); a
    duplicate ``obs`` column name does not prevent this lookup. A feature
    absent from the axis but present as a numeric non-boolean real ``obs``
    column resolves to ``'obs'``; with no expression source registered this
    fallback applies only when the feature is not in ``var_names`` or
    ``raw.var_names``. When several expression sources are registered without
    a usable default, the ambiguity error is raised if the feature is on any
    candidate feature axis (or is unknown), rather than silently choosing obs.
    Duplicate ``obs`` columns raise when obs is needed; non-real or
    non-numeric ``obs`` columns and unknown features raise ``ValueError``.
    """
    if source is not None:
        return source
    adata = getattr(adata, 'adata', adata)
    obs = adata.obs
    in_obs = feature in obs.columns
    duplicate_obs = bool((obs.columns == feature).sum() > 1) if in_obs else False
    source_error = None
    try:
        gene_source = resolve_source(adata, None, LOG1P)
    except ValueError as exc:
        gene_source = None
        source_error = exc
        candidates = sources_of_kind(adata, LOG1P)
        pick = [k for k in candidates if k.startswith('layer:')] or candidates
        # Ambiguous sources check the same candidates the error names; with none
        # registered any default feature axis still marks the name as a gene.
        axes = ([_feature_axis(adata, k) for k in pick] if len(pick) > 1
                else [adata.var_names, _feature_axis(adata, 'raw')])
        for axis in axes:
            if axis is not None and feature in axis:
                raise source_error
    gene_present = False
    if gene_source is not None:
        axis = _feature_axis(adata, gene_source)
        gene_present = axis is not None and feature in axis
    if gene_present:
        if in_obs and not duplicate_obs and _numeric_obs_column(obs[feature]):
            warnings.warn(f'feature {feature!r} exists in both the resolved expression source '
                          f'({gene_source!r}) and obs; using the expression source. Pass '
                          f"source='obs' to plot the metadata column.", UserWarning,
                          skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        return gene_source
    if in_obs:
        if duplicate_obs:
            raise ValueError(f'obs has duplicate columns named {feature!r}; cannot resolve the '
                             f'feature source unambiguously')
        _require_numeric_obs(obs[feature], feature)
        return 'obs'
    if gene_source is not None:
        raise ValueError(f'feature {feature!r} is not on the feature axis of the resolved '
                         f'expression source {gene_source!r} and is not an obs column')
    raise source_error
