"""Object-produced artifacts that a function reads when its parameter is None.

Default reduction: the embedding to build on, recorded as a user-facing name in
``uns['sctidy']['defaults']['reduction']``. ``run_pca`` records ``'pca'`` when no
reduction or ``'pca'`` is recorded; the integration functions (``run_harmony``,
``run_fastmnn``, ``run_seurat_integration``, ``run_samples_integration``) record
their integrated embedding. ``build_neighbors(reduction=None)`` reads it.

Neighbor graph: ``neighbors_key=None`` takes the one scTidy neighbors graph on the
object (``uns[key]['sctidy_kind'] == 'neighbors'``, written by
``build_neighbors(route='scanpy')``, with both of its ``obsp`` graphs present). It
is read from the graphs themselves, so it is never stale.

Pseudotime: the obs column recorded in ``uns['sctidy']['defaults']['pseudotime']``
by ``run_dpt``, ``run_slingshot`` (unified pseudotime), ``order_monocle3_cells`` /
``run_monocle3_trajectory`` and ``add_monocle2_trajectory_to_anndata``.

An explicit value is always returned unchanged. ``None`` reads the record and
raises, naming the parameter, when it is absent or its target no longer exists.
"""
from collections.abc import Mapping


def _adata(data):
    for name in ('_adata', 'adata'):
        value = getattr(data, name, None)
        if value is not None and hasattr(value, 'uns') and hasattr(value, 'obs'):
            return value
    return data if hasattr(data, 'uns') and hasattr(data, 'obs') else None


def _recorded(adata, field):
    root = adata.uns.get('sctidy') if adata is not None else None
    defaults = root.get('defaults') if isinstance(root, Mapping) else None
    value = defaults.get(field) if isinstance(defaults, Mapping) else None
    return value if isinstance(value, str) else None


def _write(adata, field, value):
    """Set (or with ``value=None`` drop) ``uns['sctidy']['defaults'][field]``; root and defaults are copied."""
    root = adata.uns.get('sctidy')
    root = dict(root) if isinstance(root, Mapping) else {}
    defaults = root.get('defaults')
    defaults = {k: v for k, v in (defaults.items() if isinstance(defaults, Mapping) else ())
                if k != field}
    if value is not None:
        defaults[field] = value
    root['defaults'] = defaults
    adata.uns['sctidy'] = root


# ------------------------------------------------------------------ reduction

def _reduction_present(adata, name):
    from sctidy.core._api_utils import reduction_names
    keys = reduction_names(adata).get(name)
    return bool(keys) and len(keys) == 1


def default_reduction(data):
    """Recorded default reduction name when it resolves to one obsm key, else None."""
    adata = _adata(data)
    name = _recorded(adata, 'reduction')
    return name if name is not None and _reduction_present(adata, name) else None


def record_default_reduction(adata, obsm_key, *, only_replace=None):
    """Record the user-facing name of ``obsm[obsm_key]`` as the default reduction (in place;
    ``adata`` may be AnnData or sctidy_object).

    ``only_replace``: a set of names; a recorded default outside it is kept (``run_pca``
    passes ``{'pca'}`` so it does not replace an integrated embedding). When the key has
    no unique user-facing name the record is dropped, so ``None`` raises instead of
    silently using an older embedding.
    """
    from sctidy.core._api_utils import reduction_name_of
    adata = _adata(adata)
    current = default_reduction(adata)
    if only_replace is not None and current is not None and current not in only_replace:
        return
    _write(adata, 'reduction', reduction_name_of(adata, obsm_key))


def resolve_default_reduction(data, reduction, *, caller, name='reduction'):
    """Return ``reduction``, or for ``None`` the recorded default reduction of ``data``."""
    if reduction is not None:
        return reduction
    found = default_reduction(data)
    if found is not None:
        return found
    recorded = _recorded(_adata(data), 'reduction')
    reason = (f'the recorded reduction {recorded!r} is not a unique obsm embedding' if recorded is not None
              else 'no default reduction is recorded')
    raise ValueError(f"{caller}: {name}=None uses the default reduction "
                     f"(uns['sctidy']['defaults']['reduction']), but {reason}; pass {name} "
                     "explicitly (e.g. 'pca' or 'pca_harmony'); run_pca and the integration "
                     "functions (run_harmony, run_fastmnn, run_seurat_integration, "
                     "run_samples_integration) record it")


# ------------------------------------------------------------- neighbor graph

def neighbors_graphs(data):
    """uns keys of the scTidy neighbors graphs present on ``data`` (both obsp graphs exist)."""
    adata = _adata(data)
    if adata is None:
        return []
    found = []
    for key, info in adata.uns.items():
        if (isinstance(info, Mapping) and info.get('sctidy_kind') == 'neighbors'
                and all(isinstance(info.get(f), str) and info.get(f) in adata.obsp
                        for f in ('distances_key', 'connectivities_key'))):
            found.append(key)
    return found


def resolve_neighbors_key(data, neighbors_key, *, caller, name='neighbors_key'):
    """Return ``neighbors_key``, or for ``None`` the one scTidy neighbors graph of ``data``."""
    if neighbors_key is not None:
        return neighbors_key
    found = neighbors_graphs(data)
    if len(found) == 1:
        return found[0]
    reason = (f'the object holds several ({sorted(found)})' if found
              else 'the object holds none')
    raise ValueError(f"{caller}: {name}=None uses the neighbors graph built by "
                     "build_neighbors(route='scanpy') (uns[<key>] with sctidy_kind 'neighbors' "
                     f"and its obsp graphs), but {reason}; pass {name} explicitly or run "
                     "build_neighbors(route='scanpy')")


# ----------------------------------------------------------------- pseudotime

def default_pseudotime(data):
    """Recorded pseudotime obs column when it is in ``obs``, else None."""
    adata = _adata(data)
    column = _recorded(adata, 'pseudotime')
    return column if column is not None and column in adata.obs else None


def record_pseudotime(adata, column):
    """Record ``column`` as the default pseudotime column (``None`` drops the record; in place).

    ``adata`` may be AnnData or sctidy_object.
    """
    _write(_adata(adata), 'pseudotime', column)


def resolve_pseudotime_column(data, pseudotime_column, *, caller, name='pseudotime_column'):
    """Return ``pseudotime_column``, or for ``None`` the pseudotime column recorded on ``data``.

    ``data`` is AnnData or sctidy_object; tables have no record and need an explicit column.
    """
    if pseudotime_column is not None:
        return pseudotime_column
    adata = _adata(data)
    if adata is None:
        raise ValueError(f'{caller}: {name}=None reads the pseudotime column recorded on an '
                         f'AnnData/sctidy_object; a table needs {name} explicitly')
    column = default_pseudotime(adata)
    if column is not None:
        return column
    recorded = _recorded(adata, 'pseudotime')
    reason = (f'the recorded column {recorded!r} is not an obs column' if recorded is not None
              else 'no pseudotime column is recorded')
    raise ValueError(f"{caller}: {name}=None uses the pseudotime column recorded on the object "
                     f"(uns['sctidy']['defaults']['pseudotime']), but {reason}; pass {name} "
                     'explicitly; run_dpt, run_slingshot, order_monocle3_cells / '
                     'run_monocle3_trajectory and add_monocle2_trajectory_to_anndata record it')


def prune_artifact_records(adata):
    """Drop default reduction / pseudotime records whose target is gone (the uns root is copied)."""
    if _recorded(adata, 'reduction') is not None and default_reduction(adata) is None:
        _write(adata, 'reduction', None)
    if _recorded(adata, 'pseudotime') is not None and default_pseudotime(adata) is None:
        _write(adata, 'pseudotime', None)


def _rename_obs_records(adata, mapping):
    """Move live obs references once, including simultaneous swaps. Keep past step records intact."""
    root = adata.uns.get('sctidy')
    if not isinstance(root, Mapping):
        return
    for section, fields in (('defaults', ('idents', 'pseudotime')), ('spatial', ('library_column',))):
        values = root.get(section)
        if not isinstance(values, Mapping):
            continue
        updates = {field: mapping[values[field]] for field in fields
                   if isinstance(values.get(field), str) and values[field] in mapping}
        if updates:
            root = {**root, section: {**values, **updates}}
    if root is not adata.uns['sctidy']:
        adata.uns['sctidy'] = root
