"""Hierarchical consensus of several cell-label predictions.

Combines prediction columns from different annotation methods (for example
``run_singler``, ``run_celltypist`` and ``run_seurat_label_transfer``) using a
label hierarchy: where the methods agree the shared label is kept, otherwise
the result falls back to the deepest shared ancestor (lowest common ancestor),
and to no label when the predictions share no ancestor.
"""
import numbers
from collections.abc import Mapping

import numpy as np
import pandas as pd

from sctidy.core import _registry
from sctidy.core._adata_utils import _native_adata as _native
from sctidy.core._adata_utils import _copy_uns, _target
from sctidy._utils.checks import _mapping
from sctidy._utils.checks import _bool_flag as _bool
from sctidy.core.single_cell import _writable
from sctidy.core._boundary import sctidy_io

__all__ = ['consensus_labels']
_METHOD = 'hierarchical_consensus_v1'
_STATUS = ['agree', 'majority', 'ancestor', 'conflict', 'none']


def _is_missing(value):
    return value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value))


def _node(value, what):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (str, numbers.Integral)):
        raise ValueError(f'{what} must be strings (got {value!r})')
    value = str(value)
    if not value.strip():
        raise ValueError(f'{what} must be nonblank')
    return value


def _paths(hierarchy):
    """Label -> tuple path (root first, ending at the label) and the node order."""
    raw = []
    if isinstance(hierarchy, pd.DataFrame):
        if hierarchy.shape[1] == 0 or hierarchy.shape[0] == 0:
            raise ValueError('hierarchy DataFrame must have rows and level columns')
        for row in hierarchy.itertuples(index=False):
            path = []
            ended = False
            for value in row:
                if _is_missing(value):
                    ended = True
                    continue
                if ended:
                    raise ValueError('hierarchy rows must not have a missing level above a named one')
                path.append(_node(value, 'hierarchy levels'))
            if not path:
                raise ValueError('hierarchy rows must name at least one level')
            raw.append(path)
    elif isinstance(hierarchy, Mapping):
        if not hierarchy:
            raise ValueError('hierarchy must not be empty')
        for label, path in hierarchy.items():
            label = _node(label, 'hierarchy labels')
            if isinstance(path, (str, bytes)) or not hasattr(path, '__iter__'):
                raise ValueError('hierarchy values must be sequences of ancestors (root first)')
            path = [_node(x, 'hierarchy paths') for x in path]
            if not path or path[-1] != label:
                path.append(label)
            raw.append(path)
    else:
        raise TypeError('hierarchy must be a mapping label -> ancestors (root first) or a DataFrame '
                        'with one column per level (coarse to fine)')
    parent = {}
    order = []
    for path in raw:
        if len(set(path)) != len(path):
            raise ValueError(f'hierarchy path repeats a node: {path!r}')
        for depth, node in enumerate(path):
            up = path[depth - 1] if depth else None
            if node in parent and parent[node] != up:
                raise ValueError(f'hierarchy node {node!r} has two parents: {parent[node]!r} and {up!r}')
            if node not in parent:
                parent[node] = up
                order.append(node)
    paths = {}
    for node in order:
        path = [node]
        while parent[path[-1]] is not None:
            path.append(parent[path[-1]])
        paths[node] = tuple(reversed(path))
    return paths, order


def _resolve(votes, paths, min_agree):
    """Consensus node for one tuple of non-missing votes."""
    n_voters = len(votes)
    if n_voters == 0:
        return None, 'none', 0, 0
    k = n_voters if min_agree is None else min_agree
    if n_voters < k:
        return None, 'conflict', 0, 0
    vpaths = [paths[v] for v in votes]
    for depth in range(max(len(p) for p in vpaths), 0, -1):
        support = {}
        for p in vpaths:
            if len(p) >= depth:
                support[p[depth - 1]] = support.get(p[depth - 1], 0) + 1
        best = max(support.values())
        winners = [node for node, n in support.items() if n == best]
        if best >= k and len(winners) == 1:
            node = winners[0]
            exact = all(v == node for v in votes if paths[v][:depth] == paths[node])
            if not exact:
                status = 'ancestor'
            else:
                status = 'agree' if best == n_voters else 'majority'
            return node, status, best, depth
    return None, 'conflict', 0, 0


@sctidy_io
def consensus_labels(data, columns, *, hierarchy, min_agree=None, abstain=None,
                     return_type='query', key_added='consensus', overwrite=False,
                     inplace=False):
    """Combine several label predictions into one label using a label hierarchy.

    For each cell, the non-missing predictions in ``columns`` vote. With ``min_agree=None`` all of
    them must agree: if they name the same label it is kept (status ``'agree'``); otherwise the
    deepest hierarchy node shared by all predictions (their lowest common ancestor) is used
    (``'ancestor'``), and no label is given when they share no node (``'conflict'``). With an
    integer ``min_agree`` the deepest node supported by at least that many predictions is used
    (``'majority'`` when it is a predicted label with dissenting votes); a tie between nodes at
    one depth moves up a level. Cells without any prediction get status ``'none'``.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` (in memory) with the prediction columns in ``obs``.
    columns : required
        Sequence of at least two distinct ``obs`` column names holding predicted labels (for
        example ``['singler_labels', 'celltypist_labels', 'transfer_predicted_id']``).
    hierarchy : required
        Label tree. Either a mapping ``label -> ancestors`` listed root first (the label itself may
        end the list or is appended), or a DataFrame with one column per level, coarse to fine,
        where each row is a path (missing values end a path early). Node names must be unique
        across the tree; every predicted label must be a node (any depth).
    min_agree : default None
        ``None`` (all non-missing predictions must support the result) or a positive integer number
        of predictions that must support it.
    abstain : default None
        Optional sequence of labels treated as no prediction (for example ``['Unassigned']``), in
        addition to missing values.
    return_type : default 'query'
        ``'query'``, ``'predictions'`` or ``'both'``.
    key_added : default 'consensus'
        Non-blank key without whitespace or ``/`` used to name outputs.
    overwrite : default False
        Bool; required to replace existing outputs with the same key.
    inplace : default False
        Bool; write into ``data`` (not allowed with ``return_type='predictions'``).

    Returns
    -------
    Object of the input type (``'query'``) with obs ``<key>_label`` (consensus node, NaN for
    ``'conflict'``/``'none'``), ``<key>_status`` (``'agree'``, ``'majority'``, ``'ancestor'``,
    ``'conflict'``, ``'none'``), ``<key>_n_agree`` (predictions supporting the label),
    ``<key>_n_voters`` (non-missing predictions) and ``<key>_depth`` (depth of the label, 1 = top
    level, 0 without a label), plus ``uns['sctidy']['annotation']['consensus_labels'][key]``; a
    ``DataFrame`` (rows = cells) with ``label``, ``status``, ``n_agree``, ``n_voters`` and
    ``depth`` (``'predictions'``); or ``dict`` ``{'query', 'predictions'}`` (``'both'``).

    Examples
    --------
    >>> from sctidy.annotation.consensus import consensus_labels
    >>> tree = {'PT': ['epithelial', 'nephron'], 'DT': ['epithelial', 'nephron'], 'UB_tip': ['epithelial', 'ureteric']}
    >>> adata = consensus_labels(adata, ['singler_labels', 'celltypist_labels'], hierarchy=tree)
    """
    from sctidy.core.tidy_object import sctidy_object, _record, _mapping as _record_mapping
    wrapped = isinstance(data, sctidy_object)
    for name, value in (('overwrite', overwrite), ('inplace', inplace)):
        _bool(value, name)
    if return_type not in ('query', 'predictions', 'both'):
        raise ValueError("return_type must be 'query', 'predictions' or 'both'")
    if inplace and return_type == 'predictions':
        raise ValueError('inplace requires query output')
    if not isinstance(key_added, str) or not key_added.strip() or any(c.isspace() for c in key_added) or '/' in key_added:
        raise ValueError('key_added must be a nonblank key without whitespace or slash')
    if isinstance(columns, (str, bytes)) or not hasattr(columns, '__iter__'):
        raise ValueError('columns must be a sequence of obs column names')
    columns = list(columns)
    if len(columns) < 2 or len(set(columns)) != len(columns) or not all(isinstance(c, str) for c in columns):
        raise ValueError('columns must name at least two distinct obs columns')
    if min_agree is not None and (isinstance(min_agree, bool) or not isinstance(min_agree, numbers.Integral)
                                  or not 1 <= min_agree <= len(columns)):
        raise ValueError('min_agree must be None or an integer from 1 to len(columns)')
    if abstain is None:
        abstain_set = set()
    elif isinstance(abstain, (str, bytes)) or not hasattr(abstain, '__iter__'):
        raise ValueError('abstain must be None or a sequence of labels')
    else:
        abstain_set = {str(x) for x in abstain}
    paths, order = _paths(hierarchy)
    if abstain_set & set(paths):
        raise ValueError(f'abstain labels are hierarchy nodes: {sorted(abstain_set & set(paths))!r}')
    key = key_added

    q = _native(data)
    if return_type != 'predictions':
        _writable(q, not inplace)
    missing_cols = [c for c in columns if c not in q.obs]
    if missing_cols:
        raise ValueError(f'unknown obs columns: {missing_cols!r}')
    owned_obs = [f'{key}_{x}' for x in ('label', 'status', 'n_agree', 'n_voters', 'depth')]
    if set(owned_obs) & set(columns):
        raise ValueError('key_added would overwrite an input column')
    root = _registry.root(q, strict=True)
    annotation = _registry.section(q, _registry.ANNOTATION, strict=True)
    records = _mapping(annotation.get('consensus_labels', {}), 'consensus_labels records')
    if return_type != 'predictions':
        exists = [c for c in owned_obs if c in q.obs] + [f'record {key}'] * (key in records)
        if exists and not overwrite:
            raise ValueError(f'existing consensus output {exists}; use overwrite=True')
        if _record_mapping(_record(q), 'defaults').get('idents') in set(owned_obs):
            raise ValueError('consensus output cannot overwrite active identities')

    # Normalize votes to strings (or None) and resolve each distinct combination once.
    votes = []
    unknown = set()
    for c in columns:
        col = q.obs[c]
        values = col.astype(object).to_numpy()
        clean = np.empty(len(values), dtype=object)
        for i, v in enumerate(values):
            if _is_missing(v):
                clean[i] = None
                continue
            s = str(v) if not isinstance(v, str) else v
            if s in abstain_set:
                clean[i] = None
            else:
                if s not in paths:
                    unknown.add(s)
                clean[i] = s
        votes.append(clean)
    if unknown:
        shown = sorted(unknown)[:20]
        raise ValueError(f'predicted labels missing from the hierarchy: {shown!r}'
                         + (f' (+{len(unknown) - 20} more)' if len(unknown) > 20 else '')
                         + '; add them to hierarchy or list them in abstain')
    combos = list(zip(*votes))
    cache = {}
    n = len(combos)
    label = np.empty(n, dtype=object)
    status = np.empty(n, dtype=object)
    n_agree = np.zeros(n, dtype=np.int64)
    n_voters = np.zeros(n, dtype=np.int64)
    depth = np.zeros(n, dtype=np.int64)
    for i, combo in enumerate(combos):
        hit = cache.get(combo)
        if hit is None:
            cast = [v for v in combo if v is not None]
            hit = _resolve(cast, paths, min_agree) + (len(cast),)
            cache[combo] = hit
        label[i], status[i], n_agree[i], depth[i], n_voters[i] = hit

    used = set(label[label != None])  # noqa: E711 - object array comparison
    categories = [node for node in order if node in used]
    table = pd.DataFrame(index=pd.Index(q.obs_names, dtype=object))
    table['label'] = pd.Categorical(label, categories=categories)
    table['status'] = pd.Categorical(status, categories=_STATUS)
    table['n_agree'] = n_agree
    table['n_voters'] = n_voters
    table['depth'] = depth
    if return_type == 'predictions':
        return table

    counts = table['status'].value_counts()
    config = dict(config_version='1.0', method=_METHOD, columns=list(columns),
                  min_agree='all' if min_agree is None else int(min_agree),
                  abstain=sorted(abstain_set), hierarchy={node: list(paths[node]) for node in order},
                  n_cells=int(n), status_counts={s: int(counts.get(s, 0)) for s in _STATUS},
                  key_added=key)
    candidate = _copy_uns(root)
    candidate.setdefault(_registry.ANNOTATION, {})['consensus_labels'] = {**_copy_uns(records), key: config}

    target = _target(q, not inplace)
    uns = dict(target.uns) if inplace else _copy_uns(q.uns)
    obs = target.obs.drop(columns=[c for c in owned_obs if c in target.obs])
    for name in ('label', 'status', 'n_agree', 'n_voters', 'depth'):
        obs[f'{key}_{name}'] = table[name].to_numpy() if name not in ('label', 'status') else \
            pd.Categorical(table[name].astype(object).to_numpy(), categories=table[name].cat.categories)
    obs.index = target.obs_names
    target.obs = obs
    target.uns = uns
    _registry.update_root(target, candidate)
    result = data if inplace else (sctidy_object(target) if wrapped else target)
    return result if return_type == 'query' else {'query': result, 'predictions': table}
