"""scTidy extension: explicit AnnData write-back of a Monocle 2 trajectory result.

Not Monocle 2 behaviour (Monocle 2 stores results in a CellDataSet). The
trajectory is not recomputed; values are copied from an existing result into
new, non-overlapping AnnData keys. Default is non-mutating (returns a copy).
"""
import numpy as np
import pandas as pd

from sctidy.trajectory._monocle2_ext_common import EXTENSION_NOTE, check_trajectory
from sctidy.core._threads import single_threaded
from sctidy.trajectory.paga import _check_outputs, _commit, _data, _key
from sctidy.core.single_cell import _writable
from sctidy._utils.checks import _bool_flag as _bool
from sctidy._utils.typing import Data
from sctidy.core._artifacts import record_pseudotime


def _axes(cells):
    names = [c for c in ('x', 'y') if c in cells]
    extra = sorted((c for c in cells if isinstance(c, str) and c.startswith('dim_')),
                   key=lambda c: int(c.split('_')[1]))
    return names + extra


@single_threaded
def add_monocle2_trajectory_to_anndata(data: Data, trajectory, *, key_added='monocle2', stability=None,
                                       inplace=False) -> Data:
    """Write pseudotime, State, branch, DDRTree coordinates and tree into AnnData.

    scTidy extension, not Monocle 2 behaviour. ``data`` is AnnData or a
    sctidy_object; ``trajectory`` an order_monocle2_cells /
    fit_monocle2_trajectory result whose cell IDs are all in ``obs_names``.
    Writes ``obs['<key>_pseudotime']``, ``obs['<key>_State']`` and
    ``obs['<key>_branch']`` (categorical), ``obsm['X_<key>']`` (cells x
    DDRTree dimensions) and ``uns['<key>']`` (principal nodes and edges tables
    plus the root/terminal/branch node IDs). With an
    assess_monocle2_trajectory_stability result, also
    ``obs['<key>_stability_flagged']`` and ``obs['<key>_pseudotime_iqr']``.
    Cells absent from the trajectory get NaN / missing. Existing keys are
    never overwritten (choose a fresh ``key_added``). ``inplace=False``
    returns a modified copy; True modifies and returns ``data``.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    trajectory : required
        ``order_monocle2_cells`` / ``fit_monocle2_trajectory`` result whose cell IDs are all in
        ``obs_names`` and whose ``cells`` table has ``Pseudotime``, ``State`` and coordinates
        (``x``/``y``/``dim_*``).
    key_added : default 'monocle2'
        Non-blank key prefix without slash or whitespace; all derived keys must be new.
    stability : default None
        Optional ``assess_monocle2_trajectory_stability`` result; adds
        ``obs['<key>_stability_flagged']`` and ``obs['<key>_pseudotime_iqr']``.
    inplace : default False
        Boolean; if true, modify and return ``data``.

    Returns
    -------
    AnnData or ``sctidy_object`` (same kind as ``data``) with the new keys;
    ``obs['<key>_pseudotime']`` is recorded as the default pseudotime column
    (``uns['sctidy']['defaults']['pseudotime']``).

    Examples
    --------
    >>> from sctidy.trajectory.monocle2_ext_anndata import add_monocle2_trajectory_to_anndata
    >>> adata_traj = add_monocle2_trajectory_to_anndata(adata, trajectory, key_added='monocle2')
    """
    adata, wrapper = _data(data)
    _bool(inplace, 'inplace')
    _writable(adata, not inplace)
    _key(key_added)
    cells = check_trajectory(trajectory)
    ids = pd.Index(cells.index)
    if not ids.is_unique or not ids.isin(adata.obs_names).all():
        raise ValueError('trajectory cell IDs must be unique and all present in obs_names')
    axes = _axes(cells)
    if not axes:
        raise ValueError('trajectory cells table has no DDRTree coordinates (x/y/dim_*)')
    names = {'Pseudotime': f'{key_added}_pseudotime', 'State': f'{key_added}_State',
             'branch': f'{key_added}_branch'}
    if stability is not None:
        if not isinstance(stability, dict) or 'cells' not in stability:
            raise ValueError('stability must be an assess_monocle2_trajectory_stability result')
        names.update(stability_flagged=f'{key_added}_stability_flagged',
                     pseudotime_iqr=f'{key_added}_pseudotime_iqr')
    embedding = f'X_{key_added}'
    families = [('obs', name) for name in names.values()] + [('obsm', embedding)]
    _check_outputs(adata, key_added, families)

    obs = adata.obs_names
    pseudotime = cells.Pseudotime.astype(float).reindex(obs)
    state = cells.State.astype(str).reindex(obs)
    state_levels = sorted(cells.State.astype(str).unique(), key=lambda v: (len(v), v))
    outputs = [('obs', names['Pseudotime'], pseudotime.to_numpy()),
               ('obs', names['State'], pd.Categorical(state.to_numpy(), categories=state_levels))]
    if 'branch' in cells:
        branch = cells.branch.astype(str).reindex(obs)
        outputs.append(('obs', names['branch'],
                        pd.Categorical(branch.to_numpy(), categories=sorted(cells.branch.astype(str).unique()))))
    else:
        outputs.append(('obs', names['branch'], pd.Categorical([np.nan] * len(obs))))
    coords = cells[axes].astype(float).reindex(obs).to_numpy()
    outputs.append(('obsm', embedding, coords))
    if stability is not None:
        extra = stability['cells'].reindex(obs)
        outputs.append(('obs', names['stability_flagged'],
                        extra.flagged.astype('boolean').array))  # nullable: NA for cells absent from trajectory
        outputs.append(('obs', names['pseudotime_iqr'], extra.pseudotime_iqr.astype(float).to_numpy()))

    graph = trajectory['trajectory_graph']
    nodes = trajectory['nodes'].reset_index()
    edges = trajectory['edges'].copy()
    for frame in (nodes, edges):
        for column in frame:
            if frame[column].dtype == object:
                frame[column] = frame[column].astype(str)
    native = {'nodes': nodes, 'edges': edges,
              'principal_root': str(graph['principal_root']), 'cell_root': str(graph['cell_root']),
              'terminal_nodes': [str(v) for v in graph.get('terminal_nodes', [])],
              'principal_branch_nodes': [str(v) for v in graph.get('principal_branch_nodes', [])],
              'coordinate_axes': axes, 'obs_columns': list(names.values()), 'obsm_key': embedding,
              'n_trajectory_cells': int(len(ids)), 'sctidy_kind': 'monocle2_trajectory',
              'extension': EXTENSION_NOTE}
    config = {'key_added': key_added, 'output_keys': [key_added, *names.values(), embedding],
              'stability': stability is not None}
    result = _commit(data, adata, wrapper, key_added, f'add_monocle2_trajectory_to_anndata:{key_added}',
                     config, native, outputs, inplace)
    record_pseudotime(result, names['Pseudotime'])  # default for pseudotime_column=None
    return result
