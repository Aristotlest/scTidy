"""Independent Scanpy PAGA topology and diffusion-pseudotime adapters."""
from copy import deepcopy
import hashlib

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.pp.dimensionality import _graphs
from sctidy._utils.checks import _bool_flag as _bool, _positive_int
from sctidy.core._adata_utils import _target
from sctidy.core.single_cell import _writable
from sctidy._utils.tidy_table import _copy_metadata
from sctidy.core.tidy_object import sctidy_object
from sctidy.core._threads import single_threaded
from sctidy._utils.typing import Data
from sctidy.core._idents import resolve_groupby
from sctidy.core._artifacts import record_pseudotime, resolve_neighbors_key

_RESERVED = {'pca', 'neighbors', 'umap', 'log1p', 'hvg', 'sctidy'}


def _data(data):
    if isinstance(data, sctidy_object):
        return data.adata, True
    if isinstance(data, ad.AnnData):
        return data, False
    raise TypeError('data must be AnnData or sctidy_object')


def _key(key):
    if (not isinstance(key, str) or not key.strip() or '/' in key or
            any(c.isspace() for c in key) or key in _RESERVED):
        raise ValueError('key_added must be nonblank, contain no slash/whitespace, and not be reserved')


def _temp(adata, neighbors_key):
    # Reuse dimensionality's strict graph contract, but expose only isolated graph inputs.
    base = ad.AnnData(X=None, obs=pd.DataFrame(index=adata.obs_names),
                      var=pd.DataFrame(index=['_sctidy_graph_placeholder']))
    graphs = _graphs(adata, neighbors_key)
    for name, graph in graphs.obsp.items():
        base.obsp[name] = graph.copy()
    base.uns[neighbors_key] = deepcopy(graphs.uns[neighbors_key])
    base.uns[neighbors_key]['params'] = deepcopy(base.uns[neighbors_key].get('params', {}))
    n_neighbors = base.uns[neighbors_key]['params'].get('n_neighbors')
    if isinstance(n_neighbors, (bool, np.bool_)) or not isinstance(n_neighbors, (int, np.integer)) or n_neighbors < 1:
        raise ValueError('neighbors metadata requires a positive integer params.n_neighbors')
    return base


def _check_outputs(adata, key, families, *, reuse_dpt=False):
    root = adata.uns.get('sctidy', {})
    if not isinstance(root, dict):
        raise ValueError("uns['sctidy'] must be a dict")
    workflow = root.get('trajectory', {})
    if not isinstance(workflow, dict):
        raise ValueError("uns['sctidy']['trajectory'] must be a dict")
    names = {key, *(name for _, name in families)}
    if not reuse_dpt and (key in adata.uns or any(k in getattr(adata, axis) for axis, k in families)):
        raise ValueError('trajectory output key is occupied; choose a fresh namespace')
    if any(name in adata.uns for name in names - {key}):
        raise ValueError('trajectory output key is occupied; choose a fresh namespace')
    for operation, record in workflow.items():
        if not isinstance(record, dict):
            continue
        registered = record.get('output_keys', [record.get('key_added')])
        # The registry stores only the latest namespace per operation.
        if reuse_dpt and operation == 'run_dpt' and record.get('key_added') == key:
            if set(registered) != names:
                raise ValueError('incomplete DPT registration; choose a fresh namespace')
            continue
        if names.intersection(registered):
            raise ValueError('trajectory key is already registered')
    for graph in adata.uns.values():
        if isinstance(graph, dict) and any(
                name == graph.get(field) for name in names
                for field in ('connectivities_key', 'distances_key')):
            raise ValueError('trajectory output key conflicts with a declared graph reference')


def _csr_fingerprint(cell_ids, *graphs):
    """Hash ordered barcodes and canonical CSR matrices."""
    digest = hashlib.sha256()
    digest.update(len(cell_ids).to_bytes(8, 'little'))
    for cell in cell_ids:
        encoded = cell.encode('utf-8')
        digest.update(len(encoded).to_bytes(8, 'little'))
        digest.update(encoded)
    for graph in graphs:
        digest.update(np.asarray(graph.indptr, dtype='<i8'))
        digest.update(np.asarray(graph.indices, dtype='<i8'))
        digest.update(np.asarray(graph.data, dtype='<f8'))
    return digest.hexdigest()


def _dpt_output_fingerprint(pt, component, coordinates, evals):
    """Distinguish the saved result from unrelated replacements under the same keys."""
    digest = hashlib.sha256()
    for value in (pt, component, coordinates, evals):
        array = np.asarray(value)
        if array.dtype.kind not in 'iuf':
            raise ValueError('invalid DPT output; choose a fresh namespace')
        digest.update(str(array.shape).encode())
        digest.update(np.ascontiguousarray(array, dtype=array.dtype.newbyteorder('<')))
    return digest.hexdigest()


def _commit(data, adata, wrapper, key, operation, config, native, outputs, inplace):
    root = deepcopy(adata.uns.get('sctidy', {}))
    workflow = root.setdefault('trajectory', {})
    workflow[operation] = dict(config)
    target = _target(adata, not inplace)
    target.obs = _copy_metadata(target.obs)
    uns = dict(target.uns)
    uns['sctidy'] = root
    uns[key] = native
    target.uns = uns
    for axis, name, value in outputs:
        getattr(target, axis)[name] = value
    if wrapper:
        if inplace:
            data._adata = target
            return data
        return sctidy_object(target)
    return target


@single_threaded
def run_paga(data: Data, *, groupby=None, neighbors_key=None, key_added='trajectory_paga', inplace=False) -> Data:
    """Compute native undirected Scanpy PAGA connectivity among observed groups.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    groupby : default None
        ``obs`` column of group labels (nonblank strings or finite numbers, no missing values); at
        least two observed groups. Categories follow order of first appearance. ``None`` uses the
        active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
        ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
    neighbors_key : default None
        ``uns`` key of an existing neighbors graph (its ``params.n_neighbors`` must be a positive
        integer). ``None`` uses the one neighbors graph built by
        ``build_neighbors(route='scanpy')`` (``uns[<key>]`` with ``sctidy_kind`` ``'neighbors'``
        and both ``obsp`` graphs present) and raises when the object holds none or several; Seurat
        SNN graphs are not considered.
    key_added : default 'trajectory_paga'
        ``uns`` key for the result; nonblank, no slash/whitespace, not a reserved name (``pca``,
        ``neighbors``, ``umap``, ``log1p``, ``hvg``, ``sctidy``).
    inplace : default False
        Bool; commit into the input and return it, otherwise return a new object.

    Returns
    -------
    AnnData (or ``sctidy_object``) with ``uns[key_added]`` containing ``connectivities`` (CSR),
    optional ``connectivities_tree``, ``category_order``, ``params``, ``sctidy_kind``; the call is
    recorded under ``uns['sctidy']['trajectory']['run_paga']``.

    Examples
    --------
    >>> from sctidy.trajectory.paga import run_paga
    >>> paga_adata = run_paga(adata, groupby='celltype', neighbors_key='neighbors')
    """
    groupby = resolve_groupby(data, groupby, caller='run_paga')
    neighbors_key = resolve_neighbors_key(data, neighbors_key, caller='run_paga')
    adata, wrapper = _data(data)
    _bool(inplace, 'inplace')
    _writable(adata, not inplace)
    _key(key_added)
    if not isinstance(groupby, str) or groupby not in adata.obs:
        raise ValueError('groupby must name an existing obs column')
    labels = adata.obs[groupby]
    if labels.isna().any():
        raise ValueError('groupby labels cannot be missing')
    for value in labels.tolist():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (str, int, float, np.integer, np.floating)):
            raise TypeError('groupby labels must be strings or finite numbers')
        if isinstance(value, str) and not value.strip() or isinstance(value, (float, np.floating)) and not np.isfinite(value):
            raise ValueError('groupby labels must be nonblank and finite')
    observed = list(pd.unique(labels))
    if len(observed) < 2:
        raise ValueError('PAGA requires at least two observed groups')
    _check_outputs(adata, key_added, [('uns', key_added)])
    temp = _temp(adata, neighbors_key)
    temp.obs[groupby] = pd.Categorical(labels.to_numpy(), categories=observed)
    import scanpy as sc
    sc.tl.paga(temp, groups=groupby, neighbors_key=neighbors_key, model='v1.2', use_rna_velocity=False)
    result = temp.uns.get('paga')
    if not isinstance(result, dict) or 'connectivities' not in result:
        raise ValueError('Scanpy PAGA returned no connectivity matrix')
    matrices = {}
    for field in ('connectivities', 'connectivities_tree'):
        matrix = result.get(field)
        if matrix is None:
            continue
        if not sparse.issparse(matrix) or matrix.shape != (len(observed), len(observed)):
            raise ValueError(f'invalid PAGA {field} shape or sparsity')
        matrix = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
        matrix.sum_duplicates(); matrix.sort_indices()
        if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
            raise ValueError(f'invalid PAGA {field} values')
        matrices[field] = matrix
    config = {'groupby': groupby, 'neighbors_key': neighbors_key, 'key_added': key_added,
              'model': 'v1.2', 'output_keys': [key_added]}
    native = {'connectivities': matrices['connectivities'], 'category_order': observed,
              'params': {'groups': groupby, 'neighbors_key': neighbors_key, 'model': 'v1.2'},
              'sctidy_kind': 'trajectory_paga'}
    if 'connectivities_tree' in matrices:
        native['connectivities_tree'] = matrices['connectivities_tree']
    return _commit(data, adata, wrapper, key_added, 'run_paga', config, native, [], inplace)


@single_threaded
def run_dpt(data: Data, *, root_cell, neighbors_key=None, n_components=None, n_dcs=None,
            random_seed=None, key_added='trajectory_dpt', inplace=False) -> Data:
    """Compute root-relative Scanpy diffusion pseudotime on an explicit graph.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    root_cell : required
        Barcode in ``obs_names`` used as the root.
    neighbors_key : default None
        ``uns`` key of an existing neighbors graph. ``None`` uses the one neighbors graph built by
        ``build_neighbors(route='scanpy')`` (``uns[<key>]`` with ``sctidy_kind`` ``'neighbors'``
        and both ``obsp`` graphs present) and raises when the object holds none or several; Seurat
        SNN graphs are not considered.
    n_components : default None
        Number of diffusion components (``None`` inherits the saved setting or uses 10); integer >=
        3 and smaller than the number of cells.
    n_dcs : default None
        Number of diffusion components used by DPT (``None`` inherits the saved setting or uses
        10); integer with 3 <= ``n_dcs`` <= ``n_components``.
    random_seed : default None
        Integer in uint32 range passed to ``diffmap`` as ``random_state``. ``None`` inherits the
        saved seed or uses 42.
    key_added : default 'trajectory_dpt'
        Output namespace (same naming rules as in ``run_paga``). For a previous DPT result, reuse
        the stored diffusion map on the unchanged graph and replace pseudotime and root records.
        Omitted settings inherit stored values. Explicit ``n_dcs`` may change within the saved map.
        Use a fresh namespace for different fit settings, a changed graph or cell order, or
        incomplete or unverified results.
    inplace : default False
        Bool; commit into the input and return it, otherwise return a new object.

    Returns
    -------
    AnnData (or ``sctidy_object``) with ``obs[f'{key_added}_pseudotime']`` (recorded as the default
    pseudotime column, ``uns['sctidy']['defaults']['pseudotime']``),
    ``obs[f'{key_added}_component']`` (graph component labels), ``obsm[f'X_{key_added}']``
    (diffusion coordinates) and ``uns[key_added]`` (``diffmap_evals``, ``root_cell``,
    ``root_index``, ``neighbors_key``, ``params``, cell counts, ``sctidy_kind``).

    Examples
    --------
    >>> from sctidy.trajectory.paga import run_dpt
    >>> dpt_adata = run_dpt(adata, root_cell='AAACCTGAGCATCATC-1', neighbors_key='neighbors')
    """
    adata, wrapper = _data(data)
    _bool(inplace, 'inplace')
    _writable(adata, not inplace)
    _key(key_added)
    if not isinstance(root_cell, str) or root_cell not in adata.obs_names:
        raise ValueError('root_cell must be an existing obs_names barcode')
    pt_key, component_key, diff_key = key_added+'_pseudotime', key_added+'_component', 'X_'+key_added
    output_keys = [key_added, pt_key, component_key, diff_key]
    families = [('obs', pt_key), ('obs', component_key), ('obsm', diff_key)]
    stored = adata.uns.get(key_added)
    reuse = isinstance(stored, dict) and stored.get('sctidy_kind') == 'trajectory_dpt'
    params = stored.get('params') if reuse else dict(n_components=10, n_dcs=10, random_state=42)
    if reuse:
        if (not isinstance(params, dict) or not {'n_components', 'n_dcs', 'random_state'} <= params.keys()
                or not {'neighbors_key', 'diffmap_evals', 'graph_fingerprint', 'root_cell', 'root_index'} <= stored.keys()
                or stored.get('n_cells_total') != adata.n_obs
                or not np.array_equal(stored.get('output_keys'), output_keys)
                or any(k not in getattr(adata, axis) for axis, k in families)):
            raise ValueError('incomplete or stale DPT result; choose a fresh namespace')
        saved = _dpt_output_fingerprint(adata.obs[pt_key], adata.obs[component_key],
                                        adata.obsm[diff_key], stored['diffmap_evals'])
        if saved != stored.get('output_fingerprint'):
            raise ValueError('DPT outputs have been replaced; choose a fresh namespace')
        if neighbors_key is None:
            neighbors_key = stored['neighbors_key']
    if n_components is None:
        n_components = params['n_components']
    if n_dcs is None:
        n_dcs = params['n_dcs']
    if random_seed is None:
        random_seed = params['random_state']
    n_components = _positive_int(n_components, 'n_components', minimum=3)
    n_dcs = _positive_int(n_dcs, 'n_dcs', minimum=3)
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, (int, np.integer)) or not 0 <= random_seed <= 2**32-1:
        raise ValueError('random_seed must be an integer in uint32 range')
    random_seed = int(random_seed)
    if reuse and (neighbors_key != stored['neighbors_key'] or n_components != params['n_components']
                  or random_seed != params['random_state']):
        raise ValueError('different diffusion settings require a fresh namespace')
    _check_outputs(adata, key_added, families, reuse_dpt=reuse)
    if n_dcs > n_components or n_components >= adata.n_obs:
        raise ValueError('require 3 <= n_dcs <= n_components < n_obs')
    neighbors_key = resolve_neighbors_key(data, neighbors_key, caller='run_dpt')
    temp = _temp(adata, neighbors_key)
    graph_key = temp.uns[neighbors_key]['connectivities_key']
    graph = temp.obsp[graph_key].tocsr()
    fingerprint = _csr_fingerprint(temp.obs_names, graph, temp.obsp[temp.uns[neighbors_key]['distances_key']])
    if reuse and fingerprint != stored['graph_fingerprint']:
        raise ValueError('DPT graph or cell order changed; choose a fresh namespace')
    from scipy.sparse.csgraph import connected_components
    n_components_graph, labels = connected_components(graph, directed=False)
    root_index = adata.obs_names.get_loc(root_cell)
    root_label = labels[root_index]
    component_size = int(np.sum(labels == root_label))
    if component_size < 3:
        raise ValueError('root graph component must contain at least three cells')
    temp.uns.pop('iroot', None); temp.uns.pop('diffmap_evals', None)
    temp.obsm.pop('X_diffmap', None)
    temp.uns['iroot'] = int(root_index)
    import scanpy as sc
    if reuse:
        if not np.array_equal(labels, adata.obs[component_key]):
            raise ValueError('stored DPT components do not match the neighbors graph')
        temp.obsm['X_diffmap'] = adata.obsm[diff_key].copy()
        temp.uns['diffmap_evals'] = stored['diffmap_evals'].copy()
    else:
        sc.tl.diffmap(temp, n_comps=n_components, neighbors_key=neighbors_key, random_state=random_seed)
    diff = np.asarray(temp.obsm.get('X_diffmap'))
    if diff.ndim != 2 or diff.shape[0] != adata.n_obs or diff.shape[1] < n_components or not np.isfinite(diff).all():
        raise ValueError('Scanpy diffusion map returned invalid coordinates')
    evals = np.asarray(temp.uns.get('diffmap_evals'))
    if evals.ndim != 1 or evals.size < n_components or not np.isfinite(evals).all():
        raise ValueError('Scanpy diffusion map returned invalid eigenvalues')
    sc.tl.dpt(temp, n_dcs=n_dcs, n_branchings=0, neighbors_key=neighbors_key)
    pt = np.asarray(temp.obs['dpt_pseudotime'], dtype=float)
    if pt.shape != (adata.n_obs,) or not np.isfinite(pt[labels == root_label]).all():
        raise ValueError('Scanpy DPT returned invalid pseudotime in root component')
    if (pt[labels == root_label] < 0).any() or (pt[labels == root_label] > 1).any():
        raise ValueError('Scanpy DPT returned pseudotime outside [0, 1]')
    if not np.isclose(pt[root_index], 0.0, atol=1e-12):
        raise ValueError('Scanpy DPT root pseudotime is not zero')
    pt[labels != root_label] = np.nan
    component = labels.astype(np.int64, copy=True)
    native = {'diffmap_evals': evals[:n_components].copy(), 'root_cell': root_cell,
              'root_index': int(root_index), 'neighbors_key': neighbors_key,
              'params': {'n_components': n_components, 'n_dcs': n_dcs, 'random_state': random_seed},
              'n_cells_total': int(adata.n_obs), 'n_cells_root_component': component_size,
              'n_cells_with_finite_pseudotime': component_size,
              'n_cells_unreachable': int(adata.n_obs-component_size), 'sctidy_kind': 'trajectory_dpt',
              'graph_fingerprint': fingerprint, 'output_keys': output_keys.copy(),
              'output_fingerprint': _dpt_output_fingerprint(pt, component, diff[:, :n_components],
                                                             evals[:n_components])}
    config = {'root_cell': root_cell, 'neighbors_key': neighbors_key,
              'n_components': n_components, 'n_dcs': n_dcs,
              'random_state': random_seed, 'key_added': key_added,
              'output_keys': output_keys}
    outputs = [('obs', pt_key, pt)]
    if reuse:
        native = {**stored, **native, 'params': {**params, 'n_dcs': n_dcs}}
    else:
        outputs.extend([('obs', component_key, component), ('obsm', diff_key, diff[:, :n_components].copy())])
    result = _commit(data, adata, wrapper, key_added, 'run_dpt', config, native, outputs, inplace)
    record_pseudotime(result, pt_key)  # default for pseudotime_column=None consumers
    return result
