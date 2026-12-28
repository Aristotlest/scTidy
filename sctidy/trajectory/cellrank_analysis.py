"""Copy-only CPU CellRank transition and explicitly specified terminal-state fates."""
import hashlib
import json
import numpy as np
import pandas as pd
from scipy import sparse
from importlib.metadata import version
from sctidy.trajectory.paga import _csr_fingerprint
from sctidy.trajectory.velocity_analysis import (
    _model_input,
    _model_copy,
    _model_return,
    _model_int,
    _model_scope,
    _model_registry,
    _model_inherited,
    _preparation_source,
)
from sctidy.core._threads import require_single_thread, single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core import _registry
from sctidy._utils.typing import Data


def _key(value, name):
    if not isinstance(value, str) or not value.strip() or '/' in value:
        raise ValueError(f'{name} must be a nonblank key without slashes')
    return value


def _matrix(matrix, shape, label, stochastic=False):
    if matrix.shape != shape or matrix.dtype.kind not in 'iuf':
        raise ValueError(f'{label} must be aligned real numeric shape {shape}')
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f'{label} must be finite and nonnegative')
    m = sparse.csr_matrix(matrix, dtype=float, copy=True)
    m.sum_duplicates()
    if not np.isfinite(m.data).all() or np.any(np.asarray(m.sum(axis=1)).ravel() <= 0):
        raise ValueError(f'{label} has nonfinite or degenerate zero rows')
    if stochastic and not np.allclose(np.asarray(m.sum(axis=1)).ravel(), 1, atol=1e-10, rtol=1e-8):
        raise ValueError(f'{label} must be row stochastic')
    return m


@single_threaded
def run_cellrank_transition(data: Data, *, expression_source='layer:Ms', velocity_source='layer:velocity',
                            neighbors_key='neighbors', backward=False, n_jobs=1, random_seed=42,
                            transition_key='cellrank_transition', overwrite=False, inplace=False) -> Data:
    """Compute deterministic correlation VelocityKernel; seed is not Monte Carlo.

    ``n_jobs``: only 1 is supported in this release.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object`` with velocity results.
    expression_source : default 'layer:Ms'
        ``'layer:<key>'`` with nonnegative finite expression moments aligned to the object.
    velocity_source : default 'layer:velocity'
        ``'layer:<key>'`` with finite velocities aligned to the object.
    neighbors_key : default 'neighbors'
        ``uns`` key of neighbors metadata whose ``connectivities_key``/``distances_key`` resolve to
        existing ``obsp`` graphs.
    backward : default False
        Bool; compute the backward kernel.
    n_jobs : default 1
        Only ``1`` is supported in this release.
    random_seed : default 42
        Integer in [0, 2**32 - 1] used only to scope RNG state; the kernel has no Monte Carlo
        sampling.
    transition_key : default 'cellrank_transition'
        ``obsp`` key for the transition matrix; nonblank, no slash, must differ from the input
        graph keys.
    overwrite : default False
        Bool; allow replacing an existing transition output and record.
    inplace : default False
        Must be ``False``; ``True`` raises an error (copy-only).

    Returns
    -------
    AnnData (or ``sctidy_object``) with ``obsp[transition_key]`` (CSR) and a record in
    ``uns['sctidy']['analyses']['cellrank_transition']``.

    Examples
    --------
    >>> from sctidy.trajectory.cellrank_analysis import run_cellrank_transition
    >>> transition_adata = run_cellrank_transition(velocity_adata, expression_source='layer:Ms', velocity_source='layer:velocity')
    """
    a = _model_input(data, overwrite, inplace)
    n_jobs = require_single_thread(n_jobs, 'n_jobs')
    seed = _model_int(random_seed, 'random_seed', 0, 2**32 - 1)
    if not isinstance(backward, (bool, np.bool_)):
        raise TypeError('backward must be bool')
    _key(neighbors_key, 'neighbors_key')
    _key(transition_key, 'transition_key')
    if a.n_obs < 3 or a.n_vars < 2:
        raise ValueError('requires >=3 cells and >=2 features')
    for source in (expression_source, velocity_source):
        if not isinstance(source, str) or not source.startswith('layer:'):
            raise ValueError('expression_source and velocity_source must name aligned layers')
        matrix = _preparation_source(a, source)
        values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
        if matrix.shape != a.shape or matrix.dtype.kind not in 'iuf' or not np.isfinite(values).all():
            raise ValueError(f'{source} must be aligned finite real numeric')
        if source == expression_source and (values < 0).any():
            raise ValueError('expression source must be nonnegative moments')
    meta = a.uns.get(neighbors_key)
    if not isinstance(meta, dict) or not isinstance(meta.get('params'), dict):
        raise ValueError('valid neighbors metadata with params is required')
    conn_key = meta.get('connectivities_key')
    dist_key = meta.get('distances_key')
    if not isinstance(conn_key, str) or conn_key not in a.obsp or not isinstance(dist_key, str) or dist_key not in a.obsp:
        raise ValueError('neighbors metadata must resolve existing connectivities and distances')
    graph = _matrix(a.obsp[conn_key], (a.n_obs, a.n_obs), 'connectivities')
    _matrix(a.obsp[dist_key], graph.shape, 'distances')
    if transition_key in (conn_key, dist_key):
        raise ValueError('transition output cannot overwrite an input graph')
    analyses = _registry.section(a, _registry.ANALYSES)
    if not overwrite and (transition_key in a.obsp or 'cellrank_transition' in analyses):
        raise FileExistsError('CellRank transition output exists; set overwrite=True')
    try:
        from cellrank.kernels import VelocityKernel
    except ImportError as exc:
        raise RuntimeError('cellrank optional backend is required; see docs/DEPENDENCIES.md') from exc
    # Backend writes only to an isolated working object, not to inherited namespaces.
    b = _model_copy(a)
    with _model_scope(seed, n_jobs):
        kernel = VelocityKernel(b, attr='layers', xkey=expression_source[6:],
                                vkey=velocity_source[6:], conn_key=conn_key, backward=bool(backward))
        if kernel._xdata.shape[1] < 2:
            raise ValueError('VelocityKernel requires at least two selected velocity genes')
        centered = kernel._vdata - kernel._vdata.mean(axis=1, keepdims=True)
        if np.any(np.linalg.norm(centered, axis=1) == 0):
            raise ValueError('degenerate velocity row: correlation is undefined')
        kernel.compute_transition_matrix(model='deterministic', similarity='correlation',
                                         n_jobs=n_jobs, show_progress_bar=False)
    transition = _matrix(kernel.transition_matrix, graph.shape, 'transition', stochastic=True)
    support = (graph.T if backward else graph).tocsr(copy=True)
    support.eliminate_zeros()
    support.data[:] = 1
    if (transition - transition.multiply(support)).nnz:
        raise ValueError('transition support escapes the supplied neighbor graph')
    b.obsp[transition_key] = transition
    _model_registry(b)
    analyses = dict(_registry.section(b, _registry.ANALYSES))
    analyses['cellrank_transition'] = {
        'transition_key': transition_key, 'expression_source': expression_source,
        'velocity_source': velocity_source, 'neighbors_key': neighbors_key,
        'connectivities_key': conn_key, 'backward': bool(backward), 'model': 'deterministic',
        'random_seed': seed, 'seed_role': 'scoped RNG only; deterministic kernel has no Monte Carlo sampling',
        'n_jobs': n_jobs, 'cellrank_version': version('cellrank'), 'shape': np.asarray(transition.shape),
        'softmax_scale': float(kernel.params['softmax_scale']),
        'velocity_provenance_present': 'velocity' in analyses,
        'terminal_states_computed': False, 'inherited_status': _model_inherited(a)}
    _registry.set_field(b, _registry.ANALYSES, analyses)
    return _model_return(data, b)


def _fate_fingerprint(table, terminals):
    """Bind the ordered terminal barcode assignments to the probability values."""
    assignments = list(terminals.itertuples(index=False, name=None))
    digest = hashlib.sha256(json.dumps(assignments, ensure_ascii=False).encode('utf-8'))
    digest.update(np.ascontiguousarray(table, dtype='<f8'))
    return digest.hexdigest()


def _matching_fate(a, record, out_key):
    if not isinstance(record, dict) or not isinstance(record.get('output_key'), str):
        return False
    try:
        table = a.obsm.get(out_key)
    except ValueError:
        # AnnData may reject a changed DataFrame index on access, before .equals().
        return False
    terminals = record.get('terminal_states')
    shape = record.get('shape')
    if (record['output_key'] != out_key or not isinstance(table, pd.DataFrame)
            or not table.index.equals(a.obs_names) or not isinstance(shape, np.ndarray)
            or shape.dtype.kind not in 'iu' or not np.array_equal(shape, table.shape)
            or table.to_numpy().dtype.kind != 'f'
            or not isinstance(terminals, pd.DataFrame) or terminals.empty
            or not terminals.columns.equals(pd.Index(['terminal_state', 'cell_id']))
            or not all(isinstance(v, str) for row in terminals.itertuples(index=False, name=None) for v in row)
            or not terminals['cell_id'].is_unique or not terminals['cell_id'].isin(a.obs_names).all()
            or not table.columns.equals(pd.Index(terminals['terminal_state'].drop_duplicates()))):
        return False
    saved = record.get('output_fingerprint')
    return isinstance(saved, str) and saved == _fate_fingerprint(table, terminals)


@single_threaded
def run_cellrank_fate(data: Data, *, terminal_states, transition_key=None,
                      n_jobs=1, overwrite=False, inplace=False) -> Data:
    """Direct GPCCA absorption probabilities for explicit disjoint barcode sets.

    No automatic terminal inference, fitting, plotting, saving or graph repair.
    ``n_jobs``: only 1 is supported in this release.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object`` with a transition matrix.
    terminal_states : required
        Nonempty dict of state name (nonblank, no slash) -> nonempty sequence of barcodes; sets
        must be unique and disjoint.
    transition_key : default None
        ``obsp`` key of a row-stochastic transition matrix. ``None`` inherits the previous key even
        with ``overwrite=True``, or uses ``'cellrank_transition'`` on the first call.
    n_jobs : default 1
        Only ``1`` is supported in this release.
    overwrite : default False
        New terminal sets automatically replace a verified fate table and record on the same
        transition matrix and ordered cells. Set ``True`` for a changed key or matrix, conflicting
        outputs or legacy records without fingerprints.
    inplace : default False
        Must be ``False``; ``True`` raises an error (copy-only).

    Returns
    -------
    AnnData (or ``sctidy_object``) with ``obsm['cellrank_fate_probabilities']`` (DataFrame, cells x
    terminal states in input order) and a record in ``uns['sctidy']['analyses']['cellrank_fate']``
    (including the terminal-state barcode table).

    Examples
    --------
    >>> from sctidy.trajectory.cellrank_analysis import run_cellrank_fate
    >>> fate_adata = run_cellrank_fate(transition_adata, terminal_states={'Erythroid': erythroid_barcodes, 'Myeloid': myeloid_barcodes})
    """
    a = _model_input(data, overwrite, inplace)
    n_jobs = require_single_thread(n_jobs, 'n_jobs')
    analyses = _registry.section(a, _registry.ANALYSES)
    prior = analyses.get('cellrank_fate')
    out_key = 'cellrank_fate_probabilities'
    saved_key = prior.get('transition_key') if prior is not None else None
    if transition_key is None:
        transition_key = (saved_key if isinstance(saved_key, str) and saved_key.strip() and '/' not in saved_key
                          else 'cellrank_transition')
    _key(transition_key, 'transition_key')
    conflict = not overwrite and ('cellrank_fate' in analyses or out_key in a.obsm)
    exists = 'CellRank fate output exists; set overwrite=True'
    if conflict and (not isinstance(saved_key, str) or saved_key != transition_key
                     or transition_key not in a.obsp or not _matching_fate(a, prior, out_key)):
        raise FileExistsError(exists)
    if transition_key not in a.obsp:
        raise ValueError('transition_key is absent from obsp')
    try:
        t = _matrix(a.obsp[transition_key], (a.n_obs, a.n_obs), 'transition', stochastic=True)
    except ValueError as exc:
        if conflict:
            raise FileExistsError(exists) from exc
        raise
    t.eliminate_zeros()
    fingerprint = _csr_fingerprint(a.obs_names, t)
    if conflict and (not isinstance(prior.get('transition_fingerprint'), str)
                     or prior['transition_fingerprint'] != fingerprint):
        raise FileExistsError(exists)
    if not isinstance(terminal_states, dict) or not terminal_states:
        raise ValueError('terminal_states must be a nonempty name -> barcode list dict')
    states, used = {}, set()
    for label, cells in terminal_states.items():
        _key(label, 'terminal state name')
        if not isinstance(cells, (list, tuple, pd.Index, np.ndarray)) or not len(cells):
            raise ValueError('terminal sets must be nonempty barcode sequences')
        cells = list(cells)
        if any(not isinstance(c, str) or c not in a.obs_names for c in cells):
            raise ValueError('terminal set contains unknown or non-string barcode')
        if len(set(cells)) != len(cells) or used.intersection(cells):
            raise ValueError('terminal sets must be unique and disjoint, without overlap')
        states[label] = cells
        used.update(cells)
    # Reverse reachability rejects closed transient classes before the direct solve.
    from scipy.sparse.csgraph import breadth_first_order
    reverse = t.T.tocsr()
    reverse.data = (reverse.data > 0).astype(float)    # only positive transitions connect
    reverse.eliminate_zeros()
    # One virtual source joined to every terminal cell: multi-source reachability.
    targets = np.unique(a.obs_names.get_indexer(list(used)))
    source = sparse.csr_matrix((np.ones(len(targets)), (np.zeros(len(targets), dtype=int), targets + 1)),
                               shape=(1, a.n_obs + 1))
    graph = sparse.vstack([source, sparse.hstack([sparse.csr_matrix((a.n_obs, 1)), reverse])]).tocsr()
    reached = breadth_first_order(graph, 0, directed=True, return_predecessors=False)
    if len(reached) - 1 != a.n_obs:
        raise ValueError('no absorption: some transient cells cannot reach any supplied terminal state')
    try:
        from cellrank.kernels import PrecomputedKernel
        from cellrank.estimators import GPCCA
    except ImportError as exc:
        raise RuntimeError('cellrank optional backend is required; see docs/DEPENDENCIES.md') from exc
    # GPCCA native term_states/lineages keys remain confined to this scratch copy.
    scratch = _model_copy(a)
    with _model_scope(None, n_jobs):
        estimator = GPCCA(PrecomputedKernel(scratch, obsp_key=transition_key))
        estimator.set_terminal_states(states=states)
        estimator.compute_fate_probabilities(solver='direct', use_petsc=False,
                                             n_jobs=n_jobs, show_progress_bar=False)
    probabilities = estimator.fate_probabilities
    table = pd.DataFrame(np.asarray(probabilities), index=a.obs_names.copy(),
                         columns=list(probabilities.names)).loc[:, list(states)]
    values = table.to_numpy()
    if (not np.isfinite(values).all() or (values < 0).any()
            or not np.allclose(values.sum(axis=1), 1, atol=1e-8)):
        raise ValueError('GPCCA returned invalid absorption probabilities')
    b = _model_copy(a)
    b.obsm[out_key] = table
    _model_registry(b)
    terminals = pd.DataFrame([(name, cell) for name, cells in states.items() for cell in cells],
                             columns=['terminal_state', 'cell_id'])
    analyses = dict(_registry.section(b, _registry.ANALYSES))
    analyses['cellrank_fate'] = {
        **analyses.get('cellrank_fate', {}),
        'transition_fingerprint': fingerprint, 'output_fingerprint': _fate_fingerprint(table, terminals),
        'transition_key': transition_key, 'output_key': out_key, 'solver': 'direct',
        'use_petsc': False, 'n_jobs': n_jobs, 'cellrank_version': version('cellrank'),
        'terminal_states': terminals,
        'terminal_inference': 'none; user supplied barcode sets', 'shape': np.asarray(table.shape),
        'inherited_status': _model_inherited(a)}
    _registry.set_field(b, _registry.ANALYSES, analyses)
    return _model_return(data, b)


def _scatter_grid(embedding, values, titles):
    """py_scripts plot_cellrank_result panel layout: up to three columns, viridis.

    One ggplot per column of ``values``, because each panel has its own colour limits.
    """
    from matplotlib.transforms import nonsingular
    from plotnine import aes, element_text, geom_point, ggplot, labs, scale_color_cmap, theme
    from sctidy.plotting._plotnine_compat import _panel_grid, theme_sctidy

    def panel(index):
        frame = pd.DataFrame({'x': embedding[:, 0], 'y': embedding[:, 1], 'value': values[:, index]})
        # Own limits per panel, widened like a Matplotlib colorbar when all values are equal.
        limits = nonsingular(frame['value'].min(), frame['value'].max(), expander=0.1)
        return (ggplot(frame, aes('x', 'y', color='value'))
                # plotnine draws an area of pi * size**2: 3 square points without an outline.
                + geom_point(size=(3 / np.pi) ** 0.5, stroke=0)
                + scale_color_cmap(cmap_name='viridis', limits=limits)
                + labs(x='umap_1', y='umap_2', color='', title=titles[index])
                + theme_sctidy()
                # Narrow colour bars and small titles leave room for three panels in a row.
                + theme(figure_size=_CELLRANK_FIGSIZE, legend_key_width=9, legend_box_spacing=0.01,
                        plot_title=element_text(size=10, weight='normal', ha='center')))

    return _panel_grid([panel(index) for index in range(values.shape[1])], ncol=3)


# Default size (inches) of each returned composition.
_CELLRANK_FIGSIZE = (10.0, 8.0)


@sctidy_io
@single_threaded
def plot_cellrank_result(data, *,
                         title=None, axis_labels=True, legend_position='right', figsize=None, show=True,
                         save=None, dpi=300):
    """Plot run_cellrank_fate terminal-state memberships and fate probabilities on X_umap.

    Reads obsm['cellrank_fate_probabilities'] and the terminal barcode sets in
    uns['sctidy']['analyses']['cellrank_fate']; memberships are 1 for supplied
    terminal barcodes and 0 elsewhere (no macrostate fitting or inference).
    Preserves the input. Each returned entry is a plotnine composition of one panel per
    terminal state in fate-column order (up to three columns, own colour limits per panel),
    10 x 8 inches by default. The whole dict is displayed as one figure with
    terminal_states above fate_probabilities; ending a cell with a single entry, such as
    ``result['terminal_states'] + theme(figure_size=(10, 10))``, displays only that entry.
    ``+ theme(figure_size=...)`` sizes the whole entry; use ``& theme(...)`` to apply other
    theme elements to every panel (``+`` changes the last cell only).

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` with ``run_cellrank_fate`` output and a finite two-column
        ``obsm['X_umap']``.
    title : default None
        String heading or mapping from terminal_states or fate_probabilities to text.
    axis_labels : default True
        Set False to hide axis labels, tick marks and tick text.
    legend_position : default 'right'
        One of right, left, top, bottom or none.
    figsize : default None
        Positive finite (width, height) tuple in inches of each entry. None keeps the default.
    show : default True
        Display once after optional export.
    save : default None
        Directory for terminal_states.png and fate_probabilities.png. None skips export.
    dpi : default 300
        Positive finite export resolution in dots per inch.

    Returns
    -------
    dict with ``terminal_states`` and ``fate_probabilities`` (plotnine compositions that accept ``+
    theme(figure_size=...)`` and ``& theme(...)``).

    Examples
    --------
    >>> from plotnine import theme
    >>> from sctidy.trajectory.cellrank_analysis import plot_cellrank_result
    >>> result = plot_cellrank_result(fate_adata)
    >>> result['terminal_states'] + theme(figure_size=(10, 10))
    >>> result = plot_cellrank_result(fate_adata, show=False, save='fate')
    """
    from sctidy.trajectory.velocity_analysis import _plot_adata
    a = _plot_adata(data)
    if 'X_umap' not in a.obsm:
        raise ValueError('input lacks obsm["X_umap"]')
    embedding = np.asarray(a.obsm['X_umap'])
    if embedding.shape != (a.n_obs, 2) or embedding.dtype.kind not in 'iuf' or not np.isfinite(embedding).all():
        raise ValueError('X_umap must be finite real numeric shaped (n_obs, 2)')
    fate = a.obsm.get('cellrank_fate_probabilities')
    analyses = _registry.section(a, _registry.ANALYSES)
    record = analyses.get('cellrank_fate') if isinstance(analyses, dict) else None
    if not isinstance(fate, pd.DataFrame) or not isinstance(record, dict):
        raise ValueError('run_cellrank_fate output (obsm fate DataFrame and analysis record) is required')
    if not fate.index.equals(a.obs_names) or fate.shape[1] < 1:
        raise ValueError('fate probabilities must be indexed by obs_names with at least one state')
    probabilities = fate.to_numpy(dtype=float)
    if not np.isfinite(probabilities).all():
        raise ValueError('fate probabilities must be finite')
    terminal = record.get('terminal_states')
    if not isinstance(terminal, pd.DataFrame) or not {'terminal_state', 'cell_id'}.issubset(terminal.columns):
        raise ValueError('cellrank_fate record lacks the terminal_state/cell_id table')
    states = [str(s) for s in fate.columns]
    if set(terminal['terminal_state'].astype(str)) != set(states):
        raise ValueError('terminal-state table does not match fate columns')
    rows = a.obs_names.get_indexer(terminal['cell_id'].astype(str))
    if (rows < 0).any():
        raise ValueError('terminal-state table contains unknown barcodes')
    memberships = np.zeros(probabilities.shape)
    memberships[rows, [states.index(str(s)) for s in terminal['terminal_state']]] = 1.0
    from sctidy.plotting._plotnine_compat import _plot_output_options
    names = ('terminal_states', 'fate_probabilities')
    finish = _plot_output_options(title, axis_labels, legend_position, figsize, show, save, dpi,
                                  add_title=True, panels=names)
    return finish({
        'terminal_states': _scatter_grid(embedding, memberships,
                                         [f'terminal state: {s}' for s in states]),
        'fate_probabilities': _scatter_grid(embedding, probabilities,
                                            [f'fate probability: {s}' for s in states]),
    })
