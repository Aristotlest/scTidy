"""Explicit Harmony embedding adapter; no count correction or implicit workflow."""
from sctidy._vendor.harmony import UPSTREAM_VERSION
import numbers

import numpy as np
import pandas as pd

from sctidy.core.single_cell import _writable
from sctidy._utils.tidy_table import _metadata_columns as _columns
from sctidy.core._api_utils import resolve_reduction
from sctidy._utils.checks import _bool_flag as _bool, _positive_int, _positive_real
from sctidy.core._adata_utils import _target
from sctidy.core._threads import single_threaded
from sctidy.core import _registry
from sctidy._utils.checks import _mapping
from sctidy.core._adata_utils import _copy_uns
from sctidy.core._artifacts import record_default_reduction


def _protected(adata, root):
    protected = {'X_pca', 'X_umap'}
    reductions = _mapping(root.get('reductions', {}), 'reductions')
    for entry in reductions.values():
        if isinstance(entry, str): protected.add(entry)
        elif isinstance(entry, dict) and isinstance(entry.get('key'), str):
            protected.add(entry['key'])
        else: raise ValueError('invalid reduction registry entry')
    workflow = _mapping(root.get('dimensionality', {}), 'dimensionality')
    for operation, config in workflow.items():
        config = _mapping(config, 'dimensionality configuration')
        key = config.get('key_added')
        if operation in ('run_pca', 'run_umap') and isinstance(key, str):
            protected.add('X_' + key)
        source = config.get('use_rep')
        if isinstance(source, str): protected.add(source)
    for key, info in adata.uns.items():
        if not isinstance(info, dict): continue
        params = info.get('params', {})
        if not isinstance(params, dict): continue
        if ('variance' in info and 'variance_ratio' in info) or info.get('sctidy_kind') in ('pca', 'umap') or all(k in params for k in ('a','b')):
            protected.add('X_' + key)
        # Native Scanpy custom PCA uses the exact key in all three slots.
        # Require the actual scores/loadings/variance family, not its name.
        if 'variance' in info and 'variance_ratio' in info:
            scores = adata.obsm.get(key)
            loadings = adata.varm.get(key)
            if (scores is not None and loadings is not None and
                    len(scores.shape) == len(loadings.shape) == 2 and
                    scores.shape[1] == loadings.shape[1] and
                    np.shape(info['variance']) == np.shape(info['variance_ratio']) == (scores.shape[1],)):
                protected.add(key)
        if 'connectivities_key' in info or 'distances_key' in info:
            source = params.get('use_rep')
            if isinstance(source, str): protected.add(source)
    return protected


def _batch(series):
    if series.isna().any(): raise ValueError('batch_column contains missing values')
    values = series.tolist()
    numeric = all(isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))
                  and np.isfinite(x) for x in values)
    strings = all(isinstance(x, str) and x.strip() for x in values)
    if not values or not (numeric or strings):
        raise ValueError('batch_column must contain finite numeric or nonempty string identities, not bool or mixed types')
    codes, groups = pd.factorize(series, sort=False)
    if len(groups) < 2: raise ValueError('batch_column requires at least two observed batches')
    return pd.DataFrame({'batch': ['b' + str(i) for i in codes]}, index=series.index.copy()), len(groups)


@single_threaded
def run_harmony(data, *, batch_column, reduction='pca', key_added='X_pca_harmony',
                random_seed=0, theta=None, lamb=None, sigma=0.1, n_clusters=None,
                max_iter_harmony=10, max_iter_kmeans=20, epsilon_harmony=None,
                epsilon_cluster=1e-5, backend='harmonypy', overwrite=False, inplace=False):
    """Correct an explicit obsm embedding with Harmony.

    ``backend='harmonypy'`` (default) runs vendored harmonypy 0.0.10.
    ``backend='harmony_r'`` runs the pure-Python port of R harmony 2.1.0
    ``RunHarmony`` (float32 state, R ``set.seed(random_seed)`` random stream,
    batch levels ordered like R ``as.factor`` in the C locale). With the same
    embedding, cell order and seed it reproduces R to float32 rounding. Seurat
    ``HarmonyIntegration`` settings are ``max_iter_kmeans=20``,
    ``epsilon_cluster=1e-5``, ``epsilon_harmony=1e-2``; ``lamb=None`` there means
    R's automatic lambda, whereas harmonypy uses 1.

    Return the same container type, independently copied by default. Inplace
    returns the input. key_added is the exact obsm key (no X_ prefix added).
    Backed objects and inplace views are rejected. theta/lamb accept scalar
    values only; None retains backend defaults (``epsilon_harmony=None`` is
    1e-4 for harmonypy and 1e-2 for harmony_r). Technical batch selection and
    batch/condition confounding assessment remain the caller's responsibility.
    Existing graphs are retained, not recomputed or certified valid.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object (same type returned). Backed objects and inplace views are
        rejected.
    batch_column : required
        Existing obs column with at least two batches of finite numbers or nonempty strings (no
        missing, bool or mixed values).
    reduction : default 'pca'
        Lowercase reduction name of the input embedding (e.g. ``'pca'`` reads ``obsm['X_pca']``).
    key_added : default 'X_pca_harmony'
        Exact output obsm key (no ``X_`` prefix added); nonblank, no whitespace or slash; must not
        be the source or another protected representation.
    random_seed : default 0
        Integer seed in [0, 2**32-1] (``harmonypy``) or [0, 2**31-1] (``harmony_r``).
    theta : default None
        Scalar diversity penalty (0 or positive); ``None`` keeps the backend default.
    lamb : default None
        Scalar positive ridge penalty; ``None`` keeps the backend default (1 in harmonypy;
        automatic lambda in ``harmony_r``).
    sigma : default 0.1
        Positive soft-clustering width.
    n_clusters : default None
        Number of clusters in [2, n_obs]; ``None`` uses ``min(round(n_obs/30), 100)`` and raises if
        that is below 2.
    max_iter_harmony : default 10
        Positive integer maximum Harmony iterations.
    max_iter_kmeans : default 20
        Positive integer maximum clustering iterations per round.
    epsilon_harmony : default None
        Positive Harmony convergence tolerance; ``None`` gives 1e-4 (``harmonypy``) or 1e-2
        (``harmony_r``).
    epsilon_cluster : default 1e-05
        Positive clustering convergence tolerance.
    backend : default 'harmonypy'
        ``'harmonypy'`` or ``'harmony_r'``.
    overwrite : default False
        Allow replacing an existing ``obsm[key_added]``.
    inplace : default False
        Modify and return ``data`` instead of an independent copy.

    Returns
    -------
    Object of the input type with the corrected embedding in ``obsm[key_added]`` and the
    configuration (including convergence status) in
    ``uns['sctidy']['integration']['run_harmony']``; the corrected embedding becomes the default
    reduction (``uns['sctidy']['defaults']['reduction']``).

    Examples
    --------
    >>> from sctidy.integration.harmony import run_harmony
    >>> adata = run_harmony(adata, batch_column='sample', reduction='pca', key_added='X_pca_harmony')
    """
    from sctidy.core.tidy_object import sctidy_object
    wrapped = isinstance(data, sctidy_object)
    adata = data.adata if wrapped else data
    _bool(inplace, 'inplace'); _bool(overwrite, 'overwrite')
    if backend not in ('harmonypy', 'harmony_r'):
        raise ValueError("backend must be 'harmonypy' or 'harmony_r'")
    _writable(adata, not inplace)
    seed = _positive_int(random_seed, 'random_seed', minimum=0,
                         maximum=2**31-1 if backend == 'harmony_r' else 2**32-1)
    if not isinstance(batch_column, str) or batch_column not in adata.obs:
        raise ValueError('batch_column must explicitly name an existing obs column')
    meta, n_batches = _batch(adata.obs[batch_column])
    use_rep = resolve_reduction(adata, reduction)
    rep = adata.obsm[use_rep]
    if isinstance(rep, pd.DataFrame):
        _columns(rep)
        if not rep.index.equals(adata.obs_names) or not rep.columns.is_unique:
            raise ValueError('representation DataFrame must align exactly with obs_names and have unique columns')
        rep = rep.to_numpy(copy=True)
    if not isinstance(rep, np.ndarray) or rep.ndim != 2 or rep.dtype.kind not in 'iuf':
        raise ValueError('representation must be dense 2D real non-bool numeric')
    if rep.shape[0] != adata.n_obs or rep.shape[1] < 1 or not np.isfinite(rep).all():
        raise ValueError('representation must be finite with shape n_obs x positive input_dim')
    matrix = np.array(rep.T, dtype=float, copy=True)
    norms = np.linalg.norm(matrix, axis=0)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError('representation cell vectors must have finite nonzero norms')
    if not isinstance(key_added, str) or not key_added.strip() or any(c.isspace() for c in key_added) or '/' in key_added:
        raise ValueError('key_added must be a nonblank key without whitespace or slash')
    root = _registry.root(adata, strict=True)
    integration = _registry.section(adata, _registry.INTEGRATION, strict=True)
    _mapping(integration.get('run_harmony', {}), 'run_harmony configuration')
    if key_added == use_rep or key_added in _protected(adata, root):
        raise ValueError('key_added is a protected source or owned representation')
    if key_added in adata.obsm and not overwrite:
        raise ValueError('existing output requires overwrite=True')
    sigma = _positive_real(sigma, 'sigma')
    for name, value in (('theta',theta), ('lamb',lamb)):
        if value is not None:
            if name == 'theta' and isinstance(value,numbers.Real) and not isinstance(value,(bool,np.bool_)) and np.isfinite(value) and value == 0:
                continue
            _positive_real(value,name)
    theta = None if theta is None else float(theta)
    lamb = None if lamb is None else float(lamb)
    iterations = _positive_int(max_iter_harmony,'max_iter_harmony')
    kmeans = _positive_int(max_iter_kmeans,'max_iter_kmeans')
    if epsilon_harmony is None:
        epsilon_harmony = 1e-2 if backend == 'harmony_r' else 1e-4
    eh = _positive_real(epsilon_harmony,'epsilon_harmony')
    ec = _positive_real(epsilon_cluster,'epsilon_cluster')
    effective = min(int(np.round(adata.n_obs/30)),100) if n_clusters is None else _positive_int(n_clusters,'n_clusters',minimum=2,maximum=adata.n_obs)
    if effective < 2:
        raise ValueError('backend default n_clusters is below 2; specify n_clusters explicitly (2..n_obs) or provide more cells')
    extra = {}
    if backend == 'harmony_r':
        from sctidy.integration._harmony_r import run_harmony_r, VERSION as backend_version
        labels = adata.obs[batch_column].to_numpy()
        labels = labels.astype(float) if all(isinstance(x, numbers.Real) for x in labels) else labels.astype(str)
        fit = run_harmony_r(matrix.T, [labels], random_seed=seed, theta=theta, sigma=sigma, lambda_=lamb,
                            nclust=effective, max_iter=iterations, max_iter_cluster=kmeans,
                            epsilon_cluster=ec, epsilon_harmony=eh)
        output = np.array(fit['embedding'], dtype=float, copy=True)
        if output.shape != rep.shape or not np.isfinite(output).all():
            raise ValueError('harmony_r embedding must be finite real n_obs x input_dim')
        extra = dict(n_iter=fit['n_iter'], kmeans_rounds=[int(x) for x in fit['kmeans_rounds']],
                     batch_levels=[str(x) for x in fit['levels'][0]])
        convergence = 'converged' if fit['converged'] else 'max_iter_reached'
    else:
        backend_version = UPSTREAM_VERSION
        if backend_version != '0.0.10':
            raise ValueError('only harmonypy 0.0.10 interface/orientation has been validated')
        from sctidy._vendor.harmony import harmony as harmonypy
        # This backend seeds NumPy's legacy RNG globally; restore caller state even
        # on failure. No concurrent-thread RNG isolation guarantee is made.
        state = np.random.get_state()
        try:
            fit = harmonypy.run_harmony(matrix.copy(), meta.copy(deep=True), ['batch'],
                random_state=seed, theta=theta, lamb=lamb, sigma=sigma, nclust=n_clusters,
                max_iter_harmony=iterations, max_iter_kmeans=kmeans,
                epsilon_harmony=eh, epsilon_cluster=ec, verbose=False)
        finally:
            np.random.set_state(state)
        corrected = getattr(fit, 'Z_corr', None)
        if (not isinstance(corrected,np.ndarray) or corrected.shape != matrix.shape or
                corrected.dtype.kind not in 'iuf' or not np.isfinite(corrected).all()):
            raise ValueError('harmonypy Z_corr must be finite real input_dim x n_obs')
        output = np.array(corrected.T, copy=True)
        convergence = 'not_certified'
    config = dict(config_version='1.0', backend=backend, backend_version=backend_version,
                  batch_column=batch_column, n_batches=n_batches, use_rep=use_rep,
                  key_added=key_added, input_dim=int(rep.shape[1]), random_state=seed,
                  theta='backend_default' if theta is None else theta,
                  lamb='backend_default' if lamb is None else lamb, sigma=sigma,
                  n_clusters='backend_default' if n_clusters is None else int(n_clusters),
                  effective_n_clusters=effective, max_iter_harmony=iterations,
                  max_iter_kmeans=kmeans, epsilon_harmony=eh, epsilon_cluster=ec,
                  convergence=convergence, **extra)
    candidate = _copy_uns(root)
    candidate.setdefault(_registry.INTEGRATION, {})['run_harmony'] = config
    # All ordinary failure-prone work precedes writes to an inplace target.
    target = _target(adata, not inplace)
    uns = dict(target.uns) if inplace else _copy_uns(adata.uns)
    uns[_registry.ROOT] = candidate
    result = data if inplace else (sctidy_object(target) if wrapped else target)
    target.obsm[key_added] = output
    target.uns = uns
    record_default_reduction(target, key_added)   # the integrated embedding is the default
    return result
