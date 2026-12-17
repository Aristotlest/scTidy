"""BANKSY neighbourhood-augmented spatial features with a vendored pybanksy 1.3.5 backend.

Thin, validated adapter over ``sctidy._vendor.banksy`` (pinned upstream
pybanksy 1.3.5, GPL-3.0; see its NOTICE and SOURCE_MANIFEST.json). The
external pybanksy distribution (``banksy``/``banksy_utils``) is not imported at
runtime; it is a test oracle only. Numerics are those of upstream
``initialize_banksy`` (spatial kNN graphs with distance-decay weights and
azimuthal Gabor filter (AGF) phases) followed by ``generate_banksy_matrix``
(neighbour-mean and AGF matrices, per-feature z-scoring and lambda mixing).

Only feature construction is vendored. Upstream PCA, UMAP, Leiden/mclust,
plotting and data loading are not: chain the returned object into the
existing scTidy functions (``dimensionality.run_pca``, ``build_neighbors``,
``find_clusters``/``run_samples_clustering``, ``route='scanpy'``). See docs/BANKSY.md.

scTidy conventions are applied here only (the vendored copy keeps upstream
names): ``data``/``source``/``coordinate_key`` parameters, explicit
validation before computation, one returned object, h5ad-safe outputs and no
saving. The vendored functions run on an isolated temporary AnnData and their
console output is discarded.
"""
import contextlib
import io
import numbers

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core.single_cell import _validate, get_expression
from sctidy._utils.tidy_table import _copy_metadata
from sctidy.core._threads import single_threaded
from sctidy._utils.checks import _source_spec as _source
from sctidy._utils.typing import Data

__all__ = ['build_banksy_matrix']

NBR_WEIGHT_DECAYS = ('scaled_gaussian', 'reciprocal', 'reciprocal_squared', 'uniform', 'ranked')
BACKEND = 'vendored pybanksy 1.3.5'
# obsm key of the coordinates inside the isolated backend AnnData.
_WORK_COORDINATES = 'coord_xy'


def _native(data):
    from sctidy.core.tidy_object import sctidy_object
    wrapped = isinstance(data, sctidy_object)
    a = data.adata if wrapped else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _validate(a)
    if a.isbacked:
        raise ValueError('backed AnnData is unsupported; explicitly call to_memory() first')
    return a, wrapped


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _lambda(value):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
            or not np.isfinite(value) or not 0 <= value <= 1):
        raise ValueError('lambda_value must be a finite real number in [0, 1]')
    return float(value)


def _coordinates(a, coordinate_key):
    if not isinstance(coordinate_key, str) or coordinate_key not in a.obsm:
        raise ValueError('coordinate_key must name an existing obsm key')
    value = a.obsm[coordinate_key]
    coords = value.to_numpy() if isinstance(value, pd.DataFrame) else np.asarray(value)
    if (coords.ndim != 2 or coords.shape != (a.n_obs, 2) or coords.dtype.kind not in 'iuf'
            or not np.isfinite(coords).all()):
        raise ValueError(f'obsm[{coordinate_key!r}] must be finite real numeric (x, y) coordinates '
                         'with exactly two columns')
    return np.array(coords, dtype=np.float64, copy=True)


def _expression(a, source):
    expression = get_expression(a, source=source, copy=False)
    matrix = expression.matrix
    if not sparse.issparse(matrix):
        matrix = np.asarray(matrix)
    values = matrix.data if sparse.issparse(matrix) else matrix
    if (np.iscomplexobj(values) or not np.issubdtype(values.dtype, np.number)
            or np.issubdtype(values.dtype, np.bool_) or not np.isfinite(values).all()):
        raise ValueError('selected expression matrix must contain only finite real numeric values')
    if matrix.shape[1] == 0:
        raise ValueError('selected expression matrix must contain at least one feature')
    return matrix, expression.obs_ids, expression.feature_ids


@single_threaded
def build_banksy_matrix(data: Data, *, source=None, coordinate_key='spatial', lambda_value, n_neighbors=15,
                        nbr_weight_decay='scaled_gaussian', max_m=1) -> Data:
    """Build the BANKSY neighbourhood-augmented feature matrix (pybanksy 1.3.5).

    Runs the vendored upstream ``initialize_banksy`` and
    ``generate_banksy_matrix`` on the selected expression source and
    two-dimensional spatial coordinates. Upstream expects normalised (e.g.
    log-normalised) expression of selected (e.g. highly variable) features;
    nothing is transformed or selected here. Subset features beforehand, for
    example ``data[:, data.var['highly_variable']]``.

    Parameters
    ----------
    data : AnnData or sctidy_object
        Cells (or spots) by features. Never modified.
    source : str
        Explicit 'X', 'raw', or 'layer:<key>'. The selected matrix is
        densified, as upstream.
    coordinate_key : str
        obsm key of the (x, y) coordinates, e.g. 'spatial'. Exactly two finite
        numeric columns. All cells form one coordinate frame (no per-library
        graphs); offset or split multi-sample data before calling.
    lambda_value : float
        Neighbourhood contribution in [0, 1] (upstream ``lambda_param``). The
        own-expression block is scaled by sqrt(1 - lambda); neighbour blocks
        share lambda with weights halving per AGF order (upstream
        ``concatenate_all``).
    n_neighbors : int, default 15
        Spatial neighbours of the m = 0 graph (upstream ``num_neighbours``,
        ``k_geom``). The order-m AGF graph uses ``n_neighbors * (m + 1)``
        neighbours, as upstream; requires ``n_obs > n_neighbors * (max_m + 1)``.
    nbr_weight_decay : str, default 'scaled_gaussian'
        Upstream decay: 'scaled_gaussian' (exp(-(r / median r)^2) per cell),
        'reciprocal', 'reciprocal_squared', 'uniform' or 'ranked' (upstream
        supports 'ranked' only with ``max_m=0``). Rows are normalised to sum 1.
    max_m : int, default 1
        Maximum AGF order. 0 gives the non-AGF BANKSY matrix (own and
        neighbour-mean blocks only); 1 (upstream recommendation) adds the
        first-order AGF block.

    Returns
    -------
    AnnData or sctidy_object
        A new object of the input type with cells x ((max_m + 2) * n_features)
        dense float64 ``X``: the scaled own-expression block followed by the
        neighbour blocks m = 0..max_m. ``var_names`` are upstream's
        (``<feature>``, ``<feature>_nbr_<m>``); var columns ``is_nbr`` and
        ``k`` (m, -1 for own expression) are upstream's, plus ``feature``
        (source feature ID). ``obs`` is a copy of the input obs,
        ``obsm[coordinate_key]`` a float64 copy of the coordinates and
        ``uns['banksy']`` the parameters. Pass the result to
        ``run_pca(..., source='X')`` and then the scTidy neighbour/clustering
        functions.

    Examples
    --------
    >>> from sctidy.spatial.banksy import build_banksy_matrix
    >>> banksy = build_banksy_matrix(spatial, source='layer:lognorm', coordinate_key='spatial', lambda_value=0.2, n_neighbors=15)
    """
    from sctidy._vendor import banksy as backend
    from sctidy.core.tidy_object import sctidy_object

    if source is not None:
        source = _source(source)
    lambda_value = _lambda(lambda_value)
    n_neighbors = _integer(n_neighbors, 'n_neighbors', 1)
    max_m = _integer(max_m, 'max_m', 0)
    if not isinstance(nbr_weight_decay, str) or nbr_weight_decay not in NBR_WEIGHT_DECAYS:
        raise ValueError(f'nbr_weight_decay must be one of {NBR_WEIGHT_DECAYS}')
    if nbr_weight_decay == 'ranked' and max_m != 0:
        raise ValueError("nbr_weight_decay='ranked' requires max_m=0 (upstream limitation)")
    a, wrapped = _native(data)
    if source is None:
        from sctidy.core._sources import LOG1P, resolve_source
        source = _source(resolve_source(a, None, LOG1P))
    coords = _coordinates(a, coordinate_key)
    if a.n_obs <= n_neighbors * (max_m + 1):
        raise ValueError(f'n_obs must exceed n_neighbors * (max_m + 1) = {n_neighbors * (max_m + 1)}')
    matrix, obs_ids, feature_ids = _expression(a, source)
    names = [str(f) for f in feature_ids] + [f'{f}_nbr_{m}' for m in range(max_m + 1)
                                             for f in feature_ids]
    if len(set(names)) != len(names):
        raise ValueError("feature IDs collide with BANKSY neighbour names '<feature>_nbr_<m>'")

    work = ad.AnnData(X=matrix, obs=pd.DataFrame(index=obs_ids.copy()),
                      var=pd.DataFrame(index=feature_ids.copy()))
    work.obsm[_WORK_COORDINATES] = coords.copy()
    # Upstream prints progress/timing; it is discarded. Only coord_keys[2] is
    # used when plotting is off. Constant features hit upstream's 0/0 z-score
    # (set to 0 by its nan_to_num); non-finite weights are rejected below.
    with contextlib.redirect_stdout(io.StringIO()), np.errstate(divide='ignore', invalid='ignore'):
        banksy_dict = backend.initialize_banksy(
            work, (None, None, _WORK_COORDINATES), num_neighbours=n_neighbors,
            nbr_weight_decay=nbr_weight_decay, max_m=max_m, plt_edge_hist=False,
            plt_nbr_weights=False, plt_agf_angles=False, plt_theta=False)
        weights = banksy_dict[nbr_weight_decay]['weights']
        if not all(np.isfinite(weights[m].data).all() for m in weights):
            raise ValueError('neighbour weights are not finite; coincident coordinates (zero '
                             'neighbour distances) are not supported by this decay')
        _, result = backend.generate_banksy_matrix(work, banksy_dict, [lambda_value], max_m,
                                                   verbose=False)

    var = result.var.copy()
    var.insert(0, 'feature', np.concatenate([feature_ids.to_numpy(dtype=str)] * (max_m + 2)))
    out = ad.AnnData(X=np.asarray(result.X, dtype=np.float64), obs=_copy_metadata(a.obs), var=var)
    out.obsm[coordinate_key] = coords
    out.uns['banksy'] = {
        'source': source, 'coordinate_key': coordinate_key, 'lambda_value': lambda_value,
        'n_neighbors': n_neighbors, 'nbr_weight_decay': nbr_weight_decay, 'max_m': max_m,
        'n_features': int(len(feature_ids)), 'backend': BACKEND,
    }
    return sctidy_object(out) if wrapped else out
