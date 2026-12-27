"""CellTypist logistic-regression cell annotation with a vendored CellTypist 1.7.1 backend.

Thin adapter over ``sctidy._vendor.celltypist`` (pinned CellTypist 1.7.1, Teichmann
Lab, MIT; see its NOTICE and SOURCE_MANIFEST.json). The numerics are those of
upstream ``celltypist.train`` (genes scaled with a StandardScaler fitted on the
reference, values clipped at 10, one-vs-rest logistic regression or SGD, optional
two-pass feature selection) and ``celltypist.annotate`` (query genes matched to the
model, scaled with the model's scaler, decision scores, sigmoid probabilities,
'best match' or 'prob match' labels and optional majority voting over clusters).

scTidy conventions are applied here only: explicit ``source`` matrices, validation
of the log1p CP10k input before computation, a dense-memory budget for training,
a seeded fit, no change to the inputs, results as obs/obsm columns and an uns
record. The external celltypist, click, openpyxl and matplotlib are not imported at
runtime; an installed celltypist is a test oracle only. See docs/CELLTYPIST.md.
"""
import copy
import os
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy._utils.checks import _mapping, _positive_integral, _python_bool, _real
from sctidy.core import _registry
from sctidy.core._adata_utils import _copy_uns, _native_adata, _source_axis, _target
from sctidy.core._boundary import sctidy_io
from sctidy.core._sources import LOG1P, resolve_source
from sctidy.core._threads import single_threaded
from sctidy.core.single_cell import _writable

__all__ = ['train_celltypist', 'run_celltypist']

CELLTYPIST_VERSION = '1.7.1'
BACKEND = f'vendored CellTypist {CELLTYPIST_VERSION}: train, annotate (Classifier, majority_vote)'
_METHOD = f'celltypist_{CELLTYPIST_VERSION}_v1'
_TARGET_SUM = 10000.0
_MAX_LOG1P = 9.22          # upstream bound for log1p CP10k values (log1p(1e4) = 9.2104)
_SOLVERS = ('liblinear', 'lbfgs', 'newton-cg', 'sag', 'saga')
_MODES = ('best match', 'prob match')


def _matrix(a, source):
    if source == 'X':
        return a.X
    if source == 'raw':
        return a.raw.X
    return a.layers[source[6:]]


def _row_chunks(n, step=20000):
    for start in range(0, n, step):
        yield start, min(n, start + step)


def _log1p_cp10k_report(matrix):
    """Count cells outside [0, 9.22] and cells whose expm1 row sum is not 10000 +/- 1."""
    n_range = n_sum = 0
    for start, stop in _row_chunks(matrix.shape[0]):
        block = matrix[start:stop]
        if sparse.issparse(block):
            block = sparse.csr_matrix(block)
            values = block.data.astype(np.float64)
            if not np.isfinite(values).all():
                raise ValueError('expression contains nonfinite values')
            low = np.minimum(block.min(axis=1).toarray().ravel(), 0.0)
            high = block.max(axis=1).toarray().ravel()
            sums = np.asarray(sparse.csr_matrix((np.expm1(values), block.indices, block.indptr),
                                                shape=block.shape).sum(axis=1)).ravel()
        else:
            block = np.asarray(block, dtype=np.float64)
            if not np.isfinite(block).all():
                raise ValueError('expression contains nonfinite values')
            low, high = block.min(axis=1), block.max(axis=1)
            sums = np.expm1(block).sum(axis=1)
        n_range += int(np.sum((low < 0) | (high > _MAX_LOG1P)))
        n_sum += int(np.sum(np.abs(sums - _TARGET_SUM) > 1))
    return n_range, n_sum


def _labels(values, column):
    """Reference labels as strings; cells with missing labels are dropped."""
    keep = ~values.isna().to_numpy()
    kept = values[keep]
    if isinstance(kept.dtype, pd.CategoricalDtype):
        kept = kept.astype(object)
    if pd.api.types.is_bool_dtype(kept) or pd.api.types.is_float_dtype(kept):
        raise ValueError(f'obs[{column!r}] must hold labels as strings or integers')
    out = []
    for x in kept:
        if isinstance(x, str) and x.strip():
            out.append(x)
        elif isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)):
            out.append(str(int(x)))
        else:
            raise ValueError(f'obs[{column!r}] labels must be nonblank strings or integers')
    if len(set(out)) < 2:
        raise ValueError('at least two reference labels are needed')
    return keep, np.array(out, dtype=object)


def _features(a, features, source, axis):
    if features is None:
        return np.ones(len(axis), dtype=bool)
    if isinstance(features, str):
        if source == 'raw':
            raise ValueError("features as a var column name needs a source on the var axis, not 'raw'")
        if features not in a.var.columns:
            raise ValueError('features must name an existing boolean var column')
        column = a.var[features]
        if not pd.api.types.is_bool_dtype(column) or column.isna().any():
            raise ValueError(f'var[{features!r}] must be boolean without missing values')
        mask = column.to_numpy(dtype=bool)
    else:
        if isinstance(features, (bytes, dict)) or not hasattr(features, '__len__'):
            raise TypeError('features must be None, a boolean var column name or a list of gene IDs')
        features = list(features)
        if not all(isinstance(f, str) and f for f in features):
            raise ValueError('features must be nonempty string gene IDs')
        if len(set(features)) != len(features):
            raise ValueError('features contains duplicate IDs')
        missing = [f for f in features if f not in set(axis)]
        if missing:
            raise ValueError(f'{len(missing)} features are not in the source feature axis, e.g. {missing[:5]}')
        mask = np.asarray(axis.isin(features))
    if mask.sum() < 2:
        raise ValueError('at least two features are needed')
    return mask


def _key(key_added):
    if (not isinstance(key_added, str) or not key_added.strip() or any(c.isspace() for c in key_added)
            or '/' in key_added):
        raise ValueError('key_added must be a nonblank key without whitespace or slash')
    return key_added


class _seeded_global_rng:
    """Seed NumPy's global RNG (upstream mini-batch sampling uses it) and restore it afterwards."""

    def __init__(self, seed):
        self.seed = seed

    def __enter__(self):
        if self.seed is not None:
            self.state = np.random.get_state()
            np.random.seed(self.seed)

    def __exit__(self, *exc):
        if self.seed is not None:
            np.random.set_state(self.state)
        return False


@sctidy_io
@single_threaded
def train_celltypist(reference, *, label_column, source=None, features=None, check_expression=True,
                     with_mean=True, C=1.0, solver=None, max_iter=None, use_SGD=False, alpha=0.0001,
                     mini_batch=False, batch_number=100, batch_size=1000, n_epochs=10,
                     balance_cell_type=False, feature_selection=False, top_genes=300,
                     random_state=0, n_jobs=None, details='', max_dense_bytes=4294967296):
    """Train a CellTypist model on one labelled reference (``celltypist.train`` 1.7.1).

    The reference must hold natural-log1p expression normalized to 10000 counts per cell
    (``normalize_log1p`` defaults). Genes are scaled (StandardScaler fitted on the reference,
    clipped at 10) and a one-vs-rest logistic regression (or SGD) is fitted per label. Reference
    cells with a missing label are dropped. The reference is not modified and nothing is saved;
    the model can be written with ``model.write(path)``.

    Parameters
    ----------
    reference : required
        Reference AnnData or ``sctidy_object`` in memory.
    label_column : required
        Reference ``obs`` column with labels (strings or integers); cells with missing labels are
        dropped. At least two labels are needed.
    source : default None
        Reference log1p CP10k expression: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None`` picks
        the one source registered as natural-log1p normalized (``'layer:lognorm'`` after
        ``normalize_log1p``).
    features : default None
        ``None`` uses all genes of the source. Otherwise a boolean ``var`` column name or a list of
        gene IDs (all must exist), for example highly variable genes; the expression check below is
        still run on all genes.
    check_expression : default True
        Bool; require every cell's ``sum(expm1(x))`` over all genes to be 10000 +/- 1 (upstream
        checks the first cell only).
    with_mean : default True
        Bool; center genes when scaling. Centering densifies a sparse matrix (see
        ``max_dense_bytes``); ``False`` keeps it sparse.
    C : default 1.0
        Positive real; inverse L2 regularization strength of the logistic regression.
    solver : default None
        Logistic regression solver; ``None`` uses ``'sag'`` above 50000 cells, else ``'lbfgs'``.
    max_iter : default None
        Positive integer; ``None`` uses 1000, 500 or 200 for <50k, <500k or more cells.
    use_SGD : default False
        Bool; fit an SGD logistic classifier instead.
    alpha : default 0.0001
        Positive real; L2 strength of the SGD classifier.
    mini_batch : default False
        Bool; mini-batch SGD (with ``use_SGD=True``).
    batch_number : default 100
        Positive integer; batches per epoch in mini-batch SGD.
    batch_size : default 1000
        Positive integer; cells per batch in mini-batch SGD.
    n_epochs : default 10
        Positive integer; epochs of mini-batch SGD.
    balance_cell_type : default False
        Bool; sample rare labels more often in mini-batch SGD.
    feature_selection : default False
        Bool; two-pass training: an SGD fit picks the ``top_genes`` genes with the largest absolute
        coefficients per label, then the final model is fitted on their union.
    top_genes : default 300
        Positive integer; genes kept per label in feature selection.
    random_state : default 0
        Integer seed passed to scikit-learn (``sag``/``saga``/SGD) and used for upstream's
        mini-batch sampling, which draws from NumPy's global RNG (seeded and restored around the
        call). ``None`` keeps upstream's unseeded behaviour.
    n_jobs : default None
        scikit-learn ``n_jobs`` for the one-vs-rest fits; ``None`` is one job.
    details : default ''
        Free-text model description stored in ``model.description['details']``.
    max_dense_bytes : default 4294967296
        Positive integer bounding the dense training matrix (and its scaled copy) before it is
        built.

    Returns
    -------
    ``celltypist.models.Model`` (vendored class): ``model.cell_types``, ``model.features``,
    ``model.classifier`` (scikit-learn), ``model.scaler`` and ``model.description``.

    Examples
    --------
    >>> from sctidy.annotation.celltypist import train_celltypist
    >>> model = train_celltypist(ref, label_column='cell_type', source='layer:lognorm', features='highly_variable')
    """
    from sctidy._vendor import celltypist as ct
    for name, value in (('check_expression', check_expression), ('with_mean', with_mean),
                        ('use_SGD', use_SGD), ('mini_batch', mini_batch),
                        ('balance_cell_type', balance_cell_type),
                        ('feature_selection', feature_selection)):
        _python_bool(value, name)
    C = _real(C, 'C', positive=True)
    alpha = _real(alpha, 'alpha', positive=True)
    if solver is not None and solver not in _SOLVERS:
        raise ValueError(f'solver must be None or one of {_SOLVERS}')
    if max_iter is not None:
        max_iter = _positive_integral(max_iter, 'max_iter')
    batch_number = _positive_integral(batch_number, 'batch_number')
    batch_size = _positive_integral(batch_size, 'batch_size')
    n_epochs = _positive_integral(n_epochs, 'n_epochs')
    top_genes = _positive_integral(top_genes, 'top_genes')
    max_dense_bytes = _positive_integral(max_dense_bytes, 'max_dense_bytes')
    if random_state is not None:
        if isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, (int, np.integer)) \
                or not 0 <= random_state < 2 ** 32:
            raise ValueError('random_state must be None or an integer in [0, 2**32)')
        random_state = int(random_state)
    if n_jobs is not None and (isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer))
                               or n_jobs == 0):
        raise ValueError('n_jobs must be None or a nonzero integer')
    if not isinstance(details, str):
        raise TypeError('details must be a string')

    r = _native_adata(reference)
    if not isinstance(label_column, str) or label_column not in r.obs.columns:
        raise ValueError('label_column must name an existing reference obs column')
    source = resolve_source(r, source, LOG1P)
    genes = _source_axis(r, source)
    mask = _features(r, features, source, genes)
    keep, labels = _labels(r.obs[label_column], label_column)
    matrix = _matrix(r, source)
    cells = np.flatnonzero(keep)
    n_genes = int(mask.sum())
    if with_mean or not sparse.issparse(matrix):      # centering densifies; scaling copies
        itemsize = np.dtype(matrix.dtype).itemsize if matrix.dtype.kind == 'f' else 8
        charge = 2 * len(cells) * n_genes * itemsize
        if charge > max_dense_bytes:
            raise ValueError(f'max_dense_bytes exceeded before materialization: centering needs {charge} '
                             'bytes; restrict features, downsample cells or use with_mean=False')
    if check_expression:
        n_range, n_sum = _log1p_cp10k_report(matrix if keep.all() else matrix[cells])
        if n_range or n_sum:
            raise ValueError(f'{n_range + n_sum} reference cells are not log1p expression normalized to '
                             f'10000 counts per cell ({n_range} outside [0, {_MAX_LOG1P}], {n_sum} with '
                             'sum(expm1(x)) != 10000 +/- 1); use normalize_log1p or check_expression=False')
    x = matrix[cells] if not keep.all() else matrix
    x = x[:, np.flatnonzero(mask)] if not mask.all() else x
    x = sparse.csr_matrix(x) if sparse.issparse(x) else np.asarray(x)
    kwargs = {} if random_state is None else {'random_state': random_state}
    with _seeded_global_rng(random_state):
        model = ct.train(x, labels=labels, genes=np.asarray(genes[mask], dtype=object),
                         check_expression=False, with_mean=with_mean, C=C, solver=solver,
                         max_iter=max_iter, n_jobs=n_jobs, use_SGD=use_SGD, alpha=alpha,
                         mini_batch=mini_batch, batch_number=batch_number, batch_size=batch_size,
                         epochs=n_epochs, balance_cell_type=balance_cell_type,
                         feature_selection=feature_selection, top_genes=top_genes,
                         details=details, source=f'scTidy train_celltypist ({source})',
                         version=CELLTYPIST_VERSION, **kwargs)
    return model


def _model(model):
    """A private copy of a vendored or upstream model, a .pkl path, or a built-in model name."""
    from sctidy._vendor.celltypist import models
    if isinstance(model, (str, os.PathLike)):
        path = os.fspath(model)
        if os.path.isfile(path):
            return models.Model.load(os.path.abspath(path))
        if os.sep in path or not path.endswith('.pkl'):
            raise FileNotFoundError(f'no model file {path!r}; pass a model, a .pkl path or a '
                                    "CellTypist model name such as 'Immune_All_Low.pkl'")
        models.download_models(model=path)                 # explicit built-in name: download once
        return models.Model.load(path)
    if all(hasattr(model, name) for name in ('classifier', 'scaler', 'description')):
        clf = model.classifier
        if not hasattr(clf, 'features') or not hasattr(clf, 'classes_'):
            raise ValueError('model.classifier must be a fitted CellTypist classifier with features')
        # Classifier.celltype edits the classifier while predicting; keep the caller's model intact.
        return models.Model(copy.deepcopy(clf), copy.deepcopy(model.scaler), dict(model.description))
    raise TypeError('model must be a CellTypist Model (from train_celltypist), a .pkl path or a model name')


def _over_clustering(values, column):
    if values.isna().any():
        raise ValueError(f'groupby column {column!r} contains missing values')
    return values.astype(str).to_numpy(dtype=object)


def _over_clustering_graph(tmp):
    """Attach upstream's CPU over-clustering graph to ``tmp`` (``_construct_neighbor_graph``).

    The steps are upstream's (genes in >= 5 cells, 2500 HVGs, scale clipped at 10, 50 PCs,
    10 neighbours on 50 PCs); only the neighbour call goes through ``_scanpy_neighbors``, which
    hands scanpy the same pynndescent transformer but returns ``csr_matrix`` distances. Called
    directly, scanpy 1.11 with scipy 1.15 fails on the ``csr_array`` graph that pynndescent
    gives at 8192 cells or more (``getnnz``). Upstream then finds the graph and runs its Leiden
    over-clustering on it.
    """
    import scanpy as sc

    from sctidy.pp.dimensionality import _scanpy_neighbors
    adata = tmp.copy()
    sc.pp.filter_genes(adata, min_cells=5)
    sc.pp.highly_variable_genes(adata, n_top_genes=min([2500, adata.n_vars]))
    adata = adata[:, adata.var.highly_variable]
    sc.pp.scale(adata, max_value=10)
    sc.pp.pca(adata, n_comps=50)
    _scanpy_neighbors(sc, adata, n_neighbors=10, n_pcs=50)
    tmp.obsm['X_pca'] = adata.obsm['X_pca']
    tmp.obsp['connectivities'] = adata.obsp['connectivities']
    tmp.obsp['distances'] = adata.obsp['distances']
    tmp.uns['neighbors'] = adata.uns['neighbors']


def _default_resolution(n):
    for limit, resolution in ((5000, 5), (20000, 10), (40000, 15), (100000, 20), (200000, 25)):
        if n < limit:
            return resolution
    return 30


@sctidy_io
@single_threaded
def run_celltypist(data, model, *, source=None, mode='best match', p_threshold=0.5,
                   majority_voting=False, groupby=None, min_prop=0.0, return_type='query',
                   key_added='celltypist', overwrite=False, inplace=False):
    """Annotate query cells with a CellTypist model (``celltypist.annotate`` 1.7.1).

    Query genes are matched to the model's genes, scaled with the model's scaler (clipped at 10),
    and each label gets a one-vs-rest decision score and a sigmoid probability. ``'best match'``
    takes the label with the largest score; ``'prob match'`` gives every label with probability
    above ``p_threshold`` (joined by ``'|'``, or ``'Unassigned'``). With ``majority_voting`` each
    cluster (``groupby``, or upstream's over-clustering: 2500 HVGs, 50 PCs, 10 neighbours, Leiden
    at resolution 5-30 by cell count) takes its most frequent label. Inputs are not modified unless
    ``inplace=True``; nothing is saved.

    Parameters
    ----------
    data : required
        Query AnnData or ``sctidy_object`` in memory.
    model : required
        Model from ``train_celltypist`` (or an upstream CellTypist ``Model``), a path to a ``.pkl``
        model, or a CellTypist built-in model name such as ``'Immune_All_Low.pkl'``, which is
        downloaded into ``~/.celltypist`` (or ``$CELLTYPIST_FOLDER``) on first use. The caller's
        model object is not changed.
    source : default None
        Query log1p CP10k expression: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None`` picks the
        one source registered as natural-log1p normalized. Values outside [0, 9.22] raise; cells
        whose ``sum(expm1(x))`` is not 10000 +/- 1 give a warning, as upstream does for its first
        cell.
    mode : default 'best match'
        ``'best match'`` or ``'prob match'`` (multi-label).
    p_threshold : default 0.5
        Real in (0, 1); probability threshold for ``'prob match'``.
    majority_voting : default False
        Bool; relabel each cluster with its most frequent predicted label. Skipped with a warning
        for 50 cells or fewer, as upstream does.
    groupby : default None
        Query ``obs`` column used as the clusters for majority voting; ``None`` runs upstream's
        over-clustering. Needs ``majority_voting=True``.
    min_prop : default 0.0
        Real in [0, 1]; a cluster whose top label covers a smaller fraction of its cells becomes
        ``'Heterogeneous'``.
    return_type : default 'query'
        ``'query'``, ``'predictions'`` or ``'both'``.
    key_added : default 'celltypist'
        Non-blank key without whitespace or ``/`` used to name outputs.
    overwrite : default False
        Bool; required to replace existing outputs with the same key.
    inplace : default False
        Bool; write into ``data`` (not allowed with ``return_type='predictions'``).

    Returns
    -------
    Query object of the input type (``'query'``) with obs ``<key>_labels``, ``<key>_conf_score``
    (largest probability), ``<key>_over_clustering`` and ``<key>_majority_voting`` (with majority
    voting), obsm ``<key>_probabilities`` (cells x labels) and
    ``uns['sctidy']['annotation']['run_celltypist'][key]``; a ``DataFrame`` (rows = cells) with
    ``labels``, ``conf_score``, ``over_clustering``/``majority_voting`` and ``prob.<label>``
    (``'predictions'``); or ``dict`` ``{'query', 'predictions'}`` (``'both'``).

    Examples
    --------
    >>> from sctidy.annotation.celltypist import run_celltypist
    >>> adata = run_celltypist(adata, model, source='layer:lognorm', majority_voting=True, groupby='seurat_leiden_res_2')
    """
    from sctidy._vendor import celltypist as ct
    from sctidy.core.tidy_object import sctidy_object, _record, _mapping as _record_mapping
    wrapped = isinstance(data, sctidy_object)
    for name, value in (('majority_voting', majority_voting), ('overwrite', overwrite),
                        ('inplace', inplace)):
        _python_bool(value, name)
    if mode not in _MODES:
        raise ValueError(f'mode must be one of {_MODES}')
    p_threshold = _real(p_threshold, 'p_threshold')
    if not 0 < p_threshold < 1:
        raise ValueError('p_threshold must be in (0, 1)')
    min_prop = _real(min_prop, 'min_prop')
    if not 0 <= min_prop <= 1:
        raise ValueError('min_prop must be in [0, 1]')
    if return_type not in ('query', 'predictions', 'both'):
        raise ValueError("return_type must be 'query', 'predictions' or 'both'")
    if inplace and return_type == 'predictions':
        raise ValueError('inplace requires query output')
    if groupby is not None and not majority_voting:
        raise ValueError('groupby is used for majority voting; set majority_voting=True')
    key = _key(key_added)

    q = _native_adata(data)
    if return_type != 'predictions':
        _writable(q, not inplace)
    if groupby is not None and (not isinstance(groupby, str) or groupby not in q.obs.columns):
        raise ValueError('groupby must name an existing query obs column')
    source = resolve_source(q, source, LOG1P)
    genes = _source_axis(q, source)
    owned_obs = [f'{key}_{s}' for s in ('labels', 'conf_score', 'over_clustering', 'majority_voting')]
    root = _registry.root(q, strict=True)
    annotation = _registry.section(q, _registry.ANNOTATION, strict=True)
    records = _mapping(annotation.get('run_celltypist', {}), 'run_celltypist records')
    if return_type != 'predictions':
        exists = [c for c in owned_obs if c in q.obs] + [f'{key}_probabilities'] * (f'{key}_probabilities' in q.obsm)
        if key in records:
            exists.append(f'record {key}')
        if exists and not overwrite:
            raise ValueError(f'existing CellTypist output {exists}; use overwrite=True')
        if _record_mapping(_record(q), 'defaults').get('idents') in set(owned_obs):
            raise ValueError('CellTypist output cannot overwrite active identities')
    clusters = _over_clustering(q.obs[groupby], groupby) if groupby is not None else None

    matrix = _matrix(q, source)
    n_range, n_sum = _log1p_cp10k_report(matrix)
    if n_range:
        raise ValueError(f'{n_range} query cells have values outside [0, {_MAX_LOG1P}]; CellTypist needs '
                         'log1p expression normalized to 10000 counts per cell')
    if n_sum:
        warnings.warn(f'{n_sum} of {q.n_obs} query cells do not have sum(expm1(x)) = 10000 +/- 1 over the '
                      'source genes; CellTypist expects all genes, log1p normalized to 10000 counts per '
                      'cell, and predictions may be less accurate', UserWarning, stacklevel=3)
    lr = _model(model)
    used = int(np.isin(np.asarray(genes, dtype=object), lr.features).sum())
    if used == 0:
        raise ValueError('no query genes overlap the model features; check that both use the same gene IDs')
    x = sparse.csr_matrix(matrix) if sparse.issparse(matrix) else np.asarray(matrix)
    tmp = ad.AnnData(X=x, obs=pd.DataFrame(index=q.obs_names.copy()),
                     var=pd.DataFrame(index=pd.Index(genes, dtype=object).copy()))
    voting = majority_voting and q.n_obs > 50
    if majority_voting and not voting:
        warnings.warn(f'{q.n_obs} query cells are too few for over-clustering; majority voting is '
                      'skipped, as upstream does', UserWarning, stacklevel=3)
    with warnings.catch_warnings():
        # Upstream ignores every UserWarning process-wide; only the two its over-clustering
        # raises on a temporary copy (scaling an AnnData view, centering a sparse matrix) are
        # silenced here.
        warnings.filterwarnings('ignore', message='Received a view of an AnnData', category=UserWarning)
        warnings.filterwarnings('ignore', message='zero-centering a sparse', category=UserWarning)
        if voting and clusters is None:
            _over_clustering_graph(tmp)
        result = ct.annotate(tmp, model=lr, mode=mode, p_thres=p_threshold, majority_voting=voting,
                             over_clustering=clusters, min_prop=min_prop)
    table_labels = result.predicted_labels
    prob = result.probability_matrix
    classes = [str(c) for c in prob.columns]
    labels = table_labels['predicted_labels'].astype(str).to_numpy(dtype=object)
    categories = classes if mode == 'best match' else sorted(set(labels))
    conf = prob.max(axis=1).to_numpy(dtype=np.float64)

    table = pd.DataFrame(index=pd.Index(q.obs_names, dtype=object))
    table['labels'] = pd.Categorical(labels, categories=categories)
    table['conf_score'] = conf
    if voting:
        over = table_labels['over_clustering'].astype(str).to_numpy(dtype=object)
        vote = table_labels['majority_voting'].astype(str).to_numpy(dtype=object)
        table['over_clustering'] = pd.Categorical(over, categories=sorted(set(over), key=_natural))
        extra = ['Heterogeneous'] if 'Heterogeneous' in set(vote) and 'Heterogeneous' not in categories else []
        table['majority_voting'] = pd.Categorical(vote, categories=[c for c in categories if c in set(vote)] + extra)
    for j, lab in enumerate(classes):
        table[f'prob.{lab}'] = prob.iloc[:, j].to_numpy(dtype=np.float64)
    if return_type == 'predictions':
        return table

    config = dict(config_version='1.0', method=_METHOD, celltypist_version=CELLTYPIST_VERSION,
                  backend=BACKEND, source=source, mode=mode, p_threshold=p_threshold,
                  majority_voting=bool(voting), majority_voting_requested=majority_voting,
                  min_prop=min_prop, label_order=list(classes),
                  n_model_features=int(len(lr.features)), n_features_used=used,
                  n_query_genes=int(len(genes)), n_cells_off_cp10k=n_sum,
                  model_description={k: str(v) for k, v in lr.description.items()}, key_added=key)
    if voting:
        if groupby is not None:
            config['groupby'] = groupby
        else:
            config['over_clustering'] = 'upstream leiden (2500 HVGs, 50 PCs, 10 neighbours)'
            config['over_clustering_resolution'] = _default_resolution(q.n_obs)
    candidate = _copy_uns(root)
    candidate.setdefault(_registry.ANNOTATION, {})['run_celltypist'] = {**_copy_uns(records), key: config}

    target = _target(q, not inplace)
    uns = dict(target.uns) if inplace else _copy_uns(q.uns)
    obs = target.obs.drop(columns=[c for c in owned_obs if c in target.obs])
    obs[f'{key}_labels'] = table['labels'].to_numpy()
    obs[f'{key}_conf_score'] = conf
    if voting:
        obs[f'{key}_over_clustering'] = table['over_clustering'].to_numpy()
        obs[f'{key}_majority_voting'] = table['majority_voting'].to_numpy()
    obs.index = target.obs_names
    target.obs = obs
    target.obsm[f'{key}_probabilities'] = pd.DataFrame(prob.to_numpy(dtype=np.float64),
                                                       index=target.obs_names.copy(),
                                                       columns=pd.Index(classes, dtype=object))
    target.uns = uns
    _registry.update_root(target, candidate)
    out = data if inplace else (sctidy_object(target) if wrapped else target)
    return out if return_type == 'query' else {'query': out, 'predictions': table}


def _natural(value):
    """Sort integer-like cluster names numerically, others after them as strings."""
    return (0, int(value), '') if value.lstrip('-').isdigit() else (1, 0, value)
