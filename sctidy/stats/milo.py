"""Milo neighbourhood differential abundance with a vendored pertpy 1.4.0 backend.

Thin, validated adapters over ``sctidy._vendor.milo`` (pinned upstream pertpy
1.4.0 ``Milo``, MIT; see its NOTICE and SOURCE_MANIFEST.json). The external
pertpy, mudata and scanpy packages are not imported at runtime; the installed
pertpy is a test oracle only. Numerics are those of upstream
``Milo.make_nhoods``, ``count_nhoods``, ``da_nhoods`` (pydeseq2 solver, edgeR
solver and the negative binomial mixed model for ``(1 | variable)`` random
intercepts),
``annotate_nhoods`` and ``annotate_nhoods_continuous``.

scTidy conventions are applied here only (the vendored copy keeps upstream
names): ``data``/``neighbors_key``/``reduction``/``sample_column``/``groupby``
parameters, ``random_seed``, ``inplace=False`` and ``overwrite=False``
defaults, explicit validation before computation, snake_case result columns
and h5ad-safe storage. Each adapter runs the vendored method on an isolated
temporary AnnData. The edgeR solver runs on scTidy's pure-Python port of
edgeR 5.0.0 (``sctidy._vendor.edger``) instead of R through rpy2. Plots,
neighbourhood graphs, grouping and neighbourhood marker tests are not
vendored. See docs/MILO.md.
"""
from importlib import import_module
from importlib.util import find_spec
import numbers
import re
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core._artifacts import resolve_neighbors_key
from sctidy.core.single_cell import _validate, _finish_write as _finish
from sctidy._utils.tidy_table import _copy_metadata
from sctidy.core._api_utils import resolve_reduction
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy._utils.checks import _python_bool as _bool
from sctidy._utils.typing import Data
from sctidy.core._idents import resolve_groupby

__all__ = ['build_milo_nhoods', 'run_milo_da', 'annotate_milo_nhoods',
           'annotate_milo_nhoods_continuous']

BACKEND = 'vendored pertpy 1.4.0 (Milo)'
_KIND = 'milo_nhoods'
_KEY = re.compile(r'[a-z][a-z0-9_]*')
# Upstream result columns -> scTidy columns (variance columns of random
# intercepts, '<variable>_variance', keep their upstream name).
RESULT_COLUMNS = {
    'index_cell': 'index_cell', 'kth_distance': 'kth_distance', 'logFC': 'log_fc',
    'logCPM': 'log_cpm', 'SE': 'se', 'tvalue': 't_value', 'F': 'f_statistic', 'PValue': 'p_value',
    'FDR': 'fdr',
    'Dispersion': 'dispersion', 'Logliklihood': 'log_likelihood', 'Converged': 'converged',
    'SpatialFDR': 'spatial_fdr',
}


# ------------------------------------------------------------------ helpers

def _object(data, inplace=False):
    from sctidy.core.tidy_object import sctidy_object
    if type(inplace) is not bool:
        raise TypeError('inplace must be Python bool')
    wrapped = isinstance(data, sctidy_object)
    a = data.adata if wrapped else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _validate(a)
    if a.isbacked:
        raise ValueError('backed AnnData is unsupported; explicitly call to_memory() first')
    if inplace and a.is_view:
        raise ValueError('view inplace writes rejected')
    return a, wrapped


def _key(value, name):
    if not isinstance(value, str) or not _KEY.fullmatch(value):
        raise ValueError(f'{name} must be a lowercase snake_case name such as {"nhoods"!r}')
    return value


def _obs_column(a, name, label):
    if not isinstance(name, str) or name not in a.obs.columns:
        raise ValueError(f'{label} must name an existing obs column')
    column = a.obs[name]
    if column.isna().any():
        raise ValueError(f'obs[{name!r}] must not contain missing values')
    return column


def _string_values(column, label):
    values = column.cat.categories if isinstance(column.dtype, pd.CategoricalDtype) else column
    if not all(isinstance(v, str) and v for v in values):
        raise ValueError(f'{label} values must be nonempty strings')


def _storage_keys(key):
    return {'obsm': key, 'index_cell': f'{key}_index_cell',
            'sampled_cell': f'{key}_sampled_cell', 'kth_distance': f'{key}_kth_distance'}


def _nhoods(a, nhoods_key):
    """Validated neighbourhood matrix, index-cell flags and kth distances."""
    _key(nhoods_key, 'nhoods_key')
    keys = _storage_keys(nhoods_key)
    info = a.uns.get(nhoods_key)
    if not isinstance(info, dict) or info.get('sctidy_kind') != _KIND:
        raise ValueError(f'uns[{nhoods_key!r}] is not a Milo neighbourhood result; '
                         'run build_milo_nhoods first')
    for column in (keys['index_cell'], keys['kth_distance']):
        if column not in a.obs.columns:
            raise ValueError(f'obs[{column!r}] is missing; run build_milo_nhoods first')
    matrix = a.obsm.get(nhoods_key) if nhoods_key in a.obsm else None
    if not sparse.issparse(matrix) or matrix.ndim != 2 or matrix.shape[0] != a.n_obs:
        raise ValueError(f'obsm[{nhoods_key!r}] must be a sparse cells x neighbourhoods matrix')
    matrix = sparse.csr_matrix(matrix)
    flags = a.obs[keys['index_cell']]
    if flags.dtype != bool:
        raise ValueError(f'obs[{keys["index_cell"]!r}] must be boolean')
    flags = flags.to_numpy(dtype=bool)
    positions = np.flatnonzero(flags)
    if positions.size == 0 or positions.size != matrix.shape[1]:
        raise ValueError(f'obs[{keys["index_cell"]!r}] must flag one index cell per neighbourhood')
    if not np.all(np.asarray(matrix[positions, np.arange(positions.size)]).ravel() == 1):
        raise ValueError(f'obsm[{nhoods_key!r}] columns do not contain their index cells')
    kth = pd.to_numeric(a.obs[keys['kth_distance']], errors='coerce').to_numpy(dtype=float)
    if not np.isfinite(kth[positions]).all():
        raise ValueError(f'obs[{keys["kth_distance"]!r}] must be finite for index cells')
    # Upstream stores 0 for non-index cells; scTidy stores NaN there.
    kth = np.where(flags, kth, 0.0)
    return matrix, flags, kth


def _nhood_work(a, matrix, flags, kth, columns=()):
    """Isolated AnnData in the upstream layout expected by count/annotate."""
    obs = pd.DataFrame(index=a.obs_names.copy())
    for name in columns:
        obs[name] = a.obs[name].copy()
    obs['nhood_ixs_refined'] = flags.astype(int)
    obs['nhood_kth_distance'] = kth
    work = ad.AnnData(obs=obs)
    work.obsm['nhoods'] = matrix
    return work


def _nhood_ids(n):
    return pd.Index([str(i) for i in range(n)])


# ------------------------------------------------------------ public API

@single_threaded
def build_milo_nhoods(data: Data, *, neighbors_key=None, reduction=None, prop=0.1, random_seed=0,
                      key_added='nhoods', overwrite=False, inplace=False) -> Data:
    """Define Milo neighbourhoods on an existing kNN graph (pertpy 1.4.0 ``make_nhoods``).

    A fraction ``prop`` of cells is sampled at random as candidate index
    cells; each candidate is replaced by the neighbour closest to the median
    position of its graph neighbours in ``reduction`` (refinement), and the
    unique refined vertices become the neighbourhood index cells. A
    neighbourhood is its index cell plus the cells adjacent to it in the
    connectivity graph (binarised).

    Parameters
    ----------
    data : AnnData or sctidy_object
        Cells with a scTidy/Scanpy neighbours result.
    neighbors_key : str or None
        ``uns`` key of the neighbours result (e.g. 'neighbors' from
        ``build_neighbors(route='scanpy')``); its distance and connectivity graphs are used.
        None uses the one neighbors graph built by ``build_neighbors(route='scanpy')``
        (``uns[<key>]`` with ``sctidy_kind`` 'neighbors' and both ``obsp`` graphs present) and
        raises when the object holds none or several; Seurat SNN graphs are not considered.
    reduction : str or None
        Reduction used for refinement ('pca' reads ``obsm['X_pca']``). None
        uses the reduction recorded in the neighbours parameters
        (``params['use_rep']``); an explicit value must match it when one is
        recorded. All columns are used, as upstream, even when the graph was
        built on fewer components (``n_pcs``).
    prop : float, default 0.1
        Fraction of cells sampled as candidate index cells, in (0, 1];
        ``round(n_obs * prop)`` cells are drawn.
    random_seed : int, default 0
        Seed of the index-cell sampling (upstream ``seed``); the same seed
        draws the same cells as upstream.
    key_added : str, default 'nhoods'
        Storage key (see Returns).
    overwrite : bool, default False
        Replace existing outputs under ``key_added``.
    inplace : bool, default False
        Write into ``data`` and return it; otherwise return a new object.

    Returns
    -------
    AnnData or sctidy_object
        Same type as ``data`` with ``obsm[key_added]`` (CSR cells x
        neighbourhoods, 1 for member cells; columns ordered by index-cell
        position), bool ``obs[f'{key_added}_index_cell']`` (refined index
        cells, one per neighbourhood), bool ``obs[f'{key_added}_sampled_cell']``
        (randomly sampled candidates), float ``obs[f'{key_added}_kth_distance']``
        (largest kNN distance of each index cell, NaN for other cells; used by
        the spatial FDR) and the parameters in ``uns[key_added]``.

    Examples
    --------
    >>> from sctidy.stats.milo import build_milo_nhoods
    >>> adata_nh = build_milo_nhoods(adata, neighbors_key='neighbors', reduction='pca', prop=0.1)
    """
    from sctidy._vendor.milo import Milo
    from sctidy.pp.dimensionality import _graphs

    a, wrapped = _object(data, inplace)
    _key(key_added, 'key_added')
    _bool(overwrite, 'overwrite')
    if (isinstance(prop, (bool, np.bool_)) or not isinstance(prop, numbers.Real)
            or not np.isfinite(prop) or not 0 < prop <= 1):
        raise ValueError('prop must be a finite real number in (0, 1]')
    if (isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, numbers.Integral)
            or random_seed < 0):
        raise ValueError('random_seed must be a nonnegative integer')
    prop, random_seed = float(prop), int(random_seed)
    neighbors_key = resolve_neighbors_key(a, neighbors_key, caller='build_milo_nhoods')
    graphs = _graphs(a, neighbors_key)
    info = a.uns[neighbors_key]
    params = info.get('params') if isinstance(info.get('params'), dict) else {}
    recorded = params.get('use_rep')
    if reduction is None:
        if not isinstance(recorded, str) or recorded not in a.obsm:
            raise ValueError('the neighbours parameters record no existing use_rep; pass reduction')
        use_rep = recorded
    else:
        use_rep = resolve_reduction(a, reduction)
        if isinstance(recorded, str) and recorded != use_rep:
            raise ValueError(f'reduction {reduction!r} (obsm[{use_rep!r}]) differs from the '
                             f'reduction of the neighbours graph (obsm[{recorded!r}])')
    rep = a.obsm[use_rep]
    if isinstance(rep, pd.DataFrame) or sparse.issparse(rep):
        raise ValueError(f'obsm[{use_rep!r}] must be a dense array')
    rep = np.asarray(rep)
    if (rep.ndim != 2 or rep.shape[0] != a.n_obs or rep.shape[1] < 1
            or rep.dtype.kind not in 'iuf' or not np.isfinite(rep).all()):
        raise ValueError(f'obsm[{use_rep!r}] must be a finite real 2-D array')
    connectivities = sparse.csr_matrix(graphs.obsp[info['connectivities_key']])
    distances = sparse.csr_matrix(graphs.obsp[info['distances_key']])
    if (np.diff(connectivities.indptr) == 0).any() or (np.diff((connectivities != 0).indptr) == 0).any():
        raise ValueError('every cell needs at least one neighbour in the connectivity graph')
    if int(np.round(a.n_obs * prop)) < 1:
        raise ValueError('prop samples no cell; increase prop')
    keys = _storage_keys(key_added)
    if not overwrite:
        taken = ([f'obsm[{key_added!r}]'] if key_added in a.obsm else []) + \
                ([f'uns[{key_added!r}]'] if key_added in a.uns else []) + \
                [f'obs[{c!r}]' for c in (keys['index_cell'], keys['sampled_cell'], keys['kth_distance'])
                 if c in a.obs.columns]
        if taken:
            raise ValueError(f'{", ".join(taken)} exist; use overwrite=True or another key_added')
    if key_added in a.obs.columns or key_added == neighbors_key:
        raise ValueError('key_added must differ from obs columns and neighbors_key')

    work = ad.AnnData(obs=pd.DataFrame(index=a.obs_names.copy()))
    work.obsm[use_rep] = rep
    work.obsp['connectivities'] = connectivities
    work.obsp['distances'] = distances
    work.uns['neighbors'] = {'params': {'use_rep': use_rep}}
    with warnings.catch_warnings():
        # setdiag on the CSR graph changes its sparsity structure (upstream).
        warnings.simplefilter('ignore', sparse.SparseEfficiencyWarning)
        Milo().make_nhoods(work, neighbors_key=None, prop=prop, seed=random_seed, copy=False)

    nhoods = sparse.csr_matrix(work.obsm['nhoods'])
    index_cell = work.obs['nhood_ixs_refined'].to_numpy() == 1
    sampled = work.obs['nhood_ixs_random'].to_numpy() == 1
    kth = np.where(index_cell, work.obs['nhood_kth_distance'].to_numpy(dtype=float), np.nan)
    name = use_rep[2:].lower() if use_rep.startswith('X_') and len(use_rep) > 2 else use_rep
    record = {
        'sctidy_kind': _KIND, 'neighbors_key': neighbors_key, 'reduction': name,
        'use_rep': use_rep, 'prop': prop, 'random_seed': random_seed,
        'n_sampled': int(sampled.sum()), 'n_nhoods': int(nhoods.shape[1]), 'backend': BACKEND,
    }

    def write(target):
        target.obsm[key_added] = nhoods
        target.obs[keys['index_cell']] = index_cell
        target.obs[keys['sampled_cell']] = sampled
        target.obs[keys['kth_distance']] = kth
        target.uns[key_added] = record
    return _finish(data, a, wrapped, inplace, write)


def _design_covariates(a, design, sample_column):
    from sctidy._vendor.milo._milo_glmm import parse_random_effects
    if not isinstance(design, str) or not design.strip().startswith('~'):
        raise ValueError("design must be a formula string such as '~ condition'")
    fixed_design, random_effects = parse_random_effects(design)
    # Same covariate parsing as upstream da_nhoods (split on '+' and '*').
    terms = [x.strip(' ') for x in re.split('\\+|\\*', fixed_design.lstrip('~ '))]
    covariates = list(dict.fromkeys(x for x in terms if x not in {'', '0', '1'}))
    covariates += [x for x in random_effects if x not in covariates]
    if not covariates:
        raise ValueError('design must name at least one obs column')
    samples = a.obs[sample_column]
    for name in covariates:
        if name not in a.obs.columns:
            raise ValueError(f'design term {name!r} is not an obs column; only obs columns joined '
                             "by '+' or '*' and '(1 | column)' random intercepts are supported")
        if name == sample_column:
            raise ValueError('sample_column cannot be a design covariate')
        column = _obs_column(a, name, 'design term')
        per_sample = pd.DataFrame({'s': samples.to_numpy(), 'v': column.to_numpy()}) \
            .drop_duplicates().groupby('s', observed=True).size()
        if (per_sample > 1).any():
            raise ValueError(f'obs[{name!r}] must have one value per sample of obs[{sample_column!r}]; '
                             f'ambiguous samples: {per_sample.index[per_sample > 1].tolist()[:5]}')
    return covariates, bool(random_effects)


@sctidy_io
@single_threaded
def run_milo_da(data, *, sample_column=None, design, nhoods_key='nhoods', model_contrasts=None,
                solver='pydeseq2', reml=True, max_iter=50, tol=1e-5):
    """Test neighbourhoods for differential abundance (pertpy 1.4.0 ``count_nhoods`` + ``da_nhoods``).

    Cells of each sample are counted per neighbourhood. Without random
    intercepts, counts are TMM-normalised, dispersions are estimated with
    PyDESeq2 and the contrast is tested with a negative binomial
    likelihood-ratio test (upstream ``solver='pydeseq2'``, the default), or,
    with ``solver='edger'``, the R miloR 2.10.0 ``testNhoods`` defaults are
    reproduced on the edgeR 5.0.0 port: TMM, ``estimateDisp``,
    ``glmQLFit(robust=TRUE, legacy=TRUE)`` and the quasi-likelihood F-test
    (with the Poisson bound of legacy fits). A design with
    ``(1 | column)`` random intercepts is fitted with upstream's negative
    binomial mixed model (pseudo-likelihood; t test with between-within
    degrees of freedom). The spatial FDR is a Benjamini-Hochberg adjustment
    weighted by the inverse kth-neighbour distance of the index cells.

    Parameters
    ----------
    data : AnnData or sctidy_object
        Cells with neighbourhoods from ``build_milo_nhoods``. Not modified.
    sample_column : str or None, default None
        obs column of biological replicate sample IDs (nonempty strings).
        ``None`` uses the default sample column (``set_default_sample``) or the
        only recognised one, and raises otherwise.
    design : str
        Formula, e.g. ``'~ condition'``, ``'~ batch + condition'`` or
        ``'~ condition + (1 | donor)'``. Terms must be obs columns joined by
        '+' or '*', each constant within a sample; ``+ 0`` drops the
        intercept. Without ``model_contrasts`` the last design coefficient is
        tested (upstream).
    nhoods_key : str, default 'nhoods'
        ``key_added`` of ``build_milo_nhoods``.
    model_contrasts : str or None
        R-style contrast over design coefficients, e.g.
        ``'conditionB - conditionA'``; the intercept is then dropped (upstream).
    solver : {'pydeseq2', 'edger'}, default 'pydeseq2'
        ``'pydeseq2'``: PyDESeq2 dispersions and a likelihood-ratio test
        (close to, but not, the edgeR test). ``'edger'``: edgeR
        quasi-likelihood F-test as in R miloR, computed by the vendored
        pure-Python edgeR 5.0.0 port (no R needed; needs formulaic). With
        ``model_contrasts``, a term naming a reference level raises
        ``ValueError`` (as limma ``makeContrasts`` in R). Ignored by the mixed
        model.
    reml, max_iter, tol
        Mixed model: REML variance components, maximum iterations and
        convergence tolerance. Ignored without random intercepts.

    Returns
    -------
    dict
        ``results``: DataFrame with one row per neighbourhood (index '0',
        '1', ... as in ``obsm[nhoods_key]`` column order) and columns
        ``index_cell``, ``kth_distance``, ``log_fc`` (log2), ``log_cpm``,
        ``p_value``, ``fdr`` (BH; fixed-effect solvers only) and
        ``spatial_fdr``; ``solver='edger'`` adds ``f_statistic`` (QL F) and
        reports edgeR's ``logCPM`` (aveLogCPM at the common dispersion); the
        mixed model adds ``se``, ``t_value``, ``<column>_variance`` per random
        intercept, ``dispersion``, ``log_likelihood`` and ``converged``.
        Neighbourhoods without cells in the tested samples have NaN
        statistics and ``spatial_fdr`` 1 (upstream). Upstream
        ``subset_samples`` (deprecated in pertpy 1.1.0 as buggy in edge
        cases) is not exposed: subset cells before ``build_milo_nhoods``.
        ``counts``: AnnData of samples x neighbourhoods cell counts with the
        sample covariates in ``obs`` and ``index_cell``/``kth_distance`` in
        ``var``.

    Examples
    --------
    >>> from sctidy.stats.milo import run_milo_da
    >>> milo_res = run_milo_da(adata_nh, sample_column='sample', design='~ condition')
    >>> nhood_results = milo_res['results']
    """
    from sctidy.core._idents import resolve_sample_column
    sample_column = resolve_sample_column(data, sample_column, caller='run_milo_da')
    from sctidy._vendor.milo import Milo

    a, _ = _object(data)
    matrix, flags, kth = _nhoods(a, nhoods_key)
    sample_values = _obs_column(a, sample_column, 'sample_column')
    _string_values(sample_values, 'sample_column')
    covariates, mixed = _design_covariates(a, design, sample_column)
    if model_contrasts is not None and (not isinstance(model_contrasts, str) or not model_contrasts.strip()):
        raise ValueError('model_contrasts must be None or a nonempty string')
    if not isinstance(solver, str) or solver not in ('pydeseq2', 'edger'):
        raise ValueError("solver must be 'pydeseq2' or 'edger'")
    _bool(reml, 'reml')
    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, numbers.Integral) or max_iter < 1:
        raise ValueError('max_iter must be a positive integer')
    if (isinstance(tol, (bool, np.bool_)) or not isinstance(tol, numbers.Real)
            or not np.isfinite(tol) or tol <= 0):
        raise ValueError('tol must be a finite positive real')
    if mixed:
        if find_spec('formulaic') is None:
            raise ImportError("the Milo mixed model needs formulaic; install 'sctidy[de]'")
    elif solver == 'edger':
        if find_spec('formulaic') is None:
            raise ImportError("Milo solver='edger' needs formulaic; install 'sctidy[de]'")
    else:
        try:
            import_module('pydeseq2')
        except ImportError as error:
            raise ImportError("Milo DA testing needs pydeseq2; install 'sctidy[de]'") from error

    work = _nhood_work(a, matrix, flags, kth, [sample_column, *covariates])
    if isinstance(work.obs[sample_column].dtype, pd.CategoricalDtype):
        # Unused sample categories would be zero-count samples that upstream
        # cannot match to covariates; they are never tested.
        work.obs[sample_column] = work.obs[sample_column].cat.remove_unused_categories()
    milo = Milo()
    with warnings.catch_warnings():
        # Upstream builds the count AnnData with a default RangeIndex var.
        warnings.simplefilter('ignore', ad.ImplicitModificationWarning)
        mdata = milo.count_nhoods(work, sample_col=sample_column)
    with np.errstate(divide='ignore', invalid='ignore'):
        milo.da_nhoods(mdata, design=design, model_contrasts=model_contrasts,
                       reml=reml, max_iter=int(max_iter), tol=float(tol), solver=solver)
    sample_adata = mdata['milo']

    var = sample_adata.var
    results = var.rename(columns=RESULT_COLUMNS).copy()
    if 'converged' in results.columns:
        results['converged'] = results['converged'].astype('boolean')
    results.index = pd.Index(var.index.astype(str), name=None)
    obs = _copy_metadata(sample_adata.obs)
    obs.index = pd.Index(obs.index.astype(str), name=None)
    counts = ad.AnnData(X=sparse.csr_matrix(sample_adata.X), obs=obs,
                        var=var[['index_cell', 'kth_distance']].copy())
    counts.var_names = results.index.copy()
    return {'results': results, 'counts': counts}


def _annotation_work(a, nhoods_key, column):
    from sctidy._vendor.milo._mudata import MuData
    matrix, flags, kth = _nhoods(a, nhoods_key)
    work = _nhood_work(a, matrix, flags, kth, [column])
    nhood_space = ad.AnnData(var=pd.DataFrame(index=_nhood_ids(matrix.shape[1])))
    return MuData({'rna': work, 'milo': nhood_space}), nhood_space


@sctidy_io
@single_threaded
def annotate_milo_nhoods(data, *, groupby=None, nhoods_key='nhoods'):
    """Majority label of each neighbourhood (pertpy 1.4.0 ``annotate_nhoods``).

    Parameters
    ----------
    data : AnnData or sctidy_object
        Cells with neighbourhoods from ``build_milo_nhoods``. Not modified.
    groupby : str
        Non-numeric obs column of cell labels without missing values.
    nhoods_key : str, default 'nhoods'
        ``key_added`` of ``build_milo_nhoods``.

    Returns
    -------
    dict
        ``annotation``: DataFrame indexed by neighbourhood ('0', '1', ...;
        the index of ``run_milo_da`` results) with ``annotation`` (most
        frequent label; first label in column order on ties) and
        ``annotation_fraction`` (its fraction of the neighbourhood's cells).
        ``fractions``: DataFrame of neighbourhoods x labels with the fraction
        of each label (columns in ``pandas.get_dummies`` order, including
        unused categories).

    Examples
    --------
    >>> from sctidy.stats.milo import annotate_milo_nhoods
    >>> nhood_annot = annotate_milo_nhoods(adata_nh, groupby='celltype')
    """
    groupby = resolve_groupby(data, groupby, caller='annotate_milo_nhoods')
    from sctidy._vendor.milo import Milo
    a, _ = _object(data)
    column = _obs_column(a, groupby, 'groupby')
    if pd.api.types.is_numeric_dtype(column):
        raise ValueError(f'obs[{groupby!r}] is numeric; use annotate_milo_nhoods_continuous')
    mdata, nhood_space = _annotation_work(a, nhoods_key, groupby)
    Milo().annotate_nhoods(mdata, anno_col=groupby)
    labels = list(nhood_space.uns['annotation_labels'])
    fractions = pd.DataFrame(np.asarray(nhood_space.varm['frac_annotation']),
                             index=nhood_space.var_names.copy(), columns=labels)
    annotation = pd.DataFrame({'annotation': nhood_space.var['nhood_annotation'].to_numpy(),
                               'annotation_fraction': nhood_space.var['nhood_annotation_frac']
                               .to_numpy(dtype=float)}, index=nhood_space.var_names.copy())
    return {'annotation': annotation, 'fractions': fractions}


@single_threaded
def annotate_milo_nhoods_continuous(data, *, value_column, nhoods_key='nhoods'):
    """Mean of a numeric cell covariate per neighbourhood (pertpy 1.4.0 ``annotate_nhoods_continuous``).

    Parameters
    ----------
    data : AnnData or sctidy_object
        Cells with neighbourhoods from ``build_milo_nhoods``. Not modified.
    value_column : str
        Finite real numeric (not boolean) obs column, e.g. pseudotime or a score.
    nhoods_key : str, default 'nhoods'
        ``key_added`` of ``build_milo_nhoods``.

    Returns
    -------
    DataFrame
        Indexed by neighbourhood ('0', '1', ...; the index of ``run_milo_da``
        results) with column ``mean`` (upstream ``nhood_<value_column>``).

    Examples
    --------
    >>> from sctidy.stats.milo import annotate_milo_nhoods_continuous
    >>> nhood_pseudotime = annotate_milo_nhoods_continuous(adata_nh, value_column='pseudotime')
    """
    from sctidy._vendor.milo import Milo
    a, _ = _object(data)
    column = _obs_column(a, value_column, 'value_column')
    if (not pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column)
            or not np.isfinite(column.to_numpy(dtype=float)).all()):
        raise ValueError(f'obs[{value_column!r}] must be finite real numeric (not boolean)')
    mdata, nhood_space = _annotation_work(a, nhoods_key, value_column)
    Milo().annotate_nhoods_continuous(mdata, anno_col=value_column)
    values = nhood_space.var[f'nhood_{value_column}'].to_numpy(dtype=float)
    return pd.DataFrame({'mean': values}, index=nhood_space.var_names.copy())
