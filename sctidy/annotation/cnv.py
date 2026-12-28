"""Copy-number variation (CNV) inference with a vendored infercnvpy 0.6.1 backend.

Thin, validated adapters over ``sctidy._vendor.infercnvpy`` (pinned upstream
infercnvpy 0.6.1, BSD-3-Clause; see its NOTICE and SOURCE_MANIFEST.json). The
external infercnvpy package is not imported at runtime; it is a test oracle
only. Numerics are those of upstream ``infercnvpy.tl.infercnv``,
``cnv_score``, ``ithgex`` and ``ithcna``; chunks are processed serially.

scTidy conventions are applied here only (the vendored copy keeps upstream
names): ``data``/``source``/``groupby``/``reduction``/``*_column`` parameters,
``inplace=False`` and ``overwrite=False`` defaults, one same-type result, and
h5ad-safe outputs. Each adapter calls the vendored function on an isolated
temporary AnnData and writes the renamed outputs to the returned object.
"""
from collections.abc import Sequence
import numbers
import re

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core.single_cell import get_expression
from sctidy.core._api_utils import resolve_reduction
from sctidy.core._threads import require_single_thread, single_threaded
from sctidy._utils.checks import (
    _positive_integral as _positive_int,
    _python_bool as _bool,
    _source_spec as _source,
)
from sctidy.core.single_cell import (
    _finish_write as _finish,
    _writable_object as _object,
)
from sctidy._utils.typing import Data

_POSITION_COLUMNS = ('chromosome', 'start', 'end')
_KEY = re.compile(r'[a-z][a-z0-9_]*')
# Internal key of the CNV matrix inside the isolated backend AnnData.
_WORK_REP = 'cnv'


def _nonnegative_real(value, name, *, positive=False):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
            or not np.isfinite(value) or value < 0 or (positive and value == 0)):
        kind = 'positive' if positive else 'nonnegative'
        raise ValueError(f'{name} must be a finite {kind} real')
    return value


def _key(value, name):
    if not isinstance(value, str) or not _KEY.fullmatch(value):
        raise ValueError(f'{name} must be a lowercase snake_case name such as {"cnv"!r}')
    return value


def _finite(matrix, label):
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    if (np.iscomplexobj(values) or not np.issubdtype(values.dtype, np.number)
            or np.issubdtype(values.dtype, np.bool_) or not np.isfinite(values).all()):
        raise ValueError(f'{label} must contain only finite real numeric values')


def _positions(a, source, feature_ids, exclude):
    """Selected source's chromosome/start/end table, aligned to its feature axis."""
    frame = a.raw.var if source == 'raw' else a.var
    missing = [c for c in _POSITION_COLUMNS if c not in frame.columns]
    if missing:
        where = 'raw.var' if source == 'raw' else 'var'
        raise ValueError(f'{where} must contain explicit genomic position columns {list(_POSITION_COLUMNS)}; '
                         f'missing {missing}. No annotation is downloaded or inferred.')
    table = frame.loc[feature_ids, list(_POSITION_COLUMNS)].copy()
    chromosome = table['chromosome']
    present = ~chromosome.isnull()
    if any(not isinstance(v, str) for v in chromosome[present]):
        raise ValueError('chromosome values must be strings (missing values mark unpositioned genes)')
    for column in ('start', 'end'):
        values = table[column]
        if pd.api.types.is_bool_dtype(values) or not pd.api.types.is_numeric_dtype(values):
            raise ValueError(f'{column} must be numeric')
        if not np.isfinite(values[present].to_numpy(dtype=float)).all():
            raise ValueError(f'{column} must be finite for every gene with a chromosome')
    kept = chromosome[present]
    if exclude is not None:
        kept = kept[~kept.isin(exclude)]
    used = [v for v in kept.unique() if v.startswith('chr') and v != 'chrM']
    if not used:
        raise ValueError("no gene lies on a 'chr'-prefixed chromosome (other than chrM) after exclusion; "
                         "infercnvpy only smooths chromosomes named like 'chr1'")
    if any('/' in v for v in used):
        raise ValueError("chromosome names must not contain '/' (they become h5ad keys of chr_pos)")
    return table


@single_threaded
def run_infercnv(data: Data, *, source=None, reference_column=None, reference_categories=None,
                 reference=None, lfc_clip=3, window_size=100, step=10, dynamic_threshold=1.5,
                 exclude_chromosomes=('chrX', 'chrY'), chunk_size=5000, key_added='cnv',
                 calculate_gene_values=False, n_jobs=1, overwrite=False, inplace=False) -> Data:
    """Infer CNV profiles by smoothing expression along the genome (infercnvpy 0.6.1).

    Runs the vendored upstream ``infercnvpy.tl.infercnv`` on the explicitly
    selected expression source (expected to be log-normalised expression).

    Parameters
    ----------
    data : AnnData or sctidy_object
        Cells by genes. The var table of the selected source (``raw.var`` for
        ``source='raw'``) must contain ``chromosome``, ``start`` and ``end``;
        genes with a missing chromosome are skipped with a warning. Only
        chromosomes named ``chr*`` (excluding ``chrM``) are smoothed, as upstream.
        No BioMart/GTF annotation is downloaded or inferred.
    source : str or None, default None
        'X', 'raw', or 'layer:<key>'. ``None`` picks the one source registered
        as natural-log1p normalized in ``uns['sctidy']['sources']``
        (``'layer:lognorm'`` after ``normalize_log1p``); among several the
        object default (``set_default_source``) chooses, otherwise it raises,
        as it does when there is none.
    reference_column, reference_categories : str and str/sequence, optional
        obs column and its category/categories marking normal reference cells
        (upstream ``reference_key``/``reference_cat``). Must be given together.
        Several categories use upstream's bounded min/max difference.
    reference : array-like, optional
        Explicit reference expression, shape (n_genes,) or (k, n_genes) on the
        selected source's feature axis. Mutually exclusive with
        ``reference_column``. Without any reference the mean of all cells is
        used and upstream's UserWarning is emitted.
    lfc_clip, window_size, step, dynamic_threshold, exclude_chromosomes
        Upstream parameters. ``dynamic_threshold=None`` disables noise
        filtering; the threshold is computed per cell chunk, as upstream.
    chunk_size : int, default 5000
        Cells per chunk (upstream ``chunksize``). Because the noise threshold is
        computed per chunk, results depend on ``chunk_size`` exactly as upstream.
    key_added : str, default 'cnv'
        Lowercase snake_case output family name: ``obsm['X_<key_added>']``
        (cells x windows CSR matrix; usable as ``reduction=key_added``),
        ``uns[key_added] = {'chr_pos': {chromosome: first window index (int)}}``
        and, with ``calculate_gene_values=True``,
        ``layers['<key_added>_gene_values']`` (dense float cells x genes on the
        main var axis, NaN for genes not covered by any window).
    calculate_gene_values : bool, default False
        Also compute per-gene CNV values. With ``source='raw'`` this requires
        ``raw.var_names`` to equal ``var_names``.
    n_jobs : int, default 1
        Only 1 is supported in this release; chunks run serially.
    overwrite : bool, default False
        Existing outputs of the ``key_added`` family are rejected before
        computation unless True; then the whole family (including a stale
        ``<key_added>_gene_values`` layer) is replaced.
    inplace : bool, default False
        Modify input only when True.

    Returns
    -------
    AnnData or sctidy_object
        Same type as input: an independent copy by default, the input when
        ``inplace=True``.

    Examples
    --------
    >>> from sctidy.annotation.cnv import run_infercnv
    >>> adata = run_infercnv(adata, source='layer:lognorm', reference_column='celltype', reference_categories=['T cells', 'B cells'])
    """
    from sctidy._vendor import infercnvpy as backend
    from sctidy.core._sources import LOG1P, resolve_source

    source = _source(resolve_source(data, source, LOG1P))
    n_jobs = require_single_thread(n_jobs, 'n_jobs')
    _nonnegative_real(lfc_clip, 'lfc_clip', positive=True)
    window_size = _positive_int(window_size, 'window_size')
    step = _positive_int(step, 'step')
    chunk_size = _positive_int(chunk_size, 'chunk_size')
    if dynamic_threshold is not None:
        _nonnegative_real(dynamic_threshold, 'dynamic_threshold')
    if exclude_chromosomes is not None:
        if isinstance(exclude_chromosomes, (str, bytes)) or not isinstance(exclude_chromosomes, Sequence):
            raise TypeError('exclude_chromosomes must be a sequence of chromosome names or None')
        exclude_chromosomes = list(exclude_chromosomes)
        if any(not isinstance(v, str) or not v for v in exclude_chromosomes):
            raise ValueError('exclude_chromosomes must contain nonempty strings')
    key_added = _key(key_added, 'key_added')
    _bool(calculate_gene_values, 'calculate_gene_values')
    _bool(overwrite, 'overwrite')
    a, wrapped = _object(data, inplace)
    obsm_key, layer_key = f'X_{key_added}', f'{key_added}_gene_values'
    existing = [f'obsm[{obsm_key!r}]'] if obsm_key in a.obsm else []
    existing += [f'uns[{key_added!r}]'] if key_added in a.uns else []
    existing += [f'layers[{layer_key!r}]'] if layer_key in a.layers else []
    if existing and not overwrite:
        raise ValueError(f'CNV outputs exist: {", ".join(existing)}; use overwrite=True or another key_added')

    expression = get_expression(a, source=source, copy=False)
    _finite(expression.matrix, 'selected expression matrix')
    if expression.matrix.shape[0] == 0:
        raise ValueError('data must contain at least one cell')
    if source == 'raw' and calculate_gene_values and not expression.feature_ids.equals(a.var_names):
        raise ValueError("calculate_gene_values with source='raw' requires raw.var_names to equal var_names")
    positions = _positions(a, source, expression.feature_ids, exclude_chromosomes)

    obs = pd.DataFrame(index=expression.obs_ids.copy())
    if reference is not None:
        if reference_column is not None or reference_categories is not None:
            raise ValueError('reference is mutually exclusive with reference_column/reference_categories')
        reference = np.array(reference, copy=True)
        if (reference.ndim not in (1, 2) or reference.shape[-1] != expression.matrix.shape[1]
                or (reference.ndim == 2 and reference.shape[0] < 1)):
            raise ValueError('reference must have shape (n_genes,) or (k, n_genes) of the selected source')
        _finite(reference, 'reference')
    elif (reference_column is None) != (reference_categories is None):
        raise ValueError('reference_column and reference_categories must be given together')
    elif reference_column is not None:
        if not isinstance(reference_column, str) or reference_column not in a.obs.columns:
            raise ValueError('reference_column must name an existing obs column')
        if isinstance(reference_categories, str):
            categories = [reference_categories]
        elif isinstance(reference_categories, Sequence) and not isinstance(reference_categories, bytes):
            categories = list(reference_categories)
        else:
            raise TypeError('reference_categories must be a string or a sequence of categories')
        if not categories:
            raise ValueError('reference_categories cannot be empty')
        values = set(a.obs[reference_column].dropna().unique())
        absent = [c for c in categories if c not in values]
        if absent:
            raise ValueError(f'reference categories not found in obs[{reference_column!r}]: {absent}')
        obs[reference_column] = a.obs[reference_column].to_numpy(copy=True)
        reference_categories = reference_categories if isinstance(reference_categories, str) else categories

    work = ad.AnnData(X=expression.matrix, obs=obs, var=positions)
    chr_pos, result, gene_values = backend.infercnv(
        work, reference_key=reference_column, reference_cat=reference_categories,
        reference=reference, lfc_clip=lfc_clip, window_size=window_size, step=step,
        dynamic_threshold=dynamic_threshold, exclude_chromosomes=exclude_chromosomes,
        chunksize=chunk_size, n_jobs=n_jobs, inplace=False, layer=None,
        key_added=key_added, calculate_gene_values=calculate_gene_values)

    # Upstream key gene_values_<key> -> scTidy <key>_gene_values; chr_pos
    # values (NumPy integers) are stored as plain ints for h5ad round trips.
    chromosome_starts = {str(k): int(v) for k, v in chr_pos.items()}

    def write(target):
        target.obsm[obsm_key] = result
        target.uns[key_added] = {'chr_pos': chromosome_starts}
        if calculate_gene_values:
            target.layers[layer_key] = gene_values
        elif layer_key in target.layers:
            del target.layers[layer_key]
    return _finish(data, a, wrapped, inplace, write)


def _groups(a, groupby, key_added, overwrite):
    if not isinstance(groupby, str) or groupby not in a.obs.columns:
        raise ValueError('groupby must name an existing obs column')
    if groupby == key_added:
        raise ValueError('key_added must differ from groupby')
    if key_added in a.obs.columns and not overwrite:
        raise ValueError(f'obs[{key_added!r}] exists; use overwrite=True or another key_added')
    column = a.obs[groupby]
    if column.isna().any():
        raise ValueError(f'obs[{groupby!r}] must not contain missing values')
    return pd.DataFrame({groupby: column.to_numpy(copy=True)}, index=a.obs_names.copy())


def _cnv_matrix(a, reduction):
    name = resolve_reduction(a, reduction)
    matrix = a.obsm[name]
    if isinstance(matrix, pd.DataFrame) or getattr(matrix, 'ndim', None) != 2:
        raise ValueError(f'obsm[{name!r}] must be a 2-D numeric array or sparse matrix')
    _finite(matrix, f'obsm[{name!r}]')
    return name, matrix


def _per_cell(groups, groupby, scores):
    """Broadcast per-group scores to cells; groups without a score get NaN."""
    return np.array([scores.get(g, np.nan) for g in groups[groupby]], dtype=np.float64)


def _score(data, groupby, key_added, overwrite, inplace, compute):
    key_added = _key(key_added, 'key_added')
    _bool(overwrite, 'overwrite')
    a, wrapped = _object(data, inplace)
    groups = _groups(a, groupby, key_added, overwrite)
    scores = compute(a, groups)
    values = _per_cell(groups, groupby, scores)

    def write(target):
        target.obs[key_added] = values
    return _finish(data, a, wrapped, inplace, write)


def _cnv_work(a, groups, reduction):
    name, matrix = _cnv_matrix(a, reduction)
    work = ad.AnnData(obs=groups.copy())
    work.obsm[f'X_{_WORK_REP}'] = matrix
    return work


@single_threaded
def score_cnv(data: Data, *, groupby=None, reduction='cnv', key_added='cnv_score', overwrite=False,
              inplace=False) -> Data:
    """Per-group CNV score: mean absolute CNV value of each group (infercnvpy ``cnv_score``).

    Every cell receives the score of its ``obs[groupby]`` group (e.g. CNV
    clusters or samples; no default grouping) in ``obs[key_added]`` (float64).
    ``reduction`` names the CNV matrix ``obsm['X_<reduction>']`` written by
    :func:`run_infercnv` (resolved like other scTidy reductions). Existing
    ``key_added`` columns require ``overwrite=True``. Returns the same type as
    the input (copy by default, the input when ``inplace=True``).

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` with a CNV matrix from ``run_infercnv``.
    groupby : default None
        ``obs`` column with groups (no missing values). ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    reduction : default 'cnv'
        Name of the CNV matrix ``obsm['X_<reduction>']``.
    key_added : default 'cnv_score'
        Lowercase snake_case output ``obs`` column; must differ from ``groupby``.
    overwrite : default False
        Bool; replace an existing ``key_added`` column.
    inplace : default False
        Bool; modify and return the input.

    Returns
    -------
    Object of the input type with ``obs[key_added]``.

    Examples
    --------
    >>> from sctidy.annotation.cnv import score_cnv
    >>> adata = score_cnv(adata, groupby='seurat_louvain_res_0_5')
    """
    from sctidy.core._idents import resolve_groupby
    groupby = resolve_groupby(data, groupby, caller='score_cnv')
    from sctidy._vendor import infercnvpy as backend

    def compute(a, groups):
        work = _cnv_work(a, groups, reduction)
        return backend.cnv_score(work, groupby, use_rep=_WORK_REP, key_added='cnv_score', inplace=False)
    return _score(data, groupby, key_added, overwrite, inplace, compute)


@single_threaded
def score_ithgex(data: Data, *, groupby=None, source=None, key_added='ithgex', overwrite=False, inplace=False) -> Data:
    """Expression heterogeneity ITHGEX per group (infercnvpy ``ithgex``; Wu et al. 2021).

    The interquartile range of all cell-cell Pearson correlations of the
    selected expression within each ``obs[groupby]`` group, written to every
    cell of the group in ``obs[key_added]`` (float64). ``source`` is 'X',
    'raw', 'layer:<key>' or ``None`` (the registered log1p source). Each
    group's expression is densified
    (cells x genes) and a cells x cells correlation matrix is formed, as
    upstream. Groups with fewer than two cells get NaN (upstream skips them).
    Existing ``key_added`` columns require ``overwrite=True``. Returns the
    same type as the input (copy by default, the input when ``inplace=True``).

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object``.
    groupby : default None
        ``obs`` column with groups (no missing values). ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    source : default None
        ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite real values. ``None`` picks the one
        source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
        (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose
        ``data`` layer reproduces LogNormalize); among several the object default
        (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
    key_added : default 'ithgex'
        Lowercase snake_case output ``obs`` column; must differ from ``groupby``.
    overwrite : default False
        Bool; replace an existing ``key_added`` column.
    inplace : default False
        Bool; modify and return the input.

    Returns
    -------
    Object of the input type with ``obs[key_added]`` (float64).

    Examples
    --------
    >>> from sctidy.annotation.cnv import score_ithgex
    >>> adata = score_ithgex(adata, groupby='sample', source='layer:lognorm')
    """
    from sctidy.core._idents import resolve_groupby
    groupby = resolve_groupby(data, groupby, caller='score_ithgex')
    from sctidy._vendor import infercnvpy as backend
    from sctidy.core._sources import LOG1P, resolve_source

    source = _source(resolve_source(data, source, LOG1P))

    def compute(a, groups):
        expression = get_expression(a, source=source, copy=False)
        _finite(expression.matrix, 'selected expression matrix')
        work = ad.AnnData(X=expression.matrix, obs=groups.copy(),
                          var=pd.DataFrame(index=expression.feature_ids.copy()))
        return backend.ithgex(work, groupby, use_raw=False, layer=None, inplace=False, key_added='ithgex')
    return _score(data, groupby, key_added, overwrite, inplace, compute)


@single_threaded
def score_ithcna(data: Data, *, groupby=None, reduction='cnv', key_added='ithcna', overwrite=False,
                 inplace=False) -> Data:
    """CNV heterogeneity ITHCNA per group (infercnvpy ``ithcna``; Wu et al. 2021).

    The interquartile range of all cell-cell Pearson correlations of the CNV
    profiles ``obsm['X_<reduction>']`` within each ``obs[groupby]`` group,
    written to every cell of the group in ``obs[key_added]`` (float64).
    Groups with fewer than two cells get NaN (upstream skips them). Existing
    ``key_added`` columns require ``overwrite=True``. Returns the same type as
    the input (copy by default, the input when ``inplace=True``).

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` with a CNV matrix from ``run_infercnv``.
    groupby : default None
        ``obs`` column with groups (no missing values). ``None`` uses the active identity
        (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``, ``find_clusters`` or
        ``run_samples_clustering``) and raises when none is recorded.
    reduction : default 'cnv'
        Name of the CNV matrix ``obsm['X_<reduction>']``.
    key_added : default 'ithcna'
        Lowercase snake_case output ``obs`` column; must differ from ``groupby``.
    overwrite : default False
        Bool; replace an existing ``key_added`` column.
    inplace : default False
        Bool; modify and return the input.

    Returns
    -------
    Object of the input type with ``obs[key_added]`` (float64).

    Examples
    --------
    >>> from sctidy.annotation.cnv import score_ithcna
    >>> adata = score_ithcna(adata, groupby='sample')
    """
    from sctidy.core._idents import resolve_groupby
    groupby = resolve_groupby(data, groupby, caller='score_ithcna')
    from sctidy._vendor import infercnvpy as backend

    def compute(a, groups):
        work = _cnv_work(a, groups, reduction)
        return backend.ithcna(work, groupby, use_rep=f'X_{_WORK_REP}', key_added='ithcna', inplace=False)
    return _score(data, groupby, key_added, overwrite, inplace, compute)
