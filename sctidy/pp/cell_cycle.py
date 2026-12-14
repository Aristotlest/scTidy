"""Seurat-compatible module scores and cell-cycle phase (AddModuleScore / CellCycleScoring).

Mirrors Seurat 5.x ``AddModuleScore`` and ``CellCycleScoring`` on an explicitly
selected expression source (the R functions read the log-normalized ``data``
layer). Control-gene selection reproduces R's ``set.seed(seed)`` stream exactly
through a port of R's default RNG kinds (Mersenne-Twister, Inversion,
Rejection), so the same seed draws the same control genes as Seurat.

Faithful details: features are intersected with the source (order kept,
duplicates dropped, a warning for missing ones); the pool is ranked by mean
expression with a stable order, perturbed by ``rnorm/1e30`` and cut into
``n_bins`` quantile bins (``ggplot2::cut_number``, type-7 quantiles, ``[a, b)``
intervals with a closed last bin); each module gene draws ``n_ctrl`` controls
without replacement from its own bin; controls are de-duplicated per module;
score = mean(module genes) - mean(controls). ``split_column`` reproduces Seurat
v5 split layers: each split is scored separately in first-appearance order and
the RNG stream continues across splits (one ``set.seed`` call).

Phase follows CellCycleScoring: both scores < 0 -> ``G1``; a tie at the maximum
-> ``Undecided``; otherwise the larger of ``S`` / ``G2M``.

Not replicated: Seurat's ``search``/HGNC synonym lookup and the case-insensitive
``CaseMatch`` fallback (missing modules raise instead). Gene identifiers are
matched against the source feature IDs as given.
"""
from collections.abc import Mapping
import numbers
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core.single_cell import _detach_target_metadata, _shared_copy, get_expression
from sctidy._utils.tidy_table import _copy_metadata, _library_rows, _rows_by_code
from sctidy.core._species import DEFAULT_SPECIES, check_species, resolve_species
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy._r.stats import r_quantile7
from sctidy._r.random import _RRandom
from sctidy._utils.typing import Data
from sctidy.core._adata_utils import _object
from sctidy._utils.checks import _integral_at_least as _int

__all__ = ['add_module_score', 'score_cell_cycle',
           'CC_GENES_2019']

# Seurat::cc.genes.updated.2019 (Seurat 5.4.0, MIT licence; Tirosh et al. 2016
# lists with 2019 HGNC symbol updates).
CC_GENES_2019 = {
    's_genes': (
        'MCM5', 'PCNA', 'TYMS', 'FEN1', 'MCM7', 'MCM4', 'RRM1', 'UNG', 'GINS2', 'MCM6',
        'CDCA7', 'DTL', 'PRIM1', 'UHRF1', 'CENPU', 'HELLS', 'RFC2', 'POLR1B', 'NASP',
        'RAD51AP1', 'GMNN', 'WDR76', 'SLBP', 'CCNE2', 'UBR7', 'POLD3', 'MSH2', 'ATAD2',
        'RAD51', 'RRM2', 'CDC45', 'CDC6', 'EXO1', 'TIPIN', 'DSCC1', 'BLM', 'CASP8AP2',
        'USP1', 'CLSPN', 'POLA1', 'CHAF1B', 'MRPL36', 'E2F8'),
    'g2m_genes': (
        'HMGB2', 'CDK1', 'NUSAP1', 'UBE2C', 'BIRC5', 'TPX2', 'TOP2A', 'NDC80', 'CKS2',
        'NUF2', 'CKS1B', 'MKI67', 'TMPO', 'CENPF', 'TACC3', 'PIMREG', 'SMC4', 'CCNB2',
        'CKAP2L', 'CKAP2', 'AURKB', 'BUB1', 'KIF11', 'ANP32E', 'TUBB4B', 'GTSE1', 'KIF20B',
        'HJURP', 'CDCA3', 'JPT1', 'CDC20', 'TTK', 'CDC25C', 'KIF2C', 'RANGAP1', 'NCAPD2',
        'DLGAP5', 'CDCA2', 'CDCA8', 'ECT2', 'KIF23', 'HMMR', 'AURKA', 'PSRC1', 'ANLN',
        'LBR', 'CKAP5', 'CENPE', 'CTCF', 'NEK2', 'G2E3', 'GAS2L3', 'CBX5', 'CENPA'),
}

_RECORD = 'module_score'


# --------------------------------------------------------------------------
# R RNG port: RNGkind("Mersenne-Twister", "Inversion", "Rejection")
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _r_probs(n_bins):
    # seq(0, 1, length.out = n_bins + 1) == c(0, seq_len(n-1) * (1/n), 1)
    return np.r_[0.0, np.arange(1, n_bins) * (1.0 / n_bins), 1.0]


def _cut_number(values, n_bins):
    """ggplot2::cut_number(x, n, labels=FALSE, right=FALSE) -> 1-based bins."""
    breaks = r_quantile7(values, _r_probs(n_bins))
    if np.unique(breaks).size != breaks.size:
        raise ValueError(f'insufficient distinct mean-expression values to produce {n_bins} bins')
    codes = np.searchsorted(breaks, values, side='right')
    return np.minimum(codes, n_bins)               # closed final interval


def _column_means(matrix, columns):
    block = matrix[:, columns]
    if sparse.issparse(block):
        return np.asarray(block.mean(axis=1), dtype=np.float64).ravel()
    return np.asarray(block, dtype=np.float64).mean(axis=1)


def _seed(seed):
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, numbers.Integral):
        raise ValueError('seed must be an integer (R set.seed semantics)')
    if not -2**31 < int(seed) < 2**31:
        raise ValueError('seed must fit a 32-bit signed R integer')
    return int(seed)


def _modules(features):
    if not isinstance(features, Mapping) or not features:
        raise ValueError('features must be a nonempty mapping of output column -> gene sequence')
    parsed = {}
    for name, genes in features.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError('module names must be nonempty strings')
        if isinstance(genes, str) or not hasattr(genes, '__iter__'):
            raise ValueError(f'module {name!r} must be a sequence of gene identifiers')
        genes = list(genes)
        if not genes or not all(isinstance(g, str) for g in genes):
            raise ValueError(f'module {name!r} must contain string gene identifiers')
        parsed[name] = genes
    return parsed


def _splits(adata, split_column):
    if split_column is None:
        return [(None, np.arange(adata.n_obs))]
    if not isinstance(split_column, str) or split_column not in adata.obs:
        raise ValueError('split_column must be None or an existing obs column')
    labels = adata.obs[split_column]
    if labels.isna().any():
        raise ValueError('split_column contains missing values')
    values = labels.astype(str).to_numpy()
    return list(_library_rows(values).items())


def _gene_means(matrix, columns):
    """Matrix::rowMeans on a dgCMatrix: plain-double sums accumulated in cell order.

    Pairwise/numpy summation changes the last bit of the means, which reorders
    exactly tied genes and therefore moves bin boundaries; sparse and dense
    sources must give identical bins, so both use this sequential accumulation.
    """
    sums = np.zeros(columns.size, dtype=np.float64)
    if sparse.issparse(matrix):
        block = sparse.csr_matrix(matrix[:, columns])
        block.sort_indices()
        for row in range(block.shape[0]):
            lo, hi = block.indptr[row], block.indptr[row + 1]
            sums[block.indices[lo:hi]] += block.data[lo:hi]
    else:
        block = np.asarray(matrix[:, columns], dtype=np.float64)
        for row in range(block.shape[0]):
            sums += block[row]
    return sums / matrix.shape[0]


def _score_block(matrix, feature_ids, modules, pool_idx, n_bins, n_ctrl, rng):
    """One Seurat AddModuleScore.Assay call on a cells x genes block."""
    means = _gene_means(matrix, pool_idx)
    order = np.argsort(means, kind='stable')
    sorted_pool = pool_idx[order]
    noise = np.array([rng.norm_rand() for _ in range(sorted_pool.size)]) / 1e30
    bins = _cut_number(means[order] + noise, n_bins)
    by_bin = _rows_by_code(bins - 1, n_bins)
    position = {int(col): k for k, col in enumerate(sorted_pool)}
    scores, controls = {}, {}
    for name, genes in modules.items():
        cols = [feature_ids[g] for g in genes]
        drawn = []
        for g, col in zip(genes, cols):
            if col not in position:
                raise ValueError(f'module gene {g!r} is not in the control pool')
            members = by_bin[bins[position[col]] - 1]
            if members.size < 2:
                # R sample() on a length-1 vector samples 1:value instead; not reproduced.
                raise ValueError(f'expression bin of {g!r} has fewer than two genes')
            if n_ctrl > members.size:
                raise ValueError(f'n_ctrl={n_ctrl} exceeds the {members.size} genes in the '
                                 f'expression bin of {g!r}; lower n_ctrl or n_bins')
            picks = rng.sample_int(members.size, n_ctrl)
            drawn.extend(int(sorted_pool[members[p]]) for p in picks)
        ctrl_cols = list(dict.fromkeys(drawn))
        scores[name] = _column_means(matrix, cols) - _column_means(matrix, ctrl_cols)
        controls[name] = ctrl_cols
    return scores, controls


def _module_scores(adata, *, source, modules, pool, n_bins, n_ctrl, seed, split_column):
    expression = get_expression(adata, source=source, copy=False)
    feature_names = pd.Index(expression.feature_ids).astype(str)
    if feature_names.has_duplicates:
        raise ValueError('source feature IDs must be unique')
    feature_ids = {g: i for i, g in enumerate(feature_names)}
    used = {}
    for name, genes in modules.items():
        present = list(dict.fromkeys(g for g in genes if g in feature_ids))
        missing = [g for g in dict.fromkeys(genes) if g not in feature_ids]
        if missing:
            warnings.warn(f'module {name!r}: {len(missing)} feature(s) absent from the '
                          f'source and ignored: {", ".join(missing[:10])}'
                          + (' ...' if len(missing) > 10 else ''), UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        if not present:
            raise ValueError(f'module {name!r} has no features present in the source')
        used[name] = present
    if pool is None:
        pool_idx = np.arange(len(feature_names))
    else:
        if isinstance(pool, str):
            raise ValueError('pool must be a sequence of feature IDs')
        pool_list = list(dict.fromkeys(pool))
        absent = [g for g in pool_list if g not in feature_ids]
        if absent:
            raise ValueError(f'pool contains feature IDs absent from the source: {absent[:5]}')
        pool_idx = np.array([feature_ids[g] for g in pool_list], dtype=np.int64)
    if pool_idx.size < n_bins:
        raise ValueError('pool must contain at least n_bins features')
    matrix = expression.matrix
    from sctidy.core._adata_utils import _selected_csr_columns, _selected_csr_dense
    columns = _selected_csr_columns(matrix)
    if columns is not None:
        # scale_data(mask_var=...) CSR layer: score its exact dense equivalent,
        # as for the former dense scaled layer (sparse means round differently).
        matrix = _selected_csr_dense(matrix, columns, None)
    if sparse.issparse(matrix):
        # The indexed additions in _gene_means need unique columns per row.
        # Promote before coalescing and keep the source buffers untouched.
        if not matrix.has_canonical_format:
            matrix = matrix.astype(np.float64, copy=True)
            matrix.sum_duplicates()
        matrix = sparse.csr_matrix(matrix, dtype=np.float64)
        finite = matrix.data
    else:
        matrix = np.asarray(matrix, dtype=np.float64)
        finite = matrix
    if not np.isfinite(finite).all():
        raise ValueError('module scoring source must be finite real numeric')
    rng = _RRandom(seed)                           # one set.seed, as AddModuleScore.Seurat
    result = pd.DataFrame(index=adata.obs_names.copy(), columns=list(used), dtype=np.float64)
    record_controls = {}
    for label, rows in _splits(adata, split_column):
        if rows.size == 0:
            continue
        block = matrix[rows]
        scores, controls = _score_block(block, feature_ids, used, pool_idx, n_bins, n_ctrl, rng)
        for name in used:
            result.iloc[rows, result.columns.get_loc(name)] = scores[name]
            key = name if label is None else f'{label}/{name}'
            record_controls[key] = np.asarray(feature_names[controls[name]], dtype=str)
    return result, used, record_controls


def _audit(adata, operation, config, controls):
    uns = dict(adata.uns)
    root = uns.get('sctidy', {})
    if not isinstance(root, dict):
        raise ValueError("uns['sctidy'] must be a dict")
    root = dict(root)
    records = dict(root.get(_RECORD, {}))
    records[operation] = dict(config, control_features=dict(controls))
    root[_RECORD] = records
    uns['sctidy'] = root
    return uns


def _write(data, adata, wrapped, inplace, frame, operation, config, controls):
    from sctidy.core.tidy_object import sctidy_object
    uns = _audit(adata, operation, config, controls)
    target = adata if inplace else _shared_copy(adata)  # matrices shared read-only
    if not inplace:
        _detach_target_metadata(target)
        target.obs = _copy_metadata(adata.obs)
    for column in frame.columns:
        target.obs[column] = frame[column].to_numpy(copy=True)
    target.uns = uns
    if wrapped:
        return data if inplace else sctidy_object(target, validate=False)
    return target


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
@single_threaded
def add_module_score(data: Data, *, source=None, features, pool=None, n_bins=24, n_ctrl=100, random_seed=1,
                     split_column=None, overwrite=False, inplace=False) -> Data:
    """Seurat ``AddModuleScore`` on an explicit expression source.

    Parameters
    ----------
    data : AnnData or sctidy_object
        Cells x features.
    source : str
        ``'X'``, ``'raw'`` or ``'layer:<key>'``; use the log-normalized source
        (Seurat ``slot='data'``).
    features : mapping
        Output obs column -> gene identifiers. Seurat names columns
        ``<name>1..k``; here the mapping keys are the column names.
    pool : sequence, optional
        Control-gene pool; default all source features (Seurat default).
    n_bins, n_ctrl : int
        Seurat ``nbin`` (24) and ``ctrl`` (100).
    random_seed : int
        R ``set.seed`` value; the same random_seed reproduces Seurat's control genes.
    split_column : str, optional
        Score each split separately, mirroring Seurat v5 split ``data.*`` layers.
    overwrite, inplace : bool
        Explicit collision and mutation opt-ins.

    Returns
    -------
    AnnData or sctidy_object with score columns in ``obs``; the drawn control
    features are recorded in ``uns['sctidy']['module_score']['add_module_score']``.

    Examples
    --------
    >>> from sctidy.pp.cell_cycle import add_module_score
    >>> adata = add_module_score(adata, source='layer:lognorm', features={'t_cell_score': ['CD3E', 'CD3D', 'CD2', 'CD247']})
    """
    if type(overwrite) is not bool:
        raise TypeError('overwrite must be Python bool')
    modules = _modules(features)
    n_bins = _int(n_bins, 'n_bins', 2)
    n_ctrl = _int(n_ctrl, 'n_ctrl', 1)
    random_seed = _seed(random_seed)
    adata, wrapped = _object(data, inplace)
    from sctidy.core._sources import LOG1P, resolve_source
    source = resolve_source(adata, source, LOG1P)
    if not overwrite and any(name in adata.obs for name in modules):
        raise ValueError('module score column exists; use overwrite=True')
    frame, used, controls = _module_scores(adata, source=source, modules=modules, pool=pool,
                                           n_bins=n_bins, n_ctrl=n_ctrl, seed=random_seed,
                                           split_column=split_column)
    config = dict(source=source, n_bins=n_bins, n_ctrl=n_ctrl, seed=random_seed,
                  split_column=split_column, pool='all' if pool is None else 'explicit',
                  features_used={k: np.asarray(v, dtype=str) for k, v in used.items()},
                  rng='R Mersenne-Twister/Inversion/Rejection', reference='Seurat AddModuleScore')
    return _write(data, adata, wrapped, inplace, frame, 'add_module_score', config, controls)


@single_threaded
def score_cell_cycle(data: Data, *, source=None, species=DEFAULT_SPECIES, s_genes=None, g2m_genes=None,
                     n_ctrl=None, n_bins=24, random_seed=1, split_column=None, overwrite=False,
                     inplace=False) -> Data:
    """Seurat ``CellCycleScoring``: ``S_Score``, ``G2M_Score`` and ``Phase`` obs columns.

    ``s_genes``/``g2m_genes`` default to ``CC_GENES_2019`` (Seurat
    ``cc.genes.updated.2019``, human symbols), which requires ``species='human'``
    (the default); for ``species='mouse'`` pass both lists explicitly (e.g. mouse
    orthologs from ``convert_gene_ids(..., target_species='mouse')``). When
    species is omitted and the default lists are used, mouse-like feature names
    emit a UserWarning. ``n_ctrl=None`` uses Seurat's
    ``min(length(s.features), length(g2m.features))`` over the lists as passed.
    Other parameters are as in :func:`add_module_score`.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object``. The return type matches the input.
    source : default None
        ``'X'``, ``'raw'`` or ``'layer:<key>'`` (log-normalised data, as Seurat ``slot='data'``).
        ``None`` picks the one source registered as natural-log1p normalized in
        ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
        ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize); among
        several the object default (``set_default_source``) chooses, otherwise it raises, as it
        does when there is none.
    species : default DEFAULT_SPECIES
        ``'human'`` or ``'mouse'``. The default gene lists are human symbols and require
        ``'human'``; for mouse pass both gene lists. When omitted with the default lists,
        mouse-like feature names emit a warning.
    s_genes : default None
        S-phase gene IDs; ``None`` uses ``CC_GENES_2019['s_genes']`` (Seurat
        ``cc.genes.updated.2019``).
    g2m_genes : default None
        G2/M-phase gene IDs; ``None`` uses ``CC_GENES_2019['g2m_genes']``.
    n_ctrl : default None
        Integer >= 1 control genes per module gene; ``None`` uses ``min(len(s_genes),
        len(g2m_genes))`` as in Seurat.
    n_bins : default 24
        Integer >= 2: number of mean-expression bins.
    random_seed : default 1
        R ``set.seed`` value (signed 32-bit integer).
    split_column : default None
        Optional obs column for per-group scoring (Seurat v5 split layers).
    overwrite : default False
        Python bool. Must be ``True`` if ``S_Score``, ``G2M_Score`` or ``Phase`` exists.
    inplace : default False
        Python bool. ``True`` writes into the input and returns it.

    Returns
    -------
    Same type as ``data`` with ``S_Score``, ``G2M_Score`` and ``Phase`` in ``obs``.

    Examples
    --------
    >>> from sctidy.pp.cell_cycle import score_cell_cycle
    >>> adata = score_cell_cycle(adata, source='layer:lognorm', species='human')
    """
    if type(overwrite) is not bool:
        raise TypeError('overwrite must be Python bool')
    default_lists = s_genes is None or g2m_genes is None
    if default_lists:
        features = getattr(getattr(data, 'adata', data), 'var_names', None)
        species = resolve_species(species, features, caller='score_cell_cycle')
        if species != 'human':
            raise ValueError("the default cell-cycle genes (CC_GENES_2019) are human symbols; for "
                             "species='mouse' pass both s_genes and g2m_genes (e.g. mouse orthologs "
                             "from convert_gene_ids(..., species='human', target_species='mouse'))")
    else:
        species = check_species(species)
    s_genes = list(CC_GENES_2019['s_genes'] if s_genes is None else s_genes)
    g2m_genes = list(CC_GENES_2019['g2m_genes'] if g2m_genes is None else g2m_genes)
    modules = _modules({'S_Score': s_genes, 'G2M_Score': g2m_genes})
    if n_ctrl is None:
        n_ctrl = min(len(s_genes), len(g2m_genes))
    n_ctrl = _int(n_ctrl, 'n_ctrl', 1)
    n_bins = _int(n_bins, 'n_bins', 2)
    random_seed = _seed(random_seed)
    adata, wrapped = _object(data, inplace)
    from sctidy.core._sources import LOG1P, resolve_source
    source = resolve_source(adata, source, LOG1P)
    outputs = ('S_Score', 'G2M_Score', 'Phase')
    if not overwrite and any(name in adata.obs for name in outputs):
        raise ValueError('cell-cycle columns exist; use overwrite=True')
    frame, used, controls = _module_scores(adata, source=source, modules=modules, pool=None,
                                           n_bins=n_bins, n_ctrl=n_ctrl, seed=random_seed,
                                           split_column=split_column)
    s = frame['S_Score'].to_numpy(dtype=np.float64)
    g = frame['G2M_Score'].to_numpy(dtype=np.float64)
    phase = np.where(s > g, 'S', np.where(g > s, 'G2M', 'Undecided')).astype(object)
    phase[(s < 0) & (g < 0)] = 'G1'
    frame['Phase'] = phase
    config = dict(source=source, n_bins=n_bins, n_ctrl=n_ctrl, seed=random_seed,
                  split_column=split_column, pool='all', species=species,
                  features_used={k: np.asarray(v, dtype=str) for k, v in used.items()},
                  rng='R Mersenne-Twister/Inversion/Rejection', reference='Seurat CellCycleScoring')
    return _write(data, adata, wrapped, inplace, frame, 'score_cell_cycle', config, controls)
