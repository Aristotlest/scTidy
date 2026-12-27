"""Maturity index and developmental age of query samples from gene signatures and/or an
aged reference (``estimate_maturity``); no file output and no plotting.

Units are pseudobulk sums (sample x cell type in the query, donor x cell type in the
reference; ``level='sample'`` sums all cells per sample/donor, ``level='both'`` fits both,
and the whole-sample age reflects cell composition as well as the maturity of each cell type,
so it must be read beside the cell-type ages; ``sample_level`` is a fitted clock, not an
average of cell-type ages). Signatures give a relative index (UCell ranks against expression-matched
random gene sets). With a reference, an elastic-net age clock per cell type maps
reference-standardised log1p(CPM) to age; intervals come from leave-one-dataset-out
errors on the reference.
"""
import re
import warnings
from collections.abc import Iterable, Mapping
from numbers import Integral, Real

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import GroupKFold

from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core import _registry
from sctidy.core._api_utils import is_name_sequence
from sctidy.core._boundary import sctidy_io
from sctidy.core._threads import single_threaded

__all__ = ['estimate_maturity', 'sample_clock_sensitivity', 'MATURITY_STRESS_GENES']

_ENSEMBL_VERSION = re.compile(r'^(ENS[A-Z]*G\d{11})\.\d+$')
_WEEK_DAY = re.compile(r'^\s*(\d+(?:\.\d+)?)\s*\+\s*(\d+(?:\.\d+)?)\s*$')
_RIBOSOMAL = re.compile(r'^(RPL\d|RPS\d|RPLP\d|RPSA$|MRPL\d|MRPS\d)')
_MITO = re.compile(r'^MT-')
_N_BINS = 24             # expression bins of the matched random gene sets (Seurat AddModuleScore)
_MAX_RANK = 1500         # UCell maximum rank
_MIN_LOG_CPM = np.log1p(10.0)   # clock candidate genes: mean CPM >= 10 in the reference units
_MIN_BATCH_UNITS = 4     # donors (with >= 3 distinct ages) a dataset needs for reference_rho
_MIN_FOLDS = 3           # datasets needed to group folds by dataset; otherwise by donor
_MAX_CV_FOLDS = 5        # inner cross-validation folds choosing the elastic-net penalty
_L1_RATIO = 0.5          # elastic-net mixing (0 ridge, 1 lasso)
_N_ALPHAS = 30           # penalties tried by the inner cross-validation
_MAX_ITER = 5000
_LEVEL = 0.9             # interval coverage (conformal quantile of held-out absolute errors)
_MIN_INTERVAL_ERRORS = 9  # fewer held-out errors for a cell type -> pool errors over cell types
_MIN_GAIN = 0.1  # held-out MAE must beat the mean-age baseline by this fraction, else warn

#: Immediate-early and heat-shock genes excluded from derived age genes with
#: ``exclude_genes='default'`` (dissociation/stress response, not development).
MATURITY_STRESS_GENES = (
    'FOS', 'FOSB', 'JUN', 'JUNB', 'JUND', 'EGR1', 'EGR2', 'EGR3', 'ATF3', 'IER2', 'IER3', 'IER5',
    'NR4A1', 'NR4A2', 'NR4A3', 'DUSP1', 'ZFP36', 'KLF2', 'KLF4', 'KLF6', 'CEBPB', 'CEBPD',
    'PPP1R15A', 'SOCS3', 'HSPA1A', 'HSPA1B', 'HSPA6', 'HSPA8', 'HSPB1', 'HSPH1', 'HSP90AA1',
    'HSP90AB1', 'DNAJA1', 'DNAJB1', 'BAG3')

_LEVELS = ('cell_type', 'sample', 'both')
_REFERENCE_ARGS = ('reference_source', 'reference_age_column', 'reference_donor_column',
                   'reference_batch_column', 'reference_cell_type_column', 'cell_type_map')


def _warn(message):
    warnings.warn(message, UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)


# --------------------------------------------------------------------------- validation

def _int(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _fraction(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or not 0 <= value <= 1):
        raise ValueError(f'{name} must be a number in [0, 1]')
    return float(value)


def _flag(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be True or False')
    return bool(value)


def _obs_column(adata, column, name, *, required=False):
    if column is None:
        if required:
            raise ValueError(f'{name} is required')
        return None
    if not isinstance(column, str) or column not in adata.obs:
        raise ValueError(f'{name} {column!r} is not an obs column')
    return column


def _strip_gene_versions(ids):
    """Gene IDs with Ensembl version suffixes removed (``ENSG00000141510.18`` -> ``ENSG00000141510``)."""
    return np.array([_ENSEMBL_VERSION.sub(r'\1', str(g)) for g in ids], dtype=object)


def _labels(series, name, *, allow_missing):
    values = series.astype(object)
    missing = values.isna().to_numpy()
    if missing.any() and not allow_missing:
        raise ValueError(f'{name} has missing values')
    labels = np.array([None if m else str(v) for v, m in zip(values, missing)], dtype=object)
    return labels


def _parse_ages(series, unit, column):
    """Numeric ages; strings ``'w+d'`` (weeks + days) are converted to ``unit`` ('days' or 'weeks')."""
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f'{column} must hold numeric ages or week+day strings')
    if pd.api.types.is_numeric_dtype(series.dtype):
        ages = series.to_numpy(dtype=float)
    else:
        ages = np.empty(len(series), dtype=float)
        for i, value in enumerate(series.astype(object)):
            if value is None or (isinstance(value, float) and np.isnan(value)):
                ages[i] = np.nan
                continue
            text = str(value)
            match = _WEEK_DAY.match(text)
            if match:
                if unit not in ('days', 'weeks'):
                    raise ValueError("week+day ages ('12+3') need age_unit='days' or 'weeks'")
                weeks, days = float(match.group(1)), float(match.group(2))
                ages[i] = weeks * 7 + days if unit == 'days' else weeks + days / 7
                continue
            try:
                ages[i] = float(text)
            except ValueError:
                raise ValueError(f'{column}: cannot read age {text!r}; use numbers or '
                                 "week+day strings such as '12+3'") from None
    if not np.isfinite(ages[~np.isnan(ages)]).all():
        raise ValueError(f'{column} has infinite ages')
    return ages


# --------------------------------------------------------------------------- signatures

def _stage_order(stages):
    """Stage labels and numeric stage values: numeric labels by value, others in given order."""
    numeric = all(isinstance(s, Real) and not isinstance(s, (bool, np.bool_)) for s in stages)
    if numeric:
        order = sorted(stages, key=float)
        return [_stage_name(s) for s in order], [float(s) for s in order]
    return [str(s) for s in stages], [float(i) for i in range(len(stages))]


def _stage_name(value):
    value = float(value)
    return str(int(value)) if value.is_integer() else str(value)


def _gene_list(genes, where):
    if not is_name_sequence(genes):
        raise ValueError(f'signatures: {where} must be a list of gene IDs')
    rows = []
    for gene in genes:
        if not isinstance(gene, str) or not gene.strip():
            raise ValueError(f'signatures: {where} contains a non-string or empty gene ID')
        gene = gene.strip()
        sign = '+'
        if len(gene) > 1 and gene[-1] in '+-':
            gene, sign = gene[:-1], gene[-1]
        rows.append((gene, sign))
    if not rows:
        raise ValueError(f'signatures: {where} is empty')
    return rows


def _signature_table(signatures):
    """Normalise ``signatures`` to a table: cell_type (None = all), stage, stage_value, sign, gene."""
    if isinstance(signatures, pd.DataFrame):
        frame = signatures
        if not {'gene', 'stage'} <= set(frame.columns):
            raise ValueError("signatures table needs columns 'gene' and 'stage' "
                             "(optional 'sign' and 'cell_type')")
        genes = frame['gene']
        if genes.isna().any() or any(not isinstance(g, str) or not g.strip() for g in genes):
            raise ValueError("signatures: 'gene' must hold non-empty strings")
        if frame['stage'].isna().any():
            raise ValueError("signatures: 'stage' has missing values")
        signs = frame['sign'].astype(object) if 'sign' in frame else pd.Series('+', index=frame.index)
        if not signs.isin(['+', '-']).all():
            raise ValueError("signatures: 'sign' must be '+' or '-'")
        types = (frame['cell_type'].astype(object).where(frame['cell_type'].notna(), None)
                 if 'cell_type' in frame else pd.Series([None] * len(frame), index=frame.index))
        stage_values = list(pd.unique(frame['stage']))
        if pd.api.types.is_numeric_dtype(frame['stage'].dtype) and not pd.api.types.is_bool_dtype(frame['stage'].dtype):
            stage_values = [float(s) for s in stage_values]
            key = _stage_name
        else:
            key = str
        names, values = _stage_order(stage_values)
        stage_value = dict(zip(names, values))
        if 'stage_value' in frame:      # e.g. an earlier result: keep its stage order
            given = pd.to_numeric(frame['stage_value'], errors='coerce')
            per_stage = given.groupby(frame['stage'].map(key)).agg(['nunique', 'first'])
            if given.isna().any() or (per_stage['nunique'] != 1).any():
                raise ValueError("signatures: 'stage_value' must be one number per stage")
            stage_value = per_stage['first'].astype(float).to_dict()
        table = pd.DataFrame({'cell_type': [None if t is None else str(t) for t in types],
                              'stage': [key(s) for s in frame['stage']],
                              'sign': signs.to_numpy(), 'gene': genes.str.strip().to_numpy()})
        table['stage_value'] = table['stage'].map(stage_value)
    elif isinstance(signatures, Mapping):
        if not signatures:
            raise ValueError('signatures is empty')
        nested = [isinstance(v, Mapping) for v in signatures.values()]
        if any(nested) and not all(nested):
            raise ValueError('signatures: either all values are gene lists or all are '
                             '{stage: genes} mappings per cell type')
        blocks = signatures.items() if all(nested) else [(None, signatures)]
        rows = []
        stages = []
        for cell_type, block in blocks:
            if not block:
                raise ValueError(f'signatures: no stages for cell type {cell_type!r}')
            for stage in block:
                if stage not in stages:
                    stages.append(stage)
        names, values = _stage_order(stages)
        name_of = {s: (_stage_name(s) if isinstance(s, Real) and not isinstance(s, bool) else str(s))
                   for s in stages}
        stage_value = dict(zip(names, values))
        for cell_type, block in blocks:
            for stage, genes in block.items():
                where = f'stage {stage!r}' + ('' if cell_type is None else f' of {cell_type!r}')
                for gene, sign in _gene_list(genes, where):
                    rows.append((None if cell_type is None else str(cell_type), name_of[stage],
                                 stage_value[name_of[stage]], sign, gene))
        table = pd.DataFrame(rows, columns=['cell_type', 'stage', 'stage_value', 'sign', 'gene'])
    else:
        raise ValueError('signatures must be a {stage: genes} mapping, a {cell_type: {stage: genes}} '
                         "mapping or a table with columns 'gene' and 'stage'")
    table['gene'] = _strip_gene_versions(table['gene'])
    table = table.drop_duplicates(['cell_type', 'stage', 'sign', 'gene']).reset_index(drop=True)
    clash = table.groupby(['cell_type', 'gene'], dropna=False)['stage'].nunique()
    if (clash > 1).any():
        raise ValueError('signatures: a gene is listed in more than one stage of the same cell type: '
                         f'{clash[clash > 1].index[0][1]!r}')
    return table


def _signature_for(table, cell_type):
    """Rows for one cell type: its own rows if any, else the rows for all cell types."""
    own = table[table['cell_type'] == cell_type]
    if len(own):
        return own
    return table[table['cell_type'].isna()]


# --------------------------------------------------------------------------- units

def _is_pseudobulk_reference(reference):
    """True when ``reference`` carries a standard pseudobulk reference record
    (``build_maturity_reference`` or ``read_reference``/``write_reference``)."""
    from sctidy.core._reference import is_standard_reference
    return is_standard_reference(reference)


def _unit_counts(adata, source, sample_labels, type_labels, min_cells, unit_cells=None):
    """Pseudobulk counts per (sample, cell type) with >= min_cells cells.

    ``unit_cells`` gives per-row cell counts (e.g. ``obs['n_cells']`` of a pseudobulk
    reference) instead of counting rows.
    """
    from sctidy.core._adata_utils import _counts
    weights = None
    if unit_cells is not None:
        weights = np.asarray(unit_cells)
        if weights.ndim != 1 or len(weights) != adata.n_obs:
            raise ValueError('unit_cells must be a 1-D array with one value per obs row')
        if weights.dtype == bool or not np.issubdtype(weights.dtype, np.number):
            raise ValueError('unit_cells must be non-negative integers')
        if (not np.isfinite(weights).all() or (weights < 0).any()
                or (weights != np.floor(weights)).any()):
            raise ValueError('unit_cells must be non-negative integers')
        if weights.size and weights.max() > np.iinfo(np.int64).max:
            raise ValueError('unit_cells must be representable in int64')
        weights = weights.astype(np.int64)
    counts, var = _counts(adata, source, copy=False)
    genes = _strip_gene_versions(var.index)
    if pd.Index(genes).has_duplicates:
        # Ensembl IDs that differ only by version: sum their counts.
        order = pd.unique(genes)
        position = pd.Index(order).get_indexer(genes)
        merge = sparse.csr_matrix((np.ones(len(genes), dtype=np.int64),
                                   (np.arange(len(genes)), position)), shape=(len(genes), len(order)))
        counts = (counts @ merge).tocsr()
        genes = np.asarray(order, dtype=object)
    keep = np.array([t is not None for t in type_labels])
    frame = pd.DataFrame({'sample': sample_labels[keep], 'cell_type': type_labels[keep]})
    codes = frame.groupby(['sample', 'cell_type'], sort=False).ngroup().to_numpy()
    units = frame.drop_duplicates().reset_index(drop=True)
    if weights is None:
        n_cells = np.bincount(codes, minlength=len(units)).astype(np.int64)
    else:
        n_cells = np.zeros(len(units), dtype=np.int64)
        np.add.at(n_cells, codes, weights[keep])
    units['n_cells'] = n_cells
    included = n_cells >= min_cells
    cell_rows = np.flatnonzero(keep)
    unit_index = np.full(len(units), -1)
    unit_index[included] = np.arange(included.sum())
    rows = unit_index[codes]
    use = rows >= 0
    indicator = sparse.csr_matrix((np.ones(use.sum(), dtype=np.int64), (rows[use], cell_rows[use])),
                                  shape=(int(included.sum()), adata.n_obs))
    summed = (indicator @ counts).tocsr()
    dropped = units.loc[~included]
    units = units.loc[included].reset_index(drop=True)
    units['total_counts'] = np.asarray(summed.sum(axis=1)).ravel().astype(np.int64)
    # cell -> unit row (or -1), for writing per-cell columns later
    cell_unit = np.full(adata.n_obs, -1)
    cell_unit[cell_rows] = rows
    return units, summed, genes, dropped, cell_unit


def _log_cpm(counts):
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(float)
    dense = counts.toarray().astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        scaled = dense / np.where(totals > 0, totals, 1.0)[:, None] * 1e6
    return np.log1p(scaled)


# --------------------------------------------------------------------------- statistics

def _rank_columns(matrix):
    return rankdata(matrix, axis=0)


def _spearman_with(ages, matrix):
    """Spearman rho of each column of ``matrix`` with ``ages`` (NaN for constant columns)."""
    ra = rankdata(ages)
    rm = _rank_columns(matrix)
    ra = ra - ra.mean()
    rm = rm - rm.mean(axis=0)
    denominator = np.sqrt((ra ** 2).sum() * (rm ** 2).sum(axis=0))
    with np.errstate(divide='ignore', invalid='ignore'):
        rho = (ra @ rm) / denominator
    rho[denominator == 0] = np.nan
    return rho


def _combine_rho(blocks, ages, batches, n_genes_total):
    """Per-dataset Spearman rho vs age combined by Fisher z with weights n - 3.

    If no dataset meets both the donor count and distinct age requirements, return
    ``(None, 0, None)``. Otherwise return combined rho, the number of eligible
    datasets and per-gene sign agreement with the combined rho. Each gene uses
    only eligible datasets with finite rho. If none have finite rho for that gene,
    its combined rho and agreement are NaN. Agreement counts only finite, nonzero
    correlations.
    """
    z_sum = np.zeros(n_genes_total)
    w_sum = np.zeros(n_genes_total)
    signs = []
    n_batches = 0
    for batch in pd.unique(batches):
        rows = batches == batch
        if rows.sum() < _MIN_BATCH_UNITS or len(np.unique(ages[rows])) < 3:
            continue
        rho = _spearman_with(ages[rows], blocks[rows])
        weight = rows.sum() - 3.0
        finite = np.isfinite(rho)
        z = np.arctanh(np.clip(rho[finite], -0.999, 0.999))
        z_sum[finite] += weight * z
        w_sum[finite] += weight
        signs.append(np.where(finite, np.sign(rho), 0))
        n_batches += 1
    if not n_batches:
        return None, 0, None
    combined = np.full(n_genes_total, np.nan)
    valid = w_sum > 0
    combined[valid] = np.tanh(z_sum[valid] / w_sum[valid])
    signs = np.vstack(signs)
    direction = np.sign(combined)
    informative = (signs != 0).sum(axis=0)
    agree = ((signs == direction) & (signs != 0)).sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        agreement = np.where(informative > 0, agree / np.maximum(informative, 1), np.nan)
    return combined, n_batches, agreement


# --------------------------------------------------------------------------- index (UCell)

def _ucell_scores(expression, sets, max_rank):
    """UCell scores (units x sets) from within-unit ranks (vendored pyUCell core)."""
    from sctidy._vendor import pyucell
    from sctidy._vendor.pyucell.scoring import _calculate_U
    ranks = pyucell.get_rankings(expression, max_rank=max_rank, ties_method='average', device='cpu')
    return np.column_stack([_calculate_U(ranks, idx, max_rank=max_rank) for idx in sets]), ranks


def _matched_sets(gene_idx, bins, n_draws, rng):
    """``n_draws`` random gene sets, each gene replaced by a random gene of its expression bin."""
    members = {b: np.flatnonzero(bins == b) for b in np.unique(bins[gene_idx])}
    draws = np.empty((n_draws, len(gene_idx)), dtype=np.int64)
    for j, g in enumerate(gene_idx):
        pool = members[bins[g]]
        pool = pool[pool != g] if len(pool) > 1 else pool
        draws[:, j] = rng.choice(pool, size=n_draws, replace=True)
    return draws


def _signature_z(expression, sets, n_draws, rng):
    """z of each set's UCell score against expression-bin-matched random sets (units x sets)."""
    n_units, n_genes = expression.shape
    max_rank = min(_MAX_RANK, n_genes)
    observed, ranks = _ucell_scores(expression, sets, max_rank)
    means = expression.mean(axis=0)
    order = np.argsort(means, kind='stable')
    bins = np.empty(n_genes, dtype=np.int64)
    bins[order] = np.arange(n_genes) * _N_BINS // max(n_genes, 1)
    from sctidy._vendor.pyucell.scoring import _calculate_U
    z = np.empty_like(observed)
    for j, idx in enumerate(sets):
        draws = _matched_sets(np.asarray(idx), bins, n_draws, rng)
        null = np.column_stack([_calculate_U(ranks, d, max_rank=max_rank) for d in draws])
        sd = null.std(axis=1, ddof=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            z[:, j] = np.where(sd > 0, (observed[:, j] - null.mean(axis=1)) / sd, np.nan)
    return z


def _stage_index(stage_scores, stage_values):
    """Index from per-stage scores: one stage -> its score; two -> late minus early; more ->
    mean stage value weighted by positive scores."""
    if stage_scores.shape[1] == 1:
        return stage_scores[:, 0]
    if stage_scores.shape[1] == 2:
        return stage_scores[:, 1] - stage_scores[:, 0]
    weights = np.clip(np.nan_to_num(stage_scores), 0, None)
    total = weights.sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(total > 0, weights @ np.asarray(stage_values) / total, np.nan)


# --------------------------------------------------------------------------- exclusion

def _default_excluded(genes):
    from sctidy.core.gene_positions import sex_genes
    from sctidy.core._mito_genes_data import MITO_GENES
    from sctidy.pp.cell_cycle import CC_GENES_2019
    names = set()
    for species in ('human', 'mouse'):
        names.update(g.upper() for g in sex_genes(species=species))
        names.update(sex_genes(species=species, gene_key='gene_id'))
        for gene_id, name, _ in MITO_GENES.get(species, ()):
            names.update((gene_id, name.upper()))
    names.update(g.upper() for genes_ in CC_GENES_2019.values() for g in genes_)
    names.update(MATURITY_STRESS_GENES)
    upper = [str(g).upper() for g in genes]
    return np.array([u in names or g in names or bool(_RIBOSOMAL.match(u)) or bool(_MITO.match(u))
                     for g, u in zip(genes, upper)])


def _excluded(genes, exclude_genes):
    if exclude_genes is None:
        return np.zeros(len(genes), dtype=bool)
    if isinstance(exclude_genes, str):
        if exclude_genes != 'default':
            raise ValueError("exclude_genes must be 'default', None or a list of gene IDs")
        return _default_excluded(genes)
    if not (is_name_sequence(exclude_genes) or isinstance(exclude_genes, (set, frozenset))) or any(
            not isinstance(g, str) for g in exclude_genes):
        raise ValueError("exclude_genes must be 'default', None or a list of gene IDs")
    drop = set(_strip_gene_versions(list(exclude_genes)))
    return np.array([g in drop for g in genes])


# --------------------------------------------------------------------------- reference model

class _TypeReference:
    """Reference units of one cell type: log1p(CPM) values, ages, datasets and donors."""

    def __init__(self, values, ages, batches, donors):
        self.values, self.ages, self.batches, self.donors = values, ages, batches, donors

    def subset(self, rows):
        return _TypeReference(self.values[rows], self.ages[rows], self.batches[rows], self.donors[rows])

    def groups(self):
        """Fold groups: datasets when >= _MIN_FOLDS of them, else donors."""
        if len(pd.unique(self.batches)) >= _MIN_FOLDS:
            return 'dataset', self.batches
        return 'donor', self.donors


class _Clock:
    """Elastic-net age clock of one cell type: age ~ reference-standardised log1p(CPM) of
    ``genes`` (column indices), penalty chosen by cross-validation over datasets (donors
    when fewer than 3 datasets). Raises ValueError when the reference cannot support it."""

    def __init__(self, reference, genes):
        if not len(genes):
            raise ValueError('no candidate genes')
        if len(np.unique(reference.ages)) < 3:
            raise ValueError('needs >= 3 distinct reference ages')
        _, groups = reference.groups()
        n_groups = len(pd.unique(groups))
        if n_groups < 3:
            raise ValueError('needs >= 3 reference donors')
        x = reference.values[:, genes]
        self.genes = np.asarray(genes)
        self.mean = x.mean(axis=0)
        sd = x.std(axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        z = (x - self.mean) / self.sd
        folds = list(GroupKFold(n_splits=min(_MAX_CV_FOLDS, n_groups)).split(z, reference.ages, groups))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            model = ElasticNetCV(l1_ratio=_L1_RATIO, alphas=_N_ALPHAS, cv=folds,
                                 max_iter=_MAX_ITER).fit(z, reference.ages)
        self.coef = model.coef_
        self.intercept = float(model.intercept_)
        self.alpha = float(model.alpha_)
        self.low, self.high = float(reference.ages.min()), float(reference.ages.max())

    def predict(self, values):
        """(age clipped to the reference range, outside-range flag) for units x all genes."""
        raw = self.intercept + ((values[:, self.genes] - self.mean) / self.sd) @ self.coef
        return np.clip(raw, self.low, self.high), (raw < self.low) | (raw > self.high)


def _clock_genes(reference, fixed_genes, excluded):
    """Clock features: the given signature genes, else candidates (not ``excluded``, mean
    log1p CPM >= _MIN_LOG_CPM in these reference units)."""
    if fixed_genes is not None:
        return fixed_genes
    return np.flatnonzero((~excluded) & (reference.values.mean(axis=0) >= _MIN_LOG_CPM))


def _conformal(errors):
    errors = np.sort(np.abs(errors[np.isfinite(errors)]))
    if not len(errors):
        return np.nan
    k = int(np.ceil((len(errors) + 1) * _LEVEL))
    return float(errors[min(k, len(errors)) - 1])


# --------------------------------------------------------------------------- main function

def _estimate_units(data, source, q_samples, q_types, mapping, table, reference, reference_source,
                    donor_keys, per_donor, r_types, *, level, exclude_genes, min_cells,
                    min_reference_cells, min_coverage, n_bootstrap, random_seed):
    """Tables of one level (units, clocks, validation, estimates) and the unit row of each query cell.

    ``q_types`` and ``r_types`` are the cell-type labels that define the units (all ``'all'`` at
    sample level); ``per_donor`` holds age, batch and donor per ``donor_keys`` value.
    """
    has_reference = reference is not None
    table = None if table is None else table.copy()     # a 'present' column is added below
    rng_null = np.random.default_rng(random_seed)
    unit_name = 'sample' if level == 'sample' else 'sample x cell type'

    # ---- query units
    q_units, q_counts, q_genes, q_dropped, cell_unit = _unit_counts(data, source, q_samples, q_types, min_cells)
    if not len(q_units):
        raise ValueError(f'no query {unit_name} has >= {min_cells} cells')
    if len(q_dropped):
        _warn(f'{len(q_dropped)} query {unit_name} units with < {min_cells} cells were dropped')
    q_units['reference_cell_type'] = [mapping.get(t, t) for t in q_units['cell_type']]

    # ---- reference units
    if has_reference:
        unit_cells = None
        if _is_pseudobulk_reference(reference):
            if 'n_cells' not in reference.obs:
                raise ValueError("pseudobulk reference needs obs['n_cells']")
            values = reference.obs['n_cells'].to_numpy()
            if (values.dtype == bool or not np.issubdtype(values.dtype, np.number)
                    or not np.isfinite(values).all() or (values <= 0).any()
                    or (values != np.floor(values)).any()):
                raise ValueError("pseudobulk reference obs['n_cells'] must be positive integers")
            unit_cells = values
        r_units, r_counts, r_genes, _, _ = _unit_counts(reference, reference_source, donor_keys, r_types,
                                                       min_reference_cells, unit_cells=unit_cells)
        if not len(r_units):
            raise ValueError(f'no reference {unit_name.replace("sample", "donor")} has >= '
                             f'{min_reference_cells} cells')
        r_units = r_units.rename(columns={'sample': 'key'})
        r_units['age'] = per_donor.loc[r_units['key'], 'age'].to_numpy()
        r_units['dataset'] = per_donor.loc[r_units['key'], 'batch'].to_numpy()
        r_units['donor'] = per_donor.loc[r_units['key'], 'donor'].to_numpy()
        shared = pd.Index(q_genes).intersection(pd.Index(r_genes), sort=False)
        if not len(shared):
            raise ValueError('query and reference share no gene IDs; harmonise gene IDs first '
                             '(e.g. update_gene_symbols, or Ensembl IDs in both)')
        missing_types = sorted(set(q_units['reference_cell_type']) - set(r_units['cell_type']))
        if missing_types:
            _warn(f'query cell types without reference units (no age): {missing_types}; '
                  'use cell_type_map to match names')
    else:
        shared = pd.Index(q_genes)

    # ---- log1p(CPM) on the shared genes
    if has_reference:
        q_x = _log_cpm(q_counts)[:, pd.Index(q_genes).get_indexer(shared)]
        r_x = _log_cpm(r_counts)[:, pd.Index(r_genes).get_indexer(shared)]
    else:
        q_x = _log_cpm(q_counts)
    genes = np.asarray(shared, dtype=object)
    gene_pos = pd.Index(genes)

    # ---- signatures: coverage
    type_names = list(pd.unique(q_units['reference_cell_type']))
    q_present = set(q_genes)
    r_present = set(r_genes) if has_reference else None
    if table is not None:
        known_types = set(type_names) | set(q_units['cell_type'])
        listed = set(table['cell_type'].dropna())
        if listed and not listed & known_types:
            raise ValueError('signatures name no query cell type')
        table['present'] = [g in q_present and (r_present is None or g in r_present) for g in table['gene']]
        coverage = table.groupby(['cell_type', 'stage'], dropna=False)['present'].mean()
        low = coverage[coverage < min_coverage]
        if len(low):
            (cell_type, stage), value = low.index[0], low.iloc[0]
            where = f'stage {stage!r}' + ('' if cell_type is None or pd.isna(cell_type) else f' of {cell_type!r}')
            raise ValueError(f'signatures: {where} has {value:.0%} of its genes in the data '
                             f'(min_coverage={min_coverage}); harmonise gene IDs first, e.g. '
                             'update_gene_symbols for outdated symbols or matching Ensembl IDs')
    excluded = None
    if has_reference and table is None:
        excluded = _excluded(genes, exclude_genes)
        coverage = len(shared) / len(set(r_genes))
        if coverage < min_coverage:
            raise ValueError(f'{coverage:.0%} of reference genes are in the query (min_coverage='
                             f'{min_coverage}); harmonise gene IDs first, e.g. update_gene_symbols')

    # ---- per cell type: clock, validation, estimates
    validation_rows, calibration_rows, signature_rows = [], [], []
    per_unit = {i: {} for i in range(len(q_units))}
    for cell_type in type_names:
        q_rows = np.flatnonzero(q_units['reference_cell_type'].to_numpy() == cell_type)
        if table is not None:
            rows = _signature_for(table, cell_type)
            if not len(rows):
                rows = _signature_for(table, q_units['cell_type'].iloc[q_rows[0]])
            if not len(rows):
                _warn(f'no signature for cell type {cell_type!r}')
                continue
            rows = rows[rows['present']]
            fixed = gene_pos.get_indexer(rows['gene'])
            stage_of = rows['stage'].to_numpy()
            sign_of = rows['sign'].to_numpy()
            stage_values = rows.drop_duplicates('stage').sort_values('stage_value')
            stage_list, value_list = stage_values['stage'].tolist(), stage_values['stage_value'].tolist()
        else:
            fixed = None
        clock = None
        weight = reference_rho = None
        if has_reference:
            r_rows = np.flatnonzero(r_units['cell_type'].to_numpy() == cell_type)
            if not len(r_rows):
                for i in q_rows:
                    per_unit[i]['note'] = 'no reference units'
            else:
                ref = _TypeReference(r_x[r_rows], r_units['age'].to_numpy()[r_rows],
                                     r_units['dataset'].to_numpy()[r_rows], r_units['key'].to_numpy()[r_rows])
                try:
                    clock = _Clock(ref, _clock_genes(ref, fixed, excluded))
                except ValueError as exc:
                    _warn(f'cell type {cell_type!r}: no age clock ({exc})')
                    for i in q_rows:
                        per_unit[i]['note'] = str(exc)
                if clock is not None:
                    if fixed is None:
                        coef = clock.coef
                        early = np.flatnonzero(coef < 0)
                        late = np.flatnonzero(coef > 0)
                        # early genes first (stage order of the table), each by |weight| descending
                        used = np.concatenate([early[np.argsort(coef[early], kind='stable')],
                                               late[np.argsort(-coef[late], kind='stable')]])
                        if not len(used):
                            _warn(f'cell type {cell_type!r}: the clock uses no gene (no age signal '
                                  'across reference datasets); ages equal the reference mean age')
                        fixed = clock.genes[used]
                        weight = coef[used]
                        stage_of = np.where(weight > 0, 'late', 'early').astype(object)
                        sign_of = np.array(['+'] * len(fixed), dtype=object)
                        stage_list, value_list = ['early', 'late'], [0.0, 1.0]
                    else:
                        weight = clock.coef
                    if len(fixed):
                        reference_rho = _combine_rho(ref.values[:, fixed], ref.ages, ref.batches, len(fixed))[0]
                    # validation: hold out datasets (or donors); the whole fit is repeated per fold
                    basis, groups = ref.groups()
                    donors_of = r_units['donor'].to_numpy()[r_rows]
                    cells_of = r_units['n_cells'].to_numpy()[r_rows]
                    for held in pd.unique(groups):
                        out = groups == held
                        train = ref.subset(~out)
                        try:
                            fold = _Clock(train, _clock_genes(train, None if table is None else fixed, excluded))
                        except ValueError:
                            continue
                        estimate, beyond = fold.predict(ref.values[out])
                        for k, j in enumerate(np.flatnonzero(out)):
                            validation_rows.append({
                                'cell_type': cell_type, 'held_out': held, 'basis': basis,
                                'dataset': ref.batches[j], 'donor': donors_of[j], 'n_cells': int(cells_of[j]),
                                'age': float(ref.ages[j]), 'age_estimate': float(estimate[k]),
                                'error': float(estimate[k] - ref.ages[j]),
                                'baseline_error': float(train.ages.mean() - ref.ages[j]),
                                'extrapolated': bool(beyond[k])})
                    calibration_rows.append({
                        'cell_type': cell_type, 'n_reference_units': len(r_rows),
                        'n_datasets': len(pd.unique(ref.batches)), 'age_min': clock.low,
                        'age_max': clock.high, 'n_candidate_genes': len(clock.genes),
                        'n_clock_genes': int((clock.coef != 0).sum()), 'alpha': clock.alpha,
                        'validation_basis': basis})
        if fixed is None:
            continue
        # signature index on query units
        sets, set_stage, set_sign = [], [], []
        for stage in stage_list:
            for sign in ('+', '-'):
                pick = fixed[(stage_of == stage) & (sign_of == sign)]
                if len(pick):
                    sets.append(pick)
                    set_stage.append(stage)
                    set_sign.append(sign)
        stage_scores = np.full((len(q_rows), len(stage_list)), np.nan)
        if sets:
            z = _signature_z(q_x[q_rows], sets, n_bootstrap, rng_null)
            stage_scores[:] = 0.0
            for j, (stage, sign) in enumerate(zip(set_stage, set_sign)):
                column = stage_list.index(stage)
                stage_scores[:, column] += z[:, j] if sign == '+' else -z[:, j]
        index = _stage_index(stage_scores, value_list)
        total = len(_signature_for(table, cell_type)) if table is not None else len(fixed)
        if clock is not None:
            ages_q, beyond_q = clock.predict(q_x[q_rows])
        for k, i in enumerate(q_rows):
            entry = per_unit[i]
            entry.update({f'score_{s}': stage_scores[k, c] for c, s in enumerate(stage_list)})
            entry['index'] = index[k]
            entry['dominant_stage'] = (stage_list[int(np.nanargmax(stage_scores[k]))]
                                       if len(stage_list) > 1 and np.isfinite(stage_scores[k]).any() else None)
            entry['coverage'] = len(fixed) / total if total else np.nan
            if clock is not None:
                entry.update({'age': float(ages_q[k]), 'extrapolated': bool(beyond_q[k])})
        signature_rows.append(pd.DataFrame({
            'cell_type': cell_type, 'stage': stage_of, 'sign': sign_of, 'gene': genes[fixed],
            'stage_value': [value_list[stage_list.index(s)] for s in stage_of], 'present': True,
            'weight': np.nan if weight is None else weight,
            'reference_rho': np.nan if reference_rho is None else reference_rho}))

    # ---- assemble tables
    estimates = q_units[['sample', 'cell_type', 'reference_cell_type', 'n_cells', 'total_counts']].copy()
    extra = pd.DataFrame([per_unit[i] for i in range(len(q_units))], index=estimates.index)
    stage_columns = sorted([c for c in extra.columns if c.startswith('score_')],
                           key=list(extra.columns).index)
    ordered = ['coverage'] + stage_columns + ['index', 'dominant_stage']
    if has_reference:
        ordered += ['age', 'age_low', 'age_high', 'extrapolated', 'note']
    for column in ordered:
        estimates[column] = extra[column] if column in extra else np.nan
    for column in ('dominant_stage', 'extrapolated', 'note'):
        if column in estimates:
            estimates[column] = estimates[column].astype(object).where(estimates[column].notna(), None)

    calibration = validation = consistency = None
    signature_columns = ['cell_type', 'stage', 'stage_value', 'sign', 'gene', 'present', 'weight',
                         'reference_rho']
    signatures_out = (pd.concat(signature_rows, ignore_index=True) if signature_rows else
                      pd.DataFrame(columns=signature_columns))[signature_columns]
    if table is not None:   # report given genes absent from the data as well
        absent = table[~table['present']]
        if len(absent):
            rows = []
            for cell_type in type_names:
                part = _signature_for(absent, cell_type)
                if len(part):
                    rows.append(part.assign(cell_type=cell_type, weight=np.nan, reference_rho=np.nan))
            if rows:
                signatures_out = pd.concat([signatures_out] + [r[signature_columns] for r in rows],
                                           ignore_index=True)
    if has_reference:
        validation = pd.DataFrame(validation_rows, columns=[
            'cell_type', 'held_out', 'basis', 'dataset', 'donor', 'n_cells', 'age', 'age_estimate',
            'error', 'baseline_error', 'extrapolated'])
        calibration = pd.DataFrame(calibration_rows, columns=[
            'cell_type', 'n_reference_units', 'n_datasets', 'age_min', 'age_max', 'n_candidate_genes',
            'n_clock_genes', 'alpha', 'validation_basis'])
        pooled_width = _conformal(validation['error'].to_numpy(dtype=float))
        stats = []
        for cell_type in calibration['cell_type']:
            part = validation[validation['cell_type'] == cell_type]
            errors = part['error'].to_numpy(dtype=float)
            n = len(errors)
            own = n >= _MIN_INTERVAL_ERRORS
            stats.append({
                'n_validation_units': n,
                'mae': float(np.mean(np.abs(errors))) if n else np.nan,
                'baseline_mae': float(np.mean(np.abs(part['baseline_error']))) if n else np.nan,
                'median_error': float(np.median(errors)) if n else np.nan,
                'spearman_estimate_vs_age': (float(part['age_estimate'].corr(part['age'], method='spearman'))
                                             if n > 2 else np.nan),
                'spearman_within_held_out': _within_spearman(part),
                'interval_half_width': _conformal(errors) if own else pooled_width,
                'interval_scope': 'cell_type' if own else 'pooled'})
        calibration = pd.concat([calibration, pd.DataFrame(stats, index=calibration.index)], axis=1)
        for row in calibration.itertuples():
            if row.n_clock_genes > 0 and row.mae >= (1 - _MIN_GAIN) * row.baseline_mae:
                _warn(f'cell type {row.cell_type!r}: held-out MAE {row.mae:.1f} is close to the baseline '
                      f'{row.baseline_mae:.1f} of always predicting the mean reference age; its ages carry '
                      'little information')
        half = estimates['reference_cell_type'].map(
            calibration.set_index('cell_type')['interval_half_width']).astype(float)
        estimates['age_low'] = estimates['age'] - half
        estimates['age_high'] = estimates['age'] + half
        consistency = None if level == 'sample' else _consistency(estimates)
    estimates.insert(0, 'unit', [f'{s}|{t}' for s, t in zip(estimates['sample'], estimates['cell_type'])])
    return {'estimates': estimates, 'signatures': signatures_out, 'calibration': calibration,
            'validation': validation, 'consistency': consistency}, cell_unit


def _check_extras(markers, mapping_reason, similarity, support, lodo, *, has_reference,
                  cell_type_column, reference_cell_type_column, level):
    """Validate the similarity evidence arguments; return normalised copies (None when absent)."""
    if not any(value is not None for value in (markers, mapping_reason, similarity, support, lodo)):
        return None, None, None, None, None
    if not has_reference:
        raise ValueError('markers, mapping_reason, similarity, support and lodo need reference')
    if cell_type_column is None or reference_cell_type_column is None:
        raise ValueError('markers, mapping_reason, similarity, support and lodo need '
                         'cell_type_column and reference_cell_type_column')
    if level == 'sample':
        raise ValueError("markers, mapping_reason, similarity, support and lodo cannot be used "
                         "with level='sample'")
    if similarity is None:
        raise ValueError('similarity is required with markers, mapping_reason, support or lodo')
    if not isinstance(similarity, Mapping):
        raise ValueError('similarity must be the dict returned by estimate_reference_similarity')
    for key in ('similarity', 'query_profile', 'reference_profile', 'top_matches'):
        if key not in similarity or not isinstance(similarity[key], pd.DataFrame):
            raise ValueError(f'similarity must hold a DataFrame under {key!r}')
    top = similarity['top_matches']
    if not {'query_cell_type', 'n_cells'} <= set(top.columns):
        raise ValueError("similarity['top_matches'] needs 'query_cell_type' and 'n_cells' columns")
    index = similarity['query_profile'].index
    if markers is not None:
        if not isinstance(markers, Mapping):
            raise ValueError('markers must map query cell types to gene names')
        out = {}
        for key, genes in markers.items():
            if key not in index:
                raise ValueError(f'markers has an unknown query cell type: {key!r}')
            if (isinstance(genes, (str, bytes)) or not isinstance(genes, Iterable)
                    or isinstance(genes, Mapping)):
                raise ValueError(f'markers of {key!r} must be a sequence of gene names')
            genes = list(genes)
            if not genes or any(not isinstance(g, str) or not g for g in genes):
                raise ValueError(f'markers of {key!r} must be a non-empty sequence of gene names')
            out[key] = genes
        markers = out
    if mapping_reason is not None:
        if not isinstance(mapping_reason, Mapping) or any(
                not isinstance(k, str) or not isinstance(v, str)
                for k, v in mapping_reason.items()):
            raise ValueError('mapping_reason must map query cell types to reason strings')
        unknown = [k for k in mapping_reason if k not in index]
        if unknown:
            raise ValueError(f'mapping_reason has an unknown query cell type: {unknown[0]!r}')
        mapping_reason = {str(k): str(v) for k, v in mapping_reason.items()}
    if support is not None:
        if not isinstance(support, pd.DataFrame):
            raise ValueError('support must be a pandas DataFrame')
        if 'n_datasets' not in support.columns and 'datasets_ge20' not in support.columns:
            raise ValueError("support needs a 'n_datasets' or 'datasets_ge20' column")
    if lodo is not None:
        if not isinstance(lodo, pd.DataFrame):
            raise ValueError('lodo must be a pandas DataFrame')
        missing = [c for c in ('mae', 'baseline_mae', 'spearman', 'confidence')
                   if c not in lodo.columns]
        if missing:
            raise ValueError(f'lodo is missing columns: {missing}')
    return markers, mapping_reason, similarity, support, lodo


def _dataset_column(support):
    return 'n_datasets' if 'n_datasets' in support.columns else 'datasets_ge20'


def _number(value, ndigits, where):
    """Rounded float, NaN for missing or non-numeric values."""
    if value is None or pd.isna(value):
        return np.nan
    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(value):
        return np.nan
    return round(value, ndigits)


def _mapping_table(similarity, cell_type_map, mapping_reason, support, lodo):
    """One row per query cell type: similarity evidence beside the reference mapping."""
    matrix = similarity['similarity']
    top = similarity['top_matches'].drop_duplicates('query_cell_type').set_index('query_cell_type')
    mapping = dict(cell_type_map or {})
    dataset_column = _dataset_column(support) if support is not None else None
    columns = ['query_cell_type', 'n_cells', 'reference_cell_type', 'mapping_reason',
               'top1_ref_type', 'top1_score', 'top2_ref_type', 'top2_score', 'mapped_rank',
               'mapped_score', 'mapped_n_datasets', 'lodo_confidence', 'lodo_mae_days',
               'lodo_baseline_mae_days', 'lodo_spearman']
    rows = []
    for qt in similarity['query_profile'].index:
        row = (matrix.loc[qt].sort_values(ascending=False, kind='mergesort')
               if qt in matrix.index else pd.Series(dtype=float))
        ranked = list(row.index)
        scores = [float(v) for v in row.to_numpy()]
        record = {
            'query_cell_type': qt,
            'n_cells': int(top.loc[qt, 'n_cells']) if qt in top.index else np.nan,
            'reference_cell_type': mapping.get(qt, 'unmapped'),
            'mapping_reason': None if mapping_reason is None else mapping_reason.get(qt),
            'top1_ref_type': ranked[0] if len(ranked) > 0 else None,
            'top1_score': _number(scores[0], 3, qt) if len(scores) > 0 else np.nan,
            'top2_ref_type': ranked[1] if len(ranked) > 1 else None,
            'top2_score': _number(scores[1], 3, qt) if len(scores) > 1 else np.nan,
            'mapped_rank': np.nan, 'mapped_score': np.nan, 'mapped_n_datasets': np.nan,
            'lodo_confidence': None, 'lodo_mae_days': np.nan,
            'lodo_baseline_mae_days': np.nan, 'lodo_spearman': np.nan,
        }
        ref_t = record['reference_cell_type']
        if ref_t != 'unmapped' and ref_t in matrix.columns and qt in matrix.index:
            record['mapped_rank'] = int(row.rank(ascending=False)[ref_t])
            record['mapped_score'] = _number(row[ref_t], 3, qt)
            if support is not None and ref_t in support.index:
                record['mapped_n_datasets'] = int(support.loc[ref_t, dataset_column])
            if lodo is not None and ref_t in lodo.index:
                record['lodo_confidence'] = lodo.loc[ref_t, 'confidence']
                record['lodo_mae_days'] = _number(lodo.loc[ref_t, 'mae'], 1, ref_t)
                record['lodo_baseline_mae_days'] = _number(lodo.loc[ref_t, 'baseline_mae'], 1, ref_t)
                record['lodo_spearman'] = _number(lodo.loc[ref_t, 'spearman'], 2, ref_t)
        rows.append(record)
    return pd.DataFrame(rows, columns=columns)


def _markers_table(markers, similarity, cell_type_map, top1_types):
    """Marker gene expression in the query and in the top-1 and mapped reference profiles."""
    query = similarity['query_profile']
    reference = similarity['reference_profile']
    mapping = dict(cell_type_map or {})
    columns = ['query_cell_type', 'gene', 'query_log1p_cpm', 'top1_ref_type',
               'top1_ref_log1p_cpm', 'mapped_ref_type', 'mapped_ref_log1p_cpm']

    def value(frame, row, gene):
        if row is None or row not in frame.index or gene not in frame.columns:
            return np.nan
        return _number(frame.loc[row, gene], 2, None)

    rows = []
    for qt, genes in markers.items():
        top1 = top1_types.get(qt)
        mapped = mapping.get(qt, 'unmapped')
        for gene in genes:
            rows.append({
                'query_cell_type': qt,
                'gene': gene,
                'query_log1p_cpm': value(query, qt, gene),
                'top1_ref_type': top1,
                'top1_ref_log1p_cpm': value(reference, top1, gene),
                'mapped_ref_type': mapped,
                'mapped_ref_log1p_cpm': (np.nan if mapped == 'unmapped'
                                         else value(reference, mapped, gene)),
            })
    return pd.DataFrame(rows, columns=columns)


@sctidy_io
@single_threaded
def estimate_maturity(data, *, signatures=None, reference=None,
                      source=None, sample_column=None, cell_type_column=None,
                      reference_source=None, reference_age_column=None, reference_donor_column=None,
                      reference_batch_column=None, reference_cell_type_column=None, cell_type_map=None,
                      celltypes=None,
                      level='cell_type', condition=None,
                      age_unit='days', exclude_genes='default', min_cells=20,
                      min_reference_cells=None, min_coverage=0.5,
                      n_bootstrap=200, random_seed=0, key_added='maturity', overwrite=False,
                      markers=None, mapping_reason=None, similarity=None, support=None, lodo=None,
                      sensitivity_exclude=None):
    """Maturity index and developmental age of query samples from gene signatures and/or an
    aged reference.

    Cells are summed into pseudobulk units: query ``sample_column`` x ``cell_type_column``
    and reference donor x cell type (units with fewer than ``min_cells`` cells are
    dropped); values are log1p(CPM) on the genes shared by query and reference.

    - Index (every mode): each stage's gene set is scored with UCell on the unit's gene
      ranks and turned into a z-score against ``n_bootstrap`` random gene sets matched in
      expression (24 bins); one stage -> its z, two stages -> z(late) - z(early), more
      stages -> mean stage value weighted by positive z. The index ranks units; it has no
      unit of age.
    - Age (with ``reference``): per cell type, an elastic-net regression (``l1_ratio``
      0.5) of donor age on the reference units' log1p(CPM), each gene standardised by its
      reference mean and SD; the penalty is chosen by cross-validation over reference
      datasets (``reference_batch_column``; donors when there are fewer than 3 datasets),
      so the clock favours genes whose age trend holds across studies. Features are the
      given signature genes, or else all genes with mean CPM >= 10 in the reference
      units minus ``exclude_genes``; the genes with non-zero weight become the signature
      (``'late'`` positive, ``'early'`` negative weight). Ages are clipped to the
      reference age range (``extrapolated`` marks clipped units).
    - Validation and interval: the whole fit (genes, penalty, weights) is repeated with
      each reference dataset left out (each donor with fewer than 3 datasets) and the
      held-out units are aged. The interval is age +/- the 90% conformal quantile of the
      absolute held-out errors, per cell type when it has at least 9 of them, otherwise
      pooled. ``calibration`` sets the error beside ``baseline_mae`` (always predicting
      the training mean age): an MAE close to it means the reference does not carry
      transferable age information for that cell type, and a warning is raised when the
      MAE is not at least 10% below it.

    Ages describe resemblance to the reference transcriptome, not elapsed time; they are
    only as valid as the reference ages, cell-type matching and the similarity of the
    query to the reference studies. Offsets between studies dominate the error, so
    differences between samples of one study are more reliable than absolute ages.

    ``level`` selects the units. ``'cell_type'`` (default) uses query sample x cell type and
    reference donor x cell type units, as above. ``'sample'`` sums all cells of each query
    sample and each reference donor into one unit (``cell_type`` is ``'all'``, including cells
    with a missing type) and fits one whole-sample clock; ``cell_type_column``,
    ``reference_cell_type_column`` and ``cell_type_map`` are then ignored for the units, and
    signatures naming a cell type (other than general or ``'all'``) raise ``ValueError``.
    ``'both'`` returns the ``'cell_type'`` result in the usual keys plus ``'sample_level'``
    (the whole-sample ``estimates``, ``signatures``, ``calibration`` and ``validation``), and
    requires ``cell_type_column`` (and ``reference_cell_type_column`` with a reference). The
    whole-sample age reflects cell composition as well as the maturity of each cell type, so
    it must be read beside the cell-type ages; ``sample_level`` is a fitted clock, not an
    average of cell-type ages.

    Parameters
    ----------
    data : required
        Query ``AnnData`` or ``sctidy_object`` with counts.
    signatures : default None
        ``{stage: genes}``, UCell-style ``{name: ['A+', 'B-']}``, ``{cell_type: {stage: genes}}``
        or a table with ``gene`` and ``stage`` (optional ``sign``, ``cell_type``, ``stage_value``),
        such as the ``signatures`` table of an earlier result. Ensembl versions are removed.
    reference : default None
        Reference ``AnnData`` or ``sctidy_object`` with counts and donor ages, or a reference
        bundle returned by ``read_reference`` (its ``'support'``/``'lodo'`` tables are used when
        ``support``/``lodo`` are ``None`` and ``similarity`` is given). A pseudobulk reference from
        ``build_maturity_reference`` or ``read_reference`` is accepted directly: its
        ``obs['n_cells']`` gives each unit's cell count for ``min_cells``/``min_reference_cells``,
        and a standard reference fills unset ``reference_cell_type_column``,
        ``reference_donor_column``, ``reference_age_column`` and ``reference_batch_column`` with
        ``'cell_type'``, ``'donor'``, ``'age'`` and ``'dataset'`` when those obs columns exist. At
        least one of ``signatures`` and ``reference`` is required.
    source : default None
        Query counts (``'X'``, ``'raw'``, ``'layer:<key>'``); ``None`` takes the registered counts
        source.
    sample_column : default None
        Query obs column of samples; ``None`` treats all cells as one sample.
    cell_type_column : default None
        Query obs column of cell types; ``None`` treats all cells as one type. Cells with a missing
        type are ignored, except in ``level='sample'`` units (``'both'`` uses the cells retained at
        the cell-type level).
    reference_source : default None
        Reference counts, as ``source``.
    reference_age_column : default None
        Reference obs column of donor ages (numbers, or week+day strings such as ``'12+3'``);
        required with a plain ``reference``; ``None`` uses ``'age'`` when the reference carries a
        standard reference record and has that obs column.
    reference_donor_column : default None
        Reference obs column of donors; required with a plain ``reference``; ``None`` uses
        ``'donor'`` for a standard reference with that obs column.
    reference_batch_column : default None
        Reference obs column of datasets: cross-validation folds, validation and ``reference_rho``;
        ``None`` uses ``'dataset'`` for a standard reference with that obs column.
    reference_cell_type_column : default None
        Reference obs column of cell types; set together with ``cell_type_column``. ``None`` uses
        ``'cell_type'`` for a standard reference with that obs column.
    cell_type_map : default None
        ``{query cell type: reference cell type}``; unlisted types keep their name.
    celltypes : default None
        Optional nonempty sequence of unique strings; keep only query cells whose
        ``cell_type_column`` label is in this sequence (applies to both levels); unknown labels
        raise ``ValueError``. Needs ``cell_type_column``.
    level : default 'cell_type'
        Units to fit: ``'cell_type'`` (query sample x cell type and reference donor x cell type),
        ``'sample'`` (one unit per query sample and per reference donor, all cell types summed,
        ``cell_type`` is ``'all'``; signatures naming a cell type raise unless general or
        ``'all'``), or ``'both'`` (the cell-type result plus ``'sample_level'``; the whole-sample
        clock and the ``sensitivity`` refit use the cells retained at the cell-type level). The
        whole-sample age reflects cell composition as well as the maturity of each cell type, so
        read it beside the cell-type ages; ``sample_level`` is a fitted clock, not an average of
        cell-type ages.
    condition : default None
        Sample-level experimental condition labels for the returned tables and ``summary`` (it does
        not affect the clocks): ``None`` uses the sample ids, a ``Mapping`` or ``pandas.Series``
        maps sample ids to labels (missing samples raise ``KeyError``), or an obs column name whose
        values are unique and non-missing within each sample (otherwise ``ValueError``).
    age_unit : default 'days'
        Unit of the ages (``'days'`` or ``'weeks'`` for week+day strings).
    exclude_genes : default 'default'
        Genes never used as clock features: ``'default'`` (sex-linked, mitochondrial, ribosomal,
        cell-cycle and ``MATURITY_STRESS_GENES``), ``None`` or a list of IDs.
    min_cells : default 20
        Minimum cells per query unit (reference units use ``min_reference_cells``).
    min_reference_cells : default None
        Minimum cells per reference unit; ``None`` uses ``min_cells``.
    min_coverage : default 0.5
        Minimum fraction of each signature stage's genes present; lower raises (harmonise IDs, e.g.
        with ``update_gene_symbols``).
    n_bootstrap : default 200
        Random gene sets per signature set for the index z-scores.
    random_seed : default 0
        Seed for the random gene sets.
    key_added : default 'maturity'
        Prefix of the obs columns of ``query`` and key in ``uns['sctidy']['maturity']``.
    overwrite : default False
        Bool. Replace existing results under ``key_added``.
    markers : default None
        ``{query cell type: [genes]}`` marker genes reported in ``'markers'``; needs ``similarity``
        and a reference (not ``level='sample'``). Keys must be query cell types of
        ``similarity['query_profile']``.
    mapping_reason : default None
        ``{query cell type: reason}`` strings added to ``'mapping'``; needs ``similarity``. Keys
        must be query cell types of ``similarity['query_profile']``.
    similarity : default None
        The dict returned by ``estimate_reference_similarity`` (with ``similarity``,
        ``query_profile``, ``reference_profile`` and ``top_matches``); with it, ``'mapping'`` is
        returned. Needs a reference and ``cell_type_column``/``reference_cell_type_column`` (not
        ``level='sample'``).
    support : default None
        Reference support table (index reference cell type; ``'n_datasets'`` when present,
        otherwise ``'datasets_ge20'``) giving ``mapped_n_datasets`` in ``'mapping'``. ``None`` uses
        the ``'support'`` entry of a reference bundle (with ``similarity`` and a level other than
        ``'sample'``).
    lodo : default None
        Leave-one-dataset-out table (index reference cell type; ``mae``, ``baseline_mae``,
        ``spearman``, ``confidence``) giving the ``lodo_*`` columns in ``'mapping'``. ``None`` uses
        the ``'lodo'`` entry of a reference bundle (with ``similarity`` and a level other than
        ``'sample'``).
    sensitivity_exclude : default None
        Cell type names dropped in a whole-sample sensitivity refit returned under
        ``'sensitivity'`` (needs ``reference``, ``cell_type_map`` and ``level`` ``'sample'`` or
        ``'both'``; names must be keys of ``cell_type_map``).

    Returns
    -------
    dict with ``estimates`` (per query unit: counts, ``coverage``, ``score_<stage>``, ``index``,
    ``dominant_stage``; with a reference ``age``, ``age_low``, ``age_high``, ``extrapolated``,
    ``note``; trailing ``condition`` column: sample ids when ``condition=None``, otherwise the
    given labels), ``signatures`` (genes per cell type and stage with ``sign``, ``present``, clock
    ``weight``, ``reference_rho``; reusable as ``signatures=``), ``calibration`` (per cell type:
    reference units and ages, candidate and clock genes, penalty, ``mae``, ``baseline_mae``,
    ``median_error``, Spearman overall and within held-out datasets, interval half-width and
    scope), ``validation`` (held-out reference units), ``consistency`` (``pairs``, ``samples``:
    agreement of cell-type ages within each sample; ``None`` at ``level='sample'``), ``query`` (new
    object with ``<key>_index``, ``<key>_age``, ``<key>_age_low``, ``<key>_age_high`` in obs) and,
    for ``level='both'``, ``sample_level`` (a dict with the whole-sample ``estimates``,
    ``signatures``, ``calibration`` and ``validation``, plus ``level='sample'``; the ``query``
    object also gets ``<key>_sample_*`` obs columns). ``summary`` is a dict with ``by_cell_type``
    (per query cell type across samples: ``n_units``, mean/sd/min/max age, mean/sd index),
    ``overall`` (whole-sample ages, one row per sample with ``condition``), ``by_condition`` (per
    condition x cell type: ``n_samples``, ``n_units``, age summary, mean index) and
    ``by_condition_overall`` (per condition, whole-sample clock: ``n_samples``, summed ``n_cells``,
    age summary, ``min_age_low``, ``max_age_high``, ``n_extrapolated``); all four are ``None``
    without a reference, and ``overall``/``by_condition_overall`` are ``None`` at
    ``level='cell_type'``. After ``summary`` come ``mapping`` (one row per query cell type of
    ``similarity['query_profile']``: ``query_cell_type``, ``n_cells``, ``reference_cell_type``,
    ``mapping_reason``, ``top1_ref_type``, ``top1_score``, ``top2_ref_type``, ``top2_score``,
    ``mapped_rank``, ``mapped_score``, ``mapped_n_datasets``, ``lodo_confidence``,
    ``lodo_mae_days``, ``lodo_baseline_mae_days``, ``lodo_spearman``; ``None`` without
    ``similarity``), ``markers`` (one row per query cell type and gene of ``markers``:
    ``query_cell_type``, ``gene``, ``query_log1p_cpm``, ``top1_ref_type``, ``top1_ref_log1p_cpm``,
    ``mapped_ref_type``, ``mapped_ref_log1p_cpm``; ``None`` without ``markers``) and
    ``sensitivity`` (the ``sample_clock_sensitivity`` result with ``baseline`` this result;
    ``None`` without ``sensitivity_exclude``). Parts that do not apply are ``None``. The
    whole-sample age is a fitted clock, not an average of cell-type ages, and reflects cell
    composition as well as cell-type maturity. ``age_low`` and ``age_high`` use the 90%
    split-conformal quantile of absolute held-out errors; these bounds are neither standard errors
    nor independent confidence intervals. The ``beyond_intervals`` flags and inverse-width weighted
    sample summaries are descriptive diagnostics only and do not establish statistical
    significance.

    Examples
    --------
    >>> from sctidy.stats.maturity import estimate_maturity
    >>> maturity = estimate_maturity(organoids, reference=fetal, sample_column='sample', cell_type_column='cell_type', reference_age_column='pf_day', reference_donor_column='donor', reference_batch_column='dataset', reference_cell_type_column='cell_type')
    >>> both = estimate_maturity(organoids, reference=fetal_ref, sample_column='sample', cell_type_column='cell_type', reference_age_column='age', reference_donor_column='donor', reference_batch_column='dataset', reference_cell_type_column='cell_type', level='both')
    """
    from sctidy.core._sources import COUNTS, resolve_source
    from sctidy.core.single_cell import _shared_copy, _validate

    # ---- arguments
    if not isinstance(level, str) or level not in _LEVELS:
        raise ValueError(f'level must be one of {_LEVELS}')
    if signatures is None and reference is None:
        raise ValueError('pass signatures, reference or both')
    if reference is None:
        given = [name for name, value in zip(_REFERENCE_ARGS, (
            reference_source, reference_age_column, reference_donor_column, reference_batch_column,
            reference_cell_type_column, cell_type_map)) if value is not None]
        if given:
            raise ValueError(f'{", ".join(given)} need reference')
    _validate(data)
    if data.isbacked:
        raise ValueError('backed AnnData unsupported; call to_memory() explicitly')
    if reference is not None:
        from sctidy.core._reference import is_standard_reference, unpack_reference
        bundle = isinstance(reference, Mapping)
        reference, bundle_support, bundle_lodo = unpack_reference(reference)
        if bundle and similarity is not None and level != 'sample':
            if support is None:
                support = bundle_support
            if lodo is None:
                lodo = bundle_lodo
        if _registry.as_adata(reference) is not None and is_standard_reference(reference):
            columns = reference.obs.columns
            if reference_cell_type_column is None and 'cell_type' in columns:
                reference_cell_type_column = 'cell_type'
            if reference_donor_column is None and 'donor' in columns:
                reference_donor_column = 'donor'
            if reference_age_column is None and 'age' in columns:
                reference_age_column = 'age'
            if reference_batch_column is None and 'dataset' in columns:
                reference_batch_column = 'dataset'
    if not isinstance(age_unit, str) or not age_unit.strip():
        raise ValueError('age_unit must be a non-empty string')
    min_cells = _int(min_cells, 'min_cells', 1)
    min_reference_cells = (min_cells if min_reference_cells is None
                           else _int(min_reference_cells, 'min_reference_cells', 1))
    if celltypes is not None:
        from sctidy.core._api_utils import is_name_sequence
        if cell_type_column is None:
            raise ValueError('celltypes needs cell_type_column')
        if not is_name_sequence(celltypes) or len(celltypes) == 0 \
                or not all(isinstance(c, str) for c in celltypes) \
                or len(set(celltypes)) != len(celltypes):
            raise ValueError('celltypes must be a nonempty sequence of unique strings')
        celltypes = list(celltypes)
    n_bootstrap = _int(n_bootstrap, 'n_bootstrap', 2)
    min_coverage = _fraction(min_coverage, 'min_coverage')
    overwrite = _flag(overwrite, 'overwrite')
    markers, mapping_reason, similarity, support, lodo = _check_extras(
        markers, mapping_reason, similarity, support, lodo, has_reference=reference is not None,
        cell_type_column=cell_type_column,
        reference_cell_type_column=reference_cell_type_column, level=level)
    mapping = None
    if sensitivity_exclude is not None:
        if reference is None:
            raise ValueError('sensitivity_exclude needs reference')
        if cell_type_column is None:
            raise ValueError('sensitivity_exclude needs cell_type_column')
        if level not in ('sample', 'both'):
            raise ValueError("sensitivity_exclude needs level='sample' or 'both'")
        mapping = _sensitivity_map(cell_type_map)
        _sensitivity_exclude(sensitivity_exclude, mapping)
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(random_seed, Integral) or random_seed < 0:
        raise ValueError('random_seed must be a non-negative integer')
    if not isinstance(key_added, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key_added):
        raise ValueError('key_added must be an identifier-like string')
    table = None if signatures is None else _signature_table(signatures)
    _obs_column(data, sample_column, 'sample_column')
    _obs_column(data, cell_type_column, 'cell_type_column')
    if level == 'both' and cell_type_column is None:
        raise ValueError("level='both' needs cell_type_column")
    if celltypes is not None:
        labels = _labels(data.obs[cell_type_column], 'cell_type_column', allow_missing=True)
        present = {label for label in labels if label is not None}
        missing = [ct for ct in celltypes if ct not in present]
        if missing:
            raise ValueError(f'celltype(s) {missing} not found in obs[{cell_type_column!r}]')
        wanted = set(celltypes)
        mask = np.array([label in wanted for label in labels], dtype=bool)
        if not mask.any():
            raise ValueError('no query cells left after celltypes')
        data = data[mask].copy()
    if level != 'cell_type' and table is not None:
        named = sorted(set(table['cell_type'].dropna()) - {'all'})
        if named:
            raise ValueError(f'signatures name cell types {named}, which level={level!r} cannot use for '
                             "whole samples; pass signatures without cell types (or for 'all'), or use "
                             "level='cell_type'")
    has_reference = reference is not None
    if has_reference:
        _validate(reference)
        if reference.isbacked:
            raise ValueError('backed reference unsupported; call to_memory() explicitly')
        _obs_column(reference, reference_age_column, 'reference_age_column', required=True)
        _obs_column(reference, reference_donor_column, 'reference_donor_column', required=True)
        _obs_column(reference, reference_batch_column, 'reference_batch_column')
        _obs_column(reference, reference_cell_type_column, 'reference_cell_type_column')
        if level != 'sample' and (reference_cell_type_column is None) != (cell_type_column is None):
            raise ValueError('set cell_type_column and reference_cell_type_column together')
        if cell_type_map is not None:
            if level != 'sample' and reference_cell_type_column is None:
                raise ValueError('cell_type_map needs cell_type_column and reference_cell_type_column')
            if not isinstance(cell_type_map, Mapping) or any(
                    not isinstance(k, str) or not isinstance(v, str) for k, v in cell_type_map.items()):
                raise ValueError('cell_type_map must map query cell type names to reference names')
    names = [f'{prefix}_{name}'
             for prefix in [key_added] + ([f'{key_added}_sample'] if level == 'both' else [])
             for name in (('index', 'age', 'age_low', 'age_high') if has_reference else ('index',))]
    stored = _registry.section(data, _registry.MATURITY)
    if not overwrite and (any(n in data.obs for n in names) or key_added in stored):
        raise ValueError(f'{key_added!r} results already exist in obs/uns; pass overwrite=True '
                         'or another key_added')

    # ---- labels of query cells and reference cells
    source = resolve_source(data, source, COUNTS)
    q_samples = (np.full(data.n_obs, 'all', dtype=object) if sample_column is None
                 else _labels(data.obs[sample_column], 'sample_column', allow_missing=False))
    condition_map = None
    if condition is not None:
        if isinstance(condition, str):
            _obs_column(data, condition, 'condition')
            cond = _labels(data.obs[condition], 'condition', allow_missing=False)
            frame = pd.DataFrame({'sample': q_samples, 'condition': cond})
            counts = frame.groupby('sample')['condition'].nunique()
            if (counts > 1).any():
                raise ValueError(f'condition {condition!r} has more than one label per sample: '
                                 f'{sorted(counts.index[counts > 1])}')
            condition_map = frame.drop_duplicates('sample').set_index('sample')['condition'].astype(str)
        elif isinstance(condition, (Mapping, pd.Series)):
            condition_map = pd.Series({str(k): str(v) for k, v in dict(condition).items()}, dtype=object)
        else:
            raise ValueError('condition must be None, an obs column name, a mapping or a pandas Series')
    donor_keys = per_donor = None
    if has_reference:
        reference_source = resolve_source(reference, reference_source, COUNTS)
        r_obs = reference.obs
        donors = _labels(r_obs[reference_donor_column], 'reference_donor_column', allow_missing=False)
        batches = (np.full(reference.n_obs, 'reference', dtype=object) if reference_batch_column is None
                   else _labels(r_obs[reference_batch_column], 'reference_batch_column', allow_missing=False))
        donor_keys = np.array([f'{b}\x1f{d}' for b, d in zip(batches, donors)], dtype=object)
        ages = _parse_ages(r_obs[reference_age_column], age_unit, reference_age_column)
        if np.isnan(ages).any():
            raise ValueError(f'{reference_age_column} has missing ages')
        per_donor = pd.DataFrame({'key': donor_keys, 'age': ages, 'batch': batches, 'donor': donors})
        if (per_donor.groupby('key')['age'].nunique() > 1).any():
            raise ValueError(f'each donor needs a single {reference_age_column} value')
        per_donor = per_donor.drop_duplicates('key').set_index('key')

    # ---- one independent run per level
    def run(unit_level, frame, samples):
        by_type = unit_level == 'cell_type'
        q_types = (_labels(frame.obs[cell_type_column], 'cell_type_column', allow_missing=True)
                   if by_type and cell_type_column is not None
                   else np.full(frame.n_obs, 'all', dtype=object))
        r_types = None
        if has_reference:
            r_types = (_labels(reference.obs[reference_cell_type_column], 'reference_cell_type_column',
                               allow_missing=True)
                       if by_type and reference_cell_type_column is not None
                       else np.full(reference.n_obs, 'all', dtype=object))
        return _estimate_units(
            frame, source, samples, q_types, dict(cell_type_map or {}) if by_type else {}, table,
            reference, reference_source, donor_keys, per_donor, r_types, level=unit_level,
            exclude_genes=exclude_genes, min_cells=min_cells,
            min_reference_cells=min_reference_cells, min_coverage=min_coverage,
            n_bootstrap=n_bootstrap, random_seed=random_seed)

    result, cell_unit = run('sample' if level == 'sample' else 'cell_type', data, q_samples)
    written = [(key_added, result['estimates'], cell_unit)]
    kept_data = data
    if level == 'both':
        kept = cell_unit >= 0
        if kept.all():
            sample_result, sample_unit = run('sample', data, q_samples)
        else:
            # the whole-sample clock uses the cells retained at the cell-type level
            kept_data = data[kept].copy()
            sample_result, sub_unit = run('sample', kept_data, q_samples[kept])
            sample_unit = np.full(data.n_obs, -1)
            sample_unit[kept] = sub_unit
        written.append((f'{key_added}_sample', sample_result['estimates'], sample_unit))

    # ---- query object
    query = _shared_copy(data)
    obs_columns = []
    for prefix, estimates, unit_of_cell in written:
        hit = unit_of_cell >= 0
        for name in ('index', 'age', 'age_low', 'age_high') if has_reference else ('index',):
            column = np.full(data.n_obs, np.nan)
            column[hit] = estimates[name].to_numpy(dtype=float)[unit_of_cell[hit]]
            query.obs[f'{prefix}_{name}'] = column
            obs_columns.append(f'{prefix}_{name}')
    parameters = {'mode': ('signatures+reference' if has_reference and table is not None else
                           'reference' if has_reference else 'signatures'),
                  'level': level, 'source': source, 'sample_column': sample_column, 'cell_type_column': cell_type_column,
                  'reference_source': reference_source, 'reference_age_column': reference_age_column,
                  'reference_donor_column': reference_donor_column,
                  'reference_batch_column': reference_batch_column,
                  'reference_cell_type_column': reference_cell_type_column, 'age_unit': age_unit,
                  'min_cells': min_cells, 'min_reference_cells': min_reference_cells,
                  'celltypes': celltypes, 'min_coverage': min_coverage, 'n_bootstrap': n_bootstrap,
                  'random_seed': int(random_seed)}
    maturity = dict(_registry.section(query, _registry.MATURITY))
    maturity[key_added] = {
        'parameters': {k: v for k, v in parameters.items() if v is not None},
        'obs_columns': obs_columns}
    _registry.set_field(query, _registry.MATURITY, maturity)
    if level == 'both':
        result['sample_level'] = {name: sample_result[name] for name in
                                  ('estimates', 'signatures', 'calibration', 'validation')}
    result['query'] = query

    # ---- condition column and summary tables
    def with_condition(estimates):
        out = estimates.copy()
        if condition_map is None:
            out['condition'] = out['sample'].astype(str)
            return out
        samples = out['sample'].astype(str)
        if not isinstance(condition, str):
            missing = sorted(set(samples) - set(condition_map.index))
            if missing:
                raise KeyError(f'condition has no label for samples {missing}')
        out['condition'] = samples.map(condition_map).to_numpy(dtype=object)
        return out

    result['estimates'] = with_condition(result['estimates'])
    if 'sample_level' in result:
        result['sample_level']['estimates'] = with_condition(result['sample_level']['estimates'])
    mapping_table = markers_table = None
    if similarity is not None:
        mapping_table = _mapping_table(similarity, cell_type_map, mapping_reason, support, lodo)
        if markers is not None:
            top1 = mapping_table.set_index('query_cell_type')['top1_ref_type'].to_dict()
            markers_table = _markers_table(markers, similarity, cell_type_map, top1)
    est = result['estimates']
    if 'age' not in est:
        result['summary'] = {'by_cell_type': None, 'overall': None,
                             'by_condition': None, 'by_condition_overall': None}
        result['mapping'] = mapping_table
        result['markers'] = markers_table
        result['sensitivity'] = None
        return result
    aged = est[est['age'].notna()]
    by_cell_type = (aged.groupby(['cell_type', 'reference_cell_type'])
                    .agg(n_units=('unit', 'size'), mean_age_days=('age', 'mean'),
                         sd_age_days=('age', 'std'), min_age_days=('age', 'min'),
                         max_age_days=('age', 'max'), mean_index=('index', 'mean'),
                         sd_index=('index', 'std'))
                    .round(2).reset_index())
    whole = (result['sample_level']['estimates'] if 'sample_level' in result
             else (est if level == 'sample' else None))
    overall = by_condition_overall = None
    if whole is not None:
        overall = (whole[['sample', 'condition', 'n_cells', 'index', 'age', 'age_low', 'age_high',
                          'extrapolated']].round(2).reset_index(drop=True))
        s = whole[whole['age'].notna()]
        by_condition_overall = (s.groupby('condition')
                                .agg(n_samples=('sample', 'nunique'), n_cells=('n_cells', 'sum'),
                                     mean_age_days=('age', 'mean'), sd_age_days=('age', 'std'),
                                     min_age_days=('age', 'min'), max_age_days=('age', 'max'),
                                     min_age_low=('age_low', 'min'), max_age_high=('age_high', 'max'),
                                     n_extrapolated=('extrapolated', 'sum'))
                                .assign(n_extrapolated=lambda d: d['n_extrapolated'].astype(int))
                                .round(2).reset_index())
    by_condition = (aged.groupby(['condition', 'cell_type', 'reference_cell_type'])
                    .agg(n_samples=('sample', 'nunique'), n_units=('unit', 'size'),
                         mean_age_days=('age', 'mean'), sd_age_days=('age', 'std'),
                         min_age_days=('age', 'min'), max_age_days=('age', 'max'),
                         mean_index=('index', 'mean'))
                    .round(2).reset_index())
    result['summary'] = {'by_cell_type': by_cell_type, 'overall': overall,
                         'by_condition': by_condition, 'by_condition_overall': by_condition_overall}
    result['mapping'] = mapping_table
    result['markers'] = markers_table
    result['sensitivity'] = None
    if sensitivity_exclude is not None:
        result['sensitivity'] = sample_clock_sensitivity(
            kept_data, reference=reference, cell_type_map=cell_type_map,
            exclude=sensitivity_exclude, condition=condition, sample_column=sample_column,
            cell_type_column=cell_type_column, source=source, reference_source=reference_source,
            reference_age_column=reference_age_column, reference_donor_column=reference_donor_column,
            reference_batch_column=reference_batch_column,
            reference_cell_type_column=reference_cell_type_column, age_unit=age_unit,
            min_cells=min_cells, min_reference_cells=min_reference_cells,
            min_coverage=min_coverage, n_bootstrap=n_bootstrap,
            random_seed=random_seed, key_added=f'{key_added}_sensitivity', baseline=result)
    return result


def _sensitivity_map(cell_type_map):
    """Validated ``{query cell type: reference cell type}`` mapping (non-empty, str keys/values)."""
    if not isinstance(cell_type_map, Mapping) or not cell_type_map:
        raise ValueError('cell_type_map must be a non-empty mapping of query to reference cell types')
    out = {}
    for key, value in cell_type_map.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError('cell_type_map keys and values must be strings')
        out[key] = value
    return out


def _sensitivity_exclude(exclude, mapping):
    """Set of cell type names to drop from ``mapping`` (``None`` drops nothing)."""
    if exclude is None:
        return set()
    if isinstance(exclude, str) or not isinstance(exclude, Iterable):
        raise ValueError('exclude must be an iterable of cell type names, not a string')
    names = list(exclude)
    unknown = sorted(str(name) for name in names if name not in mapping)
    if unknown:
        raise ValueError(f'exclude names not in cell_type_map: {", ".join(unknown)}')
    return set(names)


def _baseline_table(baseline):
    """Whole-sample estimates of a ``baseline`` result, one row per sample (``None`` if no baseline)."""
    if baseline is None:
        return None
    if not isinstance(baseline, Mapping) or 'estimates' not in baseline:
        raise ValueError("baseline must be a result dict with an 'estimates' table")
    table = baseline['estimates']
    if 'sample_level' in baseline:
        part = baseline['sample_level']
        if not isinstance(part, Mapping) or 'estimates' not in part:
            raise ValueError("baseline['sample_level'] must hold an 'estimates' table")
        table = part['estimates']
    if not isinstance(table, pd.DataFrame) or not {'sample', 'age'} <= set(table.columns):
        raise ValueError("baseline estimates must be a DataFrame with 'sample' and 'age' columns")
    if table['sample'].duplicated().any():
        raise ValueError('baseline estimates must have one row per sample; pass level="sample" or '
                         'level="both" results')
    return table


def _sensitivity_comparison(base, sens):
    """Baseline whole-sample ages beside the sensitivity ages, one row per shared sample."""
    left = pd.DataFrame({'sample': base['sample'].astype(str)})
    left['condition'] = (base['condition'].astype(str) if 'condition' in base
                         else left['sample'])
    for column in ('n_cells', 'age', 'age_low', 'age_high', 'extrapolated'):
        left[f'{column}_all_types'] = base[column].to_numpy()
    right = sens[['sample', 'n_cells', 'age', 'age_low', 'age_high', 'extrapolated']].copy()
    right['sample'] = right['sample'].astype(str)
    right = right.rename(columns={c: f'{c}_sensitivity' for c in
                                  ('n_cells', 'age', 'age_low', 'age_high', 'extrapolated')})
    merged = left.merge(right, on='sample', how='inner')
    merged['delta_age'] = (merged['age_sensitivity'] - merged['age_all_types']).round(2)
    for name, column in (('rank_all_types', 'age_all_types'),
                         ('rank_sensitivity', 'age_sensitivity')):
        ranks = merged[column].rank(ascending=False, method='min')
        merged[name] = ranks.astype(int) if ranks.notna().all() else ranks
    for column in ('age_all_types', 'age_low_all_types', 'age_high_all_types',
                   'age_sensitivity', 'age_low_sensitivity', 'age_high_sensitivity'):
        merged[column] = merged[column].round(2)
    columns = ['sample', 'condition', 'n_cells_all_types', 'age_all_types', 'age_low_all_types',
               'age_high_all_types', 'extrapolated_all_types', 'n_cells_sensitivity',
               'age_sensitivity', 'age_low_sensitivity', 'age_high_sensitivity',
               'extrapolated_sensitivity', 'delta_age', 'rank_all_types', 'rank_sensitivity']
    return merged[columns].reset_index(drop=True)


@sctidy_io
@single_threaded
def sample_clock_sensitivity(data, *, reference, cell_type_map, exclude=(),
                             condition=None, sample_column=None, cell_type_column=None,
                             source=None, reference_source=None, reference_age_column=None,
                             reference_donor_column=None, reference_batch_column=None,
                             reference_cell_type_column=None, age_unit='days',
                             min_cells=20, min_reference_cells=None, min_coverage=0.5,
                             n_bootstrap=200, random_seed=0,
                             key_added='maturity_sensitivity', baseline=None):
    """Whole-sample maturity clock refitted without one or more query cell types.

    Sensitivity check for ``estimate_maturity(..., level='sample')``: the query is restricted to
    the cells whose type is kept by ``cell_type_map`` minus ``exclude`` and the same whole-sample
    clock is fitted again on that subset, so the change in sample age shows how much each cell
    type drives the all-cell clock. Nothing is written to disk and the inputs are not modified
    (the fit runs on a copy of the subset); the result is the ``estimate_maturity`` dict of the
    subset plus ``warnings`` and, with a ``baseline``, a comparison table.

    Parameters
    ----------
    data : required
        Query ``AnnData`` or ``sctidy_object`` with counts.
    reference : required
        Reference ``AnnData`` or ``sctidy_object`` with counts and donor ages, or a reference
        bundle returned by ``read_reference``, as in ``estimate_maturity``.
    cell_type_map : required
        ``{query cell type: reference cell type}``; non-empty, string keys and values. Only query
        cells whose type is a key are kept; the mapping values do not affect the whole-sample fit.
    exclude : default ()
        Cell type names (keys of ``cell_type_map``) to drop, e.g. the dominant type; ``None`` drops
        nothing, a string is rejected, unknown names raise ``ValueError``.
    condition : default None
        Sample-level experimental condition labels, as in ``estimate_maturity`` (``None`` uses the
        sample ids, a mapping or ``Series`` maps samples, or an obs column name).
    sample_column : default None
        Query obs column of samples; ``None`` treats all cells as one sample.
    cell_type_column : default None
        Query obs column of cell types; required.
    source : default None
        Query counts (``'X'``, ``'raw'``, ``'layer:<key>'``); ``None`` takes the registered counts
        source.
    reference_source : default None
        Reference counts, as ``source``.
    reference_age_column : default None
        Reference obs column of donor ages; required with ``reference``.
    reference_donor_column : default None
        Reference obs column of donors; required with ``reference``.
    reference_batch_column : default None
        Reference obs column of datasets.
    reference_cell_type_column : default None
        Reference obs column of cell types.
    age_unit : default 'days'
        Unit of the ages (``'days'`` or ``'weeks'`` for week+day strings).
    min_cells : default 20
        Minimum cells per query unit.
    min_reference_cells : default None
        Minimum cells per reference unit; ``None`` uses ``min_cells``.
    min_coverage : default 0.5
        Minimum fraction of each signature stage's genes present.
    n_bootstrap : default 200
        Random gene sets per signature set for the index z-scores.
    random_seed : default 0
        Seed for the random gene sets.
    key_added : default 'maturity_sensitivity'
        Prefix of the obs columns of the result's ``query`` object and key in its
        ``uns['sctidy']``.
    baseline : default None
        Result dict of an earlier ``estimate_maturity`` call (``level='sample'`` or ``'both'``;
        ``sample_level['estimates']`` is used when present) with one row per sample; not modified.

    Returns
    -------
    dict of the ``estimate_maturity(..., level='sample')`` fit on the kept cells (``estimates``,
    ``signatures``, ``calibration``, ``validation``, ``consistency``, ``query``, ``summary``) plus
    ``warnings`` (strings ``'<Category>: <message>'``) and ``comparison`` (``None`` without
    ``baseline``; otherwise ``sample``, ``condition``, ``n_cells_all_types``, ``age_all_types``,
    ``age_low_all_types``, ``age_high_all_types``, ``extrapolated_all_types``,
    ``n_cells_sensitivity``, ``age_sensitivity``, ``age_low_sensitivity``,
    ``age_high_sensitivity``, ``extrapolated_sensitivity``, ``delta_age`` (sensitivity minus all
    types, rounded to 2 decimals), ``rank_all_types`` and ``rank_sensitivity`` (descending age
    ranks among the shared samples)).

    Examples
    --------
    >>> from sctidy.stats.maturity import estimate_maturity, sample_clock_sensitivity
    >>> base = estimate_maturity(query, reference=ref, sample_column='sample', cell_type_column='celltype', reference_age_column='pf_day', reference_donor_column='donor', reference_batch_column='dataset', reference_cell_type_column='cell_type', level='both')
    >>> sens = sample_clock_sensitivity(query, reference=ref, cell_type_map=cell_type_map, exclude=('DistalTubule',), sample_column='sample', cell_type_column='celltype', reference_age_column='pf_day', reference_donor_column='donor', reference_batch_column='dataset', reference_cell_type_column='cell_type', baseline=base)
    """
    from sctidy.core._reference import unpack_reference
    reference, _, _ = unpack_reference(reference)
    if reference is None:
        raise ValueError('reference is required')
    if cell_type_column is None:
        raise ValueError('cell_type_column is required')
    mapping = _sensitivity_map(cell_type_map)
    dropped = _sensitivity_exclude(exclude, mapping)
    effective = {k: v for k, v in mapping.items() if k not in dropped}
    if not effective:
        raise ValueError('cell_type_map has no cell type left after exclude')
    base = _baseline_table(baseline)
    _obs_column(data, cell_type_column, 'cell_type_column', required=True)
    labels = _labels(data.obs[cell_type_column], 'cell_type_column', allow_missing=False)
    sub = data[np.isin(labels, list(effective))].copy()
    if sub.n_obs == 0:
        raise ValueError('no query cells left after cell_type_map and exclude')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = estimate_maturity(
            sub, reference=reference, source=source, sample_column=sample_column,
            cell_type_column=cell_type_column, reference_source=reference_source,
            reference_age_column=reference_age_column, reference_donor_column=reference_donor_column,
            reference_batch_column=reference_batch_column,
            reference_cell_type_column=reference_cell_type_column, cell_type_map=None,
            level='sample', condition=condition, age_unit=age_unit, min_cells=min_cells,
            min_reference_cells=min_reference_cells, min_coverage=min_coverage,
            n_bootstrap=n_bootstrap, random_seed=random_seed, key_added=key_added)
    result['warnings'] = [f'{w.category.__name__}: {w.message}' for w in caught]
    result['comparison'] = None if base is None else _sensitivity_comparison(base, result['estimates'])
    return result


def _within_spearman(validation):
    """Mean Spearman of estimate vs age inside held-out groups with >= _MIN_BATCH_UNITS
    units and >= 3 distinct ages (ordering within a study); NaN when there is none."""
    values = [part['age_estimate'].corr(part['age'], method='spearman')
              for _, part in validation.groupby('held_out', sort=False)
              if len(part) >= _MIN_BATCH_UNITS and part['age'].nunique() >= 3]
    values = [v for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else np.nan


def _consistency(estimates):
    """Describe within-sample agreement between cell-type ages.

    In ``estimates``, ``age_low`` and ``age_high`` use the 90% split-conformal quantile
    of absolute held-out errors, not standard errors or independent confidence intervals.
    In ``pairs``, ``beyond_intervals`` flags absolute differences exceeding the sum of
    the two half-widths. If either width is nonfinite, the flag is ``None`` and does
    not contribute to ``n_pairs_beyond_intervals``.

    In ``samples``, only cell types with finite, positive ``age_high - age_low``
    contribute to the inverse-width weighted mean and SD. With no valid widths, ``age``
    is the unweighted mean of available ages. With fewer than two valid widths,
    ``age_weighted_sd`` is NaN. Flags and weights are descriptive, not significance tests.
    """
    usable = estimates[estimates['age'].notna()]
    pairs, samples = [], []
    for sample, part in usable.groupby('sample', sort=False):
        part = part.reset_index(drop=True)
        width = (part['age_high'] - part['age_low']).to_numpy(dtype=float)
        half = width / 2
        for a in range(len(part)):
            for b in range(a + 1, len(part)):
                difference = float(part['age'][b] - part['age'][a])
                pairs.append({'sample': sample, 'cell_type_1': part['cell_type'][a],
                              'cell_type_2': part['cell_type'][b], 'age_1': float(part['age'][a]),
                              'age_2': float(part['age'][b]), 'difference': difference,
                              'beyond_intervals': (bool(abs(difference) > half[a] + half[b])
                                                   if np.isfinite(half[a] + half[b]) else None)})
        ok = np.isfinite(width) & (width > 0)
        weights = 1 / width[ok]
        ages = part['age'].to_numpy(dtype=float)[ok]
        mean = float(weights @ ages / weights.sum()) if ok.any() else float(np.mean(part['age']))
        spread = float(np.sqrt(weights @ (ages - mean) ** 2 / weights.sum())) if ok.sum() > 1 else np.nan
        flags = [p['beyond_intervals'] for p in pairs if p['sample'] == sample]
        samples.append({'sample': sample, 'n_cell_types': len(part), 'age': mean,
                        'age_weighted_sd': spread,
                        'age_range': float(part['age'].max() - part['age'].min()),
                        'n_pairs_beyond_intervals': int(sum(bool(f) for f in flags))})
    if not pairs:
        return None
    return {'pairs': pd.DataFrame(pairs), 'samples': pd.DataFrame(samples)}
