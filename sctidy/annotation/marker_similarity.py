"""Descriptive pairwise marker similarity; no inference or annotation."""
import numbers as _numbers

import numpy as _np
import pandas as _pd
from scipy.stats import spearmanr as _spearmanr
from sctidy.core._threads import single_threaded
from sctidy.core._api_utils import check_retired_stat_columns
from sctidy.core._boundary import sctidy_io

# Conservative work/output estimates, not hard process RSS limits.
_MAX_INPUT_ROWS = 1_000_000
_MAX_PAIRS = 100_000
_MAX_ESTIMATED_MIB = 512
# Same names as find_all_markers(route='seurat') output, so its table can be passed directly.
_COLUMNS = ['cluster', 'gene_id', 'adjusted_p_value', 'pct_1', 'pct_2', 'avg_log2_fc']
_STAT_COLUMNS = ['query', 'reference', 'query_size', 'reference_size',
                 'intersection', 'union', 'top_intersection', 'spearman',
                 'weighted_reason', 'jaccard_reason', 'jaccard_raw',
                 'weighted_raw', 'top_match_raw', 'jaccard', 'weighted',
                 'top_match', 'composite_score']


def _real(value, name, lower=0, upper=1):
    if (isinstance(value, (bool, _np.bool_)) or
            not isinstance(value, _numbers.Real) or not _np.isfinite(value) or
            not lower <= value <= upper):
        raise ValueError(f'{name} must be a finite real in [{lower}, {upper}]')
    return float(value)


def _ids(values, name):
    if any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError(f'{name} must contain nonempty string IDs (no missing IDs)')


def _prepare(table, side, background, cutoff, fraction):
    _ids(table['cluster'], f'{side}.cluster')
    _ids(table['gene_id'], f'{side}.gene_id')
    if table.duplicated(['cluster', 'gene_id']).any():
        raise ValueError(f'{side}: duplicate cluster-gene_id keys')
    data = table[_COLUMNS].copy().reset_index(drop=True)
    missing = _np.zeros(len(data), dtype=bool)
    for column in _COLUMNS[2:]:
        values = []
        for value in data[column]:
            if isinstance(value, (bool, _np.bool_, complex, _np.complexfloating)):
                raise ValueError(f'{side}.{column}: bool/complex not permitted')
            if not _pd.api.types.is_scalar(value):
                raise ValueError(f'{side}.{column}: expected scalar numeric values')
            if _pd.isna(value):
                values.append(_np.nan)
                continue
            if not isinstance(value, _numbers.Real) or not _np.isfinite(value):
                raise ValueError(f'{side}.{column}: expected finite real or NA')
            if column != 'avg_log2_fc' and not 0 <= value <= 1:
                raise ValueError(f'{side}.{column}: expected values in [0, 1]')
            values.append(float(value))
        data[column] = values
        missing |= data[column].isna().to_numpy()
    in_background = data.gene_id.isin(background).to_numpy()
    padj_pass = (data.adjusted_p_value < cutoff).to_numpy()
    fraction_pass = (data.pct_1 > fraction).to_numpy()
    selected = in_background & ~missing & padj_pass & fraction_pass
    reasons = []
    for i in range(len(data)):
        flags = []
        if not in_background[i]:
            flags.append('outside_background')
        for column in _COLUMNS[2:]:
            if _pd.isna(data.at[i, column]):
                flags.append(f'missing_{column}')
        if not _pd.isna(data.at[i, 'adjusted_p_value']) and not padj_pass[i]:
            flags.append('adjusted_p_value_not_below_cutoff')
        if not _pd.isna(data.at[i, 'pct_1']) and not fraction_pass[i]:
            flags.append('fraction_not_above_minimum')
        reasons.append(';'.join(flags) if flags else 'included')
    support = data[['cluster', 'gene_id']].copy()
    support.insert(0, 'side', side)
    support.insert(1, 'row_position', _np.arange(len(data)))
    support['in_background'] = in_background
    support['included'] = selected
    support['reason'] = reasons
    groups = {}
    counts = []
    for group, original in data.groupby('cluster', sort=False, observed=True):
        kept = original.loc[selected[original.index]].copy()
        kept['specificity'] = (kept.pct_1 - kept.pct_2).abs()
        groups[group] = kept.set_index('gene_id')
        counts.append({'side': side, 'cluster': group, 'raw_count': len(original),
                       'background_count': int(in_background[original.index].sum()),
                       'filtered_count': len(kept)})
    return groups, support, counts


@sctidy_io
@single_threaded
def compare_marker_sets(query, reference, *, background, adjusted_p_value_cutoff=0.01,
                        min_fraction=0.25, top_n=10, min_shared_genes=3):
    """Compare canonical marker tables against caller-declared common tested genes.

    Returns statistics, per-row support, parameters and diagnostics. Filtering is
    strict; missing numeric rows are excluded, never zero-filled. All input groups
    survive filtering. Scores are descriptive, not automatic cell annotations.
    See docs/MARKER_SIMILARITY.md for formulas, budgets and numerical boundaries.

    Parameters
    ----------
    query : required
        DataFrame with unique columns ``cluster``, ``gene_id``, ``adjusted_p_value``, ``pct_1``,
        ``pct_2``, ``avg_log2_fc`` (the ``find_all_markers(route='seurat')`` output columns, so its
        table can be passed directly); duplicate cluster-gene_id keys are rejected.
    reference : required
        DataFrame with the same canonical columns as ``query``.
    background : required
        Non-empty sized collection of string gene IDs tested in both marker runs (not a single
        string, dict or generator); exact matching, not verified by the function.
    adjusted_p_value_cutoff : default 0.01
        Real in [0, 1]; a row is kept only if ``adjusted_p_value`` is strictly below it.
    min_fraction : default 0.25
        Real in [0, 1]; a row is kept only if ``pct_1`` is strictly above it.
    top_n : default 10
        Positive integer; number of top markers per group (by ``abs(pct_1 - pct_2)``, stable order)
        used for ``top_match``, which is divided by this fixed value.
    min_shared_genes : default 3
        Positive integer; the minimum number of shared genes needed for ``weighted``. Below it,
        ``weighted`` is 0 and ``spearman`` is NaN (the R helper's behaviour). A non-finite
        correlation on the shared genes also gives ``weighted`` 0, while ``spearman`` stays NaN.

    Returns
    -------
    ``dict`` with ``'statistics'`` (one row per query-reference pair: sizes, ``intersection``,
    ``union``, ``top_intersection``, ``spearman``, reasons, raw and 3-decimal
    ``jaccard``/``weighted``/``top_match``, and ``composite_score``, sorted by composite within
    each query group), ``'support'`` (per input row: side, position, inclusion flag and exclusion
    reason), ``'parameters'`` (thresholds and formula notes) and ``'diagnostics'``
    (``group_counts``, ``pairs``, estimated working MiB and budgets). ``composite_score`` is an
    equal-weight ranking heuristic, not a calibrated probability or an inferential statistic: round
    each component to three decimal places, then round their mean to three decimal places, and
    report all three components alongside the score.

    Examples
    --------
    >>> from sctidy.annotation.marker_similarity import compare_marker_sets
    >>> similarity = compare_marker_sets(markers, reference_markers, background=list(adata.var_names), top_n=10)
    """
    cutoff = _real(adjusted_p_value_cutoff, 'adjusted_p_value_cutoff')
    fraction = _real(min_fraction, 'min_fraction')
    if isinstance(top_n, (bool, _np.bool_)) or not isinstance(top_n, _numbers.Integral) or top_n < 1:
        raise ValueError('top_n must be a positive integer')
    top_n = int(top_n)
    if (isinstance(min_shared_genes, (bool, _np.bool_)) or
            not isinstance(min_shared_genes, _numbers.Integral) or min_shared_genes < 1):
        raise ValueError('min_shared_genes must be a positive integer')
    min_shared_genes = int(min_shared_genes)
    for name, table in [('query', query), ('reference', reference)]:
        if not isinstance(table, _pd.DataFrame):
            raise TypeError(f'{name} must be a pandas DataFrame')
        if not table.columns.is_unique or not set(_COLUMNS) <= set(table.columns):
            check_retired_stat_columns(table, name)
            raise ValueError(f'{name} requires unique canonical columns: {_COLUMNS}')
    input_rows = len(query) + len(reference)
    if input_rows > _MAX_INPUT_ROWS:
        raise ValueError('input row budget exceeded before materialization')
    # Inspect IDs and pair count before copying tables or creating Cartesian rows.
    for table in (query, reference):
        _ids(table.cluster, 'cluster')
    pairs = query.cluster.nunique() * reference.cluster.nunique()
    estimated_bytes = int((query[_COLUMNS].memory_usage(deep=True).sum() +
                           reference[_COLUMNS].memory_usage(deep=True).sum()) * 4 +
                          input_rows * 512 + pairs * 2048)
    estimated_mib = estimated_bytes / 2**20
    if pairs > _MAX_PAIRS or estimated_mib > _MAX_ESTIMATED_MIB:
        raise ValueError('pair/output estimated MiB budget exceeded before materialization')
    if isinstance(background, (str, bytes, dict)):
        raise TypeError('background must be an explicit finite collection of gene IDs')
    try:
        if len(background) > _MAX_INPUT_ROWS:
            raise ValueError('background size budget exceeded')
    except TypeError as exc:
        raise TypeError('background must be a sized collection, not a generator') from exc
    _ids(background, 'background')
    bg = set(background)
    if not bg:
        raise ValueError('background must not be empty')
    qgroups, qsupport, qcounts = _prepare(query, 'query', bg, cutoff, fraction)
    rgroups, rsupport, rcounts = _prepare(reference, 'reference', bg, cutoff, fraction)
    qtops = {g: set(t.sort_values('specificity', ascending=False, kind='stable').head(top_n).index)
             for g, t in qgroups.items()}
    rtops = {g: set(t.sort_values('specificity', ascending=False, kind='stable').head(top_n).index)
             for g, t in rgroups.items()}
    rows = []
    for qname, q in qgroups.items():
        block = []
        for rname, r in rgroups.items():
            common = q.index.intersection(r.index, sort=False)
            nq, nr, nc = len(q), len(r), len(common)
            union = nq + nr - nc
            jaccard = nc / union if union else _np.nan
            rho = _np.nan
            if nc < min_shared_genes:
                weighted, reason = 0.0, 'shared_below_minimum'
            else:
                x, y = q.loc[common, 'avg_log2_fc'], r.loc[common, 'avg_log2_fc']
                if x.nunique() == 1 or y.nunique() == 1:
                    # R's cor() is NA on a constant vector; the helper leaves weighted at 0.
                    weighted, reason = 0.0, 'constant_common_log2fc'
                else:
                    rho = float(_spearmanr(x.to_numpy(), y.to_numpy()).statistic)
                    if _np.isfinite(rho):
                        weighted, reason = rho * nc / min(nq, nr), 'defined'
                    else:
                        weighted, reason = 0.0, 'nonfinite_correlation'
            ntop = len(qtops[qname] & rtops[rname])
            top = ntop / top_n
            rounded = _np.round([jaccard, weighted, top], 3)
            composite = float(_np.round(rounded.mean(), 3))
            block.append([qname, rname, nq, nr, nc, union, ntop, rho, reason,
                          'defined' if union else 'both_empty', jaccard, weighted,
                          top, *rounded, composite])
        # Python's stable sort preserves reference input order for tied scores.
        block.sort(key=lambda row: (bool(_np.isnan(row[-1])),
                                    -row[-1] if not _np.isnan(row[-1]) else 0))
        rows.extend(block)
    return {
        'statistics': _pd.DataFrame(rows, columns=_STAT_COLUMNS),
        'support': _pd.concat([qsupport, rsupport], ignore_index=True),
        'parameters': {
            'adjusted_p_value_cutoff': cutoff, 'min_fraction': fraction, 'top_n': top_n,
            'min_shared_genes': min_shared_genes,
            'background_size': len(bg),
            'background_declaration': 'caller-supplied common tested genes; exact IDs; not verified',
            'filter': 'background & complete_numeric & adjusted_p_value < cutoff & pct_1 > minimum',
            'jaccard': 'intersection / union; both empty = NaN',
            'weighted': ('Spearman(avg_log2_fc joined by gene_id) * common / min(size); '
                         'common < min_shared_genes = 0; non-finite rho = 0 (spearman stays NaN)'),
            'top_match': 'stable descending abs(pct_1-pct_2); intersection / top_n',
            'rounding': 'numpy ties-to-even: components 3 decimals, then mean 3 decimals; no NA removal',
            'direction': 'signed avg_log2_fc, including zero and negative values',
            'interpretation': 'descriptive similarity only; no p-value or automatic annotation',
        },
        'diagnostics': {
            'group_counts': _pd.DataFrame(qcounts + rcounts, columns=[
                'side', 'cluster', 'raw_count', 'background_count', 'filtered_count']),
            'pairs': int(pairs), 'estimated_working_mib': estimated_mib,
            'budget': {'max_input_rows': _MAX_INPUT_ROWS, 'max_pairs': _MAX_PAIRS,
                       'max_estimated_mib': _MAX_ESTIMATED_MIB,
                       'meaning': 'MiB preflight estimate, not hard RSS; excludes unrelated metadata'},
        },
    }
