"""Sample composition, pseudobulk counts and descriptive design diagnostics."""
from copy import deepcopy

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core.single_cell import _validate, _ids, _input_table, _table
from sctidy._utils.tidy_table import _copy_metadata
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core.plot_data import _plot_data_decorator as plot_data
from sctidy._utils.typing import Data
from sctidy._utils.checks import _column, _strings
from sctidy.core._adata_utils import _counts

_RESERVED = {'group', 'n_cells', 'n_total', 'n_labeled', 'n_missing',
             'denominator_n', 'proportion', 'included', 'pseudobulk_id'}


def _levels(series, observed=False):
    if isinstance(series.dtype, pd.CategoricalDtype):
        if observed:
            series = series.cat.remove_unused_categories()
        return series.cat.categories.tolist()
    return list(pd.unique(series.dropna()))


def _factor_levels(series):
    # Level order of R's factor(): declared categories (observed only), otherwise sorted strings
    # (code-point order, R's order in the C locale). The first level is the baseline.
    if isinstance(series.dtype, pd.CategoricalDtype):
        return _levels(series, observed=True)
    return sorted(pd.unique(series.dropna()))


def _support(adata, sample_key, groupby, samples, groups, missing):
    _validate(adata)
    if missing not in ('error', 'drop'):
        raise ValueError("missing must be 'error' or 'drop' (groupby only)")
    sample = _column(adata.obs, sample_key)
    group = _column(adata.obs, groupby)
    _strings(sample, sample_key)
    _strings(group, groupby, allow_na=missing == 'drop')
    if samples is None:
        frame = pd.DataFrame({'sample_id': pd.unique(sample)})
    else:
        frame = _input_table(samples).reset_index(drop=True)
        _ids(_column(frame, 'sample_id'), 'sample_id')
        if set(frame.columns) & _RESERVED:
            raise ValueError('sample covariates collide with reserved output columns')
        if not sample.isin(frame.sample_id).all():
            raise ValueError('samples table must cover every obs sample; unknown obs samples')
    known = _levels(group)
    selected = known if groups is None else _ids(groups, 'groups').tolist()
    if groups is not None and not set(selected).issubset(known):
        raise ValueError('unknown groups; only observed or categorical declared groups are selectable')
    ns, ng = len(frame), len(selected)
    si = pd.Index(frame.sample_id).get_indexer(sample)
    gi = pd.Index(selected).get_indexer(group)
    total = np.bincount(si, minlength=ns).astype(np.int64)
    labeled = np.bincount(si[group.notna().to_numpy()], minlength=ns).astype(np.int64)
    valid = gi >= 0
    positions = np.flatnonzero(valid)
    support_rows = si[positions] * ng + gi[positions]
    cells = np.bincount(support_rows, minlength=ns * ng).astype(np.int64)
    support = _copy_metadata(frame.iloc[np.repeat(np.arange(ns), ng)].reset_index(drop=True))
    group_values = np.tile(np.asarray(selected, dtype=object), ns)
    if isinstance(group.dtype, pd.CategoricalDtype):
        support['group'] = pd.Categorical(group_values, categories=known, ordered=group.cat.ordered)
    else:
        support['group'] = group_values
    support['n_cells'] = cells
    for name, values in [('n_total', total), ('n_labeled', labeled), ('n_missing', total - labeled)]:
        support[name] = np.repeat(values, ng)
    return support, positions, support_rows


@plot_data
@sctidy_io(wrap='input')
@single_threaded
def summarize_composition(adata, *, sample_column, groupby, samples=None, groups=None,
                          denominator='all', missing='error'):
    """Complete sample × selected-group table; selection never changes denominators.

    Empty samples have undefined (NaN) proportions; absent groups in measured
    samples have valid zero. missing='drop' drops only NA group labels, not cells
    from n_total. pandas preserves categorical ordered flags/nullable dtypes.

    Parameters
    ----------
    adata : required
        AnnData or ``sctidy_object``.
    sample_column : required
        ``obs`` column of nonempty string sample IDs (no missing values).
    groupby : required
        ``obs`` column of nonempty string group labels (e.g. cell types).
    samples : default None
        Optional DataFrame with a ``sample_id`` column covering every ``obs`` sample (may add
        samples and covariate columns, which are carried to the output; reserved output names are
        rejected). ``None`` uses the observed samples.
    groups : default None
        Optional list of observed (or declared categorical) groups to report; ``None`` reports all.
    denominator : default 'all'
        ``'all'`` divides by all cells of the sample; ``'labeled'`` divides by cells with a
        nonmissing group label.
    missing : default 'error'
        ``'error'`` rejects missing group labels; ``'drop'`` ignores missing group labels (cells
        stay in ``n_total``).

    Returns
    -------
    DataFrame with one row per sample x group: sample columns (``sample_id`` plus any covariates),
    ``group``, ``n_cells``, ``n_total``, ``n_labeled``, ``n_missing``, ``denominator_n``,
    ``proportion``. For a user call it is a ``sctidy_plot_dict`` or ``sctidy_plot_table`` (see
    ``sctidy.core.plot_data``) drawn with ``.plot_composition()``.

    Examples
    --------
    >>> from sctidy.stats.sample_analysis import summarize_composition
    >>> composition = summarize_composition(adata, sample_column='sample', groupby='celltype', denominator='all')
    """
    if denominator not in ('all', 'labeled'):
        raise ValueError("denominator must be 'all' or 'labeled'")
    support, _, _ = _support(adata, sample_column, groupby, samples, groups, missing)
    support['denominator_n'] = support['n_total' if denominator == 'all' else 'n_labeled']
    support['proportion'] = support.n_cells / support.denominator_n.replace(0, np.nan)
    return _table(support)


@sctidy_io(wrap='input')
@single_threaded
def aggregate_pseudobulk(adata: Data, *, sample_column, groupby, source, samples=None,
                         groups=None, min_cells=1, missing='error') -> Data:
    """Sum declared counts into CSR int64 X; never average or normalize.

    Audit path: pb.uns['sctidy']['pseudobulk']['support'] (pandas DataFrame).
    Excluded pseudobulk_id is categorical missing (h5ad-safe without changing
    AnnData string settings). No empty/under-threshold pseudo-observations.

    Parameters
    ----------
    adata : required
        In-memory AnnData or ``sctidy_object``.
    sample_column : required
        ``obs`` column of nonempty string sample IDs.
    groupby : required
        ``obs`` column of nonempty string group labels.
    source : required
        Count source: ``'X'``, ``'layer:<key>'`` or ``'raw'``; must be finite nonnegative integers
        representable in int64.
    samples : default None
        Optional DataFrame with ``sample_id`` covering every ``obs`` sample; its columns become
        pseudobulk ``obs`` covariates.
    groups : default None
        Optional list of groups to aggregate; ``None`` uses all.
    min_cells : default 1
        Positive integer minimum number of cells for a sample x group to be included.
    missing : default 'error'
        ``'error'`` rejects missing group labels; ``'drop'`` ignores those cells.

    Returns
    -------
    AnnData (``sctidy_object`` for a ``sctidy_object`` input) with one observation per included
    sample x group (IDs ``pb000001``, ...), ``obs`` with sample covariates, ``group`` and support
    counts, source ``var``, and ``uns['sctidy']['pseudobulk']`` recording parameters and the full
    ``support`` table (including excluded combinations).

    Examples
    --------
    >>> from sctidy.stats.sample_analysis import aggregate_pseudobulk
    >>> pseudobulk = aggregate_pseudobulk(adata, sample_column='sample', groupby='celltype', source='layer:counts', samples=sample_table, min_cells=10)
    """
    if isinstance(min_cells, (bool, np.bool_)) or not isinstance(min_cells, (int, np.integer)) or min_cells < 1:
        raise ValueError('min_cells must be a positive non-bool integer')
    support, positions, support_rows = _support(adata, sample_column, groupby, samples, groups, missing)
    # Sparse multiplication allocates the output. Never modify the input CSR.
    counts, var = _counts(adata, source, copy=False)
    included = support.n_cells.to_numpy() >= min_cells
    if not included.any():
        raise ValueError('no sample-group combinations meet min_cells')
    support['included'] = included
    ids = [f'pb{i + 1:06d}' for i in range(int(included.sum()))]
    audit_ids = np.full(len(support), None, dtype=object)
    audit_ids[included] = ids
    support['pseudobulk_id'] = pd.Categorical(audit_ids, categories=ids)
    mapping = np.full(len(support), -1, dtype=np.int64)
    mapping[included] = np.arange(len(ids))
    rows = mapping[support_rows]
    keep = rows >= 0
    indicator = sparse.csr_matrix((np.ones(keep.sum(), dtype=np.int64),
                                   (rows[keep], positions[keep])), shape=(len(ids), adata.n_obs))
    obs = _copy_metadata(support.loc[included].drop(columns=['included', 'pseudobulk_id']).reset_index(drop=True))
    obs.index = pd.Index(ids)
    pb = ad.AnnData(X=(indicator @ counts).tocsr(), obs=obs, var=var)
    pb.uns['sctidy'] = {'data_type': 'bulk', 'value_type': 'counts', 'pseudobulk': {
        'source': source, 'sample_column': sample_column, 'groupby': groupby,
        'min_cells': int(min_cells), 'missing': missing, 'support': support,
    }}
    return pb


@sctidy_io
@single_threaded
def check_sample_design(samples, *, condition, biological_unit, sample_column='sample_id',
                        categorical_covariates=None, numeric_covariates=None,
                        pair_column=None, reference=None):
    """Descriptive design diagnostics only; full_rank is NOT permission for DE.

    Columns follow R's model.matrix(~ covariates + pair + condition): intercept,
    categorical covariates and the optional pair fixed effect, numeric
    covariates, then the reference-coded condition last. Factor levels are
    ordered as R's factor() orders them (declared categories, otherwise sorted
    strings) and the first level is the baseline. Biological units are never
    inferred from cells or automatically added as fixed effects. Schema errors raise; insufficient
    replication/confounding returns diagnostics without deleting rows.

    Parameters
    ----------
    samples : required
        Sample-level DataFrame.
    condition : required
        Column of nonempty string condition labels.
    biological_unit : required
        Column of nonempty string biological unit (e.g. donor) IDs; never inferred or added as a
        fixed effect.
    sample_column : default 'sample_id'
        Column of unique nonempty string sample IDs; used as the design-matrix index.
    categorical_covariates : default None
        List of string covariate columns, dummy-coded against their first level (category order,
        otherwise sorted).
    numeric_covariates : default None
        List of finite real numeric covariate columns.
    pair_column : default None
        Optional string column identifying pairs; added as a categorical fixed effect and checked
        for incomplete pairs.
    reference : default None
        Observed condition level used as reference; ``None`` uses the first level (category order,
        otherwise sorted).

    Returns
    -------
    dict with ``condition_summary`` (``condition``, ``n_samples``, ``n_biological_units``),
    ``design_matrix`` (DataFrame indexed by sample ID), ``diagnostics`` (``issue``, ``severity``,
    ``message``) and ``design_info`` (``n_samples``, ``n_units``, ``n_columns``, ``rank``,
    ``residual_df``, ``full_rank``, ``reference``).

    Examples
    --------
    >>> from sctidy.stats.sample_analysis import check_sample_design
    >>> design_check = check_sample_design(sample_table, condition='condition', biological_unit='donor', reference='control')
    """
    frame = _input_table(samples).reset_index(drop=True)
    ids = _ids(_column(frame, sample_column), sample_column)
    if not len(ids):
        raise ValueError('samples cannot be empty')
    _strings(_column(frame, biological_unit), biological_unit)
    _strings(_column(frame, condition), condition)
    cats = [] if categorical_covariates is None else _ids(categorical_covariates, 'categorical_covariates').tolist()
    nums = [] if numeric_covariates is None else _ids(numeric_covariates, 'numeric_covariates').tolist()
    if condition in cats + nums or set(cats) & set(nums):
        raise ValueError('covariates conflict with condition or cross types')
    if pair_column is not None:
        _strings(_column(frame, pair_column), pair_column)
        if pair_column == condition or pair_column in nums:
            raise ValueError('pair_column conflicts with condition/numeric covariates')
        if pair_column not in cats:
            cats.append(pair_column)
    for name in cats:
        _strings(_column(frame, name), name)
    for name in nums:
        col = _column(frame, name)
        if (not pd.api.types.is_numeric_dtype(col.dtype) or pd.api.types.is_bool_dtype(col.dtype)
                or pd.api.types.is_complex_dtype(col.dtype) or col.isna().any()
                or not np.isfinite(col.to_numpy(dtype=float)).all()):
            raise ValueError(f'{name} must contain finite real non-bool numeric values')
    levels = _factor_levels(frame[condition])
    if reference is None:
        reference = levels[0]
    if not isinstance(reference, str) or reference not in levels:
        raise ValueError('reference must be an observed condition level')
    columns = {'intercept': np.ones(len(frame), dtype=float)}

    def add(name, values):
        if name in columns:
            raise ValueError(f'design column name collision: {name}')
        columns[name] = values

    for name in cats:
        for level in _factor_levels(frame[name])[1:]:
            add(f'{name}[{level}]', (frame[name] == level).to_numpy(dtype=float))
    for name in nums:
        add(name, frame[name].to_numpy(dtype=float))
    # The condition comes last, as in DESeq2's ~ covariates + condition.
    for level in levels:
        if level != reference:
            add(f'{condition}[{level}]', (frame[condition] == level).to_numpy(dtype=float))
    design = pd.DataFrame(columns, index=ids)
    rank = int(np.linalg.matrix_rank(design.to_numpy()))
    residual = len(frame) - rank
    summary = pd.DataFrame([{'condition': level, 'n_samples': int((frame[condition] == level).sum()),
                             'n_biological_units': frame.loc[frame[condition] == level, biological_unit].nunique()}
                            for level in levels])
    issues = []

    def issue(code, message, severity='warning'):
        issues.append({'issue': code, 'severity': severity, 'message': message})

    if len(levels) == 1:
        issue('single_condition', 'Only one observed condition; no condition contrast is constructed.')
    for row in summary.itertuples():
        if row.n_biological_units < 2:
            issue('insufficient_units', f'{row.condition!r}: fewer than 2 independent biological units.')
    if frame[biological_unit].duplicated().any():
        issue('repeated_biological_units', 'Repeated biological units: cells/multiple libraries do not add independent replicates.')
    if rank < design.shape[1]:
        issue('rank_deficient', 'Constructed design matrix columns are linearly dependent (rank deficiency/confounding); no specific effect estimability is inferred.')
    if residual <= 0:
        issue('no_residual_df', 'Constructed design has residual_df <= 0.')
    if pair_column is not None:
        for pair, part in frame.groupby(pair_column, observed=True, sort=False):
            absent = [level for level in levels if level not in set(part[condition])]
            if absent:
                issue('incomplete_pair', f'Pair {pair!r} lacks observed conditions: {absent!r}.')
        if frame.duplicated([pair_column, condition]).any():
            issue('multiple_samples_per_pair_condition', 'Multiple samples per pair × condition; technical replication/repeated measurement structure is not inferred.')
    elif frame.groupby(biological_unit, observed=True)[condition].nunique().gt(1).any():
        issue('unit_crosses_conditions', 'Biological unit spans conditions without pair_column; specify pairing/repeated-measure design explicitly.')
    return {'condition_summary': summary, 'design_matrix': design,
            'diagnostics': pd.DataFrame(issues, columns=['issue', 'severity', 'message']),
            'design_info': {'n_samples': len(frame), 'n_units': frame[biological_unit].nunique(),
                            'n_columns': design.shape[1], 'rank': rank, 'residual_df': residual,
                            'full_rank': rank == design.shape[1], 'reference': reference}}


_DIAGNOSTIC_KEYS = {
    'summarize_marker_consistency': ['cluster', 'gene_id'],
    'run_sample_differential_abundance': ['group'],
    'run_pseudobulk_de': ['feature_id'],
    'summarize_cluster_transitions': ['source', 'target', 'measure'],
    'compare_score_conditions': ['pathway'],
    'compare_spatial_neighborhoods': ['type_a', 'type_b'],
}


def _unit_evidence(table, name, cutoff):
    """Reduce a complete deletion table without concatenating feature matrices."""
    if not isinstance(table, pd.DataFrame) or table.empty or not table.columns.is_unique:
        raise ValueError(f'{name}: expected a nonempty leave_one_out table with unique columns')
    record = table.attrs.get('audit', {})
    if not isinstance(record, dict):
        raise ValueError(f'{name}: invalid scTidy audit record')
    function = record.get('function')
    keys = _DIAGNOSTIC_KEYS.get(function)
    if not keys or record.get('schema_version') != 1:
        raise ValueError(f'{name}: missing or unsupported scTidy audit record')
    column = record.get('unit_column')
    if not column or column != table.attrs.get('unit_column') or record.get('effect') != table.attrs.get('effect'):
        raise ValueError(f'{name}: inconsistent unit or effect metadata')
    edge = function == 'summarize_cluster_transitions'
    required = ['omitted_unit', 'full_effect', 'effect_without_unit', 'effect_change', *keys]
    if not set(required).issubset(table) or table[['omitted_unit', *keys]].isna().any().any():
        raise ValueError(f'{name}: invalid diagnostic schema or missing identifiers')
    axis = ['omitted_unit', *keys]
    support = record['support']
    n_units = table.omitted_unit.nunique()
    if (len(table) != support['n_comparisons'] or n_units != support['n_units']
            or table.duplicated(axis).any() or len(table[keys].drop_duplicates()) * n_units != len(table)):
        raise ValueError(f'{name}: expected a complete unit-by-target grid without duplicates')

    full = table.full_effect.to_numpy(dtype=float)
    reduced = table.effect_without_unit.to_numpy(dtype=float)
    comparable = np.isfinite(full) & np.isfinite(reduced)
    delta = reduced - full
    if not np.array_equal(delta, table.effect_change.to_numpy(dtype=float), equal_nan=True):
        raise ValueError(f'{name}: inconsistent effect_change')
    if edge:
        # Count the loss of each directed proportion only if its denominator survives.
        event = comparable & (full > 0) & (reduced == 0)
        kind = 'lost_proportion'
    else:
        tol = record['zero_tolerance']
        event = ((full > tol) & (reduced < -tol)) | ((full < -tol) & (reduced > tol))
        event &= comparable
        kind = 'direction_reversed'
    flagged = event & (np.abs(delta) >= cutoff)
    unit = table.omitted_unit.to_numpy()
    rows = pd.DataFrame(dict(omitted_unit=unit, comparable=comparable, flagged=flagged,
                             magnitude=np.where(comparable, np.abs(delta), np.nan)))
    detail = rows.groupby('omitted_unit', sort=False, observed=True).agg(
        n_targets=('comparable', 'size'), n_comparable=('comparable', 'sum'),
        n_flagged=('flagged', 'sum'), max_abs_change=('magnitude', 'max'))
    detail['n_unavailable'] = detail.n_targets - detail.n_comparable
    positions = np.flatnonzero(flagged)
    events = pd.DataFrame(dict(analysis=name, omitted_unit=unit[positions], event=kind,
                               row_position=positions, effect_change=delta[positions]))
    return detail, events, record


def _panel_scores(report, results, scales):
    """Compare the two strongest distinct methods and fingerprint the tested panel."""
    from collections.abc import Mapping
    from hashlib import sha256
    from numbers import Real

    if not isinstance(scales, Mapping) or set(scales) != set(results) or any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, Real)
            or not np.isfinite(v) or v <= 0 for v in scales.values()):
        raise ValueError('scales must give a finite positive scale for every analysis')
    summary, detail, events = report['summary'], report['detail'], report['events']
    comparable = summary.n_comparable_methods.ge(2).to_numpy()
    if not comparable.any():
        raise ValueError('the panel needs a unit with at least two comparable methods')
    records = summary.attrs['audit']['inputs']
    panel = {}
    for name, result in results.items():
        record = records[name]
        table = result['leave_one_out'] if isinstance(result, Mapping) else result
        targets = table[_DIAGNOSTIC_KEYS[record['function']]].drop_duplicates()
        hashes = pd.util.hash_pandas_object(targets, index=False).to_numpy()
        panel[name] = {key: record[key] for key in ('function', 'source', 'parameters',
                                                   'unit_column', 'effect', 'sctidy_version')}
        panel[name]['targets'] = sha256(np.sort(hashes).astype('<u8').tobytes()).hexdigest()
    # Retain overlap and support counts without requiring identical donor labels across draws.
    coverage = detail.pivot(index='omitted_unit', columns='analysis', values='n_comparable')
    support = pd.util.hash_pandas_object(coverage.fillna(-1).astype('int64'), index=False)
    signature = dict(analyses=panel, coverage=sha256(np.sort(support).astype('<u8').tobytes()).hexdigest())
    methods = {name: record['function'] for name, record in records.items()}
    codes, distinct = pd.factorize(pd.Series(methods))
    scores = np.zeros((len(summary), len(distinct)))
    units = pd.Index(summary.omitted_unit).get_indexer(events.omitted_unit)
    columns = events.analysis.map(dict(zip(methods, codes))).to_numpy(dtype=int)
    with np.errstate(over='ignore'):
        magnitude = events.effect_change.abs().to_numpy() / events.analysis.map(scales).to_numpy(float)
    if not np.isfinite(magnitude).all():
        raise ValueError('scales produced a nonfinite event magnitude')
    np.maximum.at(scores, (units, columns), magnitude)
    joint = np.partition(scores, -2, axis=1)[:, -2]
    joint[~comparable] = np.nan
    return joint, signature


def _reference_digest(maxima, metadata):
    import json
    from hashlib import sha256

    digest = sha256(json.dumps(metadata, sort_keys=True, allow_nan=False).encode())
    digest.update(np.asarray(maxima, dtype='<f8').tobytes())
    return digest.hexdigest()


@sctidy_io
@single_threaded
def calibrate_unit_sensitivity(controls, *, scales, unit_columns=None):
    """Build a reusable reference from independent control panels.

    Parameters
    ----------
    controls : required
        Nonempty iterable of independent control result mappings in the format accepted by
        ``summarize_unit_sensitivity``. Match the joint distribution of all analyses under the
        control scenario.
    scales : required
        Mapping of every analysis name to a positive finite change in its own units. Divide
        absolute event changes by these prespecified scales.
    unit_columns : default None
        Optional mapping confirming a shared unit ID system within each control when column names
        differ.

    Returns
    -------
    DataFrame with one ``max_joint_change`` per control. For each unit take the largest scaled
    event per distinct method, then the second largest across methods. Each control contributes its
    maximum across comparable units. Keep the audit metadata intact.

    Examples
    --------
    >>> from sctidy.stats.sample_analysis import calibrate_unit_sensitivity
    >>> reference = calibrate_unit_sensitivity(control_runs, scales={'markers': 0.05, 'scores': 0.25})
    """
    from collections.abc import Iterable, Mapping

    if not isinstance(controls, Iterable) or isinstance(controls, (str, Mapping, pd.DataFrame)):
        raise ValueError('controls must be an iterable of independent result mappings')
    maxima = []
    panel = None
    for results in controls:
        report = _sensitivity_report(results, unit_columns, None)
        scores, signature = _panel_scores(report, results, scales)
        if panel is not None and signature != panel:
            raise ValueError('control panel differs in analyses, targets, settings or unit coverage')
        panel = signature
        maxima.append(float(np.nanmax(scores)))
    if not maxima:
        raise ValueError('controls must contain at least one panel')
    reference = pd.DataFrame({'max_joint_change': maxima})
    audit = dict(schema_version=1, function='calibrate_unit_sensitivity', n_controls=len(maxima),
                 scales={name: float(value) for name, value in scales.items()}, panel=deepcopy(panel))
    audit['digest'] = _reference_digest(maxima, audit)
    reference.attrs['audit'] = audit
    return reference


@sctidy_io
@single_threaded
def summarize_unit_sensitivity(results, *, unit_columns=None, min_abs_change=None, reference=None):
    """Summarize overlapping donor sensitivity across named scTidy analyses.

    Parameters
    ----------
    results : required
        Mapping of at least two analysis names to complete scTidy results from
        ``leave_one_out=True`` or their original deletion tables with audit metadata.
    unit_columns : default None
        Require matching unit column names by default. To confirm a shared ID system across
        different column names, map every analysis name to its recorded unit column. IDs are never
        renamed.
    min_abs_change : default None
        Optional mapping of analysis names to finite nonnegative minimum absolute effect changes
        for counting reversals or losses, inclusive. Unspecified thresholds default to zero.
    reference : default None
        Optional intact output of ``calibrate_unit_sensitivity`` from independent controls. Omit
        ``min_abs_change`` when using a reference.

    Returns
    -------
    A dict containing ``summary`` with coverage and distinct method counts per unit, ``detail``
    with per-analysis support and flags, and ``events`` with zero-based source row positions. A
    reference adds ``joint_change`` and ``reference_tail`` to the summary. The tail counts control
    maxima at least as large as the joint change, adding one to both count and denominator. These
    values and ``multiple_methods`` are missing when fewer than two distinct functions have
    comparable results. The summary carries a JSON-compatible audit record.

    Examples
    --------
    >>> from sctidy.stats.sample_analysis import summarize_unit_sensitivity
    >>> report = summarize_unit_sensitivity({'markers': marker_result, 'scores': score_result})
    """
    if reference is not None and min_abs_change is not None:
        raise ValueError('reference requires unfiltered events, omit min_abs_change')
    report = _sensitivity_report(results, unit_columns, min_abs_change)
    if reference is None:
        return report
    if (not isinstance(reference, pd.DataFrame) or reference.empty
            or list(reference.columns) != ['max_joint_change']
            or not isinstance(reference.attrs.get('audit'), dict)):
        raise ValueError('reference must be the complete output of calibrate_unit_sensitivity')
    audit = deepcopy(reference.attrs['audit'])
    digest = audit.pop('digest', None)
    maxima = reference.max_joint_change.to_numpy(dtype=float)
    if (audit.get('function') != 'calibrate_unit_sensitivity' or audit.get('schema_version') != 1
            or audit.get('n_controls') != len(reference) or not np.isfinite(maxima).all()
            or digest != _reference_digest(maxima, audit)):
        raise ValueError('reference values or metadata were changed')
    joint, panel = _panel_scores(report, results, audit['scales'])
    if panel != audit['panel']:
        raise ValueError('reference panel differs in analyses, targets, settings or unit coverage')
    # Rank against whole-panel maxima. Count ties in the upper tail.
    count = len(maxima) - np.searchsorted(np.sort(maxima), joint, side='left')
    summary = report['summary']
    summary['joint_change'] = joint
    summary['reference_tail'] = np.where(np.isnan(joint), np.nan, (count + 1) / (len(maxima) + 1))
    summary.attrs['audit']['reference'] = dict(audit, digest=digest)
    return report


def _sensitivity_report(results, unit_columns, min_abs_change):
    from collections.abc import Mapping
    from numbers import Real

    if not isinstance(results, Mapping) or len(results) < 2:
        raise ValueError('results must map at least two analysis names to deletion results')
    if any(not isinstance(name, str) or not name.strip() for name in results):
        raise ValueError('analysis names must be nonblank strings')
    if unit_columns is not None and (not isinstance(unit_columns, Mapping)
                                     or set(unit_columns) != set(results)):
        raise ValueError('unit_columns must name every analysis exactly once')
    cutoffs = {} if min_abs_change is None else min_abs_change
    if not isinstance(cutoffs, Mapping) or set(cutoffs) - set(results):
        raise ValueError('min_abs_change must map known analysis names to thresholds')

    parts, events, records, thresholds = {}, [], {}, {}
    for name, result in results.items():
        cutoff = cutoffs.get(name, 0.)
        if (isinstance(cutoff, (bool, np.bool_)) or not isinstance(cutoff, Real)
                or not np.isfinite(cutoff) or cutoff < 0):
            raise ValueError(f'{name}: min_abs_change must be finite and nonnegative')
        thresholds[name] = float(cutoff)
        table = result.get('leave_one_out') if isinstance(result, Mapping) else result
        part, hits, record = _unit_evidence(table, name, cutoff)
        if unit_columns is not None and unit_columns[name] != record['unit_column']:
            raise ValueError(f'{name}: unit_columns does not match the audit record')
        parts[name] = part
        events.append(hits)
        records[name] = record
    if unit_columns is None and len({r['unit_column'] for r in records.values()}) != 1:
        raise ValueError('different unit columns require explicit unit_columns for the same ID system')
    kinds = {pd.api.types.infer_dtype(part.index, skipna=False) for part in parts.values()}
    if len(kinds) != 1 or kinds.pop() not in {'string', 'integer', 'floating'}:
        raise ValueError('unit IDs must have the same type across analyses')
    units = pd.Index(pd.unique(np.concatenate([p.index.to_numpy() for p in parts.values()])),
                     name='omitted_unit')
    detail = []
    for name, part in parts.items():
        block = part.reindex(units)
        block['status'] = np.select([block.n_targets.isna(), block.n_comparable.eq(0)],
                                    ['absent', 'unavailable'], default='ok')
        block['analysis'] = name
        block['function'] = records[name]['function']
        block['effect'] = records[name]['effect']
        for col in ['n_targets', 'n_comparable', 'n_unavailable', 'n_flagged']:
            block[col] = block[col].astype('Int64')
        detail.append(block)
    detail = pd.concat(detail).reset_index()
    summary = pd.DataFrame(index=units)
    for label, mask in [('present', detail.status.ne('absent')), ('comparable', detail.status.eq('ok')),
                        ('flagged', detail.n_flagged.gt(0))]:
        groups = detail.loc[mask].groupby('omitted_unit', sort=False)
        summary['n_' + label + '_analyses'] = groups.size().reindex(units, fill_value=0)
        summary['n_' + label + '_methods'] = groups.function.nunique().reindex(units, fill_value=0)
    summary['multiple_methods'] = summary.n_flagged_methods.ge(2).astype('boolean').where(
        summary.n_comparable_methods.ge(2))
    summary = summary.reset_index()
    summary.attrs['audit'] = dict(schema_version=1, function='summarize_unit_sensitivity',
                                  inputs=deepcopy(records), min_abs_change=thresholds,
                                  limitation='Shared sensitivity across methods is descriptive. No pooled test.')
    return {'summary': summary, 'detail': detail, 'events': pd.concat(events, ignore_index=True)}
