"""Conditional random-labeling edge tests and patient-level residual inference."""
import numbers
import numpy as np
import pandas as pd
import statsmodels.api as sm

from sctidy.spatial.analysis import _graph, _bh_full
from sctidy._utils.tidy_table import _library_rows, _rows_by_code
from sctidy._utils.checks import _bool_flag
from sctidy._utils._leave_one_out import _audit, _design_signature, _RefitUnavailable, _unit_refits
from sctidy.core._adata_utils import _native_adata as _native
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core._idents import resolve_groupby
from sctidy.core._library import resolve_library_column

__all__ = ['spatial_neighborhood_enrichment', 'compare_spatial_neighborhoods']


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _names(values, name):
    if isinstance(values, str):
        values = [values]
    values = list(values)
    if any(not isinstance(x, str) or not x.strip() for x in values) or len(set(values)) != len(values):
        raise ValueError(f'{name} must contain unique nonblank column names')
    return values


def _label_key(value):
    # Scalar strings and numbers are sufficient for annotation categories; zero is valid.
    if not isinstance(value, (str, numbers.Real)) or pd.isna(value):
        raise ValueError('labels must be nonmissing scalar strings or finite real numbers')
    if isinstance(value, numbers.Real) and not np.isfinite(value):
        raise ValueError('numeric labels must be finite')
    return (type(value).__name__, str(value))


@single_threaded
def spatial_neighborhood_enrichment(data, *, graph_key, library_column=None,
                                    annotation_column=None, n_permutations, random_seed,
                                    exchangeability_strata=None, type_pairs=None,
                                    missing='fixed', max_memory_bytes=256 * 1024 ** 2):
    """Test unordered edge counts per library under conditional random labeling.

    Reuses ``spatial_analysis._graph``: sparse symmetric binary finite graph,
    no cross-library edges; binary self loops are ignored. Missing annotations
    stay at fixed positions (or are rejected with missing='error'). The fixed
    usable denominator includes only edges with two labeled endpoints, including
    labels outside requested pairs. Isolate labels still participate in shuffles.
    Null SD is the population SD of B Monte Carlo draws (ddof=0).
    BH family: all requested pairs, per library AND per tail, including undefined.
    Sorted observation IDs make seeded results invariant to observation reordering
    within a fixed software runtime. No global RNG or input mutation; no autosave.

    Parameters
    ----------
    data : required
        AnnData or ``sctidy_object`` with unique nonblank string observation IDs.
    graph_key : required
        ``obsp`` key of a sparse, finite, binary, symmetric graph with no cross-library edges; self
        loops are ignored.
    library_column : default None
        ``obs`` column identifying libraries; each library is tested separately. ``None`` takes the
        library column recorded on the object (``uns['sctidy']['spatial']['library_column']``:
        ``'library_id'``, written by ``read_visium``, ``read_visium_hd``, ``read_stereoseq`` and
        kept by subsetting, saving and ``run_samples_integration`` when every sample records it)
        and raises when none is recorded (single-cell objects record none).
    annotation_column : default None
        ``obs`` column with labels (nonmissing strings or finite real numbers). ``None`` uses the
        active identity (``uns['sctidy']['defaults']['idents']``, set by ``set_idents``,
        ``find_clusters`` or ``run_samples_clustering``) and raises when none is recorded.
    n_permutations : required
        Integer >= 1, number of label shuffles.
    random_seed : required
        Non-negative integer seed.
    exchangeability_strata : default None
        Column name or list of ``obs`` columns (no missing values); labels are shuffled only within
        each combination of these columns.
    type_pairs : default None
        Iterable of two-label pairs to test (unordered, no duplicates; absent labels allowed).
        ``None`` tests all unordered pairs of observed labels, including self pairs.
    missing : default 'fixed'
        ``'fixed'`` keeps observations with missing labels at fixed positions (not shuffled, not
        counted); ``'error'`` raises if any label is missing.
    max_memory_bytes : default 256 * 1024 ** 2
        Positive integer budget for the estimated numeric workspace; a larger estimate raises
        ``MemoryError`` before computation.

    Returns
    -------
    DataFrame with one row per library x pair: ``library``, ``type_a``, ``type_b``,
    ``observed_count``, ``n_graph_edges``, ``usable_edge_total`` (edges with both endpoints
    labelled), ``null_mean``, ``null_sd``, ``effect`` (observed minus null mean),
    ``edge_fraction_residual``, ``z``, ``enrichment_p_value``, ``depletion_p_value``, ``status``
    (``'ok'``, ``'absent_type'``, ``'no_usable_edges'``, ``'zero_null_sd'``), ``enrichment_fdr``,
    ``depletion_fdr``; analysis metadata in ``attrs['analysis']``.

    Examples
    --------
    >>> from sctidy.spatial.neighborhood_statistics import spatial_neighborhood_enrichment
    >>> nhood_enrichment = spatial_neighborhood_enrichment(spatial_nn, graph_key='spatial_knn_connectivities', annotation_column='celltype', n_permutations=1000, random_seed=0)
    """
    a = _native(data)
    caller = 'spatial_neighborhood_enrichment'
    library_column = resolve_library_column(a, library_column, caller=caller)
    annotation_column = resolve_groupby(a, annotation_column, name='annotation_column', caller=caller)
    b = _integer(n_permutations, 'n_permutations', 1)
    random_seed = _integer(random_seed, 'random_seed')
    budget = _integer(max_memory_bytes, 'max_memory_bytes', 1)
    if missing not in {'fixed', 'error'}:
        raise ValueError("missing must be 'fixed' or 'error'")
    if annotation_column not in a.obs:
        raise ValueError('unknown annotation_column')
    if not a.obs_names.is_unique or not all(isinstance(x, str) and x.strip() for x in a.obs_names):
        raise ValueError('unique nonblank string observation IDs required')
    if not a.n_obs:
        raise ValueError('at least one observation required')
    labels = a.obs[annotation_column]
    if missing == 'error' and labels.isna().any():
        raise ValueError('missing annotation labels')
    observed = list(pd.unique(labels.dropna()))
    for value in observed:
        _label_key(value)
    levels = sorted(observed, key=_label_key)
    if type_pairs is None:
        n_pairs = len(levels) * (len(levels) + 1) // 2
        if 128 * n_pairs > budget:
            raise MemoryError('requested pair workspace exceeds max_memory_bytes')
        pairs = [(x, y) for i, x in enumerate(levels) for y in levels[i:]]
    else:
        pairs = []
        seen = set()
        for pair in type_pairs:
            if isinstance(pair, str) or len(pair) != 2:
                raise ValueError('each requested type pair must contain two labels')
            for x in pair:
                _label_key(x)
            pair = tuple(sorted(pair, key=_label_key))
            if pair in seen:
                raise ValueError('duplicate unordered requested type pair')
            seen.add(pair)
            pairs.append(pair)
            if 128 * len(pairs) > budget:
                raise MemoryError('requested pair workspace exceeds max_memory_bytes')
    if not pairs:
        raise ValueError('at least one requested pair required (explicit pairs allow absent types)')
    codes = {x: i for i, x in enumerate(levels)}
    for pair in pairs:
        for x in pair:
            codes.setdefault(x, len(codes))
    strata_cols = [] if exchangeability_strata is None else _names(exchangeability_strata, 'exchangeability_strata')
    if any(c not in a.obs for c in strata_cols) or (strata_cols and a.obs[strata_cols].isna().any().any()):
        raise ValueError('strata must exist and contain no missing values')
    # Preflight BEFORE copying/validating graph. Estimate numeric sparse/permutation
    # workspace, not total RSS/Python object overhead. Independent of B; no n*n buffer.
    original = a.obsp.get(graph_key)
    nnz = getattr(original, 'nnz', 0)
    estimate = int(128 * a.n_obs + 96 * nnz + 128 * len(pairs))
    if estimate > budget:
        raise MemoryError(f'estimated numeric workspace {estimate} exceeds max_memory_bytes={budget}')
    w, libs, library_levels = _graph(a, graph_key, library_column)
    for value in library_levels:
        _label_key(value)
    rng = np.random.default_rng(random_seed)
    rows = []
    pair_codes = [(codes[x], codes[y]) for x, y in pairs]
    # Use triangular bins only when their size is bounded by the requested
    # family. A sparse request must never allocate a full type-by-type table.
    n_bins = len(codes) * (len(codes) + 1) // 2
    use_bins = n_bins <= 2 * len(pairs)
    if use_bins:
        pair_bins = np.array([max(x, y) * (max(x, y) + 1) // 2 + min(x, y)
                              for x, y in pair_codes], dtype=np.intp)
    library_rows = _library_rows(libs)
    # Process one sparse library at a time. Missing labels have code -1, which
    # can never match a requested label and are never permuted.
    for lib in sorted(library_levels, key=_label_key):
        ix = library_rows[lib]
        ix = ix[np.argsort(a.obs_names.to_numpy()[ix], kind='stable')]
        local = w[ix][:, ix].tocoo()
        upper = local.row < local.col
        left, right = local.row[upper], local.col[upper]
        values = labels.iloc[ix]
        v = np.array([-1 if pd.isna(x) else codes[x] for x in values], dtype=np.int64)
        usable = (v[left] >= 0) & (v[right] >= 0)
        total_edges = len(left)
        left, right = left[usable], right[usable]
        edge_total = len(left)
        if strata_cols:
            strata_codes, strata = pd.factorize(pd.MultiIndex.from_frame(a.obs.iloc[ix][strata_cols]), sort=False)
            blocks = [block[v[block] >= 0] for block in _rows_by_code(strata_codes, len(strata))]
        else:
            blocks = [np.flatnonzero(v >= 0)]

        def count(z):
            l, r = z[left], z[right]
            if use_bins:
                upper_code = np.maximum(l, r)
                bins = upper_code * (upper_code + 1) // 2 + np.minimum(l, r)
                return np.bincount(bins, minlength=n_bins)[pair_bins]
            return np.array([np.count_nonzero(((l == x) & (r == y)) | ((l == y) & (r == x)))
                             for x, y in pair_codes], dtype=np.int64)

        obs = count(v)
        mean = np.zeros(len(pairs)); m2 = np.zeros(len(pairs))
        hi = np.zeros(len(pairs), dtype=np.int64); lo = hi.copy()
        # Welford moments avoid cancellation at zero variance. No B-by-pair array.
        for iteration in range(1, b + 1):
            perm = v.copy()
            for block in blocks:
                perm[block] = rng.permutation(v[block])
            c = count(perm)
            delta = c - mean
            mean += delta / iteration
            m2 += delta * (c - mean)
            hi += c >= obs
            lo += c <= obs
        sd = np.sqrt(np.maximum(0, m2 / b))
        first = len(rows)
        present = np.bincount(v[v >= 0], minlength=len(codes))
        for j, ((x, y), (cx, cy)) in enumerate(zip(pairs, pair_codes)):
            absent = not present[cx] or not present[cy]
            status = 'no_usable_edges' if not edge_total else ('absent_type' if absent else ('zero_null_sd' if sd[j] == 0 else 'ok'))
            residual = float(obs[j] - mean[j])
            rows.append(dict(library=lib, type_a=x, type_b=y,
                             observed_count=int(obs[j]), n_graph_edges=total_edges,
                             usable_edge_total=edge_total, null_mean=float(mean[j]),
                             null_sd=float(sd[j]), effect=residual,
                             edge_fraction_residual=residual / edge_total if edge_total and not absent else np.nan,
                             z=residual / sd[j] if status == 'ok' else np.nan,
                             enrichment_p_value=(int(hi[j]) + 1) / (b + 1),
                             depletion_p_value=(int(lo[j]) + 1) / (b + 1), status=status))
        for tail in ['enrichment', 'depletion']:
            q = _bh_full(np.array([r[tail + '_p_value'] for r in rows[first:]]))
            for row, value in zip(rows[first:], q):
                row[tail + '_fdr'] = float(value)
    result = pd.DataFrame(rows)
    result.attrs['analysis'] = dict(
        null='conditional random labeling; fixed graph and per-library/stratum label counts; does NOT preserve tissue label autocorrelation',
        graph_key=graph_key, library_column=library_column, annotation_column=annotation_column,
        exchangeability_strata=strata_cols, missing=missing, seed=random_seed, n_permutations=b,
        self_loops='ignored after binary validation', null_sd_ddof=0,
        denominator='fixed edges with two nonmissing annotations, including nonrequested types',
        bh_family='all requested unordered pairs separately per library and tail',
        family_size=len(pairs), estimated_numeric_workspace_bytes=estimate,
        order='libraries by type/string key, observations by exact ID; blocks by first sorted-ID occurrence')
    return result


@sctidy_io
@single_threaded
def compare_spatial_neighborhoods(library_statistics, *, libraries, patient_column,
                                  sample_column=None, condition_column, reference, contrast,
                                  design, library_replicates='error',
                                  categorical_covariates=None, numeric_covariates=None,
                                  alpha=0.05, leave_one_out=False):
    """Equal-library patient-condition aggregation followed by OLS HC3 t inference.

    ``libraries`` is an explicit one-row-per-library table, with literal ``library``
    column and caller-declared sample/patient/condition columns. Repeated libraries
    within patient-condition require library_replicates='equal'. Independent design
    forbids patients in both conditions. Paired design uses one contrast-reference
    difference per complete patient (NOT two correlated rows); numeric covariates
    enter as paired differences. Paired categorical covariates are unsupported.
    Undefined library effects are NOT dropped or converted to zero: they make that
    patient-condition and pair's inference undefined. No automatic subject removal.

    Parameters
    ----------
    library_statistics : required
        DataFrame as returned by ``spatial_neighborhood_enrichment`` (needs ``library``,
        ``type_a``, ``type_b``, ``observed_count``, ``null_mean``, ``usable_edge_total``,
        ``edge_fraction_residual``, ``status``); every pair must cover every library and residuals
        are rechecked for consistency.
    libraries : required
        One-row-per-library DataFrame with a literal ``library`` column plus the patient, sample,
        condition and covariate columns; its libraries must match ``library_statistics`` exactly.
    patient_column : required
        Column in ``libraries`` with patient IDs (nonblank strings).
    sample_column : default None
        Column in ``libraries`` with sample IDs; a sample may not map to several patients or
        conditions. ``None`` uses the only one of ``sample_id``, ``sample``, ``orig.ident``,
        ``orig_ident`` among the columns of this table; it raises when there is none or several.
    condition_column : required
        Column in ``libraries`` with conditions; observed values must be exactly ``reference`` and
        ``contrast``.
    reference : required
        Reference condition label (string).
    contrast : required
        Contrast condition label (string, distinct from ``reference``).
    design : required
        ``'independent'`` (each patient in one condition, at least 2 per condition) or ``'paired'``
        (each patient in both conditions; one contrast-minus-reference difference per patient).
    library_replicates : default 'error'
        ``'error'`` rejects several libraries per patient x condition; ``'equal'`` averages them
        with equal weight.
    categorical_covariates : default None
        Column name or list of categorical columns in ``libraries`` (constant within patient x
        condition; treatment coding with sorted baseline). Not supported with ``design='paired'``.
    numeric_covariates : default None
        Column name or list of finite numeric columns in ``libraries``; entered as paired
        differences when ``design='paired'``.
    alpha : default 0.05
        Real in (0, 1) used for the confidence interval level.
    leave_one_out : default False
        Remove all libraries for each patient and refit the patient model on fixed library effects.

    Returns
    -------
    dict with ``library_effects`` (library statistics merged with metadata roles),
    ``patient_effects`` (``patient``, ``condition``, ``type_a``, ``type_b``, ``effect``,
    ``n_libraries``, ``status``) and ``inference`` (``type_a``, ``type_b``, ``coefficient``,
    ``standard_error``, ``ci_low``, ``ci_high``, ``p_value``, ``n_patients``,
    ``n_model_observations``, ``residual_df``, ``status``, ``fdr``). The optional ``leave_one_out``
    table compares full and reduced coefficients by type pair and patient.

    Examples
    --------
    >>> from sctidy.spatial.neighborhood_statistics import compare_spatial_neighborhoods
    >>> nhood_cmp = compare_spatial_neighborhoods(nhood_enrichment, libraries=library_table, patient_column='patient', sample_column='sample', condition_column='condition', reference='control', contrast='treated', design='independent')
    """
    leave_one_out = _bool_flag(leave_one_out, 'leave_one_out')
    if not isinstance(library_statistics, pd.DataFrame) or not isinstance(libraries, pd.DataFrame):
        raise TypeError('library_statistics and libraries must be DataFrames')
    s, meta = library_statistics.copy(deep=True), libraries.copy(deep=True)
    if not s.columns.is_unique or not meta.columns.is_unique:
        raise ValueError('duplicate column names')
    from sctidy.core._idents import resolve_sample_column
    sample_column = resolve_sample_column(meta, sample_column, caller='compare_spatial_neighborhoods')
    roles = ['library', patient_column, sample_column, condition_column]
    if len(set(roles)) != 4:
        raise ValueError('library/sample/patient/condition roles must be distinct columns')
    # These statistics survive the metadata merge; role names must not suffix or
    # overwrite them. Literal patient/sample/condition names remain supported.
    reserved = {'type_a', 'type_b', 'status', 'observed_count', 'null_mean',
                'usable_edge_total', 'edge_fraction_residual'}
    collisions = reserved.intersection(roles[1:])
    if collisions:
        raise ValueError(f'metadata role columns collide with reserved names: {sorted(collisions)}; '
                         f'reserved names: {sorted(reserved)}')
    cats = [] if categorical_covariates is None else _names(categorical_covariates, 'categorical_covariates')
    nums = [] if numeric_covariates is None else _names(numeric_covariates, 'numeric_covariates')
    if len(set(cats + nums)) != len(cats + nums) or set(cats + nums) & set(roles):
        raise ValueError('covariate roles conflict')
    for c in roles + cats + nums:
        if c not in meta or meta[c].isna().any():
            raise ValueError(f'metadata column {c} missing or contains NA')
    for c in roles + cats:
        if not meta[c].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
            raise ValueError(f'{c} must contain nonblank strings')
    for c in nums:
        if (not pd.api.types.is_numeric_dtype(meta[c]) or pd.api.types.is_bool_dtype(meta[c])
                or pd.api.types.is_complex_dtype(meta[c]) or not np.isfinite(meta[c].to_numpy(float)).all()):
            raise ValueError('numeric covariates must be finite real non-bool values')
    if meta.library.duplicated().any():
        raise ValueError('duplicate library mappings')
    if design not in {'independent', 'paired'} or library_replicates not in {'error', 'equal'}:
        raise ValueError("design must be independent/paired; library_replicates must be error/equal")
    if design == 'paired' and cats:
        raise ValueError('paired categorical covariates unsupported; use explicit numeric differences')
    if (isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, numbers.Real)
            or not np.isfinite(alpha) or not 0 < alpha < 1):
        raise ValueError('alpha must be in (0,1)')
    if not isinstance(reference, str) or not isinstance(contrast, str) or reference == contrast or set(meta[condition_column]) != {reference, contrast}:
        raise ValueError('observed conditions must be exactly distinct reference and contrast')
    # A sample may contain several explicitly declared slices, never multiple donors/conditions.
    if meta.groupby(sample_column)[[patient_column, condition_column]].nunique().gt(1).any().any():
        raise ValueError('a sample maps to multiple patients or conditions')
    repeats = meta.duplicated([patient_column, condition_column], keep=False)
    if repeats.any() and library_replicates != 'equal':
        raise ValueError("repeated/technical libraries require library_replicates='equal'")
    if meta.groupby([patient_column, condition_column])[cats + nums].nunique().gt(1).any().any():
        raise ValueError('covariates must be constant within patient-condition')
    units = meta[[patient_column, condition_column] + cats + nums].drop_duplicates()
    units = units.sort_values([patient_column, condition_column]).reset_index(drop=True)
    settings = dict(patient_column=patient_column, condition_column=condition_column, design=design,
                    reference=reference, contrast=contrast, cats=cats, nums=nums)
    model = _patient_design(units, **settings)
    needed = ['library', 'type_a', 'type_b', 'observed_count', 'null_mean', 'usable_edge_total', 'edge_fraction_residual', 'status']
    if any(c not in s for c in needed) or s.empty or s[needed[:3]].isna().any().any():
        raise ValueError('invalid library statistics schema')
    if s.duplicated(['library', 'type_a', 'type_b']).any():
        raise ValueError('duplicate library/pair statistics')
    if set(s.library) != set(meta.library):
        raise ValueError('library metadata/statistics must match exactly')
    pair_values = list(s[['type_a', 'type_b']].drop_duplicates().itertuples(index=False, name=None))
    for pair in pair_values:
        part = s[s.type_a.eq(pair[0]) & s.type_b.eq(pair[1])]
        if set(part.library) != set(meta.library):
            raise ValueError('every requested pair must cover every library')
    # Recompute residuals rather than trusting an arbitrary caller-supplied effect.
    for c in ['observed_count', 'null_mean', 'usable_edge_total', 'edge_fraction_residual']:
        if not pd.api.types.is_numeric_dtype(s[c]) or pd.api.types.is_complex_dtype(s[c]):
            raise ValueError('library scores must be real numeric')
    if (not np.isfinite(s[['observed_count', 'null_mean', 'usable_edge_total']].to_numpy(float)).all()
            or (s[['observed_count', 'null_mean', 'usable_edge_total']] < 0).any().any()
            or (s.observed_count > s.usable_edge_total).any()
            or (s.null_mean > s.usable_edge_total).any()):
        raise ValueError('invalid count/edge denominator')
    expected = np.divide((s.observed_count - s.null_mean).to_numpy(float), s.usable_edge_total.to_numpy(float),
                         out=np.full(len(s), np.nan), where=s.usable_edge_total.to_numpy() > 0)
    expected[s.status.isin(['absent_type', 'no_usable_edges']).to_numpy()] = np.nan
    if not np.allclose(expected, s.edge_fraction_residual.to_numpy(float), equal_nan=True):
        raise ValueError('edge_fraction_residual inconsistent with fixed usable denominator')
    s = s[needed].merge(meta[roles], on='library', validate='many_to_one', how='left')
    p_rows = []
    # Explicit strict average: pandas mean alone would silently omit undefined slices.
    for (pa, co, ta, tb), g in s.groupby([patient_column, condition_column, 'type_a', 'type_b'], sort=False, observed=True):
        valid = np.isfinite(g.edge_fraction_residual).all()
        p_rows.append(dict(patient=pa, condition=co, type_a=ta, type_b=tb,
                           effect=float(g.edge_fraction_residual.mean()) if valid else np.nan,
                           n_libraries=len(g), status='ok' if valid else 'undefined_library_effect'))
    patient = pd.DataFrame(p_rows)
    # Each patient contributes one observation per pair. Keep this axis
    # fixed for every deletion, including rows with undefined effects.
    effects = patient.pivot(index=['patient', 'condition'], columns=['type_a', 'type_b'],
                            values='effect').reindex(columns=pd.MultiIndex.from_tuples(pair_values))
    if design == 'paired':
        effects = effects.xs(contrast, level='condition') - effects.xs(reference, level='condition')
    inference = _patient_fit(effects, model, alpha)
    inference.attrs['analysis'] = dict(model='OLS HC3; two-sided t with residual df', design=design,
        pairing='one contrast-reference difference per patient' if design == 'paired' else 'independent patients',
        direction='contrast minus reference', reference=reference, contrast=contrast,
        categorical_covariates=cats, numeric_covariates=nums, alpha=float(alpha),
        aggregation='equal library mean within patient-condition; any undefined library makes patient effect undefined',
        bh_family='all requested pairs, including undefined tests', family_size=len(pair_values),
        covariate_interpretation='paired numeric differences, intercept at zero difference' if design == 'paired' else 'treatment coding (sorted category baseline)',
        patient_column=patient_column, sample_column=sample_column, condition_column=condition_column)
    out = {'library_effects': s, 'patient_effects': patient, 'inference': inference}
    if leave_one_out:
        def fit(keep):
            reduced = _patient_design(units.loc[keep], **settings)
            return _patient_fit(effects, reduced, alpha)

        table = _unit_refits(inference, units[patient_column].to_numpy(), patient_column,
                             ['type_a', 'type_b'], 'coefficient', fit)['leave_one_out']
        upstream = library_statistics.attrs.get('analysis', {})
        provenance = {k: upstream[k] for k in ('graph_key', 'annotation_column', 'seed', 'n_permutations',
                                              'exchangeability_strata', 'missing') if k in upstream}
        out['leave_one_out'] = _audit(
            table, 'compare_spatial_neighborhoods', source='library_statistics',
            parameters=dict(inference.attrs['analysis'], library_replicates=library_replicates,
                            enrichment=provenance),
            support=dict(n_libraries=len(meta), n_pairs=len(pair_values),
                         design=_design_signature(meta, patient_column, condition_column, cats + nums),
                         undefined_patient_effects=int(patient.effect.isna().sum())),
            limitation='Fixed library residuals. Graph construction and permutations are not repeated.')
    return out


def _patient_design(units, *, patient_column, condition_column, design, reference, contrast, cats, nums):
    n_conditions = units.groupby(patient_column, observed=True)[condition_column].nunique()
    if design == 'independent':
        if n_conditions.gt(1).any():
            raise ValueError('repeated patients across conditions require paired design')
        if any(units[condition_column].eq(x).sum() < 2 for x in [reference, contrast]):
            raise _RefitUnavailable('insufficient_units', 'at least 2 independent patients per condition required')
        columns = [np.ones(len(units)), units[condition_column].eq(contrast).to_numpy(float)]
        for name in cats:
            levels = sorted(pd.unique(units[name]))
            columns.extend(units[name].eq(x).to_numpy(float) for x in levels[1:])
        columns.extend(units[name].to_numpy(float) for name in nums)
        x = np.column_stack(columns)
        coefficient_index = 1
    else:
        if not n_conditions.eq(2).all():
            raise ValueError('incomplete pairs; no subject dropping')
        if len(n_conditions) < 2:
            raise _RefitUnavailable('insufficient_units', 'at least 2 complete patients required')
        ref = units[units[condition_column].eq(reference)].set_index(patient_column)
        con = units[units[condition_column].eq(contrast)].set_index(patient_column).loc[ref.index]
        x = np.column_stack([np.ones(len(ref))] + [(con[name] - ref[name]).to_numpy(float) for name in nums])
        coefficient_index = 0
    rank = int(np.linalg.matrix_rank(x))
    df = len(x) - rank
    if rank != x.shape[1]:
        raise _RefitUnavailable('rank_deficient', 'rank deficient/confounded design')
    if df <= 0:
        raise _RefitUnavailable('no_residual_df', 'insufficient subjects: no residual df')
    leverage = np.sum(x * np.linalg.pinv(x).T, axis=1)
    if np.any(1 - leverage <= 1e-10):
        raise _RefitUnavailable('unit_leverage', 'unit leverage: HC3 undefined')
    index = (pd.MultiIndex.from_frame(units[[patient_column, condition_column]])
             if design == 'independent' else ref.index)
    return x, index, coefficient_index, df


def _patient_fit(effects, model, alpha):
    x, index, coefficient_index, df = model
    inference = []
    for (ta, tb), column in effects.loc[index].items():
        yy = column.to_numpy(float)
        row = dict(type_a=ta, type_b=tb, coefficient=np.nan, standard_error=np.nan,
                   ci_low=np.nan, ci_high=np.nan, p_value=np.nan,
                   n_patients=len(x), n_model_observations=len(x), residual_df=df,
                   status='undefined_patient_effect' if not np.isfinite(yy).all() else 'ok')
        if row['status'] == 'ok':
            fit = sm.OLS(yy, x).fit(cov_type='HC3', use_t=True)
            row['coefficient'] = float(fit.params[coefficient_index])
            tol = np.finfo(float).eps * max(1., float(np.linalg.norm(yy))) * max(x.shape) * 100
            if np.linalg.norm(fit.resid) <= tol:
                row['status'] = 'zero_residual_variance'
            else:
                ci = fit.conf_int(alpha=alpha)[coefficient_index]
                stats = [fit.bse[coefficient_index], ci[0], ci[1], fit.pvalues[coefficient_index]]
                if not np.isfinite(stats).all() or stats[0] <= 0:
                    row['status'] = 'unestimable_uncertainty'
                else:
                    row.update(zip(['standard_error', 'ci_low', 'ci_high', 'p_value'], map(float, stats)))
        inference.append(row)
    inference = pd.DataFrame(inference)
    inference['fdr'] = _bh_full(inference.p_value.to_numpy(float))
    return inference
