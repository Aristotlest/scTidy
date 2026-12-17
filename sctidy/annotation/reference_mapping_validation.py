"""Donor-disjoint empirical validation of the existing frozen reference mapper.

No normalization, alignment, probability calibration, persistence or inference.
"""
import numpy as np
import pandas as pd

from sctidy.annotation.label_prediction import (
    fit_reference_mapping,
    map_query_labels,
    _mapping_integer,
    _mapping_threshold,
    _mapping_guard,
    _mapping_source_scale,
)
from sctidy.core.tidy_object import sctidy_object
from sctidy.core.single_cell import _validate, _ids
from sctidy._utils.tidy_table import _metadata_columns as _columns
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

__all__ = ['evaluate_reference_mapping', 'apply_reference_mapping_rule',
           'summarize_reference_mapping']


def _values(values, name):
    if isinstance(values, (str, bytes)):
        raise ValueError(f'{name} must be a nonempty sequence of distinct scalar values')
    try:
        out = list(values)
        series = pd.Series(out, dtype=object)
        if not out or series.isna().any() or series.duplicated().any():
            raise ValueError(f'{name} must be nonempty, complete and unique')
        set(out)
    except (TypeError, AttributeError) as exc:
        raise ValueError(f'{name} must contain hashable scalar values') from exc
    return out


def _family(thresholds):
    if not isinstance(thresholds, (list, tuple)) or not thresholds:
        raise ValueError('thresholds must be a nonempty caller-ordered list of dicts')
    result = []
    for item in thresholds:
        if not isinstance(item, dict) or set(item) != {'min_support', 'max_distance'}:
            raise ValueError('each threshold must contain exactly min_support and max_distance')
        result.append(dict(min_support=_mapping_threshold(item['min_support'], 'min_support', 1),
                           max_distance=_mapping_threshold(item['max_distance'], 'max_distance')))
    return result


def _scores(table):
    needed = {'candidate_label', 'predicted_label', 'accepted', 'support', 'margin',
              'nearest_distance', 'reason'}
    _ids(table.index, 'prediction IDs')
    _columns(table)
    if not needed.issubset(table.columns):
        raise ValueError('missing mapping prediction columns')
    for name in ('support', 'margin', 'nearest_distance'):
        x = table[name].to_numpy(dtype=float)
        if not np.isfinite(x).all() or (x < 0).any():
            raise ValueError(f'{name} must be finite nonnegative')
        if name != 'nearest_distance' and (x > 1).any():
            raise ValueError(f'{name} must be <= 1')
    if (table.margin > table.support).any() or table.candidate_label.isna().any():
        raise ValueError('invalid raw votes/candidates')
    if len(table) == 0:
        raise ValueError('empty prediction table')


@single_threaded
def apply_reference_mapping_rule(predictions, *, rule):
    """Apply an available empirical rule without erasing candidates or raw scores.

    This is a table operation, not a metadata writer. The rule's ``parameters``
    can also be passed as **kwargs to the existing map_query_labels API.
    Ties always reject; support/distance thresholds are inclusive.

    Parameters
    ----------
    predictions : required
        ``map_query_labels``-style prediction DataFrame (``candidate_label``, ``predicted_label``,
        ``accepted``, ``support``, ``margin``, ``nearest_distance``, ``reason``).
    rule : required
        Rule dict from ``evaluate_reference_mapping`` with ``status='ok'`` and ``parameters``
        containing exactly ``min_support`` and ``max_distance``.

    Returns
    -------
    ``DataFrame`` copy of ``predictions`` with updated ``accepted``, ``reason`` (``'accepted'``,
    ``'vote_tie'``, ``'low_support'``, ``'max_distance'``) and ``predicted_label``.

    Examples
    --------
    >>> from sctidy.annotation.reference_mapping_validation import apply_reference_mapping_rule
    >>> accepted = apply_reference_mapping_rule(predictions, rule=evaluation['rule'])
    """
    if not isinstance(rule, dict) or rule.get('status') != 'ok':
        raise ValueError('calibration rule unavailable; cannot apply an infeasible rule')
    params = _family([rule.get('parameters')])[0]
    _scores(predictions)
    result = predictions.copy(deep=True)
    tied = result.margin.eq(0).to_numpy()
    low = (np.zeros(len(result), dtype=bool) if params['min_support'] is None
           else result.support.to_numpy() < params['min_support'])
    far = (np.zeros(len(result), dtype=bool) if params['max_distance'] is None
           else result.nearest_distance.to_numpy() > params['max_distance'])
    result['reason'] = np.select([tied, low, far], ['vote_tie', 'low_support', 'max_distance'],
                                 default='accepted')
    result['accepted'] = ~(tied | low | far)
    candidate = result.candidate_label
    if candidate.dtype.kind in 'iu' and not isinstance(candidate.dtype, pd.api.extensions.ExtensionDtype):
        candidate = candidate.astype(object)
    result['predicted_label'] = candidate.where(result.accepted, pd.NA)
    return result


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else np.nan


def _counts(frame):
    accepted = frame.accepted.to_numpy()
    unknown = frame.is_unknown.to_numpy()
    correct = (~unknown) & frame.candidate_label.astype(object).eq(frame.truth.astype(object)).to_numpy(dtype=bool)
    n, na = len(frame), int(accepted.sum())
    nc = int((accepted & correct).sum())
    nu, nk = int(unknown.sum()), int((~unknown).sum())
    au = int((accepted & unknown).sum())
    ak = int((accepted & ~unknown).sum())
    return dict(n_cells=n, n_accepted=na, n_correct_accepted=nc,
                n_errors_accepted=na-nc, coverage=_ratio(na, n),
                selective_accuracy=_ratio(nc, na), empirical_error=_ratio(na-nc, na),
                n_known=nk, n_unknown=nu, n_known_accepted=ak, n_unknown_accepted=au,
                known_coverage=_ratio(ak, nk), unknown_false_accept_rate=_ratio(au, nu),
                unknown_rejection_rate=_ratio(nu-au, nu),
                mean_support=float(frame.support.mean()),
                mean_distance=float(frame.nearest_distance.mean()))


@sctidy_io
@single_threaded
def summarize_reference_mapping(predictions):
    """Return donor/class/confusion tables and unweighted macro-donor summaries.

    Unknown truth is never counted correct even if its candidate compares equal.
    NA ratios mean zero denominator, never fabricated zero accuracy.

    Parameters
    ----------
    predictions : required
        Prediction table with the mapping columns plus complete ``donor``, ``truth``, and bool
        ``is_unknown`` and ``unseen_in_training`` (as produced by ``evaluate_reference_mapping``).

    Returns
    -------
    ``dict`` with ``'per_donor'``, ``'per_class'``, ``'confusion'`` (counts by donor, truth,
    candidate label and acceptance) and ``'macro_donor'`` (metric, value, number of donors with a
    defined value).

    Examples
    --------
    >>> from sctidy.annotation.reference_mapping_validation import summarize_reference_mapping
    >>> summary = summarize_reference_mapping(evaluation['predictions'])
    """
    _scores(predictions)
    for key in ('donor', 'truth', 'is_unknown', 'unseen_in_training'):
        if key not in predictions or predictions[key].isna().any():
            raise ValueError(f'missing or incomplete {key}')
    if predictions.is_unknown.dtype != bool or predictions.unseen_in_training.dtype != bool:
        raise ValueError('unknown/unseen masks must be bool')
    donors, classes = [], []
    for donor, group in predictions.groupby('donor', sort=False, observed=True):
        donors.append(dict(donor=donor, **_counts(group)))
    for label, group in predictions.groupby('truth', sort=False, observed=True):
        classes.append(dict(label=label, **_counts(group)))
    donor_table = pd.DataFrame(donors)
    class_table = pd.DataFrame(classes)
    # Sparse observed confusion: acceptance is a separate axis, not a fake label.
    confusion = (predictions.groupby(['donor', 'truth', 'candidate_label', 'accepted'],
                                    sort=False, observed=True).size().rename('n_cells').reset_index())
    macro = []
    for metric in ('coverage', 'selective_accuracy', 'empirical_error', 'known_coverage',
                   'unknown_false_accept_rate', 'unknown_rejection_rate',
                   'mean_support', 'mean_distance'):
        valid = donor_table[metric].notna()
        macro.append(dict(metric=metric, value=donor_table.loc[valid, metric].mean(),
                          n_donors_defined=int(valid.sum()), n_donors_total=len(donor_table)))
    return dict(per_donor=donor_table, per_class=class_table, confusion=confusion,
                macro_donor=pd.DataFrame(macro))


def _select(calibration, thresholds, max_error):
    records = []
    for i, parameters in enumerate(thresholds):
        applied = apply_reference_mapping_rule(calibration, rule=dict(status='ok', parameters=parameters))
        counts = _counts(applied)
        donor_coverage = applied.groupby('donor', sort=False, observed=True).accepted.mean().mean()
        feasible = counts['n_accepted'] > 0 and counts['empirical_error'] <= max_error
        records.append(dict(threshold_id=i, **parameters, **counts,
                            macro_donor_coverage=float(donor_coverage), feasible=feasible))
    family = pd.DataFrame(records)
    available = family[family.feasible]
    rule = dict(status='infeasible', parameters=None, threshold_id=None,
                objective='max_macro_donor_coverage_subject_to_pooled_empirical_error',
                max_empirical_error=max_error,
                tie_break='lower_empirical_error_then_caller_threshold_order',
                probability_calibration=False)
    if not available.empty:
        chosen = available.sort_values(['macro_donor_coverage', 'empirical_error', 'threshold_id'],
                                       ascending=[False, True, True], kind='stable').iloc[0]
        i = int(chosen.threshold_id)
        rule.update(status='ok', parameters=thresholds[i].copy(), threshold_id=i)
    return rule, family


@sctidy_io
@single_threaded
def evaluate_reference_mapping(data, *, donor_column, label_column, genes, source=None,
                               expression_scale=None, n_components, k, random_seed,
                               max_dense_bytes, train_donors, calibration_donors,
                               evaluation_donors, thresholds, max_empirical_error,
                               withheld_label=None, batch_size=256):
    """Fit once on explicit training donors; calibrate and assess distinct donors.

    Every evaluation donor is a held-out fold against the SAME declared reference.
    All donors must belong to exactly one partition. No automatic split, feature
    selection, rank/k reduction or refit on calibration/evaluation cells occurs.
    Optional leave-one-type-out removes withheld_label from training ONLY and
    marks that exact truth label unknown in calibration/evaluation. Other labels
    absent from training are separately flagged unseen, not silently made unknown.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object`` containing all donors.
    donor_column : required
        ``obs`` column with donor IDs (no NA).
    label_column : required
        ``obs`` column with truth labels (no NA); distinct from ``donor_column``.
    genes : required
        Non-empty gene IDs used for the reference PCA.
    source : default None
        ``'X'``, ``'raw'`` or ``'layer:<key>'`` with finite non-negative values. ``None`` picks the
        one source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
        (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose
        ``data`` layer reproduces LogNormalize); among several the object default
        (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
    expression_scale : default None
        Must be ``'log_normalized'``. ``None`` is read from the registered kind of the resolved
        ``source``: ``'log_normalized'`` for a source registered as natural-log1p normalized; a
        source registered as raw counts, with another kind or not registered raises and asks for an
        explicit value (no normalization is performed).
    n_components : required
        Number of PCA components (at most ``min(n_train - 1, n_genes)``).
    k : required
        Number of voting neighbours.
    random_seed : required
        Integer in [0, 2**32 - 1] passed to the PCA fit.
    max_dense_bytes : required
        Working-array budget checked before slicing for the fit and every query donor.
    train_donors : required
        Donors used to fit the reference.
    calibration_donors : required
        Donors used to select the threshold rule.
    evaluation_donors : required
        Donors assessed with the selected rule; each is one fold. The three partitions must be
        disjoint and cover all observed donors exactly.
    thresholds : required
        Non-empty ordered list of dicts with exactly ``min_support`` (None or [0, 1]) and
        ``max_distance`` (None or non-negative).
    max_empirical_error : required
        Required maximum pooled calibration error in [0, 1].
    withheld_label : default None
        Optional label removed from training only and marked unknown in calibration and evaluation
        (leave-one-type-out); must occur in all three partitions.
    batch_size : default 256
        Query cells projected per batch.

    Returns
    -------
    ``dict`` with ``'predictions'`` (evaluation table), ``'calibration_predictions'``, ``'rule'``,
    ``'threshold_family'``, ``'folds'``, ``'shifts'``, ``'per_donor'``, ``'per_class'``,
    ``'confusion'``, ``'macro_donor'`` (empty if no rule is feasible) and ``'params'``.

    Examples
    --------
    >>> from sctidy.annotation.reference_mapping_validation import evaluate_reference_mapping
    >>> evaluation = evaluate_reference_mapping(adata, donor_column='sample', label_column='celltype', genes=list(adata.var_names[adata.var['highly_variable']]), source='layer:lognorm', expression_scale='log_normalized', n_components=20, k=15, random_seed=0, max_dense_bytes=2**28, train_donors=['D1', 'D2', 'D3'], calibration_donors=['D4'], evaluation_donors=['D5', 'D6'], thresholds=[{'min_support': None, 'max_distance': None}, {'min_support': 0.6, 'max_distance': None}], max_empirical_error=0.05)
    """
    a = data.adata if isinstance(data, sctidy_object) else data
    _validate(a)
    _columns(a.obs)
    if a.isbacked:
        raise ValueError('backed data unsupported')
    if donor_column == label_column or donor_column not in a.obs or label_column not in a.obs:
        raise ValueError('donor_column and label_column must name distinct existing columns')
    for key in (donor_column, label_column):
        if a.obs[key].isna().any():
            raise ValueError(f'NA donor/truth labels in {key}')
        _values(pd.unique(a.obs[key]), key)
    parts = [_values(v, name) for v, name in
             ((train_donors, 'train_donors'), (calibration_donors, 'calibration_donors'),
              (evaluation_donors, 'evaluation_donors'))]
    sets = [set(v) for v in parts]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError('donor overlap between training/calibration/evaluation partitions')
    if set.union(*sets) != set(a.obs[donor_column]):
        raise ValueError('partitions must exactly cover observed donors, with no absent donors')
    genes = _ids(genes, 'genes')
    if not len(genes):
        raise ValueError('genes must be nonempty')
    k = _mapping_integer(k, 'k')
    n_components = _mapping_integer(n_components, 'n_components')
    random_seed = _mapping_integer(random_seed, 'random_seed', 0)
    if random_seed > 2**32-1:
        raise ValueError('random_seed out of range')
    limit = _mapping_integer(max_dense_bytes, 'max_dense_bytes')
    batch_size = _mapping_integer(batch_size, 'batch_size')
    source, expression_scale = _mapping_source_scale(a, source, expression_scale,
                                                     'evaluate_reference_mapping')
    if expression_scale != 'log_normalized':
        raise ValueError("expression_scale must be 'log_normalized'")
    max_error = _mapping_threshold(max_empirical_error, 'max_empirical_error', 1)
    if max_error is None:
        raise ValueError('explicit max_empirical_error is required')
    family_input = _family(thresholds)
    train = a.obs[donor_column].isin(parts[0]).to_numpy()
    if withheld_label is not None:
        _values([withheld_label], 'withheld_label')
        withheld = a.obs[label_column].eq(withheld_label).to_numpy()
        if not any(train & withheld):
            raise ValueError('withheld_label must be observed in original training donors')
        for donors in parts[1:]:
            if not any(a.obs[donor_column].isin(donors).to_numpy() & withheld):
                raise ValueError('withheld_label must occur in calibration and evaluation partitions')
        train &= ~withheld
    n, p = int(train.sum()), len(genes)
    if n < k:
        raise ValueError('k exceeds training rows after withholding')
    if a.obs.loc[train, label_column].nunique() < 2:
        raise ValueError('at least two training classes required after withholding')
    if n_components > min(n-1, p):
        raise ValueError('n_components exceeds training dimensions')
    # Preflight BEFORE AnnData slicing or any dense expression materialization.
    _mapping_guard(limit, 8*(6*n*p + 4*min(n,p)**2 + n*n_components + p*n_components))
    for donors in parts[1:]:
        for donor in donors:
            q = int(a.obs[donor_column].eq(donor).sum())
            _mapping_guard(limit, 8*(q*p + 3*min(q,batch_size)*p + q*n_components +
                                    4*n*n_components + 8*n + min(q,batch_size)*n_components))
    # Views avoid a duplicate dense full-reference object. The existing fit owns
    # only its bounded selected-gene workspace and retains no expression matrix.
    model = fit_reference_mapping(a[train], label_column=label_column, source=source,
                                  genes=genes, expression_scale=expression_scale,
                                  n_components=n_components, random_seed=random_seed, max_dense_bytes=limit)
    classes = model['classes'].tolist()

    def project(donors, role):
        tables = []
        for fold, donor in enumerate(donors):
            mask = a.obs[donor_column].eq(donor).to_numpy()
            query = a[mask]
            mapped = map_query_labels(query, reference_model=model, source=source,
                                      expression_scale=expression_scale, k=k,
                                      batch_size=batch_size, max_dense_bytes=limit)
            table = mapped['predictions']
            # AnnData views may drop unused categories; restore the declared axis
            # levels without modifying values or the fitted mapper's tie policy.
            label_dtype = a.obs[label_column].dtype
            if isinstance(label_dtype, pd.CategoricalDtype):
                table['candidate_label'] = table.candidate_label.astype(label_dtype)
                table['predicted_label'] = table.predicted_label.astype(label_dtype)
            # Axis-aligned assignment only: no metadata merge or name suffixes.
            table['fold'] = fold
            table['donor'] = a.obs.loc[query.obs_names, donor_column]
            table['truth'] = a.obs.loc[query.obs_names, label_column]
            table['is_unknown'] = (False if withheld_label is None else
                                   query.obs[label_column].eq(withheld_label))
            table['unseen_in_training'] = ~query.obs[label_column].isin(classes)
            table['truth_status'] = np.where(table.is_unknown, 'declared_unknown',
                                            np.where(table.unseen_in_training,
                                                     'unseen_in_training', 'known'))
            tables.append(table)
            del mapped
        result = pd.concat(tables)
        # Return original input cell order, independent of caller donor ordering.
        result = result.loc[a.obs_names[a.obs[donor_column].isin(donors)]]
        result.attrs['role'] = role
        return result

    calibration = project(parts[1], 'calibration')
    rule, family = _select(calibration, family_input, max_error)
    evaluation = project(parts[2], 'evaluation')
    fold_records = [dict(fold=i, donor=d, n_train=n,
                         n_calibration=len(calibration), n_evaluation=int(a.obs[donor_column].eq(d).sum()),
                         status='ok' if rule['status'] == 'ok' else 'calibration_infeasible')
                    for i, d in enumerate(parts[2])]
    if rule['status'] == 'ok':
        evaluation = apply_reference_mapping_rule(evaluation, rule=rule)
        calibration = apply_reference_mapping_rule(calibration, rule=rule)
        metrics = summarize_reference_mapping(evaluation)
    else:
        # Raw candidates/scores remain inspectable; there is NO applied rule.
        # Do not report raw unthresholded acceptance as calibrated assessment.
        evaluation['accepted'] = pd.array([pd.NA]*len(evaluation), dtype='boolean')
        candidate = evaluation.candidate_label
        if candidate.dtype.kind in 'iu' and not isinstance(candidate.dtype, pd.api.extensions.ExtensionDtype):
            candidate = candidate.astype(object)
        evaluation['predicted_label'] = candidate.where(np.zeros(len(candidate), dtype=bool), pd.NA)
        evaluation['reason'] = 'calibration_unavailable'
        metrics = {name: pd.DataFrame() for name in
                   ('per_donor', 'per_class', 'confusion', 'macro_donor')}
    # Score shifts are descriptive against the same calibration reference basis.
    shifts = []
    for donor, group in evaluation.groupby('donor', observed=True, sort=False):
        shifts.append(dict(donor=donor, n_evaluation=len(group), n_calibration=len(calibration),
                           mean_support=float(group.support.mean()),
                           mean_distance=float(group.nearest_distance.mean()),
                           calibration_mean_support=float(calibration.support.mean()),
                           calibration_mean_distance=float(calibration.nearest_distance.mean()),
                           delta_support=float(group.support.mean()-calibration.support.mean()),
                           delta_distance=float(group.nearest_distance.mean()-calibration.nearest_distance.mean())))
    return dict(predictions=evaluation, calibration_predictions=calibration,
                rule=rule, threshold_family=family, folds=pd.DataFrame(fold_records),
                shifts=pd.DataFrame(shifts), **metrics,
                params=dict(donor_column=donor_column, label_column=label_column, genes=genes.tolist(),
                            source=source, expression_scale=expression_scale,
                            n_components=n_components, k=k, seed=random_seed, max_dense_bytes=limit,
                            batch_size=batch_size, train_donors=parts[0], calibration_donors=parts[1],
                            evaluation_donors=parts[2], withheld_label=withheld_label,
                            truth_policy='withheld_label_unknown_other_unseen_labels_are_known_errors',
                            fit_policy='single_frozen_reference_shared_by_explicit_evaluation_donors'))
