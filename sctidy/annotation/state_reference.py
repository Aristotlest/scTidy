"""Build level-3 state pseudobulk references from multi-dataset single-cell references.

``build_state_reference`` sums a multi-dataset, multi-donor single-cell reference into
per-(dataset, donor, state) pseudobulk counts from a ``{(dataset, author_label): state}`` map,
grades per-state support, and runs donor-level and dataset-level leave-one-out validation.
"""
from collections.abc import Mapping

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy._utils.typing import Data
from sctidy.core._boundary import sctidy_io
from sctidy.core._sources import COUNTS, resolve_source
from sctidy.core._threads import single_threaded

__all__ = ['build_state_reference']

_KIND = 'sctidy_state_reference_v1'
_SAMPLE = '__sctidy_state_sample__'
_GROUP = '__sctidy_state_group__'
_PRED_COLUMNS = ['scheme', 'unit_id', 'dataset', 'donor', 'state', 'n_cells', 'top1_type',
                 'top1_score', 'top2_type', 'top2_score', 'margin_top1_top2', 'correct',
                 'ref_top1_n_units', 'ref_top1_n_datasets', 'ref_n_units_total',
                 'ref_n_datasets_total']
_SUMMARY_COLUMNS = ['state', 'n_units', 'n_donors', 'n_datasets', 'n_cells',
                    'donor_lodo_n', 'donor_lodo_correct', 'donor_lodo_frac',
                    'dataset_lodo_n', 'dataset_lodo_correct', 'dataset_lodo_frac',
                    'lodo_confidence']


def _int(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{name} must be a non-bool integer >= {minimum}')
    return int(value)


def _bool(value, name):
    if type(value) is not bool:
        raise ValueError(f'{name} must be a bool')
    return value


def _unit_float(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f'{name} must be a finite number in [0, 1]')
    value = float(value)
    if not np.isfinite(value) or value < 0 or value > 1:
        raise ValueError(f'{name} must be a finite number in [0, 1]')
    return value


def _obs_column(data, column, name):
    if not isinstance(column, str) or not column.strip():
        raise ValueError(f'{name} must be a non-empty column name')
    if column not in data.obs:
        raise ValueError(f'{name} {column!r} is not an obs column')
    return column


def _parse_state_map(state_map):
    if not isinstance(state_map, Mapping):
        raise TypeError('state_map must be a mapping {(dataset, author_label): state}')
    if not len(state_map):
        raise ValueError('state_map is empty')
    out = {}
    for key, value in state_map.items():
        if not isinstance(key, (tuple, list)) or len(key) != 2:
            raise ValueError('state_map keys must be (dataset, author_label) pairs')
        dataset, label = key
        if not isinstance(dataset, str) or not dataset.strip():
            raise ValueError('state_map dataset keys must be non-empty strings')
        if not isinstance(label, str) or not label.strip():
            raise ValueError('state_map author_label keys must be non-empty strings')
        if not isinstance(value, str) or not value.strip():
            raise ValueError('state_map values must be non-empty strings')
        out[(dataset, label)] = value
    return out


def _parse_obs_strings(obs, column, name, *, allow_missing):
    values = []
    for v in obs[column]:
        if pd.isna(v):
            s = None
        else:
            s = str(v)
            if not s.strip():
                s = None
        if s is None and not allow_missing:
            raise ValueError(f'{name} {column!r} has missing or empty values')
        values.append(s)
    return np.asarray(values, dtype=object)


def _age_number(value, column):
    if isinstance(value, bool):
        raise ValueError(f'age_column {column!r} has a non-numeric value {value!r}')
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
    else:
        try:
            number = float(pd.to_numeric(value, errors='raise'))
        except (TypeError, ValueError):
            raise ValueError(f'age_column {column!r} has a non-numeric value {value!r}') from None
    if not np.isfinite(number):
        raise ValueError(f'age_column {column!r} has a non-finite value {value!r}')
    return number


def _donor_ages(obs, column, dataset, donor):
    """{(dataset, donor): float age or None} from the filtered cells."""
    seen = {}
    for ds, dn, raw in zip(dataset, donor, obs[column]):
        key = (str(ds), str(dn))
        values = seen.setdefault(key, set())
        if pd.isna(raw):
            continue
        values.add(_age_number(raw, column))
    out = {}
    for key, values in seen.items():
        if not values:
            out[key] = None
        elif len(values) > 1:
            raise ValueError(f'inconsistent ages for dataset {key[0]!r} donor {key[1]!r} '
                             f'in age_column {column!r}')
        else:
            out[key] = float(next(iter(values)))
    return out


def _lodo_predictions(ref, mask, scheme, *, min_cells, n_top_genes, exclude_technical_genes):
    """Prediction dicts for the held-out units in ``mask``, or None if <2 states remain."""
    from sctidy.annotation.reference_similarity import estimate_reference_similarity
    mask = np.asarray(mask, dtype=bool)
    remaining = set(ref.obs['cell_type'].to_numpy(dtype=object)[~mask].tolist())
    if len(remaining) < 2:
        return None
    ref_sub = ref[~mask].copy()
    q_ids = ref.obs_names[mask].astype(str)
    q_obs = pd.DataFrame({'celltype': 'unit', 'sample_id': q_ids.to_numpy()},
                         index=ref.obs_names[mask])
    q = ad.AnnData(X=ref.X[mask], obs=q_obs, var=ref.var.copy())
    res = estimate_reference_similarity(
        q, ref_sub, sample_column='sample_id', cell_type_column='celltype', source='X',
        reference_source='X', min_reference_cells=min_cells, min_query_cells=1,
        n_top_genes=n_top_genes, exclude_technical_genes=exclude_technical_genes,
        n_top_matches=2)
    cons = res['sample_consistency'].sort_values('sample', kind='mergesort')
    sup = res['reference_support']
    n_datasets_total = int(ref_sub.obs['dataset'].nunique())
    rows = []
    for _, row in cons.iterrows():
        uid = str(row['sample'])
        loc = ref.obs.loc[uid]
        state = str(loc['cell_type'])
        top1 = str(row['top1_type'])
        top1_score = float(row['top1_score'])
        top2_score = float(row['top2_score'])
        rows.append({
            'scheme': scheme, 'unit_id': uid,
            'dataset': str(loc['dataset']), 'donor': str(loc['donor']),
            'state': state, 'n_cells': int(loc['n_cells']),
            'top1_type': top1, 'top1_score': top1_score,
            'top2_type': str(row['top2_type']), 'top2_score': top2_score,
            'margin_top1_top2': round(top1_score - top2_score, 3),
            'correct': bool(top1 == state),
            'ref_top1_n_units': int(sup.loc[top1, 'n_units']),
            'ref_top1_n_datasets': int(sup.loc[top1, 'n_datasets']),
            'ref_n_units_total': int(len(ref_sub)),
            'ref_n_datasets_total': n_datasets_total})
    return rows


def _pred_frame(rows):
    frame = pd.DataFrame(rows, columns=_PRED_COLUMNS).astype({
        'n_cells': np.int64, 'top1_score': np.float64, 'top2_score': np.float64,
        'margin_top1_top2': np.float64, 'correct': bool,
        'ref_top1_n_units': np.int64, 'ref_top1_n_datasets': np.int64,
        'ref_n_units_total': np.int64, 'ref_n_datasets_total': np.int64})
    return frame


def _age_minmax(ages):
    ages = [a for a in ages if np.isfinite(a)]
    if not ages:
        return np.nan, np.nan
    return float(min(ages)), float(max(ages))


@sctidy_io
@single_threaded
def build_state_reference(data: Data, *, state_map, dataset_column='dataset', donor_column='donor',
                          label_column='author_label', compartment=None, age_column=None,
                          source=None, min_cells=20, validate=True, n_top_genes=2000,
                          exclude_technical_genes=True, min_datasets_validated=3,
                          min_units_validated=6, min_datasets_exploratory=2,
                          min_units_exploratory=2, lodo_high_donor=1.0, lodo_high_dataset=1.0,
                          lodo_medium_donor=0.75, lodo_medium_dataset=0.5):
    """Build a pseudobulk level-3 state reference with support tiers and LODO validation.

    Sums a multi-dataset single-cell reference into one pseudobulk count row per
    (dataset, donor, state) unit, where ``state_map`` maps ``(dataset, author_label)`` to a state.
    Units below ``min_cells`` or with a missing donor age are excluded; each state is graded
    (``validated`` / ``exploratory`` / ``insufficient``); with ``validate=True`` every unit is
    scored against the remaining units, holding out donors and then datasets.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object single-cell reference; ``var_names`` must be unique and the input
        not backed.
    state_map : required
        Non-empty mapping ``{(dataset, author_label): state}``; labels mapped to the same state are
        merged.
    dataset_column : default 'dataset'
        Obs column of dataset labels; values must be non-empty.
    donor_column : default 'donor'
        Obs column of donor labels; values must be non-empty.
    label_column : default 'author_label'
        Obs column of author labels; missing labels are ignored.
    compartment : default None
        Optional compartment name recorded in the support table.
    age_column : default None
        Optional numeric obs column of donor age; one age per (dataset, donor), a missing age
        excludes that donor's units.
    source : default None
        Count source passed to ``aggregate_pseudobulk``; ``None`` uses the registered counts
        source.
    min_cells : default 20
        Minimum cells per (dataset, donor, state) unit.
    validate : default True
        Run donor-level and dataset-level leave-one-out validation.
    n_top_genes : default 2000
        Number of variable genes passed to ``estimate_reference_similarity`` in each LODO fold.
    exclude_technical_genes : default True
        Bool; drop technical genes from the similarity gene set in each LODO fold.
    min_datasets_validated : default 3
        Minimum datasets for the ``validated`` support tier.
    min_units_validated : default 6
        Minimum units for the ``validated`` support tier.
    min_datasets_exploratory : default 2
        Minimum datasets for the ``exploratory`` support tier.
    min_units_exploratory : default 2
        Minimum units for the ``exploratory`` support tier.
    lodo_high_donor : default 1.0
        Donor-level LODO accuracy at or above which confidence can be ``high``.
    lodo_high_dataset : default 1.0
        Dataset-level LODO accuracy at or above which confidence can be ``high``.
    lodo_medium_donor : default 0.75
        Donor-level LODO accuracy at or above which confidence can be ``medium``.
    lodo_medium_dataset : default 0.5
        Dataset-level LODO accuracy at or above which confidence can be ``medium``.

    Returns
    -------
    ``dict`` with keys ``reference`` (pseudobulk count AnnData with one row per unit named
    ``dataset|donor|state`` and obs ``cell_type, dataset, donor, n_cells, total_counts, age,
    author_label``; ``uns['sctidy']['state_reference']`` records the parameters, states, datasets
    and summary/support/lodo tables), ``support`` (table indexed by ``reference_cell_type`` with
    ``compartment, n_units, n_donors, n_datasets, n_cells, age_min, age_max, datasets,
    lodo_confidence, support_tier``), ``lodo`` (``None`` when ``validate=False``, else dict with
    ``donor_predictions``, ``dataset_predictions``, ``summary`` and ``skipped``), ``excluded``
    (dropped units with ``reason`` ``below_min_cells`` or ``missing_age``) and ``parameters``. No
    files written.

    Examples
    --------
    >>> from sctidy.annotation.state_reference import build_state_reference
    >>> out = build_state_reference(podocytes, state_map={('fetal1', 'podocyte_mature'): 'mature'}, age_column='age')
    """
    from sctidy.core.single_cell import _shared_copy
    from sctidy.stats.sample_analysis import aggregate_pseudobulk

    states = _parse_state_map(state_map)
    _obs_column(data, dataset_column, 'dataset_column')
    _obs_column(data, donor_column, 'donor_column')
    _obs_column(data, label_column, 'label_column')
    if compartment is not None and (not isinstance(compartment, str) or not compartment.strip()):
        raise ValueError('compartment must be None or a non-empty string')
    if age_column is not None:
        _obs_column(data, age_column, 'age_column')
    min_cells = _int(min_cells, 'min_cells')
    n_top_genes = _int(n_top_genes, 'n_top_genes')
    min_datasets_validated = _int(min_datasets_validated, 'min_datasets_validated')
    min_units_validated = _int(min_units_validated, 'min_units_validated')
    min_datasets_exploratory = _int(min_datasets_exploratory, 'min_datasets_exploratory')
    min_units_exploratory = _int(min_units_exploratory, 'min_units_exploratory')
    validate = _bool(validate, 'validate')
    exclude_technical_genes = _bool(exclude_technical_genes, 'exclude_technical_genes')
    lodo_high_donor = _unit_float(lodo_high_donor, 'lodo_high_donor')
    lodo_high_dataset = _unit_float(lodo_high_dataset, 'lodo_high_dataset')
    lodo_medium_donor = _unit_float(lodo_medium_donor, 'lodo_medium_donor')
    lodo_medium_dataset = _unit_float(lodo_medium_dataset, 'lodo_medium_dataset')
    if not isinstance(data, ad.AnnData):
        raise TypeError('data must be an AnnData or sctidy_object')
    if data.isbacked:
        raise ValueError('data: backed AnnData is unsupported; call to_memory() explicitly')
    if not data.var_names.is_unique:
        raise ValueError('data.var_names must be unique')
    if data.n_obs == 0:
        raise ValueError('data has no cells')

    obs = data.obs
    ds_all = _parse_obs_strings(obs, dataset_column, 'dataset_column', allow_missing=False)
    dn_all = _parse_obs_strings(obs, donor_column, 'donor_column', allow_missing=False)
    lb_all = _parse_obs_strings(obs, label_column, 'label_column', allow_missing=True)
    keep = np.asarray([lb is not None and (d, lb) in states
                       for d, lb in zip(ds_all, lb_all)], dtype=bool)
    if not keep.any():
        raise ValueError('no cells match state_map')
    cell_idx = np.flatnonzero(keep)
    ds, dn, lb = ds_all[keep], dn_all[keep], lb_all[keep]
    st = np.asarray([states[(d, l)] for d, l in zip(ds, lb)], dtype=object)
    ages = None if age_column is None else _donor_ages(obs.iloc[cell_idx], age_column, ds, dn)
    src = resolve_source(data, source, COUNTS)
    all_datasets = sorted(set(ds_all.tolist()))
    parts = []
    excluded_rows = []
    for ds_name in sorted(set(ds.tolist())):
        mask = ds == ds_name
        work = _shared_copy(data[cell_idx[mask]])
        work.obs[_SAMPLE] = np.asarray(dn[mask], dtype=object)
        work.obs[_GROUP] = np.asarray(st[mask], dtype=object)
        pb = aggregate_pseudobulk(work, sample_column=_SAMPLE, groupby=_GROUP, source=src,
                                  min_cells=1, missing='error')
        labels_of = {}
        for d0, s0, l0 in zip(dn[mask], st[mask], lb[mask]):
            labels_of.setdefault((str(d0), str(s0)), set()).add(str(l0))
        counts = sparse.csr_matrix(pb.X, dtype=np.int64)
        for i in range(pb.n_obs):
            d0 = str(pb.obs['sample_id'].iloc[i])
            s0 = str(pb.obs['group'].iloc[i])
            n0 = int(pb.obs['n_cells'].iloc[i])
            author_label = ';'.join(sorted(labels_of[(d0, s0)]))
            age = np.nan if ages is None else ages.get((ds_name, d0))
            if n0 < min_cells:
                excluded_rows.append({'dataset': ds_name, 'donor': d0, 'state': s0,
                                      'author_label': author_label, 'n_cells': n0,
                                      'reason': 'below_min_cells'})
                continue
            if age_column is not None and age is None:
                excluded_rows.append({'dataset': ds_name, 'donor': d0, 'state': s0,
                                      'author_label': author_label, 'n_cells': n0,
                                      'reason': 'missing_age'})
                continue
            parts.append({'dataset': ds_name, 'donor': d0, 'state': s0, 'n_cells': n0,
                          'author_label': author_label,
                          'age': np.nan if age is None else float(age),
                          'row': counts[i]})
    if not parts:
        raise ValueError('no units remain after applying min_cells and age exclusions')
    states_sorted = sorted({p['state'] for p in parts})
    if len(states_sorted) < 2:
        raise ValueError('state reference needs at least two states after exclusion')
    parts.sort(key=lambda p: (p['dataset'], p['donor'], p['state']))
    names = [f"{p['dataset']}|{p['donor']}|{p['state']}" for p in parts]
    if not pd.Index(names).is_unique:
        raise ValueError('unit names (dataset|donor|state) collide; dataset, donor or '
                         'state labels must not contain a colliding "|" combination')
    matrix = sparse.csr_matrix(sparse.vstack([p['row'] for p in parts], format='csr'),
                               dtype=np.int64)
    ref_obs = pd.DataFrame({
        'cell_type': np.asarray([p['state'] for p in parts], dtype=object),
        'dataset': np.asarray([p['dataset'] for p in parts], dtype=object),
        'donor': np.asarray([p['donor'] for p in parts], dtype=object),
        'n_cells': np.asarray([p['n_cells'] for p in parts], dtype=np.int64),
        'total_counts': np.asarray(matrix.sum(axis=1)).ravel().astype(np.int64),
        'age': np.asarray([p['age'] for p in parts], dtype=np.float64),
        'author_label': np.asarray([p['author_label'] for p in parts], dtype=object)},
        index=pd.Index(names))
    ref = ad.AnnData(
        X=matrix, obs=ref_obs,
        var=pd.DataFrame(index=pd.Index(data.var_names.astype(str))))
    parameters = {
        'state_map': {key: value for key, value in states.items()},
        'dataset_column': dataset_column, 'donor_column': donor_column,
        'label_column': label_column, 'compartment': compartment, 'age_column': age_column,
        'source': src, 'min_cells': min_cells, 'validate': validate,
        'n_top_genes': n_top_genes, 'exclude_technical_genes': exclude_technical_genes,
        'min_datasets_validated': min_datasets_validated,
        'min_units_validated': min_units_validated,
        'min_datasets_exploratory': min_datasets_exploratory,
        'min_units_exploratory': min_units_exploratory,
        'lodo_high_donor': lodo_high_donor, 'lodo_high_dataset': lodo_high_dataset,
        'lodo_medium_donor': lodo_medium_donor, 'lodo_medium_dataset': lodo_medium_dataset}
    excluded = pd.DataFrame(excluded_rows, columns=['dataset', 'donor', 'state', 'author_label',
                                                    'n_cells', 'reason'])
    excluded = excluded.astype({'n_cells': np.int64})
    if len(excluded):
        excluded = excluded.sort_values(['dataset', 'donor', 'state', 'author_label'],
                                        kind='mergesort').reset_index(drop=True)

    support_rows = []
    for state in states_sorted:
        part = ref.obs[ref.obs['cell_type'].to_numpy(dtype=object) == state]
        age_min, age_max = _age_minmax(part['age'].to_numpy(dtype=float).tolist())
        n_datasets = int(part['dataset'].nunique())
        n_units = int(len(part))
        if n_datasets >= min_datasets_validated and n_units >= min_units_validated:
            tier = 'validated'
        elif n_datasets >= min_datasets_exploratory and n_units >= min_units_exploratory:
            tier = 'exploratory'
        else:
            tier = 'insufficient'
        support_rows.append({
            'reference_cell_type': state, 'compartment': compartment,
            'n_units': np.int64(n_units), 'n_donors': np.int64(part['donor'].nunique()),
            'n_datasets': np.int64(n_datasets), 'n_cells': np.int64(part['n_cells'].sum()),
            'age_min': age_min, 'age_max': age_max,
            'datasets': ';'.join(sorted(part['dataset'].unique().tolist())),
            'lodo_confidence': None, 'support_tier': tier})
    support = pd.DataFrame(support_rows, columns=[
        'reference_cell_type', 'compartment', 'n_units', 'n_donors', 'n_datasets', 'n_cells',
        'age_min', 'age_max', 'datasets', 'lodo_confidence', 'support_tier'])
    support = support.set_index('reference_cell_type')
    support.index.name = 'reference_cell_type'
    for col in ('compartment', 'lodo_confidence', 'support_tier'):
        support[col] = support[col].astype(object)
    for col in ('n_units', 'n_donors', 'n_datasets', 'n_cells'):
        support[col] = support[col].astype(np.int64)
    for col in ('age_min', 'age_max'):
        support[col] = support[col].astype(np.float64)

    lodo_summary = None
    if validate:
        donor_rows, dataset_rows, skipped = [], [], []
        for donor_name in sorted(ref.obs['donor'].unique().tolist()):
            mask = ref.obs['donor'].to_numpy(dtype=object) == donor_name
            rows = _lodo_predictions(ref, mask, 'donor', min_cells=min_cells,
                                     n_top_genes=n_top_genes,
                                     exclude_technical_genes=exclude_technical_genes)
            if rows is None:
                skipped.append({'scheme': 'donor', 'held_out': donor_name,
                                'reason': 'fewer_than_two_states'})
            else:
                donor_rows.extend(rows)
        for dataset_name in sorted(ref.obs['dataset'].unique().tolist()):
            mask = ref.obs['dataset'].to_numpy(dtype=object) == dataset_name
            rows = _lodo_predictions(ref, mask, 'dataset', min_cells=min_cells,
                                     n_top_genes=n_top_genes,
                                     exclude_technical_genes=exclude_technical_genes)
            if rows is None:
                skipped.append({'scheme': 'dataset', 'held_out': dataset_name,
                                'reason': 'fewer_than_two_states'})
            else:
                dataset_rows.extend(rows)
        donor_pred = _pred_frame(donor_rows)
        dataset_pred = _pred_frame(dataset_rows)
        summary_rows = []
        for state in states_sorted:
            part = ref.obs[ref.obs['cell_type'].to_numpy(dtype=object) == state]
            row = {'state': state, 'n_units': int(len(part)),
                   'n_donors': int(part['donor'].nunique()),
                   'n_datasets': int(part['dataset'].nunique()),
                   'n_cells': int(part['n_cells'].sum())}
            for scheme, pred in (('donor', donor_pred), ('dataset', dataset_pred)):
                mine = pred[pred['state'].to_numpy(dtype=object) == state]
                n = int(len(mine))
                correct = int(mine['correct'].sum()) if n else 0
                row[f'{scheme}_lodo_n'] = n
                row[f'{scheme}_lodo_correct'] = correct
                row[f'{scheme}_lodo_frac'] = round(correct / n, 3) if n else np.nan
            high = (row['donor_lodo_n'] > 0 and row['dataset_lodo_n'] > 0
                    and row['donor_lodo_frac'] >= lodo_high_donor
                    and row['dataset_lodo_frac'] >= lodo_high_dataset)
            medium = (row['donor_lodo_n'] > 0 and row['dataset_lodo_n'] > 0
                      and row['donor_lodo_frac'] >= lodo_medium_donor
                      and row['dataset_lodo_frac'] >= lodo_medium_dataset)
            row['lodo_confidence'] = 'high' if high else ('medium' if medium else 'low')
            summary_rows.append(row)
        lodo_summary = pd.DataFrame(summary_rows, columns=_SUMMARY_COLUMNS)
        lodo_summary = lodo_summary.astype({
            'n_units': np.int64, 'n_donors': np.int64, 'n_datasets': np.int64,
            'n_cells': np.int64, 'donor_lodo_n': np.int64, 'donor_lodo_correct': np.int64,
            'dataset_lodo_n': np.int64, 'dataset_lodo_correct': np.int64,
            'donor_lodo_frac': np.float64, 'dataset_lodo_frac': np.float64,
            'lodo_confidence': object})
        support['lodo_confidence'] = (
            lodo_summary.set_index('state')['lodo_confidence'].reindex(support.index))
        skipped_frame = pd.DataFrame(skipped, columns=['scheme', 'held_out', 'reason'])
        lodo = {'donor_predictions': donor_pred, 'dataset_predictions': dataset_pred,
                'summary': lodo_summary, 'skipped': skipped_frame}
    else:
        lodo = None

    ds_rows = []
    for ds_name in all_datasets:
        part = ref.obs[ref.obs['dataset'].to_numpy(dtype=object) == ds_name]
        age_min, age_max = _age_minmax(part['age'].to_numpy(dtype=float).tolist())
        ds_rows.append({'dataset': ds_name, 'units': int(len(part)),
                        'donors': int(part['donor'].nunique()),
                        'n_cells': int(part['n_cells'].sum()),
                        'age_min': age_min, 'age_max': age_max})
    datasets_table = pd.DataFrame(ds_rows, columns=['dataset', 'units', 'donors', 'n_cells',
                                                    'age_min', 'age_max'])
    summary_rows = []
    for row in support.reset_index().to_dict('records'):
        state = row['reference_cell_type']
        ages = ref.obs.loc[ref.obs['cell_type'].to_numpy(dtype=object) == state,
                           'age'].to_numpy(dtype=float).tolist()
        age_min, age_max = _age_minmax(ages)
        summary_rows.append({
            'cell_type': state, 'units': int(row['n_units']), 'donors': int(row['n_donors']),
            'datasets': int(row['n_datasets']), 'n_cells': int(row['n_cells']),
            'age_min': age_min, 'age_max': age_max})
    summary_table = pd.DataFrame(summary_rows, columns=[
        'cell_type', 'units', 'donors', 'datasets', 'n_cells', 'age_min', 'age_max'])
    summary_table = summary_table.astype({
        'units': np.int64, 'donors': np.int64, 'datasets': np.int64, 'n_cells': np.int64,
        'age_min': np.float64, 'age_max': np.float64})
    ref.uns['sctidy'] = {
        'data_type': 'bulk', 'value_type': 'counts', 'sources': {'X': {'kind': 'counts'}},
        'state_reference': {
            'kind': _KIND, 'parameters': dict(parameters), 'n_units': int(ref.n_obs),
            'n_genes': int(ref.n_vars), 'states': list(states_sorted),
            'datasets': datasets_table, 'summary': summary_table,
            'support': support.copy(),
            'lodo_summary': None if lodo_summary is None else lodo_summary.copy()}}
    return {'reference': ref, 'support': support, 'lodo': lodo, 'excluded': excluded,
            'parameters': parameters}
