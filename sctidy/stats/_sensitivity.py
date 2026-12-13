"""Validation and scoring of leave-one-unit-out tables. No source refits."""
from copy import deepcopy

import numpy as np
import pandas as pd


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
    summary, events = report['summary'], report['events']
    comparable = summary.n_comparable_methods.ge(2).to_numpy()
    if not comparable.any():
        raise ValueError('the panel needs a unit with at least two comparable methods')
    records = summary.attrs['audit']['inputs']
    panel, support = {}, {}
    for name, result in results.items():
        record = records[name]
        table = result['leave_one_out'] if isinstance(result, Mapping) else result
        keys = _DIAGNOSTIC_KEYS[record['function']]
        targets = table[keys].drop_duplicates()
        hashes = pd.util.hash_pandas_object(targets, index=False).to_numpy()
        panel[name] = {key: record[key] for key in ('function', 'source', 'parameters',
                                                   'unit_column', 'effect', 'sctidy_version')}
        panel[name]['targets'] = sha256(np.sort(hashes).astype('<u8').tobytes()).hexdigest()
        if 'condition' in record['parameters'] or record['function'] == 'compare_spatial_neighborhoods':
            if 'design' not in record['support']:
                raise ValueError(f'{name}: missing panel design, rerun the source analysis')
            panel[name]['design'] = record['support']['design']
        # Compare target-specific availability and support after each deletion.
        counts = [k for k in ('n_reference_remaining', 'n_contrast_remaining', 'n_eligible_remaining')
                  if k in table]
        valid = np.isfinite(table.full_effect) & np.isfinite(table.effect_without_unit)
        rows = table[keys + counts].assign(comparable=valid)
        values = pd.util.hash_pandas_object(rows, index=False).to_numpy()
        groups = table.groupby('omitted_unit', observed=True, sort=False).indices
        support[name] = {unit: sha256(np.sort(values[pos]).astype('<u8').tobytes()).hexdigest()
                         for unit, pos in groups.items()}
    # Preserve cross-analysis overlap, while allowing different donor names between panels.
    profiles = sorted(tuple(support[k].get(unit, '') for k in sorted(support))
                      for unit in summary.omitted_unit)
    signature = dict(analyses=panel, coverage=sha256(repr(profiles).encode()).hexdigest())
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
