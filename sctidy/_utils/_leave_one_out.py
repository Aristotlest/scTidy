"""Effect comparisons for whole-unit deletions. No pooled significance tests."""
import json

import numpy as np
import pandas as pd


class _RefitUnavailable(ValueError):
    """A known design or filtering constraint that a deletion may violate."""

    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def _design_signature(frame, unit, condition, covariates=()):
    """Order-independent multiset of within-unit designs, without donor labels."""
    from hashlib import sha256

    fields = [condition, *covariates]
    values = pd.util.hash_pandas_object(frame[fields], index=False).to_numpy()
    groups = frame.groupby(unit, observed=True, sort=False).indices
    rows = sorted(tuple(sorted(map(int, values[pos]))) for pos in groups.values())
    return sha256(json.dumps(rows).encode()).hexdigest()


def _audit(table, function, *, source, parameters, support, limitation, exclusions=None):
    """Attach a detached, JSON-safe record. Never include matrices or fitted objects."""
    from sctidy import __version__

    record = dict(schema_version=1, sctidy_version=__version__, function=function,
                  source=source, parameters=parameters, unit_column=table.attrs['unit_column'],
                  effect=table.attrs['effect'], change='reduced minus full',
                  zero_tolerance=table.attrs.get('zero_tolerance'),
                  support=dict(support, n_units=table.omitted_unit.nunique(), n_comparisons=len(table)),
                  exclusions=exclusions or [],
                  full_status_by_comparison=table.full_status.value_counts().to_dict(),
                  deletion_status=table.status.value_counts().to_dict(),
                  limitation=limitation)
    if 'direction_reversed' in table:
        record['n_reversals'] = int(table.direction_reversed.sum())
        record['n_comparable'] = int(table.direction_reversed.count())
    # NumPy scalar parameters and user-supplied labels need plain JSON values.
    table.attrs['audit'] = json.loads(json.dumps(
        record, allow_nan=False, default=lambda x: x.tolist() if isinstance(x, (np.generic, np.ndarray)) else str(x)))
    return table


def _effect_changes(table, unit_column, effect, *, signed=True):
    full = table['full_effect'].to_numpy(dtype=float)
    reduced = table['effect_without_unit'].to_numpy(dtype=float)
    table['effect_change'] = reduced - full
    table.attrs.update(unit_column=unit_column, effect=effect)
    if not signed:
        return table
    # Near-zero roundoff in a fitted null coefficient is not a reversal.
    tol = 100 * np.finfo(float).eps
    reversed_sign = ((full > tol) & (reduced < -tol)) | ((full < -tol) & (reduced > tol))
    flags = pd.array(reversed_sign, dtype='boolean')
    flags[~np.isfinite(full) | ~np.isfinite(reduced)] = pd.NA
    table['direction_reversed'] = flags
    table.attrs['zero_tolerance'] = tol
    return table


def _effect_status(result, effect):
    if 'status' in result:
        return result['status'].to_numpy()
    return np.where(~result['passed_filter'], 'filtered',
                    np.where(np.isfinite(result[effect]), 'ok', 'nonfinite_effect'))


def _unit_refits(result, units, unit_column, key, effect, fit):
    """Compare refits on the same declared row axis, retaining failed deletions."""
    blocks = []
    unique = pd.unique(units)
    keys = [key] if isinstance(key, str) else key
    base = pd.DataFrame({name: result[name] for name in keys})
    base['full_effect'] = result[effect]
    base['full_status'] = _effect_status(result, effect)
    base['n_units_remaining'] = len(unique) - 1
    for unit in unique:
        block = base.copy()
        block['omitted_unit'] = unit
        try:
            reduced = fit(units != unit)
        except _RefitUnavailable as exc:
            block['effect_without_unit'] = np.nan
            block['status'] = exc.status
        else:
            if any(not result[name].equals(reduced[name]) for name in keys):
                raise RuntimeError(f'unit deletion changed the {key} axis')
            block['effect_without_unit'] = reduced[effect].to_numpy()
            block['status'] = _effect_status(reduced, effect)
        blocks.append(block)
    table = _effect_changes(pd.concat(blocks, ignore_index=True), unit_column, effect)
    return {'result': result, 'leave_one_out': table}
