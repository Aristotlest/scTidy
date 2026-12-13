"""Effect comparisons for whole-unit deletions. No pooled significance tests."""
import numpy as np
import pandas as pd


class _RefitUnavailable(ValueError):
    """A known design or filtering constraint that a deletion may violate."""

    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def _effect_changes(table, unit_column, effect):
    full = table['full_effect'].to_numpy(dtype=float)
    reduced = table['effect_without_unit'].to_numpy(dtype=float)
    table['effect_change'] = reduced - full
    # Near-zero roundoff in a fitted null coefficient is not a reversal.
    tol = 100 * np.finfo(float).eps
    reversed_sign = ((full > tol) & (reduced < -tol)) | ((full < -tol) & (reduced > tol))
    flags = pd.array(reversed_sign, dtype='boolean')
    flags[~np.isfinite(full) | ~np.isfinite(reduced)] = pd.NA
    table['direction_reversed'] = flags
    table.attrs.update(unit_column=unit_column, effect=effect, zero_tolerance=tol)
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
    base = result[[key]].copy()
    base.attrs.clear()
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
            if not result[key].equals(reduced[key]):
                raise RuntimeError(f'unit deletion changed the {key} axis')
            block['effect_without_unit'] = reduced[effect].to_numpy()
            block['status'] = _effect_status(reduced, effect)
        blocks.append(block)
    table = _effect_changes(pd.concat(blocks, ignore_index=True), unit_column, effect)
    return {'result': result, 'leave_one_out': table}
