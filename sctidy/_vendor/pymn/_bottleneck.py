"""NumPy/SciPy stand-ins for the four bottleneck functions pyMN calls (scTidy addition).

bottleneck is not an scTidy dependency, so the vendored modules import this file
as ``bottleneck``. Each function keeps the bottleneck result for the finite inputs
pyMN passes: average ranks for ties as float64, NaN-skipping sums, and a median
that propagates NaN. ``nansum`` uses NumPy pairwise summation instead of
bottleneck's sequential loop, so sums can differ in the last bits; the oracle test
compares the vendored results with the installed pyMN under a tolerance.
"""
import numpy as np
from scipy import stats


def rankdata(a, axis=None):
    """bottleneck.rankdata: average ranks for ties, float64; ``axis=None`` ranks the flattened array."""
    return stats.rankdata(np.asarray(a), method='average', axis=axis).astype(np.float64, copy=False)


def nanrankdata(a, axis=None):
    """bottleneck.nanrankdata: like ``rankdata`` but NaN stays NaN and is not ranked."""
    return stats.rankdata(np.asarray(a, dtype=np.float64), method='average', axis=axis,
                          nan_policy='omit').astype(np.float64, copy=False)


def nansum(a, axis=None):
    """bottleneck.nansum: sum treating NaN as zero."""
    return np.nansum(a, axis=axis)


def median(a, axis=None):
    """bottleneck.median: median along ``axis``; NaN propagates as in bottleneck."""
    return np.median(a, axis=axis)
