"""Ambient RNA ("soup") estimation and subtraction-based count correction.

This module is an independent clean-room implementation of the ambient RNA
method described in

    Young MD, Behjati S. SoupX removes ambient RNA contamination from
    droplet-based single-cell RNA sequencing data. GigaScience 2020;
    9(12):giaa151. doi:10.1093/gigascience/giaa151

It was written solely from the paper, its Supplementary Methods, the prose of
the public SoupX help pages, black-box behaviour of exported SoupX functions,
and the scTidy clean-room specification (docs/cleanroom/soupx/).  It contains
no SoupX source code and is not derived from any earlier port.

Copyright (C) 2026 scTidy contributors.
SPDX-License-Identifier: GPL-3.0-or-later

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version.  This program is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
details.

Public functions
----------------
estimate_ambient_profile
    Per-capture ambient profile from low-UMI droplets of the unfiltered matrix.
estimate_ambient_contamination
    Known-negative (manual) Poisson estimate of the contamination fraction.
auto_estimate_ambient_contamination
    Marker-based automatic estimate with a Gamma prior and posterior mixture.
correct_ambient_counts
    Constrained subtraction of rho * N counts per cell or per cluster.

Deliberate deviations from the SoupX help text / paper (see docs/AMBIENT_RNA.md
and docs/cleanroom/soupx/):

* ``prior_rho`` is the *mode* of the Gamma prior, as the autoEstCont help
  page states (the paper and vignette describe it as the mean).
* The automatic mode search covers ``[0, maximum_contamination]`` (no lower
  bound of 0.01); the reported interval is the equal-tailed interval of the
  truncated posterior mixture (not R's summary).
* Both marker filters are strict: ``tfidf > tfidf_min`` and
  ``ambient_prob > quantile``.  This matches black-box SoupX 1.6.2, which
  drops a gene whose soup fraction equals the quantile, although the help
  text describes the soup-quantile filter as "at or above".
* A marker's own (highest tf-idf) cluster never contributes evidence.
* ``called_cells`` are excluded from the ambient pool (estimateSoup does
  not exclude them); removal that the positive-profile genes or cells cannot
  absorb is reported as ``unallocated`` rather than spread elsewhere.
* All functions are non-mutating and return detached copies; nothing is
  written to disk and the global NumPy random state is not touched.
"""
from __future__ import annotations

import copy
import hashlib
import numbers
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy import optimize, special, stats
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy._r.stats import p_adjust_bh
from sctidy.core._boundary import sctidy_io

__all__ = [
    'estimate_ambient_profile',
    'estimate_ambient_contamination',
    'auto_estimate_ambient_contamination',
    'correct_ambient_counts',
]

#: Evidence pairs below this count flag an automatic estimate as low support.
LOW_SUPPORT_EVIDENCE = 10
#: Relative tolerance used to treat a cluster-level removal as complete.
FULL_REMOVAL_TOLERANCE = 1e-9
#: Number of equally spaced probes used for the posterior mode search.
MODE_GRID_POINTS = 1001

_SUCCESS = 'estimated'


# ---------------------------------------------------------------------------
# Generic validation helpers
# ---------------------------------------------------------------------------

def _is_bool(x):
    return isinstance(x, (bool, np.bool_))


def _is_real(x):
    return isinstance(x, numbers.Real) and not _is_bool(x)


def _is_int(x):
    return isinstance(x, numbers.Integral) and not _is_bool(x)


def _finite_real(value, name):
    if not _is_real(value) or not np.isfinite(float(value)):
        raise ValueError(f'{name} must be a finite real number (not bool); got {value!r}.')
    return float(value)


def _positive_int(value, name):
    if not _is_int(value) or int(value) <= 0:
        raise ValueError(f'{name} must be a positive integer (not bool); got {value!r}.')
    return int(value)


def _check_bool(value, name):
    if not _is_bool(value):
        raise ValueError(f'{name} must be a bool; got {value!r}.')
    return bool(value)


def _deep(obj):
    """Deep copy that also detaches Python objects stored inside pandas tables."""
    if isinstance(obj, pd.DataFrame):
        out = obj.copy(deep=True)
        for j in range(out.shape[1]):
            if out.dtypes.iloc[j] == object:
                column = out.iloc[:, j]
                values = np.empty(len(column), dtype=object)
                for i, v in enumerate(column.tolist()):
                    values[i] = _deep(v)
                out.isetitem(j, values)
        out.attrs = _deep(dict(obj.attrs))
        return out
    if isinstance(obj, pd.Series):
        out = obj.copy(deep=True)
        if out.dtype == object:
            values = np.empty(len(out), dtype=object)
            for i, v in enumerate(obj.tolist()):
                values[i] = _deep(v)
            out = pd.Series(values, index=obj.index.copy(), name=obj.name, dtype=object)
        out.attrs = _deep(dict(obj.attrs))
        return out
    if isinstance(obj, dict):
        return {k: _deep(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_deep(v) for v in obj)
    return copy.deepcopy(obj)


def _unwrap(obj, name):
    import anndata as ad
    adata = obj
    if not isinstance(adata, ad.AnnData):
        inner = getattr(obj, 'adata', None)
        if isinstance(inner, ad.AnnData):
            adata = inner
        else:
            raise TypeError(f'{name} must be an AnnData or a sctidy_object wrapping AnnData.')
    if getattr(adata, 'isbacked', False):
        raise ValueError(f'{name} is backed on disk; call .to_memory() explicitly first.')
    return adata


def _check_ids(values, what):
    ids = pd.Index(values)
    if len(ids) == 0:
        raise ValueError(f'{what} must not be empty.')
    if not all(isinstance(v, str) and v != '' for v in ids):
        raise ValueError(f'{what} must be non-empty strings.')
    if not ids.is_unique:
        raise ValueError(f'{what} must be unique.')
    return ids


def _source_matrix(adata, source, counts_source):
    """Return (csr float64 copy, gene Index) of a validated count source."""
    if not isinstance(source, str):
        raise ValueError("source must be 'X', 'layer:<key>' or 'raw'.")
    counts_source = _check_bool(counts_source, 'counts_source')
    if source == 'X':
        matrix, genes = adata.X, adata.var_names
    elif source == 'raw':
        if adata.raw is None:
            raise ValueError("source='raw' requested but AnnData.raw is None.")
        matrix, genes = adata.raw.X, adata.raw.var_names
    elif source.startswith('layer:') and len(source) > 6:
        key = source[6:]
        if key not in adata.layers:
            raise ValueError(f'layer {key!r} is absent.')
        matrix, genes = adata.layers[key], adata.var_names
    else:
        raise ValueError("source must be 'X', 'layer:<key>' or 'raw'.")
    if matrix is None:
        raise ValueError(f'source {source!r} has no matrix.')
    # Provenance: registered kind wins over counts_source.
    registry = adata.uns.get('sctidy') if hasattr(adata.uns, 'get') else None
    sources = registry.get('sources') if isinstance(registry, dict) else None
    entry = sources.get(source) if isinstance(sources, dict) else None
    if entry is not None:
        kind = entry.get('kind') if isinstance(entry, dict) else None
        if kind != 'counts':
            raise ValueError(f'source {source!r} is registered as kind {kind!r}, not counts.')
    elif not counts_source:
        raise ValueError(f'source {source!r} is not registered as counts; pass '
                         'counts_source=True to declare raw UMI counts explicitly.')
    dtype = getattr(matrix, 'dtype', None)
    if dtype is None or np.dtype(dtype) == np.bool_ or np.dtype(dtype).kind not in 'iuf':
        raise TypeError(f'source {source!r} must hold integer-valued numeric counts; got {dtype}.')
    if sparse.issparse(matrix):
        csr = sparse.csr_matrix(matrix, dtype=np.float64, copy=True)
    else:
        csr = sparse.csr_matrix(np.asarray(matrix, dtype=np.float64))
    data = csr.data
    if data.size:
        if not np.isfinite(data).all():
            raise ValueError(f'source {source!r} contains non-finite values.')
        if (data < 0).any():
            raise ValueError(f'source {source!r} contains negative values.')
        if (data != np.floor(data)).any():
            raise ValueError(f'source {source!r} contains non-integer values.')
    csr.eliminate_zeros()
    csr.sort_indices()
    if csr.shape[0] != adata.n_obs:
        raise ValueError(f'source {source!r} has invalid dimensions.')
    genes = _check_ids(genes, 'gene identifiers (var_names)')
    if len(genes) != csr.shape[1]:
        raise ValueError(f'source {source!r} has invalid gene dimensions.')
    return csr, genes


def _labels(adata, key, what):
    if not isinstance(key, str) or key not in adata.obs.columns:
        raise ValueError(f'{what} {key!r} is not an obs column.')
    values = adata.obs[key].to_numpy(dtype=object)
    if not all(isinstance(v, str) for v in values):
        raise ValueError(f'obs[{key!r}] labels must be non-missing strings (no coercion).')
    return values.astype(str).astype(object)


# ---------------------------------------------------------------------------
# Fingerprints and the profile contract
# ---------------------------------------------------------------------------

_EMPTY_DIGEST = hashlib.sha256(b'').hexdigest()


def _fingerprints(csr, positions=None):
    """SHA-256 of little-endian int64 (raw_gene_position, count) pairs per row."""
    m = csr
    if positions is not None:
        m = sparse.csr_matrix((csr.data, np.asarray(positions)[csr.indices], csr.indptr),
                              shape=csr.shape, copy=True)
        m.sort_indices()
    pairs = np.empty((m.nnz, 2), dtype='<i8')
    pairs[:, 0] = m.indices
    pairs[:, 1] = np.rint(m.data)
    buffer = memoryview(pairs.tobytes())
    indptr = m.indptr
    out = np.empty(m.shape[0], dtype=object)
    for i in range(m.shape[0]):
        s, e = indptr[i], indptr[i + 1]
        out[i] = _EMPTY_DIGEST if s == e else hashlib.sha256(buffer[16 * s:16 * e]).hexdigest()
    return out


def _validate_profile(profile):
    if not isinstance(profile, dict) or 'profile' not in profile or 'raw_membership' not in profile:
        raise ValueError("profile must be the dict returned by estimate_ambient_profile.")
    table = profile['profile']
    membership = profile['raw_membership']
    if not isinstance(table, pd.DataFrame) or not isinstance(membership, pd.DataFrame):
        raise ValueError("profile['profile'] and profile['raw_membership'] must be DataFrames.")
    if not table.columns.is_unique:
        raise ValueError('profile capture columns must be unique.')
    if not all(isinstance(c, str) for c in table.columns):
        raise ValueError('profile capture columns must be strings.')
    _check_ids(table.index, 'profile genes')
    values = table.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('profile values must be finite and non-negative.')
    if not {'capture', 'fingerprint'} <= set(membership.columns) or not membership.index.is_unique:
        raise ValueError('profile raw_membership is malformed.')
    params = profile.get('params')
    if isinstance(params, dict) and 'genes' in params:
        if list(params['genes']) != list(table.index):
            raise ValueError('profile gene order differs from its raw membership gene order.')
    return table, membership, values


def _match_cells(csr, genes, barcodes, captures, profile):
    """Cell <-> raw provenance check; returns (gene positions, profile values)."""
    table, membership, values = _validate_profile(profile)
    gene_order = table.index
    if len(genes) != len(gene_order) or set(genes) != set(gene_order):
        raise ValueError('cell source genes must equal the raw source gene set exactly.')
    positions = gene_order.get_indexer(genes)
    missing = sorted(set(captures) - set(table.columns))
    if missing:
        raise ValueError(f'cell capture labels absent from the profile: {missing[:5]}.')
    rows = membership.index.get_indexer(pd.Index(barcodes))
    if (rows < 0).any():
        bad = list(pd.Index(barcodes)[rows < 0][:5])
        raise ValueError(f'cell barcodes absent from the raw droplet membership: {bad}.')
    raw_captures = membership['capture'].to_numpy(dtype=object)[rows]
    if (raw_captures != captures).any():
        raise ValueError('cell capture labels differ from their raw droplet capture.')
    fingerprints = _fingerprints(csr, positions)
    if (membership['fingerprint'].to_numpy(dtype=object)[rows] != fingerprints).any():
        raise ValueError('cell counts differ from their raw droplet counts (fingerprint mismatch).')
    return positions, table, values


def _cell_counts_source(cells, source):
    """Counts source of the called cells: ``source``, or for ``None`` the registered counts source."""
    from sctidy.core._sources import COUNTS, resolve_source
    return resolve_source(cells, source, COUNTS)


def _prepare_cells(cells, source, capture_key, counts_source, profile, cluster_key=None):
    adata = _unwrap(cells, 'cells')
    if cluster_key is not None and cluster_key == capture_key:
        raise ValueError('capture_column and cluster_column must be distinct obs columns.')
    csr, genes = _source_matrix(adata, source, counts_source)
    barcodes = _check_ids(adata.obs_names, 'cell barcodes (obs_names)')
    captures = _labels(adata, capture_key, 'capture_column')
    clusters = None if cluster_key is None else _labels(adata, cluster_key, 'cluster_column')
    positions, table, values = _match_cells(csr, genes, barcodes, captures, profile)
    return dict(adata=adata, csr=csr, genes=genes, barcodes=barcodes, captures=captures,
                clusters=clusters, positions=positions, table=table, values=values)


# ---------------------------------------------------------------------------
# Numerical primitives (test-visible)
# ---------------------------------------------------------------------------

def _alloc(target, limits, weights):
    """Water-filling allocation of ``target`` proportional to ``weights``.

    Finds ``x_i = min(limits_i, lam * weights_i)`` with ``sum(x) == target``
    over buckets with positive weight and capacity.  Returns ``(x, remainder)``
    where ``remainder`` is the part of ``target`` that could not be placed.
    """
    limits = np.asarray(limits, dtype=np.float64).ravel()
    weights = np.asarray(weights, dtype=np.float64).ravel()
    target = float(target)
    x = np.zeros(limits.shape, dtype=np.float64)
    if target <= 0:
        return x, target
    active = np.flatnonzero((weights > 0) & (limits > 0))
    if active.size == 0:
        return x, target
    caps = limits[active]
    capacity = caps.sum()
    if target >= capacity:
        x[active] = caps
        return x, target - capacity
    w = weights[active]
    ratio = caps / w
    order = np.argsort(ratio, kind='mergesort')
    caps_s, w_s, ratio_s = caps[order], w[order], ratio[order]
    saturated = np.concatenate(([0.0], np.cumsum(caps_s)[:-1]))
    remaining_w = np.cumsum(w_s[::-1])[::-1]
    lam = (target - saturated) / remaining_w
    k = int(np.flatnonzero(lam <= ratio_s)[0])
    filled = np.minimum(caps_s, lam[k] * w_s)
    filled[:k] = caps_s[:k]
    x[active[order]] = filled
    return x, 0.0


def _gamma_parameters(mode, sd):
    """Shape and rate of the Gamma distribution with the given mode and SD."""
    m = _finite_real(mode, 'prior mode')
    s = _finite_real(sd, 'prior sd')
    if m < 0 or s <= 0:
        raise ValueError('prior mode must be >= 0 and prior sd > 0.')
    rate = (m + np.sqrt(m * m + 4.0 * s * s)) / (2.0 * s * s)
    shape = 1.0 + m * rate
    return float(shape), float(rate)


def _ambient_mixture(observed, expected, prior_rho, prior_sd, maximum_contamination,
                     credible_level):
    """Equal-weight mixture of conjugate Gamma posteriors truncated to [0, rho_max].

    Returns ``(mode, low, high, shapes, rates)``.
    """
    observed = np.asarray(observed, dtype=np.float64).ravel()
    expected = np.asarray(expected, dtype=np.float64).ravel()
    if observed.size == 0 or observed.size != expected.size:
        raise ValueError('observed and expected must be non-empty and of equal length.')
    if (observed < 0).any() or (expected <= 0).any() or not np.isfinite(observed).all() \
            or not np.isfinite(expected).all():
        raise ValueError('observed must be >= 0 and expected > 0 (finite).')
    upper = float(maximum_contamination)
    level = float(credible_level)
    shape0, rate0 = _gamma_parameters(prior_rho, prior_sd)
    shapes = shape0 + observed
    rates = rate0 + expected
    scales = 1.0 / rates

    def log_density(t):
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        lp = stats.gamma.logpdf(t[:, None], shapes[None, :], scale=scales[None, :])
        return special.logsumexp(lp, axis=1)

    grid = np.linspace(0.0, upper, MODE_GRID_POINTS)
    values = log_density(grid)
    best = int(np.argmax(values))
    mode = float(grid[best])
    lo_b, hi_b = grid[max(best - 1, 0)], grid[min(best + 1, grid.size - 1)]
    if hi_b > lo_b:
        res = optimize.minimize_scalar(lambda t: -log_density(t)[0], bounds=(lo_b, hi_b),
                                       method='bounded', options={'xatol': 1e-12})
        refined = float(min(max(res.x, 0.0), upper))
        if log_density(refined)[0] > values[best]:
            mode = refined

    def log_cdf_sum(t):
        return special.logsumexp(stats.gamma.logcdf(t, shapes, scale=scales))

    log_mass = log_cdf_sum(upper)
    if not np.isfinite(log_mass):
        # Posterior mass inside the range underflows; report a degenerate interval.
        return mode, mode, mode, shapes, rates

    def quantile(prob):
        def f(t):
            return np.exp(log_cdf_sum(t) - log_mass) - prob if t > 0 else -prob
        return float(optimize.brentq(f, 0.0, upper, xtol=1e-14,
                                     rtol=4 * np.finfo(float).eps, maxiter=500))

    low = quantile((1.0 - level) / 2.0)
    high = quantile((1.0 + level) / 2.0)
    return mode, low, high, shapes, rates


# ---------------------------------------------------------------------------
# 1. Ambient profile
# ---------------------------------------------------------------------------

@sctidy_io
@single_threaded
def estimate_ambient_profile(raw, *, source, capture_column, raw_unfiltered, counts_source=False,
                             called_cells=None, soup_range=(0, 100)):
    """Estimate the ambient (soup) expression profile of every capture.

    Pools droplets of the unfiltered droplet universe whose total UMI count
    ``N`` satisfies ``lower < N < upper`` (excluding ``called_cells``) and
    returns ``b[g] = sum(n[g]) / sum(N)`` per capture.

    Returns a dict with ``profile`` (genes x captures), ``counters``,
    ``raw_membership`` (capture and count fingerprint per raw barcode) and
    ``params``.

    Parameters
    ----------
    raw : required
        ``AnnData`` or ``sctidy_object`` (in memory) holding the full unfiltered droplet matrix
        with unique string barcodes.
    source : required
        Counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``; nonnegative integer-valued counts.
    capture_column : required
        Obs column with non-missing string capture labels; one profile is estimated per capture.
    raw_unfiltered : required
        Must be ``True``: explicit declaration that ``raw`` is the unfiltered droplet matrix.
    counts_source : default False
        Bool. Declares the source as raw UMI counts when it is not registered in
        ``uns['sctidy']['sources']``; a registered kind other than ``counts`` is always rejected.
    called_cells : default None
        Optional iterable of string barcodes (present in ``raw``) excluded from the ambient pool.
    soup_range : default (0, 100)
        ``(lower, upper)`` pair with ``0 <= lower < upper``; droplets with ``lower < N < upper``
        form the pool.

    Returns
    -------
    ``dict`` with keys ``profile`` (DataFrame genes x captures), ``counters`` (per-capture
    ``n_droplets``, ``total_counts``, ``n_excluded_called``), ``raw_membership`` (per-barcode
    ``capture`` and ``fingerprint``) and ``params``.

    Examples
    --------
    >>> from sctidy.qc.ambient_rna import estimate_ambient_profile
    >>> ambient_profile = estimate_ambient_profile(raw_adata, source='layer:counts', capture_column='sample', raw_unfiltered=True, called_cells=adata.obs_names)
    """
    if raw_unfiltered is not True:
        raise ValueError('raw_unfiltered must be True: pass the full unfiltered droplet matrix '
                         'and declare it explicitly.')
    if not isinstance(soup_range, (tuple, list)) or len(soup_range) != 2:
        raise ValueError('soup_range must be a (lower, upper) pair.')
    lower = _finite_real(soup_range[0], 'soup_range lower')
    upper = _finite_real(soup_range[1], 'soup_range upper')
    if not 0 <= lower < upper:
        raise ValueError('soup_range must satisfy 0 <= lower < upper.')
    adata = _unwrap(raw, 'raw')
    csr, genes = _source_matrix(adata, source, counts_source)
    barcodes = _check_ids(adata.obs_names, 'droplet barcodes (obs_names)')
    captures = _labels(adata, capture_column, 'capture_column')
    called = np.zeros(len(barcodes), dtype=bool)
    if called_cells is not None:
        if isinstance(called_cells, (str, bytes)):
            raise ValueError('called_cells must be an iterable of barcodes, not a string.')
        called_list = list(called_cells)
        if not all(isinstance(b, str) for b in called_list):
            raise ValueError('called_cells must contain string barcodes.')
        idx = barcodes.get_indexer(pd.Index(called_list))
        if (idx < 0).any():
            raise ValueError('called_cells contains barcodes absent from raw.')
        called[idx] = True
    totals = np.asarray(csr.sum(axis=1)).ravel()
    in_range = (totals > lower) & (totals < upper)
    capture_ids = sorted(set(captures))
    columns, counters = [], []
    for capture in capture_ids:
        member = captures == capture
        pool = member & in_range & ~called
        rows = np.flatnonzero(pool)
        total = float(totals[rows].sum())
        if total <= 0:
            raise ValueError(f'capture {capture!r} has no ambient counts in soup_range '
                             f'({lower}, {upper}).')
        gene_sums = np.asarray(csr[rows].sum(axis=0)).ravel()
        columns.append(gene_sums / total)
        counters.append({'n_droplets': int(rows.size), 'total_counts': total,
                         'n_excluded_called': int((member & in_range & called).sum())})
    table = pd.DataFrame(np.column_stack(columns), index=pd.Index(list(genes)),
                         columns=pd.Index(capture_ids))
    counter_table = pd.DataFrame(counters, index=pd.Index(capture_ids, name='capture'))
    membership = pd.DataFrame({'capture': captures, 'fingerprint': _fingerprints(csr)},
                              index=pd.Index(list(barcodes)))
    params = {'source': source, 'capture_column': capture_column, 'soup_range': (lower, upper),
              'counts_source': bool(counts_source), 'raw_unfiltered': True,
              'n_called_cells': int(called.sum()), 'n_genes': int(len(genes)),
              'genes': list(genes)}
    return {'profile': table, 'counters': counter_table, 'raw_membership': membership,
            'params': params}


# ---------------------------------------------------------------------------
# 2. Known-negative (manual) estimator
# ---------------------------------------------------------------------------

@sctidy_io
@single_threaded
def estimate_ambient_contamination(cells, *, profile, negative_gene_sets, cell_mask, source=None,
                                   capture_column, counts_source=False):
    """Poisson maximum-likelihood contamination fraction from known-negative genes.

    For every (gene, cell) pair whose gene set is flagged as not expressed in
    that cell (``cell_mask``), counts are ambient only, so per capture
    ``rho = sum(observed) / sum(N * b)``.

    Parameters
    ----------
    cells : required
        ``AnnData`` or ``sctidy_object`` of called cells; its source gene set must equal the
        profile's gene set.
    profile : required
        Dict returned by ``estimate_ambient_profile``.
    negative_gene_sets : required
        Nonempty dict mapping set names to non-repeating lists of gene IDs present in the source.
    cell_mask : required
        Boolean DataFrame indexed by ``cells.obs_names`` (same order) with one column per gene set
        (same order); ``True`` marks cells in which that set is not expressed. A gene selected
        twice for one cell through overlapping sets is rejected.
    source : default None
        Counts source of ``cells``: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None`` picks the
        source of ``cells`` registered as raw counts in ``uns['sctidy']['sources']``:
        ``'layer:counts'``, else ``X``, else the only counts source (the object default from
        ``set_default_source`` chooses among several); it raises when there is none.
    capture_column : required
        Obs column with string capture labels matching the profile captures.
    counts_source : default False
        Bool. Declares an unregistered source as raw UMI counts.

    Returns
    -------
    ``dict`` with keys ``estimates`` (DataFrame per capture: ``rho``, ``observed``, ``expected``,
    ``status``, ``supported``), ``cell_mask`` (copy), ``params`` and ``profile`` (copy).

    Examples
    --------
    >>> from sctidy.qc.ambient_rna import estimate_ambient_contamination
    >>> contamination = estimate_ambient_contamination(adata, profile=ambient_profile, negative_gene_sets={'hb': ['HBB', 'HBA1', 'HBA2']}, cell_mask=hb_negative_mask, source='layer:counts', capture_column='sample')
    """
    source = _cell_counts_source(cells, source)
    prep = _prepare_cells(cells, source, capture_column, counts_source, profile)
    genes, barcodes = prep['genes'], prep['barcodes']
    if not isinstance(negative_gene_sets, dict) or not negative_gene_sets:
        raise ValueError('negative_gene_sets must be a non-empty dict of gene lists.')
    gene_lookup = {g: j for j, g in enumerate(genes)}
    set_columns = {}
    for name, members in negative_gene_sets.items():
        if not isinstance(name, str) or isinstance(members, (str, bytes)):
            raise ValueError('negative_gene_sets must map set names to lists of gene IDs.')
        members = list(members)
        if not members or not all(isinstance(g, str) for g in members):
            raise ValueError(f'gene set {name!r} must be a non-empty list of gene IDs.')
        if len(set(members)) != len(members):
            raise ValueError(f'gene set {name!r} repeats a gene.')
        unknown = [g for g in members if g not in gene_lookup]
        if unknown:
            raise ValueError(f'gene set {name!r} has genes absent from the source: {unknown[:5]}.')
        set_columns[name] = np.array([gene_lookup[g] for g in members], dtype=np.int64)
    if not isinstance(cell_mask, pd.DataFrame):
        raise ValueError('cell_mask must be a boolean DataFrame.')
    if not cell_mask.index.equals(barcodes) or list(cell_mask.index) != list(barcodes):
        raise ValueError('cell_mask index must equal cells.obs_names in the same order.')
    if list(cell_mask.columns) != list(negative_gene_sets):
        raise ValueError('cell_mask columns must equal the gene-set names in the same order.')
    if not all(dt == np.bool_ for dt in cell_mask.dtypes):
        raise ValueError('cell_mask must have bool dtype in every column.')
    mask = cell_mask.to_numpy(dtype=bool)
    # Overlap: a (gene, cell) pair selected by two True sets is ambiguous.
    owners = {}
    for s, (name, cols) in enumerate(set_columns.items()):
        for g in cols:
            owners.setdefault(int(g), []).append(s)
    for g, sets in owners.items():
        if len(sets) > 1 and (mask[:, sets].sum(axis=1) > 1).any():
            raise ValueError(f'gene {genes[g]!r} is selected twice for one cell via '
                             'overlapping gene sets.')
    csr, captures = prep['csr'], prep['captures']
    values, table = prep['values'], prep['table']
    totals = np.asarray(csr.sum(axis=1)).ravel()
    csc = csr.tocsc()
    rows = []
    for capture in sorted(set(captures)):
        member = captures == capture
        b = values[prep['positions'], table.columns.get_loc(capture)]
        observed = 0.0
        expected = 0.0
        for s, (name, cols) in enumerate(set_columns.items()):
            selected = member & mask[:, s]
            if not selected.any():
                continue
            observed += float(csc[:, cols][selected].sum())
            expected += float(totals[selected].sum() * b[cols].sum())
        if not expected > 0:
            raise ValueError(f'capture {capture!r} has zero support: expected ambient counts '
                             'over the masked genes and cells are 0.')
        rho = observed / expected
        if rho >= 1:
            raise ValueError(f'capture {capture!r}: estimated rho {rho:.4g} >= 1; the '
                             'negative gene sets or cell mask are not plausible.')
        rows.append({'rho': rho, 'observed': observed, 'expected': expected,
                     'status': _SUCCESS, 'supported': True})
    estimates = pd.DataFrame(rows, index=pd.Index(sorted(set(captures)), name='capture'))
    estimates['supported'] = estimates['supported'].astype(bool)
    mask_copy = cell_mask.copy(deep=True)
    mask_copy.attrs = _deep(dict(cell_mask.attrs))
    params = {'negative_gene_sets': _deep({k: list(v) for k, v in negative_gene_sets.items()}),
              'source': source, 'capture_column': capture_column,
              'counts_source': bool(counts_source), 'ci': None,
              'estimator': 'poisson_ratio'}
    return {'estimates': estimates, 'cell_mask': mask_copy, 'params': params,
            'profile': _deep(profile)}


# ---------------------------------------------------------------------------
# 3. Automatic estimator
# ---------------------------------------------------------------------------

_MARKER_COLUMNS = ['capture', 'gene_id', 'cluster', 'tfidf', 'cluster_frequency',
                   'global_frequency', 'qval', 'ambient_prob', 'ambient_threshold', 'rank',
                   'selected']
_EVIDENCE_COLUMNS = ['capture', 'gene_id', 'cluster', 'observed', 'expected', 'ratio', 'rho_rank',
                     'min_cell_q', 'eligible', 'reason', 'posterior_shape', 'posterior_rate']
_PUBLIC_COLUMNS = {'qval': 'fdr', 'min_cell_q': 'min_cell_fdr'}
_ESTIMATE_COLUMNS = ['rho', 'rho_low', 'rho_high', 'status', 'supported', 'n_markers',
                     'n_evidence', 'low_support']


def _typed_frame(records, columns, dtypes):
    frame = pd.DataFrame(records, columns=columns)
    for col, dt in dtypes.items():
        frame[col] = frame[col].astype(dt)
    return frame.reset_index(drop=True)


_MARKER_DTYPES = {'capture': object, 'gene_id': object, 'cluster': object, 'tfidf': np.float64,
                  'cluster_frequency': np.float64, 'global_frequency': np.float64,
                  'qval': np.float64, 'ambient_prob': np.float64,
                  'ambient_threshold': np.float64, 'rank': np.int64, 'selected': bool}
_EVIDENCE_DTYPES = {'capture': object, 'gene_id': object, 'cluster': object,
                    'observed': np.float64, 'expected': np.float64, 'ratio': np.float64,
                    'rho_rank': np.int64, 'min_cell_q': np.float64, 'eligible': bool,
                    'reason': object, 'posterior_shape': np.float64,
                    'posterior_rate': np.float64}


def _auto_capture(capture, csr, cluster_labels, b, gene_ids, opts):
    """Automatic estimate for one capture (cells in canonical barcode order)."""
    n_cells = csr.shape[0]
    totals = np.asarray(csr.sum(axis=1)).ravel()
    result = {'rho': np.nan, 'rho_low': np.nan, 'rho_high': np.nan, 'supported': False,
              'n_markers': 0, 'n_evidence': 0}
    markers, evidence = [], []
    if not totals.sum() > 0:
        return dict(result, status='zero_counts'), markers, evidence
    clusters = sorted(set(cluster_labels))
    if len(clusters) < 2:
        return dict(result, status='insufficient_clusters'), markers, evidence
    k_index = {k: i for i, k in enumerate(clusters)}
    cl = np.array([k_index[k] for k in cluster_labels], dtype=np.int64)
    sizes = np.bincount(cl, minlength=len(clusters)).astype(np.float64)
    membership = sparse.csr_matrix((np.ones(n_cells), (cl, np.arange(n_cells))),
                                   shape=(len(clusters), n_cells))
    # 3.1 tf-idf markers with hypergeometric significance.
    detected = csr.copy()
    detected.data = (detected.data > opts['expression_cut']).astype(np.float64)
    detected.eliminate_zeros()
    d = np.asarray((membership @ detected).toarray())
    D = np.asarray(detected.sum(axis=0)).ravel()
    tf = d / sizes[:, None]
    global_freq = D / n_cells
    with np.errstate(divide='ignore'):
        idf = np.where(D > 0, np.log(n_cells / np.where(D > 0, D, 1.0)), 0.0)
    tfidf = tf * idf[None, :]
    pvals = stats.hypergeom.sf(d - 1, n_cells, D[None, :], sizes[:, None])
    qvals = np.vstack([p_adjust_bh(row) for row in pvals])
    qvals[np.isnan(pvals).any(axis=1)] = np.nan             # a NaN p-value voids its whole family
    significant = qvals < opts['marker_fdr_cutoff']
    is_marker = significant.any(axis=0)
    masked = np.where(significant, tfidf, -np.inf)
    own = np.argmax(masked, axis=0)  # first maximum -> lexically smallest cluster
    threshold = float(np.quantile(b, opts['soup_quantile']))
    genes_m = np.flatnonzero(is_marker)
    order = sorted(genes_m, key=lambda g: (-tfidf[own[g], g], gene_ids[g], clusters[own[g]]))
    n_selected = 0
    selected_genes = []
    for rank, g in enumerate(order, start=1):
        k = own[g]
        candidate = tfidf[k, g] > opts['tfidf_min'] and b[g] > threshold
        chosen = bool(candidate and n_selected < opts['max_markers'])
        if chosen:
            n_selected += 1
            selected_genes.append((rank, g))
        markers.append({'capture': capture, 'gene_id': gene_ids[g], 'cluster': clusters[k],
                        'tfidf': tfidf[k, g], 'cluster_frequency': tf[k, g],
                        'global_frequency': global_freq[g], 'qval': qvals[k, g],
                        'ambient_prob': b[g], 'ambient_threshold': threshold, 'rank': rank,
                        'selected': chosen})
    result['n_markers'] = n_selected
    if not selected_genes:
        return dict(result, status='no_markers'), markers, evidence
    # 3.3 Endogenous-expression test per selected gene and pair statistics.
    csc = csr.tocsc()
    aggregate_totals = membership @ totals
    rho_max = opts['maximum_contamination']
    shape0, rate0 = opts['prior_shape'], opts['prior_rate']
    eligible_obs, eligible_exp = [], []
    for rank, g in selected_genes:
        column = np.asarray(csc[:, [g]].toarray()).ravel()
        lam = totals * b[g] * rho_max
        p = np.ones(n_cells)
        positive = column > 0
        p[positive] = stats.poisson.sf(column[positive] - 1, lam[positive])
        q = p_adjust_bh(p) if not np.isnan(p).any() else np.full(p.size, np.nan)
        min_q = np.full(len(clusters), np.inf)
        np.minimum.at(min_q, cl, q)
        observed = np.bincount(cl, weights=column, minlength=len(clusters))
        expected = b[g] * aggregate_totals
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(expected > 0, observed / np.where(expected > 0, expected, 1), np.nan)
        rank_key = np.where(np.isnan(ratio), np.inf, ratio)
        rho_rank = np.empty(len(clusters), dtype=np.int64)
        rho_rank[np.lexsort((np.arange(len(clusters)), rank_key))] = np.arange(1, len(clusters) + 1)
        for k in range(len(clusters)):
            if k == own[g]:
                reason = 'own_marker_cluster'
            elif min_q[k] < opts['rho_fdr_cutoff']:
                reason = 'endogenous_evidence'
            elif sizes[k] < opts['min_cluster_cells']:
                reason = 'min_cluster_cells'
            elif expected[k] < opts['min_expected']:
                reason = 'min_expected'
            else:
                reason = 'eligible'
            ok = reason == 'eligible'
            if ok:
                eligible_obs.append(observed[k])
                eligible_exp.append(expected[k])
            evidence.append({'capture': capture, 'gene_id': gene_ids[g], 'cluster': clusters[k],
                             'observed': observed[k], 'expected': expected[k],
                             'ratio': ratio[k], 'rho_rank': int(rho_rank[k]),
                             'min_cell_q': min_q[k], 'eligible': ok, 'reason': reason,
                             'posterior_shape': shape0 + observed[k] if ok else np.nan,
                             'posterior_rate': rate0 + expected[k] if ok else np.nan})
    n_evidence = len(eligible_obs)
    result['n_evidence'] = n_evidence
    if n_evidence == 0:
        return dict(result, status='no_valid_evidence'), markers, evidence
    if n_evidence < opts['min_evidence']:
        return dict(result, status='insufficient_evidence'), markers, evidence
    mode, low, high, _, _ = _ambient_mixture(eligible_obs, eligible_exp, opts['prior_rho'],
                                             opts['prior_sd'], rho_max, opts['credible_level'])
    result.update(rho=mode, rho_low=low, rho_high=high, supported=True)
    return dict(result, status=_SUCCESS), markers, evidence


@sctidy_io
@single_threaded
def auto_estimate_ambient_contamination(cells, *, profile, source=None, capture_column, cluster_column,
                                        counts_source=False, tfidf_min=1.0, soup_quantile=0.9,
                                        max_markers=100, marker_fdr_cutoff=0.01, expression_cut=0.9,
                                        maximum_contamination=0.8, rho_fdr_cutoff=0.2,
                                        prior_rho=0.05, prior_sd=0.10, credible_level=0.95,
                                        min_cluster_cells=1, min_expected=1.0, min_evidence=1,
                                        max_dense_bytes=64 * 2 ** 20):
    """Automatic per-capture contamination estimate from cluster marker genes.

    Markers are genes with high tf-idf in one cluster and high ambient
    expression.  Clusters showing endogenous expression of a marker
    (Poisson test at ``rho = maximum_contamination``) are excluded; the
    remaining (marker, cluster) pairs yield conjugate Gamma posteriors under a
    Gamma prior whose *mode* is ``prior_rho`` and SD ``prior_sd``.  The
    estimate is the mode of their equal-weight mixture on
    ``[0, maximum_contamination]``.  Unsupported captures report NaN.

    Parameters
    ----------
    cells : required
        ``AnnData`` or ``sctidy_object`` of called cells matching the profile's raw droplets.
    profile : required
        Dict returned by ``estimate_ambient_profile``.
    source : default None
        Counts source of ``cells``: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None`` picks the
        source of ``cells`` registered as raw counts in ``uns['sctidy']['sources']``:
        ``'layer:counts'``, else ``X``, else the only counts source (the object default from
        ``set_default_source`` chooses among several); it raises when there is none.
    capture_column : required
        Obs column with string capture labels.
    cluster_column : required
        Obs column with string cluster labels; must differ from ``capture_column``. A capture with
        fewer than two clusters is reported as unsupported.
    counts_source : default False
        Bool. Declares an unregistered source as raw UMI counts.
    tfidf_min : default 1.0
        Real >= 0; a marker needs ``tfidf > tfidf_min``.
    soup_quantile : default 0.9
        Real in [0, 1]; a marker's ambient probability must exceed this quantile of the capture's
        profile.
    max_markers : default 100
        Positive integer: maximum number of selected markers per capture (in tf-idf order).
    marker_fdr_cutoff : default 0.01
        Real in (0, 1]: BH q-value threshold of the hypergeometric marker test.
    expression_cut : default 0.9
        Real >= 0; a gene counts as detected in a cell when its count exceeds this value (used for
        tf-idf).
    maximum_contamination : default 0.8
        Upper bound of ``rho`` and the rate used in the endogenous-expression test; requires ``0 <=
        prior_rho < maximum_contamination < 1``.
    rho_fdr_cutoff : default 0.2
        Real in (0, 1]: a cluster whose minimum per-cell BH q-value of the endogenous test is below
        this is excluded for that marker.
    prior_rho : default 0.05
        Mode of the Gamma prior on ``rho`` (>= 0).
    prior_sd : default 0.1
        Standard deviation of the Gamma prior (> 0).
    credible_level : default 0.95
        Level in (0, 1) of the equal-tailed interval (``rho_low``, ``rho_high``) of the posterior
        mixture.
    min_cluster_cells : default 1
        Positive integer: clusters with fewer cells do not contribute evidence.
    min_expected : default 1.0
        Real > 0: (marker, cluster) pairs with fewer expected ambient counts do not contribute
        evidence.
    min_evidence : default 1
        Positive integer: minimum number of eligible pairs; fewer gives status
        ``insufficient_evidence`` (``no_valid_evidence`` when there are none).
    max_dense_bytes : default 64 * 2 ** 20
        Positive integer: upper limit on estimated dense temporaries per capture; exceeding it
        raises ``MemoryError`` before computation.

    Returns
    -------
    ``dict`` with keys ``estimates`` (DataFrame per capture: ``rho``, ``rho_low``, ``rho_high``,
    ``status``, ``supported``, ``n_markers``, ``n_evidence``, ``low_support``), ``markers``
    (candidate marker table), ``evidence`` (per marker x cluster table), ``params`` and ``profile``
    (copy).

    Examples
    --------
    >>> from sctidy.qc.ambient_rna import auto_estimate_ambient_contamination
    >>> contamination = auto_estimate_ambient_contamination(adata, profile=ambient_profile, source='layer:counts', capture_column='sample', cluster_column='seurat_louvain_res_0_5')
    """
    opts = {}
    for name, value in [('tfidf_min', tfidf_min), ('expression_cut', expression_cut),
                        ('prior_rho', prior_rho)]:
        opts[name] = _finite_real(value, name)
        if opts[name] < 0:
            raise ValueError(f'{name} must be >= 0.')
    opts['soup_quantile'] = _finite_real(soup_quantile, 'soup_quantile')
    if not 0 <= opts['soup_quantile'] <= 1:
        raise ValueError('soup_quantile must lie in [0, 1].')
    for name, value in [('marker_fdr_cutoff', marker_fdr_cutoff), ('rho_fdr_cutoff', rho_fdr_cutoff)]:
        opts[name] = _finite_real(value, name)
        if not 0 < opts[name] <= 1:
            raise ValueError(f'{name} must lie in (0, 1].')
    opts['credible_level'] = _finite_real(credible_level, 'credible_level')
    if not 0 < opts['credible_level'] < 1:
        raise ValueError('credible_level must lie in (0, 1).')
    opts['maximum_contamination'] = _finite_real(maximum_contamination, 'maximum_contamination')
    if not 0 <= opts['prior_rho'] < opts['maximum_contamination'] < 1:
        raise ValueError('require 0 <= prior_rho < maximum_contamination < 1.')
    opts['prior_sd'] = _finite_real(prior_sd, 'prior_sd')
    if opts['prior_sd'] <= 0:
        raise ValueError('prior_sd must be > 0.')
    opts['min_expected'] = _finite_real(min_expected, 'min_expected')
    if opts['min_expected'] <= 0:
        raise ValueError('min_expected must be > 0.')
    for name, value in [('max_markers', max_markers), ('min_cluster_cells', min_cluster_cells),
                        ('min_evidence', min_evidence), ('max_dense_bytes', max_dense_bytes)]:
        opts[name] = _positive_int(value, name)
    if not isinstance(cluster_column, str):
        raise ValueError('cluster_column must name an obs column.')
    opts['prior_shape'], opts['prior_rate'] = _gamma_parameters(opts['prior_rho'],
                                                                opts['prior_sd'])
    source = _cell_counts_source(cells, source)
    prep = _prepare_cells(cells, source, capture_column, counts_source, profile, cluster_column)
    captures, clusters = prep['captures'], prep['clusters']
    table, values, positions = prep['table'], prep['values'], prep['positions']
    n_genes = len(table.index)
    capture_ids = sorted(set(captures))
    # Memory pre-flight before any densification.
    for capture in capture_ids:
        member = captures == capture
        n_k = len(set(clusters[member]))
        need = 8 * (12 * n_genes * n_k + 12 * int(member.sum()) + 12 * n_genes
                    + 12 * opts['max_markers'] * n_k)
        if need > opts['max_dense_bytes']:
            raise MemoryError(f'capture {capture!r} needs about {need} bytes of dense '
                              f'temporaries > max_dense_bytes={opts["max_dense_bytes"]}.')
    # Canonical axes: genes in profile order, cells sorted by barcode.
    csr = prep['csr']
    canon = sparse.csr_matrix((csr.data, positions[csr.indices], csr.indptr),
                              shape=(csr.shape[0], n_genes))
    canon.sort_indices()
    gene_ids = list(table.index)
    barcodes = np.asarray(prep['barcodes'], dtype=object)
    estimates, markers, evidence = [], [], []
    for capture in capture_ids:
        rows = np.flatnonzero(captures == capture)
        rows = rows[np.argsort(barcodes[rows].astype(str), kind='mergesort')]
        b = values[:, table.columns.get_loc(capture)]
        est, mk, ev = _auto_capture(capture, canon[rows], clusters[rows], b, gene_ids, opts)
        est['low_support'] = est['n_evidence'] < LOW_SUPPORT_EVIDENCE
        estimates.append(est)
        markers.extend(mk)
        evidence.extend(ev)
    est_frame = pd.DataFrame(estimates, columns=_ESTIMATE_COLUMNS,
                             index=pd.Index(capture_ids, name='capture'))
    est_frame = est_frame.astype({'rho': np.float64, 'rho_low': np.float64,
                                  'rho_high': np.float64, 'status': object, 'supported': bool,
                                  'n_markers': np.int64, 'n_evidence': np.int64,
                                  'low_support': bool})
    marker_frame = _typed_frame(markers, _MARKER_COLUMNS, _MARKER_DTYPES)
    evidence_frame = _typed_frame(evidence, _EVIDENCE_COLUMNS, _EVIDENCE_DTYPES)
    params = dict(opts, source=source, capture_column=capture_column, cluster_column=cluster_column,
                  counts_source=bool(counts_source), prior_parametrisation='mode',
                  low_support_evidence=LOW_SUPPORT_EVIDENCE,
                  mode_grid_points=MODE_GRID_POINTS, estimator='auto_gamma_mixture')
    # Public boundary: the cleanroom port keeps SPEC names (qval, min_cell_q); both are BH.
    marker_frame = marker_frame.rename(columns=_PUBLIC_COLUMNS)
    evidence_frame = evidence_frame.rename(columns=_PUBLIC_COLUMNS)
    return {'estimates': est_frame, 'markers': marker_frame, 'evidence': evidence_frame,
            'params': params, 'profile': _deep(profile)}


# ---------------------------------------------------------------------------
# 4. Correction
# ---------------------------------------------------------------------------

def _profiles_equal(a, b):
    try:
        ta, ma = a['profile'], a['raw_membership']
        tb, mb = b['profile'], b['raw_membership']
        return (ta.index.equals(tb.index) and ta.columns.equals(tb.columns) and ta.equals(tb)
                and ma.index.equals(mb.index)
                and ma[['capture', 'fingerprint']].equals(mb[['capture', 'fingerprint']]))
    except (KeyError, TypeError, AttributeError):
        return False


def _cell_rho(contamination, barcodes, captures, profile):
    if isinstance(contamination, dict):
        estimates = contamination.get('estimates')
        if not isinstance(estimates, pd.DataFrame) or 'rho' not in estimates.columns:
            raise ValueError("contamination dict must carry an 'estimates' DataFrame with rho.")
        if not estimates.index.is_unique or set(estimates.index) != set(captures):
            raise ValueError('contamination capture IDs must equal the cell capture IDs exactly.')
        for capture, row in estimates.iterrows():
            supported = row['supported'] if 'supported' in estimates.columns else True
            status = row['status'] if 'status' in estimates.columns else _SUCCESS
            rho = row['rho']
            usable = _is_bool(supported) and bool(supported) and status == _SUCCESS \
                and _is_real(rho) and np.isfinite(rho)
            if not usable:
                raise ValueError(f'contamination for capture {capture!r} is unavailable '
                                 f'(status {status!r}); no fallback is applied.')
        if 'profile' not in contamination or not _profiles_equal(contamination['profile'],
                                                                 profile):
            raise ValueError("contamination['profile'] differs from the profile passed.")
        lookup = estimates['rho'].astype(np.float64)
        rho = lookup.loc[list(captures)].to_numpy(dtype=np.float64)
    elif isinstance(contamination, pd.Series):
        if not contamination.index.equals(barcodes) or \
                list(contamination.index) != list(barcodes):
            raise ValueError('contamination Series index must equal obs_names in order.')
        if contamination.dtype == bool or contamination.dtype.kind not in 'iuf':
            raise ValueError('contamination Series must be numeric (not bool).')
        rho = contamination.to_numpy(dtype=np.float64)
    elif _is_real(contamination):
        rho = np.full(len(barcodes), float(contamination))
    else:
        raise ValueError('contamination must be a scalar, a Series indexed by obs_names, or an '
                         'estimator result dict.')
    if not np.isfinite(rho).all() or (rho < 0).any() or (rho >= 1).any():
        raise ValueError('contamination fractions rho must be finite with 0 <= rho < 1.')
    return rho


@sctidy_io
@single_threaded
def correct_ambient_counts(cells, *, profile, contamination, source=None, capture_column,
                           counts_source=False, cluster_column=None, round_to_int=False, random_seed=0,
                           max_dense_bytes=64 * 2 ** 20):
    """Remove ``rho * N`` ambient counts per cell (or per cluster) from raw counts.

    Removal is capped at the observed count of every gene and allocated in
    proportion to the ambient profile (water-filling).  With ``cluster_column``
    the target is aggregated per cluster and the gene-wise removal is spread
    back over the cluster's cells in proportion to their expected ambient
    counts ``rho_c * N_c``.  ``round_to_int`` applies stochastic rounding with
    a local generator seeded by ``random_seed``.

    Parameters
    ----------
    cells : required
        ``AnnData`` or ``sctidy_object`` of called cells matching the profile's raw droplets.
    profile : required
        Dict returned by ``estimate_ambient_profile``.
    contamination : required
        Contamination fraction(s) with ``0 <= rho < 1``: a scalar for all cells, a numeric
        ``pandas.Series`` indexed by ``obs_names`` in order, or a result dict from one of the two
        estimators (all captures must be ``estimated`` and its profile must equal ``profile``; no
        fallback). Values above 0.5 trigger a warning.
    source : default None
        Counts source of ``cells``: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None`` picks the
        source of ``cells`` registered as raw counts in ``uns['sctidy']['sources']``:
        ``'layer:counts'``, else ``X``, else the only counts source (the object default from
        ``set_default_source`` chooses among several); it raises when there is none.
    capture_column : required
        Obs column with string capture labels.
    counts_source : default False
        Bool. Declares an unregistered source as raw UMI counts.
    cluster_column : default None
        Optional obs column of cluster labels. When given, the removal target is aggregated per
        cluster and spread back over the cluster's cells in proportion to ``rho_c * N_c``.
    round_to_int : default False
        Bool. ``True`` applies stochastic rounding to the corrected values.
    random_seed : default 0
        Non-negative integer seeding the local generator used for stochastic rounding.
    max_dense_bytes : default 64 * 2 ** 20
        Positive integer limit on dense temporaries; exceeding it raises ``MemoryError``.

    Returns
    -------
    ``dict`` with keys ``corrected_counts`` (``scipy.sparse`` CSR float matrix, cells x genes in
    input order), ``obs`` (copy of the cell metadata), ``diagnostics`` (per cell: ``rho``,
    ``target_removed``, ``unrounded_removed``, ``actual_removed``, ``target_minus_actual``),
    ``capture_diagnostics`` (per capture, including ``unallocated``), ``profile`` (copy) and
    ``params``.

    Examples
    --------
    >>> from sctidy.qc.ambient_rna import correct_ambient_counts
    >>> adata = correct_ambient_counts(adata, profile=ambient_profile, contamination=contamination, source='layer:counts', capture_column='sample', cluster_column='seurat_louvain_res_0_5')
    """
    round_to_int = _check_bool(round_to_int, 'round_to_int')
    if not _is_int(random_seed) or int(random_seed) < 0:
        raise ValueError('random_seed must be a non-negative integer (not bool).')
    max_dense_bytes = _positive_int(max_dense_bytes, 'max_dense_bytes')
    if cluster_column is not None and not isinstance(cluster_column, str):
        raise ValueError('cluster_column must be None or an obs column name.')
    source = _cell_counts_source(cells, source)
    prep = _prepare_cells(cells, source, capture_column, counts_source, profile, cluster_column)
    csr, captures, barcodes = prep['csr'], prep['captures'], prep['barcodes']
    n_cells, n_genes = csr.shape
    need = 8 * 8 * max(n_cells, n_genes)
    if need > max_dense_bytes:
        raise MemoryError(f'correction needs about {need} bytes of dense temporaries > '
                          f'max_dense_bytes={max_dense_bytes}.')
    rho = _cell_rho(contamination, barcodes, captures, profile)
    if (rho > 0.5).any():
        warnings.warn('some contamination fractions exceed 0.5; check the estimate before '
                      'interpreting corrected counts.', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    table, values, positions = prep['table'], prep['values'], prep['positions']
    capture_ids = sorted(set(captures))
    cap_index = {k: i for i, k in enumerate(capture_ids)}
    cap = np.array([cap_index[k] for k in captures], dtype=np.int64)
    # Ambient profile aligned to the input gene order, one column per capture.
    B = values[positions][:, [table.columns.get_loc(k) for k in capture_ids]]
    totals = np.asarray(csr.sum(axis=1)).ravel()
    target = rho * totals
    removed = np.zeros(csr.nnz, dtype=np.float64)
    alloc_rem = np.zeros(len(capture_ids))
    indptr, indices, data = csr.indptr, csr.indices, csr.data
    if cluster_column is None:
        for i in range(n_cells):
            if target[i] <= 0:
                continue
            s, e = indptr[i], indptr[i + 1]
            x, rem = _alloc(target[i], data[s:e], B[indices[s:e], cap[i]])
            removed[s:e] = x
            alloc_rem[cap[i]] += rem
    else:
        clusters = prep['clusters']
        position = sparse.csr_matrix((np.arange(1, csr.nnz + 1, dtype=np.int64), indices,
                                      indptr), shape=csr.shape)
        bar = np.asarray(barcodes, dtype=object).astype(str)
        for k, capture in enumerate(capture_ids):
            in_cap = cap == k
            for label in sorted(set(clusters[in_cap])):
                rows = np.flatnonzero(in_cap & (clusters == label))
                rows = rows[np.argsort(bar[rows], kind='mergesort')]
                weights = target[rows]
                t_p = float(weights.sum())
                if t_p <= 0:
                    continue
                sub = csr[rows]
                aggregate = np.asarray(sub.sum(axis=0)).ravel()
                x_p, rem = _alloc(t_p, aggregate, B[:, k])
                alloc_rem[k] += rem
                pos_csc = position[rows].tocsc()
                for g in np.flatnonzero(x_p > 0):
                    s, e = pos_csc.indptr[g], pos_csc.indptr[g + 1]
                    entries = pos_csc.data[s:e] - 1
                    local = pos_csc.indices[s:e]
                    counts = data[entries]
                    total_g = aggregate[g]
                    if x_p[g] >= total_g - FULL_REMOVAL_TOLERANCE * max(1.0, total_g):
                        removed[entries] = counts
                    else:
                        x, _ = _alloc(x_p[g], counts, weights[local])
                        removed[entries] = x
    corrected_data = np.maximum(data - removed, 0.0)
    corrected = sparse.csr_matrix((corrected_data, indices.copy(), indptr.copy()),
                                  shape=csr.shape)
    corrected.eliminate_zeros()
    unrounded = np.asarray(corrected.sum(axis=1)).ravel()
    if round_to_int:
        rng = np.random.default_rng(int(random_seed))
        v = corrected.data
        floor = np.floor(v)
        corrected.data = floor + (rng.random(v.size) < (v - floor))
        corrected.eliminate_zeros()
    final = np.asarray(corrected.sum(axis=1)).ravel()
    unrounded_removed = totals - unrounded
    actual_removed = totals - final
    diagnostics = pd.DataFrame({'rho': rho, 'target_removed': target,
                                'unrounded_removed': unrounded_removed,
                                'actual_removed': actual_removed,
                                'target_minus_actual': target - actual_removed},
                               index=pd.Index(list(barcodes)))
    cap_rows = []
    for k, capture in enumerate(capture_ids):
        member = cap == k
        tgt = float(target[member].sum())
        unr = float(unrounded_removed[member].sum())
        cap_rows.append({'target_removed': tgt, 'actual_removed': float(actual_removed[member].sum()),
                         'unrounded_removed': unr, 'allocation_unallocated': float(alloc_rem[k]),
                         'unallocated': tgt - unr})
    capture_diagnostics = pd.DataFrame(cap_rows, index=pd.Index(capture_ids, name='capture'))
    params = {'source': source, 'capture_column': capture_column, 'cluster_column': cluster_column,
              'counts_source': bool(counts_source), 'round_to_int': round_to_int,
              'seed': int(random_seed), 'max_dense_bytes': max_dense_bytes, 'method': 'subtraction',
              'contamination': 'dict' if isinstance(contamination, dict) else
              ('series' if isinstance(contamination, pd.Series) else 'scalar')}
    return {'corrected_counts': corrected, 'obs': _deep(prep['adata'].obs),
            'diagnostics': diagnostics, 'capture_diagnostics': capture_diagnostics,
            'profile': _deep(profile), 'params': params}
