"""Bounded multinomial emptyDrops-based tests, not full DropletUtils parity.

Derived from the algorithms in DropletUtils (GPL-3) and edgeR (GPL >=2).
See licenses/dropletutils/NOTICE.md for pinned sources and divergences.
"""
import hashlib
import numbers

import anndata as ad
import numpy as np
import pandas as pd
from scipy.special import gammaln

from sctidy.core._adata_utils import _counts
from sctidy._utils.checks import _column, _strings, _is_source_name as _source_name
from sctidy.qc.metrics import _qc_registry
from sctidy.core.single_cell import _validate
from sctidy._r.stats import p_adjust_bh
from sctidy.core._api_utils import single_cell_only
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io

VERSION = 'emptydrops-based-multinomial-1'
_MAX_BATCH_ELEMENTS = 1_000_000


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _object(data):
    from sctidy.core.tidy_object import sctidy_object
    a = data.adata if isinstance(data, sctidy_object) else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _validate(a)
    if a.isbacked:
        raise ValueError('backed data require explicit to_memory()')
    return a


def _good_turing(counts):
    """Simple Good-Turing on active genes; refuse unsupported frequency spectra.

    Unseen mass is N1/N, shared across ambient-zero active genes. With no
    unseen genes the positive probabilities are conditioned on observed support.
    No pseudo-feature or pseudocount fallback is used.
    """
    counts = np.asarray(counts)
    r, freq = np.unique(counts[counts > 0], return_counts=True)
    if len(r) < 2:
        raise ValueError('insufficient ambient support: need >=2 distinct positive pooled counts for Good-Turing')
    r, freq = r.astype(float), freq.astype(float)
    total = float(np.dot(r, freq))
    unseen = counts == 0
    p0 = freq[0] / total if r[0] == 1 else 0.0
    if unseen.any() and p0 == 0:
        raise ValueError('insufficient ambient support: unseen active genes but no singleton mass; no pseudocount fallback')
    gaps = np.r_[r[1:], 2 * r[-1] - r[-2]] - np.r_[0, r[:-1]]
    log_r = np.log(r)
    log_z = np.log(2 * freq / gaps)
    centered = log_r - log_r.mean()
    slope = np.dot(centered, log_z - log_z.mean()) / np.dot(centered, centered)
    smooth = (r + 1) * np.exp(slope * np.log1p(1 / r))
    adjusted = smooth.copy()
    use_smooth = False
    for i in range(len(r)):
        if i == len(r) - 1 or r[i + 1] != r[i] + 1:
            use_smooth = True
        if not use_smooth:
            empirical = (r[i] + 1) * freq[i + 1] / freq[i]
            uncertainty = empirical * np.sqrt(1 / freq[i + 1] + 1 / freq[i])
            if abs(empirical - smooth[i]) <= 1.96 * uncertainty:
                use_smooth = True
            else:
                adjusted[i] = empirical
    mass = p0 if unseen.any() else 0.0
    adjusted *= (1 - mass) / np.dot(adjusted, freq)
    probs = np.empty(len(counts), dtype=float)
    probs[~unseen] = adjusted[np.searchsorted(r, counts[~unseen])]
    if unseen.any():
        probs[unseen] = mass / unseen.sum()
    if not np.isfinite(probs).all() or (probs <= 0).any():
        raise ValueError('insufficient ambient support: invalid Good-Turing probabilities')
    return probs / probs.sum()


def _log_likelihood(row, log_probs, total):
    return float(gammaln(float(total) + 1) +
                 np.dot(row.data, log_probs[row.indices]) - gammaln(row.data.astype(float) + 1).sum())


def _monte_carlo(total, observed, probs, niters, batch_size, rng):
    """Share conditional-total draws, without a draws-by-barcodes allocation."""
    log_probs = np.log(probs)
    constant = gammaln(float(total) + 1)
    hits = np.zeros(len(observed), dtype=np.int64)
    # Include numerical near-ties conservatively in the lower likelihood tail.
    tolerance = 64 * np.finfo(float).eps * max(1.0, abs(constant), float(total))
    size = min(batch_size, max(1, _MAX_BATCH_ELEMENTS // len(probs)))
    for start in range(0, niters, size):
        draws = rng.multinomial(int(total), probs, size=min(size, niters - start))
        scores = constant + draws @ log_probs - gammaln(draws.astype(float) + 1).sum(axis=1)
        scores.sort()
        hits += np.searchsorted(scores, observed + tolerance, side='right')
    return (hits + 1) / (niters + 1), hits == 0


@sctidy_io
@single_threaded
@single_cell_only
def call_droplet_cells(data, *, raw_droplets, source, library_column,
                       lower=100, retain=np.inf, null_model='multinomial',
                       n_iter=10000, random_seed=42, batch_size=256, test_ambient=False):
    """Test unfiltered droplets independently per capture library, without writes.

    Return named dict of pandas tables: statistics, ambient, support, parameters.
    `raw_droplets=True` declares unfiltered droplet counts (not AnnData.raw).
    `retain` must exceed `lower`; infinity disables retention (no automatic knee).
    High-total rows keep their Monte Carlo `p_value` but enter BH with zero.
    Testing is not selection: use select_droplet_cells explicitly for a mask.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` (in memory) containing all droplets of each capture, with
        unique barcode IDs.
    raw_droplets : required
        Must be ``True``: declares that the input holds unfiltered droplet counts (this is not a
        request to read ``AnnData.raw``).
    source : required
        Counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``; finite nonnegative integers,
        per-droplet totals <= 2**31-1. A source registered as non-counts is rejected.
    library_column : required
        Obs column with complete nonblank string capture-library labels; each library is processed
        independently.
    lower : default 100
        Integer >= 1. Droplets with ``Total <= lower`` form the ambient pool and are excluded from
        testing and BH.
    retain : default np.inf
        Number greater than ``lower``; droplets with ``Total >= retain`` are treated as cells in BH
        (p = 0). Infinity disables retention; there is no automatic knee detection.
    null_model : default 'multinomial'
        Only ``'multinomial'`` is supported.
    n_iter : default 10000
        Integer >= 1: number of Monte Carlo draws; the minimum p-value is ``1 / (n_iter + 1)``.
    random_seed : default 42
        Integer >= 0. Combined with a SHA-256 of each library label so each library's random stream
        is independent of the others.
    batch_size : default 256
        Integer >= 1: Monte Carlo draws per batch (further capped at 1,000,000 draw elements).
        Controls memory use.
    test_ambient : default False
        Python bool. ``True`` also tests positive droplets with ``Total <= lower`` for diagnostics;
        they are excluded from BH.

    Returns
    -------
    ``dict`` of DataFrames: ``statistics`` (per droplet: ``library``, ``Total``, ``Tested``,
    ``Retained``, ``log_prob``, ``p_value``, ``Limited``, ``fdr``; the last three are upstream
    EmptyDrops ``LogProb``/``PValue``/``FDR`` renamed), ``ambient`` (per library and feature:
    ``pooled_counts``, ``active``, ``probability``), ``support`` (per-library counts) and
    ``parameters`` (per-library settings and derived seed).

    Examples
    --------
    >>> from sctidy.qc.cell_calling import call_droplet_cells
    >>> droplet_calls = call_droplet_cells(raw_adata, raw_droplets=True, source='layer:counts', library_column='sample', lower=100)
    """
    if raw_droplets is not True:
        raise ValueError('raw_droplets=True is required: declare unfiltered raw droplet input')
    if null_model != 'multinomial':
        raise ValueError('only null_model=multinomial is supported; no estimated-alpha DM')
    lower = _integer(lower, 'lower')
    n_iter = _integer(n_iter, 'n_iter')
    batch_size = _integer(batch_size, 'batch_size')
    random_seed = _integer(random_seed, 'random_seed', 0)
    if type(test_ambient) is not bool:
        raise ValueError('test_ambient must be Python bool')
    if (isinstance(retain, (bool, np.bool_)) or not isinstance(retain, numbers.Real)
            or np.isnan(retain) or retain <= lower):
        raise ValueError('retain must be > lower, or positive infinity to disable retention')
    if not _source_name(source):
        raise ValueError('source must be X, layer:<key>, or raw')
    a = _object(data)
    _, kind = _qc_registry(a, source, True)
    libraries = _column(a.obs, library_column)
    _strings(libraries, library_column)
    if not a.n_obs:
        raise ValueError('raw droplet input must be nonempty')
    counts, var = _counts(a, source)
    if not counts.shape[1] or counts.shape != (a.n_obs, len(var)):
        raise ValueError('source shape must match nonempty observation and source feature axes')
    counts.sum_duplicates()
    counts.eliminate_zeros()
    totals = np.asarray(counts.sum(axis=1)).ravel()
    if (totals > 2**31 - 1).any():
        raise ValueError('supported multinomial droplet totals must be <= 2**31-1')
    stats = pd.DataFrame(index=a.obs_names.copy())
    stats['library'] = libraries.copy()
    stats['Total'] = totals
    stats['Tested'] = False
    stats['Retained'] = False
    stats['log_prob'] = np.nan
    stats['p_value'] = np.nan
    stats['Limited'] = pd.array([pd.NA] * a.n_obs, dtype='boolean')
    stats['fdr'] = np.nan
    ambient_tables, support_rows, parameter_rows = [], [], []
    for label in sorted(pd.unique(libraries)):
        positions = np.flatnonzero(libraries.to_numpy() == label)
        x = counts[positions]
        t = totals[positions]
        low = t <= lower
        active = np.asarray(x.sum(axis=0)).ravel() > 0
        pooled = np.asarray(x[low].sum(axis=0)).ravel()
        if not low.any() or not pooled.sum():
            raise ValueError(f'library {label!r}: no counts available in ambient pool (Total <= lower)')
        try:
            p = _good_turing(pooled[active])
        except ValueError as exc:
            raise ValueError(f'library {label!r}: {exc}') from exc
        probabilities = np.zeros(len(var))
        probabilities[active] = p
        ambient_tables.append(pd.DataFrame({'library': label, 'feature_id': var.index,
                                            'pooled_counts': pooled, 'active': active,
                                            'probability': probabilities}))
        x = x[:, active].tocsr()
        tested = t > (0 if test_ambient else lower)
        retained = t >= retain
        logp = np.full(len(t), np.nan)
        pv = np.full(len(t), np.nan)
        limited = pd.array([pd.NA] * len(t), dtype='boolean')
        # Stable library-specific RNG: adding/reordering other libraries is inert.
        digest = np.frombuffer(hashlib.sha256(label.encode('utf-8')).digest(), dtype='<u4')
        sequence = np.random.SeedSequence([random_seed, *map(int, digest)])
        rng = np.random.default_rng(sequence)
        for total in np.unique(t[tested]):
            ix = np.flatnonzero(tested & (t == total))
            observed = np.array([_log_likelihood(x.getrow(i), np.log(p), total) for i in ix])
            pv[ix], limited[ix] = _monte_carlo(total, observed, p, n_iter, batch_size, rng)
            logp[ix] = observed
        family = t > lower
        correction_p = pv[family].copy()
        correction_p[retained[family]] = 0
        fdr = np.full(len(t), np.nan)
        fdr[family] = p_adjust_bh(correction_p)   # family within tested: no NaN p-values
        idx = a.obs_names[positions]
        for column, values in [('Tested', tested), ('Retained', retained),
                               ('log_prob', logp), ('p_value', pv),
                               ('Limited', limited), ('fdr', fdr)]:
            stats.loc[idx, column] = values
        support_rows.append(dict(library=label, n_droplets=len(t), n_ambient=int(low.sum()),
                                 n_positive_ambient=int((low & (t > 0)).sum()),
                                 ambient_total=int(pooled.sum()), n_active_features=int(active.sum()),
                                 n_tested=int(tested.sum()), n_bh=int(family.sum()),
                                 n_retained=int(retained.sum())))
        parameter_rows.append(dict(library=label, method=VERSION, source=source,
                                   source_kind=kind, library_column=library_column,
                                   raw_droplets=True, lower=lower, retain=retain,
                                   null_model=null_model, n_iter=n_iter, seed=random_seed,
                                   library_seed=sequence.generate_state(1)[0], batch_size=batch_size,
                                   test_ambient=test_ambient, pvalue_floor=1 / (n_iter + 1)))
    return dict(statistics=stats, ambient=pd.concat(ambient_tables, ignore_index=True),
                support=pd.DataFrame(support_rows), parameters=pd.DataFrame(parameter_rows))


@single_threaded
def select_droplet_cells(result, *, fdr_cutoff=0.001):
    """Return an aligned boolean selection mask; do not filter or modify input.

    NA `fdr` means unassessed and selects False, not a measured p-value of zero.
    This is a non-empty-droplet decision, not proof of a viable single cell.

    Parameters
    ----------
    result : required
        Dict returned by ``call_droplet_cells`` (uses its ``statistics`` table).
    fdr_cutoff : default 0.001
        Finite threshold strictly between 0 and 1; droplets with ``fdr <= fdr_cutoff`` are
        selected.

    Returns
    -------
    ``pandas.Series`` of bool named ``is_cell``, indexed like the droplets.

    Examples
    --------
    >>> from sctidy.qc.cell_calling import select_droplet_cells
    >>> is_cell = select_droplet_cells(droplet_calls, fdr_cutoff=0.001)
    """
    if (isinstance(fdr_cutoff, (bool, np.bool_)) or not isinstance(fdr_cutoff, numbers.Real)
            or not np.isfinite(fdr_cutoff) or not 0 < fdr_cutoff < 1):
        raise ValueError('fdr_cutoff must be finite and strictly between zero and one')
    stats = result['statistics']
    return stats['fdr'].le(fdr_cutoff).fillna(False).rename('is_cell')
