"""Explicit per-capture doublet scoring (Scrublet and scDblFinder) and audited removal."""
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import importlib.metadata
import inspect
import json
import numbers
import threading
import warnings

import anndata as ad
import numpy as np
import pandas as pd

from sctidy.core._adata_utils import _counts
from sctidy.core._adata_utils import _memory_only
from sctidy.core._adata_utils import _warn_downstream
from sctidy._utils.sample_warnings import _once_per_sample
from sctidy.core import _registry
from sctidy.qc.metrics import _qc_registry
from sctidy._utils.checks import _is_source_name as _source_name
from sctidy.core.single_cell import _validate, _detach_target_metadata, _shared_copy
from sctidy._utils.tidy_table import _copy_metadata, _library_rows
from sctidy.core._api_utils import cells_only, require_cells, single_cell_only
from sctidy.core._boundary import sctidy_io
from sctidy.core._threads import require_single_thread, single_threaded
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from sctidy.core.tidy_object import sctidy_object

VERSION = 'scrublet-0.2.3-schema-1'
_SCORE = 'scrublet_score'
_CLASS = 'scrublet_class'
_RNG_LOCK = threading.RLock()

# scDblFinder public columns live alongside the Scrublet columns; both backends
# may be recorded on one object, so removal requires an explicit method then.
_SDF_SCORE = 'scDblFinder_score'
_SDF_CLASS = 'scDblFinder_class'


def _labels(series, name):
    kinds, values = set(), []
    for v in series:
        if isinstance(v, str) and v.strip():
            kinds.add('str')
            values.append(v)
        elif isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_)) and np.isfinite(v) and v == int(v):
            kinds.add('int')
            values.append(int(v))
        else:
            raise ValueError(f'{name}: require complete nonblank string or integer-like labels')
    if len(kinds) > 1:
        raise ValueError(f'{name}: mixed string/integer labels are not supported')
    return np.asarray(values, dtype=object)


def _object(data, inplace):
    from sctidy.core.tidy_object import sctidy_object
    if type(inplace) is not bool:
        raise TypeError('inplace must be Python bool')
    wrapper = isinstance(data, sctidy_object)
    a = data.adata if wrapper else data
    if not isinstance(a, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    _memory_only(a)
    if inplace and a.is_view:
        raise ValueError('view inplace writes rejected')
    _validate(a)
    return a, wrapper


def _library_seed(seed, label):
    token = ('str:' if isinstance(label, str) else 'int:') + str(label)
    words = np.frombuffer(hashlib.sha256(token.encode()).digest(), dtype='<u4')
    return int(np.random.SeedSequence([seed, *map(int, words)]).generate_state(1)[0] % (2**31))


def _per_library(value, labels, name, *, optional=False):
    if isinstance(value, Mapping):
        keys = _labels(value, name + ' keys')
        if len(keys) != len(labels) or set(keys) != set(labels):
            raise ValueError(f'{name} mapping must cover exactly observed libraries with matching label types')
        values = {label: value[label] for label in labels}
    else:
        values = dict.fromkeys(labels, value)
    # Validate scalars even on an empty cell axis.
    for v in list(values.values()) or ([] if isinstance(value, Mapping) else [value]):
        if optional and v is None:
            continue
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real) or not np.isfinite(v):
            raise ValueError(f'{name} must be finite real values')
        if not (0 <= v <= 1 if optional else 0 < v < 1):
            raise ValueError(f'{name} outside permitted probability range')
    return values


def _column(a, name, option):
    if not isinstance(name, str) or not name.strip() or name not in a.obs:
        raise ValueError(f'{option} must name an existing obs column')


@sctidy_io
@single_threaded
@single_cell_only
@cells_only
def run_scrublet(data, *, source=None, library_column, n_prin_comps=30,
                 n_neighbors=None, sim_doublet_ratio=2.0, expected_doublet_rate=0.1,
                 threshold=None, min_cells=30, random_seed=42, overwrite=False, inplace=False):
    """Run official Scrublet independently per capture library on integer counts.

    The default expected rate is Scrublet's fixed prior 0.1, not an estimate
    from library size. min_cells is wrapper eligibility, not gene filtering.
    Automatic threshold failure leaves finite scores and NA calls; no fallback.
    See docs/SCRUBLET.md for backend defaults and RNG compatibility limits.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` (in memory). The result is a ``sctidy_object`` either way.
    source : default None
        Integer counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``. Non-counts registrations
        are rejected; unknown provenance warns. ``None`` picks the source registered as raw counts
        in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``, else the only counts
        source (the object default from ``set_default_source`` chooses among several); it raises
        when there is none.
    library_column : required
        Obs column with complete capture-library labels (all nonblank strings or all integer-like
        numbers); each library is scored independently. Sample/donor is not assumed to be a
        capture.
    n_prin_comps : default 30
        Integer >= 1: number of principal components passed to Scrublet.
    n_neighbors : default None
        Positive integer number of neighbours for the KNN graph, or ``None`` for Scrublet's default
        ``round(0.5 * sqrt(n_cells))``.
    sim_doublet_ratio : default 2.0
        Positive finite number of simulated doublets relative to observed cells.
    expected_doublet_rate : default 0.1
        Expected doublet rate strictly between 0 and 1 (a fixed prior, not estimated from library
        size), as a scalar or a mapping covering exactly the observed libraries.
    threshold : default None
        Score threshold in [0, 1] as a scalar or per-library mapping; ``None`` uses Scrublet's
        automatic threshold.
    min_cells : default 30
        Integer >= 1: minimum number of nonzero cells for a library to be scored (eligibility, not
        gene filtering).
    random_seed : default 42
        Integer in [0, 2**32-1]; a per-library seed is derived from it and the library label. The
        global NumPy random state is saved and restored.
    overwrite : default False
        Python bool. Must be ``True`` when Scrublet columns or the ``scrublet`` record already
        exist.
    inplace : default False
        Python bool. ``True`` writes into the input and returns it (an AnnData input comes back
        wrapped).

    Returns
    -------
    ``sctidy_object`` with the Scrublet score/class columns and audit record (the same wrapper when
    ``inplace=True``); AnnData input is returned wrapped.

    Examples
    --------
    >>> from sctidy.qc.doublets import run_scrublet
    >>> obj = run_scrublet(adata, source='layer:counts', library_column='sample', expected_doublet_rate=0.06)
    """
    from sctidy.core.tidy_object import sctidy_object
    from sctidy._vendor import scrublet
    if type(overwrite) is not bool:
        raise TypeError('overwrite must be Python bool')
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(data, source, COUNTS)
    if not _source_name(source):
        raise ValueError('source must be X, layer:<key>, or raw')
    for name, v, minimum in [('n_prin_comps', n_prin_comps, 1), ('min_cells', min_cells, 1), ('random_seed', random_seed, 0)]:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Integral) or v < minimum:
            raise ValueError(f'{name} must be integer >= {minimum}')
    if random_seed > 2**32 - 1:
        raise ValueError('random_seed must be <= 2**32-1')
    if n_neighbors is not None and (isinstance(n_neighbors, (bool, np.bool_)) or not isinstance(n_neighbors, numbers.Integral) or n_neighbors < 1):
        raise ValueError('n_neighbors must be None or positive integer')
    if isinstance(sim_doublet_ratio, (bool, np.bool_)) or not isinstance(sim_doublet_ratio, numbers.Real) or not np.isfinite(sim_doublet_ratio) or sim_doublet_ratio <= 0:
        raise ValueError('sim_doublet_ratio must be positive finite real')
    a, wrapper = _object(data, inplace)
    root, kind = _qc_registry(a, source, True)
    if _registry.SCRUBLET in root and not isinstance(root[_registry.SCRUBLET], dict):
        raise ValueError('scrublet record must be a dict')
    if not overwrite and (_registry.SCRUBLET in root or _SCORE in a.obs or _CLASS in a.obs):
        raise ValueError('Scrublet output exists; use overwrite=True')
    if not isinstance(library_column, str) or not library_column.strip() or library_column not in a.obs:
        raise ValueError('library_column must name an existing obs column')
    if library_column in (_SCORE, _CLASS):
        raise ValueError('input labels cannot use output columns')
    libraries = _labels(a.obs[library_column], 'library_column')
    groups = _library_rows(libraries)
    unique = list(groups)
    rates = _per_library(expected_doublet_rate, unique, 'expected_doublet_rate')
    thresholds = _per_library(threshold, unique, 'threshold', optional=True)
    x, _ = _counts(a, source)
    x.sum_duplicates()
    x.eliminate_zeros()
    if x.shape[1] == 0:
        raise ValueError('counts gene axis must be nonempty')
    totals = np.asarray(x.sum(axis=1)).ravel()
    scores = np.full(a.n_obs, np.nan)
    calls = np.full(a.n_obs, None, dtype=object)
    reasons = np.full(a.n_obs, 'zero_counts', dtype=object)
    reports = {}
    if kind == 'unknown':
        warnings.warn('Selected source provenance is unknown; integer checks do not prove raw counts.', UserWarning)
    for j, (label, rows) in enumerate(groups.items()):
        valid = rows[totals[rows] > 0]
        # Stable cell-ID order makes replay independent of input row ordering.
        valid = valid[np.argsort(np.asarray(a.obs_names[valid], dtype=str), kind='stable')]
        actual_seed = _library_seed(int(random_seed), label)
        actual_threshold = np.nan
        reason = 'below_min_cells'
        selected_genes = 0
        actual_neighbors = -1
        simulated_cells = 0
        if len(valid) >= min_cells:
            # Upstream 0.2.3 uses np.random.seed. Isolate its legacy state without
            # replacing any official simulation, PCA or neighbor mathematics.
            with _RNG_LOCK:
                state = np.random.get_state()
                try:
                    backend = scrublet.Scrublet(x[valid], sim_doublet_ratio=float(sim_doublet_ratio),
                        n_neighbors=n_neighbors, expected_doublet_rate=float(rates[label]),
                        random_state=actual_seed)
                    values, predicted = backend.scrub_doublets(n_prin_comps=int(n_prin_comps))
                    if thresholds[label] is not None:
                        predicted = backend.call_doublets(threshold=float(thresholds[label]))
                finally:
                    np.random.set_state(state)
            values = np.asarray(values, dtype=float)
            if values.shape != (len(valid),) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
                raise ValueError(f'library {label!r}: invalid Scrublet scores')
            scores[valid] = values
            selected_genes = len(backend._gene_filter)
            actual_neighbors = int(backend.n_neighbors)
            simulated_cells = len(backend.doublet_scores_sim_)
            reason = 'no_threshold'
            if predicted is not None:
                actual_threshold = float(backend.threshold_)
                predicted = np.asarray(predicted)
                if predicted.shape != values.shape or predicted.dtype.kind != 'b' or not np.isfinite(actual_threshold):
                    raise ValueError(f'library {label!r}: invalid Scrublet classification')
                if not np.array_equal(predicted, values > actual_threshold):
                    raise ValueError('Scrublet calls disagree with threshold')
                calls[valid] = np.where(predicted, 'doublet', 'singlet')
                reason = 'assessed'
        reasons[valid] = reason
        reports[str(j)] = dict(label=label, seed=actual_seed, input_cells=len(rows),
            nonzero_cells=len(valid), scored_cells=int(np.isfinite(scores[rows]).sum()),
            classified_cells=int(pd.notna(calls[rows]).sum()), selected_genes=selected_genes,
            simulated_cells=simulated_cells, n_neighbors=actual_neighbors,
            expected_doublet_rate=float(rates[label]), threshold=actual_threshold,
            requested_threshold=np.nan if thresholds[label] is None else float(thresholds[label]),
            reason=reason)
    cells = pd.DataFrame({'library': libraries, 'score': scores,
        'class': pd.Categorical(calls, categories=['singlet', 'doublet']),
        'reason': reasons}, index=a.obs_names.copy())
    if unique and not isinstance(unique[0], str):
        cells['library'] = np.asarray(libraries, dtype=np.int64)
    cells.index.name = 'cell_id'
    defaults = {k: v.default for k, v in inspect.signature(scrublet.Scrublet.scrub_doublets).parameters.items()
                if k != 'self'}
    defaults['n_prin_comps'] = int(n_prin_comps)
    record = dict(algorithm_version=VERSION, backend='scrublet.Scrublet',
        config=dict(source=source, source_kind=kind, library_column=library_column,
            n_prin_comps=int(n_prin_comps), n_neighbors=-1 if n_neighbors is None else int(n_neighbors),
            sim_doublet_ratio=float(sim_doublet_ratio), min_cells=int(min_cells), seed=int(random_seed),
            rate_mode='mapping' if isinstance(expected_doublet_rate, Mapping) else 'scalar',
            threshold_mode='automatic' if threshold is None else 'mapping' if isinstance(threshold, Mapping) else 'scalar'),
        backend_defaults=defaults,
        dependencies=dict(scrublet=scrublet.__version__, annoy=scrublet.ANNOY_VERSION,
            **{k: importlib.metadata.version(k) for k in
               ('numpy', 'scipy', 'pandas', 'anndata', 'scikit-learn')},
            threshold_minimum='scikit-image 0.26.0 threshold_minimum (vendored)'),
        backend_implementation='sctidy._vendor.scrublet.Scrublet',
        annoy_build=_annoy_build(),
        seed_derivation='SeedSequence([seed, *little-endian uint32 SHA256(type-prefix:label)]).generate_state(1)[0] % 2**31 (Annoy signed int32)',
        rng_policy='upstream legacy NumPy RNG state saved/restored under process-local lock',
        libraries=reports, cells=cells, audit_scope='all_scoring_input_cells',
        score_column=_SCORE, class_column=_CLASS)
    obs = _copy_metadata(a.obs)
    obs[_SCORE] = scores
    obs[_CLASS] = cells['class'].array.copy()
    target = a if inplace else _shared_copy(a)          # matrices shared read-only
    if not inplace:
        _detach_target_metadata(target)
        for key, value in a.varm.items():
            if isinstance(value, pd.DataFrame):
                target.varm[key] = _copy_metadata(value)
        if a.raw is not None:
            for key, value in a.raw.varm.items():
                if isinstance(value, pd.DataFrame):
                    target.raw.varm[key] = _copy_metadata(value)
    target.obs = obs
    _registry.set_field(target, _registry.SCRUBLET, record)
    return data if inplace else sctidy_object(target, validate=False) if wrapper else target




def _annoy_build():
    """Variant and flags of the built Scrublet Annoy extension (``annoy_build.json`` from setup.py).

    Annoy's approximate neighbours depend on the instruction set it was compiled for
    (scalar, AVX or AVX-512 distance sums), so the audit records the build:
    ``variant`` is ``portable`` (default), ``native`` (``SCTIDY_ANNOY_NATIVE=1``),
    ``custom`` (``ANNOY_COMPILER_ARGS``) or ``unknown`` (no record, e.g. an older build).
    """
    from importlib import resources
    try:
        text = resources.files('sctidy._vendor.scrublet._annoy').joinpath('annoy_build.json').read_text(encoding='utf-8')
        record = json.loads(text)
    except (FileNotFoundError, ValueError):
        return {'variant': 'unknown'}
    return {'variant': str(record.get('variant', 'unknown')),
            'compile_args': [str(x) for x in record.get('compile_args', [])]}


@sctidy_io
@single_threaded
@single_cell_only
@cells_only
def run_scdblfinder(data, *, source=None, library_column, expected_doublet_rate=None,
                    doublet_rate_sd=None, cluster_column=None, n_features=1352, n_components=20,
                    n_artificial=None, n_iter=3, min_cells=30, random_seed=42,
                    n_jobs=1, overwrite=False, inplace=False):
    """Score independent capture libraries with scDblFinder-style classification.

    Ported from R scDblFinder 1.28.0 random/cluster stages (GPL-3.0-or-later;
    see docs/SCDBLFINDER.md and licenses/scdblfinder/NOTICE.md). Expression and
    axes are unchanged; NA is unassessed, never a singlet. The default expected
    rate is the 10x heuristic 0.008*n_library_cells/1000; for a recorded non-10x
    platform the threshold is data-driven (doublet_rate_sd=1, R dbr.sd) unless
    expected_doublet_rate is given. Removal is a separate API.
    ``n_jobs``: only 1 is supported in this release.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` (in memory). The result is a ``sctidy_object`` either way.
    source : default None
        Integer counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None`` picks the source
        registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``,
        else the only counts source (the object default from ``set_default_source`` chooses among
        several); it raises when there is none.
    library_column : required
        Obs column with complete capture-library labels (all strings or all integer-like).
    expected_doublet_rate : default None
        Rate strictly between 0 and 1, as a scalar or a mapping covering exactly the observed
        libraries. ``None`` uses the 10x heuristic ``0.008 * n_library_cells / 1000`` (R
        ``dbr.per1k``) as the expected rate; how it is used follows the platform recorded on import
        (``uns['sctidy']['import']['platform']``, set by ``load_samples``): ``'10x_chromium'`` uses
        it as R does; another platform makes the threshold data-driven (``doublet_rate_sd=1``,
        printed); no recorded platform uses it with a warning.
    doublet_rate_sd : default None
        R ``dbr.sd``: the tolerance around the expected rate within which the number of called
        doublets is not penalised when the threshold is chosen. ``None`` uses R's ``0.5 * rate +
        0.025``, or ``1`` for a recorded non-10x platform without ``expected_doublet_rate``; a
        number in (0, 1] is used as given, and ``1`` makes the threshold depend only on the
        classification of artificial doublets (scDblFinder's advice when the rate is unknown).
        Recorded in the audit config (``rate_sd``, ``rate_sd_mode``, ``platform``).
    cluster_column : default None
        Optional obs column of cluster labels; enables the scDblFinder cluster-based doublet
        simulation. ``None`` uses random-pair simulation.
    n_features : default 1352
        Integer >= 3: number of features selected for scoring (highest totals; per-cluster
        interleaving in cluster mode).
    n_components : default 20
        Integer >= 2: number of principal components (capped by the data size).
    n_artificial : default None
        Integer >= 10: number of artificial doublets. ``None`` uses ``min(25000, max(1500, ceil(0.8
        * n_cells), 10 * n_clusters**2))`` (the cluster term only with ``cluster_column``).
    n_iter : default 3
        Integer >= 1: number of classifier training iterations.
    min_cells : default 30
        Integer >= 10: minimum number of nonzero cells for a library to be scored.
    random_seed : default 42
        Integer in [0, 2**32-1]; a per-library seed is derived from it and the library label (local
        generators only).
    n_jobs : default 1
        Only ``1`` is supported in this release.
    overwrite : default False
        Python bool. Must be ``True`` when scDblFinder columns or record already exist.
    inplace : default False
        Python bool. ``True`` writes into the input and returns it (an AnnData input comes back
        wrapped).

    Returns
    -------
    ``sctidy_object`` with the scDblFinder score/class columns and audit record (the same wrapper
    when ``inplace=True``); AnnData input is returned wrapped.

    Examples
    --------
    >>> from sctidy.qc.doublets import run_scdblfinder
    >>> obj = run_scdblfinder(adata, source='layer:counts', library_column='sample', expected_doublet_rate=0.06)
    """
    from sctidy.core.tidy_object import sctidy_object
    from threadpoolctl import threadpool_limits
    from sctidy.qc._scdblfinder import (
        VERSION as SDF_VERSION,
        REFERENCES,
        _library_seed as _sdf_seed,
        _score_library,
    )
    if type(overwrite) is not bool:
        raise TypeError('overwrite must be Python bool')
    from sctidy.core._sources import COUNTS, resolve_source
    source = resolve_source(data, source, COUNTS)
    if not _source_name(source):
        raise ValueError('source must be X, layer:<key>, or raw')
    for name, value, minimum in [('n_features', n_features, 3), ('n_components', n_components, 2),
            ('n_iter', n_iter, 1), ('min_cells', min_cells, 10),
            ('random_seed', random_seed, 0)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral) or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    n_jobs = require_single_thread(n_jobs, 'n_jobs')
    if random_seed > 2**32-1:
        raise ValueError('random_seed must be <= 2**32-1')
    if n_artificial is not None and (isinstance(n_artificial, (bool, np.bool_)) or
            not isinstance(n_artificial, numbers.Integral) or n_artificial < 10):
        raise ValueError('n_artificial must be None or integer >=10')
    a, wrapper = _object(data, inplace)
    # Reuse source-kind/schema validation, not QC collision policy.
    root, kind = _qc_registry(a, source, True)
    if _registry.SCDBLFINDER in root and not isinstance(root[_registry.SCDBLFINDER], dict):
        raise ValueError('scdblfinder record must be a dict')
    if not overwrite and (_registry.SCDBLFINDER in root or _SDF_SCORE in a.obs or _SDF_CLASS in a.obs):
        raise ValueError('scDblFinder output exists; use overwrite=True')
    _column(a, library_column, 'library_column')
    if library_column in (_SDF_SCORE, _SDF_CLASS) or cluster_column in (_SDF_SCORE, _SDF_CLASS):
        raise ValueError('input labels cannot use output columns')
    libraries = _labels(a.obs[library_column], 'library_column')
    groups = _library_rows(libraries)
    unique = list(groups)
    clusters = None
    if cluster_column is not None:
        _column(a, cluster_column, 'cluster_column')
        clusters = _labels(a.obs[cluster_column], 'cluster_column')
    if isinstance(expected_doublet_rate, Mapping):
        keys = _labels(list(expected_doublet_rate), 'rate keys')
        if set(keys) != set(unique) or len(keys) != len(unique):
            raise ValueError('rate mapping must cover exactly the observed libraries with matching label types')
    rates = {}
    for label, rows in groups.items():
        rate = (0.008*len(rows)/1000 if expected_doublet_rate is None
                else expected_doublet_rate[label] if isinstance(expected_doublet_rate, Mapping)
                else expected_doublet_rate)
        if isinstance(rate, (bool, np.bool_)) or not isinstance(rate, numbers.Real) or not np.isfinite(rate) or not 0 < rate < 1:
            raise ValueError(f'library {label!r}: expected rate must be strictly between 0 and 1; supply explicit chemistry-specific rate')
        rates[label] = float(rate)
    x, _ = _counts(a, source)
    x.sum_duplicates()
    x.eliminate_zeros()
    if x.shape[1] == 0 or x.shape[0] == 0:
        raise ValueError('counts axes must be nonempty')
    # Dependency failures are explicit even for an entirely unassessable input.
    import xgboost
    import sklearn
    if tuple(int(v) for v in sklearn.__version__.split('.')[:2]) < (1, 4):
        raise ImportError('centered sparse PCA requires scikit-learn >=1.4; no SVD fallback')
    if int(xgboost.__version__.split('.')[0]) < 2:
        raise ImportError('CPU parameter contract requires xgboost >=2')
    totals = np.asarray(x.sum(axis=1)).ravel()
    scores = np.full(a.n_obs, np.nan)
    calls = np.full(a.n_obs, None, dtype=object)
    reasons = np.full(a.n_obs, 'zero_counts', dtype=object)
    reports = {}
    if kind == 'unknown':
        warnings.warn('Selected source provenance is unknown; numeric checks do not prove raw counts.', UserWarning)
    rate_sd, platform = _rate_policy(a, expected_doublet_rate, doublet_rate_sd)
    with threadpool_limits(limits=int(n_jobs)):
        for j, (label, rows) in enumerate(groups.items()):
            valid = rows[totals[rows] > 0]
            actual_seed = _sdf_seed(int(random_seed), label)
            detail = dict(reason='below_min_cells', selected_features=0)
            threshold = np.nan
            if len(valid) >= min_cells:
                try:
                    values, th, detail = _score_library(x[valid], rate=rates[label],
                        clusters=None if clusters is None else clusters[valid],
                        n_features=int(n_features), n_components=int(n_components),
                        n_artificial=int(n_artificial or min(25000, max(1500, int(np.ceil(.8*len(valid))), 0 if clusters is None else 10*len(np.unique(clusters[valid]))**2))),
                        n_iterations=int(n_iter), seed=actual_seed, n_jobs=int(n_jobs),
                        rate_sd=rate_sd)
                    if clusters is not None and 'audit' in detail and 'simulation_json' in detail['audit']:
                        simulation = json.loads(detail['audit']['simulation_json'])
                        valid_names = np.asarray(a.obs_names, dtype=object)[valid].tolist()

                        def remap(value):
                            if isinstance(value, list):
                                return [remap(item) for item in value]
                            if isinstance(value, int):
                                if value < 0 or value >= len(valid_names):
                                    raise ValueError('cluster simulation parent index is outside valid library rows')
                                return str(valid_names[value])
                            return value

                        simulation['parents'] = remap(simulation['parents'])
                        details = simulation.get('details', {})
                        for key in ('trimmed_indices', 'metacell_members', 'triplet_members'):
                            if key in details:
                                details[key] = remap(details[key])
                        detail['audit']['simulation_json'] = json.dumps(simulation, separators=(',', ':'))
                except Exception as exc:
                    raise RuntimeError(f'scDblFinder failed in library {label!r}: {exc}') from exc
                if values is not None:
                    threshold = float(th)
                    scores[valid] = values
                    calls[valid] = np.where(values >= threshold, 'doublet', 'singlet')
            reasons[valid] = detail['reason']
            if detail['reason'] != 'assessed':
                warnings.warn(f'Library {label!r} unassessed: {detail["reason"]}; min_cells is policy, not evidence of biological reliability.', UserWarning)
            reports[str(j)] = dict(label=label, seed=actual_seed, input_cells=len(rows),
                nonzero_cells=len(valid), assessed_cells=int(np.isfinite(scores[rows]).sum()),
                doublets=int((calls[rows] == 'doublet').sum()), expected_rate=rates[label],
                threshold=threshold, **detail)
    cells = pd.DataFrame({'library': libraries, 'score': scores,
        'class': pd.Categorical(calls, categories=['singlet', 'doublet']),
        'reason': reasons}, index=a.obs_names.copy())
    # Object integers are not HDF5 string arrays; preserve homogeneous label type.
    if unique and not isinstance(unique[0], str):
        cells['library'] = np.asarray(libraries, dtype=np.int64)
    cells.index.name = 'cell_id'
    config = dict(source=source, source_kind=kind, library_column=library_column,
        cluster_column='' if cluster_column is None else cluster_column,
        rate_mode='10x_heuristic' if expected_doublet_rate is None
            else 'mapping' if isinstance(expected_doublet_rate, Mapping) else 'explicit',
        rate_sd=-1. if rate_sd is None else float(rate_sd),
        rate_sd_mode='explicit' if doublet_rate_sd is not None
            else 'data_driven_non_10x' if rate_sd is not None else 'r_default',
        platform='' if platform is None else platform,
        n_features=int(n_features), n_components=int(n_components),
        n_artificial=-1 if n_artificial is None else int(n_artificial),
        n_iter=int(n_iter), min_cells=int(min_cells), seed=int(random_seed), n_jobs=int(n_jobs))
    record = dict(algorithm_version=SDF_VERSION, config=config,
        references={k.replace('/', '__'): {'url': 'https://github.com/'+k, 'revision': v}
                    for k, v in REFERENCES.items()},
        dependencies={'numpy': np.__version__, 'scipy': __import__('scipy').__version__,
                      'pandas': pd.__version__, 'anndata': ad.__version__,
                      'scikit-learn': sklearn.__version__, 'xgboost': xgboost.__version__,
                      'threadpoolctl': importlib.metadata.version('threadpoolctl')},
        seed_derivation="(seed + (sum(code_point_i * i) mod 1000003) * 7919) mod (2**31 - 1) over the label text, as r_scripts .doublet_sample_seed(); local Generator only",
        libraries=reports, cells=cells, audit_scope='all_scoring_input_cells',
        score_column=_SDF_SCORE, class_column=_SDF_CLASS)
    obs = _copy_metadata(a.obs)
    obs[_SDF_SCORE] = scores
    obs[_SDF_CLASS] = cells['class'].array.copy()
    target = a if inplace else _shared_copy(a)          # matrices shared read-only
    if not inplace:
        _detach_target_metadata(target)
        for key, value in a.varm.items():
            if isinstance(value, pd.DataFrame):
                target.varm[key] = _copy_metadata(value)
        if a.raw is not None:
            for key, value in a.raw.varm.items():
                if isinstance(value, pd.DataFrame):
                    target.raw.varm[key] = _copy_metadata(value)
    target.obs = obs
    _registry.set_field(target, _registry.SCDBLFINDER, record)
    return data if inplace else sctidy_object(target, validate=False) if wrapper else target




@sctidy_io
@single_threaded
@single_cell_only
def remove_doublets(data, *, method='auto', unassessed='keep', inplace=False) -> 'sctidy_object':
    """Remove only own aligned doublet calls; keep/drop/error for unassessed.

    method selects the backend record: 'scrublet', 'scdblfinder', or 'auto'.
    'auto' uses the single record present; if both exist it raises, so the
    caller must name the backend. Scores and calls are re-verified against the
    stored scoring audit before any cell is dropped.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` previously scored by ``run_scrublet`` or
        ``run_scdblfinder``.
    method : default 'auto'
        ``'scrublet'``, ``'scdblfinder'`` or ``'auto'`` (uses the single record present; raises if
        both or neither exist).
    unassessed : default 'keep'
        Cells with NA class: ``'keep'``, ``'drop'`` or ``'error'`` (raise if any exist).
    inplace : default False
        Bool. ``True`` subsets the input's AnnData in place and returns it (the same wrapper for
        ``sctidy_object`` input).

    Returns
    -------
    ``sctidy_object`` without the removed cells (the same wrapper when ``inplace=True``); AnnData
    input is returned wrapped.

    Examples
    --------
    >>> from sctidy.qc.doublets import remove_doublets
    >>> obj = remove_doublets(obj, method='scrublet', unassessed='keep')
    """
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.qc.filtering import _candidate
    from sctidy.qc._scdblfinder import VERSION as SDF_VERSION
    if not isinstance(unassessed, str) or unassessed not in ('keep', 'drop', 'error'):
        raise ValueError('unassessed must be keep, drop or error')
    if not isinstance(method, str) or method not in ('auto', 'scrublet', 'scdblfinder'):
        raise ValueError("method must be 'auto', 'scrublet' or 'scdblfinder'")
    a, wrapper = _object(data, inplace)
    backends = {
        'scrublet': dict(key='scrublet', version=VERSION, score=_SCORE, cls=_CLASS),
        'scdblfinder': dict(key='scdblfinder', version=SDF_VERSION, score=_SDF_SCORE, cls=_SDF_CLASS),
    }
    root = _registry.root(a)
    if method == 'auto':
        present = [name for name, spec in backends.items() if isinstance(root.get(spec['key']), dict)]
        if len(present) == 0:
            raise ValueError('no own doublet scoring record found; run run_scrublet or run_scdblfinder first')
        if len(present) > 1:
            raise ValueError("both Scrublet and scDblFinder records present; pass method='scrublet' or 'scdblfinder'")
        method = present[0]
    spec = backends[method]
    score_col, class_col = spec['score'], spec['cls']
    record = root.get(spec['key'])
    if not isinstance(record, dict) or record.get('algorithm_version') != spec['version']:
        raise ValueError(f'own {method} scoring record required')
    cells = record.get('cells')
    if (not isinstance(cells, pd.DataFrame) or not cells.index.is_unique or
            not a.obs_names.isin(cells.index).all() or
            not {'score', 'class', 'reason', 'library'}.issubset(cells)):
        raise ValueError('invalid scoring audit / cell ID alignment')
    if record.get('score_column') != score_col or record.get('class_column') != class_col or any(c not in a.obs for c in (score_col, class_col)):
        raise ValueError('own scoring columns required')
    audit = cells.loc[a.obs_names]
    cls = a.obs[class_col]
    if not cls.isin(['singlet', 'doublet']).where(cls.notna(), True).all():
        raise ValueError('invalid class calls')
    if not np.array_equal(cls.astype(object).fillna('NA').to_numpy(), audit['class'].astype(object).fillna('NA').to_numpy()):
        raise ValueError('class calls differ from scoring audit')
    if not pd.api.types.is_numeric_dtype(a.obs[score_col]) or not np.array_equal(
            a.obs[score_col].to_numpy(dtype=float), audit['score'].to_numpy(dtype=float), equal_nan=True):
        raise ValueError('scores differ from scoring audit')
    missing = cls.isna().to_numpy()
    values = a.obs[score_col].to_numpy(dtype=float)
    finite = np.isfinite(values)
    if np.isinf(values).any() or np.any(~missing & ~finite) or np.any((values[finite] < 0) | (values[finite] > 1)):
        raise ValueError('invalid score/class missingness or range')
    if unassessed == 'error' and missing.any():
        raise ValueError('unassessed cells present')
    keep = (~cls.eq('doublet')).to_numpy() & (~missing if unassessed == 'drop' else True)
    # Reuse the full-axis subset helper, without adding a QC-filter record.
    target = _candidate(a, keep, {})
    if _registry.QC_FILTER in _registry.root(a):
        _registry.set_field(target, _registry.QC_FILTER,
                            deepcopy(_registry.section(a, _registry.QC_FILTER)))
    else:
        _registry.drop_field(target, _registry.QC_FILTER)
    scoring = dict(_registry.section(target, spec['key']))
    scoring['removal'] = dict(unassessed=unassessed, method=method,
        input_cells=a.n_obs, retained_cells=target.n_obs,
        audit_scope='all_scoring_input_cells; current object may be a subset')
    _registry.set_field(target, spec['key'], scoring)
    if not keep.all():
        # Only when graphs, embeddings or clusterings exist that were computed on the removed cells.
        _warn_downstream(a, change='filter', context='remove_doublets: the scoring audit retains '
                         'all original input cells.')
    if inplace:
        if wrapper:
            data._adata = target
        else:
            a._inplace_subset_obs(keep)
            a.obs, a.var, a.uns = target.obs, target.var, target.uns
            for k, v in target.obsm.items():
                if isinstance(v, pd.DataFrame):
                    a.obsm[k] = v
            if a.raw is not None:
                for k in target.raw.var:
                    a.raw.var[k] = target.raw.var[k]
                for k, v in target.raw.varm.items():
                    if isinstance(v, pd.DataFrame):
                        a.raw.varm[k] = v
        return data
    return sctidy_object(target, validate=False) if wrapper else target


def _rate_policy(a, expected_doublet_rate, doublet_rate_sd):
    """(rate sd or None for R's default 0.5 * rate + 0.025, recorded platform) of run_scdblfinder.

    Without expected_doublet_rate and doublet_rate_sd, the platform recorded on import decides:
    10x Chromium uses the 10x heuristic rate (R's default); another recorded platform makes the
    threshold data-driven (R dbr.sd = 1, as scDblFinder advises when the rate is unknown); no
    recorded platform keeps the 10x heuristic with a warning.
    """
    record = _registry.section(a, _registry.IMPORT)
    platform = record.get('platform')
    platform = platform if isinstance(platform, str) and platform else None
    if doublet_rate_sd is not None:
        if (isinstance(doublet_rate_sd, (bool, np.bool_)) or not isinstance(doublet_rate_sd, numbers.Real)
                or not 0 < doublet_rate_sd <= 1):
            raise ValueError('doublet_rate_sd must be None or a number in (0, 1]')
        return float(doublet_rate_sd), platform
    if expected_doublet_rate is not None or platform == '10x_chromium':
        return None, platform
    if platform is not None:
        print(f"run_scdblfinder: platform {platform!r} is not 10x Chromium, so the doublet "
              'threshold is data-driven (doublet_rate_sd=1, R dbr.sd = 1); pass '
              'expected_doublet_rate for a known chemistry-specific rate')
        return 1., platform
    warnings.warn("run_scdblfinder: no platform recorded in uns['sctidy']['import']; using the 10x "
                  'heuristic 0.008*n_library_cells/1000. For another chemistry pass '
                  'expected_doublet_rate, or doublet_rate_sd=1 for a data-driven threshold.',
                  UserWarning, stacklevel=3)
    return None, platform


@sctidy_io
def remove_doublets_scdblfinder(data, *, source=None, library_column,
                                unassessed='keep', expected_doublet_rate=None, doublet_rate_sd=None,
                                cluster_column=None,
                                n_features=1352, n_components=20, n_artificial=None, n_iter=3,
                                min_cells=30, random_seed=42, overwrite=False):
    """Score with scDblFinder and drop doublets for one sample or a mapping of samples.

    Shortcut for ``remove_doublets(run_scdblfinder(data, ...), method='scdblfinder',
    unassessed=...)``. A mapping ``{sample_id: object}`` is processed sample by sample (input
    order kept) and returned as a ``sctidy_dict``; each object is scored per ``library_column``
    level as in ``run_scdblfinder``. Inputs are not modified. The ``scDblFinder_score`` and
    ``scDblFinder_class`` columns and the scoring audit stay on the returned objects. The scoring
    parameters and their defaults are those of ``run_scdblfinder``.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object``, or a non-empty mapping ``{sample_id: AnnData or
        sctidy_object}`` (e.g. the output of ``load_samples``).
    source : default None
        Integer counts source: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None`` picks the source
        registered as raw counts in ``uns['sctidy']['sources']``: ``'layer:counts'``, else ``X``,
        else the only counts source (the object default from ``set_default_source`` chooses among
        several); it raises when there is none. Resolved for each object from its own registry.
    library_column : required
        Obs column of capture-library labels; must exist in every object. Required, as in
        ``run_scrublet`` and ``run_scdblfinder``: a sample is not assumed to be one capture
        library. For ``load_samples`` output with one library per sample pass ``'sample_id'``.
    unassessed : default 'keep'
        Cells with NA class (libraries below ``min_cells``): ``'keep'``, ``'drop'`` or ``'error'``,
        as in ``remove_doublets``.
    expected_doublet_rate : default None
        Rate strictly between 0 and 1, as a scalar or a mapping covering exactly the observed
        libraries of each object. ``None`` uses the 10x heuristic ``0.008 * n_library_cells /
        1000`` (R ``dbr.per1k``) as the expected rate; how it is used follows the platform recorded
        on import (``uns['sctidy']['import']['platform']``, set by ``load_samples``):
        ``'10x_chromium'`` uses it as R does; another platform makes the threshold data-driven
        (``doublet_rate_sd=1``, printed); no recorded platform uses it with a warning.
    doublet_rate_sd : default None
        R ``dbr.sd``: the tolerance around the expected rate within which the number of called
        doublets is not penalised when the threshold is chosen. ``None`` uses R's ``0.5 * rate +
        0.025``, or ``1`` for a recorded non-10x platform without ``expected_doublet_rate``; a
        number in (0, 1] is used as given, and ``1`` makes the threshold depend only on the
        classification of artificial doublets (scDblFinder's advice when the rate is unknown).
        Recorded in the audit config (``rate_sd``, ``rate_sd_mode``, ``platform``).
    cluster_column : default None
        Optional obs column of cluster labels; enables the scDblFinder cluster-based doublet
        simulation. ``None`` uses random-pair simulation.
    n_features : default 1352
        Integer >= 3: number of features selected for scoring.
    n_components : default 20
        Integer >= 2: number of principal components (capped by the data size).
    n_artificial : default None
        Integer >= 10: number of artificial doublets. ``None`` uses ``min(25000, max(1500, ceil(0.8
        * n_cells), 10 * n_clusters**2))`` (the cluster term only with ``cluster_column``).
    n_iter : default 3
        Integer >= 1: number of classifier training iterations.
    min_cells : default 30
        Integer >= 10: minimum number of nonzero cells for a library to be scored.
    random_seed : default 42
        Integer in [0, 2**32-1]; a per-library seed is derived from it and the library label.
    overwrite : default False
        Python bool. Must be ``True`` when scDblFinder columns or record already exist.

    Returns
    -------
    One ``sctidy_object`` for a single input, or a ``sctidy_dict`` ``{sample_id: sctidy_object}``
    for a mapping.

    Examples
    --------
    >>> from sctidy.qc.doublets import remove_doublets_scdblfinder
    >>> cleaned = remove_doublets_scdblfinder(samples, library_column='sample_id')  # {sample_id: sctidy_object}
    >>> cleaned = remove_doublets_scdblfinder(samples, library_column='sample_id', expected_doublet_rate=0.06, random_seed=1)
    """
    from sctidy.core.tidy_object import sctidy_object
    scoring = dict(expected_doublet_rate=expected_doublet_rate, doublet_rate_sd=doublet_rate_sd,
                   cluster_column=cluster_column,
                   n_features=n_features, n_components=n_components, n_artificial=n_artificial,
                   n_iter=n_iter, min_cells=min_cells, random_seed=random_seed, overwrite=overwrite)

    def one(obj, label):
        a = obj.adata if isinstance(obj, sctidy_object) else obj
        if not isinstance(a, ad.AnnData):
            raise TypeError(f'{label} must be AnnData or sctidy_object')
        if library_column not in a.obs:
            raise KeyError(f'{label}: obs column {library_column!r} not found')
        scored = run_scdblfinder(a, source=source, library_column=library_column, **scoring)
        kept = remove_doublets(scored, method='scdblfinder', unassessed=unassessed)
        return sctidy_object(kept, validate=False)

    if isinstance(data, Mapping):
        if not data:
            raise ValueError('data mapping is empty')
        for obj in data.values():  # check every sample before scoring any
            require_cells(obj, 'remove_doublets_scdblfinder')
        return _once_per_sample(data.items(), lambda name, obj: one(obj, f'sample {name!r}'))
    require_cells(data, 'remove_doublets_scdblfinder')
    return one(data, 'data')
