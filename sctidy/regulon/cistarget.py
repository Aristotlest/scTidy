"""Strict table boundary around pySCENIC-compatible cisTarget operations.

Runs scTidy's native ports of pySCENIC 0.12.1/ctxcore 0.2.0
(sctidy.regulon._pyscenic_native, sctidy.regulon._ctxcore_native) in the current process; no
pySCENIC, ctxcore or Dask import. pyarrow is needed to read Feather rankings.
No resource discovery, downloads, expression transformation, external pickle
loading or research-file output.
"""
import math
import numbers
import os
import random
import warnings
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from sctidy.regulon._memory import expression_preflight as _expression_preflight
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import require_single_thread, single_threaded


_FIELDS = ('AUC', 'NES', 'MotifSimilarityQvalue', 'OrthologousIdentity',
           'Annotation', 'Context', 'TargetGenes', 'RankAtMax')
_NUMERIC = ('AUC', 'NES', 'MotifSimilarityQvalue', 'OrthologousIdentity', 'RankAtMax')


def _ids(values, label, unique=False):
    values = list(values)
    if any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError(f'{label} requires nonblank string IDs')
    if unique and len(set(values)) != len(values):
        raise ValueError(f'{label} must be unique')
    return values


def _dtype(dtype, label):
    if not isinstance(dtype, np.dtype) or dtype.kind not in 'iuf':
        raise TypeError(f'{label} requires dense NumPy real numeric dtype, not bool/object/complex/extension')


def _real(value, label, low, high, open_low=False, open_high=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f'{label} must be a non-boolean real number')
    if (not math.isfinite(value) or value < low or value > high
            or (open_low and value == low) or (open_high and value == high)):
        raise ValueError(f'{label} is outside its valid finite range')
    return float(value)


def _positive_int(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f'{label} must be a non-boolean integer')
    if value < 1:
        raise ValueError(f'{label} must be positive')
    return int(value)


def _sequence(value, label):
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise TypeError(f'{label} must be a nonempty explicit sequence')
    return list(value)


def _path(value, label):
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(f'{label} requires a local file path')
    text = os.fspath(value)
    if not isinstance(text, str) or not text or '://' in text or text.lower().endswith('.part'):
        raise ValueError(f'{label} requires a complete local file, not a URL or .part')
    path = Path(text).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f'{label} requires an existing regular file')
    return path


@contextmanager
def _rng_state():
    py, numpy = random.getstate(), np.random.get_state()
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(numpy)


def _backend():
    try:
        import pyarrow  # noqa: F401  (Feather ranking databases)
    except ImportError as exc:
        raise ImportError('cisTarget ranking databases require pyarrow in the active Python environment '
                          '(install the regulon extra); no environment is modified automatically') from exc
    from threadpoolctl import threadpool_limits
    from sctidy.regulon._ctxcore_native import FeatherRankingDatabase, derive_rank_cutoff
    from sctidy.regulon._pyscenic_native import (
        df2regulons,
        load_motif_annotations,
        modules_from_adjacencies,
        prune2df,
    )
    return dict(threadpool_limits=threadpool_limits, FeatherRankingDatabase=FeatherRankingDatabase,
                derive_rank_cutoff=derive_rank_cutoff, modules_from_adjacencies=modules_from_adjacencies,
                load_motif_annotations=load_motif_annotations, prune2df=prune2df,
                df2regulons=df2regulons)


def _empty_motif():
    columns = pd.MultiIndex.from_product([['Enrichment'], _FIELDS])
    frame = pd.DataFrame({c: pd.Series(dtype='float64' if c[1] in _NUMERIC else object)
                          for c in columns})
    frame.columns = columns
    frame.index = pd.MultiIndex.from_arrays([[], []], names=['TF', 'MotifID'])
    return frame


def _motif_table(frame):
    # Read by position, never Series/DataFrame.copy(): arbitrary attrs are untrusted.
    if not isinstance(frame, pd.DataFrame):
        raise TypeError('motif_enrichment must be a native typed DataFrame')
    if (not isinstance(frame.index, pd.MultiIndex) or frame.index.nlevels != 2
            or list(frame.index.names) != ['TF', 'MotifID']):
        raise ValueError('motif index must be exactly TF/MotifID')
    expected = {('Enrichment', f) for f in _FIELDS}
    if (not isinstance(frame.columns, pd.MultiIndex) or frame.columns.nlevels != 2
            or not frame.columns.is_unique or set(frame.columns) != expected):
        raise ValueError('motif columns must be the exact eight native Enrichment fields')
    tfs = _ids(frame.index.get_level_values(0), 'TF')
    motifs = _ids(frame.index.get_level_values(1), 'MotifID')
    raw = frame.to_numpy(copy=False)
    data = {}
    for field in _FIELDS:
        pos = frame.columns.get_loc(('Enrichment', field))
        values = raw[:, pos]
        dtype = frame.dtypes.iloc[pos]
        if field in _NUMERIC:
            _dtype(dtype, field)
            numeric = np.asarray(values, dtype=dtype)
            # Native missing motif-similarity and orthology evidence is legal.
            if field in ('MotifSimilarityQvalue', 'OrthologousIdentity'):
                present = numeric[~pd.isna(numeric)]
                if not np.isfinite(present).all() or (present < 0).any() or (present > 1).any():
                    raise ValueError(f'{field} must be missing or in [0, 1]')
            elif not np.isfinite(numeric).all() or (numeric < 0).any():
                raise ValueError(f'{field} must be finite nonnegative')
            if field == 'RankAtMax' and not (numeric == np.floor(numeric)).all():
                raise ValueError('RankAtMax must be integer-valued')
            data[field] = numeric.copy()
        else:
            if dtype != np.dtype(object):
                raise TypeError(f'{field} must have native object dtype')
            detached = []
            for value in values:
                if field == 'Context':
                    if (not isinstance(value, frozenset)
                            or any(not isinstance(s, str) or not s.strip() for s in value)
                            or len(value & {'activating', 'repressing'}) != 1):
                        raise ValueError('Context must be typed frozenset[str] with exactly one sign')
                    detached.append(frozenset(value))
                elif field == 'TargetGenes':
                    if not isinstance(value, (list, tuple)) or not value:
                        raise ValueError('TargetGenes requires nonempty typed pairs, not serialized text')
                    pairs = []
                    for pair in value:
                        if not isinstance(pair, tuple) or len(pair) != 2:
                            raise ValueError('TargetGenes entries must be (ID, weight) tuples')
                        gene, weight = pair
                        _ids([gene], 'TargetGenes ID')
                        weight = _real(weight, 'target weight', 0, math.inf)
                        pairs.append((gene, weight))
                    if len({g for g, _ in pairs}) != len(pairs):
                        raise ValueError('duplicate TargetGenes within one motif row')
                    detached.append(pairs)
                else:
                    if not isinstance(value, str) and value is not None and not (isinstance(value, numbers.Real) and pd.isna(value)):
                        raise ValueError('Annotation must be native string or missing evidence')
                    detached.append(value)
            data[field] = pd.Series(detached, dtype=object).to_numpy()
    result = pd.DataFrame({('Enrichment', f): data[f] for f in _FIELDS})
    result.columns = pd.MultiIndex.from_product([['Enrichment'], _FIELDS])
    result.index = pd.MultiIndex.from_arrays([tfs, motifs], names=['TF', 'MotifID'])
    return result


@single_threaded
def run_pyscenic_cistarget(expression, adjacency, *, ranking_paths,
                           motif_annotations_path, expression_scale,
                           rank_threshold=5000, auc_threshold=0.01,
                           nes_threshold=3.0, min_genes=5,
                           thresholds=(0.75, 0.9), top_n_targets=(50,),
                           top_n_regulators=(5, 10, 50), rho_threshold=0.03,
                           mask_dropouts=True, keep_only_activating=True,
                           motif_similarity_fdr_cutoff=0.001,
                           orthologous_identity_threshold=0.0,
                           weighted_recovery=False, n_jobs=1, max_memory_bytes=None):
    """Return one native-shaped motif-enrichment table, never save files.

    Inputs are exact dense cells x genes and TF/target/importance tables.
    Scales are caller declarations, not transformations; normalized includes
    nonnegative log1p values. Correlations depend on the chosen scale.
    min_genes includes native add_tf's default self-TF (weight 1.0).
    Databases are processed serially in the calling process (pySCENIC prune2df
    order: database-major, then modules). RNG restoration is not thread safety.
    Resources' species/assembly/namespace compatibility is caller responsibility.
    Optional max_memory_bytes checks conservative known dense arrays in bytes
    before copies/imports, not a hard RSS bound. Ranking resources and backend
    extra allocations are not bounded. None preserves behavior without OOM protection.
    ``n_jobs``: only 1 is supported in this release.

    Parameters
    ----------
    expression : required
        Dense cells x genes ``pandas.DataFrame`` (at least two cells) with real numeric dtypes,
        finite nonnegative values and unique nonblank string IDs. Used for TF-target Pearson
        correlations.
    adjacency : required
        ``pandas.DataFrame`` with exactly the columns ``TF``, ``target``, ``importance`` (e.g. from
        ``run_pyscenic_grn``); all nodes must be expression genes; finite nonnegative importance;
        no self-loops or duplicate pairs. An empty table returns an empty motif table.
    ranking_paths : required
        Nonempty sequence of paths to existing local ranking database files (no URLs, ``.part``
        files or duplicates).
    motif_annotations_path : required
        Path to an existing local motif annotation table (tab-separated, read by the native
        loader).
    expression_scale : required
        Required declaration: ``'counts'`` (integer values required) or ``'normalized'`` (includes
        nonnegative log1p). No transformation is applied; correlation signs depend on the scale.
    rank_threshold : default 5000
        Positive integer rank cutoff for recovery curves; must be valid for each database (it is
        never shrunk).
    auc_threshold : default 0.01
        Fraction in ``(0, 1]`` of the ranking used to compute motif AUCs. ``0.01``, ``min_genes=5``
        and ``mask_dropouts=True`` are the values of the reference script ``pyscenic_process.py``
        (``pyscenic ctx --auc_threshold 0.01 --min_genes 5 --mask_dropouts``); the pySCENIC CLI
        defaults are ``0.05``, ``20`` and ``False``.
    nes_threshold : default 3.0
        Positive normalised enrichment score; motifs with NES at or above it are kept.
    min_genes : default 5
        Positive integer minimum module size (counted after the TF itself is added to the module).
    thresholds : default (0.75, 0.9)
        Nonempty sequence of unique values in ``(0, 1)``; importance quantiles used to form modules
        of targets above each quantile.
    top_n_targets : default (50,)
        Nonempty sequence of unique positive integers; modules of the top N targets per TF by
        importance.
    top_n_regulators : default (5, 10, 50)
        Nonempty sequence of unique positive integers; modules built from the top N TFs per target.
    rho_threshold : default 0.03
        Value in ``(0, 1)``; Pearson correlation above ``+rho_threshold`` marks an edge activating
        and below ``-rho_threshold`` repressing.
    mask_dropouts : default True
        Strict bool; ``True`` computes each TF-target correlation only on cells where both genes
        are nonzero.
    keep_only_activating : default True
        Strict bool; ``True`` builds modules from activating edges only, ``False`` also builds
        repressing modules.
    motif_similarity_fdr_cutoff : default 0.001
        Value in ``[0, 1]``; motif annotations with motif-similarity q-value above it are dropped.
    orthologous_identity_threshold : default 0.0
        Value in ``[0, 1]``; motif annotations with orthologous identity below it are dropped.
    weighted_recovery : default False
        Strict bool; ``True`` weights recovery by module gene weights, ``False`` uses unit weights
        for recovery (it does not change membership weights).
    n_jobs : default 1
        Only ``1`` is supported in this version.
    max_memory_bytes : default None
        Optional positive integer budget in bytes checked against an estimate of known dense arrays
        before copies; exceeding it raises ``MemoryError``. Not a hard RSS limit. ``None`` skips
        the check.

    Returns
    -------
    ``pandas.DataFrame`` with a (``TF``, ``MotifID``) MultiIndex and the eight ``('Enrichment',
    field)`` columns ``AUC``, ``NES``, ``MotifSimilarityQvalue``, ``OrthologousIdentity``,
    ``Annotation``, ``Context``, ``TargetGenes``, ``RankAtMax``. Empty (same schema) when there are
    no edges, modules or enriched motifs.

    Examples
    --------
    >>> from sctidy.regulon.cistarget import run_pyscenic_cistarget
    >>> motif_enrichment = run_pyscenic_cistarget(expression, adjacency, ranking_paths=['hg38_10kbp_up_10kbp_down.genes_vs_motifs.rankings.feather'], motif_annotations_path='motifs-v10nr_clust-nr.hgnc-m0.001-o0.0.tbl', expression_scale='counts')
    """
    _expression_preflight(expression, 'ctx', max_memory_bytes,
                         edges=len(adjacency) if isinstance(adjacency, pd.DataFrame) else 0,
                         mask_dropouts=mask_dropouts)
    if not isinstance(expression, pd.DataFrame):
        raise TypeError('expression must be a dense cells x genes DataFrame')
    if expression.empty or len(expression) < 2:
        raise ValueError('expression requires at least two cells and nonempty genes')
    cells = _ids(expression.index, 'cell IDs', True)
    genes = _ids(expression.columns, 'gene IDs', True)
    if not isinstance(expression_scale, str) or expression_scale not in ('counts', 'normalized'):
        raise ValueError('expression_scale must be counts or normalized')
    for dtype in expression.dtypes:
        _dtype(dtype, 'expression')
    raw = expression.to_numpy(copy=False)
    if not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError('expression must be finite and nonnegative')
    if expression_scale == 'counts' and not (raw == np.floor(raw)).all():
        raise ValueError('counts requires integer values')
    if not isinstance(adjacency, pd.DataFrame):
        raise TypeError('adjacency must be a DataFrame')
    if not adjacency.columns.is_unique or len(adjacency.columns) != 3 or set(adjacency.columns) != {'TF', 'target', 'importance'}:
        raise ValueError('adjacency requires exactly TF/target/importance, no extra metadata')
    _dtype(adjacency.dtypes.iloc[adjacency.columns.get_loc('importance')], 'importance')
    a = adjacency.to_numpy(copy=False)
    tf = _ids(a[:, adjacency.columns.get_loc('TF')], 'adjacency TF')
    target = _ids(a[:, adjacency.columns.get_loc('target')], 'adjacency target')
    weights = np.asarray(a[:, adjacency.columns.get_loc('importance')], dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('importance must be finite nonnegative')
    if not (set(tf) | set(target)) <= set(genes):
        raise ValueError('all adjacency nodes must match expression genes exactly')
    if any(t == g for t, g in zip(tf, target)) or len(set(zip(tf, target))) != len(tf):
        raise ValueError('adjacency self-loops and duplicate TF-target pairs are forbidden')
    rank_threshold = _positive_int(rank_threshold, 'rank_threshold')
    min_genes = _positive_int(min_genes, 'min_genes')
    require_single_thread(n_jobs, 'n_jobs')
    auc_threshold = _real(auc_threshold, 'auc_threshold', 0, 1, open_low=True)
    nes_threshold = _real(nes_threshold, 'nes_threshold', 0, math.inf, open_low=True)
    rho_threshold = _real(rho_threshold, 'rho_threshold', 0, 1, True, True)
    motif_similarity_fdr_cutoff = _real(motif_similarity_fdr_cutoff, 'motif_similarity_fdr_cutoff', 0, 1)
    orthologous_identity_threshold = _real(orthologous_identity_threshold, 'orthologous_identity_threshold', 0, 1)
    checked = []
    for value, label, quantile in ((thresholds, 'thresholds', True), (top_n_targets, 'top_n_targets', False),
                                    (top_n_regulators, 'top_n_regulators', False)):
        values = _sequence(value, label)
        values = tuple(_real(v, label, 0, 1, True, True) if quantile else _positive_int(v, label) for v in values)
        if len(set(values)) != len(values):
            raise ValueError(f'{label} must be unique')
        checked.append(values)
    thresholds, top_n_targets, top_n_regulators = checked
    for value, label in ((mask_dropouts, 'mask_dropouts'), (keep_only_activating, 'keep_only_activating'),
                         (weighted_recovery, 'weighted_recovery')):
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f'{label} must be bool')
    paths = [_path(p, 'ranking_paths') for p in _sequence(ranking_paths, 'ranking_paths')]
    if len(set(paths)) != len(paths) or len({(p.stat().st_dev, p.stat().st_ino) for p in paths}) != len(paths):
        raise ValueError('ranking_paths must not contain duplicate local files')
    annotations = _path(motif_annotations_path, 'motif_annotations_path')
    x = pd.DataFrame(np.array(raw, copy=True), index=cells, columns=genes)
    adj = pd.DataFrame({'TF': tf, 'target': target, 'importance': weights.copy()})
    with _rng_state():
        b = _backend()
        with b['threadpool_limits'](limits=1):
            dbs = [b['FeatherRankingDatabase'](str(p), f'ranking_{i}') for i, p in enumerate(paths)]
            for db in dbs:
                try:
                    b['derive_rank_cutoff'](auc_threshold, db.total_genes, rank_threshold)
                except (AssertionError, ValueError) as exc:
                    raise ValueError('native rank cutoff invalid for ranking universe; rank_threshold is never shrunk') from exc
            motif_annotations = b['load_motif_annotations'](
                str(annotations), motif_similarity_fdr=motif_similarity_fdr_cutoff,
                orthologous_identity_threshold=orthologous_identity_threshold)
            if adj.empty:
                return _motif_table(_empty_motif())
            positions = {g: i for i, g in enumerate(genes)}
            unassessable = 0
            for t, g in zip(tf, target):
                left, right = raw[:, positions[t]], raw[:, positions[g]]
                mask = ((left != 0) & (right != 0)) if mask_dropouts else np.ones(len(left), dtype=bool)
                if mask.sum() < 2 or np.ptp(left[mask]) == 0 or np.ptp(right[mask]) == 0:
                    unassessable += 1
            if unassessable:
                warnings.warn(f'{unassessable} adjacency correlations unassessable (constant/dropout); '
                              'not usable as signed evidence', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
            modules = b['modules_from_adjacencies'](adj, x, thresholds=thresholds,
                top_n_targets=top_n_targets, top_n_regulators=top_n_regulators, min_genes=min_genes,
                keep_only_activating=bool(keep_only_activating),
                rho_threshold=rho_threshold, rho_mask_dropouts=bool(mask_dropouts))
            for db in dbs:
                universe = set(db.genes)
                for module in modules:
                    matched = len(set(module.genes) & universe)
                    fraction = matched / len(module.genes)
                    if fraction < .8:
                        raise ValueError(
                            f'native module ranking coverage below 80%: module {module.name!r} has '
                            f'{matched}/{len(module.genes)} genes in ranking database {db.name!r}; '
                            'no modules silently skipped. Restrict expression/adjacency genes to the '
                            'genes of the ranking database')
                    if fraction < 1:
                        warnings.warn(f'module ranking coverage {matched}/{len(module.genes)}; '
                                      'native recovery uses matched genes only', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
            if not modules:
                return _motif_table(_empty_motif())
            native = b['prune2df'](dbs, modules, motif_annotations, rank_threshold=rank_threshold,
                                   auc_threshold=auc_threshold, nes_threshold=nes_threshold,
                                   weighted_recovery=bool(weighted_recovery), filter_for_annotation=True)
            return _motif_table(native)


@single_threaded
def finalize_pyscenic_regulons(motif_enrichment):
    """Return detached regulon/tf/target/weight membership using native union.

    Repeated evidence uses native maximum weight and native extended names.
    Weights originate in adjacency leading edges, including native add_tf's
    default self-TF weight 1.0; they are not all trained self-edge importances.
    Missing annotation evidence is preserved, not filled. No CSV parsing.

    Parameters
    ----------
    motif_enrichment : required
        Native-typed motif-enrichment ``pandas.DataFrame`` as returned by
        ``run_pyscenic_cistarget`` (exact TF/MotifID index and eight Enrichment fields, validated).

    Returns
    -------
    ``pandas.DataFrame`` with columns ``regulon``, ``tf``, ``target``, ``weight`` (float64), one TF
    per regulon and unique (regulon, target) pairs; directly usable as ``regulons`` in
    ``run_pyscenic_aucell``. Empty with the same columns when the input is empty.

    Examples
    --------
    >>> from sctidy.regulon.cistarget import finalize_pyscenic_regulons
    >>> regulons = finalize_pyscenic_regulons(motif_enrichment)
    """
    table = _motif_table(motif_enrichment)
    result = pd.DataFrame({c: pd.Series(dtype='float64' if c == 'weight' else object)
                           for c in ('regulon', 'tf', 'target', 'weight')})
    if table.empty:
        return result
    with _rng_state():
        from sctidy.regulon._pyscenic_native import df2regulons
        regs = df2regulons(table)
        rows = [(r.name, r.transcription_factor, g, float(w))
                for r in regs for g, w in r.gene2weight.items()]
    if rows:
        result = pd.DataFrame(rows, columns=['regulon', 'tf', 'target', 'weight'])
        result['weight'] = result['weight'].astype('float64')
        for col in ('regulon', 'tf', 'target'):
            _ids(result[col], col)
        weights = result['weight'].to_numpy()
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError('native final membership has invalid weights')
        if result.duplicated(['regulon', 'target']).any() or (result.groupby('regulon')['tf'].nunique() != 1).any():
            raise ValueError('native final membership has duplicate targets or ambiguous TFs')
    return result
