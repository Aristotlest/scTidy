"""Native SingleR 2.16.0 single-reference cell annotation (classic or wilcox markers).

Ports ``SingleR()`` -> ``trainSingleR()`` + ``classifySingleR()`` of SingleR
2.16.0 (R 4.6.2) for one reference with ``de.method = "classic"`` or
``"wilcox"`` and ``aggr.ref = FALSE``: marker choice (``getClassicMarkers``, or
the pairwise-AUC markers of scrapper 1.8.0 ``scoreMarkers``), Spearman
scores from scaled ranks, the per-label quantile, fine-tuning, ``pruneScores``
and cluster mode (``clusters=``). The arithmetic follows the C++ libraries
SingleR calls (assorthead 1.8.0: singlepp, singler_classic_markers,
scran_markers, scran_blocks, topicks, quickstats, scran_aggregate); see ``sctidy/annotation/_singler_core.py``,
docs/SINGLER.md and licenses/singler/NOTICE.md. No R runtime bridge.

Both inputs must already be log-expression values (for example log-normalized
counts); the source matrices are always named explicitly.
"""
import numbers

import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.annotation import _singler_core as core
from sctidy.core import _registry
from sctidy.core._threads import single_threaded
from sctidy.core._adata_utils import _native_adata as _native
from sctidy.core._adata_utils import _copy_uns
from sctidy._utils.checks import _mapping
from sctidy.core._adata_utils import _source_axis as _source
from sctidy._utils.checks import _bool_flag as _bool
from sctidy.core._adata_utils import _target
from sctidy.core.single_cell import _writable
from sctidy.core._boundary import sctidy_io

__all__ = ['run_singler']
SINGLER_VERSION = core.SINGLER_VERSION
_METHOD = f'singler_{SINGLER_VERSION}_classic_v1'
_METHOD_WILCOX = f'singler_{SINGLER_VERSION}_wilcox_v1'
_MAX_MARKER_ROWS = 50000


def _matrix(a, source):
    if source == 'X':
        return a.X
    if source == 'raw':
        return a.raw.X
    return a.layers[source[6:]]


def _block(matrix, rows, cols):
    block = matrix[np.ix_(rows, cols)]
    block = block.toarray() if sparse.issparse(block) else np.asarray(block)
    return np.array(block, dtype=np.float64, copy=True)


def _reference_labels(values):
    """as.character(labels) with NA cells dropped (trainSingleR)."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        values = values.astype(object)
    raw = list(values)
    keep = np.array([not (x is None or (isinstance(x, float) and np.isnan(x)) or x is pd.NA) for x in raw])
    labels = [raw[i] for i in np.flatnonzero(keep)]
    if not labels:
        raise ValueError('reference labels are all missing')
    if all(isinstance(x, str) and x.strip() for x in labels):
        out = labels
    elif all(isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) for x in labels):
        out = [str(int(x)) for x in labels]
    else:
        raise ValueError('reference labels must be nonblank strings or non-bool integers (missing values '
                         'drop the cell, as in SingleR)')
    return keep, out


def _clusters(values):
    """scrapper aggregateAcrossCells factor levels: factor levels (unused dropped) or sorted values."""
    if values.isna().any():
        raise ValueError('groupby column contains missing values')
    if isinstance(values.dtype, pd.CategoricalDtype):
        used = set(values.astype(object))
        levels = [c for c in values.cat.categories if c in used]
        codes = {c: i for i, c in enumerate(levels)}
        groups = np.array([codes[x] for x in values.astype(object)], dtype=np.int64)
        names = [str(c) for c in levels]
    else:
        raw = list(values)
        if all(isinstance(x, str) for x in raw):
            levels = sorted(set(raw))
        elif all(isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) for x in raw):
            raw = [int(x) for x in raw]
            levels = sorted(set(raw))
        else:
            raise ValueError('groupby column must be categorical, strings or non-bool integers')
        codes = {c: i for i, c in enumerate(levels)}
        groups = np.array([codes[x] for x in raw], dtype=np.int64)
        names = [str(c) for c in levels]
    if len(set(names)) != len(names):
        raise ValueError('groupby levels must have distinct string forms')
    return groups, names


def _real(value, name, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not np.isfinite(value):
        raise ValueError(f'{name} must be a finite real number')
    value = float(value)
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f'{name} must be in [{low}, {high}]')
    return value


@sctidy_io
@single_threaded
def run_singler(data, reference, *, label_column, source=None, reference_source=None,
                groupby=None, de_method='classic', de_n=None, quantile=0.8,
                fine_tune=True, tune_threshold=0.05, prune=True, aggr_ref=False,
                features=None, return_type='query', key_added='singler',
                overwrite=False, inplace=False, max_dense_bytes=268435456):
    """Annotate ``data`` with one labelled ``reference`` as SingleR 2.16.0 does.

    Equivalent to ``SingleR(test, ref, labels, de.method = "classic" | "wilcox", de.n,
    quantile, fine.tune, tune.thresh, prune, clusters)`` on dense log-expression.
    ``source``/``reference_source`` ('X', 'raw' or 'layer:<key>') name the query
    and reference log-expression; ``label_column`` is a reference obs column
    (missing labels drop those reference cells, as in R). ``groupby`` is a query
    obs column used as R ``clusters``: log-expression is summed per group and
    each group is annotated once; cells receive their group's result.

    ``de_n=None`` uses ``round(500 * (2/3)^log2(n_labels))`` markers per label
    pair for ``'classic'`` and 10 for ``'wilcox'`` (genes with the largest
    pairwise AUC above 0.5). ``de_method='t'``, ``aggr_ref=True`` and
    ``features`` (R ``restrict``) are not ported and raise ``NotImplementedError``.

    Results (``return_type='query'``): obs ``<key>_labels``,
    ``<key>_pruned_labels`` (if ``prune``) and ``<key>_delta_next``; obsm
    ``<key>_scores`` (cells x labels DataFrame of the non-fine-tuned scores);
    and ``uns['sctidy']['annotation']['run_singler'][key]``. ``'predictions'``
    returns one DataFrame (rows = cells, or groups with ``groupby``) with
    ``labels``, ``pruned_labels``, ``delta_next`` and ``scores.<label>``;
    ``'both'`` returns ``{'query', 'predictions'}``. Neither input is modified
    unless ``inplace=True`` (query only); existing outputs need
    ``overwrite=True``. Nothing is saved. ``max_dense_bytes`` bounds the dense
    marker matrices before they are built.

    Parameters
    ----------
    data : required
        Query AnnData or ``sctidy_object`` (in memory).
    reference : required
        Reference AnnData or ``sctidy_object`` (in memory).
    label_column : required
        Reference ``obs`` column with labels; reference cells with missing labels are dropped, as
        in R.
    source : default None
        Query log-expression: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None`` picks for the query
        the one source registered as natural-log1p normalized in ``uns['sctidy']['sources']``
        (``'layer:lognorm'`` after ``normalize_log1p``, ``'layer:data'`` for a Seurat object whose
        ``data`` layer reproduces LogNormalize); among several the object default
        (``set_default_source``) chooses, otherwise it raises, as it does when there is none.
    reference_source : default None
        Reference log-expression: ``'X'``, ``'raw'`` or ``'layer:<key>'``. ``None`` picks, on the
        reference object, the one source registered as natural-log1p normalized in its
        ``uns['sctidy']['sources']`` (``'layer:lognorm'`` after ``normalize_log1p``,
        ``'layer:data'`` for a Seurat object whose ``data`` layer reproduces LogNormalize); among
        several the reference's default (``set_default_source``) chooses, otherwise it raises, as
        it does when there is none.
    groupby : default None
        Optional query ``obs`` column used as R ``clusters``: expression is summed per group, each
        group is annotated once and cells receive their group's result.
    de_method : default 'classic'
        ``'classic'`` (median differences, ``getClassicMarkers``) or ``'wilcox'`` (pairwise AUC >
        0.5, scrapper ``scoreMarkers``); ``'t'`` raises ``NotImplementedError``.
    de_n : default None
        Markers per label pair (non-negative integer); ``None`` uses ``round(500 *
        (2/3)^log2(n_labels))`` for ``'classic'`` and 10 for ``'wilcox'``.
    quantile : default 0.8
        Real in [0, 1]; quantile of the per-reference-cell correlations used as each label's score.
    fine_tune : default True
        Bool; run SingleR fine-tuning.
    tune_threshold : default 0.05
        Finite real; labels within this distance of the top score stay in use during fine-tuning.
    prune : default True
        Bool; compute pruned labels (cells with outlying low delta set to NA).
    aggr_ref : default False
        Only ``False`` is supported; ``True`` raises ``NotImplementedError``.
    features : default None
        R ``restrict``; only ``None`` is supported in this release.
    return_type : default 'query'
        ``'query'``, ``'predictions'`` or ``'both'``.
    key_added : default 'singler'
        Non-blank key without whitespace or ``/`` used to name outputs.
    overwrite : default False
        Bool; required to replace existing outputs with the same key.
    inplace : default False
        Bool; write into ``data`` (not allowed with ``return_type='predictions'``).
    max_dense_bytes : default 268435456
        Positive integer bounding dense marker matrices before they are built.

    Returns
    -------
    Query object of the input type (``'query'``); a ``DataFrame`` (rows = cells, or groups with
    ``groupby``) with ``labels``, ``pruned_labels`` (if ``prune``), ``delta_next`` and
    ``scores.<label>`` (``'predictions'``); or ``dict`` ``{'query', 'predictions'}`` (``'both'``).

    Examples
    --------
    >>> from sctidy.annotation.singler import run_singler
    >>> adata = run_singler(adata, ref, label_column='celltype', source='layer:lognorm', reference_source='layer:lognorm', groupby='seurat_louvain_res_0_5')
    """
    from sctidy.core.tidy_object import sctidy_object, _record, _mapping as _record_mapping
    wrapped = isinstance(data, sctidy_object)
    for name, value in (('fine_tune', fine_tune), ('prune', prune), ('aggr_ref', aggr_ref),
                        ('overwrite', overwrite), ('inplace', inplace)):
        _bool(value, name)
    if return_type not in ('query', 'predictions', 'both'):
        raise ValueError("return_type must be 'query', 'predictions' or 'both'")
    if inplace and return_type == 'predictions':
        raise ValueError('inplace requires query output')
    if de_method == 't':
        raise NotImplementedError("de_method='t' is not ported (scrapper::scoreMarkers Cohen's d); "
                                  "use de_method='classic' or 'wilcox'")
    if de_method not in ('classic', 'wilcox'):
        raise ValueError("de_method must be 'classic' or 'wilcox'")
    if aggr_ref:
        raise NotImplementedError('aggr_ref=True is not ported: aggregateReference uses scrapper k-means, '
                                  'which has no exact scTidy port')
    if features is not None:
        raise NotImplementedError('features (R restrict=) is not ported in this release')
    if de_n is not None and (isinstance(de_n, bool) or not isinstance(de_n, numbers.Integral) or de_n < 0):
        raise ValueError('de_n must be None or a nonnegative integer')
    quantile = _real(quantile, 'quantile', 0.0, 1.0)
    tune_threshold = _real(tune_threshold, 'tune_threshold')
    if isinstance(max_dense_bytes, bool) or not isinstance(max_dense_bytes, numbers.Integral) or max_dense_bytes <= 0:
        raise ValueError('max_dense_bytes must be a positive integer')
    if not isinstance(key_added, str) or not key_added.strip() or any(c.isspace() for c in key_added) or '/' in key_added:
        raise ValueError('key_added must be a nonblank key without whitespace or slash')
    key = key_added

    q, r = _native(data), _native(reference)
    if return_type != 'predictions':
        _writable(q, not inplace)
    if label_column not in r.obs:
        raise ValueError('unknown label_column in reference obs')
    if groupby is not None and groupby not in q.obs:
        raise ValueError('unknown groupby column in query obs')
    from sctidy.core._sources import LOG1P, resolve_source
    source = resolve_source(q, source, LOG1P)
    reference_source = resolve_source(r, reference_source, LOG1P)
    q_genes = _source(q, source)
    r_genes = _source(r, reference_source)

    owned_obs = [f'{key}_labels', f'{key}_pruned_labels', f'{key}_delta_next']
    root = _registry.root(q, strict=True)
    annotation = _registry.section(q, _registry.ANNOTATION, strict=True)
    records = _mapping(annotation.get('run_singler', {}), 'run_singler records')
    if return_type != 'predictions':
        exists = [c for c in owned_obs if c in q.obs] + [f'{key}_scores'] * (f'{key}_scores' in q.obsm)
        if key in records:
            exists.append(f'record {key}')
        if exists and not overwrite:
            raise ValueError(f'existing SingleR output {exists}; use overwrite=True')
        if _record_mapping(_record(q), 'defaults').get('idents') in set(owned_obs):
            raise ValueError('SingleR output cannot overwrite active identities')

    # SingleR(): test rows restricted to reference genes; trainSingleR cleans the
    # reference (rows with missing values dropped) and intersects in test order.
    r_set = set(r_genes)
    test_genes = [g for g in q_genes if g in r_set]
    if not test_genes:
        raise ValueError("no common genes between 'test' and 'ref'")
    r_pos = pd.Index(r_genes).get_indexer(test_genes)
    r_matrix = _matrix(r, reference_source)
    all_cells = np.arange(r.n_obs)
    chunk_budget = max(1, max_dense_bytes // 4)
    step = max(1, int(chunk_budget // max(1, 8 * r.n_obs)))
    nan_gene = np.zeros(len(test_genes), dtype=bool)
    for start in range(0, len(test_genes), step):
        block = _block(r_matrix, all_cells, r_pos[start:start + step])
        nan_gene[start:start + step] = np.isnan(block).any(axis=0)
        if np.isinf(block).any():
            raise ValueError('reference expression contains infinite values')
    common = [g for g, bad in zip(test_genes, nan_gene) if not bad]
    if not common:
        raise ValueError('no common genes left after removing reference genes with missing values')

    keep_cells, labels = _reference_labels(r.obs[label_column])
    ref_cells = np.flatnonzero(keep_cells)
    ulabels = sorted(set(labels))
    label_index = pd.Index(ulabels).get_indexer(labels).astype(np.int64)
    L = len(ulabels)
    if de_n is not None:
        num_keep = int(de_n)
    else:
        num_keep = core.default_number(L) if de_method == 'classic' else 10

    # .identify_genes: markers on the reference rows in test.genes (reference order).
    common_set = set(common)
    ref_order_genes = [g for g in r_genes if g in common_set]
    ref_order_pos = pd.Index(r_genes).get_indexer(ref_order_genes)
    if de_method == 'classic':
        medians = core.label_medians(lambda cells, a, b: _block(r_matrix, ref_cells[cells], ref_order_pos[a:b]),
                                     label_index, L, len(ref_order_genes), chunk_budget)
        marker_rows = core.classic_markers(medians, num_keep)
    else:
        marker_rows = core.wilcox_markers(lambda a, b: _block(r_matrix, ref_cells, ref_order_pos[a:b]),
                                          label_index, L, len(ref_order_genes), num_keep, chunk_budget)
    markers_named = {pair: [ref_order_genes[i] for i in rows] for pair, rows in marker_rows.items()}

    # train_single: marker union sorted by test index.
    common_pos = {g: i for i, g in enumerate(common)}
    union = sorted({common_pos[g] for genes in markers_named.values() for g in genes})
    subset_genes = [common[i] for i in union]
    subset_pos = {g: i for i, g in enumerate(subset_genes)}
    markers_sub = {pair: np.array([subset_pos[g] for g in genes], dtype=np.int64)
                   for pair, genes in markers_named.items()}
    M = len(subset_genes)

    if groupby is not None:
        groups, unit_names = _clusters(q.obs[groupby])
    else:
        groups, unit_names = None, list(q.obs_names)
    n_units = len(unit_names)
    charge = 8 * M * (q.n_obs + 2 * n_units + 2 * len(ref_cells))
    if charge > max_dense_bytes:
        raise ValueError(f'max_dense_bytes exceeded before materialization: required {charge}')

    q_cols = pd.Index(q_genes).get_indexer(subset_genes)
    query_values = _block(_matrix(q, source), np.arange(q.n_obs), q_cols)
    if not np.isfinite(query_values).all():
        raise ValueError('query expression contains nonfinite values in marker genes')
    if groups is not None:
        query_values = core.aggregate_sums(query_values, groups, n_units)
    ref_values = _block(r_matrix, ref_cells, pd.Index(r_genes).get_indexer(subset_genes))

    counts = np.bincount(label_index, minlength=L)
    details = [core.quantile_details(int(n), quantile) for n in counts]
    order = np.argsort(label_index, kind='stable')
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    q_scaled = core.scaled_ranks_rows(query_values)
    r_scaled = core.scaled_ranks_rows(ref_values)
    scores = core.initial_scores(q_scaled, r_scaled, starts, order.astype(np.int64),
                                 np.array([d[0] for d in details], dtype=np.int64),
                                 np.array([d[1] for d in details], dtype=np.bool_),
                                 np.array([d[2] for d in details], dtype=np.float64))
    del q_scaled, r_scaled
    best = np.empty(n_units, dtype=np.int64)
    delta = np.empty(n_units, dtype=np.float64)
    if fine_tune:
        label_cells = [order[starts[l]:starts[l + 1]].astype(np.int64) for l in range(L)]
        tuner = core.FineTuner(ref_values, label_cells, markers_sub, details, tune_threshold,
                               max(1, max_dense_bytes // 4))
        for u in range(n_units):
            best[u], delta[u] = tuner.run(query_values[u], scores[u])
    else:
        for u in range(n_units):
            best[u], delta[u] = core.find_best_and_delta(scores[u])
    pruned = core.prune_scores(scores, best, delta) if prune else None

    names = np.array(ulabels, dtype=object)
    table = pd.DataFrame(index=pd.Index(unit_names, dtype=object))
    table['labels'] = pd.Categorical(names[best], categories=ulabels)
    if prune:
        table['pruned_labels'] = pd.Categorical(np.where(pruned, None, names[best]), categories=ulabels)
    table['delta_next'] = delta
    for j, lab in enumerate(ulabels):
        table[f'scores.{lab}'] = scores[:, j]
    if return_type == 'predictions':
        return table

    n_pairs = np.array([[len(markers_named[(i, j)]) for j in range(L)] for i in range(L)], dtype=np.int64)
    marker_frame = pd.DataFrame({
        'label': [ulabels[i] for (i, j), g in markers_named.items() for _ in g],
        'versus': [ulabels[j] for (i, j), g in markers_named.items() for _ in g],
        'rank': np.array([k + 1 for g in markers_named.values() for k in range(len(g))], dtype=np.int64),
        'gene': [x for g in markers_named.values() for x in g]})
    marker_frame = marker_frame.sort_values(['label', 'versus', 'rank'], kind='stable').reset_index(drop=True)
    stored = len(marker_frame) <= _MAX_MARKER_ROWS
    config = dict(config_version='1.0', method=_METHOD if de_method == 'classic' else _METHOD_WILCOX, singler_version=SINGLER_VERSION,
                  source=source, reference_source=reference_source, label_column=label_column,
                  mode='cluster' if groupby is not None else 'cell', de_method=de_method,
                  de_n='default' if de_n is None else int(de_n), de_n_used=int(num_keep),
                  quantile=quantile, fine_tune=fine_tune, tune_thresh=tune_threshold, prune=prune,
                  aggr_ref=False, label_order=list(ulabels), label_sizes=[int(x) for x in counts],
                  n_reference_cells=int(len(ref_cells)),
                  n_reference_cells_missing_label=int(r.n_obs - len(ref_cells)),
                  n_test_genes=int(len(test_genes)), n_reference_genes_missing=int(nan_gene.sum()),
                  n_common_genes=int(len(common)), marker_genes=list(subset_genes),
                  n_markers=n_pairs, markers_stored=bool(stored), key_added=key)
    if groupby is not None:
        config['groupby'] = groupby
        config['group_order'] = list(unit_names)
    if stored:
        config['markers'] = marker_frame
    candidate = _copy_uns(root)
    candidate.setdefault(_registry.ANNOTATION, {})['run_singler'] = {**_copy_uns(records), key: config}

    if groups is not None:
        cell_rows = groups
    else:
        cell_rows = np.arange(q.n_obs)
    target = _target(q, not inplace)
    uns = dict(target.uns) if inplace else _copy_uns(q.uns)
    obs = target.obs.drop(columns=[c for c in owned_obs if c in target.obs])
    obs[f'{key}_labels'] = pd.Categorical(names[best[cell_rows]], categories=ulabels)
    if prune:
        obs[f'{key}_pruned_labels'] = pd.Categorical(np.where(pruned[cell_rows], None, names[best[cell_rows]]),
                                                     categories=ulabels)
    obs[f'{key}_delta_next'] = delta[cell_rows]
    obs.index = target.obs_names
    target.obs = obs
    target.obsm[f'{key}_scores'] = pd.DataFrame(scores[cell_rows], index=target.obs_names.copy(),
                                                columns=pd.Index(ulabels, dtype=object))
    target.uns = uns
    _registry.update_root(target, candidate)
    result = data if inplace else (sctidy_object(target) if wrapped else target)
    return result if return_type == 'query' else {'query': result, 'predictions': table}
