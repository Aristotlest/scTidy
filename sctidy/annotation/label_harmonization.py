"""Harmonize author labels across datasets with asymmetric MetaNeighbor and clustering.

``harmonize_author_labels`` filters ``(dataset, author_label)`` pairs by cell count and optional
parent purity, scores cross-dataset label pairs with asymmetric MetaNeighbor (test groups as rows,
train groups as columns, minimum of the two available directions) inside each parent group, and
merges consistent labels into unified states (``state_1``, ``state_2``, ...) with a deterministic
complete-linkage greedy clustering. It returns proposals only; the input is never modified and no
files are written.
"""
from collections import Counter

import anndata as ad
import numpy as np
import pandas as pd

from sctidy._utils.typing import Data
from sctidy.annotation.metaneighbor import run_metaneighbor
from sctidy.core._boundary import sctidy_io
from sctidy.core._sources import COUNTS, resolve_source
from sctidy.core._threads import single_threaded

__all__ = ['harmonize_author_labels']

_MISSING = {'', 'nan', 'None'}
_MAPPING_COLUMNS = ['dataset', 'author_label', 'n_cells', 'parent', 'parent_fraction',
                    'status', 'unified_label']
_MATCH_COLUMNS = ['parent', 'dataset_a', 'label_a', 'dataset_b', 'label_b', 'auroc_a_to_b',
                  'auroc_b_to_a', 'score', 'n_directions', 'same_cluster']
_CLUSTER_COLUMNS = ['unified_label', 'n_datasets', 'n_labels', 'n_cells', 'datasets', 'labels']


def _text(value):
    """Stripped string, or ``None`` when missing/blank/literal ``nan``/``None``."""
    if pd.isna(value):
        return None
    text = str(value).strip()
    return None if text in _MISSING else text


def _texts(series):
    """``obs`` column parsed with :func:`_text`."""
    return [_text(value) for value in series]


def _column(data, column, name):
    if not isinstance(column, str) or not column.strip():
        raise ValueError(f'{name} must be a non-empty column name')
    if column not in data.obs:
        raise ValueError(f'{name} {column!r} is not an obs column')
    return column


def _int(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) \
            or value < minimum:
        raise ValueError(f'{name} must be a non-bool integer >= {minimum}')
    return int(value)


def _unit(value, name, low_inclusive):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f'{name} must be a finite number')
    value = float(value)
    low_ok = value >= 0 if low_inclusive else value > 0
    if not np.isfinite(value) or not low_ok or value > 1:
        bound = '[0, 1]' if low_inclusive else '(0, 1]'
        raise ValueError(f'{name} must be a finite number in {bound}')
    return value


def _cluster_by_complete_linkage(labels, scores, min_auroc):
    """Deterministic greedy complete-linkage clustering of cross-dataset labels.

    ``labels`` is a sorted list of ``(dataset, label)`` tuples, ``scores`` maps canonical tuple
    pairs ``(a, b)`` with ``a < b`` to float scores (NaN allowed), and ``min_auroc`` is the
    threshold. Candidate pairs are pairs with a finite score >= ``min_auroc``, processed in
    ``(-score, a, b)`` order; two clusters merge only when they share no dataset and every
    cross-cluster pair has a finite score >= ``min_auroc``. Returns clusters as sorted label lists,
    ordered by their minimum label tuple.
    """
    labels = [tuple(label) for label in labels]
    threshold = float(min_auroc)
    ordered = sorted(labels)
    owner = {label: position for position, label in enumerate(ordered)}
    clusters = {position: [label] for position, label in enumerate(ordered)}
    candidates = []
    for key, value in scores.items():
        first, second = tuple(key[0]), tuple(key[1])
        if first > second:
            first, second = second, first
        if first == second or first not in owner or second not in owner:
            continue
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(score) and score >= threshold:
            candidates.append((-score, first, second))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    for _, first, second in candidates:
        left_id, right_id = owner[first], owner[second]
        if left_id == right_id:
            continue
        left, right = clusters[left_id], clusters[right_id]
        if {label[0] for label in left} & {label[0] for label in right}:
            continue
        allowed = True
        for a in left:
            for b in right:
                key = (a, b) if a < b else (b, a)
                value = scores.get(key)
                if value is None:
                    value = scores.get((key[1], key[0]))
                if value is None:
                    allowed = False
                    break
                try:
                    score = float(value)
                except (TypeError, ValueError):
                    allowed = False
                    break
                if not np.isfinite(score) or score < threshold:
                    allowed = False
                    break
            if not allowed:
                break
        if not allowed:
            continue
        merged = sorted(left + right)
        clusters[left_id] = merged
        del clusters[right_id]
        for label in merged:
            owner[label] = left_id
    return sorted((sorted(members) for members in clusters.values()), key=lambda c: c[0])


@sctidy_io
@single_threaded
def harmonize_author_labels(data: Data, *, dataset_column='dataset', label_column='author_label',
                            parent_column=None, source=None, min_cells=20,
                            max_cells_per_label=500, random_seed=0, features=None,
                            min_auroc=0.8, min_purity=0.8, max_dense_bytes=4294967296):
    """Propose unified cross-dataset level-3 states for author labels.

    Each ``(dataset, author_label)`` pair is kept when it has at least ``min_cells`` cells and,
    when ``parent_column`` is given, when its dominant parent covers at least ``min_purity`` of
    its parent-labelled cells. Eligible labels are compared only within the same dominant parent
    with asymmetric MetaNeighbor (``symmetric_output=False``, ``one_vs_best=False``); cross-dataset
    label pairs are scored by the minimum of the two available directions. A dataset with a single
    eligible label has no within-study contrast, so its MetaNeighbor row and train column are
    masked to NaN and its labels stay ``'single_dataset'``. Labels consistent across datasets at
    ``min_auroc`` are merged by deterministic complete-linkage greedy clustering into
    ``state_1``, ``state_2``, ...; the result proposes labels only and never modifies ``data`` or
    writes files. Missing labels (NaN, blank, literal ``'nan'`` or ``'None'``) are ignored.

    Parameters
    ----------
    data : required
        AnnData or sctidy_object; not modified.
    dataset_column : default 'dataset'
        Obs column of dataset labels (non-empty strings without ``'|'``; missing values raise).
    label_column : default 'author_label'
        Obs column of author labels; missing, blank or literal ``'nan'``/``'None'`` cells are
        ignored.
    parent_column : default None
        Optional obs column of parent (lineage) labels; labels are compared only within one
        dominant parent and labels with dominant parent fraction below ``min_purity`` are excluded.
    source : default None
        Expression source (``'X'``, ``'raw'`` or ``'layer:<key>'``); ``None`` resolves the
        registered raw-counts source.
    min_cells : default 20
        Non-bool integer >= 1; pairs with fewer cells get status ``'insufficient_cells'``.
    max_cells_per_label : default 500
        Non-bool integer >= 1; cells kept per pair before MetaNeighbor (subsampled with
        ``random_seed``).
    random_seed : default 0
        Non-bool integer >= 0; seed of the cell-subsampling generator.
    features : default None
        Passed unchanged to ``run_metaneighbor``: ``None``, a boolean ``var`` column name or a list
        of feature IDs.
    min_auroc : default 0.8
        Finite real in [0, 1]; pairwise score threshold for clustering.
    min_purity : default 0.8
        Finite real in (0, 1]; dominant-parent fraction threshold.
    max_dense_bytes : default 4294967296
        Positive non-bool integer; dense memory bound passed to ``run_metaneighbor``.

    Returns
    -------
    ``dict`` with keys in order ``mapping``, ``clusters``, ``matches``, ``auroc``, ``state_map``
    and ``parameters``. ``mapping`` has one row per ``(dataset, author_label)`` with its status
    (``'matched'``, ``'single_dataset'``, ``'insufficient_cells'``, ``'mixed_parent'`` or
    ``'missing_parent'``) and ``unified_label``; ``clusters`` lists multi-dataset states;
    ``matches`` holds cross-dataset pair AUROCs and scores; ``auroc`` is the merged asymmetric
    matrix (rows test groups, columns train groups, label ``'dataset|label'``); ``state_map`` is
    ``{(dataset, label): state}`` for matched labels, ready for ``build_state_reference``;
    ``parameters`` records the resolved settings. No files written.

    Examples
    --------
    >>> from sctidy.annotation.label_harmonization import harmonize_author_labels
    >>> out = harmonize_author_labels(adata, dataset_column='dataset', label_column='author_label')
    """
    if not isinstance(data, ad.AnnData):
        raise TypeError('data must be AnnData or sctidy_object')
    if data.isbacked:
        raise ValueError('backed AnnData is unsupported; explicitly call to_memory() first')
    if not data.var_names.is_unique:
        raise ValueError('data.var_names must be unique')
    _column(data, dataset_column, 'dataset_column')
    _column(data, label_column, 'label_column')
    if parent_column is not None:
        _column(data, parent_column, 'parent_column')
    columns = [dataset_column, label_column] + ([parent_column] if parent_column is not None else [])
    if len(set(columns)) != len(columns):
        raise ValueError('dataset_column, label_column and parent_column must be distinct')
    min_cells = _int(min_cells, 'min_cells', 1)
    max_cells_per_label = _int(max_cells_per_label, 'max_cells_per_label', 1)
    random_seed = _int(random_seed, 'random_seed', 0)
    min_auroc = _unit(min_auroc, 'min_auroc', True)
    min_purity = _unit(min_purity, 'min_purity', False)
    max_dense_bytes = _int(max_dense_bytes, 'max_dense_bytes', 1)
    resolved_source = resolve_source(data, source, COUNTS)
    rng = np.random.default_rng(random_seed)
    values = _texts(data.obs[dataset_column])
    if any(value is None for value in values):
        raise ValueError(f'dataset column {dataset_column!r} contains missing labels')
    if any('|' in value for value in values):
        raise ValueError(f'dataset column {dataset_column!r} must not contain "|"')
    datasets = values
    labels_obs = _texts(data.obs[label_column])
    parents_obs = _texts(data.obs[parent_column]) if parent_column is not None else None
    n_cells_missing_label = int(sum(value is None for value in labels_obs))
    keep = np.array([label is not None for label in labels_obs], dtype=bool)
    if not keep.any():
        raise ValueError('no cells with a non-missing label')
    pair_cells = {}
    for i in np.flatnonzero(keep):
        key = (datasets[i], labels_obs[i])
        pair_cells.setdefault(key, []).append(int(i))
    pair_index = {key: np.array(idx, dtype=int) for key, idx in pair_cells.items()}
    pairs = sorted(pair_index)
    rows = []
    eligible = []
    for dataset, label in pairs:
        idx = pair_index[(dataset, label)]
        parent, fraction = None, np.nan
        if parents_obs is not None:
            counts = Counter(parents_obs[i] for i in idx if parents_obs[i] is not None)
            if counts:
                top = max(counts.values())
                parent = min(name for name, count in counts.items() if count == top)
                fraction = float(top) / float(sum(counts.values()))
        if len(idx) < min_cells:
            status = 'insufficient_cells'
        elif parents_obs is not None and parent is None:
            status = 'missing_parent'
        elif parents_obs is not None and fraction < min_purity:
            status = 'mixed_parent'
        else:
            status = None
            eligible.append((dataset, label))
        rows.append({'dataset': dataset, 'author_label': label, 'n_cells': int(len(idx)),
                     'parent': parent, 'parent_fraction': float(fraction), 'status': status,
                     'unified_label': np.nan})
    if not eligible:
        raise ValueError('no eligible labels after filtering')
    sampled = {}
    for key in eligible:
        idx = pair_index[key]
        if len(idx) > max_cells_per_label:
            idx = np.sort(rng.choice(idx, size=max_cells_per_label, replace=False))
        sampled[key] = np.asarray(idx, dtype=int)
    if parents_obs is None:
        groups = {None: list(eligible)}
    else:
        groups = {}
        for dataset, label in eligible:
            parent = next(r['parent'] for r in rows
                          if r['dataset'] == dataset and r['author_label'] == label)
            groups.setdefault(parent, []).append((dataset, label))
    group_keys = sorted(groups, key=lambda key: '' if key is None else key)
    order = [(key, pair) for key in group_keys for pair in sorted(groups[key])]
    names_all = [f'{dataset}|{label}' for _, (dataset, label) in order]
    auroc = pd.DataFrame(np.nan, index=names_all, columns=names_all, dtype=np.float64)
    matches = []
    scores_by_group = {}
    selected_features = {}
    n_cells_used = 0
    n_labels_compared = 0
    status_of = {(r['dataset'], r['author_label']): r for r in rows}
    for key in group_keys:
        labels = sorted(groups[key])
        group_name = 'all' if key is None else key
        n_datasets = len({dataset for dataset, _ in labels})
        if n_datasets < 2:
            for dataset, label in labels:
                status_of[(dataset, label)]['status'] = 'single_dataset'
            scores_by_group[key] = {}
            selected_features[group_name] = []
            continue
        chunks = [sampled[pair] for pair in labels]
        sub = data[np.concatenate(chunks)].copy()
        studies, names_obs = [], []
        for pair in labels:
            n = len(sampled[pair])
            studies.extend([pair[0]] * n)
            names_obs.extend([pair[1]] * n)
        sub.obs['_harmonize_study'] = np.asarray(studies, dtype=object)
        sub.obs['_harmonize_label'] = np.asarray(names_obs, dtype=object)
        result = run_metaneighbor(sub, study_column='_harmonize_study',
                                  label_column='_harmonize_label', source=resolved_source,
                                  features=features, symmetric_output=False, one_vs_best=False,
                                  max_dense_bytes=max_dense_bytes)
        names = [f'{dataset}|{label}' for dataset, label in labels]
        matrix = result['auroc'].astype(float).reindex(index=names, columns=names)
        # A study with a single label has no within-study contrast: its test row is NaN and its
        # train column is a constant 0.5 (votes equal the node degree), which is not a similarity
        # score, so the degenerate column is masked to NaN.
        per_study = Counter(dataset for dataset, _ in labels)
        for dataset, label in labels:
            if per_study[dataset] == 1:
                matrix[f'{dataset}|{label}'] = np.nan
        auroc.loc[names, names] = matrix.to_numpy(dtype=np.float64)
        selected_features[group_name] = list(result['features'])
        n_labels_compared += len(labels)
        n_cells_used += int(sum(len(sampled[pair]) for pair in labels))
        scores = {}
        for i, first in enumerate(labels):
            for second in labels[i + 1:]:
                if first[0] == second[0]:
                    continue
                name_a, name_b = f'{first[0]}|{first[1]}', f'{second[0]}|{second[1]}'
                a_to_b = float(matrix.loc[name_a, name_b])
                b_to_a = float(matrix.loc[name_b, name_a])
                usable = [v for v in (a_to_b, b_to_a) if np.isfinite(v)]
                score = float(min(usable)) if usable else np.nan
                scores[(first, second)] = score
                matches.append({'parent': key, 'dataset_a': first[0], 'label_a': first[1],
                                'dataset_b': second[0], 'label_b': second[1],
                                'auroc_a_to_b': a_to_b, 'auroc_b_to_a': b_to_a, 'score': score,
                                'n_directions': int(len(usable)), 'same_cluster': False})
        scores_by_group[key] = scores
    candidates = []
    for key in group_keys:
        labels = sorted(groups[key])
        if key not in scores_by_group:
            continue
        clusters = _cluster_by_complete_linkage(labels, scores_by_group[key], min_auroc)
        for members in clusters:
            if len({dataset for dataset, _ in members}) >= 2:
                n_cells_cluster = int(sum(status_of[m]['n_cells'] for m in members))
                first_name = min(f'{d}|{l}' for d, l in members)
                candidates.append(((-len({d for d, _ in members}), -n_cells_cluster,
                                    first_name), members, n_cells_cluster))
            elif len(members) == 1:
                status_of[members[0]]['status'] = 'single_dataset'
    candidates.sort(key=lambda item: item[0])
    cluster_rows = []
    for position, (_, members, n_cells_cluster) in enumerate(candidates, start=1):
        state = f'state_{position}'
        for dataset, label in members:
            status_of[(dataset, label)]['status'] = 'matched'
            status_of[(dataset, label)]['unified_label'] = state
        unique_datasets = sorted({dataset for dataset, _ in members})
        ordered_members = sorted(members)
        cluster_rows.append({'unified_label': state, 'n_datasets': int(len(unique_datasets)),
                             'n_labels': int(len(members)), 'n_cells': n_cells_cluster,
                             'datasets': ';'.join(unique_datasets),
                             'labels': ';'.join(f'{d}|{l}' for d, l in ordered_members)})
    unified = {key: row['unified_label'] for key, row in status_of.items()}
    for row in matches:
        first = (row['dataset_a'], row['label_a'])
        second = (row['dataset_b'], row['label_b'])
        ua, ub = unified.get(first), unified.get(second)
        row['same_cluster'] = bool(not pd.isna(ua) and not pd.isna(ub) and ua == ub)
    matches.sort(key=lambda r: ('' if r['parent'] is None else str(r['parent']),
                                r['dataset_a'], r['label_a'], r['dataset_b'], r['label_b']))
    matches_frame = pd.DataFrame(matches, columns=_MATCH_COLUMNS)
    for column, dtype in (('parent', object), ('dataset_a', object), ('label_a', object),
                          ('dataset_b', object), ('label_b', object),
                          ('auroc_a_to_b', np.float64), ('auroc_b_to_a', np.float64),
                          ('score', np.float64), ('n_directions', np.int64),
                          ('same_cluster', bool)):
        matches_frame[column] = matches_frame[column].astype(dtype)
    mapping = pd.DataFrame(rows, columns=_MAPPING_COLUMNS)
    mapping['dataset'] = mapping['dataset'].astype(object)
    mapping['author_label'] = mapping['author_label'].astype(object)
    mapping['n_cells'] = mapping['n_cells'].astype(np.int64)
    mapping['parent'] = mapping['parent'].astype(object)
    mapping['parent_fraction'] = mapping['parent_fraction'].astype(np.float64)
    mapping['status'] = mapping['status'].astype(object)
    mapping['unified_label'] = mapping['unified_label'].astype(object)
    clusters_frame = pd.DataFrame(cluster_rows, columns=_CLUSTER_COLUMNS)
    for column in ('unified_label', 'datasets', 'labels'):
        clusters_frame[column] = clusters_frame[column].astype(object)
    for column in ('n_datasets', 'n_labels', 'n_cells'):
        clusters_frame[column] = clusters_frame[column].astype(np.int64)
    auroc.index = pd.Index(names_all, name='test_group', dtype=object)
    auroc.columns = pd.Index(names_all, name='train_group', dtype=object)
    state_map = {}
    for row in rows:
        if row['status'] == 'matched':
            state_map[(row['dataset'], row['author_label'])] = row['unified_label']
    parameters = {
        'dataset_column': dataset_column, 'label_column': label_column,
        'parent_column': parent_column, 'source': resolved_source, 'min_cells': min_cells,
        'max_cells_per_label': max_cells_per_label, 'random_seed': random_seed,
        'features': features, 'min_auroc': min_auroc, 'min_purity': min_purity,
        'max_dense_bytes': max_dense_bytes, 'n_cells_total': int(data.n_obs),
        'n_cells_missing_label': n_cells_missing_label, 'n_cells_used': int(n_cells_used),
        'n_labels': int(len(rows)), 'n_labels_compared': int(n_labels_compared),
        'n_pairs': int(len(matches_frame)), 'n_clusters': int(len(clusters_frame)),
        'selected_features': selected_features,
    }
    return {'mapping': mapping, 'clusters': clusters_frame, 'matches': matches_frame,
            'auroc': auroc, 'state_map': state_map, 'parameters': parameters}
