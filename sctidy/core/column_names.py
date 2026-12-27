"""Canonical column names for imported metadata (``rename_columns=True`` on read).

``standardize_column_names`` returns a renamed copy of an AnnData,
sctidy_object or DataFrame. The readers in ``object_io`` apply the same rules
by default; ``rename_columns=False`` applies only the syntactic rule: every
``'.'`` in an obs/var column name becomes ``'_'`` (``percent.mt`` ->
``percent_mt``; no fixed QC names and none of rules 2-5 or the QC pair merge),
with the same collision error, warning and uns record. Analysis functions do
not accept the old names as aliases.

Rules (obs and var columns; DataFrame columns are treated like obs):

1. ``'.'`` becomes ``'_'``, with fixed QC names ``percent.mt`` -> ``pct_mt``,
   ``percent.rb``/``percent.ribo`` -> ``pct_rb`` and ``percent.hb`` -> ``pct_hb``.
2. Seurat ``{graph}_snn_res.{r}`` -> ``seurat_{algorithm}_res_{r}``. Columns
   written by the ``FindClusters`` call in the imported command log
   (``uns['sctidy']['import']['commands']``; its ``cluster.name``, else
   ``graph.name`` and ``resolution``) take that call's algorithm: 1
   ``louvain``, 2 ``louvain_mlr``, 3 ``slm``, 4 ``leiden`` (``leiden_igraph``
   with ``leiden_method='igraph'``), status ``logged``, with its
   ``random.seed``. Seurat logs only the last ``FindClusters`` call, so other
   columns, and all columns without a log, become ``seurat_louvain_res_{r}``
   (status ``inferred``: Seurat's default algorithm 1); when the log shows a
   non-default algorithm the warning flags them. Recorded ``graph_type``
   ``'snn'``, ``use_rep`` None (the import does not state the reduction).
   With several graphs the default assay's graph keeps the standard name and
   the others are prefixed by the graph name without ``_snn``; if the default
   assay is unknown all are prefixed. ``seurat_clusters`` is kept.
3. scanpy ``leiden``/``louvain`` obs columns -> ``scanpy_{algorithm}_res_{r}``
   using ``uns[key]['params']['resolution']``; ``uns[key]`` and
   ``uns[key + '_colors']`` move with the column (recorded ``graph_type``
   ``'{method}_connectivities'`` when the recorded neighbors dict is present,
   else ``'unknown'``; ``use_rep`` from its ``params['use_rep']``, else None).
4. scanpy cell QC (obs only): ``total_counts`` -> ``nCount_{assay}``,
   ``n_genes_by_counts`` -> ``nFeature_{assay}``, ``pct_counts_mt/ribo/hb`` ->
   ``pct_mt/rb/hb``, checked against counts (``layers['counts']`` or integer
   ``X``) when available; a mismatch keeps the name. Legacy ``n_counts`` /
   ``n_genes`` are renamed only when verified and the target is absent.
5. ``S_score``/``G2M_score``/``phase`` -> ``S_Score``/``G2M_Score``/``Phase``;
   ``doublet_score`` -> ``scrublet_score``; boolean ``predicted_doublet`` ->
   ``scrublet_class`` (``'singlet'``/``'doublet'``).

QC pairs (rules 1 and 4): ``percent.mt`` + ``pct_counts_mt`` (-> ``pct_mt``),
``percent.rb``/``percent.ribo`` + ``pct_counts_ribo`` (-> ``pct_rb``),
``percent.hb`` + ``pct_counts_hb`` (-> ``pct_hb``), an existing
``nCount_{assay}`` + ``total_counts`` and an existing ``nFeature_{assay}`` +
``n_genes_by_counts``. When both are present and the scanpy column would be
renamed to the target (it passed or could not run the counts check), values
that agree (``rtol=1e-5``, ``atol=1e-6``, NaN equal) are merged: the column
already under the target name, else the Seurat one, is kept under the target
and the scanpy column is dropped (status ``merged``; the kept column is
``verified`` when the counts check applies and passes). Differing values raise
ValueError with the maximum absolute difference.

Bulk objects use rule 1 only. A target name that already exists raises.
"""
import re
import warnings
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core._api_utils import cluster_column, qc_assay, data_type_of, record_cluster_columns
from sctidy.core._api_utils import neighbors_graph_type, graph_reduction
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._boundary import sctidy_io
from sctidy.core._artifacts import _rename_obs_records
from sctidy.core import _workflow
from sctidy.core import _registry
from sctidy._utils.typing import Data

__all__ = ['standardize_column_names', 'ColumnsRenamedWarning']


class ColumnsRenamedWarning(UserWarning):
    """Metadata columns were renamed on read (canonical names, or '.' -> '_' only with False).

    Examples
    --------
    >>> import warnings
    >>> from sctidy.core.column_names import ColumnsRenamedWarning
    >>> warnings.simplefilter('ignore', ColumnsRenamedWarning)
    """


_FIXED = {'percent.mt': 'pct_mt', 'percent.rb': 'pct_rb', 'percent.ribo': 'pct_rb',
          'percent.hb': 'pct_hb'}
_SEURAT_RES = re.compile(r'^(?P<base>.+)_snn_res\.(?P<r>[0-9]+(?:\.[0-9]*)?(?:[eE][-+]?[0-9]+)?)$')
_SCANPY_CLUSTERS = ('leiden', 'louvain')
_CELL_CYCLE = {'S_score': 'S_Score', 'G2M_score': 'G2M_Score', 'phase': 'Phase'}
_QC_PCT = {'pct_counts_mt': ('mt', 'pct_mt'), 'pct_counts_ribo': ('ribo', 'pct_rb'),
           'pct_counts_hb': ('hb', 'pct_hb')}
_SUMMARY = "'.' -> '_'; cluster columns -> {source}_{algorithm}_res_{r}"
_HINT = "Pass rename_columns=False when reading to apply only the '.' -> '_' rule."
_SUMMARY_SYNTACTIC = "'.' -> '_' only (rename_columns=False)"


class _Plan:
    """Per-axis rename plan: old -> (new, status), plus not-renamed notes."""

    def __init__(self):
        self.mapping, self.status, self.notes, self.attention = {}, {}, {}, False
        self.merged = {}   # dropped column -> (kept column, target, kept verified)
        self.remarks = {}  # old -> remark appended to its rename line

    def add(self, old, new, status):
        self.mapping[old], self.status[old] = new, status

    def keep(self, old, reason, attention=False):
        self.notes[old] = reason
        self.attention = self.attention or attention


def _counts(adata):
    """Counts matrix (cells x features) from layers['counts'] or an integer X, else None."""
    for matrix in ([adata.layers['counts']] if 'counts' in adata.layers else []) + [adata.X]:
        if matrix is None:
            continue
        values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
        if values.dtype.kind not in 'biuf':
            continue
        if values.size and not (np.isfinite(values).all() and (values >= 0).all()
                                and np.equal(values, np.floor(values)).all()):
            continue
        return sparse.csr_matrix(matrix)
    return None


def _same(column, expected):
    observed = pd.to_numeric(column, errors='coerce').to_numpy(dtype=float)
    return observed.shape == expected.shape and bool(
        np.allclose(observed, expected, rtol=1e-5, atol=1e-6, equal_nan=True))


def _flag(var, name):
    if name not in var:
        return None
    values = var[name]
    if values.dtype == bool:
        return values.to_numpy()
    if str(values.dtype) == 'boolean' and not values.isna().any():
        return values.to_numpy(dtype=bool)
    return None


def _dotted(name):
    return _FIXED.get(name, name.replace('.', '_'))


_SEURAT_ALGORITHMS = {1: 'louvain', 2: 'louvain_mlr', 3: 'slm', 4: 'leiden'}


def _values(value):
    value = value if isinstance(value, (list, tuple)) else [value]
    return [v for v in value if v is not None]


def _logged_findclusters(adata):
    """The FindClusters call of the imported Seurat command log, as naming facts, or None."""
    record = _registry.section(adata, _registry.IMPORT)
    params = _workflow.seurat_findclusters_params(record.get('commands')) if isinstance(record, Mapping) else None
    algorithm = None if params is None else _workflow.seurat_algorithm(params)
    if algorithm not in _SEURAT_ALGORITHMS:
        return None
    leiden_method = _workflow._first(params.get('leiden_method')) if algorithm == 4 else None
    token = 'leiden_igraph' if leiden_method == 'igraph' else _SEURAT_ALGORITHMS[algorithm]
    implementation = f'Seurat FindClusters algorithm {algorithm}'
    if algorithm == 4:
        implementation += (f", leiden_method '{leiden_method}'" if leiden_method else ', leiden_method not logged')
    seed = _workflow._first(params.get('random.seed'))
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        seed = 'unknown'
    if algorithm == 4 and isinstance(seed, int) and seed <= 0:
        seed = 1           # RunLeiden resets random.seed <= 0 to 1
    try:
        resolutions = [float(r) for r in _values(params.get('resolution'))]
    except (TypeError, ValueError):
        resolutions = []
    return dict(algorithm=algorithm, token=token, seed=seed,
                implementation=implementation + ' (imported; from the command log)',
                columns={str(c) for c in _values(params.get('cluster.name'))},
                graph=_workflow._first(params.get('graph.name')), resolutions=resolutions)


def _logged(log, column, base, resolution):
    if log is None:
        return False
    if log['columns']:
        return column in log['columns']
    return log['graph'] == f'{base}_snn' and any(np.isclose(resolution, r) for r in log['resolutions'])


def _seurat_clusters(columns, plan, default_assay, log=None):
    matches = {c: _SEURAT_RES.match(c) for c in columns if isinstance(c, str)}
    matches = {c: m for c, m in matches.items() if m is not None}
    bases = {m['base'] for m in matches.values()}
    records = {}
    for column, match in matches.items():
        base = match['base']
        resolution = float(match['r'])
        prefix = None if len(bases) == 1 or base == default_assay else base
        if _logged(log, column, base, resolution):
            algorithm, status = log['token'], 'logged'
            implementation, seed = log['implementation'], log['seed']
        else:
            algorithm, status = 'louvain', 'inferred'
            implementation, seed = 'Seurat FindClusters (imported; algorithm inferred)', 'unknown'
            if log is not None and log['algorithm'] != 1:
                plan.remarks[column] = (f"not in the command log, whose FindClusters used algorithm "
                                        f"{log['algorithm']}; Louvain is assumed")
                plan.attention = True
        new = cluster_column('seurat', algorithm, resolution, prefix=prefix)
        plan.add(column, new, status)
        records[new] = dict(source='seurat', algorithm=algorithm, implementation=implementation,
                            graph_key=base + '_snn', graph_type='snn', use_rep=None,
                            resolution=resolution,
                            random_seed=seed, status=status, imported_from=column)
        if prefix is not None:
            records[new]['prefix'] = prefix
    if 'seurat_clusters' in columns:
        plan.keep('seurat_clusters', "Seurat's copy of the last clustering run; kept as is")
    return records


def _scanpy_clusters(adata, plan):
    records, moves = {}, {}
    for key in _SCANPY_CLUSTERS:
        if key not in adata.obs:
            continue
        info = adata.uns.get(key)
        params = info.get('params') if isinstance(info, dict) else None
        resolution = params.get('resolution') if isinstance(params, dict) else None
        try:
            resolution = None if resolution is None else float(np.asarray(resolution).item())
        except (TypeError, ValueError):
            resolution = None
        if resolution is None or not np.isfinite(resolution):
            plan.keep(key, f"no uns[{key!r}]['params']['resolution']; name kept", attention=True)
            continue
        new = cluster_column('scanpy', key, resolution)
        plan.add(key, new, 'renamed')
        moves[key] = new
        seed = params.get('random_state', 'unknown')
        seed = seed.item() if isinstance(seed, np.generic) else seed
        graph_key = str(params.get('neighbors_key', 'unknown'))
        records[new] = dict(source='scanpy', algorithm=key, implementation='scanpy (imported)',
                            graph_key=graph_key, graph_type=neighbors_graph_type(adata, graph_key),
                            use_rep=graph_reduction(adata, graph_key),
                            resolution=resolution,
                            random_seed=seed if isinstance(seed, (int, float, str)) else 'unknown',
                            status='renamed', imported_from=key)
    return records, moves


def _qc(adata, plan, assay):
    obs = adata.obs
    targets = {'total_counts': f'nCount_{assay}', 'n_genes_by_counts': f'nFeature_{assay}'}
    present = [c for c in list(targets) + list(_QC_PCT) if c in obs]
    legacy = [c for c in ('n_counts', 'n_genes') if c in obs]
    if not present and not legacy:
        return {}
    counts = _counts(adata)
    totals = None if counts is None else np.asarray(counts.sum(axis=1)).ravel().astype(float)
    detected = None if counts is None else np.asarray((counts > 0).sum(axis=1)).ravel().astype(float)
    expected = {'total_counts': totals, 'n_genes_by_counts': detected,
                'n_counts': totals, 'n_genes': detected}
    references = {}
    for column in present:
        if column in targets:
            new, reference = targets[column], expected[column]
        else:
            flag, new = _QC_PCT[column]
            mask = _flag(adata.var, flag)
            reference = None
            if counts is not None and mask is not None:
                with np.errstate(divide='ignore', invalid='ignore'):
                    part = np.asarray(counts[:, np.flatnonzero(mask)].sum(axis=1)).ravel()
                    reference = 100.0 * part / totals
        references[column] = reference
        if reference is None:
            plan.add(column, new, 'unverified')
        elif _same(obs[column], reference):
            plan.add(column, new, 'verified')
        else:
            plan.keep(column, f'values differ from those recomputed from counts; not renamed to {new!r}',
                      attention=True)
    taken = set(obs.columns) | {plan.mapping[c] for c in plan.mapping}
    for column in legacy:
        new = targets['total_counts' if column == 'n_counts' else 'n_genes_by_counts']
        if new in taken:
            plan.keep(column, f'legacy name; {new!r} already present')
        elif expected[column] is None:
            plan.keep(column, f'legacy name; no counts to verify it as {new!r}')
        elif _same(obs[column], expected[column]):
            plan.add(column, new, 'verified')
            taken.add(new)
        else:
            plan.keep(column, f'legacy name; values differ from counts ({new!r} not assigned)')
    return references


def _numeric(column):
    return pd.to_numeric(column, errors='coerce').to_numpy(dtype=float)


def _qc_pairs(obs, plan, assay, references):
    """Merge a scanpy QC column into its Seurat/canonical twin when the values agree."""
    targets = {'total_counts': f'nCount_{assay}', 'n_genes_by_counts': f'nFeature_{assay}',
               **{column: target for column, (_, target) in _QC_PCT.items()}}
    for scanpy, target in targets.items():
        if plan.mapping.get(scanpy) != target:
            continue   # absent, or kept by the counts check: no pair collision
        twins = [c for c in obs.columns if c != scanpy and (
            (c == target and c not in plan.mapping)
            or (_FIXED.get(c) == target and plan.mapping.get(c) == target))]
        if len(twins) != 1:
            continue   # none, or several Seurat-side columns: rule 7 decides
        kept = twins[0]
        a, b = _numeric(obs[scanpy]), _numeric(obs[kept])
        if not _same(obs[scanpy], b):
            both = np.isfinite(a) & np.isfinite(b)
            diff = float(np.max(np.abs(a[both] - b[both]))) if both.any() else float('nan')
            one_missing = int((np.isnan(a) != np.isnan(b)).sum())
            extra = f'; {one_missing} cells missing in only one column' if one_missing else ''
            raise ValueError(
                f'obs columns {scanpy!r} and {kept!r} both map to {target!r} but their values differ '
                f'(max absolute difference {diff:.6g}{extra}). Likely causes: one was computed on '
                'normalized/log X, genes were filtered between the two computations, or the gene '
                'sets differ. Drop or rename one column first, or read with rename_columns=False.')
        reference = references.get(scanpy)
        verified = reference is not None and _same(obs[kept], reference)
        plan.status[scanpy] = 'merged'
        plan.merged[scanpy] = (kept, target, verified)
        if kept in plan.mapping:
            if verified:
                plan.status[kept] = 'verified'
        else:
            plan.keep(kept, f'kept as the merge target of {scanpy!r}'
                      + ('; verified against counts' if verified else ''))


def _obs_like(frame, plan):
    for old, new in _CELL_CYCLE.items():
        if old in frame:
            plan.add(old, new, 'renamed')
    if 'doublet_score' in frame:
        plan.add('doublet_score', 'scrublet_score', 'renamed')
    if 'predicted_doublet' in frame:
        values = frame['predicted_doublet']
        if values.dtype == bool or str(values.dtype) == 'boolean':
            plan.add('predicted_doublet', 'scrublet_class', 'renamed')
        else:
            plan.keep('predicted_doublet', 'not boolean; scrublet_class values cannot be derived')


def _dots(columns, plan, semantic=True):
    for column in columns:
        if isinstance(column, str) and column not in plan.mapping and '.' in column:
            plan.add(column, _dotted(column) if semantic else column.replace('.', '_'), 'renamed')


def _check(columns, plan, axis, semantic=True):
    """Rule 7: a target that already exists (or is claimed twice) raises.

    The rename_columns=False remedy is offered only when that mode would avoid
    the collision (a semantic rename is involved).
    """
    def hint(*olds):
        semantic_rename = any(plan.mapping[o] != o.replace('.', '_') for o in olds)
        return ', or read with rename_columns=False' if semantic and semantic_rename else ''

    renamed = set(plan.mapping)
    owners = {}
    for old, new in plan.mapping.items():
        if old in plan.merged:
            continue
        if new in owners:
            raise ValueError(f'{axis} columns {owners[new]!r} and {old!r} would both be renamed to '
                             f'{new!r}; rename one first{hint(owners[new], old)}')
        owners[new] = old
        if new in columns and new not in renamed:
            raise ValueError(f'{axis} column {old!r} would be renamed to {new!r}, which already exists; '
                             f'drop or rename one of them first{hint(old)}')


def _apply_frame(frame, plan):
    if not plan.mapping:
        return frame
    out = frame.drop(columns=list(plan.merged)) if plan.merged else frame
    out = out.rename(columns={o: n for o, n in plan.mapping.items() if o not in plan.merged})
    if plan.mapping.get('predicted_doublet') == 'scrublet_class':
        values = frame['predicted_doublet']
        calls = np.where(values.fillna(False).to_numpy(dtype=bool), 'doublet', 'singlet').astype(object)
        calls[values.isna().to_numpy()] = np.nan
        out['scrublet_class'] = pd.Categorical(calls, categories=['singlet', 'doublet'])
    return out


def _plan_dataframe(frame):
    plan = _Plan()
    _seurat_clusters(list(frame.columns), plan, None)
    _obs_like(frame, plan)
    _dots(frame.columns, plan)
    _check(set(frame.columns), plan, 'DataFrame')
    return plan


def _default_assay(adata, default_assay):
    if default_assay is not None:
        return default_assay
    record = _registry.section(adata, _registry.IMPORT)
    value = record.get('default_assay') if isinstance(record, Mapping) else None
    return value if isinstance(value, str) and value else None


def _standardize_adata(adata, default_assay=None, semantic=True):
    """Rename a (new, caller-owned) AnnData in place; return the report or None.

    ``semantic=False`` (``rename_columns=False``) applies only ``'.'`` -> ``'_'``.
    """
    bulk = data_type_of(adata) == 'bulk'
    plans = {'obs': _Plan(), 'var': _Plan()}
    records, moves, references = {}, {}, None
    if semantic and not bulk:
        records.update(_seurat_clusters(list(adata.obs.columns), plans['obs'],
                                        _default_assay(adata, default_assay), _logged_findclusters(adata)))
        scanpy_records, moves = _scanpy_clusters(adata, plans['obs'])
        records.update(scanpy_records)
        references = _qc(adata, plans['obs'], qc_assay(adata))
        _obs_like(adata.obs, plans['obs'])
    for axis in ('obs', 'var'):
        _dots(getattr(adata, axis).columns, plans[axis], semantic)
        if axis == 'obs' and references is not None:
            _qc_pairs(adata.obs, plans['obs'], qc_assay(adata), references)
        _check(set(getattr(adata, axis).columns), plans[axis], axis, semantic)
    for old, new in moves.items():
        for source, target in ((old, new), (f'{old}_colors', f'{new}_colors')):
            if source in adata.uns and target in adata.uns:
                raise ValueError(f'uns[{source!r}] would move to uns[{target!r}], which already exists; '
                                 'read with rename_columns=False')
    changed = any(p.mapping for p in plans.values())
    attention = any(p.attention for p in plans.values())
    if not changed and not attention:
        return None
    if changed:
        adata.obs = _apply_frame(adata.obs, plans['obs'])
        adata.var = _apply_frame(adata.var, plans['var'])
        for old, new in moves.items():
            adata.uns[new] = adata.uns.pop(old)
            if f'{old}_colors' in adata.uns:
                adata.uns[f'{new}_colors'] = adata.uns.pop(f'{old}_colors')
        record = dict(_registry.section(adata, _registry.IMPORT))
        previous = record.get('renamed_columns') if isinstance(record.get('renamed_columns'), dict) else {}
        merged = {'obs': dict(previous.get('obs', {}) or {}), 'var': dict(previous.get('var', {}) or {}),
                  'status': {a: dict((previous.get('status', {}) or {}).get(a, {}) or {}) for a in ('obs', 'var')},
                  'not_renamed': {a: dict((previous.get('not_renamed', {}) or {}).get(a, {}) or {})
                                  for a in ('obs', 'var')}}
        for axis, plan in plans.items():
            merged[axis].update(plan.mapping)
            merged['status'][axis].update(plan.status)
            merged['not_renamed'][axis].update(plan.notes)
        record['renamed_columns'] = merged
        updates = {_registry.IMPORT: record}
        if records:
            updated = record_cluster_columns(_registry.root(adata), records)
            updates[_registry.CLUSTER_COLUMNS] = updated[_registry.CLUSTER_COLUMNS]
        _registry.update_root(adata, updates)
        _rename_obs_records(adata, plans['obs'].mapping)
    return plans


def _lines(plans, label=None):
    lines = []
    head = '' if label is None else f'[{label}] '
    for axis, plan in plans.items():
        for old, new in plan.mapping.items():
            if old in plan.merged:
                kept, target, verified = plan.merged[old]
                lines.append(f'  {head}{axis}: {old!r} and {kept!r} were both present and their values '
                             f'agree; merged into {target!r} (kept {kept!r}, dropped {old!r}'
                             + ('; verified against counts)' if verified else ')'))
            else:
                remark = f'; {plan.remarks[old]}' if old in plan.remarks else ''
                lines.append(f'  {head}{axis}: {old!r} -> {new!r} ({plan.status[old]}{remark})')
        for old, reason in plan.notes.items():
            lines.append(f'  {head}{axis}: {old!r} not renamed ({reason})')
    return lines


def _warn(reports, semantic=True):
    """Emit one ColumnsRenamedWarning for ``{label: plans}`` (label None for one object)."""
    reports = {k: v for k, v in reports.items() if v is not None}
    if not reports:
        return
    lines = []
    for label, plans in reports.items():
        lines += _lines(plans, label)
    head = f'Columns renamed to scTidy names: {_SUMMARY}' if semantic \
        else f'Columns renamed: {_SUMMARY_SYNTACTIC}'
    message = '\n'.join([head, *lines] + ([_HINT] if semantic else []))
    warnings.warn(message, ColumnsRenamedWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)


@sctidy_io(wrap='input')
def standardize_column_names(data: Data, *, default_assay=None) -> Data:
    """Return a copy of ``data`` with metadata columns renamed to scTidy names.

    ``data`` is an AnnData, sctidy_object or pandas DataFrame; the input is not
    modified. The rules are those applied by ``read_sc_object(...,
    rename_columns=True)`` (see the module docstring); for example
    ``percent.mt`` -> ``pct_mt``, ``RNA_snn_res.0.5`` -> ``seurat_louvain_res_0_5`` (or the
    algorithm of the logged ``FindClusters``, e.g. ``seurat_leiden_igraph_res_0_5``),
    ``leiden`` -> ``scanpy_leiden_res_{r}`` and ``total_counts`` ->
    ``nCount_RNA``. ``default_assay`` names the Seurat default assay when
    several ``{assay}_snn_res.*`` graphs are present (otherwise taken from
    ``uns['sctidy']['import']['default_assay']``; unknown means every graph
    keeps its prefix). The mapping and per-column status (renamed, verified,
    unverified, logged, inferred, merged) are recorded in
    ``uns['sctidy']['import']['renamed_columns']`` or, for a DataFrame, in
    ``attrs['renamed_columns']``. One :class:`ColumnsRenamedWarning` lists the
    changes; no warning is issued when nothing changes. A rename whose target
    already exists raises ValueError naming both columns, except the QC pairs
    of the module docstring, which merge when their values agree and raise
    with the maximum absolute difference otherwise.

    Parameters
    ----------
    data : required
        ``AnnData``, ``sctidy_object`` or ``pandas.DataFrame`` (DataFrame columns are treated like
        obs).
    default_assay : default None
        Non-empty Seurat default assay name used when several ``{assay}_snn_res.*`` graphs are
        present (its graph keeps the standard name, others are prefixed); ``None`` uses
        ``uns['sctidy']['import']['default_assay']``, and if unknown every graph keeps its prefix.
        Ignored for DataFrame input.

    Returns
    -------
    renamed copy of the same type. The mapping and per-column status (``renamed``, ``verified``,
    ``unverified``, ``logged``, ``inferred``, ``merged``) are recorded in
    ``uns['sctidy']['import']['renamed_columns']``, or in ``attrs['renamed_columns']`` for a
    DataFrame.

    Examples
    --------
    >>> from sctidy.core.column_names import standardize_column_names
    >>> adata = standardize_column_names(adata, default_assay='RNA')
    """
    from sctidy.core.tidy_object import sctidy_object
    import anndata as ad
    if default_assay is not None and (not isinstance(default_assay, str) or not default_assay):
        raise TypeError('default_assay must be a nonempty string or None')
    if isinstance(data, pd.DataFrame):
        plan = _plan_dataframe(data)
        out = _apply_frame(data.copy(), plan)
        if plan.mapping or plan.attention:
            out.attrs = dict(data.attrs)
            out.attrs['renamed_columns'] = {'columns': dict(plan.mapping), 'status': dict(plan.status),
                                            'not_renamed': dict(plan.notes)}
            _warn({None: {'columns': plan}})
        return out
    wrapped = isinstance(data, sctidy_object)
    adata = data.adata if wrapped else data
    if not isinstance(adata, ad.AnnData):
        raise TypeError('data must be an AnnData, sctidy_object or pandas DataFrame')
    from sctidy.core.single_cell import _shared_copy
    out = _shared_copy(adata)           # renames obs/var/uns only; matrices shared read-only
    _warn({None: _standardize_adata(out, default_assay)})
    return sctidy_object(out) if wrapped else out


def _rename_read(result, rename_columns, label=None):
    """Reader hook: rename a freshly read object in place and warn once."""
    if not isinstance(rename_columns, (bool, np.bool_)):
        raise TypeError('rename_columns must be True or False')
    semantic = bool(rename_columns)
    adata = getattr(result, 'adata', result)
    _warn({label: _standardize_adata(adata, semantic=semantic)}, semantic)
    return result


def _rename_reads(results, rename_columns):
    """Reader hook for ``{key: object}`` collections: one warning for the whole read."""
    if not isinstance(rename_columns, (bool, np.bool_)):
        raise TypeError('rename_columns must be True or False')
    semantic = bool(rename_columns)
    _warn({key: _standardize_adata(getattr(obj, 'adata', obj), semantic=semantic)
           for key, obj in results.items()}, semantic)
    return results

