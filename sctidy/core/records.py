"""Step records as tables: ``tidy_records(data, path)``.

Every scTidy step writes what it did to ``uns['sctidy'][<step>]`` of each object it returns
(``import``, ``scdblfinder``, ``qc_filter``, ``ambient_rna``, ``integration``, ...), and
``run_samples_integration`` keeps the records of every merged sample under
``uns['sctidy']['samples'][sample_id]``. ``tidy_records`` reads one record, named by a dotted
path, from every sample and returns it as one DataFrame with a ``sample_id`` column, so the
per-sample values stay reachable at any point of a method chain. Nothing is computed and the
objects are not modified; the call is not added to the analysis history.
"""
import numbers

from sctidy.core import _registry as registry

__all__ = ['tidy_records']

_ROOT = registry.ROOT
_SAMPLES = registry.SAMPLES
# scTidy bookkeeping (registries, history): listed last
_BOOKKEEPING = frozenset({registry.SOURCES, registry.DEFAULTS, 'schema_version',
                          registry.HISTORY, registry.REDUCTIONS, 'native_baseline'})


def tidy_records(data, path=None, *, keys=None):
    """One step record of every sample as a table with a ``sample_id`` column.

    ``path`` names a record in ``uns['sctidy']`` with dots (``'ambient_rna'``,
    ``'qc_filter.thresholds'``, ``'scdblfinder.removal'``). The value found there gives the rows:
    a dict of scalars is one row per sample (lists, arrays and nested dicts are left out unless
    named in ``keys``); a dict of dicts is one row per entry with its name in ``key``; a DataFrame
    keeps its rows (row labels that are not 0, 1, 2, ..., such as cell barcodes, become the first
    column); a scalar is one column named after the last path part. Samples are stacked in input
    order and a field one sample lacks is missing (NA) there. ``data`` is not modified.

    Parameters
    ----------
    data : required
        A ``{sample_id: object}`` dict (``sctidy_dict`` or ``dict``) of ``sctidy_object``/AnnData,
        or one object (one sample, or a merged object from ``run_samples_integration``).
    path : default None
        Dotted path of one record, e.g. ``'ambient_rna'``, ``'qc_filter.thresholds'``,
        ``'scdblfinder.removal'``. ``None`` lists the available records instead: one row per record
        and per dict/table inside it (entries such as history steps or cluster columns are not
        expanded; registries and history last) with ``kind`` (``'fields'``, ``'entries'``,
        ``'table'``, ``'value'`` or ``'list'``), ``level`` (``'sample'``, or ``'object'`` for a
        record of a merged object itself) and ``n_samples`` (samples holding it).
    keys : default None
        Optional list of field (or table column) names to keep, in that order; a name no sample has
        raises. Naming a list or array field keeps it as one value per row.

    Returns
    -------
    ``pandas.DataFrame`` with a ``RangeIndex``: ``sample_id`` first (absent for a record of a
    merged object itself), then ``key`` for a dict of dicts, then the fields.

    Examples
    --------
    >>> from sctidy.core.records import tidy_records
    >>> rho = tidy_records(filtered, 'ambient_rna', keys=['rho', 'rho_low', 'rho_high', 'low_support'])
    """
    sources = _record_sources(data)
    if path is None:
        if keys is not None:
            raise ValueError('keys needs a path')
        return _listing(sources)
    parts = _path_parts(path)
    keys = _keys(keys)
    per_sample = sources['per_sample']
    if sources['merged'] is not None:
        own = _lookup(sources['merged'], parts)
        in_samples = any(_lookup(rec, parts[:1]) is not _ABSENT for rec in per_sample.values())
        if own is not _ABSENT and not in_samples:
            return _frame([(None, own)], parts, keys, with_sample=False)
        if not in_samples:
            available = sorted(set(sources['merged']) | {k for r in per_sample.values() for k in r})
            raise KeyError(f'no record {path!r} on this object or its samples; '
                           f'available: {available}')
    rows, missing = [], []
    for sample, record in per_sample.items():
        value = _lookup(record, parts)
        if value is _ABSENT:
            missing.append(sample)
        else:
            rows.append((sample, value))
    if missing and not rows:
        available = sorted({k for r in per_sample.values() for k in r})
        raise KeyError(f'no record {path!r} in any sample; available: {available}')
    if missing:
        raise KeyError(f'no record {path!r} for samples {missing}; check the step ran on every '
                       f"sample (tidy_records(data) lists the records)")
    return _frame(rows, parts, keys, with_sample=True)


class _Absent:
    __slots__ = ()

    def __repr__(self):
        return '<absent>'


_ABSENT = _Absent()


def _uns_record(value, label):
    from anndata import AnnData
    from sctidy.core.tidy_object import sctidy_object
    if isinstance(value, sctidy_object):
        value = value.adata
    if not isinstance(value, AnnData):
        raise TypeError(f'{label} must be a sctidy_object or AnnData, not {type(value).__name__}')
    record = registry.root(value)
    return record if isinstance(record, dict) else {}


def _record_sources(data):
    """{'per_sample': {sample: record}, 'merged': record of a merged object or None}."""
    if isinstance(data, dict):
        if not data:
            raise ValueError('data is an empty dict')
        return {'per_sample': {sample: _uns_record(obj, f'data[{sample!r}]')
                               for sample, obj in data.items()},
                'merged': None}
    record = _uns_record(data, 'data')
    samples = record.get(_SAMPLES)
    if isinstance(samples, dict) and samples and all(isinstance(r, dict) for r in samples.values()):
        return {'per_sample': dict(samples), 'merged': record}
    return {'per_sample': {_own_sample(data): record}, 'merged': None}


def _own_sample(data):
    """Sample label of one unmerged object: its single ``obs['sample_id']`` value, else None."""
    from sctidy.core.tidy_object import sctidy_object
    adata = data.adata if isinstance(data, sctidy_object) else data
    if 'sample_id' in adata.obs:
        values = adata.obs['sample_id'].dropna().unique()
        if len(values) == 1:
            return str(values[0])
    return None


def _path_parts(path):
    if not isinstance(path, str) or not path or any(not p for p in path.split('.')):
        raise ValueError(f"path must be a dotted record name such as 'ambient_rna' or "
                         f"'qc_filter.thresholds', not {path!r}")
    return path.split('.')


def _keys(keys):
    if keys is None:
        return None
    if isinstance(keys, str):
        keys = [keys]
    if isinstance(keys, (dict, set, frozenset)) or not hasattr(keys, '__iter__'):
        raise TypeError('keys must be one name (str) or a list of names')
    keys = list(keys)
    if not keys or not all(isinstance(k, str) for k in keys):
        raise ValueError('keys must be a non-empty list of names (str)')
    if len(set(keys)) != len(keys):
        raise ValueError(f'keys repeats a name: {keys}')
    return keys


def _lookup(record, parts):
    value = record
    for part in parts:
        if not isinstance(value, dict) or part not in value:
            return _ABSENT
        value = value[part]
    return value


def _is_scalar(value):
    import numpy as np
    if value is None or isinstance(value, (str, bytes, bool, numbers.Number, np.generic)):
        return True
    return isinstance(value, np.ndarray) and value.ndim == 0


def _scalar(value):
    import numpy as np
    if isinstance(value, np.ndarray):
        value = value[()]
    return value.item() if isinstance(value, np.generic) else value


def _kind(value):
    import pandas as pd
    if isinstance(value, pd.DataFrame):
        return 'table'
    if isinstance(value, dict):
        if value and all(isinstance(v, dict) for v in value.values()):
            return 'entries'
        return 'fields'
    return 'value' if _is_scalar(value) else 'list'


def _fields(record, keys, where):
    """One row dict from a dict record: its scalars, or exactly ``keys``."""
    if keys is None:
        return {k: _scalar(v) for k, v in record.items() if _is_scalar(v)}
    out = {}
    for k in keys:
        if k in record:
            v = record[k]
            if isinstance(v, dict):
                raise ValueError(f'{where}: field {k!r} is a dict; give its path instead '
                                 f'(path + ".{k}")')
            out[k] = _scalar(v) if _is_scalar(v) else v
    return out


def _table_rows(table, keys):
    import pandas as pd
    out = table.copy()
    if not isinstance(out.index, pd.RangeIndex) or not out.index.equals(pd.RangeIndex(len(out))):
        out = out.reset_index()
    else:
        out = out.reset_index(drop=True)
    if keys is not None:
        out = out[[k for k in keys if k in out.columns]]
    return out


def _frame(rows, parts, keys, *, with_sample):
    import pandas as pd
    path = '.'.join(parts)
    kinds = {_kind(v) for _, v in rows}
    if len(kinds) > 1:
        raise ValueError(f'record {path!r} differs in kind between samples: {sorted(kinds)}')
    kind = kinds.pop()
    if kind == 'list':
        raise ValueError(f'record {path!r} is a list or array, not a table; give the path of the '
                         f'dict holding it and name it in keys')
    if kind == 'entries' and keys is not None and 'key' in keys:
        raise ValueError("'key' names the entry column; it cannot be a field name")
    pieces = []
    for sample, value in rows:
        where = f'sample {sample!r}' if with_sample else 'record'
        if kind == 'table':
            piece = _table_rows(value, keys)
        elif kind == 'entries':
            piece = pd.DataFrame([{'key': str(k), **_fields(v, keys, where)}
                                  for k, v in value.items()])
        elif kind == 'fields':
            piece = pd.DataFrame([_fields(value, keys, where)])
        else:
            piece = pd.DataFrame({parts[-1]: [_scalar(value)]})
        if with_sample:
            if 'sample_id' in piece.columns:
                raise ValueError(f"record {path!r} already has a 'sample_id' column")
            piece.insert(0, 'sample_id', sample)
        pieces.append(piece)
    lead = (['sample_id'] if with_sample else []) + (['key'] if kind == 'entries' else [])
    columns = list(dict.fromkeys(c for p in pieces for c in p.columns))
    if keys is not None:
        if kind == 'value':
            raise ValueError(f'record {path!r} is one value; keys does not apply')
        absent = [k for k in keys if k not in columns]
        if absent:
            raise KeyError(f'record {path!r} has no field {absent} in any sample')
        columns = lead + [k for k in keys if k not in lead]
    pieces = [p for p in pieces if len(p.columns)]
    if not pieces:
        return pd.DataFrame(columns=columns)
    with_rows = [p for p in pieces if len(p)]
    out = pd.concat(with_rows or pieces, ignore_index=True, sort=False)
    return out.reindex(columns=columns)


def _listing(sources):
    import pandas as pd
    rows = {}

    def add(record, level):
        for k, v in record.items():
            if (level == 'object' and k == _SAMPLES) or k == 'native_baseline':
                continue             # native-edit fingerprint (sctidy.core._native): not a step record
            entries = [(k, v)]
            if _kind(v) == 'fields':     # entries (history steps, cluster columns) stay one row
                entries += [(f'{k}.{kk}', vv) for kk, vv in v.items() if isinstance(vv, (dict, pd.DataFrame))]
            for path, value in entries:
                row = rows.setdefault((level, path), {'path': path, 'kind': _kind(value), 'level': level,
                                                      'n_samples': 0})
                row['n_samples'] += level == 'sample'

    for record in sources['per_sample'].values():
        add(record, 'sample')
    if sources['merged'] is not None:
        add(sources['merged'], 'object')
    ordered = sorted(rows.values(), key=lambda r: r['path'].split('.')[0] in _BOOKKEEPING)
    out = pd.DataFrame(ordered, columns=['path', 'kind', 'level', 'n_samples'])
    out.loc[out['level'] == 'object', 'n_samples'] = pd.NA
    return out.astype({'n_samples': 'Int64'})
