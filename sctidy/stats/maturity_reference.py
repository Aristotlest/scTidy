"""Build pseudobulk maturity references from single-cell references with donor ages.

``build_maturity_reference`` sums a multi-dataset, multi-donor single-cell reference into
per-(dataset, donor, cell type) pseudobulk counts with donor ages: the reference input
expected by ``estimate_maturity(reference=...)``.
"""
from collections.abc import Mapping

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core import _registry
from sctidy.core._boundary import sctidy_io
from sctidy.core._threads import single_threaded
from sctidy.stats.maturity import _int, _parse_ages, _strip_gene_versions

__all__ = ['build_maturity_reference']

_KIND = 'sctidy_maturity_reference_v1'
_LEVELS = ('cell_type', 'sample')
_SPECIES = ('human', 'mouse')
_SAMPLE = '__sctidy_maturity_sample__'
_GROUP = '__sctidy_maturity_group__'


def _unwrap(obj, where):
    from sctidy.core.single_cell import _validate
    adata = getattr(obj, 'adata', obj)
    if not isinstance(adata, ad.AnnData):
        raise TypeError(f'{where} must be an AnnData or sctidy_object')
    if adata.isbacked:
        raise ValueError(f'{where}: backed AnnData unsupported; call to_memory() explicitly')
    _validate(adata)
    return adata


def _dataset_items(reference, dataset_column):
    """[(name, AnnData, obs mask or None)] in dataset order and whether there may be many datasets."""
    if isinstance(reference, Mapping):
        if not len(reference):
            raise ValueError('reference mapping is empty')
        if dataset_column is not None:
            raise ValueError('dataset_column must be None when reference is a mapping '
                             '(the mapping keys name the datasets)')
        items = []
        for name, obj in reference.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError('dataset names must be non-empty strings')
            items.append((name, _unwrap(obj, f'reference[{name!r}]'), None))
        return items, True
    adata = _unwrap(reference, 'reference')
    if dataset_column is None:
        return [('reference', adata, None)], False
    if not isinstance(dataset_column, str) or not dataset_column.strip():
        raise ValueError('dataset_column must be a column name string for a single object')
    if dataset_column not in adata.obs:
        raise ValueError(f'dataset_column {dataset_column!r} is not an obs column')
    raw = adata.obs[dataset_column].astype(object)
    if raw.isna().any():
        raise ValueError(f'dataset_column {dataset_column!r} has missing values')
    names = [str(v) for v in raw]
    if any(not n.strip() for n in names):
        raise ValueError(f'dataset_column {dataset_column!r} has empty values')
    order = list(dict.fromkeys(names))
    names = np.asarray(names, dtype=object)
    return [(name, adata, names == name) for name in order], True


def _column_spec(spec, name, datasets, *, required, multi):
    """{dataset: column} from a single column name or a {dataset: column} mapping."""
    if spec is None:
        if required:
            raise ValueError(f'{name} is required')
        return None
    if isinstance(spec, str):
        if not spec.strip():
            raise ValueError(f'{name} must be a non-empty column name')
        return {dataset: spec for dataset in datasets}
    if isinstance(spec, Mapping):
        if not multi:
            raise ValueError(f'{name} must be a column name string for a single dataset')
        keys = set(spec.keys())
        if keys != set(datasets):
            missing = [d for d in datasets if d not in spec]
            extra = [str(k) for k in spec if k not in datasets]
            raise ValueError(f'{name} must map every dataset to a column; missing {missing}, extra {extra}')
        result = {}
        for dataset in datasets:
            column = spec[dataset]
            if not isinstance(column, str) or not column.strip():
                raise ValueError(f'{name}[{dataset!r}] must be a non-empty column name')
            result[dataset] = column
        return result
    raise ValueError(f'{name} must be a column name or a mapping {{dataset: column}}')


def _cell_type_maps(cell_type_map, datasets, level):
    """{dataset: {raw: mapped}} from None, a global or a per-dataset mapping."""
    if level == 'sample' or cell_type_map is None:
        return {dataset: {} for dataset in datasets}
    if not isinstance(cell_type_map, Mapping):
        raise ValueError('cell_type_map must be a mapping')
    if not len(cell_type_map):
        return {dataset: {} for dataset in datasets}
    nested = [isinstance(v, Mapping) for v in cell_type_map.values()]
    if any(nested) and not all(nested):
        raise ValueError('cell_type_map must be {raw: mapped} or {dataset: {raw: mapped}}, not a mix')
    if all(nested):
        unknown = [k for k in cell_type_map if k not in datasets]
        if unknown:
            raise ValueError(f'cell_type_map names unknown datasets: {unknown}')
        result = {}
        for dataset in datasets:
            inner = cell_type_map.get(dataset, {})
            if any(not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
                   for k, v in inner.items()):
                raise ValueError(f'cell_type_map[{dataset!r}] must map non-empty strings to non-empty strings')
            result[dataset] = dict(inner)
        return result
    if any(not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
           for k, v in cell_type_map.items()):
        raise ValueError('cell_type_map must map non-empty strings to non-empty strings')
    return {dataset: dict(cell_type_map) for dataset in datasets}


def _obs_strings(obs, column, dataset, name, *, allow_missing):
    if column not in obs.columns:
        raise ValueError(f'dataset {dataset!r}: {name} column {column!r} is not in obs')
    series = obs[column].astype(object)
    missing = series.isna().to_numpy()
    if missing.any() and not allow_missing:
        raise ValueError(f'dataset {dataset!r}: {column!r} has missing values')
    labels = np.array([None if m else str(v) for v, m in zip(series, missing)], dtype=object)
    if any(label is not None and not label.strip() for label in labels):
        raise ValueError(f'dataset {dataset!r}: {column!r} has empty values')
    return labels


def _parse_donor_ages(donor_ages, age_unit):
    """(age table keyed by (dataset, donor) or donor, whether keys carry the dataset)."""
    if isinstance(donor_ages, pd.DataFrame):
        if 'donor' not in donor_ages.columns or 'age' not in donor_ages.columns:
            raise ValueError("donor_ages must have 'donor' and 'age' columns")
        donors_raw = donor_ages['donor'].astype(object)
        if donors_raw.isna().any():
            raise ValueError("donor_ages['donor'] has missing values")
        donors = [str(v) for v in donors_raw]
        if any(not d.strip() for d in donors):
            raise ValueError("donor_ages['donor'] has empty values")
        ages = _parse_ages(donor_ages['age'], age_unit, 'age')
        by_dataset = 'dataset' in donor_ages.columns
        if by_dataset:
            datasets_raw = donor_ages['dataset'].astype(object)
            if datasets_raw.isna().any():
                raise ValueError("donor_ages['dataset'] has missing values")
            keys = [(str(d), k) for d, k in zip(datasets_raw, donors)]
        else:
            keys = donors
    elif isinstance(donor_ages, Mapping):
        keys = []
        for key in donor_ages:
            if not isinstance(key, str) or not key.strip():
                raise ValueError('donor_ages donor keys must be non-empty strings')
            keys.append(key)
        ages = _parse_ages(pd.Series([donor_ages[k] for k in keys], dtype=object), age_unit, 'donor_ages')
        by_dataset = False
    else:
        raise ValueError('donor_ages must be a pandas DataFrame or a mapping {donor: age}')
    table = {}
    for key, age in zip(keys, ages):
        if not np.isfinite(age):
            raise ValueError(f'donor_ages has a missing age for {key!r}')
        if key in table and table[key] != age:
            raise ValueError(f'donor_ages has conflicting ages for {key!r}: {table[key]} and {age}')
        table[key] = float(age)
    return table, by_dataset


def _donor_ages_for(obs, donor_labels, age_col, table, by_dataset, dataset, age_unit):
    """{donor: age} per profile, rejecting missing or conflicting donor ages."""
    ages = {}
    if age_col is not None:
        if age_col not in obs.columns:
            raise ValueError(f'dataset {dataset!r}: age_column {age_col!r} is not in obs')
        values = _parse_ages(obs[age_col], age_unit, age_col)
        missing, conflict = [], []
        for donor in pd.unique(donor_labels):
            part = values[donor_labels == donor]
            finite = part[~np.isnan(part)]
            if len(finite) != len(part):
                missing.append((dataset, donor))
            elif len(np.unique(finite)) != 1:
                conflict.append((dataset, donor))
            else:
                ages[donor] = float(finite[0])
        if missing:
            raise ValueError(f'missing age (dataset, donor): {missing}')
        if conflict:
            raise ValueError(f'conflicting ages for one donor (dataset, donor): {conflict}')
        return ages
    missing = []
    for donor in pd.unique(donor_labels):
        key = (dataset, donor) if by_dataset else donor
        age = table.get(key)
        if age is None:
            missing.append(key)
        else:
            ages[donor] = float(age)
    if missing:
        what = '(dataset, donor) keys' if by_dataset else 'donors'
        raise ValueError(f'donor_ages has no age for {what}: {missing}')
    return ages


@sctidy_io
@single_threaded
def build_maturity_reference(reference, *, donor_column, age_column=None, donor_ages=None,
                             cell_type_column=None, dataset_column=None, cell_type_map=None,
                             min_cells=20, min_donors=3, species=None, level='cell_type',
                             age_unit='days', source=None):
    """Build a pseudobulk maturity reference from a single-cell reference with donor ages.

    Cells of each dataset are summed into per-(donor, cell type) pseudobulk counts
    (``level='sample'``: one unit per donor, all cells summed). Each unit records its
    donor, cell type, dataset, age, cell count and count total, so the result can be
    passed directly as ``reference`` to ``estimate_maturity`` (with ``reference_source=None``
    and its default ``min_cells``, which uses the recorded ``n_cells``).

    The reference is one ``AnnData`` with a dataset obs column (or the dataset name
    ``'reference'``), or a mapping ``{dataset_name: AnnData}``. Donors are compared as
    strings. Ages come from one obs column or from ``donor_ages``; a donor needs a single
    finite age. Genes are harmonised with ``update_gene_symbols`` when ``species`` is
    given, Ensembl version suffixes are removed (columns merged by summing), and the
    result keeps the genes shared by all datasets in the order of the first dataset.
    Units with fewer than ``min_cells`` cells are dropped; every retained cell type must
    have at least ``min_donors`` donors (distinct dataset x donor) and at least 3
    distinct ages, as the age clock requires.

    Parameters
    ----------
    reference : required
        Single-cell reference ``AnnData``, ``sctidy_object``, or a non-empty mapping
        ``{dataset_name: AnnData or sctidy_object}`` (key order is the dataset order) with raw
        counts. Inputs are not modified.
    donor_column : required
        ``obs`` column of donors (non-empty strings; missing values raise ``ValueError``); or a
        ``{dataset: column}`` mapping when there are several datasets.
    age_column : default None
        ``obs`` column of donor ages (numbers, or week+day strings such as ``'12+3'``); give
        exactly one of ``age_column`` and ``donor_ages``. Every cell of a donor must carry the same
        finite age.
    donor_ages : default None
        Ages instead of an obs column: a pandas DataFrame with columns ``donor`` and ``age``
        (optional ``dataset``) or a mapping ``{donor: age}``. Without a ``dataset`` column the
        donor key applies to every dataset that has that donor. Extra rows are ignored; every
        (dataset, donor) in the reference needs an age.
    cell_type_column : default None
        ``obs`` column of cell types; required at ``level='cell_type'``. Cells with a missing type
        are dropped. A ``{dataset: column}`` mapping is accepted with several datasets.
    dataset_column : default None
        For a single object, ``obs`` column whose values name datasets (``None`` gives the single
        dataset ``'reference'``). Must be ``None`` for a mapping input.
    cell_type_map : default None
        ``{raw: mapped}`` applied to all datasets, or ``{dataset: {raw: mapped}}``; do not mix the
        two forms. Labels absent from the map are unchanged; raw labels mapped to the same name are
        merged (counts and cells summed). Ignored at ``level='sample'``.
    min_cells : default 20
        Positive non-bool integer; units with fewer cells are dropped.
    min_donors : default 3
        Non-bool integer >= 3; donors (distinct dataset x donor) required for each cell type (also
        at least 3 distinct ages).
    species : default None
        ``'human'``, ``'mouse'`` or ``None``; when given, outdated gene symbols in the pseudobulk
        ``var_names`` are renamed with ``update_gene_symbols``.
    level : default 'cell_type'
        ``'cell_type'`` (donor x cell type units) or ``'sample'`` (one unit per donor with
        ``cell_type`` ``'all'``; ``cell_type_column`` and ``cell_type_map`` are ignored and all
        cells count).
    age_unit : default 'days'
        ``'days'`` or ``'weeks'``; unit of the recorded ages (week+day strings are converted to
        it).
    source : default None
        Count source passed to ``aggregate_pseudobulk``: ``'X'``, ``'raw'`` or ``'layer:<key>'``;
        ``None`` takes the counts source registered on each object.

    Returns
    -------
    ``sctidy_object`` wrapping an ``AnnData`` with CSR int64 counts ``X`` on the shared genes, one
    row per (dataset, donor, cell type) unit named ``f'{dataset}|{donor}|{cell_type}'``, and
    ``obs`` columns ``donor, cell_type, dataset, age, n_cells, total_counts``. ``uns['sctidy']``
    registers ``X`` as counts and stores ``uns['sctidy']['maturity_reference']`` with ``kind``
    ``'sctidy_maturity_reference_v1'``, the parameters, ``n_units``, ``n_genes`` and the
    ``datasets`` and ``summary`` tables.

    Examples
    --------
    >>> from sctidy.stats.maturity_reference import build_maturity_reference
    >>> fetal_ref = build_maturity_reference(fetal, donor_column='donor', age_column='pf_day', cell_type_column='cell_type', dataset_column='dataset')
    >>> maturity = organoids.estimate_maturity(reference=fetal_ref, sample_column='sample', cell_type_column='cell_type', reference_age_column='age', reference_donor_column='donor', reference_batch_column='dataset', reference_cell_type_column='cell_type')
    """
    from sctidy.core.gene_symbol_update import update_gene_symbols
    from sctidy.core.single_cell import _shared_copy
    from sctidy.stats.sample_analysis import aggregate_pseudobulk

    # ---- arguments
    if not isinstance(level, str) or level not in _LEVELS:
        raise ValueError(f'level must be one of {_LEVELS}')
    if (age_column is None) == (donor_ages is None):
        raise ValueError('give exactly one of age_column and donor_ages')
    if not isinstance(age_unit, str) or age_unit not in ('days', 'weeks'):
        raise ValueError("age_unit must be 'days' or 'weeks'")
    if species is not None and (not isinstance(species, str) or species not in _SPECIES):
        raise ValueError("species must be None, 'human' or 'mouse'")
    min_cells = _int(min_cells, 'min_cells', 1)
    min_donors = _int(min_donors, 'min_donors', 3)
    if level == 'cell_type' and cell_type_column is None:
        raise ValueError("level='cell_type' needs cell_type_column")

    items, multi = _dataset_items(reference, dataset_column)
    datasets = [name for name, _, _ in items]
    donor_columns = _column_spec(donor_column, 'donor_column', datasets, required=True, multi=multi)
    age_columns = (None if age_column is None
                   else _column_spec(age_column, 'age_column', datasets, required=True, multi=multi))
    type_columns = (None if level == 'sample' or cell_type_column is None
                    else _column_spec(cell_type_column, 'cell_type_column', datasets, required=True, multi=multi))
    type_maps = _cell_type_maps(cell_type_map, datasets, level)
    age_table = age_by_dataset = None
    if donor_ages is not None:
        age_table, age_by_dataset = _parse_donor_ages(donor_ages, age_unit)

    # ---- pseudobulk units per dataset
    parts = []
    for name, adata, mask in items:
        obs = adata.obs if mask is None else adata.obs.iloc[np.flatnonzero(mask)]
        donor_labels = _obs_strings(obs, donor_columns[name], name, 'donor_column', allow_missing=False)
        age_of = _donor_ages_for(obs, donor_labels, None if age_columns is None else age_columns[name],
                                 age_table, age_by_dataset, name, age_unit)
        if level == 'sample':
            group_labels = donor_labels
            keep = np.ones(len(donor_labels), dtype=bool)
        else:
            raw_types = _obs_strings(obs, type_columns[name], name, 'cell_type_column', allow_missing=True)
            keep = np.array([t is not None for t in raw_types], dtype=bool)
            group_labels = raw_types[keep]
        cell_idx = np.arange(adata.n_obs) if mask is None else np.flatnonzero(mask)
        cell_idx = cell_idx[keep]
        if not len(cell_idx):
            raise ValueError(f'dataset {name!r} has no cells to aggregate')
        work = _shared_copy(adata[cell_idx])
        work.obs[_SAMPLE] = np.asarray(donor_labels[keep], dtype=object)
        work.obs[_GROUP] = np.asarray(group_labels, dtype=object)
        pb = aggregate_pseudobulk(work, sample_column=_SAMPLE, groupby=_GROUP, source=source,
                                  min_cells=1, missing='error')
        if level == 'sample':
            types = np.full(pb.n_obs, 'all', dtype=object)
        else:
            mapping = type_maps[name]
            types = np.array([mapping.get(t, t) for t in pb.obs['group'].astype(object)], dtype=object)
        donors = pb.obs['sample_id'].astype(str).to_numpy(dtype=object)
        n_cells = pb.obs['n_cells'].to_numpy(dtype=np.int64)
        if species is not None:
            pb = update_gene_symbols(pb, species=species)
        counts = sparse.csr_matrix(pb.X, dtype=np.int64)
        genes = _strip_gene_versions(pb.var_names)
        if pd.Index(genes).has_duplicates:
            order = pd.unique(genes)
            position = pd.Index(order).get_indexer(genes)
            merge = sparse.csr_matrix((np.ones(len(genes), dtype=np.int64),
                                       (np.arange(len(genes)), position)),
                                      shape=(len(genes), len(order)))
            counts = (counts @ merge).tocsr()
            genes = np.asarray(order, dtype=str)
        else:
            genes = np.asarray(genes, dtype=str)
        # Mapped labels can merge several raw groups: sum their counts and cells.
        keys = pd.MultiIndex.from_arrays([donors, types])
        codes, uniques = pd.factorize(keys, sort=False)
        if len(uniques) != len(codes):
            indicator = sparse.csr_matrix((np.ones(len(codes), dtype=np.int64),
                                           (codes, np.arange(len(codes)))),
                                          shape=(len(uniques), len(codes)))
            counts = (indicator @ counts).tocsr()
            summed = np.zeros(len(uniques), dtype=np.int64)
            np.add.at(summed, codes, n_cells)
            n_cells = summed
        donors = np.array([u[0] for u in uniques], dtype=object)
        types = np.array([u[1] for u in uniques], dtype=object)
        unit_ages = np.array([age_of[d] for d in donors], dtype=float)
        keep_unit = n_cells >= min_cells
        parts.append({'dataset': name, 'donors': donors[keep_unit], 'types': types[keep_unit],
                      'ages': unit_ages[keep_unit], 'n_cells': n_cells[keep_unit],
                      'counts': counts[keep_unit], 'genes': genes})

    # ---- shared genes, aligned counts, sorted units
    shared = pd.Index(parts[0]['genes'])
    for part in parts[1:]:
        shared = shared.intersection(pd.Index(part['genes']), sort=False)
    if not len(shared):
        raise ValueError('datasets share no gene IDs')
    shared = np.asarray(shared.astype(str), dtype=object)
    frames, blocks = [], []
    for part in parts:
        position = pd.Index(part['genes']).get_indexer(shared)
        found = position >= 0
        if found.all():
            aligned = part['counts'][:, position]
        else:
            select = sparse.csr_matrix((np.ones(int(found.sum()), dtype=np.int64),
                                        (position[found], np.flatnonzero(found))),
                                       shape=(len(part['genes']), len(shared)))
            aligned = (part['counts'] @ select).tocsr()
        aligned = sparse.csr_matrix(aligned, dtype=np.int64)
        n = aligned.shape[0]
        blocks.append(aligned)
        frames.append(pd.DataFrame({
            'dataset': np.full(n, part['dataset'], dtype=object),
            'donor': part['donors'], 'cell_type': part['types'], 'age': part['ages'],
            'n_cells': part['n_cells']}))
    units = pd.concat(frames, ignore_index=True)
    if not len(units):
        raise ValueError(f'no reference units have >= {min_cells} cells')
    matrix = sparse.vstack(blocks, format='csr')
    rank = pd.Index(datasets).get_indexer(units['dataset'].to_numpy())
    order = np.lexsort((units['cell_type'].to_numpy(dtype=object),
                        units['donor'].to_numpy(dtype=object), rank))
    units = units.iloc[order].reset_index(drop=True)
    matrix = sparse.csr_matrix(matrix[order], dtype=np.int64)
    names = np.array([f'{d}|{k}|{t}' for d, k, t in
                      zip(units['dataset'], units['donor'], units['cell_type'])], dtype=object)
    if not pd.Index(names).is_unique:
        raise ValueError('unit names (dataset|donor|cell_type) collide; dataset, donor or '
                         'cell_type labels must not contain a colliding "|" combination')

    # ---- eligibility per cell type: donors (dataset x donor) and distinct ages
    failing = []
    for cell_type in sorted(pd.unique(units['cell_type']).tolist()):
        part = units[units['cell_type'].to_numpy() == cell_type]
        n_donors = len(set(zip(part['dataset'], part['donor'])))
        n_ages = int(part['age'].nunique())
        if n_donors < min_donors or n_ages < 3:
            failing.append(f'{cell_type!r} ({n_donors} donors, {n_ages} ages)')
    if failing:
        raise ValueError(f'each cell type needs >= {min_donors} donors and >= 3 distinct ages; '
                         f'failing: {", ".join(failing)}')

    # ---- output object
    totals = np.asarray(matrix.sum(axis=1)).ravel().astype(np.int64)
    obs = pd.DataFrame({
        'donor': units['donor'].to_numpy(dtype=object),
        'cell_type': units['cell_type'].to_numpy(dtype=object),
        'dataset': units['dataset'].to_numpy(dtype=object),
        'age': units['age'].to_numpy(dtype=float),
        'n_cells': units['n_cells'].to_numpy(dtype=np.int64),
        'total_counts': totals,
    })
    obs.index = pd.Index(names)
    out = ad.AnnData(X=matrix, obs=obs, var=pd.DataFrame(index=pd.Index(shared.astype(str))))
    dataset_rows = []
    for name in datasets:
        part = units[units['dataset'].to_numpy() == name]
        dataset_rows.append({
            'dataset': name, 'units': int(len(part)), 'donors': int(part['donor'].nunique()),
            'n_cells': int(part['n_cells'].sum()),
            'age_min': float(part['age'].min()) if len(part) else np.nan,
            'age_max': float(part['age'].max()) if len(part) else np.nan})
    datasets_table = pd.DataFrame(dataset_rows, columns=['dataset', 'units', 'donors', 'n_cells',
                                                         'age_min', 'age_max'])
    summary_rows = []
    for cell_type in sorted(pd.unique(units['cell_type']).tolist()):
        part = units[units['cell_type'].to_numpy() == cell_type]
        summary_rows.append({
            'cell_type': cell_type, 'units': int(len(part)),
            'donors': len(set(zip(part['dataset'], part['donor']))),
            'datasets': int(part['dataset'].nunique()),
            'n_cells': int(part['n_cells'].sum()),
            'age_min': float(part['age'].min()), 'age_max': float(part['age'].max())})
    summary_table = pd.DataFrame(summary_rows, columns=['cell_type', 'units', 'donors', 'datasets',
                                                        'n_cells', 'age_min', 'age_max'])
    root = {'data_type': 'bulk', 'value_type': 'counts',
            _registry.SOURCES: {'X': {'kind': 'counts'}},
            _registry.MATURITY_REFERENCE: {
                'kind': _KIND,
                'parameters': {
                    'donor_column': donor_column, 'age_column': age_column,
                    'donor_ages': donor_ages is not None, 'cell_type_column': cell_type_column,
                    'dataset_column': dataset_column, 'cell_type_map': cell_type_map,
                    'min_cells': min_cells, 'min_donors': min_donors, 'species': species,
                    'level': level, 'age_unit': age_unit, 'source': source},
                'n_units': int(len(obs)), 'n_genes': int(len(shared)),
                'datasets': datasets_table, 'summary': summary_table}}
    if species is not None:
        root[_registry.SPECIES] = species
    _registry.update_root(out, root)
    return out
