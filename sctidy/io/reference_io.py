"""Standard reference dataset folders: ``read_reference`` and ``write_reference``.

A standard reference dataset is one folder holding a pseudobulk reference object plus its
support and leave-one-dataset-out tables and any extra data, declared by ``reference.json``.
``read_reference`` reads the folder (or a single ``.h5ad`` / in-memory object) into one
``sctidy_dict`` reference bundle that the similarity, maturity and subcluster annotation
functions accept as their ``reference`` argument; ``write_reference`` writes such a folder.
"""
import json
import os
import warnings
from collections.abc import Mapping
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core import _registry
from sctidy.core._boundary import sctidy_io
from sctidy.core._threads import single_threaded

__all__ = ['read_reference', 'write_reference']

#: Kind of the ``reference.json`` manifest of a standard reference dataset folder.
_FOLDER_KIND = 'sctidy_reference_folder_v1'
_MANIFEST = 'reference.json'
_REFERENCE_KIND = 'sctidy_reference_v1'
_STANDARD_KEYS = ('reference', 'support', 'lodo')


def _warn(message):
    warnings.warn(message, UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)


# --------------------------------------------------------------------------- standardization

def _as_adata(obj, name='reference'):
    adata = getattr(obj, 'adata', obj)
    if not isinstance(adata, ad.AnnData):
        raise ValueError(f'{name} must be an AnnData or sctidy_object')
    if adata.isbacked:
        raise ValueError(f'{name}: backed AnnData unsupported; call to_memory() explicitly')
    return adata


def _obs_column(adata, column, parameter):
    if not isinstance(column, str) or not column.strip():
        raise ValueError(f'{parameter} must be a non-empty column name')
    if column not in adata.obs:
        raise ValueError(f'{parameter} {column!r} is not an obs column')
    return column


def _string_labels(series, name):
    values = series.astype(object)
    missing = pd.isna(values).to_numpy()
    if missing.any():
        raise ValueError(f'{name} has missing values')
    labels = np.array([str(v) for v in values], dtype=object)
    if any(not label.strip() for label in labels):
        raise ValueError(f'{name} has empty values')
    return labels


def _n_cells_values(series, name):
    if isinstance(series.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(series.dtype) \
            or pd.api.types.is_complex_dtype(series.dtype):
        raise ValueError(f'{name} must hold positive integers')
    values = pd.to_numeric(series, errors='coerce').to_numpy(dtype='float64', na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError(f'{name} must hold positive integers without missing values')
    if (values <= 0).any() or (values != np.floor(values)).any():
        raise ValueError(f'{name} must hold positive integers')
    return values.astype(np.int64)


def _age_values(series, name):
    if isinstance(series.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(series.dtype) \
            or pd.api.types.is_complex_dtype(series.dtype):
        raise ValueError(f'{name} must hold finite numbers')
    values = pd.to_numeric(series, errors='coerce').to_numpy(dtype='float64', na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError(f'{name} must hold finite numbers without missing values')
    return values.astype(float)


def _counts_matrix(adata):
    """CSR int64 copy of ``adata.X`` after checking finite non-negative integer counts."""
    matrix = adata.X
    if matrix is None:
        raise ValueError('reference X has no values')
    if sparse.issparse(matrix):
        data = np.asarray(matrix.data)
    else:
        data = np.asarray(matrix)
        if data.ndim != 2:
            raise ValueError('reference X must be 2-dimensional')
    if data.dtype == bool or data.dtype.kind not in 'iuf':
        raise ValueError('reference X must hold numeric counts (finite non-negative integers)')
    if data.size and (not np.isfinite(data).all() or (data < 0).any()
                      or (data != np.floor(data)).any()):
        raise ValueError('reference X must hold finite non-negative integer counts')
    if sparse.issparse(matrix):
        counts = sparse.csr_matrix(matrix, dtype=np.int64, copy=True)
        counts.sum_duplicates()
        return counts
    return sparse.csr_matrix(data.astype(np.int64))


def _merge_genes(counts, var_names):
    """Counts with Ensembl versions removed; duplicate genes summed in first-occurrence order."""
    from sctidy.stats.maturity import _strip_gene_versions
    genes = [_strip_gene_versions([name])[0] for name in var_names]
    genes = np.asarray(genes, dtype=object)
    if pd.Index(genes).has_duplicates:
        order = pd.unique(genes)
        position = pd.Index(order).get_indexer(genes)
        merge = sparse.csr_matrix((np.ones(len(genes), dtype=np.int64),
                                   (np.arange(len(genes)), position)),
                                  shape=(len(genes), len(order)))
        counts = (counts @ merge).tocsr()
        genes = order
    return sparse.csr_matrix(counts, dtype=np.int64), np.asarray(genes, dtype=str)


def _standardize_reference(obj, *, cell_type_column, dataset_column, n_cells_column,
                           donor_column, age_column, species, parameters):
    """Standardized ``sctidy_object`` of a reference object; the input is not modified."""
    from sctidy.core.tidy_object import sctidy_object
    adata = _as_adata(obj)
    _obs_column(adata, cell_type_column, 'cell_type_column')
    if dataset_column is not None:
        _obs_column(adata, dataset_column, 'dataset_column')
    _obs_column(adata, n_cells_column, 'n_cells_column')
    if donor_column is not None:
        _obs_column(adata, donor_column, 'donor_column')
    if age_column is not None:
        _obs_column(adata, age_column, 'age_column')

    counts, genes = _merge_genes(_counts_matrix(adata), adata.var_names)
    obs = adata.obs.copy()
    obs.index = pd.Index([str(i) for i in obs.index], name=obs.index.name)

    obs['cell_type'] = _string_labels(
        obs[cell_type_column], f'cell_type_column {cell_type_column!r}')
    if dataset_column is None:
        obs['dataset'] = np.full(len(obs), 'reference', dtype=object)
    else:
        obs['dataset'] = _string_labels(
            obs[dataset_column], f'dataset_column {dataset_column!r}')
    obs['n_cells'] = _n_cells_values(obs[n_cells_column], f'n_cells_column {n_cells_column!r}')

    donor_col = donor_column if donor_column is not None else (
        'donor' if 'donor' in obs.columns else None)
    has_donor = donor_col is not None
    if has_donor:
        obs['donor'] = _string_labels(obs[donor_col], f'donor_column {donor_col!r}')
    age_col = age_column if age_column is not None else (
        'age' if 'age' in obs.columns else None)
    has_age = age_col is not None
    if has_age:
        obs['age'] = _age_values(obs[age_col], f'age_column {age_col!r}')
    obs['total_counts'] = np.asarray(counts.sum(axis=1)).ravel().astype(np.int64)

    var = pd.DataFrame(index=pd.Index(genes, name=adata.var.index.name))
    out = ad.AnnData(X=counts, obs=obs, var=var)
    for key, value in adata.uns.items():
        if key != _registry.ROOT:
            out.uns[key] = value

    resolved_species = species if species is not None else _registry.string(
        adata, _registry.SPECIES)
    dataset_columns = ['dataset', 'units', 'n_cells']
    if has_donor:
        dataset_columns.append('donors')
    if has_age:
        dataset_columns += ['age_min', 'age_max']
    dataset_values = obs['dataset'].to_numpy(dtype=object)
    dataset_rows = []
    for name in dict.fromkeys(dataset_values.tolist()):
        part = obs[dataset_values == name]
        row = {'dataset': name, 'units': int(len(part)),
               'n_cells': int(part['n_cells'].sum())}
        if has_donor:
            row['donors'] = int(part['donor'].nunique())
        if has_age:
            row['age_min'] = float(part['age'].min())
            row['age_max'] = float(part['age'].max())
        dataset_rows.append(row)
    datasets_table = pd.DataFrame(dataset_rows, columns=dataset_columns)

    summary_columns = ['cell_type', 'units', 'datasets', 'n_cells']
    if has_donor:
        summary_columns.append('donors')
    if has_age:
        summary_columns += ['age_min', 'age_max']
    type_values = obs['cell_type'].to_numpy(dtype=object)
    summary_rows = []
    for name in sorted(pd.unique(type_values).tolist()):
        part = obs[type_values == name]
        row = {'cell_type': name, 'units': int(len(part)),
               'datasets': int(part['dataset'].nunique()),
               'n_cells': int(part['n_cells'].sum())}
        if has_donor:
            row['donors'] = int(part['donor'].nunique())
        if has_age:
            row['age_min'] = float(part['age'].min())
            row['age_max'] = float(part['age'].max())
        summary_rows.append(row)
    summary_table = pd.DataFrame(summary_rows, columns=summary_columns)

    record = {
        'kind': _REFERENCE_KIND,
        'parameters': dict(parameters),
        'n_units': int(out.n_obs),
        'n_genes': int(out.n_vars),
        'datasets': datasets_table,
        'summary': summary_table,
    }
    root = {'data_type': 'bulk', 'value_type': 'counts',
            _registry.SOURCES: {'X': {'kind': 'counts'}},
            _registry.REFERENCE: record}
    if resolved_species is not None:
        root[_registry.SPECIES] = resolved_species
    _registry.update_root(out, root)
    return sctidy_object(out)


# --------------------------------------------------------------------------- tables

def _read_table(source, name):
    if isinstance(source, pd.DataFrame):
        return source.copy()
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f'{name} file {path} does not exist')
    suffix = path.suffix.lower()
    if suffix == '.tsv':
        return pd.read_csv(path, sep='\t')
    if suffix == '.csv':
        return pd.read_csv(path)
    raise ValueError(f'{name} must be a pandas DataFrame or a .tsv/.csv file: {source!r}')


def _index_table(frame, key, columns):
    """The table indexed by reference cell type (index name ``reference_cell_type``, str, unique)."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f'{key} must be a pandas DataFrame')
    frame = frame.copy()
    for column in columns:
        if column in frame.columns:
            frame = frame.set_index(column)
            break
    else:
        if frame.index.name not in columns:
            raise ValueError(f'{key} needs a {" or ".join(repr(c) for c in columns)} column '
                             f'(got columns {list(frame.columns)})')
    if pd.isna(frame.index).any():
        raise ValueError(f'{key} has missing reference cell types')
    index = pd.Index([str(value) for value in frame.index], name='reference_cell_type')
    if index.has_duplicates:
        duplicates = sorted(set(index[index.duplicated()]))
        raise ValueError(f'{key} has duplicate reference cell types: {duplicates}')
    frame.index = index
    return frame


def _with_lodo_confidence(support, lodo):
    if lodo is None:
        return support
    if 'confidence' not in lodo.columns:
        raise ValueError("lodo is missing the 'confidence' column")
    mapping = pd.Series(lodo['confidence'].to_numpy(dtype=object),
                        index=pd.Index([str(label) for label in lodo.index]))
    out = support.copy()
    labels = pd.Index([str(label) for label in out.index])
    out['lodo_confidence'] = labels.map(mapping).to_numpy(dtype=object)
    return out


def _support_from_summary(summary, lodo=None):
    frame = _read_table(summary, 'summary')
    support = _index_table(frame, 'summary', ('cell_type', 'reference_cell_type'))
    if 'confidence' in support.columns and 'label_confidence' not in support.columns:
        support = support.rename(columns={'confidence': 'label_confidence'})
    return _with_lodo_confidence(support, lodo)


def _support_from_reference(obs, lodo=None):
    grouped = obs.groupby('cell_type', sort=True)
    sizes = grouped.size()
    support = pd.DataFrame({
        'n_units': sizes.to_numpy(dtype='int64'),
        'n_datasets': grouped['dataset'].nunique().to_numpy(dtype='int64'),
        'n_cells': grouped['n_cells'].sum().to_numpy(dtype='int64'),
    }, index=pd.Index([str(label) for label in sizes.index], name='reference_cell_type'))
    return _with_lodo_confidence(support, lodo)


def _lodo_table(lodo):
    frame = _read_table(lodo, 'lodo')
    return _index_table(frame, 'lodo', ('cell_type', 'reference_cell_type'))


def _support_table(support):
    """A support table given as a DataFrame (or table path) with the reference cell type index."""
    return _index_table(_read_table(support, 'support'), 'support', ('reference_cell_type',))


# --------------------------------------------------------------------------- folders

def _read_folder_table(path, key):
    suffix = path.suffix.lower()
    if suffix == '.tsv':
        return pd.read_csv(path, sep='\t')
    if suffix == '.csv':
        return pd.read_csv(path)
    raise ValueError(f'{key} file {path.name!r} must be a .tsv or .csv table')


def _read_extra(path, key):
    suffix = path.suffix.lower()
    if suffix == '.h5ad':
        from sctidy.core.tidy_object import sctidy_object
        return sctidy_object(ad.read_h5ad(path))
    if suffix == '.tsv':
        return pd.read_csv(path, sep='\t')
    if suffix == '.csv':
        return pd.read_csv(path)
    if suffix == '.json':
        return json.loads(path.read_text(encoding='utf-8'))
    raise ValueError(f'unsupported file extension {suffix!r} for key {key!r}: '
                     'use .h5ad, .tsv, .csv or .json')


def _manifest_paths(folder, manifest_path, files):
    """{key: resolved Path} for every declared file, checking relative paths inside the folder."""
    root = folder.resolve()
    paths = {}
    for key, name in files.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f'{manifest_path}: file keys must be non-empty strings')
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f'{manifest_path}: invalid file name for key {key!r}')
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or not relative.name:
            raise ValueError(f'{manifest_path}: file path {name!r} for key {key!r} must be relative '
                             'to the folder and stay inside it')
        target = (folder / relative).resolve()
        if target != root and root not in target.parents:
            raise ValueError(f'{manifest_path}: file path {name!r} for key {key!r} leaves the folder')
        if not target.is_file():
            raise FileNotFoundError(f'{folder / relative} (key {key!r}) is missing')
        paths[key] = target
    return paths


def _read_folder(folder, *, summary, lodo, cell_type_column, dataset_column, n_cells_column,
                 donor_column, age_column, species):
    from sctidy.core.tidy_dict import sctidy_dict
    if summary is not None or lodo is not None:
        raise ValueError('summary and lodo must be None when reading a reference dataset folder '
                         f'(its {_MANIFEST} lists those files)')
    if donor_column is not None or age_column is not None:
        raise ValueError('donor_column and age_column must be None when reading a reference '
                         'dataset folder (the folder stores standardized columns)')
    manifest_path = folder / _MANIFEST
    if not manifest_path.is_file():
        raise ValueError(f'{folder} is not a standard reference dataset folder (no {_MANIFEST}); '
                         'create one with sctidy.write_reference')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if not isinstance(manifest, dict) or manifest.get('kind') != _FOLDER_KIND:
        raise ValueError(f'{manifest_path} is not a standard reference dataset folder '
                         f'(kind must be {_FOLDER_KIND!r}); create one with sctidy.write_reference')
    files = manifest.get('files')
    if not isinstance(files, dict) or 'reference' not in files:
        raise ValueError(f'{manifest_path}: files must be a mapping with a "reference" entry')
    paths = _manifest_paths(folder, manifest_path, files)
    declared = {_MANIFEST} | {Path(name).parts[0] for name in files.values()}
    ignored = sorted(entry.name for entry in folder.iterdir()
                     if entry.name not in declared and entry.is_file())
    if ignored:
        _warn(f'{folder}: ignored file(s) not declared in {_MANIFEST}: {ignored}')
    manifest_species = manifest.get('species')
    if manifest_species is not None and not isinstance(manifest_species, str):
        raise ValueError(f'{manifest_path}: species must be a string')
    standard = _standardize_reference(
        ad.read_h5ad(paths['reference']), cell_type_column=cell_type_column,
        dataset_column=dataset_column, n_cells_column=n_cells_column, donor_column=None,
        age_column=None, species=species if species is not None else manifest_species,
        parameters={'cell_type_column': cell_type_column, 'dataset_column': dataset_column,
                    'n_cells_column': n_cells_column, 'donor_column': None, 'age_column': None,
                    'species': species if species is not None else manifest_species})
    support = lodo_table = None
    extras = {}
    for key, target in paths.items():
        if key == 'reference':
            continue
        if key == 'support':
            support = _index_table(_read_folder_table(target, 'support'), 'support',
                                   ('reference_cell_type',))
        elif key == 'lodo':
            lodo_table = _index_table(_read_folder_table(target, 'lodo'), 'lodo',
                                      ('reference_cell_type',))
        else:
            extras[key] = _read_extra(target, key)
    if support is None:
        support = _support_from_reference(standard.adata.obs, lodo_table)
    bundle = sctidy_dict(reference=standard, support=support)
    if lodo_table is not None:
        bundle['lodo'] = lodo_table
    for key, value in extras.items():
        bundle[key] = value
    return bundle


# --------------------------------------------------------------------------- public API

@sctidy_io
@single_threaded
def read_reference(source, *, summary=None, lodo=None,
                   cell_type_column='cell_type', dataset_column='dataset',
                   n_cells_column='n_cells', donor_column=None, age_column=None,
                   species=None):
    """Read a standard reference dataset folder, an ``.h5ad`` file or an in-memory object into
    one ``sctidy_dict`` reference bundle.

    The returned bundle holds the standardized pseudobulk reference object under ``'reference'``,
    the reference support table under ``'support'`` and, when available, the
    leave-one-dataset-out table under ``'lodo'``, followed by any extra data declared in the folder
    manifest. It can be passed directly as the ``reference`` argument of
    ``estimate_reference_similarity``, ``estimate_maturity``, ``sample_clock_sensitivity``,
    ``annotate_subclusters_by_similarity`` and ``annotate_celltype_subclusters``.

    Parameters
    ----------
    source : required
        A standard reference dataset folder written by ``write_reference``, a single ``.h5ad``
        file, or an in-memory ``AnnData``/``sctidy_object``; a missing path raises
        ``FileNotFoundError``. Reading a folder requires ``summary``, ``lodo``, ``donor_column``
        and ``age_column`` to be ``None``.
    summary : default None
        Single-file/object form only: support summary table (``pandas.DataFrame`` or
        ``.tsv``/``.csv`` path) with a ``cell_type`` column (or a ``reference_cell_type``
        index/column); it becomes the bundle's ``support`` with index ``reference_cell_type``, a
        ``confidence`` column renamed ``label_confidence`` and the other columns in file order.
        ``None`` builds the support table from the reference units (``n_units``, ``n_datasets``,
        ``n_cells``).
    lodo : default None
        Single-file/object form only: leave-one-dataset-out table (``pandas.DataFrame`` or
        ``.tsv``/``.csv`` path) with a ``cell_type`` column; it becomes the bundle's ``lodo``
        (columns unchanged, ``confidence`` kept) and adds the ``lodo_confidence`` column to
        ``support``.
    cell_type_column : default 'cell_type'
        Obs column of the reference holding the cell type (no missing or empty values), written to
        the standard ``cell_type`` column.
    dataset_column : default 'dataset'
        Obs column of the dataset of each unit (written to ``dataset``); ``None`` sets every unit's
        dataset to ``'reference'``.
    n_cells_column : default 'n_cells'
        Obs column with the number of cells per unit (positive integers), written to ``n_cells``.
    donor_column : default None
        Obs column of donors, written to ``donor``; ``None`` keeps an existing ``donor`` column as
        strings.
    age_column : default None
        Obs column of numeric ages, written to ``age`` as floats; ``None`` keeps an existing
        ``age`` column.
    species : default None
        Optional species string recorded in ``uns['sctidy']['species']``; ``None`` keeps a species
        already recorded on the object (or named in the folder manifest).

    Returns
    -------
    ``sctidy_dict`` with the keys ``'reference'`` (the standardized ``sctidy_object``),
    ``'support'`` (always present, ``pandas.DataFrame`` indexed by ``reference_cell_type``),
    ``'lodo'`` (only when available) and then the extra data of the folder manifest in manifest
    order (``.h5ad`` as ``sctidy_object``, tables as ``pandas.DataFrame``, ``.json`` as the parsed
    value). No files are written.

    Examples
    --------
    >>> from sctidy.io.reference_io import read_reference
    >>> bundle = read_reference('references/fetal_kidney_level2')
    """
    from sctidy.core.tidy_dict import sctidy_dict
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f'reference {path} does not exist')
        if path.is_dir():
            return _read_folder(
                path, summary=summary, lodo=lodo, cell_type_column=cell_type_column,
                dataset_column=dataset_column, n_cells_column=n_cells_column,
                donor_column=donor_column, age_column=age_column, species=species)
        if path.suffix.lower() != '.h5ad':
            raise ValueError(f'reference file {path} must be an .h5ad file or a reference dataset '
                             'folder written by write_reference')
        source = ad.read_h5ad(path)
    if species is not None and not isinstance(species, str):
        raise ValueError('species must be a string or None')
    adata = _as_adata(source)
    lodo_table = None if lodo is None else _lodo_table(lodo)
    standard = _standardize_reference(
        adata, cell_type_column=cell_type_column, dataset_column=dataset_column,
        n_cells_column=n_cells_column, donor_column=donor_column, age_column=age_column,
        species=species, parameters={'cell_type_column': cell_type_column,
                                     'dataset_column': dataset_column,
                                     'n_cells_column': n_cells_column,
                                     'donor_column': donor_column, 'age_column': age_column,
                                     'species': species})
    if summary is not None:
        support = _support_from_summary(summary, lodo_table)
    else:
        support = _support_from_reference(standard.adata.obs, lodo_table)
    bundle = sctidy_dict(reference=standard, support=support)
    if lodo_table is not None:
        bundle['lodo'] = lodo_table
    return bundle


@sctidy_io
@single_threaded
def write_reference(reference, directory, *, summary=None, lodo=None,
                    cell_type_column='cell_type', dataset_column='dataset',
                    n_cells_column='n_cells', donor_column=None, age_column=None,
                    species=None, name=None, overwrite=False, **h5ad_kwargs):
    """Write a reference object or reference bundle as a standard reference dataset folder.

    The folder receives ``reference.h5ad`` (the standardized pseudobulk reference object),
    ``support.tsv`` and ``lodo.tsv`` when available, one file per extra key (DataFrames as
    ``<key>.tsv``, objects as ``<key>.h5ad``, mappings as ``<key>.json``) and the manifest
    ``reference.json``, which is written last and lists every file it wrote. Read the folder back
    with ``read_reference``. ``**h5ad_kwargs`` are passed to ``AnnData.write_h5ad`` for every
    ``.h5ad`` file written.

    Parameters
    ----------
    reference : required
        An ``AnnData``/``sctidy_object``, or a reference bundle (``Mapping`` with a ``'reference'``
        object, as returned by ``read_reference``): its ``'reference'``, ``'support'``, ``'lodo'``
        and remaining keys (extra data) are written.
    directory : required
        Output folder; created when absent.
    summary : default None
        Support summary table (``pandas.DataFrame`` or ``.tsv``/``.csv`` path) used when the bundle
        has no ``'support'`` key (as in ``read_reference``).
    lodo : default None
        Leave-one-dataset-out table (``pandas.DataFrame`` or ``.tsv``/``.csv`` path) used when the
        bundle has no ``'lodo'`` key (as in ``read_reference``).
    cell_type_column : default 'cell_type'
        Obs column of the reference holding the cell type, as in ``read_reference``.
    dataset_column : default 'dataset'
        Obs column of the dataset of each unit, as in ``read_reference``.
    n_cells_column : default 'n_cells'
        Obs column with the number of cells per unit, as in ``read_reference``.
    donor_column : default None
        Obs column of donors, as in ``read_reference``.
    age_column : default None
        Obs column of numeric ages, as in ``read_reference``.
    species : default None
        Optional species string for the manifest and ``uns['sctidy']['species']``; ``None`` keeps
        the species recorded on the reference (or takes it from the reference record).
    name : default None
        Dataset name in ``reference.json``; ``None`` uses the folder name.
    overwrite : default False
        Python bool. ``False`` raises ``FileExistsError`` when the manifest or a target file
        already exists; ``True`` replaces them.
    **h5ad_kwargs
        Keyword arguments passed to ``AnnData.write_h5ad`` for every ``.h5ad`` file written.

    Returns
    -------
    ``None``.

    Examples
    --------
    >>> from sctidy.io.reference_io import write_reference
    >>> write_reference(bundle, 'references/fetal_kidney_level2', name='fetal_kidney_level2')
    """
    from sctidy.core._reference import is_reference_bundle
    from sctidy.core.tidy_object import sctidy_object
    if not isinstance(overwrite, bool):
        raise TypeError('overwrite must be True or False')
    if species is not None and (not isinstance(species, str) or not species.strip()):
        raise ValueError('species must be a non-empty string or None')
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError('name must be a non-empty string or None')
    if summary is not None and not isinstance(summary, (pd.DataFrame, str, os.PathLike)):
        raise ValueError('summary must be a pandas DataFrame or a .tsv/.csv file')
    if lodo is not None and not isinstance(lodo, (pd.DataFrame, str, os.PathLike)):
        raise ValueError('lodo must be a pandas DataFrame or a .tsv/.csv file')
    target = Path(directory)
    if target.exists() and not target.is_dir():
        raise NotADirectoryError(f'{target} exists and is not a directory')
    if not target.parent.is_dir():
        raise FileNotFoundError(f'parent directory {target.parent} does not exist')

    extras, bundle_support, bundle_lodo = {}, None, None
    if isinstance(reference, Mapping):
        if not is_reference_bundle(reference):
            raise ValueError('reference must be an AnnData/sctidy_object or a reference bundle '
                             'returned by read_reference (a mapping with a "reference" object)')
        bundle_support = reference.get('support')
        bundle_lodo = reference.get('lodo')
        extras = {key: value for key, value in reference.items() if key not in _STANDARD_KEYS}
        obj = reference['reference']
    else:
        obj = reference
    standard = _standardize_reference(
        obj, cell_type_column=cell_type_column, dataset_column=dataset_column,
        n_cells_column=n_cells_column, donor_column=donor_column, age_column=age_column,
        species=species, parameters={'cell_type_column': cell_type_column,
                                     'dataset_column': dataset_column,
                                     'n_cells_column': n_cells_column,
                                     'donor_column': donor_column, 'age_column': age_column,
                                     'species': species})
    lodo_table = bundle_lodo if bundle_lodo is not None else (
        None if lodo is None else _lodo_table(lodo))
    if bundle_support is not None:
        support = _support_table(bundle_support)
    elif summary is not None:
        support = _support_from_summary(summary, lodo_table)
    else:
        support = _support_from_reference(standard.adata.obs, lodo_table)

    files, frames, objects, mappings = {'reference': 'reference.h5ad'}, {}, {}, {}
    objects['reference'] = standard
    files['support'] = 'support.tsv'
    frames['support'] = (support, 'reference_cell_type')
    if lodo_table is not None:
        files['lodo'] = 'lodo.tsv'
        frames['lodo'] = (lodo_table, 'reference_cell_type')
    for key, value in extras.items():
        if (not isinstance(key, str) or not key.strip() or key.startswith('.')
                or '/' in key or '\\' in key):
            raise ValueError(f'extra key {key!r} must be a non-empty name without path separators')
        if isinstance(value, pd.DataFrame):
            files[key] = f'{key}.tsv'
            frames[key] = (value, None)
        elif isinstance(value, (sctidy_object, ad.AnnData)):
            files[key] = f'{key}.h5ad'
            objects[key] = value if isinstance(value, sctidy_object) else sctidy_object(value)
        elif isinstance(value, Mapping):
            files[key] = f'{key}.json'
            mappings[key] = value
        else:
            raise ValueError(f'extra data {key!r} must be a pandas DataFrame, an AnnData/sctidy_object '
                             f'or a mapping; got {type(value).__name__}')
    existing = [n for n in [_MANIFEST, *files.values()] if (target / n).exists()]
    if existing and not overwrite:
        raise FileExistsError(f'{target} already holds {existing!r}; pass overwrite=True to replace '
                              'them')
    resolved_species = species if species is not None else _registry.string(
        standard, _registry.SPECIES)
    target.mkdir(exist_ok=True)
    for key, value in objects.items():
        value.write_h5ad(target / files[key], **h5ad_kwargs)
    for key, (frame, index_label) in frames.items():
        if index_label is None:
            frame.to_csv(target / files[key], sep='\t', index=False)
        else:
            frame.to_csv(target / files[key], sep='\t', index_label=index_label)
    for key, value in mappings.items():
        text = json.dumps(value, indent=2, ensure_ascii=False) + '\n'
        (target / files[key]).write_text(text, encoding='utf-8')
    manifest = {'kind': _FOLDER_KIND, 'name': name or target.name}
    if resolved_species is not None:
        manifest['species'] = resolved_species
    manifest['files'] = files
    temporary = target / f'.{_MANIFEST}.tmp'
    try:
        temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n',
                             encoding='utf-8')
        os.replace(temporary, target / _MANIFEST)
    finally:
        if temporary.exists():
            temporary.unlink()
    return None
