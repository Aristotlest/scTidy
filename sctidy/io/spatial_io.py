"""Explicit spatial adapters returning native AnnData, without saving or concatenation.

Only documented tabular contracts are interpreted; no vendor source is reused.
"""
from pathlib import Path
import csv
import gzip
import importlib.util
import json
import re

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.io.object_io import create_sc_object, _validated_ids, _validate_count_values
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from sctidy.core import _registry
from sctidy.core._library import READER_COLUMN, record_library_column
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from sctidy.core.tidy_object import sctidy_object

__all__ = ['read_visium', 'read_visium_hd', 'read_stereoseq']
_POSITION_COLUMNS = ['barcode', 'in_tissue', 'array_row', 'array_col',
                     'pxl_row_in_fullres', 'pxl_col_in_fullres']


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or ':' in value:
        raise ValueError(f'{name} must be a nonempty string without colon')
    return value


def _table(path, *, sep=',', headerless=False, comments=False):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', newline='') as stream:
        rows = (line for line in stream if not (comments and line.startswith('#')))
        reader = csv.reader(rows, delimiter=sep)
        header = next(reader, None)
        if not header:
            raise ValueError('empty table')
        if headerless:
            data = [header] + list(reader)
            header = _POSITION_COLUMNS
        else:
            data = list(reader)
        if len(set(header)) != len(header) or any(not h.strip() for h in header):
            raise ValueError('duplicate or empty table headers')
        if not data or any(len(row) != len(header) for row in data):
            raise ValueError('empty table or malformed table row width')
    # Preserve literal NA identifiers; only empty geneName fields become missing later.
    return pd.DataFrame(data, columns=header)


def _positions(path):
    if path.suffix == '.parquet':
        if importlib.util.find_spec('pyarrow') is None:
            raise ImportError('HD parquet requires pyarrow; alternatively pass positions_file explicitly pointing to CSV')
        frame = pd.read_parquet(path, engine='pyarrow', use_threads=False)
    else:
        frame = _table(path, headerless=path.name == 'tissue_positions_list.csv')
    if not frame.columns.is_unique or not set(_POSITION_COLUMNS).issubset(frame.columns):
        raise ValueError('positions require barcode, in_tissue, array_row/col and pxl_row/col_in_fullres')
    ids = _validated_ids(frame['barcode'], 'position barcodes')
    frame = frame.drop(columns='barcode').copy()
    frame.index = ids
    for column in _POSITION_COLUMNS[1:]:
        frame[column] = pd.to_numeric(frame[column], errors='raise')
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f'missing or nonfinite positions: {column}')
        if column in ('in_tissue', 'array_row', 'array_col'):
            if (values < 0).any() or (values != np.floor(values)).any():
                raise ValueError(f'{column} must be nonnegative integers')
    if not frame['in_tissue'].isin([0, 1]).all():
        raise ValueError('in_tissue must be 0 or 1')
    return frame


def _finish(matrix, obs, var, *, sample_id, library_id, platform, unit, xy, coordinate, provenance):
    sample_id = _text(sample_id, 'sample_id')
    library_id = sample_id if library_id is None else _text(library_id, 'library_id')
    original = _validated_ids(obs.index, 'original barcodes')
    obs = obs.copy(deep=True)
    obs['original_barcode'] = original.to_numpy(copy=True)
    obs['sample_id'], obs['library_id'] = sample_id, library_id
    obs['platform'], obs['observation_unit'] = platform, unit
    obs.index = pd.Index([f'{sample_id}:{b}' for b in original])
    xy = np.asarray(xy, dtype=float)
    if xy.shape != (len(obs), 2) or not np.isfinite(xy).all():
        raise ValueError('spatial coordinates must be finite x,y for every observation')
    var = var.copy(deep=True)
    var.index = var.index.rename(None)
    result = create_sc_object(matrix, obs=obs, var=var, obs_ids=obs.index,
                              feature_ids=var.index).adata
    result.obsm['spatial'] = xy.copy()
    _registry.set_field(result, _registry.IMPORT, provenance)
    # Assay token for Seurat-style QC names (nCount_Spatial); see _api_utils.qc_assay.
    _registry.set_field(result, 'assay', 'Spatial')
    # Spatial functions read library_column=None from this record.
    record_library_column(result, READER_COLUMN)
    result.uns['spatial'] = {library_id: {'metadata': {'platform': platform,
        'observation_unit': unit, **coordinate}, 'images': {}, 'scalefactors': {}}}
    return result


def _image(a, spatial_dir, library_id, image_resolution):
    if image_resolution not in ('hires', 'lowres'):
        raise ValueError('image_resolution must be hires or lowres')
    with open(spatial_dir / 'scalefactors_json.json') as stream:
        scales = json.load(stream)
    if not isinstance(scales, dict):
        raise ValueError('scalefactors must be an object')
    key = f'tissue_{image_resolution}_scalef'
    scale = scales.get(key)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f'missing or invalid real scale factor {key}')
    # Retain only numeric finite vendor scalefactors, never invent spot diameter.
    for name, value in scales.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f'invalid scale factor {name}')
    from matplotlib.image import imread
    image = imread(spatial_dir / f'tissue_{image_resolution}_image.png')
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError('spatial image must be RGB or RGBA')
    entry = a.uns['spatial'][library_id]
    entry['images'][image_resolution] = image.copy()
    entry['scalefactors'] = dict(scales)
    # Pixel centers (0,0) map to full-resolution (0,0); extent describes pixel edges.
    h, w = image.shape[:2]
    entry['metadata']['image_extent_fullres'] = np.array([-.5 / scale, (w - .5) / scale,
                                                        -.5 / scale, (h - .5) / scale])
    entry['metadata']['image_resolution'] = image_resolution
    entry['metadata']['image_transform'] = 'image_xy = fullres_xy * tissue_resolution_scalef; origin upper'


def _read_10x_spatial(root, *, sample_id, library_id, platform, bin_size,
                      matrix_file, positions_file, tissue_only, load_images, image_resolution):
    if not isinstance(tissue_only, bool) or not isinstance(load_images, bool):
        raise TypeError('tissue_only and load_images must be boolean')
    root = Path(root)
    spatial_dir = root / 'spatial'
    if matrix_file is None:
        candidates = [p for p in (root / 'filtered_feature_bc_matrix.h5',
                                  root / 'filtered_feature_bc_matrix') if p.exists()]
        if len(candidates) != 1:
            raise ValueError('select matrix_file explicitly when filtered H5/MTX input is absent or ambiguous')
        matrix_path = candidates[0]
    else:
        matrix_path = Path(matrix_file)
        if not matrix_path.is_absolute():
            matrix_path = root / matrix_path
    # Shared 10x reader (load_samples conventions): Seurat feature names = symbols, IDs in
    # var['gene_ids'], Gene Expression only; spot barcodes unchanged.
    from sctidy.io.object_io import _read_10x_matrix
    matrix, features, barcodes, _ = _read_10x_matrix(matrix_path, sample_id, 'Gene Expression')
    source = ad.AnnData(matrix, obs=pd.DataFrame(index=pd.Index(barcodes)), var=features)
    _validated_ids(source.obs_names, 'matrix barcodes')
    _validated_ids(source.var_names, 'feature names')
    if positions_file is None:
        names = ['tissue_positions.parquet'] if platform == 'visium_hd' else ['tissue_positions.csv', 'tissue_positions_list.csv']
        paths = [spatial_dir / name for name in names if (spatial_dir / name).is_file()]
        if len(paths) != 1:
            raise ValueError('select positions_file explicitly; HD CSV fallback is never automatic')
        position_path = paths[0]
    else:
        position_path = Path(positions_file)
        if not position_path.is_absolute():
            position_path = root / position_path
    positions = _positions(position_path)
    if not source.obs_names.isin(positions.index).all():
        raise ValueError('positions missing matrix barcodes; alignment requires barcode IDs')
    # Position tables commonly include spots absent from the filtered matrix.
    obs = positions.loc[source.obs_names].copy()
    keep = obs['in_tissue'].eq(1).to_numpy() if tissue_only else np.ones(len(obs), dtype=bool)
    if not keep.any():
        raise ValueError('tissue filter would leave no observations')
    obs = obs.loc[keep].copy()
    coordinate = {'coordinate_unit': 'full_resolution_pixel', 'origin': 'upper_left_pixel_center',
                  'y_direction': 'down', 'bin_size': bin_size if bin_size is not None else 'unknown',
                  'bin_size_unit': 'micrometer' if bin_size is not None else 'unknown',
                  'physical_unit': 'unknown', 'coordinate_key': 'spatial'}
    lib = sample_id if library_id is None else library_id
    a = _finish(source.X[keep].copy(), obs, source.var, sample_id=sample_id,
                library_id=library_id, platform=platform, unit='square_bin' if bin_size else 'spot',
                xy=obs[['pxl_col_in_fullres', 'pxl_row_in_fullres']].to_numpy(), coordinate=coordinate,
                provenance={'format': platform, 'matrix_path': str(matrix_path.resolve()),
                    'positions_path': str(position_path.resolve()), 'tissue_only': tissue_only,
                    'excluded_by_tissue_filter': int((~keep).sum()),
                    'unused_position_barcodes': int(len(positions) - source.n_obs)})
    if load_images:
        _image(a, spatial_dir, lib, image_resolution)
    return a


@sctidy_io
@single_threaded
def read_visium(path, *, sample_id, library_id=None, tissue_only=False, matrix_file=None,
                positions_file=None, load_images=False, image_resolution='hires') -> 'sctidy_object':
    """Read one Space Ranger outs directory; keep all matrix spots by default.

    Select H5 or MTX explicitly if both exist. Images are opt-in; coordinates
    remain full-resolution pixels, never silently rescaled to a thumbnail.

    Parameters
    ----------
    path : required
        Space Ranger ``outs`` directory.
    sample_id : required
        Non-empty string without ``:``; obs names become ``<sample_id>:<barcode>``.
    library_id : default None
        Key under ``uns['spatial']`` and value of the ``library_id`` column; ``None`` uses
        ``sample_id``. Must not contain ``:``.
    tissue_only : default False
        Bool; ``True`` keeps only spots with ``in_tissue == 1``.
    matrix_file : default None
        Matrix H5 or MTX directory (relative paths are resolved under ``path``); required when
        ``filtered_feature_bc_matrix.h5`` and ``filtered_feature_bc_matrix/`` are both present or
        both absent.
    positions_file : default None
        Positions table (relative to ``path``); ``None`` uses exactly one of
        ``spatial/tissue_positions.csv`` or ``spatial/tissue_positions_list.csv``.
    load_images : default False
        Bool; ``True`` loads the tissue PNG and ``scalefactors_json.json`` into
        ``uns['spatial'][library_id]``.
    image_resolution : default 'hires'
        Image to load when ``load_images=True``: ``'hires'`` or ``'lowres'``.

    Returns
    -------
    ``sctidy_object`` with sparse raw counts in ``X`` and ``layers['counts']``, obs columns from
    the positions table plus ``original_barcode``, ``sample_id``, ``library_id``, ``platform``
    (``'visium'``), ``observation_unit`` (``'spot'``), ``obsm['spatial']``,
    ``uns['spatial'][library_id]`` (coordinate metadata, images, scalefactors), import provenance
    in ``uns['sctidy']['import']`` and the library column (``'library_id'``) in
    ``uns['sctidy']['spatial']['library_column']``, which spatial functions read for
    ``library_column=None``.

    Examples
    --------
    >>> from sctidy.io.spatial_io import read_visium
    >>> adata = read_visium('spaceranger_runs/S1/outs', sample_id='S1', tissue_only=True, load_images=True)
    """
    return _read_10x_spatial(path, sample_id=sample_id, library_id=library_id,
        platform='visium', bin_size=None, matrix_file=matrix_file, positions_file=positions_file,
        tissue_only=tissue_only, load_images=load_images, image_resolution=image_resolution)


@sctidy_io
@single_threaded
def read_visium_hd(path, *, sample_id, bin_size=None, library_id=None, tissue_only=False,
                   matrix_file=None, positions_file=None, load_images=False, image_resolution='hires') -> 'sctidy_object':
    """Read exactly one square_002um/008um/016um directory, or select from outs.

    bin_size is in micrometers. CSV fallback requires positions_file explicitly.
    Bins are not cells. No automatic resolution selection or concatenation.

    Parameters
    ----------
    path : required
        A ``square_<NNN>um`` directory, or an ``outs`` / ``binned_outputs`` directory combined with
        ``bin_size``.
    sample_id : required
        As in ``read_visium``.
    bin_size : default None
        Bin size in micrometers: ``2``, ``8`` or ``16``. Required unless ``path`` is a square
        directory, in which case it must agree with it.
    library_id : default None
        As in ``read_visium``.
    tissue_only : default False
        As in ``read_visium``.
    matrix_file : default None
        As in ``read_visium``.
    positions_file : default None
        Positions file; ``None`` uses ``spatial/tissue_positions.parquet`` (requires ``pyarrow``).
        A CSV fallback must be given explicitly.
    load_images : default False
        As in ``read_visium``.
    image_resolution : default 'hires'
        As in ``read_visium``.

    Returns
    -------
    ``sctidy_object`` with the layout of ``read_visium``, with ``platform='visium_hd'``,
    ``observation_unit='square_bin'`` and ``bin_size`` (micrometer) in the coordinate metadata.

    Examples
    --------
    >>> from sctidy.io.spatial_io import read_visium_hd
    >>> adata = read_visium_hd('spaceranger_runs/S1/outs', sample_id='S1', bin_size=8)
    """
    root = Path(path)
    match = re.fullmatch(r'square_(002|008|016)um', root.name)
    if bin_size is not None and (isinstance(bin_size, bool) or bin_size not in (2, 8, 16)):
        raise ValueError('HD bin_size must be 2, 8 or 16 micrometers')
    if match:
        selected = int(match.group(1))
        if bin_size is not None and bin_size != selected:
            raise ValueError('bin_size conflicts with selected HD directory')
    else:
        if bin_size is None:
            raise ValueError('HD requires one explicit square directory or bin_size')
        selected = int(bin_size)
        root = (root if root.name == 'binned_outputs' else root / 'binned_outputs') / f'square_{selected:03d}um'
    if not root.is_dir():
        raise FileNotFoundError(root)
    return _read_10x_spatial(root, sample_id=sample_id, library_id=library_id,
        platform='visium_hd', bin_size=selected, matrix_file=matrix_file, positions_file=positions_file,
        tissue_only=tissue_only, load_images=load_images, image_resolution=image_resolution)


# --- Stereo-seq (SAW) square-bin readers -------------------------------------
#
# Coordinate frame. SAW 8.3.0 geftools stores GEM ``x``/``y`` and GEF
# ``geneExp/bin1/expression`` x/y relative to a declared offset: GEM headers
# ``#OffsetX``/``#OffsetY`` and the GEF bin1 expression attributes ``minX``/
# ``minY``. A geftools round trip (``saw convert gem2gef`` then ``gef2gem``)
# writes ``#OffsetX`` to ``minX`` and back with x/y unchanged, while ``maxX``
# remains the stored maximum (it can be smaller than ``minX``). scTidy therefore
# bins absolute lattice coordinates ``x + offset_x`` / ``y + offset_y`` and
# records both offsets. Real SAW outputs observed so far use offset 0.
_GEM_COUNT_COLUMNS = ('MIDCount', 'MIDCounts', 'UMICount')
_CELL_COLUMNS = {'cell_id', 'CellID', 'label'}
_EXACT_INT = 2**53 - 1
_GEF_BLOCK_ROWS = 1 << 23


def _stereo_options(bin_size, lattice_pitch, lattice_pitch_unit, origin, y_direction):
    if isinstance(bin_size, bool) or not isinstance(bin_size, (int, np.integer)) or bin_size < 1:
        raise ValueError('bin_size must be a positive integer in lattice steps')
    if y_direction not in ('unknown', 'up', 'down'):
        raise ValueError('y_direction must be unknown, up or down')
    if not isinstance(origin, str) or not origin.strip():
        raise ValueError('origin must be an explicit nonempty description or unknown')
    if (lattice_pitch is None) != (lattice_pitch_unit is None):
        raise ValueError('lattice_pitch and lattice_pitch_unit must be declared together')
    if lattice_pitch is not None:
        if isinstance(lattice_pitch, bool) or not isinstance(lattice_pitch, (int, float)) or not np.isfinite(lattice_pitch) or lattice_pitch <= 0:
            raise ValueError('lattice_pitch must be positive and finite')
        if not isinstance(lattice_pitch_unit, str) or not lattice_pitch_unit.strip():
            raise ValueError('lattice_pitch_unit must be nonempty')
    return int(bin_size)


def _exact_integers(values, name, *, counts=False):
    """Validate one numeric column as finite exact integers; return int64."""
    values = np.asarray(values)
    if values.dtype.kind not in 'iuf':
        if values.dtype.kind == 'b':
            raise TypeError(f'{name} must be numeric, not boolean')
        values = pd.to_numeric(pd.Series(values, copy=False), errors='raise').to_numpy()
        if values.dtype.kind not in 'iuf':
            raise TypeError(f'{name} must be numeric')
    if counts:
        _validate_count_values(values)
    if values.dtype.kind == 'f' and (not np.isfinite(values).all() or (values != np.floor(values)).any()):
        raise ValueError(f'{name} must contain finite exact integers within +/- (2**53-1)')
    if values.size and (values.max() > _EXACT_INT or values.min() < -_EXACT_INT):
        raise ValueError(f'{name} must contain finite exact integers within +/- (2**53-1)')
    return values.astype(np.int64, copy=False)


def _checked_total(counts):
    """Exact int64-safe total of nonnegative counts, without Python per-row loops."""
    if not counts.size:
        return 0
    peak = int(counts.max())
    limit = np.iinfo(np.int64).max
    if peak == 0:
        return 0
    step = max(1, limit // peak)
    total = sum(int(counts[i:i + step].sum(dtype=np.int64)) for i in range(0, counts.size, step))
    if total > limit:
        raise ValueError('molecule total exceeds safe int64 aggregation range')
    return total


def _offset_value(value, name):
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode('utf-8')
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError(f'{name} must be one integer')
        value = value.reshape(-1)[0]
    if isinstance(value, str):
        if not re.fullmatch(r'[+-]?\d+', value.strip()):
            raise ValueError(f'{name} must be an integer, got {value!r}')
        value = int(value.strip())
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f'{name} must be an integer')
    value = int(value)
    if abs(value) > _EXACT_INT:
        raise ValueError(f'{name} must be within +/- (2**53-1)')
    return value


def _gene_axis(ids, name_codes, name_values, row_codes):
    """Sort unique gene IDs, remap row codes and resolve one optional name per ID.

    ``ids`` are unique gene IDs indexed by ``row_codes``; ``name_codes``/``name_values``
    are deduplicated (gene code, nonmissing name) pairs or None when the source
    has no geneName field.
    """
    order = sorted(range(len(ids)), key=ids.__getitem__)
    rank = np.empty(len(ids), dtype=np.int64)
    rank[np.asarray(order, dtype=np.int64)] = np.arange(len(ids), dtype=np.int64)
    columns = rank[row_codes]
    var = pd.DataFrame(index=pd.Index([ids[i] for i in order], name=None))
    if name_codes is not None:
        # Missing names are None, as produced by the previous pandas groupby path.
        names = [None] * len(ids)
        for code, name in zip(np.asarray(name_codes).tolist(), name_values):
            current = names[code]
            if current is not None and current != name:
                raise ValueError('conflicting geneName values for one geneID')
            names[code] = name
        var['gene_name'] = pd.Series([names[i] for i in order], index=var.index, dtype=object)
    return columns, var


def _square_bins(x, y, counts, columns, n_genes, bin_size):
    """Aggregate absolute lattice molecules into sorted (bin_x, bin_y) square bins."""
    bx = np.floor_divide(x, bin_size)
    by = np.floor_divide(y, bin_size)
    x0, y0 = int(bx.min()), int(by.min())
    span_x, span_y = int(bx.max()) - x0 + 1, int(by.max()) - y0 + 1
    if span_x * span_y < np.iinfo(np.int64).max:
        key = (bx - x0) * span_y + (by - y0)
        del bx, by
        rows, unique = pd.factorize(key, sort=True)
        del key
        bin_x = unique // span_y + x0
        bin_y = unique % span_y + y0
    else:  # pragma: no cover - only for lattices wider than int64 keys
        index = pd.MultiIndex.from_arrays([bx, by])
        rows, unique = pd.factorize(index, sort=True)
        bin_x = np.asarray(unique.get_level_values(0), dtype=np.int64)
        bin_y = np.asarray(unique.get_level_values(1), dtype=np.int64)
    matrix = sparse.coo_matrix((counts, (rows, columns)), shape=(len(bin_x), n_genes),
                               dtype=np.int64).tocsr()
    return matrix, np.asarray(bin_x, dtype=np.int64), np.asarray(bin_y, dtype=np.int64)


def _gem_header(path):
    opener = gzip.open if str(path).lower().endswith('.gz') else open
    meta, comments, header = {}, 0, None
    with opener(path, 'rt', newline='') as stream:
        for line in stream:
            if line.startswith('#'):
                comments += 1
                body = line[1:].rstrip('\r\n')
                if '=' in body:
                    key, value = body.split('=', 1)
                    meta[key.strip()] = value.strip()
                continue
            header = next(csv.reader([line.rstrip('\r\n')], delimiter='\t'), [])
            break
    if not header:
        raise ValueError('empty table')
    if len(set(header)) != len(header) or any(not h.strip() for h in header):
        raise ValueError('duplicate or empty table headers')
    return meta, comments, header


def _read_gem(path):
    meta, comments, header = _gem_header(path)
    if set(header).intersection(_CELL_COLUMNS) or meta.get('BinType', 'Bin') != 'Bin':
        raise NotImplementedError('cell-segmented GEM input is not implemented; use molecule tables')
    if meta.get('BinSize', '1') != '1':
        raise NotImplementedError(f"only bin1 molecule GEM is implemented; header BinSize={meta['BinSize']!r}")
    count_columns = [c for c in _GEM_COUNT_COLUMNS if c in header]
    if not {'geneID', 'x', 'y'}.issubset(header) or len(count_columns) != 1:
        raise ValueError('GEM requires geneID/x/y and exactly one MIDCount, MIDCounts or UMICount')
    count_column = count_columns[0]
    offset_x = _offset_value(meta['OffsetX'], 'GEM #OffsetX') if 'OffsetX' in meta else 0
    offset_y = _offset_value(meta['OffsetY'], 'GEM #OffsetY') if 'OffsetY' in meta else 0
    dtype = {'geneID': 'category'}
    if 'geneName' in header:
        dtype['geneName'] = 'category'
    # Literal NA stays an identifier; empty fields become missing and are then
    # rejected except in geneName. Short rows surface as missing trailing fields.
    frame = pd.read_csv(path, sep='\t', header=None, names=header, skiprows=comments + 1,
                        dtype=dtype, keep_default_na=False, na_values={c: [''] for c in header},
                        skip_blank_lines=False, engine='c', on_bad_lines='error',
                        compression='gzip' if str(path).lower().endswith('.gz') else None)
    if frame.empty:
        raise ValueError('empty table or malformed table row width')
    if header[-1] != 'geneName' and frame[header[-1]].isna().any():
        raise ValueError('empty table or malformed table row width')
    genes = frame.pop('geneID')
    codes = genes.cat.codes.to_numpy()
    categories = genes.cat.categories
    if (codes < 0).any() or (pd.Index(categories).astype(str).str.strip() == '').any():
        raise ValueError('geneID must be nonempty')
    del genes
    arrays = {}
    for column in ('x', 'y', count_column):
        arrays[column] = _exact_integers(frame.pop(column).to_numpy(), column, counts=column == count_column)
    name_codes = name_values = None
    if 'geneName' in frame:
        names = frame.pop('geneName')
        ncodes = names.cat.codes.to_numpy()
        keep = ncodes >= 0
        n_names = max(len(names.cat.categories), 1)
        pairs = pd.unique(codes[keep].astype(np.int64) * n_names + ncodes[keep])
        name_codes = pairs // n_names
        name_values = [names.cat.categories[i] for i in (pairs % n_names).tolist()]
        del names, ncodes, keep
    del frame
    ids = [str(v) for v in categories]
    columns, var = _gene_axis(ids, name_codes, name_values, codes)
    return dict(x=arrays['x'], y=arrays['y'], counts=arrays[count_column], columns=columns,
                var=var, offset_x=offset_x, offset_y=offset_y,
                provenance={'format': 'stereoseq-gem', 'count_column': count_column,
                            'gem_header': dict(meta)})


def _attr_text(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[0] if value.size else ''
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode('utf-8')
    return str(value)


def _read_gef(path):
    import h5py  # anndata dependency; imported lazily like other optional readers
    with h5py.File(path, 'r') as handle:
        bin_type = _attr_text(handle.attrs.get('bin_type'))
        if 'cellBin' in handle or (bin_type is not None and bin_type.strip().lower() != 'bin'):
            raise NotImplementedError('cell-bin GEF (cellBin/CellBin) is not implemented; read the '
                                      'square-bin raw or tissue GEF instead')
        group = handle.get('geneExp/bin1')
        if group is None or 'gene' not in group or 'expression' not in group:
            raise ValueError('GEF lacks geneExp/bin1 gene and expression datasets')
        expression, gene_table = group['expression'], group['gene']
        efields, gfields = expression.dtype.names or (), gene_table.dtype.names or ()
        if not {'x', 'y', 'count'}.issubset(efields):
            raise ValueError('GEF bin1 expression requires x, y and count fields')
        if 'geneID' not in gfields:
            raise NotImplementedError('GEF without geneID (pre-version-4 gene table) is not implemented')
        if not {'offset', 'count'}.issubset(gfields):
            raise ValueError('GEF bin1 gene table requires offset and count fields')
        attrs = expression.attrs
        offset_x = _offset_value(attrs['minX'], 'GEF minX') if 'minX' in attrs else 0
        offset_y = _offset_value(attrs['minY'], 'GEF minY') if 'minY' in attrs else 0
        genes = gene_table[...]
        n_rows = expression.shape[0]
        kinds = {f: expression.dtype.fields[f][0] for f in ('x', 'y', 'count')}
        x = np.empty(n_rows, dtype=kinds['x']); y = np.empty(n_rows, dtype=kinds['y'])
        counts = np.empty(n_rows, dtype=kinds['count'])
        for start in range(0, n_rows, _GEF_BLOCK_ROWS):
            block = expression[start:start + _GEF_BLOCK_ROWS]
            stop = start + len(block)
            x[start:stop], y[start:stop], counts[start:stop] = block['x'], block['y'], block['count']
            del block
        provenance = {'format': 'stereoseq-gef', 'count_column': 'count', 'dataset': 'geneExp/bin1',
                      'gef_version': _attr_text(handle.attrs.get('version')), 'bin_type': bin_type,
                      'omics': _attr_text(handle.attrs.get('omics')), 'sn': _attr_text(handle.attrs.get('sn')),
                      'resolution': _attr_text(attrs.get('resolution')),
                      'resolution_note': 'GEF attribute recorded as stored; unit not declared in the file'}
    starts = genes['offset'].astype(np.int64)
    sizes = genes['count'].astype(np.int64)
    if (sizes < 0).any() or (starts < 0).any():
        raise ValueError('GEF gene offset/count must be nonnegative')
    order = np.lexsort((sizes, starts))
    s_start, s_size = starts[order], sizes[order]
    if n_rows and (s_start[0] != 0 or (s_start[1:] != s_start[:-1] + s_size[:-1]).any()
                   or s_start[-1] + s_size[-1] != n_rows):
        raise ValueError('GEF gene offset/count ranges must partition the expression rows')
    if not n_rows or sizes.sum() != n_rows:
        raise ValueError('empty table or GEF gene counts do not match expression rows')
    entry_per_row = np.repeat(order, s_size)
    used = sizes > 0
    raw_ids = [v.decode('utf-8') if isinstance(v, bytes) else str(v) for v in genes['geneID'].tolist()]
    if any(not raw_ids[i].strip() for i in np.flatnonzero(used).tolist()):
        raise ValueError('geneID must be nonempty')
    entry_codes, unique_ids = pd.factorize(pd.Index(raw_ids, dtype=object))
    ids = [str(v) for v in unique_ids]
    name_codes = name_values = None
    if 'geneName' in gfields:
        pairs = {}
        for i in np.flatnonzero(used).tolist():
            name = genes['geneName'][i]
            name = name.decode('utf-8') if isinstance(name, bytes) else str(name)
            if name != '':
                pairs.setdefault((int(entry_codes[i]), name), None)
        name_codes = np.asarray([k[0] for k in pairs], dtype=np.int64)
        name_values = [k[1] for k in pairs]
    row_codes = entry_codes[entry_per_row]
    del entry_per_row
    # Restrict the var axis to IDs that own at least one expression row (as in GEM).
    present = np.zeros(len(ids), dtype=bool)
    present[entry_codes[used]] = True
    if not present.all():
        remap = np.cumsum(present) - 1
        row_codes = remap[row_codes]
        if name_codes is not None:
            keep = present[name_codes]
            name_values = [v for v, k in zip(name_values, keep.tolist()) if k]
            name_codes = remap[name_codes[keep]]
        ids = [v for v, k in zip(ids, present.tolist()) if k]
    columns, var = _gene_axis(ids, name_codes, name_values, row_codes)
    return dict(x=_exact_integers(x, 'x'), y=_exact_integers(y, 'y'),
                counts=_exact_integers(counts, 'count', counts=True), columns=columns, var=var,
                offset_x=offset_x, offset_y=offset_y, provenance=provenance)


def _seurat_feature_names(var):
    """Stereo-seq var with the load_samples feature names: geneName (missing -> geneID) made unique
    with R ``make.unique`` and ``_`` -> ``-``; the IDs move to ``var['gene_ids']``."""
    from sctidy.io.object_io import _r_make_unique
    ids = [str(i) for i in var.index]
    names = var['gene_name'].tolist() if 'gene_name' in var else [None] * len(ids)
    symbols = [i if n is None or (isinstance(n, float) and np.isnan(n)) or not str(n).strip() else str(n)
               for n, i in zip(names, ids)]
    symbols = [x.replace('_', '-') for x in _r_make_unique(symbols)]
    if len(set(symbols)) != len(symbols):
        raise ValueError('feature names are not unique after replacing "_" by "-"')
    out = var.copy(deep=True)
    out.insert(0, 'gene_ids', ids)
    out.index = pd.Index(symbols, name=None)
    return out


def _finish_square_bins(matrix, bin_x, bin_y, var, *, sample_id, library_id, bin_size,
                        coordinate, provenance):
    """Build the same AnnData layout as ``_finish`` for integer-derived, unique bin IDs.

    Bin IDs are generated from unique integer pairs, so the per-ID Python
    validation of ``create_sc_object`` is skipped to keep bin1 imports with tens
    of millions of bins tractable.
    """
    sample_id = _text(sample_id, 'sample_id')
    library_id = sample_id if library_id is None else _text(library_id, 'library_id')
    original = [f'{bx}_{by}' for bx, by in zip(bin_x.tolist(), bin_y.tolist())]
    prefix = f'{sample_id}:'
    index = pd.Index([prefix + b for b in original])
    obs = pd.DataFrame({'bin_x': bin_x, 'bin_y': bin_y}, index=index)
    obs['original_barcode'] = pd.Index(original).to_numpy(copy=True)
    del original
    for column, value in (('sample_id', sample_id), ('library_id', library_id),
                          ('platform', 'stereoseq'), ('observation_unit', 'square_bin')):
        obs[column] = value
    xy = np.column_stack([bin_x, bin_y]).astype(float) * bin_size
    if not np.isfinite(xy).all():
        raise ValueError('spatial coordinates must be finite x,y for every observation')
    var = _seurat_feature_names(var)
    result = ad.AnnData(X=matrix, obs=obs, var=var)
    result.layers['counts'] = matrix.copy()
    result.obsm['spatial'] = xy
    _registry.update_root(result, {_registry.SOURCES: {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'}},
                                   _registry.DEFAULTS: {'source': 'layer:counts'},
                                   'schema_version': _registry.SCHEMA_VERSION,
                                   _registry.IMPORT: provenance, 'assay': 'Spatial'})
    record_library_column(result, READER_COLUMN)
    result.uns['spatial'] = {library_id: {'metadata': {'platform': 'stereoseq',
        'observation_unit': 'square_bin', **coordinate}, 'images': {}, 'scalefactors': {}}}
    return result


@sctidy_io
@single_threaded
def read_stereoseq(path, *, sample_id, bin_size, library_id=None, lattice_pitch=None,
                   lattice_pitch_unit=None, origin='unknown', y_direction='unknown') -> 'sctidy_object':
    """Aggregate a Stereo-seq square-bin GEF or molecule GEM[.gz] into sparse integer bins.

    Inputs: SAW 8 square-bin GEF (``*.raw.gef``/``*.tissue.gef``/``*.gef``;
    ``geneExp/bin1`` is read and re-binned) or a bin1 molecule GEM[.gz]
    (GEMv0.1/v0.2; one of MIDCount/MIDCounts/UMICount). Cell-bin GEF and
    cell-segmented GEM raise NotImplementedError.

    Coordinates are absolute lattice steps: file x/y plus the declared offset
    (GEM ``#OffsetX``/``#OffsetY``; GEF bin1 ``minX``/``minY``; 0 when absent).
    ``bin_size`` is an integer number of lattice steps; obs are
    ``floor(absolute/bin_size)`` bins sorted by (bin_x, bin_y), obsm spatial
    holds bin lower edges (bin index * bin_size), and var is sorted by geneID
    with optional ``gene_name``. A GEF and its geftools GEM export therefore
    yield identical X, obs/var names, gene_name and spatial coordinates.
    Physical pitch is never inferred; declare ``lattice_pitch`` explicitly.

    Parameters
    ----------
    path : required
        ``.gef``, ``.gem`` or ``.gem.gz`` file.
    sample_id : required
        Non-empty string without ``:``; obs names become ``<sample_id>:<bin_x>_<bin_y>``.
    bin_size : required
        Positive integer bin size in lattice steps.
    library_id : default None
        Key under ``uns['spatial']``; ``None`` uses ``sample_id``.
    lattice_pitch : default None
        Optional positive physical distance of one lattice step; must be given together with
        ``lattice_pitch_unit``. Physical pitch is never inferred.
    lattice_pitch_unit : default None
        Non-empty unit string for ``lattice_pitch``.
    origin : default 'unknown'
        Non-empty description of the coordinate origin, recorded in the metadata.
    y_direction : default 'unknown'
        ``'unknown'``, ``'up'`` or ``'down'``, recorded in the metadata.

    Returns
    -------
    ``sctidy_object`` with sparse integer counts in ``X`` and ``layers['counts']``, obs columns
    ``bin_x``, ``bin_y``, ``original_barcode``, ``sample_id``, ``library_id``, ``platform``
    (``'stereoseq'``), ``observation_unit`` (``'square_bin'``), var sorted by gene ID, named as in
    ``load_samples`` (``gene_name``, a missing name replaced by the ID, made unique with R
    ``make.unique``, ``_`` -> ``-``) with the IDs in ``gene_ids`` and the original ``gene_name``
    kept, ``obsm['spatial']`` (bin lower edges, bin index x ``bin_size``), coordinate metadata
    (offsets, units, and ``physical_bin_size`` when a pitch is declared) in
    ``uns['spatial'][library_id]``, provenance in ``uns['sctidy']['import']``, and the library
    column (``'library_id'``) in ``uns['sctidy']['spatial']['library_column']``, which spatial
    functions read for ``library_column=None``.

    Examples
    --------
    >>> from sctidy.io.spatial_io import read_stereoseq
    >>> adata = read_stereoseq('C04042E3.tissue.gef', sample_id='S1', bin_size=50, lattice_pitch=500, lattice_pitch_unit='nm')
    """
    path = Path(path)
    lower = str(path).lower()
    if lower.endswith('.gef'):
        kind = 'gef'
    elif lower.endswith(('.gem', '.gem.gz')):
        kind = 'gem'
    else:
        raise NotImplementedError('only Stereo-seq square-bin GEF and molecule GEM[.gz] are implemented')
    bin_size = _stereo_options(bin_size, lattice_pitch, lattice_pitch_unit, origin, y_direction)
    data = _read_gef(path) if kind == 'gef' else _read_gem(path)
    x = data['x'] + data['offset_x']
    y = data['y'] + data['offset_y']
    if x.size and (np.abs(x).max() > _EXACT_INT or np.abs(y).max() > _EXACT_INT):
        raise ValueError('absolute coordinates must stay within +/- (2**53-1)')
    counts = data['counts']
    _checked_total(counts)
    matrix, bin_x, bin_y = _square_bins(x, y, counts, data['columns'], len(data['var']), bin_size)
    del x, y, counts, data['x'], data['y'], data['counts'], data['columns']
    coordinate = {'coordinate_key': 'spatial', 'coordinate_unit': 'lattice_step',
                  'origin': origin, 'y_direction': y_direction, 'bin_anchor': 'lower_edge',
                  'bin_size': bin_size, 'bin_size_unit': 'lattice_step',
                  'physical_unit': lattice_pitch_unit if lattice_pitch is not None else 'unknown',
                  'coordinate_frame': 'absolute lattice: file x/y plus declared offset',
                  'offset_x': data['offset_x'], 'offset_y': data['offset_y']}
    if lattice_pitch is not None:
        coordinate['lattice_pitch'] = float(lattice_pitch)
        coordinate['physical_bin_size'] = float(lattice_pitch * bin_size)
    provenance = {**data['provenance'], 'path': str(path.resolve()),
                  'offset_x': data['offset_x'], 'offset_y': data['offset_y'],
                  'aggregation': 'floor((x+offset_x)/bin_size),floor((y+offset_y)/bin_size)'}
    return _finish_square_bins(matrix, bin_x, bin_y, data['var'], sample_id=sample_id,
                               library_id=library_id, bin_size=bin_size, coordinate=coordinate,
                               provenance=provenance)
