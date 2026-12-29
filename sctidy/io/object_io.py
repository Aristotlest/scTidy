"""Explicit readers for AnnData, 10x, and named delimited expression tables."""
from pathlib import Path
import csv
import re
import gzip
import warnings
import anndata as ad
import numpy as np
import pandas as pd
from scipy import io, sparse
from sctidy.core.tidy_object import sctidy_object
from sctidy._utils.tidy_table import _copy_metadata, _duplicate_names
from sctidy._utils._matrix import _dense_values
from sctidy.core._threads import single_threaded
from sctidy.core._species import record_species, resolve_species
# Public re-exports: column renaming applied by the readers (rename_columns=True).
from sctidy.core.column_names import (  # noqa: F401
    standardize_column_names,
    ColumnsRenamedWarning,
    _rename_read,
    _rename_reads,
)
from sctidy.core._boundary import sctidy_io
from sctidy.core import _registry
from sctidy.core._idents import record_default_sample
from sctidy.core import _workflow
from sctidy.core._api_utils import data_type_of as _data_type_of
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES as _SKIP_PACKAGE_FRAMES
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from sctidy.core.tidy_dict import sctidy_dict




_SEURAT_DEFAULTS = {'counts_layer': 'counts', 'data_layer': None, 'scale_layer': None,
                    'x': 'counts', 'reductions': True, 'feature_policy': 'strict'}


def _seurat_options(assay, counts_layer, data_layer, scale_layer, x, reductions, timeout, feature_policy):
    for name, value in (('assay', assay), ('counts_layer', counts_layer)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise TypeError(f'{name} must be a nonempty string or None')
    # data_layer/scale_layer: None = the standard layer when present, False = skip, str = exact layer.
    for name, value in (('data_layer', data_layer), ('scale_layer', scale_layer)):
        if value is not None and value is not False and (not isinstance(value, str) or not value.strip()):
            raise TypeError(f'{name} must be None, False or a nonempty layer name')
    if counts_layer is None:
        raise ValueError('counts_layer is required; counts cannot be fabricated')
    if x not in ('counts', 'data', 'scale'):
        raise ValueError('x must be counts, data, or scale')
    if (x == 'data' and data_layer is False) or (x == 'scale' and scale_layer is False):
        raise ValueError('x cannot use a skipped data_layer/scale_layer')
    selected = [v for v in (counts_layer, data_layer, scale_layer) if isinstance(v, str)]
    if len(set(selected)) != len(selected):
        raise ValueError('counts/data/scale must select distinct layers')
    if not isinstance(reductions, bool):
        raise TypeError('reductions must be boolean')
    _check_timeout(timeout)
    if feature_policy not in ('strict', 'union'):
        raise ValueError('feature_policy must be strict or union')
    return {'counts': counts_layer, 'data': data_layer, 'scale': scale_layer,
            'x': x, 'reductions': reductions, 'feature_policy': feature_policy}


def _check_timeout(timeout):
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not np.isfinite(timeout) or timeout <= 0:
        raise ValueError('timeout must be positive and finite')


def _r_options(assay, timeout, **seurat):
    """Seurat options for the R bridge; ``explicit`` lists Seurat-only arguments
    the caller set (None means "Seurat default"), which R rejects for
    non-Seurat objects."""
    explicit = [name for name, value in seurat.items() if value is not None]
    values = {name: (_SEURAT_DEFAULTS[name] if value is None else value) for name, value in seurat.items()}
    options = _seurat_options(assay, timeout=timeout, **values)
    options['explicit'] = explicit
    return options


def _import_workflow(result, workflow):
    """Store the workflow profile of a freshly read object; return a warning line or None.

    ``workflow`` given: stored as passed. Otherwise :func:`_workflow.infer_workflow`
    decides from the object's processing results; a profile saved with the object
    is kept as is. The choice and its evidence go to ``uns['sctidy']['import']['workflow']``.
    """
    adata = getattr(result, 'adata', result)
    if _data_type_of(adata) == 'bulk':
        return None
    if workflow is not None:
        name, source, evidence = workflow, 'argument', 'workflow= passed to the reader'
    else:
        name, source, evidence = _workflow.infer_workflow(adata)
        if source in ('stored', 'none'):
            return None
    root = _registry.root(adata)
    updates = {}
    if name is not None:
        defaults = root.get(_registry.DEFAULTS)
        updates[_registry.DEFAULTS] = dict(defaults if isinstance(defaults, dict) else {}, workflow=name)
    record = root.get(_registry.IMPORT)
    updates[_registry.IMPORT] = dict(record if isinstance(record, dict) else {},
                                     workflow={'workflow': 'none' if name is None else name, 'source': source,
                                               'evidence': evidence})
    _registry.update_root(adata, updates)
    if source == 'conflict':
        return f'no workflow set: Seurat and Scanpy results both found ({evidence})'
    if source == 'invalid':
        return evidence + '; routed calls raise until set_workflow chooses one'
    if source == 'argument':
        return None
    return f'workflow {name!r} from {evidence}'


def _warn_workflows(lines, reader):
    """One UserWarning for the workflow lines of a read (``{label: line}``; label None for one object)."""
    lines = {k: v for k, v in lines.items() if v is not None}
    if not lines:
        return
    body = [line if label is None else f'{label}: {line}' for label, line in lines.items()]
    warnings.warn(f'{reader}: ' + '\n'.join(body) + '\nRoute arguments left None follow the workflow; '
                  "pass workflow= to the reader or call set_workflow to choose another "
                  "('sctidy', 'seurat_default' or 'scanpy_default').",
                  UserWarning, skip_file_prefixes=_SKIP_PACKAGE_FRAMES)


@sctidy_io
@single_threaded
def read_sc_objects(paths, *, object_names=None, assay=None, counts_layer='counts',
                    data_layer=None, scale_layer=None, x='counts', reductions=True,
                    feature_policy='strict', rscript=None, timeout=120, rename_columns=True,
                    workflow=None) -> 'sctidy_dict':
    """Read trusted Seurat collections sequentially into one dict of independent objects.

    A single path uses internal object names (a single RDS uses its file stem).
    A mapping supplies file aliases; a sequence uses unique file stems. For these
    multi-file forms, collection keys are ``alias::object`` and single RDS keys
    are ``alias``. Names containing ``::`` are rejected to avoid ambiguity.
    object_names selects exact final keys, in requested order. Any failure raises;
    no partial dictionary is returned. No merge, layer splitting or saving occurs.
    R must deserialize each source container, but only one selected object is
    exported/converted at a time. The returned dictionary still resides in memory.
    Embeddings and missing-UMAP warnings follow the Seurat defaults of
    ``read_sc_object``; each missing-UMAP warning/report identifies the source
    file and object. Every selected object must be a Seurat object.
    ``rename_columns=True`` (default) renames metadata columns to scTidy names
    as in ``read_sc_object``, with one ColumnsRenamedWarning for the whole read;
    ``rename_columns=False`` applies only ``'.'`` -> ``'_'`` as there.

    Parameters
    ----------
    paths : required
        A single path (keys are internal object names; a single-object RDS uses the file stem), a
        mapping alias -> path, or a sequence of paths (aliases are unique file stems). Multi-file
        keys are ``alias::object`` (single-object files use ``alias``). Names containing ``::`` are
        rejected.
    object_names : default None
        Exact output keys to import, in the requested order; ``None`` imports all.
    assay : default None
        Seurat assay to read; ``None`` uses the object's default assay.
    counts_layer : default 'counts'
        Required Seurat layer holding raw counts. When the counts layer (Seurat, or a
        SingleCellExperiment ``counts`` assay) holds log-normalized values instead of integers, as
        written by Seurat LogNormalize (``log(1 + counts / total * scale factor)``) or the same
        with log2 or log10, the raw counts are reconstructed exactly and a warning says so: each
        cell's smallest nonzero value is taken as a count of 1, and the base is used only when all
        value ratios are integers and every cell gives the same scale factor. ``layers['data']``
        then becomes LogNormalize of the reconstructed counts, ``obs['nCount_<assay>']`` their
        totals (former values in ``nCount_<assay>_stored``), and the check results go to
        ``uns['sctidy']['import']['counts_reconstructed']``. Other non-integer counts raise.
    data_layer : default None
        Seurat normalized layer: ``None`` imports ``'data'`` when present, ``False`` skips it, a
        name selects that layer. As in ``read_sc_object``.
    scale_layer : default None
        Seurat scaled layer: ``None`` imports ``'scale.data'`` when present, ``False`` skips it, a
        name selects that layer. As in ``read_sc_object``.
    x : default 'counts'
        Which imported layer becomes ``X``: ``'counts'``, ``'data'`` or ``'scale'``.
    reductions : default True
        Bool; import Seurat reductions (a missing ``'umap'`` reduction warns), as in
        ``read_sc_object``.
    feature_policy : default 'strict'
        Handling of split count layers: ``'strict'`` or ``'union'``.
    rscript : default None
        Rscript path; ``None`` searches ``$SCTIDY_RSCRIPT``, ``$R_HOME/bin/Rscript``, an Rscript
        next to the running Python, then ``PATH``.
    timeout : default 120
        Positive finite timeout in seconds for each R call.
    rename_columns : default True
        Bool; rename metadata columns to scTidy names as in ``read_sc_object`` (one
        ``ColumnsRenamedWarning`` for the whole read); ``False`` applies only ``'.'`` -> ``'_'``.
    workflow : default None
        Workflow profile for every read object, as in ``read_sc_object`` (one warning for the whole
        read).

    Returns
    -------
    ``dict`` mapping output key -> ``sctidy_object``; each object records its batch selection in
    ``uns['sctidy']['import']['batch_selection']``.

    Examples
    --------
    >>> from sctidy.io.object_io import read_sc_objects
    >>> objects = read_sc_objects({'ctrl': 'ctrl.rds', 'treated': 'treated.rds'}, data_layer='data')
    """
    from collections.abc import Mapping, Sequence
    if workflow is not None:
        _workflow.check_workflow(workflow)
    from sctidy.io.r_object_bridge import _seurat_batch_catalog, _read_r_adata
    options = _seurat_options(assay, counts_layer, data_layer, scale_layer, x, reductions, timeout, feature_policy)
    single = isinstance(paths, (str, Path))
    if single:
        files = [(Path(paths).stem, Path(paths))]
    elif isinstance(paths, Mapping):
        files = [(name, Path(path)) for name, path in paths.items()]
    elif isinstance(paths, Sequence) and not isinstance(paths, (str, bytes)):
        files = [(Path(path).stem, Path(path)) for path in paths]
    else:
        raise TypeError('paths must be a path, name-to-path mapping, or path sequence')
    if not files:
        raise ValueError('paths must not be empty')
    aliases = _validated_ids([name for name, _ in files], 'file names')
    if any('::' in name for name in aliases):
        raise ValueError('file names must not contain namespace separator ::')
    requested = None if object_names is None else _validated_ids(object_names, 'object_names').tolist()
    catalog = {}
    for alias, path in files:
        try:
            info = _seurat_batch_catalog(path, rscript=rscript, timeout=timeout)
            for name in info['names']:
                if '::' in name:
                    raise ValueError('object names must not contain namespace separator ::')
                key = alias if info['single'] else (name if single else alias + '::' + name)
                if key in catalog:
                    raise ValueError(f'ambiguous output key {key!r}')
                catalog[key] = (path, name, info)
        except Exception as exc:
            raise RuntimeError(f'Seurat batch catalog failed for file {str(path)!r}: {exc}') from exc
    selected = list(catalog) if requested is None else requested
    missing = [name for name in selected if name not in catalog]
    if missing:
        raise ValueError(f'object_names not found: {missing!r}; available: {list(catalog)!r}')
    result = {}
    for key in selected:
        path, name, info = catalog[key]
        try:
            a = _read_r_adata(path, assay=assay, rscript=rscript, timeout=timeout,
                              seurat_options=options, batch_object=name)
            _registry.set_field(a, 'batch_selection', {
                'key': key, 'available': info['names'], 'ignored': info['ignored'],
                'selected': list(dict.fromkeys(catalog[k][1] for k in selected
                                                if catalog[k][0] == path))}, section=_registry.IMPORT)
            result[key] = sctidy_object(a)
        except Exception as exc:
            raise RuntimeError(f'Seurat batch import failed for file {str(path)!r}, object {name!r} '
                               f'(key {key!r}): {exc}') from exc
    _warn_workflows({key: _import_workflow(obj, workflow) for key, obj in result.items()},
                    'read_sc_objects')
    return _rename_reads(result, rename_columns)


def _validated_ids(values, label):
    if isinstance(values, (str, bytes)):
        raise ValueError(f'{label} must be a sequence of IDs')
    try:
        ids = list(values)
    except TypeError as exc:
        raise ValueError(f'{label} must be a sequence of IDs') from exc
    if not ids or any(not isinstance(x, str) or not x.strip() for x in ids):
        raise ValueError(f'{label} must contain nonempty, nonmissing string IDs')
    if len(set(ids)) != len(ids):
        raise ValueError(f'{label} must be unique')
    return pd.Index(ids)

def _validate_count_values(values):
    values = np.asarray(values)
    if values.dtype.kind not in 'iuIf':
        raise TypeError('counts must be real numeric values (not boolean)')
    if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.floor(values)).all():
        raise ValueError('counts must be finite nonnegative integers')

def _counts_matrix(counts):
    if isinstance(counts, ad.AnnData):
        raise TypeError('counts must be a two-dimensional numeric matrix')
    if sparse.issparse(counts):
        if counts.ndim != 2:
            raise TypeError('counts must be a two-dimensional real numeric sparse matrix')
        source = counts.copy()
        coo = source.tocoo(copy=False)
        if coo.dtype.kind not in 'iuIf':
            raise TypeError('counts must be a two-dimensional real numeric sparse matrix')
        if not getattr(source, 'has_canonical_format', False):
            # Conversion to CSR sums duplicates in the input dtype.
            from sctidy.core._adata_utils import _validate_count_range
            _validate_count_range(coo.data)
            coo.data = coo.data.astype(np.int64, copy=False)
        else:
            _validate_count_values(coo.data)
        matrix = sparse.csr_matrix(coo)
        matrix.sum_duplicates()
        _validate_count_values(matrix.data)
        return matrix
    if isinstance(counts, dict):
        raise TypeError('counts must be a two-dimensional numeric matrix')
    if isinstance(counts, pd.DataFrame):
        if not all(pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype) for dtype in counts.dtypes):
            raise TypeError('counts DataFrame must contain real numeric values')
        _validate_count_values(counts.to_numpy())
        matrix = counts.to_numpy(copy=True)
        return matrix
    if isinstance(counts, np.ndarray):
        if counts.ndim != 2 or counts.dtype.kind not in 'iuIf':
            raise TypeError('counts must be a two-dimensional real numeric ndarray')
        _validate_count_values(counts)
        return counts.copy()
    raise TypeError('counts must be a numeric DataFrame, ndarray, or scipy sparse matrix')

def _metadata(frame, ids, label):
    if frame is None:
        return pd.DataFrame(index=ids.copy())
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f'{label} must be a pandas DataFrame')
    index = _validated_ids(frame.index, f'{label} index')
    if len(index) != len(ids) or set(index) != set(ids):
        raise ValueError(f'{label} IDs must exactly match counts IDs')
    if not frame.columns.is_unique or any(not isinstance(c, str) or not c.strip() for c in frame.columns):
        raise ValueError(f'{label} columns must be unique nonempty strings')
    out = _copy_metadata(frame.loc[list(ids)])
    if not isinstance(out.index.name, (str, type(None))):
        out.index.name = None  # e.g. 1 from read_csv(header=None); AnnData rejects it on later subsets
    return out


_MATRIX_FILE = re.compile(r'^matrix\.mtx(\.gz)?$')


def _is_10x_matrix_dir(path):
    names = [p.name for p in path.iterdir() if p.is_file()]
    return (any(_MATRIX_FILE.match(n) for n in names)
            and any(re.match(r'^barcodes\.tsv(\.gz)?$', n) for n in names)
            and any(re.match(r'^(features|genes)\.tsv(\.gz)?$', n) for n in names))


_KIND_TOKEN = re.compile(r'(?:^|[._-])(raw|filtered)(?=$|[._-])', re.IGNORECASE)
_MATRIX_KINDS = ('filtered', 'raw')
# Vendor matrix names: Cell Ranger (multi prefixes 'sample_'), Cell Ranger 2 and STARsolo.
_VENDOR_KIND_SUFFIXES = tuple(f'{k}_{stem}' for k in _MATRIX_KINDS
                              for stem in ('feature_bc_matrix', 'gene_bc_matrices'))


def _matrix_kind(parts):
    """'raw', 'filtered' or None from path parts or a file prefix; the deepest labelled part wins."""
    for part in reversed(list(parts)):
        hit = _KIND_TOKEN.search(part)
        if hit:
            return hit.group(1).lower()
    return None


def _matrix_dir_in_sample(sample_dir, preferred, matrix, root_kind):
    """(matrix directories of kind ``matrix`` in one sample directory, whether any matrix exists).

    A folder's kind is the deepest ``raw``/``filtered`` label below the sample directory, else
    ``data_directory``'s kind when it is named ``raw``/``filtered`` (``root_kind``); unlabelled
    folders count as filtered.
    """
    candidates = sorted({p.parent for p in sample_dir.rglob('*')
                         if p.is_file() and _MATRIX_FILE.match(p.name)})
    candidates = [c for c in candidates if _is_10x_matrix_dir(c)]
    kinds = {c: _matrix_kind(c.relative_to(sample_dir).parts) or root_kind for c in candidates}
    hits = [c for c in candidates if kinds[c] == matrix]
    if not hits and matrix == 'filtered':                 # unlabelled folders count as cells
        hits = [c for c in candidates if kinds[c] is None]
    if len(hits) > 1:
        chosen = [c for c in hits if c.name == preferred]
        if len(chosen) == 1:
            hits = chosen
    if len(hits) > 1:                  # STARsolo Gene and GeneFull: Gene, as load_samples reads
        chosen = [c for c in hits if c.parent.name == 'Gene' and c.parent.parent.name == 'Solo.out']
        if len(chosen) == 1:
            hits = chosen
    if len(hits) > 1:
        raise ValueError(f'sample {sample_dir.name} has several {matrix} matrix directories: '
                         + ', '.join(map(str, hits)))
    return hits, bool(candidates)


def _samples_from_subdirectories(root, preferred, matrix, keep):
    found, lacking = {}, []
    root_kind = root.name.lower() if root.name.lower() in _MATRIX_KINDS else None
    for sample_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if not keep(sample_dir.name):
            continue
        hits, any_matrix = _matrix_dir_in_sample(sample_dir, preferred, matrix, root_kind)
        if hits:
            found[sample_dir.name] = hits[0]
        elif any_matrix:
            lacking.append(sample_dir.name)
    return found, lacking


def _samples_from_prefixed(root, link_directory, matrix, keep):
    import os
    import tempfile
    files = sorted(p.name for p in root.iterdir() if p.is_file())
    matrix_files = [f for f in files if re.search(r'matrix\.mtx(\.gz)?$', f)]
    prefixes = [re.sub(r'[._-]?matrix\.mtx(\.gz)?$', '', f) for f in matrix_files]
    if not prefixes or not all(prefixes):
        return {}, []
    duplicated = _duplicate_names(prefixes)
    if duplicated:
        raise ValueError('duplicated matrix prefixes (both .mtx and .mtx.gz?): ' + ', '.join(duplicated))
    # Sample ID = prefix without its raw/filtered token, so both kinds share one ID.
    groups = {}
    for matrix_file, prefix in zip(matrix_files, prefixes):
        kind = _matrix_kind([prefix])
        sample = _KIND_TOKEN.sub('', prefix, count=1).strip('._-') if kind else prefix
        if not sample:
            raise ValueError(f'matrix prefix {prefix!r} leaves no sample ID after removing {kind!r}')
        groups.setdefault(sample, []).append((kind, matrix_file, prefix))
    selected, lacking = {}, []
    for sample, entries in groups.items():
        if not keep(sample):
            continue
        hits = [e for e in entries if e[0] == matrix]
        if not hits and matrix == 'filtered':
            hits = [e for e in entries if e[0] is None]
        if len(hits) > 1:
            raise ValueError(f'sample {sample}: several {matrix} matrix prefixes: '
                             + ', '.join(e[2] for e in hits))
        if hits:
            selected[sample] = hits[0][1:]
        else:
            lacking.append(sample)
    if not selected or lacking:
        return {}, sorted(lacking)
    if link_directory is None:
        link_directory = Path(tempfile.mkdtemp(prefix='sctidy_10x_samples_by_prefix_'))
    link_directory = Path(link_directory)
    if link_directory.exists() and (not link_directory.is_dir() or any(link_directory.iterdir())):
        raise ValueError(f'link_directory must be empty or absent: {link_directory}')
    found = {}
    planned = []
    for sample, (matrix_file, prefix) in sorted(selected.items()):
        def pick(kind):
            regex = re.compile('^' + re.escape(prefix) + r'[._-]?' + kind + '$')
            hit = [f for f in files if f.startswith(prefix) and regex.match(f)]
            if len(hit) != 1:
                raise ValueError(f'sample {prefix}: expected one file matching {kind}, found {len(hit)}')
            return hit[0]
        barcodes = pick(r'barcodes\.tsv(\.gz)?')
        features = pick(r'(features|genes)\.tsv(\.gz)?')
        gz = [f.endswith('.gz') for f in (matrix_file, barcodes, features)]
        if any(gz) and not all(gz):
            raise ValueError(f'sample {prefix}: matrix, barcodes and features files must be all '
                             'gzipped or all uncompressed')
        standard = (('matrix.mtx.gz', 'barcodes.tsv.gz', 'features.tsv.gz') if all(gz)
                    else ('matrix.mtx', 'barcodes.tsv', 'genes.tsv'))
        planned.append((sample, (matrix_file, barcodes, features), standard))
    link_directory.mkdir(parents=True, exist_ok=True)
    for sample, sources, standard in planned:
        target = link_directory / sample
        target.mkdir()
        for source, name in zip(sources, standard):
            os.symlink(root / source, target / name)
        found[sample] = target.resolve()
    return found, []


def _spatial_sample_paths(data_directory, pattern):
    """``{sample: outs directory}`` of Space Ranger runs, one per subdirectory of ``data_directory``."""
    if not isinstance(data_directory, (str, Path)) or not Path(data_directory).is_dir():
        raise ValueError('data_directory must be one existing directory')
    if pattern is not None and not isinstance(pattern, str):
        raise TypeError('pattern must be None or one regular expression string')
    regex = re.compile(pattern) if pattern is not None else None
    found = {}
    for sample_dir in sorted(p for p in Path(data_directory).resolve().iterdir() if p.is_dir()):
        if regex is not None and not regex.search(sample_dir.name):
            continue
        for outs in (sample_dir / 'outs', sample_dir):
            if (outs / 'spatial').is_dir() or (outs / 'binned_outputs').is_dir():
                found[sample_dir.name] = str(outs)
                break
    if not found:
        raise ValueError(f'no Space Ranger outs directories found in {data_directory}')
    from sctidy.core.tidy_dict import sctidy_dict
    return sctidy_dict(found)


PLATFORMS = ('10x_chromium', 'visium', 'visium_hd', 'stereoseq')


def _check_platform(platform):
    if platform == 'single_cell':
        raise ValueError("platform='single_cell' was renamed: use platform='10x_chromium' (10x "
                         'Chromium single-cell / single-nucleus Gene Expression)')
    if not isinstance(platform, str) or platform not in PLATFORMS:
        raise ValueError(f'platform must be explicitly one of {PLATFORMS}; got {platform!r}')
    return platform


def find_sample_paths(data_directory, *, platform, matrix='filtered', layout='auto',
                      matrix_subdirectory=None, link_directory=None, pattern=None):
    """Collect per-sample count directories into a ``{sample_id: path}`` dict (find_10x_sample_paths.R).

    ``platform='10x_chromium'`` collects 10x matrix directories. Two layouts are recognised under
    ``data_directory``: one subdirectory per sample (the matrix directory is searched inside it,
    directly or e.g. under ``outs/filtered_feature_bc_matrix`` or STARsolo
    ``Solo.out/Gene/filtered``; the sample ID is the subdirectory name), or GEO-style prefixed
    files in one directory (``<prefix>_matrix.mtx.gz``, ``<prefix>_barcodes.tsv.gz``,
    ``<prefix>_features.tsv.gz`` or ``_genes.tsv.gz``), for which a per-prefix folder of symbolic
    links with the standard 10x file names is created under ``link_directory``; the originals are
    never modified. ``matrix`` selects the called cells (``filtered``) or all droplets (``raw``),
    so the two kinds are collected by separate calls with the same sample IDs.
    ``platform='visium'``/``'visium_hd'`` collects the Space Ranger ``outs`` directory of each
    sample subdirectory (``<sample>/outs`` or ``<sample>`` itself when it holds ``spatial/``).
    Only the file system is inspected; no matrix is read.

    Parameters
    ----------
    data_directory : required
        Existing directory containing the samples.
    platform : required
        Required: ``'10x_chromium'``, ``'visium'`` or ``'visium_hd'``. ``'stereoseq'`` raises (one
        GEF/GEM file per sample: pass ``{sample_id: file}`` to ``load_samples``).
    matrix : default 'filtered'
        ``'10x_chromium'`` only: ``'filtered'`` (called cells) or ``'raw'`` (all droplets, e.g. for
        ``remove_ambient_rna``). A folder's kind is the deepest ``raw``/``filtered`` word in its
        path below the sample directory (``raw_feature_bc_matrix``, ``filtered_gene_bc_matrices``,
        ``sample_filtered_feature_bc_matrix``), else ``data_directory`` itself when it is named
        exactly ``raw`` or ``filtered``; for prefixed files it is that word in the prefix, which is
        removed from the sample ID (``S1_raw_matrix.mtx.gz`` -> ``S1``). Unlabelled matrices count
        as filtered. A sample with matrices of the other kind only raises ``ValueError`` naming it.
    layout : default 'auto'
        ``'10x_chromium'`` only: ``'auto'`` (subdirectories if any sample is found there, otherwise
        prefixed files), ``'subdirectories'`` or ``'prefixed'``.
    matrix_subdirectory : default None
        ``'10x_chromium'`` only: preferred folder name when a sample holds several matrix
        directories of the chosen kind. ``None`` uses ``'filtered_feature_bc_matrix'`` or
        ``'raw_feature_bc_matrix'``.
    link_directory : default None
        ``'10x_chromium'`` only: where per-sample link folders are created for the prefixed layout;
        must be empty or absent. ``None`` creates a new temporary directory (not removed
        automatically).
    pattern : default None
        Optional regular expression (``re.search``); only matching sample IDs are kept.

    Returns
    -------
    ``sctidy_dict`` mapping sample ID -> absolute directory path (``str``), sorted by sample ID
    (code point order); pass it to ``load_samples`` with the same ``platform``.

    Examples
    --------
    >>> from sctidy.io.object_io import find_sample_paths, load_samples
    >>> paths = find_sample_paths('data', platform='10x_chromium')
    >>> raw_paths = find_sample_paths('data', platform='10x_chromium', matrix='raw')
    >>> raw = load_samples(raw_paths, platform='10x_chromium', matrix='raw')
    """
    platform = _check_platform(platform)
    if platform == 'stereoseq':
        raise ValueError("platform='stereoseq' has one GEF/GEM file per sample; pass "
                         '{sample_id: file} to load_samples directly')
    if platform in ('visium', 'visium_hd'):
        if (matrix, layout, matrix_subdirectory, link_directory) != ('filtered', 'auto', None, None):
            raise ValueError('matrix, layout, matrix_subdirectory and link_directory apply only to '
                             "platform='10x_chromium'")
        return _spatial_sample_paths(data_directory, pattern)
    if matrix not in _MATRIX_KINDS:
        raise ValueError("matrix must be 'filtered' or 'raw'")
    if layout not in ('auto', 'subdirectories', 'prefixed'):
        raise ValueError("layout must be 'auto', 'subdirectories' or 'prefixed'")
    if not isinstance(data_directory, (str, Path)) or not Path(data_directory).is_dir():
        raise ValueError('data_directory must be one existing directory')
    if matrix_subdirectory is None:
        matrix_subdirectory = f'{matrix}_feature_bc_matrix'
    if not isinstance(matrix_subdirectory, str) or not matrix_subdirectory:
        raise ValueError('matrix_subdirectory must be None or a non-empty string')
    if pattern is not None:
        if not isinstance(pattern, str):
            raise TypeError('pattern must be None or one regular expression string')
        regex = re.compile(pattern)
    keep = (lambda sample: True) if pattern is None else (lambda sample: bool(regex.search(sample)))
    root = Path(data_directory).resolve()
    found, lacking = {}, []
    if layout in ('auto', 'subdirectories'):
        found, lacking = _samples_from_subdirectories(root, matrix_subdirectory, matrix, keep)
    if layout == 'prefixed' or (layout == 'auto' and not found and not lacking):
        found, lacking = _samples_from_prefixed(root, link_directory, matrix, keep)
    if lacking:
        other = 'raw' if matrix == 'filtered' else 'filtered'
        raise ValueError(f'no {matrix} matrix for samples {lacking} in {root} (only {other} or '
                         f'unlabelled matrices); check the folders or use pattern to skip them')
    if not found:
        raise ValueError(f"no 10x samples found in {root} (matrix={matrix!r}, layout={layout!r})")
    from sctidy.core.tidy_dict import sctidy_dict
    return sctidy_dict((k, str(found[k])) for k in sorted(found))


def _r_make_unique(names):
    """R ``make.unique(names)``: later duplicates get ``.1``, ``.2``, ... avoiding existing names."""
    seen, first, counter, out = set(names), set(), {}, list(names)
    for i, name in enumerate(names):
        if name not in first:
            first.add(name)
            continue
        k = counter.get(name, 1)
        while f'{name}.{k}' in seen:
            k += 1
        out[i] = f'{name}.{k}'
        seen.add(out[i])
        counter[name] = k + 1
    return out


def _read_10x_files(path, sample_id):
    """(features x cells CSC, feature table [id, symbol, type or None], barcodes) of one 10x matrix.

    ``path`` is an MTX directory (``matrix.mtx``, ``barcodes.tsv``, ``features.tsv``/``genes.tsv``,
    each optionally gzipped) or a Cell Ranger feature-barcode H5.
    """
    p = Path(path)
    if p.is_file():
        import h5py
        with h5py.File(p, 'r') as handle:
            if 'matrix' not in handle:
                raise ValueError(f'sample {sample_id}: {p} is not a Cell Ranger v3+ feature-barcode H5')
            g = handle['matrix']
            text = lambda name: [v.decode() if isinstance(v, bytes) else str(v) for v in g[name][()]]
            shape = tuple(int(v) for v in g['shape'][()])
            matrix = sparse.csc_matrix((g['data'][()], g['indices'][()], g['indptr'][()]), shape=shape)
            barcodes = text('barcodes')
            f = g['features']
            ftext = lambda name: [v.decode() if isinstance(v, bytes) else str(v) for v in f[name][()]]
            features = pd.DataFrame({'id': ftext('id'), 'symbol': ftext('name')})
            features['type'] = ftext('feature_type') if 'feature_type' in f else None
        return matrix, features, barcodes
    picks = {}
    for kind, regex in (('matrix', r'^matrix\.mtx(\.gz)?$'), ('barcodes', r'^barcodes\.tsv(\.gz)?$'),
                        ('features', r'^(features|genes)\.tsv(\.gz)?$')):
        hits = sorted(f for f in p.iterdir() if f.is_file() and re.match(regex, f.name))
        if len(hits) != 1:
            raise ValueError(f'sample {sample_id}: expected one {kind} file in {p}, found {len(hits)}')
        picks[kind] = hits[0]
    with _open(picks['matrix'], 'rb') as handle:
        matrix = sparse.csc_matrix(io.mmread(handle))
    barcodes = pd.read_csv(picks['barcodes'], sep='\t', header=None, dtype=str,
                           keep_default_na=False).iloc[:, 0].tolist()
    table = pd.read_csv(picks['features'], sep='\t', header=None, dtype=str, keep_default_na=False)
    features = pd.DataFrame({'id': table.iloc[:, 0].tolist(),
                             'symbol': (table.iloc[:, 1] if table.shape[1] > 1 else table.iloc[:, 0]).tolist()})
    features['type'] = table.iloc[:, 2].tolist() if table.shape[1] > 2 else None
    return matrix, features, barcodes


def _read_10x_matrix(path, sample_id, gene_expression_name, *, barcode_suffix=False):
    """Seurat ``Read10X`` of one 10x matrix -> (cells x genes CSR, var, barcodes, original barcodes).

    var_names are the symbols (``NA`` replaced by the ID, R ``make.unique``, then ``_`` -> ``-`` as
    ``CreateSeuratObject``); ``var`` keeps ``gene_ids`` and, when present, ``feature_type``. With
    declared feature types, require and keep ``gene_expression_name``. ``barcode_suffix=True`` (STARsolo)
    appends the Cell Ranger GEM suffix ``-1`` to barcodes without a ``-<n>`` suffix.
    """
    matrix, features, original = _read_10x_files(path, sample_id)
    if matrix.shape != (len(features), len(original)):
        raise ValueError(f'sample {sample_id}: matrix dimensions do not match features/barcodes')
    ids = features['id'].tolist()
    if any(not i.strip() for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(f'sample {sample_id}: feature IDs must be unique and nonblank')
    symbols = [i if s in ('NA', '') else s for s, i in zip(features['symbol'], ids)]   # Read10X
    symbols = _r_make_unique(symbols)
    keep = np.arange(len(ids))
    types = features['type']
    if types.notna().all():
        levels = sorted(set(types))
        if gene_expression_name not in levels:
            raise ValueError(f'sample {sample_id}: Read10X returned modalities {", ".join(levels)} '
                             f"without '{gene_expression_name}'")
        if len(levels) > 1:
            keep = np.flatnonzero(types.to_numpy() == gene_expression_name)
    matrix = matrix[keep]
    _check_counts(matrix)
    symbols = [symbols[i].replace('_', '-') for i in keep]   # CreateSeuratObject feature names
    if len(set(symbols)) != len(symbols):
        raise ValueError(f'sample {sample_id}: feature names are not unique after replacing "_" by "-"')
    var = pd.DataFrame({'gene_ids': [ids[i] for i in keep]}, index=pd.Index(symbols))
    if types.notna().all():
        var['feature_type'] = [types.iloc[i] for i in keep]
    if len(set(original)) != len(original) or any(not b.strip() for b in original):
        raise ValueError(f'sample {sample_id}: barcodes must be unique and nonblank')
    barcodes = ([b if re.search(r'-\d+$', b) else f'{b}-1' for b in original] if barcode_suffix
                else list(original))
    if len(set(barcodes)) != len(barcodes):
        raise ValueError(f'sample {sample_id}: barcodes are not unique after adding the -1 suffix')
    return sparse.csr_matrix(matrix.T), var, barcodes, list(original)


def _vendor_matrix(path, matrix):
    """(matrix path, layout) for a 10x matrix of kind ``matrix`` under ``path``.

    ``path`` may be the matrix itself (MTX directory or ``.h5``), a Cell Ranger run or ``outs``
    directory (the H5 wins over the MTX), or a STARsolo run, ``Solo.out`` or ``Solo.out/Gene``
    directory. Layout is ``'cellranger'``, ``'starsolo'`` or ``'mtx'``.
    """
    p = Path(path)
    if p.is_file():
        return p, 'cellranger'
    for root in (p, p / 'outs'):
        h5 = root / f'{matrix}_feature_bc_matrix.h5'
        mtx = root / f'{matrix}_feature_bc_matrix'
        if h5.is_file():
            return h5, 'cellranger'
        if mtx.is_dir():
            return mtx, 'cellranger'
    for gene in (p / 'Solo.out' / 'Gene', p / 'Gene', p):
        if gene.name == 'Gene' and (gene / matrix).is_dir():
            return gene / matrix, 'starsolo'
    if p.is_dir() and _is_10x_matrix_dir(p):
        if p.parent.name == 'Gene' and p.name in _MATRIX_KINDS:
            return p, 'starsolo'
        return p, 'cellranger' if p.parent.name == 'outs' else 'mtx'
    raise FileNotFoundError(f'no 10x {matrix} matrix in {p}: expected a matrix directory or H5, a Cell '
                            'Ranger run/outs directory or a STARsolo run/Solo.out directory')


def _read_10x_sample(path, sample_id, *, matrix, gene_expression_name='Gene Expression',
                     sample_column='sample_id', min_cells=0, min_features=0):
    """One 10x sample (matrix, Cell Ranger or STARsolo layout) as AnnData, Seurat conventions.

    Shared by ``load_samples``, the FASTQ readers and ``remove_ambient_rna`` so that filtered and
    raw matrices of one run get the same cell and gene names. Cells are filtered by
    ``min_features`` first, then genes by ``min_cells`` (SeuratObject order).
    """
    found, layout = _vendor_matrix(path, matrix)
    # Only vendor names label the folder that was passed itself ('raw_feature_bc_matrix',
    # STARsolo 'raw'); a folder the user named, e.g. 'Tumor_raw', carries no raw/filtered label.
    given = Path(path)
    stem = found.name.removesuffix('.h5')
    vendor = stem in _MATRIX_KINDS or stem.endswith(_VENDOR_KIND_SUFFIXES)
    label = _matrix_kind([found.name]) if found != given or vendor else None
    kind = label or (matrix if layout == 'cellranger' else None)
    if matrix == 'raw' and kind == 'filtered':
        raise ValueError(f"sample {sample_id}: matrix='raw' but {found} holds the filtered "
                         '(called-cell) matrix')
    if (min_cells != 0 or min_features != 0) and kind == 'raw':
        raise ValueError(f'sample {sample_id}: {found} holds raw (unfiltered) droplets and would be '
                         f'filtered with min_cells={min_cells}, min_features={min_features}; '
                         "pass matrix='raw' (no filtering)")
    x, var, barcodes, original = _read_10x_matrix(found, sample_id, gene_expression_name,
                                                  barcode_suffix=layout == 'starsolo')
    detected = x.copy()
    detected.data = (detected.data > 0).astype(np.int64)
    cells = np.arange(x.shape[0])
    if min_features > 0:                                   # SeuratObject: cells first
        cells = np.flatnonzero(np.asarray(detected.sum(axis=1)).ravel() >= min_features)
        x, detected = x[cells], detected[cells]
    genes = np.arange(x.shape[1])
    if min_cells > 0:
        genes = np.flatnonzero(np.asarray(detected.sum(axis=0)).ravel() >= min_cells)
        x, detected = x[:, genes], detected[:, genes]
    if x.shape[0] == 0:
        raise ValueError(f'sample {sample_id} has no cells left after min_features = {min_features}')
    x = sparse.csr_matrix(x)
    obs = pd.DataFrame({sample_column: [sample_id] * x.shape[0],
                        'nCount_RNA': np.asarray(x.sum(axis=1), dtype=float).ravel(),
                        'nFeature_RNA': np.asarray(detected.sum(axis=1)).ravel().astype(np.int64)},
                       index=pd.Index([barcodes[i] for i in cells]))
    if layout == 'starsolo':
        obs['original_barcode'] = [original[i] for i in cells]    # STARsolo value = BAM CB tag
    a = ad.AnnData(x, obs=obs, var=var.iloc[genes].copy())
    a.layers['counts'] = a.X.copy()
    _registry.update_root(a, {
        _registry.SOURCES: {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'}},
        _registry.DEFAULTS: {'source': 'layer:counts'}, 'schema_version': _registry.SCHEMA_VERSION,
        _registry.IMPORT: {'format': '10x-h5' if found.is_file() else '10x-mtx',
                           'path': str(found.resolve()), 'layout': layout,
                           'matrix': kind or matrix, 'min_cells': min_cells,
                           'min_features': min_features}})
    return a


_SPATIAL_READERS = {'visium': 'read_visium', 'visium_hd': 'read_visium_hd', 'stereoseq': 'read_stereoseq'}


def _record_sample_species(samples, species):
    """Record the species on every loaded sample (explicit, else recorded/Ensembl); unknown raises."""
    for sample_id, adata in samples.items():
        found = resolve_species(species, adata, caller=f'load_samples (sample {sample_id!r})')
        record_species(adata, found)


@single_threaded
def load_samples(sample_paths, *, platform, matrix='filtered', species=None, min_cells=None,
                 min_features=None, gene_expression_name='Gene Expression', sample_column='sample_id',
                 add_qc_metrics=True, reader_options=None, return_type='object', split_by=None,
                 gene_symbol_column=None):
    """Read several samples of one platform into a ``{sample_id: object}`` dict (load_10x_samples.R).

    ``platform`` is required and never inferred from the files. ``'10x_chromium'``: each path is
    a 10x matrix (MTX directory or ``.h5``), a Cell Ranger run or ``outs`` directory, or a STARsolo
    run / ``Solo.out`` directory; ``matrix`` picks the called cells or all droplets. Each matrix is
    read like Seurat ``Read10X`` (feature names are the symbols, ``NA`` replaced by the ID, made
    unique with R ``make.unique``; underscores become dashes as in ``CreateSeuratObject``; the IDs
    are kept in ``var['gene_ids']``). If feature types are declared, the requested RNA type must
    be present and only that type is kept. As in ``CreateSeuratObject(min.cells, min.features)``, cells with
    fewer than ``min_features`` detected genes are dropped, then genes detected in fewer than
    ``min_cells`` of the remaining cells. Cell IDs are the barcodes, unchanged; STARsolo barcodes
    get the Cell Ranger GEM suffix ``-1`` (``obs['original_barcode']`` keeps the STARsolo value),
    so both backends name the same cell alike. ``matrix='raw'`` reads the unfiltered droplets with
    no cell or gene filtering, the form ``remove_ambient_rna`` needs for SoupX.
    ``'visium'``, ``'visium_hd'`` and ``'stereoseq'`` read each path with ``read_visium``,
    ``read_visium_hd`` or ``read_stereoseq`` (each keeps its own coordinates and image; port of R
    ``load_visium_spatial`` for Visium). The objects are independent and not merged; pass the dict
    to per-sample steps, or merge it with ``run_samples_integration``.

    ``sample_paths`` may also be one AnnData, ``sctidy_object`` or ``.h5ad`` path holding several
    single-cell samples (processed public data). The samples are split and laid out as on the 10x
    route, with each choice detected, printed once and recorded in ``uns['sctidy']['import']``:
    raw counts are sought in the registered counts source, ``layers['counts']``, other
    count/UMI/raw layers, ``raw`` and ``X``, in that order. All stored values must be finite
    nonnegative integers. Known non-counts sources are skipped and unresolved ties raise.
    The sample column is ``split_by`` or, when ``None``, the finest of the sample-like obs columns
    (``sample_id``, ``sample``, ``library``, ``orig.ident``, ``gsm``, ``batch``, ``donor``, ...)
    that is nested in all the others (non-nested candidates raise and list them; none gives one
    sample with a warning); with Ensembl ``var_names`` the symbols come from
    ``gene_symbol_column`` or the first var column of symbols (``gene_symbols``, ``gene_symbol``, ``gene_name``,
    ``feature_name``, ...) and the IDs go to ``var['gene_ids']``; a ``feature_types`` column keeps
    ``gene_expression_name`` only. A declared 10x modality must include the requested type.
    CELLxGENE gene biotypes are kept. Other obs columns are kept. Existing QC columns are recomputed
    from the counts with a warning.

    Parameters
    ----------
    sample_paths : required
        Mapping ``sample_id -> path`` (e.g. from ``find_sample_paths``) or a sequence of paths,
        whose basenames are then the sample IDs. IDs must be unique nonblank strings. Or one
        AnnData, ``sctidy_object`` or ``.h5ad`` path with several samples (see above).
    platform : required
        Required: ``'10x_chromium'``, ``'visium'``, ``'visium_hd'`` or ``'stereoseq'``; never
        inferred from the files. For AnnData input: ``'10x_chromium'``, ``'other_single_cell'``
        (any non-10x single-cell chemistry) or ``'auto'``, which reads the assay that CELLxGENE
        files record in ``obs['assay']``. Each sample needs a single nonblank assay with no missing
        values. The platform is stored in ``uns['sctidy']['import']['platform']``, where doublet
        scoring reads it.
    matrix : default 'filtered'
        ``'10x_chromium'`` only: ``'filtered'`` (called cells) or ``'raw'`` (all droplets, every
        gene kept). ``'raw'`` on a matrix named as filtered raises ``ValueError``, and so does cell
        or gene filtering of a matrix named as raw. Spatial platforms accept only ``'filtered'``;
        select another matrix with ``reader_options={'matrix_file': ...}``.
    species : default None
        ``'human'`` or ``'mouse'``, recorded on every sample (``uns['sctidy']['species']``, see
        ``set_species``) and used by later functions, e.g. for the gene patterns of
        ``add_qc_metrics``. ``None`` takes it from the Ensembl gene IDs (``var['gene_ids']`` of
        10x/Space Ranger output: ``ENSG`` human, ``ENSMUSG`` mouse) or from a species already
        recorded on AnnData input, and raises when neither gives it.
    min_cells : default None
        ``'10x_chromium'`` only. Non-negative number; genes detected in fewer cells are removed
        (``min.cells``). ``None`` uses 3 for ``matrix='filtered'`` and 0 for ``'raw'``, which only
        accepts 0.
    min_features : default None
        ``'10x_chromium'`` only. Non-negative number; cells with fewer detected genes are removed
        (``min.features``). ``None`` uses 200 for ``matrix='filtered'`` and 0 for ``'raw'``, which
        only accepts 0.
    gene_expression_name : default 'Gene Expression'
        ``'10x_chromium'``: RNA feature type to keep. Required whenever types are declared.
    sample_column : default 'sample_id'
        Obs column receiving the sample ID (spatial objects always also have ``sample_id``).
    add_qc_metrics : default True
        Python bool. ``True`` adds ``pct_mt``, ``pct_hb`` and ``pct_rb`` with ``add_qc_metrics``.
    reader_options : default None
        Spatial platforms only: dict of keyword arguments for the reader shared by all samples
        (``read_visium``/``read_visium_hd``: e.g. ``bin_size``, ``tissue_only``, ``matrix_file``,
        ``load_images``; ``read_stereoseq``: ``bin_size`` (required), ``lattice_pitch``, ...).
        ``tissue_only`` defaults to ``True`` here (R ``filter.matrix = TRUE``); ``sample_id``
        cannot be set.
    return_type : default 'object'
        ``'object'`` wraps each sample in a ``sctidy_object``; ``'anndata'`` returns the
        ``AnnData`` objects themselves.
    split_by : default None
        AnnData input only: obs column whose values are the samples (capture libraries). ``None``
        detects it as described above.
    gene_symbol_column : default None
        AnnData input only: var column with the gene symbols. ``None`` uses ``var_names`` when they
        are symbols and otherwise detects a symbol column as described above.

    Returns
    -------
    ``sctidy_dict`` mapping sample ID -> ``sctidy_object`` (default) or ``AnnData`` (input order),
    with raw counts in ``X`` and ``layers['counts']`` (sparse). ``'10x_chromium'``: obs
    ``sample_column``, ``nCount_RNA``, ``nFeature_RNA`` (plus the three percentages when
    ``add_qc_metrics=True``), var ``gene_ids`` (and ``feature_type``); ``uns['sctidy']['import']``
    records the matrix path, format, layout, ``platform``, ``matrix``, ``min_cells`` and
    ``min_features``; AnnData input adds the detected ``split_by``, ``counts_source``,
    ``gene_names`` and ``platform_detection`` and keeps the other obs columns. Spatial: the
    reader's layout plus ``sample_column``.

    Examples
    --------
    >>> from sctidy.io.object_io import find_sample_paths, load_samples
    >>> samples = load_samples(find_sample_paths('data', platform='10x_chromium'), platform='10x_chromium', species='human')
    >>> raw = load_samples({'PBMC1': 'runs/PBMC1'}, platform='10x_chromium', matrix='raw')
    >>> slides = load_samples({'A1': 'spaceranger/A1/outs'}, platform='visium')
    >>> public = load_samples('GSE000000_processed.h5ad', platform='other_single_cell')
    """
    import numbers
    from collections.abc import Mapping
    from sctidy.qc.metrics import add_qc_metrics as _add_qc_metrics
    from sctidy._utils.sample_warnings import _once_per_sample
    from sctidy.io._anndata_samples import _is_anndata_input, _load_anndata_samples
    if _is_anndata_input(sample_paths):
        for name, value in (('sample_column', sample_column),
                            ('gene_expression_name', gene_expression_name)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{name} must be one nonblank string')
        if sample_column in ('nCount_RNA', 'nFeature_RNA', 'pct_mt', 'pct_hb', 'pct_rb'):
            raise ValueError(f'sample_column {sample_column!r} collides with a QC column')
        if type(add_qc_metrics) is not bool:
            raise TypeError('add_qc_metrics must be Python bool')
        if return_type not in ('object', 'anndata'):
            raise ValueError("return_type must be 'object' or 'anndata'")
        if reader_options:
            raise ValueError('reader_options applies only to spatial platforms')
        out = _load_anndata_samples(sample_paths, platform=platform, matrix=matrix,
                                   min_cells=min_cells, min_features=min_features,
                                   gene_expression_name=gene_expression_name,
                                   sample_column=sample_column, split_by=split_by,
                                   gene_symbol_column=gene_symbol_column)
        _record_sample_species(out, species)
        if add_qc_metrics:
            out = _once_per_sample(out.items(), lambda k, a: _add_qc_metrics(
                a, source='layer:counts'))
        from sctidy.core.tidy_dict import sctidy_dict
        if return_type == 'object':
            out = {sample_id: sctidy_object(a) for sample_id, a in out.items()}
        return sctidy_dict(out)
    if split_by is not None or gene_symbol_column is not None:
        raise ValueError('split_by and gene_symbol_column apply only to AnnData or .h5ad input')
    platform = _check_platform(platform)
    if isinstance(sample_paths, pd.Series):
        items = list(sample_paths.items())
    elif isinstance(sample_paths, Mapping):
        items = [(k, v) for k, v in sample_paths.items()]
    elif isinstance(sample_paths, (str, bytes, Path)) or not hasattr(sample_paths, '__iter__'):
        raise TypeError('sample_paths must be a mapping sample_id -> path or a sequence of paths')
    else:
        items = [(Path(v).name, v) for v in sample_paths]
    if not items:
        raise ValueError('sample_paths must not be empty')
    ids = [k for k, _ in items]
    if (any(not isinstance(k, str) or not k.strip() for k in ids) or len(set(ids)) != len(ids)):
        raise ValueError('sample IDs (mapping keys or path basenames) must be unique and nonblank')
    missing = [str(v) for _, v in items if not isinstance(v, (str, Path)) or not Path(v).exists()]
    if missing:
        raise ValueError('paths not found: ' + ', '.join(missing))
    if matrix not in _MATRIX_KINDS:
        raise ValueError("matrix must be 'filtered' or 'raw'")
    for name, value in (('sample_column', sample_column), ('gene_expression_name', gene_expression_name)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{name} must be one nonblank string')
    if sample_column in ('nCount_RNA', 'nFeature_RNA', 'pct_mt', 'pct_hb', 'pct_rb'):
        raise ValueError(f'sample_column {sample_column!r} collides with a QC column')
    if type(add_qc_metrics) is not bool:
        raise TypeError('add_qc_metrics must be Python bool')
    if return_type not in ('object', 'anndata'):
        raise ValueError("return_type must be 'object' or 'anndata'")
    if reader_options is not None and not isinstance(reader_options, Mapping):
        raise TypeError('reader_options must be a dict or None')
    out = {}
    if platform == '10x_chromium':
        if reader_options:
            raise ValueError("reader_options applies only to spatial platforms")
        defaults = (3, 200) if matrix == 'filtered' else (0, 0)
        min_cells = defaults[0] if min_cells is None else min_cells
        min_features = defaults[1] if min_features is None else min_features
        for name, value in (('min_cells', min_cells), ('min_features', min_features)):
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
                    or not np.isfinite(value) or value < 0):
                raise ValueError(f'{name} must be one finite non-negative number')
        if matrix == 'raw' and (min_cells != 0 or min_features != 0):
            raise ValueError("matrix='raw' keeps every droplet and gene; min_cells and min_features "
                             'must be None or 0')
        for sample_id, path in items:
            out[sample_id] = _read_10x_sample(path, sample_id, matrix=matrix,
                                              gene_expression_name=gene_expression_name,
                                              sample_column=sample_column, min_cells=min_cells,
                                              min_features=min_features)
            _registry.set_field(out[sample_id], 'platform', '10x_chromium', section=_registry.IMPORT)
    else:
        if matrix != 'filtered':
            raise ValueError(f"platform={platform!r} accepts only matrix='filtered'; select another "
                             "matrix with reader_options={'matrix_file': ...}")
        if min_cells is not None or min_features is not None:
            raise ValueError('min_cells and min_features apply only to platform=\'10x_chromium\'')
        options = dict(reader_options or {})
        if platform != 'stereoseq':
            options.setdefault('tissue_only', True)
        if 'sample_id' in options:
            raise ValueError('reader_options cannot set sample_id; it comes from sample_paths')
        import sctidy.io.spatial_io as spatial_io
        reader = getattr(spatial_io, _SPATIAL_READERS[platform])
        for sample_id, path in items:
            a = reader(path, sample_id=sample_id, **options)
            a = getattr(a, 'adata', a)                     # internal call -> AnnData already
            if sample_column in a.obs and not (a.obs[sample_column].astype(str) == sample_id).all():
                raise ValueError(f'obs column {sample_column!r} already holds other values')
            a.obs[sample_column] = sample_id
            out[sample_id] = a
    _record_sample_species(out, species)
    if add_qc_metrics:
        out = _once_per_sample(out.items(), lambda k, a: _add_qc_metrics(
            a, source='layer:counts'))
    from sctidy.core.tidy_dict import sctidy_dict
    if return_type == 'object':
        out = {sample_id: sctidy_object(a) for sample_id, a in out.items()}
    return sctidy_dict(out)


@single_threaded
def create_sc_object(counts, *, obs=None, var=None, obs_ids=None, feature_ids=None,
                     data_type='single_cell', value_type=None):
    """Create a sctidy_object from an obs-by-feature matrix.

    data_type='single_cell' (default): ``counts`` are raw cell-by-feature
    counts (``value_type`` must stay None). data_type='bulk': ``counts`` is a
    samples-by-genes matrix whose scale ``value_type`` is required (counts,
    tpm, fpkm, protein, log_expression; see ``read_sc_object``); duplicate
    sample/gene IDs raise and ``uns['sctidy']`` records data_type/value_type.

    Parameters
    ----------
    counts : required
        Observations x features ``pandas.DataFrame``, 2-D ``numpy.ndarray`` or SciPy sparse matrix.
    obs : default None
        Optional obs metadata ``DataFrame`` whose index matches the observation IDs exactly
        (reordered to the matrix order).
    var : default None
        Optional var metadata ``DataFrame`` whose index matches the feature IDs exactly.
    obs_ids : default None
        Unique non-empty string observation IDs; required for array/sparse input, and must equal
        the DataFrame index order if given with a DataFrame.
    feature_ids : default None
        Unique non-empty string feature IDs; required for array/sparse input, and must equal the
        DataFrame column order if given with a DataFrame.
    data_type : default 'single_cell'
        ``'single_cell'`` or ``'bulk'`` (samples x genes matrix; ``value_type`` required, IDs
        required for array/sparse input).
    value_type : default None
        Bulk only (must stay ``None`` for single cell): ``'counts'``, ``'tpm'``, ``'fpkm'``,
        ``'protein'`` or ``'log_expression'``.

    Returns
    -------
    ``sctidy_object``. Bulk objects record ``data_type`` and ``value_type`` in ``uns['sctidy']``;
    bulk counts are also stored in ``layers['counts']``.

    Examples
    --------
    >>> from sctidy.io.object_io import create_sc_object
    >>> obj = create_sc_object(counts_df, obs=cell_metadata)
    """
    if data_type not in ('single_cell', 'bulk'):
        raise ValueError("create_sc_object data_type must be 'single_cell' or 'bulk'")
    if data_type == 'bulk':
        return _create_bulk(counts, obs=obs, var=var, obs_ids=obs_ids, feature_ids=feature_ids,
                            value_type=value_type)
    if value_type is not None:
        raise ValueError("value_type applies only to data_type='bulk'; single-cell input is raw counts")
    matrix = _counts_matrix(counts)
    if len(matrix.shape) != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError('counts must have nonempty observation and feature axes')
    if isinstance(counts, pd.DataFrame):
        row_ids = _validated_ids(counts.index, 'counts index')
        col_ids = _validated_ids(counts.columns, 'counts columns')
        if obs_ids is not None and _validated_ids(obs_ids, 'obs_ids').tolist() != row_ids.tolist():
            raise ValueError('obs_ids must exactly match DataFrame index order')
        if feature_ids is not None and _validated_ids(feature_ids, 'feature_ids').tolist() != col_ids.tolist():
            raise ValueError('feature_ids must exactly match DataFrame columns order')
    else:
        if obs_ids is None or feature_ids is None:
            raise ValueError('obs_ids and feature_ids are required for ndarray and sparse counts')
        row_ids = _validated_ids(obs_ids, 'obs_ids')
        col_ids = _validated_ids(feature_ids, 'feature_ids')
    if matrix.shape != (len(row_ids), len(col_ids)):
        raise ValueError('counts shape must match observation and feature IDs')
    obs_frame = _metadata(obs, row_ids, 'obs')
    var_frame = _metadata(var, col_ids, 'var')
    a = ad.AnnData(X=matrix.copy(), obs=obs_frame, var=var_frame)
    a.layers['counts'] = a.X.copy()
    _registry.update_root(a, {
        _registry.SOURCES: {'X': {'kind': 'counts'}, 'layer:counts': {'kind': 'counts'}},
        _registry.DEFAULTS: {'source': 'layer:counts'}, 'schema_version': _registry.SCHEMA_VERSION})
    return sctidy_object(a)

def _bulk_ids(values, label):
    ids = pd.Index(values)
    if ids.hasnans or any(not str(value).strip() for value in ids):
        raise ValueError(f'{label} IDs must be nonempty and nonmissing')
    ids = ids.astype(str)
    _duplicates(ids, label)
    return ids


def _create_bulk(values, *, obs, var, obs_ids, feature_ids, value_type):
    _check_value_type(value_type)
    if isinstance(values, pd.DataFrame):
        sample_ids, gene_ids = values.index, values.columns
        for given, actual, label in ((obs_ids, sample_ids, 'obs_ids'), (feature_ids, gene_ids, 'feature_ids')):
            if given is not None and not _bulk_ids(given, label).equals(actual.astype(str)):
                raise ValueError(f'{label} must exactly match the DataFrame axis order')
        try:
            matrix = values.to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError('bulk values must be numeric') from exc
    else:
        if obs_ids is None or feature_ids is None:
            raise ValueError('obs_ids (samples) and feature_ids (genes) are required for array input')
        sample_ids, gene_ids = obs_ids, feature_ids
        matrix = _dense_values(values) if sparse.issparse(values) else np.asarray(values, dtype=float)
    sample_ids = _bulk_ids(sample_ids, 'sample')
    gene_ids = _bulk_ids(gene_ids, 'gene')
    obs_frame = _sample_metadata(obs, sample_ids)
    var_frame = None if var is None else _metadata(var, gene_ids, 'var')
    return _bulk_object(matrix, sample_ids, gene_ids, value_type, obs=obs_frame, var=var_frame)


def _open(path, mode='rt'):
    return gzip.open(path, mode) if str(path).lower().endswith('.gz') else open(path, mode)

def _check_counts(x):
    vals=x.data if sparse.issparse(x) else np.asarray(x)
    if not np.isfinite(vals).all() or (vals<0).any() or not np.equal(vals,np.floor(vals)).all(): raise ValueError('counts must be finite nonnegative integers')

def _register_counts_layer(a):
    """Register an unregistered ``layers['counts']`` as counts; existing entries and default are kept."""
    if 'counts' not in a.layers:
        return
    record = a.uns.get(_registry.ROOT, {})
    if not isinstance(record, dict) or any(not isinstance(record.get(k, {}), dict)
                                           for k in (_registry.SOURCES, _registry.DEFAULTS)):
        return      # a malformed registry is reported by the functions that read it
    sources = dict(_registry.section(a, _registry.SOURCES))
    if 'layer:counts' in sources:
        return
    try:
        _check_counts(a.layers['counts'])
    except (TypeError, ValueError):
        warnings.warn("layers['counts'] is not finite nonnegative integers; it was not registered "
                      'as counts', UserWarning, skip_file_prefixes=_SKIP_PACKAGE_FRAMES)
        return
    sources['layer:counts'] = {'kind': 'counts'}
    defaults = dict(_registry.section(a, _registry.DEFAULTS))
    defaults.setdefault('source', 'layer:counts')
    _registry.update_root(a, {_registry.SOURCES: sources, _registry.DEFAULTS: defaults})
    _registry.update_root(a, {'schema_version': _registry.SCHEMA_VERSION}, overwrite=False)


def _manifest(a, source_kind=None, fmt='h5ad'):
    if source_kind not in (None,'counts','unknown'): raise ValueError("source_kind supports only 'counts' or 'unknown'")
    if source_kind=='counts': _check_counts(a.X)
    if source_kind is not None:
        _registry.root(a, strict=True)
        src=dict(_registry.section(a, _registry.SOURCES))
        old=src.get('X',{}).get('kind') if isinstance(src.get('X',{}),dict) else None
        if old is not None and old != 'unknown' and old != source_kind: raise ValueError('source_kind conflicts with registered X kind')
        src['X']={'kind':source_kind}
        defaults=dict(_registry.section(a, _registry.DEFAULTS)); defaults.setdefault('source','X')
        import_record=dict(_registry.section(a, _registry.IMPORT)); import_record['format']=fmt
        _registry.update_root(a, {_registry.SOURCES: src, _registry.DEFAULTS: defaults, _registry.IMPORT: import_record})
        _registry.update_root(a, {'schema_version': _registry.SCHEMA_VERSION}, overwrite=False)
    return sctidy_object(a)

def _matrix_table(path, sep, *, gene_column=None):
    # Validate logical CSV records before pandas can infer an index from extra fields.
    with _open(path, 'rt') as stream:
        rows = csv.reader(stream, delimiter=sep)
        header = next(rows, None)
        if not header or len(header) < 2:
            raise ValueError('matrix table must include an ID column and at least one value column')
        header[0] = header[0].removeprefix('\ufeff')
        if any(not name.strip() for name in (header if gene_column is not None else header[1:])):
            raise ValueError('matrix table has missing column headers')
        dup = _duplicate_names(header)
        if dup:
            raise ValueError(f'duplicate column headers: {dup}')
        for row in rows:
            if row and len(row) != len(header):
                raise ValueError(f'matrix table line {rows.line_num} has {len(row)} fields, expected {len(header)}')
    # pandas infers a numeric index even with dtype=str when index_col=0.
    return pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False), header[0]


def _read_table(path, fmt):
    table, id_name = _matrix_table(path, '\t' if fmt == 'tsv' else ',')
    table = table.set_index(table.columns[0])
    table.index.name = id_name or None
    if table.index.hasnans or any(not str(x).strip() for x in table.index): raise ValueError('matrix axis IDs must be nonempty')
    table=table.replace('',np.nan)
    if table.shape[1]<1: raise ValueError('matrix table must include an ID column and at least one value column')
    try: table=table.apply(pd.to_numeric,errors='raise')
    except (TypeError,ValueError) as e: raise ValueError('matrix values must be numeric; empty fields are missing') from e
    return table


def _read_metadata(path, id_column):
    sep='\t' if '.tsv' in str(path).lower() else ','
    md=pd.read_csv(path,sep=sep,dtype={id_column:str},keep_default_na=False,na_values=[''])
    if id_column not in md: raise ValueError(f'metadata missing ID column {id_column!r}')
    ids=md[id_column]
    if ids.isna().any() or ids.str.strip().eq('').any(): raise ValueError('metadata IDs must be nonempty')
    return md

_RDS_CACHE_SCHEMA = 1


def _rds_cache_key(source, options):
    """JSON key tying a cached h5ad to the R file state, the reader options and the scTidy version."""
    import json
    from sctidy import __version__
    stat = source.stat()
    return json.dumps({'schema': _RDS_CACHE_SCHEMA, 'sctidy': __version__, 'source': str(source.resolve()),
                       'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                       'options': {k: options[k] for k in sorted(options)}}, sort_keys=True)


#: Root HDF5 attribute holding the cache key. Only the cache writer sets it, so an object derived
#: from a cached read (whose uns still carries the import record) and saved under the same name
#: is never taken for the cache.
_RDS_CACHE_ATTR = 'sctidy_rds_cache_key'


def _stored_cache_key(cache):
    """Cache key of an h5ad written by the R-object cache, or None for any other h5ad."""
    import h5py
    try:
        with h5py.File(cache, 'r') as f:
            value = f.attrs.get(_RDS_CACHE_ATTR)
    except OSError:
        return None
    if value is None:
        return None
    return value.decode() if isinstance(value, bytes) else str(value)


def _cached_rds_read(source, read_r, options):
    """Read an RDS/RData/rda file through R once; later reads load the same-name h5ad in the working directory.

    The cache is used only when its stored key matches the current file size, mtime, reader
    options and scTidy version; a stale scTidy cache is rewritten. A same-name h5ad without an
    scTidy cache key is never read or overwritten. A failed write warns and returns the R result.
    Warnings raised by the R import are stored and replayed on every cache hit.
    """
    import os
    import warnings
    cache = Path.cwd() / f'{source.stem}.h5ad'
    key = _rds_cache_key(source, options)
    stored = _stored_cache_key(cache) if cache.is_file() else None
    if cache.exists() and stored is None:
        warnings.warn(f'{cache} exists but was not written by the scTidy R-object cache; reading '
                      f'{source.name} through R and leaving that file untouched (move or delete it to '
                      'enable the cache)',
                      UserWarning, stacklevel=4)
        return read_r()
    if stored == key:
        print(f'Loading {cache} (saved from {source.name} by an earlier read; cache_h5ad=False re-reads '
              f'{source.name} through R)', flush=True)
        a = ad.read_h5ad(cache)
        # Replay the warnings the R import raised (e.g. a missing UMAP reduction).
        import builtins
        import json
        for category, message in json.loads(_registry.section(a, _registry.IMPORT)['h5ad_cache']['warnings']):
            kind = getattr(builtins, category, None)
            kind = kind if isinstance(kind, type) and issubclass(kind, Warning) else UserWarning
            warnings.warn(message, kind, stacklevel=4)
        return a
    print(f'Reading {source.name} through R and converting it to {cache.name} in the working directory '
          f'({cache.parent}), so that later reads load the h5ad quickly', flush=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        a = read_r()
    for w in caught:
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno, source=w.source)
    import json
    raised = json.dumps([[w.category.__name__, str(w.message)] for w in caught])
    _registry.set_field(a, 'h5ad_cache', {
        'path': str(cache), 'key': key, 'warnings': raised}, section=_registry.IMPORT)
    tmp = cache.with_name(f'.{cache.name}.{os.getpid()}.tmp')
    try:
        a.write_h5ad(tmp)
        import h5py
        with h5py.File(tmp, 'a') as f:
            f.attrs[_RDS_CACHE_ATTR] = key
        os.replace(tmp, cache)
        print(f'Saved {cache}', flush=True)
    except Exception as exc:  # unwritable directory, disk full, ...: the R result stays valid
        tmp.unlink(missing_ok=True)
        _registry.drop_field(a, 'h5ad_cache', section=_registry.IMPORT)
        warnings.warn(f'could not write the h5ad cache {cache}: {exc}', UserWarning, stacklevel=4)
    return a


def _read_single_cell(path, *, format='auto', object_name=None, assay=None, source_kind=None, rscript=None,
                      matrix_file=None, feature_file=None, barcode_file=None, metadata_file=None, orientation=None,
                      metadata_id_column='obs_id', timeout=None, seurat=None, cache_h5ad=False):
    # CSV/TSV metadata preserve literal NA; only empty non-ID fields are missing.
    # Delimited files cannot restore R factor levels or ordered status.
    if object_name is not None and (not isinstance(object_name, str) or not object_name.strip()): raise TypeError('object_name must be a nonempty string or None')
    p=Path(path)
    if p.is_dir() is False and not p.is_file(): raise FileNotFoundError(p)
    fmt=format.lower()
    if fmt=='rda': fmt='rdata'
    if fmt=='rds' and object_name is not None: raise ValueError('object_name applies only to RData/rda inputs')
    if not p.exists(): raise FileNotFoundError(p)
    if source_kind not in (None,'counts','unknown'): raise ValueError('invalid source_kind')
    if fmt in ('auto','csv','tsv') and p.is_dir() and matrix_file and str(matrix_file).lower().endswith(('.csv','.tsv','.csv.gz','.tsv.gz')):
        if feature_file or barcode_file: raise ValueError('named matrix cannot also specify feature/barcode files')
        mp=Path(matrix_file); p=mp if mp.is_absolute() else p/mp; matrix_file=None; fmt='tsv' if '.tsv' in p.name.lower() else 'csv'
    if fmt not in ('auto','h5ad','10x','mtx','csv','tsv','rds','rdata','rda'): raise ValueError(f'unsupported format {format!r}')
    if fmt=='auto' and p.is_dir() and matrix_file: fmt='mtx'
    if fmt=='auto':
        if p.is_dir():
            h5=list(p.glob('*.h5ad'))+list(p.glob('*.h5'))
            m=list(p.glob('matrix.mtx*')); f=list(p.glob('features.tsv*'))+list(p.glob('genes.tsv*')); b=list(p.glob('barcodes.tsv*'))
            complete=bool(m and f and b)
            candidates=(['10x' if x.suffix=='.h5' else 'h5ad' for x in h5]) + (['mtx'] if complete else [])
            if len(candidates)!=1: raise ValueError('directory must contain exactly one supported input; ambiguous or incomplete directory')
            fmt=candidates[0]
            if h5: p=h5[0]
            elif fmt=='mtx': fmt='10x'
        else:
            ext=p.name.lower()
            fmt='h5ad' if ext.endswith('.h5ad') else 'rdata' if ext.endswith(('.rdata','.rda')) else 'rds' if ext.endswith('.rds') else 'csv' if '.csv' in ext else 'tsv' if '.tsv' in ext else '10x' if ext.endswith('.h5') else 'auto'
            if fmt=='auto': raise ValueError('cannot infer supported format from path')
    if fmt not in ('rds','rdata','rda') and (object_name is not None or assay is not None or rscript is not None or timeout is not None):
        raise ValueError('object_name, assay, rscript, timeout apply only to R inputs')
    if fmt not in ('rds','rdata','rda') and seurat['explicit']:
        raise ValueError(f"{seurat['explicit']} apply only to Seurat R inputs")
    if fmt=='h5ad':
        if any(v is not None for v in (matrix_file,feature_file,barcode_file,metadata_file,orientation)) or metadata_id_column!='obs_id': raise ValueError('matrix/metadata options are not applicable to h5ad')
        if object_name is not None or assay is not None: raise ValueError('object_name and assay apply only to R inputs')
        a=ad.read_h5ad(p)
        if source_kind is None: _register_counts_layer(a)
        return _manifest(a,source_kind,'h5ad')
    if fmt in ('rds','rdata','rda'):
        if any(v is not None for v in (matrix_file,feature_file,barcode_file,metadata_file)) or metadata_id_column!='obs_id': raise ValueError('matrix/metadata options are not applicable to R inputs')
        if fmt=='rds' and object_name is not None: raise ValueError('object_name applies only to RData/rda inputs')
        from sctidy.io.r_object_bridge import _read_r_object
        def read_r():
            return _read_r_object(p,format=fmt,object_name=object_name,assay=assay,source_kind=source_kind,rscript=rscript,
                                  orientation=orientation,timeout=120 if timeout is None else timeout,seurat=seurat)
        if cache_h5ad:
            options={'assay':assay,'source_kind':source_kind,'orientation':orientation,
                     **{k:v for k,v in (seurat or {}).items() if k!='explicit'}}
            if fmt!='rds':  # RData/rda: the object read is part of the key (rds keys stay as before)
                options['object_name']=object_name
            a=_cached_rds_read(p,read_r,options)
        else:
            a=read_r()
        return _manifest(a,None,'r')
    if fmt in ('csv','tsv'):
        if orientation not in ('features_by_cells','cells_by_features'): raise ValueError('delimited matrix requires explicit orientation')
        if feature_file or barcode_file: raise ValueError('feature_file/barcode_file are not used for named delimited matrices')
        if matrix_file: raise ValueError('matrix_file requires a folder input')
        table=_read_table(p, fmt); mat=table.to_numpy()
        if orientation=='features_by_cells': mat=mat.T; obs=table.columns.astype(str); var=table.index.astype(str)
        else: obs=table.index.astype(str); var=table.columns.astype(str)
        a=ad.AnnData(sparse.csr_matrix(mat),obs=pd.DataFrame(index=obs),var=pd.DataFrame(index=var))
        if metadata_file:
            mdpath=Path(metadata_file); mdpath=mdpath if mdpath.is_absolute() else (p if p.is_dir() else p.parent)/mdpath
            md=_read_metadata(mdpath,metadata_id_column)
            if metadata_id_column not in md: raise ValueError(f'metadata missing ID column {metadata_id_column!r}')
            ids=md.pop(metadata_id_column).astype(str)
            if ids.duplicated().any() or set(ids)!=set(obs): raise ValueError('metadata IDs must exactly match matrix cell IDs')
            md.index=ids; a.obs=md.loc[list(obs)].copy()
        _registry.update_root(a,{_registry.SOURCES:{'X':{'kind':source_kind or 'unknown'}},_registry.DEFAULTS:{'source':'X'},'schema_version':_registry.SCHEMA_VERSION,_registry.IMPORT:{'format':fmt}})
        return _manifest(a,source_kind,fmt)
    if fmt in ('10x','mtx'):
        if matrix_file:
            mp=Path(matrix_file); mp=mp if mp.is_absolute() else p/mp
            if not mp.exists(): raise ValueError(f'matrix file does not exist: {mp}')
            if not feature_file or not barcode_file: raise ValueError('explicit MTX requires feature_file and barcode_file')
            fp=Path(feature_file); bp=Path(barcode_file); fp=fp if fp.is_absolute() else p/fp; bp=bp if bp.is_absolute() else p/bp
            if not fp.exists() or not bp.exists(): raise ValueError('feature_file or barcode_file does not exist')
            if orientation not in ('features_by_cells','cells_by_features'): raise ValueError('explicit MTX requires orientation')
        else:
            if p.is_file() and fmt=='10x':
                if any(v is not None for v in (feature_file,barcode_file,metadata_file,orientation)) or metadata_id_column!='obs_id': raise ValueError('matrix/metadata options are not applicable to 10x H5')
                if source_kind=='unknown': raise ValueError('source_kind conflicts with known 10x counts')
                import scanpy as sc
                a=sc.read_10x_h5(p,gex_only=False)
                if 'gene_ids' not in a.var: raise ValueError('10x H5 has no gene IDs')
                a.var['gene_name']=a.var_names.to_numpy(); a.var_names=a.var['gene_ids'].astype(str)
                if 'feature_types' in a.var: a.var['feature_type']=a.var['feature_types'].to_numpy()
                _check_counts(a.X)
                if not a.var_names.is_unique: raise ValueError('duplicate 10x feature IDs')
                a.layers['counts']=a.X.copy(); _registry.update_root(a,{_registry.SOURCES:{'X':{'kind':'counts'},'layer:counts':{'kind':'counts'}},_registry.DEFAULTS:{'source':'layer:counts'},'schema_version':_registry.SCHEMA_VERSION,_registry.IMPORT:{'format':'10x-h5'}})
                return sctidy_object(a)
            mats=list(p.glob('matrix.mtx*')); feats=list(p.glob('features.tsv*'))+list(p.glob('genes.tsv*')); bars=list(p.glob('barcodes.tsv*'))
            if len(mats)!=1 or len(feats)!=1 or len(bars)!=1: raise ValueError('directory must contain exactly one complete MTX set')
            mp,fp,bp=mats[0],feats[0],bars[0]; orientation='features_by_cells'
        with _open(mp,'rb') as f: matrix=io.mmread(f)
        matrix=sparse.csr_matrix(matrix)
        features=pd.read_csv(fp,sep='\t',header=None,dtype=str,keep_default_na=False)
        cells=pd.read_csv(bp,sep='\t',header=None,dtype=str,keep_default_na=False).iloc[:,0].tolist()
        if any(not str(x).strip() for x in features.iloc[:,0]) or any(not x.strip() for x in cells): raise ValueError('feature and barcode IDs must be nonempty')
        if features.iloc[:,0].duplicated().any() or len(set(cells))!=len(cells): raise ValueError('feature and barcode IDs must be unique')
        if orientation=='features_by_cells': matrix=matrix.T.tocsr()
        if matrix.shape!=(len(cells),len(features)): raise ValueError('MTX dimensions do not match axes/orientation')
        var=pd.DataFrame(index=pd.Index(features.iloc[:,0].tolist()))  # no column-0 index name
        if features.shape[1]>1: var['gene_name']=features.iloc[:,1].values
        if features.shape[1]>2: var['feature_type']=features.iloc[:,2].values
        if metadata_file:
            mdpath=Path(metadata_file); mdpath=mdpath if mdpath.is_absolute() else (p if p.is_dir() else p.parent)/mdpath
            md=_read_metadata(mdpath,metadata_id_column)
            if metadata_id_column not in md: raise ValueError(f'metadata missing ID column {metadata_id_column!r}')
            ids=md.pop(metadata_id_column).astype(str)
            if ids.duplicated().any() or set(ids)!=set(cells): raise ValueError('metadata IDs must exactly match matrix cell IDs')
            md.index=ids; obs=md.loc[cells].copy()
        else: obs=pd.DataFrame(index=cells)
        a=ad.AnnData(matrix,obs=obs,var=var)
        if fmt=='10x' and source_kind=='unknown': raise ValueError('source_kind conflicts with known 10x counts')
        kind=source_kind or ('counts' if fmt=='10x' else 'unknown')
        if kind=='counts': _check_counts(a.X)
        sources={'X':{'kind':kind}}; defaults={'source':'X'}
        if fmt=='10x':
            a.layers['counts']=a.X.copy()   # own buffer: in-place work on X never changes counts
            sources['layer:counts']={'kind':'counts'}
            defaults['source']='layer:counts'
        _registry.update_root(a,{_registry.SOURCES:sources,_registry.DEFAULTS:defaults,'schema_version':_registry.SCHEMA_VERSION,_registry.IMPORT:{'format':'10x-mtx' if fmt=='10x' else 'mtx'}})
        return sctidy_object(a)
    raise ValueError(f'unsupported format {format!r}')


# read_sc_object platforms: the load_samples/run_omics_workflow platforms plus 'auto' and 'bulk'.
READ_PLATFORMS = ('auto',) + PLATFORMS + ('bulk',)
VALUE_TYPES = ('counts', 'tpm', 'fpkm', 'protein', 'log_expression')
BULK_ORIENTATIONS = ('genes_by_samples', 'samples_by_genes')



def read_h5ad_dict(directory):
    """Reads a directory written by ``sctidy_dict.write_h5ad`` back into a dict of objects.

    Parameters
    ----------
    directory : required
        Directory holding ``sctidy_dict.json`` and one ``.h5ad`` per key.

    Returns
    -------
    ``sctidy_dict`` ``{key: sctidy_object}`` in the saved key order.

    Examples
    --------
    >>> from sctidy.io.object_io import read_h5ad_dict
    >>> samples = read_h5ad_dict('samples_h5ad')
    """
    from sctidy.core._h5ad_io import read_dict_manifest
    from sctidy.core.tidy_dict import sctidy_dict
    keys, paths = read_dict_manifest(directory)
    return sctidy_dict((key, _manifest(ad.read_h5ad(paths[key]))) for key in keys)


@single_threaded
def read_sc_object(path, *, platform='auto', format='auto', object_name=None, assay=None,
                   source_kind=None, rscript=None, timeout=None, matrix_file=None, feature_file=None,
                   barcode_file=None, metadata_file=None, orientation=None, metadata_id_column='obs_id',
                   counts_layer=None, data_layer=None, scale_layer=None, x=None, reductions=None,
                   feature_policy=None, value_type=None, samples=None, gene_column=None,
                   rename_columns=True, cache_h5ad=True, workflow=None, species=None,
                   **platform_options):
    """Read one single-cell, spatial or bulk input, or a saved sctidy_object, into one sctidy_object.

    A saved sctidy_object is an ``.h5ad`` written by ``write_h5ad``; its
    ``uns['sctidy']`` registry and analysis results from any number of completed
    steps (such as ``run_velocity``) are restored with it.

    platform
        Same values as ``load_samples``/``run_omics_workflow`` plus 'auto'
        (default) and 'bulk'. '10x_chromium': the single-cell reader for h5ad,
        10x H5/MTX, MTX, CSV/TSV matrices and trusted R objects (RDS/RData).
        'visium', 'visium_hd', 'stereoseq': the spatial readers; their options
        (``sample_id``, ``bin_size``, ``library_id``, ...) are passed through
        ``platform_options``. 'bulk': a samples-by-genes table, see below.
        'auto' uses directory signatures and file extensions, never expression
        values: Visium/Visium HD directories and SAW ``.gef``/``.gem[.gz]``
        go to the spatial readers, every other input is read by format as
        '10x_chromium'.

    R inputs
        R first reports the object class. Seurat objects always use the Seurat
        path: one assay (default DefaultAssay), mandatory ``counts_layer``
        (default 'counts'), optional ``data_layer``/``scale_layer``, ``x`` in
        counts/data/scale, ``reductions`` (default True; a missing 'umap'
        reduction warns) and ``feature_policy`` ('strict' or 'union' for split
        counts). SingleCellExperiment objects and matrices use the generic
        path; a matrix requires ``orientation`` ('features_by_cells' or
        'cells_by_features'). Seurat-only options raise for them, and any other
        class raises with its class name. Rscript is located from ``rscript=``,
        then $SCTIDY_RSCRIPT, $R_HOME/bin/Rscript, an Rscript next to the
        running Python, and PATH. R deserialization is not a sandbox: read
        trusted files only. See docs/OBJECT_IMPORT.md.

    Bulk (platform='bulk')
        A CSV/TSV[.gz] table. ``value_type`` is required: 'counts' (finite
        non-negative integers), 'tpm', 'fpkm' (finite, non-negative),
        'protein' (non-negative, missing allowed) or 'log_expression'
        (missing allowed). ``orientation`` is 'genes_by_samples' (default)
        or 'samples_by_genes'; the first column holds the row IDs and every
        other column must be numeric. For genes_by_samples tables with
        annotation columns, ``gene_column`` names the gene ID column and other
        text columns become ``var`` annotations. ``samples`` (DataFrame indexed
        by sample ID, or a CSV/TSV whose first column is the sample ID) must
        list exactly the matrix samples. Duplicate IDs raise. The object is
        samples x genes and ``uns['sctidy']`` records data_type='bulk' and value_type.

    Column names
        ``rename_columns=True`` (default) renames obs/var metadata columns to
        scTidy names (``column_names.standardize_column_names``): ``'.'`` ->
        ``'_'`` (``percent.mt`` -> ``pct_mt``), Seurat ``RNA_snn_res.0.5`` ->
        ``seurat_louvain_res_0_5`` (algorithm from the Seurat command log when it
        covers the column, else inferred as Louvain), scanpy ``leiden`` ->
        ``scanpy_leiden_res_{r}``, scanpy cell QC (``total_counts`` ->
        ``nCount_RNA``, checked against counts), cell-cycle and Scrublet
        columns. Bulk objects (including the ``samples`` table) only get the
        ``'.'`` -> ``'_'`` rule. One ColumnsRenamedWarning lists every change
        and the mapping is kept in ``uns['sctidy']['import']['renamed_columns']``.
        A scanpy QC column whose Seurat twin is present (``percent.mt`` +
        ``pct_counts_mt``, ``nCount_RNA`` + ``total_counts``, ...) is merged into
        the canonical name when the values agree (status ``merged``) and raises
        otherwise. ``rename_columns=False`` applies only the syntactic rule:
        every ``'.'`` in an obs/var column name becomes ``'_'`` (``percent.mt``
        -> ``percent_mt``, ``RNA_snn_res.0.5`` -> ``RNA_snn_res_0_5``), with no
        fixed QC, cluster, scanpy QC, cell-cycle or Scrublet renames; collisions
        raise, and the warning and uns record are the same.

    Parameters
    ----------
    path : required
        Input file or directory.
    platform : default 'auto'
        ``'auto'``, ``'10x_chromium'``, ``'visium'``, ``'visium_hd'``, ``'stereoseq'`` or
        ``'bulk'``. ``'10x_chromium'`` is the single-cell reader (h5ad, 10x H5/MTX, MTX, CSV/TSV,
        RDS/RData). ``'auto'`` uses directory signatures and file extensions, never expression
        values: Visium/Visium HD directories and ``.gef``/``.gem[.gz]`` (Stereo-seq) go to the
        spatial readers; every other file or directory (h5ad, RDS/RData, 10x H5/MTX, CSV/TSV) is
        read by format as ``'10x_chromium'``. A bulk table needs ``platform='bulk'``. The former
        name ``data_type`` and the value ``'single_cell'`` raise with this hint.
    format : default 'auto'
        Single-cell format: ``'auto'``, ``'h5ad'``, ``'10x'``, ``'mtx'``, ``'csv'``, ``'tsv'``,
        ``'rds'``, ``'rdata'`` or ``'rda'``; for bulk ``'auto'``, ``'csv'`` or ``'tsv'``; must stay
        ``'auto'`` for spatial platforms.
    object_name : default None
        Object to read from an RData/rda file (required when it holds several objects); R inputs
        only.
    assay : default None
        Seurat/SingleCellExperiment assay; R inputs only.
    source_kind : default None
        Declared kind of ``X``: ``'counts'`` (validated as finite non-negative integers) or
        ``'unknown'``; not accepted for Seurat objects.
    rscript : default None
        Rscript path for R inputs; ``None`` searches ``$SCTIDY_RSCRIPT``, ``$R_HOME/bin/Rscript``,
        an Rscript next to Python, then ``PATH``.
    timeout : default None
        R call timeout in seconds (R inputs only); ``None`` means 120.
    matrix_file : default None
        Explicit matrix inside a directory: MTX file (needs ``feature_file``, ``barcode_file``,
        ``orientation``), named CSV/TSV matrix, or for spatial types the matrix passed to the
        platform reader.
    feature_file : default None
        Feature table for an explicit MTX.
    barcode_file : default None
        Barcode table for an explicit MTX.
    metadata_file : default None
        CSV/TSV cell metadata for MTX/delimited inputs; IDs must match the matrix cell IDs exactly.
        Relative ``matrix_file``, ``feature_file``, ``barcode_file`` and ``metadata_file`` paths
        are resolved against ``path`` (its parent folder when ``path`` is a file), not the working
        directory.
    orientation : default None
        Matrix orientation: ``'features_by_cells'`` or ``'cells_by_features'`` (delimited matrices,
        explicit MTX, R matrices); for bulk ``'genes_by_samples'`` (default) or
        ``'samples_by_genes'``.
    metadata_id_column : default 'obs_id'
        Cell ID column in ``metadata_file``.
    counts_layer : default None
        Seurat counts layer; ``None`` means ``'counts'``. Seurat only. When the counts layer
        (Seurat, or a SingleCellExperiment ``counts`` assay) holds log-normalized values instead of
        integers, as written by Seurat LogNormalize (``log(1 + counts / total * scale factor)``) or
        the same with log2 or log10, the raw counts are reconstructed exactly and a warning says
        so: each cell's smallest nonzero value is taken as a count of 1, and the base is used only
        when all value ratios are integers and every cell gives the same scale factor.
        ``layers['data']`` then becomes LogNormalize of the reconstructed counts,
        ``obs['nCount_<assay>']`` their totals (former values in ``nCount_<assay>_stored``), and
        the check results go to ``uns['sctidy']['import']['counts_reconstructed']``. Other
        non-integer counts raise.
    data_layer : default None
        Seurat normalized layer -> ``layers['data']``. ``None`` imports ``'data'`` when present
        (registered ``log1p_normalized`` only when the assay's NormalizeData command is
        LogNormalize and the values equal log1p(counts / total * scale.factor), else ``unknown``);
        ``False`` skips it; a name selects that layer. Seurat only.
    scale_layer : default None
        Seurat scaled layer -> ``layers['scaled']`` in the ``scale_data(mask_var=...)`` layout: the
        scaled features stored for every cell, other features unstored; cells missing from the
        layer are NaN (features and missing cells in ``uns['sctidy']['import']['scale_data']``).
        ``None`` imports ``'scale.data'`` when present, ``False`` skips it, a name selects that
        layer. Seurat only.
    x : default None
        Seurat layer placed in ``X``: ``'counts'``, ``'data'`` or ``'scale'``; ``None`` means
        ``'counts'``. A SCTransform assay is never the counts source: with an SCT DefaultAssay the
        raw counts come from its RNA (umi) assay, ``assay=<SCT assay>`` raises, and the SCT assay
        is imported as ``layers['sct_counts']``/``layers['sct_data']`` (genes outside it 0,
        ``var['sct_modeled']``) and ``obsm['sct_scale_data']`` (missing cells NaN), as written by
        ``run_sctransform``; a single SCT model's feature attributes become ``var['sct_*']``
        (``sct_theta``, ``sct_intercept``, ...), and every model's settings and cell attributes are
        kept in ``uns['sctidy']['import']['sct']['models']``. Seurat variable features set
        ``var['highly_variable']``.
    reductions : default None
        Bool; import Seurat reductions; ``None`` means ``True``. Each reduction keeps its
        embeddings in ``obsm['X_<name>']`` and its Seurat key, assay, stdev and ``total.variance``
        in ``uns['sctidy']['reductions'][<name>]``; feature loadings (and projected loadings) go to
        ``varm['PCs']``/``varm['PCs_projected']`` for ``pca`` and ``varm[<name>]`` otherwise, zero
        for features the reduction did not use (listed in ``loadings_features``). Seurat graphs are
        always imported into ``obsp`` under their Seurat names (e.g. ``RNA_snn``, ``RNA_nn``);
        variable features and the command log go to ``uns['sctidy']['import']``.
    feature_policy : default None
        Seurat split-count feature handling: ``'strict'`` or ``'union'``; ``None`` means
        ``'strict'``.
    value_type : default None
        Required for ``platform='bulk'``: ``'counts'``, ``'tpm'``, ``'fpkm'``, ``'protein'`` or
        ``'log_expression'``.
    samples : default None
        Bulk sample metadata: ``DataFrame`` indexed by sample ID or CSV/TSV path whose first column
        is the sample ID; must list exactly the matrix samples.
    gene_column : default None
        Bulk ``genes_by_samples`` tables only: gene ID column; other text columns become ``var``
        annotations.
    rename_columns : default True
        Bool; ``True`` renames obs/var columns to scTidy names via ``standardize_column_names``
        (Seurat/scanpy QC, cluster, cell-cycle and Scrublet names) with one
        ``ColumnsRenamedWarning`` and a record in ``uns['sctidy']['import']['renamed_columns']``;
        ``False`` only replaces ``'.'`` with ``'_'``.
    cache_h5ad : default True
        Bool; ``.rds``, ``.RData`` and ``.rda`` inputs (no effect on other formats). ``True`` loads
        ``<stem>.h5ad`` in the current working directory when it was written by this cache for the
        same R file (absolute path, size, modification time), the same reader options (``assay``,
        ``source_kind``, ``orientation``, the Seurat layer/reduction options and, for RData/rda,
        ``object_name``) and the same scTidy version; otherwise it reads the file through R and
        writes that ``.h5ad`` (record in ``uns['sctidy']['import']['h5ad_cache']``); warnings
        raised by the R import are replayed on each cache hit. Column renaming is applied after the
        cache, so ``rename_columns`` does not invalidate it. A same-name ``.h5ad`` not written by
        the cache is neither read nor overwritten (warning); a failed write warns and returns the R
        result. Both paths print one line saying what happens (converting the R file to the
        ``.h5ad``, or loading the ``.h5ad``). ``False`` always reads through R and writes nothing.
    workflow : default None
        Workflow profile for the read object (``'sctidy'``, ``'seurat_default'`` or
        ``'scanpy_default'``; see ``set_workflow``). ``None`` keeps a profile saved with the
        object, else infers one from its processing results: scTidy history -> ``'sctidy'``
        (``'scanpy_default'`` when every scTidy clustering used the Scanpy route); Seurat
        clustering columns, graphs or command log -> ``'seurat_default'`` (``'sctidy'`` when the
        logged ``FindClusters`` ran Leiden with ``leiden_method='igraph'``); Scanpy neighbours,
        clustering, markers, ``log1p`` or HVG results -> ``'scanpy_default'``; raw counts or both
        Seurat and Scanpy results -> none (the ``'sctidy'`` default applies). An inferred or
        missing choice warns once; the choice and its evidence are recorded in
        ``uns['sctidy']['import']['workflow']``.
    species : default None
        ``'human'`` or ``'mouse'``, recorded on the object (``uns['sctidy']['species']``, see
        ``set_species``); it must agree with a species saved with the object and with its Ensembl
        gene IDs. ``None`` keeps a saved species, else takes it from the Ensembl gene IDs (``ENSG``
        human, ``ENSMUSG`` mouse), else leaves it unrecorded: functions that need it then raise
        until ``set_species`` is called.
    **platform_options
        Forwarded to ``read_visium``, ``read_visium_hd`` or ``read_stereoseq`` for spatial
        platforms (e.g. ``sample_id``, ``bin_size``, ``library_id``); rejected for other platforms.

    Returns
    -------
    ``sctidy_object``.

    Examples
    --------
    >>> from sctidy.io.object_io import read_sc_object
    >>> obj = read_sc_object('pbmc_filtered.h5ad', format='h5ad')
    """
    if 'data_type' in platform_options:
        raise TypeError("data_type was renamed to platform: platform='auto' (default), '10x_chromium' "
                        "(former 'single_cell'), 'visium', 'visium_hd', 'stereoseq' or 'bulk'")
    if platform == 'single_cell':
        raise ValueError("platform='single_cell' was renamed: use platform='10x_chromium' (or the default "
                         "'auto', which reads h5ad/RDS/RData/CSV/10x matrices by format)")
    if not isinstance(platform, str) or platform not in READ_PLATFORMS:
        raise ValueError(f'platform must be one of {READ_PLATFORMS}, got {platform!r}')
    if not isinstance(rename_columns, (bool, np.bool_)):
        raise TypeError('rename_columns must be True or False')
    if not isinstance(cache_h5ad, (bool, np.bool_)):
        raise TypeError('cache_h5ad must be True or False')
    if workflow is not None:
        _workflow.check_workflow(workflow)
        if platform == 'bulk':
            raise ValueError("workflow applies to single-cell and spatial reads, not platform='bulk'")
    result = _read_object(path, platform=platform, format=format, object_name=object_name,
        assay=assay, source_kind=source_kind, rscript=rscript, timeout=timeout, matrix_file=matrix_file,
        feature_file=feature_file, barcode_file=barcode_file, metadata_file=metadata_file,
        orientation=orientation, metadata_id_column=metadata_id_column, counts_layer=counts_layer,
        data_layer=data_layer, scale_layer=scale_layer, x=x, reductions=reductions,
        feature_policy=feature_policy, value_type=value_type, samples=samples, gene_column=gene_column,
        cache_h5ad=bool(cache_h5ad), **platform_options)
    _warn_workflows({None: _import_workflow(result, workflow)}, 'read_sc_object')
    result = _rename_read(result, rename_columns)
    record_default_sample(result)
    found = resolve_species(species, result, caller='read_sc_object', required=False)
    if found is not None:
        record_species(getattr(result, 'adata', result), found)
    return result


def _read_object(path, *, platform, format, object_name, assay, source_kind, rscript, timeout,
                 matrix_file, feature_file, barcode_file, metadata_file, orientation,
                 metadata_id_column, counts_layer, data_layer, scale_layer, x, reductions,
                 feature_policy, value_type, samples, gene_column, cache_h5ad=False, **platform_options):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    single_cell_args = {'object_name': object_name, 'assay': assay, 'source_kind': source_kind,
                        'rscript': rscript, 'timeout': timeout, 'feature_file': feature_file,
                        'barcode_file': barcode_file, 'metadata_file': metadata_file,
                        'counts_layer': counts_layer, 'data_layer': data_layer, 'scale_layer': scale_layer,
                        'x': x, 'reductions': reductions, 'feature_policy': feature_policy}
    if metadata_id_column != 'obs_id':
        single_cell_args['metadata_id_column'] = metadata_id_column
    bulk_args = {'value_type': value_type, 'samples': samples, 'gene_column': gene_column}
    if platform == 'auto':
        platform = _platform_signature(p)
    if platform == 'bulk':
        _reject(single_cell_args, 'single-cell/R inputs', platform)
        _reject(platform_options, 'spatial inputs', platform)
        if matrix_file is not None:
            raise ValueError("matrix_file does not apply to platform='bulk'; pass the table path")
        return _read_bulk(p, format=format, value_type=value_type, samples=samples,
                          orientation=orientation, gene_column=gene_column)
    _reject(bulk_args, "platform='bulk'", platform)
    if platform == '10x_chromium':
        if platform_options:
            raise TypeError(f'unexpected keyword arguments for single-cell inputs: {sorted(platform_options)}')
        if timeout is not None:
            _check_timeout(timeout)
        seurat = _r_options(assay, 120 if timeout is None else timeout,
                            counts_layer=counts_layer, data_layer=data_layer, scale_layer=scale_layer,
                            x=x, reductions=reductions, feature_policy=feature_policy)
        return _read_single_cell(p, format=format, object_name=object_name, assay=assay,
                                 source_kind=source_kind, rscript=rscript, matrix_file=matrix_file,
                                 feature_file=feature_file, barcode_file=barcode_file,
                                 metadata_file=metadata_file, orientation=orientation,
                                 metadata_id_column=metadata_id_column, timeout=timeout, seurat=seurat,
                                 cache_h5ad=cache_h5ad)
    _reject(single_cell_args, 'single-cell/R inputs', platform)
    if orientation is not None:
        raise ValueError(f'orientation does not apply to platform={platform!r}')
    if format != 'auto':
        raise ValueError(f"format does not apply to platform={platform!r}; leave format='auto'")
    if matrix_file is not None:
        platform_options['matrix_file'] = matrix_file
    # Lazy imports avoid the spatial_io -> object_io dependency cycle.
    from sctidy.io.spatial_io import read_visium, read_visium_hd, read_stereoseq
    readers = {'visium': read_visium, 'visium_hd': read_visium_hd, 'stereoseq': read_stereoseq}
    return sctidy_object(readers[platform](p, **platform_options))


def _reject(arguments, owner, platform):
    given = sorted(name for name, value in arguments.items() if value is not None)
    if given:
        raise ValueError(f'{given} apply only to {owner}, not platform={platform!r}')


def _platform_signature(p):
    if p.is_dir():
        selected_hd = p.name in ('square_002um', 'square_008um', 'square_016um')
        hd = (p / 'binned_outputs').is_dir() or p.name == 'binned_outputs' or selected_hd
        spatial = p / 'spatial'
        visium = any((spatial / name).is_file() for name in (
            'tissue_positions.csv', 'tissue_positions_list.csv'))
        if hd and visium and not selected_hd:
            raise ValueError('ambiguous Visium/HD directory; specify platform')
        if hd:
            return 'visium_hd'
        if visium:
            return 'visium'
        # No spatial signature: a 10x matrix directory (or one holding an h5ad) is read by format.
        return '10x_chromium'
    name = p.name.lower()
    if name.endswith(('.gef', '.gem', '.gem.gz')):
        # SAW GEF (HDF5) and GEM are Stereo-seq-specific matrix formats.
        return 'stereoseq'
    # h5ad, RDS/RData, 10x H5 and CSV/TSV are read by format on the single-cell path;
    # serialized objects already carry their coordinates/metadata.
    return '10x_chromium'


def _check_value_type(value_type):
    if value_type is None:
        raise ValueError(f"platform='bulk' requires value_type, one of {VALUE_TYPES}")
    if value_type not in VALUE_TYPES:
        raise ValueError(f'value_type must be one of {VALUE_TYPES}, got {value_type!r}')


def _check_bulk_values(values, value_type):
    missing = np.isnan(values)
    if value_type in ('counts', 'tpm', 'fpkm') and missing.any():
        raise ValueError(f'{value_type} values must not be missing')
    finite = values[~missing]
    if not np.isfinite(finite).all():
        raise ValueError(f'{value_type} values must be finite')
    if value_type != 'log_expression' and (finite < 0).any():
        raise ValueError(f'{value_type} values must be non-negative')
    if value_type == 'counts' and not np.equal(finite, np.floor(finite)).all():
        raise ValueError("value_type='counts' requires non-negative integers; "
                         "use value_type='tpm'/'fpkm'/'log_expression' for other scales")


def _duplicates(ids, label):
    ids = pd.Index(ids)
    dup = ids[ids.duplicated()].unique().tolist()
    if dup:
        raise ValueError(f'duplicate {label} IDs: {dup[:10]}' + (' ...' if len(dup) > 10 else ''))


def _sample_metadata(samples, ids):
    if samples is None:
        return pd.DataFrame(index=pd.Index(ids))
    if isinstance(samples, (str, Path)):
        sep = '\t' if '.tsv' in str(samples).lower() else ','
        frame = pd.read_csv(samples, sep=sep, dtype={0: str}, keep_default_na=False, na_values=[''])
        frame = frame.set_index(frame.columns[0])
    elif isinstance(samples, pd.DataFrame):
        frame = samples
    else:
        raise TypeError('samples must be a DataFrame indexed by sample ID or a CSV/TSV path')
    sample_index = _bulk_ids(frame.index, 'samples')
    have, need = set(sample_index), list(map(str, ids))
    missing = [s for s in need if s not in have]
    extra = [s for s in map(str, frame.index) if s not in set(need)]
    if missing or extra:
        raise ValueError('sample IDs must match the matrix exactly; '
                         f'missing from samples: {missing}; not in the matrix: {extra}')
    frame = frame.copy()
    frame.index = sample_index
    return _copy_metadata(frame.loc[need])


def _bulk_object(values, sample_ids, gene_ids, value_type, *, obs=None, var=None, fmt=None):
    _check_value_type(value_type)
    sample_ids = pd.Index(sample_ids).astype(str)
    gene_ids = pd.Index(gene_ids).astype(str)
    _duplicates(sample_ids, 'sample')
    _duplicates(gene_ids, 'gene')
    values = np.array(values, dtype=float)    # own copy: the object never aliases the caller's data
    if values.shape != (len(sample_ids), len(gene_ids)) or 0 in values.shape:
        raise ValueError('bulk values must be a nonempty samples x genes matrix matching the IDs')
    _check_bulk_values(values, value_type)
    var = pd.DataFrame(index=gene_ids) if var is None else var
    a = ad.AnnData(X=values, obs=obs if obs is not None else pd.DataFrame(index=sample_ids), var=var)
    sources = {'X': {'kind': value_type}}
    default = 'X'
    if value_type == 'counts':
        a.layers['counts'] = a.X.copy()
        sources['layer:counts'] = {'kind': 'counts'}
        default = 'layer:counts'
    updates = {'schema_version': _registry.SCHEMA_VERSION, 'data_type': 'bulk', 'value_type': value_type,
               _registry.SOURCES: sources, _registry.DEFAULTS: {'source': default}}
    if fmt is not None:
        updates[_registry.IMPORT] = {'format': fmt}
    _registry.update_root(a, updates)
    return sctidy_object(a)


def _numeric(column):
    text = column.astype(str).str.strip()
    out = pd.to_numeric(text.where(text != ''), errors='coerce')
    bad = out.isna() & (text != '') & ~text.str.upper().isin(['NA', 'NAN'])
    return out, bool(bad.any())


def _read_bulk(p, *, format, value_type, samples, orientation, gene_column):
    _check_value_type(value_type)
    fmt = format.lower()
    if fmt == 'auto':
        name = p.name.lower()
        fmt = 'tsv' if '.tsv' in name or '.txt' in name else 'csv' if '.csv' in name else None
        if fmt is None:
            raise ValueError("bulk input must be a CSV/TSV table; set format='csv' or 'tsv'")
    if fmt not in ('csv', 'tsv') or not p.is_file():
        raise ValueError('bulk input must be a CSV/TSV file')
    orientation = 'genes_by_samples' if orientation is None else orientation
    if orientation not in BULK_ORIENTATIONS:
        raise ValueError(f'bulk orientation must be one of {BULK_ORIENTATIONS}')
    sep = '\t' if fmt == 'tsv' else ','
    table, _ = _matrix_table(p, sep, gene_column=gene_column)
    if gene_column is not None:
        if orientation != 'genes_by_samples':
            raise ValueError("gene_column applies only to orientation='genes_by_samples'")
        if gene_column not in table.columns:
            raise ValueError(f'gene_column {gene_column!r} not in the table columns')
        id_column = gene_column
    else:
        id_column = table.columns[0]
    ids = table[id_column]
    if (ids.str.strip() == '').any():
        raise ValueError('row IDs must be nonempty')
    numeric, text = {}, []
    for column in table.columns:
        if column == id_column:
            continue
        values, bad = _numeric(table[column])
        if bad:
            text.append(column)
        else:
            numeric[column] = values
    if text and gene_column is None:
        raise ValueError(f'non-numeric value columns {text}; pass gene_column= to name the gene ID '
                         'column (other text columns are kept as gene annotations)')
    if not numeric:
        raise ValueError('bulk table has no numeric value columns')
    values = pd.DataFrame(numeric).to_numpy(dtype=float)
    if orientation == 'genes_by_samples':
        sample_ids, gene_ids, values = list(numeric), ids.tolist(), values.T
        var = None
        if text:
            _duplicates(gene_ids, 'gene')
            var = _copy_metadata(table[text].set_axis(pd.Index(gene_ids, dtype=str)).replace('', np.nan))
    else:
        sample_ids, gene_ids, var = ids.tolist(), list(numeric), None
    _duplicates(sample_ids, 'sample')
    obs = _sample_metadata(samples, sample_ids)
    return _bulk_object(values, sample_ids, gene_ids, value_type, obs=obs, var=var, fmt=fmt)
