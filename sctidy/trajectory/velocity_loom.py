"""Read spliced/unspliced counts from existing velocyto loom files into a scTidy object.

For data that did not go through the scTidy FASTQ workflow: velocyto ``run10x`` /
``run`` output (or any loom with ``spliced`` and ``unspliced`` layers) is matched
to the cells and genes of an object that was loaded, QC-filtered, clustered and
embedded elsewhere (``load_samples``, an h5ad, a converted Seurat object).
Only layers are added; X, obs, var, embeddings, graphs and records are kept.
``find_loom_paths`` collects the looms of a velocyto output folder into the
``{sample: loom}`` mapping that ``add_velocity_layers_from_loom`` takes.
scTidy still does not run velocyto itself.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from sctidy.core._api_utils import single_cell_only
from sctidy.core._boundary import sctidy_io
from sctidy.core._threads import single_threaded
from sctidy.core import _registry

__all__ = ['add_velocity_layers_from_loom', 'find_loom_paths']

_LAYERS = ('spliced', 'unspliced', 'ambiguous')
_REQUIRED = ('spliced', 'unspliced')
_BARCODE = re.compile(r'[ACGTN]{6,}')
_CHUNK_ELEMENTS = 1 << 25     # dense loom block read at once (~128 MB of float32)


def _text(values):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def _barcode_key(name, sample=None):
    """Matching key of a cell name: the bare barcode (last run of >= 6 ACGTN, no '-<n>' suffix).

    ``sample`` is removed first when it is a ``_``/``:``-delimited token, so ``S1_AAACCTG-1``,
    ``AAACCTG-1_S1`` and ``S1:AAACCTG-1`` all give ``AAACCTG``. Names without such a run (non-10x
    cell IDs) are matched as they are, minus the sample token and a ``-<n>`` suffix.
    """
    if sample:
        name = re.sub(rf'(^|[_:]){re.escape(sample)}(?=$|[_:])', '', name).strip('_:')
    hits = _BARCODE.findall(name)
    return hits[-1] if hits else (re.sub(r'-\d+$', '', name) or None)


def _loom_samples(cells):
    """Sample names in velocyto CellIDs ``<sample>:<barcode>x`` (empty when CellIDs have no ``:``)."""
    return sorted({cell.rsplit(':', 1)[0] for cell in cells if ':' in cell})


def _names_sample(loom_samples, sample):
    """Whether a CellID sample name contains ``sample`` as a whole ``_``/``-``/``.``-delimited token."""
    token = re.compile(rf'(^|[_.\-]){re.escape(sample)}($|[_.\-])')
    return any(token.search(name) for name in loom_samples)


def _file_note(path):
    """Size and modification time of a loom, to tell a regenerated loom from an older one."""
    stat = Path(path).stat()
    return int(stat.st_size), datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(timespec='seconds')


def find_loom_paths(data_directory, *, pattern=None):
    """Collect velocyto loom files into a ``{sample_id: loom}`` dict for add_velocity_layers_from_loom.

    Two layouts are recognised under ``data_directory``: one subdirectory per sample holding one
    loom at any depth (velocyto ``run10x`` writes ``<sample>/velocyto/<sample>.loom`` into the Cell
    Ranger folder; the sample ID is the subdirectory name, as in ``find_sample_paths``), and
    ``<sample>.loom`` files directly in ``data_directory`` (the sample ID is the file stem). A
    sample with several looms (e.g. a regenerated loom next to the old one) or found in both
    layouts raises ``ValueError`` listing the files; move the unwanted loom or pass the mapping
    by hand. Only the file system is inspected; no loom is opened.

    Parameters
    ----------
    data_directory : required
        Existing directory holding the sample folders or loom files.
    pattern : default None
        Optional regular expression (``re.search``); only matching sample IDs are kept.

    Returns
    -------
    ``sctidy_dict`` mapping sample ID -> absolute loom path (``str``), sorted by sample ID; pass it
    to ``add_velocity_layers_from_loom`` as ``loom_files``.

    Examples
    --------
    >>> from sctidy.trajectory.velocity_loom import find_loom_paths
    >>> loom_paths = find_loom_paths('cellranger_runs')
    >>> obj = obj.add_velocity_layers_from_loom(loom_paths)
    """
    if not isinstance(data_directory, (str, Path)) or not Path(data_directory).is_dir():
        raise ValueError('data_directory must be one existing directory')
    if pattern is not None and not isinstance(pattern, str):
        raise TypeError('pattern must be None or one regular expression string')
    regex = re.compile(pattern) if pattern is not None else None
    root = Path(data_directory).resolve()
    found = {}
    for entry in sorted(root.iterdir()):
        if entry.is_dir():
            looms = sorted(p for p in entry.rglob('*.loom') if p.is_file())
            if looms:
                found.setdefault(entry.name, []).extend(looms)
        elif entry.is_file() and entry.suffix == '.loom':
            found.setdefault(entry.stem, []).append(entry)
    if regex is not None:
        found = {k: v for k, v in found.items() if regex.search(k)}
    several = {k: v for k, v in found.items() if len(v) > 1}
    if several:
        listing = '; '.join(f"{k}: {', '.join(str(p) for p in v)}" for k, v in sorted(several.items()))
        raise ValueError(f'several loom files per sample ({listing}); move the unwanted looms or '
                         'pass loom_files as {sample: path}')
    if not found:
        raise ValueError(f'no loom files found in {root}')
    from sctidy.core.tidy_dict import sctidy_dict
    return sctidy_dict((k, str(found[k][0])) for k in sorted(found))


def _loom_key(cell):
    """velocyto CellID ``<sample>:<barcode>x`` -> bare barcode."""
    tail = cell.rsplit(':', 1)[-1]
    if tail.endswith('x') and _BARCODE.fullmatch(tail[:-1]):
        tail = tail[:-1]
    return _barcode_key(tail)


def _strip_version(name):
    return re.sub(r'\.\d+$', '', name) if re.match(r'^ENS[A-Z]*G\d+\.\d+$', name) else name


def _loom_axes(handle, gene_attribute, path):
    rows = handle.get('row_attrs')
    cols = handle.get('col_attrs')
    if rows is None or cols is None or 'layers' not in handle:
        raise ValueError(f'{path}: not a loom file (row_attrs/col_attrs/layers missing)')
    if 'CellID' not in cols:
        raise ValueError(f'{path}: col_attrs/CellID missing')
    if gene_attribute not in rows:
        raise ValueError(f'{path}: row_attrs/{gene_attribute} missing; available: {sorted(rows)}')
    genes = _text(rows[gene_attribute][()])
    cells = _text(cols['CellID'][()])
    layers = sorted(handle['layers'])
    missing = [k for k in _REQUIRED if k not in layers]
    if missing:
        raise ValueError(f'{path}: loom has no {", ".join(missing)} layer(s); layers present: {layers}')
    for key in layers:
        if key in _LAYERS and handle['layers'][key].shape != (len(genes), len(cells)):
            raise ValueError(f'{path}: layer {key!r} is not genes x cells')
    return genes, cells, layers


def _read_block(dataset, gene_rows, cell_columns, label):
    """genes x cells loom block -> cells x genes CSR, read in fixed windows of loom rows.

    At most ``_CHUNK_ELEMENTS`` values are held densely at a time (whole rows are read because
    loom chunks span cells); the layer is never loaded as a whole.
    """
    n_rows, n_cells = dataset.shape
    step = max(1, _CHUNK_ELEMENTS // max(n_cells, 1))
    order = np.argsort(gene_rows, kind='stable')
    sorted_rows = gene_rows[order]
    pieces = []
    for lo in range(0, n_rows, step):
        hi = min(lo + step, n_rows)
        a, b = np.searchsorted(sorted_rows, [lo, hi])
        if a == b:
            continue
        rows = sorted_rows[a:b]
        block = np.asarray(dataset[lo:hi, :])[rows - lo][:, cell_columns]
        if (not np.isfinite(block).all() or (block < 0).any()
                or not np.equal(block, np.floor(block)).all()):
            raise ValueError(f'{label}: counts must be finite nonnegative integers')
        if block.size and block.max() > np.iinfo(np.int64).max:
            raise ValueError(f'{label}: counts exceed the int64 range')
        pieces.append(sparse.csr_matrix(block.astype(np.int64)))
    stacked = sparse.vstack(pieces, format='csr') if pieces else sparse.csr_matrix(
        (0, len(cell_columns)), dtype=np.int64)
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return sparse.csr_matrix(stacked[inverse].T)


def _sample_cells(obs_names, obs, sample_column, sample, every):
    if every:                      # one loom for all cells: sample_column is not used
        return np.arange(len(obs_names))
    if sample_column not in obs:
        raise ValueError(f'sample_column {sample_column!r} is not an obs column')
    return np.flatnonzero(obs[sample_column].astype(str).to_numpy() == str(sample))


def _match_cells(names, positions, loom_cells, path, sample):
    """Target position -> loom column, by bare barcode within one sample."""
    keys = {}
    for j, cell in enumerate(loom_cells):
        key = _loom_key(cell)
        if key is None:
            raise ValueError(f'{path}: cannot read a barcode from loom CellID {cell!r}')
        if key in keys:
            raise ValueError(f'{path}: barcode {key} occurs twice in the loom')
        keys[key] = j
    target, source, unmatched = [], [], []
    seen = {}
    for i in positions:
        key = _barcode_key(names[i], sample)
        if key is None:
            raise ValueError(f'cannot read a barcode from cell name {names[i]!r}; '
                             'pass loom_files as {sample: path} with sample_column')
        if key in seen:
            raise ValueError(f'cells {names[seen[key]]!r} and {names[i]!r} share barcode {key} within '
                             f'one loom ({path}); give one loom per sample with sample_column')
        seen[key] = i
        j = keys.get(key)
        if j is None:
            unmatched.append(names[i])
        else:
            target.append(i)
            source.append(j)
    return np.asarray(target, dtype=np.intp), np.asarray(source, dtype=np.intp), unmatched


def _match_genes(var_names, var, loom_genes, gene_attribute, var_column):
    target = _text(var[var_column]) if var_column is not None else list(map(str, var_names))
    if gene_attribute == 'Accession':
        target = [_strip_version(g) for g in target]
        loom_genes = [_strip_version(g) for g in loom_genes]
    first = {}
    duplicated = set()
    for j, gene in enumerate(loom_genes):
        if gene in first:
            duplicated.add(gene)
        else:
            first[gene] = j
    # velocyto keeps duplicated gene symbols as separate rows; R make.unique / Seurat style
    # names ('GENE.1') are matched to the n-th occurrence, so the k-th duplicate is 'GENE.k'.
    occurrence = {}
    for j, gene in enumerate(loom_genes):
        if gene in duplicated:
            n = occurrence.get(gene, 0)
            occurrence[gene] = n + 1
            if n:
                for name in (f'{gene}.{n}', f'{gene}-{n}'):
                    first.setdefault(name, j)
    source = np.array([first.get(g, -1) for g in target], dtype=np.intp)
    return source


def _velocyto_note(handle):
    attrs = dict(handle.attrs) if hasattr(handle, 'attrs') else {}
    note = {}
    for key in ('velocyto.__version__', 'velocyto.logic', 'LOOM_SPEC_VERSION', 'CreationDate'):
        if key in attrs:
            value = attrs[key]
            note[key] = value.decode() if isinstance(value, bytes) else str(value)
    return note


@sctidy_io
@single_threaded
@single_cell_only
def add_velocity_layers_from_loom(data, loom_files, *, sample_column='sample_id',
                                  gene_attribute='Gene', var_column=None, layers=('spliced', 'unspliced'),
                                  min_cell_fraction=0.9, overwrite=False):
    """Add ``spliced``/``unspliced`` (optionally ``ambiguous``) count layers from velocyto loom files.

    For data that was not processed by the scTidy FASTQ workflow. Cells are matched by their bare
    barcode (the last run of at least six ``ACGTN``, without the ``-1`` suffix), so ``AAACCTG-1``,
    ``S1_AAACCTG-1``, ``AAACCTG-1_S1`` and ``S1:AAACCTG-1`` all match velocyto's ``S1:AAACCTGx``;
    with several samples each loom is matched only against the cells of its sample. Genes are
    matched by name (``gene_attribute='Gene'``, with R ``make.unique`` duplicates ``GENE.1`` /
    ``GENE-1``) or by Ensembl accession without version (``'Accession'``). Cells or genes missing
    from the loom get zero counts and are listed in the record. A loom whose CellID sample name
    contains another key of the mapping but not its own raises (looms swapped between samples);
    other CellID sample names (``velocyto run`` names cells after the BAM file) are recorded. Only the requested layers of matched cells and genes are read;
    the loom main matrix, velocyto's clusters and embeddings and other loom attributes are not
    kept. X, obs, var, embeddings, graphs and other layers are kept unchanged; nothing is
    normalised, fitted or saved.

    Parameters
    ----------
    data : required
        Single-cell ``sctidy_object`` or in-memory AnnData whose cells are a subset of the loom
        cells (e.g. after QC, clustering and UMAP).
    loom_files : required
        One loom path (all cells from one sample), or a mapping ``sample -> loom path`` whose keys
        are values of ``obs[sample_column]`` (e.g. from ``find_loom_paths``). Each loom needs
        ``spliced`` and ``unspliced`` layers, ``col_attrs/CellID`` and
        ``row_attrs/<gene_attribute>``.
    sample_column : default 'sample_id'
        Obs column naming the sample of each cell; used with a mapping of looms. ``None`` with a
        mapping is an error; a single path ignores it and matches all cells.
    gene_attribute : default 'Gene'
        Loom gene attribute to match: ``'Gene'`` (symbols, velocyto default) or ``'Accession'``
        (Ensembl IDs; version suffixes are dropped on both sides).
    var_column : default None
        Var column holding the gene names or IDs to match; ``None`` uses ``var_names``.
    layers : default ('spliced', 'unspliced')
        Loom layers to add: ``spliced`` and ``unspliced``, plus ``'ambiguous'`` if requested (only
        for count-proportion checks; scVelo does not use it). ``ambiguous`` is skipped when a loom
        has no such layer.
    min_cell_fraction : default 0.9
        Number in (0, 1]; error when fewer than this fraction of cells (per sample) is found in its
        loom, which usually means the wrong loom or a barcode mismatch.
    overwrite : default False
        Bool; allow replacing existing ``spliced``/``unspliced``/``ambiguous`` layers (e.g. with a
        regenerated loom). The record is replaced; the history keeps both calls.

    Returns
    -------
    ``sctidy_object`` (a new object sharing nothing mutable with the input) with integer sparse
    ``layers['spliced']``, ``layers['unspliced']`` (and ``ambiguous`` if requested), the layers
    registered as counts in ``uns['sctidy']['sources']``, and a record (loom paths, file size and
    modification time, CellID sample names, velocyto version, matched and missing cells/genes per
    sample) in ``uns['sctidy']['analyses']['velocity_loom']``.

    Examples
    --------
    >>> from sctidy.trajectory.velocity_loom import add_velocity_layers_from_loom
    >>> obj = add_velocity_layers_from_loom(obj, {'S1': 'velocyto/S1.loom', 'S2': 'velocyto/S2.loom'}, sample_column='sample_id')
    """
    import anndata as ad
    import h5py
    from sctidy.core.single_cell import _validate
    from sctidy.trajectory.velocity_analysis import _model_copy, _preparation_registry
    if not isinstance(data, ad.AnnData):
        raise TypeError('data must be a sctidy_object or AnnData')
    _validate(data)
    if data.isbacked:
        raise ValueError('backed input is unsupported; call .to_memory() first')
    _preparation_registry(data)
    if type(overwrite) is not bool:
        raise TypeError('overwrite must be bool')
    if gene_attribute not in ('Gene', 'Accession'):
        raise ValueError("gene_attribute must be 'Gene' or 'Accession'")
    if var_column is not None and var_column not in data.var:
        raise ValueError(f'var_column {var_column!r} is not a var column')
    if isinstance(layers, str):
        layers = (layers,)
    layers = tuple(layers)
    if (not layers or len(set(layers)) != len(layers) or any(k not in _LAYERS for k in layers)
            or any(k not in layers for k in _REQUIRED)):
        raise ValueError("layers must contain 'spliced' and 'unspliced' and only "
                         "'spliced', 'unspliced', 'ambiguous'")
    if (isinstance(min_cell_fraction, (bool, np.bool_)) or not isinstance(min_cell_fraction, (int, float))
            or not 0 < min_cell_fraction <= 1):
        raise ValueError('min_cell_fraction must be a number in (0, 1]')
    present = [k for k in _LAYERS if k in data.layers]
    if present and not overwrite:
        raise FileExistsError(f'layers {present} exist; set overwrite=True to replace them')
    if isinstance(loom_files, (str, Path)):
        groups = {None: Path(loom_files)}
    elif isinstance(loom_files, Mapping) and loom_files:
        if sample_column is None:
            raise ValueError('a mapping of looms needs sample_column')
        groups = {str(k): Path(v) for k, v in loom_files.items()}
    else:
        raise TypeError('loom_files must be a path or a non-empty mapping sample -> path')
    for path in groups.values():
        if not path.is_file():
            raise FileNotFoundError(f'loom file not found: {path}')
    if len(set(groups.values())) != len(groups):
        raise ValueError('the same loom file is given for two samples')

    names = list(map(str, data.obs_names))
    n_obs, n_vars = data.n_obs, data.n_vars
    triplets = {k: ([], [], []) for k in layers}
    covered = np.zeros(n_obs, dtype=bool)
    matched = np.zeros(n_obs, dtype=bool)
    per_sample, notes, found_layers = [], {}, None
    for sample, path in groups.items():
        positions = _sample_cells(names, data.obs, sample_column, sample, sample is None)
        if positions is None or not len(positions):
            raise ValueError(f'no cells of sample {sample!r} in obs[{sample_column!r}]')
        if covered[positions].any():
            raise ValueError(f'sample {sample!r} overlaps cells of another sample')
        covered[positions] = True
        with h5py.File(path, 'r') as handle:
            genes, cells, available = _loom_axes(handle, gene_attribute, path)
            loom_samples = _loom_samples(cells)
            if sample is not None and loom_samples and not _names_sample(loom_samples, sample):
                swapped = [k for k in groups if k != sample and _names_sample(loom_samples, k)]
                if swapped:
                    raise ValueError(f'{path} is given for sample {sample!r} but its CellIDs '
                                     f"({', '.join(loom_samples)}) name sample(s) {swapped}; "
                                     'check the sample-to-loom mapping')
            wanted = [k for k in layers if k in available]
            found_layers = wanted if found_layers is None else [k for k in found_layers if k in wanted]
            target, source, unmatched = _match_cells(names, positions, cells, path, sample)
            matched[target] = True
            fraction = len(target) / len(positions)
            if fraction < min_cell_fraction:
                examples = ', '.join(unmatched[:3])
                raise ValueError(f'{path}: only {len(target)} of {len(positions)} cells '
                                 f'({fraction:.1%}) found in the loom (min_cell_fraction='
                                 f'{min_cell_fraction}); unmatched e.g. {examples}. Check the '
                                 'sample-to-loom mapping and cell names.')
            gene_source = _match_genes(data.var_names, data.var, genes, gene_attribute, var_column)
            has_gene = gene_source >= 0
            if not has_gene.any():
                raise ValueError(f'{path}: no genes match row_attrs/{gene_attribute}; try '
                                 "gene_attribute='Accession' or var_column")
            gene_rows = gene_source[has_gene]
            gene_cols = np.flatnonzero(has_gene)
            cell_order = np.argsort(source, kind='stable')
            for key in wanted:
                block = _read_block(handle['layers'][key], gene_rows, source[cell_order],
                                    f'{path} layer {key}').tocoo()
                triplets[key][0].append(target[cell_order][block.row])
                triplets[key][1].append(gene_cols[block.col])
                triplets[key][2].append(block.data)
            notes[str(path)] = _velocyto_note(handle)
        size, modified = _file_note(path)
        per_sample.append({'sample': 'all' if sample is None else sample, 'loom': str(path),
                           'loom_bytes': size, 'loom_modified': modified,
                           'loom_sample': ','.join(loom_samples),
                           'cells': len(positions), 'matched_cells': len(target),
                           'missing_cells': len(unmatched), 'loom_cells': len(cells),
                           'matched_genes': int(has_gene.sum()), 'missing_genes': int((~has_gene).sum()),
                           'layers': ','.join(wanted)})
    if not covered.all():
        rest = [names[i] for i in np.flatnonzero(~covered)[:3]]
        raise ValueError(f'{int((~covered).sum())} cells belong to no loom sample, e.g. {rest}')
    found_layers = [k for k in layers if k in (found_layers or [])]
    missing_required = [k for k in _REQUIRED if k not in found_layers]
    if missing_required:
        raise ValueError(f'layers {missing_required} are absent from at least one loom')

    result = _model_copy(data)
    for key in found_layers:
        rows, cols, vals = (np.concatenate(part) if part else np.empty(0) for part in triplets[key])
        result.layers[key] = sparse.csr_matrix((vals.astype(np.int64), (rows.astype(np.intp),
                                                cols.astype(np.intp))), shape=(n_obs, n_vars))
    if 'ambiguous' in layers and 'ambiguous' not in found_layers:
        result.layers.pop('ambiguous', None)
    reg = dict(_registry.root(result))
    reg.setdefault('schema_version', _registry.SCHEMA_VERSION)
    sources = dict(_registry.section(result, _registry.SOURCES))
    for key in found_layers:
        sources[f'layer:{key}'] = {'kind': 'counts', 'source': f'loom:{key}',
                                   'operation': 'add_velocity_layers_from_loom'}
    summary = pd.DataFrame(per_sample)
    missing_cells = int(summary['missing_cells'].sum())
    analyses = dict(_registry.section(result, _registry.ANALYSES))
    analyses['velocity_loom'] = {
        'loom_files': {row['sample']: row['loom'] for row in per_sample},
        'velocyto': {path: note for path, note in notes.items() if note},
        'sample_column': 'none' if groups.keys() == {None} else sample_column,
        'gene_attribute': gene_attribute, 'var_column': 'var_names' if var_column is None else var_column,
        'layers': list(found_layers), 'cell_matching': 'bare barcode (last ACGTN run, no -n suffix) per sample',
        'unmatched_values': 'zero counts', 'summary': summary,
        'missing_cells': missing_cells,
        'missing_cell_ids': [names[i] for i in np.flatnonzero(~matched)[:1000]],
    }
    reg[_registry.SOURCES] = sources
    reg[_registry.ANALYSES] = analyses
    _registry.update_root(result, reg)
    if missing_cells or summary['missing_genes'].any():
        import warnings
        from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
        warnings.warn(f'{missing_cells} cells and up to {int(summary["missing_genes"].max())} genes were '
                      'not found in the loom files and have zero spliced/unspliced counts; see '
                      "uns['sctidy']['analyses']['velocity_loom']['summary']",
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    return result
