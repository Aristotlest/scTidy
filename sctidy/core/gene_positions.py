"""Gene genomic positions from a local reference GTF, gene lists by chromosome, and sex genes."""
import gzip
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sctidy.core._api_utils import accepts_sctidy_object
from sctidy.core._species import check_species
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy._utils.typing import Data

POSITION_COLUMNS = ('chromosome', 'start', 'end', 'strand')
_GTF_KEYS = ('gene_id', 'gene_name')
_ATTRIBUTE = re.compile(r'(\S+)\s+"([^"]*)"')
_ENSEMBL_VERSION = re.compile(r'^(ENS[A-Z]*\d+)\.\d+$')
# X-inactivation transcripts expressed only in female cells; added to the chrY genes.
X_INACTIVATION_GENES = {'human': ('XIST', 'TSIX'), 'mouse': ('Xist', 'Tsix')}
_Y_NAMES = ('chrY', 'Y')
_X_NAMES = ('chrX', 'X')


def _bool(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f'{name} must be a bool')
    return bool(value)


def _names(value, name):
    """A string or a sequence of nonblank strings -> list (order kept)."""
    if isinstance(value, str):
        value = [value]
    if isinstance(value, (bytes, dict)) or not hasattr(value, '__iter__'):
        raise ValueError(f'{name} must be a string or a sequence of strings')
    items = list(value)
    if not items or any(not isinstance(v, str) or not v.strip() for v in items):
        raise ValueError(f'{name} must contain at least one nonblank string')
    return items


def _key(value, gtf_key):
    if gtf_key == 'gene_id':
        match = _ENSEMBL_VERSION.match(value)
        if match:
            return match.group(1)
    return value


def _read_gtf_genes(path, gtf_key, extra=()):
    """Rows of GTF ``gene`` records: chromosome, start, end, strand, the required ``gtf_key``
    attribute (column ``key``, as written) and optional ``extra`` attributes (None if absent)."""
    opener = gzip.open if Path(path).name.endswith('.gz') else open
    rows, n_without = [], 0
    with opener(path, 'rt') as handle:
        for number, line in enumerate(handle, 1):
            if line.startswith('#'):
                continue
            fields = line.rstrip('\n').split('\t')
            if len(fields) != 9:
                if line.strip():
                    raise ValueError(f'gtf line {number}: expected 9 tab-separated fields')
                continue
            if fields[2] != 'gene':
                continue
            attributes = dict(_ATTRIBUTE.findall(fields[8]))
            if gtf_key not in attributes:       # e.g. Ensembl genes without a gene_name
                n_without += 1
                continue
            try:
                start, end = int(fields[3]), int(fields[4])
            except ValueError:
                raise ValueError(f'gtf line {number}: start/end must be integers') from None
            rows.append((attributes[gtf_key], fields[0], start, end, fields[6],
                         *(attributes.get(name) for name in extra)))
    if not rows:
        if n_without:
            raise ValueError(f'gtf has no gene record with a {gtf_key} attribute')
        raise ValueError("gtf has no 'gene' records; positions are not derived from transcripts or exons")
    if n_without:
        import warnings
        warnings.warn(f'{n_without} GTF gene records have no {gtf_key} attribute and were skipped',
                      UserWarning, stacklevel=3)
    return pd.DataFrame(rows, columns=['key', 'chromosome', 'start', 'end', 'strand', *extra])


@single_threaded
@accepts_sctidy_object
def add_gene_positions(data: Data, *, gtf, gtf_key, gene_column=None, overwrite=False, inplace=False) -> Data:
    """Add each gene's chromosome, start, end and strand from a local GTF to ``var``.

    The ``gene`` records of ``gtf`` (plain or gzip; for Cell Ranger data use the
    ``genes/genes.gtf`` of the reference used for counting) are matched exactly
    to ``var_names`` or to ``var[gene_column]``, by the GTF ``gene_id`` or
    ``gene_name`` attribute (``gene`` records without that attribute, such as Ensembl genes
    without a ``gene_name``, are skipped and counted in a warning). Ensembl IDs are compared
    without a version suffix
    (``ENSG00000243485.5`` matches ``ENSG00000243485``). Genes that match no
    record, or whose key occurs in more than one record (duplicated gene names),
    get missing values and are counted in a warning; nothing is downloaded or
    inferred. Coordinates are written as in the GTF (1-based, inclusive). The
    columns are the ones ``run_infercnv`` reads, and ``genes_on_chromosomes``
    selects genes from them.

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object``.
    gtf : required
        Local GTF path (``.gtf`` or ``.gtf.gz``) with ``gene`` records.
    gtf_key : required
        GTF attribute matched to the gene identifiers: ``'gene_id'`` or ``'gene_name'``.
    gene_column : default None
        ``var`` column holding the identifiers; ``None`` uses ``var_names``.
    overwrite : default False
        Bool. Required when ``var`` already has a position column.
    inplace : default False
        Bool. ``True`` writes into the input.

    Returns
    -------
    Same type as ``data`` with ``var['chromosome']`` (string, missing if unmatched),
    ``var['start']``, ``var['end']`` (float, NaN if unmatched), ``var['strand']`` and a match
    summary in ``uns['gene_positions']``.

    Examples
    --------
    >>> from sctidy.core.gene_positions import add_gene_positions
    >>> adata = add_gene_positions(adata, gtf='refdata-gex-GRCh38-2024-A/genes/genes.gtf', gtf_key='gene_name')
    """
    import anndata as ad
    if not isinstance(data, ad.AnnData):
        raise TypeError('data must be an AnnData or sctidy_object')
    if not isinstance(gtf, (str, os.PathLike)) or not Path(gtf).is_file():
        raise FileNotFoundError(f'gtf file not found: {gtf!r}')
    if gtf_key not in _GTF_KEYS:
        raise ValueError(f'gtf_key must be one of {_GTF_KEYS}; got {gtf_key!r}')
    _bool(overwrite, 'overwrite')
    _bool(inplace, 'inplace')
    if gene_column is None:
        ids = pd.Series(data.var_names, index=data.var_names)
    elif isinstance(gene_column, str) and gene_column in data.var.columns:
        ids = data.var[gene_column]
        if ids.isnull().any() or any(not isinstance(v, str) for v in ids):
            raise ValueError(f'var[{gene_column!r}] must contain strings')
    else:
        raise ValueError(f'gene_column must be None or a var column; got {gene_column!r}')
    existing = [c for c in POSITION_COLUMNS if c in data.var.columns]
    if existing and not overwrite:
        raise ValueError(f'var already has {existing}; pass overwrite=True to replace them')
    if gene_column in POSITION_COLUMNS:
        raise ValueError('gene_column must not be one of the written position columns')

    records = _read_gtf_genes(gtf, gtf_key)
    records['key'] = [_key(v, gtf_key) for v in records['key']]
    counts = records['key'].value_counts()
    unique = records[records['key'].map(counts) == 1].set_index('key')
    keys = pd.Index([_key(v, gtf_key) for v in ids.astype(str)])
    found = keys.isin(unique.index)
    ambiguous = keys.isin(counts.index[counts > 1])
    table = unique.reindex(keys)
    chromosome = table['chromosome'].to_numpy(dtype=object)
    strand = table['strand'].to_numpy(dtype=object)
    chromosome[~found] = None
    strand[~found] = None
    n_unmatched = int((~found & ~ambiguous).sum())
    n_ambiguous = int(ambiguous.sum())
    if n_unmatched or n_ambiguous:
        warnings.warn(f'add_gene_positions: {n_unmatched} gene(s) not in the GTF and {n_ambiguous} gene(s) '
                      f'with duplicated {gtf_key} records left without a position (use the GTF of the '
                      f'reference the counts were made with)', UserWarning,
                      skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    if not found.any():
        raise ValueError(f'no gene matched the GTF {gtf_key}; check gtf_key/gene_column and the reference')

    from sctidy.core.single_cell import _shared_copy
    target = data if inplace else _shared_copy(data)    # matrices shared read-only
    target.var['chromosome'] = pd.array(chromosome, dtype=object)
    target.var['start'] = table['start'].to_numpy(dtype=float)
    target.var['end'] = table['end'].to_numpy(dtype=float)
    target.var['strand'] = pd.array(strand, dtype=object)
    target.uns['gene_positions'] = {
        'gtf': str(Path(gtf).resolve()), 'gtf_key': gtf_key,
        'gene_column': gene_column, 'coordinates': '1-based inclusive (GTF)',
        'matched': int(found.sum()), 'unmatched': n_unmatched, 'ambiguous': n_ambiguous,
    }
    return target


@single_threaded
@accepts_sctidy_object
def genes_on_chromosomes(data, chromosomes, *, column='chromosome'):
    """Genes (``var_names``) located on the given chromosomes, in ``var`` order.

    Reads ``var[column]``, as written by :func:`add_gene_positions`. Chromosome
    names must match the annotation exactly (``'chrY'`` in 10x/GENCODE GTFs,
    ``'Y'`` in Ensembl GTFs); a requested chromosome with no gene gives a
    warning listing the available names. Genes without a position are never
    returned. A typical use is the ``exclude_genes`` of
    ``select_highly_variable`` (for example ``['chrY']`` plus ``XIST``/``TSIX``).

    Parameters
    ----------
    data : required
        ``AnnData`` or ``sctidy_object`` with a chromosome column in ``var``.
    chromosomes : required
        Chromosome name or sequence of names, e.g. ``'chrY'`` or ``['chrX', 'chrY']``.
    column : default 'chromosome'
        ``var`` column holding chromosome names.

    Returns
    -------
    ``list`` of ``var_names`` on the requested chromosomes, in ``var`` order.

    Examples
    --------
    >>> from sctidy.core.gene_positions import genes_on_chromosomes
    >>> chr_y = genes_on_chromosomes(adata, 'chrY')
    """
    import anndata as ad
    if not isinstance(data, ad.AnnData):
        raise TypeError('data must be an AnnData or sctidy_object')
    wanted = list(dict.fromkeys(_names(chromosomes, 'chromosomes')))
    if not isinstance(column, str) or column not in data.var.columns:
        raise ValueError(f'var has no {column!r} column; add positions with add_gene_positions first')
    values = data.var[column]
    present = values.notna().to_numpy()
    if any(not isinstance(v, str) for v in values[present]):
        raise ValueError(f'var[{column!r}] must contain chromosome names as strings (missing for unpositioned genes)')
    names = values.astype(object).where(present, None)
    available = set(names[present])
    absent = [c for c in wanted if c not in available]
    if absent:
        shown = ', '.join(sorted(available)[:12]) + (' ...' if len(available) > 12 else '')
        warnings.warn(f'genes_on_chromosomes: no gene on {absent}; chromosomes in var[{column!r}]: {shown}',
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    mask = names.isin(wanted).to_numpy() & present
    return [str(v) for v in data.var_names[np.flatnonzero(mask)]]


def _sex_gene_records(gtf, species):
    """(gene_id without Ensembl version, gene_name, chromosome) of the chrY genes (GTF order,
    GENCODE ``_PAR_Y`` copies skipped) followed by the X-inactivation genes."""
    table = _read_gtf_genes(gtf, 'gene_id', extra=('gene_name',))
    y = table[table['chromosome'].isin(_Y_NAMES) & ~table['key'].str.endswith('_PAR_Y')]
    if y.empty:
        raise ValueError("gtf has no gene records on chromosome 'chrY' or 'Y'")
    # Ensembl version suffixes are removed before the IDs are used (ENSG...16 -> ENSG...).
    rows = [(_key(i, 'gene_id'), n, c) for i, n, c in zip(y['key'], y['gene_name'], y['chromosome'])]
    on_x = table[table['chromosome'].isin(_X_NAMES)]
    missing = []
    for name in X_INACTIVATION_GENES[species]:
        hits = on_x[on_x['gene_name'] == name]
        if hits.empty:
            missing.append(name)
        rows.extend((_key(i, 'gene_id'), n, c) for i, n, c in zip(hits['key'], hits['gene_name'], hits['chromosome']))
    if missing:
        warnings.warn(f'sex_genes: {missing} not found on chrX/X of the GTF', UserWarning,
                      skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    return rows


@single_threaded
def sex_genes(*, species, gtf=None, gene_key='gene_name'):
    """Sex-linked genes to keep out of highly variable gene selection: all chrY genes plus
    the X-inactivation genes (``XIST``/``TSIX`` in human, ``Xist``/``Tsix`` in mouse).

    With ``gtf=None`` (default) the built-in lists are returned. They were taken from
    the 10x Genomics Cell Ranger references refdata-gex-GRCh38-2024-A (GENCODE v44,
    Ensembl 110; 137 chrY genes) and refdata-gex-GRCm39-2024-A (GENCODE vM33,
    Ensembl 110; 733 chrY genes) by ``scripts/build_sex_gene_list.py``. With a GTF path,
    the same rule is applied to the ``gene`` records of that file: genes on ``chrY``/``Y``
    (GENCODE ``_PAR_Y`` copies of pseudoautosomal genes skipped) and the X-inactivation
    genes on ``chrX``/``X``. Pass the GTF of the reference the counts were made with
    when it is not one of the two above, because gene names change between releases.
    Genes absent from a dataset are ignored (with a warning) by ``exclude_genes``.

    Parameters
    ----------
    species : required
        ``'human'`` or ``'mouse'``; selects the built-in list and the X-inactivation gene names.
    gtf : default None
        Local GTF path (``.gtf`` or ``.gtf.gz``). ``None`` uses the built-in list.
    gene_key : default 'gene_name'
        Returned identifier: ``'gene_name'`` or ``'gene_id'`` (Ensembl version suffix removed,
        ``ENSG00000129824.16`` -> ``ENSG00000129824``).

    Returns
    -------
    ``list`` of gene names or IDs: chrY genes in GTF order, then the X-inactivation genes;
    duplicates removed.

    Examples
    --------
    >>> from sctidy.core.gene_positions import sex_genes
    >>> excluded = sex_genes(species='human')
    """
    species = check_species(species)
    if gene_key not in _GTF_KEYS:
        raise ValueError(f'gene_key must be one of {_GTF_KEYS}; got {gene_key!r}')
    if gtf is None:
        from sctidy.core._sex_genes_data import SEX_GENES
        rows = SEX_GENES[species]
    else:
        if not isinstance(gtf, (str, os.PathLike)) or not Path(gtf).is_file():
            raise FileNotFoundError(f'gtf file not found: {gtf!r}')
        rows = _sex_gene_records(gtf, species)
    column = 0 if gene_key == 'gene_id' else 1
    values = [row[column] for row in rows]
    n_without = sum(v is None for v in values)
    if n_without == len(values):
        raise ValueError(f'gtf gene records without a {gene_key} attribute')
    if n_without:                       # e.g. Ensembl chrY genes without a gene_name
        warnings.warn(f'sex_genes: {n_without} GTF sex-gene records have no {gene_key} and were skipped',
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    return list(dict.fromkeys(v for v in values if v is not None))
