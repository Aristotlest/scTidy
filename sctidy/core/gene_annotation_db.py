"""Offline, indexed OrgDb snapshot conversion; never modifies the source."""
from contextlib import closing
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import warnings
from collections.abc import Sequence
from urllib.parse import quote

import numpy as np
import pandas as pd

from sctidy.core._species import (check_species, kegg_code, mitochondrial_pattern, require_species,
                                  resolve_species, species_from_code, table_species)
from sctidy._utils.paths import PACKAGE_DIR, SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core._boundary import sctidy_io
from typing import Any

_SPECIES = {'hsa': ('9606', 'HUMAN_DB', 'ENSG'), 'mmu': ('10090', 'MOUSE_DB', 'ENSMUSG')}
_TYPES = ('auto', 'ENSEMBL', 'ENTREZID', 'SYMBOL')
_XREF_TYPES = ('SYMBOL', 'ENSEMBL', 'ENTREZID', 'UNIPROT')
# UniProtKB accession format (https://www.uniprot.org/help/accession_numbers).
_UNIPROT_AC = re.compile(r'[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2}')


def _species(value):
    """Internal database key ('hsa'/'mmu'). Public entries pass 'human'/'mouse';
    internal callers may already hold the key."""
    if isinstance(value, str) and value in _SPECIES:
        return str(value)
    return kegg_code(value)


ANNOTATION_DIR_ENV = 'SCTIDY_ANNOTATION_DIR'

_BUILD_HINTS = {
    'orgdb': ('build it with sctidy.core.gene_annotation_db.build_gene_annotation_db(<OrgDb SQLite>, '
              '<dir>/{name}, species=..., source_version=...) from the org.Hs.eg.db / org.Mm.eg.db '
              'extdata SQLite of the Bioconductor source package recorded in '
              'annotations/current-release.json (see docs/GENE_ANNOTATION_DB.md)'),
    'homology': ('build it with sctidy.core.gene_annotation_db.build_gene_homology_db(...) from the local '
                 'MGI reports recorded in annotations/mgi_homology.sources.json'),
    'go': ('it is now bundled with scTidy (go_3.24.sqlite, OrgDb 3.24.6 / GO.db 3.24.0) and '
           'should be found in the package data directory; if missing, verify the installation or reinstall. '
           'Developer reference: scripts/build_go_annotation_db.py and benchmarks/ora/export_reference_data.R '
           'in the source repository'),
    'go_keys': ('it is now bundled with scTidy (go_3.24_keys.sqlite, OrgDb 3.24.6 key pairs) and '
                'should be found in the package data directory; if missing, verify the installation or reinstall. '
                'Developer reference: benchmarks/regulon_ora/build_go_keys.py in the source repository'),
}


def _annotation_search_dirs():
    """Ordered directories searched for annotation databases.

    1. ``$SCTIDY_ANNOTATION_DIR`` if set;
    2. ``$XDG_CACHE_HOME/sctidy/annotations`` (default ``~/.cache/sctidy/annotations``);
    3. Package bundled data directory (``sctidy/resources/data``);
    4. Repository-local development path ``<repo>/annotations``.

    Functions that accept an explicit database path (e.g. ``db_path=`` /
    ``orthology_db_path=``) use it instead and skip this search.
    """
    dirs = []
    env = os.environ.get(ANNOTATION_DIR_ENV)
    if env:
        dirs.append(Path(env).expanduser())
    cache = os.environ.get('XDG_CACHE_HOME') or str(Path.home() / '.cache')
    dirs.append(Path(cache).expanduser() / 'sctidy' / 'annotations')
    # Bundled package data directory (GO snapshot)
    dirs.append(Path(PACKAGE_DIR) / 'resources' / 'data')
    # Repository-local development directory
    dirs.append(Path(PACKAGE_DIR).resolve().parent / 'annotations')
    return tuple(dirs)


def _annotation_file(name, kind):
    """Return the first existing annotation file or raise a FileNotFoundError naming the search."""
    dirs = _annotation_search_dirs()
    for directory in dirs:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    env = os.environ.get(ANNOTATION_DIR_ENV)
    searched = '; '.join(str(d / name) for d in dirs)
    raise FileNotFoundError(
        f'scTidy annotation database {name!r} was not found (annotation databases are not shipped '
        f'with the package). Searched in order: {searched} '
        f'(${ANNOTATION_DIR_ENV} is {"set" if env else "unset"}; then $XDG_CACHE_HOME/sctidy/annotations, '
        f'default ~/.cache/sctidy/annotations; then the repository-local annotations/ directory). '
        f'To provide it, {_BUILD_HINTS[kind].format(name=name)}, then place it in one of these '
        f'directories or set ${ANNOTATION_DIR_ENV}.')


def _internal_db_path(species):
    """Resolve the default species annotation database (see _annotation_search_dirs)."""
    species = _species(species)
    return _annotation_file(f'{species}.sqlite', 'orgdb')


def _internal_orthology_db_path():
    return _annotation_file('mgi_homology.sqlite', 'homology')


def _path(value):
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError('path must be str or PathLike')
    if '://' in os.fspath(value):
        raise ValueError('local paths only; URLs unsupported')
    return Path(value).expanduser().resolve()


def _ro(path):
    if not path.is_file():
        raise FileNotFoundError(str(path))
    con = sqlite3.connect('file:' + quote(str(path), safe='/') + '?mode=ro', uri=True)
    con.execute('PRAGMA query_only=ON')
    return con


def _columns(con, requirements):
    for table, columns in requirements.items():
        actual = {row[1] for row in con.execute(f'PRAGMA table_info({table})')}
        if not set(columns) <= actual:
            raise ValueError(f'unsupported database schema: {table} requires {columns}')


def _base(identifier, species):
    prefix = _SPECIES[species][2]
    return re.sub(r'\.[0-9]+$', '', identifier) if re.fullmatch(prefix + r'[0-9]+(?:\.[0-9]+)?', identifier) else identifier


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _text_lines(path):
    """Yield text lines from a plain or gzip-compressed local file."""
    with open(path, 'rb') as handle:
        compressed = handle.read(2) == b'\x1f\x8b'
    with (gzip.open(path, 'rt', encoding='utf-8') if compressed else open(path, encoding='utf-8')) as handle:
        yield from handle


def _uniprot_pairs(idmapping, reviewed, taxid, genes):
    """(GeneID, accession) pairs for reviewed accessions from a UniProt
    ``idmapping_selected.tab`` file (column 1 UniProtKB-AC, 3 GeneID, 13 NCBI-taxon),
    restricted to GeneIDs present in the OrgDb ``genes`` table."""
    accessions = set()
    for line in _text_lines(reviewed):
        value = line.strip()
        if not value:
            continue
        if not _UNIPROT_AC.fullmatch(value):
            raise ValueError(f'uniprot_reviewed_path: not a UniProtKB accession: {value[:40]!r}')
        accessions.add(value)
    if not accessions:
        raise ValueError('uniprot_reviewed_path lists no accessions')
    pairs, seen, dropped = set(), set(), set()
    for number, line in enumerate(_text_lines(idmapping), 1):
        fields = line.rstrip('\n').split('\t')
        if len(fields) < 13:
            raise ValueError(f'uniprot_path line {number}: expected idmapping_selected.tab columns')
        if fields[0] not in accessions:
            continue
        if fields[12].strip() != taxid:
            raise ValueError(f'uniprot_path line {number}: NCBI-taxon {fields[12]!r} != {taxid}')
        seen.add(fields[0])
        for gene in (x.strip() for x in fields[2].split(';')):
            if gene in genes:
                pairs.add((gene, fields[0]))
            elif gene:
                dropped.add(gene)
    if not seen:
        raise ValueError('no reviewed accession found in uniprot_path')
    stats = {'reviewed_accessions': len(accessions), 'reviewed_in_idmapping': len(seen),
             'accessions_with_geneid': len({a for _, a in pairs}), 'pairs': len(pairs),
             'geneids_not_in_orgdb': len(dropped)}
    return sorted(pairs), stats


@single_threaded
def build_gene_annotation_db(source_path, db_path, *, species, source_version, overwrite=False,
                             uniprot_path=None, uniprot_reviewed_path=None, uniprot_version=None):
    """Build an independent indexed snapshot from a validated OrgDb SQLite source.

    Besides the ID-to-symbol ``mapping`` table, the snapshot holds an ``xref``
    table keyed by Entrez GeneID (SYMBOL/ENSEMBL/ENTREZID from OrgDb) used by
    :func:`map_gene_ids`. ``uniprot_path`` (a UniProt ``idmapping_selected.tab``
    file, plain or gzip), ``uniprot_reviewed_path`` (UniProtKB/Swiss-Prot
    accession list, one per line) and ``uniprot_version`` (e.g. ``'2026_04'``)
    are given together to add UNIPROT rows: reviewed accessions only, linked
    through their GeneID column to GeneIDs present in the OrgDb.

    Parameters
    ----------
    source_path : required
        Local OrgDb SQLite file (opened read-only; URLs rejected).
    db_path : required
        Output SQLite path; must differ from the source and its parent must exist.
    species : required
        ``'human'`` or ``'mouse'``.
    source_version : required
        Non-blank caller declaration of the source version, stored in the metadata.
    overwrite : default False
        Bool; allow replacing an existing ``db_path``.
    uniprot_path : default None
        Local UniProt ``idmapping_selected.tab`` (plain or gzip) for this species; given together
        with the next two.
    uniprot_reviewed_path : default None
        Local list of reviewed (Swiss-Prot) accessions, one per line; only these are kept.
    uniprot_version : default None
        Non-blank UniProt release declaration (e.g. ``'2026_04'``), stored in the metadata.

    Returns
    -------
    ``None`` (the database is written to ``db_path``).

    Examples
    --------
    >>> from sctidy.core.gene_annotation_db import build_gene_annotation_db
    >>> build_gene_annotation_db('org.Hs.eg.sqlite', 'hsa.sqlite', species='human', source_version='org.Hs.eg.db 3.20.0')
    """
    species = kegg_code(species)
    if not isinstance(source_version, str) or not source_version.strip():
        raise ValueError('source_version must be a nonblank caller declaration')
    if not isinstance(overwrite, bool):
        raise TypeError('overwrite must be bool')
    uniprot = (uniprot_path, uniprot_reviewed_path, uniprot_version)
    if any(x is not None for x in uniprot) and any(x is None for x in uniprot):
        raise ValueError('uniprot_path, uniprot_reviewed_path and uniprot_version go together')
    if uniprot_version is not None and (not isinstance(uniprot_version, str) or not uniprot_version.strip()):
        raise ValueError('uniprot_version must be a nonblank caller declaration')
    if uniprot_path is not None:
        uniprot_path, uniprot_reviewed_path = _path(uniprot_path), _path(uniprot_reviewed_path)
        for value in (uniprot_path, uniprot_reviewed_path):
            if not value.is_file():
                raise FileNotFoundError(str(value))
    source, target = _path(source_path), _path(db_path)
    if source == target or (source.exists() and target.exists() and os.path.samefile(source, target)):
        raise ValueError('target must not be source (same path/inode)')
    if target.exists() and not overwrite:
        raise FileExistsError(str(target))
    temporary = None
    try:
        with closing(_ro(source)) as src:
            _columns(src, {'metadata': ('name', 'value'), 'genes': ('_id', 'gene_id'),
                           'gene_info': ('_id', 'gene_name', 'symbol'), 'ensembl': ('_id', 'ensembl_id')})
            meta = dict(src.execute('SELECT name,value FROM metadata'))
            taxid, schema, _ = _SPECIES[species]
            if meta.get('TAXID') != taxid or meta.get('DBSCHEMA') != schema:
                raise ValueError('OrgDb TAXID/DBSCHEMA does not match species')
            stat = source.stat()
            metadata = {'schema_version': '1', 'species': species, 'taxid': taxid,
                        'source_path': str(source), 'source_version': source_version,
                        'source_metadata': json.dumps(meta, sort_keys=True),
                        'source_stat': json.dumps({'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                                                   'device': stat.st_dev, 'inode': stat.st_ino}, sort_keys=True)}
            fd, temporary = tempfile.mkstemp(prefix='.' + target.name + '-', suffix='.tmp', dir=target.parent)
            os.close(fd)
            with sqlite3.connect(temporary) as dst:
                dst.execute('CREATE TABLE metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL)')
                dst.execute('CREATE TABLE mapping (id_type TEXT NOT NULL, lookup_id TEXT NOT NULL, normalized_id TEXT NOT NULL, gene_symbol TEXT NOT NULL, ordinal INTEGER NOT NULL)')
                dst.executemany('INSERT INTO metadata VALUES (?,?)', metadata.items())
                ordinal = 0
                for kind, sql in (
                    ('ENTREZID', 'SELECT g.gene_id,i.symbol FROM genes g JOIN gene_info i ON g._id=i._id'),
                    ('ENSEMBL', 'SELECT e.ensembl_id,i.symbol FROM ensembl e JOIN gene_info i ON e._id=i._id'),
                    ('SYMBOL', 'SELECT symbol,symbol FROM gene_info')):
                    # Sort/deduplicate in SQLite, not by incidental source row order.
                    rows = src.execute('SELECT DISTINCT identifier,symbol FROM (' + sql.replace('SELECT ', 'SELECT ', 1).replace('g.gene_id,i.symbol', 'g.gene_id AS identifier,i.symbol AS symbol').replace('e.ensembl_id,i.symbol', 'e.ensembl_id AS identifier,i.symbol AS symbol').replace('SELECT symbol,symbol', 'SELECT symbol AS identifier,symbol AS symbol') + ') ORDER BY identifier COLLATE BINARY,symbol COLLATE BINARY')
                    def records():
                        nonlocal ordinal
                        for identifier, symbol in rows:
                            if not isinstance(identifier, str) or not identifier.strip() or not isinstance(symbol, str) or not symbol.strip():
                                continue
                            ordinal += 1
                            yield kind, identifier, _base(identifier, species) if kind == 'ENSEMBL' else identifier, symbol, ordinal
                    dst.executemany('INSERT INTO mapping VALUES (?,?,?,?,?)', records())
                dst.execute('CREATE INDEX mapping_exact ON mapping(id_type,lookup_id)')
                dst.execute('CREATE INDEX mapping_normalized ON mapping(id_type,normalized_id)')
                _build_xref(src, dst, species, uniprot_path, uniprot_reviewed_path, uniprot_version)
            # Existing destinations are never removed on failure.
            if target.exists() and not overwrite:
                raise FileExistsError(str(target))
            os.replace(temporary, target)
            temporary = None
    except sqlite3.DatabaseError as exc:
        raise ValueError(f'invalid annotation SQLite schema/database: {exc}') from exc
    finally:
        if temporary is not None:
            os.unlink(temporary)


def _build_xref(src, dst, species, uniprot_path, reviewed_path, uniprot_version):
    """Entrez-keyed cross-reference table; every ID type joins through entrez_id."""
    def ok(value):
        return isinstance(value, str) and bool(value.strip())
    rows = set()
    for kind, sql in (
            ('ENTREZID', 'SELECT gene_id,gene_id FROM genes'),
            ('SYMBOL', 'SELECT g.gene_id,i.symbol FROM genes g JOIN gene_info i ON g._id=i._id'),
            ('ENSEMBL', 'SELECT g.gene_id,e.ensembl_id FROM genes g JOIN ensembl e ON g._id=e._id')):
        rows.update((gene, kind, value) for gene, value in src.execute(sql) if ok(gene) and ok(value))
    meta = {'xref_schema_version': '1'}
    if uniprot_path is not None:
        genes = {gene for gene, kind, _ in rows if kind == 'ENTREZID'}
        pairs, stats = _uniprot_pairs(uniprot_path, reviewed_path, _SPECIES[species][0], genes)
        rows.update((gene, 'UNIPROT', accession) for gene, accession in pairs)
        meta.update(uniprot_version=uniprot_version, uniprot_filter='reviewed (UniProtKB/Swiss-Prot)',
                    uniprot_stats=json.dumps(stats, sort_keys=True),
                    uniprot_source=json.dumps(
                        [{'path': str(p), 'size': p.stat().st_size, 'sha256': _sha256(p)}
                         for p in (uniprot_path, reviewed_path)], sort_keys=True))
    rank = {kind: i for i, kind in enumerate(_XREF_TYPES)}
    ordered = sorted(rows, key=lambda r: (rank[r[1]], r[2].encode(), r[0].encode()))
    dst.execute('CREATE TABLE xref (entrez_id TEXT NOT NULL, id_type TEXT NOT NULL, lookup_id TEXT NOT NULL, normalized_id TEXT NOT NULL, ordinal INTEGER NOT NULL)')
    dst.executemany('INSERT INTO xref VALUES (?,?,?,?,?)',
                    ((gene, kind, value, _base(value, species) if kind == 'ENSEMBL' else value, i)
                     for i, (gene, kind, value) in enumerate(ordered, 1)))
    dst.execute('CREATE INDEX xref_exact ON xref(id_type,lookup_id)')
    dst.execute('CREATE INDEX xref_normalized ON xref(id_type,normalized_id)')
    dst.execute('CREATE INDEX xref_gene ON xref(entrez_id,id_type)')
    dst.executemany('INSERT INTO metadata VALUES (?,?)', meta.items())


def _checked_metadata(con, species):
    """Validated snapshot metadata for ``species`` (an internal 'hsa'/'mmu' key)."""
    _columns(con, {'metadata': ('name', 'value'), 'mapping': ('id_type', 'lookup_id', 'normalized_id', 'gene_symbol', 'ordinal')})
    meta = dict(con.execute('SELECT name,value FROM metadata'))
    if (meta.get('schema_version') != '1' or meta.get('species') != species or
            meta.get('taxid') != _SPECIES[species][0]):
        raise ValueError('annotation database schema/species/TAXID mismatch')
    for key in ('source_version', 'source_path', 'source_metadata', 'source_stat'):
        if not meta.get(key):
            raise ValueError(f'missing source metadata: {key}')
    source_meta = json.loads(meta['source_metadata'])
    source_stat = json.loads(meta['source_stat'])
    if (not isinstance(source_stat, dict) or not isinstance(source_meta, dict) or
            source_meta.get('TAXID') != meta['taxid'] or source_meta.get('DBSCHEMA') != _SPECIES[species][1]):
        raise ValueError('invalid source metadata/TAXID')
    return meta


def _query_native(ids, *, db_path=None, species, from_type='auto', strip_ensembl_version=False):
    """Return native duplicate-index candidate rows in input occurrence order."""
    species = _species(species)
    if not isinstance(from_type, str) or from_type not in _TYPES:
        raise ValueError('from_type must be auto/ENSEMBL/ENTREZID/SYMBOL')
    if not isinstance(strip_ensembl_version, bool):
        raise TypeError('strip_ensembl_version must be bool')
    if isinstance(ids, (str, bytes)) or not isinstance(ids, (Sequence, pd.Index, pd.Series)):
        # numpy arrays are accepted without adding an extra runtime dependency.
        if not (getattr(ids, 'ndim', None) == 1 and hasattr(ids, 'tolist')):
            raise TypeError('ids must be a sequence, not a scalar')
    ids = list(ids)
    if any(not isinstance(x, str) or not x.strip() for x in ids):
        raise ValueError('ids must contain nonblank strings')
    path = _internal_db_path(species) if db_path is None else _path(db_path)
    try:
        with closing(_ro(path)) as con:
            meta = _checked_metadata(con, species)
            def fetch(kind, keys, normalized=False):
                found = {}
                keys = list(dict.fromkeys(keys))
                column = 'normalized_id' if normalized else 'lookup_id'
                for start in range(0, len(keys), 400):
                    chunk = keys[start:start+400]
                    sql = f'SELECT {column},gene_symbol FROM mapping WHERE id_type=? AND {column} IN (' + ','.join('?' for _ in chunk) + ') ORDER BY ordinal'
                    for key, symbol in con.execute(sql, [kind, *chunk]):
                        candidates = found.setdefault(key, [])
                        if symbol not in candidates:
                            candidates.append(symbol)
                return found
            result = fetch('SYMBOL', ids) if from_type == 'auto' else {}
            resolved = {x for x, candidates in result.items() if candidates}
            for kind in (('ENSEMBL', 'ENTREZID') if from_type == 'auto' else (from_type,)):
                selected = [x for x in ids if x not in resolved and (from_type != 'auto' or
                            (re.fullmatch(_SPECIES[species][2] + r'[0-9]+(?:\.[0-9]+)?', x) if kind == 'ENSEMBL' else re.fullmatch(r'[0-9]+', x)))]
                normalized = kind == 'ENSEMBL' and strip_ensembl_version
                found = fetch(kind, [_base(x, species) if normalized else x for x in selected], normalized)
                for x in selected:
                    result[x] = found.get(_base(x, species) if normalized else x, [])
                    if result[x]:
                        resolved.add(x)
    except (sqlite3.DatabaseError, json.JSONDecodeError) as exc:
        raise ValueError(f'invalid annotation SQLite database: {exc}') from exc
    pairs = [(x, symbol) for x in ids for symbol in (result.get(x) or [None])]
    frame = pd.DataFrame({'gene_symbol': pd.Series([s for _, s in pairs], dtype=object).to_numpy()},
                         index=pd.Index([x for x, _ in pairs], name='feature_id'))
    frame.attrs.update(annotation_source=meta['source_path'], db_path=str(path), species=species_from_code(species),
                       source_version=meta['source_version'], taxid=meta['taxid'], from_type=from_type,
                       strip_ensembl_version=strip_ensembl_version, source_metadata=meta['source_metadata'],
                       source_stat=meta['source_stat'])
    return frame


@single_threaded
def convert_gene_ids(ids, *, db_path=None, species, from_type='auto',
                     strip_ensembl_version=True, target_species=None, orthology_db_path=None):
    """Query an offline SQLite ID-to-symbol table, not an expression renamer.

    ``ids`` is an ID sequence; ``species`` ('human' or 'mouse', required) always
    describes the input, never the output. ``from_type='auto'`` recognizes
    SYMBOL before ENSEMBL/ENTREZID; Ensembl IDs are looked up without their
    ``.N`` version suffix unless ``strip_ensembl_version=False``. With target_species=None, returns a
    DataFrame indexed by feature_id with a gene_symbol column and provenance
    attrs. One-to-many mappings may expand rows; unmatched IDs have a missing
    symbol. ``target_species`` (the other species) maps through the separate
    offline MGI orthology table contract. Ensembl IDs of the other species raise.

    R API gap: convert_gene_ids_to_symbol.R renames Seurat/bulk features without
    aggregation and preserves expression values, layers, order and assay-linked
    state; that renamer is :func:`convert_gene_ids_to_symbol`. This low-level
    query does no renaming.

    Parameters
    ----------
    ids : required
        Sequence (list, tuple, ``Index``, ``Series`` or 1-D array) of non-blank string IDs.
    db_path : default None
        Annotation SQLite built by ``build_gene_annotation_db``; ``None`` searches the default
        locations for ``hsa.sqlite`` / ``mmu.sqlite``.
    species : required
        Species of the input IDs, ``'human'`` or ``'mouse'``; Ensembl IDs of the other species
        raise.
    from_type : default 'auto'
        ``'auto'`` (SYMBOL first, then ENSEMBL/ENTREZID by pattern), ``'ENSEMBL'``, ``'ENTREZID'``
        or ``'SYMBOL'``.
    strip_ensembl_version : default True
        Bool; look up ENSEMBL IDs without their ``.N`` version suffix (``ENSG00000129824.16`` ->
        ``ENSG00000129824``); the original IDs are kept. ``False`` only for exact versioned lookup.
    target_species : default None
        ``'human'`` or ``'mouse'``, different from ``species``, to map to orthologs; ``None``
        returns same-species symbols.
    orthology_db_path : default None
        MGI homology SQLite built by ``build_gene_homology_db`` (requires ``target_species``);
        ``None`` searches for ``mgi_homology.sqlite``.

    Returns
    -------
    without ``target_species``, a ``pandas.DataFrame`` indexed by ``feature_id`` with column
    ``gene_symbol`` and provenance in ``attrs``. With ``target_species``, a ``DataFrame`` with
    columns ``gene_symbol`` (target symbol), ``source_gene_symbol``, ``source_species``,
    ``target_species``, ``source_gene_id``, ``target_gene_id``, ``source_entrez_id``,
    ``target_entrez_id``, ``source_mgi_id``, ``target_mgi_id``, ``mgi_class_key``,
    ``mapping_status`` and ``relationship_cardinality``.

    Examples
    --------
    >>> from sctidy.core.gene_annotation_db import convert_gene_ids
    >>> symbols = convert_gene_ids(['ENSG00000198851', 'ENSG00000156738'], species='human', from_type='ENSEMBL')
    """
    listed = (not isinstance(ids, (str, bytes)) and
              (isinstance(ids, (Sequence, pd.Index, pd.Series)) or hasattr(ids, 'tolist')))
    species = require_species(species, ids if listed else None, caller='convert_gene_ids')
    if target_species is not None:
        target = check_species(target_species, param='target_species')
        if target == species:
            raise ValueError(f"target_species must differ from species; both are {species!r}")
    elif orthology_db_path is not None:
        raise ValueError('orthology_db_path requires target_species')
    native = _query_native(ids, db_path=db_path, species=kegg_code(species), from_type=from_type,
                           strip_ensembl_version=strip_ensembl_version)
    if target_species is None:
        return native
    from sctidy.core._mgi_homology import _convert
    return _convert(native, species=kegg_code(species), from_type=from_type,
                    strip_ensembl_version=strip_ensembl_version,
                    orthology_db_path=orthology_db_path)


def _id_list(ids):
    if isinstance(ids, (str, bytes)) or not isinstance(ids, (Sequence, pd.Index, pd.Series)):
        if not (getattr(ids, 'ndim', None) == 1 and hasattr(ids, 'tolist')):
            raise TypeError('ids must be a sequence, not a scalar')
    ids = list(ids)
    if any(not isinstance(x, str) or not x.strip() for x in ids):
        raise ValueError('ids must contain nonblank strings')
    return ids


@single_threaded
def map_gene_ids(ids, *, from_type, to_type, species, db_path=None):
    """Map gene IDs between SYMBOL, ENSEMBL, ENTREZID and UNIPROT (clusterProfiler ``bitr``-like).

    Every direction joins through the Entrez GeneID: SYMBOL/ENSEMBL/ENTREZID
    come from the OrgDb snapshot and UNIPROT from reviewed (UniProtKB/Swiss-Prot)
    accessions of the UniProt ``idmapping_selected`` file recorded in the
    snapshot metadata. Lookup is exact and case-sensitive; SYMBOL means the
    official symbol (no aliases). ENSEMBL inputs always have a trailing
    version suffix removed before lookup (``ENSG00000141510.18`` is looked up
    as ``ENSG00000141510``; ``ENSMUSG`` likewise for mouse); ``from_id`` keeps
    the input as given.

    Returns a long DataFrame with columns ``from_id`` and ``to_id`` in input
    order (input duplicates are kept); a one-to-many mapping gives one row per
    target. Unlike ``bitr``, which drops unmapped inputs, an ID without a
    target keeps one row with ``to_id`` missing and a single UserWarning
    reports the count. Provenance (snapshot path, OrgDb and UniProt versions)
    is in ``attrs``.

    Parameters
    ----------
    ids : required
        Sequence (list, tuple, ``Index``, ``Series`` or 1-D array) of non-blank string IDs.
    from_type : required
        Input ID type: ``'SYMBOL'``, ``'ENSEMBL'``, ``'ENTREZID'`` or ``'UNIPROT'``.
    to_type : required
        Output ID type, one of the same four and different from ``from_type``.
    species : required
        Species of the input IDs, ``'human'`` or ``'mouse'``; Ensembl IDs of the other species
        raise.
    db_path : default None
        Annotation SQLite built by ``build_gene_annotation_db`` (UNIPROT directions need the
        ``uniprot_*`` build arguments); ``None`` searches the default locations.

    Returns
    -------
    ``pandas.DataFrame`` with columns ``from_id`` and ``to_id`` in input order (input duplicates
    kept); one row per target for one-to-many mappings. Unmapped IDs keep one row with missing
    ``to_id``, and a single ``UserWarning`` reports their count. Provenance (database path,
    species, OrgDb and UniProt versions) is in ``attrs``.

    Examples
    --------
    >>> from sctidy.core.gene_annotation_db import map_gene_ids
    >>> mapping = map_gene_ids(['CD3E', 'MS4A1'], from_type='SYMBOL', to_type='ENTREZID', species='human')
    """
    for name, value in (('from_type', from_type), ('to_type', to_type)):
        if not isinstance(value, str) or value not in _XREF_TYPES:
            raise ValueError(f'{name} must be one of {", ".join(_XREF_TYPES)}')
    if from_type == to_type:
        raise ValueError('from_type and to_type must differ')
    listed = (not isinstance(ids, (str, bytes)) and
              (isinstance(ids, (Sequence, pd.Index, pd.Series)) or hasattr(ids, 'tolist')))
    species = require_species(species, ids if listed else None, caller='map_gene_ids')
    code = kegg_code(species)
    ids = _id_list(ids)
    path = _internal_db_path(code) if db_path is None else _path(db_path)
    normalized = from_type == 'ENSEMBL'      # version suffixes never reach the lookup
    key = (lambda x: _base(x, code)) if normalized else (lambda x: x)
    column = 'normalized_id' if normalized else 'lookup_id'
    try:
        with closing(_ro(path)) as con:
            meta = _checked_metadata(con, code)
            hint = ('rebuild it with build_gene_annotation_db(..., uniprot_path=..., '
                    'uniprot_reviewed_path=..., uniprot_version=...) (see docs/GENE_ANNOTATION_DB.md)')
            if meta.get('xref_schema_version') != '1':
                raise ValueError(f'annotation database {path} has no xref table; {hint}')
            if 'UNIPROT' in (from_type, to_type) and not meta.get('uniprot_version'):
                raise ValueError(f'annotation database {path} has no UniProt mappings; {hint}')
            found = {}
            keys = list(dict.fromkeys(key(x) for x in ids))
            for start in range(0, len(keys), 400):
                chunk = keys[start:start + 400]
                sql = (f'SELECT s.{column},t.lookup_id FROM xref s JOIN xref t '
                       'ON t.entrez_id=s.entrez_id AND t.id_type=? '
                       f'WHERE s.id_type=? AND s.{column} IN (' + ','.join('?' for _ in chunk) +
                       ') ORDER BY t.ordinal')
                for source_id, target in con.execute(sql, [to_type, from_type, *chunk]):
                    targets = found.setdefault(source_id, [])
                    if target not in targets:
                        targets.append(target)
    except (sqlite3.DatabaseError, json.JSONDecodeError) as exc:
        raise ValueError(f'invalid annotation SQLite database: {exc}') from exc
    pairs = [(x, target) for x in ids for target in (found.get(key(x)) or [None])]
    frame = pd.DataFrame({'from_id': pd.Series([x for x, _ in pairs], dtype=object),
                          'to_id': pd.Series([t for _, t in pairs], dtype=object)})
    unmapped = {x for x in ids if not found.get(key(x))}
    if unmapped:
        unique = len(set(ids))
        warnings.warn(f'{len(unmapped)} of {unique} unique input ID(s) ({100 * len(unmapped) / unique:.1f}%) '
                      f'could not be mapped from {from_type} to {to_type}; kept with to_id missing.',
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    frame.attrs.update(db_path=str(path), species=species, taxid=meta['taxid'], from_type=from_type,
                       to_type=to_type,
                       source_version=meta['source_version'], annotation_source=meta['source_path'],
                       uniprot_version=meta.get('uniprot_version'))
    return frame


# Var/DataFrame columns that may carry gene symbols, in the order they are tried.
_SYMBOL_COLUMNS = ('gene_symbols', 'gene_symbol', 'gene_name', 'gene_names', 'feature_name',
                   'symbol', 'gene_short_name')
_ENSEMBL_ID = re.compile(r'^ENS[A-Z]*G[0-9]{6,}(?:\.[0-9]+)?$')

def _symbol_values(values):
    """Column values as symbols: blank, NA, 'NA' and 'nan' become None."""
    out = []
    for value in values:
        text = None if value is None or (not isinstance(value, str) and pd.isna(value)) else str(value).strip()
        out.append(None if not text or text in ('NA', 'nan', '<NA>') else text)
    return out


def _detect_symbol_column(frame, exclude=()):
    """First column of ``_SYMBOL_COLUMNS`` holding mostly non-Ensembl strings, else None."""
    for column in _SYMBOL_COLUMNS:
        if column not in frame.columns or column in exclude:
            continue
        values = [v for v in _symbol_values(frame[column]) if v is not None]
        if (len(values) > 0.5 * len(frame)
                and np.mean([bool(_ENSEMBL_ID.match(v)) for v in values]) < 0.5):
            return column
    return None


def _resolve_symbol_column(frame, gene_symbol_column, label, ids, exclude=()):
    """Column name or None: explicit name, ``None`` (detect, only when most ``ids`` are Ensembl
    gene IDs) or ``False`` (do not use one)."""
    if gene_symbol_column is False:
        return None
    if gene_symbol_column is None:
        ids = [str(i) for i in ids]
        if not ids or np.mean([bool(_ENSEMBL_ID.match(i)) for i in ids]) < 0.5:
            return None
        return _detect_symbol_column(frame, exclude)
    if not isinstance(gene_symbol_column, str) or gene_symbol_column not in frame.columns:
        raise ValueError(f'gene_symbol_column {gene_symbol_column!r} is not a {label} column')
    if gene_symbol_column in exclude:
        raise ValueError('gene_symbol_column must differ from gene_column')
    return gene_symbol_column


def _builtin_mito_symbols(species):
    """{Ensembl gene ID: symbol} of the built-in mitochondrial-genome genes."""
    from sctidy.core._mito_genes_data import MITO_GENES
    return {gene_id: name for gene_id, name, _ in MITO_GENES.get(species, ())}


def _mito_source_text(source):
    """Provenance text of the built-in mitochondrial genes: the 10x reference plus any supplement."""
    text = source['reference']
    extra = source.get('supplement')
    if extra:
        text += f" + {extra['provider']} {extra['gtf_file']} ({extra['n_genes']} Mt_tRNA/Mt_rRNA genes)"
    return text


def _rename_frame(data, *, species, gene_column=None, from_type='auto', ambiguous='keep',
                  db_path=None, symbols=None, symbol_source=None):
    """Pure offline DataFrame ID renaming; return bulk_data and mapping.

    None selects the index; a string or zero-based integer selects an ID column.
    All IDs must be unique nonblank strings. Other columns (including arbitrary
    metadata), their dtypes, values and order are untouched. Empty tables are
    supported. ENSEMBL versions are stripped only for exact lookup, not output.
    One-to-many candidates are kept unresolved or raise; duplicate resolved
    symbols ALL receive SYMBOL_original_id. Collisions raise before copying.
    No aggregation, expression-scale validation, saving or object migration is
    performed. See docs/GENE_ID_RENAMING.md for the bulk-only contract.
    """
    from numbers import Integral

    if not isinstance(data, pd.DataFrame):
        raise TypeError('data must be a pandas DataFrame; AnnData is unsupported')
    if not data.columns.is_unique:
        raise ValueError('bulk column names must be unique')
    if not isinstance(ambiguous, str) or ambiguous not in ('keep', 'error'):
        raise ValueError('ambiguous must be keep or error')
    position = None
    if gene_column is not None:
        if isinstance(gene_column, str):
            if gene_column not in data.columns:
                raise ValueError('invalid gene_column')
            position = data.columns.get_loc(gene_column)
        elif isinstance(gene_column, Integral) and not isinstance(gene_column, bool):
            if not 0 <= gene_column < len(data.columns):
                raise ValueError('invalid gene_column')
            position = int(gene_column)
        else:
            raise ValueError('gene_column must be a string or zero-based integer')
    ids = list(data.index if position is None else data.iloc[:, position])
    if any(not isinstance(x, str) or not x.strip() for x in ids):
        raise ValueError('IDs must be nonmissing nonblank strings')
    if len(set(ids)) != len(ids):
        raise ValueError('IDs must be unique')

    # The native converter validates species/type/database and supplies provenance.
    # Exact queries on stripped keys match the R renamer, unlike normalized-key
    # lookup, which can merge candidates stored under distinct versioned keys.
    # Versions are stripped below (lookup) before the ENSEMBL query, so both
    # native queries are exact.
    native = convert_gene_ids(ids, species=species, from_type=from_type, db_path=db_path,
                              strip_ensembl_version=False)
    candidates = native.groupby(level=0, sort=False)['gene_symbol'].agg(list).to_dict()
    detected = []
    for identifier in ids:
        if from_type != 'auto':
            kind = from_type
        elif identifier in candidates.get(identifier, []):
            kind = 'SYMBOL'
        elif re.fullmatch(r'ENS[A-Z]*G[0-9]+(?:\.[0-9]+)?', identifier):
            kind = 'ENSEMBL'
        elif re.fullmatch(r'[0-9]+', identifier):
            kind = 'ENTREZID'
        else:
            kind = None
        detected.append(kind)
    lookup = [re.sub(r'\.[0-9]+$', '', x) if kind == 'ENSEMBL' else x
              for x, kind in zip(ids, detected)]
    ens_keys = list(dict.fromkeys(key for key, kind in zip(lookup, detected) if kind == 'ENSEMBL'))
    if ens_keys:
        ens = convert_gene_ids(ens_keys, species=species, from_type='ENSEMBL', db_path=db_path,
                               strip_ensembl_version=False)
        ens_candidates = ens.groupby(level=0, sort=False)['gene_symbol'].agg(list).to_dict()
    else:
        ens_candidates = {}
    mito = _builtin_mito_symbols(species) if ens_keys else {}
    if symbols is not None and len(symbols) != len(ids):
        raise ValueError('symbols must have one value per ID')
    given_symbols = [None] * len(ids) if symbols is None else symbols
    records = []
    for identifier, key, kind, given in zip(ids, lookup, detected, given_symbols):
        if given is not None:
            # The data's own annotation names its reference version; it wins over the database.
            records.append((identifier, key, kind, given, given, 'from_column'))
            continue
        vals = ens_candidates.get(key, []) if kind == 'ENSEMBL' else candidates.get(identifier, [])
        vals = list(dict.fromkeys(v for v in vals if pd.notna(v)))
        symbol = None
        status = 'unrecognized_kept' if kind is None else 'unmapped_kept'
        if len(vals) > 1:
            if ambiguous == 'error':
                raise ValueError(f'Ambiguous mapping for {identifier}')
            status = 'ambiguous_kept'
        elif len(vals) == 1:
            symbol = vals[0]
            status = 'symbol' if kind == 'SYMBOL' and symbol == identifier else 'mapped'
        elif kind == 'ENSEMBL' and key in mito:
            symbol, status = mito[key], 'mapped_builtin'
        records.append((identifier, key, kind, symbol, symbol or identifier, status))
    mapping = pd.DataFrame(records, columns=['original_id', 'lookup_id', 'from_type',
                                            'symbol', 'output_id', 'status'], dtype=object)
    mapped = mapping['symbol'].notna()
    duplicate = mapped & mapping['symbol'].duplicated(keep=False)
    mapping['duplicate_symbol'] = duplicate
    mapping.loc[duplicate, 'output_id'] = (mapping.loc[duplicate, 'symbol'] + '_' +
                                            mapping.loc[duplicate, 'original_id'])
    if mapping.loc[duplicate, 'output_id'].isin(ids).any() or not mapping['output_id'].is_unique:
        raise ValueError('Output identifier collision: suffix conflicts with an original name or duplicate output')
    mapping.attrs.update(native.attrs)
    mapping.attrs['strip_ensembl_version'] = True
    mapping.attrs['symbol_column'] = symbol_source or ''
    if (mapping['status'] == 'mapped_builtin').any():
        from sctidy.core._mito_genes_data import MITO_GENE_SOURCES
        mapping.attrs['builtin_mitochondrial_genes'] = _mito_source_text(MITO_GENE_SOURCES[species])
    pattern = mitochondrial_pattern(species)
    if (pattern and ids and np.mean([kind == 'ENSEMBL' for kind in detected]) >= 0.5
            and not mapping['output_id'].str.contains(pattern).any()):
        warnings.warn(f'convert_gene_ids_to_symbol: no output name matches {pattern!r}, so '
                      'mitochondrial percentages computed from these names will be 0; the input '
                      'may lack mitochondrial genes, or they kept IDs the database does not map',
                      UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    output = data.copy(deep=True)
    output_ids = mapping['output_id'].tolist()
    if output_ids != ids:
        if position is None:
            output.index = pd.Index(output_ids, name=data.index.name)
        else:
            output.isetitem(position, mapping['output_id'].to_numpy(copy=True))
    return {'bulk_data': output, 'mapping': mapping}


def _feature_reference_paths(value, changed):
    """Inspect supported uns containers without rewriting any result or model."""
    import numpy as np
    from numbers import Number

    paths, active = [], set()

    def visit(obj, path):
        if isinstance(obj, (str, bytes)):
            if isinstance(obj, bytes):
                try:
                    obj = obj.decode('utf-8')
                except UnicodeDecodeError as exc:
                    raise TypeError(f'cannot inspect non-UTF8 uns bytes at {path}') from exc
            if obj in changed:
                paths.append(path)
            return
        if obj is None or isinstance(obj, (Number, np.number, np.bool_)):
            return
        if len(active) >= 100:
            raise ValueError(f'uns nesting too deep to inspect safely at {path}')
        identity = id(obj)
        if identity in active:
            raise ValueError(f'cyclic uns container at {path}')
        active.add(identity)
        try:
            if isinstance(obj, dict):
                for i, (key, item) in enumerate(obj.items()):
                    visit(key, f'{path}.keys[{i}]')
                    child = f'{path}[{key!r}]'
                    if isinstance(key, str) and ('rank_genes_groups' in key or
                            key in ('marker_genes', 'rank_features', 'differential_expression')):
                        paths.append(child + ' (known feature result)')
                    visit(item, child)
            elif isinstance(obj, (list, tuple, pd.Index)):
                if isinstance(obj, pd.Index):
                    visit(obj.names, path + '.names')
                for i, item in enumerate(obj):
                    visit(item, f'{path}[{i}]')
            elif isinstance(obj, pd.DataFrame):
                visit(obj.index, path + '.index')
                visit(obj.columns, path + '.columns')
                visit(obj.to_numpy(), path + '.values')
            elif isinstance(obj, pd.Series):
                visit(obj.index, path + '.index')
                visit(obj.name, path + '.name')
                visit(obj.to_numpy(), path + '.values')
            elif isinstance(obj, np.ndarray):
                if obj.dtype.names:
                    for field in obj.dtype.names:
                        visit(field, path + '.dtype.names')
                        visit(obj[field], f'{path}[{field!r}]')
                elif obj.dtype.kind in 'OUS':
                    for index in np.ndindex(obj.shape):
                        visit(obj[index], f'{path}[{index}]')
                elif obj.dtype.kind not in 'biufcmM':
                    raise TypeError(f'cannot inspect uns array at {path}: {obj.dtype}')
            elif obj is pd.NA or obj is pd.NaT:
                return
            else:
                raise TypeError(f'cannot inspect uns object at {path}: {type(obj).__name__}')
        finally:
            active.remove(identity)

    try:
        visit(value, 'uns')
    except RecursionError as exc:
        raise ValueError('uns nesting too deep to inspect safely') from exc
    return list(dict.fromkeys(paths))


def _rename_anndata(adata, *, species, from_type='auto', ambiguous='keep', db_path=None,
                    inplace=False, reference_policy='error', gene_symbol_column=None):
    """Rename the current AnnData feature axis using the offline bulk rules.

    Accept native in-memory AnnData or sctidy_object; always return AnnData.
    Public entry: convert_gene_ids_to_symbol.
    Raw is an independent, preserved namespace. Existing uns references are
    rejected by default, or explicitly preserved (never automatically migrated).
    All preparation precedes a small, non-callback commit; no expression copy
    is needed for inplace=True. See docs/GENE_ID_RENAMING.md for boundaries.
    """
    import anndata as ad
    import numpy as np
    from sctidy.core.tidy_object import sctidy_object
    from sctidy.core.single_cell import _validate

    if type(inplace) is not bool:
        raise TypeError('inplace must be bool')
    if not isinstance(reference_policy, str) or reference_policy not in ('error', 'preserve'):
        raise ValueError('reference_policy must be error or preserve')
    if isinstance(adata, sctidy_object):
        adata = adata.adata
    if type(adata) is not ad.AnnData:
        raise TypeError('expected native AnnData or sctidy_object')
    if adata.isbacked:
        raise ValueError('backed AnnData is unsupported; call .to_memory() explicitly')
    if inplace and adata.is_view:
        raise ValueError('inplace view is unsupported; copy explicitly')
    _validate(adata)
    if 'original_id' in adata.var.columns:
        raise ValueError("var['original_id'] already exists")
    if 'gene_id_renaming' in adata.uns:
        raise ValueError("uns['gene_id_renaming'] already exists")

    column = _resolve_symbol_column(adata.var, gene_symbol_column, 'var', adata.var_names)
    result = _rename_frame(
        pd.DataFrame(index=adata.var_names), species=species, from_type=from_type,
        ambiguous=ambiguous, db_path=db_path,
        symbols=None if column is None else _symbol_values(adata.var[column]),
        symbol_source=column)
    mapping = result['mapping']
    old, new = mapping.original_id.tolist(), mapping.output_id.tolist()
    changed = {a for a, b in zip(old, new) if a != b}
    paths = _feature_reference_paths(adata.uns, changed)
    if reference_policy == 'error' and paths:
        raise ValueError('existing uns feature references: ' + '; '.join(paths) +
                         "; explicitly select reference_policy='preserve' to retain old references")

    # Only primitive arrays/scalars are added: missing mapping strings use ''.
    record = {
        'schema_version': '1', 'raw_policy': 'preserve',
        'reference_policy': reference_policy,
        'uns_reference_policy': 'preserve_original_content_no_model_migration',
        'reference_paths': np.asarray(paths, dtype=str),
        'references_use_old_ids': bool(paths),
        'ambiguous': ambiguous,
        'mapping': {column: (mapping[column].to_numpy(dtype=bool, copy=True)
                            if column == 'duplicate_symbol' else
                            np.asarray(mapping[column].fillna('').tolist(), dtype=str))
                    for column in mapping.columns},
        'provenance': dict(mapping.attrs),
    }
    from sctidy.core.single_cell import _shared_copy
    target = adata if inplace else _shared_copy(adata)  # matrices shared read-only
    uns = dict(target.uns)
    uns['gene_id_renaming'] = record
    _commit_var_names(target, new, {'original_id': old}, uns)
    return target


def _commit_var_names(target, new, columns, uns):
    """Rename ``target.var_names`` to ``new``, add var ``columns`` and set ``uns``; raw is untouched.

    AnnData's public var setter mutates existing varm DataFrames. Commit the fully prepared
    backing state instead, preserving raw and all matrix slots. No user setters, copying,
    database access or validation runs after the state is prepared.
    """
    frame = target.var.copy(deep=True)
    names = target._prep_dim_index(pd.Index(new, name=target.var_names.name), 'var')
    for column, values in columns.items():
        frame[column] = values
    frame.index = names
    varm, varp = dict(target.varm), dict(target.varp)
    for value_dict, square in ((varm, False), (varp, True)):
        for key, value in value_dict.items():
            if isinstance(value, pd.DataFrame):
                value = value.copy(deep=True)
                value.index = names
                if square:
                    value.columns = names
                value_dict[key] = value
    target.__dict__.update(_var=frame, _varm=varm, _varp=varp, _uns=uns)


@sctidy_io
@single_threaded
def convert_gene_ids_to_symbol(data, *, species=None, gene_column=None,
                               from_type='auto', ambiguous='keep', db_path=None, inplace=False,
                               reference_policy='error', gene_symbol_column=None) -> Any:
    """Rename feature IDs to gene symbols offline (R convert_gene_ids_to_symbol).

    ``data`` is either a pandas DataFrame (features in rows: the index, or the
    column named/positioned by ``gene_column``) or an in-memory AnnData /
    sctidy_object (the var axis; single-cell or bulk object). ``species`` is
    'human' or 'mouse' and describes the input IDs; ``None`` uses the species
    recorded on the object, else the Ensembl gene-ID prefixes, and raises when
    neither gives it.

    Rules shared by both inputs: IDs must be unique nonblank strings; ENSEMBL
    versions are stripped only for exact lookup, not output; unmapped and
    one-to-many IDs are kept unchanged (``ambiguous='error'`` raises instead);
    duplicate resolved symbols all become ``SYMBOL_originalID``; collisions
    raise before anything is copied. No aggregation is performed.

    Returns, for a DataFrame, ``{'bulk_data': renamed copy, 'mapping': per-ID
    table}`` (R ``return_type='both'`` names); for AnnData/sctidy_object, the same type with renamed var_names,
    ``var['original_id']`` and ``uns['gene_id_renaming']`` (``inplace=True``
    edits and returns the input). ``inplace``/``reference_policy`` apply only
    to AnnData input (existing uns feature references raise unless
    ``reference_policy='preserve'``); ``gene_column`` only to DataFrames.
    See docs/GENE_ID_RENAMING.md.

    Parameters
    ----------
    data : required
        ``pandas.DataFrame`` (features in rows), ``AnnData`` or ``sctidy_object`` (in memory).
    species : default None
        Species of the input IDs, ``'human'`` or ``'mouse'``. ``None`` uses the species recorded on
        the object (for a DataFrame, its ``attrs['species']``), else the Ensembl gene-ID prefixes
        (``ENSG`` human, ``ENSMUSG`` mouse), and raises when neither gives it (e.g. a DataFrame of
        symbols).
    gene_column : default None
        DataFrame only: column name or zero-based position holding the IDs; ``None`` uses the
        index.
    from_type : default 'auto'
        ``'auto'``, ``'ENSEMBL'``, ``'ENTREZID'`` or ``'SYMBOL'``.
    ambiguous : default 'keep'
        One-to-many mappings: ``'keep'`` (keep the original ID) or ``'error'`` (raise).
    db_path : default None
        Annotation SQLite path; ``None`` searches the default locations.
    inplace : default False
        AnnData/sctidy_object only; bool, ``True`` edits and returns the input.
    reference_policy : default 'error'
        AnnData/sctidy_object only: ``'error'`` raises if ``uns`` contains references to IDs that
        would change; ``'preserve'`` keeps them unchanged (recorded, not migrated).
    gene_symbol_column : default None
        Var column (AnnData) or column (DataFrame, other than ``gene_column``) with the data's own
        symbols. ``None`` detects one when most IDs are Ensembl gene IDs; ``False`` uses the
        database only.

    Returns
    -------
    for a DataFrame, ``dict`` with keys ``bulk_data`` (renamed copy) and ``mapping`` (per-ID table
    with ``original_id``, ``lookup_id``, ``from_type``, ``symbol``, ``output_id``, ``status``,
    ``duplicate_symbol``); for AnnData/sctidy_object, the same type with renamed ``var_names``,
    ``var['original_id']`` and ``uns['gene_id_renaming']``.

    Examples
    --------
    >>> from sctidy.core.gene_annotation_db import convert_gene_ids_to_symbol
    >>> converted = convert_gene_ids_to_symbol(adata, species='human', from_type='ENSEMBL')
    """
    import anndata as ad
    from sctidy.core.tidy_object import sctidy_object
    if isinstance(data, pd.DataFrame):
        if inplace is not False or reference_policy != 'error':
            raise ValueError('inplace and reference_policy apply only to AnnData/sctidy_object input')
        if gene_column is None:
            ids = data.index
        elif isinstance(gene_column, str) and gene_column in data.columns:
            ids = data[gene_column]
        elif isinstance(gene_column, int) and not isinstance(gene_column, bool) and 0 <= gene_column < data.shape[1]:
            ids = data.iloc[:, gene_column]
        else:
            ids = None                       # _rename_frame raises the precise error
        species = table_species(species, data, caller='convert_gene_ids_to_symbol')
        species = resolve_species(species, ids, caller='convert_gene_ids_to_symbol')
        # An invalid gene_column is reported by _rename_frame, before any symbol-column check.
        column = None if ids is None else _resolve_symbol_column(
            data, gene_symbol_column, 'DataFrame', ids,
            exclude=() if gene_column is None else (ids.name,))
        return _rename_frame(data, species=species, gene_column=gene_column, from_type=from_type,
                             ambiguous=ambiguous, db_path=db_path,
                             symbols=None if column is None else _symbol_values(data[column]),
                             symbol_source=column)
    if not isinstance(data, (ad.AnnData, sctidy_object)):
        raise TypeError('data must be a pandas DataFrame, AnnData or sctidy_object')
    if gene_column is not None:
        raise ValueError('gene_column applies only to DataFrame input; AnnData renames var_names')
    adata = data.adata if isinstance(data, sctidy_object) else data
    species = resolve_species(species, adata, caller='convert_gene_ids_to_symbol')
    result = _rename_anndata(adata, species=species, from_type=from_type, ambiguous=ambiguous,
                             db_path=db_path, inplace=inplace, reference_policy=reference_policy,
                             gene_symbol_column=gene_symbol_column)
    if inplace:
        return data
    return sctidy_object(result) if isinstance(data, sctidy_object) else result


@sctidy_io
@single_threaded
def build_gene_homology_db(homology_path, crossrefs_path, phenotype_path, db_path, *,
                           manifest_path, overwrite=False):
    """Atomically build the offline MGI index from local reports and verified metadata.

    Parameters
    ----------
    homology_path : required
        Local ``HOM_MouseHumanSequence.rpt``.
    crossrefs_path : required
        Local ``HGNC_AllianceHomology.rpt``.
    phenotype_path : required
        Local ``HMD_HumanPhenotype.rpt``.
    db_path : required
        Output SQLite path; must not be one of the inputs and its parent must exist.
    manifest_path : required
        JSON list with exactly one record per report file (``file``, ``url``, ``sha256``,
        ``bytes``, ``status`` 200, ``last_modified``, ``downloaded_at``).
    overwrite : default False
        Bool; allow replacing an existing ``db_path``.

    Returns
    -------
    ``dict`` of table row counts (``genes``, ``classes``, ``members``, ``crossrefs``,
    ``phenotypes``).

    Examples
    --------
    >>> from sctidy.core.gene_annotation_db import build_gene_homology_db
    >>> row_counts = build_gene_homology_db('HOM_MouseHumanSequence.rpt', 'HGNC_AllianceHomology.rpt', 'HMD_HumanPhenotype.rpt',
    ...                                     'mgi_homology.sqlite', manifest_path='mgi_manifest.json')
    """
    from sctidy.core._mgi_homology import _build
    return _build(homology_path, crossrefs_path, phenotype_path, db_path,
                  manifest_path=manifest_path, overwrite=overwrite)
