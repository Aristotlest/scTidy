"""Regenerate sctidy/core/gene_aliases_{human,mouse}.tsv.gz (built-in tables of update_gene_symbols).

Usage (development only; the OrgDb SQLite files are not shipped):

    python -B scripts/build_gene_alias_map.py \
        --human <R library>/org.Hs.eg.db --mouse <R library>/org.Mm.eg.db --output-dir sctidy/core

Each argument is an installed Bioconductor OrgDb package directory (``DESCRIPTION`` and
``extdata/org.*.eg.sqlite``), the same source as the annotation databases of
``convert_gene_ids_to_symbol``. Rows are ``alias<TAB>symbols``: every NCBI Gene alias (HGNC/MGI
previous and alias symbols included) that is not itself a current symbol, with the sorted,
``;``-joined current symbols of the genes that carry it (one symbol = unambiguous). The output is
byte-reproducible (gzip mtime 0).
"""
import argparse
import gzip
import hashlib
from pathlib import Path
import sqlite3

_SQLITE = {'human': 'org.Hs.eg.sqlite', 'mouse': 'org.Mm.eg.sqlite'}
_ORGANISM = {'human': 'Homo sapiens', 'mouse': 'Mus musculus'}


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _description(package):
    fields = {}
    for line in (Path(package) / 'DESCRIPTION').read_text().splitlines():
        key, sep, value = line.partition(':')
        if sep and not line.startswith((' ', '\t')):
            fields[key.strip()] = value.strip()
    return fields


def _table(package, species):
    path = Path(package) / 'extdata' / _SQLITE[species]
    con = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    try:
        meta = dict(con.execute('SELECT name, value FROM metadata'))
        if meta.get('ORGANISM') != _ORGANISM[species]:
            raise ValueError(f'{path}: ORGANISM {meta.get("ORGANISM")!r} is not {_ORGANISM[species]!r}')
        rows = con.execute(
            "SELECT a.alias_symbol, group_concat(DISTINCT i.symbol) FROM alias a "
            "JOIN gene_info i ON a._id = i._id "
            "WHERE a.alias_symbol NOT IN (SELECT symbol FROM gene_info) "
            "AND trim(a.alias_symbol) != '' GROUP BY a.alias_symbol").fetchall()
    finally:
        con.close()
    table = sorted((alias, ';'.join(sorted(set(symbols.split(','))))) for alias, symbols in rows)
    description = _description(package)
    header = {
        'source': f'{description["Package"]} {description["Version"]}',
        'gene_source_date': meta.get('EGSOURCEDATE', ''),
        'sqlite': path.name,
        'sqlite_sha256': _sha256(path),
        'n_aliases': str(len(table)),
        'n_unambiguous': str(sum(';' not in s for _, s in table)),
    }
    return header, table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--human', required=True)
    parser.add_argument('--mouse', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    for species, package in (('human', args.human), ('mouse', args.mouse)):
        header, table = _table(package, species)
        lines = [f'# {key}: {value}' for key, value in header.items()]
        lines += ['alias\tsymbols'] + [f'{a}\t{s}' for a, s in table]
        target = Path(args.output_dir) / f'gene_aliases_{species}.tsv.gz'
        with open(target, 'wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0, filename='') as out:
            out.write(('\n'.join(lines) + '\n').encode('utf-8'))
        print(species, header['source'], header['n_aliases'], header['n_unambiguous'], target)


if __name__ == '__main__':
    main()
