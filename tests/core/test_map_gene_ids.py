"""map_gene_ids on synthetic OrgDb/UniProt fixtures (not claims about real release content)."""
import gzip
import shutil
import socket
import sqlite3
import warnings

import pandas as pd
import pytest

from sctidy.core.gene_annotation_db import build_gene_annotation_db as build, map_gene_ids

# idmapping_selected.tab columns: 1 UniProtKB-AC, 3 GeneID, 13 NCBI-taxon (22 in total).
IDMAPPING = [('P12345', '101', '9606'), ('P23456', '102; 999', '9606'),
             ('Q9ABC1', '103', '9606'),            # unreviewed: never imported
             ('A0A024R161', '101', '9606')]
REVIEWED = ['P12345', 'P23456', 'A0A024R161']


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def fail(*a, **k):
        raise AssertionError('network forbidden')
    monkeypatch.setattr(socket, 'socket', fail)


def orgdb(path):
    with sqlite3.connect(path) as c:
        c.executescript('''CREATE TABLE metadata(name TEXT,value TEXT);
        CREATE TABLE genes(_id INTEGER,gene_id TEXT);
        CREATE TABLE gene_info(_id INTEGER,gene_name TEXT,symbol TEXT);
        CREATE TABLE ensembl(_id INTEGER,ensembl_id TEXT);''')
        c.executemany('INSERT INTO metadata VALUES (?,?)', [('TAXID', '9606'), ('DBSCHEMA', 'HUMAN_DB')])
        c.executemany('INSERT INTO genes VALUES (?,?)', [(1, '101'), (2, '102'), (3, '103')])
        c.executemany('INSERT INTO gene_info VALUES (?,?,?)', [(1, 'a', 'A'), (2, 'b', 'B'), (3, 'c', 'C')])
        c.executemany('INSERT INTO ensembl VALUES (?,?)', [(1, 'ENSG1'), (2, 'ENSG2'), (1, 'ENSG9'), (3, 'ENSG9')])
    return path


def uniprot_files(directory, rows=IDMAPPING, reviewed=REVIEWED, compress=True):
    directory.mkdir(exist_ok=True)
    lines = []
    for accession, gene, taxon in rows:
        fields = [''] * 22
        fields[0], fields[1], fields[2], fields[12] = accession, accession + '_HUMAN', gene, taxon
        lines.append('\t'.join(fields) + '\n')
    table = directory / ('idmapping.tab.gz' if compress else 'idmapping.tab')
    with (gzip.open(table, 'wt') if compress else open(table, 'w')) as handle:
        handle.writelines(lines)
    listed = directory / 'reviewed.list'
    listed.write_text(''.join(x + '\n' for x in reviewed))
    return table, listed


@pytest.fixture
def db(tmp_path):
    table, listed = uniprot_files(tmp_path / 'uniprot')
    out = tmp_path / 'hsa.sqlite'
    build(orgdb(tmp_path / 'org.sqlite'), out, species='human', source_version='fixture',
          uniprot_path=table, uniprot_reviewed_path=listed, uniprot_version='2099_01')
    return out


def pairs(frame):
    return [(a, None if pd.isna(b) else b) for a, b in zip(frame['from_id'], frame['to_id'])]


def test_directions_long_output_and_reviewed_only(db):
    with pytest.warns(UserWarning, match=r'1 of 3 unique input ID\(s\).*SYMBOL to UNIPROT') as caught:
        result = map_gene_ids(['A', 'B', 'C'], from_type='SYMBOL', to_type='UNIPROT', species='human', db_path=db)
    assert len(caught) == 1
    assert type(result) is pd.DataFrame and list(result.columns) == ['from_id', 'to_id']
    # one-to-many expands rows; the unreviewed Q9ABC1 of gene 103 is absent -> C kept with NA
    assert pairs(result) == [('A', 'A0A024R161'), ('A', 'P12345'), ('B', 'P23456'), ('C', None)]
    assert result.attrs['uniprot_version'] == '2099_01' and result.attrs['source_version'] == 'fixture'
    assert result.attrs['from_type'] == 'SYMBOL' and result.attrs['to_type'] == 'UNIPROT'
    with pytest.warns(UserWarning, match='1 of 2'):
        back = map_gene_ids(['P23456', 'Q9ABC1'], from_type='UNIPROT', to_type='ENTREZID', species='human', db_path=db)
    assert pairs(back) == [('P23456', '102'), ('Q9ABC1', None)]
    with warnings.catch_warnings():
        warnings.simplefilter('error')       # everything maps -> no warning
        assert pairs(map_gene_ids(['P12345'], from_type='UNIPROT', to_type='ENSEMBL', species='human', db_path=db)) == \
            [('P12345', 'ENSG1'), ('P12345', 'ENSG9')]
        assert pairs(map_gene_ids(['101', '103'], from_type='ENTREZID', to_type='SYMBOL', species='human', db_path=db)) == \
            [('101', 'A'), ('103', 'C')]


def test_ensembl_version_suffix_is_removed_before_lookup(db):
    result = map_gene_ids(['ENSG9.3', 'ENSG2', 'ENSG1.17'], from_type='ENSEMBL', to_type='SYMBOL', species='human', db_path=db)
    assert pairs(result) == [('ENSG9.3', 'A'), ('ENSG9.3', 'C'), ('ENSG2', 'B'), ('ENSG1.17', 'A')]
    # outputs are the snapshot's unversioned IDs
    assert pairs(map_gene_ids(['C'], from_type='SYMBOL', to_type='ENSEMBL', species='human', db_path=db)) == [('C', 'ENSG9')]


def test_input_duplicates_kept_and_pairs_unique_per_input(db):
    ids = ['ENSG9', 'A', 'ENSG9']
    result = map_gene_ids(ids[::2], from_type='ENSEMBL', to_type='UNIPROT', species='human', db_path=db)
    # ENSG9 -> genes 101 and 103 -> each accession once per input occurrence
    assert pairs(result) == [('ENSG9', 'A0A024R161'), ('ENSG9', 'P12345')] * 2
    assert not result.iloc[:2].duplicated().any()
    assert len(result.drop_duplicates(['from_id', 'to_id'])) == 2
    empty = map_gene_ids([], from_type='SYMBOL', to_type='ENTREZID', species='human', db_path=db)
    assert empty.shape == (0, 2)


def test_build_records_uniprot_provenance_and_keeps_mapping_table(db, tmp_path):
    plain = tmp_path / 'plain.sqlite'
    build(orgdb(tmp_path / 'org2.sqlite'), plain, species='human', source_version='fixture')
    q = 'SELECT id_type,lookup_id,normalized_id,gene_symbol,ordinal FROM mapping ORDER BY ordinal'
    with sqlite3.connect(db) as a, sqlite3.connect(plain) as b:
        assert a.execute(q).fetchall() == b.execute(q).fetchall()
        meta = dict(a.execute('SELECT name,value FROM metadata'))
        assert not dict(b.execute('SELECT name,value FROM metadata')).get('uniprot_version')
    assert meta['uniprot_version'] == '2099_01' and meta['xref_schema_version'] == '1'
    assert meta['uniprot_filter'].startswith('reviewed')
    assert '"geneids_not_in_orgdb": 1' in meta['uniprot_stats'] and '"pairs": 3' in meta['uniprot_stats']
    # a snapshot without UniProt still maps the OrgDb types but refuses UNIPROT
    assert pairs(map_gene_ids(['A'], from_type='SYMBOL', to_type='ENTREZID', species='human', db_path=plain)) == [('A', '101')]
    with pytest.raises(ValueError, match='no UniProt mappings'):
        map_gene_ids(['A'], from_type='SYMBOL', to_type='UNIPROT', species='human', db_path=plain)
    # snapshots built before the xref table raise with a rebuild hint
    old = tmp_path / 'old.sqlite'
    shutil.copy(plain, old)
    with sqlite3.connect(old) as c:
        c.execute('DROP TABLE xref')
        c.execute("DELETE FROM metadata WHERE name='xref_schema_version'")
    with pytest.raises(ValueError, match='no xref table.*build_gene_annotation_db'):
        map_gene_ids(['A'], from_type='SYMBOL', to_type='ENTREZID', species='human', db_path=old)
    # plain (uncompressed) idmapping files are accepted too
    table, listed = uniprot_files(tmp_path / 'plain_uniprot', compress=False)
    other = tmp_path / 'other.sqlite'
    build(orgdb(tmp_path / 'org3.sqlite'), other, species='human', source_version='fixture',
          uniprot_path=table, uniprot_reviewed_path=listed, uniprot_version='2099_01')
    assert pairs(map_gene_ids(['B'], from_type='SYMBOL', to_type='UNIPROT', species='human', db_path=other)) == [('B', 'P23456')]


@pytest.mark.parametrize('kwargs, error', [
    (dict(from_type='SYMBOL', to_type='SYMBOL'), 'must differ'),
    (dict(from_type='symbol', to_type='ENTREZID'), 'from_type must be one of'),
    (dict(from_type='SYMBOL', to_type='REFSEQ'), 'to_type must be one of'),
    (dict(from_type='SYMBOL', to_type='ENTREZID', species='rat'), None),
])
def test_invalid_options(db, kwargs, error):
    with pytest.raises((TypeError, ValueError), match=error):
        map_gene_ids(['A'], db_path=db, **{'species': 'human', **kwargs})


@pytest.mark.parametrize('ids', ['A', [None], [' '], [1], 42])
def test_invalid_ids(db, ids):
    with pytest.raises((TypeError, ValueError)):
        map_gene_ids(ids, from_type='SYMBOL', to_type='ENTREZID', species='human', db_path=db)


def test_invalid_uniprot_sources(tmp_path):
    src = orgdb(tmp_path / 'org.sqlite')
    table, listed = uniprot_files(tmp_path / 'u')
    with pytest.raises(ValueError, match='go together'):
        build(src, tmp_path / 'a', species='human', source_version='f', uniprot_path=table)
    with pytest.raises(ValueError, match='uniprot_version'):
        build(src, tmp_path / 'a', species='human', source_version='f', uniprot_path=table,
              uniprot_reviewed_path=listed, uniprot_version=' ')
    mouse_rows = [(a, g, '10090') for a, g, _ in IDMAPPING]
    table, listed = uniprot_files(tmp_path / 'm', rows=mouse_rows)
    with pytest.raises(ValueError, match='NCBI-taxon'):
        build(src, tmp_path / 'a', species='human', source_version='f', uniprot_path=table,
              uniprot_reviewed_path=listed, uniprot_version='x')
    table, listed = uniprot_files(tmp_path / 'b', reviewed=['not an accession'])
    with pytest.raises(ValueError, match='not a UniProtKB accession'):
        build(src, tmp_path / 'a', species='human', source_version='f', uniprot_path=table,
              uniprot_reviewed_path=listed, uniprot_version='x')
    assert not (tmp_path / 'a').exists() and not list(tmp_path.glob('.*.tmp'))
