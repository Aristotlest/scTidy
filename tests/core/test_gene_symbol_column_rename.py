"""convert_gene_ids_to_symbol: the data's own symbol column, the built-in mitochondrial genes
and the no-mitochondrial-gene check (synthetic SQLite database, offline)."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.core._mito_genes_data import MITO_GENE_SOURCES, MITO_GENES
from sctidy.core.gene_annotation_db import convert_gene_ids_to_symbol as rename
from tests.stats.test_bulk_gene_symbol_rename import database, offline  # noqa: F401


def _ids(species, n):
    prefix = 'ENSG' if species == 'human' else 'ENSMUSG'
    return [f'{prefix}{90000000000 + i:011d}' for i in range(n)]


def _adata(var):
    return ad.AnnData(np.ones((2, len(var)), dtype=np.float32), var=var)


def test_builtin_mitochondrial_genes(database):
    species, _, path = database
    (mito_id, mito_name, _), = MITO_GENES[species][:1]
    ids = [mito_id + '.3'] + _ids(species, 3)
    out = rename(_adata(pd.DataFrame(index=ids)), species=species, db_path=path)
    assert out.var_names[0] == mito_name
    mapping = out.uns['gene_id_renaming']['mapping']
    assert mapping['status'][0] == 'mapped_builtin'
    provenance = out.uns['gene_id_renaming']['provenance']['builtin_mitochondrial_genes']
    assert provenance.startswith(MITO_GENE_SOURCES[species]['reference'])
    assert MITO_GENE_SOURCES[species]['supplement']['gtf_file'] in provenance
    assert list(out.var_names[1:]) == ids[1:]


def test_builtin_mitochondrial_genes_cover_trna_and_rrna(database):
    species, _, path = database
    genes = MITO_GENES[species]
    names = [name for _, name, _ in genes]
    prefix = 'MT-' if species == 'human' else 'mt-'
    assert len(genes) == 37 and len({g for g, _, _ in genes}) == 37
    assert all(name.startswith(prefix) for name in names)
    assert sum(name.startswith(prefix + 'T') for name in names) == 22          # Mt_tRNA
    assert sum(name.startswith(prefix + ('RNR' if species == 'human' else 'Rnr')) for name in names) == 2
    rrna = next(gene_id for gene_id, name, _ in genes if name.startswith(prefix + ('RNR' if species == 'human' else 'Rnr')))
    out = rename(_adata(pd.DataFrame(index=[rrna] + _ids(species, 3))), species=species, db_path=path)
    assert out.var_names[0].startswith(prefix)
    assert out.uns['gene_id_renaming']['mapping']['status'][0] == 'mapped_builtin'


def test_symbol_column_detected_and_preferred(database):
    species, _, path = database
    (mito_id, mito_name, _), = MITO_GENES[species][:1]
    ids = _ids(species, 4) + [mito_id]
    var = pd.DataFrame({'gene_symbols': ['GeneA', None, 'GENE_C', 'GeneD', 'NA']}, index=ids)
    out = rename(_adata(var), species=species, db_path=path)
    assert list(out.var_names) == ['GeneA', ids[1], 'GENE_C', 'GeneD', mito_name]
    record = out.uns['gene_id_renaming']
    assert list(record['mapping']['status']) == ['from_column', 'unmapped_kept', 'from_column',
                                                 'from_column', 'mapped_builtin']
    assert record['provenance']['symbol_column'] == 'gene_symbols'
    off = rename(_adata(var), species=species, db_path=path, gene_symbol_column=False)
    assert off.var_names[0] == ids[0]
    with pytest.raises(ValueError, match='not a var column'):
        rename(_adata(var), species=species, db_path=path, gene_symbol_column='missing')


def test_symbol_column_not_detected_for_symbol_ids(database):
    species, _, path = database
    var = pd.DataFrame({'symbol': ['old', 'labels']}, index=['B', 'unknown'])
    out = rename(_adata(var), species=species, db_path=path)
    assert 'old' not in out.var_names


@pytest.mark.filterwarnings('ignore:convert_gene_ids_to_symbol. no output name')
def test_dataframe_symbol_column(database):
    species, _, path = database
    ids = _ids(species, 2)
    data = pd.DataFrame({'gene_id': ids, 'gene_name': ['X1', 'X2'], 's1': [1, 2]})
    result = rename(data, species=species, db_path=path, gene_column='gene_id')
    assert result['bulk_data']['gene_id'].tolist() == ['X1', 'X2']
    assert result['mapping']['status'].tolist() == ['from_column', 'from_column']


def test_warns_when_no_mitochondrial_name(database):
    species, _, path = database
    pattern = '^MT-' if species == 'human' else '^mt-'
    with pytest.warns(UserWarning, match=f"no output name matches '\\{pattern}'"):
        rename(_adata(pd.DataFrame(index=_ids(species, 3))), species=species, db_path=path)
