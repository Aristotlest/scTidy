"""update_gene_symbols: one-to-one previous/alias -> current symbol renames from the built-in table."""
import gzip
from importlib import resources

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import sctidy as st
from sctidy.core.gene_symbol_update import _alias_table, update_gene_symbols
from sctidy.core.tidy_object import sctidy_object


def _adata(names, uns=None):
    x = sp.csr_matrix(np.arange(2 * len(names), dtype=np.float32).reshape(2, len(names)))
    a = ad.AnnData(x, obs=pd.DataFrame(index=['c1', 'c2']), var=pd.DataFrame(index=list(names)))
    a.layers['counts'] = x.copy()
    a.varm['loadings'] = pd.DataFrame({'pc1': np.arange(len(names), dtype=float)}, index=list(names))
    a.raw = a.copy()
    if uns:
        a.uns.update(uns)
    return a


def test_tables_are_shipped_with_provenance():
    for species in ('human', 'mouse'):
        table, header = _alias_table(species)
        assert header['source'].startswith('org.') and header['source'].endswith('3.24.6')
        assert int(header['n_aliases']) == len(table)
        assert int(header['n_unambiguous']) == sum(len(v) == 1 for v in table.values())
        path = resources.files('sctidy.core') / f'gene_aliases_{species}.tsv.gz'
        with path.open('rb') as raw, gzip.open(raw, 'rt') as handle:
            assert sum(1 for _ in handle) == len(table) + len(header) + 1


def test_one_to_one_renames_and_record(capsys):
    a = _adata(['SEPT7', 'MARCH1', 'AIM1', 'C1orf10', 'CRNN', 'GAPDH'])
    before = a.var_names.tolist()
    out = st.update_gene_symbols(a, species='human')
    printed = capsys.readouterr().out
    assert out.adata.var_names.tolist() == ['SEPTIN7', 'MARCHF1', 'AIM1', 'C1orf10', 'CRNN', 'GAPDH']
    assert out.adata.var['original_symbol'].tolist() == before
    assert a.var_names.tolist() == before and 'original_symbol' not in a.var    # input untouched
    assert out.adata.raw.var_names.tolist() == before                           # raw unchanged
    assert out.adata.varm['loadings'].index.tolist() == out.adata.var_names.tolist()
    np.testing.assert_array_equal(out.adata.X.toarray(), a.X.toarray())
    record = out.adata.uns['sctidy']['gene_symbol_update']
    assert record['source'] == 'org.Hs.eg.db 3.24.6' and record['species'] == 'human'
    assert record['original'].tolist() == ['SEPT7', 'MARCH1']
    assert record['updated'].tolist() == ['SEPTIN7', 'MARCHF1']
    assert record['kept_ambiguous'].tolist() == ['AIM1']
    assert record['kept_target_present'].tolist() == ['C1orf10']
    assert 'update_gene_symbols: 2 outdated symbols renamed' in printed
    assert 'SEPT7 -> SEPTIN7' in printed and 'kept 1 aliases of several genes and 1' in printed


def test_aliases_sharing_a_target_are_kept():
    out = update_gene_symbols(_adata(['SEPT7', 'CDC10', 'ACTB']), species='human')
    assert out.var_names.tolist() == ['SEPT7', 'CDC10', 'ACTB']
    assert out.uns['sctidy']['gene_symbol_update']['kept_target_present'].tolist() == ['SEPT7', 'CDC10']
    assert 'original_symbol' not in out.var


def test_rerun_is_idempotent_and_keeps_first_names(capsys):
    once = update_gene_symbols(_adata(['SEPT7', 'ACTB']), species='human')
    once.var.loc['ACTB', 'original_symbol'] = ''
    twice = update_gene_symbols(once, species='human')
    assert 'no outdated symbols found' in capsys.readouterr().out
    assert twice.var_names.tolist() == ['SEPTIN7', 'ACTB']
    assert twice.uns['sctidy']['gene_symbol_update']['original'].tolist() == ['SEPT7']


def test_mouse_and_mapping_input(capsys):
    samples = {'B': _adata(['Sept7', 'Actb']), 'A': sctidy_object(_adata(['Cdc10', 'Gapdh']))}
    out = st.update_gene_symbols(samples, species='mouse')
    printed = capsys.readouterr().out
    assert list(out) == ['B', 'A']
    for name in out:
        got = out[name].adata if isinstance(out[name], sctidy_object) else out[name]
        assert got.var_names[0] == 'Septin7'
    assert 'update_gene_symbols [B]: 1 outdated' in printed and 'update_gene_symbols [A]: 1' in printed


def test_ensembl_names_get_a_hint(capsys):
    update_gene_symbols(_adata(['ENSG00000075624', 'ENSG00000111640']), species='human')
    assert 'convert them first with convert_gene_ids_to_symbol' in capsys.readouterr().out


def test_uns_references_raise_unless_preserved():
    a = _adata(['SEPT7', 'ACTB'], uns={'markers': np.array(['SEPT7'])})
    with pytest.raises(ValueError, match="reference_policy='preserve'"):
        update_gene_symbols(a, species='human')
    out = update_gene_symbols(a, species='human', reference_policy='preserve')
    assert out.var_names[0] == 'SEPTIN7' and out.uns['markers'].tolist() == ['SEPT7']


def test_invalid_inputs():
    with pytest.raises(ValueError, match='reference_policy'):
        update_gene_symbols(_adata(['ACTB']), reference_policy='migrate')
    dup = _adata(['ACTB', 'GAPDH'])
    dup.var_names = ['ACTB', 'ACTB']
    with pytest.raises(ValueError, match='unique'):
        update_gene_symbols(dup, species='human')
    with pytest.raises(TypeError):
        update_gene_symbols(pd.DataFrame(index=['ACTB']))
