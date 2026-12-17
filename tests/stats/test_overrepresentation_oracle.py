"""R clusterProfiler 4.22.0 (enrichit 0.2.7) GO fixture regression; no network.

Fixtures: ``benchmarks/ora/run_oracle.R ... go`` (R 4.6.2, OrgDb 3.24.6, GO.db 3.24.0,
GOSemSim 2.40.0). No KEGG data are committed: KEGG is compared against live R by the
opt-in online test ``tests/stats/test_kegg_online_oracle.py``.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sctidy.stats.overrepresentation import run_overrepresentation_analysis

FIXTURE = Path(__file__).resolve().parents[2]/'tests'/'fixtures'/'ora'/'fixture'
MARKERS = pd.read_csv(FIXTURE.parent/'markers.tsv',sep='\t').rename(
    columns={'gene':'gene_id','p_val_adj':'adjusted_p_value','avg_log2FC':'avg_log2_fc'})  # R marker table -> scTidy names
UNIVERSE = pd.read_csv(FIXTURE/'hsa_universe.tsv',sep='\t',dtype=str,keep_default_na=False).symbol.tolist()

CASES = [('hsa','go','all'),('hsa','go','significant'),('hsa','go','simplified'),
         ('hsa','go','universe'),('hsa','go','mf')]


def test_fixture_versions():
    lines = (FIXTURE/'versions.txt').read_text().splitlines()
    assert lines == ['R 4.6.2', 'clusterProfiler 4.22.0', 'enrichit 0.2.7', 'GOSemSim 2.40.0',
                     'qvalue 2.46.0', 'org.Hs.eg.db 3.24.6', 'org.Mm.eg.db 3.24.6', 'GO.db 3.24.0']


from sctidy.stats._ora_stats import PUBLIC_COLUMNS
R_NAMES = {new: old for old, new in PUBLIC_COLUMNS.items()}  # scTidy -> clusterProfiler


def compare_to_r(result, expected):
    """Shared R-parity rules (also used by the online KEGG oracle)."""
    assert result.columns.tolist()==expected.columns.tolist()
    # Row order is R's: clusters in input order, p-value order (stable) inside each.
    assert result[['cluster','ID']].values.tolist()==expected[['cluster','ID']].values.tolist()
    for col in ('Count','SetSize','DESize','UniverseSize','GeneRatio','BgRatio','Description','geneID'):
        assert result[col].astype(str).tolist()==expected[col].astype(str).tolist(), col
    for col in ('p_value','adjusted_p_value','q_value','RichFactor','FoldEnrichment','oddsRatio','zScore'):
        np.testing.assert_allclose(result[col].to_numpy(float),expected[col].to_numpy(float),
                                   rtol=1e-10,atol=0,equal_nan=True,err_msg=col)


def run_case(organism,database,mode):
    open_cut = mode in ('all','universe')
    result=run_overrepresentation_analysis(MARKERS.loc[MARKERS.organism==organism],
        species={'hsa':'human','mmu':'mouse'}[organism],pathway_database=database,
        simplify_go=mode=='simplified',ontology='MF' if mode=='mf' else 'BP',
        universe_genes=UNIVERSE if mode=='universe' else None,
        p_value_cutoff=1 if open_cut else .05,q_value_cutoff=1 if open_cut else .05)
    # gene_symbols is a scTidy addition (add_enrichment_gene_symbols), absent from clusterProfiler.
    assert result.columns[result.columns.get_loc('genes') + 1] == 'gene_symbols'
    # scTidy publishes snake_case names; compare under clusterProfiler's own column names.
    return result.drop(columns='gene_symbols').rename(columns=R_NAMES)


@pytest.mark.parametrize('organism,database,mode',CASES)
def test_against_r_fixture(organism,database,mode):
    expected=pd.read_csv(FIXTURE/f'{organism}_{database}_{mode}.tsv.gz',sep='\t',
                         float_precision='round_trip').rename(columns={'pvalue':'p_value','p.adjust':'adjusted_p_value','qvalue':'q_value'})
    compare_to_r(run_case(organism,database,mode),expected)


def test_wang_matches_r_matrix():
    from sctidy.stats._ora_data import _go_data
    from sctidy.stats._ora_go import _semantic_values, _wang
    matrix=pd.read_csv(FIXTURE/'wang.tsv.gz',sep='\t',index_col=0)
    _,_,graph,_=_go_data('hsa','BP')
    values={t:_semantic_values(t,graph) for t in matrix.index}
    actual=np.array([[1. if a==b else _wang(values[a],values[b]) for b in matrix.columns] for a in matrix.index])
    np.testing.assert_allclose(actual,matrix.to_numpy(),rtol=0,atol=0,equal_nan=True)


def test_go_ontology_all_is_three_separate_families():
    frame=MARKERS.loc[MARKERS.organism=='hsa']
    result=run_overrepresentation_analysis(frame,pathway_database='go',ontology='all',simplify_go=False, species='human')
    assert set(result.ontology)=={'BP','CC','MF'}
    for ont in ('BP','CC','MF'):
        separate=run_overrepresentation_analysis(frame,pathway_database='go',ontology=ont,simplify_go=False, species='human')
        pd.testing.assert_frame_equal(result.loc[result.ontology==ont].drop(columns='ontology').reset_index(drop=True),
                                      separate.reset_index(drop=True))
