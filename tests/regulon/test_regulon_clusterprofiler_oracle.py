"""R oracle for annotate_pyscenic_regulons_go_kegg.

Reference: $SCTIDY_R_SCRIPTS_DIR/annotate_pyscenic_regulons.R with R 4.6.2,
clusterProfiler 4.22.0 (enrichit 0.2.7), org.Mm/Hs.eg.db 3.24.6, GO.db 3.24.0.
Fixtures: ``benchmarks/regulon_ora/exporter.R ... go`` (GO enrichment types only, no
network). No KEGG data are committed: the KEGG cases are compared against live R by
the opt-in online test ``tests/stats/test_kegg_online_oracle.py``; the offline KEGG tests
here use a synthetic pathway table.
"""
from tests import _paths
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from sctidy.regulon.annotation import annotate_pyscenic_regulons_go_kegg as annotate

ROOT = Path(__file__).resolve().parents[2] / 'tests' / 'fixtures'
FIX = ROOT / 'regulon_ora' / 'fixture'
from sctidy.stats._ora_stats import PUBLIC_COLUMNS
R_NAMES = {new: old for old, new in PUBLIC_COLUMNS.items()}  # scTidy -> clusterProfiler
# Summary table: R wrapper columns GeneRatio/BgRatio are scTidy gene_ratio/bg_ratio.
SUMMARY_R_NAMES = {'gene_ratio': 'GeneRatio', 'bg_ratio': 'BgRatio'}
TEXT = ['regulon', 'enrichment_type', 'term_id', 'term_description', 'GeneRatio', 'BgRatio', 'genes']
FULL_TEXT = ['ID', 'Description', 'GeneRatio', 'BgRatio', 'geneID', 'Count', 'SetSize', 'DESize',
             'UniverseSize']
FULL_NUM = ['RichFactor', 'FoldEnrichment', 'oddsRatio', 'zScore', 'p_value', 'adjusted_p_value', 'q_value']


def _read(name):
    # clusterProfiler pvalue/p.adjust/qvalue are scTidy p_value/adjusted_p_value/q_value.
    return pd.read_csv(FIX / name, sep='\t', float_precision='round_trip', keep_default_na=False,
                       na_values=['NA'], dtype=str).rename(columns={'pvalue': 'p_value', 'p.adjust': 'adjusted_p_value', 'qvalue': 'q_value'})


def _regulons(name):
    out = {}
    d = _read(name)
    for regulon, gene in zip(d['regulon'], d['gene']):
        out.setdefault(regulon, []).append(gene)
    return out


@pytest.fixture
def synthetic_kegg(monkeypatch):
    """Synthetic mmu pathway table over the mouse regulons' Entrez IDs (no KEGG data)."""
    from sctidy.stats import _ora_data
    from sctidy.regulon.annotation import _cp_key_maps
    to_entrez = _cp_key_maps('mmu', 'SYMBOL')[0]
    entrez = {r: [e for g in genes for e in to_entrez.get(g, ())]
              for r, genes in _regulons('mouse_regulons.tsv').items()}
    filler = [str(900000000 + i) for i in range(2000)]
    sets = {'mmu90001': set(entrez['Cycle_TF'][:10]) | set(filler[:20]),
            'mmu90002': set(entrez['Ribo_TF'][:3]) | set(filler[20:417]),    # p ~ 0.5
            'mmu90003': set(entrez['Ribo_TF'][3:13]) | set(filler[417:437]),
            'mmu90004': set(entrez['Tcell_TF'][:4]) | set(filler[437:537]),
            'mmu90005': set(filler[537:2000])}
    names = {term: f'Synthetic pathway {term[-1]}' for term in sets}
    def data(code, key_type='ncbi-geneid'):
        assert key_type == 'kegg'            # enrichKEGG default keyType
        return sets, names
    monkeypatch.setattr(_ora_data, '_kegg_data', data)
    monkeypatch.setattr(_ora_data, '_kegg_categories', lambda: {'90001': ('Synthetic', 'A')})


def _run(regulons, **kwargs):
    # The committed R fixtures were exported from the older script, whose @result slice ignored
    # the cutoffs; apply_cutoffs=False keeps comparing against them.
    kwargs.setdefault('apply_cutoffs', False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return annotate(regulons, **kwargs)


CASES = {
    'mouse': ('mouse', dict(species='mouse', enrichment_type=['GO_BP', 'GO_MF', 'GO_CC', 'KEGG'])),
    'mouse_loose': ('mouse', dict(species='mouse', regulon_names=['Cycle_TF', 'Mixed_TF', 'Tcell_TF'],
                    enrichment_type=['GO_BP', 'KEGG'], p_value_cutoff=1, q_value_cutoff=1, top_n_terms=5,
                    min_target_genes=10)),
    'human': ('human', dict(species='human', enrichment_type=['GO_BP', 'GO_CC', 'KEGG'], top_n_terms=4)),
    'entrezid': ('entrezid', dict(species='mouse', enrichment_type=['GO_BP', 'GO_MF', 'KEGG'],
                 gene_id_type='ENTREZID', top_n_terms=4)),
    'ensembl': ('ensembl', dict(species='mouse', enrichment_type=['GO_BP', 'GO_MF', 'KEGG'],
                gene_id_type='ENSEMBL', top_n_terms=4)),
    # one unmapped Ensembl ID: enrichGO's hybrid Entrez/native key space
    'ensembl_hybrid': ('ensembl_hybrid', dict(species='mouse', enrichment_type=['GO_BP', 'KEGG'],
                       gene_id_type='ENSEMBL', top_n_terms=4)),
}


def offline(kwargs):
    # Offline fixtures come from the older, unfiltered @result script (see _run).
    return dict(kwargs, apply_cutoffs=False, enrichment_type=[e for e in kwargs['enrichment_type'] if e != 'KEGG'])


def test_fixture_versions():
    assert (FIX / 'versions.txt').read_text().splitlines() == [
        'R 4.6.2', 'clusterProfiler 4.22.0', 'enrichit 0.2.7', 'qvalue 2.46.0',
        'org.Hs.eg.db 3.24.6', 'org.Mm.eg.db 3.24.6', 'GO.db 3.24.0']


@pytest.mark.parametrize('case', list(CASES))
def test_matches_r_annotate_pyscenic_regulons(case):
    source, kwargs = CASES[case]
    compare_to_r(FIX, case, _regulons(f'{source}_regulons.tsv'), offline(kwargs))


def check_categories(ids, python, r, known):
    """KEGG labels equal where R's category table has the map number; R gives NA otherwise."""
    for term, got, ref in zip(ids, python, r):
        if re.sub(r'^\D+', '', term) in known:
            assert got == ref, term
        else:
            assert ref == ('NA', 'NA'), term


def compare_to_r(fixture, case, regulons, kwargs, category_ids=None, *, check_warnings=True,
                 full_results_kwargs=None):
    """Shared R-parity rules (also used by the online KEGG oracle).

    ``category_ids``: map numbers in R's KEGG category table; when given, KEGG labels are
    compared by ``check_categories`` instead of exactly.
    ``full_results_kwargs``: optional second call for matching R's unfiltered ``@result`` slot,
    while the primary call still checks the cutoff-filtered annotation and summary outputs.
    """
    def _read(name):
        return pd.read_csv(fixture / name, sep='\t', float_precision='round_trip',
                           keep_default_na=False, na_values=['NA'],
                           dtype=str).rename(columns={'pvalue': 'p_value', 'p.adjust': 'adjusted_p_value', 'qvalue': 'q_value'})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        got = annotate(regulons, **kwargs)
    if check_warnings:
        ref_warnings = (fixture / f'{case}_warnings.txt').read_text().splitlines()
        assert [str(w.message) for w in caught] == ref_warnings
    # Compare under the R wrapper / clusterProfiler column names.
    annotation, ref = got['regulon_annotation'].rename(columns=SUMMARY_R_NAMES), _read(f'{case}_annotation.tsv')
    assert list(annotation.columns) == list(ref.columns)
    assert len(annotation) == len(ref)
    for col in TEXT:
        assert annotation[col].tolist() == ref[col].tolist(), col
    for col in ('p_value', 'adjusted_p_value'):
        np.testing.assert_allclose(annotation[col].to_numpy(), ref[col].astype(float).to_numpy(),
                                   rtol=1e-10, atol=0)
    summary, ref_summary = got['regulon_summary'], _read(f'{case}_summary.tsv')
    assert list(summary.columns) == list(ref_summary.columns)
    assert summary['n_targets'].tolist() == ref_summary['n_targets'].astype(int).tolist()
    for col in summary.columns.drop(['n_targets']):
        assert [None if v is None else v for v in summary[col]] == \
               [None if v != v else v for v in ref_summary[col]], col
    # full_results: every enrichResult@result row, in R order. The live R wrapper returns
    # @result unfiltered even when its annotation/summary use the default cutoffs.
    full = got['full_results']
    if full_results_kwargs is not None:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            full = annotate(regulons, **full_results_kwargs)['full_results']
    ref_full = _read(f'{case}_full.tsv')
    assert list(full) == kwargs['enrichment_type']
    keys = list(dict.fromkeys(zip(ref_full['enrichment_type'], ref_full['regulon'])))
    assert keys == [(e, r) for e in full for r in full[e]]
    for etype, regulon in keys:
        r = ref_full[(ref_full.enrichment_type == etype) & (ref_full.regulon == regulon)]
        # bind_rows puts KEGG's leading category/subcategory (append_kegg_category) last
        cat = ['category', 'subcategory']
        columns = [c for c in r.columns[2:] if c not in cat]
        table = full[etype][regulon].rename(columns=R_NAMES)
        assert list(table.columns) == (cat if etype == 'KEGG' else []) + columns, (etype, regulon)
        exact_labels = etype == 'KEGG' and category_ids is None
        for col in FULL_TEXT + (['category', 'subcategory'] if exact_labels else []):
            assert table[col].fillna('NA').astype(str).tolist() == r[col].fillna('NA').tolist(), \
                (etype, regulon, col)
        if etype == 'KEGG' and category_ids is not None:
            labels = lambda frame: list(zip(frame['category'].fillna('NA'), frame['subcategory'].fillna('NA')))
            check_categories(table['ID'], labels(table), labels(r), category_ids)
        for col in FULL_NUM:
            np.testing.assert_allclose(table[col].to_numpy(float), r[col].astype(float).to_numpy(),
                                       rtol=1e-10, atol=0, equal_nan=True,
                                       err_msg=f'{etype} {regulon} {col}')


def test_cutoffs_filter_by_default_and_apply_cutoffs_false_is_legacy(synthetic_kegg):
    import inspect
    assert inspect.signature(annotate).parameters['apply_cutoffs'].default is True
    regulons = _regulons('mouse_regulons.tsv')
    legacy = _run(regulons, species='mouse', enrichment_type='KEGG', apply_cutoffs=False)
    ribo = legacy['regulon_annotation'].query("regulon == 'Ribo_TF'")
    assert (ribo['p_value'] < 0.05).any() and (ribo['p_value'] > 0.05).any()
    full = legacy['full_results']['KEGG']['Cycle_TF']
    assert full[['category', 'subcategory']].iloc[0].tolist() == ['Synthetic', 'A']
    table = _run(regulons, species='mouse', enrichment_type='KEGG', apply_cutoffs=True)['regulon_annotation']
    assert len(table) and (table['p_value'] <= 0.05).all() and (table['adjusted_p_value'] <= 0.05).all()
    for regulon, full in legacy['full_results']['KEGG'].items():
        q = full['q_value']
        kept = full.loc[(full.p_value <= .05) & (full['adjusted_p_value'] <= .05) & (q.isna() | (q <= .2))]
        assert table.query('regulon == @regulon')['term_id'].tolist() == kept['term_id'].head(3).tolist()


def test_edge_table_input_alias_and_empty_paths(synthetic_kegg):
    regulons = _regulons('mouse_regulons.tsv')
    edges = pd.DataFrame([(r, r, g) for r, genes in regulons.items() for g in genes + genes[:2]],
                         columns=['regulon', 'tf', 'target'])
    got = _run(edges, species='mouse', regulon_names=['Ribo_TF(+)'], enrichment_type='GO_BP')
    ref = _run(regulons, species='mouse', regulon_names=['Ribo_TF'], enrichment_type='GO_BP')
    pd.testing.assert_frame_equal(got['regulon_annotation'], ref['regulon_annotation'])
    with pytest.warns(UserWarning, match='not found'):
        annotate(regulons, species='mouse', regulon_names=['Ribo_TF', 'nope'], enrichment_type='GO_BP')
    with pytest.raises(ValueError, match='None of the specified'):
        annotate(regulons, species='mouse', regulon_names=['nope'], enrichment_type='GO_BP')
    with pytest.warns(UserWarning, match='min_target_genes'):
        empty = annotate(regulons, species='mouse', min_target_genes=100, enrichment_type='GO_BP')
    assert empty['regulon_annotation'].empty and empty['full_results'] == {}
    none = annotate(regulons, species='mouse', regulon_names=[], enrichment_type='GO_BP')
    assert list(none['regulon_summary'].columns) == ['regulon', 'n_targets']
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        miss = annotate({'x': [f'Fake{i}' for i in range(8)]}, species='mouse', enrichment_type=['GO_BP', 'KEGG'])
    # select() rejects an all-invalid key set: R's tryCatch turns both calls into NULL
    assert [str(w.message) for w in caught][-1] == 'No significant enrichment found for any regulon.'
    assert not any('fail to map' in str(w.message) for w in caught)
    assert miss['regulon_summary'].to_dict('list') == {'regulon': ['x'], 'n_targets': [8]}
    with pytest.raises(ValueError, match='enrichment_type'):
        annotate(regulons, species='mouse', enrichment_type='Reactome')
    with pytest.raises(ValueError, match='gene_id_type'):
        annotate(regulons, species='mouse', gene_id_type='UNIPROT')
