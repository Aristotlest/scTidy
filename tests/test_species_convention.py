"""Species convention: 'human'/'mouse' only, recorded once on the object.

Functions taking an object resolve the species as: explicit ``species=`` > the
record in ``uns['sctidy']['species']`` > Ensembl gene-ID prefixes > error.
There is no default species and no guess from symbol case. Table/ID-input
functions require ``species``."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctidy.core._species import (
    check_species,
    ensembl_species,
    kegg_code,
    qc_patterns,
    recorded_species,
    resolve_species,
    samples_species,
    species_info,
)
from sctidy.workflows.samples_workflow import get_species, set_species

MOUSE = ['Actb', 'Gapdh', 'Cd3e', 'Lyz2', 'Ptprc', 'Malat1', 'Rps3', 'Rpl5', 'Hba-a1', 'Hbb-bs',
         'mt-Co1', 'mt-Nd1', 'Cd19', 'Ms4a1', 'Nkg7']
HUMAN = ['ACTB', 'GAPDH', 'CD3E', 'LYZ', 'PTPRC', 'MALAT1', 'RPS3', 'RPL5', 'HBA1', 'HBB',
         'MT-CO1', 'MT-ND1', 'CD19', 'MS4A1', 'NKG7']
UNKNOWN = "the species is unknown. Record it once with set_species"


def adata(genes, seed=0, ids=None):
    rng = np.random.default_rng(seed)
    a = ad.AnnData(rng.poisson(3, (20, len(genes))).astype(float),
                   obs=pd.DataFrame(index=[f'c{i}' for i in range(20)]),
                   var=pd.DataFrame(index=genes))
    if ids is not None:
        a.var['gene_ids'] = ids
    return a


def ensg(n):
    return [f'ENSG{i:011d}' for i in range(n)]


def ensmusg(n):
    return [f'ENSMUSG{i:011d}' for i in range(n)]


def test_values_suggestions_and_mapping():
    assert check_species('human') == 'human' and check_species('mouse') == 'mouse'
    for bad, hint in [('hsa', 'human'), ('mmu', 'mouse'), ('mm', 'mouse'), ('Homo sapiens', 'human'),
                      ('mm10', 'mouse')]:
        with pytest.raises(ValueError, match=f"got {bad!r}; use species={hint!r}"):
            check_species(bad)
    with pytest.raises(ValueError, match="must be 'human' or 'mouse'; got 'rat'$"):
        check_species('rat')
    with pytest.raises(ValueError, match="got None"):
        check_species(None)
    assert species_info('mouse')['kegg'] == 'mmu' and species_info('mouse')['taxon_id'] == 10090
    assert (kegg_code('human'), species_info('human')['taxon_id']) == ('hsa', 9606)
    assert qc_patterns('human') == ('^MT-', '^HB[^P]', '^RP[SL]')
    assert qc_patterns('mouse') == ('^mt-', '^Hb[^p]', '^Rp[sl]')


def test_ensembl_inference_and_conflicts():
    assert ensembl_species(adata(HUMAN)) is None
    assert ensembl_species(adata(HUMAN, ids=ensg(15))) == 'human'
    assert ensembl_species(adata(MOUSE, ids=ensmusg(15))) == 'mouse'
    assert ensembl_species([f'{x}.3' for x in ensmusg(3)]) == 'mouse'
    with pytest.raises(ValueError, match=r'both human \(ENSG\) and mouse \(ENSMUSG\)'):
        ensembl_species(ensg(2) + ensmusg(2), caller='x')
    a = adata(MOUSE, ids=ensmusg(15))
    assert resolve_species(None, a, caller='x') == 'mouse'
    with pytest.raises(ValueError, match=r"x: species='human', but the Ensembl gene IDs are mouse"):
        resolve_species('human', a, caller='x')
    # a combined reference: only an explicit species resolves it
    both = adata(HUMAN, ids=ensg(8) + ensmusg(7))
    assert resolve_species('mouse', both, caller='x') == 'mouse'
    with pytest.raises(ValueError, match='both human'):
        resolve_species(None, both, caller='x')
    # no symbol-case guess and no silent human default
    with pytest.raises(ValueError, match=f"x: {UNKNOWN}.*or pass species="):
        resolve_species(None, adata(MOUSE), caller='x')
    with pytest.raises(ValueError, match=r"Ensembl gene IDs\)\.$"):
        resolve_species(None, adata(MOUSE), caller='x', accepts_species=False)
    assert resolve_species(None, adata(MOUSE), caller='x', required=False) is None


def test_set_and_get_species_record():
    a = adata(MOUSE)
    assert get_species(a) is None
    out = set_species(a, 'mouse')
    assert recorded_species(a) is None and get_species(out) == 'mouse'
    assert out.uns['sctidy']['species'] == 'mouse'
    assert resolve_species(None, out, caller='x') == 'mouse'
    with pytest.raises(ValueError, match=r"species='human', but the object is recorded as 'mouse'.*set_species"):
        resolve_species('human', out, caller='x')
    # an explicit correction overrides the record; Ensembl IDs of the other species raise
    assert get_species(set_species(out, 'human')) == 'human'
    with pytest.raises(ValueError, match="set_species: species='human', but the Ensembl gene IDs are mouse"):
        set_species(adata(MOUSE, ids=ensmusg(15)), 'human')
    assert set_species(a, 'mouse', inplace=True) is a and get_species(a) == 'mouse'
    assert get_species(out[:5].copy()) == 'mouse'          # subsetting keeps the record


def test_species_record_round_trips_h5ad(tmp_path):
    out = set_species(adata(MOUSE), 'mouse')
    path = tmp_path / 'x.h5ad'
    out.write_h5ad(path)
    assert get_species(ad.read_h5ad(path)) == 'mouse'


def test_object_and_dict_methods():
    from sctidy.core.tidy_dict import sctidy_dict
    from sctidy.core.tidy_object import sctidy_object
    obj = sctidy_object(adata(MOUSE)).set_species('mouse')
    assert isinstance(obj, sctidy_object) and obj.get_species() == 'mouse'
    samples = sctidy_dict({'a': adata(MOUSE), 'b': adata(MOUSE, seed=1)}).set_species('mouse')
    assert samples.get_species() == 'mouse'
    assert get_species({'a': set_species(adata(MOUSE), 'mouse'), 'b': adata(MOUSE)}) is None
    with pytest.raises(ValueError, match='different species'):
        get_species({'a': set_species(adata(MOUSE), 'mouse'), 'b': set_species(adata(HUMAN), 'human')})


def test_samples_species_agreement():
    m1, m2 = set_species(adata(MOUSE), 'mouse'), set_species(adata(MOUSE, seed=1), 'mouse')
    assert samples_species({'a': m1, 'b': m2}, caller='merge') == 'mouse'
    assert samples_species({'a': adata(MOUSE), 'b': adata(MOUSE)}, caller='merge') is None
    with pytest.raises(ValueError, match='merge: the samples have different species'):
        samples_species({'a': m1, 'b': set_species(adata(HUMAN), 'human')}, caller='merge')
    with pytest.raises(ValueError, match=r"samples \['b'\] have no recorded species"):
        samples_species({'a': m1, 'b': adata(MOUSE)}, caller='merge')


def test_qc_metrics_follow_the_species():
    from sctidy.qc.metrics import add_qc_metrics
    mouse = adata(MOUSE)
    with pytest.raises(ValueError, match=f'add_qc_metrics: {UNKNOWN}'):
        add_qc_metrics(mouse, source='X')
    recorded = add_qc_metrics(set_species(mouse, 'mouse'), source='X')
    explicit = add_qc_metrics(mouse, source='X', species='mouse')
    assert (recorded.obs['pct_mt'] > 0).all()
    pd.testing.assert_frame_equal(recorded.obs, explicit.obs)
    human = add_qc_metrics(adata(HUMAN, ids=ensg(15)), source='X')     # from the Ensembl IDs
    assert (human.obs['pct_mt'] > 0).all()
    with pytest.raises(ValueError, match="use species='human'"):
        add_qc_metrics(adata(HUMAN), source='X', species='hsa')


def test_qc_metrics_on_ensembl_ids_use_gene_symbols():
    from sctidy.qc.metrics import add_qc_metrics
    symbols = adata(HUMAN)
    ids = symbols.copy()
    ids.var['gene_name'] = ids.var_names.to_numpy()
    ids.var_names = ensg(ids.n_vars)
    with pytest.warns(UserWarning, match=r"gene symbols in var\['gene_name'\]"):
        out = add_qc_metrics(ids, source='X')
    expected = add_qc_metrics(symbols, source='X', species='human')
    np.testing.assert_array_equal(out.obs[['pct_mt', 'pct_hb', 'pct_rb']].to_numpy(),
                                  expected.obs[['pct_mt', 'pct_hb', 'pct_rb']].to_numpy())
    del ids.var['gene_name']
    with pytest.warns(UserWarning, match='mitochondrial percentage is 0'):
        zero = add_qc_metrics(ids, source='X')
    assert (zero.obs['pct_mt'] == 0).all()


def test_split_by_ident_species():
    import itertools
    from sctidy.qc.sample_split import split_by_ident
    a = adata(MOUSE)
    a.obs_names = [f'x_{"".join(b)}-1' for b in itertools.islice(itertools.product('ACGT', repeat=4), 20)]
    a.obs['sample_id'] = ['s1'] * 10 + ['s2'] * 10
    a.obs['orig_ident'] = a.obs['sample_id']
    a.obs['nCount_RNA'] = a.X.sum(1)
    a.obs['nFeature_RNA'] = (a.X > 0).sum(1)
    with pytest.raises(ValueError, match=f'split_by_ident: {UNKNOWN}'):
        split_by_ident(a, source='X')
    out = split_by_ident(set_species(a, 'mouse'), source='X')
    assert (out['s1'].obs['pct_mt'] > 0).all()
    explicit = split_by_ident(a, source='X', species='mouse')    # the samples carry the species
    assert {get_species(v) for v in explicit.values()} == {'mouse'}
    with pytest.raises(ValueError, match="use species='mouse'"):
        split_by_ident(a, source='X', species='mm')


def test_cell_cycle_species_lists():
    from sctidy.pp._cell_cycle_mouse_data import CC_GENES_2019_MOUSE_SOURCE
    from sctidy.pp.cell_cycle import CC_GENES_2019, CC_GENES_2019_MOUSE, score_cell_cycle
    assert (len(CC_GENES_2019_MOUSE['s_genes']), len(CC_GENES_2019_MOUSE['g2m_genes'])) == (43, 54)
    assert tuple(CC_GENES_2019_MOUSE['s_genes'][:2]) == ('Mcm5', 'Pcna')
    assert len(CC_GENES_2019_MOUSE_SOURCE['sha256']) == 64
    s_h, g_h = list(CC_GENES_2019['s_genes'][:12]), list(CC_GENES_2019['g2m_genes'][:12])
    s_m, g_m = list(CC_GENES_2019_MOUSE['s_genes'][:12]), list(CC_GENES_2019_MOUSE['g2m_genes'][:12])
    human = adata(s_h + g_h + HUMAN)
    with pytest.raises(ValueError, match=f'score_cell_cycle: {UNKNOWN}'):
        score_cell_cycle(human, source='X', n_bins=4, n_ctrl=3)
    out = score_cell_cycle(set_species(human, 'human'), source='X', n_bins=4, n_ctrl=3)
    assert {'S_Score', 'G2M_Score', 'Phase'} <= set(out.obs)
    # the mouse default is the ortholog list: same scores as passing it explicitly
    mouse = set_species(adata(s_m + g_m + MOUSE), 'mouse')
    default = score_cell_cycle(mouse, source='X', n_bins=4, n_ctrl=3)
    explicit = score_cell_cycle(adata(s_m + g_m + MOUSE), source='X', n_bins=4, n_ctrl=3,
                                s_genes=CC_GENES_2019_MOUSE['s_genes'],
                                g2m_genes=CC_GENES_2019_MOUSE['g2m_genes'])
    pd.testing.assert_frame_equal(default.obs, explicit.obs)


def test_table_functions_require_species(tmp_path):
    from sctidy.core.gene_annotation_db import convert_gene_ids, map_gene_ids
    from sctidy.core.gene_positions import sex_genes
    from sctidy.stats.overrepresentation import (add_enrichment_gene_symbols,
                                                 run_overrepresentation_analysis)
    missing = tmp_path / 'absent.sqlite'
    with pytest.raises(TypeError, match='species'):
        convert_gene_ids(MOUSE, db_path=missing)
    with pytest.raises(TypeError, match='species'):
        map_gene_ids(MOUSE, from_type='SYMBOL', to_type='ENTREZID', db_path=missing)
    with pytest.raises(TypeError, match='species'):
        sex_genes()
    # Table consumers default to species=None and read table.attrs['species'] (2026-12-17);
    # a table without the tag still needs species=.
    with pytest.raises(ValueError, match='species is unknown'):
        add_enrichment_gene_symbols(pd.DataFrame({'genes': ['1/2']}))
    markers = pd.DataFrame({'cluster': '0', 'gene_id': MOUSE, 'adjusted_p_value': 1e-5,
                            'avg_log2_fc': 2.0})
    with pytest.raises(ValueError, match='species is unknown'):
        run_overrepresentation_analysis(markers)
    with pytest.raises(ValueError, match="use species='mouse'"):
        convert_gene_ids(MOUSE, db_path=missing, species='mmu')
    with pytest.raises(ValueError, match="species='human', but the Ensembl gene IDs are mouse"):
        convert_gene_ids(ensmusg(3), db_path=missing, species='human')
    with pytest.raises(ValueError, match="use target_species='mouse'"):
        convert_gene_ids(HUMAN, db_path=missing, species='human', target_species='mmu')


def test_object_gene_id_conversion_resolves_species(tmp_path):
    from sctidy.core.gene_annotation_db import convert_gene_ids_to_symbol
    missing = tmp_path / 'absent.sqlite'
    with pytest.raises(ValueError, match=f'convert_gene_ids_to_symbol: {UNKNOWN}'):
        convert_gene_ids_to_symbol(adata(MOUSE), db_path=missing)
    with pytest.raises(FileNotFoundError):     # resolved from the record, then the database opens
        convert_gene_ids_to_symbol(set_species(adata(MOUSE), 'mouse'), db_path=missing)
    with pytest.raises(FileNotFoundError):     # a table resolves from its Ensembl IDs
        convert_gene_ids_to_symbol(pd.DataFrame(index=ensmusg(3)), db_path=missing)


def test_regulon_annotation_requires_species():
    from sctidy.regulon import annotation as ra
    with pytest.raises(TypeError, match='species'):
        ra.annotate_pyscenic_regulons_go_kegg({'Tf(+)': MOUSE}, enrichment_type='GO_BP')
    with pytest.raises(ValueError, match="use species='mouse'"):
        ra.annotate_pyscenic_regulons_go_kegg({'Tf(+)': MOUSE}, species='mmu')


def test_cell_communication_species():
    from sctidy.communication.cellchat import infer_cellchat_communication
    from sctidy.communication.cellphonedb import run_cellphonedb_statistical
    mouse = adata(MOUSE)
    mouse.obs['group'] = ['a', 'b'] * 10
    with pytest.raises(ValueError, match=f'infer_cellchat_communication: {UNKNOWN}'):
        infer_cellchat_communication(mouse, source='X', groupby='group', resource=None)
    with pytest.raises(Exception) as info:
        infer_cellchat_communication(set_species(mouse, 'mouse'), source='X', groupby='group',
                                     resource=None)
    assert 'species' not in str(info.value)
    with pytest.raises(ValueError, match="species='human' only"):
        run_cellphonedb_statistical(set_species(mouse, 'mouse'), source='X', groupby='group',
                                    counts_data='gene_name', database_zip='absent.zip')
    with pytest.raises(ValueError, match="use species='human'"):
        infer_cellchat_communication(mouse, source='X', groupby='group', species='hsa', resource=None)


def test_integration_arguments():
    from sctidy.workflows.samples_workflow import rerun_subclustering, run_samples_integration
    samples = {'a': set_species(adata(MOUSE), 'mouse'), 'b': set_species(adata(MOUSE, 1), 'mouse')}
    with pytest.raises(TypeError, match='mitochondrial_pattern was removed.*set_species'):
        run_samples_integration(samples, mitochondrial_pattern='^mt-')
    with pytest.raises(TypeError, match='exclude_sex_genes must be True or False'):
        run_samples_integration(samples, exclude_sex_genes='mouse')
    with pytest.raises(TypeError, match='mitochondrial_pattern'):
        rerun_subclustering(samples['a'], groupby='g', groups=['x'], mitochondrial_pattern='^mt-')


def test_methods_text_states_species():
    from sctidy.core.history import methods_text
    assert 'those of mouse' in methods_text(set_species(adata(MOUSE), 'mouse'))
    assert 'Species-dependent' not in methods_text(adata(MOUSE))
