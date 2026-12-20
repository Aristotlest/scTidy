"""Synthetic success paths for defaults that span multiple public modules."""
import numpy as np
import pandas as pd
import pytest

from tests.core.test_source_auto_resolution import _loaded, _normalized


def _records(a, *, counts=None, log=None, group=None, species=None):
    """Add source and identity records to a fresh synthetic fixture."""
    root = a.uns.setdefault('sctidy', {})
    for source, kind in ((counts, 'counts'), (log, 'log1p_normalized')):
        if source is not None:
            root.setdefault('sources', {})[source] = {'kind': kind}
    if group:
        root.setdefault('defaults', {})['idents'] = group
    if species:
        root['species'] = species
    return a


def test_marker_identity_and_expression():
    from sctidy.annotation.markers import (find_all_cluster_markers, find_all_markers,
                                           find_conserved_markers, summarize_marker_consistency)
    from sctidy.annotation.manual_labels import annotate_cells_manual
    a = _records(_normalized(), group='cl')
    explicit = dict(source='layer:lognorm', groupby='cl')
    markers = find_all_markers(a)
    pd.testing.assert_frame_equal(markers, find_all_markers(a, **explicit))
    conserved = dict(group='a', grouping_column='donor')
    pd.testing.assert_frame_equal(find_conserved_markers(a, **conserved),
                                  find_conserved_markers(a, **conserved, **explicit))
    summary = dict(markers=markers.head(4), sample_column='donor')
    pd.testing.assert_frame_equal(summarize_marker_consistency(a, **summary)['summary'],
                                  summarize_marker_consistency(a, **summary, **explicit)['summary'])
    pd.testing.assert_frame_equal(find_all_cluster_markers(a)['top_markers'],
                                  find_all_cluster_markers(a, **explicit)['top_markers'])
    labeled = annotate_cells_manual(a, mapping={'a': 'T'}, column='label')
    assert (labeled.obs.label == 'T').equals(a.obs.cl == 'a')


def test_celltypist_and_singler_resolve_both_inputs():
    from tests.annotation import test_celltypist_vendor as ct, test_singler_contract as sr
    ref = _records(ct._adata(), log='layer:lognorm')
    query = _records(ct._adata(1), log='layer:lognorm')
    model = ct.train_celltypist(ref, label_column='cell_type')
    pred = ct.run_celltypist(query, model, return_type='predictions')
    np.testing.assert_array_equal(pred['labels'], query.obs.cell_type)
    query, ref, _ = sr._pair()
    for a in (query, ref):
        _records(a, log='layer:logcounts')
    out = sr.run_singler(query, ref, label_column='cell_type')
    pd.testing.assert_frame_equal(out.obs, sr._run(query, ref).obs)


def test_reference_mapping_scale_and_seurat_integration():
    from tests.annotation import test_reference_mapping_validation as mapping
    from tests.integration import test_seurat_integration_contract as seurat
    a = _records(mapping.data(), log='X')
    result = mapping.run(a, source=None, expression_scale=None)
    pd.testing.assert_frame_equal(result['per_class'], mapping.run(a)['per_class'])
    a = _records(seurat._adata(), log='layer:lognorm')
    merged = seurat.run_seurat_integration(a, batch_column='batch', **seurat.SMALL)
    np.testing.assert_allclose(merged.obsm['X_integrated_cca'], seurat._run(a).obsm['X_integrated_cca'])


def test_preprocessing_selects_the_right_kind():
    from tests.pp import test_sc_cell_cycle as cc, test_sc_sctransform_contract as sct
    a = _records(cc._toy(), log='layer:data')
    genes = dict(s_genes=cc.CC_GENES_2019['s_genes'][:12],
                 g2m_genes=cc.CC_GENES_2019['g2m_genes'][:12], n_ctrl=10)
    pd.testing.assert_frame_equal(cc.score_cell_cycle(a, **genes).obs,
                                  cc.score_cell_cycle(a, source='layer:data', **genes).obs)
    a = _records(sct.fixture(), counts='layer:counts')
    out = sct.run_sctransform(a, **sct.FAST)
    ref = sct.run_sctransform(a, source='layer:counts', **sct.FAST)
    np.testing.assert_allclose(out.obsm['sct_scale_data'], ref.obsm['sct_scale_data'])


def test_feature_plot_uses_lognorm():
    import matplotlib.pyplot as plt
    from sctidy.plotting.visualization import plot_feature
    a = _normalized()
    fig, axes = plt.subplots(1, 2)
    try:
        plot_feature(a, feature='G0', ax=axes[0])
        plot_feature(a, feature='G0', source='layer:lognorm', ax=axes[1])
        np.testing.assert_array_equal(*(ax.collections[0].get_array() for ax in axes))
    finally:
        plt.close(fig)


def test_scrublet_and_summary():
    from tests.qc.test_sc_doublets import synthetic, run_scrublet
    from sctidy.annotation.manual_labels import summarize_celltype_qc
    from sctidy.qc.sample_split import split_by_ident
    a = _records(synthetic(), group='celltype')
    b = run_scrublet(a, library_column='library', n_prin_comps=10)
    assert b.obs.scrublet_score.notna().all()
    assert summarize_celltype_qc(b, sample_column='sample').n_cells.sum() == a.n_obs
    from sctidy.qc.metrics import add_qc_metrics
    data = add_qc_metrics(_loaded())
    data.obs_names = [f'AAAA-{i + 1}' for i in range(data.n_obs)]
    data.obs['orig_ident'] = data.obs['donor']
    data.obs['nCount_RNA'] = np.asarray(data.X.sum(axis=1)).ravel()
    data.obs['nFeature_RNA'] = data.X.getnnz(axis=1)
    parts = split_by_ident(data, identity_column='donor')
    assert set(parts) == {'d1', 'd2'}
    assert sum(part.X.sum() for part in parts.values()) == data.X.sum()


def test_ambient_counts_and_capture():
    from tests.qc.test_ambient_rna_auto import synthetic, fit
    from sctidy.qc.ambient_rna import estimate_ambient_contamination, correct_ambient_counts
    _, a, profile = synthetic()
    _records(a, counts='X')
    mask = pd.DataFrame({'negative': a.obs.cluster != '0'})
    manual = dict(negative_gene_sets={'negative': ['m0']}, cell_mask=mask,
                  profile=profile, capture_column='capture')
    pd.testing.assert_frame_equal(estimate_ambient_contamination(a, **manual)['estimates'],
                                  estimate_ambient_contamination(a, source='X', **manual)['estimates'])
    estimate = fit(a, profile, source=None)
    np.testing.assert_allclose(estimate['estimates'].rho, [.05], atol=.035)
    out = correct_ambient_counts(a, profile=profile, contamination=estimate,
                                 capture_column='capture', cluster_column='cluster')
    assert 0 < out['corrected_counts'].sum() < a.X.sum()


def test_monocle2_input_records():
    from tests.trajectory.test_monocle2_trajectory import _anndata_counts, M2_OPTIONS
    from sctidy.trajectory.monocle2_trajectory import run_monocle2_trajectory
    from sctidy.trajectory.inputs import build_trajectory_input, prepare_trajectory_input
    a = _records(_anndata_counts(), counts='layer:counts', group='celltype')
    kw = dict(min_cells_expressed=3, min_mean_counts=.1)
    prepared = prepare_trajectory_input(a, **kw)
    result = run_monocle2_trajectory(a, **kw, **M2_OPTIONS)
    assert result['trajectory_input']['n_genes'] == prepared.n_vars
    assert result['trajectory_input']['source'] == 'layer:counts'
    auto = build_trajectory_input(a, **kw)
    ref = build_trajectory_input(a, source='layer:counts', groupby='celltype', **kw)
    pd.testing.assert_frame_equal(auto.obs, ref.obs)
    np.testing.assert_array_equal(auto.layers['counts'].toarray(), ref.layers['counts'].toarray())


def test_monocle3_counts_and_identity():
    from tests.trajectory import test_monocle3_trajectory_run as m3, test_monocle3_statistics as stats
    from sctidy.trajectory.monocle3_preprocessing import preprocess_monocle3_cds
    a = _records(m3.fixture(), counts='layer:counts', group='type')
    reduced = preprocess_monocle3_cds(a, n_dims=5)
    assert reduced.obsm['X_monocle3_pca'].shape == (a.n_obs, 5)
    result = m3.run(a, source=None, cell_type_column=None)
    assert result.uns['monocle3_trajectory']['parameters']['root_source'] == 'most_frequent_cell_type'
    a = _records(stats.fixture(), counts='layer:counts')
    graph = stats.run_monocle3_graph_test(a, reduction='line', k=5)
    assert graph.index.equals(a.var_names) and (graph.status == 'OK').any()
    genes = pd.Series(np.repeat(['m1', 'm2'], 12), index=a.var_names)
    cells = pd.Series(np.repeat(['c1', 'c2'], 40), index=a.obs_names)
    ag = stats.aggregate_monocle3_gene_expression
    np.testing.assert_allclose(ag(a, genes, cells)['expression'],
                               ag(a, genes, cells, source='layer:counts')['expression'])


def test_paga_and_slingshot_identity():
    from tests.trajectory import test_sc_trajectory as paga, test_slingshot_vendor as sling
    a = _records(paga.graph_data(), group='group')
    result = paga.run_paga(a, neighbors_key='neighbors')
    assert result.uns['trajectory_paga']['category_order'] == ['a', 'b', 'c']
    a = _records(sling._adata('linear'), group='cluster')
    auto = sling.run_slingshot(a, reduction='umap')
    ref = sling.run_slingshot(a, groupby='cluster', reduction='umap')
    np.testing.assert_allclose(auto.obsm['slingshot_pseudotime'], ref.obsm['slingshot_pseudotime'])


def test_regulon_and_subclustering():
    from tests.regulon.test_pyscenic_monocle2_facet_column import heatmap_inputs, prepare_pyscenic_auc
    from tests.clustering.test_task7_subcluster import fixture, rerun
    auc, _, data = heatmap_inputs()
    _records(data, group='group')
    kw = dict(facet_column='batch', row_cluster_k=2)
    pd.testing.assert_frame_equal(prepare_pyscenic_auc(auc.T, data, **kw),
                                  prepare_pyscenic_auc(auc.T, data, cell_type_column='group', **kw))
    obj = rerun(fixture(), groupby=None)
    assert obj.uns['sctidy']['subcluster']['groupby'] == 'main'


def test_maturity_uses_query_and_reference_counts():
    from tests.stats.test_maturity import _make, estimate_maturity, REF_ARGS
    query, ref, _, _ = _make()
    for a in (query, ref):
        _records(a, counts='X')
    kw = {k: v for k, v in REF_ARGS.items() if k not in ('source', 'reference_source')}
    est = estimate_maturity(query, reference=ref, **kw)['estimates']
    truth = est['sample'].map({'s0': 60, 's1': 90, 's2': 120})
    assert (est['age'] - truth).abs().max() < 15


def test_sketch_projection_and_sample_object():
    from tests.test_seurat6_batch2 import _adata, _scaled, ssd
    a = _records(_adata(), log='X')
    assert len(ssd.sketch_data(a, n_cells=20, method='Uniform')['cells']) == 20
    assert len(ssd.sketch_data_by_group(a, groupby='donor', n_cells=20)['cells']) == 80
    ref = a[:120].copy()
    out = ssd.run_pls(_scaled(ref), source='X', response='severity', n_comps=3)
    projection = ssd.project_cell_embeddings(a, ref, loadings=out['projection'])
    np.testing.assert_allclose(projection.iloc[:120], out['scores'], atol=1e-9)
    sample = ssd.prepare_sample_object(a, response='severity', variable_features=list(a.var_names[:30]),
                                       groupby_sketch='donor', n_cells_per_group=40, n_cells_landmark=50,
                                       n_comps=4, n_dims=10, knn_range=40, groupby_cor_test=None)
    assert sample['embedding'].shape == (a.n_obs, 4)


def test_identity_for_sample_statistics_and_milo():
    from tests.stats import test_milo_vendor as milo, test_sc_expression_comparison as exp
    from tests.stats.test_leave_one_out import abundance, fixture, run_sample_differential_abundance
    a = _records(exp.fixture(), group='celltype')
    pd.testing.assert_frame_equal(exp.call(a, cell_type_column=None)['statistics'], exp.call(a)['statistics'])
    a, samples = fixture(False)
    _records(a, group='kind')
    auto = run_sample_differential_abundance(a, sample_column='sample', samples=samples,
                                             condition='condition', biological_unit='donor',
                                             reference='A', contrast='B')
    pd.testing.assert_frame_equal(auto, abundance(a, samples))
    a = _records(milo._adata(), group='cell_type')
    hoods = milo.build_milo_nhoods(a, neighbors_key='neighbors', prop=0.15, random_seed=3)
    pd.testing.assert_frame_equal(milo.annotate_milo_nhoods(hoods)['fractions'],
                                  milo.annotate_milo_nhoods(hoods, groupby='cell_type')['fractions'])


def test_nichenet_uses_object_records():
    from tests._nichenet_data import synthetic_expression, synthetic_prior
    from sctidy.communication import nichenet as nn
    a = _records(synthetic_expression(), group='celltype', log='X', species='human')
    prior = synthetic_prior()
    kw = dict(condition_column='condition', condition_oi='stim', condition_reference='ctrl')
    result = nn.run_nichenet(a, prior=prior, receiver='Tcell', **kw)
    ref = nn.run_nichenet(a, prior=prior, receiver='Tcell', source='X', groupby='celltype',
                          species='human', **kw)
    pd.testing.assert_frame_equal(result['ligand_activities'], ref['ligand_activities'])
    lr = prior['lr_network']
    pairs = lr[lr['from'].isin(result['ligand_activities']['test_ligand'])
               & lr['to'].isin(result['expressed_receptors'])][['from', 'to']]
    opts = dict(senders_oi=['Bcell', 'Mono'], receivers_oi='Tcell', lr_network_filtered=pairs)
    auto = nn.generate_info_tables(a, **opts, **kw)
    ref = nn.generate_info_tables(a, source='X', groupby='celltype', **opts, **kw)
    pd.testing.assert_frame_equal(auto['sender_receiver_info'], ref['sender_receiver_info'])


def test_cellchat_databases_and_selection_records():
    from sctidy.communication import _cellchat_native as db, cellchat as cc
    from tests.communication.test_sc_cellchat import registered_adata
    x = np.repeat([[10., 1., 9.], [1., 10., 2.]], 20, axis=0)
    a = registered_adata(np.log1p(x), groups=['a'] * 20 + ['b'] * 20, var_names=['L', 'R', 'M'])
    _records(a, log='X', group='group', species='human')
    meta = dict(species='human', package_version='2.2.0', source_commit=db.SOURCE_SHA,
                schema='CellChatDB-2.2.0-native', database_version='CellChatDB v1+v2', provenance='synthetic')
    genes = pd.DataFrame('', columns=db.GENE_COLUMNS, index=['L', 'R', 'M'])
    genes['Symbol'] = genes.index
    pair = pd.DataFrame('', columns=db.INTERACTION_COLUMNS, index=['toy', 'second'])
    for k, v in dict(ligand='L', receptor='R', annotation='toy', pathway_name='toy',
                     version='CellChatDB v1', interaction_name='toy').items():
        pair[k] = v
    pair['interaction_name'] = pair.index
    pair.loc['second', 'ligand'] = 'M'
    tables = {'geneInfo': genes, 'interaction': pair,
              'complex': pd.DataFrame(columns=[f'subunit_{i}' for i in range(1, 6)]),
              'cofactor': pd.DataFrame(columns=[f'cofactor{i}' for i in range(1, 17)])}
    selection = cc.select_cellchat_resource(a, database=dict(metadata=meta, tables=tables))
    assert len(selection['selected_interactions']) == 2
    native = cc.infer_cellchat_native(a, selection=selection, n_boot=2, random_seed=7)
    flat = cc.flatten_cellchat_db(selection['database'])
    direct = cc.infer_cellchat_communication(a, resource=flat, n_boot=2, random_seed=7)
    pd.testing.assert_frame_equal(native['interactions'], direct['interactions'])
    with pytest.raises(ValueError, match='selection source/groupby mismatch'):
        cc.infer_cellchat_native(a, selection=selection, groupby='different', n_boot=2)


def test_batch_workflow_after_mock_seurat_import(monkeypatch):
    from sctidy.io import object_io, r_object_bridge

    def fake_read(*args, **kwargs):
        a = _loaded()
        a.uns['sctidy']['import'] = {}
        a.obs['seurat_clusters'] = a.obs.cl
        return a

    monkeypatch.setattr(r_object_bridge, '_read_r_adata', fake_read)
    monkeypatch.setattr(r_object_bridge, '_seurat_batch_catalog',
                        lambda *a, **k: dict(single=True, names=['obj'], ignored=[]))
    objects = object_io.read_sc_objects(['first.rds', 'second.rds'])
    assert set(objects) == {'first', 'second'}
    for obj in objects.values():
        assert obj.uns['sctidy']['defaults']['workflow'] == 'seurat_default'


def test_species_for_gene_annotation_and_enrichment(tmp_path, monkeypatch):
    from sctidy.core import gene_annotation_db as db
    from sctidy.core.gene_symbol_update import update_gene_symbols
    from sctidy.io.object_io import create_sc_object
    from sctidy.pp.features import annotate_sc_features
    from sctidy.stats.overrepresentation import add_enrichment_gene_symbols
    from tests.core.test_gene_annotation_db import source
    from tests.core.test_update_gene_symbols import _adata
    path = tmp_path / 'human.sqlite'
    db.build_gene_annotation_db(source(tmp_path / 'org.sqlite'), path, species='human',
                                source_version='synthetic')

    def database(species):
        assert species == 'hsa'
        return path

    monkeypatch.setattr(db, '_internal_db_path', database)
    a = create_sc_object(pd.DataFrame([[2, 1]], index=['c'], columns=['ENSG3', 'ENSG1'])).adata
    _records(a, species='human')
    annotated = annotate_sc_features(a)
    assert annotated.var.loc['ENSG3', 'gene_symbol'] == 'A'
    converted = db.convert_gene_ids_to_symbol(a)
    assert converted.var_names[0] == 'A_ENSG3'  # ENSG1 also maps to A
    b = _records(_adata(['SEPT7', 'GAPDH']), species='human')
    assert update_gene_symbols(b).var_names.tolist() == ['SEPTIN7', 'GAPDH']
    enriched = pd.DataFrame({'genes': ['101/102']})
    enriched.attrs['species'] = 'human'
    assert add_enrichment_gene_symbols(enriched).gene_symbols.tolist() == ['A/B']

    from sctidy.stats import _ora_data
    from sctidy.stats.overrepresentation import run_overrepresentation_analysis
    from tests.stats.test_overrepresentation_clusterprofiler import markers
    sets = {'hsa00001': {'101', '102'}, 'hsa00002': {'103', '104', '105'}}
    monkeypatch.setattr(_ora_data, '_kegg_data', lambda code: (sets, {t: t for t in sets}))
    monkeypatch.setattr(_ora_data, '_kegg_categories', lambda: {})
    # Bypass the process cache when consulting this test's private SQLite file.
    monkeypatch.setattr(_ora_data, '_symbol_to_entrez', _ora_data._symbol_to_entrez.__wrapped__)
    frame = markers(['B'])
    frame.attrs['species'] = 'human'
    result = run_overrepresentation_analysis(frame, min_gene_set_size=1, p_value_cutoff=1, q_value_cutoff=1)
    assert result.gene_symbols.tolist() == ['B'] and result.attrs['species'] == 'human'


@pytest.mark.filterwarnings("ignore:you are shuffling a 'Categorical' object:UserWarning")
def test_cellphonedb_defaults_with_synthetic_database(tmp_path):
    import zipfile
    import anndata as ad
    from sctidy.communication.cellphonedb import run_cellphonedb_statistical
    from sctidy.communication._cellphonedb_native import MULTIDATA_TABLE_BOOLEAN_COLS
    flags = {k: [False, False] for k in MULTIDATA_TABLE_BOOLEAN_COLS}
    flags['secreted'], flags['receptor'] = [True, False], [False, True]
    tables = {
        'gene': pd.DataFrame(dict(protein_id=[1, 2], gene_name=['L', 'R'], hgnc_symbol=['L', 'R'],
                                  ensembl=['ENSG1', 'ENSG2'])),
        'protein': pd.DataFrame(dict(id_protein=[1, 2], protein_multidata_id=[1, 2],
                                     protein_name=['Ligand', 'Receptor'])),
        'multidata': pd.DataFrame(dict(id_multidata=[1, 2], name=['L', 'R'], **flags)),
        'interaction': pd.DataFrame(dict(id_interaction=[1], multidata_1_id=[1], multidata_2_id=[2],
                                         id_cp_interaction=['toy'], annotation_strategy=['synthetic'])),
        'complex': pd.DataFrame(columns=['complex_multidata_id']),
        'complex_composition': pd.DataFrame(columns=['id_complex_composition', 'complex_multidata_id',
                                                     'protein_multidata_id', 'total_protein']),
    }
    path = tmp_path / 'synthetic.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        for name, table in tables.items():
            archive.writestr(name + '_table.csv', table.to_csv(index=False))
    a = ad.AnnData(np.log1p(np.repeat([[10., 1.], [1., 10.]], 12, axis=0)),
                   var=pd.DataFrame(index=['L', 'R']))
    a.obs_names = [f'cell{i}' for i in range(a.n_obs)]
    a.obs['group'] = ['sender'] * 12 + ['receiver'] * 12
    _records(a, log='X', group='group', species='human')
    kwargs = dict(counts_data='hgnc_symbol', database_zip=path, n_permutations=60)
    auto = run_cellphonedb_statistical(a, **kwargs)
    ref = run_cellphonedb_statistical(a, source='X', groupby='group', species='human', **kwargs)
    pd.testing.assert_frame_equal(auto['means'], ref['means'])
    assert auto['means']['sender|receiver'].iloc[0] > auto['means']['receiver|sender'].iloc[0]
