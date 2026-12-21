import unittest
import anndata as ad
import numpy as np
import pandas as pd
from sctidy.core.tidy_object import sctidy_object

def fixture():
    return ad.AnnData(np.eye(3), obs=pd.DataFrame({'group':pd.Categorical(['b',None,'b'],categories=['a','b','unused'],ordered=True),'label':['x',None,'y']}, index=['c1','c2','c3']), var=pd.DataFrame(index=['g1','g2','g3']))

# Object-function methods forwarding to module functions: method name -> (module, function).
OBJECT_FUNCTION_METHODS={
    'find_conserved_markers':('sctidy.annotation.markers','find_conserved_markers'),
    'score_markers':('sctidy.annotation.markers','score_markers'),
    'summarize_marker_consistency':('sctidy.annotation.markers','summarize_marker_consistency'),
    'evaluate_reference_mapping':('sctidy.annotation.reference_mapping_validation','evaluate_reference_mapping'),
    'infer_cellchat_communication':('sctidy.communication.cellchat','infer_cellchat_communication'),
    'infer_cellchat_native':('sctidy.communication.cellchat','infer_cellchat_native'),
    'run_cellphonedb_statistical':('sctidy.communication.cellphonedb','run_cellphonedb_statistical'),
    'get_expressed_genes':('sctidy.communication.nichenet','get_expressed_genes'),
    'generate_info_tables':('sctidy.communication.nichenet','generate_info_tables'),
    'convert_gene_ids_to_symbol':('sctidy.core.gene_annotation_db','convert_gene_ids_to_symbol'),
    'genes_on_chromosomes':('sctidy.core.gene_positions','genes_on_chromosomes'),
    'update_gene_symbols':('sctidy.core.gene_symbol_update','update_gene_symbols'),
    'get_metadata':('sctidy.core.single_cell','get_metadata'),
    'get_features':('sctidy.core.single_cell','get_features'),
    'get_expression':('sctidy.core.single_cell','get_expression'),
    'fetch_data':('sctidy.core.single_cell','fetch_data'),
    'subset_by_ids':('sctidy.core.single_cell','subset_by_ids'),
    'feature_cv':('sctidy.pp.feature_statistics','feature_cv'),
    'remove_doublets_scdblfinder':('sctidy.qc.doublets','remove_doublets_scdblfinder'),
    'preview_qc_mad':('sctidy.qc.filtering','preview_qc_mad'),
    'filter_qc_mad':('sctidy.qc.filtering','filter_qc_mad'),
    'run_qc_report':('sctidy.qc.filtering','run_qc_report'),
    'spatial_autocorrelation':('sctidy.spatial.analysis','spatial_autocorrelation'),
    'summarize_spatial_neighborhoods':('sctidy.spatial.analysis','summarize_spatial_neighborhoods'),
    'spatial_neighborhood_enrichment':('sctidy.spatial.neighborhood_statistics','spatial_neighborhood_enrichment'),
    'sctransform_glmgampoi':('sctidy.spatial.sct','sctransform_glmgampoi'),
    'sctransform_v2':('sctidy.spatial.sct','sctransform_v2'),
    'sctransform_glmgampoi_offset':('sctidy.spatial.sct','sctransform_glmgampoi_offset'),
    'sctransform_nb_offset':('sctidy.spatial.sct','sctransform_nb_offset'),
    'sctransform_nb':('sctidy.spatial.sct','sctransform_nb'),
    'sctransform_nb_theta_given':('sctidy.spatial.sct','sctransform_nb_theta_given'),
    'find_spatially_variable_features':('sctidy.spatial.variable_features','find_spatially_variable_features'),
    'run_pseudobulk_de':('sctidy.stats.differential_expression','run_pseudobulk_de'),
    'run_milo_da':('sctidy.stats.milo','run_milo_da'),
    'annotate_milo_nhoods':('sctidy.stats.milo','annotate_milo_nhoods'),
    'annotate_milo_nhoods_continuous':('sctidy.stats.milo','annotate_milo_nhoods_continuous'),
    'run_pseudobulk_design_de':('sctidy.stats.pseudobulk_design','run_pseudobulk_design_de'),
    'sketch_data':('sctidy.stats.sample_density','sketch_data'),
    'sketch_data_by_group':('sctidy.stats.sample_density','sketch_data_by_group'),
    'quick_cor_test':('sctidy.stats.sample_density','quick_cor_test'),
    'run_pls':('sctidy.stats.sample_density','run_pls'),
    'find_sm_nn':('sctidy.stats.sample_density','find_sm_nn'),
    'find_mm_nn':('sctidy.stats.sample_density','find_mm_nn'),
    'prepare_sample_object':('sctidy.stats.sample_density','prepare_sample_object'),
    'run_sample_differential_abundance':('sctidy.stats.sample_differential_abundance','run_sample_differential_abundance'),
    'run_trajectory_de':('sctidy.trajectory.differential_expression','run_trajectory_de'),
    'run_monocle2_trajectory':('sctidy.trajectory.monocle2_trajectory','run_monocle2_trajectory'),
    'find_monocle3_gene_modules':('sctidy.trajectory.monocle3_gene_modules','find_monocle3_gene_modules'),
    'aggregate_monocle3_gene_expression':('sctidy.trajectory.monocle3_gene_modules','aggregate_monocle3_gene_expression'),
    'compute_monocle3_graph_weights':('sctidy.trajectory.monocle3_graph_test','compute_monocle3_graph_weights'),
    'run_monocle3_graph_test':('sctidy.trajectory.monocle3_graph_test','run_monocle3_graph_test'),
    'fit_monocle3_models':('sctidy.trajectory.monocle3_models','fit_monocle3_models'),
    'trajectory_sample_statistics':('sctidy.trajectory.sample_statistics','trajectory_sample_statistics'),
    'remove_ambient_rna':('sctidy.workflows.ambient_workflow','remove_ambient_rna'),
    'run_samples_integration':('sctidy.workflows.samples_workflow','run_samples_integration'),
}

class TestSctidyObject(unittest.TestCase):
    def test_copy_categories_and_identity_detachment(self):
        a=fixture(); obj=sctidy_object(a); out=obj.set_idents('group')
        self.assertNotIn('sctidy',a.uns)
        self.assertEqual(out.idents.cat.categories.tolist(),['a','b','unused'])
        self.assertTrue(out.idents.cat.ordered); self.assertTrue(out.idents.isna().iloc[1])
        out.idents.iloc[0]='a'; self.assertEqual(out.meta.group.iloc[0],'b')

    def test_invalid_levels_and_atomic_registry(self):
        a=fixture(); a.uns['sctidy']={'defaults':[]}; obj=sctidy_object(a,validate=False)
        before=a.obs.copy(deep=True)
        with self.assertRaises(ValueError): obj.set_idents('label',inplace=True)
        pd.testing.assert_frame_equal(before,a.obs)
        clean=sctidy_object(fixture())
        with self.assertRaises(ValueError): clean.set_idents('group',levels=['a'],inplace=True)
        with self.assertRaises(TypeError): clean.set_idents('group',ordered=1)

    def test_sources_reductions_and_strict_positions(self):
        a=fixture(); obj=sctidy_object(a).set_default_source('X')
        self.assertEqual(obj.adata.uns['sctidy']['schema_version'],'1.0')
        obj.adata.obsm['X_pca']=np.ones((3,2)); obj.adata.uns['sctidy']['reductions']={'pca':'X_pca'}
        self.assertEqual(obj.get_embedding('pca').shape,(3,3))
        obj.adata.uns['sctidy']['sources']['layer:gone']={'kind':'counts'}
        with self.assertRaisesRegex(ValueError,'physical'): obj.validate(strict=True)

    def test_reduction_entries_and_identity_edges(self):
        a=fixture(); a.obsm['X_umap']=np.ones((3,2)); a.uns['sctidy']={'schema_version':'1.0','sources':{'X':{'kind':'unknown'}},'reductions':{'umap':{'key':'X_umap','source':'unknown','method':'unknown','n_dims':2}},'defaults':{}}
        obj=sctidy_object(a); self.assertEqual(obj.get_embedding('umap').shape,(3,3))
        obj.validate(strict=True)
        with self.assertRaises(TypeError): obj.set_idents('label',levels='xy')
        a.obsm['X_X']=np.ones((3,2)); a.obsm['X']=np.ones((3,2)); a.uns['sctidy']['reductions']={'X':'X_X'}
        self.assertEqual(sctidy_object(a).get_embedding('X').shape,(3,3))

    def test_defaults_kinds_and_identity_validation(self):
        a=fixture(); a.uns['sctidy']={'schema_version':'1.0','sources':{'X':{'kind':'log1p_normalized'}}}
        obj=sctidy_object(a).set_idents('group').set_default_source('X')
        self.assertEqual(obj.adata.uns['sctidy']['sources']['X']['kind'],'log1p_normalized')
        obj.validate(strict=True)
        for label in ('', '   '):
            a.obs['bad']=[label,'x','y']
            with self.assertRaises(ValueError): sctidy_object(a).set_idents('bad')
        a.obs['number']=[1,2,3]
        with self.assertRaises(TypeError): sctidy_object(a).set_idents('number')
        a.obs['number']=pd.Categorical([1,2,1],categories=[2,1,3],ordered=True)
        self.assertEqual(sctidy_object(a).set_idents('number').idents.cat.categories.tolist(),[2,1,3])
        b=obj.adata; b.obsm['X_umap']=np.ones((3,2)); b.obsm['X_X_umap']=np.zeros((3,2))
        b.uns['sctidy']['reductions']={'umap':{'key':'X_umap','source':'unknown','method':'unknown','n_dims':2},'X_umap':'X_X_umap'}
        self.assertEqual(obj.get_embedding('X_umap').iloc[0,1],1)
        for value in (1,[],{}):
            with self.assertRaises(TypeError): obj.get_embedding(value)
        b.uns['sctidy']['reductions']['umap']['n_dims']=3
        with self.assertRaises(ValueError): obj.validate(strict=True)

        b.uns['sctidy']['reductions']['umap']['n_dims']=2
        b.uns['sctidy']['reductions']['umap']['source']='layer:missing'
        with self.assertRaises(ValueError): obj.validate(strict=True)
        b.uns['sctidy']['reductions']['umap']['source']='unknown'
        b.obs['group']=b.obs['group'].astype(object)
        with self.assertRaises(ValueError): obj.validate(strict=True)

    def test_get_embedding_table_and_default(self):
        a=fixture(); a.obsm['X_umap']=np.arange(6.).reshape(3,2)
        a.uns['sctidy']={'schema_version':'1.0','sources':{'X':{'kind':'unknown'}},
                         'reductions':{'umap':{'key':'X_umap','source':'unknown','method':'unknown','n_dims':2}},
                         'defaults':{'reduction':'umap'}}
        obj=sctidy_object(a)
        table=obj.get_embedding()
        self.assertEqual(table.columns.tolist(),['obs_id','X_umap:1','X_umap:2'])
        self.assertEqual(table['obs_id'].tolist(),['c1','c2','c3'])
        self.assertEqual(table.iloc[0,1],0.)
        pd.testing.assert_frame_equal(obj.get_embedding('X_umap'),table)
        with self.assertRaises(TypeError): obj.get_embedding(1)
        with self.assertRaises(ValueError): obj.get_embedding('missing')

    def test_object_function_methods_match_module_functions(self):
        import importlib, inspect, ast
        src=inspect.getsource(sctidy_object)
        cls=next(n for n in ast.parse(src).body if isinstance(n,ast.ClassDef))
        defs={n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)}
        for name,(module,func) in OBJECT_FUNCTION_METHODS.items():
            with self.subTest(method=name):
                node=defs[name]
                target=getattr(importlib.import_module(module),func)
                fparams=list(inspect.signature(target).parameters.values())[1:]
                def render(params):
                    out=[]
                    for p in params:
                        if p.kind==p.VAR_POSITIONAL: out.append('*'+p.name)
                        elif p.kind==p.VAR_KEYWORD: out.append('**'+p.name)
                        else: out.append(p.name)
                    return out
                a=node.args
                mnames=[x.arg for x in (a.posonlyargs+a.args) if x.arg!='self']
                mnames+=[x.arg for x in a.kwonlyargs]
                if a.vararg: mnames.append('*'+a.vararg.arg)
                if a.kwarg: mnames.append('**'+a.kwarg.arg)
                self.assertEqual(mnames,render(fparams))
                msig=inspect.signature(getattr(sctidy_object,name))
                fdef={p.name:p.default for p in fparams if p.default is not inspect._empty}
                for pn,pp in msig.parameters.items():
                    if pn=='self' or pp.default is inspect._empty or pn not in fdef: continue
                    self.assertEqual(repr(pp.default),repr(fdef[pn]),f'{name}.{pn} default')

    def test_object_function_methods_forward_results(self):
        import warnings
        from sctidy.core import single_cell as sc
        obj=sctidy_object(fixture())
        pd.testing.assert_frame_equal(obj.get_metadata(),sc.get_metadata(obj))
        pd.testing.assert_frame_equal(obj.get_metadata(columns=['group']),sc.get_metadata(obj,columns=['group']))
        pd.testing.assert_frame_equal(obj.get_features(),sc.get_features(obj))
        a=fixture(); a.uns['sctidy']={'schema_version':'1.0','sources':{'X':{'kind':'log1p_normalized'}},'defaults':{'source':'X'}}
        src=sctidy_object(a)
        e_m,e_f=src.get_expression(source='X'),sc.get_expression(src,source='X')
        self.assertEqual(list(e_m.obs_ids),list(e_f.obs_ids))
        self.assertEqual(list(e_m.feature_ids),list(e_f.feature_ids))
        self.assertTrue(np.allclose(np.asarray(e_m.matrix),np.asarray(e_f.matrix)))
        pd.testing.assert_frame_equal(obj.fetch_data(obs_columns=['group']),sc.fetch_data(obj,obs_columns=['group']))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            s_m=obj.subset_by_ids(obs_ids=['c1','c3']); s_f=sc.subset_by_ids(obj,obs_ids=['c1','c3'])
        self.assertIsInstance(s_m,sctidy_object)
        self.assertEqual(list(s_m.obs_names),list(s_f.obs_names))
        with self.assertRaises(ValueError): obj.subset_by_ids(obs_ids=['missing'])
        with self.assertRaises(ValueError): obj.get_expression(source='layer:absent')

    def test_qc_mad_and_gene_conversion_methods(self):
        import warnings
        from sctidy.qc import filtering as F
        from sctidy.core.gene_annotation_db import convert_gene_ids_to_symbol as cv
        rng=np.random.default_rng(0); n=60
        obs=pd.DataFrame({'sample_id':['s1']*30+['s2']*30,
                          'n_genes':rng.integers(200,2000,n).astype(float),
                          'total_counts':rng.integers(500,8000,n).astype(float)},
                         index=[f'c{i}' for i in range(n)])
        a=ad.AnnData(rng.random((n,5)),obs=obs,var=pd.DataFrame(index=[f'g{i}' for i in range(5)]))
        obj=sctidy_object(a)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pd.testing.assert_frame_equal(obj.preview_qc_mad(qc_columns=['n_genes','total_counts']),
                                          F.preview_qc_mad(obj,qc_columns=['n_genes','total_counts']))
        g=ad.AnnData(np.eye(2),var=pd.DataFrame(index=['ENSG00000141510','ENSG00000012048']),
                     obs=pd.DataFrame(index=['c1','c2']))
        gobj=sctidy_object(g)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            m=gobj.convert_gene_ids_to_symbol(species='human')
            f=cv(sctidy_object(g.copy()),species='human')
        self.assertEqual(list(m.var_names),list(f.var_names))

    def test_results_deepcopy_and_raw_presence(self):
        a=fixture(); obj=sctidy_object(a); a.uns['sctidy']={'analyses':{'x':{'n':[1]}}}
        value=obj.results('x'); value['n'].append(2); self.assertEqual(a.uns['sctidy']['analyses']['x']['n'],[1])
        with self.assertRaisesRegex(ValueError,'physical'): obj.set_default_source('raw')

    def test_anndata_attributes_are_forwarded(self):
        a=fixture(); obj=sctidy_object(a)
        self.assertEqual((obj.n_obs,obj.n_vars,obj.shape,obj.is_view),(3,3,(3,3),False))
        self.assertIs(obj.obs,a.obs); self.assertIs(obj.var,a.var); self.assertIs(obj.X,a.X)
        self.assertEqual(list(obj.obs_names),['c1','c2','c3'])
        obj.layers['counts']=np.ones((3,3)); self.assertIn('counts',a.layers)
        obj.obs['score']=[1.,2.,3.]; self.assertEqual(a.obs['score'].tolist(),[1.,2.,3.])
        obj.obs_names=['d1','d2','d3']; self.assertEqual(list(a.obs_names),['d1','d2','d3'])
        with self.assertRaises(AttributeError): obj.n_obs=5
