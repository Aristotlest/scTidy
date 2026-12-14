"""Subclustering: find_subclusters (whole object, FindSubCluster) and rerun_subclustering."""
import importlib.util
import pickle
import unittest
from unittest.mock import patch
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sctidy.pp import dimensionality as dim
from sctidy.clustering import graph_clusters as gc
from sctidy.core.tidy_object import sctidy_object


def fixture():
    rng = np.random.default_rng(117)
    a = ad.AnnData(sparse.csr_matrix(rng.poisson(rng.uniform(.2, 8, 50), (96, 50))),
        obs=pd.DataFrame({'main': ['A', 'B', 'A', 'C'] * 24,
                          'batch': ['s1'] * 48 + ['s2'] * 48,
                          'nested': [{'v': []} for _ in range(96)]},
                         index=[f'c{i}' for i in range(96)]),
        var=pd.DataFrame({'nested': [{'v': []} for _ in range(50)]},
                         index=[f'g{i}' for i in range(50)]))
    a.layers['counts'] = a.X.copy()
    a.layers['other'] = a.X.copy() * 2
    r = ad.AnnData(sparse.csr_matrix(np.ones((96, 53))), obs=a.obs.copy(),
        var=pd.DataFrame({'nested': [{'v': []} for _ in range(53)]}, index=[f'r{i}' for i in range(53)]))
    a.raw = r
    a.obsm['X_history'] = rng.normal(size=(96, 4))
    a.varm['history'] = pd.DataFrame({'nested': [{'v': []} for _ in range(50)]}, index=a.var_names)
    a.uns['sctidy'] = {'defaults': {'idents': 'main'}, 'sources': {'layer:counts': {'kind': 'counts'}},
                         'nested': pd.DataFrame({'v': [{'x': []}]})}
    # Hand graph: A cells 0,2,4,6; c6 isolated; all other A cells paired.
    graph = sparse.lil_matrix((96,96), dtype=float)
    for i,j,w in [(0,2,.25),(2,4,.75),(0,1,.9),(8,10,.6)]:
        graph[i,j] = graph[j,i] = w
    a.obsp['given_c'] = graph.tocsr()
    a.obsp['given_d'] = (graph * 2).tocsr()
    a.uns['given'] = {'connectivities_key':'given_c', 'distances_key':'given_d',
                      'params': {'method':'umap','use_rep':'X_history','n_neighbors':5}}
    return a


def api():
    from sctidy.clustering import subcluster as sc_subcluster
    return sc_subcluster


def direct(a, **kw):
    args = dict(groupby='main', groups=['A'], resolutions=(.3,.8), route='scanpy', graph_key='given')
    args.update(kw)
    return api().find_subclusters(a, **args)


def rerun(a, **kw):
    args = dict(groupby='main', groups=['A'], resolutions=(.3,.8),
        counts_source='layer:counts', n_top_genes=25, n_comps=5, n_neighbors=6,
        output_prefix='local', integration_method='none')
    args.update(kw)
    return api().rerun_subclustering(a, **args)


class RouteTests(unittest.TestCase):
    def test_public_routes_exist(self):
        self.assertIsNotNone(importlib.util.find_spec('sctidy.clustering.subcluster'), '7.1 routes missing')

    def test_direct_exact_induced_no_neighbors_no_umap(self):
        from sctidy.core.single_cell import subset_by_ids
        a=fixture(); before=pickle.dumps(a)
        with patch.object(dim,'build_neighbors',side_effect=AssertionError('rebuilt')), \
             patch.object(dim,'run_scanpy_umap',side_effect=AssertionError('new UMAP')):
            b=direct(a)
        ids=np.arange(0,96,2); sel=a.obs_names[ids]
        # whole object returned; graph and embedding untouched
        self.assertEqual(b.obs_names.tolist(),a.obs_names.tolist())
        self.assertEqual((b.obsp['given_c']!=a.obsp['given_c']).nnz,0)
        np.testing.assert_array_equal(b.obsm['X_history'],a.obsm['X_history'])
        for key in ('subcluster_scanpy_leiden_res_0_3','subcluster_scanpy_leiden_res_0_8'):
            col=b.obs[key]
            others=a.obs_names.difference(sel)
            self.assertEqual(col[others].astype(str).tolist(),a.obs.loc[others,'main'].tolist())
            self.assertTrue(col[sel].astype(str).str.startswith('A_').all())
            self.assertEqual(col.cat.categories[-2:].tolist(),['B','C'])  # subclusters replace 'A' in place
        # oracle: the selected labels are find_clusters on the induced subgraph
        with self.assertWarns(UserWarning):
            child=subset_by_ids(a,obs_ids=sel)
        ref=gc.find_clusters(child,route='scanpy',graph_key='given',resolutions=[.3],cluster_prefix='x')
        self.assertEqual(b.obs.loc[sel,'subcluster_scanpy_leiden_res_0_3'].astype(str).tolist(),
                         ['A_'+v for v in ref.obs['x_scanpy_leiden_res_0_3'].astype(str)])
        # The isolated c6 must not acquire a fabricated edge or join connected c0.
        self.assertNotEqual(b.obs.loc['c0','subcluster_scanpy_leiden_res_0_3'],b.obs.loc['c6','subcluster_scanpy_leiden_res_0_3'])
        self.assertEqual(pickle.dumps(a),before)
        record=b.uns['sctidy']['subcluster']
        self.assertEqual((record['mode'],record['route'],record['n_selected'],record['graph_semantics']),
                         ('direct','scanpy',48,'exact_induced_parent_graph'))
        self.assertEqual(b.uns['sctidy']['cluster_columns']['subcluster_scanpy_leiden_res_0_3']['subcluster_of'],
                         {'groupby':'main','groups':['A']})
        self.assertEqual(b.uns['sctidy']['defaults']['idents'],'main')
        self.assert_isolated(a,b,np.arange(96),before)

    def test_direct_seurat_route_is_findsubcluster(self):
        from sctidy.core.single_cell import subset_by_ids
        a=fixture()
        a=dim.build_neighbors(a,route='seurat',reduction='history',dims=4,n_neighbors=10)
        b=direct(a,route='seurat',graph_key=None,cluster_method='louvain',resolutions=[.5])
        sel=a.obs_names[a.obs['main']=='A']
        with self.assertWarns(UserWarning):
            child=subset_by_ids(a,obs_ids=sel)
        ref=gc.find_clusters(child,route='seurat',cluster_method='louvain',resolutions=[.5],cluster_prefix='x')
        col=b.obs['subcluster_seurat_louvain_res_0_5']
        self.assertEqual(col[sel].astype(str).tolist(),['A_'+v for v in ref.obs['x_seurat_louvain_res_0_5'].astype(str)])
        self.assertTrue((col[a.obs['main']!='A'].astype(str)==a.obs.loc[a.obs['main']!='A','main']).all())
        self.assertEqual(b.uns['sctidy']['subcluster']['graph_key'],'snn')
        # workflow defaults: 'sctidy' runs Seurat Leiden (igraph); explicit arguments win
        c=api().find_subclusters(a,groupby='main',groups=['A'],resolutions=[.5])
        self.assertIn('subcluster_seurat_leiden_igraph_res_0_5',c.obs)
        # a subcluster label that already names another group raises
        clash=a.copy(); clash.obs['main']=clash.obs['main'].astype(object); clash.obs.loc['c1','main']='A_0'
        with self.assertRaisesRegex(ValueError,'already name'):
            direct(clash,route='seurat',graph_key=None,cluster_method='louvain',resolutions=[.5])
        with self.assertRaisesRegex(ValueError,"route='seurat' only"):
            direct(a,leiden_method='igraph')

    def assert_isolated(self,a,b,ids,before):
        for layer in a.layers:
            self.assertEqual((b.layers[layer] != a.layers[layer][ids]).nnz,0)
        self.assertEqual((b.X != a.X[ids]).nnz,0)
        self.assertEqual(b.var_names.tolist(),a.var_names.tolist())
        self.assertEqual(b.raw.var_names.tolist(),a.raw.var_names.tolist())
        b.obs['nested'].iloc[0]['v'].append(1)
        b.var['nested'].iloc[0]['v'].append(2)
        b.raw.var['nested'].iloc[0]['v'].append(3)
        b.varm['history'].iat[0,0]['v'].append(4)
        b.uns['sctidy']['nested'].iat[0,0]['x'].append(5)
        self.assertEqual(pickle.dumps(a),before)

    def test_full_graph_validation_even_outside_selection(self):
        for defect in ('negative','nan','asymmetric','missing','same_ref'):
            with self.subTest(defect=defect):
                a=fixture()
                if defect=='missing': del a.obsp['given_d']
                elif defect=='same_ref':a.uns['given']['distances_key']='given_c'
                else:
                    g=a.obsp['given_c'].tolil()
                    g[1,3]={'negative':-1,'nan':np.nan,'asymmetric':.9}[defect]
                    a.obsp['given_c']=g.tocsr()
                before=pickle.dumps(a)
                with self.assertRaises(ValueError):direct(a)
                self.assertEqual(pickle.dumps(a),before)

    def test_tiny_zero_graph_and_bad_groups(self):
        a=fixture()
        for groups in ([],['missing'],['A','A'],'A',[None],[True]):
            with self.subTest(groups=groups), self.assertRaises((TypeError,ValueError)):
                direct(a,groups=groups,resolutions=[.3])
        a.obs['main']=['one']+['rest']*95
        with self.assertRaises(ValueError):direct(a,groups=['one'],resolutions=[.3])
        a=fixture();a.obs.loc[['c0','c2','c4','c8','c10'],'main']='B'
        with self.assertRaises(ValueError):direct(a)

    def test_typed_groups_do_not_conflate_int_and_string(self):
        a=fixture(); a.obs['main']=pd.Series([1,'1',2,'2']*24,index=a.obs_names,dtype=object)
        b=direct(a,groups=[1,2],resolutions=[.4])
        col=b.obs['subcluster_scanpy_leiden_res_0_4'].astype(str)
        picked=[n for n,v in zip(a.obs_names,a.obs['main']) if not isinstance(v,str)]
        self.assertEqual(picked,[f'c{i}' for i in range(0,96,2)])
        self.assertTrue(col[picked].str.startswith('1+2_').all())
        self.assertEqual(sorted(set(col.drop(picked))),['1','2'])

    def test_collisions_overwrite_inplace_and_malformed_registry(self):
        a=fixture(); key='subcluster_scanpy_leiden_res_0_3'; a.obs[key]='old'; before=pickle.dumps(a)
        with self.assertRaisesRegex(ValueError,'already exist'):direct(a)
        self.assertEqual(pickle.dumps(a),before)
        b=direct(a,overwrite=True)
        self.assertTrue(b.obs[key].astype(str).str.startswith('A_').any())
        self.assertEqual(pickle.dumps(a),before)
        a=fixture(); same=direct(a,inplace=True)
        self.assertIs(same,a); self.assertIn(key,a.obs)
        a=fixture();a.uns['sctidy']['defaults']=[]
        with self.assertRaises(ValueError):direct(a)

    def test_rerun_real_normalization_pca_graph_and_counts_preserved(self):
        a=fixture(); before=pickle.dumps(a);b=rerun(a,random_seed=19,scale=True,allow_dense=True)
        ids=np.arange(0,96,2)
        counts=a.layers['counts'][ids].toarray().astype(float)
        expected=np.log1p(counts/counts.sum(axis=1,keepdims=True)*10000)
        np.testing.assert_allclose(b.layers['local_lognorm'].toarray(),expected)
        self.assertEqual(b.obsm['X_local_pca'].shape,(48,5))
        self.assertEqual(b.obsm['X_local_umap'].shape,(48,2))
        selected=b.var['local_highly_variable'].to_numpy()
        loadings=b.varm['local_pca']
        self.assertTrue((loadings[~selected]==0).all())
        z=b.layers['local_scaled']
        np.testing.assert_allclose(b.obsm['X_local_pca'],
            (z-z.mean(axis=0)) @ loadings, atol=1e-5)
        self.assertEqual(b.uns['local_pca']['params']['source'],'layer:local_scaled')
        self.assertEqual(b.var['local_highly_variable'].sum(),25)
        self.assertGreater(b.obsp['local_neighbors_connectivities'].nnz,0)
        for op in ('run_pca','build_neighbors','cluster_leiden','run_umap'):
            self.assertEqual(b.uns['sctidy']['dimensionality'][op]['random_state'],19)
        self.assertEqual(b.uns['sctidy']['subcluster']['integration_method'],'none')
        self.assert_isolated(a,b,ids,before)

    def test_rerun_preserves_inherited_hvg_flags_and_stats(self):
        a=fixture();a.var['highly_variable']=False;a.var['means']=-10.
        a.uns['hvg']={'flavor':'historic'};before=pickle.dumps(a)
        b=rerun(a)
        self.assertFalse(b.var['highly_variable'].any())
        self.assertTrue((b.var['means']==-10).all())
        self.assertEqual(b.uns['hvg'],{'flavor':'historic'})
        self.assertEqual(b.var['local_highly_variable'].sum(),25)
        self.assertEqual(b.uns['local_hvg']['route'],'scanpy')
        self.assertEqual(b.uns['local_pca']['params']['mask_var'],'local_highly_variable')
        self.assertEqual(pickle.dumps(a),before)

    def test_harmony_real_and_single_batch_rejected(self):
        a=fixture();before=pickle.dumps(a)
        b=rerun(a,integration_method='harmony',batch_column='batch',harmony_n_clusters=3,random_seed=17)
        self.assertTrue(np.isfinite(b.obsm['X_local_harmony']).all())
        self.assertEqual(b.uns['sctidy']['integration']['run_harmony']['random_state'],17)
        self.assertEqual(b.uns['local_neighbors']['params']['use_rep'],'X_local_harmony')
        self.assertEqual(pickle.dumps(a),before)
        a.obs['batch']='one'
        with self.assertRaises(ValueError):rerun(a,integration_method='harmony',batch_column='batch',harmony_n_clusters=3)
        with self.assertRaises(ValueError):rerun(fixture(),integration_method='harmony')

    def test_late_failure_leaves_parent_untouched_and_source_validation(self):
        a=fixture();before=pickle.dumps(a)
        with patch.object(dim,'run_scanpy_umap',side_effect=RuntimeError('late UMAP')):
            with self.assertRaisesRegex(RuntimeError,'late UMAP'):rerun(a)
        self.assertEqual(pickle.dumps(a),before)
        a.layers['counts']=a.layers['counts'].astype(float)
        a.layers['counts'].data[0]=.5
        with self.assertRaises(ValueError):rerun(a)
        a=fixture();a.uns['sctidy']['sources']['layer:counts']['kind']='lognorm'
        with self.assertRaises(ValueError):rerun(a)

    def test_rerun_sources_collisions_seed_default_and_wrapper(self):
        for kwargs in ({'counts_source':'raw'},{'counts_source':'layer:missing'}, {'random_seed':True},
                       {'n_comps':50},{'n_neighbors':48},{'integration_method':'fake'}):
            with self.subTest(kwargs=kwargs),self.assertRaises((TypeError,ValueError)):rerun(fixture(),**kwargs)
        for name in ('local_lognorm','local_pca','local_neighbors','local_umap','local_scanpy_leiden_res_0_3','local_highly_variable'):
            a=fixture()
            if name=='local_highly_variable':a.var[name]=False
            else:a.obs[name]='old'
            before=pickle.dumps(a)
            with self.subTest(name=name),self.assertRaises(ValueError):rerun(a)
            self.assertEqual(pickle.dumps(a),before)
        a=fixture();w=sctidy_object(a)
        b=w.find_subclusters(groupby='main',groups=['A','C'],resolutions=[.4],route='scanpy',graph_key='given')
        self.assertIsInstance(b,sctidy_object)
        self.assertEqual(b.adata.n_obs,96)
        self.assertTrue(b.adata.obs['subcluster_scanpy_leiden_res_0_4'][a.obs['main']!='B'].astype(str).str.startswith('A+C_').all())
        self.assertEqual(b.adata.uns['sctidy']['subcluster']['random_seed'],0)
        self.assertIs(w.find_subclusters(groupby='main',groups=['A'],resolutions=[.4],route='scanpy',graph_key='given',inplace=True),w)
        sub=w.rerun_subclustering(groupby='main',groups=['A'],counts_source='layer:counts',resolutions=[.3],
                                  n_top_genes=25,n_comps=5,n_neighbors=6,output_prefix='local')
        self.assertIsInstance(sub,sctidy_object); self.assertEqual(sub.adata.n_obs,48)

    def test_rerun_labels_map_back_with_transfer_cell_labels(self):
        from sctidy.annotation.label_transfer import transfer_cell_labels
        a=fixture(); sub=rerun(a,resolutions=[.3])
        out=transfer_cell_labels(a,sub,columns=['local_scanpy_leiden_res_0_3'],
                                 output_column='A_sub',fallback_column='main')
        sel=a.obs['main']=='A'
        self.assertEqual(out.obs.loc[sel,'A_sub'].astype(str).tolist(),
                         sub.obs['local_scanpy_leiden_res_0_3'].astype(str).tolist())
        self.assertEqual(out.obs.loc[~sel,'A_sub'].astype(str).tolist(),a.obs.loc[~sel,'main'].tolist())
