"""Subclustering: find_subclusters (whole object, FindSubCluster) and rerun_subclustering."""
import importlib.util
import pickle
import unittest
import warnings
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
                         'species': 'human',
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


def rerun_api():
    from sctidy.workflows import samples_workflow
    return samples_workflow


def direct(a, **kw):
    args = dict(groupby='main', groups=['A'], resolutions=(.3,.8), route='scanpy', graph_key='given')
    args.update(kw)
    return api().find_subclusters(a, **args)


def rerun(a, **kw):
    args = dict(groupby='main', groups=['A'], resolutions=(.3, .8), batch_column='batch',
                n_top_genes=25, dims=10)
    args.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return rerun_api().rerun_subclustering(a, **args)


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

    def test_find_subclusters_wrapper(self):
        a=fixture();w=sctidy_object(a)
        b=w.find_subclusters(groupby='main',groups=['A','C'],resolutions=[.4],route='scanpy',graph_key='given')
        self.assertIsInstance(b,sctidy_object)
        self.assertEqual(b.adata.n_obs,96)
        self.assertTrue(b.adata.obs['subcluster_scanpy_leiden_res_0_4'][a.obs['main']!='B'].astype(str).str.startswith('A+C_').all())
        self.assertEqual(b.adata.uns['sctidy']['subcluster']['random_seed'],0)
        self.assertIs(w.find_subclusters(groupby='main',groups=['A'],resolutions=[.4],route='scanpy',graph_key='given',inplace=True),w)


class RerunTests(unittest.TestCase):
    """rerun_subclustering: the selected cells processed again by the sample workflow."""

    def test_child_is_reintegrated_from_its_own_counts(self):
        a=fixture(); before=pickle.dumps(a)
        b=rerun(a, random_seed=19)
        ids=a.obs_names[a.obs['main']=='A']
        self.assertEqual(b.obs_names.tolist(), ids.tolist())
        counts=a[ids].layers['counts'].toarray().astype(float)
        expected=np.log1p(counts/counts.sum(axis=1,keepdims=True)*10000)
        np.testing.assert_allclose(b.layers['lognorm'].toarray(), expected, rtol=1e-6)
        # Only the child's own results: the parent's embedding, graphs and loadings are gone.
        self.assertEqual(set(b.obsm), {'X_pca','X_pca_harmony','X_umap'})
        self.assertEqual(set(b.obsp), {'snn','snn_nn'})
        self.assertEqual(set(b.varm), {'PCs'})
        self.assertNotIn('given', b.uns)
        self.assertEqual(int(b.var['highly_variable'].sum()), 25)
        self.assertFalse(np.allclose(b.obsm['X_pca_harmony'], b.obsm['X_pca']))
        record=b.uns['sctidy']['subcluster']
        self.assertEqual((record['mode'], record['route'], record['batch_column'], record['harmony'],
                          record['source'], record['random_state']),
                         ('rerun','seurat','batch','harmony_r','layer:counts',19))
        self.assertEqual(record['cluster_columns'],
                         ['seurat_leiden_igraph_res_0_3','seurat_leiden_igraph_res_0_8'])
        self.assertEqual(b.uns['sctidy']['defaults']['idents'], 'seurat_leiden_igraph_res_0_8')
        self.assertEqual(b.uns['sctidy']['workflows']['run_samples_integration']['batches'], ['s1','s2'])
        self.assertEqual(pickle.dumps(a), before)

    def test_short_call_and_wrapper(self):
        a=fixture(); a.obs['sample_id']=a.obs['batch']
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            sub=sctidy_object(a).rerun_subclustering(groupby='main', groups=['A'], resolutions=[0.5, 0.6])
        self.assertIsInstance(sub, sctidy_object)
        self.assertEqual(sub.adata.n_obs, 48)
        self.assertEqual(sub.adata.uns['sctidy']['subcluster']['batch_column'], 'sample_id')
        self.assertIn('seurat_leiden_igraph_res_0_6', sub.adata.obs)

    def test_routes_follow_the_workflow(self):
        from sctidy.workflows.samples_workflow import set_workflow
        a=set_workflow(fixture(), 'scanpy_default')
        b=rerun(a)
        self.assertEqual(b.uns['sctidy']['subcluster']['route'], 'scanpy')
        self.assertIn('dispersions_norm', b.var)
        self.assertIn('scanpy_leiden_res_0_3', b.obs)
        c=rerun(fixture())
        self.assertIn('variances_norm', c.var); self.assertNotIn('dispersions_norm', c.var)
        d=rerun(a, route='seurat', cluster_method='louvain')
        self.assertEqual(d.uns['sctidy']['subcluster']['route'], 'seurat')
        self.assertIn('seurat_louvain_res_0_3', d.obs)

    def test_batch_column_defaults_and_single_batch(self):
        a=fixture()
        a.uns['sctidy']['workflows']={'run_samples_integration': {'batch_column': 'batch'}}
        b=rerun(a, batch_column=None)
        self.assertEqual(b.uns['sctidy']['subcluster']['batch_column'], 'batch')
        with self.assertRaisesRegex(ValueError, 'batch_column'):
            rerun(fixture(), batch_column=None)          # no record and no sample_id column
        a=fixture(); a.obs['batch']='one'
        with self.assertWarnsRegex(UserWarning, 'Harmony was not run'):
            b=rerun_api().rerun_subclustering(a, groupby='main', groups=['A'], resolutions=[.3],
                                        batch_column='batch', n_top_genes=25, dims=10)
        self.assertEqual(b.uns['sctidy']['subcluster']['harmony'], 'copy_of_pca')

    def test_parent_cluster_columns_removed_and_collisions(self):
        a=fixture(); a.obs['seurat_leiden_igraph_res_0_3']=a.obs['main']
        a.uns['sctidy']['cluster_columns']={'seurat_leiden_igraph_res_0_3': {'resolution': .3}}
        a.obs['old_clusters']='x'
        a.uns['sctidy']['cluster_columns']['old_clusters']={'resolution': 1.}
        b=rerun(a)
        self.assertNotIn('old_clusters', b.obs)
        self.assertNotIn('old_clusters', b.uns['sctidy']['cluster_columns'])
        with self.assertRaisesRegex(ValueError, 'cluster_prefix'):
            rerun(a, groupby='seurat_leiden_igraph_res_0_3')
        c=rerun(a, groupby='seurat_leiden_igraph_res_0_3', cluster_prefix='sub')
        self.assertIn('sub_seurat_leiden_igraph_res_0_3', c.obs)
        self.assertTrue((c.obs['seurat_leiden_igraph_res_0_3']=='A').all())

    def test_failures_leave_parent_untouched(self):
        from sctidy.workflows import samples_workflow
        a=fixture(); before=pickle.dumps(a)
        with patch.object(samples_workflow, 'run_samples_clustering', side_effect=RuntimeError('late')):
            with self.assertRaisesRegex(RuntimeError, 'late'):
                rerun(a)
        self.assertEqual(pickle.dumps(a), before)
        for kwargs in ({'source': 'layer:missing'}, {'route': 'vst'}, {'groups': ['Z']},
                       {'batch_column': 'missing'}, {'resolutions': [-1]}):
            with self.subTest(kwargs=kwargs), self.assertRaises((TypeError, ValueError)):
                rerun(fixture(), **kwargs)
        a=fixture(); a.layers['counts']=a.layers['counts'].astype(float); a.layers['counts'].data[0]=.5
        with self.assertRaises(ValueError):
            rerun(a, source='layer:counts')

    def test_labels_map_back_and_umap_reruns(self):
        from sctidy.annotation.label_transfer import transfer_cell_labels
        from sctidy.workflows.samples_workflow import rerun_umap
        a=fixture(); sub=rerun(a, resolutions=[.3])
        column='seurat_leiden_igraph_res_0_3'
        out=transfer_cell_labels(a, sub, columns=[column], output_column='A_sub', fallback_column='main')
        sel=a.obs['main']=='A'
        self.assertEqual(out.obs.loc[sel,'A_sub'].astype(str).tolist(), sub.obs[column].astype(str).tolist())
        self.assertEqual(out.obs.loc[~sel,'A_sub'].astype(str).tolist(), a.obs.loc[~sel,'main'].tolist())
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            again=rerun_umap(sub)
        np.testing.assert_allclose(again.obsm['X_umap'], sub.obsm['X_umap'], atol=1e-5)


def structured():
    """Two clear subpopulations inside group A, so every resolution finds at least two clusters."""
    rng = np.random.default_rng(5)
    n, g = 120, 60
    X = rng.poisson(0.6, (n, g)).astype(float)
    X[:40, :15] += rng.poisson(8, (40, 15))
    X[40:80, 15:30] += rng.poisson(8, (40, 15))
    X[80:, 30:45] += rng.poisson(6, (40, 15))
    obs = pd.DataFrame({'main': ['A'] * 80 + ['B'] * 40,
                        'batch': ['s1'] * 60 + ['s2'] * 60},
                       index=[f'c{i}' for i in range(n)])
    a = ad.AnnData(sparse.csr_matrix(X), obs=obs,
                   var=pd.DataFrame(index=[f'g{i}' for i in range(g)]))
    a.layers['counts'] = a.X.copy()
    a.uns['sctidy'] = {'species': 'human', 'sources': {'layer:counts': {'kind': 'counts'}}}
    S = X @ X.T
    graph = sparse.csr_matrix((S > np.percentile(S, 90)).astype(float))
    graph.setdiag(0); graph.eliminate_zeros()
    a.obsp['given_c'] = graph
    a.obsp['given_d'] = graph
    a.uns['given'] = {'connectivities_key': 'given_c', 'distances_key': 'given_d',
                      'params': {'method': 'umap', 'n_neighbors': 5}}
    return a


class StabilitySelectionTests(unittest.TestCase):
    """default_resolution='stability' on find_subclusters and rerun_subclustering."""

    def labels(self):
        c2 = ['0'] * 10 + ['1'] * 10
        c1 = list(c2); c1[9] = '1'
        c3 = list(c2); c3[10] = '0'
        return pd.DataFrame({'c1': c1, 'c2': c2, 'c3': c3})

    def test_stability_helper_picks_median_centre(self):
        from sklearn.metrics import adjusted_rand_score
        from sctidy.clustering.subcluster import _stability_selection
        labels = self.labels()
        selected, res, record = _stability_selection(
            labels, ['c1', 'c2', 'c3'], [0.2, 0.4, 0.6], caller='probe')
        self.assertEqual((selected, res), ('c2', 0.4))
        self.assertEqual(record['method'], 'stability')
        self.assertEqual(record['selected'], 'c2')
        self.assertEqual(record['selected_resolution'], 0.4)
        self.assertEqual(record['n_resolutions'], 3)
        ari = record['ari_matrix']
        self.assertEqual(list(ari.index), ['c1', 'c2', 'c3'])
        self.assertEqual(list(ari.columns), ['c1', 'c2', 'c3'])
        self.assertEqual(list(np.diag(ari)), [1.0, 1.0, 1.0])
        expected = round(float(adjusted_rand_score(labels['c1'], labels['c2'])), 4)
        self.assertEqual(ari.loc['c1', 'c2'], expected)
        self.assertEqual(ari.loc['c2', 'c1'], expected)
        self.assertEqual(record['median_ari']['c2'], expected)

    def test_stability_helper_tie_takes_later_column(self):
        from sctidy.clustering.subcluster import _stability_selection
        labels = pd.DataFrame({'c1': ['0', '0', '1', '1'], 'c2': ['0', '0', '1', '1'],
                               'c3': ['0', '0', '1', '1']})
        selected, res, record = _stability_selection(
            labels, ['c1', 'c2', 'c3'], [0.1, 0.2, 0.3], caller='probe')
        self.assertEqual((selected, res), ('c3', 0.3))
        self.assertEqual(record['median_ari'], {'c1': 1.0, 'c2': 1.0, 'c3': 1.0})

    def test_stability_helper_errors(self):
        from sctidy.clustering.subcluster import _stability_selection
        labels = self.labels()
        with self.assertRaisesRegex(ValueError, 'at least three'):
            _stability_selection(labels[['c1', 'c2']], ['c1', 'c2'], [0.1, 0.2], caller='probe')
        one = pd.DataFrame({'c1': ['0'] * 4, 'c2': ['0'] * 4, 'c3': ['0'] * 4})
        with self.assertRaisesRegex(ValueError, 'fewer than two clusters'):
            _stability_selection(one, ['c1', 'c2', 'c3'], [0.1, 0.2, 0.3], caller='probe')

    def test_find_subclusters_stability(self):
        a = structured()
        out = api().find_subclusters(a, groupby='main', groups=['A'], resolutions=(.3, .5, .8),
                                     route='scanpy', graph_key='given',
                                     default_resolution='stability')
        record = out.uns['sctidy']['subcluster']
        selection = record['resolution_selection']
        keys = record['cluster_keys']
        self.assertEqual(selection['method'], 'stability')
        self.assertEqual(selection['selected'], keys[-1])   # identical partitions: tie -> later
        self.assertEqual(record['idents'], keys[-1])
        self.assertEqual(out.uns['sctidy']['defaults']['idents'], keys[-1])
        self.assertEqual(selection['ari_matrix'].shape, (3, 3))
        self.assertEqual(selection['n_resolutions'], 3)
        self.assertEqual(pickle.dumps(a) == pickle.dumps(a), True)

    def test_find_subclusters_numeric_and_none(self):
        a = structured()
        out = api().find_subclusters(a, groupby='main', groups=['A'], resolutions=(.3, .5, .8),
                                     route='scanpy', graph_key='given', default_resolution=0.5)
        record = out.uns['sctidy']['subcluster']
        self.assertEqual(record['resolution_selection']['method'], 'resolution')
        self.assertEqual(record['resolution_selection']['selected'], record['cluster_keys'][1])
        self.assertEqual(out.uns['sctidy']['defaults']['idents'], record['cluster_keys'][1])
        self.assertEqual(record['idents'], record['cluster_keys'][1])
        plain = api().find_subclusters(a, groupby='main', groups=['A'], resolutions=(.3, .5, .8),
                                       route='scanpy', graph_key='given')
        self.assertNotIn('resolution_selection', plain.uns['sctidy']['subcluster'])
        self.assertIsNone(plain.uns['sctidy']['subcluster']['idents'])
        self.assertNotIn('defaults', plain.uns['sctidy'])

    def test_find_subclusters_default_resolution_errors(self):
        a = structured()
        base = dict(groupby='main', groups=['A'], route='scanpy', graph_key='given')
        with self.assertRaisesRegex(ValueError, 'at least three'):
            api().find_subclusters(a, resolutions=(.3, .5), default_resolution='stability', **base)
        with self.assertRaisesRegex(ValueError, 'does not match'):
            api().find_subclusters(a, resolutions=(.3, .5, .8), default_resolution=0.45, **base)
        for bad in ('bogus', 0, -1, True, float('nan'), float('inf')):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'default_resolution'):
                api().find_subclusters(a, resolutions=(.3, .5, .8), default_resolution=bad, **base)

    def test_find_subclusters_wrapper_and_inplace(self):
        a = structured()
        w = sctidy_object(a)
        out = w.find_subclusters(groupby='main', groups=['A'], resolutions=(.3, .5, .8),
                                 route='scanpy', graph_key='given', default_resolution='stability')
        self.assertIsInstance(out, sctidy_object)
        self.assertEqual(out.adata.uns['sctidy']['defaults']['idents'],
                         out.adata.uns['sctidy']['subcluster']['idents'])
        a = structured()
        same = api().find_subclusters(a, groupby='main', groups=['A'], resolutions=(.3, .5, .8),
                                      route='scanpy', graph_key='given', default_resolution=0.5,
                                      inplace=True)
        self.assertIs(same, a)
        self.assertEqual(a.uns['sctidy']['defaults']['idents'], 'subcluster_scanpy_leiden_res_0_5')

    def test_rerun_subclustering_stability(self):
        a = structured(); before = pickle.dumps(a)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            sub = rerun_api().rerun_subclustering(
                a, groupby='main', groups=['A'], resolutions=(0.3, 0.5, 0.8), batch_column='batch',
                n_top_genes=30, dims=10, source='layer:counts', default_resolution='stability')
        record = sub.uns['sctidy']['subcluster']
        selection = record['resolution_selection']
        selected = selection['selected']
        self.assertEqual(selection['method'], 'stability')
        self.assertEqual(selection['ari_matrix'].shape, (3, 3))
        self.assertEqual(selected, record['idents'])
        self.assertEqual(selected, sub.uns['sctidy']['defaults']['idents'])
        self.assertEqual(selected, selection['selected'])
        self.assertEqual(selected, sub.obs[selected].astype(str).name)
        workflow = sub.uns['sctidy']['workflows']['run_samples_clustering']
        self.assertEqual(workflow['default_resolution'], 'stability')
        self.assertEqual(workflow['default_column'], selected)
        self.assertEqual(workflow['idents'], selected)
        self.assertEqual(pickle.dumps(a), before)

    def test_rerun_subclustering_numeric_and_none(self):
        a = structured()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            sub = rerun_api().rerun_subclustering(
                a, groupby='main', groups=['A'], resolutions=(0.3, 0.5, 0.8), batch_column='batch',
                n_top_genes=30, dims=10, source='layer:counts', default_resolution=0.5)
            plain = rerun_api().rerun_subclustering(
                a, groupby='main', groups=['A'], resolutions=(0.3, 0.5, 0.8), batch_column='batch',
                n_top_genes=30, dims=10, source='layer:counts')
        record = sub.uns['sctidy']['subcluster']
        self.assertEqual(record['resolution_selection']['method'], 'resolution')
        self.assertEqual(record['resolution_selection']['selected'], 'seurat_leiden_igraph_res_0_5')
        self.assertEqual(record['idents'],
                         sub.uns['sctidy']['workflows']['run_samples_clustering']['idents'])
        self.assertNotIn('resolution_selection', plain.uns['sctidy']['subcluster'])

    def test_rerun_subclustering_default_resolution_errors(self):
        a = structured()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with self.assertRaisesRegex(ValueError, 'at least three'):
                rerun_api().rerun_subclustering(
                    a, groupby='main', groups=['A'], resolutions=(0.3, 0.5), batch_column='batch',
                    n_top_genes=30, dims=10, source='layer:counts', default_resolution='stability')
        with self.assertRaisesRegex(ValueError, 'default_resolution'):
            rerun_api().rerun_subclustering(
                a, groupby='main', groups=['A'], resolutions=(0.3, 0.5, 0.8), batch_column='batch',
                n_top_genes=30, dims=10, source='layer:counts', default_resolution='bogus')

    def test_rerun_subclustering_method_form(self):
        a = structured()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            sub = sctidy_object(a).rerun_subclustering(
                groupby='main', groups=['A'], resolutions=(0.3, 0.5, 0.8), batch_column='batch',
                n_top_genes=30, dims=10, source='layer:counts', default_resolution='stability')
        self.assertIsInstance(sub, sctidy_object)
        self.assertEqual(sub.adata.uns['sctidy']['subcluster']['resolution_selection']['method'],
                         'stability')
        self.assertEqual(sub.adata.uns['sctidy']['defaults']['idents'],
                         sub.adata.uns['sctidy']['subcluster']['resolution_selection']['selected'])
