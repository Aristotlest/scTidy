"""Finite synthetic oracle; catches wrong denominators, identity joins and side effects."""
import unittest
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tests.pp.test_dimensionality import unchanged


def fixture():
    a = ad.AnnData(np.ones((6, 2)), obs=pd.DataFrame({
        'scanpy_leiden_res_0_2': pd.Categorical(['A','A','A','B','B','B'], categories=['A','B','unused']),
        'scanpy_leiden_res_0_1': ['X','X','Y','X','Y','Y'],
        'leiden_selected': ['ignore']*6}, index=[f'c{i}' for i in range(6)]))
    a.obsm['X_umap'] = np.array([[0.,0.],[2,0],[4,0],[0,2],[2,2],[4,2]])
    a.layers['counts'] = a.X.copy(); a.raw = a.copy()
    a.uns['sctidy'] = {'defaults': {'idents':'leiden_selected'}}
    return a


class OverlayTests(unittest.TestCase):
    def test_observed_sample_support_and_ties(self):
        from sctidy.clustering.cluster_plots import summarize_cluster_transitions
        from sctidy.core.tidy_object import sctidy_object
        a = fixture()
        a.obs['donor'] = pd.Categorical(['d1', 'd2', 'd2', 'd1', 'd3', 'd3'],
                                        categories=['unused', 'd3', 'd2', 'd1'])
        old = a.copy()
        default = summarize_cluster_transitions(a)
        result = sctidy_object(a).summarize_cluster_transitions(sample_column='donor')
        for plain, supported in zip(default, result):
            pd.testing.assert_frame_equal(plain, supported[plain.columns], check_exact=True)
            self.assertEqual(supported.attrs['sample_column'], 'donor')
        self.assertEqual(result.nodes.n_samples.tolist(), [2, 2, 2, 2])
        self.assertEqual(result.nodes.top_sample.tolist(), ['d1', 'd3', 'd2', 'd3'])
        np.testing.assert_allclose(result.nodes.max_sample_fraction, 2 / 3)
        self.assertEqual(result.edges.n_samples.tolist(), [2, 1, 1, 1])
        self.assertTrue(pd.isna(result.edges.top_sample.iloc[0]))
        self.assertEqual(result.edges.top_sample.iloc[1:].tolist(), ['d1', 'd2', 'd3'])
        np.testing.assert_allclose(result.edges.max_sample_fraction, [.5, 1., 1., 1.])
        unchanged(self, a, old)

    def test_sample_column_requires_complete_nonblank_ids(self):
        from sctidy.clustering.cluster_plots import summarize_cluster_transitions
        a = fixture()
        for invalid in ('', '  ', None, 1):
            a.obs['donor'] = ['d'] * 5 + [invalid]
            with self.subTest(invalid=invalid), self.assertRaises((TypeError, ValueError)):
                summarize_cluster_transitions(a, sample_column='donor')
        with self.assertRaises((KeyError, ValueError)):
            summarize_cluster_transitions(a, sample_column='missing')

    def test_sparse_intersections_keep_each_api_order(self):
        from sctidy.clustering.cluster_plots import summarize_cluster_transitions
        from sctidy.clustering.clustree_plotting import prepare_clustree_overlay
        a = fixture()
        a.obs['r0_1'] = ['B', 'A', 'A', 'C', 'B', 'C']
        a.obs['r0_2'] = ['z', 'y', 'z', 'x', 'y', 'x']
        a.obs['r0_3'] = ['p', 'q', 'p', 'q', 'q', 'q']
        t = summarize_cluster_transitions(a, prefix='r')
        self.assertEqual(list(zip(t.edges.source, t.edges.target, t.edges.n_shared)),
                         [(0, 3, 1), (0, 4, 1), (1, 3, 1), (1, 4, 1), (2, 5, 2),
                          (3, 6, 2), (4, 7, 2), (5, 7, 2)])
        e = prepare_clustree_overlay(a, prefix='r')['edges']
        self.assertEqual(list(zip(e.source, e.target, e.n)), [
            ('0:2', '1:0', 2), ('0:0', '1:1', 1), ('0:1', '1:1', 1),
            ('0:0', '1:2', 1), ('0:1', '1:2', 1), ('1:2', '2:0', 2),
            ('1:0', '2:1', 2), ('1:1', '2:1', 2)])

    def test_integer_clusters_keep_distinct_ids_above_float_precision(self):
        from sctidy.clustering.clustree_plotting import prepare_clustree_overlay
        a = fixture()
        first = 2**53
        a.obs['r0_1'] = [first + 1, first] * 3
        a.obs['r0_2'] = [0, 0, 1, 1, 2, 2]
        result = prepare_clustree_overlay(a, prefix='r')
        self.assertEqual(result['nodes'].cluster_label.tolist()[:2], [str(first), str(first + 1)])
        self.assertEqual(result['edges'].n.tolist(), [1] * 6)

    def test_hand_oracle(self):
        from sctidy.clustering import cluster_plots as v
        a=fixture(); old=a.copy(); t=v.summarize_cluster_transitions(a)
        self.assertEqual(t.nodes.resolution.tolist(), [.1,.1,.2,.2])
        self.assertEqual(t.nodes.n_cells.tolist(), [3,3,3,3])
        self.assertEqual(t.edges.n_shared.tolist(), [2,1,1,2])
        np.testing.assert_allclose(t.edges.incoming_proportion,[2/3,1/3,1/3,2/3])
        np.testing.assert_allclose(t.nodes.x,[2/3,10/3,2,2])
        unchanged(self,a,old)
        from anndata.tests.helpers import assert_equal
        assert_equal(a,old)

    def test_unequal_denominators_and_identity(self):
        from sctidy.clustering.cluster_plots import summarize_cluster_transitions
        a=fixture(); a.obs['scanpy_leiden_res_0_2'] = [1,1,1,1,'1','1']
        t=summarize_cluster_transitions(a)
        self.assertEqual(t.nodes.n_cells.tolist(),[3,3,4,2])
        self.assertEqual(t.nodes.cluster.tolist()[-2:],[1,'1'])
        self.assertEqual(t.nodes.node_id.nunique(),4)
        self.assertEqual(t.edges.n_shared.tolist(),[3,1,2])
        np.testing.assert_allclose(t.edges.incoming_proportion,[.75,.25,1])
        np.testing.assert_allclose(t.edges.outgoing_proportion,[1,1/3,2/3])

    def test_invalid_summary_boundaries(self):
        from sctidy.clustering.cluster_plots import summarize_cluster_transitions as s
        for kw in ({'dims':(0,0)},{'dims':(True,1)},{'dims':(0.,1)},
                   {'dims':(-1,1)},{'dims':(0,2)},{'dims':None},
                   {'prefix':''},{'reduction':'missing'},{'reduction':'X_umap'},{'prefix':2}):
            with self.subTest(kw=kw), self.assertRaises((ValueError,TypeError,KeyError)): s(fixture(),**kw)
        for change in ('duplicate','nan','inf','axis','labels','cells','one','nonfinite_suffix'):
            a=fixture()
            if change=='duplicate': a.obs['scanpy_leiden_res_0_10']=a.obs['scanpy_leiden_res_0_1']
            if change=='nan': a.obsm['X_umap'][0,0]=np.nan
            if change=='inf': a.obsm['X_umap'][0,1]=np.inf
            if change=='axis':
                a.obsm['X_umap']=pd.DataFrame(a.obsm['X_umap'],index=a.obs_names,columns=['a','a'])
            if change=='labels': a.obs.loc['c0','scanpy_leiden_res_0_1']=None
            if change=='cells': a.obs_names=['c0']*6
            if change=='one': del a.obs['scanpy_leiden_res_0_1']
            if change=='nonfinite_suffix': a.obs['scanpy_leiden_res_1' + '0' * 999 + '_0']=['x']*6
            with self.subTest(change=change), self.assertRaises((ValueError,TypeError)): s(a)

    def test_wrapper_and_real_task4(self):
        from sctidy.core.tidy_object import sctidy_object
        from sctidy.clustering.cluster_plots import summarize_cluster_transitions
        w=sctidy_object(fixture())
        pd.testing.assert_frame_equal(w.summarize_cluster_transitions().nodes,summarize_cluster_transitions(w.adata).nodes)
        from tests.clustering.test_sc_clustering import fixture as clustering_fixture
        from sctidy.clustering.scanpy_clustering import _run_clustering as run_clustering
        b=run_clustering(clustering_fixture(),resolutions=(.2,.6),n_neighbors=5)
        t=summarize_cluster_transitions(b)
        self.assertEqual(t.edges.n_shared.sum(),30)
        # The plotted overlay is the R-parity sc_clustree_plotting version.
        from sctidy.clustering.clustree_plotting import plot_clustree_overlay, prepare_clustree_overlay
        prefix=t.nodes.column.iloc[0].rsplit('_res_',1)[0]+'_res_'
        fig=sctidy_object(b).plot_clustree_overlay(prefix=prefix,prop_filter=.1).draw()
        fig.canvas.draw(); plt.close(fig)
        p=plot_clustree_overlay(prepare_clustree_overlay(b,prefix=prefix),prop_filter=.1)
        self.assertEqual(len(p.layers),len(sctidy_object(b).plot_clustree_overlay(prefix=prefix,prop_filter=.1).layers))

    def test_overlay_resolutions_select_columns(self):
        from sctidy.clustering.clustree_plotting import plot_clustree_overlay, prepare_clustree_overlay
        from sctidy.core.tidy_object import sctidy_object
        a = fixture()
        a.obs['r0_1'] = ['B', 'A', 'A', 'C', 'B', 'C']
        a.obs['r0_2'] = ['z', 'y', 'z', 'x', 'y', 'x']
        a.obs['r0_3'] = ['p', 'q', 'p', 'q', 'q', 'q']
        old = a.copy()
        # Oracle: the selection equals the overlay of an object holding only those columns.
        only = a.copy()
        del only.obs['r0_2']
        expected = prepare_clustree_overlay(only, prefix='r')
        for chosen in ([0.3, 0.1], (0.1, 0.3), np.array([0.1, 0.3])):
            got = prepare_clustree_overlay(a, prefix='r', resolutions=chosen)
            for key in ('cells', 'nodes', 'edges'):
                pd.testing.assert_frame_equal(got[key], expected[key], check_exact=True)
            pd.testing.assert_frame_equal(got['resolutions'].drop(columns='color'),
                                          expected['resolutions'].drop(columns='color'))
        # Colours are fixed per resolution: the Dark 3 slots among all three columns, not the
        # two-colour palette the object holding only those columns gets.
        from matplotlib.colors import to_hex
        from sctidy.plotting.palettes import sctidy_palette
        full = prepare_clustree_overlay(a, prefix='r')['resolutions'].set_index('label').color
        self.assertEqual(full.tolist(), sctidy_palette(3, 'topic_regulatory'))
        self.assertEqual(got['resolutions'].color.tolist(), full[['0.1', '0.3']].tolist())
        self.assertEqual(expected['resolutions'].color.tolist(), sctidy_palette(2, 'topic_regulatory'))
        self.assertNotEqual(expected['resolutions'].color.tolist(), got['resolutions'].color.tolist())
        fig = plot_clustree_overlay(got, label_nodes=False).draw()
        fig.canvas.draw()
        from matplotlib.collections import LineCollection, PathCollection
        drawn = fig.axes[0].collections
        edge_rgb = {to_hex(c, keep_alpha=False) for coll in drawn if isinstance(coll, LineCollection)
                    for c in coll.get_edgecolor()}
        node_rgb = {to_hex(c, keep_alpha=False) for coll in drawn[1:] if isinstance(coll, PathCollection)
                    for c in coll.get_facecolor() if c[3] > 0}   # open arrowheads: no fill
        self.assertEqual(edge_rgb, {full['0.1'].lower()})       # edges take the source resolution
        self.assertEqual(node_rgb, {full['0.1'].lower(), full['0.3'].lower()})
        plt.close(fig)
        self.assertEqual(list(zip(got['edges'].source_node, got['edges'].target_node)),
                         [('r0.1CA', 'r0.3Cp'), ('r0.1CB', 'r0.3Cp'), ('r0.1CA', 'r0.3Cq'),
                          ('r0.1CB', 'r0.3Cq'), ('r0.1CC', 'r0.3Cq')])
        unchanged(self, a, old)
        # One resolution: its nodes, no edges; it still draws.
        one = prepare_clustree_overlay(a, prefix='r', resolutions=0.2)
        self.assertEqual(one['resolutions'].label.tolist(), ['0.2'])
        self.assertEqual(one['nodes'].node.tolist(), ['r0.2Cx', 'r0.2Cy', 'r0.2Cz'])
        self.assertEqual(len(one['edges']), 0)
        fig = plot_clustree_overlay(one).draw(); fig.canvas.draw(); plt.close(fig)
        # The default keeps every column; the object methods pass the selection through.
        self.assertEqual(prepare_clustree_overlay(a, prefix='r')['resolutions'].label.tolist(),
                         ['0.1', '0.2', '0.3'])
        w = sctidy_object(a)
        pd.testing.assert_frame_equal(
            w.prepare_clustree_overlay(prefix='r', resolutions=[0.1, 0.3])['edges'], expected['edges'])
        p = w.plot_clustree_overlay(prefix='r', resolutions=[0.2], label_nodes=False)
        # Background cells, then one node layer and one edge layer per drawn resolution.
        self.assertEqual(len(p.layers), 3)
        self.assertEqual(len(w.plot_clustree_overlay(prefix='r', label_nodes=False).layers), 7)
        fig = p.draw(); fig.canvas.draw(); plt.close(fig)
        for bad, error, text in ((0.5, ValueError, 'available: 0.1, 0.2, 0.3'),
                                 ([], ValueError, 'at least one'),
                                 ([0.1, 0.1], ValueError, 'unique'),
                                 ('0.1', TypeError, 'sequence of numbers'),
                                 ([True], TypeError, 'contain numbers'),
                                 ([np.nan], ValueError, 'finite')):
            with self.subTest(bad=bad), self.assertRaisesRegex(error, text):
                prepare_clustree_overlay(a, prefix='r', resolutions=bad)

    def test_explicit_axes_selected_dimensions_and_label_keys(self):
        from sctidy.clustering.cluster_plots import summarize_cluster_transitions as s
        a=fixture()
        a.obsm['X_umap']=pd.DataFrame(np.column_stack((a.obsm['X_umap'], [np.nan]*6)),
            index=a.obs_names, columns=['x','y','ignored'])
        self.assertEqual(len(s(a).nodes),4)
        # AnnData itself disallows misaligned insertion; corrupt internal frame to
        # exercise the reader's strict axis check, without positional reindexing.
        a.obsm['X_umap'].index=a.obs_names[::-1]
        with self.assertRaises(ValueError): s(a)
        for labels in ([np.inf]*6, [[1]]*6):
            a=fixture(); a.obs['scanpy_leiden_res_0_2']=labels
            with self.assertRaises((ValueError,TypeError)): s(a)
        a=fixture(); a.obs['scanpy_leiden_res_0_2']=['a_b','a_b','a','a','a','a_b']
        a.obs['scanpy_leiden_res_0_1']=['a','a','a_b','a_b','a_b','a']
        t=s(a)
        self.assertEqual(t.edges.n_shared.sum(),6)
        self.assertEqual(t.nodes.node_id.nunique(),4)
        a.obs['scanpy_leiden_res_100_0']=['z']*6
        self.assertEqual(s(a).nodes.resolution.unique().tolist(),[.1,.2,100.])
