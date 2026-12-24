import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from sctidy.plotting.topic_regulatory_map import plot_topic_regulatory_map
from sctidy.plotting._palette_data import TOPIC_REGULATORY_PALETTE
from sctidy.plotting.palettes import sctidy_palette

def test_simple_plot_and_palette():
    a=ad.AnnData(np.zeros((4,1)),obs=pd.DataFrame({'state':['a','a','b','b']}))
    a.obsm['X_umap']=np.array([[0,0],[1,0],[0,1],[1,1.]])
    a.obsm['topic_activity']=pd.DataFrame([[1,0],[.8,.2],[.2,.8],[0,1]],index=a.obs_names,columns=['1','2'])
    e=pd.DataFrame(columns=['source_topic','target_topic','sig_TAP','TAP_scaled','sig_TRS','TRS_scaled'])
    f=plot_topic_regulatory_map(a,state_column='state',edges=e,state_topics={'a':['1'],'b':['2']},show=False,show_legend=False)
    assert isinstance(f,Figure)
    assert sctidy_palette(15,'topic_regulatory') == list(TOPIC_REGULATORY_PALETTE)
    plt.close(f)


def test_mapping_tags_are_supported_and_duplicate_sequence_labels_rejected():
    a=ad.AnnData(np.zeros((4,1)),obs=pd.DataFrame({'state':['a','a','b','b']}))
    a.obsm['X_umap']=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
    a.obsm['topic_activity']=pd.DataFrame([[1,0],[.8,.2],[.2,.8],[0,1]],index=a.obs_names,columns=['1','2'])
    edges=pd.DataFrame(columns=['source_topic','target_topic','sig_TAP','TAP_scaled','sig_TRS','TRS_scaled'])
    fig=plot_topic_regulatory_map(a,state_column='state',edges=edges,state_topics={'a':['1'],'b':['2']},topic_tags={'1':{'inner':'#ff0000'}},show=False)
    try:
        assert len(fig.axes) == 6
        assert any(text.get_text() == 'inner' for ax in fig.axes for text in ax.texts)
    finally:
        plt.close(fig)
    with np.testing.assert_raises_regex(ValueError, 'unique'):
        plot_topic_regulatory_map(a,state_column='state',edges=edges,state_topics={'a':['1'],'b':['2']},topic_tags={'1':[('same','#ff0000'),('same','#00ff00')]},show=False)


def test_sparse_coordinates_and_deep_tag_legend():
    from scipy import sparse
    a=ad.AnnData(np.zeros((4,1)),obs=pd.DataFrame({'state':['a','a','b','b']}))
    a.obsm['X_umap']=sparse.csr_matrix([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
    a.obsm['topic_activity']=pd.DataFrame([[1,0],[.8,.2],[.2,.8],[0,1]],index=a.obs_names,columns=['1','2'])
    e=pd.DataFrame(columns=['source_topic','target_topic','sig_TAP','TAP_scaled','sig_TRS','TRS_scaled'])
    tags={'1':[('one','#ff0000'),('two','#00ff00'),('three','#0000ff'),('four','#ffff00')]}
    f=plot_topic_regulatory_map(a,state_column='state',edges=e,state_topics={'a':['1'],'b':['2']},topic_tags=tags,show=False)
    try:
        legend_axes=f.axes[4:]
        assert len(legend_axes)==2
        assert legend_axes[0].get_position().height > .115
        assert all(np.isfinite(ax.get_position().bounds).all() for ax in legend_axes)
    finally:
        plt.close(f)


# ------------------------------------------------------------------ helpers
def _ad(n_per=2, topics=('1','2'), states=('a','b'), coords=None):
    labs=[]; [labs.extend([s]*n_per) for s in states]
    n=len(labs); obs=pd.DataFrame({'state':labs},index=[f'c{i}' for i in range(n)])
    a=ad.AnnData(np.zeros((n,1),dtype=np.float32),obs=obs)
    a.obsm['X_umap']=np.array(coords) if coords is not None else np.c_[np.arange(n,dtype=float),np.zeros(n)]
    v=np.zeros((n,len(topics)),dtype=np.float32)
    for i,s in enumerate(states): v[i*n_per:(i+1)*n_per, i%len(topics)] = 1.0
    a.obsm['topic_activity']=pd.DataFrame(v,index=a.obs_names,columns=list(topics))
    return a

def _edges(rows):
    return pd.DataFrame(rows,columns=['source_topic','target_topic','sig_TAP','TAP_scaled','sig_TRS','TRS_scaled'])

def _node_offset(ax, color=None):
    outs=[]
    for coll in ax.collections:
        off=coll.get_offsets()
        if len(off)==1: outs.append(np.asarray(off[0],dtype=float))
    return outs


# ------------------------------------------------------------------ rendering semantics
def test_tap_and_trs_filtering_arrow_styles_and_widths():
    from matplotlib.patches import FancyArrowPatch
    a=_ad(n_per=3,topics=('1','2','3'),states=('a','b'),
          coords=[[0,0],[1,0],[0,1],[10,0],[11,0],[10,1]])
    rows=[
        ('1','2',1,.90,0,0),   # TAP strong cross-topic, kept
        ('2','3',1,.35,0,0),   # TAP weak (above cutoff), kept
        ('1','3',0,.95,0,0),   # sig_TAP=0 -> dropped
        ('3','1',1,.10,0,0),   # below cutoff -> dropped
        ('1','1',1,.99,0,0),   # self loop dropped
    ]
    rows=rows+[('3','2',0,0,1,.80),('2','1',0,0,1,.90)]
    e=_edges(rows)
    f=plot_topic_regulatory_map(a,state_column='state',edges=e,state_topics={'a':['1','2'],'b':['3']},
                                cloud_states={'a':['a'],'b':['b']},show=False,show_legend=False)
    try:
        tap_ax,trs_ax=f.axes[0],f.axes[1]
        tap=[p for p in tap_ax.patches if isinstance(p,FancyArrowPatch)]
        trs=[p for p in trs_ax.patches if isinstance(p,FancyArrowPatch)]
        assert len(tap)==2 and len(trs)==0   # state 'a': TAP 1->2, 2->3; flagged TRS stay in-state or start outside
        for p in tap:
            st=p.get_arrowstyle()
            assert type(st).__name__=='CurveFilledB' and st.head_length==0.5 and st.head_width==0.3
        strong=[p for p in tap if p.get_linewidth()>2.0]
        assert len(strong)==1 and strong[0].get_mutation_scale()>11
        assert sorted(round(p.get_linewidth(),3) for p in tap)[0] < sorted(round(p.get_linewidth(),3) for p in tap)[1]
        # state 'b' has only source topic 3; its TRS edge targets topic 2 (outside state 'b')
        b_trs=[p for p in f.axes[3].patches if isinstance(p,FancyArrowPatch)]
        b_tap=[p for p in f.axes[2].patches if isinstance(p,FancyArrowPatch)]
        assert len(b_trs)==1 and len(b_tap)==0
        st=b_trs[0].get_arrowstyle(); assert type(st).__name__=='BarAB' and st.widthA==0.0 and st.widthB==0.38
        assert b_trs[0].shrinkA==12.5 and b_trs[0].shrinkB==11.5
        assert all(p.shrinkA==12.5 and p.shrinkB==12.5 for p in tap)
    finally:
        plt.close(f)


def test_centroid_is_median_of_top_k_cells_and_default_distance():
    coords=[[0,0],[2,0],[4,0],[10,10],[12,10],[14,10]]
    a=_ad(n_per=3,topics=('1','2'),states=('a','b'),coords=coords)
    v=a.obsm['topic_activity'].copy(); v.iloc[0,0]=.2; v.iloc[2,0]=.5
    a.obsm['topic_activity']=v
    e=_edges([])
    f=plot_topic_regulatory_map(a,state_column='state',edges=e,state_topics={'a':['1'],'b':['2']},
                                n_top_cells=2,topic_colors={'1':'#112233','2':'#445566'},
                                state_colors={'a':'#111111','b':'#222222'},
                                ring_colors={'a':'#111111','b':'#222222'},
                                cloud_colors={'a':'#111111','b':'#222222'},show=False,show_legend=False)
    try:
        nodes=[o for o in _node_offset(f.axes[0]) if not np.allclose(o,[4,0]) or True]
        assert any(np.allclose(o,[3,0]) for o in nodes), nodes      # top-2 cells x={2,4} -> median 3
        assert any(np.allclose(o,[11,10]) for o in nodes)           # tied top-2 cells x={10,12} -> median 11
    finally:
        plt.close(f)


def test_degenerate_span_still_produces_finite_axes():
    coords=[[5,1],[5,2],[5,3],[5,4]]
    a=_ad(n_per=2,topics=('1','2'),states=('a','b'),coords=coords)
    e=_edges([])
    f=plot_topic_regulatory_map(a,state_column='state',edges=e,state_topics={'a':['1'],'b':['2']},
                                show=False,show_legend=False)
    try:
        for ax in f.axes:
            xl,yl=ax.get_xlim(),ax.get_ylim()
            assert np.isfinite(xl).all() and np.isfinite(yl).all()
            assert xl[1]-xl[0]>0 and yl[1]-yl[0]>0
    finally:
        plt.close(f)
    a.obsm['X_umap'][:] = [3.0,3.0]
    f=plot_topic_regulatory_map(a,state_column='state',edges=e,state_topics={'a':['1'],'b':['2']},
                                show=False,show_legend=False)
    try:
        xl=f.axes[0].get_xlim(); assert xl[1]-xl[0]>0
    finally:
        plt.close(f)


def test_nudge_enforces_min_node_distance():
    coords=[[0,0],[0,0.01],[0,0.02],[0,0.03]]
    a=_ad(n_per=2,topics=('1','2'),states=('a','b'),coords=coords)
    e=_edges([])
    f=plot_topic_regulatory_map(a,state_column='state',edges=e,state_topics={'a':['1'],'b':['2']},
                                n_top_cells=2,min_node_distance=2.0,topic_colors={'1':'#111111','2':'#222222'},
                                state_colors={'a':'#111111','b':'#222222'},ring_colors={'a':'#111111','b':'#222222'},
                                cloud_colors={'a':'#111111','b':'#222222'},show=False,show_legend=False)
    try:
        pts=[o for o in _node_offset(f.axes[0])]
        assert len(pts)==2
        assert np.linalg.norm(pts[0]-pts[1])>1.9
    finally:
        plt.close(f)


def test_palette_defaults_and_custom_mappings_do_not_mutate_inputs():
    from sctidy.plotting._palette_data import (TOPIC_REGULATORY_TOPIC_COLORS,
        TOPIC_REGULATORY_STATE_COLORS,TOPIC_REGULATORY_RING_COLORS,TOPIC_REGULATORY_CLOUD_COLORS)
    topics=('24','37','41','49','36','34','2','25','9','44','20','33','19','12','11')
    states=('S1','S2','S3','S4')
    a=_ad(n_per=1,topics=topics,states=states,coords=[[i,0] for i in range(len(states))])
    e=_edges([])
    st={'S1':['24','37','41'],'S2':['49','36','34'],'S3':['2','25','9','44'],'S4':['20','33','19','12'],}
    # '11' is unassigned: appended after assigned topics
    tags={'24':[('Proliferative','#C9A54A')]}
    f=plot_topic_regulatory_map(a,state_column='state',edges=e,state_topics=st,
                                state_colors=dict(zip(states,TOPIC_REGULATORY_STATE_COLORS)),
                                ring_colors=dict(zip(states,TOPIC_REGULATORY_RING_COLORS)),
                                cloud_colors=dict(zip(states,TOPIC_REGULATORY_CLOUD_COLORS)),
                                topic_tags=tags,show=False)
    try:
        leg=f.axes[8:]
        assert len(f.axes)==12
        node_colors=[]
        for ax in leg:
            for coll in ax.collections:
                off=coll.get_offsets()
                if len(off)==1 and np.allclose(off[0][1],.56): node_colors.append(coll.get_facecolor()[0][:3])
        from matplotlib.colors import to_rgb
        expected=[to_rgb(TOPIC_REGULATORY_TOPIC_COLORS[t]) for s in st for t in st[s]]
        assert len(node_colors)==len(expected)==14
        assert all(np.allclose(c,e_,atol=1e-3) for c,e_ in zip(node_colors,expected))
        # unassigned topic is still drawn as a panel node in its default colour
        panel=[c.get_facecolor()[0][:3] for c in f.axes[0].collections if len(c.get_offsets())==1]
        assert any(np.allclose(c,to_rgb('#B684A6'),atol=1e-3) for c in panel)
        assert len({tuple(np.round(c,3)) for c in panel if any(np.allclose(c,to_rgb(v),atol=1e-3) for v in TOPIC_REGULATORY_TOPIC_COLORS.values())})==15
    finally:
        plt.close(f)
    custom={'24':'#000001','37':'#000002','41':'#000003','49':'#000004'}
    snapshot={'topic':dict(custom),'state':{'S1':'#101010','S2':'#202020'},'tags':{'24':[('P','#C9A54A')]}}
    import copy; before=copy.deepcopy(snapshot)
    st2={'S1':['24','37'],'S2':['41','49']}
    a2=_ad(n_per=1,topics=('24','37','41','49'),states=('S1','S2'),coords=[[0,0],[1,0]])
    a2.obsm['topic_activity']=pd.DataFrame([[1,0,0,0],[0,1,0,0]],index=a2.obs_names,columns=['24','37','41','49'])
    f=plot_topic_regulatory_map(a2,state_column='state',edges=e,state_topics=st2,
                                topic_colors=snapshot['topic'],state_colors=snapshot['state'],
                                topic_tags=snapshot['tags'],show=False)
    plt.close(f)
    assert snapshot==before
    # 5 states cannot use default 4-color state palette
    a5=_ad(n_per=1,topics=('1','2','3','4','5'),states=('a','b','c','d','e'),coords=[[i,0] for i in range(5)])
    with np.testing.assert_raises_regex(ValueError,'supports at most 4'):
        plot_topic_regulatory_map(a5,state_column='state',edges=e,state_topics={s:[t] for s,t in zip('abcde','12345')},show=False)
    assert plt.get_fignums()==[]


def test_validation_errors_do_not_leak_figures():
    a=_ad()
    e=_edges([])
    base=dict(state_column='state',edges=e,state_topics={'a':['1'],'b':['2']},show=False)
    good=plot_topic_regulatory_map(a,**base); plt.close(good); assert plt.get_fignums()==[]
    import copy
    def bad(**over):
        kw=dict(base); kw.update(over)
        with np.testing.assert_raises((ValueError,TypeError,KeyError)):
            plot_topic_regulatory_map(a,**kw)
    bad(state_column='missing'); bad(state_column=1)
    bad(topics_key='missing'); bad(reduction='missing')
    bad(edges=e.drop(columns=['sig_TAP'])); bad(edges=pd.DataFrame())
    bad(edges=_edges([('1','2',1,.5,0,0),('1','2',0,0,0,0)]))
    bad(edges=_edges([('1','x',1,.5,0,0)]))
    bad(edges=_edges([('1','2',2,.5,0,0)]))
    bad(edges=_edges([('1','2',1,np.inf,0,0)]))
    bad(edges=_edges([('1','2',1,'high',0,0)]))
    bad(state_topics={}); bad(state_topics={'a':['1'],'b':['1']}); bad(state_topics={'a':['1'],'zzz':['2']})
    bad(state_topics={'a':['1','missing'],'b':['2']})
    bad(cloud_states={'zzz':['a']}); bad(cloud_states={'a':'a'}); bad(cloud_states={'a':['nope']})
    bad(topic_tags={'zzz':[('P','#000000')]}); bad(topic_tags={'1':[('P','notacolor')]})
    bad(topic_tags={'1':[('P','#000000','x')]}); bad(topic_tags={'1':'P'})
    bad(score_cutoff=-.1); bad(score_cutoff=1.0); bad(score_cutoff=np.nan)
    bad(n_top_cells=0); bad(n_top_cells=1.5); bad(n_top_cells=True)
    bad(point_size=0); bad(point_alpha=1.5); bad(cloud_alpha=-.1); bad(node_size=-1); bad(dpi=0)
    bad(min_node_distance=-1)
    bad(row_titles=['a']); bad(row_titles=('a',1)); bad(panel_labels=('b','d','x')); bad(panel_labels=('b',1))
    bad(title=1); bad(save=''); bad(save=1)
    bad(figsize=5); bad(figsize=(1,)); bad(figsize=('a','b')); bad(figsize=(1,-2))
    assert plt.get_fignums()==[]
    # object dtype with finite floats accepted; non-real rejected
    obj=a.copy(); obj.obsm['topic_activity']=a.obsm['topic_activity'].astype(object)
    f=plot_topic_regulatory_map(obj,**base); plt.close(f)
    obj.obsm['topic_activity'].iloc[0,0]='x'
    with np.testing.assert_raises(ValueError):
        plot_topic_regulatory_map(obj,**base)
    obj.obsm['topic_activity']=a.obsm['topic_activity'].astype(object); obj.obsm['topic_activity'].iloc[0,0]=True
    with np.testing.assert_raises(ValueError):
        plot_topic_regulatory_map(obj,**base)
    obj.obsm['topic_activity']=pd.DataFrame(a.obsm['topic_activity'],index=a.obs_names).astype('Float64')
    f=plot_topic_regulatory_map(obj,**base); plt.close(f)
    obj.obsm['topic_activity'].iloc[0,0]=pd.NA
    with np.testing.assert_raises(ValueError):
        plot_topic_regulatory_map(obj,**base)
    assert plt.get_fignums()==[]


def test_save_show_legend_and_labels(tmp_path, monkeypatch):
    a=_ad(n_per=3,topics=('1','2','3'),states=('a','b'),coords=[[0,0],[1,0],[2,0],[5,0],[6,0],[7,0]])
    e=_edges([('1','2',1,.7,0,0),('3','1',0,0,1,.6)])
    shown=[]; monkeypatch.setattr(plt,'show',lambda *a,**k: shown.append(1))
    png=tmp_path/'m.png'; pdf=tmp_path/'m.pdf'
    f=plot_topic_regulatory_map(a,state_column='state',edges=e,state_topics={'a':['1','2'],'b':['3']},
                                panel_labels=('b','d'),title='Demo',save=png,show=True,figsize=(10,6))
    try:
        assert shown==[1] and png.exists() and png.stat().st_size>1000
        assert len(f.axes)==6
        texts=[t.get_text() for ax in f.axes for t in ax.texts]+[t.get_text() for t in f.texts]
        assert 'Demo' in texts and 'b' in texts and 'd' in texts
        assert 'TAP (Topic Activation Potential)' in texts and 'TRS (Topic Repression Score)' in texts
        assert f.get_size_inches().tolist()==[10.0,6.0]
        f.savefig(pdf); assert pdf.exists() and pdf.stat().st_size>1000
    finally:
        plt.close(f)
    f=plot_topic_regulatory_map(a,state_column='state',edges=e,state_topics={'a':['1','2'],'b':['3']},
                                row_titles=('A',''),show=False,show_legend=False)
    try:
        texts=[t.get_text() for t in f.texts]
        assert 'A' in texts and 'TRS (Topic Repression Score)' not in texts
        assert len(f.axes)==4
    finally:
        plt.close(f)


def test_method_form_matches_module_and_chains():
    from sctidy.core.tidy_object import sctidy_object
    a=_ad(n_per=2,topics=('1','2'),states=('a','b'))
    e=_edges([('1','2',1,.6,0,0)])
    kw=dict(state_column='state',edges=e,state_topics={'a':['1'],'b':['2']},show=False)
    obj=sctidy_object(a)
    f1=plot_topic_regulatory_map(a,**kw); f2=obj.plot_topic_regulatory_map(**kw)
    f3=sctidy_object(a).plot_topic_regulatory_map(**kw)
    try:
        assert all(isinstance(f,Figure) for f in (f1,f2,f3))
        assert len(f1.axes)==len(f2.axes)==len(f3.axes)
    finally:
        [plt.close(f) for f in (f1,f2,f3)]


def test_named_palette_registration():
    import re

    import pytest
    from sctidy.plotting.palettes import get_colors, palettes

    names = palettes()
    assert 'topic_regulatory' in names and names == sorted(set(names))
    anchors = list(TOPIC_REGULATORY_PALETTE)
    for n in range(16):
        assert sctidy_palette(n, 'topic_regulatory') == anchors[:n]
        assert sctidy_palette(n, 'topic_regulatory', rev=True) == anchors[:n][::-1]

    # Recompute each channel from the adjacent anchors using integer weights.
    rgb = [bytes.fromhex(color[1:]) for color in anchors]
    for n in (16, 20):
        colors = sctidy_palette(n, 'topic_regulatory')
        assert len(colors) == len(set(colors)) == n
        assert all(re.fullmatch(r'#[0-9A-F]{6}', color) for color in colors)
        for i, color in enumerate(colors[:-1]):
            left, weight = divmod(i * 14, n - 1)
            channels = [round((a * (n - 1 - weight) + b * weight) / (n - 1))
                        for a, b in zip(rgb[left], rgb[left + 1])]
            assert color == '#' + bytes(channels).hex().upper()
        assert colors[-1] == anchors[-1]

    with pytest.raises(TypeError):
        sctidy_palette(3, 'topic_regulatory', direction=-1)
    obs = pd.DataFrame({'t': [str(i) for i in range(15)]}, index=[f'c{i}' for i in range(15)])
    a = ad.AnnData(np.zeros((15, 1)), obs=obs)
    cols = get_colors(a, 't', palette='topic_regulatory')
    assert list(cols.values()) == anchors
