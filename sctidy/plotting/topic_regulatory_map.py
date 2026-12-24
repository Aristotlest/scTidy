"""Nature Fig. 4b/4d-inspired Topic regulatory map; the palette is reusable project-wide."""
import numbers
from collections.abc import Mapping

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.colors import is_color_like, to_rgb

from sctidy.core._boundary import sctidy_io
from sctidy.core._threads import single_threaded
from sctidy.core._api_utils import resolve_reduction, accepts_sctidy_object
from sctidy.plotting._palette_data import (TOPIC_REGULATORY_PALETTE as TP,
    TOPIC_REGULATORY_STATE_COLORS as SP, TOPIC_REGULATORY_RING_COLORS as RP,
    TOPIC_REGULATORY_CLOUD_COLORS as CP)


def _real_values(df, label):
    arr = df.to_numpy()
    if arr.dtype.kind in 'iuf':
        ok = np.isfinite(arr)
    elif arr.dtype.kind == 'O':
        ok = np.fromiter((isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))
            and np.isfinite(float(x)) for x in arr.ravel()), bool, arr.size).reshape(arr.shape)
    else:
        raise ValueError(f'{label} must be finite real values')
    if not ok.all():
        raise ValueError(f'{label} must be finite real values')
    return arr.astype(float)

def _real(v, name, positive=False):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real): raise ValueError(f'{name} must be a real number')
    v=float(v)
    if not np.isfinite(v) or (positive and v <= 0): raise ValueError(f'invalid {name}')
    return v

def _colors(mapping, keys, defaults, label, *, derived=None, limit=None):
    if mapping is None:
        mapping = {}
    if not isinstance(mapping, Mapping):
        raise TypeError(f'{label} must be a mapping')
    if mapping and any(k not in keys for k in mapping):
        raise ValueError(f'invalid {label} key')
    if any(not is_color_like(v) for v in mapping.values()):
        raise ValueError(f'invalid {label} color')
    out = dict(mapping)
    if limit is not None and len(keys) > limit and len(out) < len(keys) and derived is None:
        raise ValueError(f'{label} supports at most {limit} states; explicitly provide all colors')
    available = [c for c in defaults if c not in out.values()]
    for i, k in enumerate(keys):
        if k not in out:
            if derived is not None:
                out[k] = derived[k]
            elif available:
                out[k] = available.pop(0)
            else:
                raise ValueError(f'not enough colors for {label}; explicitly provide colors')
    return out

def _mix(color, target, amount):
    a, b = np.asarray(to_rgb(color)), np.asarray(to_rgb(target))
    return tuple(a * (1 - amount) + b * amount)

@accepts_sctidy_object
@sctidy_io(wrap='input')
@single_threaded
def plot_topic_regulatory_map(data, *, state_column, topics_key='topic_activity', edges,
    state_topics, cloud_states=None, topic_tags=None, reduction='umap', score_cutoff=0.25,
    n_top_cells=5000, min_node_distance=None, topic_colors=None, state_colors=None,
    ring_colors=None, cloud_colors=None, point_size=0.35, point_alpha=0.22,
    cloud_size=0.45, cloud_alpha=0.14, node_size=175, source_node_size=245,
    row_titles=None, panel_labels=None, show_legend=True, title=None, figsize=None,
    show=True, save=None, dpi=300):
    """Draw Topic Activation Potential and Repression Score regulatory maps.

    Two rows of embedding panels (TAP above, TRS below) with one column per state:
    light-grey background, state clouds, topic nodes at the median of each topic's
    top-activity cells, TAP arrows within a state and cross-state TRS T-bars.
    Store downstream Topic activity as an obs-aligned pandas DataFrame in
    ``adata.obsm[topics_key]``; ndarray inputs lack topic labels and are rejected.

    Parameters
    ----------
    data : required
        In-memory AnnData or ``sctidy_object``.
    state_column : required
        Existing ``obs`` column with string or string-categorical state labels.
    topics_key : default 'topic_activity'
        Key in ``obsm`` holding an ``obs``-aligned pandas DataFrame of finite real topic activities
        with unique non-empty string columns.
    edges : required
        ``pandas.DataFrame`` with columns ``source_topic``, ``target_topic``, ``sig_TAP``,
        ``TAP_scaled``, ``sig_TRS``, ``TRS_scaled``: known topic names, no duplicate pairs, binary
        ``sig_*`` flags and finite real scores.
    state_topics : required
        Non-empty mapping from observed state labels to ordered topic lists; topics must be
        disjoint across states.
    cloud_states : default None
        Optional mapping from states to observed label lists drawn as the per-panel cloud; defaults
        to the state's own cells.
    topic_tags : default None
        Optional mapping from topic to ``{label: colour}`` or a sequence of ``(label, colour)``
        pairs; labels must be unique per topic.
    reduction : default 'umap'
        Embedding name resolved in ``obsm`` (``'umap'`` reads ``obsm['X_umap']``; ndarray, sparse
        or index-aligned DataFrame).
    score_cutoff : default 0.25
        Finite real cutoff in [0, 1); edges must exceed it and the width scale is ``(score -
        cutoff) / (1 - cutoff)``.
    n_top_cells : default 5000
        Positive integer number of top-activity cells whose median defines each topic node.
    min_node_distance : default None
        Non-negative finite minimum node separation in embedding units; ``None`` uses 5% of the
        smaller padded axis span.
    topic_colors : default None
        Optional mapping from topic name to Matplotlib colour; defaults fill topics in state order
        then unassigned topics from ``TOPIC_REGULATORY_PALETTE``.
    state_colors : default None
        Optional mapping from state to Matplotlib colour (at most 4 states with defaults); also
        derives ring and cloud shades when those are omitted.
    ring_colors : default None
        Optional mapping from state to source-node ring colour; ``None`` uses
        ``TOPIC_REGULATORY_RING_COLORS`` or a darkened ``state_colors``.
    cloud_colors : default None
        Optional mapping from state to cloud colour; ``None`` uses
        ``TOPIC_REGULATORY_CLOUD_COLORS`` or a lightened ``state_colors``.
    point_size : default 0.35
        Positive finite background point size.
    point_alpha : default 0.22
        Background point alpha in [0, 1].
    cloud_size : default 0.45
        Positive finite cloud point size.
    cloud_alpha : default 0.14
        Cloud point alpha in [0, 1].
    node_size : default 175
        Positive finite marker size of non-source topic nodes.
    source_node_size : default 245
        Positive finite marker size of source-state topic nodes.
    row_titles : default None
        Two strings (an empty or ``None`` entry hides that title); ``None`` uses the TAP and TRS
        titles.
    panel_labels : default None
        Two strings such as ``('b', 'd')`` drawn at the upper left of each row.
    show_legend : default True
        Bool; draw the nested per-state topic legend below the panels.
    title : default None
        Optional figure title string.
    figsize : default None
        Positive finite ``(width, height)`` tuple in inches; ``None`` keeps the (14.5, 8.2)
        default.
    show : default True
        Display once after optional export.
    save : default None
        Matplotlib image path (PNG, PDF, SVG) or ``None`` to skip export.
    dpi : default 300
        Positive finite export resolution in dots per inch.

    Returns
    -------
    Matplotlib ``Figure`` (ends the chain).

    Examples
    --------
    >>> from sctidy.plotting.topic_regulatory_map import plot_topic_regulatory_map
    >>> fig = plot_topic_regulatory_map(adata, state_column='cell_state', topics_key='topic_activity',
    ...                                 edges=edges, state_topics=groups, cloud_states=clouds,
    ...                                 topic_tags=tags, panel_labels=('b', 'd'),
    ...                                 show=False, save='topic_regulatory_map.png')
    >>> fig = obj.plot_topic_regulatory_map(state_column='cell_state', edges=edges, state_topics=groups, show=False)
    """
    from sctidy.plotting.visualization import _start
    _start(data)
    if not isinstance(state_column,str) or state_column not in data.obs: raise ValueError('state_column must name an obs column')
    st=data.obs[state_column]
    if isinstance(st.dtype,pd.CategoricalDtype):
        if any(not isinstance(x,str) for x in st.cat.categories): raise ValueError('state labels must be strings')
    elif not (pd.api.types.is_object_dtype(st.dtype) or isinstance(st.dtype,pd.StringDtype)) or any(not isinstance(x,str) for x in st.dropna()): raise ValueError('state labels must be strings')
    if not isinstance(topics_key,str) or topics_key not in data.obsm: raise ValueError('topics_key missing from obsm')
    mat=data.obsm[topics_key]
    if not isinstance(mat,pd.DataFrame) or not mat.index.equals(data.obs_names): raise ValueError('topic activity must be aligned DataFrame')
    topics=list(mat.columns)
    if not topics or any(not isinstance(x,str) or not x for x in topics) or len(set(topics))!=len(topics): raise ValueError('topic columns must be unique nonempty strings')
    a=_real_values(mat,'topic activity')
    need=['source_topic','target_topic','sig_TAP','TAP_scaled','sig_TRS','TRS_scaled']
    if not isinstance(edges,pd.DataFrame): raise TypeError('edges must be a DataFrame')
    if any(x not in edges for x in need): raise ValueError('edges missing required columns')
    e=edges.loc[:,need].copy()
    if not e.source_topic.isin(topics).all() or not e.target_topic.isin(topics).all(): raise ValueError('edge topic unknown')
    if e.duplicated(['source_topic','target_topic']).any(): raise ValueError('duplicate edges')
    for c in ('sig_TAP','sig_TRS'):
        if not e[c].isin([0,1,False,True]).all(): raise ValueError(f'{c} must be binary')
    for c in ('TAP_scaled','TRS_scaled'):
        if len(e): _real_values(e[[c]],c)
    if not isinstance(state_topics,Mapping) or not state_topics: raise ValueError('state_topics required')
    states=list(state_topics); observed=set(st.dropna())
    if any(s not in observed for s in states): raise ValueError('state topic key not observed')
    if cloud_states is not None:
        if not isinstance(cloud_states, Mapping): raise TypeError('cloud_states must be a mapping')
        if any(k not in states for k in cloud_states): raise ValueError('cloud_states keys must belong to state_topics')
        for k, labels in cloud_states.items():
            if isinstance(labels, str) or not isinstance(labels, (list, tuple)) or any(x not in observed for x in labels): raise ValueError('invalid cloud_states labels')
    normalized_topic_tags = {}
    if topic_tags is not None:
        if not isinstance(topic_tags, Mapping):
            raise TypeError('topic_tags must be a mapping')
        for topic, tags in topic_tags.items():
            if topic not in topics:
                raise ValueError('unknown topic in topic_tags')
            if isinstance(tags, Mapping):
                items = list(tags.items())
            elif isinstance(tags, (list, tuple)):
                items = list(tags)
            else:
                raise ValueError('topic tags must be a mapping or sequence of pairs')
            normalized = []
            labels = set()
            for item in items:
                if (not isinstance(item, (list, tuple)) or len(item) != 2
                        or not isinstance(item[0], str) or not item[0]
                        or not is_color_like(item[1])):
                    raise ValueError('invalid topic_tags')
                label, color = item
                if label in labels:
                    raise ValueError('topic tag labels must be unique')
                labels.add(label)
                normalized.append((label, color))
            normalized_topic_tags[topic] = normalized
    assigned=[]
    for s,ts in state_topics.items():
        if not isinstance(ts,(list,tuple)) or not ts or any(t not in topics for t in ts): raise ValueError('invalid topic list')
        assigned += list(ts)
    if len(set(assigned))!=len(assigned): raise ValueError('topics overlap')
    cutoff=_real(score_cutoff,'score_cutoff')
    if not 0<=cutoff<1: raise ValueError('score_cutoff outside [0,1)')
    if isinstance(n_top_cells,(bool,np.bool_)) or not isinstance(n_top_cells,numbers.Integral) or n_top_cells<1: raise ValueError('n_top_cells must be positive integer')
    for n,v in [('point_size',point_size),('cloud_size',cloud_size),('node_size',node_size),('source_node_size',source_node_size),('dpi',dpi)]: _real(v,n,True)
    for n,v in [('point_alpha',point_alpha),('cloud_alpha',cloud_alpha)]:
        if not 0<=_real(v,n)<=1: raise ValueError(f'{n} outside [0,1]')
    if row_titles is not None and (not isinstance(row_titles,(list,tuple)) or len(row_titles)!=2 or any(x is not None and not isinstance(x,str) for x in row_titles)): raise ValueError('row_titles must be two strings or None')
    if panel_labels is not None and (not isinstance(panel_labels,(list,tuple)) or len(panel_labels)!=2 or any(not isinstance(x,str) for x in panel_labels)): raise ValueError('panel_labels must be two strings')
    if title is not None and not isinstance(title,str): raise ValueError('title must be string')
    if save is not None:
        from os import fspath
        try: save=fspath(save)
        except TypeError: raise ValueError('save must be a path') from None
        if not isinstance(save,str) or not save.strip() or '\x00' in save: raise ValueError('save must be a path')
    if figsize is None: figsize=(14.5,8.2)
    if isinstance(figsize,(str,bytes)) or not hasattr(figsize,'__len__') or len(figsize)!=2: raise ValueError('figsize invalid')
    figsize=tuple(_real(x,'figsize',True) for x in figsize)
    from sctidy.plotting.embedding_plotting import _embedding_xy
    xy,_dim_names=_embedding_xy(data,reduction)
    finite=np.isfinite(xy).all(axis=1)
    if not finite.any(): raise ValueError('no finite coordinates')
    vals=a; pos={}
    for j,t in enumerate(topics):
        ok=finite & np.isfinite(vals[:,j]); ids=np.flatnonzero(ok)
        if not len(ids): raise ValueError(f'no centroid for {t}')
        ids=ids[np.argsort(-vals[ids,j],kind='stable')[:int(n_top_cells)]]
        pos[t]=np.median(xy[ids],axis=0)
    ordered=sorted(topics)
    topic_order=[t for stt in states for t in state_topics[stt]] + sorted(set(topics)-set(assigned))
    sc=_colors(topic_colors,topic_order,TP,'topic_colors')
    statec=_colors(state_colors,states,SP,'state_colors',limit=4)
    ring_default={s:_mix(statec[s],'black',.5) for s in states} if state_colors is not None else None
    cloud_default={s:_mix(statec[s],'white',.4) for s in states} if state_colors is not None else None
    ring=_colors(ring_colors,states,RP,'ring_colors',derived=ring_default,limit=4)
    cloud=_colors(cloud_colors,states,CP,'cloud_colors',derived=cloud_default,limit=4)
    lo=np.percentile(xy[finite],.3,axis=0); hi=np.percentile(xy[finite],99.7,axis=0); span=hi-lo
    if not (span>0).any(): span=np.array([1.,1.])
    floor=.05*float(np.max(span)); span=np.where(span>floor,span,floor)
    xlim=(lo[0]-.08*span[0],hi[0]+.08*span[0]); ylim=(lo[1]-.1*span[1],hi[1]+.1*span[1])
    dist=min_node_distance if min_node_distance is not None else .05*min(xlim[1]-xlim[0],ylim[1]-ylim[0]); dist=_real(dist,'min_node_distance')
    if dist<0: raise ValueError('min_node_distance must be nonnegative')
    if dist:
        for _ in range(40):
            for i,u in enumerate(ordered):
                for v in ordered[i+1:]:
                    d=np.linalg.norm(pos[v]-pos[u])
                    if 1e-6<d<dist:
                        shift=(pos[v]-pos[u])/d*(dist-d)*.25; pos[u]-=shift; pos[v]+=shift
    fig=None
    try:
        fig,axes=plt.subplots(2,len(states),figsize=figsize,squeeze=False)
        max_tag_depth = max((len(normalized_topic_tags.get(t, [])) for t in topics), default=0)
        legend_height = .105 + .16 * max(0, max_tag_depth - 2) if show_legend else 0
        legend_bottom = .018
        main_bottom = max(.14, legend_bottom + legend_height + .015) if show_legend else .06
        if main_bottom >= .85: raise ValueError('too many topic tag layers for figure layout')
        fig.patch.set_facecolor('white'); fig.subplots_adjust(left=.04,right=.98,top=.92,bottom=main_bottom,wspace=.04,hspace=.12)
        center=np.array([(xlim[0]+xlim[1])/2,(ylim[0]+ylim[1])/2])
        for c,s in enumerate(states):
            cloudset=(cloud_states or {}).get(s,[s])
            mask=st.isin(cloudset).to_numpy() & finite
            src=set(state_topics[s])
            for r in range(2):
                ax=axes[r,c]; ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect('equal',adjustable='box'); ax.axis('off')
                ax.scatter(*xy[finite].T,c='#E8E8E8',s=point_size,alpha=point_alpha,linewidths=0,rasterized=True,zorder=1)
                ax.scatter(*xy[mask].T,c=cloud[s],s=cloud_size,alpha=cloud_alpha,linewidths=0,rasterized=True,zorder=2)
                col='TAP_scaled' if r==0 else 'TRS_scaled'; sig='sig_TAP' if r==0 else 'sig_TRS'
                sub=e[e.source_topic.isin(src)&(e[sig]==1)&(e[col]>cutoff)]
                sub=sub[sub.source_topic!=sub.target_topic] if r==0 else sub[~sub.target_topic.isin(src)]
                sub=sub.sort_values(col,kind='stable'); pairs=set(zip(sub.source_topic,sub.target_topic))
                for _,row in sub.iterrows():
                    u,v=row.source_topic,row.target_topic; p1,p2=pos[u],pos[v]; vec=p2-p1; mid=(p1+p2)/2
                    cross=vec[0]*(center[1]-mid[1])-vec[1]*(center[0]-mid[0]); rad=.26 if (v,u) in pairs else (.22 if cross>=0 else -.22)
                    w=np.clip((row[col]-cutoff)/(1-cutoff),0,1)
                    patch=FancyArrowPatch(p1,p2,connectionstyle=f'arc3,rad={rad:.2f}',arrowstyle='-|>,head_length=0.50,head_width=0.30' if r==0 else '|-|,widthA=0.0,widthB=0.38',mutation_scale=(9+6*w if r==0 else 10.5+3.5*w),linewidth=1+3.2*w,color=sc[u],alpha=.88,shrinkA=12.5,shrinkB=12.5 if r==0 else 11.5,zorder=4); ax.add_patch(patch)
                for t in ordered:
                    is_src=t in src; ax.scatter([*pos[t][:1]],[pos[t][1]],s=source_node_size if is_src else node_size,color=sc[t],edgecolors=ring[s] if is_src else 'white',linewidths=1.5 if is_src else .7,zorder=6 if is_src else 5); ax.text(*pos[t],t,color='white',fontsize=8 if is_src else 7.2,fontweight='bold',ha='center',va='center',zorder=7)
        if panel_labels:
            for r,label in enumerate(panel_labels):
                if label: fig.text(.015,axes[r,0].get_position().y1+.025,label,fontsize=16,fontweight='bold',va='top')
        if row_titles is None: row_titles=('TAP (Topic Activation Potential)','TRS (Topic Repression Score)')
        for r,label in enumerate(row_titles):
            if label:
                boxes=[axes[r,c].get_position() for c in range(len(states))]
                fig.text((boxes[0].x0+boxes[-1].x1)/2, axes[r,0].get_position().y1+.015,label,ha='center',va='bottom',fontsize=12,fontweight='bold')
        if title: fig.suptitle(title)
        if show_legend:
            for c,s in enumerate(states):
                p=axes[1,c].get_position(); ax=fig.add_axes([p.x0+.01,legend_bottom,p.width-.02,legend_height]); ax.set_xlim(0,1); ax.set_ylim(min(0.,.33-.16*max_tag_depth-.08),1); ax.axis('off'); ax.text(.5,.96,s,ha='center',va='top',fontweight='bold',fontsize=10,color=statec[s])
                ts=state_topics[s]; bw=min(.98,.20*len(ts)+.06); bh=.34; x0=(1-bw)/2
                ax.add_patch(FancyBboxPatch((x0,.39),bw,bh,boxstyle='round,pad=0.02,rounding_size=0.06',facecolor='white',edgecolor=statec[s],linewidth=1.8))
                step=bw/len(ts)
                for j,t in enumerate(ts):
                    x=x0+step*(j+.5); ax.scatter([x],[.56],s=260,color=sc[t],edgecolors='white',linewidths=.7,zorder=3); ax.text(x,.56,t,ha='center',va='center',color='white',fontsize=8.5,fontweight='bold',zorder=4)
                    items = normalized_topic_tags.get(t, [])
                    for k, (label, color) in enumerate(items):
                        pad=k*.018; ax.add_patch(FancyBboxPatch((x-step*.42-pad,.42-pad),step*.84+2*pad,.29+2*pad,boxstyle='round,pad=0.01,rounding_size=0.05',fill=False,edgecolor=color,linewidth=1.25,zorder=5+k)); ax.text(x,.33-.16*k,label,ha='center',va='top',fontsize=7.5,fontweight='bold',color=color)
        if save is not None: fig.savefig(save,dpi=dpi)
        if show: plt.show()
        return fig
    except Exception:
        if fig is not None: plt.close(fig)
        raise
