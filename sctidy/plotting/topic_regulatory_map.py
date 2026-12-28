"""Nature Fig. 4b/4d-inspired Topic regulatory map; the palette is reusable project-wide."""
import numbers
from collections.abc import Mapping

import numpy as np
import pandas as pd
from matplotlib.colors import is_color_like, to_rgb

from sctidy._utils.checks import _real
from sctidy.core._boundary import sctidy_io
from sctidy.core._threads import single_threaded
from sctidy.core._api_utils import accepts_sctidy_object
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
    One plotnine ``ggplot`` that accepts ``+ theme(...)`` (ends the chain): a facet grid with rows
    TAP, TRS and, with ``show_legend``, the topic legend. Curved arrows, T-bars and rounded legend
    boxes have no plotnine geom, so private layers draw them with Matplotlib patches.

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
    max_tag_depth = max((len(normalized_topic_tags.get(t, [])) for t in topics), default=0)
    legend_height = .105 + .16 * max(0, max_tag_depth - 2) if show_legend else 0
    main_bottom = max(.14, .033 + legend_height) if show_legend else .06
    if main_bottom >= .85: raise ValueError('too many topic tag layers for figure layout')
    from sctidy.plotting._plotnine_compat import _plot_output_options
    finish = _plot_output_options(title or None, True, 'none', figsize, show, save, dpi, add_title=True)
    arrows, nodes = _edges_and_nodes(e, states, state_topics, ordered, pos, cutoff, sc, ring,
                                     center=((xlim[0]+xlim[1])/2, (ylim[0]+ylim[1])/2))
    clouds = {s: xy[st.isin((cloud_states or {}).get(s, [s])).to_numpy() & finite] for s in states}
    if row_titles is None:
        row_titles = ('TAP (Topic Activation Potential)', 'TRS (Topic Repression Score)')
    plot = _map_layers(
        states, xy[finite], clouds, cloud, arrows, nodes, xlim, ylim, row_titles, panel_labels,
        background=dict(area=point_size, alpha=point_alpha),
        cloud_style=dict(area=cloud_size, alpha=cloud_alpha),
        areas=(node_size, source_node_size))
    ratios = [1, 1]
    if show_legend:
        ratios.append(legend_height / ((.92 - main_bottom) / 2.12))
        plot = _add_topic_legend(plot, states, state_topics, normalized_topic_tags, sc, statec,
                                 max_tag_depth, xlim, ylim)
    from plotnine import (coord_cartesian, element_blank, element_rect, element_text, facet_grid,
                          scale_color_identity, scale_fill_identity, theme, theme_void)
    plot = (plot + scale_color_identity() + scale_fill_identity()
            + coord_cartesian(xlim=xlim, ylim=ylim, expand=False)
            + facet_grid('row', 'state', space={'x': [1] * len(states), 'y': ratios})
            + theme_void()
            + theme(figure_size=figsize, strip_text=element_blank(), strip_background=element_blank(),
                    plot_background=element_rect(fill='white', color='none'),
                    # Room for the row headings, which sit above the panels.
                    plot_title=element_text(size=12, ha='center', margin=dict(b=26, units='pt')),
                    plot_margin_left=.04, plot_margin_right=.02,
                    plot_margin_top=.02 if title else .05, plot_margin_bottom=.01,
                    panel_spacing_x=.01, panel_spacing_y=.03))
    return finish(plot)


def _edges_and_nodes(e, states, state_topics, ordered, pos, cutoff, colors, ring, *, center):
    """Arrow and node tables of every (row, state) panel, in drawing order."""
    from sctidy.plotting._patch_geoms import hex_color
    arrows, nodes = [], []
    for s in states:
        src = set(state_topics[s])
        for r, (kind, sig, col) in enumerate((('TAP', 'sig_TAP', 'TAP_scaled'),
                                              ('TRS', 'sig_TRS', 'TRS_scaled'))):
            sub = e[e.source_topic.isin(src) & (e[sig] == 1) & (e[col] > cutoff)]
            sub = (sub[sub.source_topic != sub.target_topic] if r == 0
                   else sub[~sub.target_topic.isin(src)])
            sub = sub.sort_values(col, kind='stable')
            pairs = set(zip(sub.source_topic, sub.target_topic))
            for u, v, score in zip(sub.source_topic, sub.target_topic, sub[col]):
                p1, p2 = pos[u], pos[v]
                vec, mid = p2 - p1, (p1 + p2) / 2
                cross = vec[0] * (center[1] - mid[1]) - vec[1] * (center[0] - mid[0])
                rad = .26 if (v, u) in pairs else (.22 if cross >= 0 else -.22)
                w = float(np.clip((score - cutoff) / (1 - cutoff), 0, 1))
                arrows.append(dict(row=kind, state=s, x=p1[0], y=p1[1], xend=p2[0], yend=p2[1],
                                   rad=rad, linewidth=1 + 3.2 * w, color=hex_color(colors[u]),
                                   head=9 + 6 * w if r == 0 else 10.5 + 3.5 * w))
            nodes += [dict(row=kind, state=s, x=pos[t][0], y=pos[t][1], label=t, source=t in src,
                           fill=hex_color(colors[t]),
                           color=hex_color(ring[s]) if t in src else 'white') for t in ordered]
    return pd.DataFrame(arrows), pd.DataFrame(nodes)


def _map_layers(states, points, clouds, cloud_colors, arrows, nodes, xlim, ylim, row_titles,
                panel_labels, *, background, cloud_style, areas):
    from plotnine import aes, geom_point, geom_text, ggplot
    from sctidy.plotting._patch_geoms import (geom_arc_arrow, geom_equal_aspect, geom_row_heading,
                                              hex_color, marker)
    kinds = ('TAP', 'TRS')

    def table(frame):
        """Facet columns in a fixed order; a missing facet column repeats the layer."""
        frame = frame.copy()
        frame['row'] = pd.Categorical(frame['row'], [*kinds, 'legend'])
        if 'state' in frame:
            frame['state'] = pd.Categorical(frame['state'], states)
        return frame

    def cells(xy, **columns):
        return pd.concat([pd.DataFrame(dict(x=xy[:, 0], y=xy[:, 1], row=kind, **columns))
                          for kind in kinds], ignore_index=True)

    grid = table(pd.DataFrame([dict(row=kind, state=s, x=xlim[0], y=ylim[0])
                               for kind in kinds for s in states]))
    plot = (ggplot(grid, aes('x', 'y')) + geom_equal_aspect()
            + geom_point(data=table(cells(points)), color='#E8E8E8', alpha=background['alpha'],
                         raster=True, **marker(background['area'])))
    for s in states:
        if len(clouds[s]):
            plot = plot + geom_point(data=table(cells(clouds[s], state=s)), raster=True,
                                     color=hex_color(cloud_colors[s]), alpha=cloud_style['alpha'],
                                     **marker(cloud_style['area']))
    styles = {'TAP': ('-|>,head_length=0.50,head_width=0.30', (12.5, 12.5)),
              'TRS': ('|-|,widthA=0.0,widthB=0.38', (12.5, 11.5))}
    for kind, (style, shrink) in styles.items():
        part = arrows[arrows['row'] == kind] if len(arrows) else arrows
        if len(part):
            plot = plot + geom_arc_arrow(
                aes(xend='xend', yend='yend', rad='rad', linewidth='linewidth', head='head',
                    color='color'), data=table(part), arrowstyle=style, shrink=shrink, alpha=.88)
    for source, area, width in ((False, areas[0], .7), (True, areas[1], 1.5)):
        part = nodes[nodes['source'] == source]
        if len(part):
            plot = plot + geom_point(aes(fill='fill', color='color', group=1), data=table(part),
                                     **marker(area, width))
    for source, size in ((False, 7.2), (True, 8)):
        part = nodes[nodes['source'] == source]
        if len(part):
            plot = plot + geom_text(aes(label='label'), data=table(part), color='white',
                                    size=size, fontweight='bold')
    for labels, style in ((row_titles, dict(figure_x=.51, fontsize=12)),
                          (panel_labels or (), dict(figure_x=.015, fontsize=16, ha='left'))):
        rows = [dict(row=kind, state=states[0], x=xlim[0], y=ylim[1], label=label)
                for kind, label in zip(kinds, labels) if label]
        if rows:
            plot = plot + geom_row_heading(aes(label='label'), data=table(pd.DataFrame(rows)),
                                           **style)
    return plot


def _add_topic_legend(plot, states, state_topics, tags, colors, state_colors, depth, xlim, ylim):
    """Legend row: positions are designed in [0, 1] x [low, 1] and mapped to the panel limits."""
    from plotnine import aes, geom_point, geom_text
    from sctidy.plotting._patch_geoms import geom_round_box, hex_color, marker
    low = min(0., .33 - .16 * depth - .08)
    sx, sy = xlim[1] - xlim[0], (ylim[1] - ylim[0]) / (1 - low)
    boxes, points, names, labels = [], [], [], []

    def box(s, x, y, w, h, pad, rounding, color, fill, width):
        boxes.append(dict(state=s, xmin=xlim[0] + x * sx, xmax=xlim[0] + (x + w) * sx,
                          ymin=ylim[0] + (y - low) * sy, ymax=ylim[0] + (y + h - low) * sy,
                          pad=pad * sx, rounding=rounding * sx, aspect=sy / sx,
                          color=hex_color(color), fill=fill, linewidth=width))

    def at(s, x, y, **columns):
        return dict(state=s, x=xlim[0] + x * sx, y=ylim[0] + (y - low) * sy, **columns)

    for s in states:
        names.append(at(s, .5, .96, label=s, color=hex_color(state_colors[s])))
        topics = state_topics[s]
        width = min(.98, .20 * len(topics) + .06)
        left, step = (1 - width) / 2, width / len(topics)
        box(s, left, .39, width, .34, .02, .06, state_colors[s], 'white', 1.8)
        for j, t in enumerate(topics):
            x = left + step * (j + .5)
            points.append(at(s, x, .56, label=t, fill=hex_color(colors[t])))
            for k, (label, color) in enumerate(tags.get(t, [])):
                pad = k * .018
                box(s, x - step * .42 - pad, .42 - pad, step * .84 + 2 * pad, .29 + 2 * pad,
                    .01, .05, color, 'none', 1.25)
                labels.append(at(s, x, .33 - .16 * k, label=label, color=hex_color(color)))

    def table(rows):
        frame = pd.DataFrame(rows)
        frame['row'] = pd.Categorical(['legend'] * len(frame), ['TAP', 'TRS', 'legend'])
        frame['state'] = pd.Categorical(frame['state'], states)
        return frame

    points = table(points)
    plot = (plot + geom_round_box(aes(xmin='xmin', xmax='xmax', ymin='ymin', ymax='ymax', pad='pad',
                                      rounding='rounding', aspect='aspect', color='color',
                                      fill='fill', linewidth='linewidth'),
                                  data=table(boxes), inherit_aes=False)
            + geom_point(aes(fill='fill', group=1), data=points, color='white', **marker(260, .7))
            + geom_text(aes(label='label'), data=points, color='white', size=8.5,
                        fontweight='bold')
            + geom_text(aes(label='label', color='color'), data=table(names), va='top', size=10,
                        fontweight='bold'))
    if labels:
        plot = plot + geom_text(aes(label='label', color='color'), data=table(labels), va='top',
                                size=7.5, fontweight='bold')
    return plot
