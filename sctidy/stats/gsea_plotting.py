"""Three-panel ranked GSEA display using explicit curve data and exact gene IDs."""
import numbers
from collections.abc import Mapping
import warnings
import numpy as np
import pandas as pd
from sctidy._utils.tidy_table import _table_ids as _ids, _real_values as _numeric
from sctidy.stats.overrepresentation import _gene_sets
from sctidy.core._species import check_species
from sctidy._utils.paths import SKIP_PACKAGE_FRAMES
from sctidy.core._threads import single_threaded
from sctidy.core._api_utils import renamed_column_error, RETIRED_ENRICHMENT_COLUMNS
from sctidy.core.plot_data import _plot_data_decorator as plot_data


@plot_data
@single_threaded
def prepare_preranked_gsea_curve(ranking, *, gene_sets, gene_set_id, weight=1.0,
                                  gsea_result=None, result_format='gseapy'):
    """Return a full-ranking curve, optionally binding external table statistics.

    No permutations or significance estimates are computed here. Use the exact
    original ranking, gene sets and weight. Stable ties keep input order.
    Explicit result_format selects GSEApy res2d or a clusterProfiler-style plain
    DataFrame, never an R S4 object. Only the exact selected row is validated.
    Result ES must match curve ES (rtol=1e-7, atol=1e-9); this consistency check
    cannot certify identical full rankings or the external inference process.

    Parameters
    ----------
    ranking : required
        pandas Series of finite scores indexed by gene ID, with at least two genes; use the exact
        original ranking.
    gene_sets : required
        Mapping of term to gene IDs, or a local GMT file path.
    gene_set_id : required
        Exact ID of one pathway in ``gene_sets``; it must match some, but not all, ranked genes.
    weight : default 1.0
        Finite nonnegative exponent applied to absolute ranking scores.
    gsea_result : default None
        Optional DataFrame of GSEA results; the single row for ``gene_set_id`` supplies ES, NES,
        p-value and FDR.
    result_format : default 'gseapy'
        ``'gseapy'`` (columns ``Term``, ``ES``, ``NES``, ``NOM p-val``, ``FDR q-val``) or
        ``'clusterprofiler'`` (``run_fgsea_gsea`` columns ``term_id``, ``enrichment_score``,
        ``nes``, ``p_value``, ``adjusted_p_value``, plus ``term_description`` if present).

    Returns
    -------
    DataFrame with ``gene_id``, ``rank``, ``rank_metric``, ``running_es`` and ``is_hit`` over the
    full ranking. ``attrs`` holds ``gene_set_id``, ``weight``, ``es``, ``backend`` and ``nperm=0``.
    When ``gsea_result`` is given, ``attrs`` also holds ``nes``, ``p_value``, ``fdr``, optionally
    ``description``, and ``statistics_source``. For a user call it is a ``sctidy_plot_dict`` or
    ``sctidy_plot_table`` (see ``sctidy.core.plot_data``) with its plot functions as methods.

    Examples
    --------
    >>> from sctidy.stats.gsea_plotting import prepare_preranked_gsea_curve
    >>> curve = prepare_preranked_gsea_curve(ranks, gene_sets=gene_sets, gene_set_id='HALLMARK_INTERFERON_ALPHA_RESPONSE', gsea_result=gsea_res, result_format='clusterprofiler')
    """
    if not isinstance(result_format, str) or result_format not in ('gseapy', 'clusterprofiler'):
        raise ValueError("result_format must be exactly 'gseapy' or 'clusterprofiler'")
    statistics = None
    if gsea_result is not None:
        statistics = _result_statistics(gsea_result, result_format, gene_set_id)
    if not isinstance(ranking, pd.Series) or len(ranking) < 2:
        raise ValueError('ranking must be a Series of at least two named genes')
    ids = _ids(ranking.index, 'ranking IDs')
    values = _numeric(ranking, 'ranking')
    if not np.isfinite(values).all():
        raise ValueError('ranking must contain only finite scores')
    if isinstance(weight, (bool, np.bool_)) or not isinstance(weight, numbers.Real) or not np.isfinite(weight) or weight < 0:
        raise ValueError('weight must be finite and nonnegative')
    if not isinstance(gene_set_id, str) or not gene_set_id.strip():
        raise ValueError('gene_set_id must be one exact pathway ID')
    sets = _gene_sets(gene_sets)
    if gene_set_id not in sets:
        raise ValueError('gene_set_id is absent from gene_sets')
    ordered = pd.Series(values, index=ids).sort_values(ascending=False, kind='stable')
    hits = ordered.index.isin(sets[gene_set_id])
    if not 0 < hits.sum() < len(ordered):
        raise ValueError('pathway must match some but not all ranked genes')
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        powered = np.abs(ordered.to_numpy()) ** weight
        hit_sum = powered[hits].sum()
    if not np.isfinite(powered).all() or not np.isfinite(hit_sum) or hit_sum <= 0 or ((ordered.to_numpy() != 0) & (powered == 0)).any():
        raise ValueError('unsafe or zero powered hit weight')
    if ordered.duplicated().any():
        warnings.warn('Tied ranking scores retain original order', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    from gseapy.gse import prerank_rs
    result = prerank_rs(ordered.index.tolist(), ordered.tolist(),
                        {gene_set_id: [x for x in ordered.index[hits]]},
                        float(weight), 1, len(ordered)-1, 0, 1, 42)
    trace = result.summaries[0]
    frame = pd.DataFrame({'gene_id': ordered.index.tolist(),
                          'rank': np.arange(1, len(ordered)+1),
                          'rank_metric': ordered.to_numpy(copy=True),
                          'running_es': list(trace.run_es), 'is_hit': hits})
    # nperm=0 returns placeholder significance fields; deliberately omit them.
    frame.attrs.update(gene_set_id=gene_set_id, weight=float(weight),
                       es=float(trace.es), backend='gseapy.gse.prerank_rs', nperm=0)
    if statistics is not None:
        if not np.isclose(statistics['es'], frame.attrs['es'], rtol=1e-7, atol=1e-9):
            raise ValueError('gsea_result ES does not match curve ES; use the same ranking, gene sets and weight')
        frame.attrs.update({key: value for key, value in statistics.items() if key != 'es'})
        frame.attrs['statistics_source'] = {
            'result_format': result_format,
            'schema': ('Term', 'ES', 'NES', 'NOM p-val', 'FDR q-val')
                      if result_format == 'gseapy' else
                      ('term_id', 'enrichment_score', 'nes', 'p_value', 'adjusted_p_value'),
            'source': 'caller-supplied result table; inference provenance not verified',
            'es_check': {'rtol': 1e-7, 'atol': 1e-9},
        }
    return frame


def _result_statistics(table, result_format, gene_set_id):
    """Extract scalar statistics without coercion, mutation or table retention."""
    if not isinstance(table, pd.DataFrame) or not table.columns.is_unique:
        raise ValueError('gsea_result must be a DataFrame with unique columns')
    if not isinstance(gene_set_id, str) or not gene_set_id.strip():
        raise ValueError('gene_set_id must be one exact pathway ID')
    columns = (('Term', 'ES', 'NES', 'NOM p-val', 'FDR q-val')
               if result_format == 'gseapy' else
               ('term_id', 'enrichment_score', 'nes', 'p_value', 'adjusted_p_value'))
    missing = [col for col in columns if col not in table.columns]
    if missing:
        # Old spellings are not aliases; name the canonical column instead.
        hints = []
        if result_format != 'gseapy':
            hints = [f'column {old!r} was renamed to {new!r} (tables exported from R keep the old '
                     'name; rename it explicitly)'
                     for old, new in RETIRED_ENRICHMENT_COLUMNS.items()
                     if new in missing and old in table.columns]
        errors = [renamed_column_error(col, where='gsea_result') for col in table.columns]
        hints += [str(e) for e in errors if e is not None and any(repr(m) in str(e) for m in missing)]
        raise ValueError('gsea_result missing required columns: ' + ', '.join(missing)
                         + ''.join('; ' + h for h in hints))
    # No ID normalization, index fallback or validation of unrelated rows.
    matched = table[columns[0]].map(lambda value: isinstance(value, str) and value == gene_set_id)
    if int(matched.sum()) != 1:
        raise ValueError('gsea_result must contain exactly one row for gene_set_id (absent or duplicate ID)')
    row = table.loc[matched].iloc[0]
    stats = {}
    # External curve keys use the scTidy statistic names, not R's pvalue/p.adjust.
    for key, column in zip(('es', 'nes', 'p_value', 'fdr'), columns[1:]):
        value = row[column]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value):
            raise ValueError(f'gsea_result {column} must be a finite real statistic, not bool')
        if key in ('p_value', 'fdr') and not 0 <= value <= 1:
            raise ValueError(f'gsea_result {column} must be between 0 and 1')
        stats[key] = float(value)
    if result_format == 'clusterprofiler' and 'term_description' in table.columns:
        description = row['term_description']
        if not isinstance(description, str) or not description.strip():
            raise ValueError('gsea_result term_description must be a nonblank string when supplied')
        stats['description'] = description
    return stats


_PT = 72.27 / 25.4            # ggplot2 .pt: text size in mm -> points
_ES_COLOUR = '#2a78d6'        # R wrapper: gseaplot2(color = "#2a78d6")
_GREY = '#BEBEBE'             # R colour "grey" (segment colour in gseaplot2)
_GREY92 = '#EBEBEB'           # R colour "grey92" (gseaplot2 x grid lines)


def _format_p(value):
    """R wrapper format_p: '< 0.001' below 0.001, else formatC(digits = 3, format = 'f')."""
    return '< 0.001' if value < 0.001 else f'{value:.3f}'


def _symbol_ids(symbol_map, gene_symbol):
    """Validate a caller SYMBOL -> ENTREZID mapping (mapIds multiVals='list')."""
    if not isinstance(symbol_map, Mapping):
        raise TypeError('symbol_map must be a mapping of SYMBOL to ENTREZID(s)')
    if gene_symbol not in symbol_map:
        return None
    ids = symbol_map[gene_symbol]
    ids = [ids] if isinstance(ids, str) else list(ids)
    if not ids or any(not isinstance(x, str) or not x.strip() for x in ids):
        raise ValueError('symbol_map values must be nonblank ENTREZID strings')
    return ids


def _rank_band(is_hit):
    """enrichplot 2.0.0 gseaplot2 rank band.

    ``inv <- findInterval(rev(cumsum(position)), v); inv <- rev(9 - inv)``
    (the ``rev(9 - inv)`` step is new in enrichplot 2.0.0).
    """
    from sctidy.plotting._rplot_scales import R_BREWER_BLUES_5, R_BREWER_REDS_5, r_seq_length_out
    position = np.asarray(is_hit, dtype=np.int64)
    v = r_seq_length_out(1., float(position.sum()), 9)
    inv = np.searchsorted(v, np.cumsum(position)[::-1].astype(float), side='right')
    inv = (9 - inv)[::-1]
    if inv.min() == 0:
        inv = inv + 1
    colours = list(R_BREWER_BLUES_5[::-1]) + list(R_BREWER_REDS_5)
    levels, first, counts = [], [], {}
    for i, value in enumerate(inv.tolist()):
        if value not in counts:
            levels.append(value)
            first.append(i + 1)
        counts[value] = counts.get(value, 0) + 1
    xmin = np.asarray(first, dtype=float)
    return pd.DataFrame({'xmin': xmin, 'xmax': xmin + [counts[v] for v in levels],
                         'ymin': 0., 'ymax': 0.3, 'band_fill': [colours[v - 1] for v in levels]})


@single_threaded
def plot_preranked_gsea_gene(curve, *, gene_set_id, gene_id=None, gene_label=None,
                             gene_symbol=None, species=None, show_pvalue=False,
                             symbol_map=None):
    """R ``plot_preranked_gsea_gene``: three stacked gseaplot2 panels plus markers.

    ``curve`` is a full-ranking prepare_preranked_gsea_curve table (the Python
    stand-in for the gseaResult; bind the clusterProfiler table with
    ``gsea_result=..., result_format='clusterprofiler'`` for NES, adjusted p,
    p and term_description). Panels follow enrichplot::gseaplot2(subplots = 1, 2, 3,
    color = "#2a78d6") as called by the R wrapper: (1) running enrichment score
    line with the NES/FDR(/p) label, (2) pathway hit lines plus the rank colour
    band, (3) ranked-list-metric segments with red dashed gene markers.

    ``gene_symbol`` is mapped SYMBOL -> ENTREZID like AnnotationDbi::mapIds
    (multiVals = "list"): through ``symbol_map`` when supplied (a mapping of
    symbol to ENTREZID string(s), e.g. exported from org.Hs.eg.db/org.Mm.eg.db;
    a symbol absent from its keys is "not in the annotation database"), otherwise
    through the shipped offline human/mouse OrgDb snapshot (``species`` 'human'
    or 'mouse', then required; R ``organism`` 'hsa'/'mmu'). No R runtime is used.
    All ranked matches are marked, pathway members or not. ``gene_id`` (exact
    ranking ID in any namespace; mutually exclusive with ``gene_symbol``) and
    the display-only ``gene_label`` are Python extensions.

    NES/FDR come from explicit ``curve.attrs`` (``nes``, ``fdr`` or
    ``adjusted_p_value``, plus ``p_value`` when show_pvalue=True), formatted as
    in R ("%.3f"; p values below 0.001 as "< 0.001"). Old key names ``pvalue``/
    ``p_adjust`` are rejected with a rename hint. Without any statistics the label is omitted.
    Returns a plotnine vertical composition (``Stack``) of three ggplots with
    ``gene_marker`` (R attribute: gene_symbol, entrez_id, rank, statistic,
    in_pathway; None without a valid marker), ``gsea_statistics`` and
    ``gsea_stat_label`` attributes. Inputs are not modified; nothing is saved.
    Boundaries: patchwork heights c(1.5, 0.5, 1), clip = "off", margins and
    fractional hjust/vjust text placement are not reproduced (plotnine stacks
    equal heights; matplotlib alignments are left/center/right, top).

    Parameters
    ----------
    curve : required
        Full-ranking table from ``prepare_preranked_gsea_curve``.
    gene_set_id : required
        Pathway ID; must equal ``curve.attrs['gene_set_id']``.
    gene_id : default None
        Exact ranking ID to mark, in any namespace; cannot be combined with ``gene_symbol``. Python
        extension.
    gene_label : default None
        Display-only label for the marked gene; needs ``gene_id`` or ``gene_symbol``. Python
        extension.
    gene_symbol : default None
        Gene symbol mapped SYMBOL -> ENTREZID (like ``AnnotationDbi::mapIds``, ``multiVals =
        "list"``); every ranked match is marked, in the pathway or not.
    species : default None
        ``'human'`` or ``'mouse'``. Selects the shipped offline OrgDb snapshot used to map
        ``gene_symbol``; required when ``gene_symbol`` is given without ``symbol_map``, otherwise
        unused.
    show_pvalue : default False
        Bool; add ``p`` to the statistics label (requires ``curve.attrs['p_value']``).
    symbol_map : default None
        Optional mapping of symbol to ENTREZID string(s), used instead of the offline snapshot;
        requires ``gene_symbol``.

    Returns
    -------
    plotnine vertical composition (``Stack``) of three ggplots, with these attributes: -
    ``gene_marker``: DataFrame with ``gene_symbol``, ``entrez_id``, ``rank``, ``statistic`` and
    ``in_pathway``; None without a valid marker. - ``gsea_statistics`` - ``gsea_stat_label``

    Examples
    --------
    >>> from sctidy.stats.gsea_plotting import plot_preranked_gsea_gene
    >>> fig = plot_preranked_gsea_gene(curve, gene_set_id='HALLMARK_INTERFERON_ALPHA_RESPONSE', gene_symbol='ISG15', show_pvalue=True)
    """
    required = {'gene_id', 'rank', 'rank_metric', 'running_es', 'is_hit'}
    if not isinstance(curve, pd.DataFrame) or not curve.columns.is_unique or not required <= set(curve):
        raise ValueError('curve must be a prepare_preranked_gsea_curve table')
    if not isinstance(gene_set_id, str) or not gene_set_id.strip() or curve.attrs.get('gene_set_id') != gene_set_id:
        raise ValueError('gene_set_id must match the explicit curve pathway ID')
    if len(curve) < 2:
        raise ValueError('curve must contain the full ranking')
    _ids(curve.gene_id, 'gene IDs')
    for col in ('rank', 'rank_metric', 'running_es'):
        if not np.isfinite(_numeric(curve[col], col)).all():
            raise ValueError('curve values must be finite')
    if not np.array_equal(curve['rank'], np.arange(1, len(curve)+1)):
        raise ValueError('rank must be the consecutive full-ranking positions from 1')
    if not pd.api.types.is_bool_dtype(curve.is_hit) or curve.is_hit.isna().any():
        raise ValueError('is_hit must be boolean and nonmissing')
    if gene_id is not None and (not isinstance(gene_id, str) or not gene_id.strip()):
        raise ValueError('gene_id must be one nonblank exact ID')
    if gene_label is not None and ((gene_id is None and gene_symbol is None) or not isinstance(gene_label, str) or not gene_label.strip()):
        raise ValueError('gene_label requires a gene_id or gene_symbol and must be nonblank')
    if species is not None or (gene_symbol is not None and symbol_map is None):
        species = check_species(species)
    if not isinstance(show_pvalue, (bool, np.bool_)):
        raise TypeError('show_pvalue must be TRUE or FALSE (bool)')
    if gene_symbol is not None and (not isinstance(gene_symbol, str) or not gene_symbol.strip()):
        raise ValueError('gene_symbol must be None or one nonblank symbol')
    if gene_symbol is not None and gene_id is not None:
        raise ValueError('gene_id and gene_symbol are mutually exclusive')
    if symbol_map is not None and gene_symbol is None:
        raise ValueError('symbol_map requires gene_symbol')

    attrs = curve.attrs
    if 'description' in attrs and (not isinstance(attrs['description'], str) or not attrs['description'].strip()):
        raise ValueError('curve.attrs description must be a nonblank string')
    retired = {'pvalue': 'p_value', 'p_adjust': 'adjusted_p_value'}
    for old, new in retired.items():
        if old in attrs and new not in attrs:
            raise ValueError(f"curve.attrs key {old!r} was renamed to {new!r}")
    supplied = {'nes', 'fdr', 'adjusted_p_value', 'p_value'} & set(attrs)
    if show_pvalue or supplied:
        missing = []
        if 'nes' not in attrs:
            missing.append('nes')
        if not ({'fdr', 'adjusted_p_value'} & set(attrs)):
            missing.append('fdr or adjusted_p_value')
        if show_pvalue and 'p_value' not in attrs:
            missing.append('p_value')
        if missing:
            raise ValueError('curve.attrs missing required explicit statistics: ' + ', '.join(missing))
    for key in supplied:
        value = attrs[key]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not np.isfinite(value):
            raise ValueError(f'curve.attrs[{key!r}] must be a finite real statistic')
        if key != 'nes' and not 0 <= value <= 1:
            raise ValueError(f'curve.attrs[{key!r}] must be between 0 and 1')
    if {'fdr', 'adjusted_p_value'} <= supplied and attrs['fdr'] != attrs['adjusted_p_value']:
        raise ValueError('curve.attrs fdr and adjusted_p_value must agree when both are supplied')

    # ---- gene marker (R: keys check, mapIds, which(names(geneList) %in% ids))
    rows = curve.iloc[:0]
    annotation_attrs = None
    marker_name = gene_symbol
    if gene_symbol is not None:
        if symbol_map is not None:
            ids = _symbol_ids(symbol_map, gene_symbol)
            annotation_attrs = {'annotation_source': 'caller-supplied symbol_map', 'species': species}
        else:
            from sctidy.core.gene_annotation_db import convert_gene_ids
            known = convert_gene_ids([gene_symbol], species=species, from_type='SYMBOL')
            converted = convert_gene_ids(curve.gene_id.tolist(), species=species, from_type='ENTREZID')
            # Inverting ENTREZID -> SYMBOL over the ranking equals mapIds(SYMBOL ->
            # ENTREZID) restricted to ranked IDs; no namespace guessing.
            ids = (list(dict.fromkeys(converted.index[converted.gene_symbol == gene_symbol]))
                   if known.gene_symbol.notna().any() else None)
            annotation_attrs = dict(converted.attrs)
        if ids is None:
            warnings.warn(f'Gene symbol is not in the annotation database: {gene_symbol}',
                          UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
        else:
            rows = curve.loc[curve.gene_id.isin(ids)]
            if rows.empty:
                warnings.warn(f'Gene is absent from the ranked list: {gene_symbol}', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    elif gene_id is not None:
        marker_name = gene_id
        rows = curve.loc[curve.gene_id == gene_id]
        if rows.empty:
            warnings.warn(f'Gene is absent from the ranked list: {gene_id}', UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)
    gene_marker = None
    if not rows.empty:
        gene_marker = pd.DataFrame({'gene_symbol': pd.Series([gene_symbol] * len(rows), dtype=object),
                                    'entrez_id': rows.gene_id.astype(str).to_numpy(),
                                    'rank': rows['rank'].to_numpy(dtype=np.int64),
                                    'statistic': rows.rank_metric.to_numpy(dtype=float),
                                    'in_pathway': rows.is_hit.to_numpy(dtype=bool)})
        if annotation_attrs is not None:
            gene_marker.attrs.update(annotation_attrs)
        if len(rows) > 1:
            warnings.warn('Symbol maps to multiple ranked ENTREZIDs; all positions are marked: ' +
                          ', '.join(gene_marker.entrez_id), UserWarning, skip_file_prefixes=SKIP_PACKAGE_FRAMES)

    stat_label = None
    if supplied:
        fdr = attrs['fdr'] if 'fdr' in attrs else attrs['adjusted_p_value']
        stat_label = f"NES = {attrs['nes']:.3f}\nFDR = {_format_p(fdr)}"
        if show_pvalue:
            stat_label += f"\np = {_format_p(attrs['p_value'])}"

    from plotnine import (ggplot, aes, geom_line, geom_linerange, geom_rect, geom_segment,
                          geom_vline, geom_text, geom_label, labs, theme, theme_classic,
                          element_blank, element_line, scale_x_continuous,
                          scale_y_continuous, scale_fill_identity)
    from sctidy.plotting._plotnine_compat import stacked_plots
    n = len(curve)
    data = pd.DataFrame({'x': curve['rank'].to_numpy(dtype=np.int64),
                         'runningScore': curve.running_es.to_numpy(dtype=float),
                         'position': curve.is_hit.to_numpy(dtype=np.int64),
                         'geneList': curve.rank_metric.to_numpy(dtype=float)})
    # gsInfo + gseaplot2: hits span [0, 1] in panel 2, nonhits are zero-length.
    data['ymin'] = 0.
    data['ymax'] = data.position.astype(float)
    base_theme = (theme_classic(base_size=11)
                  + theme(panel_grid_major=element_line(color=_GREY92), panel_grid_minor=element_line(color=_GREY92),
                          panel_grid_major_y=element_blank(), panel_grid_minor_y=element_blank()))
    title = attrs.get('description', gene_set_id)

    es = (ggplot(data, aes(x='x'))
          + geom_line(aes(y='runningScore'), color=_ES_COLOUR, size=1)
          + scale_x_continuous(expand=(0, 0))
          + labs(x='', y='Running Enrichment Score', title=title)
          + base_theme + theme(legend_position='none', axis_title_x=element_blank()))
    if stat_label is not None:
        label = pd.DataFrame({'x': [np.inf], 'y': [np.inf], 'label': [stat_label]})
        es += geom_label(label, aes('x', 'y', label='label'), inherit_aes=False, ha='right', va='top',
                         size=3.3 * _PT, lineheight=1.05, fontweight='bold', color='#243447',
                         fill='white', alpha=0.92, label_size=0.25 * _PT, label_r=0.12)

    hits = (ggplot(data, aes(x='x'))
            + geom_linerange(aes(ymin='ymin', ymax='ymax'), color='#000000')
            + geom_rect(_rank_band(curve.is_hit), aes(xmin='xmin', xmax='xmax', ymin='ymin', ymax='ymax',
                                                     fill='band_fill'), inherit_aes=False, alpha=0.9)
            + scale_fill_identity()
            + scale_x_continuous(expand=(0, 0)) + scale_y_continuous(expand=(0, 0))
            + labs(x='', y='')
            + theme_classic(base_size=11)
            + theme(legend_position='none', axis_ticks_y=element_blank(), axis_text_y=element_blank(),
                    axis_title_x=element_blank(), axis_title_y=element_blank()))

    metric = (ggplot(data, aes(x='x'))
              + geom_segment(aes(x='x', xend='x', y='geneList', yend=0), color=_GREY)
              + scale_x_continuous(expand=(0, 0))
              + labs(x='Rank in Ordered Dataset', y='Ranked List Metric')
              + base_theme)
    if gene_marker is not None:
        ranks = gene_marker['rank'].to_numpy(dtype=float)
        hjust = (ranks - 1) / max(1, n - 1)          # R edge-aware hjust (placement boundary)
        marker = pd.DataFrame({'x': ranks, 'y': np.inf, 'label': gene_label or marker_name,
                               'ha': [('left', 'center', 'right')[int(np.floor(h * 2 + .5))] for h in hjust]})
        metric += geom_vline(xintercept=ranks.tolist(), size=0.4, linetype='dashed', color='#FF0000')
        metric += geom_text(marker, aes('x', 'y', label='label', ha='ha'), inherit_aes=False,
                            va='top', size=3 * _PT, color='#FF0000')
        metric += scale_y_continuous(expand=(0.05, 0, 0.25, 0))
    p = stacked_plots([es, hits, metric])
    p.gene_marker = gene_marker
    p.gsea_statistics = {key: attrs[key] for key in supplied}
    p.gsea_stat_label = stat_label
    return p
