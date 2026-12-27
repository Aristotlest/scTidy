"""Reference cell type similarity computation and heatmap."""
import math
import re

import anndata as ad
import numpy as np
import pandas as pd

from sctidy._utils.checks import _positive_int
from sctidy.core import _registry
from sctidy.core._boundary import sctidy_io
from sctidy.core._threads import single_threaded


def _ordered(labels, order, name):
    """Positions of ``order`` in ``labels`` (all positions when None)."""
    if order is None:
        return np.arange(len(labels))
    if isinstance(order, (str, bytes)):
        raise ValueError(f'{name} must be a sequence of names, not a single string')
    order = list(order)
    if not order:
        raise ValueError(f'{name} is empty')
    lookup = {label: position for position, label in enumerate(labels)}
    unknown = [label for label in order if label not in lookup]
    if unknown:
        raise ValueError(f'{name} has unknown names: {unknown}')
    if len(set(order)) != len(order):
        raise ValueError(f'{name} has duplicate names')
    return np.array([lookup[label] for label in order])


def _similarity_table(similarity, query_order, reference_order):
    """Validated float copy of the displayed part of ``similarity``."""
    if not isinstance(similarity, pd.DataFrame):
        raise ValueError('similarity must be a pandas DataFrame')
    if similarity.empty:
        raise ValueError('similarity is empty')
    if not similarity.index.is_unique or not similarity.columns.is_unique:
        raise ValueError('similarity has duplicate row or column labels')
    bad = [label for label, dtype in zip(similarity.columns, similarity.dtypes)
           if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
           or pd.api.types.is_complex_dtype(dtype)]
    if bad:
        raise ValueError(f'similarity has non-numeric columns: {bad}')
    values = np.column_stack([similarity.iloc[:, j].to_numpy(dtype=float, na_value=np.nan)
                              for j in range(similarity.shape[1])])
    if np.isinf(values).any():
        raise ValueError('similarity has infinite values')
    rows = _ordered(similarity.index, query_order, 'query_order')
    columns = _ordered(similarity.columns, reference_order, 'reference_order')
    return pd.DataFrame(values[np.ix_(rows, columns)], index=similarity.index[rows],
                        columns=similarity.columns[columns])


def _symmetric_limit(values):
    """Largest absolute value rounded outwards to 0.1; 1 when there is no range."""
    finite = values[np.isfinite(values)]
    if not finite.size:
        return 1.0
    limit = max(abs(math.floor(finite.min() * 10) / 10), abs(math.ceil(finite.max() * 10) / 10))
    return limit or 1.0


def plot_reference_similarity(similarity, *, query_order=None, reference_order=None,
                              highlight_best=True, annotate=True, title=None, axis_labels=True,
                              legend_position='right', figsize=None, show=True, save=None, dpi=300):
    """Heatmap of query cell types against reference cell types.

    Parameters
    ----------
    similarity : required
        ``pandas.DataFrame`` (query cell types as rows, reference cell types as columns) with
        numeric values, for example Spearman correlations; a ``Mapping`` with a ``'similarity'``
        key (the dict returned by ``estimate_reference_similarity``) uses that DataFrame, and its
        ``'reference_support'`` table gives the default column order when ``reference_order`` is
        ``None``. Values are not assumed to lie in [-1, 1]. Missing values are drawn grey without
        text. Never modified.
    query_order : default None
        Sequence of row names to draw, in this order; a subset is allowed and unknown or duplicate
        names raise ``ValueError``. ``None`` keeps the table order.
    reference_order : default None
        Sequence of column names to draw, as ``query_order``. ``None`` uses the row order of
        ``reference_support`` when ``similarity`` is an ``estimate_reference_similarity`` dict with
        that table (the order of ``support`` when it was given), otherwise the table order.
    highlight_best : default True
        Bool; draw a black box on the highest value of each row among the displayed columns (the
        first displayed column wins a tie; a row without values gets no box).
    annotate : default True
        Bool; write each value in its cell with two decimals.
    title : default None
        String heading; ``None`` draws no heading.
    axis_labels : default True
        Set ``False`` to hide axis labels, tick marks and tick text.
    legend_position : default 'right'
        Colour bar side: one of right, left, top, bottom or none.
    figsize : default None
        Positive finite ``(width, height)`` tuple in inches; ``None`` scales the figure with the
        number of rows and columns.
    show : default True
        Display once after optional export.
    save : default None
        Matplotlib image path (PNG, PDF, SVG); ``None`` skips export.
    dpi : default 300
        Positive finite export resolution in dots per inch.

    Returns
    -------
    ``matplotlib.figure.Figure`` (heatmap on the axes labelled ``'reference_similarity'``).

    Examples
    --------
    >>> from sctidy.annotation.reference_similarity import plot_reference_similarity
    >>> fig = plot_reference_similarity(similarity)
    >>> fig = plot_reference_similarity(similarity, query_order=['T cell', 'B cell'], show=False, save='similarity.png')
    """
    from collections.abc import Mapping

    for name, value in (('highlight_best', highlight_best), ('annotate', annotate)):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be bool')
    if isinstance(similarity, Mapping) and 'similarity' in similarity:
        reference_support = similarity.get('reference_support')
        similarity = similarity['similarity']
        if (reference_order is None and isinstance(reference_support, pd.DataFrame)
                and isinstance(similarity, pd.DataFrame)):
            # No overlap keeps the table order.
            reference_order = [t for t in reference_support.index if t in similarity.columns] or None
    table = _similarity_table(similarity, query_order, reference_order)
    values = table.to_numpy()
    n_rows, n_cols = values.shape
    limit = _symmetric_limit(values)

    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from sctidy.plotting._plot_common import _plot_output
    with _plot_output(title, axis_labels, legend_position, figsize, show, save, dpi) as finish:
        fig = plt.figure(figsize=figsize or (4 + 0.42 * n_cols, 3 + 0.38 * n_rows),
                         layout='constrained')
        ax = fig.add_subplot(label='reference_similarity')
        cmap = matplotlib.colormaps['RdBu_r'].copy()
        cmap.set_bad('lightgrey')
        mesh = ax.pcolormesh(np.ma.masked_invalid(values), cmap=cmap, vmin=-limit, vmax=limit,
                             edgecolors='white', linewidth=0.3)
        ax.set(xlim=(0, n_cols), ylim=(n_rows, 0))
        ax.set_xticks(np.arange(n_cols) + 0.5, [str(c) for c in table.columns], rotation=90, fontsize=8)
        ax.set_yticks(np.arange(n_rows) + 0.5, [str(r) for r in table.index], rotation=0, fontsize=9)
        ax.set_xlabel('' if table.columns.name is None else str(table.columns.name))
        ax.set_ylabel('' if table.index.name is None else str(table.index.name))
        for spine in ax.spines.values():
            spine.set_visible(False)
        if annotate:
            for i, j in np.argwhere(np.isfinite(values)):
                red, green, blue = mesh.cmap(mesh.norm(values[i, j]))[:3]
                dark = 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.5
                ax.text(j + 0.5, i + 0.5, f'{values[i, j]:.2f}', ha='center', va='center',
                        fontsize=7, color='white' if dark else '0.15')
        if highlight_best:
            for i, row in enumerate(values):
                if np.isfinite(row).any():
                    ax.add_patch(Rectangle((int(np.nanargmax(row)), i), 1, 1, fill=False,
                                           edgecolor='black', linewidth=1.8, clip_on=False, zorder=3))
        if legend_position != 'none':
            fig.colorbar(mesh, ax=ax, location=legend_position, shrink=0.8, label='Similarity')
        return finish(fig)


_TECH_GENE_RE = re.compile(
    r"^(?:MT-.*|RP[SL]\d+[A-Z]?\d*|RPLP[012]|RPSA|HB(?:A[12]|B|D|E1|G[12]|M|Q[12]|Z)(?:P\d+)?|XIST|DDX3Y|KDM5D|EIF1AY|UTY|RPS4Y[12])$"
)


def _check_adata(obj, name):
    if not isinstance(obj, ad.AnnData):
        raise TypeError(f'{name} must be an AnnData or sctidy_object')
    if not obj.var_names.is_unique:
        raise ValueError(f'{name}.var_names must be unique')


def _labels(obs, column, parameter):
    if not isinstance(column, str) or not column.strip() or column not in obs:
        raise ValueError(f'{parameter} must name an obs column: {column!r}')
    values = obs[column]
    if values.isna().any():
        raise ValueError(f'{parameter} column {column!r} contains missing labels')
    text = values.astype(str)
    if (text.str.strip() == '').any():
        raise ValueError(f'{parameter} column {column!r} contains empty labels')
    return text


def _n_cells_column(series, name):
    if isinstance(series.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(series.dtype) \
            or not pd.api.types.is_numeric_dtype(series.dtype) \
            or pd.api.types.is_complex_dtype(series.dtype):
        raise ValueError(f'reference {name} column must be numeric')
    values = series.to_numpy(dtype='float64', na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError(f'reference {name} column must contain finite numbers')
    return values


def _layer_frame(pb, index, index_name, layer='logcpm'):
    matrix = pb.layers[layer]
    values = matrix.toarray() if hasattr(matrix, 'toarray') else np.asarray(matrix)
    return pd.DataFrame(
        values,
        index=pd.Index(index, name=index_name),
        columns=pd.Index(pb.var_names.astype(str), name='gene'),
    )


def _row_norm(x):
    centered = x - x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return centered / np.where(norms == 0, 1.0, norms)


def _spearman_rows(a, b, genes):
    ar = a[genes].rank(axis=1, method='average').to_numpy(dtype='float64')
    br = b[genes].rank(axis=1, method='average').to_numpy(dtype='float64')
    return pd.DataFrame(_row_norm(ar) @ _row_norm(br).T, index=a.index, columns=b.index)


def _select_similarity_genes(ref_prof, shared, *, n_top_genes, exclude_technical_genes):
    variances = ref_prof[shared].var(axis=0)
    if exclude_technical_genes:
        technical = pd.Series(list(shared), index=shared).str.match(_TECH_GENE_RE)
        variances = variances[~technical.to_numpy()]
    ranked = variances.sort_values(ascending=False, kind='mergesort')
    return [str(gene) for gene in ranked.index[:n_top_genes]]


@sctidy_io
@single_threaded
def estimate_reference_similarity(data, reference, *, sample_column=None, cell_type_column=None,
                                 source=None, reference_source=None,
                                 reference_cell_type_column='cell_type',
                                 reference_dataset_column='dataset',
                                 reference_n_cells_column='n_cells',
                                 min_reference_cells=20, min_query_cells=20,
                                 n_top_genes=2000, exclude_technical_genes=True,
                                 query_order=None, n_top_matches=5,
                                 support=None, sensitivity_sizes=None):
    """Similarity of query cell types to reference cell type consensus profiles.

    Returns a dict with pooled and sample-level Spearman similarity tables,
    top matches, sample consistency, reference support, the selected genes and
    both log1p CPM profiles. Inputs are not modified.

    Parameters
    ----------
    data : required
        Query ``AnnData`` or ``sctidy_object``; never modified.
    reference : required
        Reference unit table (``AnnData`` or ``sctidy_object``), one pseudobulk unit per row
        (dataset or donor × cell type) with raw counts and a cell-count column, or a reference
        bundle returned by ``read_reference`` (a mapping holding ``'reference'``, ``'support'`` and
        ``'lodo'``); a standard reference registers ``X`` as counts, so ``reference_source=None``
        resolves to ``X``; never modified.
    sample_column : default None
        Metadata column of ``data`` holding the sample of each cell (query units with fewer than
        ``min_query_cells`` cells are dropped); ``None`` treats all cells as one sample ``'all'``.
    cell_type_column : default None
        Metadata column of ``data`` holding the query cell type; ``None`` uses the active identity.
    source : default None
        Name of the scTidy source for the query counts (``'X'``, ``'raw'`` or ``'layer:<name>'``);
        ``None`` needs a registered default counts source, otherwise ``ValueError``.
    reference_source : default None
        Name of the scTidy source for the reference counts, as ``source``; ``None`` resolves to
        ``X`` for a standard reference (its ``sources`` register ``X`` as counts).
    reference_cell_type_column : default 'cell_type'
        Metadata column of ``reference`` holding the reference cell type.
    reference_dataset_column : default 'dataset'
        Metadata column of ``reference`` holding the dataset (or donor) of each unit; ``None``
        treats all units as one dataset ``'all'``.
    reference_n_cells_column : default 'n_cells'
        Metadata column of ``reference`` with the number of cells per unit; units below
        ``min_reference_cells`` are filtered out.
    min_reference_cells : default 20
        Integer ≥ 1; reference units with fewer cells are dropped before the consensus profiles are
        built.
    min_query_cells : default 20
        Integer ≥ 1; query sample × cell type units with fewer cells are dropped from
        ``sample_similarity`` and ``sample_consistency``.
    n_top_genes : default 2000
        Integer ≥ 1; number of shared genes with the largest variance across the reference
        consensus profiles used for the similarity.
    exclude_technical_genes : default True
        Bool; ``True`` excludes technical genes (``MT-*``, ribosomal protein, haemoglobin and
        ``XIST``/Y-linked genes) from the similarity genes.
    query_order : default None
        Row order of the pooled similarity and ``top_matches`` tables; a subset of the query cell
        types is allowed, a single string, an empty value, unknown or duplicate names raise
        ``ValueError``. ``None`` keeps the table order.
    n_top_matches : default 5
        Integer ≥ 2; number of top reference matches reported per query cell type in
        ``top_matches``; extra rank columns are ``None``/``NaN`` when there are fewer reference
        cell types.
    support : default None
        Optional reference support table passed to ``annotate_by_similarity`` with its default
        arguments; when given, the returned dict also has an ``'annotation'`` key and
        ``reference_support`` rows follow the order of ``support.index``. ``None`` uses the
        ``'support'`` entry of a reference bundle (an explicit argument wins).
    sensitivity_sizes : default None
        Optional gene-set sizes passed to ``similarity_gene_set_sensitivity``; when given, the
        returned dict also has a ``'sensitivity'`` key.

    Returns
    -------
    ``dict`` with these keys in this order: ``similarity`` (``pandas.DataFrame``, query cell type ×
    reference cell type, unrounded), ``sample_similarity`` (``pandas.DataFrame``, index
    ``sample|cell_type``), ``top_matches`` (``query_cell_type``, ``n_cells``, ``top1_type``,
    ``top1_score``, …, ``top{n}`` columns, ``margin_top1_top2``, ``top1_n_datasets``; scores
    rounded to 3 decimals), ``sample_consistency`` (``sample``, ``query_cell_type``, ``n_cells``,
    ``top1_type``, ``top1_score``, ``top2_type``, ``top2_score``, ``matches_pooled_top1``,
    ``pooled_top1_type``, ``pooled_top1_rank_in_sample``, ``pooled_top1_score_in_sample``),
    ``cons_summary`` (``sample_consistency`` per query cell type, rows as ``similarity``:
    ``n_samples``, ``n_top1_agree``, ``worst_pooled_top1_rank``, ``min_pooled_top1_score``; ``NaN``
    for a type without sample units, all ``NaN`` when there are none), ``reference_support`` (index
    ``reference_cell_type``; ``n_units``, ``n_datasets``, ``n_cells``; rows in the order of
    ``support`` when given, other types last), ``genes`` (``list[str]``), ``query_profile`` (log1p
    CPM of the pooled query cell types), ``reference_profile`` (reference consensus profiles),
    ``sample_profile`` (log1p CPM per query sample and cell type, index as ``sample_similarity``,
    columns named ``gene``) and ``parameters``; when ``support`` is given, ``annotation`` (the
    ``annotate_by_similarity`` table) follows, and when ``sensitivity_sizes`` is given,
    ``sensitivity`` (the ``similarity_gene_set_sensitivity`` long table) follows in that order.
    Called from outside an object it returns a ``sctidy_dict`` (``dict`` subclass). One variable,
    nothing written to disk.

    Examples
    --------
    >>> from sctidy.annotation.reference_similarity import estimate_reference_similarity
    >>> similarity = estimate_reference_similarity(query, reference, sample_column='sample_id', cell_type_column='celltype', source='layer:counts', reference_source='X')
    """
    from sctidy.core._idents import resolve_groupby
    from sctidy.core._sources import COUNTS, resolve_source
    from sctidy.core._pseudobulk import _aggregate_pseudobulk
    from sctidy.pp.scanpy_workflow import normalize_log1p

    from sctidy.core._reference import unpack_reference
    _check_adata(data, 'data')
    reference, support, _ = unpack_reference(reference, support=support)
    _check_adata(reference, 'reference')
    min_reference_cells = _positive_int(min_reference_cells, 'min_reference_cells')
    min_query_cells = _positive_int(min_query_cells, 'min_query_cells')
    n_top_genes = _positive_int(n_top_genes, 'n_top_genes')
    n_top_matches = _positive_int(n_top_matches, 'n_top_matches', 2)
    if type(exclude_technical_genes) is not bool:
        raise ValueError('exclude_technical_genes must be bool')

    cell_type_column = resolve_groupby(data, cell_type_column, caller='estimate_reference_similarity')
    query_labels = _labels(data.obs, cell_type_column, 'cell_type_column')
    if sample_column is not None:
        _labels(data.obs, sample_column, 'sample_column')
    ref_ct_labels = _labels(reference.obs, reference_cell_type_column, 'reference_cell_type_column')
    if not isinstance(reference_n_cells_column, str) or not reference_n_cells_column.strip() \
            or reference_n_cells_column not in reference.obs:
        raise ValueError(f'reference_n_cells_column must name an obs column: {reference_n_cells_column!r}')
    nc = _n_cells_column(reference.obs[reference_n_cells_column], reference_n_cells_column)
    if reference_dataset_column is None:
        ref_ds_labels = None
    else:
        ref_ds_labels = _labels(reference.obs, reference_dataset_column, 'reference_dataset_column')

    source = resolve_source(data, source, COUNTS)
    reference_source = resolve_source(reference, reference_source, COUNTS)

    mask = nc >= min_reference_cells
    if not mask.any():
        raise ValueError(f'no reference units meet min_reference_cells={min_reference_cells}')
    units = reference[mask].copy()
    units.obs[reference_cell_type_column] = ref_ct_labels.to_numpy()[mask].astype(object)
    if ref_ds_labels is None:
        dataset_col = '_sctidy_dataset'
        units.obs[dataset_col] = np.full(int(mask.sum()), 'all', dtype=object)
    else:
        dataset_col = reference_dataset_column
        units.obs[dataset_col] = ref_ds_labels.to_numpy()[mask].astype(object)

    ref_ds = _aggregate_pseudobulk(
        units, sample_column=dataset_col, groupby=reference_cell_type_column,
        source=reference_source, min_cells=1)
    ref_ds = normalize_log1p(ref_ds, source='X', target_sum=1e6, layer='logcpm')
    ref_ds_prof = _layer_frame(
        ref_ds, ref_ds.obs['group'].astype(str).to_numpy(), 'reference_cell_type')
    ref_prof = ref_ds_prof.groupby(level='reference_cell_type').mean()
    ref_prof.index.name = 'reference_cell_type'
    ref_prof.columns.name = 'gene'
    if len(ref_prof) < 2:
        raise ValueError('at least two reference cell types are required')

    ref_support = pd.DataFrame({
        'reference_cell_type': units.obs[reference_cell_type_column].astype(str).to_numpy(dtype=object),
        'dataset': units.obs[dataset_col].astype(str).to_numpy(dtype=object),
        'n_cells': pd.to_numeric(units.obs[reference_n_cells_column]).to_numpy(dtype='float64'),
    })
    reference_support = ref_support.groupby('reference_cell_type', sort=True).agg(
        n_units=('dataset', 'size'),
        n_datasets=('dataset', 'nunique'),
        n_cells=('n_cells', 'sum'),
    ).reindex(ref_prof.index)
    reference_support.index.name = 'reference_cell_type'
    reference_support['n_cells'] = reference_support['n_cells'].astype('int64')
    if isinstance(support, pd.DataFrame):   # other types are rejected by annotate_by_similarity
        listed = [t for t in dict.fromkeys(support.index) if t in reference_support.index]
        rest = [t for t in reference_support.index if t not in set(listed)]
        reference_support = reference_support.loc[listed + rest]
        reference_support.index.name = 'reference_cell_type'

    # Query pseudobulks on a shallow wrapper so the input AnnData stays untouched.
    obs_cols = [cell_type_column] + ([] if sample_column is None else [sample_column])
    work_obs = data.obs[obs_cols].copy()
    for column in obs_cols:
        work_obs[column] = work_obs[column].astype(str).astype(object)
    if sample_column is None:
        sample_col = '_sctidy_sample'
        work_obs[sample_col] = np.full(data.n_obs, 'all', dtype=object)
    else:
        sample_col = sample_column
    work = ad.AnnData(
        X=data.X,
        obs=work_obs,
        var=pd.DataFrame(index=data.var_names),
        layers={key: data.layers[key] for key in data.layers},
    )

    q_ct_pb = _aggregate_pseudobulk(
        work, sample_column=cell_type_column, groupby=cell_type_column,
        source=source, min_cells=1)
    q_ct_pb = normalize_log1p(q_ct_pb, source='X', target_sum=1e6, layer='logcpm')
    q_ct = _layer_frame(q_ct_pb, q_ct_pb.obs['group'].astype(str).to_numpy(), 'query_cell_type')

    q_sc_pb = _aggregate_pseudobulk(
        work, sample_column=sample_col, groupby=cell_type_column,
        source=source, min_cells=min_query_cells)
    query_support = _registry.section(q_sc_pb, _registry.PSEUDOBULK)['support']
    kept = query_support[query_support['included']].reset_index(drop=True)
    q_sc_pb = normalize_log1p(q_sc_pb, source='X', target_sum=1e6, layer='logcpm')
    q_sc_index = (kept['sample_id'].astype(str) + '|' + kept['group'].astype(str)).to_numpy(dtype=object)
    q_sc = _layer_frame(q_sc_pb, q_sc_index, 'sample|cell_type')

    shared = pd.Index(data.var_names.astype(str)).intersection(ref_prof.columns, sort=False)
    if len(shared) == 0:
        raise ValueError('data and reference share no genes')
    genes = _select_similarity_genes(
        ref_prof, shared, n_top_genes=n_top_genes,
        exclude_technical_genes=exclude_technical_genes)
    if not genes:
        raise ValueError('no similarity genes remain after excluding technical genes')

    sim = _spearman_rows(q_ct, ref_prof, genes)
    sim.index.name = 'query_cell_type'
    sim.columns.name = 'reference_cell_type'
    if query_order is not None:
        rows = _ordered(sim.index, query_order, 'query_order')
        sim = sim.iloc[rows]
    sim_sc = _spearman_rows(q_sc, ref_prof, genes)
    sim_sc.index.name = 'sample|cell_type'
    sim_sc.columns.name = 'reference_cell_type'

    ref_types = list(sim.columns)
    top_columns = ['query_cell_type', 'n_cells']
    for rank in range(1, n_top_matches + 1):
        top_columns += [f'top{rank}_type', f'top{rank}_score']
    top_columns += ['margin_top1_top2', 'top1_n_datasets']
    ct_counts = query_labels.value_counts()
    top_rows = []
    for qt in sim.index:
        ordered_row = sim.loc[qt].sort_values(ascending=False, kind='mergesort')
        scores = [round(float(ordered_row.iloc[i]), 3) if i < len(ref_types) else np.nan
                  for i in range(n_top_matches)]
        picks = [str(ordered_row.index[i]) if i < len(ref_types) else None
                 for i in range(n_top_matches)]
        record = {'query_cell_type': str(qt), 'n_cells': int(ct_counts.get(qt, 0))}
        for rank in range(1, n_top_matches + 1):
            record[f'top{rank}_type'] = picks[rank - 1]
            record[f'top{rank}_score'] = scores[rank - 1]
        record['margin_top1_top2'] = round(float(ordered_row.iloc[0] - ordered_row.iloc[1]), 3)
        record['top1_n_datasets'] = int(reference_support.loc[picks[0], 'n_datasets'])
        top_rows.append(record)
    top_matches = pd.DataFrame(top_rows, columns=top_columns)

    pooled_top1 = sim.idxmax(axis=1)
    consistency_columns = [
        'sample', 'query_cell_type', 'n_cells', 'top1_type', 'top1_score', 'top2_type',
        'top2_score', 'matches_pooled_top1', 'pooled_top1_type',
        'pooled_top1_rank_in_sample', 'pooled_top1_score_in_sample',
    ]
    kept_units = kept['group'].astype(str).isin(set(sim.index)).to_numpy()
    consistency_rows = []
    for position in np.flatnonzero(kept_units):
        unit = sim_sc.index[position]
        ordered_row = sim_sc.loc[unit].sort_values(ascending=False, kind='mergesort')
        top1_type = str(ordered_row.index[0])
        top2_type = str(ordered_row.index[1])
        ct = str(kept['group'].iloc[position])
        pooled_type = str(pooled_top1.loc[ct])
        consistency_rows.append({
            'sample': str(kept['sample_id'].iloc[position]),
            'query_cell_type': ct,
            'n_cells': int(kept['n_cells'].iloc[position]),
            'top1_type': top1_type,
            'top1_score': round(float(ordered_row.iloc[0]), 3),
            'top2_type': top2_type,
            'top2_score': round(float(ordered_row.iloc[1]), 3),
            'matches_pooled_top1': bool(top1_type == pooled_type),
            'pooled_top1_type': pooled_type,
            'pooled_top1_rank_in_sample': int(
                (sim_sc.loc[unit] > sim_sc.loc[unit, pooled_type]).sum() + 1),
            'pooled_top1_score_in_sample': round(float(sim_sc.loc[unit, pooled_type]), 3),
        })
    sample_consistency = pd.DataFrame(consistency_rows, columns=consistency_columns)
    if consistency_rows:
        cons_summary = sample_consistency.groupby('query_cell_type').agg(
            n_samples=('sample', 'size'),
            n_top1_agree=('matches_pooled_top1', 'sum'),
            worst_pooled_top1_rank=('pooled_top1_rank_in_sample', 'max'),
            min_pooled_top1_score=('pooled_top1_score_in_sample', 'min'),
        ).reindex(sim.index)
    else:
        cons_summary = pd.DataFrame(np.nan, index=sim.index, columns=[
            'n_samples', 'n_top1_agree', 'worst_pooled_top1_rank', 'min_pooled_top1_score'])

    parameters = {
        'sample_column': sample_column,
        'cell_type_column': cell_type_column,
        'source': source,
        'reference_source': reference_source,
        'reference_cell_type_column': reference_cell_type_column,
        'reference_dataset_column': reference_dataset_column,
        'reference_n_cells_column': reference_n_cells_column,
        'min_reference_cells': min_reference_cells,
        'min_query_cells': min_query_cells,
        'n_top_genes': n_top_genes,
        'exclude_technical_genes': exclude_technical_genes,
        'query_order': None if query_order is None else list(query_order),
        'n_top_matches': n_top_matches,
    }

    result = {
        'similarity': sim,
        'sample_similarity': sim_sc,
        'top_matches': top_matches,
        'sample_consistency': sample_consistency,
        'cons_summary': cons_summary,
        'reference_support': reference_support,
        'genes': genes,
        'query_profile': q_ct.loc[sim.index],
        'reference_profile': ref_prof,
        'sample_profile': q_sc,
        'parameters': parameters,
    }
    if support is not None:
        result['annotation'] = annotate_by_similarity(result, support)
    if sensitivity_sizes is not None:
        result['sensitivity'] = similarity_gene_set_sensitivity(
            result, sizes=sensitivity_sizes)
    return result


_ANNOTATION_COLUMNS = [
    'query_cell_type', 'n_cells', 'similarity_call', 'call_score', 'top2_ref_type',
    'top2_score', 'margin_top1_top2', 'call_n_datasets', 'call_compartment',
    'call_lodo_confidence', 'call_support_tier', 'n_samples', 'n_samples_top1_agree',
    'sample_agree_frac', 'call_confidence',
]


def _real_number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError(f'{name} must be a finite number')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return value


def _optional_cell(row, column):
    if column in row.index:
        value = row[column]
        if not pd.isna(value):
            return value
    return None


def _check_similarity_table(sim):
    if not isinstance(sim, pd.DataFrame):
        raise ValueError('similarity must be a DataFrame')
    if sim.empty:
        raise ValueError('similarity must not be empty')
    if sim.shape[1] < 2:
        raise ValueError('at least two reference cell types are required')
    if not sim.index.is_unique or not sim.columns.is_unique:
        raise ValueError('similarity index and columns must be unique')
    for column in sim.columns:
        series = sim[column]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            raise ValueError('similarity must be numeric')
    if not np.isfinite(sim.to_numpy(dtype=float)).all():
        raise ValueError('similarity must be finite numeric')


def _dataset_value(support, top1, column):
    series = support[column]
    if pd.api.types.is_bool_dtype(series):
        raise ValueError(f'dataset column {column!r} must be numeric, not bool')
    value = series.loc[top1]
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError(f'dataset column {column!r} must be numeric')
    value = float(value)
    if not math.isfinite(value) or value < 0 or value != int(value):
        raise ValueError(f'dataset column {column!r} must contain finite non-negative integers')
    return int(value)


def annotate_by_similarity(result, support, *, dataset_column=None,
                           lodo_column='lodo_confidence', tier_column='support_tier',
                           compartment_column='compartment',
                           strong_margin=0.02, moderate_margin=0.01,
                           min_datasets=5, min_agree=0.5):
    """Similarity-based annotation table for each query cell type.

    call = top-1 reference type (highest similarity score); call_confidence is a descriptive
    evidence grade, not a probability:
      strong   margin >= strong_margin, every sample top-1 agrees with the pooled call,
               >= min_datasets reference datasets, LODO confidence 'high' when present and
               support tier 'validated' when present
      moderate margin >= moderate_margin and at least min_agree of the samples agree
      weak     otherwise
    Returns one DataFrame (no files are written).

    Parameters
    ----------
    result : required
        Dict returned by ``estimate_reference_similarity``, with ``similarity``,
        ``sample_consistency`` and ``top_matches``; never modified.
    support : required
        DataFrame indexed by reference cell type with a support dataset-count column and optionally
        ``lodo_confidence``, ``support_tier`` and ``compartment``; never modified.
    dataset_column : default None
        Name of the support column with the number of support datasets; ``None`` uses
        ``'n_datasets'`` when present, otherwise ``'datasets_ge20'``, and raises ``ValueError`` if
        neither exists.
    lodo_column : default 'lodo_confidence'
        Name of the optional support column with the leave-one-dataset-out confidence; a missing
        column yields ``None``.
    tier_column : default 'support_tier'
        Name of the optional support column with the support tier; a missing column yields
        ``None``.
    compartment_column : default 'compartment'
        Name of the optional support column with the compartment; a missing column yields ``None``.
    strong_margin : default 0.02
        Finite number ≥ 0 and ≥ ``moderate_margin``; minimum top-1 − top-2 margin for ``strong``.
    moderate_margin : default 0.01
        Finite number ≥ 0; minimum top-1 − top-2 margin for ``moderate``.
    min_datasets : default 5
        Integer ≥ 1; minimum number of support datasets of the called reference type for
        ``strong``.
    min_agree : default 0.5
        Number in [0, 1]; minimum fraction of samples whose top-1 equals the pooled call for
        ``moderate``.

    Returns
    -------
    ``pandas.DataFrame`` with one row per query cell type and the columns ``query_cell_type``,
    ``n_cells``, ``similarity_call``, ``call_score``, ``top2_ref_type``, ``top2_score``,
    ``margin_top1_top2``, ``call_n_datasets``, ``call_compartment``, ``call_lodo_confidence``,
    ``call_support_tier``, ``n_samples``, ``n_samples_top1_agree``, ``sample_agree_frac``,
    ``call_confidence`` (in this order; scores and margin with 3 decimals, ``sample_agree_frac``
    with 2). No files written; the first argument is a result dict, so there is no
    ``sctidy_object`` method.

    Examples
    --------
    >>> from sctidy.annotation.reference_similarity import annotate_by_similarity
    >>> annotation = annotate_by_similarity(similarity, support)
    """
    from collections.abc import Mapping

    if not isinstance(result, Mapping):
        raise TypeError('result must be a dict returned by estimate_reference_similarity')
    for key in ('similarity', 'sample_consistency', 'top_matches'):
        if key not in result:
            raise ValueError(f'result is missing required key {key!r}')

    strong_margin = _real_number(strong_margin, 'strong_margin')
    moderate_margin = _real_number(moderate_margin, 'moderate_margin')
    if strong_margin < 0 or moderate_margin < 0:
        raise ValueError('strong_margin and moderate_margin must be >= 0')
    if strong_margin < moderate_margin:
        raise ValueError('strong_margin must be >= moderate_margin')
    min_agree = _real_number(min_agree, 'min_agree')
    if not 0 <= min_agree <= 1:
        raise ValueError('min_agree must be between 0 and 1')
    min_datasets = _positive_int(min_datasets, 'min_datasets')

    sim = result['similarity']
    cons = result['sample_consistency']
    top = result['top_matches']
    _check_similarity_table(sim)

    if not isinstance(top, pd.DataFrame) or not {'query_cell_type', 'n_cells'} <= set(top.columns):
        raise ValueError("top_matches must have columns 'query_cell_type' and 'n_cells'")
    if not isinstance(cons, pd.DataFrame) or not {
            'query_cell_type', 'matches_pooled_top1'} <= set(cons.columns):
        raise ValueError("sample_consistency must have columns 'query_cell_type' and "
                         "'matches_pooled_top1'")
    if not isinstance(support, pd.DataFrame):
        raise ValueError('support must be a DataFrame')
    if not support.index.is_unique:
        raise ValueError('support index must be unique')

    if dataset_column is None:
        for candidate in ('n_datasets', 'datasets_ge20'):
            if candidate in support.columns:
                dataset_column = candidate
                break
        else:
            raise ValueError("support must have a 'n_datasets' or 'datasets_ge20' column")
    elif not isinstance(dataset_column, str) or dataset_column not in support.columns:
        raise ValueError(f'dataset_column must name a support column: {dataset_column!r}')

    rows = []
    for qt in sim.index:
        s = sim.loc[qt].sort_values(ascending=False, kind='mergesort')
        top1 = s.index[0]
        top2 = s.index[1]
        call_score = round(float(s.iloc[0]), 3)
        top2_score = round(float(s.iloc[1]), 3)
        margin = round(float(s.iloc[0] - s.iloc[1]), 3)

        top_rows = top.loc[top['query_cell_type'] == qt, 'n_cells']
        if top_rows.empty:
            raise ValueError(f'top_matches is missing query cell type {qt!r}')
        n_cells = int(top_rows.iloc[0])

        sub = cons.loc[cons['query_cell_type'] == qt]
        n_samples = int(len(sub))
        n_agree = int(sub['matches_pooled_top1'].astype(bool).sum())
        agree_frac = n_agree / n_samples if n_samples else np.nan
        sample_agree_frac = round(float(agree_frac), 2)

        if top1 not in support.index:
            raise ValueError(f'support is missing reference cell type {top1!r}')
        call_n_datasets = _dataset_value(support, top1, dataset_column)
        row = support.loc[top1]
        call_compartment = _optional_cell(row, compartment_column)
        call_lodo_confidence = _optional_cell(row, lodo_column)
        call_support_tier = _optional_cell(row, tier_column)

        strong = (margin >= strong_margin and n_samples >= 1 and agree_frac == 1
                  and call_n_datasets >= min_datasets
                  and (call_lodo_confidence is None or call_lodo_confidence == 'high')
                  and (call_support_tier is None or call_support_tier == 'validated'))
        if strong:
            grade = 'strong'
        elif margin >= moderate_margin and agree_frac >= min_agree:
            grade = 'moderate'
        else:
            grade = 'weak'

        rows.append({
            'query_cell_type': str(qt), 'n_cells': n_cells,
            'similarity_call': str(top1), 'call_score': call_score,
            'top2_ref_type': str(top2), 'top2_score': top2_score,
            'margin_top1_top2': margin, 'call_n_datasets': call_n_datasets,
            'call_compartment': call_compartment,
            'call_lodo_confidence': call_lodo_confidence,
            'call_support_tier': call_support_tier,
            'n_samples': n_samples, 'n_samples_top1_agree': n_agree,
            'sample_agree_frac': sample_agree_frac, 'call_confidence': grade,
        })

    out = pd.DataFrame(rows, columns=_ANNOTATION_COLUMNS)
    for column in ('n_cells', 'call_n_datasets', 'n_samples', 'n_samples_top1_agree'):
        out[column] = out[column].astype('int64')
    for column in ('call_score', 'top2_score', 'margin_top1_top2', 'sample_agree_frac'):
        out[column] = out[column].astype('float64')
    for column in ('call_compartment', 'call_lodo_confidence', 'call_support_tier'):
        out[column] = out[column].astype(object)
    return out


_SENSITIVITY_COLUMNS = [
    'query_cell_type', 'n_top_genes', 'top1_type', 'top1_score', 'top2_type', 'top2_score',
    'margin_top1_top2', 'default_top1_type', 'default_top1_rank', 'same_top1_as_default',
    'top1_stable_across_sizes',
]


def _sensitivity_sizes(sizes):
    from collections.abc import Iterable

    if isinstance(sizes, (str, bytes)) or not isinstance(sizes, Iterable):
        raise ValueError('sizes must be a non-empty iterable of positive integers')
    values = [_positive_int(n, 'sizes') for n in sizes]
    if not values:
        raise ValueError('sizes must not be empty')
    if len(set(values)) != len(values):
        raise ValueError('sizes must not contain duplicates')
    return values


def _sensitivity_profile(frame, name):
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f'{name} must be a pandas DataFrame')
    if frame.empty:
        raise ValueError(f'{name} must not be empty')
    if any(not pd.api.types.is_numeric_dtype(dt) or pd.api.types.is_bool_dtype(dt)
           or pd.api.types.is_complex_dtype(dt) for dt in frame.dtypes):
        raise ValueError(f'{name} must contain numeric values')
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError(f'{name} must have unique index and columns')
    return frame


def similarity_gene_set_sensitivity(result, *, sizes=(1000, 2000, 4000), default_size=None,
                                    exclude_technical_genes=None):
    """Stability of the top-1 reference type across similarity gene-set sizes.

    Re-selects the similarity genes (top n shared genes by variance across the
    reference consensus profiles, technical genes optionally excluded) for each
    requested size, re-scores the query cell types with the same Spearman
    similarity and returns one long table. Inputs are not modified.

    Parameters
    ----------
    result : required
        Dict returned by ``estimate_reference_similarity``, with ``query_profile``,
        ``reference_profile`` and ``parameters``; never modified.
    sizes : default (1000, 2000, 4000)
        Non-empty sequence of positive integers, the similarity gene-set sizes to compare.
    default_size : default None
        Positive integer gene-set size used as the baseline; ``None`` takes
        ``parameters['n_top_genes']``.
    exclude_technical_genes : default None
        Bool; ``None`` takes ``parameters['exclude_technical_genes']``.

    Returns
    -------
    ``pandas.DataFrame`` (long table, one row per query cell type and size) with the columns
    ``query_cell_type``, ``n_top_genes``, ``top1_type``, ``top1_score``, ``top2_type``,
    ``top2_score``, ``margin_top1_top2``, ``default_top1_type``, ``default_top1_rank``,
    ``same_top1_as_default``, ``top1_stable_across_sizes`` (in this order). No files written; the
    first argument is a result dict, so there is no ``sctidy_object`` method.

    Examples
    --------
    >>> from sctidy.annotation.reference_similarity import similarity_gene_set_sensitivity
    >>> sensitivity = similarity_gene_set_sensitivity(similarity, sizes=(1000, 2000, 4000))
    """
    from collections.abc import Mapping

    if not isinstance(result, Mapping):
        raise TypeError('result must be a dict returned by estimate_reference_similarity')
    for key in ('query_profile', 'reference_profile', 'parameters'):
        if key not in result:
            raise ValueError(f'result is missing required key: {key!r}')

    query_profile = _sensitivity_profile(result['query_profile'], 'query_profile')
    reference_profile = _sensitivity_profile(result['reference_profile'], 'reference_profile')
    if reference_profile.shape[0] < 2 or reference_profile.shape[1] < 2:
        raise ValueError('at least two reference cell types are required')

    parameters = result['parameters']
    if not isinstance(parameters, Mapping):
        raise ValueError('result parameters must be a dict')
    for key in ('n_top_genes', 'exclude_technical_genes'):
        if key not in parameters:
            raise ValueError(f'result parameters are missing required key: {key!r}')

    sizes = _sensitivity_sizes(sizes)
    if default_size is None:
        default_size = _positive_int(parameters['n_top_genes'], 'n_top_genes')
    else:
        default_size = _positive_int(default_size, 'default_size')
    if exclude_technical_genes is None:
        exclude_technical_genes = parameters['exclude_technical_genes']
    if type(exclude_technical_genes) is not bool:
        raise ValueError('exclude_technical_genes must be bool')

    shared = pd.Index(query_profile.columns.astype(str)).intersection(
        pd.Index(reference_profile.columns.astype(str)), sort=False)
    if len(shared) == 0:
        raise ValueError('query_profile and reference_profile share no genes')

    sims = {}
    for n in sorted(set(sizes) | {default_size}):
        genes = _select_similarity_genes(
            reference_profile, shared, n_top_genes=n,
            exclude_technical_genes=exclude_technical_genes)
        if not genes:
            raise ValueError('no similarity genes remain after excluding technical genes')
        sims[n] = _spearman_rows(query_profile, reference_profile, genes)

    default_top1 = sims[default_size].idxmax(axis=1)
    stable = {}
    for qt in query_profile.index:
        top1_ids = []
        for n in sizes:
            s = sims[n].loc[qt].sort_values(ascending=False, kind='mergesort')
            top1_ids.append(str(s.index[0]))
        stable[qt] = len(set(top1_ids)) == 1

    rows = []
    for n in sizes:
        sim = sims[n]
        for qt in query_profile.index:
            s = sim.loc[qt].sort_values(ascending=False, kind='mergesort')
            default_type = str(default_top1.loc[qt])
            top1_type = str(s.index[0])
            rows.append({
                'query_cell_type': str(qt),
                'n_top_genes': int(n),
                'top1_type': top1_type,
                'top1_score': round(float(s.iloc[0]), 3),
                'top2_type': str(s.index[1]),
                'top2_score': round(float(s.iloc[1]), 3),
                'margin_top1_top2': round(float(s.iloc[0] - s.iloc[1]), 3),
                'default_top1_type': default_type,
                'default_top1_rank': int((sim.loc[qt] > sim.loc[qt, default_top1.loc[qt]]).sum() + 1),
                'same_top1_as_default': bool(top1_type == default_type),
                'top1_stable_across_sizes': bool(stable[qt]),
            })

    out = pd.DataFrame(rows, columns=_SENSITIVITY_COLUMNS)
    for column in ('query_cell_type', 'top1_type', 'top2_type', 'default_top1_type'):
        out[column] = out[column].astype(str)
    for column in ('n_top_genes', 'default_top1_rank'):
        out[column] = out[column].astype('int64')
    for column in ('top1_score', 'top2_score', 'margin_top1_top2'):
        out[column] = out[column].astype('float64')
    for column in ('same_top1_as_default', 'top1_stable_across_sizes'):
        out[column] = out[column].astype(bool)
    return out
