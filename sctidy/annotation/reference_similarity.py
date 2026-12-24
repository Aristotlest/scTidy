"""Heatmap of the similarity between query and reference cell types."""
import math

import numpy as np
import pandas as pd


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
    similarity : pandas.DataFrame
        Query cell types (rows) x reference cell types (columns) with numeric
        values, for example Spearman correlations.  Values are not assumed to
        lie in [-1, 1].  Missing values are drawn grey without text.  Never
        modified.
    query_order, reference_order : sequence of str, optional
        Rows and columns to draw, in this order.  A subset is allowed; unknown
        or duplicate names are an error.  None keeps the table order.
    highlight_best : bool
        Draw a black box on the highest value of each row, among the displayed
        columns.  The first displayed column wins a tie; a row without values
        gets no box.
    annotate : bool
        Write each value in its cell with two decimals.
    title : default None
        String heading. None draws no heading.
    axis_labels : default True
        Set False to hide axis labels, tick marks and tick text.
    legend_position : default 'right'
        Colour bar side: one of right, left, top, bottom or none.
    figsize : default None
        Positive finite (width, height) tuple in inches. None scales the
        figure with the number of rows and columns.
    show : default True
        Display once after optional export.
    save : default None
        Matplotlib image path (PNG, PDF, SVG). None skips export.
    dpi : default 300
        Positive finite export resolution in dots per inch.

    Returns
    -------
    matplotlib.figure.Figure
        The heatmap is on the axes labelled ``'reference_similarity'``.

    Notes
    -----
    Colour limits are symmetric around 0 and come from the displayed values,
    rounded outwards to 0.1.  The axis titles are the names of the table's
    index and columns, when set.

    Examples
    --------
    >>> from sctidy.annotation.reference_similarity import plot_reference_similarity
    >>> fig = plot_reference_similarity(similarity)
    >>> fig = plot_reference_similarity(similarity, query_order=['T cell', 'B cell'], show=False, save='similarity.png')
    """
    for name, value in (('highlight_best', highlight_best), ('annotate', annotate)):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f'{name} must be bool')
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
