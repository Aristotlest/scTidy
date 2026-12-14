"""Plot data that knows its plot functions: ``prepare_*(...).plot_*()``, ``run_mfuzz(...).plot_*()``.

A ``prepare_*`` function, or an analysis function whose result a plot function draws
(``run_mfuzz``, ``run_nichenet``, ``summarize_expression``, ...), returns a
``sctidy_plot_dict`` (a ``sctidy_dict``) or a ``sctidy_plot_table`` (a ``pandas.DataFrame``)
that records which function made it and which ``plot_*`` functions draw it. ``prepared.plot_umap(...)`` is
``plot_umap(prepared, ...)``, and a plot method that does not belong to this data raises
an error naming the ones that do. There is no generic ``.plot()`` for scTidy figures: on a
prepared table ``.plot`` stays pandas' own plot accessor. The data are the same values the
function form returns: the dict keeps its keys, the table its columns, index, dtypes and
``attrs``, and selecting from or copying the table gives a plain ``DataFrame``.

The plot functions of each function are listed in ``_PLOTS``; the decorator
``_plot_data_decorator`` converts the result of a call made from outside the package (calls
between scTidy modules receive the native result unchanged). Two results get plot methods only
in one form: ``summarize_pyscenic_auc`` with ``level='sample'`` and ``learn_monocle3_graph`` on
a DataFrame (the graph dict); other results are returned unchanged (``_WHEN``).
"""
import sys
from functools import wraps
from importlib import import_module

import pandas as pd

from sctidy.core._boundary import PASSTHROUGH_CODES, _TRANSPARENT_CODE
from sctidy._utils.typing import Function
from sctidy.core.tidy_dict import sctidy_dict

__all__ = ['sctidy_plot_dict', 'sctidy_plot_table']

#: Function -> the ``plot_*`` functions that draw its result, as ``'module.function'``.
_PLOTS = {
    'prepare_umap': ('plotting.embedding_plotting.plot_umap',),
    'prepare_dotplot': ('plotting.dotplot.plot_dotplot',),
    'prepare_sc_violin': ('plotting.expression_violin.plot_sc_violin',),
    'prepare_bulk_violin': ('plotting.expression_violin.plot_bulk_violin',),
    'prepare_spatial': ('spatial.spatial_plots.plot_spatial',),
    'prepare_clustree_overlay': ('clustering.clustree_plotting.plot_clustree_overlay',),
    'prepare_clustree': ('clustering.clustree_plotting.plot_clustree',),
    'prepare_cell_type_percentage': ('stats.composition_plotting.plot_cell_type_percentage',),
    'prepare_qc_plots': ('qc.plotting.plot_qc_metrics', 'qc.plotting.plot_qc_scatter'),
    'prepare_preranked_gsea_curve': ('stats.gsea_plotting.plot_preranked_gsea_gene',),
    'prepare_monocle2_pseudotime_heatmap': ('trajectory.monocle2_heatmap.plot_monocle2_heatmap',),
    'prepare_monocle2_branched_heatmap': ('trajectory.monocle2_heatmap.plot_monocle2_heatmap',),
    'prepare_monocle2_branch_volcano': ('trajectory.monocle2_volcano_plotting.plot_monocle2_branch_volcano',),
    'prepare_monocle_trajectory': (
        'trajectory.monocle_trajectory_plotting.plot_monocle_trajectory',
        'trajectory.monocle_trajectory_plotting.plot_monocle2_trajectory',
        'trajectory.monocle_trajectory_plotting.plot_monocle3_trajectory',
        'trajectory.pseudotime_composition_plotting.plot_monocle2_pseudotime_composition_breakpoints'),
    'prepare_pyscenic_auc': ('regulon.auc_plotting.plot_pyscenic_auc',),
    'prepare_pyscenic_auc_by_group': ('regulon.group_plotting.plot_pyscenic_auc_by_group',),
    'prepare_pyscenic_modules_heatmap': ('regulon.module_plotting.plot_pyscenic_modules',),
    # analysis results drawn as they are
    'run_mfuzz': ('stats.timecourse_plotting.plot_mfuzz_clusters',),
    'correlate_gene_scores': ('stats.gene_score_correlation_plotting.plot_gene_score_correlation',),
    'calculate_gene_score_correlation': (
        'stats.gene_score_correlation_plotting.plot_gene_score_correlation',),
    'infer_cellchat_communication': ('communication.cellchat_plotting.plot_cellchat_communication_dotplot',),
    'tidy_cellphonedb_interactions': ('communication.cellphonedb.plot_cellphonedb_interactions',),
    'run_nichenet': ('communication.nichenet.plot_nichenet_ligand_target_heatmap',),
    'summarize_expression': ('plotting.visualization.plot_expression_summary',),
    'summarize_composition': ('plotting.visualization.plot_composition',),
    'summarize_pyscenic_auc': ('regulon.plotting.plot_pyscenic_sample_diagnostics',),
    'learn_monocle3_graph': ('trajectory.monocle3_trajectory.plot_monocle3_graph',),
}

#: Former names of renamed prepare functions (2026-12-09), accepted when unpickling saved plot data.
_FORMER_NAMES = {
    'prepare_seurat_umap': 'prepare_umap',
    'prepare_seurat_dotplot': 'prepare_dotplot',
    'prepare_seurat_violin': 'prepare_sc_violin',
    'prepare_seurat_spatial': 'prepare_spatial',
    'prepare_seurat_cell_type_percentage': 'prepare_cell_type_percentage',
}

#: Functions whose result is plot data only in one form: name -> test on (result, kwargs).
_WHEN = {
    'summarize_pyscenic_auc': lambda result, kwargs: kwargs.get('level', 'group') == 'sample',
    'learn_monocle3_graph': lambda result, kwargs: isinstance(result, dict),
    # Per-sample summaries have several rows per group; plot_expression_summary draws per group.
    'summarize_expression': lambda result, kwargs: kwargs.get('sample_column') is None,
}

#: Every plot function named in _PLOTS (sorted); each is a method of both plot data types.
_PLOT_NAMES = tuple(sorted({path.rsplit('.', 1)[1] for paths in _PLOTS.values() for path in paths}))


def _plot_paths(prepared_by):
    try:
        return _PLOTS[prepared_by]
    except KeyError:
        raise ValueError(f'unknown plot data source {prepared_by!r}; one of {sorted(_PLOTS)}') from None


def _draw(data, name, args, kwargs):
    paths = _plot_paths(data.prepared_by)
    for path in paths:
        module, function = path.rsplit('.', 1)
        if function == name:
            native = data.native()
            return getattr(import_module(f'sctidy.{module}'), function)(native, *args, **kwargs)
    names = ', '.join(f'.{p.rsplit(".", 1)[1]}()' for p in paths)
    raise TypeError(f'{name} does not draw the result of {data.prepared_by}; use {names}')


class _PlotMethods:
    """``plot_functions`` and one ``plot_*`` method per name in _PLOT_NAMES."""

    __slots__ = ()

    @property
    def plot_functions(self):
        """Names of the plot functions that draw this data (read only)."""
        return tuple(p.rsplit('.', 1)[1] for p in _plot_paths(self.prepared_by))


def _plot_method(name):
    def method(self, *args, **kwargs):
        return _draw(self, name, args, kwargs)
    method.__name__ = method.__qualname__ = name
    method.__doc__ = (f'``{name}(self, ...)``; raises ``TypeError`` naming the right method when '
                      f'``{name}`` does not draw this data.')
    return method


for _name in _PLOT_NAMES:
    setattr(_PlotMethods, _name, _plot_method(_name))
del _name


class sctidy_plot_dict(_PlotMethods, sctidy_dict):
    """``sctidy_dict`` returned by a function of ``_PLOTS``, with its plot functions as methods.

    The keys and values are those of the function's documented result. ``prepared_by`` names
    the function; ``plot_functions`` lists the plot functions that draw it.

    Parameters
    ----------
    *args
        As for ``dict``.
    prepared_by : required
        Name of a function in the table above (a ``prepare_*`` or analysis function).
    **kwargs
        As for ``dict``.

    Examples
    --------
    >>> from sctidy.core.plot_data import sctidy_plot_dict
    >>> umap = sctidy_plot_dict(prepared_umap, prepared_by='prepare_umap')
    >>> fig = umap.plot_umap()
    """

    __slots__ = ('prepared_by',)

    def __init__(self, *args, prepared_by, **kwargs):
        super().__init__(*args, **kwargs)
        _plot_paths(prepared_by)
        self.prepared_by = prepared_by

    def __reduce__(self):
        return (_rebuild_dict, (dict(self), self.prepared_by))

    def native(self):
        """The result as a plain ``dict`` (values shared, not copied).

        Returns
        -------
        ``dict`` with the same keys and values (not copied).

        Examples
        --------
        >>> from sctidy.plotting.embedding_plotting import prepare_umap
        >>> plain = prepare_umap(obj, cell_type_column='seurat_louvain_res_0_5').native()
        """
        return dict(self)


def _rebuild_dict(items, prepared_by):
    return sctidy_plot_dict(items, prepared_by=_FORMER_NAMES.get(prepared_by, prepared_by))


class sctidy_plot_table(_PlotMethods, pd.DataFrame):
    """``pandas.DataFrame`` returned by a function of ``_PLOTS``, with its plot functions as methods.

    Columns, index, dtypes and ``attrs`` are those of the function's documented result;
    selecting, ``.copy()`` or computing on it gives a plain ``DataFrame``, while ``copy.deepcopy``
    and pickling keep it (as when ``fig + theme_bw()`` copies a figure carrying it in
    ``.prepared``). ``prepared_by`` names the function. ``.plot`` is pandas' own plot accessor (``table.plot.hist()``);
    scTidy figures are drawn by name (``table.plot_dotplot()``).

    Examples
    --------
    >>> from sctidy.core.plot_data import sctidy_plot_table
    >>> dots = sctidy_plot_table(dot_table)
    >>> dots.prepared_by = 'prepare_dotplot'
    >>> fig = dots.plot_dotplot()
    """

    _metadata = ['prepared_by']

    @property
    def _constructor(self):
        return pd.DataFrame

    def native(self):
        """The result as a plain ``DataFrame`` (data shared, not copied).

        Returns
        -------
        ``pandas.DataFrame`` with the same data (not copied) and ``attrs``.

        Examples
        --------
        >>> from sctidy.plotting.dotplot import prepare_dotplot
        >>> plain = prepare_dotplot(obj, source='layer:lognorm', cell_type_column='seurat_louvain_res_0_5', features=['CD3E']).native()
        """
        out = pd.DataFrame(self, copy=False)
        out.attrs = self.attrs
        return out

    def __reduce__(self):
        return (_rebuild_table, (self.native(), self.prepared_by))

    def __deepcopy__(self, memo=None):
        frame = self.native().__deepcopy__(memo)           # data and attrs copied
        out = sctidy_plot_table(frame, copy=False)
        out.attrs = frame.attrs
        out.prepared_by = self.prepared_by
        if memo is not None:
            memo[id(self)] = out
        return out


def _rebuild_table(frame, prepared_by):
    return _make_plot_data(frame, _FORMER_NAMES.get(prepared_by, prepared_by))


def _make_plot_data(value, prepared_by, kwargs=None):
    """``value`` (a dict or DataFrame result of ``prepared_by``) as plot data; others unchanged."""
    when = _WHEN.get(prepared_by)
    if when is not None and not when(value, kwargs or {}):
        return value
    if isinstance(value, dict):
        return sctidy_plot_dict(value, prepared_by=prepared_by)
    if type(value) is pd.DataFrame:
        table = sctidy_plot_table(value, copy=False)
        table.attrs = value.attrs
        table.prepared_by = prepared_by
        return table
    return value


def _from_package(frame):
    # obj.pipe / dict.map are pass-through frames: the real caller is the one above them.
    while frame.f_code in PASSTHROUGH_CODES and frame.f_back is not None:
        frame = frame.f_back
    name = frame.f_globals.get('__name__') or ''
    return name == 'sctidy' or name.startswith('sctidy.')


def _plot_data_decorator(function: Function) -> Function:
    """Decorator for a function listed in _PLOTS: user calls receive plot data.

    Apply it outermost (above ``sctidy_io``). A call from inside the package gets the
    function's native result, so scTidy code that prepares and draws internally is unchanged.
    """
    _plot_paths(function.__name__)

    @wraps(function)
    def wrapper(*args, **kwargs):
        result = function(*args, **kwargs)
        if _from_package(sys._getframe(1)):
            return result
        return _make_plot_data(result, function.__name__, kwargs)
    wrapper._plot_data = True
    _TRANSPARENT_CODE.add(wrapper.__code__)    # sctidy_io below sees the real caller
    return wrapper
